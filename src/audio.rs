//! Microphone capture, feedback sounds, resampling and WAV I/O.
//!
//! The signal helpers (resampling, tone synthesis, level stats) are pure
//! functions; only [`Recorder`] and [`play`] touch real audio devices.

use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use anyhow::{anyhow, bail, Context, Result};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{FromSample, Sample, SampleFormat, SizedSample};

/// Sample rate every speech model expects.
pub const MODEL_RATE: u32 = 16_000;

// ---------------------------------------------------------------------------
// Pure signal helpers
// ---------------------------------------------------------------------------

/// Average interleaved frames down to mono.
pub fn downmix(interleaved: &[f32], channels: usize) -> Vec<f32> {
    if channels <= 1 {
        return interleaved.to_vec();
    }
    interleaved
        .chunks_exact(channels)
        .map(|frame| frame.iter().sum::<f32>() / channels as f32)
        .collect()
}

/// Most filter weights a resampler keeps in memory (8 MB). Every common rate
/// pair needs far fewer: 48 kHz to 16 kHz has one filter phase of 102 weights,
/// 44.1 kHz to 16 kHz has 160 phases of 94.
const MAX_CACHED_WEIGHTS: u64 = 1 << 20;

/// Windowed-sinc resampler (offline quality; band-limits when downsampling).
pub fn resample(input: &[f32], from: u32, to: u32) -> Vec<f32> {
    let mut resampler = StreamResampler::new(from, to);
    let mut out = resampler.push(input);
    out.extend(resampler.finish());
    out
}

/// The resampler of [`resample`], fed piece by piece: the samples it returns
/// over all [`push`](Self::push) calls and the final [`finish`](Self::finish)
/// are exactly what [`resample`] returns for the whole input at once. An
/// output sample is computed as soon as every input sample under its filter
/// has arrived, so a live recording is converted while it is captured.
pub struct StreamResampler {
    /// `None` when the rates are equal (or zero): samples pass unchanged.
    filter: Option<SincFilter>,
}

struct SincFilter {
    ratio: f64,
    cutoff: f64,
    half_width: usize,
    taps: usize,
    /// Output sample n sits at input position n * step / phases. The filter
    /// weights depend only on the fractional part of that position, which
    /// takes just `phases` different values, so they are computed once per
    /// value instead of once per output sample (unless that table is huge).
    step: u64,
    phases: u64,
    /// Weights of every phase, filled on first use; empty when not cached.
    table: Vec<f64>,
    filled: Vec<bool>,
    scratch: Vec<f64>,
    /// Input not yet needed by any later output, starting at absolute
    /// sample `base`; `received` samples arrived in total.
    input: Vec<f32>,
    base: usize,
    received: usize,
    produced: usize,
    /// Integer and fractional part (in units of 1 / phases) of the position
    /// of the next output sample.
    whole: usize,
    phase: u64,
}

impl StreamResampler {
    pub fn new(from: u32, to: u32) -> StreamResampler {
        if from == to || from == 0 || to == 0 {
            return StreamResampler { filter: None };
        }
        const ZERO_CROSSINGS: f64 = 16.0;
        let ratio = to as f64 / from as f64;
        // Cut-off relative to the input Nyquist frequency, with a little headroom.
        let cutoff = ratio.min(1.0) * 0.95;
        let half_width = (ZERO_CROSSINGS / cutoff).ceil() as usize;
        let taps = 2 * half_width;
        let divisor = gcd(from, to);
        let (step, phases) = ((from / divisor) as u64, (to / divisor) as u64);
        let cached = phases * taps as u64 <= MAX_CACHED_WEIGHTS;
        StreamResampler {
            filter: Some(SincFilter {
                ratio,
                cutoff,
                half_width,
                taps,
                step,
                phases,
                table: Vec::new(),
                filled: if cached {
                    vec![false; phases as usize]
                } else {
                    Vec::new()
                },
                scratch: Vec::with_capacity(taps),
                input: Vec::new(),
                base: 0,
                received: 0,
                produced: 0,
                whole: 0,
                phase: 0,
            }),
        }
    }

    /// Add input and return the output samples it completes.
    pub fn push(&mut self, samples: &[f32]) -> Vec<f32> {
        let Some(filter) = &mut self.filter else {
            return samples.to_vec();
        };
        filter.input.extend_from_slice(samples);
        filter.received += samples.len();
        let mut out = Vec::new();
        // The last tap of the next output weighs input sample whole + half_width.
        while filter.whole + filter.half_width < filter.received {
            out.push(filter.next_sample());
        }
        // Drop the input in front of the first tap of the next output.
        let keep_from = (filter.whole + 1).saturating_sub(filter.half_width);
        if keep_from > filter.base {
            let drop = (keep_from - filter.base).min(filter.input.len());
            filter.input.drain(..drop);
            filter.base += drop;
        }
        out
    }

    /// End of input: return the remaining output samples, whose filters
    /// reach past the last input sample (counted as silence there).
    pub fn finish(mut self) -> Vec<f32> {
        let Some(filter) = &mut self.filter else {
            return Vec::new();
        };
        let out_len = (filter.received as f64 * filter.ratio).round() as usize;
        let mut out = Vec::with_capacity(out_len.saturating_sub(filter.produced));
        while filter.produced < out_len {
            out.push(filter.next_sample());
        }
        out
    }
}

impl SincFilter {
    fn next_sample(&mut self) -> f32 {
        let (taps, half_width) = (self.taps, self.half_width);
        let weights: &[f64] = if self.filled.is_empty() {
            Self::weights_for(
                self.phase,
                self.phases,
                half_width,
                self.cutoff,
                &mut self.scratch,
            );
            &self.scratch
        } else {
            let index = self.phase as usize;
            if !self.filled[index] {
                if self.table.is_empty() {
                    self.table = vec![0.0; self.phases as usize * taps];
                }
                Self::weights_for(
                    self.phase,
                    self.phases,
                    half_width,
                    self.cutoff,
                    &mut self.scratch,
                );
                self.table[index * taps..][..taps].copy_from_slice(&self.scratch);
                self.filled[index] = true;
            }
            &self.table[index * taps..][..taps]
        };
        // Taps left of the first or right of the last input sample count as silence.
        let first_tap = (half_width - 1).saturating_sub(self.whole);
        let first_sample = (self.whole + 1 + first_tap).saturating_sub(half_width);
        let acc: f64 = weights[first_tap..]
            .iter()
            .zip(
                self.input
                    .get(first_sample - self.base..)
                    .unwrap_or_default(),
            )
            .map(|(w, sample)| w * *sample as f64)
            .sum();

        self.produced += 1;
        self.phase += self.step;
        self.whole += (self.phase / self.phases) as usize;
        self.phase %= self.phases;
        acc as f32
    }

    fn weights_for(
        phase: u64,
        phases: u64,
        half_width: usize,
        cutoff: f64,
        weights: &mut Vec<f64>,
    ) {
        let fraction = phase as f64 / phases as f64;
        weights.clear();
        // Tap j weighs input sample `floor(position) - half_width + 1 + j`.
        weights.extend((0..2 * half_width).map(|j| {
            let x = fraction + half_width as f64 - 1.0 - j as f64;
            sinc(x * cutoff) * hann(x / half_width as f64)
        }));
        let norm: f64 = weights.iter().sum();
        if norm.abs() > 1e-9 {
            weights.iter_mut().for_each(|w| *w /= norm);
        } else {
            weights.fill(0.0);
        }
    }
}

fn gcd(mut a: u32, mut b: u32) -> u32 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

fn sinc(x: f64) -> f64 {
    if x.abs() < 1e-9 {
        1.0
    } else {
        let px = std::f64::consts::PI * x;
        px.sin() / px
    }
}

fn hann(x: f64) -> f64 {
    if x.abs() >= 1.0 {
        0.0
    } else {
        0.5 * (1.0 + (std::f64::consts::PI * x).cos())
    }
}

/// Peak and RMS level of a buffer (for debug output).
pub fn levels(samples: &[f32]) -> (f32, f32) {
    if samples.is_empty() {
        return (0.0, 0.0);
    }
    let peak = samples.iter().fold(0.0f32, |m, s| m.max(s.abs()));
    let rms = (samples.iter().map(|s| (*s as f64).powi(2)).sum::<f64>() / samples.len() as f64)
        .sqrt() as f32;
    (peak, rms)
}

pub fn duration_secs(samples: usize, rate: u32) -> f32 {
    samples as f32 / rate.max(1) as f32
}

/// Loudest sample of a recording that is digital silence: less than one
/// step of a 24-bit converter, so every sample a converter produced from a
/// real microphone, even in a quiet room, is louder. Only an input that is
/// muted, at zero volume or not connected to a microphone stays below it.
const SILENCE_PEAK: f32 = 1.0 / (1 << 24) as f32;

/// Shortest recording that is judged: the first moments of a stream may be
/// silence while the device starts.
const SILENCE_MIN_SAMPLES: usize = MODEL_RATE as usize / 4;

/// Whether a 16 kHz recording is digital silence, which no microphone that
/// picks up sound delivers (see [`SILENCE_PEAK`]); quiet but real audio is not.
pub fn is_digital_silence(samples: &[f32]) -> bool {
    samples.len() >= SILENCE_MIN_SAMPLES && samples.iter().all(|s| s.abs() < SILENCE_PEAK)
}

/// The three feedback cues.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Cue {
    Start,
    Stop,
    Cancel,
}

/// Built-in feedback tone: two short notes, rising for start, falling for
/// stop, one low note for cancel. Mono at `rate`.
pub fn cue_tone(cue: Cue, rate: u32) -> Vec<f32> {
    let notes: &[(f32, f32)] = match cue {
        Cue::Start => &[(587.33, 0.07), (880.0, 0.09)],
        Cue::Stop => &[(880.0, 0.07), (587.33, 0.09)],
        Cue::Cancel => &[(293.66, 0.14)],
    };
    let mut out = Vec::new();
    for (freq, secs) in notes {
        let n = (secs * rate as f32) as usize;
        let fade = ((0.008 * rate as f32) as usize).max(1);
        for i in 0..n {
            let t = i as f32 / rate as f32;
            let env = (i.min(n - 1 - i) as f32 / fade as f32).min(1.0);
            out.push((2.0 * std::f32::consts::PI * freq * t).sin() * env * 0.6);
        }
    }
    out
}

// ---------------------------------------------------------------------------
// WAV I/O
// ---------------------------------------------------------------------------

/// Sample rates of the WAV files diktat reads.
const MIN_FILE_RATE: u32 = 4_000;
const MAX_FILE_RATE: u32 = 384_000;

/// Read a WAV file as mono f32 plus its sample rate.
pub fn read_wav(path: &Path) -> Result<(Vec<f32>, u32)> {
    let mut reader = hound::WavReader::open(path)
        .with_context(|| format!("cannot open WAV file {}", path.display()))?;
    let spec = reader.spec();
    // The length after resampling grows with 1 / rate: a file claiming 1 Hz
    // would ask for gigabytes.
    if !(MIN_FILE_RATE..=MAX_FILE_RATE).contains(&spec.sample_rate) {
        bail!(
            "{}: sample rate {} Hz is not supported ({MIN_FILE_RATE} to {MAX_FILE_RATE} Hz)",
            path.display(),
            spec.sample_rate
        );
    }
    let interleaved: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Float => reader
            .samples::<f32>()
            .collect::<std::result::Result<_, _>>()?,
        hound::SampleFormat::Int => {
            let scale = (1u64 << (spec.bits_per_sample.max(1) - 1)) as f32;
            reader
                .samples::<i32>()
                .map(|s| s.map(|v| v as f32 / scale))
                .collect::<std::result::Result<_, _>>()?
        }
    };
    Ok((
        downmix(&interleaved, spec.channels as usize),
        spec.sample_rate,
    ))
}

/// Read a WAV file and convert it to 16 kHz mono.
pub fn read_wav_16k(path: &Path) -> Result<Vec<f32>> {
    let (samples, rate) = read_wav(path)?;
    Ok(resample(&samples, rate, MODEL_RATE))
}

/// Write mono f32 samples as 16-bit PCM. A new file is readable by its owner
/// only, as it may hold a recording; an existing one keeps its permissions.
pub fn write_wav(path: &Path, samples: &[f32], rate: u32) -> Result<()> {
    use std::os::unix::fs::OpenOptionsExt;
    let file = std::fs::OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .mode(0o600)
        .open(path)
        .with_context(|| format!("cannot create {}", path.display()))?;
    write_wav_to(file, samples, rate).with_context(|| format!("cannot write {}", path.display()))
}

/// Write mono f32 samples as 16-bit PCM into `file`.
pub fn write_wav_to(file: std::fs::File, samples: &[f32], rate: u32) -> Result<()> {
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: rate,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer = hound::WavWriter::new(std::io::BufWriter::new(file), spec)?;
    for s in samples {
        writer.write_sample((s.clamp(-1.0, 1.0) * i16::MAX as f32) as i16)?;
    }
    writer.finalize()?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Devices
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct DeviceInfo {
    pub name: String,
    pub is_default: bool,
    pub config: String,
}

fn device_name(device: &cpal::Device) -> String {
    device
        .description()
        .map(|d| d.name().to_string())
        .or_else(|_| device.id().map(|id| id.to_string()))
        .unwrap_or_else(|_| "unknown".to_string())
}

fn describe(config: &cpal::SupportedStreamConfig) -> String {
    format!(
        "{} Hz, {} ch, {}",
        config.sample_rate(),
        config.channels(),
        config.sample_format()
    )
}

fn list_devices(input: bool) -> Result<Vec<DeviceInfo>> {
    let host = cpal::default_host();
    let config_of = |device: &cpal::Device| {
        if input {
            device.default_input_config()
        } else {
            device.default_output_config()
        }
    };
    let mut out = Vec::new();
    let mut ids = Vec::new();
    // The system default is what diktat uses unless a device is configured;
    // ALSA does not always include it in the enumeration below.
    let default = if input {
        host.default_input_device()
    } else {
        host.default_output_device()
    };
    if let Some(device) = default {
        if let Ok(config) = config_of(&device) {
            ids.extend(device.id().ok());
            out.push(DeviceInfo {
                name: device_name(&device),
                is_default: true,
                config: describe(&config),
            });
        }
    }
    quiet_jack();
    for device in host.devices().context("cannot enumerate audio devices")? {
        // The enumeration lists the default device again, under the
        // description ALSA's configuration gives it.
        let id = device.id().ok();
        if id.as_ref().is_some_and(|id| ids.contains(id)) {
            continue;
        }
        let Ok(config) = config_of(&device) else {
            continue;
        };
        let name = device_name(&device);
        if out.iter().any(|d| d.name == name) {
            continue;
        }
        ids.extend(id);
        out.push(DeviceInfo {
            name,
            is_default: false,
            config: describe(&config),
        });
    }
    Ok(out)
}

/// Keep alsa-lib's diagnostics (probing of absent plugins and the like) off
/// stderr for the calling thread.
pub fn silence_alsa_errors() {
    let _ = alsa::Output::local_error_handler();
}

/// Listing the devices opens every ALSA device, the JACK one included, and
/// libjack writes to stderr that no JACK server runs (five lines each time).
/// Its messages go to the debug log instead, the first one only: the
/// devices that fail to open are left out of the listing anyway, and a
/// microphone that cannot be opened is reported by diktat itself.
///
/// The handlers are set in libjack before alsa-lib's JACK plugin loads it,
/// which then uses the same library; without libjack there is nothing to do.
fn quiet_jack() {
    use std::ffi::{c_char, CStr};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Once;

    static SET: Once = Once::new();
    static REPORTED: AtomicBool = AtomicBool::new(false);

    extern "C" fn message(text: *const c_char) {
        if text.is_null() || REPORTED.swap(true, Ordering::Relaxed) {
            return;
        }
        // SAFETY: libjack passes a NUL-terminated string that lives for the call.
        let text = unsafe { CStr::from_ptr(text) }.to_string_lossy();
        log::debug!("JACK: {text} (further JACK messages are not shown)");
    }

    SET.call_once(|| {
        // SAFETY: dlopen and dlsym get NUL-terminated names. The library stays
        // loaded for the life of the process, so the functions found in it
        // stay valid, and both take one `void (*)(const char *)` argument.
        unsafe {
            let library = libc::dlopen(c"libjack.so.0".as_ptr(), libc::RTLD_LAZY);
            if library.is_null() {
                return;
            }
            for setter in [c"jack_set_error_function", c"jack_set_info_function"] {
                let function = libc::dlsym(library, setter.as_ptr());
                if !function.is_null() {
                    let set: extern "C" fn(extern "C" fn(*const c_char)) =
                        std::mem::transmute(function);
                    set(message);
                }
            }
        }
    });
}

/// The ALSA devices that record from the sound server's default source.
const SERVER_DEFAULT_PCMS: [&str; 3] = ["default", "pipewire", "pulse"];

/// Why nothing can be recorded from the sound server's default source, as
/// the server reports it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SourceSilenced {
    Muted,
    ZeroVolume,
    /// The server has no default source: no microphone, or no session
    /// manager that picks one.
    Missing,
}

impl SourceSilenced {
    /// From the values of the capture switch (0 = muted) and the capture
    /// volume (0 = silent) that the ALSA control plugin `plugin` shows for
    /// the default source, `None` for a control it does not show; `None`
    /// when the source records.
    fn from_controls(
        plugin: &str,
        switch: Option<&[i32]>,
        volume: Option<&[i32]>,
    ) -> Option<SourceSilenced> {
        let all_zero = |values: &[i32]| !values.is_empty() && values.iter().all(|v| *v == 0);
        match volume {
            // The plugins show the controls of a default source only.
            None => Some(SourceSilenced::Missing),
            // PipeWire's PulseAudio server names a default source even when
            // it has none; the plugin then finds no channels.
            Some([]) if plugin == "pulse" => Some(SourceSilenced::Missing),
            _ if switch.is_some_and(all_zero) => Some(SourceSilenced::Muted),
            // Without channels, pipewire-alsa does not know the volume of the
            // source: a virtual one, such as a noise filter.
            Some(volume) => all_zero(volume).then_some(SourceSilenced::ZeroVolume),
        }
    }
}

/// The default source of PipeWire or PulseAudio, when nothing can be
/// recorded from it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SilencedSource {
    /// `PipeWire`, or `the sound server` when it is reached through the
    /// PulseAudio protocol, which PulseAudio and PipeWire (pipewire-pulse)
    /// both serve.
    pub server: String,
    pub why: SourceSilenced,
}

impl std::fmt::Display for SilencedSource {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let server = &self.server;
        match self.why {
            SourceSilenced::Muted => write!(
                f,
                "the default source of {server} is muted; unmute it with \
                 `wpctl set-mute @DEFAULT_AUDIO_SOURCE@ 0` or \
                 `pactl set-source-mute @DEFAULT_SOURCE@ 0`"
            ),
            SourceSilenced::ZeroVolume => write!(
                f,
                "the volume of the default source of {server} is 0; raise it with \
                 `wpctl set-volume @DEFAULT_AUDIO_SOURCE@ 100%` or \
                 `pactl set-source-volume @DEFAULT_SOURCE@ 100%`"
            ),
            // The commands work without a default source and without the
            // user's systemd.
            SourceSilenced::Missing => write!(
                f,
                "{server} has no default source, so there is no microphone to record from; \
                 look for yours in `wpctl status` or `pactl list short sources`, and check \
                 with `pgrep -a wireplumber` that PipeWire's session manager runs. If either \
                 is missing, or no source is the default, restart the sound server"
            ),
        }
    }
}

/// Whether the default source of the sound server is missing, muted or at
/// zero volume, as its ALSA control plugin (pipewire-alsa or the PulseAudio
/// plugin, the ALSA `default` control on such systems) shows it. `None` when
/// it records, or when ALSA's default control is not a sound server's.
///
/// Reads the controls themselves: ALSA's mixer interface shows a volume
/// without channels as one channel at volume 0.
fn silenced_default_source() -> Option<SilencedSource> {
    use alsa::ctl::{ElemId, ElemIface};
    let info = alsa::Ctl::new("default", false).ok()?.card_info().ok()?;
    let plugin = info.get_id().ok()?;
    let server = match plugin {
        "pipewire" => "PipeWire",
        "pulse" => "the sound server",
        _ => return None,
    };
    let controls = alsa::hctl::HCtl::new("default", false).ok()?;
    controls.load().ok()?;
    // The values of the control `name`, one per channel.
    let values = |name| -> alsa::Result<Option<Vec<i32>>> {
        let mut id = ElemId::new(ElemIface::Mixer);
        id.set_name(name);
        let Some(control) = controls.find_elem(&id) else {
            return Ok(None);
        };
        let (count, value) = (control.info()?.get_count(), control.read()?);
        let channel = |i| {
            value
                .get_integer(i)
                .or_else(|| value.get_boolean(i).map(i32::from))
        };
        Ok(Some((0..count).filter_map(channel).collect()))
    };
    let switch = values(c"Capture Switch").ok()?;
    let volume = values(c"Capture Volume").ok()?;
    let why = SourceSilenced::from_controls(plugin, switch.as_deref(), volume.as_deref())?;
    Some(SilencedSource {
        server: server.to_string(),
        why,
    })
}

/// Whether `device` records from a sound server that does not answer: the
/// error of the PulseAudio plugin and that of pipewire-alsa on ALSA's default
/// control.
fn sound_server_gone(device: &cpal::Device) -> bool {
    records_server_default(device)
        && alsa::Ctl::new("default", false)
            .is_err_and(|e| [libc::ECONNREFUSED, libc::EHOSTDOWN].contains(&e.errno()))
}

/// Whether `device` records from the sound server's default source.
fn records_server_default(device: &cpal::Device) -> bool {
    device
        .id()
        .is_ok_and(|id| SERVER_DEFAULT_PCMS.contains(&id.id()))
}

/// [`silenced_default_source`] when `device` records from that source.
fn silenced_source(device: &cpal::Device) -> Option<SilencedSource> {
    records_server_default(device)
        .then(silenced_default_source)
        .flatten()
}

/// The microphone a recording records from, as the lookup of
/// `audio.input_device` at its start found it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Input {
    /// Its name, as `diktat devices` lists it.
    pub name: String,
    /// The `audio.input_device` setting when no microphone it names is
    /// present (not plugged in), so that the system default is used instead.
    pub fallback_for: Option<String>,
}

impl Input {
    /// What the fallback to the default microphone means, for the log, the
    /// desktop and `diktat check`; `None` when there is no fallback.
    pub fn fallback_note(&self) -> Option<String> {
        self.fallback_for.as_ref().map(|wanted| {
            format!(
                "no audio input device matches `{wanted}` (audio.input_device, see \
                 `diktat devices`), so the default microphone `{}` is used until one does",
                self.name
            )
        })
    }
}

/// The microphone a recording would use now for `wanted` (as in
/// `audio.input_device`), and why nothing can be recorded from it when its
/// source is missing, muted or at zero volume.
pub fn input_device(wanted: Option<&str>) -> Result<(Input, Option<SilencedSource>)> {
    let found = find_input(wanted)?;
    let input = Input {
        name: device_name(&found.device),
        fallback_for: found.fallback_for,
    };
    Ok((input, silenced_source(&found.device)))
}

/// What to check when the microphone `device` delivered digital silence.
pub fn silence_report(device: &str, source: Option<&SilencedSource>) -> String {
    match source {
        Some(source) => {
            format!("the microphone `{device}` delivered only digital silence: {source}")
        }
        None => format!(
            "the microphone `{device}` delivered only digital silence: it is muted, at \
             zero volume or not the microphone you speak into. Check the default source \
             with `wpctl get-volume @DEFAULT_AUDIO_SOURCE@` or \
             `pactl get-source-mute @DEFAULT_SOURCE@`. To change the sound server's \
             default source, run `wpctl status` then `wpctl set-default <id>`, or \
             `pactl set-default-source <name>`; or pick another microphone from \
             `diktat devices` with `audio.input_device`"
        ),
    }
}

pub fn input_devices() -> Result<Vec<DeviceInfo>> {
    list_devices(true)
}

pub fn output_devices() -> Result<Vec<DeviceInfo>> {
    list_devices(false)
}

/// The device name a setting asks for; `None` for the system default (no
/// setting, an empty one or `default`).
fn wanted_name(wanted: Option<&str>) -> Option<&str> {
    wanted
        .map(str::trim)
        .filter(|w| !w.is_empty() && *w != "default")
}

/// Whether the device name `name` contains `wanted`, ignoring case.
fn name_matches(name: &str, wanted: &str) -> bool {
    name.to_lowercase().contains(&wanted.to_lowercase())
}

/// The first of `devices` whose name contains `wanted`, ignoring case. The
/// devices after it are not looked at (each one costs opening the device).
fn matching<T>(
    devices: impl IntoIterator<Item = T>,
    mut name: impl FnMut(&T) -> String,
    wanted: &str,
) -> Option<T> {
    devices
        .into_iter()
        .find(|device| name_matches(&name(device), wanted))
}

/// The output device a setting names, looked up now: a device plugged in
/// after the daemon started is found at the next use.
fn find_output(wanted: Option<&str>) -> Result<cpal::Device> {
    let host = cpal::default_host();
    match wanted_name(wanted) {
        None => host
            .default_output_device()
            .ok_or_else(|| anyhow!("no default audio output device")),
        Some(wanted) => {
            quiet_jack();
            let usable = host
                .devices()
                .context("cannot enumerate audio devices")?
                .filter(|device| device.default_output_config().is_ok());
            matching(usable, device_name, wanted).ok_or_else(|| {
                anyhow!("no audio output device matches `{wanted}` (see `diktat devices`)")
            })
        }
    }
}

/// The microphone [`find_input`] found.
struct FoundInput<D, C> {
    device: D,
    /// Its configuration, when it was opened to find it.
    config: Option<C>,
    /// See [`Input::fallback_for`].
    fallback_for: Option<String>,
}

/// Whether a device that cannot be opened for recording with `kind` is no
/// microphone that is there: unplugged, or one that cannot record at all.
/// Any other failure (busy, permission denied, a sound server that does not
/// answer) is of a microphone that is there, and an error: recording from
/// another one instead would hide it.
fn is_absent(kind: cpal::ErrorKind) -> bool {
    matches!(
        kind,
        cpal::ErrorKind::DeviceNotAvailable | cpal::ErrorKind::UnsupportedOperation
    )
}

/// Why a microphone that is there cannot be opened, in words;
/// `server_gone` when it records from a sound server that does not answer.
fn open_failure(e: &cpal::Error, server_gone: bool) -> String {
    if server_gone {
        return format!(
            "the sound server does not answer; see whether it runs with `wpctl status` \
             or `pactl info`, and start it again: {e}"
        );
    }
    match e.kind() {
        cpal::ErrorKind::DeviceBusy => {
            "it is busy: another program (such as the sound server) holds it".to_string()
        }
        cpal::ErrorKind::PermissionDenied => {
            "permission denied (is the user in the `audio` group?)".to_string()
        }
        _ => e.to_string(),
    }
}

/// The microphone `wanted` (as in `audio.input_device`) names, looked up now,
/// so that one plugged in or out since the last recording is noticed: the
/// first input device whose name matches and that opens. When none of them
/// is there, the system default is used instead (see [`is_absent`]).
///
/// Only the devices whose name matches are opened; `devices` lists the
/// input devices without opening them, and `default` is the system default,
/// which is opened by whoever records from it.
fn find_input_in<D, C, I>(
    wanted: Option<&str>,
    devices: impl FnOnce() -> Result<I>,
    name: impl Fn(&D) -> String,
    mut open: impl FnMut(&D) -> std::result::Result<C, cpal::Error>,
    default: impl FnOnce() -> Option<D>,
    server_gone: impl FnOnce(&D) -> bool,
) -> Result<FoundInput<D, C>>
where
    I: IntoIterator<Item = D>,
{
    let Some(wanted) = wanted_name(wanted) else {
        let device = default().ok_or_else(|| anyhow!("no default audio input device"))?;
        return Ok(FoundInput {
            device,
            config: None,
            fallback_for: None,
        });
    };
    let mut unusable = None;
    for device in devices()? {
        let found = name(&device);
        if !name_matches(&found, wanted) {
            continue;
        }
        match open(&device) {
            Ok(config) => {
                return Ok(FoundInput {
                    device,
                    config: Some(config),
                    fallback_for: None,
                })
            }
            Err(e) if is_absent(e.kind()) => {
                log::debug!("microphone `{found}` is not there: {e}")
            }
            Err(e) => {
                unusable.get_or_insert((device, found, e));
            }
        }
    }
    if let Some((device, found, e)) = unusable {
        bail!(
            "the microphone `{found}` (audio.input_device: {wanted}) cannot be opened: {}",
            open_failure(&e, server_gone(&device))
        );
    }
    let device = default().ok_or_else(|| {
        anyhow!(
            "no audio input device matches `{wanted}` (see `diktat devices`), and there is \
             no default audio input device either"
        )
    })?;
    Ok(FoundInput {
        device,
        config: None,
        fallback_for: Some(wanted.to_string()),
    })
}

/// [`find_input_in`] on the audio devices of the system.
fn find_input(
    wanted: Option<&str>,
) -> Result<FoundInput<cpal::Device, cpal::SupportedStreamConfig>> {
    let host = cpal::default_host();
    find_input_in(
        wanted,
        || {
            quiet_jack();
            Ok(host
                .devices()
                .context("cannot enumerate audio devices")?
                .filter(|device| device.supports_input()))
        },
        device_name,
        |device| device.default_input_config(),
        || host.default_input_device(),
        sound_server_gone,
    )
}

// ---------------------------------------------------------------------------
// Capture
// ---------------------------------------------------------------------------

struct ActiveRecording {
    // Dropping the stream stops capture. Declared first so it is dropped
    // before the buffer it writes into.
    _stream: cpal::Stream,
    /// Mono samples at the device rate, not yet converted.
    buffer: Arc<Mutex<Vec<f32>>>,
    resampler: StreamResampler,
    /// The recording so far at 16 kHz, and how much of it [`Recorder::take_new`]
    /// already returned.
    recorded: Vec<f32>,
    taken: usize,
}

impl ActiveRecording {
    /// Convert what the device captured since the last call.
    fn convert(&mut self) {
        let raw = std::mem::take(&mut *self.buffer.lock().unwrap_or_else(|e| e.into_inner()));
        let converted = self.resampler.push(&raw);
        self.recorded.extend_from_slice(&converted);
    }
}

/// Records from the microphone between `start` and `stop`.
pub struct Recorder {
    device: Option<String>,
    active: Option<ActiveRecording>,
    /// The microphone of the latest recording, and whether it records from
    /// the sound server's default source. Not the device itself: holding
    /// one keeps the ALSA configuration loaded, so that an ALSA device
    /// defined (or a `~/.asoundrc` changed) while diktat runs would go
    /// unseen until a restart.
    last: Option<(Input, bool)>,
}

impl Recorder {
    pub fn new(device: Option<String>) -> Recorder {
        Recorder {
            device,
            active: None,
            last: None,
        }
    }

    pub fn is_recording(&self) -> bool {
        self.active.is_some()
    }

    /// Start recording, from the configured microphone, or from the default
    /// one when the configured one is not there; returns which. A
    /// microphone whose source the sound server reports as missing, muted or
    /// at zero volume is refused, with the way to fix it: it would record
    /// nothing or only silence.
    pub fn start(&mut self) -> Result<Input> {
        if let (Some(_), Some((input, _))) = (&self.active, &self.last) {
            return Ok(input.clone());
        }
        let found = find_input(self.device.as_deref())?;
        let input = Input {
            name: device_name(&found.device),
            fallback_for: found.fallback_for,
        };
        let active = start_capture(&found.device, &input.name, found.config).map_err(|e| {
            match &input.fallback_for {
                Some(wanted) => e.context(format!(
                    "no audio input device matches `{wanted}` (audio.input_device, see \
                     `diktat devices`), and the default microphone cannot be used either"
                )),
                None => e,
            }
        })?;
        self.active = Some(active);
        self.last = Some((input.clone(), records_server_default(&found.device)));
        Ok(input)
    }

    /// What to check, now that the latest recording turned out to be
    /// digital silence (see [`is_digital_silence`]).
    pub fn silence_report(&self) -> String {
        match &self.last {
            Some((input, server_default)) => silence_report(
                &input.name,
                server_default
                    .then(silenced_default_source)
                    .flatten()
                    .as_ref(),
            ),
            None => silence_report("unknown", None),
        }
    }

    /// The 16 kHz mono samples captured since the previous call (or the
    /// start). They are also part of what [`stop`](Self::stop) returns.
    pub fn take_new(&mut self) -> Vec<f32> {
        let Some(active) = &mut self.active else {
            return Vec::new();
        };
        active.convert();
        let new = active.recorded[active.taken..].to_vec();
        active.taken = active.recorded.len();
        new
    }

    /// Stop and return the whole recording as 16 kHz mono.
    pub fn stop(&mut self) -> Vec<f32> {
        let Some(active) = self.active.take() else {
            return Vec::new();
        };
        let ActiveRecording {
            _stream,
            buffer,
            mut resampler,
            mut recorded,
            ..
        } = active;
        // Stop capture first, so the conversion below sees every sample.
        drop(_stream);
        let raw = std::mem::take(&mut *buffer.lock().unwrap_or_else(|e| e.into_inner()));
        recorded.extend(resampler.push(&raw));
        recorded.extend(resampler.finish());
        recorded
    }

    pub fn discard(&mut self) {
        self.active = None;
    }
}

/// Open a capture stream on `device` (called `name`), with `config` when
/// the lookup already queried it.
fn start_capture(
    device: &cpal::Device,
    name: &str,
    config: Option<cpal::SupportedStreamConfig>,
) -> Result<ActiveRecording> {
    if let Some(source) = silenced_source(device) {
        bail!("microphone `{name}`: {source}");
    }
    let supported = match config {
        Some(config) => config,
        None => device.default_input_config().map_err(|e| {
            if sound_server_gone(device) {
                anyhow!("microphone `{name}`: {}", open_failure(&e, true))
            } else {
                anyhow::Error::new(e).context("cannot query microphone configuration")
            }
        })?,
    };
    let format = supported.sample_format();
    let config: cpal::StreamConfig = supported.into();
    let channels = config.channels as usize;
    let rate = config.sample_rate;
    let buffer = Arc::new(Mutex::new(Vec::<f32>::with_capacity(rate as usize)));

    let stream = match format {
        SampleFormat::F32 => input_stream::<f32>(device, config, channels, buffer.clone()),
        SampleFormat::I16 => input_stream::<i16>(device, config, channels, buffer.clone()),
        SampleFormat::I32 => input_stream::<i32>(device, config, channels, buffer.clone()),
        SampleFormat::U16 => input_stream::<u16>(device, config, channels, buffer.clone()),
        SampleFormat::I8 => input_stream::<i8>(device, config, channels, buffer.clone()),
        SampleFormat::U8 => input_stream::<u8>(device, config, channels, buffer.clone()),
        SampleFormat::F64 => input_stream::<f64>(device, config, channels, buffer.clone()),
        other => bail!("unsupported microphone sample format {other}"),
    }
    .with_context(|| format!("cannot open microphone `{name}`"))?;
    stream.play().context("cannot start microphone stream")?;
    log::debug!("recording from `{name}` at {rate} Hz, {channels} ch, {format}");
    Ok(ActiveRecording {
        _stream: stream,
        buffer,
        resampler: StreamResampler::new(rate, MODEL_RATE),
        recorded: Vec::with_capacity(MODEL_RATE as usize * 30),
        taken: 0,
    })
}

/// What the daemon needs from a microphone. [`Recorder`] is the real one;
/// the daemon's tests plug in a fake.
pub trait Microphone {
    /// Start recording; returns the microphone it records from.
    fn start(&mut self) -> Result<Input>;
    /// The 16 kHz mono samples captured since the previous call (or the
    /// start); empty when not recording.
    fn take_new(&mut self) -> Vec<f32>;
    /// Stop and return the whole recording as 16 kHz mono.
    fn stop(&mut self) -> Vec<f32>;
    fn discard(&mut self);
    /// What to check when the latest recording was digital silence.
    fn silence_report(&self) -> String;
}

impl Microphone for Recorder {
    fn silence_report(&self) -> String {
        Recorder::silence_report(self)
    }

    fn start(&mut self) -> Result<Input> {
        Recorder::start(self)
    }

    fn take_new(&mut self) -> Vec<f32> {
        Recorder::take_new(self)
    }

    fn stop(&mut self) -> Vec<f32> {
        Recorder::stop(self)
    }

    fn discard(&mut self) {
        Recorder::discard(self)
    }
}

/// Wrap a stream error callback so that a failing device reports once
/// instead of flooding the log from the audio thread.
fn once_per_stream(
    report: impl Fn(cpal::Error) + Send + 'static,
) -> impl FnMut(cpal::Error) + Send + 'static {
    let mut reported = false;
    move |err| {
        if !reported {
            reported = true;
            report(err);
        }
    }
}

/// Convert interleaved device samples to f32 and average their channels.
fn append_mono<T>(buf: &mut Vec<f32>, data: &[T], channels: usize)
where
    T: Sample,
    f32: FromSample<T>,
{
    if channels <= 1 {
        buf.extend(data.iter().map(|s| f32::from_sample(*s)));
    } else {
        buf.extend(data.chunks_exact(channels).map(|frame| {
            frame.iter().map(|s| f32::from_sample(*s)).sum::<f32>() / channels as f32
        }));
    }
}

fn input_stream<T>(
    device: &cpal::Device,
    config: cpal::StreamConfig,
    channels: usize,
    buffer: Arc<Mutex<Vec<f32>>>,
) -> Result<cpal::Stream>
where
    T: SizedSample,
    f32: FromSample<T>,
{
    let stream = device.build_input_stream(
        config,
        move |data: &[T], _: &cpal::InputCallbackInfo| {
            let mut buf = buffer.lock().unwrap_or_else(|e| e.into_inner());
            append_mono(&mut buf, data, channels);
        },
        once_per_stream(|err| log::warn!("microphone stream: {err}")),
        None,
    )?;
    Ok(stream)
}

// ---------------------------------------------------------------------------
// Playback
// ---------------------------------------------------------------------------

/// Play mono samples on an output device and block until they finished.
pub fn play(samples: &[f32], rate: u32, volume: f32, device: Option<&str>) -> Result<()> {
    if samples.is_empty() || volume <= 0.0 {
        return Ok(());
    }
    let device = find_output(device)?;
    let supported = device
        .default_output_config()
        .context("cannot query output configuration")?;
    let format = supported.sample_format();
    let config: cpal::StreamConfig = supported.into();
    let out_rate = config.sample_rate;
    let channels = config.channels as usize;
    let data: Arc<Vec<f32>> = Arc::new(
        resample(samples, rate, out_rate)
            .into_iter()
            .map(|s| s * volume)
            .collect(),
    );
    let length = Duration::from_secs_f32(duration_secs(data.len(), out_rate));

    let stream = match format {
        SampleFormat::F32 => output_stream::<f32>(&device, config, channels, data),
        SampleFormat::I16 => output_stream::<i16>(&device, config, channels, data),
        SampleFormat::I32 => output_stream::<i32>(&device, config, channels, data),
        SampleFormat::U16 => output_stream::<u16>(&device, config, channels, data),
        SampleFormat::I8 => output_stream::<i8>(&device, config, channels, data),
        SampleFormat::U8 => output_stream::<u8>(&device, config, channels, data),
        SampleFormat::F64 => output_stream::<f64>(&device, config, channels, data),
        other => bail!("unsupported output sample format {other}"),
    }?;
    stream.play().context("cannot start output stream")?;
    // The tail gives the device time to drain its buffer.
    std::thread::sleep(length + Duration::from_millis(120));
    drop(stream);
    Ok(())
}

fn output_stream<T>(
    device: &cpal::Device,
    config: cpal::StreamConfig,
    channels: usize,
    data: Arc<Vec<f32>>,
) -> Result<cpal::Stream>
where
    T: SizedSample + FromSample<f32>,
{
    let mut pos = 0usize;
    let stream = device.build_output_stream(
        config,
        move |out: &mut [T], _: &cpal::OutputCallbackInfo| {
            for frame in out.chunks_mut(channels.max(1)) {
                let value = data.get(pos).copied().unwrap_or(0.0);
                pos += 1;
                for sample in frame.iter_mut() {
                    *sample = T::from_sample(value);
                }
            }
        },
        once_per_stream(|err| log::debug!("output stream: {err}")),
        None,
    )?;
    Ok(stream)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;

    fn sine(freq: f32, rate: u32, secs: f32) -> Vec<f32> {
        (0..(rate as f32 * secs) as usize)
            .map(|i| (2.0 * std::f32::consts::PI * freq * i as f32 / rate as f32).sin() * 0.5)
            .collect()
    }

    fn rms(s: &[f32]) -> f32 {
        levels(s).1
    }

    #[test]
    fn downmix_averages_channels() {
        assert_eq!(downmix(&[1.0, 0.0, 0.5, 0.5], 2), vec![0.5, 0.5]);
        assert_eq!(downmix(&[0.1, 0.2], 1), vec![0.1, 0.2]);
        // A trailing partial frame is dropped.
        assert_eq!(downmix(&[1.0, 1.0, 1.0], 2), vec![1.0]);
    }

    /// The resampler as first written: every weight computed for every
    /// output sample. Slow, and obviously right; `resample` must agree.
    fn resample_reference(input: &[f32], from: u32, to: u32) -> Vec<f32> {
        let ratio = to as f64 / from as f64;
        let cutoff = ratio.min(1.0) * 0.95;
        let half_width = (16.0 / cutoff).ceil() as isize;
        let out_len = ((input.len() as f64) * ratio).round() as usize;
        let last = input.len() as isize - 1;
        (0..out_len)
            .map(|n| {
                let t = n as f64 / ratio;
                let center = t.floor() as isize;
                let (mut acc, mut norm) = (0.0f64, 0.0f64);
                for k in (center - half_width + 1)..=(center + half_width) {
                    let x = t - k as f64;
                    let w = sinc(x * cutoff) * hann(x / half_width as f64);
                    norm += w;
                    if k >= 0 && k <= last {
                        acc += w * input[k as usize] as f64;
                    }
                }
                (acc / norm) as f32
            })
            .collect()
    }

    /// Deterministic noise in -0.5..0.5: content at every frequency.
    fn noise(len: usize) -> Vec<f32> {
        let mut state = 0x2545_f491_u32;
        (0..len)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                state as f32 / u32::MAX as f32 - 0.5
            })
            .collect()
    }

    #[test]
    fn resample_matches_the_reference_implementation() {
        // Microphone rates down to the model rate, feedback sounds up to
        // output rates, one phase and many, and a pair too odd to cache.
        let pairs = [
            (48_000, 16_000),
            (44_100, 16_000),
            (96_000, 16_000),
            (8_000, 16_000),
            (22_050, 16_000),
            (16_000, 44_100),
            (48_000, 44_100),
            (44_101, 16_000),
        ];
        for (from, to) in pairs {
            let input = noise(from as usize / 10);
            let fast = resample(&input, from, to);
            let slow = resample_reference(&input, from, to);
            assert_eq!(fast.len(), slow.len(), "{from} -> {to}");
            let worst = fast
                .iter()
                .zip(&slow)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f32::max);
            assert!(worst < 1e-5, "{from} -> {to}: differs by {worst}");
        }
    }

    #[test]
    fn resample_handles_inputs_shorter_than_the_filter() {
        for len in [1, 2, 7, 100] {
            for (from, to) in [(48_000, 16_000), (16_000, 48_000), (44_100, 16_000)] {
                let input = noise(len);
                let fast = resample(&input, from, to);
                let slow = resample_reference(&input, from, to);
                assert_eq!(fast.len(), slow.len(), "{len} samples, {from} -> {to}");
                for (a, b) in fast.iter().zip(&slow) {
                    assert!((a - b).abs() < 1e-5, "{len} samples, {from} -> {to}");
                }
            }
        }
        // A zero rate cannot be resampled; the input comes back unchanged.
        assert_eq!(resample(&[0.5, 0.25], 0, 16_000), vec![0.5, 0.25]);
        assert_eq!(resample(&[0.5, 0.25], 16_000, 0), vec![0.5, 0.25]);
    }

    #[test]
    fn streaming_resample_equals_resampling_the_whole_input() {
        // Pieces of every size, including empty ones and pieces shorter
        // than the filter, give exactly the samples of the one-shot call.
        let pairs = [
            (48_000, 16_000),
            (44_100, 16_000),
            (8_000, 16_000),
            (16_000, 16_000),
            (44_101, 16_000),
        ];
        for (from, to) in pairs {
            for len in [0, 1, 50, from as usize / 7] {
                let input = noise(len);
                let whole = resample(&input, from, to);
                for piece in [1, 3, 64, 1_000, 4_801] {
                    let mut stream = StreamResampler::new(from, to);
                    let mut out = Vec::new();
                    for part in input.chunks(piece) {
                        out.extend(stream.push(part));
                        out.extend(stream.push(&[]));
                    }
                    out.extend(stream.finish());
                    assert_eq!(
                        out, whole,
                        "{from} -> {to}, {len} samples in pieces of {piece}"
                    );
                }
            }
        }
    }

    #[test]
    fn streaming_resample_returns_samples_while_input_arrives() {
        // Only the filter's look-ahead (51 input samples at 48 kHz, about
        // a millisecond) waits for the end of the input.
        let mut stream = StreamResampler::new(48_000, 16_000);
        let first = stream.push(&noise(48_000));
        assert!(first.len() >= 15_980, "{}", first.len());
        assert_eq!(first.len() + stream.finish().len(), 16_000);
    }

    #[test]
    fn resample_same_rate_is_identity() {
        let s = sine(440.0, 16_000, 0.1);
        assert_eq!(resample(&s, 16_000, 16_000), s);
        assert!(resample(&[], 48_000, 16_000).is_empty());
    }

    #[test]
    fn resample_changes_length_by_ratio() {
        let s = sine(440.0, 48_000, 1.0);
        assert_eq!(resample(&s, 48_000, 16_000).len(), 16_000);
        let s = sine(440.0, 44_100, 1.0);
        assert_eq!(resample(&s, 44_100, 16_000).len(), 16_000);
        let s = sine(440.0, 8_000, 0.5);
        assert_eq!(resample(&s, 8_000, 16_000).len(), 8_000);
    }

    #[test]
    fn resample_preserves_in_band_tone() {
        // A 1 kHz tone survives 48k -> 16k with the same level and frequency.
        let s = sine(1000.0, 48_000, 0.5);
        let r = resample(&s, 48_000, 16_000);
        let mid = &r[1000..7000];
        assert!((rms(mid) - rms(&s)).abs() < 0.01, "rms {}", rms(mid));
        let expected = sine(1000.0, 16_000, 0.5);
        let err: f32 = mid
            .iter()
            .zip(&expected[1000..7000])
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f32::max);
        assert!(err < 0.01, "max error {err}");
    }

    #[test]
    fn resample_removes_content_above_new_nyquist() {
        // 12 kHz cannot exist at 16 kHz; it must be filtered, not aliased.
        let s = sine(12_000.0, 48_000, 0.5);
        let r = resample(&s, 48_000, 16_000);
        assert!(rms(&r[500..7500]) < 0.005, "rms {}", rms(&r[500..7500]));
    }

    #[test]
    fn resample_keeps_dc_level() {
        let r = resample(&vec![0.25f32; 4410], 44_100, 16_000);
        for v in &r[200..r.len() - 200] {
            assert!((v - 0.25).abs() < 1e-3, "{v}");
        }
    }

    #[test]
    fn wav_integer_widths_are_scaled_to_the_unit_range() {
        let dir = tempfile::tempdir().unwrap();
        // Bits per sample, and half of full scale at that width.
        let widths = [
            (8u16, 1i32 << 6),
            (16, 1 << 14),
            (24, 1 << 22),
            (32, 1 << 30),
        ];
        for (bits, half) in widths {
            let path = dir.path().join(format!("{bits}.wav"));
            let spec = hound::WavSpec {
                channels: 1,
                sample_rate: 8_000,
                bits_per_sample: bits,
                sample_format: hound::SampleFormat::Int,
            };
            let mut w = hound::WavWriter::create(&path, spec).unwrap();
            for v in [half, -half, 0] {
                w.write_sample(v).unwrap();
            }
            w.finalize().unwrap();
            let (samples, rate) = read_wav(&path).unwrap();
            assert_eq!(rate, 8_000);
            assert_eq!(samples, vec![0.5, -0.5, 0.0], "{bits} bit");
        }
    }

    #[test]
    fn wav_channels_are_averaged_and_unreadable_files_are_named() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("stereo.wav");
        let spec = hound::WavSpec {
            channels: 2,
            sample_rate: 16_000,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        let mut w = hound::WavWriter::create(&path, spec).unwrap();
        for _ in 0..3 {
            w.write_sample(16_384i16).unwrap();
            w.write_sample(-8_192i16).unwrap();
        }
        w.finalize().unwrap();
        // (0.5 - 0.25) / 2 on every frame.
        assert_eq!(read_wav_16k(&path).unwrap(), vec![0.125; 3]);

        let notes = dir.path().join("notes.wav");
        std::fs::write(&notes, "not a sound file").unwrap();
        let err = read_wav(&notes).unwrap_err();
        assert!(format!("{err:#}").contains("notes.wav"), "{err:#}");
    }

    #[test]
    fn a_wav_with_an_absurd_sample_rate_is_refused_before_it_is_converted() {
        let dir = tempfile::tempdir().unwrap();
        for rate in [1, 1_000_000] {
            let path = dir.path().join(format!("{rate}.wav"));
            let spec = hound::WavSpec {
                channels: 1,
                sample_rate: rate,
                bits_per_sample: 16,
                sample_format: hound::SampleFormat::Int,
            };
            let mut w = hound::WavWriter::create(&path, spec).unwrap();
            for _ in 0..16_000 {
                w.write_sample(0i16).unwrap();
            }
            w.finalize().unwrap();
            let err = format!("{:#}", read_wav_16k(&path).unwrap_err());
            assert!(err.contains("sample rate"), "{err}");
        }
    }

    #[test]
    fn a_new_recording_is_readable_by_its_owner_only() {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("test.wav");
        write_wav(&path, &[0.0], 16_000).unwrap();
        let mode = std::fs::metadata(&path).unwrap().permissions().mode();
        assert_eq!(mode & 0o077, 0, "{mode:o}");
    }

    #[test]
    fn write_wav_clips_samples_outside_the_unit_range() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("loud.wav");
        write_wav(&path, &[2.0, -2.0, f32::NAN, 0.25], 16_000).unwrap();
        let (back, _) = read_wav(&path).unwrap();
        assert!(back[0] > 0.999 && back[0] <= 1.0, "{}", back[0]);
        assert!(back[1] < -0.999 && back[1] >= -1.0, "{}", back[1]);
        assert_eq!(back[2], 0.0);
        assert!((back[3] - 0.25).abs() < 1e-3, "{}", back[3]);
    }

    #[test]
    fn levels_and_duration() {
        assert_eq!(levels(&[]), (0.0, 0.0));
        let (peak, rms) = levels(&[0.5, -1.0, 0.5, 0.0]);
        assert_eq!(peak, 1.0);
        assert!((rms - 0.6124).abs() < 1e-3);
        assert_eq!(duration_secs(8_000, 16_000), 0.5);
    }

    #[test]
    fn only_a_recording_of_zeros_is_digital_silence() {
        let second = MODEL_RATE as usize;
        assert!(is_digital_silence(&vec![0.0; second]));
        // A quiet room: microphone noise at about -85 dBFS.
        let room: Vec<f32> = noise(second).iter().map(|s| s * 6e-5).collect();
        assert!(!is_digital_silence(&room));
        // One step of a 16-bit converter, once.
        let mut click = vec![0.0; second];
        click[second / 2] = 1.0 / 32_768.0;
        assert!(!is_digital_silence(&click));
        // Speech.
        let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
        let speech = read_wav_16k(&fixtures.join("jfk.wav")).unwrap();
        assert!(!is_digital_silence(&speech));
        // Too short to judge, or nothing at all.
        assert!(!is_digital_silence(&vec![0.0; second / 10]));
        assert!(!is_digital_silence(&[]));
    }

    #[test]
    fn digital_silence_survives_resampling_as_silence_and_noise_as_noise() {
        let zeros = resample(&vec![0.0; 48_000], 48_000, MODEL_RATE);
        assert!(is_digital_silence(&zeros));
        // The faintest 24-bit noise stays above the silence limit.
        let faint: Vec<f32> = noise(48_000)
            .iter()
            .map(|s| s * 4.0 / 8_388_608.0)
            .collect();
        assert!(!is_digital_silence(&resample(&faint, 48_000, MODEL_RATE)));
    }

    #[test]
    fn device_samples_of_every_format_and_layout_keep_their_level() {
        // The smallest sample a converter produces, and a loud one, on the
        // first channel of a frame whose other channel is silent.
        fn check<T: Sample>(quiet: T, loud: T, zero: T)
        where
            f32: FromSample<T>,
        {
            let mut mono = Vec::new();
            append_mono(&mut mono, &[quiet, loud, zero], 1);
            assert!(
                mono[0] != 0.0 && mono[1] > 0.4 && mono[2] == 0.0,
                "{mono:?}"
            );
            let mut stereo = Vec::new();
            append_mono(&mut stereo, &[quiet, zero, loud, zero, zero, zero], 2);
            assert_eq!(stereo.len(), 3);
            assert!(
                stereo[0] != 0.0 && stereo[1] > 0.2 && stereo[2] == 0.0,
                "{stereo:?}"
            );
        }
        check::<i16>(1, i16::MAX, 0);
        // 24-bit audio in a 32-bit container: its smallest step.
        check::<i32>(256, i32::MAX, 0);
        check::<f32>(1.0 / 8_388_608.0, 1.0, 0.0);
        check::<u16>(32_769, u16::MAX, 32_768);
    }

    #[test]
    fn a_muted_or_silent_source_is_told_apart_from_one_that_records() {
        use SourceSilenced::*;
        for plugin in ["pulse", "pipewire"] {
            let why = |switch, volume| SourceSilenced::from_controls(plugin, switch, volume);
            assert_eq!(why(Some(&[0]), Some(&[50, 50])), Some(Muted));
            assert_eq!(why(Some(&[1]), Some(&[0, 0])), Some(ZeroVolume));
            // Muted wins over a volume of 0.
            assert_eq!(why(Some(&[0]), Some(&[0])), Some(Muted));
            assert_eq!(why(Some(&[1]), Some(&[50, 50])), None);
            // One channel that records is enough.
            assert_eq!(why(Some(&[1]), Some(&[0, 1])), None);
            assert_eq!(why(None, Some(&[0])), Some(ZeroVolume));
        }
    }

    #[test]
    fn a_missing_source_is_told_apart_from_one_at_volume_0() {
        use SourceSilenced::*;
        // pipewire-alsa shows no capture controls without a default source,
        // the PulseAudio plugin a volume without channels.
        assert_eq!(
            SourceSilenced::from_controls("pipewire", None, None),
            Some(Missing)
        );
        assert_eq!(
            SourceSilenced::from_controls("pulse", None, None),
            Some(Missing)
        );
        assert_eq!(
            SourceSilenced::from_controls("pulse", Some(&[1]), Some(&[])),
            Some(Missing)
        );
        // pipewire-alsa shows that for a virtual source, which records.
        assert_eq!(
            SourceSilenced::from_controls("pipewire", Some(&[1]), Some(&[])),
            None
        );
    }

    #[test]
    fn silence_reports_name_the_device_the_cause_and_the_fix() {
        let muted = SilencedSource {
            server: "PipeWire".into(),
            why: SourceSilenced::Muted,
        };
        let text = silence_report("Default Audio Device", Some(&muted));
        assert!(text.contains("`Default Audio Device`"), "{text}");
        assert!(
            text.contains("PipeWire") && text.contains("muted"),
            "{text}"
        );
        assert!(text.contains("set-mute @DEFAULT_AUDIO_SOURCE@ 0"), "{text}");
        let zero = SilencedSource {
            server: "the sound server".into(),
            why: SourceSilenced::ZeroVolume,
        };
        assert!(zero.to_string().contains("set-source-volume"), "{zero}");
        // No command on the default source, which would fail without one.
        let missing = SilencedSource {
            server: "the sound server".into(),
            why: SourceSilenced::Missing,
        }
        .to_string();
        assert!(missing.contains("no default source"), "{missing}");
        assert!(missing.contains("`wpctl status`"), "{missing}");
        assert!(!missing.contains("@DEFAULT"), "{missing}");
        assert!(!missing.contains("volume"), "{missing}");
        // Without word from the sound server: what to look at.
        let text = silence_report("USB Headset", None);
        assert!(text.contains("`USB Headset`") && text.contains("digital silence"));
        assert!(text.contains("diktat devices") && text.contains("audio.input_device"));
        assert!(text.contains("wpctl set-default <id>"), "{text}");
        assert!(text.contains("pactl set-default-source <name>"), "{text}");
    }

    #[test]
    fn a_configured_device_is_found_by_part_of_its_name_and_default_means_none() {
        for unset in [None, Some(""), Some("  "), Some("default")] {
            assert_eq!(wanted_name(unset), None, "{unset:?}");
        }
        assert_eq!(wanted_name(Some(" usb ")), Some("usb"));
        let names = [
            "Default Audio Device",
            "PipeWire Sound Server",
            "USB Headset",
        ];
        let find = |wanted| matching(names, |n| n.to_string(), wanted);
        assert_eq!(find("usb"), Some("USB Headset"));
        assert_eq!(find("PIPEWIRE"), Some("PipeWire Sound Server"));
        assert_eq!(
            find("Sound"),
            Some("PipeWire Sound Server"),
            "the first match wins"
        );
        assert_eq!(find("bluetooth"), None);
        // The search stops at the first match.
        let mut looked_at = Vec::new();
        let found = matching(
            names,
            |n| {
                looked_at.push(n.to_string());
                n.to_string()
            },
            "pipewire",
        );
        assert_eq!(found, Some("PipeWire Sound Server"));
        assert_eq!(looked_at.len(), 2);
    }

    /// A device in a fake device list: its name and what opening it for
    /// recording gives.
    #[derive(Debug, Clone, PartialEq)]
    struct FakeDevice {
        name: &'static str,
        opens: std::result::Result<(), cpal::ErrorKind>,
    }

    fn there(name: &'static str) -> FakeDevice {
        FakeDevice {
            name,
            opens: Ok(()),
        }
    }

    fn failing(name: &'static str, kind: cpal::ErrorKind) -> FakeDevice {
        FakeDevice {
            name,
            opens: Err(kind),
        }
    }

    /// [`find_input_in`] on `devices`, with `default` as the system default;
    /// also returns the names of the devices it opened.
    fn find_fake(
        wanted: Option<&str>,
        devices: &[FakeDevice],
        default: Option<&'static str>,
    ) -> (Result<FoundInput<FakeDevice, ()>>, Vec<&'static str>) {
        let opened = RefCell::new(Vec::new());
        let found = find_input_in(
            wanted,
            || Ok(devices.to_vec()),
            |d: &FakeDevice| d.name.to_string(),
            |d| {
                opened.borrow_mut().push(d.name);
                d.opens.map_err(cpal::Error::from)
            },
            || default.map(there),
            |_| false,
        );
        (found, opened.into_inner())
    }

    const SYSTEM_DEFAULT: Option<&str> = Some("Default Audio Device");

    #[test]
    fn without_a_configured_microphone_the_default_is_used_and_nothing_is_opened() {
        let devices = [there("USB Headset")];
        for unset in [None, Some(""), Some("default")] {
            let (found, opened) = find_fake(unset, &devices, SYSTEM_DEFAULT);
            let found = found.unwrap();
            assert_eq!(found.device.name, "Default Audio Device");
            assert_eq!(found.fallback_for, None, "{unset:?}");
            assert!(found.config.is_none());
            assert!(opened.is_empty(), "{opened:?}");
        }
        let (found, _) = find_fake(None, &devices, None);
        let err = format!("{:#}", found.err().unwrap());
        assert_eq!(err, "no default audio input device");
    }

    #[test]
    fn a_configured_microphone_that_is_there_is_used() {
        let devices = [there("HDA Intel PCH, ALC257 Analog"), there("USB Headset")];
        let (found, opened) = find_fake(Some("headset"), &devices, SYSTEM_DEFAULT);
        let found = found.unwrap();
        assert_eq!(found.device.name, "USB Headset");
        assert_eq!(found.fallback_for, None);
        assert!(found.config.is_some(), "its configuration is kept");
        // Only the device whose name matches was opened.
        assert_eq!(opened, ["USB Headset"]);
    }

    #[test]
    fn a_configured_microphone_that_is_not_there_falls_back_to_the_default() {
        let devices = [there("HDA Intel PCH, ALC257 Analog")];
        let (found, opened) = find_fake(Some("USB Headset"), &devices, SYSTEM_DEFAULT);
        let found = found.unwrap();
        assert_eq!(found.device.name, "Default Audio Device");
        assert_eq!(found.fallback_for.as_deref(), Some("USB Headset"));
        assert!(opened.is_empty(), "{opened:?}");

        let input = Input {
            name: found.device.name.to_string(),
            fallback_for: found.fallback_for,
        };
        let note = input.fallback_note().unwrap();
        assert!(note.contains("`USB Headset`"), "{note}");
        assert!(note.contains("`Default Audio Device`"), "{note}");
        assert!(note.contains("audio.input_device"), "{note}");
        let configured = Input {
            name: "USB Headset".into(),
            fallback_for: None,
        };
        assert_eq!(configured.fallback_note(), None);
    }

    #[test]
    fn a_microphone_that_is_gone_or_cannot_record_counts_as_not_there() {
        // Unplugged between the listing and the opening, or a device of
        // that name that only plays.
        for kind in [
            cpal::ErrorKind::DeviceNotAvailable,
            cpal::ErrorKind::UnsupportedOperation,
        ] {
            let devices = [failing("USB Headset", kind)];
            let (found, opened) = find_fake(Some("usb"), &devices, SYSTEM_DEFAULT);
            let found = found.unwrap();
            assert_eq!(found.device.name, "Default Audio Device", "{kind:?}");
            assert_eq!(found.fallback_for.as_deref(), Some("usb"));
            assert_eq!(opened, ["USB Headset"]);
        }
    }

    #[test]
    fn a_microphone_that_is_there_but_cannot_be_opened_is_an_error_not_a_fallback() {
        let cases = [
            (cpal::ErrorKind::DeviceBusy, "it is busy"),
            (cpal::ErrorKind::PermissionDenied, "permission denied"),
            (cpal::ErrorKind::BackendError, "unclassified error"),
        ];
        for (kind, why) in cases {
            let devices = [failing("USB Headset", kind)];
            let (found, _) = find_fake(Some("usb"), &devices, SYSTEM_DEFAULT);
            let err = format!("{:#}", found.err().expect("an error"));
            assert!(
                err.starts_with(
                    "the microphone `USB Headset` (audio.input_device: usb) cannot be opened: "
                ),
                "{err}"
            );
            assert!(err.contains(why), "{kind:?}: {err}");
        }
    }

    #[test]
    fn a_configured_microphone_of_a_sound_server_that_does_not_answer_says_so() {
        for (server_gone, says_so) in [(true, true), (false, false)] {
            let found = find_input_in(
                Some("pulse"),
                || Ok([failing("pulse", cpal::ErrorKind::BackendError)]),
                |d: &FakeDevice| d.name.to_string(),
                |d| d.opens.map_err(cpal::Error::from),
                || None,
                |_| server_gone,
            );
            let err = format!("{:#}", found.err().expect("an error"));
            assert_eq!(
                err.contains("the sound server does not answer"),
                says_so,
                "{err}"
            );
            assert!(err.contains("unclassified error"), "{err}");
        }
    }

    #[test]
    fn the_first_matching_microphone_that_opens_is_used() {
        // ALSA lists a card under several names; the first that opens wins,
        // as before a missing microphone fell back.
        let devices = [
            failing("USB Headset, USB Audio (hw)", cpal::ErrorKind::DeviceBusy),
            failing(
                "USB Headset, USB Audio (front)",
                cpal::ErrorKind::DeviceNotAvailable,
            ),
            there("USB Headset, USB Audio (dsnoop)"),
            there("USB Headset, USB Audio (plughw)"),
        ];
        let (found, opened) = find_fake(Some("usb headset"), &devices, SYSTEM_DEFAULT);
        assert_eq!(
            found.unwrap().device.name,
            "USB Headset, USB Audio (dsnoop)"
        );
        assert_eq!(opened.len(), 3, "{opened:?}");
    }

    #[test]
    fn each_lookup_sees_the_devices_of_its_time() {
        // Unplugged, plugged back in, unplugged again: each recording start
        // looks again, so no restart is needed.
        let plugged = [there("USB Headset")];
        let unplugged: [FakeDevice; 0] = [];
        let expected = [
            (&unplugged[..], "Default Audio Device", Some("usb")),
            (&plugged[..], "USB Headset", None),
            (&unplugged[..], "Default Audio Device", Some("usb")),
        ];
        for (devices, used, fallback) in expected {
            let (found, _) = find_fake(Some("usb"), devices, SYSTEM_DEFAULT);
            let found = found.unwrap();
            assert_eq!(found.device.name, used);
            assert_eq!(found.fallback_for.as_deref(), fallback);
        }
    }

    #[test]
    fn without_the_configured_and_the_default_microphone_the_error_names_both() {
        let (found, _) = find_fake(Some("USB Headset"), &[], None);
        let err = format!("{:#}", found.err().expect("an error"));
        assert_eq!(
            err,
            "no audio input device matches `USB Headset` (see `diktat devices`), and there \
             is no default audio input device either"
        );
        // A device list that cannot be read is an error too, not a fallback.
        let found = find_input_in(
            Some("usb"),
            || -> Result<Vec<FakeDevice>> { bail!("cannot enumerate audio devices") },
            |d: &FakeDevice| d.name.to_string(),
            |_| Ok::<(), cpal::Error>(()),
            || Some(there("Default Audio Device")),
            |_| false,
        );
        assert!(found.is_err());
    }

    #[test]
    fn cue_tones_are_short_bounded_and_distinct() {
        for cue in [Cue::Start, Cue::Stop, Cue::Cancel] {
            let t = cue_tone(cue, 48_000);
            let secs = duration_secs(t.len(), 48_000);
            assert!(secs > 0.1 && secs < 0.3, "{cue:?}: {secs}s");
            assert!(t.iter().all(|s| s.abs() <= 0.6));
            // Fades in and out, so no clicks.
            assert!(t[0].abs() < 0.01 && t[t.len() - 1].abs() < 0.01);
        }
        assert_ne!(cue_tone(Cue::Start, 48_000), cue_tone(Cue::Stop, 48_000));
    }

    #[test]
    fn wav_roundtrip_and_conversion() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("t.wav");
        let s = sine(440.0, 16_000, 0.25);
        write_wav(&path, &s, 16_000).unwrap();
        let (back, rate) = read_wav(&path).unwrap();
        assert_eq!(rate, 16_000);
        assert_eq!(back.len(), s.len());
        let err = back
            .iter()
            .zip(&s)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f32::max);
        assert!(err < 1e-3, "{err}");

        // Stereo 44.1 kHz float file is converted to 16 kHz mono.
        let stereo = dir.path().join("s.wav");
        let spec = hound::WavSpec {
            channels: 2,
            sample_rate: 44_100,
            bits_per_sample: 32,
            sample_format: hound::SampleFormat::Float,
        };
        let mut w = hound::WavWriter::create(&stereo, spec).unwrap();
        for v in sine(440.0, 44_100, 1.0) {
            w.write_sample(v).unwrap();
            w.write_sample(v).unwrap();
        }
        w.finalize().unwrap();
        let mono = read_wav_16k(&stereo).unwrap();
        assert_eq!(mono.len(), 16_000);
        assert!((rms(&mono[1000..15_000]) - rms(&s)).abs() < 0.01);

        assert!(read_wav(&dir.path().join("missing.wav")).is_err());
    }
}
