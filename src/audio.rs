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

/// Write mono f32 samples as 16-bit PCM.
pub fn write_wav(path: &Path, samples: &[f32], rate: u32) -> Result<()> {
    let file =
        std::fs::File::create(path).with_context(|| format!("cannot create {}", path.display()))?;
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
    // The system default is what diktat uses unless a device is configured;
    // ALSA does not always include it in the enumeration below.
    let default = if input {
        host.default_input_device()
    } else {
        host.default_output_device()
    };
    if let Some(device) = default {
        if let Ok(config) = config_of(&device) {
            out.push(DeviceInfo {
                name: device_name(&device),
                is_default: true,
                config: describe(&config),
            });
        }
    }
    for device in host.devices().context("cannot enumerate audio devices")? {
        let Ok(config) = config_of(&device) else {
            continue;
        };
        let name = device_name(&device);
        if out.iter().any(|d| d.name == name) {
            continue;
        }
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

pub fn input_devices() -> Result<Vec<DeviceInfo>> {
    list_devices(true)
}

pub fn output_devices() -> Result<Vec<DeviceInfo>> {
    list_devices(false)
}

fn find_device(wanted: Option<&str>, input: bool) -> Result<cpal::Device> {
    let host = cpal::default_host();
    let kind = if input { "input" } else { "output" };
    match wanted
        .map(str::trim)
        .filter(|w| !w.is_empty() && *w != "default")
    {
        None => if input {
            host.default_input_device()
        } else {
            host.default_output_device()
        }
        .ok_or_else(|| anyhow!("no default audio {kind} device")),
        Some(wanted) => {
            let needle = wanted.to_lowercase();
            for device in host.devices().context("cannot enumerate audio devices")? {
                let usable = if input {
                    device.default_input_config().is_ok()
                } else {
                    device.default_output_config().is_ok()
                };
                if usable && device_name(&device).to_lowercase().contains(&needle) {
                    return Ok(device);
                }
            }
            bail!("no audio {kind} device matches `{wanted}` (see `diktat devices`)")
        }
    }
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
}

impl Recorder {
    pub fn new(device: Option<String>) -> Recorder {
        Recorder {
            device,
            active: None,
        }
    }

    pub fn is_recording(&self) -> bool {
        self.active.is_some()
    }

    pub fn start(&mut self) -> Result<()> {
        if self.active.is_some() {
            return Ok(());
        }
        let device = find_device(self.device.as_deref(), true)?;
        let supported = device
            .default_input_config()
            .context("cannot query microphone configuration")?;
        let format = supported.sample_format();
        let config: cpal::StreamConfig = supported.into();
        let channels = config.channels as usize;
        let rate = config.sample_rate;
        let buffer = Arc::new(Mutex::new(Vec::<f32>::with_capacity(rate as usize)));

        let stream = match format {
            SampleFormat::F32 => input_stream::<f32>(&device, config, channels, buffer.clone()),
            SampleFormat::I16 => input_stream::<i16>(&device, config, channels, buffer.clone()),
            SampleFormat::I32 => input_stream::<i32>(&device, config, channels, buffer.clone()),
            SampleFormat::U16 => input_stream::<u16>(&device, config, channels, buffer.clone()),
            SampleFormat::I8 => input_stream::<i8>(&device, config, channels, buffer.clone()),
            SampleFormat::U8 => input_stream::<u8>(&device, config, channels, buffer.clone()),
            SampleFormat::F64 => input_stream::<f64>(&device, config, channels, buffer.clone()),
            other => bail!("unsupported microphone sample format {other}"),
        }
        .with_context(|| format!("cannot open microphone `{}`", device_name(&device)))?;
        stream.play().context("cannot start microphone stream")?;
        log::debug!(
            "recording from `{}` at {rate} Hz, {channels} ch, {format}",
            device_name(&device)
        );
        self.active = Some(ActiveRecording {
            _stream: stream,
            buffer,
            resampler: StreamResampler::new(rate, MODEL_RATE),
            recorded: Vec::with_capacity(MODEL_RATE as usize * 30),
            taken: 0,
        });
        Ok(())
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

/// What the daemon needs from a microphone. [`Recorder`] is the real one;
/// the daemon's tests plug in a fake.
pub trait Microphone {
    fn start(&mut self) -> Result<()>;
    /// The 16 kHz mono samples captured since the previous call (or the
    /// start); empty when not recording.
    fn take_new(&mut self) -> Vec<f32>;
    /// Stop and return the whole recording as 16 kHz mono.
    fn stop(&mut self) -> Vec<f32>;
    fn discard(&mut self);
}

impl Microphone for Recorder {
    fn start(&mut self) -> Result<()> {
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
            if channels <= 1 {
                buf.extend(data.iter().map(|s| f32::from_sample(*s)));
            } else {
                buf.extend(data.chunks_exact(channels).map(|frame| {
                    frame.iter().map(|s| f32::from_sample(*s)).sum::<f32>() / channels as f32
                }));
            }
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
    let device = find_device(device, false)?;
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
