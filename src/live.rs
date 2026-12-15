//! Live chunking: a long dictation is cut at pauses and decoded while the
//! user still speaks, so its text arrives soon after the recording stops.
//!
//! Live decoding reuses the whole-recording path piece by piece: the speech
//! segments come from the same Silero probabilities and segmentation rule
//! (here fed while recording), a chunk ends where [`plan_pause_chunks`]
//! would cut the whole recording, and it is decoded with the same context
//! and word ownership. A cut is taken only once later audio cannot change
//! it. At the stop the plan of the whole recording is made again, every
//! chunk decoded live that matches it is kept and the rest is decoded then.
//! Anything that goes wrong sends the recording down the whole-recording
//! path instead.

use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{bail, Result};

use crate::audio::{self, MODEL_RATE};
use crate::config::{Profile, VadConfig};
use crate::pipeline::{
    SpeechDetector, SpeechStream, TranscribeRequest, Transcriber, Transcription,
};
use crate::speech::{
    cut_score, extract_speech, join_text, merge_segments, plan_pause_chunks, with_context, Pause,
    PauseCuts, SpeechAudio,
};

// ---------------------------------------------------------------------------
// Speech segments from VAD probabilities
// ---------------------------------------------------------------------------

/// The `vad` settings in samples: how speech probabilities, one per frame,
/// become speech segments.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VadParams {
    /// Samples per probability.
    pub frame: usize,
    threshold: f64,
    /// Inside speech, a frame below this is silence.
    neg_threshold: f64,
    /// Segments up to this length are dropped.
    min_speech: f64,
    /// Silence this long ends a segment.
    min_silence: f64,
    /// Audio kept on both sides of a segment.
    pad: usize,
}

impl VadParams {
    /// The engine's resolution of `vad` (transcribe.cpp's
    /// `resolve_vad_params`): thresholds as given, durations at 16 kHz.
    pub fn new(config: &VadConfig, frame: usize) -> VadParams {
        let samples = |ms: u32| (u64::from(MODEL_RATE) * u64::from(ms)) as f64 / 1000.0;
        VadParams {
            frame: frame.max(1),
            threshold: config.threshold,
            neg_threshold: (config.threshold - 0.15).max(0.01),
            min_speech: samples(config.min_speech_ms),
            min_silence: samples(config.min_silence_ms),
            pad: samples(config.padding_ms) as usize,
        }
    }
}

/// Segments the probabilities show so far: those that ended, unpadded, and
/// the start of the one still going on.
struct RawSegments {
    closed: Vec<Range<usize>>,
    open: Option<usize>,
}

/// Silero's `get_speech_timestamps` before padding, as transcribe.cpp ports
/// it (`vad_probs_to_segments`, without a longest segment). Each closed
/// segment is final: later probabilities do not change it.
fn raw_segments(probs: &[f32], p: &VadParams) -> RawSegments {
    let mut closed = Vec::new();
    let mut open: Option<usize> = None;
    // Where the silence inside the open segment began; 0 = none.
    let mut temp_end = 0usize;
    for (i, &prob) in probs.iter().enumerate() {
        let prob = f64::from(prob);
        let at = i * p.frame;
        if prob >= p.threshold && temp_end != 0 {
            temp_end = 0;
        }
        if prob >= p.threshold && open.is_none() {
            open = Some(at);
            continue;
        }
        if let Some(start) = open.filter(|_| prob < p.neg_threshold) {
            if temp_end == 0 {
                temp_end = at;
            }
            if ((at - temp_end) as f64) < p.min_silence {
                continue;
            }
            if ((temp_end - start) as f64) > p.min_speech {
                closed.push(start..temp_end);
            }
            open = None;
            temp_end = 0;
        }
    }
    RawSegments { closed, open }
}

/// Pad sorted, separate segments as transcribe.cpp does: by `pad` on each
/// side, or by half the silence between two segments closer than `2 * pad`.
fn pad_segments(segments: &mut [Range<usize>], n_samples: usize, pad: usize) {
    let count = segments.len();
    for i in 0..count {
        if i == 0 {
            segments[0].start = segments[0].start.saturating_sub(pad);
        }
        if i + 1 < count {
            let silence = segments[i + 1].start - segments[i].end;
            if silence < 2 * pad {
                segments[i].end += silence / 2;
                segments[i + 1].start -= silence / 2;
            } else {
                segments[i].end = n_samples.min(segments[i].end + pad);
                segments[i + 1].start = segments[i + 1].start.saturating_sub(pad);
            }
        } else {
            segments[i].end = n_samples.min(segments[i].end + pad);
        }
    }
}

/// The speech segments of `n_samples` samples with these probabilities (the
/// last frame zero-padded): what the engine's VAD run returns for them.
pub fn speech_segments(probs: &[f32], n_samples: usize, p: &VadParams) -> Vec<Range<usize>> {
    let RawSegments { mut closed, open } = raw_segments(probs, p);
    if let Some(start) = open {
        if (n_samples.saturating_sub(start) as f64) > p.min_speech {
            closed.push(start..n_samples);
        }
    }
    pad_segments(&mut closed, n_samples, p.pad);
    closed
}

/// The speech segments of a recording that goes on, as far as later audio
/// cannot change them: padded segments plus the position up to which they
/// are final. `probs` covers the complete frames of the `n_samples` so far.
fn settled_segments(probs: &[f32], n_samples: usize, p: &VadParams) -> (Vec<Range<usize>>, usize) {
    let RawSegments { mut closed, open } = raw_segments(probs, p);
    let Some(last_end) = closed.last().map(|s| s.end) else {
        return (Vec::new(), 0);
    };
    pad_segments(&mut closed, n_samples, p.pad);
    // The padding after the last segment depends on where the next one
    // starts; it is known once that cannot be closer than twice the padding.
    let next_start = open.unwrap_or(probs.len() * p.frame);
    let end = if next_start >= last_end + 2 * p.pad {
        last_end + p.pad
    } else {
        last_end
    };
    if let Some(last) = closed.last_mut() {
        last.end = end;
    }
    (closed, end)
}

/// The speech-only audio of a recording that goes on, extended as the VAD
/// probabilities arrive; it is always a prefix of what
/// [`extract_speech`] makes of the whole recording.
#[derive(Debug, Default)]
struct LiveSpeech {
    /// The recording so far, 16 kHz mono.
    raw: Vec<f32>,
    probs: Vec<f32>,
    speech: SpeechAudio,
    /// Raw samples up to which `speech` is final.
    settled: usize,
}

impl LiveSpeech {
    /// Add probabilities that start at frame `first`.
    fn add_probs(&mut self, first: usize, probs: Vec<f32>) -> Result<()> {
        if first > self.probs.len() {
            bail!(
                "VAD skipped frames {} to {first}",
                self.probs.len().saturating_sub(1)
            );
        }
        self.probs.truncate(first);
        self.probs.extend(probs);
        Ok(())
    }

    /// Extend `speech` by what became final.
    fn update(&mut self, params: &VadParams) {
        let (segments, limit) = settled_segments(&self.probs, self.raw.len(), params);
        if limit <= self.settled {
            return;
        }
        for segment in merge_segments(&segments, limit) {
            let start = segment.start.max(self.settled);
            if start >= segment.end {
                continue;
            }
            // A piece that does not continue the last one follows a pause.
            if start > self.settled && !self.speech.samples.is_empty() {
                self.speech.pauses.push(Pause {
                    at: self.speech.samples.len(),
                    len: start - self.settled,
                });
            }
            self.speech
                .samples
                .extend_from_slice(&self.raw[start..segment.end]);
            self.settled = segment.end;
        }
        self.settled = limit;
    }
}

// ---------------------------------------------------------------------------
// Cuts
// ---------------------------------------------------------------------------

/// How a model's long speech is cut and decoded.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LivePlan {
    pub cuts: PauseCuts,
    /// Samples of real audio decoded on each side of a chunk; 0 when the
    /// model's words are not timed.
    pub context: usize,
}

/// Where the chunk that starts at `start` ends, once that is certain: the
/// cut [`plan_pause_chunks`] makes there in every recording whose speech
/// begins with these `len` samples and `pauses`. `None` while the speech
/// still to come can change it.
pub fn settled_cut(start: usize, len: usize, pauses: &[Pause], cuts: &PauseCuts) -> Option<usize> {
    // Speech no longer than this is not cut at all.
    if len.saturating_sub(start) <= cuts.split_above().max(1) {
        return None;
    }
    let min = cuts.min.max(1);
    let earliest = start + min;
    let score = |p: &Pause| cut_score(p, start, cuts.target);
    // plan_pause_chunks takes the best score, and of equal ones the latest.
    let best_in = |range: Range<usize>| {
        pauses
            .iter()
            .filter(|p| range.contains(&p.at))
            .max_by(|a, b| score(a).total_cmp(&score(b)).then(a.at.cmp(&b.at)))
    };
    let hard_cut = start + cuts.max.max(1);
    if hard_cut + min <= len {
        // Every pause that can end this chunk is known, and so is that the
        // speech goes on long enough for a hard cut.
        let best = best_in(earliest..start + cuts.max + 1);
        return Some(best.map_or(hard_cut, |p| p.at));
    }
    // A pause up to `len - min` leaves enough speech after it in any case.
    let sure_latest = (start + cuts.max).min(len.saturating_sub(min));
    let best = best_in(earliest..sure_latest + 1)?;
    let to_beat = score(best);
    // Later pauses compete if the speech goes on long enough: those known
    // already, and any still to come (at `len` or later).
    let known_rival = pauses
        .iter()
        .filter(|p| p.at > sure_latest && p.at <= start + cuts.max)
        .any(|p| score(p) >= to_beat);
    if known_rival {
        return None;
    }
    if len <= start + cuts.max {
        // The best a pause still to come can score: a pause of a second
        // (or longer) at the target, or as close to it as it can be.
        let best_unknown = Pause {
            at: len.max(start + cuts.target),
            len: MODEL_RATE as usize,
        };
        if score(&best_unknown) >= to_beat {
            return None;
        }
    }
    Some(best.at)
}

// ---------------------------------------------------------------------------
// A live recording
// ---------------------------------------------------------------------------

/// A chunk decoded while recording, in samples of speech.
#[derive(Debug, Clone)]
struct DecodedChunk {
    own: Range<usize>,
    window: Range<usize>,
    part: Transcription,
}

/// What became of a live recording at its stop.
#[derive(Debug)]
pub enum LiveEnd {
    Transcribed(Transcription),
    /// Not cut while recording (short, or the plan could not be kept):
    /// transcribe the whole recording as usual.
    Whole(&'static str),
}

/// One recording decoded while it goes on.
pub struct LiveRecording {
    profile: Arc<Profile>,
    model: PathBuf,
    plan: LivePlan,
    stream: Box<dyn SpeechStream>,
    params: VadParams,
    speech: LiveSpeech,
    /// Chunks whose end is settled, in order; the first `decoded.len()` of
    /// them are decoded.
    chunks: Vec<Range<usize>>,
    decoded: Vec<DecodedChunk>,
    /// Seconds spent decoding while recording.
    busy_secs: f32,
}

fn request<'a>(profile: &'a Profile, samples: &'a [f32]) -> TranscribeRequest<'a> {
    TranscribeRequest {
        profile: &profile.name,
        samples,
        pauses: &[],
        speech_only: true,
        language: profile.language.as_deref(),
        translate: profile.translate,
        custom_words: &profile.custom_words,
    }
}

/// Whether two profiles ask a model for the same transcript.
pub fn same_transcript(a: &Profile, b: &Profile) -> bool {
    a.language == b.language && a.translate == b.translate && a.custom_words == b.custom_words
}

impl LiveRecording {
    /// Start decoding a recording for `profile` with `model` while it goes
    /// on; `None` when the model is not cut at pauses. Loads the model.
    pub fn start<E: Transcriber + SpeechDetector>(
        engine: &mut E,
        profile: Arc<Profile>,
        model: &Path,
    ) -> Result<Option<LiveRecording>> {
        let Some(plan) = engine.live_plan(model, &request(&profile, &[]))? else {
            return Ok(None);
        };
        let stream = engine.speech_stream()?;
        let params = stream.params();
        Ok(Some(LiveRecording {
            profile,
            model: model.to_path_buf(),
            plan,
            stream,
            params,
            speech: LiveSpeech::default(),
            chunks: Vec::new(),
            decoded: Vec::new(),
            busy_secs: 0.0,
        }))
    }

    /// Add recorded audio and settle the cuts it allows.
    pub fn feed(&mut self, samples: &[f32]) -> Result<()> {
        self.speech.raw.extend_from_slice(samples);
        let (first, probs) = self.stream.feed(samples)?;
        self.speech.add_probs(first, probs)?;
        self.speech.update(&self.params);
        let speech = &self.speech.speech;
        let mut start = self.chunks.last().map_or(0, |c| c.end);
        while let Some(cut) =
            settled_cut(start, speech.samples.len(), &speech.pauses, &self.plan.cuts)
        {
            self.chunks.push(start..cut);
            start = cut;
        }
        Ok(())
    }

    /// The window of a settled chunk: the chunk with context on both sides.
    fn window(&self, chunk: &Range<usize>) -> Range<usize> {
        with_context(chunk, usize::MAX, self.plan.context)
    }

    /// How many chunks were decoded so far.
    pub fn decoded(&self) -> usize {
        self.decoded.len()
    }

    /// Whether a chunk can be decoded now.
    pub fn ready(&self) -> bool {
        self.chunks
            .get(self.decoded.len())
            .is_some_and(|c| self.window(c).end <= self.speech.speech.samples.len())
    }

    /// Decode the next chunk, if one is ready.
    pub fn step<E: Transcriber>(&mut self, engine: &mut E) -> Result<()> {
        if !self.ready() {
            return Ok(());
        }
        let own = self.chunks[self.decoded.len()].clone();
        let window = self.window(&own);
        let started = std::time::Instant::now();
        let samples = &self.speech.speech.samples[window.clone()];
        let local = own.start - window.start..own.end - window.start;
        let part = engine.transcribe_part(&self.model, &request(&self.profile, samples), local)?;
        self.busy_secs += started.elapsed().as_secs_f32();
        log::debug!(
            "decoded the chunk at {:.1}s to {:.1}s of speech while recording",
            own.start as f32 / MODEL_RATE as f32,
            own.end as f32 / MODEL_RATE as f32
        );
        self.decoded.push(DecodedChunk { own, window, part });
        Ok(())
    }

    /// The recording stopped: `samples` is all of it, `profile` and `model`
    /// what it is transcribed with. Decodes what is left, reusing every
    /// chunk decoded live that the plan of the whole recording keeps.
    pub fn finish<E: Transcriber>(
        mut self,
        engine: &mut E,
        samples: &[f32],
        profile: &Profile,
        model: &Path,
    ) -> Result<LiveEnd> {
        if model != self.model || !same_transcript(profile, &self.profile) {
            return Ok(LiveEnd::Whole("the recording changed profile"));
        }
        let received = self.speech.raw.len();
        if samples.get(..received) != Some(&self.speech.raw[..]) {
            return Ok(LiveEnd::Whole(
                "the recording differs from the audio received",
            ));
        }
        if self.chunks.is_empty() {
            return Ok(LiveEnd::Whole("not cut while recording"));
        }

        // The speech of the whole recording, from the same probabilities.
        let (first, probs) = self.stream.feed(&samples[received..])?;
        self.speech.add_probs(first, probs)?;
        let (first, probs) = self.stream.flush()?;
        self.speech.add_probs(first, probs)?;
        if self.speech.probs.len() != samples.len().div_ceil(self.params.frame) {
            bail!(
                "VAD scored {} frames of {} samples",
                self.speech.probs.len(),
                samples.len()
            );
        }
        let segments = speech_segments(&self.speech.probs, samples.len(), &self.params);
        let speech = extract_speech(samples, &segments);
        let live = &self.speech.speech;
        let settled = live.samples.len();
        if speech.samples.get(..settled) != Some(&live.samples[..])
            || speech
                .pauses
                .iter()
                .take_while(|p| p.at < settled)
                .ne(&live.pauses)
        {
            bail!(
                "the speech found while recording differs from the speech of the whole recording"
            );
        }
        log::debug!(
            "VAD kept {:.2}s in {} segment(s)",
            audio::duration_secs(speech.samples.len(), MODEL_RATE),
            speech.pauses.len() + usize::from(!speech.samples.is_empty())
        );

        let total = speech.samples.len();
        let chunks = plan_pause_chunks(total, &speech.pauses, &self.plan.cuts);
        let context = if chunks.len() > 1 {
            self.plan.context
        } else {
            0
        };
        let mut text = String::new();
        let mut language = None;
        let (mut reused, mut tail_secs) = (0, 0.0f32);
        for (i, chunk) in chunks.iter().enumerate() {
            let window = with_context(chunk, total, context);
            let part = match self.decoded.get(i) {
                Some(d) if d.own == *chunk && d.window == window => {
                    reused += 1;
                    d.part.clone()
                }
                _ => {
                    let started = std::time::Instant::now();
                    let local = chunk.start - window.start..chunk.end - window.start;
                    let part = engine.transcribe_part(
                        model,
                        &request(profile, &speech.samples[window]),
                        local,
                    )?;
                    tail_secs += started.elapsed().as_secs_f32();
                    part
                }
            };
            if language.is_none() {
                language = part.language;
            }
            join_text(&mut text, &part.text);
        }
        log::debug!(
            "{} chunk(s): {reused} decoded while recording (in {:.1}s), {} after the stop (in {:.1}s)",
            chunks.len(),
            self.busy_secs,
            chunks.len() - reused,
            tail_secs
        );
        Ok(LiveEnd::Transcribed(Transcription {
            text: text.trim().to_string(),
            language,
        }))
    }
}

#[cfg(test)]
pub(crate) mod testing {
    //! A fake engine for live chunking: speech is where samples are
    //! positive, and a decoded part names the samples it was given.

    use super::*;
    use crate::speech::CONTEXT_SECS;

    pub const FRAME: usize = 512;

    pub fn vad_config() -> VadConfig {
        VadConfig {
            enabled: true,
            threshold: 0.5,
            min_speech_ms: 100,
            min_silence_ms: 300,
            padding_ms: 100,
        }
    }

    pub fn profile() -> Profile {
        Profile {
            name: "long".into(),
            shortcut: None,
            model: "/m.gguf".into(),
            activation: crate::config::Activation::PushToTalk,
            hold_threshold: std::time::Duration::from_millis(300),
            language: Some("en".into()),
            translate: false,
            custom_words: Vec::new(),
            post_process: None,
            output: crate::config::OutputConfig::default(),
        }
    }

    pub fn plan() -> LivePlan {
        let secs = |s: usize| s * MODEL_RATE as usize;
        LivePlan {
            cuts: PauseCuts {
                target: secs(20),
                max: secs(30),
                min: secs(5),
            },
            context: CONTEXT_SECS as usize * MODEL_RATE as usize,
        }
    }

    /// `secs` seconds of speech (positive samples) or silence (negative),
    /// each sample holding its position in the recording so that a decoded
    /// part can tell where its audio came from.
    pub fn recording(parts: &[(bool, f32)]) -> Vec<f32> {
        let mut out = Vec::new();
        for &(speech, secs) in parts {
            let n = (secs * MODEL_RATE as f32) as usize;
            for _ in 0..n {
                let at = out.len() as f32 + 1.0;
                out.push(if speech { at } else { -at });
            }
        }
        out
    }

    pub struct FakeStream {
        pub pending: Vec<f32>,
        pub frames: usize,
        pub fail_feed: bool,
    }

    impl FakeStream {
        fn score(&mut self, flush: bool) -> (usize, Vec<f32>) {
            let first = self.frames;
            if flush && !self.pending.is_empty() {
                self.pending
                    .resize(FRAME * self.pending.len().div_ceil(FRAME), 0.0);
            }
            let probs: Vec<f32> = self
                .pending
                .as_chunks::<FRAME>()
                .0
                .iter()
                .map(|f| {
                    if f.iter().sum::<f32>() > 0.0 {
                        1.0
                    } else {
                        0.0
                    }
                })
                .collect();
            self.pending.drain(..probs.len() * FRAME);
            self.frames += probs.len();
            (first, probs)
        }
    }

    impl SpeechStream for FakeStream {
        fn params(&self) -> VadParams {
            VadParams::new(&vad_config(), FRAME)
        }

        fn feed(&mut self, samples: &[f32]) -> Result<(usize, Vec<f32>)> {
            if self.fail_feed {
                bail!("the VAD broke");
            }
            self.pending.extend_from_slice(samples);
            Ok(self.score(false))
        }

        fn flush(&mut self) -> Result<(usize, Vec<f32>)> {
            Ok(self.score(true))
        }
    }

    /// Each decoded part reads `[first-last]`: the recording positions of
    /// the first and last sample of its own part.
    #[derive(Default)]
    pub struct FakeEngine {
        pub plan: Option<LivePlan>,
        /// (own part, length of the audio) of every part decoded.
        pub parts: Vec<(Range<usize>, usize)>,
        pub fail_part: bool,
        pub fail_feed: bool,
        /// Models loaded and how often idle ones were unloaded, for whoever
        /// drives the engine like the daemon's worker.
        pub loaded: Vec<PathBuf>,
        pub unloads: usize,
    }

    pub fn part_text(samples: &[f32], own: &Range<usize>) -> String {
        let own = &samples[own.clone()];
        format!("[{}-{}]", own[0], own[own.len() - 1])
    }

    impl Transcriber for FakeEngine {
        fn transcribe(&mut self, _model: &Path, r: &TranscribeRequest) -> Result<Transcription> {
            Ok(Transcription {
                text: format!("whole of {}", r.samples.len()),
                language: None,
            })
        }

        fn live_plan(&mut self, _model: &Path, _r: &TranscribeRequest) -> Result<Option<LivePlan>> {
            Ok(self.plan)
        }

        fn transcribe_part(
            &mut self,
            _model: &Path,
            r: &TranscribeRequest,
            own: Range<usize>,
        ) -> Result<Transcription> {
            if self.fail_part {
                bail!("the model broke");
            }
            self.parts.push((own.clone(), r.samples.len()));
            Ok(Transcription {
                text: part_text(r.samples, &own),
                language: Some("en".into()),
            })
        }
    }

    impl SpeechDetector for FakeEngine {
        fn speech_segments(&mut self, samples: &[f32]) -> Result<Vec<Range<usize>>> {
            let mut stream = FakeStream {
                pending: Vec::new(),
                frames: 0,
                fail_feed: false,
            };
            let (_, mut probs) = stream.feed(samples)?;
            probs.extend(stream.flush()?.1);
            Ok(speech_segments(&probs, samples.len(), &stream.params()))
        }

        fn speech_stream(&mut self) -> Result<Box<dyn SpeechStream>> {
            Ok(Box::new(FakeStream {
                pending: Vec::new(),
                frames: 0,
                fail_feed: self.fail_feed,
            }))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::testing::*;
    use super::*;

    fn secs(s: f32) -> usize {
        (s * MODEL_RATE as f32) as usize
    }

    /// A reference port of the native segmentation, written apart from
    /// `raw_segments`: one pass over all probabilities.
    fn reference_segments(probs: &[f32], n: usize, p: &VadParams) -> Vec<Range<usize>> {
        let mut out: Vec<(i64, i64)> = Vec::new();
        let (mut triggered, mut start, mut temp_end) = (false, 0i64, 0i64);
        for (i, &prob) in probs.iter().enumerate() {
            let (prob, cur) = (f64::from(prob), (i * p.frame) as i64);
            if prob >= p.threshold && temp_end != 0 {
                temp_end = 0;
            }
            if prob >= p.threshold && !triggered {
                triggered = true;
                start = cur;
                continue;
            }
            if prob < p.neg_threshold && triggered {
                if temp_end == 0 {
                    temp_end = cur;
                }
                if ((cur - temp_end) as f64) < p.min_silence {
                    continue;
                }
                if ((temp_end - start) as f64) > p.min_speech {
                    out.push((start, temp_end));
                }
                triggered = false;
                temp_end = 0;
            }
        }
        if triggered && ((n as i64 - start) as f64) > p.min_speech {
            out.push((start, n as i64));
        }
        let pad = p.pad as i64;
        for i in 0..out.len() {
            if i == 0 {
                out[0].0 = (out[0].0 - pad).max(0);
            }
            if i + 1 < out.len() {
                let silence = out[i + 1].0 - out[i].1;
                if silence < 2 * pad {
                    out[i].1 += silence / 2;
                    out[i + 1].0 = (out[i + 1].0 - silence / 2).max(0);
                } else {
                    out[i].1 = (n as i64).min(out[i].1 + pad);
                    out[i + 1].0 = (out[i + 1].0 - pad).max(0);
                }
            } else {
                out[i].1 = (n as i64).min(out[i].1 + pad);
            }
        }
        out.iter().map(|&(s, e)| s as usize..e as usize).collect()
    }

    /// Deterministic probabilities: runs of speech and silence of random
    /// lengths, with values on both sides of both thresholds.
    fn random_probs(seed: u32, frames: usize) -> Vec<f32> {
        let mut state = seed.max(1);
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state
        };
        let mut probs = Vec::new();
        while probs.len() < frames {
            let speech = next() % 2 == 0;
            let run = 1 + (next() % 40) as usize;
            for _ in 0..run {
                let jitter = (next() % 100) as f32 / 400.0;
                probs.push(if speech { 0.75 + jitter } else { jitter });
            }
        }
        probs.truncate(frames);
        probs
    }

    fn params() -> VadParams {
        VadParams::new(&vad_config(), FRAME)
    }

    #[test]
    fn segments_match_the_reference_port() {
        for seed in 1..200 {
            let probs = random_probs(seed, 600);
            // A partial last frame, and none.
            for n in [600 * FRAME, 599 * FRAME + 7] {
                assert_eq!(
                    speech_segments(&probs, n, &params()),
                    reference_segments(&probs, n, &params()),
                    "seed {seed}"
                );
            }
        }
    }

    #[test]
    fn settled_speech_is_a_prefix_of_the_final_speech() {
        // However the probabilities arrive, the speech settled so far is
        // the start of what the whole recording gives, and it grows.
        for seed in 1..60 {
            let frames = 900;
            let probs = random_probs(seed, frames);
            let raw: Vec<f32> = (0..frames * FRAME).map(|i| i as f32).collect();
            let full = extract_speech(&raw, &speech_segments(&probs, raw.len(), &params()));
            let mut live = LiveSpeech::default();
            let mut fed = 0;
            let mut step = 1 + seed as usize % 7;
            while fed < frames {
                let to = (fed + step).min(frames);
                live.raw.extend_from_slice(&raw[fed * FRAME..to * FRAME]);
                live.add_probs(fed, probs[fed..to].to_vec()).unwrap();
                let before = live.speech.samples.len();
                live.update(&params());
                assert!(live.speech.samples.len() >= before);
                let s = &live.speech;
                assert_eq!(
                    s.samples[..],
                    full.samples[..s.samples.len()],
                    "seed {seed}"
                );
                let full_pauses: Vec<Pause> = full
                    .pauses
                    .iter()
                    .copied()
                    .take_while(|p| p.at < s.samples.len())
                    .collect();
                assert_eq!(s.pauses, full_pauses, "seed {seed}");
                fed = to;
                step = 1 + (step * 7 + 3) % 31;
            }
            // Speech settles while the recording goes on, not only at its end.
            assert!(
                live.speech.samples.len() > full.samples.len() / 2,
                "seed {seed}"
            );
        }
    }

    fn pauses_at(list: &[(f32, f32)]) -> Vec<Pause> {
        list.iter()
            .map(|&(at, len)| Pause {
                at: secs(at),
                len: secs(len),
            })
            .collect()
    }

    #[test]
    fn a_cut_settles_at_the_pause_the_whole_plan_takes() {
        let cuts = plan().cuts;
        // A pause of a second near the target: certain as soon as the
        // speech is long enough to be cut (25 s) and nothing still to come
        // can score better, well before the longest chunk is reached.
        let pauses = pauses_at(&[(8.0, 0.4), (19.0, 1.0)]);
        assert_eq!(settled_cut(0, secs(20.0), &pauses, &cuts), None);
        assert_eq!(settled_cut(0, secs(25.0), &pauses, &cuts), None);
        assert_eq!(settled_cut(0, secs(25.5), &pauses, &cuts), Some(secs(19.0)));

        // A short pause can be beaten by one still to come, until a later
        // one would be too far past the target.
        let pauses = pauses_at(&[(19.0, 0.3)]);
        assert_eq!(settled_cut(0, secs(27.5), &pauses, &cuts), None);
        assert_eq!(settled_cut(0, secs(28.0), &pauses, &cuts), Some(secs(19.0)));

        // A known pause that ends the chunk only if enough speech follows
        // it: the cut waits until that is certain.
        let pauses = pauses_at(&[(19.0, 0.3), (24.0, 1.0)]);
        assert_eq!(settled_cut(0, secs(28.0), &pauses, &cuts), None);
        assert_eq!(
            plan_pause_chunks(secs(28.5), &pauses, &cuts)[0],
            0..secs(19.0)
        );
        assert_eq!(settled_cut(0, secs(29.0), &pauses, &cuts), Some(secs(24.0)));
        for total in [secs(29.0), secs(41.0), secs(80.0)] {
            assert_eq!(plan_pause_chunks(total, &pauses, &cuts)[0], 0..secs(24.0));
        }
    }

    #[test]
    fn speech_without_a_pause_is_cut_hard_at_the_longest_chunk() {
        let cuts = plan().cuts;
        assert_eq!(settled_cut(0, secs(34.0), &[], &cuts), None);
        assert_eq!(settled_cut(0, secs(35.0), &[], &cuts), Some(secs(30.0)));
        assert_eq!(plan_pause_chunks(secs(35.0), &[], &cuts)[0], 0..secs(30.0));
        // From a later start, the same.
        let start = secs(30.0);
        assert_eq!(settled_cut(start, secs(64.0), &[], &cuts), None);
        assert_eq!(settled_cut(start, secs(65.0), &[], &cuts), Some(secs(60.0)));
    }

    #[test]
    fn short_speech_is_never_cut_live() {
        let cuts = plan().cuts;
        let pauses = pauses_at(&[(10.0, 1.0)]);
        // Up to split_above (25 s) the whole plan does not cut.
        assert_eq!(settled_cut(0, cuts.split_above(), &pauses, &cuts), None);
        assert_eq!(
            plan_pause_chunks(cuts.split_above(), &pauses, &cuts).len(),
            1
        );
    }

    #[test]
    fn settled_cuts_agree_with_the_whole_plan_for_any_continuation() {
        // Random pauses; the speech is known up to `len`, then goes on to
        // any `total` with any further pauses: a cut settled at `len` is the
        // cut of every such recording.
        let cuts = plan().cuts;
        let mut state = 7u32;
        let mut next = move |n: u32| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state % n
        };
        let mut settled = 0;
        for _ in 0..3000 {
            let len = secs(10.0 + next(50) as f32);
            let mut pauses: Vec<Pause> = (0..next(8))
                .map(|_| Pause {
                    at: secs(next(len as u32 / MODEL_RATE) as f32),
                    len: secs(next(15) as f32 / 10.0),
                })
                .collect();
            pauses.sort_by_key(|p| p.at);
            pauses.dedup_by_key(|p| p.at);
            let Some(cut) = settled_cut(0, len, &pauses, &cuts) else {
                continue;
            };
            settled += 1;
            for _ in 0..10 {
                let total = len + secs(next(40) as f32);
                let mut all = pauses.clone();
                for _ in 0..next(5) {
                    let at = len + next((total - len) as u32 + 1) as usize;
                    if all.last().is_none_or(|p| p.at < at) {
                        all.push(Pause {
                            at,
                            len: secs(next(15) as f32 / 10.0),
                        });
                    }
                }
                let whole = plan_pause_chunks(total, &all, &cuts);
                assert_eq!(whole[0], 0..cut, "len {len}, total {total}, pauses {all:?}");
            }
        }
        assert!(settled > 300, "only {settled} cuts settled");
    }

    fn live(engine: &mut FakeEngine) -> LiveRecording {
        LiveRecording::start(engine, Arc::new(profile()), Path::new("/m.gguf"))
            .unwrap()
            .unwrap()
    }

    /// Feed `samples` in pieces of 200 ms, decoding whatever is ready.
    fn record(recording: &mut LiveRecording, engine: &mut FakeEngine, samples: &[f32]) {
        for piece in samples.chunks(3200) {
            recording.feed(piece).unwrap();
            while recording.ready() {
                recording.step(engine).unwrap();
            }
        }
    }

    /// What the whole-recording path decodes: the chunks of the final plan,
    /// each with its context, joined.
    fn whole_text(samples: &[f32]) -> (String, usize) {
        let mut engine = FakeEngine::default();
        let speech = extract_speech(samples, &engine.speech_segments(samples).unwrap());
        let total = speech.samples.len();
        let chunks = plan_pause_chunks(total, &speech.pauses, &plan().cuts);
        let context = if chunks.len() > 1 { plan().context } else { 0 };
        let mut text = String::new();
        for chunk in &chunks {
            let window = with_context(chunk, total, context);
            let own = chunk.start - window.start..chunk.end - window.start;
            join_text(&mut text, &part_text(&speech.samples[window], &own));
        }
        (text, chunks.len())
    }

    fn dictation() -> Vec<f32> {
        // About 100 s: sentences of 4 to 9 s with pauses of 0.4 to 1.5 s,
        // and one stretch of 40 s without a pause.
        let mut parts = Vec::new();
        for i in 0..14 {
            parts.push((true, 4.0 + (i * 7 % 6) as f32));
            parts.push((false, 0.4 + (i * 3 % 12) as f32 / 10.0));
            if i == 6 {
                parts.push((true, 40.0));
                parts.push((false, 1.0));
            }
        }
        recording(&parts)
    }

    #[test]
    fn live_decoding_gives_the_text_of_the_whole_path() {
        let samples = dictation();
        let (expected, chunks) = whole_text(&samples);
        assert!(chunks >= 5, "{chunks} chunks");

        let mut engine = FakeEngine {
            plan: Some(plan()),
            ..FakeEngine::default()
        };
        let mut recording = live(&mut engine);
        record(&mut recording, &mut engine, &samples);
        let while_recording = engine.parts.len();
        // Most chunks are decoded before the stop.
        assert!(
            while_recording >= chunks - 2,
            "{while_recording} of {chunks}"
        );

        let profile = recording.profile.clone();
        let end = recording
            .finish(&mut engine, &samples, &profile, Path::new("/m.gguf"))
            .unwrap();
        let LiveEnd::Transcribed(t) = end else {
            panic!("{end:?}")
        };
        assert_eq!(t.text, expected);
        assert_eq!(t.language.as_deref(), Some("en"));
        // Each chunk was decoded once.
        assert_eq!(engine.parts.len(), chunks);
    }

    #[test]
    fn a_short_dictation_takes_the_whole_path() {
        let samples = recording(&[(true, 8.0), (false, 1.0), (true, 9.0)]);
        let mut engine = FakeEngine {
            plan: Some(plan()),
            ..FakeEngine::default()
        };
        let mut recording = live(&mut engine);
        record(&mut recording, &mut engine, &samples);
        let profile = recording.profile.clone();
        let end = recording
            .finish(&mut engine, &samples, &profile, Path::new("/m.gguf"))
            .unwrap();
        assert!(matches!(end, LiveEnd::Whole(_)), "{end:?}");
        assert!(engine.parts.is_empty());
    }

    #[test]
    fn a_model_not_cut_at_pauses_is_not_decoded_live() {
        let mut engine = FakeEngine::default();
        let recording =
            LiveRecording::start(&mut engine, Arc::new(profile()), Path::new("/m.gguf")).unwrap();
        assert!(recording.is_none());
    }

    #[test]
    fn another_model_or_transcript_at_the_stop_takes_the_whole_path() {
        let samples = dictation();
        let mut engine = FakeEngine {
            plan: Some(plan()),
            ..FakeEngine::default()
        };
        let mut recording = live(&mut engine);
        record(&mut recording, &mut engine, &samples);
        let mut german = (*recording.profile).clone();
        german.language = Some("de".into());
        let end = recording
            .finish(&mut engine, &samples, &german, Path::new("/m.gguf"))
            .unwrap();
        assert!(matches!(end, LiveEnd::Whole(_)), "{end:?}");

        let mut recording = live(&mut engine);
        record(&mut recording, &mut engine, &samples);
        let profile = recording.profile.clone();
        let end = recording
            .finish(&mut engine, &samples, &profile, Path::new("/other.gguf"))
            .unwrap();
        assert!(matches!(end, LiveEnd::Whole(_)), "{end:?}");
    }

    #[test]
    fn audio_that_differs_from_what_was_fed_takes_the_whole_path() {
        let samples = dictation();
        let mut engine = FakeEngine {
            plan: Some(plan()),
            ..FakeEngine::default()
        };
        let mut recording = live(&mut engine);
        record(&mut recording, &mut engine, &samples);
        let mut changed = samples.clone();
        changed[100] = 0.0;
        let profile = recording.profile.clone();
        let end = recording
            .finish(&mut engine, &changed, &profile, Path::new("/m.gguf"))
            .unwrap();
        assert!(matches!(end, LiveEnd::Whole(_)), "{end:?}");
    }

    #[test]
    fn the_tail_is_decoded_at_the_stop() {
        // Stop right after a long stretch: chunks settled later are decoded
        // at the stop, with the same result.
        let samples = dictation();
        let cut = samples.len() * 3 / 5;
        let mut engine = FakeEngine {
            plan: Some(plan()),
            ..FakeEngine::default()
        };
        let mut recording = live(&mut engine);
        record(&mut recording, &mut engine, &samples[..cut]);
        let profile = recording.profile.clone();
        let end = recording
            .finish(&mut engine, &samples, &profile, Path::new("/m.gguf"))
            .unwrap();
        let LiveEnd::Transcribed(t) = end else {
            panic!("{end:?}")
        };
        assert_eq!(t.text, whole_text(&samples).0);
    }

    #[test]
    fn failures_are_errors_for_the_caller_to_fall_back_on() {
        let samples = dictation();
        let mut engine = FakeEngine {
            plan: Some(plan()),
            fail_feed: true,
            ..FakeEngine::default()
        };
        let mut recording = live(&mut engine);
        assert!(recording.feed(&samples[..3200]).is_err());

        let mut engine = FakeEngine {
            plan: Some(plan()),
            ..FakeEngine::default()
        };
        let mut recording = live(&mut engine);
        let mut failed = false;
        engine.fail_part = true;
        for piece in samples.chunks(3200) {
            recording.feed(piece).unwrap();
            if recording.ready() {
                failed = recording.step(&mut engine).is_err();
                break;
            }
        }
        assert!(failed, "decoding a chunk failed");
    }
}
