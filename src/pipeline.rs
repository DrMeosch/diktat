//! One recording's journey: VAD → speech-to-text → text cleanup → optional
//! LLM post-processing → optional text filter → output. The stages are traits so the whole flow is
//! tested with fakes; the daemon plugs in the real engine, HTTP client and
//! desktop output.

use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Instant;

use anyhow::{anyhow, bail, Context, Result};

use crate::audio::{self, MODEL_RATE};
use crate::config::{OutputConfig, PostProcessSpec, Profile, TextConfig};
use crate::live::{LiveEnd, LivePlan, LiveRecording, VadParams};
use crate::notify::{self, Notice, Notifier};
use crate::speech::{self, Pause, SpeechAudio};
use crate::{filter, text};

/// What a model is asked to do with one piece of audio.
#[derive(Debug, Clone, PartialEq)]
pub struct TranscribeRequest<'a> {
    /// The profile the recording is for, for messages.
    pub profile: &'a str,
    /// 16 kHz mono.
    pub samples: &'a [f32],
    /// Where VAD removed silence: the preferred cut points if the audio is
    /// chunked.
    pub pauses: &'a [Pause],
    /// VAD removed the silence, so no long stretch of the audio is without
    /// words: a long gap between the words of a run means the model skipped
    /// speech.
    pub speech_only: bool,
    pub language: Option<&'a str>,
    pub translate: bool,
    pub custom_words: &'a [String],
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct Transcription {
    pub text: String,
    /// The language of `text` (English for a translation), when known.
    pub language: Option<String>,
}

pub trait Transcriber {
    fn transcribe(&mut self, model: &Path, request: &TranscribeRequest) -> Result<Transcription>;

    /// How `model` cuts long speech at pauses for `request` (whose samples
    /// do not matter), so that a recording can be decoded while it goes on;
    /// `None` when the model takes long speech some other way. May load the
    /// model.
    fn live_plan(
        &mut self,
        _model: &Path,
        _request: &TranscribeRequest,
    ) -> Result<Option<LivePlan>> {
        Ok(None)
    }

    /// Decode one chunk of speech cut at pauses exactly as [`transcribe`]
    /// does: `request.samples` holds the chunk's own part `own` and the
    /// context around it. Returns the text the chunk adds to the transcript.
    ///
    /// [`transcribe`]: Transcriber::transcribe
    fn transcribe_part(
        &mut self,
        _model: &Path,
        _request: &TranscribeRequest,
        _own: Range<usize>,
    ) -> Result<Transcription> {
        Err(anyhow!("this engine cannot decode parts of a recording"))
    }
}

pub trait SpeechDetector {
    /// Speech segments of 16 kHz mono audio, in samples.
    fn speech_segments(&mut self, samples: &[f32]) -> Result<Vec<Range<usize>>>;

    /// Speech detection for audio that arrives piece by piece.
    fn speech_stream(&mut self) -> Result<Box<dyn SpeechStream>> {
        Err(anyhow!("this engine cannot detect speech in a stream"))
    }
}

/// Speech probabilities of audio fed piece by piece: on the CPU they equal
/// those [`SpeechDetector::speech_segments`] derives its segments from.
pub trait SpeechStream {
    /// Samples per probability and how probabilities become segments.
    fn params(&self) -> VadParams;
    /// Add 16 kHz mono audio. Returns the index of the first frame scored
    /// and the probabilities of the frames the audio completed.
    fn feed(&mut self, samples: &[f32]) -> Result<(usize, Vec<f32>)>;
    /// End of the audio: score the last, partial frame (zero-padded).
    fn flush(&mut self) -> Result<(usize, Vec<f32>)>;
}

pub trait PostProcessor {
    fn post_process(&self, spec: &PostProcessSpec, transcript: &str) -> Result<String>;
}

pub trait TextSink {
    fn emit(&mut self, text: &str, output: &OutputConfig, profile: &str) -> Result<()>;
}

impl<T: TextSink + ?Sized> TextSink for Box<T> {
    fn emit(&mut self, text: &str, output: &OutputConfig, profile: &str) -> Result<()> {
        (**self).emit(text, output, profile)
    }
}

/// One output shared by threads, used by one at a time: what one thread
/// pastes is not mixed up with what another does.
impl<T: TextSink + ?Sized> TextSink for Arc<Mutex<T>> {
    fn emit(&mut self, text: &str, output: &OutputConfig, profile: &str) -> Result<()> {
        // A thread that panicked while delivering left nothing half done
        // that matters to the next delivery.
        self.lock()
            .unwrap_or_else(PoisonError::into_inner)
            .emit(text, output, profile)
    }
}

/// Error a [`Transcriber`] returns when a run was aborted by a user cancel.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Cancelled;

impl std::fmt::Display for Cancelled {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("transcription cancelled")
    }
}

impl std::error::Error for Cancelled {}

/// Shared cancellation generation: a job is stale once the counter moved past
/// the value it was created with.
#[derive(Debug, Clone, Default)]
pub struct CancelFlag(Arc<AtomicU64>);

impl CancelFlag {
    pub fn current(&self) -> u64 {
        self.0.load(Ordering::SeqCst)
    }

    pub fn cancel_all(&self) {
        self.0.fetch_add(1, Ordering::SeqCst);
    }

    pub fn is_stale(&self, generation: u64) -> bool {
        self.current() != generation
    }
}

#[derive(Debug, Clone)]
pub struct Job {
    pub id: u64,
    pub profile: Arc<Profile>,
    pub model_path: PathBuf,
    /// The recording, 16 kHz mono.
    pub samples: Vec<f32>,
    /// [`CancelFlag::current`] at the time the recording was queued.
    pub generation: u64,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Outcome {
    /// Text was handed to the output.
    Delivered {
        text: String,
        /// The transcript before LLM post-processing.
        raw: String,
        post_processed: bool,
    },
    /// The text was produced but the output failed to deliver it, wholly or
    /// in part. It is still the last transcript.
    DeliveryFailed {
        text: String,
        error: String,
    },
    /// VAD found no speech, the recording was empty, or the transcript was
    /// only one of `text.silence_phrases`.
    NoSpeech,
    /// The model returned nothing usable.
    EmptyTranscript,
    Cancelled,
}

#[derive(Debug, Clone)]
pub struct PipelineSettings {
    pub vad_enabled: bool,
    pub text: TextConfig,
    /// Keep each recording as a WAV file (debugging aid).
    pub save_audio: Option<SaveAudio>,
}

/// Where `--save-audio` keeps the recordings, readable by their owner only.
#[derive(Debug, Clone, PartialEq)]
pub struct SaveAudio {
    pub dir: PathBuf,
    /// Start of every file name: the time the daemon started, so that runs
    /// do not overwrite each other's recordings.
    pub prefix: String,
}

impl SaveAudio {
    /// Create `dir` (mode 700) or check that it is private enough to hold
    /// recordings: owned by this user and writable by no one else.
    pub fn new(dir: PathBuf) -> Result<SaveAudio> {
        use std::os::unix::fs::{DirBuilderExt, MetadataExt};
        std::fs::DirBuilder::new()
            .recursive(true)
            .mode(0o700)
            .create(&dir)
            .with_context(|| format!("cannot create {}", dir.display()))?;
        let meta =
            std::fs::metadata(&dir).with_context(|| format!("cannot read {}", dir.display()))?;
        if meta.uid() != rustix::process::geteuid().as_raw() {
            bail!(
                "{} belongs to another user; recordings must go to a directory of your own",
                dir.display()
            );
        }
        if meta.mode() & 0o022 != 0 {
            bail!(
                "other users can write to {}; recordings must go to a private directory \
                 (`chmod 700 {}`)",
                dir.display(),
                dir.display()
            );
        }
        let started = jiff::Timestamp::now().strftime("%Y%m%d-%H%M%S");
        Ok(SaveAudio {
            dir,
            prefix: format!("diktat-{started}"),
        })
    }

    /// Write recording `id` of `profile` (16 kHz mono) to a new file,
    /// readable by its owner only. An existing file or symbolic link of that
    /// name is left alone.
    pub fn save(&self, id: u64, profile: &str, samples: &[f32]) -> Result<PathBuf> {
        use std::os::unix::fs::OpenOptionsExt;
        let name = format!("{}-{:04}-{}.wav", self.prefix, id, profile);
        let path = self.dir.join(name);
        let file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(&path)
            .with_context(|| format!("cannot create {}", path.display()))?;
        audio::write_wav_to(file, samples, MODEL_RATE)
            .with_context(|| format!("cannot write {}", path.display()))?;
        Ok(path)
    }
}

/// Shortest audio handed to a model; shorter speech is padded with silence.
pub const MIN_MODEL_SAMPLES: usize = (MODEL_RATE as usize * 5) / 4;
/// Recordings shorter than this are treated as accidental key taps.
const MIN_RECORDING_SAMPLES: usize = MODEL_RATE as usize / 10;

/// Longest post-processing reply (in characters) accepted for a transcript:
/// clean-up and light rewriting stay far below it, a reply that runs on is
/// not what was dictated.
pub fn reply_limit(transcript: &str) -> usize {
    transcript.chars().count() * 4 + 200
}

pub struct Pipeline<E, P, S> {
    pub engine: E,
    pub post: P,
    pub sink: S,
    pub settings: PipelineSettings,
    pub cancel: CancelFlag,
    /// Where warnings about a dictation that went on differently than
    /// configured go, besides the log.
    pub notifier: Notifier,
}

impl<E, P, S> Pipeline<E, P, S>
where
    E: Transcriber + SpeechDetector,
    P: PostProcessor,
    S: TextSink,
{
    pub fn process(&mut self, job: &Job) -> Result<Outcome> {
        self.process_live(job, None)
    }

    /// [`process`](Self::process) a recording that `live` decoded in part
    /// while it went on. Should that fail, the whole recording is
    /// transcribed as usual.
    pub fn process_live(&mut self, job: &Job, live: Option<LiveRecording>) -> Result<Outcome> {
        let profile = &job.profile;
        let started = Instant::now();
        let (peak, rms) = audio::levels(&job.samples);
        log::debug!(
            "job {} [{}]: {:.2}s of audio, peak {:.3}, rms {:.4}",
            job.id,
            profile.name,
            audio::duration_secs(job.samples.len(), MODEL_RATE),
            peak,
            rms
        );
        if let Some(save) = &self.settings.save_audio {
            match save.save(job.id, &job.profile.name, &job.samples) {
                Ok(path) => log::debug!("job {}: saved {}", job.id, path.display()),
                Err(e) => log::warn!("job {}: cannot save recording: {e:#}", job.id),
            }
        }

        if self.cancel.is_stale(job.generation) {
            return Ok(Outcome::Cancelled);
        }
        if job.samples.len() < MIN_RECORDING_SAMPLES {
            log::debug!("job {}: recording too short, ignored", job.id);
            return Ok(Outcome::NoSpeech);
        }

        // 1-2. Voice activity detection and speech-to-text.
        let stt_started = Instant::now();
        let transcription = match self.speech_to_text(job, live) {
            Ok(Some(t)) => t,
            Ok(None) => return Ok(Outcome::NoSpeech),
            // The engine was aborted mid-run by a cancel.
            Err(e) if e.is::<Cancelled>() => return Ok(Outcome::Cancelled),
            Err(e) => return Err(e),
        };
        if self.cancel.is_stale(job.generation) {
            return Ok(Outcome::Cancelled);
        }
        log::debug!(
            "job {}: transcribed in {:.2}s (language: {}): {:?}",
            job.id,
            stt_started.elapsed().as_secs_f32(),
            transcription.language.as_deref().unwrap_or("n/a"),
            transcription.text
        );

        // 3. Text cleanup. What a model writes for silence, such as `Thank you
        // for watching.`, counts as no speech.
        // Fillers and the doubles kept depend on the language of the text:
        // the one the model reports, or else the profile's (which is not
        // the text's when translating).
        let settings = &self.settings.text;
        let language = transcription
            .language
            .as_deref()
            .or(profile.language.as_deref().filter(|_| !profile.translate));
        let cleanup = text::Cleanup::new(settings, language);
        let raw = text::clean_transcript(&transcription.text, &cleanup);
        let phrases = &settings.silence_phrases;
        if text::is_silence_phrase(&transcription.text, phrases) {
            log::debug!("job {}: dropped as one of text.silence_phrases", job.id);
            return Ok(Outcome::NoSpeech);
        }
        if raw.is_empty() {
            return Ok(Outcome::EmptyTranscript);
        }

        // 4. Optional LLM post-processing; on failure the raw transcript is used.
        let mut post_processed = false;
        let mut multi_line = false;
        let mut final_text = raw.clone();
        if let Some(spec) = &profile.post_process {
            let llm_started = Instant::now();
            let failed = match self.post.post_process(spec, &raw) {
                Ok(out) => {
                    log::debug!(
                        "job {}: post-processed by `{}` in {:.2}s: {:?}",
                        job.id,
                        spec.provider,
                        llm_started.elapsed().as_secs_f32(),
                        out
                    );
                    let out = text::output_text(&out, spec.multi_line);
                    let (length, limit) = (out.chars().count(), reply_limit(&raw));
                    if out.is_empty() {
                        Some(format!(
                            "post-processing with `{}` returned nothing; using the raw transcript",
                            spec.provider
                        ))
                    } else if length > limit {
                        Some(format!(
                            "post-processing with `{}` returned {length} characters for a \
                             transcript of {}; using the raw transcript",
                            spec.provider,
                            raw.chars().count()
                        ))
                    } else {
                        final_text = out;
                        post_processed = true;
                        multi_line = spec.multi_line;
                        None
                    }
                }
                Err(e) => Some(format!(
                    "post-processing with `{}` failed, using the raw transcript: {e:#}",
                    spec.provider
                )),
            };
            if let Some(why) = failed {
                log::warn!("{why}");
                self.notifier.notify(Notice::warning(
                    format!("Post-processing failed ({})", profile.name),
                    notify::without_text(
                        &why,
                        &raw,
                        &format!(
                            "post-processing with `{}` failed, using the raw transcript; the \
                             details are in the log",
                            spec.provider
                        ),
                    ),
                ));
            }
            if self.cancel.is_stale(job.generation) {
                return Ok(Outcome::Cancelled);
            }
        }

        // Whatever produced the text, it reaches the window without control
        // characters.
        let mut final_text = text::output_text(&final_text, multi_line);
        if final_text.is_empty() {
            return Ok(Outcome::EmptyTranscript);
        }

        // 5. Optional text filter; on failure the text is delivered unfiltered.
        let mut filtered = false;
        if let Some(spec) = &profile.output.filter {
            // The profile's line rule, whatever became of post-processing.
            let multi_line = profile.post_process.as_ref().is_some_and(|p| p.multi_line);
            let filter_started = Instant::now();
            log::debug!(
                "job {}: filtering with `{}`: {:?}",
                job.id,
                spec.program(),
                final_text
            );
            match filter::apply(spec, &profile.name, &final_text, multi_line) {
                Ok(out) => {
                    log::debug!(
                        "job {}: filtered in {:.2}s: {:?}",
                        job.id,
                        filter_started.elapsed().as_secs_f32(),
                        out
                    );
                    final_text = out;
                    filtered = true;
                }
                Err(e) => {
                    let why = format!(
                        "the text filter `{}` failed after {:.2}s, delivering the text \
                         unfiltered: {e:#}",
                        spec.program(),
                        filter_started.elapsed().as_secs_f32()
                    );
                    log::warn!("[{}] {why}", profile.name);
                    self.notifier.notify(Notice::warning(
                        format!("Text filter failed ({})", profile.name),
                        notify::without_text(
                            &why,
                            &final_text,
                            &format!(
                                "the text filter `{}` failed, delivering the text unfiltered; \
                                 the details are in the log",
                                spec.program()
                            ),
                        ),
                    ));
                }
            }
            if self.cancel.is_stale(job.generation) {
                return Ok(Outcome::Cancelled);
            }
        }

        // 6. Output.
        let mut out_text = final_text.clone();
        if profile.output.append_trailing_space {
            out_text.push(' ');
        }
        if let Err(e) = self.sink.emit(&out_text, &profile.output, &profile.name) {
            return Ok(Outcome::DeliveryFailed {
                text: final_text,
                error: format!("{e:#}"),
            });
        }
        let steps: Vec<&str> = [(post_processed, "post-processed"), (filtered, "filtered")]
            .into_iter()
            .filter_map(|(done, step)| done.then_some(step))
            .collect();
        log::info!(
            "[{}] {} chars in {:.2}s{}",
            profile.name,
            final_text.chars().count(),
            started.elapsed().as_secs_f32(),
            if steps.is_empty() {
                String::new()
            } else {
                format!(" ({})", steps.join(", "))
            }
        );
        Ok(Outcome::Delivered {
            text: final_text,
            raw,
            post_processed,
        })
    }

    /// The transcript of a job, `None` when it holds no speech.
    fn speech_to_text(
        &mut self,
        job: &Job,
        live: Option<LiveRecording>,
    ) -> Result<Option<Transcription>> {
        let profile = &job.profile;
        // Live decoding found its speech with the VAD.
        if let Some(live) = live.filter(|_| self.settings.vad_enabled) {
            match live.finish(&mut self.engine, &job.samples, profile, &job.model_path) {
                Ok(LiveEnd::Transcribed(t)) => return Ok(Some(t)),
                Ok(LiveEnd::Whole(why)) => {
                    log::debug!("job {}: {why}; transcribing the whole recording", job.id)
                }
                Err(e) if e.is::<Cancelled>() => return Err(e),
                // A failure costs time, not the dictation.
                Err(e) => log::warn!(
                    "decoding while recording failed, transcribing the whole recording: {e:#}"
                ),
            }
            if self.cancel.is_stale(job.generation) {
                return Err(anyhow!(Cancelled));
            }
        }

        // 1. Voice activity detection.
        let vad = if self.settings.vad_enabled {
            match self.engine.speech_segments(&job.samples) {
                Ok(segments) => {
                    let speech = speech::extract_speech(&job.samples, &segments);
                    log::debug!(
                        "job {}: VAD kept {:.2}s in {} segment(s)",
                        job.id,
                        audio::duration_secs(speech.samples.len(), MODEL_RATE),
                        speech.pauses.len() + usize::from(!speech.samples.is_empty())
                    );
                    Some(speech)
                }
                Err(e) => {
                    // A broken VAD must not cost the user their dictation.
                    log::warn!("VAD failed, transcribing the whole recording: {e:#}");
                    None
                }
            }
        } else {
            None
        };
        let speech_only = vad.is_some();
        let speech = vad.unwrap_or_else(|| SpeechAudio::whole(job.samples.clone()));
        if speech.samples.is_empty() {
            return Ok(None);
        }
        let SpeechAudio { samples, pauses } = speech;
        let samples = speech::pad_to_min(samples, MIN_MODEL_SAMPLES);

        // 2. Speech-to-text.
        if self.cancel.is_stale(job.generation) {
            return Err(anyhow!(Cancelled));
        }
        self.engine
            .transcribe(
                &job.model_path,
                &TranscribeRequest {
                    profile: &profile.name,
                    samples: &samples,
                    pauses: &pauses,
                    speech_only,
                    language: profile.language.as_deref(),
                    translate: profile.translate,
                    custom_words: &profile.custom_words,
                },
            )
            .map(Some)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{Activation, FilterConfig, OutputMethod};
    use anyhow::anyhow;
    use std::cell::RefCell;
    use std::rc::Rc;
    use std::sync::mpsc;
    use std::time::Duration;

    /// (model, sample count, pauses, language, translate, custom words,
    /// speech only)
    type TranscribeCall = (
        PathBuf,
        usize,
        Vec<Pause>,
        Option<String>,
        bool,
        Vec<String>,
        bool,
    );

    #[derive(Default)]
    struct Calls {
        transcribed: Vec<TranscribeCall>,
        emitted: Vec<(String, OutputMethod, String)>,
        llm: Vec<(String, String)>,
    }

    struct FakeEngine {
        calls: Rc<RefCell<Calls>>,
        segments: Result<Vec<Range<usize>>, String>,
        text: Result<String, String>,
        /// The language the model reports.
        language: Option<String>,
        cancel_during_transcribe: Option<CancelFlag>,
    }

    impl Transcriber for FakeEngine {
        fn transcribe(&mut self, model: &Path, r: &TranscribeRequest) -> Result<Transcription> {
            self.calls.borrow_mut().transcribed.push((
                model.to_path_buf(),
                r.samples.len(),
                r.pauses.to_vec(),
                r.language.map(str::to_string),
                r.translate,
                r.custom_words.to_vec(),
                r.speech_only,
            ));
            if let Some(flag) = &self.cancel_during_transcribe {
                flag.cancel_all();
            }
            match &self.text {
                Ok(t) => Ok(Transcription {
                    text: t.clone(),
                    language: self.language.clone(),
                }),
                Err(e) => Err(anyhow!(e.clone())),
            }
        }
    }

    impl SpeechDetector for FakeEngine {
        fn speech_segments(&mut self, _samples: &[f32]) -> Result<Vec<Range<usize>>> {
            self.segments.clone().map_err(|e| anyhow!(e))
        }
    }

    struct FakeLlm {
        calls: Rc<RefCell<Calls>>,
        reply: Result<String, String>,
        cancel_during_request: Option<CancelFlag>,
    }

    impl PostProcessor for FakeLlm {
        fn post_process(&self, spec: &PostProcessSpec, transcript: &str) -> Result<String> {
            self.calls
                .borrow_mut()
                .llm
                .push((spec.model.clone(), transcript.to_string()));
            if let Some(flag) = &self.cancel_during_request {
                flag.cancel_all();
            }
            self.reply.clone().map_err(|e| anyhow!(e))
        }
    }

    struct FakeSink {
        calls: Rc<RefCell<Calls>>,
        fail: bool,
    }

    impl TextSink for FakeSink {
        fn emit(&mut self, text: &str, output: &OutputConfig, profile: &str) -> Result<()> {
            if self.fail {
                return Err(anyhow!("xdotool missing"));
            }
            self.calls.borrow_mut().emitted.push((
                text.to_string(),
                output.method,
                profile.to_string(),
            ));
            Ok(())
        }
    }

    fn profile() -> Profile {
        Profile {
            name: "fast".into(),
            shortcut: None,
            model: "whisper-small".into(),
            activation: Activation::PushToTalk,
            hold_threshold: Duration::from_millis(300),
            language: Some("de".into()),
            translate: false,
            custom_words: vec!["MikroTik".into()],
            post_process: None,
            output: OutputConfig::default(),
        }
    }

    fn spec() -> PostProcessSpec {
        PostProcessSpec {
            provider: "local".into(),
            base_url: "http://x/v1".into(),
            api_key: None,
            model: "m".into(),
            prompt: "p".into(),
            timeout: Duration::from_secs(1),
            temperature: None,
            multi_line: false,
        }
    }

    type TestPipeline = Pipeline<FakeEngine, FakeLlm, FakeSink>;

    fn pipeline() -> (TestPipeline, Rc<RefCell<Calls>>) {
        let calls = Rc::new(RefCell::new(Calls::default()));
        let p = Pipeline {
            engine: FakeEngine {
                calls: calls.clone(),
                segments: Ok(vec![1_000..9_000, 20_000..30_000]),
                text: Ok("  hello   world ".into()),
                language: Some("en".into()),
                cancel_during_transcribe: None,
            },
            post: FakeLlm {
                calls: calls.clone(),
                reply: Ok("Hello, world.".into()),
                cancel_during_request: None,
            },
            sink: FakeSink {
                calls: calls.clone(),
                fail: false,
            },
            settings: PipelineSettings {
                vad_enabled: true,
                text: TextConfig::default(),
                save_audio: None,
            },
            cancel: CancelFlag::default(),
            notifier: Notifier::default(),
        };
        (p, calls)
    }

    /// The notices `p` sends from now on.
    fn listen(p: &mut TestPipeline) -> mpsc::Receiver<Notice> {
        let (notifier, notices) = Notifier::channel();
        p.notifier = notifier;
        notices
    }

    fn job(p: &TestPipeline, profile: Profile) -> Job {
        Job {
            id: 1,
            profile: Arc::new(profile),
            model_path: PathBuf::from("/models/m.gguf"),
            samples: vec![0.1; 32_000],
            generation: p.cancel.current(),
        }
    }

    #[test]
    fn happy_path_passes_profile_settings_through() {
        let (mut p, calls) = pipeline();
        let out = p.process(&job(&p, profile())).unwrap();
        assert_eq!(
            out,
            Outcome::Delivered {
                text: "hello world".into(),
                raw: "hello world".into(),
                post_processed: false
            }
        );
        let c = calls.borrow();
        // 8000 + 10000 speech samples, padded up to the 1.25 s minimum.
        assert_eq!(
            c.transcribed,
            vec![(
                PathBuf::from("/models/m.gguf"),
                20_000,
                vec![Pause {
                    at: 8_000,
                    len: 11_000
                }],
                Some("de".to_string()),
                false,
                vec!["MikroTik".to_string()],
                true
            )]
        );
        assert_eq!(
            c.emitted,
            vec![(
                "hello world".to_string(),
                OutputMethod::CtrlV,
                "fast".to_string()
            )]
        );
        assert!(c.llm.is_empty());
    }

    #[test]
    fn vad_disabled_sends_whole_recording() {
        let (mut p, calls) = pipeline();
        p.settings.vad_enabled = false;
        p.process(&job(&p, profile())).unwrap();
        let c = calls.borrow();
        assert_eq!(c.transcribed[0].1, 32_000);
        assert!(c.transcribed[0].2.is_empty());
        // The silence is still in the audio.
        assert!(!c.transcribed[0].6);
    }

    #[test]
    fn silence_is_not_transcribed() {
        let (mut p, calls) = pipeline();
        p.engine.segments = Ok(vec![]);
        assert_eq!(p.process(&job(&p, profile())).unwrap(), Outcome::NoSpeech);
        assert!(calls.borrow().transcribed.is_empty());
        assert!(calls.borrow().emitted.is_empty());
    }

    #[test]
    fn accidental_tap_is_ignored() {
        let (mut p, calls) = pipeline();
        let mut j = job(&p, profile());
        j.samples.truncate(800);
        assert_eq!(p.process(&j).unwrap(), Outcome::NoSpeech);
        assert!(calls.borrow().transcribed.is_empty());
    }

    #[test]
    fn vad_failure_falls_back_to_whole_recording() {
        let (mut p, calls) = pipeline();
        p.engine.segments = Err("vad model missing".into());
        assert!(matches!(
            p.process(&job(&p, profile())).unwrap(),
            Outcome::Delivered { .. }
        ));
        assert_eq!(calls.borrow().transcribed[0].1, 32_000);
        assert!(!calls.borrow().transcribed[0].6);
    }

    #[test]
    fn empty_transcript_types_nothing() {
        let (mut p, calls) = pipeline();
        p.engine.text = Ok("   ".into());
        assert_eq!(
            p.process(&job(&p, profile())).unwrap(),
            Outcome::EmptyTranscript
        );
        assert!(calls.borrow().emitted.is_empty());
    }

    #[test]
    fn engine_error_is_reported() {
        let (mut p, calls) = pipeline();
        p.engine.text = Err("model file not found".into());
        let err = p.process(&job(&p, profile())).unwrap_err();
        assert!(err.to_string().contains("model file not found"));
        assert!(calls.borrow().emitted.is_empty());
    }

    #[test]
    fn post_processing_replaces_text() {
        let (mut p, calls) = pipeline();
        let mut prof = profile();
        prof.post_process = Some(spec());
        prof.output.append_trailing_space = true;
        let out = p.process(&job(&p, prof)).unwrap();
        assert_eq!(
            out,
            Outcome::Delivered {
                text: "Hello, world.".into(),
                raw: "hello world".into(),
                post_processed: true
            }
        );
        let c = calls.borrow();
        assert_eq!(c.llm, vec![("m".to_string(), "hello world".to_string())]);
        assert_eq!(c.emitted[0].0, "Hello, world. ");
    }

    /// Every character `xdotool type` would press as a key other than a letter.
    fn is_key_press(c: char) -> bool {
        c.is_control() || c == '\u{2028}' || c == '\u{2029}'
    }

    #[test]
    fn a_reply_reaches_the_window_as_one_line_without_control_characters() {
        let (mut p, calls) = pipeline();
        p.post.reply = Ok("Hello\nrm -rf ~\r\tnow\u{1b}:q!\u{8}\u{2028}done\u{2029}".into());
        let mut prof = profile();
        prof.post_process = Some(spec());
        let out = p.process(&job(&p, prof)).unwrap();
        let emitted = calls.borrow().emitted[0].0.clone();
        assert!(!emitted.chars().any(is_key_press), "{emitted:?}");
        assert_eq!(emitted, "Hello rm -rf ~ now :q! done");
        assert!(matches!(out, Outcome::Delivered { text, .. } if text == emitted));
    }

    #[test]
    fn multi_line_profiles_keep_the_line_breaks_of_the_reply_only() {
        let (mut p, calls) = pipeline();
        p.post.reply = Ok("Dear team,\r\n\r\nthe \u{1b}build\tis green.\u{2028}Bye".into());
        let mut prof = profile();
        prof.post_process = Some(PostProcessSpec {
            multi_line: true,
            ..spec()
        });
        p.process(&job(&p, prof)).unwrap();
        let emitted = calls.borrow().emitted[0].0.clone();
        assert_eq!(emitted, "Dear team,\n\nthe build is green.\nBye");
    }

    #[test]
    fn a_transcript_keeps_no_control_characters_without_post_processing() {
        let (mut p, calls) = pipeline();
        p.engine.text = Ok("one\u{1b}two\u{8}three".into());
        p.process(&job(&p, profile())).unwrap();
        assert_eq!(calls.borrow().emitted[0].0, "one two three");
    }

    #[test]
    fn a_reply_far_longer_than_the_transcript_is_dropped() {
        let (mut p, calls) = pipeline();
        p.post.reply = Ok("hello world ".repeat(100));
        let mut prof = profile();
        prof.post_process = Some(spec());
        let out = p.process(&job(&p, prof)).unwrap();
        assert_eq!(
            out,
            Outcome::Delivered {
                text: "hello world".into(),
                raw: "hello world".into(),
                post_processed: false
            }
        );
        assert_eq!(calls.borrow().emitted[0].0, "hello world");
        // A reply up to the limit is used.
        let raw = "hello world";
        assert_eq!(reply_limit(raw), 4 * raw.len() + 200);
        let (mut p, calls) = pipeline();
        p.post.reply = Ok("x".repeat(reply_limit(raw)));
        let mut prof = profile();
        prof.post_process = Some(spec());
        p.process(&job(&p, prof)).unwrap();
        assert_eq!(calls.borrow().emitted[0].0.len(), reply_limit(raw));
    }

    #[test]
    fn post_processing_failure_keeps_raw_transcript() {
        let replies = [
            Err("connection refused".to_string()),
            Ok("  ".to_string()),
            Ok("\u{1b}\u{8}\n".to_string()),
        ];
        for reply in replies {
            let (mut p, calls) = pipeline();
            let notices = listen(&mut p);
            p.post.reply = reply.clone();
            let mut prof = profile();
            prof.post_process = Some(spec());
            let out = p.process(&job(&p, prof)).unwrap();
            assert_eq!(
                out,
                Outcome::Delivered {
                    text: "hello world".into(),
                    raw: "hello world".into(),
                    post_processed: false
                }
            );
            assert_eq!(calls.borrow().emitted[0].0, "hello world");
            // One warning, naming the provider and that the raw text was used.
            let notices: Vec<Notice> = notices.try_iter().collect();
            assert_eq!(notices.len(), 1, "{reply:?}");
            let notice = &notices[0];
            assert_eq!(notice.level, notify::Level::Warning);
            assert!(notice.summary.contains("Post-processing"), "{notice:?}");
            assert!(notice.summary.contains("fast"), "{notice:?}");
            assert!(notice.body.contains("`local`"), "{notice:?}");
            assert!(notice.body.contains("raw transcript"), "{notice:?}");
            assert!(!notice.body.contains("hello world"), "{notice:?}");
        }
    }

    #[test]
    fn a_post_processing_error_that_quotes_the_transcript_is_not_notified_with_it() {
        let (mut p, _) = pipeline();
        let notices = listen(&mut p);
        p.post.reply = Err("HTTP 400: cannot handle `hello world`".into());
        let mut prof = profile();
        prof.post_process = Some(spec());
        p.process(&job(&p, prof)).unwrap();
        let notice = notices.try_recv().unwrap();
        assert!(!notice.body.contains("hello world"), "{notice:?}");
        assert!(notice.body.contains("`local`"), "{notice:?}");
        assert!(notice.body.contains("log"), "{notice:?}");
    }

    #[test]
    fn a_dictation_as_configured_sends_no_notice() {
        let (mut p, _) = pipeline();
        let notices = listen(&mut p);
        let mut prof = profile();
        prof.post_process = Some(spec());
        prof.output.filter = sh_filter("cat", 5_000);
        p.process(&job(&p, prof)).unwrap();
        assert!(notices.try_recv().is_err());
    }

    fn sh_filter(script: &str, timeout_ms: u64) -> Option<FilterConfig> {
        Some(FilterConfig {
            command: vec!["sh".into(), "-c".into(), script.into()],
            timeout_ms,
        })
    }

    #[test]
    fn the_filter_rewrites_the_post_processed_text_before_output() {
        let (mut p, calls) = pipeline();
        let mut prof = profile();
        prof.post_process = Some(spec());
        prof.output.append_trailing_space = true;
        prof.output.filter = sh_filter(r#"sed "s/world/$DIKTAT_PROFILE/""#, 5_000);
        let out = p.process(&job(&p, prof)).unwrap();
        // What is delivered, and kept for `diktat last`, is the filtered text.
        assert_eq!(
            out,
            Outcome::Delivered {
                text: "Hello, fast.".into(),
                raw: "hello world".into(),
                post_processed: true
            }
        );
        let c = calls.borrow();
        // The LLM got the transcript before the filter changed it.
        assert_eq!(c.llm, vec![("m".to_string(), "hello world".to_string())]);
        assert_eq!(c.emitted[0].0, "Hello, fast. ");
    }

    #[test]
    fn the_filter_gets_the_cleaned_transcript_without_post_processing() {
        let (mut p, calls) = pipeline();
        p.engine.text = Ok("um hello world".into());
        p.settings.text.filler_words = vec!["um".into()];
        let mut prof = profile();
        prof.output.filter = sh_filter("cat; echo again", 5_000);
        p.process(&job(&p, prof)).unwrap();
        assert_eq!(calls.borrow().emitted[0].0, "hello world again");
    }

    #[test]
    fn the_filtered_text_keeps_line_breaks_only_where_replies_do() {
        let filter = sh_filter("printf 'one\\n\\ntwo\\r\\n\\033three\\n'", 5_000);
        for (multi_line, expected) in [(false, "one two three"), (true, "one\n\ntwo\nthree")] {
            let (mut p, calls) = pipeline();
            let mut prof = profile();
            prof.post_process = Some(PostProcessSpec {
                multi_line,
                ..spec()
            });
            prof.output.filter = filter.clone();
            p.process(&job(&p, prof)).unwrap();
            assert_eq!(calls.borrow().emitted[0].0, expected);
        }
        // Without post-processing the text is one line.
        let (mut p, calls) = pipeline();
        let mut prof = profile();
        prof.output.filter = filter;
        p.process(&job(&p, prof)).unwrap();
        assert_eq!(calls.borrow().emitted[0].0, "one two three");
    }

    #[test]
    fn a_failing_filter_delivers_the_text_unfiltered() {
        let missing = Some(FilterConfig {
            command: vec!["/nonexistent/diktat-filter".into()],
            timeout_ms: 1_000,
        });
        let filters = [
            sh_filter("cat >/dev/null; exit 1", 5_000),
            sh_filter("cat >/dev/null", 5_000),
            sh_filter("sleep 30", 200),
            sh_filter("printf '\\377'", 5_000),
            sh_filter("yes", 5_000),
            missing,
        ];
        for filter in filters {
            let (mut p, calls) = pipeline();
            let notices = listen(&mut p);
            let mut prof = profile();
            prof.post_process = Some(spec());
            prof.output.filter = filter.clone();
            let started = Instant::now();
            let out = p.process(&job(&p, prof)).unwrap();
            assert!(started.elapsed() < Duration::from_secs(5), "{filter:?}");
            assert_eq!(
                out,
                Outcome::Delivered {
                    text: "Hello, world.".into(),
                    raw: "hello world".into(),
                    post_processed: true
                },
                "{filter:?}"
            );
            assert_eq!(calls.borrow().emitted[0].0, "Hello, world.", "{filter:?}");
            // One warning that names the filter, without the text.
            let notices: Vec<Notice> = notices.try_iter().collect();
            assert_eq!(notices.len(), 1, "{filter:?}");
            let notice = &notices[0];
            assert_eq!(notice.level, notify::Level::Warning);
            assert!(notice.summary.contains("Text filter"), "{notice:?}");
            assert!(notice.body.contains("unfiltered"), "{notice:?}");
            assert!(!notice.body.contains("Hello, world."), "{notice:?}");
        }
    }

    #[test]
    fn a_cancel_while_the_filter_runs_types_nothing() {
        let (mut p, calls) = pipeline();
        let mut prof = profile();
        prof.output.filter = sh_filter("sleep 1; cat", 5_000);
        let j = job(&p, prof);
        let cancel = p.cancel.clone();
        let canceller = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(300));
            cancel.cancel_all();
        });
        assert_eq!(p.process(&j).unwrap(), Outcome::Cancelled);
        canceller.join().unwrap();
        assert!(calls.borrow().emitted.is_empty());
    }

    #[test]
    fn filler_words_are_removed_before_output() {
        let (mut p, calls) = pipeline();
        p.engine.text = Ok("Um, hello uh world".into());
        p.settings.text.filler_words = vec!["um".into(), "uh".into()];
        p.process(&job(&p, profile())).unwrap();
        assert_eq!(calls.borrow().emitted[0].0, "Hello world");
    }

    #[test]
    fn fillers_and_repeats_follow_the_language_of_the_text() {
        let (mut p, calls) = pipeline();
        p.settings.text.fillers.universal = Some(vec!["uh".into()]);
        p.settings.text.fillers.languages = [
            ("en".to_string(), vec!["um".to_string()]),
            ("de".to_string(), vec!["äh".to_string()]),
        ]
        .into();
        p.settings.text.repeats.min = 2;
        p.engine.text = Ok("Um, uh, äh, I I I think um drei".into());
        let cases = [
            // The language the model reports wins over the profile's.
            (Some("en"), Some("de"), false, "Äh, I think drei"),
            (Some("de"), None, false, "Um, I think um drei"),
            // Else the profile's, unless the text is a translation.
            (None, Some("de"), false, "Um, I think um drei"),
            (None, Some("en"), true, "Um, äh, I think um drei"),
            (None, None, false, "Um, äh, I think um drei"),
        ];
        for (reported, profile_language, translate, expected) in cases {
            p.engine.language = reported.map(str::to_string);
            let mut prof = profile();
            prof.language = profile_language.map(str::to_string);
            prof.translate = translate;
            p.process(&job(&p, prof)).unwrap();
            let emitted = calls.borrow_mut().emitted.pop().unwrap().0;
            assert_eq!(emitted, expected, "{reported:?} {profile_language:?}");
        }
    }

    #[test]
    fn a_silence_phrase_alone_types_nothing() {
        let (mut p, calls) = pipeline();
        p.settings.text.silence_phrases = vec!["Thank you for watching.".into()];
        for text in ["Thank you for watching!", " thank you for watching. "] {
            p.engine.text = Ok(text.into());
            let out = p.process(&job(&p, profile())).unwrap();
            assert_eq!(out, Outcome::NoSpeech, "{text}");
        }
        assert!(calls.borrow().emitted.is_empty());
        // The phrase inside longer speech is kept.
        p.engine.text = Ok("Thank you for watching the kids.".into());
        p.process(&job(&p, profile())).unwrap();
        let emitted = &calls.borrow().emitted;
        assert_eq!(emitted[0].0, "Thank you for watching the kids.");
    }

    #[test]
    fn cancelled_before_start_does_nothing() {
        let (mut p, calls) = pipeline();
        let j = job(&p, profile());
        p.cancel.cancel_all();
        assert_eq!(p.process(&j).unwrap(), Outcome::Cancelled);
        assert!(calls.borrow().transcribed.is_empty());
    }

    #[test]
    fn cancelled_during_transcription_types_nothing() {
        let (mut p, calls) = pipeline();
        p.engine.cancel_during_transcribe = Some(p.cancel.clone());
        let j = job(&p, profile());
        assert_eq!(p.process(&j).unwrap(), Outcome::Cancelled);
        assert_eq!(calls.borrow().transcribed.len(), 1);
        assert!(calls.borrow().emitted.is_empty());
        // A job queued after the cancel runs normally.
        p.engine.cancel_during_transcribe = None;
        assert!(matches!(
            p.process(&job(&p, profile())).unwrap(),
            Outcome::Delivered { .. }
        ));
    }

    #[test]
    fn engine_abort_counts_as_cancelled_not_failed() {
        struct Aborting;
        impl Transcriber for Aborting {
            fn transcribe(&mut self, _: &Path, _: &TranscribeRequest) -> Result<Transcription> {
                Err(anyhow::Error::new(Cancelled))
            }
        }
        impl SpeechDetector for Aborting {
            fn speech_segments(&mut self, s: &[f32]) -> Result<Vec<Range<usize>>> {
                Ok(vec![0..s.len()])
            }
        }
        let (p, calls) = pipeline();
        let j = job(&p, profile());
        let mut p = Pipeline {
            engine: Aborting,
            post: p.post,
            sink: p.sink,
            settings: p.settings,
            cancel: p.cancel,
            notifier: p.notifier,
        };
        assert_eq!(p.process(&j).unwrap(), Outcome::Cancelled);
        assert!(calls.borrow().emitted.is_empty());
    }

    #[test]
    fn short_speech_is_padded_to_the_shortest_audio_a_model_takes() {
        let (mut p, calls) = pipeline();
        p.engine.segments = Ok(vec![0..4_000]);
        p.process(&job(&p, profile())).unwrap();
        let c = calls.borrow();
        assert_eq!(c.transcribed[0].1, MIN_MODEL_SAMPLES);
        assert!(c.transcribed[0].2.is_empty());
    }

    #[test]
    fn segments_beyond_the_recording_are_cut_off_at_its_end() {
        let (mut p, calls) = pipeline();
        // 32 000 samples were recorded; the detector overshoots.
        p.engine.segments = Ok(vec![0..9_000, 20_000..99_999]);
        p.process(&job(&p, profile())).unwrap();
        let c = calls.borrow();
        assert_eq!(c.transcribed[0].1, 9_000 + 12_000);
        assert_eq!(
            c.transcribed[0].2,
            vec![Pause {
                at: 9_000,
                len: 11_000
            }]
        );
    }

    #[test]
    fn the_shortest_recording_that_is_not_a_tap_is_processed() {
        let (mut p, calls) = pipeline();
        let mut j = job(&p, profile());
        j.samples.truncate(MIN_RECORDING_SAMPLES);
        p.engine.segments = Ok(vec![0..MIN_RECORDING_SAMPLES]);
        assert!(matches!(p.process(&j).unwrap(), Outcome::Delivered { .. }));
        j.samples.truncate(MIN_RECORDING_SAMPLES - 1);
        assert_eq!(p.process(&j).unwrap(), Outcome::NoSpeech);
        assert_eq!(calls.borrow().transcribed.len(), 1);
    }

    #[test]
    fn language_translation_and_words_come_from_the_profile() {
        let (mut p, calls) = pipeline();
        let mut prof = profile();
        prof.language = None;
        prof.translate = true;
        prof.custom_words.clear();
        p.process(&job(&p, prof)).unwrap();
        let c = calls.borrow();
        assert_eq!(c.transcribed[0].3, None);
        assert!(c.transcribed[0].4);
        assert!(c.transcribed[0].5.is_empty());
    }

    #[test]
    fn output_settings_and_profile_name_reach_the_sink() {
        let (mut p, calls) = pipeline();
        let mut prof = profile();
        prof.name = "notes".into();
        prof.output.method = OutputMethod::ExternalScript;
        prof.output.append_trailing_space = true;
        p.process(&job(&p, prof)).unwrap();
        let expected = (
            "hello world ".to_string(),
            OutputMethod::ExternalScript,
            "notes".to_string(),
        );
        assert_eq!(calls.borrow().emitted, vec![expected]);
    }

    #[test]
    fn post_processing_gets_the_cleaned_transcript_and_its_reply_is_trimmed() {
        let (mut p, calls) = pipeline();
        p.engine.text = Ok(" um  hello   world ".into());
        p.settings.text.filler_words = vec!["um".into()];
        p.post.reply = Ok("\n  Hello, world.  \n".into());
        let mut prof = profile();
        prof.post_process = Some(spec());
        let out = p.process(&job(&p, prof)).unwrap();
        assert_eq!(
            out,
            Outcome::Delivered {
                text: "Hello, world.".into(),
                raw: "hello world".into(),
                post_processed: true
            }
        );
        assert_eq!(calls.borrow().llm[0].1, "hello world");
        assert_eq!(calls.borrow().emitted[0].0, "Hello, world.");
    }

    #[test]
    fn cancel_during_post_processing_types_nothing() {
        let (mut p, calls) = pipeline();
        p.post.cancel_during_request = Some(p.cancel.clone());
        let mut prof = profile();
        prof.post_process = Some(spec());
        assert_eq!(p.process(&job(&p, prof)).unwrap(), Outcome::Cancelled);
        assert_eq!(calls.borrow().llm.len(), 1);
        assert!(calls.borrow().emitted.is_empty());
    }

    #[test]
    fn a_recording_that_cannot_be_saved_is_still_transcribed() {
        let (mut p, calls) = pipeline();
        p.settings.save_audio = Some(SaveAudio {
            dir: PathBuf::from("/nonexistent/diktat"),
            prefix: "diktat".into(),
        });
        assert!(matches!(
            p.process(&job(&p, profile())).unwrap(),
            Outcome::Delivered { .. }
        ));
        assert_eq!(calls.borrow().emitted.len(), 1);
    }

    #[test]
    fn sink_error_is_reported_with_the_text() {
        let (mut p, _) = pipeline();
        p.sink.fail = true;
        assert!(matches!(
            p.process(&job(&p, profile())).unwrap(),
            Outcome::DeliveryFailed { text, .. } if !text.is_empty()
        ));
    }

    #[test]
    fn recordings_are_saved_for_their_owner_only() {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir().unwrap();
        let save = SaveAudio::new(dir.path().join("audio/new")).unwrap();
        for path in [dir.path().join("audio"), save.dir.clone()] {
            let mode = std::fs::metadata(&path).unwrap().permissions().mode();
            assert_eq!(mode & 0o777, 0o700, "{}", path.display());
        }
        let (mut p, _) = pipeline();
        p.settings.save_audio = Some(save.clone());
        p.process(&job(&p, profile())).unwrap();
        let file = save.dir.join(format!("{}-0001-fast.wav", save.prefix));
        let mode = std::fs::metadata(&file).unwrap().permissions().mode();
        assert_eq!(mode & 0o777, 0o600);
        let (samples, rate) = audio::read_wav(&file).unwrap();
        assert_eq!((samples.len(), rate), (32_000, MODEL_RATE));
    }

    #[test]
    fn recordings_never_follow_a_planted_link_or_overwrite_a_file() {
        let dir = tempfile::tempdir().unwrap();
        let save = SaveAudio::new(dir.path().join("audio")).unwrap();
        let victim = dir.path().join("victim.txt");
        std::fs::write(&victim, "precious").unwrap();
        let name = |id: u64| save.dir.join(format!("{}-{id:04}-fast.wav", save.prefix));
        std::os::unix::fs::symlink(&victim, name(1)).unwrap();
        std::fs::write(name(2), "older recording").unwrap();
        let (mut p, calls) = pipeline();
        p.settings.save_audio = Some(save.clone());
        for id in [1, 2] {
            let mut job = job(&p, profile());
            job.id = id;
            assert!(matches!(
                p.process(&job).unwrap(),
                Outcome::Delivered { .. }
            ));
        }
        assert_eq!(std::fs::read_to_string(&victim).unwrap(), "precious");
        assert_eq!(std::fs::read_to_string(name(2)).unwrap(), "older recording");
        assert_eq!(calls.borrow().emitted.len(), 2);
    }

    #[test]
    fn a_directory_others_can_write_to_is_refused_for_recordings() {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir().unwrap();
        let shared = dir.path().join("shared");
        std::fs::create_dir(&shared).unwrap();
        std::fs::set_permissions(&shared, std::fs::Permissions::from_mode(0o777)).unwrap();
        let err = SaveAudio::new(shared.clone()).unwrap_err().to_string();
        assert!(err.contains("other users can write"), "{err}");
        std::fs::set_permissions(&shared, std::fs::Permissions::from_mode(0o755)).unwrap();
        assert!(SaveAudio::new(shared).is_ok());
        // A directory of another user (root's /) is refused, unless the
        // tests run as root.
        if rustix::process::geteuid().as_raw() != 0 {
            let err = SaveAudio::new(PathBuf::from("/")).unwrap_err().to_string();
            assert!(err.contains("belongs to another user"), "{err}");
        }
    }
}
