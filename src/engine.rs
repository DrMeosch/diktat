//! Speech-to-text through transcribe.cpp (the engine behind Handy): model
//! loading with a small LRU cache, language/translation options, chunking of
//! long recordings and Silero VAD.

use std::collections::BTreeSet;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use anyhow::{anyhow, bail, Context, Result};
use transcribe_cpp::{
    Backend, CancelToken, Capabilities, Feature, Model, ModelOptions, Role, RunExtension,
    RunOptions, Session, SessionOptions, Task, TimestampKind, VadOptions, VadSession,
    WhisperRunOptions,
};

use crate::audio::MODEL_RATE;
use crate::config::{BackendChoice, ChunkingConfig, VadConfig};
use crate::live::{LivePlan, VadParams};
use crate::pipeline::{
    Cancelled, SpeechDetector, SpeechStream, TranscribeRequest, Transcriber, Transcription,
    MIN_MODEL_SAMPLES,
};
use crate::speech::{
    extract_speech, join_text, lost_speech, own_words, pad_to_min, plan_chunks, plan_pause_chunks,
    recording_lost_speech, skips_speech, spaceless_script, with_context, Pause, PauseCuts,
    TimedWord, CONTEXT_SECS, MIN_CHUNK_SECS,
};

// ---------------------------------------------------------------------------
// Generic LRU cache (unit-tested without real models)
// ---------------------------------------------------------------------------

struct Entry<T> {
    key: PathBuf,
    value: T,
    last_used: Instant,
}

/// Keeps at most `max` loaded models, evicting the least recently used.
pub struct ModelCache<T> {
    max: usize,
    entries: Vec<Entry<T>>,
}

impl<T> ModelCache<T> {
    pub fn new(max: usize) -> ModelCache<T> {
        ModelCache {
            max: max.max(1),
            entries: Vec::new(),
        }
    }

    /// Return the cached value for `key`, loading it if needed. Older entries
    /// are dropped *before* loading so peak memory stays at `max` models.
    pub fn get_or_load(
        &mut self,
        key: &Path,
        now: Instant,
        load: impl FnOnce() -> Result<T>,
    ) -> Result<&mut T> {
        if let Some(i) = self.entries.iter().position(|e| e.key == key) {
            self.entries[i].last_used = now;
            return Ok(&mut self.entries[i].value);
        }
        while self.entries.len() >= self.max {
            let oldest = self
                .entries
                .iter()
                .enumerate()
                .min_by_key(|(_, e)| e.last_used)
                .map(|(i, _)| i)
                .expect("cache is not empty");
            let evicted = self.entries.remove(oldest);
            log::info!("unloading model {} (cache full)", evicted.key.display());
        }
        let value = load()?;
        self.entries.push(Entry {
            key: key.to_path_buf(),
            value,
            last_used: now,
        });
        Ok(&mut self.entries.last_mut().expect("just pushed").value)
    }

    /// Drop entries idle for at least `ttl`; returns their keys.
    pub fn evict_idle(&mut self, now: Instant, ttl: Duration) -> Vec<PathBuf> {
        let mut evicted = Vec::new();
        self.entries.retain(|e| {
            if now.duration_since(e.last_used) >= ttl {
                evicted.push(e.key.clone());
                false
            } else {
                true
            }
        });
        evicted
    }

    /// Keep at most `max` entries from now on, and only those `keep` accepts;
    /// returns the keys of the others. The least recently used go first.
    pub fn resize(&mut self, max: usize, keep: impl Fn(&Path) -> bool) -> Vec<PathBuf> {
        self.max = max.max(1);
        self.entries.sort_by_key(|e| std::cmp::Reverse(e.last_used));
        let mut kept = 0;
        let mut dropped = Vec::new();
        self.entries.retain(|e| {
            let stays = kept < self.max && keep(&e.key);
            if stays {
                kept += 1;
            } else {
                dropped.push(e.key.clone());
            }
            stays
        });
        dropped
    }

    pub fn keys(&self) -> Vec<PathBuf> {
        self.entries.iter().map(|e| e.key.clone()).collect()
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

// ---------------------------------------------------------------------------
// Language matching
// ---------------------------------------------------------------------------

/// Map a configured language (`de`, `pt-BR`) onto one of the codes a model
/// lists (`de`, `de-DE`, ...). `None` = the model does not list the language.
pub fn match_language(wanted: &str, supported: &[String]) -> Option<String> {
    let wanted = wanted.trim().to_ascii_lowercase().replace('_', "-");
    if wanted.is_empty() {
        return None;
    }
    let norm = |s: &str| s.to_ascii_lowercase().replace('_', "-");
    if let Some(exact) = supported.iter().find(|s| norm(s) == wanted) {
        return Some(exact.clone());
    }
    let base = wanted.split('-').next().unwrap_or(&wanted).to_string();
    // `de` matches `de-DE`; `de-AT` falls back to `de` or another `de-*`.
    supported
        .iter()
        .find(|s| norm(s) == base)
        .or_else(|| {
            supported
                .iter()
                .find(|s| norm(s).split('-').next() == Some(base.as_str()))
        })
        .cloned()
}

// ---------------------------------------------------------------------------
// Custom words
// ---------------------------------------------------------------------------

/// How a model takes a profile's `custom_words`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CustomWordsUse {
    /// As vocabulary terms the decoder is biased towards (Whisper, Parakeet
    /// TDT and RNN-T, Qwen3-ASR, ...).
    Vocabulary,
    /// As a Whisper initial prompt.
    Prompt,
    /// Not at all: the model takes neither.
    Ignored,
}

impl CustomWordsUse {
    /// The way a model with these features takes custom words.
    pub fn of(supports: impl Fn(Feature) -> bool) -> CustomWordsUse {
        if supports(Feature::Vocabulary) {
            CustomWordsUse::Vocabulary
        } else if supports(Feature::InitialPrompt) {
            CustomWordsUse::Prompt
        } else {
            CustomWordsUse::Ignored
        }
    }

    /// Pass a profile's `words` to the model in `run` this way. When the
    /// model ignores them, returns the warning for it the first time this
    /// `profile` is used with the model (`warned` holds those told).
    fn apply(
        self,
        profile: &str,
        words: &[String],
        model: &str,
        run: &mut RunOptions,
        warned: &mut BTreeSet<String>,
    ) -> Option<String> {
        if words.is_empty() {
            return None;
        }
        match self {
            CustomWordsUse::Vocabulary => run.vocabulary = words.to_vec(),
            CustomWordsUse::Prompt => {
                run.family = Some(RunExtension::Whisper(WhisperRunOptions {
                    initial_prompt: Some(words.join(", ")),
                    ..WhisperRunOptions::default()
                }))
            }
            CustomWordsUse::Ignored => {
                if warned.insert(profile.to_string()) {
                    return Some(ignored_custom_words(profile, model));
                }
            }
        }
        None
    }
}

/// The warning for a profile whose custom words its model cannot use.
pub fn ignored_custom_words(profile: &str, model: &str) -> String {
    format!(
        "profile `{profile}`: model {model} takes neither a vocabulary nor a prompt, \
         so its custom_words are ignored"
    )
}

/// How the model file at `path` takes custom words. Reads only the file's
/// header, not its weights, so it is quick and needs little memory.
pub fn custom_words_use(path: &Path) -> Result<CustomWordsUse> {
    let model = Model::load_with(
        path,
        &ModelOptions {
            backend: Backend::Cpu,
            metadata_only: true,
            ..ModelOptions::default()
        },
    )
    .with_context(|| format!("cannot read model {}", path.display()))?;
    Ok(CustomWordsUse::of(|feature| model.supports(feature)))
}

// ---------------------------------------------------------------------------
// Real engine
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct EngineOptions {
    pub backend: BackendChoice,
    pub threads: u32,
    pub max_loaded: usize,
    /// Path of the Silero VAD model (see `catalog::ensure_vad_model`).
    pub vad_model: PathBuf,
    pub vad: VadConfig,
    pub chunking: ChunkingConfig,
}

/// How a model copes with long audio.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LongAudio {
    /// One run takes at most this many samples; longer speech is cut to fit.
    Limit(usize),
    /// The model splits long audio itself (Whisper).
    Native,
    /// One run takes audio of any length (Parakeet), but a long run needs
    /// much more memory: long speech is cut at pauses.
    Unlimited,
}

impl LongAudio {
    /// `limit_ms` is the longest audio one run accepts, 0 for any length.
    fn of(limit_ms: i64, splits_itself: bool) -> LongAudio {
        match (limit_ms, splits_itself) {
            (_, true) => LongAudio::Native,
            (ms, false) if ms > 0 => {
                LongAudio::Limit((ms as usize).saturating_mul(MODEL_RATE as usize) / 1000)
            }
            _ => LongAudio::Unlimited,
        }
    }
}

/// `models.chunking` in samples; `None` when it is off.
fn pause_cuts(config: &ChunkingConfig) -> Option<PauseCuts> {
    let samples = |secs: u32| secs as usize * MODEL_RATE as usize;
    config.enabled.then(|| PauseCuts {
        target: samples(config.target_secs),
        max: samples(config.max_secs),
        min: samples(MIN_CHUNK_SECS),
    })
}

/// How one recording is cut and its pieces joined.
#[derive(Debug, Clone, PartialEq, Eq)]
struct ChunkPlan {
    chunks: Vec<Range<usize>>,
    /// Samples of real audio decoded on each side of a chunk, whose words
    /// are then kept by their time. 0 = the texts are joined as they are.
    context: usize,
}

/// Cut `total` samples for a model: to fit a model's limit as before; at
/// pauses for a model without one, with context when the model times its
/// words (and the words are those spoken, not a translation).
fn chunk_plan(
    total: usize,
    pauses: &[Pause],
    long_audio: LongAudio,
    cuts: Option<PauseCuts>,
    times_words: bool,
) -> ChunkPlan {
    match (long_audio, cuts) {
        (LongAudio::Limit(max), _) => ChunkPlan {
            chunks: plan_chunks(total, pauses, max, MIN_MODEL_SAMPLES),
            context: 0,
        },
        (LongAudio::Unlimited, Some(cuts)) => {
            let chunks = plan_pause_chunks(total, pauses, &cuts);
            let context = if chunks.len() > 1 && times_words {
                CONTEXT_SECS as usize * MODEL_RATE as usize
            } else {
                0
            };
            ChunkPlan { chunks, context }
        }
        _ => ChunkPlan {
            chunks: if total == 0 {
                Vec::new()
            } else {
                vec![0..total]
            },
            context: 0,
        },
    }
}

struct LoadedModel {
    // The session is declared first so it is dropped before the model handle.
    session: Session,
    _model: Model,
    /// The file name, for messages.
    name: String,
    caps: Capabilities,
    custom_words: CustomWordsUse,
    long_audio: LongAudio,
    /// The model can time each word it returns.
    times_words: bool,
    warned: bool,
    /// Profiles already told that this model ignores their custom words.
    ignored_words_warned: BTreeSet<String>,
}

struct LoadedVad {
    session: VadSession,
    _model: Model,
}

pub struct Engine {
    options: EngineOptions,
    cache: ModelCache<LoadedModel>,
    vad: Option<LoadedVad>,
    cancel: CancelToken,
}

fn backend(choice: BackendChoice) -> Backend {
    match choice {
        BackendChoice::Auto => Backend::Auto,
        BackendChoice::Cpu => Backend::Cpu,
        BackendChoice::Vulkan => Backend::Vulkan,
        BackendChoice::Cuda => Backend::Cuda,
        BackendChoice::Rocm => Backend::Rocm,
    }
}

/// Why `models.backend` cannot work with this build on this machine, or
/// `None` when it can. `auto` always works: it takes the first GPU that
/// initialises and otherwise the CPU. A named GPU backend never falls back to
/// the CPU, so a missing one is reported instead of loading the model.
fn backend_problem(
    choice: BackendChoice,
    built: &str,
    available: impl Fn(Backend) -> bool,
) -> Option<String> {
    let name = choice.as_str();
    match choice {
        BackendChoice::Auto | BackendChoice::Cpu => None,
        _ if available(backend(choice)) => None,
        _ if !built.split_whitespace().any(|b| b == name) => Some(format!(
            "models.backend is `{name}`, but this diktat was built without {name} support \
             (build it with `--features {name}`, or set models.backend to auto or cpu)"
        )),
        _ => Some(format!(
            "models.backend is `{name}`, but the speech engine found no {name} device \
             (check the GPU driver; `diktat devices` lists the devices it sees)"
        )),
    }
}

/// Route native library logs into the `log` crate. Call once at startup.
pub fn init_native_logging() {
    transcribe_cpp::init_logging();
}

pub fn engine_version() -> String {
    let commit = transcribe_cpp::version_commit();
    if commit.is_empty() || commit == "unknown" {
        format!("transcribe.cpp {}", transcribe_cpp::version())
    } else {
        format!("transcribe.cpp {} ({commit})", transcribe_cpp::version())
    }
}

/// Compute devices this build can use, as display strings.
pub fn compute_devices() -> Vec<String> {
    transcribe_cpp::devices()
        .into_iter()
        .map(|d| {
            let mem = if d.memory_total > 0 {
                format!(", {:.1} GB", d.memory_total as f64 / 1e9)
            } else {
                String::new()
            };
            format!("{} [{}] {}{}", d.name, d.kind, d.description, mem)
        })
        .collect()
}

fn load_model(path: &Path, options: &EngineOptions, cancel: &CancelToken) -> Result<LoadedModel> {
    if !path.is_file() {
        bail!(
            "model file {} does not exist (run `diktat models download`)",
            path.display()
        );
    }
    if let Some(problem) = backend_problem(
        options.backend,
        env!("DIKTAT_BUILT_BACKENDS"),
        transcribe_cpp::backend_available,
    ) {
        bail!("cannot load model {}: {problem}", path.display());
    }
    let started = Instant::now();
    let name = path
        .file_name()
        .unwrap_or_default()
        .to_string_lossy()
        .into_owned();
    let model = Model::load_with(
        path,
        &ModelOptions {
            backend: backend(options.backend),
            ..ModelOptions::default()
        },
    )
    .with_context(|| format!("cannot load model {}", path.display()))?;
    if !model.roles().contains(Role::Asr) {
        bail!("{} is not a speech-to-text model", path.display());
    }
    let mut session = model
        .session_with(&SessionOptions {
            n_threads: options.threads as i32,
            ..SessionOptions::default()
        })
        .with_context(|| format!("cannot create a session for {}", path.display()))?;
    session.set_cancel_token(cancel);
    let caps = model.capabilities()?;
    let limit_ms = session
        .limits()
        .map(|l| l.effective_max_audio_ms)
        .unwrap_or(caps.max_audio_ms);
    let long_audio = LongAudio::of(limit_ms, model.supports(Feature::LongForm));
    let times_words = matches!(
        caps.max_timestamp_kind,
        TimestampKind::Word | TimestampKind::Token
    );
    // The device description names the GPU ("Intel(R) Graphics (ADL GT2)"),
    // so the log shows which one does the work.
    let device = match model.device() {
        Ok(d) if !d.description.is_empty() => format!(" on {}", d.description),
        _ => String::new(),
    };
    let custom_words = CustomWordsUse::of(|feature| model.supports(feature));
    log::info!(
        "loaded {name} ({} {}, backend {}{device}) in {:.1}s",
        model.arch(),
        model.variant(),
        model.backend(),
        started.elapsed().as_secs_f32()
    );
    log::debug!(
        "model capabilities: {} language(s), translate={}, language detection={}, \
         max audio {}, word timestamps={times_words}, custom words: {custom_words:?}",
        caps.languages.len(),
        caps.supports_translate,
        caps.supports_language_detect,
        match long_audio {
            LongAudio::Limit(n) => format!("{:.0}s", n as f32 / MODEL_RATE as f32),
            LongAudio::Native => "unlimited (split by the model)".to_string(),
            LongAudio::Unlimited => "unlimited".to_string(),
        }
    );
    Ok(LoadedModel {
        session,
        _model: model,
        name,
        caps,
        custom_words,
        long_audio,
        times_words,
        warned: false,
        ignored_words_warned: BTreeSet::new(),
    })
}

impl Engine {
    pub fn new(options: EngineOptions) -> Engine {
        let cache = ModelCache::new(options.max_loaded);
        Engine {
            options,
            cache,
            vad: None,
            cancel: CancelToken::new(),
        }
    }

    /// Take `options` from a reloaded configuration. Loaded models stay,
    /// except those not in `models`, those over `max_loaded`, and all of
    /// them when the backend or the threads they run on changed.
    pub fn reconfigure(&mut self, options: EngineOptions, models: &[PathBuf]) {
        let same_device =
            options.backend == self.options.backend && options.threads == self.options.threads;
        for path in self.cache.resize(options.max_loaded, |path| {
            same_device && models.iter().any(|m| m == path)
        }) {
            log::info!("unloading model {} (configuration changed)", path.display());
        }
        // Warn again about what the new configuration asks of a model.
        for entry in &mut self.cache.entries {
            entry.value.warned = false;
            entry.value.ignored_words_warned.clear();
        }
        self.vad = None;
        self.options = options;
    }

    /// Handle that aborts the transcription currently running on another thread.
    pub fn cancel_token(&self) -> CancelToken {
        self.cancel.clone()
    }

    /// The loaded model for `path`, loading it first if necessary.
    fn loaded(&mut self, path: &Path) -> Result<&mut LoadedModel> {
        let (options, cancel) = (&self.options, &self.cancel);
        self.cache
            .get_or_load(path, Instant::now(), || load_model(path, options, cancel))
    }

    /// Load a model now so the first dictation does not wait for it.
    pub fn preload(&mut self, path: &Path) -> Result<()> {
        self.loaded(path).map(|_| ())
    }

    /// Longest audio one run of the model accepts, in samples; `None` when it
    /// takes audio of any length. Longer recordings are transcribed in chunks.
    pub fn max_audio_samples(&mut self, path: &Path) -> Result<Option<usize>> {
        Ok(match self.loaded(path)?.long_audio {
            LongAudio::Limit(n) => Some(n),
            LongAudio::Native | LongAudio::Unlimited => None,
        })
    }

    /// Whether long speech is cut at pauses for this model, and whether its
    /// words are timed so that chunks can be decoded with context.
    pub fn pause_chunking(&mut self, path: &Path) -> Result<Option<bool>> {
        let on = self.options.chunking.enabled;
        let loaded = self.loaded(path)?;
        Ok((on && loaded.long_audio == LongAudio::Unlimited).then_some(loaded.times_words))
    }

    pub fn unload_idle(&mut self, ttl: Duration) {
        for path in self.cache.evict_idle(Instant::now(), ttl) {
            log::info!("unloaded idle model {}", path.display());
        }
    }

    pub fn loaded_models(&self) -> Vec<PathBuf> {
        self.cache.keys()
    }

    fn run_options(loaded: &mut LoadedModel, request: &TranscribeRequest) -> RunOptions {
        let mut run = RunOptions {
            timestamps: TimestampKind::None,
            ..RunOptions::default()
        };
        let mut warnings = Vec::new();

        if let Some(wanted) = request.language {
            match match_language(wanted, &loaded.caps.languages) {
                Some(code) => run.language = Some(code),
                None if loaded.caps.languages.is_empty() => run.language = Some(wanted.to_string()),
                None => warnings.push(format!(
                    "language `{wanted}` is not supported by this model; using its default"
                )),
            }
        }
        if request.translate {
            if loaded.caps.supports_translate {
                run.task = Task::Translate;
                let targets = &loaded.caps.translate_target_languages;
                if targets.is_empty() || match_language("en", targets).is_some() {
                    run.target_language =
                        Some(match_language("en", targets).unwrap_or_else(|| "en".to_string()));
                }
            } else {
                warnings.push("this model cannot translate; transcribing instead".to_string());
            }
        }
        if let Some(warning) = loaded.custom_words.apply(
            request.profile,
            request.custom_words,
            &loaded.name,
            &mut run,
            &mut loaded.ignored_words_warned,
        ) {
            log::warn!("{warning}");
        }
        if !loaded.warned {
            for w in &warnings {
                log::warn!("{w}");
            }
            loaded.warned = !warnings.is_empty();
        }
        run
    }

    /// Decode one chunk: `samples` is the chunk's own part `own` plus its
    /// context. A run with context keeps its words by their time, a chunk
    /// decoded alone its whole text. `at` is where the chunk starts in the
    /// speech, for messages.
    fn decode_part(
        loaded: &mut LoadedModel,
        run: &RunOptions,
        samples: &[f32],
        own: Range<usize>,
        speech_only: bool,
        at: usize,
    ) -> Result<Piece> {
        let total = samples.len();
        let mut window = 0..total;
        let mut part = Engine::run_chunk(&mut loaded.session, samples, run)?;
        let mut lost_word_times = false;
        if window != own && part.words.is_empty() && !part.text.trim().is_empty() {
            log::warn!("a run came back without word times; cutting at the pauses only");
            lost_word_times = true;
            if !part.partial {
                loaded.times_words = false;
            }
            window = own.clone();
            part = Engine::run_chunk(&mut loaded.session, &samples[own.clone()], run)?;
        } else if window != own {
            // A model can lose speech in one context window that it hears
            // in the same audio cut differently: decode this chunk alone.
            // Later chunks keep their context.
            let lost = lost_speech(&part.text, || {
                speech_only && skips_speech(&part.words, 0, &own, total)
            });
            if let Some(lost) = lost {
                log::warn!(
                    "the chunk at {:.1}s of speech {lost} when decoded with context; decoding it alone",
                    at as f32 / MODEL_RATE as f32
                );
                window = own.clone();
                part = Engine::run_chunk(&mut loaded.session, &samples[own.clone()], run)?;
            }
        }
        let mut text = String::new();
        if window != own {
            for word in own_words(&part.words, 0, &own, total) {
                join_text(&mut text, word);
            }
        } else {
            join_text(&mut text, part.text.trim());
        }
        Ok(Piece {
            text,
            language: part.language,
            words: part.words,
            lost_word_times,
        })
    }

    /// One run of the model; a fresh decode that carries nothing over from
    /// earlier runs.
    fn run_chunk(session: &mut Session, pcm: &[f32], run: &RunOptions) -> Result<ChunkText> {
        use transcribe_cpp::Error as E;
        let mut partial = false;
        let transcript = match session.run(pcm, run) {
            Ok(t) => t,
            Err(E::OutputTruncated {
                message,
                partial: got,
            })
            | Err(E::OutputRepetition {
                message,
                partial: got,
            }) => {
                log::warn!("transcript is incomplete: {message}");
                partial = true;
                got.map(|p| *p).unwrap_or_default()
            }
            Err(E::Aborted { .. }) => return Err(anyhow::Error::new(Cancelled)),
            Err(e) => return Err(anyhow!(e).context("transcription failed")),
        };
        Ok(ChunkText {
            words: transcript
                .words
                .into_iter()
                .map(|w| TimedWord {
                    start_ms: w.t0_ms,
                    end_ms: w.t1_ms,
                    text: w.text,
                })
                .collect(),
            text: transcript.text,
            language: transcript.language,
            partial,
        })
    }
}

/// What one chunk adds to a transcript.
struct Piece {
    text: String,
    language: Option<String>,
    /// The words of the run the text is from, timed from the start of the
    /// audio it decoded; empty unless word timestamps were asked for.
    words: Vec<TimedWord>,
    /// A run with context came back without word times: later chunks are
    /// decoded without context.
    lost_word_times: bool,
}

/// What one run returned.
struct ChunkText {
    text: String,
    language: Option<String>,
    /// Empty unless word timestamps were asked for.
    words: Vec<TimedWord>,
    /// The run was cut short and returned what it had.
    partial: bool,
}

/// A request's transcript, as [`Engine::decode`] made it.
struct Decoded {
    transcription: Transcription,
    /// The request was decoded in one run, not in chunks.
    one_run: bool,
    /// That one run's words, timed from the start of the audio, when they
    /// were asked for: for audio VAD did not trim, from a model that times
    /// the words it transcribes.
    words: Option<Vec<TimedWord>>,
}

impl Engine {
    /// Transcribe `request`, in chunks when it is long.
    fn decode(&mut self, model: &Path, request: &TranscribeRequest) -> Result<Decoded> {
        let cuts = pause_cuts(&self.options.chunking);
        let loaded = self.loaded(model)?;
        let mut run = Engine::run_options(loaded, request);

        let total = request.samples.len();
        // Word times of a translation do not match the audio.
        let times_words = loaded.times_words && matches!(run.task, Task::Transcribe);
        let plan = chunk_plan(total, request.pauses, loaded.long_audio, cuts, times_words);
        if plan.chunks.len() > 1 {
            let secs = |r: &Range<usize>| format!("{:.1}", r.len() as f32 / MODEL_RATE as f32);
            let lengths: Vec<String> = plan.chunks.iter().map(secs).collect();
            log::debug!(
                "long recording: transcribing in {} chunks of {}s{}",
                plan.chunks.len(),
                lengths.join(", "),
                match (plan.context, loaded.long_audio) {
                    (0, LongAudio::Unlimited) => ", cut at pauses, texts joined as they are",
                    (0, _) => "",
                    _ => ", each with context; words kept by their time",
                }
            );
        }
        let one_run = plan.chunks.len() == 1;
        // The words of one run over audio VAD did not trim show whether the
        // run lost speech (see `transcribe`).
        let check_words = one_run && !request.speech_only && times_words;
        if plan.context > 0 || check_words {
            run.timestamps = TimestampKind::Word;
        }
        let mut text = String::new();
        let mut language = None;
        let mut words = None;
        let mut with_context_runs = plan.context > 0;
        for chunk in &plan.chunks {
            let window = if with_context_runs {
                with_context(chunk, total, plan.context)
            } else {
                chunk.clone()
            };
            let own = chunk.start - window.start..chunk.end - window.start;
            let piece = Engine::decode_part(
                loaded,
                &run,
                &request.samples[window],
                own,
                request.speech_only,
                chunk.start,
            )?;
            if piece.lost_word_times {
                with_context_runs = false;
            }
            if language.is_none() {
                language = piece.language;
            }
            join_text(&mut text, &piece.text);
            if check_words {
                words = Some(piece.words);
            }
        }
        // A translation is in the target language, not the one spoken.
        if matches!(run.task, Task::Translate) {
            language = run.target_language.clone();
        }
        Ok(Decoded {
            transcription: Transcription {
                text: text.trim().to_string(),
                language,
            },
            one_run,
            words,
        })
    }
}

/// Whether the decode of the speech alone replaces the first run: it must
/// have more words, as words VAD missed are not in it (an empty first run
/// has none, so any text wins).
fn retry_is_better(first: &str, retry: &str) -> bool {
    word_count(retry) > word_count(first)
}

/// Words of a text: each character of a script written without spaces counts
/// as one, anything else is split on whitespace.
fn word_count(text: &str) -> usize {
    let mut count = 0;
    let mut in_word = false;
    for c in text.chars() {
        if spaceless_script(c) && c.is_alphanumeric() {
            count += 1;
            in_word = false;
        } else if c.is_whitespace() || spaceless_script(c) {
            in_word = false;
        } else if !in_word {
            count += 1;
            in_word = true;
        }
    }
    count
}

impl Transcriber for Engine {
    /// A recording VAD did not trim that one run decodes to no text, or
    /// whose words leave a long stretch of the speech VAD finds in it
    /// without a word, is decoded again on that speech, as with VAD: a
    /// model can lose speech in a whole recording that it hears once the
    /// silence is cut out (Parakeet v3 returns nothing for some).
    fn transcribe(&mut self, model: &Path, request: &TranscribeRequest) -> Result<Transcription> {
        self.cancel.reset();
        let first = self.decode(model, request)?;
        let text = &first.transcription.text;
        // Without word times only an empty run can be told to have lost speech.
        let words = first.words.as_deref().filter(|w| !w.is_empty());
        if request.speech_only || !first.one_run || (words.is_none() && !text.is_empty()) {
            return Ok(first.transcription);
        }
        let segments = match self.speech_segments(request.samples) {
            Ok(segments) => segments,
            Err(e) => {
                log::debug!("cannot check the transcript against VAD: {e:#}");
                return Ok(first.transcription);
            }
        };
        let total = request.samples.len();
        let Some(lost) = recording_lost_speech(text, words, &segments, total) else {
            return Ok(first.transcription);
        };
        let speech = extract_speech(request.samples, &segments);
        log::debug!(
            "the recording {lost} when decoded whole without VAD; decoding its {:.1}s of speech again",
            speech.samples.len() as f32 / MODEL_RATE as f32
        );
        let samples = pad_to_min(speech.samples, MIN_MODEL_SAMPLES);
        let retry = self.decode(
            model,
            &TranscribeRequest {
                samples: &samples,
                pauses: &speech.pauses,
                speech_only: true,
                ..*request
            },
        )?;
        if !retry_is_better(text, &retry.transcription.text) {
            log::debug!("its speech decoded again has no more words; keeping the first run");
            return Ok(first.transcription);
        }
        log::debug!("using its speech decoded again");
        Ok(retry.transcription)
    }

    fn live_plan(&mut self, model: &Path, request: &TranscribeRequest) -> Result<Option<LivePlan>> {
        let Some(cuts) = pause_cuts(&self.options.chunking) else {
            return Ok(None);
        };
        let loaded = self.loaded(model)?;
        if loaded.long_audio != LongAudio::Unlimited {
            return Ok(None);
        }
        // As `transcribe` decides: word times of a translation do not match
        // the audio.
        let translates = request.translate && loaded.caps.supports_translate;
        let context = if loaded.times_words && !translates {
            CONTEXT_SECS as usize * MODEL_RATE as usize
        } else {
            0
        };
        Ok(Some(LivePlan { cuts, context }))
    }

    fn transcribe_part(
        &mut self,
        model: &Path,
        request: &TranscribeRequest,
        own: Range<usize>,
    ) -> Result<Transcription> {
        self.cancel.reset();
        let loaded = self.loaded(model)?;
        let mut run = Engine::run_options(loaded, request);
        let with_context = own != (0..request.samples.len());
        if with_context {
            run.timestamps = TimestampKind::Word;
        }
        let piece =
            Engine::decode_part(loaded, &run, request.samples, own, request.speech_only, 0)?;
        if piece.lost_word_times {
            bail!("a run came back without word times");
        }
        let language = if matches!(run.task, Task::Translate) {
            run.target_language.clone()
        } else {
            piece.language
        };
        Ok(Transcription {
            text: piece.text,
            language,
        })
    }
}

impl Engine {
    /// The Silero VAD model, loaded on first use.
    fn vad(&mut self) -> Result<&mut LoadedVad> {
        if self.vad.is_none() {
            let path = &self.options.vad_model;
            let model = Model::load_with(
                path,
                &ModelOptions {
                    // Tiny model: CPU is faster than a GPU round trip.
                    backend: Backend::Cpu,
                    ..ModelOptions::default()
                },
            )
            .with_context(|| format!("cannot load VAD model {}", path.display()))?;
            let session = model.vad_session().context("cannot create a VAD session")?;
            self.vad = Some(LoadedVad {
                session,
                _model: model,
            });
        }
        Ok(self.vad.as_mut().expect("just loaded"))
    }
}

impl SpeechDetector for Engine {
    fn speech_segments(&mut self, samples: &[f32]) -> Result<Vec<Range<usize>>> {
        let cfg = self.options.vad.clone();
        let result = self
            .vad()?
            .session
            .run(
                samples,
                &VadOptions {
                    threshold: cfg.threshold,
                    min_speech_ms: cfg.min_speech_ms as i32,
                    min_silence_ms: cfg.min_silence_ms as i32,
                    speech_pad_ms: cfg.padding_ms as i32,
                    ..VadOptions::default()
                },
            )
            .context("VAD failed")?;
        Ok(result
            .segments
            .iter()
            .map(|s| (s.start_sample.max(0) as usize)..(s.end_sample.max(0) as usize))
            .collect())
    }

    fn speech_stream(&mut self) -> Result<Box<dyn SpeechStream>> {
        let config = self.options.vad.clone();
        let model = &self.vad()?._model;
        let frame = model
            .vad_info()
            .context("cannot read the VAD model")?
            .frame_samples;
        let session = model.vad_session().context("cannot create a VAD session")?;
        Ok(Box::new(VadStream {
            session,
            params: VadParams::new(&config, frame.max(1) as usize),
        }))
    }
}

/// A VAD session of its own for one recording, fed while it goes on.
struct VadStream {
    session: VadSession,
    params: VadParams,
}

impl VadStream {
    fn probabilities(result: transcribe_cpp::VadResult) -> (usize, Vec<f32>) {
        (result.first_frame.max(0) as usize, result.probs)
    }
}

impl SpeechStream for VadStream {
    fn params(&self) -> VadParams {
        self.params
    }

    fn feed(&mut self, samples: &[f32]) -> Result<(usize, Vec<f32>)> {
        let result = self.session.stream_feed(samples).context("VAD failed")?;
        Ok(VadStream::probabilities(result))
    }

    fn flush(&mut self) -> Result<(usize, Vec<f32>)> {
        let result = self.session.stream_flush().context("VAD failed")?;
        Ok(VadStream::probabilities(result))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn langs(list: &[&str]) -> Vec<String> {
        list.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn a_resized_cache_keeps_what_is_still_wanted_and_used_latest() {
        let mut cache = ModelCache::new(3);
        let start = Instant::now();
        for (i, key) in ["old", "gone", "new"].iter().enumerate() {
            let at = start + Duration::from_secs(i as u64);
            cache.get_or_load(Path::new(key), at, || Ok(())).unwrap();
        }
        let dropped = cache.resize(3, |key| key != Path::new("gone"));
        assert_eq!(dropped, [PathBuf::from("gone")]);
        assert_eq!(cache.resize(1, |_| true), [PathBuf::from("old")]);
        assert_eq!(cache.keys(), [PathBuf::from("new")]);
    }

    #[test]
    fn retry_replaces_only_a_run_with_fewer_words() {
        assert!(retry_is_better("", "hello there"));
        assert!(!retry_is_better("", ""));
        assert!(!retry_is_better("one two three", ""));
        assert!(!retry_is_better("one two three", "four five six"));
        assert!(!retry_is_better("one two three", "four five"));
        assert!(retry_is_better("one two", "three four five"));
        assert!(retry_is_better("今日は", "今日は明日も"));
        assert!(!retry_is_better("今日は明日も", "今日は"));
        assert!(!retry_is_better("今日は天気", "今日は。天気"));
        assert!(retry_is_better("hello 今日", "hello 今日は world"));
        assert_eq!(word_count("hello 今日は world。"), 5);
    }

    #[test]
    fn language_matching() {
        let plain = langs(&["en", "de", "fr"]);
        assert_eq!(match_language("de", &plain).as_deref(), Some("de"));
        assert_eq!(match_language("DE", &plain).as_deref(), Some("de"));
        assert_eq!(match_language("de-AT", &plain).as_deref(), Some("de"));
        assert_eq!(match_language("ja", &plain), None);
        assert_eq!(match_language("", &plain), None);

        let regional = langs(&["en-US", "en-GB", "de-DE", "pt-BR", "pt-PT"]);
        assert_eq!(match_language("de", &regional).as_deref(), Some("de-DE"));
        assert_eq!(match_language("en", &regional).as_deref(), Some("en-US"));
        assert_eq!(match_language("en_gb", &regional).as_deref(), Some("en-GB"));
        assert_eq!(match_language("pt-PT", &regional).as_deref(), Some("pt-PT"));
        assert_eq!(match_language("de-CH", &regional).as_deref(), Some("de-DE"));
        assert_eq!(match_language("d", &regional), None);
    }

    #[test]
    fn custom_words_go_to_the_vocabulary_else_the_prompt_else_nowhere() {
        let model = |features: &'static [Feature]| move |f: Feature| features.contains(&f);
        use CustomWordsUse::*;
        let both = model(&[Feature::Vocabulary, Feature::InitialPrompt]);
        assert_eq!(CustomWordsUse::of(both), Vocabulary);
        assert_eq!(
            CustomWordsUse::of(model(&[Feature::Vocabulary])),
            Vocabulary
        );
        assert_eq!(CustomWordsUse::of(model(&[Feature::InitialPrompt])), Prompt);
        assert_eq!(CustomWordsUse::of(model(&[Feature::LongForm])), Ignored);
        assert_eq!(CustomWordsUse::of(|_| false), Ignored);
    }

    #[test]
    fn custom_words_reach_the_run_or_a_warning_once_per_profile() {
        let words = vec!["MikroTik".to_string(), "Hohenheim".to_string()];
        let mut warned = BTreeSet::new();
        let mut apply = |how: CustomWordsUse, profile: &str, words: &[String]| {
            let mut run = RunOptions::default();
            let warning = how.apply(profile, words, "m.gguf", &mut run, &mut warned);
            (run, warning)
        };

        let (run, warning) = apply(CustomWordsUse::Vocabulary, "fast", &words);
        assert_eq!(
            (run.vocabulary, run.family, warning),
            (words.clone(), None, None)
        );

        let (run, warning) = apply(CustomWordsUse::Prompt, "fast", &words);
        let prompt = RunExtension::Whisper(WhisperRunOptions {
            initial_prompt: Some("MikroTik, Hohenheim".to_string()),
            ..WhisperRunOptions::default()
        });
        assert!(run.vocabulary.is_empty());
        assert_eq!((run.family, warning), (Some(prompt), None));

        // Ignored: nothing reaches the run; each profile is told once.
        let (run, warning) = apply(CustomWordsUse::Ignored, "fast", &words);
        assert!(run.vocabulary.is_empty() && run.family.is_none());
        let warning = warning.expect("a warning");
        assert!(
            warning.contains("`fast`") && warning.contains("m.gguf"),
            "{warning}"
        );
        assert_eq!(apply(CustomWordsUse::Ignored, "fast", &words).1, None);
        assert!(apply(CustomWordsUse::Ignored, "other", &words).1.is_some());

        // A profile without custom words sets nothing and is not warned.
        for how in [
            CustomWordsUse::Vocabulary,
            CustomWordsUse::Prompt,
            CustomWordsUse::Ignored,
        ] {
            let (run, warning) = apply(how, "plain", &[]);
            assert_eq!((run, warning), (RunOptions::default(), None));
        }
    }

    #[test]
    fn custom_words_of_a_missing_model_file_are_an_error() {
        let err = custom_words_use(Path::new("/nonexistent/model.gguf")).unwrap_err();
        assert!(
            format!("{err:#}").contains("/nonexistent/model.gguf"),
            "{err:#}"
        );
    }

    #[test]
    fn cache_reuses_and_evicts_least_recently_used() {
        let t = Instant::now();
        let s = Duration::from_secs;
        let mut cache: ModelCache<u32> = ModelCache::new(2);
        let mut loads = 0;
        let mut get = |cache: &mut ModelCache<u32>, key: &str, at: Instant| {
            *cache
                .get_or_load(Path::new(key), at, || {
                    loads += 1;
                    Ok(loads)
                })
                .unwrap()
        };
        assert_eq!(get(&mut cache, "a", t), 1);
        assert_eq!(get(&mut cache, "b", t + s(1)), 2);
        assert_eq!(get(&mut cache, "a", t + s(2)), 1); // cached, refreshed
        assert_eq!(get(&mut cache, "c", t + s(3)), 3); // evicts b
        assert_eq!(cache.keys(), vec![PathBuf::from("a"), PathBuf::from("c")]);
        assert_eq!(get(&mut cache, "b", t + s(4)), 4); // reloaded, evicts a
        assert_eq!(cache.keys(), vec![PathBuf::from("c"), PathBuf::from("b")]);
        assert_eq!(cache.len(), 2);
    }

    #[test]
    fn cache_failed_load_is_not_cached() {
        let mut cache: ModelCache<u32> = ModelCache::new(1);
        let now = Instant::now();
        assert!(cache
            .get_or_load(Path::new("a"), now, || Err(anyhow!("missing")))
            .is_err());
        assert!(cache.is_empty());
        assert_eq!(
            *cache.get_or_load(Path::new("a"), now, || Ok(7)).unwrap(),
            7
        );
    }

    #[test]
    fn cache_evicts_idle_entries() {
        let t = Instant::now();
        let s = Duration::from_secs;
        let mut cache: ModelCache<u32> = ModelCache::new(3);
        cache.get_or_load(Path::new("old"), t, || Ok(1)).unwrap();
        cache
            .get_or_load(Path::new("new"), t + s(200), || Ok(2))
            .unwrap();
        assert!(cache.evict_idle(t + s(250), s(300)).is_empty());
        assert_eq!(
            cache.evict_idle(t + s(320), s(300)),
            vec![PathBuf::from("old")]
        );
        assert_eq!(cache.keys(), vec![PathBuf::from("new")]);
    }

    #[test]
    fn cache_size_is_at_least_one() {
        let mut cache: ModelCache<u32> = ModelCache::new(0);
        let now = Instant::now();
        cache.get_or_load(Path::new("a"), now, || Ok(1)).unwrap();
        cache.get_or_load(Path::new("b"), now, || Ok(2)).unwrap();
        assert_eq!(cache.keys(), vec![PathBuf::from("b")]);
    }

    #[test]
    fn backend_choice_maps_onto_the_engine_request() {
        assert_eq!(backend(BackendChoice::Auto), Backend::Auto);
        assert_eq!(backend(BackendChoice::Cpu), Backend::Cpu);
        assert_eq!(backend(BackendChoice::Vulkan), Backend::Vulkan);
        assert_eq!(backend(BackendChoice::Cuda), Backend::Cuda);
        assert_eq!(backend(BackendChoice::Rocm), Backend::Rocm);
    }

    #[test]
    fn backend_problem_names_what_is_missing() {
        use BackendChoice::*;
        for choice in [Auto, Cpu] {
            assert_eq!(backend_problem(choice, "cpu", |_| false), None);
        }
        assert_eq!(backend_problem(Vulkan, "cpu", |_| true), None);
        let e = backend_problem(Cuda, "vulkan cpu", |_| false).unwrap();
        assert!(e.contains("built without cuda support"), "{e}");
        assert!(e.contains("--features cuda"), "{e}");
        let e = backend_problem(Vulkan, "vulkan cpu", |_| false).unwrap();
        assert!(e.contains("found no vulkan device"), "{e}");
    }

    #[test]
    fn long_audio_follows_the_models_limit() {
        assert_eq!(LongAudio::of(30_000, false), LongAudio::Limit(480_000));
        assert_eq!(LongAudio::of(30_000, true), LongAudio::Native);
        assert_eq!(LongAudio::of(0, true), LongAudio::Native);
        assert_eq!(LongAudio::of(0, false), LongAudio::Unlimited);
    }

    const SEC: usize = MODEL_RATE as usize;

    /// Cuts of the test's own: 10 s target, 16 s maximum, 5 s minimum.
    fn cuts() -> Option<PauseCuts> {
        pause_cuts(&ChunkingConfig {
            enabled: true,
            target_secs: 10,
            max_secs: 16,
            live: true,
        })
    }

    #[test]
    fn chunking_settings_become_cuts_in_samples() {
        let cuts = cuts().unwrap();
        assert_eq!((cuts.target, cuts.max), (10 * SEC, 16 * SEC));
        assert_eq!(cuts.min, MIN_CHUNK_SECS as usize * SEC);
        let off = ChunkingConfig {
            enabled: false,
            ..ChunkingConfig::default()
        };
        assert_eq!(pause_cuts(&off), None);
    }

    #[test]
    fn a_model_without_a_limit_is_cut_at_pauses_with_context() {
        let pauses = [Pause {
            at: 9 * SEC,
            len: SEC / 2,
        }];
        let plan = chunk_plan(40 * SEC, &pauses, LongAudio::Unlimited, cuts(), true);
        assert_eq!(plan.chunks[0], 0..9 * SEC);
        assert!(plan.chunks.len() > 2);
        assert_eq!(plan.context, CONTEXT_SECS as usize * SEC);
        // Without word times the chunks are the same, joined as they are.
        let plain = chunk_plan(40 * SEC, &pauses, LongAudio::Unlimited, cuts(), false);
        assert_eq!(plain.chunks, plan.chunks);
        assert_eq!(plain.context, 0);
        // Short speech is one run, without context.
        let short = chunk_plan(12 * SEC, &pauses, LongAudio::Unlimited, cuts(), true);
        assert_eq!((short.chunks, short.context), (vec![0..12 * SEC], 0));
    }

    #[test]
    fn other_models_are_cut_as_before() {
        let pauses = [Pause {
            at: 9 * SEC,
            len: SEC / 2,
        }];
        // Switched off, or a model that splits long audio itself: one run.
        for (long_audio, cuts) in [(LongAudio::Unlimited, None), (LongAudio::Native, cuts())] {
            let plan = chunk_plan(40 * SEC, &pauses, long_audio, cuts, true);
            assert_eq!((plan.chunks, plan.context), (vec![0..40 * SEC], 0));
        }
        // A model with a limit: cut to fit it, whatever the settings say.
        for cuts in [cuts(), None] {
            let plan = chunk_plan(40 * SEC, &pauses, LongAudio::Limit(30 * SEC), cuts, true);
            assert_eq!(
                plan.chunks,
                plan_chunks(40 * SEC, &pauses, 30 * SEC, MIN_MODEL_SAMPLES)
            );
            assert_eq!(plan.context, 0);
        }
        assert!(chunk_plan(0, &[], LongAudio::Native, None, false)
            .chunks
            .is_empty());
    }

    #[test]
    fn missing_model_file_is_a_clear_error() {
        let mut engine = Engine::new(EngineOptions {
            backend: BackendChoice::Cpu,
            threads: 0,
            max_loaded: 1,
            vad_model: PathBuf::from("/nonexistent/vad.gguf"),
            vad: VadConfig::default(),
            chunking: ChunkingConfig::default(),
        });
        let err = engine
            .preload(Path::new("/nonexistent/model.gguf"))
            .unwrap_err();
        assert!(err.to_string().contains("does not exist"), "{err}");
        assert!(engine.loaded_models().is_empty());
        assert!(engine.speech_segments(&[0.0; 16_000]).is_err());
    }
}
