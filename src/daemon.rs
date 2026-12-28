//! The long-running process: wires shortcuts, signals and the control socket
//! into the coordinator, records audio, and hands recordings to a worker
//! thread that owns the models.

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender, TryRecvError};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{anyhow, bail, Context, Result};
use x11rb::connection::Connection;

use crate::audio::{self, Cue, Microphone, Recorder, MODEL_RATE};
use crate::catalog::{self, DownloadSource, ModelRef, ResolvedModel};
use crate::config::{self, FeedbackConfig, OutputConfig, OutputMethod, Profile, Resolved};
use crate::control::{
    self, ControlMessage, LastDelivery, MicrophoneStatus, ProfileStatus, Request, Response, Status,
};
use crate::coordinator::{Action, Coordinator, Input, ProfileRule};
use crate::engine::{self, Engine, EngineOptions};
use crate::history::{self, History, Transcript};
use crate::hotkey::{HotkeyEvent, Shortcut};
use crate::live::{self, LiveRecording};
use crate::llm::HttpLlm;
use crate::mute::{Muter, OutputMute, SystemRunner};
use crate::notify::{Notice, Notifier};
use crate::output::{DesktopSink, StdoutSink};
use crate::pipeline::{
    CancelFlag, Cancelled, Job, Outcome, Pipeline, PipelineSettings, PostProcessor, SaveAudio,
    SpeechDetector, TextSink, Transcriber,
};
use crate::status::{self, StatusBar};
use crate::xgrab::{self, ShortcutMessage};

#[derive(Debug, Clone)]
pub struct RunOptions {
    pub socket: PathBuf,
    /// Print transcripts to stdout instead of typing them.
    pub dry_run: bool,
    /// Keep every recording as a WAV file.
    pub save_audio: Option<SaveAudio>,
}

/// Reads the configuration file again, for SIGUSR1: validated like at the
/// start, with the API keys the process took out of its environment.
pub type Reload = Box<dyn Fn() -> Result<Resolved>>;

/// Resolve every profile's model reference against the catalog.
pub fn resolve_models(resolved: &Resolved) -> Result<Vec<ResolvedModel>> {
    resolved
        .profiles
        .iter()
        .map(|p| {
            resolved
                .catalog
                .resolve(
                    &ModelRef::parse(&p.model),
                    &resolved.models_dir,
                    &resolved.config.models.hf_endpoint,
                )
                .with_context(|| format!("profile `{}`", p.name))
        })
        .collect()
}

pub fn engine_options(resolved: &Resolved) -> Result<EngineOptions> {
    Ok(EngineOptions {
        backend: resolved.config.models.backend,
        threads: resolved.config.models.threads,
        max_loaded: resolved.config.models.max_loaded,
        vad_model: catalog::ensure_vad_model(&resolved.models_dir)?,
        vad: resolved.config.vad.clone(),
        chunking: resolved.config.models.chunking.clone(),
    })
}

/// Serializes downloads inside this process, so the startup fetch and a
/// dictation that needs the same model never write the same file twice.
static DOWNLOAD_LOCK: Mutex<()> = Mutex::new(());

/// Download a model with progress written to the log. Returns immediately
/// when the file is already there (possibly fetched while waiting for the lock).
pub fn fetch_model(label: &str, source: &DownloadSource, dest: &Path) -> Result<()> {
    let _guard = DOWNLOAD_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if dest.is_file() {
        return Ok(());
    }
    log::info!(
        "downloading {label} ({}) to {}",
        catalog::download_size(source.size),
        dest.display()
    );
    let mut last_decile = u64::MAX;
    catalog::download(source, dest, &mut |done, total| {
        if let Some(percent) = catalog::percent(done, total) {
            if percent / 10 != last_decile {
                last_decile = percent / 10;
                log::info!(
                    "  {label}: {percent}% ({} of {})",
                    catalog::human_size(done),
                    catalog::human_size(total)
                );
            }
        }
    })?;
    log::info!("downloaded {label}");
    Ok(())
}

/// Fetch the missing models now rather than in the middle of the first
/// dictation, on a thread of their own so profiles whose model is already
/// present stay usable meanwhile; warn about those that cannot be fetched.
fn fetch_missing(models: &[ResolvedModel], auto_download: bool, notifier: &Notifier) -> Result<()> {
    let mut to_fetch: Vec<(String, DownloadSource, PathBuf)> = Vec::new();
    let mut seen: Vec<&Path> = Vec::new();
    for m in models {
        if m.is_present() || seen.contains(&m.path.as_path()) {
            continue;
        }
        seen.push(&m.path);
        match &m.download {
            Some(source) if auto_download => {
                to_fetch.push((m.label.clone(), source.clone(), m.path.clone()))
            }
            _ => {
                let why = format!(
                    "model {} is missing ({}); its profiles will fail until it is downloaded \
                     with `diktat models download`",
                    m.label,
                    m.path.display()
                );
                log::warn!("{why}");
                notifier.notify(Notice::warning("Model missing", why));
            }
        }
    }
    if !to_fetch.is_empty() {
        let notifier = notifier.clone();
        std::thread::Builder::new()
            .name("download".into())
            .spawn(move || {
                for (label, source, path) in to_fetch {
                    if let Err(e) = fetch_model(&label, &source, &path) {
                        log::error!("{e:#}");
                        notifier.notify(Notice::error("Model download failed", format!("{e:#}")));
                    }
                }
            })
            .context("cannot start download thread")?;
    }
    Ok(())
}

/// What the worker takes from the configuration.
struct WorkerSettings {
    engine: EngineOptions,
    pipeline: PipelineSettings,
    /// The model file of every profile.
    models: Vec<PathBuf>,
    downloads: HashMap<PathBuf, (String, DownloadSource)>,
    auto_download: bool,
    unload_after: Duration,
}

fn worker_settings(
    resolved: &Resolved,
    models: &[ResolvedModel],
    save_audio: Option<SaveAudio>,
) -> Result<WorkerSettings> {
    let cfg = &resolved.config;
    Ok(WorkerSettings {
        engine: engine_options(resolved)?,
        pipeline: PipelineSettings {
            vad_enabled: cfg.vad.enabled,
            text: cfg.text.clone(),
            save_audio,
        },
        models: models.iter().map(|m| m.path.clone()).collect(),
        downloads: models
            .iter()
            .filter_map(|m| {
                m.download
                    .clone()
                    .map(|d| (m.path.clone(), (m.label.clone(), d)))
            })
            .collect(),
        auto_download: cfg.models.auto_download,
        unload_after: Duration::from_secs(cfg.models.unload_after_secs),
    })
}

// ---------------------------------------------------------------------------
// Worker thread
// ---------------------------------------------------------------------------

enum WorkerMessage {
    /// A stopped recording to transcribe. Its id is the id of the recording.
    Job(Job),
    Preload(PathBuf),
    /// The configuration was reloaded.
    Reconfigure(Box<WorkerSettings>),
    /// A recording started: load its model, and decode the recording while
    /// it goes on if `live`.
    Started {
        recording: u64,
        profile: Arc<Profile>,
        model: PathBuf,
        live: bool,
        /// [`CancelFlag::current`] when the recording started.
        generation: u64,
    },
    /// New audio of a live recording, 16 kHz mono.
    Audio {
        recording: u64,
        samples: Vec<f32>,
    },
    /// The recording went to a profile that transcribes it differently:
    /// what was decoded while recording is of no use, so it is transcribed
    /// whole after the stop.
    Whole {
        recording: u64,
    },
    /// The recording was thrown away.
    Discarded {
        recording: u64,
    },
}

struct JobReport {
    id: u64,
    profile: String,
    result: Result<Outcome>,
}

/// What the worker needs from an engine besides transcribing.
trait Models {
    fn preload(&mut self, path: &Path) -> Result<()>;
    fn unload_idle(&mut self, ttl: Duration);
    /// Take the new `options`; `models` are those still configured.
    fn reconfigure(&mut self, options: EngineOptions, models: &[PathBuf]);
}

impl Models for Engine {
    fn preload(&mut self, path: &Path) -> Result<()> {
        Engine::preload(self, path)
    }

    fn unload_idle(&mut self, ttl: Duration) {
        Engine::unload_idle(self, ttl)
    }

    fn reconfigure(&mut self, options: EngineOptions, models: &[PathBuf]) {
        Engine::reconfigure(self, options, models)
    }
}

enum Work {
    Report(JobReport),
    Done,
    Idle,
}

/// Work the worker does in the order it was asked for.
enum Task {
    Job(Job),
    Preload(PathBuf),
    Reconfigure(Box<WorkerSettings>),
    /// Load the model of a recording that started and prepare decoding it
    /// while it goes on.
    Start(u64),
}

/// A recording the worker knows of, from its start until its job is done or
/// it is thrown away.
enum Recording {
    /// Waiting for its [`Task::Start`]; keeps the audio that arrives meanwhile.
    Starting {
        profile: Arc<Profile>,
        model: PathBuf,
        live: bool,
        generation: u64,
        audio: Vec<f32>,
    },
    /// Decoded while it goes on.
    Live {
        live: Box<LiveRecording>,
        generation: u64,
    },
    /// Transcribed whole after the stop.
    Whole,
}

struct Worker<E, P, S> {
    pipeline: Pipeline<E, P, S>,
    downloads: HashMap<PathBuf, (String, DownloadSource)>,
    auto_download: bool,
    unload_after: Duration,
    tasks: VecDeque<Task>,
    recordings: HashMap<u64, Recording>,
}

impl<E, P, S> Worker<E, P, S>
where
    E: Transcriber + SpeechDetector + Models,
    P: PostProcessor,
    S: TextSink,
{
    fn new(
        pipeline: Pipeline<E, P, S>,
        downloads: HashMap<PathBuf, (String, DownloadSource)>,
        auto_download: bool,
        unload_after: Duration,
    ) -> Self {
        Worker {
            pipeline,
            downloads,
            auto_download,
            unload_after,
            tasks: VecDeque::new(),
            recordings: HashMap::new(),
        }
    }

    fn ensure_model(&self, path: &Path) -> Result<()> {
        if path.is_file() {
            return Ok(());
        }
        match self.downloads.get(path) {
            Some((label, source)) if self.auto_download => fetch_model(label, source, path),
            Some((label, _)) => bail!(
                "model {label} is not downloaded (run `diktat models download {label}` or set models.auto_download)"
            ),
            None => bail!("model file {} does not exist", path.display()),
        }
    }

    /// Work through the messages. Tasks run in the order they came, so a
    /// stopped recording is transcribed before anything asked for after it;
    /// while no task waits, the recording that goes on is decoded a chunk at
    /// a time.
    fn run(mut self, rx: Receiver<WorkerMessage>, reports: Sender<JobReport>) {
        loop {
            let open = self.receive_waiting(&rx);
            match self.work() {
                Work::Report(report) => {
                    if reports.send(report).is_err() {
                        return;
                    }
                    continue;
                }
                Work::Done => continue,
                Work::Idle if !open => return,
                Work::Idle => {}
            }
            match rx.recv_timeout(Duration::from_secs(5)) {
                Ok(message) => self.receive(message),
                Err(RecvTimeoutError::Timeout) => self.idle(),
                Err(RecvTimeoutError::Disconnected) => return,
            }
        }
    }

    /// Do the next piece of work: the oldest task, else a chunk of a live
    /// recording.
    fn work(&mut self) -> Work {
        if let Some(task) = self.tasks.pop_front() {
            return match self.perform(task) {
                Some(report) => Work::Report(report),
                None => Work::Done,
            };
        }
        if self.live_step() {
            Work::Done
        } else {
            Work::Idle
        }
    }

    /// Nothing happened for a while: unload the models not used lately. The
    /// model of a recording stays loaded until its job.
    fn idle(&mut self) {
        if !self.unload_after.is_zero() && self.recordings.is_empty() {
            self.pipeline.engine.unload_idle(self.unload_after);
        }
    }

    /// Take every message that waits. False once the sender is gone.
    fn receive_waiting(&mut self, rx: &Receiver<WorkerMessage>) -> bool {
        loop {
            match rx.try_recv() {
                Ok(message) => self.receive(message),
                Err(TryRecvError::Empty) => return true,
                Err(TryRecvError::Disconnected) => return false,
            }
        }
    }

    fn receive(&mut self, message: WorkerMessage) {
        match message {
            WorkerMessage::Job(job) => self.tasks.push_back(Task::Job(job)),
            WorkerMessage::Preload(path) => self.tasks.push_back(Task::Preload(path)),
            WorkerMessage::Reconfigure(settings) => {
                self.tasks.push_back(Task::Reconfigure(settings))
            }
            WorkerMessage::Started {
                recording,
                profile,
                model,
                live,
                generation,
            } => {
                let starting = Recording::Starting {
                    profile,
                    model,
                    live,
                    generation,
                    audio: Vec::new(),
                };
                self.recordings.insert(recording, starting);
                self.tasks.push_back(Task::Start(recording));
            }
            WorkerMessage::Audio { recording, samples } => {
                match self.recordings.get_mut(&recording) {
                    Some(Recording::Starting {
                        live: true, audio, ..
                    }) => audio.extend_from_slice(&samples),
                    Some(Recording::Live { live, .. }) => {
                        if let Err(e) = live.feed(&samples) {
                            self.live_failed(recording, &e);
                        }
                    }
                    _ => {}
                }
            }
            WorkerMessage::Whole { recording } => match self.recordings.get_mut(&recording) {
                Some(Recording::Starting { live, audio, .. }) => {
                    *live = false;
                    audio.clear();
                }
                Some(state) => *state = Recording::Whole,
                None => {}
            },
            WorkerMessage::Discarded { recording } => {
                self.recordings.remove(&recording);
            }
        }
    }

    fn perform(&mut self, task: Task) -> Option<JobReport> {
        match task {
            Task::Job(job) => return Some(self.process(job)),
            Task::Preload(path) => {
                if let Err(e) = self.load(&path) {
                    log::error!("cannot preload model: {e:#}");
                    self.pipeline
                        .notifier
                        .notify(Notice::error("Cannot load the model", format!("{e:#}")));
                }
            }
            Task::Start(recording) => self.start(recording),
            Task::Reconfigure(settings) => self.reconfigure(*settings),
        }
        None
    }

    fn reconfigure(&mut self, settings: WorkerSettings) {
        self.pipeline
            .engine
            .reconfigure(settings.engine, &settings.models);
        self.pipeline.settings = settings.pipeline;
        self.downloads = settings.downloads;
        self.auto_download = settings.auto_download;
        self.unload_after = settings.unload_after;
    }

    fn load(&mut self, path: &Path) -> Result<()> {
        self.ensure_model(path)?;
        self.pipeline.engine.preload(path)
    }

    /// Load the model of a recording that started, so that its
    /// transcription does not wait for that, and prepare decoding it live.
    fn start(&mut self, recording: u64) {
        if !matches!(
            self.recordings.get(&recording),
            Some(Recording::Starting { .. })
        ) {
            return;
        }
        let Some(Recording::Starting {
            profile,
            model,
            live,
            generation,
            audio,
        }) = self.recordings.remove(&recording)
        else {
            return;
        };
        self.recordings.insert(recording, Recording::Whole);
        if let Err(e) = self.load(&model) {
            // The job reports it, should the model still be missing then.
            log::debug!("cannot load the model of recording {recording}: {e:#}");
            return;
        }
        if !live || self.pipeline.cancel.is_stale(generation) {
            return;
        }
        // The audio that arrived while the model loaded.
        let started = match LiveRecording::start(&mut self.pipeline.engine, profile, &model) {
            Ok(Some(mut decoding)) => decoding.feed(&audio).map(|()| Some(decoding)),
            other => other,
        };
        match started {
            Ok(Some(live)) => {
                log::debug!("decoding recording {recording} while it goes on");
                let live = Box::new(live);
                self.recordings
                    .insert(recording, Recording::Live { live, generation });
            }
            Ok(None) => {}
            Err(e) => self.live_failed(recording, &e),
        }
    }

    /// Decode one chunk of a recording that goes on, if one is ready.
    fn live_step(&mut self) -> bool {
        let cancel = &self.pipeline.cancel;
        let ready = self
            .recordings
            .iter_mut()
            .find_map(|(id, state)| match state {
                Recording::Live { live, generation }
                    if live.ready() && !cancel.is_stale(*generation) =>
                {
                    Some((*id, live))
                }
                _ => None,
            });
        let Some((recording, live)) = ready else {
            return false;
        };
        if let Err(e) = live.step(&mut self.pipeline.engine) {
            self.live_failed(recording, &e);
        }
        true
    }

    /// Decoding a recording live failed: it is transcribed whole after the
    /// stop.
    fn live_failed(&mut self, recording: u64, e: &anyhow::Error) {
        if !e.is::<Cancelled>() {
            log::warn!(
                "decoding while recording failed, the recording will be transcribed \
                 after the stop: {e:#}"
            );
        }
        self.recordings.insert(recording, Recording::Whole);
    }

    fn process(&mut self, job: Job) -> JobReport {
        let live = match self.recordings.remove(&job.id) {
            Some(Recording::Live { live, .. }) => Some(*live),
            _ => None,
        };
        let result = self
            .ensure_model(&job.model_path)
            .and_then(|()| self.pipeline.process_live(&job, live));
        JobReport {
            id: job.id,
            profile: job.profile.name.clone(),
            result,
        }
    }
}

// ---------------------------------------------------------------------------
// Feedback sounds
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct Feedback {
    config: FeedbackConfig,
    /// (samples, sample rate) per cue.
    start: (Arc<[f32]>, u32),
    stop: (Arc<[f32]>, u32),
    cancel: (Arc<[f32]>, u32),
}

impl Feedback {
    fn new(config: &FeedbackConfig) -> Feedback {
        let load = |custom: &Option<PathBuf>, cue: Cue| -> (Arc<[f32]>, u32) {
            if let Some(path) = custom {
                match audio::read_wav(&crate::config::expand_tilde(path)) {
                    Ok((samples, rate)) => return (samples.into(), rate),
                    Err(e) => log::warn!("feedback sound: {e:#}; using the built-in tone"),
                }
            }
            (audio::cue_tone(cue, 48_000).into(), 48_000)
        };
        Feedback {
            start: load(&config.start_sound, Cue::Start),
            stop: load(&config.stop_sound, Cue::Stop),
            cancel: load(&config.cancel_sound, Cue::Cancel),
            config: config.clone(),
        }
    }

    fn play(&self, cue: Cue) {
        self.play_then(cue, || {});
    }

    /// Play `cue`, then call `then`: at once when feedback sounds are off.
    fn play_then(&self, cue: Cue, then: impl FnOnce() + Send + 'static) {
        if !self.config.enabled {
            then();
            return;
        }
        let (samples, rate) = match cue {
            Cue::Start => self.start.clone(),
            Cue::Stop => self.stop.clone(),
            Cue::Cancel => self.cancel.clone(),
        };
        let volume = self.config.volume;
        let device = self.config.output_device.clone();
        // Playback blocks for the length of the sound, so it gets its own thread.
        let _ = std::thread::Builder::new()
            .name("feedback".into())
            .spawn(move || {
                audio::silence_alsa_errors();
                if let Err(e) = audio::play(&samples, rate, volume, device.as_deref()) {
                    log::debug!("feedback sound failed: {e:#}");
                }
                then();
            });
    }
}

// ---------------------------------------------------------------------------
// The last transcript again
// ---------------------------------------------------------------------------

/// A transcript kept, for the desktop: `diktat last` asked for it.
struct Delivery {
    transcript: Transcript,
    /// Which one, as `diktat history` numbers them: 1 is the last.
    number: u32,
    output: OutputConfig,
    /// The answer to `diktat last`, once the text is delivered.
    reply: Sender<Response>,
}

/// How answers and the log name transcript `number` of the history.
fn transcript_name(number: u32) -> String {
    match number {
        1 => "the last transcript".to_string(),
        n => format!("transcript {n}"),
    }
}

/// Deliver what `diktat last` asks for, one after the other, through `sink`,
/// which the dictations use too.
fn deliver_all(deliveries: Receiver<Delivery>, mut sink: impl TextSink, notifier: Notifier) {
    for delivery in deliveries {
        let response = deliver(
            &mut sink,
            &delivery.transcript,
            delivery.number,
            &delivery.output,
            &notifier,
        );
        let _ = delivery.reply.send(response);
    }
}

fn deliver(
    sink: &mut impl TextSink,
    transcript: &Transcript,
    number: u32,
    output: &OutputConfig,
    notifier: &Notifier,
) -> Response {
    let name = transcript_name(number);
    let mut text = transcript.text.clone();
    if output.append_trailing_space {
        text.push(' ');
    }
    match sink.emit(&text, output, &transcript.profile) {
        Ok(()) => {
            log::info!(
                "[{}] delivered {name} again ({} chars)",
                transcript.profile,
                transcript.text.chars().count()
            );
            Response::ok(match output.method {
                OutputMethod::Clipboard => format!("copied {name} to the clipboard"),
                OutputMethod::ExternalScript => format!("handed {name} to output.script"),
                OutputMethod::Direct => format!("typed {name}"),
                _ => format!("pasted {name}"),
            })
        }
        Err(e) => {
            let error = format!("{e:#}");
            log::error!("cannot deliver {name}: {error}");
            notifier.notify(Notice::error(
                format!("Text not delivered ({})", transcript.profile),
                format!("cannot deliver {name}; the details are in the log"),
            ));
            Response::error(format!("cannot deliver {name}: {error}"))
        }
    }
}

// ---------------------------------------------------------------------------
// Main loop
// ---------------------------------------------------------------------------

enum Event {
    /// From the shortcut registration of this number.
    Shortcut(u64, ShortcutMessage),
    /// The X server the daemon was started under is gone.
    XServerLost(String),
    Control(ControlMessage),
    Signal(i32),
    Report(JobReport),
}

/// What a matcher binding index means.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Binding {
    Profile(usize),
    Cancel,
}

/// Every configured shortcut in the order the matcher gets them, with what
/// each one does: the profiles that have a shortcut, then the cancel shortcut.
fn shortcut_bindings(resolved: &Resolved) -> (Vec<Binding>, Vec<Shortcut>) {
    let mut bindings = Vec::new();
    let mut shortcuts = Vec::new();
    for (i, p) in resolved.profiles.iter().enumerate() {
        if let Some(s) = &p.shortcut {
            bindings.push(Binding::Profile(i));
            shortcuts.push(s.clone());
        }
    }
    if let Some(s) = &resolved.cancel_shortcut {
        bindings.push(Binding::Cancel);
        shortcuts.push(s.clone());
    }
    (bindings, shortcuts)
}

fn forward<T: Send + 'static>(
    rx: Receiver<T>,
    tx: Sender<Event>,
    wrap: impl Fn(T) -> Event + Send + 'static,
) {
    std::thread::spawn(move || {
        for item in rx {
            if tx.send(wrap(item)).is_err() {
                break;
            }
        }
    });
}

/// How often the audio of a live recording goes to the worker.
const LIVE_FEED_INTERVAL: Duration = Duration::from_millis(200);

struct CurrentRecording {
    id: u64,
    live: bool,
    fed: Instant,
}

struct Daemon<M> {
    profiles: Vec<Arc<Profile>>,
    models: Vec<ResolvedModel>,
    default_profile: usize,
    coordinator: Coordinator,
    recorder: M,
    feedback: Feedback,
    cancel: CancelFlag,
    engine_cancel: transcribe_cpp::CancelToken,
    jobs: Sender<WorkerMessage>,
    extra_recording: Duration,
    /// Whether recordings are decoded while they go on.
    live: bool,
    /// The recording that goes on.
    recording: Option<CurrentRecording>,
    /// The id of the last recording; its job has the same id.
    next_job: u64,
    /// The jobs sent to the worker and not reported back: id and
    /// [`CancelFlag::current`] when queued.
    pending: BTreeMap<u64, u64>,
    completed: u64,
    failed: u64,
    /// Whether shortcuts work, as `diktat status` shows it.
    shortcuts: String,
    status_bar: StatusBar,
    /// The last transcript delivered and the ones before it, for `diktat
    /// last` and `diktat history`.
    history: History,
    /// The output `diktat last` delivers with, per profile that has its own
    /// (see [`Resolved::last_output`]); the global one for the others.
    last_outputs: HashMap<String, OutputConfig>,
    /// The global `output` section.
    output: OutputConfig,
    /// Where `diktat last` sends what goes to the desktop; `None` in a dry
    /// run, which prints it instead.
    desktop: Option<Sender<Delivery>>,
    /// `--save-audio`, for the recordings that never reach the worker.
    save_audio: Option<SaveAudio>,
    /// Shows the errors and warnings on the desktop.
    notifier: Notifier,
    /// Mutes the sound output while recording (`audio.mute_output`).
    mute: Option<OutputMute>,
    /// Why the recording a control request started or stopped failed, for
    /// the answer to that request.
    failure: Option<String>,
    /// The microphone of the latest recording.
    microphone: Option<audio::Input>,
    /// Whether the fallback to the default microphone was told (logged as a
    /// warning and shown on the desktop) since the configured one was last
    /// there, so that it is told once and not at every recording.
    fallback_told: bool,
    /// SIGUSR1 asked for the configuration to be read again.
    reload_wanted: bool,
}

impl<M: Microphone> Daemon<M> {
    /// `models` holds the resolved model of every profile, in profile order.
    fn new(
        resolved: &Resolved,
        models: Vec<ResolvedModel>,
        recorder: M,
        jobs: Sender<WorkerMessage>,
        cancel: CancelFlag,
        engine_cancel: transcribe_cpp::CancelToken,
        status_bar: StatusBar,
    ) -> Daemon<M> {
        let cfg = &resolved.config;
        let mut daemon = Daemon {
            coordinator: Coordinator::new(Vec::new(), Duration::ZERO),
            recorder,
            feedback: Feedback::new(&FeedbackConfig::default()),
            cancel,
            engine_cancel,
            jobs,
            extra_recording: Duration::ZERO,
            live: false,
            recording: None,
            next_job: 0,
            pending: BTreeMap::new(),
            completed: 0,
            failed: 0,
            shortcuts: "not registered".to_string(),
            status_bar,
            history: History::open(
                cfg.output.keep_last,
                cfg.output.history,
                resolved.history_file.as_deref(),
                history::now(),
            ),
            last_outputs: HashMap::new(),
            output: resolved.output.clone(),
            desktop: None,
            save_audio: None,
            notifier: Notifier::default(),
            mute: None,
            failure: None,
            microphone: None,
            fallback_told: false,
            reload_wanted: false,
            profiles: Vec::new(),
            models: Vec::new(),
            default_profile: 0,
        };
        daemon.configure(resolved, models);
        daemon
    }

    /// Take over what the daemon itself uses of the configuration; `models`
    /// holds the resolved model of every profile. No recording may be going
    /// on: it belongs to a profile by its position.
    fn configure(&mut self, resolved: &Resolved, models: Vec<ResolvedModel>) {
        let cfg = &resolved.config;
        let profiles: Vec<_> = resolved.profiles.iter().cloned().map(Arc::new).collect();
        let rules = profiles
            .iter()
            .map(|p| ProfileRule {
                activation: p.activation,
                hold_threshold: p.hold_threshold,
                extends: profiles
                    .iter()
                    .enumerate()
                    .filter(|(_, other)| match (&p.shortcut, &other.shortcut) {
                        (Some(mine), Some(theirs)) => mine.extends(theirs),
                        _ => false,
                    })
                    .map(|(i, _)| i)
                    .collect(),
            })
            .collect();
        let max_recording = Duration::from_secs(cfg.audio.max_recording_secs);
        self.coordinator = Coordinator::new(rules, max_recording);
        self.feedback = Feedback::new(&cfg.audio.feedback);
        self.extra_recording = Duration::from_millis(cfg.audio.extra_recording_ms);
        self.live = cfg.models.chunking.live && cfg.models.chunking.enabled && cfg.vad.enabled;
        self.history.configure(
            cfg.output.keep_last,
            cfg.output.history,
            resolved.history_file.as_deref(),
            history::now(),
        );
        self.last_outputs = profiles
            .iter()
            .map(|p| (p.name.clone(), resolved.last_output(&p.name).clone()))
            .collect();
        self.output = resolved.output.clone();
        self.default_profile = profiles
            .iter()
            .position(|p| p.name == resolved.default_profile)
            .unwrap_or(0);
        self.profiles = profiles;
        self.models = models;
    }

    /// Whether to read the configuration again now: asked for, and no
    /// recording goes on, which would lose its profile.
    fn take_reload(&mut self) -> bool {
        self.coordinator.recording().is_none() && std::mem::take(&mut self.reload_wanted)
    }

    fn profile_index(&self, name: Option<&str>) -> Result<usize, String> {
        match name {
            None => Ok(self.default_profile),
            Some(n) => self
                .profiles
                .iter()
                .position(|p| p.name == n)
                .ok_or_else(|| {
                    format!(
                        "unknown profile `{n}` (configured: {})",
                        self.profiles
                            .iter()
                            .map(|p| p.name.as_str())
                            .collect::<Vec<_>>()
                            .join(", ")
                    )
                }),
        }
    }

    fn input(&mut self, input: Input) {
        for action in self.coordinator.handle(input, Instant::now()) {
            self.perform(action);
        }
        self.show_status();
    }

    fn perform(&mut self, action: Action) {
        match action {
            Action::StartRecording { profile } => {
                let name = self.profiles[profile].name.clone();
                match self.recorder.start() {
                    Ok(input) => {
                        self.note_input(&input);
                        match &input.fallback_for {
                            Some(_) => log::info!(
                                "[{name}] recording from the default microphone `{}`",
                                input.name
                            ),
                            None => log::info!("[{name}] recording"),
                        }
                        self.microphone = Some(input);
                        let id = self.started(profile);
                        // The start tone is heard before the sound output
                        // goes quiet.
                        match &self.mute {
                            Some(mute) => {
                                let mute = mute.clone();
                                self.feedback.play_then(Cue::Start, move || mute.mute(id));
                            }
                            None => self.feedback.play(Cue::Start),
                        }
                    }
                    Err(e) => {
                        let error = format!("{e:#}");
                        log::error!("[{name}] cannot record: {error}");
                        self.notifier
                            .notify(Notice::error(format!("Cannot record ({name})"), &error));
                        self.failure = Some(format!("cannot record: {error}"));
                        self.coordinator.recording_failed();
                        self.feedback.play(Cue::Cancel);
                        self.status_bar.error(Instant::now());
                    }
                }
            }
            Action::TakeOverRecording { from, profile } => {
                log::info!(
                    "[{}] recording (taken over from {})",
                    self.profiles[profile].name,
                    self.profiles[from].name
                );
                self.taken_over(from, profile);
            }
            Action::StopRecording { profile } => {
                if !self.extra_recording.is_zero() {
                    std::thread::sleep(self.extra_recording);
                }
                let samples = self.recorder.stop();
                let p = self.profiles[profile].clone();
                let id = match self.recording.take() {
                    Some(recording) => recording.id,
                    None => {
                        self.next_job += 1;
                        self.next_job
                    }
                };
                if audio::is_digital_silence(&samples) {
                    // A muted or wrong input, not a quiet speaker: say what
                    // to check instead of transcribing it to nothing.
                    let report = self.recorder.silence_report();
                    log::warn!("[{}] {report}", p.name);
                    self.notifier.notify(Notice::error(
                        format!("The microphone records only silence ({})", p.name),
                        &report,
                    ));
                    self.failure = Some(report);
                    self.ended(id, Cue::Cancel);
                    self.status_bar.error(Instant::now());
                    if let Some(save) = &self.save_audio {
                        match save.save(id, &p.name, &samples) {
                            Ok(path) => log::debug!("recording {id}: saved {}", path.display()),
                            Err(e) => log::warn!("recording {id}: cannot save it: {e:#}"),
                        }
                    }
                    // The worker forgets what it decoded of it so far.
                    let _ = self.jobs.send(WorkerMessage::Discarded { recording: id });
                    return;
                }
                self.ended(id, Cue::Stop);
                log::info!(
                    "[{}] recorded {:.1}s, transcribing with {}",
                    p.name,
                    audio::duration_secs(samples.len(), MODEL_RATE),
                    self.models[profile].label
                );
                let generation = self.cancel.current();
                let job = Job {
                    id,
                    profile: p,
                    model_path: self.models[profile].path.clone(),
                    samples,
                    generation,
                };
                if self.jobs.send(WorkerMessage::Job(job)).is_ok() {
                    self.pending.insert(id, generation);
                } else {
                    self.worker_gone();
                }
            }
            Action::DiscardRecording { profile } => {
                self.recorder.discard();
                if let Some(recording) = self.recording.take() {
                    let _ = self.jobs.send(WorkerMessage::Discarded {
                        recording: recording.id,
                    });
                    if recording.live {
                        // Stop decoding it at once, even while no job is pending.
                        self.cancel.cancel_all();
                        self.engine_cancel.cancel();
                    }
                }
                log::info!("[{}] recording cancelled", self.profiles[profile].name);
                self.ended(self.next_job, Cue::Cancel);
            }
            Action::CancelJobs => {
                if !self.pending.is_empty() {
                    log::info!("cancelling {} pending transcription(s)", self.pending.len());
                    self.cancel.cancel_all();
                    self.engine_cancel.cancel();
                }
            }
        }
    }

    /// The lookup of `audio.input_device` found `input`: tell when it falls
    /// back to the default microphone, once until the configured one is
    /// there again.
    fn note_input(&mut self, input: &audio::Input) {
        match input.fallback_note() {
            Some(note) if !self.fallback_told => {
                log::warn!("{note}");
                self.notifier
                    .notify(Notice::warning("Microphone not found", note));
                self.fallback_told = true;
            }
            Some(_) => {}
            None if self.fallback_told => {
                log::info!("the configured microphone `{}` is there again", input.name);
                self.fallback_told = false;
            }
            None => {}
        }
    }

    /// A recording started: the worker loads its model now, and decodes
    /// the recording while it goes on if it can. Returns its id.
    fn started(&mut self, profile: usize) -> u64 {
        self.next_job += 1;
        let recording = CurrentRecording {
            id: self.next_job,
            live: self.live,
            fed: Instant::now(),
        };
        let started = WorkerMessage::Started {
            recording: recording.id,
            profile: self.profiles[profile].clone(),
            model: self.models[profile].path.clone(),
            live: recording.live,
            generation: self.cancel.current(),
        };
        if self.jobs.send(started).is_err() {
            self.worker_gone();
        }
        self.recording = Some(recording);
        self.next_job
    }

    /// Recording `id` ended: restore the sound output, then play `cue`, so
    /// that it is heard.
    fn ended(&self, id: u64, cue: Cue) {
        match &self.mute {
            Some(mute) => {
                let feedback = self.feedback.clone();
                mute.restore(id, move || feedback.play(cue));
            }
            None => self.feedback.play(cue),
        }
    }

    /// Another profile took the recording over. If it transcribes
    /// differently, what was decoded so far is dropped and its model loaded.
    fn taken_over(&mut self, from: usize, to: usize) {
        let Some(recording) = &mut self.recording else {
            return;
        };
        if self.models[from].path == self.models[to].path
            && live::same_transcript(&self.profiles[from], &self.profiles[to])
        {
            return;
        }
        if recording.live {
            recording.live = false;
            let _ = self.jobs.send(WorkerMessage::Whole {
                recording: recording.id,
            });
        }
        if self.models[from].path != self.models[to].path {
            let _ = self
                .jobs
                .send(WorkerMessage::Preload(self.models[to].path.clone()));
        }
    }

    /// Send the audio recorded since the last time to the worker, when the
    /// recording is decoded live.
    fn feed_live(&mut self) {
        let Some(recording) = &mut self.recording else {
            return;
        };
        if !recording.live {
            return;
        }
        recording.fed = Instant::now();
        let samples = self.recorder.take_new();
        if samples.is_empty() {
            return;
        }
        let audio = WorkerMessage::Audio {
            recording: recording.id,
            samples,
        };
        if self.jobs.send(audio).is_err() {
            recording.live = false;
        }
    }

    /// Called often from the main loop.
    fn pump(&mut self) {
        if self
            .recording
            .as_ref()
            .is_some_and(|r| r.live && r.fed.elapsed() >= LIVE_FEED_INTERVAL)
        {
            self.feed_live();
        }
        // The error icon ends after its time.
        self.show_status();
    }

    /// The state for status bars. Cancelled jobs no longer count, although
    /// the worker reports them only when it gets to them.
    fn bar_state(&self) -> status::State {
        if self.coordinator.recording().is_some() {
            status::State::Recording
        } else if self
            .pending
            .values()
            .any(|&generation| !self.cancel.is_stale(generation))
        {
            status::State::Transcribing
        } else {
            status::State::Idle
        }
    }

    fn show_status(&mut self) {
        let state = self.bar_state();
        self.status_bar.show(state, Instant::now());
    }

    fn report(&mut self, report: JobReport) {
        self.pending.remove(&report.id);
        match report.result {
            Ok(Outcome::Delivered { text, .. }) => {
                self.completed += 1;
                self.history.add(&report.profile, &text, history::now());
            }
            Ok(Outcome::DeliveryFailed { text, error }) => {
                self.history.add(&report.profile, &text, history::now());
                let mut body =
                    String::from("the text could not be delivered; the details are in the log");
                if self.history.last().is_some() {
                    body.push_str("; `diktat last` delivers it again");
                }
                let summary = format!("Text not delivered ({})", report.profile);
                self.fail(&report.profile, &error, Notice::error(summary, body));
            }
            Ok(Outcome::NoSpeech) => log::info!("[{}] no speech detected", report.profile),
            Ok(Outcome::EmptyTranscript) => {
                log::info!("[{}] the model returned no text", report.profile)
            }
            Ok(Outcome::Cancelled) => {
                log::info!("[{}] job {} cancelled", report.profile, report.id)
            }
            Err(e) => {
                let error = format!("{e:#}");
                let summary = format!("Dictation failed ({})", report.profile);
                self.fail(&report.profile, &error, Notice::error(summary, &error));
            }
        }
        self.show_status();
    }

    /// A dictation failed with `error`: log it, play the error tone and show
    /// `notice`.
    fn fail(&mut self, profile: &str, error: &str, notice: Notice) {
        self.failed += 1;
        log::error!("[{profile}] {error}");
        self.notifier.notify(notice);
        self.feedback.play(Cue::Cancel);
        self.status_bar.error(Instant::now());
    }

    fn worker_gone(&self) {
        let error = "the transcription worker is gone";
        log::error!("{error}");
        self.notifier.notify(Notice::error(
            "Dictation failed",
            format!("{error}; restart diktat (the log says why it ended)"),
        ));
    }

    fn status(&self) -> Status {
        let recording = self.coordinator.recording();
        Status {
            state: if recording.is_some() {
                "recording"
            } else if !self.pending.is_empty() {
                "transcribing"
            } else {
                "idle"
            }
            .to_string(),
            recording_profile: recording.map(|i| self.profiles[i].name.clone()),
            pending_jobs: self.pending.len(),
            profiles: self
                .profiles
                .iter()
                .zip(&self.models)
                .map(|(p, m)| ProfileStatus {
                    name: p.name.clone(),
                    shortcut: p.shortcut.as_ref().map(|s| s.to_string()),
                    model: m.label.clone(),
                    model_present: m.is_present(),
                })
                .collect(),
            shortcuts: self.shortcuts.clone(),
            completed: self.completed,
            failed: self.failed,
            last_transcript: match self.history.last() {
                _ if !self.history.is_kept() => "off",
                Some(_) => "kept",
                None => "none",
            }
            .to_string(),
            microphone: self.microphone.as_ref().map(|m| MicrophoneStatus {
                name: m.name.clone(),
                fallback_for: m.fallback_for.clone(),
            }),
        }
    }

    /// Answer a control request on `reply`.
    fn control(&mut self, request: Request, reply: Sender<Response>) {
        let response = match request {
            Request::Toggle { profile } => match self.profile_index(profile.as_deref()) {
                Ok(i) => self.answer(Input::Toggle { profile: i }),
                Err(e) => Response::error(e),
            },
            Request::Start { profile } => match self.profile_index(profile.as_deref()) {
                Ok(i) => self.answer(Input::Start { profile: i }),
                Err(e) => Response::error(e),
            },
            Request::Stop => self.answer(Input::Stop),
            Request::Cancel => {
                self.input(Input::Cancel);
                Response::ok("cancelled")
            }
            Request::Status => {
                let status = self.status();
                Response {
                    message: status.state.clone(),
                    status: Some(status),
                    ..Response::ok("")
                }
            }
            Request::Last { how, number } => {
                return self.last(how, number.unwrap_or(1), reply);
            }
            Request::History => self.list_history(),
            Request::ClearHistory => self.clear_history(),
        };
        let _ = reply.send(response);
    }

    /// Forget the transcripts that are past `output.history` by now.
    fn prune_history(&mut self) {
        self.history.prune(history::now());
    }

    /// `diktat history`: the transcripts kept, newest first.
    fn list_history(&mut self) -> Response {
        if !self.history.is_kept() {
            return Response::error("no transcripts are kept (output.keep_last is false)");
        }
        self.prune_history();
        Response {
            history: Some(self.history.entries().to_vec()),
            ..Response::ok("")
        }
    }

    /// `diktat history clear`: forget every transcript kept.
    fn clear_history(&mut self) -> Response {
        if !self.history.is_kept() {
            return Response::ok("no transcripts are kept (output.keep_last is false)");
        }
        match self.history.clear() {
            0 => Response::ok("no transcript was kept"),
            1 => Response::ok("forgot 1 transcript"),
            n => Response::ok(format!("forgot {n} transcripts")),
        }
    }

    /// `diktat last [N]`: deliver transcript `number` of the history (1 is
    /// the last one) again, with the output of the profile it came from
    /// when that has its own, else the global `output` section; or as `how`
    /// says.
    /// What goes to the desktop is delivered by the output thread, which
    /// answers on `reply` once it is done.
    fn last(&mut self, how: LastDelivery, number: u32, reply: Sender<Response>) {
        let answer = |response| {
            let _ = reply.send(response);
        };
        if !self.history.is_kept() {
            return answer(Response::error(
                "the last transcript is not kept (output.keep_last is false)",
            ));
        }
        self.prune_history();
        let entries = self.history.entries();
        let index = usize::try_from(number)
            .unwrap_or(usize::MAX)
            .saturating_sub(1);
        let transcript = match entries.get(index) {
            Some(t) => t.clone(),
            None if entries.is_empty() => {
                return answer(Response::error(
                    "no transcript is kept yet: dictate something first",
                ))
            }
            None if self.history.keeps_only_the_last() => {
                return answer(Response::error(format!(
                    "there is no transcript {number}: only the last one is kept \
                     (output.history.keep is 0)"
                )))
            }
            None => {
                return answer(Response::error(format!(
                    "there is no transcript {number}: {} kept (`diktat history` lists them)",
                    match entries.len() {
                        1 => "1 is".to_string(),
                        n => format!("{n} are"),
                    }
                )))
            }
        };
        let output = self
            .last_outputs
            .get(&transcript.profile)
            .unwrap_or(&self.output)
            .clone();
        let output = match how {
            LastDelivery::Print => return answer(Response::print(transcript.text)),
            LastDelivery::Copy => OutputConfig {
                method: OutputMethod::Clipboard,
                append_trailing_space: false,
                ..output
            },
            LastDelivery::Output => output,
        };
        match (output.method, &self.desktop) {
            (OutputMethod::None, _) => answer(Response::ok(format!(
                "output.method is none: {} was not delivered",
                transcript_name(number)
            ))),
            // The daemon's stdout is not where the user looks.
            (OutputMethod::Stdout, _) | (_, None) => answer(Response::print(transcript.text)),
            (_, Some(desktop)) => {
                let delivery = Delivery {
                    transcript,
                    number,
                    output,
                    reply,
                };
                if let Err(mpsc::SendError(delivery)) = desktop.send(delivery) {
                    let _ = delivery
                        .reply
                        .send(Response::error("the output of the daemon is gone"));
                }
            }
        }
    }

    /// Handle `input`, which may start or stop a recording: the answer says
    /// why when the recording cannot start or records only silence.
    fn answer(&mut self, input: Input) -> Response {
        self.failure = None;
        self.input(input);
        match self.failure.take() {
            Some(failure) => Response::error(failure),
            None => self.state_response(),
        }
    }

    fn state_response(&self) -> Response {
        match self.coordinator.recording() {
            Some(i) => {
                let profile = &self.profiles[i].name;
                match self.microphone.as_ref().and_then(|m| m.fallback_note()) {
                    Some(note) => Response::ok(format!("recording ({profile}); {note}")),
                    None => Response::ok(format!("recording ({profile})")),
                }
            }
            None if !self.pending.is_empty() => Response::ok("transcribing"),
            None => Response::ok("idle"),
        }
    }
}

/// Removes the control socket when the daemon stops, including a start that
/// fails after the socket was bound.
struct SocketFile<'a>(&'a Path);

impl Drop for SocketFile<'_> {
    fn drop(&mut self) {
        std::fs::remove_file(self.0).ok();
    }
}

/// How long the daemon may take to stop before [`limit_shutdown`] ends it;
/// more than [`SHUTDOWN_RESTORE_WAIT`].
pub const SHUTDOWN_WAIT: Duration = Duration::from_secs(8);

/// End the process as `signal` does by default when it is still there after
/// [`SHUTDOWN_WAIT`]. The main loop or the shutdown may hang, e.g. in a sound
/// server that does not answer, and would keep the control socket for good.
fn limit_shutdown(signal: i32) {
    let timer = std::thread::Builder::new()
        .name("shutdown".into())
        .spawn(move || {
            std::thread::sleep(SHUTDOWN_WAIT);
            // On a thread of its own: writing the log may be what hangs.
            std::thread::spawn(|| log::error!("the shutdown hangs; diktat ends without it"));
            std::thread::sleep(Duration::from_millis(100));
            let _ = signal_hook::low_level::emulate_default_handler(signal);
        });
    if let Err(e) = timer {
        log::warn!("cannot limit how long the shutdown takes: {e}");
    }
}

/// Run the daemon until SIGINT/SIGTERM or the end of the X server it was
/// started under.
pub fn run(mut resolved: Resolved, options: RunOptions, reload: Reload) -> Result<()> {
    // May wait for a daemon that is shutting down. Before the signal
    // handlers, so that Ctrl+C ends the wait at once.
    control::make_way(&options.socket)?;
    // Before the socket exists: from then on scripts and systemd see a running
    // daemon, and a signal must not kill it while the speech engine starts
    // (finding the GPUs can take seconds). Early signals wait for the main loop.
    let mut signals = signal_hook::iterator::Signals::new([
        signal_hook::consts::SIGINT,
        signal_hook::consts::SIGTERM,
        signal_hook::consts::SIGUSR1,
        signal_hook::consts::SIGUSR2,
    ])
    .context("cannot install signal handlers")?;
    let models = resolve_models(&resolved)?;
    let (tx, rx) = mpsc::channel::<Event>();
    {
        let tx = tx.clone();
        std::thread::Builder::new()
            .name("signals".into())
            .spawn(move || {
                for signal in signals.forever() {
                    if [signal_hook::consts::SIGINT, signal_hook::consts::SIGTERM].contains(&signal)
                    {
                        limit_shutdown(signal);
                        log::info!("shutting down");
                    }
                    if tx.send(Event::Signal(signal)).is_err() {
                        break;
                    }
                }
            })
            .context("cannot start signal thread")?;
    }
    let listener = control::bind(&options.socket)?;
    let _socket_file = SocketFile(&options.socket);
    let cfg = &resolved.config;
    let notifier = Notifier::start(&cfg.notifications).unwrap_or_else(|e| {
        log::warn!("desktop notifications are off: {e:#}");
        Notifier::default()
    });
    // Restores first what a daemon killed while recording left muted.
    let mute = if cfg.audio.mute_output {
        Some(start_mute(&resolved, &notifier)?)
    } else {
        muter(&resolved, &notifier).recover();
        None
    };

    engine::init_native_logging();
    log::info!(
        "diktat {} ({})",
        env!("CARGO_PKG_VERSION"),
        engine::engine_version()
    );
    log::debug!("compute devices: {:?}", engine::compute_devices());

    announce(&resolved, &models, options.dry_run, &notifier);

    // Worker: owns the engine, the LLM client and the output.
    let settings = worker_settings(&resolved, &models, options.save_audio.clone())?;
    let engine = Engine::new(settings.engine.clone());
    let engine_cancel = engine.cancel_token();
    let cancel = CancelFlag::default();
    let (job_tx, job_rx) = mpsc::channel::<WorkerMessage>();
    let (report_tx, report_rx) = mpsc::channel::<JobReport>();
    let worker_cancel = cancel.clone();
    // One output for the dictations and `diktat last`, used by one at a time.
    let desktop = (!options.dry_run).then(|| Arc::new(Mutex::new(DesktopSink::system())));
    let worker_desktop = desktop.clone();
    let worker_notifier = notifier.clone();
    std::thread::Builder::new()
        .name("worker".into())
        .spawn(move || {
            let sink: Box<dyn TextSink> = match worker_desktop {
                Some(desktop) => Box::new(desktop),
                None => Box::new(StdoutSink),
            };
            let pipeline = Pipeline {
                engine,
                post: HttpLlm,
                sink,
                settings: settings.pipeline,
                cancel: worker_cancel,
                notifier: worker_notifier,
            };
            Worker::new(
                pipeline,
                settings.downloads,
                settings.auto_download,
                settings.unload_after,
            )
            .run(job_rx, report_tx)
        })
        .context("cannot start worker thread")?;

    fetch_missing(&models, cfg.models.auto_download, &notifier)?;
    preload(&resolved, &models, &job_tx);

    // Event sources.
    forward(report_rx, tx.clone(), Event::Report);

    let (control_tx, control_rx) = mpsc::channel::<ControlMessage>();
    std::thread::Builder::new()
        .name("control".into())
        .spawn(move || control::serve(listener, control_tx))
        .context("cannot start control thread")?;
    forward(control_rx, tx.clone(), Event::Control);

    watch_x_server(tx.clone())?;
    let (mut bindings, shortcuts) = shortcut_bindings(&resolved);
    let mut registration = 0;
    let (shortcut_state, mut grabs) = register_shortcuts(shortcuts, registration, &tx, &notifier);

    let mut daemon = Daemon::new(
        &resolved,
        models,
        Recorder::new(cfg.audio.input_device.clone()),
        job_tx,
        cancel,
        engine_cancel,
        StatusBar::new(&cfg.status, &resolved.status_file),
    );
    daemon.shortcuts = shortcut_state;
    daemon.save_audio = options.save_audio.clone();
    daemon.notifier = notifier.clone();
    daemon.mute = mute;
    check_microphone(&mut daemon, cfg.audio.input_device.as_deref());
    if let Some(desktop) = desktop {
        let (delivery_tx, delivery_rx) = mpsc::channel::<Delivery>();
        let notifier = notifier.clone();
        std::thread::Builder::new()
            .name("output".into())
            .spawn(move || deliver_all(delivery_rx, desktop, notifier))
            .context("cannot start output thread")?;
        daemon.desktop = Some(delivery_tx);
    }
    // Replaces what a daemon that did not stop cleanly left in the bar.
    daemon.show_status();

    log::info!("ready (control socket {})", options.socket.display());
    let result = loop {
        match rx.recv_timeout(Duration::from_millis(100)) {
            // What a registration replaced by a reload still sent is dropped.
            Ok(Event::Shortcut(of, _)) if of != registration => {}
            Ok(Event::Shortcut(_, ShortcutMessage::Hotkey(event))) => {
                dispatch_hotkey(&mut daemon, &bindings, event)
            }
            Ok(Event::XServerLost(reason) | Event::Shortcut(_, ShortcutMessage::Lost(reason))) => {
                // Like every program of an X session, diktat ends with it: a
                // daemon left behind would keep the next session's from
                // starting. An error, so that systemd starts the service again.
                break Err(anyhow!("the connection to the X server ended ({reason})"));
            }
            Ok(Event::Control((request, reply))) => daemon.control(request, reply),
            Ok(Event::Signal(signal)) => {
                if signal == signal_hook::consts::SIGUSR2 {
                    let profile = daemon.default_profile;
                    daemon.input(Input::Toggle { profile });
                } else if signal == signal_hook::consts::SIGUSR1 {
                    daemon.reload_wanted = true;
                    if daemon.coordinator.recording().is_some() {
                        log::info!("the configuration is reloaded after this recording");
                    }
                } else {
                    break Ok(());
                }
            }
            Ok(Event::Report(report)) => daemon.report(report),
            Err(RecvTimeoutError::Timeout) => {
                daemon.input(Input::Tick);
                daemon.prune_history();
            }
            Err(RecvTimeoutError::Disconnected) => break Ok(()),
        }
        daemon.pump();
        if daemon.take_reload() {
            match prepare_reload(&reload, &resolved, &options, &notifier) {
                Ok(next) => {
                    notifier.configure(&next.resolved.config.notifications);
                    // The old grabs go first: the new ones may overlap them.
                    drop(grabs.take());
                    registration += 1;
                    let (new_bindings, shortcuts) = shortcut_bindings(&next.resolved);
                    bindings = new_bindings;
                    (daemon.shortcuts, grabs) =
                        register_shortcuts(shortcuts, registration, &tx, &notifier);
                    apply_reload(&mut daemon, &resolved, &next, &notifier);
                    if daemon
                        .jobs
                        .send(WorkerMessage::Reconfigure(Box::new(next.worker)))
                        .is_err()
                    {
                        daemon.worker_gone();
                    }
                    preload(&next.resolved, &next.models, &daemon.jobs);
                    if let Err(e) = fetch_missing(
                        &next.models,
                        next.resolved.config.models.auto_download,
                        &notifier,
                    ) {
                        log::error!("{e:#}");
                    }
                    daemon.show_status();
                    resolved = next.resolved;
                    log::info!("configuration reloaded");
                }
                Err(e) => {
                    let why = format!("{e:#}; the configuration in use stays");
                    log::error!("configuration not reloaded: {why}");
                    notifier.notify(Notice::error("Configuration not reloaded", why));
                    daemon.status_bar.error(Instant::now());
                }
            }
        }
    };
    daemon.recorder.discard();
    if let Some(mute) = &daemon.mute {
        mute.restore(daemon.next_job, || {});
        if !mute.settle(SHUTDOWN_RESTORE_WAIT) {
            log::warn!("the sound output was not restored in time; the next start restores it");
        }
    }
    result
}

fn muter(resolved: &Resolved, notifier: &Notifier) -> Muter<SystemRunner> {
    Muter::new(
        SystemRunner::default(),
        Some(resolved.mute_marker.clone()),
        notifier.clone(),
    )
}

fn start_mute(resolved: &Resolved, notifier: &Notifier) -> Result<OutputMute> {
    OutputMute::start(muter(resolved, notifier))
}

/// Say what the daemon runs with, and what is wrong with it.
fn announce(resolved: &Resolved, models: &[ResolvedModel], dry_run: bool, notifier: &Notifier) {
    let cfg = &resolved.config;
    let profiles = &resolved.profiles;
    for (p, m) in profiles.iter().zip(models) {
        log::info!(
            "profile {}: {} -> {}{}{}",
            p.name,
            p.shortcut
                .as_ref()
                .map(|s| s.to_string())
                .unwrap_or_else(|| "(no shortcut)".into()),
            m.label,
            match p.post_process.as_ref().map(|pp| pp.remote_host()) {
                Some(Some(host)) => format!(" + LLM at {host}"),
                Some(None) => " + LLM".to_string(),
                None => String::new(),
            },
            if m.is_present() {
                ""
            } else {
                " [not downloaded]"
            }
        );
    }
    for why in resolved.plain_http_warnings() {
        log::warn!("{why}");
    }
    let obsolete = cfg.hotkeys.obsolete();
    if !obsolete.is_empty() {
        log::warn!("{}", config::obsolete_options_message(&obsolete));
    }

    // `diktat last` delivers with the global output what a profile without
    // an output of its own (or one no longer configured) dictated.
    let needs_x11 = profiles
        .iter()
        .map(|p| p.output.method)
        .chain(cfg.output.keep_last.then_some(resolved.output.method))
        .any(|method| method.uses_xdotool() || method.uses_clipboard());
    if needs_x11 && !dry_run && std::env::var_os("DISPLAY").is_none() {
        let why = "DISPLAY is not set, so text cannot be pasted or typed. Under systemd run \
                   `systemctl --user import-environment DISPLAY XAUTHORITY` before starting the \
                   service.";
        log::warn!("{why}");
        notifier.notify(Notice::warning("Text cannot be pasted", why));
    }
}

/// Load the models of `models.preload`.
fn preload(resolved: &Resolved, models: &[ResolvedModel], jobs: &Sender<WorkerMessage>) {
    for name in &resolved.config.models.preload {
        if let Some(i) = resolved.profiles.iter().position(|p| &p.name == name) {
            let _ = jobs.send(WorkerMessage::Preload(models[i].path.clone()));
        }
    }
}

/// A muted or missing default microphone is refused at every recording
/// start, and a missing configured one replaced by the default; say it
/// before the first one too.
fn check_microphone<M: Microphone>(daemon: &mut Daemon<M>, device: Option<&str>) {
    match audio::input_device(device) {
        Ok((input, silenced)) => {
            daemon.note_input(&input);
            match silenced {
                Some(source) => {
                    let why = format!(
                        "microphone `{}`: {source}; until then dictation cannot record",
                        input.name
                    );
                    log::warn!("{why}");
                    let summary = match source.why {
                        audio::SourceSilenced::Missing => "No microphone",
                        _ => "Microphone off",
                    };
                    daemon.notifier.notify(Notice::warning(summary, why));
                }
                None => log::debug!("microphone: {}", input.name),
            }
        }
        Err(e) => {
            log::warn!("{e:#}");
            daemon
                .notifier
                .notify(Notice::warning("No microphone", format!("{e:#}")));
        }
    }
}

/// A configuration read again, with everything of it that can fail done.
struct Reloaded {
    resolved: Resolved,
    models: Vec<ResolvedModel>,
    worker: WorkerSettings,
    /// Set when `audio.mute_output` was switched on.
    mute: Option<OutputMute>,
}

fn prepare_reload(
    reload: &Reload,
    old: &Resolved,
    options: &RunOptions,
    notifier: &Notifier,
) -> Result<Reloaded> {
    let resolved = reload()?;
    let models = resolve_models(&resolved)?;
    let worker = worker_settings(&resolved, &models, options.save_audio.clone())?;
    let mute = (resolved.config.audio.mute_output && !old.config.audio.mute_output)
        .then(|| start_mute(&resolved, notifier))
        .transpose()?;
    Ok(Reloaded {
        resolved,
        models,
        worker,
        mute,
    })
}

/// Put `next` to use in place of `old`; the shortcuts are registered by the
/// caller.
fn apply_reload(
    daemon: &mut Daemon<Recorder>,
    old: &Resolved,
    next: &Reloaded,
    notifier: &Notifier,
) {
    let (cfg, was) = (&next.resolved.config, &old.config);
    announce(
        &next.resolved,
        &next.models,
        daemon.desktop.is_none(),
        notifier,
    );
    daemon.configure(&next.resolved, next.models.clone());
    if cfg.status != was.status || next.resolved.status_file != old.status_file {
        // The old one removes its file when dropped, so it goes first.
        daemon.status_bar = StatusBar::silent(&cfg.status);
        daemon.status_bar = StatusBar::new(&cfg.status, &next.resolved.status_file);
    }
    if !cfg.audio.mute_output {
        daemon.mute = None;
    } else if let Some(mute) = &next.mute {
        daemon.mute = Some(mute.clone());
    }
    if cfg.audio.input_device != was.audio.input_device {
        daemon.recorder = Recorder::new(cfg.audio.input_device.clone());
        daemon.microphone = None;
        daemon.fallback_told = false;
        check_microphone(daemon, cfg.audio.input_device.as_deref());
    }
}

/// How long the daemon waits at shutdown for the sound output to be
/// restored.
const SHUTDOWN_RESTORE_WAIT: Duration = Duration::from_secs(5);

/// Report the end of the X server of `$DISPLAY`, if one can be reached now,
/// over a connection that needs no shortcut to be registered.
fn watch_x_server(tx: Sender<Event>) -> Result<()> {
    let Ok((conn, _)) = x11rb::connect(None) else {
        return Ok(());
    };
    std::thread::Builder::new()
        .name("x11-server".into())
        .spawn(move || loop {
            if let Err(e) = conn.wait_for_event() {
                limit_shutdown(signal_hook::consts::SIGABRT);
                let _ = tx.send(Event::XServerLost(e.to_string()));
                break;
            }
        })
        .context("cannot start X11 thread")?;
    Ok(())
}

/// Register the shortcuts with the X server and forward their events to
/// `tx`, marked with `registration`. Returns the state `diktat status`
/// reports, and the grabs, which last until they are dropped.
fn register_shortcuts(
    shortcuts: Vec<Shortcut>,
    registration: u64,
    tx: &Sender<Event>,
    notifier: &Notifier,
) -> (String, Option<xgrab::Grabs>) {
    if shortcuts.is_empty() {
        log::warn!("no shortcuts configured; use `diktat toggle <profile>` to dictate");
        return ("none configured".to_string(), None);
    }
    if std::env::var_os("DISPLAY").is_none() {
        let why = "DISPLAY is not set, so shortcuts cannot be registered with the X server \
                   (`diktat toggle` still works). Under systemd run \
                   `systemctl --user import-environment DISPLAY XAUTHORITY` before starting the \
                   service.";
        log::error!("{why}");
        notifier.notify(Notice::error("Shortcuts unavailable", why));
        return ("unavailable: DISPLAY is not set".to_string(), None);
    }
    let count = shortcuts.len();
    let (shortcut_tx, shortcut_rx) = mpsc::channel::<ShortcutMessage>();
    match xgrab::register(shortcuts, shortcut_tx) {
        Ok((grabs, warnings)) => {
            for w in &warnings {
                log::warn!("{w}");
                notifier.notify(Notice::error("Shortcut unavailable", w));
            }
            forward(shortcut_rx, tx.clone(), move |message| {
                if matches!(message, ShortcutMessage::Lost(_)) {
                    // The daemon ends, see the main loop; from here, because
                    // that may hang. SIGABRT counts as a failure for systemd.
                    limit_shutdown(signal_hook::consts::SIGABRT);
                }
                Event::Shortcut(registration, message)
            });
            log::debug!(
                "registered {} of {count} shortcut(s) with the X server",
                count - warnings.len()
            );
            let state = if warnings.is_empty() {
                "registered".to_string()
            } else {
                format!("registered, {} with problems (see the log)", warnings.len())
            };
            (state, Some(grabs))
        }
        Err(e) => {
            let why = format!("cannot register shortcuts (`diktat toggle` still works): {e:#}");
            log::error!("{why}");
            notifier.notify(Notice::error("Shortcuts unavailable", why));
            (format!("unavailable: {e:#}"), None)
        }
    }
}

fn dispatch_hotkey<M: Microphone>(
    daemon: &mut Daemon<M>,
    bindings: &[Binding],
    event: HotkeyEvent,
) {
    match event {
        HotkeyEvent::Pressed(i) => match bindings[i] {
            Binding::Profile(profile) => {
                log::debug!("shortcut down: {}", daemon.profiles[profile].name);
                daemon.input(Input::Press { profile });
            }
            Binding::Cancel => {
                log::debug!("cancel shortcut");
                daemon.input(Input::Cancel);
            }
        },
        HotkeyEvent::Released(i) => {
            if let Binding::Profile(profile) = bindings[i] {
                log::debug!("shortcut up: {}", daemon.profiles[profile].name);
                daemon.input(Input::Release { profile });
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Config;
    use crate::hotkey::Matcher;
    use crate::mute::fake::FakeRunner;
    use crate::notify;
    use std::cell::RefCell;
    use std::rc::Rc;

    /// What the fake microphone was asked to do.
    #[derive(Default)]
    struct MicState {
        fail_start: bool,
        recording: bool,
        discarded: usize,
        /// How often new audio was taken.
        taken: usize,
        /// What `stop` returns instead of a recording with sound in it.
        recorded: Option<Vec<f32>>,
        /// The `audio.input_device` setting whose microphone is not there,
        /// so that the default one records.
        fallback_for: Option<String>,
    }

    #[derive(Clone, Default)]
    struct FakeMic(Rc<RefCell<MicState>>);

    impl Microphone for FakeMic {
        fn start(&mut self) -> Result<audio::Input> {
            let mut state = self.0.borrow_mut();
            if state.fail_start {
                bail!("no microphone");
            }
            state.recording = true;
            Ok(match &state.fallback_for {
                Some(wanted) => audio::Input {
                    name: "Default Audio Device".into(),
                    fallback_for: Some(wanted.clone()),
                },
                None => audio::Input {
                    name: "USB Headset".into(),
                    fallback_for: None,
                },
            })
        }

        fn take_new(&mut self) -> Vec<f32> {
            let mut state = self.0.borrow_mut();
            if !state.recording {
                return Vec::new();
            }
            state.taken += 1;
            vec![0.25; 160]
        }

        fn stop(&mut self) -> Vec<f32> {
            let mut state = self.0.borrow_mut();
            state.recording = false;
            state.recorded.clone().unwrap_or_else(|| vec![0.25; 1600])
        }

        fn discard(&mut self) {
            let mut state = self.0.borrow_mut();
            state.recording = false;
            state.discarded += 1;
        }

        fn silence_report(&self) -> String {
            "the fake microphone delivered only digital silence".into()
        }
    }

    const CONFIG: &str = r#"
default_profile: beta
audio:
  extra_recording_ms: 0
  feedback:
    enabled: false
hotkeys:
  cancel: f10
profiles:
  alpha:
    shortcut: f8
    model: /models/alpha.gguf
    activation: push_to_talk
  beta:
    shortcut: f9
    model: /models/beta.gguf
    activation: toggle
"#;

    const F8: u16 = 66;
    const F9: u16 = 67;
    const F10: u16 = 68;

    /// A daemon with a fake microphone and no worker: queued jobs stay in
    /// `queued`, desktop notifications in `notices`.
    struct Rig {
        daemon: Daemon<FakeMic>,
        mic: FakeMic,
        queued: Receiver<WorkerMessage>,
        notices: Receiver<Notice>,
        resolved: Resolved,
    }

    /// The desktop notifications since the last look.
    fn notices(t: &Rig) -> Vec<Notice> {
        t.notices.try_iter().collect()
    }

    fn rig(yaml: &str) -> Rig {
        let resolved = Config::from_yaml(yaml)
            .unwrap()
            .resolve_with(&|_| None)
            .unwrap();
        let models = resolve_models(&resolved).unwrap();
        let (jobs, queued) = mpsc::channel();
        let mic = FakeMic::default();
        let mut daemon = Daemon::new(
            &resolved,
            models,
            mic.clone(),
            jobs,
            CancelFlag::default(),
            transcribe_cpp::CancelToken::new(),
            StatusBar::silent(&resolved.config.status),
        );
        let (notifier, notices) = Notifier::channel();
        daemon.notifier = notifier;
        Rig {
            daemon,
            mic,
            queued,
            notices,
            resolved,
        }
    }

    /// Send `request` to the daemon; the answer it gives at once.
    fn ask<M: Microphone>(daemon: &mut Daemon<M>, request: Request) -> Response {
        let (reply, answer) = mpsc::channel();
        daemon.control(request, reply);
        answer.try_recv().expect("an answer at once")
    }

    fn start(profile: &str) -> Request {
        Request::Start {
            profile: Some(profile.to_string()),
        }
    }

    fn toggle(profile: &str) -> Request {
        Request::Toggle {
            profile: Some(profile.to_string()),
        }
    }

    /// The next job queued, past the messages about recordings and models.
    fn next_job(t: &Rig) -> Job {
        loop {
            match t.queued.try_recv() {
                Ok(WorkerMessage::Job(job)) => return job,
                Ok(_) => {}
                Err(e) => panic!("no job was queued: {e}"),
            }
        }
    }

    /// Everything sent to the worker since the last look.
    fn sent(t: &Rig) -> Vec<WorkerMessage> {
        t.queued.try_iter().collect()
    }

    fn queued_jobs(t: &Rig) -> Vec<Job> {
        sent(t)
            .into_iter()
            .filter_map(|m| match m {
                WorkerMessage::Job(job) => Some(job),
                _ => None,
            })
            .collect()
    }

    fn recording(t: &Rig) -> Option<String> {
        t.daemon.status().recording_profile
    }

    fn report(id: u64, result: Result<Outcome>) -> JobReport {
        JobReport {
            id,
            profile: "alpha".to_string(),
            result,
        }
    }

    #[test]
    fn a_reload_waits_for_the_recording_and_keeps_what_happened() {
        let mut t = rig(CONFIG);
        ask(&mut t.daemon, start("alpha"));
        t.daemon.reload_wanted = true;
        assert!(!t.daemon.take_reload(), "a recording goes on");
        ask(&mut t.daemon, Request::Stop);
        assert!(t.daemon.take_reload());
        assert!(!t.daemon.take_reload(), "once per signal");
        let job = next_job(&t);
        t.daemon.report(report(job.id, delivered_ok()));

        let yaml = CONFIG.replace("  alpha:", "  gamma:\n    custom_words: [diktat]");
        let next = rig(&yaml).resolved;
        let models = resolve_models(&next).unwrap();
        t.daemon.configure(&next, models);
        let status = t.daemon.status();
        assert_eq!(status.completed, 1);
        assert_eq!(status.last_transcript, "kept");
        assert!(!ask(&mut t.daemon, start("alpha")).ok);
        assert!(ask(&mut t.daemon, start("gamma")).ok);
        ask(&mut t.daemon, Request::Stop);
        let after = next_job(&t);
        assert!(after.id > job.id);
        assert_eq!(after.profile.custom_words, ["diktat"]);
    }

    #[test]
    fn start_and_stop_queue_a_job_for_the_named_profile() {
        let mut t = rig(CONFIG);
        let r = ask(&mut t.daemon, start("alpha"));
        assert_eq!(r, Response::ok("recording (alpha)"));
        assert!(t.mic.0.borrow().recording);
        assert_eq!(t.daemon.status().state, "recording");
        assert_eq!(recording(&t).as_deref(), Some("alpha"));
        // A second start changes nothing while a recording runs.
        let r = ask(&mut t.daemon, start("beta"));
        assert_eq!(r, Response::ok("recording (alpha)"));

        let r = ask(&mut t.daemon, Request::Stop);
        assert_eq!(r, Response::ok("transcribing"));
        assert!(!t.mic.0.borrow().recording);
        let job = next_job(&t);
        assert_eq!(job.id, 1);
        assert_eq!(job.profile.name, "alpha");
        assert_eq!(job.model_path, Path::new("/models/alpha.gguf"));
        assert_eq!(job.samples.len(), 1600);
        let status = t.daemon.status();
        assert_eq!(status.state, "transcribing");
        assert_eq!(status.pending_jobs, 1);
        assert_eq!(status.recording_profile, None);
    }

    #[test]
    fn toggle_without_a_name_uses_the_default_profile() {
        let mut t = rig(CONFIG);
        let r = ask(&mut t.daemon, Request::Toggle { profile: None });
        assert_eq!(r, Response::ok("recording (beta)"));
        // The second toggle stops what is recording, whichever profile it names.
        let r = ask(&mut t.daemon, toggle("alpha"));
        assert_eq!(r, Response::ok("transcribing"));
        let job = next_job(&t);
        assert_eq!(job.profile.name, "beta");
        assert_eq!(job.model_path, Path::new("/models/beta.gguf"));
    }

    #[test]
    fn the_first_profile_is_the_default_when_none_is_configured() {
        let mut t = rig(&CONFIG.replace("default_profile: beta\n", ""));
        let r = ask(&mut t.daemon, Request::Toggle { profile: None });
        assert_eq!(r, Response::ok("recording (alpha)"));
    }

    #[test]
    fn unknown_profile_is_refused_and_nothing_is_recorded() {
        let mut t = rig(CONFIG);
        for request in [start("gamma"), toggle("gamma")] {
            let r = ask(&mut t.daemon, request);
            assert!(!r.ok);
            assert!(r.message.contains("unknown profile `gamma`"), "{r:?}");
            assert!(r.message.contains("alpha, beta"), "{r:?}");
        }
        assert!(!t.mic.0.borrow().recording);
        assert_eq!(t.daemon.status().state, "idle");
    }

    #[test]
    fn a_microphone_that_cannot_start_leaves_the_daemon_idle_and_usable() {
        let mut t = rig(CONFIG);
        t.mic.0.borrow_mut().fail_start = true;
        // `diktat start` and `diktat toggle` say why, as an error.
        for request in [start("alpha"), toggle("beta")] {
            let r = ask(&mut t.daemon, request);
            assert!(!r.ok, "{r:?}");
            assert!(r.message.contains("cannot record"), "{r:?}");
            assert!(r.message.contains("no microphone"), "{r:?}");
            assert_eq!(t.daemon.status().state, "idle");
        }
        // And the desktop shows it, once per profile.
        let shown = notices(&t);
        assert_eq!(shown.len(), 2);
        for (notice, profile) in shown.iter().zip(["alpha", "beta"]) {
            assert_eq!(notice.level, notify::Level::Error);
            assert!(notice.summary.contains(profile), "{notice:?}");
            assert!(notice.body.contains("no microphone"), "{notice:?}");
        }
        assert_eq!(ask(&mut t.daemon, Request::Stop), Response::ok("idle"));
        assert!(
            t.queued.try_recv().is_err(),
            "nothing is sent to the worker"
        );

        t.mic.0.borrow_mut().fail_start = false;
        let r = ask(&mut t.daemon, start("alpha"));
        assert_eq!(r, Response::ok("recording (alpha)"));
        assert!(notices(&t).is_empty());
        // A toggle that stops answers as before.
        let r = ask(&mut t.daemon, toggle("alpha"));
        assert!(r.ok, "{r:?}");
    }

    #[test]
    fn a_missing_microphone_is_replaced_by_the_default_and_told_once() {
        let mut t = rig(CONFIG);
        assert_eq!(t.daemon.status().microphone, None, "no recording yet");
        t.mic.0.borrow_mut().fallback_for = Some("usb".into());
        // Recordings by both profiles, through a request and a shortcut.
        let r = ask(&mut t.daemon, start("alpha"));
        assert!(r.ok, "{r:?}");
        assert!(
            r.message
                .starts_with("recording (alpha); no audio input device matches `usb`"),
            "{r:?}"
        );
        assert!(r.message.contains("`Default Audio Device`"), "{r:?}");
        let microphone = t.daemon.status().microphone.expect("a microphone");
        assert_eq!(microphone.name, "Default Audio Device");
        assert_eq!(microphone.fallback_for.as_deref(), Some("usb"));
        ask(&mut t.daemon, Request::Stop);
        assert_eq!(
            next_job(&t).profile.name,
            "alpha",
            "the recording is transcribed"
        );
        t.daemon.input(Input::Toggle { profile: 1 });
        t.daemon.input(Input::Toggle { profile: 1 });
        assert_eq!(next_job(&t).profile.name, "beta");

        // One warning on the desktop for all of them, never an error.
        let shown = notices(&t);
        assert_eq!(shown.len(), 1, "{shown:?}");
        assert_eq!(shown[0].level, notify::Level::Warning);
        assert_eq!(shown[0].summary, "Microphone not found");
        assert!(shown[0].body.contains("`usb`"), "{:?}", shown[0]);
        assert!(
            shown[0].body.contains("`Default Audio Device`"),
            "{:?}",
            shown[0]
        );
        assert_eq!(t.daemon.failed, 0);

        // Plugged back in: the next recording uses it, and says nothing.
        t.mic.0.borrow_mut().fallback_for = None;
        let r = ask(&mut t.daemon, start("alpha"));
        assert_eq!(r, Response::ok("recording (alpha)"));
        let microphone = t.daemon.status().microphone.expect("a microphone");
        assert_eq!(microphone.name, "USB Headset");
        assert_eq!(microphone.fallback_for, None);
        ask(&mut t.daemon, Request::Stop);
        assert!(notices(&t).is_empty());

        // Unplugged again: told again.
        t.mic.0.borrow_mut().fallback_for = Some("usb".into());
        ask(&mut t.daemon, start("alpha"));
        let shown = notices(&t);
        assert_eq!(shown.len(), 1, "{shown:?}");
        assert_eq!(shown[0].summary, "Microphone not found");
    }

    #[test]
    fn a_fallback_told_at_the_daemon_start_is_not_told_again_at_the_first_recording() {
        let mut t = rig(CONFIG);
        let missing = audio::Input {
            name: "Default Audio Device".into(),
            fallback_for: Some("usb".into()),
        };
        t.daemon.note_input(&missing);
        assert_eq!(notices(&t).len(), 1);
        t.mic.0.borrow_mut().fallback_for = Some("usb".into());
        let r = ask(&mut t.daemon, start("beta"));
        assert!(r.message.contains("no audio input device matches"), "{r:?}");
        assert!(notices(&t).is_empty());
    }

    #[test]
    fn a_shortcut_whose_recording_cannot_start_is_notified_not_answered() {
        let mut t = rig(CONFIG);
        t.mic.0.borrow_mut().fail_start = true;
        t.daemon.input(Input::Toggle { profile: 1 });
        let shown = notices(&t);
        assert_eq!(shown.len(), 1);
        assert!(shown[0].body.contains("no microphone"), "{:?}", shown[0]);
        // A later request that starts nothing is not answered with it.
        let r = ask(&mut t.daemon, Request::Stop);
        assert_eq!(r, Response::ok("idle"));
        let r = ask(&mut t.daemon, start("nobody"));
        assert!(r.message.contains("unknown profile"), "{r:?}");
    }

    #[test]
    fn cancel_discards_the_recording_and_invalidates_queued_jobs() {
        let mut t = rig(CONFIG);
        ask(&mut t.daemon, start("alpha"));
        ask(&mut t.daemon, Request::Stop);
        let queued = next_job(&t);
        ask(&mut t.daemon, start("beta"));

        let r = ask(&mut t.daemon, Request::Cancel);
        assert_eq!(r, Response::ok("cancelled"));
        assert_eq!(t.mic.0.borrow().discarded, 1);
        assert!(queued_jobs(&t).is_empty(), "nothing is queued");
        assert_eq!(recording(&t), None);
        // The job that was already queued is stale now; the worker drops it.
        assert!(t.daemon.cancel.is_stale(queued.generation));

        // A recording made after the cancel is processed normally.
        ask(&mut t.daemon, start("alpha"));
        ask(&mut t.daemon, Request::Stop);
        assert!(!t.daemon.cancel.is_stale(next_job(&t).generation));
    }

    #[test]
    fn job_reports_update_the_counters() {
        let mut t = rig(CONFIG);
        for _ in 0..3 {
            ask(&mut t.daemon, start("alpha"));
            ask(&mut t.daemon, Request::Stop);
        }
        assert_eq!(t.daemon.status().pending_jobs, 3);
        // Jobs are numbered and queued in the order they were recorded.
        let ids: Vec<u64> = (0..3).map(|_| next_job(&t).id).collect();
        assert_eq!(ids, [1, 2, 3]);

        let delivered = Outcome::Delivered {
            text: "hi".into(),
            raw: "hi".into(),
            post_processed: false,
        };
        t.daemon.report(report(1, Ok(delivered)));
        t.daemon.report(report(2, Ok(Outcome::NoSpeech)));
        assert_eq!(t.daemon.status().state, "transcribing");
        let failure = Err(anyhow::anyhow!("no such model"));
        t.daemon.report(report(3, failure));
        let status = t.daemon.status();
        assert_eq!(status.state, "idle");
        assert_eq!(status.pending_jobs, 0);
        // Only delivered text counts as completed; silence is neither.
        assert_eq!(status.completed, 1);
        assert_eq!(status.failed, 1);
    }

    #[test]
    fn a_dead_worker_does_not_leave_phantom_jobs() {
        let t = rig(CONFIG);
        let mut daemon = t.daemon;
        drop(t.queued);
        ask(&mut daemon, start("alpha"));
        assert_eq!(ask(&mut daemon, Request::Stop), Response::ok("idle"));
        assert_eq!(daemon.status().pending_jobs, 0);
    }

    #[test]
    fn status_lists_profiles_with_shortcut_and_model() {
        let t = rig(CONFIG);
        let status = t.daemon.status();
        let names: Vec<&str> = status.profiles.iter().map(|p| p.name.as_str()).collect();
        assert_eq!(names, ["alpha", "beta"]);
        assert_eq!(status.profiles[0].shortcut.as_deref(), Some("f8"));
        assert_eq!(status.profiles[1].model, "/models/beta.gguf");
        assert!(!status.profiles[1].model_present);
        assert_eq!(status.shortcuts, "not registered");
    }

    /// Feed key events through the real matcher and bindings, as `run` does.
    fn keys(t: &mut Rig, matcher: &mut Matcher, events: &[(u16, i32)]) {
        let (bindings, _) = shortcut_bindings(&t.resolved);
        for (code, value) in events {
            for event in matcher.on_key(*code, *value) {
                dispatch_hotkey(&mut t.daemon, &bindings, event);
            }
        }
    }

    #[test]
    fn shortcuts_drive_their_own_profile() {
        let mut t = rig(CONFIG);
        let mut matcher = Matcher::new(shortcut_bindings(&t.resolved).1);

        // alpha is push-to-talk: it records while the key is held.
        keys(&mut t, &mut matcher, &[(F8, 1)]);
        assert_eq!(recording(&t).as_deref(), Some("alpha"));
        keys(&mut t, &mut matcher, &[(F8, 0)]);
        assert_eq!(next_job(&t).profile.name, "alpha");

        // beta is a toggle: the release is ignored, the next press stops.
        keys(&mut t, &mut matcher, &[(F9, 1), (F9, 0)]);
        assert_eq!(recording(&t).as_deref(), Some("beta"));
        keys(&mut t, &mut matcher, &[(F9, 1), (F9, 0)]);
        assert_eq!(recording(&t), None);
        assert_eq!(next_job(&t).profile.name, "beta");
    }

    #[test]
    fn cancel_shortcut_discards_the_recording() {
        let mut t = rig(CONFIG);
        let mut matcher = Matcher::new(shortcut_bindings(&t.resolved).1);
        let events = [(F8, 1), (F10, 1), (F10, 0), (F8, 0)];
        keys(&mut t, &mut matcher, &events);
        assert_eq!(recording(&t), None);
        assert_eq!(t.mic.0.borrow().discarded, 1);
        assert!(queued_jobs(&t).is_empty(), "nothing is queued");
    }

    #[test]
    fn a_longer_chord_joining_a_held_shortcut_records_for_its_own_profile() {
        let yaml = r#"
audio:
  extra_recording_ms: 0
  feedback:
    enabled: false
defaults:
  activation: push_to_talk
profiles:
  english: {shortcut: right_ctrl, model: /models/en.gguf}
  german: {shortcut: right_ctrl+right_alt, model: /models/de.gguf}
  spanish: {shortcut: right_alt+m, model: /models/es.gguf}
"#;
        const RIGHT_CTRL: u16 = 97;
        const RIGHT_ALT: u16 = 100;
        const M: u16 = 50;
        let mut t = rig(yaml);
        let mut matcher = Matcher::new(shortcut_bindings(&t.resolved).1);

        keys(&mut t, &mut matcher, &[(RIGHT_CTRL, 1)]);
        assert_eq!(recording(&t).as_deref(), Some("english"));
        keys(&mut t, &mut matcher, &[(RIGHT_ALT, 1)]);
        assert_eq!(recording(&t).as_deref(), Some("german"));
        keys(&mut t, &mut matcher, &[(RIGHT_ALT, 0), (RIGHT_CTRL, 0)]);
        assert_eq!(next_job(&t).profile.name, "german");
        assert!(queued_jobs(&t).is_empty(), "one recording, one job");

        keys(&mut t, &mut matcher, &[(RIGHT_CTRL, 1), (RIGHT_CTRL, 0)]);
        assert_eq!(next_job(&t).profile.name, "english");

        // Right alt alone starts nothing; with m it is Spanish.
        keys(&mut t, &mut matcher, &[(RIGHT_ALT, 1)]);
        assert_eq!(recording(&t), None);
        keys(&mut t, &mut matcher, &[(M, 1)]);
        assert_eq!(recording(&t).as_deref(), Some("spanish"));
        keys(&mut t, &mut matcher, &[(M, 0), (RIGHT_ALT, 0)]);
        assert_eq!(next_job(&t).profile.name, "spanish");
    }

    #[test]
    fn a_profile_without_a_shortcut_has_no_binding() {
        let yaml = CONFIG.replace("    shortcut: f8\n", "");
        let resolved = Config::from_yaml(&yaml)
            .unwrap()
            .resolve_with(&|_| None)
            .unwrap();
        let (bindings, shortcuts) = shortcut_bindings(&resolved);
        assert_eq!(bindings, [Binding::Profile(1), Binding::Cancel]);
        let shown: Vec<String> = shortcuts.iter().map(|s| s.to_string()).collect();
        assert_eq!(shown, ["f9", "f10"]);
    }

    // -- Status bar -----------------------------------------------------------

    /// `CONFIG` with icons of its own for the status bar.
    fn bar_config(extra: &str) -> String {
        format!(
            "{CONFIG}status:\n  icons: {{recording: REC, transcribing: BUSY, \
             error: ERR, idle: IDLE}}\n{extra}"
        )
    }

    fn bar(t: &Rig) -> Option<&str> {
        t.daemon.status_bar.shown()
    }

    fn delivered_ok() -> Result<Outcome> {
        Ok(Outcome::Delivered {
            text: "hi".into(),
            raw: "hi".into(),
            post_processed: false,
        })
    }

    #[test]
    fn the_bar_shows_recording_over_queued_transcriptions() {
        let mut t = rig(&bar_config(""));
        t.daemon.show_status();
        assert_eq!(bar(&t), Some("IDLE"));
        ask(&mut t.daemon, start("alpha"));
        assert_eq!(bar(&t), Some("REC"));
        ask(&mut t.daemon, Request::Stop);
        assert_eq!(bar(&t), Some("BUSY"));
        // The next recording starts while the first is transcribed.
        ask(&mut t.daemon, start("beta"));
        assert_eq!(bar(&t), Some("REC"));
        t.daemon.report(report(1, delivered_ok()));
        assert_eq!(bar(&t), Some("REC"));
        ask(&mut t.daemon, Request::Stop);
        assert_eq!(bar(&t), Some("BUSY"));
        // Two jobs queued: the first done is not the end.
        ask(&mut t.daemon, start("alpha"));
        ask(&mut t.daemon, Request::Stop);
        t.daemon.report(report(2, delivered_ok()));
        assert_eq!(bar(&t), Some("BUSY"));
        t.daemon.report(report(3, Ok(Outcome::NoSpeech)));
        assert_eq!(bar(&t), Some("IDLE"));
    }

    #[test]
    fn the_bar_shows_a_failure_for_a_while() {
        let mut t = rig(&bar_config("  error_secs: 1\n"));
        ask(&mut t.daemon, start("alpha"));
        ask(&mut t.daemon, Request::Stop);
        t.daemon
            .report(report(1, Err(anyhow::anyhow!("no such model"))));
        assert_eq!(bar(&t), Some("ERR"));
        t.daemon.pump();
        assert_eq!(bar(&t), Some("ERR"));
        std::thread::sleep(Duration::from_millis(1100));
        t.daemon.pump();
        assert_eq!(bar(&t), Some("IDLE"));

        // A microphone that cannot start fails the same way.
        t.mic.0.borrow_mut().fail_start = true;
        ask(&mut t.daemon, start("alpha"));
        assert_eq!(bar(&t), Some("ERR"));
    }

    #[test]
    fn a_recording_of_digital_silence_fails_instead_of_being_transcribed() {
        let config = format!(
            "{}models:\n  chunking: {{enabled: true, live: true}}\n",
            bar_config("")
        );
        let mut t = rig(&config);
        t.mic.0.borrow_mut().recorded = Some(vec![0.0; MODEL_RATE as usize * 2]);
        ask(&mut t.daemon, start("alpha"));
        let _ = sent(&t);
        // The stop fails with what to check, like a start that cannot record.
        let r = ask(&mut t.daemon, Request::Stop);
        assert_eq!(
            r,
            Response::error("the fake microphone delivered only digital silence")
        );
        // Nothing to transcribe, and the worker forgets the live recording.
        let messages = sent(&t);
        assert!(
            matches!(&messages[..], [WorkerMessage::Discarded { recording: 1 }]),
            "{} message(s), no job expected",
            messages.len()
        );
        assert_eq!(bar(&t), Some("ERR"));
        assert_eq!(t.daemon.status().pending_jobs, 0);
        // The desktop says what to check.
        let shown = notices(&t);
        assert_eq!(shown.len(), 1);
        assert_eq!(shown[0].level, notify::Level::Error);
        assert!(shown[0].summary.contains("alpha"), "{:?}", shown[0]);
        assert_eq!(
            shown[0].body,
            "the fake microphone delivered only digital silence"
        );

        // A toggle that stops a silent recording fails alike.
        let r = ask(&mut t.daemon, toggle("alpha"));
        assert_eq!(r, Response::ok("recording (alpha)"));
        let r = ask(&mut t.daemon, toggle("alpha"));
        assert!(!r.ok, "{r:?}");
        assert_eq!(
            r.message,
            "the fake microphone delivered only digital silence"
        );
        assert_eq!(notices(&t).len(), 1);

        // A shortcut that stops one shows it on the desktop only: the next
        // request is not answered with it.
        t.daemon.input(Input::Toggle { profile: 0 });
        t.daemon.input(Input::Toggle { profile: 0 });
        assert_eq!(notices(&t).len(), 1);
        assert_eq!(ask(&mut t.daemon, Request::Stop), Response::ok("idle"));

        // The next recording with sound in it is transcribed as usual.
        t.mic.0.borrow_mut().recorded = None;
        let _ = sent(&t);
        ask(&mut t.daemon, start("alpha"));
        let r = ask(&mut t.daemon, Request::Stop);
        assert_eq!(r, Response::ok("transcribing"));
        let jobs = queued_jobs(&t);
        assert_eq!(jobs.len(), 1);
        assert_eq!(jobs[0].id, 4);
    }

    #[test]
    fn a_quiet_recording_is_transcribed_like_any_other() {
        let mut t = rig(&bar_config(""));
        // Microphone noise of a quiet room, far below speech.
        let quiet: Vec<f32> = (0..MODEL_RATE as usize * 2)
            .map(|i| if i % 2 == 0 { 3e-5 } else { -3e-5 })
            .collect();
        t.mic.0.borrow_mut().recorded = Some(quiet);
        ask(&mut t.daemon, start("alpha"));
        let r = ask(&mut t.daemon, Request::Stop);
        assert_eq!(r, Response::ok("transcribing"));
        assert_eq!(queued_jobs(&t).len(), 1);
        assert_eq!(bar(&t), Some("BUSY"));
    }

    #[test]
    fn cancel_clears_the_bar_at_once() {
        let mut t = rig(&bar_config(""));
        ask(&mut t.daemon, start("alpha"));
        ask(&mut t.daemon, Request::Stop);
        ask(&mut t.daemon, start("beta"));
        assert_eq!(bar(&t), Some("REC"));
        ask(&mut t.daemon, Request::Cancel);
        // The worker reports the cancelled job only when it gets to it.
        assert_eq!(t.daemon.status().pending_jobs, 1);
        assert_eq!(bar(&t), Some("IDLE"));
        // A recording after the cancel counts again.
        ask(&mut t.daemon, start("alpha"));
        ask(&mut t.daemon, Request::Stop);
        assert_eq!(bar(&t), Some("BUSY"));
        t.daemon.report(report(1, Ok(Outcome::Cancelled)));
        assert_eq!(bar(&t), Some("BUSY"));
        t.daemon.report(report(3, delivered_ok()));
        assert_eq!(bar(&t), Some("IDLE"));
    }

    #[test]
    fn a_recording_decoded_live_or_handed_over_shows_as_recording() {
        // Handed over to a profile with another model.
        let (t, _) = take_over("model: /models/de.gguf");
        assert_eq!(t.daemon.bar_state(), status::State::Recording);
        // Decoded while it goes on.
        let mut t = rig(&format!(
            "{}models:\n  chunking: {{enabled: true, live: true}}\n",
            bar_config("")
        ));
        ask(&mut t.daemon, start("alpha"));
        feed_due(&mut t);
        t.daemon.pump();
        assert!(t.mic.0.borrow().taken > 0, "audio went to the worker");
        assert_eq!(bar(&t), Some("REC"));
    }

    #[test]
    fn the_daemon_writes_the_bar_file_on_changes_only() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("status");
        let yaml = bar_config("  signal: null\n");
        let mut t = rig(&yaml);
        t.daemon.status_bar = StatusBar::new(&t.resolved.config.status, &file);
        let read = || std::fs::read_to_string(&file).unwrap();
        t.daemon.show_status();
        assert_eq!(read(), "IDLE\n");
        ask(&mut t.daemon, start("alpha"));
        assert_eq!(read(), "REC\n");
        // An unchanged state does not touch the file.
        std::fs::write(&file, "untouched").unwrap();
        t.daemon.pump();
        ask(&mut t.daemon, Request::Status);
        assert_eq!(read(), "untouched");
        ask(&mut t.daemon, Request::Stop);
        assert_eq!(read(), "BUSY\n");
        drop(t);
        assert!(!file.exists(), "the stop removes the file");
    }

    // -- Recordings decoded while they go on --------------------------------

    /// `CONFIG` with live decoding set explicitly.
    fn live_config(chunking: &str, vad: bool) -> String {
        format!("{CONFIG}models:\n  chunking: {chunking}\nvad:\n  enabled: {vad}\n")
    }

    /// Pretend the audio last went to the worker long enough ago.
    fn feed_due(t: &mut Rig) {
        let recording = t.daemon.recording.as_mut().expect("a recording");
        recording.fed = Instant::now()
            .checked_sub(LIVE_FEED_INTERVAL)
            .expect("an instant before now");
    }

    #[test]
    fn a_live_recording_announces_its_model_at_the_start_and_sends_audio_meanwhile() {
        let mut t = rig(&live_config("{enabled: true, live: true}", true));
        ask(&mut t.daemon, start("alpha"));
        let messages = sent(&t);
        let [WorkerMessage::Started {
            recording,
            profile,
            model,
            live,
            generation,
        }] = &messages[..]
        else {
            panic!("the worker learns of the recording at its start");
        };
        assert_eq!(*recording, 1);
        assert_eq!(profile.name, "alpha");
        assert_eq!(model, Path::new("/models/alpha.gguf"));
        assert!(*live);
        assert!(!t.daemon.cancel.is_stale(*generation));

        feed_due(&mut t);
        t.daemon.pump();
        let messages = sent(&t);
        let [WorkerMessage::Audio { recording, samples }] = &messages[..] else {
            panic!("new audio goes to the worker");
        };
        assert_eq!((*recording, samples.len()), (1, 160));

        ask(&mut t.daemon, Request::Stop);
        let jobs = queued_jobs(&t);
        assert_eq!(jobs.len(), 1);
        // The job carries the id of its recording and the whole recording.
        assert_eq!(jobs[0].id, 1);
        assert_eq!(jobs[0].samples.len(), 1600);
    }

    #[test]
    fn recordings_are_not_decoded_live_when_switched_off() {
        for (chunking, vad) in [
            ("{enabled: true, live: false}", true),
            ("{enabled: false, live: true}", true),
            ("{enabled: true, live: true}", false),
        ] {
            let mut t = rig(&live_config(chunking, vad));
            ask(&mut t.daemon, start("alpha"));
            let messages = sent(&t);
            // The model is still loaded at the start.
            let [WorkerMessage::Started { live: false, .. }] = &messages[..] else {
                panic!("{chunking}, vad {vad}: not live");
            };
            feed_due(&mut t);
            t.daemon.pump();
            assert!(sent(&t).is_empty());
            assert_eq!(t.mic.0.borrow().taken, 0);
            ask(&mut t.daemon, Request::Stop);
            assert_eq!(queued_jobs(&t).len(), 1);
        }
    }

    /// Record with `english` and take the recording over with a profile
    /// configured as `other`; what the worker is sent at the take-over.
    fn take_over(other: &str) -> (Rig, Vec<WorkerMessage>) {
        let yaml = format!(
            r#"
audio:
  extra_recording_ms: 0
  feedback:
    enabled: false
defaults:
  activation: push_to_talk
  language: en
models:
  chunking: {{enabled: true, live: true}}
profiles:
  english: {{shortcut: right_ctrl, model: /models/en.gguf}}
  other: {{shortcut: right_ctrl+right_alt, {other}}}
"#
        );
        const RIGHT_CTRL: u16 = 97;
        const RIGHT_ALT: u16 = 100;
        let mut t = rig(&yaml);
        let mut matcher = Matcher::new(shortcut_bindings(&t.resolved).1);
        keys(&mut t, &mut matcher, &[(RIGHT_CTRL, 1)]);
        assert!(matches!(
            &sent(&t)[..],
            [WorkerMessage::Started { live: true, .. }]
        ));
        keys(&mut t, &mut matcher, &[(RIGHT_ALT, 1)]);
        assert_eq!(recording(&t).as_deref(), Some("other"));
        let messages = sent(&t);
        (t, messages)
    }

    #[test]
    fn a_take_over_by_another_model_drops_live_decoding_and_loads_that_model() {
        let (mut t, messages) = take_over("model: /models/de.gguf");
        let [WorkerMessage::Whole { recording: 1 }, WorkerMessage::Preload(model)] = &messages[..]
        else {
            panic!("the recording is transcribed whole");
        };
        assert_eq!(model, Path::new("/models/de.gguf"));
        // No more audio goes to the worker.
        feed_due(&mut t);
        t.daemon.pump();
        assert!(sent(&t).is_empty());
    }

    #[test]
    fn a_take_over_by_another_transcript_drops_live_decoding() {
        for other in [
            "model: /models/en.gguf, language: de",
            "model: /models/en.gguf, translate: true",
            "model: /models/en.gguf, custom_words: [diktat]",
        ] {
            let (_, messages) = take_over(other);
            assert!(
                matches!(&messages[..], [WorkerMessage::Whole { recording: 1 }]),
                "{other}"
            );
        }
    }

    #[test]
    fn a_take_over_that_transcribes_alike_keeps_live_decoding() {
        let (mut t, messages) = take_over("model: /models/en.gguf, hold_threshold_ms: 900");
        assert!(messages.is_empty());
        feed_due(&mut t);
        t.daemon.pump();
        assert!(matches!(
            &sent(&t)[..],
            [WorkerMessage::Audio { recording: 1, .. }]
        ));
    }

    #[test]
    fn a_discarded_live_recording_stops_its_decoding_at_once() {
        let mut t = rig(&live_config("{enabled: true, live: true}", true));
        ask(&mut t.daemon, start("alpha"));
        let Some(WorkerMessage::Started { generation, .. }) = sent(&t).into_iter().next() else {
            panic!("a start");
        };
        ask(&mut t.daemon, Request::Cancel);
        assert!(matches!(
            &sent(&t)[..],
            [WorkerMessage::Discarded { recording: 1 }]
        ));
        // Even with no job pending, a chunk being decoded is aborted.
        assert!(t.daemon.cancel.is_stale(generation));
        assert!(t.daemon.engine_cancel.is_cancelled());
        assert!(t.daemon.recording.is_none());
    }

    // -- The worker ---------------------------------------------------------

    use crate::config::{OutputConfig, PostProcessSpec, TextConfig};
    use crate::live::testing::{self as fake, FakeEngine};

    impl Models for FakeEngine {
        fn preload(&mut self, path: &Path) -> Result<()> {
            self.loaded.push(path.to_path_buf());
            Ok(())
        }

        fn unload_idle(&mut self, _ttl: Duration) {
            self.unloads += 1;
        }

        /// Noted among the loads, to see when it happened.
        fn reconfigure(&mut self, options: EngineOptions, _models: &[PathBuf]) {
            self.loaded.push(options.vad_model);
        }
    }

    #[test]
    fn a_reload_reaches_the_worker_after_what_was_asked_before_it() {
        let mut t = worker(FakeEngine::default());
        let path = t.model.path().to_path_buf();
        let resolved = rig(CONFIG).resolved;
        let settings = WorkerSettings {
            engine: EngineOptions {
                backend: resolved.config.models.backend,
                threads: 0,
                max_loaded: 1,
                vad_model: "reloaded".into(),
                vad: resolved.config.vad.clone(),
                chunking: resolved.config.models.chunking.clone(),
            },
            pipeline: PipelineSettings {
                vad_enabled: false,
                text: TextConfig::default(),
                save_audio: None,
            },
            models: Vec::new(),
            downloads: HashMap::new(),
            auto_download: false,
            unload_after: Duration::ZERO,
        };
        t.worker.receive(WorkerMessage::Preload(path.clone()));
        t.worker
            .receive(WorkerMessage::Reconfigure(Box::new(settings)));
        assert!(t.worker.pipeline.settings.vad_enabled);
        while !matches!(t.worker.work(), Work::Idle) {}
        assert_eq!(t.worker.pipeline.engine.loaded, [path, "reloaded".into()]);
        assert!(!t.worker.pipeline.settings.vad_enabled);
        assert_eq!(t.worker.unload_after, Duration::ZERO);
    }

    struct NoLlm;

    impl PostProcessor for NoLlm {
        fn post_process(&self, _spec: &PostProcessSpec, _transcript: &str) -> Result<String> {
            bail!("no profile here is post-processed")
        }
    }

    #[derive(Default)]
    struct Typed(Vec<String>);

    impl TextSink for Typed {
        fn emit(&mut self, text: &str, _output: &OutputConfig, _profile: &str) -> Result<()> {
            self.0.push(text.to_string());
            Ok(())
        }
    }

    struct WorkerRig {
        worker: Worker<FakeEngine, NoLlm, Typed>,
        model: tempfile::NamedTempFile,
        profile: Arc<Profile>,
    }

    fn worker(engine: FakeEngine) -> WorkerRig {
        let pipeline = Pipeline {
            engine,
            post: NoLlm,
            sink: Typed::default(),
            settings: PipelineSettings {
                vad_enabled: true,
                text: TextConfig::default(),
                save_audio: None,
            },
            cancel: CancelFlag::default(),
            notifier: Notifier::default(),
        };
        WorkerRig {
            worker: Worker::new(pipeline, HashMap::new(), false, Duration::from_secs(60)),
            model: tempfile::NamedTempFile::new().unwrap(),
            profile: Arc::new(fake::profile()),
        }
    }

    fn live_engine() -> FakeEngine {
        FakeEngine {
            plan: Some(fake::plan()),
            ..FakeEngine::default()
        }
    }

    /// About a minute of speech in sentences of 18 s.
    fn dictation() -> Vec<f32> {
        fake::recording(&[
            (true, 18.0),
            (false, 1.0),
            (true, 18.0),
            (false, 1.0),
            (true, 18.0),
            (false, 1.0),
            (true, 5.0),
        ])
    }

    impl WorkerRig {
        fn started(&mut self, recording: u64, live: bool) {
            let generation = self.worker.pipeline.cancel.current();
            self.worker.receive(WorkerMessage::Started {
                recording,
                profile: self.profile.clone(),
                model: self.model.path().to_path_buf(),
                live,
                generation,
            });
        }

        /// Audio as the daemon sends it, in pieces of 200 ms.
        fn audio(&mut self, recording: u64, samples: &[f32]) {
            for piece in samples.chunks(3200) {
                self.worker.receive(WorkerMessage::Audio {
                    recording,
                    samples: piece.to_vec(),
                });
            }
        }

        fn job(&self, id: u64, samples: Vec<f32>) -> WorkerMessage {
            WorkerMessage::Job(Job {
                id,
                profile: self.profile.clone(),
                model_path: self.model.path().to_path_buf(),
                samples,
                generation: self.worker.pipeline.cancel.current(),
            })
        }

        /// Work until nothing is left to do; the reports of the jobs done.
        fn work(&mut self) -> Vec<JobReport> {
            let mut reports = Vec::new();
            loop {
                match self.worker.work() {
                    Work::Report(report) => reports.push(report),
                    Work::Done => {}
                    Work::Idle => return reports,
                }
            }
        }

        /// How many chunks were decoded on their own.
        fn parts(&self) -> usize {
            self.worker.pipeline.engine.parts.len()
        }
    }

    /// The transcript a job delivered, before text processing.
    fn delivered(report: &JobReport) -> &str {
        match &report.result {
            Ok(Outcome::Delivered { raw, .. }) => raw,
            other => panic!("job {}: {other:?}", report.id),
        }
    }

    #[test]
    fn a_recording_is_decoded_while_it_goes_on_and_finished_at_the_stop() {
        let mut r = worker(live_engine());
        let samples = dictation();
        r.started(1, true);
        assert!(r.work().is_empty());
        // The model is loaded at the start, before any audio.
        assert_eq!(r.worker.pipeline.engine.loaded, [r.model.path()]);

        r.audio(1, &samples);
        assert!(r.work().is_empty());
        let while_recording = r.parts();
        assert!(while_recording >= 2, "{while_recording} chunk(s)");

        r.worker.receive(r.job(1, samples.clone()));
        let reports = r.work();
        assert_eq!(reports.len(), 1);
        let text = delivered(&reports[0]);
        assert!(text.starts_with("[1-"), "{text}");
        assert!(text.ends_with(&format!("-{}]", samples.len())), "{text}");
        // Only the last chunk was left for the stop.
        assert_eq!(r.parts(), while_recording + 1);
        assert!(r.worker.recordings.is_empty());
    }

    #[test]
    fn a_stopped_recording_is_transcribed_before_a_live_one_is_decoded() {
        let mut r = worker(live_engine());
        r.started(2, true);
        r.audio(2, &dictation());
        r.worker.receive(r.job(1, fake::recording(&[(true, 3.0)])));
        match r.worker.work() {
            Work::Done => {} // the model of recording 2 is loaded
            _ => panic!("the start of recording 2 came first"),
        }
        let Work::Report(report) = r.worker.work() else {
            panic!("the stopped recording comes next");
        };
        assert_eq!(report.id, 1);
        assert_eq!(r.parts(), 0, "nothing of recording 2 was decoded yet");
        assert!(r.work().is_empty());
        assert!(r.parts() >= 2);
    }

    #[test]
    fn a_failed_live_decoding_falls_back_to_the_whole_recording() {
        for engine in [
            FakeEngine {
                fail_part: true,
                ..live_engine()
            },
            FakeEngine {
                fail_feed: true,
                ..live_engine()
            },
        ] {
            let mut r = worker(engine);
            let samples = dictation();
            r.started(1, true);
            r.work();
            r.audio(1, &samples);
            r.work();
            r.worker.pipeline.engine.fail_part = false;
            r.worker.receive(r.job(1, samples));
            let reports = r.work();
            let text = delivered(&reports[0]);
            assert!(text.starts_with("whole of"), "{text}");
        }
    }

    #[test]
    fn a_recording_handed_to_another_transcript_is_transcribed_whole() {
        let mut r = worker(live_engine());
        let samples = dictation();
        r.started(1, true);
        r.audio(1, &samples);
        r.work();
        r.worker.receive(WorkerMessage::Whole { recording: 1 });
        r.worker.receive(r.job(1, samples));
        let reports = r.work();
        assert!(delivered(&reports[0]).starts_with("whole of"));
    }

    #[test]
    fn a_take_over_before_the_start_keeps_the_recording_tracked() {
        let mut r = worker(live_engine());
        r.worker.receive(r.job(1, fake::recording(&[(true, 3.0)])));
        r.started(2, true);
        r.worker.receive(WorkerMessage::Whole { recording: 2 });
        let reports = r.work();
        assert_eq!(reports.len(), 1);
        assert!(r.worker.recordings.contains_key(&2));
        assert_eq!(r.worker.pipeline.engine.loaded, [r.model.path()]);
        r.worker.idle();
        assert_eq!(r.worker.pipeline.engine.unloads, 0);

        let samples = dictation();
        r.audio(2, &samples);
        r.worker.receive(r.job(2, samples));
        let reports = r.work();
        assert!(delivered(&reports[0]).starts_with("whole of"));
        assert_eq!(r.parts(), 0);
        assert!(r.worker.recordings.is_empty());
    }

    #[test]
    fn a_cancelled_recording_is_not_decoded_further() {
        let mut r = worker(live_engine());
        r.started(1, true);
        r.work();
        r.worker.pipeline.cancel.cancel_all();
        r.audio(1, &dictation());
        assert!(r.work().is_empty());
        assert_eq!(r.parts(), 0);
        r.worker.receive(WorkerMessage::Discarded { recording: 1 });
        assert!(r.worker.recordings.is_empty());
    }

    #[test]
    fn models_stay_loaded_while_a_recording_goes_on() {
        let mut r = worker(FakeEngine::default());
        r.started(1, false);
        r.work();
        assert_eq!(r.worker.pipeline.engine.loaded, [r.model.path()]);
        r.worker.idle();
        assert_eq!(r.worker.pipeline.engine.unloads, 0);
        r.worker.receive(WorkerMessage::Discarded { recording: 1 });
        r.worker.idle();
        assert_eq!(r.worker.pipeline.engine.unloads, 1);
    }

    #[test]
    fn the_worker_finishes_its_jobs_before_it_ends() {
        let r = worker(live_engine());
        let samples = dictation();
        let (tx, rx) = mpsc::channel();
        let generation = r.worker.pipeline.cancel.current();
        tx.send(WorkerMessage::Started {
            recording: 1,
            profile: r.profile.clone(),
            model: r.model.path().to_path_buf(),
            live: true,
            generation,
        })
        .unwrap();
        for piece in samples.chunks(3200) {
            let audio = WorkerMessage::Audio {
                recording: 1,
                samples: piece.to_vec(),
            };
            tx.send(audio).unwrap();
        }
        tx.send(r.job(1, samples)).unwrap();
        drop(tx);
        let (report_tx, reports) = mpsc::channel();
        r.worker.run(rx, report_tx);
        let reports: Vec<JobReport> = reports.try_iter().collect();
        assert_eq!(reports.len(), 1);
        assert!(delivered(&reports[0]).starts_with("[1-"));
    }

    // -- The last transcript again ------------------------------------------

    /// Global output and a profile `alpha` with its own; `beta` has none.
    const LAST_CONFIG: &str = r#"
default_profile: beta
audio:
  extra_recording_ms: 0
  feedback:
    enabled: false
output:
  method: ctrl_shift_v
  auto_submit: enter
  append_trailing_space: true
profiles:
  alpha:
    model: /models/alpha.gguf
    output: {method: direct}
  beta:
    model: /models/beta.gguf
"#;

    fn delivered_from(id: u64, profile: &str, result: Result<Outcome>) -> JobReport {
        JobReport {
            id,
            profile: profile.to_string(),
            result,
        }
    }

    fn text(text: &str) -> Result<Outcome> {
        Ok(Outcome::Delivered {
            text: text.into(),
            raw: text.into(),
            post_processed: false,
        })
    }

    fn last(how: LastDelivery) -> Request {
        Request::Last { how, number: None }
    }

    fn earlier(number: u32, how: LastDelivery) -> Request {
        Request::Last {
            how,
            number: Some(number),
        }
    }

    /// Ask for the last transcript with a desktop to deliver to: what the
    /// output thread is asked to deliver.
    fn last_delivery(t: &mut Rig, how: LastDelivery) -> Delivery {
        delivery_of(t, last(how))
    }

    /// What the output thread is asked to deliver for `request`.
    fn delivery_of(t: &mut Rig, request: Request) -> Delivery {
        let (desktop, deliveries) = mpsc::channel();
        t.daemon.desktop = Some(desktop);
        let (reply, answer) = mpsc::channel();
        t.daemon.control(request, reply);
        let delivery = deliveries.try_recv().expect("a delivery");
        assert!(answer.try_recv().is_err(), "the output thread answers");
        delivery
    }

    /// The texts `diktat history` lists, newest first.
    fn listed(t: &mut Rig) -> Vec<String> {
        let r = ask(&mut t.daemon, Request::History);
        assert!(r.ok, "{r:?}");
        r.history
            .expect("a history")
            .into_iter()
            .map(|t| t.text)
            .collect()
    }

    #[test]
    fn only_delivered_text_becomes_the_last_transcript() {
        let mut t = rig(LAST_CONFIG);
        let r = ask(&mut t.daemon, last(LastDelivery::Print));
        assert!(!r.ok && r.message.contains("no transcript"), "{r:?}");
        assert_eq!(t.daemon.status().last_transcript, "none");

        t.daemon
            .report(delivered_from(1, "alpha", text("first words")));
        t.daemon
            .report(delivered_from(2, "beta", text("second words")));
        for outcome in [
            Ok(Outcome::NoSpeech),
            Ok(Outcome::EmptyTranscript),
            Ok(Outcome::Cancelled),
            Err(anyhow::anyhow!("cannot transcribe")),
            text(""),
        ] {
            t.daemon.report(delivered_from(3, "alpha", outcome));
        }
        let r = ask(&mut t.daemon, last(LastDelivery::Print));
        assert_eq!(r, Response::print("second words"));
        assert_eq!(t.daemon.status().last_transcript, "kept");
        // The status never shows the text.
        let status = serde_json::to_string(&t.daemon.status()).unwrap();
        assert!(!status.contains("second words"), "{status}");
    }

    #[test]
    fn a_failed_delivery_still_becomes_the_last_transcript() {
        let mut t = rig(LAST_CONFIG);
        t.daemon
            .report(delivered_from(1, "alpha", text("pasted words")));
        t.daemon.report(delivered_from(
            2,
            "alpha",
            Ok(Outcome::DeliveryFailed {
                text: "lost words".into(),
                error: "cannot paste".into(),
            }),
        ));
        assert_eq!(t.daemon.failed, 1);
        let r = ask(&mut t.daemon, last(LastDelivery::Print));
        assert_eq!(r, Response::print("lost words"));

        t.daemon.report(delivered_from(
            3,
            "alpha",
            Err(anyhow::anyhow!("cannot transcribe")),
        ));
        assert_eq!(t.daemon.failed, 2);
        let r = ask(&mut t.daemon, last(LastDelivery::Print));
        assert_eq!(r, Response::print("lost words"));

        // One notification per failure, naming the cause; the delivery one
        // points at `diktat last`.
        let shown = notices(&t);
        assert_eq!(shown.len(), 2, "{shown:?}");
        assert!(shown.iter().all(|n| n.level == notify::Level::Error));
        assert!(!shown[0].body.contains("cannot paste"), "{:?}", shown[0]);
        assert!(shown[0].body.contains("log"), "{:?}", shown[0]);
        assert!(shown[0].body.contains("diktat last"), "{:?}", shown[0]);
        assert!(
            shown[1].body.contains("cannot transcribe"),
            "{:?}",
            shown[1]
        );
        assert_ne!(shown[0].summary, shown[1].summary);
    }

    #[test]
    fn notifications_never_carry_the_dictated_text() {
        for keep_last in [true, false] {
            let config = format!("{LAST_CONFIG}\n").replace(
                "  append_trailing_space: true\n",
                &format!("  append_trailing_space: true\n  keep_last: {keep_last}\n"),
            );
            let mut t = rig(&config);
            t.daemon
                .report(delivered_from(1, "alpha", text("pasted words")));
            assert!(notices(&t).is_empty(), "a delivery shows nothing");
            t.daemon.report(delivered_from(
                2,
                "alpha",
                Ok(Outcome::DeliveryFailed {
                    text: "the secret plan".into(),
                    error: "output.script failed: cannot handle 'the secret plan'".into(),
                }),
            ));
            let shown = notices(&t);
            assert_eq!(shown.len(), 1);
            assert!(!shown[0].body.contains("secret"), "{:?}", shown[0]);
            assert!(!shown[0].summary.contains("secret"), "{:?}", shown[0]);
            assert!(shown[0].body.contains("log"), "{:?}", shown[0]);
            // `diktat last` is pointed at only when it has the text.
            assert_eq!(
                shown[0].body.contains("diktat last"),
                keep_last,
                "{:?}",
                shown[0]
            );
        }
    }

    #[test]
    fn the_same_failure_twice_is_notified_alike_so_it_replaces_the_first() {
        let mut t = rig(CONFIG);
        for id in 1..=2 {
            t.daemon
                .report(report(id, Err(anyhow::anyhow!("no such model"))));
        }
        let shown = notices(&t);
        assert_eq!(shown.len(), 2);
        assert_eq!(shown[0], shown[1]);
    }

    #[test]
    fn the_last_transcript_goes_out_with_its_profiles_own_output_or_the_global_one() {
        let mut t = rig(LAST_CONFIG);
        let global = t.resolved.output.clone();

        // alpha has an output of its own: that one, with the rest global.
        t.daemon
            .report(delivered_from(1, "alpha", text("own words")));
        let d = last_delivery(&mut t, LastDelivery::Output);
        assert_eq!(d.transcript.text, "own words");
        assert_eq!(d.transcript.profile, "alpha");
        assert_eq!(d.output.method, OutputMethod::Direct);
        assert_eq!(d.output.auto_submit, global.auto_submit);

        // beta has none, and a profile that is gone from the configuration
        // has none either: the global output.
        for profile in ["beta", "removed"] {
            t.daemon
                .report(delivered_from(2, profile, text("plain words")));
            let d = last_delivery(&mut t, LastDelivery::Output);
            assert_eq!(d.transcript.profile, profile);
            assert_eq!(d.output, global, "{profile}");
        }
    }

    #[test]
    fn print_and_copy_replace_the_output_method() {
        let mut t = rig(LAST_CONFIG);
        t.daemon
            .report(delivered_from(1, "alpha", text("some words")));
        let d = last_delivery(&mut t, LastDelivery::Copy);
        assert_eq!(d.output.method, OutputMethod::Clipboard);
        assert!(!d.output.append_trailing_space, "exactly the text");
        let r = ask(&mut t.daemon, last(LastDelivery::Print));
        assert_eq!(r, Response::print("some words"));

        // A dry run prints whatever was asked.
        t.daemon.desktop = None;
        for how in [LastDelivery::Output, LastDelivery::Copy] {
            let r = ask(&mut t.daemon, last(how));
            assert_eq!(r, Response::print("some words"), "{how:?}");
        }
    }

    #[test]
    fn stdout_prints_for_the_client_and_none_delivers_nothing() {
        enum Expect {
            Printed,
            Nothing,
            HandedToTheScript,
        }
        for (method, expect) in [
            ("stdout", Expect::Printed),
            ("none", Expect::Nothing),
            (
                "external_script, script: /bin/true",
                Expect::HandedToTheScript,
            ),
        ] {
            let yaml = LAST_CONFIG.replace("{method: direct}", &format!("{{method: {method}}}"));
            let mut t = rig(&yaml);
            t.daemon
                .report(delivered_from(1, "alpha", text("some words")));
            let (desktop, deliveries) = mpsc::channel();
            t.daemon.desktop = Some(desktop);
            let (reply, answer) = mpsc::channel();
            t.daemon.control(last(LastDelivery::Output), reply);
            match expect {
                Expect::Printed => {
                    assert_eq!(answer.try_recv().unwrap(), Response::print("some words"));
                    assert!(deliveries.try_recv().is_err());
                }
                Expect::Nothing => {
                    let r = answer.try_recv().unwrap();
                    assert!(r.ok && r.text.is_none(), "{r:?}");
                    assert!(r.message.contains("none"), "{r:?}");
                    assert!(deliveries.try_recv().is_err());
                }
                Expect::HandedToTheScript => {
                    let d = deliveries.try_recv().expect("the script runs");
                    assert_eq!(d.output.method, OutputMethod::ExternalScript);
                    assert!(answer.try_recv().is_err(), "the output thread answers");
                }
            }
        }
    }

    #[test]
    fn switched_off_nothing_is_kept() {
        let yaml = LAST_CONFIG.replace("  method: ctrl_shift_v\n", "  keep_last: false\n");
        let mut t = rig(&yaml);
        t.daemon
            .report(delivered_from(1, "beta", text("some words")));
        let r = ask(&mut t.daemon, last(LastDelivery::Print));
        assert!(!r.ok && r.message.contains("keep_last"), "{r:?}");
        let r = ask(&mut t.daemon, earlier(2, LastDelivery::Print));
        assert!(!r.ok && r.message.contains("keep_last"), "{r:?}");
        assert_eq!(t.daemon.status().last_transcript, "off");
        let r = ask(&mut t.daemon, Request::History);
        assert!(!r.ok && r.message.contains("keep_last"), "{r:?}");
        assert_eq!(r.history, None);
        let r = ask(&mut t.daemon, Request::ClearHistory);
        assert!(r.ok && r.message.contains("keep_last"), "{r:?}");
    }

    /// The history of `t`, kept in `file`, as the daemon opens it.
    fn keep_in(t: &mut Rig, file: &Path) {
        let output = &t.resolved.config.output;
        t.daemon.history =
            History::open(output.keep_last, output.history, Some(file), history::now());
    }

    #[test]
    fn the_history_survives_a_restart_of_the_daemon() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("diktat/history");
        let mut t = rig(LAST_CONFIG);
        keep_in(&mut t, &file);
        t.daemon
            .report(delivered_from(1, "alpha", text("own words")));
        t.daemon
            .report(delivered_from(2, "beta", text("before the crash")));
        drop(t);

        let mut t = rig(LAST_CONFIG);
        keep_in(&mut t, &file);
        assert_eq!(listed(&mut t), ["before the crash", "own words"]);
        let d = last_delivery(&mut t, LastDelivery::Output);
        assert_eq!(d.transcript.text, "before the crash");
        let d = delivery_of(&mut t, earlier(2, LastDelivery::Output));
        assert_eq!(d.transcript.text, "own words");
        assert_eq!(d.output.method, OutputMethod::Direct, "still alpha's own");
    }

    #[test]
    fn the_history_lists_what_became_the_last_transcript_newest_first() {
        let mut t = rig(LAST_CONFIG);
        assert_eq!(listed(&mut t), Vec::<String>::new());
        t.daemon
            .report(delivered_from(1, "alpha", text("first words")));
        t.daemon.report(delivered_from(
            2,
            "beta",
            Ok(Outcome::DeliveryFailed {
                text: "lost words".into(),
                error: "cannot paste".into(),
            }),
        ));
        for outcome in [
            Ok(Outcome::NoSpeech),
            Ok(Outcome::EmptyTranscript),
            Ok(Outcome::Cancelled),
            Err(anyhow::anyhow!("cannot transcribe")),
            text(""),
        ] {
            t.daemon.report(delivered_from(3, "alpha", outcome));
        }
        t.daemon
            .report(delivered_from(4, "alpha", text("third words")));

        let r = ask(&mut t.daemon, Request::History);
        let entries = r.history.unwrap();
        let profiles: Vec<_> = entries.iter().map(|t| t.profile.as_str()).collect();
        assert_eq!(profiles, ["alpha", "beta", "alpha"]);
        assert_eq!(listed(&mut t), ["third words", "lost words", "first words"]);
        assert!(entries.windows(2).all(|w| w[0].time >= w[1].time));
        // The newest is the last transcript.
        let r = ask(&mut t.daemon, last(LastDelivery::Print));
        assert_eq!(r, Response::print(entries[0].text.clone()));
        // The status never shows the texts.
        let status = serde_json::to_string(&t.daemon.status()).unwrap();
        assert!(!status.contains("words"), "{status}");
    }

    #[test]
    fn an_earlier_transcript_goes_out_like_the_last_one() {
        let mut t = rig(LAST_CONFIG);
        let global = t.resolved.output.clone();
        t.daemon
            .report(delivered_from(1, "alpha", text("own words")));
        t.daemon
            .report(delivered_from(2, "beta", text("plain words")));
        t.daemon
            .report(delivered_from(3, "removed", text("gone words")));

        // Each with the output of its profile: alpha's own, else the global one.
        let d = delivery_of(&mut t, earlier(3, LastDelivery::Output));
        assert_eq!(d.transcript.text, "own words");
        assert_eq!(d.number, 3);
        assert_eq!(d.output.method, OutputMethod::Direct);
        assert_eq!(d.output.auto_submit, global.auto_submit);
        let d = delivery_of(&mut t, earlier(2, LastDelivery::Output));
        assert_eq!(d.transcript.text, "plain words");
        assert_eq!(d.output, global);
        let d = delivery_of(&mut t, earlier(1, LastDelivery::Output));
        assert_eq!(d.transcript.text, "gone words");
        assert_eq!(d.output, global);

        // --copy copies exactly the text, --print prints it.
        let d = delivery_of(&mut t, earlier(3, LastDelivery::Copy));
        assert_eq!(d.output.method, OutputMethod::Clipboard);
        assert!(!d.output.append_trailing_space);
        let r = ask(&mut t.daemon, earlier(2, LastDelivery::Print));
        assert_eq!(r, Response::print("plain words"));
        // Delivering one again does not make it the last transcript.
        assert_eq!(listed(&mut t), ["gone words", "plain words", "own words"]);

        // One that is not there.
        let r = ask(&mut t.daemon, earlier(4, LastDelivery::Print));
        assert!(!r.ok, "{r:?}");
        assert!(
            r.message.contains("no transcript 4") && r.message.contains("3 are kept"),
            "{r:?}"
        );
        // A dry run prints it.
        t.daemon.desktop = None;
        let r = ask(&mut t.daemon, earlier(2, LastDelivery::Output));
        assert_eq!(r, Response::print("plain words"));
    }

    #[test]
    fn the_output_thread_names_the_transcript_it_delivered() {
        let transcript = Transcript {
            time: 0,
            profile: "beta".into(),
            text: "some words".into(),
        };
        let output = OutputConfig::default();
        let notifier = Notifier::default();
        let mut typed = Typed::default();
        let r = deliver(&mut typed, &transcript, 1, &output, &notifier);
        assert!(r.ok && r.message.contains("the last transcript"), "{r:?}");
        let r = deliver(&mut typed, &transcript, 3, &output, &notifier);
        assert!(r.ok && r.message.contains("transcript 3"), "{r:?}");
        let r = deliver(&mut FailingSink, &transcript, 3, &output, &notifier);
        assert!(!r.ok && r.message.contains("transcript 3"), "{r:?}");
    }

    #[test]
    fn without_earlier_transcripts_last_n_says_why() {
        let mut t = rig(LAST_CONFIG);
        let r = ask(&mut t.daemon, earlier(2, LastDelivery::Print));
        assert!(!r.ok && r.message.contains("no transcript"), "{r:?}");

        let yaml = LAST_CONFIG.replace(
            "  method: ctrl_shift_v\n",
            "  method: ctrl_shift_v\n  history: {keep: 0}\n",
        );
        let mut t = rig(&yaml);
        t.daemon.report(delivered_from(1, "beta", text("one")));
        t.daemon.report(delivered_from(2, "beta", text("two")));
        assert_eq!(listed(&mut t), ["two"]);
        let r = ask(&mut t.daemon, earlier(2, LastDelivery::Print));
        assert!(!r.ok && r.message.contains("history.keep is 0"), "{r:?}");
        let r = ask(&mut t.daemon, earlier(1, LastDelivery::Print));
        assert_eq!(r, Response::print("two"));
    }

    #[test]
    fn clearing_the_history_forgets_the_last_transcript_too() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("diktat/history");
        let mut t = rig(LAST_CONFIG);
        keep_in(&mut t, &file);
        t.daemon.report(delivered_from(1, "beta", text("one")));
        t.daemon.report(delivered_from(2, "beta", text("two")));
        assert!(file.exists());
        let r = ask(&mut t.daemon, Request::ClearHistory);
        assert_eq!(r, Response::ok("forgot 2 transcripts"));
        assert!(!file.exists());
        assert_eq!(listed(&mut t), Vec::<String>::new());
        let r = ask(&mut t.daemon, last(LastDelivery::Print));
        assert!(!r.ok && r.message.contains("no transcript"), "{r:?}");
        assert_eq!(t.daemon.status().last_transcript, "none");
        let r = ask(&mut t.daemon, Request::ClearHistory);
        assert!(r.ok, "{r:?}");
    }

    #[test]
    fn old_transcripts_are_forgotten_while_the_daemon_runs() {
        let yaml = LAST_CONFIG.replace(
            "  method: ctrl_shift_v\n",
            "  method: ctrl_shift_v\n  history: {max_age_hours: 1}\n",
        );
        let mut t = rig(&yaml);
        let now = history::now();
        // Dictated more than an hour ago, as a fake clock has it: within an
        // hour of each other, so each one added keeps the ones before.
        t.daemon.history.add("beta", "two hours ago", now - 7200);
        t.daemon.history.add("beta", "90 minutes ago", now - 5400);
        t.daemon.history.add("beta", "75 minutes ago", now - 4500);
        assert_eq!(t.daemon.history.entries().len(), 3);
        // Reading prunes: what is past its age is not listed nor delivered.
        // The last transcript stays, as `diktat last` keeps it.
        assert_eq!(listed(&mut t), ["75 minutes ago"]);
        let r = ask(&mut t.daemon, earlier(2, LastDelivery::Print));
        assert!(!r.ok && r.message.contains("1 is kept"), "{r:?}");

        // So does the wait between events, with nothing read.
        t.daemon.history.add("beta", "30 minutes ago", now - 1800);
        t.daemon.history.add("beta", "20 minutes ago", now - 1200);
        assert_eq!(t.daemon.history.entries().len(), 3);
        t.daemon.prune_history();
        assert_eq!(t.daemon.history.entries().len(), 2);
        let r = ask(&mut t.daemon, earlier(2, LastDelivery::Print));
        assert_eq!(r, Response::print("30 minutes ago"));
    }

    struct FailingSink;

    impl TextSink for FailingSink {
        fn emit(&mut self, _text: &str, _output: &OutputConfig, _profile: &str) -> Result<()> {
            bail!("`xdotool` was not found")
        }
    }

    #[test]
    fn the_output_thread_delivers_through_the_shared_output_and_answers() {
        let shared = Arc::new(Mutex::new(Typed::default()));
        let (deliveries, rx) = mpsc::channel();
        let sink = shared.clone();
        let thread = std::thread::spawn(move || deliver_all(rx, sink, Notifier::default()));
        let transcript = Transcript {
            time: 0,
            profile: "beta".into(),
            text: "some words".into(),
        };
        let (reply, answer) = mpsc::channel();
        let output = OutputConfig {
            append_trailing_space: true,
            ..OutputConfig::default()
        };
        deliveries
            .send(Delivery {
                transcript: transcript.clone(),
                number: 1,
                output: output.clone(),
                reply,
            })
            .unwrap();
        let r = answer.recv_timeout(Duration::from_secs(10)).unwrap();
        assert!(r.ok, "{r:?}");
        drop(deliveries);
        thread.join().unwrap();
        // The trailing space of the output, as for a dictation.
        assert_eq!(shared.lock().unwrap().0, ["some words "]);

        let (notifier, notices) = Notifier::channel();
        let r = deliver(&mut FailingSink, &transcript, 1, &output, &notifier);
        assert!(!r.ok, "{r:?}");
        assert!(r.message.contains("not found"), "{r:?}");
        // The desktop shows it too, for a `diktat last` bound to a key.
        let notice = notices.try_recv().unwrap();
        assert_eq!(notice.level, notify::Level::Error);
        assert!(
            notice.body.contains("the details are in the log"),
            "{notice:?}"
        );
        assert!(!notice.body.contains("some words"), "{notice:?}");
    }

    /// Mute the sound output of a fake sound server while recording.
    fn mute_output(t: &mut Rig) -> FakeRunner {
        let runner = FakeRunner::default();
        let muter = Muter::new(runner.clone(), None, Notifier::default());
        t.daemon.mute = Some(OutputMute::start(muter).unwrap());
        runner
    }

    /// Whether the sound output is muted, once the mute thread caught up.
    fn output_muted(t: &Rig, runner: &FakeRunner) -> bool {
        let mute = t.daemon.mute.as_ref().unwrap();
        assert!(mute.settle(Duration::from_secs(5)));
        runner.server().muted
    }

    #[test]
    fn every_end_of_a_recording_restores_the_sound_output() {
        let mut t = rig(CONFIG);
        let runner = mute_output(&mut t);
        type End = fn(&mut Rig);
        let ends: [(&str, End); 4] = [
            ("stop", |t| {
                ask(&mut t.daemon, Request::Stop);
                assert_eq!(queued_jobs(t).len(), 1);
            }),
            ("cancel", |t| {
                ask(&mut t.daemon, Request::Cancel);
            }),
            ("digital silence", |t| {
                t.mic.0.borrow_mut().recorded = Some(vec![0.0; MODEL_RATE as usize * 2]);
                ask(&mut t.daemon, Request::Stop);
                t.mic.0.borrow_mut().recorded = None;
                assert!(queued_jobs(t).is_empty());
            }),
            ("toggle", |t| {
                ask(&mut t.daemon, toggle("alpha"));
            }),
        ];
        for (end, stop) in ends {
            ask(&mut t.daemon, start("alpha"));
            assert!(output_muted(&t, &runner), "{end}");
            stop(&mut t);
            assert!(!output_muted(&t, &runner), "{end}");
            assert_eq!(recording(&t), None, "{end}");
        }
        assert_eq!(runner.server().switches().len(), 8);

        // A recording that cannot start mutes nothing.
        runner.server().calls.clear();
        t.mic.0.borrow_mut().fail_start = true;
        ask(&mut t.daemon, start("alpha"));
        assert!(!output_muted(&t, &runner));
        assert!(runner.server().calls.is_empty());
    }

    #[test]
    fn a_recording_taken_over_by_another_profile_stays_muted_until_it_ends() {
        let mut t = rig(r#"
audio:
  extra_recording_ms: 0
  feedback:
    enabled: false
defaults:
  activation: push_to_talk
profiles:
  english: {shortcut: right_ctrl, model: /models/en.gguf}
  other: {shortcut: right_ctrl+right_alt, model: /models/de.gguf}
"#);
        const RIGHT_CTRL: u16 = 97;
        const RIGHT_ALT: u16 = 100;
        let runner = mute_output(&mut t);
        let mut matcher = Matcher::new(shortcut_bindings(&t.resolved).1);
        keys(&mut t, &mut matcher, &[(RIGHT_CTRL, 1)]);
        assert!(output_muted(&t, &runner));
        keys(&mut t, &mut matcher, &[(RIGHT_ALT, 1)]);
        assert_eq!(recording(&t).as_deref(), Some("other"));
        assert!(output_muted(&t, &runner));
        assert_eq!(runner.server().switches(), ["wpctl set-mute 44 1"]);
        ask(&mut t.daemon, Request::Stop);
        assert!(!output_muted(&t, &runner));
        assert_eq!(next_job(&t).profile.name, "other");
    }
}
