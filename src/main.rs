use std::collections::HashMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{anyhow, bail, Context, Result};
use clap::{Args, Parser, Subcommand};

use diktat::audio::{self, Recorder, MODEL_RATE};
use diktat::catalog::{self, Catalog, ModelRef};
use diktat::config::{
    self, Config, NotificationsConfig, NotifyLevel, NotifyUrgency, OutputConfig, OutputMethod,
    Resolved,
};
use diktat::control::{self, LastDelivery, Request};
use diktat::daemon::{self, RunOptions};
use diktat::engine::{self, CustomWordsUse, Engine};
use diktat::filter;
use diktat::history::{self, Transcript};
use diktat::llm::HttpLlm;
use diktat::mute;
use diktat::notify::{SessionBus, SESSION_BUS_HINT};
use diktat::pipeline::{CancelFlag, Job, Outcome, Pipeline, PipelineSettings, SaveAudio, TextSink};
use diktat::{text, EXAMPLE_CONFIG};

#[derive(Parser)]
#[command(
    name = "diktat",
    version,
    about = "Console-only push-to-talk dictation: one global shortcut per speech-to-text model profile"
)]
struct Cli {
    /// Configuration file [default: ~/.config/diktat/config.yml]
    #[arg(short, long, global = true, value_name = "FILE")]
    config: Option<PathBuf>,

    /// Control socket [default: $XDG_RUNTIME_DIR/diktat.sock]
    #[arg(long, global = true, value_name = "PATH")]
    socket: Option<PathBuf>,

    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Run the daemon in the foreground (this is what the systemd unit starts)
    Run(RunArgs),
    /// Start recording, or stop and transcribe if a recording is running
    Toggle {
        /// Profile name [default: default_profile]
        profile: Option<String>,
    },
    /// Start recording with a profile
    Start { profile: Option<String> },
    /// Stop recording and transcribe
    Stop,
    /// Discard the recording and pending transcriptions
    Cancel,
    /// Show what the running daemon is doing
    Status {
        #[arg(long)]
        json: bool,
    },
    /// Deliver the last transcript again, or an earlier one: with the output
    /// of the profile it came from when that has its own, else the global
    /// output
    Last {
        /// Which transcript, as `diktat history` numbers them: 2 is the one
        /// before the last [default: 1, the last]
        #[arg(value_parser = clap::value_parser!(u32).range(1..))]
        number: Option<u32>,
        /// Print it to stdout instead
        #[arg(long, conflicts_with = "copy")]
        print: bool,
        /// Copy it to the clipboard instead
        #[arg(long)]
        copy: bool,
    },
    /// List the transcripts kept for `diktat last N`, newest first
    #[command(args_conflicts_with_subcommands = true)]
    History {
        #[command(subcommand)]
        command: Option<HistoryCommand>,
        /// Print them as JSON, with their whole text
        #[arg(long)]
        json: bool,
    },
    /// Validate the configuration and the environment
    Check,
    /// List, download or remove models
    Models {
        #[command(subcommand)]
        command: ModelsCommand,
    },
    /// List microphones, speakers and compute devices
    Devices,
    /// Transcribe a WAV file with a profile and print the text
    Transcribe(TranscribeArgs),
    /// Record from the microphone to a WAV file (to test the audio setup)
    Record {
        file: PathBuf,
        /// Recording length in seconds
        #[arg(long, default_value_t = 5)]
        secs: u64,
    },
    /// Print an annotated example configuration
    ExampleConfig,
}

#[derive(Args)]
struct RunArgs {
    /// Debug mode: verbose log with timestamps, audio levels, VAD and timing
    /// details and the recognized text
    #[arg(short, long)]
    debug: bool,
    /// Also show the speech engine's own log output (implies --debug)
    #[arg(short, long)]
    verbose: bool,
    /// Print transcripts to stdout instead of typing them
    #[arg(long)]
    dry_run: bool,
    /// Keep every recording as a WAV file in this directory (created
    /// private; recordings stay until you delete them)
    #[arg(long, value_name = "DIR")]
    save_audio: Option<PathBuf>,
}

#[derive(Subcommand)]
enum HistoryCommand {
    /// Forget every transcript kept, the last one too
    Clear,
}

#[derive(Subcommand)]
enum ModelsCommand {
    /// Show available models (curated list unless --all)
    List {
        #[arg(long)]
        all: bool,
    },
    /// Download models: the given ones, or every model the profiles use
    Download {
        /// Catalog or models.custom ids, optionally with a quantization
        /// (whisper-small:Q5_K_M)
        models: Vec<String>,
    },
    /// Delete a downloaded model
    Remove { model: String },
    /// Print the models directory
    Path,
}

#[derive(Args)]
struct TranscribeArgs {
    file: PathBuf,
    /// Profile to use [default: default_profile]
    #[arg(short, long)]
    profile: Option<String>,
    /// Skip the profile's LLM post-processing
    #[arg(long)]
    no_post_process: bool,
    /// Skip the profile's text filter (output.filter)
    #[arg(long)]
    no_filter: bool,
    /// Skip voice activity detection
    #[arg(long)]
    no_vad: bool,
    /// Show engine details
    #[arg(short, long)]
    debug: bool,
}

/// 0 = normal, 1 = debug, 2 = debug plus native engine output.
fn init_logging(level: u8) {
    use log::LevelFilter;
    let mut builder = env_logger::Builder::new();
    builder.filter_level(if level >= 1 {
        LevelFilter::Debug
    } else {
        LevelFilter::Info
    });
    // The native library is chatty; show it only when asked.
    builder.filter_module(
        "transcribe_cpp",
        if level >= 2 {
            LevelFilter::Debug
        } else {
            LevelFilter::Warn
        },
    );
    for noisy in ["ureq", "ureq_proto", "rustls", "arboard", "x11rb"] {
        builder.filter_module(noisy, LevelFilter::Warn);
    }
    // journald adds its own timestamps; a terminal user wants them in debug mode.
    let timestamps = level >= 1 && std::env::var_os("JOURNAL_STREAM").is_none();
    builder.format(move |buf, record| {
        if timestamps {
            write!(buf, "{} ", buf.timestamp_millis())?;
        }
        let message = text::printable(&record.args().to_string());
        writeln!(buf, "{:<5} {message}", record.level())
    });
    builder.target(env_logger::Target::Stderr);
    let _ = builder.try_init();
}

fn config_path(cli: &Cli) -> PathBuf {
    cli.config
        .clone()
        .unwrap_or_else(config::default_config_path)
}

/// The validated configuration, with every profile's model known.
fn load_config(cli: &Cli) -> Result<Resolved> {
    let resolved = read_config(cli)?;
    // Unknown model names are configuration errors too.
    daemon::resolve_models(&resolved)
        .with_context(|| format!("in {}", config_path(cli).display()))?;
    forget_api_keys(&resolved);
    Ok(resolved)
}

/// Take the API keys out of the environment, which every program diktat
/// starts (a filter, a script, xdotool, wpctl) would inherit; `resolved`
/// holds them now. Returns them for a reload. Call it before any thread is
/// started.
fn forget_api_keys(resolved: &Resolved) -> HashMap<String, String> {
    let mut keys = HashMap::new();
    for provider in resolved.config.llm.providers.values() {
        let name = provider
            .api_key_env
            .as_ref()
            .filter(|var| !var.is_empty() && !var.contains(['=', '\0']));
        if let Some(var) = name {
            if let Ok(value) = std::env::var(var) {
                keys.insert(var.clone(), value);
            }
            std::env::remove_var(var);
        }
    }
    keys
}

/// The configuration read again by the running daemon, with the `api_keys`
/// it took out of its environment. A key variable it did not take then stays
/// there for every program diktat starts, and cannot be removed safely while
/// threads run: using it takes a restart.
fn reload_config(path: &Path, api_keys: &HashMap<String, String>) -> Result<Resolved> {
    let resolved = read_config_at(path, &|var| {
        api_keys
            .get(var)
            .cloned()
            .or_else(|| std::env::var(var).ok())
    })?;
    let mut providers = resolved.config.llm.providers.values();
    let new = providers
        .find_map(|p| {
            p.api_key_env.as_ref().filter(|var| {
                !var.is_empty() && !var.contains(['=', '\0']) && std::env::var_os(var).is_some()
            })
        })
        .cloned();
    if let Some(var) = new {
        bail!(
            "in {}: environment variable `{var}` (api_key_env) was not in use when diktat \
             started; restart diktat to use it",
            path.display()
        );
    }
    Ok(resolved)
}

/// The validated configuration; the profiles' models are not looked up.
fn read_config(cli: &Cli) -> Result<Resolved> {
    read_config_at(&config_path(cli), &|k| std::env::var(k).ok())
}

fn read_config_at(path: &Path, env: &dyn Fn(&str) -> Option<String>) -> Result<Resolved> {
    if !path.exists() {
        bail!(
            "no configuration at {}\ncreate one with: mkdir -p {} && diktat example-config > {}",
            path.display(),
            path.parent().unwrap_or(Path::new(".")).display(),
            path.display()
        );
    }
    Config::load(path)?
        .resolve_with(env)
        .with_context(|| format!("in {}", path.display()))
}

fn socket_path(cli: &Cli) -> PathBuf {
    cli.socket
        .clone()
        .unwrap_or_else(|| config::default_socket_path(&|k| std::env::var(k).ok()))
}

/// Keep recordings, transcripts and API keys out of core dumps. Only the soft
/// limit: programs diktat starts may raise theirs again.
fn disable_core_dumps() {
    use rustix::process::{getrlimit, setrlimit, Resource, Rlimit};
    let limit = Rlimit {
        current: Some(0),
        maximum: getrlimit(Resource::Core).maximum,
    };
    if let Err(e) = setrlimit(Resource::Core, limit) {
        eprintln!("warning: cannot turn off core dumps: {e}");
    }
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    disable_core_dumps();
    // alsa-lib reports every plugin it probes on stderr; keep that out of the
    // way unless the engine-level log was asked for.
    if !matches!(&cli.command, Command::Run(args) if args.verbose) {
        audio::silence_alsa_errors();
    }
    match dispatch(&cli) {
        Ok(code) => code,
        Err(e) => {
            eprintln!("error: {}", text::printable(&format!("{e:#}")));
            ExitCode::FAILURE
        }
    }
}

fn dispatch(cli: &Cli) -> Result<ExitCode> {
    match &cli.command {
        Command::Run(args) => {
            init_logging(if args.verbose {
                2
            } else if args.debug {
                1
            } else {
                0
            });
            let resolved = read_config(cli)?;
            // Unknown model names are configuration errors too.
            daemon::resolve_models(&resolved)
                .with_context(|| format!("in {}", config_path(cli).display()))?;
            let api_keys = forget_api_keys(&resolved);
            let path = config_path(cli);
            let save_audio = args
                .save_audio
                .clone()
                .map(|dir| SaveAudio::new(config::expand_tilde(&dir)))
                .transpose()
                .context("--save-audio")?;
            daemon::run(
                resolved,
                RunOptions {
                    socket: socket_path(cli),
                    dry_run: args.dry_run,
                    save_audio,
                },
                Box::new(move || reload_config(&path, &api_keys)),
            )?;
        }
        Command::Toggle { profile } => {
            return client(
                cli,
                Request::Toggle {
                    profile: profile.clone(),
                },
            )
        }
        Command::Start { profile } => {
            return client(
                cli,
                Request::Start {
                    profile: profile.clone(),
                },
            )
        }
        Command::Stop => return client(cli, Request::Stop),
        Command::Cancel => return client(cli, Request::Cancel),
        Command::Status { json } => return status(cli, *json),
        Command::Last {
            number,
            print,
            copy,
        } => {
            let how = match (print, copy) {
                (true, _) => LastDelivery::Print,
                (_, true) => LastDelivery::Copy,
                _ => LastDelivery::Output,
            };
            return client(
                cli,
                Request::Last {
                    how,
                    number: *number,
                },
            );
        }
        Command::History {
            command: Some(HistoryCommand::Clear),
            ..
        } => return client(cli, Request::ClearHistory),
        Command::History {
            command: None,
            json,
        } => return list_history(cli, *json),
        Command::Check => return check(cli),
        Command::Models { command } => models(cli, command)?,
        Command::Devices => devices(),
        Command::Transcribe(args) => transcribe(cli, args)?,
        Command::Record { file, secs } => record(cli, file, *secs)?,
        Command::ExampleConfig => print!("{EXAMPLE_CONFIG}"),
    }
    Ok(ExitCode::SUCCESS)
}

fn client(cli: &Cli, request: Request) -> Result<ExitCode> {
    let response = control::send(&socket_path(cli), &request)?;
    if response.ok {
        println!("{}", response.text.as_ref().unwrap_or(&response.message));
        Ok(ExitCode::SUCCESS)
    } else {
        eprintln!("error: {}", text::printable(&response.message));
        Ok(ExitCode::FAILURE)
    }
}

fn status(cli: &Cli, json: bool) -> Result<ExitCode> {
    let response = control::send(&socket_path(cli), &Request::Status)?;
    let status = response
        .status
        .ok_or_else(|| anyhow!("daemon sent no status: {}", response.message))?;
    if json {
        println!("{}", serde_json::to_string_pretty(&status)?);
        return Ok(ExitCode::SUCCESS);
    }
    println!("state:      {}", status.state);
    if let Some(p) = &status.recording_profile {
        println!("recording:  {p}");
    }
    println!("pending:    {}", status.pending_jobs);
    println!(
        "completed:  {} ({} failed)",
        status.completed, status.failed
    );
    println!("shortcuts:  {}", status.shortcuts);
    println!(
        "last:       {}",
        match status.last_transcript.as_str() {
            "kept" => "a transcript is kept for `diktat last`",
            "none" => "nothing kept yet",
            "off" => "not kept (output.keep_last: false)",
            // A daemon of another version.
            other => other,
        }
    );
    match &status.microphone {
        None => println!("microphone: no recording yet"),
        Some(m) => match &m.fallback_for {
            None => println!("microphone: {}", m.name),
            Some(wanted) => println!(
                "microphone: {} (the default: no audio input device matches `{wanted}`)",
                m.name
            ),
        },
    }
    println!("profiles:");
    for p in &status.profiles {
        println!(
            "  {:<12} {:<22} {}{}",
            p.name,
            p.shortcut.as_deref().unwrap_or("-"),
            p.model,
            if p.model_present {
                ""
            } else {
                "  (not downloaded)"
            }
        );
    }
    Ok(ExitCode::SUCCESS)
}

/// How long a text may be in the list of `diktat history`.
const HISTORY_TEXT_CHARS: usize = 60;

fn list_history(cli: &Cli, json: bool) -> Result<ExitCode> {
    let response = control::send(&socket_path(cli), &Request::History)?;
    if !response.ok {
        eprintln!("error: {}", text::printable(&response.message));
        return Ok(ExitCode::FAILURE);
    }
    let entries = response
        .history
        .ok_or_else(|| anyhow!("daemon sent no history: {}", response.message))?;
    if json {
        println!("{}", serde_json::to_string_pretty(&history_json(&entries))?);
        return Ok(ExitCode::SUCCESS);
    }
    if entries.is_empty() {
        println!("no transcript is kept yet: dictate something first");
        return Ok(ExitCode::SUCCESS);
    }
    let zone = jiff::tz::TimeZone::system();
    let now = history::now();
    let rows: Vec<_> = entries
        .iter()
        .enumerate()
        .map(|(i, t)| {
            (
                i + 1,
                history::when(t.time, now, &zone),
                t.profile.as_str(),
                history::one_line(&t.text, HISTORY_TEXT_CHARS),
            )
        })
        .collect();
    let number_width = rows.len().to_string().len();
    let time_width = rows.iter().map(|r| r.1.chars().count()).max().unwrap_or(0);
    let profile_width = rows.iter().map(|r| r.2.chars().count()).max().unwrap_or(0);
    for (number, time, profile, text) in &rows {
        println!("{number:>number_width$}  {time:<time_width$}  {profile:<profile_width$}  {text}");
    }
    println!(
        "\n`diktat last N` delivers transcript N again (`--print` prints it, `--copy` copies it)."
    );
    Ok(ExitCode::SUCCESS)
}

/// A transcript as `diktat history --json` lists it: numbered as
/// `diktat last N` takes them, with the time in RFC 3339 (UTC).
#[derive(serde::Serialize)]
struct Listed<'a> {
    number: usize,
    time: String,
    profile: &'a str,
    text: &'a str,
}

fn history_json(entries: &[Transcript]) -> Vec<Listed<'_>> {
    entries
        .iter()
        .enumerate()
        .map(|(i, t)| Listed {
            number: i + 1,
            time: jiff::Timestamp::from_second(t.time)
                .map(|time| time.to_string())
                .unwrap_or_default(),
            profile: &t.profile,
            text: &t.text,
        })
        .collect()
}

fn on_path(program: &str) -> bool {
    std::env::var_os("PATH")
        .map(|paths| std::env::split_paths(&paths).any(|dir| dir.join(program).is_file()))
        .unwrap_or(false)
}

fn check(cli: &Cli) -> Result<ExitCode> {
    let resolved = load_config(cli)?;
    let models = daemon::resolve_models(&resolved)?;
    let mut warnings = Vec::new();

    println!("configuration OK: {} profile(s)", resolved.profiles.len());
    for (p, m) in resolved.profiles.iter().zip(&models) {
        println!(
            "  {:<12} {:<22} {:<34} {:?}{}{}",
            p.name,
            p.shortcut
                .as_ref()
                .map(|s| s.to_string())
                .unwrap_or_else(|| "-".into()),
            m.label,
            p.activation,
            match &p.language {
                Some(l) => format!(", {l}"),
                None => String::new(),
            },
            if p.post_process.is_some() {
                ", LLM"
            } else {
                ""
            },
        );
        if m.download.as_ref().is_some_and(|d| d.sha256.is_empty()) {
            warnings.push(format!(
                "model {} has no sha256 in models.custom, so its download is not verified",
                m.label
            ));
        }
        if !m.is_present() {
            match &m.download {
                Some(d) if resolved.config.models.auto_download => warnings.push(format!(
                    "model {} is not downloaded yet ({}; fetched automatically, or run `diktat models download`)",
                    m.label,
                    catalog::download_size(d.size)
                )),
                Some(_) => warnings.push(format!(
                    "model {} is not downloaded (run `diktat models download`)",
                    m.label
                )),
                None => warnings.push(format!("model file {} does not exist", m.path.display())),
            }
        } else if !p.custom_words.is_empty() {
            // Reads the model's header only, not its weights.
            match engine::custom_words_use(&m.path) {
                Ok(CustomWordsUse::Ignored) => {
                    warnings.push(engine::ignored_custom_words(&p.name, &m.label))
                }
                Ok(_) => {}
                Err(e) => warnings.push(format!("profile `{}`: {e:#}", p.name)),
            }
        }
    }
    println!("default profile: {}", resolved.default_profile);
    println!("models directory: {}", resolved.models_dir.display());
    let status = &resolved.config.status;
    match (status.enabled, status.signal) {
        (false, _) => println!("status file: off"),
        (true, Some(n)) => println!(
            "status file: {} (SIGRTMIN+{n} to {} after each change)",
            resolved.status_file.display(),
            status.signal_process
        ),
        (true, None) => println!(
            "status file: {} (no signal)",
            resolved.status_file.display()
        ),
    }
    let output = &resolved.config.output;
    if output.keep_last {
        let history = &output.history;
        let earlier = match (history.keep, history.max_age_hours) {
            (0, _) => "no transcript before it".to_string(),
            (n, None) => format!("up to {n} before it"),
            (n, Some(1)) => format!("up to {n} before it from the last hour"),
            (n, Some(hours)) => format!("up to {n} before it from the last {hours} hours"),
        };
        let place = match &resolved.history_file {
            Some(file) => format!("in {}", file.display()),
            None => "in memory (XDG_RUNTIME_DIR is not set)".to_string(),
        };
        println!("transcripts kept: the last one and {earlier}, {place}");
    } else {
        println!("transcripts kept: none (output.keep_last: false)");
    }
    check_notifications(&resolved.config.notifications, &mut warnings);
    check_microphone(resolved.config.audio.input_device.as_deref(), &mut warnings);
    check_mute_output(&resolved, &mut warnings);
    for p in &resolved.profiles {
        if let Some(host) = p.post_process.as_ref().and_then(|pp| pp.remote_host()) {
            println!("profile {} sends transcripts to {host}", p.name);
        }
        if let Some(f) = &p.output.filter {
            println!(
                "profile {} filters the text with `{}` (timeout {} ms)",
                p.name,
                f.command.join(" "),
                f.timeout_ms
            );
            if let Err(e) = filter::find_program(Path::new(f.program())) {
                warnings.push(format!(
                    "profile `{}`: the text filter cannot run, so the text is delivered \
                     unfiltered: {e:#}",
                    p.name
                ));
            }
        }
        if let (OutputMethod::ExternalScript, Some(script)) = (p.output.method, &p.output.script) {
            if let Err(e) = filter::find_program(script) {
                warnings.push(format!(
                    "profile `{}`: output.script cannot run: {e:#}",
                    p.name
                ));
            }
        }
    }

    warnings.extend(resolved.plain_http_warnings());
    let obsolete = resolved.config.hotkeys.obsolete();
    if !obsolete.is_empty() {
        warnings.push(config::obsolete_options_message(&obsolete));
    }
    let has_key = resolved
        .config
        .llm
        .providers
        .values()
        .any(|provider| provider.api_key.is_some());
    let path = config_path(cli);
    if has_key && readable_by_others(&path) {
        warnings.push(format!(
            "{} holds an API key and other users can read it; run `chmod 600 {}`, \
             or move the key to an environment variable (api_key_env)",
            path.display(),
            path.display()
        ));
    }

    // The systemd unit reads API keys from this file.
    let env_file = config::default_config_path().with_file_name("env");
    if readable_by_others(&env_file) {
        warnings.push(format!(
            "{} may hold API keys and other users can read it; run `chmod 600 {}`",
            env_file.display(),
            env_file.display()
        ));
    }

    // `diktat last` delivers with the global output what a profile without
    // an output of its own (or one no longer configured) dictated.
    let needs_xdotool = resolved
        .profiles
        .iter()
        .map(|p| p.output.method)
        .chain(
            resolved
                .config
                .output
                .keep_last
                .then_some(resolved.output.method),
        )
        .any(|method| method.uses_xdotool());
    if needs_xdotool && !on_path("xdotool") {
        warnings.push("xdotool is not installed; text cannot be pasted or typed".into());
    }
    let has_shortcuts = resolved.profiles.iter().any(|p| p.shortcut.is_some())
        || resolved.cancel_shortcut.is_some();
    if (needs_xdotool || has_shortcuts) && std::env::var_os("DISPLAY").is_none() {
        let what = match (needs_xdotool, has_shortcuts) {
            (true, true) => "shortcuts and typing need",
            (true, false) => "typing needs",
            _ => "shortcuts need",
        };
        warnings.push(format!(
            "DISPLAY is not set in this environment; {what} an X11 display \
             (fine over SSH; the daemon needs it)"
        ));
    }
    for w in &warnings {
        println!("warning: {w}");
    }
    Ok(ExitCode::SUCCESS)
}

/// Show the notification settings, and whether the notification service the
/// daemon would show them with answers.
fn check_notifications(config: &NotificationsConfig, warnings: &mut Vec<String>) {
    if !config.enabled {
        println!("desktop notifications: off");
        return;
    }
    let level = match config.level {
        NotifyLevel::Error => "errors",
        NotifyLevel::Warning => "errors and warnings",
    };
    let urgency = match config.urgency {
        NotifyUrgency::Low => "low",
        NotifyUrgency::Normal => "normal",
        NotifyUrgency::Critical => "critical",
    };
    let shown = match config.timeout_ms {
        None => "as long as the service shows them".to_string(),
        Some(0) => "until dismissed".to_string(),
        Some(ms) => format!("for {ms} ms"),
    };
    let settings = format!("{level}, {urgency} urgency, shown {shown}");
    match SessionBus::default().server_information() {
        Ok(server) => println!(
            "desktop notifications: {settings}, by {} {}",
            server.name, server.version
        ),
        Err(e) => {
            println!("desktop notifications: {settings}; no notification service answers");
            warnings.push(format!(
                "desktop notifications cannot be shown: {e:#}. Errors are still logged. \
                 {SESSION_BUS_HINT}"
            ));
        }
    }
}

/// Show whether the sound output is muted while recording, with which tool,
/// and warn when no tool can mute it.
fn check_mute_output(resolved: &Resolved, warnings: &mut Vec<String>) {
    if !resolved.config.audio.mute_output {
        println!("mute output while recording: off");
        return;
    }
    match mute::find_default_sink(&mut mute::SystemRunner::default()) {
        Ok((sink, _)) => println!(
            "mute output while recording: {} with {}",
            sink.name,
            sink.tool.program()
        ),
        Err(e) => {
            println!("mute output while recording: on, but no tool can mute it");
            warnings.push(format!(
                "audio.mute_output: the sound output cannot be muted: {e:#}; dictation \
                 works without muting it"
            ));
        }
    }
}

/// How much audio `diktat check` records to see whether the microphone
/// delivers sound, and how long it waits for that much at most (a stream may
/// start slowly).
const MICROPHONE_PROBE: Duration = Duration::from_millis(500);
const MICROPHONE_PROBE_WAIT: Duration = Duration::from_secs(3);

/// Name the microphone dictation records from (`audio.input_device`, or the
/// system default), and warn when the configured one is not there, so that
/// the default is used, or when it would record nothing or only silence: its
/// source is missing, muted or at zero volume, or a short recording is digital
/// silence.
fn check_microphone(input: Option<&str>, warnings: &mut Vec<String>) {
    let (found, silenced) = match audio::input_device(input) {
        Ok(found) => found,
        Err(e) => {
            warnings.push(format!("microphone: {e:#}"));
            return;
        }
    };
    let name = &found.name;
    match (&found.fallback_for, input.map(str::trim)) {
        (Some(_), _) => {
            println!("microphone: {name} (the system default, instead of audio.input_device)");
            warnings.extend(
                found
                    .fallback_note()
                    .map(|note| format!("microphone: {note}")),
            );
        }
        (None, Some(input)) if !input.is_empty() && input != "default" => {
            println!("microphone: {name} (audio.input_device: {input})")
        }
        (None, _) => println!("microphone: {name} (the system default)"),
    }
    if let Some(source) = silenced {
        warnings.push(format!("microphone `{name}`: {source}"));
        return;
    }
    let mut recorder = Recorder::new(input.map(str::to_string));
    if let Err(e) = recorder.start() {
        warnings.push(format!("cannot record from the microphone: {e:#}"));
        return;
    }
    let wanted = (MICROPHONE_PROBE.as_secs_f64() * f64::from(MODEL_RATE)) as usize;
    let started = Instant::now();
    let mut got = 0;
    while got < wanted && started.elapsed() < MICROPHONE_PROBE_WAIT {
        std::thread::sleep(Duration::from_millis(50));
        got += recorder.take_new().len();
    }
    if audio::is_digital_silence(&recorder.stop()) {
        warnings.push(recorder.silence_report());
    }
}

/// Whether users other than the owner may read `path`.
fn readable_by_others(path: &Path) -> bool {
    use std::os::unix::fs::PermissionsExt;
    std::fs::metadata(path).is_ok_and(|m| m.permissions().mode() & 0o044 != 0)
}

fn models(cli: &Cli, command: &ModelsCommand) -> Result<()> {
    // Listing and downloading by name work without a config file. A config
    // file that exists must be valid: it says where models go and may define
    // some. A profile naming an unknown model is reported only when it matters.
    let path = config_path(cli);
    let resolved = path.exists().then(|| read_config(cli)).transpose()?;
    let (catalog, models_dir, endpoint) = match &resolved {
        Some(r) => (
            r.catalog.clone(),
            r.models_dir.clone(),
            r.config.models.hf_endpoint.clone(),
        ),
        None => {
            let env = |k: &str| std::env::var(k).ok();
            (
                Catalog::embedded(),
                config::default_data_dir(&env).join("models"),
                config::ModelsConfig::default().hf_endpoint,
            )
        }
    };

    match command {
        ModelsCommand::Path => println!("{}", models_dir.display()),
        ModelsCommand::List { all } => {
            println!(
                "{:<2} {:<36} {:>8}  {:<5} {:<9} DESCRIPTION",
                "", "ID", "SIZE", "LANGS", "TRANSLATE"
            );
            for m in catalog.asr_models(*all) {
                let file = &m.files[&m.quant];
                let present = m.file_path(&models_dir, file).is_file();
                // A configured model does not say which languages and features it has.
                let unknown = |known: String| if m.custom { "?".into() } else { known };
                println!(
                    "{:<2} {:<36} {:>8}  {:<5} {:<9} {}",
                    if present { "*" } else { "" },
                    m.id,
                    if file.size == 0 {
                        "?".into()
                    } else {
                        catalog::human_size(file.size)
                    },
                    unknown(m.languages.len().to_string()),
                    unknown(if m.capabilities.translate { "yes" } else { "-" }.into()),
                    m.description
                );
            }
            println!(
                "\n* = downloaded (default quantization) in {}",
                models_dir.display()
            );
            if !all {
                println!("`diktat models list --all` shows every model.");
            }
        }
        ModelsCommand::Download { models } => {
            let wanted = if models.is_empty() {
                let Some(r) = &resolved else {
                    bail!(
                        "no models named and no configuration at {} to take them from",
                        path.display()
                    );
                };
                daemon::resolve_models(r).with_context(|| format!("in {}", path.display()))?
            } else {
                models
                    .iter()
                    .map(|m| catalog.resolve(&ModelRef::parse(m), &models_dir, &endpoint))
                    .collect::<Result<Vec<_>>>()?
            };
            let mut done: Vec<PathBuf> = Vec::new();
            for model in wanted {
                if done.contains(&model.path) {
                    continue;
                }
                done.push(model.path.clone());
                if model.is_present() {
                    println!("{} is already downloaded", model.label);
                    continue;
                }
                let Some(source) = &model.download else {
                    bail!("{} is a local file path, not a catalog model", model.label);
                };
                eprintln!(
                    "downloading {} ({})",
                    model.label,
                    catalog::download_size(source.size)
                );
                catalog::download(source, &model.path, &mut |have, total| {
                    match catalog::percent(have, total) {
                        Some(percent) => eprint!(
                            "\r  {percent:>3}%  {} of {}   ",
                            catalog::human_size(have),
                            catalog::human_size(total)
                        ),
                        None => eprint!("\r  {}   ", catalog::human_size(have)),
                    }
                    let _ = std::io::stderr().flush();
                })
                .inspect_err(|_| eprintln!())?;
                eprintln!();
                println!("{} -> {}", model.label, model.path.display());
            }
        }
        ModelsCommand::Remove { model } => {
            let model = catalog.resolve(&ModelRef::parse(model), &models_dir, &endpoint)?;
            if model.download.is_none() {
                bail!("{} is a local file path; delete it yourself", model.label);
            }
            if model.is_present() {
                std::fs::remove_file(&model.path)?;
                // A configured model's own directory goes once it is empty.
                if let Some(dir) = model.path.parent().filter(|d| *d != models_dir) {
                    std::fs::remove_dir(dir).ok();
                }
                println!("removed {}", model.path.display());
            } else {
                println!("{} is not downloaded", model.label);
            }
        }
    }
    Ok(())
}

fn devices() {
    println!("Microphones:");
    print_audio(audio::input_devices());
    println!("\nSpeakers:");
    print_audio(audio::output_devices());

    println!("\nCompute devices ({}):", engine::engine_version());
    let devices = engine::compute_devices();
    if devices.is_empty() {
        println!("  CPU only");
    }
    for d in devices {
        println!("  {d}");
    }
}

fn print_audio(list: Result<Vec<audio::DeviceInfo>>) {
    match list {
        Ok(devices) if devices.is_empty() => println!("  none found"),
        Ok(devices) => {
            for d in devices {
                println!(
                    "  {}{}  [{}]",
                    d.name,
                    if d.is_default { " (default)" } else { "" },
                    d.config
                );
            }
        }
        Err(e) => println!("  error: {e:#}"),
    }
}

/// Collects what the pipeline would have typed.
#[derive(Default)]
struct CaptureSink(Vec<String>);

impl TextSink for CaptureSink {
    fn emit(&mut self, text: &str, _: &OutputConfig, _: &str) -> Result<()> {
        self.0.push(text.to_string());
        Ok(())
    }
}

fn transcribe(cli: &Cli, args: &TranscribeArgs) -> Result<()> {
    init_logging(u8::from(args.debug));
    let resolved = load_config(cli)?;
    let name = args
        .profile
        .clone()
        .unwrap_or_else(|| resolved.default_profile.clone());
    let index = resolved
        .profiles
        .iter()
        .position(|p| p.name == name)
        .ok_or_else(|| anyhow!("unknown profile `{name}`"))?;
    let model = daemon::resolve_models(&resolved)?.swap_remove(index);
    if !model.is_present() {
        match &model.download {
            Some(source) if resolved.config.models.auto_download => {
                daemon::fetch_model(&model.label, source, &model.path)?
            }
            _ => bail!(
                "model {} is not downloaded (run `diktat models download`)",
                model.label
            ),
        }
    }
    let mut profile = resolved.profiles[index].clone();
    if args.no_post_process {
        profile.post_process = None;
    }
    if args.no_filter {
        profile.output.filter = None;
    }
    profile.output.append_trailing_space = false;

    engine::init_native_logging();
    let samples = audio::read_wav_16k(&args.file)?;
    let mut pipeline = Pipeline {
        engine: Engine::new(daemon::engine_options(&resolved)?),
        post: HttpLlm,
        sink: CaptureSink::default(),
        settings: PipelineSettings {
            vad_enabled: resolved.config.vad.enabled && !args.no_vad,
            text: resolved.config.text.clone(),
            save_audio: None,
        },
        cancel: CancelFlag::default(),
        notifier: Default::default(),
    };
    let job = Job {
        id: 1,
        profile: Arc::new(profile),
        model_path: model.path,
        samples,
        generation: 0,
    };
    match pipeline.process(&job)? {
        Outcome::Delivered { .. } => {
            for text in &pipeline.sink.0 {
                println!("{text}");
            }
        }
        Outcome::DeliveryFailed { error, .. } => bail!("{error}"),
        Outcome::NoSpeech => eprintln!("no speech detected"),
        Outcome::EmptyTranscript => eprintln!("the model returned no text"),
        Outcome::Cancelled => eprintln!("cancelled"),
    }
    Ok(())
}

fn record(cli: &Cli, file: &Path, secs: u64) -> Result<()> {
    init_logging(1);
    // The configured microphone is used when a config exists; otherwise the
    // default. The models are not needed for that, so they are not looked up.
    let device = if config_path(cli).exists() {
        match read_config(cli) {
            Ok(resolved) => resolved.config.audio.input_device.clone(),
            Err(e) => {
                println!(
                    "warning: the configuration cannot be read, so the default microphone \
                     records: {e:#}"
                );
                None
            }
        }
    } else {
        None
    };
    let mut recorder = Recorder::new(device);
    let input = recorder.start()?;
    if let Some(note) = input.fallback_note() {
        println!("warning: {note}");
    }
    eprintln!("recording {secs}s ... speak now");
    std::thread::sleep(Duration::from_secs(secs));
    let samples = recorder.stop();
    let (peak, rms) = audio::levels(&samples);
    audio::write_wav(file, &samples, MODEL_RATE)?;
    println!(
        "wrote {} ({:.1}s, peak {:.3}, rms {:.4})",
        file.display(),
        audio::duration_secs(samples.len(), MODEL_RATE),
        peak,
        rms
    );
    if audio::is_digital_silence(&samples) {
        println!("warning: {}", recorder.silence_report());
    } else if peak < 0.01 {
        println!(
            "warning: the recording is nearly silent; check the microphone (`diktat devices`)"
        );
    }
    Ok(())
}
