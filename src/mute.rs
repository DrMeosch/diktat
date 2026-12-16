//! Muting the sound output while recording (`audio.mute_output`), so that
//! music or a video playing on the computer does not end up in a dictation.
//!
//! A recording mutes the default sink of the sound server with the first of
//! `wpctl` (PipeWire), `pactl` (PulseAudio, and PipeWire through
//! pipewire-pulse) and `amixer` (ALSA's `Master` control) that works, and
//! its end restores it: a sink the user had muted before stays muted, and one
//! the user unmuted during the recording is left as it is. While the sink is
//! muted, a marker file names it, so that a daemon killed in the meantime
//! restores it at its next start.
//!
//! The tools run on a thread of their own ([`OutputMute`]), never on the
//! thread that handles shortcuts; each gets [`COMMAND_TIMEOUT`] to answer.
//! [`Muter`] holds what happens there, with the tools behind [`Runner`], so
//! that the tests drive it with a fake sound server.

use std::io::Read;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::mpsc::{self, Sender};
use std::time::{Duration, Instant};

use anyhow::{anyhow, bail, Context, Result};

use crate::notify::{Notice, Notifier};
use crate::status::write_atomic;

/// How long one call of a tool may take.
pub const COMMAND_TIMEOUT: Duration = Duration::from_secs(2);

/// The programs that mute the default sink, in the order they are tried.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tool {
    /// WirePlumber's `wpctl`, for PipeWire.
    Wpctl,
    /// `pactl`, for PulseAudio and for PipeWire through pipewire-pulse.
    Pactl,
    /// ALSA's `amixer`, for its `Master` control.
    Amixer,
}

impl Tool {
    pub const ALL: [Tool; 3] = [Tool::Wpctl, Tool::Pactl, Tool::Amixer];

    pub fn program(self) -> &'static str {
        match self {
            Tool::Wpctl => "wpctl",
            Tool::Pactl => "pactl",
            Tool::Amixer => "amixer",
        }
    }

    fn from_program(program: &str) -> Option<Tool> {
        Tool::ALL.into_iter().find(|t| t.program() == program)
    }

    /// The command that unmutes the default sink by hand.
    pub fn unmute_command(self) -> &'static str {
        match self {
            Tool::Wpctl => "wpctl set-mute @DEFAULT_AUDIO_SINK@ 0",
            Tool::Pactl => "pactl set-sink-mute @DEFAULT_SINK@ 0",
            Tool::Amixer => "amixer set Master unmute",
        }
    }
}

/// A sink, as one tool addresses it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Sink {
    pub tool: Tool,
    /// What the tool calls it by: PipeWire's object id, PulseAudio's sink
    /// name, ALSA's control.
    id: String,
    /// Its name. PipeWire may give an object id to another object once the
    /// old one is gone, so the name tells whether the id still means it.
    pub name: String,
}

impl std::fmt::Display for Sink {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "`{}` ({})", self.name, self.tool.program())
    }
}

/// What a program printed and how it ended.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Output {
    pub success: bool,
    pub stdout: String,
    pub stderr: String,
}

impl Output {
    /// Whether it said `text`, on either stream.
    fn says(&self, text: &str) -> bool {
        self.stdout.contains(text) || self.stderr.contains(text)
    }
}

/// Runs the tools.
pub trait Runner: Send {
    /// Run `program` with `args`. An error means it could not be run or
    /// did not finish in time; how it ended is in the [`Output`].
    fn run(&mut self, program: &str, args: &[&str]) -> Result<Output>;
}

/// Runs the real programs, each for at most `timeout`, in the C locale so
/// that their output reads the same in every language.
#[derive(Debug, Clone)]
pub struct SystemRunner {
    pub timeout: Duration,
}

impl Default for SystemRunner {
    fn default() -> Self {
        SystemRunner {
            timeout: COMMAND_TIMEOUT,
        }
    }
}

impl Runner for SystemRunner {
    fn run(&mut self, program: &str, args: &[&str]) -> Result<Output> {
        let mut child = Command::new(program)
            .args(args)
            .env("LC_ALL", "C")
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| match e.kind() {
                std::io::ErrorKind::NotFound => anyhow!("`{program}` is not installed"),
                _ => anyhow!("cannot run `{program}`: {e}"),
            })?;
        let (mut stdout, mut stderr) = (
            child.stdout.take().expect("stdout is piped"),
            child.stderr.take().expect("stderr is piped"),
        );
        // The tools print a few lines, far less than a pipe holds, so one
        // thread reads both streams in turn.
        let (tx, rx) = mpsc::channel();
        let reader = std::thread::Builder::new()
            .name("mute-output-read".into())
            .spawn(move || {
                let (mut out, mut err) = (Vec::new(), Vec::new());
                let _ = stdout.read_to_end(&mut out);
                let _ = stderr.read_to_end(&mut err);
                let _ = tx.send((out, err));
            });
        if let Err(e) = reader {
            let _ = child.kill();
            let _ = child.wait();
            bail!("cannot start a thread to read `{program}`: {e}");
        }
        let deadline = Instant::now() + self.timeout;
        let status = loop {
            if let Some(status) = child.try_wait().context("cannot wait for it")? {
                break status;
            }
            if Instant::now() >= deadline {
                let _ = child.kill();
                let _ = child.wait();
                bail!(
                    "`{program}` did not answer within {} ms",
                    self.timeout.as_millis()
                );
            }
            std::thread::sleep(Duration::from_millis(5));
        };
        // A process it started may hold the pipes open; its output is not waited for.
        let (out, err) = rx
            .recv_timeout(Duration::from_millis(200))
            .unwrap_or_default();
        Ok(Output {
            success: status.success(),
            stdout: String::from_utf8_lossy(&out).into_owned(),
            stderr: String::from_utf8_lossy(&err).into_owned(),
        })
    }
}

/// Whether a sink is muted, as a tool reads it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum State {
    Muted(bool),
    /// The sink is no longer there (another device, a restarted server).
    Gone,
}

fn command_line(program: &str, args: &[&str]) -> String {
    std::iter::once(program)
        .chain(args.iter().copied())
        .collect::<Vec<_>>()
        .join(" ")
}

/// Why `program args` failed, from the last line it printed.
fn failed(program: &str, args: &[&str], output: &Output) -> anyhow::Error {
    let said = [&output.stderr, &output.stdout]
        .into_iter()
        .find_map(|s| s.trim().lines().last())
        .unwrap_or("no message");
    anyhow!("`{}` failed: {said}", command_line(program, args))
}

/// Run `program args`; what it printed if it succeeded.
fn checked(runner: &mut dyn Runner, program: &str, args: &[&str]) -> Result<String> {
    let output = runner.run(program, args)?;
    if !output.success {
        return Err(failed(program, args, &output));
    }
    Ok(output.stdout)
}

/// The id and the name of the node `wpctl inspect` describes: its first
/// line is `id 44, type PipeWire:Interface:Node`, its `node.name` line
/// `  * node.name = "alsa_output.pci-0000_00_1f.3.analog-stereo"`.
fn wpctl_node(inspect: &str) -> Option<(String, String)> {
    let id = inspect
        .lines()
        .next()?
        .strip_prefix("id ")?
        .split(',')
        .next()?
        .trim();
    if id.is_empty() || !id.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let name = inspect.lines().find_map(|line| {
        let (key, value) = line.trim_start_matches([' ', '*']).split_once('=')?;
        (key.trim() == "node.name").then(|| value.trim().trim_matches('"').to_string())
    })?;
    Some((id.to_string(), name))
}

impl Tool {
    /// The default sink, and whether it is muted.
    pub fn default_sink(self, runner: &mut dyn Runner) -> Result<(Sink, bool)> {
        let program = self.program();
        let sink = match self {
            Tool::Wpctl => {
                let args = ["inspect", "@DEFAULT_AUDIO_SINK@"];
                let inspect = checked(runner, program, &args)?;
                let (id, name) = wpctl_node(&inspect).ok_or_else(|| {
                    anyhow!("`{}` did not describe a node", command_line(program, &args))
                })?;
                Sink {
                    tool: self,
                    id,
                    name,
                }
            }
            Tool::Pactl => {
                let name = checked(runner, program, &["get-default-sink"])?
                    .trim()
                    .to_string();
                if name.is_empty() || name.contains(char::is_whitespace) {
                    bail!("`pactl get-default-sink` named no sink");
                }
                Sink {
                    tool: self,
                    id: name.clone(),
                    name,
                }
            }
            Tool::Amixer => Sink {
                tool: self,
                id: "Master".into(),
                name: "Master".into(),
            },
        };
        match self.state(runner, &sink)? {
            State::Muted(muted) => Ok((sink, muted)),
            State::Gone => bail!("{} found no default sink", program),
        }
    }

    /// Whether `sink` is muted.
    fn state(self, runner: &mut dyn Runner, sink: &Sink) -> Result<State> {
        let program = self.program();
        match self {
            Tool::Wpctl => {
                let args = ["get-volume", sink.id.as_str()];
                let output = runner.run(program, &args)?;
                // A missing node is reported with success.
                if output.says("not found") {
                    return Ok(State::Gone);
                }
                if !output.success {
                    return Err(failed(program, &args, &output));
                }
                match output.stdout.trim().strip_prefix("Volume:") {
                    Some(volume) => Ok(State::Muted(volume.contains("[MUTED]"))),
                    None => bail!("`{}` printed no volume", command_line(program, &args)),
                }
            }
            Tool::Pactl => {
                let args = ["get-sink-mute", sink.id.as_str()];
                let output = runner.run(program, &args)?;
                if !output.success {
                    return if output.says("No such entity") {
                        Ok(State::Gone)
                    } else {
                        Err(failed(program, &args, &output))
                    };
                }
                match output.stdout.trim().strip_prefix("Mute:").map(str::trim) {
                    Some("yes") => Ok(State::Muted(true)),
                    Some("no") => Ok(State::Muted(false)),
                    _ => bail!("`{}` printed no mute state", command_line(program, &args)),
                }
            }
            Tool::Amixer => {
                let args = ["get", "Master"];
                let output = runner.run(program, &args)?;
                if !output.success {
                    return if output.says("Unable to find simple control") {
                        Ok(State::Gone)
                    } else {
                        Err(failed(program, &args, &output))
                    };
                }
                // `  Front Left: Playback 65536 [100%] [on]` per channel.
                let switches: Vec<bool> = output
                    .stdout
                    .lines()
                    .filter(|line| line.contains("Playback"))
                    .filter_map(|line| {
                        if line.contains("[on]") {
                            Some(true)
                        } else if line.contains("[off]") {
                            Some(false)
                        } else {
                            None
                        }
                    })
                    .collect();
                if switches.is_empty() {
                    bail!("the ALSA control `Master` has no mute switch");
                }
                Ok(State::Muted(switches.iter().all(|on| !on)))
            }
        }
    }

    /// Whether `sink` is still the sink it was: a PipeWire object id may
    /// now name another object.
    fn same(self, runner: &mut dyn Runner, sink: &Sink) -> Result<bool> {
        if self != Tool::Wpctl {
            return Ok(true);
        }
        let args = ["inspect", sink.id.as_str()];
        let output = runner.run(self.program(), &args)?;
        if output.says("not found") {
            return Ok(false);
        }
        if !output.success {
            return Err(failed(self.program(), &args, &output));
        }
        Ok(wpctl_node(&output.stdout).is_some_and(|(id, name)| id == sink.id && name == sink.name))
    }

    fn set(self, runner: &mut dyn Runner, sink: &Sink, muted: bool) -> Result<()> {
        let switch = if muted { "1" } else { "0" };
        let args: Vec<&str> = match self {
            Tool::Wpctl => vec!["set-mute", &sink.id, switch],
            Tool::Pactl => vec!["set-sink-mute", &sink.id, switch],
            Tool::Amixer => vec!["-q", "set", "Master", if muted { "mute" } else { "unmute" }],
        };
        checked(runner, self.program(), &args).map(drop)
    }
}

/// The default sink and whether it is muted, read by the first tool that
/// can: `first`, if given, then the others in [`Tool::ALL`] order. The error
/// says why each one could not.
pub fn find_default_sink(runner: &mut dyn Runner, first: Option<Tool>) -> Result<(Sink, bool)> {
    let order = first
        .into_iter()
        .chain(Tool::ALL.into_iter().filter(|t| Some(*t) != first));
    let mut reasons = Vec::new();
    for tool in order {
        match tool.default_sink(runner) {
            Ok(found) => return Ok(found),
            Err(e) => {
                log::debug!("{} cannot mute the sound output: {e:#}", tool.program());
                reasons.push(format!("{e:#}"));
            }
        }
    }
    bail!(
        "neither wpctl, pactl nor amixer works ({})",
        reasons.join("; ")
    )
}

/// The marker file: the tool, the sink's id and its name, one per line.
fn marker_text(sink: &Sink) -> String {
    format!("{}\n{}\n{}\n", sink.tool.program(), sink.id, sink.name)
}

fn parse_marker(text: &str) -> Option<Sink> {
    let mut lines = text.lines();
    let tool = Tool::from_program(lines.next()?)?;
    let id = lines.next()?.to_string();
    let name = lines.next()?.to_string();
    (!id.is_empty() && !name.is_empty()).then_some(Sink { tool, id, name })
}

/// Mutes the default sink for recordings and restores it, as the thread of
/// [`OutputMute`] asks.
pub struct Muter<R> {
    runner: R,
    /// Names the sink while a recording holds it muted.
    marker: Option<PathBuf>,
    notifier: Notifier,
    /// The tool that worked last; it is tried first.
    tool: Option<Tool>,
    /// The sink a recording muted, until it is restored.
    held: Option<Sink>,
    /// The latest recording that ended. A mute for it or an earlier one
    /// comes too late (its start tone outlasted it) and is ignored.
    ended: u64,
    /// Whether muting fails, so that it is reported once while it does.
    mute_failing: bool,
    /// Whether restoring `held` failed, reported once.
    restore_failing: bool,
}

impl<R: Runner> Muter<R> {
    pub fn new(runner: R, marker: Option<PathBuf>, notifier: Notifier) -> Muter<R> {
        Muter {
            runner,
            marker,
            notifier,
            tool: None,
            held: None,
            ended: 0,
            mute_failing: false,
            restore_failing: false,
        }
    }

    /// Restore the sink that the marker names: a daemon before this one
    /// stopped without restoring it.
    pub fn recover(&mut self) {
        let Some(path) = &self.marker else {
            return;
        };
        let text = match std::fs::read_to_string(path) {
            Ok(text) => text,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return,
            Err(e) => {
                log::warn!("cannot read {}: {e}", path.display());
                return;
            }
        };
        match parse_marker(&text) {
            Some(sink) => {
                log::info!(
                    "the sound output {sink} was left muted by a daemon that did not \
                     stop cleanly; restoring it"
                );
                self.held = Some(sink);
                self.restore_held();
            }
            None => {
                log::debug!("ignoring {}: not a sink", path.display());
                self.remove_marker();
            }
        }
    }

    /// Recording `recording` started (its start tone is over): mute the
    /// default sink, unless it is muted already.
    pub fn mute(&mut self, recording: u64) {
        if recording <= self.ended {
            log::debug!("recording {recording} ended before its start tone did; not muting");
            return;
        }
        if self.held.is_some() {
            // A restore that failed: try again, and mute nothing over it.
            self.restore_held();
            if self.held.is_some() {
                return;
            }
        }
        let tool = self.tool;
        let (sink, muted) = match find_default_sink(&mut self.runner, tool) {
            Ok(found) => found,
            Err(e) => return self.mute_failed(&e),
        };
        self.tool = Some(sink.tool);
        if muted {
            log::debug!("the sound output {sink} is muted already; leaving it so");
            return self.mute_works();
        }
        // The marker first: a daemon killed right after the mute still
        // leaves word of it.
        self.write_marker(&sink);
        match sink.tool.set(&mut self.runner, &sink, true) {
            Ok(()) => {
                log::debug!("muted the sound output {sink} while recording");
                self.held = Some(sink);
                self.mute_works();
            }
            Err(e) => {
                self.remove_marker();
                self.mute_failed(&e);
            }
        }
    }

    /// Recording `recording` ended: unmute the sink it muted.
    pub fn restore(&mut self, recording: u64) {
        self.ended = self.ended.max(recording);
        self.restore_held();
    }

    fn restore_held(&mut self) {
        let Some(sink) = self.held.clone() else {
            return;
        };
        let tool = sink.tool;
        let result = tool.same(&mut self.runner, &sink).and_then(|same| {
            if !same {
                return Ok(State::Gone);
            }
            let state = tool.state(&mut self.runner, &sink)?;
            if state == State::Muted(true) {
                tool.set(&mut self.runner, &sink, false)?;
            }
            Ok(state)
        });
        match result {
            Ok(State::Muted(true)) => log::debug!("unmuted the sound output {sink}"),
            Ok(State::Muted(false)) => log::info!(
                "the sound output {sink} was unmuted during the recording; leaving it so"
            ),
            Ok(State::Gone) => {
                log::info!("the sound output {sink} is gone, so there is nothing to unmute")
            }
            Err(e) => {
                let why = format!(
                    "cannot unmute the sound output {sink} after the recording: {e:#}; \
                     unmute it with `{}`",
                    tool.unmute_command()
                );
                if self.restore_failing {
                    log::debug!("{why}");
                } else {
                    log::warn!("{why}");
                    self.notifier
                        .notify(Notice::warning("Sound output still muted", why));
                    self.restore_failing = true;
                }
                return;
            }
        }
        self.held = None;
        self.restore_failing = false;
        self.remove_marker();
    }

    fn mute_failed(&mut self, e: &anyhow::Error) {
        let why = format!(
            "audio.mute_output is on, but the sound output cannot be muted: {e:#}. \
             Dictation goes on without muting it"
        );
        if self.mute_failing {
            log::debug!("{why}");
            return;
        }
        log::warn!("{why}");
        self.notifier
            .notify(Notice::warning("Sound output not muted", why));
        self.mute_failing = true;
    }

    fn mute_works(&mut self) {
        if self.mute_failing {
            log::info!("the sound output can be muted again");
            self.mute_failing = false;
        }
    }

    fn write_marker(&self, sink: &Sink) {
        if let Some(path) = &self.marker {
            if let Err(e) = write_atomic(path, marker_text(sink).as_bytes()) {
                log::warn!(
                    "cannot write {}; should diktat be killed while recording, \
                     unmute the sound output with `{}`: {e}",
                    path.display(),
                    sink.tool.unmute_command()
                );
            }
        }
    }

    fn remove_marker(&self) {
        if let Some(path) = &self.marker {
            match std::fs::remove_file(path) {
                Ok(()) => {}
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                Err(e) => log::warn!("cannot remove {}: {e}", path.display()),
            }
        }
    }
}

enum Request {
    Mute(u64),
    /// Restore, then run the function (which plays the tone of the end).
    Restore(u64, Box<dyn FnOnce() + Send>),
    /// Answer once everything asked before is done.
    Settle(Sender<()>),
}

/// Asks the thread that runs a [`Muter`] to mute and restore, in the order
/// asked. Never blocks.
#[derive(Clone)]
pub struct OutputMute {
    tx: Sender<Request>,
}

impl OutputMute {
    /// Start the thread. It first restores what the marker names.
    pub fn start<R: Runner + 'static>(mut muter: Muter<R>) -> Result<OutputMute> {
        let (tx, rx) = mpsc::channel();
        std::thread::Builder::new()
            .name("mute-output".into())
            .spawn(move || {
                muter.recover();
                for request in rx {
                    match request {
                        Request::Mute(recording) => muter.mute(recording),
                        Request::Restore(recording, then) => {
                            muter.restore(recording);
                            then();
                        }
                        Request::Settle(done) => {
                            let _ = done.send(());
                        }
                    }
                }
            })
            .context("cannot start the thread that mutes the sound output")?;
        Ok(OutputMute { tx })
    }

    /// Recording `recording` started; mute the sound output.
    pub fn mute(&self, recording: u64) {
        let _ = self.tx.send(Request::Mute(recording));
    }

    /// Recording `recording` ended: restore the sound output, then call
    /// `then` (at once, should the thread be gone).
    pub fn restore(&self, recording: u64, then: impl FnOnce() + Send + 'static) {
        if let Err(mpsc::SendError(Request::Restore(_, then))) =
            self.tx.send(Request::Restore(recording, Box::new(then)))
        {
            then();
        }
    }

    /// Wait at most `wait` until everything asked for so far is done; false
    /// when it is not.
    pub fn settle(&self, wait: Duration) -> bool {
        let (done, finished) = mpsc::channel();
        self.tx.send(Request::Settle(done)).is_ok() && finished.recv_timeout(wait).is_ok()
    }
}

#[cfg(test)]
pub(crate) mod fake {
    //! A sound server with one default sink that wpctl, pactl and amixer
    //! all see, as they print it.

    use std::sync::{Arc, Mutex};

    use super::*;

    #[derive(Debug)]
    pub struct Server {
        /// The tools that are installed.
        pub installed: Vec<Tool>,
        /// Installed tools that cannot reach the server.
        pub unreachable: Vec<Tool>,
        /// Tools that do not answer in time.
        pub hanging: Vec<Tool>,
        pub sink_id: u32,
        pub sink_name: String,
        pub muted: bool,
        /// Every command run, as `program arg ...`.
        pub calls: Vec<String>,
    }

    impl Default for Server {
        fn default() -> Self {
            Server {
                installed: Tool::ALL.to_vec(),
                unreachable: Vec::new(),
                hanging: Vec::new(),
                sink_id: 44,
                sink_name: "alsa_output.pci-0000_00_1f.3.analog-stereo".into(),
                muted: false,
                calls: Vec::new(),
            }
        }
    }

    impl Server {
        /// Another device became the default sink, unmuted.
        pub fn replace_sink(&mut self) {
            self.sink_id += 1;
            self.sink_name = format!("bluez_output.{}", self.sink_id);
            self.muted = false;
        }

        /// The commands run that change the mute state.
        pub fn switches(&self) -> Vec<&str> {
            self.calls
                .iter()
                .map(String::as_str)
                .filter(|c| c.contains("set"))
                .collect()
        }
    }

    #[derive(Debug, Clone, Default)]
    pub struct FakeRunner(pub Arc<Mutex<Server>>);

    impl FakeRunner {
        pub fn server(&self) -> std::sync::MutexGuard<'_, Server> {
            self.0.lock().unwrap()
        }
    }

    fn ok(stdout: impl Into<String>) -> Result<Output> {
        Ok(Output {
            success: true,
            stdout: stdout.into(),
            stderr: String::new(),
        })
    }

    fn error(stderr: &str) -> Result<Output> {
        Ok(Output {
            success: false,
            stdout: String::new(),
            stderr: format!("{stderr}\n"),
        })
    }

    impl Runner for FakeRunner {
        fn run(&mut self, program: &str, args: &[&str]) -> Result<Output> {
            let mut s = self.server();
            s.calls.push(command_line(program, args));
            let tool = Tool::from_program(program).expect("a mixer tool");
            if !s.installed.contains(&tool) {
                bail!("`{program}` is not installed");
            }
            if s.hanging.contains(&tool) {
                bail!("`{program}` did not answer within 2000 ms");
            }
            if s.unreachable.contains(&tool) {
                return match tool {
                    Tool::Wpctl => error("Could not connect to PipeWire"),
                    Tool::Pactl => error("Connection failure: Connection refused"),
                    Tool::Amixer => error("amixer: Mixer attach default error: Host is down"),
                };
            }
            let id = s.sink_id.to_string();
            let name = s.sink_name.clone();
            let flag = |v: &str| match v {
                "1" | "mute" => Some(true),
                "0" | "unmute" => Some(false),
                _ => None,
            };
            match (tool, args) {
                (Tool::Wpctl, ["inspect", node]) => {
                    if *node == "@DEFAULT_AUDIO_SINK@" || *node == id {
                        ok(format!(
                            "id {id}, type PipeWire:Interface:Node\n    \
                             audio.channels = \"2\"\n  * media.class = \"Audio/Sink\"\n  \
                             * node.description = \"Built-in Audio\"\n  \
                             * node.name = \"{name}\"\n  * object.serial = \"45\"\n"
                        ))
                    } else {
                        Ok(Output {
                            success: false,
                            stdout: format!("Object '{node}' not found\n"),
                            stderr: String::new(),
                        })
                    }
                }
                (Tool::Wpctl, ["get-volume", node]) if *node == id => ok(if s.muted {
                    "Volume: 0.40 [MUTED]\n"
                } else {
                    "Volume: 0.40\n"
                }),
                (Tool::Wpctl, ["get-volume", node]) => ok(format!("Node '{node}' not found\n")),
                (Tool::Wpctl, ["set-mute", node, value]) if *node == id => {
                    s.muted = flag(value).expect("0 or 1");
                    ok("")
                }
                (Tool::Wpctl, ["set-mute", node, _]) => {
                    error(&format!("Object '{node}' not found"))
                }
                (Tool::Pactl, ["get-default-sink"]) => ok(format!("{name}\n")),
                (Tool::Pactl, ["get-sink-mute", sink]) if *sink == name => {
                    ok(if s.muted { "Mute: yes\n" } else { "Mute: no\n" })
                }
                (Tool::Pactl, ["get-sink-mute", _]) => {
                    error("Failed to get sink information: No such entity")
                }
                (Tool::Pactl, ["set-sink-mute", sink, value]) if *sink == name => {
                    s.muted = flag(value).expect("0 or 1");
                    ok("")
                }
                (Tool::Pactl, ["set-sink-mute", _, _]) => error("Failure: No such entity"),
                (Tool::Amixer, ["get", "Master"]) => {
                    let switch = if s.muted { "off" } else { "on" };
                    ok(format!(
                        "Simple mixer control 'Master',0\n  \
                         Capabilities: pvolume pswitch pswitch-joined\n  \
                         Playback channels: Front Left - Front Right\n  \
                         Limits: Playback 0 - 65536\n  Mono:\n  \
                         Front Left: Playback 26214 [40%] [{switch}]\n  \
                         Front Right: Playback 26214 [40%] [{switch}]\n"
                    ))
                }
                (Tool::Amixer, ["-q", "set", "Master", value]) => {
                    s.muted = flag(value).expect("mute or unmute");
                    ok("")
                }
                _ => panic!("unexpected command {program} {args:?}"),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::fake::{FakeRunner, Server};
    use super::*;

    struct Rig {
        muter: Muter<FakeRunner>,
        runner: FakeRunner,
        notices: mpsc::Receiver<Notice>,
        marker: PathBuf,
        _dir: tempfile::TempDir,
    }

    fn rig_with(server: Server) -> Rig {
        let dir = tempfile::tempdir().unwrap();
        let marker = dir.path().join("run/diktat/muted");
        let runner = FakeRunner::default();
        *runner.server() = server;
        let (notifier, notices) = Notifier::channel();
        Rig {
            muter: Muter::new(runner.clone(), Some(marker.clone()), notifier),
            runner,
            notices,
            marker,
            _dir: dir,
        }
    }

    fn rig() -> Rig {
        rig_with(Server::default())
    }

    fn muted(t: &Rig) -> bool {
        t.runner.server().muted
    }

    fn notices(t: &Rig) -> Vec<Notice> {
        t.notices.try_iter().collect()
    }

    #[test]
    fn a_recording_mutes_the_default_sink_and_its_end_unmutes_it() {
        let mut t = rig();
        t.muter.mute(1);
        assert!(muted(&t));
        // The marker names the sink while it is muted, privately.
        let text = std::fs::read_to_string(&t.marker).unwrap();
        assert_eq!(
            text,
            "wpctl\n44\nalsa_output.pci-0000_00_1f.3.analog-stereo\n"
        );
        use std::os::unix::fs::PermissionsExt;
        let mode = std::fs::metadata(&t.marker).unwrap().permissions().mode();
        assert_eq!(mode & 0o777, 0o600);
        t.muter.restore(1);
        assert!(!muted(&t));
        assert!(!t.marker.exists());
        assert_eq!(
            t.runner.server().switches(),
            ["wpctl set-mute 44 1", "wpctl set-mute 44 0"]
        );
        assert!(notices(&t).is_empty());
    }

    #[test]
    fn a_sink_muted_before_the_recording_stays_muted() {
        let mut t = rig();
        t.runner.server().muted = true;
        t.muter.mute(1);
        assert!(!t.marker.exists());
        t.muter.restore(1);
        assert!(muted(&t));
        assert!(t.runner.server().switches().is_empty());
    }

    #[test]
    fn a_sink_unmuted_during_the_recording_is_left_as_it_is() {
        let mut t = rig();
        t.muter.mute(1);
        // The user unmutes it to listen to something: the restore leaves
        // it alone.
        t.runner.server().muted = false;
        t.runner.server().calls.clear();
        t.muter.restore(1);
        assert!(!muted(&t));
        assert!(t.runner.server().switches().is_empty());
        assert!(!t.marker.exists());
        // The next recording mutes it again.
        t.muter.mute(2);
        assert!(muted(&t));
    }

    #[test]
    fn a_default_sink_that_changed_during_the_recording_is_not_unmuted() {
        // A headset became the default sink, and the user muted it.
        let mut t = rig();
        t.muter.mute(1);
        t.runner.server().replace_sink();
        t.runner.server().muted = true;
        t.runner.server().calls.clear();
        t.muter.restore(1);
        assert!(muted(&t), "the headset the user muted stays muted");
        assert!(t.runner.server().switches().is_empty());
        assert!(!t.marker.exists());
    }

    #[test]
    fn a_mute_that_comes_after_the_end_of_its_recording_is_ignored() {
        // A tap shorter than the start tone: the stop arrives first.
        let mut t = rig();
        t.muter.restore(1);
        t.muter.mute(1);
        assert!(!muted(&t));
        assert!(t.runner.server().calls.is_empty());
        // The next recording mutes as usual.
        t.muter.mute(2);
        assert!(muted(&t));
    }

    #[test]
    fn the_tools_are_tried_in_order_and_the_one_that_works_is_kept() {
        let cases = [
            (vec![Tool::Pactl, Tool::Amixer], "pactl set-sink-mute"),
            (vec![Tool::Amixer], "amixer -q set Master"),
        ];
        for (installed, switch) in cases {
            let mut t = rig_with(Server {
                installed,
                ..Server::default()
            });
            t.muter.mute(1);
            assert!(muted(&t));
            t.muter.restore(1);
            assert!(!muted(&t));
            let server = t.runner.server();
            assert_eq!(server.switches().len(), 2, "{:?}", server.calls);
            assert!(server.switches().iter().all(|c| c.starts_with(switch)));
            drop(server);
            // The next recording starts with the tool that worked.
            t.runner.server().calls.clear();
            t.muter.mute(2);
            assert!(t.runner.server().calls[0].starts_with(switch.split(' ').next().unwrap()));
        }

        // wpctl is installed but cannot reach the server: pactl does it.
        let mut t = rig_with(Server {
            unreachable: vec![Tool::Wpctl],
            ..Server::default()
        });
        t.muter.mute(1);
        assert!(muted(&t));
        let calls = t.runner.server().calls.clone();
        assert_eq!(
            calls,
            [
                "wpctl inspect @DEFAULT_AUDIO_SINK@",
                "pactl get-default-sink",
                "pactl get-sink-mute alsa_output.pci-0000_00_1f.3.analog-stereo",
                "pactl set-sink-mute alsa_output.pci-0000_00_1f.3.analog-stereo 1",
            ]
        );
        assert!(notices(&t).is_empty());
    }

    #[test]
    fn without_a_working_tool_dictation_goes_on_with_one_warning() {
        let mut t = rig_with(Server {
            installed: vec![Tool::Pactl, Tool::Amixer],
            unreachable: vec![Tool::Pactl],
            hanging: vec![Tool::Amixer],
            ..Server::default()
        });
        for recording in 1..=3 {
            t.muter.mute(recording);
            t.muter.restore(recording);
        }
        assert!(!t.marker.exists());
        let shown = notices(&t);
        assert_eq!(shown.len(), 1, "{shown:?}");
        let notice = &shown[0];
        assert_eq!(notice.level, crate::notify::Level::Warning);
        assert_eq!(notice.summary, "Sound output not muted");
        for reason in [
            "`wpctl` is not installed",
            "Connection refused",
            "did not answer",
        ] {
            assert!(notice.body.contains(reason), "{reason}: {notice:?}");
        }
        assert!(notice.body.contains("audio.mute_output"), "{notice:?}");

        // Once a tool works again, a later failure is reported again.
        t.runner.server().hanging.clear();
        t.muter.mute(4);
        assert!(muted(&t));
        t.muter.restore(4);
        t.runner.server().unreachable = vec![Tool::Pactl, Tool::Amixer];
        t.muter.mute(5);
        assert_eq!(notices(&t).len(), 1);
    }

    #[test]
    fn a_failed_restore_is_reported_with_the_fix_and_tried_again() {
        let mut t = rig();
        t.muter.mute(1);
        t.runner.server().unreachable = vec![Tool::Wpctl];
        t.muter.restore(1);
        assert!(muted(&t));
        assert!(t.marker.exists(), "the marker stays for the next start");
        let shown = notices(&t);
        assert_eq!(shown.len(), 1, "{shown:?}");
        assert_eq!(shown[0].summary, "Sound output still muted");
        assert!(
            shown[0]
                .body
                .contains("wpctl set-mute @DEFAULT_AUDIO_SINK@ 0"),
            "{shown:?}"
        );
        // The next recording tries again before anything else, and mutes
        // nothing over a sink it could not restore.
        t.muter.mute(2);
        assert!(muted(&t));
        assert!(notices(&t).is_empty(), "reported once");
        t.runner.server().unreachable.clear();
        t.muter.restore(2);
        assert!(!muted(&t));
        assert!(!t.marker.exists());
    }

    #[test]
    fn a_marker_left_by_a_killed_daemon_is_restored_at_the_next_start() {
        let mut t = rig();
        t.muter.mute(1);
        assert!(muted(&t));
        // Killed: the muter is gone without a restore.
        let (notifier, _) = Notifier::channel();
        let mut next = Muter::new(t.runner.clone(), Some(t.marker.clone()), notifier);
        next.recover();
        assert!(!muted(&t));
        assert!(!t.marker.exists());

        // A sink that is gone since then is left alone: the headset that
        // is the default sink now, which the user muted, stays muted.
        t.muter = Muter::new(
            t.runner.clone(),
            Some(t.marker.clone()),
            Notifier::default(),
        );
        t.muter.mute(1);
        t.runner.server().replace_sink();
        t.runner.server().muted = true;
        let (notifier, _) = Notifier::channel();
        let mut next = Muter::new(t.runner.clone(), Some(t.marker.clone()), notifier);
        next.recover();
        assert!(muted(&t));
        assert!(!t.marker.exists());

        // No marker, or one that names no sink: nothing happens.
        let mut next = Muter::new(
            t.runner.clone(),
            Some(t.marker.clone()),
            Notifier::default(),
        );
        t.runner.server().calls.clear();
        next.recover();
        std::fs::write(&t.marker, "something else\n").unwrap();
        next.recover();
        assert!(t.runner.server().calls.is_empty());
        assert!(!t.marker.exists());
    }

    #[test]
    fn the_marker_names_the_tool_and_the_sink() {
        for tool in Tool::ALL {
            let sink = Sink {
                tool,
                id: "51".into(),
                name: "alsa_output.usb-headset".into(),
            };
            assert_eq!(parse_marker(&marker_text(&sink)), Some(sink));
        }
        for text in ["", "wpctl\n", "pw-cli\n51\nname\n", "wpctl\n\nname\n"] {
            assert_eq!(parse_marker(text), None, "{text:?}");
        }
    }

    #[test]
    fn wpctl_describes_the_node_by_id_and_name() {
        let inspect = "id 44, type PipeWire:Interface:Node\n    audio.channels = \"2\"\n  \
                       * node.description = \"diktat_out Audio/Sink sink\"\n    \
                       node.driver = \"true\"\n  * node.name = \"diktat_out\"\n";
        assert_eq!(
            wpctl_node(inspect),
            Some(("44".to_string(), "diktat_out".to_string()))
        );
        assert_eq!(wpctl_node("Object '9999' not found\n"), None);
        assert_eq!(wpctl_node("id 44, type PipeWire:Interface:Node\n"), None);
    }

    #[test]
    fn the_mute_thread_works_in_order_and_plays_the_tone_after_the_restore() {
        let runner = FakeRunner::default();
        let mute =
            OutputMute::start(Muter::new(runner.clone(), None, Notifier::default())).unwrap();
        mute.mute(1);
        let (tx, rx) = mpsc::channel();
        let server = runner.clone();
        mute.restore(1, move || {
            // The sink is unmuted when the stop tone plays.
            tx.send(server.server().muted).unwrap();
        });
        assert!(mute.settle(Duration::from_secs(5)));
        assert_eq!(rx.try_recv(), Ok(false));
        assert_eq!(
            runner.server().switches(),
            ["wpctl set-mute 44 1", "wpctl set-mute 44 0"]
        );
    }

    #[test]
    fn real_tools_are_run_with_a_timeout_in_the_c_locale() {
        let mut runner = SystemRunner {
            timeout: Duration::from_millis(300),
        };
        let output = runner
            .run("sh", &["-c", "echo \"$LC_ALL\"; echo oops >&2; exit 3"])
            .unwrap();
        assert_eq!(
            output,
            Output {
                success: false,
                stdout: "C\n".into(),
                stderr: "oops\n".into()
            }
        );
        let started = Instant::now();
        let err = runner.run("sleep", &["5"]).unwrap_err();
        assert!(
            err.to_string().contains("did not answer within 300 ms"),
            "{err}"
        );
        assert!(started.elapsed() < Duration::from_secs(2));
        let err = runner.run("diktat-no-such-tool", &[]).unwrap_err();
        assert_eq!(err.to_string(), "`diktat-no-such-tool` is not installed");
    }
}
