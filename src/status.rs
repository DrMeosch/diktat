//! The daemon's state for status bars such as dwmblocks.
//!
//! The file `status.file` holds the icon of the current state, one line, and
//! after every change of it the bar's process gets a real-time signal, on
//! which dwmblocks runs the block's command (`cat` of the file) again.
//! [`Indicator`] decides what is shown and when that changes; [`StatusBar`]
//! writes the file and sends the signal.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use crate::config::{StatusConfig, StatusIcons};

/// What the daemon does, as the bar shows it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum State {
    Idle,
    /// A stopped recording is transcribed, post-processed or typed, or
    /// waits for that.
    Transcribing,
    /// A recording goes on, whatever waits to be transcribed.
    Recording,
}

/// The text the bar shows: the icon of the state, or for `error_secs` after
/// an error the error icon. A recording that goes on shows its own icon
/// even then: the low tone of the error also means "cancelled", and the
/// bar must not suggest that the recording was.
#[derive(Debug)]
pub struct Indicator {
    icons: StatusIcons,
    error_for: Duration,
    error_until: Option<Instant>,
    /// The text last shown; `None` before the first.
    shown: Option<String>,
}

impl Indicator {
    pub fn new(config: &StatusConfig) -> Indicator {
        Indicator {
            icons: config.icons.clone(),
            error_for: Duration::from_secs(config.error_secs),
            error_until: None,
            shown: None,
        }
    }

    /// Something failed (the error tone plays).
    pub fn error(&mut self, now: Instant) {
        self.error_until = now.checked_add(self.error_for);
    }

    /// The text for `state` at `now`, if it differs from the one shown.
    pub fn update(&mut self, state: State, now: Instant) -> Option<&str> {
        let error = self.error_until.is_some_and(|until| now < until);
        if !error {
            self.error_until = None;
        }
        let text = match state {
            State::Recording => &self.icons.recording,
            _ if error => &self.icons.error,
            State::Transcribing => &self.icons.transcribing,
            State::Idle => &self.icons.idle,
        };
        if self.shown.as_ref() == Some(text) {
            return None;
        }
        self.shown = Some(text.clone());
        self.shown.as_deref()
    }

    pub fn shown(&self) -> Option<&str> {
        self.shown.as_deref()
    }
}

/// Publishes what the [`Indicator`] decides: writes the status file and
/// signals the bar. Failures are logged once and never stop dictation. The
/// file is removed when the bar is dropped, at the daemon's stop.
#[derive(Debug)]
pub struct StatusBar {
    indicator: Indicator,
    file: Option<PathBuf>,
    signal: Option<Signal>,
    /// Whether the last write / signal failed, so a failure is logged once.
    write_failed: bool,
    signal_failed: bool,
}

impl StatusBar {
    /// The bar `config` describes, writing to `file`.
    pub fn new(config: &StatusConfig, file: &Path) -> StatusBar {
        let mut bar = StatusBar::silent(config);
        if config.enabled {
            bar.file = Some(file.to_path_buf());
            bar.signal = config.signal.map(|n| Signal {
                number: rt_signal(n),
                process: config.signal_process.clone(),
            });
        }
        bar
    }

    /// Tracks the state without writing or signalling anything.
    pub fn silent(config: &StatusConfig) -> StatusBar {
        StatusBar {
            indicator: Indicator::new(config),
            file: None,
            signal: None,
            write_failed: false,
            signal_failed: false,
        }
    }

    /// Something failed: show the error icon for a while.
    pub fn error(&mut self, now: Instant) {
        self.indicator.error(now);
    }

    /// Show `state`; writes and signals only when the text changes.
    pub fn show(&mut self, state: State, now: Instant) {
        let Some(text) = self.indicator.update(state, now) else {
            return;
        };
        let Some(file) = &self.file else {
            return;
        };
        // An empty text is an empty file, so the bar shows nothing.
        let line = if text.is_empty() {
            String::new()
        } else {
            format!("{text}\n")
        };
        let written = write_atomic(file, line.as_bytes())
            .map_err(|e| format!("cannot write the status file {}: {e}", file.display()));
        self.after_write(written);
        self.notify();
    }

    /// The text shown last.
    pub fn shown(&self) -> Option<&str> {
        self.indicator.shown()
    }

    fn after_write(&mut self, result: Result<(), String>) {
        match result {
            Ok(()) => self.write_failed = false,
            Err(e) if self.write_failed => log::debug!("{e}"),
            Err(e) => {
                log::warn!("{e}");
                self.write_failed = true;
            }
        }
    }

    fn notify(&mut self) {
        let Some(signal) = &self.signal else {
            return;
        };
        match signal.send() {
            Ok(count) => {
                log::debug!(
                    "status bar: signalled {count} {} process(es)",
                    signal.process
                );
                self.signal_failed = false;
            }
            Err(e) if self.signal_failed => log::debug!("cannot signal the status bar: {e}"),
            Err(e) => {
                log::warn!("cannot signal the status bar: {e}");
                self.signal_failed = true;
            }
        }
    }
}

impl Drop for StatusBar {
    /// The daemon stops: nothing of its state remains in the bar.
    fn drop(&mut self) {
        let Some(file) = &self.file else {
            return;
        };
        match std::fs::remove_file(file) {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => log::warn!("cannot remove the status file {}: {e}", file.display()),
        }
        self.notify();
    }
}

/// Replace `path` with `contents`, so that a reader sees the old or the new
/// content, never a part. A missing directory is created private (mode
/// 0700), the file is 0600.
pub(crate) fn write_atomic(path: &Path, contents: &[u8]) -> std::io::Result<()> {
    use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt};
    let (Some(dir), Some(name)) = (path.parent(), path.file_name()) else {
        return Err(std::io::Error::other("not a file path"));
    };
    std::fs::DirBuilder::new()
        .recursive(true)
        .mode(0o700)
        .create(dir)?;
    let mut temporary = std::ffi::OsString::from(".");
    temporary.push(name);
    temporary.push(".tmp");
    let temporary = dir.join(temporary);
    // Left over from a crash: a new file gets the mode below, an old one
    // would keep its own.
    let _ = std::fs::remove_file(&temporary);
    let written = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(&temporary)
        .and_then(|mut file| file.write_all(contents))
        .and_then(|()| std::fs::rename(&temporary, path));
    if written.is_err() {
        let _ = std::fs::remove_file(&temporary);
    }
    written
}

/// The largest `n` of `SIGRTMIN+n`.
pub fn max_signal() -> u32 {
    u32::try_from(libc::SIGRTMAX() - libc::SIGRTMIN()).unwrap_or(0)
}

/// The signal number of `SIGRTMIN+n`, `n` at most [`max_signal`].
fn rt_signal(n: u32) -> i32 {
    libc::SIGRTMIN() + n.min(max_signal()) as i32
}

/// A real-time signal for every process of this user with a given name.
#[derive(Debug)]
struct Signal {
    number: i32,
    process: String,
}

impl Signal {
    /// Send the signal; how many processes got it.
    fn send(&self) -> std::io::Result<usize> {
        let mut sent = 0;
        for pid in processes_named(&self.process)? {
            // SAFETY: kill(2) takes plain integers and touches no memory of
            // this process.
            if unsafe { libc::kill(pid, self.number) } == 0 {
                sent += 1;
            } else {
                // Typically the process ended since the scan.
                let e = std::io::Error::last_os_error();
                log::debug!("status bar: cannot signal process {pid}: {e}");
            }
        }
        Ok(sent)
    }
}

/// The processes of this user (by effective user id) whose name
/// (`/proc/PID/comm`) is `name`.
fn processes_named(name: &str) -> std::io::Result<Vec<i32>> {
    use std::os::unix::fs::MetadataExt;
    let uid = rustix::process::geteuid().as_raw();
    let mut found = Vec::new();
    for entry in std::fs::read_dir("/proc")? {
        let Ok(entry) = entry else { continue };
        let Some(pid) = entry
            .file_name()
            .to_str()
            .and_then(|s| s.parse::<i32>().ok())
        else {
            continue;
        };
        // Processes end at any time; one that did is skipped.
        if !entry.metadata().is_ok_and(|m| m.uid() == uid) {
            continue;
        }
        let Ok(comm) = std::fs::read_to_string(entry.path().join("comm")) else {
            continue;
        };
        if comm.strip_suffix('\n').unwrap_or(&comm) == name {
            found.push(pid);
        }
    }
    Ok(found)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{BufRead, BufReader};
    use std::os::unix::fs::PermissionsExt;
    use std::sync::mpsc;

    fn config() -> StatusConfig {
        StatusConfig {
            icons: StatusIcons {
                recording: "REC".into(),
                transcribing: "BUSY".into(),
                error: "ERR".into(),
                idle: "IDLE".into(),
            },
            error_secs: 3,
            ..StatusConfig::default()
        }
    }

    fn secs(n: f32) -> Duration {
        Duration::from_secs_f32(n)
    }

    #[test]
    fn recording_beats_transcribing_beats_idle_and_only_changes_count() {
        use State::*;
        let mut i = Indicator::new(&config());
        let t = Instant::now();
        assert_eq!(i.shown(), None);
        // The first state is always shown, even idle.
        assert_eq!(i.update(Idle, t), Some("IDLE"));
        assert_eq!(i.update(Idle, t), None);
        // A recording starts, chunks are decoded while it goes on.
        assert_eq!(i.update(Recording, t), Some("REC"));
        assert_eq!(i.update(Recording, t + secs(1.0)), None);
        // Stopped: it is transcribed (post-processed, typed).
        assert_eq!(i.update(Transcribing, t + secs(2.0)), Some("BUSY"));
        // A second recording while the first is still transcribed.
        assert_eq!(i.update(Recording, t + secs(3.0)), Some("REC"));
        // The first is done, the second goes on: no change.
        assert_eq!(i.update(Recording, t + secs(4.0)), None);
        // The second stops and is queued.
        assert_eq!(i.update(Transcribing, t + secs(5.0)), Some("BUSY"));
        assert_eq!(i.update(Transcribing, t + secs(6.0)), None);
        assert_eq!(i.update(Idle, t + secs(7.0)), Some("IDLE"));
        assert_eq!(i.shown(), Some("IDLE"));
    }

    #[test]
    fn an_error_shows_for_its_time_then_the_current_state() {
        use State::*;
        let mut i = Indicator::new(&config());
        let t = Instant::now();
        i.update(Transcribing, t);
        i.error(t + secs(1.0));
        assert_eq!(i.update(Idle, t + secs(1.0)), Some("ERR"));
        assert_eq!(i.update(Idle, t + secs(2.0)), None);
        // Another job waits meanwhile: the error still shows.
        assert_eq!(i.update(Transcribing, t + secs(2.5)), None);
        assert_eq!(i.update(Transcribing, t + secs(4.0)), Some("BUSY"));
        assert_eq!(i.update(Idle, t + secs(5.0)), Some("IDLE"));

        // An error while recording: the recording shows, the error after
        // its stop for the rest of its time.
        i.update(Recording, t + secs(10.0));
        i.error(t + secs(10.0));
        assert_eq!(i.update(Recording, t + secs(11.0)), None);
        assert_eq!(i.update(Transcribing, t + secs(12.0)), Some("ERR"));
        assert_eq!(i.update(Transcribing, t + secs(13.0)), Some("BUSY"));
    }

    #[test]
    fn a_new_error_restarts_the_time_and_no_time_means_no_error_icon() {
        use State::*;
        let mut i = Indicator::new(&config());
        let t = Instant::now();
        i.error(t);
        assert_eq!(i.update(Idle, t), Some("ERR"));
        i.error(t + secs(2.0));
        assert_eq!(i.update(Idle, t + secs(4.0)), None);
        assert_eq!(i.update(Idle, t + secs(5.0)), Some("IDLE"));

        let mut i = Indicator::new(&StatusConfig {
            error_secs: 0,
            ..config()
        });
        i.update(Idle, t);
        i.error(t);
        assert_eq!(i.update(Idle, t), None);
    }

    #[test]
    fn equal_icons_are_one_text() {
        // An idle icon equal to another state's: no change, no write.
        let mut c = config();
        c.icons.transcribing = c.icons.idle.clone();
        let mut i = Indicator::new(&c);
        let t = Instant::now();
        assert_eq!(i.update(State::Transcribing, t), Some("IDLE"));
        assert_eq!(i.update(State::Idle, t), None);
    }

    fn mode(path: &Path) -> u32 {
        std::fs::metadata(path).unwrap().permissions().mode() & 0o777
    }

    #[test]
    fn the_file_is_replaced_whole_and_private() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("run/diktat/status");
        write_atomic(&file, b"REC\n").unwrap();
        assert_eq!(std::fs::read_to_string(&file).unwrap(), "REC\n");
        assert_eq!(mode(&file), 0o600);
        assert_eq!(mode(file.parent().unwrap()), 0o700);
        assert_eq!(mode(&dir.path().join("run")), 0o700);
        write_atomic(&file, b"").unwrap();
        assert_eq!(std::fs::read(&file).unwrap(), b"");
        // A stale file of another mode is replaced, not rewritten in place;
        // so is a temporary file left by a crash.
        std::fs::set_permissions(&file, std::fs::Permissions::from_mode(0o644)).unwrap();
        let leftover = file.with_file_name(".status.tmp");
        std::fs::write(&leftover, "garbage that is longer").unwrap();
        std::fs::set_permissions(&leftover, std::fs::Permissions::from_mode(0o644)).unwrap();
        write_atomic(&file, b"BUSY\n").unwrap();
        assert_eq!(std::fs::read_to_string(&file).unwrap(), "BUSY\n");
        assert_eq!(mode(&file), 0o600);
        let names: Vec<_> = std::fs::read_dir(file.parent().unwrap())
            .unwrap()
            .map(|e| e.unwrap().file_name())
            .collect();
        assert_eq!(names, ["status"], "nothing else is left in the directory");
    }

    #[test]
    fn the_bar_writes_changes_and_removes_its_file_when_dropped() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("status");
        std::fs::write(&file, "REC\n").unwrap();
        let config = StatusConfig {
            signal: None,
            ..config()
        };
        let mut bar = StatusBar::new(&config, &file);
        let t = Instant::now();
        // The start overwrites what a crashed daemon left.
        bar.show(State::Idle, t);
        assert_eq!(std::fs::read_to_string(&file).unwrap(), "IDLE\n");
        bar.show(State::Recording, t);
        assert_eq!(std::fs::read_to_string(&file).unwrap(), "REC\n");
        drop(bar);
        assert!(!file.exists());

        // An empty icon: an empty file, so the bar shows nothing.
        let mut c = config.clone();
        c.icons.idle = String::new();
        let mut bar = StatusBar::new(&c, &file);
        bar.show(State::Idle, t);
        assert_eq!(std::fs::read(&file).unwrap(), b"");
        drop(bar);

        // Switched off: nothing is written or removed.
        std::fs::write(&file, "old\n").unwrap();
        let mut bar = StatusBar::new(
            &StatusConfig {
                enabled: false,
                ..config
            },
            &file,
        );
        bar.show(State::Recording, t);
        assert_eq!(bar.shown(), Some("REC"));
        drop(bar);
        assert_eq!(std::fs::read_to_string(&file).unwrap(), "old\n");
    }

    #[test]
    fn a_file_that_cannot_be_written_does_not_stop_the_bar() {
        let dir = tempfile::tempdir().unwrap();
        // A file where the directory should be.
        let blocker = dir.path().join("diktat");
        std::fs::write(&blocker, "").unwrap();
        let config = StatusConfig {
            signal: None,
            ..config()
        };
        let mut bar = StatusBar::new(&config, &blocker.join("status"));
        let t = Instant::now();
        bar.show(State::Recording, t);
        assert!(bar.write_failed);
        bar.show(State::Idle, t);
        assert_eq!(bar.shown(), Some("IDLE"));
    }

    #[test]
    fn only_processes_of_that_name_are_found() {
        let comm = std::fs::read_to_string("/proc/self/comm").unwrap();
        let own = comm.trim_end_matches('\n');
        let pid = std::process::id() as i32;
        assert!(processes_named(own).unwrap().contains(&pid));
        let other = format!("{own}x");
        assert!(!processes_named(&other).unwrap().contains(&pid));
    }

    /// Set by [`signals_reach_the_bar_once_per_change`] for the process it
    /// starts: the signal that process counts.
    const RECEIVER: &str = "DIKTAT_TEST_SIGNAL_RECEIVER";

    /// Not a test on its own: run with [`RECEIVER`] set, it is the bar of
    /// [`signals_reach_the_bar_once_per_change`]. It prints `ready`, then
    /// `count N` whenever the number of signals received changes.
    #[test]
    fn signal_receiver() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        static COUNT: AtomicUsize = AtomicUsize::new(0);
        let Some(signal) = std::env::var(RECEIVER).ok() else {
            return;
        };
        let signal: i32 = signal.parse().unwrap();
        // SAFETY: the handler only increments an atomic, which is
        // async-signal-safe.
        unsafe {
            signal_hook::low_level::register(signal, || {
                COUNT.fetch_add(1, Ordering::SeqCst);
            })
        }
        .unwrap();
        println!("ready");
        let mut printed = 0;
        loop {
            let count = COUNT.load(Ordering::SeqCst);
            if count != printed {
                printed = count;
                println!("count {count}");
            }
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    struct Receiver {
        child: std::process::Child,
        lines: mpsc::Receiver<String>,
    }

    impl Receiver {
        /// The next line of the receiver, if one comes within `wait`.
        fn line(&self, wait: Duration) -> Option<String> {
            self.lines.recv_timeout(wait).ok()
        }
    }

    impl Drop for Receiver {
        fn drop(&mut self) {
            let _ = self.child.kill();
            let _ = self.child.wait();
        }
    }

    /// Start this test binary under the name `name` as a process that
    /// counts `signal`.
    fn receiver(dir: &Path, name: &str, signal: i32) -> Receiver {
        // The kernel names a process after the file it runs.
        let program = dir.join(name);
        std::os::unix::fs::symlink(std::env::current_exe().unwrap(), &program).unwrap();
        let mut child = std::process::Command::new(&program)
            .args(["--exact", "status::tests::signal_receiver", "--nocapture"])
            .env(RECEIVER, signal.to_string())
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::piped())
            .spawn()
            .unwrap();
        let stdout = child.stdout.take().unwrap();
        let (tx, lines) = mpsc::channel();
        std::thread::spawn(move || {
            for line in BufReader::new(stdout).lines() {
                let Ok(line) = line else { break };
                if (line == "ready" || line.starts_with("count ")) && tx.send(line).is_err() {
                    break;
                }
            }
        });
        let receiver = Receiver { child, lines };
        assert_eq!(
            receiver.line(Duration::from_secs(30)).as_deref(),
            Some("ready")
        );
        receiver
    }

    #[test]
    fn signals_reach_the_bar_once_per_change() {
        let dir = tempfile::tempdir().unwrap();
        // Unique, and within the 15 bytes the kernel keeps of a name.
        let name = format!("dkt-bar-{}", std::process::id() % 1_000_000);
        let n = 7;
        let bar = receiver(dir.path(), &name, rt_signal(n));
        // Another process of a name that only starts the same gets nothing.
        let longer = format!("{name}x");
        let other = receiver(dir.path(), &longer, rt_signal(n));

        let config = StatusConfig {
            signal: Some(n),
            signal_process: name,
            ..config()
        };
        let file = dir.path().join("status");
        let mut status = StatusBar::new(&config, &file);
        let t = Instant::now();
        let quiet = Duration::from_millis(300);
        let changes = [
            State::Idle,
            State::Recording,
            State::Recording,
            State::Transcribing,
            State::Recording,
            State::Transcribing,
            State::Transcribing,
            State::Idle,
            State::Idle,
        ];
        let mut expected = 0;
        let mut previous = None;
        for state in changes {
            status.show(state, t);
            if previous != Some(state) {
                expected += 1;
                assert_eq!(
                    bar.line(Duration::from_secs(10)),
                    Some(format!("count {expected}")),
                    "{state:?}"
                );
            }
            // No second signal for the same change, none without one.
            assert_eq!(bar.line(quiet), None, "after {state:?}");
            previous = Some(state);
        }
        // The stop removes the file and tells the bar.
        drop(status);
        assert!(!file.exists());
        assert_eq!(
            bar.line(Duration::from_secs(10)),
            Some(format!("count {}", expected + 1))
        );
        assert_eq!(bar.line(quiet), None);
        assert_eq!(other.line(quiet), None);
    }
}
