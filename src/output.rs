//! Delivering text to the focused X11 window: clipboard paste, simulated
//! typing (`xdotool`), an external script, or stdout.
//!
//! Process spawning, the clipboard and sleeping sit behind small traits so the
//! exact sequence of actions is unit-tested without an X server.

use std::io::{Read, Write};
use std::os::unix::process::CommandExt;
use std::process::{Child, Command, Stdio};
use std::sync::{mpsc, Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

use anyhow::{anyhow, bail, Context, Result};

use crate::config::{AutoSubmit, ClipboardHandling, OutputConfig, OutputMethod};
use crate::pipeline::TextSink;

pub trait CommandRunner {
    /// Run a program to completion, optionally feeding `stdin`.
    fn run(&mut self, program: &str, args: &[String], stdin: Option<&str>) -> Result<()>;
    /// Run the user's script with `input` on its stdin. After `timeout`
    /// (`None` = no limit) it is killed with everything it started.
    fn run_script(
        &mut self,
        program: &str,
        args: &[String],
        input: &str,
        timeout: Option<Duration>,
    ) -> Result<()>;
}

pub trait ClipboardAccess {
    /// Current clipboard text, if the clipboard holds text.
    fn get(&mut self) -> Option<String>;
    /// Whether the clipboard holds a secret its owner asked clipboard
    /// history tools not to keep (a password from a password manager).
    fn holds_secret(&mut self) -> bool;
    fn set(&mut self, text: &str) -> Result<()>;
    /// Like `set`, marked so that clipboard history tools do not keep it.
    fn set_transient(&mut self, text: &str) -> Result<()>;
    /// Empty the clipboard.
    fn clear(&mut self) -> Result<()>;
    /// X11 PRIMARY selection (what Shift+Insert pastes in many terminals).
    fn set_primary(&mut self, text: &str) -> Result<()>;
    /// Empty the PRIMARY selection.
    fn clear_primary(&mut self) -> Result<()>;
}

/// Runs real programs.
#[derive(Debug, Default)]
pub struct SystemRunner;

impl CommandRunner for SystemRunner {
    fn run(&mut self, program: &str, args: &[String], stdin: Option<&str>) -> Result<()> {
        let mut child = Command::new(program)
            .args(args)
            .stdin(if stdin.is_some() {
                Stdio::piped()
            } else {
                Stdio::null()
            })
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| {
                if e.kind() == std::io::ErrorKind::NotFound {
                    anyhow!("`{program}` was not found; is it installed and on PATH?")
                } else {
                    anyhow!("cannot run `{program}`: {e}")
                }
            })?;
        if let (Some(text), Some(mut pipe)) = (stdin, child.stdin.take()) {
            // A script may exit without reading its input; that is not an error.
            let _ = pipe.write_all(text.as_bytes());
        }
        let out = child
            .wait_with_output()
            .with_context(|| format!("waiting for `{program}`"))?;
        if !out.status.success() {
            let stderr = String::from_utf8_lossy(&out.stderr);
            bail!(
                "`{program}` failed ({}): {}",
                out.status,
                stderr.trim().lines().last().unwrap_or("no error output")
            );
        }
        Ok(())
    }

    fn run_script(
        &mut self,
        program: &str,
        args: &[String],
        input: &str,
        timeout: Option<Duration>,
    ) -> Result<()> {
        let mut child = Command::new(program)
            .args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .process_group(0)
            .spawn()
            .map_err(|e| match e.kind() {
                std::io::ErrorKind::NotFound => {
                    anyhow!("`{program}` was not found; is it installed and on PATH?")
                }
                _ => anyhow!("cannot run `{program}`: {e}"),
            })?;
        let mut stdin = child.stdin.take().expect("stdin is piped");
        let input = input.to_string();
        // On a thread of its own: a script that does not read must not block
        // diktat. It may also exit without reading; that is not an error.
        let writer = std::thread::Builder::new()
            .name("script-input".into())
            .spawn(move || {
                let _ = stdin.write_all(input.as_bytes());
            });
        if let Err(e) = writer {
            kill_script(&mut child);
            bail!("cannot start a thread for `{program}`: {e}");
        }
        // Only the end of what it prints is kept, for the error message.
        let mut stderr = child.stderr.take().expect("stderr is piped");
        let printed = Arc::new(Mutex::new(Vec::new()));
        let (tail, (done, read_all)) = (printed.clone(), mpsc::channel::<()>());
        let reader = std::thread::Builder::new()
            .name("script-errors".into())
            .spawn(move || {
                let _done = done;
                let mut buf = [0u8; 4096];
                while let Ok(n @ 1..) = stderr.read(&mut buf) {
                    let mut tail = tail.lock().unwrap_or_else(PoisonError::into_inner);
                    tail.extend_from_slice(&buf[..n]);
                    let excess = tail.len().saturating_sub(MAX_SCRIPT_ERROR);
                    tail.drain(..excess);
                }
            });
        if let Err(e) = reader {
            kill_script(&mut child);
            bail!("cannot start a thread for `{program}`: {e}");
        }
        let started = Instant::now();
        loop {
            if let Some(status) = child
                .try_wait()
                .with_context(|| format!("waiting for `{program}`"))?
            {
                if status.success() {
                    return Ok(());
                }
                // A process it left running may hold stderr open; that one is
                // not waited for.
                let _ = read_all.recv_timeout(Duration::from_millis(200));
                let printed = printed.lock().unwrap_or_else(PoisonError::into_inner);
                let printed = String::from_utf8_lossy(&printed);
                bail!(
                    "`{program}` failed ({status}): {}",
                    printed.trim().lines().last().unwrap_or("no error output")
                );
            }
            if let Some(limit) = timeout.filter(|limit| started.elapsed() >= *limit) {
                kill_script(&mut child);
                bail!(
                    "`{program}` did not finish within {} ms and was killed \
                     (output.script_timeout_ms)",
                    limit.as_millis()
                );
            }
            std::thread::sleep(Duration::from_millis(10));
        }
    }
}

/// How many bytes of the end of a script's stderr are kept.
const MAX_SCRIPT_ERROR: usize = 8 * 1024;

/// Kill a script started as the leader of its own process group, with
/// everything in that group, and reap it.
fn kill_script(child: &mut Child) {
    // SAFETY: kill(2) with a negative pid signals a process group; it touches
    // no memory of this process. The child is not reaped yet, so its id
    // cannot have been reused.
    unsafe {
        libc::kill(-(child.id() as libc::pid_t), libc::SIGKILL);
    }
    let _ = child.wait();
}

/// X11 clipboard via arboard, opened on first use and kept open so the
/// daemon keeps serving the selection it owns.
#[derive(Default)]
pub struct X11Clipboard {
    inner: Option<arboard::Clipboard>,
}

impl X11Clipboard {
    fn open(&mut self) -> Result<&mut arboard::Clipboard> {
        if self.inner.is_none() {
            let clipboard = arboard::Clipboard::new().map_err(|e| {
                anyhow!("cannot open the X11 clipboard ({e}); is DISPLAY set for this process?")
            })?;
            self.inner = Some(clipboard);
        }
        Ok(self.inner.as_mut().expect("just set"))
    }
}

impl ClipboardAccess for X11Clipboard {
    fn get(&mut self) -> Option<String> {
        self.open().ok()?.get_text().ok()
    }

    fn holds_secret(&mut self) -> bool {
        clipboard_holds_secret(None).unwrap_or_else(|e| {
            // Unknown content is treated as secret: it is neither read nor
            // put back.
            log::debug!("cannot ask the clipboard owner what it holds: {e:#}");
            true
        })
    }

    fn clear(&mut self) -> Result<()> {
        self.open()?
            .clear()
            .map_err(|e| anyhow!("cannot clear the clipboard: {e}"))
    }

    fn set(&mut self, text: &str) -> Result<()> {
        self.open()?
            .set_text(text.to_string())
            .map_err(|e| anyhow!("cannot set the clipboard: {e}"))
    }

    fn set_primary(&mut self, text: &str) -> Result<()> {
        use arboard::{LinuxClipboardKind, SetExtLinux};
        self.open()?
            .set()
            .clipboard(LinuxClipboardKind::Primary)
            .exclude_from_history()
            .text(text.to_string())
            .map_err(|e| anyhow!("cannot set the PRIMARY selection: {e}"))
    }

    fn set_transient(&mut self, text: &str) -> Result<()> {
        use arboard::SetExtLinux;
        self.open()?
            .set()
            .exclude_from_history()
            .text(text.to_string())
            .map_err(|e| anyhow!("cannot set the clipboard: {e}"))
    }

    fn clear_primary(&mut self) -> Result<()> {
        use arboard::{ClearExtLinux, LinuxClipboardKind};
        self.open()?
            .clear_with()
            .clipboard(LinuxClipboardKind::Primary)
            .map_err(|e| anyhow!("cannot clear the PRIMARY selection: {e}"))
    }
}

/// The mark password managers add to what they copy (as an extra clipboard
/// format), so that clipboard history tools do not keep it.
pub const SECRET_HINT: &str = "x-kde-passwordManagerHint";

/// Whether the owner of the X11 clipboard offers it with [`SECRET_HINT`].
/// `display` is as for `XOpenDisplay`; `None` means `$DISPLAY`. An empty
/// clipboard, or an owner that does not list its formats, holds no secret.
pub fn clipboard_holds_secret(display: Option<&str>) -> Result<bool> {
    use x11rb::connection::Connection;
    use x11rb::protocol::xproto::{AtomEnum, ConnectionExt as _, CreateWindowAux, WindowClass};
    use x11rb::protocol::Event;

    let (conn, screen) = x11rb::connect(display).context("cannot connect to the X server")?;
    let atom =
        |name: &str| -> Result<u32> { Ok(conn.intern_atom(false, name.as_bytes())?.reply()?.atom) };
    let clipboard = atom("CLIPBOARD")?;
    if conn.get_selection_owner(clipboard)?.reply()?.owner == x11rb::NONE {
        return Ok(false);
    }
    let (targets, hint, property) = (
        atom("TARGETS")?,
        atom(SECRET_HINT)?,
        atom("DIKTAT_TARGETS")?,
    );
    let window = conn.generate_id()?;
    let root = conn.setup().roots[screen].root;
    conn.create_window(
        0,
        window,
        root,
        0,
        0,
        1,
        1,
        0,
        WindowClass::INPUT_ONLY,
        0,
        &CreateWindowAux::new(),
    )?;
    conn.convert_selection(window, clipboard, targets, property, x11rb::CURRENT_TIME)?;
    conn.flush()?;
    let deadline = std::time::Instant::now() + Duration::from_millis(500);
    loop {
        match conn.poll_for_event()? {
            Some(Event::SelectionNotify(e)) if e.requestor == window => {
                if e.property == x11rb::NONE {
                    return Ok(false);
                }
                let reply = conn
                    .get_property(true, window, property, AtomEnum::ATOM, 0, 4096)?
                    .reply()?;
                return Ok(reply
                    .value32()
                    .is_some_and(|mut atoms| atoms.any(|a| a == hint)));
            }
            Some(_) => {}
            None if std::time::Instant::now() >= deadline => {
                bail!("the clipboard owner did not list its formats in time")
            }
            None => std::thread::sleep(Duration::from_millis(5)),
        }
    }
}

/// Delivers text according to a profile's `output` settings.
pub struct DesktopSink<R, C> {
    pub runner: R,
    pub clipboard: C,
    pub sleep: Box<dyn FnMut(Duration) + Send>,
}

impl DesktopSink<SystemRunner, X11Clipboard> {
    pub fn system() -> Self {
        DesktopSink {
            runner: SystemRunner,
            clipboard: X11Clipboard::default(),
            sleep: Box::new(std::thread::sleep),
        }
    }
}

impl<R: CommandRunner, C: ClipboardAccess> DesktopSink<R, C> {
    fn xdotool_key(&mut self, keys: &str, cfg: &OutputConfig) -> Result<()> {
        let mut args = vec!["key".to_string()];
        if cfg.clear_modifiers {
            args.push("--clearmodifiers".to_string());
        }
        args.push(keys.to_string());
        self.runner.run("xdotool", &args, None)
    }

    fn xdotool_type(&mut self, text: &str, cfg: &OutputConfig) -> Result<()> {
        let mut args = vec!["type".to_string()];
        if cfg.clear_modifiers {
            args.push("--clearmodifiers".to_string());
        }
        args.extend([
            "--delay".to_string(),
            cfg.type_delay_ms.to_string(),
            "--file".to_string(),
            "-".to_string(),
        ]);
        self.runner.run("xdotool", &args, Some(text))
    }

    fn paste(&mut self, text: &str, keys: &str, cfg: &OutputConfig) -> Result<()> {
        let restore = cfg.clipboard == ClipboardHandling::Restore;
        // Put back as plain text, a password would lose the mark that keeps
        // it out of clipboard histories; it is not read and the clipboard is
        // emptied after the paste instead.
        let secret = restore && self.clipboard.holds_secret();
        let previous = if restore && !secret {
            self.clipboard.get()
        } else {
            None
        };
        if restore {
            self.clipboard.set_transient(text)?;
        } else {
            self.clipboard.set(text)?;
        }
        if cfg.method == OutputMethod::ShiftInsert {
            if let Err(e) = self.clipboard.set_primary(text) {
                log::warn!("{e:#}");
            }
        }
        (self.sleep)(Duration::from_millis(cfg.paste_delay_ms));
        let pasted = self.xdotool_key(keys, cfg);
        if restore {
            // The target application reads the clipboard when it handles the
            // key press, so the old content must not come back too early.
            (self.sleep)(Duration::from_millis(cfg.paste_delay_after_ms));
            match previous {
                Some(previous) => {
                    if let Err(e) = self.clipboard.set(&previous) {
                        log::warn!("cannot restore the clipboard: {e:#}");
                    }
                }
                // A secret, nothing, or no text (an image): the dictation
                // must not stay on the clipboard.
                None => {
                    if let Err(e) = self.clipboard.clear() {
                        log::warn!("{e:#}");
                    }
                }
            }
            if cfg.method == OutputMethod::ShiftInsert {
                if let Err(e) = self.clipboard.clear_primary() {
                    log::warn!("{e:#}");
                }
            }
        } else {
            (self.sleep)(Duration::from_millis(cfg.paste_delay_ms));
        }
        pasted
    }
}

impl<R: CommandRunner, C: ClipboardAccess> TextSink for DesktopSink<R, C> {
    fn emit(&mut self, text: &str, cfg: &OutputConfig, profile: &str) -> Result<()> {
        match cfg.method {
            OutputMethod::None => return Ok(()),
            OutputMethod::Stdout => {
                let mut out = std::io::stdout().lock();
                writeln!(out, "{text}")?;
                out.flush()?;
                return Ok(());
            }
            OutputMethod::Clipboard => return self.clipboard.set(text),
            OutputMethod::ExternalScript => {
                let script = cfg
                    .script
                    .as_ref()
                    .ok_or_else(|| anyhow!("output.script is not set"))?;
                return self.runner.run_script(
                    &script.to_string_lossy(),
                    &[profile.to_string()],
                    text,
                    cfg.script_timeout_ms.map(Duration::from_millis),
                );
            }
            OutputMethod::Direct => self.xdotool_type(text, cfg)?,
            OutputMethod::CtrlV => self.paste(text, "ctrl+v", cfg)?,
            OutputMethod::CtrlShiftV => self.paste(text, "ctrl+shift+v", cfg)?,
            OutputMethod::ShiftInsert => self.paste(text, "shift+Insert", cfg)?,
        }
        match cfg.auto_submit {
            AutoSubmit::Off => Ok(()),
            AutoSubmit::Enter => self.xdotool_key("Return", cfg),
            AutoSubmit::CtrlEnter => self.xdotool_key("ctrl+Return", cfg),
        }
    }
}

/// Prints transcripts to stdout whatever the profile says (`--dry-run`).
#[derive(Debug, Default)]
pub struct StdoutSink;

impl TextSink for StdoutSink {
    fn emit(&mut self, text: &str, _cfg: &OutputConfig, profile: &str) -> Result<()> {
        let mut out = std::io::stdout().lock();
        writeln!(out, "[{profile}] {text}")?;
        out.flush()?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    type Log = Arc<Mutex<Vec<String>>>;

    struct FakeRunner {
        log: Log,
        fail: bool,
    }

    impl CommandRunner for FakeRunner {
        fn run(&mut self, program: &str, args: &[String], stdin: Option<&str>) -> Result<()> {
            let mut line = format!("run {program} {}", args.join(" "));
            if let Some(s) = stdin {
                line.push_str(&format!(" <<< {s}"));
            }
            self.log.lock().unwrap().push(line);
            if self.fail {
                bail!("`{program}` was not found");
            }
            Ok(())
        }
        fn run_script(
            &mut self,
            program: &str,
            args: &[String],
            input: &str,
            _timeout: Option<Duration>,
        ) -> Result<()> {
            self.run(program, args, Some(input))
        }
    }

    struct FakeClipboard {
        log: Log,
        content: Option<String>,
        /// The content is marked as a secret.
        secret: bool,
        /// How often the content was read.
        reads: usize,
        fail_set: bool,
        fail_primary: bool,
    }

    impl ClipboardAccess for FakeClipboard {
        fn get(&mut self) -> Option<String> {
            self.reads += 1;
            self.content.clone()
        }
        fn holds_secret(&mut self) -> bool {
            self.secret
        }
        fn clear(&mut self) -> Result<()> {
            self.log.lock().unwrap().push("clipboard cleared".into());
            self.content = None;
            self.secret = false;
            Ok(())
        }
        fn set(&mut self, text: &str) -> Result<()> {
            if self.fail_set {
                bail!("cannot set the clipboard");
            }
            self.log.lock().unwrap().push(format!("clipboard={text}"));
            self.content = Some(text.to_string());
            Ok(())
        }
        fn set_transient(&mut self, text: &str) -> Result<()> {
            self.set(text)
        }
        fn clear_primary(&mut self) -> Result<()> {
            self.log.lock().unwrap().push("primary cleared".into());
            Ok(())
        }
        fn set_primary(&mut self, text: &str) -> Result<()> {
            if self.fail_primary {
                bail!("cannot set the PRIMARY selection");
            }
            self.log.lock().unwrap().push(format!("primary={text}"));
            Ok(())
        }
    }

    fn sink(previous: Option<&str>) -> (DesktopSink<FakeRunner, FakeClipboard>, Log) {
        let log: Log = Arc::default();
        let sleep_log = log.clone();
        (
            DesktopSink {
                runner: FakeRunner {
                    log: log.clone(),
                    fail: false,
                },
                clipboard: FakeClipboard {
                    log: log.clone(),
                    content: previous.map(str::to_string),
                    secret: false,
                    reads: 0,
                    fail_set: false,
                    fail_primary: false,
                },
                sleep: Box::new(move |d| {
                    sleep_log
                        .lock()
                        .unwrap()
                        .push(format!("sleep {}", d.as_millis()))
                }),
            },
            log,
        )
    }

    fn cfg(method: OutputMethod) -> OutputConfig {
        OutputConfig {
            method,
            ..OutputConfig::default()
        }
    }

    fn lines(log: &Log) -> Vec<String> {
        log.lock().unwrap().clone()
    }

    #[test]
    fn ctrl_v_pastes_and_restores_clipboard() {
        let (mut s, log) = sink(Some("old"));
        s.emit("new text", &cfg(OutputMethod::CtrlV), "fast")
            .unwrap();
        assert_eq!(
            lines(&log),
            vec![
                "clipboard=new text",
                "sleep 60",
                "run xdotool key --clearmodifiers ctrl+v",
                "sleep 500",
                "clipboard=old",
            ]
        );
    }

    #[test]
    fn a_password_on_the_clipboard_is_neither_read_nor_put_back() {
        let (mut s, log) = sink(Some("hunter2"));
        s.clipboard.secret = true;
        s.emit("new text", &cfg(OutputMethod::CtrlV), "fast")
            .unwrap();
        assert_eq!(
            lines(&log),
            vec![
                "clipboard=new text",
                "sleep 60",
                "run xdotool key --clearmodifiers ctrl+v",
                "sleep 500",
                "clipboard cleared",
            ]
        );
        assert_eq!(s.clipboard.content, None);
        assert_eq!(s.clipboard.reads, 0);
    }

    #[test]
    fn keep_leaves_transcript_on_clipboard() {
        let (mut s, log) = sink(Some("old"));
        let c = OutputConfig {
            clipboard: ClipboardHandling::Keep,
            clear_modifiers: false,
            ..cfg(OutputMethod::CtrlShiftV)
        };
        s.emit("new", &c, "fast").unwrap();
        assert_eq!(
            lines(&log),
            vec![
                "clipboard=new",
                "sleep 60",
                "run xdotool key ctrl+shift+v",
                "sleep 60"
            ]
        );
        assert_eq!(s.clipboard.content.as_deref(), Some("new"));
    }

    #[test]
    fn the_dictation_does_not_stay_on_a_clipboard_that_was_empty() {
        let (mut s, log) = sink(None);
        s.emit("new", &cfg(OutputMethod::CtrlV), "fast").unwrap();
        assert_eq!(lines(&log).last().unwrap(), "clipboard cleared");
        assert_eq!(s.clipboard.content, None);
    }

    #[test]
    fn shift_insert_also_sets_primary() {
        let (mut s, log) = sink(None);
        s.emit("x", &cfg(OutputMethod::ShiftInsert), "fast")
            .unwrap();
        let l = lines(&log);
        assert_eq!(l[0], "clipboard=x");
        assert_eq!(l[1], "primary=x");
        assert!(l.contains(&"run xdotool key --clearmodifiers shift+Insert".to_string()));
        assert_eq!(l.last().unwrap(), "primary cleared");
    }

    #[test]
    fn direct_types_via_stdin_without_touching_clipboard() {
        let (mut s, log) = sink(Some("old"));
        let c = OutputConfig {
            type_delay_ms: 5,
            ..cfg(OutputMethod::Direct)
        };
        s.emit("--help; rm -rf \"$HOME\"", &c, "fast").unwrap();
        // Text never becomes a command-line argument.
        assert_eq!(
            lines(&log),
            vec![
                "run xdotool type --clearmodifiers --delay 5 --file - <<< --help; rm -rf \"$HOME\""
            ]
        );
    }

    #[test]
    fn auto_submit_presses_enter_after_output() {
        let (mut s, log) = sink(None);
        let c = OutputConfig {
            auto_submit: AutoSubmit::Enter,
            ..cfg(OutputMethod::Direct)
        };
        s.emit("hi", &c, "fast").unwrap();
        assert_eq!(
            lines(&log).last().unwrap(),
            "run xdotool key --clearmodifiers Return"
        );

        let (mut s, log) = sink(Some("old"));
        let c = OutputConfig {
            auto_submit: AutoSubmit::CtrlEnter,
            ..cfg(OutputMethod::CtrlV)
        };
        s.emit("hi", &c, "fast").unwrap();
        let l = lines(&log);
        assert_eq!(l[l.len() - 2], "clipboard=old");
        assert_eq!(
            l[l.len() - 1],
            "run xdotool key --clearmodifiers ctrl+Return"
        );
    }

    #[test]
    fn clipboard_only_and_none() {
        let (mut s, log) = sink(None);
        let c = OutputConfig {
            auto_submit: AutoSubmit::Enter,
            ..cfg(OutputMethod::Clipboard)
        };
        s.emit("copy me", &c, "fast").unwrap();
        assert_eq!(lines(&log), vec!["clipboard=copy me"]);

        let (mut s, log) = sink(None);
        s.emit("ignored", &cfg(OutputMethod::None), "fast").unwrap();
        assert!(lines(&log).is_empty());
    }

    #[test]
    fn external_script_gets_text_on_stdin_and_profile_as_argument() {
        let (mut s, log) = sink(None);
        let c = OutputConfig {
            script: Some(PathBuf::from("/usr/local/bin/handle")),
            ..cfg(OutputMethod::ExternalScript)
        };
        s.emit("some text", &c, "notes").unwrap();
        assert_eq!(
            lines(&log),
            vec!["run /usr/local/bin/handle notes <<< some text"]
        );
        assert!(s
            .emit("x", &cfg(OutputMethod::ExternalScript), "notes")
            .is_err());
    }

    #[test]
    fn failed_paste_still_restores_clipboard_and_reports() {
        let (mut s, log) = sink(Some("old"));
        s.runner.fail = true;
        let err = s
            .emit("new", &cfg(OutputMethod::CtrlV), "fast")
            .unwrap_err();
        assert!(err.to_string().contains("not found"));
        assert_eq!(lines(&log).last().unwrap(), "clipboard=old");
    }

    #[test]
    fn clipboard_failure_stops_before_any_key_is_pressed() {
        let (mut s, log) = sink(Some("old"));
        s.clipboard.fail_set = true;
        let err = s
            .emit("new", &cfg(OutputMethod::CtrlV), "fast")
            .unwrap_err();
        assert!(err.to_string().contains("clipboard"), "{err}");
        assert!(lines(&log).is_empty());
    }

    #[test]
    fn primary_selection_failure_does_not_stop_the_paste() {
        let (mut s, log) = sink(None);
        s.clipboard.fail_primary = true;
        s.emit("x", &cfg(OutputMethod::ShiftInsert), "fast")
            .unwrap();
        let l = lines(&log);
        assert_eq!(l[0], "clipboard=x");
        assert!(l.contains(&"run xdotool key --clearmodifiers shift+Insert".to_string()));
    }

    #[test]
    fn failed_typing_or_pasting_does_not_press_enter() {
        for method in [OutputMethod::Direct, OutputMethod::CtrlV] {
            let (mut s, log) = sink(None);
            s.runner.fail = true;
            let c = OutputConfig {
                auto_submit: AutoSubmit::Enter,
                ..cfg(method)
            };
            assert!(s.emit("hi", &c, "fast").is_err());
            let log = lines(&log);
            let runs = log.iter().filter(|l| l.starts_with("run ")).count();
            assert_eq!(runs, 1, "{method:?}: only the failed command ran");
        }
    }

    #[test]
    fn direct_without_clear_modifiers_leaves_the_flag_out() {
        let (mut s, log) = sink(None);
        let c = OutputConfig {
            clear_modifiers: false,
            auto_submit: AutoSubmit::CtrlEnter,
            ..cfg(OutputMethod::Direct)
        };
        s.emit("hi", &c, "fast").unwrap();
        assert_eq!(
            lines(&log),
            vec![
                "run xdotool type --delay 2 --file - <<< hi",
                "run xdotool key ctrl+Return"
            ]
        );
    }

    #[test]
    fn a_script_that_hangs_is_killed_after_the_timeout() {
        let started = Instant::now();
        let err = SystemRunner
            .run_script(
                "sh",
                &["-c".into(), "sleep 60 & wait".into()],
                "text",
                Some(Duration::from_millis(200)),
            )
            .unwrap_err();
        assert!(err.to_string().contains("did not finish"), "{err}");
        assert!(started.elapsed() < Duration::from_secs(5));
    }

    #[test]
    fn a_script_that_prints_a_lot_before_it_reads_does_not_block() {
        let script = "head -c 300000 /dev/zero >&2 2>/dev/null; cat >/dev/null";
        SystemRunner
            .run_script(
                "sh",
                &["-c".into(), script.into()],
                &"x".repeat(300_000),
                Some(Duration::from_secs(10)),
            )
            .unwrap();
    }

    #[test]
    fn system_runner_runs_programs_and_reports_failures() {
        let mut r = SystemRunner;
        r.run("sh", &["-c".into(), "cat >/dev/null".into()], Some("data"))
            .unwrap();
        let err = r
            .run("sh", &["-c".into(), "echo boom >&2; exit 3".into()], None)
            .unwrap_err();
        assert!(err.to_string().contains("boom"), "{err}");
        let err = r.run("diktat-no-such-program", &[], None).unwrap_err();
        assert!(err.to_string().contains("not found"), "{err}");
    }
}
