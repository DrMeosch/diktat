//! Against a real X server (Xvfb). Shortcuts end to end: the daemon binary
//! registers them, key presses are made with the XTEST extension the way
//! `xdotool keydown` makes them, and `diktat status` shows which profile
//! records. The microphone is ALSA's `null` device, which records silence.
//! And the clipboard check that keeps passwords out of clipboard histories.
//!
//! Needs `Xvfb`. Without it the tests are skipped, unless
//! `DIKTAT_TEST_X11=required` (as in CI) turns that into a failure.

use std::io::{BufRead, BufReader};
use std::os::fd::AsRawFd;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use x11rb::connection::Connection;
use x11rb::protocol::xproto::{AutoRepeatMode, ChangeKeyboardControlAux, ConnectionExt as _};
use x11rb::protocol::xtest::ConnectionExt as _;
use x11rb::rust_connection::RustConnection;

/// X key codes (Linux code + 8), the same on every layout.
const RIGHT_CTRL: u8 = 105;
const RIGHT_ALT: u8 = 108;
const M: u8 = 58;
const LEFT_CTRL: u8 = 37;
const CAPS_LOCK: u8 = 66;
const NUM_LOCK: u8 = 77;
const F7: u8 = 73;
const F8: u8 = 74;
/// X pointer button of `mouse5`.
const MOUSE5: u8 = 9;
/// X pointer button of `mouse4`.
const MOUSE4: u8 = 8;

const KEY_PRESS: u8 = 2;
const KEY_RELEASE: u8 = 3;
const BUTTON_PRESS: u8 = 4;
const BUTTON_RELEASE: u8 = 5;

/// Auto-repeat of the test X server: a held key repeats after 200 ms.
const REPEAT: [&str; 4] = ["-ardelay", "200", "-arinterval", "40"];
/// Long enough for a held key to repeat several times.
const HOLD: Duration = Duration::from_millis(500);

struct Xvfb {
    child: Child,
    display: String,
}

impl Drop for Xvfb {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// A private X server on a display number it picks itself.
fn xvfb() -> Option<Xvfb> {
    let found = std::env::var_os("PATH")
        .is_some_and(|paths| std::env::split_paths(&paths).any(|d| d.join("Xvfb").is_file()));
    if !found {
        assert!(
            std::env::var("DIKTAT_TEST_X11").as_deref() != Ok("required"),
            "Xvfb is not installed"
        );
        eprintln!("skipped: Xvfb is not installed");
        return None;
    }
    let (read, write) = rustix::pipe::pipe().unwrap();
    let child = Command::new("Xvfb")
        .args(["-displayfd", &write.as_raw_fd().to_string()])
        .args(["-nolisten", "tcp", "-noreset", "-screen", "0", "640x480x24"])
        .args(REPEAT)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .expect("start Xvfb");
    drop(write);
    // Xvfb writes the number once it accepts connections, and keeps its end
    // of the pipe open.
    let mut number = String::new();
    BufReader::new(std::fs::File::from(read))
        .read_line(&mut number)
        .ok();
    let number = number.trim();
    assert!(!number.is_empty(), "Xvfb reported no display");
    Some(Xvfb {
        child,
        display: format!(":{number}"),
    })
}

/// Make `right alt` the AltGr key of German and many other layouts: in the
/// Mod5 row of the modifier map instead of Mod1.
fn right_alt_as_altgr(conn: &RustConnection) {
    let mapping = conn.get_modifier_mapping().unwrap().reply().unwrap();
    let per = usize::from(mapping.keycodes_per_modifier());
    let mut rows: Vec<Vec<u8>> = mapping
        .keycodes
        .chunks(per)
        .map(|row| row.iter().copied().filter(|k| *k != RIGHT_ALT).collect())
        .collect();
    rows[7].push(RIGHT_ALT);
    let width = rows.iter().map(Vec::len).max().unwrap();
    let keycodes: Vec<u8> = rows
        .into_iter()
        .flat_map(|mut row| {
            row.resize(width, 0);
            row
        })
        .collect();
    let reply = conn
        .set_modifier_mapping(&keycodes)
        .unwrap()
        .reply()
        .unwrap();
    assert_eq!(u8::from(reply.status), 0, "modifier map not changed");
}

struct Daemon {
    child: Child,
    socket: PathBuf,
    log: Arc<Mutex<Vec<String>>>,
    config: PathBuf,
    _dir: tempfile::TempDir,
}

impl Drop for Daemon {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl Daemon {
    fn start(display: &str, config: &str) -> Daemon {
        Daemon::start_with(display, config, "registered")
    }

    /// Start the daemon and wait until `diktat status` reports `shortcuts`.
    fn start_with(display: &str, config: &str, shortcuts: &str) -> Daemon {
        let dir = tempfile::tempdir().unwrap();
        let socket = dir.path().join("diktat.sock");
        let config_path = dir.path().join("config.yml");
        std::fs::write(&config_path, config).unwrap();
        let mut child = Command::new(env!("CARGO_BIN_EXE_diktat"))
            .args(["-c", config_path.to_str().unwrap()])
            .args(["--socket", socket.to_str().unwrap()])
            .args(["run", "--debug", "--dry-run"])
            .env("DISPLAY", display)
            .env("HOME", dir.path())
            .env_remove("XDG_RUNTIME_DIR")
            .env_remove("JOURNAL_STREAM")
            // Desktop notifications stay off the user's desktop.
            .env("DBUS_SESSION_BUS_ADDRESS", "unix:path=/nonexistent/bus")
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .expect("start daemon");
        let log = Arc::new(Mutex::new(Vec::new()));
        let stderr = child.stderr.take().unwrap();
        let lines = log.clone();
        std::thread::spawn(move || {
            for line in BufReader::new(stderr).lines().map_while(Result::ok) {
                lines.lock().unwrap().push(line);
            }
        });
        let daemon = Daemon {
            child,
            socket,
            log,
            config: config_path,
            _dir: dir,
        };
        daemon.wait_for(&format!("shortcuts: {shortcuts}"), || {
            daemon.status()["shortcuts"]
                .as_str()
                .is_some_and(|s| s.starts_with(shortcuts))
        });
        daemon
    }

    fn status(&self) -> serde_json::Value {
        let o = Command::new(env!("CARGO_BIN_EXE_diktat"))
            .args([
                "--socket",
                self.socket.to_str().unwrap(),
                "status",
                "--json",
            ])
            .output()
            .unwrap();
        serde_json::from_slice(&o.stdout).unwrap_or(serde_json::Value::Null)
    }

    /// The profile that records, if any.
    fn recording(&self) -> Option<String> {
        self.status()["recording_profile"]
            .as_str()
            .map(str::to_string)
    }

    fn wait_for(&self, what: &str, done: impl Fn() -> bool) {
        let deadline = Instant::now() + Duration::from_secs(20);
        while !done() {
            assert!(
                Instant::now() < deadline,
                "timed out waiting for {what}; log:\n{}",
                self.log()
            );
            std::thread::sleep(Duration::from_millis(20));
        }
    }

    fn wait_recording(&self, profile: Option<&str>) {
        self.wait_for(&format!("recording = {profile:?}"), || {
            self.recording().as_deref() == profile
        });
    }

    fn log(&self) -> String {
        self.log.lock().unwrap().join("\n")
    }

    /// How often the log has a line containing `text`.
    fn count(&self, text: &str) -> usize {
        self.log
            .lock()
            .unwrap()
            .iter()
            .filter(|l| l.contains(text))
            .count()
    }

    /// Wait until the log has `n` lines containing `text`, and no more.
    fn logged(&self, text: &str, n: usize) {
        self.wait_for(&format!("{n} log lines with {text:?}"), || {
            self.count(text) >= n
        });
        assert_eq!(self.count(text), n, "{}", self.log());
    }

    /// Wait until `n` recordings of `profile` have stopped, and no more. The
    /// null device records digital silence: a recording of at least 0.25 s is
    /// reported as such instead of being transcribed, a shorter one (a quick
    /// tap) is below that check and goes on as "recorded". Either ends it.
    fn stopped(&self, profile: &str, n: usize) {
        let silent = format!("[{profile}] the microphone `Discard all samples");
        let recorded = format!("[{profile}] recorded ");
        let count = || self.count(&silent) + self.count(&recorded);
        self.wait_for(&format!("{n} stopped recordings of {profile}"), || {
            count() >= n
        });
        assert_eq!(count(), n, "{}", self.log());
    }

    /// Still recording `profile` the whole time `period` lasts.
    fn keeps_recording(&self, profile: &str, period: Duration) {
        let end = Instant::now() + period;
        while Instant::now() < end {
            assert_eq!(
                self.recording().as_deref(),
                Some(profile),
                "log:\n{}",
                self.log()
            );
            std::thread::sleep(Duration::from_millis(100));
        }
    }
}

/// Whether the X server auto-repeats `key` while it is held.
fn repeats(conn: &RustConnection, key: u8) -> bool {
    let controls = conn.get_keyboard_control().unwrap().reply().unwrap();
    let bit = controls.auto_repeats[usize::from(key / 8)] & (1 << (key % 8)) != 0;
    controls.global_auto_repeat == AutoRepeatMode::ON && bit
}

/// Press or release a key or button as a real device would, and wait until
/// the X server has handled it.
fn fake(conn: &RustConnection, kind: u8, detail: u8) {
    let root = conn.setup().roots[0].root;
    conn.xtest_fake_input(kind, detail, 0, root, 0, 0, 0)
        .unwrap();
    conn.get_input_focus().unwrap().reply().unwrap();
}

fn down(conn: &RustConnection, key: u8) {
    fake(conn, KEY_PRESS, key);
}

fn up(conn: &RustConnection, key: u8) {
    fake(conn, KEY_RELEASE, key);
}

fn tap(conn: &RustConnection, key: u8) {
    down(conn, key);
    up(conn, key);
}

/// Three push-to-talk profiles on chords that share keys, a toggle
/// profile and a cancel button. Shortcuts come from this configuration only.
fn config(dir: &Path) -> String {
    format!(
        r#"
status:
  enabled: false
audio:
  input_device: Discard all samples
  extra_recording_ms: 0
  feedback: {{enabled: false}}
models:
  dir: {dir}
  auto_download: false
vad:
  enabled: false
defaults:
  activation: push_to_talk
hotkeys:
  cancel: mouse5
profiles:
  english: {{shortcut: right_ctrl, model: {dir}/en.gguf}}
  german: {{shortcut: right_ctrl+right_alt, model: {dir}/de.gguf}}
  spanish: {{shortcut: right_alt+m, model: {dir}/es.gguf}}
  notes: {{shortcut: f8, activation: toggle, model: {dir}/notes.gguf}}
"#,
        dir = dir.display()
    )
}

fn chords_drive_their_own_profiles(altgr: bool) {
    let Some(x) = xvfb() else { return };
    let (conn, _) = x11rb::connect(Some(&x.display)).expect("connect to Xvfb");
    if altgr {
        right_alt_as_altgr(&conn);
    }
    // Held keys repeat, so holding is tested through the repeated presses.
    // Layouts usually do not repeat modifiers; some do.
    for key in [RIGHT_CTRL, RIGHT_ALT, M] {
        let repeat = ChangeKeyboardControlAux::new()
            .key(u32::from(key))
            .auto_repeat_mode(AutoRepeatMode::ON);
        conn.change_keyboard_control(&repeat)
            .unwrap()
            .check()
            .unwrap();
        assert!(repeats(&conn, key), "key {key} does not repeat");
    }
    let models = tempfile::tempdir().unwrap();
    let d = Daemon::start(&x.display, &config(models.path()));

    // Holding right ctrl records English, through the key's auto-repeat.
    down(&conn, RIGHT_CTRL);
    d.wait_recording(Some("english"));
    d.keeps_recording("english", HOLD);
    up(&conn, RIGHT_CTRL);
    d.wait_recording(None);
    d.stopped("english", 1);

    // Right alt joining while right ctrl is held: the recording is German,
    // and releasing right alt ends it.
    down(&conn, RIGHT_CTRL);
    d.wait_recording(Some("english"));
    down(&conn, RIGHT_ALT);
    d.wait_recording(Some("german"));
    d.keeps_recording("german", HOLD);
    up(&conn, RIGHT_ALT);
    d.wait_recording(None);
    up(&conn, RIGHT_CTRL);
    // Right alt first, then right ctrl: German at once; releasing right
    // ctrl ends it.
    down(&conn, RIGHT_ALT);
    down(&conn, RIGHT_CTRL);
    d.wait_recording(Some("german"));
    d.keeps_recording("german", HOLD);
    up(&conn, RIGHT_CTRL);
    d.wait_recording(None);
    up(&conn, RIGHT_ALT);
    d.stopped("german", 2);
    d.logged("taken over from english", 1);

    // Right alt alone starts nothing; with m it is Spanish.
    down(&conn, RIGHT_ALT);
    std::thread::sleep(HOLD);
    assert_eq!(d.recording(), None);
    down(&conn, M);
    d.wait_recording(Some("spanish"));
    d.keeps_recording("spanish", HOLD);
    up(&conn, M);
    d.wait_recording(None);
    up(&conn, RIGHT_ALT);
    d.stopped("spanish", 1);

    // With CapsLock and NumLock on the shortcuts still work.
    for lock in [CAPS_LOCK, NUM_LOCK] {
        tap(&conn, lock);
        down(&conn, RIGHT_CTRL);
        d.wait_recording(Some("english"));
        up(&conn, RIGHT_CTRL);
        d.wait_recording(None);
        down(&conn, RIGHT_ALT);
        down(&conn, M);
        d.wait_recording(Some("spanish"));
        up(&conn, M);
        up(&conn, RIGHT_ALT);
        d.wait_recording(None);
    }
    tap(&conn, CAPS_LOCK);
    tap(&conn, NUM_LOCK);
    d.stopped("english", 3);
    d.stopped("spanish", 3);

    // A tap starts a toggle profile and the next one stops it; the cancel
    // shortcut is a mouse button.
    tap(&conn, F8);
    d.wait_recording(Some("notes"));
    d.keeps_recording("notes", HOLD);
    tap(&conn, F8);
    d.wait_recording(None);
    d.stopped("notes", 1);
    tap(&conn, F8);
    d.wait_recording(Some("notes"));
    fake(&conn, BUTTON_PRESS, MOUSE5);
    fake(&conn, BUTTON_RELEASE, MOUSE5);
    d.wait_recording(None);
    d.logged("[notes] recording cancelled", 1);
    d.stopped("notes", 1);
}

#[test]
fn chords_drive_their_own_profiles_with_right_alt() {
    chords_drive_their_own_profiles(false);
}

#[test]
fn chords_drive_their_own_profiles_with_altgr() {
    chords_drive_their_own_profiles(true);
}

#[test]
fn a_reload_replaces_the_shortcuts() {
    let Some(x) = xvfb() else { return };
    let (conn, _) = x11rb::connect(Some(&x.display)).expect("connect to Xvfb");
    let models = tempfile::tempdir().unwrap();
    let before = config(models.path());
    let d = Daemon::start(&x.display, &before);
    let reload = |config: &str, n: usize| {
        std::fs::write(&d.config, config).unwrap();
        let pid = d.child.id().to_string();
        assert!(Command::new("kill")
            .args(["-USR1", &pid])
            .status()
            .unwrap()
            .success());
        d.logged("configuration reloaded", n);
    };

    // Unchanged shortcuts are registered again, not refused as taken.
    reload(&before, 1);
    assert_eq!(d.status()["shortcuts"], "registered");
    down(&conn, RIGHT_CTRL);
    d.wait_recording(Some("english"));
    up(&conn, RIGHT_CTRL);
    d.wait_recording(None);

    // F8 moves to another key: the old one is free, the new one records.
    reload(&before.replace("shortcut: f8", "shortcut: f7"), 2);
    assert_eq!(d.status()["shortcuts"], "registered");
    tap(&conn, F8);
    std::thread::sleep(HOLD);
    assert_eq!(d.recording(), None);
    tap(&conn, F7);
    d.wait_recording(Some("notes"));

    // While it records, a reload waits.
    std::fs::write(&d.config, &before).unwrap();
    let pid = d.child.id().to_string();
    assert!(Command::new("kill")
        .args(["-USR1", &pid])
        .status()
        .unwrap()
        .success());
    d.logged("reloaded after this recording", 1);
    d.keeps_recording("notes", HOLD);
    assert_eq!(d.count("configuration reloaded"), 2);
    tap(&conn, F7);
    d.wait_recording(None);
    d.logged("configuration reloaded", 3);
    tap(&conn, F8);
    d.wait_recording(Some("notes"));

    // The key that stops the recording is still held, and repeats, while the
    // shortcuts are replaced: that is not another press.
    let pid = d.child.id().to_string();
    let reload_after_recording = |n: usize| {
        assert!(Command::new("kill")
            .args(["-USR1", &pid])
            .status()
            .unwrap()
            .success());
        d.logged("reloaded after this recording", n);
        down(&conn, F8);
        d.logged("configuration reloaded", n + 2);
        std::thread::sleep(HOLD);
        assert_eq!(d.recording(), None, "{}", d.log());
        up(&conn, F8);
        std::thread::sleep(HOLD);
        tap(&conn, F8);
        d.wait_recording(Some("notes"));
    };
    assert!(repeats(&conn, F8));
    reload_after_recording(2);

    // Without repeats nothing reports the release of the held key; the next
    // press counts all the same.
    let repeat = ChangeKeyboardControlAux::new()
        .key(u32::from(F8))
        .auto_repeat_mode(AutoRepeatMode::OFF);
    conn.change_keyboard_control(&repeat)
        .unwrap()
        .check()
        .unwrap();
    reload_after_recording(3);
}

fn ends_with_its_x_server(x: Xvfb, mut d: Daemon) {
    drop(x);
    // Left behind, it would keep the daemon of the next session from
    // starting.
    let deadline = Instant::now() + Duration::from_secs(10);
    let ended = loop {
        if let Some(status) = d.child.try_wait().unwrap() {
            break status;
        }
        assert!(Instant::now() < deadline, "still running:\n{}", d.log());
        std::thread::sleep(Duration::from_millis(20));
    };
    // A failure, so that systemd starts the service again.
    assert_eq!(ended.code(), Some(1));
    d.logged("error: the connection to the X server ended", 1);
    assert!(!d.socket.exists());
}

#[test]
fn the_daemon_ends_with_its_x_server() {
    let Some(x) = xvfb() else { return };
    let models = tempfile::tempdir().unwrap();
    let d = Daemon::start(&x.display, &config(models.path()));
    ends_with_its_x_server(x, d);
}

#[test]
fn a_daemon_without_shortcuts_ends_with_its_x_server() {
    let Some(x) = xvfb() else { return };
    let models = tempfile::tempdir().unwrap();
    let config = format!(
        "status: {{enabled: false}}\nmodels: {{dir: {dir}, auto_download: false}}\n\
         profiles:\n  notes: {{model: {dir}/notes.gguf}}\n",
        dir = models.path().display()
    );
    let d = Daemon::start_with(&x.display, &config, "none configured");
    ends_with_its_x_server(x, d);
}

#[test]
fn a_daemon_that_could_not_register_ends_with_its_x_server() {
    use x11rb::protocol::xproto::{ButtonIndex, EventMask, Grab, GrabMode, ModMask};
    let Some(x) = xvfb() else { return };
    let (conn, screen) = x11rb::connect(Some(&x.display)).expect("connect to Xvfb");
    let root = conn.setup().roots[screen].root;
    // Another program owns every key and button.
    conn.grab_key(
        false,
        root,
        ModMask::ANY,
        Grab::ANY,
        GrabMode::ASYNC,
        GrabMode::ASYNC,
    )
    .unwrap()
    .check()
    .unwrap();
    conn.grab_button(
        false,
        root,
        EventMask::BUTTON_PRESS,
        GrabMode::ASYNC,
        GrabMode::ASYNC,
        x11rb::NONE,
        x11rb::NONE,
        ButtonIndex::ANY,
        ModMask::ANY,
    )
    .unwrap()
    .check()
    .unwrap();
    let models = tempfile::tempdir().unwrap();
    let d = Daemon::start_with(&x.display, &config(models.path()), "unavailable");
    ends_with_its_x_server(x, d);
}

#[test]
fn a_shortcut_another_program_registered_is_reported() {
    let Some(x) = xvfb() else { return };
    let (conn, screen) = x11rb::connect(Some(&x.display)).expect("connect to Xvfb");
    let root = conn.setup().roots[screen].root;
    // Another program (a window manager, say) owns plain F9.
    use x11rb::protocol::xproto::{GrabMode, ModMask};
    conn.grab_key(
        false,
        root,
        ModMask::from(0u16),
        75,
        GrabMode::ASYNC,
        GrabMode::ASYNC,
    )
    .unwrap()
    .check()
    .unwrap();
    let models = tempfile::tempdir().unwrap();
    let config = config(models.path()).replace("cancel: mouse5", "cancel: f9");
    let d = Daemon::start_with(&x.display, &config, "registered, 1 with problems");
    d.logged("shortcut f9 is", 1);
    assert!(d.log().contains("another program"), "{}", d.log());
}

/// Own the clipboard from a connection of its own, offering `formats`, and
/// answer every request for the list of formats (`TARGETS`).
fn own_clipboard(display: &str, formats: &[&str]) {
    use x11rb::protocol::xproto::{
        AtomEnum, CreateWindowAux, EventMask, PropMode, SelectionNotifyEvent, WindowClass,
        SELECTION_NOTIFY_EVENT,
    };
    use x11rb::protocol::Event;
    use x11rb::wrapper::ConnectionExt as _;

    let (conn, screen) = x11rb::connect(Some(display)).unwrap();
    let atom = |name: &str| {
        conn.intern_atom(false, name.as_bytes())
            .unwrap()
            .reply()
            .unwrap()
            .atom
    };
    let clipboard = atom("CLIPBOARD");
    let offered: Vec<u32> = formats
        .iter()
        .map(|f| atom(f))
        .chain([atom("TARGETS")])
        .collect();
    let window = conn.generate_id().unwrap();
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
    )
    .unwrap();
    conn.set_selection_owner(window, clipboard, x11rb::CURRENT_TIME)
        .unwrap();
    assert_eq!(
        conn.get_selection_owner(clipboard)
            .unwrap()
            .reply()
            .unwrap()
            .owner,
        window
    );
    std::thread::spawn(move || {
        while let Ok(event) = conn.wait_for_event() {
            let Event::SelectionRequest(request) = event else {
                continue;
            };
            conn.change_property32(
                PropMode::REPLACE,
                request.requestor,
                request.property,
                AtomEnum::ATOM,
                &offered,
            )
            .unwrap();
            let notify = SelectionNotifyEvent {
                response_type: SELECTION_NOTIFY_EVENT,
                sequence: 0,
                time: request.time,
                requestor: request.requestor,
                selection: request.selection,
                target: request.target,
                property: request.property,
            };
            conn.send_event(false, request.requestor, EventMask::NO_EVENT, notify)
                .unwrap();
            conn.flush().unwrap();
        }
    });
}

#[test]
fn a_password_from_a_password_manager_is_recognised_on_the_clipboard() {
    use diktat::output::{clipboard_holds_secret, SECRET_HINT};
    let Some(x) = xvfb() else { return };
    let secret = || clipboard_holds_secret(Some(&x.display)).unwrap();
    assert!(!secret(), "an empty clipboard");
    own_clipboard(&x.display, &["UTF8_STRING", "text/plain"]);
    assert!(!secret(), "ordinary text");
    own_clipboard(&x.display, &["UTF8_STRING", SECRET_HINT]);
    assert!(secret(), "a password");
}

#[test]
fn button_shortcuts_see_the_modifiers_held_outside_any_grab() {
    let Some(x) = xvfb() else { return };
    let (conn, _) = x11rb::connect(Some(&x.display)).expect("connect to Xvfb");
    let models = tempfile::tempdir().unwrap();
    let config = config(models.path())
        .replace("cancel: mouse5", "cancel: f9")
        .replace(
            "  notes: {shortcut: f8, activation: toggle,",
            "  notes: {shortcut: ctrl+mouse5, activation: toggle,",
        )
        + &format!(
            "  plain: {{shortcut: mouse4, activation: toggle, model: {}/plain.gguf}}\n",
            models.path().display()
        );
    let d = Daemon::start(&x.display, &config);

    // Left ctrl is not a registered key, so only the keymap shows it is down.
    down(&conn, LEFT_CTRL);
    fake(&conn, BUTTON_PRESS, MOUSE5);
    fake(&conn, BUTTON_RELEASE, MOUSE5);
    d.wait_recording(Some("notes"));
    fake(&conn, BUTTON_PRESS, MOUSE5);
    fake(&conn, BUTTON_RELEASE, MOUSE5);
    d.wait_recording(None);
    up(&conn, LEFT_CTRL);

    // Right alt released after m: the matcher must not keep holding it.
    down(&conn, RIGHT_ALT);
    down(&conn, M);
    d.wait_recording(Some("spanish"));
    up(&conn, M);
    d.wait_recording(None);
    up(&conn, RIGHT_ALT);
    fake(&conn, BUTTON_PRESS, MOUSE4);
    fake(&conn, BUTTON_RELEASE, MOUSE4);
    d.wait_recording(Some("plain"));
}
