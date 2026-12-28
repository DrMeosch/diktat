//! Shortcuts registered with the X server.
//!
//! Every shortcut is registered as a passive grab (`XGrabKey`,
//! `XGrabButton`) on the root window, by key code rather than by key symbol,
//! so the keyboard layout does not matter (AltGr on a German layout is the
//! same key as right alt on a US one). The X server then sends diktat the
//! press of a registered combination instead of the focused application, and
//! keeps sending it every key event until that key is released again. Those
//! events feed the [`Matcher`], which decides which shortcut went down or up.
//!
//! No other key press reaches diktat, and reading `/dev/input` (and with it
//! membership of the `input` group) is not needed. The X server only knows
//! the state of the modifiers as a mask, not which side was pressed; the keys
//! held when a grab starts are therefore read once (`QueryKeymap`) and kept
//! only as far as they matter for the configured shortcuts.

use std::collections::BTreeSet;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::Sender;
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::Duration;

use anyhow::{bail, Context, Result};
use x11rb::connection::Connection;
use x11rb::errors::ConnectionError;
use x11rb::protocol::xkb::{self, ConnectionExt as _};
use x11rb::protocol::xproto::{
    AtomEnum, ButtonIndex, ClientMessageEvent, ConnectionExt as _, CreateWindowAux, EventMask,
    Grab as AnyGrab, GrabMode, ModMask, Window, WindowClass,
};
use x11rb::protocol::Event;
use x11rb::rust_connection::RustConnection;
use x11rb::NONE;

use crate::hotkey::{HotkeyEvent, Matcher, Shortcut, FIRST_BUTTON, MODIFIER_CODES};

/// Offset between Linux input codes and X11 key codes (evdev and libinput drivers).
const X_KEYCODE_OFFSET: u16 = 8;
const NUM_LOCK: u16 = 69;
const LOCK_MASK: u16 = 1 << 1;
const BTN_LEFT: u16 = 0x110;
const BTN_RIGHT: u16 = 0x111;
const BTN_MIDDLE: u16 = 0x112;
const BTN_SIDE: u16 = 0x113;
const BTN_TASK: u16 = 0x117;

/// What a grab is for: an X key code or an X pointer button.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Detail {
    Key(u8),
    Button(u8),
}

/// One registration: the key or button plus the exact modifier mask.
pub type Grab = (Detail, u16);

fn x_keycode(code: u16) -> Option<u8> {
    if code >= FIRST_BUTTON {
        return None;
    }
    u8::try_from(code.checked_add(X_KEYCODE_OFFSET)?).ok()
}

fn linux_code(keycode: u8) -> Option<u16> {
    u16::from(keycode).checked_sub(X_KEYCODE_OFFSET)
}

/// The pointer button the X input drivers (evdev and libinput) report for a
/// Linux button code: left, middle and right are 1 to 3, the side buttons
/// start at 8 (4 to 7 are the scroll wheel).
fn x_button(code: u16) -> Option<u8> {
    match code {
        BTN_LEFT => Some(1),
        BTN_MIDDLE => Some(2),
        BTN_RIGHT => Some(3),
        BTN_SIDE..=BTN_TASK => u8::try_from(8 + code - BTN_SIDE).ok(),
        _ => None,
    }
}

fn button_code(button: u8) -> Option<u16> {
    match button {
        1 => Some(BTN_LEFT),
        2 => Some(BTN_MIDDLE),
        3 => Some(BTN_RIGHT),
        8..=12 => Some(BTN_SIDE + u16::from(button) - 8),
        _ => None,
    }
}

fn detail(code: u16) -> Option<Detail> {
    x_keycode(code)
        .map(Detail::Key)
        .or_else(|| x_button(code).map(Detail::Button))
}

/// Why a shortcut cannot be registered with any X server, whatever its
/// keyboard: keys beyond the X key code range (such as `key_micmute`) and
/// buttons other than the mouse buttons.
pub fn unsupported_key(shortcut: &Shortcut) -> Option<String> {
    let specs = shortcut.modifiers.iter().chain([&shortcut.trigger]);
    for spec in specs {
        if spec.codes.iter().any(|code| detail(*code).is_none()) {
            return Some(format!(
                "key `{}` cannot be registered with the X server",
                spec.name
            ));
        }
    }
    None
}

/// Work out the grabs for one shortcut.
///
/// `modifier_mask` maps a Linux key code to the X modifier bit it is bound
/// to (left alt is usually Mod1 while AltGr is Mod5, so the mapping has to
/// come from the server). Every combination is also grabbed with CapsLock
/// and NumLock active, because X treats those as different combinations.
///
/// A shortcut made of modifiers only (`right_ctrl`, `ctrl+super`) fires
/// with whichever of its keys goes down last, so each of its keys is grabbed
/// with the masks of the others.
pub fn grabs_for(
    shortcut: &Shortcut,
    modifier_mask: &dyn Fn(u16) -> Option<u16>,
    numlock_mask: u16,
) -> Vec<Grab> {
    // Each modifier contributes one of the masks its keys are bound to;
    // `None` when the server has no such modifier.
    let masks_of = |specs: &mut dyn Iterator<Item = &crate::hotkey::KeySpec>| {
        let mut masks: BTreeSet<u16> = BTreeSet::from([0]);
        for spec in specs {
            let options: BTreeSet<u16> = spec
                .codes
                .iter()
                .filter_map(|c| modifier_mask(*c))
                .collect();
            if options.is_empty() {
                return None;
            }
            masks = masks
                .iter()
                .flat_map(|m| options.iter().map(move |o| m | o))
                .collect();
        }
        Some(masks)
    };
    let specs: Vec<_> = shortcut
        .modifiers
        .iter()
        .chain([&shortcut.trigger])
        .collect();
    let modifier_only = shortcut
        .trigger
        .codes
        .iter()
        .all(|c| MODIFIER_CODES.contains(c));
    // (codes that complete the shortcut, masks they are pressed with)
    let mut targets: Vec<(&[u16], BTreeSet<u16>)> = Vec::new();
    if modifier_only {
        for (i, spec) in specs.iter().enumerate() {
            let mut others = specs
                .iter()
                .enumerate()
                .filter(|(j, _)| *j != i)
                .map(|(_, s)| *s);
            if let Some(masks) = masks_of(&mut others) {
                targets.push((&spec.codes, masks));
            }
        }
    } else if let Some(masks) = masks_of(&mut shortcut.modifiers.iter()) {
        targets.push((&shortcut.trigger.codes, masks));
    }

    let locks: BTreeSet<u16> =
        BTreeSet::from([0, LOCK_MASK, numlock_mask, LOCK_MASK | numlock_mask]);
    let mut grabs = BTreeSet::new();
    for (codes, masks) in targets {
        for d in codes.iter().filter_map(|c| detail(*c)) {
            for mask in &masks {
                for lock in &locks {
                    grabs.insert((d, mask | lock));
                }
            }
        }
    }
    grabs.into_iter().collect()
}

/// What the shortcut thread reports.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ShortcutMessage {
    Hotkey(HotkeyEvent),
    /// The connection to the X server ended, and with it the shortcuts.
    Lost(String),
}

/// Register `shortcuts` with the X server named by `$DISPLAY` and report
/// their presses and releases to `tx` from a background thread, by their
/// position in `shortcuts`. They stay registered until the returned [`Grabs`]
/// are dropped. Also returns one warning per shortcut that cannot be used
/// completely (another program registered it first, or the keyboard has no
/// such modifier).
pub fn register(
    shortcuts: Vec<Shortcut>,
    tx: Sender<ShortcutMessage>,
) -> Result<(Grabs, Vec<String>)> {
    let (conn, screen) = x11rb::connect(None).context("cannot connect to the X server")?;
    let root = conn.setup().roots[screen].root;
    let warnings = grab_all(&conn, root, &shortcuts)?;

    // Without this a held key repeats as a release and a press every few
    // milliseconds, which would end a push-to-talk recording.
    let detectable = conn
        .xkb_use_extension(1, 0)
        .ok()
        .and_then(|c| c.reply().ok())
        .filter(|r| r.supported)
        .and_then(|_| {
            let flag = xkb::PerClientFlag::DETECTABLE_AUTO_REPEAT;
            let reply = conn
                .xkb_per_client_flags(
                    xkb::ID::USE_CORE_KBD.into(),
                    flag,
                    flag,
                    0u32.into(),
                    0u32.into(),
                    0u32.into(),
                )
                .ok()?
                .reply()
                .ok()?;
            Some(reply.value.contains(flag))
        })
        .unwrap_or(false);
    if !detectable {
        log::debug!("the X server cannot report key repeats as such; filtering them");
    }
    // A window of our own, to send the listener a message that wakes it.
    let window = conn.generate_id()?;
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
    // A held key repeats, and a repeat can start one of the new grabs.
    let down_at_start = keys_down(&conn).into_iter().collect();

    let conn = Arc::new(conn);
    let stop = Arc::new(AtomicBool::new(false));
    let (listener_conn, stopped) = (conn.clone(), stop.clone());
    let thread = std::thread::Builder::new()
        .name("x11-shortcuts".into())
        .spawn(move || {
            let listener = Listener::new(
                listener_conn.clone(),
                shortcuts,
                detectable,
                tx.clone(),
                stopped,
                down_at_start,
            );
            match listener.run() {
                Some(reason) => {
                    let _ = tx.send(ShortcutMessage::Lost(reason));
                }
                None => ungrab_all(&listener_conn, root),
            }
        })
        .context("cannot start X11 thread")?;
    let grabs = Grabs {
        conn,
        window,
        stop,
        thread: Some(thread),
    };
    Ok((grabs, warnings))
}

/// The registered shortcuts. Dropping this releases them and ends the thread
/// that reports them.
pub struct Grabs {
    conn: Arc<RustConnection>,
    window: Window,
    stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

impl Drop for Grabs {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        let wake = ClientMessageEvent::new(32, self.window, AtomEnum::STRING, [0u32; 5]);
        // With no event mask the server sends it to the window's creator.
        let sent = self
            .conn
            .send_event(false, self.window, EventMask::NO_EVENT, wake)
            .is_ok()
            && self.conn.flush().is_ok();
        // A connection that is gone ends the thread by itself.
        if let Some(thread) = self.thread.take().filter(|_| sent) {
            let _ = thread.join();
        }
    }
}

/// Release every grab, and wait until the server has, so that the same
/// shortcuts can be registered again at once.
fn ungrab_all(conn: &RustConnection, root: u32) {
    let _ = conn.ungrab_key(AnyGrab::ANY, root, ModMask::ANY);
    let _ = conn.ungrab_button(ButtonIndex::ANY, root, ModMask::ANY);
    let _ = conn.get_input_focus().map(|c| c.reply());
}

fn grab_all(conn: &RustConnection, root: u32, shortcuts: &[Shortcut]) -> Result<Vec<String>> {
    let mapping = conn.get_modifier_mapping()?.reply()?;
    let per_modifier = usize::from(mapping.keycodes_per_modifier());
    let modifier_mask = |code: u16| -> Option<u16> {
        let keycode = x_keycode(code)?;
        if per_modifier == 0 {
            return None;
        }
        mapping
            .keycodes
            .chunks(per_modifier)
            .position(|keys| keys.contains(&keycode))
            .map(|index| 1u16 << index)
    };
    let numlock_mask = modifier_mask(NUM_LOCK).unwrap_or(0);

    let mut warnings = Vec::new();
    let mut usable = 0;
    for shortcut in shortcuts {
        let grabs = grabs_for(shortcut, &modifier_mask, numlock_mask);
        if grabs.is_empty() {
            warnings.push(format!(
                "shortcut {shortcut} cannot be registered: a modifier it needs is not \
                 on this keyboard map (see `xmodmap -pm`)"
            ));
            continue;
        }
        let mut taken = 0;
        for (d, mask) in &grabs {
            let modifiers = ModMask::from(*mask);
            let cookie = match d {
                Detail::Key(keycode) => conn.grab_key(
                    false,
                    root,
                    modifiers,
                    *keycode,
                    GrabMode::ASYNC,
                    GrabMode::ASYNC,
                )?,
                Detail::Button(button) => conn.grab_button(
                    false,
                    root,
                    EventMask::BUTTON_PRESS | EventMask::BUTTON_RELEASE,
                    GrabMode::ASYNC,
                    GrabMode::ASYNC,
                    NONE,
                    NONE,
                    (*button).into(),
                    modifiers,
                )?,
            };
            // BadAccess: another program registered this combination first.
            if cookie.check().is_err() {
                taken += 1;
            }
        }
        if taken == grabs.len() {
            warnings.push(format!(
                "shortcut {shortcut} is registered by another program (often the window \
                 manager); diktat does not receive it"
            ));
            continue;
        }
        if taken > 0 {
            warnings.push(format!(
                "shortcut {shortcut} is partly registered by another program; in some \
                 combinations (CapsLock or NumLock on, left or right modifier) diktat \
                 does not receive it"
            ));
        }
        usable += 1;
    }
    if usable == 0 && !shortcuts.is_empty() {
        bail!(
            "no shortcut could be registered:\n  {}",
            warnings.join("\n  ")
        );
    }
    Ok(warnings)
}

struct Listener {
    conn: Arc<RustConnection>,
    /// Set by [`Grabs`] before it wakes the listener.
    stop: Arc<AtomicBool>,
    matcher: Matcher,
    detectable: bool,
    tx: Sender<ShortcutMessage>,
    /// The key whose press started the running keyboard grab: until it is
    /// released, the X server sends diktat every key event.
    grab_key: Option<u16>,
    /// Keys held since before the shortcuts were registered: their presses
    /// are repeats until they have been released.
    down_at_start: BTreeSet<u16>,
    /// An event read ahead while looking for a key repeat.
    pending: Option<Event>,
}

impl Listener {
    fn new(
        conn: Arc<RustConnection>,
        shortcuts: Vec<Shortcut>,
        detectable: bool,
        tx: Sender<ShortcutMessage>,
        stop: Arc<AtomicBool>,
        down_at_start: BTreeSet<u16>,
    ) -> Listener {
        Listener {
            conn,
            stop,
            matcher: Matcher::new(shortcuts),
            detectable,
            tx,
            grab_key: None,
            down_at_start,
            pending: None,
        }
    }

    /// Handle events until the connection ends, and return why it ended; or
    /// `None` when told to stop.
    fn run(mut self) -> Option<String> {
        loop {
            let event = match self.pending.take() {
                Some(event) => event,
                None => match self.next_event() {
                    Ok(event) => event,
                    Err(e) => {
                        let released = self.matcher.reset();
                        if self.send(released).is_err() {
                            return Some("the daemon stopped".into());
                        }
                        return Some(format!("{e}"));
                    }
                },
            };
            if self.stop.load(Ordering::SeqCst) {
                return None;
            }
            let events = match event {
                Event::KeyPress(e) => self.key_press(e.detail),
                Event::KeyRelease(e) => {
                    if self.is_repeat(e.detail, e.time) {
                        continue;
                    }
                    self.key_release(e.detail)
                }
                Event::ButtonPress(e) => match button_code(e.detail) {
                    // Buttons do not repeat; a second press of a held one is ignored.
                    Some(code) if !self.matcher.is_held(code) => {
                        if self.grab_key.is_none() && !self.matcher.any_button_held() {
                            self.sync_held_keys();
                        }
                        self.matcher.on_key(code, 1)
                    }
                    _ => Vec::new(),
                },
                Event::ButtonRelease(e) => match button_code(e.detail) {
                    Some(code) => self.matcher.on_key(code, 0),
                    None => Vec::new(),
                },
                _ => Vec::new(),
            };
            if self.send(events).is_err() {
                return Some("the daemon stopped".into());
            }
        }
    }

    /// Wait for the next event. A release outside a grab is not reported,
    /// so the keymap is watched while keys held at the start are still down.
    fn next_event(&mut self) -> Result<Event, ConnectionError> {
        while !self.down_at_start.is_empty() {
            // Asked before reading the queue: a repeat sent before the
            // release is then handled while the key still counts as held.
            let down = keys_down(&self.conn);
            if let Some(event) = self.conn.poll_for_event()? {
                return Ok(event);
            }
            self.down_at_start.retain(|code| down.contains(code));
            std::thread::sleep(Duration::from_millis(10));
        }
        self.conn.wait_for_event()
    }

    fn send(&self, events: Vec<HotkeyEvent>) -> Result<(), ()> {
        for event in events {
            self.tx
                .send(ShortcutMessage::Hotkey(event))
                .map_err(|_| ())?;
        }
        Ok(())
    }

    fn key_press(&mut self, keycode: u8) -> Vec<HotkeyEvent> {
        let Some(code) = linux_code(keycode) else {
            return Vec::new();
        };
        let mut value = match self.grab_key {
            // A registered combination went down and the grab starts: the
            // modifiers (and other keys) held before it were not reported.
            None => {
                self.grab_key = Some(code);
                self.sync_held_keys();
                1
            }
            // During the grab: a press of a key that is down is a repeat.
            Some(_) if self.matcher.is_held(code) => 2,
            Some(_) => 1,
        };
        if self.down_at_start.contains(&code) {
            value = 2;
        }
        self.matcher.on_key(code, value)
    }

    fn sync_held_keys(&mut self) {
        self.matcher.sync_keys(keys_down(&self.conn));
    }

    fn key_release(&mut self, keycode: u8) -> Vec<HotkeyEvent> {
        let Some(code) = linux_code(keycode) else {
            return Vec::new();
        };
        if self.grab_key == Some(code) {
            self.grab_key = None;
        }
        self.down_at_start.remove(&code);
        self.matcher.on_key(code, 0)
    }

    /// Without detectable auto-repeat a held key repeats as a release
    /// followed at once by a press with the same time stamp; such a pair is
    /// dropped. Returns whether the release at hand is one.
    fn is_repeat(&mut self, keycode: u8, time: u32) -> bool {
        if self.detectable {
            return false;
        }
        match self.conn.poll_for_event() {
            Ok(Some(Event::KeyPress(next))) if next.detail == keycode && next.time == time => true,
            Ok(next) => {
                self.pending = next;
                false
            }
            Err(_) => false,
        }
    }
}

/// Linux codes of the keys the X server reports as down; none if it cannot say.
fn keys_down(conn: &RustConnection) -> Vec<u16> {
    match conn.query_keymap().map(|c| c.reply()) {
        Ok(Ok(keymap)) => pressed_codes(&keymap.keys),
        _ => Vec::new(),
    }
}

/// Linux codes of the keys set in an X key bitmap (`QueryKeymap`).
fn pressed_codes(keys: &[u8]) -> Vec<u16> {
    keys.iter()
        .enumerate()
        .flat_map(|(byte, bits)| {
            (0..8)
                .filter(move |bit| bits & (1 << bit) != 0)
                .filter_map(move |bit| u8::try_from(byte * 8 + bit).ok())
        })
        .filter_map(linux_code)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    const CONTROL: u16 = 1 << 2;
    const SHIFT: u16 = 1 << 0;
    const MOD1: u16 = 1 << 3;
    const MOD2: u16 = 1 << 4;
    const MOD4: u16 = 1 << 6;
    const MOD5: u16 = 1 << 7;

    /// A typical layout with AltGr: right alt is Mod5, not Mod1.
    fn modmap(code: u16) -> Option<u16> {
        match code {
            29 | 97 => Some(CONTROL),
            42 | 54 => Some(SHIFT),
            56 => Some(MOD1),
            100 => Some(MOD5),
            125 | 126 => Some(MOD4),
            69 => Some(MOD2),
            _ => None,
        }
    }

    fn grabs(shortcut: &str) -> Vec<Grab> {
        grabs_for(&Shortcut::parse(shortcut).unwrap(), &modmap, MOD2)
    }

    fn key(keycode: u8) -> Detail {
        Detail::Key(keycode)
    }

    /// The four lock states of one combination.
    fn with_locks(d: Detail, mask: u16) -> Vec<Grab> {
        let mut v = vec![
            (d, mask),
            (d, mask | LOCK_MASK),
            (d, mask | MOD2),
            (d, mask | LOCK_MASK | MOD2),
        ];
        v.sort();
        v
    }

    #[test]
    fn plain_key_is_grabbed_with_all_lock_states() {
        // F9 = code 67 -> X keycode 75.
        assert_eq!(grabs("f9"), with_locks(key(75), 0));
    }

    #[test]
    fn modifiers_become_the_mask() {
        // space = code 57 -> keycode 65.
        let g = grabs("ctrl+shift+space");
        assert_eq!(g, with_locks(key(65), CONTROL | SHIFT));
        assert!(grabs("super+d").contains(&(key(40), MOD4)));
    }

    #[test]
    fn generic_alt_covers_alt_and_altgr() {
        let g = grabs("alt+space");
        assert_eq!(g.len(), 8);
        assert!(g.contains(&(key(65), MOD1)) && g.contains(&(key(65), MOD5)));
        // Side-specific modifiers only produce their own mask.
        let g = grabs("ralt+space");
        assert!(g.contains(&(key(65), MOD5)) && !g.contains(&(key(65), MOD1)));
    }

    #[test]
    fn a_single_modifier_is_grabbed_without_other_modifiers() {
        // right ctrl = code 97 -> keycode 105.
        assert_eq!(grabs("right_ctrl"), with_locks(key(105), 0));
    }

    #[test]
    fn modifier_only_shortcuts_grab_each_key_with_the_others_held() {
        // right alt = code 100 -> keycode 108.
        let mut expected = with_locks(key(105), MOD5);
        expected.extend(with_locks(key(108), CONTROL));
        expected.sort();
        assert_eq!(grabs("right_ctrl+right_alt"), expected);
        let g = grabs("ctrl+super");
        // Either ctrl with super held, either super with ctrl held.
        for keycode in [37, 105] {
            assert!(g.contains(&(key(keycode), MOD4)));
        }
        for keycode in [133, 134] {
            assert!(g.contains(&(key(keycode), CONTROL)));
        }
        assert_eq!(g.len(), 16);
    }

    #[test]
    fn a_key_with_altgr_is_grabbed_by_keycode_with_its_modifier() {
        // m = code 50 -> keycode 58, whatever symbol AltGr+m types.
        assert_eq!(grabs("right_alt+m"), with_locks(key(58), MOD5));
    }

    #[test]
    fn mouse_buttons_become_pointer_buttons() {
        assert_eq!(grabs("mouse4"), with_locks(Detail::Button(8), 0));
        assert_eq!(grabs("ctrl+mouse5"), with_locks(Detail::Button(9), CONTROL));
        assert_eq!(grabs("mouse_middle")[0], (Detail::Button(2), 0));
        for code in [BTN_LEFT, BTN_MIDDLE, BTN_RIGHT, BTN_SIDE, BTN_TASK] {
            assert_eq!(button_code(x_button(code).unwrap()), Some(code));
        }
    }

    #[test]
    fn missing_modifiers_leave_only_what_can_be_grabbed() {
        let none = |_: u16| None;
        assert!(grabs_for(&Shortcut::parse("ctrl+a").unwrap(), &none, 0).is_empty());
        // Without modifiers no mapping is needed; a missing NumLock just collapses the set.
        assert_eq!(
            grabs_for(&Shortcut::parse("f9").unwrap(), &none, 0),
            vec![(key(75), 0), (key(75), LOCK_MASK)]
        );
        // Right alt not mapped: right ctrl can still be grabbed with nothing else held.
        let no_altgr = |code: u16| if code == 100 { None } else { modmap(code) };
        let g = grabs_for(
            &Shortcut::parse("right_ctrl+right_alt").unwrap(),
            &no_altgr,
            MOD2,
        );
        assert_eq!(g, with_locks(key(108), CONTROL));
    }

    #[test]
    fn keys_beyond_the_x_keycode_range_are_unsupported() {
        let unsupported = |s: &str| unsupported_key(&Shortcut::parse(s).unwrap());
        assert!(unsupported("f9").is_none());
        assert!(unsupported("ctrl+mouse5").is_none());
        assert!(unsupported("right_ctrl+right_alt").is_none());
        let micmute = unsupported("key_micmute").unwrap();
        assert!(micmute.contains("key_micmute"), "{micmute}");
        assert!(unsupported("btn_trigger").is_some());
    }

    #[test]
    fn key_bitmaps_become_linux_codes() {
        let mut keys = vec![0u8; 32];
        // X keycode 105 (right ctrl) and 65 (space).
        keys[105 / 8] |= 1 << (105 % 8);
        keys[65 / 8] |= 1 << (65 % 8);
        let mut codes = pressed_codes(&keys);
        codes.sort();
        assert_eq!(codes, vec![57, 97]);
    }
}
