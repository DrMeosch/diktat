//! Shortcut parsing and matching.
//!
//! Everything here works on plain Linux key codes (`u16`), so the matching
//! logic is independent of real input devices and fully unit-testable.

use std::collections::BTreeSet;
use std::fmt;
use std::str::FromStr;

use anyhow::{bail, Result};
use evdev::KeyCode;

const LEFT_CTRL: u16 = 29;
const RIGHT_CTRL: u16 = 97;
const LEFT_SHIFT: u16 = 42;
const RIGHT_SHIFT: u16 = 54;
const LEFT_ALT: u16 = 56;
const RIGHT_ALT: u16 = 100;
const LEFT_SUPER: u16 = 125;
const RIGHT_SUPER: u16 = 126;

/// Linux codes from here on are buttons (`BTN_*`), below it keyboard keys.
pub const FIRST_BUTTON: u16 = 0x100;

/// Every key that counts as a modifier when deciding whether "extra"
/// modifiers are held.
pub const MODIFIER_CODES: [u16; 8] = [
    LEFT_CTRL,
    RIGHT_CTRL,
    LEFT_SHIFT,
    RIGHT_SHIFT,
    LEFT_ALT,
    RIGHT_ALT,
    LEFT_SUPER,
    RIGHT_SUPER,
];

/// One logical key: any of `codes` satisfies it (`ctrl` = left or right).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KeySpec {
    pub name: String,
    pub codes: Vec<u16>,
}

impl KeySpec {
    fn new(name: &str, codes: &[u16]) -> KeySpec {
        KeySpec {
            name: name.to_string(),
            codes: codes.to_vec(),
        }
    }

    fn is_modifier(&self) -> bool {
        self.codes.iter().all(|c| MODIFIER_CODES.contains(c))
    }

    fn overlaps(&self, other: &KeySpec) -> bool {
        self.codes.iter().any(|c| other.codes.contains(c))
    }

    fn satisfied_by(&self, held: &BTreeSet<u16>) -> bool {
        self.codes.iter().any(|c| held.contains(c))
    }
}

/// A parsed shortcut such as `ctrl+shift+space`: zero or more modifiers plus
/// one trigger key. The trigger may itself be a modifier (`ctrl+super`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Shortcut {
    pub modifiers: Vec<KeySpec>,
    pub trigger: KeySpec,
}

impl fmt::Display for Shortcut {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for m in &self.modifiers {
            write!(f, "{}+", m.name)?;
        }
        write!(f, "{}", self.trigger.name)
    }
}

impl Shortcut {
    pub fn parse(text: &str) -> Result<Shortcut> {
        let tokens: Vec<String> = text
            .split('+')
            .map(|t| t.trim().to_ascii_lowercase())
            .collect();
        if tokens.iter().any(String::is_empty) {
            bail!("invalid shortcut `{text}`: empty key name (write keys as `ctrl+space`)");
        }
        let mut specs = Vec::with_capacity(tokens.len());
        for t in &tokens {
            match key_spec(t) {
                Some(s) => specs.push(s),
                None => bail!("invalid shortcut `{text}`: unknown key `{t}`"),
            }
        }
        let trigger = specs.pop().expect("at least one token");
        for m in &specs {
            if !m.is_modifier() {
                bail!(
                    "invalid shortcut `{text}`: `{}` is not a modifier; only the last key may be a regular key",
                    m.name
                );
            }
            if m.overlaps(&trigger) {
                bail!("invalid shortcut `{text}`: `{}` is used twice", m.name);
            }
        }
        for (i, a) in specs.iter().enumerate() {
            if specs[i + 1..].iter().any(|b| a.overlaps(b)) {
                bail!("invalid shortcut `{text}`: `{}` is used twice", a.name);
            }
        }
        Ok(Shortcut {
            modifiers: specs,
            trigger,
        })
    }

    /// Two shortcuts conflict when a single key press can trigger both.
    ///
    /// This is decided by the matcher's own rules (`satisfied` and
    /// `completed_by`) on every combination of the keys involved (at most
    /// ten), so the check cannot disagree with what the matcher does.
    ///
    /// `ctrl` and `lctrl+rctrl` conflict too: a `ctrl` key pressed while
    /// another modifier is down triggers nothing, and neither does releasing
    /// that modifier, so the second `ctrl` key then triggers both.
    pub fn conflicts_with(&self, other: &Shortcut) -> bool {
        let codes: Vec<u16> = self
            .codes()
            .chain(other.codes())
            .collect::<BTreeSet<u16>>()
            .into_iter()
            .collect();
        (1u32..1 << codes.len()).any(|mask| {
            let held: BTreeSet<u16> = codes
                .iter()
                .enumerate()
                .filter(|(i, _)| mask & (1 << i) != 0)
                .map(|(_, code)| *code)
                .collect();
            self.satisfied(&held)
                && other.satisfied(&held)
                && held
                    .iter()
                    .any(|code| self.completed_by(*code) && other.completed_by(*code))
        })
    }

    /// Does this shortcut hold every key of `other` and at least one more?
    /// `right_ctrl+right_alt` extends `right_ctrl`; pressing the extra key
    /// while the shorter shortcut is held turns it into the longer one.
    pub fn extends(&self, other: &Shortcut) -> bool {
        let mine: BTreeSet<u16> = self.codes().collect();
        let theirs: BTreeSet<u16> = other.codes().collect();
        theirs.is_subset(&mine) && theirs != mine
    }

    /// Every key code this shortcut can involve.
    pub fn codes(&self) -> impl Iterator<Item = u16> + '_ {
        self.modifiers
            .iter()
            .chain(std::iter::once(&self.trigger))
            .flat_map(|k| k.codes.iter().copied())
    }

    fn member(&self, code: u16) -> bool {
        self.codes().any(|c| c == code)
    }

    /// Can pressing `code` be the key press that triggers this shortcut?
    /// Regular shortcuts fire when the trigger key goes down; modifier-only
    /// shortcuts fire whichever of their keys goes down last.
    fn completed_by(&self, code: u16) -> bool {
        if self.trigger.is_modifier() {
            self.member(code)
        } else {
            self.trigger.codes.contains(&code)
        }
    }

    fn satisfied(&self, held: &BTreeSet<u16>) -> bool {
        self.trigger.satisfied_by(held)
            && self.modifiers.iter().all(|m| m.satisfied_by(held))
            && held
                .iter()
                .filter(|c| MODIFIER_CODES.contains(c))
                .all(|c| self.member(*c))
    }
}

fn key_spec(token: &str) -> Option<KeySpec> {
    let t = token.replace(['_', '-', ' '], "");
    let spec = match t.as_str() {
        "ctrl" | "control" => KeySpec::new("ctrl", &[LEFT_CTRL, RIGHT_CTRL]),
        "lctrl" | "leftctrl" | "lcontrol" | "leftcontrol" => KeySpec::new("lctrl", &[LEFT_CTRL]),
        "rctrl" | "rightctrl" | "rcontrol" | "rightcontrol" => KeySpec::new("rctrl", &[RIGHT_CTRL]),
        "shift" => KeySpec::new("shift", &[LEFT_SHIFT, RIGHT_SHIFT]),
        "lshift" | "leftshift" => KeySpec::new("lshift", &[LEFT_SHIFT]),
        "rshift" | "rightshift" => KeySpec::new("rshift", &[RIGHT_SHIFT]),
        "alt" | "option" => KeySpec::new("alt", &[LEFT_ALT, RIGHT_ALT]),
        "lalt" | "leftalt" => KeySpec::new("lalt", &[LEFT_ALT]),
        "ralt" | "rightalt" | "altgr" => KeySpec::new("ralt", &[RIGHT_ALT]),
        "super" | "meta" | "win" | "windows" | "cmd" | "mod4" => {
            KeySpec::new("super", &[LEFT_SUPER, RIGHT_SUPER])
        }
        "lsuper" | "leftsuper" | "lmeta" | "leftmeta" => KeySpec::new("lsuper", &[LEFT_SUPER]),
        "rsuper" | "rightsuper" | "rmeta" | "rightmeta" => KeySpec::new("rsuper", &[RIGHT_SUPER]),
        _ => {
            let code = plain_key_code(&t)?;
            KeySpec::new(token, &[code])
        }
    };
    Some(spec)
}

/// Friendly aliases first, then the kernel's own `KEY_*` / `BTN_*` names.
fn plain_key_code(t: &str) -> Option<u16> {
    let alias = match t {
        "esc" | "escape" => "KEY_ESC",
        "enter" | "return" => "KEY_ENTER",
        "del" | "delete" => "KEY_DELETE",
        "ins" | "insert" => "KEY_INSERT",
        "pgup" | "pageup" => "KEY_PAGEUP",
        "pgdn" | "pgdown" | "pagedown" => "KEY_PAGEDOWN",
        "caps" | "capslock" => "KEY_CAPSLOCK",
        "scrolllock" => "KEY_SCROLLLOCK",
        "numlock" => "KEY_NUMLOCK",
        "print" | "printscreen" | "prtsc" | "sysrq" => "KEY_SYSRQ",
        "menu" | "compose" => "KEY_COMPOSE",
        "period" | "dot" => "KEY_DOT",
        "equal" | "equals" => "KEY_EQUAL",
        "grave" | "backtick" => "KEY_GRAVE",
        "quote" | "apostrophe" => "KEY_APOSTROPHE",
        "bracketleft" | "leftbrace" | "leftbracket" => "KEY_LEFTBRACE",
        "bracketright" | "rightbrace" | "rightbracket" => "KEY_RIGHTBRACE",
        "mouse4" | "mouseback" => "BTN_SIDE",
        "mouse5" | "mouseforward" => "BTN_EXTRA",
        "mousemiddle" => "BTN_MIDDLE",
        _ => "",
    };
    if !alias.is_empty() {
        return KeyCode::from_str(alias).ok().map(|k| k.code());
    }
    let upper = t.to_ascii_uppercase();
    if upper.starts_with("KEY") || upper.starts_with("BTN") {
        // Full kernel name, written as `key_f13` / `KEYF13` / `btn_side`.
        let (prefix, rest) = upper.split_at(3);
        if let Ok(k) = KeyCode::from_str(&format!("{prefix}_{rest}")) {
            return Some(k.code());
        }
    }
    KeyCode::from_str(&format!("KEY_{upper}"))
        .ok()
        .map(|k| k.code())
}

/// What the matcher reports; the index is the binding's position in the list
/// given to [`Matcher::new`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HotkeyEvent {
    Pressed(usize),
    Released(usize),
}

/// Tracks held keys (across all keyboards) and turns raw key events into
/// shortcut press/release events.
#[derive(Debug)]
pub struct Matcher {
    bindings: Vec<Shortcut>,
    held: BTreeSet<u16>,
    active: Vec<bool>,
}

impl Matcher {
    pub fn new(bindings: Vec<Shortcut>) -> Matcher {
        let active = vec![false; bindings.len()];
        Matcher {
            bindings,
            held: BTreeSet::new(),
            active,
        }
    }

    /// Is `code` held down as far as the matcher knows?
    pub fn is_held(&self, code: u16) -> bool {
        self.held.contains(&code)
    }

    /// Is any mouse button held as far as the matcher knows?
    pub fn any_button_held(&self) -> bool {
        self.held.iter().any(|code| *code >= FIRST_BUTTON)
    }

    /// Replace the held keyboard keys (codes below [`FIRST_BUTTON`]) with
    /// `keys`, for example the keys the X server reports as down when a
    /// shortcut grab starts. Only keys that matter for matching are kept:
    /// those of the bindings and the modifiers. Held mouse buttons stay.
    pub fn sync_keys(&mut self, keys: impl IntoIterator<Item = u16>) {
        let wanted: BTreeSet<u16> = self
            .bindings
            .iter()
            .flat_map(|b| b.codes())
            .chain(MODIFIER_CODES)
            .collect();
        self.held.retain(|code| *code >= FIRST_BUTTON);
        self.held.extend(
            keys.into_iter()
                .filter(|code| *code < FIRST_BUTTON && wanted.contains(code)),
        );
    }

    /// Feed one key event. `value` follows evdev: 1 = press, 0 = release,
    /// 2 = auto-repeat (ignored).
    pub fn on_key(&mut self, code: u16, value: i32) -> Vec<HotkeyEvent> {
        let mut events = Vec::new();
        match value {
            1 => {
                self.held.insert(code);
                for (i, b) in self.bindings.iter().enumerate() {
                    if self.active[i] {
                        continue;
                    }
                    if b.completed_by(code) && b.satisfied(&self.held) {
                        self.active[i] = true;
                        events.push(HotkeyEvent::Pressed(i));
                    }
                }
            }
            0 => {
                self.held.remove(&code);
                for (i, b) in self.bindings.iter().enumerate() {
                    if !self.active[i] || !b.member(code) {
                        continue;
                    }
                    let still_down = b.trigger.satisfied_by(&self.held)
                        && b.modifiers.iter().all(|m| m.satisfied_by(&self.held));
                    if !still_down {
                        self.active[i] = false;
                        events.push(HotkeyEvent::Released(i));
                    }
                }
            }
            _ => {}
        }
        events
    }

    /// Forget all held keys (the keyboard source went away); active shortcuts are released.
    pub fn reset(&mut self) -> Vec<HotkeyEvent> {
        self.held.clear();
        let mut events = Vec::new();
        for (i, a) in self.active.iter_mut().enumerate() {
            if *a {
                *a = false;
                events.push(HotkeyEvent::Released(i));
            }
        }
        events
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use HotkeyEvent::{Pressed, Released};

    const SPACE: u16 = 57;
    const A: u16 = 30;
    const F9: u16 = 67;

    fn sc(s: &str) -> Shortcut {
        Shortcut::parse(s).unwrap()
    }

    #[test]
    fn parses_common_shortcuts() {
        let s = sc("Ctrl + Shift + Space");
        assert_eq!(s.modifiers.len(), 2);
        assert_eq!(s.trigger.codes, vec![SPACE]);
        assert_eq!(s.to_string(), "ctrl+shift+space");

        assert_eq!(sc("f9").trigger.codes, vec![F9]);
        assert_eq!(sc("F13").trigger.codes, vec![183]);
        assert_eq!(sc("a").trigger.codes, vec![A]);
        assert_eq!(sc("1").trigger.codes, vec![2]);
        assert_eq!(sc("esc").trigger.codes, vec![1]);
        assert_eq!(sc("pause").trigger.codes, vec![119]);
        assert_eq!(sc("scroll_lock").trigger.codes, vec![70]);
        assert_eq!(sc("right_ctrl").trigger.codes, vec![RIGHT_CTRL]);
        assert_eq!(sc("altgr").trigger.codes, vec![RIGHT_ALT]);
        assert_eq!(sc("key_f13").trigger.codes, vec![183]);
        assert_eq!(sc("KEY_MICMUTE").trigger.codes, vec![248]);
        assert_eq!(sc("mouse4").trigger.codes, vec![0x113]);
        assert_eq!(sc("btn_extra").trigger.codes, vec![0x114]);
        assert_eq!(sc("super+alt+d").modifiers.len(), 2);
        // Modifier-only shortcut: last key is the trigger.
        let m = sc("ctrl+super");
        assert_eq!(m.trigger.codes, vec![LEFT_SUPER, RIGHT_SUPER]);
    }

    #[test]
    fn rejects_bad_shortcuts() {
        for bad in [
            "",
            "ctrl+",
            "+space",
            "ctrl+bogus",
            "a+b",
            "ctrl+ctrl",
            "ctrl+lctrl+a",
            "shift+rshift",
        ] {
            assert!(Shortcut::parse(bad).is_err(), "`{bad}` should be rejected");
        }
    }

    #[test]
    fn conflicts() {
        assert!(sc("ctrl+space").conflicts_with(&sc("control+SPACE")));
        assert!(sc("ctrl+space").conflicts_with(&sc("lctrl+space")));
        assert!(sc("shift+ctrl+space").conflicts_with(&sc("ctrl+shift+space")));
        assert!(!sc("ctrl+space").conflicts_with(&sc("ctrl+shift+space")));
        assert!(!sc("ctrl+space").conflicts_with(&sc("alt+space")));
        assert!(!sc("lctrl+space").conflicts_with(&sc("rctrl+space")));
        assert!(!sc("f9").conflicts_with(&sc("f10")));
    }

    fn matcher(list: &[&str]) -> Matcher {
        Matcher::new(list.iter().map(|s| sc(s)).collect())
    }

    /// Ground truth for conflicts, taken from the matcher itself: is there a
    /// sequence of key presses and releases after which one key press
    /// triggers both shortcuts? Every state the matcher can get into (the
    /// keys held and the shortcuts active) is visited once. All modifier
    /// keys take part, because one that belongs to neither shortcut still
    /// keeps both from triggering while it is down.
    fn one_press_fires_both(a: &str, b: &str) -> bool {
        let keys: BTreeSet<u16> = sc(a)
            .codes()
            .chain(sc(b).codes())
            .chain(MODIFIER_CODES)
            .collect();
        let mut seen = BTreeSet::new();
        let mut todo = vec![matcher(&[a, b])];
        while let Some(state) = todo.pop() {
            if !seen.insert((state.held.clone(), state.active.clone())) {
                continue;
            }
            for key in &keys {
                let mut m = Matcher {
                    bindings: state.bindings.clone(),
                    held: state.held.clone(),
                    active: state.active.clone(),
                };
                let press = !m.held.contains(key);
                let events = m.on_key(*key, i32::from(press));
                if press && events.len() == 2 {
                    return true;
                }
                todo.push(m);
            }
        }
        false
    }

    #[test]
    fn conflicts_are_what_one_key_press_can_trigger() {
        let pairs = [
            // The same keys in another order.
            ("ctrl+space", "control+SPACE", true),
            ("shift+ctrl+space", "ctrl+shift+space", true),
            // Modifier-only shortcuts fire whichever key completes them, so
            // the order they are written in does not tell them apart.
            ("ctrl+super", "super+ctrl", true),
            ("ctrl+shift+alt", "alt+ctrl+shift", true),
            ("lctrl+shift", "shift+ctrl", true),
            // A generic modifier is satisfied by either of its keys, and by both.
            ("ctrl+space", "lctrl+space", true),
            ("ctrl+space", "lctrl+rctrl+space", true),
            // Pressed after another modifier, the first key triggers nothing,
            // and neither does releasing that modifier; the second key of
            // the pair then triggers both.
            ("ctrl", "lctrl+rctrl", true),
            ("shift", "lshift+rshift", true),
            // Different triggers, different modifiers, or one more modifier.
            ("f9", "f10", false),
            ("ctrl+space", "alt+space", false),
            ("ctrl+space", "ctrl+shift+space", false),
            ("lctrl+space", "rctrl+space", false),
            ("lctrl+space", "lctrl+rctrl+space", false),
            ("lctrl+rctrl+space", "ctrl+shift+space", false),
            ("ctrl+super", "ctrl+alt", false),
            ("ctrl+super", "ctrl+super+d", false),
            ("right_ctrl", "ctrl+space", false),
        ];
        for (a, b, expected) in pairs {
            assert_eq!(one_press_fires_both(a, b), expected, "`{a}` with `{b}`");
            // Whichever shortcut is looked at first.
            assert_eq!(sc(a).conflicts_with(&sc(b)), expected, "`{a}` vs `{b}`");
            assert_eq!(sc(b).conflicts_with(&sc(a)), expected, "`{b}` vs `{a}`");
        }
    }

    #[test]
    fn one_press_can_trigger_a_modifier_and_its_two_sided_pair() {
        let mut m = matcher(&["ctrl", "lctrl+rctrl"]);
        // Pressed one after the other, each key triggers one shortcut.
        assert_eq!(m.on_key(LEFT_CTRL, 1), vec![Pressed(0)]);
        assert_eq!(m.on_key(RIGHT_CTRL, 1), vec![Pressed(1)]);
        assert_eq!(m.on_key(RIGHT_CTRL, 0), vec![Released(1)]);
        assert_eq!(m.on_key(LEFT_CTRL, 0), vec![Released(0)]);
        // With shift down the first key triggers nothing, and neither does
        // releasing shift, so the second key triggers both.
        assert_eq!(m.on_key(LEFT_SHIFT, 1), vec![]);
        assert_eq!(m.on_key(LEFT_CTRL, 1), vec![]);
        assert_eq!(m.on_key(LEFT_SHIFT, 0), vec![]);
        assert_eq!(m.on_key(RIGHT_CTRL, 1), vec![Pressed(0), Pressed(1)]);
    }

    #[test]
    fn press_and_release_single_key() {
        let mut m = matcher(&["f9"]);
        assert_eq!(m.on_key(F9, 1), vec![Pressed(0)]);
        assert_eq!(m.on_key(F9, 2), vec![]); // auto-repeat
        assert_eq!(m.on_key(F9, 0), vec![Released(0)]);
        assert_eq!(m.on_key(F9, 0), vec![]);
    }

    #[test]
    fn modifiers_must_match_exactly() {
        let mut m = matcher(&["ctrl+space", "ctrl+shift+space"]);
        // Plain space: nothing.
        assert_eq!(m.on_key(SPACE, 1), vec![]);
        assert_eq!(m.on_key(SPACE, 0), vec![]);
        // ctrl+space fires only binding 0.
        assert_eq!(m.on_key(LEFT_CTRL, 1), vec![]);
        assert_eq!(m.on_key(SPACE, 1), vec![Pressed(0)]);
        assert_eq!(m.on_key(SPACE, 0), vec![Released(0)]);
        // With shift also held only binding 1 fires.
        assert_eq!(m.on_key(RIGHT_SHIFT, 1), vec![]);
        assert_eq!(m.on_key(SPACE, 1), vec![Pressed(1)]);
        // Releasing a required modifier releases the shortcut.
        assert_eq!(m.on_key(RIGHT_SHIFT, 0), vec![Released(1)]);
        assert_eq!(m.on_key(SPACE, 0), vec![]);
        assert_eq!(m.on_key(LEFT_CTRL, 0), vec![]);
    }

    #[test]
    fn extra_modifier_blocks_and_other_keys_do_not() {
        let mut m = matcher(&["ctrl+space"]);
        m.on_key(LEFT_CTRL, 1);
        m.on_key(LEFT_ALT, 1);
        assert_eq!(m.on_key(SPACE, 1), vec![]);
        m.on_key(SPACE, 0);
        m.on_key(LEFT_ALT, 0);
        // A non-modifier key held at the same time is fine.
        m.on_key(A, 1);
        assert_eq!(m.on_key(SPACE, 1), vec![Pressed(0)]);
        // Extra keys pressed while active do not release it.
        assert_eq!(m.on_key(LEFT_SHIFT, 1), vec![]);
        assert_eq!(m.on_key(LEFT_SHIFT, 0), vec![]);
        assert_eq!(m.on_key(SPACE, 0), vec![Released(0)]);
    }

    #[test]
    fn either_side_modifier_and_swapping_sides() {
        let mut m = matcher(&["ctrl+space"]);
        m.on_key(RIGHT_CTRL, 1);
        assert_eq!(m.on_key(SPACE, 1), vec![Pressed(0)]);
        // Second ctrl goes down, first goes up: still held.
        m.on_key(LEFT_CTRL, 1);
        assert_eq!(m.on_key(RIGHT_CTRL, 0), vec![]);
        assert_eq!(m.on_key(LEFT_CTRL, 0), vec![Released(0)]);
    }

    #[test]
    fn side_specific_modifier() {
        let mut m = matcher(&["rctrl+space"]);
        m.on_key(LEFT_CTRL, 1);
        assert_eq!(m.on_key(SPACE, 1), vec![]);
        m.on_key(SPACE, 0);
        m.on_key(LEFT_CTRL, 0);
        m.on_key(RIGHT_CTRL, 1);
        assert_eq!(m.on_key(SPACE, 1), vec![Pressed(0)]);
    }

    #[test]
    fn modifier_only_shortcut_in_any_order() {
        let mut m = matcher(&["ctrl+super"]);
        m.on_key(LEFT_CTRL, 1);
        assert_eq!(m.on_key(LEFT_SUPER, 1), vec![Pressed(0)]);
        assert_eq!(m.on_key(LEFT_CTRL, 0), vec![Released(0)]);
        m.on_key(LEFT_SUPER, 0);
        // Reverse order.
        m.on_key(LEFT_SUPER, 1);
        assert_eq!(m.on_key(LEFT_CTRL, 1), vec![Pressed(0)]);
        assert_eq!(m.on_key(LEFT_SUPER, 0), vec![Released(0)]);
    }

    #[test]
    fn single_modifier_as_trigger() {
        let mut m = matcher(&["right_ctrl"]);
        assert_eq!(m.on_key(LEFT_CTRL, 1), vec![]);
        m.on_key(LEFT_CTRL, 0);
        assert_eq!(m.on_key(RIGHT_CTRL, 1), vec![Pressed(0)]);
        assert_eq!(m.on_key(RIGHT_CTRL, 0), vec![Released(0)]);
    }

    #[test]
    fn regular_trigger_must_be_pressed_last() {
        let mut m = matcher(&["ctrl+space"]);
        m.on_key(SPACE, 1);
        assert_eq!(m.on_key(LEFT_CTRL, 1), vec![]);
    }

    #[test]
    fn reset_releases_active_bindings() {
        let mut m = matcher(&["f9", "ctrl+space"]);
        m.on_key(F9, 1);
        assert_eq!(m.reset(), vec![Released(0)]);
        assert_eq!(m.reset(), vec![]);
        // Held state was cleared, so the key can fire again.
        assert_eq!(m.on_key(F9, 1), vec![Pressed(0)]);
    }

    #[test]
    fn synced_keys_count_as_held_and_unrelated_keys_are_dropped() {
        let mut m = matcher(&["ctrl+space", "mouse4"]);
        m.on_key(0x113, 1);
        // Ctrl went down before the matcher saw any event; A is not watched.
        m.sync_keys([LEFT_CTRL, A, RIGHT_SHIFT]);
        assert!(m.is_held(LEFT_CTRL) && m.is_held(RIGHT_SHIFT));
        assert!(!m.is_held(A));
        assert!(m.is_held(0x113), "a held mouse button is kept");
        // Shift is held as well, so ctrl+space does not fire.
        assert_eq!(m.on_key(SPACE, 1), vec![]);
        m.on_key(SPACE, 0);
        m.sync_keys([LEFT_CTRL]);
        assert_eq!(m.on_key(SPACE, 1), vec![Pressed(0)]);
    }

    #[test]
    fn longer_shortcuts_extend_the_ones_they_contain() {
        assert!(sc("right_ctrl+right_alt").extends(&sc("right_ctrl")));
        assert!(sc("ctrl+shift+space").extends(&sc("ctrl+space")));
        assert!(!sc("right_ctrl").extends(&sc("right_ctrl+right_alt")));
        assert!(!sc("right_ctrl").extends(&sc("rctrl")));
        assert!(!sc("ralt+m").extends(&sc("right_ctrl")));
        assert!(!sc("lctrl+ralt").extends(&sc("ctrl")));
    }

    #[test]
    fn a_joining_key_triggers_the_longer_shortcut_while_the_shorter_stays_down() {
        let mut m = matcher(&["right_ctrl", "right_ctrl+right_alt", "right_alt+m"]);
        assert_eq!(m.on_key(RIGHT_CTRL, 1), vec![Pressed(0)]);
        assert_eq!(m.on_key(RIGHT_ALT, 1), vec![Pressed(1)]);
        // Releasing either key releases the longer shortcut.
        assert_eq!(m.on_key(RIGHT_ALT, 0), vec![Released(1)]);
        assert_eq!(m.on_key(RIGHT_CTRL, 0), vec![Released(0)]);
        // The other way round only the longer one fires.
        assert_eq!(m.on_key(RIGHT_ALT, 1), vec![]);
        assert_eq!(m.on_key(RIGHT_CTRL, 1), vec![Pressed(1)]);
        assert_eq!(m.on_key(RIGHT_CTRL, 0), vec![Released(1)]);
        // right_alt alone triggers nothing; with m it is the third shortcut.
        assert_eq!(m.on_key(50, 1), vec![Pressed(2)]);
        assert_eq!(m.on_key(50, 0), vec![Released(2)]);
        assert_eq!(m.on_key(RIGHT_ALT, 0), vec![]);
    }
}
