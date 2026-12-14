//! Decides when a recording starts and stops.
//!
//! A pure state machine: inputs are shortcut presses/releases, control
//! commands and clock ticks; outputs are [`Action`]s for the daemon to carry
//! out. No audio, no threads, so every activation rule is unit-tested here.

use std::time::{Duration, Instant};

use crate::config::Activation;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Input {
    /// A profile's shortcut went down / up.
    Press {
        profile: usize,
    },
    Release {
        profile: usize,
    },
    /// `diktat toggle`, SIGUSR2: start, or stop whatever is recording.
    Toggle {
        profile: usize,
    },
    /// `diktat start` / `diktat stop`.
    Start {
        profile: usize,
    },
    Stop,
    /// Cancel shortcut or `diktat cancel`.
    Cancel,
    /// Periodic clock tick (enforces the maximum recording length).
    Tick,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Action {
    StartRecording {
        profile: usize,
    },
    /// The running recording now belongs to `profile`: a longer shortcut
    /// went down while a shorter one it contains was held.
    TakeOverRecording {
        from: usize,
        profile: usize,
    },
    /// Stop and transcribe with the profile that started the recording.
    StopRecording {
        profile: usize,
    },
    /// Throw the running recording away.
    DiscardRecording {
        profile: usize,
    },
    /// Abort queued and in-flight transcriptions.
    CancelJobs,
}

/// Activation settings of one profile.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProfileRule {
    pub activation: Activation,
    pub hold_threshold: Duration,
    /// Profiles whose shortcut this profile's shortcut extends by more keys
    /// (`right_ctrl+right_alt` extends `right_ctrl`). Pressed while one of
    /// them is held, this shortcut takes over its recording.
    pub extends: Vec<usize>,
}

#[derive(Debug, Clone, Copy)]
struct Recording {
    profile: usize,
    started: Instant,
    /// Locked recordings ignore key releases and end on the next press.
    locked: bool,
}

#[derive(Debug)]
pub struct Coordinator {
    rules: Vec<ProfileRule>,
    max_recording: Duration,
    recording: Option<Recording>,
}

impl Coordinator {
    pub fn new(rules: Vec<ProfileRule>, max_recording: Duration) -> Coordinator {
        Coordinator {
            rules,
            max_recording,
            recording: None,
        }
    }

    /// Profile index of the running recording, if any.
    pub fn recording(&self) -> Option<usize> {
        self.recording.map(|r| r.profile)
    }

    /// The daemon could not start the recording it was asked to start.
    pub fn recording_failed(&mut self) {
        self.recording = None;
    }

    pub fn handle(&mut self, input: Input, now: Instant) -> Vec<Action> {
        match input {
            Input::Press { profile } => self.on_press(profile, now),
            Input::Release { profile } => self.on_release(profile, now),
            Input::Toggle { profile } => match self.recording {
                Some(_) => self.stop(),
                None => self.start(profile, now, true),
            },
            Input::Start { profile } => match self.recording {
                Some(_) => Vec::new(),
                None => self.start(profile, now, true),
            },
            Input::Stop => self.stop(),
            Input::Cancel => {
                let mut actions = Vec::new();
                if let Some(rec) = self.recording.take() {
                    actions.push(Action::DiscardRecording {
                        profile: rec.profile,
                    });
                }
                actions.push(Action::CancelJobs);
                actions
            }
            Input::Tick => match self.recording {
                Some(rec) if now.duration_since(rec.started) >= self.max_recording => self.stop(),
                _ => Vec::new(),
            },
        }
    }

    fn start(&mut self, profile: usize, now: Instant, locked: bool) -> Vec<Action> {
        if profile >= self.rules.len() {
            return Vec::new();
        }
        self.recording = Some(Recording {
            profile,
            started: now,
            locked,
        });
        vec![Action::StartRecording { profile }]
    }

    fn stop(&mut self) -> Vec<Action> {
        match self.recording.take() {
            Some(rec) => vec![Action::StopRecording {
                profile: rec.profile,
            }],
            None => Vec::new(),
        }
    }

    fn on_press(&mut self, profile: usize, now: Instant) -> Vec<Action> {
        let Some(rule) = self.rules.get(profile) else {
            return Vec::new();
        };
        let locked = rule.activation == Activation::Toggle;
        match self.recording {
            None => self.start(profile, now, locked),
            // Any shortcut ends a locked (toggled) recording; it is
            // transcribed with the profile that started it.
            Some(rec) if rec.locked => self.stop(),
            // The keys of the held shortcut plus more: the speaker is still
            // reaching for the longer chord, so the recording is its profile's.
            Some(rec) if rule.extends.contains(&rec.profile) => {
                self.recording = Some(Recording {
                    profile,
                    started: rec.started,
                    locked,
                });
                vec![Action::TakeOverRecording {
                    from: rec.profile,
                    profile,
                }]
            }
            // A key is being held for another recording: ignore.
            Some(_) => Vec::new(),
        }
    }

    fn on_release(&mut self, profile: usize, now: Instant) -> Vec<Action> {
        let Some(rec) = self.recording else {
            return Vec::new();
        };
        if rec.profile != profile || rec.locked {
            return Vec::new();
        }
        let rule = &self.rules[profile];
        match rule.activation {
            Activation::Toggle => Vec::new(),
            Activation::PushToTalk => self.stop(),
            Activation::HoldOrToggle => {
                if now.duration_since(rec.started) >= rule.hold_threshold {
                    self.stop()
                } else {
                    // A tap: keep recording until the next press.
                    if let Some(r) = self.recording.as_mut() {
                        r.locked = true;
                    }
                    Vec::new()
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use Action::*;

    const HOLD: Duration = Duration::from_millis(300);

    fn coordinator(activations: &[Activation]) -> (Coordinator, Instant) {
        coordinator_with(activations, &[])
    }

    /// `extends` lists (profile, profile whose shortcut it extends).
    fn coordinator_with(
        activations: &[Activation],
        extends: &[(usize, usize)],
    ) -> (Coordinator, Instant) {
        let rules = activations
            .iter()
            .enumerate()
            .map(|(i, a)| ProfileRule {
                activation: *a,
                hold_threshold: HOLD,
                extends: extends
                    .iter()
                    .filter(|(longer, _)| *longer == i)
                    .map(|(_, shorter)| *shorter)
                    .collect(),
            })
            .collect();
        (
            Coordinator::new(rules, Duration::from_secs(60)),
            Instant::now(),
        )
    }

    fn ms(n: u64) -> Duration {
        Duration::from_millis(n)
    }

    #[test]
    fn push_to_talk_records_while_held() {
        let (mut c, t) = coordinator(&[Activation::PushToTalk]);
        assert_eq!(
            c.handle(Input::Press { profile: 0 }, t),
            vec![StartRecording { profile: 0 }]
        );
        assert_eq!(c.recording(), Some(0));
        // Even a very short hold stops on release.
        assert_eq!(
            c.handle(Input::Release { profile: 0 }, t + ms(50)),
            vec![StopRecording { profile: 0 }]
        );
        assert_eq!(c.recording(), None);
        assert_eq!(c.handle(Input::Release { profile: 0 }, t + ms(60)), vec![]);
    }

    #[test]
    fn toggle_ignores_release() {
        let (mut c, t) = coordinator(&[Activation::Toggle]);
        assert_eq!(
            c.handle(Input::Press { profile: 0 }, t),
            vec![StartRecording { profile: 0 }]
        );
        assert_eq!(c.handle(Input::Release { profile: 0 }, t + ms(900)), vec![]);
        assert_eq!(
            c.handle(Input::Press { profile: 0 }, t + ms(2000)),
            vec![StopRecording { profile: 0 }]
        );
        assert_eq!(
            c.handle(Input::Release { profile: 0 }, t + ms(2100)),
            vec![]
        );
        assert_eq!(c.recording(), None);
    }

    #[test]
    fn hold_or_toggle_long_hold_acts_like_push_to_talk() {
        let (mut c, t) = coordinator(&[Activation::HoldOrToggle]);
        c.handle(Input::Press { profile: 0 }, t);
        assert_eq!(
            c.handle(Input::Release { profile: 0 }, t + ms(300)),
            vec![StopRecording { profile: 0 }]
        );
    }

    #[test]
    fn hold_or_toggle_tap_locks_until_next_press() {
        let (mut c, t) = coordinator(&[Activation::HoldOrToggle]);
        c.handle(Input::Press { profile: 0 }, t);
        assert_eq!(c.handle(Input::Release { profile: 0 }, t + ms(120)), vec![]);
        assert_eq!(c.recording(), Some(0));
        assert_eq!(
            c.handle(Input::Press { profile: 0 }, t + ms(5000)),
            vec![StopRecording { profile: 0 }]
        );
        assert_eq!(
            c.handle(Input::Release { profile: 0 }, t + ms(5100)),
            vec![]
        );
        assert_eq!(c.recording(), None);
    }

    #[test]
    fn other_profile_key_is_ignored_while_holding() {
        let (mut c, t) = coordinator(&[Activation::PushToTalk, Activation::PushToTalk]);
        c.handle(Input::Press { profile: 0 }, t);
        assert_eq!(c.handle(Input::Press { profile: 1 }, t + ms(100)), vec![]);
        assert_eq!(c.handle(Input::Release { profile: 1 }, t + ms(200)), vec![]);
        assert_eq!(
            c.handle(Input::Release { profile: 0 }, t + ms(400)),
            vec![StopRecording { profile: 0 }]
        );
    }

    #[test]
    fn a_longer_shortcut_takes_over_the_recording_of_the_held_shorter_one() {
        use Activation::PushToTalk;
        // 0 = right_ctrl, 1 = right_ctrl+right_alt, 2 = right_alt+m
        let (mut c, t) = coordinator_with(&[PushToTalk, PushToTalk, PushToTalk], &[(1, 0)]);
        c.handle(Input::Press { profile: 0 }, t);
        assert_eq!(
            c.handle(Input::Press { profile: 1 }, t + ms(150)),
            vec![TakeOverRecording {
                from: 0,
                profile: 1
            }]
        );
        assert_eq!(c.recording(), Some(1));
        // Releasing right alt releases only the longer shortcut: it stops.
        assert_eq!(
            c.handle(Input::Release { profile: 1 }, t + ms(900)),
            vec![StopRecording { profile: 1 }]
        );
        assert_eq!(c.handle(Input::Release { profile: 0 }, t + ms(950)), vec![]);

        // Releasing right ctrl releases both; the stop is the longer one's.
        c.handle(Input::Press { profile: 0 }, t + ms(2000));
        c.handle(Input::Press { profile: 1 }, t + ms(2100));
        assert_eq!(
            c.handle(Input::Release { profile: 0 }, t + ms(2500)),
            vec![]
        );
        assert_eq!(
            c.handle(Input::Release { profile: 1 }, t + ms(2500)),
            vec![StopRecording { profile: 1 }]
        );

        // A shortcut that does not contain the held one changes nothing.
        c.handle(Input::Press { profile: 0 }, t + ms(3000));
        assert_eq!(c.handle(Input::Press { profile: 2 }, t + ms(3100)), vec![]);
        assert_eq!(c.recording(), Some(0));
    }

    #[test]
    fn a_tapped_recording_is_stopped_not_taken_over() {
        let (mut c, t) = coordinator_with(
            &[Activation::HoldOrToggle, Activation::PushToTalk],
            &[(1, 0)],
        );
        c.handle(Input::Press { profile: 0 }, t);
        c.handle(Input::Release { profile: 0 }, t + ms(100));
        assert_eq!(
            c.handle(Input::Press { profile: 1 }, t + ms(2000)),
            vec![StopRecording { profile: 0 }]
        );
    }

    #[test]
    fn any_shortcut_stops_a_locked_recording_with_its_original_profile() {
        let (mut c, t) = coordinator(&[Activation::Toggle, Activation::PushToTalk]);
        c.handle(Input::Press { profile: 0 }, t);
        assert_eq!(
            c.handle(Input::Press { profile: 1 }, t + ms(800)),
            vec![StopRecording { profile: 0 }]
        );
        // The release of that key must not start or stop anything.
        assert_eq!(c.handle(Input::Release { profile: 1 }, t + ms(900)), vec![]);
        assert_eq!(c.recording(), None);
    }

    #[test]
    fn each_profile_starts_its_own_recording() {
        let (mut c, t) = coordinator(&[Activation::PushToTalk, Activation::Toggle]);
        assert_eq!(
            c.handle(Input::Press { profile: 1 }, t),
            vec![StartRecording { profile: 1 }]
        );
        c.handle(Input::Press { profile: 1 }, t + ms(500));
        assert_eq!(
            c.handle(Input::Press { profile: 0 }, t + ms(900)),
            vec![StartRecording { profile: 0 }]
        );
    }

    #[test]
    fn control_commands() {
        let (mut c, t) = coordinator(&[Activation::PushToTalk]);
        assert_eq!(
            c.handle(Input::Toggle { profile: 0 }, t),
            vec![StartRecording { profile: 0 }]
        );
        // Started by command = locked: key release does nothing, start is a no-op.
        assert_eq!(c.handle(Input::Release { profile: 0 }, t + ms(500)), vec![]);
        assert_eq!(c.handle(Input::Start { profile: 0 }, t + ms(600)), vec![]);
        assert_eq!(
            c.handle(Input::Toggle { profile: 0 }, t + ms(700)),
            vec![StopRecording { profile: 0 }]
        );
        assert_eq!(c.handle(Input::Stop, t + ms(800)), vec![]);
        assert_eq!(
            c.handle(Input::Start { profile: 0 }, t + ms(900)),
            vec![StartRecording { profile: 0 }]
        );
        assert_eq!(
            c.handle(Input::Stop, t + ms(1000)),
            vec![StopRecording { profile: 0 }]
        );
        // Unknown profile index is ignored.
        assert_eq!(c.handle(Input::Toggle { profile: 9 }, t), vec![]);
        assert_eq!(c.handle(Input::Press { profile: 9 }, t), vec![]);
    }

    #[test]
    fn a_release_just_short_of_the_hold_threshold_is_a_tap() {
        let (mut c, t) = coordinator(&[Activation::HoldOrToggle]);
        c.handle(Input::Press { profile: 0 }, t);
        assert_eq!(c.handle(Input::Release { profile: 0 }, t + ms(299)), vec![]);
        assert_eq!(c.recording(), Some(0));
        // Tapped recordings also end at the maximum length.
        assert_eq!(
            c.handle(Input::Tick, t + Duration::from_secs(60)),
            vec![StopRecording { profile: 0 }]
        );
    }

    #[test]
    fn commands_and_shortcuts_mix() {
        let (mut c, t) = coordinator(&[Activation::PushToTalk, Activation::Toggle]);
        // `diktat stop` while the key is held: the later release means nothing.
        c.handle(Input::Press { profile: 0 }, t);
        assert_eq!(
            c.handle(Input::Stop, t + ms(100)),
            vec![StopRecording { profile: 0 }]
        );
        assert_eq!(c.handle(Input::Release { profile: 0 }, t + ms(200)), vec![]);

        // `diktat toggle other` stops a recording with the profile that started it.
        c.handle(Input::Press { profile: 1 }, t + ms(300));
        assert_eq!(
            c.handle(Input::Toggle { profile: 0 }, t + ms(400)),
            vec![StopRecording { profile: 1 }]
        );

        // A shortcut ends a recording that a command started.
        c.handle(Input::Start { profile: 0 }, t + ms(500));
        assert_eq!(
            c.handle(Input::Press { profile: 1 }, t + ms(600)),
            vec![StopRecording { profile: 0 }]
        );
        assert_eq!(c.recording(), None);
    }

    #[test]
    fn cancel_ends_a_toggled_recording_and_the_next_press_starts_afresh() {
        let (mut c, t) = coordinator(&[Activation::Toggle]);
        c.handle(Input::Press { profile: 0 }, t);
        c.handle(Input::Release { profile: 0 }, t + ms(50));
        assert_eq!(
            c.handle(Input::Cancel, t + ms(100)),
            vec![DiscardRecording { profile: 0 }, CancelJobs]
        );
        assert_eq!(
            c.handle(Input::Press { profile: 0 }, t + ms(200)),
            vec![StartRecording { profile: 0 }]
        );
    }

    #[test]
    fn cancel_discards_recording_and_jobs() {
        let (mut c, t) = coordinator(&[Activation::PushToTalk]);
        assert_eq!(c.handle(Input::Cancel, t), vec![CancelJobs]);
        c.handle(Input::Press { profile: 0 }, t);
        assert_eq!(
            c.handle(Input::Cancel, t + ms(100)),
            vec![DiscardRecording { profile: 0 }, CancelJobs]
        );
        // The key is still physically down; its release is now meaningless.
        assert_eq!(c.handle(Input::Release { profile: 0 }, t + ms(200)), vec![]);
    }

    #[test]
    fn tick_enforces_maximum_length() {
        let (mut c, t) = coordinator(&[Activation::Toggle]);
        assert_eq!(c.handle(Input::Tick, t), vec![]);
        c.handle(Input::Press { profile: 0 }, t);
        assert_eq!(c.handle(Input::Tick, t + Duration::from_secs(59)), vec![]);
        assert_eq!(
            c.handle(Input::Tick, t + Duration::from_secs(60)),
            vec![StopRecording { profile: 0 }]
        );
        assert_eq!(c.handle(Input::Tick, t + Duration::from_secs(61)), vec![]);
    }

    #[test]
    fn failed_start_returns_to_idle() {
        let (mut c, t) = coordinator(&[Activation::PushToTalk]);
        c.handle(Input::Press { profile: 0 }, t);
        c.recording_failed();
        assert_eq!(c.recording(), None);
        assert_eq!(c.handle(Input::Release { profile: 0 }, t + ms(500)), vec![]);
    }
}
