//! The transcripts delivered lately: the last one, which `diktat last`
//! delivers again, and a few before it, which `diktat history` lists and
//! `diktat last N` delivers again.
//!
//! The daemon keeps them in memory and, so that they survive a restart or a
//! crash, in one file in the user's runtime directory
//! (`$XDG_RUNTIME_DIR/diktat/history`, private and in memory: gone after
//! logout or reboot). Without a runtime directory they are kept in memory
//! only; the text never reaches a disk.
//!
//! The last transcript stays until the next one replaces it. The ones before
//! it are kept as `output.history` says: so many, for so long. Those past
//! that are forgotten when a transcript is added, when the daemon starts,
//! when the history is read, and while the daemon waits.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::config::HistoryConfig;
use crate::status::write_atomic;

/// A transcript as it was delivered: after clean-up, post-processing and the
/// text filter, without the trailing space of `output.append_trailing_space`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Transcript {
    /// When it was delivered, in seconds since the Unix epoch.
    #[serde(default)]
    pub time: i64,
    /// The profile it was dictated with.
    pub profile: String,
    pub text: String,
}

/// The seconds since the Unix epoch now.
pub fn now() -> i64 {
    jiff::Timestamp::now().as_second()
}

#[derive(Debug)]
pub struct History {
    /// `output.keep_last`: whether anything is kept.
    keep_last: bool,
    config: HistoryConfig,
    file: Option<PathBuf>,
    /// Newest first: the last transcript, then the ones before it.
    entries: Vec<Transcript>,
    /// Whether the last write failed, so that a failure is logged once.
    write_failed: bool,
}

impl History {
    /// Kept in `file` (and memory) when `keep_last`; what a daemon before
    /// this one kept there is read back, as of `now`. Not kept: an existing
    /// file is removed.
    pub fn open(keep_last: bool, config: HistoryConfig, file: Option<&Path>, now: i64) -> History {
        let mut history = History {
            keep_last,
            config,
            file: None,
            entries: Vec::new(),
            write_failed: false,
        };
        let Some(file) = file else {
            if keep_last {
                log::info!(
                    "XDG_RUNTIME_DIR is not set: the transcripts are kept in memory only, \
                     until the daemon stops"
                );
            }
            return history;
        };
        // The file of a version that kept the last transcript alone.
        let legacy = file.with_file_name("last");
        if !keep_last {
            remove(file);
            remove(&legacy);
            return history;
        }
        history.file = Some(file.to_path_buf());
        match read(file) {
            Some(entries) => {
                history.entries = entries;
                remove(&legacy);
            }
            None => {
                if let Some(mut last) = read_legacy(&legacy) {
                    // It does not say when it was delivered: as good as now.
                    last.time = now;
                    history.entries.push(last);
                    history.write();
                    remove(&legacy);
                }
            }
        }
        history.prune(now);
        history
    }

    /// Whether transcripts are kept at all (`output.keep_last`).
    pub fn is_kept(&self) -> bool {
        self.keep_last
    }

    /// Whether no transcript before the last one is kept
    /// (`output.history.keep: 0`).
    pub fn keeps_only_the_last(&self) -> bool {
        self.config.keep == 0
    }

    /// `text` was delivered for `profile` at `now`: it is the last
    /// transcript now, and the one that was is the first before it. Empty
    /// text replaces nothing. A file that cannot be written is logged; the
    /// transcripts are still kept in memory.
    pub fn add(&mut self, profile: &str, text: &str, now: i64) {
        if !self.keep_last || text.is_empty() {
            return;
        }
        self.entries.insert(
            0,
            Transcript {
                time: now,
                profile: profile.to_string(),
                text: text.to_string(),
            },
        );
        self.forget_old(now);
        self.write();
    }

    /// Forget the transcripts before the last one that are past
    /// `output.history` as of `now`.
    pub fn prune(&mut self, now: i64) {
        if self.forget_old(now) {
            self.write();
        }
    }

    /// The transcripts kept, newest first: [`History::last`], then the ones
    /// before it. [`History::prune`] first, so that none is past its age.
    pub fn entries(&self) -> &[Transcript] {
        &self.entries
    }

    /// The last transcript delivered.
    pub fn last(&self) -> Option<&Transcript> {
        self.entries.first()
    }

    /// Forget every transcript, the last one too. Returns how many there were.
    pub fn clear(&mut self) -> usize {
        let count = self.entries.len();
        self.entries.clear();
        if let Some(file) = &self.file {
            remove(file);
        }
        count
    }

    /// Drop the transcripts before the last one that are too many or too
    /// old; whether any went.
    fn forget_old(&mut self, now: i64) -> bool {
        let before = self.entries.len();
        self.entries.truncate(self.config.keep.saturating_add(1));
        if let Some(max_age) = self.config.max_age_secs() {
            let mut index = 0;
            self.entries.retain(|t| {
                index += 1;
                // A time ahead of now (the clock went back) is no age.
                index == 1 || now.saturating_sub(t.time) < max_age
            });
        }
        self.entries.len() != before
    }

    fn write(&mut self) {
        let Some(file) = &self.file else { return };
        if self.entries.is_empty() {
            remove(file);
            return;
        }
        let written = serde_json::to_vec(&self.entries)
            .map_err(std::io::Error::other)
            .and_then(|json| write_atomic(file, &json));
        match written {
            Ok(()) => self.write_failed = false,
            Err(e) if self.write_failed => log::debug!("cannot write {}: {e}", file.display()),
            Err(e) => {
                log::warn!(
                    "cannot write {}, the transcripts will not survive a restart: {e}",
                    file.display()
                );
                self.write_failed = true;
            }
        }
    }
}

fn remove(file: &Path) {
    match std::fs::remove_file(file) {
        Ok(()) => log::debug!("removed {}", file.display()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => log::warn!("cannot remove {}: {e}", file.display()),
    }
}

/// The transcripts in `file`, newest first; `None` when there is no file.
/// A file that holds no transcripts is logged and removed, so that it is
/// reported once.
fn read(file: &Path) -> Option<Vec<Transcript>> {
    let bytes = match std::fs::read(file) {
        Ok(bytes) => bytes,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return None,
        Err(e) => {
            log::warn!(
                "cannot read the transcripts kept in {}: {e}",
                file.display()
            );
            return None;
        }
    };
    match serde_json::from_slice::<Vec<Transcript>>(&bytes) {
        Ok(mut entries) => {
            entries.retain(|t| !t.text.is_empty());
            log::debug!(
                "read {} transcript(s) back from {}",
                entries.len(),
                file.display()
            );
            Some(entries)
        }
        Err(e) => {
            log::warn!(
                "{} holds no transcripts ({e}); it is replaced",
                file.display()
            );
            remove(file);
            None
        }
    }
}

/// The transcript in the file of a version that kept the last one alone.
fn read_legacy(file: &Path) -> Option<Transcript> {
    let bytes = std::fs::read(file).ok()?;
    match serde_json::from_slice::<Transcript>(&bytes) {
        Ok(t) if !t.text.is_empty() => {
            log::debug!("read the last transcript back from {}", file.display());
            Some(t)
        }
        _ => None,
    }
}

/// `text` on one line of at most `max` characters, for a list: line breaks,
/// tabs and other control characters become spaces, runs of them one, and
/// a longer text ends with `…`.
pub fn one_line(text: &str, max: usize) -> String {
    let words = text
        .split(|c: char| c.is_whitespace() || c.is_control())
        .filter(|word| !word.is_empty());
    let mut line = String::new();
    for word in words {
        if !line.is_empty() {
            line.push(' ');
        }
        line.push_str(word);
    }
    if line.chars().count() <= max {
        return line;
    }
    let mut short: String = line.chars().take(max.saturating_sub(1)).collect();
    short.truncate(short.trim_end().len());
    short.push('…');
    short
}

/// When a transcript was delivered, for a list, in `zone`: the time of day
/// on the day `now` is in, else the date too.
pub fn when(time: i64, now: i64, zone: &jiff::tz::TimeZone) -> String {
    let at = |secs| jiff::Timestamp::from_second(secs).map(|t| t.to_zoned_datetime(zone.clone()));
    match (at(time), at(now)) {
        (Ok(then), Ok(now)) if then.date() == now.date() => then.strftime("%H:%M").to_string(),
        (Ok(then), _) => then.strftime("%Y-%m-%d %H:%M").to_string(),
        (Err(_), _) => "?".to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;

    const HOUR: i64 = 3600;
    /// A fixed moment, so that no test depends on the clock.
    const NOW: i64 = 1_800_000_000;

    fn mode(path: &Path) -> u32 {
        std::fs::metadata(path).unwrap().permissions().mode() & 0o777
    }

    fn config(keep: usize, max_age_hours: Option<u64>) -> HistoryConfig {
        HistoryConfig {
            keep,
            max_age_hours,
        }
    }

    /// The texts kept, newest first.
    fn texts(history: &History) -> Vec<&str> {
        history.entries().iter().map(|t| t.text.as_str()).collect()
    }

    fn names(dir: &Path) -> Vec<String> {
        let mut names: Vec<_> = std::fs::read_dir(dir)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        names.sort();
        names
    }

    #[test]
    fn transcripts_are_kept_newest_first_and_the_newest_is_the_last() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("run/diktat/history");
        let mut history = History::open(true, config(5, None), Some(&file), NOW);
        assert_eq!(history.last(), None);
        assert!(history.entries().is_empty());
        assert!(!file.exists());

        history.add("fast", "first words", NOW);
        history.add("notes", "Second, with\na line break.", NOW + 1);
        // Empty text is not a transcript.
        history.add("fast", "", NOW + 2);
        history.add("fast", "third words", NOW + 3);
        assert_eq!(
            texts(&history),
            ["third words", "Second, with\na line break.", "first words"]
        );
        let last = history.last().unwrap();
        assert_eq!(last, &history.entries()[0]);
        assert_eq!((last.profile.as_str(), last.time), ("fast", NOW + 3));
        assert_eq!(history.entries()[1].profile, "notes");
    }

    #[test]
    fn the_history_survives_a_restart_in_one_private_file() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("run/diktat/history");
        let mut history = History::open(true, config(5, Some(24)), Some(&file), NOW);
        history.add("fast", "first words", NOW);
        history.add("notes", "second words", NOW + 1);
        let kept = history.entries().to_vec();
        // Private, whatever the umask.
        assert_eq!(mode(&file), 0o600);
        assert_eq!(mode(file.parent().unwrap()), 0o700);
        assert_eq!(
            names(file.parent().unwrap()),
            ["history"],
            "one file, no temporary file left"
        );

        // The next daemon finds them.
        drop(history);
        let history = History::open(true, config(5, Some(24)), Some(&file), NOW + 2);
        assert_eq!(history.entries(), kept);
    }

    #[test]
    fn only_so_many_transcripts_are_kept_before_the_last() {
        let mut history = History::open(true, config(2, None), None, NOW);
        for (i, text) in ["one", "two", "three", "four"].iter().enumerate() {
            history.add("fast", text, NOW + i as i64);
        }
        assert_eq!(texts(&history), ["four", "three", "two"]);

        // 0 keeps the last one only.
        let mut history = History::open(true, config(0, None), None, NOW);
        history.add("fast", "one", NOW);
        history.add("fast", "two", NOW + 1);
        assert_eq!(texts(&history), ["two"]);
    }

    #[test]
    fn transcripts_before_the_last_are_forgotten_at_their_age() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("history");
        let mut history = History::open(true, config(10, Some(2)), Some(&file), NOW);
        history.add("fast", "oldest", NOW);
        history.add("fast", "older", NOW + HOUR);
        history.add("fast", "newest", NOW + 2 * HOUR - 1);
        assert_eq!(texts(&history), ["newest", "older", "oldest"]);

        // A new transcript: the one 2 h old goes.
        history.add("fast", "latest", NOW + 2 * HOUR);
        assert_eq!(texts(&history), ["latest", "newest", "older"]);

        // While nothing happens they go at their age, from the file too.
        history.prune(NOW + 3 * HOUR - 1);
        assert_eq!(texts(&history), ["latest", "newest", "older"]);
        history.prune(NOW + 3 * HOUR);
        assert_eq!(texts(&history), ["latest", "newest"]);
        let reopened = History::open(true, config(10, None), Some(&file), NOW);
        assert_eq!(texts(&reopened), ["latest", "newest"]);

        // The last transcript stays whatever its age, as `diktat last` keeps it.
        history.prune(NOW + 100 * HOUR);
        assert_eq!(texts(&history), ["latest"]);

        // No age limit.
        let mut history = History::open(true, config(10, None), None, NOW);
        history.add("fast", "old", NOW);
        history.add("fast", "new", NOW + 1);
        history.prune(NOW + 10_000 * HOUR);
        assert_eq!(texts(&history), ["new", "old"]);
    }

    #[test]
    fn a_new_daemon_forgets_what_got_too_old_or_too_many_meanwhile() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("history");
        let mut history = History::open(true, config(10, None), Some(&file), NOW);
        for (i, text) in ["one", "two", "three", "four"].iter().enumerate() {
            history.add("fast", text, NOW + i as i64 * HOUR);
        }
        drop(history);

        // Started 2 h after the last one, with a smaller history.
        let history = History::open(true, config(2, Some(4)), Some(&file), NOW + 5 * HOUR);
        assert_eq!(texts(&history), ["four", "three"]);
        let reopened = History::open(true, config(10, None), Some(&file), NOW);
        assert_eq!(texts(&reopened), ["four", "three"], "the file too");
    }

    #[test]
    fn switched_off_nothing_is_kept_and_old_files_go() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("history");
        let legacy = dir.path().join("last");
        let mut history = History::open(true, config(5, None), Some(&file), NOW);
        history.add("fast", "secret words", NOW);
        history.add("fast", "more secret words", NOW + 1);
        std::fs::write(&legacy, r#"{"profile":"fast","text":"old secret"}"#).unwrap();

        let mut history = History::open(false, config(5, None), Some(&file), NOW);
        assert!(!file.exists(), "the transcripts kept before are removed");
        assert!(!legacy.exists());
        history.add("fast", "new words", NOW + 2);
        assert!(!history.is_kept());
        assert_eq!(history.last(), None);
        assert!(history.entries().is_empty());
        assert!(!file.exists());
    }

    #[test]
    fn without_a_file_they_are_kept_in_memory() {
        let mut history = History::open(true, config(5, None), None, NOW);
        history.add("fast", "one", NOW);
        history.add("fast", "two", NOW + 1);
        assert_eq!(texts(&history), ["two", "one"]);
        let mut off = History::open(false, config(5, None), None, NOW);
        off.add("fast", "words", NOW);
        assert!(off.entries().is_empty());
    }

    #[test]
    fn clear_forgets_every_transcript_and_the_file() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("history");
        let mut history = History::open(true, config(5, None), Some(&file), NOW);
        history.add("fast", "one", NOW);
        history.add("fast", "two", NOW + 1);
        assert_eq!(history.clear(), 2);
        assert_eq!(history.last(), None);
        assert!(!file.exists());
        assert_eq!(history.clear(), 0);
        // And it goes on.
        history.add("fast", "three", NOW + 2);
        assert_eq!(texts(&history), ["three"]);
        let reopened = History::open(true, config(5, None), Some(&file), NOW);
        assert_eq!(texts(&reopened), ["three"]);
    }

    #[test]
    fn a_file_that_holds_no_transcripts_is_dropped_and_replaced() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("history");
        for junk in [
            "",
            "not json",
            "[1]",
            r#"{"profile":"fast","text":"an object"}"#,
            r#"[{"time":1,"profile":"fast","text":"cut off"#,
        ] {
            std::fs::write(&file, junk).unwrap();
            let mut history = History::open(true, config(5, None), Some(&file), NOW);
            assert!(history.entries().is_empty(), "{junk:?}");
            assert!(!file.exists(), "{junk:?}: dropped, so it is reported once");
            history.add("fast", "words", NOW);
            let history = History::open(true, config(5, None), Some(&file), NOW);
            assert_eq!(texts(&history), ["words"], "{junk:?}");
        }
        // Entries without text are no transcripts; the others stay.
        std::fs::write(
            &file,
            r#"[{"time":2,"profile":"fast","text":""},{"time":1,"profile":"fast","text":"kept"}]"#,
        )
        .unwrap();
        let history = History::open(true, config(5, None), Some(&file), NOW);
        assert_eq!(texts(&history), ["kept"]);
    }

    #[test]
    fn the_last_transcript_of_an_earlier_version_is_taken_over() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("history");
        let legacy = dir.path().join("last");
        std::fs::write(&legacy, r#"{"profile":"notes","text":"from before"}"#).unwrap();
        let history = History::open(true, config(5, Some(1)), Some(&file), NOW);
        let expected = Transcript {
            time: NOW,
            profile: "notes".into(),
            text: "from before".into(),
        };
        assert_eq!(history.entries(), std::slice::from_ref(&expected));
        assert!(!legacy.exists(), "one file holds it now");
        assert_eq!(mode(&file), 0o600);
        let history = History::open(true, config(5, Some(1)), Some(&file), NOW + 1);
        assert_eq!(history.entries(), [expected]);
    }

    #[test]
    fn a_file_that_cannot_be_written_still_keeps_the_transcripts_in_memory() {
        let dir = tempfile::tempdir().unwrap();
        // A file where the directory should be.
        let blocker = dir.path().join("diktat");
        std::fs::write(&blocker, "").unwrap();
        let mut history = History::open(true, config(5, None), Some(&blocker.join("history")), NOW);
        history.add("fast", "words", NOW);
        assert!(history.write_failed);
        history.add("fast", "again", NOW + 1);
        assert_eq!(texts(&history), ["again", "words"]);
    }

    #[test]
    fn a_list_shows_each_transcript_on_one_short_line() {
        assert_eq!(one_line("plain words", 20), "plain words");
        assert_eq!(
            one_line("  Line one.\n\n\tLine\r\ntwo.\u{1b}[31m ", 40),
            "Line one. Line two. [31m"
        );
        assert_eq!(one_line("exactly ten", 11), "exactly ten");
        assert_eq!(one_line("one two three four", 9), "one two…");
        assert_eq!(one_line("one two three four", 10), "one two t…");
        assert_eq!(one_line("äöü äöü äöü", 6), "äöü ä…");
        assert_eq!(one_line("", 10), "");
    }

    #[test]
    fn a_list_shows_the_time_of_day_and_the_date_of_another_day() {
        let utc = jiff::tz::TimeZone::UTC;
        // 2027-01-15 08:00:00 UTC.
        let morning = 1_800_000_000 - 1_800_000_000 % 86_400 + 8 * HOUR;
        assert_eq!(when(morning, morning + 5 * HOUR, &utc), "08:00");
        assert_eq!(
            when(morning - 9 * HOUR - 60, morning, &utc),
            "2027-01-14 22:59"
        );
        // The day is the day where the user is.
        let ahead = jiff::tz::TimeZone::fixed(jiff::tz::offset(2));
        assert_eq!(when(morning - 9 * HOUR - 60, morning, &ahead), "00:59");
        assert_eq!(when(i64::MAX, morning, &utc), "?");
    }
}
