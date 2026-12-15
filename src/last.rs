//! The last transcript delivered, which `diktat last` delivers again.
//!
//! The daemon keeps it in memory and, so that it survives a restart or a
//! crash, in a file in the user's runtime directory
//! (`$XDG_RUNTIME_DIR/diktat/last`, private and in memory: it is gone after
//! logout or reboot). Without a runtime directory it is kept in memory only;
//! the text never reaches a disk. Every new transcript replaces the last one.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::status::write_atomic;

/// A transcript as it was delivered: after clean-up and post-processing,
/// without the trailing space of `output.append_trailing_space`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Transcript {
    /// The profile it was dictated with.
    pub profile: String,
    pub text: String,
}

/// What [`LastTranscript::get`] finds.
#[derive(Debug, PartialEq, Eq)]
pub enum Kept<'a> {
    /// `output.keep_last` is off.
    Off,
    /// Nothing was delivered yet.
    Nothing,
    Transcript(&'a Transcript),
}

#[derive(Debug)]
pub struct LastTranscript {
    keep: bool,
    file: Option<PathBuf>,
    current: Option<Transcript>,
    /// Whether the last write failed, so that a failure is logged once.
    write_failed: bool,
}

impl LastTranscript {
    /// Kept in `file` (and memory) when `keep`; what a daemon before this
    /// one kept there is read back. Not kept: an existing file is removed.
    pub fn open(keep: bool, file: Option<&Path>) -> LastTranscript {
        let mut last = LastTranscript {
            keep,
            file: None,
            current: None,
            write_failed: false,
        };
        let Some(file) = file else {
            if keep {
                log::info!(
                    "XDG_RUNTIME_DIR is not set: the last transcript is kept in memory \
                     only, until the daemon stops"
                );
            }
            return last;
        };
        if keep {
            last.current = read(file);
            last.file = Some(file.to_path_buf());
        } else {
            match std::fs::remove_file(file) {
                Ok(()) => log::debug!("removed the last transcript ({})", file.display()),
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                Err(e) => log::warn!("cannot remove {}: {e}", file.display()),
            }
        }
        last
    }

    /// `text` was delivered for `profile`: it is the last transcript now.
    /// Empty text replaces nothing. A file that cannot be written is
    /// logged; the transcript is still kept in memory.
    pub fn set(&mut self, profile: &str, text: &str) {
        if !self.keep || text.is_empty() {
            return;
        }
        let transcript = Transcript {
            profile: profile.to_string(),
            text: text.to_string(),
        };
        if let Some(file) = &self.file {
            let written = serde_json::to_vec(&transcript)
                .map_err(std::io::Error::other)
                .and_then(|json| write_atomic(file, &json));
            match written {
                Ok(()) => self.write_failed = false,
                Err(e) if self.write_failed => {
                    log::debug!("cannot write {}: {e}", file.display())
                }
                Err(e) => {
                    log::warn!(
                        "cannot write {}, the last transcript will not survive a restart: {e}",
                        file.display()
                    );
                    self.write_failed = true;
                }
            }
        }
        self.current = Some(transcript);
    }

    pub fn get(&self) -> Kept<'_> {
        match &self.current {
            _ if !self.keep => Kept::Off,
            None => Kept::Nothing,
            Some(t) => Kept::Transcript(t),
        }
    }
}

/// The transcript in `file`; a missing or unreadable file holds none.
fn read(file: &Path) -> Option<Transcript> {
    let bytes = match std::fs::read(file) {
        Ok(bytes) => bytes,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return None,
        Err(e) => {
            log::warn!("cannot read the last transcript: {e}");
            return None;
        }
    };
    match serde_json::from_slice::<Transcript>(&bytes) {
        Ok(t) if !t.text.is_empty() => {
            log::debug!("read the last transcript back from {}", file.display());
            Some(t)
        }
        Ok(_) => None,
        Err(e) => {
            log::warn!("{} holds no transcript ({e}); ignored", file.display());
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;

    fn mode(path: &Path) -> u32 {
        std::fs::metadata(path).unwrap().permissions().mode() & 0o777
    }

    fn transcript(profile: &str, text: &str) -> Transcript {
        Transcript {
            profile: profile.into(),
            text: text.into(),
        }
    }

    #[test]
    fn the_last_transcript_is_replaced_by_the_next_and_survives_a_restart() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("run/diktat/last");
        let mut last = LastTranscript::open(true, Some(&file));
        assert_eq!(last.get(), Kept::Nothing);
        assert!(!file.exists());

        last.set("fast", "first words");
        last.set("notes", "Second, with\na line break.");
        // Empty text is not a transcript.
        last.set("fast", "");
        let expected = transcript("notes", "Second, with\na line break.");
        assert_eq!(last.get(), Kept::Transcript(&expected));
        // Private, whatever the umask.
        assert_eq!(mode(&file), 0o600);
        assert_eq!(mode(file.parent().unwrap()), 0o700);
        let names: Vec<_> = std::fs::read_dir(file.parent().unwrap())
            .unwrap()
            .map(|e| e.unwrap().file_name())
            .collect();
        assert_eq!(names, ["last"], "one transcript, no temporary file left");

        // The next daemon finds it.
        drop(last);
        let last = LastTranscript::open(true, Some(&file));
        assert_eq!(last.get(), Kept::Transcript(&expected));
    }

    #[test]
    fn switched_off_nothing_is_kept_and_an_old_file_goes() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("last");
        LastTranscript::open(true, Some(&file)).set("fast", "secret words");
        assert!(file.exists());

        let mut last = LastTranscript::open(false, Some(&file));
        assert!(!file.exists(), "the transcript kept before is removed");
        last.set("fast", "more words");
        assert_eq!(last.get(), Kept::Off);
        assert!(!file.exists());
    }

    #[test]
    fn without_a_file_it_is_kept_in_memory() {
        let mut last = LastTranscript::open(true, None);
        last.set("fast", "words");
        assert_eq!(last.get(), Kept::Transcript(&transcript("fast", "words")));
        assert_eq!(LastTranscript::open(false, None).get(), Kept::Off);
    }

    #[test]
    fn a_file_that_holds_no_transcript_is_ignored_and_replaced() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("last");
        for junk in ["", "not json", r#"{"profile":"fast","text":""}"#, "[1]"] {
            std::fs::write(&file, junk).unwrap();
            let mut last = LastTranscript::open(true, Some(&file));
            assert_eq!(last.get(), Kept::Nothing, "{junk:?}");
            last.set("fast", "words");
            let last = LastTranscript::open(true, Some(&file));
            assert_eq!(last.get(), Kept::Transcript(&transcript("fast", "words")));
        }
    }

    #[test]
    fn a_file_that_cannot_be_written_still_keeps_the_transcript_in_memory() {
        let dir = tempfile::tempdir().unwrap();
        // A file where the directory should be.
        let blocker = dir.path().join("diktat");
        std::fs::write(&blocker, "").unwrap();
        let mut last = LastTranscript::open(true, Some(&blocker.join("last")));
        last.set("fast", "words");
        assert!(last.write_failed);
        assert_eq!(last.get(), Kept::Transcript(&transcript("fast", "words")));
        last.set("fast", "again");
        assert_eq!(last.get(), Kept::Transcript(&transcript("fast", "again")));
    }
}
