//! The text filter (`output.filter`): a program the text goes through after
//! clean-up and post-processing, before it is delivered. It gets the text on
//! stdin and prints the text to deliver on stdout.
//!
//! Whatever goes wrong with it, the dictation is not lost: [`apply`] returns
//! the reason, and the caller delivers the text unfiltered. Its errors never
//! hold the text.

use std::ffi::{CString, OsStr};
use std::io::{Read, Write};
use std::os::unix::ffi::OsStrExt;
use std::os::unix::process::{CommandExt, ExitStatusExt};
use std::path::{Path, PathBuf};
use std::process::{Command, ExitStatus, Stdio};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError};
use std::time::{Duration, Instant};

use anyhow::{anyhow, bail, Context, Result};

use crate::config::FilterConfig;
use crate::pipeline::reply_limit;
use crate::text;

/// Environment variable that tells the filter which profile the text is from.
pub const PROFILE_VAR: &str = "DIKTAT_PROFILE";

/// How long to wait for a killed filter to be reaped.
const REAP_WAIT: Duration = Duration::from_secs(2);

/// Run `input`, the text of `profile` as it would be delivered, through
/// `filter`. The result is cleaned like an LLM reply: one line without
/// control characters, or with its line breaks when `multi_line`.
pub fn apply(
    filter: &FilterConfig,
    profile: &str,
    input: &str,
    multi_line: bool,
) -> Result<String> {
    let limit = reply_limit(input);
    // A character takes at most four bytes in UTF-8.
    let output = run(&filter.command, filter.timeout(), profile, input, 4 * limit)?;
    let output =
        String::from_utf8(output).map_err(|_| anyhow!("it printed text that is not UTF-8"))?;
    let output = text::output_text(&output, multi_line);
    let length = output.chars().count();
    if output.is_empty() {
        bail!("it printed nothing");
    }
    if length > limit {
        bail!(
            "it printed {length} characters for a text of {}",
            input.chars().count()
        );
    }
    Ok(output)
}

enum Event {
    Output(std::io::Result<Vec<u8>>),
    Exit(std::io::Result<ExitStatus>),
}

/// Run `command` without a shell, `input` and a line break on its stdin,
/// and return what it printed on stdout. Its stderr goes where diktat's goes.
/// The program runs in a process group of its own: when it takes longer than
/// `timeout` or prints more than `max_output` bytes, the whole group is
/// killed, so nothing it started stays behind.
fn run(
    command: &[String],
    timeout: Duration,
    profile: &str,
    input: &str,
    max_output: usize,
) -> Result<Vec<u8>> {
    let (program, args) = command
        .split_first()
        .ok_or_else(|| anyhow!("no program to run"))?;
    let mut child = Command::new(program)
        .args(args)
        .env(PROFILE_VAR, profile)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit())
        .process_group(0)
        .spawn()
        .map_err(|e| match e.kind() {
            std::io::ErrorKind::NotFound => anyhow!("`{program}` was not found"),
            std::io::ErrorKind::PermissionDenied => {
                anyhow!("`{program}` cannot be run (not executable or not permitted)")
            }
            _ => anyhow!("cannot run `{program}`: {e}"),
        })?;
    let group = child.id() as libc::pid_t;
    let (mut stdin, mut stdout) = (
        child.stdin.take().expect("stdin is piped"),
        child.stdout.take().expect("stdout is piped"),
    );

    // Writing, reading and waiting happen on threads of their own: a filter
    // that prints while it reads would otherwise fill one pipe while diktat
    // waits on the other.
    let (tx, rx) = mpsc::channel();
    let input = format!("{input}\n");
    let output_tx = tx.clone();
    let threads = spawn("filter-input", move || {
        // A filter may exit without reading all of its input.
        let _ = stdin.write_all(input.as_bytes());
    })
    .and_then(|()| {
        spawn("filter-output", move || {
            let mut output = Vec::new();
            let read = (&mut stdout)
                .take(max_output as u64 + 1)
                .read_to_end(&mut output)
                .map(|_| output);
            let _ = output_tx.send(Event::Output(read));
        })
    })
    .and_then(|()| {
        spawn("filter-wait", move || {
            let _ = tx.send(Event::Exit(child.wait()));
        })
    });
    if let Err(e) = threads {
        kill_group(group, &rx);
        return Err(e);
    }

    let result = collect(&rx, Instant::now() + timeout, max_output);
    match result {
        Ok((output, status)) if status.success() => Ok(output),
        Ok((_, status)) => match (status.code(), status.signal()) {
            (Some(code), _) => bail!("it exited with status {code}"),
            (None, Some(signal)) => bail!("it was killed by signal {signal}"),
            (None, None) => bail!("it failed ({status})"),
        },
        Err(e) => {
            kill_group(group, &rx);
            match e {
                Stop::Timeout => bail!("it did not finish within {} ms", timeout.as_millis()),
                Stop::TooLong => bail!("it printed more than {max_output} bytes"),
                Stop::Failed(e) => Err(e),
            }
        }
    }
}

enum Stop {
    Timeout,
    TooLong,
    Failed(anyhow::Error),
}

/// The filter's output once it has closed stdout and exited.
fn collect(
    rx: &Receiver<Event>,
    deadline: Instant,
    max_output: usize,
) -> Result<(Vec<u8>, ExitStatus), Stop> {
    let (mut output, mut status) = (None, None);
    while output.is_none() || status.is_none() {
        let left = deadline.saturating_duration_since(Instant::now());
        match rx.recv_timeout(left) {
            Ok(Event::Output(Ok(bytes))) if bytes.len() > max_output => return Err(Stop::TooLong),
            Ok(Event::Output(read)) => {
                output = Some(
                    read.context("cannot read its output")
                        .map_err(Stop::Failed)?,
                )
            }
            Ok(Event::Exit(exit)) => {
                status = Some(exit.context("cannot wait for it").map_err(Stop::Failed)?)
            }
            Err(RecvTimeoutError::Timeout) => return Err(Stop::Timeout),
            Err(RecvTimeoutError::Disconnected) => {
                return Err(Stop::Failed(anyhow!("lost track of it")))
            }
        }
    }
    Ok((
        output.unwrap_or_default(),
        status.expect("loop ends with a status"),
    ))
}

/// Kill the filter's process group and wait briefly until the filter itself
/// is reaped, so that no zombie is left.
fn kill_group(group: libc::pid_t, rx: &Receiver<Event>) {
    // SAFETY: kill(2) with a negative pid signals a process group; it touches
    // no memory of this process.
    unsafe {
        libc::kill(-group, libc::SIGKILL);
    }
    let deadline = Instant::now() + REAP_WAIT;
    loop {
        let left = deadline.saturating_duration_since(Instant::now());
        match rx.recv_timeout(left) {
            Ok(Event::Exit(_)) | Err(_) => return,
            Ok(Event::Output(_)) => {}
        }
    }
}

fn spawn(name: &str, f: impl FnOnce() + Send + 'static) -> Result<()> {
    std::thread::Builder::new()
        .name(name.into())
        .spawn(f)
        .map(drop)
        .with_context(|| format!("cannot start thread {name}"))
}

/// Where `program` is found the way the filter or `external_script` runs
/// it: a path as it is, a name on `PATH`. An error says why it cannot run.
pub fn find_program(program: &Path) -> Result<PathBuf> {
    let path = if program.as_os_str().as_bytes().contains(&b'/') {
        program.to_path_buf()
    } else {
        let paths = std::env::var_os("PATH").unwrap_or_default();
        std::env::split_paths(&paths)
            .map(|dir| dir.join(program))
            .find(|candidate| candidate.is_file())
            .ok_or_else(|| anyhow!("`{}` was not found on PATH", program.display()))?
    };
    let meta = std::fs::metadata(&path).map_err(|e| match e.kind() {
        std::io::ErrorKind::NotFound => anyhow!("`{}` does not exist", path.display()),
        _ => anyhow!("cannot read `{}`: {e}", path.display()),
    })?;
    if !meta.is_file() {
        bail!("`{}` is not a file", path.display());
    }
    if !executable(path.as_os_str()) {
        bail!("`{}` is not executable", path.display());
    }
    Ok(path)
}

fn executable(path: &OsStr) -> bool {
    let Ok(path) = CString::new(path.as_bytes()) else {
        return false;
    };
    // SAFETY: `path` is a valid NUL-terminated string for the whole call.
    unsafe { libc::access(path.as_ptr(), libc::X_OK) == 0 }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;

    fn filter(script: &str, timeout_ms: u64) -> FilterConfig {
        FilterConfig {
            command: vec!["sh".into(), "-c".into(), script.into()],
            timeout_ms,
        }
    }

    fn apply_sh(script: &str, input: &str) -> Result<String> {
        apply(&filter(script, 5_000), "notes", input, false)
    }

    fn reason(result: Result<String>) -> String {
        format!("{:#}", result.unwrap_err())
    }

    #[test]
    fn the_text_goes_in_on_stdin_and_comes_back_on_stdout() {
        let out = apply_sh("sed 's/teh/the/g'", "teh cat and teh dog").unwrap();
        assert_eq!(out, "the cat and the dog");
        // The text comes as one line ending in a line break; the profile
        // is in the environment, and the arguments are passed as they are.
        let out = apply_sh(r#"od -c | head -1; echo "$DIKTAT_PROFILE""#, "hi").unwrap();
        assert!(out.contains("h i \\n") && out.ends_with("notes"), "{out}");
        let echo = FilterConfig {
            command: vec!["echo".into(), "$HOME; *".into()],
            timeout_ms: 5_000,
        };
        assert_eq!(apply(&echo, "p", "x", false).unwrap(), "$HOME; *");
    }

    #[test]
    fn the_output_follows_the_line_rule_of_the_profile() {
        let script = "printf 'Dear team,\\r\\n\\n\\nthe \\033build\\tis green.\\n'";
        let one_line = apply(&filter(script, 5_000), "p", "x", false).unwrap();
        assert_eq!(one_line, "Dear team, the build is green.");
        let multi_line = apply(&filter(script, 5_000), "p", "x", true).unwrap();
        assert_eq!(multi_line, "Dear team,\n\nthe build is green.");
    }

    #[test]
    fn a_failing_filter_says_why_without_the_text() {
        let text = "secret words";
        for (script, expected) in [
            ("cat >/dev/null; exit 3", "exited with status 3"),
            ("kill -9 $$", "killed by signal 9"),
            ("cat >/dev/null", "printed nothing"),
            ("printf ' \\n\\t\\n'", "printed nothing"),
            ("printf 'ok \\377\\376'", "not UTF-8"),
        ] {
            let why = reason(apply_sh(script, text));
            assert!(why.contains(expected), "{script}: {why}");
            assert!(!why.contains(text), "{script}: {why}");
        }
    }

    #[test]
    fn a_missing_or_unrunnable_program_is_reported() {
        let missing = FilterConfig {
            command: vec!["/nonexistent/diktat-filter".into()],
            timeout_ms: 1_000,
        };
        let why = reason(apply(&missing, "p", "x", false));
        assert!(why.contains("was not found"), "{why}");
        let dir = tempfile::tempdir().unwrap();
        let script = dir.path().join("filter");
        std::fs::write(&script, "#!/bin/sh\ncat\n").unwrap();
        std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o644)).unwrap();
        let unrunnable = FilterConfig {
            command: vec![script.to_string_lossy().into_owned()],
            timeout_ms: 1_000,
        };
        let why = reason(apply(&unrunnable, "p", "x", false));
        assert!(why.contains("cannot be run"), "{why}");
        std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755)).unwrap();
        assert_eq!(apply(&unrunnable, "p", "x", false).unwrap(), "x");
    }

    /// Whether process `pid` is gone (or a zombie of a parent that is not
    /// this process).
    fn gone(pid: &str) -> bool {
        match std::fs::read_to_string(format!("/proc/{pid}/stat")) {
            Err(_) => true,
            Ok(stat) => stat
                .rsplit_once(')')
                .is_some_and(|(_, rest)| rest.trim_start().starts_with('Z')),
        }
    }

    #[test]
    fn a_filter_that_hangs_is_killed_with_everything_it_started() {
        let dir = tempfile::tempdir().unwrap();
        let pids = dir.path().join("pids");
        // The filter starts a child and waits; both would run for a minute.
        let script = format!("sleep 60 & echo $$ $! >{}; wait", pids.to_string_lossy());
        let started = Instant::now();
        let why = reason(apply(&filter(&script, 300), "p", "x", false));
        assert!(why.contains("did not finish within 300 ms"), "{why}");
        assert!(
            started.elapsed() < Duration::from_secs(5),
            "{:?}",
            started.elapsed()
        );
        let pids = std::fs::read_to_string(&pids).unwrap();
        let pids: Vec<&str> = pids.split_whitespace().collect();
        assert_eq!(pids.len(), 2, "{pids:?}");
        // The filter is reaped before apply returns; its child is killed
        // and left to init.
        assert!(gone(pids[0]), "the filter {} is still there", pids[0]);
        let deadline = Instant::now() + Duration::from_secs(5);
        while !gone(pids[1]) {
            assert!(
                Instant::now() < deadline,
                "its child {} still runs",
                pids[1]
            );
            std::thread::sleep(Duration::from_millis(20));
        }
    }

    #[test]
    fn a_filter_that_keeps_printing_is_stopped_at_the_length_limit() {
        let started = Instant::now();
        let why = reason(apply(&filter("yes", 30_000), "p", "x", false));
        assert!(why.contains("printed more than"), "{why}");
        assert!(
            started.elapsed() < Duration::from_secs(5),
            "{:?}",
            started.elapsed()
        );
        // Output far longer than the input, but finished, is refused too.
        let script = "cat; head -c 300 /dev/zero | tr '\\0' x";
        let why = reason(apply_sh(script, "short"));
        assert!(why.contains("306 characters for a text of 5"), "{why}");
        // Up to the limit of an LLM reply is fine.
        let script = format!("head -c {} /dev/zero | tr '\\0' x", reply_limit("short"));
        assert_eq!(
            apply_sh(&script, "short").unwrap().len(),
            reply_limit("short")
        );
    }

    #[test]
    fn a_long_text_passes_through_without_a_deadlock() {
        // Far more than a pipe holds, in both directions at once.
        let text = "word ".repeat(400_000);
        let out = apply(&filter("cat", 20_000), "p", &text, false).unwrap();
        assert_eq!(out, text.trim_end());
        // A filter that prints before it has read everything.
        let out = apply(&filter("tr a-z A-Z", 20_000), "p", &text, false).unwrap();
        assert_eq!(out.len(), text.trim_end().len());
        assert!(out.starts_with("WORD WORD"));
    }

    #[test]
    fn a_filter_that_ignores_its_input_still_works() {
        assert_eq!(
            apply_sh("echo fixed", &"x".repeat(200_000)).unwrap(),
            "fixed"
        );
    }

    #[test]
    fn programs_are_found_like_the_daemon_runs_them() {
        assert!(find_program(Path::new("sh")).is_ok());
        let why = format!(
            "{:#}",
            find_program(Path::new("diktat-no-such-program")).unwrap_err()
        );
        assert!(why.contains("not found on PATH"), "{why}");
        let why = format!(
            "{:#}",
            find_program(Path::new("/nonexistent/x")).unwrap_err()
        );
        assert!(why.contains("does not exist"), "{why}");
        let dir = tempfile::tempdir().unwrap();
        let why = format!("{:#}", find_program(dir.path()).unwrap_err());
        assert!(why.contains("not a file"), "{why}");
        let script = dir.path().join("filter");
        std::fs::write(&script, "#!/bin/sh\n").unwrap();
        std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o644)).unwrap();
        let why = format!("{:#}", find_program(&script).unwrap_err());
        assert!(why.contains("not executable"), "{why}");
        std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o700)).unwrap();
        assert_eq!(find_program(&script).unwrap(), script);
    }
}
