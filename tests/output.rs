//! The external-script output with real processes: what a script receives,
//! and what the user is told when it fails.

use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::Result;
use diktat::config::{OutputConfig, OutputMethod};
use diktat::output::DesktopSink;
use diktat::pipeline::TextSink;

/// Write an executable shell script with the given body.
fn script(dir: &Path, body: &str) -> PathBuf {
    let path = dir.join("handle.sh");
    fs::write(&path, format!("#!/bin/sh\n{body}\n")).unwrap();
    fs::set_permissions(&path, fs::Permissions::from_mode(0o755)).unwrap();
    path
}

/// Deliver `text` the way the daemon does for `output.method: external_script`.
fn deliver(script: &Path, text: &str, profile: &str) -> Result<()> {
    let config = OutputConfig {
        method: OutputMethod::ExternalScript,
        script: Some(script.to_path_buf()),
        ..OutputConfig::default()
    };
    loop {
        match DesktopSink::system().emit(text, &config, profile) {
            // A script written a moment ago is "busy" while another test's
            // child process still holds the inherited file handle.
            Err(e) if e.to_string().contains("Text file busy") => {
                std::thread::sleep(Duration::from_millis(10))
            }
            other => return other,
        }
    }
}

#[test]
fn script_gets_the_text_on_stdin_and_the_profile_as_its_argument() {
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("out.txt");
    let body = format!("printf '%s|' \"$1\" > '{0}'\ncat >> '{0}'", out.display());
    let script = script(dir.path(), &body);
    // Nothing in the text is interpreted by a shell on the way.
    let text = "Grüße, \"quoted\" $HOME `id` --help\nsecond line ";
    deliver(&script, text, "notes").unwrap();
    assert_eq!(fs::read_to_string(&out).unwrap(), format!("notes|{text}"));
}

#[test]
fn failing_script_is_reported_with_its_last_error_line() {
    let dir = tempfile::tempdir().unwrap();
    let body = "echo first >&2\necho 'disk full' >&2\nexit 7";
    let script = script(dir.path(), body);
    let err = deliver(&script, "text", "notes").unwrap_err().to_string();
    assert!(err.contains("handle.sh"), "{err}");
    assert!(err.contains("exit status: 7"), "{err}");
    assert!(err.contains("disk full"), "{err}");
    assert!(!err.contains("first"), "{err}");
}

#[test]
fn script_that_ignores_its_input_is_not_an_error() {
    let dir = tempfile::tempdir().unwrap();
    let script = script(dir.path(), "exit 0");
    // Far more than a pipe buffers: the write ends when the script exits.
    let text = "word ".repeat(200_000);
    deliver(&script, &text, "notes").unwrap();
}

#[test]
fn missing_or_non_executable_script_is_named_in_the_error() {
    let dir = tempfile::tempdir().unwrap();
    let missing = dir.path().join("no-such-script");
    let err = deliver(&missing, "text", "notes").unwrap_err().to_string();
    assert!(err.contains("no-such-script"), "{err}");
    assert!(err.contains("not found"), "{err}");

    let plain = dir.path().join("plain.txt");
    fs::write(&plain, "#!/bin/sh\nexit 0\n").unwrap();
    fs::set_permissions(&plain, fs::Permissions::from_mode(0o644)).unwrap();
    let err = deliver(&plain, "text", "notes").unwrap_err().to_string();
    assert!(err.contains("cannot run"), "{err}");
    assert!(err.contains("plain.txt"), "{err}");
}

#[test]
fn methods_that_do_nothing_need_no_desktop() {
    let config = OutputConfig {
        method: OutputMethod::None,
        ..OutputConfig::default()
    };
    DesktopSink::system()
        .emit("text", &config, "notes")
        .unwrap();
}
