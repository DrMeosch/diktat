//! The command-line interface, exercised through the real binary.

mod common;

use std::path::Path;
use std::process::{Command, Output};
use std::time::Duration;

use common::{serve, Reply};
use diktat::catalog::Catalog;
use sha2::{Digest, Sha256};

fn command(args: &[&str]) -> Command {
    let mut c = Command::new(env!("CARGO_BIN_EXE_diktat"));
    c.args(args)
        // Keep the user's real configuration and data out of the tests.
        .env("XDG_CONFIG_HOME", "/nonexistent/config")
        .env("XDG_DATA_HOME", "/nonexistent/data")
        .env_remove("XDG_RUNTIME_DIR")
        // Nor do desktop notifications reach the user's desktop.
        .env("DBUS_SESSION_BUS_ADDRESS", NO_BUS);
    c
}

/// A session bus that is not there.
const NO_BUS: &str = "unix:path=/nonexistent/bus";

fn diktat(args: &[&str]) -> Output {
    command(args).output().expect("run diktat")
}

/// Some speech model of the shipped catalog: its id and the file name of its
/// default quantization. The tests need a real model, but not any particular
/// one, so nothing here names one.
fn any_model() -> (String, String) {
    let catalog = Catalog::embedded();
    let model = catalog.asr_models(true)[0];
    (model.id.clone(), model.files[&model.quant].filename.clone())
}

/// The ids `diktat models list` printed, in order.
fn listed_ids(output: &str) -> Vec<String> {
    output
        .lines()
        .skip(1)
        .take_while(|line| !line.is_empty())
        .filter_map(|line| line.trim_start_matches('*').split_whitespace().next())
        .map(str::to_string)
        .collect()
}

/// How the command ended and what it wrote to stderr, for assertion messages.
fn outcome(o: &Output) -> String {
    format!("{}, stderr:\n{}", o.status, stderr(o))
}

#[track_caller]
fn assert_succeeded(o: &Output) {
    assert!(o.status.success(), "{}", outcome(o));
}

/// The command reported an error: it exited with a non-zero code. A process
/// killed by a signal (a crash such as SIGILL) has no exit code and fails this.
#[track_caller]
fn assert_failed(o: &Output) {
    assert!(o.status.code().is_some_and(|c| c != 0), "{}", outcome(o));
}

fn stdout(o: &Output) -> String {
    String::from_utf8_lossy(&o.stdout).into_owned()
}

fn stderr(o: &Output) -> String {
    String::from_utf8_lossy(&o.stderr).into_owned()
}

fn write(dir: &Path, name: &str, content: &str) -> String {
    let path = dir.join(name);
    std::fs::write(&path, content).unwrap();
    path.to_string_lossy().into_owned()
}

#[test]
fn help_lists_the_commands() {
    let o = diktat(&["--help"]);
    assert_succeeded(&o);
    let text = stdout(&o);
    for command in [
        "run",
        "toggle",
        "cancel",
        "status",
        "last",
        "history",
        "check",
        "models",
        "devices",
        "transcribe",
    ] {
        assert!(text.contains(command), "help lacks `{command}`:\n{text}");
    }
    let o = diktat(&["last", "--help"]);
    let text = stdout(&o);
    assert!(
        text.contains("--print") && text.contains("--copy"),
        "{text}"
    );
    assert!(text.contains("[NUMBER]"), "{text}");
    // One way at a time.
    let o = diktat(&["last", "--print", "--copy"]);
    assert_failed(&o);
    // Transcripts are numbered from 1, the last one.
    for number in ["0", "-1", "two"] {
        let o = diktat(&["--socket", "/nonexistent/diktat.sock", "last", number]);
        assert_failed(&o);
        assert!(
            !stderr(&o).contains("cannot reach"),
            "{number}: {}",
            stderr(&o)
        );
    }
    let o = diktat(&["history", "--help"]);
    let text = stdout(&o);
    assert!(text.contains("--json") && text.contains("clear"), "{text}");
    let o = diktat(&["history", "--json", "clear"]);
    assert_failed(&o);
    let o = diktat(&["run", "--help"]);
    let text = stdout(&o);
    assert!(
        text.contains("--debug") && text.contains("--dry-run") && text.contains("--save-audio")
    );
}

#[test]
fn example_config_passes_check() {
    let example = diktat(&["example-config"]);
    assert_succeeded(&example);
    let dir = tempfile::tempdir().unwrap();
    let config = write(dir.path(), "config.yml", &stdout(&example));

    let o = diktat(&["-c", &config, "check"]);
    assert_succeeded(&o);
    let text = stdout(&o);
    assert!(text.contains("configuration OK: 4 profile(s)"), "{text}");
    assert!(text.contains("ctrl+shift+space"), "{text}");
    // The models the example names, each with the quantization it resolves to.
    assert!(text.contains("whisper-large-v3-turbo:"), "{text}");
    assert!(text.contains("default profile: fast"), "{text}");
    // Nothing is downloaded in the test environment, and check says so.
    assert!(text.contains("not downloaded"), "{text}");
}

#[test]
fn check_shows_the_notification_settings_and_whether_they_can_be_shown() {
    let dir = tempfile::tempdir().unwrap();
    let (model, _) = any_model();
    let profiles = format!("profiles:\n  a:\n    model: {model}\n");
    let on = write(dir.path(), "on.yml", &profiles);
    let o = diktat(&["-c", &on, "check"]);
    assert_succeeded(&o);
    let text = stdout(&o);
    let line = text
        .lines()
        .find(|l| l.starts_with("desktop notifications:"))
        .unwrap_or_else(|| panic!("no notification line in:\n{text}"));
    assert!(line.contains("no notification service answers"), "{line}");
    // Without a session bus it says how to pass one to the service.
    let warning = text
        .lines()
        .find(|l| l.starts_with("warning: desktop notifications"))
        .unwrap_or_else(|| panic!("no notification warning in:\n{text}"));
    assert!(
        warning.contains("import-environment DBUS_SESSION_BUS_ADDRESS"),
        "{warning}"
    );

    let off = write(
        dir.path(),
        "off.yml",
        &format!("notifications:\n  enabled: false\n{profiles}"),
    );
    let o = diktat(&["-c", &off, "check"]);
    assert_succeeded(&o);
    let text = stdout(&o);
    assert!(text.contains("desktop notifications: off"), "{text}");
    assert!(!text.contains("warning: desktop notifications"), "{text}");
}

#[test]
fn check_shows_which_transcripts_are_kept_and_where() {
    let dir = tempfile::tempdir().unwrap();
    let (model, _) = any_model();
    let check = |output: &str, runtime: Option<&str>| {
        let config = write(
            dir.path(),
            "config.yml",
            &format!("{output}profiles:\n  a:\n    model: {model}\n"),
        );
        let mut c = command(&["-c", &config, "check"]);
        if let Some(runtime) = runtime {
            c.env("XDG_RUNTIME_DIR", runtime);
        }
        let o = c.output().unwrap();
        assert_succeeded(&o);
        let text = stdout(&o);
        text.lines()
            .find(|l| l.starts_with("transcripts kept:"))
            .unwrap_or_else(|| panic!("no line about the transcripts in:\n{text}"))
            .to_string()
    };
    let line = check(
        "output:\n  history: {keep: 3, max_age_hours: 2}\n",
        Some("/run/user/1000"),
    );
    assert_eq!(
        line,
        "transcripts kept: the last one and up to 3 before it from the last 2 hours, \
         in /run/user/1000/diktat/history"
    );
    let line = check("output:\n  history: {keep: 3, max_age_hours: null}\n", None);
    assert_eq!(
        line,
        "transcripts kept: the last one and up to 3 before it, \
         in memory (XDG_RUNTIME_DIR is not set)"
    );
    let line = check("output:\n  history: {keep: 0}\n", None);
    assert!(
        line.contains("the last one and no transcript before it"),
        "{line}"
    );
    let line = check("output:\n  keep_last: false\n", Some("/run/user/1000"));
    assert_eq!(line, "transcripts kept: none (output.keep_last: false)");
}

#[test]
fn missing_config_explains_how_to_create_one() {
    let o = diktat(&["check"]);
    assert_failed(&o);
    let text = stderr(&o);
    assert!(text.contains("no configuration at"), "{text}");
    assert!(text.contains("diktat example-config"), "{text}");
}

#[test]
fn config_errors_name_the_problem() {
    let dir = tempfile::tempdir().unwrap();
    let cases = [
        (
            "profiles:\n  a:\n    model: whisper-small\n    shortcutt: f9\n",
            "shortcutt",
        ),
        (
            "profiles:\n  a:\n    model: whisper-small\n    shortcut: ctrl+nokey\n",
            "nokey",
        ),
        (
            "profiles:\n  a:\n    model: no-such-model\n",
            "unknown model",
        ),
        ("profiles: {}\n", "no profiles"),
        (
            "profiles:\n  a:\n    model: whisper-small\n    activation: sometimes\n",
            "sometimes",
        ),
        ("profiles: [\n", "invalid configuration"),
    ];
    for (i, (yaml, expected)) in cases.iter().enumerate() {
        let config = write(dir.path(), &format!("c{i}.yml"), yaml);
        let o = diktat(&["-c", &config, "check"]);
        assert!(
            o.status.code().is_some_and(|c| c != 0),
            "case {i} should fail: {}",
            outcome(&o)
        );
        let text = stderr(&o);
        assert!(
            text.contains(expected),
            "case {i}: expected `{expected}` in:\n{text}"
        );
        assert!(
            text.contains(&config),
            "case {i}: error should name the file:\n{text}"
        );
    }
}

#[test]
fn models_list_and_path_work_without_a_config() {
    let o = diktat(&["models", "list"]);
    assert_succeeded(&o);
    let curated = listed_ids(&stdout(&o));
    let o = diktat(&["models", "list", "--all"]);
    assert_succeeded(&o);
    let all = listed_ids(&stdout(&o));

    // The short list is a selection from the full one, and every row is a
    // model of the catalog.
    assert!(!curated.is_empty() && curated.len() <= all.len());
    assert!(curated.iter().all(|id| all.contains(id)), "{curated:?}");
    let catalog = Catalog::embedded();
    assert!(all.iter().all(|id| catalog.find(id).is_some()), "{all:?}");
    // Nothing is downloaded in the test environment.
    assert!(!stdout(&o).lines().any(|line| line.starts_with("*  ")));

    let o = diktat(&["models", "path"]);
    assert_eq!(stdout(&o).trim(), "/nonexistent/data/diktat/models");
}

#[test]
fn models_dir_comes_from_the_config() {
    let (id, _) = any_model();
    let dir = tempfile::tempdir().unwrap();
    let config = write(
        dir.path(),
        "config.yml",
        &format!("models:\n  dir: /srv/stt\nprofiles:\n  a:\n    model: {id}\n"),
    );
    let o = diktat(&["-c", &config, "models", "path"]);
    assert_eq!(stdout(&o).trim(), "/srv/stt");
    let o = diktat(&["-c", &config, "models", "remove", &id]);
    assert!(stdout(&o).contains("is not downloaded"));
    let o = diktat(&["-c", &config, "models", "download", "nope"]);
    assert_failed(&o);
    assert!(stderr(&o).contains("unknown model"));
}

#[test]
fn client_commands_report_a_missing_daemon() {
    for command in [
        vec!["status"],
        vec!["toggle", "fast"],
        vec!["cancel"],
        vec!["stop"],
        vec!["last"],
        vec!["last", "--print"],
        vec!["last", "2", "--copy"],
        vec!["history"],
        vec!["history", "--json"],
        vec!["history", "clear"],
    ] {
        let mut args = vec!["--socket", "/nonexistent/diktat.sock"];
        args.extend(command);
        let o = diktat(&args);
        assert_failed(&o);
        assert!(
            stderr(&o).contains("cannot reach the diktat daemon"),
            "{}",
            stderr(&o)
        );
    }
}

#[test]
fn transcribe_reports_missing_files_and_profiles() {
    let dir = tempfile::tempdir().unwrap();
    let config = write(
        dir.path(),
        "config.yml",
        &format!(
            "models:\n  dir: {}\n  auto_download: false\nprofiles:\n  a:\n    model: {}\n",
            dir.path().display(),
            any_model().0
        ),
    );
    let o = diktat(&[
        "-c",
        &config,
        "transcribe",
        "tests/fixtures/jfk.wav",
        "-p",
        "zzz",
    ]);
    assert!(
        stderr(&o).contains("unknown profile `zzz`"),
        "{}",
        stderr(&o)
    );
    let o = diktat(&["-c", &config, "transcribe", "tests/fixtures/jfk.wav"]);
    assert_failed(&o);
    assert!(stderr(&o).contains("not downloaded"), "{}", stderr(&o));
}

#[test]
fn version_is_the_package_version() {
    let o = diktat(&["--version"]);
    assert_eq!(
        stdout(&o).trim(),
        format!("diktat {}", env!("CARGO_PKG_VERSION"))
    );
}

#[test]
fn downloaded_models_are_marked_and_can_be_removed() {
    let (id, filename) = any_model();
    let dir = tempfile::tempdir().unwrap();
    // A stand-in for a downloaded model: the file name is what counts.
    std::fs::write(dir.path().join(&filename), b"weights").unwrap();
    let config = write(
        dir.path(),
        "config.yml",
        &format!(
            "models:\n  dir: {}\nprofiles:\n  a:\n    model: {id}\n",
            dir.path().display()
        ),
    );

    let o = diktat(&["-c", &config, "models", "list", "--all"]);
    let marked: Vec<String> = stdout(&o)
        .lines()
        .filter(|line| line.starts_with("*  "))
        .filter_map(|line| line.split_whitespace().nth(1))
        .map(str::to_string)
        .collect();
    assert_eq!(marked.len(), 1, "{marked:?}");
    assert_eq!(marked[0], id);
    let o = diktat(&["-c", &config, "check"]);
    assert!(!stdout(&o).contains("not downloaded"), "{}", stdout(&o));
    // Nothing to fetch, so no network is needed.
    let o = diktat(&["-c", &config, "models", "download"]);
    assert_succeeded(&o);
    assert!(stdout(&o).contains("is already downloaded"));

    let o = diktat(&["-c", &config, "models", "remove", &id]);
    assert!(stdout(&o).contains("removed"), "{}", stdout(&o));
    assert!(!dir.path().join(&filename).exists());
    let o = diktat(&["-c", &config, "models", "remove", &id]);
    assert!(stdout(&o).contains("is not downloaded"));
}

/// A configuration whose only profile uses a model file in `dir`.
fn local_model_config(dir: &Path, extra: &str) -> String {
    write(
        dir,
        "config.yml",
        &format!(
            "{extra}models:\n  dir: {dir}\nprofiles:\n  a:\n    model: {dir}/mine.gguf\n",
            dir = dir.display()
        ),
    )
}

#[test]
fn local_model_files_are_left_to_the_user() {
    let dir = tempfile::tempdir().unwrap();
    let config = local_model_config(dir.path(), "");
    let o = diktat(&["-c", &config, "check"]);
    assert_succeeded(&o);
    let text = stdout(&o);
    assert!(text.contains("mine.gguf does not exist"), "{text}");

    let o = diktat(&["-c", &config, "models", "download"]);
    assert_failed(&o);
    assert!(stderr(&o).contains("local file path"), "{}", stderr(&o));
    let model = dir.path().join("mine.gguf");
    std::fs::write(&model, b"weights").unwrap();
    let model_path = model.to_str().unwrap();
    let o = diktat(&["-c", &config, "models", "remove", model_path]);
    assert_failed(&o);
    assert!(stderr(&o).contains("delete it yourself"), "{}", stderr(&o));
    assert!(model.exists());
}

#[test]
fn check_warns_about_desktop_tools_only_when_a_profile_needs_them() {
    let dir = tempfile::tempdir().unwrap();
    let empty_path = dir.path().join("bin");
    std::fs::create_dir(&empty_path).unwrap();
    let check = |config: &str| {
        let o = command(&["-c", config, "check"])
            .env("PATH", &empty_path)
            .env_remove("DISPLAY")
            .output()
            .unwrap();
        assert_succeeded(&o);
        stdout(&o)
    };

    // The default output method pastes with xdotool into an X11 window.
    let text = check(&local_model_config(dir.path(), ""));
    assert!(text.contains("xdotool is not installed"), "{text}");
    assert!(text.contains("DISPLAY is not set"), "{text}");

    let script = "output:\n  method: external_script\n  script: /bin/true\n";
    let text = check(&local_model_config(dir.path(), script));
    assert!(!text.contains("xdotool"), "{text}");
    assert!(!text.contains("DISPLAY"), "{text}");

    // Shortcuts are registered with the X server.
    let shortcut = format!("{script}hotkeys:\n  cancel: f10\n");
    let text = check(&local_model_config(dir.path(), &shortcut));
    assert!(text.contains("DISPLAY is not set"), "{text}");
    assert!(text.contains("shortcuts need"), "{text}");
    assert!(!text.contains("`input` group"), "{text}");
}

#[test]
fn check_reports_each_profiles_text_filter_and_whether_it_can_run() {
    use std::os::unix::fs::PermissionsExt;
    let dir = tempfile::tempdir().unwrap();
    let filter = write(dir.path(), "filter", "#!/bin/sh\ncat\n");
    let config = |extra: &str| {
        let yaml = format!(
            "{extra}models:\n  dir: {dir}\nprofiles:\n  a:\n    model: {dir}/a.gguf\n  \
             b:\n    model: {dir}/a.gguf\n    output: {{filter: null}}\n",
            dir = dir.path().display()
        );
        write(dir.path(), "config.yml", &yaml)
    };
    let check = |extra: &str| {
        let o = diktat(&["-c", &config(extra), "check"]);
        assert_succeeded(&o);
        stdout(&o)
    };
    let with_filter = format!("output:\n  filter: {{command: [{filter}, --x], timeout_ms: 750}}\n");

    let text = check(&with_filter);
    let line = format!("profile a filters the text with `{filter} --x` (timeout 750 ms)");
    assert!(text.contains(&line), "{text}");
    // Profile b turned the filter off.
    assert!(!text.contains("profile b filters"), "{text}");
    assert!(
        text.contains("warning: profile `a`: the text filter cannot run"),
        "{text}"
    );
    assert!(text.contains("is not executable"), "{text}");
    assert!(!text.contains("profile `b`"), "{text}");

    std::fs::set_permissions(&filter, std::fs::Permissions::from_mode(0o755)).unwrap();
    let text = check(&with_filter);
    assert!(text.contains(&line), "{text}");
    assert!(!text.contains("cannot run"), "{text}");

    // A program name is looked up on PATH.
    let text = check("output:\n  filter: {command: [diktat-no-such-filter]}\n");
    assert!(
        text.contains("`diktat-no-such-filter` was not found on PATH"),
        "{text}"
    );
    // So is the script of external_script.
    let text = check("output:\n  method: external_script\n  script: /nonexistent/out\n");
    assert!(
        text.contains("profile `a`: output.script cannot run: `/nonexistent/out` does not exist"),
        "{text}"
    );
    assert!(!text.contains("filters the text"), "{text}");
}

#[test]
fn check_warns_about_a_key_other_users_can_read() {
    use std::os::unix::fs::PermissionsExt;
    let dir = tempfile::tempdir().unwrap();
    let llm = "llm:\n  providers:\n    p:\n      base_url: https://llm.test/v1\n      model: m\n";
    let with_key = format!("{llm}      api_key: sk-1\n");
    let check = |extra: &str, mode: u32| {
        let config = local_model_config(dir.path(), extra);
        std::fs::set_permissions(&config, std::fs::Permissions::from_mode(mode)).unwrap();
        let o = diktat(&["-c", &config, "check"]);
        assert_succeeded(&o);
        stdout(&o)
    };
    let text = check(&with_key, 0o644);
    assert!(
        text.contains("holds an API key and other users can read it"),
        "{text}"
    );
    assert!(text.contains("chmod 600"), "{text}");
    for (extra, mode) in [(&with_key, 0o600), (&llm.to_string(), 0o644)] {
        let text = check(extra, mode);
        assert!(!text.contains("API key"), "{text}");
    }
}

#[test]
fn an_api_key_env_that_names_no_variable_does_not_stop_the_start() {
    let dir = tempfile::tempdir().unwrap();
    for name in ["\"\"", "NAME=sk-1"] {
        let llm = format!(
            "llm:\n  providers:\n    p:\n      base_url: https://llm.test/v1\n      model: m\n      \
             api_key: sk-1\n      api_key_env: {name}\n"
        );
        let config = local_model_config(dir.path(), &llm);
        assert_succeeded(&diktat(&["-c", &config, "check"]));
    }
}

#[test]
fn check_warns_about_a_key_file_other_users_can_read() {
    use std::os::unix::fs::PermissionsExt;
    let dir = tempfile::tempdir().unwrap();
    let config = local_model_config(dir.path(), "");
    std::fs::create_dir(dir.path().join("diktat")).unwrap();
    let env_file = write(dir.path(), "diktat/env", "OPENAI_API_KEY=sk-1\n");
    for (mode, warned) in [(0o644, true), (0o600, false)] {
        std::fs::set_permissions(&env_file, std::fs::Permissions::from_mode(mode)).unwrap();
        let o = command(&["-c", &config, "check"])
            .env("XDG_CONFIG_HOME", dir.path())
            .output()
            .unwrap();
        assert_succeeded(&o);
        let text = stdout(&o);
        assert_eq!(text.contains("may hold API keys"), warned, "{text}");
    }
}

#[test]
fn check_names_the_machines_that_receive_transcripts() {
    let dir = tempfile::tempdir().unwrap();
    let path = |host: &str| {
        let config = format!(
            "llm:\n  providers:\n    p:\n      base_url: {host}\n      model: m\n\
             models:\n  dir: {dir}\n\
             profiles:\n  a:\n    model: {dir}/a.gguf\n    post_process: {{provider: p}}\n",
            dir = dir.path().display()
        );
        write(dir.path(), "config.yml", &config)
    };
    let o = diktat(&["-c", &path("https://llm.example.org/v1"), "check"]);
    assert_succeeded(&o);
    assert!(
        stdout(&o).contains("profile a sends transcripts to llm.example.org"),
        "{}",
        stdout(&o)
    );
    let o = diktat(&["-c", &path("http://localhost:11434/v1"), "check"]);
    assert_succeeded(&o);
    assert!(!stdout(&o).contains("sends transcripts"), "{}", stdout(&o));
}

#[test]
fn check_warns_about_transcripts_sent_unencrypted() {
    let dir = tempfile::tempdir().unwrap();
    let check = |url: &str, extra: &str| {
        let config = format!(
            "llm:\n  providers:\n    p: {{base_url: '{url}', model: m{extra}}}\n\
             models:\n  dir: {dir}\n\
             profiles:\n  a:\n    model: {dir}/a.gguf\n    post_process: {{provider: p}}\n",
            dir = dir.path().display()
        );
        let o = diktat(&["-c", &write(dir.path(), "config.yml", &config), "check"]);
        assert_succeeded(&o);
        stdout(&o).contains("sends transcripts unencrypted")
    };
    assert!(check("http://192.0.2.1:8080/v1", ""));
    assert!(!check(
        "http://192.0.2.1:8080/v1",
        ", allow_plain_http: true"
    ));
    assert!(!check("https://llm.test/v1", ""));
    assert!(!check("http://localhost:11434/v1", ""));
}

/// A GGUF model file that takes neither a vocabulary nor a prompt: the voice
/// activity model shipped in `assets/`, whatever its name.
fn model_without_vocabulary() -> std::path::PathBuf {
    let assets = Path::new(env!("CARGO_MANIFEST_DIR")).join("assets");
    std::fs::read_dir(&assets)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .find(|path| path.extension().is_some_and(|e| e == "gguf"))
        .expect("a .gguf file in assets/")
}

#[test]
fn check_warns_about_custom_words_a_model_cannot_use() {
    let dir = tempfile::tempdir().unwrap();
    let model = model_without_vocabulary();
    let broken = write(dir.path(), "broken.gguf", "not a model");
    let config = |model: &str, words: &str| {
        let config = format!(
            "models:\n  dir: {dir}\nprofiles:\n  dictate:\n    model: {model}\n{words}",
            dir = dir.path().display()
        );
        write(dir.path(), "config.yml", &config)
    };
    let check = |config: &str| {
        let o = diktat(&["-c", config, "check"]);
        assert_succeeded(&o);
        stdout(&o)
    };
    let words = "    custom_words: [MikroTik]\n";

    let text = check(&config(model.to_str().unwrap(), words));
    let warning = text
        .lines()
        .find(|line| line.contains("custom_words are ignored"))
        .unwrap_or_else(|| panic!("no custom words warning:\n{text}"));
    assert!(warning.starts_with("warning: "), "{warning}");
    assert!(warning.contains("`dictate`"), "{warning}");
    assert!(warning.contains(model.to_str().unwrap()), "{warning}");

    // Without custom words there is nothing to warn about.
    let text = check(&config(model.to_str().unwrap(), ""));
    assert!(!text.contains("custom_words"), "{text}");
    // `text.custom_words` reach every profile, so they are checked too.
    let global = format!(
        "text:\n  custom_words: [MikroTik]\nmodels:\n  dir: {dir}\n\
         profiles:\n  dictate:\n    model: {model}\n",
        dir = dir.path().display(),
        model = model.display()
    );
    let text = check(&write(dir.path(), "config.yml", &global));
    assert!(text.contains("custom_words are ignored"), "{text}");

    // A file that is no model is named, as a warning.
    let text = check(&config(&broken, words));
    assert!(
        text.contains("warning: profile `dictate`: cannot read model"),
        "{text}"
    );
    assert!(text.contains("broken.gguf"), "{text}");
}

#[test]
fn check_reports_options_of_the_former_keyboard_reader() {
    let dir = tempfile::tempdir().unwrap();
    let config = local_model_config(dir.path(), "hotkeys:\n  grab: true\n  rescan_secs: 3\n");
    let o = diktat(&["-c", &config, "check"]);
    assert_succeeded(&o);
    let text = stdout(&o);
    assert!(
        text.contains("warning: hotkeys.grab, hotkeys.rescan_secs no longer have any effect"),
        "{text}"
    );
}

#[test]
fn devices_lists_every_kind_of_device_without_any_hardware() {
    let o = diktat(&["devices"]);
    assert_succeeded(&o);
    let text = stdout(&o);
    for heading in ["Microphones:", "Speakers:"] {
        assert!(text.contains(heading), "no `{heading}` in:\n{text}");
    }
    assert!(text.contains("Compute devices"), "{text}");
}

#[test]
fn check_names_the_microphone_dictation_records_from() {
    let dir = tempfile::tempdir().unwrap();
    let o = diktat(&["-c", &local_model_config(dir.path(), ""), "check"]);
    assert_succeeded(&o);
    let text = stdout(&o);
    // Without any sound hardware there may be no default microphone at all.
    assert!(
        text.contains("microphone: Default Audio Device (the system default)")
            || text.contains("warning: microphone: no default audio input device"),
        "{text}"
    );

    // A configured microphone that is not there is a warning, not an error,
    // that names the default microphone used instead.
    let missing = "audio:\n  input_device: diktat-no-such-microphone\n";
    let o = diktat(&["-c", &local_model_config(dir.path(), missing), "check"]);
    assert_succeeded(&o);
    let text = stdout(&o);
    assert!(
        text.contains(
            "microphone: Default Audio Device (the system default, instead of audio.input_device)"
        ),
        "{text}"
    );
    assert!(
        text.contains(
            "warning: microphone: no audio input device matches `diktat-no-such-microphone` (audio.input_device, see `diktat devices`), so the default microphone `Default Audio Device` is used until one does"
        ),
        "{text}"
    );
}

#[test]
fn record_says_when_it_cannot_read_the_configuration() {
    let dir = tempfile::tempdir().unwrap();
    let config = dir.path().join("config.yml");
    std::fs::write(&config, "audio:\n  input_device: [not, a, name]\n").unwrap();
    let wav = dir.path().join("t.wav");
    // Whether a microphone records here or not, the configuration that
    // would name it is not silently ignored.
    let o = diktat(&[
        "-c",
        config.to_str().unwrap(),
        "record",
        wav.to_str().unwrap(),
        "--secs",
        "1",
    ]);
    let text = stdout(&o);
    assert!(
        text.contains(
            "warning: the configuration cannot be read, so the default microphone records: "
        ),
        "{text}"
    );
    assert!(text.contains(&config.display().to_string()), "{text}");
}

/// Three seconds of silence as a 16 kHz WAV file.
fn silence(path: &Path) {
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: 16_000,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer = hound::WavWriter::create(path, spec).unwrap();
    for _ in 0..48_000 {
        writer.write_sample(0i16).unwrap();
    }
    writer.finalize().unwrap();
}

#[test]
fn transcribe_checks_the_recording_before_it_needs_the_model() {
    let dir = tempfile::tempdir().unwrap();
    let config = local_model_config(dir.path(), "");
    // Present, but not a model: it must never be loaded in this test.
    std::fs::write(dir.path().join("mine.gguf"), b"not a model").unwrap();

    let notes = write(dir.path(), "notes.txt", "not a sound file");
    let o = diktat(&["-c", &config, "transcribe", &notes]);
    assert_failed(&o);
    let text = stderr(&o);
    assert!(text.contains("cannot open WAV file"), "{text}");

    // Voice activity detection runs first, so silence costs no model load.
    let quiet = dir.path().join("quiet.wav");
    silence(&quiet);
    let o = diktat(&["-c", &config, "transcribe", quiet.to_str().unwrap()]);
    assert_succeeded(&o);
    assert_eq!(stdout(&o), "");
    assert!(stderr(&o).contains("no speech detected"), "{}", stderr(&o));
}

#[test]
fn transcribe_reports_a_model_file_that_is_not_a_model() {
    let dir = tempfile::tempdir().unwrap();
    let config = local_model_config(dir.path(), "");
    std::fs::write(dir.path().join("mine.gguf"), b"not a model").unwrap();
    let o = diktat(&["-c", &config, "transcribe", "tests/fixtures/jfk.wav"]);
    assert_failed(&o);
    let text = stderr(&o);
    assert!(text.contains("cannot load model"), "{text}");
    assert!(text.contains("mine.gguf"), "{text}");
    assert_eq!(stdout(&o), "");
}

/// A named GPU backend never falls back to the CPU. The child sees no GPU: the
/// Vulkan loader is pointed at a driver file that does not exist and CUDA at
/// an empty device list.
#[test]
fn transcribe_reports_a_gpu_backend_the_build_or_the_machine_lacks() {
    let Ok(build) = std::env::var("DIKTAT_TEST_BUILD") else {
        return;
    };
    assert!(matches!(build.as_str(), "cpu" | "vulkan"));
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("mine.gguf"), b"not a model").unwrap();
    let no_driver = dir.path().join("no-driver.json");
    for name in ["vulkan", "cuda", "rocm"] {
        let yaml = format!(
            "models:\n  dir: {d}\n  backend: {name}\nprofiles:\n  a:\n    model: {d}/mine.gguf\n",
            d = dir.path().display()
        );
        let config = write(dir.path(), "config.yml", &yaml);
        let o = command(&["-c", &config, "transcribe", "tests/fixtures/jfk.wav"])
            .env("VK_DRIVER_FILES", &no_driver)
            .env("VK_ICD_FILENAMES", &no_driver)
            .env_remove("GGML_VK_VISIBLE_DEVICES")
            .env("CUDA_VISIBLE_DEVICES", "")
            .output()
            .unwrap();
        assert_failed(&o);
        let text = stderr(&o);
        let expected = if name == build {
            format!("found no {name} device")
        } else {
            format!("built without {name} support")
        };
        assert!(text.contains(&expected), "{name}: {text}");
        assert!(text.contains("mine.gguf"), "{name}: {text}");
        assert_eq!(stdout(&o), "");
    }
}

/// A configuration with a model defined under `models.custom`, downloaded
/// from `endpoint`, and one profile using it.
fn custom_model_config(dir: &Path, endpoint: &str, sha256: &str) -> String {
    write(
        dir,
        "config.yml",
        &format!(
            r#"models:
  dir: {dir}
  auto_download: false
  hf_endpoint: {endpoint}
  custom:
    talk-de:
      repository: someone/talk-de-ggml
      revision: main
      quant: Q5_0
      files:
        F16: {{filename: ggml-model.bin}}
        Q5_0: {{filename: ggml-model-q5_0.bin, size: 4096, sha256: {sha256}}}
profiles:
  german:
    model: talk-de
"#,
            dir = dir.display()
        ),
    )
}

#[test]
fn configured_models_are_downloaded_verified_listed_and_removed() {
    let weights: Vec<u8> = (0..4096u32).map(|i| (i % 251) as u8).collect();
    let sha256: String = Sha256::digest(&weights)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    let served = weights.clone();
    let (url, seen) = serve(move |_| Reply::bytes(200, &served));
    let dir = tempfile::tempdir().unwrap();
    let config = custom_model_config(dir.path(), &url, &sha256);
    let file = dir.path().join("talk-de/ggml-model-q5_0.bin");

    let o = diktat(&["-c", &config, "models", "list"]);
    assert_succeeded(&o);
    assert!(listed_ids(&stdout(&o)).contains(&"talk-de".to_string()));
    let o = diktat(&["-c", &config, "check"]);
    assert_succeeded(&o);
    let text = stdout(&o);
    assert!(text.contains("talk-de:Q5_0"), "{text}");
    assert!(
        text.contains("model talk-de:Q5_0 is not downloaded"),
        "{text}"
    );

    // Every model the profiles use, as for a catalog model.
    let o = diktat(&["-c", &config, "models", "download"]);
    assert_succeeded(&o);
    assert_eq!(std::fs::read(&file).unwrap(), weights);
    let request = seen.recv_timeout(Duration::from_secs(5)).unwrap();
    assert_eq!(
        request.path,
        "/someone/talk-de-ggml/resolve/main/ggml-model-q5_0.bin"
    );
    let o = diktat(&["-c", &config, "models", "list"]);
    let downloaded = stdout(&o)
        .lines()
        .any(|line| line.starts_with("*  talk-de "));
    assert!(downloaded, "{}", stdout(&o));
    let o = diktat(&["-c", &config, "check"]);
    assert!(!stdout(&o).contains("not downloaded"), "{}", stdout(&o));

    let o = diktat(&["-c", &config, "models", "remove", "talk-de"]);
    assert!(stdout(&o).contains("removed"), "{}", stdout(&o));
    assert!(!dir.path().join("talk-de").exists());
}

#[test]
fn check_warns_about_a_configured_model_without_a_checksum() {
    let dir = tempfile::tempdir().unwrap();
    let config = custom_model_config(dir.path(), "https://hf.test", &"0".repeat(64));
    let warned = |config: &str| {
        let o = diktat(&["-c", config, "check"]);
        assert_succeeded(&o);
        stdout(&o).contains("has no sha256 in models.custom")
    };
    assert!(!warned(&config));
    let text = std::fs::read_to_string(&config)
        .unwrap()
        .replace("model: talk-de", "model: talk-de:F16");
    assert!(warned(&write(dir.path(), "f16.yml", &text)));
}

#[test]
fn a_configured_model_with_the_wrong_checksum_is_not_kept() {
    let (url, _seen) = serve(|_| Reply::bytes(200, &[7u8; 4096]));
    let dir = tempfile::tempdir().unwrap();
    let config = custom_model_config(dir.path(), &url, &"0".repeat(64));
    let o = diktat(&["-c", &config, "models", "download", "talk-de:q5_0"]);
    assert_failed(&o);
    assert!(stderr(&o).contains("checksum mismatch"), "{}", stderr(&o));
    assert!(!dir.path().join("talk-de/ggml-model-q5_0.bin").exists());
}

#[test]
fn models_commands_need_only_the_profiles_they_act_on() {
    let dir = tempfile::tempdir().unwrap();
    let config = write(
        dir.path(),
        "config.yml",
        &format!(
            "models:\n  dir: {}\nprofiles:\n  a:\n    model: no-such-model\n",
            dir.path().display()
        ),
    );
    // A profile naming an unknown model does not stop the other commands.
    let o = diktat(&["-c", &config, "models", "path"]);
    assert_eq!(stdout(&o).trim(), dir.path().to_str().unwrap());
    let o = diktat(&["-c", &config, "models", "list"]);
    assert_succeeded(&o);
    // Downloading the profiles' models names the profile and the file.
    let o = diktat(&["-c", &config, "models", "download"]);
    assert_failed(&o);
    let text = stderr(&o);
    assert!(
        text.contains("profile `a`: unknown model `no-such-model`"),
        "{text}"
    );
    assert!(text.contains(&config), "{text}");

    // An invalid configuration file is reported, not silently replaced by
    // the defaults.
    let broken = write(dir.path(), "broken.yml", "models:\n  dri: /x\n");
    let o = diktat(&["-c", &broken, "models", "path"]);
    assert_failed(&o);
    assert!(stderr(&o).contains("dri"), "{}", stderr(&o));
}
