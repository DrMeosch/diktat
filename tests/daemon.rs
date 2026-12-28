//! The daemon process: startup, control socket, single-instance guard and
//! clean shutdown. No microphone, keyboard or X server is assumed, so the
//! recording itself may or may not start; everything around it is checked.

use std::path::{Path, PathBuf};
use std::process::{Child, Command, Output, Stdio};
use std::time::{Duration, Instant};

struct Daemon {
    child: Child,
    socket: PathBuf,
    config: PathBuf,
    _dir: tempfile::TempDir,
}

impl Drop for Daemon {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// A daemon started by hand, killed when the test ends, also when it fails.
struct Running(Child);

impl Drop for Running {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

fn bin() -> Command {
    let mut c = Command::new(env!("CARGO_BIN_EXE_diktat"));
    c.env_remove("XDG_RUNTIME_DIR")
        // Desktop notifications stay off the user's desktop.
        .env("DBUS_SESSION_BUS_ADDRESS", NO_BUS);
    c
}

/// A session bus that is not there.
const NO_BUS: &str = "unix:path=/nonexistent/bus";

/// A speech model of the shipped catalog. The tests need a real one, but not
/// any particular one, so nothing here names a model.
struct CatalogModel {
    id: String,
    /// How diktat shows it: the id with its default quantization.
    label: String,
    repository: String,
}

fn catalog_model() -> CatalogModel {
    let catalog = diktat::catalog::Catalog::embedded();
    let model = catalog.asr_models(true)[0];
    CatalogModel {
        id: model.id.clone(),
        label: format!("{}:{}", model.id, model.quant),
        repository: model.repository.clone(),
    }
}

fn start(extra_config: &str) -> Daemon {
    start_with_models("  auto_download: false\n", extra_config)
}

fn start_with_models(models_config: &str, extra_config: &str) -> Daemon {
    start_in(tempfile::tempdir().unwrap(), models_config, extra_config)
}

/// Start a daemon whose files (configuration, socket, models) live in `dir`.
fn start_in(dir: tempfile::TempDir, models_config: &str, extra_config: &str) -> Daemon {
    start_env(dir, models_config, extra_config, None)
}

/// [`start_in`], with `runtime` as `XDG_RUNTIME_DIR`.
fn start_env(
    dir: tempfile::TempDir,
    models_config: &str,
    extra_config: &str,
    runtime: Option<&Path>,
) -> Daemon {
    let socket = dir.path().join("diktat.sock");
    let config = dir.path().join("config.yml");
    std::fs::write(
        &config,
        format!(
            "default_profile: beta\nmodels:\n  dir: {dir}\n{models_config}audio:\n  feedback:\n    enabled: false\nstatus:\n  enabled: false\n{extra_config}profiles:\n  alpha:\n    model: {dir}/alpha.gguf\n  beta:\n    model: {model}\n",
            dir = dir.path().display(),
            model = catalog_model().id
        ),
    )
    .unwrap();
    let mut command = bin();
    if let Some(runtime) = runtime {
        command.env("XDG_RUNTIME_DIR", runtime);
    }
    let child = command
        .args([
            "-c",
            config.to_str().unwrap(),
            "--socket",
            socket.to_str().unwrap(),
        ])
        .args(["run", "--debug", "--dry-run"])
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .expect("start daemon");
    let deadline = Instant::now() + Duration::from_secs(20);
    while !socket.exists() {
        assert!(
            Instant::now() < deadline,
            "daemon did not create its socket"
        );
        std::thread::sleep(Duration::from_millis(20));
    }
    Daemon {
        child,
        socket,
        config,
        _dir: dir,
    }
}

fn ctl(socket: &Path, args: &[&str]) -> Output {
    bin()
        .args(["--socket", socket.to_str().unwrap()])
        .args(args)
        .output()
        .unwrap()
}

fn text(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).into_owned()
}

/// Run a daemon that must refuse to start. One that starts anyway is killed,
/// so the test fails instead of waiting forever.
fn refused(command: &mut Command) -> Output {
    let mut child = command
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .expect("start daemon");
    let deadline = Instant::now() + Duration::from_secs(10);
    while child.try_wait().unwrap().is_none() {
        if Instant::now() >= deadline {
            let _ = child.kill();
            let output = child.wait_with_output().unwrap();
            panic!("the daemon kept running:\n{}", text(&output.stderr));
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    child.wait_with_output().unwrap()
}

fn status(socket: &Path) -> serde_json::Value {
    let o = ctl(socket, &["status", "--json"]);
    assert!(o.status.success(), "{}", text(&o.stderr));
    serde_json::from_slice(&o.stdout).expect("status is JSON")
}

#[test]
fn status_reports_profiles_and_models() {
    let d = start("");
    let s = status(&d.socket);
    assert_eq!(s["state"], "idle");
    assert_eq!(s["pending_jobs"], 0);
    let profiles = s["profiles"].as_array().unwrap();
    assert_eq!(profiles.len(), 2);
    assert_eq!(profiles[0]["name"], "alpha");
    assert_eq!(profiles[0]["model_present"], false);
    assert_eq!(profiles[1]["name"], "beta");
    assert_eq!(profiles[1]["model"], catalog_model().label);
    assert!(profiles[1]["shortcut"].is_null());

    let o = ctl(&d.socket, &["status"]);
    let human = text(&o.stdout);
    assert!(
        human.contains("state:      idle") && human.contains("(not downloaded)"),
        "{human}"
    );
}

#[test]
fn control_commands_are_answered() {
    let d = start("");
    let o = ctl(&d.socket, &["toggle", "nope"]);
    assert!(!o.status.success());
    assert!(
        text(&o.stderr).contains("unknown profile `nope`"),
        "{}",
        text(&o.stderr)
    );
    assert!(text(&o.stderr).contains("alpha, beta"));

    // Without a microphone the recording cannot start: the answer says why
    // and fails, and the daemon stays idle. With one it records. Either way
    // it answers and stays usable.
    let o = ctl(&d.socket, &["toggle"]);
    if o.status.success() {
        let answer = text(&o.stdout);
        assert!(answer.contains("recording (beta)"), "{answer}");
    } else {
        let error = text(&o.stderr);
        assert!(error.contains("error: cannot record: "), "{error}");
        assert_eq!(status(&d.socket)["state"], "idle");
    }

    let o = ctl(&d.socket, &["cancel"]);
    assert!(o.status.success());
    assert_eq!(text(&o.stdout).trim(), "cancelled");
    let o = ctl(&d.socket, &["stop"]);
    assert!(o.status.success());
    assert_eq!(status(&d.socket)["state"], "idle");
}

/// The private directory of diktat in the runtime directory `runtime`.
fn private_dir(runtime: &Path) -> PathBuf {
    use std::os::unix::fs::DirBuilderExt;
    let dir = runtime.join("diktat");
    std::fs::DirBuilder::new()
        .recursive(true)
        .mode(0o700)
        .create(&dir)
        .unwrap();
    dir
}

/// The last transcript as a version before the history kept it in the
/// runtime directory.
fn keep_last_transcript(runtime: &Path, text: &str) -> PathBuf {
    let file = private_dir(runtime).join("last");
    let json = serde_json::json!({"profile": "beta", "text": text});
    std::fs::write(&file, json.to_string()).unwrap();
    file
}

/// The transcripts as a daemon before keeps them in the runtime directory:
/// (seconds ago, profile, text), newest first.
fn keep_history(runtime: &Path, entries: &[(i64, &str, &str)]) -> PathBuf {
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_secs() as i64;
    let file = private_dir(runtime).join("history");
    let json: Vec<_> = entries
        .iter()
        .map(|(ago, profile, text)| {
            serde_json::json!({"time": now - ago, "profile": profile, "text": text})
        })
        .collect();
    std::fs::write(&file, serde_json::to_string(&json).unwrap()).unwrap();
    file
}

#[test]
fn the_last_transcript_of_an_earlier_version_is_removed_at_start() {
    let dir = tempfile::tempdir().unwrap();
    let runtime = dir.path().join("run");
    let legacy = keep_last_transcript(&runtime, "Words from before the restart.");
    let d = start_env(
        dir,
        "  auto_download: false
",
        "",
        Some(&runtime),
    );
    assert_eq!(status(&d.socket)["last_transcript"], "none");
    assert!(!legacy.exists());
    let o = ctl(&d.socket, &["last", "--print"]);
    assert!(!o.status.success());
    assert!(
        text(&o.stderr).contains("no transcript is kept yet"),
        "{}",
        text(&o.stderr)
    );
}

#[test]
fn the_history_is_listed_and_delivered_again_after_a_restart() {
    let dir = tempfile::tempdir().unwrap();
    let runtime = dir.path().join("run");
    let long = "A long dictation, with a line break\nand much more to say than one line of a list can show.";
    let file = keep_history(
        &runtime,
        &[
            (60, "beta", "The last words."),
            (120, "alpha", long),
            (180, "beta", "The oldest words."),
        ],
    );
    let d = start_env(dir, "  auto_download: false\n", "", Some(&runtime));

    let o = ctl(&d.socket, &["history", "--json"]);
    assert!(o.status.success(), "{}", text(&o.stderr));
    let keys: Vec<_> = ["number", "time", "profile", "text"]
        .iter()
        .map(|key| text(&o.stdout).find(&format!("\"{key}\"")).unwrap())
        .collect();
    assert!(
        keys.is_sorted(),
        "in the order of the list: {}",
        text(&o.stdout)
    );
    let listed: serde_json::Value = serde_json::from_slice(&o.stdout).expect("JSON");
    let listed = listed.as_array().unwrap();
    assert_eq!(listed.len(), 3);
    for (i, (profile, words)) in [
        ("beta", "The last words."),
        ("alpha", long),
        ("beta", "The oldest words."),
    ]
    .iter()
    .enumerate()
    {
        assert_eq!(listed[i]["number"], i + 1);
        assert_eq!(listed[i]["profile"], *profile);
        assert_eq!(listed[i]["text"], *words, "the whole text");
        let time = listed[i]["time"].as_str().unwrap();
        assert!(time.ends_with('Z') && time.len() == 20, "RFC 3339: {time}");
    }

    // For people: numbered, one short line each.
    let o = ctl(&d.socket, &["history"]);
    assert!(o.status.success(), "{}", text(&o.stderr));
    let shown = text(&o.stdout);
    let lines: Vec<_> = shown.lines().collect();
    assert!(
        lines[0].starts_with("1  ") && lines[0].ends_with("beta   The last words."),
        "{shown}"
    );
    assert!(
        lines[1].starts_with("2  ")
            && lines[1].contains("alpha  A long dictation, with a line break and much"),
        "{shown}"
    );
    assert!(
        lines[1].ends_with('…') && !lines[1].contains("show"),
        "{shown}"
    );
    assert!(
        lines[2].starts_with("3  ") && lines[2].ends_with("The oldest words."),
        "{shown}"
    );
    assert!(shown.contains("diktat last N"), "{shown}");

    // Delivered again as `diktat last` delivers the last one: a dry run
    // prints it.
    for (args, expected) in [
        (&["last", "2"][..], long),
        (&["last", "3", "--print"], "The oldest words."),
        (&["last", "1", "--copy"], "The last words."),
    ] {
        let o = ctl(&d.socket, args);
        assert!(o.status.success(), "{args:?}: {}", text(&o.stderr));
        assert_eq!(text(&o.stdout), format!("{expected}\n"), "{args:?}");
    }
    let o = ctl(&d.socket, &["last", "4"]);
    assert!(!o.status.success());
    assert!(
        text(&o.stderr).contains("no transcript 4"),
        "{}",
        text(&o.stderr)
    );

    let o = ctl(&d.socket, &["history", "clear"]);
    assert!(o.status.success(), "{}", text(&o.stderr));
    assert_eq!(text(&o.stdout), "forgot 3 transcripts\n");
    assert!(!file.exists(), "nothing is kept any more");
    let o = ctl(&d.socket, &["history", "--json"]);
    assert_eq!(text(&o.stdout).trim(), "[]");
    let o = ctl(&d.socket, &["history"]);
    assert!(o.status.success());
    assert!(
        text(&o.stdout).contains("no transcript is kept yet"),
        "{}",
        text(&o.stdout)
    );
    let o = ctl(&d.socket, &["last"]);
    assert!(!o.status.success());
}

#[test]
fn a_history_file_that_holds_no_transcripts_does_not_stop_the_daemon() {
    let dir = tempfile::tempdir().unwrap();
    let runtime = dir.path().join("run");
    let file = private_dir(&runtime).join("history");
    std::fs::write(&file, "[{\"time\": 1, \"profile\": \"beta\", \"te").unwrap();
    let d = start_env(dir, "  auto_download: false\n", "", Some(&runtime));
    assert_eq!(status(&d.socket)["last_transcript"], "none");
    let o = ctl(&d.socket, &["history", "--json"]);
    assert_eq!(text(&o.stdout).trim(), "[]");
    assert!(!file.exists(), "dropped, so it is reported once");
    let log = stop_and_read_log(d);
    assert_eq!(log.matches("holds no transcripts").count(), 1, "{log}");
}

#[test]
fn without_a_last_transcript_or_with_keeping_off_last_says_so() {
    let d = start("");
    let o = ctl(&d.socket, &["last"]);
    assert!(!o.status.success());
    assert!(
        text(&o.stderr).contains("no transcript"),
        "{}",
        text(&o.stderr)
    );
    assert_eq!(text(&o.stdout), "");

    let dir = tempfile::tempdir().unwrap();
    let runtime = dir.path().join("run");
    let file = keep_last_transcript(&runtime, "Secret words.");
    let history = keep_history(&runtime, &[(60, "beta", "More secret words.")]);
    let d = start_env(
        dir,
        "  auto_download: false\n",
        "output:\n  keep_last: false\n",
        Some(&runtime),
    );
    // Answered by the main loop, which runs once the daemon has started.
    assert_eq!(status(&d.socket)["last_transcript"], "off");
    assert!(!file.exists(), "the transcript kept before is removed");
    assert!(!history.exists(), "the transcripts kept before are removed");
    for args in [&["last", "--print"][..], &["last", "2"], &["history"]] {
        let o = ctl(&d.socket, args);
        assert!(!o.status.success(), "{args:?}");
        assert!(text(&o.stderr).contains("keep_last"), "{}", text(&o.stderr));
    }
}

#[test]
fn second_instance_is_refused() {
    let d = start("");
    let o = refused(bin().args([
        "-c",
        d.config.to_str().unwrap(),
        "--socket",
        d.socket.to_str().unwrap(),
        "run",
    ]));
    assert!(!o.status.success());
    // The message names the process, so that it can be ended.
    assert!(
        text(&o.stderr).contains(&format!("already running: process {}", d.child.id())),
        "{}",
        text(&o.stderr)
    );
    // The first daemon is unaffected.
    assert_eq!(status(&d.socket)["state"], "idle");
}

fn shuts_down_cleanly_on(signal: &str) {
    let mut d = start("");
    let pid = d.child.id().to_string();
    assert!(Command::new("kill")
        .args([signal, &pid])
        .status()
        .unwrap()
        .success());
    let deadline = Instant::now() + Duration::from_secs(10);
    let exit = loop {
        if let Some(status) = d.child.try_wait().unwrap() {
            break status;
        }
        assert!(Instant::now() < deadline, "daemon ignored the signal");
        std::thread::sleep(Duration::from_millis(20));
    };
    assert!(exit.success(), "exit status {exit:?}");
    assert!(!d.socket.exists(), "socket must be removed on shutdown");

    let mut log = String::new();
    use std::io::Read;
    d.child
        .stderr
        .take()
        .unwrap()
        .read_to_string(&mut log)
        .unwrap();
    assert!(log.contains("profile alpha"), "{log}");
    assert!(log.contains("ready"), "{log}");
    assert!(log.contains("shutting down"), "{log}");
}

#[test]
fn sigterm_shuts_down_cleanly() {
    shuts_down_cleanly_on("-TERM");
}

#[test]
fn sigint_shuts_down_cleanly() {
    shuts_down_cleanly_on("-INT");
}

#[test]
fn stale_socket_of_a_crashed_daemon_is_replaced() {
    let dir = tempfile::tempdir().unwrap();
    let socket = dir.path().join("diktat.sock");
    // What a killed daemon leaves behind: a socket nobody listens on.
    drop(std::os::unix::net::UnixListener::bind(&socket).unwrap());
    assert!(socket.exists());
    let d = start_in(dir, "  auto_download: false\n", "");
    let deadline = Instant::now() + Duration::from_secs(20);
    while !ctl(&d.socket, &["status"]).status.success() {
        assert!(
            Instant::now() < deadline,
            "daemon did not take over the socket"
        );
        std::thread::sleep(Duration::from_millis(50));
    }
}

#[test]
fn a_daemon_that_hangs_ends_on_sigterm_and_the_next_one_starts() {
    use std::os::unix::process::ExitStatusExt;
    let dir = tempfile::tempdir().unwrap();
    // A default microphone that never opens, as with a sound server that does
    // not answer: ALSA waits for a writer of the pipe it should record from.
    let pipe = dir.path().join("pipe");
    let made = Command::new("mkfifo").arg(&pipe).status().unwrap();
    assert!(made.success());
    let alsa_config = dir.path().join("asound.conf");
    std::fs::write(
        &alsa_config,
        format!(
            "pcm.default {{ type file slave.pcm {{ type null }} file /dev/null infile \"{}\" }}\n",
            pipe.display()
        ),
    )
    .unwrap();
    let config = dir.path().join("config.yml");
    std::fs::write(
        &config,
        format!(
            "models: {{dir: {dir}, auto_download: false}}\nstatus: {{enabled: false}}\nprofiles:\n  a: {{model: {dir}/a.gguf}}\n",
            dir = dir.path().display()
        ),
    )
    .unwrap();
    let socket = dir.path().join("diktat.sock");
    let run = |alsa: Option<&Path>| {
        let mut command = bin();
        if let Some(alsa) = alsa {
            command.env("ALSA_CONFIG_PATH", alsa);
        }
        let child = command
            .args(["-c", config.to_str().unwrap()])
            .args(["--socket", socket.to_str().unwrap()])
            .args(["run", "--dry-run"])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .expect("start daemon");
        Running(child)
    };
    let mut hung = run(Some(&alsa_config));
    let deadline = Instant::now() + Duration::from_secs(20);
    while !ctl(&socket, &["status"]).status.success() {
        assert!(Instant::now() < deadline, "the first daemon did not start");
        std::thread::sleep(Duration::from_millis(50));
    }
    let pid = hung.0.id().to_string();
    let signal = |signal: &str| {
        let sent = Command::new("kill").args([signal, &pid]).status().unwrap();
        assert!(sent.success());
    };
    signal("-USR2"); // starts a recording
    std::thread::sleep(Duration::from_millis(300));
    let answered = ctl(&socket, &["status"]);
    assert!(!answered.status.success(), "the daemon does not hang");

    signal("-TERM");
    // Started at once, it waits for the first one to end.
    let _next = run(None);
    let deadline = Instant::now() + Duration::from_secs(30);
    while !ctl(&socket, &["status"]).status.success() {
        assert!(Instant::now() < deadline, "the next daemon did not start");
        std::thread::sleep(Duration::from_millis(100));
    }
    let ended = hung.0.try_wait().unwrap().expect("the first one is gone");
    assert_eq!(ended.signal(), Some(15), "{ended:?}");
}

fn stop_and_read_log(mut d: Daemon) -> String {
    use std::io::Read;
    let pid = d.child.id().to_string();
    assert!(Command::new("kill")
        .args(["-TERM", &pid])
        .status()
        .unwrap()
        .success());
    let mut log = String::new();
    d.child
        .stderr
        .take()
        .unwrap()
        .read_to_string(&mut log)
        .unwrap();
    log
}

#[test]
fn failed_model_download_does_not_block_the_daemon() {
    // Nothing listens on port 9, so the automatic download fails at once.
    let d = start_with_models(
        "  auto_download: true\n  hf_endpoint: http://127.0.0.1:9\n",
        "",
    );
    assert_eq!(status(&d.socket)["state"], "idle");
    let o = ctl(&d.socket, &["cancel"]);
    assert!(o.status.success());
    std::thread::sleep(Duration::from_millis(300));
    let log = stop_and_read_log(d);
    let model = catalog_model();
    let started = format!("downloading {}", model.label);
    assert!(log.contains(&started), "{log}");
    let url = format!("http://127.0.0.1:9/{}/resolve/", model.repository);
    assert!(log.contains(&format!("download of {url}")), "{log}");
    // The path-only model cannot be downloaded and is reported as missing.
    assert!(
        log.contains("alpha.gguf") && log.contains("is missing"),
        "{log}"
    );
}

#[test]
fn sigusr2_toggles_the_default_profile() {
    let d = start("");
    let pid = d.child.id().to_string();
    assert!(Command::new("kill")
        .args(["-USR2", &pid])
        .status()
        .unwrap()
        .success());
    std::thread::sleep(Duration::from_millis(300));
    // Still alive and answering (SIGUSR2 must not terminate the process).
    let s = status(&d.socket);
    assert!(
        s["state"] == "idle" || s["recording_profile"] == "beta",
        "{s}"
    );
}

/// Send SIGUSR1 and wait until `diktat status` lists `profiles`.
fn reload_until(d: &Daemon, profiles: &[&str]) {
    let pid = d.child.id().to_string();
    assert!(Command::new("kill")
        .args(["-USR1", &pid])
        .status()
        .unwrap()
        .success());
    let deadline = Instant::now() + Duration::from_secs(20);
    loop {
        let s = status(&d.socket);
        let names: Vec<_> = s["profiles"]
            .as_array()
            .unwrap()
            .iter()
            .map(|p| p["name"].as_str().unwrap())
            .collect();
        if names == profiles {
            return;
        }
        assert!(Instant::now() < deadline, "profiles stay {names:?}");
        std::thread::sleep(Duration::from_millis(50));
    }
}

#[test]
fn sigusr1_reloads_the_configuration_and_refuses_a_broken_one() {
    let mut d = start("");
    let original = std::fs::read_to_string(&d.config).unwrap();
    let renamed = original.replace("  alpha:\n", "  gamma:\n");
    std::fs::write(&d.config, &renamed).unwrap();
    reload_until(&d, &["beta", "gamma"]);

    // What `diktat check` refuses changes nothing, and the daemon goes on.
    std::fs::write(
        &d.config,
        original.replace("default_profile: beta", "nonsense: 1"),
    )
    .unwrap();
    reload_until(&d, &["beta", "gamma"]);
    std::thread::sleep(Duration::from_millis(500));
    assert_eq!(status(&d.socket)["state"], "idle");

    // The next good one is taken.
    std::fs::write(&d.config, &original).unwrap();
    reload_until(&d, &["alpha", "beta"]);
    assert!(d.child.try_wait().unwrap().is_none());
    let log = stop_and_read_log(d);
    assert_eq!(log.matches("configuration reloaded").count(), 2, "{log}");
    assert!(
        log.contains("configuration not reloaded") && log.contains("nonsense"),
        "{log}"
    );
}

#[test]
fn startup_fails_on_invalid_config() {
    let dir = tempfile::tempdir().unwrap();
    let config = dir.path().join("config.yml");
    std::fs::write(
        &config,
        "profiles:\n  a:\n    model: whisper-small\n    shortcut: ctrl+ctrl\n",
    )
    .unwrap();
    let o = refused(
        bin()
            .args(["-c", config.to_str().unwrap(), "--socket"])
            .arg(dir.path().join("s.sock"))
            .arg("run"),
    );
    assert!(!o.status.success());
    assert!(
        text(&o.stderr).contains("used twice"),
        "{}",
        text(&o.stderr)
    );
}

#[test]
fn socket_path_that_is_a_regular_file_is_left_alone() {
    let dir = tempfile::tempdir().unwrap();
    let config = dir.path().join("config.yml");
    std::fs::write(
        &config,
        format!(
            "models:\n  dir: {dir}\n  auto_download: false\nprofiles:\n  a:\n    model: {dir}/a.gguf\n",
            dir = dir.path().display()
        ),
    )
    .unwrap();
    // A mistyped --socket must not cost the user the file it points at.
    let notes = dir.path().join("notes.txt");
    std::fs::write(&notes, "keep me").unwrap();
    let o = refused(
        bin()
            .args(["-c", config.to_str().unwrap(), "--socket"])
            .arg(&notes)
            .arg("run"),
    );
    assert!(!o.status.success());
    assert!(
        text(&o.stderr).contains("not a socket"),
        "{}",
        text(&o.stderr)
    );
    assert_eq!(std::fs::read_to_string(&notes).unwrap(), "keep me");
}

#[test]
fn failed_startup_leaves_no_socket_behind() {
    let dir = tempfile::tempdir().unwrap();
    let config = dir.path().join("config.yml");
    // The models directory cannot be created below a regular file, so the
    // daemon gives up after it has bound its socket.
    let blocker = dir.path().join("blocker");
    std::fs::write(&blocker, "").unwrap();
    std::fs::write(
        &config,
        format!(
            "models:\n  dir: {blocker}/models\n  auto_download: false\nprofiles:\n  a:\n    model: {blocker}/a.gguf\n",
            blocker = blocker.display()
        ),
    )
    .unwrap();
    let socket = dir.path().join("diktat.sock");
    let o = refused(
        bin()
            .args(["-c", config.to_str().unwrap(), "--socket"])
            .arg(&socket)
            .arg("run"),
    );
    assert!(!o.status.success());
    assert!(
        text(&o.stderr).contains("cannot create"),
        "{}",
        text(&o.stderr)
    );
    assert!(!socket.exists(), "a failed start must leave no socket");
}

#[test]
fn saved_recordings_are_private_whatever_the_umask() {
    use std::os::unix::fs::PermissionsExt;
    let dir = tempfile::tempdir().unwrap();
    let config = dir.path().join("config.yml");
    // An empty model file: the recording is saved before the model is loaded.
    let model = dir.path().join("a.gguf");
    std::fs::write(&model, "").unwrap();
    std::fs::write(
        &config,
        format!(
            "models:\n  dir: {dir}\n  auto_download: false\naudio:\n  input_device: Discard all samples\n  extra_recording_ms: 0\n  feedback:\n    enabled: false\nvad:\n  enabled: false\nstatus:\n  enabled: false\nprofiles:\n  a:\n    model: {model}\n",
            dir = dir.path().display(),
            model = model.display()
        ),
    )
    .unwrap();
    let socket = dir.path().join("diktat.sock");
    let audio = dir.path().join("cache/audio");
    let _daemon = Running(
        Command::new("sh")
            .args(["-c", "umask 000 && exec \"$0\" \"$@\""])
            .arg(env!("CARGO_BIN_EXE_diktat"))
            .args(["-c", config.to_str().unwrap(), "--socket"])
            .arg(&socket)
            .args(["run", "--debug", "--dry-run", "--save-audio"])
            .arg(&audio)
            .env_remove("XDG_RUNTIME_DIR")
            .env("DBUS_SESSION_BUS_ADDRESS", NO_BUS)
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .expect("start daemon"),
    );
    let deadline = Instant::now() + Duration::from_secs(20);
    while !socket.exists() {
        assert!(Instant::now() < deadline, "daemon did not start");
        std::thread::sleep(Duration::from_millis(20));
    }
    let mode = |path: &Path| std::fs::metadata(path).unwrap().permissions().mode() & 0o777;
    assert_eq!(mode(&dir.path().join("cache")), 0o700);
    assert_eq!(mode(&audio), 0o700);

    // ALSA's null device records digital silence, which is saved like any
    // recording; without ALSA nothing is recorded.
    ctl(&socket, &["start"]);
    std::thread::sleep(Duration::from_millis(300));
    let recorded = status(&socket)["state"] == "recording";
    ctl(&socket, &["stop"]);
    if recorded {
        let deadline = Instant::now() + Duration::from_secs(20);
        let saved = loop {
            let files: Vec<PathBuf> = std::fs::read_dir(&audio)
                .unwrap()
                .map(|e| e.unwrap().path())
                .collect();
            if let [file] = files.as_slice() {
                break file.clone();
            }
            assert!(Instant::now() < deadline, "no recording saved");
            std::thread::sleep(Duration::from_millis(20));
        };
        assert_eq!(mode(&saved), 0o600, "{}", saved.display());
    }
}

#[test]
fn recordings_are_not_kept_in_a_directory_others_can_write_to() {
    use std::os::unix::fs::PermissionsExt;
    let d = start("");
    let shared = d.config.with_file_name("shared");
    std::fs::create_dir(&shared).unwrap();
    std::fs::set_permissions(&shared, std::fs::Permissions::from_mode(0o777)).unwrap();
    let other = d.config.with_file_name("other.sock");
    let o = refused(
        bin()
            .args(["-c", d.config.to_str().unwrap(), "--socket"])
            .arg(&other)
            .args(["run", "--save-audio"])
            .arg(&shared),
    );
    assert!(!o.status.success());
    let err = text(&o.stderr);
    assert!(
        err.contains("--save-audio") && err.contains("other users can write"),
        "{err}"
    );
}
