//! Control socket: lets `diktat toggle|start|stop|cancel|status|last|history` (and
//! therefore scripts, window-manager bindings or foot pedals) drive a running
//! daemon. One JSON request line, one JSON response line.

use std::io::{BufRead, BufReader, Read, Write};
use std::os::unix::fs::{DirBuilderExt, FileTypeExt, PermissionsExt};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::Path;
use std::sync::mpsc::{self, Sender};
use std::time::{Duration, Instant};

use anyhow::{anyhow, bail, Context, Result};
use serde::{Deserialize, Serialize};

use crate::daemon::SHUTDOWN_WAIT;
use crate::history::Transcript;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "cmd", rename_all = "snake_case")]
pub enum Request {
    Toggle {
        profile: Option<String>,
    },
    Start {
        profile: Option<String>,
    },
    Stop,
    Cancel,
    Status,
    /// Deliver the last transcript again, or an earlier one.
    Last {
        #[serde(default)]
        how: LastDelivery,
        /// Which transcript, as `diktat history` numbers them: 1 (the
        /// default) is the last one.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        number: Option<u32>,
    },
    /// The transcripts kept, newest first.
    History,
    /// Forget every transcript kept.
    ClearHistory,
}

impl Request {
    /// How long the daemon may take to answer.
    pub fn answer_within(&self) -> Duration {
        match self {
            // The answer comes once the text is pasted, typed or handed to
            // the script.
            Request::Last { .. } => Duration::from_secs(60),
            _ => Duration::from_secs(5),
        }
    }
}

/// How `diktat last` delivers the transcript.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LastDelivery {
    /// The global `output` section.
    #[default]
    Output,
    /// Printed by the client.
    Print,
    /// Copied to the clipboard.
    Copy,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Response {
    pub ok: bool,
    pub message: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub status: Option<Status>,
    /// Text for the client to print on its stdout instead of the message.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
    /// The transcripts kept, newest first, for `diktat history`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub history: Option<Vec<Transcript>>,
}

impl Response {
    pub fn ok(message: impl Into<String>) -> Response {
        Response {
            ok: true,
            message: message.into(),
            status: None,
            text: None,
            history: None,
        }
    }

    pub fn error(message: impl Into<String>) -> Response {
        Response {
            ok: false,
            message: message.into(),
            status: None,
            text: None,
            history: None,
        }
    }

    /// `text`, for the client to print.
    pub fn print(text: impl Into<String>) -> Response {
        Response {
            text: Some(text.into()),
            ..Response::ok("")
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct Status {
    /// `idle`, `recording` or `transcribing`.
    pub state: String,
    /// Profile of the running recording.
    pub recording_profile: Option<String>,
    /// Recordings waiting for or in transcription.
    pub pending_jobs: usize,
    pub profiles: Vec<ProfileStatus>,
    /// Whether the shortcuts are registered with the X server, or why not.
    pub shortcuts: String,
    pub completed: u64,
    pub failed: u64,
    /// Whether a transcript is kept for `diktat last`: `kept`, `none` or
    /// `off` (never the text).
    #[serde(default)]
    pub last_transcript: String,
    /// The microphone of the latest recording; `None` before the first.
    #[serde(default)]
    pub microphone: Option<MicrophoneStatus>,
}

/// The microphone a recording started with.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct MicrophoneStatus {
    pub name: String,
    /// The `audio.input_device` setting when no microphone it names was
    /// there, so that the default one recorded instead.
    #[serde(default)]
    pub fallback_for: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct ProfileStatus {
    pub name: String,
    pub shortcut: Option<String>,
    pub model: String,
    pub model_present: bool,
}

/// A request plus the channel its answer goes back on.
pub type ControlMessage = (Request, Sender<Response>);

/// Longest request line the daemon reads; real requests are far shorter.
const MAX_REQUEST_BYTES: u64 = 64 * 1024;

/// Longest answer the client reads; a status of many profiles is a few KB,
/// a history of long dictations a few MB.
const MAX_RESPONSE_BYTES: u64 = 16 << 20;

/// How long a start waits for a process that holds the socket to answer or to
/// end: longer than a daemon takes to shut down.
const HOLDER_WAIT: Duration = SHUTDOWN_WAIT.saturating_add(Duration::from_secs(2));

/// Make `path` free for a new daemon. Fails when another daemon works there,
/// or when the path holds something that is not a socket. A socket whose
/// daemon is gone is removed; one that is shutting down is waited for.
pub fn make_way(path: &Path) -> Result<()> {
    make_way_within(path, HOLDER_WAIT)
}

fn make_way_within(path: &Path, wait: Duration) -> Result<()> {
    let Ok(existing) = std::fs::metadata(path) else {
        return Ok(());
    };
    // Only a socket may be replaced: a mistyped path must not delete a file.
    if !existing.file_type().is_socket() {
        bail!(
            "{} exists and is not a socket; choose another control socket path",
            path.display()
        );
    }
    let started = Instant::now();
    let mut told = false;
    while let Ok(stream) = UnixStream::connect(path) {
        // A connection alone proves nothing: the kernel accepts it for a
        // process that hangs or is suspended too. Each one stays in that
        // process's queue, so there are few.
        let left = wait.saturating_sub(started.elapsed());
        let patience = if told { left } else { left.min(PROBE_WAIT) };
        let answer = exchange(&stream, &Request::Status, patience.max(RETRY_AFTER));
        let pid = peer_pid(&stream).map_or("PID".to_string(), |pid| pid.to_string());
        if answer.is_ok_and(|response| response.status.is_some()) {
            bail!(
                "another diktat daemon is already running: process {pid} (socket {}). Stop it \
                 with `kill {pid}`, or with `systemctl --user stop diktat` if it is the service",
                path.display()
            );
        }
        let left = wait.saturating_sub(started.elapsed());
        if left.is_zero() {
            bail!(
                "process {pid} holds the control socket {} but does not answer: a diktat daemon \
                 that hangs, or that Ctrl+Z suspended. End it with `kill -9 {pid}`, then start \
                 diktat again",
                path.display()
            );
        }
        if !told && started.elapsed() >= PROBE_WAIT {
            told = true;
            log::info!(
                "process {pid} holds the control socket but does not answer; waiting up to \
                 {} s for it to end",
                left.as_secs().max(1)
            );
        }
        std::thread::sleep(RETRY_AFTER);
    }
    // Stale socket from a daemon that is gone.
    std::fs::remove_file(path).ok();
    Ok(())
}

/// How long the first question to a process that holds the socket may take
/// before the log says that diktat waits for it.
const PROBE_WAIT: Duration = Duration::from_secs(1);
const RETRY_AFTER: Duration = Duration::from_millis(100);

/// Bind the socket, once [`make_way`] says the path is free. The socket is
/// only accessible to the user (mode 0600), and a missing directory for it is
/// created private (mode 0700).
pub fn bind(path: &Path) -> Result<UnixListener> {
    make_way(path)?;
    if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
        std::fs::DirBuilder::new()
            .recursive(true)
            .mode(0o700)
            .create(dir)
            .with_context(|| format!("cannot create {}", dir.display()))?;
    }
    let listener = UnixListener::bind(path)
        .with_context(|| format!("cannot create control socket {}", path.display()))?;
    std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600))
        .with_context(|| format!("cannot restrict access to {}", path.display()))?;
    Ok(listener)
}

/// Only the user the daemon runs as may control it; a peer whose user
/// cannot be determined is refused too.
fn peer_allowed(peer_uid: Option<u32>, own_uid: u32) -> bool {
    peer_uid == Some(own_uid)
}

fn peer_uid(stream: &UnixStream) -> Option<u32> {
    rustix::net::sockopt::socket_peercred(stream)
        .ok()
        .map(|cred| cred.uid.as_raw())
}

/// The process at the other end; for a client, the one that listens.
fn peer_pid(stream: &UnixStream) -> Option<i32> {
    rustix::net::sockopt::socket_peercred(stream)
        .ok()
        .map(|cred| cred.pid.as_raw_nonzero().get())
}

/// Accept connections forever, forwarding each request to `tx`.
pub fn serve(listener: UnixListener, tx: Sender<ControlMessage>) {
    let own_uid = rustix::process::getuid().as_raw();
    for stream in listener.incoming() {
        let Ok(stream) = stream else { continue };
        let peer = peer_uid(&stream);
        if !peer_allowed(peer, own_uid) {
            log::warn!(
                "refused a control connection from {} (only user {own_uid} may control diktat)",
                peer.map_or("an unknown user".to_string(), |uid| format!("user {uid}"))
            );
            continue;
        }
        let tx = tx.clone();
        // One short-lived thread per client keeps a stuck client from blocking others.
        let _ = std::thread::Builder::new()
            .name("control-client".into())
            .spawn(move || {
                let response = handle_client(&stream, &tx)
                    .unwrap_or_else(|e| Response::error(format!("{e:#}")));
                let mut stream = stream;
                if let Ok(mut line) = serde_json::to_string(&response) {
                    line.push('\n');
                    let _ = stream.write_all(line.as_bytes());
                }
            });
    }
}

fn handle_client(stream: &UnixStream, tx: &Sender<ControlMessage>) -> Result<Response> {
    stream.set_read_timeout(Some(Duration::from_secs(2)))?;
    let mut line = String::new();
    BufReader::new(stream.take(MAX_REQUEST_BYTES)).read_line(&mut line)?;
    if line.len() as u64 >= MAX_REQUEST_BYTES && !line.ends_with('\n') {
        bail!("request too long");
    }
    let request: Request = serde_json::from_str(line.trim()).context("invalid request")?;
    let wait = request.answer_within();
    let (reply_tx, reply_rx) = mpsc::channel();
    tx.send((request, reply_tx))
        .map_err(|_| anyhow!("daemon is shutting down"))?;
    reply_rx
        .recv_timeout(wait)
        .map_err(|_| anyhow!("daemon did not answer in time"))
}

/// Client side: send one request to the daemon and wait for the answer.
pub fn send(path: &Path, request: &Request) -> Result<Response> {
    let stream = UnixStream::connect(path).map_err(|e| {
        anyhow!(
            "cannot reach the diktat daemon at {} ({e}); is `diktat run` or the systemd service running?",
            path.display()
        )
    })?;
    // Longer than the daemon waits, so its own answer about a timeout arrives.
    let wait = request.answer_within() + Duration::from_secs(5);
    exchange(&stream, request, wait)
}

/// Send `request` and read the answer, which may take `wait`.
fn exchange(mut stream: &UnixStream, request: &Request, wait: Duration) -> Result<Response> {
    stream.set_read_timeout(Some(wait))?;
    let mut line = serde_json::to_string(request)?;
    line.push('\n');
    stream.write_all(line.as_bytes())?;
    let mut answer = String::new();
    BufReader::new(stream.take(MAX_RESPONSE_BYTES)).read_line(&mut answer)?;
    if answer.trim().is_empty() {
        bail!("the daemon closed the connection without answering");
    }
    serde_json::from_str(answer.trim()).context("invalid response from daemon")
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    /// A stand-in daemon: the socket is served and `answer` plays the main loop.
    fn serve_with(answer: fn(Request) -> Response) -> (tempfile::TempDir, PathBuf) {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("diktat.sock");
        let listener = bind(&path).unwrap();
        let (tx, rx) = mpsc::channel::<ControlMessage>();
        std::thread::spawn(move || serve(listener, tx));
        std::thread::spawn(move || {
            for (request, reply) in rx {
                let _ = reply.send(answer(request));
            }
        });
        (dir, path)
    }

    /// Send raw bytes as a client and read the daemon's answer line.
    fn raw_exchange(path: &Path, request: &[u8]) -> Response {
        let mut stream = UnixStream::connect(path).unwrap();
        stream.write_all(request).unwrap();
        let mut answer = String::new();
        BufReader::new(&stream).read_line(&mut answer).unwrap();
        serde_json::from_str(answer.trim()).unwrap()
    }

    #[test]
    fn every_request_survives_the_wire() {
        let requests = [
            Request::Toggle { profile: None },
            Request::Toggle {
                profile: Some("fast".into()),
            },
            Request::Start { profile: None },
            Request::Start {
                profile: Some("a b".into()),
            },
            Request::Stop,
            Request::Cancel,
            Request::Status,
            Request::Last {
                how: LastDelivery::Output,
                number: None,
            },
            Request::Last {
                how: LastDelivery::Print,
                number: Some(3),
            },
            Request::Last {
                how: LastDelivery::Copy,
                number: Some(1),
            },
            Request::History,
            Request::ClearHistory,
        ];
        for request in requests {
            let line = serde_json::to_string(&request).unwrap();
            assert!(!line.contains('\n'), "one request, one line: {line}");
            assert_eq!(serde_json::from_str::<Request>(&line).unwrap(), request);
        }
    }

    #[test]
    fn response_carries_a_status_only_when_there_is_one() {
        let plain = serde_json::to_string(&Response::ok("idle")).unwrap();
        assert_eq!(plain, r#"{"ok":true,"message":"idle"}"#);
        let parsed: Response = serde_json::from_str(&plain).unwrap();
        assert_eq!(parsed, Response::ok("idle"));

        let profile = ProfileStatus {
            name: "fast".into(),
            shortcut: None,
            model: "some-model".into(),
            model_present: true,
        };
        let status = Status {
            state: "recording".into(),
            recording_profile: Some("fast".into()),
            pending_jobs: 2,
            profiles: vec![profile],
            shortcuts: "registered".into(),
            completed: 5,
            failed: 1,
            last_transcript: "kept".into(),
            microphone: Some(MicrophoneStatus {
                name: "Default Audio Device".into(),
                fallback_for: Some("USB Headset".into()),
            }),
        };
        let full = Response {
            ok: true,
            message: "recording".into(),
            status: Some(status.clone()),
            text: None,
            history: None,
        };
        let line = serde_json::to_string(&full).unwrap();
        let back: Response = serde_json::from_str(&line).unwrap();
        assert_eq!(back.status, Some(status));

        // Text to print, with a line break of its own.
        let print = Response::print("line one\nline two");
        let line = serde_json::to_string(&print).unwrap();
        assert!(!line.contains('\n'), "one response, one line: {line}");
        let back: Response = serde_json::from_str(&line).unwrap();
        assert_eq!(back, print);
        assert!(back.ok);

        // The transcripts kept, with their line breaks.
        let history = Response {
            history: Some(vec![Transcript {
                time: 1_800_000_000,
                profile: "notes".into(),
                text: "line one\nline two".into(),
            }]),
            ..Response::ok("")
        };
        let line = serde_json::to_string(&history).unwrap();
        assert!(!line.contains('\n'), "one response, one line: {line}");
        let back: Response = serde_json::from_str(&line).unwrap();
        assert_eq!(back, history);
        // A daemon that sends no history field is understood.
        let back: Response = serde_json::from_str(r#"{"ok":true,"message":""}"#).unwrap();
        assert_eq!(back.history, None);
    }

    #[test]
    fn requests_that_make_no_sense_get_an_error_and_the_daemon_carries_on() {
        let (_dir, path) = serve_with(|_| Response::ok("pong"));
        for request in ["\n", "{}\n", "{\"cmd\":\"explode\"}\n", "[1, 2]\n"] {
            let r = raw_exchange(&path, request.as_bytes());
            assert!(!r.ok && r.message.contains("invalid request"), "{r:?}");
        }
        let r = send(&path, &Request::Status).unwrap();
        assert_eq!(r, Response::ok("pong"));
    }

    #[test]
    fn a_silent_client_does_not_block_the_others() {
        let (_dir, path) = serve_with(|_| Response::ok("pong"));
        // Connected, but it sends nothing.
        let silent = UnixStream::connect(&path).unwrap();
        let started = std::time::Instant::now();
        let r = send(&path, &Request::Status).unwrap();
        assert_eq!(r, Response::ok("pong"));
        assert!(started.elapsed() < Duration::from_secs(1));

        // The daemon gives up on the silent client and tells it so.
        let mut answer = String::new();
        BufReader::new(&silent).read_line(&mut answer).unwrap();
        let r: Response = serde_json::from_str(answer.trim()).unwrap();
        assert!(!r.ok, "{r:?}");
    }

    #[test]
    fn the_last_transcript_may_take_longer_than_other_answers() {
        // Typing a long text takes longer than other requests may.
        let (_dir, path) = serve_with(|request| {
            if matches!(request, Request::Last { .. }) {
                std::thread::sleep(Duration::from_millis(5500));
            }
            Response::ok("done")
        });
        let last = Request::Last {
            how: LastDelivery::Output,
            number: Some(2),
        };
        assert!(last.answer_within() > Request::Status.answer_within());
        assert_eq!(send(&path, &last).unwrap(), Response::ok("done"));
    }

    #[test]
    fn a_daemon_that_is_shutting_down_says_so() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("diktat.sock");
        let listener = bind(&path).unwrap();
        // The main loop is gone: nobody takes requests any more.
        let (tx, rx) = mpsc::channel::<ControlMessage>();
        drop(rx);
        std::thread::spawn(move || serve(listener, tx));
        let r = send(&path, &Request::Stop).unwrap();
        assert!(!r.ok && r.message.contains("shutting down"), "{r:?}");
    }

    #[test]
    fn a_daemon_that_hangs_up_is_reported_by_the_client() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("diktat.sock");
        let listener = UnixListener::bind(&path).unwrap();
        std::thread::spawn(move || {
            // Read the request, then close the connection without a word.
            let (stream, _) = listener.accept().unwrap();
            let mut line = String::new();
            let _ = BufReader::new(&stream).read_line(&mut line);
        });
        let err = send(&path, &Request::Status).unwrap_err();
        assert!(err.to_string().contains("without answering"), "{err}");
    }

    #[test]
    fn bind_creates_the_directory_of_the_socket() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("run/diktat/diktat.sock");
        bind(&path).unwrap();
        assert!(path.exists());
    }

    #[test]
    fn request_wire_format() {
        let json = serde_json::to_string(&Request::Toggle {
            profile: Some("fast".into()),
        })
        .unwrap();
        assert_eq!(json, r#"{"cmd":"toggle","profile":"fast"}"#);
        assert_eq!(
            serde_json::from_str::<Request>(r#"{"cmd":"toggle"}"#).unwrap(),
            Request::Toggle { profile: None }
        );
        assert_eq!(
            serde_json::from_str::<Request>(r#"{"cmd":"cancel"}"#).unwrap(),
            Request::Cancel
        );
        assert_eq!(
            serde_json::from_str::<Request>(r#"{"cmd":"last"}"#).unwrap(),
            Request::Last {
                how: LastDelivery::Output,
                number: None,
            }
        );
        // The last transcript is asked for as before.
        let json = serde_json::to_string(&Request::Last {
            how: LastDelivery::Copy,
            number: None,
        })
        .unwrap();
        assert_eq!(json, r#"{"cmd":"last","how":"copy"}"#);
        let json = serde_json::to_string(&Request::Last {
            how: LastDelivery::Print,
            number: Some(2),
        })
        .unwrap();
        assert_eq!(json, r#"{"cmd":"last","how":"print","number":2}"#);
        assert_eq!(
            serde_json::to_string(&Request::ClearHistory).unwrap(),
            r#"{"cmd":"clear_history"}"#
        );
        assert!(serde_json::from_str::<Request>(r#"{"cmd":"explode"}"#).is_err());
    }

    #[test]
    fn roundtrip_over_socket() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("diktat.sock");
        let listener = bind(&path).unwrap();
        let (tx, rx) = mpsc::channel::<ControlMessage>();
        std::thread::spawn(move || serve(listener, tx));
        // A stand-in for the daemon's main loop.
        std::thread::spawn(move || {
            for (request, reply) in rx {
                let response = match request {
                    Request::Status => Response {
                        ok: true,
                        message: "idle".into(),
                        status: Some(Status {
                            state: "idle".into(),
                            ..Status::default()
                        }),
                        text: None,
                        history: None,
                    },
                    Request::Last {
                        how: LastDelivery::Print,
                        ..
                    } => Response::print("the last words"),
                    Request::Toggle { profile } => {
                        Response::ok(format!("toggled {}", profile.unwrap_or_default()))
                    }
                    other => Response::error(format!("unsupported {other:?}")),
                };
                let _ = reply.send(response);
            }
        });

        let r = send(
            &path,
            &Request::Toggle {
                profile: Some("fast".into()),
            },
        )
        .unwrap();
        assert_eq!(r, Response::ok("toggled fast"));
        let r = send(&path, &Request::Status).unwrap();
        assert_eq!(r.status.unwrap().state, "idle");
        let last = Request::Last {
            how: LastDelivery::Print,
            number: None,
        };
        let r = send(&path, &last).unwrap();
        assert_eq!(r, Response::print("the last words"));
        let r = send(&path, &Request::Stop).unwrap();
        assert!(!r.ok);

        // A second daemon must refuse to start on the same socket.
        let err = bind(&path).unwrap_err();
        let expected = format!("already running: process {}", std::process::id());
        assert!(err.to_string().contains(&expected), "{err}");
    }

    #[test]
    fn a_holder_that_does_not_answer_is_named_with_the_way_to_end_it() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("diktat.sock");
        // What a suspended daemon looks like: the kernel accepts, nobody reads.
        let _holder = UnixListener::bind(&path).unwrap();
        let err = make_way_within(&path, Duration::from_millis(300)).unwrap_err();
        let command = format!("kill -9 {}", std::process::id());
        assert!(err.to_string().contains(&command), "{err}");
        assert!(!err.to_string().contains("already running"), "{err}");
        assert!(path.exists());
    }

    #[test]
    fn a_daemon_that_is_shutting_down_is_waited_for() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("diktat.sock");
        let old = UnixListener::bind(&path).unwrap();
        let ends = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(1500));
            drop(old); // killed: the file stays
        });
        bind(&path).unwrap();
        assert!(ends.is_finished());
    }

    #[test]
    fn stale_socket_is_replaced_and_missing_daemon_is_reported() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("diktat.sock");
        drop(UnixListener::bind(&path).unwrap()); // leaves the file behind
        assert!(path.exists());
        let err = send(&path, &Request::Status).unwrap_err();
        assert!(err.to_string().contains("cannot reach"), "{err}");
        bind(&path).unwrap();
    }

    #[test]
    fn bind_refuses_to_replace_a_file_that_is_not_a_socket() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("notes.txt");
        std::fs::write(&path, "keep me").unwrap();
        let err = bind(&path).unwrap_err();
        assert!(err.to_string().contains("not a socket"), "{err}");
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "keep me");
    }

    #[test]
    fn oversized_request_is_rejected_without_waiting_for_its_end() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("diktat.sock");
        let listener = bind(&path).unwrap();
        let (tx, _rx) = mpsc::channel::<ControlMessage>();
        std::thread::spawn(move || serve(listener, tx));
        let mut stream = UnixStream::connect(&path).unwrap();
        // A request line that never ends; the client keeps the connection
        // open. The daemon may hang up before everything is written.
        let _ = stream.write_all(&vec![b'a'; 80 * 1024]);
        let mut answer = String::new();
        BufReader::new(&stream).read_line(&mut answer).unwrap();
        let r: Response = serde_json::from_str(answer.trim()).unwrap();
        assert!(!r.ok && r.message.contains("too long"), "{r:?}");
    }

    #[test]
    fn malformed_request_gets_an_error_response() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("diktat.sock");
        let listener = bind(&path).unwrap();
        let (tx, _rx) = mpsc::channel::<ControlMessage>();
        std::thread::spawn(move || serve(listener, tx));
        let r = raw_exchange(&path, b"not json\n");
        assert!(!r.ok && r.message.contains("invalid request"), "{r:?}");
    }

    #[test]
    fn only_the_same_user_may_connect() {
        assert!(peer_allowed(Some(1000), 1000));
        assert!(!peer_allowed(Some(1001), 1000));
        assert!(!peer_allowed(Some(0), 1000));
        assert!(!peer_allowed(None, 1000));
        // The real check: this process connects to its own socket.
        let (_dir, path) = serve_with(|_| Response::ok("hello"));
        let stream = UnixStream::connect(&path).unwrap();
        assert_eq!(peer_uid(&stream), Some(rustix::process::getuid().as_raw()));
    }

    #[test]
    fn socket_and_its_new_directory_are_private_whatever_the_umask() {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("state").join("diktat").join("diktat.sock");
        let _listener = bind(&path).unwrap();
        let mode = |p: &Path| std::fs::metadata(p).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode(&path), 0o600);
        assert_eq!(mode(path.parent().unwrap()), 0o700);
        assert_eq!(mode(&dir.path().join("state")), 0o700);
    }

    #[test]
    fn the_client_reads_no_more_than_a_bounded_answer() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("diktat.sock");
        let listener = UnixListener::bind(&path).unwrap();
        std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            // An answer line that never ends.
            let chunk = vec![b'x'; 64 * 1024];
            while stream.write_all(&chunk).is_ok() {}
        });
        let err = send(&path, &Request::Status).unwrap_err();
        assert!(format!("{err:#}").contains("invalid response"), "{err:#}");
    }
}
