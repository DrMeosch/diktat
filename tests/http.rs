//! LLM post-processing and model downloads against a local HTTP server.

mod common;

use std::fs;
use std::time::{Duration, Instant};

use common::{serve, Reply, Seen};
use diktat::catalog::{download, sha256_file, DownloadSource};
use diktat::config::PostProcessSpec;
use diktat::llm::HttpLlm;
use diktat::pipeline::PostProcessor;
use sha2::{Digest, Sha256};

fn spec(base_url: &str) -> PostProcessSpec {
    PostProcessSpec {
        provider: "test".into(),
        base_url: base_url.into(),
        api_key: Some("sk-test".into()),
        model: "tiny-llm".into(),
        prompt: "Clean up: ${output}".into(),
        timeout: Duration::from_secs(5),
        temperature: Some(0.0),
        multi_line: false,
    }
}

#[test]
fn llm_request_and_response() {
    let (url, seen) = serve(|_| {
        Reply::json(
            200,
            r#"{"choices":[{"message":{"role":"assistant","content":"<think>ok</think>Hello, world."}}]}"#,
        )
    });
    let out = HttpLlm
        .post_process(&spec(&format!("{url}/v1")), "helo wrld")
        .unwrap();
    assert_eq!(out, "Hello, world.");

    let request = seen.recv_timeout(Duration::from_secs(5)).unwrap();
    assert_eq!(request.method, "POST");
    assert_eq!(request.path, "/v1/chat/completions");
    assert_eq!(request.header("authorization"), Some("Bearer sk-test"));
    let body: serde_json::Value = serde_json::from_str(&request.body).unwrap();
    assert_eq!(body["model"], "tiny-llm");
    assert_eq!(body["messages"][0]["content"], "Clean up: helo wrld");
    assert_eq!(body["temperature"], 0.0);
}

#[test]
fn llm_without_key_sends_no_authorization() {
    let (url, seen) = serve(|_| Reply::json(200, r#"{"choices":[{"message":{"content":"x"}}]}"#));
    let mut s = spec(&url);
    s.api_key = None;
    HttpLlm.post_process(&s, "t").unwrap();
    let request = seen.recv_timeout(Duration::from_secs(5)).unwrap();
    assert_eq!(request.header("authorization"), None);
}

#[test]
fn llm_http_errors_are_reported_with_the_server_message() {
    let (url, _seen) =
        serve(|_| Reply::json(401, r#"{"error":{"message":"Incorrect API key provided"}}"#));
    let err = HttpLlm
        .post_process(&spec(&url), "t")
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("401") && err.contains("Incorrect API key"),
        "{err}"
    );

    let (url, _seen) = serve(|_| Reply::bytes(200, b"<html>not json</html>"));
    assert!(HttpLlm.post_process(&spec(&url), "t").is_err());
}

#[test]
fn llm_errors_never_carry_the_transcript() {
    // Gateways and proxies often repeat the request in their error pages.
    let transcript = "my account number is 12345";
    for (status, json) in [(502, false), (500, true)] {
        let (url, _seen) = serve(move |request| {
            let echo = request.body.clone();
            if json {
                Reply::json(
                    status,
                    &serde_json::json!({ "error": { "request": echo } }).to_string(),
                )
            } else {
                Reply::bytes(status, format!("<pre>bad gateway: {echo}</pre>").as_bytes())
            }
        });
        let err = format!(
            "{:#}",
            HttpLlm.post_process(&spec(&url), transcript).unwrap_err()
        );
        assert!(err.contains(&status.to_string()), "{err}");
        assert!(!err.contains("12345"), "{err}");
    }
}

#[test]
fn llm_request_gives_up_after_the_timeout() {
    let (url, _seen) = serve(|_| {
        std::thread::sleep(Duration::from_secs(3));
        Reply::json(200, r#"{"choices":[{"message":{"content":"late"}}]}"#)
    });
    let mut s = spec(&url);
    s.timeout = Duration::from_millis(300);
    let started = Instant::now();
    assert!(HttpLlm.post_process(&s, "t").is_err());
    assert!(started.elapsed() < Duration::from_secs(2));
}

#[test]
fn llm_unreachable_server_is_an_error() {
    // Nothing listens on port 9 (discard) on localhost.
    let err = HttpLlm
        .post_process(&spec("http://127.0.0.1:9/v1"), "t")
        .unwrap_err();
    assert!(format!("{err:#}").contains("request to"), "{err:#}");
}

#[test]
fn llm_requests_to_this_machine_never_use_a_proxy() {
    const CHILD: &str = "DIKTAT_TEST_PROXY_CHILD";
    // TEST-NET-1: another machine, reached only through the proxy.
    const REMOTE: &str = "192.0.2.1";
    if let Ok(local) = std::env::var(CHILD) {
        HttpLlm.post_process(&spec(&local), "local words").unwrap();
        // The test proxy opens no tunnel, so this one fails.
        let remote = spec(&format!("https://{REMOTE}/v1"));
        assert!(HttpLlm.post_process(&remote, "t").is_err());
        return;
    }
    let (url, seen) = serve(|_| Reply::json(200, r#"{"choices":[{"message":{"content":"x"}}]}"#));
    let (proxy, proxied) = serve(|_| Reply::bytes(200, b""));
    // The proxy comes from the environment, which parallel tests share.
    let mut child = std::process::Command::new(std::env::current_exe().unwrap());
    child.args(["--exact", "llm_requests_to_this_machine_never_use_a_proxy"]);
    for name in ["NO_PROXY", "ALL_PROXY", "HTTPS_PROXY", "HTTP_PROXY"] {
        child.env_remove(name).env_remove(name.to_lowercase());
    }
    child.env("http_proxy", proxy);
    child.env(CHILD, url.replace("127.0.0.1", "localhost"));
    let output = child.output().unwrap();

    let proxied: Vec<String> = proxied.try_iter().map(|r| r.path).collect();
    assert_eq!(proxied, [format!("{REMOTE}:443")]);
    assert!(output.status.success(), "{output:?}");
    let request = seen.try_recv().unwrap();
    assert!(request.body.contains("local words"), "{}", request.body);
}

fn payload() -> Vec<u8> {
    (0..300_000u32).map(|i| (i * 31 % 251) as u8).collect()
}

fn sha(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

fn source(url: &str, data: &[u8]) -> DownloadSource {
    DownloadSource {
        url: format!("{url}/repo/resolve/rev/model.gguf"),
        size: data.len() as u64,
        sha256: sha(data),
    }
}

#[test]
fn download_writes_verified_file() {
    let data = payload();
    let served = data.clone();
    let (url, seen) = serve(move |_| Reply::bytes(200, &served));
    let dir = tempfile::tempdir().unwrap();
    let dest = dir.path().join("models/model.gguf");
    let mut reported = Vec::new();
    download(&source(&url, &data), &dest, &mut |done, total| {
        reported.push((done, total))
    })
    .unwrap();

    assert_eq!(fs::read(&dest).unwrap(), data);
    assert_eq!(sha256_file(&dest).unwrap(), sha(&data));
    assert!(!dir.path().join("models/model.gguf.part").exists());
    assert_eq!(
        reported.last(),
        Some(&(data.len() as u64, data.len() as u64))
    );
    let request = seen.recv_timeout(Duration::from_secs(5)).unwrap();
    assert_eq!(request.path, "/repo/resolve/rev/model.gguf");
    assert_eq!(request.header("range"), None);
}

#[test]
fn download_resumes_partial_file() {
    let data = payload();
    let served = data.clone();
    let (url, seen) = serve(move |request| {
        let from: usize = request
            .header("range")
            .and_then(|r| r.strip_prefix("bytes="))
            .and_then(|r| r.trim_end_matches('-').parse().ok())
            .expect("resume must send a Range header");
        Reply::bytes(206, &served[from..])
    });
    let dir = tempfile::tempdir().unwrap();
    let dest = dir.path().join("model.gguf");
    fs::write(dir.path().join("model.gguf.part"), &data[..100_000]).unwrap();
    download(&source(&url, &data), &dest, &mut |_, _| {}).unwrap();
    assert_eq!(fs::read(&dest).unwrap(), data);
    let request = seen.recv_timeout(Duration::from_secs(5)).unwrap();
    assert_eq!(request.header("range"), Some("bytes=100000-"));
}

#[test]
fn download_restarts_when_server_ignores_range() {
    let data = payload();
    let served = data.clone();
    let (url, _seen) = serve(move |_| Reply::bytes(200, &served));
    let dir = tempfile::tempdir().unwrap();
    let dest = dir.path().join("model.gguf");
    fs::write(dir.path().join("model.gguf.part"), b"stale partial data").unwrap();
    download(&source(&url, &data), &dest, &mut |_, _| {}).unwrap();
    assert_eq!(fs::read(&dest).unwrap(), data);
}

#[test]
fn download_completes_from_full_partial_without_network() {
    // A complete .part (e.g. interrupted right before the rename) only needs verifying.
    let data = payload();
    let dir = tempfile::tempdir().unwrap();
    let dest = dir.path().join("model.gguf");
    fs::write(dir.path().join("model.gguf.part"), &data).unwrap();
    download(&source("http://127.0.0.1:9", &data), &dest, &mut |_, _| {}).unwrap();
    assert_eq!(fs::read(&dest).unwrap(), data);
}

#[test]
fn download_rejects_corrupt_data_and_http_errors() {
    let data = payload();
    let mut corrupt = data.clone();
    corrupt[1234] ^= 0xff;
    let (url, _seen) = serve(move |_| Reply::bytes(200, &corrupt));
    let dir = tempfile::tempdir().unwrap();
    let dest = dir.path().join("model.gguf");
    let err = download(&source(&url, &data), &dest, &mut |_, _| {}).unwrap_err();
    assert!(err.to_string().contains("checksum mismatch"), "{err}");
    assert!(!dest.exists());
    assert!(!dir.path().join("model.gguf.part").exists());

    let (url, _seen) = serve(|_| Reply::bytes(404, b"not found"));
    let err = download(&source(&url, &data), &dest, &mut |_, _| {}).unwrap_err();
    assert!(err.to_string().contains("HTTP 404"), "{err}");
    assert!(!dest.exists());

    // Truncated transfer: the file must not be moved into place.
    let short = data[..1000].to_vec();
    let (url, _seen) = serve(move |_| Reply::bytes(200, &short));
    let err = download(&source(&url, &data), &dest, &mut |_, _| {}).unwrap_err();
    assert!(err.to_string().contains("incomplete"), "{err}");
    assert!(!dest.exists());
}

/// Start of the byte range a resuming download asks for.
fn range_start(request: &Seen) -> Option<usize> {
    request
        .header("range")?
        .strip_prefix("bytes=")?
        .trim_end_matches('-')
        .parse()
        .ok()
}

/// A server that honours Range requests for `data`.
fn serve_ranges(data: &[u8]) -> (String, std::sync::mpsc::Receiver<Seen>) {
    let served = data.to_vec();
    serve(move |request| match range_start(request) {
        Some(from) => Reply::bytes(206, &served[from..]),
        None => Reply::bytes(200, &served),
    })
}

#[test]
fn interrupted_download_keeps_the_partial_file_and_resumes() {
    let data = payload();
    let served = data.clone();
    let head = data[..100_000].to_vec();
    let (url, seen) = serve(move |request| match range_start(request) {
        Some(from) => Reply::bytes(206, &served[from..]),
        // The first transfer breaks off after 100 kB.
        None => Reply::bytes(200, &head).declaring(served.len()),
    });
    let dir = tempfile::tempdir().unwrap();
    let dest = dir.path().join("model.gguf");
    let part = dir.path().join("model.gguf.part");
    let source = source(&url, &data);

    let err = download(&source, &dest, &mut |_, _| {}).unwrap_err();
    assert!(format!("{err:#}").contains("resume"), "{err:#}");
    assert!(!dest.exists());
    let kept = fs::metadata(&part).unwrap().len();
    assert_eq!(kept, 100_000);

    download(&source, &dest, &mut |_, _| {}).unwrap();
    assert_eq!(fs::read(&dest).unwrap(), data);
    assert!(!part.exists());
    let first = seen.recv_timeout(Duration::from_secs(5)).unwrap();
    assert_eq!(first.header("range"), None);
    let second = seen.recv_timeout(Duration::from_secs(5)).unwrap();
    assert_eq!(second.header("range"), Some("bytes=100000-"));
}

#[test]
fn download_reports_progress_from_the_resume_offset_to_the_total() {
    let data = payload();
    let total = data.len() as u64;
    let (url, _seen) = serve_ranges(&data);
    let dir = tempfile::tempdir().unwrap();
    let dest = dir.path().join("model.gguf");
    fs::write(dir.path().join("model.gguf.part"), &data[..100_000]).unwrap();
    let mut reported = Vec::new();
    download(&source(&url, &data), &dest, &mut |done, of| {
        reported.push((done, of))
    })
    .unwrap();
    assert_eq!(reported.first(), Some(&(100_000, total)));
    assert_eq!(reported.last(), Some(&(total, total)));
    assert!(reported.windows(2).all(|pair| pair[0].0 <= pair[1].0));
}

#[test]
fn checksum_failure_after_a_resume_starts_over_on_the_next_attempt() {
    let data = payload();
    let (url, seen) = serve_ranges(&data);
    let dir = tempfile::tempdir().unwrap();
    let dest = dir.path().join("model.gguf");
    let part = dir.path().join("model.gguf.part");
    // Left over from other content: the right length so far, the wrong bytes.
    fs::write(&part, vec![0u8; 100_000]).unwrap();
    let source = source(&url, &data);

    let err = download(&source, &dest, &mut |_, _| {}).unwrap_err();
    assert!(err.to_string().contains("checksum mismatch"), "{err}");
    assert!(!dest.exists());
    assert!(!part.exists(), "the corrupt partial file is removed");

    download(&source, &dest, &mut |_, _| {}).unwrap();
    assert_eq!(fs::read(&dest).unwrap(), data);
    let first = seen.recv_timeout(Duration::from_secs(5)).unwrap();
    assert_eq!(first.header("range"), Some("bytes=100000-"));
    let second = seen.recv_timeout(Duration::from_secs(5)).unwrap();
    assert_eq!(second.header("range"), None);
}

#[test]
fn download_discards_a_partial_file_larger_than_the_model() {
    let data = payload();
    let (url, seen) = serve_ranges(&data);
    let dir = tempfile::tempdir().unwrap();
    let dest = dir.path().join("model.gguf");
    let stale = vec![7u8; data.len() + 10];
    fs::write(dir.path().join("model.gguf.part"), stale).unwrap();
    download(&source(&url, &data), &dest, &mut |_, _| {}).unwrap();
    assert_eq!(fs::read(&dest).unwrap(), data);
    let request = seen.recv_timeout(Duration::from_secs(5)).unwrap();
    assert_eq!(request.header("range"), None);
}

#[test]
fn a_server_sending_more_than_the_model_is_cut_off() {
    let data = payload();
    let mut padded = data.clone();
    padded.extend(std::iter::repeat_n(0u8, 2_000_000));
    let (url, _seen) = serve(move |_| Reply::bytes(200, &padded));
    let dir = tempfile::tempdir().unwrap();
    let dest = dir.path().join("model.gguf");
    let err = download(&source(&url, &data), &dest, &mut |_, _| {}).unwrap_err();
    assert!(err.to_string().contains("sent more than"), "{err}");
    assert!(!dest.exists());
    assert!(!dir.path().join("model.gguf.part").exists());
}

#[test]
fn unreachable_server_keeps_the_partial_file_for_later() {
    let data = payload();
    let dir = tempfile::tempdir().unwrap();
    let dest = dir.path().join("model.gguf");
    let part = dir.path().join("model.gguf.part");
    fs::write(&part, &data[..100_000]).unwrap();
    // Nothing listens on port 9 (discard) on localhost.
    let source = source("http://127.0.0.1:9", &data);
    let err = download(&source, &dest, &mut |_, _| {}).unwrap_err();
    assert!(format!("{err:#}").contains("download of"), "{err:#}");
    assert!(!dest.exists());
    assert_eq!(fs::read(&part).unwrap(), &data[..100_000]);
}

#[test]
fn checksum_is_compared_without_regard_to_case_and_may_be_absent_for_configured_models() {
    let data = payload();
    let (url, _seen) = serve_ranges(&data);
    let dir = tempfile::tempdir().unwrap();

    let mut upper = source(&url, &data);
    upper.sha256 = upper.sha256.to_uppercase();
    let dest = dir.path().join("upper.gguf");
    download(&upper, &dest, &mut |_, _| {}).unwrap();
    assert_eq!(fs::read(&dest).unwrap(), data);

    // A configured model may say neither size nor checksum (the catalog
    // refuses such entries of its own); it still downloads.
    let unverified = DownloadSource {
        url: upper.url.clone(),
        size: 0,
        sha256: String::new(),
    };
    let dest = dir.path().join("unverified.gguf");
    download(&unverified, &dest, &mut |_, _| {}).unwrap();
    assert_eq!(fs::read(&dest).unwrap(), data);
}

#[test]
fn an_unverifiable_download_over_plain_http_is_refused() {
    let source = DownloadSource {
        // TEST-NET-1: refused before anything connects to it.
        url: "http://192.0.2.1/a/b/resolve/main/m.bin".into(),
        size: 0,
        sha256: String::new(),
    };
    let dir = tempfile::tempdir().unwrap();
    let started = Instant::now();
    let err = download(&source, &dir.path().join("m.bin"), &mut |_, _| {}).unwrap_err();
    assert!(err.to_string().contains("sha256"), "{err}");
    assert!(started.elapsed() < Duration::from_secs(1));
}

#[test]
fn an_unverifiable_download_is_not_redirected_to_plain_http_elsewhere() {
    let (other, _seen) = serve(|_| Reply::bytes(200, b"tampered"));
    // 0.0.0.0 reaches this machine but does not count as loopback.
    let location = format!("{}/m.bin", other.replace("127.0.0.1", "0.0.0.0"));
    let (url, _seen) = serve(move |_| {
        let mut reply = Reply::bytes(302, b"");
        reply.headers.push(("Location".into(), location.clone()));
        reply
    });
    let source = DownloadSource {
        url: format!("{url}/m.bin"),
        size: 0,
        sha256: String::new(),
    };
    let dir = tempfile::tempdir().unwrap();
    let dest = dir.path().join("m.bin");
    let err = download(&source, &dest, &mut |_, _| {}).unwrap_err();
    assert!(err.to_string().contains("redirects"), "{err}");
    assert!(!dest.exists());
}

#[test]
fn fetch_model_downloads_once_and_then_leaves_the_file_alone() {
    let data = payload();
    let (url, seen) = serve_ranges(&data);
    let dir = tempfile::tempdir().unwrap();
    let dest = dir.path().join("model.gguf");
    let source = source(&url, &data);
    diktat::daemon::fetch_model("test-model", &source, &dest).unwrap();
    assert_eq!(fs::read(&dest).unwrap(), data);
    seen.recv_timeout(Duration::from_secs(5)).unwrap();

    // Present now: no second request, whatever the server would say.
    diktat::daemon::fetch_model("test-model", &source, &dest).unwrap();
    assert!(seen.recv_timeout(Duration::from_millis(200)).is_err());
}

#[test]
fn a_leftover_partial_file_of_unknown_size_is_restarted() {
    let data = payload();
    let body = data.clone();
    let (url, seen) = serve(move |request| match range_start(request) {
        None => Reply::bytes(200, &body),
        Some(_) => Reply::bytes(500, b"unexpected range request"),
    });
    let dir = tempfile::tempdir().unwrap();
    let dest = dir.path().join("model.bin");
    fs::write(dir.path().join("model.bin.part"), vec![0xAB; 1000]).unwrap();
    let size_unknown = DownloadSource {
        size: 0,
        sha256: String::new(),
        ..source(&url, &data)
    };
    download(&size_unknown, &dest, &mut |_, _| {}).unwrap();
    assert_eq!(fs::read(&dest).unwrap(), data);
    let request = seen.recv_timeout(Duration::from_secs(5)).unwrap();
    assert_eq!(request.header("range"), None);

    // With a known size the same answer is an error.
    fs::remove_file(&dest).unwrap();
    fs::write(dir.path().join("model.bin.part"), &data[..1000]).unwrap();
    let (url, _seen) = serve(|_| Reply::bytes(416, b""));
    let err = download(&source(&url, &data), &dest, &mut |_, _| {}).unwrap_err();
    assert!(err.to_string().contains("HTTP 416"), "{err}");
}
