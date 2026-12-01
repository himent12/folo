use std::io::{Read, Write};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use super::*;

pub(crate) fn http_resp(status: &str, extra_headers: &str, body: &[u8]) -> Vec<u8> {
    let extra = if extra_headers.is_empty() { String::new() } else { format!("{extra_headers}\r\n") };
    let mut out =
        format!("HTTP/1.1 {status}\r\n{extra}Content-Length: {}\r\nConnection: close\r\n\r\n", body.len())
            .into_bytes();
    out.extend_from_slice(body);
    out
}

pub(crate) fn serve_raw_recording(
    responses: Vec<Vec<u8>>,
) -> (String, Arc<Mutex<Vec<String>>>, std::thread::JoinHandle<()>) {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let seen = Arc::new(Mutex::new(Vec::new()));
    let seen_srv = seen.clone();
    let handle = std::thread::spawn(move || {
        for resp in responses {
            let (mut s, _) = listener.accept().unwrap();
            let mut buf = [0u8; 2048];
            let n = s.read(&mut buf).unwrap_or(0);
            seen_srv.lock().unwrap().push(String::from_utf8_lossy(&buf[..n]).into_owned());
            let _ = s.write_all(&resp);
            let _ = s.flush();
        }
    });
    (format!("http://{addr}"), seen, handle)
}

pub(crate) fn serve_raw(responses: Vec<Vec<u8>>) -> (String, std::thread::JoinHandle<()>) {
    let (base, _, handle) = serve_raw_recording(responses);
    (base, handle)
}

#[test]
fn encodes_segments() {
    assert_eq!(encode("ds_1"), "ds_1");
    assert_eq!(encode("a/b c"), "a%2Fb%20c");
}

#[test]
fn check_base_url_validates_scheme_host_port_and_forbids_userinfo_or_query() {
    for ok in [
        "http://127.0.0.1:7878",
        "http://127.0.0.1:7878/",
        "HTTP://127.0.0.1:7878/Folo/",
        "https://folo.example.com",
        "https://folo.example.com:8443/prefix/",
        "HtTpS://gpu-box.example.com:7878/SubPath",
        "http://localhost:7878",
        "http://[::1]:7878",
        "HTTPS://[::1]:7878",
    ] {
        assert!(check_base_url(ok).is_ok(), "{ok:?} should be valid");
    }
    for bad in [
        "",
        "127.0.0.1:7878",
        "ftp://127.0.0.1:7878",
        "http://",
        "https://",
        "http:///",
        "http:///api",
        "http://:7878",
        "http://127.0.0.1:",
        "http://127.0.0.1:0",
        "http://127.0.0.1:65536",
        "http://127.0.0.1:70000",
        "http://127.0.0.1:abc",
        "http://[::1",
        "http://[::1]:abc",
        "http://[not-ipv6]:7878",
        "http://[::1]junk:7878",
        "http://user:pass@127.0.0.1:7878",
        "http://127.0.0.1:7878?token=abc",
        "http://127.0.0.1:7878#frag",
        "http://127.0.0.1:7878 bad",
    ] {
        assert!(check_base_url(bad).is_err(), "{bad:?} should be rejected");
    }
}

#[test]
fn an_unreachable_server_is_transient_and_keeps_the_token_out_of_debug() {
    let c =
        Client::with_timeouts("http://127.0.0.1:9/", Duration::from_millis(100), Duration::from_millis(100))
            .token("s3cret");
    assert_eq!(c.base(), "http://127.0.0.1:9");
    assert!(!format!("{c:?}").contains("s3cret"));
    let e = c.get::<serde_json::Value>("/health").unwrap_err();
    assert_eq!((e.code(), e.status), (UNREACHABLE, None));
    assert!(e.is_unreachable() && e.is_transient());
    assert!(!format!("{e}").contains("s3cret"));
}

#[test]
fn local_request_errors_are_non_transient_and_skip_transfer_retries() {
    const BAD_SECRET: &str = "bad\ntoken_secret_123";
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    listener.set_nonblocking(true).unwrap();

    let bad_tok = Client::new(&format!("http://{addr}")).token(BAD_SECRET);
    let e = bad_tok.get::<serde_json::Value>("/health").unwrap_err();
    assert_eq!((e.status, e.code()), (Some(StatusCode::BAD_REQUEST), "bad_request"));
    assert!(!e.is_transient() && !e.is_unreachable() && !e.error.message.contains(BAD_SECRET), "{e:?}");

    let se = bad_tok.get_range_to("/m/weights", 0..4, None, &mut Vec::new(), || false).unwrap_err();
    assert!(
        matches!(se, StreamError::Http(ref err) if err.status == Some(StatusCode::BAD_REQUEST) && !err.is_transient()),
        "{se:?}"
    );

    let stop_calls = AtomicUsize::new(0);
    let stop = || {
        stop_calls.fetch_add(1, Ordering::SeqCst);
        false
    };
    let mut ctl = transfer::Control { progress: &mut |_| {}, stop: &stop, backoff: Duration::from_secs(5) };
    let req = folo_api::CreateUpload {
        kind: folo_api::UploadKind::Model,
        name: "m".into(),
        format: folo_api::DatasetFormat::Auto,
        fingerprint: None,
        bytes: Some(4),
    };
    let t0 = Instant::now();
    let te = transfer::upload(&bad_tok, &req, |w| w.write_all(b"abcd"), &mut ctl).unwrap_err();
    assert!(t0.elapsed() < Duration::from_secs(1), "must not sleep/retry local request errors");
    assert!(
        matches!(te, transfer::TransferError::Failed(ref err) if err.status == Some(StatusCode::BAD_REQUEST) && !err.is_transient()),
        "{te:?}"
    );
    assert!(listener.accept().is_err(), "local request error must not open a TCP connection");

    let bad_uri = Client::new("http://bad host:7878").get::<serde_json::Value>("/health").unwrap_err();
    assert_eq!((bad_uri.status, bad_uri.code()), (Some(StatusCode::BAD_REQUEST), "bad_request"));
    assert!(!bad_uri.is_transient() && !bad_uri.is_unreachable(), "{bad_uri:?}");
}

#[test]
fn a_deadline_ends_a_call_the_server_never_answers() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let c = Client::new(&format!("http://{}", listener.local_addr().unwrap()));
    let r = std::thread::scope(|scope| {
        let (done, answer) = std::sync::mpsc::channel();
        scope.spawn(move || {
            let _ = done.send(
                c.until(Instant::now() + Duration::from_millis(50)).get::<serde_json::Value>("/health"),
            );
        });
        let got = answer.recv_timeout(Duration::from_secs(60));
        drop(listener);
        got.expect("the deadline did not end the call")
    });
    assert!(r.unwrap_err().is_unreachable());
}

#[test]
fn only_some_statuses_are_transient() {
    let c = Client::new("http://127.0.0.1:9");
    let body = br#"{"error":{"code":"run_not_found","message":"no run 'x'","hint":null}}"#;
    let e = c.failure(StatusCode::NOT_FOUND, body);
    assert_eq!((e.code(), e.is_transient()), ("run_not_found", false));
    let e = c.failure(StatusCode::BAD_GATEWAY, b"<html>502 Bad Gateway</html>");
    assert_eq!((e.code(), e.is_transient()), ("bad_gateway", true));
    assert!(e.error.message.contains("502 Bad Gateway"), "{}", e.error.message);
    let e = c.failure(StatusCode::NOT_FOUND, b"404 page not found");
    assert_eq!((e.code(), e.is_transient()), ("bad_gateway", true));
    for (status, transient) in
        [(400, false), (500, false), (520, true), (522, true), (524, true), (525, false)]
    {
        assert_eq!(
            c.failure(StatusCode::from_u16(status).unwrap(), b"").is_transient(),
            transient,
            "{status}"
        );
    }
}

#[test]
fn get_range_to_streams_validates_headers_and_checks_stop() {
    let payload: Vec<u8> = (0..(STREAM_CHUNK * 2 + 17)).map(|i| (i % 251) as u8).collect();
    let total = payload.len();
    let ok_206 = http_resp(
        "206 Partial Content",
        &format!("Content-Range: bytes 0-{}/{total}\r\nETag: \"v1\"", total - 1),
        &payload,
    );
    let huge_403 = http_resp("403 Forbidden", "", &vec![b'e'; MAX_ERROR_BODY as usize + 64 * 1024]);
    let truncated = format!(
        "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes 0-99/100\r\nETag: \"v1\"\r\nContent-Length: 100\r\nConnection: close\r\n\r\n{}",
        "x".repeat(20)
    )
    .into_bytes();

    let (base, handle) = serve_raw(vec![
        ok_206.clone(),
        http_resp("206 Partial Content", "ETag: \"v1\"", b"abcd"),
        http_resp("206 Partial Content", "Content-Range: bytes 4-7/8\r\nETag: \"v1\"", b"abcd"),
        http_resp("206 Partial Content", "Content-Range: bytes 0-5/8\r\nETag: \"v1\"", b"abcd"),
        http_resp("200 OK", "ETag: \"v1\"", b"abcd"),
        huge_403,
        truncated,
        ok_206,
    ]);
    let client = Client::new(&base);

    let mut out = Vec::new();
    let meta = client.get_range_to("/m/weights", 0..total as u64, None, &mut out, || false).unwrap();
    assert_eq!(meta, StreamedPart { written: total as u64, total: total as u64, etag: "\"v1\"".into() });
    assert_eq!(out, payload);

    for (range, want_status, check_empty) in [
        (0..4, StatusCode::BAD_GATEWAY, true),
        (0..4, StatusCode::BAD_GATEWAY, true),
        (0..6, StatusCode::BAD_GATEWAY, false),
        (10..14, StatusCode::BAD_GATEWAY, true),
        (0..4, StatusCode::FORBIDDEN, true),
    ] {
        let mut out = Vec::new();
        let err = client.get_range_to("/m/weights", range, None, &mut out, || false).unwrap_err();
        assert!(
            matches!(err, StreamError::Http(ref e) if e.status == Some(want_status)
                && (want_status != StatusCode::FORBIDDEN || !e.is_transient())),
            "{err:?}"
        );
        if check_empty {
            assert!(out.is_empty());
        }
    }

    let err = client.get_range_to("/m/weights", 0..100, None, &mut Vec::new(), || false).unwrap_err();
    assert!(matches!(err, StreamError::Http(e) if e.is_transient()));

    let stopped = Arc::new(AtomicBool::new(false));
    struct StopAfterFirstChunk {
        stopped: Arc<AtomicBool>,
        bytes: usize,
    }
    impl Write for StopAfterFirstChunk {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            self.bytes += buf.len();
            self.stopped.store(true, Ordering::SeqCst);
            Ok(buf.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    let mut sink = StopAfterFirstChunk { stopped: stopped.clone(), bytes: 0 };
    let err = client
        .get_range_to("/m/weights", 0..total as u64, None, &mut sink, || stopped.load(Ordering::SeqCst))
        .unwrap_err();
    assert!(matches!(err, StreamError::Stopped));
    assert!(sink.bytes > 0 && sink.bytes < total, "stopped mid-stream at {} / {total}", sink.bytes);

    handle.join().unwrap();
}

#[test]
fn redirects_are_not_followed() {
    let target = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let target_addr = target.local_addr().unwrap();
    target.set_nonblocking(true).unwrap();

    let (base, handle) =
        serve_raw(vec![http_resp("302 Found", &format!("Location: http://{target_addr}/api/health"), b"")]);
    let client = Client::with_timeouts(&base, Duration::from_secs(2), Duration::from_secs(5)).token("s3cret");
    let err = client.get::<serde_json::Value>("/health").unwrap_err();
    handle.join().unwrap();
    assert_eq!(
        (err.status, err.code(), err.is_transient()),
        (Some(StatusCode::FOUND), NOT_FOLO, false),
        "{err:?}"
    );
    assert!(target.accept().is_err(), "redirect target must not be contacted");
}

#[test]
fn non_2xx_error_bodies_are_capped_tokens_scrubbed_and_expired_deadlines_never_send() {
    const SECRET: &str = "tok_secret_1234567890";
    let c = Client::new("http://127.0.0.1:9").token(SECRET);

    let env = format!(
        r#"{{"error":{{"code":"err_{SECRET}","message":"bad token {SECRET}","hint":"check {SECRET}"}}}}"#
    );
    let e = c.failure(StatusCode::UNAUTHORIZED, env.as_bytes());
    assert_eq!(e.code(), NOT_FOLO, "{e:?}");
    assert!(!e.error.message.contains(SECRET) && e.error.message.contains("[redacted]"), "{e:?}");
    assert!(
        e.error.hint.as_deref().is_some_and(|h| !h.contains(SECRET) && h.contains("[redacted]")),
        "{e:?}"
    );
    let raw = format!("{} {SECRET}", "x".repeat(195));
    assert!(!c.failure(StatusCode::BAD_GATEWAY, raw.as_bytes()).error.message.contains(&SECRET[..8]));

    let err = c.get_range_to("/m/weights", 5..5, None, &mut Vec::new(), || false).unwrap_err();
    assert!(
        matches!(err, StreamError::Http(e) if e.status == Some(StatusCode::BAD_REQUEST) && !e.is_transient())
    );

    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    listener.set_nonblocking(true).unwrap();
    let past = Instant::now().checked_sub(Duration::from_secs(1)).unwrap_or_else(Instant::now);
    let e = Client::new(&format!("http://{addr}"))
        .until(past)
        .post_empty::<serde_json::Value>("/runs")
        .unwrap_err();
    assert!(e.is_unreachable());
    assert!(listener.accept().is_err(), "expired deadline must not connect");

    let huge = http_resp("403 Forbidden", "", &vec![b'e'; MAX_ERROR_BODY as usize + 64 * 1024]);
    let (base, srv) = serve_raw(vec![huge]);
    let e = Client::new(&base).get::<serde_json::Value>("/health").unwrap_err();
    srv.join().unwrap();
    assert_eq!((e.status, e.is_transient()), (Some(StatusCode::FORBIDDEN), false));
}

#[test]
fn tls_ca_rejects_missing_empty_and_malformed_pem() {
    let dir = folo_test_support::TestDir::new("client-tls-ca");
    let t = Duration::from_secs(2);
    for (pem, want) in [
        (&b"not a pem"[..], "no PEM certificates"),
        (
            b"-----BEGIN CERTIFICATE-----\n!!!not-base64!!!\n-----END CERTIFICATE-----\n",
            "invalid PEM certificate",
        ),
        (b"-----BEGIN CERTIFICATE-----\nAA==\n-----END CERTIFICATE-----\n", "not a valid X.509 trust anchor"),
    ] {
        let err = Client::with_tls_ca_pem("https://127.0.0.1:7878", t, t, pem).unwrap_err();
        assert!(err.contains(want), "{err}");
    }

    let err = Client::with_tls_ca_file("https://127.0.0.1:7878", t, t, &dir.join("missing.pem")).unwrap_err();
    assert!(err.contains("does not exist"), "{err}");

    let empty = dir.join("empty.pem");
    std::fs::write(&empty, b"").unwrap();
    let err = Client::with_tls_ca_file("https://127.0.0.1:7878", t, t, &empty).unwrap_err();
    assert!(err.contains("no PEM certificates"), "{err}");

    let sentinel = "SECRETKEYBYTES9999";
    let mangled = format!("-----BEGIN PRIVATE KEY-----{sentinel}-----END PRIVATE KEY-----");
    let err = Client::with_tls_ca_pem("https://127.0.0.1:7878", t, t, mangled.as_bytes()).unwrap_err();
    assert!(!err.contains(sentinel) && !err.contains("83, 69, 67"), "{err}");
}
