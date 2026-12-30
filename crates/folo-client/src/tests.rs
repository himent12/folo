use std::io::{BufRead, Read, Write};
use std::net::TcpListener;
use std::sync::atomic::{AtomicBool, Ordering};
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
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let seen = Arc::new(Mutex::new(Vec::new()));
    let seen_srv = seen.clone();
    let handle = std::thread::spawn(move || {
        for resp in responses {
            let (mut s, _) = listener.accept().unwrap();
            let mut buf = [0u8; 2048];
            let n = s.read(&mut buf).unwrap_or(0);
            seen_srv.lock().unwrap().push(String::from_utf8_lossy(&buf[..n]).into_owned());
            let _ = s.write_all(&resp).and_then(|()| s.flush());
        }
    });
    (format!("http://{addr}"), seen, handle)
}

pub(crate) fn serve_raw(responses: Vec<Vec<u8>>) -> (String, std::thread::JoinHandle<()>) {
    let (base, _, handle) = serve_raw_recording(responses);
    (base, handle)
}

fn nonblocking_listener() -> (TcpListener, std::net::SocketAddr) {
    let l = TcpListener::bind("127.0.0.1:0").unwrap();
    let a = l.local_addr().unwrap();
    l.set_nonblocking(true).unwrap();
    (l, a)
}

#[test]
fn url_validation_encoding_and_transient_classification() {
    assert_eq!((encode("ds_1"), encode("a/b c")), ("ds_1".into(), "a%2Fb%20c".into()));
    for ok in [
        "http://127.0.0.1:7878/",
        "HTTP://localhost:7878/Folo/",
        "HtTpS://gpu-box.example.com:8443/Sub",
        "HTTPS://[::1]:7878",
    ] {
        assert!(check_base_url(ok).is_ok(), "{ok:?}");
    }
    for bad in [
        "",
        "127.0.0.1:7878",
        "ftp://127.0.0.1:7878",
        "http://",
        "http:///api",
        "http://:7878",
        "http://127.0.0.1:0",
        "http://127.0.0.1:65536",
        "http://127.0.0.1:abc",
        "http://[::1",
        "http://[not-ipv6]:7878",
        "http://[::1]junk:7878",
        "http://u:p@127.0.0.1:7878",
        "http://127.0.0.1:7878?a=1",
        "http://127.0.0.1:7878#f",
        "http://127.0.0.1:7878 bad",
    ] {
        assert!(check_base_url(bad).is_err(), "{bad:?}");
    }

    let c =
        Client::with_timeouts("http://127.0.0.1:9/", Duration::from_millis(100), Duration::from_millis(100))
            .token("s3cret");
    assert_eq!(c.base(), "http://127.0.0.1:9");
    assert!(!format!("{c:?}").contains("s3cret"));
    let e = c.get::<serde_json::Value>("/health").unwrap_err();
    assert_eq!((e.code(), e.status, e.is_unreachable(), e.is_transient()), (UNREACHABLE, None, true, true));

    assert!(
        !c.failure(
            StatusCode::NOT_FOUND,
            br#"{"error":{"code":"run_not_found","message":"no","hint":null}}"#
        )
        .is_transient()
    );
    assert!(c.failure(StatusCode::NOT_FOUND, b"404 page not found").is_transient());
    for (st, tr) in [(400, false), (500, false), (502, true), (520, true), (524, true), (525, false)] {
        assert_eq!(c.failure(StatusCode::from_u16(st).unwrap(), b"").is_transient(), tr, "{st}");
    }
}

#[test]
fn local_errors_deadlines_scrubbing_and_redirects() {
    const BAD_SECRET: &str = "bad\ntoken_secret_123";
    let (listener, addr) = nonblocking_listener();
    let bad_tok = Client::new(&format!("http://{addr}")).token(BAD_SECRET);
    let e = bad_tok.get::<serde_json::Value>("/health").unwrap_err();
    assert_eq!((e.status, e.code(), e.is_transient()), (Some(StatusCode::BAD_REQUEST), "bad_request", false));
    assert!(!e.error.message.contains(BAD_SECRET));

    let stop = || false;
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
    assert!(
        t0.elapsed() < Duration::from_secs(1)
            && matches!(te, transfer::TransferError::Failed(ref err) if !err.is_transient())
    );
    assert!(
        Client::new("http://bad host:7878").get::<serde_json::Value>("/health").unwrap_err().status
            == Some(StatusCode::BAD_REQUEST)
    );

    let past = Instant::now().checked_sub(Duration::from_secs(1)).unwrap_or_else(Instant::now);
    assert!(
        Client::new(&format!("http://{addr}"))
            .until(past)
            .post_empty::<serde_json::Value>("/runs")
            .unwrap_err()
            .is_unreachable()
    );
    assert!(listener.accept().is_err(), "local error or expired deadline must not connect");

    let silent = TcpListener::bind("127.0.0.1:0").unwrap();
    let c_silent = Client::new(&format!("http://{}", silent.local_addr().unwrap()));
    let r = std::thread::scope(|scope| {
        let (done, answer) = std::sync::mpsc::channel();
        scope.spawn(move || {
            let _ = done.send(
                c_silent
                    .until(Instant::now() + Duration::from_millis(50))
                    .get::<serde_json::Value>("/health"),
            );
        });
        let got = answer.recv_timeout(Duration::from_secs(60));
        drop(silent);
        got.expect("deadline did not end call")
    });
    assert!(r.unwrap_err().is_unreachable());

    const SECRET: &str = "tok_secret_1234567890";
    let c = Client::new("http://127.0.0.1:9").token(SECRET);
    let env =
        format!(r#"{{"error":{{"code":"err_{SECRET}","message":"bad {SECRET}","hint":"check {SECRET}"}}}}"#);
    let e = c.failure(StatusCode::UNAUTHORIZED, env.as_bytes());
    assert!(
        e.code() == NOT_FOLO
            && !e.error.message.contains(SECRET)
            && e.error.hint.as_deref().is_some_and(|h| !h.contains(SECRET))
    );
    assert!(
        !c.failure(StatusCode::BAD_GATEWAY, format!("{} {SECRET}", "x".repeat(195)).as_bytes())
            .error
            .message
            .contains(&SECRET[..8])
    );
    assert!(
        matches!(c.get_range_to("/m/weights", 5..5, None, &mut Vec::new(), || false).unwrap_err(), StreamError::Http(e) if e.status == Some(StatusCode::BAD_REQUEST))
    );

    let (target, target_addr) = nonblocking_listener();
    let huge = http_resp("403 Forbidden", "", &vec![b'e'; MAX_ERROR_BODY as usize + 64 * 1024]);
    let (base, handle) = serve_raw(vec![
        http_resp("302 Found", &format!("Location: http://{target_addr}/api/health"), b""),
        huge,
    ]);
    let cl = Client::with_timeouts(&base, Duration::from_secs(2), Duration::from_secs(5)).token("s3cret");
    let (e302, e403) = (
        cl.get::<serde_json::Value>("/health").unwrap_err(),
        cl.get::<serde_json::Value>("/health").unwrap_err(),
    );
    handle.join().unwrap();
    assert_eq!(
        (e302.status, e302.code(), e403.status, e403.is_transient()),
        (Some(StatusCode::FOUND), NOT_FOLO, Some(StatusCode::FORBIDDEN), false)
    );
    assert!(target.accept().is_err());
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
    let truncated = format!("HTTP/1.1 206 Partial Content\r\nContent-Range: bytes 0-99/100\r\nETag: \"v1\"\r\nContent-Length: 100\r\nConnection: close\r\n\r\n{}", "x".repeat(20)).into_bytes();

    let (base, handle) = serve_raw(vec![
        ok_206.clone(),
        http_resp("206 Partial Content", "ETag: \"v1\"", b"abcd"),
        http_resp("206 Partial Content", "Content-Range: bytes 4-7/8\r\nETag: \"v1\"", b"abcd"),
        http_resp("206 Partial Content", "Content-Range: bytes 0-5/8\r\nETag: \"v1\"", b"abcd"),
        http_resp("200 OK", "ETag: \"v1\"", b"abcd"),
        truncated,
        ok_206,
    ]);
    let client = Client::new(&base);

    let mut out = Vec::new();
    let meta = client.get_range_to("/m/weights", 0..total as u64, None, &mut out, || false).unwrap();
    assert_eq!(
        (meta, out),
        (StreamedPart { written: total as u64, total: total as u64, etag: "\"v1\"".into() }, payload)
    );

    for (range, expect_empty) in [(0..4, true), (0..4, true), (0..6, false), (10..14, true)] {
        let mut sink = Vec::new();
        let err = client.get_range_to("/m/weights", range, None, &mut sink, || false).unwrap_err();
        assert!(
            sink.is_empty() == expect_empty
                && matches!(err, StreamError::Http(ref e) if e.status == Some(StatusCode::BAD_GATEWAY)),
            "{err:?}"
        );
    }
    assert!(
        matches!(client.get_range_to("/m/weights", 0..100, None, &mut Vec::new(), || false).unwrap_err(), StreamError::Http(e) if e.is_transient())
    );

    let stopped = Arc::new(AtomicBool::new(false));
    struct StopAfterFirst(Arc<AtomicBool>, usize);
    impl Write for StopAfterFirst {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            self.1 += buf.len();
            self.0.store(true, Ordering::SeqCst);
            Ok(buf.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    let mut sink = StopAfterFirst(stopped.clone(), 0);
    let err = client
        .get_range_to("/m/weights", 0..total as u64, None, &mut sink, || stopped.load(Ordering::SeqCst))
        .unwrap_err();
    handle.join().unwrap();
    assert!(matches!(err, StreamError::Stopped) && sink.1 > 0 && sink.1 < total);
}

#[test]
fn bodies_are_read_whole_whatever_length_they_declare() {
    let body: Vec<u8> = (0..300_000u32).map(|i| (i % 251) as u8).collect();
    let undeclared = [b"HTTP/1.1 200 OK\r\nConnection: close\r\n\r\n".as_slice(), &body].concat();
    let chunked = b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n3\r\nabc\r\n2\r\nde\r\n0\r\n\r\n";
    // A length no machine could set aside, and one the server does not keep.
    let too_long =
        b"HTTP/1.1 200 OK\r\nContent-Length: 9000000000000000000\r\nConnection: close\r\n\r\nabc".to_vec();
    let cut = b"HTTP/1.1 200 OK\r\nContent-Length: 5\r\nConnection: close\r\n\r\nabc".to_vec();
    let (whole, empty) = (http_resp("200 OK", "", &body), http_resp("200 OK", "", b""));
    let answers = [whole, empty, undeclared, chunked.to_vec(), too_long, cut];
    let (base, handle) = serve_raw(answers.iter().chain(&answers).cloned().collect());
    let client = Client::with_timeouts(&base, Duration::from_secs(5), Duration::from_secs(20));
    for limited in [false, true] {
        let get = || {
            if limited { client.get_bytes_limited("/b", u64::MAX) } else { client.get_bytes("/b") }
                .map(|(_, b)| b)
        };
        assert!(get().unwrap() == body && get().unwrap().is_empty() && get().unwrap() == body);
        assert_eq!(get().unwrap(), b"abcde");
        assert!(get().unwrap_err().is_transient());
        assert!(get().unwrap_err().is_transient());
    }
    handle.join().unwrap();
}

/// An encoded body may be longer than the limit, so only reading it tells, but its declared length reserves nothing
/// beyond the limit.
#[test]
fn a_declared_length_reserves_no_more_than_the_limit() {
    let mut headers = HeaderMap::new();
    headers.insert(CONTENT_LENGTH, "67108864".parse().unwrap());
    for (most, len) in [(0, 0), (5, 5), (4097, 4097), (u64::MAX, 6000)] {
        let bytes = read_body(&headers, std::io::repeat(7).take(6000), most).unwrap();
        assert_eq!(bytes, vec![7; len]);
        assert!(most == u64::MAX || bytes.capacity() <= 64 * 1024, "{most}: {}", bytes.capacity());
    }
    let encoded = |length: u32, body: &[u8]| {
        let head = format!(
            "HTTP/1.1 200 OK\r\nContent-Encoding: x-packed\r\nContent-Length: {length}\r\nConnection: close\r\n\r\n"
        );
        [head.as_bytes(), body].concat()
    };
    let (base, handle) = serve_raw(vec![encoded(67_108_864, &[7; 5000]), encoded(4096, &[7; 4096])]);
    let client = Client::with_timeouts(&base, Duration::from_secs(5), Duration::from_secs(20));
    assert_eq!(client.get_bytes_limited("/b", 4096).unwrap_err().code(), "payload_too_large");
    assert_eq!(client.get_bytes_limited("/b", 4096).unwrap().1, [7; 4096]);
    handle.join().unwrap();
}

#[test]
fn connections_of_parallel_requests_are_reused() {
    const PARALLEL: usize = 8;
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    // Short, so that a request the server never answers fails the test instead of stopping it.
    let client = Client::with_timeouts(&base, Duration::from_secs(5), Duration::from_secs(20)).token("t");
    let client = client.with_idle_connections(PARALLEL);
    let (now, timeouts) = (client.agent.config(), client.agent.config().timeouts());
    assert_eq!(
        (now.max_redirects(), now.http_status_as_error(), timeouts.connect, timeouts.global, &*client.base),
        (0, false, Some(Duration::from_secs(5)), Some(Duration::from_secs(20)), &*base)
    );
    assert_eq!(client.token.as_deref(), Some("t"));
    let accepted = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let (count, together) = (accepted.clone(), Arc::new(std::sync::Barrier::new(PARALLEL)));
    // The server lives until the test process ends: its connections stay open in the client's pool.
    std::thread::spawn(move || {
        for mut stream in listener.incoming().flatten() {
            count.fetch_add(1, Ordering::SeqCst);
            let together = together.clone();
            std::thread::spawn(move || {
                let lines = std::io::BufReader::new(stream.try_clone().unwrap()).lines();
                // A request ends at its empty line, in however many reads it arrives.
                for _ in lines.map_while(|line| line.ok()).filter(String::is_empty) {
                    together.wait();
                    let _ = stream.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\n[]");
                }
            });
        }
    });
    for _ in 0..3 {
        std::thread::scope(|s| {
            for _ in 0..PARALLEL {
                s.spawn(|| client.get::<serde_json::Value>("/runs").unwrap());
            }
        });
    }
    assert_eq!(accepted.load(Ordering::SeqCst), PARALLEL);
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
        assert!(Client::with_tls_ca_pem("https://127.0.0.1:7878", t, t, pem).unwrap_err().contains(want));
    }
    assert!(
        Client::with_tls_ca_file("https://127.0.0.1:7878", t, t, &dir.join("missing.pem"))
            .unwrap_err()
            .contains("does not exist")
    );
    let empty = dir.join("empty.pem");
    std::fs::write(&empty, b"").unwrap();
    assert!(
        Client::with_tls_ca_file("https://127.0.0.1:7878", t, t, &empty)
            .unwrap_err()
            .contains("no PEM certificates")
    );
    let sentinel = "SECRETKEYBYTES9999";
    let err = Client::with_tls_ca_pem(
        "https://127.0.0.1:7878",
        t,
        t,
        format!("-----BEGIN PRIVATE KEY-----{sentinel}-----END PRIVATE KEY-----").as_bytes(),
    )
    .unwrap_err();
    assert!(!err.contains(sentinel) && !err.contains("83, 69, 67"));
}

#[test]
fn tls_provider_prefers_hybrid_x25519_mlkem768_and_reuses_singleton() {
    let p1 = tls_crypto_provider();
    let p2 = tls_crypto_provider();
    assert!(Arc::ptr_eq(&p1, &p2));
    assert_eq!(
        p1.kx_groups.first().map(|g| g.name()),
        Some(rustls::NamedGroup::X25519MLKEM768),
        "default crypto provider must prefer hybrid X25519MLKEM768"
    );
    let cfg = ureq_tls_config();
    let attached = cfg.unversioned_rustls_crypto_provider().as_ref().expect("provider attached");
    assert!(Arc::ptr_eq(&p1, attached));
}
