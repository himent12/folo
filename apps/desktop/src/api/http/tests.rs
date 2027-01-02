use std::io::{BufRead, BufReader, Read, Write};
use std::sync::mpsc::Receiver;

use super::*;

const SSE_HEAD: &[u8] =
    b"HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ntransfer-encoding: chunked\r\n\r\n";

crate::impl_fns! {
    fn chunk(data: &[u8]) -> Vec<u8> => [format!("{:x}\r\n", data.len()).as_bytes(), data, b"\r\n"].concat();
    pub(super) fn json(status: &str, body: &str) -> Vec<u8> => http_resp(status, "content-type: application/json\r\n", body);
    pub(super) fn ok_json(body: &str) -> Vec<u8> => json("200 OK", body);
    pub(super) fn no_content() -> Vec<u8> => http_resp("204 No Content", "", "");
    pub(super) fn png_resp(body: &[u8]) -> Vec<u8> => http_resp("200 OK", "content-type: image/png\r\n", body);
    pub(super) fn req_body_json(raw: String) -> serde_json::Value => serde_json::from_str(raw.split_once("\r\n\r\n").unwrap().1).unwrap();
    pub(super) fn assert_req(rx: &Receiver<String>, prefix: &str) => { let got = rx.recv().unwrap(); assert!(got.starts_with(prefix), "expected prefix {prefix:?}, got {got:?}"); };
    pub(super) fn assert_req_line(rx: &Receiver<String>, expected: &str) => { let got = rx.recv().unwrap(); assert_eq!(got.lines().next().unwrap_or_default(), expected, "raw request: {got:?}"); };
    pub(super) fn assert_api(rx: &Receiver<String>, method: &str, path: &str) => assert_req_line(rx, &format!("{method} /api{path} HTTP/1.1"));
}

fn tcp_once(f: impl FnOnce(std::net::TcpStream) + Send + 'static) -> (String, std::thread::JoinHandle<()>) {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let handle = std::thread::spawn(move || {
        let (sock, _) = listener.accept().unwrap();
        f(sock);
    });
    (format!("http://{addr}"), handle)
}

fn keepalive_server(prelude: &'static [u8], write_failed: std::sync::mpsc::Sender<()>) -> String {
    tcp_once(move |mut sock| {
        let _ = sock.read(&mut [0u8; 2048]);
        let _ = sock.write_all(SSE_HEAD);
        if !prelude.is_empty() {
            let _ = sock.write_all(&chunk(prelude));
        }
        loop {
            std::thread::sleep(Duration::from_millis(10));
            if sock.write_all(&chunk(b": keep-alive\n\n")).and_then(|_| sock.flush()).is_err() {
                let _ = write_failed.send(());
                return;
            }
        }
    })
    .0
}

pub(super) fn canned_server(responses: Vec<Vec<u8>>) -> (String, Receiver<String>) {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let mut responses = responses.into_iter();
        let mut resp = responses.next();
        while let Some(answer) = &resp {
            let Ok((mut sock, _)) = listener.accept() else { return };
            let (mut req, mut buf) = (Vec::new(), [0u8; 4096]);
            loop {
                let n = sock.read(&mut buf).unwrap_or(0);
                req.extend_from_slice(&buf[..n]);
                let Some(end) = req.windows(4).position(|w| w == b"\r\n\r\n") else {
                    if n == 0 { break } else { continue }
                };
                let body = String::from_utf8_lossy(&req[..end])
                    .to_ascii_lowercase()
                    .lines()
                    .find_map(|l| l.strip_prefix("content-length:"))
                    .and_then(|v| v.trim().parse::<usize>().ok())
                    .unwrap_or(0);
                if n == 0 || req.len() >= end + 4 + body {
                    break;
                }
            }
            if req.is_empty() {
                continue;
            }
            let _ = tx.send(String::from_utf8_lossy(&req).into_owned());
            let _ = sock.write_all(answer).and_then(|_| sock.flush());
            resp = responses.next();
        }
    });
    (format!("http://{addr}"), rx)
}

pub(super) fn http_resp(status: &str, headers: &str, body: impl AsRef<[u8]>) -> Vec<u8> {
    let body = body.as_ref();
    let mut response =
        format!("HTTP/1.1 {status}\r\n{headers}content-length: {}\r\nconnection: close\r\n\r\n", body.len())
            .into_bytes();
    response.extend_from_slice(body);
    response
}

#[test]
fn preemption_retries_are_only_sent_when_creating_a_supported_cloud_run() {
    let run = crate::api::mock::MockBackend::new(4200, true).run("run_a19f").unwrap();
    let created = json("201 Created", &serde_json::to_string(&run).unwrap());
    let (url, rx) = canned_server(vec![
        created.clone(),
        created.clone(),
        created,
        json("400 Bad Request", r#"{"code":"invalid_config","message":"test estimate"}"#),
    ]);
    let api = HttpBackend::new(&url);
    let read = |path: &str| {
        let request = rx.recv().unwrap();
        assert!(request.starts_with(&format!("POST /api/{path} ")));
        req_body_json(request)
    };
    let mut config = run.config;
    config.compute = None;
    api.create_run_with_options(config.clone(), Some("folo2-n"), Some(0)).unwrap();
    let local = read("runs");
    assert_eq!(local["arch"], "folo2-n");
    assert!(local.get("max_preempt_retries").is_none());
    config.compute = crate::cloud::form_compute(true, Some("c"), Some("gpu"), 1.);
    api.create_run_with_options(config.clone(), None, Some(0)).unwrap();
    let opted_out = read("runs");
    assert_eq!(opted_out["max_preempt_retries"], 0);
    assert!(opted_out["compute"].get("max_preempt_retries").is_none());
    api.create_run_with_options(config.clone(), None, None).unwrap();
    assert!(read("runs").get("max_preempt_retries").is_none());
    let _ = api.estimate_run_with_arch(&config, None);
    assert!(read("runs/estimate").get("max_preempt_retries").is_none());
}

#[test]
fn cloud_retry_status_comes_from_run_detail_and_preserves_zero() {
    let (url, rx) = canned_server(vec![
        json("200 OK", r#"{"id":"run","cloud_preemption":{"max_retries":0,"retries":0,"recovering":false}}"#),
        json("200 OK", r#"{"id":"run"}"#),
    ]);
    let api = HttpBackend::new(&url);
    assert_eq!(api.run_preemption("run").unwrap().unwrap().max_retries, 0);
    assert!(rx.recv().unwrap().starts_with("GET /api/runs/run "));
    assert_eq!(api.run_preemption("run").unwrap(), None);
}

#[test]
fn path_segments_are_encoded() {
    assert_eq!(seg("ds_8f2c"), "ds_8f2c");
    assert_eq!(seg("a b/c"), "a%20b%2Fc");
}

#[test]
fn image_routes_escape_segments_and_keep_queries_separate() {
    let png = b"\x89PNG\r\n\x1a\nencoded";
    let mut responses = vec![json("200 OK", r#"{"total":0,"episodes":[]}"#)];
    responses.extend(std::iter::repeat_n(png_resp(png), 5));
    let (url, reqs) = canned_server(responses);
    let api = HttpBackend::new(&url);
    assert_eq!(api.world_episodes("a/b", None, 3, 5).unwrap().total, 0);
    assert_req_line(&reqs, "GET /api/world/datasets/a%2Fb/episodes?offset=3&limit=5 HTTP/1.1");
    let check = |result: ApiResult<ImageData>, line| {
        assert!(matches!(result.unwrap(), ImageData::Encoded(bytes) if bytes == png));
        assert_req_line(&reqs, line);
    };
    check(api.world_session_frame("s/1", "k?"), "GET /api/world/sessions/s%2F1/frames/k%3F HTTP/1.1");
    check(api.image("d", "a b", None), "GET /api/datasets/d/images/a%20b HTTP/1.1");
    check(api.label_image("j", "a#b", Some(96)), "GET /api/label/jobs/j/images/a%23b?thumb=96 HTTP/1.1");
    check(
        api.bench_image("b", "i", Some(("a&b", 2)), Some(64)),
        "GET /api/bench/benchmarks/b/images/i?condition=a%26b&severity=2&thumb=64 HTTP/1.1",
    );
    assert_eq!(api.rl_env_preview("r/1", 42).unwrap(), png);
    assert_req_line(&reqs, "GET /api/rl/envs/r%2F1/preview?seed=42 HTTP/1.1");
}

#[test]
fn server_messages_read_as_sentences() {
    assert_eq!(sentence("the dataset has no training images"), "The dataset has no training images.");
    assert_eq!(sentence("  'D:/x' does not exist. "), "'D:/x' does not exist.");
    assert_eq!(sentence("`claude` printed no result"), "`claude` printed no result.");
    assert_eq!(sentence("étiquettes manquantes!"), "Étiquettes manquantes!");
    assert_eq!(sentence(""), "");
}

#[test]
fn dropping_a_subscription_closes_a_quiet_stream() {
    let (tx, failed) = std::sync::mpsc::channel();
    let sub = HttpBackend::new(&keepalive_server(b"", tx)).events("run_x").expect("stream opens");
    assert!(failed.recv_timeout(Duration::from_millis(60)).is_err());
    drop(sub);
    assert!(failed.recv_timeout(Duration::from_secs(5)).is_ok(), "reader thread outlived its subscription");
}

#[test]
fn a_finished_run_closes_its_stream() {
    let (tx, failed) = std::sync::mpsc::channel();
    let base = keepalive_server(b"event: status\ndata: {\"status\":\"completed\",\"error\":null}\n\n", tx);
    let sub = HttpBackend::new(&base).events("run_x").expect("stream opens");
    let first = sub.recv_timeout(Duration::from_secs(2)).expect("status delivered");
    assert!(matches!(first, RunEvent::Status(s) if s.status == RunStatus::Completed));
    assert!(failed.recv_timeout(Duration::from_secs(5)).is_ok(), "reader kept a finished stream open");
    drop(sub);
}

#[test]
fn a_silent_server_cannot_hang_the_stream_handshake() {
    let (url, _srv) = tcp_once(|_sock| std::thread::sleep(Duration::from_secs(10)));
    let t0 = std::time::Instant::now();
    let r = HttpBackend::with_stream_limits(&url, Duration::from_millis(50), Duration::from_secs(45))
        .events("run_x");
    assert!(r.is_err());
    assert!(t0.elapsed() < Duration::from_secs(3), "handshake took {:?}", t0.elapsed());
}

#[test]
fn a_stream_that_goes_silent_ends() {
    let (release, held) = std::sync::mpsc::channel::<()>();
    let (url, server) = tcp_once(move |mut sock| {
        let _ = sock.read(&mut [0u8; 2048]);
        let _ = sock.write_all(SSE_HEAD);
        let _ = sock
            .write_all(&chunk(b"event: status\ndata: {\"status\":\"running\",\"error\":null}\n\n"))
            .and_then(|_| sock.flush());
        let _ = held.recv();
    });
    let sub = HttpBackend::with_stream_limits(&url, Duration::from_secs(5), Duration::from_millis(300))
        .events("run_x")
        .expect("stream opens");
    let first = sub.recv_timeout(Duration::from_secs(5)).expect("status delivered");
    assert!(matches!(first, RunEvent::Status(s) if s.status == RunStatus::Running));
    let t0 = std::time::Instant::now();
    let next = sub.recv_timeout(Duration::from_secs(10));
    assert!(
        matches!(next, Err(std::sync::mpsc::RecvTimeoutError::Disconnected)),
        "a silent stream stays open: {:?} after {:?}",
        next.map(|_| "an event"),
        t0.elapsed()
    );
    drop(release);
    server.join().unwrap();
}

#[test]
fn sse_frames_split_into_events() {
    let stream = "event: status\ndata: {\"status\":\"running\",\"error\":null}\n\n: keep-alive\n\nevent: log\ndata: {\"t\":\"2026-11-08T07:00:00Z\",\"level\":\"info\",\"message\":\"hi\"}\n\nevent: step\ndata: {\"epoch\":12,\"step\":340,\"lr\":0.0098,\"loss\":{\"box\":1.21,\"cls\":0.83,\"dfl\":1.02,\"total\":3.06},\"imgs_per_s\":412.5,\"eta_s\":1840}\n\nevent: future\ndata: {}\n\n";
    let mut seen = Vec::new();
    parse_sse_while(
        std::io::Cursor::new(stream),
        || true,
        |name, data| {
            seen.push((name.to_string(), RunEvent::from_sse(name, data)));
            true
        },
    );
    let names: Vec<&str> = seen.iter().map(|(n, _)| n.as_str()).collect();
    assert_eq!(names, ["status", "log", "step", "future"]);
    assert!(matches!(seen[0].1, Some(Ok(RunEvent::Status(_)))));
    assert!(matches!(seen[1].1, Some(Ok(RunEvent::Log(_)))));
    assert!(matches!(&seen[2].1, Some(Ok(RunEvent::Step(s))) if s.loss.box_ == 1.21));
    assert!(seen[3].1.is_none(), "an unknown event is skipped");
}

#[test]
fn weights_revalidate_by_etag_and_a_cut_download_is_unreachable() {
    let (url, requests) = canned_server(vec![
        http_resp("200 OK", "etag: \"w1\"\r\n", "FOLO"),
        b"HTTP/1.1 304 Not Modified\r\netag: \"w1\"\r\nconnection: close\r\n\r\n".to_vec(),
        b"HTTP/1.1 200 OK\r\netag: \"w2\"\r\ncontent-length: 100\r\nconnection: close\r\n\r\nFOLO".to_vec(),
    ]);
    let api = HttpBackend::new(&url);
    let w = api.model_weights("m_1", None).unwrap().expect("weights");
    assert_eq!((w.bytes.as_slice(), w.etag.as_str()), (&b"FOLO"[..], "\"w1\""));
    let first = requests.recv().unwrap();
    assert!(
        first.starts_with("GET /api/models/m_1/weights?format=f16 ")
            && !first.to_ascii_lowercase().contains("if-none-match")
    );
    assert!(api.model_weights("m_1", Some("\"w1\"")).unwrap().is_none());
    assert!(requests.recv().unwrap().to_ascii_lowercase().contains("if-none-match: \"w1\""));
    assert_eq!(api.model_weights("m_1", Some("\"w1\"")).err().expect("cut body").code, "server_unreachable");
}

#[test]
fn cloud_calls_hit_their_paths_and_decode() {
    let offer = r#"{ "id": "NVIDIA GeForce RTX 4090@secure", "gpu": "RTX 4090", "vram_bytes": 25769803776, "price_per_hour": 0.69, "region": null, "detail": "Secure Cloud", "availability": "high" }"#;
    let conn = r#"{ "id": "cc_1", "provider": "runpod", "name": "RunPod", "created": "2026-11-08T06:00:00Z", "status": "ok", "account": "you@example.com", "balance_usd": 42.17, "error": null, "note": null, "checked": "2026-11-08T07:00:00Z", "values": { "api_key": "••••a1b2" } }"#;
    let instance = format!(
        r#"{{ "id": "ci_1", "connection_id": "cc_1", "provider": "runpod", "provider_ref": "abc123", "name": "folo-run_1-4c1a", "run_id": "run_1", "offer": {offer}, "status": "terminating", "created": "2026-11-08T06:00:00Z", "ended": null, "deadline": "2026-11-08T18:00:00Z", "cost_usd": 0.42, "error": null }}"#
    );
    let (url, reqs) = canned_server(vec![
        json(
            "200 OK",
            r#"{ "providers": [{ "id": "runpod", "name": "RunPod", "about": "GPU pods rented by the hour.", "docs_url": "https://www.runpod.io/console/user/settings", "fields": [{ "key": "api_key", "label": "API key", "secret": true, "required": true }], "provisions": true, "self_terminates": true }] }"#,
        ),
        json("200 OK", &format!(r#"{{ "connections": [{conn}] }}"#)),
        json("201 Created", conn),
        json("200 OK", conn),
        http_resp("204 No Content", "", ""),
        json("200 OK", &format!(r#"{{ "offers": [{offer}], "fetched": "2026-11-08T07:00:00Z" }}"#)),
        json("200 OK", &format!(r#"{{ "instances": [{instance}] }}"#)),
        json("200 OK", &instance),
        json(
            "409 Conflict",
            r#"{ "error": { "code": "connection_in_use", "message": "this connection has a live instance", "hint": "terminate it first" } }"#,
        ),
    ]);
    let api = HttpBackend::new(&url);
    let providers = api.cloud_providers().unwrap();
    assert!(providers[0].fields[0].secret && providers[0].provisions);
    assert_req_line(&reqs, "GET /api/cloud/providers HTTP/1.1");
    assert_eq!(api.cloud_connections().unwrap()[0].balance_usd, Some(42.17));
    assert_req_line(&reqs, "GET /api/cloud/connections HTTP/1.1");
    let req = ConnectCloud {
        provider: "runpod".into(),
        name: String::new(),
        values: [("api_key".into(), "rpa_x".into())].into(),
    };
    assert_eq!(api.connect_cloud(&req).unwrap().id, "cc_1");
    assert_req_line(&reqs, "POST /api/cloud/connections HTTP/1.1");
    assert_eq!(api.check_cloud("cc_1").unwrap().status, CloudConnectionStatus::Ok);
    assert_req_line(&reqs, "POST /api/cloud/connections/cc_1/check HTTP/1.1");
    api.disconnect_cloud("cc_1").unwrap();
    assert_req_line(&reqs, "DELETE /api/cloud/connections/cc_1 HTTP/1.1");
    let offers = api.cloud_offers("cc_1", true).unwrap();
    assert_eq!((offers.offers[0].gpu_count, offers.offers[0].availability), (1, CloudAvailability::High));
    assert_req_line(&reqs, "GET /api/cloud/connections/cc_1/offers?refresh=true HTTP/1.1");
    assert_eq!(api.cloud_instances().unwrap()[0].status, CloudInstanceStatus::Terminating);
    assert_req_line(&reqs, "GET /api/cloud/instances HTTP/1.1");
    assert_eq!(api.terminate_instance("ci_1").unwrap().cost_usd, Some(0.42));
    assert_req_line(&reqs, "DELETE /api/cloud/instances/ci_1 HTTP/1.1");
    let busy = api.disconnect_cloud("cc_1").unwrap_err();
    assert_eq!(
        (busy.code.as_str(), busy.message.as_str(), busy.hint.as_deref()),
        ("connection_in_use", "This connection has a live instance.", Some("Terminate it first."))
    );
}

#[test]
fn a_pasted_or_bare_server_address_still_connects() {
    let (url, reqs) = canned_server(vec![json("200 OK", r#"{"providers":[]}"#); 2]);
    assert!(HttpBackend::new(&format!(" {url}/\r\n")).cloud_providers().is_ok());
    assert_req(&reqs, "GET /api/cloud/providers ");
    let bare = url.trim_start_matches("http://");
    assert!(HttpBackend::new(bare).cloud_providers().is_ok());
    assert_eq!(HttpBackend::new(bare).describe(), bare);
}

#[test]
fn unreachable_server_is_a_clean_error() {
    let (url, _) = canned_server(vec![Vec::new()]);
    let e = HttpBackend::new(&url).health().unwrap_err();
    assert_eq!(e.code, "server_unreachable");
    assert!(!e.is_bad_address());
    let hint = e.hint.unwrap();
    assert!(hint.starts_with("Start it with `folo serve`") && !hint.contains('('));
}

#[test]
fn a_body_cut_off_midway_is_unreachable_and_a_bad_body_is_not() {
    let (url, _) = canned_server(vec![
        b"HTTP/1.1 200 OK\r\ncontent-type: application/json\r\nconnection: close\r\ncontent-length: 100\r\n\r\n[{\"id\":".to_vec(),
        json("200 OK", "not json"),
        json("200 OK", "[{\"id\":"),
    ]);
    let api = HttpBackend::new(&url);
    let errors: Vec<ApiError> = (0..3).map(|_| api.datasets().unwrap_err()).collect();
    let codes: Vec<&str> = errors.iter().map(|e| e.code.as_str()).collect();
    assert_eq!(codes, ["server_unreachable", "bad_response", "bad_response"]);
    assert!(
        errors[1].message.starts_with("Unexpected response from folo serve: ") && errors[1].hint.is_none()
    );
}

#[test]
fn an_address_that_answers_but_not_as_folo_serve_says_so() {
    let page =
        |s: &str| http_resp(s, "content-type: text/html\r\n", "<!doctype html><title>FOLO Studio</title>");
    let health = |s: &str| format!(r#"{{ "status": "{s}", "version": "0.1.0", "mock": false }}"#);
    let cut = |s: &str| {
        format!("HTTP/1.1 {s}\r\ncontent-length: 100\r\nconnection: close\r\n\r\n{{\"error\"").into_bytes()
    };
    let (url, reqs) = canned_server(vec![
        page("200 OK"),
        json("200 OK", r#"{ "ok": true }"#),
        page("404 Not Found"),
        json("200 OK", &health("ok")),
        json("200 OK", &health("down")),
        page("403 Forbidden"),
        page("500 Internal Server Error"),
        json(
            "403 Forbidden",
            r#"{ "error": { "code": "forbidden_host", "message": "this server listens on loopback", "hint": "reach it as localhost or 127.0.0.1" } }"#,
        ),
        json("401 Unauthorized", r#"{ "error": { "code": "unauthorized", "message": "no token" } }"#),
        json("500 Internal Server Error", r#"{ "error": { "code": "internal", "message": "boom" } }"#),
        cut("403 Forbidden"),
        cut("401 Unauthorized"),
        cut("200 OK"),
    ]);
    let api = HttpBackend::new(&format!("{url}/subpath/"));
    for status in [200, 200, 404] {
        let e = api.health().unwrap_err();
        assert_eq!(
            (e.code.as_str(), e.message.as_str()),
            (
                "not_folo",
                format!("{} answered HTTP {status}, but not as a FOLO server", api.describe()).as_str()
            )
        );
        assert!(e.hint.unwrap().ends_with(&format!("Try {url}.")));
        assert_req(&reqs, "GET /subpath/api/health ");
    }
    let api = HttpBackend::new(&url);
    assert_eq!(api.health().unwrap().version, "0.1.0");
    for status in [200, 403, 500] {
        let e = api.health().unwrap_err();
        assert_eq!(e.message, format!("{} answered HTTP {status}, but not as a FOLO server", api.describe()));
        assert!(e.hint.unwrap().ends_with("base address, like http://127.0.0.1:7878."));
    }
    let e = api.health().unwrap_err();
    assert_eq!(
        (e.code.as_str(), e.message.as_str(), e.hint.as_deref()),
        ("forbidden_host", "This server listens on loopback.", Some("Reach it as localhost or 127.0.0.1."))
    );
    assert_eq!(api.health().unwrap_err(), needs_token());
    assert_eq!(api.health().unwrap_err().code, "internal");
    let e = api.health().unwrap_err();
    assert_eq!((e.code.as_str(), e.message.as_str()), ("http_error", "folo serve answered HTTP 403"));
    assert_eq!(api.health().unwrap_err(), needs_token());
    assert_eq!(api.health().unwrap_err().code, "server_unreachable");
    let addr = url.trim_start_matches("http://");
    assert!(
        HttpBackend::new(&format!("HTTP://{addr}/x"))
            .not_folo(200)
            .hint
            .unwrap()
            .ends_with(&format!("Try HTTP://{addr}."))
    );
    assert_eq!(
        HttpBackend::new("http://me:pw@127.0.0.1:7865/x?token=s").not_folo_log(403),
        "folo-desktop: http://127.0.0.1:7865 answered HTTP 403, not as a FOLO server"
    );
}

#[test]
fn an_address_that_is_not_one_says_so_instead_of_blaming_the_server() {
    for typed in [
        "abc def",
        "http://[::",
        "http:// 127.0.0.1:1",
        "http://a b:7878",
        "http://",
        "http://:7878",
        "http://127.0.0.1:99999",
        "127.0.0.1:70000",
        "http://h:abc",
        "localhost:",
        "http://h:0",
        "foo://some:42/123",
        "ftp://127.0.0.1:21",
        " ",
        "https:///",
        "http://[::1]:65536",
        "http://[:::]:7878",
        "[1::2::3]:7878",
        "http://[127.0.0.1]:7878",
        "http://[::g]",
    ] {
        let api = HttpBackend::new(typed);
        assert!(
            api.not_an_address.is_some() && api.url("/health").starts_with("folo-not-sent:"),
            "{typed:?}"
        );
        let e = api.health().unwrap_err();
        assert_eq!(e.code, "server_unreachable", "{typed:?}");
        assert!(
            e.message.ends_with("is not a server address")
                && !e.message.contains("reach")
                && e.is_bad_address()
        );
        assert!(e.hint.unwrap().contains("http://host:port"));
    }
    assert_eq!(
        HttpBackend::new("foo://x:1").health().unwrap_err().message,
        "foo://x:1 is not a server address"
    );
    for fine in [
        "127.0.0.1:7878",
        "http://localhost:18090/",
        "https://[::1]:443",
        "http://my-box",
        "HTTP://a:1",
        "http://[::1]",
        "localhost:65535",
        "http://u@h:8080",
        "[fe80::1]:7878",
        "http://[::]:1",
    ] {
        let api = HttpBackend::new(fine);
        assert!(
            api.not_an_address.is_none() && api.url("/health").to_ascii_lowercase().starts_with("http"),
            "{fine:?}"
        );
    }
}

#[test]
fn a_token_server_says_what_works_instead_of_asking_for_a_header() {
    let body = r#"{ "error": { "code": "unauthorized", "message": "this server needs a token: send `Authorization: Bearer <token>`", "hint": "send the token the server was started with" } }"#;
    let (url, _) = canned_server(vec![
        json("200 OK", r#"{ "status": "ok", "version": "0.1.0", "mock": false }"#),
        json("401 Unauthorized", body),
        http_resp("401 Unauthorized", "", ""),
    ]);
    assert_eq!(probe(&url), Probe::Folo);
    let (page, _) =
        canned_server(vec![http_resp("200 OK", "content-type: text/html\r\n", "<html></html>\r\n")]);
    assert_eq!(probe(&page), Probe::Answered);
    let (down, _) =
        canned_server(vec![json("200 OK", r#"{ "status": "down", "version": "0.1.0", "mock": false }"#)]);
    assert_eq!(probe(&down), Probe::Answered);
    let api = HttpBackend::new(&url);
    for e in [api.system().unwrap_err(), api.datasets().unwrap_err()] {
        assert_eq!((e.code.as_str(), e.message.as_str()), ("unauthorized", "This server needs a token"));
        let hint = e.hint.unwrap();
        assert!(hint.contains("--token") && !hint.contains("Authorization"));
    }
}

#[test]
fn a_server_behind_a_proxy_is_found_although_its_port_is_closed_here() {
    #[cfg(windows)]
    let (_held, closed) = {
        let held = super::refused::ports::closed_port("127.0.0.1:0".parse().unwrap()).unwrap();
        let port = held.port;
        (held, std::net::SocketAddr::from(([127, 0, 0, 1], port)))
    };
    #[cfg(not(windows))]
    let closed = std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap();
    let proxy = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let proxy_url = format!("http://{}", proxy.local_addr().unwrap());
    let (tx, connects) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let Ok((mut sock, _)) = proxy.accept() else { return };
        let mut reader = BufReader::new(sock.try_clone().unwrap());
        let mut head = || {
            let mut first = String::new();
            let _ = reader.read_line(&mut first);
            loop {
                let mut l = String::new();
                if reader.read_line(&mut l).unwrap_or(0) == 0 || l == "\r\n" {
                    break first;
                }
            }
        };
        let _ = tx.send(head());
        let _ = sock.write_all(b"HTTP/1.1 200 Connection established\r\n\r\n");
        let _ = head();
        let _ = sock.write_all(&json("200 OK", r#"{ "status": "ok", "version": "0.1.0", "mock": false }"#));
    });
    let url = format!("http://{closed}");
    assert_eq!(super::server::probe_through(&url, Some(ureq::Proxy::new(&proxy_url).unwrap())), Probe::Folo);
    assert_req(&connects, &format!("CONNECT {closed} "));
    #[cfg(windows)]
    assert_eq!(super::server::probe_through(&url, None), Probe::Nothing);
}

#[test]
fn closing_asks_the_apps_server_for_its_runs_and_tells_no_answer_apart() {
    let (url, reqs) = canned_server(vec![json("200 OK", r#"{ "runs": [] }"#), Vec::new()]);
    assert_eq!(runs_now(&url).map(|r| r.len()), Some(0));
    assert_req(&reqs, "GET /api/runs ");
    assert!(runs_now(&url).is_none());
}

#[test]
#[ignore]
fn real_server_bench_calls() {
    let api = HttpBackend::new(&std::env::var("FOLO_SERVER").unwrap_or("http://127.0.0.1:7878".into()));
    assert!(api.system().unwrap().features.iter().any(|f| f == FEATURE_VISION_BENCH));
    assert_eq!(api.bench_catalog().unwrap().conditions.len(), 12);
    let (b, done) = api
        .benches()
        .unwrap()
        .into_iter()
        .find_map(|b| {
            api.bench_entries(&b.id)
                .unwrap()
                .into_iter()
                .find(|e| e.status == BenchEntryStatus::Done)
                .map(|e| (b, e))
        })
        .expect("a benchmark with a finished entry");
    let result = api.bench_result(&b.id, &done.id).unwrap();
    println!("{} / {}: score {:?}", b.name, done.name, result.entry.score.map(|s| s.total));
    let page = api.bench_entry_images(&b.id, &done.id, "worst", 0, 24).unwrap();
    assert!(!page.images.is_empty() && page.total >= page.images.len() as u64);
    let bad: Vec<u32> = page.images.iter().map(|i| i.missed + i.wrong).collect();
    assert!(bad.windows(2).all(|w| w[0] >= w[1]), "{bad:?}");
    let first = api.bench_images(&b.id, 0, 1, None).unwrap().images.remove(0);
    let decode = |d: ImageData| match d {
        ImageData::Encoded(bytes) => image::load_from_memory(&bytes).unwrap().to_rgb8(),
        ImageData::Rgba { .. } => panic!("the server sends files"),
    };
    let plain = decode(api.bench_image(&b.id, &first.id, None, Some(320)).unwrap());
    if let Some((c, s)) = b.plan.conditions.first().map(|c| (c.condition.clone(), c.severities[0])) {
        let changed = decode(api.bench_image(&b.id, &first.id, Some((&c, s)), Some(320)).unwrap());
        assert_eq!(plain.dimensions(), changed.dimensions());
        assert_ne!(plain.as_raw(), changed.as_raw());
    }
    assert!(plain.width().max(plain.height()) <= 320);
    let _ = (api.bench_loops(&b.id).unwrap(), api.label_agents().unwrap(), api.label_jobs().unwrap());
    drop(api.bench_events(&b.id).unwrap());
    let ds =
        api.datasets().unwrap().into_iter().find(|d| d.splits.val > 0).expect("a dataset with val images");
    let created = api
        .create_bench(&CreateBench {
            name: "desktop real-server check".into(),
            description: String::new(),
            source: BenchSource::Dataset { dataset_id: ds.id, split: Some(Split::Val) },
            max_images: Some(8),
            seed: 0,
            plan: None,
        })
        .unwrap();
    let run = || -> ApiResult<()> {
        let model = api
            .models()?
            .into_iter()
            .find(|m| crate::bench::model_fits(&m.classes, &created.classes))
            .expect("a model that knows the dataset's classes");
        let events = api.bench_events(&created.id)?;
        let e = api.start_bench_entry(
            &created.id,
            &StartBenchEntry {
                contestant: BenchContestantSpec::Model { model_id: model.id },
                name: None,
                max_images: None,
                conditions: Some(false),
            },
        )?;
        assert!(
            std::iter::from_fn(|| events.recv_timeout(Duration::from_secs(20)).ok())
                .any(|ev| matches!(ev, BenchEvent::Entry(x) if x.id == e.id))
        );
        if e.status.is_active() {
            let _ = api.stop_bench_entry(&created.id, &e.id);
        }
        for _ in 0..100 {
            if api.bench_entries(&created.id)?.iter().all(|x| !x.status.is_active()) {
                break;
            }
            std::thread::sleep(Duration::from_millis(100));
        }
        api.delete_bench_entry(&created.id, &e.id)
    };
    let ran = run();
    api.delete_bench(&created.id).unwrap();
    ran.unwrap();
    assert!(!api.benches().unwrap().iter().any(|x| x.id == created.id));
}

#[test]
fn label_calls_hit_their_paths_page_and_decode_sse_and_conflicts() {
    let job_json = r#"{"id":"lb_1","name":"street","classes":["car","person"],"instructions":"","created":"2026-01-01T00:00:00Z","status":"idle","counts":{"images":2,"pending":0,"labeled":2,"failed":0,"boxes":1},"run":null,"usage":{"calls":1,"input_tokens":100,"cached_input_tokens":0,"output_tokens":20,"cost_usd":0.01},"dataset_id":null}"#;
    let img1 = r#"{"id":"li_1","file":"a.jpg","width":640,"height":480,"status":"labeled","boxes":[{"class":0,"x1":10.0,"y1":20.0,"x2":100.0,"y2":120.0}],"source":"agent","error":null,"reviewed":false}"#;
    let img2 = r#"{"id":"li_2","file":"b.jpg","width":640,"height":480,"status":"pending","boxes":[],"source":null,"error":null,"reviewed":false}"#;
    let sse = format!("event: job\ndata: {job_json}\n\nevent: reload\ndata: {{}}\n\n");
    let (url, reqs) = canned_server(vec![
        json("200 OK", job_json),
        json("200 OK", &format!(r#"{{"images":[{img1}],"total":2}}"#)),
        json("200 OK", &format!(r#"{{"images":[{img2}],"total":2}}"#)),
        json(
            "409 Conflict",
            r#"{"error":{"code":"label_boxes_changed","message":"This image's boxes changed since you opened it."}}"#,
        ),
        http_resp("200 OK", "content-type: text/event-stream\r\n", &sse),
    ]);
    let api = HttpBackend::new(&url);
    let update = UpdateLabelJob {
        name: Some("street".into()),
        expect: Some(folo_api::LabelJobExpectation { name: Some("road".into()), ..Default::default() }),
        ..Default::default()
    };
    let job = api.update_label_job("lb_1", &update).unwrap();
    assert_eq!(job.classes, ["car", "person"]);
    let request = reqs.recv().unwrap();
    assert!(request.starts_with("PUT /api/label/jobs/lb_1 "));
    let (_, payload) = request.split_once("\r\n\r\n").unwrap();
    let sent: UpdateLabelJob = serde_json::from_str(payload).unwrap();
    assert_eq!(sent, update);
    assert_eq!(
        serde_json::from_str::<serde_json::Value>(payload).unwrap(),
        serde_json::json!({"name": "street", "expect": {"name": "road"}})
    );
    let page = api.label_images("lb_1", 0, 1000).unwrap();
    assert_eq!(
        (page.total, page.images.len(), page.images[0].id.as_str(), page.images[1].id.as_str()),
        (2, 2, "li_1", "li_2")
    );
    assert_req(&reqs, "GET /api/label/jobs/lb_1/images?offset=0&limit=1000 ");
    assert_req(&reqs, "GET /api/label/jobs/lb_1/images?offset=1&limit=999 ");
    let err = api
        .update_label_image(
            "lb_1",
            "li_1",
            &UpdateLabelImage {
                boxes: Some(Vec::new()),
                reviewed: Some(false),
                expect: Some("stale".into()),
            },
        )
        .unwrap_err();
    assert_eq!((err.code.as_str(), err.status), ("label_boxes_changed", Some(409)));
    assert_req(&reqs, "PUT /api/label/jobs/lb_1/images/li_1 ");
    let sub = api.label_events("lb_1").unwrap();
    assert_req(&reqs, "GET /api/label/jobs/lb_1/events ");
    assert!(
        matches!(sub.recv_timeout(Duration::from_secs(2)).unwrap(), LabelEvent::Job(j) if j.id == "lb_1")
    );
    assert!(matches!(sub.recv_timeout(Duration::from_secs(2)).unwrap(), LabelEvent::Reload));
}

#[test]
fn external_bench_entry_parts_and_finish_hit_their_paths() {
    let open = r#"{"id":"be_ext1","bench_id":"bn_1","name":"yolo26n","contestant":{"kind":"external"},"status":"running","created":"2026-01-01T00:00:00Z","finished":null,"progress":{"done":0,"total":2,"condition":null,"severity":null},"images":2,"conditions":false,"scored":true,"fingerprint":"fp1","missing_classes":[],"score":null,"map50_95":null,"ci95":null,"conditions_run":0,"speed":null,"usage":null,"error":null}"#;
    let done = r#"{"id":"be_ext1","bench_id":"bn_1","name":"yolo26n","contestant":{"kind":"external"},"status":"done","created":"2026-01-01T00:00:00Z","finished":"2026-01-01T00:00:01Z","progress":{"done":2,"total":2,"condition":null,"severity":null},"images":2,"conditions":false,"scored":true,"fingerprint":"fp1","missing_classes":[],"score":{"total":64.2,"partial":true,"axes":[]},"map50_95":0.61,"ci95":[0.55,0.67],"conditions_run":0,"speed":null,"usage":null,"error":null}"#;
    let (url, reqs) = canned_server(vec![
        json("200 OK", open),
        json("200 OK", open),
        json("200 OK", done),
        json("200 OK", done),
    ]);
    let api = HttpBackend::new(&url);
    let opened = api
        .start_bench_entry(
            "bn_1",
            &StartBenchEntry {
                contestant: BenchContestantSpec::External {
                    scored: true,
                    open: true,
                    predictions: Vec::new(),
                },
                name: Some("yolo26n".into()),
                max_images: None,
                conditions: None,
            },
        )
        .unwrap();
    assert_eq!((opened.id.as_str(), opened.status), ("be_ext1", BenchEntryStatus::Running));
    assert_req(&reqs, "POST /api/bench/benchmarks/bn_1/entries ");
    let part = api
        .send_bench_predictions(
            "bn_1",
            "be_ext1",
            &BenchPredictions {
                predictions: vec![BenchPrediction {
                    image: "1".into(),
                    condition: None,
                    severity: None,
                    boxes: Vec::new(),
                }],
            },
        )
        .unwrap();
    assert_eq!(part.id, "be_ext1");
    assert_req(&reqs, "POST /api/bench/benchmarks/bn_1/entries/be_ext1/predictions ");
    assert_eq!(api.finish_bench_entry("bn_1", "be_ext1").unwrap().status, BenchEntryStatus::Done);
    assert_req(&reqs, "POST /api/bench/benchmarks/bn_1/entries/be_ext1/finish ");
    assert_eq!(api.bench_entry("bn_1", "be_ext1").unwrap().score.as_ref().unwrap().total, 64.2);
    assert_req(&reqs, "GET /api/bench/benchmarks/bn_1/entries/be_ext1 ");
}

#[test]
fn http_create_generated_bench_posts_exact_generated_source_schema() {
    let bench_json = r#"{"id":"bn_gen1","name":"Synth 16","description":"","classes":["circle","square"],"created":"2026-11-27T00:00:00Z","source":{"kind":"dataset","dataset_id":"generated","split":null},"source_name":"generated (16×320px, varied aspect, seed 9)","images":16,"boxes":48,"class_boxes":[24,24],"plan":{"conditions":[],"rationale":null,"designed_by":null},"seed":9,"fingerprint":"abc","entries":0,"best":null,"active":false}"#;
    let (url, reqs) = canned_server(vec![json("201 Created", bench_json)]);
    let created = HttpBackend::new(&url)
        .create_generated_bench(&CreateGeneratedBench {
            name: "Synth 16".into(),
            description: String::new(),
            source: GeneratedBenchSource {
                kind: "generated",
                images: 16,
                classes: vec!["circle".into(), "square".into()],
                imgsz: 320,
                seed: 9,
                vary_aspect: true,
            },
            plan: None,
        })
        .unwrap();
    assert_eq!(
        (created.id.as_str(), &created.source),
        ("bn_gen1", &BenchSource::Dataset { dataset_id: GENERATED_BENCH_SOURCE_ID.into(), split: None })
    );
    let raw = reqs.recv().unwrap();
    assert!(raw.starts_with("POST /api/bench/benchmarks "), "{raw}");
    let v = req_body_json(raw);
    assert_eq!(v["name"], "Synth 16");
    for (k, want) in [
        ("kind", serde_json::json!("generated")),
        ("images", serde_json::json!(16)),
        ("imgsz", serde_json::json!(320)),
        ("seed", serde_json::json!(9)),
        ("vary_aspect", serde_json::json!(true)),
        ("classes", serde_json::json!(["circle", "square"])),
    ] {
        assert_eq!(v["source"][k], want, "{k}");
    }
}

#[test]
fn prediction_options_match_between_dataset_and_file_requests() {
    let ok = json(
        "200 OK",
        r#"{"model_id":"m","image":{"width":12,"height":16},"boxes":[],"timing":{"preprocess_ms":1,"inference_ms":2,"postprocess_ms":3,"total_ms":6},"device":"cpu","cold":false}"#,
    );
    let (url, requests) = canned_server(vec![ok; 6]);
    let api = HttpBackend::new(&url);
    for options in [
        folo_vision::PredictOptions::default(),
        folo_vision::PredictOptions::with_tile(folo_vision::TileConfig::new(512)),
        folo_vision::PredictOptions::with_tta(folo_vision::TtaConfig::default()),
    ] {
        let req = PredictRequest {
            model_id: "m".into(),
            input: PredictInput::Dataset { dataset_id: "d".into(), image_id: "i".into() },
            preset: Some(InferencePreset::Balanced),
            conf: 0.2,
            iou: 0.7,
            iou_override: false,
            max_det: 300,
            conf_inclusive: true,
            per_class_conf: Some([(3, 0.4)].into()),
            options,
        };
        api.predict(&req).unwrap();
        let request = requests.recv().unwrap();
        assert!(request.starts_with("POST /api/predict "));
        let body = req_body_json(request);
        assert_eq!(body.get("preset").and_then(|v| v.as_str()), Some("balanced"));
        assert!(body.get("iou").is_none(), "preset default should omit iou override");
        api.predict(&PredictRequest {
            input: PredictInput::File { name: "image.jpg".into(), bytes: std::sync::Arc::new(vec![1, 2]) },
            ..req.clone()
        })
        .unwrap();
        let multipart = requests.recv().unwrap();
        assert!(multipart.starts_with("POST /api/predict "));
        assert!(multipart.contains("name=\"preset\"\r\n\r\nbalanced\r\n"));
        assert!(!multipart.contains("name=\"iou\"\r\n\r\n"));
        for (key, present) in [
            ("tile", req.options.tile.is_some()),
            ("tta", req.options.tta.is_some()),
            ("conf_inclusive", true),
            ("per_class_conf", true),
        ] {
            let field = multipart.split_once(&format!("name=\"{key}\"\r\n\r\n")).map(|(_, rest)| {
                serde_json::from_str::<serde_json::Value>(rest.lines().next().unwrap()).unwrap()
            });
            assert_eq!(body.get(key).is_some(), present, "{key}");
            assert_eq!(field.as_ref(), body.get(key), "{key}");
        }
    }
}

#[test]
fn profile_model_posts_budget_and_override_to_profile_route() {
    let report = r#"{
        "model_id":"m_1","arch":"folo-n","device":"gpu:0","precision":"f32","task":"predict",
        "probe_size":{"width":640,"height":480},"probe_source":"synthetic","warmup":5,"repeats":20,
        "budget_ms":16.7,"presets":[],"recommended":"balanced","selected":"fast","overridden":true,
        "meets_budget":true,"reason":"balanced meets budget"
    }"#;
    let (url, requests) = canned_server(vec![json("200 OK", report)]);
    let api = HttpBackend::new(&url);
    let res = api
        .profile_model(
            "m_1",
            &InferenceProfileRequest {
                budget_ms: Some(16.7),
                override_preset: Some(InferencePreset::Fast),
                ..Default::default()
            },
        )
        .unwrap();
    let req = requests.recv().unwrap();
    assert!(req.starts_with("POST /api/models/m_1/profile "));
    let body = req_body_json(req);
    assert_eq!(body["budget_ms"], 16.7);
    assert_eq!(body["override_preset"], "fast");
    assert_eq!(
        (res.recommended, res.selected, res.overridden),
        (InferencePreset::Balanced, InferencePreset::Fast, true)
    );
}

#[test]
fn forget_model_arch_evicts_cached_header_for_reprobe() {
    let mut fixture = crate::api::mock::MockBackend::new(4200, true).models().unwrap().remove(0);
    (fixture.id, fixture.run_id) = ("m_1".into(), Some("r_1".into()));
    let model = serde_json::to_string(&fixture).unwrap();
    let resp = |arch: &str| {
        format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nX-Folo-Arch: {arch}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{model}",
            model.len()
        )
        .into_bytes()
    };
    let (url, requests) = canned_server(vec![resp("folo2-n"), resp("folo-n")]);
    let api = HttpBackend::new(&url);
    assert_eq!(api.model_arch("m_1").unwrap().as_deref(), Some("folo2-n"));
    assert_eq!(api.model_arch("m_1").unwrap().as_deref(), Some("folo2-n"));
    assert!(requests.recv().unwrap().starts_with("GET /api/models/m_1 "));
    assert!(requests.try_recv().is_err());

    api.forget_model_arch("m_1", Some("r_1"));
    let (runs, models) = api.known_archs();
    assert!(!runs.contains_key("r_1") && !models.contains_key("m_1"));
    assert_eq!(api.model_arch("m_1").unwrap().as_deref(), Some("folo-n"));
    assert!(requests.recv().unwrap().starts_with("GET /api/models/m_1 "));
}

#[test]
fn tls_config_prefers_hybrid_x25519_mlkem768_and_initiates_tls_handshake() {
    let cfg1 = super::tls_config();
    let cfg2 = super::tls_config();
    let p1 = cfg1.unversioned_rustls_crypto_provider().as_ref().expect("provider attached");
    let p2 = cfg2.unversioned_rustls_crypto_provider().as_ref().expect("provider attached");
    assert!(std::sync::Arc::ptr_eq(p1, p2));
    assert_eq!(p1.kx_groups.first().map(|g| g.name()), Some(rustls::NamedGroup::X25519MLKEM768));

    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    listener.set_nonblocking(true).unwrap();
    let done = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let done_srv = std::sync::Arc::clone(&done);
    let srv = std::thread::spawn(move || {
        let mut headers = Vec::new();
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        while std::time::Instant::now() < deadline {
            match listener.accept() {
                Ok((mut s, _)) => {
                    let _ = s.set_nonblocking(false);
                    let _ = s.set_read_timeout(Some(Duration::from_secs(2)));
                    let mut hdr = [0u8; 2];
                    if s.read_exact(&mut hdr).is_ok() {
                        headers.push(hdr);
                    }
                }
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                    if done_srv.load(std::sync::atomic::Ordering::Acquire) {
                        break;
                    }
                    std::thread::sleep(Duration::from_millis(5));
                }
                Err(_) => break,
            }
        }
        headers
    });
    let url = format!("https://{addr}");
    assert!(HttpBackend::new(&url).health().is_err());
    assert!(runs_now(&url).is_none());
    assert_eq!(super::server::probe_through(&url, None), Probe::Nothing);
    done.store(true, std::sync::atomic::Ordering::Release);
    assert_eq!(srv.join().unwrap(), vec![[0x16, 0x03]; 3], "expected TLS handshake records from aws-lc-rs");
}
