//! HTTP around the API: static files, CORS/compression, origins/hosts, system/capabilities, `--token`, and native TLS.

use std::io::{Read, Write};
use std::net::TcpStream;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::body::Body;
use axum::http::{HeaderMap, Request, StatusCode, header};
use folo_server::api::*;
use folo_server::{Cors, MockStore, Options, Server, TlsConfig, Token, WebSource};
use folo_test_support::TestDir;
use rustls_pki_types::{CertificateDer, ServerName, pem::PemObject};
use serde_json::{Value, json};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::net::TcpListener;
use tokio::sync::oneshot;
use tower::ServiceExt;

use super::common::{Http, empty_req, get_h, get_req, hdr, multipart, req_h, write_files};

const VITE_PAGE: &str = r#"<!doctype html><title>Studio</title><script type="module" crossorigin src="/assets/app-1a2b3c4d.js"></script>"#;
const IMMUTABLE: &str = "public, max-age=31536000, immutable";
const SECRET: &str = "s3cret-Token_42";

fn web_app(dir: &std::path::Path) -> Http {
    Http::mock_opts(Options { web: WebSource::Dir(dir.to_path_buf()), ..Options::default() })
}

fn cache_of(h: &HeaderMap) -> &str {
    hdr(h, header::CACHE_CONTROL)
}

fn post_with(uri: &str, origin: &str, host: &str, ct: &str, body: &str) -> Request<Body> {
    req_h(
        "POST",
        uri,
        &[(header::ORIGIN, origin), (header::HOST, host), (header::CONTENT_TYPE, ct)],
        body.to_string(),
    )
}

#[tokio::test]
async fn static_files_spa_fallback_and_cache_headers() {
    let dir = TestDir::new("web-cache");
    std::fs::create_dir_all(dir.join("assets")).unwrap();
    write_files(
        &dir,
        &[
            ("index.html", VITE_PAGE),
            ("assets/app-1a2b3c4d.js", "console.log(1)"),
            ("assets/app-1a2b3c4d.js.map", "{}"),
            ("favicon.svg", "<svg/>"),
            ("assets/help/index.html", "<p>help</p>"),
        ],
    );
    let c = web_app(&dir);
    assert!(String::from_utf8_lossy(&c.bytes("/").await.1).contains("Studio"));
    assert!(String::from_utf8_lossy(&c.bytes("/runs/run_1a01").await.1).contains("Studio"));
    let (h, b) = c.bytes("/assets/app-1a2b3c4d.js").await;
    assert!(
        cache_of(&h) == IMMUTABLE
            && b == b"console.log(1)"
            && hdr(&h, header::CONTENT_TYPE).contains("javascript")
    );
    for p in ["/", "/favicon.svg", "/assets/app-old99999.js", "/assets/app-1a2b3c4d.js.map"] {
        let (h, _) = c.bytes(p).await;
        assert!(cache_of(&h) == "no-cache" && h.contains_key(header::LAST_MODIFIED), "{p}");
    }
    assert!(c.send(get_req("/assets/help")).await.0.is_redirection());
    assert!(!c.has_feature(FEATURE_WEB_WASM).await);
    write_files(&dir, &[("folo-wasm/folo_wasm.js", "x"), ("folo-wasm/folo_wasm_bg.wasm", "x")]);
    assert!(web_app(&dir).has_feature(FEATURE_WEB_WASM).await);
    c.err_get("/api/not-a-route", 404, "route_not_found").await;

    let (s, _, b) = Http::mock_app().send(get_req("/")).await;
    assert!(s == StatusCode::NOT_FOUND && String::from_utf8_lossy(&b).contains("not built"));
    let (s, h, b) = Http::mock_opts(Options { web: WebSource::Embedded, ..Options::default() })
        .send(get_req("/runs/run_1a01"))
        .await;
    if folo_server::web::embedded().is_some() {
        assert!(s == StatusCode::OK && hdr(&h, header::CONTENT_TYPE).starts_with("text/html"));
    } else {
        assert!(s == StatusCode::NOT_FOUND && String::from_utf8_lossy(&b).contains("embed-web"));
    }

    // Restoring an asset with an older mtime does not trip If-Modified-Since against SPA fallback.
    let (h, b) = c.bytes("/assets/app-later777.js").await;
    assert!(cache_of(&h) == "no-cache" && b.starts_with(b"<!doctype html>"));
    let since = hdr(&h, header::LAST_MODIFIED).to_string();
    let restored = dir.join("assets/app-later777.js");
    std::fs::write(&restored, "console.log(7)").unwrap();
    let old = std::time::SystemTime::UNIX_EPOCH + Duration::from_secs(946_684_800);
    std::fs::File::options().write(true).open(&restored).unwrap().set_modified(old).unwrap();
    assert_eq!(
        c.send(get_h("/assets/app-later777.js", header::IF_MODIFIED_SINCE, &since)).await.2,
        b"console.log(7)"
    );
    assert_eq!(cache_of(&c.bytes("/assets/app-later777.js").await.0), IMMUTABLE);

    // Non-Vite HTML disables immutable caching.
    std::fs::write(dir.join("index.html"), r#"<script src="/assets/app.js"></script>"#).unwrap();
    assert_eq!(cache_of(&c.bytes("/assets/app-1a2b3c4d.js").await.0), "no-cache");
}

#[tokio::test]
async fn cors_gzip_origins_hosts_and_envelopes() {
    let c = Http::mock_app();
    let pre = |origin: &str| {
        req_h(
            "OPTIONS",
            "/api/runs",
            &[
                (header::ORIGIN, origin),
                (header::ACCESS_CONTROL_REQUEST_METHOD, "POST"),
                (header::ACCESS_CONTROL_REQUEST_HEADERS, "content-type"),
            ],
            Body::empty(),
        )
    };
    let acao = header::ACCESS_CONTROL_ALLOW_ORIGIN;
    assert_eq!(c.send(pre("http://localhost:5173")).await.1[&acao], "http://localhost:5173");
    assert!(c.send(pre("https://evil.example")).await.1.get(&acao).is_none());
    let any = Http::mock_opts(Options { cors: Cors::Any, ..Options::default() });
    assert_eq!(any.send(pre("https://elsewhere.example")).await.1[&acao], "*");

    let (s, h, _) = c.send(get_h("/api/runs", header::ACCEPT_ENCODING, "gzip")).await;
    assert_eq!((s, hdr(&h, header::CONTENT_ENCODING)), (StatusCode::OK, "gzip"));
    let live = c.runs_list().await.into_iter().find(|r| r.status == RunStatus::Running).unwrap().id;
    let sse = get_h(&format!("/api/runs/{live}/events"), header::ACCEPT_ENCODING, "gzip");
    assert!(c.0.clone().oneshot(sse).await.unwrap().headers().get(header::CONTENT_ENCODING).is_none());

    for origin in ["https://evil.example", "null"] {
        c.err(
            post_with(
                &format!("/api/runs/{live}/stop"),
                origin,
                "127.0.0.1:7878",
                "application/x-www-form-urlencoded",
                "a=b",
            ),
            403,
            "forbidden_origin",
        )
        .await;
    }
    assert_eq!(c.run_get(&live).await.status, RunStatus::Running);
    assert_eq!(c.send(get_h("/api/health", header::ORIGIN, "https://evil.example")).await.0, StatusCode::OK);

    let body = json!({ "dataset_id": c.ds_list().await[0].id }).to_string();
    let lan = Http::mock_opts(Options { bind: Some("0.0.0.0".parse().unwrap()), ..Options::default() });
    for (cli, origin, host) in [
        (&lan, "http://192.168.1.5:7878", "192.168.1.5:7878"),
        (&c, "http://localhost:5173", "127.0.0.1:7878"),
        (&any, "https://elsewhere.example", "127.0.0.1:7878"),
    ] {
        assert_eq!(
            cli.send(post_with("/api/runs", origin, host, "application/json", &body)).await.0,
            StatusCode::CREATED
        );
    }

    // Foreign Host refused on loopback unless allowed or non-loopback bind.
    let hint = c
        .err(
            req_h(
                "GET",
                "/api/datasets",
                &[(header::HOST, "evil.example:7878"), (header::ORIGIN, "http://evil.example:7878")],
                Body::empty(),
            ),
            403,
            "forbidden_host",
        )
        .await
        .hint;
    assert!(hint.as_deref().is_some_and(|h| h.contains("--allow-host") && h.contains("--token")));
    for h in ["evil.example", "localhost.evil.example", "[::2]:7878"] {
        c.err(get_h("/api/health", header::HOST, h), 403, "forbidden_host").await;
    }
    for h in ["localhost", "127.0.0.1:7878", "[::1]:7878"] {
        assert_eq!(c.send(get_h("/api/health", header::HOST, h)).await.0, StatusCode::OK, "{h}");
    }
    assert_eq!(lan.send(get_h("/api/health", header::HOST, "evil.example:7878")).await.0, StatusCode::OK);
    let tun = Http::mock_opts(Options {
        bind: Some("127.0.0.1".parse().unwrap()),
        allow_hosts: vec!["Folo.Tunnel.example".into()],
        ..Options::default()
    });
    assert_eq!(
        tun.send(get_h("/api/health", header::HOST, "folo.tunnel.example:443")).await.0,
        StatusCode::OK
    );
    tun.err(get_h("/api/health", header::HOST, "other.tunnel.example"), 403, "forbidden_host").await;

    // Health, envelope rejections, 413 payload limit, and mock tensor-core states.
    let h: Health = c.get("/api/health").await;
    assert_eq!((&*h.status, h.mock, &*h.api), ("ok", true, "v1"));
    c.err(empty_req("PUT", "/api/health"), 405, "method_not_allowed").await;
    c.err_gets(&[
        ("/api/nope", 404, "route_not_found"),
        ("/api/datasets/%FF", 400, "invalid_path"),
        ("/api/bench/benchmarks/bn_1/images?severity=1", 400, "invalid_query"),
        ("/api/bench/benchmarks/bn_1/images", 501, "not_implemented"),
    ])
    .await;
    let big = vec![0u8; 65 * 1024 * 1024];
    c.err(
        multipart(
            "/api/predict",
            &[("model_id", "m_31aa")],
            &[("image", "big.jpg", Some("image/jpeg"), &big)],
        ),
        413,
        "payload_too_large",
    )
    .await;
}

fn auth_req(method: &str, uri: &str, auth: Option<&str>, json_body: Option<Value>) -> Request<Body> {
    let mut hs = Vec::new();
    if let Some(a) = auth {
        hs.push((header::AUTHORIZATION, a));
    }
    if json_body.is_some() {
        hs.push((header::CONTENT_TYPE, "application/json"));
    }
    req_h(method, uri, &hs, json_body.map_or_else(Body::empty, |v| Body::from(v.to_string())))
}

#[derive(Clone)]
struct Captured(std::thread::ThreadId, Arc<Mutex<Vec<u8>>>);
impl Write for Captured {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        if std::thread::current().id() == self.0 {
            self.1.lock().unwrap().extend_from_slice(buf);
        }
        Ok(buf.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

#[tokio::test]
async fn api_requests_need_the_token_and_it_is_never_logged() {
    assert!(Token::new("").is_none());
    let t = Token::new(SECRET).unwrap();
    assert!(
        !format!("{t:?}").contains(SECRET)
            && !format!("{:?}", Options { token: Some(t), ..Options::default() }).contains(SECRET)
    );

    let log = Captured(std::thread::current().id(), Arc::new(Mutex::new(Vec::new())));
    let sink = log.clone();
    tracing::subscriber::set_global_default(
        tracing_subscriber::fmt()
            .with_max_level(tracing::Level::TRACE)
            .with_ansi(false)
            .with_writer(move || sink.clone())
            .finish(),
    )
    .unwrap();
    tracing::callsite::rebuild_interest_cache();

    let app = Http::mock_opts(Options { token: Token::new(SECRET), ..Options::default() });
    let run_body = || Some(json!({ "dataset_id": "ds_5a1e", "epochs": 3 }));
    let (bearer, q_url) = (format!("Bearer {SECRET}"), format!("/api/runs?token={SECRET}"));
    for r in [
        get_req("/api/datasets"),
        auth_req("GET", "/api/datasets", Some("Bearer wrong"), None),
        auth_req("POST", "/api/runs", None, run_body()),
        get_req(&q_url),
    ] {
        let (st, h, b) = app.send(r).await;
        assert_eq!((st, hdr(&h, header::WWW_AUTHENTICATE)), (StatusCode::UNAUTHORIZED, "Bearer"));
        assert!(
            serde_json::from_slice::<ErrorBody>(&b).unwrap().error.code == "unauthorized"
                && !String::from_utf8_lossy(&b).contains(SECRET)
        );
    }

    assert_eq!(app.send(get_req("/api/health")).await.0, StatusCode::OK);
    assert!(
        app.send(req_h(
            "OPTIONS",
            "/api/runs",
            &[
                (header::ORIGIN, "http://localhost:5173"),
                (header::ACCESS_CONTROL_REQUEST_METHOD, "POST"),
                (header::ACCESS_CONTROL_REQUEST_HEADERS, "authorization")
            ],
            Body::empty()
        ))
        .await
        .0
        .is_success()
    );
    assert_eq!(app.send(auth_req("GET", "/api/datasets", Some(&bearer), None)).await.0, StatusCode::OK);
    assert_eq!(
        app.send(auth_req("GET", "/api/runs", Some(&format!("bearer {SECRET}")), None)).await.0,
        StatusCode::OK
    );
    assert_eq!(
        app.send(auth_req("POST", "/api/runs", Some(&bearer), run_body())).await.0,
        StatusCode::CREATED
    );
    app.send(get_h("/api/health", header::HeaderName::from_static("x-request-id"), "trace-42")).await;

    let text = String::from_utf8(log.1.lock().unwrap().clone()).unwrap();
    let line = text.lines().rfind(|l| l.contains("folo_server: request")).unwrap();
    assert!(
        text.contains("/api/datasets")
            && !text.contains(SECRET)
            && line.contains("trace-42")
            && line.contains("/api/health")
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn serve_tls_handles_https_auth_plaintext_clients_sse_and_graceful_shutdown() {
    const TLS_SECRET: &str = "tls-worker-secret-99";
    const TIMEOUT: Duration = Duration::from_secs(5);
    let dir = TestDir::new("server-tls-e2e");
    let params = rcgen::CertificateParams::new(vec!["localhost".into(), "127.0.0.1".into()]).unwrap();
    let key = rcgen::KeyPair::generate().unwrap();
    let (cert_pem, key_pem) = (params.self_signed(&key).unwrap().pem(), key.serialize_pem());
    write_files(&dir, &[("cert.pem", &cert_pem), ("key.pem", &key_pem)]);

    let tls = TlsConfig::from_pem_files(&dir.join("cert.pem"), &dir.join("key.pem")).unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server = Server::new(
        Arc::new(MockStore::new()),
        Options { token: Token::new(TLS_SECRET), bind: Some(addr.ip()), ..Options::default() },
    );
    let (stop_tx, stop_rx) = oneshot::channel::<()>();
    let serve_task = tokio::spawn(async move {
        server
            .serve_tls(listener, tls, async move {
                let _ = stop_rx.await;
            })
            .await
    });

    let (base, cert_copy) = (format!("https://{addr}"), cert_pem.clone());
    tokio::task::spawn_blocking(move || {
        let anon = folo_client::Client::with_tls_ca_pem(
            &base,
            TIMEOUT,
            Duration::from_secs(10),
            cert_copy.as_bytes(),
        )
        .unwrap();
        assert_eq!(
            (
                anon.get::<Health>("/health").unwrap().status.as_str(),
                anon.get::<SystemResponse>("/system").unwrap_err().code()
            ),
            ("ok", "unauthorized")
        );
        let authed = anon.token(TLS_SECRET);
        assert!(!authed.get::<DatasetList>("/datasets").unwrap().datasets.is_empty());
        let mut plain = TcpStream::connect(addr).unwrap();
        plain.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
        let _ = plain.write_all(b"GET /api/health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
        let mut resp = Vec::new();
        let _ = plain.read_to_end(&mut resp);
        assert!(
            !resp.starts_with(b"HTTP/1.1 200") && authed.get::<Health>("/health").unwrap().status == "ok"
        );
    })
    .await
    .unwrap();

    let mut roots = rustls::RootCertStore::empty();
    for cert in CertificateDer::pem_slice_iter(cert_pem.as_bytes()) {
        roots.add(cert.unwrap()).unwrap();
    }
    let cfg =
        rustls::ClientConfig::builder_with_provider(Arc::new(rustls::crypto::aws_lc_rs::default_provider()))
            .with_safe_default_protocol_versions()
            .unwrap()
            .with_root_certificates(roots)
            .with_no_client_auth();
    let mut tls_stream = tokio_rustls::TlsConnector::from(Arc::new(cfg))
        .connect(ServerName::from(addr.ip()), tokio::net::TcpStream::connect(addr).await.unwrap())
        .await
        .unwrap();
    assert_eq!(
        tls_stream.get_ref().1.negotiated_key_exchange_group().map(|g| g.name()),
        Some(rustls::NamedGroup::X25519MLKEM768)
    );
    tls_stream.write_all(format!("GET /api/runs/run_1a01/events HTTP/1.1\r\nHost: {addr}\r\nAuthorization: Bearer {TLS_SECRET}\r\nAccept: text/event-stream\r\n\r\n").as_bytes()).await.unwrap();
    tls_stream.flush().await.unwrap();

    let (mut reader, mut line) = (BufReader::new(tls_stream), String::new());
    tokio::time::timeout(TIMEOUT, reader.read_line(&mut line)).await.unwrap().unwrap();
    assert!(line.starts_with("HTTP/1.1 200"));
    let (mut got_ct, mut got_status, deadline) = (false, false, tokio::time::Instant::now() + TIMEOUT);
    while tokio::time::Instant::now() < deadline && !got_status {
        line.clear();
        assert!(
            tokio::time::timeout(Duration::from_secs(2), reader.read_line(&mut line)).await.unwrap().unwrap()
                > 0
        );
        got_ct |= line.to_ascii_lowercase().starts_with("content-type:")
            && line.to_ascii_lowercase().contains("text/event-stream");
        got_status |= line.trim() == "event: status";
    }
    assert!(got_ct && got_status);
    let _ = stop_tx.send(());
    assert!(
        tokio::time::timeout(TIMEOUT, async {
            while reader.read_line(&mut line).await.unwrap_or(0) > 0 {
                line.clear();
            }
        })
        .await
        .is_ok()
    );
    tokio::time::timeout(TIMEOUT, serve_task).await.unwrap().unwrap().unwrap();
}
