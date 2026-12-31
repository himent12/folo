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

use super::common::{Http, empty_req, get_h, get_req, hdr, multipart, req_h};

const VITE_PAGE: &str = r#"<!doctype html><title>Studio</title><script type="module" crossorigin src="/assets/app-1a2b3c4d.js"></script>"#;
const IMMUTABLE: &str = "public, max-age=31536000, immutable";
const SECRET: &str = "s3cret-Token_42";

fn web_app(dir: &std::path::Path) -> Http {
    Http::mock_opts(Options { web: WebSource::Dir(dir.to_path_buf()), ..Options::default() })
}

fn web_dir(tag: &str, html: &str, files: &[(&str, &str)]) -> (TestDir, Http) {
    let dir = TestDir::new(tag);
    std::fs::create_dir_all(dir.join("assets")).unwrap();
    std::fs::write(dir.join("index.html"), html).unwrap();
    for (p, body) in files {
        std::fs::write(dir.join(p), body).unwrap();
    }
    let c = web_app(&dir);
    (dir, c)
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
async fn static_files_spa_fallback() {
    let (dir, c) =
        web_dir("web", "<!doctype html><title>Studio</title>", &[("assets/app.js", "console.log(1)")]);
    assert!(String::from_utf8_lossy(&c.bytes("/").await.1).contains("Studio"));
    let (h, b) = c.bytes("/assets/app.js").await;
    assert!(b == b"console.log(1)" && hdr(&h, header::CONTENT_TYPE).contains("javascript"));
    assert!(String::from_utf8_lossy(&c.bytes("/runs/run_1a01").await.1).contains("Studio"));

    let has_wasm = |cli: Http| async move {
        cli.get::<SystemResponse>("/api/system").await.features.iter().any(|f| f == FEATURE_WEB_WASM)
    };
    assert!(!has_wasm(c.clone()).await);
    std::fs::create_dir_all(dir.join("folo-wasm")).unwrap();
    for f in ["folo-wasm/folo_wasm.js", "folo-wasm/folo_wasm_bg.wasm"] {
        std::fs::write(dir.join(f), "x").unwrap();
    }
    assert!(has_wasm(web_app(&dir)).await);
    c.err_get("/api/not-a-route", 404, "route_not_found").await;

    let (s, _, b) = Http::mock_app().send(get_req("/")).await;
    assert!(s == StatusCode::NOT_FOUND && String::from_utf8_lossy(&b).contains("not built"));

    let emb = Http::mock_opts(Options { web: WebSource::Embedded, ..Options::default() });
    let (s, h, b) = emb.send(get_req("/runs/run_1a01")).await;
    if folo_server::web::embedded().is_some() {
        assert!(s == StatusCode::OK && hdr(&h, header::CONTENT_TYPE).starts_with("text/html"));
        assert!(String::from_utf8_lossy(&b).to_ascii_lowercase().contains("<html"));
    } else {
        assert!(s == StatusCode::NOT_FOUND && String::from_utf8_lossy(&b).contains("embed-web"));
    }
    emb.err_get("/api/not-a-route", 404, "route_not_found").await;
}

#[tokio::test]
async fn web_dir_cache_headers() {
    let (dir, c) = web_dir(
        "web-cache",
        VITE_PAGE,
        &[("assets/app-1a2b3c4d.js", "console.log(1)"), ("favicon.svg", "<svg/>")],
    );
    let (h, b) = c.bytes("/assets/app-1a2b3c4d.js").await;
    assert_eq!((cache_of(&h), b.as_slice()), (IMMUTABLE, b"console.log(1)".as_slice()));
    for p in [
        "/",
        "/index.html",
        "/runs/run_1a01",
        "/favicon.svg",
        "/assets/app-old99999.js",
        "/assets/../index.html",
    ] {
        let (h, _) = c.bytes(p).await;
        assert!(cache_of(&h) == "no-cache" && h.contains_key(header::LAST_MODIFIED), "{p}");
    }
    std::fs::write(dir.join("assets/app-1a2b3c4d.js.map"), "{}").unwrap();
    for p in ["/assets/app-1a2b3c4d.js.map", "/assets/app-1a2b3c4d.js%2Emap", "/assets/app%2D1a2b3c4d.js"] {
        assert_eq!(cache_of(&c.bytes(p).await.0), "no-cache", "{p}");
    }
    for p in ["/assets/app-1a2b3c4d.js.MAP", "/assets/app-1a2b3c4d.js.", "/assets/APP-1A~1.JS"] {
        let (s, h, _) = c.send(get_req(p)).await;
        if s.is_success() {
            assert_eq!(cache_of(&h), "no-cache", "{p}");
        }
    }
    std::fs::create_dir_all(dir.join("assets/help")).unwrap();
    std::fs::write(dir.join("assets/help/index.html"), "<p>help</p>").unwrap();
    assert!(c.send(get_req("/assets/help")).await.0.is_redirection());
    let (h, b) = c.bytes("/assets/help/").await;
    assert_eq!((cache_of(&h), b.as_slice()), ("no-cache", b"<p>help</p>".as_slice()));

    let (h, b) = c.bytes("/assets/app-later777.js").await;
    assert!(cache_of(&h) == "no-cache" && b.starts_with(b"<!doctype html>"));
    let since = hdr(&h, header::LAST_MODIFIED).to_string();
    let restored = dir.join("assets/app-later777.js");
    std::fs::write(&restored, "console.log(7)").unwrap();
    let old = std::time::SystemTime::UNIX_EPOCH + Duration::from_secs(946_684_800);
    std::fs::File::options().write(true).open(&restored).unwrap().set_modified(old).unwrap();
    for (p, body) in [("/assets/app-later777.js", "console.log(7)"), ("/", VITE_PAGE)] {
        let (s, _, b) = c.send(get_h(p, header::IF_MODIFIED_SINCE, &since)).await;
        assert_eq!((s, b.as_slice()), (StatusCode::OK, body.as_bytes()), "{p}");
    }
    let (h, b) = c.bytes("/assets/app-later777.js").await;
    assert_eq!((cache_of(&h), b.as_slice()), (IMMUTABLE, b"console.log(7)".as_slice()));
    assert_ne!(
        c.bytes("/api/health").await.0.get(header::CACHE_CONTROL).map(|v| v.to_str().unwrap()),
        Some(IMMUTABLE)
    );

    // Non-Vite HTML disables immutable caching until replaced with Vite HTML, and head inspection is bounded.
    let plain_html = r#"<!doctype html><script src="/assets/app.js"></script>"#;
    let (pdir, pc) = web_dir(
        "web-plain",
        plain_html,
        &[("assets/app.js", "x"), ("assets/hero-Banner01.png", "x"), ("assets/logo.svg", "x")],
    );
    for p in ["/assets/app.js", "/assets/hero-Banner01.png", "/assets/logo.svg"] {
        assert_eq!(cache_of(&pc.bytes(p).await.0), "no-cache", "{p}");
    }
    std::fs::write(pdir.join("index.html"), VITE_PAGE).unwrap();
    std::fs::write(pdir.join("assets/app-1a2b3c4d.js"), "x").unwrap();
    for (p, want) in [("/assets/app-1a2b3c4d.js", IMMUTABLE), ("/assets/logo.svg", "no-cache")] {
        assert_eq!(cache_of(&pc.bytes(p).await.0), want, "{p}");
    }
    let tag = r#"<script type="module" crossorigin src="/assets/app-1a2b3c4d.js">"#;
    let at_bound = folo_server::web::VITE_HEAD_BYTES - tag.len();
    for (pad, want) in [(at_bound, IMMUTABLE), (at_bound + 1, "no-cache")] {
        std::fs::write(pdir.join("index.html"), format!("{}{tag}</script>", " ".repeat(pad))).unwrap();
        assert_eq!(cache_of(&pc.bytes("/assets/app-1a2b3c4d.js").await.0), want, "pad {pad}");
    }
}

#[tokio::test]
async fn cors_and_gzip() {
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
    let id = c.get::<RunList>("/api/runs").await.runs[0].id.clone();
    let sse = get_h(&format!("/api/runs/{id}/events"), header::ACCEPT_ENCODING, "gzip");
    assert!(c.0.clone().oneshot(sse).await.unwrap().headers().get(header::CONTENT_ENCODING).is_none());
}

#[tokio::test]
async fn cross_origin_mutations_are_refused() {
    let c = Http::mock_app();
    let live = c
        .get::<RunList>("/api/runs")
        .await
        .runs
        .into_iter()
        .find(|r| r.status == RunStatus::Running)
        .unwrap()
        .id;
    let stop_uri = format!("/api/runs/{live}/stop");
    for origin in ["https://evil.example", "null"] {
        c.err(
            post_with(&stop_uri, origin, "127.0.0.1:7878", "application/x-www-form-urlencoded", "a=b"),
            403,
            "forbidden_origin",
        )
        .await;
    }
    assert_eq!(c.run_get(&live).await.status, RunStatus::Running);
    assert_eq!(c.send(get_h("/api/health", header::ORIGIN, "https://evil.example")).await.0, StatusCode::OK);

    let ds = c.ds_list().await[0].id.clone();
    let body = json!({ "dataset_id": ds }).to_string();
    let lan = Http::mock_opts(Options { bind: Some("0.0.0.0".parse().unwrap()), ..Options::default() });
    let any = Http::mock_opts(Options { cors: Cors::Any, ..Options::default() });
    for (cli, origin, host) in [
        (&lan, "http://192.168.1.5:7878", "192.168.1.5:7878"),
        (&c, "http://localhost:7878", "localhost:7878"),
        (&c, "http://localhost:5173", "127.0.0.1:7878"),
        (&any, "https://elsewhere.example", "127.0.0.1:7878"),
    ] {
        assert_eq!(
            cli.send(post_with("/api/runs", origin, host, "application/json", &body)).await.0,
            StatusCode::CREATED
        );
    }
}

#[tokio::test]
async fn foreign_host_is_refused_on_a_loopback_server() {
    let c = Http::mock_app();
    let list: RunList = c.get("/api/runs").await;
    let live = list.runs.iter().find(|r| r.status == RunStatus::Running).unwrap().id.clone();
    let ds = c.ds_list().await[0].id.clone();
    let fh = [(header::HOST, "evil.example:7878"), (header::ORIGIN, "http://evil.example:7878")];
    for uri in ["/api/datasets", "/api/health", "/", "/runs/x"] {
        let hint = c
            .err(req_h("GET", uri, &fh, Body::empty()), 403, "forbidden_host")
            .await
            .hint
            .unwrap_or_default();
        assert!(hint.contains("--allow-host") && hint.contains("--token"), "{hint}");
    }
    c.err(
        post_with(
            "/api/runs",
            "http://evil.example:7878",
            "evil.example:7878",
            "application/json",
            &json!({ "dataset_id": ds }).to_string(),
        ),
        403,
        "forbidden_host",
    )
    .await;
    assert_eq!(
        c.0.clone()
            .oneshot(req_h("GET", &format!("/api/runs/{live}/events"), &fh, Body::empty()))
            .await
            .unwrap()
            .status(),
        StatusCode::FORBIDDEN
    );
    assert_eq!(c.get::<RunList>("/api/runs").await.runs.len(), list.runs.len());

    c.err(
        req_h(
            "OPTIONS",
            "/api/runs",
            &[
                (header::HOST, "evil.example:7878"),
                (header::ORIGIN, "http://localhost:5173"),
                (header::ACCESS_CONTROL_REQUEST_METHOD, "POST"),
            ],
            Body::empty(),
        ),
        403,
        "forbidden_host",
    )
    .await;
    for h in [
        "evil.example",
        "localhost.evil.example",
        "127.0.0.1.evil.example:7878",
        "[::2]:7878",
        "0.0.0.0:7878",
        "localhost:x",
        "[::1",
        "[::1]x",
        ":7878",
        "localhost..",
        "127.0.0.1:99999",
    ] {
        c.err(get_h("/api/health", header::HOST, h), 403, "forbidden_host").await;
    }
    for h in [
        "localhost",
        "localhost:7878",
        "LOCALHOST:7878",
        "LocalHost",
        "localhost.",
        "localhost.:7878",
        "127.0.0.1",
        "127.0.0.1:7878",
        "127.1.2.3:80",
        "[::1]",
        "[::1]:7878",
    ] {
        assert_eq!(c.send(get_h("/api/health", header::HOST, h)).await.0, StatusCode::OK, "{h}");
    }
    assert_eq!(c.send(get_req("/api/health")).await.0, StatusCode::OK);
    for b in ["127.0.0.1", "::1", "127.0.0.2"] {
        let r = Http::mock_opts(Options { bind: Some(b.parse().unwrap()), ..Options::default() });
        r.err(get_h("/api/health", header::HOST, "evil.example"), 403, "forbidden_host").await;
        assert_eq!(r.send(get_h("/api/health", header::HOST, "127.0.0.1:7878")).await.0, StatusCode::OK);
    }
    for b in ["0.0.0.0", "::", "192.168.1.5"] {
        let r = Http::mock_opts(Options { bind: Some(b.parse().unwrap()), ..Options::default() });
        assert_eq!(r.send(get_h("/api/health", header::HOST, "evil.example:7878")).await.0, StatusCode::OK);
    }

    let tun = Http::mock_opts(Options {
        bind: Some("127.0.0.1".parse().unwrap()),
        allow_hosts: vec!["Folo.Tunnel.example".into(), "proxy.example:8443".into()],
        ..Options::default()
    });
    for h in [
        "folo.tunnel.example",
        "FOLO.TUNNEL.EXAMPLE:443",
        "folo.tunnel.example.",
        "proxy.example",
        "localhost",
    ] {
        assert_eq!(tun.send(get_h("/api/health", header::HOST, h)).await.0, StatusCode::OK, "{h}");
    }
    tun.err(get_h("/api/health", header::HOST, "other.tunnel.example"), 403, "forbidden_host").await;
    tun.err(
        post_with(
            "/api/runs/r_0001/stop",
            "https://evil.example",
            "folo.tunnel.example",
            "application/x-www-form-urlencoded",
            "a=b",
        ),
        403,
        "forbidden_origin",
    )
    .await;
}

#[tokio::test]
async fn system_fallbacks_and_envelope_rejections() {
    let c = Http::mock_app();
    let h: Health = c.get("/api/health").await;
    assert_eq!((&*h.status, h.mock, &*h.api), ("ok", true, "v1"));
    let s: SystemInfo = c.get("/api/system").await;
    assert!(s.cpu.threads >= 1 && s.memory.total_bytes > 0 && s.gpus.len() == 1);
    assert_eq!(c.err_get("/api/nope", 404, "route_not_found").await.message, "no route for GET /api/nope");
    assert_eq!(
        c.err(empty_req("PUT", "/api/health"), 405, "method_not_allowed").await.message,
        "PUT is not allowed on /api/health"
    );
    c.err_gets(&[
        ("/api/datasets/%FF", 400, "invalid_path"),
        ("/api/runs/%FF/metrics", 400, "invalid_path"),
        ("/api/bench/benchmarks/bn_1/images?severity=1", 400, "invalid_query"),
        ("/api/bench/benchmarks/bn_1/images/000001?severity=1", 400, "invalid_query"),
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

// --- System & mock capabilities ---

#[tokio::test]
async fn mock_system_capabilities_in_every_state() {
    use folo_server::mock::MockTensorCores as Tc;
    assert_eq!(
        ["", "on", "OFF", " none ", "0", "false", "bogus"].map(Tc::parse),
        [Tc::On, Tc::On, Tc::Off, Tc::None, Tc::None, Tc::None, Tc::On]
    );
    let system = |tc: Tc| async move {
        let c = Http::from_store(Arc::new(MockStore::new().with_tensor_cores(tc)));
        let raw: Value = c.get("/api/system").await;
        let s: SystemResponse = serde_json::from_value(raw.clone()).unwrap();
        (raw, s)
    };

    let (raw, s) = system(Tc::On).await;
    let c = s.capabilities.expect("capabilities");
    assert_eq!((&*c.device, c.shader_f16, s.system.gpus[0].backend), ("gpu:0", true, GpuBackend::Vulkan));
    assert!(c.tensor_cores.available && c.tensor_cores.enabled && c.amp.available);
    assert!(
        raw["capabilities"]["tensor_cores"]["reason"].is_null()
            && raw["capabilities"]["amp"]["reason"].is_null()
    );

    let (_, s) = system(Tc::Off).await;
    let c = s.capabilities.unwrap();
    assert!(c.tensor_cores.available && !c.tensor_cores.enabled && !c.amp.available);
    let (why, amp) = (c.tensor_cores.reason.unwrap(), c.amp.reason.unwrap());
    assert!(
        why.starts_with("off (not requested")
            && amp.starts_with("mixed-precision training (amp) needs")
            && amp.contains(&why)
    );

    let (_, s) = system(Tc::None).await;
    let c = s.capabilities.unwrap();
    assert!(!c.tensor_cores.available && !c.tensor_cores.enabled && !c.amp.available && c.shader_f16);
    assert!(
        c.tensor_cores.reason.unwrap().contains("no cooperative matrices")
            && c.amp.reason.unwrap().contains("tensor cores")
    );
    assert_eq!(s.system.gpus[0].backend, GpuBackend::Dx12);
}

// --- Bearer token auth (`--token`) ---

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

async fn unauthorized(app: &Http, req: Request<Body>) -> String {
    let what = format!("{} {}", req.method(), req.uri());
    let (status, headers, body) = app.send(req).await;
    assert_eq!(
        (status, hdr(&headers, header::WWW_AUTHENTICATE)),
        (StatusCode::UNAUTHORIZED, "Bearer"),
        "{what}"
    );
    let e = serde_json::from_slice::<ErrorBody>(&body).unwrap().error;
    assert_eq!(e.code, "unauthorized");
    assert!(
        e.hint.as_deref().is_some_and(|h| h.contains("--token"))
            && !String::from_utf8_lossy(&body).contains(SECRET)
    );
    e.message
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
    let log = Captured(std::thread::current().id(), Arc::new(Mutex::new(Vec::new())));
    let sink = log.clone();
    let subscriber = tracing_subscriber::fmt()
        .with_max_level(tracing::Level::TRACE)
        .with_ansi(false)
        .with_writer(move || sink.clone())
        .finish();
    // Install globally (filtered to this test's thread) so parallel tests in the same binary cannot
    // race tracing's callsite interest cache with NoSubscriber and stamp `log_request` as `never`.
    tracing::subscriber::set_global_default(subscriber).unwrap();
    tracing::callsite::rebuild_interest_cache();
    let app = Http::mock_opts(Options { token: Token::new(SECRET), ..Options::default() });
    let run_body = || Some(json!({ "dataset_id": "ds_5a1e", "epochs": 3 }));
    let (bearer, basic, extra, q_url) = (
        format!("Bearer {SECRET}"),
        format!("Basic {SECRET}"),
        format!("Bearer {SECRET}x"),
        format!("/api/runs?token={SECRET}"),
    );

    assert!(unauthorized(&app, get_req("/api/datasets")).await.contains("needs a token"));
    assert!(
        unauthorized(&app, auth_req("GET", "/api/datasets", Some("Bearer s3cret-Token_43"), None))
            .await
            .contains("not this server's")
    );
    for r in [
        auth_req("GET", "/api/datasets", Some(SECRET), None),
        auth_req("GET", "/api/datasets", Some(&basic), None),
        auth_req("GET", "/api/datasets", Some(&extra), None),
        auth_req("POST", "/api/runs", None, run_body()),
        auth_req("POST", "/api/runs", Some("Bearer nope"), run_body()),
        get_req("/api/no-such-route"),
        get_req(&q_url),
        empty_req("POST", "/api/health"),
    ] {
        unauthorized(&app, r).await;
    }

    assert_eq!(app.send(get_req("/api/health")).await.0, StatusCode::OK);
    let preflight = req_h(
        "OPTIONS",
        "/api/runs",
        &[
            (header::ORIGIN, "http://localhost:5173"),
            (header::ACCESS_CONTROL_REQUEST_METHOD, "POST"),
            (header::ACCESS_CONTROL_REQUEST_HEADERS, "authorization"),
        ],
        Body::empty(),
    );
    assert!(app.send(preflight).await.0.is_success());
    assert_eq!(app.send(get_req("/")).await.0, StatusCode::NOT_FOUND);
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
    assert!(text.contains("/api/datasets") && !text.contains(SECRET), "{text}");
    let line = text.lines().rfind(|l| l.contains("folo_server: request")).unwrap();
    assert!(line.contains("trace-42") && line.contains("/api/health"), "{line}");
}

#[test]
fn tokens_are_never_shown_and_never_empty() {
    assert!(Token::new("").is_none());
    let t = Token::new(SECRET).unwrap();
    assert!(
        !format!("{t:?}").contains(SECRET)
            && !format!("{:?}", Options { token: Some(t), ..Options::default() }).contains(SECRET)
    );
}

// --- Native TLS (`Server::serve_tls`) ---

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn serve_tls_handles_https_auth_plaintext_clients_sse_and_graceful_shutdown() {
    const TLS_SECRET: &str = "tls-worker-secret-99";
    const TIMEOUT: Duration = Duration::from_secs(5);
    let dir = TestDir::new("server-tls-e2e");
    let params = rcgen::CertificateParams::new(vec!["localhost".into(), "127.0.0.1".into()]).unwrap();
    let key = rcgen::KeyPair::generate().unwrap();
    let (cert_pem, key_pem) = (params.self_signed(&key).unwrap().pem(), key.serialize_pem());
    let (cert_path, key_path) = (dir.join("cert.pem"), dir.join("key.pem"));
    std::fs::write(&cert_path, &cert_pem).unwrap();
    std::fs::write(&key_path, &key_pem).unwrap();

    let tls = TlsConfig::from_pem_files(&cert_path, &key_path).unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let base_https = format!("https://{addr}");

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

    let (base, cert_copy) = (base_https.clone(), cert_pem.clone());
    tokio::task::spawn_blocking(move || {
        let untrusted =
            folo_client::Client::with_timeouts(&base, TIMEOUT, Duration::from_secs(10)).token(TLS_SECRET);
        assert_eq!(untrusted.get::<Health>("/health").unwrap_err().code(), folo_client::UNREACHABLE);

        let anon = folo_client::Client::with_tls_ca_pem(
            &base,
            TIMEOUT,
            Duration::from_secs(10),
            cert_copy.as_bytes(),
        )
        .unwrap();
        let health: Health = anon.get("/health").unwrap();
        assert_eq!((health.status.as_str(), health.mock), ("ok", true));
        let unauth = anon.get::<SystemResponse>("/system").unwrap_err();
        assert_eq!((unauth.status, unauth.code()), (Some(StatusCode::UNAUTHORIZED), "unauthorized"));

        let authed = anon.token(TLS_SECRET);
        assert!(authed.get::<SystemResponse>("/system").unwrap().system.cpu.threads >= 1);
        assert!(!authed.get::<DatasetList>("/datasets").unwrap().datasets.is_empty());

        let mut plain = TcpStream::connect(addr).unwrap();
        plain.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
        let _ = plain.write_all(b"GET /api/health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
        let mut plain_resp = Vec::new();
        let _ = plain.read_to_end(&mut plain_resp);
        assert!(
            !plain_resp.starts_with(b"HTTP/1.1 200"),
            "TLS server must never answer plaintext HTTP with 200"
        );

        let _stalled = TcpStream::connect(addr).unwrap();
        assert_eq!(authed.get::<Health>("/health").unwrap().status, "ok");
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
        Some(rustls::NamedGroup::X25519MLKEM768),
        "serve_tls must negotiate hybrid X25519MLKEM768"
    );
    let req = format!(
        "GET /api/runs/run_1a01/events HTTP/1.1\r\nHost: {addr}\r\nAuthorization: Bearer {TLS_SECRET}\r\nAccept: text/event-stream\r\n\r\n"
    );
    tls_stream.write_all(req.as_bytes()).await.unwrap();
    tls_stream.flush().await.unwrap();

    let (mut reader, mut line) = (BufReader::new(tls_stream), String::new());
    tokio::time::timeout(TIMEOUT, reader.read_line(&mut line)).await.unwrap().unwrap();
    assert!(line.starts_with("HTTP/1.1 200"), "{line:?}");

    let (mut got_ct, mut got_status, deadline) = (false, false, tokio::time::Instant::now() + TIMEOUT);
    while tokio::time::Instant::now() < deadline && !got_status {
        line.clear();
        let n =
            tokio::time::timeout(Duration::from_secs(2), reader.read_line(&mut line)).await.unwrap().unwrap();
        assert!(n > 0, "SSE stream closed before initial status event");
        let lower = line.to_ascii_lowercase();
        got_ct |= lower.starts_with("content-type:") && lower.contains("text/event-stream");
        got_status |= line.trim() == "event: status";
    }
    assert!(got_ct && got_status, "ct={got_ct} status={got_status}");

    let _ = stop_tx.send(());
    let eof = tokio::time::timeout(TIMEOUT, async {
        while reader.read_line(&mut line).await.unwrap_or(0) > 0 {
            line.clear();
        }
    })
    .await;
    assert!(eof.is_ok(), "SSE stream over HTTPS did not close on shutdown");
    tokio::time::timeout(TIMEOUT, serve_task).await.expect("serve_tls shut down promptly").unwrap().unwrap();
}
