//! HTTP around the API: static files, CORS and compression, origins and hosts, malformed requests.

use axum::body::Body;
use axum::http::{HeaderMap, StatusCode, header};
use folo_server::api::*;
use folo_server::{Cors, Options, WebSource};
use folo_test_support::TestDir;
use serde_json::json;
use tower::ServiceExt;

use super::common::{Http, get_h, get_req, multipart, req_h};

const VITE_PAGE: &str = r#"<!doctype html><title>Studio</title><script type="module" crossorigin src="/assets/app-1a2b3c4d.js"></script>"#;
const IMMUTABLE: &str = "public, max-age=31536000, immutable";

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
    h[header::CACHE_CONTROL].to_str().unwrap()
}

#[tokio::test]
async fn static_files_spa_fallback() {
    let (dir, c) =
        web_dir("web", "<!doctype html><title>Studio</title>", &[("assets/app.js", "console.log(1)")]);
    assert!(String::from_utf8_lossy(&c.bytes("/").await.1).contains("Studio"));
    let (h, b) = c.bytes("/assets/app.js").await;
    assert!(b == b"console.log(1)" && h[header::CONTENT_TYPE].to_str().unwrap().contains("javascript"));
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
        assert!(s == StatusCode::OK && h[header::CONTENT_TYPE].to_str().unwrap().starts_with("text/html"));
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
    let since = h[header::LAST_MODIFIED].to_str().unwrap().to_string();
    let restored = dir.join("assets/app-later777.js");
    std::fs::write(&restored, "console.log(7)").unwrap();
    let old = std::time::SystemTime::UNIX_EPOCH + std::time::Duration::from_secs(946_684_800);
    std::fs::File::options().write(true).open(&restored).unwrap().set_modified(old).unwrap();
    for (p, body) in [("/assets/app-later777.js", "console.log(7)"), ("/", VITE_PAGE)] {
        let (s, _, b) = c.send(get_h(p, header::IF_MODIFIED_SINCE, &since)).await;
        assert_eq!((s, b.as_slice()), (StatusCode::OK, body.as_bytes()), "{p}");
    }
    let (h, b) = c.bytes("/assets/app-later777.js").await;
    assert_eq!((cache_of(&h), b.as_slice()), (IMMUTABLE, b"console.log(7)".as_slice()));
    let h = c.bytes("/api/health").await.0;
    assert_ne!(h.get(header::CACHE_CONTROL).map(|v| v.to_str().unwrap()), Some(IMMUTABLE));
}

#[tokio::test]
async fn web_dir_keeps_only_a_vite_builds_hashed_files() {
    let html = r#"<!doctype html><script src="/assets/app.js"></script>"#;
    let (dir, c) = web_dir(
        "web-plain",
        html,
        &[("assets/app.js", "x"), ("assets/hero-Banner01.png", "x"), ("assets/logo.svg", "x")],
    );
    for p in ["/assets/app.js", "/assets/hero-Banner01.png", "/assets/logo.svg"] {
        assert_eq!(cache_of(&c.bytes(p).await.0), "no-cache", "{p}");
    }
    std::fs::write(dir.join("index.html"), VITE_PAGE).unwrap();
    std::fs::write(dir.join("assets/app-1a2b3c4d.js"), "x").unwrap();
    for (p, want) in [("/assets/app-1a2b3c4d.js", IMMUTABLE), ("/assets/logo.svg", "no-cache")] {
        assert_eq!(cache_of(&c.bytes(p).await.0), want, "{p}");
    }
}

#[tokio::test]
async fn web_dir_reads_a_bounded_head_of_the_page() {
    let (dir, c) = web_dir("web-head", VITE_PAGE, &[("assets/app-1a2b3c4d.js", "x")]);
    let tag = r#"<script type="module" crossorigin src="/assets/app-1a2b3c4d.js">"#;
    let at_bound = folo_server::web::VITE_HEAD_BYTES - tag.len();
    for (pad, want) in [(at_bound, IMMUTABLE), (at_bound + 1, "no-cache")] {
        std::fs::write(dir.join("index.html"), format!("{}{tag}</script>", " ".repeat(pad))).unwrap();
        assert_eq!(cache_of(&c.bytes("/assets/app-1a2b3c4d.js").await.0), want, "pad {pad}");
    }
}

#[tokio::test]
async fn cors_and_gzip() {
    let c = Http::mock_app();
    let pre = |origin: &str| {
        let hs = [
            (header::ORIGIN, origin),
            (header::ACCESS_CONTROL_REQUEST_METHOD, "POST"),
            (header::ACCESS_CONTROL_REQUEST_HEADERS, "content-type"),
        ];
        req_h("OPTIONS", "/api/runs", &hs, Body::empty())
    };
    let acao = header::ACCESS_CONTROL_ALLOW_ORIGIN;
    assert_eq!(c.send(pre("http://localhost:5173")).await.1[&acao], "http://localhost:5173");
    assert!(c.send(pre("https://evil.example")).await.1.get(&acao).is_none());
    let any = Http::mock_opts(Options { cors: Cors::Any, ..Options::default() });
    assert_eq!(any.send(pre("https://elsewhere.example")).await.1[&acao], "*");

    let (s, h, _) = c.send(get_h("/api/runs", header::ACCEPT_ENCODING, "gzip")).await;
    assert_eq!((s, h[header::CONTENT_ENCODING].to_str().unwrap()), (StatusCode::OK, "gzip"));
    let id = c.get::<RunList>("/api/runs").await.runs[0].id.clone();
    let sse = get_h(&format!("/api/runs/{id}/events"), header::ACCEPT_ENCODING, "gzip");
    assert!(c.0.clone().oneshot(sse).await.unwrap().headers().get(header::CONTENT_ENCODING).is_none());
}

fn post_with(uri: &str, origin: &str, host: &str, ct: &str, body: &str) -> axum::http::Request<Body> {
    let hs = [(header::ORIGIN, origin), (header::HOST, host), (header::CONTENT_TYPE, ct)];
    req_h("POST", uri, &hs, body.to_string())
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
        let r = post_with(&stop_uri, origin, "127.0.0.1:7878", "application/x-www-form-urlencoded", "a=b");
        c.err(r, 403, "forbidden_origin").await;
    }
    assert_eq!(c.get::<Run>(&format!("/api/runs/{live}")).await.status, RunStatus::Running);
    assert_eq!(c.send(get_h("/api/health", header::ORIGIN, "https://evil.example")).await.0, StatusCode::OK);

    let ds = c.get::<DatasetList>("/api/datasets").await.datasets[0].id.clone();
    let body = json!({ "dataset_id": ds }).to_string();
    let lan = Http::mock_opts(Options { bind: Some("0.0.0.0".parse().unwrap()), ..Options::default() });
    let any = Http::mock_opts(Options { cors: Cors::Any, ..Options::default() });
    for (cli, origin, host) in [
        (&lan, "http://192.168.1.5:7878", "192.168.1.5:7878"),
        (&c, "http://localhost:7878", "localhost:7878"),
        (&c, "http://localhost:5173", "127.0.0.1:7878"),
        (&any, "https://elsewhere.example", "127.0.0.1:7878"),
    ] {
        let r = post_with("/api/runs", origin, host, "application/json", &body);
        assert_eq!(cli.send(r).await.0, StatusCode::CREATED);
    }
}

#[tokio::test]
async fn foreign_host_is_refused_on_a_loopback_server() {
    let c = Http::mock_app();
    let list: RunList = c.get("/api/runs").await;
    let live = list.runs.iter().find(|r| r.status == RunStatus::Running).unwrap().id.clone();
    let ds = c.get::<DatasetList>("/api/datasets").await.datasets[0].id.clone();
    let fh = [(header::HOST, "evil.example:7878"), (header::ORIGIN, "http://evil.example:7878")];
    for uri in ["/api/datasets", "/api/health", "/", "/runs/x"] {
        let hint = c
            .err(req_h("GET", uri, &fh, Body::empty()), 403, "forbidden_host")
            .await
            .hint
            .unwrap_or_default();
        assert!(hint.contains("--allow-host") && hint.contains("--token"), "{hint}");
    }
    let body = json!({ "dataset_id": ds }).to_string();
    let post =
        post_with("/api/runs", "http://evil.example:7878", "evil.example:7878", "application/json", &body);
    c.err(post, 403, "forbidden_host").await;
    let sse = req_h("GET", &format!("/api/runs/{live}/events"), &fh, Body::empty());
    assert_eq!(c.0.clone().oneshot(sse).await.unwrap().status(), StatusCode::FORBIDDEN);
    assert_eq!(c.get::<RunList>("/api/runs").await.runs.len(), list.runs.len());

    let pre_h = [
        (header::HOST, "evil.example:7878"),
        (header::ORIGIN, "http://localhost:5173"),
        (header::ACCESS_CONTROL_REQUEST_METHOD, "POST"),
    ];
    c.err(req_h("OPTIONS", "/api/runs", &pre_h, Body::empty()), 403, "forbidden_host").await;
    for h in [
        "evil.example",
        "localhost.evil.example",
        "127.0.0.1.evil.example:7878",
        "[::2]:7878",
        "0.0.0.0:7878",
    ] {
        c.err(get_h("/api/health", header::HOST, h), 403, "forbidden_host").await;
    }
}

#[tokio::test]
async fn loopback_and_allowed_hosts_are_served() {
    let c = Http::mock_app();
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
    for h in ["localhost:x", "[::1", "[::1]x", ":7878", "localhost..", "127.0.0.1:99999"] {
        c.err(get_h("/api/health", header::HOST, h), 403, "forbidden_host").await;
    }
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
    let stop = post_with(
        "/api/runs/r_0001/stop",
        "https://evil.example",
        "folo.tunnel.example",
        "application/x-www-form-urlencoded",
        "a=b",
    );
    tun.err(stop, 403, "forbidden_origin").await;
}

#[tokio::test]
async fn malformed_paths_and_oversized_uploads_use_the_envelope() {
    let c = Http::mock_app();
    for p in ["/api/datasets/%FF", "/api/runs/%FF/metrics"] {
        c.err_get(p, 400, "invalid_path").await;
    }
    let big = vec![0u8; 65 * 1024 * 1024];
    let r = multipart(
        "/api/predict",
        &[("model_id", "m_31aa")],
        &[("image", "big.jpg", Some("image/jpeg"), &big)],
    );
    c.err(r, 413, "payload_too_large").await;
}
