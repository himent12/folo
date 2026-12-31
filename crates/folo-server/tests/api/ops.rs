//! `/metrics`, `/healthz`, `/readyz`, and the request id on every response.

use std::collections::{BTreeMap, HashSet};
use std::future::poll_fn;
use std::task::Poll;

use axum::body::Body;
use axum::http::{HeaderMap, HeaderName, StatusCode, header};
use folo_server::api::*;
use folo_server::{Options, Token};
use folo_test_support::TestDir;
use serde_json::{Value, json};
use tower::ServiceExt;

use super::common::{Http, empty_req, get_h, get_req, hdr, req_h};

const REQUEST_ID: HeaderName = HeaderName::from_static("x-request-id");
const SECRET: &str = "s3cret-Token_43";

/// Scrapes `/metrics` as a Prometheus server would: every line must be valid in the text format 0.0.4, and every sample
/// must follow the type of its family.
async fn scrape(c: &Http) -> BTreeMap<String, f64> {
    let (h, body) = c.bytes("/metrics").await;
    assert_eq!(hdr(&h, header::CONTENT_TYPE), "text/plain; version=0.0.4; charset=utf-8");
    assert_eq!(hdr(&h, header::CACHE_CONTROL), "no-store");
    let text = String::from_utf8(body).unwrap();
    assert!(text.ends_with('\n') && !text.contains("\n\n"));
    let name_ok = |s: &str| {
        s.starts_with("folo_") && s.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_')
    };
    let (mut samples, mut families) = (BTreeMap::new(), HashSet::new());
    let (mut family, mut kind) = (String::new(), String::new());
    for line in text.lines() {
        if let Some(help) = line.strip_prefix("# HELP ") {
            family = help.split_once(' ').unwrap().0.to_string();
            assert!(name_ok(&family) && families.insert(family.clone()), "{line}");
            kind.clear();
            continue;
        }
        if let Some(rest) = line.strip_prefix("# TYPE ") {
            assert!(kind.is_empty() && rest.strip_prefix(&*family).is_some(), "{line}");
            kind = rest[family.len() + 1..].to_string();
            assert!(["counter", "gauge", "summary"].contains(&&*kind), "{line}");
            continue;
        }
        let (series, value) = line.rsplit_once(' ').unwrap();
        let name = series.split('{').next().unwrap();
        let suffix = name.strip_prefix(&*family).unwrap_or_else(|| panic!("{line} is not in {family}"));
        assert!(if kind == "summary" { ["_sum", "_count"].contains(&suffix) } else { suffix.is_empty() });
        assert!(kind != "counter" || name.ends_with("_total"), "{line}");
        if let Some(labels) = series.strip_prefix(name).filter(|l| !l.is_empty()) {
            let labels = labels.strip_prefix('{').and_then(|l| l.strip_suffix('}')).unwrap();
            for pair in labels.split("\",") {
                let (label, v) = pair.split_once("=\"").unwrap();
                assert!(label.bytes().all(|b| b.is_ascii_lowercase()) && !v.contains(['\\', '\n']), "{line}");
            }
        }
        let value: f64 = value.parse().unwrap();
        assert!(value.is_finite() && value >= 0.0, "{line}");
        assert!(samples.insert(series.to_string(), value).is_none(), "{series} is there twice");
    }
    samples
}

fn requests(method: &str, route: &str, status: u16) -> String {
    format!(r#"folo_http_requests_total{{method="{method}",route="{route}",status="{status}"}}"#)
}

fn duration(part: &str, method: &str, route: &str) -> String {
    format!(r#"folo_http_request_duration_seconds_{part}{{method="{method}",route="{route}"}}"#)
}

fn inference(endpoint: &str, outcome: &str) -> String {
    format!(r#"folo_inference_requests_total{{endpoint="{endpoint}",outcome="{outcome}"}}"#)
}

#[tokio::test]
async fn metrics_count_requests_by_route_template_and_status() {
    let c = Http::mock_app();
    let first = scrape(&c).await;
    assert_eq!(first["folo_http_requests_in_flight"], 1.0, "the scrape itself");
    assert_eq!(first[&format!(r#"folo_build_info{{version="{}"}}"#, env!("CARGO_PKG_VERSION"))], 1.0);
    assert!(!first.keys().any(|k| k.starts_with("folo_http_requests_total")), "{first:?}");
    for endpoint in ["predict", "profile", "val"] {
        assert_eq!((first[&inference(endpoint, "ok")], first[&inference(endpoint, "error")]), (0.0, 0.0));
    }

    let runs = c.get::<RunList>("/api/runs").await.runs;
    let model = c.get::<ModelList>("/api/models").await.models.remove(0).id;
    for run in &runs[..3] {
        c.run_get(&run.id).await;
    }
    c.err_get("/api/runs/run_none", 404, "run_not_found").await;
    // Paths and methods that only a caller chose must not make series of their own.
    for path in ["/api/nope", "/api/also/nope", "/api/nope?x=1"] {
        c.err_get(path, 404, "route_not_found").await;
    }
    for path in ["/", "/wp-login.php", "/apix"] {
        assert_eq!(c.send(get_req(path)).await.0, StatusCode::NOT_FOUND);
    }
    for method in ["BREW", "SPIN"] {
        assert_eq!(c.send(empty_req(method, "/api/health")).await.0, StatusCode::METHOD_NOT_ALLOWED);
    }
    let dataset = &c.ds_list().await[0].id;
    let predict = |model: &str| json!({ "model_id": model, "dataset_id": dataset, "image_id": "000010" });
    for _ in 0..2 {
        c.post_ok::<Value>("/api/predict", predict(&model)).await;
    }
    c.err_post("/api/predict", predict("m_none"), 404, "model_not_found").await;
    c.send(get_req("/api/predict")).await;

    let m = scrape(&c).await;
    for (series, n) in [
        (requests("GET", "/metrics", 200), 1.0),
        (requests("GET", "/api/runs", 200), 1.0),
        (requests("GET", "/api/runs/{id}", 200), 3.0),
        (requests("GET", "/api/runs/{id}", 404), 1.0),
        (requests("GET", "/api/*", 404), 3.0),
        (requests("GET", "/*", 404), 3.0),
        (requests("OTHER", "/api/health", 405), 2.0),
        (requests("POST", "/api/predict", 200), 2.0),
        (requests("POST", "/api/predict", 404), 1.0),
        (requests("GET", "/api/predict", 405), 1.0),
        (duration("count", "GET", "/api/runs/{id}"), 4.0),
        (duration("count", "POST", "/api/predict"), 3.0),
        (inference("predict", "ok"), 2.0),
        (inference("predict", "error"), 1.0),
        (inference("val", "ok"), 0.0),
        ("folo_http_requests_in_flight".into(), 1.0),
    ] {
        assert_eq!(m.get(&series), Some(&n), "{series} in {m:#?}");
    }
    assert!(m[&duration("sum", "POST", "/api/predict")] > 0.0);
    assert!(m["folo_uptime_seconds"] > first["folo_uptime_seconds"]);
    // The series above except the last, and the two lists that gave the ids.
    assert_eq!(m.keys().filter(|k| k.starts_with("folo_http_requests_total")).count(), 12, "{m:#?}");
}

#[tokio::test]
async fn metrics_report_unfinished_runs_of_the_services_there_are() {
    let c = Http::mock_app();
    // The mock's runs move on with the clock, so read them again if one changed around the scrape.
    let states = || async {
        let all = c.get::<RunList>("/api/runs").await.runs;
        let count = |of: &[RunStatus]| all.iter().filter(|r| of.contains(&r.status)).count() as f64;
        (count(&[RunStatus::Queued]), count(&[RunStatus::Running, RunStatus::Stopping]))
    };
    let mut before = states().await;
    let m = loop {
        let m = scrape(&c).await;
        let after = states().await;
        if after == before {
            break m;
        }
        before = after;
    };
    let runs = |kind, state| m.get(&format!(r#"folo_active_runs{{kind="{kind}",state="{state}"}}"#)).copied();
    assert_eq!((runs("training", "queued"), runs("training", "running")), (Some(before.0), Some(before.1)));
    assert!(before.1 > 0.0, "the mock trains a run");
    assert!(runs("world", "running").is_some() && runs("rl", "queued").is_some());
    assert_eq!(
        runs("benchmark", "running"),
        None,
        "the mock has no benchmarks, which is not the same as none"
    );
}

/// A caller that leaves before the answer must not stay in flight for ever.
#[tokio::test]
async fn metrics_let_go_of_abandoned_requests() {
    let c = Http::mock_app();
    let never = Body::from_stream(futures_util::stream::pending::<Result<Vec<u8>, std::io::Error>>());
    let req = req_h("POST", "/api/predict", &[(header::CONTENT_TYPE, "application/json")], never);
    let mut waits = Box::pin(c.0.clone().oneshot(req));
    assert!(poll_fn(|cx| Poll::Ready(waits.as_mut().poll(cx).is_pending())).await);
    let m = scrape(&c).await;
    assert_eq!(m["folo_http_requests_in_flight"], 2.0);
    assert!(!m.contains_key(&requests("POST", "/api/predict", 499)));
    drop(waits);
    let m = scrape(&c).await;
    assert_eq!(m["folo_http_requests_in_flight"], 1.0);
    assert_eq!(m[&requests("POST", "/api/predict", 499)], 1.0);
    assert_eq!(m[&inference("predict", "error")], 1.0);
}

#[tokio::test]
async fn probes_tell_a_live_server_from_a_ready_one() {
    let (c, server, _store) = Http::mock();
    assert_eq!(c.get::<Value>("/healthz").await, json!({ "status": "ok" }));
    let ready = json!({
        "status": "ready",
        "checks": [{ "name": "server", "ok": true }, { "name": "store", "ok": true }],
    });
    assert_eq!(c.get::<Value>("/readyz").await, ready);
    for path in ["/healthz", "/readyz", "/metrics"] {
        let (s, h, b) = c.send(empty_req("HEAD", path)).await;
        assert!(
            s == StatusCode::OK && b.is_empty() && hdr(&h, header::CACHE_CONTROL) == "no-store",
            "{path}"
        );
        c.err(empty_req("POST", path), 405, "method_not_allowed").await;
    }

    server.close_streams();
    let (s, h, b) = c.send(get_req("/readyz")).await;
    assert_eq!((s, hdr(&h, header::CACHE_CONTROL)), (StatusCode::SERVICE_UNAVAILABLE, "no-store"));
    let want = json!({
        "status": "unavailable",
        "checks": [
            { "name": "server", "ok": false, "message": "the server is shutting down" },
            { "name": "store", "ok": true },
        ],
    });
    assert_eq!(serde_json::from_slice::<Value>(&b).unwrap(), want);
    assert_eq!(c.get::<Value>("/healthz").await, json!({ "status": "ok" }), "a restart would not help");
}

#[tokio::test(flavor = "multi_thread")]
async fn readiness_follows_the_data_folder() {
    let t = TestDir::new("ops-ready");
    let home = t.join("private-home");
    std::fs::create_dir_all(&home).unwrap();
    let (c, _store) = Http::real(home.clone());
    let status = || async {
        let (s, _, b) = c.send(get_req("/readyz")).await;
        (s.as_u16(), String::from_utf8(b).unwrap())
    };
    assert_eq!(status().await.0, 200);

    // Something took the place of a folder the store keeps its data in.
    std::fs::write(home.join("uploads"), "").unwrap();
    let (code, body) = status().await;
    assert!(code == 503 && body.contains(r#""name":"store","ok":false"#), "{code} {body}");
    assert!(!body.contains("private-home"), "the probe is open to everyone: {body}");
    assert_eq!(c.send(get_req("/healthz")).await.0, StatusCode::OK);

    std::fs::remove_file(home.join("uploads")).unwrap();
    assert_eq!(status().await.0, 200);
}

#[tokio::test]
async fn the_token_covers_metrics_but_not_the_probes() {
    let c = Http::mock_opts(Options { token: Token::new(SECRET), ..Options::default() });
    for path in ["/healthz", "/readyz", "/api/health"] {
        assert_eq!(c.send(get_req(path)).await.0, StatusCode::OK, "{path}");
    }
    c.err_get("/metrics", 401, "unauthorized").await;
    let (s, h, b) = c.send(get_h("/metrics", header::AUTHORIZATION, &format!("Bearer {SECRET}"))).await;
    let text = String::from_utf8(b).unwrap();
    assert!(s == StatusCode::OK && hdr(&h, header::CONTENT_TYPE).starts_with("text/plain"));
    assert!(text.contains(&format!("{} 1\n", requests("GET", "/metrics", 401))), "{text}");
    assert!(!text.contains(SECRET));
}

fn id(h: &HeaderMap) -> String {
    let mut all = h.get_all(REQUEST_ID).iter();
    let id = all.next().expect("x-request-id").to_str().unwrap().to_string();
    assert!(all.next().is_none(), "one id per response");
    id
}

#[tokio::test]
async fn every_response_has_a_request_id() {
    let c = Http::mock_opts(Options { token: Token::new(SECRET), ..Options::default() });
    let origin = "http://localhost:5173";
    let preflight = [(header::ORIGIN, origin), (header::ACCESS_CONTROL_REQUEST_METHOD, "POST")];
    let mut ids = HashSet::new();
    for (req, status) in [
        (get_req("/api/health"), 200),
        (get_req("/healthz"), 200),
        (get_req("/metrics"), 401),
        (get_req("/api/runs"), 401),
        (get_req("/no/web/app"), 404),
        (empty_req("POST", "/healthz"), 405),
        (get_h("/api/health", header::HOST, "attacker.example"), 403),
        (req_h("OPTIONS", "/api/runs", &preflight, Body::empty()), 200),
    ] {
        let what = format!("{} {}", req.method(), req.uri());
        let (s, h, _) = c.send(req).await;
        let id = id(&h);
        assert_eq!(s.as_u16(), status, "{what}");
        assert!(id.len() == 32 && id.bytes().all(|b| b.is_ascii_hexdigit()), "{what}: {id}");
        assert!(ids.insert(id), "{what}: this id was used before");
    }
}

#[tokio::test]
async fn a_callers_request_id_is_kept_if_it_is_safe_to_log() {
    let c = Http::mock_app();
    let longest = "x".repeat(128);
    for (path, sent) in [
        ("/api/health", "0b9d6f6c-7f2b-4a53-9c1e-2f1d1b3c4d5e"),
        ("/api/runs/run_none", "job:42/step=7"),
        ("/healthz", &*longest),
    ] {
        let (_, h, _) = c.send(get_h(path, REQUEST_ID, sent)).await;
        assert_eq!(id(&h), sent, "{path}");
    }
    let too_long = "x".repeat(129);
    for sent in ["", "two words", "tab\there", &*too_long] {
        let (s, h, _) = c.send(get_h("/api/health", REQUEST_ID, sent)).await;
        let id = id(&h);
        assert!(s == StatusCode::OK && id != sent && id.len() == 32, "{sent:?} became {id}");
    }

    let from_page = [(header::ORIGIN, "http://localhost:5173"), (REQUEST_ID, "from-the-page")];
    let (_, h, _) = c.send_get_h("/api/health", &from_page).await;
    assert_eq!(id(&h), "from-the-page");
    assert!(hdr(&h, header::ACCESS_CONTROL_EXPOSE_HEADERS).contains("x-request-id"), "{h:?}");
}
