//! `/metrics`, `/healthz`, `/readyz`, and the request id on every response.

use std::collections::{BTreeMap, HashSet};
use std::future::poll_fn;
use std::task::Poll;

use axum::body::Body;
use axum::http::{HeaderMap, HeaderName, StatusCode, header};
use folo_server::{Options, Token};
use folo_test_support::TestDir;
use serde_json::{Value, json};
use tower::ServiceExt;

use super::common::{Http, empty_req, get_h, get_req, hdr, req_h};

const REQUEST_ID: HeaderName = HeaderName::from_static("x-request-id");
const SECRET: &str = "s3cret-Token_43";

async fn scrape(c: &Http) -> BTreeMap<String, f64> {
    let (h, body) = c.bytes("/metrics").await;
    assert_eq!(
        (hdr(&h, header::CONTENT_TYPE), hdr(&h, header::CACHE_CONTROL)),
        ("text/plain; version=0.0.4; charset=utf-8", "no-store")
    );
    let text = String::from_utf8(body).unwrap();
    assert!(text.ends_with('\n') && !text.contains("\n\n"));
    let mut samples = BTreeMap::new();
    for line in text.lines().filter(|l| !l.starts_with('#')) {
        let (series, value) = line.rsplit_once(' ').unwrap();
        let v: f64 = value.parse().unwrap();
        assert!(v.is_finite() && v >= 0.0 && samples.insert(series.to_string(), v).is_none());
    }
    samples
}

fn requests(method: &str, route: &str, status: u16) -> String {
    format!(r#"folo_http_requests_total{{method="{method}",route="{route}",status="{status}"}}"#)
}

fn inference(endpoint: &str, outcome: &str) -> String {
    format!(r#"folo_inference_requests_total{{endpoint="{endpoint}",outcome="{outcome}"}}"#)
}

fn id(h: &HeaderMap) -> String {
    let mut all = h.get_all(REQUEST_ID).iter();
    let id = all.next().expect("x-request-id").to_str().unwrap().to_string();
    assert!(all.next().is_none());
    id
}

#[tokio::test]
async fn metrics_probes_token_and_request_ids() {
    let (c, server, _store) = Http::mock();
    let first = scrape(&c).await;
    assert_eq!(first["folo_http_requests_in_flight"], 1.0);
    assert_eq!(first[&format!(r#"folo_build_info{{version="{}"}}"#, env!("CARGO_PKG_VERSION"))], 1.0);

    let runs = c.runs_list().await;
    let model = c.models_list().await.remove(0).id;
    c.run_get(&runs[0].id).await;
    c.err_gets(&[("/api/runs/run_none", 404, "run_not_found"), ("/api/nope", 404, "route_not_found")]).await;
    assert_eq!(
        (c.send(get_req("/apix")).await.0, c.send(empty_req("BREW", "/api/health")).await.0),
        (StatusCode::NOT_FOUND, StatusCode::METHOD_NOT_ALLOWED)
    );
    let ds = &c.ds_list().await[0].id;
    c.post_ok::<Value>("/api/predict", json!({ "model_id": model, "dataset_id": ds, "image_id": "000010" }))
        .await;
    c.err_post(
        "/api/predict",
        json!({ "model_id": "m_none", "dataset_id": ds, "image_id": "000010" }),
        404,
        "model_not_found",
    )
    .await;

    let m = scrape(&c).await;
    for series in [
        requests("GET", "/metrics", 200),
        requests("GET", "/api/runs/{id}", 200),
        requests("GET", "/api/runs/{id}", 404),
        requests("GET", "/api/*", 404),
        requests("GET", "/*", 404),
        requests("OTHER", "/api/health", 405),
        requests("POST", "/api/predict", 200),
        requests("POST", "/api/predict", 404),
        inference("predict", "ok"),
        inference("predict", "error"),
    ] {
        assert_eq!(m.get(&series), Some(&1.0), "{series}");
    }
    assert!(
        m.contains_key(r#"folo_active_runs{kind="training",state="running"}"#)
            && !m.contains_key(r#"folo_active_runs{kind="benchmark",state="running"}"#)
    );

    // Abandoned request releases in-flight gauge and records 499 + error outcome.
    let never = Body::from_stream(futures_util::stream::pending::<Result<Vec<u8>, std::io::Error>>());
    let mut waits = Box::pin(c.0.clone().oneshot(req_h(
        "POST",
        "/api/predict",
        &[(header::CONTENT_TYPE, "application/json")],
        never,
    )));
    assert!(poll_fn(|cx| Poll::Ready(waits.as_mut().poll(cx).is_pending())).await);
    assert_eq!(scrape(&c).await["folo_http_requests_in_flight"], 2.0);
    drop(waits);
    let m = scrape(&c).await;
    assert_eq!(
        (
            m["folo_http_requests_in_flight"],
            m[&requests("POST", "/api/predict", 499)],
            m[&inference("predict", "error")]
        ),
        (1.0, 1.0, 2.0)
    );

    // Probes, shutdown readiness, and caller request-id preservation.
    assert_eq!(
        (
            c.get::<Value>("/healthz").await["status"].as_str(),
            c.get::<Value>("/readyz").await["status"].as_str()
        ),
        (Some("ok"), Some("ready"))
    );
    assert_eq!(c.send(empty_req("HEAD", "/readyz")).await.0, StatusCode::OK);
    c.err(empty_req("POST", "/readyz"), 405, "method_not_allowed").await;
    let too_long = "x".repeat(129);
    assert_eq!(id(&c.send(get_h("/api/health", REQUEST_ID, "job:42/step=7")).await.1), "job:42/step=7");
    for bad in ["", &*too_long] {
        let rid = id(&c.send(get_h("/api/health", REQUEST_ID, bad)).await.1);
        assert!(rid != bad && rid.len() == 32);
    }
    let (_, h, _) = c
        .send_get_h("/api/health", &[(header::ORIGIN, "http://localhost:5173"), (REQUEST_ID, "from-page")])
        .await;
    assert!(id(&h) == "from-page" && hdr(&h, header::ACCESS_CONTROL_EXPOSE_HEADERS).contains("x-request-id"));

    server.close_streams();
    let (s, _, b) = c.send(get_req("/readyz")).await;
    assert_eq!(
        (
            s,
            serde_json::from_slice::<Value>(&b).unwrap()["status"].as_str(),
            c.get::<Value>("/healthz").await["status"].as_str()
        ),
        (StatusCode::SERVICE_UNAVAILABLE, Some("unavailable"), Some("ok"))
    );

    // Token auth covers `/metrics` (not probes), and unique 32-hex request ids appear on every status.
    let auth_c = Http::mock_opts(Options { token: Token::new(SECRET), ..Options::default() });
    auth_c.err_get("/metrics", 401, "unauthorized").await;
    let (s, _, b) = auth_c.send(get_h("/metrics", header::AUTHORIZATION, &format!("Bearer {SECRET}"))).await;
    let text = String::from_utf8(b).unwrap();
    assert!(
        s == StatusCode::OK
            && text.contains(&format!("{} 1\n", requests("GET", "/metrics", 401)))
            && !text.contains(SECRET)
    );
    let mut ids = HashSet::new();
    for (req, status) in
        [(get_req("/api/health"), 200), (get_req("/metrics"), 401), (get_req("/no/web/app"), 404)]
    {
        let (s, h, _) = auth_c.send(req).await;
        let rid = id(&h);
        assert!(
            s.as_u16() == status
                && rid.len() == 32
                && rid.bytes().all(|b| b.is_ascii_hexdigit())
                && ids.insert(rid)
        );
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn readiness_follows_the_data_folder() {
    let t = TestDir::new("ops-ready");
    let home = t.join("private-home");
    std::fs::create_dir_all(&home).unwrap();
    let (c, _store) = Http::real(home.clone());
    assert_eq!(c.send(get_req("/readyz")).await.0, StatusCode::OK);
    std::fs::write(home.join("uploads"), "").unwrap();
    let (s, _, b) = c.send(get_req("/readyz")).await;
    let body = String::from_utf8(b).unwrap();
    assert!(
        s == StatusCode::SERVICE_UNAVAILABLE
            && body.contains(r#""name":"store","ok":false"#)
            && !body.contains("private-home")
    );
    std::fs::remove_file(home.join("uploads")).unwrap();
    assert_eq!(c.send(get_req("/readyz")).await.0, StatusCode::OK);
}
