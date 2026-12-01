//! `folo serve --token`: every `/api` request but `GET /api/health` and CORS preflights needs `Authorization:
//! Bearer <token>`; anything else is `401 unauthorized`. The token never reaches the log.

mod common;

use std::io::Write;
use std::sync::{Arc, Mutex};

use axum::body::Body;
use axum::http::{Request, StatusCode, header};
use common::{Http, empty_req, get_req, req_h};
use folo_server::api::ErrorBody;
use folo_server::{Options, Token};
use serde_json::json;

const SECRET: &str = "s3cret-Token_42";

fn req(method: &str, uri: &str, auth: Option<&str>, json_body: Option<serde_json::Value>) -> Request<Body> {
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
    assert_eq!(status, StatusCode::UNAUTHORIZED, "{what}");
    assert_eq!(headers[header::WWW_AUTHENTICATE], "Bearer");
    let e = serde_json::from_slice::<ErrorBody>(&body).unwrap().error;
    assert_eq!(e.code, "unauthorized");
    assert!(e.hint.as_deref().is_some_and(|h| h.contains("--token")), "{e:?}");
    assert!(!String::from_utf8_lossy(&body).contains(SECRET));
    e.message
}

#[derive(Clone, Default)]
struct Captured(Arc<Mutex<Vec<u8>>>);

impl Write for Captured {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0.lock().unwrap().extend_from_slice(buf);
        Ok(buf.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

#[tokio::test]
async fn api_requests_need_the_token_and_it_is_never_logged() {
    let log = Captured::default();
    let sink = log.clone();
    let subscriber = tracing_subscriber::fmt()
        .with_max_level(tracing::Level::TRACE)
        .with_ansi(false)
        .with_writer(move || sink.clone())
        .finish();
    let _guard = tracing::subscriber::set_default(subscriber);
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
        unauthorized(&app, req("GET", "/api/datasets", Some("Bearer s3cret-Token_43"), None))
            .await
            .contains("not this server's")
    );
    for r in [
        req("GET", "/api/datasets", Some(SECRET), None),
        req("GET", "/api/datasets", Some(&basic), None),
        req("GET", "/api/datasets", Some(&extra), None),
        req("POST", "/api/runs", None, run_body()),
        req("POST", "/api/runs", Some("Bearer nope"), run_body()),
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

    assert_eq!(app.send(req("GET", "/api/datasets", Some(&bearer), None)).await.0, StatusCode::OK);
    assert_eq!(
        app.send(req("GET", "/api/runs", Some(&format!("bearer {SECRET}")), None)).await.0,
        StatusCode::OK
    );
    assert_eq!(app.send(req("POST", "/api/runs", Some(&bearer), run_body())).await.0, StatusCode::CREATED);

    let text = String::from_utf8(log.0.lock().unwrap().clone()).unwrap();
    assert!(text.contains("/api/datasets"), "the requests were logged: {text}");
    assert!(!text.contains(SECRET), "the token reached the log: {text}");
}

#[test]
fn tokens_are_never_shown_and_never_empty() {
    assert!(Token::new("").is_none());
    let t = Token::new(SECRET).unwrap();
    assert!(!format!("{t:?}").contains(SECRET));
    assert!(!format!("{:?}", Options { token: Some(t), ..Options::default() }).contains(SECRET));
}
