//! Shared HTTP client, SSE reader, model, JSON, and polling helpers for `api`, `bench`, and `cloud` tests.
#![allow(dead_code)]

use std::future::Future;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::Router;
use axum::body::Body;
use axum::http::{HeaderMap, HeaderName, Request, StatusCode, header};
use folo_server::api::{ApiError, ErrorBody};
use folo_server::{MockStore, Options, RealStore, Server, Store};
use http_body_util::BodyExt;
use serde::de::DeserializeOwned;
use serde_json::Value;
use tower::ServiceExt;

#[derive(Clone)]
pub struct Http(pub Router);

impl Http {
    pub fn mock() -> (Self, Server, Arc<MockStore>) {
        let store = Arc::new(MockStore::new());
        let server = Server::new(store.clone() as Arc<dyn Store>, Options::default());
        (Self(server.router()), server, store)
    }

    pub fn mock_app() -> Self {
        Self::mock().0
    }

    pub fn mock_opts(opts: Options) -> Self {
        Self(Server::new(Arc::new(MockStore::new()), opts).router())
    }

    pub fn real(dir: PathBuf) -> (Self, Arc<RealStore>) {
        let store = Arc::new(RealStore::open(dir));
        (Self(Server::new(store.clone(), Options::default()).router()), store)
    }

    pub async fn send(&self, req: Request<Body>) -> (StatusCode, HeaderMap, Vec<u8>) {
        let (p, b) = self.0.clone().oneshot(req).await.unwrap().into_parts();
        (p.status, p.headers, b.collect().await.unwrap().to_bytes().to_vec())
    }

    pub async fn json<T: DeserializeOwned>(&self, req: Request<Body>, want: Option<StatusCode>) -> T {
        let lbl = format!("{} {}", req.method(), req.uri());
        let (st, _, b) = self.send(req).await;
        match want {
            Some(w) => assert_eq!(st, w, "{lbl}: {}", String::from_utf8_lossy(&b)),
            None => assert!(st.is_success(), "{lbl}: {st} {}", String::from_utf8_lossy(&b)),
        }
        serde_json::from_slice(&b).unwrap_or_else(|e| panic!("{lbl}: {e}: {}", String::from_utf8_lossy(&b)))
    }

    pub async fn ok<T: DeserializeOwned>(&self, req: Request<Body>) -> T {
        self.json(req, Some(StatusCode::OK)).await
    }
    pub async fn created<T: DeserializeOwned>(&self, uri: &str, v: Value) -> T {
        self.json(post_req(uri, v), Some(StatusCode::CREATED)).await
    }
    pub async fn get<T: DeserializeOwned>(&self, uri: &str) -> T {
        self.ok(get_req(uri)).await
    }
    pub async fn post<T: DeserializeOwned>(&self, uri: &str, v: Value) -> T {
        self.json(post_req(uri, v), None).await
    }
    pub async fn post_ok<T: DeserializeOwned>(&self, uri: &str, v: Value) -> T {
        self.ok(post_req(uri, v)).await
    }
    pub async fn post_empty<T: DeserializeOwned>(&self, uri: &str) -> T {
        self.ok(empty_req("POST", uri)).await
    }
    pub async fn put<T: DeserializeOwned>(&self, uri: &str, v: Value) -> T {
        self.ok(json_req("PUT", uri, v)).await
    }

    pub async fn del(&self, uri: &str) {
        let (st, _, b) = self.send(empty_req("DELETE", uri)).await;
        assert_eq!(st, StatusCode::NO_CONTENT, "DELETE {uri}: {}", String::from_utf8_lossy(&b));
    }

    pub async fn bytes(&self, uri: &str) -> (HeaderMap, Vec<u8>) {
        let (st, h, b) = self.send(get_req(uri)).await;
        assert_eq!(st, StatusCode::OK, "GET {uri}: {}", String::from_utf8_lossy(&b));
        (h, b)
    }

    pub async fn err(&self, req: Request<Body>, status: u16, code: &str) -> ApiError {
        let lbl = format!("{} {}", req.method(), req.uri());
        let (got, h, b) = self.send(req).await;
        assert_eq!(got.as_u16(), status, "{lbl}: {}", String::from_utf8_lossy(&b));
        assert!(h[header::CONTENT_TYPE].to_str().unwrap().starts_with("application/json"), "{lbl}");
        let e: ErrorBody = serde_json::from_slice(&b).unwrap();
        assert_eq!(e.error.code, code, "{lbl}: {}", e.error.message);
        assert!(!e.error.message.is_empty(), "{lbl}");
        e.error
    }

    pub async fn err_get(&self, uri: &str, s: u16, code: &str) -> ApiError {
        self.err(get_req(uri), s, code).await
    }
    pub async fn err_post(&self, uri: &str, v: Value, s: u16, code: &str) -> ApiError {
        self.err(post_req(uri, v), s, code).await
    }
    pub async fn err_put(&self, uri: &str, v: Value, s: u16, code: &str) -> ApiError {
        self.err(json_req("PUT", uri, v), s, code).await
    }
    pub async fn err_del(&self, uri: &str, s: u16, code: &str) -> ApiError {
        self.err(empty_req("DELETE", uri), s, code).await
    }

    pub async fn err_posts(&self, uri: &str, cases: &[(Value, u16, &str, &str)]) {
        for (body, st, code, needle) in cases {
            let e = self.err_post(uri, body.clone(), *st, code).await;
            assert!(e.message.contains(needle), "{} / {needle}", e.message);
        }
    }

    pub async fn check_304(&self, uri: &str, etag: &str, gzip: bool) -> HeaderMap {
        let mut hs = vec![(header::IF_NONE_MATCH, etag)];
        if gzip {
            hs.push((header::ACCEPT_ENCODING, "gzip"));
        }
        let (st, h, b) = self.send(req_h("GET", uri, &hs, Body::empty())).await;
        assert_eq!(
            (st, h[header::ETAG].to_str().unwrap(), b.is_empty()),
            (StatusCode::NOT_MODIFIED, etag, true),
            "{uri}"
        );
        h
    }

    pub async fn sse(&self, uri: &str) -> SseStream {
        let res = self.0.clone().oneshot(get_req(uri)).await.unwrap();
        let ct = res.headers()[header::CONTENT_TYPE].to_str().unwrap();
        assert_eq!((res.status(), ct), (StatusCode::OK, "text/event-stream"), "SSE {uri}");
        SseStream { body: res.into_body(), buf: String::new() }
    }
}

pub fn req_h(
    method: &str,
    uri: &str,
    headers: &[(HeaderName, &str)],
    body: impl Into<Body>,
) -> Request<Body> {
    let mut b = Request::builder().method(method).uri(uri);
    for (k, v) in headers {
        b = b.header(k, *v);
    }
    b.body(body.into()).unwrap()
}

pub fn empty_req(method: &str, uri: &str) -> Request<Body> {
    req_h(method, uri, &[], Body::empty())
}
pub fn get_req(uri: &str) -> Request<Body> {
    empty_req("GET", uri)
}
pub fn get_h(uri: &str, k: HeaderName, v: &str) -> Request<Body> {
    req_h("GET", uri, &[(k, v)], Body::empty())
}
pub fn json_req(method: &str, uri: &str, v: Value) -> Request<Body> {
    req_h(method, uri, &[(header::CONTENT_TYPE, "application/json")], v.to_string())
}
pub fn post_req(uri: &str, v: Value) -> Request<Body> {
    json_req("POST", uri, v)
}

pub fn multipart(
    uri: &str,
    fields: &[(&str, &str)],
    files: &[(&str, &str, Option<&str>, &[u8])],
) -> Request<Body> {
    let b = "XfoloBoundary";
    let mut body = Vec::new();
    for (k, v) in fields {
        body.extend_from_slice(
            format!("--{b}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n").as_bytes(),
        );
    }
    for (k, name, ct, data) in files {
        let ct = ct.map_or(String::new(), |c| format!("Content-Type: {c}\r\n"));
        let hdr =
            format!("--{b}\r\nContent-Disposition: form-data; name=\"{k}\"; filename=\"{name}\"\r\n{ct}\r\n");
        body.extend_from_slice(hdr.as_bytes());
        body.extend_from_slice(data);
        body.extend_from_slice(b"\r\n");
    }
    body.extend_from_slice(format!("--{b}--\r\n").as_bytes());
    req_h("POST", uri, &[(header::CONTENT_TYPE, &format!("multipart/form-data; boundary={b}"))], body)
}

pub struct SseStream {
    pub body: Body,
    buf: String,
}

impl SseStream {
    pub async fn next_raw(&mut self, timeout: Duration) -> Option<(String, String)> {
        let deadline = tokio::time::Instant::now() + timeout;
        loop {
            if let Some(end) = self.buf.find("\n\n") {
                let block: String = self.buf.drain(..end + 2).collect();
                let (mut name, mut data) = (None, String::new());
                for l in block.lines() {
                    if let Some(n) = l.strip_prefix("event:") {
                        name = Some(n.trim().to_string());
                    } else if let Some(d) = l.strip_prefix("data:") {
                        data.push_str(d.trim_start());
                    }
                }
                if let Some(name) = name {
                    return Some((name, data));
                }
                continue;
            }
            let Ok(Some(f)) = tokio::time::timeout_at(deadline, self.body.frame()).await else { return None };
            if let Ok(d) = f.unwrap().into_data() {
                self.buf.push_str(&String::from_utf8_lossy(&d).replace("\r\n", "\n"));
            }
        }
    }

    pub async fn next_json(&mut self, timeout: Duration) -> (String, Value) {
        let (n, d) = self.next_raw(timeout).await.expect("SSE event in time");
        (n, serde_json::from_str(&d).unwrap())
    }

    pub async fn read_n(&mut self, n: usize, timeout: Duration) -> Vec<(String, String)> {
        let deadline = tokio::time::Instant::now() + timeout;
        let mut out = Vec::with_capacity(n);
        while out.len() < n {
            let Some(ev) =
                self.next_raw(deadline.saturating_duration_since(tokio::time::Instant::now())).await
            else {
                break;
            };
            out.push(ev);
        }
        out
    }

    pub async fn until(&mut self, timeout: Duration, mut stop: impl FnMut(&str, &str) -> bool) {
        let deadline = tokio::time::Instant::now() + timeout;
        loop {
            let left = deadline.saturating_duration_since(tokio::time::Instant::now());
            let (n, d) = self.next_raw(left).await.expect("expected SSE event before timeout");
            if stop(&n, &d) {
                return;
            }
        }
    }
}

pub async fn wait_async<T, F, Fut>(what: &str, timeout: Duration, mut f: F) -> T
where
    F: FnMut() -> Fut,
    Fut: Future<Output = Option<T>>,
{
    let t0 = Instant::now();
    loop {
        if let Some(v) = f().await {
            return v;
        }
        assert!(t0.elapsed() < timeout, "timed out waiting for {what}");
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}

pub fn wait_sync<T>(what: &str, timeout: Duration, mut f: impl FnMut() -> Option<T>) -> T {
    let t0 = Instant::now();
    loop {
        if let Some(v) = f() {
            return v;
        }
        assert!(t0.elapsed() < timeout, "timed out waiting for {what}");
        std::thread::sleep(Duration::from_millis(10));
    }
}

pub fn save_model(
    home: &Path,
    name: &str,
    classes: &[&str],
    imgsz: u32,
    seed: u64,
    confident: bool,
) -> PathBuf {
    let mut m = folo_vision::FoloModel::with_rng(
        folo_nn::io::ModelConfig::new("n", classes.len()).unwrap(),
        &mut folo_core::rng::Rng::seed(seed),
    )
    .unwrap();
    m.set_classes(classes.iter().map(|c| c.to_string()).collect()).unwrap();
    m.set_imgsz(imgsz);
    if confident {
        for (p, t) in folo_nn::Module::named_parameters(&m) {
            if p.contains(".cls.") && p.ends_with("out.bias") {
                folo_nn::init::constant_(&t, 0.0).unwrap();
            } else if p.contains(".cls.") && p.ends_with("out.weight") {
                let n: usize = t.dims().iter().product();
                let v: Vec<f32> = (0..n).map(|i| ((i * 7919 % 1009) as f32 / 1009.0 - 0.5) * 0.5).collect();
                folo_nn::init::copy_(&t, &folo_core::Tensor::from_vec(v, t.dims().to_vec()).unwrap())
                    .unwrap();
            } else if p.contains(".box.") && p.ends_with("out.bias") {
                let n = t.dims()[0];
                let v: Vec<f32> = (0..n).map(|k| if k % (n / 4) == 1 { 8.0 } else { 0.0 }).collect();
                folo_nn::init::copy_(&t, &folo_core::Tensor::from_vec(v, [n]).unwrap()).unwrap();
            }
        }
    }
    let path = home.join("models").join(format!("{name}.folo"));
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    m.save(&path).unwrap();
    path
}

pub fn walk_files(dir: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    for e in std::fs::read_dir(dir).into_iter().flatten().flatten() {
        let p = e.path();
        if p.is_dir() {
            out.extend(walk_files(&p));
        } else {
            out.push(p);
        }
    }
    out
}

pub fn patch_json(path: &Path, f: impl FnOnce(&mut Value)) {
    let mut v: Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    f(&mut v);
    std::fs::write(path, v.to_string()).unwrap();
}
