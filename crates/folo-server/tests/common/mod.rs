//! Shared HTTP client, loopback server, scripted agent, SSE reader, dataset/model/FS, and polling helpers.
#![allow(dead_code)]

use std::collections::VecDeque;
use std::future::Future;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use axum::Router;
use axum::body::Body;
use axum::http::{HeaderMap, HeaderName, Request, StatusCode, header};
use folo_server::api::*;
use folo_server::label::agent::{Failure, fault_hint};
use folo_server::label::{Agent, AgentError, AgentReply, AgentRequest};
use folo_server::{MockStore, Options, RealStore, Server, Store};
use http_body_util::BodyExt;
use serde::de::DeserializeOwned;
use serde_json::{Value, json};
use tower::ServiceExt;

#[macro_export]
macro_rules! test_fns {
    () => {};
    ($(#[$m:meta])* $v:vis fn $n:ident(&$this:ident $(, $a:ident: $t:ty)*) $(-> $r:ty)? => $b:expr; $($rest:tt)*) => {
        $(#[$m])* $v fn $n(&$this $(, $a: $t)*) $(-> $r)? { $b }
        $crate::test_fns! { $($rest)* }
    };
    ($(#[$m:meta])* $v:vis fn $n:ident($($a:ident: $t:ty),* $(,)?) $(-> $r:ty)? => $b:expr; $($rest:tt)*) => {
        $(#[$m])* $v fn $n($($a: $t),*) $(-> $r)? { $b }
        $crate::test_fns! { $($rest)* }
    };
    ($(#[$m:meta])* $v:vis async fn $n:ident<T: DeserializeOwned>(&$this:ident $(, $a:ident: $t:ty)*) -> $r:ty => $b:expr; $($rest:tt)*) => {
        $(#[$m])* $v async fn $n<T: DeserializeOwned>(&$this $(, $a: $t)*) -> $r { $b }
        $crate::test_fns! { $($rest)* }
    };
    ($(#[$m:meta])* $v:vis async fn $n:ident(&$this:ident $(, $a:ident: $t:ty)*) $(-> $r:ty)? => $b:expr; $($rest:tt)*) => {
        $(#[$m])* $v async fn $n(&$this $(, $a: $t)*) $(-> $r)? { $b }
        $crate::test_fns! { $($rest)* }
    };
    ($(#[$m:meta])* $v:vis async fn $n:ident($($a:ident: $t:ty),* $(,)?) $(-> $r:ty)? => $b:expr; $($rest:tt)*) => {
        $(#[$m])* $v async fn $n($($a: $t),*) $(-> $r)? { $b }
        $crate::test_fns! { $($rest)* }
    };
}

#[derive(Clone)]
pub struct Http(pub Router);

impl Http {
    pub fn mock() -> (Self, Server, Arc<MockStore>) {
        let store = Arc::new(MockStore::new());
        let server = Server::new(store.clone() as Arc<dyn Store>, Options::default());
        (Self(server.router()), server, store)
    }
    test_fns! {
        pub fn mock_app() -> Self => Self::mock().0;
        pub fn mock_opts(opts: Options) -> Self => Self(Server::new(Arc::new(MockStore::new()), opts).router());
        pub fn from_store(store: Arc<dyn Store>) -> Self => Self(Server::new(store, Options::default()).router());
        pub fn real(dir: PathBuf) -> (Self, Arc<RealStore>) => { let s = Arc::new(RealStore::open(dir)); (Self::from_store(s.clone()), s) };
        pub fn real_recheck(dir: &Path) -> Self => Self::from_store(Arc::new(RealStore::open(dir.to_path_buf()).recheck_every(Duration::ZERO)));
        pub fn real_cpu(dir: &Path) -> (Self, Arc<RealStore>) => { let s = Arc::new(RealStore::open(dir.to_path_buf()).recheck_every(Duration::ZERO).device("cpu")); (Self::from_store(s.clone()), s) };
        pub async fn ok<T: DeserializeOwned>(&self, req: Request<Body>) -> T => self.json(req, Some(StatusCode::OK)).await;
        pub async fn created<T: DeserializeOwned>(&self, uri: &str, v: Value) -> T => self.json(post_req(uri, v), Some(StatusCode::CREATED)).await;
        pub async fn get<T: DeserializeOwned>(&self, uri: &str) -> T => self.ok(get_req(uri)).await;
        pub async fn post<T: DeserializeOwned>(&self, uri: &str, v: Value) -> T => self.json(post_req(uri, v), None).await;
        pub async fn post_ok<T: DeserializeOwned>(&self, uri: &str, v: Value) -> T => self.ok(post_req(uri, v)).await;
        pub async fn post_empty<T: DeserializeOwned>(&self, uri: &str) -> T => self.ok(empty_req("POST", uri)).await;
        pub async fn post_empty_created<T: DeserializeOwned>(&self, uri: &str) -> T => self.json(empty_req("POST", uri), Some(StatusCode::CREATED)).await;
        pub async fn put<T: DeserializeOwned>(&self, uri: &str, v: Value) -> T => self.ok(json_req("PUT", uri, v)).await;
        pub async fn put_bytes<T: DeserializeOwned>(&self, uri: &str, bytes: Vec<u8>) -> T => self.ok(put_bytes_req(uri, bytes)).await;
        pub async fn send_get_h(&self, uri: &str, hs: &[(HeaderName, &str)]) -> (StatusCode, HeaderMap, Vec<u8>) => self.send(req_h("GET", uri, hs, Body::empty())).await;
        pub async fn err_get(&self, uri: &str, s: u16, code: &str) -> ApiError => self.err(get_req(uri), s, code).await;
        pub async fn err_post(&self, uri: &str, v: Value, s: u16, code: &str) -> ApiError => self.err(post_req(uri, v), s, code).await;
        pub async fn err_put(&self, uri: &str, v: Value, s: u16, code: &str) -> ApiError => self.err(json_req("PUT", uri, v), s, code).await;
        pub async fn err_del(&self, uri: &str, s: u16, code: &str) -> ApiError => self.err(empty_req("DELETE", uri), s, code).await;
        pub async fn synth_ds(&self, name: &str, images: u32) -> Dataset => self.post("/api/datasets/synthetic", json!({ "name": name, "images": images, "imgsz": 64, "classes": ["circle", "square"], "seed": 5 })).await;
        pub async fn reg_ds(&self, path: &Path) -> Dataset => self.post("/api/datasets", json!({ "path": path })).await;
        pub async fn ds_get(&self, id: &str) -> Dataset => self.get(&format!("/api/datasets/{id}")).await;
        pub async fn ds_imgs(&self, id: &str, q: &str) -> ImagePage => self.get(&format!("/api/datasets/{id}/images{q}")).await;
        pub async fn ds_list(&self) -> Vec<Dataset> => self.get::<DatasetList>("/api/datasets").await.datasets;
        pub async fn models_list(&self) -> Vec<Model> => self.get::<ModelList>("/api/models").await.models;
        pub async fn model_id(&self, name: &str) -> String => self.models_list().await.into_iter().find(|m| m.name == name).unwrap_or_else(|| panic!("model {name}")).id;
        pub async fn runs_list(&self) -> Vec<Run> => self.get::<RunList>("/api/runs").await.runs;
        pub async fn has_feature(&self, feat: &str) -> bool => self.get::<SystemResponse>("/api/system").await.features.iter().any(|f| f == feat);
        /// Apply a queue operation and return the updated run.
        pub async fn run_queue(&self, id: &str, body: Value) -> Run => self.post(&format!("/api/runs/{id}/queue"), body).await;
        pub async fn run_get(&self, id: &str) -> Run => self.get(&format!("/api/runs/{id}")).await;
        pub async fn run_stop(&self, id: &str) -> Run => self.post_empty(&format!("/api/runs/{id}/stop")).await;
        pub async fn run_logs(&self, id: &str) -> RunLogs => self.get(&format!("/api/runs/{id}/logs")).await;
        pub async fn run_metrics(&self, id: &str) -> RunMetrics => self.get(&format!("/api/runs/{id}/metrics")).await;
        pub async fn run_sse(&self, id: &str) -> SseStream => self.sse(&format!("/api/runs/{id}/events")).await;
        pub async fn wait_run_status(&self, id: &str, timeout: Duration, statuses: &[&str]) -> String => self.run_sse(id).await.until_status(timeout, statuses).await.last().unwrap().1["status"].as_str().unwrap().to_string();
        /// POST `/api/predict` and deserialize [`PredictResponse`].
        pub async fn predict(&self, v: Value) -> PredictResponse => self.post("/api/predict", v).await;
        /// POST `/api/val` and deserialize [`ValReport`].
        pub async fn val_report(&self, v: Value) -> ValReport => self.post("/api/val", v).await;
        /// GET `/api/models/{id}`.
        pub async fn model_get(&self, id: &str) -> Model => self.get(&format!("/api/models/{id}")).await;
        /// GET `/api/models/{id}/eval`.
        pub async fn model_eval(&self, id: &str) -> ModelEval => self.get(&format!("/api/models/{id}/eval")).await;
        /// POST `/api/models/{id}/export`.
        pub async fn model_export(&self, id: &str, v: Value) -> ExportResult => self.post(&format!("/api/models/{id}/export"), v).await;
        /// GET `/api/runs/{id}/cli`.
        pub async fn run_cli(&self, id: &str) -> CliCommand => self.get(&format!("/api/runs/{id}/cli")).await;
        /// GET `/api/runs/{id}/samples{q}`.
        pub async fn run_samples(&self, id: &str, q: &str) -> RunSamples => self.get(&format!("/api/runs/{id}/samples{q}")).await;
        /// DELETE `/api/datasets/{id}`.
        pub async fn ds_del(&self, id: &str) => self.del(&format!("/api/datasets/{id}")).await;
        /// DELETE `/api/runs/{id}`.
        pub async fn run_del(&self, id: &str) => self.del(&format!("/api/runs/{id}")).await;
        /// Assert each `(uri, status, code)` GET error case.
        pub async fn err_gets(&self, cases: &[(&str, u16, &str)]) => for &(uri, st, code) in cases { self.err_get(uri, st, code).await; };
        /// Assert each `(uri, status, code)` DELETE error case.
        pub async fn err_dels(&self, cases: &[(&str, u16, &str)]) => for &(uri, st, code) in cases { self.err_del(uri, st, code).await; };
        /// Assert each `(body, status, code, needle)` POST error case on `uri`.
        pub async fn err_posts(&self, uri: &str, cases: &[(Value, u16, &str, &str)]) => for (b, st, code, n) in cases { let e = self.err_post(uri, b.clone(), *st, code).await; assert!(e.message.contains(n), "{} / {n}", e.message); };
        /// Assert each `(body, status, code, needle)` PUT error case on `uri`.
        pub async fn err_puts(&self, uri: &str, cases: &[(Value, u16, &str, &str)]) => for (b, st, code, n) in cases { let e = self.err_put(uri, b.clone(), *st, code).await; assert!(e.message.contains(n), "{} / {n}", e.message); };
        /// Sends a request through the router and collects `(status, headers, body)`.
        pub async fn send(&self, req: Request<Body>) -> (StatusCode, HeaderMap, Vec<u8>) => { let (p, b) = self.0.clone().oneshot(req).await.unwrap().into_parts(); (p.status, p.headers, b.collect().await.unwrap().to_bytes().to_vec()) };
        /// Sends `DELETE uri` and asserts `204 No Content`.
        pub async fn del(&self, uri: &str) => { let (st, _, b) = self.send(empty_req("DELETE", uri)).await; assert_eq!(st, StatusCode::NO_CONTENT, "DELETE {uri}: {}", String::from_utf8_lossy(&b)); };
        /// Sends `GET uri`, asserts `200 OK`, and returns `(headers, bytes)`.
        pub async fn bytes(&self, uri: &str) -> (HeaderMap, Vec<u8>) => { let (st, h, b) = self.send(get_req(uri)).await; assert_eq!(st, StatusCode::OK, "GET {uri}: {}", String::from_utf8_lossy(&b)); (h, b) };
        /// Opens an SSE stream on `GET uri` and asserts `200 OK` with `text/event-stream`.
        pub async fn sse(&self, uri: &str) -> SseStream => { let res = self.0.clone().oneshot(get_req(uri)).await.unwrap(); assert_eq!((res.status(), hdr(res.headers(), header::CONTENT_TYPE)), (StatusCode::OK, "text/event-stream"), "SSE {uri}"); SseStream { body: res.into_body(), buf: String::new() } };
    }

    /// Sends a request through the router and collects body bytes plus per-frame lengths.
    pub async fn send_frames(&self, req: Request<Body>) -> (StatusCode, HeaderMap, Vec<u8>, Vec<usize>) {
        let (p, mut b) = self.0.clone().oneshot(req).await.unwrap().into_parts();
        let (mut bytes, mut frames) = (Vec::new(), Vec::new());
        while let Some(f) = b.frame().await {
            if let Ok(d) = f.unwrap().into_data() {
                frames.push(d.len());
                bytes.extend_from_slice(&d);
            }
        }
        (p.status, p.headers, bytes, frames)
    }

    /// Sends a request, asserts `want` (or any 2xx), and deserializes JSON.
    pub async fn json<T: DeserializeOwned>(&self, req: Request<Body>, want: Option<StatusCode>) -> T {
        let lbl = format!("{} {}", req.method(), req.uri());
        let (st, _, b) = self.send(req).await;
        match want {
            Some(w) => assert_eq!(st, w, "{lbl}: {}", String::from_utf8_lossy(&b)),
            None => assert!(st.is_success(), "{lbl}: {st} {}", String::from_utf8_lossy(&b)),
        }
        serde_json::from_slice(&b).unwrap_or_else(|e| panic!("{lbl}: {e}: {}", String::from_utf8_lossy(&b)))
    }

    /// Sends a request expecting `status` and JSON error `code`, returning the [`ApiError`].
    pub async fn err(&self, req: Request<Body>, status: u16, code: &str) -> ApiError {
        let lbl = format!("{} {}", req.method(), req.uri());
        let (got, h, b) = self.send(req).await;
        assert_eq!(got.as_u16(), status, "{lbl}: {}", String::from_utf8_lossy(&b));
        assert!(hdr(&h, header::CONTENT_TYPE).starts_with("application/json"), "{lbl}");
        let e: ErrorBody = serde_json::from_slice(&b).unwrap();
        assert_eq!(e.error.code, code, "{lbl}: {}", e.error.message);
        assert!(!e.error.message.is_empty(), "{lbl}");
        e.error
    }

    /// Sends a conditional `GET` with `If-None-Match` and asserts `304 Not Modified`.
    pub async fn check_304(&self, uri: &str, etag: &str, gzip: bool) -> HeaderMap {
        let mut hs = vec![(header::IF_NONE_MATCH, etag)];
        if gzip {
            hs.push((header::ACCEPT_ENCODING, "gzip"));
        }
        let (st, h, b) = self.send_get_h(uri, &hs).await;
        assert_eq!(
            (st, hdr(&h, header::ETAG), b.is_empty()),
            (StatusCode::NOT_MODIFIED, etag, true),
            "{uri}"
        );
        h
    }

    /// Submit a fresh queue and verify admission order before the worker can start.
    pub async fn enqueue<const N: usize>(&self, configs: [Value; N]) -> [String; N] {
        let mut ids = std::array::from_fn(|_| String::new());
        for (i, config) in configs.into_iter().enumerate() {
            let run: Run = self.post("/api/runs", config).await;
            assert_eq!(
                (run.status, run.queue_position, run.resolved.is_none()),
                (RunStatus::Queued, Some(i as u32 + 1), true),
                "queue admission for {}",
                run.id
            );
            ids[i] = run.id;
        }
        ids
    }

    pub async fn wait_run(&self, id: &str, timeout: Duration, done: impl Fn(&Run) -> bool) -> Run {
        let uri = format!("/api/runs/{id}");
        wait_async(&format!("run {id}"), timeout, || async {
            let run: Run = self.get(&uri).await;
            done(&run).then_some(run)
        })
        .await
    }
}

pub struct Live {
    pub url: String,
    rt: Option<tokio::runtime::Runtime>,
}

impl Live {
    pub fn start(router: Router) -> Self {
        let rt = tokio::runtime::Builder::new_multi_thread().worker_threads(2).enable_all().build().unwrap();
        let listener = rt.block_on(tokio::net::TcpListener::bind("127.0.0.1:0")).unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        rt.spawn(async move { axum::serve(listener, router).await.unwrap() });
        Self { url, rt: Some(rt) }
    }
    test_fns! {
        pub fn client(&self, token: &str) -> folo_client::Client => folo_client::Client::new(&self.url).token(token);
    }
}

impl Drop for Live {
    fn drop(&mut self) {
        if let Some(rt) = self.rt.take() {
            rt.shutdown_background();
        }
    }
}

pub enum Step {
    Reply(String),
    Fail(&'static str),
    FailPaid(&'static str),
    FailStatus(&'static str, u16),
    Timeout,
    Hold,
    Until(Arc<AtomicBool>),
}

#[derive(Clone, Debug)]
pub struct Asked {
    pub prompt: String,
    pub images: usize,
    pub model: Option<String>,
    pub effort: LabelEffort,
    pub fast: bool,
    pub system: String,
    pub schema: Value,
}

pub struct Scripted {
    id: LabelAgentId,
    available: bool,
    steps: Mutex<VecDeque<Step>>,
    pub asked: Mutex<Vec<Asked>>,
    calls: AtomicUsize,
    pub slow_probe: Mutex<Option<(Arc<AtomicBool>, Arc<AtomicBool>)>>,
}

impl Scripted {
    pub fn new(id: LabelAgentId, available: bool, steps: Vec<Step>) -> Arc<Self> {
        Arc::new(Self {
            id,
            available,
            steps: Mutex::new(steps.into()),
            asked: Mutex::default(),
            calls: AtomicUsize::new(0),
            slow_probe: Mutex::default(),
        })
    }
    test_fns! {
        pub fn script(&self, steps: Vec<Step>) => *self.steps.lock().unwrap() = steps.into();
        pub fn calls(&self) -> usize => self.calls.load(Ordering::SeqCst);
        pub async fn wait_calls(&self, n: usize) => wait_async(&format!("{n} calls"), Duration::from_secs(20), || async { (self.calls() == n).then_some(()) }).await;
    }
}

/// Builds a synthetic JSON label-agent reply with one box per image.
pub fn boxes_reply(images: usize, label: &str) -> String {
    let items: Vec<Value> = (1..=images)
        .map(|i| json!({ "image": i, "boxes": [{ "label": label, "box": [50, 10, 150, 60] }] }))
        .collect();
    json!({ "images": items }).to_string()
}

/// Returns a sample non-zero [`LabelUsage`] record for scripted agent failures.
pub fn paid() -> LabelUsage {
    LabelUsage {
        calls: 1,
        input_tokens: 300,
        cached_input_tokens: 0,
        output_tokens: 0,
        cost_usd: Some(0.002),
    }
}

impl Agent for Scripted {
    test_fns! {
        fn id(&self) -> LabelAgentId => self.id;
        fn default_batch(&self) -> usize => 2;
        fn hint(&self, msg: &str) -> Option<String> => msg.contains("/login").then(|| "sign in first".into()).or_else(|| fault_hint(msg, None));
    }
    fn info(&self) -> LabelAgent {
        if let Some((begun, go)) = self.slow_probe.lock().unwrap().take() {
            begun.store(true, Ordering::SeqCst);
            while !go.load(Ordering::SeqCst) {
                std::thread::sleep(Duration::from_millis(5));
            }
        }
        LabelAgent {
            id: self.id,
            name: self.id.display_name().into(),
            available: self.available,
            version: self.available.then(|| "1.0.0".into()),
            models: vec![LabelModel { id: "small".into(), label: "Small".into(), fast: false }],
            default_model: Some("small".into()),
            default_effort: LabelEffort::Medium,
            fast: false,
            hint: (!self.available).then(|| "install it".into()),
        }
    }
    fn label(&self, req: &AgentRequest<'_>) -> Result<AgentReply, AgentError> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        assert!(req.scratch.is_dir() && req.images.iter().all(|j| j.starts_with(&[0xff, 0xd8])));
        self.asked.lock().unwrap().push(Asked {
            prompt: req.prompt.to_string(),
            images: req.images.len(),
            model: req.model.map(str::to_string),
            effort: req.effort,
            fast: req.fast,
            system: req.system.to_string(),
            schema: req.schema.clone(),
        });
        let step = self.steps.lock().unwrap().pop_front();
        let text = match step {
            Some(Step::Reply(t)) => t,
            Some(Step::Fail(w)) => return Err(AgentError::failed(w)),
            Some(Step::FailPaid(w)) => {
                return Err(AgentError::Failed(Failure { used: paid(), ..Failure::new(w) }));
            }
            Some(Step::FailStatus(w, s)) => {
                return Err(AgentError::Failed(Failure { status: Some(s), ..Failure::new(w) }));
            }
            Some(Step::Timeout) => return Err(AgentError::Timeout(Default::default())),
            Some(Step::Hold) => {
                while !req.cancel.load(Ordering::Relaxed) {
                    std::thread::sleep(Duration::from_millis(5));
                }
                return Err(AgentError::Cancelled(Default::default()));
            }
            Some(Step::Until(_)) | None => {
                if let Some(Step::Until(open)) = &step {
                    while !open.load(Ordering::SeqCst) {
                        if req.cancel.load(Ordering::Relaxed) {
                            return Err(AgentError::Cancelled(Default::default()));
                        }
                        std::thread::sleep(Duration::from_millis(5));
                    }
                }
                let first = req.prompt.lines().next().unwrap().trim_start_matches("Classes: ");
                boxes_reply(req.images.len(), first.split(", ").next().unwrap())
            }
        };
        Ok(AgentReply {
            text,
            usage: LabelUsage {
                calls: 1,
                input_tokens: 1000,
                cached_input_tokens: 400,
                output_tokens: 50,
                cost_usd: Some(0.01),
            },
        })
    }
}

test_fns! {
    /// Extracts a required UTF-8 header value from `h`.
    pub fn hdr(h: &HeaderMap, name: HeaderName) -> &str => h.get(&name).unwrap_or_else(|| panic!("missing header {name}")).to_str().unwrap();
    /// Builds an HTTP request with an empty body.
    pub fn empty_req(method: &str, uri: &str) -> Request<Body> => req_h(method, uri, &[], Body::empty());
    /// Builds a `GET` request with an empty body.
    pub fn get_req(uri: &str) -> Request<Body> => empty_req("GET", uri);
    /// Builds a `GET` request with one header.
    pub fn get_h(uri: &str, k: HeaderName, v: &str) -> Request<Body> => req_h("GET", uri, &[(k, v)], Body::empty());
    fn json_req(method: &str, uri: &str, v: Value) -> Request<Body> => req_h(method, uri, &[(header::CONTENT_TYPE, "application/json")], v.to_string());
    /// Builds a JSON `POST` request.
    pub fn post_req(uri: &str, v: Value) -> Request<Body> => json_req("POST", uri, v);
    /// Builds an octet-stream `PUT` request.
    pub fn put_bytes_req(uri: &str, bytes: Vec<u8>) -> Request<Body> => req_h("PUT", uri, &[(header::CONTENT_TYPE, "application/octet-stream")], bytes);
    /// Reads and parses a JSON file from disk.
    pub fn read_json(path: &Path) -> Value => serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    /// Returns sorted entry names in `dir`.
    pub fn dir_names(dir: &Path) -> Vec<String> => read_dir_names(dir, std::fs::read_dir(dir).unwrap_or_else(|e| panic!("read_dir {}: {e}", dir.display())));
    /// Encodes a deterministic solid-color PNG of `(width, height)`.
    pub fn png_bytes(n: u8, width: u32, height: u32) -> Vec<u8> => folo_data::encode(&folo_data::Image::new(width, height, [n.wrapping_mul(37), 120, 255 - n]), folo_data::ImageFormat::Png).unwrap();
    /// Creates `dir` (and parents) with `images/` and `labels/` subdirectories.
    pub fn empty_yolo(dir: &Path) => { std::fs::create_dir_all(dir.join("images")).unwrap(); std::fs::create_dir_all(dir.join("labels")).unwrap(); };
    /// Merges JSON object fields from `extra` into `base`.
    pub fn merge(base: Value, extra: Value) -> Value => { let (mut base, mut extra) = (base, extra); base.as_object_mut().unwrap().extend(std::mem::take(extra.as_object_mut().unwrap())); base };
    /// Builds a synthetic detector model and saves it at `path`, creating parent directories.
    pub fn save_model_at(path: &Path, size: &str, classes: &[&str], imgsz: u32, seed: u64) => { if let Some(p) = path.parent() { std::fs::create_dir_all(p).unwrap(); } build_model(size, classes, imgsz, seed).save(path).unwrap(); };
    /// Generates a synthetic 64px YOLO PNG dataset in `dir`.
    pub fn write_shapes(dir: &Path, images: usize, seed: u64) => { folo_data::synthetic::write_yolo(&folo_data::synthetic::SyntheticConfig { images, imgsz: 64, seed, ..Default::default() }, dir, folo_data::ImageFormat::Png).unwrap(); };
}

/// Writes `(rel_path, bytes)` entries under `root`, creating parent directories automatically.
pub fn write_files(root: &Path, files: &[(&str, impl AsRef<[u8]>)]) {
    for (rel, data) in files {
        let p = root.join(rel);
        if let Some(d) = p.parent() {
            std::fs::create_dir_all(d).unwrap();
        }
        std::fs::write(p, data.as_ref()).unwrap();
    }
}

/// Loads JSON from `path`, applies `f`, and writes it back.
pub fn patch_json(path: &Path, f: impl FnOnce(&mut Value)) {
    let mut v = read_json(path);
    f(&mut v);
    std::fs::write(path, v.to_string()).unwrap();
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

pub fn multipart(
    uri: &str,
    fields: &[(&str, &str)],
    files: &[(&str, &str, Option<&str>, &[u8])],
) -> Request<Body> {
    let (b, mut body) = ("XfoloBoundary", Vec::new());
    for (k, v) in fields {
        body.extend_from_slice(
            format!("--{b}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n").as_bytes(),
        );
    }
    for (k, name, ct, data) in files {
        let ct = ct.map_or(String::new(), |c| format!("Content-Type: {c}\r\n"));
        body.extend_from_slice(
            format!("--{b}\r\nContent-Disposition: form-data; name=\"{k}\"; filename=\"{name}\"\r\n{ct}\r\n")
                .as_bytes(),
        );
        body.extend_from_slice(data);
        body.extend_from_slice(b"\r\n");
    }
    body.extend_from_slice(format!("--{b}--\r\n").as_bytes());
    req_h("POST", uri, &[(header::CONTENT_TYPE, &format!("multipart/form-data; boundary={b}"))], body)
}

/// Yield between fragments so the multipart parser can't drain the body in one poll.
pub async fn fragmented(req: Request<Body>) -> Request<Body> {
    let (parts, body) = req.into_parts();
    let bytes = body.collect().await.unwrap().to_bytes();
    let stream = futures_util::stream::unfold(bytes, |mut bytes| async move {
        if bytes.is_empty() {
            return None;
        }
        tokio::task::yield_now().await;
        let chunk = bytes.split_to(bytes.len().min(37));
        Some((Ok::<_, std::convert::Infallible>(chunk), bytes))
    });
    Request::from_parts(parts, Body::from_stream(stream))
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

    /// Reads the next SSE event and parses its `data:` payload as JSON.
    pub async fn next_json(&mut self, timeout: Duration) -> (String, Value) {
        let (n, d) = self.next_raw(timeout).await.expect("SSE event in time");
        (n, serde_json::from_str(&d).unwrap())
    }

    /// Reads up to `n` SSE events within `timeout`.
    pub async fn read_n(&mut self, n: usize, timeout: Duration) -> Vec<(String, String)> {
        let (deadline, mut out) = (tokio::time::Instant::now() + timeout, Vec::with_capacity(n));
        while out.len() < n
            && let Some(ev) = self.next_before(deadline).await
        {
            out.push(ev);
        }
        out
    }

    async fn next_before(&mut self, deadline: tokio::time::Instant) -> Option<(String, String)> {
        self.next_raw(deadline.saturating_duration_since(tokio::time::Instant::now())).await
    }

    async fn next_json_before(&mut self, deadline: tokio::time::Instant) -> (String, Value) {
        let (n, d) = self.next_before(deadline).await.expect("SSE event in time");
        (n, serde_json::from_str(&d).unwrap())
    }

    /// Consumes SSE events until `stop(event, data)` returns `true`.
    pub async fn until(&mut self, timeout: Duration, mut stop: impl FnMut(&str, &str) -> bool) {
        let deadline = tokio::time::Instant::now() + timeout;
        loop {
            let (n, d) = self.next_before(deadline).await.expect("expected SSE event before timeout");
            if stop(&n, &d) {
                return;
            }
        }
    }

    /// Consumes JSON SSE events until a `"status"` event matches one of `statuses`.
    pub async fn until_status(&mut self, timeout: Duration, statuses: &[&str]) -> Vec<(String, Value)> {
        let (deadline, mut seen) = (tokio::time::Instant::now() + timeout, Vec::new());
        loop {
            let ev = self.next_json_before(deadline).await;
            let done = ev.0 == "status" && statuses.contains(&ev.1["status"].as_str().unwrap());
            seen.push(ev);
            if done {
                return seen;
            }
        }
    }

    /// Consumes JSON SSE events until one named `event` arrives and returns its payload.
    pub async fn until_event(&mut self, timeout: Duration, event: &str) -> Value {
        let deadline = tokio::time::Instant::now() + timeout;
        loop {
            let (n, v) = self.next_json_before(deadline).await;
            if n == event {
                return v;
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

pub fn patch_folo_header(bytes: &[u8], f: impl FnOnce(&mut Value)) -> Vec<u8> {
    let n = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
    let mut header: Value = serde_json::from_slice(&bytes[8..8 + n]).unwrap();
    f(&mut header);
    let mut hb = serde_json::to_vec(&header).unwrap();
    while !hb.len().is_multiple_of(8) {
        hb.push(b' ');
    }
    [&(hb.len() as u64).to_le_bytes()[..], &hb, &bytes[8 + n..]].concat()
}

fn read_dir_names(dir: &Path, rd: std::fs::ReadDir) -> Vec<String> {
    let mut out: Vec<String> = rd
        .map(|e| {
            e.unwrap_or_else(|e| panic!("read_dir {}: {e}", dir.display()))
                .file_name()
                .to_string_lossy()
                .into_owned()
        })
        .collect();
    out.sort();
    out
}

pub fn dir_names_opt(dir: &Path) -> Vec<String> {
    match std::fs::read_dir(dir) {
        Ok(rd) => read_dir_names(dir, rd),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Vec::new(),
        Err(e) => panic!("read_dir {}: {e}", dir.display()),
    }
}

pub fn walk_files(dir: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    for entry in std::fs::read_dir(dir).unwrap_or_else(|e| panic!("read_dir {}: {e}", dir.display())) {
        let p = entry.unwrap_or_else(|e| panic!("read_dir entry {}: {e}", dir.display())).path();
        if p.is_dir() { out.extend(walk_files(&p)) } else { out.push(p) }
    }
    out
}

pub fn build_model(size: &str, classes: &[&str], imgsz: u32, seed: u64) -> folo_vision::FoloModel {
    let mut m = folo_vision::FoloModel::with_rng(
        folo_nn::io::ModelConfig::new(size, classes.len()).unwrap(),
        &mut folo_core::rng::Rng::seed(seed),
    )
    .unwrap();
    m.set_classes(classes.iter().map(|c| (*c).to_string()).collect()).unwrap();
    m.set_imgsz(imgsz);
    m
}

/// Set predictable head weights so even an untrained model produces detections.
pub fn make_confident(m: &folo_vision::FoloModel) {
    for (p, t) in folo_nn::Module::named_parameters(m) {
        if p.contains(".cls.") && p.ends_with("out.bias") {
            folo_nn::init::constant_(&t, 0.0).unwrap();
        } else if p.contains(".cls.") && p.ends_with("out.weight") {
            let n: usize = t.dims().iter().product();
            let v: Vec<f32> = (0..n).map(|i| ((i * 7919 % 1009) as f32 / 1009.0 - 0.5) * 0.5).collect();
            folo_nn::init::copy_(&t, &folo_core::Tensor::from_vec(v, t.dims().to_vec()).unwrap()).unwrap();
        } else if p.contains(".box.") && p.ends_with("out.bias") {
            let n = t.dims()[0];
            let v: Vec<f32> = (0..n).map(|k| if k % (n / 4) == 1 { 8.0 } else { 0.0 }).collect();
            folo_nn::init::copy_(&t, &folo_core::Tensor::from_vec(v, [n]).unwrap()).unwrap();
        }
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
    let m = build_model("n", classes, imgsz, seed);
    if confident {
        make_confident(&m);
    }
    let path = home.join("models").join(format!("{name}.folo"));
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    m.save(&path).unwrap();
    path
}

pub fn tar_files(entries: &[(&str, &[u8])]) -> Vec<u8> {
    let mut b = tar::Builder::new(Vec::new());
    for &(name, data) in entries {
        let mut h = tar::Header::new_gnu();
        h.set_size(data.len() as u64);
        h.set_mode(0o644);
        b.append_data(&mut h, name, data).unwrap();
    }
    b.into_inner().unwrap()
}

/// Removes a dangling junction / symlink on drop even if a test panics before explicit cleanup.
pub struct DanglingLinkGuard(PathBuf);

impl Drop for DanglingLinkGuard {
    fn drop(&mut self) {
        #[cfg(windows)]
        let _ = std::fs::remove_dir(&self.0);
        #[cfg(unix)]
        let _ = std::fs::remove_file(&self.0);
    }
}

pub fn create_dangling_link(link: &Path, target: &Path) -> DanglingLinkGuard {
    let guard = DanglingLinkGuard(link.to_path_buf());
    #[cfg(windows)]
    {
        std::fs::create_dir_all(target).unwrap();
        let win = |p: &Path| p.to_string_lossy().replace('/', "\\");
        let mut cmd = std::process::Command::new("cmd");
        cmd.args(["/d", "/c", "mklink", "/j"])
            .arg(win(link))
            .arg(win(target))
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null());
        let mut child = folo_test_support::ChildGuard::new(cmd.spawn().expect("spawn mklink /j"));
        let status = wait_sync("mklink /j", Duration::from_secs(15), || child.try_wait().unwrap());
        assert!(status.success(), "mklink /j failed with {status}");
        std::fs::remove_dir(target).unwrap();
    }
    #[cfg(unix)]
    std::os::unix::fs::symlink(target, link).unwrap();
    guard
}
