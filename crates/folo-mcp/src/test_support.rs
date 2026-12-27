//! Loopback servers, scripted HTTP mocks, server builders, call wrappers, and seeded fixtures shared by the
//! store, proxy, confinement, and tool unit tests.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use base64::Engine as _;
use folo_server::{RealStore, Store};
use http::StatusCode;
use rmcp::model::ContentBlock;
use serde_json::{Map, Value, json};

use crate::Options;
use crate::errors::Error;
use crate::proxy::HttpStore;
use crate::server::FoloMcp;
use crate::tools::{Output, Progress, find};

/// One connection per request. Keep the body binary for multipart and forwarding tests.
pub(crate) struct Request {
    pub head: String,
    pub body: Vec<u8>,
}

impl Request {
    fn read(stream: &mut TcpStream) -> std::io::Result<Self> {
        let mut reader = BufReader::new(stream);
        let mut head = String::new();
        let mut length = 0;
        loop {
            let start = head.len();
            if reader.read_line(&mut head)? == 0 {
                return Err(std::io::ErrorKind::UnexpectedEof.into());
            }
            let line = &head[start..];
            if matches!(line, "\r\n" | "\n") {
                break;
            }
            if let Some((key, value)) = line.split_once(':')
                && key.trim().eq_ignore_ascii_case("content-length")
            {
                length = value.trim().parse().unwrap();
            }
        }
        let mut body = vec![0; length];
        reader.read_exact(&mut body)?;
        Ok(Self { head, body })
    }

    pub fn line(&self) -> &str {
        self.head.lines().next().unwrap().trim()
    }
}

pub(crate) fn send_json(stream: &mut TcpStream, status: &str, body: &str) {
    let _ = write!(
        stream,
        "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
}

/// A handler returns false after its last scripted response. Drop wakes accept and joins the worker.
pub(crate) struct TestHttp {
    pub url: String,
    addr: SocketAddr,
    stop: Arc<AtomicBool>,
    worker: Option<std::thread::JoinHandle<()>>,
}

impl TestHttp {
    pub fn serve(
        timeout: Option<Duration>,
        mut handle: impl FnMut(&mut TcpStream, Request, &AtomicBool) -> bool + Send + 'static,
    ) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let stop = Arc::new(AtomicBool::new(false));
        let done = stop.clone();
        let worker = std::thread::spawn(move || {
            for mut stream in listener.incoming().flatten() {
                if done.load(Ordering::SeqCst) {
                    break;
                }
                if timeout.is_some() {
                    stream.set_read_timeout(timeout).unwrap();
                    stream.set_write_timeout(timeout).unwrap();
                }
                let Ok(request) = Request::read(&mut stream) else { continue };
                if !handle(&mut stream, request, &done) {
                    done.store(true, Ordering::SeqCst);
                    break;
                }
            }
        });
        Self { url: format!("http://{addr}"), addr, stop, worker: Some(worker) }
    }

    pub fn cancel(&self) {
        if !self.stop.swap(true, Ordering::SeqCst) {
            let _ = TcpStream::connect_timeout(&self.addr, Duration::from_millis(200));
        }
    }

    pub fn finish(mut self) {
        self.cancel();
        self.worker.take().unwrap().join().unwrap();
    }
}

impl Drop for TestHttp {
    fn drop(&mut self) {
        if let Some(worker) = self.worker.take() {
            self.cancel();
            let result = worker.join();
            if !std::thread::panicking() {
                result.unwrap();
            }
        }
    }
}

/// An HTTP status, headers and body to send to the client under test.
pub(crate) struct Reply {
    pub status: &'static str,
    pub headers: Vec<String>,
    pub body: Vec<u8>,
}

impl Reply {
    /// Return a successful JSON response.
    pub fn ok(body: impl Into<String>) -> Self {
        Self::json("200 OK", body)
    }

    /// Build a JSON response with the supplied HTTP status.
    pub fn json(status: &'static str, body: impl Into<String>) -> Self {
        Self {
            status,
            headers: vec!["Content-Type: application/json".into()],
            body: body.into().into_bytes(),
        }
    }

    /// Include an additional response header.
    pub fn header(mut self, h: impl Into<String>) -> Self {
        self.headers.push(h.into());
        self
    }
}

/// A loopback API fixture that records requests for assertions.
pub(crate) struct MockApi {
    pub server: TestHttp,
    log: Arc<Mutex<Vec<String>>>,
}

impl MockApi {
    /// Serve JSON responses selected by request and index.
    pub fn start(h: impl Fn(&str, usize) -> (&'static str, String) + Send + 'static) -> Self {
        Self::raw(move |req, _, idx| {
            let (st, body) = h(req, idx);
            Reply::json(st, body)
        })
    }

    /// Serve custom responses using the incoming request, body and request index.
    pub fn raw(h: impl Fn(&str, &str, usize) -> Reply + Send + 'static) -> Self {
        let log = Arc::new(Mutex::new(Vec::new()));
        let recorded = log.clone();
        let mut idx = 0;
        let server = TestHttp::serve(None, move |s, req, _| {
            let mut parts = req.line().split_whitespace();
            let route = format!("{} {}", parts.next().unwrap(), parts.next().unwrap());
            recorded.lock().unwrap().push(route.clone());
            let reply = h(&route, &String::from_utf8_lossy(&req.body), idx);
            idx += 1;
            let mut head = format!("HTTP/1.1 {}\r\n", reply.status);
            for hdr in &reply.headers {
                head.push_str(&format!("{hdr}\r\n"));
            }
            head.push_str(&format!("Content-Length: {}\r\nConnection: close\r\n\r\n", reply.body.len()));
            let _ = (s.write_all(head.as_bytes()), s.write_all(&reply.body), s.flush());
            true
        });
        Self { server, log }
    }

    /// Snapshot the requests in arrival order.
    pub fn requests(&self) -> Vec<String> {
        self.log.lock().unwrap().clone()
    }
}

/// TCP listener that counts accepted connections and drops them immediately (verifies upfront validation).
pub(crate) struct CountingListener {
    pub url: String,
    hits: Arc<AtomicUsize>,
    task: tokio::task::JoinHandle<()>,
}

impl CountingListener {
    /// Start counting incoming loopback connections.
    pub async fn start() -> Self {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let hits = Arc::new(AtomicUsize::new(0));
        let hits_bg = Arc::clone(&hits);
        let task = tokio::spawn(async move {
            while let Ok((stream, _)) = listener.accept().await {
                hits_bg.fetch_add(1, Ordering::SeqCst);
                drop(stream);
            }
        });
        Self { url, hits, task }
    }

    /// Return the number of incoming connections.
    pub fn hits(&self) -> usize {
        self.hits.load(Ordering::SeqCst)
    }

    /// Stop the accept loop and join its task.
    pub async fn stop(self) {
        self.task.abort();
        let _ = self.task.await;
    }
}

/// Strict one-shot script. Keep the complete wire requests for legacy payload checks.
pub(crate) struct CannedHttp {
    pub url: String,
    server: TestHttp,
    expected: usize,
    requests: Arc<Mutex<Vec<String>>>,
}

impl CannedHttp {
    /// Join the server and return the recorded requests.
    #[track_caller]
    pub fn finish(self) -> Vec<String> {
        self.server.finish();
        let reqs = Arc::try_unwrap(self.requests).unwrap().into_inner().unwrap();
        assert_eq!(
            reqs.len(),
            self.expected,
            "expected {} request(s), got {}: {reqs:?}",
            self.expected,
            reqs.len()
        );
        reqs
    }
}

/// Serve a fixed sequence of HTTP responses in order.
pub(crate) fn spawn_canned_http(responses: Vec<(&'static str, String)>) -> CannedHttp {
    let expected = responses.len();
    let mut script = responses.into_iter();
    let requests = Arc::new(Mutex::new(Vec::with_capacity(expected)));
    let log = requests.clone();
    let server = TestHttp::serve(Some(Duration::from_secs(5)), move |stream, mut req, _| {
        let (status, body) = script.next().expect("unexpected request");
        req.head.push_str(&String::from_utf8_lossy(&req.body));
        log.lock().unwrap().push(req.head);
        send_json(stream, status, &body);
        script.len() != 0
    });
    CannedHttp { url: server.url.clone(), server, expected, requests }
}

/// Loopback `folo_server::Server` for proxy-mode tests.
pub(crate) struct LoopbackServer {
    pub url: String,
    stop: Option<tokio::sync::oneshot::Sender<()>>,
    task: Option<tokio::task::JoinHandle<std::io::Result<()>>>,
}

impl LoopbackServer {
    pub async fn start(store: Arc<dyn Store>) -> Self {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let (stop, stopped) = tokio::sync::oneshot::channel::<()>();
        let task =
            tokio::spawn(folo_server::Server::new(store, Default::default()).serve(listener, async move {
                let _ = stopped.await;
            }));
        Self { url, stop: Some(stop), task: Some(task) }
    }

    pub async fn shutdown(mut self) {
        if let Some(tx) = self.stop.take() {
            let _ = tx.send(());
        }
        if let Some(task) = self.task.take() {
            task.await.unwrap().unwrap();
        }
    }
}

impl Drop for LoopbackServer {
    fn drop(&mut self) {
        if let Some(tx) = self.stop.take() {
            let _ = tx.send(());
        }
    }
}

pub(crate) struct Defer<F: FnOnce()>(pub Option<F>);
impl<F: FnOnce()> Drop for Defer<F> {
    fn drop(&mut self) {
        if let Some(f) = self.0.take() {
            f();
        }
    }
}

/// Run a blocking test call and release its resources if it exceeds the timeout.
#[track_caller]
pub(crate) fn bounded<T: Send>(call: impl FnOnce() -> T + Send, release: impl FnOnce()) -> T {
    std::thread::scope(|scope| {
        let mut rel = Defer(Some(release));
        let (tx, rx) = std::sync::mpsc::channel();
        scope.spawn(move || {
            let _ = tx.send(call());
        });
        match rx.recv_timeout(Duration::from_secs(60)) {
            Ok(r) => {
                rel.0.take();
                r
            }
            Err(e) => {
                if let Some(f) = rel.0.take() {
                    f();
                }
                panic!("bounded call failed: {e:?}");
            }
        }
    })
}

/// Build a single-threaded Tokio runtime for a synchronous test.
pub(crate) fn test_rt() -> tokio::runtime::Runtime {
    tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap()
}

/// Build test server options rooted at the supplied directory.
pub(crate) fn opts(dir: &Path, confine: bool) -> Options {
    Options {
        data_dir: dir.to_path_buf(),
        read_only: false,
        confine,
        device: "cpu".into(),
        published_weights: None,
    }
}

/// Create an MCP server and retain its mock store for fixture setup and assertions.
pub(crate) fn with_mock_store(options: Options) -> (Arc<folo_server::MockStore>, FoloMcp) {
    let store = Arc::new(folo_server::MockStore::new());
    let mcp = FoloMcp::new(store.clone(), None, options);
    (store, mcp)
}

/// Create a writable mock MCP server for a test directory.
pub(crate) fn mock_mcp(dir: &Path, confine: bool) -> FoloMcp {
    with_mock_store(opts(dir, confine)).1
}

/// Create a read-only MCP server alongside its mock store.
pub(crate) fn read_only_mock(dir: &Path, confine: bool) -> (Arc<folo_server::MockStore>, FoloMcp) {
    with_mock_store(Options { read_only: true, ..opts(dir, confine) })
}

/// Expose a real store through the test MCP server.
pub(crate) fn real_mcp(store: &Arc<RealStore>, dir: &Path, confine: bool) -> FoloMcp {
    FoloMcp::new(store.clone(), None, opts(dir, confine))
}

/// Proxy tool calls to the test HTTP endpoint.
pub(crate) fn proxy_mcp(url: &str, dir: &Path, confine: bool) -> FoloMcp {
    proxy_mcp_with(Arc::new(HttpStore::new(url, None)), dir, confine)
}

/// Create the MCP server around an existing HTTP store.
pub(crate) fn proxy_mcp_with(http: Arc<HttpStore>, dir: &Path, confine: bool) -> FoloMcp {
    FoloMcp::new(http.clone(), Some(http), opts(dir, confine))
}

/// Create a proxy with explicit advertised server features.
pub(crate) fn proxy_mcp_features(url: &str, dir: &Path, confine: bool, features: &[&str]) -> FoloMcp {
    let feats = features.iter().map(|s| (*s).to_string()).collect();
    proxy_mcp_with(Arc::new(HttpStore::new(url, None).assume_features(feats)), dir, confine)
}

/// Take ownership of the fields of a JSON object.
pub(crate) fn obj(v: Value) -> Map<String, Value> {
    let Value::Object(fields) = v else { panic!("expected a JSON object") };
    fields
}

/// Merge fixture fields into a JSON object, replacing any matching keys.
pub(crate) fn json_merge(mut base: Value, extra: Value) -> Value {
    base.as_object_mut().unwrap().extend(obj(extra));
    base
}

/// Invoke a registered tool without progress notifications.
pub(crate) async fn call_raw(s: &FoloMcp, tool: &str, args: Value) -> Result<Output, Error> {
    s.inner.call(find(tool).unwrap(), obj(args), &mut Progress::none()).await
}

/// Require a successful tool call and return its structured result.
pub(crate) async fn call_ok(s: &FoloMcp, tool: &str, args: Value) -> Value {
    call_raw(s, tool, args)
        .await
        .unwrap_or_else(|e| panic!("{tool}: {} {}", e.body.code, e.body.message))
        .value
}

/// Require a failed tool call and return its error.
pub(crate) async fn call_err(s: &FoloMcp, tool: &str, args: Value) -> Error {
    call_raw(s, tool, args).await.err().unwrap_or_else(|| panic!("{tool} should fail"))
}

/// Return the error code from a rejected tool call.
pub(crate) async fn call_code(s: &FoloMcp, tool: &str, args: Value) -> String {
    call_err(s, tool, args).await.body.code
}

/// Assert that a tool call fails with the expected error code.
pub(crate) async fn expect_code(s: &FoloMcp, tool: &str, args: Value, want: &str) {
    let error = call_err(s, tool, args).await;
    assert_eq!(error.body.code, want, "{tool}: {}", error.body.message);
}

/// Check error codes across tools and argument combinations.
pub(crate) async fn expect_codes(s: &FoloMcp, cases: &[(&str, Value, &str)]) {
    for (tool, args, want) in cases {
        expect_code(s, tool, args.clone(), want).await;
    }
}

/// Check that every argument set for a tool fails with the same code.
pub(crate) async fn expect_tool_code(s: &FoloMcp, tool: &str, cases: &[Value], want: &str) {
    for args in cases {
        expect_code(s, tool, args.clone(), want).await;
    }
}

/// Read a required string field from a JSON fixture.
#[track_caller]
pub(crate) fn str_field(v: &Value, key: &str) -> String {
    v[key].as_str().unwrap().to_string()
}

/// Checks just the named fields, comparing each value exactly (including arrays and nulls).
#[track_caller]
pub(crate) fn assert_fields(actual: &Value, expected: Value) {
    for (key, value) in expected.as_object().unwrap() {
        assert_eq!(actual.get(key), Some(value), "field {key} in {actual}");
    }
}

/// Check both the HTTP status and stable API error code.
#[track_caller]
pub(crate) fn assert_err(e: &Error, status: StatusCode, code: &str) {
    assert_eq!((e.status, e.body.code.as_str()), (status, code));
}

/// Check the response for an unsupported operation.
#[track_caller]
pub(crate) fn assert_not_impl(e: &Error) {
    assert_err(e, StatusCode::NOT_IMPLEMENTED, "not_implemented");
}

/// Check that every unsupported operation returns the standard error.
#[track_caller]
pub(crate) fn assert_all_not_impl(errs: impl IntoIterator<Item = Error>) {
    for e in errs {
        assert_not_impl(&e);
    }
}

/// Build the body of a mock API error.
pub(crate) fn canned_err(code: &str, msg: &str) -> String {
    format!(r#"{{"error":{{"code":"{code}","message":"{msg}","hint":null}}}}"#)
}

/// Pair a mock error body with its HTTP status.
pub(crate) fn api_err(status: &'static str, code: &str, msg: &str) -> (&'static str, String) {
    (status, canned_err(code, msg))
}

/// Require the error hint to contain each requested fragment.
#[track_caller]
pub(crate) fn assert_hint(e: &Error, needles: &[&str]) {
    let h = e.body.hint.as_deref().unwrap_or_default();
    for n in needles {
        assert!(h.contains(n), "missing {n:?} in {e:?}");
    }
}

/// Check the count and format of returned PNG image blocks.
#[track_caller]
pub(crate) fn assert_png_blocks(links: &[ContentBlock], want: usize) {
    let imgs: Vec<Value> =
        links.iter().map(|b| serde_json::to_value(b).unwrap()).filter(|v| v["type"] == "image").collect();
    assert_eq!(imgs.len(), want);
    for img in imgs {
        assert_eq!(img["mimeType"], "image/png");
        let bytes = base64::engine::general_purpose::STANDARD.decode(img["data"].as_str().unwrap()).unwrap();
        assert!(bytes.starts_with(b"\x89PNG\r\n\x1a\n"));
    }
}

/// Validate a tool result against the published output schema.
#[track_caller]
pub(crate) fn validate_output_schema(tool: &str, value: &Value) {
    let schema = Value::Object(find(tool).unwrap().output_schema().as_ref().clone());
    let validator = jsonschema::validator_for(&schema).unwrap();
    if let Err(e) = validator.validate(value) {
        panic!("{tool} output failed schema validation: {e}\n{value}");
    }
}

/// Write a binary fixture, creating parent directories as needed.
pub(crate) fn write_file(path: &Path, data: &[u8]) {
    if let Some(p) = path.parent() {
        std::fs::create_dir_all(p).unwrap();
    }
    std::fs::write(path, data).unwrap();
}

/// Write a solid RGB image fixture.
pub(crate) fn write_rgb(path: &Path, w: u32, h: u32, rgb: [u8; 3]) {
    if let Some(p) = path.parent() {
        std::fs::create_dir_all(p).unwrap();
    }
    image::RgbImage::from_pixel(w, h, image::Rgb(rgb)).save(path).unwrap();
}

/// Encode a solid RGB fixture as PNG.
pub(crate) fn png_bytes(w: u32, h: u32, rgb: [u8; 3]) -> Vec<u8> {
    folo_data::encode(&folo_data::Image::new(w, h, rgb), folo_data::ImageFormat::Png).unwrap()
}

/// Describe a mock health response with the given feature flags.
pub(crate) fn health_json(mock: bool, features: &[&str]) -> String {
    json!({ "status": "ok", "version": "0.1.0", "mock": mock, "features": features }).to_string()
}

/// Describe test CPU capabilities and advertised features.
pub(crate) fn system_json(features: &[&str]) -> String {
    json!({
        "cpu": { "name": "test", "threads": 4, "util": 0.1 },
        "memory": { "used_bytes": 512, "total_bytes": 1024 },
        "gpus": [], "data_dir": null, "features": features, "capabilities": null, "gpu_pool": null
    })
    .to_string()
}

/// Build a run response with an optional extra field.
pub(crate) fn run_json(id: &str, status: &str, config: Value, extra: Option<(&str, Value)>) -> String {
    let mut v = json!({
        "id": id, "name": "r", "status": status, "config": config, "created": "2026-11-27T00:00:00Z",
        "started": null, "finished": null, "epoch": 0, "epochs": 10, "step": 0, "steps_per_epoch": 0,
        "eta_s": null, "best": null, "device": "cpu", "model_id": null, "error": null
    });
    if let Some((k, val)) = extra {
        v[k] = val;
    }
    v.to_string()
}

/// Build a model record with optional architecture metadata.
pub(crate) fn model_json(id: &str, arch: &str, arch_name: Option<&str>, bytes: usize) -> Value {
    let mut v = json!({
        "id": id, "name": id, "arch": arch, "imgsz": 64, "classes": ["circle"], "params": 1000,
        "flops_g": 1.0, "bytes": bytes, "created": "2026-11-27T00:00:00Z", "run_id": null, "metrics": null,
        "head": "o2m"
    });
    if let Some(name) = arch_name {
        v["arch_name"] = json!(name);
    }
    v
}

/// Build a dataset response for the requested identifier.
pub(crate) fn dataset_json(id: &str) -> String {
    json!({
        "id": id, "name": "t", "path": "/tmp/t", "format": "yolo", "classes": ["c"],
        "splits": { "train": 4, "val": 2, "test": 0 }, "total_images": 6, "total_boxes": 6,
        "size_bytes": 100, "created": "2026-11-27T00:00:00Z"
    })
    .to_string()
}

/// Open a test store and register a synthetic shapes dataset.
pub(crate) fn shapes_store(home: &Path) -> (Arc<RealStore>, String) {
    let store = Arc::new(RealStore::open(home.to_path_buf()).device("cpu"));
    let ds = synth_dataset(&store, "shapes", 20, &["circle", "square"], 3);
    (store, ds.id)
}

/// Prepare an open benchmark entry with supplied predictions.
pub(crate) fn open_entry(
    name: &str,
    predictions: Vec<folo_api::BenchPrediction>,
) -> folo_api::StartBenchEntry {
    folo_api::StartBenchEntry {
        contestant: folo_api::BenchContestantSpec::External { scored: true, open: true, predictions },
        name: Some(name.into()),
        max_images: None,
        conditions: None,
    }
}

/// Register a deterministic synthetic dataset in the test store.
pub(crate) fn synth_dataset(
    store: &RealStore,
    name: &str,
    images: u64,
    classes: &[&str],
    seed: u64,
) -> folo_api::Dataset {
    store
        .create_synthetic(folo_api::SyntheticDataset {
            name: name.into(),
            images,
            classes: classes.iter().map(|c| (*c).into()).collect(),
            imgsz: 64,
            seed,
        })
        .unwrap()
}
