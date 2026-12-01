//! Unit tests of the tools and shared test helpers (`harness`) used across `src/tools/*_tests.rs`.

use super::*;
use folo_api::{IssuePage, IssueSeverity, LogLevel, LogLine};
use folo_server::store::IssueQuery;

use super::arguments::unknown_argument;
use super::datasets::list_issues_compat;
use super::models::decode_image_base64;
use super::results::{MAX_RESULT_BYTES, MAX_SUMMARY_CHARS, cursor_at, json_len, out, page_of};
use super::runs::{MAX_WARNINGS, config_diff, log_warnings};
use harness::*;

/// Shared test helpers for MCP tool unit tests (server builders, loopback proxy, fake HTTP, call wrappers).
pub(super) mod harness {
    use std::path::Path;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    use folo_server::Store;
    use serde_json::Value;

    use crate::Options;
    use crate::errors::Error;
    use crate::proxy::HttpStore;
    use crate::server::FoloMcp;
    use crate::tools::results::Output;
    use crate::tools::{Progress, find};

    pub(in crate::tools) fn opts(dir: &Path, confine: bool) -> Options {
        Options {
            data_dir: dir.to_path_buf(),
            read_only: false,
            confine,
            device: "cpu".into(),
            published_weights: None,
        }
    }

    pub(in crate::tools) fn mock_mcp(dir: &Path, confine: bool) -> FoloMcp {
        FoloMcp::new(Arc::new(folo_server::MockStore::new()), None, opts(dir, confine))
    }

    pub(in crate::tools) fn real_mcp(
        store: &Arc<folo_server::RealStore>,
        dir: &Path,
        confine: bool,
    ) -> FoloMcp {
        FoloMcp::new(store.clone(), None, opts(dir, confine))
    }

    pub(in crate::tools) fn proxy_mcp(url: &str, dir: &Path, confine: bool) -> FoloMcp {
        proxy_mcp_with(Arc::new(HttpStore::new(url, None)), dir, confine)
    }

    pub(in crate::tools) fn proxy_mcp_with(http: Arc<HttpStore>, dir: &Path, confine: bool) -> FoloMcp {
        FoloMcp::new(http.clone(), Some(http), opts(dir, confine))
    }

    pub(in crate::tools) fn proxy_mcp_features(
        url: &str,
        dir: &Path,
        confine: bool,
        features: &[&str],
    ) -> FoloMcp {
        let feats = features.iter().map(|s| (*s).to_string()).collect();
        proxy_mcp_with(Arc::new(HttpStore::new(url, None).assume_features(feats)), dir, confine)
    }

    pub(in crate::tools) fn synth_dataset(
        store: &folo_server::RealStore,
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

    pub(in crate::tools) fn json_merge(mut base: Value, extra: Value) -> Value {
        base.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
        base
    }

    pub(in crate::tools) async fn call_raw(s: &FoloMcp, tool: &str, args: Value) -> Result<Output, Error> {
        let args = args.as_object().unwrap().clone();
        s.inner.call(find(tool).unwrap(), args, &mut Progress::none()).await
    }

    pub(in crate::tools) async fn call_ok(s: &FoloMcp, tool: &str, args: Value) -> Value {
        call_raw(s, tool, args)
            .await
            .unwrap_or_else(|e| panic!("{tool}: {} {}", e.body.code, e.body.message))
            .value
    }

    pub(in crate::tools) async fn call_err(s: &FoloMcp, tool: &str, args: Value) -> Error {
        call_raw(s, tool, args).await.err().unwrap_or_else(|| panic!("{tool} should fail"))
    }

    pub(in crate::tools) async fn call_code(s: &FoloMcp, tool: &str, args: Value) -> String {
        call_err(s, tool, args).await.body.code
    }

    /// Loopback `folo_server::Server` for proxy-mode tests.
    pub(in crate::tools) struct LoopbackServer {
        pub url: String,
        stop: Option<tokio::sync::oneshot::Sender<()>>,
        task: Option<tokio::task::JoinHandle<std::io::Result<()>>>,
    }

    impl LoopbackServer {
        pub async fn start(store: Arc<dyn Store>) -> Self {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let url = format!("http://{}", listener.local_addr().unwrap());
            let (stop, stopped) = tokio::sync::oneshot::channel::<()>();
            let srv = folo_server::Server::new(store, Default::default());
            let task = tokio::spawn(srv.serve(listener, async move {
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

    /// TCP listener that counts accepted connections and drops them immediately (verifies upfront validation).
    pub(in crate::tools) struct CountingListener {
        pub url: String,
        hits: Arc<AtomicUsize>,
        task: tokio::task::JoinHandle<()>,
    }

    impl CountingListener {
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

        pub fn hits(&self) -> usize {
            self.hits.load(Ordering::SeqCst)
        }

        pub async fn stop(self) {
            self.task.abort();
            let _ = self.task.await;
        }
    }

    /// Cancellable one-shot HTTP server serving sequential `(status, json_body)` responses on a background thread.
    pub(in crate::tools) struct CannedHttp {
        pub url: String,
        addr: std::net::SocketAddr,
        expected: usize,
        stop: Arc<AtomicBool>,
        served: Arc<AtomicUsize>,
        handle: Option<std::thread::JoinHandle<Vec<String>>>,
    }

    impl CannedHttp {
        fn cancel_and_join(&mut self) -> Option<std::thread::Result<Vec<String>>> {
            let handle = self.handle.take()?;
            self.stop.store(true, Ordering::SeqCst);
            if self.served.load(Ordering::SeqCst) < self.expected {
                let _ =
                    std::net::TcpStream::connect_timeout(&self.addr, std::time::Duration::from_millis(200));
            }
            Some(handle.join())
        }

        /// Stops the listener without waiting for unconsumed responses and returns requests received so far.
        pub fn stop(mut self) -> Vec<String> {
            self.cancel_and_join().expect("CannedHttp handle missing").unwrap()
        }

        /// Stops the listener and asserts that every canned response was consumed before returning the requests.
        pub fn finish(self) -> Vec<String> {
            let expected = self.expected;
            let reqs = self.stop();
            assert_eq!(
                reqs.len(),
                expected,
                "canned HTTP server expected {expected} request(s), got {}: {reqs:?}",
                reqs.len()
            );
            reqs
        }
    }

    impl Drop for CannedHttp {
        fn drop(&mut self) {
            let _ = self.cancel_and_join();
        }
    }

    /// Spawns a cancellable one-shot HTTP server serving sequential `(status, json_body)` responses.
    pub(in crate::tools) fn spawn_canned_http(responses: Vec<(&'static str, String)>) -> CannedHttp {
        use std::io::{BufRead, Read, Write};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let url = format!("http://{addr}");
        let expected = responses.len();
        let stop = Arc::new(AtomicBool::new(false));
        let served = Arc::new(AtomicUsize::new(0));
        let (stop_bg, served_bg) = (Arc::clone(&stop), Arc::clone(&served));
        let handle = std::thread::spawn(move || {
            let mut requests = Vec::with_capacity(responses.len());
            for (status, body) in responses {
                if stop_bg.load(Ordering::SeqCst) {
                    break;
                }
                let Ok((mut stream, _)) = listener.accept() else {
                    break;
                };
                if stop_bg.load(Ordering::SeqCst) {
                    break;
                }
                let timeout = Some(std::time::Duration::from_secs(5));
                let _ = stream.set_read_timeout(timeout);
                let _ = stream.set_write_timeout(timeout);
                let mut reader = std::io::BufReader::new(stream.try_clone().unwrap());
                let (mut raw, mut content_len) = (String::new(), 0usize);
                loop {
                    let mut line = String::new();
                    if reader.read_line(&mut line).unwrap_or(0) == 0 {
                        break;
                    }
                    if let Some((k, v)) = line.split_once(':')
                        && k.trim().eq_ignore_ascii_case("content-length")
                    {
                        content_len = v.trim().parse().unwrap_or(0);
                    }
                    raw.push_str(&line);
                    if line == "\r\n" || line == "\n" {
                        break;
                    }
                }
                if content_len > 0 {
                    let mut req_body = vec![0u8; content_len];
                    let _ = reader.read_exact(&mut req_body);
                    raw.push_str(&String::from_utf8_lossy(&req_body));
                }
                requests.push(raw);
                served_bg.fetch_add(1, Ordering::SeqCst);
                let _ = write!(
                    stream,
                    "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
            }
            requests
        });
        CannedHttp { url, addr, expected, stop, served, handle: Some(handle) }
    }

    pub(in crate::tools) fn write_rgb(path: &Path, w: u32, h: u32, rgb: [u8; 3]) {
        image::RgbImage::from_pixel(w, h, image::Rgb(rgb)).save(path).unwrap();
    }

    pub(in crate::tools) fn png_bytes(w: u32, h: u32, rgb: [u8; 3]) -> Vec<u8> {
        folo_data::encode(&folo_data::Image::new(w, h, rgb), folo_data::ImageFormat::Png).unwrap()
    }
}

/// The tool count the docs state, and llms.txt's tool list, follow [`TOOLS`].
#[test]
fn docs_name_every_tool() {
    let repo = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let count = format!("{} tools", TOOLS.len());
    for doc in ["README.md", "docs/QUICKSTART.md", "docs/MCP.md", "llms.txt"] {
        assert!(std::fs::read_to_string(repo.join(doc)).unwrap().contains(&count), "{doc} missing {count}");
    }
    let llms = std::fs::read_to_string(repo.join("llms.txt")).unwrap();
    let list = llms.split_once(&count).unwrap().1.split_once("- **CLI:**").unwrap().0;
    for t in TOOLS {
        assert!(list.contains(t.name), "llms.txt leaves out {}", t.name);
    }
}

#[test]
fn an_oversized_base64_image_is_payload_too_large() {
    const MAX: u64 = 4;
    assert_eq!(decode_image_base64("AAAAAA==", MAX).unwrap().len(), 4);
    assert_eq!(decode_image_base64("  AAAAAA==\r\n", MAX).unwrap().len(), 4);
    for over in ["AAAAAAA=", "AAAAAAAA", " AAAAAAA= ", "AAAAAAAAAAAA"] {
        let e = decode_image_base64(over, MAX).unwrap_err();
        assert_eq!((e.status.as_u16(), e.body.code.as_str()), (413, "payload_too_large"), "{over}");
        assert_eq!(e.body.message, "image_base64 is larger than 64 MiB");
    }
    assert_eq!(decode_image_base64("not base64!", 64).unwrap_err().body.code, "invalid_arguments");
    assert_eq!(decode_image_base64(&"!".repeat(13), MAX).unwrap_err().body.code, "payload_too_large");
}

#[test]
fn run_status_lists_distinct_warnings() {
    let line = |level, m: &str| LogLine { t: String::new(), level, message: m.into() };
    let mut log = vec![
        line(LogLevel::Info, "folo-n on gpu:0 …"),
        line(LogLevel::Warn, "this run takes only 36 optimizer steps"),
        line(LogLevel::Warn, "this run takes only 36 optimizer steps"),
        line(LogLevel::Error, "run failed"),
    ];
    log.extend((0..10).map(|i| line(LogLevel::Warn, &format!("epoch 1 batch {i}: non-finite loss"))));
    let w = log_warnings(&log);
    assert_eq!(w.len(), MAX_WARNINGS);
    assert_eq!(
        (w[0].as_str(), w[1].as_str()),
        ("this run takes only 36 optimizer steps", "epoch 1 batch 0: non-finite loss")
    );
    assert!(log_warnings(&log[..1]).is_empty());
}

#[test]
fn unknown_arguments_are_rejected_with_a_suggestion() {
    let args = |v: Value| v.as_object().unwrap().clone();
    let schema = find("train").unwrap().input_schema();
    assert_eq!(schema.get("additionalProperties"), Some(&json!(false)));
    for ok in [
        json!({ "dataset_id": "ds_1", "epochs": 1, "lr0": 0.1, "augment": { "mosaic": 0.5 } }),
        json!({ "resume_run_id": "run_1" }),
    ] {
        assert!(unknown_argument("train", schema, &args(ok)).is_none());
    }
    let e = unknown_argument("train", schema, &args(json!({ "dataset_id": "d", "lr": 0.1 }))).unwrap();
    assert_eq!(
        (e.body.code.as_str(), e.body.message.as_str()),
        ("invalid_arguments", "unknown argument `lr`; did you mean `lr0`?")
    );
    assert!(e.body.hint.as_deref().unwrap().contains("dataset_id"));
    let e =
        unknown_argument("train", schema, &args(json!({ "dataset_id": "d", "model": "folo-s" }))).unwrap();
    assert!(e.body.message.contains("did you mean `arch`?"), "{}", e.body.message);
    let e =
        unknown_argument("train", schema, &args(json!({ "dataset_id": "d", "augment": { "mosiac": 0.5 } })))
            .unwrap();
    assert_eq!(e.body.message, "unknown argument `augment.mosiac`; did you mean `mosaic`?");
    for t in TOOLS {
        let s = t.input_schema();
        assert_eq!(s.get("additionalProperties"), Some(&json!(false)), "{}", t.name);
        assert!(unknown_argument(t.name, s, &args(json!({ "zzz_bogus": 1 }))).is_some(), "{}", t.name);
    }
}

#[test]
fn tool_schemas_are_memoized_and_names_are_unique() {
    let mut seen = std::collections::HashSet::new();
    for t in TOOLS {
        assert!(seen.insert(t.name), "duplicate tool name `{}`", t.name);
        let (in_a, out_a) = (t.input_schema(), t.output_schema());
        assert!(Arc::ptr_eq(in_a, t.input_schema()) && Arc::ptr_eq(out_a, t.output_schema()), "{}", t.name);
        let (a, b) = (t.tool(), t.tool());
        assert!(Arc::ptr_eq(&a.input_schema, in_a) && Arc::ptr_eq(&a.input_schema, &b.input_schema));
        let (oa, ob) = (a.output_schema.as_ref().unwrap(), b.output_schema.as_ref().unwrap());
        assert!(Arc::ptr_eq(oa, out_a) && Arc::ptr_eq(oa, ob), "{}", t.name);
    }
}

#[test]
fn issues_from_an_older_server_are_filtered_and_counted_here() {
    use folo_api::{DatasetIssue, IssueCounts};
    let issue = |kind: &str, severity| DatasetIssue {
        kind: kind.into(),
        severity,
        file: "f".into(),
        line: None,
        message: "m".into(),
        fix: None,
    };
    let mut all: Vec<DatasetIssue> = (0..60).map(|_| issue("empty_image", IssueSeverity::Info)).collect();
    all.push(issue("class_overflow", IssueSeverity::Error));
    let slice_page = |src: &[DatasetIssue], q: &IssueQuery| {
        let issues = src.iter().skip(q.offset as usize).take(q.limit as usize).cloned().collect();
        Ok(IssuePage { total: src.len() as u64, issues, counts: IssueCounts::default() })
    };
    let q = IssueQuery { severity: Some(IssueSeverity::Error), limit: 50, ..IssueQuery::default() };
    let page = list_issues_compat(|q| slice_page(&all, q), &q).unwrap();
    assert_eq!((page.total, page.issues.len(), page.issues[0].kind.as_str()), (1, 1, "class_overflow"));
    assert_eq!((page.counts.error, page.counts.info), (1, 60));
    assert_eq!(list_issues_compat(|q| Ok(q.page(all.iter())), &q).unwrap(), q.page(all.iter()));
    assert_eq!(list_issues_compat(|q| slice_page(&[], q), &q).unwrap().total, 0);
    let q = IssueQuery { kind: Some("clipped_box".into()), limit: 50, ..IssueQuery::default() };
    let page = list_issues_compat(
        |q| {
            let m: Vec<_> =
                all.iter().filter(|i| q.kind.as_ref().is_none_or(|k| *k == i.kind)).cloned().collect();
            slice_page(&m, q)
        },
        &q,
    )
    .unwrap();
    assert_eq!((page.total, page.counts.error, page.counts.info), (0, 1, 60));
}

#[test]
fn pages_fit_the_budget() {
    let items: Vec<String> = (0..500).map(|i| format!("{i:0>200}")).collect();
    let p = page_of(items, None, Some(200)).unwrap();
    assert!(p.items.len() < 200 && json_len(&p) <= MAX_RESULT_BYTES);
    assert_eq!(p.next_cursor, Some(cursor_at(p.items.len() as u64)));
    let items: Vec<u32> = (0..10).collect();
    let p = page_of(items.clone(), Some("o8"), Some(5)).unwrap();
    assert_eq!((p.items, p.next_cursor), (vec![8, 9], None));
    assert!(page_of(items.clone(), Some("bogus"), None).is_err());
    assert!(page_of(items, None, Some(201)).is_err());
}

#[test]
fn oversized_results_are_tool_errors() {
    assert_eq!(out(&vec!["z".repeat(1000); 40], "s").err().unwrap().body.code, "result_too_large");
    assert_eq!(
        out(&json!({ "a": 1 }), "w".repeat(1000)).unwrap().summary.chars().count(),
        MAX_SUMMARY_CHARS + 1
    );
    assert_eq!((short("héllo", 2).as_str(), short("hi", 2).as_str()), ("hé…", "hi"));
}

#[test]
fn diff_lists_differing_fields() {
    let a = json!({ "epochs": 10, "augment": { "mosaic": 1.0, "fliplr": 0.5 }, "name": "a" });
    let b = json!({ "epochs": 20, "augment": { "mosaic": 1.0, "fliplr": 0.0 }, "name": "b" });
    let d = config_diff(&[a, b]);
    assert_eq!(d.keys().collect::<Vec<_>>(), ["augment.fliplr", "epochs", "name"]);
    assert_eq!(d["epochs"], vec![json!(10), json!(20)]);
}

#[tokio::test]
async fn train_names_are_capped_as_the_server_caps_them() {
    use folo_server::store::{MAX_RUN_NAME_CHARS, Store};
    assert_eq!(
        find("train").unwrap().input_schema()["properties"]["name"]["maxLength"],
        json!(MAX_RUN_NAME_CHARS)
    );
    let home = folo_test_support::TestDir::new("mcp-train-name");
    let store = Arc::new(folo_server::MockStore::new());
    let ds = store.list_datasets().unwrap().remove(0).id;
    let server = crate::server::FoloMcp::new(store, None, opts(home.path(), false));
    let args = |n: usize| json!({ "dataset_id": ds, "name": "é".repeat(n), "epochs": 1 });
    let e = call_err(&server, "train", args(MAX_RUN_NAME_CHARS + 1)).await;
    assert_eq!(
        (e.body.code.as_str(), e.body.message.as_str()),
        ("invalid_arguments", "name must be at most 64 characters")
    );
    call_ok(&server, "train", args(MAX_RUN_NAME_CHARS)).await;
}

#[test]
fn tool_annotations_match_tool_semantics() {
    let (mut destructive, mut idempotent_mutating, mut open_world) = (Vec::new(), Vec::new(), Vec::new());
    for t in TOOLS {
        let ann = t.tool().annotations.expect("every tool carries annotations");
        assert_eq!(ann.read_only_hint, Some(!t.mutating), "{}", t.name);
        if !t.mutating {
            assert_eq!((ann.idempotent_hint, ann.destructive_hint), (Some(true), Some(false)), "{}", t.name);
        } else if ann.idempotent_hint == Some(true) {
            idempotent_mutating.push(t.name);
        }
        if ann.destructive_hint == Some(true) {
            destructive.push(t.name);
        }
        if ann.open_world_hint == Some(true) {
            open_world.push(t.name);
        }
    }
    assert_eq!(destructive, ["cloud_terminate", "delete_benchmark"]);
    assert_eq!(
        idempotent_mutating,
        ["register_dataset", "stop_run", "stop_labeling", "review_label_images", "stop_bench_entry"]
    );
    assert_eq!(
        open_world,
        ["cloud_connections", "cloud_offers", "cloud_instances", "cloud_terminate", "start_labeling"]
    );
}

#[test]
fn closest_match_and_closest_named_suggest_accurately() {
    use super::arguments::{MAX_SUGGEST_CHARS, closest_match, closest_named};

    for (needle, cands, want) in [
        ("api", &["API", "CLI", "MCP"][..], Some("API")),
        ("agent_cookbook", &["API", "AGENT_COOKBOOK"][..], Some("AGENT_COOKBOOK")),
        ("API", &["API", "CLI"][..], None),
        ("CLI", &["API", "MCP"][..], None),
        ("MPC", &["API", "MCP"][..], Some("MCP")),
        ("predcit", &["predict", "predict_batch", "train"][..], Some("predict")),
        ("empty_iamge", &folo_api::ISSUE_KINDS[..], Some("empty_image")),
        ("list_runss", &["list_runs", "list_models"][..], Some("list_runs")),
        ("ds_5a", &["ds_5a1e", "ds_7c2f"][..], Some("ds_5a1e")),
        ("pred", &["predict", "predict_batch", "train"][..], Some("predict")),
        ("ds_", &["ds_5a1e", "ds_7c2f"][..], None),
        ("list_", &["list_runs", "list_models", "list_datasets"][..], None),
        ("typo", &folo_api::ISSUE_KINDS[..], None),
        ("no_such_tool", &["train", "val", "predict"][..], None),
        ("", &["train"][..], None),
    ] {
        assert_eq!(closest_match(needle, cands), want, "{needle}");
    }
    assert_eq!(closest_match(&"a".repeat(MAX_SUGGEST_CHARS + 1), &["a", "aa"]), None);

    let items = vec![
        ("ds_5a1e".into(), "shapes".into()),
        ("ds_7c2f".into(), "traffic-cams".into()),
        ("ds_9001".into(), "dup".into()),
        ("ds_9002".into(), "dup".into()),
        ("ds_9003".into(), "dups".into()),
    ];
    for (needle, want) in [
        ("ds_5a1f", Some(("ds_5a1e", "shapes"))),
        ("shapes", Some(("ds_5a1e", "shapes"))),
        ("shapess", Some(("ds_5a1e", "shapes"))),
        ("dup", None),
        ("du", None),
        ("dupx", None),
    ] {
        assert_eq!(closest_named(needle, &items), want, "{needle}");
    }

    let reg = find("register_dataset").unwrap();
    let e =
        unknown_argument("register_dataset", reg.input_schema(), json!({ "PATH": "." }).as_object().unwrap())
            .unwrap();
    assert_eq!(e.body.message, "unknown argument `PATH`; did you mean `path`?");
}

#[tokio::test]
async fn not_found_tool_errors_and_issue_kinds_include_suggestions() {
    let home = folo_test_support::TestDir::new("mcp-suggest");
    let server = mock_mcp(home.path(), false);

    let e = call_err(&server, "get_dataset", json!({ "dataset_id": "ds_5a1f" })).await;
    assert_eq!(e.body.code, "dataset_not_found");
    let hint = e.body.hint.as_deref().unwrap();
    assert!(hint.contains("list_datasets") && hint.contains("did you mean `ds_5a1e`"), "{hint}");

    for (tool, args, code, want) in [
        ("get_dataset", json!({ "dataset_id": "shapes" }), "dataset_not_found", "did you mean `ds_5a1e`"),
        (
            "export",
            json!({ "model_id": "m_53d9", "format": "onnx" }),
            "model_not_found",
            "did you mean `m_53d1`",
        ),
        (
            "train",
            json!({ "dataset_id": "ds_5a1e", "arch": "folo-n", "weights": "m_53d9" }),
            "model_not_found",
            "did you mean `m_53d1`",
        ),
        ("run_status", json!({ "run_id": "run_2b20" }), "run_not_found", "did you mean `run_2b02`"),
        (
            "compare_runs",
            json!({ "run_ids": ["run_1a01", "run_2b20"] }),
            "run_not_found",
            "did you mean `run_2b02`",
        ),
    ] {
        let e = call_err(&server, tool, args).await;
        assert_eq!(e.body.code, code, "{tool}");
        assert!(e.body.hint.as_deref().unwrap().contains(want), "{tool}: {:?}", e.body.hint);
    }

    for first in [String::new(), "x".repeat(200)] {
        let e = call_err(&server, "compare_runs", json!({ "run_ids": [first, "run_2b20"] })).await;
        assert_eq!(e.body.code, "run_not_found");
        assert!(!e.body.hint.as_deref().unwrap_or("").contains("did you mean"), "{:?}", e.body.hint);
    }

    let e =
        call_err(&server, "list_dataset_issues", json!({ "dataset_id": "ds_7c2f", "kind": "empty_iamge" }))
            .await;
    assert_eq!(e.body.code, "invalid_arguments");
    assert!(e.body.message.contains("did you mean `empty_image`?"), "{}", e.body.message);
}

#[tokio::test]
async fn predict_batch_evicts_oldest_results_past_lru_cap() {
    use crate::batch_cache::{BatchLookup, MAX_BATCHES};

    let home = folo_test_support::TestDir::new("mcp-batch-lru");
    write_rgb(&home.join("a.jpg"), 16, 16, [10, 20, 30]);
    let server = mock_mcp(home.path(), false);
    let args = json!({ "model_id": "m_31aa", "paths": ["a.jpg"] });
    for i in 0..=MAX_BATCHES {
        assert_eq!(
            call_ok(&server, "predict_batch", args.clone()).await["batch_id"],
            format!("pb_{}", i + 1)
        );
        if i == 1 {
            assert!(matches!(server.inner.batches.lock().unwrap().lookup("pb_1"), BatchLookup::Found(_)));
        }
    }
    {
        let mut cache = server.inner.batches.lock().unwrap();
        assert_eq!(cache.len(), MAX_BATCHES);
        assert!(matches!(cache.lookup("pb_1"), BatchLookup::Found(_)));
        assert!(matches!(cache.lookup("pb_2"), BatchLookup::Evicted));
        assert!(matches!(cache.lookup(&format!("pb_{}", MAX_BATCHES + 1)), BatchLookup::Found(_)));
        *cache = crate::batch_cache::BatchCache::with_limits(MAX_BATCHES, 16);
        assert!(cache.try_insert("pb_keep".into(), Arc::new(json!({}))));
    }
    assert_eq!(call_code(&server, "predict_batch", args).await, "payload_too_large");
    assert!(server.inner.batches.lock().unwrap().contains("pb_keep"));
}

#[tokio::test]
async fn predict_batch_confined_strips_verbatim_paths_and_records_missing_in_failed() {
    use crate::batch_cache::BatchLookup;

    let root = folo_test_support::TestDir::new("mcp-batch-confine");
    let data = root.join("data");
    std::fs::create_dir_all(&data).unwrap();
    write_rgb(&data.join("a.png"), 16, 16, [10, 20, 30]);
    let server = mock_mcp(&data, true);

    let out = call_ok(&server, "predict_batch", json!({ "model_id": "m_31aa", "glob": "*.png" })).await;
    assert_eq!(out["processed"], 1);
    let batch_id = out["batch_id"].as_str().unwrap();
    let BatchLookup::Found(details) = server.inner.batches.lock().unwrap().lookup(batch_id) else {
        panic!("expected cached batch {batch_id}");
    };
    let img_path = details["images"][0]["path"].as_str().unwrap();
    assert!(!img_path.starts_with(r"\\?\") && !img_path.contains('\\'), "{img_path}");

    let out =
        call_ok(&server, "predict_batch", json!({ "model_id": "m_31aa", "paths": ["a.png", "missing.png"] }))
            .await;
    assert_eq!((out["processed"].as_u64(), out["failed_total"].as_u64()), (Some(1), Some(1)));
    assert_eq!(
        (out["failed"][0]["path"].as_str(), out["failed"][0]["code"].as_str()),
        (Some("missing.png"), Some("path_not_found"))
    );

    assert_eq!(
        call_code(
            &server,
            "predict_batch",
            json!({ "model_id": "m_31aa", "paths": ["a.png", "../outside_missing.png"] })
        )
        .await,
        "path_outside_data_dir"
    );
}

#[tokio::test]
async fn unknown_argument_checks_nested_array_of_objects_with_suggestion() {
    let home = folo_test_support::TestDir::new("mcp-nested-array-arg");
    let server = mock_mcp(home.path(), false);
    let args = json!({
        "name": "b", "dataset_id": "ds_1",
        "plan": { "conditions": [{ "condition": "haze", "severities": [1], "wieght": 2.0 }] }
    });
    let err = call_err(&server, "create_benchmark", args).await;
    assert_eq!(err.body.code, "invalid_arguments");
    assert!(
        err.body.message.contains("plan.conditions[0].wieght")
            && err.body.message.contains("did you mean `weight`")
    );
}

#[tokio::test]
async fn stop_session_runs_aborts_legacy_subscriptions_without_created_runs() {
    let home = folo_test_support::TestDir::new("mcp-stop-legacy-subs");
    let server = mock_mcp(home.path(), false);
    let task = tokio::spawn(std::future::pending::<()>());
    let abort_check = task.abort_handle();
    server.inner.legacy_subs.lock().unwrap().insert("folo://runs/r_1/status".into(), task.abort_handle());
    assert!(server.inner.created_runs.lock().unwrap().is_empty());
    server.stop_session_runs().await;
    assert!(server.inner.legacy_subs.lock().unwrap().is_empty());
    tokio::task::yield_now().await;
    assert!(abort_check.is_finished());
}

#[tokio::test]
async fn cloud_connections_summary_omits_json_quotes_around_status() {
    let home = folo_test_support::TestDir::new("mcp-cloud-summary");
    let out = call_raw(&mock_mcp(home.path(), false), "cloud_connections", json!({})).await.unwrap();
    assert!(!out.summary.contains("\"ok\"") && !out.summary.contains("\"error\""), "{}", out.summary);
}

#[tokio::test]
async fn train_auto_batch_schema_validation_and_proxy_capability() {
    use folo_server::store::Store;
    let schema = find("train").unwrap().input_schema();
    assert_eq!(
        schema["properties"]["batch"]["anyOf"],
        json!([{ "type": "integer", "minimum": 1, "maximum": 1024 }, { "type": "string", "const": "auto" }])
    );
    assert!(
        schema["properties"].get("auto_batch").is_some()
            && schema["properties"].get("auto_batch_target").is_some()
    );

    let home = folo_test_support::TestDir::new("mcp-train-auto-batch");
    let store = Arc::new(folo_server::MockStore::new());
    let ds = store.list_datasets().unwrap().remove(0).id;
    let server = crate::server::FoloMcp::new(store, None, opts(home.path(), false));

    let res = call_raw(
        &server,
        "train",
        json!({ "dataset_id": ds, "batch": "auto", "auto_batch_target": 0.75, "epochs": 1 }),
    )
    .await
    .unwrap();
    assert!(res.summary.contains("auto-batch"), "{}", res.summary);

    for bad in [
        json!({ "dataset_id": ds, "batch": "auto", "auto_batch": false }),
        json!({ "dataset_id": ds, "batch": "Auto" }),
        json!({ "dataset_id": ds, "batch": "huge" }),
        json!({ "dataset_id": ds, "auto_batch_target": 0.75 }),
        json!({ "dataset_id": ds, "batch": "auto", "auto_batch_target": 0.99 }),
    ] {
        assert_eq!(call_code(&server, "train", bad.clone()).await, "invalid_config", "{bad}");
    }

    let http = Arc::new(
        crate::proxy::HttpStore::new("http://127.0.0.1:9", None).assume_features(vec!["vision_bench".into()]),
    );
    let e = http
        .create_run_with_auto_batch(
            serde_json::from_value(json!({ "dataset_id": "ds_1" })).unwrap(),
            folo_server::store::AutoBatchOptions { enabled: true, target_utilization: Some(0.8) },
        )
        .unwrap_err();
    assert_eq!(e.body.code, "not_implemented");
    for f in [json!({ "batch": "auto" }), json!({ "auto_batch": true }), json!({ "auto_batch_target": 0.75 })]
    {
        assert_eq!(
            http.resume_run("run_1", f.as_object().unwrap()).unwrap_err().body.code,
            "not_implemented"
        );
    }

    let srv = spawn_canned_http(vec![(
        "404 Not Found",
        r#"{"error":{"code":"run_not_found","message":"missing","hint":null}}"#.into(),
    )]);
    let old_http = crate::proxy::HttpStore::new(&srv.url, None).assume_features(vec!["vision_bench".into()]);
    let nulls = json!({ "auto_batch": null, "auto_batch_target": null }).as_object().unwrap().clone();
    assert_eq!(old_http.resume_run("run_1", &nulls).unwrap_err().body.code, "run_not_found");
    let raw = &srv.finish()[0];
    assert!(raw.contains("\"resume_run_id\":\"run_1\"") && !raw.contains("auto_batch"), "{raw}");
}

#[test]
fn canned_http_cancels_cleanly_on_early_exit() {
    let dropped = spawn_canned_http(vec![("200 OK", "{}".into()), ("200 OK", "{}".into())]);
    drop(dropped);

    let stopped = spawn_canned_http(vec![("200 OK", "{}".into()), ("200 OK", "{}".into())]);
    assert!(stopped.stop().is_empty());

    let missing_probe = std::panic::catch_unwind(|| {
        let srv = spawn_canned_http(vec![("200 OK", "{}".into())]);
        let _ = srv.finish();
    });
    assert!(missing_probe.is_err(), "finish() must fail promptly when expected requests were never sent");
}
