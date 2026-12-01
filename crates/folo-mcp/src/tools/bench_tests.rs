//! The benchmark tools end to end on a synthetic dataset: in process on a real store and through a `folo serve` on
//! loopback (proxy mode), with the same calls, plus the mock (which has no benchmarks) and argument checks. A
//! model's entry is run by the end-to-end tests (`crates/folo-cli/tests/mcp/real_store.rs`), which can write one.

use std::path::Path;
use std::sync::Arc;

use folo_server::{RealStore, Store};
use folo_test_support::TestDir;
use serde_json::{Value, json};

use super::find;
use super::tests::harness::{
    LoopbackServer, call_code as code, call_err as err, call_ok as ok, json_merge, mock_mcp, opts, proxy_mcp,
    proxy_mcp_features, real_mcp, spawn_canned_http, synth_dataset,
};
use crate::Options;
use crate::errors::Error;
use crate::proxy::HttpStore;
use crate::server::FoloMcp;

/// A store on `home` with a synthetic dataset of 20 images of circles and squares (4 in val); its id.
fn store(home: &Path) -> (Arc<RealStore>, String) {
    let store = Arc::new(RealStore::open(home.to_path_buf()).device("cpu"));
    let ds = synth_dataset(&store, "shapes", 20, &["circle", "square"], 3);
    (store, ds.id)
}

/// The truth of benchmark `id`'s unchanged images as predictions, one record a line, in `file`.
fn truth(store: &RealStore, id: &str, file: &Path) {
    let page = store.benches().unwrap().images(id, 0, 1000, None).unwrap();
    let lines: Vec<String> = page
        .images
        .iter()
        .map(|im| {
            let boxes: Vec<Value> = im
                .boxes
                .iter()
                .map(|b| json!({ "class": b.class, "score": 0.9, "x1": b.x1, "y1": b.y1, "x2": b.x2, "y2": b.y2 }))
                .collect();
            json!({ "image": im.id, "boxes": boxes }).to_string()
        })
        .collect();
    std::fs::write(file, lines.join("\n")).unwrap();
}

/// The journey on `s`: catalog, create benchmark, predictions entry, score, leaderboard, refusals, delete.
async fn journey(s: &FoloMcp, store: &RealStore, dataset: &str, home: &Path) {
    assert!(ok(s, "bench_catalog", json!({})).await["conditions"].as_array().unwrap().len() >= 12);
    assert_eq!(ok(s, "list_benchmarks", json!({})).await["total"], 0);

    let plan = json!({ "conditions": [{ "condition": "haze", "severities": [2] }] });
    let both = json!({ "name": "x", "dataset_id": dataset, "label_job_id": "lb_1" });
    assert_eq!(code(s, "create_benchmark", both).await, "invalid_arguments");
    let bad = json!({ "name": "x", "dataset_id": dataset, "plan": { "conditions": [{ "condition": "glare", "severities": [1] }] } });
    let e = err(s, "create_benchmark", bad).await;
    assert!(e.body.code == "invalid_arguments" && e.body.message.contains("glare"), "{e:?}");
    let made =
        ok(s, "create_benchmark", json!({ "name": "shapes", "dataset_id": dataset, "plan": plan })).await;
    let b = made["id"].as_str().unwrap().to_string();
    assert_eq!((&made["images"], &made["conditions"]), (&json!(4), &json!(1)));
    let extra = json!({ "name": "x", "dataset_id": dataset, "plan": { "conditions": [], "rationale": "r" } });
    assert_eq!(code(s, "create_benchmark", extra).await, "invalid_arguments");

    truth(store, &b, &home.join("truth.jsonl"));
    let pred =
        |more: Value| json_merge(json!({ "benchmark_id": b, "predictions_file": "truth.jsonl" }), more);
    assert_eq!(code(s, "start_bench_entry", pred(json!({}))).await, "invalid_arguments");
    assert_eq!(
        code(s, "start_bench_entry", pred(json!({ "name": "t", "model_id": "m_1" }))).await,
        "invalid_arguments"
    );
    let started = ok(s, "start_bench_entry", pred(json!({ "name": "truth" }))).await;
    assert_eq!((&started["status"], &started["done"]), (&json!("done"), &json!(4)));
    let e_id = started["entry_id"].as_str().unwrap().to_string();
    let ids = json!({ "benchmark_id": b, "entry_id": e_id });
    let entry = ok(s, "bench_entry", ids.clone()).await;
    assert_eq!(
        (&entry["result"]["accuracy"]["map50_95"], &entry["result"]["score"]),
        (&json!(1.0), &started["score"])
    );
    assert_eq!(
        (&entry["result"]["partial"], &entry["result"]["axes"][1]["value"]),
        (&json!(true), &Value::Null)
    );
    assert_eq!(
        code(s, "bench_entry", json_merge(ids.clone(), json!({ "wait": 51 }))).await,
        "invalid_arguments"
    );
    let e = err(s, "stop_bench_entry", ids).await;
    assert!(
        e.body.code == "bench_entry_not_active"
            && e.body.hint.as_deref().unwrap_or("").contains("bench_entry")
    );
    let e = err(s, "start_bench_entry", json!({ "benchmark_id": b, "model_id": "m_nope" })).await;
    assert!(e.body.code == "model_not_found" && e.body.hint.as_deref().unwrap_or("").contains("list_models"));

    let shown = ok(s, "get_benchmark", json!({ "benchmark_id": b })).await;
    assert_eq!(shown["leaderboard"].as_array().unwrap().len(), 1);
    assert_eq!(
        (&shown["leaderboard"][0]["name"], &shown["leaderboard"][0]["stale"]),
        (&json!("truth"), &json!(false))
    );
    assert_eq!(ok(s, "list_benchmarks", json!({})).await["items"][0]["entries"], 1);
    assert_eq!(ok(s, "delete_benchmark", json!({ "benchmark_id": b })).await["deleted"], true);
    let e = err(s, "get_benchmark", json!({ "benchmark_id": b })).await;
    assert!(
        e.body.code == "bench_not_found" && e.body.hint.as_deref().unwrap_or("").contains("list_benchmarks")
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn benchmarks_in_process() {
    let home = TestDir::new("mcp-bench");
    let (store, dataset) = store(home.path());
    journey(&real_mcp(&store, home.path(), false), &store, &dataset, home.path()).await;
    store.shutdown();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn benchmarks_through_a_server() {
    let home = TestDir::new("mcp-bench-proxy");
    let (store, dataset) = store(&home.join("server"));
    let srv = LoopbackServer::start(store.clone()).await;
    let client = home.join("client");
    std::fs::create_dir_all(&client).unwrap();
    journey(&proxy_mcp(&srv.url, &client, false), &store, &dataset, &client).await;
    srv.shutdown().await;
    store.shutdown();
}

#[tokio::test]
async fn the_mock_has_no_benchmarks() {
    let home = TestDir::new("mcp-bench-mock");
    let s = mock_mcp(home.path(), false);
    for tool in ["bench_catalog", "list_benchmarks"] {
        assert_eq!(code(&s, tool, json!({})).await, "not_implemented", "{tool}");
    }
}

#[test]
fn a_benchmark_fits_the_result_limit() {
    use super::results::{MAX_RESULT_BYTES, json_len};
    let (wide, control) = (|n: usize| "\u{1F600}".repeat(n), |n: usize| "\u{1}".repeat(n));
    let detail = |classes: Vec<String>, description: String, names: &dyn Fn(usize) -> String| {
        crate::types::BenchDetail {
            id: "bn_1".into(),
            name: "b".into(),
            description,
            source: folo_api::BenchSource::Dataset { dataset_id: "ds_1".into(), split: None },
            source_name: "d".into(),
            classes,
            images: 5000,
            boxes: 1,
            plan: vec![],
            seed: 0,
            fingerprint: "f".repeat(64),
            active: false,
            leaderboard: (0..50)
                .map(|i| crate::types::BenchEntryRow {
                    id: format!("be_{i}"),
                    name: names(i),
                    kind: "model".into(),
                    status: folo_api::BenchEntryStatus::Done,
                    score: Some(50.0),
                    partial: false,
                    map50_95: Some(0.5),
                    ci95: Some([0.4, 0.6]),
                    stale: false,
                })
                .collect(),
        }
    };
    let fit = |d: &mut crate::types::BenchDetail| {
        assert!(json_len(d) > MAX_RESULT_BYTES && super::bench::fit_detail(d));
        assert!(json_len(d) <= MAX_RESULT_BYTES - 1024, "{}", json_len(d));
    };

    let mut small = detail(vec!["cat".into(), "dog".into()], "a pond".into(), &|i| format!("model {i}"));
    assert!(!super::bench::fit_detail(&mut small));
    assert_eq!((small.leaderboard.len(), small.description.as_str()), (50, "a pond"));

    let mut wordy = detail(vec!["cat".into()], wide(9000), &|i| format!("model {i}"));
    fit(&mut wordy);
    assert_eq!((wordy.leaderboard.len(), wordy.description.chars().count()), (50, 201));

    let mut named =
        detail((0..80).map(|i| format!("{i:02}{}", wide(148))).collect(), "a pond".into(), &|i| {
            format!("model {i}")
        });
    fit(&mut named);
    assert_eq!((named.classes.len(), named.leaderboard.len()), (80, 50));
    assert!((0..80).all(|i| named.classes[i].starts_with(&format!("{i:02}"))));

    let mut ranked =
        detail((0..80).map(|i| format!("{i:02}{}", wide(22))).collect(), "a pond".into(), &|_| wide(100));
    fit(&mut ranked);
    assert_eq!((ranked.leaderboard.len(), ranked.leaderboard[49].name.chars().count()), (50, 41));

    let mut big =
        detail((0..80).map(|i| format!("{i:02}{}", control(62))).collect(), control(4000), &|_| control(100));
    (big.name, big.source_name) = (control(500), control(500));
    fit(&mut big);
    assert!(big.classes.len() == 80 && big.classes[7].starts_with("07"));
    assert!(!big.leaderboard.is_empty() && big.leaderboard.len() < 50);
}

#[test]
fn an_entry_fits_the_result_limit() {
    use super::results::{MAX_RESULT_BYTES, json_len};
    let wide = |n: usize| "\u{1F600}".repeat(n);
    let state = |missing_classes: Vec<String>, error: Option<String>| crate::types::BenchEntryState {
        benchmark_id: "bn_1".into(),
        entry_id: "be_1".into(),
        name: "m".into(),
        status: folo_api::BenchEntryStatus::Failed,
        done: 0,
        total: 8,
        condition: None,
        severity: None,
        images: 4,
        conditions: true,
        missing_classes,
        error,
        hint: None,
        result: None,
        summary_score: None,
    };
    let mut small = state(vec!["cat".into()], Some("no such file".into()));
    assert!(!super::bench::fit_state(&mut small));
    assert_eq!((small.missing_classes[0].as_str(), small.error.as_deref()), ("cat", Some("no such file")));

    let mut big = state((0..80).map(|i| format!("{i:02}{}", wide(148))).collect(), Some(wide(20_000)));
    assert!(json_len(&big) > MAX_RESULT_BYTES && super::bench::fit_state(&mut big));
    assert!(json_len(&big) <= MAX_RESULT_BYTES - 1024 && big.missing_classes.len() == 80);
    assert!((0..80).all(|i| big.missing_classes[i].starts_with(&format!("{i:02}"))));
    big.name = wide(100);
    let summary = super::bench::fitted_summary(&big, true);
    assert!(
        summary.chars().count() <= super::results::MAX_SUMMARY_CHARS
            && summary.ends_with("/entries/{entry_id} has it whole)")
    );

    let mut huge = state((0..1_500).map(|i| format!("category_name_long_{i:04}")).collect(), None);
    assert!(json_len(&huge) > MAX_RESULT_BYTES && super::bench::fit_state(&mut huge));
    assert!(
        json_len(&huge) <= MAX_RESULT_BYTES - 1024
            && !huge.missing_classes.is_empty()
            && huge.missing_classes.len() < 1_500
    );
    let huge_summary = super::bench::fitted_summary(&huge, true);
    assert!(
        huge_summary.ends_with("/entries/{entry_id} has it whole)")
            && super::results::out(&huge, huge_summary).is_ok()
    );
}

#[tokio::test]
async fn a_confined_session_refuses_the_benchmark_tools() {
    let home = TestDir::new("mcp-bench-confined");
    let canary = home.join("bench").join("bn_unfinished");
    std::fs::create_dir_all(&canary).unwrap();
    let confined = || opts(home.path(), true);
    let real_store = Arc::new(crate::open_real_store(&confined()));
    assert!(canary.is_dir() && real_store.benches().err().unwrap().body.code == "not_supported");
    let built = FoloMcp::new(real_store, None, confined());
    let through = proxy_mcp("http://127.0.0.1:9", home.path(), true);
    let bench = json!({ "benchmark_id": "bn_1" });
    let entry = json!({ "benchmark_id": "bn_1", "entry_id": "be_1" });
    for s in [&built, &through] {
        for (tool, args) in [
            ("bench_catalog", json!({})),
            ("list_benchmarks", json!({})),
            ("get_benchmark", bench.clone()),
            ("create_benchmark", json!({ "name": "x", "dataset_id": "ds_1" })),
            ("delete_benchmark", bench.clone()),
            (
                "start_bench_entry",
                json!({ "benchmark_id": "bn_1", "predictions_file": "p.jsonl", "name": "p" }),
            ),
            ("bench_entry", entry.clone()),
            ("stop_bench_entry", entry.clone()),
            (
                "compare_bench_entries",
                json!({ "benchmark_id": "bn_1", "baseline_entry_id": "be_1", "candidate_entry_id": "be_2" }),
            ),
        ] {
            assert_eq!(code(s, tool, args).await, "not_supported", "{tool}");
        }
    }
    assert!(canary.is_dir());
    built.shutdown_store().await;
    let both = FoloMcp::new(
        Arc::new(folo_server::MockStore::new()),
        None,
        Options { read_only: true, ..confined() },
    );
    assert_eq!(
        code(&both, "create_benchmark", json!({ "name": "x", "dataset_id": "ds_1" })).await,
        "read_only"
    );
    assert_eq!(code(&both, "get_benchmark", bench).await, "not_supported");
}

struct Defer<F: FnOnce()>(Option<F>);
impl<F: FnOnce()> Drop for Defer<F> {
    fn drop(&mut self) {
        if let Some(f) = self.0.take() {
            f();
        }
    }
}

fn bounded<T: Send>(call: impl FnOnce() -> T + Send, release: impl FnOnce()) -> T {
    std::thread::scope(|scope| {
        let mut release = Defer(Some(release));
        let (done, answer) = std::sync::mpsc::channel();
        scope.spawn(move || {
            let _ = done.send(call());
        });
        match answer.recv_timeout(std::time::Duration::from_secs(60)) {
            Ok(r) => {
                release.0.take();
                r
            }
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => panic!("the bounded call panicked"),
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                if let Some(f) = release.0.take() {
                    f();
                }
                panic!("the call did not end by its deadline");
            }
        }
    })
}

#[test]
fn a_wait_ends_when_the_server_stops_answering() {
    use std::time::Duration;
    for known in [false, true] {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let http = HttpStore::new(&url, None);
        let http =
            if known { http.assume_features(vec![folo_api::FEATURE_VISION_BENCH.to_string()]) } else { http };
        let b = crate::bench::Benchmarks::Http(Arc::new(http));
        let (poll, grace) = (Duration::from_millis(10), Duration::from_millis(50));
        let e = bounded(
            || super::bench::wait_state(&b, "bn_1", "be_1", poll, Duration::ZERO, grace),
            move || drop(listener),
        )
        .unwrap_err();
        assert!(
            e.body.code == "server_unreachable"
                && e.body.hint.as_deref().unwrap_or("").contains("bench_entry"),
            "{e:?}"
        );
    }
}

fn serve_entry(
    listener: std::net::TcpListener,
    (running, active): (&str, usize),
    ended: &str,
    total_reads: &std::sync::atomic::AtomicUsize,
    after_end: &std::sync::atomic::AtomicUsize,
    closing: &std::sync::atomic::AtomicBool,
) {
    use std::io::{BufRead, Write};
    use std::sync::atomic::Ordering::Relaxed;
    use std::time::Duration;
    let mut reads = 0_usize;
    for stream in listener.incoming() {
        let Ok(mut stream) = stream else { return };
        if closing.load(Relaxed) {
            return;
        }
        let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
        let _ = stream.set_write_timeout(Some(Duration::from_secs(5)));
        let mut head = std::io::BufReader::new(stream.try_clone().unwrap());
        let mut line = String::new();
        while head.read_line(&mut line).is_ok_and(|n| n > 0) && line != "\r\n" {
            line.clear();
        }
        reads += 1;
        total_reads.store(reads, Relaxed);
        after_end.store(reads.saturating_sub(active + 1), Relaxed);
        let body = if reads <= active { running } else { ended };
        let _ = write!(
            stream,
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
    }
}

#[test]
fn a_wait_follows_an_entry_until_it_ends() {
    use folo_api::{BenchContestantSpec, BenchEntryStatus, BenchPrediction, CreateBench, StartBenchEntry};
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::time::{Duration, Instant};
    let home = TestDir::new("mcp-bench-wait");
    let (store, dataset) = store(home.path());
    let _shutdown = Defer(Some(|| store.shutdown()));
    let b = crate::bench::Benchmarks::Store(store.clone());
    let bench = b
        .create_bench(CreateBench {
            name: "shapes".into(),
            description: String::new(),
            source: folo_api::BenchSource::Dataset { dataset_id: dataset, split: None },
            max_images: None,
            seed: 0,
            plan: None,
        })
        .unwrap()
        .id;
    let predictions = store
        .benches()
        .unwrap()
        .images(&bench, 0, 1000, None)
        .unwrap()
        .images
        .into_iter()
        .map(|im| BenchPrediction { image: im.id, condition: None, severity: None, boxes: vec![] })
        .collect();
    let entry = b
        .start_entry(
            &bench,
            StartBenchEntry {
                contestant: BenchContestantSpec::External { scored: true, open: true, predictions },
                name: Some("open".into()),
                max_images: None,
                conditions: None,
            },
        )
        .unwrap()
        .id;

    let s = real_mcp(&store, home.path(), false);
    let rt = tokio::runtime::Builder::new_multi_thread().worker_threads(2).enable_all().build().unwrap();
    let args = |wait: u32| json!({ "benchmark_id": bench, "entry_id": entry, "wait": wait });
    let release = || {
        if b.finish(&bench, &entry).is_err() {
            let _ = b.stop_entry(&bench, &entry);
        }
        store.shutdown();
    };
    assert_eq!(bounded(|| rt.block_on(ok(&s, "bench_entry", args(0))), release)["status"], "running");
    let start = Instant::now();
    assert_eq!(bounded(|| rt.block_on(ok(&s, "bench_entry", args(1))), release)["status"], "running");
    assert!(start.elapsed() >= Duration::from_millis(900), "{:?}", start.elapsed());

    let running = serde_json::to_string(&b.entry(&bench, &entry).unwrap()).unwrap();
    let stopped = b.stop_entry(&bench, &entry).unwrap();
    assert_eq!(stopped.status, BenchEntryStatus::Stopped);
    let stopped = serde_json::to_string(&stopped).unwrap();
    drop(_shutdown);

    let run_fake = |active: usize,
                    wait: Duration|
     -> (Result<crate::types::BenchEntryState, Error>, usize, usize, Duration) {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let http = HttpStore::new(&format!("http://{addr}"), None)
            .assume_features(vec![folo_api::FEATURE_VISION_BENCH.to_string()]);
        let via = crate::bench::Benchmarks::Http(Arc::new(http));
        let (poll, grace) = (Duration::from_millis(5), Duration::from_secs(1));
        let (total_reads, after_end, closing) =
            (AtomicUsize::new(0), AtomicUsize::new(0), AtomicBool::new(false));
        let close = || {
            closing.store(true, Ordering::Relaxed);
            let _ = std::net::TcpStream::connect(addr);
        };
        let t0 = Instant::now();
        let r = std::thread::scope(|scope| {
            scope.spawn(|| {
                serve_entry(listener, (&running, active), &stopped, &total_reads, &after_end, &closing)
            });
            let _close = Defer(Some(close));
            bounded(|| super::bench::wait_state(&via, &bench, &entry, poll, wait, grace), close)
        });
        (r, total_reads.load(Ordering::Relaxed), after_end.load(Ordering::Relaxed), t0.elapsed())
    };

    let (zero_res, zero_reads, _, _) = run_fake(10, Duration::ZERO);
    assert_eq!((zero_res.unwrap().status, zero_reads), (BenchEntryStatus::Running, 1));
    let (ended, _, after_end, elapsed) = run_fake(3, Duration::from_secs(30));
    assert_eq!((ended.unwrap().status, after_end), (BenchEntryStatus::Stopped, 0));
    assert!(elapsed < Duration::from_secs(5), "early completion must return promptly ({elapsed:?})");
}

#[test]
fn delete_benchmark_is_marked_destructive() {
    assert_eq!(find("delete_benchmark").unwrap().tool().annotations.unwrap().destructive_hint, Some(true));
}

#[tokio::test]
async fn create_benchmark_reports_true_num_classes_above_100() {
    let home = TestDir::new("mcp-bench-105-classes");
    let classes: Vec<String> = (0..105).map(|i| format!("cls_{i}")).collect();
    let bench = json!({
        "id": "bn_many", "name": "many-classes", "description": "", "classes": classes,
        "created": "2026-11-20T00:00:00Z", "source": { "kind": "dataset", "dataset_id": "ds_1", "split": "val" },
        "source_name": "many", "images": 1, "boxes": 1, "class_boxes": vec![0u64; 105],
        "plan": { "conditions": [] }, "seed": 0, "fingerprint": "fp", "entries": 0, "best": null, "active": false
    });
    let (url, srv) = spawn_canned_http(vec![
        ("201 Created", bench.to_string()),
        ("200 OK", json!({ "benchmarks": [bench] }).to_string()),
    ]);
    let s = proxy_mcp_features(&url, home.path(), false, &[folo_api::FEATURE_VISION_BENCH]);
    let args = json!({ "name": "many-classes", "dataset_id": "ds_1", "plan": { "conditions": [] } });
    assert_eq!(ok(&s, "create_benchmark", args).await["num_classes"], 105);
    assert_eq!(ok(&s, "list_benchmarks", json!({})).await["items"][0]["num_classes"], 105);
    srv.join().unwrap();
}

#[tokio::test]
async fn start_bench_entry_preserves_score_when_result_fetch_fails() {
    let home = TestDir::new("mcp-bench-score-fallback");
    std::fs::write(home.join("preds.jsonl"), r#"{"image":"1","boxes":[]}"#).unwrap();
    let entry_json = |status: &str, finished: Value, score: Value, map: Value, ci: Value| {
        json!({
            "id": "be_1", "bench_id": "bn_1", "name": "ext", "contestant": { "kind": "external" },
            "status": status, "created": "2026-11-20T00:00:00Z", "finished": finished,
            "fingerprint": "fp", "images": 1, "conditions": false, "scored": true,
            "progress": { "done": 1, "total": 1, "condition": null, "severity": null },
            "score": score, "map50_95": map, "ci95": ci,
            "speed": null, "missing_classes": [], "error": null, "hint": null
        })
        .to_string()
    };
    let open = entry_json("running", Value::Null, Value::Null, Value::Null, Value::Null);
    let done = entry_json(
        "done",
        json!("2026-11-20T00:00:01Z"),
        json!({ "total": 78.4, "partial": true, "axes": [] }),
        json!(0.78),
        json!([0.7, 0.85]),
    );
    let err_503 = r#"{"error":{"code":"internal","message":"result temporarily unavailable","hint":null}}"#;
    let (url, srv) = spawn_canned_http(vec![
        ("201 Created", open),
        ("200 OK", done),
        ("503 Service Unavailable", err_503.into()),
    ]);
    let s = proxy_mcp_features(&url, home.path(), false, &[folo_api::FEATURE_VISION_BENCH]);
    let args = json!({ "benchmark_id": "bn_1", "predictions_file": "preds.jsonl", "name": "ext" });
    let res = ok(&s, "start_bench_entry", args).await;
    srv.join().unwrap();
    assert_eq!(res["status"], "done");
    assert!((res["score"].as_f64().unwrap() - 78.4).abs() < 1e-4, "{res}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn create_benchmark_generated_embedded_proxy_and_old_server() {
    let home = TestDir::new("mcp-bench-generated");
    let store = Arc::new(RealStore::open(home.path().to_path_buf()).device("cpu"));
    let embedded = real_mcp(&store, home.path(), false);
    let plan = json!({ "conditions": [{ "condition": "haze", "severities": [2] }] });

    for bad in [
        json!({ "name": "bad1", "generated": { "images": 4 }, "max_images": 6 }),
        json!({ "name": "bad2", "generated": { "images": 4 }, "split": "val" }),
    ] {
        assert_eq!(code(&embedded, "create_benchmark", bad).await, "invalid_arguments");
    }

    let schema = find("create_benchmark").unwrap().input_schema();
    assert_eq!(
        (schema["oneOf"].as_array().unwrap().len(), &schema["dependentRequired"]["split"]),
        (3, &json!(["dataset_id"]))
    );
    let cs = &schema["$defs"]["GeneratedBenchSourceArgs"]["properties"]["classes"];
    assert_eq!((&cs["minItems"], &cs["maxItems"], &cs["uniqueItems"]), (&json!(1), &json!(8), &json!(true)));

    let e = err(&embedded, "create_benchmark", json!({ "name": "zero", "generated": { "images": 0 } })).await;
    assert!(
        e.body.code == "invalid_arguments"
            && e.body.message.contains("images")
            && !e.body.message.contains("max_images")
    );

    let gen_args = |name: &str| {
        json!({
            "name": name, "generated": { "images": 4, "classes": ["circle", "square"], "imgsz": 64 },
            "seed": 11, "plan": plan
        })
    };
    let g1 = ok(&embedded, "create_benchmark", gen_args("gen-embedded")).await;
    assert_eq!((&g1["images"], &g1["num_classes"]), (&json!(4), &json!(2)));
    let d1 = ok(&embedded, "get_benchmark", json!({ "benchmark_id": g1["id"] })).await;

    let srv = LoopbackServer::start(store.clone()).await;
    let proxied = proxy_mcp(&srv.url, home.path(), false);
    let g2 = ok(&proxied, "create_benchmark", gen_args("gen-proxied")).await;
    let d2 = ok(&proxied, "get_benchmark", json!({ "benchmark_id": g2["id"] })).await;
    assert_eq!(d1["fingerprint"], d2["fingerprint"]);
    srv.shutdown().await;

    let old_mcp =
        proxy_mcp_features("http://127.0.0.1:9", home.path(), false, &[folo_api::FEATURE_VISION_BENCH]);
    let req = json!({ "name": "gen-old", "generated": { "images": 4, "imgsz": 64 } });
    assert_eq!(code(&old_mcp, "create_benchmark", req).await, "not_implemented");
    store.shutdown();
}
