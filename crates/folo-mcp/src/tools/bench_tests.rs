//! End-to-end tests for vision benchmark tools (in process, loopback proxy, mock, `--confine`, waits,
//! result-size fitting, generated sources, head-to-head comparison), plus `folo_info` CPU SIMD parity.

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

fn store(home: &Path) -> (Arc<RealStore>, String) {
    let store = Arc::new(RealStore::open(home.to_path_buf()).device("cpu"));
    let ds = synth_dataset(&store, "shapes", 20, &["circle", "square"], 3);
    (store, ds.id)
}

fn truth_lines(store: &RealStore, id: &str, score: f64) -> (Vec<folo_api::BenchImage>, Vec<String>) {
    let imgs = store.benches().unwrap().images(id, 0, 1000, None).unwrap().images;
    let lines = imgs.iter().map(|im| {
        let boxes: Vec<Value> = im.boxes.iter().map(|b| json!({ "class": b.class, "score": score, "x1": b.x1, "y1": b.y1, "x2": b.x2, "y2": b.y2 })).collect();
        json!({ "image": im.id, "boxes": boxes }).to_string()
    }).collect();
    (imgs, lines)
}

async fn journey(s: &FoloMcp, store: &RealStore, dataset: &str, home: &Path) {
    assert!(ok(s, "bench_catalog", json!({})).await["conditions"].as_array().unwrap().len() >= 12);
    assert_eq!(ok(s, "list_benchmarks", json!({})).await["total"], 0);

    let plan = json!({ "conditions": [{ "condition": "haze", "severities": [2] }] });
    for bad in [
        json!({ "name": "x", "dataset_id": dataset, "label_job_id": "lb_1" }),
        json!({ "name": "x", "dataset_id": dataset, "plan": { "conditions": [{ "condition": "glare", "severities": [1] }] } }),
        json!({ "name": "x", "dataset_id": dataset, "plan": { "conditions": [], "rationale": "r" } }),
    ] {
        assert_eq!(code(s, "create_benchmark", bad).await, "invalid_arguments");
    }
    let made =
        ok(s, "create_benchmark", json!({ "name": "shapes", "dataset_id": dataset, "plan": plan })).await;
    let b = made["id"].as_str().unwrap().to_string();
    assert_eq!((&made["images"], &made["conditions"]), (&json!(4), &json!(1)));

    std::fs::write(home.join("truth.jsonl"), truth_lines(store, &b, 0.9).1.join("\n")).unwrap();
    let pred =
        |more: Value| json_merge(json!({ "benchmark_id": b, "predictions_file": "truth.jsonl" }), more);
    assert_eq!(code(s, "start_bench_entry", pred(json!({}))).await, "invalid_arguments");
    assert_eq!(
        code(s, "start_bench_entry", pred(json!({ "name": "t", "model_id": "m_1" }))).await,
        "invalid_arguments"
    );
    let started = ok(s, "start_bench_entry", pred(json!({ "name": "truth" }))).await;
    assert_eq!((&started["status"], &started["done"]), (&json!("done"), &json!(4)));
    let ids = json!({ "benchmark_id": b, "entry_id": started["entry_id"].as_str().unwrap() });
    let entry = ok(s, "bench_entry", ids.clone()).await;
    assert_eq!(
        (
            &entry["result"]["accuracy"]["map50_95"],
            &entry["result"]["score"],
            &entry["result"]["partial"],
            &entry["result"]["axes"][1]["value"]
        ),
        (&json!(1.0), &started["score"], &json!(true), &Value::Null)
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
    assert_eq!(shown["leaderboard"][0]["images"], entry["images"]);
    assert_eq!(
        (
            shown["leaderboard"].as_array().unwrap().len(),
            &shown["leaderboard"][0]["name"],
            &shown["leaderboard"][0]["stale"]
        ),
        (1, &json!("truth"), &json!(false))
    );
    assert_eq!(ok(s, "list_benchmarks", json!({})).await["items"][0]["entries"], 1);
    assert_eq!(ok(s, "delete_benchmark", json!({ "benchmark_id": b })).await["deleted"], true);
    let e = err(s, "get_benchmark", json!({ "benchmark_id": b })).await;
    assert!(
        e.body.code == "bench_not_found" && e.body.hint.as_deref().unwrap_or("").contains("list_benchmarks")
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn benchmarks_in_process_proxy_and_mock() {
    let home = TestDir::new("mcp-bench");
    let (store, dataset) = store(&home.join("server"));
    journey(&real_mcp(&store, &home.join("server"), false), &store, &dataset, &home.join("server")).await;

    let srv = LoopbackServer::start(store.clone()).await;
    let client = home.join("client");
    std::fs::create_dir_all(&client).unwrap();
    journey(&proxy_mcp(&srv.url, &client, false), &store, &dataset, &client).await;
    srv.shutdown().await;
    store.shutdown();

    let mock = mock_mcp(home.path(), false);
    for tool in ["bench_catalog", "list_benchmarks"] {
        assert_eq!(code(&mock, tool, json!({})).await, "not_implemented", "{tool}");
    }
}

#[test]
fn benchmark_detail_and_entry_fit_the_result_limit() {
    use super::results::{MAX_RESULT_BYTES, json_len};
    let (wide, ctrl) = (|n: usize| "\u{1F600}".repeat(n), |n: usize| "\u{1}".repeat(n));
    let mk_detail = |classes: Vec<String>, description: String, names: &dyn Fn(usize) -> String| {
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
                    images: 5000,
                    score: Some(50.0),
                    partial: false,
                    map50_95: Some(0.5),
                    ci95: Some([0.4, 0.6]),
                    stale: false,
                })
                .collect(),
        }
    };
    let check_fit = |d: &mut crate::types::BenchDetail| {
        assert!(json_len(d) > MAX_RESULT_BYTES && super::bench::fit_detail(d));
        assert!(json_len(d) <= MAX_RESULT_BYTES - 1024);
    };
    let mut small = mk_detail(vec!["cat".into(), "dog".into()], "a pond".into(), &|i| format!("model {i}"));
    assert!(!super::bench::fit_detail(&mut small) && small.leaderboard.len() == 50);
    let mut wordy = mk_detail(vec!["cat".into()], wide(9000), &|i| format!("model {i}"));
    check_fit(&mut wordy);
    assert_eq!((wordy.leaderboard.len(), wordy.description.chars().count()), (50, 201));
    let mut named =
        mk_detail((0..80).map(|i| format!("{i:02}{}", wide(148))).collect(), "a pond".into(), &|i| {
            format!("model {i}")
        });
    check_fit(&mut named);
    assert!(
        named.classes.len() == 80
            && named.leaderboard.len() == 50
            && (0..80).all(|i| named.classes[i].starts_with(&format!("{i:02}")))
    );
    let mut ranked =
        mk_detail((0..80).map(|i| format!("{i:02}{}", wide(22))).collect(), "a pond".into(), &|_| wide(100));
    check_fit(&mut ranked);
    assert_eq!((ranked.leaderboard.len(), ranked.leaderboard[49].name.chars().count()), (50, 41));
    let mut big =
        mk_detail((0..80).map(|i| format!("{i:02}{}", ctrl(62))).collect(), ctrl(4000), &|_| ctrl(100));
    (big.name, big.source_name) = (ctrl(500), ctrl(500));
    check_fit(&mut big);
    assert!(big.classes.len() == 80 && !big.leaderboard.is_empty() && big.leaderboard.len() < 50);

    let mk_state = |missing_classes: Vec<String>, error: Option<String>| crate::types::BenchEntryState {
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
    assert!(!super::bench::fit_state(&mut mk_state(vec!["cat".into()], Some("no such file".into()))));
    let mut big_s = mk_state((0..80).map(|i| format!("{i:02}{}", wide(148))).collect(), Some(wide(20_000)));
    assert!(
        json_len(&big_s) > MAX_RESULT_BYTES
            && super::bench::fit_state(&mut big_s)
            && json_len(&big_s) <= MAX_RESULT_BYTES - 1024
            && big_s.missing_classes.len() == 80
    );
    big_s.name = wide(100);
    let sum = super::bench::fitted_summary(&big_s, true);
    assert!(
        sum.chars().count() <= super::results::MAX_SUMMARY_CHARS
            && sum.ends_with("/entries/{entry_id} has it whole)")
    );
    let mut huge = mk_state((0..1_500).map(|i| format!("category_name_long_{i:04}")).collect(), None);
    assert!(
        json_len(&huge) > MAX_RESULT_BYTES
            && super::bench::fit_state(&mut huge)
            && json_len(&huge) <= MAX_RESULT_BYTES - 1024
            && !huge.missing_classes.is_empty()
            && huge.missing_classes.len() < 1_500
    );
    assert!(super::results::out(&huge, super::bench::fitted_summary(&huge, true)).is_ok());
}

#[tokio::test]
async fn a_confined_session_refuses_the_benchmark_tools() {
    let home = TestDir::new("mcp-bench-confined");
    let canary = home.join("bench/bn_unfinished");
    std::fs::create_dir_all(&canary).unwrap();
    let confined = || opts(home.path(), true);
    let real_store = Arc::new(crate::open_real_store(&confined()));
    assert!(canary.is_dir() && real_store.benches().err().unwrap().body.code == "not_supported");
    let built = FoloMcp::new(real_store, None, confined());
    let through = proxy_mcp("http://127.0.0.1:9", home.path(), true);
    let (bench, entry) =
        (json!({ "benchmark_id": "bn_1" }), json!({ "benchmark_id": "bn_1", "entry_id": "be_1" }));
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
        let mut rel = Defer(Some(release));
        let (tx, rx) = std::sync::mpsc::channel();
        scope.spawn(move || {
            let _ = tx.send(call());
        });
        match rx.recv_timeout(std::time::Duration::from_secs(60)) {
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

#[test]
fn bench_entry_wait_handles_deadlines_disconnects_and_early_completion() {
    use folo_api::{BenchContestantSpec, BenchEntryStatus, BenchPrediction, CreateBench, StartBenchEntry};
    use std::io::{BufRead, Write};
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed};
    use std::time::{Duration, Instant};

    // Unresponsive server terminates by grace period.
    for known in [false, true] {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let http = HttpStore::new(&url, None);
        let http =
            if known { http.assume_features(vec![folo_api::FEATURE_VISION_BENCH.into()]) } else { http };
        let b = crate::bench::Benchmarks::Http(Arc::new(http));
        let e = bounded(
            || {
                super::bench::wait_state(
                    &b,
                    "bn_1",
                    "be_1",
                    Duration::from_millis(10),
                    Duration::ZERO,
                    Duration::from_millis(50),
                )
            },
            move || drop(listener),
        )
        .unwrap_err();
        assert!(
            e.body.code == "server_unreachable"
                && e.body.hint.as_deref().unwrap_or("").contains("bench_entry")
        );
    }

    // In-process wait (0s and 1s) + fake HTTP early completion.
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
    let release = || {
        let _ = b.finish(&bench, &entry).or_else(|_| b.stop_entry(&bench, &entry));
        store.shutdown();
    };
    let run_wait = |w: u32| {
        bounded(
            || {
                rt.block_on(ok(
                    &s,
                    "bench_entry",
                    json!({ "benchmark_id": bench, "entry_id": entry, "wait": w }),
                ))
            },
            release,
        )
    };
    assert_eq!(run_wait(0)["status"], "running");
    let t0 = Instant::now();
    assert_eq!(run_wait(1)["status"], "running");
    assert!(t0.elapsed() >= Duration::from_millis(900));

    let running = serde_json::to_string(&b.entry(&bench, &entry).unwrap()).unwrap();
    let stopped_entry = b.stop_entry(&bench, &entry).unwrap();
    assert_eq!(stopped_entry.status, BenchEntryStatus::Stopped);
    let stopped = serde_json::to_string(&stopped_entry).unwrap();
    drop(_shutdown);

    let run_fake = |active: usize,
                    wait: Duration|
     -> (Result<crate::types::BenchEntryState, Error>, usize, usize, Duration) {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let via = crate::bench::Benchmarks::Http(Arc::new(
            HttpStore::new(&format!("http://{addr}"), None)
                .assume_features(vec![folo_api::FEATURE_VISION_BENCH.into()]),
        ));
        let (total_reads, after_end, closing) =
            (AtomicUsize::new(0), AtomicUsize::new(0), AtomicBool::new(false));
        let close = || {
            closing.store(true, Relaxed);
            let _ = std::net::TcpStream::connect(addr);
        };
        let t0 = Instant::now();
        let r = std::thread::scope(|scope| {
            scope.spawn(|| {
                let mut reads = 0usize;
                for mut stream in listener.incoming().flatten() {
                    if closing.load(Relaxed) { return; }
                    let mut head = std::io::BufReader::new(stream.try_clone().unwrap());
                    let mut line = String::new();
                    while head.read_line(&mut line).is_ok_and(|n| n > 0) && line != "\r\n" { line.clear(); }
                    reads += 1;
                    total_reads.store(reads, Relaxed);
                    after_end.store(reads.saturating_sub(active + 1), Relaxed);
                    let body = if reads <= active { &running } else { &stopped };
                    let _ = write!(stream, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len());
                }
            });
            let _close = Defer(Some(close));
            bounded(
                || {
                    super::bench::wait_state(
                        &via,
                        &bench,
                        &entry,
                        Duration::from_millis(5),
                        wait,
                        Duration::from_secs(1),
                    )
                },
                close,
            )
        });
        (r, total_reads.load(Relaxed), after_end.load(Relaxed), t0.elapsed())
    };
    let (z_res, z_reads, _, _) = run_fake(10, Duration::ZERO);
    assert_eq!((z_res.unwrap().status, z_reads), (BenchEntryStatus::Running, 1));
    let (ended, _, after_end, elapsed) = run_fake(3, Duration::from_secs(30));
    assert_eq!((ended.unwrap().status, after_end), (BenchEntryStatus::Stopped, 0));
    assert!(elapsed < Duration::from_secs(5));
}

#[tokio::test]
async fn proxy_edge_cases_num_classes_and_score_fallback() {
    let home = TestDir::new("mcp-bench-edges");
    let classes: Vec<String> = (0..105).map(|i| format!("cls_{i}")).collect();
    let bench = json!({
        "id": "bn_many", "name": "many-classes", "description": "", "classes": classes, "created": "2026-11-20T00:00:00Z",
        "source": { "kind": "dataset", "dataset_id": "ds_1", "split": "val" }, "source_name": "many", "images": 1,
        "boxes": 1, "class_boxes": vec![0u64; 105], "plan": { "conditions": [] }, "seed": 0, "fingerprint": "fp",
        "entries": 0, "best": null, "active": false
    });
    std::fs::write(home.join("preds.jsonl"), r#"{"image":"1","boxes":[]}"#).unwrap();
    let entry_json = |status: &str, finished: Value, score: Value, map: Value, ci: Value| {
        json!({
        "id": "be_1", "bench_id": "bn_1", "name": "ext", "contestant": { "kind": "external" }, "status": status,
        "created": "2026-11-20T00:00:00Z", "finished": finished, "fingerprint": "fp", "images": 1, "conditions": false,
        "scored": true, "progress": { "done": 1, "total": 1, "condition": null, "severity": null },
        "score": score, "map50_95": map, "ci95": ci, "speed": null, "missing_classes": [], "error": null, "hint": null
    }).to_string()
    };
    let srv = spawn_canned_http(vec![
        ("201 Created", bench.to_string()),
        ("200 OK", json!({ "benchmarks": [bench] }).to_string()),
        ("201 Created", entry_json("running", Value::Null, Value::Null, Value::Null, Value::Null)),
        (
            "200 OK",
            entry_json(
                "done",
                json!("2026-11-20T00:00:01Z"),
                json!({ "total": 78.4, "partial": true, "axes": [] }),
                json!(0.78),
                json!([0.7, 0.85]),
            ),
        ),
        (
            "503 Service Unavailable",
            r#"{"error":{"code":"internal","message":"unavailable","hint":null}}"#.into(),
        ),
    ]);
    let s = proxy_mcp_features(&srv.url, home.path(), false, &[folo_api::FEATURE_VISION_BENCH]);
    assert_eq!(
        ok(
            &s,
            "create_benchmark",
            json!({ "name": "many-classes", "dataset_id": "ds_1", "plan": { "conditions": [] } })
        )
        .await["num_classes"],
        105
    );
    assert_eq!(ok(&s, "list_benchmarks", json!({})).await["items"][0]["num_classes"], 105);
    let res = ok(
        &s,
        "start_bench_entry",
        json!({ "benchmark_id": "bn_1", "predictions_file": "preds.jsonl", "name": "ext" }),
    )
    .await;
    srv.finish();
    assert!(res["status"] == "done" && (res["score"].as_f64().unwrap() - 78.4).abs() < 1e-4);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn generated_benchmarks_compare_entries_simd_parity_and_spot_guard() {
    let home = TestDir::new("mcp-bench-gen-cmp");
    let store = Arc::new(RealStore::open(home.path().to_path_buf()).device("cpu"));
    let embedded = real_mcp(&store, home.path(), false);
    let plan = json!({ "conditions": [{ "condition": "haze", "severities": [2], "weight": 1.0 }] });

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
            "name": name, "generated": { "images": 4, "classes": ["circle", "square"], "imgsz": 64 }, "seed": 11, "plan": plan
        })
    };
    let g1 = ok(&embedded, "create_benchmark", gen_args("gen-embedded")).await;
    let bench_id = g1["id"].as_str().unwrap().to_string();
    assert_eq!((&g1["images"], &g1["num_classes"]), (&json!(4), &json!(2)));
    let d1 = ok(&embedded, "get_benchmark", json!({ "benchmark_id": bench_id })).await;

    // Compare two external entries (one partial, one with haze condition), self-compare, missing, and stopped.
    let (imgs, base_lines) = truth_lines(&store, &bench_id, 0.9);
    std::fs::write(home.join("base.jsonl"), base_lines.join("\n") + "\n").unwrap();
    let mut cand_lines = base_lines;
    cand_lines.extend(imgs.iter().map(|im| {
        let boxes: Vec<Value> = im.boxes.iter().map(|b| json!({ "class": b.class, "score": 0.95, "x1": b.x1, "y1": b.y1, "x2": b.x2, "y2": b.y2 })).collect();
        json!({ "image": im.id, "condition": "haze", "severity": 2, "boxes": boxes }).to_string()
    }));
    std::fs::write(home.join("cand.jsonl"), cand_lines.join("\n") + "\n").unwrap();
    let base_id = ok(
        &embedded,
        "start_bench_entry",
        json!({ "benchmark_id": bench_id, "predictions_file": "base.jsonl", "name": "baseline" }),
    )
    .await["entry_id"]
        .as_str()
        .unwrap()
        .to_string();
    let cand_id = ok(
        &embedded,
        "start_bench_entry",
        json!({ "benchmark_id": bench_id, "predictions_file": "cand.jsonl", "name": "candidate" }),
    )
    .await["entry_id"]
        .as_str()
        .unwrap()
        .to_string();

    let pair = |b: &str, c: &str| json!({ "benchmark_id": bench_id, "baseline_entry_id": b, "candidate_entry_id": c });
    let cmp_args = pair(&base_id, &cand_id);
    let cmp = ok(&embedded, "compare_bench_entries", cmp_args.clone()).await;
    assert_eq!(
        (
            cmp["axes"].as_array().unwrap().len(),
            cmp["conditions"][0]["condition"].as_str(),
            cmp["conditions"][0]["match_kind"].as_str()
        ),
        (5, Some("haze"), Some("candidate_only"))
    );
    assert!(cmp["warnings"].as_array().unwrap().iter().any(|w| w.as_str().unwrap().contains("partial")));
    let self_cmp = ok(&embedded, "compare_bench_entries", pair(&cand_id, &cand_id)).await;
    assert!(
        self_cmp["score_delta"] == 0.0
            && self_cmp["warnings"]
                .as_array()
                .unwrap()
                .iter()
                .any(|w| w.as_str().unwrap().contains("same entry"))
    );
    assert_eq!(
        code(&embedded, "compare_bench_entries", pair(&base_id, "be_missing")).await,
        "bench_entry_not_found"
    );

    let open = store
        .benches()
        .unwrap()
        .start_entry(
            &*store,
            &bench_id,
            folo_api::StartBenchEntry {
                contestant: folo_api::BenchContestantSpec::External {
                    scored: true,
                    open: true,
                    predictions: vec![],
                },
                name: Some("unfinished".into()),
                max_images: None,
                conditions: None,
            },
        )
        .unwrap();
    store.benches().unwrap().stop_entry(&bench_id, &open.id).unwrap();
    let not_done = err(&embedded, "compare_bench_entries", pair(&base_id, &open.id)).await;
    let hint = not_done.body.hint.as_deref().unwrap_or("");
    assert!(
        not_done.body.code == "bench_entry_not_done"
            && hint.contains("rerun")
            && !hint.contains("wait for")
            && !hint.contains("<compare terminal>")
    );

    // Proxy parity for generated fingerprint, compare_bench_entries, and folo_info CPU SIMD.
    let srv = LoopbackServer::start(store.clone()).await;
    let proxied = proxy_mcp(&srv.url, home.path(), false);
    let g2 = ok(&proxied, "create_benchmark", gen_args("gen-proxied")).await;
    assert_eq!(
        d1["fingerprint"],
        ok(&proxied, "get_benchmark", json!({ "benchmark_id": g2["id"] })).await["fingerprint"]
    );
    let cmp_http = ok(&proxied, "compare_bench_entries", cmp_args).await;
    assert_eq!(
        (&cmp_http["score_delta"], &cmp_http["conditions"]),
        (&cmp["score_delta"], &cmp["conditions"])
    );
    for s in [&embedded, &proxied] {
        let simd = &ok(s, "folo_info", json!({})).await["devices"]["cpu"]["simd"];
        assert!(simd["avx512_vnni"].is_boolean() && !simd["int8_kernel"].as_str().unwrap().is_empty());
    }
    assert_eq!(
        code(&embedded, "train", json!({ "dataset_id": "ds_missing", "max_preempt_retries": 2 })).await,
        "invalid_config"
    );
    let old_mcp =
        proxy_mcp_features("http://127.0.0.1:9", home.path(), false, &[folo_api::FEATURE_VISION_BENCH]);
    assert_eq!(
        code(
            &old_mcp,
            "create_benchmark",
            json!({ "name": "gen-old", "generated": { "images": 4, "imgsz": 64 } })
        )
        .await,
        "not_implemented"
    );

    srv.shutdown().await;
    store.shutdown();
}
