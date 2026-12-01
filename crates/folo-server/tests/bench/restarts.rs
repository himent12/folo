//! Restarts and shutdown.

use std::time::Duration;

use folo_server::api::*;
use folo_server::{RealStore, Store};
use folo_test_support::TestDir;
use serde_json::{Value, json};

use super::harness::{Fixture, Step, TIMEOUT, patch_json, setup, small_plan, wait_async};

#[tokio::test(flavor = "multi_thread")]
async fn entries_and_loops_left_active_fail_at_the_next_start() {
    let (t, f, _, b, entries) = setup("bench-restart", 10, small_plan()).await;
    let home = t.join("home");
    f.agent.script(vec![Step::Hold]);
    let e: BenchEntry =
        f.c.post(&entries, json!({ "contestant": { "kind": "agent", "agent": "claude" } })).await;
    f.store.shutdown();
    let s = f.entry(&b.id, &e.id).await;
    assert_eq!(
        (s.status, s.error.as_deref()),
        (BenchEntryStatus::Failed, Some("the server stopped before the entry finished"))
    );
    drop(f);

    let dir = home.join("bench").join(&b.id);
    patch_json(&dir.join("entries").join(format!("{}.json", e.id)), |v| {
        v["entry"]["status"] = json!("running");
        v["entry"]["error"] = Value::Null;
        v["entry"]["finished"] = Value::Null;
    });
    let lp = json!({ "version": 1, "loop": {
        "id": "bl_1", "bench_id": b.id, "name": "l", "status": "running", "phase": "training",
        "created": "2026-11-09T00:00:00Z", "finished": null,
        "config": { "teacher": "m_1", "pool": { "kind": "label_job", "job_id": "lb_1" } },
        "generations": [{ "generation": 0, "labels": null, "run_id": null, "model_id": "m_1", "model_name": "t",
                          "entry_id": e.id, "score": 40.0, "map50_95": 0.3, "ci95": [0.2, 0.4] }],
        "verdict": null, "error": null } });
    std::fs::create_dir_all(dir.join("loops")).unwrap();
    std::fs::write(dir.join("loops/bl_1.json"), lp.to_string()).unwrap();
    std::fs::write(dir.join("loops/broken.json"), "{").unwrap();
    let unf = home.join("bench/bn_unfinished");
    std::fs::create_dir_all(unf.join("images")).unwrap();
    std::fs::write(unf.join("images/a.jpg"), b"x").unwrap();

    let f = Fixture::new(&home);
    assert!(!unf.exists());
    let ge = f.entry(&b.id, &e.id).await;
    assert_eq!(
        (ge.status, ge.error.as_deref()),
        (BenchEntryStatus::Failed, Some("the server stopped before the entry finished"))
    );
    assert!(ge.hint.is_some() && ge.finished.is_some());
    let l: BenchLoop = f.c.get(&format!("/api/bench/benchmarks/{}/loops/bl_1", b.id)).await;
    assert_eq!(
        (l.status, l.phase, l.error.as_deref(), l.generations.len()),
        (BenchLoopStatus::Failed, None, Some("the server stopped"), 1)
    );
    assert_eq!(
        f.c.get::<BenchLoopList>(&format!("/api/bench/benchmarks/{}/loops", b.id)).await.loops.len(),
        1
    );
    assert!(dir.join("loops/broken.json").is_file());
    let saved: Value = serde_json::from_slice(&std::fs::read(dir.join("loops/bl_1.json")).unwrap()).unwrap();
    assert_eq!(saved["loop"]["status"], "failed");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_stop_that_was_accepted_survives_the_server_stopping() {
    let (t, f, ds, b, entries) = setup("bench-stopping", 20, small_plan()).await;
    let home = t.join("home");
    let teacher = f.model(&home, "teacher", &["circle", "square"], 7, false).await;
    f.store.hold_bench_entries(true);
    let e: BenchEntry =
        f.c.post(&entries, json!({ "contestant": { "kind": "model", "model_id": teacher } })).await;
    f.held(&b.id, &e.id).await;
    assert_eq!(f.stop_entry(&b.id, &e.id).await.status, BenchEntryStatus::Stopping);
    f.store.shutdown();
    let s = f.entry(&b.id, &e.id).await;
    assert_eq!((s.status, s.error.as_deref()), (BenchEntryStatus::Stopped, None));
    drop(f);

    let dir = home.join("bench").join(&b.id);
    patch_json(&dir.join("entries").join(format!("{}.json", e.id)), |v| {
        v["entry"]["status"] = json!("stopping");
        v["entry"]["finished"] = Value::Null;
    });
    let loop_id = {
        let f = Fixture::new(&home);
        let got = f.entry(&b.id, &e.id).await;
        assert_eq!(
            (got.status, got.error.as_deref(), got.finished.is_some()),
            (BenchEntryStatus::Stopped, None, true)
        );

        f.store.hold_bench_entries(true);
        let loops = format!("/api/bench/benchmarks/{}/loops", b.id);
        let l: BenchLoop = f.c.post(
            &loops,
            json!({ "teacher": teacher, "pool": { "kind": "dataset", "dataset_id": ds.id, "split": "train" }, "student": { "epochs": 1, "imgsz": 64, "batch": 4, "device": "cpu" } }),
        ).await;
        let gen0 = wait_async("gen0", TIMEOUT, || async {
            f.c.get::<BenchLoop>(&format!("{loops}/{}", l.id))
                .await
                .generations
                .first()
                .and_then(|g| g.entry_id.clone())
        })
        .await;
        f.held(&b.id, &gen0).await;
        assert_eq!(
            f.c.post::<BenchLoop>(&format!("{loops}/{}/stop", l.id), json!({})).await.status,
            BenchLoopStatus::Stopping
        );
        f.store.shutdown();
        let s: BenchLoop = f.c.get(&format!("{loops}/{}", l.id)).await;
        assert_eq!((s.status, s.error.as_deref()), (BenchLoopStatus::Stopped, None));
        l.id
    };
    patch_json(&dir.join("loops").join(format!("{loop_id}.json")), |v| {
        v["loop"]["status"] = json!("stopping");
        v["loop"]["finished"] = Value::Null;
    });
    let f = Fixture::new(&home);
    let l: BenchLoop = f.c.get(&format!("/api/bench/benchmarks/{}/loops/{loop_id}", b.id)).await;
    assert_eq!((l.status, l.error.as_deref(), l.finished.is_some()), (BenchLoopStatus::Stopped, None, true));
}

#[tokio::test(flavor = "multi_thread")]
async fn benchmarks_and_loops_keep_their_order_after_a_restart() {
    let t = TestDir::new("bench-order");
    let home = t.join("home");
    let (benches, bid, loops) = {
        let f = Fixture::new(&home);
        let ds = f.ds("shapes", 20).await;
        let src = json!({ "kind": "dataset", "dataset_id": ds.id, "split": "val" });
        let mut made: Vec<Bench> = Vec::new();
        for i in 0..12 {
            let b = f.bench(json!({ "name": format!("b{i}"), "source": src, "max_images": 1, "plan": { "conditions": [] } })).await;
            if let Some(prev) = made.last() {
                assert!(b.created > prev.created);
            }
            made.push(b);
        }
        let benches: Vec<String> =
            f.c.get::<BenchList>("/api/bench/benchmarks")
                .await
                .benchmarks
                .into_iter()
                .map(|b| b.id)
                .collect();
        assert_eq!(benches, made.iter().rev().map(|b| b.id.clone()).collect::<Vec<_>>());
        let bid = made[0].id.clone();
        let teacher = f.model(&home, "teacher", &["circle", "square"], 7, false).await;
        let luri = format!("/api/bench/benchmarks/{bid}/loops");
        let pool = json!({ "kind": "dataset", "dataset_id": ds.id, "split": "train" });
        let mut started: Vec<BenchLoop> = Vec::new();
        for _ in 0..4 {
            let l: BenchLoop = f.c.post(&luri, json!({ "teacher": teacher, "pool": pool })).await;
            if let Some(prev) = started.last() {
                assert!(l.created > prev.created);
            }
            started.push(l);
        }
        for l in &started {
            f.loop_ended(&bid, &l.id).await;
        }
        let loops: Vec<String> =
            f.c.get::<BenchLoopList>(&luri).await.loops.into_iter().map(|l| l.id).collect();
        assert_eq!(loops, started.iter().rev().map(|l| l.id.clone()).collect::<Vec<_>>());
        (benches, bid, loops)
    };
    let f = Fixture::new(&home);
    assert_eq!(
        f.c.get::<BenchList>("/api/bench/benchmarks")
            .await
            .benchmarks
            .into_iter()
            .map(|b| b.id)
            .collect::<Vec<_>>(),
        benches
    );
    assert_eq!(
        f.c.get::<BenchLoopList>(&format!("/api/bench/benchmarks/{bid}/loops"))
            .await
            .loops
            .into_iter()
            .map(|l| l.id)
            .collect::<Vec<_>>(),
        loops
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn a_damaged_benchmark_record_does_not_hide_its_backup() {
    let (t, f, _, b, _) = setup("bench-copy-damaged", 10, small_plan()).await;
    let home = t.join("home");
    f.store.shutdown();
    drop(f);

    let dir = home.join("bench").join(&b.id);
    let saved: Value = serde_json::from_slice(&std::fs::read(dir.join("bench.json")).unwrap()).unwrap();
    let copy = home.join("bench").join(format!("{} - Copy", b.id));
    std::fs::create_dir_all(&copy).unwrap();
    std::fs::write(copy.join("bench.json"), saved.to_string()).unwrap();
    let mut newer = saved;
    newer["version"] = json!(999);
    for damaged in [newer, json!({ "id": b.id })] {
        std::fs::write(dir.join("bench.json"), damaged.to_string()).unwrap();
        let f = Fixture::new(&home);
        assert_eq!(f.c.get::<BenchList>("/api/bench/benchmarks").await.benchmarks.len(), 1);
        assert_eq!(f.c.get::<Bench>(&format!("/api/bench/benchmarks/{}", b.id)).await.name, "b");
        f.store.shutdown();
    }
}

#[test]
fn shutdown_returns_with_an_idle_worker() {
    let t = TestDir::new("bench-shutdown");
    for i in 0..25 {
        let home = t.join(format!("home{i}"));
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let store = RealStore::open(home).device("cpu");
            store.shutdown();
            drop(store);
            let _ = tx.send(());
        });
        rx.recv_timeout(Duration::from_secs(30)).expect("shutdown returned");
    }
}
