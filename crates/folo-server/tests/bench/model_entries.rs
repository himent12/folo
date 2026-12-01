//! Model entries: run on the queue, and agree with validation.

use folo_server::api::*;
use folo_test_support::TestDir;
use serde_json::json;

use super::harness::{Fixture, TIMEOUT, axis, small_plan};

#[tokio::test(flavor = "multi_thread")]
async fn model_entries_run_on_the_queue_and_agree_with_validation() {
    let t = TestDir::new("bench-model");
    let home = t.join("home");
    let f = Fixture::new(&home);
    let c = &f.c;
    let ds = f.ds("shapes", 20).await;
    let src = json!({ "kind": "dataset", "dataset_id": ds.id });
    let val: ImagePage = c.get(&format!("/api/datasets/{}/images?split=val", ds.id)).await;
    let mut seed = 0;
    let b = loop {
        let b = f.bench(json!({ "name": "b", "source": src, "plan": small_plan(), "seed": seed })).await;
        let order: Vec<String> = f.page(&b.id, "").await.images.into_iter().map(|i| i.file).collect();
        if val.images.iter().zip(&order).all(|(v, o)| v.file.ends_with(o.as_str())) {
            break b;
        }
        seed += 1;
        assert!(seed < 500);
    };
    let entries = format!("/api/bench/benchmarks/{}/entries", b.id);
    let m = f.model(&home, "shapes-n", &["circle", "square"], 1, true).await;
    let n = b.images;

    let mut ev = f.events(&b.id).await;
    assert_eq!(ev.next_json(TIMEOUT).await.0, "bench");
    let run_m = json!({ "contestant": { "kind": "model", "model_id": m } });
    let e: BenchEntry = c.post(&entries, run_m.clone()).await;
    assert!(
        e.id.starts_with("be_")
            && e.status == BenchEntryStatus::Queued
            && e.missing_classes.is_empty()
            && e.fingerprint == b.fingerprint
    );
    assert_eq!(
        (&*e.name, e.images, e.conditions, e.scored, e.progress.total),
        ("shapes-n", n, true, true, 4 * n)
    );
    assert!(
        matches!(&e.contestant, BenchContestant::Model { model_id, arch, imgsz: 64, .. } if *model_id == m && arch == "folo-n")
    );

    let done = f.ended(&b.id, &e.id).await;
    assert_eq!(
        (done.status, done.progress.done, done.progress.total, done.conditions_run, done.ci95.is_some()),
        (BenchEntryStatus::Done, 4 * n, 4 * n, 2, true)
    );
    let sc = done.score.clone().unwrap();
    let spd = done.speed.clone().unwrap();
    assert!(
        sc.partial == axis(&sc, BenchAxis::Calibration).is_none()
            && spd.device == "cpu"
            && spd.ms_per_image > 0.0
    );

    let (mut seen, mut active) = (Vec::new(), Vec::new());
    loop {
        let (name, data) = ev.next_json(TIMEOUT).await;
        if name == "bench" {
            active.push(data["active"].as_bool().unwrap());
        } else if name == "entry" {
            let st = data["status"].as_str().unwrap().to_string();
            seen.push((st.clone(), data["progress"]["condition"].as_str().map(str::to_string)));
            if st == "done" {
                break;
            }
        }
    }
    assert_eq!((&*seen[0].0, active.as_slice()), ("queued", &[true][..]));
    assert!(seen.iter().any(|(s, _)| s == "running"));
    let (name, data) = ev.next_json(TIMEOUT).await;
    assert_eq!((&*name, data["active"].as_bool(), data["entries"].as_u64()), ("bench", Some(false), Some(1)));

    let r = f.result(&b.id, &e.id).await;
    assert_eq!(
        (&r.entry, r.robustness.as_ref().unwrap().conditions.len(), r.self_labeling.curve.len()),
        (&done, 2, 101)
    );
    assert!(r.calibration.is_some() || r.accuracy.map50_95 == 0.0);
    let gal = f.gallery(&b.id, &e.id, "").await;
    assert_eq!(gal.total, n);
    for im in &gal.images {
        assert!(im.detections.iter().all(|d| d.score >= r.accuracy.best_conf && d.class < 2));
        assert!(im.missed as usize <= im.image.boxes.len());
        assert_eq!(im.detections.len() as u32 - im.wrong + im.missed, im.image.boxes.len() as u32);
    }
    let v: ValReport =
        c.post("/api/val", json!({ "model_id": m, "dataset_id": ds.id, "split": "val" })).await;
    assert!(v.images == n && v.val.map50 > 0.0);
    assert!(
        (r.accuracy.map50_95 - v.val.map50_95).abs() < 1e-5 && (r.accuracy.map50 - v.val.map50).abs() < 1e-5
    );

    let partly = f.model(&home, "squares", &["Square", "triangle"], 2, false).await;
    let p: BenchEntry = c.post(&entries, json!({ "contestant": { "kind": "model", "model_id": partly }, "conditions": false, "max_images": 2 })).await;
    assert_eq!(
        (p.missing_classes, p.images, p.conditions, p.progress.total),
        (vec!["circle".into()], 2, false, 2)
    );
    let pets = f.model(&home, "pets", &["dog", "cat"], 3, false).await;
    assert!(
        c.err_post(
            &entries,
            json!({ "contestant": { "kind": "model", "model_id": pets } }),
            400,
            "bench_class_mismatch"
        )
        .await
        .message
        .contains("dog")
    );
    c.err_post(
        &entries,
        json!({ "contestant": { "kind": "model", "model_id": "m_none" } }),
        404,
        "model_not_found",
    )
    .await;
    assert!(f.ended(&b.id, &p.id).await.score.unwrap().partial);
    let r2 = f.result(&b.id, &p.id).await;
    assert!(r2.robustness.is_none() && r2.accuracy.per_class.iter().all(|x| x.class < 2));

    let (a, w): (BenchEntry, BenchEntry) =
        (c.post(&entries, run_m.clone()).await, c.post(&entries, run_m.clone()).await);
    assert!(matches!(
        f.stop_entry(&b.id, &w.id).await.status,
        BenchEntryStatus::Stopped | BenchEntryStatus::Stopping
    ));
    assert_eq!(f.ended(&b.id, &w.id).await.status, BenchEntryStatus::Stopped);
    c.err_get(&format!("{entries}/{}/result", w.id), 409, "bench_entry_not_done").await;
    assert_eq!(f.ended(&b.id, &a.id).await.status, BenchEntryStatus::Done);

    f.store.hold_bench_entries(true);
    let r: BenchEntry = c.post(&entries, run_m).await;
    f.held(&b.id, &r.id).await;
    assert_eq!(f.stop_entry(&b.id, &r.id).await.status, BenchEntryStatus::Stopping);
    f.store.hold_bench_entries(false);
    let s = f.ended(&b.id, &r.id).await;
    assert_eq!((s.status, s.score, s.map50_95), (BenchEntryStatus::Stopped, None, None));
}
