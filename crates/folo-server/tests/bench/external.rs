//! External entries: checked and scored, filled in parts, expiry, and finish racing stop.

use std::time::Duration;

use axum::http::StatusCode;
use folo_server::api::*;
use folo_test_support::TestDir;
use serde_json::{Value, json};

use super::harness::{
    Fixture, Step, TIMEOUT, axis, external, open_entry, parts, post_req, setup, small_plan, truth_predictions,
};

#[tokio::test(flavor = "multi_thread")]
async fn external_entries_are_checked_and_scored() {
    let (_t, f, _, b, entries) = setup("bench-external", 20, small_plan()).await;
    let c = &f.c;
    let images = f.page(&b.id, "").await.images;
    let n_boxes: usize = images.iter().map(|i| i.boxes.len()).sum();
    assert!(n_boxes >= 3);

    let p: BenchEntry =
        c.post(&entries, external("perfect", true, f.small_plan_truth(&b.id, 1.0, 1.0).await)).await;
    assert_eq!(
        (p.status, p.contestant, p.conditions, p.scored),
        (BenchEntryStatus::Done, BenchContestant::External, true, true)
    );
    let sc = p.score.unwrap();
    assert!(!sc.partial && (sc.total - 100.0).abs() < 1e-3 && (p.map50_95.unwrap() - 1.0).abs() < 1e-6);
    for a in BenchAxis::ALL {
        assert!((axis(&sc, a).unwrap() - 1.0).abs() < 1e-6, "{a:?}");
    }
    assert_eq!(
        (p.ci95, p.conditions_run, p.progress.done, p.progress.total, p.images),
        (Some([1.0, 1.0]), 2, 16, 16, 4)
    );
    let r = f.result(&b.id, &p.id).await;
    let rob = r.robustness.unwrap();
    assert_eq!(rob.conditions.iter().map(|x| x.condition.as_str()).collect::<Vec<_>>(), ["haze", "distance"]);
    assert_eq!(
        (rob.conditions[0].points.len(), r.self_labeling.readiness, r.localization.mean_iou),
        (2, BenchReadiness::Ready, Some(1.0))
    );

    let shifted: Vec<Value> = images.iter().map(|im| {
        let boxes: Vec<Value> = im.boxes.iter().map(|bx| {
            let d = (bx.x2 - bx.x1) * 0.1;
            json!({ "class": bx.class, "score": 0.9, "x1": bx.x1 + d, "y1": bx.y1, "x2": bx.x2 + d, "y2": bx.y2 })
        }).collect();
        json!({ "image": im.id, "boxes": boxes })
    }).collect();
    let s: BenchEntry = c.post(&entries, external("shifted", true, shifted)).await;
    let sc = s.score.unwrap();
    let (iou, near) = (0.9f32 / 1.1, |a: Option<f32>, v: f32| (a.unwrap() - v).abs() < 1e-3);
    let ci = s.ci95.unwrap();
    assert!(
        sc.partial && axis(&sc, BenchAxis::Robustness).is_none() && !s.conditions && s.conditions_run == 0
    );
    assert!(ci[0] <= s.map50_95.unwrap() && s.map50_95.unwrap() <= ci[1]);
    assert!(
        near(axis(&sc, BenchAxis::Accuracy), 0.7)
            && near(axis(&sc, BenchAxis::Localization), (iou - 0.5) / 0.5)
    );
    assert!(near(axis(&sc, BenchAxis::Calibration), 0.9) && near(axis(&sc, BenchAxis::SelfLabeling), 1.0));
    assert!((sc.total - 100.0 * (0.35 * 0.7 + 0.2 + 0.1 * 0.9 + 0.1 * (iou - 0.5) / 0.5) / 0.75).abs() < 0.1);

    let mut missing = truth_predictions(&images, None, 1.0);
    let with = images.iter().position(|i| !i.boxes.is_empty()).unwrap();
    missing[with]["boxes"].as_array_mut().unwrap().remove(0);
    let m: BenchEntry = c.post(&entries, external("missing", false, missing)).await;
    let ms = m.score.unwrap();
    let (acc, sl) = (axis(&ms, BenchAxis::Accuracy).unwrap(), (n_boxes - 1) as f32 / n_boxes as f32);
    assert!(!m.scored && ms.partial && axis(&ms, BenchAxis::Calibration).is_none() && acc < 1.0 && acc > 0.5);
    assert!(near(axis(&ms, BenchAxis::SelfLabeling), sl) && near(axis(&ms, BenchAxis::Localization), 1.0));
    assert!((ms.total - 100.0 * (0.35 * acc + 0.2 * sl + 0.1) / 0.65).abs() < 1e-3);

    let gal = f.gallery(&b.id, &m.id, "?sort=worst").await;
    assert_eq!((gal.total, &*gal.images[0].image.id, gal.images[0].missed), (4, &*images[with].id, 1));
    assert!(gal.images[1..].iter().all(|i| i.missed == 0 && i.wrong == 0));
    let ord = f.gallery(&b.id, &p.id, "?limit=2&offset=1").await;
    assert_eq!(ord.images.iter().map(|i| i.image.id.as_str()).collect::<Vec<_>>(), ["2", "3"]);
    c.err_get(&format!("{entries}/{}/images?sort=best", m.id), 400, "invalid_query").await;

    let board: BenchEntryList = c.get(&entries).await;
    assert_eq!(
        board.entries.iter().map(|e| e.name.as_str()).collect::<Vec<_>>(),
        ["perfect", "missing", "shifted"]
    );
    let uri = format!("/api/bench/benchmarks/{}", b.id);
    let bb: Bench = c.get(&uri).await;
    let best = bb.best.unwrap();
    assert_eq!((bb.entries, best.entry_id, best.partial, bb.active), (3, p.id.clone(), false, false));
    c.err_put(&uri, json!({ "plan": { "conditions": [] } }), 409, "bench_frozen").await;
    let _: Bench = c.put(&uri, json!({ "name": "still mine" })).await;

    let clean = truth_predictions(&images, None, 1.0);
    let mut extra = clean.clone();
    extra.push(json!({ "image": "99", "boxes": [] }));
    c.err_posts(&entries, &[
        (external("x", true, extra), 400, "invalid_body", "the benchmark has no image '99'"),
        (json!({ "contestant": { "kind": "external", "predictions": clean.clone() } }), 400, "invalid_body", "name is required"),
        (json!({ "name": "x", "max_images": 2, "contestant": { "kind": "external", "predictions": clean.clone() } }), 400, "invalid_body", "not for an external contestant"),
    ]).await;
    c.err_get(&format!("{entries}/be_none"), 404, "bench_entry_not_found").await;
    c.err_post(&format!("{entries}/{}/stop", p.id), json!({}), 409, "bench_entry_not_active").await;

    let bx = json!({ "class": 0, "score": 0.0123456789, "x1": 1.0000001, "y1": 1.0000001, "x2": 3.0000001, "y2": 9.0000001 });
    let mut big = clean;
    for im in &mut big {
        im["boxes"] = json!(vec![bx.clone(); 1000]);
    }
    let mut body = external("big", true, big);
    body["comment"] = json!("x".repeat(2 << 20));
    assert!(body.to_string().len() > 2 << 20);
    assert_eq!(c.post::<BenchEntry>(&entries, body).await.status, BenchEntryStatus::Done);
}

async fn records(f: &Fixture, bench: &str, shift: f32) -> Vec<Value> {
    let mut out = Vec::new();
    for v in [None, Some(("haze", 1)), Some(("haze", 3)), Some(("distance", 2))] {
        let q = v.map_or(String::new(), |(c, s)| format!("&condition={c}&severity={s}"));
        for (k, im) in f.page(bench, &q).await.images.iter().enumerate() {
            let mut boxes: Vec<Value> = im.boxes.iter().enumerate().map(|(j, b)| {
                let s = 0.3 + 0.07 * ((k + j) % 9) as f32;
                json!({ "class": b.class, "score": s, "x1": b.x1 + shift, "y1": b.y1, "x2": b.x2 + shift, "y2": b.y2 })
            }).collect();
            boxes.push(json!({ "class": 0, "score": 0.2, "x1": 1, "y1": 1, "x2": 9, "y2": 9 }));
            let mut r = json!({ "image": im.id, "boxes": boxes });
            if let Some((c, s)) = v {
                r["condition"] = json!(c);
                r["severity"] = json!(s);
            }
            out.push(r);
        }
    }
    out
}

fn comparable(mut r: Value) -> Value {
    for k in ["id", "name", "created", "finished"] {
        r["entry"].as_object_mut().unwrap().remove(k);
    }
    r
}

#[tokio::test(flavor = "multi_thread")]
async fn open_external_entries_are_filled_in_parts() {
    let (t, f, _, b, entries) = setup("bench-open", 20, small_plan()).await;
    let (home, c) = (t.join("home"), &f.c);
    let all = records(&f, &b.id, 2.0).await;
    assert_eq!(all.len(), 16);

    let whole: BenchEntry = c.post(&entries, external("whole", true, all.clone())).await;
    let mut ev = f.events(&b.id).await;
    assert_eq!(ev.next_json(TIMEOUT).await.0, "bench");
    let mut order = all.clone();
    order.reverse();
    assert!(order[12..].iter().all(|r| r.get("condition").is_none()));
    let o: BenchEntry = c.post(&entries, open_entry("parts", order[..3].to_vec())).await;
    assert_eq!(
        (o.status, o.progress.done, o.progress.total, o.score),
        (BenchEntryStatus::Running, 3, 16, None)
    );
    let (n, d) = ev.next_json(TIMEOUT).await;
    assert_eq!((n.as_str(), d["status"].as_str()), ("entry", Some("running")));
    let (n, d) = ev.next_json(TIMEOUT).await;
    assert_eq!((n.as_str(), d["active"].as_bool()), ("bench", Some(true)));

    for ch in order[3..].chunks(5) {
        assert_eq!(f.send_parts(&b.id, &o.id, ch).await.status, BenchEntryStatus::Running);
    }
    let done = f.finish_entry(&b.id, &o.id).await;
    assert_eq!((done.status, done.progress.done, done.progress.total), (BenchEntryStatus::Done, 16, 16));
    assert_eq!(
        comparable(c.get(&format!("{entries}/{}/result", whole.id)).await),
        comparable(c.get(&format!("{entries}/{}/result", o.id)).await)
    );
    assert_eq!(
        c.get::<Value>(&format!("{entries}/{}/images?sort=worst", whole.id)).await,
        c.get::<Value>(&format!("{entries}/{}/images?sort=worst", o.id)).await
    );
    let mut seen = Vec::new();
    loop {
        let (n, d) = ev.next_json(TIMEOUT).await;
        seen.push((n.clone(), d["status"].as_str().map(str::to_string), d["active"].as_bool()));
        if n == "bench" {
            break;
        }
    }
    assert_eq!(seen.last().unwrap(), &("bench".to_string(), None, Some(false)), "{seen:?}");
    assert!(seen.iter().any(|s| s.0 == "entry" && s.1.as_deref() == Some("done")), "{seen:?}");

    let perfect = f.small_plan_truth(&b.id, 1.0, 1.0).await;
    let p: BenchEntry = c.post(&entries, open_entry("perfect", vec![])).await;
    assert_eq!((p.progress.done, p.progress.total), (0, 16));
    for pass in perfect.chunks(4).rev() {
        f.send_parts(&b.id, &p.id, pass).await;
    }
    let p = f.finish_entry(&b.id, &p.id).await;
    let sc = p.score.unwrap();
    assert!((sc.total - 100.0).abs() < 1e-3 && !sc.partial && p.conditions && p.conditions_run == 2);

    let e: BenchEntry = c.post(&entries, open_entry("fixable", all[..2].to_vec())).await;
    let euri = format!("{entries}/{}", e.id);
    assert_eq!(f.send_parts(&b.id, &e.id, &all[..2]).await.progress.done, 2);
    let mut changed = all[1].clone();
    changed["boxes"] = json!([]);
    let mut bad = all[2..4].to_vec();
    bad[1]["boxes"][0]["class"] = json!(7);
    c.err_posts(
        &format!("{euri}/predictions"),
        &[
            (
                parts(&[all[2].clone(), changed]),
                400,
                "invalid_body",
                "prediction 2 (image '2', unchanged) was received in an earlier part with other boxes",
            ),
            (parts(&bad), 400, "invalid_body", "prediction 2 (image '4', unchanged), box 1: class 7"),
        ],
    )
    .await;
    let now = f.entry(&b.id, &e.id).await;
    assert_eq!((now.status, now.progress.done), (BenchEntryStatus::Running, 2));
    assert!(
        c.err_post(&format!("{euri}/finish"), json!({}), 400, "invalid_body")
            .await
            .message
            .contains("no prediction for image '3' (unchanged)")
    );
    f.send_parts(&b.id, &e.id, &all[2..5]).await;
    assert!(
        c.err_post(&format!("{euri}/finish"), json!({}), 400, "invalid_body")
            .await
            .message
            .contains("condition 'haze' is answered, but not for image '2' at severity 1")
    );
    assert_eq!(f.entry(&b.id, &e.id).await.status, BenchEntryStatus::Running);
    f.send_parts(&b.id, &e.id, &all[5..]).await;
    let fixed = f.finish_entry(&b.id, &e.id).await;
    assert_eq!((fixed.status, fixed.score), (BenchEntryStatus::Done, done.score));

    for target in [&euri, &format!("{entries}/{}", whole.id)] {
        c.err_post(&format!("{target}/predictions"), parts(&all[..1]), 409, "bench_entry_not_open").await;
        c.err_post(&format!("{target}/finish"), json!({}), 409, "bench_entry_not_open").await;
    }
    f.agent.script(vec![Step::Hold, Step::Hold]);
    let ag: BenchEntry =
        c.post(&entries, json!({ "contestant": { "kind": "agent", "agent": "claude" } })).await;
    let auri = format!("{entries}/{}", ag.id);
    assert!(
        c.err_post(&format!("{auri}/predictions"), parts(&all[..1]), 409, "bench_entry_not_open")
            .await
            .message
            .contains("an agent entry")
    );
    c.err_post(&format!("{auri}/finish"), json!({}), 409, "bench_entry_not_open").await;
    f.stop_entry(&b.id, &ag.id).await;
    assert_eq!(f.ended(&b.id, &ag.id).await.status, BenchEntryStatus::Stopped);
    c.err_post(&format!("{entries}/be_none/finish"), json!({}), 404, "bench_entry_not_found").await;

    let s: BenchEntry = c.post(&entries, open_entry("stopped", all[..4].to_vec())).await;
    let suri = format!("{entries}/{}", s.id);
    let buri = format!("/api/bench/benchmarks/{}", b.id);
    assert!(c.get::<Bench>(&buri).await.active);
    c.err_del(&suri, 409, "bench_entry_active").await;
    c.err_del(&buri, 409, "bench_active").await;
    let st = f.stop_entry(&b.id, &s.id).await;
    assert_eq!((st.status, st.score), (BenchEntryStatus::Stopped, None));
    c.err_post(&format!("{suri}/predictions"), parts(&all[4..5]), 409, "bench_entry_not_open").await;
    c.err_post(&format!("{suri}/stop"), json!({}), 409, "bench_entry_not_active").await;
    assert!(!c.get::<Bench>(&buri).await.active);
    c.del(&suri).await;

    let w: BenchEntry = c.post(&entries, open_entry("unwritable", all.clone())).await;
    let file = home.join("bench").join(&b.id).join("entries").join(format!("{}.json", w.id));
    std::fs::remove_file(&file).unwrap();
    std::fs::create_dir(&file).unwrap();
    let wf = f.finish_entry(&b.id, &w.id).await;
    assert_eq!((wf.status, wf.score), (BenchEntryStatus::Failed, None));
    assert!(wf.error.as_deref().unwrap().starts_with("the entry's result could not be written"));
    c.err_get(&format!("{entries}/{}/result", w.id), 409, "bench_entry_not_done").await;
    std::fs::remove_dir(&file).unwrap();

    let left: BenchEntry = c.post(&entries, open_entry("left", all[..4].to_vec())).await;
    drop((ev, f));
    let f = Fixture::new(&home);
    let l = f.entry(&b.id, &left.id).await;
    assert_eq!(
        (l.status, l.error.as_deref()),
        (BenchEntryStatus::Failed, Some("the server stopped before the entry finished"))
    );
    f.c.err_post(&format!("{entries}/{}/finish", left.id), json!({}), 409, "bench_entry_not_open").await;
}

#[tokio::test(flavor = "multi_thread")]
async fn open_entries_expire_without_parts() {
    let t = TestDir::new("bench-expire");
    let timeout = Duration::from_secs(3600);
    let f = Fixture::with(&t.join("home"), |s| s.bench_open_timeout(timeout));
    let ds = f.ds("shapes", 10).await;
    let b = f.bench(json!({ "name": "b", "source": { "kind": "dataset", "dataset_id": ds.id }, "plan": { "conditions": [] } })).await;
    let entries = format!("/api/bench/benchmarks/{}/entries", b.id);
    let all = truth_predictions(&f.page(&b.id, "").await.images, None, 0.9);
    let mut ev = f.events(&b.id).await;
    assert_eq!(ev.next_json(TIMEOUT).await.0, "bench");

    let kept: BenchEntry = f.c.post(&entries, open_entry("kept", vec![])).await;
    f.send_parts(&b.id, &kept.id, &all).await;
    let left: BenchEntry = f.c.post(&entries, open_entry("left", vec![])).await;
    let opened = std::time::Instant::now();
    while std::time::Instant::now() <= opened {
        std::thread::yield_now();
    }
    f.send_parts(&b.id, &kept.id, &all[..1]).await;

    f.store.expire_bench_entries_at(opened);
    assert!(f.entry(&b.id, &left.id).await.status.is_active());
    f.store.expire_bench_entries_at(opened + timeout);
    let l = f.entry(&b.id, &left.id).await;
    assert_eq!(
        (l.status, l.error.as_deref()),
        (BenchEntryStatus::Failed, Some("no predictions arrived for 60 minutes"))
    );
    assert!(l.hint.is_some() && l.finished.is_some());
    f.c.err_post(&format!("{entries}/{}/finish", left.id), json!({}), 409, "bench_entry_not_open").await;
    assert_eq!(f.finish_entry(&b.id, &kept.id).await.status, BenchEntryStatus::Done);
    assert!(!f.c.get::<Bench>(&format!("/api/bench/benchmarks/{}", b.id)).await.active);

    let mut actives = Vec::new();
    while actives.last() != Some(&false) {
        let (n, d) = ev.next_json(TIMEOUT).await;
        if n == "bench" {
            actives.push(d["active"].as_bool().unwrap());
        }
    }
    assert!(actives.contains(&true));
}

#[tokio::test(flavor = "multi_thread")]
async fn finish_and_stop_race_without_a_hang_and_one_wins() {
    let (_t, f, _, b, entries) = setup("bench-race", 10, json!({ "conditions": [] })).await;
    let all = truth_predictions(&f.page(&b.id, "").await.images, None, 0.9);
    for i in 0..40 {
        let e: BenchEntry = f.c.post(&entries, open_entry(&format!("race {i}"), all.clone())).await;
        let uri = format!("{entries}/{}", e.id);
        let race = async {
            tokio::join!(
                f.c.send(post_req(&format!("{uri}/finish"), json!({}))),
                f.c.send(post_req(&format!("{uri}/stop"), json!({})))
            )
        };
        let ((fs, _, _), (ss, _, _)) =
            tokio::time::timeout(Duration::from_secs(20), race).await.expect("no hang");
        let end = f.entry(&b.id, &e.id).await;
        match end.status {
            BenchEntryStatus::Done => assert_eq!((fs, ss), (StatusCode::OK, StatusCode::CONFLICT)),
            BenchEntryStatus::Stopped => {
                assert_eq!((ss, fs), (StatusCode::OK, StatusCode::CONFLICT));
                assert!(end.score.is_none());
            }
            other => panic!("ended {other:?}"),
        }
    }
}
