//! External entries (checked, scored, filled in parts, expiry, finish/stop race) and self-improvement loops.

use std::path::Path;
use std::time::Duration;

use axum::http::StatusCode;
use folo_server::api::*;
use folo_test_support::TestDir;
use serde_json::{Value, json};

use crate::{
    Fixture, Http, Step, TIMEOUT, axis, b_uri, claude_req, ds_src, e_uri, external, l_uri, model_req,
    multipart, open_entry, parts, patch_json, post_req, setup, small_plan, truth_predictions, wait_async,
    walk_files,
};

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
                (r["condition"], r["severity"]) = (json!(c), json!(s));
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

async fn pool_job(c: &Http, ds: &Dataset, ids: &[String], copies: &[Vec<u8>]) -> LabelJob {
    let job: LabelJob =
        c.post("/api/label/jobs", json!({ "name": "pool", "classes": ["circle", "square"] })).await;
    let mut files: Vec<Vec<u8>> = copies.to_vec();
    for id in ids {
        files.push(c.bytes(&format!("/api/datasets/{}/images/{id}", ds.id)).await.1);
    }
    let names: Vec<String> = (0..files.len()).map(|i| format!("p{i}.jpg")).collect();
    let refs: Vec<_> =
        names.iter().zip(&files).map(|(n, b)| ("image", n.as_str(), None, b.as_slice())).collect();
    let added: LabelImagesAdded =
        c.ok(multipart(&format!("/api/label/jobs/{}/images", job.id), &[], &refs)).await;
    let wrong = json!({ "boxes": [{ "class": 1, "x1": 1, "y1": 1, "x2": 7, "y2": 7 }] });
    for im in &added.added {
        let _: LabelImage =
            c.put(&format!("/api/label/jobs/{}/images/{}", job.id, im.id), wrong.clone()).await;
    }
    added.job
}

#[tokio::test(flavor = "multi_thread")]
async fn external_entries_are_checked_and_scored() {
    let (_t, f, _, b, entries) = setup("bench-external", 20, small_plan()).await;
    let c = &f.c;
    let images = f.page(&b.id, "").await.images;
    let n_boxes: usize = images.iter().map(|i| i.boxes.len()).sum();
    assert!(n_boxes >= 3);

    let p = f.post_entry(&b.id, external("perfect", true, f.small_plan_truth(&b.id, 1.0, 1.0).await)).await;
    let sc = p.score.unwrap();
    assert!(!sc.partial && (sc.total - 100.0).abs() < 1e-3 && (p.map50_95.unwrap() - 1.0).abs() < 1e-6);
    for a in BenchAxis::ALL {
        assert!((axis(&sc, a).unwrap() - 1.0).abs() < 1e-6, "{a:?}");
    }
    let r = f.result(&b.id, &p.id).await;
    assert_eq!(
        (r.robustness.unwrap().conditions.len(), r.self_labeling.readiness, r.localization.mean_iou),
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
    assert!(
        sc.partial && axis(&sc, BenchAxis::Robustness).is_none() && near(axis(&sc, BenchAxis::Accuracy), 0.7)
    );
    assert!(
        near(axis(&sc, BenchAxis::Localization), (iou - 0.5) / 0.5)
            && near(axis(&sc, BenchAxis::Calibration), 0.9)
    );
    assert!((sc.total - 100.0 * (0.35 * 0.7 + 0.2 + 0.1 * 0.9 + 0.1 * (iou - 0.5) / 0.5) / 0.75).abs() < 0.1);

    let mut missing = truth_predictions(&images, None, 1.0);
    let with = images.iter().position(|i| !i.boxes.is_empty()).unwrap();
    missing[with]["boxes"].as_array_mut().unwrap().remove(0);
    let m: BenchEntry = c.post(&entries, external("missing", false, missing)).await;
    let ms = m.score.unwrap();
    let (acc, sl) = (axis(&ms, BenchAxis::Accuracy).unwrap(), (n_boxes - 1) as f32 / n_boxes as f32);
    assert!(
        !m.scored
            && ms.partial
            && axis(&ms, BenchAxis::Calibration).is_none()
            && near(axis(&ms, BenchAxis::SelfLabeling), sl)
    );
    assert!((ms.total - 100.0 * (0.35 * acc + 0.2 * sl + 0.1) / 0.65).abs() < 1e-3);

    let gal = f.gallery(&b.id, &m.id, "?sort=worst").await;
    assert_eq!((gal.total, &*gal.images[0].image.id, gal.images[0].missed), (4, &*images[with].id, 1));
    assert_eq!(
        f.gallery(&b.id, &p.id, "?limit=2&offset=1")
            .await
            .images
            .iter()
            .map(|i| i.image.id.as_str())
            .collect::<Vec<_>>(),
        ["2", "3"]
    );
    c.err_get(&format!("{}/images?sort=best", e_uri(&b.id, &m.id)), 400, "invalid_query").await;
    assert_eq!(
        f.entries(&b.id).await.iter().map(|e| e.name.as_str()).collect::<Vec<_>>(),
        ["perfect", "missing", "shifted"]
    );

    let clean = truth_predictions(&images, None, 1.0);
    let mut extra = clean.clone();
    extra.push(json!({ "image": "99", "boxes": [] }));
    c.err_posts(&entries, &[
        (external("x", true, extra), 400, "invalid_body", "no image '99'"),
        (json!({ "contestant": { "kind": "external", "predictions": clean.clone() } }), 400, "invalid_body", "name is required"),
        (json!({ "name": "x", "max_images": 2, "contestant": { "kind": "external", "predictions": clean.clone() } }), 400, "invalid_body", "not for an external"),
    ]).await;
    c.err_get(&e_uri(&b.id, "be_none"), 404, "bench_entry_not_found").await;
    c.err_post(&format!("{}/stop", e_uri(&b.id, &p.id)), json!({}), 409, "bench_entry_not_active").await;
}

#[tokio::test(flavor = "multi_thread")]
async fn open_external_entries_parts_expiry_and_stop_race() {
    let (t, f, _, b, entries) = setup("bench-open", 20, small_plan()).await;
    let (home, c) = (t.join("home"), &f.c);
    let all = records(&f, &b.id, 2.0).await;
    let whole: BenchEntry = c.post(&entries, external("whole", true, all.clone())).await;

    let mut ev = f.events(&b.id).await;
    assert_eq!(ev.next_json(TIMEOUT).await.0, "bench");
    let mut order = all.clone();
    order.reverse();
    let o: BenchEntry = c.post(&entries, open_entry("parts", order[..3].to_vec())).await;
    assert_eq!(
        (o.status, o.progress.done, o.progress.total, o.score),
        (BenchEntryStatus::Running, 3, 16, None)
    );
    assert_eq!(ev.next_json(TIMEOUT).await.1["status"].as_str(), Some("running"));
    assert_eq!(ev.next_json(TIMEOUT).await.1["active"].as_bool(), Some(true));

    for ch in order[3..].chunks(5) {
        assert_eq!(f.send_parts(&b.id, &o.id, ch).await.status, BenchEntryStatus::Running);
    }
    let done = f.finish_entry(&b.id, &o.id).await;
    assert_eq!((done.status, done.progress.done, done.progress.total), (BenchEntryStatus::Done, 16, 16));
    assert_eq!(
        comparable(c.get(&format!("{}/result", e_uri(&b.id, &whole.id))).await),
        comparable(c.get(&format!("{}/result", e_uri(&b.id, &o.id))).await)
    );
    assert_eq!(
        c.get::<Value>(&format!("{}/images?sort=worst", e_uri(&b.id, &whole.id))).await,
        c.get::<Value>(&format!("{}/images?sort=worst", e_uri(&b.id, &o.id))).await
    );
    loop {
        let (n, d) = ev.next_json(TIMEOUT).await;
        if n == "bench" && d["active"].as_bool() == Some(false) {
            break;
        }
    }

    // Idempotent duplicate parts, conflict/validation rejection, incomplete finish, then clean finish.
    let e: BenchEntry = c.post(&entries, open_entry("fixable", all[..2].to_vec())).await;
    let euri = e_uri(&b.id, &e.id);
    assert_eq!(f.send_parts(&b.id, &e.id, &all[..2]).await.progress.done, 2);
    let mut changed = all[1].clone();
    changed["boxes"] = json!([]);
    let mut bad = all[2..4].to_vec();
    bad[1]["boxes"][0]["class"] = json!(7);
    c.err_posts(
        &format!("{euri}/predictions"),
        &[
            (parts(&[all[2].clone(), changed]), 400, "invalid_body", "received in an earlier part"),
            (parts(&bad), 400, "invalid_body", "class 7"),
        ],
    )
    .await;
    assert_eq!(f.entry(&b.id, &e.id).await.progress.done, 2);
    assert!(
        c.err_post(&format!("{euri}/finish"), json!({}), 400, "invalid_body")
            .await
            .message
            .contains("no prediction for image '3'")
    );
    f.send_parts(&b.id, &e.id, &all[2..5]).await;
    assert!(
        c.err_post(&format!("{euri}/finish"), json!({}), 400, "invalid_body")
            .await
            .message
            .contains("condition 'haze' is answered")
    );
    f.send_parts(&b.id, &e.id, &all[5..]).await;
    assert_eq!(f.finish_entry(&b.id, &e.id).await.score, done.score);

    // Closed/agent/missing guards + stop + active delete guards.
    c.err_post(&format!("{euri}/predictions"), parts(&all[..1]), 409, "bench_entry_not_open").await;
    c.err_post(&format!("{euri}/finish"), json!({}), 409, "bench_entry_not_open").await;
    f.agent.script(vec![Step::Hold, Step::Hold]);
    let ag: BenchEntry = c.post(&entries, claude_req()).await;
    assert!(
        c.err_post(
            &format!("{}/predictions", e_uri(&b.id, &ag.id)),
            parts(&all[..1]),
            409,
            "bench_entry_not_open"
        )
        .await
        .message
        .contains("an agent entry")
    );
    f.stop_entry(&b.id, &ag.id).await;
    assert_eq!(f.ended(&b.id, &ag.id).await.status, BenchEntryStatus::Stopped);
    c.err_post(&format!("{}/finish", e_uri(&b.id, "be_none")), json!({}), 404, "bench_entry_not_found").await;

    let s = f.post_entry(&b.id, open_entry("stopped", all[..4].to_vec())).await;
    let suri = e_uri(&b.id, &s.id);
    c.err_dels(&[(&suri, 409, "bench_entry_active"), (&b_uri(&b.id), 409, "bench_active")]).await;
    assert_eq!(f.stop_entry(&b.id, &s.id).await.status, BenchEntryStatus::Stopped);
    c.err_post(&format!("{suri}/predictions"), parts(&all[4..5]), 409, "bench_entry_not_open").await;
    c.del(&suri).await;

    // Open entry across restart fails cleanly.
    let left: BenchEntry = c.post(&entries, open_entry("left", all[..4].to_vec())).await;
    drop((ev, f));
    let f = Fixture::new(&home);
    let l = f.entry(&b.id, &left.id).await;
    assert_eq!(
        (l.status, l.error.as_deref()),
        (BenchEntryStatus::Failed, Some("the server stopped before the entry finished"))
    );

    // Idle expiry + concurrent finish-vs-stop race.
    let te = TestDir::new("bench-expire");
    let timeout = Duration::from_secs(3600);
    let fe = Fixture::with(&te.join("home"), |s| s.bench_open_timeout(timeout));
    let ds = fe.ds("shapes", 10).await;
    let be =
        fe.bench(json!({ "name": "b", "source": ds_src(&ds.id, None), "plan": { "conditions": [] } })).await;
    let e_ent = format!("{}/entries", b_uri(&be.id));
    let e_all = truth_predictions(&fe.page(&be.id, "").await.images, None, 0.9);
    let kept: BenchEntry = fe.c.post(&e_ent, open_entry("kept", vec![])).await;
    fe.send_parts(&be.id, &kept.id, &e_all).await;
    let stale: BenchEntry = fe.c.post(&e_ent, open_entry("stale", vec![])).await;
    let opened = std::time::Instant::now();
    while std::time::Instant::now() <= opened {
        std::thread::yield_now();
    }
    fe.send_parts(&be.id, &kept.id, &e_all[..1]).await;
    fe.store.expire_bench_entries_at(opened + timeout);
    let l = fe.entry(&be.id, &stale.id).await;
    assert_eq!(
        (l.status, l.error.as_deref(), l.hint.is_some()),
        (BenchEntryStatus::Failed, Some("no predictions arrived for 60 minutes"), true)
    );
    assert_eq!(fe.finish_entry(&be.id, &kept.id).await.status, BenchEntryStatus::Done);

    let re: BenchEntry = fe.c.post(&e_ent, open_entry("race", e_all)).await;
    let uri = e_uri(&be.id, &re.id);
    let race = async {
        tokio::join!(
            fe.c.send(post_req(&format!("{uri}/finish"), json!({}))),
            fe.c.send(post_req(&format!("{uri}/stop"), json!({})))
        )
    };
    let ((fs, _, _), (ss, _, _)) =
        tokio::time::timeout(Duration::from_secs(20), race).await.expect("no hang");
    let end = fe.entry(&be.id, &re.id).await;
    match end.status {
        BenchEntryStatus::Done => assert_eq!((fs, ss), (StatusCode::OK, StatusCode::CONFLICT)),
        BenchEntryStatus::Stopped => {
            assert_eq!((ss, fs, end.score), (StatusCode::OK, StatusCode::CONFLICT, None))
        }
        other => panic!("ended {other:?}"),
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn self_improvement_loops_and_threshold_chaining() {
    let plan = json!({ "conditions": [{ "condition": "haze", "severities": [2] }] });
    let (t, f, ds, b, _entries) = setup("bench-loop", 20, plan.clone()).await;
    let (home, c) = (t.join("home"), &f.c);
    let teacher = f.model(&home, "teacher", &["circle", "square"], 7, false).await;
    let loops = format!("{}/loops", b_uri(&b.id));
    let train_ids: Vec<String> =
        c.ds_imgs(&ds.id, "?split=train&limit=12").await.images.into_iter().map(|i| i.id).collect();
    let copies = vec![
        c.bytes(&format!("{}/images/1", b_uri(&b.id))).await.1,
        c.bytes(&format!("{}/images/2", b_uri(&b.id))).await.1,
    ];
    let pool = pool_job(c, &ds, &train_ids, &copies).await;
    let student = json!({ "epochs": 1, "imgsz": 64, "batch": 4, "device": "cpu" });
    let wrong_order = f.model(&home, "reversed", &["square", "circle"], 8, false).await;
    let psrc = json!({ "kind": "label_job", "job_id": pool.id });

    c.err_posts(&loops, &[
        (json!({ "teacher": wrong_order, "pool": psrc }), 400, "invalid_body", "same names, same order"),
        (json!({ "teacher": teacher, "pool": ds_src(&ds.id, Some("val")), "student": student }), 400, "invalid_dataset", "every image of the pool"),
        (json!({ "teacher": "m_none", "pool": psrc }), 404, "model_not_found", ""),
        (json!({ "teacher": teacher, "pool": psrc, "min_confidence": 0.001, "student": { "batch": 0, "device": "cpu" } }), 400, "invalid_config", ""),
    ]).await;
    assert!(f.loops(&b.id).await.is_empty());

    let started = f.post_loop(&b.id, json!({ "teacher": teacher, "pool": psrc, "min_confidence": 0.001, "student": student, "name": "selfie" })).await;
    let done = f.loop_ended(&b.id, &started.id).await;
    assert!(done.status == BenchLoopStatus::Done && done.verdict.is_some() && done.generations.len() == 2);
    let (g0, g1) = (&done.generations[0], &done.generations[1]);
    let labels = g1.labels.clone().unwrap();
    assert_eq!(
        (g0.model_id.as_deref(), labels.images, labels.excluded, labels.threshold),
        (Some(&*teacher), 12, 2, 0.001)
    );
    assert!(
        labels.boxes > 0 && labels.labeled_images >= 10 && g1.model_id.is_some() && g1.entry_id.is_some()
    );

    let run = c.run_get(g1.run_id.as_deref().unwrap()).await;
    assert_eq!(
        (run.status, &*run.name, &*run.config.dataset_id),
        (RunStatus::Completed, "selfie gen 1", &*labels.dataset_id)
    );
    let sds = c.ds_get(&labels.dataset_id).await;
    let lfiles = walk_files(&Path::new(&sds.path).join("labels"));
    let total_rows: usize = lfiles.iter().map(|p| std::fs::read_to_string(p).unwrap().lines().count()).sum();
    assert_eq!(total_rows as u64, labels.boxes);
    assert!(
        std::fs::read_to_string(Path::new(&sds.path).join("data.yaml"))
            .unwrap()
            .starts_with("# made by a FOLO self-improvement loop")
    );

    // Too-few-labels failure.
    let s_id = f
        .post_loop(
            &b.id,
            json!({ "teacher": teacher, "pool": psrc, "min_confidence": 1.0, "student": student }),
        )
        .await
        .id;
    let silent = f.loop_ended(&b.id, &s_id).await;
    assert!(
        silent.status == BenchLoopStatus::Failed
            && silent.error.as_deref().unwrap().contains("too few to train a student on")
    );

    // Stop active loop + delete guards.
    f.store.hold_runs_after_epochs(true);
    let second = f.post_loop(&b.id, json!({ "teacher": teacher, "pool": psrc, "min_confidence": 0.001, "student": { "epochs": 3, "imgsz": 64, "batch": 4, "device": "cpu" } })).await;
    let run_id = wait_async("gen 1 run_id", TIMEOUT, || async {
        f.loop_get(&b.id, &second.id).await.generations.get(1).and_then(|g| g.run_id.clone())
    })
    .await;
    c.err_dels(&[
        (&l_uri(&b.id, &second.id), 409, "bench_loop_active"),
        (&e_uri(&b.id, g0.entry_id.as_deref().unwrap()), 409, "bench_entry_in_loop"),
    ])
    .await;
    assert_eq!(f.stop_loop(&b.id, &second.id).await.status, BenchLoopStatus::Stopping);
    f.store.hold_runs_after_epochs(false);
    assert_eq!(
        (f.loop_ended(&b.id, &second.id).await.status, c.run_get(&run_id).await.status),
        (BenchLoopStatus::Stopped, RunStatus::Stopped)
    );
    c.err_post(&format!("{}/stop", l_uri(&b.id, &second.id)), json!({}), 409, "bench_loop_not_active").await;
    c.del(&l_uri(&b.id, &second.id)).await;
    c.err_get(&l_uri(&b.id, &second.id), 404, "bench_loop_not_found").await;

    // Multi-generation teacher threshold chaining.
    let (t2, f2, ds2, b2, _) = setup("bench-loop-chain", 20, plan).await;
    let home2 = t2.join("home");
    let teacher2 = f2.model(&home2, "teacher", &["circle", "square"], 3, true).await;
    let e2 = f2.post_entry(&b2.id, model_req(&teacher2)).await;
    assert_eq!(f2.ended(&b2.id, &e2.id).await.status, BenchEntryStatus::Done);
    drop(f2);
    patch_json(&home2.join("bench").join(&b2.id).join("entries").join(format!("{}.json", e2.id)), |v| {
        v["result"]["self_labeling"]["threshold"] = json!(0.37);
    });
    let f2 = Fixture::new(&home2);
    let psrc2 = ds_src(&ds2.id, Some("train"));
    let own_id = f2
        .post_loop(
            &b2.id,
            json!({ "teacher": teacher2, "pool": psrc2, "generations": 2, "student": student }),
        )
        .await
        .id;
    let own = f2.loop_ended(&b2.id, &own_id).await;
    assert_eq!(
        (
            own.generations[0].entry_id.as_deref(),
            own.generations[1].labels.as_ref().map(|l| l.threshold),
            own.status
        ),
        (Some(&*e2.id), Some(0.37), BenchLoopStatus::Failed)
    );
}
