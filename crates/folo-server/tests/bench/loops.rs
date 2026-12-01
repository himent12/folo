//! Self-improvement loops.

use std::path::Path;

use folo_server::api::*;
use serde_json::json;

use super::harness::{Fixture, Http, TIMEOUT, multipart, patch_json, setup, wait_async, walk_files};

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
async fn a_loop_teaches_a_student_on_the_teachers_labels_only() {
    let plan = json!({ "conditions": [{ "condition": "haze", "severities": [2] }] });
    let (t, f, ds, b, entries) = setup("bench-loop", 20, plan).await;
    let (home, c) = (t.join("home"), &f.c);
    let teacher = f.model(&home, "teacher", &["circle", "square"], 7, false).await;
    let loops = format!("/api/bench/benchmarks/{}/loops", b.id);
    let train: ImagePage = c.get(&format!("/api/datasets/{}/images?split=train&limit=12", ds.id)).await;
    let train_ids: Vec<String> = train.images.iter().map(|i| i.id.clone()).collect();
    let copies = vec![
        c.bytes(&format!("/api/bench/benchmarks/{}/images/1", b.id)).await.1,
        c.bytes(&format!("/api/bench/benchmarks/{}/images/2", b.id)).await.1,
    ];
    let pool = pool_job(c, &ds, &train_ids, &copies).await;
    let student = json!({ "epochs": 1, "imgsz": 64, "batch": 4, "device": "cpu" });
    let wrong_order = f.model(&home, "reversed", &["square", "circle"], 8, false).await;
    let psrc = json!({ "kind": "label_job", "job_id": pool.id });

    c.err_posts(&loops, &[
        (json!({ "teacher": wrong_order, "pool": psrc }), 400, "invalid_body", "same names, same order"),
        (json!({ "teacher": teacher, "pool": { "kind": "dataset", "dataset_id": ds.id, "split": "val" }, "student": student }), 400, "invalid_dataset", "every image of the pool"),
        (json!({ "teacher": teacher, "pool": psrc, "generations": 6 }), 400, "invalid_body", ""),
        (json!({ "teacher": "m_none", "pool": psrc }), 404, "model_not_found", ""),
        (json!({ "teacher": teacher, "pool": psrc, "student": { "seed": 9_007_199_254_740_992u64 } }), 400, "invalid_body", "student.seed must be at most 9007199254740991"),
        (json!({ "teacher": teacher, "pool": psrc, "min_confidence": 0.001, "student": { "weights": "m_none", "device": "cpu" } }), 404, "model_not_found", ""),
        (json!({ "teacher": teacher, "pool": psrc, "min_confidence": 0.001, "student": { "batch": 0, "device": "cpu" } }), 400, "invalid_config", ""),
    ]).await;
    assert!(c.get::<BenchLoopList>(&loops).await.loops.is_empty());

    let req = json!({ "teacher": teacher, "pool": psrc, "min_confidence": 0.001, "student": student, "name": "selfie" });
    let started: BenchLoop = c.post(&loops, req).await;
    assert!(started.id.starts_with("bl_") && started.status == BenchLoopStatus::Running);
    assert_eq!(
        (started.config.generations, started.config.student.arch.as_deref(), started.config.student.epochs),
        (Some(1), Some("folo-n"), Some(1))
    );
    let done = f.loop_ended(&b.id, &started.id).await;
    assert!(
        done.status == BenchLoopStatus::Done
            && done.verdict.is_some()
            && done.phase.is_none()
            && done.finished.is_some()
    );
    assert_eq!(done.generations.len(), 2);
    let (g0, g1) = (&done.generations[0], &done.generations[1]);
    assert_eq!((g0.model_id.as_deref(), &g0.labels, &g0.run_id), (Some(&*teacher), &None, &None));
    assert!(g0.entry_id.is_some() && g0.score.is_some() && g0.map50_95.is_some() && g0.ci95.is_some());
    let labels = g1.labels.clone().unwrap();
    assert_eq!((labels.images, labels.excluded, labels.threshold), (12, 2, 0.001));
    assert!(labels.boxes > 0 && labels.labeled_images >= 10 && labels.labeled_images <= labels.images);
    assert!(g1.model_id.is_some() && g1.entry_id.is_some() && g1.score.is_some() && g1.ci95.is_some());

    let run: Run = c.get(&format!("/api/runs/{}", g1.run_id.as_deref().unwrap())).await;
    assert_eq!(
        (run.status, &*run.name, &*run.config.dataset_id, &g1.model_id),
        (RunStatus::Completed, "selfie gen 1", &*labels.dataset_id, &run.model_id)
    );
    let sds: Dataset = c.get(&format!("/api/datasets/{}", labels.dataset_id)).await;
    assert_eq!(
        (sds.classes, sds.splits.train + sds.splits.val),
        (vec!["circle".into(), "square".into()], labels.labeled_images)
    );

    let mut rows: Vec<Vec<f64>> = Vec::new();
    for p in walk_files(&Path::new(&sds.path).join("labels")) {
        for line in std::fs::read_to_string(p).unwrap().lines() {
            let row: Vec<f64> = line.split_whitespace().map(|v| v.parse().unwrap()).collect();
            assert_eq!(row.len(), 5);
            rows.push(row);
        }
    }
    let wrong = [1.0, 4.0 / 64.0, 4.0 / 64.0, 6.0 / 64.0, 6.0 / 64.0];
    assert_eq!(rows.len() as u64, labels.boxes);
    assert!(!rows.iter().any(|r| r.iter().zip(wrong).all(|(a, b)| (a - b).abs() < 1e-4)));
    assert!(
        std::fs::read_to_string(Path::new(&sds.path).join("data.yaml"))
            .unwrap()
            .starts_with("# made by a FOLO self-improvement loop")
    );
    assert_eq!(c.get::<BenchEntryList>(&entries).await.entries.len(), 2);

    let g_id =
        c.post::<BenchLoop>(&loops, json!({ "teacher": teacher, "pool": psrc, "student": student })).await.id;
    let guess = f.loop_ended(&b.id, &g_id).await;
    assert_eq!(
        (guess.status, guess.generations.len(), &guess.generations[1].labels),
        (BenchLoopStatus::Failed, 2, &None)
    );
    assert!(
        guess
            .error
            .as_deref()
            .unwrap()
            .starts_with("'teacher' never reaches 90% precision on at least 10 labels")
            && guess.hint.as_deref().unwrap().contains("min_confidence")
    );

    let s_id = c
        .post::<BenchLoop>(
            &loops,
            json!({ "teacher": teacher, "pool": psrc, "min_confidence": 1.0, "student": student }),
        )
        .await
        .id;
    let silent = f.loop_ended(&b.id, &s_id).await;
    assert!(
        silent.status == BenchLoopStatus::Failed
            && silent.error.as_deref().unwrap().contains("too few to train a student on")
            && silent.hint.is_some()
            && silent.generations[1].run_id.is_none()
    );

    f.store.hold_runs_after_epochs(true);
    let second: BenchLoop = c.post(&loops, json!({ "teacher": teacher, "pool": psrc, "min_confidence": 0.001, "student": { "epochs": 3, "imgsz": 64, "batch": 4, "device": "cpu" } })).await;
    let run_id = wait_async("gen 1 run_id", TIMEOUT, || async {
        let l: BenchLoop = c.get(&format!("{loops}/{}", second.id)).await;
        assert!(l.status.is_active(), "{l:?}");
        l.generations.get(1).and_then(|g| g.run_id.clone()).inspect(|_| {
            assert_eq!(l.generations[0].entry_id, g0.entry_id);
        })
    })
    .await;
    c.err_del(&format!("{loops}/{}", second.id), 409, "bench_loop_active").await;
    c.err_del(&format!("{entries}/{}", g0.entry_id.as_deref().unwrap()), 409, "bench_entry_in_loop").await;
    assert_eq!(
        c.post::<BenchLoop>(&format!("{loops}/{}/stop", second.id), json!({})).await.status,
        BenchLoopStatus::Stopping
    );
    f.store.hold_runs_after_epochs(false);
    let stopped = f.loop_ended(&b.id, &second.id).await;
    assert_eq!((stopped.status, stopped.verdict), (BenchLoopStatus::Stopped, None));
    assert_eq!(c.get::<Run>(&format!("/api/runs/{run_id}")).await.status, RunStatus::Stopped);
    c.err_post(&format!("{loops}/{}/stop", second.id), json!({}), 409, "bench_loop_not_active").await;
    let list: BenchLoopList = c.get(&loops).await;
    assert_eq!(
        list.loops.iter().map(|l| l.id.as_str()).collect::<Vec<_>>(),
        [&*second.id, &*silent.id, &*guess.id, &*started.id]
    );
    c.del(&format!("{loops}/{}", second.id)).await;
    c.err_get(&format!("{loops}/{}", second.id), 404, "bench_loop_not_found").await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_loop_labels_from_each_teachers_own_threshold_unless_told() {
    let plan = json!({ "conditions": [{ "condition": "haze", "severities": [2] }] });
    let (t, f, ds, b, entries) = setup("bench-loop-chain", 20, plan).await;
    let home = t.join("home");
    let teacher = f.model(&home, "teacher", &["circle", "square"], 3, true).await;
    let e: BenchEntry =
        f.c.post(&entries, json!({ "contestant": { "kind": "model", "model_id": teacher } })).await;
    assert_eq!(f.ended(&b.id, &e.id).await.status, BenchEntryStatus::Done);
    let psrc = json!({ "kind": "dataset", "dataset_id": ds.id, "split": "train" });
    drop(f);

    patch_json(&home.join("bench").join(&b.id).join("entries").join(format!("{}.json", e.id)), |v| {
        v["result"]["self_labeling"]["threshold"] = json!(0.37);
    });
    let f = Fixture::new(&home);
    let loops = format!("/api/bench/benchmarks/{}/loops", b.id);
    let stu = json!({ "epochs": 1, "imgsz": 64, "batch": 4, "device": "cpu" });

    let id =
        f.c.post::<BenchLoop>(
            &loops,
            json!({ "teacher": teacher, "pool": psrc, "generations": 2, "student": stu }),
        )
        .await
        .id;
    let own = f.loop_ended(&b.id, &id).await;
    assert_eq!(
        (own.generations[0].entry_id.as_deref(), own.generations[1].labels.as_ref().map(|l| l.threshold)),
        (Some(&*e.id), Some(0.37))
    );
    let sname = own.generations[1].model_name.clone().unwrap();
    assert_eq!(
        (own.status, own.generations.len(), &own.generations[2].labels),
        (BenchLoopStatus::Failed, 3, &None)
    );
    assert!(own.error.as_deref().unwrap().starts_with(&format!("'{sname}' never reaches 90% precision")));

    let id2 = f.c.post::<BenchLoop>(&loops, json!({ "teacher": teacher, "pool": psrc, "generations": 2, "min_confidence": 0.2, "student": stu })).await.id;
    let told = f.loop_ended(&b.id, &id2).await;
    assert_eq!(told.generations[1].labels.as_ref().map(|l| l.threshold), Some(0.2));
    match told.status {
        BenchLoopStatus::Done => {
            assert_eq!(told.generations[2].labels.as_ref().map(|l| l.threshold), Some(0.2))
        }
        _ => assert!(told.error.as_deref().unwrap().contains("at confidence 0.2")),
    }
}
