//! What a cloud worker serves its control plane, on real runs (CPU, 64 px): a run's history through cursors,
//! and the cloud resume path in miniature. The mock's cursors and its refusal of `checkpoint` too.

mod common;

use std::time::Duration;

use common::{Http, save_model_at};
use folo_server::api::*;
use folo_test_support::TestDir;
use serde_json::{Value, json};

const TIMEOUT: Duration = Duration::from_secs(300);

fn tiny(ds: &str, epochs: u32) -> Value {
    json!({ "dataset_id": ds, "epochs": epochs, "batch": 2, "imgsz": 64, "device": "cpu", "augment": { "close_mosaic": 1 } })
}

async fn upload(app: &Http, kind: &str, name: &str, bytes: &[u8]) -> Uploaded {
    let u = app
        .post::<UploadCreated>("/api/uploads", json!({ "kind": kind, "name": name }))
        .await
        .upload
        .unwrap();
    for (n, chunk) in bytes.chunks(u.max_part_bytes as usize).enumerate() {
        app.put_bytes::<Upload>(&format!("/api/uploads/{}/parts/{n}", u.id), chunk.to_vec()).await;
    }
    app.post_empty_created(&format!("/api/uploads/{}/complete", u.id)).await
}

#[tokio::test(flavor = "multi_thread")]
async fn a_checkpoint_continues_on_another_server_and_history_has_cursors() {
    let t = TestDir::new("worker");
    let ((app_a, a), (app_b, _)) = (Http::real_cpu(&t.join("a")), Http::real_cpu(&t.join("b")));
    let ds: Dataset = app_a
        .post(
            "/api/datasets/synthetic",
            json!({ "name": "tiny", "images": 6, "imgsz": 64, "classes": ["circle", "square"], "seed": 5 }),
        )
        .await;

    a.hold_runs_after_epochs(true);
    let run: Run = app_a.post("/api/runs", tiny(&ds.id, 2)).await;
    app_a.wait_run(&run.id, TIMEOUT, |r| r.best.is_some()).await;
    let _: Run = app_a.post_empty(&format!("/api/runs/{}/stop", run.id)).await;
    let stopped = app_a.wait_run(&run.id, TIMEOUT, |r| r.status == RunStatus::Stopped).await;
    a.hold_runs_after_epochs(false);
    assert_eq!((stopped.epoch, stopped.steps_per_epoch), (1, 3));

    let m_uri = |q: &str| format!("/api/runs/{}/metrics{q}", run.id);
    let steps = |m: &RunMetrics| m.steps.iter().map(|s| s.step).collect::<Vec<_>>();
    let epochs = |m: &RunMetrics| m.epochs.iter().map(|e| e.epoch).collect::<Vec<_>>();
    let all: RunMetrics = app_a.get(&m_uri("")).await;
    assert_eq!((steps(&all), epochs(&all)), (vec![1, 2, 3], vec![1]));
    assert_eq!(steps(&app_a.get(&m_uri("?after_step=1")).await), [2, 3]);
    assert!(steps(&app_a.get(&m_uri("?after_step=3")).await).is_empty());
    let thin: RunMetrics = app_a.get(&m_uri("?after_step=0&every=2&after_epoch=1")).await;
    assert_eq!((steps(&thin), epochs(&thin)), (vec![2, 3], vec![]));
    assert_eq!(epochs(&app_a.get(&m_uri("?after_epoch=0")).await), [1]);
    app_a.err_get(&m_uri("?after_step=x"), 400, "invalid_query").await;

    let l_uri = |q: &str| format!("/api/runs/{}/logs{q}", run.id);
    let full: RunLogs = app_a.get(&l_uri("?limit=5000")).await;
    let total = full.total;
    assert!(total >= 4 && total == full.lines.len() as u64);
    let none: RunLogs = app_a.get(&l_uri(&format!("?after={total}"))).await;
    assert_eq!((none.lines.len(), none.total), (0, total));
    let two: RunLogs = app_a.get(&l_uri(&format!("?after={}", total - 2))).await;
    assert_eq!(two.lines, full.lines[full.lines.len() - 2..]);
    let first: RunLogs = app_a.get(&l_uri("?after=0&limit=3")).await;
    assert_eq!((first.lines.as_slice(), first.total), (&full.lines[..3], total));
    let (mut cursor, mut paged) = (0u64, Vec::new());
    while cursor < total {
        let page: RunLogs = app_a.get(&l_uri(&format!("?after={cursor}&limit=1"))).await;
        assert_eq!((page.total, page.lines.len()), (total, 1));
        cursor += 1;
        paged.extend(page.lines);
    }
    assert_eq!(paged, full.lines);
    assert!(app_a.get::<RunLogs>(&l_uri(&format!("?after={}", total + 10))).await.lines.is_empty());
    let tail: RunLogs = app_a.get(&l_uri("?limit=2")).await;
    assert_eq!((tail.lines.as_slice(), tail.total), (two.lines.as_slice(), total));

    let src = folo_data::open(&ds.path).unwrap();
    let mut packed = Vec::new();
    folo_data::pack::pack(&src, &mut packed).unwrap();
    let ds_b = upload(&app_b, "dataset", "tiny", &packed).await.dataset.unwrap();
    let (_, ckpt) =
        app_a.bytes(&format!("/api/models/m_{}-last/weights", run.id.trim_start_matches("run_"))).await;
    let model = upload(&app_b, "model", "tiny-last", &ckpt).await.model.unwrap();

    let with = |extra: Value| {
        let mut body = tiny(&ds_b.id, 2);
        body.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
        body
    };
    save_model_at(&t.join("b/models/plain.folo"), "n", &["circle", "square"], 640, 1);
    let plain_id = app_b
        .get::<ModelList>("/api/models")
        .await
        .models
        .into_iter()
        .find(|x| x.name == "plain")
        .unwrap()
        .id;
    app_b
        .err_posts(
            "/api/runs",
            &[
                (
                    with(json!({ "checkpoint": model.id, "resume_run_id": run.id })),
                    400,
                    "invalid_body",
                    "cannot be combined",
                ),
                (
                    with(json!({ "checkpoint": model.id, "weights": model.id })),
                    400,
                    "invalid_body",
                    "cannot be combined",
                ),
                (with(json!({ "checkpoint": "m_none" })), 404, "model_not_found", ""),
                (with(json!({ "checkpoint": 7 })), 422, "invalid_body", ""),
                (with(json!({ "checkpoint": plain_id })), 422, "invalid_weights", "no training state"),
            ],
        )
        .await;
    assert!(app_b.get::<RunList>("/api/runs").await.runs.is_empty());

    let cont: Run = app_b.created("/api/runs", with(json!({ "checkpoint": model.id, "epochs": 5 }))).await;
    assert_eq!((cont.status, cont.epochs, cont.best), (RunStatus::Queued, 2, stopped.best));
    let dir = t.join("b/runs").join(&cont.id);
    let done = app_b.wait_run(&cont.id, TIMEOUT, |r| !r.status.is_active()).await;
    assert_eq!((done.status, done.epoch, done.epochs, done.step), (RunStatus::Completed, 2, 2, 6));
    let m: RunMetrics = app_b.get(&format!("/api/runs/{}/metrics", cont.id)).await;
    assert_eq!((steps(&m), epochs(&m)), (vec![4, 5, 6], vec![2]));
    let ckpt_best =
        folo_nn::io::ModelFile::open(dir.join("weights/last.folo")).unwrap().checkpoint().unwrap().best;
    let done_best = done.best.expect("completed run has best");
    assert_eq!(done_best.epoch, (ckpt_best.epoch + 1) as u32);
    if let Some(prev) = stopped.best
        && m.epochs[0].val.map50_95 <= prev.map50_95
    {
        assert_eq!(done_best.epoch, prev.epoch);
    }
    let log: RunLogs = app_b.get(&format!("/api/runs/{}/logs", cont.id)).await;
    assert!(log.lines.iter().any(|l| l.message.starts_with("continuing the training state of")));
    assert!(done.model_id.is_some() && std::fs::read(dir.join("weights/last.folo")).unwrap() != ckpt);

    let completed_last = format!("m_{}-last", cont.id.trim_start_matches("run_"));
    for ep in [2, 3] {
        let mut body = tiny(&ds_b.id, ep);
        body.as_object_mut().unwrap().insert("checkpoint".into(), json!(completed_last));
        let e = app_b.err_post("/api/runs", body, 409, "run_not_resumable").await;
        assert!(
            e.message.contains("already completed")
                && e.hint.as_deref().is_some_and(|h| h.contains("weights"))
        );
    }
    assert_eq!(app_b.get::<RunList>("/api/runs").await.runs.len(), 1);
}

#[tokio::test]
async fn the_mock_has_cursors_but_no_checkpoints() {
    let app = Http::mock_app();
    let all: RunMetrics = app.get("/api/runs/run_1a01/metrics").await;
    let after_step = all.steps[all.steps.len() - 5].step;
    let some: RunMetrics =
        app.get(&format!("/api/runs/run_1a01/metrics?after_step={after_step}&after_epoch=2")).await;
    assert_eq!(
        (some.steps.as_slice(), some.epochs.as_slice()),
        (&all.steps[all.steps.len() - 4..], &all.epochs[2..])
    );
    let full: RunLogs = app.get("/api/runs/run_1a01/logs?limit=5000").await;
    assert!(full.total > 2 && full.total == full.lines.len() as u64);
    let rest: RunLogs = app.get(&format!("/api/runs/run_1a01/logs?after={}", full.total - 1)).await;
    assert_eq!((rest.lines.as_slice(), rest.total), (&full.lines[full.lines.len() - 1..], full.total));
    app.err_post(
        "/api/runs",
        json!({ "dataset_id": "ds_5a1e", "checkpoint": "m_31aa" }),
        501,
        "not_implemented",
    )
    .await;
}
