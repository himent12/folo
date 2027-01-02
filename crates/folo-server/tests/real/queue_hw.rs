//! Run queue (stop, resume, restart, moves, resolved config, shutdown) and hardware (`device: auto` GPU,
//! `amp` without tensor cores, and the throughput table).

use std::sync::Arc;
use std::time::Duration;

use axum::http::StatusCode;
use folo_server::api::*;
use folo_server::{RealStore, Store};
use folo_test_support::TestDir;
use serde_json::{Value, json};

use crate::common::{
    Http, SseStream, dir_names_opt, empty_req, merge, patch_json, read_json, save_model_at, wait_async,
};
use crate::{TIMEOUT, tiny};

async fn until_queue(sse: &mut SseStream, want: Value) {
    loop {
        let (name, v) = sse.next_json(TIMEOUT).await;
        assert_ne!(name, "status", "a status before {want}: {v}");
        if name == "queue" && v == want {
            return;
        }
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn queue_stop_resume_moves_and_restart() {
    let t = TestDir::new("runs-queue-stop");
    let home = t.join("home");
    let (app, s) = Http::real_cpu(&home);
    let ds = app.synth_ds("stoppy", 6).await;
    s.hold_runs_after_epochs(true);

    // 1. Queue admission, stop queued run, delete queued run, stop active run + resume after damaged checkpoint.
    let a: Run = app.post("/api/runs", tiny(&ds.id, 2)).await;
    assert_eq!(a.dataset, Some(RunDataset { name: ds.name.clone(), classes: ds.classes.clone() }));
    let [b, c, d] = app.enqueue(std::array::from_fn(|_| tiny(&ds.id, 2))).await;
    let mut sse = app.run_sse(&a.id).await;
    let mut sse_b = app.run_sse(&b).await;
    assert_eq!(sse_b.next_json(TIMEOUT).await.0, "status");
    sse.until_event(TIMEOUT, "epoch").await;

    let a_now = app.run_get(&a.id).await;
    let resolved = a_now.resolved.clone().unwrap();
    assert_eq!((resolved.optimizer, resolved.lr0, resolved.batch), (ResolvedOptimizer::Musgd, 0.01, 4));
    assert_eq!(
        serde_json::from_value::<ResolvedTrain>(
            read_json(&home.join("runs").join(&a.id).join("config.json"))["resolved"].clone()
        )
        .unwrap(),
        resolved
    );

    // Reorder queue, emit SSE queue events, validate queue errors, then stop/delete queued runs.
    assert_eq!(app.run_queue(&d, json!({ "action": "top" })).await.queue_position, Some(1));
    until_queue(&mut sse_b, json!({ "position": 2, "waiting": 3 })).await;
    assert_eq!(app.run_queue(&b, json!({ "position": 3 })).await.queue_position, Some(3));
    until_queue(&mut sse_b, json!({ "position": 3, "waiting": 3 })).await;
    app.err_post(&format!("/api/runs/{}/queue", a.id), json!({ "action": "top" }), 409, "run_not_queued")
        .await;
    app.err_post(
        &format!("/api/runs/{b}/queue"),
        json!({ "action": "top", "position": 1 }),
        400,
        "invalid_body",
    )
    .await;
    assert_eq!(app.run_queue(&c, json!({ "action": "start" })).await.queue_position, Some(1));
    app.run_del(&c).await;
    app.err_get(&format!("/api/runs/{c}"), 404, "run_not_found").await;
    app.run_del(&d).await;
    assert_eq!(app.run_stop(&b).await.status, RunStatus::Stopped);

    app.err_del(&format!("/api/runs/{}", a.id), 409, "run_active").await;
    assert!(matches!(app.run_stop(&a.id).await.status, RunStatus::Stopping | RunStatus::Stopped));
    let again = tokio::time::timeout(
        Duration::from_secs(10),
        app.send(empty_req("POST", &format!("/api/runs/{}/stop", a.id))),
    )
    .await
    .unwrap();
    assert!(matches!(again.0, StatusCode::OK | StatusCode::CONFLICT));
    assert_eq!(
        sse.until_status(TIMEOUT, &["stopped", "completed", "failed"]).await.last().unwrap().1["status"],
        "stopped"
    );
    app.err(empty_req("POST", &format!("/api/runs/{}/stop", a.id)), 409, "run_not_active").await;
    s.hold_runs_after_epochs(false);

    // Damaged checkpoint fails with `invalid_weights`; restoring it resumes to completion.
    app.err_post("/api/runs", json!({ "resume_run_id": a.id, "epochs": 5 }), 400, "invalid_config").await;
    app.err_post("/api/runs", json!({ "resume_run_id": "run_none" }), 404, "run_not_found").await;
    let last = home.join("runs").join(&a.id).join("weights/last.folo");
    let whole = std::fs::read(&last).unwrap();
    std::fs::write(&last, &whole[..whole.len() / 2]).unwrap();
    let _: Run = app.post_ok("/api/runs", json!({ "resume_run_id": a.id })).await;
    assert_eq!(
        sse.until_status(TIMEOUT, &["completed", "failed", "stopped"]).await.last().unwrap().1["status"],
        "failed"
    );
    let cut = app.run_get(&a.id).await;
    assert!(
        cut.error_code.as_deref() == Some("invalid_weights")
            && cut.error.unwrap().contains("weights/last.folo is damaged")
    );

    std::fs::write(&last, &whole).unwrap();
    let _: Run = app
        .post_ok("/api/runs", json!({ "resume_run_id": a.id, "dataset_id": ds.id, "device": "cpu" }))
        .await;
    assert_eq!(
        sse.until_status(TIMEOUT, &["completed", "failed", "stopped"]).await.last().unwrap().1["status"],
        "completed"
    );
    assert_eq!(app.run_get(&a.id).await.epoch, 2);
    app.err_post("/api/runs", json!({ "resume_run_id": a.id }), 409, "run_not_resumable").await;

    // 2. Interruption on shutdown + crash-recovery on restart + legacy `resolved` fallback.
    s.hold_runs_after_epochs(true);
    let _: Run = app.post_ok("/api/runs", json!({ "resume_run_id": b })).await;
    let mut sse_rb = app.run_sse(&b).await;
    sse_rb.until_event(TIMEOUT, "epoch").await;
    drop((sse, sse_b, sse_rb, app));
    s.shutdown();
    assert_eq!(s.get_run(&b).unwrap().error_code.as_deref(), Some("interrupted"));
    drop(s);

    patch_json(&home.join("runs").join(&b).join("run.json"), |f| {
        f["run"]["status"] = json!("running");
        f["run"]["finished"] = Value::Null;
        f["epochs_done"] = json!(0);
        f["run"]["best"] = Value::Null;
    });
    for (file, key) in [("run.json", "run"), ("config.json", "")] {
        patch_json(&home.join("runs").join(&a.id).join(file), |v| {
            let obj = if key.is_empty() { v } else { &mut v[key] };
            obj.as_object_mut().unwrap().remove("resolved");
        });
    }
    let (app, _) = Http::real_cpu(&home);
    assert_eq!(app.run_get(&a.id).await.resolved, Some(ResolvedTrain { musgd: None, ..resolved }));
    let b2 = app.run_get(&b).await;
    assert_eq!((b2.status, b2.error_code.as_deref()), (RunStatus::Stopped, Some("interrupted")));
    let _: Run = app.post_ok("/api/runs", json!({ "resume_run_id": b })).await;
    assert_eq!(app.wait_run_status(&b, TIMEOUT, &["completed", "failed"]).await, "completed");
}

#[tokio::test(flavor = "multi_thread")]
async fn stop_last_batch_amp_and_shutdown_guards() {
    let t = TestDir::new("runs-stop-amp");
    let home = t.join("home");
    let (app, s) = Http::real_cpu(&home);
    let ds = app.synth_ds("amp", 4).await;

    // AMP without tensor cores is refused up front on create, estimate, and resume.
    let amp_cfg = merge(tiny(&ds.id, 1), json!({ "amp": true }));
    let e = app.err_post("/api/runs", amp_cfg.clone(), 501, "not_supported").await;
    assert!(e.message.contains("tensor cores") && dir_names_opt(&home.join("runs")).is_empty());
    app.err_post("/api/runs/estimate", amp_cfg, 501, "not_supported").await;

    // Stop after the last batch still completes the run cleanly.
    s.hold_runs_after_epochs(true);
    let run: Run = app.post("/api/runs", tiny(&ds.id, 1)).await;
    let stopped: Run = app.post("/api/runs", tiny(&ds.id, 1)).await;
    assert_eq!(app.run_stop(&stopped.id).await.status, RunStatus::Stopped);
    app.wait_run(&run.id, TIMEOUT, |r| r.epoch == 1).await;
    assert_eq!(app.run_stop(&run.id).await.status, RunStatus::Stopping);
    let done = app.wait_run(&run.id, TIMEOUT, |r| !r.status.is_active()).await;
    assert_eq!((done.status, done.epoch), (RunStatus::Completed, 1));
    s.hold_runs_after_epochs(false);

    // Shutdown blocks new runs and resumes; persisted amp=true run refuses resume on CPU after restart.
    let s2 = s.clone();
    tokio::task::spawn_blocking(move || s2.shutdown()).await.unwrap();
    app.err_post("/api/runs", tiny(&ds.id, 1), 503, "shutting_down").await;
    app.err_post("/api/runs", json!({ "resume_run_id": stopped.id }), 503, "shutting_down").await;
    drop((app, s));

    patch_json(&home.join("runs").join(&stopped.id).join("run.json"), |v| {
        v["run"]["config"]["amp"] = json!(true)
    });
    let (app2, _) = Http::real_cpu(&home);
    app2.err_post("/api/runs", json!({ "resume_run_id": stopped.id }), 501, "not_supported").await;
    app2.err_post("/api/runs", json!({ "resume_run_id": run.id }), 409, "run_not_resumable").await;
}

#[tokio::test(flavor = "multi_thread")]
async fn auto_trains_and_predicts_on_the_gpu() {
    match folo_gpu::GpuContext::shared() {
        Ok(ctx) if ctx.summary().device_type != "Cpu" => {}
        Ok(_) | Err(_) => return,
    }
    let t = TestDir::new("runs-gpu");
    let home = t.join("home");
    let s = Arc::new(
        RealStore::open(home.clone())
            .recheck_every(Duration::ZERO)
            .gpu_idle_release(Duration::from_millis(300), Duration::from_millis(600)),
    );
    let app = Http::from_store(s.clone());
    let ds = app.synth_ds("gpu", 6).await;
    s.hold_runs_after_epochs(true);
    let run: Run = app.post("/api/runs", merge(tiny(&ds.id, 3), json!({ "device": "auto" }))).await;
    let gpu = folo_gpu::GpuContext::shared().unwrap().summary().name.clone();
    assert!(run.device.starts_with(&gpu));
    let mut sse = app.run_sse(&run.id).await;
    sse.until_event(TIMEOUT, "epoch").await;

    let seed_path = home.join("models/seed.folo");
    save_model_at(&seed_path, "n", &["circle", "square"], 640, 4);
    let seed_id =
        app.models_list().await.iter().find(|m| m.source == Some(ModelSource::File)).unwrap().id.clone();
    let doomed: Run =
        app.post("/api/runs", merge(tiny(&ds.id, 1), json!({ "device": "auto", "weights": seed_id }))).await;
    std::fs::remove_file(&seed_path).unwrap();
    app.run_stop(&run.id).await;
    assert_eq!(
        sse.until_status(TIMEOUT, &["completed", "failed", "stopped"]).await.last().unwrap().1["status"],
        "stopped"
    );
    assert_eq!(app.wait_run_status(&doomed.id, TIMEOUT, &["completed", "failed"]).await, "failed");

    let pool = app.get::<SystemResponse>("/api/system").await.gpu_pool.unwrap();
    assert_eq!((pool.device.as_str(), pool.cached_bytes), ("gpu:0", 0));

    let model_id = app.run_get(&run.id).await.model_id.unwrap();
    let r = app
        .predict(json!({ "model_id": model_id, "dataset_id": ds.id, "image_id": "0", "conf": 0.001 }))
        .await;
    assert!(r.device == "gpu:0" && !r.boxes.is_empty());
    let busy = app.get::<SystemResponse>("/api/system").await.gpu_pool.unwrap();
    wait_async("GPU pool release", Duration::from_secs(20), || async {
        let now = app.get::<SystemResponse>("/api/system").await.gpu_pool.unwrap();
        (now.cached_bytes == 0 && now.live_bytes < busy.live_bytes).then_some(())
    })
    .await;

    let b: BenchmarkReport =
        app.post("/api/system/benchmark", json!({ "imgsz": 64, "batch": 4, "budget_s": 1.0 })).await;
    assert!(
        b.device == "gpu:0" && b.training.peak_vram_bytes.is_some_and(|v| v > 0) && b.train_imgs_per_s > 0.0
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn throughput_from_runs_predictions_and_a_probe() {
    let t = TestDir::new("runs-throughput");
    let home = t.join("home");
    let (app, s) = Http::real_cpu(&home);
    let ds = app.synth_ds("speedy", 6).await;

    let e: RunEstimate = app.post("/api/runs/estimate", tiny(&ds.id, 3)).await;
    assert_eq!(
        (e.source, e.confidence, e.device.as_str()),
        (ThroughputSource::Reference, Confidence::Low, "cpu")
    );
    app.err_post("/api/runs/estimate", json!({ "dataset_id": "ds_none" }), 404, "dataset_not_found").await;

    let run: Run = app.post("/api/runs", tiny(&ds.id, 3)).await;
    let probe = json!({ "imgsz": 64, "batch": 4, "budget_s": 1.0 });
    app.err_post("/api/system/benchmark", probe.clone(), 409, "run_active").await;
    assert_eq!(app.wait_run_status(&run.id, TIMEOUT, &["completed", "failed"]).await, "completed");
    let model = app.run_get(&run.id).await.model_id.unwrap();
    for _ in 0..2 {
        app.predict(json!({ "model_id": model, "dataset_id": ds.id, "image_id": "0" })).await;
    }

    let table: ThroughputTable = app.get("/api/system/throughput").await;
    let row = table.training.iter().find(|r| r.source == ThroughputSource::Measured).unwrap();
    assert_eq!((row.device.as_str(), row.arch, row.imgsz, row.samples), ("cpu", Arch::N, 64, 2));
    assert!(table.inference.iter().any(|r| r.source == ThroughputSource::Measured));

    let e: RunEstimate = app.post("/api/runs/estimate", tiny(&ds.id, 3)).await;
    assert_eq!((e.source, e.basis.exact, e.basis.samples), (ThroughputSource::Measured, true, 2));
    let e2: RunEstimate = app
        .post("/api/runs/estimate", json!({ "dataset_id": ds.id, "imgsz": 96, "device": "cpu", "epochs": 3 }))
        .await;
    assert_eq!((e2.source, e2.basis.exact, e2.basis.imgsz), (ThroughputSource::Measured, false, 64));

    let r: BenchmarkReport = app.post("/api/system/benchmark", probe).await;
    assert!(r.device == "cpu" && r.training.samples == 3 && r.train_imgs_per_s > 0.0 && r.predictions >= 5);
    s.shutdown();
    assert!(home.join("throughput.json").is_file());
    let (app2, _) = Http::real_cpu(&home);
    assert!(
        app2.get::<ThroughputTable>("/api/system/throughput")
            .await
            .training
            .iter()
            .any(|r| r.source == ThroughputSource::Measured)
    );
}
