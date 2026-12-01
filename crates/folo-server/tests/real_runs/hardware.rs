//! The hardware: `device: auto` on a GPU, `amp` without tensor cores, and the throughput table.

use std::sync::Arc;
use std::time::Duration;

use folo_server::api::*;
use folo_server::{RealStore, Store};
use folo_test_support::TestDir;
use serde_json::json;

use super::harness::{Http, TIMEOUT, dataset, open_sse, tiny, wait_status};
use crate::common::{patch_json, save_model_at, wait_async};

#[tokio::test(flavor = "multi_thread")]
async fn auto_trains_and_predicts_on_the_gpu() {
    match folo_gpu::GpuContext::shared() {
        Ok(ctx) if ctx.summary().device_type != "Cpu" => {}
        Ok(ctx) => return eprintln!("note: skipping, software adapter {}", ctx.summary().name),
        Err(e) => return eprintln!("note: skipping, no GPU adapter: {e}"),
    }
    let t = TestDir::new("runs-gpu");
    let home = t.join("home");
    let s = Arc::new(
        RealStore::open(home.clone())
            .recheck_every(Duration::ZERO)
            .gpu_idle_release(Duration::from_millis(300), Duration::from_millis(600)),
    );
    let app = Http::from_store(s.clone());
    let ds = dataset(&app, "gpu", 6).await;
    s.hold_runs_after_epochs(true);
    let mut cfg = tiny(&ds, 3);
    cfg["device"] = json!("auto");
    let run: Run = app.post("/api/runs", cfg).await;
    let gpu = folo_gpu::GpuContext::shared().unwrap().summary().name.clone();
    assert!(run.device.starts_with(&gpu), "{} on {gpu}", run.device);
    let mut sse = open_sse(&app, &run.id).await;
    sse.until_event(TIMEOUT, "epoch").await;

    let seed_path = home.join("models/seed.folo");
    save_model_at(&seed_path, "n", &["circle", "square"], 640, 4);
    let models = app.get::<ModelList>("/api/models").await.models;
    let seed_id = models.iter().find(|m| m.source == Some(ModelSource::File)).unwrap().id.clone();
    let mut doomed = tiny(&ds, 1);
    doomed["device"] = json!("auto");
    doomed["weights"] = json!(seed_id);
    let doomed: Run = app.post("/api/runs", doomed).await;
    assert_eq!(doomed.status, RunStatus::Queued);
    std::fs::remove_file(&seed_path).unwrap();
    let _: Run = app.post_empty(&format!("/api/runs/{}/stop", run.id)).await;
    assert_eq!(
        sse.until_status(TIMEOUT, &["completed", "failed", "stopped"]).await.last().unwrap().1["status"],
        "stopped"
    );
    assert_eq!(wait_status(&app, &doomed.id, &["completed", "failed"]).await, "failed");

    let pool = app.get::<SystemResponse>("/api/system").await.gpu_pool.expect("the run used the GPU");
    eprintln!("after the run: {pool:?}");
    assert_eq!((pool.device.as_str(), pool.cached_bytes), ("gpu:0", 0));
    assert!(pool.peak_live_bytes > pool.live_bytes);

    let model_id = app.get::<Run>(&format!("/api/runs/{}", run.id)).await.model_id.unwrap();
    let r: PredictResponse = app
        .post(
            "/api/predict",
            json!({ "model_id": model_id, "dataset_id": ds.id, "image_id": "0", "conf": 0.001 }),
        )
        .await;
    assert!(r.device == "gpu:0" && !r.boxes.is_empty());
    let busy = app.get::<SystemResponse>("/api/system").await.gpu_pool.unwrap();
    assert!(busy.cached_bytes > 0 && busy.live_bytes > 0);
    let idle = wait_async("GPU pool release", Duration::from_secs(20), || async {
        let now = app.get::<SystemResponse>("/api/system").await.gpu_pool.unwrap();
        (now.cached_bytes == 0 && now.live_bytes < busy.live_bytes).then_some(now)
    })
    .await;
    eprintln!("idle after a prediction: {idle:?} (busy {busy:?})");
    assert_eq!(
        app.get::<SystemInfo>("/api/system").await.gpus.first().map(|g| g.name.as_str()),
        Some(gpu.as_str())
    );

    let b: BenchmarkReport =
        app.post("/api/system/benchmark", json!({ "imgsz": 64, "batch": 4, "budget_s": 1.0 })).await;
    assert_eq!((b.device.as_str(), b.device_name.as_str(), b.training.batch), ("gpu:0", gpu.as_str(), 4));
    assert!(
        b.training.peak_vram_bytes.is_some_and(|v| v > 0) && b.train_imgs_per_s > 0.0 && b.latency_ms > 0.0
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn amp_run_without_tensor_cores_is_refused_up_front() {
    let t = TestDir::new("runs-amp");
    let home = t.join("home");
    let (app, s) = Http::real_cpu(&home);
    let ds = dataset(&app, "amp", 4).await;
    let mut cfg = tiny(&ds, 1);
    cfg["amp"] = json!(true);
    let e = app.err_post("/api/runs", cfg.clone(), 501, "not_supported").await;
    let hint = e.hint.unwrap();
    assert!(e.message.contains("tensor cores") && e.message.contains("on the CPU"));
    assert!(hint.contains("`amp: false`") && hint.contains("--tensor-cores"));
    assert!(s.list_runs().unwrap().is_empty());
    assert!(!home.join("runs").exists() || std::fs::read_dir(home.join("runs")).unwrap().next().is_none());
    assert!(
        app.err_post("/api/runs/estimate", cfg, 501, "not_supported").await.message.contains("tensor cores")
    );

    s.hold_runs_after_epochs(true);
    let done: Run = app.post("/api/runs", tiny(&ds, 1)).await;
    let stopped: Run = app.post("/api/runs", tiny(&ds, 1)).await;
    assert_eq!(
        app.post_empty::<Run>(&format!("/api/runs/{}/stop", stopped.id)).await.status,
        RunStatus::Stopped
    );
    s.hold_runs_after_epochs(false);
    assert_eq!(wait_status(&app, &done.id, &["completed", "failed"]).await, "completed");
    drop(app);
    tokio::task::spawn_blocking(move || s.shutdown()).await.unwrap();
    for id in [&stopped.id, &done.id] {
        patch_json(&home.join("runs").join(id).join("run.json"), |v| v["run"]["config"]["amp"] = json!(true));
    }

    let (app, _) = Http::real_cpu(&home);
    let e = app.err_post("/api/runs", json!({ "resume_run_id": stopped.id }), 501, "not_supported").await;
    let hint = e.hint.unwrap();
    assert!(hint.contains("resumes in it") && !hint.contains("`amp: false`"));
    assert_eq!(app.get::<Run>(&format!("/api/runs/{}", stopped.id)).await.status, RunStatus::Stopped);
    app.err_post("/api/runs", json!({ "resume_run_id": done.id }), 409, "run_not_resumable").await;
    app.err_post("/api/runs", json!({ "resume_run_id": stopped.id, "epochs": 7 }), 400, "invalid_config")
        .await;
}

#[tokio::test(flavor = "multi_thread")]
async fn throughput_from_runs_predictions_and_a_probe() {
    let t = TestDir::new("runs-throughput");
    let home = t.join("home");
    let (app, s) = Http::real_cpu(&home);
    let ds = dataset(&app, "speedy", 6).await;

    let e: RunEstimate = app.post("/api/runs/estimate", tiny(&ds, 3)).await;
    assert_eq!(
        (e.source, e.confidence, e.device.as_str(), e.train_images, e.val_images, e.batches_per_epoch),
        (ThroughputSource::Reference, Confidence::Low, "cpu", 5, 1, 2)
    );
    assert_eq!(
        e.phases.iter().map(|p| (p.phase, p.epochs)).collect::<Vec<_>>(),
        [(PhaseKind::Mosaic, 2), (PhaseKind::CloseMosaic, 1)]
    );
    app.err_posts(
        "/api/runs/estimate",
        &[
            (json!({ "dataset_id": ds.id, "imgsz": 48, "device": "cpu" }), 400, "invalid_config", ""),
            (
                json!({ "dataset_id": ds.id, "device": "cpu", "distill": { "teacher": "t" } }),
                400,
                "invalid_config",
                "",
            ),
            (json!({ "dataset_id": ds.id, "device": "cpu", "amp": true }), 501, "not_supported", ""),
            (json!({ "dataset_id": "ds_none" }), 404, "dataset_not_found", ""),
        ],
    )
    .await;
    let _: RunEstimate = app
        .post("/api/runs/estimate", json!({ "dataset_id": ds.id, "device": "cpu", "name": "n".repeat(65) }))
        .await;

    let run: Run = app.post("/api/runs", tiny(&ds, 3)).await;
    let probe = json!({ "imgsz": 64, "batch": 4, "budget_s": 1.0 });
    app.err_post("/api/system/benchmark", probe.clone(), 409, "run_active").await;
    assert_eq!(wait_status(&app, &run.id, &["completed", "failed"]).await, "completed");
    let model = app.get::<Run>(&format!("/api/runs/{}", run.id)).await.model_id.unwrap();
    for _ in 0..2 {
        let _: PredictResponse = app
            .post("/api/predict", json!({ "model_id": model, "dataset_id": ds.id, "image_id": "0" }))
            .await;
    }

    let table: ThroughputTable = app.get("/api/system/throughput").await;
    let row = table.training.iter().find(|r| r.source == ThroughputSource::Measured).expect("a measured row");
    assert_eq!((row.device.as_str(), row.arch, row.imgsz, row.amp), ("cpu", Arch::N, 64, false));
    assert_eq!((row.mosaic.unwrap().samples, row.close_mosaic.unwrap().samples, row.samples), (1, 1, 2));
    assert!(row.updated.is_some() && row.note.is_none() && row.peak_vram_bytes.is_none());
    let infer =
        table.inference.iter().find(|r| r.source == ThroughputSource::Measured).expect("a predict row");
    assert_eq!((infer.arch, infer.imgsz, infer.samples), (Arch::N, 64, 1));

    let e: RunEstimate = app.post("/api/runs/estimate", tiny(&ds, 3)).await;
    assert_eq!(
        (e.source, e.confidence, e.basis.exact, e.basis.samples),
        (ThroughputSource::Measured, Confidence::Medium, true, 2)
    );
    let e: RunEstimate = app
        .post("/api/runs/estimate", json!({ "dataset_id": ds.id, "imgsz": 96, "device": "cpu", "epochs": 3 }))
        .await;
    assert_eq!((e.source, e.basis.exact, e.basis.imgsz), (ThroughputSource::Measured, false, 64));

    let r: BenchmarkReport = app.post("/api/system/benchmark", probe).await;
    assert_eq!(
        (r.device.as_str(), r.training.imgsz, r.training.probes, r.training.samples),
        ("cpu", 64, 1, 3)
    );
    assert!(
        r.train_imgs_per_s > 0.0
            && r.train_batches >= 1
            && r.predictions >= 5
            && r.latency_ms > 0.0
            && r.elapsed_s < 60.0
    );

    s.shutdown();
    assert!(home.join("throughput.json").is_file());
    let (app2, _) = Http::real_cpu(&home);
    let measured = |t: &ThroughputTable| {
        (
            t.training.iter().filter(|r| r.source == ThroughputSource::Measured).cloned().collect::<Vec<_>>(),
            t.inference
                .iter()
                .filter(|r| r.source == ThroughputSource::Measured)
                .cloned()
                .collect::<Vec<_>>(),
        )
    };
    assert_eq!(
        measured(&app2.get("/api/system/throughput").await),
        measured(&app.get("/api/system/throughput").await)
    );
}
