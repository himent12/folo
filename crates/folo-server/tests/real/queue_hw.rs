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
async fn queue_stop_resume_and_restart() {
    let t = TestDir::new("runs-stop");
    let home = t.join("home");
    let (app, s) = Http::real_cpu(&home);
    let ds = app.synth_ds("stoppy", 6).await;
    s.hold_runs_after_epochs(true);

    let a: Run = app.post("/api/runs", tiny(&ds.id, 2)).await;
    assert_eq!(a.dataset, Some(RunDataset { name: ds.name.clone(), classes: ds.classes.clone() }));
    let b: Run = app.post("/api/runs", tiny(&ds.id, 2)).await;
    let mut sse = app.run_sse(&a.id).await;
    sse.until_event(TIMEOUT, "epoch").await;
    assert_eq!(app.run_get(&b.id).await.status, RunStatus::Queued);
    let stopped_b = app.run_stop(&b.id).await;
    assert!(
        stopped_b.status == RunStatus::Stopped && stopped_b.model_id.is_none() && stopped_b.started.is_none()
    );
    assert!(app.run_logs(&b.id).await.lines[0].message.starts_with("queued behind 1"));

    let (c, d): (Run, Run) =
        (app.post("/api/runs", tiny(&ds.id, 2)).await, app.post("/api/runs", tiny(&ds.id, 2)).await);
    assert_eq!((c.queue_position, d.queue_position), (Some(1), Some(2)));
    app.del(&format!("/api/runs/{}", c.id)).await;
    app.err_get(&format!("/api/runs/{}", c.id), 404, "run_not_found").await;
    assert!(!home.join("runs").join(&c.id).exists());
    assert_eq!(app.run_get(&d.id).await.queue_position, Some(1));
    app.del(&format!("/api/runs/{}", d.id)).await;

    app.err_del(&format!("/api/runs/{}", a.id), 409, "run_active").await;
    let stopping = app.run_stop(&a.id).await;
    assert!(matches!(stopping.status, RunStatus::Stopping | RunStatus::Stopped));
    let stop_uri = format!("/api/runs/{}/stop", a.id);
    let again =
        tokio::time::timeout(Duration::from_secs(10), app.send(empty_req("POST", &stop_uri))).await.unwrap();
    assert!(matches!(again.0, StatusCode::OK | StatusCode::CONFLICT));
    let evs = sse.until_status(TIMEOUT, &["stopped", "completed", "failed"]).await;
    assert_eq!(evs.last().unwrap().1["status"], "stopped");
    let a1 = app.run_get(&a.id).await;
    assert_eq!((a1.status, a1.epoch, a1.model_id.is_some()), (RunStatus::Stopped, 1, true));
    assert!(app.run_logs(&a.id).await.lines.iter().any(|l| l.message.starts_with("epoch 1/2: loss ")));
    app.err(empty_req("POST", &stop_uri), 409, "run_not_active").await;
    s.hold_runs_after_epochs(false);

    let e =
        app.err_post("/api/runs", json!({ "resume_run_id": a.id, "epochs": 5 }), 400, "invalid_config").await;
    assert!(e.message.contains("epochs"));
    app.err_post("/api/runs", json!({ "resume_run_id": "run_none" }), 404, "run_not_found").await;
    // A checkpoint that was cut short fails the run with the file's name and what to do. The next resume works again.
    let last = home.join("runs").join(&a.id).join("weights/last.folo");
    let whole = std::fs::read(&last).unwrap();
    std::fs::write(&last, &whole[..whole.len() / 2]).unwrap();
    let _: Run = app.post_ok("/api/runs", json!({ "resume_run_id": a.id })).await;
    let evs = sse.until_status(TIMEOUT, &["completed", "failed", "stopped"]).await;
    assert_eq!(evs.last().unwrap().1["status"], "failed");
    let cut = app.run_get(&a.id).await;
    assert_eq!(cut.error_code.as_deref(), Some("invalid_weights"));
    let message = cut.error.unwrap();
    assert!(
        message.contains("weights/last.folo is damaged") && message.contains("copy it again"),
        "{message}"
    );
    std::fs::write(&last, &whole).unwrap();
    let res: Run = app
        .post_ok("/api/runs", json!({ "resume_run_id": a.id, "dataset_id": ds.id, "device": "cpu" }))
        .await;
    assert_eq!((res.id.as_str(), res.status), (a.id.as_str(), RunStatus::Queued));
    let evs = sse.until_status(TIMEOUT, &["completed", "failed", "stopped"]).await;
    assert_eq!(evs.last().unwrap().1["status"], "completed");
    let a2 = app.run_get(&a.id).await;
    assert_eq!((a2.status, a2.epoch, a2.step), (RunStatus::Completed, 2, 4));
    let m = app.run_metrics(&a.id).await;
    assert_eq!(m.epochs.iter().map(|e| e.epoch).collect::<Vec<_>>(), [1, 2]);
    assert_eq!(m.steps.iter().map(|s| s.step).collect::<Vec<_>>(), [1, 2, 3, 4]);
    let logs = app.run_logs(&a.id).await;
    assert!(logs.lines.iter().any(|l| l.message == "resuming from weights/last.folo"));
    assert!(logs.lines.iter().any(|l| l.message.starts_with("resumed from")));
    app.err_post("/api/runs", json!({ "resume_run_id": a.id }), 409, "run_not_resumable").await;

    s.hold_runs_after_epochs(true);
    let _: Run = app.post_ok("/api/runs", json!({ "resume_run_id": b.id })).await;
    let mut sse_b = app.run_sse(&b.id).await;
    sse_b.until_event(TIMEOUT, "epoch").await;
    drop((sse, sse_b, app));
    s.shutdown();
    let b1 = s.get_run(&b.id).unwrap();
    assert_eq!((b1.status, b1.error_code.as_deref()), (RunStatus::Stopped, Some("interrupted")));
    drop(s);

    let mut ckpt_epochs = 0u32;
    patch_json(&home.join("runs").join(&b.id).join("run.json"), |file| {
        file["run"]["status"] = json!("running");
        file["run"]["finished"] = Value::Null;
        ckpt_epochs = file["epochs_done"].as_u64().unwrap() as u32;
        assert!(ckpt_epochs >= 1);
        file["epochs_done"] = json!(0);
        file["run"]["best"] = Value::Null;
        file["last_metrics"] = Value::Null;
    });
    let metrics = home.join("runs").join(&b.id).join("metrics.jsonl");
    let text = std::fs::read_to_string(&metrics).unwrap();
    let cut = text.rfind("{\"event\":\"epoch\"").unwrap();
    let rest = text[cut..].find('\n').map_or("", |n| &text[cut + n + 1..]);
    std::fs::write(&metrics, format!("{}{rest}", &text[..cut])).unwrap();

    let (app, _) = Http::real_cpu(&home);
    let b2 = app.run_get(&b.id).await;
    assert_eq!(
        (b2.status, b2.epoch, b2.error_code.as_deref()),
        (RunStatus::Stopped, ckpt_epochs, Some("interrupted"))
    );
    assert!(b2.finished.is_some() && b2.best.is_some());
    let b_last = format!("{}-last", b2.model_id.clone().unwrap().trim_end_matches("-last"));
    assert_eq!(app.get::<Model>(&format!("/api/models/{b_last}")).await.metrics, None);
    let line = app.run_logs(&b.id).await.lines.pop().unwrap().message;
    assert!(line.contains("server stopped during training") && !line.contains("POST /api"));
    assert_eq!(app.get::<RunList>("/api/runs").await.runs.len(), 2);
    assert_eq!(
        app.post_ok::<Run>("/api/runs", json!({ "resume_run_id": b.id })).await.status,
        RunStatus::Queued
    );
    assert_eq!(app.wait_run_status(&b.id, TIMEOUT, &["completed", "failed"]).await, "completed");
    assert_eq!(app.run_get(&b.id).await.epoch, 2);
    assert!(app.get::<Model>(&format!("/api/models/{b_last}")).await.metrics.is_some());
}

#[tokio::test(flavor = "multi_thread")]
async fn queue_moves_and_resolved_config() {
    let t = TestDir::new("runs-queue");
    let home = t.join("home");
    let (app, s) = Http::real_cpu(&home);
    let ds = app.synth_ds("queued", 12).await;
    s.hold_runs_after_epochs(true);

    let a: Run = app.post("/api/runs", tiny(&ds.id, 200)).await;
    let mut sse_a = app.run_sse(&a.id).await;
    sse_a.until_status(TIMEOUT, &["running"]).await;
    let a_now = app.run_get(&a.id).await;
    assert_eq!(a_now.queue_position, None);
    let resolved = a_now.resolved.clone().unwrap();
    assert_eq!((resolved.optimizer, resolved.lr0, resolved.betas), (ResolvedOptimizer::Musgd, 0.01, None));
    assert_eq!(
        (resolved.batch, resolved.accumulate, resolved.nbs, resolved.optimizer_steps_per_epoch),
        (4, 16, 64, 1)
    );
    sse_a.until_event(TIMEOUT, "epoch").await;
    let cfg = read_json(&home.join("runs").join(&a.id).join("config.json"));
    assert_eq!(serde_json::from_value::<ResolvedTrain>(cfg["resolved"].clone()).unwrap(), resolved);
    assert_eq!((&cfg["optimizer"]["lr0"], a_now.config.optimizer), (&json!(resolved.lr0), Optimizer::Auto));

    let [b, c, d] = app.enqueue(std::array::from_fn(|_| tiny(&ds.id, 3))).await;
    let mut sse_b = app.run_sse(&b).await;
    assert_eq!(sse_b.next_json(TIMEOUT).await.0, "status");

    assert_eq!(app.run_queue(&d, json!({ "action": "top" })).await.queue_position, Some(1));
    until_queue(&mut sse_b, json!({ "position": 2, "waiting": 3 })).await;
    let list: RunList = app.get("/api/runs").await;
    let place = |id: &str| list.runs.iter().find(|r| r.id == id).unwrap().queue_position;
    assert_eq!((place(&d), place(&b), place(&c), place(&a.id)), (Some(1), Some(2), Some(3), None));
    assert_eq!(app.run_queue(&b, json!({ "position": 3 })).await.queue_position, Some(3));
    until_queue(&mut sse_b, json!({ "position": 3, "waiting": 3 })).await;
    assert!(app.run_logs(&b).await.lines.last().unwrap().message.contains("position 3 of 3"));

    let e = app
        .err_post(&format!("/api/runs/{}/queue", a.id), json!({ "action": "top" }), 409, "run_not_queued")
        .await;
    assert!(e.message.contains("running"));
    app.err_post(
        &format!("/api/runs/{b}/queue"),
        json!({ "action": "top", "position": 1 }),
        400,
        "invalid_body",
    )
    .await;
    let r = app.run_queue(&c, json!({ "action": "start" })).await;
    assert_eq!(
        (r.status, r.queue_position, app.run_get(&a.id).await.status),
        (RunStatus::Queued, Some(1), RunStatus::Running)
    );
    assert!(app.run_logs(&c).await.lines.last().unwrap().message.contains("starts when the active run ends"));

    let mut sse_c = app.run_sse(&c).await;
    app.run_stop(&a.id).await;
    sse_a.until_status(TIMEOUT, &["stopped"]).await;
    let seen = sse_c.until_status(TIMEOUT, &["running"]).await;
    assert!(seen.iter().rev().find(|(n, _)| n == "queue").is_none_or(|(_, v)| v["position"] == 1));
    until_queue(&mut sse_b, json!({ "position": 2, "waiting": 2 })).await;
    app.err_post(&format!("/api/runs/{c}/queue"), json!({ "action": "bottom" }), 409, "run_not_queued").await;
    app.run_stop(&d).await;
    until_queue(&mut sse_b, json!({ "position": 1, "waiting": 1 })).await;
    assert_eq!(app.run_get(&b).await.queue_position, Some(1));
    for id in [&c, &b] {
        app.run_stop(id).await;
    }
    drop((sse_a, sse_b, sse_c, app));
    s.shutdown();
    drop(s);

    let dir = home.join("runs").join(&a.id);
    for (file, key) in [("run.json", "run"), ("config.json", "")] {
        patch_json(&dir.join(file), |v| {
            let obj = if key.is_empty() { v } else { &mut v[key] };
            assert!(obj.as_object_mut().unwrap().remove("resolved").is_some(), "{file}");
        });
    }
    let (app, _) = Http::real_cpu(&home);
    assert!(resolved.musgd.is_some());
    assert_eq!(app.run_get(&a.id).await.resolved, Some(ResolvedTrain { musgd: None, ..resolved }));
    let d_run = app.run_get(&d).await;
    assert_eq!((d_run.resolved, d_run.queue_position), (None, None));
}

#[tokio::test(flavor = "multi_thread")]
async fn stop_after_last_batch_completes_and_no_runs_start_after_shutdown() {
    let t = TestDir::new("runs-stop-last-shutdown");
    let (app, s) = Http::real_cpu(&t.join("home"));
    let ds = app.synth_ds("last", 4).await;
    s.hold_runs_after_epochs(true);

    // Stop after the last batch still completes the run and logs STOP_REQUESTED once.
    let run: Run = app.post("/api/runs", tiny(&ds.id, 1)).await;
    app.wait_run(&run.id, TIMEOUT, |r| r.epoch == 1).await;
    assert_eq!(app.run_stop(&run.id).await.status, RunStatus::Stopping);
    let done = app.wait_run(&run.id, TIMEOUT, |r| !r.status.is_active()).await;
    assert_eq!((done.status, done.epoch, done.model_id.is_some()), (RunStatus::Completed, 1, true));
    let logs = app.run_logs(&run.id).await;
    let msgs: Vec<&str> = logs.lines.iter().map(|l| l.message.as_str()).collect();
    assert_eq!(msgs.iter().filter(|m| **m == folo_server::STOP_REQUESTED).count(), 1);
    assert!(!msgs.iter().any(|m| m.starts_with("stopped")));

    // After shutdown, neither new runs nor resumes are accepted.
    let stopped: Run = app.post("/api/runs", tiny(&ds.id, 2)).await;
    app.run_stop(&stopped.id).await;
    s.hold_runs_after_epochs(false);
    let s2 = s.clone();
    tokio::task::spawn_blocking(move || s2.shutdown()).await.unwrap();
    assert!(app.err_post("/api/runs", tiny(&ds.id, 1), 503, "shutting_down").await.hint.is_some());
    app.err_post("/api/runs", json!({ "resume_run_id": stopped.id }), 503, "shutting_down").await;
    assert_eq!(s.list_runs().unwrap().len(), 2);
}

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
    let ds = app.synth_ds("gpu", 6).await;
    s.hold_runs_after_epochs(true);
    let run: Run = app.post("/api/runs", merge(tiny(&ds.id, 3), json!({ "device": "auto" }))).await;
    let gpu = folo_gpu::GpuContext::shared().unwrap().summary().name.clone();
    assert!(run.device.starts_with(&gpu), "{} on {gpu}", run.device);
    let mut sse = app.run_sse(&run.id).await;
    sse.until_event(TIMEOUT, "epoch").await;

    let seed_path = home.join("models/seed.folo");
    save_model_at(&seed_path, "n", &["circle", "square"], 640, 4);
    let models = app.get::<ModelList>("/api/models").await.models;
    let seed_id = models.iter().find(|m| m.source == Some(ModelSource::File)).unwrap().id.clone();
    let doomed: Run =
        app.post("/api/runs", merge(tiny(&ds.id, 1), json!({ "device": "auto", "weights": seed_id }))).await;
    assert_eq!(doomed.status, RunStatus::Queued);
    std::fs::remove_file(&seed_path).unwrap();
    app.run_stop(&run.id).await;
    assert_eq!(
        sse.until_status(TIMEOUT, &["completed", "failed", "stopped"]).await.last().unwrap().1["status"],
        "stopped"
    );
    assert_eq!(app.wait_run_status(&doomed.id, TIMEOUT, &["completed", "failed"]).await, "failed");

    let pool = app.get::<SystemResponse>("/api/system").await.gpu_pool.expect("the run used the GPU");
    eprintln!("after the run: {pool:?}");
    assert_eq!((pool.device.as_str(), pool.cached_bytes), ("gpu:0", 0));
    assert!(pool.peak_live_bytes > pool.live_bytes);

    let model_id = app.run_get(&run.id).await.model_id.unwrap();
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
    let ds = app.synth_ds("amp", 4).await;
    let cfg = merge(tiny(&ds.id, 1), json!({ "amp": true }));
    let e = app.err_post("/api/runs", cfg.clone(), 501, "not_supported").await;
    let hint = e.hint.unwrap();
    assert!(e.message.contains("tensor cores") && e.message.contains("on the CPU"));
    assert!(hint.contains("`amp: false`") && hint.contains("--tensor-cores"));
    assert!(s.list_runs().unwrap().is_empty() && dir_names_opt(&home.join("runs")).is_empty());
    assert!(
        app.err_post("/api/runs/estimate", cfg, 501, "not_supported").await.message.contains("tensor cores")
    );

    s.hold_runs_after_epochs(true);
    let done: Run = app.post("/api/runs", tiny(&ds.id, 1)).await;
    let stopped: Run = app.post("/api/runs", tiny(&ds.id, 1)).await;
    assert_eq!(app.run_stop(&stopped.id).await.status, RunStatus::Stopped);
    s.hold_runs_after_epochs(false);
    assert_eq!(app.wait_run_status(&done.id, TIMEOUT, &["completed", "failed"]).await, "completed");
    drop(app);
    tokio::task::spawn_blocking(move || s.shutdown()).await.unwrap();
    for id in [&stopped.id, &done.id] {
        patch_json(&home.join("runs").join(id).join("run.json"), |v| v["run"]["config"]["amp"] = json!(true));
    }

    let (app, _) = Http::real_cpu(&home);
    let e = app.err_post("/api/runs", json!({ "resume_run_id": stopped.id }), 501, "not_supported").await;
    let hint = e.hint.unwrap();
    assert!(hint.contains("resumes in it") && !hint.contains("`amp: false`"));
    assert_eq!(app.run_get(&stopped.id).await.status, RunStatus::Stopped);
    app.err_post("/api/runs", json!({ "resume_run_id": done.id }), 409, "run_not_resumable").await;
    app.err_post("/api/runs", json!({ "resume_run_id": stopped.id, "epochs": 7 }), 400, "invalid_config")
        .await;
}

#[tokio::test(flavor = "multi_thread")]
async fn throughput_from_runs_predictions_and_a_probe() {
    let t = TestDir::new("runs-throughput");
    let home = t.join("home");
    let (app, s) = Http::real_cpu(&home);
    let ds = app.synth_ds("speedy", 6).await;

    let e: RunEstimate = app.post("/api/runs/estimate", tiny(&ds.id, 3)).await;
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

    let run: Run = app.post("/api/runs", tiny(&ds.id, 3)).await;
    let probe = json!({ "imgsz": 64, "batch": 4, "budget_s": 1.0 });
    app.err_post("/api/system/benchmark", probe.clone(), 409, "run_active").await;
    assert_eq!(app.wait_run_status(&run.id, TIMEOUT, &["completed", "failed"]).await, "completed");
    let model = app.run_get(&run.id).await.model_id.unwrap();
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

    let e: RunEstimate = app.post("/api/runs/estimate", tiny(&ds.id, 3)).await;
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
