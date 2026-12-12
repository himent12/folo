//! Integration tests for rectangular WxH world training, recurrent memory + BPTT + RAM cache,
//! mid-run checkpoint Playground sessions (`run_id` + `checkpoint`), and end-to-end cloud GPU
//! world training over loopback and fake worker servers.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, Once};
use std::time::Duration;

use folo_server::api::*;
use folo_server::cloud::Tuning;
use folo_server::{Options, RealStore, Server, Store, Token};
use folo_test_support::TestDir;
use serde_json::{Value, json};

use crate::common::{Http, merge};
use crate::{
    connect_remote, fast_cloud_tuning, real_world, start_world_run, synth_world, wait_wrun, wait_wrun_done,
};

fn no_gpu() {
    static ONCE: Once = Once::new();
    // SAFETY: called at test entry before worker threads probe GPU adapters.
    ONCE.call_once(|| unsafe { std::env::set_var("FOLO_GPU_ADAPTER", "folo-world-tests-no-such-adapter") });
}

fn cloud_run_body(ds_id: &str, name: &str, conn_id: &str, offer_id: &str, extra: Value) -> Value {
    merge(
        json!({
            "dataset_id": ds_id, "name": name, "epochs": 1, "batch": 2, "imgsz": 32,
            "context_frames": 2, "rollout_horizon": 2, "denoise_steps": 1,
            "compute": { "connection_id": conn_id, "offer_id": offer_id }
        }),
        extra,
    )
}

#[tokio::test]
async fn world_rich_config_validation_rectangular_memory_ram_cache_and_checkpoint_sessions() {
    let (_dir, store, c) = real_world("world-rich-knobs-and-sessions");
    let ds = synth_world(&c, "knobs-arena", "arena", json!({ "steps": 6, "seed": 41 })).await;

    for bad in [
        json!({ "dataset_id": ds.id, "width": 13, "device": "cpu" }),
        json!({ "dataset_id": ds.id, "height": 4, "device": "cpu" }),
        json!({ "dataset_id": ds.id, "memory_channels": 6, "device": "cpu" }),
        json!({ "dataset_id": ds.id, "bptt_steps": 0, "device": "cpu" }),
        json!({ "dataset_id": ds.id, "self_forcing_prob": 1.5, "device": "cpu" }),
        json!({ "dataset_id": ds.id, "terminal_oversample": 0, "device": "cpu" }),
        json!({ "dataset_id": ds.id, "terminal_oversample": 65, "device": "cpu" }),
        json!({ "dataset_id": ds.id, "vae_id": "", "device": "cpu" }),
        json!({ "dataset_id": ds.id, "device": "cpu", "compute": { "connection_id": "cc_1", "offer_id": "cpu" } }),
    ] {
        c.err_post("/api/world/runs", bad, 400, "invalid_config").await;
    }

    let env_init = json!({ "kind": "env_seed", "env": "arena" });
    c.err_posts(
        "/api/world/sessions",
        &[
            (json!({ "init": env_init }), 400, "invalid_body", ""),
            (json!({ "model_id": "wm_a", "run_id": "wrun_a", "init": env_init }), 400, "invalid_body", ""),
            (json!({ "model_id": "wm_a", "checkpoint": "best", "init": env_init }), 400, "invalid_body", ""),
            (
                json!({ "run_id": "wrun_a", "checkpoint": "epoch1", "init": env_init }),
                400,
                "invalid_config",
                "",
            ),
            (json!({ "run_id": "wrun_missing", "init": env_init }), 404, "world_run_not_found", ""),
        ],
    )
    .await;

    let run = start_world_run(
        &c,
        &ds.id,
        json!({
            "name": "rect-mem-ram", "arch": "folo-world-n", "epochs": 2, "width": 40, "height": 24,
            "solver": "euler", "seed": 5, "memory_channels": 8, "bptt_steps": 2,
            "self_forcing_prob": 0.0, "terminal_oversample": 2, "cache_ram": true,
            "predict_reward": true, "predict_done": true
        }),
    )
    .await;
    assert_eq!(
        (run.config.resolved_size(), run.config.memory_channels, run.config.bptt_steps),
        ([40, 24], 8, 2)
    );
    assert!(run.config.cache_ram && !run.config.flip_augment);

    let mid = wait_wrun(&c, &run.id, "first checkpoint", |r| r.has_checkpoint || !r.status.is_active()).await;
    assert!(mid.has_checkpoint, "expected checkpoint on disk: {mid:?}");

    let last_sess: WorldSession = c
        .created(
            "/api/world/sessions",
            json!({ "run_id": run.id, "checkpoint": "last", "init": { "kind": "env_seed", "env": "arena", "seed": 11 }, "denoise_steps": 1, "format": "base64" }),
        )
        .await;
    assert_eq!(
        (
            last_sess.width,
            last_sess.height,
            last_sess.resolution,
            last_sess.memory_channels,
            last_sess.latent_space
        ),
        (Some(40), Some(24), 40, 8, false)
    );
    assert_eq!((last_sess.frame.width, last_sess.frame.height), (40, 24));
    let stepped: WorldStepResponse = c
        .post_ok(
            &format!("/api/world/sessions/{}/step", last_sess.id),
            json!({ "action": 1, "steps": 1, "denoise_steps": 1, "format": "base64" }),
        )
        .await;
    assert!(
        stepped.step == 1
            && (stepped.frame.width, stepped.frame.height) == (40, 24)
            && stepped.frame.png_base64.is_some()
    );
    c.del(&format!("/api/world/sessions/{}", last_sess.id)).await;

    let done = wait_wrun_done(&c, &run.id).await;
    assert!(
        done.status == RunStatus::Completed && done.has_checkpoint && done.has_best,
        "error: {:?}",
        done.error
    );
    let model_id = done.model_id.expect("completed run must have model_id");
    let model: WorldModel = c.get(&format!("/api/world/models/{model_id}")).await;
    assert_eq!(
        (model.width, model.height, model.imgsz, model.memory_channels, model.latent_space),
        (Some(40), Some(24), 40, 8, false)
    );

    let best_sess: WorldSession = c
        .created(
            "/api/world/sessions",
            json!({ "run_id": run.id, "init": { "kind": "env_seed", "env": "arena", "seed": 12 }, "denoise_steps": 1, "format": "none" }),
        )
        .await;
    assert_eq!(
        (best_sess.model_id.as_str(), best_sess.width, best_sess.height),
        (model_id.as_str(), Some(40), Some(24))
    );
    c.del(&format!("/api/world/sessions/{}", best_sess.id)).await;

    c.del(&format!("/api/world/models/{model_id}")).await;
    c.err_get(&format!("/api/world/models/{model_id}-last"), 404, "world_model_not_found").await;
    let remaining: WorldModelList = c.get("/api/world/models").await;
    assert!(!remaining.models.iter().any(|m| m.run_id.as_deref() == Some(run.id.as_str())));
    let after_del: WorldRun = c.get(&format!("/api/world/runs/{}", run.id)).await;
    assert!(!after_del.has_best && !after_del.has_checkpoint);
    c.err_post(
        "/api/world/sessions",
        json!({ "run_id": run.id, "checkpoint": "best", "init": { "kind": "env_seed", "env": "arena", "seed": 1 } }),
        404,
        "world_model_not_found",
    )
    .await;
    drop(store);
}

#[tokio::test(flavor = "multi_thread")]
async fn cloud_world_training_uploads_dataset_mirrors_sse_and_collects_weights() {
    no_gpu();
    let dir = TestDir::new("world-cloud-remote-e2e");

    let worker_store = Arc::new(RealStore::open(dir.join("worker")).device("cpu").tiny_world_scale(true));
    let token_str = "world-remote-token-0123456789";
    let worker_router =
        Server::new(worker_store.clone(), Options { token: Token::new(token_str), ..Options::default() })
            .router();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let worker_url = format!("http://{}", listener.local_addr().unwrap());
    let worker_task = tokio::spawn(async move {
        let _ = axum::serve(listener, worker_router).await;
    });

    let control_store = Arc::new(
        RealStore::open_with_cloud(dir.join("home"), folo_cloud::providers(), fast_cloud_tuning(20, 400))
            .device("cpu")
            .tiny_world_scale(true),
    );
    let c = Http::from_store(control_store.clone() as Arc<dyn Store>);
    let (conn, offer_id) = connect_remote(&c, "loopback-world-gpu", &worker_url, token_str).await;
    let ds = synth_world(&c, "cloud-arena", "arena", json!({ "seed": 77 })).await;

    let run: WorldRun = c
        .created(
            "/api/world/runs",
            cloud_run_body(
                &ds.id,
                "cloud-world-e2e",
                &conn.id,
                &offer_id,
                json!({ "arch": "folo-world-n", "batch": 4, "width": 32, "height": 24, "solver": "euler", "memory_channels": 8, "seed": 9 }),
            ),
        )
        .await;
    assert!(run.cloud.is_some() && run.queue_position.is_none());

    let mut sse = c.sse(&format!("/api/world/runs/{}/events", run.id)).await;
    let events = sse.until_status(Duration::from_secs(60), &["completed", "failed", "stopped"]).await;
    assert_eq!(events.last().unwrap().1["status"].as_str(), Some("completed"), "SSE events: {events:?}");
    for kind in ["cloud", "step", "epoch"] {
        assert!(events.iter().any(|(n, _)| n == kind), "missing {kind} SSE event");
    }

    let done: WorldRun = c.get(&format!("/api/world/runs/{}", run.id)).await;
    assert!(
        done.status == RunStatus::Completed && done.has_checkpoint && done.has_best,
        "error: {:?}",
        done.error
    );
    let cl = done.cloud.as_ref().expect("cloud run info");
    assert!(cl.phase == CloudPhase::Released && cl.synced.is_some());

    let metrics: WorldRunMetrics = c.get(&format!("/api/world/runs/{}/metrics", run.id)).await;
    assert!(!metrics.steps.is_empty() && metrics.epochs.len() == 1);
    let weights_dir = dir.join("home/world/runs").join(&run.id).join("weights");
    assert!(weights_dir.join("best.folo").is_file() && weights_dir.join("last.folo").is_file());

    let model_id = done.model_id.expect("cloud world run must register local model_id");
    let model: WorldModel = c.get(&format!("/api/world/models/{model_id}")).await;
    assert_eq!((model.width, model.height, model.memory_channels), (Some(32), Some(24), 8));

    let sess: WorldSession = c
        .created(
            "/api/world/sessions",
            json!({ "model_id": model_id, "init": { "kind": "env_seed", "env": "arena", "seed": 3 }, "denoise_steps": 1, "format": "base64" }),
        )
        .await;
    assert_eq!((sess.width, sess.height, sess.memory_channels), (Some(32), Some(24), 8));
    let step: WorldStepResponse = c
        .post_ok(
            &format!("/api/world/sessions/{}/step", sess.id),
            json!({ "action": 2, "steps": 1, "denoise_steps": 1, "format": "base64" }),
        )
        .await;
    assert_eq!((step.step, step.frame.width, step.frame.height), (1, 32, 24));
    c.del(&format!("/api/world/sessions/{}", sess.id)).await;

    let worker_runs = worker_store.worlds().unwrap().list_runs().unwrap();
    assert_eq!((worker_store.worlds().unwrap().list_datasets().unwrap().len(), worker_runs.len()), (1, 1));
    assert!(worker_runs[0].config.compute.is_none());

    // Second cloud run reuses worker dataset via fingerprint dedup.
    let run2: WorldRun = c
        .created(
            "/api/world/runs",
            cloud_run_body(&ds.id, "cloud-world-dedup", &conn.id, &offer_id, json!({ "batch": 4 })),
        )
        .await;
    assert_eq!(wait_wrun_done(&c, &run2.id).await.status, RunStatus::Completed);
    assert_eq!(worker_store.worlds().unwrap().list_datasets().unwrap().len(), 1);
    assert_eq!(worker_store.worlds().unwrap().list_runs().unwrap().len(), 2);

    c.del(&format!("/api/cloud/connections/{}", conn.id)).await;
    drop(control_store);
    worker_task.abort();
    drop(worker_store);
}

#[derive(Clone, Copy)]
enum FakeWorkerMode {
    HoldUntilNotified,
    EmitTraversalSample,
    IgnoreStop,
}

struct FakeWorkerState {
    mode: FakeWorkerMode,
    status: Mutex<RunStatus>,
    release: tokio::sync::Notify,
    bad_sample_png_hits: AtomicUsize,
}

impl FakeWorkerState {
    fn world_run(&self) -> WorldRun {
        let status = *self.status.lock().unwrap();
        let mut r: WorldRun = serde_json::from_value(json!({
            "id": "wrun_remote1", "name": "remote", "status": status,
            "config": { "dataset_id": "wds_remote1" }, "created": "2026-11-01T00:00:00Z",
            "started": "2026-11-01T00:00:01Z", "epoch": 1, "epochs": 1,
            "step": 1, "steps_per_epoch": 1, "device": "cpu", "dataset_name": "ds"
        }))
        .unwrap();
        r.finished = (!status.is_active()).then(|| "2026-11-01T00:00:02Z".into());
        r
    }
}

async fn start_fake_worker(
    mode: FakeWorkerMode,
) -> (String, Arc<FakeWorkerState>, tokio::task::JoinHandle<()>) {
    use axum::extract::{Path, State};
    use axum::http::StatusCode;
    use axum::response::IntoResponse;
    use axum::response::sse::{Event, Sse};
    use axum::routing::{get, post};
    use axum::{Json, Router};

    let st = Arc::new(FakeWorkerState {
        mode,
        status: Mutex::new(RunStatus::Running),
        release: tokio::sync::Notify::new(),
        bad_sample_png_hits: AtomicUsize::new(0),
    });
    let app = Router::new()
        .route("/api/health", get(|| async {
            Json(json!({ "status": "ok", "version": env!("CARGO_PKG_VERSION"), "mock": false,
                         "features": ["uploads", "run_cursors", "run_checkpoint", "world_models"] }))
        }))
        .route("/api/system", get(|| async {
            Json(json!({
                "cpu": { "name": "fake", "threads": 2, "util": 0.0 },
                "memory": { "used_bytes": 0, "total_bytes": 1024 }, "gpus": [],
                "features": ["uploads", "run_cursors", "run_checkpoint", "world_models"],
                "capabilities": { "device": "cpu", "shader_f16": false,
                    "tensor_cores": { "available": false, "enabled": false }, "amp": { "available": false, "reason": "cpu" } }
            }))
        }))
        .route("/api/uploads", post(|| async {
            (StatusCode::OK, Json(json!({
                "existing": { "world_dataset": {
                    "id": "wds_remote1", "name": "remote-ds", "path": "/tmp/remote-ds", "format": "packed",
                    "env": "arena", "resolution": 32, "fps": 10.0,
                    "action_space": { "kind": "discrete", "names": ["noop"] },
                    "episodes": 3, "frames": 18, "splits": { "train": 2, "val": 1, "test": 0 },
                    "has_rewards": true, "has_dones": true, "created": "2026-11-01T00:00:00Z"
                }}
            })))
        }))
        .route("/api/world/runs", get(|| async { Json(json!({ "runs": [] })) })
            .post(|State(s): State<Arc<FakeWorkerState>>| async move { (StatusCode::CREATED, Json(s.world_run())) }))
        .route("/api/world/runs/{id}", get(|State(s): State<Arc<FakeWorkerState>>| async move { Json(s.world_run()) }))
        .route("/api/world/runs/{id}/stop", post(|State(s): State<Arc<FakeWorkerState>>| async move {
            if matches!(s.mode, FakeWorkerMode::IgnoreStop) {
                *s.status.lock().unwrap() = RunStatus::Stopping;
            }
            Json(s.world_run())
        }))
        .route("/api/world/runs/{id}/metrics", get(|| async { Json(json!({ "steps": [], "epochs": [] })) }))
        .route("/api/world/runs/{id}/samples", get(|State(s): State<Arc<FakeWorkerState>>| async move {
            if matches!(s.mode, FakeWorkerMode::EmitTraversalSample) {
                Json(json!({ "epoch": 1, "samples": [{
                    "epoch": 1, "sample_id": "../evil", "episode_id": "ep0", "start_frame": 0, "horizon": 1,
                    "psnr_per_step": [], "filmstrip_url": "/api/world/runs/wrun_remote1/samples/..%2Fevil.png"
                }]})).into_response()
            } else {
                (StatusCode::NOT_FOUND, Json(json!({ "error": { "code": "epoch_not_available", "message": "none" } }))).into_response()
            }
        }))
        .route("/api/world/runs/{id}/samples/{sample_png}", get(|State(s): State<Arc<FakeWorkerState>>, Path((_, _)): Path<(String, String)>| async move {
            s.bad_sample_png_hits.fetch_add(1, Ordering::SeqCst);
            (StatusCode::OK, b"\x89PNG".to_vec())
        }))
        .route("/api/world/runs/{id}/events", get(|State(s): State<Arc<FakeWorkerState>>| async move {
            let stream = futures_util::stream::unfold((s, 0u8), |(s, stage)| async move {
                let ev = |name: &str, data: &str| Event::default().event(name).data(data);
                match (s.mode, stage) {
                    (FakeWorkerMode::HoldUntilNotified, 0) => Some((Ok::<_, std::convert::Infallible>(ev("status", r#"{"status":"running","error":null}"#)), (s, 1))),
                    (FakeWorkerMode::HoldUntilNotified, 1) => {
                        if s.status.lock().unwrap().is_active() { s.release.notified().await; }
                        Some((Ok(ev("status", r#"{"status":"completed","error":null}"#)), (s, 2)))
                    }
                    (FakeWorkerMode::EmitTraversalSample, 0) => Some((Ok(ev("sample", r#"{"epoch":1,"sample_id":"../evil","episode_id":"ep0","start_frame":0,"horizon":1,"psnr_per_step":[],"filmstrip_url":""}"#)), (s, 1))),
                    (FakeWorkerMode::EmitTraversalSample, 1) => {
                        *s.status.lock().unwrap() = RunStatus::Completed;
                        Some((Ok(ev("status", r#"{"status":"completed","error":null}"#)), (s, 2)))
                    }
                    (FakeWorkerMode::IgnoreStop, 0) => Some((Ok(ev("status", r#"{"status":"running","error":null}"#)), (s, 1))),
                    (FakeWorkerMode::IgnoreStop, 1) => { tokio::time::sleep(Duration::from_secs(10)).await; None }
                    _ => None,
                }
            });
            Sse::new(stream)
        }))
        .route("/api/world/models/{id}/weights", get(|| async {
            (StatusCode::NOT_FOUND, Json(json!({ "error": { "code": "world_model_not_found", "message": "none" } })))
        }))
        .with_state(st.clone());

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let task = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    (url, st, task)
}

struct FakeProvisioningProvider {
    worker_url: String,
    terminations: Arc<AtomicUsize>,
    live_terminations: Arc<AtomicUsize>,
    live_flag: Arc<AtomicBool>,
}

impl folo_cloud::Provider for FakeProvisioningProvider {
    fn info(&self) -> CloudProvider {
        CloudProvider {
            id: "fakeprov".into(),
            name: "FakeProv".into(),
            about: "test".into(),
            docs_url: None,
            fields: vec![CloudField {
                key: "api_key".into(),
                label: "API key".into(),
                secret: true,
                required: true,
                placeholder: None,
                help: None,
            }],
            provisions: true,
            self_terminates: false,
        }
    }
    fn check(&self, _: &folo_cloud::Values) -> folo_cloud::Result<folo_cloud::Account> {
        Ok(Default::default())
    }
    fn offers(&self, _: &folo_cloud::Values) -> folo_cloud::Result<Vec<CloudOffer>> {
        Ok(vec![CloudOffer {
            id: "fake-gpu".into(),
            gpu: "Fake GPU".into(),
            gpu_count: 1,
            vram_bytes: 0,
            price_per_hour: Some(0.5),
            region: None,
            detail: None,
            availability: CloudAvailability::High,
        }])
    }
    fn launch(&self, _: &folo_cloud::Values, _: &folo_cloud::LaunchSpec) -> folo_cloud::Result<String> {
        Ok("pod-world-1".into())
    }
    fn state(&self, _: &folo_cloud::Values, _: &str) -> folo_cloud::Result<folo_cloud::InstanceState> {
        Ok(folo_cloud::InstanceState::running(self.worker_url.clone()))
    }
    fn find(&self, _: &folo_cloud::Values, _: &str) -> folo_cloud::Result<Vec<String>> {
        Ok(vec!["pod-world-1".into()])
    }
    fn terminate(&self, _: &folo_cloud::Values, _: &str) -> folo_cloud::Result<()> {
        self.terminations.fetch_add(1, Ordering::SeqCst);
        if self.live_flag.load(Ordering::SeqCst) {
            self.live_terminations.fetch_add(1, Ordering::SeqCst);
        }
        Ok(())
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn cloud_reaper_preserves_locked_live_provisioned_world_run() {
    let dir = TestDir::new("world-cloud-reaper-lock");
    let (worker_url, worker, worker_task) = start_fake_worker(FakeWorkerMode::HoldUntilNotified).await;
    let (terminations, live_terminations, live_flag) =
        (Arc::new(AtomicUsize::new(0)), Arc::new(AtomicUsize::new(0)), Arc::new(AtomicBool::new(true)));
    let prov = Arc::new(FakeProvisioningProvider {
        worker_url,
        terminations: terminations.clone(),
        live_terminations: live_terminations.clone(),
        live_flag: live_flag.clone(),
    });
    let tuning = Tuning { reaper_every: Duration::from_millis(20), ..fast_cloud_tuning(20, 300) };
    let store = Arc::new(RealStore::open_with_cloud(dir.to_path_buf(), vec![prov], tuning).device("cpu"));
    let c = Http::from_store(store.clone() as Arc<dyn Store>);

    let conn: CloudConnection = c
        .created(
            "/api/cloud/connections",
            json!({ "provider": "fakeprov", "name": "fp", "values": { "api_key": "key-0123456789" } }),
        )
        .await;
    let ds = synth_world(&c, "reaper-ds", "arena", json!({ "seed": 19 })).await;
    let run: WorldRun = c
        .created(
            "/api/world/runs",
            cloud_run_body(&ds.id, "reaper-world-run", &conn.id, "fake-gpu", json!({})),
        )
        .await;

    wait_wrun(&c, &run.id, "training phase", |r| {
        r.cloud.as_ref().is_some_and(|cl| cl.phase == CloudPhase::Training)
    })
    .await;
    tokio::time::sleep(Duration::from_millis(140)).await;
    assert_eq!(live_terminations.load(Ordering::SeqCst), 0);

    live_flag.store(false, Ordering::SeqCst);
    *worker.status.lock().unwrap() = RunStatus::Completed;
    worker.release.notify_waiters();

    assert_eq!(wait_wrun_done(&c, &run.id).await.status, RunStatus::Completed);
    assert_eq!((live_terminations.load(Ordering::SeqCst), terminations.load(Ordering::SeqCst)), (0, 1));
    drop(store);
    worker_task.abort();
}

#[tokio::test(flavor = "multi_thread")]
async fn cloud_world_rejects_path_traversal_sample_id_and_handles_stop_timeout() {
    // 1. Path traversal sample_id is ignored and never writes outside samples/.
    let dir1 = TestDir::new("world-cloud-bad-sample-id");
    let (w1_url, w1, w1_task) = start_fake_worker(FakeWorkerMode::EmitTraversalSample).await;
    let s1 = Arc::new(
        RealStore::open_with_cloud(dir1.to_path_buf(), folo_cloud::providers(), fast_cloud_tuning(20, 300))
            .device("cpu"),
    );
    let c1 = Http::from_store(s1.clone() as Arc<dyn Store>);
    let (conn1, off1) = connect_remote(&c1, "bad-sample-worker", &w1_url, "").await;
    let ds1 = synth_world(&c1, "sample-trav-ds", "arena", json!({ "seed": 19 })).await;
    let r1: WorldRun = c1
        .created("/api/world/runs", cloud_run_body(&ds1.id, "sample-trav-run", &conn1.id, &off1, json!({})))
        .await;
    assert_eq!(wait_wrun_done(&c1, &r1.id).await.status, RunStatus::Completed);
    assert_eq!(w1.bad_sample_png_hits.load(Ordering::SeqCst), 0);
    let r1_dir = dir1.join("world/runs").join(&r1.id);
    assert!(
        !r1_dir.join("evil.png").exists()
            && !dir1.join("world/runs/evil.png").exists()
            && !r1_dir.join("samples").exists()
    );
    drop(s1);
    w1_task.abort();

    // 2. Worker ignoring stop times out to `Failed` with `cloud_instance_lost`.
    let dir2 = TestDir::new("world-cloud-stop-timeout");
    let (w2_url, _w2, w2_task) = start_fake_worker(FakeWorkerMode::IgnoreStop).await;
    let s2 = Arc::new(
        RealStore::open_with_cloud(dir2.to_path_buf(), folo_cloud::providers(), fast_cloud_tuning(20, 180))
            .device("cpu"),
    );
    let c2 = Http::from_store(s2.clone() as Arc<dyn Store>);
    let (conn2, off2) = connect_remote(&c2, "stuck-stop-worker", &w2_url, "").await;
    let ds2 = synth_world(&c2, "stop-timeout-ds", "arena", json!({ "seed": 19 })).await;
    let r2: WorldRun = c2
        .created("/api/world/runs", cloud_run_body(&ds2.id, "stop-timeout-run", &conn2.id, &off2, json!({})))
        .await;
    wait_wrun(&c2, &r2.id, "training phase", |r| {
        r.cloud.as_ref().is_some_and(|cl| cl.phase == CloudPhase::Training)
    })
    .await;
    let _: WorldRun = c2.post_empty(&format!("/api/world/runs/{}/stop", r2.id)).await;
    let done2 = wait_wrun_done(&c2, &r2.id).await;
    assert_eq!((done2.status, done2.error_code.as_deref()), (RunStatus::Failed, Some("cloud_instance_lost")));
    assert!(done2.error.as_deref().is_some_and(|m| m.contains("did not stop in time")));
    drop(s2);
    w2_task.abort();
}
