//! Integration tests for rectangular WxH world training, recurrent memory + BPTT + RAM cache,
//! mid-run checkpoint Playground sessions (`run_id` + `checkpoint`), and end-to-end cloud GPU
//! world training over a loopback worker server.

use std::sync::{Arc, Once};
use std::time::Duration;

use folo_server::api::*;
use folo_server::cloud::Tuning;
use folo_server::{Options, RealStore, Server, Store, Token};
use folo_test_support::TestDir;
use serde_json::json;

use super::common::{Http, wait_async};

fn no_gpu() {
    static ONCE: Once = Once::new();
    // SAFETY: called at test entry before worker threads probe GPU adapters.
    ONCE.call_once(|| unsafe { std::env::set_var("FOLO_GPU_ADAPTER", "folo-world-tests-no-such-adapter") });
}

#[tokio::test]
async fn world_rich_config_validation_rectangular_memory_ram_cache_and_checkpoint_sessions() {
    let dir = TestDir::new("world-rich-knobs-and-sessions");
    let store = Arc::new(RealStore::open(dir.to_path_buf()).device("cpu").tiny_world_scale(true));
    let c = Http::from_store(store.clone() as Arc<dyn Store>);

    let ds: WorldDataset = c
        .created(
            "/api/world/datasets/synthetic",
            json!({
                "name": "knobs-arena",
                "env": "arena",
                "episodes": 3,
                "steps": 6,
                "resolution": 32,
                "val_fraction": 0.34,
                "seed": 41
            }),
        )
        .await;

    // 1. Validation rejections for new config knobs.
    for bad in [
        json!({ "dataset_id": ds.id, "width": 13, "device": "cpu" }),
        json!({ "dataset_id": ds.id, "height": 4, "device": "cpu" }),
        json!({ "dataset_id": ds.id, "memory_channels": 6, "device": "cpu" }),
        json!({ "dataset_id": ds.id, "bptt_steps": 0, "device": "cpu" }),
        json!({ "dataset_id": ds.id, "self_forcing_prob": 1.5, "device": "cpu" }),
        json!({ "dataset_id": ds.id, "terminal_oversample": 0, "device": "cpu" }),
        json!({ "dataset_id": ds.id, "terminal_oversample": 65, "device": "cpu" }),
        json!({ "dataset_id": ds.id, "vae_id": "wvae_1", "device": "cpu" }),
        json!({ "dataset_id": ds.id, "flip_augment": true, "device": "cpu" }),
        json!({
            "dataset_id": ds.id,
            "device": "cpu",
            "compute": { "connection_id": "cc_1", "offer_id": "cpu" }
        }),
    ] {
        c.err_post("/api/world/runs", bad, 400, "invalid_config").await;
    }

    // Session creation validation errors.
    c.err_post(
        "/api/world/sessions",
        json!({ "init": { "kind": "env_seed", "env": "arena" } }),
        400,
        "invalid_body",
    )
    .await;
    c.err_post(
        "/api/world/sessions",
        json!({ "model_id": "wm_a", "run_id": "wrun_a", "init": { "kind": "env_seed", "env": "arena" } }),
        400,
        "invalid_body",
    )
    .await;
    c.err_post(
        "/api/world/sessions",
        json!({ "model_id": "wm_a", "checkpoint": "best", "init": { "kind": "env_seed", "env": "arena" } }),
        400,
        "invalid_body",
    )
    .await;
    c.err_post(
        "/api/world/sessions",
        json!({ "run_id": "wrun_a", "checkpoint": "epoch1", "init": { "kind": "env_seed", "env": "arena" } }),
        400,
        "invalid_config",
    )
    .await;
    c.err_post(
        "/api/world/sessions",
        json!({ "run_id": "wrun_missing", "init": { "kind": "env_seed", "env": "arena" } }),
        404,
        "world_run_not_found",
    )
    .await;

    // 2. Train rectangular (40x24) recurrent (memory_channels=8, bptt_steps=2) model with RAM cache.
    let run: WorldRun = c
        .created(
            "/api/world/runs",
            json!({
                "dataset_id": ds.id,
                "name": "rect-mem-ram",
                "arch": "folo-world-n",
                "epochs": 2,
                "batch": 4,
                "imgsz": 32,
                "width": 40,
                "height": 24,
                "context_frames": 2,
                "rollout_horizon": 2,
                "denoise_steps": 1,
                "solver": "euler",
                "device": "cpu",
                "seed": 5,
                "memory_channels": 8,
                "bptt_steps": 2,
                "self_forcing_prob": 0.0,
                "terminal_oversample": 2,
                "cache_ram": true,
                "predict_reward": true,
                "predict_done": true
            }),
        )
        .await;
    assert_eq!(run.config.resolved_size(), [40, 24]);
    assert_eq!(run.config.memory_channels, 8);
    assert_eq!(run.config.bptt_steps, 2);
    assert!(run.config.cache_ram && !run.config.flip_augment);

    // Wait until a mid-run checkpoint exists (or run finishes), then open a live checkpoint session.
    let mid_or_done = wait_async("first checkpoint", Duration::from_secs(60), || async {
        let cur: WorldRun = c.get(&format!("/api/world/runs/{}", run.id)).await;
        (cur.has_checkpoint || !cur.status.is_active()).then_some(cur)
    })
    .await;
    assert!(mid_or_done.has_checkpoint, "expected checkpoint on disk: {mid_or_done:?}");

    // Open session directly from run_id (explicit `checkpoint: "last"`).
    let last_sess: WorldSession = c
        .created(
            "/api/world/sessions",
            json!({
                "run_id": run.id,
                "checkpoint": "last",
                "init": { "kind": "env_seed", "env": "arena", "seed": 11 },
                "denoise_steps": 1,
                "format": "base64"
            }),
        )
        .await;
    assert_eq!((last_sess.width, last_sess.height, last_sess.resolution), (Some(40), Some(24), 40));
    assert_eq!((last_sess.memory_channels, last_sess.latent_space), (8, false));
    assert_eq!((last_sess.frame.width, last_sess.frame.height), (40, 24));

    let stepped: WorldStepResponse = c
        .post_ok(
            &format!("/api/world/sessions/{}/step", last_sess.id),
            json!({ "action": 1, "steps": 1, "denoise_steps": 1, "format": "base64" }),
        )
        .await;
    assert_eq!((stepped.step, stepped.frame.width, stepped.frame.height), (1, 40, 24));
    assert!(stepped.frame.png_base64.is_some());
    c.del(&format!("/api/world/sessions/{}", last_sess.id)).await;

    // Wait for completion and verify model metadata & default (`best`) checkpoint session.
    let done = wait_async("run completed", Duration::from_secs(60), || async {
        let cur: WorldRun = c.get(&format!("/api/world/runs/{}", run.id)).await;
        (!cur.status.is_active()).then_some(cur)
    })
    .await;
    assert_eq!(done.status, RunStatus::Completed, "error: {:?}", done.error);
    assert!(done.has_checkpoint && done.has_best);
    let model_id = done.model_id.expect("completed run must have model_id");
    let model: WorldModel = c.get(&format!("/api/world/models/{model_id}")).await;
    assert_eq!((model.width, model.height, model.imgsz), (Some(40), Some(24), 40));
    assert_eq!((model.memory_channels, model.latent_space), (8, false));

    let best_sess: WorldSession = c
        .created(
            "/api/world/sessions",
            json!({
                "run_id": run.id,
                "init": { "kind": "env_seed", "env": "arena", "seed": 12 },
                "denoise_steps": 1,
                "format": "none"
            }),
        )
        .await;
    assert_eq!(
        (best_sess.model_id.as_str(), best_sess.width, best_sess.height),
        (model_id.as_str(), Some(40), Some(24))
    );
    c.del(&format!("/api/world/sessions/{}", best_sess.id)).await;

    // Deleting the model weights causes `run_id` checkpoint session to return 404 world_model_not_found.
    c.del(&format!("/api/world/models/{model_id}")).await;
    c.err_post(
        "/api/world/sessions",
        json!({
            "run_id": run.id,
            "checkpoint": "best",
            "init": { "kind": "env_seed", "env": "arena", "seed": 1 }
        }),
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

    // 1. Start loopback remote worker server (`RealStore` on CPU with `TinyTest` scale).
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

    // 2. Start local control-plane server with fast cloud timings.
    let tuning = Tuning {
        poll: Duration::from_millis(20),
        poll_max: Duration::from_millis(100),
        boot_timeout: Duration::from_secs(30),
        remote_boot_timeout: Duration::from_secs(10),
        lost_grace: Duration::from_millis(400),
        release_wait: Duration::from_millis(500),
        require_gpu: false,
        ..Tuning::default()
    };
    let control_store = Arc::new(
        RealStore::open_with_cloud(dir.join("home"), folo_cloud::providers(), tuning)
            .device("cpu")
            .tiny_world_scale(true),
    );
    let c = Http::from_store(control_store.clone() as Arc<dyn Store>);

    // Connect control plane to the remote loopback worker.
    let conn: CloudConnection = c
        .created(
            "/api/cloud/connections",
            json!({
                "provider": "remote",
                "name": "loopback-world-gpu",
                "values": {
                    "url": worker_url,
                    "token": token_str
                }
            }),
        )
        .await;
    let offers: CloudOfferList = c.get(&format!("/api/cloud/connections/{}/offers", conn.id)).await;
    assert!(!offers.offers.is_empty());
    let offer_id = offers.offers[0].id.clone();

    // Create a local world dataset on the control plane.
    let ds: WorldDataset = c
        .created(
            "/api/world/datasets/synthetic",
            json!({
                "name": "cloud-arena",
                "env": "arena",
                "episodes": 3,
                "steps": 5,
                "resolution": 32,
                "val_fraction": 0.34,
                "seed": 77
            }),
        )
        .await;

    // 3. Launch cloud world training run (`compute` set).
    let run: WorldRun = c
        .created(
            "/api/world/runs",
            json!({
                "dataset_id": ds.id,
                "name": "cloud-world-e2e",
                "arch": "folo-world-n",
                "epochs": 1,
                "batch": 4,
                "width": 32,
                "height": 24,
                "context_frames": 2,
                "rollout_horizon": 2,
                "denoise_steps": 1,
                "solver": "euler",
                "memory_channels": 8,
                "seed": 9,
                "compute": { "connection_id": conn.id, "offer_id": offer_id }
            }),
        )
        .await;
    assert!(run.cloud.is_some());
    assert_eq!(run.queue_position, None);

    // Subscribe to SSE and wait for terminal status.
    let mut sse = c.sse(&format!("/api/world/runs/{}/events", run.id)).await;
    let events = sse.until_status(Duration::from_secs(60), &["completed", "failed", "stopped"]).await;
    assert_eq!(events.last().unwrap().1["status"].as_str(), Some("completed"), "SSE events: {events:?}");
    assert!(events.iter().any(|(n, _)| n == "cloud"), "expected cloud phase SSE events: {events:?}");
    assert!(events.iter().any(|(n, _)| n == "step"), "expected mirrored step SSE events");
    assert!(events.iter().any(|(n, _)| n == "epoch"), "expected mirrored epoch SSE events");

    // 4. Verify run state, mirrored metrics, collected weights, and locally playable model!
    let done: WorldRun = c.get(&format!("/api/world/runs/{}", run.id)).await;
    assert_eq!(done.status, RunStatus::Completed, "error: {:?}", done.error);
    assert!(done.has_checkpoint && done.has_best);
    let cloud_info = done.cloud.as_ref().expect("cloud run info");
    assert_eq!(cloud_info.phase, CloudPhase::Released);
    assert!(cloud_info.synced.is_some(), "expected synced timestamp after collecting weights");

    let metrics: WorldRunMetrics = c.get(&format!("/api/world/runs/{}/metrics", run.id)).await;
    assert!(!metrics.steps.is_empty() && metrics.epochs.len() == 1);

    let weights_dir = dir.join("home").join("world").join("runs").join(&run.id).join("weights");
    assert!(weights_dir.join("best.folo").is_file(), "best.folo must be collected locally");
    assert!(weights_dir.join("last.folo").is_file(), "last.folo must be collected locally");

    let model_id = done.model_id.expect("cloud world run must register local model_id");
    let model: WorldModel = c.get(&format!("/api/world/models/{model_id}")).await;
    assert_eq!((model.width, model.height, model.memory_channels), (Some(32), Some(24), 8));

    // Open and step a local interactive session backed by the weights trained on the remote worker!
    let sess: WorldSession = c
        .created(
            "/api/world/sessions",
            json!({
                "model_id": model_id,
                "init": { "kind": "env_seed", "env": "arena", "seed": 3 },
                "denoise_steps": 1,
                "format": "base64"
            }),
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

    // Worker received the uploaded world dataset and ran 1 world training run.
    let worker_ds = worker_store.worlds().unwrap().list_datasets().unwrap();
    let worker_runs = worker_store.worlds().unwrap().list_runs().unwrap();
    assert_eq!(worker_ds.len(), 1);
    assert_eq!(worker_runs.len(), 1);
    assert!(worker_runs[0].config.compute.is_none());

    // 5. A second cloud run with the unchanged dataset reuses the worker's dataset via fingerprint dedup.
    let run2: WorldRun = c
        .created(
            "/api/world/runs",
            json!({
                "dataset_id": ds.id,
                "name": "cloud-world-dedup",
                "epochs": 1,
                "batch": 4,
                "imgsz": 32,
                "context_frames": 2,
                "rollout_horizon": 2,
                "denoise_steps": 1,
                "compute": { "connection_id": conn.id, "offer_id": offers.offers[0].id }
            }),
        )
        .await;
    let done2 = wait_async("second cloud run completed", Duration::from_secs(60), || async {
        let cur: WorldRun = c.get(&format!("/api/world/runs/{}", run2.id)).await;
        (!cur.status.is_active()).then_some(cur)
    })
    .await;
    assert_eq!(done2.status, RunStatus::Completed, "error: {:?}", done2.error);
    assert_eq!(
        worker_store.worlds().unwrap().list_datasets().unwrap().len(),
        1,
        "unchanged world dataset must be deduplicated by fingerprint on the worker"
    );
    assert_eq!(worker_store.worlds().unwrap().list_runs().unwrap().len(), 2);

    // Ensure connection can now be disconnected cleanly (no active world runs left).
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
    status: std::sync::Mutex<RunStatus>,
    release: tokio::sync::Notify,
    bad_sample_png_hits: std::sync::atomic::AtomicUsize,
}

impl FakeWorkerState {
    fn new(mode: FakeWorkerMode) -> Arc<Self> {
        Arc::new(Self {
            mode,
            status: std::sync::Mutex::new(RunStatus::Running),
            release: tokio::sync::Notify::new(),
            bad_sample_png_hits: std::sync::atomic::AtomicUsize::new(0),
        })
    }

    fn world_run(&self) -> WorldRun {
        let status = *self.status.lock().unwrap();
        let config: WorldTrainConfig =
            serde_json::from_value(json!({ "dataset_id": "wds_remote1" })).unwrap();
        WorldRun {
            id: "wrun_remote1".into(),
            name: "remote".into(),
            status,
            config,
            created: "2026-11-01T00:00:00Z".into(),
            started: Some("2026-11-01T00:00:01Z".into()),
            finished: (!status.is_active()).then(|| "2026-11-01T00:00:02Z".into()),
            epoch: 1,
            epochs: 1,
            step: 1,
            steps_per_epoch: 1,
            eta_s: None,
            best: None,
            device: "cpu".into(),
            model_id: None,
            error: None,
            error_code: None,
            queue_position: None,
            dataset_name: Some("ds".into()),
            cloud: None,
            has_checkpoint: false,
            has_best: false,
        }
    }
}

async fn start_fake_worker(
    mode: FakeWorkerMode,
) -> (String, Arc<FakeWorkerState>, tokio::task::JoinHandle<()>) {
    use axum::extract::{Path, State};
    use axum::http::StatusCode;
    use axum::response::IntoResponse;
    use axum::response::sse::Sse;
    use axum::routing::{get, post};
    use axum::{Json, Router};
    use std::sync::atomic::Ordering;

    let st = FakeWorkerState::new(mode);
    let app =
        Router::new()
            .route(
                "/api/health",
                get(|| async {
                    Json(json!({
                        "status": "ok",
                        "version": env!("CARGO_PKG_VERSION"),
                        "mock": false,
                        "features": ["uploads", "run_cursors", "run_checkpoint", "world_models"]
                    }))
                }),
            )
            .route(
                "/api/system",
                get(|| async {
                    Json(json!({
                        "cpu": { "name": "fake", "threads": 2, "util": 0.0 },
                        "memory": { "used_bytes": 0, "total_bytes": 1024 },
                        "gpus": [],
                        "features": ["uploads", "run_cursors", "run_checkpoint", "world_models"],
                        "capabilities": {
                            "device": "cpu",
                            "shader_f16": false,
                            "tensor_cores": { "available": false, "enabled": false },
                            "amp": { "available": false, "reason": "cpu" }
                        }
                    }))
                }),
            )
            .route(
                "/api/uploads",
                post(|| async {
                    (
                        StatusCode::OK,
                        Json(json!({
                            "existing": {
                                "world_dataset": {
                                    "id": "wds_remote1",
                                    "name": "remote-ds",
                                    "path": "/tmp/remote-ds",
                                    "format": "packed",
                                    "env": "arena",
                                    "resolution": 32,
                                    "fps": 10.0,
                                    "action_space": { "kind": "discrete", "names": ["noop"] },
                                    "episodes": 3,
                                    "frames": 18,
                                    "splits": { "train": 2, "val": 1, "test": 0 },
                                    "has_rewards": true,
                                    "has_dones": true,
                                    "created": "2026-11-01T00:00:00Z"
                                }
                            }
                        })),
                    )
                }),
            )
            .route(
                "/api/world/runs",
                get(|| async { Json(json!({ "runs": [] })) }).post(
                    |State(s): State<Arc<FakeWorkerState>>| async move {
                        (StatusCode::CREATED, Json(s.world_run()))
                    },
                ),
            )
            .route(
                "/api/world/runs/{id}",
                get(|State(s): State<Arc<FakeWorkerState>>| async move { Json(s.world_run()) }),
            )
            .route(
                "/api/world/runs/{id}/stop",
                post(|State(s): State<Arc<FakeWorkerState>>| async move {
                    if matches!(s.mode, FakeWorkerMode::IgnoreStop) {
                        *s.status.lock().unwrap() = RunStatus::Stopping;
                    }
                    Json(s.world_run())
                }),
            )
            .route(
                "/api/world/runs/{id}/metrics",
                get(|| async { Json(json!({ "steps": [], "epochs": [] })) }),
            )
            .route(
                "/api/world/runs/{id}/samples",
                get(|State(s): State<Arc<FakeWorkerState>>| async move {
                    if matches!(s.mode, FakeWorkerMode::EmitTraversalSample) {
                        Json(json!({
                            "epoch": 1,
                            "samples": [{
                                "epoch": 1,
                                "sample_id": "../evil",
                                "episode_id": "ep0",
                                "start_frame": 0,
                                "horizon": 1,
                                "psnr_per_step": [],
                                "filmstrip_url": "/api/world/runs/wrun_remote1/samples/..%2Fevil.png"
                            }]
                        }))
                        .into_response()
                    } else {
                        (
                            StatusCode::NOT_FOUND,
                            Json(json!({ "error": { "code": "epoch_not_available", "message": "none" } })),
                        )
                            .into_response()
                    }
                }),
            )
            .route(
                "/api/world/runs/{id}/samples/{sample_png}",
                get(
                    |State(s): State<Arc<FakeWorkerState>>, Path((_, _)): Path<(String, String)>| async move {
                        s.bad_sample_png_hits.fetch_add(1, Ordering::SeqCst);
                        (StatusCode::OK, b"\x89PNG".to_vec())
                    },
                ),
            )
            .route(
                "/api/world/runs/{id}/events",
                get(|State(s): State<Arc<FakeWorkerState>>| async move {
                    let stream = async_stream_events(s);
                    Sse::new(stream)
                }),
            )
            .route(
                "/api/world/models/{id}/weights",
                get(|| async {
                    (
                        StatusCode::NOT_FOUND,
                        Json(json!({ "error": { "code": "world_model_not_found", "message": "none" } })),
                    )
                }),
            )
            .with_state(st.clone());

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let task = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    (url, st, task)
}

fn async_stream_events(
    s: Arc<FakeWorkerState>,
) -> impl futures_util::Stream<Item = Result<axum::response::sse::Event, std::convert::Infallible>> {
    use axum::response::sse::Event;
    futures_util::stream::unfold((s, 0u8), |(s, stage)| async move {
        match (s.mode, stage) {
            (FakeWorkerMode::HoldUntilNotified, 0) => {
                let ev = Event::default().event("status").data(r#"{"status":"running","error":null}"#);
                Some((Ok(ev), (s, 1)))
            }
            (FakeWorkerMode::HoldUntilNotified, 1) => {
                if s.status.lock().unwrap().is_active() {
                    s.release.notified().await;
                }
                let ev = Event::default().event("status").data(r#"{"status":"completed","error":null}"#);
                Some((Ok(ev), (s, 2)))
            }
            (FakeWorkerMode::EmitTraversalSample, 0) => {
                let ev = Event::default().event("sample").data(
                    r#"{"epoch":1,"sample_id":"../evil","episode_id":"ep0","start_frame":0,"horizon":1,"psnr_per_step":[],"filmstrip_url":""}"#,
                );
                Some((Ok(ev), (s, 1)))
            }
            (FakeWorkerMode::EmitTraversalSample, 1) => {
                *s.status.lock().unwrap() = RunStatus::Completed;
                let ev = Event::default().event("status").data(r#"{"status":"completed","error":null}"#);
                Some((Ok(ev), (s, 2)))
            }
            (FakeWorkerMode::IgnoreStop, 0) => {
                let ev = Event::default().event("status").data(r#"{"status":"running","error":null}"#);
                Some((Ok(ev), (s, 1)))
            }
            (FakeWorkerMode::IgnoreStop, 1) => {
                // Keep stream open until client window times out; never emit a terminal status.
                tokio::time::sleep(Duration::from_secs(10)).await;
                None
            }
            _ => None,
        }
    })
}

struct FakeProvisioningProvider {
    worker_url: String,
    terminations: Arc<std::sync::atomic::AtomicUsize>,
    live_terminations: Arc<std::sync::atomic::AtomicUsize>,
    live_flag: Arc<std::sync::atomic::AtomicBool>,
}

impl folo_cloud::Provider for FakeProvisioningProvider {
    fn info(&self) -> CloudProvider {
        CloudProvider {
            id: "fakeprov".into(),
            name: "FakeProv".into(),
            about: "test provisioning provider".into(),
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
        Ok(folo_cloud::Account::default())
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
        Ok(folo_cloud::InstanceState::Running { url: self.worker_url.clone() })
    }
    fn find(&self, _: &folo_cloud::Values, _: &str) -> folo_cloud::Result<Vec<String>> {
        Ok(vec!["pod-world-1".into()])
    }
    fn terminate(&self, _: &folo_cloud::Values, _: &str) -> folo_cloud::Result<()> {
        use std::sync::atomic::Ordering;
        self.terminations.fetch_add(1, Ordering::SeqCst);
        if self.live_flag.load(Ordering::SeqCst) {
            self.live_terminations.fetch_add(1, Ordering::SeqCst);
        }
        Ok(())
    }
}

async fn make_tiny_world_dataset(c: &Http, name: &str) -> WorldDataset {
    c.created(
        "/api/world/datasets/synthetic",
        json!({
            "name": name,
            "env": "arena",
            "episodes": 3,
            "steps": 5,
            "resolution": 32,
            "val_fraction": 0.34,
            "seed": 19
        }),
    )
    .await
}

#[tokio::test(flavor = "multi_thread")]
async fn cloud_reaper_preserves_locked_live_provisioned_world_run() {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    let dir = TestDir::new("world-cloud-reaper-lock");
    let (worker_url, worker, worker_task) = start_fake_worker(FakeWorkerMode::HoldUntilNotified).await;
    let terminations = Arc::new(AtomicUsize::new(0));
    let live_terminations = Arc::new(AtomicUsize::new(0));
    let live_flag = Arc::new(AtomicBool::new(true));
    let prov = Arc::new(FakeProvisioningProvider {
        worker_url,
        terminations: terminations.clone(),
        live_terminations: live_terminations.clone(),
        live_flag: live_flag.clone(),
    });
    let tuning = Tuning {
        poll: Duration::from_millis(20),
        poll_max: Duration::from_millis(80),
        reaper_every: Duration::from_millis(20),
        boot_timeout: Duration::from_secs(10),
        lost_grace: Duration::from_millis(300),
        release_wait: Duration::from_millis(300),
        require_gpu: false,
        ..Tuning::default()
    };
    let store = Arc::new(RealStore::open_with_cloud(dir.to_path_buf(), vec![prov], tuning).device("cpu"));
    let c = Http::from_store(store.clone() as Arc<dyn Store>);

    let conn: CloudConnection = c
        .created(
            "/api/cloud/connections",
            json!({ "provider": "fakeprov", "name": "fp", "values": { "api_key": "key-0123456789" } }),
        )
        .await;
    let ds = make_tiny_world_dataset(&c, "reaper-ds").await;
    let run: WorldRun = c
        .created(
            "/api/world/runs",
            json!({
                "dataset_id": ds.id,
                "name": "reaper-world-run",
                "epochs": 1,
                "batch": 2,
                "imgsz": 32,
                "context_frames": 2,
                "rollout_horizon": 2,
                "denoise_steps": 1,
                "compute": { "connection_id": conn.id, "offer_id": "fake-gpu" }
            }),
        )
        .await;

    // Wait until the worker run is active, then let several fast reaper sweeps run.
    let _ = wait_async("world run training phase", Duration::from_secs(10), || async {
        let cur: WorldRun = c.get(&format!("/api/world/runs/{}", run.id)).await;
        (cur.cloud.as_ref().is_some_and(|cl| cl.phase == CloudPhase::Training)).then_some(cur)
    })
    .await;
    tokio::time::sleep(Duration::from_millis(140)).await;
    assert_eq!(
        live_terminations.load(Ordering::SeqCst),
        0,
        "reaper must NOT terminate a locked live provisioned world run"
    );

    // Release the worker to finish cleanly and verify normal instance release occurs once.
    live_flag.store(false, Ordering::SeqCst);
    *worker.status.lock().unwrap() = RunStatus::Completed;
    worker.release.notify_waiters();

    let done = wait_async("reaper world run done", Duration::from_secs(10), || async {
        let cur: WorldRun = c.get(&format!("/api/world/runs/{}", run.id)).await;
        (!cur.status.is_active()).then_some(cur)
    })
    .await;
    assert_eq!(done.status, RunStatus::Completed, "error: {:?}", done.error);
    assert_eq!(live_terminations.load(Ordering::SeqCst), 0);
    assert_eq!(terminations.load(Ordering::SeqCst), 1);

    drop(store);
    worker_task.abort();
}

#[tokio::test(flavor = "multi_thread")]
async fn cloud_world_rejects_path_traversal_sample_id() {
    use std::sync::atomic::Ordering;

    let dir = TestDir::new("world-cloud-bad-sample-id");
    let (worker_url, worker, worker_task) = start_fake_worker(FakeWorkerMode::EmitTraversalSample).await;
    let tuning = Tuning {
        poll: Duration::from_millis(20),
        poll_max: Duration::from_millis(80),
        remote_boot_timeout: Duration::from_secs(10),
        lost_grace: Duration::from_millis(300),
        require_gpu: false,
        ..Tuning::default()
    };
    let store = Arc::new(
        RealStore::open_with_cloud(dir.to_path_buf(), folo_cloud::providers(), tuning).device("cpu"),
    );
    let c = Http::from_store(store.clone() as Arc<dyn Store>);

    let conn: CloudConnection = c
        .created(
            "/api/cloud/connections",
            json!({ "provider": "remote", "name": "bad-sample-worker", "values": { "url": worker_url } }),
        )
        .await;
    let offers: CloudOfferList = c.get(&format!("/api/cloud/connections/{}/offers", conn.id)).await;
    let ds = make_tiny_world_dataset(&c, "sample-trav-ds").await;
    let run: WorldRun = c
        .created(
            "/api/world/runs",
            json!({
                "dataset_id": ds.id,
                "name": "sample-trav-run",
                "epochs": 1,
                "batch": 2,
                "imgsz": 32,
                "context_frames": 2,
                "rollout_horizon": 2,
                "denoise_steps": 1,
                "compute": { "connection_id": conn.id, "offer_id": offers.offers[0].id }
            }),
        )
        .await;

    let done = wait_async("sample traversal run done", Duration::from_secs(10), || async {
        let cur: WorldRun = c.get(&format!("/api/world/runs/{}", run.id)).await;
        (!cur.status.is_active()).then_some(cur)
    })
    .await;
    assert_eq!(done.status, RunStatus::Completed, "error: {:?}", done.error);
    assert_eq!(
        worker.bad_sample_png_hits.load(Ordering::SeqCst),
        0,
        "controller must never fetch PNG for invalid sample_id"
    );
    let run_dir = dir.join("world").join("runs").join(&run.id);
    assert!(!run_dir.join("evil.png").exists(), "path traversal wrote outside samples/");
    assert!(!dir.join("world").join("runs").join("evil.png").exists());
    assert!(!run_dir.join("samples").exists());

    drop(store);
    worker_task.abort();
}

#[tokio::test(flavor = "multi_thread")]
async fn cloud_world_stop_timeout_with_non_terminal_worker_ends_failed() {
    let dir = TestDir::new("world-cloud-stop-timeout");
    let (worker_url, _worker, worker_task) = start_fake_worker(FakeWorkerMode::IgnoreStop).await;
    let tuning = Tuning {
        poll: Duration::from_millis(20),
        poll_max: Duration::from_millis(60),
        remote_boot_timeout: Duration::from_secs(10),
        lost_grace: Duration::from_millis(180),
        require_gpu: false,
        ..Tuning::default()
    };
    let store = Arc::new(
        RealStore::open_with_cloud(dir.to_path_buf(), folo_cloud::providers(), tuning).device("cpu"),
    );
    let c = Http::from_store(store.clone() as Arc<dyn Store>);

    let conn: CloudConnection = c
        .created(
            "/api/cloud/connections",
            json!({ "provider": "remote", "name": "stuck-stop-worker", "values": { "url": worker_url } }),
        )
        .await;
    let offers: CloudOfferList = c.get(&format!("/api/cloud/connections/{}/offers", conn.id)).await;
    let ds = make_tiny_world_dataset(&c, "stop-timeout-ds").await;
    let run: WorldRun = c
        .created(
            "/api/world/runs",
            json!({
                "dataset_id": ds.id,
                "name": "stop-timeout-run",
                "epochs": 1,
                "batch": 2,
                "imgsz": 32,
                "context_frames": 2,
                "rollout_horizon": 2,
                "denoise_steps": 1,
                "compute": { "connection_id": conn.id, "offer_id": offers.offers[0].id }
            }),
        )
        .await;

    let _ = wait_async("stuck worker training phase", Duration::from_secs(10), || async {
        let cur: WorldRun = c.get(&format!("/api/world/runs/{}", run.id)).await;
        (cur.cloud.as_ref().is_some_and(|cl| cl.phase == CloudPhase::Training)).then_some(cur)
    })
    .await;

    let _: WorldRun = c.post_empty(&format!("/api/world/runs/{}/stop", run.id)).await;
    let done = wait_async("stop timeout terminal outcome", Duration::from_secs(10), || async {
        let cur: WorldRun = c.get(&format!("/api/world/runs/{}", run.id)).await;
        (!cur.status.is_active()).then_some(cur)
    })
    .await;
    assert_eq!(done.status, RunStatus::Failed, "run must not remain wedged active: {done:?}");
    assert_eq!(done.error_code.as_deref(), Some("cloud_instance_lost"));
    assert!(done.error.as_deref().is_some_and(|m| m.contains("did not stop in time")));

    drop(store);
    worker_task.abort();
}

#[tokio::test]
async fn deleting_world_model_last_preserves_best_and_run_model_id() {
    let dir = TestDir::new("world-delete-last-keeps-best");
    let store = Arc::new(RealStore::open(dir.to_path_buf()).device("cpu").tiny_world_scale(true));
    let c = Http::from_store(store.clone() as Arc<dyn Store>);

    let ds = make_tiny_world_dataset(&c, "del-last-ds").await;
    let run: WorldRun = c
        .created(
            "/api/world/runs",
            json!({
                "dataset_id": ds.id,
                "name": "del-last-run",
                "epochs": 1,
                "batch": 4,
                "imgsz": 32,
                "context_frames": 2,
                "rollout_horizon": 2,
                "denoise_steps": 1,
                "device": "cpu",
                "seed": 7
            }),
        )
        .await;
    let done = wait_async("del-last run done", Duration::from_secs(60), || async {
        let cur: WorldRun = c.get(&format!("/api/world/runs/{}", run.id)).await;
        (!cur.status.is_active()).then_some(cur)
    })
    .await;
    assert_eq!(done.status, RunStatus::Completed, "error: {:?}", done.error);
    let best_id = done.model_id.expect("completed run must have model_id");
    let last_id = format!("{best_id}-last");
    let wdir = dir.join("world").join("runs").join(&run.id).join("weights");
    assert!(wdir.join("best.folo").is_file() && wdir.join("last.folo").is_file());

    // Deleting `-last` while `best.folo` exists removes ONLY `last.folo` and preserves `best.folo` & `run.model_id`.
    let _: WorldModel = c.get(&format!("/api/world/models/{last_id}")).await;
    c.del(&format!("/api/world/models/{last_id}")).await;
    assert!(!wdir.join("last.folo").exists());
    assert!(wdir.join("best.folo").is_file());
    c.err_get(&format!("/api/world/models/{last_id}"), 404, "world_model_not_found").await;
    let _: WorldModel = c.get(&format!("/api/world/models/{best_id}")).await;
    let after_last_del: WorldRun = c.get(&format!("/api/world/runs/{}", run.id)).await;
    assert_eq!(after_last_del.model_id.as_deref(), Some(best_id.as_str()));
    assert!(after_last_del.has_best && after_last_del.has_checkpoint);

    // Deleting the primary model removes `best.folo` and clears `run.model_id`.
    c.del(&format!("/api/world/models/{best_id}")).await;
    assert!(!wdir.join("best.folo").exists());
    c.err_get(&format!("/api/world/models/{best_id}"), 404, "world_model_not_found").await;
    let after_best_del: WorldRun = c.get(&format!("/api/world/runs/{}", run.id)).await;
    assert_eq!(after_best_del.model_id, None);
    assert!(!after_best_del.has_best && !after_best_del.has_checkpoint);

    drop(store);
}
