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
                "flip_augment": true,
                "predict_reward": true,
                "predict_done": true
            }),
        )
        .await;
    assert_eq!(run.config.resolved_size(), [40, 24]);
    assert_eq!(run.config.memory_channels, 8);
    assert_eq!(run.config.bptt_steps, 2);
    assert!(run.config.cache_ram && run.config.flip_augment);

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
