//! End-to-end HTTP + SSE + interactive rollout session tests for `/api/world/*`
//! covering both `MockStore` and `RealStore` (`TestDir`, CPU, 32x32).

mod cloud_and_knobs;
mod cloud_sse_fallback;
#[path = "../common/mod.rs"]
mod common;
mod latent_and_augment;
mod regressions;

use std::sync::Arc;
use std::time::Duration;

use axum::http::{StatusCode, header};
use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64;
use folo_server::api::*;
use folo_server::{RealStore, Store};
use folo_test_support::TestDir;
use serde_json::json;

use common::{Http, hdr, png_bytes};

#[tokio::test]
async fn mock_world_envs_datasets_runs_models_and_errors() {
    let c = Http::mock_app();

    // 1. Feature advertisement
    let health: Health = c.get("/api/health").await;
    assert!(health.features.iter().any(|f| f == FEATURE_WORLD_MODELS));
    let sys: SystemResponse = c.get("/api/system").await;
    assert!(sys.features.iter().any(|f| f == FEATURE_WORLD_MODELS));

    // 2. Environments
    let envs: WorldEnvList = c.get("/api/world/envs").await;
    let ids: Vec<&str> = envs.envs.iter().map(|e| e.id.as_str()).collect();
    assert_eq!(ids, ["arena", "breakout", "drive"]);
    assert!(
        matches!(envs.envs[0].action_space, WorldActionSpace::Discrete { ref names } if names.len() == 9)
    );
    assert!(matches!(envs.envs[2].action_space, WorldActionSpace::Continuous { dim: 2, .. }));

    // 3. Seeded datasets + synthetic creation + episode browsing + PNG frames
    let list: WorldDatasetList = c.get("/api/world/datasets").await;
    assert_eq!(list.datasets.len(), 3);
    assert!(list.datasets.iter().all(|d| d.stats.is_none()));

    c.err_get("/api/world/datasets/wds_missing", 404, "world_dataset_not_found").await;
    c.err_post(
        "/api/world/datasets",
        json!({ "path": "nonexistent", "format": "future_format" }),
        400,
        "unknown_format",
    )
    .await;
    c.err_post(
        "/api/world/datasets/synthetic",
        json!({ "name": "bad", "env": "nope", "episodes": 2, "steps": 4, "resolution": 32 }),
        404,
        "world_env_not_found",
    )
    .await;
    c.err_post(
        "/api/world/datasets/synthetic",
        json!({ "name": "bad", "env": "arena", "episodes": 0, "steps": 4, "resolution": 32 }),
        400,
        "invalid_body",
    )
    .await;

    let synth: WorldDataset = c
        .created(
            "/api/world/datasets/synthetic",
            json!({
                "name": "mock-arena",
                "env": "arena",
                "episodes": 5,
                "steps": 6,
                "resolution": 32,
                "val_fraction": 0.4,
                "seed": 7
            }),
        )
        .await;
    assert_eq!(synth.episodes, 5);
    assert_eq!(synth.splits.train, 3);
    assert_eq!(synth.splits.val, 2);
    assert!(synth.stats.is_some());

    let detail: WorldDataset = c.get(&format!("/api/world/datasets/{}", synth.id)).await;
    assert_eq!(detail.stats.unwrap().episodes, 5);

    let page: WorldEpisodePage =
        c.get(&format!("/api/world/datasets/{}/episodes?split=val&offset=0&limit=10", synth.id)).await;
    assert_eq!(page.total, 2);
    assert_eq!(page.episodes.len(), 2);
    assert!(page.episodes.iter().all(|e| e.split == Split::Val));

    let ep_id = &page.episodes[0].id;
    let ep: WorldEpisodeDetail = c.get(&format!("/api/world/datasets/{}/episodes/{ep_id}", synth.id)).await;
    assert!(ep.frames >= 2 && ep.actions.len() + 1 == ep.frames as usize);
    assert_eq!(ep.frame_urls.len(), ep.frames as usize);
    c.err_get(
        &format!("/api/world/datasets/{}/episodes/no_such_ep", synth.id),
        404,
        "world_episode_not_found",
    )
    .await;

    let (fh, fbytes) = c.bytes(&ep.frame_urls[0]).await;
    assert!(fbytes.starts_with(b"\x89PNG"));
    assert_eq!(hdr(&fh, header::CONTENT_TYPE), "image/png");
    let etag = hdr(&fh, header::ETAG).to_string();
    assert!(!etag.starts_with("W/"), "expected strong ETag, got {etag}");
    assert!(hdr(&fh, header::CACHE_CONTROL).contains("immutable"));
    c.check_304(&ep.frame_urls[0], &etag, false).await;

    // 4. Training runs + SSE + stop/delete guards
    c.err_post(
        "/api/world/runs",
        json!({ "dataset_id": synth.id, "arch": "folo-world-future" }),
        400,
        "invalid_config",
    )
    .await;
    c.err_post("/api/world/runs", json!({ "dataset_id": synth.id, "solver": "rk4" }), 400, "invalid_config")
        .await;
    c.err_post("/api/world/runs", json!({ "dataset_id": "wds_none" }), 404, "world_dataset_not_found").await;

    let run: WorldRun = c
        .created(
            "/api/world/runs",
            json!({
                "dataset_id": synth.id,
                "name": "mock-train",
                "epochs": 2,
                "batch": 2,
                "imgsz": 32,
                "context_frames": 2,
                "rollout_horizon": 2,
                "denoise_steps": 2,
                "device": "cpu"
            }),
        )
        .await;
    let mut sse = c.sse(&format!("/api/world/runs/{}/events", run.id)).await;
    let events = sse.until_status(Duration::from_secs(10), &["completed", "failed", "stopped"]).await;
    assert_eq!(events.last().unwrap().1["status"], "completed");

    let finished: WorldRun = c.get(&format!("/api/world/runs/{}", run.id)).await;
    assert_eq!(finished.status, RunStatus::Completed);
    assert!(finished.model_id.is_some());

    c.err_post(&format!("/api/world/runs/{}/stop", run.id), json!({}), 409, "world_run_not_active").await;

    let metrics: WorldRunMetrics = c.get(&format!("/api/world/runs/{}/metrics", run.id)).await;
    assert!(!metrics.steps.is_empty() && metrics.epochs.len() == 2);

    let samples: WorldRunSamples = c.get(&format!("/api/world/runs/{}/samples", run.id)).await;
    assert_eq!(samples.epoch, 2);
    assert_eq!(samples.samples.len(), 1);
    let (_, spng) = c.bytes(&samples.samples[0].filmstrip_url).await;
    assert!(spng.starts_with(b"\x89PNG"));

    c.del(&format!("/api/world/runs/{}", run.id)).await;
    c.err_get(&format!("/api/world/runs/{}", run.id), 404, "world_run_not_found").await;

    // Active run conflict + stop
    let long_run: WorldRun =
        c.created("/api/world/runs", json!({ "dataset_id": synth.id, "epochs": 200, "device": "cpu" })).await;
    c.err_del(&format!("/api/world/runs/{}", long_run.id), 409, "world_run_active").await;
    let stopped: WorldRun = c.post_empty(&format!("/api/world/runs/{}/stop", long_run.id)).await;
    assert!(matches!(stopped.status, RunStatus::Stopping | RunStatus::Stopped));
    common::wait_async("mock run stop", Duration::from_secs(5), || async {
        let r: WorldRun = c.get(&format!("/api/world/runs/{}", long_run.id)).await;
        (!r.status.is_active()).then_some(r)
    })
    .await;
    c.del(&format!("/api/world/runs/{}", long_run.id)).await;

    // 5. Models: list, eval, export, weights download, delete
    let models: WorldModelList = c.get("/api/world/models").await;
    assert!(models.models.len() >= 3);
    c.err_get("/api/world/models/wm_missing", 404, "world_model_not_found").await;

    let eval: WorldEvalReport =
        c.post_ok("/api/world/models/wm_arena/eval", json!({ "rollout_horizon": 3 })).await;
    assert_eq!(eval.rollout.len(), 3);
    assert!(eval.psnr_1step.is_some());

    c.err_post("/api/world/models/wm_arena/export", json!({ "format": "onnx" }), 501, "not_implemented")
        .await;
    let exp: WorldExportResult =
        c.post_ok("/api/world/models/wm_arena/export", json!({ "format": "folo-f16" })).await;
    assert_eq!(exp.format, WorldExportFormat::FoloF16);
    assert!(exp.bytes > 0);

    let (wh, wbytes) = c.bytes("/api/world/models/wm_arena/weights").await;
    assert_eq!(hdr(&wh, header::CONTENT_TYPE), "application/octet-stream");
    let (_loaded_model, meta) = folo_world::load_world_weights_from_bytes(wbytes).unwrap();
    assert_eq!(meta.family, folo_world::WORLD_FAMILY);

    c.del(&format!("/api/world/datasets/{}", synth.id)).await;
    c.err_get(&format!("/api/world/datasets/{}", synth.id), 404, "world_dataset_not_found").await;
}

#[tokio::test]
async fn mock_world_interactive_sessions_non_mutating_rollout_and_limit() {
    let c = Http::mock_app();

    // Create discrete arena session via env_seed
    let sess: WorldSession = c
        .created(
            "/api/world/sessions",
            json!({
                "model_id": "wm_arena",
                "init": { "kind": "env_seed", "env": "arena", "seed": 42 },
                "seed": 11,
                "format": "url"
            }),
        )
        .await;
    assert_eq!(sess.step, 0);
    let init_url = sess.frame.url.as_deref().unwrap();
    let (_, init_png) = c.bytes(init_url).await;
    assert!(init_png.starts_with(b"\x89PNG"));

    // Invalid action -> 400 invalid_action
    c.err_post(
        &format!("/api/world/sessions/{}/step", sess.id),
        json!({ "action": 99 }),
        400,
        "invalid_action",
    )
    .await;
    c.err_post(
        &format!("/api/world/sessions/{}/step", sess.id),
        json!({ "action": [0.1, 0.2] }),
        400,
        "invalid_action",
    )
    .await;

    // Step forward twice (steps: 2)
    let st1: WorldStepResponse = c
        .post_ok(
            &format!("/api/world/sessions/{}/step", sess.id),
            json!({ "action": 1, "steps": 2, "format": "base64" }),
        )
        .await;
    assert_eq!(st1.step, 2);
    assert!(st1.frame.png_base64.is_some());
    assert!(st1.reward.is_some());
    assert!(st1.done.is_some());

    // Counterfactual branching rollout: MUST NOT mutate session state!
    let rollout: WorldRolloutResponse = c
        .post_ok(
            &format!("/api/world/sessions/{}/rollout", sess.id),
            json!({
                "branches": [[2, 2], [4, 4]],
                "seed": 123,
                "format": "base64"
            }),
        )
        .await;
    assert_eq!(rollout.start_step, 2);
    assert_eq!(rollout.branches.len(), 2);
    assert_eq!(rollout.branches[0].frames.len(), 2);
    assert_eq!(rollout.branches[1].frames.len(), 2);
    let b0_step1 = rollout.branches[0].frames[0].png_base64.as_ref().unwrap();
    let b1_step1 = rollout.branches[1].frames[0].png_base64.as_ref().unwrap();
    assert_ne!(b0_step1, b1_step1, "different actions must yield different counterfactual frames");

    // Verify session state was NOT mutated by rollout
    let after_rollout: WorldSession = c.get(&format!("/api/world/sessions/{}", sess.id)).await;
    assert_eq!(after_rollout.step, 2);
    // Stepping the live session with action 2 must match branch 0's first frame byte-for-byte!
    let live_step: WorldStepResponse = c
        .post_ok(&format!("/api/world/sessions/{}/step", sess.id), json!({ "action": 2, "format": "base64" }))
        .await;
    assert_eq!(live_step.step, 3);
    assert_eq!(live_step.frame.png_base64.as_deref(), Some(b0_step1.as_str()));

    // Reset with frame_base64
    let b64 = BASE64.encode(png_bytes(5, 64, 64));
    let reset: WorldSession = c
        .post_ok(
            &format!("/api/world/sessions/{}/reset", sess.id),
            json!({ "init": { "kind": "frame_base64", "png_base64": b64 }, "format": "none" }),
        )
        .await;
    assert_eq!(reset.step, 0);
    assert!(reset.frame.url.is_none() && reset.frame.png_base64.is_none());

    // Invalid base64 / invalid PNG bytes -> 400 invalid_body
    c.err_post(
        "/api/world/sessions",
        json!({ "model_id": "wm_arena", "init": { "kind": "frame_base64", "png_base64": "!!!not-b64!!!" } }),
        400,
        "invalid_body",
    )
    .await;
    c.err_post(
        "/api/world/sessions",
        json!({ "model_id": "wm_arena", "init": { "kind": "frame_base64", "png_base64": BASE64.encode(b"not-a-png") } }),
        400,
        "invalid_body",
    )
    .await;

    // Continuous action session (`wm_drive`)
    let drive_sess: WorldSession = c
        .created(
            "/api/world/sessions",
            json!({
                "model_id": "wm_drive",
                "init": { "kind": "env_seed", "env": "drive", "seed": 1 }
            }),
        )
        .await;
    let drive_step: WorldStepResponse = c
        .post_ok(&format!("/api/world/sessions/{}/step", drive_sess.id), json!({ "action": [0.25, 0.8] }))
        .await;
    assert_eq!(drive_step.step, 1);
    c.err_post(
        &format!("/api/world/sessions/{}/step", drive_sess.id),
        json!({ "action": [2.5, 0.0] }),
        400,
        "invalid_action",
    )
    .await;

    // Concurrent session limit (16 max -> 17th fails with 409 world_session_limit)
    let mut extra_ids = vec![sess.id.clone(), drive_sess.id.clone()];
    for i in 2..16 {
        let s: WorldSession = c
            .created(
                "/api/world/sessions",
                json!({
                    "model_id": "wm_arena",
                    "init": { "kind": "env_seed", "env": "arena", "seed": i }
                }),
            )
            .await;
        extra_ids.push(s.id);
    }
    c.err_post(
        "/api/world/sessions",
        json!({ "model_id": "wm_arena", "init": { "kind": "env_seed", "env": "arena", "seed": 999 } }),
        409,
        "world_session_limit",
    )
    .await;

    for id in extra_ids {
        c.del(&format!("/api/world/sessions/{id}")).await;
    }
    c.err_get(&format!("/api/world/sessions/{}", sess.id), 404, "world_session_not_found").await;
}

#[tokio::test]
async fn real_store_world_end_to_end_cpu() {
    let dir = TestDir::new("world-real-e2e");
    let store = Arc::new(RealStore::open(dir.to_path_buf()).device("cpu").tiny_world_scale(true));
    let c = Http::from_store(store.clone() as Arc<dyn Store>);

    // 1. `/api/system` advertises `world_models`
    let sys: SystemResponse = c.get("/api/system").await;
    assert!(sys.features.iter().any(|f| f == FEATURE_WORLD_MODELS));

    // 2. Generate synthetic 32x32 dataset
    let ds: WorldDataset = c
        .created(
            "/api/world/datasets/synthetic",
            json!({
                "name": "tiny-arena",
                "env": "arena",
                "episodes": 3,
                "steps": 5,
                "resolution": 32,
                "val_fraction": 0.34,
                "seed": 17
            }),
        )
        .await;
    assert_eq!(ds.format, WorldDatasetFormat::Packed);
    assert_eq!(ds.episodes, 3);
    assert_eq!(ds.splits.train, 2);
    assert_eq!(ds.splits.val, 1);
    assert!(ds.stats.as_ref().unwrap().frames > 0);

    // List, get, episodes, episode detail, frame PNG + ETag + 304
    let ds_list: WorldDatasetList = c.get("/api/world/datasets").await;
    assert_eq!(ds_list.datasets.len(), 1);
    assert!(ds_list.datasets[0].stats.is_none());

    let ds_got: WorldDataset = c.get(&format!("/api/world/datasets/{}", ds.id)).await;
    assert_eq!(ds_got.stats.unwrap().episodes, 3);

    let eps: WorldEpisodePage = c.get(&format!("/api/world/datasets/{}/episodes", ds.id)).await;
    assert_eq!(eps.total, 3);
    let ep_id = &eps.episodes[0].id;
    let ep: WorldEpisodeDetail = c.get(&format!("/api/world/datasets/{}/episodes/{ep_id}", ds.id)).await;
    assert_eq!(ep.frames, 6);
    assert_eq!(ep.actions.len(), 5);

    let (fh, fbytes) = c.bytes(&ep.frame_urls[0]).await;
    assert!(fbytes.starts_with(b"\x89PNG"));
    let etag = hdr(&fh, header::ETAG).to_string();
    assert!(!etag.starts_with("W/"));
    c.check_304(&ep.frame_urls[0], &etag, false).await;

    // Register existing dataset folder on disk & verify Unknown format rejection
    let reg: WorldDataset = c
        .created(
            "/api/world/datasets",
            json!({ "name": "re-registered", "path": ds.path, "format": "packed" }),
        )
        .await;
    assert_eq!(reg.episodes, 3);
    c.del(&format!("/api/world/datasets/{}", reg.id)).await;
    c.err_post("/api/world/datasets", json!({ "path": ds.path, "format": "bogus" }), 400, "unknown_format")
        .await;

    // 3. Train 1 epoch on CPU (`TinyTest` scale via `tiny_world_scale(true)`) + SSE to `completed`
    let run: WorldRun = c
        .created(
            "/api/world/runs",
            json!({
                "dataset_id": ds.id,
                "name": "e2e-arena",
                "arch": "folo-world-n",
                "epochs": 1,
                "batch": 4,
                "imgsz": 32,
                "context_frames": 2,
                "rollout_horizon": 2,
                "denoise_steps": 1,
                "solver": "euler",
                "device": "cpu",
                "seed": 3,
                "predict_reward": true,
                "predict_done": true
            }),
        )
        .await;
    let mut sse = c.sse(&format!("/api/world/runs/{}/events", run.id)).await;
    let seen = sse.until_status(Duration::from_secs(60), &["completed", "failed", "stopped"]).await;
    let last_status = seen.last().unwrap().1["status"].as_str().unwrap();
    assert_eq!(last_status, "completed", "SSE events: {seen:?}");
    assert!(seen.iter().any(|(n, _)| n == "step"), "expected step event");
    assert!(seen.iter().any(|(n, _)| n == "epoch"), "expected epoch event");
    assert!(seen.iter().any(|(n, _)| n == "sample"), "expected sample event");

    let done_run: WorldRun = c.get(&format!("/api/world/runs/{}", run.id)).await;
    assert_eq!(done_run.status, RunStatus::Completed);
    let model_id = done_run.model_id.expect("completed run must register model_id");

    // Metrics & samples
    let metrics: WorldRunMetrics = c.get(&format!("/api/world/runs/{}/metrics", run.id)).await;
    assert!(!metrics.steps.is_empty() && metrics.epochs.len() == 1);
    let samples: WorldRunSamples = c.get(&format!("/api/world/runs/{}/samples", run.id)).await;
    assert_eq!(samples.epoch, 1);
    assert_eq!(samples.samples.len(), 1);
    let (_, sample_png) = c.bytes(&samples.samples[0].filmstrip_url).await;
    assert!(sample_png.starts_with(b"\x89PNG"));

    // 4. Models: list, get, eval, export (f16 + 501 onnx), weights download, delete exported
    let models: WorldModelList = c.get("/api/world/models").await;
    assert!(models.models.iter().any(|m| m.id == model_id));

    let eval: WorldEvalReport = c
        .post_ok(
            &format!("/api/world/models/{model_id}/eval"),
            json!({ "episodes": 1, "rollout_horizon": 2, "denoise_steps": 1, "seed": 9 }),
        )
        .await;
    assert_eq!(eval.rollout.len(), 2);
    let m_after_eval: WorldModel = c.get(&format!("/api/world/models/{model_id}")).await;
    assert!(m_after_eval.eval.is_some());

    c.err_post(
        &format!("/api/world/models/{model_id}/export"),
        json!({ "format": "onnx" }),
        501,
        "not_implemented",
    )
    .await;
    let exp: WorldExportResult =
        c.post_ok(&format!("/api/world/models/{model_id}/export"), json!({ "format": "folo-f16" })).await;
    assert_eq!(exp.format, WorldExportFormat::FoloF16);
    assert!(std::path::Path::new(&exp.path).is_file());

    let (wh, wbytes) = c.bytes(&format!("/api/world/models/{model_id}/weights")).await;
    assert_eq!(hdr(&wh, header::CONTENT_TYPE), "application/octet-stream");
    let (_m, wmeta) = folo_world::load_world_weights_from_bytes(wbytes).unwrap();
    assert_eq!(wmeta.model.image_size, [32, 32]);

    // Delete standalone exported model
    let models_after_export: WorldModelList = c.get("/api/world/models").await;
    let exported_model = models_after_export.models.iter().find(|m| m.run_id.is_none()).unwrap();
    c.del(&format!("/api/world/models/{}", exported_model.id)).await;
    c.err_get(&format!("/api/world/models/{}", exported_model.id), 404, "world_model_not_found").await;

    // 5. Interactive session: create -> step -> rollout (non-mutating!) -> frames -> reset -> delete
    let sess: WorldSession = c
        .created(
            "/api/world/sessions",
            json!({
                "model_id": model_id,
                "init": { "kind": "dataset_frame", "dataset_id": ds.id, "episode_id": ep_id, "frame": 1 },
                "denoise_steps": 1,
                "seed": 55,
                "format": "url"
            }),
        )
        .await;
    assert_eq!(sess.step, 0);
    let (_, init_frame_bytes) = c.bytes(sess.frame.url.as_deref().unwrap()).await;
    assert!(init_frame_bytes.starts_with(b"\x89PNG"));

    c.err_post(
        &format!("/api/world/sessions/{}/step", sess.id),
        json!({ "action": 999 }),
        400,
        "invalid_action",
    )
    .await;

    let step1: WorldStepResponse = c
        .post_ok(
            &format!("/api/world/sessions/{}/step", sess.id),
            json!({ "action": 1, "steps": 1, "format": "url" }),
        )
        .await;
    assert_eq!(step1.step, 1);
    assert!(step1.reward.is_some());
    assert!(step1.done.is_some());
    let (_, step1_png) = c.bytes(step1.frame.url.as_deref().unwrap()).await;
    assert!(step1_png.starts_with(b"\x89PNG"));

    // Counterfactual rollout MUST NOT mutate live session state
    let rollout: WorldRolloutResponse = c
        .post_ok(
            &format!("/api/world/sessions/{}/rollout", sess.id),
            json!({ "branches": [[2, 3], [4, 5]], "denoise_steps": 1, "format": "base64" }),
        )
        .await;
    assert_eq!(rollout.start_step, 1);
    assert_eq!(rollout.branches.len(), 2);
    assert_eq!(rollout.branches[0].frames.len(), 2);
    let expected_b0_f0 = rollout.branches[0].frames[0].png_base64.clone().unwrap();

    // Confirm state unmutated & exact deterministic match on next live step with action 2
    let after_roll: WorldSession = c.get(&format!("/api/world/sessions/{}", sess.id)).await;
    assert_eq!(after_roll.step, 1);
    let step2: WorldStepResponse = c
        .post_ok(
            &format!("/api/world/sessions/{}/step", sess.id),
            json!({ "action": 2, "denoise_steps": 1, "format": "base64" }),
        )
        .await;
    assert_eq!(step2.step, 2);
    assert_eq!(step2.frame.png_base64.as_deref(), Some(expected_b0_f0.as_str()));

    // Reset with frame_base64, then reset with `init: null` restores original dataset_frame init
    let reset_sess: WorldSession = c
        .post_ok(
            &format!("/api/world/sessions/{}/reset", sess.id),
            json!({
                "init": { "kind": "frame_base64", "png_base64": BASE64.encode(png_bytes(9, 32, 32)) },
                "format": "url"
            }),
        )
        .await;
    assert_eq!(reset_sess.step, 0);
    let (_, reset_png) = c.bytes(reset_sess.frame.url.as_deref().unwrap()).await;
    assert!(reset_png.starts_with(b"\x89PNG"));
    assert_ne!(reset_png, init_frame_bytes);

    let restored_orig: WorldSession =
        c.post_ok(&format!("/api/world/sessions/{}/reset", sess.id), json!({ "format": "url" })).await;
    let (_, restored_png) = c.bytes(restored_orig.frame.url.as_deref().unwrap()).await;
    assert_eq!(restored_png, init_frame_bytes, "reset with init: null must restore original initializer");

    c.del(&format!("/api/world/sessions/{}", sess.id)).await;
    c.err_get(&format!("/api/world/sessions/{}", sess.id), 404, "world_session_not_found").await;
    drop(store);
}

#[tokio::test]
async fn real_store_recovers_stale_world_runs_on_restart() {
    let dir = TestDir::new("world-real-recovery");
    let runs_root = dir.join("world/runs");
    for (id, status) in [("wrun_stale1", "running"), ("wrun_stale2", "queued"), ("wrun_stale3", "stopping")] {
        let rdir = runs_root.join(id);
        std::fs::create_dir_all(&rdir).unwrap();
        let body = json!({
            "run": {
                "id": id,
                "name": id,
                "status": status,
                "config": { "dataset_id": "wds_x" },
                "created": "2026-11-01T00:00:00Z",
                "started": null,
                "finished": null,
                "epoch": 0,
                "epochs": 1,
                "step": 0,
                "steps_per_epoch": 1,
                "eta_s": null,
                "best": null,
                "device": "cpu",
                "model_id": null,
                "error": null
            },
            "dataset_path": ""
        });
        std::fs::write(rdir.join("run.json"), serde_json::to_vec_pretty(&body).unwrap()).unwrap();
    }

    let (c, _store) = Http::real_cpu(&dir);
    let r1: WorldRun = c.get("/api/world/runs/wrun_stale1").await;
    let r2: WorldRun = c.get("/api/world/runs/wrun_stale2").await;
    let r3: WorldRun = c.get("/api/world/runs/wrun_stale3").await;
    assert_eq!((r1.status, r1.error_code.as_deref()), (RunStatus::Failed, Some("interrupted")));
    assert_eq!((r2.status, r2.error_code.as_deref()), (RunStatus::Failed, Some("interrupted")));
    assert_eq!(r3.status, RunStatus::Stopped);

    let (st, _, _) = c.send(common::get_req("/api/world/runs/wrun_stale1/samples/missing.txt")).await;
    assert_eq!(st, StatusCode::NOT_FOUND);
}
