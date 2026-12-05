//! Integration tests for horizontal-flip sequence augmentation (`flip_augment`),
//! standalone `WorldVae` registration (`POST /api/world/models`), latent-space `WorldTrainer`
//! execution (`vae_id`), latent evaluation, and latent interactive Playground sessions
//! (both completed `model_id` and mid-run `run_id` + `checkpoint`).

use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use axum::http::header;
use folo_core::rng::Rng;
use folo_data::Image;
use folo_data::world::{
    ActionSpace, FrameCodec, WORLD_FORMAT_VERSION, WorldManifest, WorldSplits, WorldStorage,
};
use folo_server::api::*;
use folo_server::{MockStore, RealStore, Store};
use folo_test_support::TestDir;
use folo_world::{
    OdeSolver, WorldActionConfig, WorldModelConfig, WorldScale, WorldVae, WorldVaeConfig, WorldVaeMeta,
    WorldWeightsMeta, load_world_vae_from_bytes, save_world_vae,
};
use serde_json::json;

use super::common::{Http, hdr, wait_async};

/// Writes a minimal valid `frames`-layout world dataset on disk with a custom action space.
fn write_custom_frames_dataset(root: &Path, action_space: &ActionSpace) {
    let ep_dir = root.join("train").join("ep0000");
    let frames_dir = ep_dir.join("frames");
    std::fs::create_dir_all(&frames_dir).unwrap();
    for f in 0..4u32 {
        let img = Image::new(32, 32, [20 + (f as u8) * 30, 40, 80]);
        let png = folo_data::encode(&img, folo_data::ImageFormat::Png).unwrap();
        std::fs::write(frames_dir.join(format!("{f:06}.png")), png).unwrap();
    }
    let steps = "{\"action\":0}\n{\"action\":1}\n{\"action\":2}\n";
    std::fs::write(ep_dir.join("steps.jsonl"), steps).unwrap();
    let manifest = WorldManifest {
        format_version: WORLD_FORMAT_VERSION,
        storage: WorldStorage::Frames,
        codec: FrameCodec::Png,
        fps: 15.0,
        resolution: [32, 32],
        environment: None,
        seed: None,
        action_space: action_space.clone(),
        has_rewards: false,
        has_dones: false,
        splits: WorldSplits { train: vec!["train".into()], val: Vec::new(), test: Vec::new() },
    };
    manifest.write_to(&root.join("world.yaml")).unwrap();
}

#[tokio::test]
async fn world_flip_augment_succeeds_on_arena_and_drive_and_rejects_uninferable_action_space() {
    let dir = TestDir::new("world-flip-augment");
    let store = Arc::new(RealStore::open(dir.to_path_buf()).device("cpu").tiny_world_scale(true));
    let c = Http::from_store(store.clone() as Arc<dyn Store>);

    // 1. Discrete `arena` dataset -> flip_augment succeeds cleanly with cache_ram.
    let arena_ds: WorldDataset = c
        .created(
            "/api/world/datasets/synthetic",
            json!({
                "name": "flip-arena",
                "env": "arena",
                "episodes": 3,
                "steps": 5,
                "resolution": 32,
                "val_fraction": 0.34,
                "seed": 7
            }),
        )
        .await;
    let arena_run: WorldRun = c
        .created(
            "/api/world/runs",
            json!({
                "dataset_id": arena_ds.id,
                "name": "flip-arena-run",
                "epochs": 1,
                "batch": 4,
                "imgsz": 32,
                "context_frames": 2,
                "rollout_horizon": 2,
                "denoise_steps": 1,
                "device": "cpu",
                "cache_ram": true,
                "flip_augment": true
            }),
        )
        .await;
    assert!(arena_run.config.flip_augment && arena_run.config.cache_ram);
    let arena_done = wait_async("arena flip run", Duration::from_secs(60), || async {
        let r: WorldRun = c.get(&format!("/api/world/runs/{}", arena_run.id)).await;
        (!r.status.is_active()).then_some(r)
    })
    .await;
    assert_eq!(arena_done.status, RunStatus::Completed, "arena flip run failed: {:?}", arena_done.error);
    assert!(arena_done.model_id.is_some());

    // 2. Continuous `drive` dataset -> flip_augment succeeds cleanly.
    let drive_ds: WorldDataset = c
        .created(
            "/api/world/datasets/synthetic",
            json!({
                "name": "flip-drive",
                "env": "drive",
                "episodes": 3,
                "steps": 5,
                "resolution": 32,
                "val_fraction": 0.34,
                "seed": 11
            }),
        )
        .await;
    let drive_run: WorldRun = c
        .created(
            "/api/world/runs",
            json!({
                "dataset_id": drive_ds.id,
                "name": "flip-drive-run",
                "epochs": 1,
                "batch": 4,
                "imgsz": 32,
                "context_frames": 2,
                "rollout_horizon": 2,
                "denoise_steps": 1,
                "device": "cpu",
                "flip_augment": true
            }),
        )
        .await;
    let drive_done = wait_async("drive flip run", Duration::from_secs(60), || async {
        let r: WorldRun = c.get(&format!("/api/world/runs/{}", drive_run.id)).await;
        (!r.status.is_active()).then_some(r)
    })
    .await;
    assert_eq!(drive_done.status, RunStatus::Completed, "drive flip run failed: {:?}", drive_done.error);

    // 3. Action space without inferable horizontal flip map -> 400 invalid_config.
    let custom_dir = dir.join("custom-no-flip");
    write_custom_frames_dataset(
        &custom_dir,
        &ActionSpace::Discrete { names: vec!["idle".into(), "jump".into(), "fire".into()] },
    );
    let custom_ds: WorldDataset = c
        .created(
            "/api/world/datasets",
            json!({ "name": "no-flip-ds", "path": custom_dir.to_string_lossy(), "format": "frames" }),
        )
        .await;
    c.err_post(
        "/api/world/runs",
        json!({
            "dataset_id": custom_ds.id,
            "epochs": 1,
            "imgsz": 32,
            "device": "cpu",
            "flip_augment": true
        }),
        400,
        "invalid_config",
    )
    .await;

    store.shutdown();
}

#[tokio::test]
async fn world_vae_registration_latent_training_eval_and_sessions() {
    let dir = TestDir::new("world-vae-latent");
    let store = Arc::new(RealStore::open(dir.to_path_buf()).device("cpu").tiny_world_scale(true));
    let c = Http::from_store(store.clone() as Arc<dyn Store>);

    // 1. Save a tiny WorldVae (downsample=4, latent_channels=4) outside models/ and register via POST /api/world/models.
    let vae_cfg = WorldVaeConfig::new(4, 4).with_base_channels(8).with_groups(4);
    let vae = WorldVae::new(vae_cfg, &mut Rng::seed(19)).unwrap();
    let vae_meta = WorldVaeMeta::from_model(&vae).unwrap();
    let vae_src = dir.join("source-tiny-vae.folo");
    save_world_vae(&vae_src, &vae, &vae_meta, None).unwrap();

    // Reject missing file & non-folo file.
    c.err_post(
        "/api/world/models",
        json!({ "path": dir.join("does-not-exist.folo").to_string_lossy() }),
        404,
        "path_not_found",
    )
    .await;
    let bogus = dir.join("bogus.folo");
    std::fs::write(&bogus, b"not-safetensors").unwrap();
    c.err_post("/api/world/models", json!({ "path": bogus.to_string_lossy() }), 422, "invalid_weights").await;

    let vae_model: WorldModel = c
        .created("/api/world/models", json!({ "name": "tiny-vae", "path": vae_src.to_string_lossy() }))
        .await;
    assert!(vae_model.latent_space);
    assert_eq!(vae_model.imgsz, 0);
    assert_eq!(vae_model.width, None);
    assert_eq!(vae_model.height, None);
    assert!(vae_model.params > 0 && vae_model.bytes > 0);

    // Listed, inspectable, and downloadable as valid world-vae weights; rejected as interactive session/eval target.
    let listed: WorldModelList = c.get("/api/world/models").await;
    assert!(listed.models.iter().any(|m| m.id == vae_model.id && m.latent_space));
    let (wh, wbytes) = c.bytes(&format!("/api/world/models/{}/weights", vae_model.id)).await;
    assert_eq!(hdr(&wh, header::CONTENT_TYPE), "application/octet-stream");
    let (_, decoded_vae_meta) = load_world_vae_from_bytes(wbytes).unwrap();
    assert_eq!(decoded_vae_meta.vae.downsample, 4);
    assert_eq!(decoded_vae_meta.vae.latent_channels, 4);

    c.err_post(
        "/api/world/sessions",
        json!({ "model_id": vae_model.id, "init": { "kind": "env_seed", "env": "arena", "seed": 1 } }),
        400,
        "invalid_config",
    )
    .await;
    c.err_post(&format!("/api/world/models/{}/eval", vae_model.id), json!({}), 400, "invalid_config").await;

    // 2. Create a 32x32 synthetic arena dataset (32 / 4 = 8 -> valid 8x8 latent grid).
    let ds: WorldDataset = c
        .created(
            "/api/world/datasets/synthetic",
            json!({
                "name": "latent-arena",
                "env": "arena",
                "episodes": 3,
                "steps": 5,
                "resolution": 32,
                "val_fraction": 0.34,
                "seed": 23
            }),
        )
        .await;

    // 3. Validation checks for vae_id and latent spatial grid divisibility.
    c.err_post(
        "/api/world/runs",
        json!({ "dataset_id": ds.id, "vae_id": "wm_missing_vae", "imgsz": 32, "device": "cpu" }),
        404,
        "world_model_not_found",
    )
    .await;
    // 24x24 with downsample=4 -> 6x6 (< 8); 40x32 -> 10x8 (10 % 8 != 0) -> both rejected as 400 invalid_config.
    for bad in [
        json!({ "dataset_id": ds.id, "vae_id": vae_model.id, "imgsz": 24, "device": "cpu" }),
        json!({ "dataset_id": ds.id, "vae_id": vae_model.id, "width": 40, "height": 32, "device": "cpu" }),
        json!({
            "dataset_id": ds.id,
            "vae_id": vae_model.id,
            "imgsz": 32,
            "compute": { "connection_id": "cc_1", "offer_id": "gpu" }
        }),
    ] {
        c.err_post("/api/world/runs", bad, 400, "invalid_config").await;
    }

    // 4. Train a 2-epoch latent world run on CPU with TinyTest scale + flip_augment.
    let run: WorldRun = c
        .created(
            "/api/world/runs",
            json!({
                "dataset_id": ds.id,
                "name": "latent-arena-run",
                "arch": "folo-world-n",
                "epochs": 2,
                "batch": 4,
                "imgsz": 32,
                "context_frames": 2,
                "rollout_horizon": 2,
                "denoise_steps": 1,
                "solver": "euler",
                "device": "cpu",
                "seed": 31,
                "predict_reward": true,
                "predict_done": true,
                "flip_augment": true,
                "vae_id": vae_model.id
            }),
        )
        .await;
    assert_eq!(run.config.vae_id.as_deref(), Some(vae_model.id.as_str()));

    // Wait for first checkpoint (or completion), then open a latent checkpoint session (`run_id` + `checkpoint`).
    let ckpt_ready = wait_async("latent first checkpoint", Duration::from_secs(60), || async {
        let r: WorldRun = c.get(&format!("/api/world/runs/{}", run.id)).await;
        (r.has_checkpoint || !r.status.is_active()).then_some(r)
    })
    .await;
    assert!(ckpt_ready.has_checkpoint, "expected latent checkpoint on disk: {:?}", ckpt_ready.error);

    let ckpt_sess: WorldSession = c
        .created(
            "/api/world/sessions",
            json!({
                "run_id": run.id,
                "checkpoint": "last",
                "init": { "kind": "env_seed", "env": "arena", "seed": 4 },
                "denoise_steps": 1,
                "seed": 9,
                "format": "url"
            }),
        )
        .await;
    assert!(ckpt_sess.latent_space);
    assert_eq!(ckpt_sess.width, Some(32));
    assert_eq!(ckpt_sess.height, Some(32));
    let ckpt_step: WorldStepResponse = c
        .post_ok(
            &format!("/api/world/sessions/{}/step", ckpt_sess.id),
            json!({ "action": 2, "steps": 1, "format": "url" }),
        )
        .await;
    assert_eq!(ckpt_step.step, 1);
    let (_, ckpt_png) = c.bytes(ckpt_step.frame.url.as_deref().unwrap()).await;
    assert!(ckpt_png.starts_with(b"\x89PNG"));
    c.del(&format!("/api/world/sessions/{}", ckpt_sess.id)).await;

    // Wait for completion and verify latent model, filmstrip samples, evaluation, and non-mutating rollout session.
    let done_run = wait_async("latent run complete", Duration::from_secs(60), || async {
        let r: WorldRun = c.get(&format!("/api/world/runs/{}", run.id)).await;
        (!r.status.is_active()).then_some(r)
    })
    .await;
    assert_eq!(done_run.status, RunStatus::Completed, "latent run failed: {:?}", done_run.error);
    let model_id = done_run.model_id.expect("completed latent run must produce a model_id");

    // Passing a flow model id as vae_id must be rejected cleanly with 400 invalid_config.
    c.err_post(
        "/api/world/runs",
        json!({ "dataset_id": ds.id, "vae_id": model_id, "imgsz": 32, "device": "cpu" }),
        400,
        "invalid_config",
    )
    .await;

    let samples: WorldRunSamples = c.get(&format!("/api/world/runs/{}/samples", run.id)).await;
    assert!(!samples.samples.is_empty());
    let (_, sample_png) = c.bytes(&samples.samples[0].filmstrip_url).await;
    assert!(sample_png.starts_with(b"\x89PNG"));

    let latent_model: WorldModel = c.get(&format!("/api/world/models/{model_id}")).await;
    assert!(latent_model.latent_space);
    assert_eq!(latent_model.width, Some(32));
    assert_eq!(latent_model.height, Some(32));

    let eval: WorldEvalReport = c
        .post_ok(
            &format!("/api/world/models/{model_id}/eval"),
            json!({ "episodes": 1, "rollout_horizon": 2, "denoise_steps": 1, "seed": 5 }),
        )
        .await;
    assert_eq!(eval.rollout.len(), 2);

    // Interactive session opened by completed latent `model_id`: step + counterfactual rollout + reset.
    let sess: WorldSession = c
        .created(
            "/api/world/sessions",
            json!({
                "model_id": model_id,
                "init": { "kind": "env_seed", "env": "arena", "seed": 13 },
                "denoise_steps": 1,
                "seed": 77,
                "format": "base64"
            }),
        )
        .await;
    assert!(sess.latent_space);
    let rollout: WorldRolloutResponse = c
        .post_ok(
            &format!("/api/world/sessions/{}/rollout", sess.id),
            json!({ "branches": [[1, 1], [3, 3]], "denoise_steps": 1, "format": "base64" }),
        )
        .await;
    assert_eq!(rollout.start_step, 0);
    assert_eq!(rollout.branches.len(), 2);
    let b0_f0 = rollout.branches[0].frames[0].png_base64.clone().unwrap();

    // Non-mutating rollout: live session is still at step 0, and stepping action 1 matches branch 0 frame 0.
    let after_roll: WorldSession = c.get(&format!("/api/world/sessions/{}", sess.id)).await;
    assert_eq!(after_roll.step, 0);
    let live_step: WorldStepResponse = c
        .post_ok(
            &format!("/api/world/sessions/{}/step", sess.id),
            json!({ "action": 1, "denoise_steps": 1, "format": "base64" }),
        )
        .await;
    assert_eq!(live_step.step, 1);
    assert_eq!(live_step.frame.png_base64.as_deref(), Some(b0_f0.as_str()));

    let reset: WorldSession =
        c.post_ok(&format!("/api/world/sessions/{}/reset", sess.id), json!({ "format": "none" })).await;
    assert_eq!(reset.step, 0);
    c.del(&format!("/api/world/sessions/{}", sess.id)).await;

    store.shutdown();
}

/// Writes a syntactically valid safetensors `.folo` container with `meta` and zero tensors.
fn write_empty_tensors_folo(path: &Path, meta: serde_json::Value) {
    let header_json = serde_json::json!({ "__metadata__": meta }).to_string();
    let mut bytes = Vec::with_capacity(8 + header_json.len());
    bytes.extend_from_slice(&(header_json.len() as u64).to_le_bytes());
    bytes.extend_from_slice(header_json.as_bytes());
    std::fs::write(path, bytes).unwrap();
}

#[tokio::test]
async fn world_model_register_negative_cases_duplicate_names_and_mock_parity() {
    let dir = TestDir::new("world-model-register-neg");
    let store = Arc::new(RealStore::open(dir.to_path_buf()).device("cpu").tiny_world_scale(true));
    let c = Http::from_store(store.clone() as Arc<dyn Store>);

    // 1. Relative path -> 400 invalid_body.
    c.err_post("/api/world/models", json!({ "path": "relative/model.folo" }), 400, "invalid_body").await;

    // 2. Non-world `.folo` (e.g. folo.task = "detect") -> 422 invalid_weights.
    let detect_file = dir.join("detect-only.folo");
    write_empty_tensors_folo(
        &detect_file,
        json!({ "folo.format": "1", "folo.task": "detect", "folo.kind": "weights" }),
    );
    c.err_post("/api/world/models", json!({ "path": detect_file.to_string_lossy() }), 422, "invalid_weights")
        .await;

    // 3. Empty-tensor `world-vae` file -> 422 invalid_weights.
    let vae_cfg = WorldVaeConfig::new(4, 4).with_base_channels(8).with_groups(4);
    let vae_meta = WorldVaeMeta::new(vae_cfg.clone()).unwrap();
    let empty_vae = dir.join("empty-vae.folo");
    write_empty_tensors_folo(
        &empty_vae,
        json!({
            "folo.format": "1",
            "folo.task": "world-vae",
            "folo.kind": "weights",
            "folo.arch": vae_cfg.arch_name(),
            "folo.config": serde_json::to_string(&vae_meta).unwrap()
        }),
    );
    c.err_post("/api/world/models", json!({ "path": empty_vae.to_string_lossy() }), 422, "invalid_weights")
        .await;

    // 4. Empty-tensor `world` file -> 422 invalid_weights.
    let wcfg = WorldModelConfig::new(
        WorldScale::TinyTest,
        [32, 32],
        2,
        WorldActionConfig::Discrete { num_actions: 5 },
    );
    let wmeta = WorldWeightsMeta::new(wcfg, OdeSolver::Euler, 2, None).unwrap();
    let empty_world = dir.join("empty-world.folo");
    write_empty_tensors_folo(
        &empty_world,
        json!({
            "folo.format": "1",
            "folo.task": "world",
            "folo.kind": "weights",
            "folo.arch": "tiny-test",
            "folo.config": serde_json::to_string(&wmeta).unwrap()
        }),
    );
    c.err_post("/api/world/models", json!({ "path": empty_world.to_string_lossy() }), 422, "invalid_weights")
        .await;

    // 5. Duplicate name produces `-2` suffix without overwriting the first model.
    let vae = WorldVae::new(vae_cfg, &mut Rng::seed(29)).unwrap();
    let vae_src = dir.join("dup-vae-src.folo");
    save_world_vae(&vae_src, &vae, &vae_meta, None).unwrap();

    let first: WorldModel =
        c.created("/api/world/models", json!({ "name": "dup-vae", "path": vae_src.to_string_lossy() })).await;
    let second: WorldModel =
        c.created("/api/world/models", json!({ "name": "dup-vae", "path": vae_src.to_string_lossy() })).await;
    assert_ne!(first.id, second.id);
    assert_eq!(first.name, "dup-vae");
    assert_eq!(second.name, "dup-vae-2");
    assert!(second.path.as_deref().unwrap().ends_with("dup-vae-2.folo"));

    // 6. MockStore parity: default stem naming, invalid_weights on empty tensors, VAE rejection in eval/session,
    // latent grid validation, and 409 world_run_active on deleting a VAE in use by an active mock run.
    let mock_store = Arc::new(MockStore::new());
    let mc = Http::from_store(mock_store as Arc<dyn Store>);
    mc.err_post("/api/world/models", json!({ "path": empty_vae.to_string_lossy() }), 422, "invalid_weights")
        .await;
    let mock_vae: WorldModel =
        mc.created("/api/world/models", json!({ "path": vae_src.to_string_lossy() })).await;
    assert_eq!(mock_vae.name, "dup-vae-src");
    assert!(mock_vae.latent_space);
    mc.err_post(&format!("/api/world/models/{}/eval", mock_vae.id), json!({}), 400, "invalid_config").await;
    mc.err_post(
        "/api/world/sessions",
        json!({ "model_id": mock_vae.id, "init": { "kind": "env_seed", "env": "arena", "seed": 1 } }),
        400,
        "invalid_config",
    )
    .await;
    mc.err_post(
        "/api/world/runs",
        json!({ "dataset_id": "wds_arena", "vae_id": mock_vae.id, "imgsz": 24, "device": "cpu" }),
        400,
        "invalid_config",
    )
    .await;
    let mock_run: WorldRun = mc
        .created(
            "/api/world/runs",
            json!({
                "dataset_id": "wds_arena",
                "name": "mock-latent-active",
                "epochs": 50,
                "imgsz": 32,
                "device": "cpu",
                "vae_id": mock_vae.id
            }),
        )
        .await;
    mc.err_del(&format!("/api/world/models/{}", mock_vae.id), 409, "world_run_active").await;
    let _: WorldRun = mc.post_empty(&format!("/api/world/runs/{}/stop", mock_run.id)).await;
    wait_async("mock latent run stop", Duration::from_secs(15), || async {
        let r: WorldRun = mc.get(&format!("/api/world/runs/{}", mock_run.id)).await;
        (!r.status.is_active()).then_some(r)
    })
    .await;
    mc.del(&format!("/api/world/models/{}", mock_vae.id)).await;

    store.shutdown();
}

#[tokio::test]
async fn world_vae_delete_protection_snapshot_and_export_lifecycle() {
    let dir = TestDir::new("world-vae-lifecycle");
    let store = Arc::new(RealStore::open(dir.to_path_buf()).device("cpu").tiny_world_scale(true));
    let c = Http::from_store(store.clone() as Arc<dyn Store>);

    // 1. Register a tiny WorldVae and export it to F16.
    let vae_cfg = WorldVaeConfig::new(4, 4).with_base_channels(8).with_groups(4);
    let vae = WorldVae::new(vae_cfg, &mut Rng::seed(41)).unwrap();
    let vae_meta = WorldVaeMeta::from_model(&vae).unwrap();
    let vae_src = dir.join("lifecycle-vae.folo");
    save_world_vae(&vae_src, &vae, &vae_meta, None).unwrap();

    let vae_model: WorldModel = c
        .created("/api/world/models", json!({ "name": "life-vae", "path": vae_src.to_string_lossy() }))
        .await;

    let vae_f16: WorldExportResult = c
        .post_ok(&format!("/api/world/models/{}/export", vae_model.id), json!({ "format": "folo-f16" }))
        .await;
    assert_eq!(vae_f16.format, WorldExportFormat::FoloF16);
    assert!(vae_f16.bytes > 0);
    let exported_vae_bytes = std::fs::read(&vae_f16.path).unwrap();
    let (_, exported_vae_meta) = load_world_vae_from_bytes(exported_vae_bytes).unwrap();
    assert_eq!(exported_vae_meta.vae.downsample, 4);
    assert_eq!(exported_vae_meta.vae.latent_channels, 4);

    // 2. Train a 1-epoch latent world run so we get a completed latent model + `<run_dir>/weights/vae.folo`.
    let ds: WorldDataset = c
        .created(
            "/api/world/datasets/synthetic",
            json!({
                "name": "life-arena",
                "env": "arena",
                "episodes": 3,
                "steps": 5,
                "resolution": 32,
                "val_fraction": 0.34,
                "seed": 43
            }),
        )
        .await;
    let done_run: WorldRun = {
        let r: WorldRun = c
            .created(
                "/api/world/runs",
                json!({
                    "dataset_id": ds.id,
                    "name": "life-latent-1ep",
                    "epochs": 1,
                    "batch": 4,
                    "imgsz": 32,
                    "context_frames": 2,
                    "rollout_horizon": 2,
                    "denoise_steps": 1,
                    "device": "cpu",
                    "vae_id": vae_model.id
                }),
            )
            .await;
        wait_async("latent 1ep complete", Duration::from_secs(60), || async {
            let cur: WorldRun = c.get(&format!("/api/world/runs/{}", r.id)).await;
            (!cur.status.is_active()).then_some(cur)
        })
        .await
    };
    assert_eq!(done_run.status, RunStatus::Completed, "latent run failed: {:?}", done_run.error);
    let model_id = done_run.model_id.expect("completed latent run must produce model_id");
    assert!(
        dir.join("world").join("runs").join(&done_run.id).join("weights").join("vae.folo").is_file(),
        "run must snapshot weights/vae.folo"
    );

    // 3. Start an active latent run referencing `vae_model.id` -> DELETE returns 409 world_run_active.
    let active_run: WorldRun = c
        .created(
            "/api/world/runs",
            json!({
                "dataset_id": ds.id,
                "name": "life-latent-active",
                "epochs": 50,
                "batch": 2,
                "imgsz": 32,
                "context_frames": 2,
                "rollout_horizon": 1,
                "denoise_steps": 1,
                "device": "cpu",
                "vae_id": vae_model.id
            }),
        )
        .await;
    c.err_del(&format!("/api/world/models/{}", vae_model.id), 409, "world_run_active").await;
    let _: WorldRun = c.post_empty(&format!("/api/world/runs/{}/stop", active_run.id)).await;
    wait_async("active latent stop", Duration::from_secs(30), || async {
        let cur: WorldRun = c.get(&format!("/api/world/runs/{}", active_run.id)).await;
        (!cur.status.is_active()).then_some(cur)
    })
    .await;

    // 4. Now DELETE original standalone VAE succeeds -> completed latent model STILL evaluates & opens a session!
    c.del(&format!("/api/world/models/{}", vae_model.id)).await;
    let eval_after_del: WorldEvalReport = c
        .post_ok(
            &format!("/api/world/models/{model_id}/eval"),
            json!({ "episodes": 1, "rollout_horizon": 2, "denoise_steps": 1, "seed": 7 }),
        )
        .await;
    assert_eq!(eval_after_del.rollout.len(), 2);

    let sess_after_del: WorldSession = c
        .created(
            "/api/world/sessions",
            json!({
                "model_id": model_id,
                "init": { "kind": "env_seed", "env": "arena", "seed": 8 },
                "denoise_steps": 1,
                "format": "base64"
            }),
        )
        .await;
    assert!(sess_after_del.latent_space);
    let step_after_del: WorldStepResponse = c
        .post_ok(
            &format!("/api/world/sessions/{}/step", sess_after_del.id),
            json!({ "action": 1, "denoise_steps": 1, "format": "none" }),
        )
        .await;
    assert_eq!(step_after_del.step, 1);
    c.del(&format!("/api/world/sessions/{}", sess_after_del.id)).await;

    // 5. Export the completed latent world model -> exported standalone latent model evaluates & opens a session!
    let exported: WorldExportResult =
        c.post_ok(&format!("/api/world/models/{model_id}/export"), json!({ "format": "folo-f16" })).await;
    assert_eq!(exported.format, WorldExportFormat::FoloF16);
    assert!(exported.bytes > 0);

    let models: WorldModelList = c.get("/api/world/models").await;
    let exported_model = models
        .models
        .iter()
        .find(|m| m.path.as_deref() == Some(exported.path.as_str()))
        .expect("exported latent world model must appear in GET /api/world/models");
    assert!(exported_model.latent_space);
    assert_eq!(exported_model.precision, Some(ModelPrecision::F16));

    let exp_eval: WorldEvalReport = c
        .post_ok(
            &format!("/api/world/models/{}/eval", exported_model.id),
            json!({ "episodes": 1, "rollout_horizon": 2, "denoise_steps": 1, "seed": 11 }),
        )
        .await;
    assert_eq!(exp_eval.rollout.len(), 2);

    let exp_sess: WorldSession = c
        .created(
            "/api/world/sessions",
            json!({
                "model_id": exported_model.id,
                "init": { "kind": "env_seed", "env": "arena", "seed": 12 },
                "denoise_steps": 1,
                "format": "base64"
            }),
        )
        .await;
    assert!(exp_sess.latent_space);
    let exp_step: WorldStepResponse = c
        .post_ok(
            &format!("/api/world/sessions/{}/step", exp_sess.id),
            json!({ "action": 2, "denoise_steps": 1, "format": "none" }),
        )
        .await;
    assert_eq!(exp_step.step, 1);
    c.del(&format!("/api/world/sessions/{}", exp_sess.id)).await;

    // Deleting the exported standalone model removes it cleanly.
    c.del(&format!("/api/world/models/{}", exported_model.id)).await;

    store.shutdown();
}
