//! Integration tests for horizontal-flip sequence augmentation (`flip_augment`),
//! standalone `WorldVae` registration (`POST /api/world/models`), latent-space `WorldTrainer`
//! execution (`vae_id`), latent evaluation, interactive sessions, delete protection, and export.

use std::path::Path;
use std::sync::Arc;

use axum::http::header;
use folo_data::Image;
use folo_data::world::{
    ActionSpace, FrameCodec, WORLD_FORMAT_VERSION, WorldManifest, WorldSplits, WorldStorage,
};
use folo_server::api::*;
use folo_server::{MockStore, Store};
use folo_world::{
    OdeSolver, WorldActionConfig, WorldModelConfig, WorldScale, WorldWeightsMeta, load_world_vae_from_bytes,
};
use serde_json::json;

use crate::common::{Http, hdr};
use crate::{real_world, save_tiny_vae, start_world_run, synth_world, wait_wrun, wait_wrun_done};

fn write_custom_frames_dataset(root: &Path, action_space: &ActionSpace) {
    let ep_dir = root.join("train/ep0000");
    let frames_dir = ep_dir.join("frames");
    std::fs::create_dir_all(&frames_dir).unwrap();
    for f in 0..4u32 {
        let png = folo_data::encode(
            &Image::new(32, 32, [20 + (f as u8) * 30, 40, 80]),
            folo_data::ImageFormat::Png,
        )
        .unwrap();
        std::fs::write(frames_dir.join(format!("{f:06}.png")), png).unwrap();
    }
    std::fs::write(ep_dir.join("steps.jsonl"), "{\"action\":0}\n{\"action\":1}\n{\"action\":2}\n").unwrap();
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

fn write_empty_tensors_folo(path: &Path, meta: serde_json::Value) {
    let header_json = json!({ "__metadata__": meta }).to_string();
    let mut bytes = Vec::with_capacity(8 + header_json.len());
    bytes.extend_from_slice(&(header_json.len() as u64).to_le_bytes());
    bytes.extend_from_slice(header_json.as_bytes());
    std::fs::write(path, bytes).unwrap();
}

async fn check_latent_eval_and_session(c: &Http, model_id: &str, seed: u64) {
    let eval: WorldEvalReport = c
        .post_ok(
            &format!("/api/world/models/{model_id}/eval"),
            json!({ "episodes": 1, "rollout_horizon": 2, "denoise_steps": 1, "seed": seed }),
        )
        .await;
    assert_eq!(eval.rollout.len(), 2);
    let sess: WorldSession = c
        .created(
            "/api/world/sessions",
            json!({ "model_id": model_id, "init": { "kind": "env_seed", "env": "arena", "seed": seed }, "denoise_steps": 1, "format": "base64" }),
        )
        .await;
    assert!(sess.latent_space);
    let step: WorldStepResponse = c
        .post_ok(
            &format!("/api/world/sessions/{}/step", sess.id),
            json!({ "action": 1, "denoise_steps": 1, "format": "none" }),
        )
        .await;
    assert_eq!(step.step, 1);
    c.del(&format!("/api/world/sessions/{}", sess.id)).await;
}

#[tokio::test]
async fn world_flip_augment_succeeds_on_arena_and_drive_and_rejects_uninferable_action_space() {
    let (dir, store, c) = real_world("world-flip-augment");

    for (name, env, seed, cache_ram) in [("flip-arena", "arena", 7, true), ("flip-drive", "drive", 11, false)]
    {
        let ds = synth_world(&c, name, env, json!({ "seed": seed })).await;
        let run = start_world_run(
            &c,
            &ds.id,
            json!({ "name": format!("{name}-run"), "cache_ram": cache_ram, "flip_augment": true }),
        )
        .await;
        assert_eq!((run.config.flip_augment, run.config.cache_ram), (true, cache_ram));
        let done = wait_wrun_done(&c, &run.id).await;
        assert!(
            done.status == RunStatus::Completed && done.model_id.is_some(),
            "{name} failed: {:?}",
            done.error
        );
    }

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
    c.err_post("/api/world/runs", json!({ "dataset_id": custom_ds.id, "epochs": 1, "imgsz": 32, "device": "cpu", "flip_augment": true }), 400, "invalid_config").await;
    store.shutdown();
}

#[tokio::test]
async fn world_vae_registration_latent_training_eval_sessions_delete_protection_and_export() {
    let (dir, store, c) = real_world("world-vae-latent");

    // 1. Register tiny WorldVae + reject missing/bogus files + verify F16 VAE export & weights download.
    let vae_src = dir.join("source-tiny-vae.folo");
    save_tiny_vae(&vae_src, 19);
    let bogus = dir.join("bogus.folo");
    std::fs::write(&bogus, b"not-safetensors").unwrap();
    c.err_posts(
        "/api/world/models",
        &[
            (json!({ "path": dir.join("does-not-exist.folo").to_string_lossy() }), 404, "path_not_found", ""),
            (json!({ "path": bogus.to_string_lossy() }), 422, "invalid_weights", ""),
        ],
    )
    .await;

    let vae_model: WorldModel = c
        .created("/api/world/models", json!({ "name": "tiny-vae", "path": vae_src.to_string_lossy() }))
        .await;
    assert!(
        vae_model.latent_space && (vae_model.imgsz, vae_model.width, vae_model.height) == (0, None, None)
    );
    assert!(vae_model.params > 0 && vae_model.bytes > 0);
    assert!(
        c.get::<WorldModelList>("/api/world/models")
            .await
            .models
            .iter()
            .any(|m| m.id == vae_model.id && m.latent_space)
    );

    let (wh, wbytes) = c.bytes(&format!("/api/world/models/{}/weights", vae_model.id)).await;
    assert_eq!(hdr(&wh, header::CONTENT_TYPE), "application/octet-stream");
    let (_, decoded) = load_world_vae_from_bytes(wbytes).unwrap();
    assert_eq!((decoded.vae.downsample, decoded.vae.latent_channels), (4, 4));

    let vae_f16: WorldExportResult = c
        .post_ok(&format!("/api/world/models/{}/export", vae_model.id), json!({ "format": "folo-f16" }))
        .await;
    assert!(vae_f16.format == WorldExportFormat::FoloF16 && vae_f16.bytes > 0);
    let (_, exp_vae_meta) = load_world_vae_from_bytes(std::fs::read(&vae_f16.path).unwrap()).unwrap();
    assert_eq!((exp_vae_meta.vae.downsample, exp_vae_meta.vae.latent_channels), (4, 4));

    c.err_post(
        "/api/world/sessions",
        json!({ "model_id": vae_model.id, "init": { "kind": "env_seed", "env": "arena", "seed": 1 } }),
        400,
        "invalid_config",
    )
    .await;
    c.err_post(&format!("/api/world/models/{}/eval", vae_model.id), json!({}), 400, "invalid_config").await;

    // 2. Latent grid & vae_id validation + 2-epoch latent training run.
    let ds = synth_world(&c, "latent-arena", "arena", json!({ "seed": 23 })).await;
    c.err_posts(
        "/api/world/runs",
        &[
            (json!({ "dataset_id": ds.id, "vae_id": "wm_missing_vae", "imgsz": 32, "device": "cpu" }), 404, "world_model_not_found", ""),
            (json!({ "dataset_id": ds.id, "vae_id": vae_model.id, "imgsz": 24, "device": "cpu" }), 400, "invalid_config", ""),
            (json!({ "dataset_id": ds.id, "vae_id": vae_model.id, "width": 40, "height": 32, "device": "cpu" }), 400, "invalid_config", ""),
            (json!({ "dataset_id": ds.id, "vae_id": vae_model.id, "imgsz": 32, "compute": { "connection_id": "cc_1", "offer_id": "gpu" } }), 400, "invalid_config", ""),
        ],
    )
    .await;

    let run = start_world_run(
        &c,
        &ds.id,
        json!({
            "name": "latent-arena-run", "arch": "folo-world-n", "epochs": 2, "solver": "euler",
            "seed": 31, "predict_reward": true, "predict_done": true, "flip_augment": true, "vae_id": vae_model.id
        }),
    )
    .await;
    assert_eq!(run.config.vae_id.as_deref(), Some(vae_model.id.as_str()));

    let ckpt_ready =
        wait_wrun(&c, &run.id, "latent first checkpoint", |r| r.has_checkpoint || !r.status.is_active())
            .await;
    assert!(ckpt_ready.has_checkpoint, "error: {:?}", ckpt_ready.error);

    let ckpt_sess: WorldSession = c
        .created(
            "/api/world/sessions",
            json!({ "run_id": run.id, "checkpoint": "last", "init": { "kind": "env_seed", "env": "arena", "seed": 4 }, "denoise_steps": 1, "seed": 9, "format": "url" }),
        )
        .await;
    assert!(ckpt_sess.latent_space && (ckpt_sess.width, ckpt_sess.height) == (Some(32), Some(32)));
    let ckpt_step: WorldStepResponse = c
        .post_ok(
            &format!("/api/world/sessions/{}/step", ckpt_sess.id),
            json!({ "action": 2, "steps": 1, "format": "url" }),
        )
        .await;
    assert!(
        ckpt_step.step == 1
            && c.bytes(ckpt_step.frame.url.as_deref().unwrap()).await.1.starts_with(b"\x89PNG")
    );
    c.del(&format!("/api/world/sessions/{}", ckpt_sess.id)).await;

    let done_run = wait_wrun_done(&c, &run.id).await;
    assert_eq!(done_run.status, RunStatus::Completed, "latent run failed: {:?}", done_run.error);
    let model_id = done_run.model_id.expect("completed latent run must produce a model_id");
    assert!(dir.join("world/runs").join(&done_run.id).join("weights/vae.folo").is_file());

    // Flow model id rejected as vae_id; samples, eval, and non-mutating rollout all work.
    c.err_post(
        "/api/world/runs",
        json!({ "dataset_id": ds.id, "vae_id": model_id, "imgsz": 32, "device": "cpu" }),
        400,
        "invalid_config",
    )
    .await;
    let samples: WorldRunSamples = c.get(&format!("/api/world/runs/{}/samples", run.id)).await;
    assert!(
        !samples.samples.is_empty()
            && c.bytes(&samples.samples[0].filmstrip_url).await.1.starts_with(b"\x89PNG")
    );
    let latent_model: WorldModel = c.get(&format!("/api/world/models/{model_id}")).await;
    assert!(latent_model.latent_space && (latent_model.width, latent_model.height) == (Some(32), Some(32)));

    let sess: WorldSession = c
        .created(
            "/api/world/sessions",
            json!({ "model_id": model_id, "init": { "kind": "env_seed", "env": "arena", "seed": 13 }, "denoise_steps": 1, "seed": 77, "format": "base64" }),
        )
        .await;
    assert!(sess.latent_space);
    let rollout: WorldRolloutResponse = c
        .post_ok(
            &format!("/api/world/sessions/{}/rollout", sess.id),
            json!({ "branches": [[1, 1], [3, 3]], "denoise_steps": 1, "format": "base64" }),
        )
        .await;
    let b0_f0 = rollout.branches[0].frames[0].png_base64.clone().unwrap();
    assert_eq!(
        (
            rollout.start_step,
            rollout.branches.len(),
            c.get::<WorldSession>(&format!("/api/world/sessions/{}", sess.id)).await.step
        ),
        (0, 2, 0)
    );
    let live_step: WorldStepResponse = c
        .post_ok(
            &format!("/api/world/sessions/{}/step", sess.id),
            json!({ "action": 1, "denoise_steps": 1, "format": "base64" }),
        )
        .await;
    assert_eq!((live_step.step, live_step.frame.png_base64.as_deref()), (1, Some(b0_f0.as_str())));
    assert_eq!(
        c.post_ok::<WorldSession>(
            &format!("/api/world/sessions/{}/reset", sess.id),
            json!({ "format": "none" })
        )
        .await
        .step,
        0
    );
    c.del(&format!("/api/world/sessions/{}", sess.id)).await;

    // 3. Delete protection while active latent run references VAE -> 409; after stop, deleting VAE keeps run snapshot runnable.
    let active_run = start_world_run(&c, &ds.id, json!({ "name": "life-latent-active", "epochs": 50, "batch": 2, "rollout_horizon": 1, "vae_id": vae_model.id })).await;
    c.err_del(&format!("/api/world/models/{}", vae_model.id), 409, "world_run_active").await;
    let _: WorldRun = c.post_empty(&format!("/api/world/runs/{}/stop", active_run.id)).await;
    wait_wrun_done(&c, &active_run.id).await;

    c.del(&format!("/api/world/models/{}", vae_model.id)).await;
    check_latent_eval_and_session(&c, &model_id, 7).await;

    // 4. Export completed latent model to F16 -> standalone exported model also evaluates & opens sessions, then deletes cleanly.
    let exported: WorldExportResult =
        c.post_ok(&format!("/api/world/models/{model_id}/export"), json!({ "format": "folo-f16" })).await;
    assert!(exported.format == WorldExportFormat::FoloF16 && exported.bytes > 0);
    let exported_model = c
        .get::<WorldModelList>("/api/world/models")
        .await
        .models
        .into_iter()
        .find(|m| m.path.as_deref() == Some(exported.path.as_str()))
        .expect("exported latent model in /models");
    assert!(exported_model.latent_space && exported_model.precision == Some(ModelPrecision::F16));
    check_latent_eval_and_session(&c, &exported_model.id, 11).await;
    c.del(&format!("/api/world/models/{}", exported_model.id)).await;
    store.shutdown();
}

#[tokio::test]
async fn world_model_register_negative_cases_duplicate_names_and_mock_parity() {
    let (dir, store, c) = real_world("world-model-register-neg");

    let vae_src = dir.join("dup-vae-src.folo");
    let (vae_cfg, vae_meta) = save_tiny_vae(&vae_src, 29);

    let detect_file = dir.join("detect-only.folo");
    write_empty_tensors_folo(
        &detect_file,
        json!({ "folo.format": "1", "folo.task": "detect", "folo.kind": "weights" }),
    );
    let empty_vae = dir.join("empty-vae.folo");
    write_empty_tensors_folo(
        &empty_vae,
        json!({
            "folo.format": "1", "folo.task": "world-vae", "folo.kind": "weights",
            "folo.arch": vae_cfg.arch_name(), "folo.config": serde_json::to_string(&vae_meta).unwrap()
        }),
    );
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
            "folo.format": "1", "folo.task": "world", "folo.kind": "weights",
            "folo.arch": "tiny-test", "folo.config": serde_json::to_string(&wmeta).unwrap()
        }),
    );

    c.err_posts(
        "/api/world/models",
        &[
            (json!({ "path": "relative/model.folo" }), 400, "invalid_body", ""),
            (json!({ "path": detect_file.to_string_lossy() }), 422, "invalid_weights", ""),
            (json!({ "path": empty_vae.to_string_lossy() }), 422, "invalid_weights", ""),
            (json!({ "path": empty_world.to_string_lossy() }), 422, "invalid_weights", ""),
        ],
    )
    .await;

    let first: WorldModel =
        c.created("/api/world/models", json!({ "name": "dup-vae", "path": vae_src.to_string_lossy() })).await;
    let second: WorldModel =
        c.created("/api/world/models", json!({ "name": "dup-vae", "path": vae_src.to_string_lossy() })).await;
    assert_ne!(first.id, second.id);
    assert_eq!((first.name.as_str(), second.name.as_str()), ("dup-vae", "dup-vae-2"));
    assert!(second.path.as_deref().unwrap().ends_with("dup-vae-2.folo"));

    let mc = Http::from_store(Arc::new(MockStore::new()) as Arc<dyn Store>);
    mc.err_post("/api/world/models", json!({ "path": empty_vae.to_string_lossy() }), 422, "invalid_weights")
        .await;
    let mock_vae: WorldModel =
        mc.created("/api/world/models", json!({ "path": vae_src.to_string_lossy() })).await;
    assert!(mock_vae.name == "dup-vae-src" && mock_vae.latent_space);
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
        .created("/api/world/runs", json!({ "dataset_id": "wds_arena", "name": "mock-latent-active", "epochs": 50, "imgsz": 32, "device": "cpu", "vae_id": mock_vae.id }))
        .await;
    mc.err_del(&format!("/api/world/models/{}", mock_vae.id), 409, "world_run_active").await;
    let _: WorldRun = mc.post_empty(&format!("/api/world/runs/{}/stop", mock_run.id)).await;
    wait_wrun_done(&mc, &mock_run.id).await;
    mc.del(&format!("/api/world/models/{}", mock_vae.id)).await;
    store.shutdown();
}
