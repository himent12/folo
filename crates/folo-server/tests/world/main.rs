//! End-to-end HTTP + SSE + interactive rollout session tests for `/api/world/*`
//! covering both `MockStore` and `RealStore` (`TestDir`, CPU, 32x32).

mod cloud_and_knobs;
mod cloud_sse_fallback;
#[path = "../common/mod.rs"]
mod common;
mod latent_and_augment;
mod regressions;

use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use axum::http::{StatusCode, header};
use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64;
use folo_server::api::*;
use folo_server::cloud::Tuning;
use folo_server::{RealStore, Store};
use folo_test_support::TestDir;
use serde_json::{Value, json};

use common::{Http, hdr, merge, png_bytes, wait_async};

/// Opens a CPU `RealStore` with tiny world scale inside a fresh `TestDir`.
pub(crate) fn real_world(tag: &str) -> (TestDir, Arc<RealStore>, Http) {
    let dir = TestDir::new(tag);
    let store = Arc::new(RealStore::open(dir.to_path_buf()).device("cpu").tiny_world_scale(true));
    let c = Http::from_store(store.clone() as Arc<dyn Store>);
    (dir, store, c)
}

/// Generates a synthetic world dataset with tiny defaults plus `extra` overrides.
pub(crate) async fn synth_world(c: &Http, name: &str, env: &str, extra: Value) -> WorldDataset {
    let body = merge(
        json!({ "name": name, "env": env, "episodes": 3, "steps": 5, "resolution": 32, "val_fraction": 0.34, "seed": 17 }),
        extra,
    );
    c.created("/api/world/datasets/synthetic", body).await
}

/// Starts a CPU world training run with tiny defaults plus `extra` overrides.
pub(crate) async fn start_world_run(c: &Http, ds_id: &str, extra: Value) -> WorldRun {
    let body = merge(
        json!({ "dataset_id": ds_id, "epochs": 1, "batch": 4, "imgsz": 32, "context_frames": 2, "rollout_horizon": 2, "denoise_steps": 1, "device": "cpu" }),
        extra,
    );
    c.created("/api/world/runs", body).await
}

fn env_session(model_id: &str, env: &str, seed: u64, extra: Value) -> Value {
    merge(json!({ "model_id": model_id, "init": { "kind": "env_seed", "env": env, "seed": seed } }), extra)
}

/// Polls a world run until it leaves active status.
pub(crate) async fn wait_wrun_done(c: &Http, id: &str) -> WorldRun {
    wait_wrun(c, id, id, |r| !r.status.is_active()).await
}

impl Http {
    test_fns! {
        async fn session(&self, request: Value) -> WorldSession => self.created("/api/world/sessions", request).await;
        async fn checkpoint_session(&self, run_id: &str, seed: u64, extra: Value) -> WorldSession => self.session(merge(json!({ "run_id": run_id, "init": { "kind": "env_seed", "env": "arena", "seed": seed }, "denoise_steps": 1 }), extra)).await;
        async fn live_session(&self, session: &WorldSession) -> WorldSession => self.get(&format!("/api/world/sessions/{}", session.id)).await;
        async fn del_session(&self, id: &str) => self.del(&format!("/api/world/sessions/{id}")).await;
        async fn step(&self, session: &WorldSession, body: Value) -> WorldStepResponse => self.post_ok(&format!("/api/world/sessions/{}/step", session.id), body).await;
        async fn rollout(&self, session: &WorldSession, body: Value) -> WorldRolloutResponse => self.post_ok(&format!("/api/world/sessions/{}/rollout", session.id), body).await;
        async fn reset(&self, session: &WorldSession, body: Value) -> WorldSession => self.post_ok(&format!("/api/world/sessions/{}/reset", session.id), body).await;
        async fn reset_from_png(&self, session: &WorldSession, bytes: &[u8], format: &str) -> WorldSession => self.reset(session, json!({ "init": { "kind": "frame_base64", "png_base64": BASE64.encode(bytes) }, "format": format })).await;
        async fn eval_episode(&self, model: &str, seed: u64) -> WorldEvalReport => self.post_ok(&format!("/api/world/models/{model}/eval"), json!({ "episodes": 1, "rollout_horizon": 2, "denoise_steps": 1, "seed": seed })).await;
        async fn wds_get(&self, id: &str) -> WorldDataset => self.get(&format!("/api/world/datasets/{id}")).await;
        async fn wds_del(&self, id: &str) => self.del(&format!("/api/world/datasets/{id}")).await;
        async fn wrun_get(&self, id: &str) -> WorldRun => self.get(&format!("/api/world/runs/{id}")).await;
        async fn wrun_stop(&self, id: &str) -> WorldRun => self.post_empty(&format!("/api/world/runs/{id}/stop")).await;
        async fn wrun_metrics(&self, id: &str) -> WorldRunMetrics => self.get(&format!("/api/world/runs/{id}/metrics")).await;
        async fn wrun_samples(&self, id: &str) -> WorldRunSamples => self.get(&format!("/api/world/runs/{id}/samples")).await;
        async fn wrun_sse(&self, id: &str) -> common::SseStream => self.sse(&format!("/api/world/runs/{id}/events")).await;
        async fn wmodels(&self) -> Vec<WorldModel> => self.get::<WorldModelList>("/api/world/models").await.models;
        async fn wmodel_get(&self, id: &str) -> WorldModel => self.get(&format!("/api/world/models/{id}")).await;
        async fn wmodel_del(&self, id: &str) => self.del(&format!("/api/world/models/{id}")).await;
    }

    async fn wmodel_export(&self, id: &str, fmt: &str) -> WorldExportResult {
        self.post_ok(&format!("/api/world/models/{id}/export"), json!({ "format": fmt })).await
    }
}

/// Polls a world run until `pred` returns true.
pub(crate) async fn wait_wrun(c: &Http, id: &str, what: &str, pred: impl Fn(&WorldRun) -> bool) -> WorldRun {
    wait_async(what, Duration::from_secs(60), || async {
        let cur = c.wrun_get(id).await;
        pred(&cur).then_some(cur)
    })
    .await
}

/// Returns fast cloud polling tuning for loopback world-cloud tests.
pub(crate) fn fast_cloud_tuning(poll_ms: u64, lost_ms: u64) -> Tuning {
    Tuning {
        poll: Duration::from_millis(poll_ms),
        poll_max: Duration::from_millis((poll_ms * 4).max(80)),
        boot_timeout: Duration::from_secs(30),
        remote_boot_timeout: Duration::from_secs(15),
        lost_grace: Duration::from_millis(lost_ms),
        release_wait: Duration::from_millis(500),
        require_gpu: false,
        ..Tuning::default()
    }
}

/// Registers a remote cloud connection and returns the connection and its first offer id.
pub(crate) async fn connect_remote(
    c: &Http,
    name: &str,
    url: &str,
    token: &str,
) -> (CloudConnection, String) {
    let vals = if token.is_empty() { json!({ "url": url }) } else { json!({ "url": url, "token": token }) };
    let conn: CloudConnection = c
        .created("/api/cloud/connections", json!({ "provider": "remote", "name": name, "values": vals }))
        .await;
    let offers: CloudOfferList = c.get(&format!("/api/cloud/connections/{}/offers", conn.id)).await;
    assert!(!offers.offers.is_empty());
    (conn, offers.offers[0].id.clone())
}

/// Saves a tiny `WorldVae` checkpoint to `path` and returns its config and metadata.
pub(crate) fn save_tiny_vae(
    path: &Path,
    seed: u64,
) -> (folo_world::WorldVaeConfig, folo_world::WorldVaeMeta) {
    let cfg = folo_world::WorldVaeConfig::new(4, 4).with_base_channels(8).with_groups(4);
    let vae = folo_world::WorldVae::new(cfg.clone(), &mut folo_core::rng::Rng::seed(seed)).unwrap();
    let meta = folo_world::WorldVaeMeta::from_model(&vae).unwrap();
    folo_world::save_world_vae(path, &vae, &meta, None).unwrap();
    (cfg, meta)
}

#[tokio::test]
async fn mock_world_api_contract_and_session_limit() {
    let c = Http::mock_app();
    assert!(c.has_feature(FEATURE_WORLD_MODELS).await);

    let envs: WorldEnvList = c.get("/api/world/envs").await;
    assert_eq!(envs.envs.iter().map(|e| e.id.as_str()).collect::<Vec<_>>(), ["arena", "breakout", "drive"]);
    assert!(
        matches!(envs.envs[0].action_space, WorldActionSpace::Discrete { ref names } if names.len() == 9)
    );
    assert!(matches!(envs.envs[2].action_space, WorldActionSpace::Continuous { dim: 2, .. }));

    // Interactive sessions: bad base64, continuous action bounds, and 16-session cap.
    let bad_b64 =
        json!({ "model_id": "wm_arena", "init": { "kind": "frame_base64", "png_base64": "!!!not-b64!!!" } });
    c.err_post("/api/world/sessions", bad_b64, 400, "invalid_body").await;
    let drive = c.session(env_session("wm_drive", "drive", 1, json!({}))).await;
    assert_eq!(c.step(&drive, json!({ "action": [0.25, 0.8] })).await.step, 1);
    c.err_post(
        &format!("/api/world/sessions/{}/step", drive.id),
        json!({ "action": [2.5, 0.0] }),
        400,
        "invalid_action",
    )
    .await;

    let mut ids = vec![drive.id];
    for i in 1..16 {
        ids.push(c.session(env_session("wm_arena", "arena", i, json!({}))).await.id);
    }
    c.err_post(
        "/api/world/sessions",
        env_session("wm_arena", "arena", 999, json!({})),
        409,
        "world_session_limit",
    )
    .await;
    for id in &ids {
        c.del_session(id).await;
    }
    c.err_get(&format!("/api/world/sessions/{}", ids[0]), 404, "world_session_not_found").await;
}

#[tokio::test]
async fn world_rl_lab_validation_recovery_cancel_and_shutdown() {
    let route = "/api/world/rl/experiments";
    let valid = json!({"environment":"breakout", "seed":42, "iterations":8});
    let demo = Http::mock_app();
    assert!(!demo.has_feature(FEATURE_WORLD_RL).await);
    demo.err_post(route, valid.clone(), 501, "not_implemented").await;

    let (_dir, store, c) = real_world("world-rl-lab");
    assert!(c.has_feature(FEATURE_WORLD_RL).await);
    c.err_post(route, merge(valid.clone(), json!({"environment":"drive"})), 400, "invalid_body").await;
    c.err_post(route, merge(valid, json!({"iterations":33})), 400, "invalid_config").await;
    c.err_get(&format!("{route}/missing"), 404, "world_rl_not_found").await;

    // 1. Admitted job recovery by client request_id without duplicate worker.
    let cfg = json!({"environment":"arena", "seed":42, "iterations":1});
    let id = "2a5f301138e229704f09870e670d8dd2";
    let start = format!("{route}?request_id={id}");
    c.err_post(&format!("{route}?request_id=short"), cfg.clone(), 400, "invalid_config").await;
    let _: WorldRlExperiment = c.created(&start, cfg.clone()).await;
    let uri = format!("{route}/{id}");
    assert_eq!(c.get::<WorldRlExperiment>(&uri).await.config.seed, 42);
    c.err_post(&start, cfg, 400, "invalid_config").await;
    let _: WorldRlExperiment = c.ok(common::empty_req("DELETE", &uri)).await;
    wait_async("drain RL Lab #1", Duration::from_secs(10), || async {
        c.get::<WorldRlExperiment>(&uri).await.phase.is_terminal().then_some(())
    })
    .await;

    // 2. Pollable & idempotent cancellation.
    let created: WorldRlExperiment =
        c.created(route, json!({"environment":"breakout", "seed":u32::MAX, "iterations":32})).await;
    let cancel_uri = format!("{route}/{}", created.id);
    let cancel = || common::empty_req("DELETE", &cancel_uri);
    let req: WorldRlExperiment = c.ok(cancel()).await;
    assert!(req.phase == WorldRlPhase::Cancelling || req.phase.is_terminal());
    let final_state = wait_async("stop RL Lab", Duration::from_secs(10), || async {
        let cur: WorldRlExperiment = c.get(&cancel_uri).await;
        cur.phase.is_terminal().then_some(cur)
    })
    .await;
    assert!(matches!(final_state.phase, WorldRlPhase::Cancelled | WorldRlPhase::Completed));
    assert_eq!(c.ok::<WorldRlExperiment>(cancel()).await, final_state);

    // 3. Store shutdown drains an active training worker and rejects subsequent submissions with 503.
    let shut_cfg = json!({"environment":"arena", "seed":42, "iterations":32});
    let active: WorldRlExperiment = c.created(route, shut_cfg.clone()).await;
    let shut_uri = format!("{route}/{}", active.id);
    let phase = wait_async("RL Lab fitting", Duration::from_secs(10), || async {
        let cur: WorldRlExperiment = c.get(&shut_uri).await;
        (cur.phase != WorldRlPhase::Collecting).then_some(cur.phase)
    })
    .await;
    assert!(!phase.is_terminal(), "expected active training, got {phase:?}");
    tokio::task::spawn_blocking(move || store.shutdown()).await.unwrap();
    let stopped: WorldRlExperiment = c.get(&shut_uri).await;
    assert!(stopped.phase == WorldRlPhase::Cancelled && stopped.report.is_none());
    c.err_post(route, shut_cfg, 503, "shutting_down").await;
}

#[tokio::test]
async fn real_store_world_end_to_end_cpu() {
    let (_dir, store, c) = real_world("world-real-e2e");

    assert!(c.has_feature(FEATURE_WORLD_MODELS).await);
    let ds = synth_world(&c, "tiny-arena", "arena", json!({})).await;
    assert_eq!(
        (ds.format, ds.episodes, ds.splits.train, ds.splits.val),
        (WorldDatasetFormat::Packed, 3, 2, 1)
    );
    assert!(ds.stats.as_ref().unwrap().frames > 0);
    assert_eq!(c.wds_get(&ds.id).await.stats.unwrap().episodes, 3);

    let eps: WorldEpisodePage = c.get(&format!("/api/world/datasets/{}/episodes", ds.id)).await;
    let ep_id = &eps.episodes[0].id;
    let ep: WorldEpisodeDetail = c.get(&format!("/api/world/datasets/{}/episodes/{ep_id}", ds.id)).await;
    assert_eq!((eps.total, ep.frames, ep.actions.len()), (3, 6, 5));

    let (fh, fbytes) = c.bytes(&ep.frame_urls[0]).await;
    let etag = hdr(&fh, header::ETAG).to_string();
    assert!(fbytes.starts_with(b"\x89PNG") && !etag.starts_with("W/"));
    c.check_304(&ep.frame_urls[0], &etag, false).await;

    let reg: WorldDataset = c
        .created(
            "/api/world/datasets",
            json!({ "name": "re-registered", "path": ds.path, "format": "packed" }),
        )
        .await;
    assert_eq!(reg.episodes, 3);
    c.wds_del(&reg.id).await;
    c.err_post("/api/world/datasets", json!({ "path": ds.path, "format": "bogus" }), 400, "unknown_format")
        .await;

    let run = start_world_run(&c, &ds.id, json!({ "name": "e2e-arena", "arch": "folo-world-n", "solver": "euler", "seed": 3, "predict_reward": true, "predict_done": true })).await;
    let mut sse = c.wrun_sse(&run.id).await;
    let seen = sse.until_status(Duration::from_secs(60), &["completed", "failed", "stopped"]).await;
    assert_eq!(seen.last().unwrap().1["status"].as_str(), Some("completed"), "SSE events: {seen:?}");
    for kind in ["step", "epoch", "sample"] {
        assert!(seen.iter().any(|(n, _)| n == kind), "missing {kind}");
    }

    let model_id = c.wrun_get(&run.id).await.model_id.expect("completed run must register model_id");
    let metrics = c.wrun_metrics(&run.id).await;
    let samples = c.wrun_samples(&run.id).await;
    assert!(
        !metrics.steps.is_empty()
            && metrics.epochs.len() == 1
            && samples.epoch == 1
            && c.bytes(&samples.samples[0].filmstrip_url).await.1.starts_with(b"\x89PNG")
    );

    assert_eq!(c.eval_episode(&model_id, 9).await.rollout.len(), 2);
    assert!(c.wmodel_get(&model_id).await.eval.is_some());
    c.err_post(
        &format!("/api/world/models/{model_id}/export"),
        json!({ "format": "onnx" }),
        501,
        "not_implemented",
    )
    .await;
    let exp = c.wmodel_export(&model_id, "folo-f16").await;
    assert!(exp.format == WorldExportFormat::FoloF16 && Path::new(&exp.path).is_file());

    let (wh, wbytes) = c.bytes(&format!("/api/world/models/{model_id}/weights")).await;
    assert_eq!(hdr(&wh, header::CONTENT_TYPE), "application/octet-stream");
    assert_eq!(folo_world::load_world_weights_from_bytes(wbytes).unwrap().1.model.image_size, [32, 32]);
    let exported = c.wmodels().await.into_iter().find(|m| m.run_id.is_none()).unwrap();
    c.wmodel_del(&exported.id).await;

    // Interactive session: dataset_frame init, step, non-mutating rollout (none + base64), reset, delete.
    let sess = c.session(json!({
        "model_id": model_id, "init": { "kind": "dataset_frame", "dataset_id": ds.id, "episode_id": ep_id, "frame": 1 },
        "denoise_steps": 1, "seed": 55, "format": "url"
    })).await;
    let (_, init_frame_bytes) = c.bytes(sess.frame.url.as_deref().unwrap()).await;
    assert!(sess.step == 0 && init_frame_bytes.starts_with(b"\x89PNG"));
    c.err_post(
        &format!("/api/world/sessions/{}/step", sess.id),
        json!({ "action": 999 }),
        400,
        "invalid_action",
    )
    .await;

    let step1 = c.step(&sess, json!({ "action": 1, "steps": 1, "format": "url" })).await;
    assert!(
        step1.step == 1
            && step1.reward.is_some()
            && step1.done.is_some()
            && step1.frame.url.as_deref().unwrap().ends_with("/frames/1")
    );

    let roll = c
        .rollout(&sess, json!({ "branches": [[2, 3], [4, 5]], "denoise_steps": 1, "format": "base64" }))
        .await;
    assert_eq!((roll.start_step, roll.branches.len(), roll.branches[0].frames.len()), (1, 2, 2));
    let expected_b0_f0 = roll.branches[0].frames[0].png_base64.clone().unwrap();
    assert!(
        c.bytes(&format!("/api/world/sessions/{}/frames/1", sess.id))
            .await
            .1
            .starts_with(b"\x89PNG\r\n\x1a\n")
    );
    assert_eq!(c.live_session(&sess).await.step, 1);

    let step2 = c.step(&sess, json!({ "action": 2, "denoise_steps": 1, "format": "base64" })).await;
    assert_eq!((step2.step, step2.frame.png_base64.as_deref()), (2, Some(expected_b0_f0.as_str())));

    let reset_sess = c.reset_from_png(&sess, &png_bytes(9, 32, 32), "url").await;
    assert_ne!(c.bytes(reset_sess.frame.url.as_deref().unwrap()).await.1, init_frame_bytes);
    assert_eq!(
        c.bytes(c.reset(&sess, json!({ "format": "url" })).await.frame.url.as_deref().unwrap()).await.1,
        init_frame_bytes
    );

    c.del_session(&sess.id).await;
    c.err_get(&format!("/api/world/sessions/{}", sess.id), 404, "world_session_not_found").await;
    drop(store);
}

#[tokio::test]
async fn real_store_recovers_stale_world_runs_on_restart() {
    let dir = TestDir::new("world-real-recovery");
    let runs_root = dir.join("world/runs");
    for (id, status) in [("wrun_stale1", "running"), ("wrun_stale3", "stopping")] {
        let rdir = runs_root.join(id);
        std::fs::create_dir_all(&rdir).unwrap();
        let body = json!({
            "run": {
                "id": id, "name": id, "status": status, "config": { "dataset_id": "wds_x" },
                "created": "2026-11-01T00:00:00Z", "started": null, "finished": null,
                "epoch": 0, "epochs": 1, "step": 0, "steps_per_epoch": 1,
                "eta_s": null, "best": null, "device": "cpu", "model_id": null, "error": null
            },
            "dataset_path": ""
        });
        std::fs::write(rdir.join("run.json"), body.to_string()).unwrap();
    }

    let (c, _store) = Http::real_cpu(&dir);
    for (id, want, code) in
        [("wrun_stale1", RunStatus::Failed, Some("interrupted")), ("wrun_stale3", RunStatus::Stopped, None)]
    {
        let r = c.wrun_get(id).await;
        assert_eq!((r.status, r.error_code.as_deref()), (want, code));
    }
    assert_eq!(
        c.send(common::get_req("/api/world/runs/wrun_stale1/samples/missing.txt")).await.0,
        StatusCode::NOT_FOUND
    );
}
