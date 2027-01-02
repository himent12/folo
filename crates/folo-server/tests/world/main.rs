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

pub(crate) fn real_world(tag: &str) -> (TestDir, Arc<RealStore>, Http) {
    let dir = TestDir::new(tag);
    let store = Arc::new(RealStore::open(dir.to_path_buf()).device("cpu").tiny_world_scale(true));
    let c = Http::from_store(store.clone() as Arc<dyn Store>);
    (dir, store, c)
}

pub(crate) async fn synth_world(c: &Http, name: &str, env: &str, extra: Value) -> WorldDataset {
    let body = merge(
        json!({
            "name": name,
            "env": env,
            "episodes": 3,
            "steps": 5,
            "resolution": 32,
            "val_fraction": 0.34,
            "seed": 17
        }),
        extra,
    );
    c.created("/api/world/datasets/synthetic", body).await
}

pub(crate) async fn start_world_run(c: &Http, ds_id: &str, extra: Value) -> WorldRun {
    let body = merge(
        json!({
            "dataset_id": ds_id,
            "epochs": 1,
            "batch": 4,
            "imgsz": 32,
            "context_frames": 2,
            "rollout_horizon": 2,
            "denoise_steps": 1,
            "device": "cpu"
        }),
        extra,
    );
    c.created("/api/world/runs", body).await
}

fn env_session(model_id: &str, env: &str, seed: u64, extra: Value) -> Value {
    merge(json!({ "model_id": model_id, "init": { "kind": "env_seed", "env": env, "seed": seed } }), extra)
}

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
        async fn wrun_del(&self, id: &str) => self.del(&format!("/api/world/runs/{id}")).await;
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

pub(crate) async fn wait_wrun(c: &Http, id: &str, what: &str, pred: impl Fn(&WorldRun) -> bool) -> WorldRun {
    wait_async(what, Duration::from_secs(60), || async {
        let cur = c.wrun_get(id).await;
        pred(&cur).then_some(cur)
    })
    .await
}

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
async fn mock_world_envs_datasets_runs_models_and_errors() {
    let c = Http::mock_app();

    assert!(c.get::<Health>("/api/health").await.features.iter().any(|f| f == FEATURE_WORLD_MODELS));
    assert!(c.has_feature(FEATURE_WORLD_MODELS).await);

    let envs: WorldEnvList = c.get("/api/world/envs").await;
    assert_eq!(envs.envs.iter().map(|e| e.id.as_str()).collect::<Vec<_>>(), ["arena", "breakout", "drive"]);
    assert!(
        matches!(envs.envs[0].action_space, WorldActionSpace::Discrete { ref names } if names.len() == 9)
    );
    assert!(matches!(envs.envs[2].action_space, WorldActionSpace::Continuous { dim: 2, .. }));

    let list: WorldDatasetList = c.get("/api/world/datasets").await;
    assert!(list.datasets.len() == 3 && list.datasets.iter().all(|d| d.stats.is_none()));

    c.err_get("/api/world/datasets/wds_missing", 404, "world_dataset_not_found").await;
    c.err_post(
        "/api/world/datasets",
        json!({ "path": "nonexistent", "format": "future_format" }),
        400,
        "unknown_format",
    )
    .await;
    c.err_posts(
        "/api/world/datasets/synthetic",
        &[
            (
                json!({ "name": "bad", "env": "nope", "episodes": 2, "steps": 4, "resolution": 32 }),
                404,
                "world_env_not_found",
                "",
            ),
            (
                json!({ "name": "bad", "env": "arena", "episodes": 0, "steps": 4, "resolution": 32 }),
                400,
                "invalid_body",
                "",
            ),
        ],
    )
    .await;

    let synth = synth_world(
        &c,
        "mock-arena",
        "arena",
        json!({ "episodes": 5, "steps": 6, "val_fraction": 0.4, "seed": 7 }),
    )
    .await;
    assert_eq!((synth.episodes, synth.splits.train, synth.splits.val), (5, 3, 2));
    assert_eq!(c.wds_get(&synth.id).await.stats.unwrap().episodes, 5);

    let page: WorldEpisodePage =
        c.get(&format!("/api/world/datasets/{}/episodes?split=val&offset=0&limit=10", synth.id)).await;
    assert!(
        page.total == 2 && page.episodes.len() == 2 && page.episodes.iter().all(|e| e.split == Split::Val)
    );

    let ep_id = &page.episodes[0].id;
    let ep: WorldEpisodeDetail = c.get(&format!("/api/world/datasets/{}/episodes/{ep_id}", synth.id)).await;
    assert!(
        ep.frames >= 2
            && ep.actions.len() + 1 == ep.frames as usize
            && ep.frame_urls.len() == ep.frames as usize
    );
    c.err_get(
        &format!("/api/world/datasets/{}/episodes/no_such_ep", synth.id),
        404,
        "world_episode_not_found",
    )
    .await;

    let (fh, fbytes) = c.bytes(&ep.frame_urls[0]).await;
    let etag = hdr(&fh, header::ETAG).to_string();
    assert!(
        fbytes.starts_with(b"\x89PNG")
            && hdr(&fh, header::CONTENT_TYPE) == "image/png"
            && !etag.starts_with("W/")
    );
    assert!(hdr(&fh, header::CACHE_CONTROL).contains("immutable"));
    c.check_304(&ep.frame_urls[0], &etag, false).await;

    c.err_posts(
        "/api/world/runs",
        &[
            (json!({ "dataset_id": synth.id, "arch": "folo-world-future" }), 400, "invalid_config", ""),
            (json!({ "dataset_id": synth.id, "solver": "rk4" }), 400, "invalid_config", ""),
            (json!({ "dataset_id": "wds_none" }), 404, "world_dataset_not_found", ""),
        ],
    )
    .await;

    let run = start_world_run(
        &c,
        &synth.id,
        json!({ "name": "mock-train", "epochs": 2, "batch": 2, "denoise_steps": 2 }),
    )
    .await;
    let mut sse = c.wrun_sse(&run.id).await;
    let events = sse.until_status(Duration::from_secs(10), &["completed", "failed", "stopped"]).await;
    assert_eq!(events.last().unwrap().1["status"], "completed");

    let finished = c.wrun_get(&run.id).await;
    assert!(finished.status == RunStatus::Completed && finished.model_id.is_some());
    c.err_post(&format!("/api/world/runs/{}/stop", run.id), json!({}), 409, "world_run_not_active").await;

    let metrics = c.wrun_metrics(&run.id).await;
    assert!(!metrics.steps.is_empty() && metrics.epochs.len() == 2);

    let samples = c.wrun_samples(&run.id).await;
    assert_eq!((samples.epoch, samples.samples.len()), (2, 1));
    assert!(c.bytes(&samples.samples[0].filmstrip_url).await.1.starts_with(b"\x89PNG"));

    c.wrun_del(&run.id).await;
    c.err_get(&format!("/api/world/runs/{}", run.id), 404, "world_run_not_found").await;

    let long_run: WorldRun =
        c.created("/api/world/runs", json!({ "dataset_id": synth.id, "epochs": 200, "device": "cpu" })).await;
    c.err_del(&format!("/api/world/runs/{}", long_run.id), 409, "world_run_active").await;
    let stopped = c.wrun_stop(&long_run.id).await;
    assert!(matches!(stopped.status, RunStatus::Stopping | RunStatus::Stopped));
    wait_wrun_done(&c, &long_run.id).await;
    c.wrun_del(&long_run.id).await;

    assert!(c.wmodels().await.len() >= 3);
    c.err_get("/api/world/models/wm_missing", 404, "world_model_not_found").await;

    let eval: WorldEvalReport =
        c.post_ok("/api/world/models/wm_arena/eval", json!({ "rollout_horizon": 3 })).await;
    assert!(eval.rollout.len() == 3 && eval.psnr_1step.is_some());

    c.err_post("/api/world/models/wm_arena/export", json!({ "format": "onnx" }), 501, "not_implemented")
        .await;
    let exp = c.wmodel_export("wm_arena", "folo-f16").await;
    assert!(exp.format == WorldExportFormat::FoloF16 && exp.bytes > 0);

    let (wh, wbytes) = c.bytes("/api/world/models/wm_arena/weights").await;
    assert_eq!(hdr(&wh, header::CONTENT_TYPE), "application/octet-stream");
    assert_eq!(folo_world::load_world_weights_from_bytes(wbytes).unwrap().1.family, folo_world::WORLD_FAMILY);

    c.wds_del(&synth.id).await;
    c.err_get(&format!("/api/world/datasets/{}", synth.id), 404, "world_dataset_not_found").await;
}

#[tokio::test]
async fn mock_world_interactive_sessions_non_mutating_rollout_and_limit() {
    let c = Http::mock_app();
    let sess = c.session(env_session("wm_arena", "arena", 42, json!({ "seed": 11, "format": "url" }))).await;
    assert_eq!(sess.step, 0);
    assert!(c.bytes(sess.frame.url.as_deref().unwrap()).await.1.starts_with(b"\x89PNG"));

    let step_uri = format!("/api/world/sessions/{}/step", sess.id);
    c.err_posts(
        &step_uri,
        &[
            (json!({ "action": 99 }), 400, "invalid_action", ""),
            (json!({ "action": [0.1, 0.2] }), 400, "invalid_action", ""),
        ],
    )
    .await;

    let st1 = c.step(&sess, json!({ "action": 1, "steps": 2, "format": "base64" })).await;
    assert!(st1.step == 2 && st1.frame.png_base64.is_some() && st1.reward.is_some() && st1.done.is_some());

    let rollout =
        c.rollout(&sess, json!({ "branches": [[2, 2], [4, 4]], "seed": 123, "format": "base64" })).await;
    assert_eq!((rollout.start_step, rollout.branches.len(), rollout.branches[0].frames.len()), (2, 2, 2));
    let b0_step1 = rollout.branches[0].frames[0].png_base64.as_ref().unwrap();
    assert_ne!(b0_step1, rollout.branches[1].frames[0].png_base64.as_ref().unwrap());
    assert_eq!(c.live_session(&sess).await.step, 2);
    let live_step = c.step(&sess, json!({ "action": 2, "format": "base64" })).await;
    assert_eq!((live_step.step, live_step.frame.png_base64.as_deref()), (3, Some(b0_step1.as_str())));

    let reset = c.reset_from_png(&sess, &png_bytes(5, 64, 64), "none").await;
    assert!(reset.step == 0 && reset.frame.url.is_none() && reset.frame.png_base64.is_none());

    c.err_posts(
        "/api/world/sessions",
        &[
            (json!({ "model_id": "wm_arena", "init": { "kind": "frame_base64", "png_base64": "!!!not-b64!!!" } }), 400, "invalid_body", ""),
            (json!({ "model_id": "wm_arena", "init": { "kind": "frame_base64", "png_base64": BASE64.encode(b"not-a-png") } }), 400, "invalid_body", ""),
        ],
    )
    .await;

    let drive = c.session(env_session("wm_drive", "drive", 1, json!({}))).await;
    assert_eq!(c.step(&drive, json!({ "action": [0.25, 0.8] })).await.step, 1);
    c.err_post(
        &format!("/api/world/sessions/{}/step", drive.id),
        json!({ "action": [2.5, 0.0] }),
        400,
        "invalid_action",
    )
    .await;

    let mut extra_ids = vec![sess.id.clone(), drive.id];
    for i in 2..16 {
        let s = c.session(env_session("wm_arena", "arena", i, json!({}))).await;
        extra_ids.push(s.id);
    }
    let overflow = env_session("wm_arena", "arena", 999, json!({}));
    c.err_post("/api/world/sessions", overflow, 409, "world_session_limit").await;
    for id in extra_ids {
        c.del_session(&id).await;
    }
    c.err_get(&format!("/api/world/sessions/{}", sess.id), 404, "world_session_not_found").await;
}

#[tokio::test]
async fn lab_requires_its_own_capability_and_refuses_unbounded_inputs() {
    let route = "/api/world/rl/experiments";
    let valid = json!({"environment":"breakout", "seed":42, "iterations":8});
    let demo = Http::mock_app();
    assert!(!demo.has_feature(FEATURE_WORLD_RL).await);
    demo.err_post(route, valid.clone(), 501, "not_implemented").await;

    let (_dir, _store, c) = real_world("world-rl-api");
    assert!(c.has_feature(FEATURE_WORLD_RL).await);
    c.err_post(route, json!(["arena", 42, 1]), 400, "invalid_body").await;
    for extra in [
        json!({"seed": -1}),
        json!({"seed": 4294967296_u64}),
        json!({"environment":"drive"}),
        json!({"environment":{"arena": null}}),
        json!({"dataset":"/tmp"}),
        json!({"command":"train"}),
        json!({"iterations":1.5}),
    ] {
        c.err_post(route, merge(valid.clone(), extra), 400, "invalid_body").await;
    }
    c.err_post(route, json!({"padding":".".repeat(1024)}), 413, "payload_too_large").await;
    c.err_post(route, merge(valid, json!({"iterations":33})), 400, "invalid_config").await;
    c.err_get(&format!("{route}/missing"), 404, "world_rl_not_found").await;
    c.err_del(&format!("{route}/missing"), 404, "world_rl_not_found").await;
}

#[tokio::test]
async fn lab_recovers_an_admitted_job_by_client_id_without_starting_a_second_worker() {
    let (_dir, _store, c) = real_world("world-rl-recovery");
    let route = "/api/world/rl/experiments";
    let config = json!({"environment":"arena", "seed":42, "iterations":1});
    let id = "2a5f301138e229704f09870e670d8dd2";
    let start = format!("{route}?request_id={id}");
    for bad in ["", "short", "xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx"] {
        c.err_post(&format!("{route}?request_id={bad}"), config.clone(), 400, "invalid_config").await;
    }
    let _: WorldRlExperiment = c.created(&start, config.clone()).await;
    let uri = format!("{route}/{id}");
    let found: WorldRlExperiment = c.get(&uri).await;
    assert_eq!(found.id, id);
    assert_eq!(found.config.seed, 42);
    c.err_post(&start, config, 400, "invalid_config").await;
    let _: WorldRlExperiment = c.ok(common::empty_req("DELETE", &uri)).await;
}

#[tokio::test]
async fn lab_store_shutdown_drains_a_running_training_worker() {
    let (_dir, store, c) = real_world("world-rl-shutdown");
    let route = "/api/world/rl/experiments";
    let config = json!({"environment":"arena", "seed":42, "iterations":32});
    let created: WorldRlExperiment = c.created(route, config.clone()).await;
    let uri = format!("{route}/{}", created.id);
    // Wait for the real worker to begin fitting before taking the same shutdown
    // path as Server::serve. No separate cancellation request is sent.
    let phase = wait_async("RL Lab fitting", Duration::from_secs(10), || async {
        let cur: WorldRlExperiment = c.get(&uri).await;
        (cur.phase != WorldRlPhase::Collecting).then_some(cur.phase)
    })
    .await;
    assert!(!phase.is_terminal(), "expected active training, got {phase:?}");
    tokio::task::spawn_blocking(move || store.shutdown()).await.unwrap();
    let stopped: WorldRlExperiment = c.get(&uri).await;
    assert_eq!(stopped.phase, WorldRlPhase::Cancelled);
    assert!(stopped.report.is_none());
    c.err_post(route, config, 503, "shutting_down").await;
}

#[tokio::test]
async fn lab_cancellation_is_pollable_and_idempotent() {
    let (_dir, _store, c) = real_world("world-rl-cancel");
    let route = "/api/world/rl/experiments";
    let created: WorldRlExperiment =
        c.created(route, json!({"environment":"breakout", "seed":u32::MAX, "iterations":32})).await;
    assert_eq!(created.phase, WorldRlPhase::Collecting);
    assert_eq!(created.config.seed, u32::MAX);
    let uri = format!("{route}/{}", created.id);
    let cancel = || common::empty_req("DELETE", &uri);
    let request: WorldRlExperiment = c.ok(cancel()).await;
    assert_eq!(request.id, created.id);
    assert!(request.phase == WorldRlPhase::Cancelling || request.phase.is_terminal());
    let final_state = wait_async("stop RL Lab", Duration::from_secs(10), || async {
        let cur: WorldRlExperiment = c.get(&uri).await;
        cur.phase.is_terminal().then_some(cur)
    })
    .await;
    // A terminal experiment is immutable, including one that won the race with DELETE.
    if request.phase == WorldRlPhase::Cancelling {
        assert_eq!(final_state.phase, WorldRlPhase::Cancelled);
    }
    assert!(matches!(final_state.phase, WorldRlPhase::Cancelled | WorldRlPhase::Completed));
    assert_eq!(final_state.report.is_some(), final_state.phase == WorldRlPhase::Completed);
    assert_eq!(c.ok::<WorldRlExperiment>(cancel()).await, final_state);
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

    let ds_list: WorldDatasetList = c.get("/api/world/datasets").await;
    assert!(ds_list.datasets.len() == 1 && ds_list.datasets[0].stats.is_none());
    assert_eq!(c.wds_get(&ds.id).await.stats.unwrap().episodes, 3);

    let eps: WorldEpisodePage = c.get(&format!("/api/world/datasets/{}/episodes", ds.id)).await;
    assert_eq!(eps.total, 3);
    let ep_id = &eps.episodes[0].id;
    let ep: WorldEpisodeDetail = c.get(&format!("/api/world/datasets/{}/episodes/{ep_id}", ds.id)).await;
    assert_eq!((ep.frames, ep.actions.len()), (6, 5));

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

    let run = start_world_run(
        &c,
        &ds.id,
        json!({ "name": "e2e-arena", "arch": "folo-world-n", "solver": "euler", "seed": 3, "predict_reward": true, "predict_done": true }),
    )
    .await;
    let mut sse = c.wrun_sse(&run.id).await;
    let seen = sse.until_status(Duration::from_secs(60), &["completed", "failed", "stopped"]).await;
    assert_eq!(seen.last().unwrap().1["status"].as_str(), Some("completed"), "SSE events: {seen:?}");
    for kind in ["step", "epoch", "sample"] {
        assert!(seen.iter().any(|(n, _)| n == kind), "missing {kind}");
    }

    let done_run = c.wrun_get(&run.id).await;
    let model_id = done_run.model_id.expect("completed run must register model_id");
    let metrics = c.wrun_metrics(&run.id).await;
    assert!(!metrics.steps.is_empty() && metrics.epochs.len() == 1);
    let samples = c.wrun_samples(&run.id).await;
    assert_eq!((samples.epoch, samples.samples.len()), (1, 1));
    assert!(c.bytes(&samples.samples[0].filmstrip_url).await.1.starts_with(b"\x89PNG"));

    assert!(c.wmodels().await.iter().any(|m| m.id == model_id));
    let eval = c.eval_episode(&model_id, 9).await;
    assert_eq!(eval.rollout.len(), 2);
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
    c.err_get(&format!("/api/world/models/{}", exported.id), 404, "world_model_not_found").await;

    let sess = c
        .session(json!({
            "model_id": model_id,
            "init": { "kind": "dataset_frame", "dataset_id": ds.id, "episode_id": ep_id, "frame": 1 },
            "denoise_steps": 1, "seed": 55, "format": "url"
        }))
        .await;
    assert_eq!(sess.step, 0);
    let (_, init_frame_bytes) = c.bytes(sess.frame.url.as_deref().unwrap()).await;
    assert!(init_frame_bytes.starts_with(b"\x89PNG"));

    let step_uri = format!("/api/world/sessions/{}/step", sess.id);
    c.err_post(&step_uri, json!({ "action": 999 }), 400, "invalid_action").await;

    let step1 = c.step(&sess, json!({ "action": 1, "steps": 1, "format": "url" })).await;
    assert!(step1.step == 1 && step1.reward.is_some() && step1.done.is_some());
    assert!(step1.frame.url.as_deref().unwrap().ends_with("/frames/1"));
    assert!(c.bytes(step1.frame.url.as_deref().unwrap()).await.1.starts_with(b"\x89PNG"));

    // Non-url rollouts (`none`, `base64`) must not bump `frame_seq`, evict frame 1, or mutate session state.
    let mut expected_b0_f0 = String::new();
    for fmt in ["none", "base64"] {
        let roll = c
            .rollout(&sess, json!({ "branches": [[2, 3], [4, 5]], "denoise_steps": 1, "format": fmt }))
            .await;
        assert_eq!((roll.start_step, roll.branches.len(), roll.branches[0].frames.len()), (1, 2, 2));
        for b in &roll.branches {
            for f in &b.frames {
                assert!(f.url.is_none() && f.png_base64.is_some() == (fmt == "base64"));
            }
        }
        if fmt == "base64" {
            expected_b0_f0 = roll.branches[0].frames[0].png_base64.clone().unwrap();
        }
    }
    assert!(
        c.bytes(&format!("/api/world/sessions/{}/frames/1", sess.id))
            .await
            .1
            .starts_with(b"\x89PNG\r\n\x1a\n")
    );
    assert_eq!(c.live_session(&sess).await.step, 1);

    let step2 = c.step(&sess, json!({ "action": 2, "denoise_steps": 1, "format": "base64" })).await;
    assert_eq!((step2.step, step2.frame.png_base64.as_deref()), (2, Some(expected_b0_f0.as_str())));
    let step3 = c.step(&sess, json!({ "action": 1, "steps": 1 })).await;
    assert!(step3.frame.url.as_deref().unwrap().ends_with("/frames/3"));

    let reset_sess = c.reset_from_png(&sess, &png_bytes(9, 32, 32), "url").await;
    let (_, reset_png) = c.bytes(reset_sess.frame.url.as_deref().unwrap()).await;
    assert!(reset_sess.step == 0 && reset_png.starts_with(b"\x89PNG") && reset_png != init_frame_bytes);

    let restored = c.reset(&sess, json!({ "format": "url" })).await;
    assert_eq!(c.bytes(restored.frame.url.as_deref().unwrap()).await.1, init_frame_bytes);

    c.del_session(&sess.id).await;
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
    for (id, want, code) in [
        ("wrun_stale1", RunStatus::Failed, Some("interrupted")),
        ("wrun_stale2", RunStatus::Failed, Some("interrupted")),
        ("wrun_stale3", RunStatus::Stopped, None),
    ] {
        let r = c.wrun_get(id).await;
        assert_eq!((r.status, r.error_code.as_deref()), (want, code));
    }
    assert_eq!(
        c.send(common::get_req("/api/world/runs/wrun_stale1/samples/missing.txt")).await.0,
        StatusCode::NOT_FOUND
    );
}
