//! End-to-end real RL training tests on CPU (32x32, 2 iterations) across `omni`, `detect`, and `world`
//! base models, proving weight transfer, dynamics adaptation, Dyna multi-env rollouts, SSE events,
//! metrics, and loadable `omni-rl` `.folo` policy weights.

use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use folo_core::rng::Rng;
use folo_data::world::ActionSpace;
use folo_omni::load_omni_actor_critic_from_bytes;
use folo_server::api::*;
use folo_server::{RealStore, Store};
use folo_test_support::TestDir;
use folo_world::{
    FlowWorldModel, OdeSolver, WorldActionConfig, WorldModelConfig, WorldScale, WorldWeightsMeta,
    save_world_weights,
};
use serde_json::json;

use crate::{Http, Scripted, Step, TIMEOUT, common, generated_envs_reply, save_tiny_omni, wait_rl_run_done};

fn save_tiny_world(path: &Path, actions: &[&str], res: u32) {
    let space = ActionSpace::Discrete { names: actions.iter().map(|s| (*s).to_string()).collect() };
    let cfg = WorldModelConfig::new(
        WorldScale::TinyTest,
        [res, res],
        2,
        WorldActionConfig::Discrete { num_actions: actions.len() },
    )
    .with_reward_done(true);
    let model = FlowWorldModel::new(cfg.clone(), &mut Rng::seed(19)).unwrap();
    let meta = WorldWeightsMeta::new(cfg, OdeSolver::Euler, 1, Some(space)).unwrap();
    save_world_weights(path, &model, &meta, None).unwrap();
}

#[tokio::test]
async fn real_rl_training_from_omni_base_across_two_generated_envs() {
    let dir = TestDir::new("rl-train-omni");
    let claude = Scripted::new(LabelAgentId::Claude, true, vec![]);
    let store = Arc::new(
        RealStore::open(dir.to_path_buf())
            .recheck_every(Duration::ZERO)
            .device("cpu")
            .label_agents(vec![claude.clone()]),
    );
    let c = Http::from_store(store.clone() as Arc<dyn Store>);

    let omni_path = dir.join("base_omni.folo");
    save_tiny_omni(&omni_path, &["player", "star", "spike"], &["stay", "up", "down", "left", "right"], 32);
    let base: RlBaseModel =
        c.created("/api/rl/base-models", json!({ "name": "omni-tiny", "path": omni_path })).await;

    claude.script(vec![Step::Reply(generated_envs_reply(2, "player", "star", "spike", 32))]);
    let generated: GenerateRlEnvsResponse = c
        .created(
            "/api/rl/envs/generate",
            json!({
                "agent": "claude",
                "base_model_id": base.id,
                "goal": "Collect stars and evade spikes",
                "count": 2
            }),
        )
        .await;
    assert_eq!(generated.envs.len(), 2);

    let run: RlRun = c
        .created(
            "/api/rl/runs",
            json!({
                "base_model_id": base.id,
                "env_ids": [generated.envs[0].id, generated.envs[1].id],
                "preset": "fast",
                "iterations": 2,
                "episodes_per_env": 2,
                "dyna_rounds": 2,
                "horizon": 2,
                "batch_size": 4,
                "adapt_epochs": 0,
                "device": "cpu"
            }),
        )
        .await;

    let mut sse = c.sse(&format!("/api/rl/runs/{}/events", run.id)).await;
    let events = sse.until_status(TIMEOUT, &["completed", "failed", "stopped"]).await;
    assert_eq!(events.last().unwrap().1["status"].as_str(), Some("completed"), "events: {events:?}");

    let done = wait_rl_run_done(&c, &run.id).await;
    assert_eq!(done.status, RlRunStatus::Done);
    assert_eq!(done.iteration, 2);
    assert_eq!(done.env_scores.len(), 2);
    let policy_id = done.policy_id.expect("saved policy id");

    let metrics: RlRunMetrics = c.get(&format!("/api/rl/runs/{}/metrics", run.id)).await;
    assert_eq!(metrics.iterations.len(), 2);
    assert_eq!(metrics.env_scores.len(), 2);

    let (_h, bytes) = c.bytes(&format!("/api/rl/policies/{policy_id}/weights")).await;
    let (_ac, meta) = load_omni_actor_critic_from_bytes(bytes, folo_core::Device::Cpu).unwrap();
    assert!(matches!(meta.action_space, ActionSpace::Discrete { ref names } if names.len() == 5));
}

#[tokio::test]
async fn real_rl_training_from_detect_vision_model_transfers_adapts_and_saves_policy() {
    let dir = TestDir::new("rl-train-detect");
    let claude = Scripted::new(LabelAgentId::Claude, true, vec![]);
    let store = Arc::new(
        RealStore::open(dir.to_path_buf())
            .recheck_every(Duration::ZERO)
            .device("cpu")
            .label_agents(vec![claude.clone()]),
    );
    let c = Http::from_store(store.clone() as Arc<dyn Store>);

    common::save_model(dir.path(), "tiny-det", &["robot", "target", "hazard"], 64, 13, false);
    let det_path = dir.join("models").join("tiny-det.folo");
    let base: RlBaseModel =
        c.created("/api/rl/base-models", json!({ "name": "tiny-det-reg", "path": det_path })).await;
    assert_eq!(base.kind, RlBaseModelKind::Detect);

    claude.script(vec![Step::Reply(generated_envs_reply(1, "robot", "target", "hazard", 32))]);
    let generated: GenerateRlEnvsResponse = c
        .created(
            "/api/rl/envs/generate",
            json!({
                "agent": "claude",
                "base_model_id": base.id,
                "goal": "Guide robot to target",
                "count": 1,
                "resolution": [32, 32]
            }),
        )
        .await;

    let run: RlRun = c
        .created(
            "/api/rl/runs",
            json!({
                "base_model_id": base.id,
                "env_ids": [generated.envs[0].id],
                "preset": "fast",
                "iterations": 2,
                "episodes_per_env": 2,
                "dyna_rounds": 1,
                "horizon": 2,
                "batch_size": 4,
                "adapt_epochs": 1,
                "device": "cpu"
            }),
        )
        .await;

    let done = wait_rl_run_done(&c, &run.id).await;
    assert_eq!(done.status, RlRunStatus::Done, "error: {:?}", done.error);
    let transfer = done.transfer.as_ref().expect("transfer summary");
    assert_eq!(transfer.source_task, "detect");
    assert!(transfer.loaded_tensors > 0, "expected detect tensors to transfer: {transfer:?}");
    assert!(transfer.total_tensors > 0);
    let policy_id = done.policy_id.expect("policy created from detect transfer");

    let (_h, bytes) = c.bytes(&format!("/api/rl/policies/{policy_id}/weights")).await;
    let (_ac, _meta) = load_omni_actor_critic_from_bytes(bytes.clone(), folo_core::Device::Cpu).unwrap();

    // Deleting the finished run must NOT break continuing RL from `omni-rl:<policy_id>` because the
    // derived Omni backbone is persisted under `<data_dir>/rl/policies/<policy_id>.omni.folo`.
    c.del(&format!("/api/rl/runs/{}", run.id)).await;
    let owned_omni_file = dir.join("rl").join("policies").join(format!("{policy_id}.omni.folo"));
    assert!(owned_omni_file.is_file(), "expected owned parent omni file at {}", owned_omni_file.display());

    // Continuing with ranked=true on a discrete policy trained with use_q_critic=false must fail with 400.
    c.err_post(
        "/api/rl/runs",
        json!({
            "base_model_id": format!("omni-rl:{policy_id}"),
            "env_ids": [generated.envs[0].id],
            "preset": "fast",
            "iterations": 1,
            "episodes_per_env": 1,
            "dyna_rounds": 1,
            "horizon": 2,
            "batch_size": 4,
            "adapt_epochs": 0,
            "ranked": true,
            "device": "cpu"
        }),
        400,
        "invalid_config",
    )
    .await;

    // Continue RL training from `omni-rl:<policy_id>` after deleting the first run.
    // While the continuation run is queued/active, deleting `policy_id` must be refused with 409.
    let run2: RlRun = c
        .created(
            "/api/rl/runs",
            json!({
                "base_model_id": format!("omni-rl:{policy_id}"),
                "env_ids": [generated.envs[0].id],
                "preset": "fast",
                "iterations": 3,
                "episodes_per_env": 2,
                "dyna_rounds": 1,
                "horizon": 2,
                "batch_size": 4,
                "adapt_epochs": 0,
                "device": "cpu"
            }),
        )
        .await;
    // Queue a second continuation run behind run2 so policy_id stays deterministically pinned while run2 runs.
    let run3: RlRun = c
        .created(
            "/api/rl/runs",
            json!({
                "base_model_id": format!("omni-rl:{policy_id}"),
                "env_ids": [generated.envs[0].id],
                "preset": "fast",
                "iterations": 1,
                "episodes_per_env": 1,
                "dyna_rounds": 1,
                "horizon": 2,
                "batch_size": 4,
                "adapt_epochs": 0,
                "device": "cpu"
            }),
        )
        .await;
    c.err_del(&format!("/api/rl/policies/{policy_id}"), 409, "run_active").await;
    // Stop the queued run3 so the test stays fast, and let run2 finish.
    let _stopped3: RlRun = c.post(&format!("/api/rl/runs/{}/stop", run3.id), json!({})).await;
    let done2 = wait_rl_run_done(&c, &run2.id).await;
    let _done3 = wait_rl_run_done(&c, &run3.id).await;
    assert_eq!(done2.status, RlRunStatus::Done, "error: {:?}", done2.error);
    let transfer2 = done2.transfer.as_ref().expect("resumed transfer summary");
    assert_eq!(transfer2.source_task, "omni-rl");
    assert!(transfer2.loaded_tensors > 0 && transfer2.loaded_tensors == transfer2.total_tensors);
    let policy2_id = done2.policy_id.expect("continued policy id");

    // Registering a standalone `omni-rl` `.folo` file from disk (no paired parent Omni) must report
    // `ready_for_direct_rl: false`, while the server-managed policy stays `ready_for_direct_rl: true`.
    let standalone_pol = dir.join("standalone_policy.folo");
    std::fs::write(&standalone_pol, &bytes).unwrap();
    let standalone_reg: RlBaseModel =
        c.created("/api/rl/base-models", json!({ "name": "standalone-rl", "path": standalone_pol })).await;
    assert_eq!(standalone_reg.kind, RlBaseModelKind::OmniRl);
    assert!(!standalone_reg.ready_for_direct_rl);
    let all_bases: RlBaseModelList = c.get("/api/rl/base-models").await;
    assert!(all_bases.models.iter().any(|m| m.id == standalone_reg.id && !m.ready_for_direct_rl));
    assert!(
        all_bases.models.iter().any(|m| m.id == format!("omni-rl:{policy2_id}") && m.ready_for_direct_rl)
    );

    // Deleting policy 1 now succeeds, keeping `<policy1>.omni.folo` while policy 2 still references it;
    // deleting policy 2 then cleans up the orphaned `.omni.folo`.
    c.del(&format!("/api/rl/policies/{policy_id}")).await;
    assert!(owned_omni_file.is_file(), "shared parent omni must remain while policy 2 references it");
    c.del(&format!("/api/rl/policies/{policy2_id}")).await;
    assert!(!owned_omni_file.exists(), "orphaned parent omni must be removed once unreferenced");
}

#[tokio::test]
async fn real_rl_training_from_world_model_transfers_adapts_and_saves_policy() {
    let dir = TestDir::new("rl-train-world");
    let claude = Scripted::new(LabelAgentId::Claude, true, vec![]);
    let store = Arc::new(
        RealStore::open(dir.to_path_buf())
            .recheck_every(Duration::ZERO)
            .device("cpu")
            .label_agents(vec![claude.clone()]),
    );
    let c = Http::from_store(store.clone() as Arc<dyn Store>);

    let world_path = dir.join("tiny_world.folo");
    save_tiny_world(&world_path, &["stay", "up", "down", "left", "right"], 32);
    let base: RlBaseModel =
        c.created("/api/rl/base-models", json!({ "name": "tiny-world", "path": world_path })).await;
    assert_eq!(base.kind, RlBaseModelKind::World);

    claude.script(vec![Step::Reply(generated_envs_reply(1, "player", "target", "hazard", 32))]);
    let generated: GenerateRlEnvsResponse = c
        .created(
            "/api/rl/envs/generate",
            json!({
                "agent": "claude",
                "base_model_id": base.id,
                "goal": "Navigate dynamics world",
                "count": 1
            }),
        )
        .await;

    let run: RlRun = c
        .created(
            "/api/rl/runs",
            json!({
                "base_model_id": base.id,
                "env_ids": [generated.envs[0].id],
                "preset": "fast",
                "iterations": 2,
                "episodes_per_env": 2,
                "dyna_rounds": 1,
                "horizon": 2,
                "batch_size": 4,
                "adapt_epochs": 1,
                "device": "cpu"
            }),
        )
        .await;

    let done = wait_rl_run_done(&c, &run.id).await;
    assert_eq!(done.status, RlRunStatus::Done, "error: {:?}", done.error);
    let transfer = done.transfer.as_ref().expect("transfer summary");
    assert_eq!(transfer.source_task, "world");
    assert!(transfer.loaded_tensors > 0, "expected world dynamics tensors to transfer: {transfer:?}");
    let policy_id = done.policy_id.expect("policy created from world transfer");

    let (_h, bytes) = c.bytes(&format!("/api/rl/policies/{policy_id}/weights")).await;
    let (_ac, _meta) = load_omni_actor_critic_from_bytes(bytes, folo_core::Device::Cpu).unwrap();
}

fn custom_discrete_env_spec(name: &str, actions: &[&str], res: u32, max_steps: u32) -> serde_json::Value {
    json!({
        "name": name,
        "description": "Validation test env",
        "resolution": [res, res],
        "fps": 15.0,
        "max_steps": max_steps,
        "action_space": { "kind": "discrete", "names": actions },
        "theme": { "background": [20, 24, 36], "accent": [60, 88, 124], "wall_color": [96, 108, 132], "style": "grid" },
        "player": { "class_name": "player", "shape": "circle", "color": [40, 220, 245], "radius": 0.05, "speed": 0.05, "start_pos": [0.5, 0.5], "hp": 3 },
        "walls": [],
        "entities": [{
            "class_name": "target",
            "role": "target",
            "shape": "diamond",
            "color": [250, 210, 40],
            "radius": 0.05,
            "count": 2,
            "respawn": true,
            "motion": "static",
            "speed": 0.0,
            "spawn_region": "anywhere"
        }],
        "rules": {
            "step_reward": 0.0,
            "approach_class": "target",
            "approach_weight": 0.5,
            "contacts": [{ "with_class": "target", "reward": 1.0, "effect": "collect_respawn" }]
        }
    })
}

#[tokio::test]
async fn rl_run_validation_rejects_duplicates_cap_budget_action_order_and_latent_world() {
    let dir = TestDir::new("rl-validation");
    let store = Arc::new(RealStore::open(dir.to_path_buf()).recheck_every(Duration::ZERO).device("cpu"));
    let c = Http::from_store(store.clone() as Arc<dyn Store>);

    let omni_path = dir.join("base_3act.folo");
    save_tiny_omni(&omni_path, &["player", "target"], &["stay", "left", "right"], 32);
    let base: RlBaseModel =
        c.created("/api/rl/base-models", json!({ "name": "omni-3act", "path": omni_path })).await;

    let env_lr: RlEnv = c
        .created(
            "/api/rl/envs",
            json!({ "spec": custom_discrete_env_spec("LeftRight", &["stay", "left", "right"], 64, 128) }),
        )
        .await;
    let env_rl: RlEnv = c
        .created(
            "/api/rl/envs",
            json!({ "spec": custom_discrete_env_spec("RightLeft", &["stay", "right", "left"], 64, 128) }),
        )
        .await;

    // 1. Reordered discrete action names (`[stay, left, right]` vs `[stay, right, left]`) rejected
    //    both env-vs-env and base-model-vs-env.
    c.err_post(
        "/api/rl/runs",
        json!({
            "base_model_id": base.id,
            "env_ids": [env_lr.id, env_rl.id],
            "iterations": 1,
            "episodes_per_env": 1,
            "device": "cpu"
        }),
        400,
        "invalid_config",
    )
    .await;
    c.err_post(
        "/api/rl/runs",
        json!({
            "base_model_id": base.id,
            "env_ids": [env_rl.id],
            "iterations": 1,
            "episodes_per_env": 1,
            "device": "cpu"
        }),
        400,
        "invalid_config",
    )
    .await;

    // 2. Duplicate env_ids rejected with 400 invalid_config.
    let dup = c
        .err_post(
            "/api/rl/runs",
            json!({
                "base_model_id": base.id,
                "env_ids": [env_lr.id, env_lr.id],
                "iterations": 1,
                "episodes_per_env": 1,
                "device": "cpu"
            }),
            400,
            "invalid_config",
        )
        .await;
    assert!(dup.message.contains("duplicate"), "{}", dup.message);

    // 3. > 12 env_ids rejected with 400 invalid_config.
    let thirteen: Vec<String> = (0..13).map(|i| format!("rlenv_fake_{i}")).collect();
    c.err_post(
        "/api/rl/runs",
        json!({
            "base_model_id": base.id,
            "env_ids": thirteen,
            "iterations": 1,
            "episodes_per_env": 1,
            "device": "cpu"
        }),
        400,
        "invalid_config",
    )
    .await;

    // 4. Aggregate replay frame byte budget (> 256 MiB) rejected upfront with hint:
    //    4a. High episode count on 64x64 env (352 eps * 65 frames * 64*64*3 = ~279 MiB > 256 MiB).
    let oom = c
        .err_post(
            "/api/rl/runs",
            json!({
                "base_model_id": base.id,
                "env_ids": [env_lr.id],
                "iterations": 1,
                "episodes_per_env": 350,
                "device": "cpu"
            }),
            400,
            "invalid_config",
        )
        .await;
    assert!(oom.message.contains("256 MiB"), "{}", oom.message);
    assert!(oom.hint.is_some(), "expected replay-budget hint: {oom:?}");

    //    4b. High-res 512x512 Omni base model with a tiny 32x32 env must budget at 512x512!
    //        (4 + 0 + 2) * (64 + 1) * 512 * 512 * 3 = 306,708,480 bytes (~292 MiB > 256 MiB).
    let omni512_path = dir.join("base_512.folo");
    save_tiny_omni(&omni512_path, &["player", "target"], &["stay", "left", "right"], 512);
    let base512: RlBaseModel =
        c.created("/api/rl/base-models", json!({ "name": "omni-512", "path": omni512_path })).await;
    let env_tiny32: RlEnv = c
        .created(
            "/api/rl/envs",
            json!({ "spec": custom_discrete_env_spec("Tiny32", &["stay", "left", "right"], 32, 64) }),
        )
        .await;
    let oom_512 = c
        .err_post(
            "/api/rl/runs",
            json!({
                "base_model_id": base512.id,
                "env_ids": [env_tiny32.id],
                "iterations": 1,
                "episodes_per_env": 4,
                "dyna_rounds": 1,
                "device": "cpu"
            }),
            400,
            "invalid_config",
        )
        .await;
    assert!(oom_512.message.contains("256 MiB"), "{}", oom_512.message);
    assert!(oom_512.message.contains("512x512"), "{}", oom_512.message);

    //    4c. Pixel 128x128 Omni with 1 initial + 77 Dyna + 2 eval = 80 episodes in f32 (~975 MiB > 256 MiB).
    let omni128_path = dir.join("base_128.folo");
    save_tiny_omni(&omni128_path, &["player", "target"], &["stay", "left", "right"], 128);
    let base128: RlBaseModel =
        c.created("/api/rl/base-models", json!({ "name": "omni-128", "path": omni128_path })).await;
    let env_128: RlEnv = c
        .created(
            "/api/rl/envs",
            json!({ "spec": custom_discrete_env_spec("Wide128", &["stay", "left", "right"], 128, 64) }),
        )
        .await;
    let oom_dyna = c
        .err_post(
            "/api/rl/runs",
            json!({
                "base_model_id": base128.id,
                "env_ids": [env_128.id],
                "iterations": 78,
                "episodes_per_env": 1,
                "dyna_rounds": 78,
                "device": "cpu"
            }),
            400,
            "invalid_config",
        )
        .await;
    assert!(oom_dyna.message.contains("256 MiB"), "{}", oom_dyna.message);

    //    4d. A 2048-step env shares the worker's 64-step collection cap and is NOT falsely rejected.
    let env_long: RlEnv = c
        .created(
            "/api/rl/envs",
            json!({ "spec": custom_discrete_env_spec("Long2048", &["stay", "left", "right"], 32, 2048) }),
        )
        .await;
    let ok_long: RlRun = c
        .created(
            "/api/rl/runs",
            json!({
                "base_model_id": base.id,
                "env_ids": [env_long.id],
                "preset": "fast",
                "iterations": 1,
                "episodes_per_env": 1,
                "dyna_rounds": 1,
                "horizon": 2,
                "batch_size": 4,
                "device": "cpu"
            }),
        )
        .await;
    let done_long = wait_rl_run_done(&c, &ok_long.id).await;
    assert_eq!(done_long.status, RlRunStatus::Done, "error: {:?}", done_long.error);

    // 5. Latent `folo.task = "world"` checkpoint rejected cleanly at registration.
    let latent_world_path = dir.join("latent_world.folo");
    let mut lw_cfg = WorldModelConfig::new(
        WorldScale::TinyTest,
        [32, 32],
        2,
        WorldActionConfig::Discrete { num_actions: 3 },
    )
    .with_latent_channels(4)
    .with_reward_done(true);
    lw_cfg.latent_space = true;
    let lw_model = FlowWorldModel::new(lw_cfg.clone(), &mut Rng::seed(29)).unwrap();
    let lw_space = ActionSpace::Discrete { names: vec!["stay".into(), "left".into(), "right".into()] };
    let lw_meta = WorldWeightsMeta::new(lw_cfg, OdeSolver::Euler, 1, Some(lw_space)).unwrap();
    save_world_weights(&latent_world_path, &lw_model, &lw_meta, None).unwrap();

    let lw_err = c
        .err_post(
            "/api/rl/base-models",
            json!({ "name": "latent-wm", "path": latent_world_path }),
            400,
            "invalid_config",
        )
        .await;
    assert!(lw_err.message.contains("latent world models"), "{}", lw_err.message);
}

#[tokio::test]
async fn corrupt_or_deleted_detect_base_checkpoint_fails_rl_run_cleanly() {
    let dir = TestDir::new("rl-corrupt-detect");
    let store = Arc::new(RealStore::open(dir.to_path_buf()).recheck_every(Duration::ZERO).device("cpu"));
    let c = Http::from_store(store.clone() as Arc<dyn Store>);

    common::save_model(dir.path(), "vanishing-det", &["player", "target"], 64, 17, false);
    let det_path = dir.join("models").join("vanishing-det.folo");
    let base: RlBaseModel =
        c.created("/api/rl/base-models", json!({ "name": "vanishing-det", "path": det_path })).await;
    let env: RlEnv = c
        .created(
            "/api/rl/envs",
            json!({ "spec": custom_discrete_env_spec("Simple32", &["stay", "up", "down", "left", "right"], 32, 32) }),
        )
        .await;

    // Corrupt the backing `.folo` file after registration and verify the run fails cleanly
    // instead of silently training from scratch.
    std::fs::write(&det_path, b"not-a-valid-folo-checkpoint").unwrap();

    let run: RlRun = c
        .created(
            "/api/rl/runs",
            json!({
                "base_model_id": base.id,
                "env_ids": [env.id],
                "preset": "fast",
                "iterations": 1,
                "episodes_per_env": 1,
                "dyna_rounds": 1,
                "horizon": 2,
                "batch_size": 4,
                "adapt_epochs": 0,
                "device": "cpu"
            }),
        )
        .await;
    let done = wait_rl_run_done(&c, &run.id).await;
    assert_eq!(done.status, RlRunStatus::Failed, "expected failed run, got: {done:?}");
    assert!(done.error.as_deref().is_some_and(|e| !e.is_empty()), "expected error message: {done:?}");
    assert!(done.policy_id.is_none());
}
