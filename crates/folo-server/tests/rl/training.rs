//! End-to-end real RL training tests on CPU (32x32, 2 iterations) across `omni`, `detect`, and `world`
//! base models, proving weight transfer, dynamics adaptation, Dyna multi-env rollouts, SSE events,
//! metrics, policy continuation/pinning, validation, and corrupt-checkpoint error handling.

use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use folo_core::rng::Rng;
use folo_data::world::ActionSpace;
use folo_omni::load_omni_actor_critic_from_bytes;
use folo_server::RealStore;
use folo_server::api::*;
use folo_test_support::TestDir;
use folo_world::{
    FlowWorldModel, OdeSolver, WorldActionConfig, WorldModelConfig, WorldScale, WorldWeightsMeta,
    save_world_weights,
};
use serde_json::{Value, json};

use crate::{
    Http, Scripted, Step, TIMEOUT, common, generated_envs_reply, generation, save_tiny_omni, tiny_rl_run,
    wait_rl_run_done,
};

fn save_tiny_world(path: &Path, actions: &[&str], res: u32, latent: bool) {
    let space = ActionSpace::Discrete { names: actions.iter().map(|s| (*s).to_string()).collect() };
    let mut cfg = WorldModelConfig::new(
        WorldScale::TinyTest,
        [res, res],
        2,
        WorldActionConfig::Discrete { num_actions: actions.len() },
    )
    .with_reward_done(true);
    if latent {
        cfg = cfg.with_latent_channels(4);
        cfg.latent_space = true;
    }
    let model = FlowWorldModel::new(cfg.clone(), &mut Rng::seed(if latent { 29 } else { 19 })).unwrap();
    let meta = WorldWeightsMeta::new(cfg, OdeSolver::Euler, 1, Some(space)).unwrap();
    save_world_weights(path, &model, &meta, None).unwrap();
}

async fn discrete_env(c: &Http, name: &str, actions: &[&str], res: u32, max_steps: u32) -> RlEnv {
    let spec = json!({
        "name": name, "description": "Validation test env",
        "resolution": [res, res], "fps": 15.0, "max_steps": max_steps,
        "action_space": { "kind": "discrete", "names": actions },
        "theme": { "background": [20, 24, 36], "accent": [60, 88, 124], "wall_color": [96, 108, 132], "style": "grid" },
        "player": { "class_name": "player", "shape": "circle", "color": [40, 220, 245], "radius": 0.05, "speed": 0.05, "start_pos": [0.5, 0.5], "hp": 3 },
        "walls": [],
        "entities": [{ "class_name": "target", "role": "target", "shape": "diamond", "color": [250, 210, 40], "radius": 0.05, "count": 2, "respawn": true, "motion": "static", "speed": 0.0, "spawn_region": "anywhere" }],
        "rules": { "step_reward": 0.0, "approach_class": "target", "approach_weight": 0.5, "contacts": [{ "with_class": "target", "reward": 1.0, "effect": "collect_respawn" }] }
    });
    c.created("/api/rl/envs", json!({ "spec": spec })).await
}

async fn invalid_run(c: &Http, base: &RlBaseModel, envs: &[impl serde::Serialize], extra: Value) -> ApiError {
    let base_body = json!({ "base_model_id": base.id, "env_ids": envs, "iterations": 1, "episodes_per_env": 1, "device": "cpu" });
    c.err_post("/api/rl/runs", common::merge(base_body, extra), 400, "invalid_config").await
}

#[tokio::test]
async fn real_rl_training_across_omni_world_detect_continuation_and_corrupt_checkpoint() {
    let dir = TestDir::new("rl-train-all");
    let claude = Scripted::new(LabelAgentId::Claude, true, vec![]);
    let store = Arc::new(
        RealStore::open(dir.to_path_buf())
            .recheck_every(Duration::ZERO)
            .device("cpu")
            .label_agents(vec![claude.clone()]),
    );
    let c = Http::from_store(store);
    let transfer_cfg = json!({ "iterations": 2, "episodes_per_env": 2, "adapt_epochs": 1 });

    // 1. Omni base model across two generated envs + SSE stream + metrics + policy weights.
    let omni_path = dir.join("base_omni.folo");
    save_tiny_omni(&omni_path, &["player", "star", "spike"], &["stay", "up", "down", "left", "right"], 32);
    let omni_base = c.register_base("omni-tiny", &omni_path).await;
    claude.script(vec![Step::Reply(generated_envs_reply(2, "player", "star", "spike", 32))]);
    let g_omni = c.generate_envs("claude", &omni_base.id, "Collect stars", 2).await;
    let omni_run = c
        .start_rl(
            &omni_base.id,
            &[&g_omni.envs[0].id, &g_omni.envs[1].id],
            json!({ "iterations": 2, "episodes_per_env": 2, "dyna_rounds": 2, "adapt_epochs": 0 }),
        )
        .await;
    let mut sse = c.rl_sse(&omni_run.id).await;
    assert_eq!(
        sse.until_status(TIMEOUT, &["completed", "failed", "stopped"]).await.last().unwrap().1["status"],
        "completed"
    );
    let done = wait_rl_run_done(&c, &omni_run.id).await;
    assert_eq!(
        (
            done.status,
            done.iteration,
            done.env_scores.len(),
            c.rl_metrics(&omni_run.id).await.iterations.len()
        ),
        (RlRunStatus::Done, 2, 2, 2)
    );
    let (_, meta) = load_omni_actor_critic_from_bytes(
        c.bytes(&format!("/api/rl/policies/{}/weights", done.policy_id.unwrap())).await.1,
        folo_core::Device::Cpu,
    )
    .unwrap();
    assert!(matches!(meta.action_space, ActionSpace::Discrete { ref names } if names.len() == 5));

    // 2. World base model transfer & dynamics adaptation.
    let world_path = dir.join("tiny_world.folo");
    save_tiny_world(&world_path, &["stay", "up", "down", "left", "right"], 32, false);
    let world_base = c.register_base("tiny-world", &world_path).await;
    assert_eq!(world_base.kind, RlBaseModelKind::World);
    claude.script(vec![Step::Reply(generated_envs_reply(1, "player", "target", "hazard", 32))]);
    let g_world = c.generate_envs("claude", &world_base.id, "Navigate world", 1).await;
    let w_done = wait_rl_run_done(
        &c,
        &c.start_rl(&world_base.id, &[&g_world.envs[0].id], transfer_cfg.clone()).await.id,
    )
    .await;
    assert_eq!(
        (w_done.status, w_done.transfer.as_ref().unwrap().source_task.as_str()),
        (RlRunStatus::Done, "world")
    );
    assert!(w_done.transfer.unwrap().loaded_tensors > 0);
    let _ = load_omni_actor_critic_from_bytes(
        c.bytes(&format!("/api/rl/policies/{}/weights", w_done.policy_id.unwrap())).await.1,
        folo_core::Device::Cpu,
    )
    .unwrap();

    // 3. Detect base model transfer, owned `.omni.folo` persistence after run delete, continuation from `omni-rl:<id>`,
    //    409 active-policy pinning, standalone policy registration, refcount cleanup, and corrupt-file failure.
    let det_path = common::save_model(dir.path(), "tiny-det", &["robot", "target", "hazard"], 64, 13, false);
    let det_base = c.register_base("tiny-det-reg", &det_path).await;
    assert_eq!(det_base.kind, RlBaseModelKind::Detect);
    claude.script(vec![Step::Reply(generated_envs_reply(1, "robot", "target", "hazard", 32))]);
    let mut req = generation("claude", &det_base.id, "Guide robot", 1);
    req["resolution"] = json!([32, 32]);
    let g_det: GenerateRlEnvsResponse = c.created("/api/rl/envs/generate", req).await;
    let envs = [g_det.envs[0].id.as_str()];
    let run = c.start_rl(&det_base.id, &envs, transfer_cfg).await;
    let done = wait_rl_run_done(&c, &run.id).await;
    let tr = done.transfer.as_ref().unwrap();
    assert!(done.status == RlRunStatus::Done && tr.source_task == "detect" && tr.loaded_tensors > 0);
    let policy_id = done.policy_id.unwrap();
    let (_, bytes) = c.bytes(&format!("/api/rl/policies/{policy_id}/weights")).await;
    let _ = load_omni_actor_critic_from_bytes(bytes.clone(), folo_core::Device::Cpu).unwrap();

    c.del(&format!("/api/rl/runs/{}", run.id)).await;
    let owned_omni = dir.join("rl/policies").join(format!("{policy_id}.omni.folo"));
    assert!(owned_omni.is_file());

    let policy = format!("omni-rl:{policy_id}");
    c.err_post(
        "/api/rl/runs",
        tiny_rl_run(&policy, &envs, json!({ "adapt_epochs": 0, "ranked": true })),
        400,
        "invalid_config",
    )
    .await;

    let run2 = c
        .start_rl(&policy, &envs, json!({ "iterations": 3, "episodes_per_env": 2, "adapt_epochs": 0 }))
        .await;
    let run3 = c.start_rl(&policy, &envs, json!({ "adapt_epochs": 0 })).await;
    c.err_del(&format!("/api/rl/policies/{policy_id}"), 409, "run_active").await;
    let _: RlRun = c.post(&format!("/api/rl/runs/{}/stop", run3.id), json!({})).await;
    let done2 = wait_rl_run_done(&c, &run2.id).await;
    wait_rl_run_done(&c, &run3.id).await;
    let tr2 = done2.transfer.as_ref().unwrap();
    assert!(
        done2.status == RlRunStatus::Done
            && tr2.source_task == "omni-rl"
            && tr2.loaded_tensors == tr2.total_tensors
    );
    let policy2_id = done2.policy_id.unwrap();

    let standalone_pol = dir.join("standalone_policy.folo");
    std::fs::write(&standalone_pol, &bytes).unwrap();
    let standalone_reg = c.register_base("standalone-rl", &standalone_pol).await;
    assert_eq!((standalone_reg.kind, standalone_reg.ready_for_direct_rl), (RlBaseModelKind::OmniRl, false));
    assert!(
        c.rl_bases().await.iter().any(|m| m.id == format!("omni-rl:{policy2_id}") && m.ready_for_direct_rl)
    );

    c.del(&format!("/api/rl/policies/{policy_id}")).await;
    assert!(owned_omni.is_file());
    c.del(&format!("/api/rl/policies/{policy2_id}")).await;
    assert!(!owned_omni.exists());

    // Corrupting the backing checkpoint fails cleanly instead of silently training from scratch.
    std::fs::write(&det_path, b"not-a-valid-folo-checkpoint").unwrap();
    let bad =
        wait_rl_run_done(&c, &c.start_rl(&det_base.id, &envs, json!({ "adapt_epochs": 0 })).await.id).await;
    assert!(
        bad.status == RlRunStatus::Failed
            && bad.error.as_deref().is_some_and(|e| !e.is_empty())
            && bad.policy_id.is_none()
    );
}

#[tokio::test]
async fn rl_run_validation_rejects_duplicates_cap_budget_action_order_and_latent_world() {
    let dir = TestDir::new("rl-validation");
    let (c, _store) = Http::real_cpu(&dir);

    let omni_path = dir.join("base_3act.folo");
    save_tiny_omni(&omni_path, &["player", "target"], &["stay", "left", "right"], 32);
    let base = c.register_base("omni-3act", &omni_path).await;
    let env_lr = discrete_env(&c, "LeftRight", &["stay", "left", "right"], 64, 128).await;
    let env_rl = discrete_env(&c, "RightLeft", &["stay", "right", "left"], 64, 128).await;

    // 1-3: Reordered action names, duplicates, and >12 envs rejected.
    invalid_run(&c, &base, &[&env_lr.id, &env_rl.id], json!({})).await;
    invalid_run(&c, &base, &[&env_rl.id], json!({})).await;
    assert!(invalid_run(&c, &base, &[&env_lr.id, &env_lr.id], json!({})).await.message.contains("duplicate"));
    let thirteen: Vec<String> = (0..13).map(|i| format!("rlenv_fake_{i}")).collect();
    invalid_run(&c, &base, &thirteen, json!({})).await;

    // 4: Replay frame byte budget (>256 MiB) checks + 2048-step env shares 64-step cap.
    let oom = invalid_run(&c, &base, &[&env_lr.id], json!({ "episodes_per_env": 350 })).await;
    assert!(oom.message.contains("256 MiB") && oom.hint.is_some());

    let omni512 = dir.join("base_512.folo");
    save_tiny_omni(&omni512, &["player", "target"], &["stay", "left", "right"], 512);
    let base512 = c.register_base("omni-512", &omni512).await;
    let env32 = discrete_env(&c, "Tiny32", &["stay", "left", "right"], 32, 64).await;
    let oom512 =
        invalid_run(&c, &base512, &[&env32.id], json!({ "episodes_per_env": 4, "dyna_rounds": 1 })).await;
    assert!(oom512.message.contains("256 MiB") && oom512.message.contains("512x512"));

    let env_long = discrete_env(&c, "Long2048", &["stay", "left", "right"], 32, 2048).await;
    assert_eq!(
        wait_rl_run_done(&c, &c.start_rl(&base.id, &[&env_long.id], json!({})).await.id).await.status,
        RlRunStatus::Done
    );

    // 5: Latent world model rejected at registration.
    let latent_world = dir.join("latent_world.folo");
    save_tiny_world(&latent_world, &["stay", "left", "right"], 32, true);
    assert!(
        c.err_post(
            "/api/rl/base-models",
            json!({ "name": "latent-wm", "path": latent_world }),
            400,
            "invalid_config"
        )
        .await
        .message
        .contains("latent world models")
    );
}
