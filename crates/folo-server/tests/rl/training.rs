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
    assert!(transfer.total_tensors > 0);
    let policy_id = done.policy_id.expect("policy created from detect transfer");

    let (_h, bytes) = c.bytes(&format!("/api/rl/policies/{policy_id}/weights")).await;
    let (_ac, _meta) = load_omni_actor_critic_from_bytes(bytes, folo_core::Device::Cpu).unwrap();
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
