//! End-to-end HTTP + SSE tests for `/api/rl/*`: system feature advertisement, mock RL mode,
//! scripted Claude/Codex/Antigravity procedural env generation (with retry + error hints), PNG previews,
//! and real multi-environment RL training from `omni`, `detect`, and `world` base models.

#[path = "../common/mod.rs"]
mod common;
mod training;

use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use axum::http::header;
use folo_core::rng::Rng;
use folo_data::world::ActionSpace;
use folo_omni::{
    FoloOmniModel, OmniModelConfig, OmniScale, OmniWeightsMeta, load_omni_actor_critic_from_bytes,
    save_omni_weights,
};
use folo_server::api::*;
use folo_server::{RealStore, Store};
use folo_test_support::TestDir;
use folo_world::{OdeSolver, WorldActionConfig};
use serde_json::{Value, json};

pub(crate) use common::{Http, Scripted, Step, hdr, wait_async};

pub(crate) const TIMEOUT: Duration = Duration::from_secs(60);

pub(crate) fn save_tiny_omni(path: &Path, classes: &[&str], actions: &[&str], res: usize) {
    let space = ActionSpace::Discrete { names: actions.iter().map(|s| (*s).to_string()).collect() };
    let cfg = OmniModelConfig::new(
        OmniScale::TinyTest,
        [res, res],
        classes.len(),
        2,
        WorldActionConfig::Discrete { num_actions: actions.len() },
    )
    .with_class_names(classes.iter().map(|s| (*s).to_string()).collect())
    .with_reward_done(true);
    let model = FoloOmniModel::new(cfg.clone(), &mut Rng::seed(7)).unwrap();
    let meta = OmniWeightsMeta::new(cfg, OdeSolver::Euler, 1, Some(space)).unwrap();
    save_omni_weights(path, &model, &meta, None).unwrap();
}

pub(crate) fn generated_envs_reply(
    count: usize,
    player_cls: &str,
    target_cls: &str,
    hazard_cls: &str,
    res: u32,
) -> String {
    let (styles, diffs) = (["grid", "arena", "corridor", "space"], ["easy", "medium", "hard", "adversarial"]);
    let envs: Vec<Value> = (0..count)
        .map(|i| {
            let walls = if i == 0 { json!([]) } else { json!([{ "x": 0.44, "y": 0.25, "w": 0.12, "h": 0.45, "solid": true, "deadly": false }]) };
            let (motion, speed) = if i == 0 { ("static", 0.0) } else { ("patrol", 0.02) };
            json!({
                "name": format!("Generated Stage {}", i + 1),
                "description": format!("Collect {target_cls} while avoiding {hazard_cls} (stage {}).", i + 1),
                "difficulty": diffs[i % diffs.len()],
                "rationale": format!("Progressive test stage {} for {player_cls}.", i + 1),
                "objectives": [{ "kind": "neural_reward", "weight": 1.0 }],
                "spec": {
                    "name": format!("Generated Stage {}", i + 1), "description": format!("Stage {}", i + 1),
                    "resolution": [res, res], "fps": 15.0, "max_steps": 32,
                    "action_space": { "kind": "discrete", "names": ["stay", "up", "down", "left", "right"] },
                    "theme": { "background": [20, 24 + (i as u8) * 6, 36], "accent": [60, 88, 124], "wall_color": [96, 108, 132], "style": styles[i % styles.len()] },
                    "player": { "class_name": player_cls, "shape": "circle", "color": [40, 220, 245], "radius": 0.06, "speed": 0.05, "start_pos": [0.5, 0.5], "hp": 3 },
                    "walls": walls,
                    "entities": [
                        { "class_name": target_cls, "role": "target", "shape": "diamond", "color": [250, 210, 40], "radius": 0.055, "count": 2, "respawn": true, "motion": motion, "speed": speed, "spawn_region": "anywhere" },
                        { "class_name": hazard_cls, "role": "hazard", "shape": "triangle", "color": [235, 65, 85], "radius": 0.05, "count": 1 + i, "respawn": true, "motion": "wander", "speed": 0.025, "spawn_region": "edges" }
                    ],
                    "rules": {
                        "step_reward": 0.0, "approach_class": target_cls, "approach_weight": 0.5,
                        "avoid_class": hazard_cls, "avoid_min_dist": 0.18, "avoid_penalty": 0.2,
                        "contacts": [
                            { "with_class": target_cls, "reward": 2.0, "effect": "collect_respawn" },
                            { "with_class": hazard_cls, "reward": -1.0, "effect": "damage" }
                        ]
                    }
                }
            })
        })
        .collect();
    json!({ "rationale": format!("Progressive {count}-stage RL curriculum."), "environments": envs })
        .to_string()
}

test_fns! {
    fn generation(agent: &str, base: &str, goal: &str, count: usize) -> Value => json!({ "agent": agent, "base_model_id": base, "goal": goal, "count": count });
    fn tiny_rl_run(base: &str, envs: &[&str], extra: Value) -> Value => common::merge(json!({ "base_model_id": base, "env_ids": envs, "preset": "fast", "iterations": 1, "episodes_per_env": 1, "dyna_rounds": 1, "horizon": 2, "batch_size": 4, "device": "cpu" }), extra);
}

impl Http {
    test_fns! {
        async fn register_base(&self, name: &str, path: &Path) -> RlBaseModel => self.created("/api/rl/base-models", json!({ "name": name, "path": path })).await;
        async fn rl_bases(&self) -> Vec<RlBaseModel> => self.get::<RlBaseModelList>("/api/rl/base-models").await.models;
        async fn rl_envs(&self, q: &str) -> Vec<RlEnv> => self.get::<RlEnvList>(&format!("/api/rl/envs{q}")).await.envs;
        async fn generate_envs(&self, agent: &str, base: &str, goal: &str, count: usize) -> GenerateRlEnvsResponse => self.created("/api/rl/envs/generate", generation(agent, base, goal, count)).await;
        async fn start_rl(&self, base: &str, envs: &[&str], extra: Value) -> RlRun => self.created("/api/rl/runs", tiny_rl_run(base, envs, extra)).await;
        async fn rl_metrics(&self, id: &str) -> RlRunMetrics => self.get(&format!("/api/rl/runs/{id}/metrics")).await;
        async fn rl_sse(&self, id: &str) -> common::SseStream => self.sse(&format!("/api/rl/runs/{id}/events")).await;
        async fn rl_policies(&self) -> Vec<RlPolicy> => self.get::<RlPolicyList>("/api/rl/policies").await.policies;
    }
}

pub(crate) async fn wait_rl_run_done(c: &Http, id: &str) -> RlRun {
    let uri = format!("/api/rl/runs/{id}");
    wait_async(&format!("rl run {id}"), TIMEOUT, || async {
        let run: RlRun = c.get(&uri).await;
        run.status.is_terminal().then_some(run)
    })
    .await
}

#[tokio::test]
async fn mock_rl_end_to_end_agents_base_models_generate_preview_and_run_sse() {
    let c = Http::mock_app();

    assert!(c.get::<Health>("/api/health").await.features.iter().any(|f| f == FEATURE_RL));
    assert!(c.has_feature(FEATURE_RL).await);

    let agents: LabelAgentList = c.get("/api/rl/agents").await;
    assert!(agents.agents.len() == 3 && agents.agents.iter().all(|a| a.available));
    assert_eq!(
        agents.agents.iter().map(|a| a.id).collect::<Vec<_>>(),
        [LabelAgentId::Claude, LabelAgentId::Codex, LabelAgentId::Antigravity]
    );

    let bases = c.rl_bases().await;
    for kind in [RlBaseModelKind::Omni, RlBaseModelKind::World, RlBaseModelKind::Detect] {
        assert!(bases.iter().any(|m| m.kind == kind));
    }

    assert_eq!(c.rl_envs("").await.len(), 10);
    c.err_del("/api/rl/envs/builtin:arena", 400, "invalid_body").await;

    let omni_base = bases.iter().find(|m| m.kind == RlBaseModelKind::Omni).unwrap();
    let generated =
        c.generate_envs("codex", &omni_base.id, "Evade hazards while reaching glowing beacons", 3).await;
    assert!(generated.envs.len() == 3 && generated.rationale.is_some() && generated.usage.calls >= 1);

    let env_id = &generated.envs[0].id;
    let (h, png) = c.bytes(&format!("/api/rl/envs/{env_id}/preview?seed=3&step=5")).await;
    assert!(hdr(&h, header::CONTENT_TYPE) == "image/png" && png.starts_with(b"\x89PNG"));

    let envs = [generated.envs[0].id.as_str(), generated.envs[1].id.as_str()];
    let run = c
        .start_rl(&omni_base.id, &envs, json!({ "iterations": 3, "episodes_per_env": 2, "dyna_rounds": 2 }))
        .await;

    let mut sse = c.rl_sse(&run.id).await;
    let events = sse.until_status(TIMEOUT, &["completed", "failed", "stopped"]).await;
    assert_eq!(events.last().unwrap().1["status"].as_str(), Some("completed"), "events: {events:?}");

    let done = wait_rl_run_done(&c, &run.id).await;
    assert_eq!((done.status, done.env_scores.len()), (RlRunStatus::Done, 2));
    let policy_id = done.policy_id.expect("policy created");

    let metrics = c.rl_metrics(&run.id).await;
    assert_eq!((metrics.iterations.len(), metrics.env_scores.len()), (3, 2));
    assert!(c.rl_policies().await.iter().any(|p| p.id == policy_id));

    let (_wh, bytes) = c.bytes(&format!("/api/rl/policies/{policy_id}/weights")).await;
    let _ = load_omni_actor_critic_from_bytes(bytes, folo_core::Device::Cpu).unwrap();

    for uri in [
        format!("/api/rl/envs/{env_id}"),
        format!("/api/rl/runs/{}", run.id),
        format!("/api/rl/policies/{policy_id}"),
    ] {
        c.del(&uri).await;
    }
}

#[tokio::test]
async fn real_agent_env_generation_claude_codex_antigravity_retry_and_failure() {
    let dir = TestDir::new("rl-agent-gen");
    let claude = Scripted::new(LabelAgentId::Claude, true, vec![]);
    let codex = Scripted::new(LabelAgentId::Codex, true, vec![]);
    let agy = Scripted::new(LabelAgentId::Antigravity, true, vec![]);

    let store = Arc::new(
        RealStore::open(dir.to_path_buf())
            .recheck_every(Duration::ZERO)
            .device("cpu")
            .label_agents(vec![claude.clone(), codex.clone(), agy.clone()])
            .label_transient_backoff(Duration::from_millis(10)),
    );
    let c = Http::from_store(store.clone() as Arc<dyn Store>);

    assert!(c.has_feature(FEATURE_RL).await);
    let agents: LabelAgentList = c.get("/api/rl/agents").await;
    assert_eq!(agents.agents.len(), 3);

    // 1. Real Vision detector (`detect`) base model
    common::save_model(dir.path(), "bot-detector", &["robot", "beacon", "mine"], 64, 11, false);
    let det_base = c
        .rl_bases()
        .await
        .into_iter()
        .find(|m| m.kind == RlBaseModelKind::Detect && m.name == "bot-detector")
        .expect("detect model listed");
    assert!(!det_base.ready_for_direct_rl && det_base.classes == ["robot", "beacon", "mine"]);

    // Claude generates 3 environments tailored to the vision detector
    claude.script(vec![Step::Reply(generated_envs_reply(3, "robot", "beacon", "mine", 64))]);
    let det_gen =
        c.generate_envs("claude", &det_base.id, "Navigate robot to beacons avoiding mines", 3).await;
    assert_eq!(det_gen.envs.len(), 3);
    for env in &det_gen.envs {
        assert_eq!(
            (env.source, env.base_model_id.as_deref(), env.base_model_kind),
            (RlEnvSource::Agent, Some(det_base.id.as_str()), Some(RlBaseModelKind::Detect))
        );
        assert!(env.classes.contains(&"robot".to_string()) && env.classes.contains(&"beacon".to_string()));
        let (h, png) = c.bytes(&format!("/api/rl/envs/{}/preview?seed=4&step=3", env.id)).await;
        assert!(hdr(&h, header::CONTENT_TYPE) == "image/png" && png.starts_with(b"\x89PNG"));
    }

    // 2. Real Omni base model registered from disk + Codex retries once on invalid JSON
    let omni_path = dir.join("tiny_omni.folo");
    save_tiny_omni(&omni_path, &["player", "star", "spike"], &["stay", "up", "down", "left", "right"], 32);
    let omni_base = c.register_base("tiny-omni", &omni_path).await;
    assert!(omni_base.kind == RlBaseModelKind::Omni && omni_base.ready_for_direct_rl);

    codex.script(vec![
        Step::Reply("oops, not valid JSON at all".into()),
        Step::Reply(generated_envs_reply(3, "player", "star", "spike", 32)),
    ]);
    let omni_gen = c.generate_envs("codex", &omni_base.id, "Collect stars faster", 3).await;
    assert_eq!(codex.calls(), 2, "must retry once after invalid JSON");
    assert_eq!(
        (
            omni_gen.envs.len(),
            omni_gen.envs[0].resolution,
            omni_gen.envs[0].generated_by.as_ref().unwrap().agent
        ),
        (3, [32, 32], LabelAgentId::Codex)
    );

    // 3. Antigravity succeeds and also surfaces 502 agent_failed with hint on CLI failure
    agy.script(vec![Step::Reply(generated_envs_reply(2, "player", "star", "spike", 32))]);
    let agy_gen = c.generate_envs("antigravity", &omni_base.id, "Adversarial evasion", 2).await;
    assert_eq!(
        (agy_gen.envs.len(), agy_gen.envs[0].generated_by.as_ref().unwrap().agent),
        (2, LabelAgentId::Antigravity)
    );

    // 4. Server-side GET /api/rl/envs query filtering (?source=, ?base_model_id=, ?difficulty=)
    let filtered_det =
        c.rl_envs(&format!("?source=agent&base_model_id={}&difficulty=medium", det_base.id)).await;
    assert_eq!(filtered_det.len(), 1);
    assert_eq!(
        (filtered_det[0].source, filtered_det[0].base_model_id.as_deref(), filtered_det[0].difficulty),
        (RlEnvSource::Agent, Some(det_base.id.as_str()), RlEnvDifficulty::Medium)
    );

    let filtered_builtin = c.rl_envs("?source=builtin&difficulty=easy").await;
    assert!(
        !filtered_builtin.is_empty()
            && filtered_builtin
                .iter()
                .all(|e| e.source == RlEnvSource::Builtin && e.difficulty == RlEnvDifficulty::Easy)
    );
    c.err_gets(&[
        ("/api/rl/envs?source=bogus", 400, "invalid_query"),
        ("/api/rl/envs?difficulty=impossible", 400, "invalid_query"),
    ])
    .await;

    agy.script(vec![Step::Fail("Please run /login first")]);
    let err = c
        .err_post(
            "/api/rl/envs/generate",
            generation("antigravity", &omni_base.id, "Should fail cleanly", 2),
            502,
            "agent_failed",
        )
        .await;
    assert!(err.hint.as_deref().is_some_and(|h| !h.is_empty()), "expected hint: {err:?}");
}
