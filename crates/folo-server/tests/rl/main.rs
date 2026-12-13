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
    let styles = ["grid", "arena", "corridor", "space"];
    let diffs = ["easy", "medium", "hard", "adversarial"];
    let envs: Vec<Value> = (0..count)
        .map(|i| {
            json!({
                "name": format!("Generated Stage {}", i + 1),
                "description": format!("Collect {target_cls} while avoiding {hazard_cls} (stage {}).", i + 1),
                "difficulty": diffs[i % diffs.len()],
                "rationale": format!("Progressive test stage {} for {player_cls}.", i + 1),
                "objectives": [{ "kind": "neural_reward", "weight": 1.0 }],
                "spec": {
                    "name": format!("Generated Stage {}", i + 1),
                    "description": format!("Stage {}", i + 1),
                    "resolution": [res, res],
                    "fps": 15.0,
                    "max_steps": 32,
                    "action_space": { "kind": "discrete", "names": ["stay", "up", "down", "left", "right"] },
                    "theme": {
                        "background": [20, 24 + (i as u8) * 6, 36],
                        "accent": [60, 88, 124],
                        "wall_color": [96, 108, 132],
                        "style": styles[i % styles.len()]
                    },
                    "player": {
                        "class_name": player_cls,
                        "shape": "circle",
                        "color": [40, 220, 245],
                        "radius": 0.06,
                        "speed": 0.05,
                        "start_pos": [0.5, 0.5],
                        "hp": 3
                    },
                    "walls": if i == 0 { json!([]) } else { json!([{ "x": 0.44, "y": 0.25, "w": 0.12, "h": 0.45, "solid": true, "deadly": false }]) },
                    "entities": [
                        {
                            "class_name": target_cls,
                            "role": "target",
                            "shape": "diamond",
                            "color": [250, 210, 40],
                            "radius": 0.055,
                            "count": 2,
                            "respawn": true,
                            "motion": if i == 0 { "static" } else { "patrol" },
                            "speed": if i == 0 { 0.0 } else { 0.02 },
                            "spawn_region": "anywhere"
                        },
                        {
                            "class_name": hazard_cls,
                            "role": "hazard",
                            "shape": "triangle",
                            "color": [235, 65, 85],
                            "radius": 0.05,
                            "count": 1 + i,
                            "respawn": true,
                            "motion": "wander",
                            "speed": 0.025,
                            "spawn_region": "edges"
                        }
                    ],
                    "rules": {
                        "step_reward": 0.0,
                        "approach_class": target_cls,
                        "approach_weight": 0.5,
                        "avoid_class": hazard_cls,
                        "avoid_min_dist": 0.18,
                        "avoid_penalty": 0.2,
                        "contacts": [
                            { "with_class": target_cls, "reward": 2.0, "effect": "collect_respawn" },
                            { "with_class": hazard_cls, "reward": -1.0, "effect": "damage" }
                        ]
                    }
                }
            })
        })
        .collect();
    json!({
        "rationale": format!("Progressive {count}-stage RL curriculum."),
        "environments": envs
    })
    .to_string()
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
    assert!(c.get::<SystemResponse>("/api/system").await.features.iter().any(|f| f == FEATURE_RL));

    let agents: LabelAgentList = c.get("/api/rl/agents").await;
    assert_eq!(agents.agents.len(), 3);
    assert!(agents.agents.iter().all(|a| a.available));
    assert_eq!(
        agents.agents.iter().map(|a| a.id).collect::<Vec<_>>(),
        [LabelAgentId::Claude, LabelAgentId::Codex, LabelAgentId::Antigravity]
    );

    let bases: RlBaseModelList = c.get("/api/rl/base-models").await;
    assert!(bases.models.iter().any(|m| m.kind == RlBaseModelKind::Omni));
    assert!(bases.models.iter().any(|m| m.kind == RlBaseModelKind::World));
    assert!(bases.models.iter().any(|m| m.kind == RlBaseModelKind::Detect));

    let initial_envs: RlEnvList = c.get("/api/rl/envs").await;
    assert_eq!(initial_envs.envs.len(), 10);
    c.err_del("/api/rl/envs/builtin:arena", 400, "invalid_body").await;

    let omni_base = bases.models.iter().find(|m| m.kind == RlBaseModelKind::Omni).unwrap();
    let generated: GenerateRlEnvsResponse = c
        .created(
            "/api/rl/envs/generate",
            json!({
                "agent": "codex",
                "base_model_id": omni_base.id,
                "goal": "Evade hazards while reaching glowing beacons",
                "count": 3
            }),
        )
        .await;
    assert_eq!(generated.envs.len(), 3);
    assert!(generated.rationale.is_some());
    assert!(generated.usage.calls >= 1);

    let env_id = &generated.envs[0].id;
    let (h, png) = c.bytes(&format!("/api/rl/envs/{env_id}/preview?seed=3&step=5")).await;
    assert_eq!(hdr(&h, header::CONTENT_TYPE), "image/png");
    assert!(png.starts_with(b"\x89PNG"));

    let run: RlRun = c
        .created(
            "/api/rl/runs",
            json!({
                "base_model_id": omni_base.id,
                "env_ids": [generated.envs[0].id, generated.envs[1].id],
                "preset": "fast",
                "iterations": 3,
                "episodes_per_env": 2,
                "dyna_rounds": 2,
                "horizon": 2,
                "batch_size": 4,
                "device": "cpu"
            }),
        )
        .await;

    let mut sse = c.sse(&format!("/api/rl/runs/{}/events", run.id)).await;
    let events = sse.until_status(TIMEOUT, &["completed", "failed", "stopped"]).await;
    let final_status = events.last().unwrap().1["status"].as_str().unwrap();
    assert_eq!(final_status, "completed", "events: {events:?}");

    let done = wait_rl_run_done(&c, &run.id).await;
    assert_eq!(done.status, RlRunStatus::Done);
    assert_eq!(done.env_scores.len(), 2);
    let policy_id = done.policy_id.expect("policy created");

    let metrics: RlRunMetrics = c.get(&format!("/api/rl/runs/{}/metrics", run.id)).await;
    assert_eq!(metrics.iterations.len(), 3);
    assert_eq!(metrics.env_scores.len(), 2);

    let policies: RlPolicyList = c.get("/api/rl/policies").await;
    assert!(policies.policies.iter().any(|p| p.id == policy_id));

    let (_wh, bytes) = c.bytes(&format!("/api/rl/policies/{policy_id}/weights")).await;
    let (_ac, _meta) = load_omni_actor_critic_from_bytes(bytes, folo_core::Device::Cpu).unwrap();

    c.del(&format!("/api/rl/envs/{env_id}")).await;
    c.del(&format!("/api/rl/runs/{}", run.id)).await;
    c.del(&format!("/api/rl/policies/{policy_id}")).await;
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

    assert!(c.get::<SystemResponse>("/api/system").await.features.iter().any(|f| f == FEATURE_RL));
    let agents: LabelAgentList = c.get("/api/rl/agents").await;
    assert_eq!(agents.agents.len(), 3);

    // 1. Real Vision detector (`detect`) base model
    common::save_model(dir.path(), "bot-detector", &["robot", "beacon", "mine"], 64, 11, false);
    let bases: RlBaseModelList = c.get("/api/rl/base-models").await;
    let det_base = bases
        .models
        .iter()
        .find(|m| m.kind == RlBaseModelKind::Detect && m.name == "bot-detector")
        .expect("detect model listed")
        .clone();
    assert!(!det_base.ready_for_direct_rl);
    assert_eq!(det_base.classes, ["robot", "beacon", "mine"]);

    // Claude generates 3 environments tailored to the vision detector
    claude.script(vec![Step::Reply(generated_envs_reply(3, "robot", "beacon", "mine", 64))]);
    let det_gen: GenerateRlEnvsResponse = c
        .created(
            "/api/rl/envs/generate",
            json!({
                "agent": "claude",
                "base_model_id": det_base.id,
                "goal": "Navigate robot to beacons avoiding mines",
                "count": 3
            }),
        )
        .await;
    assert_eq!(det_gen.envs.len(), 3);
    for env in &det_gen.envs {
        assert_eq!(env.source, RlEnvSource::Agent);
        assert_eq!(env.base_model_id.as_deref(), Some(det_base.id.as_str()));
        assert_eq!(env.base_model_kind, Some(RlBaseModelKind::Detect));
        assert!(env.classes.contains(&"robot".to_string()));
        assert!(env.classes.contains(&"beacon".to_string()));
        let (h, png) = c.bytes(&format!("/api/rl/envs/{}/preview?seed=4&step=3", env.id)).await;
        assert_eq!(hdr(&h, header::CONTENT_TYPE), "image/png");
        assert!(png.starts_with(b"\x89PNG"));
    }

    // 2. Real Omni base model registered from disk + Codex retries once on invalid JSON
    let omni_path = dir.join("tiny_omni.folo");
    save_tiny_omni(&omni_path, &["player", "star", "spike"], &["stay", "up", "down", "left", "right"], 32);
    let omni_base: RlBaseModel =
        c.created("/api/rl/base-models", json!({ "name": "tiny-omni", "path": omni_path })).await;
    assert_eq!(omni_base.kind, RlBaseModelKind::Omni);
    assert!(omni_base.ready_for_direct_rl);

    codex.script(vec![
        Step::Reply("oops, not valid JSON at all".into()),
        Step::Reply(generated_envs_reply(3, "player", "star", "spike", 32)),
    ]);
    let omni_gen: GenerateRlEnvsResponse = c
        .created(
            "/api/rl/envs/generate",
            json!({
                "agent": "codex",
                "base_model_id": omni_base.id,
                "goal": "Collect stars faster",
                "count": 3
            }),
        )
        .await;
    assert_eq!(codex.calls(), 2, "must retry once after invalid JSON");
    assert_eq!(omni_gen.envs.len(), 3);
    assert_eq!(omni_gen.envs[0].resolution, [32, 32]);
    assert_eq!(omni_gen.envs[0].generated_by.as_ref().unwrap().agent, LabelAgentId::Codex);

    // 3. Antigravity succeeds and also surfaces 502 agent_failed with hint on CLI failure
    agy.script(vec![Step::Reply(generated_envs_reply(2, "player", "star", "spike", 32))]);
    let agy_gen: GenerateRlEnvsResponse = c
        .created(
            "/api/rl/envs/generate",
            json!({
                "agent": "antigravity",
                "base_model_id": omni_base.id,
                "goal": "Adversarial evasion",
                "count": 2
            }),
        )
        .await;
    assert_eq!(agy_gen.envs.len(), 2);
    assert_eq!(agy_gen.envs[0].generated_by.as_ref().unwrap().agent, LabelAgentId::Antigravity);

    // 4. Server-side GET /api/rl/envs query filtering (?source=, ?base_model_id=, ?difficulty=)
    let filtered_det: RlEnvList =
        c.get(&format!("/api/rl/envs?source=agent&base_model_id={}&difficulty=medium", det_base.id)).await;
    assert_eq!(filtered_det.envs.len(), 1);
    assert_eq!(filtered_det.envs[0].source, RlEnvSource::Agent);
    assert_eq!(filtered_det.envs[0].base_model_id.as_deref(), Some(det_base.id.as_str()));
    assert_eq!(filtered_det.envs[0].difficulty, RlEnvDifficulty::Medium);

    let filtered_builtin: RlEnvList = c.get("/api/rl/envs?source=builtin&difficulty=easy").await;
    assert!(!filtered_builtin.envs.is_empty());
    assert!(
        filtered_builtin
            .envs
            .iter()
            .all(|e| e.source == RlEnvSource::Builtin && e.difficulty == RlEnvDifficulty::Easy)
    );
    c.err_get("/api/rl/envs?source=bogus", 400, "invalid_query").await;
    c.err_get("/api/rl/envs?difficulty=impossible", 400, "invalid_query").await;

    agy.script(vec![Step::Fail("Please run /login first")]);
    let err = c
        .err_post(
            "/api/rl/envs/generate",
            json!({
                "agent": "antigravity",
                "base_model_id": omni_base.id,
                "goal": "Should fail cleanly",
                "count": 2
            }),
            502,
            "agent_failed",
        )
        .await;
    assert!(err.hint.as_deref().is_some_and(|h| !h.is_empty()), "expected hint: {err:?}");
}
