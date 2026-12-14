//! Mock coding agents, procedural environment generator, and simulated RL run worker for [`super::MockRl`].

use std::sync::atomic::Ordering;
use std::sync::{Arc, RwLock};
use std::time::{Duration, Instant};

use axum::body::Bytes;
use folo_api::{
    LabelAgent, LabelAgentId, LabelEffort, LabelModel, RlBaseModel, RlBaseModelKind, RlEnv, RlEnvDifficulty,
    RlEnvEvalEvent, RlEnvScore, RlEvent, RlPhaseEvent, RlPolicy, RlRunConfig, RlRunDone, RlRunIteration,
    RlRunPhase, RlRunStatus, RlTransferSummary,
};
use folo_core::rng::Rng;
use folo_data::world::{
    ActionSpace, ProceduralBackdrop, ProceduralContactEffect, ProceduralContactRule, ProceduralEntitySpec,
    ProceduralEnvSpec, ProceduralMotion, ProceduralPlayerSpec, ProceduralRole, ProceduralRules,
    ProceduralShape, ProceduralSpawnRegion, ProceduralTheme, ProceduralWall,
};
use folo_omni::{OmniActorCritic, OmniActorCriticConfig, write_omni_actor_critic_to_bytes};
use folo_world::WorldActionConfig;

use crate::rl::from_data_action_space;
use crate::util::{fnv1a, rfc3339, unique_id, unix_now};

use super::{MockPolicyEntry, MockRlRunEntry};

const MOCK_STEP_DELAY: Duration = Duration::from_millis(12);

pub(super) fn mock_agents() -> Vec<LabelAgent> {
    vec![
        LabelAgent {
            id: LabelAgentId::Claude,
            name: "Claude Code".into(),
            available: true,
            version: Some("2.1.300 (mock)".into()),
            models: vec![
                LabelModel { id: "sonnet".into(), label: "Claude Sonnet".into(), fast: false },
                LabelModel { id: "opus".into(), label: "Claude Opus".into(), fast: false },
            ],
            default_model: Some("sonnet".into()),
            default_effort: LabelEffort::Medium,
            fast: false,
            hint: None,
        },
        LabelAgent {
            id: LabelAgentId::Codex,
            name: "Codex".into(),
            available: true,
            version: Some("0.55.0 (mock)".into()),
            models: vec![
                LabelModel { id: "gpt-5.3-codex".into(), label: "GPT-5.3 Codex".into(), fast: true },
                LabelModel {
                    id: "gpt-5.1-codex-mini".into(),
                    label: "GPT-5.1 Codex Mini".into(),
                    fast: true,
                },
            ],
            default_model: Some("gpt-5.3-codex".into()),
            default_effort: LabelEffort::High,
            fast: true,
            hint: None,
        },
        LabelAgent {
            id: LabelAgentId::Antigravity,
            name: "Antigravity".into(),
            available: true,
            version: Some("2.0.0 (mock)".into()),
            models: vec![
                LabelModel { id: "gemini-3-pro".into(), label: "Gemini 3 Pro".into(), fast: false },
                LabelModel { id: "gemini-3-flash".into(), label: "Gemini 3 Flash".into(), fast: false },
            ],
            default_model: Some("gemini-3-pro".into()),
            default_effort: LabelEffort::Medium,
            fast: false,
            hint: None,
        },
    ]
}

pub(super) fn build_mock_generated_spec(
    base: &RlBaseModel,
    goal: &str,
    idx: u32,
    difficulty: RlEnvDifficulty,
    resolution: [u32; 2],
    action_space: &ActionSpace,
) -> (ProceduralEnvSpec, String) {
    let styles = [
        ProceduralBackdrop::Grid,
        ProceduralBackdrop::Arena,
        ProceduralBackdrop::Corridor,
        ProceduralBackdrop::Space,
        ProceduralBackdrop::Road,
        ProceduralBackdrop::Plain,
    ];
    let motions = [
        ProceduralMotion::Static,
        ProceduralMotion::Patrol,
        ProceduralMotion::Wander,
        ProceduralMotion::ChasePlayer,
        ProceduralMotion::Orbit,
        ProceduralMotion::Bounce,
    ];
    let themes: [([u8; 3], [u8; 3], [u8; 3]); 4] = [
        ([20, 26, 38], [58, 86, 128], [94, 108, 134]),
        ([18, 30, 28], [46, 114, 96], [88, 118, 110]),
        ([30, 22, 34], [108, 66, 136], [116, 94, 130]),
        ([32, 24, 22], [134, 78, 56], [126, 98, 88]),
    ];
    let player_cls = base.classes.first().cloned().unwrap_or_else(|| "player".into());
    let target_cls = base.classes.get(1).cloned().unwrap_or_else(|| "target".into());
    let hazard_cls = base.classes.get(2).cloned().unwrap_or_else(|| "hazard".into());

    let (bg, accent, wall_col) = themes[(idx as usize) % themes.len()];
    let (hazard_count, hazard_speed, walls) = match difficulty {
        RlEnvDifficulty::Easy => (1, 0.012, vec![]),
        RlEnvDifficulty::Medium => {
            (2, 0.022, vec![ProceduralWall { x: 0.45, y: 0.25, w: 0.1, h: 0.5, solid: true, deadly: false }])
        }
        RlEnvDifficulty::Hard => (
            3,
            0.032,
            vec![
                ProceduralWall { x: 0.28, y: 0.18, w: 0.08, h: 0.42, solid: true, deadly: false },
                ProceduralWall { x: 0.64, y: 0.40, w: 0.08, h: 0.42, solid: true, deadly: false },
            ],
        ),
        RlEnvDifficulty::Adversarial => (
            4,
            0.042,
            vec![
                ProceduralWall { x: 0.22, y: 0.22, w: 0.56, h: 0.06, solid: true, deadly: true },
                ProceduralWall { x: 0.22, y: 0.72, w: 0.56, h: 0.06, solid: true, deadly: false },
            ],
        ),
    };
    let tier_label = difficulty.as_str();
    let goal_hint = if goal.trim().is_empty() { "general control" } else { goal.trim() };
    let name = format!("{}-{}-{}", base.name.chars().take(24).collect::<String>(), tier_label, idx + 1);
    let description = format!(
        "Stage {} ({tier_label}) for {}: collect {target_cls} while evading {hazard_cls}.",
        idx + 1,
        goal_hint.chars().take(120).collect::<String>()
    );
    let spec = ProceduralEnvSpec {
        name,
        description,
        resolution,
        fps: 15.0,
        max_steps: 96 + idx * 16,
        action_space: action_space.clone(),
        action_bindings: Vec::new(),
        continuous_mode: Default::default(),
        theme: ProceduralTheme {
            background: bg,
            accent,
            wall_color: wall_col,
            style: styles[(idx as usize) % styles.len()],
        },
        player: ProceduralPlayerSpec {
            class_name: player_cls,
            shape: if idx.is_multiple_of(2) { ProceduralShape::Circle } else { ProceduralShape::Ship },
            color: [40, 220, 245],
            radius: 0.055,
            speed: 0.048,
            start_pos: [0.5, 0.5],
            hp: 3,
        },
        walls,
        entities: vec![
            ProceduralEntitySpec {
                class_name: target_cls.clone(),
                role: ProceduralRole::Target,
                shape: ProceduralShape::Diamond,
                color: [250, 210, 40],
                radius: 0.05,
                count: 2 + (idx % 2),
                respawn: true,
                motion: motions[(idx as usize) % 3],
                speed: if idx == 0 { 0.0 } else { 0.015 },
                spawn_region: ProceduralSpawnRegion::Anywhere,
            },
            ProceduralEntitySpec {
                class_name: hazard_cls.clone(),
                role: ProceduralRole::Hazard,
                shape: ProceduralShape::Triangle,
                color: [235, 65, 85],
                radius: 0.048,
                count: hazard_count,
                respawn: true,
                motion: motions[((idx as usize) + 1) % motions.len()],
                speed: hazard_speed,
                spawn_region: ProceduralSpawnRegion::Edges,
            },
        ],
        rules: ProceduralRules {
            step_reward: -0.005,
            approach_class: Some(target_cls.clone()),
            approach_weight: 0.6,
            avoid_class: Some(hazard_cls.clone()),
            avoid_min_dist: 0.18,
            avoid_penalty: 0.25,
            align_class: None,
            align_axis: None,
            align_weight: 0.0,
            contacts: vec![
                ProceduralContactRule {
                    with_class: target_cls,
                    reward: 2.0,
                    effect: ProceduralContactEffect::CollectRespawn,
                },
                ProceduralContactRule {
                    with_class: hazard_cls,
                    reward: -1.5,
                    effect: ProceduralContactEffect::Damage,
                },
            ],
            goal_score: None,
        },
        domain_rand: None,
    };
    let rationale = format!(
        "Targets {tier_label}-tier spatial perception and evasion under {} motion dynamics.",
        base.kind.as_str()
    );
    (spec, rationale)
}

pub(super) fn simulate_mock_rl_run(
    entry: Arc<MockRlRunEntry>,
    base: RlBaseModel,
    envs: Vec<RlEnv>,
    action_space: ActionSpace,
    config: RlRunConfig,
    policies: Arc<RwLock<Vec<MockPolicyEntry>>>,
) {
    let t0 = Instant::now();
    {
        let mut st = entry.state.lock().unwrap();
        st.run.status = RlRunStatus::Running;
        st.run.started = Some(rfc3339(unix_now()));
        entry.broadcast(&RlEvent::Status(MockRlRunEntry::status_event(&st.run)));
    }

    let set_phase = |phase: RlRunPhase, detail: &str, transfer: Option<RlTransferSummary>| {
        let mut st = entry.state.lock().unwrap();
        st.run.phase = phase;
        st.run.phase_detail = Some(detail.to_string());
        if let Some(ref t) = transfer {
            st.run.transfer = Some(t.clone());
        }
        entry.broadcast(&RlEvent::Phase(RlPhaseEvent { phase, detail: Some(detail.to_string()), transfer }));
    };

    let transfer = RlTransferSummary {
        source_task: base.kind.as_str().to_string(),
        loaded_tensors: if base.kind == RlBaseModelKind::Omni { 64 } else { 28 },
        total_tensors: 64,
        note: Some(format!("Mock transfer from {} ({})", base.name, base.kind.as_str())),
    };
    set_phase(RlRunPhase::PreparingBase, "Loaded mock base model", Some(transfer));
    std::thread::sleep(MOCK_STEP_DELAY);

    if entry.stop.load(Ordering::Acquire) {
        finish_mock_stopped(&entry);
        return;
    }

    set_phase(RlRunPhase::CollectingEpisodes, "Collected initial mock episodes", None);
    std::thread::sleep(MOCK_STEP_DELAY);

    if matches!(base.kind, RlBaseModelKind::Detect | RlBaseModelKind::World) && config.adapt_epochs > 0 {
        set_phase(RlRunPhase::AdaptingDynamics, "Adapted world dynamics (mock)", None);
        std::thread::sleep(MOCK_STEP_DELAY);
    }

    set_phase(RlRunPhase::TrainingRl, "Training mock actor-critic policy", None);
    let total = config.iterations.max(1);
    for i in 1..=total {
        if entry.stop.load(Ordering::Acquire) {
            finish_mock_stopped(&entry);
            return;
        }
        let frac = i as f32 / total as f32;
        let iter = RlRunIteration {
            iteration: i,
            total_iterations: total,
            actor_loss: (0.45 * (1.0 - 0.6 * frac)).max(0.05),
            critic_loss: (1.20 * (1.0 - 0.7 * frac)).max(0.10),
            entropy: (1.10 * (1.0 - 0.35 * frac)).max(0.20),
            mean_return: 1.5 + 8.5 * frac,
            elapsed_s: t0.elapsed().as_secs_f64(),
        };
        {
            let mut st = entry.state.lock().unwrap();
            st.run.iteration = i;
            st.run.mean_return = Some(iter.mean_return);
            st.run.best_return =
                Some(st.run.best_return.map_or(iter.mean_return, |b| b.max(iter.mean_return)));
            st.iterations.push(iter);
        }
        entry.broadcast(&RlEvent::Iteration(iter));
        std::thread::sleep(MOCK_STEP_DELAY);
    }

    set_phase(RlRunPhase::Evaluating, "Evaluating policy across environments", None);
    let scores: Vec<RlEnvScore> = envs
        .iter()
        .enumerate()
        .map(|(idx, e)| RlEnvScore {
            env_id: e.id.clone(),
            env_name: e.name.clone(),
            mean_return: 9.2 + (idx as f32) * 0.75,
            episodes: 2,
        })
        .collect();
    let avg_return =
        scores.iter().map(|s| f64::from(s.mean_return)).sum::<f64>() / scores.len().max(1) as f64;
    {
        let mut st = entry.state.lock().unwrap();
        st.run.env_scores = scores.clone();
        st.run.mean_return = Some(avg_return as f32);
        st.run.best_return = Some(st.run.best_return.map_or(avg_return as f32, |b| b.max(avg_return as f32)));
    }
    entry.broadcast(&RlEvent::EnvEval(RlEnvEvalEvent { iteration: total, scores }));

    let action_cfg = WorldActionConfig::from_action_space(&action_space)
        .unwrap_or(WorldActionConfig::Discrete { num_actions: 5 });
    let ac_cfg = OmniActorCriticConfig {
        feature_dim: 32,
        action: action_cfg,
        hidden_dim: 32,
        num_layers: 1,
        num_critics: 1,
        ..OmniActorCriticConfig::default()
    };
    let weights_bytes = OmniActorCritic::new(ac_cfg, &mut Rng::seed(config.seed))
        .and_then(|ac| write_omni_actor_critic_to_bytes(&ac, &action_space, None))
        .unwrap_or_default();

    let run_name = entry.state.lock().unwrap().run.name.clone();
    let policy_id = {
        let mut pguard = policies.write().unwrap();
        let pid = unique_id("rlpol", fnv1a(entry.id.as_bytes()) ^ unix_now().to_bits(), |c| {
            pguard.iter().any(|p| p.policy.id == c)
        });
        let policy = RlPolicy {
            id: pid.clone(),
            name: format!("{run_name}-policy"),
            run_id: Some(entry.id.clone()),
            base_model_id: base.id,
            base_model_kind: base.kind,
            base_model_name: base.name,
            env_ids: config.env_ids,
            action_space: from_data_action_space(&action_space),
            mean_return: Some(avg_return as f32),
            size_bytes: weights_bytes.len() as u64,
            created: rfc3339(unix_now()),
        };
        pguard.push(MockPolicyEntry { policy, weights: Bytes::from(weights_bytes) });
        pid
    };

    let (done_ev, status_ev) = {
        let mut st = entry.state.lock().unwrap();
        st.run.status = RlRunStatus::Done;
        st.run.phase = RlRunPhase::Done;
        st.run.phase_detail = None;
        st.run.policy_id = Some(policy_id.clone());
        st.run.finished = Some(rfc3339(unix_now()));
        (
            RlRunDone {
                mean_return: st.run.mean_return,
                best_return: st.run.best_return,
                policy_id: Some(policy_id),
            },
            MockRlRunEntry::status_event(&st.run),
        )
    };
    entry.broadcast(&RlEvent::Done(done_ev));
    entry.broadcast(&RlEvent::Status(status_ev));
}

fn finish_mock_stopped(entry: &MockRlRunEntry) {
    let status_ev = {
        let mut st = entry.state.lock().unwrap();
        st.run.status = RlRunStatus::Stopped;
        st.run.phase = RlRunPhase::Stopped;
        st.run.phase_detail = None;
        st.run.finished = Some(rfc3339(unix_now()));
        MockRlRunEntry::status_event(&st.run)
    };
    entry.broadcast(&RlEvent::Stopped);
    entry.broadcast(&RlEvent::Status(status_ev));
}
