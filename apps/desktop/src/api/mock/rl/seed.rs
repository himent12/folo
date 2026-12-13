//! Seeded demo data for [`MockRl`]: coding agents, base models, initial environments,
//! a completed demo RL run, and its saved RL policy.

use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use crate::api::time;
use crate::api::*;

use super::super::MOCK_NOW;
use super::{MockRlInner, MockRlRunEntry};

pub(super) fn default_discrete_actions() -> WorldActionSpace {
    WorldActionSpace::Discrete {
        names: ["stay", "up", "down", "left", "right"].into_iter().map(Into::into).collect(),
    }
}

fn mock_rl_agents() -> Vec<LabelAgent> {
    use {LabelAgentId as Id, LabelEffort as Eff};
    let claude_m = &[("sonnet", "Sonnet", false), ("haiku", "Haiku", false), ("opus", "Opus", false)][..];
    let codex_m = &[("o3", "o3", true), ("codex-mini", "codex-mini", true)][..];
    let agy_m = &[
        ("gemini-4-neon", "Gemini 4 Neon", false),
        ("gemini-4-hydrogen", "Gemini 4 Hydrogen", false),
        ("gemini-4-carbon", "Gemini 4 Carbon", false),
        ("gemini-4-argon", "Gemini 4 Argon", false),
    ][..];
    [
        (Id::Claude, "Claude Code", "2.1.30", claude_m, Some("sonnet"), Eff::Medium, false),
        (Id::Codex, "Codex", "0.42.0", codex_m, Some("o3"), Eff::Medium, true),
        (Id::Antigravity, "Antigravity", "1.5.13", agy_m, Some("gemini-4-neon"), Eff::High, false),
    ]
    .into_iter()
    .map(|(id, name, ver, list, def, default_effort, fast)| LabelAgent {
        id,
        name: name.into(),
        available: true,
        version: Some(ver.into()),
        models: list.iter().map(|&(i, l, f)| LabelModel { id: i.into(), label: l.into(), fast: f }).collect(),
        default_model: def.map(Into::into),
        default_effort,
        fast,
        hint: None,
    })
    .collect()
}

pub(super) fn seed_rl_inner() -> MockRlInner {
    let h = |hours: f64| time::format(MOCK_NOW - (hours * 3600.0) as i64);
    let arena_act = default_discrete_actions();
    let breakout_act =
        WorldActionSpace::Discrete { names: ["stay", "left", "right"].into_iter().map(Into::into).collect() };
    let drive_act = WorldActionSpace::Continuous {
        dim: 2,
        names: vec!["steer".into(), "throttle".into()],
        low: vec![-1.0, -1.0],
        high: vec![1.0, 1.0],
    };
    let arena_cls: Vec<String> = ["agent", "target", "hazard"].into_iter().map(Into::into).collect();
    let shapes5: Vec<String> =
        ["circle", "square", "triangle", "star", "hexagon"].into_iter().map(Into::into).collect();
    let shapes3: Vec<String> = ["circle", "square", "triangle"].into_iter().map(Into::into).collect();

    let base_models = vec![
        RlBaseModel {
            id: "omni:om_arena_n".into(),
            source_id: "om_arena_n".into(),
            kind: RlBaseModelKind::Omni,
            name: "arena-omni-n".into(),
            arch: "folo-omni-n".into(),
            classes: arena_cls.clone(),
            resolution: [64, 64],
            action_space: Some(arena_act.clone()),
            predict_reward_done: true,
            size_bytes: 16_420_000,
            created: h(14.0),
            path: None,
            ready_for_direct_rl: true,
        },
        RlBaseModel {
            id: "world:wm_arena".into(),
            source_id: "wm_arena".into(),
            kind: RlBaseModelKind::World,
            name: "arena-world-n".into(),
            arch: "folo-world-n".into(),
            classes: arena_cls.clone(),
            resolution: [64, 64],
            action_space: Some(arena_act.clone()),
            predict_reward_done: true,
            size_bytes: 13_698_432,
            created: h(37.0),
            path: None,
            ready_for_direct_rl: false,
        },
        RlBaseModel {
            id: "world:wm_breakout".into(),
            source_id: "wm_breakout".into(),
            kind: RlBaseModelKind::World,
            name: "breakout-world-n".into(),
            arch: "folo-world-n".into(),
            classes: vec!["paddle".into(), "ball".into(), "brick".into()],
            resolution: [64, 64],
            action_space: Some(breakout_act.clone()),
            predict_reward_done: true,
            size_bytes: 13_678_432,
            created: h(21.1),
            path: None,
            ready_for_direct_rl: false,
        },
        RlBaseModel {
            id: "world:wm_drive".into(),
            source_id: "wm_drive".into(),
            kind: RlBaseModelKind::World,
            name: "drive-world-s".into(),
            arch: "folo-world-s".into(),
            classes: vec!["car".into(), "lane".into(), "cone".into()],
            resolution: [64, 64],
            action_space: Some(drive_act),
            predict_reward_done: true,
            size_bytes: 44_978_432,
            created: h(16.0),
            path: None,
            ready_for_direct_rl: false,
        },
        RlBaseModel {
            id: "detect:m_44c0".into(),
            source_id: "m_44c0".into(),
            kind: RlBaseModelKind::Detect,
            name: "shapes-hard-s-best".into(),
            arch: "folo-s".into(),
            classes: shapes5,
            resolution: [640, 640],
            action_space: None,
            predict_reward_done: false,
            size_bytes: 18_900_000,
            created: h(6.5),
            path: None,
            ready_for_direct_rl: false,
        },
        RlBaseModel {
            id: "detect:m_31aa".into(),
            source_id: "m_31aa".into(),
            kind: RlBaseModelKind::Detect,
            name: "shapes-n-best".into(),
            arch: "folo-n".into(),
            classes: shapes3,
            resolution: [640, 640],
            action_space: None,
            predict_reward_done: false,
            size_bytes: 5_400_000,
            created: h(52.0),
            path: None,
            ready_for_direct_rl: false,
        },
        RlBaseModel {
            id: "omni-rl:rlpol_demo1".into(),
            source_id: "rlpol_demo1".into(),
            kind: RlBaseModelKind::OmniRl,
            name: "arena-chase-policy".into(),
            arch: "folo-omni-rl-n".into(),
            classes: arena_cls.clone(),
            resolution: [64, 64],
            action_space: Some(arena_act.clone()),
            predict_reward_done: true,
            size_bytes: 17_240_000,
            created: h(4.0),
            path: None,
            ready_for_direct_rl: true,
        },
    ];

    let envs = vec![
        RlEnv {
            id: "builtin_arena_chase".into(),
            name: "Arena Chase".into(),
            description: "Navigate a 2D arena to capture moving targets while steering around hazards."
                .into(),
            source: RlEnvSource::Builtin,
            difficulty: RlEnvDifficulty::Easy,
            base_model_id: None,
            base_model_kind: None,
            rationale: Some("Baseline control and target tracking.".into()),
            goal: None,
            generated_by: None,
            resolution: [64, 64],
            fps: 15.0,
            max_steps: 120,
            action_space: arena_act.clone(),
            classes: arena_cls.clone(),
            objectives: vec![OmniPlanObjective::NeuralReward { weight: 1.0 }],
            spec: None,
            preview_url: "/api/rl/envs/builtin_arena_chase/preview".into(),
            created: h(72.0),
        },
        RlEnv {
            id: "builtin_breakout_rally".into(),
            name: "Breakout Rally".into(),
            description: "Deflect high-speed rebounds and clear upper brick clusters without dropping."
                .into(),
            source: RlEnvSource::Builtin,
            difficulty: RlEnvDifficulty::Medium,
            base_model_id: None,
            base_model_kind: None,
            rationale: Some("Timing and velocity anticipation.".into()),
            goal: None,
            generated_by: None,
            resolution: [64, 64],
            fps: 15.0,
            max_steps: 160,
            action_space: breakout_act,
            classes: vec!["paddle".into(), "ball".into(), "brick".into()],
            objectives: vec![OmniPlanObjective::NeuralReward { weight: 1.0 }],
            spec: None,
            preview_url: "/api/rl/envs/builtin_breakout_rally/preview".into(),
            created: h(72.0),
        },
        RlEnv {
            id: "rlenv_evasion_01".into(),
            name: "Hazard Evasion Corridor".into(),
            description: "Narrow corridor with alternating sweeping hazards guarding a high-value beacon."
                .into(),
            source: RlEnvSource::Agent,
            difficulty: RlEnvDifficulty::Hard,
            base_model_id: Some("omni:om_arena_n".into()),
            base_model_kind: Some(RlBaseModelKind::Omni),
            rationale: Some(
                "Forces multi-step planning through tight gaps instead of greedy target pursuit.".into(),
            ),
            goal: Some("Improve hazard avoidance under tight timing".into()),
            generated_by: Some(RlEnvGenerator {
                agent: LabelAgentId::Codex,
                model: Some("o3".into()),
                effort: Some(LabelEffort::Medium),
            }),
            resolution: [64, 64],
            fps: 15.0,
            max_steps: 140,
            action_space: arena_act.clone(),
            classes: arena_cls.clone(),
            objectives: vec![OmniPlanObjective::NeuralReward { weight: 1.0 }],
            spec: Some(serde_json::json!({ "template": "corridor", "hazards": 4, "speed": 1.3 })),
            preview_url: "/api/rl/envs/rlenv_evasion_01/preview".into(),
            created: h(10.0),
        },
        RlEnv {
            id: "rlenv_adversarial_02".into(),
            name: "Shifting Decoy Arena".into(),
            description: "Adversarial arena with pulsing decoys and sudden lateral hazard bursts.".into(),
            source: RlEnvSource::Agent,
            difficulty: RlEnvDifficulty::Adversarial,
            base_model_id: Some("omni:om_arena_n".into()),
            base_model_kind: Some(RlBaseModelKind::Omni),
            rationale: Some(
                "Exposes visual shortcut policies by swapping decoy polarity mid-episode.".into(),
            ),
            goal: Some("Improve hazard avoidance under tight timing".into()),
            generated_by: Some(RlEnvGenerator {
                agent: LabelAgentId::Antigravity,
                model: Some("gemini-4-neon".into()),
                effort: Some(LabelEffort::High),
            }),
            resolution: [64, 64],
            fps: 15.0,
            max_steps: 180,
            action_space: arena_act.clone(),
            classes: arena_cls,
            objectives: vec![OmniPlanObjective::NeuralReward { weight: 1.0 }],
            spec: Some(serde_json::json!({ "template": "decoy_burst", "decoys": 3, "speed": 1.6 })),
            preview_url: "/api/rl/envs/rlenv_adversarial_02/preview".into(),
            created: h(9.5),
        },
    ];

    let demo_cfg = RlRunConfig {
        name: Some("arena-curriculum-rl".into()),
        base_model_id: "omni:om_arena_n".into(),
        env_ids: vec!["builtin_arena_chase".into(), "rlenv_evasion_01".into()],
        preset: RlPreset::Balanced,
        iterations: 12,
        episodes_per_env: 4,
        dyna_rounds: 2,
        horizon: 6,
        batch_size: 8,
        adapt_epochs: 1,
        device: "auto".into(),
        amp: true,
        ranked: false,
        seed: 42,
        objectives: Vec::new(),
    };
    let demo_iters: Vec<RlRunIteration> = (1..=12)
        .map(|it| {
            let f = it as f32 / 12.0;
            RlRunIteration {
                iteration: it,
                total_iterations: 12,
                actor_loss: 0.42 * (-1.4 * f).exp() + 0.05,
                critic_loss: 0.65 * (-1.6 * f).exp() + 0.08,
                entropy: 1.35 - 0.52 * f,
                mean_return: 3.4 + 11.4 * f + (it as f32 * 0.9).sin() * 0.45,
                elapsed_s: it as f64 * 4.2,
            }
        })
        .collect();
    let demo_scores = vec![
        RlEnvScore {
            env_id: "builtin_arena_chase".into(),
            env_name: "Arena Chase".into(),
            mean_return: 16.4,
            episodes: 4,
        },
        RlEnvScore {
            env_id: "rlenv_evasion_01".into(),
            env_name: "Hazard Evasion Corridor".into(),
            mean_return: 13.2,
            episodes: 4,
        },
    ];
    let demo_run = RlRun {
        id: "rlrun_demo1".into(),
        name: "arena-curriculum-rl".into(),
        status: RlRunStatus::Done,
        phase: RlRunPhase::Done,
        phase_detail: Some("Saved trained policy rlpol_demo1".into()),
        base_model_id: "omni:om_arena_n".into(),
        base_model_kind: RlBaseModelKind::Omni,
        base_model_name: "arena-omni-n".into(),
        env_ids: vec!["builtin_arena_chase".into(), "rlenv_evasion_01".into()],
        env_names: vec!["Arena Chase".into(), "Hazard Evasion Corridor".into()],
        config: demo_cfg,
        transfer: Some(RlTransferSummary {
            source_task: "omni".into(),
            loaded_tensors: 56,
            total_tensors: 62,
            note: Some("Direct Omni backbone & world head loaded; initialized actor-critic heads.".into()),
        }),
        iteration: 12,
        total_iterations: 12,
        mean_return: Some(14.8),
        best_return: Some(15.2),
        env_scores: demo_scores.clone(),
        policy_id: Some("rlpol_demo1".into()),
        error: None,
        created: h(4.5),
        started: Some(h(4.48)),
        finished: Some(h(4.0)),
    };
    let demo_policy = RlPolicy {
        id: "rlpol_demo1".into(),
        name: "arena-chase-policy".into(),
        run_id: Some("rlrun_demo1".into()),
        base_model_id: "omni:om_arena_n".into(),
        base_model_kind: RlBaseModelKind::Omni,
        base_model_name: "arena-omni-n".into(),
        env_ids: vec!["builtin_arena_chase".into(), "rlenv_evasion_01".into()],
        action_space: arena_act,
        mean_return: Some(14.8),
        size_bytes: 17_240_000,
        created: h(4.0),
    };
    let runs = vec![MockRlRunEntry {
        run: demo_run,
        metrics: RlRunMetrics {
            run_id: "rlrun_demo1".into(),
            iterations: demo_iters,
            env_scores: demo_scores,
        },
        subscribers: Vec::new(),
        stop_flag: Arc::new(AtomicBool::new(false)),
    }];

    MockRlInner { agents: mock_rl_agents(), base_models, envs, runs, policies: vec![demo_policy], seq: 10 }
}
