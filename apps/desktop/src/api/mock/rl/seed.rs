//! Seeded demo data for [`MockRl`]: coding agents, base models, initial environments,
//! a completed demo RL run, and its saved RL policy.

use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use crate::api::time;
use crate::api::*;

use super::super::{AgentCatalog, MOCK_NOW};
use super::{MockRlInner, MockRlRunEntry};

crate::impl_fns! { pub(super) fn default_discrete_actions() -> WorldActionSpace => WorldActionSpace::Discrete { names: ["stay", "up", "down", "left", "right"].into_iter().map(Into::into).collect(), }; }

pub(super) fn seed_rl_inner() -> MockRlInner {
    let h = |hours: f64| time::format(MOCK_NOW - (hours * 3600.0) as i64);
    use RlBaseModelKind::{Detect, Omni, OmniRl, World};

    let arena_act = default_discrete_actions();
    let breakout_act =
        WorldActionSpace::Discrete { names: ["stay", "left", "right"].into_iter().map(Into::into).collect() };
    let drive_act = WorldActionSpace::Continuous {
        dim: 2,
        names: vec!["steer".into(), "throttle".into()],
        low: vec![-1.0, -1.0],
        high: vec![1.0, 1.0],
    };
    let shapes = ["circle", "square", "triangle", "star", "hexagon"];
    let classes = |names: &[&str]| names.iter().map(|s| String::from(*s)).collect();

    let arena = || classes(&["agent", "target", "hazard"]);
    let breakout = || classes(&["paddle", "ball", "brick"]);

    let model = |kind: RlBaseModelKind,
                 source: &str,
                 name: &str,
                 arch: &str,
                 (classes, action_space),
                 size_bytes,
                 age| {
        let side = if kind == Detect { 640 } else { 64 };
        RlBaseModel {
            id: [kind.as_str(), ":", source].concat(),
            source_id: source.into(),
            kind,
            name: name.into(),
            arch: arch.into(),
            classes,
            resolution: [side, side],
            action_space,
            predict_reward_done: kind != Detect,
            size_bytes,
            created: h(age),
            path: None,
            ready_for_direct_rl: matches!(kind, Omni | OmniRl),
        }
    };
    let arena_model = || (arena(), Some(arena_act.clone()));
    let breakout_model = (breakout(), Some(breakout_act.clone()));
    let drive_model = (classes(&["car", "lane", "cone"]), Some(drive_act));
    let base_models = vec![
        model(Omni, "om_arena_n", "arena-omni-n", "folo-omni-n", arena_model(), 16_420_000, 14.0),
        model(World, "wm_arena", "arena-world-n", "folo-world-n", arena_model(), 13_698_432, 37.0),
        model(World, "wm_breakout", "breakout-world-n", "folo-world-n", breakout_model, 13_678_432, 21.1),
        model(World, "wm_drive", "drive-world-s", "folo-world-s", drive_model, 44_978_432, 16.0),
        model(Detect, "m_44c0", "shapes-hard-s-best", "folo-s", (classes(&shapes), None), 18_900_000, 6.5),
        model(Detect, "m_31aa", "shapes-n-best", "folo-n", (classes(&shapes[..3]), None), 5_400_000, 52.0),
        model(OmniRl, "rlpol_demo1", "arena-chase-policy", "folo-omni-rl-n", arena_model(), 17_240_000, 4.0),
    ];

    let env = |id: &str,
               name: &str,
               description: &str,
               difficulty,
               rationale: &str,
               max_steps,
               (classes, action_space),
               created| RlEnv {
        id: id.into(),
        name: name.into(),
        description: description.into(),
        source: RlEnvSource::Builtin,
        difficulty,
        base_model_id: None,
        base_model_kind: None,
        rationale: Some(rationale.into()),
        goal: None,
        generated_by: None,
        resolution: [64, 64],
        fps: 15.0,
        max_steps,
        action_space,
        classes,
        objectives: vec![OmniPlanObjective::NeuralReward { weight: 1.0 }],
        spec: None,
        preview_url: ["/api/rl/envs/", id, "/preview"].concat(),
        created,
    };
    let generated = |env, agent, model: &str, effort, spec| RlEnv {
        source: RlEnvSource::Agent,
        base_model_id: Some("omni:om_arena_n".into()),
        base_model_kind: Some(Omni),
        goal: Some("Improve hazard avoidance under tight timing".into()),
        generated_by: Some(RlEnvGenerator { agent, model: Some(model.into()), effort: Some(effort) }),
        spec: Some(spec),
        ..env
    };
    let arena_env = || (arena(), arena_act.clone());
    let builtin_created = h(72.0);
    let envs = vec![
        env(
            "builtin_arena_chase",
            "Arena Chase",
            "Navigate a 2D arena to capture moving targets while steering around hazards.",
            RlEnvDifficulty::Easy,
            "Baseline control and target tracking.",
            120,
            arena_env(),
            builtin_created.clone(),
        ),
        env(
            "builtin_breakout_rally",
            "Breakout Rally",
            "Deflect high-speed rebounds and clear upper brick clusters without dropping.",
            RlEnvDifficulty::Medium,
            "Timing and velocity anticipation.",
            160,
            (breakout(), breakout_act),
            builtin_created,
        ),
        generated(
            env(
                "rlenv_evasion_01",
                "Hazard Evasion Corridor",
                "Narrow corridor with alternating sweeping hazards guarding a high-value beacon.",
                RlEnvDifficulty::Hard,
                "Forces multi-step planning through tight gaps instead of greedy target pursuit.",
                140,
                arena_env(),
                h(10.0),
            ),
            LabelAgentId::Codex,
            "o3",
            LabelEffort::Medium,
            serde_json::json!({ "template": "corridor", "hazards": 4, "speed": 1.3 }),
        ),
        generated(
            env(
                "rlenv_adversarial_02",
                "Shifting Decoy Arena",
                "Adversarial arena with pulsing decoys and sudden lateral hazard bursts.",
                RlEnvDifficulty::Adversarial,
                "Exposes visual shortcut policies by swapping decoy polarity mid-episode.",
                180,
                arena_env(),
                h(9.5),
            ),
            LabelAgentId::Antigravity,
            "gemini-4-neon",
            LabelEffort::High,
            serde_json::json!({ "template": "decoy_burst", "decoys": 3, "speed": 1.6 }),
        ),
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
    let iterations = demo_cfg.iterations;
    let demo_iters: Vec<RlRunIteration> = (1..=iterations)
        .map(|it| {
            let f = it as f32 / iterations as f32;
            RlRunIteration {
                iteration: it,
                total_iterations: iterations,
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
    let policy_created = h(4.0);
    let demo_run = RlRun {
        id: "rlrun_demo1".into(),
        name: "arena-curriculum-rl".into(),
        status: RlRunStatus::Done,
        phase: RlRunPhase::Done,
        phase_detail: Some("Saved trained policy rlpol_demo1".into()),
        base_model_id: demo_cfg.base_model_id.clone(),
        base_model_kind: RlBaseModelKind::Omni,
        base_model_name: "arena-omni-n".into(),
        env_ids: demo_cfg.env_ids.clone(),
        env_names: vec!["Arena Chase".into(), "Hazard Evasion Corridor".into()],
        config: demo_cfg,
        transfer: Some(RlTransferSummary {
            source_task: "omni".into(),
            loaded_tensors: 56,
            total_tensors: 62,
            note: Some("Direct Omni backbone & world head loaded; initialized actor-critic heads.".into()),
        }),
        iteration: iterations,
        total_iterations: iterations,
        mean_return: Some(14.8),
        best_return: Some(15.2),
        env_scores: demo_scores.clone(),
        policy_id: Some("rlpol_demo1".into()),
        error: None,
        created: h(4.5),
        started: Some(h(4.48)),
        finished: Some(policy_created.clone()),
    };
    let demo_policy = RlPolicy {
        id: "rlpol_demo1".into(),
        name: "arena-chase-policy".into(),
        run_id: Some(demo_run.id.clone()),
        base_model_id: demo_run.base_model_id.clone(),
        base_model_kind: demo_run.base_model_kind,
        base_model_name: demo_run.base_model_name.clone(),
        env_ids: demo_run.env_ids.clone(),
        action_space: arena_act,
        mean_return: demo_run.mean_return,
        size_bytes: 17_240_000,
        created: policy_created,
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

    MockRlInner {
        agents: AgentCatalog::Rl.agents(),
        base_models,
        envs,
        runs,
        policies: vec![demo_policy],
        seq: 10,
    }
}
