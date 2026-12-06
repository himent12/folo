//! Closed-loop autonomous GPU MPC gameplay & matched-seed benchmark:
//! runs **MPC World Model** (`WorldPlanner`), **Random**, and **Scripted Oracle** side by side
//! across identical episode seeds, reporting return stats, survival length, MPC latency/Hz,
//! branches/sec, `% of scripted oracle`, `play_report.json`, and an optional interactive HTML5
//! side-by-side replay viewer.

use std::path::PathBuf;
use std::time::Instant;

use folo_data::{
    Rng, mix_seed,
    world::{Policy, PolicyKind, ScriptedPolicy},
};
use folo_world::{PlannerKind, Result, ValueBootstrappedScorer, WorldError, WorldModel, WorldPlanner};
use serde::{Deserialize, Serialize};

use crate::args::PlayArgs;
use crate::games::{GameSpec, find_game, format_action};
use crate::model_io::{LoadedModelInfo, load_any_world_model, resolve_device, validate_model_matches_game};
use crate::rollout_util::{
    advance_state_memory_only, init_rollout_state, step_rollout_state, sync_state_with_real_observation,
};
use crate::value_io::{load_and_validate_value_head, validate_value_weight};
use crate::viewer::{PlayReplayFrame, PolicyComparisonChart, write_play_html};

/// Aggregate return & survival statistics for one policy over `episodes` matched seeds.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PolicySummary {
    pub episodes: usize,
    pub mean_return: f32,
    pub min_return: f32,
    pub max_return: f32,
    pub mean_steps: f32,
    pub episode_returns: Vec<f32>,
    pub episode_steps: Vec<usize>,
}

impl PolicySummary {
    fn from_runs(returns: Vec<f32>, steps: Vec<usize>) -> Self {
        let n = returns.len().max(1);
        let mean_return = returns.iter().sum::<f32>() / (n as f32);
        let min_return = returns.iter().copied().fold(f32::INFINITY, f32::min);
        let max_return = returns.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mean_steps = (steps.iter().sum::<usize>() as f32) / (n as f32);
        Self {
            episodes: returns.len(),
            mean_return,
            min_return: if min_return.is_finite() { min_return } else { 0.0 },
            max_return: if max_return.is_finite() { max_return } else { 0.0 },
            mean_steps,
            episode_returns: returns,
            episode_steps: steps,
        }
    }
}

/// Complete JSON report written to `<out>/play_report.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlayBenchmarkReport {
    pub game: String,
    pub category: String,
    pub model_info: LoadedModelInfo,
    pub planner: PlannerKind,
    pub horizon: usize,
    pub value_bootstrapped_mpc: bool,
    pub value_head_path: Option<PathBuf>,
    pub value_weight: f32,
    pub steps_limit: usize,
    pub mpc: PolicySummary,
    pub random: PolicySummary,
    pub scripted: PolicySummary,
    pub mpc_pct_of_oracle: Option<f32>,
    pub mpc_decision_ms: f64,
    pub mpc_decision_hz: f64,
    pub total_branches_evaluated: usize,
    pub branches_per_sec: f64,
    pub html_replay: Option<PathBuf>,
}

fn eval_baseline_policy(
    spec: &GameSpec,
    resolution: [u32; 2],
    continuous: Option<bool>,
    steps_limit: usize,
    seeds: &[u64],
    kind: PolicyKind,
) -> Result<PolicySummary> {
    let mut returns = Vec::with_capacity(seeds.len());
    let mut ep_steps = Vec::with_capacity(seeds.len());
    for (idx, &ep_seed) in seeds.iter().enumerate() {
        let mut env = spec.make_env(Some(resolution), steps_limit, continuous)?;
        let space = env.action_space();
        let mut policy = ScriptedPolicy::new(kind.clone());
        policy.reset();
        let mut act_rng = Rng::derive(&[ep_seed, idx as u64, 0xB45E_114E]);
        let init = env.reset(ep_seed);
        let mut info = init.info;
        let mut total_r = 0.0f32;
        let mut took = 0usize;
        for _ in 0..steps_limit {
            let act = policy.act(spec.name, &space, &info, &mut act_rng);
            let out = env.step(&act);
            total_r += out.reward;
            took += 1;
            info = out.info;
            if out.done.is_done() {
                break;
            }
        }
        returns.push(total_r);
        ep_steps.push(took);
    }
    Ok(PolicySummary::from_runs(returns, ep_steps))
}

fn compute_oracle_pct(mpc_mean: f32, scripted_mean: f32) -> Option<f32> {
    if !mpc_mean.is_finite() || !scripted_mean.is_finite() || scripted_mean.abs() < 1e-4 {
        return None;
    }
    if scripted_mean > 0.0 { Some((mpc_mean / scripted_mean) * 100.0) } else { None }
}

/// Run closed-loop MPC gameplay + matched-seed Random/Scripted benchmarks.
pub fn run_play(args: &PlayArgs) -> Result<PlayBenchmarkReport> {
    if args.episodes == 0 || args.steps == 0 {
        return Err(WorldError::Invalid("play requires --episodes >= 1 and --steps >= 1".into()));
    }
    validate_value_weight(args.value_weight)?;
    let spec = find_game(&args.game)?;
    let device = resolve_device(args.device)?;
    let sample_cfg = args.sampling.to_sample_config()?;
    let (model, info) = load_any_world_model(&args.model, args.vae.as_deref(), device)?;

    let inferred_continuous = match args.continuous {
        Some(c) => Some(c),
        None => Some(model.config().action.is_continuous()),
    };
    let resolution = info.image_size;
    let probe_env = spec.make_env(Some(resolution), args.steps, inferred_continuous)?;
    let action_space = probe_env.action_space();
    validate_model_matches_game(spec.name, &action_space, &model, &info)?;

    let planner_cfg = spec.planner_config(
        &action_space,
        args.planner.planner,
        args.planner.horizon,
        args.planner.branches,
        args.planner.beam_width,
        args.planner.iterations,
        args.planner.discount,
        args.planner.terminal_penalty,
        args.seed,
    )?;

    let value_head = match args.value_head.as_deref() {
        Some(path) => Some(load_and_validate_value_head(
            path,
            device,
            spec.name,
            &model,
            &info,
            &planner_cfg,
            args.value_weight,
        )?),
        None => None,
    };
    let value_bootstrapped_mpc = value_head.is_some() && args.value_weight > 0.0;
    let mut value_scorer = match value_head.as_ref().filter(|_| value_bootstrapped_mpc) {
        Some(vh) => Some(
            ValueBootstrappedScorer::from_planner_config(vh, &planner_cfg)?
                .with_value_weight(args.value_weight)?,
        ),
        None => None,
    };
    let value_label =
        if value_bootstrapped_mpc { format!("ON (w={:.2})", args.value_weight) } else { "OFF".into() };

    println!(
        "=== FOLO World Game Player: PLAY (Closed-Loop MPC) ===\n  game={} ({}) | model={} ({}/{}) | planner={:?} (H={}) | value_mpc={} | episodes={} | steps={} | device={:?}",
        spec.name,
        spec.category.label(),
        info.arch,
        info.backbone.as_str(),
        info.mode.as_str(),
        planner_cfg.kind,
        planner_cfg.horizon,
        value_label,
        args.episodes,
        args.steps,
        device
    );

    let mut planner = WorldPlanner::new(model, sample_cfg, action_space.clone(), planner_cfg.clone())?;
    let ep_seeds: Vec<u64> =
        (0..args.episodes).map(|e| mix_seed(&[args.seed, e as u64, 0x91A7_E915])).collect();

    let mut mpc_returns = Vec::with_capacity(args.episodes);
    let mut mpc_steps = Vec::with_capacity(args.episodes);
    let mut total_plan_secs = 0.0f64;
    let mut total_decisions = 0usize;
    let mut total_branches = 0usize;
    let mut best_replay: Option<(f32, Vec<PlayReplayFrame>)> = None;

    for (ep_idx, &ep_seed) in ep_seeds.iter().enumerate() {
        planner.reset_warm_start();
        let mut env = spec.make_env(Some(resolution), args.steps, inferred_continuous)?;
        let init = env.reset(ep_seed);
        let mut state = init_rollout_state(planner.engine().model(), &[init.frame], &[], ep_seed)?;

        let mut ep_return = 0.0f32;
        let mut ep_took = 0usize;
        let mut replay_frames = Vec::with_capacity(args.steps);

        for step_idx in 0..args.steps {
            let t_plan = Instant::now();
            let plan = match value_scorer.as_mut() {
                Some(scorer) => planner.plan_from_state_with_scorer(&state, scorer)?,
                None => planner.plan_from_state(&state)?,
            };
            total_plan_secs += t_plan.elapsed().as_secs_f64();
            total_decisions += 1;
            total_branches += plan.branches_evaluated;

            // Only decode 1-step imagined pixels when exporting HTML5 replay; when only recurrent
            // memory needs advancing, skip VAE decode and RGB readbacks completely.
            let (pred_opt, next_mem) = if args.html_out.is_some() {
                let mut pred_state = state.clone();
                let pred = step_rollout_state(
                    planner.engine().model(),
                    &mut pred_state,
                    &plan.best_action,
                    &sample_cfg,
                )?;
                (Some(pred), pred_state.memory)
            } else if state.memory.is_some() {
                let mem = advance_state_memory_only(
                    planner.engine().model(),
                    &state,
                    &plan.best_action,
                    &sample_cfg,
                )?;
                (None, mem)
            } else {
                (None, None)
            };

            let real = env.step(&plan.best_action);
            ep_return += real.reward;
            ep_took += 1;

            if let Some(pred) = pred_opt {
                replay_frames.push(PlayReplayFrame {
                    step: step_idx + 1,
                    action_label: format_action(&plan.best_action, &action_space),
                    real_frame: real.frame.clone(),
                    pred_frame: pred.frame,
                    real_reward: real.reward,
                    pred_reward: pred.reward,
                    done_prob: pred.done_prob,
                    real_done: real.done.is_done(),
                    cumulative_return: ep_return,
                });
            }

            sync_state_with_real_observation(
                planner.engine().model(),
                &mut state,
                &real.frame,
                &plan.best_action,
                next_mem,
            )?;

            if real.done.is_done() {
                break;
            }
        }

        println!(
            "   [mpc] ep {:2}/{}: return={:+.2}, steps={}",
            ep_idx + 1,
            args.episodes,
            ep_return,
            ep_took
        );
        mpc_returns.push(ep_return);
        mpc_steps.push(ep_took);
        if args.html_out.is_some() && best_replay.as_ref().is_none_or(|(best_r, _)| ep_return > *best_r) {
            best_replay = Some((ep_return, replay_frames));
        }
    }

    let mpc = PolicySummary::from_runs(mpc_returns, mpc_steps);
    let random = eval_baseline_policy(
        spec,
        resolution,
        inferred_continuous,
        args.steps,
        &ep_seeds,
        PolicyKind::Random { sticky_prob: 0.25 },
    )?;
    let scripted = eval_baseline_policy(
        spec,
        resolution,
        inferred_continuous,
        args.steps,
        &ep_seeds,
        PolicyKind::Expert,
    )?;

    let mpc_pct_of_oracle = compute_oracle_pct(mpc.mean_return, scripted.mean_return);
    let mpc_decision_ms =
        if total_decisions > 0 { (total_plan_secs * 1000.0) / (total_decisions as f64) } else { 0.0 };
    let mpc_decision_hz =
        if total_plan_secs > 1e-9 { (total_decisions as f64) / total_plan_secs } else { 0.0 };
    let branches_per_sec =
        if total_plan_secs > 1e-9 { (total_branches as f64) / total_plan_secs } else { 0.0 };

    if let (Some(html_path), Some((_, frames))) = (&args.html_out, best_replay) {
        let chart = PolicyComparisonChart {
            mpc_mean: mpc.mean_return,
            random_mean: random.mean_return,
            scripted_mean: scripted.mean_return,
            oracle_pct: mpc_pct_of_oracle,
        };
        let title = format!("FOLO World Model MPC Play — {}", spec.title);
        let subtitle = format!(
            "{} ({}) | {} ({}/{}) | {:?} H={} | value_mpc={} | {:.1} ms/step ({:.1} Hz)",
            spec.name,
            spec.category.label(),
            info.arch,
            info.backbone.as_str(),
            info.mode.as_str(),
            planner_cfg.kind,
            planner_cfg.horizon,
            value_label,
            mpc_decision_ms,
            mpc_decision_hz,
        );
        write_play_html(
            html_path,
            &title,
            &subtitle,
            spec.default_fps,
            &frames,
            &chart,
            value_bootstrapped_mpc,
            args.value_weight,
        )?;
        println!("   Saved interactive HTML5 replay -> {}", html_path.display());
    }

    let report = PlayBenchmarkReport {
        game: spec.name.into(),
        category: spec.category.label().into(),
        model_info: info,
        planner: planner_cfg.kind,
        horizon: planner_cfg.horizon,
        value_bootstrapped_mpc,
        value_head_path: args.value_head.clone(),
        value_weight: args.value_weight,
        steps_limit: args.steps,
        mpc,
        random,
        scripted,
        mpc_pct_of_oracle,
        mpc_decision_ms,
        mpc_decision_hz,
        total_branches_evaluated: total_branches,
        branches_per_sec,
        html_replay: args.html_out.clone(),
    };

    std::fs::create_dir_all(&args.out)?;
    let report_path = args.out.join("play_report.json");
    let report_json =
        serde_json::to_string_pretty(&report).map_err(|e| WorldError::Invalid(e.to_string()))?;
    std::fs::write(&report_path, report_json)?;

    println!(
        "\n--- Matched-Seed Benchmark ({} episodes) ---\n  MPC World Model : mean={:+.2} (min={:+.2}, max={:+.2}, steps={:.1})\n  Random Baseline : mean={:+.2} (min={:+.2}, max={:+.2}, steps={:.1})\n  Scripted Oracle : mean={:+.2} (min={:+.2}, max={:+.2}, steps={:.1})\n  Oracle Score    : {}\n  MPC Speed       : {:.2} ms/decision ({:.1} Hz) | {:.0} branches/s\n  Report          : {}",
        report.mpc.episodes,
        report.mpc.mean_return,
        report.mpc.min_return,
        report.mpc.max_return,
        report.mpc.mean_steps,
        report.random.mean_return,
        report.random.min_return,
        report.random.max_return,
        report.random.mean_steps,
        report.scripted.mean_return,
        report.scripted.min_return,
        report.scripted.max_return,
        report.scripted.mean_steps,
        report.mpc_pct_of_oracle.map_or_else(|| "n/a".into(), |p| format!("{p:.1}%")),
        report.mpc_decision_ms,
        report.mpc_decision_hz,
        report.branches_per_sec,
        report_path.display(),
    );

    Ok(report)
}
