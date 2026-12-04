//! 4-axis world-model benchmark evaluation engine (`evaluate_world_entry`, `evaluate_world_suite`).
//!
//! All math uses IEEE 754 basic operations (`+ - * / sqrt`) and [`folo_data::world::metrics`] (zero `libm`).
//! Parallel work (ground-truth episode simulation, per-step SSIM/PSNR/L1/tracking) collects into fixed-order
//! vectors and accumulates sequentially in `f64`, guaranteeing bit-identical outputs across OS, build profile,
//! and rayon thread count.

use folo_data::world::{
    Action, ActionSpace, DoneFlag, EntityState, EnvConfig, Policy, ScriptedPolicy, StepOut, create_env, l1,
    motion_delta_error, motion_delta_l1, mse, psnr, ssim, track_entities_by_color,
};
use folo_data::{Image, Rng, mix_seed};
use rayon::prelude::*;

use super::config::WorldBenchConfig;
use super::report::{
    CounterfactualMetrics, EntityTrackingMetrics, HorizonMetrics, HorizonStepMetrics, RewardDoneMetrics,
    WorldBenchReport, WorldEnvReport, clean_f64,
};
use super::{MAX_PSNR_DB, Result, WorldBenchError, WorldEntry, WorldRolloutContext, WorldStepPrediction};

// Canonical entity colours matching `crates/folo-data/src/world/env/{arena,breakout,drive}.rs`.
const ARENA_PLAYER_RGB: [u8; 3] = [30, 225, 245];
const ARENA_STAR_RGB: [u8; 3] = [250, 210, 35];
const ARENA_OBSTACLE_RGB: [u8; 3] = [115, 130, 150];
const BREAKOUT_PADDLE_RGB: [u8; 3] = [30, 220, 240];
const BREAKOUT_BALL_RGB: [u8; 3] = [250, 240, 180];
const DRIVE_CAR_RGB: [u8; 3] = [245, 85, 40];
const DRIVE_GATE_ACTIVE_RGB: [u8; 3] = [35, 225, 235];
const DRIVE_HAZARD_RGB: [u8; 3] = [245, 215, 35];

struct GroundTruthEpisode {
    ctx: WorldRolloutContext,
    actions: Vec<Action>,
    steps: Vec<StepOut>,
    /// True if the ground-truth environment had already naturally terminated (`DoneFlag::Terminated`)
    /// during the context warmup prefix before the rollout horizon began.
    prefix_terminated: bool,
}

struct CounterfactualCase {
    ctx: WorldRolloutContext,
    action_1: Action,
    action_2: Action,
    gt_1: Vec<Image>,
    gt_2: Vec<Image>,
}

struct StepEval {
    psnr: f64,
    ssim: f64,
    l1: f64,
    mse: f64,
    motion_delta_l1: f64,
    motion_delta_error: f64,
    copy_last_psnr: f64,
    copy_last_delta_psnr: f64,
    ent_tp: u64,
    ent_fp: u64,
    ent_fn: u64,
    ent_centroid_err_sum: f64,
}

struct PairEval {
    eligible: bool,
    matched: bool,
    acs_div: f64,
    gt_div: f64,
}

/// Evaluates `entry` across every configured environment in `cfg` and returns an aggregate [`WorldBenchReport`].
pub fn evaluate_world_suite<E: WorldEntry + ?Sized>(
    cfg: &WorldBenchConfig,
    entry: &mut E,
) -> Result<WorldBenchReport> {
    cfg.validate()?;
    let canonical_envs = cfg.canonical_envs();
    let mut env_reports = Vec::with_capacity(canonical_envs.len());
    let mut expected_heads: Option<(bool, bool)> = None;
    for env_name in &canonical_envs {
        let (report, has_reward, has_done) = evaluate_world_entry_inner(env_name, cfg, entry)?;
        match expected_heads {
            None => expected_heads = Some((has_reward, has_done)),
            Some((exp_r, exp_d)) => {
                if has_reward != exp_r {
                    return Err(WorldBenchError::Entry(
                        "inconsistent reward head across environments: entry must emit Some(reward) or None consistently across the suite".into(),
                    ));
                }
                if has_done != exp_d {
                    return Err(WorldBenchError::Entry(
                        "inconsistent done head across environments: entry must emit Some(done) or None consistently across the suite".into(),
                    ));
                }
            }
        }
        env_reports.push(report);
    }
    let mut normalized_cfg = cfg.clone();
    normalized_cfg.envs = canonical_envs;
    WorldBenchReport::new(entry.name().to_string(), normalized_cfg, env_reports)
}

/// Evaluates `entry` on a single built-in environment (`"arena"`, `"breakout"`, or `"drive"`).
pub fn evaluate_world_entry<E: WorldEntry + ?Sized>(
    env_name: &str,
    cfg: &WorldBenchConfig,
    entry: &mut E,
) -> Result<WorldEnvReport> {
    let canonical = cfg.validate_for_single_env(env_name)?;
    let (report, _, _) = evaluate_world_entry_inner(&canonical, cfg, entry)?;
    if !report.is_finite() {
        return Err(WorldBenchError::Entry(format!(
            "world environment report for {canonical:?} contains a non-finite float"
        )));
    }
    Ok(report)
}

fn evaluate_world_entry_inner<E: WorldEntry + ?Sized>(
    env_name: &str,
    cfg: &WorldBenchConfig,
    entry: &mut E,
) -> Result<(WorldEnvReport, bool, bool)> {
    let env_tag = env_domain_tag(env_name);

    // 1. Pre-generate ground-truth episodes in parallel (independent seeded streams, collected in index order).
    let gt_episodes: Vec<GroundTruthEpisode> = (0..cfg.episodes_per_env)
        .into_par_iter()
        .map(|ep_idx| generate_gt_episode(env_name, env_tag, ep_idx, cfg))
        .collect::<Result<Vec<_>>>()?;

    // 2. Roll out the entry sequentially across episodes, scoring each episode's horizon steps in parallel.
    let horizon = cfg.horizon as usize;
    let mut step_psnr = vec![0.0f64; horizon];
    let mut step_ssim = vec![0.0f64; horizon];
    let mut step_l1 = vec![0.0f64; horizon];
    let mut step_mse = vec![0.0f64; horizon];
    let mut step_m_l1 = vec![0.0f64; horizon];
    let mut step_m_err = vec![0.0f64; horizon];
    let mut step_cl_psnr = vec![0.0f64; horizon];
    let mut step_cl_delta = vec![0.0f64; horizon];

    let mut ent_tp = 0u64;
    let mut ent_fp = 0u64;
    let mut ent_fn = 0u64;
    let mut ent_centroid_err_sum = 0.0f64;

    let mut reward_samples = 0u64;
    let mut reward_abs_sum = 0.0f64;
    let mut reward_sq_sum = 0.0f64;
    let mut nonzero_reward_samples = 0u64;
    let mut nonzero_reward_sign_hits = 0u64;
    let mut seen_reward_some = false;
    let mut seen_reward_none = false;

    let mut done_samples = 0u64;
    let mut done_tp = 0u64;
    let mut done_fp = 0u64;
    let mut done_fn = 0u64;
    let mut seen_done_some = false;
    let mut seen_done_none = false;

    for ep in &gt_episodes {
        entry.reset(&ep.ctx)?;
        let mut preds = Vec::with_capacity(horizon);
        for action in &ep.actions {
            let pred = entry.step(action)?;
            validate_prediction(&pred, cfg.resolution)?;
            preds.push(pred);
        }

        // Accumulate Axis 4 (Reward & Done calibration) in exact episode/step order.
        let mut gt_already_terminated = ep.prefix_terminated;
        for (pred, gt) in preds.iter().zip(&ep.steps) {
            if let Some(pr) = pred.reward {
                seen_reward_some = true;
                let err = pr as f64 - gt.reward as f64;
                reward_samples += 1;
                reward_abs_sum += err.abs();
                reward_sq_sum += err * err;
                if gt.reward != 0.0 {
                    nonzero_reward_samples += 1;
                    let same_sign = (pr > 0.0 && gt.reward > 0.0) || (pr < 0.0 && gt.reward < 0.0);
                    if same_sign {
                        nonzero_reward_sign_hits += 1;
                    }
                }
            } else {
                seen_reward_none = true;
            }
            let gt_term = matches!(gt.done, DoneFlag::Terminated);
            if let Some(pd) = pred.done {
                seen_done_some = true;
                // Score natural termination up through the first `Terminated` transition and exclude frozen
                // post-terminal repeats so late predictions cannot accumulate repeated true positives.
                if !gt_already_terminated {
                    done_samples += 1;
                    match (gt_term, matches!(pd, DoneFlag::Terminated)) {
                        (true, true) => done_tp += 1,
                        (false, true) => done_fp += 1,
                        (true, false) => done_fn += 1,
                        (false, false) => {}
                    }
                }
            } else {
                seen_done_none = true;
            }
            if gt_term {
                gt_already_terminated = true;
            }
        }
        if seen_reward_some && seen_reward_none {
            return Err(WorldBenchError::Entry(
                "inconsistent reward head: entry must emit Some(reward) on every step or None on every step"
                    .into(),
            ));
        }
        if seen_done_some && seen_done_none {
            return Err(WorldBenchError::Entry(
                "inconsistent done head: entry must emit Some(done) on every step or None on every step"
                    .into(),
            ));
        }

        // Score Axes 1 & 3 per rollout step in parallel, collected in exact step order `0..horizon`.
        let ctx_last = ep
            .ctx
            .context_frames
            .last()
            .ok_or_else(|| WorldBenchError::Config("context_frames cannot be empty".into()))?;
        let step_evals: Vec<StepEval> = (0..horizon)
            .into_par_iter()
            .map(|h| {
                let pred_prev = if h == 0 { ctx_last } else { &preds[h - 1].frame };
                let gt_prev = if h == 0 { ctx_last } else { &ep.steps[h - 1].frame };
                score_horizon_step(
                    env_name,
                    ctx_last,
                    pred_prev,
                    &preds[h].frame,
                    gt_prev,
                    &ep.steps[h],
                    cfg.entity_color_tol,
                )
            })
            .collect::<Result<Vec<_>>>()?;

        for (h, ev) in step_evals.into_iter().enumerate() {
            step_psnr[h] += ev.psnr;
            step_ssim[h] += ev.ssim;
            step_l1[h] += ev.l1;
            step_mse[h] += ev.mse;
            step_m_l1[h] += ev.motion_delta_l1;
            step_m_err[h] += ev.motion_delta_error;
            step_cl_psnr[h] += ev.copy_last_psnr;
            step_cl_delta[h] += ev.copy_last_delta_psnr;
            ent_tp += ev.ent_tp;
            ent_fp += ev.ent_fp;
            ent_fn += ev.ent_fn;
            ent_centroid_err_sum += ev.ent_centroid_err_sum;
        }
    }

    let ep_n = cfg.episodes_per_env as f64;
    let steps: Vec<HorizonStepMetrics> = (0..horizon)
        .map(|h| HorizonStepMetrics {
            step: (h + 1) as u32,
            psnr: clean_f64(step_psnr[h] / ep_n),
            ssim: clean_f64(step_ssim[h] / ep_n),
            l1: clean_f64(step_l1[h] / ep_n),
            mse: clean_f64(step_mse[h] / ep_n),
            motion_delta_l1: clean_f64(step_m_l1[h] / ep_n),
            motion_delta_error: clean_f64(step_m_err[h] / ep_n),
            copy_last_psnr: clean_f64(step_cl_psnr[h] / ep_n),
            copy_last_delta_psnr: clean_f64(step_cl_delta[h] / ep_n),
        })
        .collect();
    let horizon_metrics = HorizonMetrics::from_steps(steps);
    drop(gt_episodes);

    // 3. Axis 2 — Counterfactual Action Sensitivity.
    let counterfactual = evaluate_counterfactuals(env_name, env_tag, cfg, entry)?;

    // 4. Axis 3 — Entity Tracking & Object Permanence summary.
    let entity_tracking = finalize_entity_tracking(ent_tp, ent_fp, ent_fn, ent_centroid_err_sum);

    // 5. Axis 4 — Reward & Done Calibration summary.
    let reward_done = finalize_reward_done(
        reward_samples,
        reward_abs_sum,
        reward_sq_sum,
        nonzero_reward_samples,
        nonzero_reward_sign_hits,
        done_samples,
        done_tp,
        done_fp,
        done_fn,
    );

    Ok((
        WorldEnvReport {
            env: env_name.to_string(),
            entry_name: entry.name().to_string(),
            resolution: cfg.resolution,
            episodes: cfg.episodes_per_env,
            horizon: horizon_metrics,
            counterfactual,
            entity_tracking,
            reward_done,
        },
        seen_reward_some,
        seen_done_some,
    ))
}

fn generate_gt_episode(
    env_name: &str,
    env_tag: u64,
    ep_idx: u32,
    cfg: &WorldBenchConfig,
) -> Result<GroundTruthEpisode> {
    let warmup = cfg.context_len - 1;
    let env_cfg = EnvConfig {
        resolution: cfg.resolution,
        fps: 15.0,
        // Extra headroom prevents artificial harness `DoneFlag::Truncated` signals inside the rollout window
        // so Axis 4 scores only genuine physical `DoneFlag::Terminated` events.
        max_steps: warmup + cfg.horizon + 64,
        continuous: cfg.continuous,
    };
    let mut env = create_env(env_name, env_cfg.clone()).map_err(|e| WorldBenchError::Env(e.to_string()))?;
    let action_space = env.action_space();
    let episode_seed = mix_seed(&[cfg.seed, env_tag, 0xE915_0DE0, ep_idx as u64]);
    let mut policy_rng = Rng::derive(&[cfg.seed, env_tag, 0x901C_0001, ep_idx as u64]);
    let mut policy = ScriptedPolicy::new(cfg.policy.clone());
    policy.reset();

    let init = env.reset(episode_seed);
    let mut context_frames = Vec::with_capacity(cfg.context_len as usize);
    let mut context_actions = Vec::with_capacity(warmup as usize);
    let mut prefix_actions = Vec::with_capacity(warmup as usize);
    context_frames.push(init.frame);
    let mut cur_info = init.info;
    let mut prefix_terminated = matches!(init.done, DoneFlag::Terminated);

    for _ in 0..warmup {
        let action = policy.act(env_name, &action_space, &cur_info, &mut policy_rng);
        let out = env.step(&action);
        if matches!(out.done, DoneFlag::Terminated) {
            prefix_terminated = true;
        }
        prefix_actions.push(action.clone());
        context_actions.push(action);
        context_frames.push(out.frame);
        cur_info = out.info;
    }

    let mut actions = Vec::with_capacity(cfg.horizon as usize);
    let mut steps = Vec::with_capacity(cfg.horizon as usize);
    for _ in 0..cfg.horizon {
        let action = policy.act(env_name, &action_space, &cur_info, &mut policy_rng);
        let out = env.step(&action);
        cur_info = out.info.clone();
        actions.push(action);
        steps.push(out);
    }

    let ctx = WorldRolloutContext {
        env_name: env_name.to_string(),
        env_config: env_cfg,
        action_space,
        episode_seed,
        prefix_actions,
        context_frames,
        context_actions,
    };
    Ok(GroundTruthEpisode { ctx, actions, steps, prefix_terminated })
}

fn evaluate_counterfactuals<E: WorldEntry + ?Sized>(
    env_name: &str,
    env_tag: u64,
    cfg: &WorldBenchConfig,
    entry: &mut E,
) -> Result<CounterfactualMetrics> {
    if cfg.counterfactual_pairs == 0 {
        return Ok(CounterfactualMetrics {
            pairs: 0,
            eligible_pairs: 0,
            horizon: cfg.counterfactual_horizon,
            acs_accuracy: None,
            acs_divergence: 0.0,
            gt_divergence: 0.0,
            divergence_ratio: 0.0,
        });
    }

    // Generate all ground-truth counterfactual branch pairs in parallel via `Environment::clone_box()`.
    let cases: Vec<CounterfactualCase> = (0..cfg.counterfactual_pairs)
        .into_par_iter()
        .map(|pair_idx| generate_counterfactual_case(env_name, env_tag, pair_idx, cfg))
        .collect::<Result<Vec<_>>>()?;

    // Run and score each pair sequentially (using `fork()` when supported, else resetting from context),
    // immediately releasing each pair's predictions so peak memory stays within `MAX_BENCH_FRAME_BYTES`.
    let cf_horizon = cfg.counterfactual_horizon as usize;
    let mut eligible_count = 0u64;
    let mut matched_count = 0u64;
    let mut acs_div_sum = 0.0f64;
    let mut gt_div_sum = 0.0f64;
    for case in &cases {
        entry.reset(&case.ctx)?;
        let (pred_1, pred_2) = if let Some(mut forked) = entry.fork() {
            let p1 = rollout_entry_frames(entry, &case.action_1, cf_horizon, cfg.resolution)?;
            let p2 = rollout_entry_frames(forked.as_mut(), &case.action_2, cf_horizon, cfg.resolution)?;
            (p1, p2)
        } else {
            let p1 = rollout_entry_frames(entry, &case.action_1, cf_horizon, cfg.resolution)?;
            entry.reset(&case.ctx)?;
            let p2 = rollout_entry_frames(entry, &case.action_2, cf_horizon, cfg.resolution)?;
            (p1, p2)
        };
        let ev = score_counterfactual_pair(&pred_1, &pred_2, &case.gt_1, &case.gt_2)?;
        if ev.eligible {
            eligible_count += 1;
            if ev.matched {
                matched_count += 1;
            }
        }
        acs_div_sum += ev.acs_div;
        gt_div_sum += ev.gt_div;
    }

    let n = cfg.counterfactual_pairs as f64;
    let acs_accuracy = (eligible_count > 0).then(|| clean_f64(matched_count as f64 / eligible_count as f64));
    let acs_divergence = clean_f64(acs_div_sum / n);
    let gt_divergence = clean_f64(gt_div_sum / n);
    let divergence_ratio = if gt_divergence > 0.0 { clean_f64(acs_divergence / gt_divergence) } else { 0.0 };

    Ok(CounterfactualMetrics {
        pairs: cfg.counterfactual_pairs,
        eligible_pairs: eligible_count as u32,
        horizon: cfg.counterfactual_horizon,
        acs_accuracy,
        acs_divergence,
        gt_divergence,
        divergence_ratio,
    })
}

fn generate_counterfactual_case(
    env_name: &str,
    env_tag: u64,
    pair_idx: u32,
    cfg: &WorldBenchConfig,
) -> Result<CounterfactualCase> {
    let min_warmup = cfg.context_len - 1;
    let extra_warmup = (pair_idx % 4) * 2;
    let env_cfg = EnvConfig {
        resolution: cfg.resolution,
        fps: 15.0,
        max_steps: min_warmup + extra_warmup + cfg.counterfactual_horizon + 32,
        continuous: cfg.continuous,
    };
    let mut env = create_env(env_name, env_cfg.clone()).map_err(|e| WorldBenchError::Env(e.to_string()))?;
    let action_space = env.action_space();
    let episode_seed = mix_seed(&[cfg.seed, env_tag, 0xCF01_0001, pair_idx as u64]);
    let mut policy_rng = Rng::derive(&[cfg.seed, env_tag, 0xCF02_0001, pair_idx as u64]);
    let mut policy = ScriptedPolicy::new(cfg.policy.clone());
    policy.reset();

    let init = env.reset(episode_seed);
    let mut all_frames = Vec::with_capacity((min_warmup + extra_warmup + 1) as usize);
    let mut prefix_actions = Vec::with_capacity((min_warmup + extra_warmup) as usize);
    all_frames.push(init.frame);
    let mut cur_info = init.info;
    let mut cur_done = init.done;

    for step in 0..(min_warmup + extra_warmup) {
        if step >= min_warmup && cur_done.is_done() {
            break;
        }
        let action = policy.act(env_name, &action_space, &cur_info, &mut policy_rng);
        let out = env.step(&action);
        prefix_actions.push(action);
        all_frames.push(out.frame);
        cur_info = out.info;
        cur_done = out.done;
    }

    let ctx_len = cfg.context_len as usize;
    let frame_start = all_frames.len().saturating_sub(ctx_len);
    let context_frames = all_frames[frame_start..].to_vec();
    let act_start = prefix_actions.len().saturating_sub(ctx_len - 1);
    let context_actions = prefix_actions[act_start..].to_vec();

    let (action_1, action_2) = contrasting_action_pair(env_name, &action_space, pair_idx);
    let mut gt_env_1 = env.clone_box();
    let mut gt_env_2 = env.clone_box();
    let cf_horizon = cfg.counterfactual_horizon as usize;
    let mut gt_1 = Vec::with_capacity(cf_horizon);
    let mut gt_2 = Vec::with_capacity(cf_horizon);
    for _ in 0..cf_horizon {
        gt_1.push(gt_env_1.step(&action_1).frame);
        gt_2.push(gt_env_2.step(&action_2).frame);
    }

    let ctx = WorldRolloutContext {
        env_name: env_name.to_string(),
        env_config: env_cfg,
        action_space,
        episode_seed,
        prefix_actions,
        context_frames,
        context_actions,
    };
    Ok(CounterfactualCase { ctx, action_1, action_2, gt_1, gt_2 })
}

fn rollout_entry_frames<E: WorldEntry + ?Sized>(
    entry: &mut E,
    action: &Action,
    steps: usize,
    resolution: [u32; 2],
) -> Result<Vec<Image>> {
    let mut out = Vec::with_capacity(steps);
    for _ in 0..steps {
        let pred = entry.step(action)?;
        validate_prediction(&pred, resolution)?;
        out.push(pred.frame);
    }
    Ok(out)
}

fn score_counterfactual_pair(
    pred_1: &[Image],
    pred_2: &[Image],
    gt_1: &[Image],
    gt_2: &[Image],
) -> Result<PairEval> {
    let n = gt_1.len().max(1) as f64;
    let per_step: Vec<[f64; 6]> = (0..gt_1.len())
        .into_par_iter()
        .map(|t| {
            Ok([
                l1(&pred_1[t], &gt_1[t]).map_err(env_err)?,
                l1(&pred_2[t], &gt_2[t]).map_err(env_err)?,
                l1(&pred_1[t], &gt_2[t]).map_err(env_err)?,
                l1(&pred_2[t], &gt_1[t]).map_err(env_err)?,
                l1(&pred_1[t], &pred_2[t]).map_err(env_err)?,
                l1(&gt_1[t], &gt_2[t]).map_err(env_err)?,
            ])
        })
        .collect::<Result<Vec<_>>>()?;
    let (mut l1_11, mut l1_22, mut l1_12, mut l1_21) = (0.0, 0.0, 0.0, 0.0);
    let (mut acs_div, mut gt_div) = (0.0, 0.0);
    for s in per_step {
        l1_11 += s[0];
        l1_22 += s[1];
        l1_12 += s[2];
        l1_21 += s[3];
        acs_div += s[4];
        gt_div += s[5];
    }
    let gt_div_mean = gt_div / n;
    let eligible = gt_div_mean > 0.0;
    Ok(PairEval {
        eligible,
        matched: eligible && (l1_11 + l1_22) < (l1_12 + l1_21),
        acs_div: acs_div / n,
        gt_div: gt_div_mean,
    })
}

fn score_horizon_step(
    env_name: &str,
    ctx_last: &Image,
    pred_prev: &Image,
    pred_frame: &Image,
    gt_prev: &Image,
    gt: &StepOut,
    color_tol: u8,
) -> Result<StepEval> {
    let step_mse = mse(pred_frame, &gt.frame).map_err(env_err)?;
    let step_l1 = l1(pred_frame, &gt.frame).map_err(env_err)?;
    let step_psnr = finite_psnr(pred_frame, &gt.frame)?;
    let step_ssim = if step_mse == 0.0 { 1.0 } else { ssim(pred_frame, &gt.frame).map_err(env_err)? };
    let step_m_l1 = motion_delta_l1(pred_prev, pred_frame).map_err(env_err)?;
    let step_m_err = motion_delta_error(pred_prev, pred_frame, gt_prev, &gt.frame).map_err(env_err)?;
    let cl_psnr = finite_psnr(ctx_last, &gt.frame)?;
    let cl_delta = step_psnr - cl_psnr;

    let mut probe_entities = canonical_probe_entities(env_name, &gt.info.entities);
    let (gt_tracks, pred_tracks) = if env_name == "arena" {
        let top_y = arena_hud_height(gt.frame.width, gt.frame.height);
        for e in &mut probe_entities {
            e.y -= top_y as f32;
        }
        let gt_play = crop_top_rows(&gt.frame, top_y);
        let pred_play = crop_top_rows(pred_frame, top_y);
        (
            track_entities_by_color(&gt_play, &probe_entities, color_tol),
            track_entities_by_color(&pred_play, &probe_entities, color_tol),
        )
    } else {
        (
            track_entities_by_color(&gt.frame, &probe_entities, color_tol),
            track_entities_by_color(pred_frame, &probe_entities, color_tol),
        )
    };

    let mut ent_tp = 0u64;
    let mut ent_fp = 0u64;
    let mut ent_fn = 0u64;
    let mut ent_centroid_err_sum = 0.0f64;

    for (gt_t, pr_t) in gt_tracks.iter().zip(&pred_tracks) {
        match (gt_t.visible, pr_t.visible) {
            (true, true) => {
                ent_tp += 1;
                if let (Some(gx), Some(gy), Some(px), Some(py)) =
                    (gt_t.pred_x, gt_t.pred_y, pr_t.pred_x, pr_t.pred_y)
                {
                    let dx = px as f64 - gx as f64;
                    let dy = py as f64 - gy as f64;
                    ent_centroid_err_sum += (dx * dx + dy * dy).sqrt();
                }
            }
            (false, true) => ent_fp += 1,
            (true, false) => ent_fn += 1,
            (false, false) => {}
        }
    }

    Ok(StepEval {
        psnr: step_psnr,
        ssim: step_ssim,
        l1: step_l1,
        mse: step_mse,
        motion_delta_l1: step_m_l1,
        motion_delta_error: step_m_err,
        copy_last_psnr: cl_psnr,
        copy_last_delta_psnr: cl_delta,
        ent_tp,
        ent_fp,
        ent_fn,
        ent_centroid_err_sum,
    })
}

/// Height in rows of Arena's top HUD header strip (`y < top_y`), matching `ArenaEnv::play_bounds()`.
fn arena_hud_height(width: u32, height: u32) -> u32 {
    let (w, h) = (width as f32, height as f32);
    let margin = (w.min(h) * 0.04).max(3.0);
    ((h * 0.09).max(margin + 4.0) as u32).min(height)
}

/// Crops away the top `top_y` HUD rows so HUD pixels never enter playfield colour probes at any tolerance.
fn crop_top_rows(frame: &Image, top_y: u32) -> Image {
    let top = top_y.min(frame.height);
    let start = top as usize * frame.width as usize * 3;
    Image { width: frame.width, height: frame.height - top, data: frame.data[start..].to_vec() }
}

/// Maps ground-truth entities to canonical environment colour probes for Axis 3 tracking.
///
/// Inactive entities (e.g. broken bricks in `breakout` or non-active gates in `drive`) are kept in the probe
/// list with their canonical active colour so both vanishing active objects (FN) and hallucinated inactive
/// objects (FP) are measured cleanly by [`track_entities_by_color`].
fn canonical_probe_entities(env_name: &str, entities: &[EntityState]) -> Vec<EntityState> {
    entities
        .iter()
        .map(|e| {
            let color_rgb = match (env_name, e.kind.as_str()) {
                ("arena", "player") => ARENA_PLAYER_RGB,
                ("arena", "star") => ARENA_STAR_RGB,
                ("arena", "obstacle") => ARENA_OBSTACLE_RGB,
                ("breakout", "paddle") => BREAKOUT_PADDLE_RGB,
                ("breakout", "ball") => BREAKOUT_BALL_RGB,
                ("drive", "car") => DRIVE_CAR_RGB,
                ("drive", "checkpoint") => DRIVE_GATE_ACTIVE_RGB,
                ("drive", "hazard") => DRIVE_HAZARD_RGB,
                _ => e.color_rgb,
            };
            EntityState { color_rgb, active: true, ..e.clone() }
        })
        .collect()
}

/// Selects deterministic contrasting action pairs `(a_1, a_2)` guaranteed to produce diverging trajectories.
fn contrasting_action_pair(env_name: &str, space: &ActionSpace, pair_idx: u32) -> (Action, Action) {
    let idx = pair_idx as usize;
    match (env_name, space) {
        ("arena", ActionSpace::Discrete { .. }) => {
            const PAIRS: [(u32, u32); 4] = [(1, 2), (3, 4), (5, 8), (6, 7)];
            let (a, b) = PAIRS[idx % PAIRS.len()];
            (Action::Discrete(a), Action::Discrete(b))
        }
        ("arena", ActionSpace::Continuous { .. }) => {
            const D: f32 = std::f32::consts::FRAC_1_SQRT_2;
            const PAIRS: [([f32; 2], [f32; 2]); 4] = [
                ([1.0, 0.0], [-1.0, 0.0]),
                ([0.0, 1.0], [0.0, -1.0]),
                ([D, D], [-D, -D]),
                ([D, -D], [-D, D]),
            ];
            let (a, b) = PAIRS[idx % PAIRS.len()];
            (Action::Continuous(a.to_vec()), Action::Continuous(b.to_vec()))
        }
        ("breakout", ActionSpace::Discrete { .. }) => {
            if idx.is_multiple_of(2) {
                (Action::Discrete(1), Action::Discrete(2))
            } else {
                (Action::Discrete(2), Action::Discrete(1))
            }
        }
        ("breakout", ActionSpace::Continuous { .. }) => {
            if idx.is_multiple_of(2) {
                (Action::Continuous(vec![-1.0]), Action::Continuous(vec![1.0]))
            } else {
                (Action::Continuous(vec![1.0]), Action::Continuous(vec![-1.0]))
            }
        }
        ("drive", ActionSpace::Continuous { .. }) => {
            const PAIRS: [([f32; 2], [f32; 2]); 4] = [
                ([-1.0, 0.9], [1.0, 0.9]),
                ([0.0, 1.0], [0.0, -1.0]),
                ([-0.85, 0.75], [0.85, -0.4]),
                ([0.85, 0.75], [-0.85, -0.4]),
            ];
            let (a, b) = PAIRS[idx % PAIRS.len()];
            (Action::Continuous(a.to_vec()), Action::Continuous(b.to_vec()))
        }
        ("drive", ActionSpace::Discrete { .. }) => {
            const PAIRS: [(u32, u32); 2] = [(3, 4), (1, 2)];
            let (a, b) = PAIRS[idx % PAIRS.len()];
            (Action::Discrete(a), Action::Discrete(b))
        }
        (_, ActionSpace::Discrete { names }) => {
            if names.len() >= 3 {
                let a = 1 + (idx % (names.len() - 1));
                let b = 1 + ((idx + 1) % (names.len() - 1));
                (Action::Discrete(a as u32), Action::Discrete(b as u32))
            } else if names.len() == 2 {
                (Action::Discrete(0), Action::Discrete(1))
            } else {
                (Action::Discrete(0), Action::Discrete(0))
            }
        }
        (_, ActionSpace::Continuous { dim, low, high, .. }) => {
            let mut a = vec![0.0f32; *dim];
            let mut b = vec![0.0f32; *dim];
            let d = idx % (*dim).max(1);
            a[d] = low[d];
            b[d] = high[d];
            (Action::Continuous(a), Action::Continuous(b))
        }
    }
}

fn finalize_entity_tracking(tp: u64, fp: u64, fn_count: u64, err_sum: f64) -> EntityTrackingMetrics {
    let precision = if tp + fp > 0 {
        tp as f64 / (tp + fp) as f64
    } else if fn_count == 0 {
        1.0
    } else {
        0.0
    };
    let recall = if tp + fn_count > 0 {
        tp as f64 / (tp + fn_count) as f64
    } else if fp == 0 {
        1.0
    } else {
        0.0
    };
    let f1 = if 2 * tp + fp + fn_count > 0 { (2 * tp) as f64 / (2 * tp + fp + fn_count) as f64 } else { 1.0 };
    let mean_err = (tp > 0).then(|| clean_f64(err_sum / tp as f64));

    EntityTrackingMetrics {
        mean_centroid_err_px: mean_err,
        presence_precision: clean_f64(precision),
        presence_recall: clean_f64(recall),
        presence_accuracy: clean_f64(f1),
        tracked_samples: tp + fn_count,
        matched_samples: tp,
    }
}

#[allow(clippy::too_many_arguments)]
fn finalize_reward_done(
    reward_samples: u64,
    reward_abs_sum: f64,
    reward_sq_sum: f64,
    nonzero_reward_samples: u64,
    nonzero_reward_sign_hits: u64,
    done_samples: u64,
    done_tp: u64,
    done_fp: u64,
    done_fn: u64,
) -> Option<RewardDoneMetrics> {
    if reward_samples == 0 && done_samples == 0 {
        return None;
    }
    let (reward_mae, reward_rmse, nonzero_reward_sign_acc) = if reward_samples > 0 {
        let n = reward_samples as f64;
        let mae = clean_f64(reward_abs_sum / n);
        let rmse = clean_f64((reward_sq_sum / n).sqrt());
        let sign = (nonzero_reward_samples > 0)
            .then(|| clean_f64(nonzero_reward_sign_hits as f64 / nonzero_reward_samples as f64));
        (Some(mae), Some(rmse), sign)
    } else {
        (None, None, None)
    };

    let (done_precision, done_recall, done_f1) = if done_samples > 0 {
        if done_tp == 0 && done_fp == 0 && done_fn == 0 {
            (None, None, None)
        } else if done_tp == 0 && done_fn == 0 {
            // No natural terminations occurred in ground truth, yet the entry hallucinated `Terminated`.
            (Some(0.0), None, Some(0.0))
        } else {
            let p = if done_tp + done_fp > 0 { done_tp as f64 / (done_tp + done_fp) as f64 } else { 0.0 };
            let r = done_tp as f64 / (done_tp + done_fn) as f64;
            let f1 = (2 * done_tp) as f64 / (2 * done_tp + done_fp + done_fn) as f64;
            (Some(clean_f64(p)), Some(clean_f64(r)), Some(clean_f64(f1)))
        }
    } else {
        (None, None, None)
    };

    Some(RewardDoneMetrics {
        reward_samples,
        nonzero_reward_samples,
        done_samples,
        reward_mae,
        reward_rmse,
        nonzero_reward_sign_acc,
        done_precision,
        done_recall,
        done_f1,
    })
}

fn finite_psnr(a: &Image, b: &Image) -> Result<f64> {
    let raw = psnr(a, b).map_err(env_err)?;
    Ok(if raw.is_finite() { clean_f64(raw.clamp(0.0, MAX_PSNR_DB)) } else { MAX_PSNR_DB })
}

fn validate_prediction(pred: &WorldStepPrediction, resolution: [u32; 2]) -> Result<()> {
    let [w, h] = resolution;
    if pred.frame.width != w || pred.frame.height != h {
        return Err(WorldBenchError::Entry(format!(
            "predicted frame size {}x{} does not match environment resolution {w}x{h}",
            pred.frame.width, pred.frame.height
        )));
    }
    let need = w as usize * h as usize * 3;
    if pred.frame.data.len() != need {
        return Err(WorldBenchError::Entry(format!(
            "predicted frame buffer has {} bytes, expected {need}",
            pred.frame.data.len()
        )));
    }
    if let Some(r) = pred.reward
        && !r.is_finite()
    {
        return Err(WorldBenchError::Entry(format!("predicted reward must be finite, got {r}")));
    }
    Ok(())
}

fn env_domain_tag(env_name: &str) -> u64 {
    match env_name {
        "arena" => 0xA8E4_A000,
        "breakout" => 0xB8EA_0000,
        "drive" => 0xD817_E000,
        other => {
            other.bytes().fold(0xCBF2_9CE4_8422_2325u64, |h, b| (h ^ b as u64).wrapping_mul(0x0100_0000_01B3))
        }
    }
}

fn env_err(err: folo_data::DataError) -> WorldBenchError {
    WorldBenchError::Env(err.to_string())
}
