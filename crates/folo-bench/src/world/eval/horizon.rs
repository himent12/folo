//! Ground-truth episode generation and Axis 1 / Axis 4 (horizon, reward, and done) scoring.

use folo_data::world::{
    Action, DoneFlag, EnvConfig, Policy, ScriptedPolicy, StepOut, create_env, l1, motion_delta_error,
    motion_delta_l1, mse, psnr, ssim,
};
use folo_data::{Image, Rng, mix_seed};
use rayon::prelude::*;

use super::tracking::{EntityStepCounts, score_step_entities};
use super::{env_err, validate_prediction};
use crate::world::config::WorldBenchConfig;
use crate::world::report::{HorizonMetrics, HorizonStepMetrics, RewardDoneMetrics, clean_f64};
use crate::world::{MAX_PSNR_DB, Result, WorldBenchError, WorldEntry, WorldRolloutContext};

struct GroundTruthEpisode {
    ctx: WorldRolloutContext,
    actions: Vec<Action>,
    steps: Vec<StepOut>,
    /// True if the ground-truth environment had already naturally terminated (`DoneFlag::Terminated`)
    /// during the context warmup prefix before the rollout horizon began.
    prefix_terminated: bool,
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
    entities: EntityStepCounts,
}

pub(super) struct HorizonRolloutOutput {
    pub(super) horizon: HorizonMetrics,
    pub(super) entity_counts: EntityStepCounts,
    pub(super) reward_done: Option<RewardDoneMetrics>,
    pub(super) seen_reward_some: bool,
    pub(super) seen_done_some: bool,
}

pub(super) fn evaluate_horizon_episodes<E: WorldEntry + ?Sized>(
    env_name: &str,
    env_tag: u64,
    cfg: &WorldBenchConfig,
    entry: &mut E,
) -> Result<HorizonRolloutOutput> {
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

    let mut entity_counts = EntityStepCounts::default();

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
            entity_counts.add_assign(ev.entities);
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

    Ok(HorizonRolloutOutput {
        horizon: horizon_metrics,
        entity_counts,
        reward_done,
        seen_reward_some,
        seen_done_some,
    })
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
    let entities = score_step_entities(env_name, pred_frame, gt, color_tol);

    Ok(StepEval {
        psnr: step_psnr,
        ssim: step_ssim,
        l1: step_l1,
        mse: step_mse,
        motion_delta_l1: step_m_l1,
        motion_delta_error: step_m_err,
        copy_last_psnr: cl_psnr,
        copy_last_delta_psnr: cl_delta,
        entities,
    })
}

fn finite_psnr(a: &Image, b: &Image) -> Result<f64> {
    let raw = psnr(a, b).map_err(env_err)?;
    Ok(if raw.is_finite() { clean_f64(raw.clamp(0.0, MAX_PSNR_DB)) } else { MAX_PSNR_DB })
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
