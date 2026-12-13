//! Ground-truth episode generation and Axis 1 / Axis 4 (horizon, reward, and done) scoring.

use folo_data::world::{
    Action, DoneFlag, EnvConfig, Policy, ScriptedPolicy, StepOut, create_env, l1, motion_delta_error,
    motion_delta_l1, mse, ssim,
};
use folo_data::{Image, Rng, mix_seed};
use rayon::prelude::*;

use super::tracking::{EntityStepCounts, score_step_entities};
use super::{env_err, finite_psnr, validate_prediction};
use crate::world::config::WorldBenchConfig;
use crate::world::report::{HorizonMetrics, HorizonStepMetrics, RewardDoneMetrics, clean_f64};
use crate::world::{Result, WorldBenchError, WorldEntry, WorldRolloutContext};

struct GroundTruthEpisode {
    ctx: WorldRolloutContext,
    actions: Vec<Action>,
    steps: Vec<StepOut>,
    /// True if the ground-truth environment had already naturally terminated (`DoneFlag::Terminated`)
    /// during the context warmup prefix before the rollout horizon began.
    prefix_terminated: bool,
}

#[derive(Default)]
pub(crate) struct RewardDoneAccum {
    pub(crate) reward_samples: u64,
    pub(crate) reward_abs_sum: f64,
    pub(crate) reward_sq_sum: f64,
    pub(crate) nonzero_reward_samples: u64,
    pub(crate) nonzero_reward_sign_hits: u64,
    pub(crate) seen_reward_some: bool,
    pub(crate) seen_reward_none: bool,
    pub(crate) done_samples: u64,
    pub(crate) done_tp: u64,
    pub(crate) done_fp: u64,
    pub(crate) done_fn: u64,
    pub(crate) seen_done_some: bool,
    pub(crate) seen_done_none: bool,
}

impl RewardDoneAccum {
    pub(crate) fn record_step(
        &mut self,
        pred_reward: Option<f32>,
        pred_done: Option<DoneFlag>,
        gt: &StepOut,
        gt_already_terminated: &mut bool,
    ) {
        if let Some(pr) = pred_reward {
            self.seen_reward_some = true;
            let err = pr as f64 - gt.reward as f64;
            self.reward_samples += 1;
            self.reward_abs_sum += err.abs();
            self.reward_sq_sum += err * err;
            if gt.reward != 0.0 {
                self.nonzero_reward_samples += 1;
                if (pr > 0.0 && gt.reward > 0.0) || (pr < 0.0 && gt.reward < 0.0) {
                    self.nonzero_reward_sign_hits += 1;
                }
            }
        } else {
            self.seen_reward_none = true;
        }
        let gt_term = matches!(gt.done, DoneFlag::Terminated);
        if let Some(pd) = pred_done {
            self.seen_done_some = true;
            if !*gt_already_terminated {
                self.done_samples += 1;
                match (gt_term, matches!(pd, DoneFlag::Terminated)) {
                    (true, true) => self.done_tp += 1,
                    (false, true) => self.done_fp += 1,
                    (true, false) => self.done_fn += 1,
                    (false, false) => {}
                }
            }
        } else {
            self.seen_done_none = true;
        }
        if gt_term {
            *gt_already_terminated = true;
        }
    }

    pub(crate) fn check_consistent(&self) -> std::result::Result<(), String> {
        if self.seen_reward_some && self.seen_reward_none {
            return Err("inconsistent reward head: entry must emit Some(reward) or None consistently".into());
        }
        if self.seen_done_some && self.seen_done_none {
            return Err("inconsistent done head: entry must emit Some(done) or None consistently".into());
        }
        Ok(())
    }

    pub(crate) fn finalize(&self) -> Option<RewardDoneMetrics> {
        if self.reward_samples == 0 && self.done_samples == 0 {
            return None;
        }
        let (reward_mae, reward_rmse, nonzero_reward_sign_acc) = if self.reward_samples > 0 {
            let n = self.reward_samples as f64;
            (
                Some(clean_f64(self.reward_abs_sum / n)),
                Some(clean_f64((self.reward_sq_sum / n).sqrt())),
                (self.nonzero_reward_samples > 0).then(|| {
                    clean_f64(self.nonzero_reward_sign_hits as f64 / self.nonzero_reward_samples as f64)
                }),
            )
        } else {
            (None, None, None)
        };
        let (tp, fp, fn_c) = (self.done_tp, self.done_fp, self.done_fn);
        let (done_precision, done_recall, done_f1) =
            if self.done_samples == 0 || (tp == 0 && fp == 0 && fn_c == 0) {
                (None, None, None)
            } else if tp == 0 && fn_c == 0 {
                (Some(0.0), None, Some(0.0))
            } else {
                let p = if tp + fp > 0 { tp as f64 / (tp + fp) as f64 } else { 0.0 };
                let r = tp as f64 / (tp + fn_c) as f64;
                let f1 = (2 * tp) as f64 / (2 * tp + fp + fn_c) as f64;
                (Some(clean_f64(p)), Some(clean_f64(r)), Some(clean_f64(f1)))
            };
        Some(RewardDoneMetrics {
            reward_samples: self.reward_samples,
            nonzero_reward_samples: self.nonzero_reward_samples,
            done_samples: self.done_samples,
            reward_mae,
            reward_rmse,
            nonzero_reward_sign_acc,
            done_precision,
            done_recall,
            done_f1,
        })
    }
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
    let gt_episodes: Vec<GroundTruthEpisode> = (0..cfg.episodes_per_env)
        .into_par_iter()
        .map(|ep_idx| generate_gt_episode(env_name, env_tag, ep_idx, cfg))
        .collect::<Result<Vec<_>>>()?;

    let horizon = cfg.horizon as usize;
    let mut step_sums = vec![[0.0f64; 8]; horizon];
    let mut entity_counts = EntityStepCounts::default();
    let mut rd = RewardDoneAccum::default();

    for ep in &gt_episodes {
        entry.reset(&ep.ctx)?;
        let mut preds = Vec::with_capacity(horizon);
        for action in &ep.actions {
            let pred = entry.step(action)?;
            validate_prediction(&pred, cfg.resolution)?;
            preds.push(pred);
        }

        let mut gt_already_terminated = ep.prefix_terminated;
        for (pred, gt) in preds.iter().zip(&ep.steps) {
            rd.record_step(pred.reward, pred.done, gt, &mut gt_already_terminated);
        }
        rd.check_consistent().map_err(WorldBenchError::Entry)?;

        let ctx_last = ep
            .ctx
            .context_frames
            .last()
            .ok_or_else(|| WorldBenchError::Config("context_frames cannot be empty".into()))?;
        let step_evals: Vec<([f64; 8], EntityStepCounts)> = (0..horizon)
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

        for (h, (vals, ent)) in step_evals.into_iter().enumerate() {
            for (acc, v) in step_sums[h].iter_mut().zip(vals) {
                *acc += v;
            }
            entity_counts.add_assign(ent);
        }
    }

    let ep_n = cfg.episodes_per_env as f64;
    let steps: Vec<HorizonStepMetrics> = step_sums
        .into_iter()
        .enumerate()
        .map(|(h, s)| {
            let m = s.map(|v| clean_f64(v / ep_n));
            HorizonStepMetrics {
                step: (h + 1) as u32,
                psnr: m[0],
                ssim: m[1],
                l1: m[2],
                mse: m[3],
                motion_delta_l1: m[4],
                motion_delta_error: m[5],
                copy_last_psnr: m[6],
                copy_last_delta_psnr: m[7],
            }
        })
        .collect();

    Ok(HorizonRolloutOutput {
        horizon: HorizonMetrics::from_steps(steps),
        entity_counts,
        reward_done: rd.finalize(),
        seen_reward_some: rd.seen_reward_some,
        seen_done_some: rd.seen_done_some,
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
        max_steps: warmup + cfg.horizon + 64,
        continuous: cfg.continuous,
    };
    let mut env = create_env(env_name, env_cfg.clone()).map_err(env_err)?;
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
) -> Result<([f64; 8], EntityStepCounts)> {
    let step_mse = mse(pred_frame, &gt.frame).map_err(env_err)?;
    let step_l1 = l1(pred_frame, &gt.frame).map_err(env_err)?;
    let step_psnr = finite_psnr(pred_frame, &gt.frame).map_err(env_err)?;
    let step_ssim = if step_mse == 0.0 { 1.0 } else { ssim(pred_frame, &gt.frame).map_err(env_err)? };
    let step_m_l1 = motion_delta_l1(pred_prev, pred_frame).map_err(env_err)?;
    let step_m_err = motion_delta_error(pred_prev, pred_frame, gt_prev, &gt.frame).map_err(env_err)?;
    let cl_psnr = finite_psnr(ctx_last, &gt.frame).map_err(env_err)?;
    let entities = score_step_entities(env_name, pred_frame, gt, color_tol);
    Ok((
        [step_psnr, step_ssim, step_l1, step_mse, step_m_l1, step_m_err, cl_psnr, step_psnr - cl_psnr],
        entities,
    ))
}
