//! 6-axis unified Vision-World evaluation engine ([`evaluate_omni_entry`]).
//!
//! Pure in-memory evaluation using IEEE 754 basic operations (`+ - * / sqrt`), [`folo_vision::Evaluator`],
//! and [`folo_data::world::metrics`] (zero `libm`, zero file IO). Parallel work collects into fixed-order
//! vectors and accumulates sequentially in `f64`, guaranteeing bit-identical metrics and 128-bit FNV-1a
//! fingerprints across Linux/Windows, debug/release builds, and rayon thread counts.

mod autonomous;
pub mod calibration;
mod counterfactual;
mod fingerprint;

pub use calibration::{
    DEFAULT_CALIBRATION_BINS, OmniCalibrationReport, compute_aurc, compute_auroc, compute_ece_brier,
    evaluate_omni_calibration,
};

use folo_api::{
    OmniDetectionAxis, OmniEvalReport, OmniForecastAxis, OmniSpeedAxis, OmniStressDetectionAxis,
    OmniWorldAxis,
};
use folo_data::world::{
    Action, DoneFlag, EnvConfig, FrameBox, Policy, ScriptedPolicy, StepOut, create_env, env_entity_classes,
    mse, ssim,
};
use folo_data::{Rng, mix_seed};
use folo_vision::{Detection, Evaluator, Xyxy};
use rayon::prelude::*;

use self::autonomous::{evaluate_autonomous_rollouts, populate_autonomous_oracle_gap};
use self::counterfactual::evaluate_counterfactuals;
use self::fingerprint::{check_report_finite, compute_omni_fingerprint};
use super::config::{OMNI_BENCH_ENGINE_VERSION, OmniBenchConfig};
use super::entries::frame_boxes_to_truths;
use super::stress::{OmniStressCondition, apply_stress, validate_stress_condition};
use super::{OmniBenchError, OmniEntry, OmniStepOut, Result};
use crate::world::eval::{
    EntityStepCounts, RewardDoneAccum, env_domain_tag, finalize_entity_tracking, finite_psnr,
    score_step_entities_impl, validate_frame_and_reward,
};
use crate::world::report::clean_f64;
use crate::world::{DEFAULT_ENTITY_COLOR_TOL, WorldRolloutContext};

pub(super) struct GroundTruthEpisode {
    pub(super) ctx: WorldRolloutContext,
    pub(super) context_boxes: Vec<Vec<FrameBox>>,
    pub(super) actions: Vec<Action>,
    pub(super) steps: Vec<StepOut>,
    pub(super) step_boxes: Vec<Vec<FrameBox>>,
    pub(super) prefix_terminated: bool,
}

pub(super) struct FrameRolloutMetrics {
    pub(super) psnr_1: Option<f64>,
    pub(super) psnr_mean: Option<f64>,
    pub(super) ssim_1: f64,
    pub(super) ssim_mean: f64,
    pub(super) copy_last_delta_psnr: Option<f64>,
    pub(super) entity_centroid_err: Option<f64>,
    pub(super) entity_f1: Option<f64>,
}

struct RolloutSummary {
    forecast: Vec<OmniForecastAxis>,
    emits_frames: bool,
    psnr_1: Option<f64>,
    psnr_mean: Option<f64>,
    ssim_1: f64,
    ssim_mean: f64,
    copy_last_delta_psnr: Option<f64>,
    entity_centroid_err: Option<f64>,
    entity_f1: Option<f64>,
    reward_mae: Option<f64>,
    done_f1: Option<f64>,
    rollout_step_ms: f64,
    rollout_fps: f64,
}

/// Evaluates `entry` across all six axes of the unified Vision-World benchmark suite and returns a
/// deterministic, finite-validated, 128-bit fingerprinted [`OmniEvalReport`].
pub fn evaluate_omni_entry<E: OmniEntry + ?Sized>(
    cfg: &OmniBenchConfig,
    entry: &mut E,
) -> Result<OmniEvalReport> {
    cfg.validate()?;
    let env_name = cfg.canonical_env_name()?;
    let classes = env_entity_classes(&env_name)
        .ok_or_else(|| OmniBenchError::Config(format!("missing entity classes for {env_name:?}")))?;
    let num_classes = classes.len();
    let env_tag = env_domain_tag(&env_name);
    let active_horizons = cfg.active_forecast_horizons();
    let stress_specs: Vec<(OmniStressCondition, u8)> = cfg
        .stress_conditions
        .iter()
        .map(|(name, sev)| validate_stress_condition(name, *sev))
        .collect::<Result<Vec<_>>>()?;

    let gt_episodes: Vec<GroundTruthEpisode> = (0..cfg.episodes)
        .into_par_iter()
        .map(|ep_idx| generate_gt_episode(&env_name, env_tag, ep_idx, cfg))
        .collect::<Result<Vec<_>>>()?;

    // Run unprivileged passive axes BEFORE any privileged axis so entries cannot cache episode
    // actions, simulator seeds, or clean future frames from privileged passes and replay them.
    let (autonomous_forecast, mut autonomous_world) =
        evaluate_autonomous_rollouts(&env_name, cfg, num_classes, &active_horizons, &gt_episodes, entry)?;
    let passive_stress_temporal = if cfg.eval_passive_stress && entry.supports_passive_stress() {
        evaluate_passive_stress_temporal(env_tag, cfg, num_classes, &stress_specs, &gt_episodes, entry)?
    } else {
        Vec::new()
    };

    let rollout = evaluate_rollouts(&env_name, cfg, num_classes, &active_horizons, &gt_episodes, entry)?;
    let (detection, detect_ms) = evaluate_clean_detection(cfg, num_classes, &gt_episodes, entry)?;
    let stress_detection =
        evaluate_stress_detection(env_tag, cfg, num_classes, &stress_specs, &gt_episodes, entry)?;

    if let Some(ref mut aw) = autonomous_world {
        populate_autonomous_oracle_gap(aw, &rollout.forecast, &autonomous_forecast);
    }
    let passive_stress_detection = passive_stress_temporal
        .into_iter()
        .zip(&stress_detection)
        .map(|(mut passive_axis, actioned_axis)| {
            passive_axis.stateless_map50 = actioned_axis.stateless_map50;
            passive_axis.recovery_delta_map50 =
                actioned_axis.stateless_map50.map(|s| clean_f64(passive_axis.temporal_map50 - s));
            passive_axis
        })
        .collect();
    drop(gt_episodes);

    let cf = evaluate_counterfactuals(&env_name, env_tag, cfg, num_classes, rollout.emits_frames, entry)?;
    let (mpc_episode_return, plan_hz) = evaluate_mpc(&env_name, env_tag, cfg, entry)?;

    let mut report = OmniEvalReport {
        entry_name: entry.name().to_string(),
        env_name,
        engine_version: OMNI_BENCH_ENGINE_VERSION,
        fingerprint: String::new(),
        detection,
        stress_detection,
        forecast: rollout.forecast,
        world: OmniWorldAxis {
            psnr_1: rollout.psnr_1,
            psnr_mean: rollout.psnr_mean,
            ssim_1: rollout.ssim_1,
            ssim_mean: rollout.ssim_mean,
            copy_last_delta_psnr: rollout.copy_last_delta_psnr,
            acs_accuracy: cf.acs_accuracy,
            acs_divergence: cf.acs_divergence,
            object_acs_accuracy: cf.object_acs_accuracy,
            entity_centroid_err: rollout.entity_centroid_err,
            entity_f1: rollout.entity_f1,
            reward_mae: rollout.reward_mae,
            done_f1: rollout.done_f1,
        },
        speed: OmniSpeedAxis {
            detect_ms,
            rollout_step_ms: rollout.rollout_step_ms,
            rollout_fps: rollout.rollout_fps,
            plan_hz,
        },
        mpc_episode_return,
        autonomous_forecast,
        autonomous_world,
        passive_stress_detection,
    };
    report.fingerprint = compute_omni_fingerprint(cfg, &active_horizons, &stress_specs, &report);
    check_report_finite(&report)?;
    Ok(report)
}

pub(super) fn generate_gt_episode(
    env_name: &str,
    env_tag: u64,
    ep_idx: usize,
    cfg: &OmniBenchConfig,
) -> Result<GroundTruthEpisode> {
    let warmup = cfg.context_len - 1;
    let env_cfg = EnvConfig {
        resolution: cfg.resolution,
        fps: 15.0,
        max_steps: (warmup + cfg.horizon + 64) as u32,
        continuous: cfg.continuous.then_some(true),
    };
    let mut env = create_env(env_name, env_cfg.clone()).map_err(env_err)?;
    let action_space = env.action_space();
    let episode_seed = mix_seed(&[cfg.seed, env_tag, 0x0A1E_5001, ep_idx as u64]);
    let mut policy_rng = Rng::derive(&[cfg.seed, env_tag, 0x0A19_0001, ep_idx as u64]);
    let mut policy = ScriptedPolicy::new(cfg.policy.clone());
    policy.reset();

    let init = env.reset(episode_seed);
    let mut context_frames = Vec::with_capacity(cfg.context_len);
    let mut context_boxes = Vec::with_capacity(cfg.context_len);
    let mut context_actions = Vec::with_capacity(warmup);
    let mut prefix_actions = Vec::with_capacity(warmup);
    context_frames.push(init.frame);
    context_boxes.push(env.render_boxes());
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
        context_boxes.push(env.render_boxes());
        cur_info = out.info;
    }

    let mut actions = Vec::with_capacity(cfg.horizon);
    let mut steps = Vec::with_capacity(cfg.horizon);
    let mut step_boxes = Vec::with_capacity(cfg.horizon);
    for _ in 0..cfg.horizon {
        let action = policy.act(env_name, &action_space, &cur_info, &mut policy_rng);
        let out = env.step(&action);
        cur_info = out.info.clone();
        actions.push(action);
        steps.push(out);
        step_boxes.push(env.render_boxes());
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
    Ok(GroundTruthEpisode { ctx, context_boxes, actions, steps, step_boxes, prefix_terminated })
}

fn evaluate_rollouts<E: OmniEntry + ?Sized>(
    env_name: &str,
    cfg: &OmniBenchConfig,
    num_classes: usize,
    active_horizons: &[u32],
    gt_episodes: &[GroundTruthEpisode],
    entry: &mut E,
) -> Result<RolloutSummary> {
    let horizon = cfg.horizon;
    let mut forecast_evals: Vec<Evaluator> =
        active_horizons.iter().map(|_| Evaluator::new(num_classes)).collect();
    let mut step_sums = vec![[0.0f64; 3]; horizon];
    let mut entity_counts = EntityStepCounts::default();
    let mut rd = RewardDoneAccum::default();
    let (mut seen_frame_some, mut seen_frame_none) = (false, false);
    let (mut rollout_ms_sum, mut rollout_steps_total) = (0.0f64, 0u64);

    for ep in gt_episodes {
        entry.reset(&ep.ctx)?;
        let mut preds = Vec::with_capacity(horizon);
        for action in &ep.actions {
            let out = entry.step_rollout(action)?;
            validate_step_out("step_rollout", &out, cfg.resolution)?;
            rollout_ms_sum += out.step_ms;
            rollout_steps_total += 1;
            if out.frame.is_some() {
                seen_frame_some = true;
            } else {
                seen_frame_none = true;
            }
            preds.push(out);
        }
        if seen_frame_some && seen_frame_none {
            return Err(OmniBenchError::Entry(
                "inconsistent frame output: step_rollout must emit Some(frame) or None consistently".into(),
            ));
        }

        let mut gt_already_terminated = ep.prefix_terminated;
        for (h, (pred, (gt, gt_boxes))) in preds.iter().zip(ep.steps.iter().zip(&ep.step_boxes)).enumerate() {
            if let Ok(idx) = active_horizons.binary_search(&((h + 1) as u32)) {
                let clean = sanitize_detections(&pred.anticipated_detections, num_classes, cfg.resolution);
                forecast_evals[idx].add_image(&clean, &frame_boxes_to_truths(gt_boxes, cfg.resolution));
            }
            rd.record_step(pred.reward, pred.done, gt, &mut gt_already_terminated);
        }
        rd.check_consistent().map_err(OmniBenchError::Entry)?;

        if seen_frame_some {
            accumulate_rollout_frame_metrics(env_name, ep, &preds, &mut step_sums, &mut entity_counts)?;
        }
    }

    let forecast = finalize_forecast_axes(active_horizons, &forecast_evals);
    let fm = finalize_rollout_frame_metrics(
        seen_frame_some,
        gt_episodes.len(),
        horizon,
        &step_sums,
        entity_counts,
    );

    let rd_out = rd.finalize();
    let rollout_step_ms =
        if rollout_steps_total > 0 { clean_f64(rollout_ms_sum / rollout_steps_total as f64) } else { 0.0 };
    let rollout_fps = if rollout_step_ms > 0.0 { clean_f64(1000.0 / rollout_step_ms) } else { 0.0 };

    Ok(RolloutSummary {
        forecast,
        emits_frames: seen_frame_some,
        psnr_1: fm.psnr_1,
        psnr_mean: fm.psnr_mean,
        ssim_1: fm.ssim_1,
        ssim_mean: fm.ssim_mean,
        copy_last_delta_psnr: fm.copy_last_delta_psnr,
        entity_centroid_err: fm.entity_centroid_err,
        entity_f1: fm.entity_f1,
        reward_mae: rd_out.as_ref().and_then(|r| r.reward_mae),
        done_f1: rd_out.as_ref().and_then(|r| r.done_f1),
        rollout_step_ms,
        rollout_fps,
    })
}

pub(super) fn accumulate_rollout_frame_metrics(
    env_name: &str,
    ep: &GroundTruthEpisode,
    preds: &[OmniStepOut],
    step_sums: &mut [[f64; 3]],
    entity_counts: &mut EntityStepCounts,
) -> Result<()> {
    let horizon = preds.len();
    let ctx_last = ep
        .ctx
        .context_frames
        .last()
        .ok_or_else(|| OmniBenchError::Config("context_frames cannot be empty".into()))?;
    let step_metrics: Vec<([f64; 3], EntityStepCounts)> = (0..horizon)
        .into_par_iter()
        .map(|h| {
            let pred_frame = preds[h].frame.as_ref().expect("frame presence validated");
            let gt = &ep.steps[h];
            let s_mse = mse(pred_frame, &gt.frame).map_err(env_err)?;
            let s_psnr = finite_psnr(pred_frame, &gt.frame).map_err(env_err)?;
            let s_ssim = if s_mse == 0.0 { 1.0 } else { ssim(pred_frame, &gt.frame).map_err(env_err)? };
            let cl_psnr = finite_psnr(ctx_last, &gt.frame).map_err(env_err)?;
            let ent = score_step_entities_impl(env_name, pred_frame, gt, DEFAULT_ENTITY_COLOR_TOL, true);
            Ok(([s_psnr, s_ssim, s_psnr - cl_psnr], ent))
        })
        .collect::<Result<Vec<_>>>()?;

    for (h, (vals, ent)) in step_metrics.into_iter().enumerate() {
        for (acc, v) in step_sums[h].iter_mut().zip(vals) {
            *acc += v;
        }
        entity_counts.add_assign(ent);
    }
    Ok(())
}

pub(super) fn finalize_forecast_axes(
    active_horizons: &[u32],
    forecast_evals: &[Evaluator],
) -> Vec<OmniForecastAxis> {
    active_horizons
        .iter()
        .zip(forecast_evals)
        .map(|(&horizon, ev)| {
            let r = ev.compute();
            OmniForecastAxis {
                horizon,
                map50: clean_f64(r.map50 as f64),
                map50_95: clean_f64(r.map50_95 as f64),
                recall: clean_f64(r.recall as f64),
            }
        })
        .collect()
}

pub(super) fn finalize_rollout_frame_metrics(
    seen_frame_some: bool,
    episodes: usize,
    horizon: usize,
    step_sums: &[[f64; 3]],
    entity_counts: EntityStepCounts,
) -> FrameRolloutMetrics {
    if !seen_frame_some {
        return FrameRolloutMetrics {
            psnr_1: None,
            psnr_mean: None,
            ssim_1: 0.0,
            ssim_mean: 0.0,
            copy_last_delta_psnr: None,
            entity_centroid_err: None,
            entity_f1: None,
        };
    }
    let ep_n = episodes.max(1) as f64;
    let total_steps = (episodes * horizon).max(1) as f64;
    let et = finalize_entity_tracking(entity_counts);
    FrameRolloutMetrics {
        psnr_1: Some(clean_f64(step_sums[0][0] / ep_n)),
        psnr_mean: Some(clean_f64(step_sums.iter().map(|s| s[0]).sum::<f64>() / total_steps)),
        ssim_1: clean_f64(step_sums[0][1] / ep_n),
        ssim_mean: clean_f64(step_sums.iter().map(|s| s[1]).sum::<f64>() / total_steps),
        copy_last_delta_psnr: Some(clean_f64(step_sums.iter().map(|s| s[2]).sum::<f64>() / total_steps)),
        entity_centroid_err: et.mean_centroid_err_px,
        entity_f1: Some(et.presence_accuracy),
    }
}

fn evaluate_clean_detection<E: OmniEntry + ?Sized>(
    cfg: &OmniBenchConfig,
    num_classes: usize,
    gt_episodes: &[GroundTruthEpisode],
    entry: &mut E,
) -> Result<(OmniDetectionAxis, f64)> {
    let mut evaluator = Evaluator::new(num_classes);
    let (mut detect_ms_sum, mut detect_frames) = (0.0f64, 0u64);

    for ep in gt_episodes {
        let frames = ep
            .ctx
            .context_frames
            .iter()
            .zip(&ep.context_boxes)
            .chain(ep.steps.iter().map(|s| &s.frame).zip(&ep.step_boxes));
        for (frame, boxes) in frames {
            let (dets, ms) = entry.detect_static(frame)?;
            validate_latency("detect_static", ms)?;
            detect_ms_sum += ms;
            detect_frames += 1;
            evaluator.add_image(
                &sanitize_detections(&dets, num_classes, cfg.resolution),
                &frame_boxes_to_truths(boxes, cfg.resolution),
            );
        }
    }

    let rep = evaluator.compute();
    let detect_ms = if detect_frames > 0 { clean_f64(detect_ms_sum / detect_frames as f64) } else { 0.0 };
    Ok((
        OmniDetectionAxis {
            map50: clean_f64(rep.map50 as f64),
            map50_95: clean_f64(rep.map50_95 as f64),
            precision: clean_f64(rep.precision as f64),
            recall: clean_f64(rep.recall as f64),
            f1: clean_f64(rep.f1 as f64),
            num_frames: rep.num_images,
        },
        detect_ms,
    ))
}

/// Builds an unprivileged frames-only [`WorldRolloutContext`] for passive evaluation by stripping
/// both `context_actions` and `prefix_actions` and salting `episode_seed` so simulator-backed
/// entries cannot reconstruct ground-truth trajectories.
pub(super) fn passive_context(ctx: &WorldRolloutContext) -> WorldRolloutContext {
    let mut passive = ctx.clone();
    passive.context_actions.clear();
    passive.prefix_actions.clear();
    passive.episode_seed = mix_seed(&[ctx.episode_seed, 0x5041_5353_4956_4501]);
    passive
}

fn evaluate_passive_stress_temporal<E: OmniEntry + ?Sized>(
    env_tag: u64,
    cfg: &OmniBenchConfig,
    num_classes: usize,
    stress_specs: &[(OmniStressCondition, u8)],
    gt_episodes: &[GroundTruthEpisode],
    entry: &mut E,
) -> Result<Vec<OmniStressDetectionAxis>> {
    let mut out = Vec::with_capacity(stress_specs.len());
    for &(cond, severity) in stress_specs {
        let mut temporal_eval = Evaluator::new(num_classes);
        for (ep_idx, ep) in gt_episodes.iter().enumerate() {
            let pctx = passive_context(&ep.ctx);
            entry.reset_passive(&pctx)?;
            for (t, (step, boxes)) in ep.steps.iter().zip(&ep.step_boxes).enumerate() {
                let seed = mix_seed(&[
                    cfg.seed,
                    env_tag,
                    0x57E5_5001,
                    cond.domain_tag(),
                    severity as u64,
                    ep_idx as u64,
                    t as u64,
                ]);
                let corrupted = apply_stress(&step.frame, boxes, cond, severity, t, seed)?;
                let temporal_dets = entry.step_observe(&corrupted, None)?;
                let truths = frame_boxes_to_truths(boxes, cfg.resolution);
                temporal_eval
                    .add_image(&sanitize_detections(&temporal_dets, num_classes, cfg.resolution), &truths);
            }
        }
        let t_rep = temporal_eval.compute();
        out.push(OmniStressDetectionAxis {
            condition: cond.as_str().to_string(),
            severity,
            stateless_map50: None,
            temporal_map50: clean_f64(t_rep.map50 as f64),
            temporal_map50_95: clean_f64(t_rep.map50_95 as f64),
            recall: clean_f64(t_rep.recall as f64),
            recovery_delta_map50: None,
        });
    }
    Ok(out)
}

fn evaluate_stress_detection<E: OmniEntry + ?Sized>(
    env_tag: u64,
    cfg: &OmniBenchConfig,
    num_classes: usize,
    stress_specs: &[(OmniStressCondition, u8)],
    gt_episodes: &[GroundTruthEpisode],
    entry: &mut E,
) -> Result<Vec<OmniStressDetectionAxis>> {
    let mut out = Vec::with_capacity(stress_specs.len());
    for &(cond, severity) in stress_specs {
        let (mut temporal_eval, mut stateless_eval) =
            (Evaluator::new(num_classes), Evaluator::new(num_classes));

        for (ep_idx, ep) in gt_episodes.iter().enumerate() {
            entry.reset(&ep.ctx)?;
            for (t, ((action, step), boxes)) in
                ep.actions.iter().zip(&ep.steps).zip(&ep.step_boxes).enumerate()
            {
                let seed = mix_seed(&[
                    cfg.seed,
                    env_tag,
                    0x57E5_5001,
                    cond.domain_tag(),
                    severity as u64,
                    ep_idx as u64,
                    t as u64,
                ]);
                let corrupted = apply_stress(&step.frame, boxes, cond, severity, t, seed)?;
                let temporal_dets = entry.step_observe(&corrupted, Some(action))?;
                let (stateless_dets, ms) = entry.detect_static(&corrupted)?;
                validate_latency("detect_static", ms)?;

                let truths = frame_boxes_to_truths(boxes, cfg.resolution);
                temporal_eval
                    .add_image(&sanitize_detections(&temporal_dets, num_classes, cfg.resolution), &truths);
                stateless_eval
                    .add_image(&sanitize_detections(&stateless_dets, num_classes, cfg.resolution), &truths);
            }
        }

        let (t_rep, s_rep) = (temporal_eval.compute(), stateless_eval.compute());
        let stateless_map50 = clean_f64(s_rep.map50 as f64);
        let temporal_map50 = clean_f64(t_rep.map50 as f64);
        out.push(OmniStressDetectionAxis {
            condition: cond.as_str().to_string(),
            severity,
            stateless_map50: Some(stateless_map50),
            temporal_map50,
            temporal_map50_95: clean_f64(t_rep.map50_95 as f64),
            recall: clean_f64(t_rep.recall as f64),
            recovery_delta_map50: Some(clean_f64(temporal_map50 - stateless_map50)),
        });
    }
    Ok(out)
}

fn evaluate_mpc<E: OmniEntry + ?Sized>(
    env_name: &str,
    env_tag: u64,
    cfg: &OmniBenchConfig,
    entry: &mut E,
) -> Result<(Option<f64>, Option<f64>)> {
    if cfg.eval_mpc_episodes == 0 {
        return Ok((None, None));
    }
    let warmup = cfg.context_len - 1;
    let mpc_steps = (cfg.horizon * 2).max(16);
    let (mut total_return, mut planned_episodes, mut plan_ms_sum, mut plan_calls) =
        (0.0f64, 0u64, 0.0f64, 0u64);

    for ep_idx in 0..cfg.eval_mpc_episodes {
        let env_cfg = EnvConfig {
            resolution: cfg.resolution,
            fps: 15.0,
            max_steps: (warmup + mpc_steps + 16) as u32,
            continuous: cfg.continuous.then_some(true),
        };
        let mut env = create_env(env_name, env_cfg.clone()).map_err(env_err)?;
        let action_space = env.action_space();
        let episode_seed = mix_seed(&[cfg.seed, env_tag, 0x09C0_0001, ep_idx as u64]);
        let mut policy_rng = Rng::derive(&[cfg.seed, env_tag, 0x09C0_0002, ep_idx as u64]);
        let mut policy = ScriptedPolicy::new(cfg.policy.clone());
        policy.reset();

        let init = env.reset(episode_seed);
        let mut all_frames = Vec::with_capacity(warmup + mpc_steps + 1);
        let mut prefix_actions = Vec::with_capacity(warmup + mpc_steps);
        all_frames.push(init.frame);
        let (mut cur_info, mut cur_done) = (init.info, init.done);

        for _ in 0..warmup {
            let action = policy.act(env_name, &action_space, &cur_info, &mut policy_rng);
            let out = env.step(&action);
            prefix_actions.push(action);
            all_frames.push(out.frame);
            cur_info = out.info;
            cur_done = out.done;
        }

        let (mut ep_return, mut ep_planned) = (0.0f64, false);
        for _ in 0..mpc_steps {
            if cur_done.is_done() {
                break;
            }
            let frame_start = all_frames.len().saturating_sub(cfg.context_len);
            let act_start = prefix_actions.len().saturating_sub(cfg.context_len - 1);
            let ctx = WorldRolloutContext {
                env_name: env_name.to_string(),
                env_config: env_cfg.clone(),
                action_space: action_space.clone(),
                episode_seed,
                prefix_actions: prefix_actions.clone(),
                context_frames: all_frames[frame_start..].to_vec(),
                context_actions: prefix_actions[act_start..].to_vec(),
            };
            let Some((action, plan_ms)) = entry.plan_action(&ctx, env_name)? else {
                if plan_calls > 0 {
                    return Err(OmniBenchError::Entry(
                        "inconsistent plan_action: returned Some on an earlier step and None later".into(),
                    ));
                }
                return Ok((None, None));
            };
            validate_latency("plan_action", plan_ms)?;
            if !action_space.contains(&action) {
                return Err(OmniBenchError::Entry(format!(
                    "plan_action returned invalid action {action:?} for {env_name:?} action space {action_space:?}"
                )));
            }
            plan_ms_sum += plan_ms;
            plan_calls += 1;
            ep_planned = true;

            let out = env.step(&action);
            ep_return += out.reward as f64;
            prefix_actions.push(action);
            all_frames.push(out.frame);
            cur_done = out.done;
        }
        if ep_planned {
            planned_episodes += 1;
            total_return += ep_return;
        }
    }

    if planned_episodes == 0 {
        return Ok((None, None));
    }
    let mean_ms = plan_ms_sum / plan_calls as f64;
    Ok((
        Some(clean_f64(total_return / planned_episodes as f64)),
        Some(if mean_ms > 0.0 { clean_f64(1000.0 / mean_ms) } else { 0.0 }),
    ))
}

#[inline]
pub(super) fn sanitize_detection(
    d: &Detection,
    num_classes: usize,
    resolution: [u32; 2],
) -> Option<Detection> {
    let (wf, hf) = (resolution[0] as f32, resolution[1] as f32);
    if (d.class as usize) < num_classes
        && [d.score, d.bbox.x1, d.bbox.y1, d.bbox.x2, d.bbox.y2].into_iter().all(f32::is_finite)
        && d.bbox.x2 > d.bbox.x1
        && d.bbox.y2 > d.bbox.y1
    {
        let (x1, y1) = (d.bbox.x1.clamp(0.0, wf), d.bbox.y1.clamp(0.0, hf));
        let (x2, y2) = (d.bbox.x2.clamp(0.0, wf), d.bbox.y2.clamp(0.0, hf));
        if x2 > x1 && y2 > y1 {
            return Some(Detection {
                bbox: Xyxy::new(x1, y1, x2, y2),
                score: d.score.clamp(0.0, 1.0),
                class: d.class,
            });
        }
    }
    None
}

pub(super) fn sanitize_detections(
    dets: &[Detection],
    num_classes: usize,
    resolution: [u32; 2],
) -> Vec<Detection> {
    dets.iter().filter_map(|d| sanitize_detection(d, num_classes, resolution)).collect()
}

pub(super) fn validate_step_out(op: &str, step: &OmniStepOut, resolution: [u32; 2]) -> Result<()> {
    validate_latency(op, step.step_ms)?;
    validate_frame_and_reward(step.frame.as_ref(), step.reward, resolution).map_err(OmniBenchError::Entry)
}

pub(super) fn validate_latency(op: &str, ms: f64) -> Result<()> {
    if !ms.is_finite() || ms < 0.0 {
        return Err(OmniBenchError::Entry(format!("{op} latency must be finite and >= 0.0, got {ms}")));
    }
    Ok(())
}

pub(super) fn env_err(err: folo_data::DataError) -> OmniBenchError {
    OmniBenchError::Env(err.to_string())
}
