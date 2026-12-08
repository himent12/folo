//! 6-axis unified Vision-World evaluation engine ([`evaluate_omni_entry`]).
//!
//! Pure in-memory evaluation using IEEE 754 basic operations (`+ - * / sqrt`), [`folo_vision::Evaluator`],
//! and [`folo_data::world::metrics`] (zero `libm`, zero file IO). Parallel work collects into fixed-order
//! vectors and accumulates sequentially in `f64`, guaranteeing bit-identical metrics and 128-bit FNV-1a
//! fingerprints across Linux/Windows, debug/release builds, and rayon thread counts.

mod counterfactual;
mod fingerprint;

use folo_api::{
    OmniDetectionAxis, OmniEvalReport, OmniForecastAxis, OmniSpeedAxis, OmniStressDetectionAxis,
    OmniWorldAxis,
};
use folo_data::world::{
    Action, DoneFlag, EntityState, EnvConfig, FrameBox, Policy, ScriptedPolicy, StepOut, create_env,
    env_entity_classes, mse, psnr, ssim, track_entities_by_color,
};
use folo_data::{Image, Rng, mix_seed};
use folo_vision::{Detection, Evaluator, Xyxy};
use rayon::prelude::*;

use self::counterfactual::evaluate_counterfactuals;
use self::fingerprint::{check_report_finite, compute_omni_fingerprint};
use super::config::{OMNI_BENCH_ENGINE_VERSION, OmniBenchConfig};
use super::entries::frame_boxes_to_truths;
use super::stress::{OmniStressCondition, apply_stress, validate_stress_condition};
use super::{OmniBenchError, OmniEntry, OmniStepOut, Result};
use crate::world::{DEFAULT_ENTITY_COLOR_TOL, MAX_PSNR_DB, WorldRolloutContext};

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
    context_boxes: Vec<Vec<FrameBox>>,
    actions: Vec<Action>,
    steps: Vec<StepOut>,
    step_boxes: Vec<Vec<FrameBox>>,
    prefix_terminated: bool,
}

#[derive(Default)]
struct EntityCounts {
    tp: u64,
    fp: u64,
    fn_count: u64,
    norm_centroid_err_sum: f64,
}

impl EntityCounts {
    fn add_assign(&mut self, other: Self) {
        self.tp += other.tp;
        self.fp += other.fp;
        self.fn_count += other.fn_count;
        self.norm_centroid_err_sum += other.norm_centroid_err_sum;
    }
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

    // 1. Pre-generate deterministic ground-truth episodes in parallel (collected in exact index order).
    let gt_episodes: Vec<GroundTruthEpisode> = (0..cfg.episodes)
        .into_par_iter()
        .map(|ep_idx| generate_gt_episode(&env_name, env_tag, ep_idx, cfg))
        .collect::<Result<Vec<_>>>()?;

    // 2. Axes 3 & 4 (rollout forecast, world fidelity, entity tracking, reward/done, rollout speed).
    let rollout = evaluate_rollouts(&env_name, cfg, num_classes, &active_horizons, &gt_episodes, entry)?;

    // 3. Axis 1 (clean stateless single-frame detection & detection latency).
    let (detection, detect_ms) = evaluate_clean_detection(cfg, num_classes, &gt_episodes, entry)?;

    // 4. Axis 2 (temporal stress & occlusion recovery vs stateless baseline).
    let stress_detection =
        evaluate_stress_detection(env_tag, cfg, num_classes, &stress_specs, &gt_episodes, entry)?;

    // Release episode RGB buffers before allocating counterfactual buffers so peak RAM obeys
    // `validate_frame_budget`'s `ep_frames.max(cf_frames)` ceiling.
    drop(gt_episodes);

    // 5. Axis 4 (counterfactual pixel ACS & class-0 actor Object-Level ACS).
    let cf = evaluate_counterfactuals(&env_name, env_tag, cfg, num_classes, rollout.emits_frames, entry)?;

    // 6. Axis 6 (optional closed-loop MPC return & planning Hz).
    let (mpc_episode_return, plan_hz) = evaluate_mpc(&env_name, env_tag, cfg, entry)?;

    let world = OmniWorldAxis {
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
    };
    let speed = OmniSpeedAxis {
        detect_ms,
        rollout_step_ms: rollout.rollout_step_ms,
        rollout_fps: rollout.rollout_fps,
        plan_hz,
    };

    let entry_name = entry.name().to_string();
    let fingerprint = compute_omni_fingerprint(
        cfg,
        &env_name,
        &active_horizons,
        &stress_specs,
        &entry_name,
        &detection,
        &stress_detection,
        &rollout.forecast,
        &world,
        mpc_episode_return,
    );

    let report = OmniEvalReport {
        entry_name,
        env_name,
        engine_version: OMNI_BENCH_ENGINE_VERSION,
        fingerprint,
        detection,
        stress_detection,
        forecast: rollout.forecast,
        world,
        speed,
        mpc_episode_return,
    };
    check_report_finite(&report)?;
    Ok(report)
}

fn generate_gt_episode(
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

    let mut step_psnr = vec![0.0f64; horizon];
    let mut step_ssim = vec![0.0f64; horizon];
    let mut step_cl_delta = vec![0.0f64; horizon];
    let mut entity_counts = EntityCounts::default();

    let mut seen_frame_some = false;
    let mut seen_frame_none = false;
    let mut reward_samples = 0u64;
    let mut reward_abs_sum = 0.0f64;
    let mut seen_reward_some = false;
    let mut seen_reward_none = false;
    let mut done_samples = 0u64;
    let mut done_tp = 0u64;
    let mut done_fp = 0u64;
    let mut done_fn = 0u64;
    let mut seen_done_some = false;
    let mut seen_done_none = false;

    let mut rollout_ms_sum = 0.0f64;
    let mut rollout_steps_total = 0u64;

    for ep in gt_episodes {
        entry.reset(&ep.ctx)?;
        let mut preds = Vec::with_capacity(horizon);
        for action in &ep.actions {
            let out = entry.step_rollout(action)?;
            validate_step_out(&out, cfg.resolution)?;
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
            let step_h = (h + 1) as u32;
            if let Ok(idx) = active_horizons.binary_search(&step_h) {
                let clean_dets =
                    sanitize_detections(&pred.anticipated_detections, num_classes, cfg.resolution);
                let truths = frame_boxes_to_truths(gt_boxes, cfg.resolution);
                forecast_evals[idx].add_image(&clean_dets, &truths);
            }

            if let Some(pr) = pred.reward {
                seen_reward_some = true;
                reward_samples += 1;
                reward_abs_sum += (pr as f64 - gt.reward as f64).abs();
            } else {
                seen_reward_none = true;
            }
            let gt_term = matches!(gt.done, DoneFlag::Terminated);
            if let Some(pd) = pred.done {
                seen_done_some = true;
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
            return Err(OmniBenchError::Entry(
                "inconsistent reward output: step_rollout must emit Some(reward) or None consistently".into(),
            ));
        }
        if seen_done_some && seen_done_none {
            return Err(OmniBenchError::Entry(
                "inconsistent done output: step_rollout must emit Some(done) or None consistently".into(),
            ));
        }

        if seen_frame_some {
            let ctx_last = ep
                .ctx
                .context_frames
                .last()
                .ok_or_else(|| OmniBenchError::Config("context_frames cannot be empty".into()))?;
            let step_metrics: Vec<(f64, f64, f64, EntityCounts)> = (0..horizon)
                .into_par_iter()
                .map(|h| {
                    let pred_frame = preds[h].frame.as_ref().expect("frame presence validated");
                    let gt = &ep.steps[h];
                    let s_mse = mse(pred_frame, &gt.frame).map_err(env_err)?;
                    let s_psnr = finite_psnr(pred_frame, &gt.frame)?;
                    let s_ssim =
                        if s_mse == 0.0 { 1.0 } else { ssim(pred_frame, &gt.frame).map_err(env_err)? };
                    let cl_psnr = finite_psnr(ctx_last, &gt.frame)?;
                    let entities = score_step_entities(env_name, pred_frame, gt, DEFAULT_ENTITY_COLOR_TOL);
                    Ok((s_psnr, s_ssim, s_psnr - cl_psnr, entities))
                })
                .collect::<Result<Vec<_>>>()?;

            for (h, (p, s, d, ent)) in step_metrics.into_iter().enumerate() {
                step_psnr[h] += p;
                step_ssim[h] += s;
                step_cl_delta[h] += d;
                entity_counts.add_assign(ent);
            }
        }
    }

    let forecast: Vec<OmniForecastAxis> = active_horizons
        .iter()
        .zip(&forecast_evals)
        .map(|(&h, ev)| {
            let r = ev.compute();
            OmniForecastAxis {
                horizon: h,
                map50: clean_f64(r.map50 as f64),
                map50_95: clean_f64(r.map50_95 as f64),
                recall: clean_f64(r.recall as f64),
            }
        })
        .collect();

    let ep_n = gt_episodes.len().max(1) as f64;
    let total_steps = (gt_episodes.len() * horizon).max(1) as f64;
    let (psnr_1, psnr_mean, ssim_1, ssim_mean, copy_last_delta_psnr, entity_centroid_err, entity_f1) =
        if seen_frame_some {
            let p1 = clean_f64(step_psnr[0] / ep_n);
            let pm = clean_f64(step_psnr.iter().sum::<f64>() / total_steps);
            let s1 = clean_f64(step_ssim[0] / ep_n);
            let sm = clean_f64(step_ssim.iter().sum::<f64>() / total_steps);
            let cl = clean_f64(step_cl_delta.iter().sum::<f64>() / total_steps);
            let (ec_err, e_f1) = finalize_entity_tracking(entity_counts);
            (Some(p1), Some(pm), s1, sm, Some(cl), ec_err, Some(e_f1))
        } else {
            (None, None, 0.0, 0.0, None, None, None)
        };

    let reward_mae = (reward_samples > 0).then(|| clean_f64(reward_abs_sum / reward_samples as f64));
    let done_f1 = if done_samples == 0 || (done_tp == 0 && done_fp == 0 && done_fn == 0) {
        None
    } else if done_tp == 0 && done_fn == 0 {
        Some(0.0)
    } else {
        Some(clean_f64((2 * done_tp) as f64 / (2 * done_tp + done_fp + done_fn) as f64))
    };

    let rollout_step_ms =
        if rollout_steps_total > 0 { clean_f64(rollout_ms_sum / rollout_steps_total as f64) } else { 0.0 };
    let rollout_fps = if rollout_step_ms > 0.0 { clean_f64(1000.0 / rollout_step_ms) } else { 0.0 };

    Ok(RolloutSummary {
        forecast,
        emits_frames: seen_frame_some,
        psnr_1,
        psnr_mean,
        ssim_1,
        ssim_mean,
        copy_last_delta_psnr,
        entity_centroid_err,
        entity_f1,
        reward_mae,
        done_f1,
        rollout_step_ms,
        rollout_fps,
    })
}

fn evaluate_clean_detection<E: OmniEntry + ?Sized>(
    cfg: &OmniBenchConfig,
    num_classes: usize,
    gt_episodes: &[GroundTruthEpisode],
    entry: &mut E,
) -> Result<(OmniDetectionAxis, f64)> {
    let mut evaluator = Evaluator::new(num_classes);
    let mut detect_ms_sum = 0.0f64;
    let mut detect_frames = 0u64;

    for ep in gt_episodes {
        for (frame, boxes) in ep.ctx.context_frames.iter().zip(&ep.context_boxes) {
            let (dets, ms) = entry.detect_static(frame)?;
            validate_latency("detect_static", ms)?;
            detect_ms_sum += ms;
            detect_frames += 1;
            let clean = sanitize_detections(&dets, num_classes, cfg.resolution);
            let truths = frame_boxes_to_truths(boxes, cfg.resolution);
            evaluator.add_image(&clean, &truths);
        }
        for (step, boxes) in ep.steps.iter().zip(&ep.step_boxes) {
            let (dets, ms) = entry.detect_static(&step.frame)?;
            validate_latency("detect_static", ms)?;
            detect_ms_sum += ms;
            detect_frames += 1;
            let clean = sanitize_detections(&dets, num_classes, cfg.resolution);
            let truths = frame_boxes_to_truths(boxes, cfg.resolution);
            evaluator.add_image(&clean, &truths);
        }
    }

    let rep = evaluator.compute();
    let detect_ms = if detect_frames > 0 { clean_f64(detect_ms_sum / detect_frames as f64) } else { 0.0 };
    let axis = OmniDetectionAxis {
        map50: clean_f64(rep.map50 as f64),
        map50_95: clean_f64(rep.map50_95 as f64),
        precision: clean_f64(rep.precision as f64),
        recall: clean_f64(rep.recall as f64),
        f1: clean_f64(rep.f1 as f64),
        num_frames: rep.num_images,
    };
    Ok((axis, detect_ms))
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
        let mut temporal_eval = Evaluator::new(num_classes);
        let mut stateless_eval = Evaluator::new(num_classes);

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

        let t_rep = temporal_eval.compute();
        let s_rep = stateless_eval.compute();
        let stateless_map50 = clean_f64(s_rep.map50 as f64);
        let temporal_map50 = clean_f64(t_rep.map50 as f64);
        let temporal_map50_95 = clean_f64(t_rep.map50_95 as f64);
        let recall = clean_f64(t_rep.recall as f64);
        let recovery_delta_map50 = Some(clean_f64(temporal_map50 - stateless_map50));

        out.push(OmniStressDetectionAxis {
            condition: cond.as_str().to_string(),
            severity,
            stateless_map50: Some(stateless_map50),
            temporal_map50,
            temporal_map50_95,
            recall,
            recovery_delta_map50,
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
    let mut total_return = 0.0f64;
    let mut planned_episodes = 0u64;
    let mut plan_ms_sum = 0.0f64;
    let mut plan_calls = 0u64;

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
        let mut cur_info = init.info;
        let mut cur_done = init.done;

        for _ in 0..warmup {
            let action = policy.act(env_name, &action_space, &cur_info, &mut policy_rng);
            let out = env.step(&action);
            prefix_actions.push(action);
            all_frames.push(out.frame);
            cur_info = out.info;
            cur_done = out.done;
        }

        let mut ep_return = 0.0f64;
        let mut ep_planned = false;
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
    let mean_return = clean_f64(total_return / planned_episodes as f64);
    let mean_ms = plan_ms_sum / plan_calls as f64;
    let plan_hz = Some(if mean_ms > 0.0 { clean_f64(1000.0 / mean_ms) } else { 0.0 });
    Ok((Some(mean_return), plan_hz))
}

fn score_step_entities(env_name: &str, pred_frame: &Image, gt: &StepOut, color_tol: u8) -> EntityCounts {
    let mut probe_entities = canonical_probe_entities(env_name, &gt.info.entities);
    let (wf, hf) = (gt.frame.width.max(1) as f64, gt.frame.height.max(1) as f64);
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

    let mut counts = EntityCounts::default();
    for (gt_t, pr_t) in gt_tracks.iter().zip(&pred_tracks) {
        match (gt_t.visible, pr_t.visible) {
            (true, true) => {
                counts.tp += 1;
                if let (Some(gx), Some(gy), Some(px), Some(py)) =
                    (gt_t.pred_x, gt_t.pred_y, pr_t.pred_x, pr_t.pred_y)
                {
                    let dx = (px as f64 - gx as f64) / wf;
                    let dy = (py as f64 - gy as f64) / hf;
                    counts.norm_centroid_err_sum += (dx * dx + dy * dy).sqrt();
                }
            }
            (false, true) => counts.fp += 1,
            (true, false) => counts.fn_count += 1,
            (false, false) => {}
        }
    }
    counts
}

fn finalize_entity_tracking(counts: EntityCounts) -> (Option<f64>, f64) {
    let EntityCounts { tp, fp, fn_count, norm_centroid_err_sum } = counts;
    let f1 = if 2 * tp + fp + fn_count > 0 { (2 * tp) as f64 / (2 * tp + fp + fn_count) as f64 } else { 1.0 };
    let mean_err = (tp > 0).then(|| clean_f64(norm_centroid_err_sum / tp as f64));
    (mean_err, clean_f64(f1))
}

fn arena_hud_height(width: u32, height: u32) -> u32 {
    let (w, h) = (width as f32, height as f32);
    let margin = (w.min(h) * 0.04).max(3.0);
    ((h * 0.09).max(margin + 4.0) as u32).min(height)
}

fn crop_top_rows(frame: &Image, top_y: u32) -> Image {
    let top = top_y.min(frame.height);
    let start = top as usize * frame.width as usize * 3;
    Image { width: frame.width, height: frame.height - top, data: frame.data[start..].to_vec() }
}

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

#[inline]
pub(super) fn sanitize_detection(
    d: &Detection,
    num_classes: usize,
    resolution: [u32; 2],
) -> Option<Detection> {
    let wf = resolution[0] as f32;
    let hf = resolution[1] as f32;
    if (d.class as usize) < num_classes
        && d.score.is_finite()
        && d.bbox.x1.is_finite()
        && d.bbox.y1.is_finite()
        && d.bbox.x2.is_finite()
        && d.bbox.y2.is_finite()
        && d.bbox.x2 > d.bbox.x1
        && d.bbox.y2 > d.bbox.y1
    {
        let x1 = d.bbox.x1.clamp(0.0, wf);
        let y1 = d.bbox.y1.clamp(0.0, hf);
        let x2 = d.bbox.x2.clamp(0.0, wf);
        let y2 = d.bbox.y2.clamp(0.0, hf);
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

fn sanitize_detections(dets: &[Detection], num_classes: usize, resolution: [u32; 2]) -> Vec<Detection> {
    dets.iter().filter_map(|d| sanitize_detection(d, num_classes, resolution)).collect()
}

pub(super) fn validate_step_out(step: &OmniStepOut, resolution: [u32; 2]) -> Result<()> {
    validate_latency("step_rollout", step.step_ms)?;
    if let Some(frame) = &step.frame {
        let [w, h] = resolution;
        if frame.width != w || frame.height != h {
            return Err(OmniBenchError::Entry(format!(
                "predicted frame size {}x{} does not match environment resolution {w}x{h}",
                frame.width, frame.height
            )));
        }
        let need = w as usize * h as usize * 3;
        if frame.data.len() != need {
            return Err(OmniBenchError::Entry(format!(
                "predicted frame buffer has {} bytes, expected {need}",
                frame.data.len()
            )));
        }
    }
    if let Some(r) = step.reward
        && !r.is_finite()
    {
        return Err(OmniBenchError::Entry(format!("predicted reward must be finite, got {r}")));
    }
    Ok(())
}

pub(super) fn validate_latency(op: &str, ms: f64) -> Result<()> {
    if !ms.is_finite() || ms < 0.0 {
        return Err(OmniBenchError::Entry(format!("{op} latency must be finite and >= 0.0, got {ms}")));
    }
    Ok(())
}

fn finite_psnr(a: &Image, b: &Image) -> Result<f64> {
    let raw = psnr(a, b).map_err(env_err)?;
    Ok(if raw.is_finite() { clean_f64(raw.clamp(0.0, MAX_PSNR_DB)) } else { MAX_PSNR_DB })
}

#[inline]
pub(super) fn clean_f64(v: f64) -> f64 {
    if v == 0.0 { 0.0 } else { v }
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

pub(super) fn env_err(err: folo_data::DataError) -> OmniBenchError {
    OmniBenchError::Env(err.to_string())
}
