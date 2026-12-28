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
use folo_data::world::{FrameBox, env_entity_classes, mse, ssim};
use folo_data::{Image, mix_seed};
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
    EntityStepCounts, EpisodeSpec, OptionConsistency, RewardDoneAccum, Targets, env_domain_tag,
    finalize_entity_tracking, report_psnr, score_step_entities_impl, validate_frame_and_reward,
};
use crate::world::report::clean_f64;
use crate::world::{DEFAULT_ENTITY_COLOR_TOL, WorldRolloutContext};

pub(super) use crate::world::eval::GroundTruthEpisode;

#[derive(Default)]
struct FrameRolloutMetrics {
    psnr_1: Option<f64>,
    psnr_mean: Option<f64>,
    ssim_1: f64,
    ssim_mean: f64,
    copy_last_delta_psnr: Option<f64>,
    entity_centroid_err: Option<f64>,
    entity_f1: Option<f64>,
}

struct RolloutSummary {
    forecast: Vec<OmniForecastAxis>,
    emits_frames: bool,
    frames: FrameRolloutMetrics,
    reward_mae: Option<f64>,
    done_f1: Option<f64>,
    rollout_step_ms: f64,
    rollout_fps: f64,
}

impl OmniBenchConfig {
    fn episode_spec<'a>(&'a self, env_name: &'a str, env_tag: u64) -> EpisodeSpec<'a> {
        EpisodeSpec {
            env_name,
            env_tag,
            context_len: self.context_len,
            resolution: self.resolution,
            seed: self.seed,
            policy: &self.policy,
            continuous: self.continuous.then_some(true),
        }
    }
}

/// Evaluates `entry` across all six axes of the unified Vision-World benchmark suite and returns a
/// deterministic, finite-validated, 128-bit fingerprinted [`OmniEvalReport`].
pub fn evaluate_omni_entry<E: OmniEntry + ?Sized>(
    cfg: &OmniBenchConfig,
    entry: &mut E,
) -> Result<OmniEvalReport> {
    let suite = Suite::new(cfg)?;
    let episodes = suite.episodes()?;
    suite.evaluate(entry, episodes)
}

/// Validated simulator identity and scoring scope. Comparisons can reuse the immutable
/// episodes across both contestants without sharing their state or predictions.
pub(super) struct Suite<'a> {
    pub(super) cfg: &'a OmniBenchConfig,
    pub(super) env_name: String,
    env_tag: u64,
    active_horizons: Vec<u32>,
    pub(super) classes: &'static [&'static str],
}

impl<'a> Suite<'a> {
    pub(super) fn new(cfg: &'a OmniBenchConfig) -> Result<Self> {
        cfg.validate()?;
        let env_name = cfg.canonical_env_name()?;
        let classes = env_entity_classes(&env_name)
            .ok_or_else(|| OmniBenchError::Config(format!("missing entity classes for {env_name:?}")))?;
        let env_tag = env_domain_tag(&env_name);
        Ok(Self { cfg, env_name, env_tag, classes, active_horizons: cfg.active_forecast_horizons() })
    }

    fn episode(&self, i: usize) -> Result<GroundTruthEpisode> {
        self.cfg
            .episode_spec(&self.env_name, self.env_tag)
            .episode(i, [0x0A1E_5001, 0x0A19_0001], self.cfg.horizon, Targets::Boxes)
            .map_err(env_err)
    }

    pub(super) fn episodes(&self) -> Result<Vec<GroundTruthEpisode>> {
        (0..self.cfg.episodes).into_par_iter().map(|i| self.episode(i)).collect()
    }

    pub(super) fn evaluate<E: OmniEntry + ?Sized>(
        &self,
        entry: &mut E,
        episodes: impl AsRef<[GroundTruthEpisode]>,
    ) -> Result<OmniEvalReport> {
        let gt_episodes = episodes.as_ref();
        let (cfg, env_tag, env_name, num_classes) =
            (self.cfg, self.env_tag, self.env_name.as_str(), self.classes.len());
        let stress_specs: Vec<(OmniStressCondition, u8)> = cfg
            .stress_conditions
            .iter()
            .map(|(name, sev)| validate_stress_condition(name, *sev))
            .collect::<Result<Vec<_>>>()?;

        // Run unprivileged passive axes BEFORE any privileged axis so entries cannot cache episode
        // actions, simulator seeds, or clean future frames from privileged passes and replay them.
        let (autonomous_forecast, mut autonomous_world) =
            evaluate_autonomous_rollouts(self, gt_episodes, entry)?;
        let stress = |entry: &mut E, mode| {
            stress_specs
                .iter()
                .map(|&spec| self.stress_axis(entry, spec, gt_episodes, mode))
                .collect::<Result<Vec<_>>>()
        };
        let passive_stress_temporal = if cfg.eval_passive_stress && entry.supports_passive_stress() {
            stress(entry, StressMode::Passive)?
        } else {
            Vec::new()
        };

        let rollout = evaluate_rollouts(self, gt_episodes, entry, None)?
            .expect("action-conditioned rollout is required");
        let (detection, detect_ms) = evaluate_clean_detection(cfg, num_classes, gt_episodes, entry)?;
        let stress_detection = stress(entry, StressMode::Actioned)?;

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
        drop(episodes);

        let cf = evaluate_counterfactuals(env_name, env_tag, cfg, num_classes, rollout.emits_frames, entry)?;
        let (mpc_episode_return, plan_hz) = evaluate_mpc(env_name, env_tag, cfg, entry)?;

        let mut report = OmniEvalReport {
            entry_name: entry.name().to_string(),
            env_name: env_name.to_owned(),
            engine_version: OMNI_BENCH_ENGINE_VERSION,
            fingerprint: String::new(),
            detection,
            stress_detection,
            forecast: rollout.forecast,
            world: OmniWorldAxis {
                psnr_1: rollout.frames.psnr_1,
                psnr_mean: rollout.frames.psnr_mean,
                ssim_1: rollout.frames.ssim_1,
                ssim_mean: rollout.frames.ssim_mean,
                copy_last_delta_psnr: rollout.frames.copy_last_delta_psnr,
                acs_accuracy: cf.acs_accuracy,
                acs_divergence: cf.acs_divergence,
                object_acs_accuracy: cf.object_acs_accuracy,
                entity_centroid_err: rollout.frames.entity_centroid_err,
                entity_f1: rollout.frames.entity_f1,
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
        report.fingerprint = compute_omni_fingerprint(cfg, &self.active_horizons, &stress_specs, &report);
        check_report_finite(&report)?;
        Ok(report)
    }
}

/// Autonomous evaluation may decline on its first step. Only the actioned pass
/// contributes latency and reward/done metrics.
fn evaluate_rollouts<E: OmniEntry + ?Sized>(
    suite: &Suite<'_>,
    gt_episodes: &[GroundTruthEpisode],
    entry: &mut E,
    mut autonomous: Option<&mut autonomous::ActionForecastAccum>,
) -> Result<Option<RolloutSummary>> {
    let cfg = suite.cfg;
    let num_classes = suite.classes.len();
    let active_horizons = &suite.active_horizons;
    let op = if autonomous.is_some() { "step_rollout_autonomous" } else { "step_rollout" };
    let frame_err = format!("inconsistent frame output: {op} must emit Some(frame) or None consistently");
    let horizon = cfg.horizon;
    let mut forecast_evals: Vec<Evaluator> =
        active_horizons.iter().map(|_| Evaluator::new(num_classes)).collect();
    let mut step_sums = vec![[0.0f64; 3]; horizon];
    let mut entity_counts = EntityStepCounts::default();
    let mut rd = RewardDoneAccum::default();
    let mut frame_cons = OptionConsistency::default();
    let (mut rollout_ms_sum, mut rollout_steps_total) = (0.0f64, 0u64);

    for ep in gt_episodes {
        if autonomous.is_some() {
            entry.reset_passive(&passive_context(&ep.ctx))?;
        } else {
            entry.reset(&ep.ctx)?;
        }
        let mut preds = Vec::with_capacity(horizon);
        for action in &ep.actions {
            let out = if let Some(acc) = autonomous.as_deref_mut() {
                let Some(out) = entry.step_rollout_autonomous()? else {
                    if rollout_steps_total == 0 {
                        return Ok(None);
                    }
                    return Err(OmniBenchError::Entry(
                        "inconsistent step_rollout_autonomous: returned Some on an earlier step and None later".into(),
                    ));
                };
                validate_step_out(op, &out, cfg.resolution)?;
                acc.record(&ep.ctx.action_space, action, out.predicted_action.as_ref())?;
                out
            } else {
                let out = entry.step_rollout(action)?;
                validate_step_out(op, &out, cfg.resolution)?;
                rollout_ms_sum += out.step_ms;
                out
            };
            rollout_steps_total += 1;
            frame_cons.record(out.frame.is_some());
            preds.push(out);
        }
        frame_cons.check(&frame_err).map_err(OmniBenchError::Entry)?;
        if let Some(acc) = &autonomous {
            acc.check_consistent()?;
        }

        let mut gt_already_terminated = ep.prefix_terminated;
        for (h, (pred, (gt, gt_boxes))) in preds.iter().zip(ep.steps.iter().zip(&ep.step_boxes)).enumerate() {
            if let Ok(idx) = active_horizons.binary_search(&((h + 1) as u32)) {
                add_scored_frame(
                    &mut forecast_evals[idx],
                    &pred.anticipated_detections,
                    gt_boxes,
                    num_classes,
                    cfg.resolution,
                );
            }
            if autonomous.is_none() {
                rd.record_step(pred.reward, pred.done, gt, &mut gt_already_terminated);
            }
        }
        rd.check_consistent().map_err(OmniBenchError::Entry)?;

        if frame_cons.seen_some {
            accumulate_rollout_frame_metrics(
                &suite.env_name,
                ep,
                &preds,
                &mut step_sums,
                &mut entity_counts,
            )?;
        }
    }

    let forecast = finalize_forecast_axes(active_horizons, &forecast_evals);
    let fm = finalize_rollout_frame_metrics(
        frame_cons.seen_some,
        gt_episodes.len(),
        horizon,
        &step_sums,
        entity_counts,
    );

    let rd_out = rd.finalize();
    let rollout_step_ms =
        if rollout_steps_total > 0 { clean_f64(rollout_ms_sum / rollout_steps_total as f64) } else { 0.0 };
    let rollout_fps = if rollout_step_ms > 0.0 { clean_f64(1000.0 / rollout_step_ms) } else { 0.0 };

    Ok(Some(RolloutSummary {
        forecast,
        emits_frames: frame_cons.seen_some,
        frames: fm,
        reward_mae: rd_out.as_ref().and_then(|r| r.reward_mae),
        done_f1: rd_out.as_ref().and_then(|r| r.done_f1),
        rollout_step_ms,
        rollout_fps,
    }))
}

fn accumulate_rollout_frame_metrics(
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
            let (s_psnr, s_ssim) = frame_quality(pred_frame, &gt.frame)?;
            let cl_psnr = report_psnr(mse(ctx_last, &gt.frame).map_err(env_err)?);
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

fn finalize_forecast_axes(active_horizons: &[u32], forecast_evals: &[Evaluator]) -> Vec<OmniForecastAxis> {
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

fn finalize_rollout_frame_metrics(
    seen_frame_some: bool,
    episodes: usize,
    horizon: usize,
    step_sums: &[[f64; 3]],
    entity_counts: EntityStepCounts,
) -> FrameRolloutMetrics {
    if !seen_frame_some {
        return FrameRolloutMetrics::default();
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

/// Clean detection and calibration both visit the context before the rollout
/// without resetting the contestant between static observations.
fn visit_clean<E: OmniEntry + ?Sized>(
    entry: &mut E,
    episodes: &[GroundTruthEpisode],
    classes: usize,
    resolution: [u32; 2],
    mut record: impl FnMut(&[Detection], &[folo_vision::Truth], f64),
) -> Result<()> {
    for ep in episodes {
        let frames = ep.ctx.context_frames.iter().chain(ep.steps.iter().map(|s| &s.frame));
        for (frame, boxes) in frames.zip(ep.context_boxes.iter().chain(&ep.step_boxes)) {
            let (raw, ms) = entry.detect_static(frame)?;
            validate_latency("detect_static", ms)?;
            let clean = sanitize_detections(&raw, classes, resolution);
            record(&clean, &frame_boxes_to_truths(boxes, resolution), ms);
        }
    }
    Ok(())
}

fn evaluate_clean_detection<E: OmniEntry + ?Sized>(
    cfg: &OmniBenchConfig,
    num_classes: usize,
    gt_episodes: &[GroundTruthEpisode],
    entry: &mut E,
) -> Result<(OmniDetectionAxis, f64)> {
    let mut evaluator = Evaluator::new(num_classes);
    let (mut detect_ms_sum, mut detect_frames) = (0.0f64, 0u64);

    visit_clean(entry, gt_episodes, num_classes, cfg.resolution, |dets, truths, ms| {
        detect_ms_sum += ms;
        detect_frames += 1;
        evaluator.add_image(dets, truths);
    })?;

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
    WorldRolloutContext {
        env_name: ctx.env_name.clone(),
        env_config: ctx.env_config.clone(),
        action_space: ctx.action_space.clone(),
        episode_seed: mix_seed(&[ctx.episode_seed, 0x5041_5353_4956_4501]),
        prefix_actions: Vec::new(),
        context_frames: ctx.context_frames.clone(),
        context_actions: Vec::new(),
    }
}

#[derive(Clone, Copy, PartialEq)]
pub(super) enum StressMode {
    Passive,
    Actioned,
    TemporalOnly,
}

impl Suite<'_> {
    pub(super) fn stressed_frame(
        &self,
        ep: &GroundTruthEpisode,
        index: usize,
        t: usize,
        cond: OmniStressCondition,
        severity: u8,
    ) -> Result<Image> {
        let seed = mix_seed(&[
            self.cfg.seed,
            self.env_tag,
            0x57E5_5001,
            cond.domain_tag(),
            severity as u64,
            index as u64,
            t as u64,
        ]);
        apply_stress(&ep.steps[t].frame, &ep.step_boxes[t], cond, severity, t, seed)
    }

    pub(super) fn stress_axis<E: OmniEntry + ?Sized>(
        &self,
        entry: &mut E,
        (cond, severity): (OmniStressCondition, u8),
        episodes: &[GroundTruthEpisode],
        mode: StressMode,
    ) -> Result<OmniStressDetectionAxis> {
        let n = self.classes.len();
        let res = self.cfg.resolution;
        let mut temporal = Evaluator::new(n);
        let mut stateless = (mode == StressMode::Actioned).then(|| Evaluator::new(n));
        for (i, ep) in episodes.iter().enumerate() {
            if mode == StressMode::Passive {
                entry.reset_passive(&passive_context(&ep.ctx))?;
            } else {
                entry.reset(&ep.ctx)?;
            }
            for (t, action) in ep.actions.iter().enumerate() {
                let frame = self.stressed_frame(ep, i, t, cond, severity)?;
                let prev = (mode != StressMode::Passive).then_some(action);
                let dets = entry.step_observe(&frame, prev)?;
                let static_dets = if stateless.is_some() {
                    let (raw, ms) = entry.detect_static(&frame)?;
                    validate_latency("detect_static", ms)?;
                    Some(raw)
                } else {
                    None
                };
                let truths = frame_boxes_to_truths(&ep.step_boxes[t], res);
                temporal.add_image(&sanitize_detections(&dets, n, res), &truths);
                if let (Some(ev), Some(raw)) = (&mut stateless, static_dets) {
                    ev.add_image(&sanitize_detections(&raw, n, res), &truths);
                }
            }
        }
        let rep = temporal.compute();
        let temporal_map50 = clean_f64(rep.map50 as f64);
        let stateless_map50 = stateless.as_ref().map(eval_map50);
        Ok(OmniStressDetectionAxis {
            condition: cond.as_str().to_string(),
            severity,
            stateless_map50,
            temporal_map50,
            temporal_map50_95: clean_f64(rep.map50_95 as f64),
            recall: clean_f64(rep.recall as f64),
            recovery_delta_map50: stateless_map50.map(|s| clean_f64(temporal_map50 - s)),
        })
    }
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
    let spec = cfg.episode_spec(env_name, env_tag);
    let mpc_steps = (cfg.horizon * 2).max(16);
    let (mut total_return, mut planned_episodes, mut plan_ms_sum, mut plan_calls) =
        (0.0f64, 0u64, 0.0f64, 0u64);

    for ep_idx in 0..cfg.eval_mpc_episodes {
        let prefix =
            spec.warmup(ep_idx, [0x09C0_0001, 0x09C0_0002], 0, mpc_steps + 16, false).map_err(env_err)?;
        let (mut ctx, mut env, mut cur_done) = (prefix.ctx, prefix.env, prefix.done);
        let (mut ep_return, mut ep_planned) = (0.0f64, false);
        for _ in 0..mpc_steps {
            if cur_done.is_done() {
                break;
            }
            let Some((action, plan_ms)) = entry.plan_action(&ctx, env_name)? else {
                crate::ensure!(
                    plan_calls == 0,
                    OmniBenchError::Entry(
                        "inconsistent plan_action: returned Some on an earlier step and None later".into(),
                    ),
                );
                return Ok((None, None));
            };
            validate_latency("plan_action", plan_ms)?;
            let action_space = &ctx.action_space;
            crate::ensure!(
                action_space.contains(&action),
                OmniBenchError::Entry(format!(
                    "plan_action returned invalid action {action:?} for {env_name:?} action space {action_space:?}"
                )),
            );
            plan_ms_sum += plan_ms;
            plan_calls += 1;
            ep_planned = true;

            let out = env.step(&action);
            ep_return += out.reward as f64;
            // Slide only the observed window. The full prefix is needed for exact replay.
            ctx.context_frames.rotate_left(1);
            *ctx.context_frames.last_mut().unwrap() = out.frame;
            if !ctx.context_actions.is_empty() {
                ctx.context_actions.rotate_left(1);
                *ctx.context_actions.last_mut().unwrap() = action.clone();
            }
            ctx.prefix_actions.push(action);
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

/// Clip only geometry. Multimodal branch ranking keeps the original finite score.
#[inline]
pub(super) fn clip_box(b: Xyxy, [width, height]: [u32; 2]) -> Option<Xyxy> {
    if ![b.x1, b.y1, b.x2, b.y2].into_iter().all(f32::is_finite) {
        return None;
    }
    let b = b.clip(width as f32, height as f32);
    (b.x2 > b.x1 && b.y2 > b.y1).then_some(b)
}

#[inline]
pub(super) fn sanitize_detection(
    d: &Detection,
    num_classes: usize,
    resolution: [u32; 2],
) -> Option<Detection> {
    if d.class as usize >= num_classes || !d.score.is_finite() {
        return None;
    }
    Some(Detection { bbox: clip_box(d.bbox, resolution)?, score: d.score.clamp(0.0, 1.0), ..*d })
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
    crate::ensure!(
        ms.is_finite() && ms >= 0.0,
        OmniBenchError::Entry(format!("{op} latency must be finite and >= 0.0, got {ms}")),
    );
    Ok(())
}

pub(super) fn env_err(err: folo_data::DataError) -> OmniBenchError {
    OmniBenchError::Env(err.to_string())
}

#[inline]
pub(crate) fn bbox_cmp(a: &Xyxy, b: &Xyxy) -> std::cmp::Ordering {
    a.x1.total_cmp(&b.x1)
        .then_with(|| a.y1.total_cmp(&b.y1))
        .then_with(|| a.x2.total_cmp(&b.x2))
        .then_with(|| a.y2.total_cmp(&b.y2))
}

#[inline]
pub(super) fn box_iou_f64(a: &Xyxy, b: &Xyxy) -> f64 {
    crate::score::iou_with_areas(
        a,
        crate::score::box_area_clamped_f64(a),
        b,
        crate::score::box_area_clamped_f64(b),
    )
}

/// Finite-safe `f32` box IoU returning `0.0` for non-finite or zero-area boxes.
#[inline]
pub(super) fn box_iou_f32(a: Xyxy, b: Xyxy) -> f32 {
    if ![a.x1, a.y1, a.x2, a.y2, b.x1, b.y1, b.x2, b.y2].into_iter().all(f32::is_finite) {
        return 0.0;
    }
    let inter = (a.x2.min(b.x2) - a.x1.max(b.x1)).max(0.0) * (a.y2.min(b.y2) - a.y1.max(b.y1)).max(0.0);
    if inter <= 0.0 {
        return 0.0;
    }
    let area_a = (a.x2 - a.x1).max(0.0) * (a.y2 - a.y1).max(0.0);
    let area_b = (b.x2 - b.x1).max(0.0) * (b.y2 - b.y1).max(0.0);
    let union = area_a + area_b - inter;
    if union > 0.0 && union.is_finite() { (inter / union).clamp(0.0, 1.0) } else { 0.0 }
}

/// Deterministic greedy class-matched IoU assignment over detections sorted by
/// `(score desc, class asc, bbox_cmp)`, invoking `on_match(det, truth, iou)` for each matched pair
/// and `on_unmatched(det)` for each unmatched detection. Returns the number of matched pairs.
pub(super) fn match_dets_sorted<F: PartialOrd + Copy>(
    dets: &[Detection],
    truths: &[folo_vision::Truth],
    min_score: Option<f32>,
    min_iou: F,
    iou_fn: impl Fn(&Xyxy, &Xyxy) -> F,
    mut on_match: impl FnMut(&Detection, &folo_vision::Truth, F),
    mut on_unmatched: impl FnMut(&Detection),
) -> usize {
    let mut order: Vec<usize> =
        (0..dets.len()).filter(|&i| min_score.is_none_or(|t| dets[i].score >= t)).collect();
    order.sort_by(|&a, &b| {
        let (da, db) = (&dets[a], &dets[b]);
        db.score
            .total_cmp(&da.score)
            .then_with(|| da.class.cmp(&db.class))
            .then_with(|| bbox_cmp(&da.bbox, &db.bbox))
    });
    let mut used = vec![false; truths.len()];
    let mut tp = 0usize;
    for &di in &order {
        let det = &dets[di];
        let mut best: Option<(usize, F)> = None;
        for (ti, tr) in truths.iter().enumerate() {
            if !used[ti] && tr.class == det.class {
                let iou = iou_fn(&det.bbox, &tr.bbox);
                if iou >= min_iou && best.is_none_or(|(_, bi)| iou > bi) {
                    best = Some((ti, iou));
                }
            }
        }
        if let Some((ti, iou)) = best {
            used[ti] = true;
            tp += 1;
            on_match(det, &truths[ti], iou);
        } else {
            on_unmatched(det);
        }
    }
    tp
}

/// Deterministic 1-to-1 greedy assignment over pre-sorted candidate pairs.
pub(super) fn greedy_match_1to1<P>(
    na: usize,
    nb: usize,
    pairs: &[P],
    indices: impl Fn(&P) -> (usize, usize),
    mut on_match: impl FnMut(&P),
) -> (Vec<bool>, Vec<bool>) {
    let mut used_a = vec![false; na];
    let mut used_b = vec![false; nb];
    for p in pairs {
        let (a, b) = indices(p);
        if !used_a[a] && !used_b[b] {
            used_a[a] = true;
            used_b[b] = true;
            on_match(p);
        }
    }
    (used_a, used_b)
}

/// Sanitizes `dets`, converts `boxes` into pixel truths, feeds `eval`, and returns the truth count.
pub(super) fn add_scored_frame(
    eval: &mut Evaluator,
    dets: &[Detection],
    boxes: &[FrameBox],
    num_classes: usize,
    resolution: [u32; 2],
) -> usize {
    let truths = frame_boxes_to_truths(boxes, resolution);
    eval.add_image(&sanitize_detections(dets, num_classes, resolution), &truths);
    truths.len()
}

/// Runs `detect_static` over `(frame, boxes)` pairs, validating latency and feeding `eval`.
/// Returns `(ms_sum, frame_count, gt_count)`.
pub(super) fn score_static_frames<'a, E: OmniEntry + ?Sized>(
    entry: &mut E,
    frames: impl IntoIterator<Item = (&'a Image, &'a [FrameBox])>,
    num_classes: usize,
    resolution: [u32; 2],
    eval: &mut Evaluator,
) -> Result<(f64, u64, usize)> {
    let (mut ms_sum, mut count, mut gt_count) = (0.0f64, 0u64, 0usize);
    for (frame, boxes) in frames {
        let (dets, ms) = entry.detect_static(frame)?;
        validate_latency("detect_static", ms)?;
        ms_sum += ms;
        count += 1;
        gt_count += add_scored_frame(eval, &dets, boxes, num_classes, resolution);
    }
    Ok((ms_sum, count, gt_count))
}

#[inline]
pub(super) fn eval_map50(ev: &Evaluator) -> f64 {
    clean_f64(ev.compute().map50 as f64)
}

pub(super) fn frame_quality(pred: &Image, gt: &Image) -> Result<(f64, f64)> {
    let error = mse(pred, gt).map_err(env_err)?;
    let psnr = report_psnr(error);
    let similarity = if error == 0.0 { 1.0 } else { ssim(pred, gt).map_err(env_err)? };
    Ok((psnr, similarity))
}
