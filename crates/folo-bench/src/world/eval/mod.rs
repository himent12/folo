//! 4-axis world-model benchmark evaluation engine (`evaluate_world_entry`, `evaluate_world_suite`).
//!
//! All math uses IEEE 754 basic operations (`+ - * / sqrt`) and [`folo_data::world::metrics`] (zero `libm`).
//! Parallel work (ground-truth episode simulation, per-step SSIM/PSNR/L1/tracking) collects into fixed-order
//! vectors and accumulates sequentially in `f64`, guaranteeing bit-identical outputs across OS, build profile,
//! and rayon thread count.

mod counterfactual;
mod horizon;
mod tracking;

use folo_data::Image;
use folo_data::world::psnr;

pub(crate) use counterfactual::{CfPrefix, CfPrefixSpec, build_cf_prefix, score_pixel_cf_frames};
pub(crate) use horizon::RewardDoneAccum;
pub(crate) use tracking::{EntityStepCounts, finalize_entity_tracking, score_step_entities_impl};

use super::config::WorldBenchConfig;
use super::report::{WorldBenchReport, WorldEnvReport, clean_f64};
use super::{MAX_PSNR_DB, Result, WorldBenchError, WorldEntry, WorldStepPrediction};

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

    // 1. Axes 1, 3 & 4 — Horizon rollout, per-step entity tracking, and reward/done calibration.
    let rollout = horizon::evaluate_horizon_episodes(env_name, env_tag, cfg, entry)?;

    // 2. Axis 2 — Counterfactual Action Sensitivity.
    let counterfactual = counterfactual::evaluate_counterfactuals(env_name, env_tag, cfg, entry)?;

    // 3. Axis 3 — Entity Tracking & Object Permanence summary.
    let entity_tracking = tracking::finalize_entity_tracking(rollout.entity_counts);

    Ok((
        WorldEnvReport {
            env: env_name.to_string(),
            entry_name: entry.name().to_string(),
            resolution: cfg.resolution,
            episodes: cfg.episodes_per_env,
            horizon: rollout.horizon,
            counterfactual,
            entity_tracking,
            reward_done: rollout.reward_done,
        },
        rollout.seen_reward_some,
        rollout.seen_done_some,
    ))
}

pub(crate) fn validate_frame_and_reward(
    frame: Option<&Image>,
    reward: Option<f32>,
    resolution: [u32; 2],
) -> std::result::Result<(), String> {
    if let Some(frame) = frame {
        let [w, h] = resolution;
        if frame.width != w || frame.height != h {
            return Err(format!(
                "predicted frame size {}x{} does not match environment resolution {w}x{h}",
                frame.width, frame.height
            ));
        }
        let need = w as usize * h as usize * 3;
        if frame.data.len() != need {
            return Err(format!("predicted frame buffer has {} bytes, expected {need}", frame.data.len()));
        }
    }
    if let Some(r) = reward
        && !r.is_finite()
    {
        return Err(format!("predicted reward must be finite, got {r}"));
    }
    Ok(())
}

pub(super) fn validate_prediction(pred: &WorldStepPrediction, resolution: [u32; 2]) -> Result<()> {
    validate_frame_and_reward(Some(&pred.frame), pred.reward, resolution).map_err(WorldBenchError::Entry)
}

pub(crate) fn finite_psnr(a: &Image, b: &Image) -> std::result::Result<f64, folo_data::DataError> {
    let raw = psnr(a, b)?;
    Ok(if raw.is_finite() { clean_f64(raw.clamp(0.0, MAX_PSNR_DB)) } else { MAX_PSNR_DB })
}

pub(crate) fn env_domain_tag(env_name: &str) -> u64 {
    match env_name {
        "arena" => 0xA8E4_A000,
        "breakout" => 0xB8EA_0000,
        "drive" => 0xD817_E000,
        other => {
            other.bytes().fold(0xCBF2_9CE4_8422_2325u64, |h, b| (h ^ b as u64).wrapping_mul(0x0100_0000_01B3))
        }
    }
}

pub(super) fn env_err(err: folo_data::DataError) -> WorldBenchError {
    WorldBenchError::Env(err.to_string())
}
