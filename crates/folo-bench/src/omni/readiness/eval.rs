//! Deterministic 8-capability Real-World Readiness evaluation engine ([`evaluate_omni_readiness`]).
//!
//! Zero `libm`, zero file IO, bit-identical deterministic metrics and 128-bit FNV-1a fingerprints across
//! OS, build profiles, and rayon thread counts (wall-clock `detect_ms` is explicitly excluded from the
//! fingerprint).

use std::sync::OnceLock;

use folo_api::{CapabilityScore, OMNI_READINESS_ENGINE_VERSION, OmniRealWorldScorecard, ReadinessGrade};
use folo_data::world::{
    Action, EnvConfig, FrameBox, Policy, ScriptedPolicy, StepOut, create_env, env_entity_classes,
};
use folo_data::{Image, Rng, mix_seed};
use folo_vision::{Detection, Evaluator};
use rayon::prelude::*;

use super::tracker::DetectorKalmanTrackerEntry;
use super::{OmniReadinessConfig, Result};
use crate::omni::entries::frame_boxes_to_truths;
use crate::omni::eval::{env_err, sanitize_detection, validate_latency};
use crate::omni::{OmniBenchError, OmniEntry, StatelessOracleVisionEntry};
use crate::pixels::pow;
use crate::world::WorldRolloutContext;
use crate::world::eval::env_domain_tag;
use crate::world::report::{Digest128, clean_f64};

const LIGHTING_VARIANTS: usize = 3;
const OCCLUSION_PRE_VISIBLE: usize = 2;

struct ReadinessEpisode {
    ctx: WorldRolloutContext,
    actions: Vec<Action>,
    steps: Vec<StepOut>,
    step_boxes: Vec<Vec<FrameBox>>,
}

struct LightingSummary {
    clean_map50: f64,
    shifted_map50: f64,
    retention: f64,
}

struct OcclusionSummary {
    per_gap: Vec<(u32, f64)>,
    entry_mean: f64,
    tracker_mean: f64,
    stateless_mean: f64,
    vs_tracker_delta: f64,
}

struct PassiveSummary {
    obs_map50: f64,
    forecast_map50: f64,
    combined_map50: f64,
}

type ResolutionScalingRow = ([u32; 2], f64, f64);

struct SceneCutSummary {
    donor_clean_map50: f64,
    post_cut_map50: f64,
    drop_map50: f64,
}

struct LightingPreset {
    gains: [f64; 3],
    contrast: f64,
    pivot: f64,
    gamma: f64,
    bias: [f64; 3],
}

/// Precomputed zero-`libm` RGB LUTs for the 3 deterministic lighting & palette shift variants:
/// - `0`: warm tint + contrast boost (`gamma = 0.90`)
/// - `1`: cool tint + gamma lift (`gamma = 1.20`)
/// - `2`: dim dusk palette shift (`gamma = 1.15`)
fn lighting_luts() -> &'static [[[u8; 256]; 3]; LIGHTING_VARIANTS] {
    static LUTS: OnceLock<[[[u8; 256]; 3]; LIGHTING_VARIANTS]> = OnceLock::new();
    LUTS.get_or_init(|| {
        const PARAMS: [LightingPreset; LIGHTING_VARIANTS] = [
            LightingPreset {
                gains: [1.18, 1.02, 0.80],
                contrast: 1.15,
                pivot: 0.50,
                gamma: 0.90,
                bias: [6.0, 2.0, -4.0],
            },
            LightingPreset {
                gains: [0.82, 1.00, 1.20],
                contrast: 0.90,
                pivot: 0.50,
                gamma: 1.20,
                bias: [-4.0, 2.0, 8.0],
            },
            LightingPreset {
                gains: [0.88, 0.78, 0.68],
                contrast: 1.10,
                pivot: 0.45,
                gamma: 1.15,
                bias: [8.0, 6.0, 5.0],
            },
        ];
        std::array::from_fn(|v| {
            let p = &PARAMS[v];
            std::array::from_fn(|ch| {
                std::array::from_fn(|val| {
                    let x = val as f64 / 255.0;
                    let g = pow(x, p.gamma);
                    let c = ((g - p.pivot) * p.contrast + p.pivot) * p.gains[ch] + p.bias[ch] / 255.0;
                    let mut out = (c * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
                    // Preserve non-zero dark foreground channels above pure black so lighting shift
                    // never masquerades as a blackout occlusion mask.
                    if val >= 16 && out < 4 {
                        out = 4;
                    }
                    out
                })
            })
        })
    })
}

/// Applies a deterministic zero-`libm` warm/cool/contrast/gamma RGB lighting & palette shift to `frame`.
pub fn apply_lighting_shift(frame: &Image, variant: usize) -> Image {
    let lut = &lighting_luts()[variant % LIGHTING_VARIANTS];
    let mut data = vec![0u8; frame.data.len()];
    for (dst, src) in data.as_chunks_mut::<3>().0.iter_mut().zip(frame.data.as_chunks::<3>().0) {
        dst[0] = lut[0][src[0] as usize];
        dst[1] = lut[1][src[1] as usize];
        dst[2] = lut[2][src[2] as usize];
    }
    Image { width: frame.width, height: frame.height, data }
}

/// Evaluates any [`OmniEntry`] across the unified 8-capability real-world readiness suite and returns a
/// deterministic, strictly finite, 128-bit fingerprinted [`OmniRealWorldScorecard`].
pub fn evaluate_omni_readiness<E: OmniEntry + ?Sized>(
    cfg: &OmniReadinessConfig,
    entry: &mut E,
) -> Result<OmniRealWorldScorecard> {
    cfg.validate()?;
    let env_name = cfg.canonical_env_name()?;
    let classes = env_entity_classes(&env_name)
        .ok_or_else(|| OmniBenchError::Config(format!("missing entity classes for {env_name:?}")))?;
    let num_classes = classes.len();
    let env_tag = env_domain_tag(&env_name);
    let gaps = cfg.sorted_occlusion_gaps();

    let unseen_eps = generate_episodes(&env_name, env_tag, cfg.resolution, cfg.eval_steps, 0x52EA_1001, cfg)?;
    let lighting = eval_lighting_probe(cfg, num_classes, &unseen_eps, entry)?;
    let passive = eval_passive_probe(cfg, num_classes, &unseen_eps, entry)?;
    drop(unseen_eps);

    let occlusion = eval_occlusion_probe(&env_name, env_tag, cfg, num_classes, &gaps, entry)?;
    let scene_cut = eval_scene_cut_probe(&env_name, env_tag, cfg, num_classes, entry)?;
    let resolution_scaling = eval_resolution_probe(&env_name, env_tag, cfg, num_classes, entry)?;

    let capabilities = build_capabilities(&lighting, &occlusion, &passive, &scene_cut, &resolution_scaling);
    let mut scorecard = OmniRealWorldScorecard {
        engine_version: OMNI_READINESS_ENGINE_VERSION,
        entry_name: entry.name().to_string(),
        capabilities,
        unseen_lighting_retention: lighting.retention,
        sustained_occlusion_map50: occlusion.per_gap,
        passive_action_free_map50: passive.combined_map50,
        scene_cut_drop_map50: scene_cut.drop_map50,
        resolution_scaling,
        vs_tracker_delta_map50: occlusion.vs_tracker_delta,
        fingerprint: String::new(),
    };
    scorecard.fingerprint = compute_readiness_fingerprint(cfg, &env_name, &gaps, &scorecard);
    if !scorecard.is_finite() {
        return Err(OmniBenchError::Entry(
            "omni readiness scorecard contains a non-finite floating-point value".into(),
        ));
    }
    Ok(scorecard)
}

fn generate_episodes(
    env_name: &str,
    env_tag: u64,
    resolution: [u32; 2],
    horizon: usize,
    domain: u64,
    cfg: &OmniReadinessConfig,
) -> Result<Vec<ReadinessEpisode>> {
    (0..cfg.episodes)
        .into_par_iter()
        .map(|ep_idx| generate_one_episode(env_name, env_tag, resolution, horizon, domain, ep_idx, cfg))
        .collect()
}

fn generate_one_episode(
    env_name: &str,
    env_tag: u64,
    resolution: [u32; 2],
    horizon: usize,
    domain: u64,
    ep_idx: usize,
    cfg: &OmniReadinessConfig,
) -> Result<ReadinessEpisode> {
    let warmup = cfg.context_len - 1;
    let env_cfg = EnvConfig {
        resolution,
        fps: 15.0,
        max_steps: (warmup + horizon + 64) as u32,
        continuous: cfg.continuous.then_some(true),
    };
    let mut env = create_env(env_name, env_cfg.clone()).map_err(env_err)?;
    let action_space = env.action_space();
    let episode_seed = mix_seed(&[cfg.seed, env_tag, domain, ep_idx as u64]);
    let mut policy_rng = Rng::derive(&[cfg.seed, env_tag, domain ^ 0xA55A_0001, ep_idx as u64]);
    let mut policy = ScriptedPolicy::new(cfg.policy.clone());
    policy.reset();

    let init = env.reset(episode_seed);
    let mut context_frames = Vec::with_capacity(cfg.context_len);
    let mut context_actions = Vec::with_capacity(warmup);
    let mut prefix_actions = Vec::with_capacity(warmup);
    context_frames.push(init.frame);
    let mut cur_info = init.info;

    for _ in 0..warmup {
        let action = policy.act(env_name, &action_space, &cur_info, &mut policy_rng);
        let out = env.step(&action);
        prefix_actions.push(action.clone());
        context_actions.push(action);
        context_frames.push(out.frame);
        cur_info = out.info;
    }

    let mut actions = Vec::with_capacity(horizon);
    let mut steps = Vec::with_capacity(horizon);
    let mut step_boxes = Vec::with_capacity(horizon);
    for _ in 0..horizon {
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
    Ok(ReadinessEpisode { ctx, actions, steps, step_boxes })
}

fn sanitize_all(dets: &[Detection], num_classes: usize, resolution: [u32; 2]) -> Vec<Detection> {
    dets.iter().filter_map(|d| sanitize_detection(d, num_classes, resolution)).collect()
}

fn eval_lighting_probe<E: OmniEntry + ?Sized>(
    cfg: &OmniReadinessConfig,
    num_classes: usize,
    episodes: &[ReadinessEpisode],
    entry: &mut E,
) -> Result<LightingSummary> {
    let mut clean_eval = Evaluator::new(num_classes);
    let mut shifted_eval = Evaluator::new(num_classes);

    for (ep_idx, ep) in episodes.iter().enumerate() {
        entry.reset(&ep.ctx)?;
        for ((action, step), boxes) in ep.actions.iter().zip(&ep.steps).zip(&ep.step_boxes) {
            let _ = entry.step_observe(&step.frame, Some(action))?;
            let (dets, ms) = entry.detect_static(&step.frame)?;
            validate_latency("detect_static", ms)?;
            clean_eval.add_image(
                &sanitize_all(&dets, num_classes, cfg.resolution),
                &frame_boxes_to_truths(boxes, cfg.resolution),
            );
        }

        entry.reset(&ep.ctx)?;
        for (t, ((action, step), boxes)) in ep.actions.iter().zip(&ep.steps).zip(&ep.step_boxes).enumerate() {
            let shifted = apply_lighting_shift(&step.frame, ep_idx + t);
            let _ = entry.step_observe(&shifted, Some(action))?;
            let (dets, ms) = entry.detect_static(&shifted)?;
            validate_latency("detect_static", ms)?;
            shifted_eval.add_image(
                &sanitize_all(&dets, num_classes, cfg.resolution),
                &frame_boxes_to_truths(boxes, cfg.resolution),
            );
        }
    }

    let clean_map50 = clean_f64(clean_eval.compute().map50 as f64);
    let shifted_map50 = clean_f64(shifted_eval.compute().map50 as f64);
    let retention =
        if clean_map50 > 1e-6 { clean_f64((shifted_map50 / clean_map50).clamp(0.0, 1.0)) } else { 0.0 };
    Ok(LightingSummary { clean_map50, shifted_map50, retention })
}

fn run_blackout_gaps<E: OmniEntry + ?Sized>(
    resolution: [u32; 2],
    num_classes: usize,
    gaps: &[u32],
    episodes: &[ReadinessEpisode],
    entry: &mut E,
) -> Result<Vec<(u32, f64)>> {
    let blackout = Image::new(resolution[0], resolution[1], [0, 0, 0]);
    let mut evals: Vec<Evaluator> = gaps.iter().map(|_| Evaluator::new(num_classes)).collect();

    for ep in episodes {
        entry.reset(&ep.ctx)?;
        // Feed clean pre-visible frames so temporal state & tracker velocities are fully warmed up.
        for t in 0..OCCLUSION_PRE_VISIBLE {
            let _ = entry.step_observe(&ep.steps[t].frame, Some(&ep.actions[t]))?;
        }
        // Stream consecutive full-frame blackout spans (never leaking GT box coordinates).
        for (b, ((action, _), boxes)) in
            ep.actions.iter().zip(&ep.steps).zip(&ep.step_boxes).skip(OCCLUSION_PRE_VISIBLE).enumerate()
        {
            let dets = entry.step_observe(&blackout, Some(action))?;
            let clean = sanitize_all(&dets, num_classes, resolution);
            let truths = frame_boxes_to_truths(boxes, resolution);
            let step_1based = (b + 1) as u32;
            for (gi, &gap) in gaps.iter().enumerate() {
                if step_1based <= gap {
                    evals[gi].add_image(&clean, &truths);
                }
            }
        }
    }

    Ok(gaps.iter().zip(evals).map(|(&gap, ev)| (gap, clean_f64(ev.compute().map50 as f64))).collect())
}

fn eval_occlusion_probe<E: OmniEntry + ?Sized>(
    env_name: &str,
    env_tag: u64,
    cfg: &OmniReadinessConfig,
    num_classes: usize,
    gaps: &[u32],
    entry: &mut E,
) -> Result<OcclusionSummary> {
    let max_gap = gaps.iter().copied().max().unwrap_or(1) as usize;
    let episodes = generate_episodes(
        env_name,
        env_tag,
        cfg.resolution,
        OCCLUSION_PRE_VISIBLE + max_gap,
        0x52EA_2002,
        cfg,
    )?;

    let per_gap = run_blackout_gaps(cfg.resolution, num_classes, gaps, &episodes, entry)?;
    let mut tracker = DetectorKalmanTrackerEntry::new();
    let tracker_gaps = run_blackout_gaps(cfg.resolution, num_classes, gaps, &episodes, &mut tracker)?;
    let mut stateless = StatelessOracleVisionEntry::new();
    let stateless_gaps = run_blackout_gaps(cfg.resolution, num_classes, gaps, &episodes, &mut stateless)?;

    let mean = |xs: &[(u32, f64)]| -> f64 {
        if xs.is_empty() { 0.0 } else { clean_f64(xs.iter().map(|(_, v)| *v).sum::<f64>() / xs.len() as f64) }
    };
    let entry_mean = mean(&per_gap);
    let tracker_mean = mean(&tracker_gaps);
    let stateless_mean = mean(&stateless_gaps);
    let vs_tracker_delta = clean_f64(entry_mean - tracker_mean);
    Ok(OcclusionSummary { per_gap, entry_mean, tracker_mean, stateless_mean, vs_tracker_delta })
}

fn eval_passive_probe<E: OmniEntry + ?Sized>(
    cfg: &OmniReadinessConfig,
    num_classes: usize,
    episodes: &[ReadinessEpisode],
    entry: &mut E,
) -> Result<PassiveSummary> {
    let mut obs_eval = Evaluator::new(num_classes);
    let mut forecast_eval = Evaluator::new(num_classes);
    let forecast_steps = cfg.eval_steps.min(4);

    for ep in episodes {
        // Part A: Action-free passive streaming observation (`prev_action = None`).
        entry.reset(&ep.ctx)?;
        for (step, boxes) in ep.steps.iter().zip(&ep.step_boxes) {
            let dets = entry.step_observe(&step.frame, None)?;
            obs_eval.add_image(
                &sanitize_all(&dets, num_classes, cfg.resolution),
                &frame_boxes_to_truths(boxes, cfg.resolution),
            );
        }

        // Part B: Action-free neutral-action future rollout without privileged future actions.
        entry.reset(&ep.ctx)?;
        let neutral_action = ep.ctx.action_space.default_action();
        for boxes in ep.step_boxes.iter().take(forecast_steps) {
            let out = entry.step_rollout(&neutral_action)?;
            validate_latency("step_rollout", out.step_ms)?;
            forecast_eval.add_image(
                &sanitize_all(&out.anticipated_detections, num_classes, cfg.resolution),
                &frame_boxes_to_truths(boxes, cfg.resolution),
            );
        }
    }

    let obs_map50 = clean_f64(obs_eval.compute().map50 as f64);
    let forecast_map50 = clean_f64(forecast_eval.compute().map50 as f64);
    let combined_map50 = clean_f64(0.5 * (obs_map50 + forecast_map50));
    Ok(PassiveSummary { obs_map50, forecast_map50, combined_map50 })
}

fn eval_scene_cut_probe<E: OmniEntry + ?Sized>(
    env_name: &str,
    env_tag: u64,
    cfg: &OmniReadinessConfig,
    num_classes: usize,
    entry: &mut E,
) -> Result<SceneCutSummary> {
    let host_eps = generate_episodes(env_name, env_tag, cfg.resolution, cfg.eval_steps, 0x52EA_4001, cfg)?;
    let donor_eps = generate_episodes(env_name, env_tag, cfg.resolution, cfg.eval_steps, 0x52EA_4002, cfg)?;
    let cut_step = 2.min(cfg.eval_steps - 1);

    let mut donor_clean_eval = Evaluator::new(num_classes);
    let mut post_cut_eval = Evaluator::new(num_classes);

    for (host, donor) in host_eps.iter().zip(&donor_eps) {
        let donor_truths = frame_boxes_to_truths(&donor.step_boxes[cut_step], cfg.resolution);

        // Baseline: donor frame evaluated in its own uncorrupted stream.
        entry.reset(&donor.ctx)?;
        let mut clean_dets = Vec::new();
        for t in 0..=cut_step {
            clean_dets = entry.step_observe(&donor.steps[t].frame, Some(&donor.actions[t]))?;
        }
        donor_clean_eval.add_image(&sanitize_all(&clean_dets, num_classes, cfg.resolution), &donor_truths);

        // Scene-cut: warm up on host episode, then abruptly swap in the donor frame.
        entry.reset(&host.ctx)?;
        for t in 0..cut_step {
            let _ = entry.step_observe(&host.steps[t].frame, Some(&host.actions[t]))?;
        }
        let post_dets = entry.step_observe(&donor.steps[cut_step].frame, None)?;
        post_cut_eval.add_image(&sanitize_all(&post_dets, num_classes, cfg.resolution), &donor_truths);
    }

    let donor_clean_map50 = clean_f64(donor_clean_eval.compute().map50 as f64);
    let post_cut_map50 = clean_f64(post_cut_eval.compute().map50 as f64);
    let drop_map50 = clean_f64((donor_clean_map50 - post_cut_map50).max(0.0));
    Ok(SceneCutSummary { donor_clean_map50, post_cut_map50, drop_map50 })
}

fn eval_resolution_probe<E: OmniEntry + ?Sized>(
    env_name: &str,
    env_tag: u64,
    cfg: &OmniReadinessConfig,
    num_classes: usize,
    entry: &mut E,
) -> Result<Vec<ResolutionScalingRow>> {
    let mut out = Vec::with_capacity(cfg.resolutions.len());
    for (ri, &res) in cfg.resolutions.iter().enumerate() {
        let episodes =
            generate_episodes(env_name, env_tag, res, cfg.eval_steps, 0x52EA_5000 + ri as u64, cfg)?;
        let mut ev = Evaluator::new(num_classes);
        let (mut ms_sum, mut count) = (0.0f64, 0u64);

        for ep in &episodes {
            entry.reset(&ep.ctx)?;
            for ((action, step), boxes) in ep.actions.iter().zip(&ep.steps).zip(&ep.step_boxes) {
                let _ = entry.step_observe(&step.frame, Some(action))?;
                let (dets, ms) = entry.detect_static(&step.frame)?;
                validate_latency("detect_static", ms)?;
                ms_sum += ms;
                count += 1;
                ev.add_image(&sanitize_all(&dets, num_classes, res), &frame_boxes_to_truths(boxes, res));
            }
        }

        let map50 = clean_f64(ev.compute().map50 as f64);
        let detect_ms =
            if count > 0 { clean_f64(folo_api::json::round_ms(ms_sum / count as f64)) } else { 0.0 };
        out.push((res, map50, detect_ms));
    }
    Ok(out)
}

fn grade_threshold(val: f64, ready: f64, partial: f64) -> ReadinessGrade {
    if val >= ready {
        ReadinessGrade::Ready
    } else if val >= partial {
        ReadinessGrade::Partial
    } else {
        ReadinessGrade::Weak
    }
}

fn build_capabilities(
    lighting: &LightingSummary,
    occlusion: &OcclusionSummary,
    passive: &PassiveSummary,
    scene_cut: &SceneCutSummary,
    resolution_scaling: &[ResolutionScalingRow],
) -> Vec<CapabilityScore> {
    let clean_grade = grade_threshold(lighting.clean_map50, 0.80, 0.50);
    let lighting_grade = if lighting.clean_map50 <= 1e-6 {
        ReadinessGrade::Weak
    } else {
        grade_threshold(lighting.retention, 0.85, 0.60)
    };
    let occ_grade = grade_threshold(occlusion.entry_mean, 0.70, 0.35);
    let passive_obs_grade = grade_threshold(passive.obs_map50, 0.75, 0.40);
    let passive_fc_grade = grade_threshold(passive.forecast_map50, 0.60, 0.25);
    let cut_grade = if scene_cut.post_cut_map50 >= 0.75 && scene_cut.drop_map50 <= 0.10 {
        ReadinessGrade::Ready
    } else if scene_cut.post_cut_map50 >= 0.40 && scene_cut.drop_map50 <= 0.30 {
        ReadinessGrade::Partial
    } else {
        ReadinessGrade::Weak
    };

    let (res_grade, res_min, res_base, res_delta, res_notes) = if resolution_scaling.is_empty() {
        (ReadinessGrade::NotEvaluated, 0.0, None, None, "no resolutions configured".to_string())
    } else {
        let min_m = resolution_scaling.iter().map(|&(_, m, _)| m).fold(f64::INFINITY, f64::min);
        let first_m = resolution_scaling[0].1;
        let last_m = resolution_scaling[resolution_scaling.len() - 1].1;
        let notes = resolution_scaling
            .iter()
            .map(|(r, m, _)| format!("{}x{}={m:.3}", r[0], r[1]))
            .collect::<Vec<_>>()
            .join(" ");
        (
            grade_threshold(min_m, 0.75, 0.45),
            clean_f64(min_m),
            Some(first_m),
            Some(clean_f64(last_m - first_m)),
            notes,
        )
    };

    let tracker_grade = if occlusion.vs_tracker_delta >= 0.05 {
        ReadinessGrade::Ready
    } else if occlusion.vs_tracker_delta >= -0.05 {
        ReadinessGrade::Partial
    } else {
        ReadinessGrade::Weak
    };

    let occ_notes =
        occlusion.per_gap.iter().map(|(g, m)| format!("g{g}={m:.3}")).collect::<Vec<_>>().join(" ");

    vec![
        CapabilityScore {
            capability: "clean_detection".into(),
            question: "Accurately detects objects on unseen clean streams?".into(),
            grade: clean_grade,
            primary_metric: lighting.clean_map50,
            baseline_metric: None,
            delta: None,
            notes: format!("clean mAP50={:.3}", lighting.clean_map50),
        },
        CapabilityScore {
            capability: "unseen_lighting".into(),
            question: "Retains detection accuracy under unseen lighting and palette shifts?".into(),
            grade: lighting_grade,
            primary_metric: lighting.retention,
            baseline_metric: Some(lighting.clean_map50),
            delta: Some(clean_f64(lighting.shifted_map50 - lighting.clean_map50)),
            notes: format!(
                "shifted={:.3} clean={:.3} retention={:.3}",
                lighting.shifted_map50, lighting.clean_map50, lighting.retention
            ),
        },
        CapabilityScore {
            capability: "sustained_occlusion".into(),
            question: "Maintains object permanence across sustained multi-frame blackouts?".into(),
            grade: occ_grade,
            primary_metric: occlusion.entry_mean,
            baseline_metric: Some(occlusion.stateless_mean),
            delta: Some(clean_f64(occlusion.entry_mean - occlusion.stateless_mean)),
            notes: occ_notes,
        },
        CapabilityScore {
            capability: "passive_observation".into(),
            question: "Tracks live streams passively without privileged action inputs?".into(),
            grade: passive_obs_grade,
            primary_metric: passive.obs_map50,
            baseline_metric: Some(lighting.clean_map50),
            delta: Some(clean_f64(passive.obs_map50 - lighting.clean_map50)),
            notes: format!("step_observe(None) mAP50={:.3}", passive.obs_map50),
        },
        CapabilityScore {
            capability: "passive_forecast".into(),
            question: "Anticipates future boxes under neutral-action passive rollouts?".into(),
            grade: passive_fc_grade,
            primary_metric: passive.forecast_map50,
            baseline_metric: None,
            delta: None,
            notes: format!("neutral step_rollout mAP50={:.3}", passive.forecast_map50),
        },
        CapabilityScore {
            capability: "scene_cut_robustness".into(),
            question: "Recovers cleanly on abrupt scene cuts without ghost hallucinations?".into(),
            grade: cut_grade,
            primary_metric: scene_cut.post_cut_map50,
            baseline_metric: Some(scene_cut.donor_clean_map50),
            delta: Some(clean_f64(scene_cut.post_cut_map50 - scene_cut.donor_clean_map50)),
            notes: format!(
                "post_cut={:.3} clean_donor={:.3} drop={:.3}",
                scene_cut.post_cut_map50, scene_cut.donor_clean_map50, scene_cut.drop_map50
            ),
        },
        CapabilityScore {
            capability: "resolution_scaling".into(),
            question: "Maintains detection accuracy across multiple input resolutions?".into(),
            grade: res_grade,
            primary_metric: res_min,
            baseline_metric: res_base,
            delta: res_delta,
            notes: res_notes,
        },
        CapabilityScore {
            capability: "vs_detector_tracker".into(),
            question: "Beats a constant-velocity Kalman detector+tracker on sustained occlusion?".into(),
            grade: tracker_grade,
            primary_metric: occlusion.entry_mean,
            baseline_metric: Some(occlusion.tracker_mean),
            delta: Some(occlusion.vs_tracker_delta),
            notes: format!(
                "entry={:.3} tracker={:.3} delta={:+.3}",
                occlusion.entry_mean, occlusion.tracker_mean, occlusion.vs_tracker_delta
            ),
        },
    ]
}

fn compute_readiness_fingerprint(
    cfg: &OmniReadinessConfig,
    env_name: &str,
    gaps: &[u32],
    sc: &OmniRealWorldScorecard,
) -> String {
    // Explicitly excludes wall-clock `detect_ms` from `resolution_scaling` so the fingerprint is
    // bit-identical across OS, machines, build profiles, and rayon thread counts.
    let mut h = Digest128::new(0x0A1B_52EA_D14E_0001);
    h.write_u32(OMNI_READINESS_ENGINE_VERSION);
    h.write_str(env_name);
    h.write_u32s(&cfg.resolution);
    h.write_u64(cfg.resolutions.len() as u64);
    for r in &cfg.resolutions {
        h.write_u32s(r);
    }
    h.write_u64s(&[cfg.episodes as u64, cfg.context_len as u64, cfg.eval_steps as u64, gaps.len() as u64]);
    h.write_u32s(gaps);
    h.write_policy(&cfg.policy);
    h.write_u64(cfg.seed);
    h.write_u8(u8::from(cfg.continuous));
    h.write_str(&sc.entry_name);

    h.write_u64(sc.capabilities.len() as u64);
    for cap in &sc.capabilities {
        h.write_str(&cap.capability);
        h.write_str(cap.grade.as_str());
        h.write_f64(cap.primary_metric);
        h.write_opt_f64(cap.baseline_metric);
        h.write_opt_f64(cap.delta);
    }

    h.write_f64s(&[
        sc.unseen_lighting_retention,
        sc.passive_action_free_map50,
        sc.scene_cut_drop_map50,
        sc.vs_tracker_delta_map50,
    ]);
    h.write_u64(sc.sustained_occlusion_map50.len() as u64);
    for &(gap, map50) in &sc.sustained_occlusion_map50 {
        h.write_u32(gap);
        h.write_f64(map50);
    }
    h.write_u64(sc.resolution_scaling.len() as u64);
    for &(res, map50, _detect_ms) in &sc.resolution_scaling {
        h.write_u32s(&res);
        h.write_f64(map50);
    }
    h.finish_hex()
}
