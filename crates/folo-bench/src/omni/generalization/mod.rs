//! Zero-shot unseen-venue generalization benchmark for FOLO-Omni.
//!
//! Evaluates any [`OmniEntry`] on one base in-domain procedural room ([`ProceduralEnvSpec`]) and
//! three or more strictly unseen procedural test venues featuring novel backdrop styles, novel
//! wall topologies, novel warm/cool RGB palettes, deterministic zero-`libm` photometric
//! [`LightingShift`], and optional [`CameraShift`] (`ZoomCrop` / `Aspect16x9`).
//!
//! Crucially, entity tracking (`entity_iou_f1`, `entity_centroid_err`) is scored purely via
//! class-matched box-IoU and centroid error against transformed `Environment::render_boxes()` —
//! never via hardcoded RGB colour probes — so metrics remain exact across arbitrary palette,
//! lighting, and camera shifts.
//!
//! Pure in-memory library: zero file IO, zero platform `libm` calls, bit-identical deterministic
//! metrics and 128-bit FNV-1a fingerprints ([`Digest128`]) across OS, build profiles, and rayon
//! thread counts.

mod entries;
mod venues;

use folo_data::world::env::procedural::MAX_PROCEDURAL_STEPS;
use folo_data::world::{
    Action, ActionSpace, EnvConfig, Environment, FrameBox, ProceduralEnv, ProceduralEnvSpec, mse, ssim,
};
use folo_data::{Image, Rng, mix_seed};
use folo_vision::{Detection, Evaluator, Truth, Xyxy};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use super::entries::frame_boxes_to_truths;
use super::{OmniBenchError, OmniEntry, Result};
use crate::world::WorldRolloutContext;
use crate::world::eval::{env_domain_tag, finite_psnr, validate_frame_and_reward};
use crate::world::report::{Digest128, clean_f64};

pub use entries::{ProceduralCopyLastEntry, ProceduralOracleOmniEntry};
use venues::transform_venue_observation;
pub use venues::{
    CameraShift, LightingShift, OmniGeneralizationConfig, OmniVenueSpec, apply_camera_shift,
    apply_lighting_shift,
};

/// Engine version of the zero-shot unseen-venue generalization benchmark (independent of
/// [`super::OMNI_BENCH_ENGINE_VERSION`]).
pub const OMNI_GENERALIZATION_ENGINE_VERSION: u32 = 1;

/// IoU matching threshold used for box-based entity tracking (`entity_iou_f1` & `entity_centroid_err`).
const ENTITY_TRACK_IOU_THRESH: f64 = 0.50;

/// Per-venue zero-shot detection, world-fidelity, and box-IoU entity-tracking metrics.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OmniVenueMetrics {
    /// Venue identifier (or `"unseen_mean"` for the macro-average across unseen venues).
    pub venue_name: String,
    /// Stateless single-frame detection `mAP@0.50` across all frames of this venue.
    pub clean_map50: f64,
    /// Stateless single-frame detection `mAP@0.50:0.95` across all frames of this venue.
    pub clean_map50_95: f64,
    /// 1-step anticipatory future detection `mAP@0.50` at rollout horizon `h = 1`.
    pub forecast_h1_map50: f64,
    /// 1-step predicted frame PSNR (dB, finite-capped at `100.0`), or `None` when entry emits no frames.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub psnr_1: Option<f64>,
    /// 1-step predicted frame windowed SSIM (`0.0` when entry emits no frames).
    pub ssim_1: f64,
    /// Box-IoU entity tracking F1 (`IoU >= 0.50`, class-matched against `env.render_boxes()`).
    pub entity_iou_f1: f64,
    /// Mean Euclidean centroid error in pixels across matched boxes (`None` when zero matches).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub entity_centroid_err: Option<f64>,
}

impl OmniVenueMetrics {
    fn is_finite(&self) -> bool {
        [self.clean_map50, self.clean_map50_95, self.forecast_h1_map50, self.ssim_1, self.entity_iou_f1]
            .into_iter()
            .all(f64::is_finite)
            && self.psnr_1.is_none_or(f64::is_finite)
            && self.entity_centroid_err.is_none_or(f64::is_finite)
    }
}

/// Complete zero-shot unseen-venue generalization report produced by [`evaluate_omni_generalization`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OmniGeneralizationReport {
    /// Display name of the evaluated [`OmniEntry`].
    pub entry_name: String,
    /// Engine version ([`OMNI_GENERALIZATION_ENGINE_VERSION`]).
    pub engine_version: u32,
    /// Deterministic 128-bit lowercase hexadecimal fingerprint covering engine version, config,
    /// entry name, and every venue metric (excludes wall-clock timings).
    pub fingerprint: String,
    /// Metrics on the in-domain base venue.
    pub in_domain: OmniVenueMetrics,
    /// Per-venue zero-shot metrics across all configured unseen venues in order.
    pub unseen_venues: Vec<OmniVenueMetrics>,
    /// Macro-average metrics across [`Self::unseen_venues`].
    pub unseen_mean: OmniVenueMetrics,
    /// Clean `mAP@0.50` generalization gap (`in_domain.clean_map50 - unseen_mean.clean_map50`).
    pub generalization_gap_map50: f64,
    /// 1-step PSNR generalization gap (`in_domain.psnr_1 - unseen_mean.psnr_1`), when frames are emitted.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub generalization_gap_psnr: Option<f64>,
}

impl OmniGeneralizationReport {
    fn check_finite(&self) -> Result<()> {
        let ok = self.in_domain.is_finite()
            && self.unseen_venues.iter().all(OmniVenueMetrics::is_finite)
            && self.unseen_mean.is_finite()
            && self.generalization_gap_map50.is_finite()
            && self.generalization_gap_psnr.is_none_or(f64::is_finite);
        if !ok {
            return Err(OmniBenchError::Entry(
                "omni generalization report contains a non-finite floating-point value".into(),
            ));
        }
        Ok(())
    }
}

struct VenueEpisode {
    ctx: WorldRolloutContext,
    context_boxes: Vec<Vec<FrameBox>>,
    actions: Vec<Action>,
    step_frames: Vec<Image>,
    step_boxes: Vec<Vec<FrameBox>>,
}

pub(super) fn build_venue_env(spec: &ProceduralEnvSpec, min_steps: u32) -> Result<ProceduralEnv> {
    let mut adj = spec.clone();
    adj.max_steps = adj.max_steps.max(min_steps).min(MAX_PROCEDURAL_STEPS);
    ProceduralEnv::new(adj).map_err(|e| OmniBenchError::Env(e.to_string()))
}

fn sample_exploratory_action(
    space: &ActionSpace,
    bindings: &[folo_data::world::ProceduralActionBinding],
    prev: Option<&Action>,
    step_idx: usize,
    rng: &mut Rng,
) -> Action {
    const STICKY_PROB: f32 = 0.65;
    if let Some(prev_act) = prev
        && step_idx > 0
        && rng.f32() < STICKY_PROB
    {
        return prev_act.clone();
    }
    match space {
        ActionSpace::Discrete { names } => {
            let n = names.len();
            if n <= 1 {
                return Action::Discrete(0);
            }
            let active: Vec<u32> = if bindings.len() == n {
                bindings
                    .iter()
                    .enumerate()
                    .filter(|(_, b)| !matches!(b, folo_data::world::ProceduralActionBinding::Noop))
                    .map(|(i, _)| i as u32)
                    .collect()
            } else {
                names
                    .iter()
                    .enumerate()
                    .filter(|(_, name)| {
                        let lo = name.trim().to_ascii_lowercase();
                        !matches!(lo.as_str(), "noop" | "stay" | "idle" | "none")
                    })
                    .map(|(i, _)| i as u32)
                    .collect()
            };
            if active.is_empty() {
                Action::Discrete(rng.below(n) as u32)
            } else {
                Action::Discrete(active[rng.below(active.len())])
            }
        }
        ActionSpace::Continuous { dim, low, high, .. } => {
            Action::Continuous((0..*dim).map(|i| rng.uniform(low[i], high[i])).collect())
        }
    }
}

fn generate_venue_episode(
    venue: &OmniVenueSpec,
    venue_tag: u64,
    ep_idx: usize,
    cfg: &OmniGeneralizationConfig,
) -> Result<VenueEpisode> {
    let warmup = cfg.context_len - 1;
    let min_steps = (warmup + cfg.horizon + 16) as u32;
    let mut env = build_venue_env(&venue.env_spec, min_steps)?;
    let action_space = env.action_space();
    let episode_seed = mix_seed(&[cfg.seed, venue_tag, 0x6E4E_5001, ep_idx as u64]);
    let mut act_rng = Rng::derive(&[cfg.seed, venue_tag, 0x6E4E_A002, ep_idx as u64]);

    let init = env.reset(episode_seed);
    let (init_frame, init_boxes) =
        transform_venue_observation(&init.frame, &env.render_boxes(), venue.lighting, venue.camera)?;

    let mut context_frames = Vec::with_capacity(cfg.context_len);
    let mut context_boxes = Vec::with_capacity(cfg.context_len);
    let mut context_actions = Vec::with_capacity(warmup);
    let mut prefix_actions = Vec::with_capacity(warmup);
    context_frames.push(init_frame);
    context_boxes.push(init_boxes);

    let mut prev_act: Option<Action> = None;
    for s in 0..warmup {
        let action = sample_exploratory_action(
            &action_space,
            &venue.env_spec.action_bindings,
            prev_act.as_ref(),
            s,
            &mut act_rng,
        );
        let out = env.step(&action);
        let (frame, boxes) =
            transform_venue_observation(&out.frame, &env.render_boxes(), venue.lighting, venue.camera)?;
        prefix_actions.push(action.clone());
        context_actions.push(action.clone());
        context_frames.push(frame);
        context_boxes.push(boxes);
        prev_act = Some(action);
    }

    let mut actions = Vec::with_capacity(cfg.horizon);
    let mut step_frames = Vec::with_capacity(cfg.horizon);
    let mut step_boxes = Vec::with_capacity(cfg.horizon);
    for h in 0..cfg.horizon {
        let action = sample_exploratory_action(
            &action_space,
            &venue.env_spec.action_bindings,
            prev_act.as_ref(),
            warmup + h,
            &mut act_rng,
        );
        let out = env.step(&action);
        let (frame, boxes) =
            transform_venue_observation(&out.frame, &env.render_boxes(), venue.lighting, venue.camera)?;
        actions.push(action.clone());
        step_frames.push(frame);
        step_boxes.push(boxes);
        prev_act = Some(action);
    }

    let env_cfg = EnvConfig {
        resolution: venue.env_spec.resolution,
        fps: venue.env_spec.fps,
        max_steps: venue.env_spec.max_steps.max(min_steps).min(MAX_PROCEDURAL_STEPS),
        continuous: matches!(action_space, ActionSpace::Continuous { .. }).then_some(true),
    };
    let ctx = WorldRolloutContext {
        env_name: venue.venue_name.clone(),
        env_config: env_cfg,
        action_space,
        episode_seed,
        prefix_actions,
        context_frames,
        context_actions,
    };
    Ok(VenueEpisode { ctx, context_boxes, actions, step_frames, step_boxes })
}

#[inline]
fn sanitize_det(d: &Detection, num_classes: usize, resolution: [u32; 2]) -> Option<Detection> {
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

fn sanitize_dets(dets: &[Detection], num_classes: usize, resolution: [u32; 2]) -> Vec<Detection> {
    dets.iter().filter_map(|d| sanitize_det(d, num_classes, resolution)).collect()
}

fn validate_latency(op: &str, ms: f64) -> Result<()> {
    if !ms.is_finite() || ms < 0.0 {
        return Err(OmniBenchError::Entry(format!("{op} latency must be finite and >= 0.0, got {ms}")));
    }
    Ok(())
}

#[inline]
fn box_iou_f64(a: Xyxy, b: Xyxy) -> f64 {
    let ix1 = (a.x1 as f64).max(b.x1 as f64);
    let iy1 = (a.y1 as f64).max(b.y1 as f64);
    let ix2 = (a.x2 as f64).min(b.x2 as f64);
    let iy2 = (a.y2 as f64).min(b.y2 as f64);
    let inter = (ix2 - ix1).max(0.0) * (iy2 - iy1).max(0.0);
    if inter <= 0.0 {
        return 0.0;
    }
    let area_a = ((a.x2 as f64) - (a.x1 as f64)).max(0.0) * ((a.y2 as f64) - (a.y1 as f64)).max(0.0);
    let area_b = ((b.x2 as f64) - (b.x1 as f64)).max(0.0) * ((b.y2 as f64) - (b.y1 as f64)).max(0.0);
    let union = area_a + area_b - inter;
    if union > 0.0 { inter / union } else { 0.0 }
}

/// Minimum confidence threshold used for hard entity-tracking F1 / centroid error matching so
/// low-confidence tail boxes emitted for full-PR-curve `mAP@0.50` sweeps do not collapse `entity_iou_f1`.
const ENTITY_TRACK_CONF_THRESH: f32 = 0.25;

#[derive(Default)]
struct BoxTrackAccum {
    tp: u64,
    fp: u64,
    fn_count: u64,
    centroid_err_sum: f64,
}

impl BoxTrackAccum {
    fn add_frame(&mut self, preds: &[Detection], truths: &[Truth]) {
        let mut sorted: Vec<Detection> =
            preds.iter().copied().filter(|d| d.score >= ENTITY_TRACK_CONF_THRESH).collect();
        sorted.sort_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| a.class.cmp(&b.class))
                .then_with(|| a.bbox.x1.total_cmp(&b.bbox.x1))
                .then_with(|| a.bbox.y1.total_cmp(&b.bbox.y1))
                .then_with(|| a.bbox.x2.total_cmp(&b.bbox.x2))
                .then_with(|| a.bbox.y2.total_cmp(&b.bbox.y2))
        });

        let mut matched = vec![false; truths.len()];
        let mut frame_tp = 0u64;
        for det in &sorted {
            let mut best_idx: Option<usize> = None;
            let mut best_iou = ENTITY_TRACK_IOU_THRESH;
            for (j, gt) in truths.iter().enumerate() {
                if matched[j] || gt.class != det.class {
                    continue;
                }
                let iou = box_iou_f64(det.bbox, gt.bbox);
                if iou >= best_iou && (best_idx.is_none() || iou > best_iou) {
                    best_iou = iou;
                    best_idx = Some(j);
                }
            }
            if let Some(j) = best_idx {
                matched[j] = true;
                frame_tp += 1;
                let gt = truths[j].bbox;
                let dx = 0.5 * ((det.bbox.x1 + det.bbox.x2) - (gt.x1 + gt.x2)) as f64;
                let dy = 0.5 * ((det.bbox.y1 + det.bbox.y2) - (gt.y1 + gt.y2)) as f64;
                self.centroid_err_sum += (dx * dx + dy * dy).sqrt();
            } else {
                self.fp += 1;
            }
        }
        self.tp += frame_tp;
        self.fn_count += (truths.len() as u64).saturating_sub(frame_tp);
    }

    fn finalize(&self) -> (f64, Option<f64>) {
        let denom = 2 * self.tp + self.fp + self.fn_count;
        let f1 = if denom == 0 { 0.0 } else { clean_f64((2 * self.tp) as f64 / denom as f64) };
        let err = (self.tp > 0).then(|| clean_f64(self.centroid_err_sum / self.tp as f64));
        (f1, err)
    }
}

fn evaluate_venue<E: OmniEntry + ?Sized>(
    venue: &OmniVenueSpec,
    cfg: &OmniGeneralizationConfig,
    num_classes: usize,
    entry: &mut E,
) -> Result<OmniVenueMetrics> {
    let resolution = venue.env_spec.resolution;
    let venue_tag = env_domain_tag(&venue.venue_name);
    let episodes: Vec<VenueEpisode> = (0..cfg.episodes_per_venue)
        .into_par_iter()
        .map(|ep_idx| generate_venue_episode(venue, venue_tag, ep_idx, cfg))
        .collect::<Result<Vec<_>>>()?;

    let mut forecast_h1_eval = Evaluator::new(num_classes);
    let mut track = BoxTrackAccum::default();
    let (mut seen_frame_some, mut seen_frame_none) = (false, false);
    let mut h1_pairs: Vec<(Image, Image)> = Vec::with_capacity(episodes.len());

    for ep in &episodes {
        entry.reset(&ep.ctx)?;
        for (h, (action, (gt_frame, gt_boxes))) in
            ep.actions.iter().zip(ep.step_frames.iter().zip(&ep.step_boxes)).enumerate()
        {
            let out = entry.step_rollout(action)?;
            validate_latency("step_rollout", out.step_ms)?;
            validate_frame_and_reward(out.frame.as_ref(), out.reward, resolution)
                .map_err(OmniBenchError::Entry)?;
            if out.frame.is_some() {
                seen_frame_some = true;
            } else {
                seen_frame_none = true;
            }
            if seen_frame_some && seen_frame_none {
                return Err(OmniBenchError::Entry(
                    "inconsistent frame output: step_rollout must emit Some(frame) or None consistently"
                        .into(),
                ));
            }
            let preds = sanitize_dets(&out.anticipated_detections, num_classes, resolution);
            let truths = frame_boxes_to_truths(gt_boxes, resolution);
            if h == 0 {
                forecast_h1_eval.add_image(&preds, &truths);
                if let Some(pred_frame) = out.frame {
                    h1_pairs.push((pred_frame, gt_frame.clone()));
                }
            }
            track.add_frame(&preds, &truths);
        }
    }

    let (psnr_1, ssim_1) = if seen_frame_some && !h1_pairs.is_empty() {
        let per_ep: Vec<(f64, f64)> = h1_pairs
            .par_iter()
            .map(|(pred_frame, gt_frame)| {
                let s_mse = mse(pred_frame, gt_frame).map_err(|e| OmniBenchError::Env(e.to_string()))?;
                let s_psnr =
                    finite_psnr(pred_frame, gt_frame).map_err(|e| OmniBenchError::Env(e.to_string()))?;
                let s_ssim = if s_mse == 0.0 {
                    1.0
                } else {
                    ssim(pred_frame, gt_frame).map_err(|e| OmniBenchError::Env(e.to_string()))?
                };
                Ok((s_psnr, s_ssim))
            })
            .collect::<Result<Vec<_>>>()?;
        let n = per_ep.len() as f64;
        let p_sum: f64 = per_ep.iter().map(|(p, _)| *p).sum();
        let s_sum: f64 = per_ep.iter().map(|(_, s)| *s).sum();
        (Some(clean_f64(p_sum / n)), clean_f64(s_sum / n))
    } else {
        (None, 0.0)
    };

    let mut clean_eval = Evaluator::new(num_classes);
    for ep in &episodes {
        let frames = ep
            .ctx
            .context_frames
            .iter()
            .zip(&ep.context_boxes)
            .chain(ep.step_frames.iter().zip(&ep.step_boxes));
        for (frame, boxes) in frames {
            let (dets, ms) = entry.detect_static(frame)?;
            validate_latency("detect_static", ms)?;
            clean_eval.add_image(
                &sanitize_dets(&dets, num_classes, resolution),
                &frame_boxes_to_truths(boxes, resolution),
            );
        }
    }

    let clean_rep = clean_eval.compute();
    let forecast_rep = forecast_h1_eval.compute();
    let (entity_iou_f1, entity_centroid_err) = track.finalize();

    Ok(OmniVenueMetrics {
        venue_name: venue.venue_name.clone(),
        clean_map50: clean_f64(clean_rep.map50 as f64),
        clean_map50_95: clean_f64(clean_rep.map50_95 as f64),
        forecast_h1_map50: clean_f64(forecast_rep.map50 as f64),
        psnr_1,
        ssim_1,
        entity_iou_f1,
        entity_centroid_err,
    })
}

fn mean_unseen_metrics(venues: &[OmniVenueMetrics]) -> OmniVenueMetrics {
    let n = venues.len().max(1) as f64;
    let avg = |f: fn(&OmniVenueMetrics) -> f64| clean_f64(venues.iter().map(f).sum::<f64>() / n);
    let avg_opt = |f: fn(&OmniVenueMetrics) -> Option<f64>| -> Option<f64> {
        let (sum, count) = venues.iter().filter_map(f).fold((0.0, 0u64), |(s, c), v| (s + v, c + 1));
        (count > 0).then(|| clean_f64(sum / count as f64))
    };
    OmniVenueMetrics {
        venue_name: "unseen_mean".into(),
        clean_map50: avg(|v| v.clean_map50),
        clean_map50_95: avg(|v| v.clean_map50_95),
        forecast_h1_map50: avg(|v| v.forecast_h1_map50),
        psnr_1: avg_opt(|v| v.psnr_1),
        ssim_1: avg(|v| v.ssim_1),
        entity_iou_f1: avg(|v| v.entity_iou_f1),
        entity_centroid_err: avg_opt(|v| v.entity_centroid_err),
    }
}

fn hash_venue_spec(h: &mut Digest128, v: &OmniVenueSpec) {
    use folo_data::world::ProceduralActionBinding;
    let s = &v.env_spec;
    h.write_str(&v.venue_name);
    h.write_str(&s.name);
    h.write_str(&s.description);
    h.write_u32s(&s.resolution);
    h.write_f32(s.fps);
    h.write_u32(s.max_steps);
    match &s.action_space {
        ActionSpace::Discrete { names } => {
            h.write_u8(0);
            h.write_u64(names.len() as u64);
            for name in names {
                h.write_str(name);
            }
        }
        ActionSpace::Continuous { dim, low, high, names } => {
            h.write_u8(1);
            h.write_u64(*dim as u64);
            for &x in low {
                h.write_f32(x);
            }
            for &x in high {
                h.write_f32(x);
            }
            h.write_u64(names.len() as u64);
            for name in names {
                h.write_str(name);
            }
        }
    }
    h.write_u64(s.action_bindings.len() as u64);
    for b in &s.action_bindings {
        match *b {
            ProceduralActionBinding::Noop => h.write_u8(0),
            ProceduralActionBinding::Move { dx, dy } => {
                h.write_u8(1);
                h.write_f32(dx);
                h.write_f32(dy);
            }
            ProceduralActionBinding::Thrust { accel } => {
                h.write_u8(2);
                h.write_f32(accel);
            }
            ProceduralActionBinding::Turn { radians } => {
                h.write_u8(3);
                h.write_f32(radians);
            }
            ProceduralActionBinding::Dash { speed_mult } => {
                h.write_u8(4);
                h.write_f32(speed_mult);
            }
            ProceduralActionBinding::Fire { speed } => {
                h.write_u8(5);
                h.write_f32(speed);
            }
        }
    }
    h.write_u8(s.continuous_mode as u8);
    h.write_u8(s.theme.style as u8);
    for rgb in [s.theme.background, s.theme.accent, s.theme.wall_color] {
        for c in rgb {
            h.write_u8(c);
        }
    }
    h.write_str(&s.player.class_name);
    h.write_u8(s.player.shape as u8);
    for c in s.player.color {
        h.write_u8(c);
    }
    h.write_f32(s.player.radius);
    h.write_f32(s.player.speed);
    h.write_f32(s.player.start_pos[0]);
    h.write_f32(s.player.start_pos[1]);
    h.write_u32(s.player.hp);
    h.write_u64(s.walls.len() as u64);
    for w in &s.walls {
        for f in [w.x, w.y, w.w, w.h] {
            h.write_f32(f);
        }
        h.write_u8(u8::from(w.solid));
        h.write_u8(u8::from(w.deadly));
    }
    let classes = s.class_names();
    h.write_u64(classes.len() as u64);
    for c in &classes {
        h.write_str(c);
    }
    h.write_u64(s.entities.len() as u64);
    for e in &s.entities {
        h.write_str(&e.class_name);
        h.write_u8(e.role as u8);
        h.write_u8(e.shape as u8);
        for c in e.color {
            h.write_u8(c);
        }
        h.write_f32(e.radius);
        h.write_u32(e.count);
        h.write_u8(u8::from(e.respawn));
        h.write_u8(e.motion as u8);
        h.write_f32(e.speed);
        h.write_u8(e.spawn_region as u8);
    }
    let r = &s.rules;
    h.write_f32(r.step_reward);
    h.write_u8(u8::from(r.approach_class.is_some()));
    if let Some(ref c) = r.approach_class {
        h.write_str(c);
    }
    h.write_f32(r.approach_weight);
    h.write_u8(u8::from(r.avoid_class.is_some()));
    if let Some(ref c) = r.avoid_class {
        h.write_str(c);
    }
    h.write_f32(r.avoid_min_dist);
    h.write_f32(r.avoid_penalty);
    h.write_u8(u8::from(r.align_class.is_some()));
    if let Some(ref c) = r.align_class {
        h.write_str(c);
    }
    h.write_u8(u8::from(r.align_axis.is_some()));
    if let Some(ref c) = r.align_axis {
        h.write_str(c);
    }
    h.write_f32(r.align_weight);
    h.write_u64(r.contacts.len() as u64);
    for ct in &r.contacts {
        h.write_str(&ct.with_class);
        h.write_f32(ct.reward);
        h.write_u8(ct.effect as u8);
    }
    h.write_u8(u8::from(r.goal_score.is_some()));
    if let Some(g) = r.goal_score {
        h.write_f32(g);
    }
    h.write_f32(v.lighting.exposure_gain);
    h.write_f32(v.lighting.color_temp);
    match v.camera {
        CameraShift::None => h.write_u8(0),
        CameraShift::ZoomCrop { zoom } => {
            h.write_u8(1);
            h.write_f32(zoom);
        }
        CameraShift::Aspect16x9 => h.write_u8(2),
    }
}

fn hash_venue_metrics(h: &mut Digest128, m: &OmniVenueMetrics) {
    h.write_str(&m.venue_name);
    h.write_f64s(&[m.clean_map50, m.clean_map50_95, m.forecast_h1_map50]);
    h.write_opt_f64(m.psnr_1);
    h.write_f64s(&[m.ssim_1, m.entity_iou_f1]);
    h.write_opt_f64(m.entity_centroid_err);
}

fn compute_generalization_fingerprint(
    cfg: &OmniGeneralizationConfig,
    report: &OmniGeneralizationReport,
) -> String {
    let mut h = Digest128::new(0x0A1B_6E4E_5A11_0001);
    h.write_u32(report.engine_version);
    h.write_u64s(&[cfg.episodes_per_venue as u64, cfg.context_len as u64, cfg.horizon as u64, cfg.seed]);
    hash_venue_spec(&mut h, &cfg.in_domain);
    h.write_u64(cfg.unseen_venues.len() as u64);
    for v in &cfg.unseen_venues {
        hash_venue_spec(&mut h, v);
    }
    h.write_str(&report.entry_name);
    hash_venue_metrics(&mut h, &report.in_domain);
    h.write_u64(report.unseen_venues.len() as u64);
    for m in &report.unseen_venues {
        hash_venue_metrics(&mut h, m);
    }
    hash_venue_metrics(&mut h, &report.unseen_mean);
    h.write_f64(report.generalization_gap_map50);
    h.write_opt_f64(report.generalization_gap_psnr);
    h.finish_hex()
}

/// Evaluates `entry` zero-shot across the in-domain venue and every unseen venue in `cfg`,
/// returning a deterministic, finite-validated, 128-bit fingerprinted [`OmniGeneralizationReport`].
pub fn evaluate_omni_generalization<E: OmniEntry + ?Sized>(
    cfg: &OmniGeneralizationConfig,
    entry: &mut E,
) -> Result<OmniGeneralizationReport> {
    cfg.validate()?;
    let num_classes = cfg.in_domain.env_spec.class_names().len();
    let in_domain = evaluate_venue(&cfg.in_domain, cfg, num_classes, entry)?;
    let mut unseen_venues = Vec::with_capacity(cfg.unseen_venues.len());
    for venue in &cfg.unseen_venues {
        unseen_venues.push(evaluate_venue(venue, cfg, num_classes, entry)?);
    }
    let unseen_mean = mean_unseen_metrics(&unseen_venues);
    let generalization_gap_map50 = clean_f64(in_domain.clean_map50 - unseen_mean.clean_map50);
    let generalization_gap_psnr =
        in_domain.psnr_1.zip(unseen_mean.psnr_1).map(|(in_p, un_p)| clean_f64(in_p - un_p));

    let mut report = OmniGeneralizationReport {
        entry_name: entry.name().to_string(),
        engine_version: OMNI_GENERALIZATION_ENGINE_VERSION,
        fingerprint: String::new(),
        in_domain,
        unseen_venues,
        unseen_mean,
        generalization_gap_map50,
        generalization_gap_psnr,
    };
    report.fingerprint = compute_generalization_fingerprint(cfg, &report);
    report.check_finite()?;
    Ok(report)
}
