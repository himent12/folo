//! Deterministic multi-horizon occlusion persistence evaluator for [`FoloOmniModel`].
//!
//! Streams boxed episodes through [`TemporalDetectEngine`], occludes a target GT object for
//! `gap_frames` consecutive frames across configured horizons (e.g. `[4, 16, 50, 150, 300]`), and
//! measures:
//! - **In-occlusion recall**: detecting the occluded object at the end of the `gap_frames` window
//!   (IoU >= 0.5, matching class) via `PredictiveFusionGate`,
//! - **Reappearance recall**: detecting the target object on the immediate reappearance frame after
//!   the occlusion gap, and
//! - **Counterfactual slow-memory SNR**:
//!   `||h_with_obj - h_without_obj||_2 / (||h_0||_2 + 1e-8)`, comparing `SpatialMemoryCell` states
//!   between a branch that saw the visible cue and a counterfactual branch where the target object
//!   was occluded from frame 0.

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad};
use folo_data::Image;
use folo_data::world::{Action, ActionSpace, EpisodeTransitions, FrameBox, WorldDataset};
use folo_nn::Module;
use folo_vision::boxes::{IouKind, Xyxy, iou};
use folo_vision::model::v2::DEFAULT_IOU_FUSION_ALPHA;
use folo_vision::nms::{Detection, NmsConfig};
use serde::{Deserialize, Serialize};

use super::fit_frame;
use crate::engine::TemporalDetectEngine;
use crate::error::{OmniError, Result, ensure_omni};
use crate::model::FoloOmniModel;
use crate::objective::frame_box_to_occlusion_rect;
use crate::train::config::validate_dataset_action_compat;

/// Configuration for [`evaluate_occlusion_persistence`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct OcclusionPersistenceConfig {
    /// Occlusion gap lengths (in consecutive frames) to evaluate (e.g. `[4, 16, 50, 150, 300]`).
    pub horizons: Vec<usize>,
    /// Maximum number of boxed episodes evaluated per horizon (`>= 1`).
    pub episodes: usize,
    /// Master deterministic RNG seed.
    pub seed: u64,
    /// NMS post-processing config passed to [`TemporalDetectEngine`].
    pub nms: NmsConfig,
}

impl Default for OcclusionPersistenceConfig {
    fn default() -> Self {
        Self { horizons: vec![4, 16, 50, 150, 300], episodes: 4, seed: 0, nms: NmsConfig::val() }
    }
}

impl OcclusionPersistenceConfig {
    /// Validate horizon list, episode count, and NMS settings.
    pub fn validate(&self) -> Result<()> {
        const C: &str = "OcclusionPersistenceConfig";
        ensure_omni!(!self.horizons.is_empty(), "{C}: horizons must be non-empty");
        for (i, &h) in self.horizons.iter().enumerate() {
            ensure_omni!(h >= 1, "{C}: horizons[{i}] must be >= 1, got {h}");
        }
        ensure_omni!(self.episodes >= 1, "{C}: episodes must be >= 1, got 0");
        ensure_omni!(
            self.nms.conf.is_finite() && (0.0..=1.0).contains(&self.nms.conf),
            "{C}: nms.conf must be finite and in [0.0, 1.0], got {}",
            self.nms.conf
        );
        ensure_omni!(
            self.nms.iou.is_finite() && (0.0..=1.0).contains(&self.nms.iou),
            "{C}: nms.iou must be finite and in [0.0, 1.0], got {}",
            self.nms.iou
        );
        Ok(())
    }
}

/// Per-horizon occlusion persistence metrics emitted by [`evaluate_occlusion_persistence`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OcclusionHorizonScore {
    /// Number of consecutive occluded frames evaluated.
    pub gap_frames: usize,
    /// Mean recall (`[0.0, 1.0]`) of detecting the target object (IoU >= 0.5, matching class) on
    /// the final frame of the `gap_frames` occlusion window.
    pub in_occlusion_recall: f64,
    /// Mean recall (`[0.0, 1.0]`) of detecting the target object (IoU >= 0.5, matching class) on
    /// the immediate reappearance frame after the occlusion window.
    pub reappearance_recall: f64,
    /// Mean counterfactual slow-memory signal-to-noise ratio after `gap_frames` occluded steps:
    /// `||h_with_obj - h_without_obj||_2 / (||h_0||_2 + 1e-8)` (`0.0` when `memory_channels == 0`).
    pub memory_snr: f64,
}

/// Multi-horizon occlusion persistence report returned by [`evaluate_occlusion_persistence`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OcclusionPersistenceReport {
    /// Number of boxed episodes actually evaluated.
    pub episodes_evaluated: usize,
    /// Per-horizon scores ordered identically to [`OcclusionPersistenceConfig::horizons`].
    pub horizons: Vec<OcclusionHorizonScore>,
}

fn mask_image_rect(img: &Image, rect: [usize; 4]) -> Image {
    let w = img.width as usize;
    let h = img.height as usize;
    let (x0, y0, x1, y1) = (rect[0].min(w), rect[1].min(h), rect[2].min(w), rect[3].min(h));
    let mut data = img.data.clone();
    for py in y0..y1 {
        let row_start = (py * w + x0) * 3;
        let row_end = (py * w + x1) * 3;
        data[row_start..row_end].fill(0u8);
    }
    Image { width: img.width, height: img.height, data }
}

fn box_to_xyxy(fb: &FrameBox, w: u32, h: u32) -> Xyxy {
    let (fw, fh) = (w as f32, h as f32);
    Xyxy::new(
        ((fb.cx - fb.w * 0.5) * fw).clamp(0.0, fw),
        ((fb.cy - fb.h * 0.5) * fh).clamp(0.0, fh),
        ((fb.cx + fb.w * 0.5) * fw).clamp(0.0, fw),
        ((fb.cy + fb.h * 0.5) * fh).clamp(0.0, fh),
    )
}

fn is_valid_target_box(fb: &FrameBox, h: usize, w: usize, num_classes: usize) -> bool {
    (fb.class_id as usize) < num_classes && frame_box_to_occlusion_rect(fb, h, w, 2.0).is_some()
}

fn track_box_on_frame(
    prev: &FrameBox,
    frame_boxes: &[FrameBox],
    h: usize,
    w: usize,
    num_classes: usize,
) -> Option<FrameBox> {
    frame_boxes
        .iter()
        .filter(|fb| fb.class_id == prev.class_id && is_valid_target_box(fb, h, w, num_classes))
        .min_by(|a, b| {
            let da = (a.cx - prev.cx).powi(2) + (a.cy - prev.cy).powi(2);
            let db = (b.cx - prev.cx).powi(2) + (b.cy - prev.cy).powi(2);
            da.total_cmp(&db)
        })
        .copied()
}

fn extract_action(space: &ActionSpace, trans: &EpisodeTransitions, step: usize) -> Option<Action> {
    match space {
        ActionSpace::Discrete { .. } => trans.actions_discrete.get(step).copied().map(Action::Discrete),
        ActionSpace::Continuous { dim, .. } => {
            let start = step.checked_mul(*dim)?;
            let end = start.checked_add(*dim)?;
            if end <= trans.actions_continuous.len() {
                Some(Action::Continuous(trans.actions_continuous[start..end].to_vec()))
            } else {
                None
            }
        }
    }
}

fn matched_target(dets: &[Detection], gt_class: u32, gt_xyxy: &Xyxy) -> bool {
    dets.iter().any(|d| d.class == gt_class && iou(&d.bbox, gt_xyxy, IouKind::Iou) >= 0.5)
}

fn tensor_to_cpu_f32(t: &Tensor) -> Result<Vec<f32>> {
    let f32_t = if t.dtype() == DType::F32 { t.clone() } else { t.to_dtype(DType::F32)? };
    let cpu = if f32_t.device().is_cpu() { f32_t } else { f32_t.to_device(Device::Cpu)? };
    Ok(cpu.to_vec::<f32>()?)
}

fn l2_norm_f64(vals: &[f32]) -> f64 {
    vals.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>().sqrt()
}

fn diff_l2_norm_f64(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(&x, &y)| {
            let d = (x as f64) - (y as f64);
            d * d
        })
        .sum::<f64>()
        .sqrt()
}

struct GapFrameStep {
    occ_img: Image,
    action: Option<Action>,
    gt_xyxy: Xyxy,
    gt_class: u32,
    reappear_img: Image,
    reappear_action: Option<Action>,
    reappear_gt_xyxy: Xyxy,
    reappear_gt_class: u32,
}

/// Evaluate multi-horizon object persistence under sustained occlusion on pixel-space
/// [`FoloOmniModel`] using [`TemporalDetectEngine`].
///
/// For each boxed episode (up to `cfg.episodes`):
/// 1. Streams visible prefix frames up to a cue frame containing a chosen GT object.
/// 2. Occludes the target object rectangle for `gap_frames` consecutive frames (continuing with
///    real occluded frames when available, or holding the final occluded background frame when
///    `gap_frames` exceeds remaining episode length).
/// 3. At every requested horizon in `cfg.horizons`, measures:
///    - `in_occlusion_recall`: whether `TemporalDetectEngine` detects the occluded object
///      (`IoU >= 0.5`, matching class) at the end of the occlusion window,
///    - `reappearance_recall`: whether `TemporalDetectEngine` detects the target object on the
///      immediate unoccluded reappearance frame (probed via O(1) state snapshot/restore so a single
///      stream covers all horizons), and
///    - `memory_snr`: counterfactual slow-memory signal-to-noise ratio
///      `||h_with_obj - h_without_obj||_2 / (||h_0||_2 + 1e-8)` comparing against an identical
///      counterfactual stream where the target object was occluded from frame 0.
pub fn evaluate_occlusion_persistence(
    model: &FoloOmniModel,
    episodes: &dyn WorldDataset,
    cfg: &OcclusionPersistenceConfig,
) -> Result<OcclusionPersistenceReport> {
    cfg.validate()?;
    let mcfg = model.config();
    ensure_omni!(
        !mcfg.latent_space && mcfg.latent_channels == 3,
        "evaluate_occlusion_persistence requires a pixel-space 3-channel RGB FoloOmniModel (got latent_space={}, latent_channels={})",
        mcfg.latent_space,
        mcfg.latent_channels
    );
    validate_dataset_action_compat(&mcfg.action, episodes.action_space())?;

    let sidecar = episodes.load_boxes()?.ok_or_else(|| {
        OmniError::Invalid(
            "evaluate_occlusion_persistence requires a bounding-box sidecar (`*_boxes.json`) on the dataset"
                .into(),
        )
    })?;
    sidecar.validate()?;

    let [target_w_u, target_h_u] = [mcfg.image_size[0] as u32, mcfg.image_size[1] as u32];
    let (target_w, target_h) = (target_w_u as usize, target_h_u as usize);
    let num_classes = mcfg.num_classes;

    // Collect unique sorted horizons so we stream `max_gap` frames ONCE per branch per episode.
    let mut unique_horizons: Vec<usize> = cfg.horizons.clone();
    unique_horizons.sort_unstable();
    unique_horizons.dedup();
    let max_gap = *unique_horizons.last().expect("validated non-empty");

    let eval_model = model.clone_weights()?;
    eval_model.eval();
    let iou_alpha = if mcfg.iou_head { DEFAULT_IOU_FUSION_ALPHA } else { 0.0 };
    let mut engine = TemporalDetectEngine::new(eval_model, cfg.nms.clone(), iou_alpha)?;
    engine.set_plans_enabled(false);
    let has_memory = mcfg.memory_channels > 0;

    let mut sum_in_occ = vec![0.0f64; unique_horizons.len()];
    let mut sum_reappear = vec![0.0f64; unique_horizons.len()];
    let mut sum_snr = vec![0.0f64; unique_horizons.len()];
    let mut episodes_evaluated = 0usize;

    let _ng = no_grad();
    for ep in 0..episodes.len() {
        if episodes_evaluated >= cfg.episodes {
            break;
        }
        let ep_id = episodes.episode_id(ep);
        let Some(ep_boxes) = sidecar.episodes.get(ep_id) else {
            continue;
        };
        let ep_len = episodes.episode_len(ep);
        ensure_omni!(
            ep_boxes.len() == ep_len,
            "evaluate_occlusion_persistence: box sidecar for episode {ep_id:?} has {} frames, expected {ep_len}",
            ep_boxes.len()
        );
        if ep_len == 0 {
            continue;
        }
        let Some(cue_fi) = (0..ep_len).find(|&fi| {
            ep_boxes[fi].iter().any(|fb| is_valid_target_box(fb, target_h, target_w, num_classes))
        }) else {
            continue;
        };

        let mut ep_rng = Rng::seed(folo_data::mix_seed(&[cfg.seed, ep as u64, 0x0CC1_E7A1]));
        let valid_cue_boxes: Vec<FrameBox> = ep_boxes[cue_fi]
            .iter()
            .copied()
            .filter(|fb| is_valid_target_box(fb, target_h, target_w, num_classes))
            .collect();
        let target_box = valid_cue_boxes[(ep_rng.next_u64() as usize) % valid_cue_boxes.len()];
        let cue_rect = frame_box_to_occlusion_rect(&target_box, target_h, target_w, 2.0).expect("validated");

        let trans = episodes.get_transitions(ep)?;
        let action_space = episodes.action_space();

        // Decode & resize only the needed real episode frames `[0..min(ep_len, cue_fi + max_gap + 2)]`.
        let max_real_frames = ep_len.min(cue_fi + max_gap + 2);
        let mut real_frames: Vec<Image> = Vec::with_capacity(max_real_frames);
        for fi in 0..max_real_frames {
            real_frames.push(fit_frame(episodes.get_frame(ep, fi)?, [target_w_u, target_h_u]));
        }
        let cue_img = real_frames[cue_fi].clone();
        let cue_xyxy = box_to_xyxy(&target_box, target_w_u, target_h_u);
        let target_cls = target_box.class_id;

        // Precompute per-real-gap-step occluded frames and held tail frame so both branches see
        // identical occluded inputs without cloning `max_gap` full images into RAM.
        let mut cur_tracked = target_box;
        let mut cur_rect = cue_rect;
        let real_gap_len = max_real_frames.saturating_sub(cue_fi + 1).min(max_gap);
        let mut real_gap_steps: Vec<GapFrameStep> = Vec::with_capacity(real_gap_len);
        for step in 1..=real_gap_len {
            let fi = cue_fi + step;
            if let Some(next_box) =
                track_box_on_frame(&cur_tracked, &ep_boxes[fi], target_h, target_w, num_classes)
            {
                cur_tracked = next_box;
                cur_rect =
                    frame_box_to_occlusion_rect(&cur_tracked, target_h, target_w, 2.0).unwrap_or(cur_rect);
            }
            let occ_img = mask_image_rect(&real_frames[fi], cur_rect);
            let action = extract_action(action_space, &trans, fi - 1);
            let gt_xyxy = box_to_xyxy(&cur_tracked, target_w_u, target_h_u);

            let (reappear_img, reappear_action, reappear_gt_xyxy, reappear_gt_class) = if fi + 1
                < max_real_frames
                && let Some(re_box) =
                    track_box_on_frame(&cur_tracked, &ep_boxes[fi + 1], target_h, target_w, num_classes)
            {
                (
                    real_frames[fi + 1].clone(),
                    extract_action(action_space, &trans, fi),
                    box_to_xyxy(&re_box, target_w_u, target_h_u),
                    re_box.class_id,
                )
            } else {
                (cue_img.clone(), None, cue_xyxy, target_cls)
            };

            real_gap_steps.push(GapFrameStep {
                occ_img,
                action,
                gt_xyxy,
                gt_class: cur_tracked.class_id,
                reappear_img,
                reappear_action,
                reappear_gt_xyxy,
                reappear_gt_class,
            });
        }
        let tail_occ_img =
            real_gap_steps.last().map_or_else(|| mask_image_rect(&cue_img, cue_rect), |s| s.occ_img.clone());
        let tail_gt_xyxy = real_gap_steps.last().map_or(cue_xyxy, |s| s.gt_xyxy);
        let tail_gt_cls = real_gap_steps.last().map_or(target_cls, |s| s.gt_class);

        // --- Branch A (`with_obj`): clean visible cue prefix -> occluded gap -> reappearance probes ---
        engine.set_use_predictive_fusion(true);
        engine.set_emit_anticipated(true);
        engine.set_emit_reward_done(false);
        let stream_seed = folo_data::mix_seed(&[cfg.seed, ep as u64, 0x57A1_E001]);
        engine.reset(&real_frames[0], stream_seed)?;
        for (fi, frame) in real_frames.iter().enumerate().take(cue_fi + 1).skip(1) {
            let act = extract_action(action_space, &trans, fi - 1);
            engine.detect_next(frame, act.as_ref())?;
        }

        let mut h_0_norm = 0.0f64;
        let mut h_with_by_horizon: Vec<Option<Vec<f32>>> = vec![None; unique_horizons.len()];
        let mut h_cursor = 0usize;

        for step in 1..=max_gap {
            let (occ_ref, act_ref, gt_xyxy, gt_cls, re_img, re_act, re_xyxy, re_cls) =
                if let Some(rs) = real_gap_steps.get(step - 1) {
                    (
                        &rs.occ_img,
                        rs.action.as_ref(),
                        rs.gt_xyxy,
                        rs.gt_class,
                        &rs.reappear_img,
                        rs.reappear_action.as_ref(),
                        rs.reappear_gt_xyxy,
                        rs.reappear_gt_class,
                    )
                } else {
                    (&tail_occ_img, None, tail_gt_xyxy, tail_gt_cls, &cue_img, None, cue_xyxy, target_cls)
                };

            let out = engine.detect_next(occ_ref, act_ref)?;
            if step == 1
                && has_memory
                && let Some(m) = engine.latest_memory()
            {
                h_0_norm = l2_norm_f64(&tensor_to_cpu_f32(m)?);
            }

            if h_cursor < unique_horizons.len() && unique_horizons[h_cursor] == step {
                if matched_target(&out.detections, gt_cls, &gt_xyxy) {
                    sum_in_occ[h_cursor] += 1.0;
                }
                if has_memory && let Some(m) = engine.latest_memory() {
                    h_with_by_horizon[h_cursor] = Some(tensor_to_cpu_f32(m)?);
                }
                let snap = engine.snapshot_state();
                let re_out = engine.detect_next(re_img, re_act)?;
                if matched_target(&re_out.detections, re_cls, &re_xyxy) {
                    sum_reappear[h_cursor] += 1.0;
                }
                engine.restore_snapshot(snap)?;
                h_cursor += 1;
            }
        }

        // --- Branch B (`without_obj` counterfactual): target occluded from frame 0 ---
        if has_memory {
            engine.set_use_predictive_fusion(false);
            engine.set_emit_anticipated(false);
            engine.set_emit_reward_done(false);
            let masked_0 = mask_image_rect(&real_frames[0], cue_rect);
            engine.reset(&masked_0, stream_seed)?;
            for (fi, frame) in real_frames.iter().enumerate().take(cue_fi + 1).skip(1) {
                let act = extract_action(action_space, &trans, fi - 1);
                let masked_fi = mask_image_rect(frame, cue_rect);
                engine.detect_next(&masked_fi, act.as_ref())?;
            }
            let mut b_cursor = 0usize;
            for step in 1..=max_gap {
                let (occ_ref, act_ref) = if let Some(rs) = real_gap_steps.get(step - 1) {
                    (&rs.occ_img, rs.action.as_ref())
                } else {
                    (&tail_occ_img, None)
                };
                let _ = engine.detect_next(occ_ref, act_ref)?;
                if b_cursor < unique_horizons.len() && unique_horizons[b_cursor] == step {
                    if let (Some(hw), Some(m_wo)) = (&h_with_by_horizon[b_cursor], engine.latest_memory()) {
                        let h_wo = tensor_to_cpu_f32(m_wo)?;
                        let snr = diff_l2_norm_f64(hw, &h_wo) / (h_0_norm + 1e-8);
                        sum_snr[b_cursor] += snr;
                    }
                    b_cursor += 1;
                }
            }
        }

        episodes_evaluated += 1;
    }

    ensure_omni!(
        episodes_evaluated > 0,
        "evaluate_occlusion_persistence: dataset had zero episodes containing a valid GT object box"
    );

    let inv_ep = 1.0 / (episodes_evaluated as f64);
    let horizons = cfg
        .horizons
        .iter()
        .map(|&gap_frames| {
            let idx = unique_horizons.binary_search(&gap_frames).expect("present");
            OcclusionHorizonScore {
                gap_frames,
                in_occlusion_recall: sum_in_occ[idx] * inv_ep,
                reappearance_recall: sum_reappear[idx] * inv_ep,
                memory_snr: sum_snr[idx] * inv_ep,
            }
        })
        .collect();

    Ok(OcclusionPersistenceReport { episodes_evaluated, horizons })
}
