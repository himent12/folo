//! Detector-driven pseudo-labeling pipeline for bootstrapping `Joint` FOLO-Omni training on
//! unlabeled real-world video/frame datasets (`<split>_boxes.json` sidecars).
//!
//! Runs a pretrained standalone `folo-vision` detector ([`PseudoLabelTeacher::Vision`]) or a
//! pixel-space [`FoloOmniModel`] ([`PseudoLabelTeacher::Omni`]) under [`folo_core::no_grad`] over
//! every non-empty split of an opened world dataset, converts detections into clamped normalized
//! [`FrameBox`] annotations, optionally rejects single-frame false-positive flicker via
//! adjacent-frame temporal IoU consistency filtering, and atomically writes `<split>_boxes.json`
//! via [`save_world_boxes`].

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use folo_core::{Device, no_grad};
use folo_data::Image;
use folo_data::world::{
    FrameBox, ResizeMode, WorldBoxSidecar, WorldDataset, WorldSplitDataset, open_world, resize_frame,
    save_world_boxes,
};
use folo_nn::Module;
use folo_vision::model::Detector;
use folo_vision::model::v2::DEFAULT_IOU_FUSION_ALPHA;
use folo_vision::nms::{Detection, NmsConfig};
use folo_vision::predict::{PredictConfig, Predictor};
use serde::{Deserialize, Serialize};

use crate::error::{OmniError, Result, check_ge1, check_prob_f32, ensure_omni};
use crate::model::FoloOmniModel;

/// Configuration for [`pseudo_label_world_dataset`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct PseudoLabelConfig {
    /// Minimum detection confidence score in `[0.0, 1.0]` (default `0.35`).
    pub conf_threshold: f32,
    /// NMS IoU threshold in `[0.0, 1.0]` (default `0.55`).
    pub iou_threshold: f32,
    /// Maximum detections kept per frame (`>= 1`, default `64`).
    pub max_boxes_per_frame: usize,
    /// Minimum normalized box area `w * h` in `[0.0, 1.0]` (default `0.0`).
    pub min_box_area_frac: f32,
    /// Optional adjacent-frame same-class temporal IoU confirmation threshold in `[0.0, 1.0]`.
    ///
    /// When `> 0.0`, a box at frame `t` is retained only if at least one neighbor frame in
    /// `[t - temporal_window, t + temporal_window]` (excluding `t`) contains a same-class box
    /// with `IoU >= temporal_iou_confirm`. Single-frame false-positive flicker is dropped.
    /// Default `0.0` (disabled).
    pub temporal_iou_confirm: f32,
    /// Half-window radius in frames (`>= 1`, default `1`) used when `temporal_iou_confirm > 0.0`.
    pub temporal_window: usize,
    /// Compute device on which the teacher runs inference (default `Device::Cpu`).
    #[serde(skip)]
    pub device: Device,
}

impl Default for PseudoLabelConfig {
    fn default() -> Self {
        Self {
            conf_threshold: 0.35,
            iou_threshold: 0.55,
            max_boxes_per_frame: 64,
            min_box_area_frac: 0.0,
            temporal_iou_confirm: 0.0,
            temporal_window: 1,
            device: Device::Cpu,
        }
    }
}

impl PseudoLabelConfig {
    /// Validate every threshold and window bound.
    pub fn validate(&self) -> Result<()> {
        const C: &str = "PseudoLabelConfig";
        check_prob_f32(C, "conf_threshold", self.conf_threshold)?;
        check_prob_f32(C, "iou_threshold", self.iou_threshold)?;
        check_prob_f32(C, "min_box_area_frac", self.min_box_area_frac)?;
        check_prob_f32(C, "temporal_iou_confirm", self.temporal_iou_confirm)?;
        check_ge1(C, "max_boxes_per_frame", self.max_boxes_per_frame)?;
        if self.temporal_iou_confirm > 0.0 {
            check_ge1(C, "temporal_window", self.temporal_window)?;
        }
        Ok(())
    }
}

/// Teacher model used by [`pseudo_label_world_dataset`] to generate `<split>_boxes.json`.
pub enum PseudoLabelTeacher {
    /// Standalone `folo-vision` detector (`FoloModel` v1 or `FoloV2Model` v2).
    Vision(Detector),
    /// Pixel-space [`FoloOmniModel`] teacher.
    Omni(Box<FoloOmniModel>),
}

/// Summary returned by [`pseudo_label_world_dataset`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PseudoLabelReport {
    /// Dataset root directory where `<split>_boxes.json` sidecars were written.
    pub dataset_root: PathBuf,
    /// Ordered class names written into each sidecar.
    pub classes: Vec<String>,
    /// Names of non-empty splits for which `<split>_boxes.json` was written (e.g. `["train", "val"]`).
    pub splits_written: Vec<String>,
    /// Total episodes processed across all written splits.
    pub episodes_processed: usize,
    /// Total frames run through the teacher model.
    pub frames_processed: usize,
    /// Total detections converted into normalized boxes before temporal consistency filtering.
    pub raw_boxes: usize,
    /// Total boxes retained and written after optional temporal consistency filtering.
    pub kept_boxes: usize,
    /// Total detections dropped by temporal IoU consistency filtering (`raw_boxes - kept_boxes`).
    pub temporal_filtered_boxes: usize,
}

/// Axis-aligned Intersection-over-Union between two normalized [`FrameBox`]es in `[0.0, 1.0]`.
///
/// Returns `0.0` if either box has non-finite coordinates or non-positive width/height.
pub fn frame_box_iou(a: &FrameBox, b: &FrameBox) -> f32 {
    if ![a.cx, a.cy, a.w, a.h, b.cx, b.cy, b.w, b.h].into_iter().all(f32::is_finite)
        || a.w <= 0.0
        || a.h <= 0.0
        || b.w <= 0.0
        || b.h <= 0.0
    {
        return 0.0;
    }
    let (ax0, ax1) = (a.cx - a.w * 0.5, a.cx + a.w * 0.5);
    let (ay0, ay1) = (a.cy - a.h * 0.5, a.cy + a.h * 0.5);
    let (bx0, bx1) = (b.cx - b.w * 0.5, b.cx + b.w * 0.5);
    let (by0, by1) = (b.cy - b.h * 0.5, b.cy + b.h * 0.5);
    let iw = (ax1.min(bx1) - ax0.max(bx0)).max(0.0);
    let ih = (ay1.min(by1) - ay0.max(by0)).max(0.0);
    let inter = iw * ih;
    let union = (a.w * a.h).max(0.0) + (b.w * b.h).max(0.0) - inter;
    if union > 0.0 && union.is_finite() { (inter / union).clamp(0.0, 1.0) } else { 0.0 }
}

/// Filters per-frame boxes across an episode by requiring at least one same-class box in a
/// neighbor frame within `±window` (excluding the same frame) with `IoU >= min_iou`.
///
/// Returns `(filtered_frames, dropped_count)`. When `!min_iou.is_finite() || min_iou <= 0.0`,
/// `window == 0`, or `frames.len() <= 1`, every input box is retained untouched.
pub fn filter_temporal_boxes(
    frames: &[Vec<FrameBox>],
    min_iou: f32,
    window: usize,
) -> (Vec<Vec<FrameBox>>, usize) {
    if !min_iou.is_finite() || min_iou <= 0.0 || window == 0 || frames.len() <= 1 {
        return (frames.to_vec(), 0);
    }
    let n = frames.len();
    let mut out = Vec::with_capacity(n);
    let mut dropped = 0usize;
    for (t, cur) in frames.iter().enumerate() {
        let lo = t.saturating_sub(window);
        let hi = t.saturating_add(window).min(n - 1);
        let mut kept = Vec::with_capacity(cur.len());
        for b in cur {
            let confirmed = (lo..=hi).filter(|&s| s != t).any(|s| {
                frames[s].iter().any(|nb| nb.class_id == b.class_id && frame_box_iou(b, nb) >= min_iou)
            });
            if confirmed {
                kept.push(*b);
            } else {
                dropped += 1;
            }
        }
        out.push(kept);
    }
    (out, dropped)
}

fn detections_to_frame_boxes(
    dets: &[Detection],
    width: u32,
    height: u32,
    num_classes: usize,
    cfg: &PseudoLabelConfig,
) -> Vec<FrameBox> {
    if width == 0 || height == 0 || num_classes == 0 {
        return Vec::new();
    }
    let (wf, hf) = (width as f32, height as f32);
    let mut out = Vec::with_capacity(dets.len().min(cfg.max_boxes_per_frame));
    for d in dets {
        if (d.class as usize) >= num_classes {
            continue;
        }
        let (x1, y1, x2, y2) = (d.bbox.x1, d.bbox.y1, d.bbox.x2, d.bbox.y2);
        if !(x1.is_finite() && y1.is_finite() && x2.is_finite() && y2.is_finite()) {
            continue;
        }
        let nx0 = (x1.clamp(0.0, wf) / wf).clamp(0.0, 1.0);
        let nx1 = (x2.clamp(0.0, wf) / wf).clamp(0.0, 1.0);
        let ny0 = (y1.clamp(0.0, hf) / hf).clamp(0.0, 1.0);
        let ny1 = (y2.clamp(0.0, hf) / hf).clamp(0.0, 1.0);
        let w = nx1 - nx0;
        let h = ny1 - ny0;
        if w <= 0.0 || h <= 0.0 || (w * h) < cfg.min_box_area_frac {
            continue;
        }
        out.push(FrameBox { class_id: d.class, cx: (nx0 + nx1) * 0.5, cy: (ny0 + ny1) * 0.5, w, h });
        if out.len() >= cfg.max_boxes_per_frame {
            break;
        }
    }
    out
}

enum PreparedTeacher {
    Vision { predictor: Predictor, num_classes: usize },
    Omni { model: Box<FoloOmniModel>, nms: NmsConfig, num_classes: usize },
}

fn validate_unique_classes(classes: &[String]) -> Result<()> {
    let mut seen = std::collections::HashSet::with_capacity(classes.len());
    for c in classes {
        ensure_omni!(
            seen.insert(c.as_str()),
            "pseudo_label_world_dataset: teacher declares duplicate class name `{c}`"
        );
    }
    Ok(())
}

impl PreparedTeacher {
    fn prepare(
        teacher: PseudoLabelTeacher,
        max_frame_side: u32,
        cfg: &PseudoLabelConfig,
    ) -> Result<(Self, Vec<String>)> {
        match teacher {
            PseudoLabelTeacher::Vision(mut det) => {
                let num_classes = det.num_classes();
                ensure_omni!(num_classes > 0, "pseudo_label_world_dataset: vision teacher has 0 classes");
                let classes: Vec<String> = if det.classes().len() == num_classes
                    && det.classes().iter().all(|c| !c.trim().is_empty())
                {
                    det.classes().to_vec()
                } else {
                    (0..num_classes).map(|i| format!("class{i}")).collect()
                };
                validate_unique_classes(&classes)?;
                if det.device() != cfg.device {
                    det.to_device(cfg.device)?;
                }
                let data_aligned = max_frame_side.max(32).div_ceil(32).saturating_mul(32).clamp(32, 8192);
                let model_imgsz = det.imgsz();
                let imgsz = if (32..=8192).contains(&model_imgsz) && model_imgsz.is_multiple_of(32) {
                    model_imgsz.min(data_aligned).max(32)
                } else {
                    data_aligned
                };
                let pcfg = PredictConfig {
                    imgsz,
                    conf: cfg.conf_threshold,
                    iou: cfg.iou_threshold,
                    max_det: cfg.max_boxes_per_frame,
                    ..PredictConfig::default()
                };
                let predictor = Predictor::from_detector(det, pcfg)?;
                Ok((Self::Vision { predictor, num_classes }, classes))
            }
            PseudoLabelTeacher::Omni(mut model) => {
                ensure_omni!(
                    !model.config().latent_space,
                    "pseudo_label_world_dataset: Omni teacher must be a pixel-space FoloOmniModel (latent_space = false)"
                );
                let num_classes = model.config().num_classes;
                ensure_omni!(num_classes > 0, "pseudo_label_world_dataset: Omni teacher has 0 classes");
                let classes: Vec<String> = if model.config().class_names.len() == num_classes
                    && model.config().class_names.iter().all(|c| !c.trim().is_empty())
                {
                    model.config().class_names.clone()
                } else {
                    (0..num_classes).map(|i| format!("class{i}")).collect()
                };
                validate_unique_classes(&classes)?;
                if model.device() != cfg.device {
                    model.to_device(cfg.device)?;
                }
                model.eval();
                let nms = NmsConfig {
                    conf: cfg.conf_threshold,
                    iou: cfg.iou_threshold,
                    max_det: cfg.max_boxes_per_frame,
                    ..NmsConfig::default()
                };
                Ok((Self::Omni { model, nms, num_classes }, classes))
            }
        }
    }

    fn label_frame(&self, img: &Image, cfg: &PseudoLabelConfig) -> Result<Vec<FrameBox>> {
        match self {
            Self::Vision { predictor, num_classes } => {
                let pred = predictor.predict(img)?;
                Ok(detections_to_frame_boxes(&pred.detections, img.width, img.height, *num_classes, cfg))
            }
            Self::Omni { model, nms, num_classes } => {
                let max_grid = model.config().max_grid_hw;
                let direct_ok = img.width >= 32
                    && img.height >= 32
                    && img.width.is_multiple_of(32)
                    && img.height.is_multiple_of(32)
                    && ((img.width.max(img.height) as usize) / 8) <= max_grid;
                if direct_ok {
                    let dets = model.detect_image(img, nms, DEFAULT_IOU_FUSION_ALPHA)?;
                    Ok(detections_to_frame_boxes(&dets, img.width, img.height, *num_classes, cfg))
                } else {
                    let target = [model.config().image_size[0] as u32, model.config().image_size[1] as u32];
                    let resized = resize_frame(img, target, ResizeMode::Stretch);
                    let dets = model.detect_image(&resized, nms, DEFAULT_IOU_FUSION_ALPHA)?;
                    Ok(detections_to_frame_boxes(&dets, target[0], target[1], *num_classes, cfg))
                }
            }
        }
    }
}

fn max_split_side(splits: &[(&str, &WorldSplitDataset)], fallback: [u32; 2]) -> u32 {
    let mut best = fallback[0].max(fallback[1]);
    for &(_, ds) in splits {
        for ep in 0..ds.len() {
            let [w, h] = ds.episode_resolution(ep);
            best = best.max(w).max(h);
        }
    }
    best
}

/// Runs a pretrained vision or omni detector over every non-empty split of a world dataset and
/// atomically writes `<split>_boxes.json` sidecars ready for [`super::OmniTrainer::new_world`] in
/// [`folo_api::OmniTrainMode::Joint`] mode.
pub fn pseudo_label_world_dataset(
    dataset_root: impl AsRef<Path>,
    teacher: PseudoLabelTeacher,
    cfg: &PseudoLabelConfig,
) -> Result<PseudoLabelReport> {
    cfg.validate()?;
    let loaded = open_world(dataset_root.as_ref())?;
    let splits: [(&str, &WorldSplitDataset); 3] =
        [("train", &loaded.train), ("val", &loaded.val), ("test", &loaded.test)];
    let total_eps: usize = splits.iter().map(|(_, ds)| ds.len()).sum();
    ensure_omni!(
        total_eps > 0,
        "pseudo_label_world_dataset: dataset `{}` has zero episodes across all splits",
        loaded.root.display()
    );

    let max_side = max_split_side(&splits, loaded.manifest.resolution);
    let (prepared, classes) = PreparedTeacher::prepare(teacher, max_side, cfg)?;

    let _ng = no_grad();
    let mut splits_written = Vec::new();
    let mut episodes_processed = 0usize;
    let mut frames_processed = 0usize;
    let mut raw_boxes = 0usize;
    let mut kept_boxes = 0usize;
    let mut temporal_filtered_boxes = 0usize;

    // Stage and validate EVERY non-empty split before publishing ANY `<split>_boxes.json` so a
    // late failure on `val`/`test` cannot leave `train_boxes.json` replaced with mismatched classes.
    let mut staged_splits: Vec<(&str, WorldBoxSidecar)> = Vec::new();
    for (split_name, ds) in splits {
        if ds.is_empty() {
            continue;
        }
        let mut episodes = BTreeMap::new();
        for ep in 0..ds.len() {
            let ep_id = ds.episode_id(ep).to_string();
            let n_frames = ds.episode_len(ep);
            let mut ep_raw = Vec::with_capacity(n_frames);
            for fi in 0..n_frames {
                let img = ds.get_frame(ep, fi)?;
                let boxes = prepared.label_frame(&img, cfg)?;
                raw_boxes += boxes.len();
                ep_raw.push(boxes);
                frames_processed += 1;
            }
            let (ep_kept, dropped) =
                filter_temporal_boxes(&ep_raw, cfg.temporal_iou_confirm, cfg.temporal_window);
            let ep_kept_count: usize = ep_kept.iter().map(Vec::len).sum();
            kept_boxes += ep_kept_count;
            temporal_filtered_boxes += dropped;
            if episodes.insert(ep_id.clone(), ep_kept).is_some() {
                return Err(OmniError::Invalid(format!(
                    "pseudo_label_world_dataset: duplicate episode_id `{ep_id}` in split `{split_name}`"
                )));
            }
            episodes_processed += 1;
        }
        let sidecar = WorldBoxSidecar { classes: classes.clone(), episodes };
        sidecar.validate()?;
        staged_splits.push((split_name, sidecar));
    }

    for (split_name, sidecar) in &staged_splits {
        save_world_boxes(&loaded.root, split_name, sidecar)?;
        splits_written.push((*split_name).to_string());
    }

    Ok(PseudoLabelReport {
        dataset_root: loaded.root,
        classes,
        splits_written,
        episodes_processed,
        frames_processed,
        raw_boxes,
        kept_boxes,
        temporal_filtered_boxes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fb(class_id: u32, cx: f32, cy: f32, w: f32, h: f32) -> FrameBox {
        FrameBox { class_id, cx, cy, w, h }
    }

    #[test]
    fn frame_box_iou_and_temporal_filter_handle_nan_inf_negative_and_huge_window() {
        let valid = fb(0, 0.5, 0.5, 0.2, 0.2);
        let nan_box = fb(0, f32::NAN, f32::NAN, 0.2, 0.2);
        let inf_box = fb(0, f32::INFINITY, 0.5, 0.2, 0.2);
        let neg_box = fb(0, 0.5, 0.5, -0.2, 0.2);
        let zero_box = fb(0, 0.5, 0.5, 0.0, 0.2);
        for bad in [nan_box, inf_box, neg_box, zero_box] {
            assert_eq!(frame_box_iou(&bad, &valid), 0.0);
            assert_eq!(frame_box_iou(&valid, &bad), 0.0);
            assert_eq!(frame_box_iou(&bad, &bad), 0.0);
        }
        assert!((frame_box_iou(&valid, &valid) - 1.0).abs() < 1e-6);

        // NaN box cannot falsely confirm a valid neighbor, and NaN min_iou retains frames untouched.
        let frames_nan = vec![vec![nan_box], vec![valid]];
        let (kept_strict, dropped_strict) = filter_temporal_boxes(&frames_nan, 0.5, 1);
        assert_eq!((kept_strict[0].len(), kept_strict[1].len(), dropped_strict), (0, 0, 2));
        let (kept_nan_thresh, dropped_nan_thresh) = filter_temporal_boxes(&frames_nan, f32::NAN, 1);
        assert_eq!((kept_nan_thresh[0].len(), kept_nan_thresh[1].len(), dropped_nan_thresh), (1, 1, 0));

        // `temporal_window = usize::MAX` must saturate cleanly (never panic or wrap) and exact
        // `IoU == min_iou` ties must pass.
        let frames_wide = vec![vec![valid], vec![], vec![], vec![valid]];
        let (kept_wide, dropped_wide) = filter_temporal_boxes(&frames_wide, 1.0, usize::MAX);
        assert_eq!((kept_wide[0].len(), kept_wide[3].len(), dropped_wide), (1, 1, 0));

        let empty: Vec<Vec<FrameBox>> = Vec::new();
        assert_eq!(filter_temporal_boxes(&empty, 0.5, 1), (Vec::new(), 0));
    }
}
