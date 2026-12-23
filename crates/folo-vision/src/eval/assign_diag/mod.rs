//! Task-aligned assignment, geometry-ceiling, IoU-target, and pre-NMS score diagnostics
//! ([`AssignDiagAccumulator`], [`AssignDiagConfig`], [`AssignDiagReport`]).
//!
//! Designed to pinpoint why small/sub-stride targets fail during training or inference by separating:
//! 1. **Anchor & DFL geometry ceilings** (`gt_without_inside_anchor`, `nearest_anchor_dist_px`,
//!    [`dfl_ceiling_iou`]),
//! 2. **Positive-assignment starvation & conflict stealing** (`gt_zero_candidates`,
//!    `gt_conflict_stolen`, `gt_stal_rescued`, `gt_starved`, `positives_per_gt`, `positives_by_stride`,
//!    `target_score_sum`),
//! 3. **Localization & soft-target supervision quality** on assigned positives (`pos_plain_iou`,
//!    `pos_nwd`, `pos_tal_u`, `pos_soft_target`, `pos_p_cls`, `pos_p_iou`, `pos_fused_score`), and
//! 4. **Pre-NMS head scores** (raw `p_cls` vs `iou_head`-fused scores both globally per image and
//!    locally around each GT box, exposing whether failures originate in classification, `iou_head`
//!    fusion, or post-processing).

mod accumulate;
#[cfg(test)]
mod tests;

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::assign::{TalConfig, iou_plain};
use crate::boxes::Xyxy;
use crate::decode::{bbox2dist, dist2bbox};
use crate::eval::tiny::{DEFAULT_SIZE_EDGES_PX, DistSummary, SIZE_BUCKET_NAMES, normalize_size_edges};
use crate::model::v2::iou::DEFAULT_IOU_FUSION_ALPHA;

/// Maximum plain IoU achievable for ground-truth box `gt` from one anchor at grid coordinates
/// `anchor_pt`, `stride` (input pixels), `reg_max` DFL bins, and `dfl_margin` input pixels.
///
/// Reflects the exact DFL simplex support `[0, reg_max - 1]` and piecewise [`Xyxy::remove_dfl_margin`]
/// decode: when `dfl_margin == 0` and an anchor lies outside `gt`, negative side distances clamp to `0`,
/// imposing a hard geometric IoU ceiling independent of model capacity. When `dfl_margin > 0`, takes the
/// best achievable IoU across both the margin-expanded clamped target and the unexpanded clamped target
/// (because `remove_dfl_margin` applies zero inset when decoded width or height is `<= 0.5 px`).
#[inline]
pub fn dfl_ceiling_iou(gt: &Xyxy, anchor_pt: [f32; 2], stride: f32, reg_max: usize, dfl_margin: u32) -> f32 {
    if !gt.is_finite()
        || gt.area() <= 0.0
        || !anchor_pt[0].is_finite()
        || !anchor_pt[1].is_finite()
        || !stride.is_finite()
        || stride <= 0.0
        || reg_max < 2
    {
        return 0.0;
    }
    let inv = 1.0 / stride;
    let hi = (reg_max - 1) as f32;
    let m = dfl_margin as f32;
    let eval_branch = |mx: f32, my: f32| -> f32 {
        let target = Xyxy::new(gt.x1 - mx, gt.y1 - my, gt.x2 + mx, gt.y2 + my);
        let ltrb = bbox2dist(anchor_pt, &target.scale(inv, inv)).map(|d| d.clamp(0.0, hi));
        let best = dist2bbox(ltrb, anchor_pt).scale(stride, stride).remove_dfl_margin(dfl_margin);
        iou_plain(gt, &best).clamp(0.0, 1.0)
    };
    let mut best_iou = eval_branch(m, m);
    if dfl_margin > 0 {
        // `remove_dfl_margin` acts independently on width and height (zero inset when side <= 0.5 px),
        // so optimize independently across the expanded/raw decode branches on each axis.
        for (mx, my) in [(m, 0.0), (0.0, m), (0.0, 0.0)] {
            best_iou = best_iou.max(eval_branch(mx, my));
        }
    }
    best_iou
}

/// Settings for [`AssignDiagAccumulator`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct AssignDiagConfig {
    /// Task-aligned assigner settings to diagnose.
    pub tal: TalConfig,
    /// DFL bin count per side (`>= 2`, default `16`).
    pub reg_max: usize,
    /// IoU-quality score fusion exponent `alpha in [0, 1]` used for pre-NMS fused score diagnostics.
    pub iou_alpha: f32,
    /// Operating confidence threshold for pre-NMS pass-rate diagnostics (default `0.25`).
    pub conf_thresh: f32,
    /// Three ascending GT `sqrt(w * h)` pixel thresholds for scale-bucketed assignment diagnostics.
    pub size_edges_px: [f32; 3],
}

impl Default for AssignDiagConfig {
    fn default() -> Self {
        Self {
            tal: TalConfig::default(),
            reg_max: 16,
            iou_alpha: DEFAULT_IOU_FUSION_ALPHA,
            conf_thresh: 0.25,
            size_edges_px: DEFAULT_SIZE_EDGES_PX,
        }
    }
}

impl AssignDiagConfig {
    /// Validate every numeric parameter, returning a descriptive error message on invalid settings.
    pub fn validate(&self) -> std::result::Result<(), String> {
        if self.reg_max < 2 {
            return Err(format!("reg_max must be >= 2, got {}", self.reg_max));
        }
        if !self.iou_alpha.is_finite() || !(0.0..=1.0).contains(&self.iou_alpha) {
            return Err(format!("iou_alpha must be in [0, 1], got {}", self.iou_alpha));
        }
        if !self.conf_thresh.is_finite() || !(0.0..=1.0).contains(&self.conf_thresh) {
            return Err(format!("conf_thresh must be in [0, 1], got {}", self.conf_thresh));
        }
        let e = self.size_edges_px;
        if !e.iter().all(|v| v.is_finite() && *v > 0.0) || !(e[0] < e[1] && e[1] < e[2]) {
            return Err(format!(
                "size_edges_px must be strictly increasing positive finite values, got {e:?}"
            ));
        }
        let t = &self.tal;
        if !t.alpha.is_finite() || t.alpha < 0.0 {
            return Err(format!("tal.alpha must be finite and >= 0, got {}", t.alpha));
        }
        if !t.beta.is_finite() || t.beta < 0.0 {
            return Err(format!("tal.beta must be finite and >= 0, got {}", t.beta));
        }
        if !t.eps.is_finite() || t.eps < 0.0 {
            return Err(format!("tal.eps must be finite and >= 0, got {}", t.eps));
        }
        if !t.min_box_size.is_finite() || t.min_box_size < 0.0 {
            return Err(format!("tal.min_box_size must be finite and >= 0, got {}", t.min_box_size));
        }
        if !t.nwd_weight.is_finite() || !(0.0..=1.0).contains(&t.nwd_weight) {
            return Err(format!("tal.nwd_weight must be in [0, 1], got {}", t.nwd_weight));
        }
        if !t.stal_min_px.is_finite() || t.stal_min_px < 0.0 {
            return Err(format!("tal.stal_min_px must be finite and >= 0, got {}", t.stal_min_px));
        }
        Ok(())
    }

    #[inline]
    fn normalized(&self) -> Self {
        Self {
            tal: self.tal,
            reg_max: self.reg_max.max(2),
            iou_alpha: if self.iou_alpha.is_finite() {
                self.iou_alpha.clamp(0.0, 1.0)
            } else {
                DEFAULT_IOU_FUSION_ALPHA
            },
            conf_thresh: if self.conf_thresh.is_finite() { self.conf_thresh.clamp(0.0, 1.0) } else { 0.25 },
            size_edges_px: normalize_size_edges(self.size_edges_px),
        }
    }
}

/// Assignment, IoU-target, geometry-ceiling, and GT-local pre-NMS statistics for a group of GTs
/// (overall, one class, or one size bucket).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct AssignGroupDiag {
    /// Total ground-truth boxes in this group.
    pub gt_count: u64,
    /// GTs with zero anchors strictly inside the original (unwidened) GT box.
    pub gt_without_inside_anchor: u64,
    /// GTs with zero candidate anchors even after `candidate_box(..., min_box_size)` + STAL pre-fill.
    pub gt_zero_candidates: u64,
    /// GTs that had `>= 1` top-k candidate before conflict resolution, but lost all anchors to conflicts.
    pub gt_conflict_stolen: u64,
    /// GTs whose positive anchor count increased via post-conflict STAL fallback.
    pub gt_stal_rescued: u64,
    /// GTs left with zero final positive anchors after TAL (+ STAL).
    pub gt_starved: u64,
    /// Total positive anchors assigned to GTs in this group.
    pub total_positives: u64,
    /// Sum of TAL soft classification targets `t_score` across all positives in this group.
    pub target_score_sum: f64,
    /// Positive anchor counts grouped by anchor stride in input pixels.
    pub positives_by_stride: BTreeMap<u32, u64>,
    /// Distribution of final positive anchor counts per GT.
    pub positives_per_gt: DistSummary,
    /// Distribution of distance (px) from each GT center to its nearest anchor center.
    pub nearest_anchor_dist_px: DistSummary,
    /// Distribution of theoretical maximum DFL plain IoU ([`dfl_ceiling_iou`]) across candidate/nearest anchors.
    pub dfl_ceiling_iou: DistSummary,
    /// Distribution of replayed pixel-space predicted-vs-GT plain IoU on every assigned positive
    /// (closely tracks `iou_quality_loss` on O2M positives; `iou_quality_loss` evaluates in grid units
    /// with a `1e-7` denominator epsilon and supervises the shared quality head using O2M positives).
    pub pos_plain_iou: DistSummary,
    /// Distribution of predicted-vs-GT NWD (`C = 12.8`) on every assigned positive.
    pub pos_nwd: DistSummary,
    /// Distribution of TAL alignment similarity `u` on every assigned positive.
    pub pos_tal_u: DistSummary,
    /// Distribution of TAL soft classification target `t_score` on every assigned positive.
    pub pos_soft_target: DistSummary,
    /// Distribution of raw `sigmoid(cls_raw)` on every assigned positive.
    pub pos_p_cls: DistSummary,
    /// Distribution of `sigmoid(iou_raw)` on every assigned positive (empty when `iou_raw` is absent).
    pub pos_p_iou: DistSummary,
    /// Distribution of fused score on every assigned positive (`p_cls` when `iou_raw` is absent).
    pub pos_fused_score: DistSummary,
    /// Per-GT maximum `plain_iou` over assigned positives (`0.0` for starved GTs).
    pub gt_best_pos_plain_iou: DistSummary,
    /// Per-GT maximum TAL `u` over assigned positives (`0.0` for starved GTs).
    pub gt_best_pos_tal_u: DistSummary,
    /// Per-GT maximum pre-NMS `p_cls` across candidate/nearest anchors.
    pub gt_local_max_p_cls: DistSummary,
    /// `p_iou` at the GT's pre-NMS `p_cls`-peak anchor (empty when `iou_raw` is absent).
    pub gt_local_p_iou_at_cls_peak: DistSummary,
    /// Per-GT maximum pre-NMS fused score across candidate/nearest anchors.
    pub gt_local_max_fused: DistSummary,
    /// Number of GTs whose local pre-NMS peak `p_cls >= conf_thresh`.
    pub gt_local_cls_above_conf: u64,
    /// Number of GTs whose local pre-NMS peak `fused >= conf_thresh`.
    pub gt_local_fused_above_conf: u64,
}

/// Global pre-NMS score landscape for one class across all anchors of every evaluated image.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct PreNmsClassScores {
    /// Class index.
    pub class: u32,
    /// Number of images accumulated.
    pub images: u64,
    /// Total anchor-image evaluations (`images * num_anchors_per_image`).
    pub anchors_total: u64,
    /// Anchors with raw `p_cls >= conf_thresh`.
    pub anchors_cls_above_conf: u64,
    /// Anchors with fused score `>= conf_thresh`.
    pub anchors_fused_above_conf: u64,
    /// Anchors with fused score `>= 0.05` (near-threshold activity).
    pub anchors_fused_above_005: u64,
    /// Distribution across images of `max_a p_cls[c, a]`.
    pub image_max_p_cls: DistSummary,
    /// Distribution across images of `max_a fused[c, a]`.
    pub image_max_fused: DistSummary,
    /// Maximum raw `p_cls` seen across all images and anchors.
    pub global_max_p_cls: f32,
    /// Maximum fused score seen across all images and anchors.
    pub global_max_fused: f32,
}

/// Combined assignment + pre-NMS diagnostics for one class.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct AssignClassDiag {
    /// Class index.
    pub class: u32,
    /// Assignment, IoU-target, and GT-local pre-NMS diagnostics for GTs of this class.
    pub assign: AssignGroupDiag,
    /// Full-image pre-NMS score landscape for this class.
    pub pre_nms: PreNmsClassScores,
}

/// Assignment diagnostics for one GT object-size bucket.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct AssignSizeBucketDiag {
    /// Bucket label (`"tiny"`, `"very_small"`, `"small"`, or `"normal"`).
    pub name: String,
    /// Inclusive lower bound on `sqrt(w * h)` in evaluation pixels.
    pub min_px: f32,
    /// Exclusive upper bound on `sqrt(w * h)` in evaluation pixels (`None` for `"normal"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_px: Option<f32>,
    /// Assignment diagnostics for GTs in this size bucket.
    pub assign: AssignGroupDiag,
}

fn is_zero_u64(v: &u64) -> bool {
    *v == 0
}

/// Complete assignment and pre-NMS diagnostics report emitted by [`AssignDiagAccumulator::compute`].
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct AssignDiagReport {
    /// Active diagnostic configuration.
    pub config: AssignDiagConfig,
    /// Total images accumulated.
    pub num_images: u64,
    /// Batches skipped from assignment replay because `box_raw` or `cls_raw` contained non-finite
    /// values (mirroring `assign_batch`'s batch-level finiteness contract without counting GTs as starved).
    #[serde(default, skip_serializing_if = "is_zero_u64")]
    pub nonfinite_batches: u64,
    /// Ground-truth boxes belonging to non-finite batches omitted from assignment replay.
    #[serde(default, skip_serializing_if = "is_zero_u64")]
    pub gt_skipped_nonfinite: u64,
    /// Anchor count per image observed on the most recent batch.
    pub num_anchors_per_image: usize,
    /// Distinct feature-map strides (input pixels) observed on the most recent batch.
    pub strides: Vec<u32>,
    /// DFL pixel margin observed on the most recent batch.
    pub dfl_margin: u32,
    /// Whether an `iou_raw` tensor was supplied.
    pub has_iou_head: bool,
    /// Aggregate assignment diagnostics across all classes and scales.
    pub overall: AssignGroupDiag,
    /// Per-class assignment and global pre-NMS score diagnostics (`0..num_classes`).
    pub per_class: Vec<AssignClassDiag>,
    /// Object-size-bucketed assignment diagnostics across all classes.
    pub size_buckets: Vec<AssignSizeBucketDiag>,
}

#[derive(Clone, Debug, Default)]
pub(super) struct GroupAcc {
    pub(super) gt_count: u64,
    pub(super) gt_without_inside_anchor: u64,
    pub(super) gt_zero_candidates: u64,
    pub(super) gt_conflict_stolen: u64,
    pub(super) gt_stal_rescued: u64,
    pub(super) gt_starved: u64,
    pub(super) total_positives: u64,
    pub(super) target_score_sum: f64,
    pub(super) positives_by_stride: BTreeMap<u32, u64>,
    pub(super) positives_per_gt: Vec<f32>,
    pub(super) nearest_anchor_dist_px: Vec<f32>,
    pub(super) dfl_ceiling_iou: Vec<f32>,
    pub(super) pos_plain_iou: Vec<f32>,
    pub(super) pos_nwd: Vec<f32>,
    pub(super) pos_tal_u: Vec<f32>,
    pub(super) pos_soft_target: Vec<f32>,
    pub(super) pos_p_cls: Vec<f32>,
    pub(super) pos_p_iou: Vec<f32>,
    pub(super) pos_fused_score: Vec<f32>,
    pub(super) gt_best_pos_plain_iou: Vec<f32>,
    pub(super) gt_best_pos_tal_u: Vec<f32>,
    pub(super) gt_local_max_p_cls: Vec<f32>,
    pub(super) gt_local_p_iou_at_cls_peak: Vec<f32>,
    pub(super) gt_local_max_fused: Vec<f32>,
    pub(super) gt_local_cls_above_conf: u64,
    pub(super) gt_local_fused_above_conf: u64,
}

impl GroupAcc {
    fn merge(&mut self, other: Self) {
        self.gt_count += other.gt_count;
        self.gt_without_inside_anchor += other.gt_without_inside_anchor;
        self.gt_zero_candidates += other.gt_zero_candidates;
        self.gt_conflict_stolen += other.gt_conflict_stolen;
        self.gt_stal_rescued += other.gt_stal_rescued;
        self.gt_starved += other.gt_starved;
        self.total_positives += other.total_positives;
        self.target_score_sum += other.target_score_sum;
        for (s, cnt) in other.positives_by_stride {
            *self.positives_by_stride.entry(s).or_insert(0) += cnt;
        }
        self.positives_per_gt.extend(other.positives_per_gt);
        self.nearest_anchor_dist_px.extend(other.nearest_anchor_dist_px);
        self.dfl_ceiling_iou.extend(other.dfl_ceiling_iou);
        self.pos_plain_iou.extend(other.pos_plain_iou);
        self.pos_nwd.extend(other.pos_nwd);
        self.pos_tal_u.extend(other.pos_tal_u);
        self.pos_soft_target.extend(other.pos_soft_target);
        self.pos_p_cls.extend(other.pos_p_cls);
        self.pos_p_iou.extend(other.pos_p_iou);
        self.pos_fused_score.extend(other.pos_fused_score);
        self.gt_best_pos_plain_iou.extend(other.gt_best_pos_plain_iou);
        self.gt_best_pos_tal_u.extend(other.gt_best_pos_tal_u);
        self.gt_local_max_p_cls.extend(other.gt_local_max_p_cls);
        self.gt_local_p_iou_at_cls_peak.extend(other.gt_local_p_iou_at_cls_peak);
        self.gt_local_max_fused.extend(other.gt_local_max_fused);
        self.gt_local_cls_above_conf += other.gt_local_cls_above_conf;
        self.gt_local_fused_above_conf += other.gt_local_fused_above_conf;
    }

    fn finish(&self) -> AssignGroupDiag {
        AssignGroupDiag {
            gt_count: self.gt_count,
            gt_without_inside_anchor: self.gt_without_inside_anchor,
            gt_zero_candidates: self.gt_zero_candidates,
            gt_conflict_stolen: self.gt_conflict_stolen,
            gt_stal_rescued: self.gt_stal_rescued,
            gt_starved: self.gt_starved,
            total_positives: self.total_positives,
            target_score_sum: self.target_score_sum,
            positives_by_stride: self.positives_by_stride.clone(),
            positives_per_gt: DistSummary::from_values(&self.positives_per_gt),
            nearest_anchor_dist_px: DistSummary::from_values(&self.nearest_anchor_dist_px),
            dfl_ceiling_iou: DistSummary::from_values(&self.dfl_ceiling_iou),
            pos_plain_iou: DistSummary::from_values(&self.pos_plain_iou),
            pos_nwd: DistSummary::from_values(&self.pos_nwd),
            pos_tal_u: DistSummary::from_values(&self.pos_tal_u),
            pos_soft_target: DistSummary::from_values(&self.pos_soft_target),
            pos_p_cls: DistSummary::from_values(&self.pos_p_cls),
            pos_p_iou: DistSummary::from_values(&self.pos_p_iou),
            pos_fused_score: DistSummary::from_values(&self.pos_fused_score),
            gt_best_pos_plain_iou: DistSummary::from_values(&self.gt_best_pos_plain_iou),
            gt_best_pos_tal_u: DistSummary::from_values(&self.gt_best_pos_tal_u),
            gt_local_max_p_cls: DistSummary::from_values(&self.gt_local_max_p_cls),
            gt_local_p_iou_at_cls_peak: DistSummary::from_values(&self.gt_local_p_iou_at_cls_peak),
            gt_local_max_fused: DistSummary::from_values(&self.gt_local_max_fused),
            gt_local_cls_above_conf: self.gt_local_cls_above_conf,
            gt_local_fused_above_conf: self.gt_local_fused_above_conf,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub(super) struct PreNmsAcc {
    pub(super) images: u64,
    pub(super) anchors_total: u64,
    pub(super) anchors_cls_above_conf: u64,
    pub(super) anchors_fused_above_conf: u64,
    pub(super) anchors_fused_above_005: u64,
    pub(super) image_max_p_cls: Vec<f32>,
    pub(super) image_max_fused: Vec<f32>,
    pub(super) global_max_p_cls: f32,
    pub(super) global_max_fused: f32,
}

impl PreNmsAcc {
    fn merge(&mut self, other: Self) {
        self.images += other.images;
        self.anchors_total += other.anchors_total;
        self.anchors_cls_above_conf += other.anchors_cls_above_conf;
        self.anchors_fused_above_conf += other.anchors_fused_above_conf;
        self.anchors_fused_above_005 += other.anchors_fused_above_005;
        self.image_max_p_cls.extend(other.image_max_p_cls);
        self.image_max_fused.extend(other.image_max_fused);
        if other.global_max_p_cls > self.global_max_p_cls {
            self.global_max_p_cls = other.global_max_p_cls;
        }
        if other.global_max_fused > self.global_max_fused {
            self.global_max_fused = other.global_max_fused;
        }
    }

    fn finish(&self, class: u32) -> PreNmsClassScores {
        PreNmsClassScores {
            class,
            images: self.images,
            anchors_total: self.anchors_total,
            anchors_cls_above_conf: self.anchors_cls_above_conf,
            anchors_fused_above_conf: self.anchors_fused_above_conf,
            anchors_fused_above_005: self.anchors_fused_above_005,
            image_max_p_cls: DistSummary::from_values(&self.image_max_p_cls),
            image_max_fused: DistSummary::from_values(&self.image_max_fused),
            global_max_p_cls: self.global_max_p_cls,
            global_max_fused: self.global_max_fused,
        }
    }
}

/// Streaming accumulator for assignment, IoU-target, geometry-ceiling, and pre-NMS diagnostics.
#[derive(Clone, Debug)]
pub struct AssignDiagAccumulator {
    pub(super) num_classes: usize,
    pub(super) cfg: AssignDiagConfig,
    pub(super) num_images: u64,
    pub(super) nonfinite_batches: u64,
    pub(super) gt_skipped_nonfinite: u64,
    pub(super) num_anchors_per_image: usize,
    pub(super) strides: Vec<u32>,
    pub(super) dfl_margin: u32,
    pub(super) has_iou_head: bool,
    pub(super) overall: GroupAcc,
    pub(super) per_class: Vec<GroupAcc>,
    pub(super) pre_nms: Vec<PreNmsAcc>,
    pub(super) buckets: [GroupAcc; 4],
}

impl AssignDiagAccumulator {
    /// Construct a fresh diagnostic accumulator for `num_classes` classes.
    pub fn new(num_classes: usize, cfg: AssignDiagConfig) -> Self {
        Self {
            num_classes,
            cfg: cfg.normalized(),
            num_images: 0,
            nonfinite_batches: 0,
            gt_skipped_nonfinite: 0,
            num_anchors_per_image: 0,
            strides: Vec::new(),
            dfl_margin: 0,
            has_iou_head: false,
            overall: GroupAcc::default(),
            per_class: vec![GroupAcc::default(); num_classes],
            pre_nms: vec![PreNmsAcc::default(); num_classes],
            buckets: std::array::from_fn(|_| GroupAcc::default()),
        }
    }

    /// Active normalized diagnostic configuration.
    pub fn config(&self) -> &AssignDiagConfig {
        &self.cfg
    }

    /// Number of images accumulated so far.
    pub fn num_images(&self) -> u64 {
        self.num_images
    }

    /// Fold another [`AssignDiagAccumulator`]'s observations into this one.
    ///
    /// # Panics
    /// If class counts or configurations differ.
    pub fn merge(&mut self, other: Self) {
        assert_eq!(self.num_classes, other.num_classes, "AssignDiagAccumulator::merge: class count mismatch");
        assert_eq!(self.cfg, other.cfg, "AssignDiagAccumulator::merge: config mismatch");
        self.num_images += other.num_images;
        self.nonfinite_batches += other.nonfinite_batches;
        self.gt_skipped_nonfinite += other.gt_skipped_nonfinite;
        if other.num_anchors_per_image > 0 {
            self.num_anchors_per_image = other.num_anchors_per_image;
        }
        if !other.strides.is_empty() {
            self.strides = other.strides;
        }
        if other.dfl_margin > 0 {
            self.dfl_margin = other.dfl_margin;
        }
        self.has_iou_head |= other.has_iou_head;
        self.overall.merge(other.overall);
        for (a, b) in self.per_class.iter_mut().zip(other.per_class) {
            a.merge(b);
        }
        for (a, b) in self.pre_nms.iter_mut().zip(other.pre_nms) {
            a.merge(b);
        }
        for (a, b) in self.buckets.iter_mut().zip(other.buckets) {
            a.merge(b);
        }
    }

    /// Compute the [`AssignDiagReport`] without consuming the accumulated state.
    pub fn compute(&self) -> AssignDiagReport {
        let edges = self.cfg.size_edges_px;
        let per_class = (0..self.num_classes)
            .map(|c| AssignClassDiag {
                class: c as u32,
                assign: self.per_class[c].finish(),
                pre_nms: self.pre_nms[c].finish(c as u32),
            })
            .collect();
        let size_buckets = (0..4)
            .map(|idx| AssignSizeBucketDiag {
                name: SIZE_BUCKET_NAMES[idx].to_string(),
                min_px: if idx == 0 { 0.0 } else { edges[idx - 1] },
                max_px: (idx < 3).then(|| edges[idx]),
                assign: self.buckets[idx].finish(),
            })
            .collect();
        AssignDiagReport {
            config: self.cfg.clone(),
            num_images: self.num_images,
            nonfinite_batches: self.nonfinite_batches,
            gt_skipped_nonfinite: self.gt_skipped_nonfinite,
            num_anchors_per_image: self.num_anchors_per_image,
            strides: self.strides.clone(),
            dfl_margin: self.dfl_margin,
            has_iou_head: self.has_iou_head,
            overall: self.overall.finish(),
            per_class,
            size_buckets,
        }
    }
}
