//! NMS configuration, suppression kinds, and detection output types.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::boxes::Xyxy;
use crate::fusion::{BoxFusion, FUSION_IOU, ScoreRule};
use crate::model::HeadMode;

/// Default Gaussian bandwidth `sigma` for [`NmsKind::SoftGaussian`] (Bodla et al. 2017).
pub const DEFAULT_SOFT_NMS_SIGMA: f32 = 0.5;

fn default_soft_nms_sigma() -> f32 {
    DEFAULT_SOFT_NMS_SIGMA
}

/// Suppression rule used by NMS (default: [`NmsKind::Standard`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum NmsKind {
    /// Standard greedy IoU NMS: suppress when `IoU > iou`.
    #[default]
    Standard,
    /// DIoU-NMS (Zheng et al. 2020): suppress when `IoU − rho² / c² > iou`.
    Diou,
    /// Linear Soft-NMS: when `IoU > iou`, decay `score *= (1 − IoU)`; drop once `score <= conf`.
    SoftLinear,
    /// Gaussian Soft-NMS: when `IoU > 0`, decay `score *= exp(−IoU² / sigma)`; drop once `score <= conf`.
    SoftGaussian {
        /// Gaussian decay bandwidth `sigma > 0` (default [`DEFAULT_SOFT_NMS_SIGMA`]).
        #[serde(default = "default_soft_nms_sigma")]
        sigma: f32,
    },
    /// Linear Matrix-NMS (Wang et al. 2020, SOLOv2).
    MatrixLinear,
    /// Gaussian Matrix-NMS (Wang et al. 2020, SOLOv2).
    MatrixGaussian {
        /// Gaussian decay bandwidth `sigma > 0` (default [`DEFAULT_SOFT_NMS_SIGMA`]).
        #[serde(default = "default_soft_nms_sigma")]
        sigma: f32,
    },
}

impl NmsKind {
    pub(crate) fn is_standard(&self) -> bool {
        matches!(self, NmsKind::Standard)
    }

    /// True for score-decaying NMS variants (`Soft*` / `Matrix*`), which have no hard suppression clusters.
    #[inline]
    pub fn is_soft(&self) -> bool {
        matches!(
            self,
            NmsKind::SoftLinear
                | NmsKind::SoftGaussian { .. }
                | NmsKind::MatrixLinear
                | NmsKind::MatrixGaussian { .. }
        )
    }

    /// True for Matrix-NMS variants (`MatrixLinear` / `MatrixGaussian`).
    #[inline]
    pub fn is_matrix(&self) -> bool {
        matches!(self, NmsKind::MatrixLinear | NmsKind::MatrixGaussian { .. })
    }

    #[inline]
    pub(crate) fn gaussian_sigma(&self) -> Option<f32> {
        match *self {
            NmsKind::SoftGaussian { sigma } | NmsKind::MatrixGaussian { sigma } => Some(sigma),
            _ => None,
        }
    }
}

/// Pre-NMS extraction threshold for single-label calibrated scoring when `conf > 0.10`.
pub const CALIBRATED_PRE_CONF: f32 = 0.10;

/// One detection: a box, its confidence and its class index.
///
/// Serialises flat as `{ "x1", "y1", "x2", "y2", "score", "class" }`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Detection {
    /// The box, `xyxy`.
    #[serde(flatten)]
    pub bbox: Xyxy,
    /// Confidence in `[0, 1]`.
    pub score: f32,
    /// Class index.
    pub class: u32,
}

impl Detection {
    /// Deterministic descending-score ordering (ties broken by class, then box corners).
    #[inline]
    pub(crate) fn cmp_desc(a: &Self, b: &Self) -> std::cmp::Ordering {
        b.score
            .total_cmp(&a.score)
            .then_with(|| a.class.cmp(&b.class))
            .then_with(|| a.bbox.x1.total_cmp(&b.bbox.x1))
            .then_with(|| a.bbox.y1.total_cmp(&b.bbox.y1))
            .then_with(|| a.bbox.x2.total_cmp(&b.bbox.x2))
            .then_with(|| a.bbox.y2.total_cmp(&b.bbox.y2))
    }
}

/// Post-processing settings. Defaults are Ultralytics' predict defaults; [`NmsConfig::val`] gives validation settings.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct NmsConfig {
    /// Keep candidates with `score > conf` (fallback when not in [`NmsConfig::per_class_conf`]).
    pub conf: f32,
    /// Suppress a box when its IoU with a kept box is `> iou` (`Standard`, `Diou`, `SoftLinear`).
    pub iou: f32,
    /// Maximum detections returned per image.
    pub max_det: usize,
    /// Only the `max_candidates` highest-scoring candidates enter NMS.
    pub max_candidates: usize,
    /// Keep only these classes (applied after per-anchor argmax).
    pub classes: Option<Vec<u32>>,
    /// Class-agnostic NMS: boxes of different classes suppress each other.
    pub agnostic: bool,
    /// One candidate per `(anchor, class)` pair above `conf` instead of one per anchor.
    pub multi_label: bool,
    /// Refine each kept box from its NMS cluster ([`crate::fusion`], docs/MODEL.md §9.4).
    pub fusion: BoxFusion,
    /// Minimum IoU for a candidate to join a kept box's fusion cluster.
    pub fusion_iou: f32,
    /// How kept boxes are re-scored ([`ScoreRule`], docs/MODEL.md §9.4).
    pub score: ScoreRule,
    /// Suppression rule ([`NmsKind::Standard`] by default).
    #[serde(default, skip_serializing_if = "NmsKind::is_standard")]
    pub nms_kind: NmsKind,
    /// Optional per-class confidence thresholds (`class_id -> conf`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub per_class_conf: Option<BTreeMap<u32, f32>>,
    /// Use inclusive (`score >= conf`) thresholding and enforce thresholds on final post-rescoring scores.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub conf_inclusive: bool,
}

impl Default for NmsConfig {
    fn default() -> Self {
        Self {
            conf: 0.25,
            iou: 0.7,
            max_det: 300,
            max_candidates: 30_000,
            classes: None,
            agnostic: false,
            multi_label: false,
            fusion: BoxFusion::None,
            fusion_iou: FUSION_IOU,
            score: ScoreRule::None,
            nms_kind: NmsKind::Standard,
            per_class_conf: None,
            conf_inclusive: false,
        }
    }
}

impl NmsConfig {
    /// Validation settings: `conf = 0.001`, `iou = 0.7`, `max_det = 300`, multi-label.
    pub fn val() -> Self {
        Self { conf: 0.001, multi_label: true, ..Self::default() }
    }

    /// Builder attaching per-class confidence thresholds (`class_id -> conf`).
    pub fn with_per_class_conf(mut self, thresholds: BTreeMap<u32, f32>) -> Self {
        self.per_class_conf = Some(thresholds);
        self
    }

    /// Whether `score` passes threshold `thr` under [`NmsConfig::conf_inclusive`].
    #[inline]
    pub fn score_passes(&self, score: f32, thr: f32) -> bool {
        if self.conf_inclusive { score >= thr } else { score > thr }
    }

    /// Strict lower bound `floor` such that `score > floor` retains every finite `f32` passing `thr`.
    #[inline]
    pub(crate) fn strict_floor(&self, thr: f32) -> f32 {
        if !self.conf_inclusive || !thr.is_finite() {
            thr
        } else if thr <= f32::MIN_POSITIVE {
            -f32::MIN_POSITIVE
        } else {
            thr.next_down()
        }
    }

    /// Effective confidence threshold for `class`.
    #[inline]
    pub fn conf_for_class(&self, class: u32) -> f32 {
        self.per_class_conf.as_ref().and_then(|m| m.get(&class).copied()).unwrap_or(self.conf)
    }

    /// Minimum effective confidence threshold across `conf` and `per_class_conf`.
    #[inline]
    pub fn min_conf(&self) -> f32 {
        self.per_class_conf.as_ref().map_or(self.conf, |m| m.values().copied().fold(self.conf, f32::min))
    }

    #[inline]
    fn raw_candidate_conf_for_value(&self, c: f32) -> f32 {
        let cap = (self.calibrated_post_filter_enabled()
            || (self.conf_inclusive && !self.nms_kind.is_soft() && self.score != ScoreRule::None))
            && c > CALIBRATED_PRE_CONF;
        if cap { CALIBRATED_PRE_CONF } else { c }
    }

    /// Pre-NMS candidate threshold for `class`.
    #[inline]
    pub fn candidate_conf_for_class(&self, class: u32) -> f32 {
        self.raw_candidate_conf_for_value(self.conf_for_class(class))
    }

    /// Scalar pre-NMS strict extraction floor across all classes.
    #[inline]
    pub fn candidate_conf(&self) -> f32 {
        let base = self.raw_candidate_conf_for_value(self.conf);
        let min_raw = self.per_class_conf.as_ref().map_or(base, |m| {
            m.values().copied().fold(base, |acc, v| acc.min(self.raw_candidate_conf_for_value(v)))
        });
        self.strict_floor(min_raw)
    }

    /// Like [`NmsConfig::candidate_conf`], or `strict_floor(min_conf())` for [`HeadMode::O2o`].
    #[inline]
    pub fn candidate_conf_for(&self, mode: HeadMode) -> f32 {
        if mode == HeadMode::O2m { self.candidate_conf() } else { self.strict_floor(self.min_conf()) }
    }

    #[inline]
    fn calibrated_post_filter_enabled(&self) -> bool {
        !self.multi_label && !self.nms_kind.is_soft() && self.score.is_calibrated()
    }

    #[inline]
    pub(crate) fn post_filter_score_for_class(&self, class: u32) -> bool {
        !self.nms_kind.is_soft()
            && self.score != ScoreRule::None
            && (self.conf_inclusive
                || (self.calibrated_post_filter_enabled()
                    && self.conf_for_class(class) > CALIBRATED_PRE_CONF))
    }

    #[inline]
    pub(crate) fn post_filter_score(&self) -> bool {
        if self.nms_kind.is_soft() || self.score == ScoreRule::None {
            return false;
        }
        self.conf_inclusive
            || (self.calibrated_post_filter_enabled()
                && (self.conf > CALIBRATED_PRE_CONF
                    || self
                        .per_class_conf
                        .as_ref()
                        .is_some_and(|m| m.values().any(|&v| v > CALIBRATED_PRE_CONF))))
    }
}
