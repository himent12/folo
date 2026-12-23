//! Tiny-object-specific evaluation metrics ([`TinyEvaluator`], [`TinyEvalConfig`], [`TinyEvalReport`]).
//!
//! Complements COCO IoU mAP (which collapses under 1–2 px jitter on sub-stride targets) with:
//! - Standard per-class and mean **AP@0.50** matching [`crate::metrics::Evaluator`] bit-for-bit,
//! - Scale-tolerant **NWD-AP@0.50** and **NWD-AP@0.50:0.95** (101-point COCO interpolation over
//!   Normalized Wasserstein Distance similarity),
//! - Greedy 1-to-1 **center-distance matching** at an operating confidence threshold (`center_hits`,
//!   `center_fp`, `center_recall`, `center_precision`, `center_f1`, `mean_center_error_px`) plus
//!   unthresholded center recall (`any_conf_center_hits`) and per-GT near-peak score quantiles
//!   ([`DistSummary`]), and
//! - **Object-size stratification** on `sqrt(w * h)` (`tiny < 4 px`, `very_small 4–8 px`,
//!   `small 8–16 px`, `normal >= 16 px` by default) so tiny-target gains and normal-object
//!   protection are tracked together.

#[cfg(test)]
mod tests;

use serde::{Deserialize, Serialize};

use crate::boxes::{Xyxy, iou_f64};
use crate::metrics::{
    NUM_IOU_THRESHOLDS, Truth, accumulate_ap, iou_thresholds, recall_points, sort_dets_by_class_score,
};
use crate::nms::Detection;

/// Default GT effective side-length (`sqrt(w * h)`) bucket edges in evaluation pixels.
pub const DEFAULT_SIZE_EDGES_PX: [f32; 3] = [4.0, 8.0, 16.0];

/// Canonical names of the four scale buckets partitioned by [`DEFAULT_SIZE_EDGES_PX`].
pub const SIZE_BUCKET_NAMES: [&str; 4] = ["tiny", "very_small", "small", "normal"];

/// Compact summary statistics of a finite `f32` sample distribution.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct DistSummary {
    /// Number of finite samples included in the distribution.
    pub count: u64,
    /// Minimum value (`0.0` when `count == 0`).
    pub min: f32,
    /// Arithmetic mean (`0.0` when `count == 0`).
    pub mean: f32,
    /// 50th percentile / median (`0.0` when `count == 0`).
    pub p50: f32,
    /// 90th percentile (`0.0` when `count == 0`).
    pub p90: f32,
    /// 99th percentile (`0.0` when `count == 0`).
    pub p99: f32,
    /// Maximum value (`0.0` when `count == 0`).
    pub max: f32,
}

impl DistSummary {
    /// Summarize all finite values in `vals` deterministically using linear-interpolated quantiles.
    pub fn from_values(vals: &[f32]) -> Self {
        let mut sorted: Vec<f32> = vals.iter().copied().filter(|v| v.is_finite()).collect();
        if sorted.is_empty() {
            return Self::default();
        }
        sorted.sort_unstable_by(f32::total_cmp);
        let n = sorted.len();
        let sum: f64 = sorted.iter().map(|&v| v as f64).sum();
        let q = |p: f64| -> f32 {
            if n == 1 {
                return sorted[0];
            }
            let pos = p * (n - 1) as f64;
            let lo = pos.floor() as usize;
            let hi = (lo + 1).min(n - 1);
            let frac = pos - lo as f64;
            (sorted[lo] as f64 * (1.0 - frac) + sorted[hi] as f64 * frac) as f32
        };
        Self {
            count: n as u64,
            min: sorted[0],
            mean: (sum / n as f64) as f32,
            p50: q(0.50),
            p90: q(0.90),
            p99: q(0.99),
            max: sorted[n - 1],
        }
    }
}

/// Normalize size-bucket edges into strictly positive, non-decreasing finite boundaries.
#[inline]
pub(crate) fn normalize_size_edges(edges: [f32; 3]) -> [f32; 3] {
    let ok = edges.iter().all(|v| v.is_finite() && *v > 0.0) && edges[0] < edges[1] && edges[1] < edges[2];
    if ok { edges } else { DEFAULT_SIZE_EDGES_PX }
}

/// Map a GT box to its scale bucket `0..4` using `sqrt(area)`.
#[inline]
pub(crate) fn size_bucket_index(b: &Xyxy, edges: [f32; 3]) -> usize {
    let side = if b.is_finite() { b.area().max(0.0).sqrt() } else { 0.0 };
    if side < edges[0] {
        0
    } else if side < edges[1] {
        1
    } else if side < edges[2] {
        2
    } else {
        3
    }
}

/// Exact `f64` Normalized Wasserstein Distance similarity in `[0, 1]` between two `xyxy` boxes modeled
/// as 2-D Gaussians with scale constant `c > 0`.
///
/// Returns `0.0` when either box is non-finite or degenerate (`width <= 0` or `height <= 0`), and `1.0`
/// for identical valid boxes.
#[inline]
pub fn nwd_f64(a: &Xyxy, b: &Xyxy, c: f64) -> f64 {
    if !a.is_finite() || !b.is_finite() || !c.is_finite() || c <= 0.0 {
        return 0.0;
    }
    let (aw, ah) = (a.x2 as f64 - a.x1 as f64, a.y2 as f64 - a.y1 as f64);
    let (bw, bh) = (b.x2 as f64 - b.x1 as f64, b.y2 as f64 - b.y1 as f64);
    if aw <= 0.0 || ah <= 0.0 || bw <= 0.0 || bh <= 0.0 {
        return 0.0;
    }
    let (dcx, dcy) = (
        0.5 * ((a.x1 as f64 + a.x2 as f64) - (b.x1 as f64 + b.x2 as f64)),
        0.5 * ((a.y1 as f64 + a.y2 as f64) - (b.y1 as f64 + b.y2 as f64)),
    );
    let (dw, dh) = (aw - bw, ah - bh);
    let w2 = (dcx * dcx + dcy * dcy + 0.25 * (dw * dw + dh * dh)).sqrt();
    (-w2 / c).exp().clamp(0.0, 1.0)
}

/// Settings for [`TinyEvaluator`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct TinyEvalConfig {
    /// Operating confidence threshold (`score >= conf_thresh`) for center hits/FP and bucket recalls (default `0.25`).
    pub conf_thresh: f32,
    /// Maximum Euclidean center distance (evaluation pixels) for a 1-to-1 center hit (default `8.0`).
    pub center_radius_px: f32,
    /// NWD Gaussian scale constant `C > 0` in evaluation pixels (default `12.8`).
    pub nwd_scale_c: f32,
    /// Per-image, per-class prediction cap matching [`crate::metrics::EvalConfig::max_dets_per_class`] (default `Some(100)`).
    pub max_dets_per_class: Option<usize>,
    /// Three ascending GT `sqrt(w * h)` pixel thresholds splitting objects into `tiny`, `very_small`,
    /// `small`, and `normal` (default `[4.0, 8.0, 16.0]`).
    pub size_edges_px: [f32; 3],
}

impl Default for TinyEvalConfig {
    fn default() -> Self {
        Self {
            conf_thresh: 0.25,
            center_radius_px: 8.0,
            nwd_scale_c: 12.8,
            max_dets_per_class: Some(100),
            size_edges_px: DEFAULT_SIZE_EDGES_PX,
        }
    }
}

impl TinyEvalConfig {
    /// Validate every numeric parameter, returning a descriptive error message on invalid settings.
    pub fn validate(&self) -> Result<(), String> {
        if !self.conf_thresh.is_finite() || !(0.0..=1.0).contains(&self.conf_thresh) {
            return Err(format!("conf_thresh must be in [0, 1], got {}", self.conf_thresh));
        }
        if !self.center_radius_px.is_finite() || self.center_radius_px < 0.0 {
            return Err(format!("center_radius_px must be finite and >= 0, got {}", self.center_radius_px));
        }
        if !self.nwd_scale_c.is_finite() || self.nwd_scale_c <= 0.0 {
            return Err(format!("nwd_scale_c must be finite and > 0, got {}", self.nwd_scale_c));
        }
        let e = self.size_edges_px;
        if !e.iter().all(|v| v.is_finite() && *v > 0.0) || !(e[0] < e[1] && e[1] < e[2]) {
            return Err(format!(
                "size_edges_px must be strictly increasing positive finite values, got {e:?}"
            ));
        }
        Ok(())
    }

    #[inline]
    fn normalized(&self) -> Self {
        Self {
            conf_thresh: if self.conf_thresh.is_finite() { self.conf_thresh.clamp(0.0, 1.0) } else { 0.25 },
            center_radius_px: if self.center_radius_px.is_finite() && self.center_radius_px >= 0.0 {
                self.center_radius_px
            } else {
                8.0
            },
            nwd_scale_c: if self.nwd_scale_c.is_finite() && self.nwd_scale_c > 0.0 {
                self.nwd_scale_c
            } else {
                12.8
            },
            max_dets_per_class: self.max_dets_per_class,
            size_edges_px: normalize_size_edges(self.size_edges_px),
        }
    }
}

/// Recall and localization-error breakdown for one GT object-size bucket (`sqrt(w * h)`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct SizeBucketReport {
    /// Bucket label (`"tiny"`, `"very_small"`, `"small"`, or `"normal"`).
    pub name: String,
    /// Inclusive lower bound on `sqrt(w * h)` in evaluation pixels (`0.0` for `"tiny"`).
    pub min_px: f32,
    /// Exclusive upper bound on `sqrt(w * h)` in evaluation pixels (`None` for `"normal"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_px: Option<f32>,
    /// Ground-truth boxes in this scale bucket.
    pub truths: u64,
    /// Ground truths matched at `IoU >= 0.50` and `score >= conf_thresh`.
    pub iou50_hits: u64,
    /// Ground truths matched at `NWD >= 0.50` and `score >= conf_thresh`.
    pub nwd50_hits: u64,
    /// Ground truths matched within `center_radius_px` at `score >= conf_thresh`.
    pub center_hits: u64,
    /// Recall at `IoU >= 0.50` (`0.0` when `truths == 0`).
    pub iou50_recall: f32,
    /// Recall at `NWD >= 0.50` (`0.0` when `truths == 0`).
    pub nwd50_recall: f32,
    /// Center-distance recall at `conf_thresh` (`0.0` when `truths == 0`).
    pub center_recall: f32,
    /// Mean Euclidean center error (px) over `center_hits` (`0.0` when `center_hits == 0`).
    pub mean_center_error_px: f32,
}

/// Tiny-object evaluation breakdown for a single class.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct TinyClassReport {
    /// Class index.
    pub class: u32,
    /// Total ground-truth instances of this class.
    pub truths: u64,
    /// Total predictions of this class that entered evaluation.
    pub preds: u64,
    /// Predictions of this class with `score >= conf_thresh`.
    pub preds_above_conf: u64,
    /// Standard 101-point COCO AP at `IoU >= 0.50`.
    pub ap50: f32,
    /// 101-point AP at `NWD >= 0.50` (`nwd_scale_c`).
    pub nwd_ap50: f32,
    /// 101-point AP averaged over `NWD` thresholds `0.50:0.05:0.95`.
    pub nwd_ap50_95: f32,
    /// True positives matched at `IoU >= 0.50` and `score >= conf_thresh`.
    pub iou50_hits_at_conf: u64,
    /// True positives matched at `NWD >= 0.50` and `score >= conf_thresh`.
    pub nwd50_hits_at_conf: u64,
    /// 1-to-1 center-distance true positives (`dist <= center_radius_px`, `score >= conf_thresh`).
    pub center_hits: u64,
    /// Predictions at `score >= conf_thresh` that failed 1-to-1 center matching.
    pub center_fp: u64,
    /// Center-distance recall at `conf_thresh` (`center_hits / truths`, `0.0` when `truths == 0`).
    pub center_recall: f32,
    /// Center-distance precision at `conf_thresh` (`center_hits / (center_hits + center_fp)`).
    pub center_precision: f32,
    /// Harmonic mean of `center_precision` and `center_recall`.
    pub center_f1: f32,
    /// Mean Euclidean center error (px) over `center_hits` (`0.0` when `center_hits == 0`).
    pub mean_center_error_px: f32,
    /// 1-to-1 center-distance hits across all surviving post-NMS predictions regardless of `conf_thresh`.
    pub any_conf_center_hits: u64,
    /// Unthresholded center recall over surviving post-NMS predictions (`any_conf_center_hits / truths`, `0.0` when `truths == 0`).
    pub any_conf_center_recall: f32,
    /// Highest predicted score seen for this class across all evaluated images (`0.0` if none).
    pub peak_pred_score: f32,
    /// Distribution over all GT boxes of the highest same-class prediction score landing within
    /// `center_radius_px` (`0.0` for GTs with no nearby prediction).
    pub gt_near_peak_score: DistSummary,
    /// Per-scale-bucket recall breakdown for this class.
    pub size_buckets: Vec<SizeBucketReport>,
}

/// Complete tiny-object evaluation report emitted by [`TinyEvaluator::compute`].
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct TinyEvalReport {
    /// Active evaluation configuration.
    pub config: TinyEvalConfig,
    /// Images evaluated.
    pub num_images: u64,
    /// Total ground-truth boxes across all classes.
    pub num_truths: u64,
    /// Total predictions entered across all classes.
    pub num_preds: u64,
    /// Predictions with `score >= conf_thresh` across all classes.
    pub num_preds_above_conf: u64,
    /// Mean `ap50` over classes with at least one ground truth (matches [`crate::metrics::EvalReport::map50`]).
    pub map50: f32,
    /// Mean `nwd_ap50` over classes with at least one ground truth.
    pub nwd_map50: f32,
    /// Mean `nwd_ap50_95` over classes with at least one ground truth.
    pub nwd_map50_95: f32,
    /// Total 1-to-1 center hits at `conf_thresh` across all classes.
    pub center_hits: u64,
    /// Total center false positives at `conf_thresh` across all classes.
    pub center_fp: u64,
    /// Micro center recall across all classes (`center_hits / num_truths`).
    pub center_recall: f32,
    /// Micro center precision across all classes (`center_hits / (center_hits + center_fp)`).
    pub center_precision: f32,
    /// Micro center F1 across all classes.
    pub center_f1: f32,
    /// Mean Euclidean center error (px) over all `center_hits`.
    pub mean_center_error_px: f32,
    /// Per-class metrics for every class with `truths > 0 || preds > 0`.
    pub per_class: Vec<TinyClassReport>,
    /// Global object-size bucket breakdown across all classes.
    pub size_buckets: Vec<SizeBucketReport>,
}

#[derive(Clone, Copy, Debug)]
struct MatchRecord {
    score: f32,
    iou50_tp: bool,
    nwd_tp_bits: u16,
}

#[derive(Clone, Copy, Debug, Default)]
struct BucketAcc {
    truths: u64,
    iou50_hits: u64,
    nwd50_hits: u64,
    center_hits: u64,
    center_err_sum: f64,
}

impl BucketAcc {
    fn merge(&mut self, other: &Self) {
        self.truths += other.truths;
        self.iou50_hits += other.iou50_hits;
        self.nwd50_hits += other.nwd50_hits;
        self.center_hits += other.center_hits;
        self.center_err_sum += other.center_err_sum;
    }

    fn finish(&self, idx: usize, edges: [f32; 3]) -> SizeBucketReport {
        let min_px = if idx == 0 { 0.0 } else { edges[idx - 1] };
        let max_px = (idx < 3).then(|| edges[idx]);
        let rec = |hits: u64| if self.truths > 0 { (hits as f64 / self.truths as f64) as f32 } else { 0.0 };
        SizeBucketReport {
            name: SIZE_BUCKET_NAMES[idx].to_string(),
            min_px,
            max_px,
            truths: self.truths,
            iou50_hits: self.iou50_hits,
            nwd50_hits: self.nwd50_hits,
            center_hits: self.center_hits,
            iou50_recall: rec(self.iou50_hits),
            nwd50_recall: rec(self.nwd50_hits),
            center_recall: rec(self.center_hits),
            mean_center_error_px: if self.center_hits > 0 {
                (self.center_err_sum / self.center_hits as f64) as f32
            } else {
                0.0
            },
        }
    }
}

#[derive(Clone, Debug, Default)]
struct ClassAcc {
    truths: u64,
    preds: u64,
    preds_above_conf: u64,
    iou50_hits_at_conf: u64,
    nwd50_hits_at_conf: u64,
    center_hits: u64,
    center_fp: u64,
    center_err_sum: f64,
    any_conf_center_hits: u64,
    peak_pred_score: f32,
    records: Vec<MatchRecord>,
    gt_near_peak_scores: Vec<f32>,
    buckets: [BucketAcc; 4],
}

#[derive(Clone, Debug, Default)]
struct TinyScratch {
    gt_buckets: Vec<usize>,
    ious: Vec<f64>,
    nwds: Vec<f64>,
    dists: Vec<f64>,
    gt_near_peak: Vec<f32>,
    iou50_tp: Vec<bool>,
    nwd_bits: Vec<u16>,
    matched: Vec<bool>,
    iou_matched: Vec<bool>,
    nwd_matched: Vec<bool>,
    ctr_matched: Vec<bool>,
}

/// Streaming tiny-object evaluator tracking IoU AP50, NWD-AP, 1-to-1 center-distance metrics,
/// near-GT peak score distributions, and object-size bucket recalls.
#[derive(Clone, Debug)]
pub struct TinyEvaluator {
    num_classes: usize,
    cfg: TinyEvalConfig,
    thresholds: [f64; NUM_IOU_THRESHOLDS],
    num_images: u64,
    classes: Vec<ClassAcc>,
    pred_order: Vec<(u64, u32)>,
    gt_order: Vec<(u32, u32)>,
    scratch: TinyScratch,
}

impl TinyEvaluator {
    /// Create an evaluator for `num_classes` classes with [`TinyEvalConfig::default`].
    pub fn new(num_classes: usize) -> Self {
        Self::with_config(num_classes, TinyEvalConfig::default())
    }

    /// Create an evaluator with explicit settings (normalizing invalid/non-finite bounds).
    pub fn with_config(num_classes: usize, cfg: TinyEvalConfig) -> Self {
        Self {
            num_classes,
            cfg: cfg.normalized(),
            thresholds: iou_thresholds(),
            num_images: 0,
            classes: vec![ClassAcc::default(); num_classes],
            pred_order: Vec::new(),
            gt_order: Vec::new(),
            scratch: TinyScratch::default(),
        }
    }

    /// Active normalized configuration.
    pub fn config(&self) -> &TinyEvalConfig {
        &self.cfg
    }

    /// Number of classes.
    pub fn num_classes(&self) -> usize {
        self.num_classes
    }

    /// Number of images accumulated so far.
    pub fn num_images(&self) -> u64 {
        self.num_images
    }

    /// Accumulate one image's predictions and ground truths (NaN-scored predictions are ignored).
    ///
    /// # Panics
    /// If any prediction or truth has `class as usize >= num_classes`.
    pub fn add_image(&mut self, preds: &[Detection], truths: &[Truth]) {
        let nc = self.num_classes;
        for p in preds {
            assert!(
                (p.class as usize) < nc,
                "TinyEvaluator: prediction class {} >= num_classes {nc}",
                p.class
            );
        }
        for t in truths {
            assert!((t.class as usize) < nc, "TinyEvaluator: truth class {} >= num_classes {nc}", t.class);
        }
        self.num_images += 1;

        sort_dets_by_class_score(preds, &mut self.pred_order);
        self.gt_order.clear();
        for (i, t) in truths.iter().enumerate() {
            self.gt_order.push((t.class, i as u32));
        }
        self.gt_order.sort_unstable();

        let (mut pi, mut gi) = (0usize, 0usize);
        while pi < self.pred_order.len() || gi < self.gt_order.len() {
            let p_cls = self.pred_order.get(pi).map(|&(k, _)| (k >> 32) as u32);
            let g_cls = self.gt_order.get(gi).map(|&(c, _)| c);
            let cls = match (p_cls, g_cls) {
                (Some(a), Some(b)) => a.min(b),
                (Some(a), None) => a,
                (None, Some(b)) => b,
                (None, None) => break,
            };
            let p_end = if p_cls == Some(cls) {
                pi + self.pred_order[pi..].partition_point(|&(k, _)| (k >> 32) as u32 == cls)
            } else {
                pi
            };
            let g_end = if g_cls == Some(cls) {
                gi + self.gt_order[gi..].partition_point(|&(c, _)| c == cls)
            } else {
                gi
            };
            let n_ap = self.cfg.max_dets_per_class.map_or(p_end - pi, |m| (p_end - pi).min(m));
            self.eval_class_image(preds, truths, pi, pi + n_ap, p_end, gi, g_end, cls as usize);
            (pi, gi) = (p_end, g_end);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_class_image(
        &mut self,
        preds: &[Detection],
        truths: &[Truth],
        p0: usize,
        p_ap_end: usize,
        p1: usize,
        g0: usize,
        g1: usize,
        class: usize,
    ) {
        let np = p1 - p0;
        let np_ap = p_ap_end - p0;
        let ng = g1 - g0;
        let conf = self.cfg.conf_thresh;
        let rad = self.cfg.center_radius_px as f64;
        let nwd_c = self.cfg.nwd_scale_c as f64;
        let edges = self.cfg.size_edges_px;
        let thresholds = self.thresholds;
        let acc = &mut self.classes[class];
        let s = &mut self.scratch;

        acc.truths += ng as u64;
        acc.preds += np as u64;

        s.gt_buckets.clear();
        for &(_, gi) in &self.gt_order[g0..g1] {
            let b = size_bucket_index(&truths[gi as usize].bbox, edges);
            acc.buckets[b].truths += 1;
            s.gt_buckets.push(b);
        }

        if np == 0 {
            acc.gt_near_peak_scores.extend(std::iter::repeat_n(0.0f32, ng));
            return;
        }

        // Predictions are already sorted score-descending within this class.
        let top_score = preds[self.pred_order[p0].1 as usize].score;
        if top_score > acc.peak_pred_score {
            acc.peak_pred_score = top_score;
        }

        if ng == 0 {
            acc.records.reserve(np_ap);
            for (d, &(_, pi)) in self.pred_order[p0..p1].iter().enumerate() {
                let p = &preds[pi as usize];
                if p.score >= conf {
                    acc.preds_above_conf += 1;
                    acc.center_fp += 1;
                }
                if d < np_ap {
                    acc.records.push(MatchRecord { score: p.score, iou50_tp: false, nwd_tp_bits: 0 });
                }
            }
            return;
        }

        // Precompute pairwise IoU, NWD, and center distances for this (image, class) reusing scratch.
        let pairs = np * ng;
        s.ious.clear();
        s.ious.resize(pairs, 0.0f64);
        s.nwds.clear();
        s.nwds.resize(pairs, 0.0f64);
        s.dists.clear();
        s.dists.resize(pairs, f64::INFINITY);
        s.gt_near_peak.clear();
        s.gt_near_peak.resize(ng, 0.0f32);
        let mut max_iou = 0.0f64;
        let mut max_nwd = 0.0f64;

        for (d, &(_, pi)) in self.pred_order[p0..p1].iter().enumerate() {
            let p = &preds[pi as usize];
            let p_valid = p.bbox.is_finite()
                && (p.bbox.x2 as f64 - p.bbox.x1 as f64) > 0.0
                && (p.bbox.y2 as f64 - p.bbox.y1 as f64) > 0.0;
            let pcx = 0.5 * (p.bbox.x1 as f64 + p.bbox.x2 as f64);
            let pcy = 0.5 * (p.bbox.y1 as f64 + p.bbox.y2 as f64);
            for (g, &(_, gi)) in self.gt_order[g0..g1].iter().enumerate() {
                let gb = &truths[gi as usize].bbox;
                let idx = d * ng + g;
                let iv = iou_f64(&p.bbox, gb);
                let nv = nwd_f64(&p.bbox, gb, nwd_c);
                s.ious[idx] = iv;
                s.nwds[idx] = nv;
                max_iou = max_iou.max(iv);
                max_nwd = max_nwd.max(nv);
                let g_valid = gb.is_finite()
                    && (gb.x2 as f64 - gb.x1 as f64) > 0.0
                    && (gb.y2 as f64 - gb.y1 as f64) > 0.0;
                if p_valid && g_valid {
                    let gcx = 0.5 * (gb.x1 as f64 + gb.x2 as f64);
                    let gcy = 0.5 * (gb.y1 as f64 + gb.y2 as f64);
                    let dist = (pcx - gcx).hypot(pcy - gcy);
                    if dist.is_finite() {
                        s.dists[idx] = dist;
                        if dist <= rad && p.score > s.gt_near_peak[g] {
                            s.gt_near_peak[g] = p.score;
                        }
                    }
                }
            }
        }
        acc.gt_near_peak_scores.extend_from_slice(&s.gt_near_peak);

        // 1. IoU@0.50 matching (capped to `np_ap` predictions, matching Evaluator bit-for-bit).
        s.iou50_tp.clear();
        s.iou50_tp.resize(np_ap, false);
        let iou50_thr = thresholds[0].min(1.0 - 1e-10);
        if np_ap > 0 && max_iou >= iou50_thr {
            s.matched.clear();
            s.matched.resize(ng, false);
            for d in 0..np_ap {
                let (mut best, mut m) = (iou50_thr, usize::MAX);
                for g in 0..ng {
                    if s.matched[g] {
                        continue;
                    }
                    let v = s.ious[d * ng + g];
                    if v >= best {
                        (best, m) = (v, g);
                    }
                }
                if m != usize::MAX {
                    s.matched[m] = true;
                    s.iou50_tp[d] = true;
                }
            }
        }

        // 2. NWD@0.50:0.05:0.95 matching (capped to `np_ap` predictions).
        s.nwd_bits.clear();
        s.nwd_bits.resize(np_ap, 0u16);
        if np_ap > 0 && max_nwd >= thresholds[0].min(1.0 - 1e-10) {
            for (t, &thr) in thresholds.iter().enumerate() {
                let thr_cap = thr.min(1.0 - 1e-10);
                if max_nwd < thr_cap {
                    break;
                }
                s.matched.clear();
                s.matched.resize(ng, false);
                for d in 0..np_ap {
                    let (mut best, mut m) = (thr_cap, usize::MAX);
                    for g in 0..ng {
                        if s.matched[g] {
                            continue;
                        }
                        let v = s.nwds[d * ng + g];
                        if v >= best {
                            (best, m) = (v, g);
                        }
                    }
                    if m != usize::MAX {
                        s.matched[m] = true;
                        s.nwd_bits[d] |= 1u16 << t;
                    }
                }
            }
        }

        acc.records.reserve(np_ap);
        for (d, &(_, pi)) in self.pred_order[p0..p_ap_end].iter().enumerate() {
            acc.records.push(MatchRecord {
                score: preds[pi as usize].score,
                iou50_tp: s.iou50_tp[d],
                nwd_tp_bits: s.nwd_bits[d],
            });
        }

        // 3. Unthresholded 1-to-1 center-distance recall across all surviving predictions.
        {
            s.matched.clear();
            s.matched.resize(ng, false);
            for d in 0..np {
                let (mut best_d, mut m) = (rad, usize::MAX);
                for g in 0..ng {
                    if s.matched[g] {
                        continue;
                    }
                    let dist = s.dists[d * ng + g];
                    if dist <= rad && (m == usize::MAX || dist < best_d) {
                        (best_d, m) = (dist, g);
                    }
                }
                if m != usize::MAX {
                    s.matched[m] = true;
                    acc.any_conf_center_hits += 1;
                }
            }
        }

        // 4. Operating-point (`score >= conf_thresh`) 1-to-1 IoU@0.50, NWD@0.50, and center hits
        //    over all surviving predictions (not truncated by `max_dets_per_class`).
        let n_conf = self.pred_order[p0..p1].partition_point(|&(_, pi)| preds[pi as usize].score >= conf);
        acc.preds_above_conf += n_conf as u64;
        if n_conf == 0 {
            return;
        }

        s.iou_matched.clear();
        s.iou_matched.resize(ng, false);
        s.nwd_matched.clear();
        s.nwd_matched.resize(ng, false);
        s.ctr_matched.clear();
        s.ctr_matched.resize(ng, false);
        for d in 0..n_conf {
            // IoU@0.50 at conf
            if max_iou >= iou50_thr {
                let (mut best, mut m) = (iou50_thr, usize::MAX);
                for g in 0..ng {
                    if !s.iou_matched[g] {
                        let v = s.ious[d * ng + g];
                        if v >= best {
                            (best, m) = (v, g);
                        }
                    }
                }
                if m != usize::MAX {
                    s.iou_matched[m] = true;
                    acc.iou50_hits_at_conf += 1;
                    acc.buckets[s.gt_buckets[m]].iou50_hits += 1;
                }
            }
            // NWD@0.50 at conf
            if max_nwd >= iou50_thr {
                let (mut best, mut m) = (iou50_thr, usize::MAX);
                for g in 0..ng {
                    if !s.nwd_matched[g] {
                        let v = s.nwds[d * ng + g];
                        if v >= best {
                            (best, m) = (v, g);
                        }
                    }
                }
                if m != usize::MAX {
                    s.nwd_matched[m] = true;
                    acc.nwd50_hits_at_conf += 1;
                    acc.buckets[s.gt_buckets[m]].nwd50_hits += 1;
                }
            }
            // Center distance <= rad at conf
            let (mut best_d, mut m) = (rad, usize::MAX);
            for g in 0..ng {
                if !s.ctr_matched[g] {
                    let dist = s.dists[d * ng + g];
                    if dist <= rad && (m == usize::MAX || dist < best_d) {
                        (best_d, m) = (dist, g);
                    }
                }
            }
            if m != usize::MAX {
                s.ctr_matched[m] = true;
                acc.center_hits += 1;
                acc.center_err_sum += best_d;
                let b = &mut acc.buckets[s.gt_buckets[m]];
                b.center_hits += 1;
                b.center_err_sum += best_d;
            } else {
                acc.center_fp += 1;
            }
        }
    }

    /// Fold another [`TinyEvaluator`]'s accumulated images into this one.
    ///
    /// # Panics
    /// If class counts or configurations differ.
    pub fn merge(&mut self, other: Self) {
        assert_eq!(self.num_classes, other.num_classes, "TinyEvaluator::merge: class count mismatch");
        assert_eq!(self.cfg, other.cfg, "TinyEvaluator::merge: config mismatch");
        self.num_images += other.num_images;
        for (a, b) in self.classes.iter_mut().zip(other.classes) {
            a.truths += b.truths;
            a.preds += b.preds;
            a.preds_above_conf += b.preds_above_conf;
            a.iou50_hits_at_conf += b.iou50_hits_at_conf;
            a.nwd50_hits_at_conf += b.nwd50_hits_at_conf;
            a.center_hits += b.center_hits;
            a.center_fp += b.center_fp;
            a.center_err_sum += b.center_err_sum;
            a.any_conf_center_hits += b.any_conf_center_hits;
            if b.peak_pred_score > a.peak_pred_score {
                a.peak_pred_score = b.peak_pred_score;
            }
            a.records.extend(b.records);
            a.gt_near_peak_scores.extend(b.gt_near_peak_scores);
            for (ba, bb) in a.buckets.iter_mut().zip(&b.buckets) {
                ba.merge(bb);
            }
        }
    }

    /// Compute the [`TinyEvalReport`] without consuming the accumulated state.
    pub fn compute(&self) -> TinyEvalReport {
        let recall_pts = recall_points();
        let edges = self.cfg.size_edges_px;

        let mut per_class = Vec::new();
        let mut global_buckets = [BucketAcc::default(); 4];
        let mut n_gt_classes = 0usize;
        let (mut sum_ap50, mut sum_nwd50, mut sum_nwd50_95) = (0.0f64, 0.0f64, 0.0f64);
        let (mut num_truths, mut num_preds, mut num_preds_above_conf) = (0u64, 0u64, 0u64);
        let (mut total_hits, mut total_fp, mut total_err_sum) = (0u64, 0u64, 0.0f64);

        for (c, acc) in self.classes.iter().enumerate() {
            num_truths += acc.truths;
            num_preds += acc.preds;
            num_preds_above_conf += acc.preds_above_conf;
            total_hits += acc.center_hits;
            total_fp += acc.center_fp;
            total_err_sum += acc.center_err_sum;
            for (gb, cb) in global_buckets.iter_mut().zip(&acc.buckets) {
                gb.merge(cb);
            }
            if acc.truths == 0 && acc.preds == 0 {
                continue;
            }
            let (ap50, nwd_ap50, nwd_ap50_95) = if acc.truths > 0 {
                let mut sorted = acc.records.clone();
                sorted.sort_by(|a, b| b.score.total_cmp(&a.score));
                let (iou_aps, _, _) = accumulate_ap(
                    sorted.iter().map(|r| (u16::from(r.iou50_tp), 0u16)),
                    acc.truths,
                    &recall_pts,
                );
                let (nwd_aps, _, _) =
                    accumulate_ap(sorted.iter().map(|r| (r.nwd_tp_bits, 0u16)), acc.truths, &recall_pts);
                let nwd_mean = nwd_aps.iter().sum::<f64>() / NUM_IOU_THRESHOLDS as f64;
                n_gt_classes += 1;
                sum_ap50 += iou_aps[0];
                sum_nwd50 += nwd_aps[0];
                sum_nwd50_95 += nwd_mean;
                (iou_aps[0] as f32, nwd_aps[0] as f32, nwd_mean as f32)
            } else {
                (0.0, 0.0, 0.0)
            };

            let (prec, rec, f1) = prf1(acc.center_hits, acc.center_fp, acc.truths);
            let any_rec = if acc.truths > 0 {
                (acc.any_conf_center_hits as f64 / acc.truths as f64) as f32
            } else {
                0.0
            };
            let mean_err =
                if acc.center_hits > 0 { (acc.center_err_sum / acc.center_hits as f64) as f32 } else { 0.0 };

            per_class.push(TinyClassReport {
                class: c as u32,
                truths: acc.truths,
                preds: acc.preds,
                preds_above_conf: acc.preds_above_conf,
                ap50,
                nwd_ap50,
                nwd_ap50_95,
                iou50_hits_at_conf: acc.iou50_hits_at_conf,
                nwd50_hits_at_conf: acc.nwd50_hits_at_conf,
                center_hits: acc.center_hits,
                center_fp: acc.center_fp,
                center_recall: rec,
                center_precision: prec,
                center_f1: f1,
                mean_center_error_px: mean_err,
                any_conf_center_hits: acc.any_conf_center_hits,
                any_conf_center_recall: any_rec,
                peak_pred_score: acc.peak_pred_score,
                gt_near_peak_score: DistSummary::from_values(&acc.gt_near_peak_scores),
                size_buckets: (0..4).map(|b| acc.buckets[b].finish(b, edges)).collect(),
            });
        }

        let mean_over = |s: f64| if n_gt_classes > 0 { (s / n_gt_classes as f64) as f32 } else { 0.0 };
        let (micro_p, micro_r, micro_f1) = prf1(total_hits, total_fp, num_truths);
        let micro_err = if total_hits > 0 { (total_err_sum / total_hits as f64) as f32 } else { 0.0 };

        TinyEvalReport {
            config: self.cfg.clone(),
            num_images: self.num_images,
            num_truths,
            num_preds,
            num_preds_above_conf,
            map50: mean_over(sum_ap50),
            nwd_map50: mean_over(sum_nwd50),
            nwd_map50_95: mean_over(sum_nwd50_95),
            center_hits: total_hits,
            center_fp: total_fp,
            center_recall: micro_r,
            center_precision: micro_p,
            center_f1: micro_f1,
            mean_center_error_px: micro_err,
            per_class,
            size_buckets: (0..4).map(|b| global_buckets[b].finish(b, edges)).collect(),
        }
    }
}

#[inline]
fn prf1(tp: u64, fp: u64, truths: u64) -> (f32, f32, f32) {
    let p = if tp + fp > 0 { tp as f64 / (tp + fp) as f64 } else { 0.0 };
    let r = if truths > 0 { tp as f64 / truths as f64 } else { 0.0 };
    let f1 = if p + r > 0.0 { 2.0 * p * r / (p + r) } else { 0.0 };
    (p as f32, r as f32, f1 as f32)
}
