//! COCO-style detection metrics: mAP@0.5, mAP@0.5:0.95, precision / recall / F1, PR curves and a confusion matrix.

use crate::boxes::{Xyxy, iou_f64};
use crate::eval::{
    ClassThreshold, ImageDiagnostics, OperatingPoint, ThresholdCalibration, diagnose_image,
    normalize_diag_thresholds, worst_images as rank_worst_images,
};
use crate::nms::Detection;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

/// Number of IoU thresholds (`0.50, 0.55, ..., 0.95`).
pub const NUM_IOU_THRESHOLDS: usize = 10;
/// Number of recall sample points for AP (`0.00, 0.01, ..., 1.00`).
pub const NUM_RECALL_POINTS: usize = 101;
const NUM_CONF_POINTS: usize = 1001;
const CONF_EXPORT_STEP: usize = 10;
const COCO_MAX_AREA: f64 = 1e10;

/// IoU thresholds matching `numpy.linspace(0.5, 0.95, 10)` bit for bit.
pub fn iou_thresholds() -> [f64; NUM_IOU_THRESHOLDS] {
    let step = (0.95f64 - 0.5) / 9.0;
    let mut t = std::array::from_fn(|i| i as f64 * step + 0.5);
    t[NUM_IOU_THRESHOLDS - 1] = 0.95;
    t
}

/// Recall sample points matching `numpy.linspace(0, 1, 101)` bit for bit.
pub fn recall_points() -> [f64; NUM_RECALL_POINTS] {
    let mut r = std::array::from_fn(|i| i as f64 * 0.01);
    r[NUM_RECALL_POINTS - 1] = 1.0;
    r
}

/// One ground-truth box (`{ "x1", "y1", "x2", "y2", "class" }`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Truth {
    /// The box, `xyxy`.
    #[serde(flatten)]
    pub bbox: Xyxy,
    /// Class index.
    pub class: u32,
}

/// Evaluation settings.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct EvalConfig {
    /// Per image and class, only the highest-scoring `n` detections count (COCO `maxDets`, default 100).
    pub max_dets_per_class: Option<usize>,
    /// Confusion matrix confidence threshold (`score > confusion_conf`, default `0.25`).
    pub confusion_conf: f32,
    /// Confusion matrix IoU threshold (`IoU > confusion_iou`, default `0.45`).
    pub confusion_iou: f32,
    /// Apply pycocotools' area range "all" (`[0, 1e5²]`) ignores.
    pub coco_compatible: bool,
    /// Record per-image error breakdowns ([`ImageDiagnostics`]).
    pub record_diagnostics: bool,
    /// Minimum confidence for per-image error diagnosis (default `0.25`).
    pub diag_conf: f32,
    /// IoU threshold for true-positive matching in error diagnosis (default `0.50`).
    pub diag_tp_iou: f32,
    /// Background IoU threshold in error diagnosis (default `0.10`).
    pub diag_bg_iou: f32,
}

impl Default for EvalConfig {
    fn default() -> Self {
        Self {
            max_dets_per_class: Some(100),
            confusion_conf: 0.25,
            confusion_iou: 0.45,
            coco_compatible: false,
            record_diagnostics: false,
            diag_conf: 0.25,
            diag_tp_iou: 0.50,
            diag_bg_iou: 0.10,
        }
    }
}

impl EvalConfig {
    /// Defaults with [`EvalConfig::coco_compatible`] enabled.
    pub fn coco() -> Self {
        Self { coco_compatible: true, ..Self::default() }
    }

    /// Defaults with [`EvalConfig::record_diagnostics`] enabled.
    pub fn with_diagnostics() -> Self {
        Self { record_diagnostics: true, ..Self::default() }
    }
}

#[inline]
pub(crate) fn outside_coco_area(b: &Xyxy) -> bool {
    if !b.is_finite() {
        return true;
    }
    let a = (b.x2 as f64 - b.x1 as f64) * (b.y2 as f64 - b.y1 as f64);
    !(0.0..=COCO_MAX_AREA).contains(&a)
}

#[derive(Clone, Copy, Debug)]
struct DetRecord {
    score: f32,
    tp: u16,
    ig: u16,
}

#[derive(Clone, Debug, Default)]
struct EvalScratch {
    pred_order: Vec<(u64, u32)>,
    gt_order: Vec<(u64, u32)>,
    overlaps: Vec<(usize, f64)>,
    matched_at: Vec<u16>,
    gt_matched: Vec<bool>,
    pairs: Vec<(f32, u32, u32)>,
    pred_used: Vec<bool>,
}

/// Accumulates per-image matches for COCO-style mAP, P/R/F1, curves, confusion matrix, and diagnostics.
#[derive(Clone, Debug)]
pub struct Evaluator {
    num_classes: usize,
    cfg: EvalConfig,
    thresholds: [f64; NUM_IOU_THRESHOLDS],
    num_images: u64,
    num_preds: u64,
    dets: Vec<Vec<DetRecord>>,
    gt_counts: Vec<u64>,
    confusion: Vec<u64>,
    diagnostics: Vec<ImageDiagnostics>,
    s: EvalScratch,
}

impl Evaluator {
    /// An evaluator for `num_classes` classes with [`EvalConfig::default`].
    pub fn new(num_classes: usize) -> Self {
        Self::with_config(num_classes, EvalConfig::default())
    }

    /// An evaluator with explicit settings (normalizing diagnostic thresholds once).
    pub fn with_config(num_classes: usize, mut cfg: EvalConfig) -> Self {
        (cfg.diag_conf, cfg.diag_tp_iou, cfg.diag_bg_iou) =
            normalize_diag_thresholds(cfg.diag_conf, cfg.diag_tp_iou, cfg.diag_bg_iou);
        Self {
            num_classes,
            cfg,
            thresholds: iou_thresholds(),
            num_images: 0,
            num_preds: 0,
            dets: vec![Vec::new(); num_classes],
            gt_counts: vec![0; num_classes],
            confusion: vec![0; (num_classes + 1) * (num_classes + 1)],
            diagnostics: Vec::new(),
            s: EvalScratch::default(),
        }
    }

    /// Number of classes.
    pub fn num_classes(&self) -> usize {
        self.num_classes
    }

    /// Number of images added so far.
    pub fn num_images(&self) -> u64 {
        self.num_images
    }

    /// Recorded per-image error breakdowns in insertion order.
    pub fn image_diagnostics(&self) -> &[ImageDiagnostics] {
        &self.diagnostics
    }

    /// Return up to `top_k` failing images (`fp + fn_count > 0`) ranked worst-first.
    pub fn worst_images(&self, top_k: usize) -> Vec<&ImageDiagnostics> {
        rank_worst_images(&self.diagnostics, top_k)
    }

    /// Add one image's predictions and ground truths (NaN-scored predictions are ignored).
    ///
    /// # Panics
    /// If a class index is `>= num_classes`.
    pub fn add_image(&mut self, preds: &[Detection], truths: &[Truth]) {
        self.add_image_inner(None, preds, truths);
    }

    /// Same as [`Evaluator::add_image`], attaching `image_id` to recorded [`ImageDiagnostics`].
    pub fn add_image_with_id(&mut self, image_id: impl Into<String>, preds: &[Detection], truths: &[Truth]) {
        self.add_image_inner(Some(image_id.into()), preds, truths);
    }

    fn add_image_inner(&mut self, image_id: Option<String>, preds: &[Detection], truths: &[Truth]) {
        let nc = self.num_classes;
        assert!(
            preds.iter().all(|p| (p.class as usize) < nc),
            "Evaluator: prediction class >= num_classes {nc}"
        );
        assert!(truths.iter().all(|t| (t.class as usize) < nc), "Evaluator: truth class >= num_classes {nc}");
        let image_index = self.num_images;
        self.num_images += 1;
        if self.cfg.record_diagnostics {
            self.diagnostics.push(diagnose_image(
                image_index,
                image_id,
                preds,
                truths,
                self.cfg.diag_conf,
                self.cfg.diag_tp_iou,
                self.cfg.diag_bg_iou,
                self.cfg.coco_compatible,
            ));
        }
        self.update_confusion(preds, truths);

        let coco = self.cfg.coco_compatible;
        sort_dets_by_class_score(preds, &mut self.s.pred_order);
        self.s.gt_order.clear();
        for (i, t) in truths.iter().enumerate() {
            let ign = coco && outside_coco_area(&t.bbox);
            self.gt_counts[t.class as usize] += u64::from(!ign);
            self.s.gt_order.push((((t.class as u64) << 1) | u64::from(ign), i as u32));
        }
        self.s.gt_order.sort_unstable();

        let (mut pi, mut gi) = (0, 0);
        while pi < self.s.pred_order.len() {
            let class = (self.s.pred_order[pi].0 >> 32) as u32;
            let p_end = pi + self.s.pred_order[pi..].partition_point(|&(k, _)| (k >> 32) as u32 == class);
            while gi < self.s.gt_order.len() && ((self.s.gt_order[gi].0 >> 1) as u32) < class {
                gi += 1;
            }
            let g_end = gi + self.s.gt_order[gi..].partition_point(|&(k, _)| (k >> 1) as u32 == class);
            let g_reg = if coco {
                gi + self.s.gt_order[gi..g_end].partition_point(|&(k, _)| (k & 1) == 0)
            } else {
                g_end
            };
            let n_p = self.cfg.max_dets_per_class.map_or(p_end - pi, |m| (p_end - pi).min(m));
            self.match_class(preds, truths, pi, pi + n_p, gi, g_reg, g_end, class as usize);
            self.num_preds += n_p as u64;
            (pi, gi) = (p_end, g_end);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn match_class(
        &mut self,
        preds: &[Detection],
        truths: &[Truth],
        p0: usize,
        p1: usize,
        g0: usize,
        g_reg: usize,
        g1: usize,
        class: usize,
    ) {
        let (np, ng, n_reg, coco) = (p1 - p0, g1 - g0, g_reg - g0, self.cfg.coco_compatible);
        let all_bits = (1u16 << NUM_IOU_THRESHOLDS) - 1;
        let s = &mut self.s;
        if np == 0 {
            return;
        }
        let out = &mut self.dets[class];
        out.reserve(np);
        if ng == 0 {
            for &(_, pi) in &s.pred_order[p0..p1] {
                let p = &preds[pi as usize];
                let ig = if coco && outside_coco_area(&p.bbox) { all_bits } else { 0 };
                out.push(DetRecord { score: p.score, tp: 0, ig });
            }
            return;
        }
        // Walk detections in score order, with an independent claim bit per IoU threshold.
        // Most rows have zero or one possible match, even in densely labelled images.
        reset_vec(&mut s.matched_at, ng, 0);
        for &(_, pi) in &s.pred_order[p0..p1] {
            let p = &preds[pi as usize];
            s.overlaps.clear();
            for (g, &(_, gi)) in s.gt_order[g0..g1].iter().enumerate() {
                let v = iou_f64(&p.bbox, &truths[gi as usize].bbox);
                if v >= self.thresholds[0] {
                    s.overlaps.push((g, v));
                }
            }
            let (tp, mut ig) = match s.overlaps.as_slice() {
                [] => (0, 0),
                &[(g, v)] => {
                    let eligible = (1u16 << self.thresholds.partition_point(|&t| t <= v)) - 1;
                    let claims = eligible & !s.matched_at[g];
                    s.matched_at[g] |= claims;
                    if g < n_reg { (claims, 0) } else { (0, claims) }
                }
                overlaps => match_multiple(overlaps, &mut s.matched_at, n_reg, &self.thresholds),
            };
            if coco && outside_coco_area(&p.bbox) {
                ig |= !tp & all_bits;
            }
            out.push(DetRecord { score: p.score, tp, ig });
        }
    }

    fn update_confusion(&mut self, preds: &[Detection], truths: &[Truth]) {
        let (nc, stride, conf) = (self.num_classes, self.num_classes + 1, self.cfg.confusion_conf);
        let kept = |p: &Detection| p.score > conf;
        if truths.is_empty() {
            for p in preds.iter().filter(|p| kept(p)) {
                self.confusion[p.class as usize * stride + nc] += 1;
            }
            return;
        }
        let (iou_thr, s) = (self.cfg.confusion_iou, &mut self.s);
        s.pairs.clear();
        for (pi, p) in preds.iter().enumerate().filter(|(_, p)| kept(p)) {
            for (gi, g) in truths.iter().enumerate() {
                let v = crate::boxes::box_iou(&p.bbox, &g.bbox);
                if v > iou_thr {
                    s.pairs.push((v, gi as u32, pi as u32));
                }
            }
        }
        s.pairs.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
        reset_vec(&mut s.gt_matched, truths.len(), false);
        reset_vec(&mut s.pred_used, preds.len(), false);
        for &(_, gi, pi) in &s.pairs {
            let (gi, pi) = (gi as usize, pi as usize);
            if !s.gt_matched[gi] && !s.pred_used[pi] {
                (s.gt_matched[gi], s.pred_used[pi]) = (true, true);
                self.confusion[preds[pi].class as usize * stride + truths[gi].class as usize] += 1;
            }
        }
        for (gi, g) in truths.iter().enumerate() {
            self.confusion[nc * stride + g.class as usize] += u64::from(!s.gt_matched[gi]);
        }
        for (pi, p) in preds.iter().enumerate() {
            self.confusion[p.class as usize * stride + nc] += u64::from(kept(p) && !s.pred_used[pi]);
        }
    }

    /// Fold another evaluator's images into this one.
    ///
    /// # Panics
    /// If class counts or configurations differ.
    pub fn merge(&mut self, other: Evaluator) {
        assert_eq!(self.num_classes, other.num_classes, "Evaluator::merge: class count mismatch");
        assert_eq!(self.cfg, other.cfg, "Evaluator::merge: config mismatch");
        let base_index = self.num_images;
        self.num_images += other.num_images;
        self.num_preds += other.num_preds;
        self.dets.iter_mut().zip(other.dets).for_each(|(a, b)| a.extend(b));
        self.gt_counts.iter_mut().zip(other.gt_counts).for_each(|(a, b)| *a += b);
        self.confusion.iter_mut().zip(other.confusion).for_each(|(a, b)| *a += b);
        self.diagnostics.extend(other.diagnostics.into_iter().map(|mut d| {
            d.image_index += base_index;
            d
        }));
    }

    /// Compute the [`EvalReport`] without consuming the accumulated state.
    pub fn compute(&self) -> EvalReport {
        let (nc, recall_pts) = (self.num_classes, recall_points());
        let per: Vec<Option<ClassEval>> = (0..nc)
            .into_par_iter()
            .map(|c| {
                (self.gt_counts[c] > 0).then(|| class_eval(&self.dets[c], self.gt_counts[c], &recall_pts))
            })
            .collect();
        let evaluated: Vec<(usize, &ClassEval)> =
            per.iter().enumerate().filter_map(|(c, e)| e.as_ref().map(|e| (c, e))).collect();
        let n_eval = evaluated.len();
        let mean = |f: &dyn Fn(&ClassEval) -> f64| -> f32 {
            if n_eval == 0 {
                0.0
            } else {
                (evaluated.iter().map(|(_, e)| f(e)).sum::<f64>() / n_eval as f64) as f32
            }
        };

        let argmax_last = |vals: &[f64]| -> usize {
            vals.iter()
                .enumerate()
                .fold((0, f64::NEG_INFINITY), |(bi, bf), (i, &f)| if f >= bf { (i, f) } else { (bi, bf) })
                .0
        };
        let mean_curve = |f: &dyn Fn(&ClassEval) -> &[f64], len: usize| -> Vec<f64> {
            let mut out = vec![0.0; len];
            for (_, e) in &evaluated {
                for (o, v) in out.iter_mut().zip(f(e)) {
                    *o += v;
                }
            }
            if n_eval > 0 {
                out.iter_mut().for_each(|o| *o /= n_eval as f64);
            }
            out
        };
        let mean_f1 = mean_curve(&|e| &e.f1, NUM_CONF_POINTS);
        let best_i = if n_eval > 0 { argmax_last(&mean_f1) } else { 0 };

        let mut macro_f1_sum = 0.0f64;
        let per_class_thresholds: Vec<ClassThreshold> = evaluated
            .iter()
            .map(|&(c, e)| {
                let ci = argmax_last(&e.f1);
                macro_f1_sum += e.f1[ci];
                ClassThreshold {
                    class: c as u32,
                    best_conf: conf_grid(ci),
                    best_f1: e.f1[ci] as f32,
                    precision: e.p[ci] as f32,
                    recall: e.r[ci] as f32,
                    truths: self.gt_counts[c],
                    preds: self.dets[c].len() as u64,
                }
            })
            .collect();

        let (global_p, global_r, global_f1, global_conf) =
            (mean(&|e| e.p[best_i]), mean(&|e| e.r[best_i]), mean(&|e| e.f1[best_i]), conf_grid(best_i));
        let export =
            |v: &[f64]| -> Vec<f32> { v.iter().step_by(CONF_EXPORT_STEP).map(|&x| x as f32).collect() };
        let to_f32 = |v: &[f64]| -> Vec<f32> { v.iter().map(|&x| x as f32).collect() };

        EvalReport {
            map50: mean(&|e| e.ap[0]),
            map50_95: mean(&|e| e.ap_mean()),
            precision: global_p,
            recall: global_r,
            f1: global_f1,
            best_conf: global_conf,
            map_per_iou: (0..NUM_IOU_THRESHOLDS).map(|t| mean(&|e| e.ap[t])).collect(),
            iou_thresholds: self.thresholds.iter().map(|&t| t as f32).collect(),
            num_images: self.num_images,
            num_truths: self.gt_counts.iter().sum(),
            num_preds: self.num_preds,
            per_class: evaluated
                .iter()
                .map(|&(c, e)| ClassReport {
                    class: c as u32,
                    map50: e.ap[0] as f32,
                    map50_95: e.ap_mean() as f32,
                    precision: e.p[best_i] as f32,
                    recall: e.r[best_i] as f32,
                    f1: e.f1[best_i] as f32,
                    ap: e.ap.iter().map(|&v| v as f32).collect(),
                    truths: self.gt_counts[c],
                    preds: self.dets[c].len() as u64,
                })
                .collect(),
            curves: Curves {
                recall: to_f32(&recall_pts),
                confidence: (0..NUM_CONF_POINTS).step_by(CONF_EXPORT_STEP).map(conf_grid).collect(),
                all: CurveSet {
                    class: None,
                    pr: to_f32(&mean_curve(&|e| &e.pr, NUM_RECALL_POINTS)),
                    precision: export(&mean_curve(&|e| &e.p, NUM_CONF_POINTS)),
                    recall: export(&mean_curve(&|e| &e.r, NUM_CONF_POINTS)),
                    f1: export(&mean_f1),
                },
                per_class: evaluated
                    .iter()
                    .map(|&(c, e)| CurveSet {
                        class: Some(c as u32),
                        pr: to_f32(&e.pr),
                        precision: export(&e.p),
                        recall: export(&e.r),
                        f1: export(&e.f1),
                    })
                    .collect(),
            },
            confusion: ConfusionMatrix {
                num_classes: nc,
                conf: self.cfg.confusion_conf,
                iou: self.cfg.confusion_iou,
                matrix: self.confusion.chunks(nc + 1).map(<[u64]>::to_vec).collect(),
            },
            image_diagnostics: self.diagnostics.clone(),
            thresholds: ThresholdCalibration {
                global: OperatingPoint {
                    best_conf: global_conf,
                    best_f1: global_f1,
                    precision: global_p,
                    recall: global_r,
                },
                per_class: per_class_thresholds,
                macro_f1: if n_eval > 0 { (macro_f1_sum / n_eval as f64) as f32 } else { 0.0 },
            },
        }
    }
}

/// A prediction can claim a different truth at each threshold. Scan in the original
/// order within each group so equal IoUs favour the later truth. Regular truths come first.
fn match_multiple(
    overlaps: &[(usize, f64)],
    matched_at: &mut [u16],
    n_reg: usize,
    thresholds: &[f64; NUM_IOU_THRESHOLDS],
) -> (u16, u16) {
    let max_iou = overlaps.iter().map(|&(_, v)| v).fold(0.0, f64::max);
    let (mut tp, mut ig) = (0, 0);
    for (t, &thr) in thresholds.iter().enumerate() {
        if max_iou < thr {
            break;
        }
        let bit = 1 << t;
        let (mut best, mut m) = (thr, usize::MAX);
        for &(g, v) in overlaps {
            if m < n_reg && g >= n_reg {
                break;
            }
            if v >= best && matched_at[g] & bit == 0 {
                (best, m) = (v, g);
            }
        }
        if m != usize::MAX {
            matched_at[m] |= bit;
            if m < n_reg {
                tp |= bit;
            } else {
                ig |= bit;
            }
        }
    }
    (tp, ig)
}

/// Order-reversing `u32` bijection for every non-NaN `f32`.
#[inline]
pub(crate) fn desc_f32_key(s: f32) -> u32 {
    let b = s.to_bits();
    !(b ^ (((b as i32) >> 31) as u32 | 0x8000_0000))
}

/// Pack non-NaN detections as `((class << 32) | desc_score_key, idx)` and sort into `out` (reusing capacity).
pub(crate) fn sort_dets_by_class_score(dets: &[Detection], out: &mut Vec<(u64, u32)>) {
    out.clear();
    out.extend(
        dets.iter()
            .enumerate()
            .filter(|(_, d)| !d.score.is_nan())
            .map(|(i, d)| (((d.class as u64) << 32) | desc_f32_key(d.score) as u64, i as u32)),
    );
    out.sort_unstable();
}

#[inline]
pub(crate) fn reset_vec<T: Clone>(v: &mut Vec<T>, n: usize, val: T) {
    v.clear();
    v.resize(n, val);
}

#[inline]
fn conf_grid(i: usize) -> f32 {
    i as f32 / (NUM_CONF_POINTS - 1) as f32
}

/// Shared zero-allocation 10-threshold 101-point COCO AP & final recall accumulation over sorted `(tp_bits, ig_bits)`.
pub(crate) fn accumulate_ap(
    records: impl Iterator<Item = (u16, u16)>,
    n_gt: u64,
    recall_pts: &[f64; NUM_RECALL_POINTS],
) -> ([f64; NUM_IOU_THRESHOLDS], [f64; NUM_IOU_THRESHOLDS], [f64; NUM_RECALL_POINTS]) {
    let n = n_gt as f64;
    let (mut tp, mut fp, mut cur_b) =
        ([0u64; NUM_IOU_THRESHOLDS], [0u64; NUM_IOU_THRESHOLDS], [0usize; NUM_IOU_THRESHOLDS]);
    let mut bucket_max = [[0.0f64; NUM_RECALL_POINTS]; NUM_IOU_THRESHOLDS];
    for (tp_bits, ig_bits) in records {
        if tp_bits == 0 && ig_bits == 0 {
            for f in &mut fp {
                *f += 1;
            }
            continue;
        }
        for t in 0..NUM_IOU_THRESHOLDS {
            if (ig_bits >> t) & 1 == 0 {
                if (tp_bits >> t) & 1 == 1 {
                    tp[t] += 1;
                    let tp_f = tp[t] as f64;
                    let rc = tp_f / n;
                    let mut b = cur_b[t];
                    while b + 1 < NUM_RECALL_POINTS && rc >= recall_pts[b + 1] {
                        b += 1;
                    }
                    cur_b[t] = b;
                    let p = tp_f / (tp_f + fp[t] as f64 + f64::EPSILON);
                    if p > bucket_max[t][b] {
                        bucket_max[t][b] = p;
                    }
                } else {
                    fp[t] += 1;
                }
            }
        }
    }
    let (mut ap, mut recall) = ([0.0; NUM_IOU_THRESHOLDS], [0.0; NUM_IOU_THRESHOLDS]);
    for t in 0..NUM_IOU_THRESHOLDS {
        recall[t] = tp[t] as f64 / n;
        let bm = &mut bucket_max[t];
        let mut running = 0.0f64;
        for v in bm.iter_mut().rev() {
            if *v > running {
                running = *v;
            } else {
                *v = running;
            }
        }
        ap[t] = bm.iter().sum::<f64>() / NUM_RECALL_POINTS as f64;
    }
    (ap, recall, bucket_max[0])
}

struct ClassEval {
    ap: [f64; NUM_IOU_THRESHOLDS],
    pr: Vec<f64>,
    p: Vec<f64>,
    r: Vec<f64>,
    f1: Vec<f64>,
}

impl ClassEval {
    fn ap_mean(&self) -> f64 {
        self.ap.iter().sum::<f64>() / NUM_IOU_THRESHOLDS as f64
    }
}

fn class_eval(recs: &[DetRecord], n_gt: u64, recall_pts: &[f64; NUM_RECALL_POINTS]) -> ClassEval {
    let mut sorted = recs.to_vec();
    sorted.sort_by(|a, b| b.score.total_cmp(&a.score));
    let (ap, _, pr50) = accumulate_ap(sorted.iter().map(|d| (d.tp, d.ig)), n_gt, recall_pts);

    let (nd, n_gt_f) = (sorted.len(), n_gt as f64);
    let (mut p, mut r, mut f1) =
        (vec![0.0; NUM_CONF_POINTS], vec![0.0; NUM_CONF_POINTS], vec![0.0; NUM_CONF_POINTS]);
    let (mut j, mut tp, mut n) = (0usize, 0u64, 0u64);
    for i in (0..NUM_CONF_POINTS).rev() {
        let c = conf_grid(i);
        while j < nd && sorted[j].score >= c {
            tp += (sorted[j].tp & 1) as u64;
            n += u64::from(sorted[j].ig & 1 == 0);
            j += 1;
        }
        let (prec, rec) = (if n > 0 { tp as f64 / n as f64 } else { 0.0 }, tp as f64 / n_gt_f);
        (p[i], r[i], f1[i]) =
            (prec, rec, if prec + rec > 0.0 { 2.0 * prec * rec / (prec + rec) } else { 0.0 });
    }
    ClassEval { ap, pr: pr50.to_vec(), p, r, f1 }
}

/// Metrics for one class that has at least one ground truth.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ClassReport {
    /// Class index.
    pub class: u32,
    /// AP at IoU 0.5.
    pub map50: f32,
    /// AP averaged over IoU 0.50:0.05:0.95.
    pub map50_95: f32,
    /// Precision at the report's best-F1 confidence.
    pub precision: f32,
    /// Recall at the report's best-F1 confidence.
    pub recall: f32,
    /// F1 at the report's best-F1 confidence.
    pub f1: f32,
    /// AP at each IoU threshold.
    pub ap: Vec<f32>,
    /// Number of ground truths.
    pub truths: u64,
    /// Number of predictions that entered AP.
    pub preds: u64,
}

/// A family of curves for one class, or the class mean (`class: None`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CurveSet {
    /// Class index, or `None` for the mean over classes.
    pub class: Option<u32>,
    /// Interpolated precision at [`Curves::recall`] (IoU 0.5).
    pub pr: Vec<f32>,
    /// Precision at [`Curves::confidence`] (IoU 0.5).
    pub precision: Vec<f32>,
    /// Recall at [`Curves::confidence`] (IoU 0.5).
    pub recall: Vec<f32>,
    /// F1 at [`Curves::confidence`] (IoU 0.5).
    pub f1: Vec<f32>,
}

/// Curves for charts.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Curves {
    /// The 101 recall points `0.00:0.01:1.00`.
    pub recall: Vec<f32>,
    /// The 101 confidence thresholds `0.00:0.01:1.00`.
    pub confidence: Vec<f32>,
    /// Mean over classes.
    pub all: CurveSet,
    /// One entry per class with ground truth, in class order.
    pub per_class: Vec<CurveSet>,
}

/// Confusion matrix with a background row and column.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ConfusionMatrix {
    /// Number of object classes; the matrix is `(num_classes + 1)²`.
    pub num_classes: usize,
    /// Confidence threshold (`score > conf`).
    pub conf: f32,
    /// IoU threshold (`IoU > iou`).
    pub iou: f32,
    /// `matrix[pred][truth]`, index `num_classes` = background.
    pub matrix: Vec<Vec<u64>>,
}

/// Full evaluation result (`docs/API.md` `val` shape).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EvalReport {
    /// Mean AP at IoU 0.5.
    pub map50: f32,
    /// Mean AP over IoU 0.50:0.05:0.95.
    pub map50_95: f32,
    /// Mean precision at `best_conf`.
    pub precision: f32,
    /// Mean recall at `best_conf`.
    pub recall: f32,
    /// Mean F1 at `best_conf`.
    pub f1: f32,
    /// Confidence threshold maximising class-mean F1 at IoU 0.5.
    pub best_conf: f32,
    /// mAP at each IoU threshold.
    pub map_per_iou: Vec<f32>,
    /// IoU thresholds (`0.50:0.05:0.95`).
    pub iou_thresholds: Vec<f32>,
    /// Images evaluated.
    pub num_images: u64,
    /// Ground-truth boxes evaluated.
    pub num_truths: u64,
    /// Predictions that entered AP.
    pub num_preds: u64,
    /// Per-class metrics for classes with ground truth.
    pub per_class: Vec<ClassReport>,
    /// PR and confidence curves.
    pub curves: Curves,
    /// Confusion matrix.
    pub confusion: ConfusionMatrix,
    /// Per-image error breakdowns when `record_diagnostics` is enabled.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub image_diagnostics: Vec<ImageDiagnostics>,
    /// Global and per-class F1-optimal confidence thresholds.
    #[serde(default)]
    pub thresholds: ThresholdCalibration,
}

impl EvalReport {
    /// Return up to `top_k` failing images (`fp + fn_count > 0`) ranked worst-first.
    pub fn worst_images(&self, top_k: usize) -> Vec<&ImageDiagnostics> {
        rank_worst_images(&self.image_diagnostics, top_k)
    }

    /// Global and per-class F1-optimal confidence threshold calibration.
    pub fn calibrated_thresholds(&self) -> &ThresholdCalibration {
        &self.thresholds
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_util::{det, truth};

    #[test]
    fn greedy_claims_can_change_truth_and_skip_thresholds() {
        let mut ev = Evaluator::new(1);
        let truths = [truth(0, 0., 0., 100., 100.), truth(0, 30., 0., 130., 100.)];
        // The first detection takes A through .60. The next takes B at .50 (IoU 70/130),
        // neither at .55 or .60, and A from .65 on. Equal scores preserve this order.
        ev.add_image(
            &[
                det(0., 0., 60., 100., 0.9, 0),
                det(0., 0., 100., 100., 0.9, 0),
                det(30., 0., 130., 100., 0.8, 0),
            ],
            &truths,
        );
        let bits = |ev: &Evaluator| ev.dets[0].iter().map(|d| d.tp).collect::<Vec<_>>();
        assert_eq!(bits(&ev), [0b111, 0b11_1111_1001, 0b11_1111_1110]);

        // Start a new image. Equal IoUs must leave the earlier truth free for the next box.
        ev.add_image(&[det(15., 0., 115., 100., 0.9, 0), det(0., 0., 60., 100., 0.8, 0)], &truths);
        assert_eq!(&bits(&ev)[3..], &[0b1_1111, 0b111]);
    }

    #[test]
    fn regular_and_ignored_matches_share_one_prediction_across_thresholds() {
        let mut ev = Evaluator::with_config(1, EvalConfig::coco());
        let large = det(0., 0., 120_000., 100_000., 0.9, 0);
        let regular = det(0., 0., 90_000., 100_000., 0.8, 0);
        // The ignored truth comes first in the input and has the higher overlap.
        // At exactly .75 the regular truth still wins. Above .75 the matches swap.
        ev.add_image(
            &[large, regular],
            &[Truth { bbox: large.bbox, class: 0 }, Truth { bbox: regular.bbox, class: 0 }],
        );
        let bits: Vec<_> = ev.dets[0].iter().map(|d| (d.tp, d.ig)).collect();
        let (low, high) = (0b00_0011_1111, 0b11_1100_0000);
        assert_eq!(bits, [(low, high), (high, low)]);
    }

    #[test]
    fn thresholds_and_desc_f32_key_ordering() {
        let (t, r) = (iou_thresholds(), recall_points());
        assert_eq!((t[0], t[1], t[8], t[9]), (0.5, 0.55, 0.8999999999999999, 0.95));
        assert_eq!((r[7], r[35], r[100]), (0.07, 0.35000000000000003, 1.0));
        let vals = [
            f32::INFINITY,
            f32::MAX,
            100.0,
            1.0,
            f32::MIN_POSITIVE,
            f32::from_bits(1),
            0.0,
            -0.0,
            -f32::from_bits(1),
            -f32::MIN_POSITIVE,
            -1.0,
            -100.0,
            f32::MIN,
            f32::NEG_INFINITY,
        ];
        for w in vals.windows(2) {
            assert_eq!(w[1].total_cmp(&w[0]), std::cmp::Ordering::Less);
            assert!(desc_f32_key(w[0]) < desc_f32_key(w[1]));
        }
    }
}
