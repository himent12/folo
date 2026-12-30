//! Per-image COCO matching, confusion-matrix accumulation, and parallel chunk sinks for [`super::Evaluator`].

use crate::boxes::iou_f64;
use crate::eval::{ImageDiagnostics, diagnose_image};
use crate::nms::Detection;

use super::{
    DetRecord, EvalConfig, NUM_IOU_THRESHOLDS, Truth, outside_coco_area, reset_vec, sort_dets_by_class_score,
};

#[derive(Clone, Copy, Debug)]
struct CachedGt {
    g: u32,
    x1: f64,
    y1: f64,
    x2: f64,
    y2: f64,
    area: f64,
}

#[derive(Clone, Copy, Debug)]
struct ConfGt {
    gi: u32,
    x1: f32,
    y1: f32,
    x2: f32,
    y2: f32,
    area: f32,
}

/// Reusable per-worker scratch buffers for allocation-free per-image matching.
#[derive(Clone, Debug, Default)]
pub(super) struct EvalScratch {
    pred_order: Vec<(u64, u32)>,
    gt_order: Vec<(u64, u32)>,
    gt_cache: Vec<CachedGt>,
    overlaps: Vec<(usize, f64)>,
    matched_at: Vec<u16>,
    kept_preds: Vec<u32>,
    conf_gts: Vec<ConfGt>,
    gt_matched: Vec<bool>,
    pairs: Vec<(f32, u32, u32)>,
    pred_used: Vec<bool>,
}

pub(super) trait EvalSink {
    fn push_diag(&mut self, diag: ImageDiagnostics);
    fn inc_confusion(&mut self, idx: usize);
    fn inc_gt(&mut self, class: usize);
    fn reserve_dets(&mut self, class: usize, additional: usize);
    fn push_det(&mut self, class: usize, rec: DetRecord);
    fn add_preds(&mut self, n: u64);
}

pub(super) struct DirectSink<'a> {
    pub(super) num_preds: &'a mut u64,
    pub(super) dets: &'a mut [Vec<DetRecord>],
    pub(super) gt_counts: &'a mut [u64],
    pub(super) confusion: &'a mut [u64],
    pub(super) diagnostics: &'a mut Vec<ImageDiagnostics>,
}

impl EvalSink for DirectSink<'_> {
    #[inline]
    fn push_diag(&mut self, diag: ImageDiagnostics) {
        self.diagnostics.push(diag);
    }
    #[inline]
    fn inc_confusion(&mut self, idx: usize) {
        self.confusion[idx] += 1;
    }
    #[inline]
    fn inc_gt(&mut self, class: usize) {
        self.gt_counts[class] += 1;
    }
    #[inline]
    fn reserve_dets(&mut self, class: usize, additional: usize) {
        self.dets[class].reserve(additional);
    }
    #[inline]
    fn push_det(&mut self, class: usize, rec: DetRecord) {
        self.dets[class].push(rec);
    }
    #[inline]
    fn add_preds(&mut self, n: u64) {
        *self.num_preds += n;
    }
}

/// Sparse per-chunk accumulation buffer folded back into [`super::Evaluator`] in exact input order.
#[derive(Default)]
pub(super) struct ChunkAccum {
    pub(super) num_preds: u64,
    pub(super) dets: Vec<(u32, DetRecord)>,
    pub(super) gt_classes: Vec<u32>,
    pub(super) confusion_hits: Vec<usize>,
    pub(super) diagnostics: Vec<ImageDiagnostics>,
}

impl EvalSink for ChunkAccum {
    #[inline]
    fn push_diag(&mut self, diag: ImageDiagnostics) {
        self.diagnostics.push(diag);
    }
    #[inline]
    fn inc_confusion(&mut self, idx: usize) {
        self.confusion_hits.push(idx);
    }
    #[inline]
    fn inc_gt(&mut self, class: usize) {
        self.gt_classes.push(class as u32);
    }
    #[inline]
    fn reserve_dets(&mut self, _class: usize, additional: usize) {
        self.dets.reserve(additional);
    }
    #[inline]
    fn push_det(&mut self, class: usize, rec: DetRecord) {
        self.dets.push((class as u32, rec));
    }
    #[inline]
    fn add_preds(&mut self, n: u64) {
        self.num_preds += n;
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn eval_one_image(
    nc: usize,
    cfg: &EvalConfig,
    thresholds: &[f64; NUM_IOU_THRESHOLDS],
    image_index: u64,
    image_id: Option<String>,
    preds: &[Detection],
    truths: &[Truth],
    s: &mut EvalScratch,
    sink: &mut impl EvalSink,
) {
    assert!(preds.iter().all(|p| (p.class as usize) < nc), "Evaluator: prediction class >= num_classes {nc}");
    assert!(truths.iter().all(|t| (t.class as usize) < nc), "Evaluator: truth class >= num_classes {nc}");
    if cfg.record_diagnostics {
        sink.push_diag(diagnose_image(
            image_index,
            image_id,
            preds,
            truths,
            cfg.diag_conf,
            cfg.diag_tp_iou,
            cfg.diag_bg_iou,
            cfg.coco_compatible,
        ));
    }
    update_confusion_into(nc, cfg, preds, truths, s, sink);

    let coco = cfg.coco_compatible;
    sort_dets_by_class_score(preds, &mut s.pred_order);
    s.gt_order.clear();
    for (i, t) in truths.iter().enumerate() {
        let ign = coco && outside_coco_area(&t.bbox);
        if !ign {
            sink.inc_gt(t.class as usize);
        }
        s.gt_order.push((((t.class as u64) << 1) | u64::from(ign), i as u32));
    }
    if s.gt_order.len() > 1 {
        s.gt_order.sort_unstable();
    }

    let (mut pi, mut gi) = (0, 0);
    while pi < s.pred_order.len() {
        let class = (s.pred_order[pi].0 >> 32) as u32;
        // A class has a few detections of an image, so scanning them beats a binary search over the rest.
        let p_end = pi + s.pred_order[pi..].iter().take_while(|&&(k, _)| (k >> 32) as u32 == class).count();
        while gi < s.gt_order.len() && ((s.gt_order[gi].0 >> 1) as u32) < class {
            gi += 1;
        }
        let g_end = gi + s.gt_order[gi..].iter().take_while(|&&(k, _)| (k >> 1) as u32 == class).count();
        let g_reg =
            if coco { gi + s.gt_order[gi..g_end].partition_point(|&(k, _)| (k & 1) == 0) } else { g_end };
        let n_p = cfg.max_dets_per_class.map_or(p_end - pi, |m| (p_end - pi).min(m));
        match_class_into(
            cfg,
            thresholds,
            preds,
            truths,
            pi,
            pi + n_p,
            gi,
            g_reg,
            g_end,
            class as usize,
            s,
            sink,
        );
        sink.add_preds(n_p as u64);
        (pi, gi) = (p_end, g_end);
    }
}

#[allow(clippy::too_many_arguments)]
fn match_class_into(
    cfg: &EvalConfig,
    thresholds: &[f64; NUM_IOU_THRESHOLDS],
    preds: &[Detection],
    truths: &[Truth],
    p0: usize,
    p1: usize,
    g0: usize,
    g_reg: usize,
    g1: usize,
    class: usize,
    s: &mut EvalScratch,
    sink: &mut impl EvalSink,
) {
    let (np, ng, n_reg, coco) = (p1 - p0, g1 - g0, g_reg - g0, cfg.coco_compatible);
    let all_bits = (1u16 << NUM_IOU_THRESHOLDS) - 1;
    if np == 0 {
        return;
    }
    sink.reserve_dets(class, np);
    if ng == 0 {
        for &(_, pi) in &s.pred_order[p0..p1] {
            let p = &preds[pi as usize];
            let ig = if coco && outside_coco_area(&p.bbox) { all_bits } else { 0 };
            sink.push_det(class, DetRecord { score: p.score, tp: 0, ig });
        }
        return;
    }
    let thr0 = thresholds[0];
    // Fast path for the common 1-truth or 1-pred class: avoid building `gt_cache` and use direct
    // `f32` AABB early-reject before `iou_f64`.
    if ng == 1 || np == 1 {
        reset_vec(&mut s.matched_at, ng, 0);
        for &(_, pi) in &s.pred_order[p0..p1] {
            let p = &preds[pi as usize];
            let pb = &p.bbox;
            s.overlaps.clear();
            for (g, &(_, gi)) in s.gt_order[g0..g1].iter().enumerate() {
                let gb = &truths[gi as usize].bbox;
                if pb.x2 > gb.x1 && gb.x2 > pb.x1 && pb.y2 > gb.y1 && gb.y2 > pb.y1 {
                    let v = iou_f64(pb, gb);
                    if v >= thr0 {
                        s.overlaps.push((g, v));
                    }
                }
            }
            let (tp, mut ig) = match s.overlaps.as_slice() {
                [] => (0, 0),
                &[(g, v)] => {
                    let eligible = (1u16 << thresholds.partition_point(|&t| t <= v)) - 1;
                    let claims = eligible & !s.matched_at[g];
                    s.matched_at[g] |= claims;
                    if g < n_reg { (claims, 0) } else { (0, claims) }
                }
                overlaps => match_multiple(overlaps, &mut s.matched_at, n_reg, thresholds),
            };
            if coco && outside_coco_area(pb) {
                ig |= !tp & all_bits;
            }
            sink.push_det(class, DetRecord { score: p.score, tp, ig });
        }
        return;
    }
    s.gt_cache.clear();
    for (g, &(_, gi)) in s.gt_order[g0..g1].iter().enumerate() {
        let b = &truths[gi as usize].bbox;
        if b.is_finite() && b.x2 > b.x1 && b.y2 > b.y1 {
            let (x1, y1, x2, y2) = (b.x1 as f64, b.y1 as f64, b.x2 as f64, b.y2 as f64);
            s.gt_cache.push(CachedGt { g: g as u32, x1, y1, x2, y2, area: (x2 - x1) * (y2 - y1) });
        }
    }
    if s.gt_cache.is_empty() {
        for &(_, pi) in &s.pred_order[p0..p1] {
            let p = &preds[pi as usize];
            let ig = if coco && outside_coco_area(&p.bbox) { all_bits } else { 0 };
            sink.push_det(class, DetRecord { score: p.score, tp: 0, ig });
        }
        return;
    }
    // Walk detections in score order, with an independent claim bit per IoU threshold.
    // Most rows have zero or one possible match, even in densely labelled images.
    reset_vec(&mut s.matched_at, ng, 0);
    for &(_, pi) in &s.pred_order[p0..p1] {
        let p = &preds[pi as usize];
        let pb = &p.bbox;
        s.overlaps.clear();
        if pb.is_finite() && pb.x2 > pb.x1 && pb.y2 > pb.y1 {
            let (ax1, ay1, ax2, ay2) = (pb.x1 as f64, pb.y1 as f64, pb.x2 as f64, pb.y2 as f64);
            let area_a = (ax2 - ax1) * (ay2 - ay1);
            for gt in &s.gt_cache {
                if ax2 <= gt.x1 || gt.x2 <= ax1 || ay2 <= gt.y1 || gt.y2 <= ay1 {
                    continue;
                }
                let w = ax2.min(gt.x2) - ax1.max(gt.x1);
                let h = ay2.min(gt.y2) - ay1.max(gt.y1);
                if w > 0.0 && h > 0.0 {
                    let inter = w * h;
                    let union = area_a + gt.area - inter;
                    let v = if union > 0.0 { (inter / union).min(1.0) } else { 0.0 };
                    if v >= thr0 {
                        s.overlaps.push((gt.g as usize, v));
                    }
                }
            }
        }
        let (tp, mut ig) = match s.overlaps.as_slice() {
            [] => (0, 0),
            &[(g, v)] => {
                let eligible = (1u16 << thresholds.partition_point(|&t| t <= v)) - 1;
                let claims = eligible & !s.matched_at[g];
                s.matched_at[g] |= claims;
                if g < n_reg { (claims, 0) } else { (0, claims) }
            }
            overlaps => match_multiple(overlaps, &mut s.matched_at, n_reg, thresholds),
        };
        if coco && outside_coco_area(pb) {
            ig |= !tp & all_bits;
        }
        sink.push_det(class, DetRecord { score: p.score, tp, ig });
    }
}

fn update_confusion_into(
    nc: usize,
    cfg: &EvalConfig,
    preds: &[Detection],
    truths: &[Truth],
    s: &mut EvalScratch,
    sink: &mut impl EvalSink,
) {
    let (stride, conf) = (nc + 1, cfg.confusion_conf);
    s.kept_preds.clear();
    for (pi, p) in preds.iter().enumerate() {
        if p.score > conf {
            s.kept_preds.push(pi as u32);
        }
    }
    if s.kept_preds.is_empty() {
        for g in truths {
            sink.inc_confusion(nc * stride + g.class as usize);
        }
        return;
    }
    if truths.is_empty() {
        for &pi in &s.kept_preds {
            sink.inc_confusion(preds[pi as usize].class as usize * stride + nc);
        }
        return;
    }
    let iou_thr = cfg.confusion_iou;
    s.pairs.clear();
    if iou_thr >= 0.0 {
        if s.kept_preds.len() == 1 || truths.len() == 1 {
            for (ki, &pi) in s.kept_preds.iter().enumerate() {
                let pb = &preds[pi as usize].bbox;
                for (gi, g) in truths.iter().enumerate() {
                    let gb = &g.bbox;
                    if pb.x2 > gb.x1 && gb.x2 > pb.x1 && pb.y2 > gb.y1 && gb.y2 > pb.y1 {
                        let v = crate::boxes::box_iou(pb, gb);
                        if v > iou_thr {
                            s.pairs.push((v, gi as u32, ki as u32));
                        }
                    }
                }
            }
        } else {
            s.conf_gts.clear();
            for (gi, g) in truths.iter().enumerate() {
                let b = &g.bbox;
                if b.is_finite() && b.x2 > b.x1 && b.y2 > b.y1 {
                    s.conf_gts.push(ConfGt {
                        gi: gi as u32,
                        x1: b.x1,
                        y1: b.y1,
                        x2: b.x2,
                        y2: b.y2,
                        area: (b.x2 - b.x1) * (b.y2 - b.y1),
                    });
                }
            }
            if !s.conf_gts.is_empty() {
                for (ki, &pi) in s.kept_preds.iter().enumerate() {
                    let pb = &preds[pi as usize].bbox;
                    if !(pb.is_finite() && pb.x2 > pb.x1 && pb.y2 > pb.y1) {
                        continue;
                    }
                    let (px1, py1, px2, py2) = (pb.x1, pb.y1, pb.x2, pb.y2);
                    let p_area = (px2 - px1) * (py2 - py1);
                    for g in &s.conf_gts {
                        if px2 <= g.x1 || g.x2 <= px1 || py2 <= g.y1 || g.y2 <= py1 {
                            continue;
                        }
                        let inter = (px2.min(g.x2) - px1.max(g.x1)) * (py2.min(g.y2) - py1.max(g.y1));
                        let union = p_area + g.area - inter;
                        let v = if union > 0.0 { inter / union } else { 0.0 };
                        if v > iou_thr {
                            s.pairs.push((v, g.gi, ki as u32));
                        }
                    }
                }
            }
        }
    } else {
        for (ki, &pi) in s.kept_preds.iter().enumerate() {
            let p = &preds[pi as usize];
            for (gi, g) in truths.iter().enumerate() {
                let v = crate::boxes::box_iou(&p.bbox, &g.bbox);
                if v > iou_thr {
                    s.pairs.push((v, gi as u32, ki as u32));
                }
            }
        }
    }
    if s.pairs.is_empty() {
        for g in truths {
            sink.inc_confusion(nc * stride + g.class as usize);
        }
        for &pi in &s.kept_preds {
            sink.inc_confusion(preds[pi as usize].class as usize * stride + nc);
        }
        return;
    }
    if s.pairs.len() > 1 {
        s.pairs.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
    }
    reset_vec(&mut s.gt_matched, truths.len(), false);
    reset_vec(&mut s.pred_used, s.kept_preds.len(), false);
    for &(_, gi, ki) in &s.pairs {
        let (gi, ki) = (gi as usize, ki as usize);
        if !s.gt_matched[gi] && !s.pred_used[ki] {
            (s.gt_matched[gi], s.pred_used[ki]) = (true, true);
            let pi = s.kept_preds[ki] as usize;
            sink.inc_confusion(preds[pi].class as usize * stride + truths[gi].class as usize);
        }
    }
    for (gi, g) in truths.iter().enumerate() {
        if !s.gt_matched[gi] {
            sink.inc_confusion(nc * stride + g.class as usize);
        }
    }
    for (ki, &pi) in s.kept_preds.iter().enumerate() {
        if !s.pred_used[ki] {
            sink.inc_confusion(preds[pi as usize].class as usize * stride + nc);
        }
    }
}

/// A prediction can claim a different truth at each threshold. Scan in the original
/// order within each group so equal IoUs favour the later truth. Regular truths come first.
pub(super) fn match_multiple(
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
