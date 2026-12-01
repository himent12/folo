//! Full pycocotools `COCOeval` (bbox): crowd regions, small/medium/large area buckets, and `maxDets = 1/10/100`.

use crate::boxes::Xyxy;
use crate::metrics::{NUM_IOU_THRESHOLDS, accumulate_ap, desc_f32_key, iou_thresholds, recall_points};
use crate::nms::Detection;
use rayon::prelude::*;
use serde::Serialize;

/// pycocotools' area ranges, `[lo, hi]` inclusive: all, small, medium, large.
pub const AREA_RANGES: [(&str, f64, f64); 4] =
    [("all", 0.0, 1e10), ("small", 0.0, 1024.0), ("medium", 1024.0, 9216.0), ("large", 9216.0, 1e10)];
/// pycocotools' `maxDets`.
pub const MAX_DETS: [usize; 3] = [1, 10, 100];
const NA: usize = AREA_RANGES.len();
const ALL_BITS: u16 = (1 << NUM_IOU_THRESHOLDS) - 1;

/// One ground-truth annotation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CocoTruth {
    /// COCO `[x, y, w, h]` box in `f64` (exact annotation numbers).
    pub xywh: [f64; 4],
    /// Class index.
    pub class: u32,
    /// Annotation area (COCO segmentation area) used for area buckets.
    pub area: f64,
    /// Crowd region (`iscrowd: 1`).
    pub iscrowd: bool,
}

impl CocoTruth {
    /// A regular (non-crowd) truth from an `xyxy` box, whose area is its box area.
    pub fn from_box(b: Xyxy, class: u32) -> Self {
        let (x, y) = (b.x1 as f64, b.y1 as f64);
        let (w, h) = (b.x2 as f64 - x, b.y2 as f64 - y);
        CocoTruth { xywh: [x, y, w, h], class, area: w * h, iscrowd: false }
    }
}

#[inline]
fn box_area(b: &Xyxy) -> f64 {
    (b.x2 as f64 - b.x1 as f64) * (b.y2 as f64 - b.y1 as f64)
}

#[inline]
fn in_range(area: f64, a: usize) -> bool {
    let (_, lo, hi) = AREA_RANGES[a];
    !(area < lo || area > hi)
}

#[derive(Clone, Copy, Debug)]
struct Rec {
    score: f32,
    rank: u16,
    image: u64,
    tp: [u16; NA],
    ig: [u16; NA],
}

#[derive(Clone, Debug, Default)]
struct CocoScratch {
    d_order: Vec<(u64, u32)>,
    g_order: Vec<(u32, u32)>,
    ious: Vec<f64>,
    gt_order: Vec<usize>,
    gt_ignored: Vec<bool>,
    gt_matched: Vec<bool>,
}

/// Accumulates images for full pycocotools `COCOeval`; [`CocoEval::compute`] returns [`CocoStats`].
#[derive(Clone, Debug)]
pub struct CocoEval {
    num_classes: usize,
    thresholds: [f64; NUM_IOU_THRESHOLDS],
    max_dets: usize,
    num_images: u64,
    num_dets: u64,
    num_crowd: u64,
    recs: Vec<Vec<Rec>>,
    npig: Vec<[u64; NA]>,
    s: CocoScratch,
}

/// Per-class AP (area "all", `maxDets = 100`).
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct CocoClassStats {
    /// Class index.
    pub class: u32,
    /// Regular (non-crowd) truths.
    pub truths: u64,
    /// AP at IoU 0.50:0.05:0.95.
    pub ap: f64,
    /// AP at IoU 0.5.
    pub ap50: f64,
}

/// `COCOeval.summarize()`'s twelve numbers (`-1` when nothing qualifies), plus per-class AP.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct CocoStats {
    /// AP @[IoU=0.50:0.95 | area=all | maxDets=100].
    pub ap: f64,
    /// AP @[IoU=0.50 | area=all | maxDets=100].
    pub ap50: f64,
    /// AP @[IoU=0.75 | area=all | maxDets=100].
    pub ap75: f64,
    /// AP @[IoU=0.50:0.95 | area=small | maxDets=100].
    pub ap_small: f64,
    /// AP @[IoU=0.50:0.95 | area=medium | maxDets=100].
    pub ap_medium: f64,
    /// AP @[IoU=0.50:0.95 | area=large | maxDets=100].
    pub ap_large: f64,
    /// AR @[IoU=0.50:0.95 | area=all | maxDets=1].
    pub ar1: f64,
    /// AR @[IoU=0.50:0.95 | area=all | maxDets=10].
    pub ar10: f64,
    /// AR @[IoU=0.50:0.95 | area=all | maxDets=100].
    pub ar100: f64,
    /// AR @[IoU=0.50:0.95 | area=small | maxDets=100].
    pub ar_small: f64,
    /// AR @[IoU=0.50:0.95 | area=medium | maxDets=100].
    pub ar_medium: f64,
    /// AR @[IoU=0.50:0.95 | area=large | maxDets=100].
    pub ar_large: f64,
    /// Images evaluated.
    pub images: u64,
    /// Regular truths (area "all").
    pub truths: u64,
    /// Crowd regions.
    pub crowd: u64,
    /// Detections that entered evaluation.
    pub detections: u64,
    /// Classes with at least one regular truth.
    pub per_class: Vec<CocoClassStats>,
}

impl CocoStats {
    /// The twelve numbers in `COCOeval.stats` order.
    pub fn as_array(&self) -> [f64; 12] {
        [
            self.ap,
            self.ap50,
            self.ap75,
            self.ap_small,
            self.ap_medium,
            self.ap_large,
            self.ar1,
            self.ar10,
            self.ar100,
            self.ar_small,
            self.ar_medium,
            self.ar_large,
        ]
    }

    /// `COCOeval.summarize()`'s printout.
    pub fn summary(&self) -> String {
        let (ap, ar) = ("Average Precision (AP)", "Average Recall    (AR)");
        let rows = [
            (ap, "0.50:0.95", "all", 100),
            (ap, "0.50     ", "all", 100),
            (ap, "0.75     ", "all", 100),
            (ap, "0.50:0.95", "small", 100),
            (ap, "0.50:0.95", "medium", 100),
            (ap, "0.50:0.95", "large", 100),
            (ar, "0.50:0.95", "all", 1),
            (ar, "0.50:0.95", "all", 10),
            (ar, "0.50:0.95", "all", 100),
            (ar, "0.50:0.95", "small", 100),
            (ar, "0.50:0.95", "medium", 100),
            (ar, "0.50:0.95", "large", 100),
        ];
        rows.iter()
            .zip(self.as_array())
            .map(|((h, iou, area, md), v)| {
                format!(" {h} @[ IoU={iou} | area={area:>6} | maxDets={md:>3} ] = {v:.3}\n")
            })
            .collect()
    }
}

impl CocoEval {
    /// An evaluator for `num_classes` classes.
    pub fn new(num_classes: usize) -> Self {
        CocoEval {
            num_classes,
            thresholds: iou_thresholds(),
            max_dets: *MAX_DETS.last().unwrap(),
            num_images: 0,
            num_dets: 0,
            num_crowd: 0,
            recs: vec![Vec::new(); num_classes],
            npig: vec![[0; NA]; num_classes],
            s: CocoScratch::default(),
        }
    }

    /// Number of images added so far.
    pub fn num_images(&self) -> u64 {
        self.num_images
    }

    /// Add one image (`image` orders equal-score ties across images; NaN-scored detections are ignored).
    ///
    /// # Panics
    /// If a class index is `>= num_classes`.
    pub fn add_image(&mut self, image: u64, dets: &[Detection], truths: &[CocoTruth]) {
        let nc = self.num_classes;
        for d in dets {
            assert!((d.class as usize) < nc, "CocoEval: detection class {} >= num_classes {nc}", d.class);
        }
        for t in truths {
            assert!((t.class as usize) < nc, "CocoEval: truth class {} >= num_classes {nc}", t.class);
        }
        self.num_images += 1;
        for t in truths {
            if t.iscrowd {
                self.num_crowd += 1;
            } else {
                for (a, n) in self.npig[t.class as usize].iter_mut().enumerate() {
                    if in_range(t.area, a) {
                        *n += 1;
                    }
                }
            }
        }
        self.s.d_order.clear();
        for (i, d) in dets.iter().enumerate() {
            if !d.score.is_nan() {
                self.s.d_order.push((((d.class as u64) << 32) | desc_f32_key(d.score) as u64, i as u32));
            }
        }
        self.s.d_order.sort_unstable();
        self.s.g_order.clear();
        self.s.g_order.extend(truths.iter().enumerate().map(|(i, t)| (t.class, i as u32)));
        self.s.g_order.sort_unstable();

        let (mut di, mut gi) = (0, 0);
        while di < self.s.d_order.len() {
            let class = (self.s.d_order[di].0 >> 32) as u32;
            let d_end = di + self.s.d_order[di..].partition_point(|&(k, _)| (k >> 32) as u32 == class);
            while gi < self.s.g_order.len() && self.s.g_order[gi].0 < class {
                gi += 1;
            }
            let g_end = gi + self.s.g_order[gi..].partition_point(|&(c, _)| c == class);
            let n_d = (d_end - di).min(self.max_dets);
            self.match_class(image, dets, truths, di, di + n_d, gi, g_end, class as usize);
            self.num_dets += n_d as u64;
            (di, gi) = (d_end, g_end);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn match_class(
        &mut self,
        image: u64,
        dets: &[Detection],
        truths: &[CocoTruth],
        d0: usize,
        d1: usize,
        g0: usize,
        g1: usize,
        class: usize,
    ) {
        let (nd, ng, s) = (d1 - d0, g1 - g0, &mut self.s);
        let (d_idx, g_idx) = (&s.d_order[d0..d1], &s.g_order[g0..g1]);
        let base = self.recs[class].len();
        self.recs[class].reserve(nd);
        if ng == 0 {
            for (k, &(_, di)) in d_idx.iter().enumerate() {
                let d = &dets[di as usize];
                let area = box_area(&d.bbox);
                let ig = std::array::from_fn(|a| if in_range(area, a) { 0 } else { ALL_BITS });
                self.recs[class].push(Rec { score: d.score, rank: k as u16, image, tp: [0; NA], ig });
            }
            return;
        }
        s.ious.clear();
        let (mut max_iou, mut has_nan) = (0.0f64, false);
        for &(_, di) in d_idx {
            let db = &dets[di as usize].bbox;
            for &(_, gi) in g_idx {
                let g = &truths[gi as usize];
                let v = iou_crowd(db, &g.xywh, g.iscrowd);
                if v.is_nan() {
                    has_nan = true
                } else {
                    max_iou = max_iou.max(v)
                };
                s.ious.push(v);
            }
        }
        for (k, &(_, di)) in d_idx.iter().enumerate() {
            self.recs[class].push(Rec {
                score: dets[di as usize].score,
                rank: k as u16,
                image,
                tp: [0; NA],
                ig: [0; NA],
            });
        }
        let recs = &mut self.recs[class][base..base + nd];
        s.gt_ignored.resize(ng, false);
        s.gt_matched.resize(ng, false);
        let can_match_any = has_nan || max_iou >= self.thresholds[0].min(1.0 - 1e-10);
        for a in 0..NA {
            if can_match_any {
                for (g, &(_, gi)) in g_idx.iter().enumerate() {
                    let t = &truths[gi as usize];
                    s.gt_ignored[g] = t.iscrowd || !in_range(t.area, a);
                }
                s.gt_order.clear();
                s.gt_order.extend((0..ng).filter(|&g| !s.gt_ignored[g]));
                s.gt_order.extend((0..ng).filter(|&g| s.gt_ignored[g]));
                for (t, &thr) in self.thresholds.iter().enumerate() {
                    let thr_cap = thr.min(1.0 - 1e-10);
                    if !has_nan && max_iou < thr_cap {
                        break;
                    }
                    s.gt_matched.fill(false);
                    for (d, rec) in recs.iter_mut().enumerate() {
                        let row = &s.ious[d * ng..(d + 1) * ng];
                        let (mut best, mut m) = (thr_cap, usize::MAX);
                        for &g in &s.gt_order {
                            if s.gt_matched[g] && !truths[g_idx[g].1 as usize].iscrowd {
                                continue;
                            }
                            if m != usize::MAX && !s.gt_ignored[m] && s.gt_ignored[g] {
                                break;
                            }
                            let v = row[g];
                            if v < best {
                                continue;
                            }
                            best = v;
                            m = g;
                        }
                        if m != usize::MAX {
                            s.gt_matched[m] = true;
                            if s.gt_ignored[m] {
                                rec.ig[a] |= 1 << t
                            } else {
                                rec.tp[a] |= 1 << t
                            };
                        }
                    }
                }
            }
            for (rec, &(_, di)) in recs.iter_mut().zip(d_idx) {
                if !in_range(box_area(&dets[di as usize].bbox), a) {
                    rec.ig[a] |= !(rec.tp[a] | rec.ig[a]) & ALL_BITS;
                }
            }
        }
    }

    /// Fold another evaluator's images into this one.
    ///
    /// # Panics
    /// If the class counts differ.
    pub fn merge(&mut self, other: CocoEval) {
        assert_eq!(self.num_classes, other.num_classes, "CocoEval::merge: class count mismatch");
        self.num_images += other.num_images;
        self.num_dets += other.num_dets;
        self.num_crowd += other.num_crowd;
        for (a, b) in self.recs.iter_mut().zip(other.recs) {
            a.extend(b);
        }
        for (a, b) in self.npig.iter_mut().zip(other.npig) {
            for (x, y) in a.iter_mut().zip(b) {
                *x += y;
            }
        }
    }

    /// `accumulate` + `summarize`.
    pub fn compute(&self) -> CocoStats {
        let recall_pts = recall_points();
        type Cell = Option<([f64; NUM_IOU_THRESHOLDS], [f64; NUM_IOU_THRESHOLDS])>;
        let per: Vec<[[Cell; MAX_DETS.len()]; NA]> = (0..self.num_classes)
            .into_par_iter()
            .map(|c| {
                let mut sorted = self.recs[c].clone();
                sorted.sort_by(|x, y| {
                    y.score.total_cmp(&x.score).then(x.image.cmp(&y.image)).then(x.rank.cmp(&y.rank))
                });
                std::array::from_fn(|a| {
                    std::array::from_fn(|m| {
                        let (used, npig) = (a == 0 || m == MAX_DETS.len() - 1, self.npig[c][a]);
                        (used && npig > 0).then(|| {
                            let md = MAX_DETS[m];
                            let (ap, rc, _) = accumulate_ap(
                                sorted.iter().filter(|r| (r.rank as usize) < md).map(|r| (r.tp[a], r.ig[a])),
                                npig,
                                &recall_pts,
                            );
                            (ap, rc)
                        })
                    })
                })
            })
            .collect();
        let mean = |f: &dyn Fn(&[[Cell; 3]; NA]) -> Option<f64>| -> f64 {
            let (sum, count) = per.iter().filter_map(f).fold((0.0f64, 0usize), |(s, n), v| (s + v, n + 1));
            if count == 0 { -1.0 } else { sum / count as f64 }
        };
        let avg = |x: &[f64; NUM_IOU_THRESHOLDS]| x.iter().sum::<f64>() / NUM_IOU_THRESHOLDS as f64;
        let ap = |a: usize| mean(&|p| p[a][2].as_ref().map(|(pr, _)| avg(pr)));
        let ap_t = |t: usize| mean(&|p| p[0][2].as_ref().map(|(pr, _)| pr[t]));
        let ar = |a: usize, m: usize| mean(&|p| p[a][m].as_ref().map(|(_, rc)| avg(rc)));
        let per_class = per
            .iter()
            .enumerate()
            .filter_map(|(c, p)| {
                p[0][2].as_ref().map(|(pr, _)| CocoClassStats {
                    class: c as u32,
                    truths: self.npig[c][0],
                    ap: avg(pr),
                    ap50: pr[0],
                })
            })
            .collect();
        CocoStats {
            ap: ap(0),
            ap50: ap_t(0),
            ap75: ap_t(5),
            ap_small: ap(1),
            ap_medium: ap(2),
            ap_large: ap(3),
            ar1: ar(0, 0),
            ar10: ar(0, 1),
            ar100: ar(0, 2),
            ar_small: ar(1, 2),
            ar_medium: ar(2, 2),
            ar_large: ar(3, 2),
            images: self.num_images,
            truths: self.npig.iter().map(|n| n[0]).sum(),
            crowd: self.num_crowd,
            detections: self.num_dets,
            per_class,
        }
    }
}

#[inline]
fn iou_crowd(d: &Xyxy, g: &[f64; 4], crowd: bool) -> f64 {
    let (dx, dy) = (d.x1 as f64, d.y1 as f64);
    let (dw, dh) = (d.x2 as f64 - dx, d.y2 as f64 - dy);
    let [gx, gy, gw, gh] = *g;
    let (w, h) = ((dw + dx).min(gw + gx) - dx.max(gx), (dh + dy).min(gh + gy) - dy.max(gy));
    if w <= 0.0 || h <= 0.0 {
        return 0.0;
    }
    let (inter, da) = (w * h, dw * dh);
    inter / if crowd { da } else { da + gw * gh - inter }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn det(x1: f32, y1: f32, x2: f32, y2: f32, score: f32, class: u32) -> Detection {
        Detection { bbox: Xyxy::new(x1, y1, x2, y2), score, class }
    }

    #[test]
    fn buckets_crowd_f64_empty_and_merge() {
        let boxes = [
            Xyxy::new(0., 0., 20., 20.),
            Xyxy::new(100., 100., 150., 150.),
            Xyxy::new(300., 300., 500., 500.),
        ];
        let truths: Vec<CocoTruth> = boxes.iter().map(|&b| CocoTruth::from_box(b, 0)).collect();
        let dets: Vec<Detection> = boxes
            .iter()
            .enumerate()
            .map(|(i, b)| det(b.x1, b.y1, b.x2, b.y2, 0.9 - i as f32 * 0.1, 0))
            .collect();
        let mut ev = CocoEval::new(1);
        ev.add_image(1, &dets, &truths);
        let s = ev.compute();
        assert!(
            [s.ap, s.ap50, s.ap75, s.ap_small, s.ap_medium, s.ap_large, s.ar10, s.ar100]
                .iter()
                .all(|v| (v - 1.0).abs() < 1e-12)
        );
        assert!((s.ar1 - 1.0 / 3.0).abs() < 1e-12 && s.truths == 3);

        let c_truths = [
            CocoTruth { xywh: [0., 0., 400., 400.], class: 0, area: 1e5, iscrowd: true },
            CocoTruth::from_box(Xyxy::new(10., 10., 60., 60.), 0),
        ];
        let c_dets = [
            det(50., 50., 150., 150., 0.95, 0),
            det(10., 10., 60., 60., 0.9, 0),
            det(200., 200., 300., 300., 0.8, 0),
        ];
        let (mut ev1, mut ev2) = (CocoEval::new(1), CocoEval::new(1));
        ev1.add_image(1, &c_dets, &c_truths);
        let cs = ev1.compute();
        assert!((cs.ap - 1.0).abs() < 1e-12 && (cs.truths, cs.crowd) == (1, 1));
        ev2.add_image(1, &c_dets, &c_truths[1..]);
        assert!(ev2.compute().ap < 0.6);

        let mut ev_f64 = CocoEval::new(1);
        ev_f64.add_image(
            1,
            &[det(0., 0., 10., 20., 0.9, 0)],
            &[CocoTruth { xywh: [0., 0., 20.0000001, 20.], class: 0, area: 400.000002, iscrowd: false }],
        );
        assert_eq!(ev_f64.compute().ap50, 0.0);
        let mut ev_ok = CocoEval::new(1);
        ev_ok.add_image(
            1,
            &[det(0., 0., 10., 20., 0.9, 0)],
            &[CocoTruth::from_box(Xyxy::new(0., 0., 20., 20.), 0)],
        );
        assert!(ev_ok.compute().ap50 > 0.999);

        let mut empty = CocoEval::new(2);
        empty.add_image(1, &[det(0., 0., 10., 10., 0.5, 1)], &[]);
        let es = empty.compute();
        assert!(es.as_array().iter().all(|&v| v == -1.0) && es.per_class.is_empty());

        let t = |x: f32, c| CocoTruth::from_box(Xyxy::new(x, x, x + 40.0, x + 30.0), c);
        let images: Vec<(Vec<Detection>, Vec<CocoTruth>)> = (0..6)
            .map(|i| {
                let x = i as f32 * 7.0;
                (
                    vec![
                        det(x + 1., x, x + 41., x + 30., 0.3 + 0.1 * i as f32, i % 2),
                        det(x, x, x + 9., x + 9., 0.5, 0),
                    ],
                    vec![t(x, i % 2), t(x + 100., 1)],
                )
            })
            .collect();
        let (mut seq, mut a, mut b) = (CocoEval::new(2), CocoEval::new(2), CocoEval::new(2));
        for (i, (d, g)) in images.iter().enumerate() {
            seq.add_image(i as u64, d, g);
        }
        for (i, (d, g)) in images.iter().enumerate().rev() {
            if i % 2 == 0 {
                a.add_image(i as u64, d, g);
            } else {
                b.add_image(i as u64, d, g);
            }
        }
        a.merge(b);
        assert_eq!(seq.compute(), a.compute());
    }
}
