//! COCO average precision over any overlap measure: the box evaluator's rules with masks or keypoints compared
//! instead of boxes.

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::metrics::{NUM_IOU_THRESHOLDS, accumulate_ap, iou_thresholds, recall_points};

/// Detections times truths from which an image's overlaps are computed in parallel.
const PAR_PAIRS: usize = 64;

pub_structs! {
    /// AP of one class that has ground truth.
    #[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
    pub struct ClassAp {
        pub class: u32 => "Class index.", pub map50: f32 => "AP at overlap 0.5.",
        pub map50_95: f32 => "AP averaged over overlaps 0.50:0.05:0.95.", pub ap: Vec<f32> => "AP at each overlap threshold.",
        pub truths: u64 => "Ground truths that count.", pub preds: u64 => "Detections that entered AP.",
    }
    /// COCO AP with overlaps of masks (IoU) or keypoints (OKS).
    #[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
    pub struct ApReport {
        pub map50: f32 => "Mean AP at overlap 0.5.", pub map50_95: f32 => "Mean AP over overlaps 0.50:0.05:0.95.",
        pub map_per_iou: Vec<f32> => "Mean AP at each overlap threshold.",
        pub recall: f32 => "Mean, over the classes, of the recall reached at each overlap threshold, averaged over the thresholds (COCO's AR for the evaluator's detection limit).",
        pub num_images: u64 => "Images evaluated.", pub num_truths: u64 => "Ground truths that count.",
        pub per_class: Vec<ClassAp> => "The classes with ground truth.",
    }
}

/// A detection to match: its class and score.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Scored {
    pub class: u32,
    pub score: f32,
}

/// A ground truth to match.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Target {
    pub class: u32,
    /// Matching it is neither right nor wrong.
    pub ignore: bool,
    /// It can match any number of detections. Implies `ignore`.
    pub crowd: bool,
}

impl Target {
    /// An ordinary object.
    pub fn object(class: u32) -> Self {
        Target { class, ignore: false, crowd: false }
    }

    fn ignored(&self) -> bool {
        self.ignore || self.crowd
    }
}

#[derive(Clone, Copy, Debug)]
struct Match {
    score: f32,
    hit: u16,
    ignored: u16,
}

/// Collects matches image by image.
#[derive(Clone, Debug)]
pub(crate) struct OverlapEvaluator {
    max_dets: usize,
    thresholds: [f64; NUM_IOU_THRESHOLDS],
    matches: Vec<Vec<Match>>,
    truths: Vec<u64>,
    num_images: u64,
}

impl OverlapEvaluator {
    /// `max_dets` is COCO's `maxDets`: only so many detections per image and class count.
    pub fn new(num_classes: usize, max_dets: usize) -> Self {
        OverlapEvaluator {
            max_dets,
            thresholds: iou_thresholds(),
            matches: vec![Vec::new(); num_classes],
            truths: vec![0; num_classes],
            num_images: 0,
        }
    }

    /// Adds one image. `overlap(d, t)` compares detection `d` with truth `t` and is called for pairs of one class
    /// only.
    ///
    /// # Panics
    /// If a class index is out of range.
    pub fn add_image(
        &mut self,
        dets: &[Scored],
        truths: &[Target],
        overlap: impl Fn(usize, usize) -> f64 + Sync,
    ) {
        self.num_images += 1;
        for t in truths.iter().filter(|t| !t.ignored()) {
            self.truths[t.class as usize] += 1;
        }
        let mut order: Vec<usize> = (0..dets.len()).filter(|&i| !dets[i].score.is_nan()).collect();
        // Stable: equal scores keep their order, as in COCOeval's merge sort.
        order.sort_by(|&a, &b| {
            dets[a].class.cmp(&dets[b].class).then(dets[b].score.total_cmp(&dets[a].score))
        });
        for group in order.chunk_by(|&a, &b| dets[a].class == dets[b].class) {
            let class = dets[group[0]].class;
            let group = &group[..group.len().min(self.max_dets)];
            // Real truths first, so that a detection takes an ignored one only when no real one fits.
            let mut gts: Vec<usize> = (0..truths.len()).filter(|&t| truths[t].class == class).collect();
            gts.sort_by_key(|&t| truths[t].ignored());
            let row = |&d: &usize| gts.iter().map(|&t| overlap(d, t)).collect::<Vec<f64>>();
            let overlaps: Vec<Vec<f64>> = if group.len() * gts.len() >= PAR_PAIRS {
                group.par_iter().map(row).collect()
            } else {
                group.iter().map(row).collect()
            };
            let mut taken = vec![0u16; gts.len()];
            for (&d, row) in group.iter().zip(&overlaps) {
                let mut m = Match { score: dets[d].score, hit: 0, ignored: 0 };
                for (bit, &threshold) in self.thresholds.iter().enumerate() {
                    let flag = 1u16 << bit;
                    let mut least = threshold.min(1.0 - 1e-10);
                    let mut best: Option<usize> = None;
                    for (g, &o) in row.iter().enumerate() {
                        let truth = &truths[gts[g]];
                        if taken[g] & flag != 0 && !truth.crowd {
                            continue;
                        }
                        if truth.ignored() && best.is_some_and(|b| !truths[gts[b]].ignored()) {
                            break;
                        }
                        // NaN overlaps never match.
                        if o >= least {
                            (least, best) = (o, Some(g));
                        }
                    }
                    if let Some(g) = best {
                        taken[g] |= flag;
                        m.hit |= flag;
                        m.ignored |= if truths[gts[g]].ignored() { flag } else { 0 };
                    }
                }
                self.matches[class as usize].push(m);
            }
        }
    }

    /// The AP of everything added so far.
    pub fn compute(&self) -> ApReport {
        let recall_pts = recall_points();
        let per: Vec<(ClassAp, f64)> = (0..self.truths.len())
            .into_par_iter()
            .filter(|&c| self.truths[c] > 0)
            .map(|c| {
                let mut sorted = self.matches[c].clone();
                sorted.sort_by(|a, b| b.score.total_cmp(&a.score));
                let bits = sorted.iter().map(|m| (m.hit, m.ignored));
                let (ap, recall, _) = accumulate_ap(bits, self.truths[c], &recall_pts);
                let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
                let class = ClassAp {
                    class: c as u32,
                    map50: ap[0] as f32,
                    map50_95: mean(&ap) as f32,
                    ap: ap.iter().map(|&v| v as f32).collect(),
                    truths: self.truths[c],
                    preds: sorted.len() as u64,
                };
                (class, mean(&recall))
            })
            .collect();
        let mean = |f: &dyn Fn(&(ClassAp, f64)) -> f64| match per.len() {
            0 => 0.0,
            n => (per.iter().map(f).sum::<f64>() / n as f64) as f32,
        };
        ApReport {
            map50: mean(&|c| c.0.map50.into()),
            map50_95: mean(&|c| c.0.map50_95.into()),
            map_per_iou: (0..NUM_IOU_THRESHOLDS).map(|t| mean(&|c| c.0.ap[t].into())).collect(),
            recall: mean(&|c| c.1),
            num_images: self.num_images,
            num_truths: self.truths.iter().sum(),
            per_class: per.into_iter().map(|(c, _)| c).collect(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::boxes::Xyxy;
    use crate::metrics::{Evaluator, Truth};
    use crate::nms::Detection;
    use folo_data::Rng;

    /// With box IoU as the overlap, the result is that of the box evaluator.
    #[test]
    fn matches_the_box_evaluator_on_random_images() {
        let mut rng = Rng::new(11);
        let (mut boxes, mut any) = (Evaluator::new(3), OverlapEvaluator::new(3, 100));
        for _ in 0..40 {
            let truths: Vec<Truth> = (0..rng.below(8))
                .map(|_| {
                    let (x, y) = (rng.uniform(0.0, 80.0), rng.uniform(0.0, 80.0));
                    let bbox = Xyxy::new(x, y, x + rng.uniform(5.0, 40.0), y + rng.uniform(5.0, 40.0));
                    Truth { bbox, class: rng.below(3) as u32 }
                })
                .collect();
            let mut dets = Vec::new();
            for t in truths.iter().chain(&truths) {
                let mut j = || rng.uniform(-4.0, 4.0);
                let b = Xyxy::new(t.bbox.x1 + j(), t.bbox.y1 + j(), t.bbox.x2 + j(), t.bbox.y2 + j());
                // Coarse scores, for ties.
                let score = rng.below(12) as f32 / 12.0;
                dets.push(Detection { bbox: b, score, class: t.class });
            }
            boxes.add_image(&dets, &truths);
            let scored: Vec<_> = dets.iter().map(|d| Scored { class: d.class, score: d.score }).collect();
            let targets: Vec<_> = truths.iter().map(|t| Target::object(t.class)).collect();
            any.add_image(&scored, &targets, |d, t| crate::boxes::iou_f64(&dets[d].bbox, &truths[t].bbox));
        }
        let (want, got) = (boxes.compute(), any.compute());
        assert!(want.map50_95 > 0.1 && want.map50_95 < 0.9, "{}", want.map50_95);
        assert_eq!((got.num_images, got.num_truths), (want.num_images, want.num_truths));
        assert!((got.map50 - want.map50).abs() < 1e-6 && (got.map50_95 - want.map50_95).abs() < 1e-6);
        for (g, w) in got.per_class.iter().zip(&want.per_class) {
            assert_eq!((g.class, &g.ap, g.truths, g.preds), (w.class, &w.ap, w.truths, w.preds));
        }
    }

    #[test]
    fn ignored_truths_absorb_detections_without_counting() {
        let det = |score| Scored { class: 0, score };
        let gt = |ignore| Target { ignore, ..Target::object(0) };
        // The first detection overlaps the ignored truth more, but a real one that fits comes first.
        let mut e = OverlapEvaluator::new(1, 20);
        e.add_image(&[det(0.9), det(0.8)], &[gt(true), gt(false)], |d, t| [[0.99, 0.96], [0.97, 0.0]][d][t]);
        let r = e.compute();
        assert_eq!((r.num_truths, r.map50, r.map50_95, r.recall), (1, 1.0, 1.0, 1.0));
        // Without the ignored truth, the second detection is a false positive, but ranks below the hit.
        let mut e = OverlapEvaluator::new(1, 20);
        e.add_image(&[det(0.8), det(0.9)], &[gt(false)], |d, _| [0.96, 0.0][d]);
        assert!((e.compute().map50 - 0.5).abs() < 1e-6);
        // Only `max_dets` detections count: the hit is the second one.
        let mut e = OverlapEvaluator::new(1, 1);
        e.add_image(&[det(0.8), det(0.9)], &[gt(false)], |d, _| [0.96, 0.0][d]);
        assert_eq!((e.compute().map50, e.compute().per_class[0].preds), (0.0, 1));
        // A crowd region absorbs every detection on it, another ignored truth only one.
        for (crowd, map50) in [(true, 1.0), (false, 0.5)] {
            let mut e = OverlapEvaluator::new(1, 20);
            let ignored = Target { crowd, ..gt(true) };
            let overlap = |d: usize, t: usize| if (d < 2) == (t == 0) { 0.99 } else { 0.0 };
            e.add_image(&[det(0.9), det(0.8), det(0.7)], &[ignored, gt(false)], overlap);
            assert!((e.compute().map50 - map50).abs() < 1e-6);
        }
        assert_eq!(OverlapEvaluator::new(2, 20).compute().map50, 0.0);
    }
}
