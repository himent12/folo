//! Mean average precision of rotated detections, with exact rotated IoU.

use folo_data::dataset::obb::ObbTarget;
use serde::{Deserialize, Serialize};

use super::{ObbDetection, RotatedRect};
use crate::metrics::{accumulate_ap, desc_f32_key};
use crate::metrics::{iou_thresholds, recall_points};

/// One class's part of an [`ObbReport`].
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ObbClassReport {
    /// Class id.
    pub class: u32,
    /// Ground-truth boxes.
    pub instances: u64,
    /// AP at IoU 0.5.
    pub ap50: f64,
    /// AP at IoU 0.75.
    pub ap75: f64,
    /// AP averaged over IoU 0.5 to 0.95.
    pub ap50_95: f64,
    /// Fraction of the objects found at IoU 0.5, counting every detection.
    pub recall50: f64,
}

/// Rotated detection metrics of a dataset split. The means are over the classes that have ground truth.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ObbReport {
    /// Images seen.
    pub images: u64,
    /// Ground-truth boxes.
    pub instances: u64,
    /// mAP at IoU 0.5.
    pub map50: f64,
    /// mAP at IoU 0.75.
    pub map75: f64,
    /// mAP averaged over IoU 0.5, 0.55, …, 0.95.
    pub map50_95: f64,
    /// Mean recall at IoU 0.5.
    pub recall50: f64,
    /// Every class with ground truth, by id.
    pub classes: Vec<ObbClassReport>,
}

/// Accumulates the rotated mAP of a split image by image: COCO matching and 101-point AP, like
/// [`Evaluator`](crate::Evaluator), with the exact rotated IoU in place of the upright one.
#[derive(Clone, Debug, Default)]
pub struct ObbEvaluator {
    /// Per class: each detection's score and, as bits, the IoU thresholds at which it is correct.
    records: Vec<Vec<(f32, u16)>>,
    instances: Vec<u64>,
    images: u64,
}

impl ObbEvaluator {
    /// An empty evaluator for `num_classes` classes.
    pub fn new(num_classes: usize) -> Self {
        ObbEvaluator { records: vec![Vec::new(); num_classes], instances: vec![0; num_classes], images: 0 }
    }

    /// Adds one image. Detections and truths must be in the same pixels; classes outside the evaluator's are ignored.
    pub fn add_image(&mut self, dets: &[ObbDetection], truths: &[ObbTarget]) {
        self.images += 1;
        let nc = self.records.len();
        truths.iter().filter(|t| (t.class as usize) < nc).for_each(|t| self.instances[t.class as usize] += 1);
        let mut order: Vec<&ObbDetection> =
            dets.iter().filter(|d| (d.class as usize) < nc && !d.score.is_nan()).collect();
        order.sort_by_key(|d| (d.class, desc_f32_key(d.score)));
        let thresholds = iou_thresholds();
        for group in order.chunk_by(|a, b| a.class == b.class) {
            let class = group[0].class;
            let gts: Vec<RotatedRect> =
                truths.iter().filter(|t| t.class == class).map(|t| RotatedRect::new(&t.bbox)).collect();
            let mut taken = vec![0u16; gts.len()];
            let records = &mut self.records[class as usize];
            for d in group {
                let rect = RotatedRect::new(&d.bbox);
                let ious: Vec<f64> = gts.iter().map(|g| rect.iou(g)).collect();
                let mut hits = 0u16;
                for (bit, &t) in thresholds.iter().enumerate() {
                    let free = (0..gts.len()).filter(|&g| taken[g] >> bit & 1 == 0 && ious[g] >= t);
                    if let Some(g) = free.max_by(|&a, &b| ious[a].total_cmp(&ious[b])) {
                        taken[g] |= 1 << bit;
                        hits |= 1 << bit;
                    }
                }
                records.push((d.score, hits));
            }
        }
    }

    /// Adds everything `other` has seen. Panics when the numbers of classes differ.
    pub fn merge(&mut self, other: ObbEvaluator) {
        assert_eq!(self.records.len(), other.records.len(), "evaluators for different numbers of classes");
        self.images += other.images;
        self.instances.iter_mut().zip(other.instances).for_each(|(a, b)| *a += b);
        self.records.iter_mut().zip(other.records).for_each(|(a, b)| a.extend(b));
    }

    /// The metrics so far.
    pub fn compute(&self) -> ObbReport {
        let points = recall_points();
        let classes: Vec<ObbClassReport> = (0..self.records.len())
            .filter(|&c| self.instances[c] > 0)
            .map(|c| {
                let mut records = self.records[c].clone();
                records.sort_by_key(|r| desc_f32_key(r.0));
                let hits = records.iter().map(|&(_, bits)| (bits, 0));
                let (ap, recall, _) = accumulate_ap(hits, self.instances[c], &points);
                ObbClassReport {
                    class: c as u32,
                    instances: self.instances[c],
                    ap50: ap[0],
                    ap75: ap[5],
                    ap50_95: ap.iter().sum::<f64>() / ap.len() as f64,
                    recall50: recall[0],
                }
            })
            .collect();
        let mean = |f: fn(&ObbClassReport) -> f64| {
            if classes.is_empty() { 0.0 } else { classes.iter().map(f).sum::<f64>() / classes.len() as f64 }
        };
        ObbReport {
            images: self.images,
            instances: self.instances.iter().sum(),
            map50: mean(|c| c.ap50),
            map75: mean(|c| c.ap75),
            map50_95: mean(|c| c.ap50_95),
            recall50: mean(|c| c.recall50),
            classes,
        }
    }
}
