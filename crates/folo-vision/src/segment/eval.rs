//! Box and mask mAP of segmentation models.

use folo_data::dataset::seg::{BitMask, SegLabel};
use folo_data::dataset::task::{TaskLabel, Unreadable};
use serde::{Deserialize, Serialize};

use super::SegDetection;
use crate::boxes::Xyxy;
use crate::metrics::{EvalReport, Evaluator, Truth};
use crate::task_head::{ApReport, OverlapEvaluator, Scored, Target, pixel_box};

/// COCO's `maxDets` for masks, per image and class.
const MAX_DETS: usize = 100;

pub_structs! {
    /// An object to find, in pixels of the image.
    #[derive(Clone, Debug, PartialEq)]
    pub struct SegTruth {
        pub class: u32 => "Class index.",
        pub bbox: Xyxy => "The box.",
        pub mask: BitMask => "The pixels, in a mask of the size of the image.",
    }

    /// Box and mask metrics of a dataset.
    #[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
    pub struct SegReport {
        pub boxes: EvalReport => "The detection metrics.",
        pub masks: ApReport => "AP with the IoU of masks.",
        @skip("Vec::is_empty") pub unreadable: Vec<Unreadable> => "Images that validation left out.",
    }
}

impl SegTruth {
    /// A dataset label in a `width x height` image.
    pub fn from_label(label: &SegLabel, width: u32, height: u32) -> Self {
        SegTruth {
            class: label.class,
            bbox: pixel_box(&label.bbox(), width as f32, height as f32),
            mask: label.mask(width as usize, height as usize),
        }
    }
}

/// Collects detections and truths image by image. Masks are compared pixel by pixel at image resolution, with COCO's
/// matching rules.
#[derive(Clone, Debug)]
pub struct SegEvaluator {
    boxes: Evaluator,
    masks: OverlapEvaluator,
}

impl SegEvaluator {
    /// An evaluator for `num_classes` classes.
    pub fn new(num_classes: usize) -> Self {
        SegEvaluator {
            boxes: Evaluator::new(num_classes),
            masks: OverlapEvaluator::new(num_classes, MAX_DETS),
        }
    }

    /// Adds one image.
    ///
    /// # Panics
    /// If a class index is out of range or the masks differ in size.
    pub fn add_image(&mut self, preds: &[SegDetection], truths: &[SegTruth]) {
        let boxes: Vec<_> = preds.iter().map(|p| p.detection).collect();
        let box_truths: Vec<_> = truths.iter().map(|t| Truth { bbox: t.bbox, class: t.class }).collect();
        self.boxes.add_image(&boxes, &box_truths);
        let scored: Vec<_> = boxes.iter().map(|d| Scored { class: d.class, score: d.score }).collect();
        let targets: Vec<_> = truths.iter().map(|t| Target::object(t.class)).collect();
        let sizes = |masks: &mut dyn Iterator<Item = &BitMask>| masks.map(BitMask::count).collect::<Vec<_>>();
        let pred_sizes = sizes(&mut preds.iter().map(|p| &p.mask));
        let truth_sizes = sizes(&mut truths.iter().map(|t| &t.mask));
        self.masks.add_image(&scored, &targets, |d, t| {
            let both = preds[d].mask.intersection(&truths[t].mask);
            let either = pred_sizes[d] + truth_sizes[t] - both;
            if either == 0 { 0.0 } else { both as f64 / either as f64 }
        });
    }

    /// The metrics of everything added so far.
    pub fn compute(&self) -> SegReport {
        SegReport { boxes: self.boxes.compute(), masks: self.masks.compute(), unreadable: Vec::new() }
    }
}
