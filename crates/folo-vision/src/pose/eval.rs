//! COCO's object keypoint similarity (OKS) and the box and keypoint mAP of pose models.

use folo_data::dataset::pose::{KeypointLabel, KeypointLayout, PoseLabel};
use folo_data::dataset::task::{TaskLabel, Unreadable};
use serde::{Deserialize, Serialize};

use super::{Keypoint, PoseDetection};
use crate::boxes::Xyxy;
use crate::error::Result;
use crate::metrics::{EvalReport, Evaluator, Truth};
use crate::task_head::{ApReport, OverlapEvaluator, Scored, Target, pixel_box};

/// COCO's `maxDets` for keypoints, per image and class.
const MAX_DETS: usize = 20;
/// Mean area of a person's COCO outline divided by that of its box. YOLO labels have no outline, so
/// [`PoseTruth::from_label`] estimates the area with it, as Ultralytics does.
const OUTLINE_TO_BOX: f32 = 0.53;

/// COCO's keypoint sigmas: nose, eyes, ears, shoulders, elbows, wrists, hips, knees, ankles.
pub const COCO_SIGMAS: [f32; 17] = [
    0.026, 0.025, 0.025, 0.035, 0.035, 0.079, 0.079, 0.072, 0.072, 0.062, 0.062, 0.107, 0.107, 0.087, 0.087,
    0.089, 0.089,
];

/// How far each keypoint may be off, relative to the object's size: [`COCO_SIGMAS`] for COCO's layout of 17 keypoints
/// with visibility, else `1 / K` for all, as in YOLO-pose.
pub fn default_sigmas(layout: &KeypointLayout) -> Vec<f32> {
    let k = layout.num_keypoints();
    if layout.kpt_shape == [17, 3] { COCO_SIGMAS.to_vec() } else { vec![1.0 / k as f32; k] }
}

pub_structs! {
    /// An object to find, in pixels of the image.
    #[derive(Clone, Debug, PartialEq)]
    pub struct PoseTruth {
        pub class: u32 => "Class index.",
        pub bbox: Xyxy => "The box.",
        pub area: f32 => "The object's area in square pixels, the scale of OKS. COCO uses the area of the outline.",
        pub keypoints: Vec<KeypointLabel> => "The keypoints.",
        pub crowd: bool => "A COCO crowd region: detections on it count neither as right nor as wrong for the keypoint AP. It is left out of the box metrics.",
    }
}

impl PoseTruth {
    /// A dataset label in a `width x height` image. Its area is estimated as 0.53 times that of its box.
    pub fn from_label(label: &PoseLabel, width: u32, height: u32) -> Self {
        let (w, h) = (width as f32, height as f32);
        let bbox = pixel_box(&label.bbox, w, h);
        let place = |k: &KeypointLabel| KeypointLabel::new(k.x * w, k.y * h, k.visibility);
        PoseTruth {
            class: label.class(),
            bbox,
            area: bbox.area() * OUTLINE_TO_BOX,
            keypoints: label.keypoints.iter().map(place).collect(),
            crowd: false,
        }
    }
}

/// OKS exactly as pycocotools computes it: the mean over the labelled keypoints of `exp(-d² / (2 (2σ)² area))`. For
/// an object without labelled keypoints, `d` is the distance of each predicted keypoint from the box grown to three
/// times its size.
///
/// # Panics
/// If the numbers of keypoints and sigmas differ.
pub fn oks(pred: &[Keypoint], truth: &PoseTruth, sigmas: &[f32]) -> f64 {
    assert!(
        pred.len() == sigmas.len() && truth.keypoints.len() == sigmas.len(),
        "keypoints of another layout"
    );
    let b = &truth.bbox;
    let [x1, y1, x2, y2] = [b.x1, b.y1, b.x2, b.y2].map(f64::from);
    let (w, h) = (x2 - x1, y2 - y1);
    let any = truth.keypoints.iter().any(KeypointLabel::is_labeled);
    let (mut sum, mut n) = (0.0, 0usize);
    for ((p, t), &sigma) in pred.iter().zip(&truth.keypoints).zip(sigmas) {
        let (px, py) = (f64::from(p.x), f64::from(p.y));
        let [dx, dy] = if !any {
            let beyond = |v: f64, lo: f64, hi: f64| (lo - v).max(0.0) + (v - hi).max(0.0);
            [beyond(px, x1 - w, x2 + w), beyond(py, y1 - h, y2 + h)]
        } else if t.is_labeled() {
            [px - f64::from(t.x), py - f64::from(t.y)]
        } else {
            continue;
        };
        let var = (2.0 * f64::from(sigma)).powi(2);
        sum += (-(dx * dx + dy * dy) / var / (f64::from(truth.area) + f64::EPSILON) / 2.0).exp();
        n += 1;
    }
    sum / n as f64
}

pub_structs! {
    /// Box and keypoint metrics of a dataset.
    #[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
    pub struct PoseReport {
        pub boxes: EvalReport => "The detection metrics.",
        pub keypoints: ApReport => "AP with OKS.",
        @skip("Vec::is_empty") pub unreadable: Vec<Unreadable> => "Images that validation left out.",
    }
}

/// Collects detections and truths image by image. The keypoint AP follows COCO's keypoint evaluation: 20 detections
/// per image, and objects without a labelled keypoint are ignored.
#[derive(Clone, Debug)]
pub struct PoseEvaluator {
    boxes: Evaluator,
    keypoints: OverlapEvaluator,
    sigmas: Vec<f32>,
}

impl PoseEvaluator {
    /// An evaluator for `num_classes` classes with one sigma per keypoint, usually [`default_sigmas`].
    pub fn new(num_classes: usize, sigmas: Vec<f32>) -> Result<Self> {
        config_error_if!(
            sigmas.is_empty() || !sigmas.iter().all(|s| s.is_finite() && *s > 0.0),
            "keypoint sigmas must be positive, got {sigmas:?}"
        );
        Ok(PoseEvaluator {
            boxes: Evaluator::new(num_classes),
            keypoints: OverlapEvaluator::new(num_classes, MAX_DETS),
            sigmas,
        })
    }

    /// Adds one image.
    ///
    /// # Panics
    /// If a class index is out of range or an object has another number of keypoints.
    pub fn add_image(&mut self, preds: &[PoseDetection], truths: &[PoseTruth]) {
        let boxes: Vec<_> = preds.iter().map(|p| p.detection).collect();
        let single = truths.iter().filter(|t| !t.crowd);
        let box_truths: Vec<_> = single.map(|t| Truth { bbox: t.bbox, class: t.class }).collect();
        self.boxes.add_image(&boxes, &box_truths);
        let scored: Vec<_> = boxes.iter().map(|d| Scored { class: d.class, score: d.score }).collect();
        let targets: Vec<_> = truths
            .iter()
            .map(|t| Target {
                class: t.class,
                ignore: !t.keypoints.iter().any(KeypointLabel::is_labeled),
                crowd: t.crowd,
            })
            .collect();
        let sigmas = &self.sigmas;
        self.keypoints.add_image(&scored, &targets, |d, t| oks(&preds[d].keypoints, &truths[t], sigmas));
    }

    /// The metrics of everything added so far.
    pub fn compute(&self) -> PoseReport {
        let (boxes, keypoints) = (self.boxes.compute(), self.keypoints.compute());
        PoseReport { boxes, keypoints, unreadable: Vec::new() }
    }
}
