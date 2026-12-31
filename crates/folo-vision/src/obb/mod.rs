//! Oriented bounding boxes: detectors that also predict how each object is turned.
//!
//! - [`ObbBox`]: centre, size and angle. [`xywhr_to_corners`], [`corners_to_xywhr`], [`rotated_iou`] (exact, by polygon
//!   clipping) and [`rotated_iou_matrix`].
//! - [`probiou`] and the differentiable [`probiou_loss`]: overlap of the boxes' Gaussians, smooth where the exact IoU
//!   is flat or 0.
//! - [`obb_nms`]: rotated NMS with exact IoU.
//! - [`FoloObbModel`]: any `folo-*` or `folo2-*` detector with an angle branch; `.folo` files with `folo.task = "obb"`,
//!   [`FoloObbModel::fuse`] and ONNX export ([`FoloObbModel::to_onnx`]).
//! - [`obb_loss`]: task-aligned assignment inside rotated boxes, then class, ProbIoU, DFL and angle terms.
//! - [`ObbTrainer`] and [`ObbEvaluator`]: training, and rotated mAP@50 and mAP@50:95.
//!
//! Datasets are in [`folo_data::dataset::obb`]. Angles are in radians and turn clockwise on screen (the y axis points
//! down), as in Ultralytics and OpenCV. See docs/VISION.md, Oriented boxes.

mod assign;
mod eval;
mod geometry;
mod head;
mod loss;
mod model;
mod nms;
mod probiou;
mod train;

#[cfg(test)]
mod tests;

pub use crate::tasks::fit::FitConfig;
pub use eval::{ObbClassReport, ObbEvaluator, ObbReport};
pub use geometry::{
    ObbBox, RotatedRect, corners_to_xywhr, quad_intersection_area, rotated_iou, rotated_iou_matrix,
    xywhr_to_corners,
};
pub use head::{AngleBranch, AngleHead, ObbBranch, ObbOutput, angle_from_logit, dist2rbox, rbox2dist};
pub use loss::{ObbLossConfig, ObbLossItems, ObbLossOutput, obb_loss, obb_training_loss};
pub use model::FoloObbModel;
pub use nms::{ObbDetection, ObbNmsConfig, obb_nms};
pub(crate) use probiou::Gaussian;
pub use probiou::{probiou, probiou_loss};
pub use train::{ObbEpochReport, ObbTrainConfig, ObbTrainer, evaluate_obb};
