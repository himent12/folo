//! What instance segmentation ([`crate::segment`]) and pose estimation ([`crate::pose`]) share: a head branch with
//! numbers per anchor, the link from assigned anchors to objects, NMS that keeps anchors, COCO AP over any overlap
//! measure, weight files and the training loop. Semantic segmentation ([`crate::semseg`]) uses the files. It shares the
//! encoder with depth ([`crate::depth`]). The trainers of both and those of image classification ([`crate::classify`])
//! and oriented boxes ([`crate::obb`]) use the optimizer steps.

mod branch;
pub(crate) mod encoder;
mod eval;
mod io;
#[cfg(test)]
mod open_tests;
mod positives;
#[cfg(test)]
mod rect_tests;
mod select;
mod step;
#[cfg(test)]
pub(crate) mod tests;
mod train;

pub use branch::{AnchorBranch, AnchorLevel};
pub use eval::{ApReport, ClassAp};
pub(crate) use eval::{OverlapEvaluator, Scored, Target};
pub(crate) use io::{
    build_detector_checked, finish_from_file, from_file, metadata, place_like_detector, read_task_metadata,
    same_detector, save, task_model_common,
};
pub(crate) use positives::{
    DetectLoss, detection_loss_with_positives, gather_anchors, host_f32, image_targets, pixel_box,
};
pub(crate) use select::{Selected, network_input, select, to_image};
pub(crate) use step::{BatchLoss, Recipe, Stepper};
pub use train::{EpochLoss, TaskLoss, TaskLossItems, TaskModel, TaskTrainConfig, TaskTrainer};
pub(crate) use train::{
    batch_size, check_dataset, check_dataset_classes, check_detector, check_train_grid, check_train_len,
    check_val_classes, for_each_batch, join_loss, predict_batch, read_batches, stepper_accessors,
    train_config_recipe,
};

/// Sums `a[i] * b[i]` in eight lanes so the compiler can vectorise.
#[inline(always)]
pub(crate) fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    let ((a, a_rest), (b, b_rest)) = (a.as_chunks::<8>(), b.as_chunks::<8>());
    let mut lanes = [0.0f32; 8];
    for (a, b) in a.iter().zip(b) {
        for i in 0..8 {
            lanes[i] += a[i] * b[i];
        }
    }
    lanes.iter().sum::<f32>() + a_rest.iter().zip(b_rest).map(|(a, b)| a * b).sum::<f32>()
}
