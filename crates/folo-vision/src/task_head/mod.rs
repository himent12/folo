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
    finish_from_file, from_file, metadata, place_like_detector, same_detector, save, task_model_common,
};
pub(crate) use positives::{
    DetectLoss, detection_loss_with_positives, gather_anchors, host_f32, image_targets, pixel_box,
};
pub(crate) use select::{Selected, network_input, select, to_image};
pub(crate) use step::{BatchLoss, Recipe, Stepper};
pub use train::{EpochLoss, TaskLoss, TaskLossItems, TaskModel, TaskTrainConfig, TaskTrainer};
pub(crate) use train::{
    batch_size, check_dataset, check_detector, check_train_len, check_val_classes, for_each_batch, join_loss,
    read_batches, stepper_accessors,
};
