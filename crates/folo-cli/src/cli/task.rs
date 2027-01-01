//! `folo train --task`: what a model learns.

use super::bounds::define_value_enums;

define_value_enums! {
    /// `folo train --task`. `val`, `predict` and `export` read the task from the `.folo` file.
    pub enum TaskArg [Default] {
        #[default] Detect => "Boxes.",
        Segment => "Boxes, each with the mask of its object (instance segmentation).",
        Pose => "Boxes, each with the keypoints of its object (pose estimation).",
        Classify => "One class for the whole image (image classification).",
        Obb => "Boxes turned to follow their objects (oriented bounding boxes).",
        Depth => "How far away each pixel is (monocular depth).",
    }
}
