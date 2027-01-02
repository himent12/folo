//! [`FoloPoseModel`]: a FOLO detector with a keypoint branch.

use folo_core::Tensor;
use folo_core::rng::Rng;
use folo_data::dataset::pose::KeypointLayout;
use folo_nn::io::{CustomMetadata, FoloFile, ModelConfig, Purpose};
use folo_nn::{Mode, Module};

use crate::error::Result;
use crate::model::blocks::Init;
use crate::model::{Detector, DetectorOutput, HeadMode};
use crate::task_head::{self, AnchorBranch, check_detector};

/// `folo.task` of pose files.
pub const TASK: &str = "pose";

pub_structs! {
    /// What [`FoloPoseModel::forward`] returns.
    #[derive(Clone)]
    pub struct PoseOutput {
        pub detect: DetectorOutput => "The detection head's output.",
        pub kpt_raw: Tensor => "`[B, K * D, A]`: for each anchor, `D` raw values per keypoint: `x`, `y` and, when `D` is 3, the logit of its visibility. See [`decode_point`].",
    }

    /// A pose model: any FOLO detector (v1 or v2) with a branch that predicts the keypoints of each anchor's object.
    ///
    /// Its tensors are the detector's under their usual names, then `kpt.*`.
    pub struct FoloPoseModel {
        pub detector: Detector => "The detector.",
        pub kpt: AnchorBranch => "The keypoint branch.",
        layout: KeypointLayout,
    }
}

crate::short_fns!(
    pub fn decode_point(raw: [f32; 2], anchor: [f32; 2], stride: f32) -> [f32; 2] => [0, 1].map(|i| (2.0 * raw[i] - 0.5) * stride + anchor[i]) => "The position in input pixels of a keypoint's raw `[x, y]` for an anchor centred at `anchor` pixels: YOLO's\n`(2 raw + anchor - 0.5) * stride` with the anchor in cells.";
);

impl Module for FoloPoseModel {
    crate::short_fns!(
        fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) => { self.detector.visit_children(f); f("kpt", &self.kpt); };
        fn mode(&self) -> Option<&Mode> => self.detector.mode();
    );
}

impl FoloPoseModel {
    short_fns! {
        pub fn new(config: &ModelConfig, layout: KeypointLayout, rng: &mut Rng) -> Result<Self> => Self::from_detector(Detector::from_model_config(config, rng)?, layout, rng) => "A model with fresh weights.";
        pub fn layout(&self) -> &KeypointLayout => &self.layout => "The keypoints this model predicts.";
        pub fn forward(&self, x: &Tensor) -> Result<PoseOutput> => { let (detect, feats) = self.detector.forward_head_with_pyramid(x, HeadMode::O2m)?; Ok(PoseOutput { detect, kpt_raw: self.kpt.forward(&feats)? }) } => "Runs the network on `[B, 3, H, W]` values in `0..=1`. `H` and `W` must be multiples of 32.";
        pub fn metadata(&self) -> Result<CustomMetadata> => task_head::metadata(&self.detector, TASK, &self.layout) => "The `.folo` metadata of this model (`folo.task = \"pose\"`, with `kpt_shape` and `flip_idx`).";
        pub fn from_file(file: &FoloFile, purpose: Purpose) -> Result<Self> => task_head::from_file(file, TASK, purpose, Self::from_detector, Self::fuse) => "Reads a model. Fused files can be loaded for inference only.";
        pub(super) fn same_shape(&self) -> Result<Self> => Self::from_detector(task_head::same_detector(&self.detector)?, self.layout.clone(), &mut Rng::seed(0)) => "Builds a fresh pose model with the same shape on CPU.";
    }

    /// Adds a fresh keypoint branch to a detector, for example a pretrained one.
    ///
    /// The detector must not be fused and must not have a one-to-one branch.
    pub fn from_detector(detector: Detector, layout: KeypointLayout, rng: &mut Rng) -> Result<Self> {
        check_detector(&detector)?;
        config_error_if!(detector.is_fused(), "a keypoint branch needs a detector that is not fused");
        layout.check()?;
        let outputs = layout.kpt_shape.iter().product();
        let mut kpt = AnchorBranch::new(detector.neck_channels(), outputs, &mut Init::new(rng));
        task_head::place_like_detector(&detector, &mut [&mut kpt])?;
        Ok(FoloPoseModel { detector, kpt, layout })
    }

    task_head::task_model_common!(fuse: kpt; io);
}
