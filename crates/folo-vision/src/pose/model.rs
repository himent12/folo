//! [`FoloPoseModel`]: a FOLO detector with a keypoint branch.

use std::path::Path;

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor};
use folo_data::dataset::pose::KeypointLayout;
use folo_nn::io::{CustomMetadata, FoloFile, ModelConfig, Purpose};
use folo_nn::{Mode, Module};

use crate::error::Result;
use crate::model::blocks::{Fuse, Init};
use crate::model::{Detector, DetectorOutput, HeadMode};
use crate::task_head::{self, AnchorBranch, check_detector};

/// `folo.task` of pose files.
pub const TASK: &str = "pose";

/// What [`FoloPoseModel::forward`] returns.
#[derive(Clone)]
pub struct PoseOutput {
    /// The detection head's output.
    pub detect: DetectorOutput,
    /// `[B, K * D, A]`: for each anchor, `D` raw values per keypoint: `x`, `y` and, when `D` is 3, the logit of its
    /// visibility. See [`decode_point`].
    pub kpt_raw: Tensor,
}

/// The position in input pixels of a keypoint's raw `[x, y]` for an anchor centred at `anchor` pixels: YOLO's
/// `(2 raw + anchor - 0.5) * stride` with the anchor in cells.
pub fn decode_point(raw: [f32; 2], anchor: [f32; 2], stride: f32) -> [f32; 2] {
    [0, 1].map(|i| (2.0 * raw[i] - 0.5) * stride + anchor[i])
}

/// A pose model: any FOLO detector (v1 or v2) with a branch that predicts the keypoints of each anchor's object.
///
/// Its tensors are the detector's under their usual names, then `kpt.*`.
pub struct FoloPoseModel {
    /// The detector.
    pub detector: Detector,
    /// The keypoint branch.
    pub kpt: AnchorBranch,
    layout: KeypointLayout,
}

impl Module for FoloPoseModel {
    fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
        self.detector.visit_children(f);
        f("kpt", &self.kpt);
    }
    fn mode(&self) -> Option<&Mode> {
        self.detector.mode()
    }
}

impl FoloPoseModel {
    /// A model with fresh weights.
    pub fn new(config: &ModelConfig, layout: KeypointLayout, rng: &mut Rng) -> Result<Self> {
        Self::from_detector(Detector::from_model_config(config, rng)?, layout, rng)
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
        kpt.to_dtype(detector.dtype())?;
        kpt.to_device(detector.device())?;
        kpt.set_training(detector.is_training());
        Ok(FoloPoseModel { detector, kpt, layout })
    }

    /// The keypoints this model predicts.
    pub fn layout(&self) -> &KeypointLayout {
        &self.layout
    }

    /// Runs the network on `[B, 3, H, W]` values in `0..=1`. `H` and `W` must be multiples of 32.
    pub fn forward(&self, x: &Tensor) -> Result<PoseOutput> {
        let (detect, feats) = self.detector.forward_head_with_pyramid(x, HeadMode::O2m)?;
        Ok(PoseOutput { detect, kpt_raw: self.kpt.forward(&feats)? })
    }

    /// Folds every BatchNorm into its convolution and switches to evaluation mode.
    pub fn fuse(&mut self) -> Result<()> {
        self.eval();
        self.detector.fuse()?;
        Ok(self.kpt.fuse_()?)
    }

    /// Whether the model is fused.
    pub fn is_fused(&self) -> bool {
        self.detector.is_fused()
    }

    /// Device of the weights.
    pub fn device(&self) -> Device {
        self.detector.device()
    }

    /// Type of the weights, `F32` or `F16`.
    pub fn dtype(&self) -> DType {
        self.detector.dtype()
    }

    /// The `.folo` metadata of this model (`folo.task = "pose"`, with `kpt_shape` and `flip_idx`).
    pub fn metadata(&self) -> Result<CustomMetadata> {
        task_head::metadata(&self.detector, TASK, &self.layout)
    }

    /// Writes the weights as a `.folo` file.
    pub fn save(&self, path: impl AsRef<Path>) -> Result<()> {
        task_head::save(path, self.metadata()?, self)
    }

    /// Reads a model. Fused files can be loaded for inference only.
    pub fn from_file(file: &FoloFile, purpose: Purpose) -> Result<Self> {
        let cfg = task_head::read_config::<KeypointLayout>(file, TASK)?;
        let mut rng = Rng::seed(0);
        let detector = task_head::build_detector(file, &cfg, purpose, &mut rng)?;
        let mut model = Self::from_detector(detector, cfg.head, &mut rng)?;
        if file.file_metadata().fused() && purpose == Purpose::Inference {
            model.fuse()?;
        }
        task_head::load(file, &model, purpose)?;
        Ok(model)
    }

    /// Opens a `.folo` file for inference.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        Self::from_file(&FoloFile::open(path)?, Purpose::Inference)
    }

    pub(super) fn same_shape(&self) -> Result<Self> {
        let detector = task_head::same_detector(&self.detector)?;
        Self::from_detector(detector, self.layout.clone(), &mut Rng::seed(0))
    }
}
