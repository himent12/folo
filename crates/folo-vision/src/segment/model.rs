//! [`FoloSegmentModel`]: a FOLO detector with mask prototypes and per-anchor mask coefficients.

use std::path::Path;

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor};
use folo_nn::io::{CustomMetadata, FoloFile, ModelConfig, Purpose};
use folo_nn::{Conv2d, Conv2dConfig, ConvBnAct, Forward, Mode, Module};
use serde::{Deserialize, Serialize};

use crate::error::Result;
use crate::model::blocks::{Fuse, Init, impl_fuse, impl_module_children};
use crate::model::{Detector, DetectorOutput, HeadMode};
use crate::task_head::{self, AnchorBranch, check_detector};

/// `folo.task` of segmentation files.
pub const TASK: &str = "segment";
/// Mask prototypes per image, as in YOLO-seg.
pub const NUM_PROTOS: usize = 32;

/// Mask prototypes from the P3 neck features, at twice their resolution (a quarter of the input's).
/// Tensor names: `cv1.*`, `cv2.*`, `out.{weight, bias}`.
pub struct ProtoNet {
    /// `Conv(C_P3 → C_P3, 3)`, before the 2x nearest upsampling.
    pub cv1: ConvBnAct,
    /// `Conv(C_P3 → C_P3, 3)`, after it.
    pub cv2: ConvBnAct,
    /// `Conv2d(C_P3 → prototypes, 1)` with bias.
    pub out: Conv2d,
}

impl_module_children!(ProtoNet => cv1, cv2, out);
impl_fuse!(ProtoNet => cv1, cv2);

impl ProtoNet {
    fn new(channels: usize, protos: usize, init: &mut Init) -> Self {
        ProtoNet {
            cv1: init.conv(channels, channels, 3, 1),
            cv2: init.conv(channels, channels, 3, 1),
            out: Conv2d::new(Conv2dConfig::new(channels, protos, 1), init.rng),
        }
    }
}

impl Forward for ProtoNet {
    fn forward(&self, x: &Tensor) -> folo_nn::Result<Tensor> {
        let y = self.cv1.forward(x)?.upsample_nearest2d(2)?;
        self.out.forward(&self.cv2.forward(&y)?)
    }
}

/// What [`FoloSegmentModel::forward`] returns.
#[derive(Clone)]
pub struct SegOutput {
    /// The detection head's output.
    pub detect: DetectorOutput,
    /// Mask coefficients `[B, M, A]` of every anchor.
    pub coef_raw: Tensor,
    /// Mask prototypes `[B, M, H / 4, W / 4]`. A mask's logits are its coefficients times these.
    pub protos: Tensor,
}

/// The segmentation keys of `folo.config`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct SegHeadConfig {
    num_protos: usize,
}

/// An instance segmentation model: any FOLO detector (v1 or v2) with a [`ProtoNet`] and a branch that predicts one
/// mask coefficient per prototype and anchor.
///
/// Its tensors are the detector's under their usual names, then `proto.*` and `coef.*`.
pub struct FoloSegmentModel {
    /// The detector.
    pub detector: Detector,
    /// The prototype branch.
    pub proto: ProtoNet,
    /// The coefficient branch.
    pub coef: AnchorBranch,
}

impl Module for FoloSegmentModel {
    fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
        self.detector.visit_children(f);
        f("proto", &self.proto);
        f("coef", &self.coef);
    }
    fn mode(&self) -> Option<&Mode> {
        self.detector.mode()
    }
}

impl FoloSegmentModel {
    /// A model with fresh weights and [`NUM_PROTOS`] prototypes.
    pub fn new(config: &ModelConfig, rng: &mut Rng) -> Result<Self> {
        Self::from_detector(Detector::from_model_config(config, rng)?, NUM_PROTOS, rng)
    }

    /// Adds fresh mask branches to a detector, for example a pretrained one.
    ///
    /// The detector must not be fused and must not have a one-to-one branch.
    pub fn from_detector(detector: Detector, num_protos: usize, rng: &mut Rng) -> Result<Self> {
        check_detector(&detector)?;
        config_error_if!(detector.is_fused(), "mask branches need a detector that is not fused");
        config_error_if!(
            !(1..=1024).contains(&num_protos),
            "num_protos must be in 1..=1024, got {num_protos}"
        );
        let channels = detector.neck_channels();
        let (device, dtype) = (detector.device(), detector.dtype());
        let mut init = Init::new(rng);
        let mut proto = ProtoNet::new(channels[0], num_protos, &mut init);
        let mut coef = AnchorBranch::new(channels, num_protos, &mut init);
        for m in [&mut proto as &mut dyn Module, &mut coef] {
            m.to_dtype(dtype)?;
            m.to_device(device)?;
            m.set_training(detector.is_training());
        }
        Ok(FoloSegmentModel { detector, proto, coef })
    }

    /// Number of mask prototypes.
    pub fn num_protos(&self) -> usize {
        self.coef.outputs()
    }

    /// Runs the network on `[B, 3, H, W]` values in `0..=1`. `H` and `W` must be multiples of 32.
    pub fn forward(&self, x: &Tensor) -> Result<SegOutput> {
        let (detect, feats) = self.detector.forward_head_with_pyramid(x, HeadMode::O2m)?;
        Ok(SegOutput { detect, coef_raw: self.coef.forward(&feats)?, protos: self.proto.forward(&feats[0])? })
    }

    /// Folds every BatchNorm into its convolution and switches to evaluation mode.
    pub fn fuse(&mut self) -> Result<()> {
        self.eval();
        self.detector.fuse()?;
        self.proto.fuse_()?;
        Ok(self.coef.fuse_()?)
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

    /// The `.folo` metadata of this model (`folo.task = "segment"`).
    pub fn metadata(&self) -> Result<CustomMetadata> {
        task_head::metadata(&self.detector, TASK, SegHeadConfig { num_protos: self.num_protos() })
    }

    /// Writes the weights as a `.folo` file.
    pub fn save(&self, path: impl AsRef<Path>) -> Result<()> {
        task_head::save(path, self.metadata()?, self)
    }

    /// Reads a model. Fused files can be loaded for inference only.
    pub fn from_file(file: &FoloFile, purpose: Purpose) -> Result<Self> {
        let cfg = task_head::read_config::<SegHeadConfig>(file, TASK)?;
        let mut rng = Rng::seed(0);
        let detector = task_head::build_detector(file, &cfg, purpose, &mut rng)?;
        let mut model = Self::from_detector(detector, cfg.head.num_protos, &mut rng)?;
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
        Self::from_detector(detector, self.num_protos(), &mut Rng::seed(0))
    }
}
