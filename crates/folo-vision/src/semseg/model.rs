//! [`FoloSemSegModel`]: the backbone and neck of a FOLO detector with a decoder that scores every pixel.

use std::path::Path;

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor};
use folo_data::dataset::semseg::IGNORE_INDEX;
use folo_nn::io::{CustomMetadata, FoloFile, ModelConfig, Purpose};
use folo_nn::{Conv2d, Conv2dConfig, ConvBnAct, Forward, Mode, Module, ModuleList};
use serde::{Deserialize, Serialize};

use crate::error::Result;
use crate::model::blocks::{Fuse, Init, impl_fuse, impl_module_children};
use crate::model::{Detector, check_model_hw};
use crate::task_head::{self, encoder};

/// `folo.task` of semantic segmentation files.
pub const TASK: &str = "semseg";

/// A feature pyramid decoder: every level is projected to the same width and added to the next finer one, from the
/// coarsest to the finest, where a convolution mixes the sum before each pixel gets its class scores.
/// Tensor names: `lateral{0, 1, ..}.*` from the finest level, `fuse.*`, `out.{weight, bias}`.
pub struct SemSegDecoder {
    /// `Conv(C_i → width, 1)` per level, finest first.
    pub laterals: ModuleList<ConvBnAct>,
    /// `Conv(width → width, 3)` on the sum.
    pub fuse: ConvBnAct,
    /// `Conv2d(width → classes, 1)` with bias.
    pub out: Conv2d,
}

impl_module_children!(SemSegDecoder => (flat laterals), fuse, out);
impl_fuse!(SemSegDecoder => laterals, fuse);

impl SemSegDecoder {
    fn new(channels: &[usize], width: usize, classes: usize, init: &mut Init) -> Self {
        let laterals = channels.iter().map(|&c| init.conv(c, width, 1, 1)).collect();
        SemSegDecoder {
            laterals: ModuleList::with_prefix("lateral", laterals),
            fuse: init.conv(width, width, 3, 1),
            out: Conv2d::new(Conv2dConfig::new(width, classes, 1), init.rng),
        }
    }

    /// Class logits at the size of the finest level. `feats` are finest first, each half the size of the one before.
    pub fn forward(&self, feats: &[Tensor]) -> folo_nn::Result<Tensor> {
        let mut levels = self.laterals.iter().zip(feats).rev();
        let (lateral, x) = levels.next().expect("a decoder has levels");
        let mut y = lateral.forward(x)?;
        for (lateral, x) in levels {
            y = upsample_bilinear2x(&y)?.add(&lateral.forward(x)?)?;
        }
        self.out.forward(&self.fuse.forward(&y)?)
    }
}

/// Bilinear 2x upsampling of `[B, C, H, W]` with half-pixel centers: `Resize` in ONNX and `align_corners=False` in
/// PyTorch. The border pixels are repeated outwards.
pub fn upsample_bilinear2x(x: &Tensor) -> folo_nn::Result<Tensor> {
    let (_, _, h, w) = x.dims4()?;
    let edge = |t: &Tensor, dim: usize, n: usize| -> folo_nn::Result<Tensor> {
        Ok(Tensor::cat(&[&t.narrow(dim, 0, 1)?, t, &t.narrow(dim, n - 1, 1)?], dim)?)
    };
    let padded = edge(&edge(x, 2, h)?, 3, w)?;
    // Each output is 3/4 of its own pixel and 1/4 of the nearest neighbor per axis. That is a [1 2 1] / 4 filter on
    // the repeated pixels, or two averages of two.
    let y = padded.upsample_nearest2d(2)?.avg_pool2d(2, 1, 0)?.avg_pool2d(2, 1, 0)?;
    Ok(y.narrow(2, 1, 2 * h)?.narrow(3, 1, 2 * w)?)
}

/// The semantic segmentation keys of `folo.config`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct SemSegHeadConfig {
    ignore_index: u8,
}

/// A semantic segmentation model: any FOLO detector (v1 or v2) with a [`SemSegDecoder`] in place of its head.
///
/// The logits have a quarter of the input's size with a v2 detector, whose backbone has features of that size, and an
/// eighth with a v1 detector. The tensors are the detector's `backbone.*` and `neck.*`, then `decoder.*`.
pub struct FoloSemSegModel {
    /// The detector whose backbone and neck the model runs. Its head is not used, trained or saved. In a model opened
    /// for inference the head holds only placeholders, so do not train this detector further.
    pub detector: Detector,
    /// The decoder.
    pub decoder: SemSegDecoder,
    ignore_index: u8,
}

impl Module for FoloSemSegModel {
    fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
        self.detector.visit_children(&mut |name, m| {
            if name != "head" {
                f(name, m);
            }
        });
        f("decoder", &self.decoder);
    }
    fn mode(&self) -> Option<&Mode> {
        self.detector.mode()
    }
}

impl FoloSemSegModel {
    /// A model with fresh weights for `config.num_classes` classes and [`IGNORE_INDEX`].
    pub fn new(config: &ModelConfig, rng: &mut Rng) -> Result<Self> {
        Self::from_detector(Detector::from_model_config(config, rng)?, IGNORE_INDEX, rng)
    }

    /// Puts a fresh decoder on the backbone and neck of a detector. The classes are the detector's. For a pretrained
    /// start, make a detector with the classes of the masks and fill it with [`Detector::transfer_from`].
    ///
    /// The detector must not be fused. `ignore_index` is the mask value of pixels without a class.
    pub fn from_detector(detector: Detector, ignore_index: u8, rng: &mut Rng) -> Result<Self> {
        config_error_if!(detector.is_fused(), "a decoder needs a detector that is not fused");
        let classes = detector.num_classes();
        config_error_if!(
            classes > usize::from(ignore_index),
            "ignore_index {ignore_index} is one of the {classes} classes"
        );
        let channels: Vec<_> = encoder::levels(&detector).into_iter().map(|(c, _)| c).collect();
        // Four times the pixels at stride 4 instead of 8, so half the width.
        let p3 = detector.neck_channels()[0];
        let width = if detector.is_v2() { (p3 / 2).max(64) } else { p3 };
        let mut decoder = SemSegDecoder::new(&channels, width, classes, &mut Init::new(rng));
        decoder.to_dtype(detector.dtype())?;
        decoder.to_device(detector.device())?;
        decoder.set_training(detector.is_training());
        Ok(FoloSemSegModel { detector, decoder, ignore_index })
    }

    /// Number of classes.
    pub fn num_classes(&self) -> usize {
        self.detector.num_classes()
    }

    /// The mask value of pixels without a class.
    pub fn ignore_index(&self) -> u8 {
        self.ignore_index
    }

    /// Input pixels per logit along each axis: 4 with a v2 detector, 8 with a v1 detector.
    pub fn stride(&self) -> u32 {
        encoder::levels(&self.detector)[0].1
    }

    /// Class logits `[B, classes, H / stride, W / stride]` of images `[B, 3, H, W]` with values in `0..=1`. `H` and `W`
    /// must be multiples of 32. [`FoloSemSegModel::predict`] gives a class for every pixel of an image.
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let (channels, stride) = (self.detector.in_channels(), self.detector.strides()[2] as usize);
        let [b, c, h, w] = x.dims()[..] else {
            return Err(crate::Error::Config(format!(
                "images must be [B, {channels}, H, W], got {}",
                x.shape()
            )));
        };
        config_error_if!(c != channels, "images must have {channels} channels, got {c}");
        check_model_hw("FoloSemSegModel::forward", channels, stride, b, h, w)?;
        let run = || self.decoder.forward(&encoder::pyramid(&self.detector, x)?);
        Ok(if x.device().is_cpu() { folo_core::cpu::in_pool(run) } else { run() }?)
    }

    /// Folds every BatchNorm into its convolution and switches to evaluation mode.
    pub fn fuse(&mut self) -> Result<()> {
        self.eval();
        self.detector.fuse()?;
        Ok(self.decoder.fuse_()?)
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

    /// The `.folo` metadata of this model (`folo.task = "semseg"`).
    pub fn metadata(&self) -> Result<CustomMetadata> {
        task_head::metadata(&self.detector, TASK, SemSegHeadConfig { ignore_index: self.ignore_index })
    }

    /// Writes the weights as a `.folo` file.
    pub fn save(&self, path: impl AsRef<Path>) -> Result<()> {
        task_head::save(path, self.metadata()?, self)
    }

    /// Reads a model. Fused files can be loaded for inference only.
    pub fn from_file(file: &FoloFile, purpose: Purpose) -> Result<Self> {
        let cfg = task_head::read_config::<SemSegHeadConfig>(file, TASK)?;
        let mut rng = Rng::seed(0);
        let detector = task_head::build_detector(file, &cfg, purpose, &mut rng)?;
        let mut model = Self::from_detector(detector, cfg.head.ignore_index, &mut rng)?;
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

    /// A model of the same shape, on the CPU. Its weights do not matter.
    pub(super) fn same_shape(&self) -> Result<Self> {
        let detector = task_head::same_detector(&self.detector)?;
        Self::from_detector(detector, self.ignore_index, &mut Rng::seed(0))
    }
}
