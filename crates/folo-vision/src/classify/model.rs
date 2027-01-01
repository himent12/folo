//! [`FoloClassifier`]: a FOLO backbone with a pooled linear head.

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad};
use folo_nn::io::{
    FileMetadata, FloatDType, FoloFile, LoadOptions, LoadReport, ModelConfig, Purpose, export_module_any,
    save_weights_any,
};
use folo_nn::{
    ConvBnAct, Error, Forward, Linear, Mode, Module, NamedTensor, Result, TensorKind, impl_module_children,
};
use serde::{Deserialize, Serialize};
use std::path::Path;
use std::sync::{Arc, Mutex, PoisonError};

use super::ClassificationResult;
use crate::model::blocks::{Fuse, Init};
use crate::model::v2::V2Backbone;
use crate::model::{Backbone, Detector, copy_named_tensors};
use crate::tasks::host_f32;
use crate::tasks::io::{TaskFormat, check_classes};

/// How classifier files are marked: `folo.task = "classify"`.
pub(crate) const FORMAT: TaskFormat = TaskFormat { task: "classify", family: "folo-classify", spec: 1 };

/// Image size of a new classifier, the usual one for ImageNet.
const DEFAULT_IMGSZ: u32 = 224;

/// Largest total stride of the backbone: input sides must be multiples of it.
const STRIDE: usize = 32;

/// Shape and regularisation of the classification head.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ClassifyHeadConfig {
    /// Channels of the image embedding that the linear layer reads.
    pub embed: usize,
    /// Share of the embedding dropped in training, in `[0, 1)`.
    pub dropout: f32,
}

impl Default for ClassifyHeadConfig {
    fn default() -> Self {
        ClassifyHeadConfig { embed: 1280, dropout: 0.0 }
    }
}

impl ClassifyHeadConfig {
    fn validate(&self) -> Result<()> {
        if self.embed == 0 || self.embed > 1 << 16 {
            return Err(Error::Invalid(format!("embed must be in 1..=65536, got {}", self.embed)));
        }
        if !(0.0..1.0).contains(&self.dropout) {
            return Err(Error::Invalid(format!("dropout must be in [0, 1), got {}", self.dropout)));
        }
        Ok(())
    }
}

/// The feature extractor of a [`FoloClassifier`].
pub enum ClassifierBackbone {
    /// The backbone of `folo-n..x`.
    V1(Box<Backbone>),
    /// The backbone of `folo2-n..x`.
    V2(Box<V2Backbone>),
}

impl ClassifierBackbone {
    /// The stride-32 features of images `[B, 3, H, W]`.
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        match self {
            Self::V1(b) => {
                let y = b.stage2.forward(&b.down2.forward(&b.stem.forward(x)?)?)?;
                let y = b.stage3.forward(&b.down3.forward(&y)?)?;
                let y = b.stage4.forward(&b.down4.forward(&y)?)?;
                let y = b.stage5.forward(&b.down5.forward(&y)?)?;
                b.psa.forward(&b.sppf.forward(&y)?)
            }
            Self::V2(b) => match &**b {
                V2Backbone::Cnn(b) => {
                    let y = b.stage2.forward(&b.down2.forward(&b.stem.forward(x)?)?)?;
                    let y = b.stage3.forward(&b.down3.forward(&y)?)?;
                    let mut y = b.stage4.forward(&b.down4.forward(&y)?)?;
                    if let Some(a) = &b.area_attn {
                        y = a.forward(&y)?;
                    }
                    let y = b.stage5.forward(&b.down5.forward(&y)?)?;
                    let y = b.hyper.forward(&b.sppf.forward(&y)?)?;
                    b.aifi.items().iter().try_fold(y, |y, block| block.forward(&y))
                }
                V2Backbone::Vit(v) => Ok(v.forward_pyramid(x)?.3),
                V2Backbone::ConvNeXt(c) => Ok(c.forward_pyramid(x)?.3),
            },
        }
    }

    fn first_weight(&self) -> &Tensor {
        match self {
            Self::V1(b) => &b.stem.conv.weight,
            Self::V2(b) => b.first_weight(),
        }
    }

    fn as_module(&self) -> &dyn Module {
        match self {
            Self::V1(b) => &**b,
            Self::V2(b) => &**b,
        }
    }
}

/// `Conv1×1 → global average pool → dropout → linear`. Tensor names: `conv.*`, `linear.*`.
pub struct ClassifyHead {
    /// `Conv(c5 → embed, 1×1)`.
    pub conv: ConvBnAct,
    /// `embed → nc`.
    pub linear: Linear,
}

impl_module_children!(ClassifyHead => conv, linear);

/// An image classifier (`folo-<scale>-classify` or `folo2-<scale>-classify`).
///
/// Its tensors are `backbone.*`, named and shaped as in the detector of the same config, and `head.*`. A new model is
/// in training mode; call [`Module::eval`] or [`FoloClassifier::fuse`] before predicting. (An opened file is ready.)
pub struct FoloClassifier {
    config: ModelConfig,
    head_config: ClassifyHeadConfig,
    classes: Arc<[String]>,
    imgsz: u32,
    mode: Mode,
    fused: bool,
    /// Draws the dropout masks. Seeded, so a run can be repeated.
    dropout_rng: Mutex<Rng>,
    /// The feature extractor.
    pub backbone: ClassifierBackbone,
    /// The pooled linear head.
    pub head: ClassifyHead,
}

impl FoloClassifier {
    /// Builds a classifier on the backbone of `config`, with `config.num_classes` classes, initialised from seed 0.
    /// The detection settings of `config` (head, DFL, …) have no effect.
    pub fn new(config: &ModelConfig) -> Result<Self> {
        Self::with_rng(config, ClassifyHeadConfig::default(), &mut Rng::seed(0))
    }

    /// Builds a classifier with its own head settings and initial weights drawn from `rng`.
    pub fn with_rng(config: &ModelConfig, head: ClassifyHeadConfig, rng: &mut Rng) -> Result<Self> {
        head.validate()?;
        // The whole detector is built and all but its backbone dropped, so both have the same initial weights.
        Self::on_backbone_of(Detector::from_model_config(config, rng)?, config, head, rng)
    }

    /// Puts a fresh head with valid settings on the backbone of the `detector` of `config`.
    fn on_backbone_of(
        detector: Detector,
        config: &ModelConfig,
        head: ClassifyHeadConfig,
        rng: &mut Rng,
    ) -> Result<Self> {
        let classes = detector.classes().into();
        let (c5, backbone) = match detector {
            Detector::V1(m) => (m.backbone_channels()[2], ClassifierBackbone::V1(Box::new(m.backbone))),
            Detector::V2(m) => (m.backbone_channels()[2], ClassifierBackbone::V2(Box::new(m.backbone))),
        };
        let mut init = Init { rng, bn_eps: config.bn_eps, bn_momentum: config.bn_momentum };
        let conv = init.conv(c5, head.embed, 1, 1);
        let linear = Linear::new(head.embed, config.num_classes, true, init.rng);
        Ok(FoloClassifier {
            config: config.clone(),
            head_config: head,
            classes,
            imgsz: DEFAULT_IMGSZ,
            mode: Mode::new(),
            fused: false,
            dropout_rng: Mutex::new(Rng::seed(0)),
            backbone,
            head: ClassifyHead { conv, linear },
        })
    }

    /// An unfused `F32` model of the same shape on the CPU. Its weights do not matter.
    pub(super) fn twin(&self) -> Result<Self> {
        let detector = Detector::for_ema(&self.config)?;
        let mut twin = Self::on_backbone_of(detector, &self.config, self.head_config, &mut Rng::seed(0))?;
        twin.classes = self.classes.clone();
        twin.imgsz = self.imgsz;
        Ok(twin)
    }

    /// A fused `F32` copy on the CPU.
    fn fused_copy(&self) -> Result<Self> {
        let mut copy = self.twin()?;
        if self.fused {
            copy.fuse()?;
        }
        copy_named_tensors(self, &copy, "FoloClassifier::export", true)?;
        copy.fuse()?;
        Ok(copy)
    }

    /// The config this model was built from.
    pub fn config(&self) -> &ModelConfig {
        &self.config
    }

    /// The settings of the head.
    pub fn head_config(&self) -> ClassifyHeadConfig {
        self.head_config
    }

    /// Changes the share of the embedding dropped in training.
    pub fn set_dropout(&mut self, dropout: f32) -> Result<()> {
        let head = ClassifyHeadConfig { dropout, ..self.head_config };
        head.validate()?;
        self.head_config = head;
        Ok(())
    }

    /// Restarts the stream of dropout masks from `seed`.
    pub fn seed_dropout(&mut self, seed: u64) {
        self.dropout_rng = Mutex::new(Rng::seed(seed));
    }

    /// `"folo-n-classify"`, `"folo2-s-classify"`, …
    pub fn arch(&self) -> String {
        FORMAT.arch(&self.config)
    }

    /// Number of classes.
    pub fn num_classes(&self) -> usize {
        self.config.num_classes
    }

    /// Class names, by id.
    pub fn classes(&self) -> &[String] {
        &self.classes
    }

    /// Sets the class names, one per class.
    pub fn set_classes(&mut self, classes: Vec<String>) -> Result<()> {
        check_classes(&classes, self.num_classes())?;
        self.classes = classes.into();
        Ok(())
    }

    /// The image size stored in the file: the size to run the model at.
    pub fn imgsz(&self) -> u32 {
        self.imgsz
    }

    /// Sets [`FoloClassifier::imgsz`].
    pub fn set_imgsz(&mut self, imgsz: u32) {
        self.imgsz = imgsz;
    }

    /// Where the weights are.
    pub fn device(&self) -> Device {
        self.backbone.first_weight().device()
    }

    /// Whether the BatchNorms are folded into the convolutions.
    pub fn is_fused(&self) -> bool {
        self.fused
    }

    /// Folds every BatchNorm into its convolution, in place, and switches to evaluation mode.
    pub fn fuse(&mut self) -> Result<()> {
        self.eval();
        if !self.fused {
            match &mut self.backbone {
                ClassifierBackbone::V1(b) => b.fuse_()?,
                ClassifierBackbone::V2(b) => b.fuse_()?,
            }
            self.head.conv.fuse_()?;
            self.fused = true;
        }
        Ok(())
    }

    /// Moves the weights to `device`, in place.
    pub fn to_device(&mut self, device: Device) -> Result<()> {
        Module::to_device(self, device)
    }

    /// Converts the weights to `F32` or `F16`, in place.
    pub fn to_dtype(&mut self, dtype: DType) -> Result<()> {
        Module::to_dtype(self, dtype)
    }

    /// The image embedding `[B, embed]` that the last layer classifies: useful for search and clustering.
    pub fn embed(&self, x: &Tensor) -> Result<Tensor> {
        let (_, c, h, w) = x.dims4()?;
        if c != self.config.in_channels || h == 0 || w == 0 || h % STRIDE != 0 || w % STRIDE != 0 {
            return Err(Error::Invalid(format!(
                "a classifier needs images [B, {}, H, W] with sides that are multiples of {STRIDE}, got {:?}",
                self.config.in_channels,
                x.dims()
            )));
        }
        let dtype = self.backbone.first_weight().dtype();
        let x = if x.dtype() == dtype { x.clone() } else { x.to_dtype(dtype)? };
        let y = self.head.conv.forward(&self.backbone.forward(&x)?)?;
        Ok(y.mean([2, 3], false)?)
    }

    /// The logits `[B, nc]` of images `[B, 3, H, W]` in `0..1`, with sides that are multiples of 32.
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let y = self.embed(x)?;
        self.head.linear.forward(&self.dropout(y)?)
    }

    /// Drops random features in training and scales the rest up, so that evaluation needs no change.
    pub(super) fn dropout(&self, y: Tensor) -> Result<Tensor> {
        let p = self.head_config.dropout;
        if p == 0.0 || !self.is_training() {
            return Ok(y);
        }
        let keep = 1.0 / (1.0 - p);
        let mask: Vec<f32> = {
            let mut rng = self.dropout_rng.lock().unwrap_or_else(PoisonError::into_inner);
            (0..y.numel()).map(|_| if rng.next_f32() < p { 0.0 } else { keep }).collect()
        };
        let mask = Tensor::from_vec(mask, y.dims())?.to_dtype(y.dtype())?.to_device(y.device())?;
        Ok(y.mul(&mask)?)
    }

    /// Classifies a batch of prepared images. Call [`Module::eval`] or [`FoloClassifier::fuse`] first.
    pub fn classify(&self, x: &Tensor) -> Result<Vec<ClassificationResult>> {
        let _g = no_grad();
        let logits = self.forward(x)?;
        let logits = if logits.dtype() == DType::F32 { logits } else { logits.to_dtype(DType::F32)? };
        let probs = host_f32(&logits.softmax(1)?)?;
        let rows = probs.chunks_exact(self.num_classes());
        Ok(rows.map(|p| ClassificationResult::new(p.to_vec(), self.classes.clone())).collect())
    }

    /// Classifies one image of any size, from its central square at [`FoloClassifier::imgsz`].
    pub fn predict(&self, image: &folo_data::Image) -> Result<ClassificationResult> {
        let side = self.imgsz as usize;
        let square = folo_data::dataset::classify::center_crop(image, self.imgsz);
        let x = Tensor::from_vec(folo_data::dataset::image_to_chw(&square), [1, 3, side, side])?;
        Ok(self.classify(&x.to_device(self.device())?)?.remove(0))
    }

    /// The metadata of a file with these weights (`folo.task = "classify"`), without metrics and a creation time.
    pub fn metadata(&self) -> Result<FileMetadata> {
        let (classes, imgsz) = (self.classes.to_vec(), self.imgsz);
        let config = FORMAT.task_config(self.config.clone(), classes, imgsz, self.head_config);
        FORMAT.metadata(&config, self.fused)
    }

    /// Writes the current weights to a `.folo` file with `folo.task = "classify"`.
    pub fn save(&self, path: impl AsRef<Path>) -> Result<()> {
        save_weights_any(path, &self.metadata()?, self)
    }

    /// Writes a fused copy of the weights in `dtype`, for inference. The model does not change.
    pub fn export(&self, path: impl AsRef<Path>, dtype: FloatDType) -> Result<()> {
        let fused = self.fused_copy()?;
        export_module_any(path, &fused.metadata()?, &fused, dtype, false)
    }

    /// Builds the model a classifier `.folo` file describes and loads its weights.
    pub fn from_file(file: &FoloFile, purpose: Purpose) -> Result<Self> {
        let config = FORMAT.config::<ClassifyHeadConfig>(file)?;
        config.task.validate()?;
        let mut rng = Rng::seed(0);
        let detector = Detector::for_task_file(file, &config.detector, purpose, &mut rng)?;
        let mut model = Self::on_backbone_of(detector, &config.detector, config.task, &mut rng)?;
        model.set_classes(config.classes)?;
        model.set_imgsz(config.imgsz);
        if file.file_metadata().fused() {
            model.fuse()?;
        }
        file.load(&model, &LoadOptions::strict(purpose))?;
        if purpose == Purpose::Inference {
            model.eval();
        }
        Ok(model)
    }

    /// Opens a classifier `.folo` file for inference.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        Self::from_file(&FoloFile::open(path)?, Purpose::Inference)
    }

    /// Initialises this model from another one's file: the backbone from a detector or OBB model, and the head too from
    /// a classifier. Tensors that do not match keep their values, and so does the last layer when the class names
    /// differ. Fails for a file of another model family (`folo2-n` for a `folo-n-classify`), whose tensors mean
    /// something else even where a name and shape agree.
    pub fn transfer_from(&self, file: &FoloFile) -> Result<LoadReport> {
        let arch = file.file_metadata().arch();
        if arch.split('-').next() != Some(self.config.family.as_str()) {
            return Err(Error::Load(format!("the weights of a `{arch}` do not fit a `{}`", self.arch())));
        }
        let classifier = file.task().as_str() == FORMAT.task;
        let same_classes = classifier
            && FORMAT.config::<ClassifyHeadConfig>(file)?.classes.as_slice() == self.classes.as_ref();
        let mut part = self.named_tensors();
        // The `head.*` of a detector is something else.
        part.retain(|t| match t.name.strip_prefix("head.") {
            Some(name) => classifier && (same_classes || !name.starts_with("linear.")),
            None => true,
        });
        let report = file.load(&Transfer(part), &LoadOptions::partial(Purpose::Training))?;
        if !report.loaded.iter().any(|n| n.starts_with("backbone.")) {
            return Err(Error::Load(format!(
                "no backbone tensor of this `{arch}` file fits a `{}`",
                self.arch()
            )));
        }
        Ok(report)
    }
}

impl Module for FoloClassifier {
    fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
        f("backbone", self.backbone.as_module());
        f("head", &self.head);
    }

    fn mode(&self) -> Option<&Mode> {
        Some(&self.mode)
    }
}

/// The tensors of a classifier that a file may overwrite.
struct Transfer(Vec<NamedTensor>);

impl Module for Transfer {
    fn visit_tensors(&self, f: &mut dyn FnMut(&str, &Tensor, TensorKind)) {
        self.0.iter().for_each(|t| f(&t.name, &t.tensor, t.kind));
    }
}
