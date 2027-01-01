//! [`FoloObbModel`]: a FOLO detector with an angle branch.

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, is_grad_enabled, no_grad};
use folo_data::dataset::obb::unletterbox;
use folo_data::{Letterbox, LetterboxOptions};
use folo_nn::io::{
    FileMetadata, FloatDType, FoloFile, LoadOptions, LoadReport, ModelConfig, ModelFile, Purpose,
};
use folo_nn::io::{export_module_any, save_weights_any};
use folo_nn::{Error, Mode, Module, Result};
use serde::{Deserialize, Serialize};
use std::path::Path;

use super::head::{AngleHead, ObbBranch, ObbOutput};
use super::{ObbDetection, ObbNmsConfig};
use crate::model::blocks::{Fuse, Init};
use crate::model::{Detector, HeadMode, copy_named_tensors};
use crate::predict::InputSize;
use crate::tasks::io::{TaskFormat, check_classes};

/// How OBB files are marked: `folo.task = "obb"`.
pub(crate) const FORMAT: TaskFormat = TaskFormat { task: "obb", family: "folo-obb", spec: 1 };

/// OBB files have no settings beyond the detector's.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct ObbSettings {}

/// An oriented-box detector (`folo-<scale>-obb` or `folo2-<scale>-obb`).
///
/// It is a whole FOLO detector (backbone, neck, box and class branches) with a third head branch that predicts an angle
/// per anchor. The box branch keeps its DFL distances, now measured to the object's own sides in the frame the angle
/// gives. The detector's tensors keep their names, so a detection checkpoint initialises everything but the angle
/// branch ([`FoloObbModel::transfer_from`]).
///
/// A config with `head = "o2o"` gives the NMS-free variant, trained with both assignments.
pub struct FoloObbModel {
    pub(crate) detector: Detector,
    pub(crate) angle: AngleHead,
    /// The one-to-one branch's own angle branch. A v2 model has none: its two branches share the box branch, so they
    /// share the angle too.
    pub(crate) o2o_angle: Option<AngleHead>,
}

impl FoloObbModel {
    /// Builds the model of `config`, initialised from seed 0.
    pub fn new(config: &ModelConfig) -> Result<Self> {
        Self::with_rng(config, &mut Rng::seed(0))
    }

    /// Builds the model of `config`, with initial weights drawn from `rng`.
    pub fn with_rng(config: &ModelConfig, rng: &mut Rng) -> Result<Self> {
        Self::check_config(config)?;
        Self::on_detector(Detector::from_model_config(config, rng)?, config, rng)
    }

    /// Refuses the settings of a detector that assume upright boxes.
    fn check_config(config: &ModelConfig) -> Result<()> {
        let refined = config.fdr_loops.unwrap_or(0) > 0 || config.sparse_refine_k.unwrap_or(0) > 0;
        for (unsupported, what) in [
            (config.dfl_margin != 0, "dfl_margin"),
            (config.iou_head == Some(true), "iou_head"),
            (refined, "fdr_loops and sparse_refine_k"),
        ] {
            if unsupported {
                return Err(Error::Invalid(format!(
                    "an OBB model does not support {what}: it assumes upright boxes"
                )));
            }
        }
        Ok(())
    }

    /// Adds fresh angle branches to the `detector` of `config`, which [`FoloObbModel::check_config`] accepts.
    fn on_detector(detector: Detector, config: &ModelConfig, rng: &mut Rng) -> Result<Self> {
        let channels = detector.neck_channels();
        let mut init = Init { rng, bn_eps: config.bn_eps, bn_momentum: config.bn_momentum };
        let angle = AngleHead::new(channels, &mut init)?;
        let o2o_angle = (detector.has_o2o() && !detector.is_v2())
            .then(|| AngleHead::new(channels, &mut init))
            .transpose()?;
        Ok(FoloObbModel { detector, angle, o2o_angle })
    }

    /// The detector config this model was built from.
    pub fn config(&self) -> Result<ModelConfig> {
        Ok(self.detector.metadata()?.config)
    }

    /// `"folo-n-obb"`, `"folo2-s-obb"`, …
    pub fn arch(&self) -> String {
        self.detector.arch() + "-obb"
    }

    /// Number of classes.
    pub fn num_classes(&self) -> usize {
        self.detector.num_classes()
    }

    /// Class names, by id.
    pub fn classes(&self) -> &[String] {
        self.detector.classes()
    }

    /// Sets the class names, one per class.
    pub fn set_classes(&mut self, classes: Vec<String>) -> Result<()> {
        self.detector.set_classes(classes)
    }

    /// The image size stored in the file: the size to run the model at.
    pub fn imgsz(&self) -> u32 {
        self.detector.imgsz()
    }

    /// Sets [`FoloObbModel::imgsz`].
    pub fn set_imgsz(&mut self, imgsz: u32) {
        self.detector.set_imgsz(imgsz)
    }

    /// Whether the model has an NMS-free one-to-one branch.
    pub fn has_o2o(&self) -> bool {
        self.detector.has_o2o()
    }

    /// The branch that predicts in evaluation mode.
    pub fn head_mode(&self) -> HeadMode {
        self.detector.head_mode()
    }

    /// Selects the branch that predicts in evaluation mode. Fails for `O2o` on a model without that branch.
    pub fn set_head_mode(&mut self, mode: HeadMode) -> Result<()> {
        self.detector.set_head_mode(mode)
    }

    /// Where the weights are.
    pub fn device(&self) -> Device {
        self.detector.device()
    }

    /// Whether the BatchNorms are folded into the convolutions.
    pub fn is_fused(&self) -> bool {
        self.detector.is_fused()
    }

    /// Folds every BatchNorm into its convolution, in place, and switches to evaluation mode.
    pub fn fuse(&mut self) -> Result<()> {
        self.eval();
        if !self.is_fused() {
            self.detector.fuse()?;
            self.angle.fuse_()?;
            self.o2o_angle.iter_mut().try_for_each(Fuse::fuse_)?;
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

    /// The angle branch that goes with box and class outputs of `mode`.
    pub(crate) fn angle_head(&self, mode: HeadMode) -> &AngleHead {
        match (mode, &self.o2o_angle) {
            (HeadMode::O2o, Some(own)) => own,
            _ => &self.angle,
        }
    }

    /// The raw outputs for images `[B, 3, H, W]` in `0..1`, with sides that are multiples of 32. The images may have
    /// another floating-point type than the weights.
    pub fn forward(&self, x: &Tensor) -> Result<ObbOutput> {
        let dtype = self.detector.dtype();
        let x = if x.dtype() == dtype { x.clone() } else { x.to_dtype(dtype)? };
        let (out, feats) = self.detector.forward_with_pyramid(&x)?;
        let head = out.head;
        let angle_raw = self.angle_head(head.mode).forward(&feats)?;
        let o2o = head
            .o2o
            .map(|(box_raw, cls_raw)| -> Result<ObbBranch> {
                // Like the branch it belongs to, the one-to-one angle does not train the backbone and neck.
                let feats = if is_grad_enabled() { feats.each_ref().map(Tensor::detach) } else { feats };
                let angle_raw = self.angle_head(HeadMode::O2o).forward(&feats)?;
                Ok(ObbBranch { box_raw, cls_raw, angle_raw })
            })
            .transpose()?;
        Ok(ObbOutput {
            main: ObbBranch { box_raw: head.box_raw, cls_raw: head.cls_raw, angle_raw },
            o2o,
            mode: head.mode,
            anchors: head.anchors,
            reg_max: head.reg_max,
            num_classes: head.num_classes,
        })
    }

    /// Detects rotated boxes in a batch of prepared images. Call [`Module::eval`] or [`FoloObbModel::fuse`] first.
    pub fn detect(&self, x: &Tensor, nms: &ObbNmsConfig) -> crate::Result<Vec<Vec<ObbDetection>>> {
        let _g = no_grad();
        self.forward(x)?.detections(nms)
    }

    /// Detects rotated boxes in one image of any size: fits it into the square of [`FoloObbModel::imgsz`] and maps the
    /// boxes back to the image's pixels.
    pub fn predict(&self, image: &folo_data::Image, nms: &ObbNmsConfig) -> crate::Result<Vec<ObbDetection>> {
        self.predict_at(image, self.imgsz(), nms)
    }

    /// [`FoloObbModel::predict`] with another network input: a number for the square of this side, or an [`InputSize`].
    pub fn predict_at(
        &self,
        image: &folo_data::Image,
        size: impl Into<InputSize>,
        nms: &ObbNmsConfig,
    ) -> crate::Result<Vec<ObbDetection>> {
        let (x, boxes) = self.network_input(std::slice::from_ref(image), size)?;
        let mut dets = self.detect(&x, nms)?.pop().unwrap_or_default();
        dets.retain_mut(|d| unletterbox(&d.bbox, &boxes[0]).map(|b| d.bbox = b).is_some());
        Ok(dets)
    }

    /// Images of any size as one batch for [`FoloObbModel::forward`], on the model's device, and where each lies in it.
    /// Images that would need different inputs share the square, also with [`InputSize::rect`].
    pub fn network_input(
        &self,
        images: &[folo_data::Image],
        size: impl Into<InputSize>,
    ) -> crate::Result<(Tensor, Vec<Letterbox>)> {
        let boxes = size.into().letterboxes(images, &self.detector)?;
        let [w, h] = boxes[0].out.map(|v| v as usize);
        let pad = LetterboxOptions::default().pad_value;
        let mut planes = Vec::with_capacity(images.len() * 3 * h * w);
        for (image, lb) in images.iter().zip(&boxes) {
            planes.extend(folo_data::dataset::image_to_chw(&lb.apply(image, pad)));
        }
        let x = Tensor::from_vec(planes, [images.len(), 3, h, w])?.to_device(self.device())?;
        Ok((x, boxes))
    }

    /// The metadata of a file with these weights (`folo.task = "obb"`), without metrics and a creation time.
    pub fn metadata(&self) -> Result<FileMetadata> {
        let (classes, imgsz) = (self.classes().to_vec(), self.imgsz());
        let config = FORMAT.task_config(self.config()?, classes, imgsz, ObbSettings {});
        FORMAT.metadata(&config, self.is_fused())
    }

    /// Writes the current weights to a `.folo` file with `folo.task = "obb"`.
    pub fn save(&self, path: impl AsRef<Path>) -> Result<()> {
        save_weights_any(path, &self.metadata()?, self)
    }

    /// Writes a fused copy of the weights in `dtype`, for inference. The model does not change.
    pub fn export(&self, path: impl AsRef<Path>, dtype: FloatDType) -> Result<()> {
        let fused = self.fused_copy()?;
        export_module_any(path, &fused.metadata()?, &fused, dtype, false)
    }

    /// An unfused `F32` model of the same shape on the CPU. Its weights do not matter.
    pub(super) fn twin(&self) -> Result<Self> {
        let config = self.config()?;
        let mut twin = Self::on_detector(Detector::for_ema(&config)?, &config, &mut Rng::seed(0))?;
        twin.set_classes(self.classes().to_vec())?;
        twin.set_imgsz(self.imgsz());
        twin.set_head_mode(self.head_mode())?;
        Ok(twin)
    }

    /// A fused `F32` copy on the CPU.
    fn fused_copy(&self) -> Result<Self> {
        let mut copy = self.twin()?;
        if self.is_fused() {
            copy.fuse()?;
        }
        copy_named_tensors(self, &copy, "FoloObbModel::export", true)?;
        copy.fuse()?;
        Ok(copy)
    }

    /// Builds the model an OBB `.folo` file describes and loads its weights.
    pub fn from_file(file: &FoloFile, purpose: Purpose) -> Result<Self> {
        let config = FORMAT.config::<ObbSettings>(file)?;
        Self::check_config(&config.detector)?;
        let mut rng = Rng::seed(0);
        let detector = Detector::for_task_file(file, &config.detector, purpose, &mut rng)?;
        let mut model = Self::on_detector(detector, &config.detector, &mut rng)?;
        check_classes(&config.classes, model.num_classes())?;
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

    /// Opens an OBB `.folo` file for inference.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        Self::from_file(&FoloFile::open(path)?, Purpose::Inference)
    }

    /// Initialises the detector part from a detection checkpoint: every tensor that matches is copied, and the class
    /// outputs are kept when the class lists differ. The angle branch keeps its own weights.
    pub fn transfer_from(&self, file: &ModelFile) -> Result<LoadReport> {
        self.detector.transfer_from(file)
    }
}

impl Module for FoloObbModel {
    fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
        self.detector.visit_children(f);
        f("angle", &self.angle);
        if let Some(a) = &self.o2o_angle {
            f("o2o_angle", a);
        }
    }

    fn mode(&self) -> Option<&Mode> {
        self.detector.mode()
    }
}
