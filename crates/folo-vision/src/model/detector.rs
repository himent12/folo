//! Unified [`Detector`] abstraction over FOLO v1 ([`FoloModel`]) and FOLO v2-Iso ([`FoloV2Model`]).
//!
//! Lets [`crate::train::Trainer`], [`crate::Predictor`], [`crate::val::validate_detector`], and distillation
//! teachers support both `folo-*` and `folo2-*` end to end without breaking any existing `FoloModel` APIs.

use std::path::Path;

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor};
use folo_nn::io::{FoloFile, LoadReport, Metadata, ModelConfig, ModelFile, Purpose};
use folo_nn::{Mode, Module, Result};

use crate::boxes::Xyxy;
use crate::model::v2::{
    CrossKdFeatures, DEFAULT_IOU_FUSION_ALPHA, FoloV2Config, FoloV2Model, HeadOutputV2, SparseTrainContext,
    SparseTrainOutputs,
};
use crate::model::{FoloModel, HeadMode, HeadOutput, quant};
use crate::nms::{Detection, NmsConfig};

crate::pub_structs! {
    /// Raw forward output of a [`Detector`]: standard [`HeadOutput`] plus optional FOLO v2 `iou_raw` logits.
    #[derive(Clone)]
    pub struct DetectorOutput {
        pub head: HeadOutput => "Box/class logits (`o2m` + optional training-mode `o2o`), anchors, and head metadata.",
        pub iou_raw: Option<Tensor> => "Optional `[B, 1, A]` localization-quality logits emitted by [`FoloV2Model`] when `iou_head == true`.",
        pub aux_box_raw: Vec<Tensor> => "Intermediate Looped-FDR box logits emitted by [`FoloV2Model`] in training mode when `fdr_loops >= 1`.",
    }
    /// Training-pass bundle returned by [`Detector::forward_training_taps`] for auxiliary backbone supervision
    /// (`aux_head_gain > 0`), CWD / VFM neck distillation, and optional CrossKD without redundant compute.
    pub struct DetectorTrainingTaps {
        pub output: DetectorOutput => "Main head training output.",
        pub backbone_taps: [Tensor; 3] => "Backbone `[P3, P4, P5]` taps fed directly into [`crate::train::AuxBackboneHead`].",
        pub neck_pyramid: [Tensor; 3] => "Pre-head neck `[P3, P4, P5]` pyramid for CWD and/or VFM distillation.",
        pub cross_features: Option<CrossKdFeatures> => "Intermediate head features when CrossKD is active.",
    }
    /// Training-pass bundle returned by [`Detector::forward_sparse_train`] for `SparseQueryRefiner`
    /// intermediate-layer auxiliary supervision and/or Contrastive Denoising Training (CDN).
    pub struct DetectorSparseTrainingPass {
        pub output: DetectorOutput => "Main head training output.",
        pub sparse: SparseTrainOutputs => "Training-only `SparseQueryRefiner` intermediate layer outputs and optional CDN loss.",
        pub neck_pyramid: Option<[Tensor; 3]> => "Optional pre-head neck `[P3, P4, P5]` pyramid.",
        pub backbone_taps: Option<[Tensor; 3]> => "Optional backbone `[P3, P4, P5]` taps for `AuxBackboneHead`.",
        pub cross_features: Option<CrossKdFeatures> => "Optional intermediate head features when CrossKD is active.",
    }
}

impl DetectorOutput {
    crate::short_fns!(
        pub fn from_v1(head: HeadOutput) -> Self => Self { head, iou_raw: None, aux_box_raw: Vec::new() } => "Wrap a FOLO v1 [`HeadOutput`] (`iou_raw = None`, `aux_box_raw` empty).";
        pub fn from_v2(out: HeadOutputV2) -> Self => { let (iou_raw, aux_box_raw) = (out.iou_raw.clone(), out.aux_box_raw.clone()); Self { head: out.into_head_output(), iou_raw, aux_box_raw } } => "Wrap a FOLO v2 [`HeadOutputV2`], preserving `iou_raw` and `aux_box_raw`.";
        pub fn default_iou_alpha() -> f32 => DEFAULT_IOU_FUSION_ALPHA => "Default IoU-fusion exponent ([`DEFAULT_IOU_FUSION_ALPHA`]).";
    );

    /// Decode `(boxes, scores)` per image, fusing `iou_raw` with exponent `iou_alpha` when present.
    pub fn decode_images(&self, iou_alpha: f32) -> Result<Vec<(Vec<Xyxy>, Vec<f32>)>> {
        crate::model::predict::check_unit("DetectorOutput::decode_images", "iou_alpha", iou_alpha)?;
        if self.iou_raw.is_some() && iou_alpha > 0.0 {
            self.as_v2_output().decode_images(iou_alpha)
        } else {
            self.head.decode_images()
        }
    }

    /// Decode and post-process detections per image, fusing `iou_raw` with exponent `iou_alpha` when present
    /// and forwarding `iou_raw` logits into post-rescoring calibration when `nms.iou_rank_blend > 0`.
    pub fn detections(&self, nms: &NmsConfig, iou_alpha: f32) -> Result<Vec<Vec<Detection>>> {
        crate::model::predict::check_iou_detections(
            "DetectorOutput::detections",
            nms,
            self.iou_raw.is_some(),
            iou_alpha,
        )?;
        if self.iou_raw.is_some() && (iou_alpha > 0.0 || nms.wants_iou_logits()) {
            self.as_v2_output().detections(nms, iou_alpha)
        } else {
            self.head.detections(nms)
        }
    }

    fn as_v2_output(&self) -> HeadOutputV2 {
        HeadOutputV2 {
            box_raw: self.head.box_raw.clone(),
            cls_raw: self.head.cls_raw.clone(),
            iou_raw: self.iou_raw.clone(),
            aux_box_raw: self.aux_box_raw.clone(),
            mode: self.head.mode,
            o2o: self.head.o2o.clone(),
            anchors: self.head.anchors.clone(),
            reg_max: self.head.reg_max,
            num_classes: self.head.num_classes,
        }
    }
}

/// A FOLO detector: either v1 (`folo-n..x`) or v2-Iso (`folo2-n..x`).
pub enum Detector {
    /// FOLO v1 (`folo-n/s/m/l/x`).
    V1(Box<FoloModel>),
    /// FOLO v2-Iso (`folo2-n/s/m/l/x`).
    V2(Box<FoloV2Model>),
}

impl From<FoloModel> for Detector {
    fn from(m: FoloModel) -> Self {
        Detector::V1(Box::new(m))
    }
}

impl From<FoloV2Model> for Detector {
    fn from(m: FoloV2Model) -> Self {
        Detector::V2(Box::new(m))
    }
}

macro_rules! match_det {
    ($self:expr, |$m:ident| $body:expr) => {
        match $self {
            Detector::V1($m) => $body,
            Detector::V2($m) => $body,
        }
    };
}

macro_rules! delegate {
    ($($(#[$meta:meta])* $vis:vis fn $name:ident(&self $(, $arg:ident : $ty:ty)* $(,)?) $(-> $ret:ty)? => $doc:literal;)*) => {
        $(#[doc = $doc] $(#[$meta])* $vis fn $name(&self $(, $arg: $ty)*) $(-> $ret)? { match_det!(self, |m| m.$name($($arg),*)) })*
    };
    (mut $($(#[$meta:meta])* $vis:vis fn $name:ident(&mut self $(, $arg:ident : $ty:ty)* $(,)?) $(-> $ret:ty)? => $doc:literal;)*) => {
        $(#[doc = $doc] $(#[$meta])* $vis fn $name(&mut self $(, $arg: $ty)*) $(-> $ret)? { match_det!(self, |m| m.$name($($arg),*)) })*
    };
}

macro_rules! load_det {
    ($file:expr, |$M:ident| $call:expr) => {
        if $file.metadata().config.is_v2() {
            type $M = FoloV2Model;
            $call
        } else {
            type $M = FoloModel;
            $call
        }
    };
}

impl Detector {
    /// Construct a `V1` or `V2` detector from a validated `.folo` [`ModelConfig`] and RNG.
    pub fn from_model_config(mc: &ModelConfig, rng: &mut Rng) -> Result<Self> {
        mc.validate()?;
        if mc.is_v2() {
            Ok(FoloV2Model::with_rng(FoloV2Config::from_model_config(mc)?, rng)?.into())
        } else {
            Ok(FoloModel::with_rng(mc.clone(), rng)?.into())
        }
    }

    crate::short_fns!(
        pub fn new(mc: &ModelConfig) -> Result<Self> => Self::from_model_config(mc, &mut Rng::seed(0)) => "Construct a `V1` or `V2` detector from a validated `.folo` [`ModelConfig`] using seed `0`.";
        pub(crate) fn for_ema(mc: &ModelConfig) -> Result<Self> => Self::placeholder(mc, super::LayerInit::Ema(mc)) => "Unfused storage for a complete copy by `ModelEma`. Never use for a partial transfer.";
        pub fn from_file(file: &ModelFile, purpose: Purpose) -> Result<(Self, LoadReport)> => load_det!(file, |M| M::from_file(file, purpose).map(|(m, r)| (m.into(), r))) => "Load a `.folo` file (auto-dispatching `folo-*` vs `folo2-*` from `folo.config.family`).";
        pub fn open(path: impl AsRef<Path>) -> Result<Self> => Ok(Self::from_file(&ModelFile::open(path)?, Purpose::Inference)?.0) => "Open a `.folo` file for inference (auto-dispatching v1 vs v2).";
        pub fn load(&self, file: &ModelFile, opts: folo_nn::io::LoadOptions) -> Result<LoadReport> => match_det!(self, |m| m.load(file, opts)) => "Load `file` into this detector with `opts` (docs/FORMAT.md loading rules).";
        pub fn from_file_for_inference(file: &ModelFile, device: Device, dtype: DType) -> Result<Self> => load_det!(file, |M| Ok(M::from_file_for_inference(file, device, dtype)?.into())) => "Load a fused, eval-mode detector onto `device` at `dtype` (`F32` or `F16`).";
        pub fn from_file_int8(file: &ModelFile) -> Result<Self> => load_det!(file, |M| Ok(M::from_file_int8(file)?.into())) => "Load a fused CPU `F32` detector (`folo-*` or `folo2-*`) from `file` and attach its stored `folo.quant` int8 calibration plan.";
        pub fn open_int8(path: impl AsRef<Path>) -> Result<Self> => Self::from_file_int8(&ModelFile::open(path)?) => "Open a quantized `.folo` file (`folo-*` or `folo2-*`) for CPU int8 inference.";
    );

    /// The detector `mc` inside a task model that `file` will be loaded into. For inference it holds zeros instead of
    /// weights drawn from `rng`, so load every tensor that the task model keeps. When the file is fused, call
    /// [`Detector::fuse`] before the load: the layers are folded already, but not marked as such.
    pub(crate) fn for_task_file(
        file: &FoloFile,
        mc: &ModelConfig,
        purpose: Purpose,
        rng: &mut Rng,
    ) -> Result<Self> {
        let fused = file.file_metadata().fused();
        match purpose {
            Purpose::Inference => Self::placeholder(mc, super::LayerInit::Load { config: mc, fused }),
            Purpose::Training => Self::from_model_config(mc, rng),
        }
    }

    fn placeholder(mc: &ModelConfig, mut init: super::LayerInit) -> Result<Self> {
        mc.validate()?;
        if mc.is_v2() {
            Ok(FoloV2Model::build(FoloV2Config::from_model_config(mc)?, &mut init)?.into())
        } else {
            Ok(FoloModel::build(mc.clone(), &mut init)?.into())
        }
    }

    /// Construct the exact target topology from `meta` for strict or controlled subset loading.
    pub(crate) fn for_strict_load(meta: &Metadata, purpose: Purpose) -> Result<Self> {
        use crate::model::io::ModelIo;
        if meta.config.is_v2() {
            Ok(FoloV2Model::for_strict_load(meta, purpose)?.into())
        } else {
            Ok(FoloModel::for_strict_load(meta, purpose)?.into())
        }
    }

    crate::short_fns! {
        pub fn as_v1(&self) -> Option<&FoloModel> => match self { Detector::V1(m) => Some(m), Detector::V2(_) => None } => "Borrow the underlying FOLO v1 model, if this is `Detector::V1`.";
        pub fn as_v2(&self) -> Option<&FoloV2Model> => match self { Detector::V1(_) => None, Detector::V2(m) => Some(m) } => "Borrow the underlying FOLO v2 model, if this is `Detector::V2`.";
        pub fn is_v2(&self) -> bool => matches!(self, Detector::V2(_)) => "True if this is a FOLO v2 (`folo2-*`) model.";
        pub fn family(&self) -> &'static str => if self.is_v2() { "folo2" } else { "folo" } => "Model family identifier (`\"folo\"` for v1 or `\"folo2\"` for v2-Iso).";
        pub fn scale(&self) -> &str => match_det!(self, |m| m.config().scale.as_str()) => "Model scale identifier (`\"n\"`, `\"s\"`, `\"m\"`, `\"l\"`, `\"x\"`).";
        pub fn in_channels(&self) -> usize => match_det!(self, |m| m.config().in_channels) => "Expected input image channel count (`3` for RGB).";
        pub fn has_iou_head(&self) -> bool => matches!(self, Detector::V2(m) if m.config().iou_head) => "True when this is a FOLO v2 model with an `iou_out` localization-quality head branch.";
        pub fn checkpoint_profile(&self) -> crate::preset::CheckpointProfile => crate::preset::CheckpointProfile::from_detector(self) => "Static checkpoint capabilities used for checkpoint-aware inference preset resolution.";
    }

    delegate! {
        pub fn arch(&self) -> String => "Architecture identifier (`\"folo-n\"`, `\"folo2-n\"`, ...).";
        pub fn num_classes(&self) -> usize => "Number of classes.";
        pub fn classes(&self) -> &[String] => "Class names (`folo.classes`).";
        pub fn imgsz(&self) -> u32 => "Default image size (`folo.imgsz`).";
        pub fn coco_fit(&self) -> bool => "Whether this checkpoint is recognized as COCO-fitted (`folo.coco_fit = \"true\"` or published COCO release).";
        pub(crate) fn embedded_tables(&self) -> crate::readout::EmbeddedTables => "Embedded calibration/edge tables stored in checkpoint metadata.";
        pub fn strides(&self) -> [u32; 3] => "Detection head strides (`[8, 16, 32]`).";
        pub fn neck_channels(&self) -> [usize; 3] => "Channel widths `[C_P3, C_P4, C_P5]` of the three neck feature maps entering the head.";
        pub fn has_o2o(&self) -> bool => "Whether the model has the one-to-one head branch.";
        pub fn head_mode(&self) -> HeadMode => "Active evaluation head mode.";
        pub fn device(&self) -> Device => "Device holding the model weights.";
        pub fn dtype(&self) -> DType => "Floating dtype of the model weights.";
        pub fn is_fused(&self) -> bool => "True once Conv+BN (and v2 `WS-QARepConv3x3`) are fused.";
        pub fn metadata(&self) -> Result<Metadata> => "`.folo` weights metadata.";
        pub fn transfer_from(&self, file: &ModelFile) -> Result<LoadReport> => "Partial transfer load from `file`.";
        pub fn transfer_from_with_ema(&self, file: &ModelFile, load_ema: bool) -> Result<LoadReport> => "Transfer learning with optional EMA source selection (`ema.*` namespace when `load_ema` is true).";
        pub fn transfer_from_with_options(&self, file: &ModelFile, load_ema: bool, match_classes: bool) -> Result<(LoadReport, Option<super::class_transfer::ClassTransferReport>)> => "Transfer learning with optional EMA source selection and semantic class-name partial row transfer.";
        pub fn set_forward_plans(&self, on: bool) => "Enable or disable recorded GPU forward plans (`folo-*` and `folo2-*`).";
        pub fn set_forward_plan_limit(&self, limit: Option<usize>) => "Cap the number of cached GPU forward plans for this detector (`None` uses the context limit).";
        pub fn forward_plan_limit(&self) -> Option<usize> => "Active per-detector GPU forward plan cap (`None` uses the context limit).";
        pub fn plan_replays(&self) -> u64 => "Number of GPU forwards or candidate-first passes answered from a recorded plan so far.";
        pub fn plan_refusal(&self) -> Option<String> => "Why the last recording of this detector's forward did not become a GPU plan, if any.";
        pub fn int8(&self) -> Option<&quant::Calibration> => "The calibration of the active int8 plan, if enabled.";
        #[inline] pub(crate) fn has_int8_u8_stem(&self) -> bool => "Cheap O(1) pre-check indicating whether CPU direct `u8` stem execution is configured on this detector.";
        pub(crate) fn int8_u8_stem_plan(&self) -> Option<std::sync::Arc<quant::Int8Plan>> => "Active int8 plan when CPU direct `u8` stem inference applies (validating the weight stamp once).";
    }

    delegate! { mut
        pub fn set_classes(&mut self, classes: Vec<String>) -> Result<()> => "Set class names (`folo.classes`).";
        pub fn set_imgsz(&mut self, imgsz: u32) => "Set default image size (`folo.imgsz`).";
        pub fn set_coco_fit(&mut self, coco_fit: bool) => "Set whether COCO-fitted post-processing (`dfl-rank`, `refine_edges`) applies to this detector.";
        pub fn set_head_mode(&mut self, mode: HeadMode) -> Result<()> => "Set active evaluation head mode.";
        pub fn to_device(&mut self, device: Device) -> Result<()> => "Move weights and buffers to `device` in place.";
        pub fn to_dtype(&mut self, dtype: DType) -> Result<()> => "Cast floating weights and buffers to `dtype` in place.";
        pub fn fuse(&mut self) -> Result<()> => "Fold BatchNorms (and v2 `WS-QARepConv3x3` multi-branch convs) in place.";
        pub fn set_int8(&mut self, cal: Option<quant::Calibration>) -> Result<()> => "Enable or disable CPU int8 calibration plan (`folo-*` and `folo2-*`).";
    }

    crate::short_fns! {
        pub fn reg_max(&self) -> usize => match_det!(self, |m| m.head.reg_max) => "DFL bins per side (`reg_max`).";
        pub fn dfl_margin(&self) -> u32 => match_det!(self, |m| m.config().dfl_margin) => "Offset in input pixels for signed DFL side distances.";
        pub fn set_o2o_detach(&mut self, detach: bool) => match_det!(self, |m| m.head.o2o_detach = detach) => "Set `o2o_detach` during training.";
        pub fn set_grad_checkpoint(&mut self, on: bool) => if let Detector::V2(m) = self { m.set_grad_checkpoint(on); } => "Enable or disable per-block gradient checkpointing on ViT backbones (no-op on CNN / v1 models).";
        pub fn grad_checkpoint(&self) -> bool => matches!(self, Detector::V2(m) if m.grad_checkpoint()) => "Whether per-block gradient checkpointing is active (`false` on CNN / v1 models).";
        pub fn fused_eval_clone(&self) -> Result<Self> => match_det!(self, |m| Ok(m.fused_eval_clone()?.into())) => "Detached, fused, eval-mode clone on the same device and dtype.";
        pub fn eval_backbone(&self) => match_det!(self, |m| m.backbone.eval()) => "Switch backbone BatchNorms to eval mode (for `freeze_backbone_epochs`).";
        pub fn backbone_parameters(&self) -> Vec<Tensor> => match_det!(self, |m| m.backbone.parameters()) => "All trainable parameters inside `backbone.*`.";
        pub fn forward(&self, x: &Tensor) -> Result<DetectorOutput> => self.forward_head(x, self.head_mode()) => "Run forward pass using active `head_mode()`.";
        pub fn forward_with_pyramid(&self, x: &Tensor) -> Result<(DetectorOutput, [Tensor; 3])> => self.forward_head_with_pyramid(x, self.head_mode()) => "Run forward pass using active `head_mode()`, also returning the `[P3, P4, P5]` neck features.";
        pub fn cross_kd_widths(&self) -> (usize, usize) => match self { Detector::V1(m) => m.head.cross_kd_widths(), Detector::V2(m) => (m.head.c_box, m.head.c_cls) } => "Channel widths `(c_box, c_cls)` of intermediate head features returned for CrossKD.";
    }

    /// Run forward pass once, returning `(output, [P3, P4, P5], CrossKdFeatures)` for CrossKD.
    pub fn forward_with_pyramid_and_cross_features(
        &self,
        x: &Tensor,
    ) -> Result<(DetectorOutput, [Tensor; 3], CrossKdFeatures)> {
        match_det!(self, |m| {
            let (out, pyr, cross) = m.forward_with_pyramid_and_cross_features(x)?;
            Ok((out.into_det_out(), pyr, cross))
        })
    }

    /// Run forward pass once, returning [`DetectorTrainingTaps`] for auxiliary backbone supervision,
    /// CWD / VFM distillation, and optional CrossKD.
    pub fn forward_training_taps(&self, x: &Tensor, want_cross_kd: bool) -> Result<DetectorTrainingTaps> {
        match_det!(self, |m| {
            let taps = m.forward_training_taps(x, want_cross_kd)?;
            Ok(DetectorTrainingTaps {
                output: taps.output.into_det_out(),
                backbone_taps: taps.backbone_taps,
                neck_pyramid: taps.neck_pyramid,
                cross_features: taps.cross_features,
            })
        })
    }

    /// Run one training forward pass with opt-in `SparseQueryRefiner` intermediate-layer auxiliary
    /// supervision and/or Contrastive Denoising Training (CDN).
    pub fn forward_sparse_train(
        &self,
        x: &Tensor,
        want_backbone: bool,
        want_pyramid: bool,
        want_cross_kd: bool,
        sparse_ctx: &SparseTrainContext<'_>,
    ) -> Result<DetectorSparseTrainingPass> {
        match self {
            Detector::V1(_) => Err(folo_nn::Error::Invalid(
                "Detector::forward_sparse_train requires a FOLO v2 model with SparseQueryRefiner".into(),
            )),
            Detector::V2(m) => {
                let pass =
                    m.forward_sparse_train(x, want_backbone, want_pyramid, want_cross_kd, sparse_ctx)?;
                Ok(DetectorSparseTrainingPass {
                    output: DetectorOutput::from_v2(pass.output),
                    sparse: pass.sparse,
                    neck_pyramid: pass.neck_pyramid,
                    backbone_taps: pass.backbone_taps,
                    cross_features: pass.cross_features,
                })
            }
        }
    }

    /// Run forward pass selecting `mode` in eval mode.
    pub fn forward_head(&self, x: &Tensor, mode: HeadMode) -> Result<DetectorOutput> {
        match_det!(self, |m| Ok(m.forward_head(x, mode)?.into_det_out()))
    }

    /// Run forward pass selecting `mode` in eval mode, also returning the `[P3, P4, P5]` neck features.
    pub fn forward_head_with_pyramid(
        &self,
        x: &Tensor,
        mode: HeadMode,
    ) -> Result<(DetectorOutput, [Tensor; 3])> {
        match_det!(self, |m| {
            let (out, pyr) = m.forward_head_with_pyramid(x, mode)?;
            Ok((out.into_det_out(), pyr))
        })
    }
}

trait IntoDetectorOutput {
    fn into_det_out(self) -> DetectorOutput;
}
impl IntoDetectorOutput for HeadOutput {
    fn into_det_out(self) -> DetectorOutput {
        DetectorOutput::from_v1(self)
    }
}
impl IntoDetectorOutput for HeadOutputV2 {
    fn into_det_out(self) -> DetectorOutput {
        DetectorOutput::from_v2(self)
    }
}

impl Module for Detector {
    fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
        match_det!(self, |m| m.visit_children(f))
    }

    fn mode(&self) -> Option<&Mode> {
        match_det!(self, |m| m.mode())
    }
}
