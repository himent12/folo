//! The FOLO detector family `folo-n/s/m/l/x` (docs/MODEL.md §2–§6, §9).
//!
//! - [`FoloModel`]: backbone (Conv stem, C3k2 stages, SPPF, C2PSA), PAN-FPN neck and the detect head, built
//!   from a [`ModelConfig`] (`folo.config`) for any scale and class count. [`FoloModel::forward`] returns the
//!   raw training outputs of MODEL.md §6.3 as a [`HeadOutput`], with the anchors of the input size.
//! - [`blocks`] and [`head`]: the blocks of MODEL.md §2 and §6.1, with MODEL.md §5's tensor names.
//! - Inference: [`FoloModel::fuse`] folds every BatchNorm into its conv; [`FoloModel::predict_raw`] runs the
//!   forward pass, decodes the outputs (on their device) and runs [`crate::nms`] on the host.
//! - Devices: [`FoloModel::to_device`] moves the whole model in place; [`FoloModel::open_on`] loads onto a device.
//! - Weights: [`FoloModel::save`], [`FoloModel::export`], [`FoloModel::from_file`] /
//!   [`FoloModel::open`] and [`FoloModel::transfer_from`] (partial loading for a new class list) go through
//!   folo-nn's `.folo` format (docs/FORMAT.md).
//!
//! Files: `init.rs` (layer construction), [`blocks`] (§2), [`head`] (§6), `io.rs` (`.folo` weight IO), `predict/` (decode, DFL aux stats and
//! the raw prediction path, §6.4 and §9.3), `lazy.rs` and `lazy_gpu.rs` (candidate-first prediction on the CPU
//! and on a GPU, §9.5), [`quant`] (int8 inference, §9.6), and [`v2`] (FOLO v2-Iso clean-sheet model family).
//! This file holds [`FoloModel`] itself: construction for a scale and class count, the forward pass, fusion and
//! device moves.
//!
//! ```
//! use folo_core::{no_grad, Tensor};
//! use folo_nn::Module;
//! use folo_vision::model::{FoloModel, ModelConfig};
//!
//! # fn main() -> folo_nn::Result<()> {
//! let model = FoloModel::new(ModelConfig::new("n", 4)?)?;
//! assert_eq!(model.num_parameters(), 2_590_604);
//! model.eval();
//! let _g = no_grad();
//! let out = model.forward(&Tensor::zeros([1, 3, 64, 96]))?;
//! assert_eq!(out.box_raw.dims(), [1, 64, 8 * 12 + 4 * 6 + 2 * 3]);
//! assert_eq!(out.cls_raw.dims(), [1, 4, 126]);
//! # Ok(())
//! # }
//! ```

pub(crate) mod attn_simd;
pub mod blocks;
pub mod class_transfer;
mod common;
pub mod detector;
pub mod head;
mod init;
mod io;
mod lazy;
pub(crate) mod lazy_gpu;
mod predict;
pub mod quant;
pub mod v2;

pub use class_transfer::ClassTransferReport;
pub(crate) use common::{
    active_int8_plan, clone_active_int8, copy_for_fusing, copy_named_tensors, finalize_eval_clone,
    has_u8_stem, impl_detector_common, u8_stem_plan, validate_set_int8,
};
pub use detector::{Detector, DetectorOutput};

use folo_core::rng::Rng;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use folo_core::Tensor;
use folo_nn::{ConvBnAct, Error, Forward, Mode, Module, Result};

use crate::decode::Anchors;
use blocks::{C2Psa, C3k2, Init, Sppf, impl_fuse, impl_module_children};
use head::Detect;
pub use head::HeadMode;
use init::LayerInit;

pub use folo_nn::io::ModelConfig;
pub use lazy::ImageCandidates;
pub(crate) use predict::{DflAux, DflAuxOutputs, MultiLabelRows, pairs};
pub use predict::{ImagePrediction, RawPrediction};

/// The layer prefixes of MODEL.md §4, indexed by layer number (`""` for the parameter-free Upsample and Concat
/// layers). [`FoloModel::forward_traced`] reports outputs by the same index.
pub const LAYER_NAMES: [&str; 24] = [
    "backbone.stem",
    "backbone.down2",
    "backbone.stage2",
    "backbone.down3",
    "backbone.stage3",
    "backbone.down4",
    "backbone.stage4",
    "backbone.down5",
    "backbone.stage5",
    "backbone.sppf",
    "backbone.psa",
    "",
    "",
    "neck.td4",
    "",
    "",
    "neck.out3",
    "neck.down3",
    "",
    "neck.out4",
    "neck.down4",
    "",
    "neck.out5",
    "head",
];

/// The scale arithmetic of MODEL.md §3.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Scaling {
    /// Depth multiplier `d`.
    pub depth: f64,
    /// Width multiplier `w`.
    pub width: f64,
    /// Channel cap `M`, applied before the width multiplier.
    pub max_channels: usize,
    /// True for `m`, `l` and `x`: every C3k2 nests C3k blocks.
    pub force_c3k: bool,
}

impl Scaling {
    /// The scaling of a validated config.
    pub fn of(config: &ModelConfig) -> Self {
        Scaling {
            depth: config.depth,
            width: config.width,
            max_channels: config.max_channels as usize,
            force_c3k: matches!(config.scale.as_str(), "m" | "l" | "x"),
        }
    }

    /// `ch(c) = ceil(min(c, M) · w / 8) · 8`.
    pub fn ch(&self, c: usize) -> usize {
        (c.min(self.max_channels) as f64 * self.width / 8.0).ceil() as usize * 8
    }

    /// `rep(n) = max(round(n · d), 1)` if `n > 1`, else `n`.
    pub fn rep(&self, n: usize) -> usize {
        if n > 1 { ((n as f64 * self.depth).round() as usize).max(1) } else { n }
    }

    /// The C3k2 `c3k` flag: the base flag, forced on for `m`, `l`, `x`.
    pub fn c3k(&self, base: bool) -> bool {
        base || self.force_c3k
    }
}

/// The backbone, layers 0–10 of MODEL.md §4 (`backbone.*`).
pub struct Backbone {
    /// 0: `Conv(64, k3, s2)`, P1/2.
    pub stem: ConvBnAct,
    /// 1: `Conv(128, k3, s2)`, P2/4.
    pub down2: ConvBnAct,
    /// 2: `C3k2(256, n2, e=0.25)`.
    pub stage2: C3k2,
    /// 3: `Conv(256, k3, s2)`, P3/8.
    pub down3: ConvBnAct,
    /// 4: `C3k2(512, n2, e=0.25)`.
    pub stage3: C3k2,
    /// 5: `Conv(512, k3, s2)`, P4/16.
    pub down4: ConvBnAct,
    /// 6: `C3k2(512, n2, c3k)`.
    pub stage4: C3k2,
    /// 7: `Conv(1024, k3, s2)`, P5/32.
    pub down5: ConvBnAct,
    /// 8: `C3k2(1024, n2, c3k)`.
    pub stage5: C3k2,
    /// 9: `SPPF(1024, k5)`.
    pub sppf: Sppf,
    /// 10: `C2PSA(1024, n2)`.
    pub psa: C2Psa,
}

impl_module_children!(Backbone => stem, down2, stage2, down3, stage3, down4, stage4, down5, stage5, sppf, psa);
impl_fuse!(Backbone => stem, down2, stage2, down3, stage3, down4, stage4, down5, stage5, sppf, psa);

/// The PAN-FPN neck, layers 11–22 of MODEL.md §4 (`neck.*`).
pub struct Neck {
    /// 13: top-down `C3k2(512, n2)` on `cat(up(P5), P4)`.
    pub td4: C3k2,
    /// 16: `C3k2(256, n2)` on `cat(up(td4), P3)`, the P3 output.
    pub out3: C3k2,
    /// 17: `Conv(256, k3, s2)`.
    pub down3: ConvBnAct,
    /// 19: `C3k2(512, n2)` on `cat(down3, td4)`, the P4 output.
    pub out4: C3k2,
    /// 20: `Conv(512, k3, s2)`.
    pub down4: ConvBnAct,
    /// 22: `C3k2(1024, n2, c3k)` on `cat(down4, psa)`, the P5 output.
    pub out5: C3k2,
}

impl_module_children!(Neck => td4, out3, down3, out4, down4, out5);
impl_fuse!(Neck => td4, out3, down3, out4, down4, out5);

/// The training output of the model (MODEL.md §6.3), the loss's input.
#[derive(Clone)]
pub struct HeadOutput {
    /// `[B, 4·reg_max, A]`: DFL logits, channel `side · reg_max + bin`, sides `(left, top, right, bottom)`, of
    /// the branch [`HeadOutput::mode`] names.
    pub box_raw: Tensor,
    /// `[B, nc, A]`: class logits of the same branch.
    pub cls_raw: Tensor,
    /// The branch `box_raw` and `cls_raw` come from. It also picks the post-processing of
    /// [`HeadOutput::detections`]: NMS for `o2m`, the top-k selection of MODEL.md §6.6 for `o2o`.
    pub mode: HeadMode,
    /// In training mode, the one-to-one branch's `(box_raw, cls_raw)` next to the one-to-many outputs (a
    /// `head = "o2o"` model, MODEL.md §6.6: the second term of the dual loss); `None` otherwise.
    pub o2o: Option<(Tensor, Tensor)>,
    /// The anchor points (grid units, cell centres), per-anchor strides and level shapes for this input size
    /// (MODEL.md §6.2: level-major, row-major within a level).
    pub anchors: Anchors,
    /// DFL bins per side.
    pub reg_max: usize,
    /// Number of classes.
    pub num_classes: usize,
}

impl HeadOutput {
    /// Images in the batch.
    pub fn batch(&self) -> usize {
        self.box_raw.dims()[0]
    }

    /// Anchors per image, `A`.
    pub fn num_anchors(&self) -> usize {
        self.anchors.len()
    }
}

/// Training-pass bundle returned by [`FoloModel::forward_training_taps`] for auxiliary backbone supervision
/// (`aux_head_gain > 0`), CWD / VFM neck distillation, and optional CrossKD without redundant compute.
pub struct V1TrainingTaps {
    /// Main head training output.
    pub output: HeadOutput,
    /// Backbone `[P3, P4, P5]` taps (`[stage3, stage4, psa]`).
    pub backbone_taps: [Tensor; 3],
    /// Pre-head neck `[P3, P4, P5]` pyramid.
    pub neck_pyramid: [Tensor; 3],
    /// Intermediate head features when CrossKD is active.
    pub cross_features: Option<v2::CrossKdFeatures>,
}

/// The callback of [`FoloModel::forward_traced`]: `(layer, output)`.
type LayerTrace<'a> = dyn FnMut(usize, &Tensor) + 'a;

/// A FOLO detector (docs/MODEL.md): `folo-<scale>` with `num_classes` classes.
///
/// Tensor names and their canonical order are MODEL.md §5's (`backbone.stem.conv.weight` first,
/// `head.cls.p5.out.bias` last); initialisation draws every tensor in that order from one seeded stream (§2.9)
/// and then writes the head bias priors (§6.5). The model starts in training mode; call `eval()` (from
/// [`Module`]) for inference, or [`FoloModel::fuse`].
pub struct FoloModel {
    config: ModelConfig,
    classes: Vec<String>,
    imgsz: u32,
    coco_fit: AtomicBool,
    tables: std::sync::RwLock<crate::readout::EmbeddedTables>,
    mode: Mode,
    fused: bool,
    head_mode: HeadMode,
    /// Recorded GPU forwards of the fused model ([`FoloModel::set_forward_plans`]; off until turned on).
    plans: folo_gpu::ForwardPlans,
    /// The int8 plan of the backbone and neck on the CPU ([`FoloModel::set_int8`]; off until set).
    int8: Option<Arc<quant::Int8Plan>>,
    /// Layers 0–10.
    pub backbone: Backbone,
    /// Layers 11–22.
    pub neck: Neck,
    /// Layer 23.
    pub head: Detect,
}

impl FoloModel {
    /// Build the model of `config`, initialised from seed 0. Class names default to `class0`, `class1`, …,
    /// and the training image size to 640.
    pub fn new(config: ModelConfig) -> Result<Self> {
        Self::with_rng(config, &mut Rng::seed(0))
    }

    /// Build the model of `config`, drawing the initial weights from `rng` in canonical order.
    pub fn with_rng(config: ModelConfig, rng: &mut Rng) -> Result<Self> {
        let init = Init { rng, bn_eps: config.bn_eps, bn_momentum: config.bn_momentum };
        Self::build(config, &mut LayerInit::Seeded(init))
    }

    fn build(config: ModelConfig, i: &mut LayerInit) -> Result<Self> {
        config.validate()?;
        if config.is_v2() {
            return Err(Error::Metadata(format!(
                "FoloModel requires family `folo`, got `{}` (use FoloV2Model or Detector)",
                config.family
            )));
        }
        let s = Scaling::of(&config);
        let (ch, rep) = (|c| s.ch(c), |n| s.rep(n));
        let c_in = config.in_channels;

        let (c0, c1, c2, c3, c4) = (ch(64), ch(128), ch(256), ch(256), ch(512));
        let (c5, c6, c7, c8, c9) = (ch(512), ch(512), ch(1024), ch(1024), ch(1024));
        let backbone = Backbone {
            stem: i.conv(c_in, c0, 3, 2),
            down2: i.conv(c0, c1, 3, 2),
            stage2: C3k2::build(c1, c2, rep(2), s.c3k(false), 0.25, i),
            down3: i.conv(c2, c3, 3, 2),
            stage3: C3k2::build(c3, c4, rep(2), s.c3k(false), 0.25, i),
            down4: i.conv(c4, c5, 3, 2),
            stage4: C3k2::build(c5, c6, rep(2), s.c3k(true), 0.5, i),
            down5: i.conv(c6, c7, 3, 2),
            stage5: C3k2::build(c7, c8, rep(2), s.c3k(true), 0.5, i),
            sppf: Sppf::build(c8, c9, 5, i),
            psa: C2Psa::build(c9, rep(2), i)?,
        };
        let c10 = c9;
        let (c13, c16, c17, c19, c20, c22) = (ch(512), ch(256), ch(256), ch(512), ch(512), ch(1024));
        let neck = Neck {
            td4: C3k2::build(c10 + c6, c13, rep(2), s.c3k(false), 0.5, i),
            out3: C3k2::build(c13 + c4, c16, rep(2), s.c3k(false), 0.5, i),
            down3: i.conv(c16, c17, 3, 2),
            out4: C3k2::build(c17 + c13, c19, rep(2), s.c3k(false), 0.5, i),
            down4: i.conv(c19, c20, 3, 2),
            out5: C3k2::build(c20 + c10, c22, rep(2), s.c3k(true), 0.5, i),
        };
        let strides = [config.strides[0], config.strides[1], config.strides[2]];
        let (nc, reg_max, o2o) = (config.num_classes, config.reg_max as usize, config.has_o2o());
        let head = Detect::with_head_widths(
            [c16, c19, c22],
            strides,
            nc,
            reg_max,
            o2o,
            config.compact_box,
            config.cls_channels,
            i,
        )?;
        let classes = (0..config.num_classes).map(|c| format!("class{c}")).collect();
        let head_mode = if o2o { HeadMode::O2o } else { HeadMode::O2m };
        Ok(FoloModel {
            config,
            classes,
            imgsz: 640,
            coco_fit: AtomicBool::new(false),
            tables: Default::default(),
            mode: Mode::new(),
            fused: false,
            head_mode,
            plans: folo_gpu::ForwardPlans::with_enabled(false),
            int8: None,
            backbone,
            neck,
            head,
        })
    }

    /// The head strides, `[8, 16, 32]`.
    pub fn strides(&self) -> [u32; 3] {
        [self.config.strides[0], self.config.strides[1], self.config.strides[2]]
    }

    /// Channel widths `[C_P3, C_P4, C_P5]` of the three neck feature maps entering the detection head.
    pub fn neck_channels(&self) -> [usize; 3] {
        let s = Scaling::of(&self.config);
        [s.ch(256), s.ch(512), s.ch(1024)]
    }

    /// Whether the model has the one-to-one (NMS-free) branch (`head = "o2o"`, MODEL.md §6.6).
    pub fn has_o2o(&self) -> bool {
        self.head.o2o.is_some()
    }

    /// Predict with the one-to-many branch and NMS (`O2m`, any model) or with the one-to-one branch and no NMS
    /// (`O2o`, only a model that has it). Training is unaffected: a training-mode forward computes both.
    pub fn set_head_mode(&mut self, mode: HeadMode) -> Result<()> {
        if mode == HeadMode::O2o && !self.has_o2o() {
            return Err(Error::Invalid(format!(
                "{} has no one-to-one (NMS-free) head (folo.config head is `{}`); train with head o2o for one",
                self.arch(),
                self.config.head
            )));
        }
        self.head_mode = mode;
        Ok(())
    }

    /// Return an independent eval-mode clone of `self` with every `ConvBnAct` BatchNorm pre-folded into its
    /// convolution (MODEL.md §9.1), leaving `self` untouched.
    pub fn fused_eval_clone(&self) -> Result<Self> {
        let mut clone = Self::new(self.config.clone())?;
        clone.set_classes(self.classes.clone())?;
        clone.set_imgsz(self.imgsz);
        clone.set_coco_fit(self.coco_fit());
        *clone.tables.get_mut().unwrap() = self.embedded_tables();
        clone.set_head_mode(self.head_mode)?;
        if self.fused {
            clone.fuse()?;
        }
        let (dev, dtype) = (self.device(), self.dtype());
        if self.fused || dev.is_cpu() {
            clone.to_device(dev)?;
            clone.to_dtype(dtype)?;
            copy_named_tensors(self, &clone, "fused_eval_clone", false)?;
            clone.fuse()?;
        } else {
            copy_for_fusing(self, &clone, "fused_eval_clone")?;
            clone.fuse()?;
            clone.to_dtype(dtype)?;
            clone.to_device(dev)?;
        }
        clone.int8 = clone_active_int8(&clone, self.active_int8());
        finalize_eval_clone(&clone);
        Ok(clone)
    }

    /// Run the backbone and neck (layers 0–22) in int8 on the CPU with the ranges of `cal` (docs/MODEL.md §9.6),
    /// or in `f32` again with `None`. Needs a fused `f32` model on the CPU; the head stays `f32`.
    pub fn set_int8(&mut self, cal: Option<quant::Calibration>) -> Result<()> {
        self.int8 = validate_set_int8(
            self,
            self.fused,
            self.dtype(),
            self.device(),
            self.config.in_channels,
            cal,
            "FoloModel::fuse",
            "the int8 calibration was measured on other weights: run `folo quantize` on these",
            |c, x| quant::FakeQuant::new(c).features(self, x).map(|_| ()),
        )?;
        Ok(())
    }

    /// Run the configured head, falling back to the one-to-many branch if the optional head was removed.
    pub fn forward(&self, x: &Tensor) -> Result<HeadOutput> {
        Ok(self.forward_head_inner(x, None, false)?.0)
    }

    /// [`FoloModel::forward`] in eval mode with the `mode` branch (`o2o` needs a model that has it).
    pub fn forward_head(&self, x: &Tensor, mode: HeadMode) -> Result<HeadOutput> {
        Ok(self.forward_head_inner(x, Some(mode), false)?.0)
    }

    /// [`FoloModel::forward_head`], also returning the three neck feature maps `[P3, P4, P5]` entering the head.
    pub fn forward_head_with_pyramid(&self, x: &Tensor, mode: HeadMode) -> Result<(HeadOutput, [Tensor; 3])> {
        let (out, pyr) = self.forward_head_inner(x, Some(mode), true)?;
        Ok((out, pyr.expect("pyramid requested")))
    }

    /// Backbone `[P3, P4, P5]` tap channel widths (`[stage3, stage4, psa]`).
    pub fn backbone_channels(&self) -> [usize; 3] {
        let s = Scaling::of(&self.config);
        [s.ch(512), s.ch(512), s.ch(1024)]
    }

    /// Run the detector forward pass once, returning `(output, [P3, P4, P5], CrossKdFeatures)` for CrossKD
    /// (plus optional CWD / VFM without redundant backbone or neck compute).
    pub fn forward_with_pyramid_and_cross_features(
        &self,
        x: &Tensor,
    ) -> Result<(HeadOutput, [Tensor; 3], v2::CrossKdFeatures)> {
        let (out, _, pyramid, cross) = self.forward_training_taps_inner(x, false, true)?;
        Ok((out, pyramid, cross.expect("cross features requested")))
    }

    /// Run the detector forward pass once, returning [`V1TrainingTaps`] for training-only
    /// [`crate::train::AuxBackboneHead`] supervision, CWD / VFM, and optional CrossKD.
    pub fn forward_training_taps(&self, x: &Tensor, want_cross_kd: bool) -> Result<V1TrainingTaps> {
        let (output, bb, neck_pyramid, cross_features) =
            self.forward_training_taps_inner(x, true, want_cross_kd)?;
        Ok(V1TrainingTaps {
            output,
            backbone_taps: bb.expect("backbone taps requested"),
            neck_pyramid,
            cross_features,
        })
    }

    #[allow(clippy::type_complexity)]
    fn forward_training_taps_inner(
        &self,
        x: &Tensor,
        want_backbone_taps: bool,
        want_cross_kd: bool,
    ) -> Result<(HeadOutput, Option<[Tensor; 3]>, [Tensor; 3], Option<v2::CrossKdFeatures>)> {
        let run =
            || -> Result<(HeadOutput, Option<[Tensor; 3]>, [Tensor; 3], Option<v2::CrossKdFeatures>)> {
                let (h, w) = self.check_input(x)?;
                let (pyramid, bb_taps) = self.features_inner(x, None, want_backbone_taps)?;
                let feats = [&pyramid[0], &pyramid[1], &pyramid[2]];
                let (out, cross) = if want_cross_kd {
                    let (b_raw, c_raw, cross) = self.head.forward_with_cross(feats)?;
                    let (mode, box_raw, cls_raw, o2o) = if self.is_training() {
                        (HeadMode::O2m, b_raw, c_raw, self.head.forward_o2o(feats)?)
                    } else if self.head_mode == HeadMode::O2o
                        && let Some((ob, oc)) = self.head.forward_o2o(feats)?
                    {
                        (HeadMode::O2o, ob, oc, None)
                    } else {
                        (HeadMode::O2m, b_raw, c_raw, None)
                    };
                    (
                        HeadOutput {
                            box_raw,
                            cls_raw,
                            mode,
                            o2o,
                            anchors: self.anchors(h, w),
                            reg_max: self.head.reg_max,
                            num_classes: self.head.num_classes,
                        },
                        Some(cross),
                    )
                } else {
                    (self.head_from_features(feats, h, w, self.head_mode)?, None)
                };
                Ok((out, bb_taps, pyramid, cross))
            };
        if x.device().is_cpu() { folo_core::cpu::in_pool(run) } else { run() }
    }

    fn forward_head_inner(
        &self,
        x: &Tensor,
        requested: Option<HeadMode>,
        with_pyramid: bool,
    ) -> Result<(HeadOutput, Option<[Tensor; 3]>)> {
        if requested == Some(HeadMode::O2o) && !self.has_o2o() {
            return Err(Error::Invalid(format!(
                "{} has no one-to-one (NMS-free) head (folo.config head is `{}`)",
                self.arch(),
                self.config.head
            )));
        }
        let mode = requested.unwrap_or(self.head_mode);
        if !x.device().is_cpu() && self.fused && !self.is_training() {
            return self.forward_planned_inner(x, mode, with_pyramid);
        }
        let run = || {
            let (out, pyr) = self.forward_impl_with_pyramid(x, None, mode)?;
            Ok((out, with_pyramid.then_some(pyr)))
        };
        if x.device().is_cpu() { folo_core::cpu::in_pool(run) } else { run() }
    }

    fn make_head_output(
        &self,
        box_raw: Tensor,
        cls_raw: Tensor,
        o2o: bool,
        h: usize,
        w: usize,
    ) -> HeadOutput {
        HeadOutput {
            box_raw,
            cls_raw,
            mode: if o2o { HeadMode::O2o } else { HeadMode::O2m },
            o2o: None,
            anchors: self.anchors(h, w),
            reg_max: self.head.reg_max,
            num_classes: self.head.num_classes,
        }
    }

    fn forward_planned_inner(
        &self,
        x: &Tensor,
        mode: HeadMode,
        with_pyramid: bool,
    ) -> Result<(HeadOutput, Option<[Tensor; 3]>)> {
        let (h, w) = self.check_input(x)?;
        let o2o = mode == HeadMode::O2o && self.has_o2o();
        let tensors = |f: &mut dyn FnMut(&Tensor)| each_tensor(self, f);
        let key_pair = [2u64, o2o as u64];
        let key: &[u64] = if with_pyramid { &key_pair } else { &key_pair[1..] };
        let mut out = self.plans.run(key, x, &tensors, |x| {
            let (o, [p3, p4, p5]) = self.forward_impl_with_pyramid(x, None, mode)?;
            Ok::<_, Error>(if with_pyramid {
                vec![o.box_raw, o.cls_raw, p3, p4, p5]
            } else {
                vec![o.box_raw, o.cls_raw]
            })
        })?;
        let (box_raw, cls_raw, _, pyramid) = unpack_planned_head(&mut out, with_pyramid, false);
        Ok((self.make_head_output(box_raw, cls_raw, o2o, h, w), pyramid))
    }

    /// [`FoloModel::forward`], calling `trace(layer, output)` with the output of every layer 0–22 of
    /// MODEL.md §4 (see [`LAYER_NAMES`]) as it is computed.
    pub fn forward_traced(&self, x: &Tensor, trace: &mut dyn FnMut(usize, &Tensor)) -> Result<HeadOutput> {
        Ok(self.forward_impl_with_pyramid(x, Some(trace), self.head_mode)?.0)
    }

    /// Forward pass reading a pre-packed `[b, h, w]` `u32` `[R, G, B, 0]` canvas straight into the direct `u8`
    /// int8 stem using an already-validated [`quant::Int8Plan`].
    pub(crate) fn forward_rgb0_u8_with_plan(
        &self,
        plan: &quant::Int8Plan,
        rgb0: &[u32],
        b: usize,
        h: usize,
        w: usize,
    ) -> Result<HeadOutput> {
        self.check_hw(b, h, w)?;
        let feats = quant::exec::features_rgb0_u8(self, plan, rgb0, b, h, w)?;
        self.head_from_features([&feats[0], &feats[1], &feats[2]], h, w, self.head_mode)
    }

    fn forward_impl_with_pyramid(
        &self,
        x: &Tensor,
        trace: Option<&mut LayerTrace<'_>>,
        head_mode: HeadMode,
    ) -> Result<(HeadOutput, [Tensor; 3])> {
        let (h, w) = self.check_input(x)?;
        let feats = self.features(x, trace)?;
        let out = self.head_from_features([&feats[0], &feats[1], &feats[2]], h, w, head_mode)?;
        Ok((out, feats))
    }

    fn head_from_features(
        &self,
        feats: [&Tensor; 3],
        h: usize,
        w: usize,
        head_mode: HeadMode,
    ) -> Result<HeadOutput> {
        let (mode, (box_raw, cls_raw), o2o) = if self.is_training() {
            (HeadMode::O2m, self.head.forward(feats)?, self.head.forward_o2o(feats)?)
        } else if head_mode == HeadMode::O2o
            && let Some(raw) = self.head.forward_o2o(feats)?
        {
            (HeadMode::O2o, raw, None)
        } else {
            (HeadMode::O2m, self.head.forward(feats)?, None)
        };
        Ok(HeadOutput {
            box_raw,
            cls_raw,
            mode,
            o2o,
            anchors: self.anchors(h, w),
            reg_max: self.head.reg_max,
            num_classes: self.head.num_classes,
        })
    }

    /// Layers 0–22 of a checked input: the head's inputs (P3, P4, P5 features, layers 16, 19 and 22).
    fn features(&self, x: &Tensor, trace: Option<&mut LayerTrace<'_>>) -> Result<[Tensor; 3]> {
        Ok(self.features_inner(x, trace, false)?.0)
    }

    fn features_inner(
        &self,
        x: &Tensor,
        mut trace: Option<&mut LayerTrace<'_>>,
        want_backbone_taps: bool,
    ) -> Result<([Tensor; 3], Option<[Tensor; 3]>)> {
        if trace.is_none()
            && !want_backbone_taps
            && x.device().is_cpu()
            && !self.is_training()
            && let Some(plan) = self.active_int8()
        {
            return Ok((quant::exec::features(self, plan, x)?, None));
        }
        let (b, n, traced) = (&self.backbone, &self.neck, trace.is_some());
        let mut t = |i: usize, y: Tensor| -> Tensor {
            if let Some(f) = trace.as_mut() {
                f(i, &y);
            }
            y
        };
        let cat_c3k2 =
            |t: &mut dyn FnMut(usize, Tensor) -> Tensor, l: usize, blk: &C3k2, a: &Tensor, c: &Tensor| {
                if traced {
                    let y = t(l, Tensor::cat(&[a, c], 1)?);
                    Ok::<_, Error>(t(l + 1, blk.forward(&y)?))
                } else {
                    Ok(t(l + 1, blk.forward_cat(&[a, c])?))
                }
            };
        let mut y = t(0, b.stem.forward(x)?);
        y = t(1, b.down2.forward(&y)?);
        y = t(2, b.stage2.forward(&y)?);
        y = t(3, b.down3.forward(&y)?);
        let x4 = t(4, b.stage3.forward(&y)?);
        y = t(5, b.down4.forward(&x4)?);
        let x6 = t(6, b.stage4.forward(&y)?);
        y = t(7, b.down5.forward(&x6)?);
        y = t(8, b.stage5.forward(&y)?);
        y = t(9, b.sppf.forward(&y)?);
        let x10 = t(10, b.psa.forward(&y)?);
        drop(y);
        let bb_taps = want_backbone_taps.then(|| [x4.clone(), x6.clone(), x10.clone()]);
        let reuse = !traced
            && !want_backbone_taps
            && self.fused
            && !self.is_training()
            && (self.config.scale == "n"
                || (self.config.scale == "s" && x.device().is_gpu())
                || (x.device().is_cpu() && !cfg!(target_arch = "wasm32")));
        let mut upcat = |l, block: &C3k2, low: &Tensor, skip: &Tensor| {
            if reuse {
                block.forward_upcat(low, skip)
            } else {
                let up = t(l, low.upsample_nearest2d(2)?);
                cat_c3k2(&mut t, l + 1, block, &up, skip)
            }
        };
        let x13 = upcat(11, &n.td4, &x10, &x6)?;
        drop(x6);
        let x16 = upcat(14, &n.out3, &x13, &x4)?;
        drop(x4);
        y = t(17, n.down3.forward(&x16)?);
        let x19 = cat_c3k2(&mut t, 18, &n.out4, &y, &x13)?;
        drop(x13);
        y = t(20, n.down4.forward(&x19)?);
        let x22 = cat_c3k2(&mut t, 21, &n.out5, &y, &x10)?;
        Ok(([x16, x19, x22], bb_taps))
    }
}

impl_detector_common!(
    FoloModel,
    cfg: ModelConfig,
    out: HeadOutput,
    prefix: "folo",
    stem_name: "backbone.stem",
    fwd_label: "FoloModel::forward",
    candidate_requirements: ("model in eval mode (F32 on the CPU)", "model in eval mode (F32 on the CPU)"),
    weight: |s| &s.backbone.stem.conv.weight,
    features_fn: |s, x| s.features(x, None),
    rgb0_features_fn: |s, plan, rgb0, b, h, w| crate::model::quant::exec::features_rgb0_u8(s, plan, rgb0, b, h, w)
);

/// Calls `f` with every tensor of `m` and its descendants, in canonical order, without allocating.
pub(crate) fn each_tensor(m: &dyn Module, f: &mut dyn FnMut(&Tensor)) {
    m.visit_tensors(&mut |_, t, _| f(t));
    m.visit_children(&mut |_, c| each_tensor(c, f));
}

pub(crate) fn unpack_planned_head(
    out: &mut Vec<Tensor>,
    with_pyramid: bool,
    with_iou: bool,
) -> (Tensor, Tensor, Option<Tensor>, Option<[Tensor; 3]>) {
    let iou = if with_iou { out.pop() } else { None };
    let pyr = with_pyramid.then(|| {
        let (p5, p4, p3) = (out.pop().unwrap(), out.pop().unwrap(), out.pop().unwrap());
        [p3, p4, p5]
    });
    let (cls_raw, box_raw) = (out.pop().unwrap(), out.pop().unwrap());
    (box_raw, cls_raw, iou, pyr)
}

pub(crate) fn check_model_hw(
    label: &str,
    in_ch: usize,
    stride: usize,
    b: usize,
    h: usize,
    w: usize,
) -> Result<()> {
    if b == 0 || h == 0 || w == 0 || !h.is_multiple_of(stride) || !w.is_multiple_of(stride) {
        return Err(Error::Invalid(format!(
            "{label}: input [{b}, {in_ch}, {h}, {w}] must be non-empty with H and W multiples of {stride}"
        )));
    }
    Ok(())
}

pub(crate) fn check_model_input(
    label: &str,
    in_ch: usize,
    stride: usize,
    x: &Tensor,
) -> Result<(usize, usize)> {
    let bad = |why: &str| Error::Invalid(format!("{label}: input {:?} {why}", x.dims()));
    let (b, c, h, w) = x.dims4().map_err(|_| bad("must be [B, C, H, W]"))?;
    if c != in_ch {
        return Err(bad(&format!("must have {in_ch} channels")));
    }
    check_model_hw(label, in_ch, stride, b, h, w)?;
    Ok((h, w))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scaling_rules_fused_eval_clone_and_int8_in_channels() {
        let row = |s: &str| Scaling::of(&ModelConfig::new(s, 80).unwrap());
        let (n, m, x) = (row("n"), row("m"), row("x"));
        assert_eq!([n.ch(64), n.ch(256), n.ch(1024), n.rep(1), n.rep(2), n.rep(3)], [16, 64, 256, 1, 1, 2]);
        assert!(!n.c3k(false) && n.c3k(true) && m.c3k(false));
        assert_eq!([m.ch(1024), m.ch(256), x.ch(64), x.ch(1024), x.rep(2)], [512, 256, 96, 768, 2]);

        let inp = Tensor::rand_uniform([1, 3, 64, 64], 0.0, 1.0, &mut Rng::seed(17));
        let eval_fwd = |m: &FoloModel| {
            let _g = folo_core::no_grad();
            m.forward(&inp).unwrap()
        };
        let model = FoloModel::new(ModelConfig::new("n", 3).unwrap()).unwrap();
        model.train();
        let _ = model.forward(&inp).unwrap();
        model.eval();
        let ref_out = eval_fwd(&model);
        model.train();
        let fused = model.fused_eval_clone().unwrap();
        assert!(fused.is_fused() && !fused.is_training() && !model.is_fused() && model.is_training());
        let fused_out = eval_fwd(&fused);
        for (a, b) in [(&ref_out.box_raw, &fused_out.box_raw), (&ref_out.cls_raw, &fused_out.cls_raw)] {
            assert!(
                a.to_vec::<f32>()
                    .unwrap()
                    .iter()
                    .zip(b.to_vec::<f32>().unwrap())
                    .all(|(u, v)| (u - v).abs() < 1e-4)
            );
        }
        let fused2_out = eval_fwd(&fused.fused_eval_clone().unwrap());
        assert_eq!(
            (fused_out.box_raw.to_vec::<f32>().unwrap(), fused_out.cls_raw.to_vec::<f32>().unwrap()),
            (fused2_out.box_raw.to_vec::<f32>().unwrap(), fused2_out.cls_raw.to_vec::<f32>().unwrap())
        );

        let mut m4 = FoloModel::new(ModelConfig::new("n", 2).unwrap()).unwrap();
        let c0 = m4.backbone.stem.conv.config().out_channels;
        m4.config.in_channels = 4;
        m4.backbone.stem = Init::new(&mut Rng::seed(55)).conv(4, c0, 3, 2);
        m4.fuse().unwrap();
        let x4 = Tensor::zeros([1, 4, 64, 64]);
        let cal = quant::calibrate(&m4, || std::iter::once(Ok(x4.clone())), quant::Method::MinMax).unwrap();
        m4.set_int8(Some(cal)).unwrap();
        let _g = folo_core::no_grad();
        assert_eq!(m4.forward(&x4).unwrap().cls_raw.dims(), [1, 2, 8 * 8 + 4 * 4 + 2 * 2]);
    }
}
