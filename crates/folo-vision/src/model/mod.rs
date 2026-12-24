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
//! Files: [`blocks`] (§2), [`head`] (§6), `io.rs` (`.folo` weight IO), `predict/` (decode, DFL aux stats and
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
pub mod detector;
pub mod head;
mod io;
mod lazy;
pub(crate) mod lazy_gpu;
mod predict;
pub mod quant;
pub mod v2;

pub use detector::{Detector, DetectorOutput};

use folo_core::rng::Rng;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use folo_core::{DType, Device, Tensor};
use folo_nn::{ConvBnAct, Error, Forward, Mode, Module, Result};

use crate::decode::Anchors;
use blocks::{C2Psa, C3k2, Init, Sppf, impl_fuse, impl_module_children};
use head::Detect;
pub use head::HeadMode;

pub use folo_nn::io::ModelConfig;
pub use lazy::ImageCandidates;
pub(crate) use predict::{DflAux, DflAuxOutputs};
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
        config.validate()?;
        if config.is_v2() {
            return Err(Error::Metadata(format!(
                "FoloModel requires family `folo`, got `{}` (use FoloV2Model or Detector)",
                config.family
            )));
        }
        let s = Scaling::of(&config);
        let mut init = Init { rng, bn_eps: config.bn_eps, bn_momentum: config.bn_momentum };
        let i = &mut init;
        let (ch, rep) = (|c| s.ch(c), |n| s.rep(n));
        let c_in = config.in_channels;

        let (c0, c1, c2, c3, c4) = (ch(64), ch(128), ch(256), ch(256), ch(512));
        let (c5, c6, c7, c8, c9) = (ch(512), ch(512), ch(1024), ch(1024), ch(1024));
        let backbone = Backbone {
            stem: i.conv(c_in, c0, 3, 2),
            down2: i.conv(c0, c1, 3, 2),
            stage2: C3k2::new(c1, c2, rep(2), s.c3k(false), 0.25, i),
            down3: i.conv(c2, c3, 3, 2),
            stage3: C3k2::new(c3, c4, rep(2), s.c3k(false), 0.25, i),
            down4: i.conv(c4, c5, 3, 2),
            stage4: C3k2::new(c5, c6, rep(2), s.c3k(true), 0.5, i),
            down5: i.conv(c6, c7, 3, 2),
            stage5: C3k2::new(c7, c8, rep(2), s.c3k(true), 0.5, i),
            sppf: Sppf::new(c8, c9, 5, i),
            psa: C2Psa::new(c9, rep(2), i)?,
        };
        let c10 = c9;
        let (c13, c16, c17, c19, c20, c22) = (ch(512), ch(256), ch(256), ch(512), ch(512), ch(1024));
        let neck = Neck {
            td4: C3k2::new(c10 + c6, c13, rep(2), s.c3k(false), 0.5, i),
            out3: C3k2::new(c13 + c4, c16, rep(2), s.c3k(false), 0.5, i),
            down3: i.conv(c16, c17, 3, 2),
            out4: C3k2::new(c17 + c13, c19, rep(2), s.c3k(false), 0.5, i),
            down4: i.conv(c19, c20, 3, 2),
            out5: C3k2::new(c20 + c10, c22, rep(2), s.c3k(true), 0.5, i),
        };
        let strides = [config.strides[0], config.strides[1], config.strides[2]];
        let (nc, reg_max, o2o) = (config.num_classes, config.reg_max as usize, config.has_o2o());
        let head =
            Detect::with_box_branch([c16, c19, c22], strides, nc, reg_max, o2o, config.compact_box, i)?;
        let classes = (0..config.num_classes).map(|c| format!("class{c}")).collect();
        let head_mode = if o2o { HeadMode::O2o } else { HeadMode::O2m };
        Ok(FoloModel {
            config,
            classes,
            imgsz: 640,
            coco_fit: AtomicBool::new(false),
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
        clone.set_head_mode(self.head_mode)?;
        if self.fused {
            clone.fuse()?;
        }
        if self.device() != clone.device() {
            clone.to_device(self.device())?;
        }
        if self.dtype() != clone.dtype() {
            Module::to_dtype(&mut clone, self.dtype())?;
        }
        copy_named_tensors(self, &clone, "fused_eval_clone", false)?;
        if !self.fused {
            clone.fuse()?;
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

    /// The raw outputs (MODEL.md §6.3) of an `[B, 3, H, W]` batch with `H` and `W` positive multiples of 32.
    pub fn forward(&self, x: &Tensor) -> Result<HeadOutput> {
        self.forward_in_pool(x, self.head_mode)
    }

    /// [`FoloModel::forward`] in eval mode with the `mode` branch (`o2o` needs a model that has it).
    pub fn forward_head(&self, x: &Tensor, mode: HeadMode) -> Result<HeadOutput> {
        if mode == HeadMode::O2o && !self.has_o2o() {
            return Err(Error::Invalid(format!(
                "{} has no one-to-one (NMS-free) head (folo.config head is `{}`)",
                self.arch(),
                self.config.head
            )));
        }
        self.forward_in_pool(x, mode)
    }

    fn forward_in_pool(&self, x: &Tensor, mode: HeadMode) -> Result<HeadOutput> {
        if x.device().is_cpu() {
            folo_core::cpu::in_pool(|| self.forward_impl(x, None, mode))
        } else if self.fused && !self.is_training() {
            self.forward_planned(x, mode)
        } else {
            self.forward_impl(x, None, mode)
        }
    }

    fn forward_planned(&self, x: &Tensor, mode: HeadMode) -> Result<HeadOutput> {
        let (h, w) = self.check_input(x)?;
        let o2o = mode == HeadMode::O2o && self.has_o2o();
        let tensors = |f: &mut dyn FnMut(&Tensor)| each_tensor(self, f);
        let mut out = self.plans.run(&[o2o as u64], x, &tensors, |x| {
            let o = self.forward_impl(x, None, mode)?;
            Ok::<_, Error>(vec![o.box_raw, o.cls_raw])
        })?;
        let (Some(cls_raw), Some(box_raw)) = (out.pop(), out.pop()) else { unreachable!("two outputs") };
        Ok(HeadOutput {
            box_raw,
            cls_raw,
            mode: if o2o { HeadMode::O2o } else { HeadMode::O2m },
            o2o: None,
            anchors: self.anchors(h, w),
            reg_max: self.head.reg_max,
            num_classes: self.head.num_classes,
        })
    }

    /// [`FoloModel::forward`], calling `trace(layer, output)` with the output of every layer 0–22 of
    /// MODEL.md §4 (see [`LAYER_NAMES`]) as it is computed.
    pub fn forward_traced(&self, x: &Tensor, trace: &mut dyn FnMut(usize, &Tensor)) -> Result<HeadOutput> {
        self.forward_impl(x, Some(trace), self.head_mode)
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
        self.head_from_features(feats, h, w, self.head_mode)
    }

    fn forward_impl(
        &self,
        x: &Tensor,
        trace: Option<&mut LayerTrace<'_>>,
        head_mode: HeadMode,
    ) -> Result<HeadOutput> {
        let (h, w) = self.check_input(x)?;
        let feats = self.features(x, trace)?;
        self.head_from_features(feats, h, w, head_mode)
    }

    fn head_from_features(
        &self,
        [x16, x19, x22]: [Tensor; 3],
        h: usize,
        w: usize,
        head_mode: HeadMode,
    ) -> Result<HeadOutput> {
        let feats = [&x16, &x19, &x22];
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
    fn features(&self, x: &Tensor, mut trace: Option<&mut LayerTrace<'_>>) -> Result<[Tensor; 3]> {
        if trace.is_none()
            && x.device().is_cpu()
            && !self.is_training()
            && let Some(plan) = self.active_int8()
        {
            return quant::exec::features(self, plan, x);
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
        let reuse = !traced
            && self.fused
            && !self.is_training()
            && (self.config.scale == "n" || (self.config.scale == "s" && x.device().is_gpu()));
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
        Ok([x16, x19, x22])
    }

    fn check_hw(&self, b: usize, h: usize, w: usize) -> Result<()> {
        let s = *self.config.strides.last().expect("validated") as usize;
        check_model_hw("FoloModel::forward", self.config.in_channels, s, b, h, w)
    }

    fn check_input(&self, x: &Tensor) -> Result<(usize, usize)> {
        let s = *self.config.strides.last().expect("validated") as usize;
        check_model_input("FoloModel::forward", self.config.in_channels, s, x)
    }
}

/// Shared detector accessors, fusion, device/dtype moves, GPU plan controls, int8 helpers, and [`Module`] impl
/// for [`FoloModel`] and [`v2::FoloV2Model`].
macro_rules! impl_detector_common {
    ($ty:ty, cfg: $cfg:ty, prefix: $prefix:literal, stem_name: $stem_name:literal, weight: |$s:ident| $weight:expr) => {
        impl $ty {
            /// The model config (`folo.config`).
            pub fn config(&self) -> &$cfg {
                &self.config
            }

            /// Architecture identifier (`folo.arch`, e.g. `"folo-n"` or `"folo2-n"`).
            pub fn arch(&self) -> String {
                format!("{}-{}", $prefix, self.config.scale)
            }

            /// Number of detection classes.
            pub fn num_classes(&self) -> usize {
                self.config.num_classes
            }

            /// Class names (`folo.classes`), index = class id.
            pub fn classes(&self) -> &[String] {
                &self.classes
            }

            /// Set class names (`folo.classes`); must match `num_classes`.
            pub fn set_classes(&mut self, classes: Vec<String>) -> folo_nn::Result<()> {
                if classes.len() != self.config.num_classes {
                    return Err(folo_nn::Error::Invalid(format!(
                        "the model has {} classes, got {} names",
                        self.config.num_classes,
                        classes.len()
                    )));
                }
                self.classes = classes;
                Ok(())
            }

            /// Default training / inference image size recorded in weight files (`folo.imgsz`).
            pub fn imgsz(&self) -> u32 {
                self.imgsz
            }

            /// Set the image size recorded in weight files (`folo.imgsz`).
            pub fn set_imgsz(&mut self, imgsz: u32) {
                self.imgsz = imgsz;
            }

            /// True when this detector comes from a known published COCO checkpoint or carries `folo.coco_fit = "true"`.
            pub fn coco_fit(&self) -> bool {
                self.coco_fit.load(std::sync::atomic::Ordering::Relaxed)
            }

            /// Mark whether COCO-fitted post-processing (`dfl-rank`, `refine_edges`) applies to this detector.
            pub fn set_coco_fit(&mut self, coco_fit: bool) {
                *self.coco_fit.get_mut() = coco_fit;
            }

            /// Anchors for an `h × w` input (MODEL.md §6.2).
            pub fn anchors(&self, h: usize, w: usize) -> crate::decode::Anchors {
                let mut anchors = crate::decode::make_anchors(h as u32, w as u32, &self.config.strides, 0.5);
                anchors.dfl_margin = self.config.dfl_margin;
                anchors
            }

            /// Active evaluation head mode (`O2m` or `O2o`).
            pub fn head_mode(&self) -> crate::model::HeadMode {
                self.head_mode
            }

            /// True once `fuse()` has folded BatchNorms (and v2 `WS-QARepConv3x3` branches).
            pub fn is_fused(&self) -> bool {
                self.fused
            }

            /// Fold every BatchNorm (and v2 `WS-QARepConv3x3` branches) into dense convs in place and switch to
            /// eval mode. Idempotent.
            pub fn fuse(&mut self) -> folo_nn::Result<()> {
                folo_nn::Module::eval(self);
                if self.fused {
                    return Ok(());
                }
                crate::model::blocks::Fuse::fuse_(&mut self.backbone)?;
                crate::model::blocks::Fuse::fuse_(&mut self.neck)?;
                crate::model::blocks::Fuse::fuse_(&mut self.head)?;
                self.fused = true;
                Ok(())
            }

            /// Device holding the model weights.
            pub fn device(&self) -> folo_core::Device {
                let $s = self;
                ($weight).device()
            }

            /// Floating dtype of the model weights (`F32` or `F16`).
            pub fn dtype(&self) -> folo_core::DType {
                let $s = self;
                ($weight).dtype()
            }

            /// Move every weight and BatchNorm buffer to `device` in place (folo-nn's [`folo_nn::Module::to_device`]):
            /// tensor identities, names, `requires_grad` and the train/eval and fused state are kept, so an optimizer
            /// or EMA built over this model stays valid. Inputs must be on the same device; `forward` then runs
            /// entirely there, and the outputs live there too.
            ///
            /// ```no_run
            /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
            /// use folo_vision::model::{FoloModel, ModelConfig};
            /// let dev = folo_gpu::init()?; // Device::Gpu(0)
            /// let mut model = FoloModel::new(ModelConfig::new("n", 80)?)?;
            /// model.to_device(dev)?;
            /// model.fuse()?; // fused Conv + bias + SiLU kernels on the GPU
            /// # Ok(())
            /// # }
            /// ```
            pub fn to_device(&mut self, device: folo_core::Device) -> folo_nn::Result<()> {
                folo_nn::Module::to_device(self, device)
            }

            /// Cast all floating weights and buffers to `dtype` in place; converting away from `F32` clears any
            /// attached int8 plan.
            pub fn to_dtype(&mut self, dtype: folo_core::DType) -> folo_nn::Result<()> {
                folo_nn::Module::to_dtype(self, dtype)?;
                if dtype != folo_core::DType::F32 {
                    self.int8 = None;
                }
                Ok(())
            }

            /// Active, non-invalidated int8 plan (requires `F32` weights and matching recorded fingerprint if any).
            pub(crate) fn active_int8(&self) -> Option<&std::sync::Arc<crate::model::quant::Int8Plan>> {
                crate::model::active_int8_plan(self, self.dtype(), &self.int8)
            }

            /// The calibration of the active int8 plan, if enabled and not invalidated.
            pub fn int8(&self) -> Option<&crate::model::quant::Calibration> {
                self.active_int8().map(|p| p.calibration())
            }

            /// Enable or disable recorded GPU forwards ([`folo_gpu::ForwardPlans`]).
            pub fn set_forward_plans(&self, on: bool) {
                self.plans.set_enabled(on);
            }

            /// Cap the number of cached GPU forward plans for this model (`None` uses the context limit).
            pub fn set_forward_plan_limit(&self, limit: Option<usize>) {
                self.plans.set_max_plans(limit);
            }

            /// Number of GPU forwards or candidate-first passes answered from a recorded plan so far.
            pub fn plan_replays(&self) -> u64 {
                self.plans.replays()
            }

            /// Why the last recording of this model's forward did not become a plan.
            pub fn plan_refusal(&self) -> Option<String> {
                self.plans.refusal()
            }

            /// Cheap O(1) pre-check indicating whether direct `u8` RGB0 stem execution is configured.
            #[inline]
            pub(crate) fn has_int8_u8_stem(&self) -> bool {
                crate::model::has_u8_stem(
                    self.device(),
                    folo_nn::Module::is_training(self),
                    self.config.in_channels,
                    self.dtype(),
                    &self.int8,
                    $stem_name,
                )
            }

            /// Active int8 plan when CPU direct `u8` stem inference applies (validating the weight stamp once).
            pub(crate) fn int8_u8_stem_plan(&self) -> Option<std::sync::Arc<crate::model::quant::Int8Plan>> {
                crate::model::u8_stem_plan(
                    self,
                    self.device(),
                    folo_nn::Module::is_training(self),
                    self.config.in_channels,
                    self.dtype(),
                    &self.int8,
                    $stem_name,
                )
            }
        }

        impl folo_nn::Module for $ty {
            fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn folo_nn::Module)) {
                f("backbone", &self.backbone);
                f("neck", &self.neck);
                f("head", &self.head);
            }

            fn mode(&self) -> Option<&folo_nn::Mode> {
                Some(&self.mode)
            }
        }
    };
}
pub(crate) use impl_detector_common;

impl_detector_common!(
    FoloModel,
    cfg: ModelConfig,
    prefix: "folo",
    stem_name: "backbone.stem",
    weight: |s| &s.backbone.stem.conv.weight
);

/// Calls `f` with every tensor of `m` and its descendants, in canonical order, without allocating.
pub(crate) fn each_tensor(m: &dyn Module, f: &mut dyn FnMut(&Tensor)) {
    m.visit_tensors(&mut |_, t, _| f(t));
    m.visit_children(&mut |_, c| each_tensor(c, f));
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

pub(crate) fn copy_named_tensors(
    src: &dyn Module,
    dst: &dyn Module,
    ctx: &str,
    to_cpu_f32: bool,
) -> Result<()> {
    let _g = folo_core::no_grad();
    let src_ts = src.named_tensors();
    let dst_ts = dst.named_tensors();
    if src_ts.len() != dst_ts.len() {
        return Err(Error::Invalid(format!(
            "{ctx}: tensor count mismatch ({} vs {})",
            src_ts.len(),
            dst_ts.len()
        )));
    }
    for (s, d) in src_ts.iter().zip(&dst_ts) {
        if s.name != d.name {
            return Err(Error::Invalid(format!(
                "{ctx}: tensor name mismatch (`{}` vs `{}`)",
                s.name, d.name
            )));
        }
        if to_cpu_f32 {
            let cpu = if s.tensor.device().is_cpu() {
                s.tensor.clone()
            } else {
                s.tensor.to_device(Device::Cpu)?
            };
            let f32_t = if cpu.dtype() == DType::F32 { cpu } else { cpu.to_dtype(DType::F32)? };
            d.tensor.copy_from(&f32_t)?;
        } else if d.tensor.device() != s.tensor.device() {
            d.tensor.copy_from(&s.tensor.to_device(d.tensor.device())?)?;
        } else {
            d.tensor.copy_from(&s.tensor)?;
        }
    }
    Ok(())
}

pub(crate) fn clone_active_int8(
    dst: &dyn Module,
    active: Option<&Arc<quant::Int8Plan>>,
) -> Option<Arc<quant::Int8Plan>> {
    active.map(|p| Arc::new(quant::Int8Plan::new_for_module(p.calibration().clone(), dst)))
}

pub(crate) fn finalize_eval_clone(m: &dyn Module) {
    m.eval();
    for p in m.parameters() {
        p.set_requires_grad(false);
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn validate_set_int8(
    module: &dyn Module,
    fused: bool,
    dtype: DType,
    dev: Device,
    in_ch: usize,
    cal: Option<quant::Calibration>,
    fuse_hint: &str,
    fp_err: &str,
    check_fake: impl FnOnce(&quant::Calibration, &Tensor) -> Result<()>,
) -> Result<Option<Arc<quant::Int8Plan>>> {
    if cal.is_some() && (!fused || dtype != DType::F32) {
        return Err(Error::Invalid(format!("int8 needs a fused F32 model ({fuse_hint})")));
    }
    if cal.is_some() && !dev.is_cpu() {
        return Err(Error::Invalid("int8 runs on the CPU: move the model there first".into()));
    }
    if let Some(want) = cal.as_ref().and_then(|c| c.weights.as_deref())
        && want != quant::fingerprint_module(module)?
    {
        return Err(Error::Invalid(fp_err.into()));
    }
    if let Some(c) = &cal {
        let x = Tensor::zeros([1, in_ch, 64, 64]);
        let _g = folo_core::no_grad();
        check_fake(c, &x).map_err(|e| Error::Invalid(e.to_string()))?;
    }
    Ok(cal.map(|c| Arc::new(quant::Int8Plan::new_for_module(c, module))))
}

pub(crate) fn active_int8_plan<'a>(
    module: &dyn Module,
    dtype: DType,
    int8: &'a Option<Arc<quant::Int8Plan>>,
) -> Option<&'a Arc<quant::Int8Plan>> {
    (dtype == DType::F32)
        .then(|| int8.as_ref().filter(|p| p.check_module(module, || quant::fingerprint_module(module))))
        .flatten()
}

#[inline]
pub(crate) fn has_u8_stem(
    dev: Device,
    training: bool,
    in_ch: usize,
    dtype: DType,
    int8: &Option<Arc<quant::Int8Plan>>,
    stem_name: &str,
) -> bool {
    dev.is_cpu()
        && !training
        && in_ch == 3
        && dtype == DType::F32
        && int8.as_ref().is_some_and(|p| {
            !p.is_invalidated() && p.calibration().u8_stem && !p.calibration().is_f32(stem_name)
        })
}

pub(crate) fn u8_stem_plan(
    module: &dyn Module,
    dev: Device,
    training: bool,
    in_ch: usize,
    dtype: DType,
    int8: &Option<Arc<quant::Int8Plan>>,
    stem_name: &str,
) -> Option<Arc<quant::Int8Plan>> {
    (dev.is_cpu() && !training && in_ch == 3)
        .then(|| {
            active_int8_plan(module, dtype, int8)
                .filter(|p| p.calibration().u8_stem && !p.calibration().is_f32(stem_name))
                .cloned()
        })
        .flatten()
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

        let model = FoloModel::new(ModelConfig::new("n", 3).unwrap()).unwrap();
        model.train();
        let inp = Tensor::rand_uniform([1, 3, 64, 64], 0.0, 1.0, &mut Rng::seed(17));
        let _ = model.forward(&inp).unwrap();
        model.eval();
        let ref_out = {
            let _g = folo_core::no_grad();
            model.forward(&inp).unwrap()
        };
        model.train();
        let fused = model.fused_eval_clone().unwrap();
        assert!(fused.is_fused() && !fused.is_training() && !model.is_fused() && model.is_training());
        let fused_out = {
            let _g = folo_core::no_grad();
            fused.forward(&inp).unwrap()
        };
        for (a, b) in [(&ref_out.box_raw, &fused_out.box_raw), (&ref_out.cls_raw, &fused_out.cls_raw)] {
            assert!(
                a.to_vec::<f32>()
                    .unwrap()
                    .iter()
                    .zip(b.to_vec::<f32>().unwrap())
                    .all(|(u, v)| (u - v).abs() < 1e-4)
            );
        }
        let fused2 = fused.fused_eval_clone().unwrap();
        let fused2_out = {
            let _g = folo_core::no_grad();
            fused2.forward(&inp).unwrap()
        };
        assert_eq!(fused_out.box_raw.to_vec::<f32>().unwrap(), fused2_out.box_raw.to_vec::<f32>().unwrap());
        assert_eq!(fused_out.cls_raw.to_vec::<f32>().unwrap(), fused2_out.cls_raw.to_vec::<f32>().unwrap());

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
