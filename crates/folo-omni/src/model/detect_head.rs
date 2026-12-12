//! Decoupled GroupNorm + SiLU anchor-free detection head ([`OmniDetectHead`]) emitting
//! [`folo_vision::model::v2::HeadOutputV2`] and spatial class-logit maps with zero redundant compute.

use folo_core::rng::Rng;
use folo_core::{Tensor, is_grad_enabled};
use folo_nn::{Conv2d, Conv2dConfig, Forward, Mode, Module, init};
use folo_vision::decode::make_anchors;
use folo_vision::model::HeadMode;
use folo_vision::model::blocks::Init;
use folo_vision::model::v2::{HeadOutputV2, MAL_CLS_BIAS_PRIOR, PeakSuppress};

use super::neck::OmniNeckFeatures;
use super::ops::ConvGnSilu;
use crate::config::OmniModelConfig;
use crate::error::{OmniError, Result};

const LEVEL_NAMES: [&str; 3] = ["p3", "p4", "p5"];

/// Decoupled GroupNorm + SiLU box regression branch with optional IoU localization-quality output.
pub struct OmniBoxBranch {
    /// First 3×3 GroupNorm + SiLU conv (`in_ch -> c_box`).
    pub conv0: ConvGnSilu,
    /// Second 3×3 GroupNorm + SiLU conv (`c_box -> c_box`).
    pub conv1: ConvGnSilu,
    /// 1×1 DFL output projection (`c_box -> 4 * reg_max`), bias initialized to a localized geometric
    /// prior (`bias[bin] = -bin`) so initial predicted boxes match each level's native stride scale.
    pub out: Conv2d,
    /// Optional 1×1 geometric IoU quality logit projection (`c_box -> 1`), bias initialized to `0.0`.
    pub iou_out: Option<Conv2d>,
}

impl OmniBoxBranch {
    fn new(
        in_ch: usize,
        c_box: usize,
        reg_max: usize,
        iou_head: bool,
        groups: usize,
        rng: &mut Rng,
    ) -> Result<Self> {
        let conv0 = ConvGnSilu::new(in_ch, c_box, 3, 1, 1, groups, rng)?;
        let conv1 = ConvGnSilu::new(c_box, c_box, 3, 1, 1, groups, rng)?;
        let out = Conv2d::try_new(Conv2dConfig::new(c_box, 4 * reg_max, 1).padding(0), rng)?;
        let iou_out =
            iou_head.then(|| Conv2d::try_new(Conv2dConfig::new(c_box, 1, 1).padding(0), rng)).transpose()?;
        Ok(Self { conv0, conv1, out, iou_out })
    }

    fn forward(&self, x: &Tensor, with_iou: bool) -> Result<(Tensor, Option<Tensor>)> {
        let feat = self.conv1.forward(&self.conv0.forward(x)?)?;
        let bx = self.out.forward(&feat)?;
        let iou = if with_iou { self.iou_out.as_ref().map(|m| m.forward(&feat)).transpose()? } else { None };
        Ok((bx, iou))
    }
}

impl Module for OmniBoxBranch {
    fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
        f("conv0", &self.conv0);
        f("conv1", &self.conv1);
        f("out", &self.out);
        if let Some(iou) = &self.iou_out {
            f("iou_out", iou);
        }
    }
}

/// Decoupled GroupNorm + SiLU classification branch.
pub struct OmniClsBranch {
    /// First 3×3 GroupNorm + SiLU conv (`in_ch -> c_cls`).
    pub conv0: ConvGnSilu,
    /// Second 3×3 GroupNorm + SiLU conv (`c_cls -> c_cls`).
    pub conv1: ConvGnSilu,
    /// 1×1 class logit projection (`c_cls -> num_classes`), bias initialized to [`MAL_CLS_BIAS_PRIOR`].
    pub out: Conv2d,
}

impl OmniClsBranch {
    fn new(in_ch: usize, c_cls: usize, num_classes: usize, groups: usize, rng: &mut Rng) -> Result<Self> {
        let conv0 = ConvGnSilu::new(in_ch, c_cls, 3, 1, 1, groups, rng)?;
        let conv1 = ConvGnSilu::new(c_cls, c_cls, 3, 1, 1, groups, rng)?;
        let out = Conv2d::try_new(Conv2dConfig::new(c_cls, num_classes, 1).padding(0), rng)?;
        Ok(Self { conv0, conv1, out })
    }

    /// Forward returning `(cls_logits [B, nc, H, W], pre_out_feat [B, c_cls, H, W])`.
    fn forward_with_feat(&self, x: &Tensor) -> Result<(Tensor, Tensor)> {
        let feat = self.conv1.forward(&self.conv0.forward(x)?)?;
        let logits = self.out.forward(&feat)?;
        Ok((logits, feat))
    }
}

impl Module for OmniClsBranch {
    fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
        f("conv0", &self.conv0);
        f("conv1", &self.conv1);
        f("out", &self.out);
    }
}

/// One level of the optional NMS-free one-to-one (`PeakSuppress`) classification branch.
pub struct OmniO2oLevel {
    /// Classification branch producing pre-suppression logits and features.
    pub cls: OmniClsBranch,
    /// Content-adaptive `3×3` local-peak spatial competition gate (`folo_vision::model::v2::PeakSuppress`).
    pub suppress: PeakSuppress,
}

impl OmniO2oLevel {
    fn new(in_ch: usize, c_cls: usize, num_classes: usize, groups: usize, rng: &mut Rng) -> Result<Self> {
        let cls = OmniClsBranch::new(in_ch, c_cls, num_classes, groups, rng)?;
        let mut init_ctx = Init::new(rng);
        let suppress = PeakSuppress::new(c_cls, num_classes, &mut init_ctx);
        Ok(Self { cls, suppress })
    }

    fn forward_logits(&self, x: &Tensor) -> Result<Tensor> {
        let (logits, feat) = self.cls.forward_with_feat(x)?;
        Ok(self.suppress.apply(&logits, &feat)?)
    }
}

impl Module for OmniO2oLevel {
    fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
        f("cls", &self.cls);
        f("suppress", &self.suppress);
    }
}

/// One pyramid level of [`OmniDetectHead`].
pub struct OmniHeadLevel {
    /// Box regression + optional IoU quality branch.
    pub box_branch: OmniBoxBranch,
    /// One-to-many classification branch.
    pub cls_branch: OmniClsBranch,
}

/// Decoupled GroupNorm + SiLU anchor-free detection head over `(n3, n4, n5)`.
///
/// - Outputs exact [`HeadOutputV2`] compatible with `folo-vision` decoding, NMS, IoU score fusion,
///   and loss functions.
/// - [`Self::forward_with_cls_maps`] returns both [`HeadOutputV2`] and the spatial `[B, nc, H_l, W_l]`
///   class-logit maps for [`super::bridge::ObjectPriorInjector`] with zero redundant compute.
/// - [`Self::forward_cls_maps_only`] evaluates only the classification branches when box outputs are
///   not needed (e.g. perception context extraction inside world rollouts).
pub struct OmniDetectHead {
    /// Per-level `o2m` box & classification branches `[p3, p4, p5]`.
    pub levels: [OmniHeadLevel; 3],
    /// Optional NMS-free one-to-one (`PeakSuppress`) classification branches `[p3, p4, p5]`.
    pub o2o_cls: Option<[OmniO2oLevel; 3]>,
    /// Effective detection strides in pixels (`[8, 16, 32]` in pixel mode, scaled by `latent_downsample` in latent mode).
    pub strides: [u32; 3],
    /// DFL bins per side (`reg_max >= 2`).
    pub reg_max: usize,
    /// Number of detection classes.
    pub num_classes: usize,
    /// Whether `iou_out` is enabled.
    pub has_iou_head: bool,
    /// Whether `o2o` detaches neck features during training (default `true`).
    pub o2o_detach: bool,
    /// Active evaluation head mode (`O2m` or `O2o`).
    head_mode: HeadMode,
    /// Train/eval mode flag updated via `Module::train()` / `Module::eval()`.
    mode: Mode,
}

impl OmniDetectHead {
    /// Construct an [`OmniDetectHead`] matching `config`.
    pub fn new(config: &OmniModelConfig, rng: &mut Rng) -> Result<Self> {
        let spec = config.scale.spec();
        let groups = spec.groups;
        let nc = config.num_classes;
        let reg_max = config.reg_max;
        let iou_head = config.iou_head;

        let make_level = |in_ch: usize, rng: &mut Rng| -> Result<OmniHeadLevel> {
            Ok(OmniHeadLevel {
                box_branch: OmniBoxBranch::new(in_ch, spec.c_box, reg_max, iou_head, groups, rng)?,
                cls_branch: OmniClsBranch::new(in_ch, spec.c_cls, nc, groups, rng)?,
            })
        };
        let levels =
            [make_level(spec.neck[0], rng)?, make_level(spec.neck[1], rng)?, make_level(spec.neck[2], rng)?];
        let o2o_cls = if config.o2o_head {
            Some([
                OmniO2oLevel::new(spec.neck[0], spec.c_cls, nc, groups, rng)?,
                OmniO2oLevel::new(spec.neck[1], spec.c_cls, nc, groups, rng)?,
                OmniO2oLevel::new(spec.neck[2], spec.c_cls, nc, groups, rng)?,
            ])
        } else {
            None
        };
        let head = Self {
            levels,
            o2o_cls,
            strides: config.detection_strides(),
            reg_max,
            num_classes: nc,
            has_iou_head: iou_head,
            o2o_detach: true,
            head_mode: if config.o2o_head { HeadMode::O2o } else { HeadMode::O2m },
            mode: Mode::new(),
        };
        head.reset_priors()?;
        Ok(head)
    }

    /// Initialize output biases to focal/MAL classification prior (`-4.59512`), `iou = 0.0`, and a
    /// localized geometric DFL box prior (`bias[bin] = -bin`, expected radius `~0.58` strides) so
    /// small objects overlap their anchor boxes immediately at step 0 instead of starting at
    /// `7.5`-stride (`120×120` px on P3) boxes.
    pub fn reset_priors(&self) -> Result<()> {
        let set_b = |b: Option<&Tensor>, v: f32| -> Result<()> {
            if let Some(t) = b {
                init::constant_(t, v)?;
            }
            Ok(())
        };
        let mut box_prior = Vec::with_capacity(4 * self.reg_max);
        for _ in 0..4 {
            for bin in 0..self.reg_max {
                box_prior.push(-(bin as f32));
            }
        }
        let box_prior_cpu = Tensor::from_vec(box_prior, [4 * self.reg_max])?;
        for l in &self.levels {
            if let Some(b) = l.box_branch.out.bias.as_ref() {
                let _ng = folo_core::no_grad();
                let target = if b.device().is_cpu() {
                    box_prior_cpu.clone()
                } else {
                    box_prior_cpu.to_device(b.device())?
                };
                let target = if target.dtype() == b.dtype() { target } else { target.to_dtype(b.dtype())? };
                b.copy_from(&target)?;
            }
            set_b(l.box_branch.iou_out.as_ref().and_then(|iou| iou.bias.as_ref()), 0.0)?;
            set_b(l.cls_branch.out.bias.as_ref(), MAL_CLS_BIAS_PRIOR)?;
        }
        if let Some(o2o) = &self.o2o_cls {
            for ol in o2o {
                set_b(ol.cls.out.bias.as_ref(), MAL_CLS_BIAS_PRIOR)?;
            }
        }
        Ok(())
    }

    /// Active evaluation head mode. If the optional one-to-one classifiers
    /// have been removed, both eager and planned evaluation use one-to-many.
    pub fn head_mode(&self) -> HeadMode {
        if self.o2o_cls.is_some() { self.head_mode } else { HeadMode::O2m }
    }

    /// Select evaluation head mode (`O2o` requires `o2o_head = true`).
    pub fn set_head_mode(&mut self, mode: HeadMode) -> Result<()> {
        if mode == HeadMode::O2o && self.o2o_cls.is_none() {
            return Err(OmniError::Invalid(
                "OmniDetectHead: cannot enable HeadMode::O2o when o2o_head = false".into(),
            ));
        }
        self.head_mode = mode;
        Ok(())
    }

    /// Run only the classification branches on `(n3, n4, n5)` returning spatial `[B, nc, H_l, W_l]`
    /// class-logit maps (skipping box & IoU branches).
    pub fn forward_cls_maps_only(&self, feats: &OmniNeckFeatures) -> Result<[Tensor; 3]> {
        let arr = feats.as_array();
        let c0 = self.levels[0].cls_branch.forward_with_feat(arr[0])?.0;
        let c1 = self.levels[1].cls_branch.forward_with_feat(arr[1])?.0;
        let c2 = self.levels[2].cls_branch.forward_with_feat(arr[2])?.0;
        Ok([c0, c1, c2])
    }

    /// Run only the P3 classification branch on `n3` (`[B, neck_c3, H/8, W/8]`), returning spatial
    /// class logits `[B, nc, H/8, W/8]` (used by RL feature extraction from [`crate::FuturePyramid`]).
    pub(crate) fn forward_p3_cls_map(&self, n3: &Tensor) -> Result<Tensor> {
        Ok(self.levels[0].cls_branch.forward_with_feat(n3)?.0)
    }

    /// Run detection head on `(n3, n4, n5)` for input image resolution `input_hw = [height_px, width_px]`,
    /// returning `(HeadOutputV2, [cls_logits_p3, cls_logits_p4, cls_logits_p5])`.
    pub fn forward_with_cls_maps(
        &self,
        feats: &OmniNeckFeatures,
        input_hw: [usize; 2],
    ) -> Result<(HeadOutputV2, [Tensor; 3])> {
        self.forward_with_cls_maps_mode(feats, input_hw, false)
    }

    /// Internal detection-head forward accepting an explicit `eval_mode` override (without mutating
    /// `self.mode` from `&self`) so `detect_image` / `detect_image_with_prior` always run inference
    /// head semantics (`HeadMode::O2o` + `PeakSuppress` when `o2o_head = true`) even before `.eval()`.
    pub(crate) fn forward_with_cls_maps_mode(
        &self,
        feats: &OmniNeckFeatures,
        input_hw: [usize; 2],
        eval_mode: bool,
    ) -> Result<(HeadOutputV2, [Tensor; 3])> {
        let [ih, iw] = input_hw;
        if ih == 0 || iw == 0 {
            return Err(OmniError::Invalid(format!(
                "OmniDetectHead: input_hw must be positive in both dimensions, got {input_hw:?}"
            )));
        }
        let ih_u32 = u32::try_from(ih)
            .map_err(|_| OmniError::Invalid(format!("OmniDetectHead: input height {ih} exceeds u32::MAX")))?;
        let iw_u32 = u32::try_from(iw)
            .map_err(|_| OmniError::Invalid(format!("OmniDetectHead: input width {iw} exceeds u32::MAX")))?;
        let box_ch = 4usize.checked_mul(self.reg_max).ok_or_else(|| {
            OmniError::Invalid(format!("OmniDetectHead: 4 * reg_max ({}) overflows usize", self.reg_max))
        })?;

        // Validate every pyramid level's spatial dims and checked total anchor count BEFORE calling
        // `make_anchors`, so mismatched or huge `input_hw` returns `OmniError::Invalid` without allocating.
        let arr = feats.as_array();
        let mut expected_batch: Option<usize> = None;
        let mut total_anchors: usize = 0;
        let mut level_shapes = [(0usize, 0usize, 0usize); 3];
        for (i, &feat) in arr.iter().enumerate() {
            let (b, _, h, w) = feat.dims4().map_err(|_| {
                OmniError::Invalid(format!(
                    "OmniDetectHead: level {i} expected 4-D NCHW tensor, got {:?}",
                    feat.dims()
                ))
            })?;
            match expected_batch {
                Some(eb) if eb != b => {
                    return Err(OmniError::Invalid(format!(
                        "OmniDetectHead: level {i} batch {b} does not match level 0 batch {eb}"
                    )));
                }
                None => expected_batch = Some(b),
                _ => {}
            }
            let s = self.strides[i];
            if s == 0 {
                return Err(OmniError::Invalid(format!("OmniDetectHead: level {i} has zero stride")));
            }
            let want_h = ih_u32.div_ceil(s) as usize;
            let want_w = iw_u32.div_ceil(s) as usize;
            if (h, w) != (want_h, want_w) {
                return Err(OmniError::Invalid(format!(
                    "OmniDetectHead: level {i} feature map [{h}, {w}] does not match expected [{want_h}, {want_w}] for input_hw={input_hw:?} and stride={s}"
                )));
            }
            let hw = h.checked_mul(w).ok_or_else(|| {
                OmniError::Invalid(format!(
                    "OmniDetectHead: level {i} anchor count {h} * {w} overflows usize"
                ))
            })?;
            total_anchors = total_anchors.checked_add(hw).ok_or_else(|| {
                OmniError::Invalid("OmniDetectHead: total anchor count overflows usize".into())
            })?;
            level_shapes[i] = (b, h, w);
        }
        let _ = total_anchors;

        let anchors = make_anchors(ih_u32, iw_u32, &self.strides, 0.5);

        let mut box_parts = Vec::with_capacity(3);
        let mut iou_parts = Vec::with_capacity(3);
        let mut cls_maps_vec = Vec::with_capacity(3);
        let mut cls_flat = Vec::with_capacity(3);

        let training = !eval_mode && self.mode.is_training();
        let eval_o2o = !training && self.head_mode() == HeadMode::O2o;

        for (i, &feat) in arr.iter().enumerate() {
            let (b, h, w) = level_shapes[i];
            let hw = h * w;
            let (bx, iou) = self.levels[i].box_branch.forward(feat, self.has_iou_head)?;
            box_parts.push(bx.reshape([b, box_ch, hw])?);
            if let Some(iou_t) = iou {
                iou_parts.push(iou_t.reshape([b, 1, hw])?);
            }
            let cls_map = if eval_o2o {
                self.o2o_cls.as_ref().expect("o2o_cls checked")[i].forward_logits(feat)?
            } else {
                self.levels[i].cls_branch.forward_with_feat(feat)?.0
            };
            cls_flat.push(cls_map.reshape([b, self.num_classes, hw])?);
            cls_maps_vec.push(cls_map);
        }

        let box_raw = Tensor::cat(&box_parts, 2)?;
        let cls_raw = Tensor::cat(&cls_flat, 2)?;
        let iou_raw = if self.has_iou_head { Some(Tensor::cat(&iou_parts, 2)?) } else { None };
        let cls_maps: [Tensor; 3] = cls_maps_vec.try_into().expect("3 pyramid levels");

        let (active_mode, o2o) = if training {
            let o2o = if let Some(o2o_levels) = &self.o2o_cls {
                let detach_feats = self.o2o_detach && is_grad_enabled();
                let detached;
                let o2o_feats = if detach_feats {
                    detached = arr.map(Tensor::detach);
                    [&detached[0], &detached[1], &detached[2]]
                } else {
                    arr
                };
                let mut o2o_cls_parts = Vec::with_capacity(3);
                for (i, &f) in o2o_feats.iter().enumerate() {
                    let (b, h, w) = level_shapes[i];
                    let c = o2o_levels[i].forward_logits(f)?;
                    o2o_cls_parts.push(c.reshape([b, self.num_classes, h * w])?);
                }
                let o2o_cls_raw = Tensor::cat(&o2o_cls_parts, 2)?;
                let o2o_box_raw = if detach_feats {
                    let mut o2o_box_parts = Vec::with_capacity(3);
                    for (i, &f) in o2o_feats.iter().enumerate() {
                        let (b, h, w) = level_shapes[i];
                        let (bx, _) = self.levels[i].box_branch.forward(f, false)?;
                        o2o_box_parts.push(bx.reshape([b, box_ch, h * w])?);
                    }
                    Tensor::cat(&o2o_box_parts, 2)?
                } else {
                    box_raw.clone()
                };
                Some((o2o_box_raw, o2o_cls_raw))
            } else {
                None
            };
            (HeadMode::O2m, o2o)
        } else if eval_o2o {
            (HeadMode::O2o, None)
        } else {
            (HeadMode::O2m, None)
        };

        let out = HeadOutputV2 {
            box_raw,
            cls_raw,
            iou_raw,
            mode: active_mode,
            o2o,
            anchors,
            reg_max: self.reg_max,
            num_classes: self.num_classes,
        };
        Ok((out, cls_maps))
    }

    /// Run detection head on `(n3, n4, n5)` returning [`HeadOutputV2`].
    pub fn forward(&self, feats: &OmniNeckFeatures, input_hw: [usize; 2]) -> Result<HeadOutputV2> {
        Ok(self.forward_with_cls_maps(feats, input_hw)?.0)
    }
}

impl Module for OmniDetectHead {
    fn mode(&self) -> Option<&Mode> {
        Some(&self.mode)
    }

    fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
        for (lvl, name) in self.levels.iter().zip(LEVEL_NAMES) {
            f(&format!("box.{name}"), &lvl.box_branch);
            f(&format!("cls.{name}"), &lvl.cls_branch);
        }
        if let Some(o2o) = &self.o2o_cls {
            for (ol, name) in o2o.iter().zip(LEVEL_NAMES) {
                f(&format!("o2o.{name}"), ol);
            }
        }
    }
}
