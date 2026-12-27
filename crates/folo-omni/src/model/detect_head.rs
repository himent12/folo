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
use super::ops::{ConvGnSilu, match_dtype};
use crate::config::OmniModelConfig;
use crate::error::{OmniError, Result, ensure_omni};

const LEVEL_NAMES: [&str; 3] = ["p3", "p4", "p5"];

/// Decoupled GroupNorm + SiLU box regression branch with optional IoU localization-quality output.
pub struct OmniBoxBranch {
    /// First 3×3 GroupNorm + SiLU conv (`in_ch -> c_box`).
    pub conv0: ConvGnSilu,
    /// Second 3×3 GroupNorm + SiLU conv (`c_box -> c_box`).
    pub conv1: ConvGnSilu,
    /// 1×1 DFL output projection (`c_box -> 4 * reg_max`), bias initialized to a localized geometric prior.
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
        Ok(Self {
            conv0: ConvGnSilu::new(in_ch, c_box, 3, 1, 1, groups, rng)?,
            conv1: ConvGnSilu::new(c_box, c_box, 3, 1, 1, groups, rng)?,
            out: Conv2d::try_new(Conv2dConfig::new(c_box, 4 * reg_max, 1).padding(0), rng)?,
            iou_out: iou_head
                .then(|| Conv2d::try_new(Conv2dConfig::new(c_box, 1, 1).padding(0), rng))
                .transpose()?,
        })
    }

    fn forward(&self, x: &Tensor, with_iou: bool) -> Result<(Tensor, Option<Tensor>)> {
        let feat = self.conv1.forward(&self.conv0.forward(x)?)?;
        let box_out = self.out.forward(&feat)?;
        let iou = with_iou
            .then(|| self.iou_out.as_ref().map(|m| m.forward(&feat)).transpose())
            .transpose()?
            .flatten();
        Ok((box_out, iou))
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
        Ok(Self {
            conv0: ConvGnSilu::new(in_ch, c_cls, 3, 1, 1, groups, rng)?,
            conv1: ConvGnSilu::new(c_cls, c_cls, 3, 1, 1, groups, rng)?,
            out: Conv2d::try_new(Conv2dConfig::new(c_cls, num_classes, 1).padding(0), rng)?,
        })
    }

    pub(crate) fn forward_with_feat(&self, x: &Tensor) -> Result<(Tensor, Tensor)> {
        let feat = self.conv1.forward(&self.conv0.forward(x)?)?;
        Ok((self.out.forward(&feat)?, feat))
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
        let suppress = PeakSuppress::new(c_cls, num_classes, &mut Init::new(rng));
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

/// Decoupled GroupNorm + SiLU anchor-free detection head over `(n3, n4, n5)` (plus optional
/// stride-4 `n2` when `p2_head = true`).
pub struct OmniDetectHead {
    /// Per-level `o2m` box & classification branches `[p3, p4, p5]`.
    pub levels: [OmniHeadLevel; 3],
    /// Optional NMS-free one-to-one (`PeakSuppress`) classification branches `[p3, p4, p5]`.
    pub o2o_cls: Option<[OmniO2oLevel; 3]>,
    /// Optional stride-4 (`P2`) box & classification branches when `p2_head = true`.
    pub p2_level: Option<OmniHeadLevel>,
    /// Optional stride-4 (`P2`) NMS-free one-to-one (`PeakSuppress`) classification branch when `p2_head && o2o_head`.
    pub o2o_p2: Option<OmniO2oLevel>,
    /// Effective P3–P5 detection strides in pixels (`[8, 16, 32]` in pixel or `pixel_perception`
    /// mode, scaled by `latent_downsample` in coupled latent mode).
    pub strides: [u32; 3],
    /// Effective stride-4 (`P2`) pixel stride (`4 * perception_downsample`) when `p2_head = true`.
    pub p2_stride: Option<u32>,
    /// DFL bins per side (`reg_max >= 2`).
    pub reg_max: usize,
    /// Symmetric DFL box-boundary margin in pixels (`0` = disabled).
    pub dfl_margin: u32,
    /// Number of detection classes.
    pub num_classes: usize,
    /// Whether `iou_out` is enabled.
    pub has_iou_head: bool,
    /// Whether `o2o` detaches neck features during training (default `true`).
    pub o2o_detach: bool,
    head_mode: HeadMode,
    mode: Mode,
}

impl OmniDetectHead {
    /// Construct an [`OmniDetectHead`] matching `config`.
    pub fn new(config: &OmniModelConfig, rng: &mut Rng) -> Result<Self> {
        let spec = config.scale.spec();
        let make_level = |in_ch: usize, rng: &mut Rng| -> Result<OmniHeadLevel> {
            Ok(OmniHeadLevel {
                box_branch: OmniBoxBranch::new(
                    in_ch,
                    spec.c_box,
                    config.reg_max,
                    config.iou_head,
                    spec.groups,
                    rng,
                )?,
                cls_branch: OmniClsBranch::new(in_ch, spec.c_cls, config.num_classes, spec.groups, rng)?,
            })
        };
        let make_o2o = |in_ch: usize, rng: &mut Rng| {
            OmniO2oLevel::new(in_ch, spec.c_cls, config.num_classes, spec.groups, rng)
        };
        let levels =
            [make_level(spec.neck[0], rng)?, make_level(spec.neck[1], rng)?, make_level(spec.neck[2], rng)?];
        let o2o_cls = config
            .o2o_head
            .then(|| -> Result<[OmniO2oLevel; 3]> {
                Ok([make_o2o(spec.neck[0], rng)?, make_o2o(spec.neck[1], rng)?, make_o2o(spec.neck[2], rng)?])
            })
            .transpose()?;
        let (p2_level, o2o_p2, p2_stride) = if config.p2_head {
            let c2 = spec.encoder[2];
            let p2 = make_level(c2, rng)?;
            let o2o2 = config.o2o_head.then(|| make_o2o(c2, rng)).transpose()?;
            (Some(p2), o2o2, Some(4u32 * (config.perception_downsample() as u32)))
        } else {
            (None, None, None)
        };
        let head = Self {
            levels,
            o2o_cls,
            p2_level,
            o2o_p2,
            strides: config.p3_to_p5_strides(),
            p2_stride,
            reg_max: config.reg_max,
            dfl_margin: config.dfl_margin,
            num_classes: config.num_classes,
            has_iou_head: config.iou_head,
            o2o_detach: true,
            head_mode: if config.o2o_head { HeadMode::O2o } else { HeadMode::O2m },
            mode: Mode::new(),
        };
        head.reset_priors()?;
        Ok(head)
    }

    /// Initialize output biases to focal/MAL classification prior (`-4.59512`), `iou = 0.0`, and a
    /// localized geometric DFL box prior (`bias[bin] = -bin`).
    pub fn reset_priors(&self) -> Result<()> {
        let set_b = |b: Option<&Tensor>, v: f32| -> Result<()> {
            if let Some(t) = b {
                init::constant_(t, v)?;
            }
            Ok(())
        };
        let box_prior: Vec<f32> = (0..4).flat_map(|_| (0..self.reg_max).map(|b| -(b as f32))).collect();
        let box_prior_cpu = Tensor::from_vec(box_prior, [4 * self.reg_max])?;
        for l in self.levels.iter().chain(self.p2_level.iter()) {
            if let Some(b) = l.box_branch.out.bias.as_ref() {
                let _ng = folo_core::no_grad();
                let target = if b.device().is_cpu() {
                    box_prior_cpu.clone()
                } else {
                    box_prior_cpu.to_device(b.device())?
                };
                b.copy_from(&match_dtype(&target, b.dtype())?)?;
            }
            set_b(l.box_branch.iou_out.as_ref().and_then(|iou| iou.bias.as_ref()), 0.0)?;
            set_b(l.cls_branch.out.bias.as_ref(), MAL_CLS_BIAS_PRIOR)?;
        }
        for ol in self.o2o_cls.iter().flatten().chain(self.o2o_p2.iter()) {
            set_b(ol.cls.out.bias.as_ref(), MAL_CLS_BIAS_PRIOR)?;
        }
        Ok(())
    }

    /// Active detection strides for a forward pass (`[p2, p3, p4, p5]` when
    /// `has_n2 && self.p2_level.is_some()`, else `[p3, p4, p5]`).
    pub fn active_strides(&self, has_n2: bool) -> Vec<u32> {
        if has_n2
            && self.p2_level.is_some()
            && let Some(p2_s) = self.p2_stride
        {
            vec![p2_s, self.strides[0], self.strides[1], self.strides[2]]
        } else {
            self.strides.to_vec()
        }
    }

    /// Active evaluation head mode. If the optional one-to-one classifiers have been removed, both
    /// eager and planned evaluation use one-to-many.
    pub fn head_mode(&self) -> HeadMode {
        if self.o2o_cls.is_some() { self.head_mode } else { HeadMode::O2m }
    }

    /// Select evaluation head mode (`O2o` requires `o2o_head = true`).
    pub fn set_head_mode(&mut self, mode: HeadMode) -> Result<()> {
        ensure_omni!(
            mode != HeadMode::O2o || self.o2o_cls.is_some(),
            "OmniDetectHead: cannot enable HeadMode::O2o when o2o_head = false"
        );
        self.head_mode = mode;
        Ok(())
    }

    /// Run only the classification branches on `(n3, n4, n5)` returning spatial `[B, nc, H_l, W_l]`
    /// class-logit maps.
    pub fn forward_cls_maps_only(&self, feats: &OmniNeckFeatures) -> Result<[Tensor; 3]> {
        let arr = feats.as_array();
        Ok([
            self.levels[0].cls_branch.forward_with_feat(arr[0])?.0,
            self.levels[1].cls_branch.forward_with_feat(arr[1])?.0,
            self.levels[2].cls_branch.forward_with_feat(arr[2])?.0,
        ])
    }

    /// Run only the P3 classification branch on `n3` (`[B, neck_c3, H/8, W/8]`).
    pub(crate) fn forward_p3_cls_map(&self, n3: &Tensor) -> Result<Tensor> {
        Ok(self.levels[0].cls_branch.forward_with_feat(n3)?.0)
    }

    /// Run detection head on `(n3, n4, n5)` (plus optional stride-4 `n2` when `p2_head = true`)
    /// for `input_hw = [height_px, width_px]`.
    pub fn forward_with_cls_maps(
        &self,
        feats: &OmniNeckFeatures,
        input_hw: [usize; 2],
    ) -> Result<(HeadOutputV2, [Tensor; 3])> {
        self.forward_with_cls_maps_mode(feats, input_hw, false)
    }

    pub(crate) fn forward_with_cls_maps_mode(
        &self,
        feats: &OmniNeckFeatures,
        input_hw: [usize; 2],
        eval_mode: bool,
    ) -> Result<(HeadOutputV2, [Tensor; 3])> {
        self.forward_with_cls_maps_inner(feats, input_hw, eval_mode, false)
    }

    /// Run detection head emitting primary `O2m` tensors together with optional `o2o` tensors
    /// (`head.o2o`) without mutating `self.mode` (used by diagnostics to evaluate O2M, O2O, and
    /// active inference detections in a single forward pass).
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn forward_both_heads(
        &self,
        feats: &OmniNeckFeatures,
        input_hw: [usize; 2],
    ) -> Result<HeadOutputV2> {
        Ok(self.forward_with_cls_maps_inner(feats, input_hw, false, true)?.0)
    }

    fn forward_with_cls_maps_inner(
        &self,
        feats: &OmniNeckFeatures,
        input_hw: [usize; 2],
        eval_mode: bool,
        force_both_heads: bool,
    ) -> Result<(HeadOutputV2, [Tensor; 3])> {
        let [ih, iw] = input_hw;
        ensure_omni!(
            ih > 0 && iw > 0,
            "OmniDetectHead: input_hw must be positive in both dimensions, got {input_hw:?}"
        );
        let ih_u32 = u32::try_from(ih)
            .map_err(|_| OmniError::Invalid(format!("OmniDetectHead: input height {ih} exceeds u32::MAX")))?;
        let iw_u32 = u32::try_from(iw)
            .map_err(|_| OmniError::Invalid(format!("OmniDetectHead: input width {iw} exceeds u32::MAX")))?;
        let box_ch = 4usize.checked_mul(self.reg_max).ok_or_else(|| {
            OmniError::Invalid(format!("OmniDetectHead: 4 * reg_max ({}) overflows usize", self.reg_max))
        })?;

        ensure_omni!(
            !(self.p2_level.is_none() && feats.n2.is_some()),
            "OmniDetectHead: received stride-4 n2 features but p2_head is disabled"
        );
        let use_p2 = self.p2_level.is_some() && feats.n2.is_some();

        let arr = feats.as_array();
        let n_levels = 3 + usize::from(use_p2);
        let mut level_specs = Vec::with_capacity(n_levels);
        if use_p2 {
            let s2 = self.p2_stride.ok_or_else(|| {
                OmniError::Invalid("OmniDetectHead: p2_level enabled without p2_stride".into())
            })?;
            level_specs.push((
                "p2",
                feats.n2.as_ref().expect("checked"),
                self.p2_level.as_ref().expect("checked"),
                self.o2o_p2.as_ref(),
                s2,
                false,
            ));
        }
        for (i, &feat) in arr.iter().enumerate() {
            level_specs.push((
                LEVEL_NAMES[i],
                feat,
                &self.levels[i],
                self.o2o_cls.as_ref().map(|o| &o[i]),
                self.strides[i],
                true,
            ));
        }

        let mut expected_batch = None;
        let mut total_anchors = 0usize;
        let mut active_strides = Vec::with_capacity(n_levels);
        let mut level_shapes = Vec::with_capacity(n_levels);
        for (label, feat, _, _, s, _) in &level_specs {
            let (b, _, h, w) = feat.dims4().map_err(|_| {
                OmniError::Invalid(format!(
                    "OmniDetectHead: {label} expected 4-D NCHW tensor, got {:?}",
                    feat.dims()
                ))
            })?;
            if let Some(eb) = expected_batch {
                ensure_omni!(eb == b, "OmniDetectHead: {label} batch {b} does not match batch {eb}");
            }
            expected_batch = Some(b);
            ensure_omni!(*s != 0, "OmniDetectHead: {label} has zero stride");
            let (want_h, want_w) = (ih_u32.div_ceil(*s) as usize, iw_u32.div_ceil(*s) as usize);
            ensure_omni!(
                (h, w) == (want_h, want_w),
                "OmniDetectHead: {label} feature map [{h}, {w}] does not match expected [{want_h}, {want_w}] for input_hw={input_hw:?} and stride={s}"
            );
            let hw = h.checked_mul(w).ok_or_else(|| {
                OmniError::Invalid(format!("OmniDetectHead: {label} anchor count {h} * {w} overflows usize"))
            })?;
            total_anchors = total_anchors.checked_add(hw).ok_or_else(|| {
                OmniError::Invalid("OmniDetectHead: total anchor count overflows usize".into())
            })?;
            level_shapes.push((b, hw));
            active_strides.push(*s);
        }
        let _ = total_anchors;

        let mut anchors = make_anchors(ih_u32, iw_u32, &active_strides, 0.5);
        anchors.dfl_margin = self.dfl_margin;
        let training = force_both_heads || (!eval_mode && self.mode.is_training());
        let eval_o2o = !training && self.head_mode() == HeadMode::O2o;

        let mut box_parts = Vec::with_capacity(n_levels);
        let mut iou_parts = Vec::with_capacity(n_levels);
        let mut cls_maps_vec = Vec::with_capacity(3);
        let mut cls_flat = Vec::with_capacity(n_levels);

        for (&(label, feat, lvl, o2o_lvl, _, keep_cls_map), &(b, hw)) in level_specs.iter().zip(&level_shapes)
        {
            let (bx, iou) = lvl.box_branch.forward(feat, self.has_iou_head)?;
            box_parts.push(bx.reshape([b, box_ch, hw])?);
            if let Some(iou_t) = iou {
                iou_parts.push(iou_t.reshape([b, 1, hw])?);
            }
            let cls_map = if eval_o2o {
                let ol = o2o_lvl.ok_or_else(|| {
                    OmniError::Invalid(format!("OmniDetectHead: HeadMode::O2o requires o2o for {label}"))
                })?;
                ol.forward_logits(feat)?
            } else {
                lvl.cls_branch.forward_with_feat(feat)?.0
            };
            cls_flat.push(cls_map.reshape([b, self.num_classes, hw])?);
            if keep_cls_map {
                cls_maps_vec.push(cls_map);
            }
        }

        let box_raw = Tensor::cat(&box_parts, 2)?;
        drop(box_parts);
        let cls_raw = Tensor::cat(&cls_flat, 2)?;
        drop(cls_flat);
        let iou_raw = self.has_iou_head.then(|| Tensor::cat(&iou_parts, 2)).transpose()?;
        drop(iou_parts);
        let cls_maps: [Tensor; 3] = cls_maps_vec.try_into().expect("3 pyramid levels");

        let (active_mode, o2o) = if training {
            let o2o = self
                .o2o_cls
                .is_some()
                .then(|| -> Result<(Tensor, Tensor)> {
                    let detach_feats = self.o2o_detach && is_grad_enabled();
                    let mut o2o_cls_parts = Vec::with_capacity(n_levels);
                    let mut o2o_box_parts = detach_feats.then(|| Vec::with_capacity(n_levels));
                    for (&(label, feat, lvl, o2o_lvl, _, _), &(b, hw)) in
                        level_specs.iter().zip(&level_shapes)
                    {
                        let ol = o2o_lvl.ok_or_else(|| {
                            OmniError::Invalid(format!("OmniDetectHead: o2o_cls requires o2o for {label}"))
                        })?;
                        let det;
                        let f = if detach_feats {
                            det = feat.detach();
                            &det
                        } else {
                            feat
                        };
                        o2o_cls_parts.push(ol.forward_logits(f)?.reshape([b, self.num_classes, hw])?);
                        if let Some(parts) = o2o_box_parts.as_mut() {
                            parts.push(lvl.box_branch.forward(f, false)?.0.reshape([b, box_ch, hw])?);
                        }
                    }
                    let o2o_cls_raw = Tensor::cat(&o2o_cls_parts, 2)?;
                    let o2o_box_raw = match o2o_box_parts {
                        Some(parts) => Tensor::cat(&parts, 2)?,
                        None => box_raw.clone(),
                    };
                    Ok((o2o_box_raw, o2o_cls_raw))
                })
                .transpose()?;
            (HeadMode::O2m, o2o)
        } else {
            (if eval_o2o { HeadMode::O2o } else { HeadMode::O2m }, None)
        };

        Ok((
            HeadOutputV2 {
                box_raw,
                cls_raw,
                iou_raw,
                aux_box_raw: Vec::new(),
                mode: active_mode,
                o2o,
                anchors,
                reg_max: self.reg_max,
                num_classes: self.num_classes,
            },
            cls_maps,
        ))
    }

    /// Run detection head on `(n3, n4, n5)` (plus optional stride-4 `n2` when `p2_head = true`)
    /// returning [`HeadOutputV2`].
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
        if let Some(ref p2) = self.p2_level {
            f("box.p2", &p2.box_branch);
            f("cls.p2", &p2.cls_branch);
        }
        if let Some(ref o2o2) = self.o2o_p2 {
            f("o2o.p2", o2o2);
        }
    }
}
