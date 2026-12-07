//! `LazyAlignHead`: FOLO v2 decoupled detection head.
//!
//! - **DW-free dense `ClsBranchV2`**: `[Conv1×1 align] + WS-QARepConv3x3(c_cls → c_cls) + Conv1×1(nc)`.
//! - **Aligned compact `BoxBranchV2`**: `2 × WS-QARepConv3x3(c_box) + Conv1×1(4·reg_max = 64)` (`% 16 == 0`),
//!   plus an opt-in **separate `iou_out: Conv1×1(c_box → 1)`** localization-quality head (runs lazily on
//!   surviving candidates only, keeping `box.out` strictly 64-channel aligned).
//! - **`PeakSuppress` `o2o` spatial competition gate**: exact local `3×3` peak preservation with content-
//!   adaptive lateral inhibition (`Z_o2o <= Z`), sharing `BoxBranchV2` between `o2m` and `o2o`.

use folo_core::{Conv2dParams, DType, Tensor, is_grad_enabled, with_no_grad};
use folo_nn::{
    Activation, Conv2d, Conv2dConfig, ConvBnAct, Error, Forward, Module, Result, TensorKind, init,
};
use rayon::prelude::*;

use crate::model::blocks::{Fuse, Init, impl_fuse, impl_module_children};
use crate::model::head::LEVELS;

use super::blocks::WsQARepConv3x3;
use super::config::MAL_CLS_BIAS_PRIOR;

/// `ln(e^1 - 1) = 0.54132485` so `softplus(ALPHA_INIT) == 1.0`.
const PEAK_SUPPRESS_ALPHA_INIT: f32 = 0.541_324_85;

/// Intermediate `LazyAlignHead` features extracted for zero-adapter Box + Cls CrossKD
/// (`docs/MODEL.md` §11.1):
/// - `box_feats[l]`: post-`box.conv0` tensor `[B, c_box, H_l, W_l]`.
/// - `cls_feats[l]`: post-`cls.align` (or raw head input when `align` is `None`) tensor `[B, c_cls, H_l, W_l]`.
#[derive(Clone, Debug)]
pub struct CrossKdFeatures {
    /// Post-`box.conv0` features for `[P3, P4, P5]`, each `[B, c_box, H_l, W_l]`.
    pub box_feats: [Tensor; 3],
    /// Post-`cls.align` (or raw head input) features for `[P3, P4, P5]`, each `[B, c_cls, H_l, W_l]`.
    pub cls_feats: [Tensor; 3],
}

fn match_frozen_input_dtype(x: &Tensor, w_dtype: DType) -> Result<Tensor> {
    if x.dtype() == w_dtype {
        return Ok(x.clone());
    }
    if folo_core::autocast_dtype() == Some(DType::F16)
        && !x.device().is_cpu()
        && x.dtype().is_float()
        && w_dtype.is_float()
    {
        return Ok(x.clone());
    }
    Ok(x.to_dtype(w_dtype)?)
}

fn conv2d_tensors_frozen(
    w: &Tensor,
    b: Option<&Tensor>,
    p: &Conv2dParams,
    x: &Tensor,
    act: Activation,
) -> Result<Tensor> {
    let x_in = match_frozen_input_dtype(x, w.dtype())?;
    if let Some(op) = act.unary_op() {
        Ok(x_in.conv2d_act(w, b, p, Some(op))?)
    } else {
        let y = x_in.conv2d_act(w, b, p, None)?;
        act.forward(&y)
    }
}

fn conv2d_frozen(conv: &Conv2d, x: &Tensor, act: Activation) -> Result<Tensor> {
    let w = conv.weight.detach();
    let b = conv.bias.as_ref().map(Tensor::detach);
    conv2d_tensors_frozen(&w, b.as_ref(), &conv.config().params(), x, act)
}

fn rep_conv_frozen(rep: &WsQARepConv3x3, x: &Tensor) -> Result<Tensor> {
    if let Some(conv) = &rep.fused {
        return conv2d_frozen(conv, x, rep.act);
    }
    let bn = rep
        .bn
        .as_ref()
        .ok_or_else(|| Error::Invalid("WsQARepConv3x3: missing branches and fused conv".into()))?;
    let (w_f, shift) = with_no_grad(|| -> Result<(Tensor, Tensor)> {
        let w_eff = rep.effective_weight()?;
        let dt = w_eff.dtype();
        let w_f32 = if dt == DType::F32 { w_eff } else { w_eff.to_dtype(DType::F32)? };
        let (scale, shift) = bn.eval_scale_shift()?;
        let w_f = w_f32.mul(&scale.reshape([rep.out_channels, 1, 1, 1])?)?;
        if dt == DType::F32 { Ok((w_f, shift)) } else { Ok((w_f.to_dtype(dt)?, shift.to_dtype(dt)?)) }
    })?;
    let p = Conv2dParams { stride: [1, 1], padding: [1, 1], dilation: [1, 1], groups: 1 };
    conv2d_tensors_frozen(&w_f, Some(&shift), &p, x, rep.act)
}

/// Compact aligned box regression branch with opt-in separate `iou_out` head.
///
/// Tensor names: `conv0.*`, `conv1.*`, `out.{weight, bias}`, optional `iou_out.{weight, bias}`.
pub struct BoxBranchV2 {
    /// `WS-QARepConv3x3(C_L → c_box)`.
    pub conv0: WsQARepConv3x3,
    /// `WS-QARepConv3x3(c_box → c_box)`.
    pub conv1: WsQARepConv3x3,
    /// `Conv2d(c_box → 4·reg_max, 1×1)` with bias (strictly `64` channels for `reg_max = 16`).
    pub out: Conv2d,
    /// Opt-in separate localization-quality projection `Conv2d(c_box → 1, 1×1)` with bias.
    pub iou_out: Option<Conv2d>,
}

impl BoxBranchV2 {
    /// Build a v2 box branch for level input width `c_in`.
    pub fn new(c_in: usize, c_box: usize, reg_max: usize, iou_head: bool, init_ctx: &mut Init) -> Self {
        let conv0 = WsQARepConv3x3::new(c_in, c_box, init_ctx);
        let conv1 = WsQARepConv3x3::new(c_box, c_box, init_ctx);
        let out = Conv2d::new(Conv2dConfig::new(c_box, 4 * reg_max, 1), init_ctx.rng);
        let iou_out = iou_head.then(|| Conv2d::new(Conv2dConfig::new(c_box, 1, 1), init_ctx.rng));
        BoxBranchV2 { conv0, conv1, out, iou_out }
    }

    /// Forward returning `(box_logits [B, 4·reg_max, H, W], iou_logit Option<[B, 1, H, W]>)`.
    pub fn forward_box_iou(&self, x: &Tensor) -> Result<(Tensor, Option<Tensor>)> {
        let feat = self.conv1.forward(&self.conv0.forward(x)?)?;
        let box_raw = self.out.forward(&feat)?;
        let iou_raw = self.iou_out.as_ref().map(|m| m.forward(&feat)).transpose()?;
        Ok((box_raw, iou_raw))
    }

    /// Forward returning `(box_logits [B, 4·reg_max, H, W], iou_logit Option<[B, 1, H, W]>, cross_feat [B, c_box, H, W])`
    /// where `cross_feat` is the post-`conv0` tensor shared across same-`c_box` scales for zero-adapter CrossKD.
    pub fn forward_with_cross_feat(&self, x: &Tensor) -> Result<(Tensor, Option<Tensor>, Tensor)> {
        let mid = self.conv0.forward(x)?;
        let feat = self.conv1.forward(&mid)?;
        let box_raw = self.out.forward(&feat)?;
        let iou_raw = self.iou_out.as_ref().map(|m| m.forward(&feat)).transpose()?;
        Ok((box_raw, iou_raw, mid))
    }

    /// Run `conv1 -> out` on a post-`conv0` CrossKD feature map `[B, c_box, H, W]` with this branch's
    /// weights strictly frozen (detached, zero parameter gradients, no BN stat updates) while preserving
    /// autograd gradients back into `mid`.
    pub fn forward_tail_frozen(&self, mid: &Tensor) -> Result<Tensor> {
        let feat = rep_conv_frozen(&self.conv1, mid)?;
        conv2d_frozen(&self.out, &feat, Activation::Identity)
    }

    /// Forward returning only `box_logits [B, 4·reg_max, H, W]` without computing `iou_out`.
    pub fn forward_box_only(&self, x: &Tensor) -> Result<Tensor> {
        let feat = self.conv1.forward(&self.conv0.forward(x)?)?;
        self.out.forward(&feat)
    }
}

impl_module_children!(BoxBranchV2 => conv0, conv1, out, (opt "iou_out": iou_out));
impl_fuse!(BoxBranchV2 => conv0, conv1);

impl Forward for BoxBranchV2 {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        self.forward_box_only(x)
    }
}

/// Depthwise-free dense classification branch (`[1×1 align] + WS-QARepConv3x3 + 1×1 out`).
///
/// Tensor names: optional `align.*`, `conv0.*`, `out.{weight, bias}`.
pub struct ClsBranchV2 {
    /// Optional `Conv(C_L → c_cls, 1×1)` (omitted when `C_L == c_cls`, e.g. P3 on `folo2-n`).
    pub align: Option<ConvBnAct>,
    /// Dense `WS-QARepConv3x3(c_cls → c_cls)`.
    pub conv0: WsQARepConv3x3,
    /// `Conv2d(c_cls → nc, 1×1)` with bias.
    pub out: Conv2d,
}

impl ClsBranchV2 {
    /// Build a DW-free v2 classification branch for level input width `c_in`.
    pub fn new(c_in: usize, c_cls: usize, num_classes: usize, init_ctx: &mut Init) -> Self {
        let align = (c_in != c_cls).then(|| init_ctx.conv(c_in, c_cls, 1, 1));
        let conv0 = WsQARepConv3x3::new(c_cls, c_cls, init_ctx);
        let out = Conv2d::new(Conv2dConfig::new(c_cls, num_classes, 1), init_ctx.rng);
        ClsBranchV2 { align, conv0, out }
    }

    /// Forward returning `(cls_logits [B, nc, H, W], pre_out_feat [B, c_cls, H, W])`.
    pub fn forward_with_feat(&self, x: &Tensor) -> Result<(Tensor, Tensor)> {
        let h = match &self.align {
            Some(a) => a.forward(x)?,
            None => x.clone(),
        };
        let feat = self.conv0.forward(&h)?;
        let logits = self.out.forward(&feat)?;
        Ok((logits, feat))
    }

    /// Forward returning `(cls_logits [B, nc, H, W], cross_feat [B, c_cls, H, W])` where `cross_feat` is
    /// the post-`align` tensor (or `x` directly when `align` is `None`) for zero-adapter CrossKD.
    pub fn forward_with_cross_feat(&self, x: &Tensor) -> Result<(Tensor, Tensor)> {
        let aligned = match &self.align {
            Some(a) => a.forward(x)?,
            None => x.clone(),
        };
        let feat = self.conv0.forward(&aligned)?;
        let logits = self.out.forward(&feat)?;
        Ok((logits, aligned))
    }

    /// Run `conv0 -> out` on a post-`align` CrossKD feature map `[B, c_cls, H, W]` with this branch's
    /// weights strictly frozen (detached, zero parameter gradients, no BN stat updates) while preserving
    /// autograd gradients back into `aligned`.
    pub fn forward_tail_frozen(&self, aligned: &Tensor) -> Result<Tensor> {
        let feat = rep_conv_frozen(&self.conv0, aligned)?;
        conv2d_frozen(&self.out, &feat, Activation::Identity)
    }
}

impl_module_children!(ClsBranchV2 => (opt "align": align), conv0, out);
impl_fuse!(ClsBranchV2 => align, conv0);

impl Forward for ClsBranchV2 {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        Ok(self.forward_with_feat(x)?.0)
    }
}

/// Content-adaptive lateral competition gate for NMS-free `o2o` classification logits:
///
/// ```text
/// g = sigmoid(Conv1x1(feat_cls, c_cls -> 1))
/// Z_o2o = Z - softplus(alpha_c) * g * (MaxPool3x3_s1(Z) - Z)
/// ```
///
/// Local `3×3` maxima satisfy `MaxPool3x3(Z) - Z == 0`, preserving true peaks identically while
/// suppressing non-peak duplicates (`Z_o2o <= Z` everywhere).
pub struct PeakSuppress {
    /// Spatial gate projection `Conv2d(c_cls → 1, 1×1)`.
    pub gate: Conv2d,
    /// Per-class unconstrained suppression strength `[nc]` (mapped through `softplus`).
    pub alpha_raw: Tensor,
    /// Number of classes.
    pub num_classes: usize,
}

impl PeakSuppress {
    /// Build a `PeakSuppress` gate for `c_cls` feature channels and `num_classes` classes.
    pub fn new(c_cls: usize, num_classes: usize, init_ctx: &mut Init) -> Self {
        let gate = Conv2d::new(Conv2dConfig::new(c_cls, 1, 1), init_ctx.rng);
        let alpha_raw = Tensor::full([num_classes], PEAK_SUPPRESS_ALPHA_INIT).requires_grad_();
        PeakSuppress { gate, alpha_raw, num_classes }
    }

    /// Apply content-adaptive peak-preserving suppression to `logits [B, nc, H, W]` using `feat [B, c_cls, H, W]`.
    pub fn apply(&self, logits: &Tensor, feat: &Tensor) -> Result<Tensor> {
        let g = self.gate.forward(feat)?.sigmoid()?;
        let under_autocast = folo_core::autocast_dtype().is_some();
        let upcast = under_autocast || self.alpha_raw.dtype() != logits.dtype();
        let target_dt = if upcast { folo_core::DType::F32 } else { logits.dtype() };
        let cast = |t: &Tensor| -> Result<Tensor> {
            Ok(if t.dtype() == target_dt { t.clone() } else { t.to_dtype(target_dt)? })
        };
        let (z, g) = (cast(logits)?, cast(&g)?);
        let alpha = cast(&self.alpha_raw)?.softplus()?.reshape([1, self.num_classes, 1, 1])?;
        let out = z.sub(&z.max_pool2d(3, 1, 1)?.sub(&z)?.mul(&g)?.mul(&alpha)?)?;
        if upcast && (!under_autocast || !is_grad_enabled()) && logits.dtype() != folo_core::DType::F32 {
            Ok(out.to_dtype(logits.dtype())?)
        } else {
            Ok(out)
        }
    }
}

impl Module for PeakSuppress {
    fn visit_tensors(&self, f: &mut dyn FnMut(&str, &Tensor, TensorKind)) {
        f("alpha_raw", &self.alpha_raw, TensorKind::Parameter);
    }

    fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
        f("gate", &self.gate);
    }
}

/// One level of the one-to-one (`o2o`) classification branch with [`PeakSuppress`].
/// Box regression is shared with [`HeadLevelV2::box_branch`] (cutting `o2o` head VRAM).
pub struct O2oClsLevel {
    /// DW-free classification branch producing pre-suppression `o2o` logits and features.
    pub cls_branch: ClsBranchV2,
    /// Content-adaptive `3×3` peak competition gate.
    pub suppress: PeakSuppress,
}

impl O2oClsLevel {
    fn new(c_in: usize, c_cls: usize, num_classes: usize, init_ctx: &mut Init) -> Self {
        O2oClsLevel {
            cls_branch: ClsBranchV2::new(c_in, c_cls, num_classes, init_ctx),
            suppress: PeakSuppress::new(c_cls, num_classes, init_ctx),
        }
    }

    fn forward_o2o_cls(&self, x: &Tensor) -> Result<Tensor> {
        let (logits, feat) = self.cls_branch.forward_with_feat(x)?;
        self.suppress.apply(&logits, &feat)
    }
}

impl_module_children!(O2oClsLevel => ("cls": cls_branch), suppress);
impl_fuse!(O2oClsLevel => cls_branch);

/// One level of [`LazyAlignHead`].
pub struct HeadLevelV2 {
    /// Compact aligned box branch (`head.box.L.*`).
    pub box_branch: BoxBranchV2,
    /// DW-free dense classification branch (`head.cls.L.*`).
    pub cls_branch: ClsBranchV2,
    /// Spatial stride (`8`, `16`, or `32`).
    pub stride: u32,
}

impl_fuse!(HeadLevelV2 => box_branch, cls_branch);

impl HeadLevelV2 {
    #[allow(clippy::too_many_arguments)]
    fn new(
        c_in: usize,
        stride: u32,
        c_box: usize,
        c_cls: usize,
        nc: usize,
        reg_max: usize,
        iou_head: bool,
        init_ctx: &mut Init,
    ) -> Self {
        HeadLevelV2 {
            box_branch: BoxBranchV2::new(c_in, c_box, reg_max, iou_head, init_ctx),
            cls_branch: ClsBranchV2::new(c_in, c_cls, nc, init_ctx),
            stride,
        }
    }
}

/// FOLO v2 decoupled detection head (`LazyAlignHead`).
pub struct LazyAlignHead {
    /// Per-level `o2m` box and class branches (`p3`, `p4`, `p5`).
    pub levels: Vec<HeadLevelV2>,
    /// Optional `o2o` classification branches with [`PeakSuppress`] (sharing `box_branch` with `o2m`).
    pub o2o_cls: Option<Vec<O2oClsLevel>>,
    /// Box branch hidden width (`32` on `n`/`s`).
    pub c_box: usize,
    /// Class branch hidden width (`64` on `n`/`s`).
    pub c_cls: usize,
    /// DFL bins per side (`16`).
    pub reg_max: usize,
    /// Number of classes.
    pub num_classes: usize,
    /// Whether the opt-in separate `iou_out` branch is present.
    pub has_iou_head: bool,
    /// Whether `o2o` detaches its feature inputs during training (default `true`; progressive un-detach sets `false`).
    pub o2o_detach: bool,
    /// Whether `cls.out.bias` uses the MAL prior (`-4.595`) instead of the plain-BCE prior.
    pub mal_bias_prior: bool,
}

impl LazyAlignHead {
    /// Construct a `LazyAlignHead` for P3/P4/P5 input channels `in_channels`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        in_channels: [usize; 3],
        strides: [u32; 3],
        c_box: usize,
        c_cls: usize,
        num_classes: usize,
        reg_max: usize,
        o2o: bool,
        iou_head: bool,
        mal_bias_prior: bool,
        init_ctx: &mut Init,
    ) -> Result<Self> {
        let levels = in_channels
            .iter()
            .zip(&strides)
            .map(|(&c, &s)| HeadLevelV2::new(c, s, c_box, c_cls, num_classes, reg_max, iou_head, init_ctx))
            .collect();
        let o2o_cls = o2o.then(|| {
            in_channels.iter().map(|&c| O2oClsLevel::new(c, c_cls, num_classes, init_ctx)).collect()
        });
        let head = LazyAlignHead {
            levels,
            o2o_cls,
            c_box,
            c_cls,
            reg_max,
            num_classes,
            has_iou_head: iou_head,
            o2o_detach: true,
            mal_bias_prior,
        };
        head.reset_priors()?;
        Ok(head)
    }

    fn cls_prior(&self, stride: u32) -> f32 {
        if self.mal_bias_prior { MAL_CLS_BIAS_PRIOR } else { init::cls_bias_prior(self.num_classes, stride) }
    }

    /// Write output bias priors: `box.out.bias = 2.0`, `iou_out.bias = 0.0`, and either
    /// [`MAL_CLS_BIAS_PRIOR`] (when `mal_bias_prior`) or FOLO v1's per-level `cls_bias_prior`.
    pub fn reset_priors(&self) -> Result<()> {
        let set_b = |b: Option<&Tensor>, v: f32| b.map(|t| init::constant_(t, v)).transpose().map(|_| ());
        for l in &self.levels {
            set_b(l.box_branch.out.bias.as_ref(), init::BOX_BIAS_PRIOR)?;
            set_b(l.box_branch.iou_out.as_ref().and_then(|iou| iou.bias.as_ref()), 0.0)?;
            set_b(l.cls_branch.out.bias.as_ref(), self.cls_prior(l.stride))?;
        }
        if let Some(o2o) = &self.o2o_cls {
            for (ol, l) in o2o.iter().zip(&self.levels) {
                set_b(ol.cls_branch.out.bias.as_ref(), self.cls_prior(l.stride))?;
            }
        }
        Ok(())
    }

    fn run_box_level(&self, i: usize, x: &Tensor, with_iou: bool) -> Result<(Tensor, Option<Tensor>)> {
        let (b, _, h, w) = x.dims4()?;
        let (bx, iou) = if with_iou {
            self.levels[i].box_branch.forward_box_iou(x)?
        } else {
            (self.levels[i].box_branch.forward_box_only(x)?, None)
        };
        Ok((bx.reshape([b, 4 * self.reg_max, h * w])?, iou.map(|t| t.reshape([b, 1, h * w])).transpose()?))
    }

    fn cat_box_iou(
        &self,
        box_outs: Vec<(Tensor, Option<Tensor>)>,
        with_iou: bool,
    ) -> Result<(Tensor, Option<Tensor>)> {
        let (boxes, ious): (Vec<_>, Vec<_>) = box_outs.into_iter().unzip();
        let box_raw = Tensor::cat(&boxes, 2)?;
        let iou_raw = if with_iou && self.has_iou_head {
            let ious: Vec<Tensor> = ious.into_iter().map(|t| t.expect("iou_out")).collect();
            Some(Tensor::cat(&ious, 2)?)
        } else {
            None
        };
        Ok((box_raw, iou_raw))
    }

    fn run_levels<T: Send>(cpu_eval: bool, f: impl Fn(usize) -> Result<T> + Sync) -> Result<Vec<T>> {
        if cpu_eval {
            (0..3).into_par_iter().map(|i| with_no_grad(|| f(i))).collect()
        } else {
            (0..3).map(f).collect()
        }
    }

    /// One-to-many raw outputs: `(box_raw [B, 4·reg_max, A], cls_raw [B, nc, A], iou_raw Option<[B, 1, A]>)`.
    pub fn forward(&self, feats: [&Tensor; 3]) -> Result<(Tensor, Tensor, Option<Tensor>)> {
        let run_box = |i: usize| self.run_box_level(i, feats[i], true);
        let run_cls = |i: usize| -> Result<Tensor> {
            let (b, _, h, w) = feats[i].dims4()?;
            Ok(self.levels[i].cls_branch.forward(feats[i])?.reshape([b, self.num_classes, h * w])?)
        };
        let cpu_eval = feats.iter().all(|x| x.device().is_cpu()) && !is_grad_enabled();
        let (box_outs, cls_outs) = if cpu_eval {
            rayon::join(|| Self::run_levels(true, run_box), || Self::run_levels(true, run_cls))
        } else {
            (Self::run_levels(false, run_box), Self::run_levels(false, run_cls))
        };
        let (box_raw, iou_raw) = self.cat_box_iou(box_outs?, true)?;
        Ok((box_raw, Tensor::cat(&cls_outs?, 2)?, iou_raw))
    }

    /// One-to-many raw outputs plus [`CrossKdFeatures`] (`box.conv0` and `cls.align` outputs at all 3 levels)
    /// with zero redundant compute.
    pub fn forward_with_cross_features(
        &self,
        feats: [&Tensor; 3],
    ) -> Result<(Tensor, Tensor, Option<Tensor>, CrossKdFeatures)> {
        let run_box = |i: usize| -> Result<((Tensor, Option<Tensor>), Tensor)> {
            let (b, _, h, w) = feats[i].dims4()?;
            let (bx, iou, mid) = self.levels[i].box_branch.forward_with_cross_feat(feats[i])?;
            let bx = bx.reshape([b, 4 * self.reg_max, h * w])?;
            let iou = iou.map(|t| t.reshape([b, 1, h * w])).transpose()?;
            Ok(((bx, iou), mid))
        };
        let run_cls = |i: usize| -> Result<(Tensor, Tensor)> {
            let (b, _, h, w) = feats[i].dims4()?;
            let (cls, aligned) = self.levels[i].cls_branch.forward_with_cross_feat(feats[i])?;
            Ok((cls.reshape([b, self.num_classes, h * w])?, aligned))
        };
        let cpu_eval = feats.iter().all(|x| x.device().is_cpu()) && !is_grad_enabled();
        let (box_res, cls_res) = if cpu_eval {
            rayon::join(|| Self::run_levels(true, run_box), || Self::run_levels(true, run_cls))
        } else {
            (Self::run_levels(false, run_box), Self::run_levels(false, run_cls))
        };
        let (box_outs, box_mids): (Vec<_>, Vec<_>) = box_res?.into_iter().unzip();
        let (cls_outs, cls_aligned): (Vec<_>, Vec<_>) = cls_res?.into_iter().unzip();
        let (box_raw, iou_raw) = self.cat_box_iou(box_outs, true)?;
        let cls_raw = Tensor::cat(&cls_outs, 2)?;
        let cross = CrossKdFeatures {
            box_feats: box_mids.try_into().expect("3 box levels"),
            cls_feats: cls_aligned.try_into().expect("3 cls levels"),
        };
        Ok((box_raw, cls_raw, iou_raw, cross))
    }

    /// Run this head's frozen `o2m` tail (`box.conv1 -> box.out` and `cls.conv0 -> cls.out`) on a student's
    /// [`CrossKdFeatures`], returning `(box_raw [B, 4·reg_max, A], cls_raw [B, nc, A])`.
    ///
    /// Teacher weights are strictly detached (zero gradients on teacher parameters, no BN stat updates)
    /// while autograd gradients flow cleanly back into `feats.box_feats` and `feats.cls_feats`.
    pub fn forward_cross_tail(&self, feats: &CrossKdFeatures) -> Result<(Tensor, Tensor)> {
        let mut batch = None;
        for l in 0..3 {
            let (bb, cb, hb, wb) = feats.box_feats[l].dims4().map_err(|_| {
                Error::Invalid(format!(
                    "LazyAlignHead::forward_cross_tail: box_feats[{l}] {:?} must be NCHW",
                    feats.box_feats[l].dims()
                ))
            })?;
            let (bc, cc, hc, wc) = feats.cls_feats[l].dims4().map_err(|_| {
                Error::Invalid(format!(
                    "LazyAlignHead::forward_cross_tail: cls_feats[{l}] {:?} must be NCHW",
                    feats.cls_feats[l].dims()
                ))
            })?;
            if cb != self.c_box || cc != self.c_cls {
                return Err(Error::Invalid(format!(
                    "LazyAlignHead::forward_cross_tail: level {l} channels (box={cb}, cls={cc}) do not match teacher (c_box={}, c_cls={})",
                    self.c_box, self.c_cls
                )));
            }
            if (bb, hb, wb) != (bc, hc, wc) {
                return Err(Error::Invalid(format!(
                    "LazyAlignHead::forward_cross_tail: level {l} box_feats ({bb},{hb},{wb}) and cls_feats ({bc},{hc},{wc}) disagree"
                )));
            }
            if let Some(b0) = batch
                && b0 != bb
            {
                return Err(Error::Invalid(format!(
                    "LazyAlignHead::forward_cross_tail: level {l} batch {bb} != level 0 batch {b0}"
                )));
            }
            batch = Some(bb);
        }
        let run_box = |i: usize| -> Result<Tensor> {
            let (b, _, h, w) = feats.box_feats[i].dims4()?;
            Ok(self.levels[i].box_branch.forward_tail_frozen(&feats.box_feats[i])?.reshape([
                b,
                4 * self.reg_max,
                h * w,
            ])?)
        };
        let run_cls = |i: usize| -> Result<Tensor> {
            let (b, _, h, w) = feats.cls_feats[i].dims4()?;
            Ok(self.levels[i].cls_branch.forward_tail_frozen(&feats.cls_feats[i])?.reshape([
                b,
                self.num_classes,
                h * w,
            ])?)
        };
        let cpu_eval =
            feats.box_feats.iter().chain(&feats.cls_feats).all(|x| x.device().is_cpu()) && !is_grad_enabled();
        let (box_outs, cls_outs) = if cpu_eval {
            rayon::join(|| Self::run_levels(true, run_box), || Self::run_levels(true, run_cls))
        } else {
            (Self::run_levels(false, run_box), Self::run_levels(false, run_cls))
        };
        Ok((Tensor::cat(&box_outs?, 2)?, Tensor::cat(&cls_outs?, 2)?))
    }

    /// One-to-one raw outputs `(box_raw, cls_raw_o2o, iou_raw)` sharing `box_branch`.
    ///
    /// When `o2o_detach` is true and autograd is enabled, gradients stop strictly at the backbone/neck feature
    /// inputs `feats` while `box_branch` weights still receive `o2o` box+DFL gradients (running `box_branch` on
    /// the detached features). When `o2o_detach` is false or autograd is disabled, `shared_box` is reused directly
    /// with zero redundant compute.
    pub fn forward_o2o(
        &self,
        feats: [&Tensor; 3],
        shared_box: Option<&Tensor>,
    ) -> Result<Option<(Tensor, Tensor, Option<Tensor>)>> {
        let Some(o2o_levels) = &self.o2o_cls else { return Ok(None) };
        let detach_feats = self.o2o_detach && is_grad_enabled();
        let detached;
        let cls_feats = if detach_feats {
            detached = feats.map(Tensor::detach);
            [&detached[0], &detached[1], &detached[2]]
        } else {
            feats
        };
        let run_o2o_cls = |i: usize| -> Result<Tensor> {
            let (b, _, h, w) = cls_feats[i].dims4()?;
            Ok(o2o_levels[i].forward_o2o_cls(cls_feats[i])?.reshape([b, self.num_classes, h * w])?)
        };
        let cpu_eval = feats.iter().all(|x| x.device().is_cpu()) && !is_grad_enabled();
        if shared_box.is_none() && cpu_eval {
            let (box_outs, cls_parts) = rayon::join(
                || Self::run_levels(true, |i| self.run_box_level(i, cls_feats[i], true)),
                || Self::run_levels(true, run_o2o_cls),
            );
            let (box_raw, iou_raw) = self.cat_box_iou(box_outs?, true)?;
            return Ok(Some((box_raw, Tensor::cat(&cls_parts?, 2)?, iou_raw)));
        }
        let cls_raw = Tensor::cat(&Self::run_levels(cpu_eval, run_o2o_cls)?, 2)?;
        let (box_raw, iou_raw) = match (shared_box, detach_feats) {
            (Some(b), false) => (b.clone(), None),
            (Some(_), true) => {
                // Recompute on detached `feats` so `o2o` box+DFL losses train `box_branch` weights without
                // pushing gradients into the backbone/neck, while keeping training-mode `box_branch` BN running
                // stats updated only once per batch (from the `o2m` pass) and skipping `iou_out`.
                let _no_bn = folo_nn::no_bn_stats_update();
                let box_outs = Self::run_levels(false, |i| self.run_box_level(i, cls_feats[i], false))?;
                self.cat_box_iou(box_outs, false)?
            }
            (None, _) => {
                let box_outs = Self::run_levels(false, |i| self.run_box_level(i, cls_feats[i], true))?;
                self.cat_box_iou(box_outs, true)?
            }
        };
        Ok(Some((box_raw, cls_raw, iou_raw)))
    }
}

impl Module for LazyAlignHead {
    fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
        for (l, name) in self.levels.iter().zip(LEVELS) {
            f(&format!("box.{name}"), &l.box_branch);
            f(&format!("cls.{name}"), &l.cls_branch);
        }
        if let Some(o2o) = &self.o2o_cls {
            for (ol, name) in o2o.iter().zip(LEVELS) {
                f(&format!("o2o.{name}"), ol);
            }
        }
    }
}

impl Fuse for LazyAlignHead {
    fn fuse_(&mut self) -> Result<()> {
        for l in &mut self.levels {
            l.fuse_()?;
        }
        if let Some(o2o) = &mut self.o2o_cls {
            for ol in o2o {
                ol.fuse_()?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use folo_core::{DType, autocast, rng::Rng};

    #[test]
    fn peak_suppress_under_autocast_keeps_f32_alpha_grad_finite() {
        let mut rng = Rng::seed(42);
        let mut init_ctx = Init::new(&mut rng);
        let ps = PeakSuppress::new(8, 2, &mut init_ctx);
        // Large spatial map (32x32 = 1024 cells) with GradScaler-like scale 65536.0:
        // reducing in F16 overflows 65504 to ±Inf; F32 reduction must remain finite.
        let logits_f32 = Tensor::rand_uniform([2, 2, 32, 32], -2.0, 2.0, &mut rng).requires_grad_();
        let feat_f32 = Tensor::rand_uniform([2, 8, 32, 32], -1.0, 1.0, &mut rng).requires_grad_();
        let logits_f16 = logits_f32.to_dtype(DType::F16).unwrap().detach().requires_grad_();

        let out = {
            let _amp = autocast();
            ps.apply(&logits_f16, &feat_f32).unwrap()
        };
        assert_eq!(out.dtype(), DType::F32, "PeakSuppress under autocast must keep F32 output");
        let scaled_loss = out.sum_all().unwrap().mul_scalar(65_536.0).unwrap();
        let grads = scaled_loss.backward().unwrap();
        let g_alpha = grads.get(&ps.alpha_raw).expect("alpha_raw gradient");
        assert_eq!(g_alpha.dtype(), DType::F32);
        let vals = g_alpha.to_vec::<f32>().unwrap();
        assert_eq!(vals.len(), 2);
        assert!(vals.iter().all(|v| v.is_finite()), "alpha_raw grad overflowed: {vals:?}");
        // Must have magnitude well above F16 max (65504) to confirm the test genuinely exercises overflow protection.
        assert!(
            vals.iter().any(|v| v.abs() > 1e5),
            "expected scaled alpha_raw gradient > 1e5 to exercise F16 overflow regime, got {vals:?}"
        );

        // Outside autocast with explicit F16 logits and F32 alpha_raw, output casts back to F16.
        let out_infer = ps.apply(&logits_f16.detach(), &feat_f32.detach()).unwrap();
        assert_eq!(out_infer.dtype(), DType::F16);
    }

    #[test]
    fn cross_kd_forward_tail_grad_check_and_frozen_teacher() {
        use crate::model::v2::{FoloV2Config, FoloV2Model};
        use folo_core::testing::{GradCheck, grad_check_with};

        // 1. Finite-difference gradient check on `LazyAlignHead::forward_cross_tail` (both fused & unfused).
        for do_fuse in [false, true] {
            let mut rng = Rng::seed(101 + u64::from(do_fuse));
            let mut init_ctx = Init::new(&mut rng);
            let mut head =
                LazyAlignHead::new([8, 12, 16], [8, 16, 32], 4, 6, 3, 4, false, false, false, &mut init_ctx)
                    .unwrap();
            head.eval();
            if do_fuse {
                head.fuse_().unwrap();
            }
            let inputs = vec![
                Tensor::rand_uniform([1, 4, 4, 4], -1.0, 1.0, &mut rng),
                Tensor::rand_uniform([1, 4, 2, 2], -1.0, 1.0, &mut rng),
                Tensor::rand_uniform([1, 4, 1, 1], -1.0, 1.0, &mut rng),
                Tensor::rand_uniform([1, 6, 4, 4], -1.0, 1.0, &mut rng),
                Tensor::rand_uniform([1, 6, 2, 2], -1.0, 1.0, &mut rng),
                Tensor::rand_uniform([1, 6, 1, 1], -1.0, 1.0, &mut rng),
            ];
            let mut w_rng = Rng::seed(999 + u64::from(do_fuse));
            let w_box = Tensor::randn([1, 16, 21], 0.0, 0.25, &mut w_rng);
            let w_cls = Tensor::randn([1, 3, 21], 0.0, 0.25, &mut w_rng);
            let opts = GradCheck { eps: 5e-3, atol: 2e-3, rtol: 2e-2, max_checks: 24, seed: 7 };
            grad_check_with(
                |v| {
                    let feats = CrossKdFeatures {
                        box_feats: [v[0].clone(), v[1].clone(), v[2].clone()],
                        cls_feats: [v[3].clone(), v[4].clone(), v[5].clone()],
                    };
                    let (bx, cx) = head.forward_cross_tail(&feats).map_err(|e| {
                        folo_core::Error::InvalidArgument { op: "forward_cross_tail", msg: e.to_string() }
                    })?;
                    bx.mul(&w_box)?.mean_all()?.add(&cx.mul(&w_cls)?.mean_all()?)
                },
                &inputs,
                &opts,
            )
            .unwrap();

            // Verify zero gradients on EVERY teacher parameter even when unfused.
            let leaves: Vec<Tensor> = inputs.iter().map(|t| t.detach().requires_grad_()).collect();
            let feats = CrossKdFeatures {
                box_feats: [leaves[0].clone(), leaves[1].clone(), leaves[2].clone()],
                cls_feats: [leaves[3].clone(), leaves[4].clone(), leaves[5].clone()],
            };
            let (bx, cx) = head.forward_cross_tail(&feats).unwrap();
            let loss = bx
                .square()
                .unwrap()
                .sum_all()
                .unwrap()
                .add(&cx.square().unwrap().sum_all().unwrap())
                .unwrap();
            let grads = loss.backward().unwrap();
            for leaf in &leaves {
                let g = grads.get(leaf).expect("student cross_feat gradient");
                assert!(g.to_vec::<f32>().unwrap().iter().any(|&v| v.abs() > 1e-6));
            }
            for p in head.parameters() {
                assert!(
                    grads.get(&p).is_none(),
                    "frozen teacher param must receive zero grad (fused={do_fuse})"
                );
            }
        }

        // 2. End-to-end zero-adapter `folo2-s -> folo2-n` CrossKD flow.
        let mut rng = Rng::seed(202);
        let teacher = FoloV2Model::with_rng(FoloV2Config::new("s", 4).unwrap(), &mut rng)
            .unwrap()
            .fused_eval_clone()
            .unwrap();
        let student = FoloV2Model::with_rng(FoloV2Config::new("n", 4).unwrap(), &mut rng).unwrap();
        assert_eq!((teacher.head.c_box, teacher.head.c_cls), (32, 64));
        assert_eq!((student.head.c_box, student.head.c_cls), (32, 64));

        let x = Tensor::rand_uniform([2, 3, 64, 64], 0.0, 1.0, &mut rng);
        let (out, cross_feats) = student.forward_with_cross_features(&x).unwrap();
        for l in 0..3 {
            assert_eq!(cross_feats.box_feats[l].dims()[1], 32);
            assert_eq!(cross_feats.cls_feats[l].dims()[1], 64);
        }
        let cross_out = teacher.forward_cross_tail(&cross_feats, out.anchors.clone()).unwrap();
        assert_eq!(cross_out.box_raw.dims(), out.box_raw.dims());
        assert_eq!(cross_out.cls_raw.dims(), out.cls_raw.dims());

        let loss = cross_out
            .box_raw
            .square()
            .unwrap()
            .mean_all()
            .unwrap()
            .add(&cross_out.cls_raw.square().unwrap().mean_all().unwrap())
            .unwrap();
        let grads = loss.backward().unwrap();
        // Student backbone + neck + box.conv0 + cls.align get CrossKD gradients; student tail does not.
        assert!(grads.get(&student.backbone.stem.conv.conv.weight).is_some());
        assert!(
            grads.get(&student.head.levels[0].box_branch.conv0.branches.as_ref().unwrap().w3x3).is_some()
        );
        assert!(grads.get(&student.head.levels[1].cls_branch.align.as_ref().unwrap().conv.weight).is_some());
        assert!(grads.get(&student.head.levels[0].box_branch.out.weight).is_none());
        assert!(grads.get(&student.head.levels[0].cls_branch.out.weight).is_none());
        for p in teacher.parameters() {
            assert!(grads.get(&p).is_none(), "teacher parameter must remain frozen");
        }

        // Mismatched `c_box`/`c_cls` (`folo2-m` has 48/96) is cleanly rejected.
        let m_teacher = FoloV2Model::with_rng(FoloV2Config::new("m", 4).unwrap(), &mut rng)
            .unwrap()
            .fused_eval_clone()
            .unwrap();
        assert!(m_teacher.forward_cross_tail(&cross_feats, out.anchors).is_err());
    }
}
