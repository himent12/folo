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
use super::fdr::LoopedFdrHead;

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
        let (box_raw, iou_raw, _) = self.forward_box_iou_with_feat(x)?;
        Ok((box_raw, iou_raw))
    }

    /// Forward returning `(box_logits [B, 4·reg_max, H, W], iou_logit Option<[B, 1, H, W]>, feat [B, c_box, H, W])`
    /// where `feat` is the post-`conv1` tensor consumed by [`LoopedFdrHead`].
    pub fn forward_box_iou_with_feat(&self, x: &Tensor) -> Result<(Tensor, Option<Tensor>, Tensor)> {
        let feat = self.conv1.forward(&self.conv0.forward(x)?)?;
        let box_raw = self.out.forward(&feat)?;
        let iou_raw = self.iou_out.as_ref().map(|m| m.forward(&feat)).transpose()?;
        Ok((box_raw, iou_raw, feat))
    }

    /// Forward returning `(box_logits [B, 4·reg_max, H, W], iou_logit Option<[B, 1, H, W]>, cross_feat [B, c_box, H, W])`
    /// where `cross_feat` is the post-`conv0` tensor shared across same-`c_box` scales for zero-adapter CrossKD.
    pub fn forward_with_cross_feat(&self, x: &Tensor) -> Result<(Tensor, Option<Tensor>, Tensor)> {
        let (box_raw, iou_raw, mid, _) = self.forward_with_cross_and_box_feat(x)?;
        Ok((box_raw, iou_raw, mid))
    }

    /// Forward returning `(box_logits, iou_logit, cross_feat (post-conv0), box_feat (post-conv1))`.
    pub fn forward_with_cross_and_box_feat(
        &self,
        x: &Tensor,
    ) -> Result<(Tensor, Option<Tensor>, Tensor, Tensor)> {
        let mid = self.conv0.forward(x)?;
        let feat = self.conv1.forward(&mid)?;
        let box_raw = self.out.forward(&feat)?;
        let iou_raw = self.iou_out.as_ref().map(|m| m.forward(&feat)).transpose()?;
        Ok((box_raw, iou_raw, mid, feat))
    }

    /// Run `conv1 -> out` on a post-`conv0` CrossKD feature map `[B, c_box, H, W]` with this branch's
    /// weights strictly frozen (detached, zero parameter gradients, no BN stat updates) while preserving
    /// autograd gradients back into `mid`.
    pub fn forward_tail_frozen(&self, mid: &Tensor) -> Result<Tensor> {
        let feat = rep_conv_frozen(&self.conv1, mid)?;
        conv2d_frozen(&self.out, &feat, Activation::Identity)
    }

    /// Forward returning `(box_logits [B, 4·reg_max, H, W], feat [B, c_box, H, W])` without computing `iou_out`.
    pub(crate) fn forward_box_only_with_feat(&self, x: &Tensor) -> Result<(Tensor, Tensor)> {
        let feat = self.conv1.forward(&self.conv0.forward(x)?)?;
        let box_raw = self.out.forward(&feat)?;
        Ok((box_raw, feat))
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
        let gate_logit = self.gate.forward(feat)?;
        let under_autocast = folo_core::autocast_dtype().is_some();
        if under_autocast && is_grad_enabled() && logits.dtype() != folo_core::DType::F32 {
            let z = logits.to_dtype(folo_core::DType::F32)?;
            Ok(z.peak_suppress(&self.alpha_raw, &gate_logit)?)
        } else {
            Ok(logits.peak_suppress(&self.alpha_raw, &gate_logit)?)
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
    /// Optional weight-shared Looped Fine-Grained Distribution Refinement adapter (`head.fdr.*`).
    pub fdr: Option<LoopedFdrHead>,
}

/// Combined raw outputs returned by [`LazyAlignHead::forward_with_cross_features_and_aux`].
pub type CrossHeadAuxOutputs = (Tensor, Tensor, Option<Tensor>, Vec<Tensor>, CrossKdFeatures);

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
            fdr: None,
        };
        head.reset_priors()?;
        Ok(head)
    }

    /// Attach a weight-shared [`LoopedFdrHead`] with `loops >= 1` refinement iterations (`0` is a no-op).
    pub fn with_fdr(mut self, loops: usize, init_ctx: &mut Init) -> Result<Self> {
        if loops > 0 {
            self.fdr = Some(LoopedFdrHead::new(
                self.c_box,
                self.reg_max,
                self.num_classes,
                loops,
                self.has_iou_head,
                init_ctx,
            )?);
        }
        Ok(self)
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

    fn flatten_4d(t: &Tensor, want: [usize; 4], name: &str) -> Result<Tensor> {
        if t.dims() != want {
            return Err(Error::Invalid(format!(
                "LazyAlignHead: {name} expected shape {want:?}, got {:?}",
                t.dims()
            )));
        }
        Ok(t.reshape([want[0], want[1], want[2] * want[3]])?)
    }

    fn run_box_level(&self, i: usize, x: &Tensor, with_iou: bool) -> Result<(Tensor, Option<Tensor>)> {
        let (b, _, h, w) = x.dims4()?;
        let (bx, iou) = if let Some(fdr) = &self.fdr {
            let (bx0, iou0, feat_box) = self.levels[i].box_branch.forward_box_iou_with_feat(x)?;
            let iou0 = if with_iou { iou0 } else { None };
            fdr.refine_box_only(&feat_box, bx0, iou0)?
        } else if with_iou {
            self.levels[i].box_branch.forward_box_iou(x)?
        } else {
            (self.levels[i].box_branch.forward_box_only(x)?, None)
        };
        Ok((
            Self::flatten_4d(&bx, [b, 4 * self.reg_max, h, w], "box_logits")?,
            iou.map(|t| Self::flatten_4d(&t, [b, 1, h, w], "iou_logits")).transpose()?,
        ))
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

    pub(super) fn forward_cls_level(&self, l: usize, x: &Tensor, o2o: bool) -> Result<Tensor> {
        match o2o.then_some(self.o2o_cls.as_deref()).flatten() {
            Some(ol) => ol[l].forward_o2o_cls(x),
            None => self.levels[l].cls_branch.forward(x),
        }
    }

    fn run_levels<T: Send>(cpu_eval: bool, f: impl Fn(usize) -> Result<T> + Sync) -> Result<Vec<T>> {
        if cpu_eval {
            (0..3).into_par_iter().map(|i| with_no_grad(|| f(i))).collect()
        } else {
            (0..3).map(f).collect()
        }
    }

    fn run_box_cls_levels<B: Send, C: Send>(
        cpu_eval: bool,
        run_box: impl Fn(usize) -> Result<B> + Sync,
        run_cls: impl Fn(usize) -> Result<C> + Sync,
    ) -> Result<(Vec<B>, Vec<C>)> {
        let (b, c) = if cpu_eval {
            let (rb, rc) = (&run_box, &run_cls);
            rayon::join(|| Self::run_levels(true, rb), || Self::run_levels(true, rc))
        } else {
            (Self::run_levels(false, run_box), Self::run_levels(false, run_cls))
        };
        Ok((b?, c?))
    }

    /// One-to-many raw outputs: `(box_raw [B, 4·reg_max, A], cls_raw [B, nc, A], iou_raw Option<[B, 1, A]>)`.
    pub fn forward(&self, feats: [&Tensor; 3]) -> Result<(Tensor, Tensor, Option<Tensor>)> {
        if self.fdr.is_some() {
            let (bx, cx, ix, _) = self.forward_with_aux(feats, false)?;
            return Ok((bx, cx, ix));
        }
        let cpu_eval = feats.iter().all(|x| x.device().is_cpu()) && !is_grad_enabled();
        let (box_outs, cls_outs) = Self::run_box_cls_levels(
            cpu_eval,
            |i| self.run_box_level(i, feats[i], true),
            |i| {
                let (b, _, h, w) = feats[i].dims4()?;
                Ok(self.levels[i].cls_branch.forward(feats[i])?.reshape([b, self.num_classes, h * w])?)
            },
        )?;
        let (box_raw, iou_raw) = self.cat_box_iou(box_outs, true)?;
        Ok((box_raw, Tensor::cat(&cls_outs, 2)?, iou_raw))
    }

    /// One-to-many raw outputs plus optional intermediate Looped-FDR box logits (`aux_box_raw`, length
    /// `fdr.loops` when `record_aux && self.fdr.is_some()`, else empty).
    pub fn forward_with_aux(
        &self,
        feats: [&Tensor; 3],
        record_aux: bool,
    ) -> Result<(Tensor, Tensor, Option<Tensor>, Vec<Tensor>)> {
        let Some(fdr) = &self.fdr else {
            let (bx, cx, ix) = self.forward(feats)?;
            return Ok((bx, cx, ix, Vec::new()));
        };
        let cpu_eval = feats.iter().all(|x| x.device().is_cpu()) && !is_grad_enabled();
        let (box_res, cls_res) = Self::run_box_cls_levels(
            cpu_eval,
            |i| self.levels[i].box_branch.forward_box_iou_with_feat(feats[i]),
            |i| self.levels[i].cls_branch.forward(feats[i]),
        )?;
        let per_level = Self::run_levels(cpu_eval, |i| {
            let (b, _, h, w) = feats[i].dims4()?;
            let (bx0, iou0, feat_box) = &box_res[i];
            let cx0 = &cls_res[i];
            let (bx, cx, ix, aux_lv) =
                fdr.refine_level(feat_box, bx0.clone(), cx0.clone(), iou0.clone(), record_aux)?;
            let bx = Self::flatten_4d(&bx, [b, 4 * self.reg_max, h, w], "box_logits")?;
            let cx = Self::flatten_4d(&cx, [b, self.num_classes, h, w], "cls_logits")?;
            let ix = ix.map(|t| Self::flatten_4d(&t, [b, 1, h, w], "iou_logits")).transpose()?;
            let aux_flat = aux_lv
                .into_iter()
                .map(|t| Self::flatten_4d(&t, [b, 4 * self.reg_max, h, w], "aux_box_logits"))
                .collect::<Result<Vec<_>>>()?;
            Ok(((bx, ix), cx, aux_flat))
        })?;
        let mut box_outs = Vec::with_capacity(3);
        let mut cls_outs = Vec::with_capacity(3);
        let mut aux_per_step: Vec<Vec<Tensor>> =
            (0..if record_aux { fdr.loops } else { 0 }).map(|_| Vec::with_capacity(3)).collect();
        for (bi, cx, aux_lv) in per_level {
            box_outs.push(bi);
            cls_outs.push(cx);
            for (k, t) in aux_lv.into_iter().enumerate() {
                aux_per_step[k].push(t);
            }
        }
        let (box_raw, iou_raw) = self.cat_box_iou(box_outs, true)?;
        let cls_raw = Tensor::cat(&cls_outs, 2)?;
        let aux_box_raw =
            aux_per_step.into_iter().map(|parts| Ok(Tensor::cat(&parts, 2)?)).collect::<Result<Vec<_>>>()?;
        Ok((box_raw, cls_raw, iou_raw, aux_box_raw))
    }

    /// One-to-many raw outputs plus [`CrossKdFeatures`] (`box.conv0` and `cls.align` outputs at all 3 levels)
    /// with zero redundant compute.
    pub fn forward_with_cross_features(
        &self,
        feats: [&Tensor; 3],
    ) -> Result<(Tensor, Tensor, Option<Tensor>, CrossKdFeatures)> {
        let (bx, cx, ix, _, cross) = self.forward_with_cross_features_and_aux(feats, false)?;
        Ok((bx, cx, ix, cross))
    }

    /// Like [`LazyAlignHead::forward_with_cross_features`], also returning intermediate Looped-FDR
    /// `aux_box_raw` logits when `record_aux && self.fdr.is_some()`.
    pub fn forward_with_cross_features_and_aux(
        &self,
        feats: [&Tensor; 3],
        record_aux: bool,
    ) -> Result<CrossHeadAuxOutputs> {
        let cpu_eval = feats.iter().all(|x| x.device().is_cpu()) && !is_grad_enabled();
        let (box_res, cls_res) = Self::run_box_cls_levels(
            cpu_eval,
            |i| self.levels[i].box_branch.forward_with_cross_and_box_feat(feats[i]),
            |i| self.levels[i].cls_branch.forward_with_cross_feat(feats[i]),
        )?;
        let mut box_outs = Vec::with_capacity(3);
        let mut cls_outs = Vec::with_capacity(3);
        let mut box_mids = Vec::with_capacity(3);
        let mut cls_aligned = Vec::with_capacity(3);
        let n_aux = if record_aux { self.fdr.as_ref().map_or(0, |f| f.loops) } else { 0 };
        let mut aux_per_step: Vec<Vec<Tensor>> = (0..n_aux).map(|_| Vec::with_capacity(3)).collect();
        for (i, ((bx0, iou0, mid, feat_box), (cx0, aligned))) in box_res.into_iter().zip(cls_res).enumerate()
        {
            let (b, _, h, w) = feats[i].dims4()?;
            let (bx, cx, ix, aux_lv) = match &self.fdr {
                Some(fdr) => fdr.refine_level(&feat_box, bx0, cx0, iou0, record_aux)?,
                None => (bx0, cx0, iou0, Vec::new()),
            };
            box_outs.push((
                Self::flatten_4d(&bx, [b, 4 * self.reg_max, h, w], "box_logits")?,
                ix.map(|t| Self::flatten_4d(&t, [b, 1, h, w], "iou_logits")).transpose()?,
            ));
            cls_outs.push(Self::flatten_4d(&cx, [b, self.num_classes, h, w], "cls_logits")?);
            box_mids.push(mid);
            cls_aligned.push(aligned);
            for (k, t) in aux_lv.into_iter().enumerate() {
                aux_per_step[k].push(Self::flatten_4d(&t, [b, 4 * self.reg_max, h, w], "aux_box_logits")?);
            }
        }
        let (box_raw, iou_raw) = self.cat_box_iou(box_outs, true)?;
        let aux_box_raw =
            aux_per_step.into_iter().map(|parts| Ok(Tensor::cat(&parts, 2)?)).collect::<Result<Vec<_>>>()?;
        let cross = CrossKdFeatures {
            box_feats: box_mids.try_into().expect("3 box levels"),
            cls_feats: cls_aligned.try_into().expect("3 cls levels"),
        };
        Ok((box_raw, Tensor::cat(&cls_outs, 2)?, iou_raw, aux_box_raw, cross))
    }

    /// Run this head's frozen `o2m` tail (`box.conv1 -> box.out` and `cls.conv0 -> cls.out`) on a student's
    /// [`CrossKdFeatures`], returning `(box_raw [B, 4·reg_max, A], cls_raw [B, nc, A])`.
    ///
    /// Teacher weights are strictly detached (zero gradients on teacher parameters, no BN stat updates)
    /// while autograd gradients flow cleanly back into `feats.box_feats` and `feats.cls_feats`.
    pub fn forward_cross_tail(&self, feats: &CrossKdFeatures) -> Result<(Tensor, Tensor)> {
        let mut batch = None;
        for l in 0..3 {
            let bad = |msg: String| Error::Invalid(format!("LazyAlignHead::forward_cross_tail: {msg}"));
            let (bb, cb, hb, wb) = feats.box_feats[l]
                .dims4()
                .map_err(|_| bad(format!("box_feats[{l}] {:?} must be NCHW", feats.box_feats[l].dims())))?;
            let (bc, cc, hc, wc) = feats.cls_feats[l]
                .dims4()
                .map_err(|_| bad(format!("cls_feats[{l}] {:?} must be NCHW", feats.cls_feats[l].dims())))?;
            if cb != self.c_box || cc != self.c_cls {
                return Err(bad(format!(
                    "level {l} channels (box={cb}, cls={cc}) != teacher (c_box={}, c_cls={})",
                    self.c_box, self.c_cls
                )));
            }
            if (bb, hb, wb) != (bc, hc, wc) {
                return Err(bad(format!(
                    "level {l} box_feats ({bb}x{hb}x{wb}) and cls_feats ({bc}x{hc}x{wc}) spatial/batch mismatch"
                )));
            }
            if let Some(b0) = batch
                && b0 != bb
            {
                return Err(bad(format!("level {l} batch {bb} != level 0 batch {b0}")));
            }
            batch = Some(bb);
        }
        let cpu_eval =
            feats.box_feats.iter().chain(&feats.cls_feats).all(|x| x.device().is_cpu()) && !is_grad_enabled();
        let (box_outs, cls_outs) = Self::run_box_cls_levels(
            cpu_eval,
            |i| {
                let (b, _, h, w) = feats.box_feats[i].dims4()?;
                Ok(self.levels[i].box_branch.forward_tail_frozen(&feats.box_feats[i])?.reshape([
                    b,
                    4 * self.reg_max,
                    h * w,
                ])?)
            },
            |i| {
                let (b, _, h, w) = feats.cls_feats[i].dims4()?;
                Ok(self.levels[i].cls_branch.forward_tail_frozen(&feats.cls_feats[i])?.reshape([
                    b,
                    self.num_classes,
                    h * w,
                ])?)
            },
        )?;
        Ok((Tensor::cat(&box_outs, 2)?, Tensor::cat(&cls_outs, 2)?))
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
        const BOX_NAMES: [&str; 3] = ["box.p3", "box.p4", "box.p5"];
        const CLS_NAMES: [&str; 3] = ["cls.p3", "cls.p4", "cls.p5"];
        const O2O_NAMES: [&str; 3] = ["o2o.p3", "o2o.p4", "o2o.p5"];
        for (i, l) in self.levels.iter().enumerate() {
            if i < BOX_NAMES.len() {
                f(BOX_NAMES[i], &l.box_branch);
                f(CLS_NAMES[i], &l.cls_branch);
            } else {
                let name = LEVELS[i];
                f(&format!("box.{name}"), &l.box_branch);
                f(&format!("cls.{name}"), &l.cls_branch);
            }
        }
        if let Some(o2o) = &self.o2o_cls {
            for (i, ol) in o2o.iter().enumerate() {
                if i < O2O_NAMES.len() {
                    f(O2O_NAMES[i], ol);
                } else {
                    f(&format!("o2o.{}", LEVELS[i]), ol);
                }
            }
        }
        if let Some(fdr) = &self.fdr {
            f("fdr", fdr);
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
    use crate::model::v2::{FoloV2Config, FoloV2Model};
    use folo_core::testing::{GradCheck, grad_check_with};
    use folo_core::{DType, autocast, rng::Rng};

    #[test]
    fn peak_suppress_under_autocast_keeps_f32_alpha_grad_finite() {
        let mut rng = Rng::seed(42);
        let ps = PeakSuppress::new(8, 2, &mut Init::new(&mut rng));
        let logits_f16 = Tensor::rand_uniform([2, 2, 32, 32], -2.0, 2.0, &mut rng)
            .to_dtype(DType::F16)
            .unwrap()
            .detach()
            .requires_grad_();
        let feat = Tensor::rand_uniform([2, 8, 32, 32], -1.0, 1.0, &mut rng).requires_grad_();
        let out = {
            let _amp = autocast();
            ps.apply(&logits_f16, &feat).unwrap()
        };
        assert_eq!(out.dtype(), DType::F32);
        let grads = out.sum_all().unwrap().mul_scalar(65_536.0).unwrap().backward().unwrap();
        let g = grads.get(&ps.alpha_raw).unwrap();
        let vals = g.to_vec::<f32>().unwrap();
        assert!(
            g.dtype() == DType::F32
                && vals.iter().all(|v| v.is_finite())
                && vals.iter().any(|v| v.abs() > 1e5)
        );
        assert_eq!(ps.apply(&logits_f16.detach(), &feat.detach()).unwrap().dtype(), DType::F16);
    }

    #[test]
    fn cross_kd_forward_tail_grad_check_and_frozen_teacher() {
        let to_cf = |v: &[Tensor]| CrossKdFeatures {
            box_feats: [v[0].clone(), v[1].clone(), v[2].clone()],
            cls_feats: [v[3].clone(), v[4].clone(), v[5].clone()],
        };
        for do_fuse in [false, true] {
            let mut rng = Rng::seed(101 + u64::from(do_fuse));
            let mut head = LazyAlignHead::new(
                [8, 12, 16],
                [8, 16, 32],
                4,
                6,
                3,
                4,
                false,
                false,
                false,
                &mut Init::new(&mut rng),
            )
            .unwrap();
            head.eval();
            if do_fuse {
                head.fuse_().unwrap();
            }
            let inputs: Vec<Tensor> = [(4, 4), (4, 2), (4, 1), (6, 4), (6, 2), (6, 1)]
                .into_iter()
                .map(|(c, s)| Tensor::rand_uniform([1, c, s, s], -1.0, 1.0, &mut rng))
                .collect();
            let mut wr = Rng::seed(999 + u64::from(do_fuse));
            let (wb, wc) = (
                Tensor::randn([1, 16, 21], 0.0, 0.25, &mut wr),
                Tensor::randn([1, 3, 21], 0.0, 0.25, &mut wr),
            );
            grad_check_with(
                |v| {
                    let (bx, cx) = head.forward_cross_tail(&to_cf(v)).map_err(|e| {
                        folo_core::Error::InvalidArgument { op: "forward_cross_tail", msg: e.to_string() }
                    })?;
                    bx.mul(&wb)?.mean_all()?.add(&cx.mul(&wc)?.mean_all()?)
                },
                &inputs,
                &GradCheck { eps: 5e-3, atol: 2e-3, rtol: 2e-2, max_checks: 24, seed: 7 },
            )
            .unwrap();
            let leaves: Vec<Tensor> = inputs.iter().map(|t| t.detach().requires_grad_()).collect();
            let (bx, cx) = head.forward_cross_tail(&to_cf(&leaves)).unwrap();
            let grads = bx
                .square()
                .unwrap()
                .sum_all()
                .unwrap()
                .add(&cx.square().unwrap().sum_all().unwrap())
                .unwrap()
                .backward()
                .unwrap();
            assert!(
                leaves.iter().all(|l| grads
                    .get(l)
                    .unwrap()
                    .to_vec::<f32>()
                    .unwrap()
                    .iter()
                    .any(|v| v.abs() > 1e-6))
            );
            assert!(head.parameters().iter().all(|p| grads.get(p).is_none()));
        }
        let mut rng = Rng::seed(202);
        let teacher = FoloV2Model::with_rng(FoloV2Config::new("s", 4).unwrap(), &mut rng)
            .unwrap()
            .fused_eval_clone()
            .unwrap();
        let student = FoloV2Model::with_rng(FoloV2Config::new("n", 4).unwrap(), &mut rng).unwrap();
        let (out, cf) = student
            .forward_with_cross_features(&Tensor::rand_uniform([2, 3, 64, 64], 0.0, 1.0, &mut rng))
            .unwrap();
        let cross_out = teacher.forward_cross_tail(&cf, out.anchors.clone()).unwrap();
        assert_eq!(
            (cross_out.box_raw.dims(), cross_out.cls_raw.dims()),
            (out.box_raw.dims(), out.cls_raw.dims())
        );
        let grads = cross_out
            .box_raw
            .square()
            .unwrap()
            .mean_all()
            .unwrap()
            .add(&cross_out.cls_raw.square().unwrap().mean_all().unwrap())
            .unwrap()
            .backward()
            .unwrap();
        assert!(grads.get(&student.backbone.stem.conv.conv.weight).is_some());
        assert!(
            grads.get(&student.head.levels[0].box_branch.conv0.branches.as_ref().unwrap().w3x3).is_some()
        );
        assert!(grads.get(&student.head.levels[1].cls_branch.align.as_ref().unwrap().conv.weight).is_some());
        assert!(grads.get(&student.head.levels[0].box_branch.out.weight).is_none());
        assert!(grads.get(&student.head.levels[0].cls_branch.out.weight).is_none());
        assert!(teacher.parameters().iter().all(|p| grads.get(p).is_none()));
        let m_teacher = FoloV2Model::with_rng(FoloV2Config::new("m", 4).unwrap(), &mut rng)
            .unwrap()
            .fused_eval_clone()
            .unwrap();
        assert!(m_teacher.forward_cross_tail(&cf, out.anchors).is_err());
    }
}
