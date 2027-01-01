//! Per-level detection branches for [`super::LazyAlignHead`]:
//! - [`BoxBranchV2`]: compact aligned box regression branch (`2 × WS-QARepConv3x3 + 1×1 out`) with opt-in `iou_out`.
//! - [`ClsBranchV2`]: depthwise-free dense classification branch (`[1×1 align] + WS-QARepConv3x3 + 1×1 out`).
//! - [`PeakSuppress`] and [`O2oClsLevel`]: NMS-free one-to-one spatial competition gate.
//! - [`HeadLevelV2`] and [`CrossKdFeatures`]: per-level container and zero-adapter CrossKD feature bundle.

use folo_core::{Conv2dParams, DType, Tensor, is_grad_enabled, with_no_grad};
use folo_nn::{Activation, Conv2d, Conv2dConfig, ConvBnAct, Error, Forward, Module, Result, TensorKind};

use crate::model::blocks::{Fuse, Init, impl_fuse, impl_module_children};
use crate::model::init::LayerInit;

use super::super::blocks::WsQARepConv3x3;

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
        Self::build(c_in, c_box, reg_max, iou_head, &mut init_ctx.layers())
    }

    fn build(c_in: usize, c_box: usize, reg_max: usize, iou_head: bool, init_ctx: &mut LayerInit) -> Self {
        let conv0 = WsQARepConv3x3::build(c_in, c_box, init_ctx);
        let conv1 = WsQARepConv3x3::build(c_box, c_box, init_ctx);
        let out = init_ctx.conv2d(Conv2dConfig::new(c_box, 4 * reg_max, 1));
        let iou_out = iou_head.then(|| init_ctx.conv2d(Conv2dConfig::new(c_box, 1, 1)));
        BoxBranchV2 { conv0, conv1, out, iou_out }
    }

    /// Forward returning `(box_logits [B, 4·reg_max, H, W], iou_logit Option<[B, 1, H, W]>)`.
    pub fn forward_box_iou(&self, x: &Tensor) -> Result<(Tensor, Option<Tensor>)> {
        let (box_raw, iou_raw, _) = self.forward_box_iou_with_feat(x)?;
        Ok((box_raw, iou_raw))
    }

    /// Forward returning `(box_logits [B, 4·reg_max, H, W], iou_logit Option<[B, 1, H, W]>, feat [B, c_box, H, W])`
    /// where `feat` is the post-`conv1` tensor consumed by [`super::super::fdr::LoopedFdrHead`].
    pub fn forward_box_iou_with_feat(&self, x: &Tensor) -> Result<(Tensor, Option<Tensor>, Tensor)> {
        let (box_raw, iou_raw, _, feat) = self.forward_with_cross_and_box_feat(x)?;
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
        conv2d_frozen(&self.out, &rep_conv_frozen(&self.conv1, mid)?, Activation::Identity)
    }

    /// Forward returning `(box_logits [B, 4·reg_max, H, W], feat [B, c_box, H, W])` without computing `iou_out`.
    pub(crate) fn forward_box_only_with_feat(&self, x: &Tensor) -> Result<(Tensor, Tensor)> {
        let feat = self.conv1.forward(&self.conv0.forward(x)?)?;
        Ok((self.out.forward(&feat)?, feat))
    }

    /// Forward returning only `box_logits [B, 4·reg_max, H, W]` without computing `iou_out`.
    pub fn forward_box_only(&self, x: &Tensor) -> Result<Tensor> {
        Ok(self.forward_box_only_with_feat(x)?.0)
    }
}

impl_module_children!(BoxBranchV2 => conv0, conv1, out, (opt "iou_out": iou_out));
impl_fuse!(BoxBranchV2 => conv0, conv1);

impl Forward for BoxBranchV2 {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        self.forward_box_only(x)
    }
}

/// Classification branch in one of two forms: dense (`[1×1 align] + WS-QARepConv3x3 + 1×1 out`), or `light`, V1's
/// depthwise-separable branch (`DW3×3, 1×1, DW3×3, 1×1 + 1×1 out`, [`crate::model::ClsBranch`]) with `light_cls`.
///
/// Tensor names: dense: optional `align.*`, `conv0.*`; light: `dw0.*`, `pw0.*`, `dw1.*`, `pw1.*`; `out.{weight, bias}`.
pub struct ClsBranchV2 {
    /// Dense form: optional `Conv(C_L → c_cls, 1×1)` (omitted when `C_L == c_cls`, e.g. P3 on `folo2-n`).
    pub align: Option<ConvBnAct>,
    /// Dense form: `WS-QARepConv3x3(c_cls → c_cls)`.
    pub conv0: Option<WsQARepConv3x3>,
    /// Light form: `DWConv(C_L, 3)`, `Conv(C_L → c_cls, 1×1)`, `DWConv(c_cls, 3)`, `Conv(c_cls → c_cls, 1×1)`.
    pub light: Option<[ConvBnAct; 4]>,
    /// `Conv2d(c_cls → nc, 1×1)` with bias.
    pub out: Conv2d,
}

impl ClsBranchV2 {
    /// Build a dense v2 classification branch for level input width `c_in`.
    pub fn new(c_in: usize, c_cls: usize, num_classes: usize, init_ctx: &mut Init) -> Self {
        Self::build(c_in, c_cls, num_classes, false, &mut init_ctx.layers())
    }

    fn build(c_in: usize, c_cls: usize, num_classes: usize, light: bool, init_ctx: &mut LayerInit) -> Self {
        let (align, conv0, light) = if light {
            let dw0 = init_ctx.conv_with(c_in, c_in, 3, 1, c_in, Activation::Silu);
            let pw0 = init_ctx.conv(c_in, c_cls, 1, 1);
            let dw1 = init_ctx.conv_with(c_cls, c_cls, 3, 1, c_cls, Activation::Silu);
            let pw1 = init_ctx.conv(c_cls, c_cls, 1, 1);
            (None, None, Some([dw0, pw0, dw1, pw1]))
        } else {
            let align = (c_in != c_cls).then(|| init_ctx.conv(c_in, c_cls, 1, 1));
            (align, Some(WsQARepConv3x3::build(c_cls, c_cls, init_ctx)), None)
        };
        let out = init_ctx.conv2d(Conv2dConfig::new(c_cls, num_classes, 1));
        ClsBranchV2 { align, conv0, light, out }
    }

    fn dense_conv(&self) -> Result<&WsQARepConv3x3> {
        self.conv0.as_ref().ok_or_else(|| Error::Invalid("ClsBranchV2 is neither dense nor light".into()))
    }

    /// Forward returning `(cls_logits [B, nc, H, W], pre_out_feat [B, c_cls, H, W])`.
    pub fn forward_with_feat(&self, x: &Tensor) -> Result<(Tensor, Tensor)> {
        let (logits, _, feat) = self.forward_with_cross_and_cls_feat(x)?;
        Ok((logits, feat))
    }

    /// Forward returning `(cls_logits [B, nc, H, W], cross_feat [B, c_cls, H, W], feat_cls [B, c_cls, H, W])`,
    /// where `cross_feat` is post-`align` (for CrossKD) and `feat_cls` is post-`conv0` (for `fdr_cls_ctx`). In the
    /// light form they are post-`pw0` and post-`pw1`.
    pub fn forward_with_cross_and_cls_feat(&self, x: &Tensor) -> Result<(Tensor, Tensor, Tensor)> {
        if let Some([dw0, pw0, dw1, pw1]) = &self.light {
            let mid = pw0.forward(&dw0.forward(x)?)?;
            let feat = pw1.forward(&dw1.forward(&mid)?)?;
            return Ok((self.out.forward(&feat)?, mid, feat));
        }
        let aligned = match &self.align {
            Some(a) => a.forward(x)?,
            None => x.clone(),
        };
        let feat = self.dense_conv()?.forward(&aligned)?;
        Ok((self.out.forward(&feat)?, aligned, feat))
    }

    /// Forward returning `(cls_logits [B, nc, H, W], cross_feat [B, c_cls, H, W])` where `cross_feat` is
    /// the post-`align` tensor (or `x` directly when `align` is `None`) for zero-adapter CrossKD.
    pub fn forward_with_cross_feat(&self, x: &Tensor) -> Result<(Tensor, Tensor)> {
        let (logits, aligned, _) = self.forward_with_cross_and_cls_feat(x)?;
        Ok((logits, aligned))
    }

    /// Run `conv0 -> out` on a post-`align` CrossKD feature map `[B, c_cls, H, W]` with this branch's
    /// weights strictly frozen (detached, zero parameter gradients, no BN stat updates) while preserving
    /// autograd gradients back into `aligned`.
    pub fn forward_tail_frozen(&self, aligned: &Tensor) -> Result<Tensor> {
        if self.light.is_some() {
            return Err(Error::Invalid("a teacher with `light_cls` can't be used for CrossKD".into()));
        }
        conv2d_frozen(&self.out, &rep_conv_frozen(self.dense_conv()?, aligned)?, Activation::Identity)
    }
}

impl Module for ClsBranchV2 {
    fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
        self.align.iter().for_each(|m| f("align", m));
        self.conv0.iter().for_each(|m| f("conv0", m));
        for (name, m) in ["dw0", "pw0", "dw1", "pw1"].into_iter().zip(self.light.iter().flatten()) {
            f(name, m);
        }
        f("out", &self.out);
    }
}

impl Fuse for ClsBranchV2 {
    fn fuse_(&mut self) -> Result<()> {
        self.align.fuse_()?;
        self.conv0.fuse_()?;
        self.light.iter_mut().flatten().try_for_each(Fuse::fuse_)
    }
}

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
        Self::build(c_cls, num_classes, &mut init_ctx.layers())
    }

    fn build(c_cls: usize, num_classes: usize, init_ctx: &mut LayerInit) -> Self {
        let gate = init_ctx.conv2d(Conv2dConfig::new(c_cls, 1, 1));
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
    pub(super) fn new(
        c_in: usize,
        c_cls: usize,
        num_classes: usize,
        light: bool,
        init_ctx: &mut LayerInit,
    ) -> Self {
        O2oClsLevel {
            cls_branch: ClsBranchV2::build(c_in, c_cls, num_classes, light, init_ctx),
            suppress: PeakSuppress::build(c_cls, num_classes, init_ctx),
        }
    }

    pub(in crate::model::v2) fn forward_o2o_cls_with_feat(&self, x: &Tensor) -> Result<(Tensor, Tensor)> {
        let (logits, feat) = self.cls_branch.forward_with_feat(x)?;
        let suppressed = self.suppress.apply(&logits, &feat)?;
        Ok((suppressed, feat))
    }

    pub(super) fn forward_o2o_cls(&self, x: &Tensor) -> Result<Tensor> {
        Ok(self.forward_o2o_cls_with_feat(x)?.0)
    }
}

impl_module_children!(O2oClsLevel => ("cls": cls_branch), suppress);
impl_fuse!(O2oClsLevel => cls_branch);

/// One level of [`super::LazyAlignHead`].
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
    pub(super) fn new(
        c_in: usize,
        stride: u32,
        c_box: usize,
        c_cls: usize,
        nc: usize,
        reg_max: usize,
        iou_head: bool,
        light: bool,
        init_ctx: &mut LayerInit,
    ) -> Self {
        HeadLevelV2 {
            box_branch: BoxBranchV2::build(c_in, c_box, reg_max, iou_head, init_ctx),
            cls_branch: ClsBranchV2::build(c_in, c_cls, nc, light, init_ctx),
            stride,
        }
    }
}
