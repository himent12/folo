//! The task-aligned assigner (docs/MODEL.md §7.3) and the detection loss (§7.4) on folo-core GPU tensors, so a
//! training step never downloads the head outputs.
//!
//! [`assign`] runs the assigner kernels of [`crate::kernels::detect`] on the raw head outputs; [`detection_loss`]
//! adds the fused classification (BCE) and box (CIoU + DFL) terms and returns the total as a folo-core custom op
//! whose backward is two more kernels, plus a small `stats` tensor (the reported items, the positive count and
//! the target score sum). Nothing here waits for the GPU: the caller reads `stats` once (the loss's only
//! readback).
//!
//! The math follows folo-vision's host implementation step by step (`folo_vision::assign` and
//! `folo_vision::loss`), with the transcendental functions written out in plain arithmetic (see
//! `shaders/detect_common.wgsl`), so decisions agree with the CPU and values agree to float rounding.
//! Differences: the positives are listed per gt slot (`[B, G, K]`), not per anchor, and the sums run in a
//! different (but fixed) order.

use std::sync::Arc;

use folo_core::{DType, Device, Error, Result, Tensor, no_grad};

use crate::backend::{BACKEND_NAME, context_for, dense_buffer, tensor_from_buffer};
use crate::context::GpuContext;
use crate::kernels::detect::{self as k, DetectDesc};
use crate::pool::GpuBuffer;

pub use crate::kernels::detect::{CANDIDATE_RECORD_WORDS, MAX_REG_MAX, MAX_TOPK, candidate_region_words};

/// Assigner settings (folo-vision's `TalConfig`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TalSettings {
    /// Candidates kept per gt (at most [`MAX_TOPK`]).
    pub topk: usize,
    /// Positives each gt keeps after conflict resolution (its highest-metric ones; folo-vision's
    /// `TalConfig::topk2`); `None` keeps them all.
    pub topk2: Option<usize>,
    /// Exponent of the score in the alignment metric.
    pub alpha: f32,
    /// Exponent of the IoU in the alignment metric.
    pub beta: f32,
    /// Inside-box margin and normaliser epsilon.
    pub eps: f32,
    /// Candidate boxes widen sides shorter than this (pixels).
    pub min_box_size: f32,
    /// Epsilon-free TAL target normalization.
    pub eps_free: bool,
    /// Scale-adaptive NWD blending weight in TAL (`0.0` = legacy CIoU).
    pub nwd_weight: f32,
}

/// Which classification loss [`detection_loss`] uses.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ClsLossKind {
    /// Standard BCE-with-logits (or MAL when `mal_gamma > 0`, default).
    #[default]
    Bce,
    /// Varifocal Loss (`VFL`).
    Vfl,
    /// Quality Focal Loss (`QFL`).
    Qfl,
}

/// Which box regression geometry loss [`detection_loss`] uses.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BoxLossKind {
    /// Complete IoU (default).
    #[default]
    Ciou,
    /// Rational-Focal Edge-Decoupled IoU (`R-PIoU`).
    Rpiou,
    /// Scale-normalized Algebraic Edge IoU (`S-AEIoU`).
    Saeiou,
}

/// Loss settings (folo-vision's `LossConfig`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LossSettings {
    /// DFL bins per side.
    pub reg_max: usize,
    /// Weights of the box, classification and DFL terms.
    pub gains: [f32; 3],
    /// Assigner settings.
    pub tal: TalSettings,
    /// Matchability-Aware Loss exponent on background (`0.0` = plain BCE).
    pub mal_gamma: f32,
    /// Classification loss family (`Bce`, `Vfl`, or `Qfl`).
    pub cls_loss: ClsLossKind,
    /// Negative weight `α > 0` for `Vfl`.
    pub vfl_alpha: f32,
    /// Negative focal exponent `γ >= 0` for `Vfl`.
    pub vfl_gamma: f32,
    /// Focal exponent `β` (`0` or `>= 1`) for `Qfl`.
    pub qfl_beta: f32,
    /// Scale-adaptive NWD blending weight in box loss (`0.0` = pure CIoU).
    pub nwd_weight: f32,
    /// Box regression geometry loss (`Ciou`, `Rpiou`, or `Saeiou`).
    pub box_loss: BoxLossKind,
    /// High-IoU focusing slope `β` in `[0, 1]` for `Rpiou` / `Saeiou`.
    pub rpiou_beta: f32,
    /// Edge-penalty sharpness `κ > 0` for `Rpiou` / `Saeiou`.
    pub rpiou_kappa: f32,
    /// Grid-unit GT-size floor `δ₀ > 0` for `Rpiou` / `Saeiou`.
    pub rpiou_delta: f32,
    /// Weight `λ_ot >= 0` of the 1D optimal-transport cumulative tail-barrier DFL term.
    pub dfl_ot_weight: f32,
    /// Weight `λ_crps >= 0` of the closed-form 1D excess CRPS DFL term.
    pub dfl_crps_weight: f32,
}

/// The anchors: points in grid units and the stride of each.
#[derive(Clone, Copy, Debug)]
pub struct AnchorTable<'a> {
    /// `(x, y)` in grid units.
    pub points: &'a [[f32; 2]],
    /// Stride of each anchor (pixels).
    pub strides: &'a [f32],
}

/// The ground truth of one image: `xyxy` boxes in input pixels and their classes.
#[derive(Clone, Copy, Debug)]
pub struct ImageGt<'a> {
    /// Boxes.
    pub boxes: &'a [[f32; 4]],
    /// Class of each box.
    pub labels: &'a [u32],
}

/// The assigner's result on the device.
pub struct Assignment {
    /// Sizes.
    pub desc: DetectDesc,
    /// `[B, G, K, 3]` u32: per gt slot its top-k `(anchor or u32::MAX, m bits, u bits)`.
    pub picks: Tensor,
    /// `[B, G, K, 2]` u32: `(t bits or 0, 1 if the pick is a final positive)`.
    pub slots: Tensor,
    /// `[2, B, A]` u32: per anchor `label + 1` (0 = background), then `t` bits.
    pub dense: Tensor,
    pub(crate) meta: Tensor,
    misc: Tensor,
}

/// What [`detection_loss`] returns.
pub struct DeviceLoss {
    /// `B · (box + cls + dfl)`, rank 0, differentiable with respect to both head outputs. NaN if a head value
    /// was not finite.
    pub total: Tensor,
    /// `[12]` f32: total, box, cls, dfl (the reported items), positives, Σ t, non-finite flag, then the backward
    /// scales (see `shaders/det_combine.wgsl`). A copy: the backward reads its own, private buffers, which the
    /// caller cannot reach (use [`assign`] to inspect an assignment).
    pub stats: Tensor,
}

/// Whether `device` is served by a folo-gpu context (so [`assign`] and [`detection_loss`] can run there).
pub fn supported(device: Device) -> bool {
    context_for(device).is_some()
}

fn err(msg: impl Into<String>) -> Error {
    Error::InvalidArgument { op: "folo_gpu::detect", msg: msg.into() }
}

pub(crate) fn gpu(e: crate::GpuError) -> Error {
    Error::Backend { backend: BACKEND_NAME, msg: e.to_string() }
}

/// A tensor with its elements dense from byte 0 and its buffer.
pub(crate) type DenseInput = (Tensor, wgpu::Buffer);

/// A tensor with its elements dense from byte 0 (a copy when needed) and its buffer.
pub(crate) fn dense(t: &Tensor) -> Result<DenseInput> {
    let t = t.detach();
    let t = if dense_buffer(&t).is_some() {
        t
    } else {
        let _g = no_grad();
        let c = Tensor::zeros_with(t.shape(), t.dtype(), t.device())?;
        c.copy_from(&t)?;
        c
    };
    let b = dense_buffer(&t).ok_or_else(|| err("tensor is not on a folo-gpu device"))?;
    Ok((t, b))
}

pub(crate) struct Buffers {
    pub(crate) ctx: GpuContext,
    pub(crate) device: Device,
}

impl Buffers {
    pub(crate) fn alloc(&self, dtype: DType, shape: &[usize], zero: bool) -> Result<(Tensor, wgpu::Buffer)> {
        let n: usize = shape.iter().product();
        let bytes = (n * dtype.size_in_bytes()).max(4) as u64;
        let buf: GpuBuffer = self.ctx.alloc(bytes).map_err(gpu)?;
        if zero {
            self.ctx.clear(buf.raw(), bytes);
        }
        let raw = buf.raw().clone();
        Ok((tensor_from_buffer(self.device, dtype, shape, buf)?, raw))
    }
}

fn check(
    box_raw: &Tensor,
    cls_raw: &Tensor,
    anchors: &AnchorTable<'_>,
    gts: &[ImageGt<'_>],
    reg_max: usize,
    tal: &TalSettings,
) -> Result<DetectDesc> {
    for t in [box_raw, cls_raw] {
        if t.dtype() != DType::F32 {
            return Err(Error::DTypeMismatch {
                op: "folo_gpu::detect",
                expected: DType::F32,
                got: t.dtype(),
            });
        }
    }
    if box_raw.device() != cls_raw.device() {
        return Err(Error::DeviceMismatch {
            op: "folo_gpu::detect",
            lhs: box_raw.device(),
            rhs: cls_raw.device(),
        });
    }
    let ((b, ch, a), (b2, nc, a2)) = match (box_raw.dims3(), cls_raw.dims3()) {
        (Ok(x), Ok(y)) => (x, y),
        _ => return Err(err("box_raw and cls_raw must be rank 3")),
    };
    if ch != 4 * reg_max || b2 != b || a2 != a || nc == 0 || a == 0 {
        return Err(err(format!(
            "box_raw {:?} / cls_raw {:?} must be [B, {}, A] and [B, nc >= 1, A]",
            box_raw.dims(),
            cls_raw.dims(),
            4 * reg_max
        )));
    }
    if anchors.points.len() != a || anchors.strides.len() != a {
        return Err(err(format!(
            "{} anchor points / {} strides for A = {a}",
            anchors.points.len(),
            anchors.strides.len()
        )));
    }
    if gts.len() != b {
        return Err(err(format!("{} gt images for a batch of {b}", gts.len())));
    }
    for (i, g) in gts.iter().enumerate() {
        if g.boxes.len() != g.labels.len() {
            return Err(err(format!("image {i}: {} boxes but {} labels", g.boxes.len(), g.labels.len())));
        }
        if let Some(&l) = g.labels.iter().find(|&&l| l as usize >= nc) {
            return Err(err(format!("image {i}: class {l} >= nc {nc}")));
        }
    }
    if tal.topk == 0 || tal.topk > MAX_TOPK {
        return Err(err(format!("topk {} must be in 1..={MAX_TOPK}", tal.topk)));
    }
    if tal.topk2 == Some(0) {
        return Err(err("topk2 must be at least 1"));
    }
    if !(tal.nwd_weight.is_finite() && (0.0..=1.0).contains(&tal.nwd_weight)) {
        return Err(err(format!("tal.nwd_weight {} must be finite and in [0, 1]", tal.nwd_weight)));
    }
    Ok(DetectDesc {
        b,
        a,
        nc,
        g: gts.iter().map(|g| g.boxes.len()).max().unwrap_or(0),
        k: tal.topk,
        // A second filter at least as wide as the first keeps everything.
        k2: tal.topk2.filter(|&k2| k2 < tal.topk).unwrap_or(0),
        reg_max,
        alpha: tal.alpha,
        beta: tal.beta,
        eps: tal.eps,
        min_box_size: tal.min_box_size,
        eps_free: tal.eps_free,
        tal_nwd_weight: tal.nwd_weight,
        mal_gamma: 0.0,
        cls_loss_kind: 0,
        cls_param0: 1.0,
        cls_param1: 1.0,
        box_nwd_weight: 0.0,
        box_loss_kind: 0,
        rpiou_beta: 0.5,
        rpiou_kappa: 2.0,
        rpiou_delta: 0.5,
        dfl_ot_weight: 0.0,
        dfl_crps_weight: 0.0,
        box_gain: 0.0,
        dfl_gain: 0.0,
    })
}

/// The per-step GT tail of `meta` (after the cached `3 * A` anchor words): boxes, labels and counts.
fn gt_tail_words(d: &DetectDesc, gts: &[ImageGt<'_>]) -> Vec<u32> {
    let base = d.gt_box_offset();
    let mut tail = vec![0u32; d.meta_words() - base];
    let label_off = d.gt_label_offset() - base;
    let count_off = d.gt_count_offset() - base;
    for (i, g) in gts.iter().enumerate() {
        for (j, (bx, &l)) in g.boxes.iter().zip(g.labels).enumerate() {
            let slot = i * d.g + j;
            for (c, v) in bx.iter().enumerate() {
                tail[4 * slot + c] = v.to_bits();
            }
            tail[label_off + slot] = l;
        }
        tail[count_off + i] = g.boxes.len() as u32;
    }
    tail
}

fn assign_impl(
    box_raw: &Tensor,
    cls_raw: &Tensor,
    anchors: &AnchorTable<'_>,
    gts: &[ImageGt<'_>],
    reg_max: usize,
    tal: &TalSettings,
) -> Result<(Buffers, Assignment, DenseInput, DenseInput)> {
    let d = check(box_raw, cls_raw, anchors, gts, reg_max, tal)?;
    d.validate().map_err(gpu)?;
    let device = box_raw.device();
    let ctx = context_for(device).ok_or_else(|| err(format!("{device} is not a folo-gpu device")))?;
    let bufs = Buffers { ctx, device };
    let (bt, box_buf) = dense(box_raw)?;
    let (ct, cls_buf) = dense(cls_raw)?;
    let anchor_bytes = (d.gt_box_offset() * 4) as u64;
    let total_words = d.meta_words();
    let anchor_buf = bufs.ctx.cached_anchors(anchors.points, anchors.strides).map_err(gpu)?;
    let gt_tail = gt_tail_words(&d, gts);
    let meta_buf = bufs.ctx.alloc((total_words * 4).max(4) as u64).map_err(gpu)?;
    if !gt_tail.is_empty() {
        bufs.ctx.write(&meta_buf, anchor_bytes, bytemuck::cast_slice(&gt_tail)).map_err(gpu)?;
    }
    bufs.ctx.copy(&anchor_buf, 0, meta_buf.raw(), 0, anchor_bytes);
    let meta_raw = meta_buf.raw().clone();
    let meta = tensor_from_buffer(device, DType::U32, [total_words], meta_buf)?;
    let (_pd, pd) = bufs.alloc(DType::F32, &[d.b, d.a, 4], false)?;
    let (picks, pick) = bufs.alloc(DType::U32, &[d.b, d.g, d.k, 3], false)?;
    let (_own, own) = bufs.alloc(DType::U32, &[2, d.b, d.a], true)?;
    let (slots, slot) = bufs.alloc(DType::U32, &[d.b, d.g, d.k, 2], false)?;
    let (dense_t, dense_b) = bufs.alloc(DType::U32, &[2, d.b, d.a], true)?;
    let (misc, misc_b) = bufs.alloc(DType::U32, &[4], true)?;
    k::assign(&bufs.ctx, &d, &box_buf, &cls_buf, &meta_raw, &pd, &pick, &own, &slot, &dense_b, &misc_b)
        .map_err(gpu)?;
    let asg = Assignment { desc: d, picks, slots, dense: dense_t, meta, misc };
    Ok((bufs, asg, (bt, box_buf), (ct, cls_buf)))
}

/// Run the task-aligned assigner on the raw head outputs (`box_raw [B, 4·reg_max, A]`, `cls_raw [B, nc, A]`,
/// both on a folo-gpu device), the anchors and each image's ground truth. Errors on shape mismatches, a label
/// `>= nc`, or `topk` outside `1..=MAX_TOPK`.
pub fn assign(
    box_raw: &Tensor,
    cls_raw: &Tensor,
    anchors: &AnchorTable<'_>,
    gts: &[ImageGt<'_>],
    reg_max: usize,
    tal: &TalSettings,
) -> Result<Assignment> {
    Ok(assign_impl(box_raw, cls_raw, anchors, gts, reg_max, tal)?.1)
}

/// Everything the backward reads, kept alive by the custom op.
struct Saved {
    ctx: GpuContext,
    device: Device,
    desc: DetectDesc,
    box_raw: Tensor,
    cls_raw: Tensor,
    meta: Tensor,
    picks: Tensor,
    slots: Tensor,
    dense: Tensor,
    stats: Tensor,
}

impl Saved {
    fn backward(&self, g: &Tensor) -> Result<Vec<Option<Tensor>>> {
        let d = &self.desc;
        if g.device() != self.device {
            return Err(Error::DeviceMismatch { op: "folo_gpu::detect", lhs: self.device, rhs: g.device() });
        }
        // The kernels read the upstream gradient as f32 (a seed may be f16).
        let g = if g.dtype() == DType::F32 { g.clone() } else { g.to_dtype(DType::F32)? };
        let (_g, gbuf) = dense(&g)?;
        let buf = |t: &Tensor| dense_buffer(t).ok_or_else(|| err("saved tensor is not dense"));
        let bufs = Buffers { ctx: self.ctx.clone(), device: self.device };
        let (dbox, dbox_b) = bufs.alloc(DType::F32, &[d.b, 4 * d.reg_max, d.a], true)?;
        k::box_terms(
            &self.ctx,
            d,
            true,
            &buf(&self.box_raw)?,
            &buf(&self.meta)?,
            &buf(&self.picks)?,
            &buf(&self.slots)?,
            &dbox_b,
            &buf(&self.stats)?,
            &gbuf,
        )
        .map_err(gpu)?;
        let (dcls, dcls_b) = bufs.alloc(DType::F32, &[d.b, d.nc, d.a], false)?;
        k::bce_backward(
            &self.ctx,
            d,
            &buf(&self.cls_raw)?,
            &buf(&self.dense)?,
            &buf(&self.stats)?,
            &gbuf,
            &dcls_b,
        )
        .map_err(gpu)?;
        // No gradient for the saved assignment buffers (inputs only so autograd checks their storage versions).
        Ok(vec![Some(dbox), Some(dcls), None, None, None, None])
    }
}

/// The detection loss of docs/MODEL.md §7 on the device: [`assign`], then the classification, box and DFL terms
/// and their weighted, batch-scaled total. See [`DeviceLoss`]; read `stats` for the values.
pub fn detection_loss(
    box_raw: &Tensor,
    cls_raw: &Tensor,
    anchors: &AnchorTable<'_>,
    gts: &[ImageGt<'_>],
    s: &LossSettings,
) -> Result<DeviceLoss> {
    Ok(detection_loss_with_assignment(box_raw, cls_raw, anchors, gts, s)?.0)
}

/// [`detection_loss`], also returning the device [`Assignment`] so distillation (`bckd_gamma`, `gt_verify`)
/// can reuse it without running the assigner twice.
pub fn detection_loss_with_assignment(
    box_raw: &Tensor,
    cls_raw: &Tensor,
    anchors: &AnchorTable<'_>,
    gts: &[ImageGt<'_>],
    s: &LossSettings,
) -> Result<(DeviceLoss, Assignment)> {
    if !(s.mal_gamma.is_finite() && (0.0..=5.0).contains(&s.mal_gamma)) {
        return Err(err(format!("mal_gamma {} must be finite and in [0, 5]", s.mal_gamma)));
    }
    if !(s.nwd_weight.is_finite() && (0.0..=1.0).contains(&s.nwd_weight)) {
        return Err(err(format!("nwd_weight {} must be finite and in [0, 1]", s.nwd_weight)));
    }
    if !(s.rpiou_beta.is_finite() && (0.0..=1.0).contains(&s.rpiou_beta)) {
        return Err(err(format!("rpiou_beta {} must be finite and in [0, 1]", s.rpiou_beta)));
    }
    if !(s.rpiou_kappa.is_finite() && s.rpiou_kappa > 0.0) {
        return Err(err(format!("rpiou_kappa {} must be finite and > 0", s.rpiou_kappa)));
    }
    if !(s.rpiou_delta.is_finite() && s.rpiou_delta > 0.0) {
        return Err(err(format!("rpiou_delta {} must be finite and > 0", s.rpiou_delta)));
    }
    if !(s.dfl_ot_weight.is_finite() && s.dfl_ot_weight >= 0.0) {
        return Err(err(format!("dfl_ot_weight {} must be finite and >= 0", s.dfl_ot_weight)));
    }
    if !(s.dfl_crps_weight.is_finite() && s.dfl_crps_weight >= 0.0) {
        return Err(err(format!("dfl_crps_weight {} must be finite and >= 0", s.dfl_crps_weight)));
    }
    if !(s.vfl_alpha.is_finite() && s.vfl_alpha > 0.0) {
        return Err(err(format!("vfl_alpha {} must be finite and > 0", s.vfl_alpha)));
    }
    if !(s.vfl_gamma.is_finite() && s.vfl_gamma >= 0.0) {
        return Err(err(format!("vfl_gamma {} must be finite and >= 0", s.vfl_gamma)));
    }
    if !(s.qfl_beta.is_finite() && (s.qfl_beta == 0.0 || s.qfl_beta >= 1.0)) {
        return Err(err(format!("qfl_beta {} must be finite and 0 or >= 1", s.qfl_beta)));
    }
    if s.cls_loss != ClsLossKind::Bce && s.mal_gamma != 0.0 {
        return Err(err(format!(
            "mal_gamma {} applies only to ClsLossKind::Bce, got {:?}",
            s.mal_gamma, s.cls_loss
        )));
    }
    let (bufs, asg, (box_t, box_buf), (cls_t, cls_buf)) =
        assign_impl(box_raw, cls_raw, anchors, gts, s.reg_max, &s.tal)?;
    let mut d = asg.desc;
    d.mal_gamma = s.mal_gamma;
    let (cls_kind, cls_p0, cls_p1) = match s.cls_loss {
        ClsLossKind::Bce => (0u32, 0.0, 0.0),
        ClsLossKind::Vfl => (1u32, s.vfl_alpha, s.vfl_gamma),
        ClsLossKind::Qfl => (2u32, s.qfl_beta, 0.0),
    };
    d.cls_loss_kind = cls_kind;
    d.cls_param0 = cls_p0;
    d.cls_param1 = cls_p1;
    d.box_nwd_weight = s.nwd_weight;
    d.box_loss_kind = match s.box_loss {
        BoxLossKind::Ciou => 0,
        BoxLossKind::Rpiou => 1,
        BoxLossKind::Saeiou => 2,
    };
    d.rpiou_beta = s.rpiou_beta;
    d.rpiou_kappa = s.rpiou_kappa;
    d.rpiou_delta = s.rpiou_delta;
    d.dfl_ot_weight = s.dfl_ot_weight;
    d.dfl_crps_weight = s.dfl_crps_weight;
    d.box_gain = s.gains[0];
    d.dfl_gain = s.gains[2];
    let ctx = &bufs.ctx;
    let raw = |t: &Tensor| dense_buffer(t).ok_or_else(|| err("assignment tensor is not dense"));
    let (dense_b, misc_b, slot_b, pick_b, meta_b) =
        (raw(&asg.dense)?, raw(&asg.misc)?, raw(&asg.slots)?, raw(&asg.picks)?, raw(&asg.meta)?);
    let (_part, part) = bufs.alloc(DType::F32, &[d.bce_partials()], false)?;
    k::bce_forward(ctx, &d, &cls_buf, &dense_b, &part, &misc_b).map_err(gpu)?;
    let (_terms, terms) = bufs.alloc(DType::F32, &[d.slots(), 5], false)?;
    let dummy = ctx.dummy().clone();
    k::box_terms(ctx, &d, false, &box_buf, &meta_b, &pick_b, &slot_b, &terms, &dummy, &dummy).map_err(gpu)?;
    let (stats, stats_b) = bufs.alloc(DType::F32, &[12], false)?;
    let (total, total_b) = bufs.alloc(DType::F32, &[], false)?;
    k::combine(ctx, &d, s.gains, &part, &terms, &slot_b, &misc_b, &stats_b, &total_b).map_err(gpu)?;
    let saved = Arc::new(Saved {
        ctx: ctx.clone(),
        device: bufs.device,
        desc: d,
        box_raw: box_t,
        cls_raw: cls_t,
        meta: asg.meta.clone(),
        picks: asg.picks.clone(),
        slots: asg.slots.clone(),
        dense: asg.dense.clone(),
        stats: stats.clone(),
    });
    // Pass the publicly returned assignment tensors as no-grad inputs so autograd checks their storage versions
    // and refuses backward if a caller mutates them in place after forward.
    let total = Tensor::custom_op(
        "detection_loss_gpu",
        &[box_raw, cls_raw, &asg.meta, &asg.picks, &asg.slots, &asg.dense],
        total,
        move |g| saved.backward(g),
    )?;
    // The caller gets a copy of the stats, so nothing it does to them can change the backward.
    let (public, public_b) = bufs.alloc(DType::F32, &[12], false)?;
    ctx.copy(&stats_b, 0, &public_b, 0, 48);
    Ok((DeviceLoss { total, stats: public }, asg))
}

/// The multi-label candidates of a decoded head (validation's NMS input) on the device, so only they are
/// downloaded: `decoded` is f32 `[B, 4 + nc, A]` (`x1, y1, x2, y2`, then the class scores, channel-major) on a
/// folo-gpu device; the result is u32 `[B, 1 + 3 · cap]` ([`crate::kernels::detect::multi_label_candidates`]:
/// per image the count of `(anchor, class)` pairs with a score `> conf`, then up to `cap` records `(anchor, class,
/// score bits)` in any order). Nothing waits for the GPU.
pub fn multi_label_candidates(decoded: &Tensor, conf: f32, cap: usize) -> Result<Tensor> {
    let [b, rows, a] = *decoded.dims() else {
        return Err(err(format!("candidates: decoded must be [B, 4 + nc, A], got {:?}", decoded.dims())));
    };
    if rows <= 4 || decoded.dtype() != DType::F32 {
        return Err(err(format!("candidates: decoded must be f32 [B, 4 + nc, A], got {:?}", decoded.dims())));
    }
    let device = decoded.device();
    let ctx = context_for(device).ok_or_else(|| err(format!("{device} is not a folo-gpu device")))?;
    let bufs = Buffers { ctx, device };
    let (_keep, dec) = dense(decoded)?;
    let (out, out_b) = bufs.alloc(DType::U32, &[b, candidate_region_words(cap)], false)?;
    k::multi_label_candidates(&bufs.ctx, &dec, &out_b, b, a, rows - 4, cap, conf).map_err(gpu)?;
    Ok(out)
}

/// Fused single-pass per-anchor DFL statistics on a folo-gpu device: `box_raw [B, 4·rm, A]` (`F32` or `F16`)
/// → `F32 [B, ch, A]` (`ch = (want_moments ? 8 : 0) + (want_ent ? 1 : 0)`). Returns `Ok(None)` when `box_raw`
/// is not on a folo-gpu device or `rm > MAX_REG_MAX`.
pub fn dfl_stats(box_raw: &Tensor, rm: usize, want_moments: bool, want_ent: bool) -> Result<Option<Tensor>> {
    if rm == 0 || rm > MAX_REG_MAX || !(want_moments || want_ent) {
        return Ok(None);
    }
    let device = box_raw.device();
    let Some(ctx) = context_for(device) else {
        return Ok(None);
    };
    let [b, rows, a] = *box_raw.dims() else {
        return Err(err(format!("dfl_stats: box_raw must be [B, 4*rm, A], got {:?}", box_raw.dims())));
    };
    if rows != 4 * rm || a == 0 {
        return Err(err(format!("dfl_stats: box_raw {:?} does not match reg_max={rm}", box_raw.dims())));
    }
    let kdt = match box_raw.dtype() {
        DType::F32 => crate::DType::F32,
        DType::F16 => crate::DType::F16,
        dt => return Err(err(format!("dfl_stats: unsupported dtype {dt}"))),
    };
    let ch = (if want_moments { 8 } else { 0 }) + usize::from(want_ent);
    let bufs = Buffers { ctx, device };
    let (_keep, raw_b) = dense(box_raw)?;
    let (out, out_b) = bufs.alloc(DType::F32, &[b, ch, a], false)?;
    k::dfl_stats(&bufs.ctx, &raw_b, &out_b, b, a, rm, want_moments, want_ent, kdt).map_err(gpu)?;
    Ok(Some(out))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::backend::{assert_close_t, dev};

    fn default_settings(reg_max: usize) -> LossSettings {
        LossSettings {
            reg_max,
            gains: [7.5, 0.5, 1.5],
            tal: TalSettings {
                topk: 4,
                topk2: None,
                alpha: 0.5,
                beta: 6.0,
                eps: 1e-9,
                min_box_size: 0.0,
                eps_free: false,
                nwd_weight: 0.0,
            },
            mal_gamma: 0.0,
            cls_loss: ClsLossKind::Bce,
            vfl_alpha: 0.75,
            vfl_gamma: 2.0,
            qfl_beta: 2.0,
            nwd_weight: 0.0,
            box_loss: BoxLossKind::Ciou,
            rpiou_beta: 0.5,
            rpiou_kappa: 2.0,
            rpiou_delta: 0.5,
            dfl_ot_weight: 0.0,
            dfl_crps_weight: 0.0,
        }
    }

    struct SmallFixture {
        bx: Tensor,
        cx: Tensor,
        pts: Vec<[f32; 2]>,
        strides: Vec<f32>,
        gt_boxes: Vec<[f32; 4]>,
        gt_labels: Vec<u32>,
    }

    fn small_fixture(dev: Device, reg_max: usize) -> SmallFixture {
        let mut pts = Vec::new();
        let mut strides = Vec::new();
        for y in 0..4 {
            for x in 0..4 {
                pts.push([x as f32 + 0.5, y as f32 + 0.5]);
                strides.push(8.0);
            }
        }
        let a = pts.len();
        let mut rng = folo_core::rng::Rng::seed(1234);
        let bx = Tensor::rand_uniform([1, 4 * reg_max, a], -1.0, 1.5, &mut rng).to_device(dev).unwrap();
        let cx = Tensor::rand_uniform([1, 3, a], -2.0, 1.0, &mut rng).to_device(dev).unwrap();
        let gt_boxes = vec![[4.0, 4.0, 28.0, 28.0]];
        let gt_labels = vec![1u32];
        SmallFixture { bx, cx, pts, strides, gt_boxes, gt_labels }
    }

    #[test]
    fn detect_backward_f16_grad_device_mismatch_and_mal_gamma_cap() {
        let dev = dev!();
        let reg_max = 8;
        let f = small_fixture(dev, reg_max);
        let (bx, cx) = (&f.bx, &f.cx);
        let anchors = AnchorTable { points: &f.pts, strides: &f.strides };
        let gts = [ImageGt { boxes: &f.gt_boxes, labels: &f.gt_labels }];
        let mut cfg = default_settings(reg_max);

        // 1. `mal_gamma > 5.0` is rejected; `mal_gamma == 5.0` is accepted.
        cfg.mal_gamma = 5.1;
        assert!(detection_loss(bx, cx, &anchors, &gts, &cfg).is_err());
        cfg.mal_gamma = 5.0;
        assert!(detection_loss(bx, cx, &anchors, &gts, &cfg).is_ok());
        cfg.mal_gamma = 0.0;

        // 2. Wrong-device upstream gradient returns `Error::DeviceMismatch`.
        let b_leaf = bx.detach().requires_grad_();
        let c_leaf = cx.detach().requires_grad_();
        let loss = detection_loss(&b_leaf, &c_leaf, &anchors, &gts, &cfg).unwrap();
        let cpu_g = Tensor::scalar(2.0f32);
        assert!(matches!(loss.total.backward_with(&cpu_g), Err(Error::DeviceMismatch { .. })));

        // 3. F16 upstream gradient matches F32 upstream gradient.
        if folo_core::backend::computes_f16(dev) {
            let b32 = bx.detach().requires_grad_();
            let c32 = cx.detach().requires_grad_();
            let l32 = detection_loss(&b32, &c32, &anchors, &gts, &cfg).unwrap();
            let g32 = Tensor::scalar(2.5f32).to_device(dev).unwrap();
            let gr32 = l32.total.backward_with(&g32).unwrap();

            let b16 = bx.detach().requires_grad_();
            let c16 = cx.detach().requires_grad_();
            let l16 = detection_loss(&b16, &c16, &anchors, &gts, &cfg).unwrap();
            let g16 = g32.to_dtype(DType::F16).unwrap();
            let gr16 = l16.total.backward_with(&g16).unwrap();

            assert_close_t(gr16.get(&b16).unwrap(), gr32.get(&b32).unwrap(), 1e-5, 1e-5, "detect f16 g dbox");
            assert_close_t(gr16.get(&c16).unwrap(), gr32.get(&c32).unwrap(), 1e-5, 1e-5, "detect f16 g dcls");
        }
    }

    #[test]
    fn detect_non_finite_grad_propagates_in_det_box() {
        let dev = dev!();
        let reg_max = 8;
        let f = small_fixture(dev, reg_max);
        let (bx, cx) = (&f.bx, &f.cx);
        let anchors = AnchorTable { points: &f.pts, strides: &f.strides };
        let gts = [ImageGt { boxes: &f.gt_boxes, labels: &f.gt_labels }];

        let cases: &[(&str, LossSettings)] = &[
            (
                "rpiou",
                LossSettings {
                    box_loss: BoxLossKind::Rpiou,
                    gains: [7.5, 0.5, 0.0],
                    ..default_settings(reg_max)
                },
            ),
            (
                "saeiou",
                LossSettings {
                    box_loss: BoxLossKind::Saeiou,
                    gains: [7.5, 0.5, 0.0],
                    ..default_settings(reg_max)
                },
            ),
            (
                "ot_dfl",
                LossSettings { dfl_ot_weight: 0.5, gains: [0.0, 0.5, 1.5], ..default_settings(reg_max) },
            ),
            (
                "crps_dfl",
                LossSettings { dfl_crps_weight: 0.5, gains: [0.0, 0.5, 1.5], ..default_settings(reg_max) },
            ),
        ];

        for &(label, ref cfg) in cases {
            for &bad_g in &[f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                let b_leaf = bx.detach().requires_grad_();
                let c_leaf = cx.detach().requires_grad_();
                let loss = detection_loss(&b_leaf, &c_leaf, &anchors, &gts, cfg).unwrap();
                let stats = loss.stats.to_vec::<f32>().unwrap();
                assert!(stats[4] > 0.0, "{label}: expected positive anchors");
                let g_bad = Tensor::scalar(bad_g).to_device(dev).unwrap();
                let gr = loss.total.backward_with(&g_bad).unwrap();
                let dbox = gr.get(&b_leaf).unwrap().to_vec::<f32>().unwrap();
                let non_finite_count = dbox.iter().filter(|v| !v.is_finite()).count();
                assert!(
                    non_finite_count > 0,
                    "{label} g={bad_g}: expected non-finite box gradients, got all finite (max={})",
                    dbox.iter().fold(0.0f32, |m, v| m.max(v.abs()))
                );
                if bad_g.is_nan() {
                    assert!(
                        dbox.iter().any(|v| v.is_nan()),
                        "{label} g=NaN: expected NaN gradients, got none"
                    );
                }
            }
        }
    }

    #[test]
    fn detect_saeiou_sharp_dfl_jacobian_and_focal_specializations() {
        let dev = dev!();
        let reg_max = 8;
        let pts = vec![[2.5f32, 2.5]];
        let strides = vec![8.0f32];
        let anchors = AnchorTable { points: &pts, strides: &strides };
        let gt_boxes = vec![[2.0f32, 2.0, 38.0, 38.0]];
        let gt_labels = vec![0u32];
        let gts = [ImageGt { boxes: &gt_boxes, labels: &gt_labels }];

        // 1. Sharp DFL distribution: bin 2 has logit 30.0, bin 3 has logit 0.0, others -100.0.
        // p[3] ~ exp(-30) ~ 9.3576e-14, so `d = 2 + p[3]` rounds to `2.0` in f32 and naive `f32(2) - d`
        // cancels to 0.0! With the dominant-bin-centered split Jacobian, S-AEIoU gives non-zero grad at bin 2
        // that equals `-grad[bin 3]` (since `sum_k dL/dx_k == 0` for softmax!).
        let mut bx_data = vec![-100.0f32; 4 * reg_max];
        for side in 0..4 {
            bx_data[side * reg_max + 2] = 30.0;
            bx_data[side * reg_max + 3] = 0.0;
        }
        let bx =
            Tensor::from_vec(bx_data, [1, 4 * reg_max, 1]).unwrap().to_device(dev).unwrap().requires_grad_();
        let cx =
            Tensor::from_slice(&[1.0f32, -1.0], [1, 2, 1]).unwrap().to_device(dev).unwrap().requires_grad_();
        let cfg = LossSettings {
            box_loss: BoxLossKind::Saeiou,
            gains: [7.5, 0.0, 0.0],
            tal: TalSettings { topk: 1, ..default_settings(reg_max).tal },
            ..default_settings(reg_max)
        };
        let loss = detection_loss(&bx, &cx, &anchors, &gts, &cfg).unwrap();
        let gr = loss.total.backward().unwrap();
        let dbox = gr.get(&bx).unwrap().to_vec::<f32>().unwrap();
        for side in 0..4 {
            let g2 = dbox[side * reg_max + 2];
            let g3 = dbox[side * reg_max + 3];
            assert!(g2.is_finite() && g2.abs() > 1e-16, "side {side}: sharp S-AEIoU g2 cancelled to {g2}");
            assert!(g3.is_finite() && g3.abs() > 1e-16, "side {side}: sharp S-AEIoU g3 cancelled to {g3}");
            assert!(
                ((g2 + g3) / g3.abs()).abs() < 1e-4,
                "side {side}: softmax conservation broken: g2={g2:e}, g3={g3:e}"
            );
        }

        // 2. Focal specialization parity for MAL (gamma=1,2), VFL (gamma=1,2), and QFL (beta=1,2) vs finite diff.
        let f2 = small_fixture(dev, reg_max);
        let (cx2, pts2, strides2, gt_boxes2, gt_labels2) =
            (&f2.cx, &f2.pts, &f2.strides, &f2.gt_boxes, &f2.gt_labels);
        let bx2 = Tensor::zeros_with([1, 4 * reg_max, pts2.len()], DType::F32, dev).unwrap();
        let anc2 = AnchorTable { points: pts2, strides: strides2 };
        let gts2 = [ImageGt { boxes: gt_boxes2, labels: gt_labels2 }];
        let focal_cases = [
            (
                "mal_g1",
                LossSettings {
                    cls_loss: ClsLossKind::Bce,
                    mal_gamma: 1.0,
                    gains: [0.0, 1.0, 0.0],
                    ..default_settings(reg_max)
                },
            ),
            (
                "mal_g2",
                LossSettings {
                    cls_loss: ClsLossKind::Bce,
                    mal_gamma: 2.0,
                    gains: [0.0, 1.0, 0.0],
                    ..default_settings(reg_max)
                },
            ),
            (
                "vfl_g1",
                LossSettings {
                    cls_loss: ClsLossKind::Vfl,
                    vfl_gamma: 1.0,
                    gains: [0.0, 1.0, 0.0],
                    ..default_settings(reg_max)
                },
            ),
            (
                "vfl_g2",
                LossSettings {
                    cls_loss: ClsLossKind::Vfl,
                    vfl_gamma: 2.0,
                    gains: [0.0, 1.0, 0.0],
                    ..default_settings(reg_max)
                },
            ),
            (
                "qfl_b1",
                LossSettings {
                    cls_loss: ClsLossKind::Qfl,
                    qfl_beta: 1.0,
                    gains: [0.0, 1.0, 0.0],
                    ..default_settings(reg_max)
                },
            ),
            (
                "qfl_b2",
                LossSettings {
                    cls_loss: ClsLossKind::Qfl,
                    qfl_beta: 2.0,
                    gains: [0.0, 1.0, 0.0],
                    ..default_settings(reg_max)
                },
            ),
        ];
        let a2 = pts2.len();
        let base_cls = cx2.to_vec::<f32>().unwrap();
        for (label, cfg) in focal_cases {
            let c_leaf = cx2.detach().requires_grad_();
            let (loss, asg) = detection_loss_with_assignment(&bx2, &c_leaf, &anc2, &gts2, &cfg).unwrap();
            let stats = loss.stats.to_vec::<f32>().unwrap();
            let dense = asg.dense.to_vec::<u32>().unwrap();
            let dcls = loss.total.backward().unwrap().get(&c_leaf).unwrap().to_vec::<f32>().unwrap();
            let scale = stats[9] as f64;
            let mut sum_ref = 0.0f64;
            for c in 0..3 {
                for a in 0..a2 {
                    let idx = c * a2 + a;
                    let x = base_cls[idx] as f64;
                    let t =
                        if dense[a] == (c + 1) as u32 { f32::from_bits(dense[a2 + a]) as f64 } else { 0.0 };
                    let p = 1.0 / (1.0 + (-x).exp());
                    let q = 1.0 / (1.0 + x.exp());
                    let sp = x.max(0.0) + (-x.abs()).exp().ln_1p();
                    let (elem, gx) = match cfg.cls_loss {
                        ClsLossKind::Bce => {
                            let g = cfg.mal_gamma as f64;
                            if t == 0.0 {
                                (p.powf(g) * sp, p.powf(g) * (g * q * sp + p))
                            } else {
                                (sp - x * t, p - t)
                            }
                        }
                        ClsLossKind::Vfl => {
                            let (al, g) = (cfg.vfl_alpha as f64, cfg.vfl_gamma as f64);
                            if t == 0.0 {
                                (al * p.powf(g) * sp, al * p.powf(g) * (g * q * sp + p))
                            } else {
                                (t * (sp - x * t), t * (p - t))
                            }
                        }
                        ClsLossKind::Qfl => {
                            let b = cfg.qfl_beta as f64;
                            if t == 0.0 {
                                (p.powf(b) * sp, p.powf(b) * (b * q * sp + p))
                            } else {
                                let diff = p - t;
                                let d = diff.abs();
                                let bce = sp - x * t;
                                let db = b * d.powf(b - 1.0) * diff.signum();
                                (d.powf(b) * bce, d.powf(b) * diff + db * p * q * bce)
                            }
                        }
                    };
                    sum_ref += elem;
                    let want_g = (scale * gx) as f32;
                    assert!(
                        (dcls[idx] - want_g).abs() <= 1e-5 + 1e-4 * want_g.abs(),
                        "{label}[{idx}]: got {} vs f64 {want_g}",
                        dcls[idx]
                    );
                }
            }
            let want_loss = (sum_ref / stats[7] as f64) as f32;
            assert!(
                (stats[2] - want_loss).abs() <= 1e-5 + 1e-4 * want_loss.abs(),
                "{label} cls loss: got {} vs f64 {want_loss}",
                stats[2]
            );
        }
    }
}
