//! Task-aligned assigner ([`assign`]), detection loss ([`detection_loss`]), multi-label candidates, and DFL stats
//! on folo-core GPU tensors.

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
    /// Positives each gt keeps after conflict resolution; `None` keeps all.
    pub topk2: Option<usize>,
    /// Score exponent in the alignment metric.
    pub alpha: f32,
    /// IoU exponent in the alignment metric.
    pub beta: f32,
    /// Inside-box margin and normaliser epsilon.
    pub eps: f32,
    /// Minimum candidate box side length (pixels).
    pub min_box_size: f32,
    /// Epsilon-free TAL target normalization.
    pub eps_free: bool,
    /// Scale-adaptive NWD blending weight in TAL (`0.0` = legacy CIoU).
    pub nwd_weight: f32,
}

/// Classification loss family for [`detection_loss`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ClsLossKind {
    /// Standard BCE-with-logits (or MAL when `mal_gamma > 0`).
    #[default]
    Bce,
    /// Varifocal Loss (`VFL`).
    Vfl,
    /// Quality Focal Loss (`QFL`).
    Qfl,
}

/// Box regression geometry loss for [`detection_loss`].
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
    /// Weights of the box, classification, and DFL terms.
    pub gains: [f32; 3],
    /// Assigner settings.
    pub tal: TalSettings,
    /// Matchability-Aware Loss exponent on background (`0.0` = plain BCE).
    pub mal_gamma: f32,
    /// Classification loss family.
    pub cls_loss: ClsLossKind,
    /// Negative weight `α > 0` for `Vfl`.
    pub vfl_alpha: f32,
    /// Negative focal exponent `γ >= 0` for `Vfl`.
    pub vfl_gamma: f32,
    /// Focal exponent `β` (`0` or `>= 1`) for `Qfl`.
    pub qfl_beta: f32,
    /// Scale-adaptive NWD blending weight in box loss (`0.0` = pure CIoU).
    pub nwd_weight: f32,
    /// Box regression geometry loss.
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

/// Anchors: points in grid units and per-anchor strides (pixels).
#[derive(Clone, Copy, Debug)]
pub struct AnchorTable<'a> {
    /// `(x, y)` in grid units.
    pub points: &'a [[f32; 2]],
    /// Stride per anchor (pixels).
    pub strides: &'a [f32],
}

/// Ground truth of one image: `xyxy` boxes in input pixels, class labels, and optional per-box weights.
#[derive(Clone, Copy, Debug)]
pub struct ImageGt<'a> {
    /// Boxes.
    pub boxes: &'a [[f32; 4]],
    /// Class of each box.
    pub labels: &'a [u32],
    /// Optional per-box supervision weight in `[0, 1]` scaling each matched anchor's TAL target score.
    /// `None` means all boxes have weight `1.0` (zero-overhead fast path when every image is `None`).
    pub weights: Option<&'a [f32]>,
}

/// Assigner result on the device.
pub struct Assignment {
    /// Sizes and loss parameters.
    pub desc: DetectDesc,
    /// `[B, G, K, 3]` u32: per gt slot top-k `(anchor or u32::MAX, m bits, u bits)`.
    pub picks: Tensor,
    /// `[B, G, K, 2]` u32: `(t bits or 0, 1 if final positive)`.
    pub slots: Tensor,
    /// `[2, B, A]` u32: per anchor `label + 1` (0 = background), then `t` bits.
    pub dense: Tensor,
    pub(crate) meta: Tensor,
    misc: Tensor,
}

/// Result of [`detection_loss`].
pub struct DeviceLoss {
    /// `B · (box + cls + dfl)`, rank 0, differentiable with respect to both head outputs.
    pub total: Tensor,
    /// `[12]` f32: total, box, cls, dfl, positives, Σ t, non-finite flag, and backward scales.
    pub stats: Tensor,
}

/// Whether `device` is served by a folo-gpu context.
pub fn supported(device: Device) -> bool {
    context_for(device).is_some()
}

fn err(msg: impl Into<String>) -> Error {
    Error::InvalidArgument { op: "folo_gpu::detect", msg: msg.into() }
}

fn check_f32(name: &str, v: f32, ok: bool, desc: &str) -> Result<()> {
    if !(v.is_finite() && ok) {
        return Err(err(format!("{name} {v} must be finite and {desc}")));
    }
    Ok(())
}

pub(crate) fn gpu(e: crate::GpuError) -> Error {
    Error::Backend { backend: BACKEND_NAME, msg: e.to_string() }
}

pub(crate) type DenseInput = (Tensor, wgpu::Buffer);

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

/// Validates upstream gradient device, casts to `F32` if needed, and returns a dense buffer.
pub(crate) fn prep_upstream_grad(g: &Tensor, device: Device, op: &'static str) -> Result<DenseInput> {
    if g.device() != device {
        return Err(Error::DeviceMismatch { op, lhs: device, rhs: g.device() });
    }
    let g = if g.dtype() == DType::F32 { g.clone() } else { g.to_dtype(DType::F32)? };
    dense(&g)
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
    let (Ok((b, ch, a)), Ok((b2, nc, a2))) = (box_raw.dims3(), cls_raw.dims3()) else {
        return Err(err("box_raw and cls_raw must be rank 3"));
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
        if let Some(ws) = g.weights {
            if ws.len() != g.boxes.len() {
                return Err(err(format!("image {i}: {} boxes but {} weights", g.boxes.len(), ws.len())));
            }
            if let Some(&w) = ws.iter().find(|&&w| !(w.is_finite() && (0.0..=1.0).contains(&w))) {
                return Err(err(format!("image {i}: weight {w} must be finite and in [0, 1]")));
            }
        }
    }
    if tal.topk == 0 || tal.topk > MAX_TOPK {
        return Err(err(format!("topk {} must be in 1..={MAX_TOPK}", tal.topk)));
    }
    if tal.topk2 == Some(0) {
        return Err(err("topk2 must be at least 1"));
    }
    check_f32("tal.nwd_weight", tal.nwd_weight, (0.0..=1.0).contains(&tal.nwd_weight), "in [0, 1]")?;
    Ok(DetectDesc {
        g: gts.iter().map(|g| g.boxes.len()).max().unwrap_or(0),
        k: tal.topk,
        k2: tal.topk2.filter(|&k2| k2 < tal.topk).unwrap_or(0),
        reg_max,
        alpha: tal.alpha,
        beta: tal.beta,
        eps: tal.eps,
        min_box_size: tal.min_box_size,
        eps_free: tal.eps_free,
        tal_nwd_weight: tal.nwd_weight,
        has_gt_weights: gts.iter().any(|g| g.weights.is_some()),
        ..DetectDesc::base(b, a, nc)
    })
}

fn gt_tail_words(d: &DetectDesc, gts: &[ImageGt<'_>]) -> Vec<u32> {
    let base = d.gt_box_offset();
    let mut tail = vec![0u32; d.meta_words() - base];
    let (label_off, count_off) = (d.gt_label_offset() - base, d.gt_count_offset() - base);
    let weight_off = d.has_gt_weights.then(|| d.gt_weight_offset() - base);
    if let Some(wo) = weight_off {
        tail[wo..].fill(1.0f32.to_bits());
    }
    for (i, g) in gts.iter().enumerate() {
        for (j, (bx, &l)) in g.boxes.iter().zip(g.labels).enumerate() {
            let slot = i * d.g + j;
            for (c, v) in bx.iter().enumerate() {
                tail[4 * slot + c] = v.to_bits();
            }
            tail[label_off + slot] = l;
        }
        if let (Some(wo), Some(ws)) = (weight_off, g.weights) {
            for (j, &w) in ws.iter().enumerate() {
                tail[wo + i * d.g + j] = w.to_bits();
            }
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
    let ((bt, box_buf), (ct, cls_buf)) = (dense(box_raw)?, dense(cls_raw)?);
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
    Ok((bufs, Assignment { desc: d, picks, slots, dense: dense_t, meta, misc }, (bt, box_buf), (ct, cls_buf)))
}

/// Runs the task-aligned assigner on raw head outputs (`box_raw`, `cls_raw`) on a folo-gpu device.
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
        let (_g, gbuf) = prep_upstream_grad(g, self.device, "folo_gpu::detect")?;
        let buf = |t: &Tensor| dense_buffer(t).ok_or_else(|| err("saved tensor is not dense"));
        let bufs = Buffers { ctx: self.ctx.clone(), device: self.device };
        let (dbox, dbox_b) = bufs.alloc(DType::F32, &[d.b, 4 * d.reg_max, d.a], true)?;
        let stats_b = buf(&self.stats)?;
        k::box_terms(
            &self.ctx,
            d,
            true,
            &buf(&self.box_raw)?,
            &buf(&self.meta)?,
            &buf(&self.picks)?,
            &buf(&self.slots)?,
            &dbox_b,
            &stats_b,
            &gbuf,
        )
        .map_err(gpu)?;
        let (dcls, dcls_b) = bufs.alloc(DType::F32, &[d.b, d.nc, d.a], false)?;
        k::bce_backward(&self.ctx, d, &buf(&self.cls_raw)?, &buf(&self.dense)?, &stats_b, &gbuf, &dcls_b)
            .map_err(gpu)?;
        Ok(vec![Some(dbox), Some(dcls), None, None, None, None])
    }
}

/// Runs the fused detection loss on a folo-gpu device (`assign` + cls/box/DFL forward + custom backward).
pub fn detection_loss(
    box_raw: &Tensor,
    cls_raw: &Tensor,
    anchors: &AnchorTable<'_>,
    gts: &[ImageGt<'_>],
    s: &LossSettings,
) -> Result<DeviceLoss> {
    Ok(detection_loss_with_assignment(box_raw, cls_raw, anchors, gts, s)?.0)
}

/// [`detection_loss`], also returning the device [`Assignment`] for reuse by distillation.
pub fn detection_loss_with_assignment(
    box_raw: &Tensor,
    cls_raw: &Tensor,
    anchors: &AnchorTable<'_>,
    gts: &[ImageGt<'_>],
    s: &LossSettings,
) -> Result<(DeviceLoss, Assignment)> {
    for (name, v, ok, desc) in [
        ("mal_gamma", s.mal_gamma, (0.0..=5.0).contains(&s.mal_gamma), "in [0, 5]"),
        ("nwd_weight", s.nwd_weight, (0.0..=1.0).contains(&s.nwd_weight), "in [0, 1]"),
        ("rpiou_beta", s.rpiou_beta, (0.0..=1.0).contains(&s.rpiou_beta), "in [0, 1]"),
        ("rpiou_kappa", s.rpiou_kappa, s.rpiou_kappa > 0.0, "> 0"),
        ("rpiou_delta", s.rpiou_delta, s.rpiou_delta > 0.0, "> 0"),
        ("dfl_ot_weight", s.dfl_ot_weight, s.dfl_ot_weight >= 0.0, ">= 0"),
        ("dfl_crps_weight", s.dfl_crps_weight, s.dfl_crps_weight >= 0.0, ">= 0"),
        ("vfl_alpha", s.vfl_alpha, s.vfl_alpha > 0.0, "> 0"),
        ("vfl_gamma", s.vfl_gamma, s.vfl_gamma >= 0.0, ">= 0"),
        ("qfl_beta", s.qfl_beta, s.qfl_beta == 0.0 || s.qfl_beta >= 1.0, "0 or >= 1"),
    ] {
        check_f32(name, v, ok, desc)?;
    }
    if s.cls_loss != ClsLossKind::Bce && s.mal_gamma != 0.0 {
        return Err(err(format!(
            "mal_gamma {} applies only to ClsLossKind::Bce, got {:?}",
            s.mal_gamma, s.cls_loss
        )));
    }
    let (bufs, asg, (box_t, box_buf), (cls_t, cls_buf)) =
        assign_impl(box_raw, cls_raw, anchors, gts, s.reg_max, &s.tal)?;
    let (cls_kind, cls_p0, cls_p1) = match s.cls_loss {
        ClsLossKind::Bce => (0, 0.0, 0.0),
        ClsLossKind::Vfl => (1, s.vfl_alpha, s.vfl_gamma),
        ClsLossKind::Qfl => (2, s.qfl_beta, 0.0),
    };
    let d = DetectDesc {
        mal_gamma: s.mal_gamma,
        cls_loss_kind: cls_kind,
        cls_param0: cls_p0,
        cls_param1: cls_p1,
        box_nwd_weight: s.nwd_weight,
        box_loss_kind: match s.box_loss {
            BoxLossKind::Ciou => 0,
            BoxLossKind::Rpiou => 1,
            BoxLossKind::Saeiou => 2,
        },
        rpiou_beta: s.rpiou_beta,
        rpiou_kappa: s.rpiou_kappa,
        rpiou_delta: s.rpiou_delta,
        dfl_ot_weight: s.dfl_ot_weight,
        dfl_crps_weight: s.dfl_crps_weight,
        box_gain: s.gains[0],
        dfl_gain: s.gains[2],
        ..asg.desc
    };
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
    let (public, public_b) = bufs.alloc(DType::F32, &[12], false)?;
    ctx.copy(&stats_b, 0, &public_b, 0, 48);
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
        stats,
    });
    let total = Tensor::custom_op(
        "detection_loss_gpu",
        &[box_raw, cls_raw, &asg.meta, &asg.picks, &asg.slots, &asg.dense],
        total,
        move |g| saved.backward(g),
    )?;
    Ok((DeviceLoss { total, stats: public }, asg))
}

/// Extracts multi-label NMS candidates (`score > conf`) from decoded `[B, 4 + nc, A]` f32 on a folo-gpu device.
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

/// Extracts multi-label IoU-screened candidates directly from channel-major `decoded_ca [B, 4 + nc, A]` (`F32`)
/// and `iou_raw [B, 1, A]` (`F32` or packed `F16`, works without `shader-f16`) on a folo-gpu device.
///
/// Classifies `NaN` / `±Inf` in raw IEEE-754 integer bits before float arithmetic and emits
/// `(anchor, class, raw_cls bits)` for pairs where `sqrt(clamp(raw_cls, 0, 1) * sigmoid(iou_raw)) > conf_guard`,
/// so the caller can compute exact CPU fused scores on surviving pairs.
pub fn multi_label_candidates_iou(
    decoded_ca: &Tensor,
    iou_raw: &Tensor,
    conf_guard: f32,
    cap: usize,
) -> Result<Tensor> {
    let [b, rows, a] = *decoded_ca.dims() else {
        return Err(err(format!(
            "candidates_iou: decoded_ca must be [B, 4 + nc, A], got {:?}",
            decoded_ca.dims()
        )));
    };
    if rows <= 4 || decoded_ca.dtype() != DType::F32 {
        return Err(err(format!(
            "candidates_iou: decoded_ca must be f32 [B, 4 + nc, A], got {:?} {:?}",
            decoded_ca.dtype(),
            decoded_ca.dims()
        )));
    }
    if iou_raw.dims() != [b, 1, a] {
        return Err(err(format!("candidates_iou: iou_raw must be [{b}, 1, {a}], got {:?}", iou_raw.dims())));
    }
    if iou_raw.device() != decoded_ca.device() {
        return Err(Error::DeviceMismatch {
            op: "folo_gpu::detect::multi_label_candidates_iou",
            lhs: decoded_ca.device(),
            rhs: iou_raw.device(),
        });
    }
    let device = decoded_ca.device();
    let ctx = context_for(device).ok_or_else(|| err(format!("{device} is not a folo-gpu device")))?;
    let iou_kdt = match iou_raw.dtype() {
        DType::F32 => crate::DType::F32,
        DType::F16 => crate::DType::F16,
        dt => return Err(err(format!("candidates_iou: unsupported iou_raw dtype {dt}"))),
    };
    let bufs = Buffers { ctx, device };
    let (_keep_dec, dec) = dense(decoded_ca)?;
    let (_keep_iou, iou) = dense(iou_raw)?;
    let (out, out_b) = bufs.alloc(DType::U32, &[b, candidate_region_words(cap)], false)?;
    k::multi_label_candidates_iou(&bufs.ctx, &dec, &iou, &out_b, b, a, rows - 4, cap, conf_guard, iou_kdt)
        .map_err(gpu)?;
    Ok(out)
}

/// Fused single-pass per-anchor DFL statistics: `box_raw [B, 4·rm, A]` (`F32`/`F16`) → `F32 [B, ch, A]`.
pub fn dfl_stats(box_raw: &Tensor, rm: usize, want_moments: bool, want_ent: bool) -> Result<Option<Tensor>> {
    if rm == 0 || rm > MAX_REG_MAX || !(want_moments || want_ent) {
        return Ok(None);
    }
    let device = box_raw.device();
    let Some(ctx) = context_for(device) else { return Ok(None) };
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
        let pts: Vec<_> =
            (0..4).flat_map(|y| (0..4).map(move |x| [x as f32 + 0.5, y as f32 + 0.5])).collect();
        let mut rng = folo_core::rng::Rng::seed(1234);
        let bx =
            Tensor::rand_uniform([1, 4 * reg_max, pts.len()], -1.0, 1.5, &mut rng).to_device(dev).unwrap();
        let cx = Tensor::rand_uniform([1, 3, pts.len()], -2.0, 1.0, &mut rng).to_device(dev).unwrap();
        SmallFixture {
            bx,
            cx,
            strides: vec![8.0; pts.len()],
            pts,
            gt_boxes: vec![[4.0, 4.0, 28.0, 28.0]],
            gt_labels: vec![1],
        }
    }

    impl SmallFixture {
        fn anchors(&self) -> AnchorTable<'_> {
            AnchorTable { points: &self.pts, strides: &self.strides }
        }
        fn gts(&self) -> [ImageGt<'_>; 1] {
            [ImageGt { boxes: &self.gt_boxes, labels: &self.gt_labels, weights: None }]
        }
        fn leaves(&self) -> (Tensor, Tensor) {
            (self.bx.detach().requires_grad_(), self.cx.detach().requires_grad_())
        }
    }

    #[test]
    fn detect_backward_f16_grad_device_mismatch_and_mal_gamma_cap() {
        let dev = dev!();
        let f = small_fixture(dev, 8);
        let (anchors, gts, mut cfg) = (f.anchors(), f.gts(), default_settings(8));
        cfg.mal_gamma = 5.1;
        assert!(detection_loss(&f.bx, &f.cx, &anchors, &gts, &cfg).is_err());
        cfg.mal_gamma = 5.0;
        assert!(detection_loss(&f.bx, &f.cx, &anchors, &gts, &cfg).is_ok());
        cfg.mal_gamma = 0.0;
        let (b_leaf, c_leaf) = f.leaves();
        let loss = detection_loss(&b_leaf, &c_leaf, &anchors, &gts, &cfg).unwrap();
        assert!(matches!(
            loss.total.backward_with(&Tensor::scalar(2.0f32)),
            Err(Error::DeviceMismatch { .. })
        ));
        if folo_core::backend::computes_f16(dev) {
            let ((b32, c32), (b16, c16)) = (f.leaves(), f.leaves());
            let g32 = Tensor::scalar(2.5f32).to_device(dev).unwrap();
            let gr32 =
                detection_loss(&b32, &c32, &anchors, &gts, &cfg).unwrap().total.backward_with(&g32).unwrap();
            let g16 = g32.to_dtype(DType::F16).unwrap();
            let gr16 =
                detection_loss(&b16, &c16, &anchors, &gts, &cfg).unwrap().total.backward_with(&g16).unwrap();
            assert_close_t(gr16.get(&b16).unwrap(), gr32.get(&b32).unwrap(), 1e-5, 1e-5, "detect f16 g dbox");
            assert_close_t(gr16.get(&c16).unwrap(), gr32.get(&c32).unwrap(), 1e-5, 1e-5, "detect f16 g dcls");
        }
    }

    #[test]
    fn detect_non_finite_grad_propagates_in_det_box() {
        let (dev, base) = (dev!(), default_settings(8));
        let f = small_fixture(dev, 8);
        let (anchors, gts) = (f.anchors(), f.gts());
        let cases = [
            ("rpiou", LossSettings { box_loss: BoxLossKind::Rpiou, gains: [7.5, 0.5, 0.0], ..base }),
            ("saeiou", LossSettings { box_loss: BoxLossKind::Saeiou, gains: [7.5, 0.5, 0.0], ..base }),
            ("ot_dfl", LossSettings { dfl_ot_weight: 0.5, gains: [0.0, 0.5, 1.5], ..base }),
            ("crps_dfl", LossSettings { dfl_crps_weight: 0.5, gains: [0.0, 0.5, 1.5], ..base }),
        ];
        for (label, cfg) in &cases {
            for bad_g in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                let (b_leaf, c_leaf) = f.leaves();
                let loss = detection_loss(&b_leaf, &c_leaf, &anchors, &gts, cfg).unwrap();
                assert!(loss.stats.to_vec::<f32>().unwrap()[4] > 0.0, "{label}: expected positive anchors");
                let g_bad = Tensor::scalar(bad_g).to_device(dev).unwrap();
                let dbox =
                    loss.total.backward_with(&g_bad).unwrap().get(&b_leaf).unwrap().to_vec::<f32>().unwrap();
                assert!(
                    dbox.iter().any(|v| !v.is_finite())
                        && (!bad_g.is_nan() || dbox.iter().any(|v| v.is_nan())),
                    "{label} g={bad_g}"
                );
            }
        }
    }

    #[test]
    fn detect_saeiou_sharp_dfl_jacobian_and_focal_specializations() {
        let (dev, reg_max) = (dev!(), 8);
        let (pts, strides, gt_boxes, gt_labels) =
            ([[2.5f32, 2.5]], [8.0f32], [[2.0f32, 2.0, 38.0, 38.0]], [0u32]);
        let (anchors, gts) = (
            AnchorTable { points: &pts, strides: &strides },
            [ImageGt { boxes: &gt_boxes, labels: &gt_labels, weights: None }],
        );
        let mut bx_data = vec![-100.0f32; 4 * reg_max];
        (0..4).for_each(|s| (bx_data[s * reg_max + 2], bx_data[s * reg_max + 3]) = (30.0, 0.0));
        let bx =
            Tensor::from_vec(bx_data, [1, 4 * reg_max, 1]).unwrap().to_device(dev).unwrap().requires_grad_();
        let cx =
            Tensor::from_slice(&[1.0f32, -1.0], [1, 2, 1]).unwrap().to_device(dev).unwrap().requires_grad_();
        let base = default_settings(reg_max);
        let cfg = LossSettings {
            box_loss: BoxLossKind::Saeiou,
            gains: [7.5, 0.0, 0.0],
            tal: TalSettings { topk: 1, ..base.tal },
            ..base
        };
        let g = detection_loss(&bx, &cx, &anchors, &gts, &cfg).unwrap().total.backward().unwrap();
        let dbox = g.get(&bx).unwrap().to_vec::<f32>().unwrap();
        for side in 0..4 {
            let (g2, g3) = (dbox[side * reg_max + 2], dbox[side * reg_max + 3]);
            assert!(
                g2.is_finite() && g2.abs() > 1e-16 && g3.is_finite() && g3.abs() > 1e-16,
                "side {side}: {g2:e}, {g3:e}"
            );
            assert!(((g2 + g3) / g3.abs()).abs() < 1e-4, "side {side}: g2={g2:e}, g3={g3:e}");
        }

        let f2 = small_fixture(dev, reg_max);
        let (bx2, anc2, gts2, a2, base_cls) = (
            Tensor::zeros_with([1, 4 * reg_max, f2.pts.len()], DType::F32, dev).unwrap(),
            f2.anchors(),
            f2.gts(),
            f2.pts.len(),
            f2.cx.to_vec::<f32>().unwrap(),
        );
        let cls_cfg = |cls_loss, mal_gamma, vfl_gamma, qfl_beta| LossSettings {
            cls_loss,
            mal_gamma,
            vfl_gamma,
            qfl_beta,
            gains: [0.0, 1.0, 0.0],
            ..base
        };
        for (label, cfg) in [
            ("mal_g1", cls_cfg(ClsLossKind::Bce, 1.0, base.vfl_gamma, base.qfl_beta)),
            ("mal_g2", cls_cfg(ClsLossKind::Bce, 2.0, base.vfl_gamma, base.qfl_beta)),
            ("vfl_g1", cls_cfg(ClsLossKind::Vfl, 0.0, 1.0, base.qfl_beta)),
            ("vfl_g2", cls_cfg(ClsLossKind::Vfl, 0.0, 2.0, base.qfl_beta)),
            ("qfl_b1", cls_cfg(ClsLossKind::Qfl, 0.0, base.vfl_gamma, 1.0)),
            ("qfl_b2", cls_cfg(ClsLossKind::Qfl, 0.0, base.vfl_gamma, 2.0)),
        ] {
            let c_leaf = f2.cx.detach().requires_grad_();
            let (loss, asg) = detection_loss_with_assignment(&bx2, &c_leaf, &anc2, &gts2, &cfg).unwrap();
            let (stats, dense) = (loss.stats.to_vec::<f32>().unwrap(), asg.dense.to_vec::<u32>().unwrap());
            let dcls = loss.total.backward().unwrap().get(&c_leaf).unwrap().to_vec::<f32>().unwrap();
            let (scale, mut sum_ref) = (stats[9] as f64, 0.0f64);
            for c in 0..3 {
                for a in 0..a2 {
                    let (idx, x) = (c * a2 + a, base_cls[c * a2 + a] as f64);
                    let t =
                        if dense[a] == (c + 1) as u32 { f32::from_bits(dense[a2 + a]) as f64 } else { 0.0 };
                    let (p, q, sp) = (
                        1.0 / (1.0 + (-x).exp()),
                        1.0 / (1.0 + x.exp()),
                        x.max(0.0) + (-x.abs()).exp().ln_1p(),
                    );
                    let (elem, gx) = if t == 0.0 {
                        let (al, g) = match cfg.cls_loss {
                            ClsLossKind::Bce => (1.0, cfg.mal_gamma as f64),
                            ClsLossKind::Vfl => (cfg.vfl_alpha as f64, cfg.vfl_gamma as f64),
                            ClsLossKind::Qfl => (1.0, cfg.qfl_beta as f64),
                        };
                        (al * p.powf(g) * sp, al * p.powf(g) * (g * q * sp + p))
                    } else {
                        let bce = sp - x * t;
                        match cfg.cls_loss {
                            ClsLossKind::Bce => (bce, p - t),
                            ClsLossKind::Vfl => (t * bce, t * (p - t)),
                            ClsLossKind::Qfl => {
                                let (b, diff) = (cfg.qfl_beta as f64, p - t);
                                let d = diff.abs();
                                (
                                    d.powf(b) * bce,
                                    d.powf(b) * diff + b * d.powf(b - 1.0) * diff.signum() * p * q * bce,
                                )
                            }
                        }
                    };
                    sum_ref += elem;
                    let want_g = (scale * gx) as f32;
                    assert!(
                        (dcls[idx] - want_g).abs() <= 1e-5 + 1e-4 * want_g.abs(),
                        "{label}[{idx}]: {} vs {want_g}",
                        dcls[idx]
                    );
                }
            }
            let want_loss = (sum_ref / stats[7] as f64) as f32;
            assert!(
                (stats[2] - want_loss).abs() <= 1e-5 + 1e-4 * want_loss.abs(),
                "{label}: {} vs {want_loss}",
                stats[2]
            );
        }
    }

    #[test]
    fn multi_label_candidates_iou_screens_raw_cls_f32_f16_wide_nc_nan_and_overflow() {
        let dev = dev!();
        let sigm = |z: f32| if z >= 0.0 { 1.0 / (1.0 + (-z).exp()) } else { z.exp() / (1.0 + z.exp()) };
        let run_on = |target_dev: Device, dts: &[DType], label: &str| {
            for &nc in &[5usize, 129usize] {
                let (b, a, conf) = (2usize, 11usize, 0.30f32);
                let conf_guard = conf * (1.0 - 1e-4);
                let mut rng = folo_core::rng::Rng::seed(9900 + nc as u64);
                let mut dec = vec![0.0f32; b * (4 + nc) * a];
                let mut iou = vec![0.0f32; b * a];
                for i in 0..b {
                    for j in 0..a {
                        for k in 0..4 {
                            dec[(i * (4 + nc) + k) * a + j] = (j * 4 + k) as f32;
                        }
                        iou[i * a + j] = match (i, j) {
                            (0, 2) => f32::NAN,
                            (0, 3) => f32::INFINITY,
                            (0, 4) => f32::NEG_INFINITY,
                            _ => rng.next_f32() * 8.0 - 4.0,
                        };
                        for c in 0..nc {
                            dec[(i * (4 + nc) + 4 + c) * a + j] = match (i, j, c) {
                                (1, 3, 1) => f32::NAN,
                                (0, 3, 0) => 0.9,
                                (0, 3, 1) => f32::INFINITY,
                                (0, 4, 0) => 0.95,
                                (1, 5, c) if c == nc - 1 => 0.95,
                                _ => rng.next_f32(),
                            };
                        }
                    }
                }
                let dec_g =
                    Tensor::from_vec(dec.clone(), [b, 4 + nc, a]).unwrap().to_device(target_dev).unwrap();
                for &dt in dts {
                    let iou_cpu = Tensor::from_vec(iou.clone(), [b, 1, a]).unwrap();
                    let iou_src =
                        if dt == DType::F16 { iou_cpu.to_dtype(DType::F16).unwrap() } else { iou_cpu };
                    let iou_g = iou_src.to_device(target_dev).unwrap();
                    let iou_eff = if dt == DType::F16 {
                        iou_src.to_dtype(DType::F32).unwrap().to_vec::<f32>().unwrap()
                    } else {
                        iou.clone()
                    };
                    for cap in [a * nc, 4usize] {
                        let out = multi_label_candidates_iou(&dec_g, &iou_g, conf_guard, cap).unwrap();
                        let words = out.to_vec::<u32>().unwrap();
                        let region = candidate_region_words(cap);
                        for i in 0..b {
                            let count = words[i * region] as usize;
                            let mut got = Vec::new();
                            for w in words[i * region + 1..][..3 * count.min(cap)].as_chunks::<3>().0 {
                                got.push((w[0] as usize, w[1] as usize, w[2]));
                            }
                            got.sort_unstable();
                            let mut want_strict = Vec::new();
                            for j in 0..a {
                                let z = iou_eff[i * a + j];
                                if z.is_nan() {
                                    continue;
                                }
                                let p_iou = sigm(z);
                                for c in 0..nc {
                                    let cls = dec[(i * (4 + nc) + 4 + c) * a + j];
                                    if !cls.is_nan() && (cls.clamp(0.0, 1.0) * p_iou).sqrt() > conf {
                                        want_strict.push((j, c, cls.to_bits()));
                                    }
                                }
                            }
                            if cap >= a * nc {
                                assert!(
                                    count >= want_strict.len(),
                                    "{label} nc={nc} {dt:?} img={i}: count {count} < {}",
                                    want_strict.len()
                                );
                                for item in &want_strict {
                                    assert!(
                                        got.binary_search(item).is_ok(),
                                        "{label} nc={nc} {dt:?} img={i}: missing {item:?}"
                                    );
                                }
                                for &(j, c, bits) in &got {
                                    assert!(!iou_eff[i * a + j].is_nan());
                                    assert_eq!(bits, dec[(i * (4 + nc) + 4 + c) * a + j].to_bits());
                                }
                            } else {
                                assert!(count >= want_strict.len());
                            }
                        }
                    }
                    // Explicit +Inf IoU (`cls = 0.9, conf = 0.8 -> sqrt(0.9) ~ 0.949`) + -Inf/NaN exclusion.
                    let out_hi =
                        multi_label_candidates_iou(&dec_g, &iou_g, 0.8 * (1.0 - 1e-4), a * nc).unwrap();
                    let w_hi = out_hi.to_vec::<u32>().unwrap();
                    let n0 = w_hi[0] as usize;
                    let pairs0: Vec<(u32, u32, u32)> =
                        w_hi[1..1 + 3 * n0].as_chunks::<3>().0.iter().map(|r| (r[0], r[1], r[2])).collect();
                    assert!(
                        pairs0.contains(&(3, 0, 0.9f32.to_bits())),
                        "{label} {dt:?}: +Inf iou anchor with cls=0.9 must survive conf=0.8"
                    );
                    assert!(
                        pairs0.contains(&(3, 1, f32::INFINITY.to_bits())),
                        "{label} {dt:?}: +Inf cls with +Inf iou must survive conf=0.8"
                    );
                    assert!(
                        pairs0.iter().all(|&(an, _, _)| an != 2 && an != 4),
                        "{label} {dt:?}: NaN and -Inf iou anchors must be excluded"
                    );
                }
            }
        };

        run_on(dev, &[DType::F32, DType::F16], "default");
        if let Some((ctx_nf, dev_nf)) = crate::tests::alloc_private_no_f16_dev() {
            assert!(!ctx_nf.caps().shader_f16);
            run_on(dev_nf, &[DType::F32, DType::F16], "no_shader_f16");
        }
    }
}
