//! Task-aligned assigner ([`assign`]), detection loss ([`detection_loss`]), fused auxiliary losses
//! ([`iou_quality_loss`], [`go_lsd_loss`]), multi-label candidates, and DFL stats on folo-core GPU tensors.

mod aux_loss;
#[cfg(test)]
mod tests;

use std::sync::Arc;

use folo_core::{DType, Device, Error, Result, Tensor, no_grad};

use crate::backend::{BACKEND_NAME, context_for, dense_buffer, tensor_from_buffer};
use crate::context::GpuContext;
use crate::kernels::detect::{self as k, DetectDesc};
use crate::pool::GpuBuffer;

pub use crate::kernels::detect::{
    CANDIDATE_RECORD_WORDS, MAX_REG_MAX, MAX_TOPK, STAL_RESCUE_WORKGROUP_STORAGE, candidate_region_words,
};
pub use aux_loss::{go_lsd_loss, iou_quality_loss};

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
    /// Small-Target-Aware Label Assignment threshold in input pixels (`0.0` = disabled).
    pub stal_min_px: f32,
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

/// Ground truth of one image: active `xyxy` boxes in input pixels, class labels, optional per-box weights,
/// and optional uncertain pseudo-label ignore boxes whose covered non-positive anchors are excluded from
/// classification loss and gradient.
#[derive(Clone, Copy, Debug, Default)]
pub struct ImageGt<'a> {
    /// Active ground-truth boxes.
    pub boxes: &'a [[f32; 4]],
    /// Class of each active box.
    pub labels: &'a [u32],
    /// Optional per-box supervision weight in `[0, 1]` scaling each matched anchor's TAL target score.
    /// `None` means all boxes have weight `1.0` (zero-overhead fast path when every image is `None`).
    pub weights: Option<&'a [f32]>,
    /// Optional uncertain ignore boxes (`xyxy` in input pixels). Non-positive anchors inside an ignore box
    /// contribute zero classification loss and gradient for its class (or all classes if 2+ distinct ignore
    /// classes overlap at the same anchor); active TAL positives take precedence.
    pub ignore_boxes: &'a [[f32; 4]],
    /// Class of each ignore box (same length as `ignore_boxes`).
    pub ignore_labels: &'a [u32],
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

pub(crate) fn err(msg: impl Into<String>) -> Error {
    Error::InvalidArgument { op: "folo_gpu::detect", msg: msg.into() }
}

pub(crate) fn check_f32(name: &str, v: f32, ok: bool, desc: &str) -> Result<()> {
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

pub(crate) fn float_kdt(dt: DType, op: &'static str) -> Result<crate::DType> {
    match dt {
        DType::F32 => Ok(crate::DType::F32),
        DType::F16 => Ok(crate::DType::F16),
        other => Err(Error::DTypeMismatch { op, expected: DType::F32, got: other }),
    }
}

pub(crate) fn saved_buf(t: &Tensor, msg: &str) -> Result<wgpu::Buffer> {
    dense_buffer(t).ok_or_else(|| err(msg))
}

pub(crate) fn prep_f16_in(t: &Tensor, no_f16: bool, detach: bool) -> Result<Tensor> {
    if detach {
        let _g = no_grad();
        if no_f16 && t.dtype() == DType::F16 { t.detach().to_dtype(DType::F32) } else { Ok(t.detach()) }
    } else if no_f16 && t.dtype() == DType::F16 {
        t.to_dtype(DType::F32)
    } else {
        Ok(t.clone())
    }
}

pub(crate) fn zero_connected(input: &Tensor, name: &'static str, op: &'static str) -> Result<Tensor> {
    let (dev, shape, dt) = (input.device(), input.shape().clone(), input.dtype());
    let out = Tensor::zeros_with([], DType::F32, dev)?;
    Tensor::custom_op(name, &[input], out, move |g| {
        if g.device() != dev {
            return Err(Error::DeviceMismatch { op, lhs: dev, rhs: g.device() });
        }
        Ok(vec![Some(Tensor::zeros_with(&shape, dt, dev)?)])
    })
}

pub(crate) fn check_asg_tensors(
    device: Device,
    asg: &Assignment,
    op: &'static str,
    need_meta: bool,
    need_dense: bool,
) -> Result<()> {
    let d = &asg.desc;
    d.validate().map_err(gpu)?;
    let check_u32 = |name: &str, t: &Tensor, want: &[usize]| -> Result<()> {
        if t.device() != device {
            return Err(Error::DeviceMismatch { op, lhs: device, rhs: t.device() });
        }
        if t.dtype() != DType::U32 {
            return Err(Error::DTypeMismatch { op, expected: DType::U32, got: t.dtype() });
        }
        if t.dims() != want {
            return Err(err(format!("{op}: assignment.{name} shape {:?} != expected {want:?}", t.dims())));
        }
        Ok(())
    };
    if need_dense {
        check_u32("dense", &asg.dense, &[2, d.b, d.a])?;
    }
    if need_meta {
        check_u32("meta", &asg.meta, &[d.meta_words()])?;
    }
    check_u32("picks", &asg.picks, &[d.b, d.g, d.k, 3])?;
    check_u32("slots", &asg.slots, &[d.b, d.g, d.k, 2])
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
    let (box_dtype, cls_dtype) =
        (float_kdt(box_raw.dtype(), "folo_gpu::detect")?, float_kdt(cls_raw.dtype(), "folo_gpu::detect")?);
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
        if g.ignore_boxes.len() != g.ignore_labels.len() {
            return Err(err(format!(
                "image {i}: {} ignore boxes but {} ignore labels",
                g.ignore_boxes.len(),
                g.ignore_labels.len()
            )));
        }
        if let Some(&l) = g.ignore_labels.iter().find(|&&l| l as usize >= nc) {
            return Err(err(format!("image {i}: ignore class {l} >= nc {nc}")));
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
    check_f32("tal.stal_min_px", tal.stal_min_px, tal.stal_min_px >= 0.0, ">= 0")?;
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
        stal_min_px: tal.stal_min_px,
        has_gt_weights: gts.iter().any(|g| g.weights.is_some()),
        box_dtype,
        cls_dtype,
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

fn ignore_regions(d: &DetectDesc, gts: &[ImageGt<'_>]) -> Result<Vec<u32>> {
    let min_size = d.min_box_size;
    let widen = |lo: f32, hi: f32| {
        if hi - lo < min_size {
            let c = (lo + hi) * 0.5;
            (c - min_size * 0.5, c + min_size * 0.5)
        } else {
            (lo, hi)
        }
    };
    let count: usize = gts.iter().map(|g| g.ignore_boxes.len()).sum();
    let words = d.b + 1 + 5 * count;
    if words > u32::MAX as usize {
        return Err(err("too many ignore regions"));
    }
    let mut packed = Vec::with_capacity(words);
    packed.resize(d.b + 1, 0);
    for (i, g) in gts.iter().enumerate() {
        packed[i] = packed.len() as u32;
        for (bx, &lbl) in g.ignore_boxes.iter().zip(g.ignore_labels) {
            let ((x1, x2), (y1, y2)) = (widen(bx[0], bx[2]), widen(bx[1], bx[3]));
            packed.extend([x1.to_bits(), y1.to_bits(), x2.to_bits(), y2.to_bits(), lbl + 1]);
        }
    }
    packed[d.b] = words as u32;
    Ok(packed)
}

/// Static-cache namespace of [`device_targets`].
const TARGETS_NS: u8 = 4;
/// Target batches kept per context. The heads of one step share a batch, so older ones are never read again.
const TARGETS_CAP: usize = 2;

/// One batch's assigner inputs on the device, read-only once written.
struct DeviceTargets {
    meta: Tensor,
    regions: Option<GpuBuffer>,
}

/// The packed anchors, targets, and ignore regions of a batch. Every upload flushes the open command batch, so the
/// heads of one training step share one upload, found by comparing the packed words themselves.
fn device_targets(
    bufs: &Buffers,
    d: &DetectDesc,
    anchors: &AnchorTable<'_>,
    gts: &[ImageGt<'_>],
) -> Result<Arc<DeviceTargets>> {
    let ctx = &bufs.ctx;
    let tail = gt_tail_words(d, gts);
    let regions =
        if gts.iter().any(|g| !g.ignore_boxes.is_empty()) { ignore_regions(d, gts)? } else { vec![] };
    let ordinal = match bufs.device {
        Device::Cpu => 0,
        Device::Gpu(id) => id as u64 + 1,
    };
    let mut key = Vec::with_capacity(6 + 2 * d.a + (tail.len() + regions.len()).div_ceil(2) + 1);
    key.extend([
        ordinal,
        d.a as u64,
        d.b as u64,
        d.g as u64,
        u64::from(d.has_gt_weights),
        regions.len() as u64,
    ]);
    let pair = |lo: u32, hi: u32| u64::from(lo) | u64::from(hi) << 32;
    for (p, s) in anchors.points.iter().zip(anchors.strides) {
        key.extend([pair(p[0].to_bits(), p[1].to_bits()), u64::from(s.to_bits())]);
    }
    for words in [&tail, &regions] {
        key.extend(words.chunks(2).map(|w| pair(w[0], w.get(1).copied().unwrap_or(0))));
    }
    // A captured plan would replay these targets, so reusing them must taint it exactly as uploading them does.
    ctx.record_taint("an upload");
    ctx.cached_static_value(TARGETS_NS, &key, TARGETS_CAP, || {
        let anchor_buf = ctx.cached_anchors(anchors.points, anchors.strides).map_err(gpu)?;
        let anchor_bytes = (d.gt_box_offset() * 4) as u64;
        let meta = ctx.alloc((d.meta_words() * 4).max(4) as u64).map_err(gpu)?;
        ctx.write(&meta, anchor_bytes, bytemuck::cast_slice(&tail)).map_err(gpu)?;
        // Group queue writes before the anchor copy. Uploading after the copy would flush it separately.
        let regions = (!regions.is_empty())
            .then(|| ctx.upload(bytemuck::cast_slice(&regions)).map_err(gpu))
            .transpose()?;
        ctx.copy(&anchor_buf, 0, meta.raw(), 0, anchor_bytes);
        let meta = tensor_from_buffer(bufs.device, DType::U32, [d.meta_words()], meta)?;
        Ok(DeviceTargets { meta, regions })
    })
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
    let targets = device_targets(&bufs, &d, anchors, gts)?;
    let meta = targets.meta.clone();
    let meta_raw = saved_buf(&meta, "target table is not dense")?;
    let (_pd, pd) = bufs.alloc(DType::F32, &[d.b, d.a, 4], false)?;
    let (picks, pick) = bufs.alloc(DType::U32, &[d.b, d.g, d.k, 3], false)?;
    let (_own, own) = bufs.alloc(DType::U32, &[2, d.b, d.a], true)?;
    let (slots, slot) = bufs.alloc(DType::U32, &[d.b, d.g, d.k, 2], false)?;
    let (dense_t, dense_b) = bufs.alloc(DType::U32, &[2, d.b, d.a], targets.regions.is_none())?;
    if let Some(regions) = &targets.regions {
        k::init_ignore(&bufs.ctx, &d, &meta_raw, regions.raw(), &dense_b).map_err(gpu)?;
    }
    let (misc, misc_b) = bufs.alloc(DType::U32, &[4], true)?;
    let (_gt_info, gt_info_b) = if d.stal_min_px > 0.0 && d.slots() > 0 {
        let (t, b) = bufs.alloc(DType::U32, &[d.b, d.g], false)?;
        (Some(t), Some(b))
    } else {
        (None, None)
    };
    k::assign(
        &bufs.ctx,
        &d,
        &box_buf,
        &cls_buf,
        &meta_raw,
        &pd,
        &pick,
        &own,
        &slot,
        &dense_b,
        &misc_b,
        gt_info_b.as_ref(),
    )
    .map_err(gpu)?;
    Ok((bufs, Assignment { desc: d, picks, slots, dense: dense_t, meta, misc }, (bt, box_buf), (ct, cls_buf)))
}

/// `t` in a dtype the device's kernels load: unchanged, or widened to `F32` where `F16` needs `shader-f16`.
fn head_input(t: &Tensor, detach: bool) -> Result<Tensor> {
    prep_f16_in(t, context_for(t.device()).is_some_and(|c| !c.caps().shader_f16), detach)
}

/// Runs the task-aligned assigner on raw head outputs (`box_raw`, `cls_raw`, each `F32` or `F16`) on a folo-gpu device.
pub fn assign(
    box_raw: &Tensor,
    cls_raw: &Tensor,
    anchors: &AnchorTable<'_>,
    gts: &[ImageGt<'_>],
    reg_max: usize,
    tal: &TalSettings,
) -> Result<Assignment> {
    let (box_raw, cls_raw) = (head_input(box_raw, true)?, head_input(cls_raw, true)?);
    Ok(assign_impl(&box_raw, &cls_raw, anchors, gts, reg_max, tal)?.1)
}

/// The dense weights `[nc]` for the classes of `cls_raw`. Their values are not read back from the device.
fn check_class_weights(w: &Tensor, cls_raw: &Tensor) -> Result<Tensor> {
    if w.device() != cls_raw.device() {
        return Err(Error::DeviceMismatch { op: "folo_gpu::detect", lhs: cls_raw.device(), rhs: w.device() });
    }
    let nc = cls_raw.dims().get(1).copied().unwrap_or(0);
    if w.dtype() != DType::F32 || w.dims() != [nc] {
        return Err(err(format!(
            "class weights {:?} {:?} must be F32 [{nc}], one per class",
            w.dtype(),
            w.dims()
        )));
    }
    Ok(dense(&w.detach())?.0)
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
    class_weights: Option<Tensor>,
}

impl Saved {
    fn backward(&self, g: &Tensor) -> Result<Vec<Option<Tensor>>> {
        let d = &self.desc;
        let (_g, gbuf) = prep_upstream_grad(g, self.device, "folo_gpu::detect")?;
        let buf = |t: &Tensor| saved_buf(t, "saved tensor is not dense");
        let bufs = Buffers { ctx: self.ctx.clone(), device: self.device };
        let (dbox, dbox_b) = bufs.alloc(self.box_raw.dtype(), &[d.b, 4 * d.reg_max, d.a], true)?;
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
        let (dcls, dcls_b) = bufs.alloc(self.cls_raw.dtype(), &[d.b, d.nc, d.a], false)?;
        let weights = self.class_weights.as_ref().map(buf).transpose()?;
        let (cls_b, dense_b) = (buf(&self.cls_raw)?, buf(&self.dense)?);
        k::bce_backward(&self.ctx, d, &cls_b, &dense_b, &stats_b, &gbuf, &dcls_b, weights.as_ref())
            .map_err(gpu)?;
        let mut grads = vec![Some(dbox), Some(dcls), None, None, None, None];
        grads.extend(self.class_weights.as_ref().map(|_| None));
        Ok(grads)
    }
}

/// Runs the fused detection loss on a folo-gpu device (`assign` + cls/box/DFL forward + custom backward).
///
/// `box_raw` and `cls_raw` are each `F32` or `F16`. The loss is computed in `F32` either way, and each gradient is
/// rounded to its input's dtype as `Tensor::to_dtype` rounds, so an `F16` head needs no `F32` copy.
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
    detection_loss_weighted(box_raw, cls_raw, anchors, gts, s, None)
}

/// [`detection_loss_with_assignment`] with a weight per class: an `F32` tensor `[nc]` on the device of the outputs,
/// finite and `>= 0`. It multiplies every term of the classification loss of its class, those of objects and of
/// background. The assignment, the box terms and the normaliser do not depend on it.
pub fn detection_loss_weighted(
    box_raw: &Tensor,
    cls_raw: &Tensor,
    anchors: &AnchorTable<'_>,
    gts: &[ImageGt<'_>],
    s: &LossSettings,
    class_weights: Option<&Tensor>,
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
    let (box_raw, cls_raw) = (&head_input(box_raw, false)?, &head_input(cls_raw, false)?);
    let class_weights = class_weights.map(|w| check_class_weights(w, cls_raw)).transpose()?;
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
    let weights_b = class_weights.as_ref().map(raw).transpose()?;
    k::bce_forward(ctx, &d, &cls_buf, &dense_b, &part, &misc_b, weights_b.as_ref()).map_err(gpu)?;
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
        class_weights: class_weights.clone(),
    });
    // The backward pass reads all of these, so a change before it is an error.
    let mut inputs = vec![box_raw, cls_raw, &asg.meta, &asg.picks, &asg.slots, &asg.dense];
    inputs.extend(&class_weights);
    let total = Tensor::custom_op("detection_loss_gpu", &inputs, total, move |g| saved.backward(g))?;
    Ok((DeviceLoss { total, stats: public }, asg))
}

fn check_decoded_ca(decoded: &Tensor, tag: &str) -> Result<(usize, usize, usize, GpuContext)> {
    let [b, rows, a] = *decoded.dims() else {
        return Err(err(format!("{tag}: decoded must be [B, 4 + nc, A], got {:?}", decoded.dims())));
    };
    if rows <= 4 || decoded.dtype() != DType::F32 {
        return Err(err(format!(
            "{tag}: decoded must be f32 [B, 4 + nc, A], got {:?} {:?}",
            decoded.dtype(),
            decoded.dims()
        )));
    }
    let device = decoded.device();
    let ctx = context_for(device).ok_or_else(|| err(format!("{device} is not a folo-gpu device")))?;
    Ok((b, rows - 4, a, ctx))
}

/// Extracts multi-label NMS candidates (`score > conf`) from decoded `[B, 4 + nc, A]` f32 on a folo-gpu device.
pub fn multi_label_candidates(decoded: &Tensor, conf: f32, cap: usize) -> Result<Tensor> {
    let (b, nc, a, ctx) = check_decoded_ca(decoded, "candidates")?;
    let bufs = Buffers { ctx, device: decoded.device() };
    let (_keep, dec) = dense(decoded)?;
    let (out, out_b) = bufs.alloc(DType::U32, &[b, candidate_region_words(cap)], false)?;
    k::multi_label_candidates(&bufs.ctx, &dec, &out_b, b, a, nc, cap, conf).map_err(gpu)?;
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
    let (b, nc, a, ctx) = check_decoded_ca(decoded_ca, "candidates_iou")?;
    if iou_raw.dims() != [b, 1, a] {
        return Err(err(format!("candidates_iou: iou_raw must be [{b}, 1, {a}], got {:?}", iou_raw.dims())));
    }
    let device = decoded_ca.device();
    if iou_raw.device() != device {
        return Err(Error::DeviceMismatch {
            op: "folo_gpu::detect::multi_label_candidates_iou",
            lhs: device,
            rhs: iou_raw.device(),
        });
    }
    let iou_kdt = match iou_raw.dtype() {
        DType::F32 => crate::DType::F32,
        DType::F16 => crate::DType::F16,
        dt => return Err(err(format!("candidates_iou: unsupported iou_raw dtype {dt}"))),
    };
    let bufs = Buffers { ctx, device };
    let ((_kd, dec), (_ki, iou)) = (dense(decoded_ca)?, dense(iou_raw)?);
    let (out, out_b) = bufs.alloc(DType::U32, &[b, candidate_region_words(cap)], false)?;
    k::multi_label_candidates_iou(&bufs.ctx, &dec, &iou, &out_b, b, a, nc, cap, conf_guard, iou_kdt)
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
