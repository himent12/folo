//! Vision & detector [`GpuBackend`] op wrappers (`detect_candidates_with_iou`, `peak_suppress`,
//! `peak_suppress_backward`).

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use folo_core::backend::{DetectDecode, View};
use folo_core::{DType as CoreDType, Error, NormAct, Result, Shape, Storage, Tensor};

use super::convert::{Core, elem, kdt, strided_of};
use super::storage::{Dense, OwnedDense, alloc_min4, owned_dense_tensor, strided_row_layout};
use super::validate::{
    check_device_eq, check_dtype_eq, check_eps, check_film_shape, check_gpu_float, check_inference_only,
    check_layout_fits, check_min_storage_buffers, check_norm_param_float, check_shape_eq, check_stats_mask,
    check_unit_alpha, ctx_ready, detect_output_plan, require_ctx_with_bufs, storage_bytes_fit,
};
use super::{BACKEND_NAME, GpuBackend, raw_storage_buf};
use crate::context::GpuContext;
use crate::error::GpuError;
use crate::kernels::peak_suppress::{self, PeakSuppressConfig, PeakSuppressGradOut};
use crate::kernels::pooling;
use crate::kernels::strided;
use crate::kernels::vision::{self, AdagnAct, AdagnActConfig, AdagnFilmBuf, QkRmsNormRope2dConfig};
use crate::pool::GpuBuffer;
use crate::profile;

static STORAGE_PREFLIGHT_CAP: AtomicU64 = AtomicU64::new(0);
static STORAGE_SLOTS_CAP: AtomicU32 = AtomicU32::new(0);

/// Test-only override capping [`effective_storage_limit`] (pass `None` to clear). Returns the previous cap.
#[doc(hidden)]
pub fn set_storage_preflight_cap(cap: Option<u64>) -> Option<u64> {
    let prev = STORAGE_PREFLIGHT_CAP.swap(cap.unwrap_or(0), Ordering::Relaxed);
    (prev > 0).then_some(prev)
}

/// Test-only override capping [`effective_storage_slots`] (pass `None` to clear). Returns the previous cap.
#[doc(hidden)]
pub fn set_storage_slots_cap(cap: Option<u32>) -> Option<u32> {
    let prev = STORAGE_SLOTS_CAP.swap(cap.unwrap_or(0), Ordering::Relaxed);
    (prev > 0).then_some(prev)
}

/// Effective per-stage storage-buffer binding count for `ctx` (honoring any test slots cap).
pub(crate) fn ctx_storage_slots(ctx: &GpuContext) -> u32 {
    let hw = ctx.caps().max_storage_buffers;
    let cap = STORAGE_SLOTS_CAP.load(Ordering::Relaxed);
    if cap > 0 { hw.min(cap) } else { hw }
}

/// Effective per-stage storage-buffer binding count for a `folo-gpu` device (`None` on CPU / unknown device).
pub fn effective_storage_slots(dev: folo_core::Device) -> Option<u32> {
    super::context_for(dev).map(|ctx| ctx_storage_slots(&ctx))
}

/// Effective single-storage-buffer byte ceiling for `ctx` (honoring any test preflight cap).
pub(crate) fn ctx_storage_limit(ctx: &GpuContext) -> u64 {
    let hw = ctx.caps().max_buffer_size.min(ctx.caps().max_storage_buffer_binding_size);
    let cap = STORAGE_PREFLIGHT_CAP.load(Ordering::Relaxed);
    if cap > 0 { hw.min(cap) } else { hw }
}

/// Effective single-storage-buffer byte ceiling for a `folo-gpu` device (`None` on CPU / unknown device).
pub fn effective_storage_limit(dev: folo_core::Device) -> Option<u64> {
    super::context_for(dev).map(|ctx| ctx_storage_limit(&ctx))
}

/// Checks whether a storage buffer of `bytes` fits within `limit` after pool size-class rounding.
pub fn storage_fits_limit(limit: u64, bytes: u64) -> bool {
    crate::memory_budget::aligned_within_limit(bytes.max(4), limit).is_some()
}

/// Checks whether a storage buffer of `bytes` fits within `ctx`'s per-buffer and storage-binding limits.
pub(super) fn storage_fits(ctx: &GpuContext, bytes: u64) -> bool {
    storage_fits_limit(ctx_storage_limit(ctx), bytes)
}

/// Fused single-dispatch 3-stage `5×5` stride-1 pad-2 max-pool-and-concat for SPPF blocks:
/// `[B, C, H, W] -> [B, 4*C, H, W]`, bit-exact with `cat([x, maxpool5(x), maxpool5^2(x), maxpool5^3(x)], dim=1)`.
///
/// Returns `Ok(None)` when gradients are enabled, `x` is not a dense-capable `F32`/`F16` GPU tensor (or `F16`
/// without `shader-f16`), any dimension is zero, the output exceeds `u32` indexing, or the input/fused output
/// exceeds the adapter's storage-buffer binding limit.
pub fn try_sppf_maxpool3(x: &folo_core::Tensor) -> Result<Option<folo_core::Tensor>> {
    const OP: &str = "sppf_maxpool3";
    let dev = x.device();
    let dt = x.dtype();
    if folo_core::is_grad_enabled() || dev.is_cpu() || !matches!(dt, CoreDType::F32 | CoreDType::F16) {
        return Ok(None);
    }
    let Ok((b, c, h, w)) = x.dims4() else { return Ok(None) };
    if b == 0 || c == 0 || h == 0 || w == 0 {
        return Ok(None);
    }
    let Some(out_c) = c.checked_mul(4) else { return Ok(None) };
    let Some(in_elems) = b.checked_mul(c).and_then(|v| v.checked_mul(h)).and_then(|v| v.checked_mul(w))
    else {
        return Ok(None);
    };
    let Some(out_elems) = in_elems.checked_mul(4) else { return Ok(None) };
    if out_elems > u32::MAX as usize {
        return Ok(None);
    }
    let Some(ctx) = ctx_ready(dev, 2, dt == CoreDType::F16) else { return Ok(None) };
    if ctx.caps().max_workgroup_storage < 5824 {
        return Ok(None);
    }
    let (Some(_), Some(out_bytes)) =
        (storage_bytes_fit(&ctx, dt, in_elems), storage_bytes_fit(&ctx, dt, out_elems))
    else {
        return Ok(None);
    };
    let _p = profile::scope(|| format!("sppf_maxpool3 {b}x{c}x{h}x{w} {dt:?}"));
    let xd = owned_dense_tensor(&ctx, x, OP)?;
    let out = ctx.alloc(out_bytes).core()?;
    pooling::sppf_maxpool3(&ctx, xd.raw(), out.raw(), [b, c, h, w], kdt(dt)).core()?;
    super::tensor_from_buffer(dev, dt, [b, out_c, h, w], out).map(Some)
}

/// Fused projection of a nearest-neighbor doubled grid and one or two skips, with
/// bias and SiLU. Returns `None` outside the supported inference
/// layout, when autocast needs to convert F32 inputs, or when a cooperative
/// F16 kernel has priority.
pub fn try_project_upcat2x(
    low: &folo_core::Tensor,
    skip: &folo_core::Tensor,
    detail: Option<&folo_core::Tensor>,
    weight: &folo_core::Tensor,
    bias: &folo_core::Tensor,
) -> Result<Option<folo_core::Tensor>> {
    let dt = low.dtype();
    let dev = low.device();
    if folo_core::is_grad_enabled()
        || dev.is_cpu()
        || (dt == CoreDType::F32 && folo_core::autocast_dtype() == Some(CoreDType::F16))
        || !matches!(dt, CoreDType::F16 | CoreDType::F32)
        || [skip, weight, bias].into_iter().chain(detail).any(|t| t.device() != dev || t.dtype() != dt)
    {
        return Ok(None);
    }
    let Some(p) = vision::Projection::new(
        low.dims(),
        skip.dims(),
        detail.map(|t| t.dims()),
        weight.dims(),
        bias.dims(),
    ) else {
        return Ok(None);
    };
    let Some(ctx) = ctx_ready(dev, 6, dt == CoreDType::F16) else {
        return Ok(None);
    };
    if ctx.caps().max_workgroup_storage < 8256
        || (dt == CoreDType::F16 && ctx.tensor_cores() && !p.prefer_over_coop())
    {
        return Ok(None);
    }
    let [Some(x), Some(s), Some(w), Some(b)] = [low, skip, weight, bias].map(super::dense_buffer) else {
        return Ok(None);
    };
    let d = match detail {
        Some(t) => {
            let Some(buf) = super::dense_buffer(t) else {
                return Ok(None);
            };
            Some(buf)
        }
        None => None,
    };
    let out = ctx.alloc(kdt(dt).bytes(p.batch * p.out * 4 * p.h * p.w)).core()?;
    p.run(&ctx, [&x, &s, d.as_ref().unwrap_or(ctx.dummy()), &w, &b, out.raw()], kdt(dt)).core()?;
    super::tensor_from_buffer(dev, dt, [p.batch, p.out, p.h * 2, p.w * 2], out).map(Some)
}

/// Average two equal-shaped, contiguous GPU predictions in a single dispatch.
/// The input views may occupy different offsets in one allocation. Returns
/// `None` for unsupported layouts, backends, dtypes or gradient recording.
/// F16 values use F32 arithmetic and a single rounding at the output.
pub fn try_forecast_midpoint(
    a: &folo_core::Tensor,
    b: &folo_core::Tensor,
) -> Result<Option<folo_core::Tensor>> {
    let dt = a.dtype();
    let dev = a.device();
    if folo_core::is_grad_enabled()
        || dev.is_cpu()
        || b.device() != dev
        || !matches!(dt, CoreDType::F32 | CoreDType::F16)
        || b.dtype() != dt
        || a.dims() != b.dims()
        || a.numel() == 0
        || !a.is_contiguous()
        || !b.is_contiguous()
    {
        return Ok(None);
    }
    let (Some(ctx), Some(lhs), Some(rhs)) =
        (super::context_for(dev), super::raw_tensor_buf(a), super::raw_tensor_buf(b))
    else {
        return Ok(None);
    };
    let out = ctx.alloc(kdt(dt).bytes(a.numel())).core()?;
    vision::forecast_midpoint(
        &ctx,
        [&lhs, &rhs],
        out.raw(),
        a.numel(),
        [a.layout().offset(), b.layout().offset()],
        kdt(dt),
    )
    .core()?;
    super::tensor_from_buffer(dev, dt, a.shape().clone(), out).map(Some)
}

/// Clamp and smooth GPU predictions `[B, 3, H, W]` using local contrast. Pull
/// colors toward the nearest RGB sample in the last frame of `[B, 3 * L, H, W]`
/// with motion-dependent strength. F32 and F16 storage, F32 arithmetic.
/// This inference-only operation rejects differentiable inputs while recording gradients.
pub fn color_feedback(raw: &folo_core::Tensor, history: &folo_core::Tensor) -> Result<folo_core::Tensor> {
    rgb_feedback::<false>(raw, history)
}

/// Apply the learned temporal correction to RGB predictions on the GPU.
/// Uses the last two frames of NCHW history, repeating the latest when L = 1.
/// This inference-only kernel accepts F32 and F16 storage with F32 arithmetic.
pub fn motion_feedback(raw: &folo_core::Tensor, history: &folo_core::Tensor) -> Result<folo_core::Tensor> {
    rgb_feedback::<true>(raw, history)
}

fn rgb_feedback<const MOTION: bool>(
    raw: &folo_core::Tensor,
    history: &folo_core::Tensor,
) -> Result<folo_core::Tensor> {
    let op = if MOTION { "motion_feedback" } else { "color_feedback" };
    let unsupported = || Error::NotSupported { op, backend: BACKEND_NAME };
    let dev = raw.device();
    let dt = raw.dtype();
    check_device_eq(op, dev, history.device())?;
    if !matches!(dt, CoreDType::F16 | CoreDType::F32) {
        return Err(Error::UnsupportedDType { op, dtype: dt });
    }
    check_dtype_eq(op, dt, history.dtype())?;
    check_inference_only(op, [raw, history])?;
    let (b, cc, h, w) = history.dims4()?;
    check_shape_eq(op, &[b, 3, h, w], raw.shape())?;
    let ctx = super::context_for(dev).ok_or_else(unsupported)?;
    let x = raw.contiguous()?;
    let prev = history.contiguous()?;
    let out = ctx.alloc(kdt(dt).bytes(x.numel())).core()?;
    vision::rgb_feedback::<MOTION>(
        &ctx,
        &super::raw_tensor_buf(&x).ok_or_else(unsupported)?,
        &super::raw_tensor_buf(&prev).ok_or_else(unsupported)?,
        out.raw(),
        [b, cc, h, w],
        [x.layout().offset(), prev.layout().offset()],
        kdt(dt),
    )
    .core()?;
    super::tensor_from_buffer(dev, dt, [b, 3, h, w], out)
}

fn film_gpu_tensor(
    ctx: &GpuContext,
    t: &Tensor,
    batch: usize,
    channels: usize,
    op: &'static str,
) -> Result<(OwnedDense, usize, usize)> {
    t.with_view(|v| {
        let src = raw_storage_buf(v.storage).ok_or(Error::NotSupported { op, backend: BACKEND_NAME })?;
        check_layout_fits(v.layout, v.storage.len(), op)?;
        if let Some((off, row_stride)) = strided_row_layout(&v, batch, channels, v.layout.strides()[1], false)
        {
            return Ok((OwnedDense::Existing(src.clone()), off, row_stride));
        }
        let dt = v.storage.dtype();
        let out = alloc_min4(ctx, dt, v.layout.numel())?;
        strided::gather_strided(ctx, elem(dt), src, &strided_of(v.layout), out.raw()).core()?;
        Ok((OwnedDense::Owned(out), 0, channels))
    })
}

fn adagn_film_buf<'a>(
    prepared: &'a Option<(OwnedDense, usize, usize)>,
    tensor: Option<&Tensor>,
) -> Option<AdagnFilmBuf<'a>> {
    prepared.as_ref().zip(tensor).map(|((b, offset, row_stride), t)| AdagnFilmBuf {
        buf: b.raw(),
        dtype: kdt(t.dtype()),
        offset: *offset,
        row_stride: *row_stride,
    })
}

/// Single-dispatch, WebGPU-portable fused `GroupNorm + optional AdaGN/FiLM + optional GELU/SiLU`
/// over GPU NCHW `[B, C, H, W]` tensors (`F32` or `F16` storage, `F32` accumulation).
///
/// Computes `act(((x - mean) * rsqrt(var + eps) * gamma + beta) * (1 + film_scale) + film_shift)`
/// with zero stats-buffer allocation and zero subgroup requirements. Accepts contiguous `[B, C]` /
/// `[B, C, 1, 1]` or zero-copy row-strided `[B, 2 * C]` `narrow` FiLM slices, and replays cleanly under
/// [`super::ForwardPlans`].
///
/// This inference-only entry point rejects differentiable inputs while recording gradients.
#[allow(clippy::too_many_arguments)]
pub fn group_norm_film_act(
    x: &folo_core::Tensor,
    num_groups: usize,
    gamma: Option<&folo_core::Tensor>,
    beta: Option<&folo_core::Tensor>,
    film_scale: Option<&folo_core::Tensor>,
    film_shift: Option<&folo_core::Tensor>,
    eps: f32,
    act: NormAct,
) -> Result<folo_core::Tensor> {
    const OP: &str = "group_norm_film_act";
    let dev = x.device();
    let ctx = require_ctx_with_bufs(dev, 6, OP)?;
    let dt = check_gpu_float(&ctx, x.dtype(), OP)?;
    check_eps(eps, OP)?;
    check_inference_only(OP, [x].into_iter().chain(gamma).chain(beta).chain(film_scale).chain(film_shift))?;
    let (batch, channels, height, width) = x.dims4().map_err(|_| Error::InvalidShape {
        op: OP,
        shape: x.shape().clone(),
        msg: "expected NCHW [B, C, H, W]".into(),
    })?;
    if num_groups == 0 || channels == 0 || !channels.is_multiple_of(num_groups) || height == 0 || width == 0 {
        return Err(Error::InvalidArgument {
            op: OP,
            msg: format!(
                "invalid NCHW/groups (B={batch}, C={channels}, H={height}, W={width}, G={num_groups})"
            ),
        });
    }
    let check_opt_dt = |t: &Tensor| -> Result<()> {
        check_device_eq(OP, dev, t.device())?;
        check_norm_param_float(&ctx, t.dtype(), dt, OP)
    };
    for p in [gamma, beta].into_iter().flatten() {
        check_opt_dt(p)?;
        check_shape_eq(OP, &[channels], p.shape())?;
    }
    for f in [film_scale, film_shift].into_iter().flatten() {
        check_opt_dt(f)?;
        check_film_shape(OP, f.shape(), batch, channels)?;
    }

    let _p = profile::scope(|| {
        format!("adagn_act {batch}x{channels}x{height}x{width} g={num_groups} {act:?} {dt:?}")
    });
    let (xd, gd, bd) = (
        owned_dense_tensor(&ctx, x, OP)?,
        gamma.map(|t| owned_dense_tensor(&ctx, t, OP)).transpose()?,
        beta.map(|t| owned_dense_tensor(&ctx, t, OP)).transpose()?,
    );
    let (fsd, fbd) = (
        film_scale.map(|t| film_gpu_tensor(&ctx, t, batch, channels, OP)).transpose()?,
        film_shift.map(|t| film_gpu_tensor(&ctx, t, batch, channels, OP)).transpose()?,
    );
    let out = ctx.alloc(elem(dt).buffer_bytes(x.numel()).core()?).core()?;
    let adagn_act = match act {
        NormAct::None => AdagnAct::None,
        NormAct::Gelu => AdagnAct::Gelu,
        NormAct::Silu => AdagnAct::Silu,
    };
    vision::group_norm_film_act(
        &ctx,
        xd.raw(),
        gd.as_ref().zip(gamma).map(|(b, t)| (b.raw(), kdt(t.dtype()))),
        bd.as_ref().zip(beta).map(|(b, t)| (b.raw(), kdt(t.dtype()))),
        adagn_film_buf(&fsd, film_scale),
        adagn_film_buf(&fbd, film_shift),
        out.raw(),
        AdagnActConfig { batch, channels, height, width, num_groups, eps, act: adagn_act, dtype: kdt(dt) },
    )
    .core()?;
    super::tensor_from_buffer(dev, dt, [batch, channels, height, width], out)
}

/// Single-dispatch, WebGPU-portable fused `QK-RMSNorm + 2-D spatial RoPE` over GPU `[B, H, T, D]`
/// tensors (`T = grid_h * grid_w`, `D >= 4` divisible by 4, `F32` or `F16` storage, `F32` accumulation).
///
/// Matches `folo_nn::RmsNorm` (`weight: Option<[D]>`, `eps`) followed by `folo_nn::RoPE2d`
/// (`cos_h`/`sin_h`: `[>= grid_h, D/4]`, `cos_w`/`sin_w`: `[>= grid_w, D/4]`) in one compute dispatch
/// with 7 storage bindings (`<= 8` WebGPU baseline) and zero subgroup requirements. Replays cleanly under
/// [`super::ForwardPlans`].
///
/// This inference-only entry point rejects differentiable inputs while recording gradients.
#[allow(clippy::too_many_arguments)]
pub fn qk_rmsnorm_rope2d(
    x: &folo_core::Tensor,
    weight: Option<&folo_core::Tensor>,
    cos_h: &folo_core::Tensor,
    sin_h: &folo_core::Tensor,
    cos_w: &folo_core::Tensor,
    sin_w: &folo_core::Tensor,
    grid_h: usize,
    grid_w: usize,
    eps: f32,
) -> Result<folo_core::Tensor> {
    const OP: &str = "qk_rmsnorm_rope2d";
    let dev = x.device();
    let ctx = require_ctx_with_bufs(dev, 7, OP)?;
    let x_dt = check_gpu_float(&ctx, x.dtype(), OP)?;
    check_eps(eps, OP)?;
    check_inference_only(OP, [x, cos_h, sin_h, cos_w, sin_w].into_iter().chain(weight))?;
    let (batch, heads, seq_len, head_dim) = x.dims4().map_err(|_| Error::InvalidShape {
        op: OP,
        shape: x.shape().clone(),
        msg: "expected [B, H, T, D]".into(),
    })?;
    if head_dim < 4 || !head_dim.is_multiple_of(4) {
        return Err(Error::InvalidArgument {
            op: OP,
            msg: format!("head_dim must be >= 4 and divisible by 4, got {head_dim}"),
        });
    }
    if grid_h.checked_mul(grid_w) != Some(seq_len) {
        return Err(Error::InvalidShape {
            op: OP,
            shape: x.shape().clone(),
            msg: format!("sequence length {seq_len} != grid_h * grid_w ({grid_h} * {grid_w})"),
        });
    }
    let q = head_dim / 4;
    let w_dt = if let Some(w) = weight {
        check_device_eq(OP, dev, w.device())?;
        let dt = check_gpu_float(&ctx, w.dtype(), OP)?;
        check_shape_eq(OP, &[head_dim], w.shape())?;
        dt
    } else {
        CoreDType::F32
    };
    let table_dt = check_gpu_float(&ctx, cos_h.dtype(), OP)?;
    for (t, min_rows) in [(cos_h, grid_h), (sin_h, grid_h), (cos_w, grid_w), (sin_w, grid_w)] {
        check_device_eq(OP, dev, t.device())?;
        check_dtype_eq(OP, table_dt, t.dtype())?;
        let dims = t.dims();
        if dims.len() != 2 || dims[0] < min_rows || dims[1] != q {
            return Err(Error::InvalidShape {
                op: OP,
                shape: t.shape().clone(),
                msg: format!("expected RoPE2d table [>={min_rows}, {q}]"),
            });
        }
    }

    let _p =
        profile::scope(|| format!("qk_rmsnorm_rope2d {batch}x{heads}x{grid_h}x{grid_w}x{head_dim} {x_dt:?}"));
    let dense = |t| owned_dense_tensor(&ctx, t, OP);
    let (xd, wd, chd, shd, cwd, swd) = (
        dense(x)?,
        weight.map(dense).transpose()?,
        dense(cos_h)?,
        dense(sin_h)?,
        dense(cos_w)?,
        dense(sin_w)?,
    );
    let out = ctx.alloc(elem(x_dt).buffer_bytes(x.numel()).core()?).core()?;
    vision::qk_rmsnorm_rope2d(
        &ctx,
        xd.raw(),
        wd.as_ref().map(OwnedDense::raw),
        chd.raw(),
        shd.raw(),
        cwd.raw(),
        swd.raw(),
        out.raw(),
        QkRmsNormRope2dConfig {
            batch,
            heads,
            grid_h,
            grid_w,
            head_dim,
            eps,
            x_dtype: kdt(x_dt),
            w_dtype: kdt(w_dt),
            table_dtype: kdt(table_dt),
        },
    )
    .core()?;
    super::tensor_from_buffer(dev, x_dt, [batch, heads, seq_len, head_dim], out)
}

fn check_detect_decode_params(op: &'static str, p: &DetectDecode) -> Result<()> {
    if p.reg_max == 0 || p.num_classes == 0 {
        return Err(Error::InvalidArgument {
            op,
            msg: format!("reg_max and num_classes must be non-zero ({p:?})"),
        });
    }
    Ok(())
}

fn check_detect_head_dtypes(
    op: &'static str,
    box_dt: CoreDType,
    cls_dt: CoreDType,
    anchors_dt: CoreDType,
    iou_dt: Option<CoreDType>,
) -> Result<()> {
    check_dtype_eq(op, box_dt, cls_dt)?;
    check_dtype_eq(op, CoreDType::F32, anchors_dt)?;
    if let Some(dt) = iou_dt {
        check_dtype_eq(op, box_dt, dt)?;
    }
    Ok(())
}

fn validate_detect_head_shapes(
    op: &'static str,
    box_shape: &Shape,
    cls_shape: &Shape,
    iou_shape: Option<&Shape>,
    anchors_shape: &Shape,
    p: &DetectDecode,
) -> Result<(usize, usize, usize)> {
    let inv_shape = |msg: String| Error::InvalidShape { op, shape: box_shape.clone(), msg };
    let box_ch =
        p.reg_max.checked_mul(4).ok_or_else(|| inv_shape(format!("4 * reg_max overflows ({p:?})")))?;
    let [b, r, a] = *box_shape.dims() else {
        return Err(inv_shape("expected [B, 4 * reg_max, A]".into()));
    };
    if a == 0 || r != box_ch {
        return Err(inv_shape(format!("expected [{b}, {box_ch}, A] with A > 0")));
    }
    check_shape_eq(op, &[b, p.num_classes, a], cls_shape)?;
    check_shape_eq(op, &[3, a], anchors_shape)?;
    if let Some(iou) = iou_shape {
        check_shape_eq(op, &[b, 1, a], iou)?;
    }
    Ok((b, a, box_ch))
}

fn checked_detect_max_in(
    op: &'static str,
    box_shape: &Shape,
    b: usize,
    a: usize,
    num_classes: usize,
    box_ch: usize,
) -> Result<usize> {
    let inv_shape = |msg: &str| Error::InvalidShape { op, shape: box_shape.clone(), msg: msg.into() };
    let ba = b.checked_mul(a).ok_or_else(|| inv_shape("batch * anchors overflows"))?;
    ba.checked_mul(num_classes.max(box_ch)).ok_or_else(|| inv_shape("head input size overflows"))
}

/// Decode raw detection-head outputs into `U32 [B, 1 + W·A]` candidate records on a `folo-gpu` device,
/// optionally fusing `iou_raw` (`iou_alpha` in `0..=1`) and packing inline DFL side moments
/// (`DETECT_STATS_MOMENTS`) and/or mean 4-side Shannon entropy (`DETECT_STATS_ENTROPY`) into each
/// `detect_record_words(stats_mask)`-word record in one single-pass dispatch.
///
/// Returns `Ok(None)` when `box_raw` is not on a `folo-gpu` device, lacks 5 storage buffers, uses `F16`
/// without `shader-f16`, or when `stats_mask != 0` and the wider output or bound input buffer exceeds the
/// adapter's storage-buffer binding limit (allowing callers to fall back to compact 7-word decode + `dfl_stats`).
#[allow(clippy::too_many_arguments)]
pub fn detect_candidates_with_stats(
    box_raw: &Tensor,
    cls_raw: &Tensor,
    iou_raw: Option<&Tensor>,
    anchors: &Tensor,
    p: &DetectDecode,
    iou_alpha: f32,
    stats_mask: u32,
) -> Result<Option<Tensor>> {
    const OP: &str = "detect_candidates";
    let dev = box_raw.device();
    let box_dt = box_raw.dtype();
    let Some(ctx) = ctx_ready(dev, 5, box_dt == CoreDType::F16) else { return Ok(None) };

    check_unit_alpha(OP, "iou_alpha", iou_alpha)?;
    check_stats_mask(OP, stats_mask)?;
    check_detect_decode_params(OP, p)?;
    for t in [cls_raw, anchors].into_iter().chain(iou_raw) {
        check_device_eq(OP, dev, t.device())?;
    }
    if !matches!(box_dt, CoreDType::F32 | CoreDType::F16) {
        return Err(Error::UnsupportedDType { op: OP, dtype: box_dt });
    }
    check_detect_head_dtypes(OP, box_dt, cls_raw.dtype(), anchors.dtype(), iou_raw.map(Tensor::dtype))?;
    let (b, a, box_ch) = validate_detect_head_shapes(
        OP,
        box_raw.shape(),
        cls_raw.shape(),
        iou_raw.map(Tensor::shape),
        anchors.shape(),
        p,
    )?;
    let max_in = checked_detect_max_in(OP, box_raw.shape(), b, a, p.num_classes, box_ch)?;
    let use_iou = iou_raw.filter(|_| iou_alpha > 0.0);
    let input_buf = [box_raw, cls_raw, anchors, use_iou.unwrap_or(anchors)];
    let inputs = &input_buf[..3 + usize::from(use_iou.is_some())];
    let Some((row_words, out_bytes)) = detect_output_plan(
        &ctx,
        OP,
        box_raw.shape(),
        "detect_candidates: head too large",
        b,
        a,
        1,
        max_in,
        false,
        stats_mask,
        inputs,
    )?
    else {
        return Ok(None);
    };

    let backend = GpuBackend::new(ctx, dev);
    // Hold one deduplicated read lock per distinct `StorageCell` across gather and dispatch so
    // views sharing a cell never self-deadlock and no borrowed input buffer can be replaced mid-dispatch.
    let out = Tensor::with_views(inputs, |views| -> Result<GpuBuffer> {
        backend.check_views(views, OP)?;
        let (bv, cv, av, iv) = (views[0], views[1], views[2], views.get(3).copied());
        let out = backend.ctx.alloc(out_bytes.max(4)).core()?;
        backend.encode_detect_candidates(
            &bv,
            &cv,
            iv.as_ref(),
            &av,
            out.raw(),
            b,
            a,
            p,
            iou_alpha,
            stats_mask,
            box_dt,
        )?;
        Ok(out)
    })?;
    super::tensor_from_buffer(dev, CoreDType::U32, [b, row_words], out).map(Some)
}

impl GpuBackend {
    #[allow(clippy::too_many_arguments)]
    fn encode_detect_candidates(
        &self,
        box_raw: &View<'_>,
        cls_raw: &View<'_>,
        use_iou: Option<&View<'_>>,
        anchors: &View<'_>,
        out: &wgpu::Buffer,
        b: usize,
        a: usize,
        p: &DetectDecode,
        iou_alpha: f32,
        stats_mask: u32,
        box_dt: CoreDType,
    ) -> Result<()> {
        let _p = profile::scope(|| {
            format!(
                "detect_candidates {b}x{a} nc={} iou={} stats={stats_mask}",
                p.num_classes,
                use_iou.is_some() as u8
            )
        });
        let (bd, cd, ad) = (self.dense(box_raw)?, self.dense(cls_raw)?, self.dense(anchors)?);
        let id = use_iou.map(|iv| self.dense(iv)).transpose()?;
        vision::detect_candidates_with_iou_stats(
            &self.ctx,
            bd.raw(),
            cd.raw(),
            id.as_ref().map(Dense::raw),
            ad.raw(),
            out,
            b,
            a,
            p.num_classes,
            p.reg_max,
            p.conf,
            if use_iou.is_some() { iou_alpha } else { 0.0 },
            stats_mask,
            kdt(box_dt),
        )
        .core()
    }

    pub(super) fn run_detect_candidates(
        &self,
        box_raw: View<'_>,
        cls_raw: View<'_>,
        iou_raw: Option<View<'_>>,
        anchors: View<'_>,
        p: &DetectDecode,
        iou_alpha: f32,
    ) -> Result<Storage> {
        let stats_mask = 0;
        const OP: &str = "detect_candidates";
        check_min_storage_buffers(&self.ctx, 5, OP)?;
        check_unit_alpha(OP, "iou_alpha", iou_alpha)?;
        check_stats_mask(OP, stats_mask)?;
        self.check_views([&box_raw, &cls_raw, &anchors].into_iter().chain(iou_raw.as_ref()), OP)?;
        let box_dt = self.check_float(&box_raw, OP)?;
        check_detect_head_dtypes(
            OP,
            box_dt,
            cls_raw.storage.dtype(),
            anchors.storage.dtype(),
            iou_raw.as_ref().map(|v| v.storage.dtype()),
        )?;
        check_detect_decode_params(OP, p)?;
        let (b, a, box_ch) = validate_detect_head_shapes(
            OP,
            box_raw.shape(),
            cls_raw.shape(),
            iou_raw.as_ref().map(View::shape),
            anchors.shape(),
            p,
        )?;
        let rec_words = vision::detect_record_words(stats_mask);
        let words = rec_words
            .checked_mul(a)
            .and_then(|n| n.checked_add(1))
            .and_then(|row| b.checked_mul(row))
            .ok_or_else(|| Error::InvalidShape {
                op: OP,
                shape: box_raw.shape().clone(),
                msg: "candidate output size overflows".into(),
            })?;
        let max_in = checked_detect_max_in(OP, box_raw.shape(), b, a, p.num_classes, box_ch)?;
        if (words as u64).max(max_in as u64) > u32::MAX as u64 {
            return Err(GpuError::Limit("detect_candidates: head too large".into()).into());
        }
        let use_iou = iou_raw.filter(|_| iou_alpha > 0.0);
        self.alloc_wrap(CoreDType::U32, words, |out| {
            self.encode_detect_candidates(
                &box_raw,
                &cls_raw,
                use_iou.as_ref(),
                &anchors,
                out,
                b,
                a,
                p,
                iou_alpha,
                stats_mask,
                box_dt,
            )
        })
    }

    fn validate_peak_suppress(
        &self,
        cls: &View<'_>,
        alpha_raw: &View<'_>,
        gate_logit: &View<'_>,
        op: &'static str,
    ) -> Result<(PeakSuppressConfig, CoreDType, CoreDType, CoreDType)> {
        self.check_views([cls, alpha_raw, gate_logit], op)?;
        let (cls_dt, alpha_dt, gate_dt) =
            (self.check_float(cls, op)?, self.check_float(alpha_raw, op)?, self.check_float(gate_logit, op)?);
        let [b, c, h, w] = *cls.shape().dims() else {
            return Err(Error::InvalidShape {
                op,
                shape: cls.shape().clone(),
                msg: "expected NCHW [B, C, H, W]".into(),
            });
        };
        check_shape_eq(op, &[c], alpha_raw.shape())?;
        check_shape_eq(op, &[b, 1, h, w], gate_logit.shape())?;
        Ok((
            PeakSuppressConfig {
                b,
                c,
                h,
                w,
                cls_dtype: kdt(cls_dt),
                alpha_dtype: kdt(alpha_dt),
                gate_dtype: kdt(gate_dt),
            },
            cls_dt,
            alpha_dt,
            gate_dt,
        ))
    }

    pub(super) fn run_peak_suppress(
        &self,
        cls: View<'_>,
        alpha_raw: View<'_>,
        gate_logit: View<'_>,
    ) -> Result<Storage> {
        const OP: &str = "peak_suppress";
        check_min_storage_buffers(&self.ctx, 4, OP)?;
        let (cfg, cls_dt, _, _) = self.validate_peak_suppress(&cls, &alpha_raw, &gate_logit, OP)?;
        let _p =
            profile::scope(|| format!("peak_suppress {}x{}x{}x{} {cls_dt:?}", cfg.b, cfg.c, cfg.h, cfg.w));
        self.alloc_wrap_nonempty(cls_dt, cls.layout.numel(), |out| {
            let (cd, ad, gd) = (self.dense(&cls)?, self.dense(&alpha_raw)?, self.dense(&gate_logit)?);
            peak_suppress::peak_suppress_forward(&self.ctx, cd.raw(), ad.raw(), gd.raw(), out, cfg).core()
        })
    }

    pub(super) fn run_peak_suppress_backward(
        &self,
        cls: View<'_>,
        alpha_raw: View<'_>,
        gate_logit: View<'_>,
        grad: View<'_>,
        need: [bool; 3],
    ) -> Result<[Option<Storage>; 3]> {
        const OP: &str = "peak_suppress_backward";
        check_min_storage_buffers(&self.ctx, 5, OP)?;
        let (cfg, cls_dt, _, gate_dt) = self.validate_peak_suppress(&cls, &alpha_raw, &gate_logit, OP)?;
        self.check_views([&grad], OP)?;
        let grad_dt = self.check_float(&grad, OP)?;
        check_shape_eq(OP, cls.shape().dims(), grad.shape())?;
        let (total, gate_n) = (cls.layout.numel(), gate_logit.layout.numel());
        let _p = profile::scope(|| {
            format!("peak_suppress_bwd {}x{}x{}x{} {cls_dt:?}/{grad_dt:?}", cfg.b, cfg.c, cfg.h, cfg.w)
        });
        let dc_buf = self.alloc_opt(need[0], cls_dt, total)?;
        let da_buf = self.alloc_opt(need[1], CoreDType::F32, cfg.c)?;
        let dg_buf = self.alloc_opt(need[2], gate_dt, gate_n)?;
        if need.iter().any(|&v| v) {
            let (cd, ad, gd, dyd) =
                (self.dense(&cls)?, self.dense(&alpha_raw)?, self.dense(&gate_logit)?, self.dense(&grad)?);
            let out = PeakSuppressGradOut {
                d_cls: dc_buf.as_ref().map(|b| b.raw()),
                d_alpha: da_buf.as_ref().map(|b| b.raw()),
                d_gate: dg_buf.as_ref().map(|b| b.raw()),
            };
            peak_suppress::peak_suppress_backward(
                &self.ctx,
                cd.raw(),
                ad.raw(),
                gd.raw(),
                dyd.raw(),
                kdt(grad_dt),
                out,
                cfg,
            )
            .core()?;
        }
        Ok([
            dc_buf.map(|b| self.wrap(cls_dt, total, b)),
            da_buf.map(|b| self.wrap(CoreDType::F32, cfg.c, b)),
            dg_buf.map(|b| self.wrap(gate_dt, gate_n, b)),
        ])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn storage_limit_preflight_guards_sppf_and_wide_inline_records() {
        let webgpu_128m = 128 * 1024 * 1024u64;
        // 64 MiB SPPF input fits on its own, but fused 4*C output (256 MiB) exceeds 128 MiB -> fallback.
        let in_64m = elem(CoreDType::F32).buffer_bytes(16 * 1024 * 1024).unwrap();
        let out_256m = elem(CoreDType::F32).buffer_bytes(64 * 1024 * 1024).unwrap();
        assert!(storage_fits_limit(webgpu_128m, in_64m));
        assert!(!storage_fits_limit(webgpu_128m, out_256m));
        // 16 MiB input -> 64 MiB fused output fits cleanly.
        assert!(storage_fits_limit(
            webgpu_128m,
            elem(CoreDType::F32).buffer_bytes(16 * 1024 * 1024).unwrap()
        ));

        // Wide 16-word inline DFL records for a large batch can exceed 128 MiB while 7-word compact fits.
        let (b, a) = (256usize, 8400usize);
        let compact_bytes = elem(CoreDType::U32).buffer_bytes(b * (1 + 7 * a)).unwrap();
        let wide_bytes = elem(CoreDType::U32).buffer_bytes(b * (1 + 16 * a)).unwrap();
        assert!(storage_fits_limit(webgpu_128m, compact_bytes));
        assert!(!storage_fits_limit(webgpu_128m, wide_bytes));
    }
}
