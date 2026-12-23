//! Vision & detector [`GpuBackend`] op wrappers (`detect_candidates_with_iou`, `peak_suppress`,
//! `peak_suppress_backward`).

use std::sync::atomic::{AtomicU64, Ordering};

use folo_core::backend::{DetectDecode, View};
use folo_core::{DType as CoreDType, Error, NormAct, Result, Shape, Storage};

use super::convert::{Core, elem, kdt, strided_of};
use super::norm::check_norm_float;
use super::{BACKEND_NAME, GpuBackend};
use crate::context::GpuContext;
use crate::error::GpuError;
use crate::kernels::peak_suppress::{self, PeakSuppressConfig, PeakSuppressGradOut};
use crate::kernels::pooling;
use crate::kernels::strided;
use crate::kernels::vision::{self, AdagnAct, AdagnActConfig, AdagnFilmBuf, QkRmsNormRope2dConfig};
use crate::pool::GpuBuffer;
use crate::profile;

fn check_shape_eq(op: &'static str, expected: &[usize], actual: &Shape) -> Result<()> {
    if actual.dims() != expected {
        return Err(Error::ShapeMismatch { op, lhs: Shape::new(expected), rhs: actual.clone() });
    }
    Ok(())
}

static STORAGE_PREFLIGHT_CAP: AtomicU64 = AtomicU64::new(0);

/// Test-only override capping [`effective_storage_limit`] (pass `None` to clear). Returns the previous cap.
#[doc(hidden)]
pub fn set_storage_preflight_cap(cap: Option<u64>) -> Option<u64> {
    let prev = STORAGE_PREFLIGHT_CAP.swap(cap.unwrap_or(0), Ordering::Relaxed);
    (prev > 0).then_some(prev)
}

/// Effective single-storage-buffer byte ceiling for `ctx` (honoring any test preflight cap).
pub(super) fn ctx_storage_limit(ctx: &GpuContext) -> u64 {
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
    let Some(ctx) = super::context_for(dev) else { return Ok(None) };
    if ctx.caps().max_storage_buffers < 2
        || ctx.caps().max_workgroup_storage < 5824
        || (dt == CoreDType::F16 && !ctx.caps().shader_f16)
    {
        return Ok(None);
    }
    let (Ok(in_bytes), Ok(out_bytes)) = (elem(dt).buffer_bytes(in_elems), elem(dt).buffer_bytes(out_elems))
    else {
        return Ok(None);
    };
    if !storage_fits(&ctx, in_bytes) || !storage_fits(&ctx, out_bytes) {
        return Ok(None);
    }
    let _p = profile::scope(|| format!("sppf_maxpool3 {b}x{c}x{h}x{w} {dt:?}"));
    let xd = dense_gpu_tensor(&ctx, x, OP)?;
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
    let Some(ctx) = super::context_for(dev) else {
        return Ok(None);
    };
    if ctx.caps().max_storage_buffers < 6
        || ctx.caps().max_workgroup_storage < 8256
        || (dt == CoreDType::F16 && (!ctx.caps().shader_f16 || (ctx.tensor_cores() && !p.prefer_over_coop())))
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
    if history.device() != dev {
        return Err(Error::DeviceMismatch { op, lhs: dev, rhs: history.device() });
    }
    if !matches!(dt, CoreDType::F16 | CoreDType::F32) {
        return Err(Error::UnsupportedDType { op, dtype: dt });
    }
    if history.dtype() != dt {
        return Err(Error::DTypeMismatch { op, expected: dt, got: history.dtype() });
    }
    if folo_core::is_grad_enabled() && (raw.requires_grad() || history.requires_grad()) {
        return Err(Error::InvalidArgument { op, msg: "inference only".into() });
    }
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

enum OwnedOrRaw {
    Existing(wgpu::Buffer),
    Dense(GpuBuffer),
}

impl OwnedOrRaw {
    fn raw(&self) -> &wgpu::Buffer {
        match self {
            Self::Existing(b) => b,
            Self::Dense(b) => b.raw(),
        }
    }
}

fn check_gpu_float(ctx: &GpuContext, dt: CoreDType, op: &'static str) -> Result<()> {
    match dt {
        CoreDType::F32 => Ok(()),
        CoreDType::F16 if ctx.caps().shader_f16 => Ok(()),
        _ => Err(Error::UnsupportedDType { op, dtype: dt }),
    }
}

fn dense_gpu_tensor(ctx: &GpuContext, t: &folo_core::Tensor, op: &'static str) -> Result<OwnedOrRaw> {
    t.with_view(|v| {
        let src = super::raw_storage_buf(v.storage)
            .ok_or_else(|| Error::NotSupported { op, backend: BACKEND_NAME })?;
        if !v.layout.fits(v.storage.len()) {
            return Err(Error::InvalidShape {
                op,
                shape: v.layout.shape().clone(),
                msg: "layout reaches outside its storage".into(),
            });
        }
        if (v.layout.is_contiguous() && v.layout.offset() == 0) || v.layout.numel() == 0 {
            return Ok(OwnedOrRaw::Existing(src.clone()));
        }
        let dt = v.storage.dtype();
        let out = ctx.alloc(elem(dt).buffer_bytes(v.layout.numel()).core()?).core()?;
        strided::gather_strided(ctx, elem(dt), src, &strided_of(v.layout), out.raw()).core()?;
        Ok(OwnedOrRaw::Dense(out))
    })
}

fn film_gpu_tensor(
    ctx: &GpuContext,
    t: &folo_core::Tensor,
    batch: usize,
    channels: usize,
    op: &'static str,
) -> Result<(OwnedOrRaw, usize, usize)> {
    t.with_view(|v| {
        let src = super::raw_storage_buf(v.storage)
            .ok_or_else(|| Error::NotSupported { op, backend: BACKEND_NAME })?;
        if !v.layout.fits(v.storage.len()) {
            return Err(Error::InvalidShape {
                op,
                shape: v.layout.shape().clone(),
                msg: "layout reaches outside its storage".into(),
            });
        }
        if batch == 0 {
            return Ok((OwnedOrRaw::Existing(src.clone()), 0, channels));
        }
        let st = v.layout.strides();
        let (s_b, s_c) = (st[0], st[1]);
        let off = v.layout.offset();
        let row_stride = if batch > 1 { s_b } else { 0 };
        let span = (batch - 1)
            .checked_mul(row_stride)
            .and_then(|s| s.checked_add(channels))
            .and_then(|s| s.checked_add(off));
        if (channels == 1 || s_c == 1) && span.is_some_and(|s| s < (1usize << 31)) {
            return Ok((OwnedOrRaw::Existing(src.clone()), off, row_stride));
        }
        let dt = v.storage.dtype();
        let out = ctx.alloc(elem(dt).buffer_bytes(v.layout.numel()).core()?).core()?;
        strided::gather_strided(ctx, elem(dt), src, &strided_of(v.layout), out.raw()).core()?;
        Ok((OwnedOrRaw::Dense(out), 0, channels))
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
    let ctx = super::context_for(dev).ok_or(Error::NotSupported { op: OP, backend: BACKEND_NAME })?;
    if ctx.caps().max_storage_buffers < 6 {
        return Err(Error::NotSupported { op: OP, backend: BACKEND_NAME });
    }
    let dt = x.dtype();
    check_gpu_float(&ctx, dt, OP)?;
    if !eps.is_finite() || eps < 0.0 {
        return Err(Error::InvalidArgument {
            op: OP,
            msg: format!("eps must be finite and >= 0 (got {eps})"),
        });
    }
    if folo_core::is_grad_enabled()
        && [x]
            .into_iter()
            .chain(gamma)
            .chain(beta)
            .chain(film_scale)
            .chain(film_shift)
            .any(|t| t.requires_grad())
    {
        return Err(Error::InvalidArgument { op: OP, msg: "inference only".into() });
    }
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
    let check_opt_dt = |t: &folo_core::Tensor| -> Result<()> {
        if t.device() != dev {
            return Err(Error::DeviceMismatch { op: OP, lhs: dev, rhs: t.device() });
        }
        match t.dtype() {
            CoreDType::F32 => Ok(()),
            CoreDType::F16 if dt == CoreDType::F16 && ctx.caps().shader_f16 => Ok(()),
            CoreDType::F16 => Err(Error::DTypeMismatch { op: OP, expected: CoreDType::F32, got: t.dtype() }),
            other => Err(Error::UnsupportedDType { op: OP, dtype: other }),
        }
    };
    for p in [gamma, beta].into_iter().flatten() {
        check_opt_dt(p)?;
        check_shape_eq(OP, &[channels], p.shape())?;
    }
    for f in [film_scale, film_shift].into_iter().flatten() {
        check_opt_dt(f)?;
        let dims = f.dims();
        if dims != [batch, channels] && dims != [batch, channels, 1, 1] {
            return Err(Error::ShapeMismatch {
                op: OP,
                lhs: Shape::new(&[batch, channels]),
                rhs: f.shape().clone(),
            });
        }
    }

    let _p = profile::scope(|| {
        format!("adagn_act {batch}x{channels}x{height}x{width} g={num_groups} {act:?} {dt:?}")
    });
    let xd = dense_gpu_tensor(&ctx, x, OP)?;
    let gd = gamma.map(|t| dense_gpu_tensor(&ctx, t, OP)).transpose()?;
    let bd = beta.map(|t| dense_gpu_tensor(&ctx, t, OP)).transpose()?;
    let fsd = film_scale.map(|t| film_gpu_tensor(&ctx, t, batch, channels, OP)).transpose()?;
    let fbd = film_shift.map(|t| film_gpu_tensor(&ctx, t, batch, channels, OP)).transpose()?;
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
        fsd.as_ref().zip(film_scale).map(|((b, offset, row_stride), t)| AdagnFilmBuf {
            buf: b.raw(),
            dtype: kdt(t.dtype()),
            offset: *offset,
            row_stride: *row_stride,
        }),
        fbd.as_ref().zip(film_shift).map(|((b, offset, row_stride), t)| AdagnFilmBuf {
            buf: b.raw(),
            dtype: kdt(t.dtype()),
            offset: *offset,
            row_stride: *row_stride,
        }),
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
    let ctx = super::context_for(dev).ok_or(Error::NotSupported { op: OP, backend: BACKEND_NAME })?;
    if ctx.caps().max_storage_buffers < 7 {
        return Err(Error::NotSupported { op: OP, backend: BACKEND_NAME });
    }
    let x_dt = x.dtype();
    check_gpu_float(&ctx, x_dt, OP)?;
    if !eps.is_finite() || eps < 0.0 {
        return Err(Error::InvalidArgument {
            op: OP,
            msg: format!("eps must be finite and >= 0 (got {eps})"),
        });
    }
    if folo_core::is_grad_enabled()
        && [x, cos_h, sin_h, cos_w, sin_w].into_iter().chain(weight).any(|t| t.requires_grad())
    {
        return Err(Error::InvalidArgument { op: OP, msg: "inference only".into() });
    }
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
        if w.device() != dev {
            return Err(Error::DeviceMismatch { op: OP, lhs: dev, rhs: w.device() });
        }
        check_gpu_float(&ctx, w.dtype(), OP)?;
        check_shape_eq(OP, &[head_dim], w.shape())?;
        w.dtype()
    } else {
        CoreDType::F32
    };
    let table_dt = cos_h.dtype();
    check_gpu_float(&ctx, table_dt, OP)?;
    for (t, min_rows) in [(cos_h, grid_h), (sin_h, grid_h), (cos_w, grid_w), (sin_w, grid_w)] {
        if t.device() != dev {
            return Err(Error::DeviceMismatch { op: OP, lhs: dev, rhs: t.device() });
        }
        if t.dtype() != table_dt {
            return Err(Error::DTypeMismatch { op: OP, expected: table_dt, got: t.dtype() });
        }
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
    let xd = dense_gpu_tensor(&ctx, x, OP)?;
    let wd = weight.map(|t| dense_gpu_tensor(&ctx, t, OP)).transpose()?;
    let chd = dense_gpu_tensor(&ctx, cos_h, OP)?;
    let shd = dense_gpu_tensor(&ctx, sin_h, OP)?;
    let cwd = dense_gpu_tensor(&ctx, cos_w, OP)?;
    let swd = dense_gpu_tensor(&ctx, sin_w, OP)?;
    let out = ctx.alloc(elem(x_dt).buffer_bytes(x.numel()).core()?).core()?;
    vision::qk_rmsnorm_rope2d(
        &ctx,
        xd.raw(),
        wd.as_ref().map(OwnedOrRaw::raw),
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
    box_raw: &folo_core::Tensor,
    cls_raw: &folo_core::Tensor,
    iou_raw: Option<&folo_core::Tensor>,
    anchors: &folo_core::Tensor,
    p: &DetectDecode,
    iou_alpha: f32,
    stats_mask: u32,
) -> Result<Option<folo_core::Tensor>> {
    const OP: &str = "detect_candidates";
    let dev = box_raw.device();
    let Some(ctx) = super::context_for(dev) else { return Ok(None) };
    let box_dt = box_raw.dtype();
    if ctx.caps().max_storage_buffers < 5 || (box_dt == CoreDType::F16 && !ctx.caps().shader_f16) {
        return Ok(None);
    }
    let inv_arg = |msg: String| Error::InvalidArgument { op: OP, msg };
    let inv_shape = |msg: String| Error::InvalidShape { op: OP, shape: box_raw.shape().clone(), msg };
    let check_dt = |t: &folo_core::Tensor, expected: CoreDType| -> Result<()> {
        if t.dtype() != expected {
            Err(Error::DTypeMismatch { op: OP, expected, got: t.dtype() })
        } else {
            Ok(())
        }
    };

    if !iou_alpha.is_finite() || !(0.0..=1.0).contains(&iou_alpha) {
        return Err(inv_arg(format!("iou_alpha must be in 0..=1, got {iou_alpha}")));
    }
    if stats_mask > (vision::DETECT_STATS_MOMENTS | vision::DETECT_STATS_ENTROPY) {
        return Err(inv_arg(format!("invalid stats_mask {stats_mask}")));
    }
    if p.reg_max == 0 || p.num_classes == 0 {
        return Err(inv_arg(format!("reg_max and num_classes must be non-zero ({p:?})")));
    }
    for t in [cls_raw, anchors].into_iter().chain(iou_raw) {
        if t.device() != dev {
            return Err(Error::DeviceMismatch { op: OP, lhs: dev, rhs: t.device() });
        }
    }
    if !matches!(box_dt, CoreDType::F32 | CoreDType::F16) {
        return Err(Error::UnsupportedDType { op: OP, dtype: box_dt });
    }
    check_dt(cls_raw, box_dt)?;
    check_dt(anchors, CoreDType::F32)?;
    if let Some(iou) = iou_raw {
        check_dt(iou, box_dt)?;
    }
    let box_ch =
        p.reg_max.checked_mul(4).ok_or_else(|| inv_shape(format!("4 * reg_max overflows ({p:?})")))?;
    let [b, r, a] = *box_raw.dims() else {
        return Err(inv_shape("expected [B, 4 * reg_max, A]".into()));
    };
    if a == 0 || r != box_ch {
        return Err(inv_shape(format!("expected [{b}, {box_ch}, A] with A > 0")));
    }
    check_shape_eq(OP, &[b, p.num_classes, a], cls_raw.shape())?;
    check_shape_eq(OP, &[3, a], anchors.shape())?;
    if let Some(iou) = iou_raw {
        check_shape_eq(OP, &[b, 1, a], iou.shape())?;
    }

    let rec_words = vision::detect_record_words(stats_mask);
    let row_words = rec_words.checked_mul(a).and_then(|n| n.checked_add(1));
    let words = row_words.and_then(|row| b.checked_mul(row));
    let ba = b.checked_mul(a).ok_or_else(|| inv_shape("batch * anchors overflows".into()))?;
    let max_in = ba
        .checked_mul(p.num_classes.max(box_ch))
        .ok_or_else(|| inv_shape("head input size overflows".into()))?;
    let use_iou = iou_raw.filter(|_| iou_alpha > 0.0);
    let (row_words, out_bytes) = match words {
        Some(w) if w <= u32::MAX as usize && (max_in as u64) <= u32::MAX as u64 => {
            match elem(CoreDType::U32).buffer_bytes(w) {
                Ok(bytes) if stats_mask == 0 || storage_fits(&ctx, bytes) => (row_words.unwrap(), bytes),
                _ if stats_mask != 0 => return Ok(None),
                Err(e) => return Err(e.into()),
                Ok(bytes) => (row_words.unwrap(), bytes),
            }
        }
        _ if stats_mask != 0 => return Ok(None),
        None => return Err(inv_shape("candidate output size overflows".into())),
        Some(_) => return Err(GpuError::Limit("detect_candidates: head too large".into()).into()),
    };
    if stats_mask != 0 {
        for t in [box_raw, cls_raw, anchors].into_iter().chain(use_iou) {
            let Ok(bytes) = elem(t.dtype()).buffer_bytes(t.numel()) else { return Ok(None) };
            if !storage_fits(&ctx, bytes) {
                return Ok(None);
            }
        }
    }

    let _p = profile::scope(|| {
        format!(
            "detect_candidates {b}x{a} nc={} iou={} stats={stats_mask}",
            p.num_classes,
            use_iou.is_some() as u8
        )
    });
    let backend = GpuBackend::new(ctx, dev);
    // Hold one deduplicated read lock per distinct `StorageCell` across gather and dispatch so
    // views sharing a cell never self-deadlock and no borrowed input buffer can be replaced mid-dispatch.
    let inputs: Vec<&folo_core::Tensor> = [box_raw, cls_raw, anchors].into_iter().chain(use_iou).collect();
    let out = folo_core::Tensor::with_views(&inputs, |views| -> Result<GpuBuffer> {
        let (bv, cv, av, iv) = (views[0], views[1], views[2], views.get(3).copied());
        for v in [bv, cv, av].into_iter().chain(iv) {
            backend.buf(&v)?;
            backend.check_fits(&v, OP)?;
        }
        let (bd, cd, ad) = (backend.dense(&bv)?, backend.dense(&cv)?, backend.dense(&av)?);
        let id = iv.as_ref().map(|v| backend.dense(v)).transpose()?;
        let out = backend.ctx.alloc(out_bytes.max(4)).core()?;
        vision::detect_candidates_with_iou_stats(
            &backend.ctx,
            bd.raw(),
            cd.raw(),
            id.as_ref().map(|d| d.raw()),
            ad.raw(),
            out.raw(),
            b,
            a,
            p.num_classes,
            p.reg_max,
            p.conf,
            if iv.is_some() { iou_alpha } else { 0.0 },
            stats_mask,
            kdt(box_dt),
        )
        .core()?;
        Ok(out)
    })?;
    super::tensor_from_buffer(dev, CoreDType::U32, [b, row_words], out).map(Some)
}

impl GpuBackend {
    pub(super) fn run_detect_candidates(
        &self,
        box_raw: View<'_>,
        cls_raw: View<'_>,
        iou_raw: Option<View<'_>>,
        anchors: View<'_>,
        p: &DetectDecode,
        iou_alpha: f32,
    ) -> Result<Storage> {
        self.run_detect_candidates_stats(box_raw, cls_raw, iou_raw, anchors, p, iou_alpha, 0)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_detect_candidates_stats(
        &self,
        box_raw: View<'_>,
        cls_raw: View<'_>,
        iou_raw: Option<View<'_>>,
        anchors: View<'_>,
        p: &DetectDecode,
        iou_alpha: f32,
        stats_mask: u32,
    ) -> Result<Storage> {
        const OP: &str = "detect_candidates";
        let inv_arg = |msg: String| Error::InvalidArgument { op: OP, msg };
        let inv_shape = |msg: String| Error::InvalidShape { op: OP, shape: box_raw.shape().clone(), msg };
        let check_dt = |v: &View<'_>, expected: CoreDType| -> Result<()> {
            if v.storage.dtype() != expected {
                Err(Error::DTypeMismatch { op: OP, expected, got: v.storage.dtype() })
            } else {
                Ok(())
            }
        };

        if self.ctx.caps().max_storage_buffers < 5 {
            return Err(Error::NotSupported { op: OP, backend: BACKEND_NAME });
        }
        if !iou_alpha.is_finite() || !(0.0..=1.0).contains(&iou_alpha) {
            return Err(inv_arg(format!("iou_alpha must be in 0..=1, got {iou_alpha}")));
        }
        if stats_mask > (vision::DETECT_STATS_MOMENTS | vision::DETECT_STATS_ENTROPY) {
            return Err(inv_arg(format!("invalid stats_mask {stats_mask}")));
        }
        for v in [&box_raw, &cls_raw, &anchors].into_iter().chain(iou_raw.as_ref()) {
            self.buf(v)?;
            self.check_fits(v, OP)?;
        }
        let box_dt = check_norm_float(self, &box_raw, OP)?;
        check_dt(&cls_raw, box_dt)?;
        check_dt(&anchors, CoreDType::F32)?;
        if let Some(iv) = &iou_raw {
            check_dt(iv, box_dt)?;
        }
        if p.reg_max == 0 || p.num_classes == 0 {
            return Err(inv_arg(format!("reg_max and num_classes must be non-zero ({p:?})")));
        }
        let box_ch =
            p.reg_max.checked_mul(4).ok_or_else(|| inv_shape(format!("4 * reg_max overflows ({p:?})")))?;
        let [b, r, a] = *box_raw.shape().dims() else {
            return Err(inv_shape("expected [B, 4 * reg_max, A]".into()));
        };
        if a == 0 || r != box_ch {
            return Err(inv_shape(format!("expected [{b}, {box_ch}, A] with A > 0")));
        }
        check_shape_eq(OP, &[b, p.num_classes, a], cls_raw.shape())?;
        check_shape_eq(OP, &[3, a], anchors.shape())?;
        if let Some(iv) = &iou_raw {
            check_shape_eq(OP, &[b, 1, a], iv.shape())?;
        }
        let rec_words = vision::detect_record_words(stats_mask);
        let words = rec_words
            .checked_mul(a)
            .and_then(|n| n.checked_add(1))
            .and_then(|row| b.checked_mul(row))
            .ok_or_else(|| inv_shape("candidate output size overflows".into()))?;
        let ba = b.checked_mul(a).ok_or_else(|| inv_shape("batch * anchors overflows".into()))?;
        let max_in = ba
            .checked_mul(p.num_classes.max(box_ch))
            .ok_or_else(|| inv_shape("head input size overflows".into()))?;
        if (words as u64).max(max_in as u64) > u32::MAX as u64 {
            return Err(GpuError::Limit("detect_candidates: head too large".into()).into());
        }
        let use_iou = iou_raw.filter(|_| iou_alpha > 0.0);
        let _p = profile::scope(|| {
            format!(
                "detect_candidates {b}x{a} nc={} iou={} stats={stats_mask}",
                p.num_classes,
                use_iou.is_some() as u8
            )
        });
        self.alloc_wrap(CoreDType::U32, words, |out| {
            let (bd, cd, ad) = (self.dense(&box_raw)?, self.dense(&cls_raw)?, self.dense(&anchors)?);
            let id = use_iou.as_ref().map(|iv| self.dense(iv)).transpose()?;
            vision::detect_candidates_with_iou_stats(
                &self.ctx,
                bd.raw(),
                cd.raw(),
                id.as_ref().map(|d| d.raw()),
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
        })
    }

    fn validate_peak_suppress(
        &self,
        cls: &View<'_>,
        alpha_raw: &View<'_>,
        gate_logit: &View<'_>,
        op: &'static str,
    ) -> Result<(PeakSuppressConfig, CoreDType, CoreDType, CoreDType)> {
        for v in [cls, alpha_raw, gate_logit] {
            self.buf(v)?;
            self.check_fits(v, op)?;
        }
        let (cls_dt, alpha_dt, gate_dt) = (
            check_norm_float(self, cls, op)?,
            check_norm_float(self, alpha_raw, op)?,
            check_norm_float(self, gate_logit, op)?,
        );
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
        if self.ctx.caps().max_storage_buffers < 4 {
            return Err(Error::NotSupported { op: OP, backend: BACKEND_NAME });
        }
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
        if self.ctx.caps().max_storage_buffers < 5 {
            return Err(Error::NotSupported { op: OP, backend: BACKEND_NAME });
        }
        let (cfg, cls_dt, _, gate_dt) = self.validate_peak_suppress(&cls, &alpha_raw, &gate_logit, OP)?;
        self.buf(&grad)?;
        self.check_fits(&grad, OP)?;
        let grad_dt = check_norm_float(self, &grad, OP)?;
        check_shape_eq(OP, cls.shape().dims(), grad.shape())?;
        let (total, gate_n) = (cls.layout.numel(), gate_logit.layout.numel());
        let _p = profile::scope(|| {
            format!("peak_suppress_bwd {}x{}x{}x{} {cls_dt:?}/{grad_dt:?}", cfg.b, cfg.c, cfg.h, cfg.w)
        });
        let dc_buf = need[0].then(|| self.alloc(cls_dt, total)).transpose()?;
        let da_buf = need[1].then(|| self.alloc(CoreDType::F32, cfg.c)).transpose()?;
        let dg_buf = need[2].then(|| self.alloc(gate_dt, gate_n)).transpose()?;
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
