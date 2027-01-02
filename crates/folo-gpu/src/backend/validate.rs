//! Shared argument, shape, dtype, device, capability, and storage-preflight validation for [`GpuBackend`].

use folo_core::backend::View;
use folo_core::{DType as CoreDType, Device, Error, Layout, Result, Shape, Tensor, no_grad};

use super::convert::{elem, require_f32};
use super::vision::storage_fits;
use super::{BACKEND_NAME, GpuBackend, context_for, raw_storage_buf, tensor_from_buffer};
use crate::context::GpuContext;
use crate::error::GpuError;
use crate::kernels::layer_norm::{DWB_MIN_CHUNK, DWB_SPLIT_MIN_OUTER};
use crate::kernels::split_k_plan;
use crate::kernels::vision::{DETECT_STATS_ENTROPY, DETECT_STATS_MOMENTS, detect_record_words};
use crate::pool::GpuBuffer;

pub(super) fn is_gpu_float(dt: CoreDType) -> bool {
    matches!(dt, CoreDType::F32 | CoreDType::F16)
}

pub(super) fn work_float_dt(has_f16: bool, dt: CoreDType) -> CoreDType {
    if dt == CoreDType::F16 && !has_f16 { CoreDType::F32 } else { dt }
}

/// Checks both left-to-right (`Shape::numel`) and right-to-left (`contiguous_strides`) products so
/// zero-dim shapes cannot overflow stride math.
pub(super) fn checked_shape_numel(dims: &[usize]) -> Option<usize> {
    let lr = dims.iter().try_fold(1usize, |a, &d| a.checked_mul(d))?;
    let rl = dims.iter().rev().try_fold(1usize, |a, &d| a.checked_mul(d))?;
    (lr == rl).then_some(lr)
}

pub(super) fn cast_grad_owned(t: Tensor, dt: CoreDType) -> Result<Tensor> {
    if t.dtype() == dt {
        Ok(t)
    } else {
        let _ng = no_grad();
        t.to_dtype(dt)
    }
}

pub(super) fn align_grad(g: &Tensor, dt: CoreDType) -> Result<Tensor> {
    cast_grad_owned(g.detach(), dt)
}

pub(super) fn prep_bwd_grad(
    ctx: &GpuContext,
    g: &Tensor,
    dev: Device,
    expected: &[usize],
    op: &'static str,
) -> Result<Tensor> {
    check_device_eq(op, dev, g.device())?;
    check_shape_eq(op, expected, g.shape())?;
    match g.dtype() {
        CoreDType::F32 => Ok(g.detach()),
        CoreDType::F16 if ctx.caps().shader_f16 => Ok(g.detach()),
        CoreDType::F16 => align_grad(g, CoreDType::F32),
        dtype => Err(Error::UnsupportedDType { op, dtype }),
    }
}

pub(super) fn prep_f32_grad(g: &Tensor, dev: Device, expected: &[usize], op: &'static str) -> Result<Tensor> {
    check_device_eq(op, dev, g.device())?;
    check_shape_eq(op, expected, g.shape())?;
    match g.dtype() {
        CoreDType::F32 => Ok(g.detach()),
        CoreDType::F16 => align_grad(g, CoreDType::F32),
        dtype => Err(Error::UnsupportedDType { op, dtype }),
    }
}

pub(super) fn wrap_param_grad(dev: Device, d: usize, target_dt: CoreDType, buf: GpuBuffer) -> Result<Tensor> {
    cast_grad_owned(tensor_from_buffer(dev, CoreDType::F32, [d], buf)?, target_dt)
}

pub(super) fn split_part_fits_with(
    outer: usize,
    d: usize,
    vec4: bool,
    fits_f32: impl Fn(usize) -> bool,
) -> bool {
    if d == 0 {
        return true;
    }
    if !fits_f32(d) {
        return false;
    }
    if outer == 0 {
        return true;
    }
    let units = if vec4 { d / 4 } else { d };
    let col_groups = units.div_ceil(32);
    let (splits, chunk) = split_k_plan(col_groups, outer, DWB_SPLIT_MIN_OUTER, DWB_MIN_CHUNK, usize::MAX);
    let Some(groups) = splits.checked_mul(col_groups) else { return false };
    let Some(su) = splits.checked_mul(units) else { return false };
    let Some(sc) = splits.checked_mul(chunk) else { return false };
    let Some(part_elems) = splits.checked_mul(d) else { return false };
    groups <= u32::MAX as usize && su <= u32::MAX as usize && sc <= u32::MAX as usize && fits_f32(part_elems)
}

pub(super) fn split_part_fits(ctx: &GpuContext, outer: usize, d: usize, vec4: bool) -> bool {
    split_part_fits_with(outer, d, vec4, |elems| storage_bytes_fit(ctx, CoreDType::F32, elems).is_some())
}

pub(super) fn check_gen(op_node: &'static str, t: &Tensor, recorded: u64) -> Result<()> {
    let current = t.storage_write_generation();
    if current != recorded {
        return Err(Error::ModifiedInPlace { op: op_node, recorded, current });
    }
    Ok(())
}

pub(super) fn check_gens(op_node: &'static str, pairs: &[(&Tensor, u64)]) -> Result<()> {
    for &(t, rec) in pairs {
        check_gen(op_node, t, rec)?;
    }
    Ok(())
}

pub(super) fn check_views_dev_dt(
    op: &'static str,
    dev: Device,
    views: &[View<'_>],
    dts: &[CoreDType],
) -> Result<()> {
    assert_eq!(views.len(), dts.len(), "{op}: views/dtypes length mismatch");
    for (v, &dt) in views.iter().zip(dts) {
        check_device_eq(op, dev, v.storage.device())?;
        if v.storage.dtype() != dt {
            return Err(Error::UnsupportedDType { op, dtype: v.storage.dtype() });
        }
    }
    Ok(())
}

pub(super) fn check_views_f32(op: &'static str, dev: Device, views: &[View<'_>]) -> Result<()> {
    for v in views {
        check_device_eq(op, dev, v.storage.device())?;
        if v.storage.dtype() != CoreDType::F32 {
            return Err(Error::UnsupportedDType { op, dtype: v.storage.dtype() });
        }
    }
    Ok(())
}

pub(super) fn check_empty_views(op: &'static str, views: &[View<'_>]) -> Result<()> {
    for v in views {
        check_layout_fits(v.layout, v.storage.len(), op)?;
        raw_storage_buf(v.storage).ok_or_else(|| not_supported(op))?;
    }
    Ok(())
}

pub(super) fn all_storage_fit(ctx: &GpuContext, items: &[(CoreDType, usize)]) -> bool {
    items.iter().all(|&(dt, elems)| storage_bytes_fit(ctx, dt, elems).is_some())
}

pub(super) fn clear_opt_buf(ctx: &GpuContext, buf: &Option<GpuBuffer>, dt: crate::DType, elems: usize) {
    if let Some(b) = buf
        && elems > 0
    {
        ctx.clear(b.raw(), dt.bytes(elems));
    }
}

pub(super) fn not_supported(op: &'static str) -> Error {
    Error::NotSupported { op, backend: BACKEND_NAME }
}

pub(super) fn inv_shape(op: &'static str, shape: &Shape, msg: impl Into<String>) -> Error {
    Error::InvalidShape { op, shape: shape.clone(), msg: msg.into() }
}

pub(super) fn inv_arg(op: &'static str, msg: impl Into<String>) -> Error {
    Error::InvalidArgument { op, msg: msg.into() }
}

pub(super) fn check_float_dt(op: &'static str, dtype: CoreDType) -> Result<()> {
    matches!(dtype, CoreDType::F32 | CoreDType::F16)
        .then_some(())
        .ok_or(Error::UnsupportedDType { op, dtype })
}

pub(super) fn checked_mul_shape(
    op: &'static str,
    shape: &Shape,
    a: usize,
    b: usize,
    msg: &'static str,
) -> Result<usize> {
    a.checked_mul(b).ok_or_else(|| inv_shape(op, shape, msg))
}

pub(super) fn check_shape_eq(op: &'static str, expected: &[usize], actual: &Shape) -> Result<()> {
    (actual.dims() == expected).then_some(()).ok_or_else(|| Error::ShapeMismatch {
        op,
        lhs: Shape::new(expected),
        rhs: actual.clone(),
    })
}

pub(super) fn check_same_shape(op: &'static str, lhs: &Shape, rhs: &Shape) -> Result<()> {
    (lhs == rhs).then_some(()).ok_or_else(|| Error::ShapeMismatch { op, lhs: lhs.clone(), rhs: rhs.clone() })
}

pub(super) fn check_film_shape(op: &'static str, shape: &Shape, n: usize, c: usize) -> Result<()> {
    let dims = shape.dims();
    if dims != [n, c] && dims != [n, c, 1, 1] {
        return Err(Error::ShapeMismatch { op, lhs: Shape::new(&[n, c]), rhs: shape.clone() });
    }
    Ok(())
}

pub(super) fn check_dtype_eq(op: &'static str, expected: CoreDType, got: CoreDType) -> Result<()> {
    (got == expected).then_some(()).ok_or(Error::DTypeMismatch { op, expected, got })
}

pub(super) fn check_device_eq(op: &'static str, expected: Device, actual: Device) -> Result<()> {
    (actual == expected).then_some(()).ok_or(Error::DeviceMismatch { op, lhs: expected, rhs: actual })
}

pub(super) fn check_devices_eq(op: &'static str, expected: Device, others: &[Device]) -> Result<()> {
    for &dev in others {
        check_device_eq(op, expected, dev)?;
    }
    Ok(())
}

pub(super) fn check_dim_in_range(op: &'static str, dim: usize, rank: usize) -> Result<()> {
    (dim < rank).then_some(()).ok_or(Error::DimOutOfRange { op, dim: dim as isize, rank })
}

pub(super) fn check_eps(eps: f32, op: &'static str) -> Result<()> {
    if !eps.is_finite() || eps < 0.0 {
        return Err(inv_arg(op, format!("eps must be finite and >= 0 (got {eps})")));
    }
    Ok(())
}

pub(super) fn check_layout_fits(layout: &Layout, storage_len: usize, op: &'static str) -> Result<()> {
    if !layout.fits(storage_len) {
        return Err(inv_shape(op, layout.shape(), "layout reaches outside its storage"));
    }
    Ok(())
}

pub(super) fn check_gpu_float(ctx: &GpuContext, dt: CoreDType, op: &'static str) -> Result<CoreDType> {
    match dt {
        CoreDType::F32 => Ok(dt),
        CoreDType::F16 if ctx.caps().shader_f16 => Ok(dt),
        _ => Err(Error::UnsupportedDType { op, dtype: dt }),
    }
}

pub(super) fn check_norm_param_float(
    ctx: &GpuContext,
    param_dt: CoreDType,
    x_dt: CoreDType,
    op: &'static str,
) -> Result<()> {
    match param_dt {
        CoreDType::F32 => Ok(()),
        CoreDType::F16 if x_dt == CoreDType::F16 && ctx.caps().shader_f16 => Ok(()),
        CoreDType::F16 => Err(Error::DTypeMismatch { op, expected: CoreDType::F32, got: param_dt }),
        other => Err(Error::UnsupportedDType { op, dtype: other }),
    }
}

pub(super) fn check_min_storage_buffers(ctx: &GpuContext, min: u32, op: &'static str) -> Result<()> {
    (super::ctx_storage_slots(ctx) >= min).then_some(()).ok_or_else(|| not_supported(op))
}

pub(super) fn require_ctx_with_bufs(dev: Device, min_bufs: u32, op: &'static str) -> Result<GpuContext> {
    let ctx = context_for(dev).ok_or_else(|| not_supported(op))?;
    check_min_storage_buffers(&ctx, min_bufs, op)?;
    Ok(ctx)
}

pub(super) fn ctx_ready(dev: Device, min_bufs: u32, need_f16: bool) -> Option<GpuContext> {
    let ctx = context_for(dev)?;
    (super::ctx_storage_slots(&ctx) >= min_bufs && (!need_f16 || ctx.caps().shader_f16)).then_some(ctx)
}

pub(super) fn check_inference_only<'a>(
    op: &'static str,
    tensors: impl IntoIterator<Item = &'a Tensor>,
) -> Result<()> {
    if folo_core::is_grad_enabled() && tensors.into_iter().any(Tensor::requires_grad) {
        return Err(inv_arg(op, "inference only"));
    }
    Ok(())
}

pub(super) fn storage_bytes_fit(ctx: &GpuContext, dt: CoreDType, elems: usize) -> Option<u64> {
    let bytes = elem(dt).buffer_bytes(elems).ok()?;
    storage_fits(ctx, bytes).then_some(bytes)
}

pub(super) fn check_stats_mask(op: &'static str, stats_mask: u32) -> Result<()> {
    if stats_mask > (DETECT_STATS_MOMENTS | DETECT_STATS_ENTROPY) {
        return Err(inv_arg(op, format!("invalid stats_mask {stats_mask}")));
    }
    Ok(())
}

pub(super) fn check_unit_alpha(op: &'static str, name: &str, alpha: f32) -> Result<()> {
    if !alpha.is_finite() || !(0.0..=1.0).contains(&alpha) {
        return Err(inv_arg(op, format!("{name} must be in 0..=1, got {alpha}")));
    }
    Ok(())
}

/// Validates and computes `(row_words, out_bytes)` for `detect_*_with_stats` entry points, enforcing
/// `u32` limits and, when `stats_mask != 0`, storage-buffer binding preflight across the output and all
/// bound `inputs` (returning `Ok(None)` so callers can fall back to compact decode + separate stats).
#[allow(clippy::too_many_arguments)]
pub(super) fn detect_output_plan(
    ctx: &GpuContext,
    op: &'static str,
    err_shape: &Shape,
    limit_msg: &'static str,
    batch: usize,
    items: usize,
    header_words: usize,
    extra_u32_bound: usize,
    check_row_u32: bool,
    stats_mask: u32,
    inputs: &[&Tensor],
) -> Result<Option<(usize, u64)>> {
    let rec_words = detect_record_words(stats_mask);
    let row_words = rec_words.checked_mul(items).and_then(|n| header_words.checked_add(n));
    let total_words = row_words.and_then(|w| batch.checked_mul(w));
    let (row_words, out_bytes) = match (row_words, total_words) {
        (Some(rw), Some(tot))
            if (if check_row_u32 { rw.max(tot) } else { tot }) <= u32::MAX as usize
                && (extra_u32_bound as u64) <= u32::MAX as u64 =>
        {
            match elem(CoreDType::U32).buffer_bytes(tot) {
                Ok(bytes) if stats_mask == 0 || storage_fits(ctx, bytes) => (rw, bytes),
                _ if stats_mask != 0 => return Ok(None),
                Err(e) => return Err(e.into()),
                Ok(bytes) => (rw, bytes),
            }
        }
        _ if stats_mask != 0 => return Ok(None),
        (None, _) | (_, None) => return Err(inv_shape(op, err_shape, "candidate output size overflows")),
        (Some(_), Some(_)) => return Err(GpuError::Limit(limit_msg.into()).into()),
    };
    if stats_mask != 0 && inputs.iter().any(|t| storage_bytes_fit(ctx, t.dtype(), t.numel()).is_none()) {
        return Ok(None);
    }
    Ok(Some((row_words, out_bytes)))
}

impl GpuBackend {
    pub(super) fn check_float(&self, v: &View<'_>, op: &'static str) -> Result<CoreDType> {
        check_gpu_float(&self.ctx, v.storage.dtype(), op)
    }

    pub(super) fn check_view_dt_shape(
        &self,
        v: &View<'_>,
        dt: CoreDType,
        dims: &[usize],
        op: &'static str,
    ) -> Result<()> {
        self.check_views([v], op)?;
        check_dtype_eq(op, dt, v.storage.dtype())?;
        check_shape_eq(op, dims, v.shape())
    }

    pub(super) fn check_norm_param_dtype(
        &self,
        p: &View<'_>,
        x_dtype: CoreDType,
        op: &'static str,
    ) -> Result<()> {
        self.buf(p)?;
        check_norm_param_float(&self.ctx, p.storage.dtype(), x_dtype, op)?;
        self.check_fits(p, op)
    }

    pub(super) fn check_norm_param(
        &self,
        p: &View<'_>,
        x_dtype: CoreDType,
        expected_len: usize,
        op: &'static str,
    ) -> Result<()> {
        self.check_norm_param_dtype(p, x_dtype, op)?;
        check_shape_eq(op, &[expected_len], p.shape())
    }

    pub(super) fn check_matching_grad(
        &self,
        x: &View<'_>,
        grad: &View<'_>,
        dtype: CoreDType,
        op: &'static str,
    ) -> Result<()> {
        self.buf(grad)?;
        check_dtype_eq(op, dtype, grad.storage.dtype())?;
        self.check_fits(grad, op)?;
        check_same_shape(op, x.shape(), grad.shape())
    }

    pub(super) fn check_f32_stats(
        &self,
        stats: &View<'_>,
        expected_len: usize,
        op: &'static str,
        msg: &str,
    ) -> Result<()> {
        self.buf(stats)?;
        require_f32(stats, op)?;
        self.check_fits(stats, op)?;
        (stats.layout.numel() == expected_len).then_some(()).ok_or_else(|| inv_shape(op, stats.shape(), msg))
    }

    pub(super) fn check_norm_views(
        &self,
        x: &View<'_>,
        params: &[Option<&View<'_>>],
        op: &'static str,
    ) -> Result<(usize, usize, CoreDType)> {
        self.buf(x)?;
        let dtype = self.check_float(x, op)?;
        self.check_fits(x, op)?;
        let Some(&d) = x.shape().dims().last() else {
            return Err(inv_shape(op, x.shape(), "needs rank >= 1"));
        };
        if d == 0 {
            return Err(inv_shape(op, x.shape(), "last dimension must be non-zero"));
        }
        for p in params.iter().flatten() {
            self.check_norm_param(p, dtype, d, op)?;
        }
        Ok((x.layout.numel() / d, d, dtype))
    }
}
