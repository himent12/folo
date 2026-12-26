//! Shared argument, shape, dtype, device, capability, and storage-preflight validation for [`GpuBackend`].

use folo_core::{DType as CoreDType, Device, Error, Layout, Result, Shape, Tensor};

use super::convert::elem;
use super::vision::storage_fits;
use super::{BACKEND_NAME, context_for};
use crate::context::GpuContext;
use crate::error::GpuError;
use crate::kernels::vision::{DETECT_STATS_ENTROPY, DETECT_STATS_MOMENTS, detect_record_words};

pub(super) fn check_shape_eq(op: &'static str, expected: &[usize], actual: &Shape) -> Result<()> {
    if actual.dims() != expected {
        return Err(Error::ShapeMismatch { op, lhs: Shape::new(expected), rhs: actual.clone() });
    }
    Ok(())
}

pub(super) fn check_same_shape(op: &'static str, lhs: &Shape, rhs: &Shape) -> Result<()> {
    if lhs != rhs {
        return Err(Error::ShapeMismatch { op, lhs: lhs.clone(), rhs: rhs.clone() });
    }
    Ok(())
}

pub(super) fn check_dtype_eq(op: &'static str, expected: CoreDType, got: CoreDType) -> Result<()> {
    if got != expected {
        return Err(Error::DTypeMismatch { op, expected, got });
    }
    Ok(())
}

pub(super) fn check_device_eq(op: &'static str, expected: Device, actual: Device) -> Result<()> {
    if actual != expected {
        return Err(Error::DeviceMismatch { op, lhs: expected, rhs: actual });
    }
    Ok(())
}

pub(super) fn check_dim_in_range(op: &'static str, dim: usize, rank: usize) -> Result<()> {
    if dim >= rank {
        return Err(Error::DimOutOfRange { op, dim: dim as isize, rank });
    }
    Ok(())
}

pub(super) fn check_eps(eps: f32, op: &'static str) -> Result<()> {
    if !eps.is_finite() || eps < 0.0 {
        return Err(Error::InvalidArgument { op, msg: format!("eps must be finite and >= 0 (got {eps})") });
    }
    Ok(())
}

pub(super) fn check_layout_fits(layout: &Layout, storage_len: usize, op: &'static str) -> Result<()> {
    if !layout.fits(storage_len) {
        return Err(Error::InvalidShape {
            op,
            shape: layout.shape().clone(),
            msg: "layout reaches outside its storage".into(),
        });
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
    if ctx.caps().max_storage_buffers < min {
        return Err(Error::NotSupported { op, backend: BACKEND_NAME });
    }
    Ok(())
}

pub(super) fn require_ctx_with_bufs(dev: Device, min_bufs: u32, op: &'static str) -> Result<GpuContext> {
    let ctx = context_for(dev).ok_or(Error::NotSupported { op, backend: BACKEND_NAME })?;
    check_min_storage_buffers(&ctx, min_bufs, op)?;
    Ok(ctx)
}

pub(super) fn ctx_ready(dev: Device, min_bufs: u32, need_f16: bool) -> Option<GpuContext> {
    let ctx = context_for(dev)?;
    (ctx.caps().max_storage_buffers >= min_bufs && (!need_f16 || ctx.caps().shader_f16)).then_some(ctx)
}

pub(super) fn check_inference_only<'a>(
    op: &'static str,
    tensors: impl IntoIterator<Item = &'a Tensor>,
) -> Result<()> {
    if folo_core::is_grad_enabled() && tensors.into_iter().any(Tensor::requires_grad) {
        return Err(Error::InvalidArgument { op, msg: "inference only".into() });
    }
    Ok(())
}

pub(super) fn storage_bytes_fit(ctx: &GpuContext, dt: CoreDType, elems: usize) -> Option<u64> {
    let bytes = elem(dt).buffer_bytes(elems).ok()?;
    storage_fits(ctx, bytes).then_some(bytes)
}

pub(super) fn check_stats_mask(op: &'static str, stats_mask: u32) -> Result<()> {
    if stats_mask > (DETECT_STATS_MOMENTS | DETECT_STATS_ENTROPY) {
        return Err(Error::InvalidArgument { op, msg: format!("invalid stats_mask {stats_mask}") });
    }
    Ok(())
}

pub(super) fn check_unit_alpha(op: &'static str, name: &str, alpha: f32) -> Result<()> {
    if !alpha.is_finite() || !(0.0..=1.0).contains(&alpha) {
        return Err(Error::InvalidArgument { op, msg: format!("{name} must be in 0..=1, got {alpha}") });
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
        (None, _) | (_, None) => {
            return Err(Error::InvalidShape {
                op,
                shape: err_shape.clone(),
                msg: "candidate output size overflows".into(),
            });
        }
        (Some(_), Some(_)) => return Err(GpuError::Limit(limit_msg.into()).into()),
    };
    if stats_mask != 0 && inputs.iter().any(|t| storage_bytes_fit(ctx, t.dtype(), t.numel()).is_none()) {
        return Ok(None);
    }
    Ok(Some((row_words, out_bytes)))
}
