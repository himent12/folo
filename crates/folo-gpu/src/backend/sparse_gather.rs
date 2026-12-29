//! Opt-in GPU compact shared-index last-dimension gather with deterministic two-pass bucketed bitmap
//! backward ([`try_gather_last_shared`]) for `SparseQueryRefiner` bilinear sampling.

use folo_core::{DType as CoreDType, Error, Result, Tensor, no_grad};

use super::convert::{Core, elem};
use super::storage::{dense_raw_view, detached_dense_tensor, require_dense_buf};
use super::tensor_from_buffer;
use super::validate::{check_device_eq, check_shape_eq, ctx_ready, storage_bytes_fit};
use crate::kernels::strided;
use crate::profile;

/// Opt-in GPU compact shared-index gather along the last axis: given `x: [B, D, HW]` (`F32`) and
/// compact `idx: [B, E]` (`U32`, shared across all `D` channels), computes
/// `out[b, c, e] = idx[b, e] < HW ? x[b, c, idx[b, e]] : 0.0` (`[B, D, E]`, `F32`) without expanding
/// `idx` to `[B, D, E]`.
///
/// Under `is_grad_enabled() && x.requires_grad()`, attaches a backward node via
/// [`Tensor::custom_op_only_saved`] saving ONLY compact `idx` (never pinning `x` or `out` on the
/// autograd tape) and computes `d_x` deterministically in strictly ascending `e` source order using
/// the two-pass bucketed occupancy bitmap kernel (`gather_last_shared_bwd_mark` +
/// `gather_last_shared_bwd_accum`), eliminating non-deterministic `f32` CAS scatter-add drift.
///
/// Returns `Ok(None)` on CPU or when dtypes/ranks/hardware limits fall outside the kernel contract;
/// returns `Err(DeviceMismatch)` or `Err(ShapeMismatch)` on batch/device mismatches.
pub fn try_gather_last_shared(x: &Tensor, idx: &Tensor) -> Result<Option<Tensor>> {
    const OP: &str = "gather_last_shared";
    const OP_BWD: &str = "gather_last_shared_bwd";

    let dev = x.device();
    check_device_eq(OP, dev, idx.device())?;
    if dev.is_cpu() || x.dtype() != CoreDType::F32 || idx.dtype() != CoreDType::U32 {
        return Ok(None);
    }
    let (Ok((b, d, hw)), Ok((ib, e))) = (x.dims3(), idx.dims2()) else {
        return Ok(None);
    };
    if ib != b {
        return Err(Error::ShapeMismatch { op: OP, lhs: x.shape().clone(), rhs: idx.shape().clone() });
    }
    let track = folo_core::is_grad_enabled() && x.requires_grad();
    let Some(ctx) = ctx_ready(dev, if track { 4 } else { 3 }, false) else { return Ok(None) };

    let (Some(x_elems), Some(y_elems), Some(idx_elems)) = (
        b.checked_mul(d).and_then(|n| n.checked_mul(hw)),
        b.checked_mul(d).and_then(|n| n.checked_mul(e)),
        b.checked_mul(e),
    ) else {
        return Ok(None);
    };
    if x_elems.max(y_elems).max(idx_elems) > u32::MAX as usize {
        return Ok(None);
    }
    let (Some(_), Some(y_bytes), Some(_)) = (
        storage_bytes_fit(&ctx, CoreDType::F32, x_elems),
        storage_bytes_fit(&ctx, CoreDType::F32, y_elems),
        storage_bytes_fit(&ctx, CoreDType::U32, idx_elems),
    ) else {
        return Ok(None);
    };
    if track && x_elems > 0 && e > 0 && strided::gather_last_shared_default_buckets(&ctx, b, hw, e).is_none()
    {
        return Ok(None);
    }

    let (idx_saved, idx_buf) = detached_dense_tensor(&ctx, dev, idx, OP)?;
    let _p = profile::scope(|| format!("gather_last_shared {b}x{d}x{hw} e={e}"));
    let out_buf = ctx.alloc(y_bytes.max(4)).core()?;
    if y_elems == 0 || hw == 0 {
        x.with_view(|xv| -> Result<()> {
            super::validate::check_layout_fits(xv.layout, xv.storage.len(), OP)?;
            super::raw_storage_buf(xv.storage).ok_or_else(|| super::validate::not_supported(OP))?;
            Ok(())
        })?;
        if y_elems > 0 {
            ctx.clear(out_buf.raw(), y_bytes);
        }
    } else {
        x.with_view(|xv| -> Result<()> {
            let xd = dense_raw_view(&ctx, &xv, OP)?;
            strided::gather_last_shared(&ctx, xd.raw(), &idx_buf, (b, d, hw, e), out_buf.raw()).core()
        })?;
    }
    let out = tensor_from_buffer(dev, CoreDType::F32, [b, d, e], out_buf)?;
    if !track {
        return Ok(Some(out));
    }

    let ctx_bwd = ctx.clone();
    let saved = idx_saved.clone();
    Tensor::custom_op_only_saved("gather_last_shared_gpu", &[x], &[&saved], out, move |g| {
        check_device_eq(OP_BWD, dev, g.device())?;
        check_shape_eq(OP_BWD, &[b, d, e], g.shape())?;
        let g_f32 = match g.dtype() {
            CoreDType::F32 => g.detach(),
            CoreDType::F16 => {
                let _ng = no_grad();
                g.detach().to_dtype(CoreDType::F32)?
            }
            dtype => return Err(Error::UnsupportedDType { op: OP_BWD, dtype }),
        };
        let dx_bytes = elem(CoreDType::F32).buffer_bytes(x_elems).core()?;
        let dx_buf = ctx_bwd.alloc(dx_bytes.max(4)).core()?;
        if x_elems > 0 {
            if e == 0 {
                ctx_bwd.clear(dx_buf.raw(), dx_bytes);
            } else {
                let (_g_dense, g_buf) = detached_dense_tensor(&ctx_bwd, dev, &g_f32, OP_BWD)?;
                let ib = require_dense_buf(&idx_saved, OP_BWD)?;
                let _p = profile::scope(|| format!("gather_last_shared_bwd {b}x{d}x{hw} e={e}"));
                strided::gather_last_shared_backward(&ctx_bwd, &g_buf, &ib, (b, d, hw, e), dx_buf.raw())
                    .core()?;
            }
        }
        Ok(vec![Some(tensor_from_buffer(dev, CoreDType::F32, [b, d, hw], dx_buf)?)])
    })
    .map(Some)
}
