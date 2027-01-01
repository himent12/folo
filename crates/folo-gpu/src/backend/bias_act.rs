//! High-level differentiable GPU tensor wrapper for fused `bias + GELU/SiLU + output cast`
//! ([`try_bias_act`]).
//!
//! Supports both inference (`no_grad`, `ForwardPlans`) and differentiable training
//! (`is_grad_enabled()`, saving only compact native-dtype `x` and optional `bias` via
//! [`Tensor::custom_op_only_saved`], zero intermediate `x + bias` buffer, deterministic split-K
//! `F32` `d_bias` with zero floating-point atomics, max 5 storage buffers for full WebGPU baseline
//! compatibility).

use folo_core::{DType as CoreDType, Device, Error, Result, Tensor, no_grad};

use super::convert::{Core, kdt};
use super::storage::{OwnedDense, alloc_poison_min4, owned_dense_tensor};
use super::tensor_from_buffer;
use super::validate::{check_device_eq, check_shape_eq, ctx_ready, storage_bytes_fit};
use crate::context::GpuContext;
use crate::kernels::bias_act::{
    BiasAct, BiasActBwdConfig, BiasActFwdConfig, bias_act_backward, bias_act_forward,
};
use crate::kernels::layer_norm::{DWB_MIN_CHUNK, DWB_SPLIT_MIN_OUTER};
use crate::kernels::split_k_plan;
use crate::pool::GpuBuffer;
use crate::profile;

pub(super) fn is_gpu_float(dt: CoreDType) -> bool {
    matches!(dt, CoreDType::F32 | CoreDType::F16)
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
        CoreDType::F16 => {
            let _ng = no_grad();
            g.detach().to_dtype(CoreDType::F32)
        }
        dtype => Err(Error::UnsupportedDType { op, dtype }),
    }
}

pub(super) fn wrap_param_grad(dev: Device, d: usize, target_dt: CoreDType, buf: GpuBuffer) -> Result<Tensor> {
    let t = tensor_from_buffer(dev, CoreDType::F32, [d], buf)?;
    if target_dt == CoreDType::F32 {
        Ok(t)
    } else {
        let _ng = no_grad();
        t.to_dtype(target_dt)
    }
}

fn split_part_fits_with(outer: usize, d: usize, vec4: bool, fits_f32: impl Fn(usize) -> bool) -> bool {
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

fn split_part_fits(ctx: &GpuContext, outer: usize, d: usize, vec4: bool) -> bool {
    split_part_fits_with(outer, d, vec4, |elems| storage_bytes_fit(ctx, CoreDType::F32, elems).is_some())
}

/// Fused differentiable `y = cast(act(f32(x) + f32(bias)))` over GPU tensors `[..., D]` with optional
/// 1-D `[D]` `bias` and `act ∈ {BiasAct::Gelu, BiasAct::Silu}`.
///
/// - Collapses `bias_add + cast + gelu/silu` into 1 forward dispatch with zero intermediate `x + bias`
///   buffer, saving only native-dtype `x` (and optional `bias`) on the autograd tape.
/// - Backward reads `g` and `x` once to compute optional `d_x` (in `x.dtype()`) alongside deterministic
///   split-K `F32` `d_bias` (cast once to `bias.dtype()` if `F16`), using at most 5 storage buffers
///   (100% WebGPU baseline compatible, zero subgroups, zero floating-point atomics).
/// - Under `!is_grad_enabled()` (or detached inputs), attaches no autograd node for direct
///   `ForwardPlans` capture & bit-exact replay.
/// - Returns `Ok(None)` when any operand or adapter constraint falls outside the fused kernel (e.g.,
///   CPU, `F16` without `shader-f16`, mismatched shapes/devices, or storage limits), letting callers
///   fall back cleanly to composite ops.
pub fn try_bias_act(
    x: &Tensor,
    bias: Option<&Tensor>,
    act: BiasAct,
    out_dtype: CoreDType,
) -> Result<Option<Tensor>> {
    const OP: &str = "bias_act_fwd";
    const OP_NODE: &str = "bias_act_gpu";
    const OP_BWD: &str = "bias_act_bwd";

    let dev = x.device();
    let x_dt = x.dtype();
    if dev.is_cpu() || x.rank() < 1 || !is_gpu_float(x_dt) || !is_gpu_float(out_dtype) {
        return Ok(None);
    }
    let x_dims = x.dims();
    let d = x_dims[x_dims.len() - 1];
    let Some(outer) = x_dims[..x_dims.len() - 1].iter().try_fold(1usize, |a, &v| a.checked_mul(v)) else {
        return Ok(None);
    };
    if let Some(b) = bias
        && (b.device() != dev || !is_gpu_float(b.dtype()) || b.dims() != [d])
    {
        return Ok(None);
    }
    let grad_on = folo_core::is_grad_enabled();
    let need_x = grad_on && x.requires_grad();
    let need_b = grad_on && bias.is_some_and(Tensor::requires_grad);
    let track = need_x || need_b;

    let need_f16 = x_dt == CoreDType::F16
        || out_dtype == CoreDType::F16
        || bias.is_some_and(|b| b.dtype() == CoreDType::F16);
    let min_bufs = if need_b {
        5
    } else if need_x {
        4
    } else {
        3
    };
    let Some(ctx) = ctx_ready(dev, min_bufs, need_f16) else { return Ok(None) };
    let Some(total) = outer.checked_mul(d) else { return Ok(None) };
    let vec4 = d.is_multiple_of(4);
    let units = if vec4 { d / 4 } else { d };
    if outer.checked_mul(units).is_none_or(|n| n > u32::MAX as usize) {
        return Ok(None);
    }
    if storage_bytes_fit(&ctx, x_dt, total).is_none()
        || storage_bytes_fit(&ctx, out_dtype, total).is_none()
        || bias.is_some_and(|b| storage_bytes_fit(&ctx, b.dtype(), d).is_none())
    {
        return Ok(None);
    }
    if need_b && !split_part_fits(&ctx, outer, d, vec4) {
        return Ok(None);
    }

    let _p = profile::scope(|| format!("bias_act_fwd {act:?} {outer}x{d} {x_dt:?}->{out_dtype:?}"));
    let y_buf = alloc_poison_min4(&ctx, out_dtype, total)?;
    if total > 0 {
        let xd = owned_dense_tensor(&ctx, x, OP)?;
        let bd = bias
            .map(|b| -> Result<_> { Ok((owned_dense_tensor(&ctx, b, OP)?, kdt(b.dtype()))) })
            .transpose()?;
        bias_act_forward(
            &ctx,
            xd.raw(),
            bd.as_ref().map(|(b, dt)| (b.raw(), *dt)),
            y_buf.raw(),
            BiasActFwdConfig { outer, d, act, x_dtype: kdt(x_dt), y_dtype: kdt(out_dtype) },
        )
        .core()?;
    }

    let x_shape = x.shape().clone();
    let out = tensor_from_buffer(dev, out_dtype, x_shape.clone(), y_buf)?;
    if !track {
        return Ok(Some(out));
    }

    let has_b = bias.is_some();
    let mut inputs: Vec<&Tensor> = Vec::with_capacity(2);
    inputs.push(x);
    if let Some(b) = bias {
        inputs.push(b);
    }
    let saved = inputs.clone();
    let x_saved = x.detach();
    let b_saved = bias.map(Tensor::detach);
    let b_dt = bias.map(Tensor::dtype);
    let ctx_bwd = ctx.clone();

    Tensor::custom_op_only_saved(OP_NODE, &inputs, &saved, out, move |g| {
        let g_work = prep_bwd_grad(&ctx_bwd, g, dev, x_shape.dims(), OP_BWD)?;
        let g_dt = g_work.dtype();
        let dx_buf = need_x.then(|| alloc_poison_min4(&ctx_bwd, x_dt, total)).transpose()?;
        let db_buf = need_b.then(|| alloc_poison_min4(&ctx_bwd, CoreDType::F32, d)).transpose()?;
        let _p = profile::scope(|| format!("bias_act_bwd {act:?} {outer}x{d} {g_dt:?}->{x_dt:?}"));
        let gd = owned_dense_tensor(&ctx_bwd, &g_work, OP_BWD)?;
        let xd = owned_dense_tensor(&ctx_bwd, &x_saved, OP_BWD)?;
        let bd: Option<OwnedDense> =
            b_saved.as_ref().map(|t| owned_dense_tensor(&ctx_bwd, t, OP_BWD)).transpose()?;
        bias_act_backward(
            &ctx_bwd,
            gd.raw(),
            xd.raw(),
            bd.as_ref().map(|b| (b.raw(), kdt(b_dt.unwrap()))),
            dx_buf.as_ref().map(GpuBuffer::raw),
            db_buf.as_ref().map(GpuBuffer::raw),
            BiasActBwdConfig { outer, d, act, g_dtype: kdt(g_dt), x_dtype: kdt(x_dt) },
        )
        .core()?;

        let mut grads = Vec::with_capacity(1 + usize::from(has_b));
        grads.push(dx_buf.map(|b| tensor_from_buffer(dev, x_dt, x_shape.clone(), b)).transpose()?);
        if has_b {
            grads.push(db_buf.map(|b| wrap_param_grad(dev, d, b_dt.unwrap(), b)).transpose()?);
        }
        Ok(grads)
    })
    .map(Some)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_part_fits_rejects_empty_batch_when_f32_db_exceeds_storage_limit() {
        const MAX_BIND: u64 = 128 * 1024 * 1024;
        let fits_128m = |elems: usize| elems.checked_mul(4).is_some_and(|b| (b as u64) <= MAX_BIND);
        // `[0, 50_331_648]` with trainable F16 bias (96 MiB) fits in forward, but backward allocates
        // an F32 `d_bias` of `50_331_648 * 4 = 192 MiB > 128 MiB`, which must be rejected up front.
        assert!(!split_part_fits_with(0, 50_331_648, true, fits_128m));
        assert!(split_part_fits_with(0, 8_388_608, true, fits_128m));
        assert!(split_part_fits_with(0, 0, true, fits_128m));
        // Non-empty split-K partial buffer exceeding the binding limit (even when `d` alone fits)
        // is also rejected.
        let fits_16k = |elems: usize| elems.checked_mul(4).is_some_and(|b| b <= 4096 * 4);
        assert!(split_part_fits_with(0, 4096, true, fits_16k));
        assert!(!split_part_fits_with(4096, 4096, true, fits_16k));
    }
}
