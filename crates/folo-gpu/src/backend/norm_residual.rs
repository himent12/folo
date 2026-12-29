//! High-level inference-only GPU tensor wrappers for fused `Gated-Residual (+ optional delta_bias) +
//! LayerNorm/AdaLN` (`norm_res_fwd`) and `Gated-Residual Add (+ optional delta_bias)` (`gated_res_add`).

use folo_core::{DType as CoreDType, Result, Tensor};

use super::convert::{Core, kdt};
use super::storage::{OwnedDense, alloc_poison_min4, owned_dense_tensor, strided_row_layout};
use super::validate::{check_layout_fits, ctx_ready, storage_bytes_fit};
use super::{raw_storage_buf, tensor_from_buffer};
use crate::context::GpuContext;
use crate::kernels::layer_norm::{
    AdalnBuf, GatedResAddConfig, NormResConfig, gated_residual_add, norm_residual_forward,
};
use crate::profile;

fn is_gpu_float(dt: CoreDType) -> bool {
    matches!(dt, CoreDType::F32 | CoreDType::F16)
}

fn is_token_param_shape(p_dims: &[usize], x_dims: &[usize]) -> Option<bool> {
    let (b, d) = (x_dims[0], x_dims[x_dims.len() - 1]);
    if p_dims == [d] {
        return Some(true); // broadcast across batch
    }
    if p_dims == [b, d]
        || (p_dims.len() == x_dims.len()
            && p_dims[0] == b
            && p_dims[p_dims.len() - 1] == d
            && p_dims[1..p_dims.len() - 1].iter().all(|&m| m == 1))
    {
        return Some(false);
    }
    None
}

fn is_nchw_param_shape(p_dims: &[usize], b: usize, c: usize) -> Option<bool> {
    if p_dims == [c] || p_dims == [1, c] || p_dims == [1, c, 1, 1] {
        return Some(true); // broadcast across batch
    }
    if p_dims == [b, c] || p_dims == [b, c, 1, 1] {
        return Some(false);
    }
    None
}

#[allow(clippy::too_many_arguments)]
fn prepare_strided_param(
    ctx: &GpuContext,
    t: &Tensor,
    broadcast: bool,
    nchw: bool,
    batch: usize,
    width: usize,
    require_vec4: bool,
    op: &'static str,
) -> Result<(OwnedDense, usize, usize, crate::DType)> {
    let dt = kdt(t.dtype());
    if broadcast {
        let dense = owned_dense_tensor(ctx, t, op)?;
        return Ok((dense, 0, 0, dt));
    }
    let zero_copy = t.with_view(|v| -> Result<_> {
        let Some(raw) = raw_storage_buf(v.storage) else { return Ok(None) };
        check_layout_fits(v.layout, v.storage.len(), op)?;
        let dims = v.layout.dims();
        let inner_dim = if nchw { 1 } else { dims.len() - 1 };
        let inner_stride = v.layout.strides()[inner_dim];
        if let Some((off, rs)) = strided_row_layout(&v, batch, width, inner_stride, require_vec4) {
            return Ok(Some((OwnedDense::Existing(raw.clone()), off, rs, dt)));
        }
        Ok(None)
    })?;
    if let Some(hit) = zero_copy {
        return Ok(hit);
    }
    let dense = owned_dense_tensor(ctx, t, op)?;
    Ok((dense, 0, width, dt))
}

fn as_adaln_buf(prepared: &Option<(OwnedDense, usize, usize, crate::DType)>) -> Option<AdalnBuf<'_>> {
    prepared.as_ref().map(|(d, off, rs, dt)| AdalnBuf {
        buf: d.raw(),
        dtype: *dt,
        offset: *off,
        row_stride: *rs,
    })
}

fn prepare_vec_opt(
    ctx: &GpuContext,
    t: Option<&Tensor>,
    op: &'static str,
) -> Result<Option<(OwnedDense, crate::DType)>> {
    t.map(|x| Ok((owned_dense_tensor(ctx, x, op)?, kdt(x.dtype())))).transpose()
}

fn as_vec_buf(prepared: &Option<(OwnedDense, crate::DType)>) -> Option<(&wgpu::Buffer, crate::DType)> {
    prepared.as_ref().map(|(d, dt)| (d.raw(), *dt))
}

#[allow(clippy::too_many_arguments)]
fn try_norm_residual_impl(
    x: &Tensor,
    delta: &Tensor,
    delta_bias: Option<&Tensor>,
    gate: Option<&Tensor>,
    scale: Option<&Tensor>,
    shift: Option<&Tensor>,
    eps: f32,
    adaln: bool,
    write_x: bool,
    y_dtype: CoreDType,
) -> Result<Option<(Option<Tensor>, Tensor)>> {
    const OP: &str = "norm_res_fwd";
    if folo_core::is_grad_enabled() || !eps.is_finite() || eps < 0.0 {
        return Ok(None);
    }
    let dev = x.device();
    if dev.is_cpu() || x.rank() < 2 || x.dims() != delta.dims() {
        return Ok(None);
    }
    let (x_dt, d_dt) = (x.dtype(), delta.dtype());
    if !is_gpu_float(x_dt) || !is_gpu_float(d_dt) || !is_gpu_float(y_dtype) {
        return Ok(None);
    }
    let x_dims = x.dims();
    let batch = x_dims[0];
    let d = x_dims[x_dims.len() - 1];
    if d == 0 {
        return Ok(None);
    }
    let Some(s_len) = x_dims[1..x_dims.len() - 1].iter().try_fold(1usize, |a, &v| a.checked_mul(v)) else {
        return Ok(None);
    };
    if let Some(db) = delta_bias
        && (db.device() != dev || !is_gpu_float(db.dtype()) || db.dims() != [d])
    {
        return Ok(None);
    }
    let mut param_bcast = [false; 3];
    for (slot, opt) in [gate, scale, shift].into_iter().enumerate() {
        if let Some(p) = opt {
            if p.device() != dev || !is_gpu_float(p.dtype()) {
                return Ok(None);
            }
            let Some(bc) = is_token_param_shape(p.dims(), x_dims) else {
                return Ok(None);
            };
            if !adaln && slot > 0 && !bc {
                // Affine LayerNorm weight/bias are 1-D `[D]`.
                return Ok(None);
            }
            param_bcast[slot] = bc;
        }
    }
    if delta.device() != dev {
        return Ok(None);
    }
    let need_f16 = [Some(x_dt), Some(d_dt), Some(y_dtype)]
        .into_iter()
        .flatten()
        .chain([delta_bias, gate, scale, shift].into_iter().flatten().map(Tensor::dtype))
        .any(|dt| dt == CoreDType::F16);
    let Some(ctx) = ctx_ready(dev, 8, need_f16) else { return Ok(None) };
    let Some(outer) = batch.checked_mul(s_len) else { return Ok(None) };
    let Some(total) = outer.checked_mul(d) else { return Ok(None) };
    let vec4 = d.is_multiple_of(4);
    let units = if vec4 { d / 4 } else { d };
    if outer.checked_mul(units).is_none_or(|n| n > u32::MAX as usize) {
        return Ok(None);
    }
    if total > 0
        && crate::kernels::use_subgroups(&ctx)
        && units <= crate::kernels::layer_norm::NORM_WARP_CACHE_MAX
    {
        let Ok(g) = ctx.grid_1d(outer.div_ceil(2) as u64 * 64, 64) else { return Ok(None) };
        if (g[0] as u64).saturating_mul(g[1] as u64).saturating_mul(2) > u32::MAX as u64 {
            return Ok(None);
        }
    }
    if storage_bytes_fit(&ctx, x_dt, total).is_none()
        || storage_bytes_fit(&ctx, d_dt, total).is_none()
        || storage_bytes_fit(&ctx, y_dtype, total).is_none()
    {
        return Ok(None);
    }

    let _p = profile::scope(|| {
        format!(
            "norm_res_fwd {} {batch}x{s_len}x{d} {x_dt:?}->{y_dtype:?}",
            if adaln { "adaln" } else { "affine" }
        )
    });
    let x_out_buf = write_x.then(|| alloc_poison_min4(&ctx, x_dt, total)).transpose()?;
    let y_buf = alloc_poison_min4(&ctx, y_dtype, total)?;
    if total > 0 {
        let xd = owned_dense_tensor(&ctx, x, OP)?;
        let dd = owned_dense_tensor(&ctx, delta, OP)?;
        let dbd = prepare_vec_opt(&ctx, delta_bias, OP)?;
        let gd = gate
            .map(|t| prepare_strided_param(&ctx, t, param_bcast[0], false, batch, d, vec4, OP))
            .transpose()?;
        let scd = scale
            .map(|t| prepare_strided_param(&ctx, t, param_bcast[1], false, batch, d, vec4, OP))
            .transpose()?;
        let shd = shift
            .map(|t| prepare_strided_param(&ctx, t, param_bcast[2], false, batch, d, vec4, OP))
            .transpose()?;
        norm_residual_forward(
            &ctx,
            xd.raw(),
            dd.raw(),
            as_vec_buf(&dbd),
            as_adaln_buf(&gd),
            as_adaln_buf(&scd),
            as_adaln_buf(&shd),
            x_out_buf.as_ref().map(|b| b.raw()),
            y_buf.raw(),
            NormResConfig {
                batch,
                s_len,
                d,
                eps,
                adaln,
                x_dtype: kdt(x_dt),
                delta_dtype: kdt(d_dt),
                y_dtype: kdt(y_dtype),
            },
        )
        .core()?;
    }
    let x_out = x_out_buf.map(|b| tensor_from_buffer(dev, x_dt, x.shape().clone(), b)).transpose()?;
    let y = tensor_from_buffer(dev, y_dtype, x.shape().clone(), y_buf)?;
    Ok(Some((x_out, y)))
}

/// Fused inference `x_out = x + gate * (delta + delta_bias)` + LayerNorm + AdaLN
/// `y = (1 + scale) * LN(x_out) + shift` over GPU `[B, ..., D]` tensors.
///
/// Returns `Ok(None)` when gradients are enabled or any operand/adapter constraint falls outside the fused
/// kernel, letting callers fall back cleanly to composite ops.
#[allow(clippy::too_many_arguments)]
pub fn try_norm_residual_adaln(
    x: &Tensor,
    delta: &Tensor,
    delta_bias: Option<&Tensor>,
    gate: Option<&Tensor>,
    scale: Option<&Tensor>,
    shift: Option<&Tensor>,
    eps: f32,
    write_x: bool,
    y_dtype: CoreDType,
) -> Result<Option<(Option<Tensor>, Tensor)>> {
    try_norm_residual_impl(x, delta, delta_bias, gate, scale, shift, eps, true, write_x, y_dtype)
}

/// Fused inference `x_out = x + gate * (delta + delta_bias)` + affine LayerNorm
/// `y = weight * LN(x_out) + bias` over GPU `[B, ..., D]` tensors.
///
/// Returns `Ok(None)` when gradients are enabled or any operand/adapter constraint falls outside the fused
/// kernel.
#[allow(clippy::too_many_arguments)]
pub fn try_norm_residual_affine(
    x: &Tensor,
    delta: &Tensor,
    delta_bias: Option<&Tensor>,
    gate: Option<&Tensor>,
    weight: Option<&Tensor>,
    bias: Option<&Tensor>,
    eps: f32,
    write_x: bool,
    y_dtype: CoreDType,
) -> Result<Option<(Option<Tensor>, Tensor)>> {
    try_norm_residual_impl(x, delta, delta_bias, gate, weight, bias, eps, false, write_x, y_dtype)
}

#[allow(clippy::too_many_arguments)]
fn try_gated_res_add_impl(
    x: &Tensor,
    delta: &Tensor,
    delta_bias: Option<&Tensor>,
    gate: Option<&Tensor>,
    out_dtype: CoreDType,
    nchw: bool,
) -> Result<Option<Tensor>> {
    const OP: &str = "gated_res_add";
    if folo_core::is_grad_enabled() {
        return Ok(None);
    }
    let dev = x.device();
    if dev.is_cpu() || delta.device() != dev || x.dims() != delta.dims() {
        return Ok(None);
    }
    let (x_dt, d_dt) = (x.dtype(), delta.dtype());
    if !is_gpu_float(x_dt) || !is_gpu_float(d_dt) || !is_gpu_float(out_dtype) {
        return Ok(None);
    }
    let (batch, mid, inner, param_w, gate_bcast) = if nchw {
        let Ok((b, c, h, w)) = x.dims4() else { return Ok(None) };
        let Some(hw) = h.checked_mul(w) else { return Ok(None) };
        let gb = match gate {
            Some(g) => {
                if g.device() != dev || !is_gpu_float(g.dtype()) {
                    return Ok(None);
                }
                let Some(bc) = is_nchw_param_shape(g.dims(), b, c) else { return Ok(None) };
                bc
            }
            None => false,
        };
        (b, c, hw, c, gb)
    } else {
        if x.rank() < 2 {
            return Ok(None);
        }
        let x_dims = x.dims();
        let b = x_dims[0];
        let d = x_dims[x_dims.len() - 1];
        let Some(s_len) = x_dims[1..x_dims.len() - 1].iter().try_fold(1usize, |a, &v| a.checked_mul(v))
        else {
            return Ok(None);
        };
        let gb = match gate {
            Some(g) => {
                if g.device() != dev || !is_gpu_float(g.dtype()) {
                    return Ok(None);
                }
                let Some(bc) = is_token_param_shape(g.dims(), x_dims) else { return Ok(None) };
                bc
            }
            None => false,
        };
        (b, s_len, d, d, gb)
    };
    if let Some(db) = delta_bias
        && (db.device() != dev || !is_gpu_float(db.dtype()) || db.dims() != [param_w])
    {
        return Ok(None);
    }
    let need_f16 = [Some(x_dt), Some(d_dt), Some(out_dtype)]
        .into_iter()
        .flatten()
        .chain([delta_bias, gate].into_iter().flatten().map(Tensor::dtype))
        .any(|dt| dt == CoreDType::F16);
    let Some(ctx) = ctx_ready(dev, 5, need_f16) else { return Ok(None) };
    let Some(outer) = batch.checked_mul(mid) else { return Ok(None) };
    let Some(total) = outer.checked_mul(inner) else { return Ok(None) };
    let vec4 = inner.is_multiple_of(4);
    let units = if vec4 { inner / 4 } else { inner };
    if outer.checked_mul(units).is_none_or(|n| n > u32::MAX as usize) {
        return Ok(None);
    }
    if storage_bytes_fit(&ctx, x_dt, total).is_none()
        || storage_bytes_fit(&ctx, d_dt, total).is_none()
        || storage_bytes_fit(&ctx, out_dtype, total).is_none()
    {
        return Ok(None);
    }

    let _p = profile::scope(|| {
        format!(
            "gated_res_add {} {batch}x{mid}x{inner} {x_dt:?}->{out_dtype:?}",
            if nchw { "nchw" } else { "tok" }
        )
    });
    let y_buf = alloc_poison_min4(&ctx, out_dtype, total)?;
    if total > 0 {
        let xd = owned_dense_tensor(&ctx, x, OP)?;
        let dd = owned_dense_tensor(&ctx, delta, OP)?;
        let dbd = prepare_vec_opt(&ctx, delta_bias, OP)?;
        let gate_vec4 = !nchw && vec4;
        let gd = gate
            .map(|t| prepare_strided_param(&ctx, t, gate_bcast, nchw, batch, param_w, gate_vec4, OP))
            .transpose()?;
        gated_residual_add(
            &ctx,
            xd.raw(),
            dd.raw(),
            as_vec_buf(&dbd),
            as_adaln_buf(&gd),
            y_buf.raw(),
            GatedResAddConfig {
                batch,
                mid,
                inner,
                nchw,
                x_dtype: kdt(x_dt),
                delta_dtype: kdt(d_dt),
                y_dtype: kdt(out_dtype),
            },
        )
        .core()?;
    }
    tensor_from_buffer(dev, out_dtype, x.shape().clone(), y_buf).map(Some)
}

/// Fused inference `y = x + gate * (delta + delta_bias)` in `F32` over GPU token tensors `[B, ..., D]`.
///
/// Supports per-batch strided `[B, D]` / `[B, 1, D]` AdaLN gates and per-channel `[D]` LayerScale gammas.
pub fn try_gated_residual_add(
    x: &Tensor,
    delta: &Tensor,
    delta_bias: Option<&Tensor>,
    gate: Option<&Tensor>,
    out_dtype: CoreDType,
) -> Result<Option<Tensor>> {
    try_gated_res_add_impl(x, delta, delta_bias, gate, out_dtype, false)
}

/// Fused inference `y = x + gate * (delta + delta_bias)` in `F32` over GPU NCHW tensors `[B, C, H, W]`
/// with per-channel `[C]` or per-sample `[B, C]` / `[B, C, 1, 1]` scaling (e.g. `AreaAttentionBlock`).
pub fn try_gated_residual_add_nchw(
    x: &Tensor,
    delta: &Tensor,
    delta_bias: Option<&Tensor>,
    gate: Option<&Tensor>,
    out_dtype: CoreDType,
) -> Result<Option<Tensor>> {
    try_gated_res_add_impl(x, delta, delta_bias, gate, out_dtype, true)
}
