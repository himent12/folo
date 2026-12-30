//! High-level GPU tensor wrappers for fused `Gated-Residual (+ optional delta_bias) +
//! LayerNorm/AdaLN` (`norm_res_fwd` / `norm_res_train_fwd`) and `Gated-Residual Add (+ optional
//! delta_bias)` (`gated_res_add` / `gated_res_bwd`).
//!
//! - [`try_gated_residual_add`] and [`try_norm_residual_affine`] support BOTH inference (`no_grad`,
//!   `ForwardPlans`) and differentiable training (`is_grad_enabled()`, saving only compact native-dtype
//!   operands via [`Tensor::custom_op_only_saved`]).
//! - [`try_norm_residual_adaln`] and [`try_gated_residual_add_nchw`] remain inference-only.

use folo_core::{DType as CoreDType, Device, Error, Result, Shape, Tensor, no_grad};

use super::convert::{Core, kdt};
use super::storage::{OwnedDense, alloc_poison_min4, owned_dense_tensor, strided_row_layout};
use super::validate::{check_device_eq, check_layout_fits, check_shape_eq, ctx_ready, storage_bytes_fit};
use super::{raw_storage_buf, tensor_from_buffer};
use crate::context::GpuContext;
use crate::kernels::layer_norm::{
    AdalnBuf, DWB_MIN_CHUNK, DWB_SPLIT_MIN_OUTER, GatedResAddConfig, GatedResBwdConfig, NormResConfig,
    NormResLnBwdConfig, gated_residual_add, gated_residual_add_backward, norm_residual_forward,
    norm_residual_ln_backward, norm_residual_train_forward,
};
use crate::kernels::split_k_plan;
use crate::pool::GpuBuffer;
use crate::profile;

fn is_gpu_float(dt: CoreDType) -> bool {
    matches!(dt, CoreDType::F32 | CoreDType::F16)
}

fn prep_bwd_grad(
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

fn wrap_param_grad(dev: Device, d: usize, target_dt: CoreDType, buf: GpuBuffer) -> Result<Tensor> {
    let t = tensor_from_buffer(dev, CoreDType::F32, [d], buf)?;
    if target_dt == CoreDType::F32 {
        Ok(t)
    } else {
        let _ng = no_grad();
        t.to_dtype(target_dt)
    }
}

fn split_part_fits(ctx: &GpuContext, outer: usize, d: usize, vec4: bool) -> bool {
    if outer == 0 || d == 0 {
        return true;
    }
    let units = if vec4 { d / 4 } else { d };
    let col_groups = units.div_ceil(32);
    let (splits, chunk) = split_k_plan(col_groups, outer, DWB_SPLIT_MIN_OUTER, DWB_MIN_CHUNK, usize::MAX);
    let Some(groups) = splits.checked_mul(col_groups) else { return false };
    let Some(su) = splits.checked_mul(units) else { return false };
    let Some(sc) = splits.checked_mul(chunk) else { return false };
    let Some(part_elems) = splits.checked_mul(d) else { return false };
    groups <= u32::MAX as usize
        && su <= u32::MAX as usize
        && sc <= u32::MAX as usize
        && storage_bytes_fit(ctx, CoreDType::F32, part_elems).is_some()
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
fn attach_gated_res_bwd(
    ctx: &GpuContext,
    dev: Device,
    x: &Tensor,
    delta: &Tensor,
    delta_bias: Option<&Tensor>,
    gate: Option<&Tensor>,
    out: Tensor,
    outer: usize,
    d: usize,
) -> Result<Tensor> {
    const OP_NODE: &str = "gated_residual_add_gpu";
    const OP_BWD: &str = "gated_res_bwd";
    let (need_x, need_delta) = (x.requires_grad(), delta.requires_grad());
    let need_db = delta_bias.is_some_and(Tensor::requires_grad);
    let need_gate = gate.is_some_and(Tensor::requires_grad);
    if !folo_core::is_grad_enabled() || !(need_x || need_delta || need_db || need_gate) {
        return Ok(out);
    }

    let mut inputs: Vec<&Tensor> = Vec::with_capacity(4);
    inputs.push(x);
    inputs.push(delta);
    let has_db = delta_bias.is_some();
    let has_gate = gate.is_some();
    if let Some(db) = delta_bias {
        inputs.push(db);
    }
    if let Some(gt) = gate {
        inputs.push(gt);
    }

    let delta_saved = need_gate.then(|| delta.detach());
    let db_saved = (need_gate && has_db).then(|| delta_bias.unwrap().detach());
    let gate_saved = ((need_delta || need_db) && has_gate).then(|| gate.unwrap().detach());
    let mut saved: Vec<&Tensor> = Vec::with_capacity(3);
    if need_gate {
        saved.push(delta);
        if let Some(db) = delta_bias {
            saved.push(db);
        }
    }
    if (need_delta || need_db)
        && let Some(gt) = gate
    {
        saved.push(gt);
    }

    let (x_shape, x_dt, d_dt) = (x.shape().clone(), x.dtype(), delta.dtype());
    let db_dt = delta_bias.map(Tensor::dtype);
    let gate_dt = gate.map(Tensor::dtype);
    let total = outer * d;
    let ctx_bwd = ctx.clone();

    Tensor::custom_op_only_saved(OP_NODE, &inputs, &saved, out, move |g| {
        let g_work = prep_bwd_grad(&ctx_bwd, g, dev, x_shape.dims(), OP_BWD)?;
        let g_dt = g_work.dtype();
        let dx = if !need_x {
            None
        } else if g_dt == x_dt {
            Some(g_work.clone())
        } else if g.dtype() == x_dt {
            Some(g.detach())
        } else {
            let _ng = no_grad();
            Some(g_work.to_dtype(x_dt)?)
        };

        let dd_alias = need_delta && !has_gate && g_dt == d_dt;
        let need_dd_k = need_delta && !dd_alias;
        let (mut d_delta, mut d_db, mut d_gate) = (dd_alias.then(|| g_work.clone()), None, None);

        if need_dd_k || need_db || need_gate {
            let dd_buf = need_dd_k.then(|| alloc_poison_min4(&ctx_bwd, d_dt, total)).transpose()?;
            let ddb_buf = need_db.then(|| alloc_poison_min4(&ctx_bwd, CoreDType::F32, d)).transpose()?;
            let dgt_buf = need_gate.then(|| alloc_poison_min4(&ctx_bwd, CoreDType::F32, d)).transpose()?;
            let _p = profile::scope(|| format!("gated_res_bwd {outer}x{d} {g_dt:?}->{d_dt:?}"));
            let gd = owned_dense_tensor(&ctx_bwd, &g_work, OP_BWD)?;
            let dd_in = delta_saved
                .as_ref()
                .filter(|_| total > 0)
                .map(|t| owned_dense_tensor(&ctx_bwd, t, OP_BWD))
                .transpose()?;
            let dbi = db_saved
                .as_ref()
                .filter(|_| total > 0)
                .map(|t| owned_dense_tensor(&ctx_bwd, t, OP_BWD))
                .transpose()?;
            let gti = gate_saved
                .as_ref()
                .filter(|_| total > 0)
                .map(|t| owned_dense_tensor(&ctx_bwd, t, OP_BWD))
                .transpose()?;
            gated_residual_add_backward(
                &ctx_bwd,
                gd.raw(),
                dd_in.as_ref().map(OwnedDense::raw),
                dbi.as_ref().map(|b| (b.raw(), kdt(db_dt.unwrap()))),
                gti.as_ref().map(|b| (b.raw(), kdt(gate_dt.unwrap()))),
                dd_buf.as_ref().map(GpuBuffer::raw),
                ddb_buf.as_ref().map(GpuBuffer::raw),
                dgt_buf.as_ref().map(GpuBuffer::raw),
                GatedResBwdConfig { outer, d, g_dtype: kdt(g_dt), delta_dtype: kdt(d_dt) },
            )
            .core()?;
            if let Some(b) = dd_buf {
                d_delta = Some(tensor_from_buffer(dev, d_dt, x_shape.clone(), b)?);
            }
            if let Some(b) = ddb_buf {
                d_db = Some(wrap_param_grad(dev, d, db_dt.unwrap(), b)?);
            }
            if let Some(b) = dgt_buf {
                d_gate = Some(wrap_param_grad(dev, d, gate_dt.unwrap(), b)?);
            }
        }

        let mut grads = Vec::with_capacity(2 + usize::from(has_db) + usize::from(has_gate));
        grads.push(dx);
        grads.push(d_delta);
        if has_db {
            grads.push(d_db);
        }
        if has_gate {
            grads.push(d_gate);
        }
        Ok(grads)
    })
}

#[allow(clippy::too_many_arguments)]
fn attach_norm_res_ln_bwd(
    ctx: &GpuContext,
    dev: Device,
    t1: &Tensor,
    weight: Option<&Tensor>,
    bias: Option<&Tensor>,
    stats: Tensor,
    y: Tensor,
    x_shape: Shape,
    outer: usize,
    d: usize,
) -> Result<Tensor> {
    const OP_NODE: &str = "norm_res_ln_gpu";
    const OP_BWD: &str = "norm_res_bwd";
    let need_t1 = t1.requires_grad();
    let need_w = weight.is_some_and(Tensor::requires_grad);
    let need_b = bias.is_some_and(Tensor::requires_grad);
    if !folo_core::is_grad_enabled() || !(need_t1 || need_w || need_b) {
        return Ok(y);
    }

    let (has_w, has_b) = (weight.is_some(), bias.is_some());
    let mut inputs: Vec<&Tensor> = Vec::with_capacity(3);
    inputs.push(t1);
    if let Some(w) = weight {
        inputs.push(w);
    }
    if let Some(b) = bias {
        inputs.push(b);
    }

    let need_x_stats = need_t1 || need_w;
    let t1_saved = need_x_stats.then(|| t1.detach());
    let stats_saved = need_x_stats.then(|| stats.detach());
    let w_saved = (need_t1 && has_w).then(|| weight.unwrap().detach());
    let mut saved: Vec<&Tensor> = Vec::with_capacity(3);
    if need_x_stats {
        saved.push(t1);
        saved.push(&stats);
    }
    if need_t1 && let Some(w) = weight {
        saved.push(w);
    }

    let x_dt = t1.dtype();
    let w_dt = weight.map(Tensor::dtype);
    let b_dt = bias.map(Tensor::dtype);
    let total = outer * d;
    let ctx_bwd = ctx.clone();

    Tensor::custom_op_only_saved(OP_NODE, &inputs, &saved, y, move |g| {
        let g_work = prep_bwd_grad(&ctx_bwd, g, dev, x_shape.dims(), OP_BWD)?;
        let g_dt = g_work.dtype();
        let dx_buf = need_t1.then(|| alloc_poison_min4(&ctx_bwd, x_dt, total)).transpose()?;
        let dw_buf = need_w.then(|| alloc_poison_min4(&ctx_bwd, CoreDType::F32, d)).transpose()?;
        let db_buf = need_b.then(|| alloc_poison_min4(&ctx_bwd, CoreDType::F32, d)).transpose()?;
        let _p = profile::scope(|| format!("norm_res_bwd {outer}x{d} {x_dt:?}<-{g_dt:?}"));
        let gd = owned_dense_tensor(&ctx_bwd, &g_work, OP_BWD)?;
        let xd = t1_saved
            .as_ref()
            .filter(|_| total > 0)
            .map(|t| owned_dense_tensor(&ctx_bwd, t, OP_BWD))
            .transpose()?;
        let sd = stats_saved
            .as_ref()
            .filter(|_| total > 0)
            .map(|t| owned_dense_tensor(&ctx_bwd, t, OP_BWD))
            .transpose()?;
        let wd = w_saved
            .as_ref()
            .filter(|_| total > 0)
            .map(|t| owned_dense_tensor(&ctx_bwd, t, OP_BWD))
            .transpose()?;
        norm_residual_ln_backward(
            &ctx_bwd,
            xd.as_ref().map(OwnedDense::raw),
            gd.raw(),
            wd.as_ref().map(|b| (b.raw(), kdt(w_dt.unwrap()))),
            sd.as_ref().map(OwnedDense::raw),
            dx_buf.as_ref().map(GpuBuffer::raw),
            dw_buf.as_ref().map(GpuBuffer::raw),
            db_buf.as_ref().map(GpuBuffer::raw),
            NormResLnBwdConfig { outer, d, x_dtype: kdt(x_dt), g_dtype: kdt(g_dt) },
        )
        .core()?;

        let mut grads = Vec::with_capacity(1 + usize::from(has_w) + usize::from(has_b));
        grads.push(dx_buf.map(|b| tensor_from_buffer(dev, x_dt, x_shape.clone(), b)).transpose()?);
        if has_w {
            grads.push(dw_buf.map(|b| wrap_param_grad(dev, d, w_dt.unwrap(), b)).transpose()?);
        }
        if has_b {
            grads.push(db_buf.map(|b| wrap_param_grad(dev, d, b_dt.unwrap(), b)).transpose()?);
        }
        Ok(grads)
    })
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
    if !eps.is_finite() || eps < 0.0 {
        return Ok(None);
    }
    let grad_on = folo_core::is_grad_enabled();
    if adaln && grad_on {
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
    let track_res = grad_on
        && (x.requires_grad()
            || delta.requires_grad()
            || delta_bias.is_some_and(Tensor::requires_grad)
            || gate.is_some_and(Tensor::requires_grad));
    let track_ln = grad_on
        && (track_res
            || scale.is_some_and(Tensor::requires_grad)
            || shift.is_some_and(Tensor::requires_grad));
    if track_ln && gate.is_some() && !param_bcast[0] {
        // Differentiable affine path supports 1-D `[D]` broadcast LayerScale gates.
        return Ok(None);
    }

    let need_f16 = [Some(x_dt), Some(d_dt), Some(y_dtype)]
        .into_iter()
        .flatten()
        .chain([delta_bias, gate, scale, shift].into_iter().flatten().map(Tensor::dtype))
        .any(|dt| dt == CoreDType::F16);
    let min_bufs = if track_ln { 9 } else { 8 };
    let Some(ctx) = ctx_ready(dev, min_bufs, need_f16) else { return Ok(None) };
    let Some(outer) = batch.checked_mul(s_len) else { return Ok(None) };
    let Some(total) = outer.checked_mul(d) else { return Ok(None) };
    let Some(stats_len) = outer.checked_mul(2) else { return Ok(None) };
    let vec4 = d.is_multiple_of(4);
    let units = if vec4 { d / 4 } else { d };
    if outer.checked_mul(units).is_none_or(|n| n > u32::MAX as usize) {
        return Ok(None);
    }
    if track_ln && stats_len > u32::MAX as usize {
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
        || (track_ln && storage_bytes_fit(&ctx, CoreDType::F32, stats_len).is_none())
    {
        return Ok(None);
    }
    if track_ln && !split_part_fits(&ctx, outer, d, vec4) {
        return Ok(None);
    }

    let _p = profile::scope(|| {
        format!(
            "norm_res_{} {} {batch}x{s_len}x{d} {x_dt:?}->{y_dtype:?}",
            if track_ln { "train_fwd" } else { "fwd" },
            if adaln { "adaln" } else { "affine" }
        )
    });
    let need_x_buf = write_x || track_ln;
    let x_out_buf = need_x_buf.then(|| alloc_poison_min4(&ctx, x_dt, total)).transpose()?;
    let y_buf = alloc_poison_min4(&ctx, y_dtype, total)?;
    let stats_buf = track_ln.then(|| alloc_poison_min4(&ctx, CoreDType::F32, stats_len)).transpose()?;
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
        let cfg = NormResConfig {
            batch,
            s_len,
            d,
            eps,
            adaln,
            x_dtype: kdt(x_dt),
            delta_dtype: kdt(d_dt),
            y_dtype: kdt(y_dtype),
        };
        if let Some(ref st) = stats_buf {
            norm_residual_train_forward(
                &ctx,
                xd.raw(),
                dd.raw(),
                as_vec_buf(&dbd),
                as_adaln_buf(&gd),
                as_adaln_buf(&scd),
                as_adaln_buf(&shd),
                x_out_buf.as_ref().expect("track_ln => x_out_buf").raw(),
                y_buf.raw(),
                st.raw(),
                cfg,
            )
            .core()?;
        } else {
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
                cfg,
            )
            .core()?;
        }
    }

    let x_shape = x.shape().clone();
    let y_raw = tensor_from_buffer(dev, y_dtype, x_shape.clone(), y_buf)?;
    if !track_ln {
        let x_out = x_out_buf.map(|b| tensor_from_buffer(dev, x_dt, x_shape, b)).transpose()?;
        return Ok(Some((x_out, y_raw)));
    }
    let t1_raw = tensor_from_buffer(dev, x_dt, x_shape.clone(), x_out_buf.expect("track_ln"))?;
    let t1 = attach_gated_res_bwd(&ctx, dev, x, delta, delta_bias, gate, t1_raw, outer, d)?;
    let stats_t = tensor_from_buffer(dev, CoreDType::F32, [outer, 2], stats_buf.expect("track_ln"))?;
    let y = attach_norm_res_ln_bwd(&ctx, dev, &t1, scale, shift, stats_t, y_raw, x_shape, outer, d)?;
    Ok(Some((write_x.then_some(t1), y)))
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

/// Fused `x_out = x + gate * (delta + delta_bias)` + affine LayerNorm
/// `y = weight * LN(x_out) + bias` over GPU `[B, ..., D]` tensors (supports both inference and
/// differentiable training with 1-D `[D]` broadcast gates, weights, and biases).
///
/// Returns `Ok(None)` when any operand/adapter constraint falls outside the fused kernel (e.g., CPU,
/// `F16` without `shader-f16`, per-batch `[B, D]` gate during training, or `< 9` storage buffers during
/// training).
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
    let grad_on = folo_core::is_grad_enabled();
    if nchw && grad_on {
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
    let track = grad_on
        && (x.requires_grad()
            || delta.requires_grad()
            || delta_bias.is_some_and(Tensor::requires_grad)
            || gate.is_some_and(Tensor::requires_grad));
    if track && gate.is_some() && !gate_bcast {
        // Differentiable path supports 1-D `[D]` broadcast LayerScale gates.
        return Ok(None);
    }
    let need_param_bwd =
        track && (delta_bias.is_some_and(Tensor::requires_grad) || gate.is_some_and(Tensor::requires_grad));
    let need_f16 = [Some(x_dt), Some(d_dt), Some(out_dtype)]
        .into_iter()
        .flatten()
        .chain([delta_bias, gate].into_iter().flatten().map(Tensor::dtype))
        .any(|dt| dt == CoreDType::F16);
    let min_bufs = if need_param_bwd { 7 } else { 5 };
    let Some(ctx) = ctx_ready(dev, min_bufs, need_f16) else { return Ok(None) };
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
    if need_param_bwd && !split_part_fits(&ctx, outer, inner, vec4) {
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
    let y = tensor_from_buffer(dev, out_dtype, x.shape().clone(), y_buf)?;
    if !track {
        return Ok(Some(y));
    }
    attach_gated_res_bwd(&ctx, dev, x, delta, delta_bias, gate, y, outer, inner).map(Some)
}

/// Fused `y = x + gate * (delta + delta_bias)` in `F32` over GPU token tensors `[B, ..., D]`.
///
/// Supports per-batch strided `[B, D]` / `[B, 1, D]` AdaLN gates (inference) and 1-D `[D]`
/// LayerScale gammas (both inference and differentiable training via `custom_op_only_saved`).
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
