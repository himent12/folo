//! Fused `transpose + LayerNorm + output cast` from `[B, C, H, W]` maps to `[B, H·W, C]` tokens
//! ([`try_layer_norm_planes`]).

use folo_core::{DType as CoreDType, Result, Tensor};

use super::bias_act::{is_gpu_float, prep_bwd_grad, wrap_param_grad};
use super::convert::{Core, kdt};
use super::storage::{OwnedDense, alloc_poison_min4, owned_dense_tensor};
use super::tensor_from_buffer;
use super::validate::{ctx_ready, storage_bytes_fit};
use crate::context::GpuContext;
use crate::kernels::layer_norm::{Planes, norm_planes_backward, norm_planes_forward, planes_split_values};
use crate::pool::GpuBuffer;
use crate::profile;

/// Differentiable `y = cast(LayerNorm(f32(x.transpose(1, 2))) · weight + bias)` for an F16 map `x` of
/// `[B, C, H, W]` or `[B, C, N]`, as dense tokens `[B, N, C]` of `out_dtype`.
///
/// - The forward is one dispatch where the separate steps take up to four, and keeps no F32 copy of the map: the
///   backward needs `x`, `weight` and two F32 values per token.
/// - The backward reads the gradient once and writes `d_x` as an F16 map, `d_weight` and `d_bias` (their sums in F32,
///   without atomics, so repeated runs agree bit for bit).
/// - `Ok(None)` when the operands or the adapter are outside of what the kernels do: F32 maps, CPU tensors, no
///   `shader-f16`, no 32-wide subgroups, `C` or `N` that is no multiple of 4, `C > 1024`, `eps < 1e-30`, fewer than 5
///   storage buffers (7 with gradients) or a buffer above the binding limit. Callers then run the separate steps.
pub fn try_layer_norm_planes(
    x: &Tensor,
    weight: Option<&Tensor>,
    bias: Option<&Tensor>,
    eps: f32,
    out_dtype: CoreDType,
) -> Result<Option<Tensor>> {
    const OP: &str = "norm_planes_fwd";
    const OP_BWD: &str = "norm_planes_bwd";

    let (dev, x_dims) = (x.device(), x.dims().to_vec());
    let (batch, channels, positions) = match x_dims[..] {
        [b, c, n] => (b, c, n),
        [b, c, h, w] => (b, c, h * w),
        _ => return Ok(None),
    };
    let params = [weight, bias];
    if dev.is_cpu()
        || x.dtype() != CoreDType::F16
        || !is_gpu_float(out_dtype)
        || params
            .iter()
            .flatten()
            .any(|p| p.device() != dev || !is_gpu_float(p.dtype()) || p.dims() != [channels])
    {
        return Ok(None);
    }
    let grad_on = folo_core::is_grad_enabled();
    let wants = |t: Option<&Tensor>| grad_on && t.is_some_and(Tensor::requires_grad);
    let (need_w, need_b) = (wants(weight), wants(bias));
    let track = wants(Some(x)) || need_w || need_b;

    let slots = if track { 7 } else { 5 };
    let Some(ctx) = ctx_ready(dev, slots, true) else { return Ok(None) };
    let p = Planes { batch, channels, positions };
    let total = x.numel();
    let fits = |dt, n| storage_bytes_fit(&ctx, dt, n).is_some();
    if !p.fit(&ctx, eps)
        || !fits(CoreDType::F16, total)
        || !fits(out_dtype, total)
        || track && !(fits(CoreDType::F32, p.stats_len()) && fits(CoreDType::F32, planes_split_values(&p)))
    {
        return Ok(None);
    }

    let _p = profile::scope(|| format!("norm_planes_fwd {batch}x{channels}x{positions} F16->{out_dtype:?}"));
    let dense = |ctx: &GpuContext, t: Option<&Tensor>, op| -> Result<Option<_>> {
        t.map(|t| Ok((owned_dense_tensor(ctx, t, op)?, kdt(t.dtype())))).transpose()
    };
    let y = alloc_poison_min4(&ctx, out_dtype, total)?;
    let stats = track.then(|| alloc_poison_min4(&ctx, CoreDType::F32, p.stats_len())).transpose()?;
    {
        let xd = owned_dense_tensor(&ctx, x, OP)?;
        let (wd, bd) = (dense(&ctx, weight, OP)?, dense(&ctx, bias, OP)?);
        norm_planes_forward(
            &ctx,
            &p,
            xd.raw(),
            wd.as_ref().map(|(w, dt)| (w.raw(), *dt)),
            bd.as_ref().map(|(b, dt)| (b.raw(), *dt)),
            (y.raw(), kdt(out_dtype)),
            stats.as_ref().map(GpuBuffer::raw),
            eps,
        )
        .core()?;
    }
    let out = tensor_from_buffer(dev, out_dtype, [batch, positions, channels], y)?;
    let Some(stats) = stats else { return Ok(Some(out)) };

    let inputs: Vec<&Tensor> = std::iter::once(x).chain(params.into_iter().flatten()).collect();
    // The backward does not read the bias.
    let saved: Vec<&Tensor> = std::iter::once(x).chain(weight).collect();
    let (x_saved, w_saved) = (x.detach(), weight.map(Tensor::detach));
    let need_x = x.requires_grad();
    let param_dts = params.map(|t| t.map(Tensor::dtype));
    Tensor::custom_op_only_saved("layer_norm_planes_gpu", &inputs, &saved, out, move |g| {
        let g = prep_bwd_grad(&ctx, g, dev, &[batch, positions, channels], OP_BWD)?;
        let _p =
            profile::scope(|| format!("norm_planes_bwd {batch}x{channels}x{positions} {:?}->F16", g.dtype()));
        let dx = alloc_poison_min4(&ctx, CoreDType::F16, total)?;
        let sum = |need: bool| need.then(|| alloc_poison_min4(&ctx, CoreDType::F32, channels)).transpose();
        let (dw, db) = (sum(need_w)?, sum(need_b)?);
        let gd: OwnedDense = owned_dense_tensor(&ctx, &g, OP_BWD)?;
        let xd = owned_dense_tensor(&ctx, &x_saved, OP_BWD)?;
        let wd = dense(&ctx, w_saved.as_ref(), OP_BWD)?;
        norm_planes_backward(
            &ctx,
            &p,
            xd.raw(),
            (gd.raw(), kdt(g.dtype())),
            wd.as_ref().map(|(w, dt)| (w.raw(), *dt)),
            stats.raw(),
            dx.raw(),
            dw.as_ref().map(GpuBuffer::raw),
            db.as_ref().map(GpuBuffer::raw),
        )
        .core()?;
        let mut grads =
            vec![need_x.then(|| tensor_from_buffer(dev, CoreDType::F16, &x_dims[..], dx)).transpose()?];
        for (dt, buf) in param_dts.into_iter().zip([dw, db]) {
            if let Some(dt) = dt {
                grads.push(buf.map(|b| wrap_param_grad(dev, channels, dt, b)).transpose()?);
            }
        }
        Ok(grads)
    })
    .map(Some)
}
