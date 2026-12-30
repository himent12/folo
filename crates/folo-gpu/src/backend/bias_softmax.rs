//! High-level differentiable GPU tensor wrapper for fused `softmax(scores + bias + optional mask, dim = -1)`
//! in `F32` ([`try_bias_mask_softmax`]).

use folo_core::{DType as CoreDType, Error, Result, Tensor, no_grad};

use super::convert::Core;
use super::storage::{alloc_poison_min4, owned_dense_tensor};
use super::tensor_from_buffer;
use super::validate::{check_device_eq, check_shape_eq, ctx_ready, storage_bytes_fit};
use crate::kernels::layer_norm::NORM_WARP_CACHE_MAX;
use crate::kernels::reduce::{BiasMaskSoftmaxConfig, MaskBuf, softmax_bias_mask_forward};
use crate::kernels::softmax_bwd::softmax_backward_dim;
use crate::kernels::use_subgroups;
use crate::profile;

/// Compute element strides `(sb, sh, sm)` for a dense `mask` right-aligned to `[b, h, m, n]`,
/// returning `None` if `mask` is not broadcast-compatible with contiguous last dim `n`.
fn mask_broadcast_strides(
    mask_dims: &[usize],
    b: usize,
    h: usize,
    m: usize,
    n: usize,
) -> Option<(usize, usize, usize)> {
    if mask_dims.is_empty() || mask_dims.len() > 4 {
        return None;
    }
    let mut pad = [1usize; 4];
    let off = 4 - mask_dims.len();
    pad[off..].copy_from_slice(mask_dims);
    let [mb, mh, mm, mn] = pad;
    if mn != n || (mb != b && mb != 1) || (mh != h && mh != 1) || (mm != m && mm != 1) {
        return None;
    }
    let sm = if mm == 1 { 0 } else { n };
    let sh = if mh == 1 { 0 } else { mm.checked_mul(n)? };
    let sb = if mb == 1 { 0 } else { mh.checked_mul(mm)?.checked_mul(n)? };
    Some((sb, sh, sm))
}

/// Fused differentiable `softmax(scores + bias + optional mask, dim = -1)` in `F32` over GPU 4-D
/// attention score tensors `[B, H, M, N]`.
///
/// - Collapses `scores.add(bias)` + optional `scores.add(mask)` + `softmax(3)` into 1 single forward
///   dispatch (4 storage buffers, WebGPU baseline compatible, zero `[B, H, M, N]` intermediate writes).
/// - Uses `vec4` warp-per-row execution (zero barriers, zero shared memory) when 32-wide subgroups
///   are active and `units <= 128` (`N <= 512` with `vec4`), with 256-thread cached/streaming/portable
///   fallbacks.
/// - Backward saves ONLY `probs` (`y`, zero extra tape VRAM vs unfused `softmax`), runs 1
///   `softmax_bwd_rows` dispatch, and aliases `d_scores` and `d_bias` zero-copy to `d_logits`.
/// - Returns `Ok(None)` when any operand or adapter constraint falls outside the fused kernel.
pub fn try_bias_mask_softmax(
    scores: &Tensor,
    bias: &Tensor,
    mask: Option<&Tensor>,
) -> Result<Option<Tensor>> {
    const OP: &str = "softmax_bias_mask_fwd";
    const OP_NODE: &str = "bias_mask_softmax_gpu";
    const OP_BWD: &str = "softmax_bias_mask_bwd";

    let dev = scores.device();
    if dev.is_cpu()
        || bias.device() != dev
        || scores.dtype() != CoreDType::F32
        || bias.dtype() != CoreDType::F32
    {
        return Ok(None);
    }
    let Ok((b, h, m, n)) = scores.dims4() else { return Ok(None) };
    if bias.dims() != [b, h, m, n] {
        return Ok(None);
    }
    let mask_strides = match mask {
        Some(mk) => {
            if mk.device() != dev || mk.dtype() != CoreDType::F32 {
                return Ok(None);
            }
            let Some(st) = mask_broadcast_strides(mk.dims(), b, h, m, n) else { return Ok(None) };
            Some(st)
        }
        None => None,
    };

    let Some(ctx) = ctx_ready(dev, 4, false) else { return Ok(None) };
    let Some(rows) = b.checked_mul(h).and_then(|bh| bh.checked_mul(m)) else { return Ok(None) };
    let Some(total) = rows.checked_mul(n) else { return Ok(None) };
    let vec4 = n.is_multiple_of(4);
    let div = if vec4 { 4 } else { 1 };
    let units = n / div;
    if rows.checked_mul(units).is_none_or(|u| u > u32::MAX as usize) {
        return Ok(None);
    }
    if storage_bytes_fit(&ctx, CoreDType::F32, total).is_none() {
        return Ok(None);
    }
    if let (Some(mk), Some((sb, sh, sm))) = (mask, mask_strides) {
        if total > 0 {
            let Some(span) = (b - 1)
                .checked_mul(sb)
                .and_then(|s| (h - 1).checked_mul(sh).and_then(|t| s.checked_add(t)))
                .and_then(|s| (m - 1).checked_mul(sm).and_then(|t| s.checked_add(t)))
                .and_then(|s| s.checked_add(n))
            else {
                return Ok(None);
            };
            if span / div > u32::MAX as usize || storage_bytes_fit(&ctx, CoreDType::F32, span).is_none() {
                return Ok(None);
            }
        }
        if storage_bytes_fit(&ctx, CoreDType::F32, mk.numel()).is_none() {
            return Ok(None);
        }
    }
    if total > 0 && use_subgroups(&ctx) && units <= NORM_WARP_CACHE_MAX {
        let Ok(g) = ctx.grid_1d(rows.div_ceil(2) as u64 * 64, 64) else { return Ok(None) };
        if (g[0] as u64).saturating_mul(g[1] as u64).saturating_mul(2) > u32::MAX as u64 {
            return Ok(None);
        }
    }

    let _p = profile::scope(|| format!("softmax_bias_mask_fwd {b}x{h}x{m}x{n} m={}", mask.is_some() as u8));
    let y_buf = alloc_poison_min4(&ctx, CoreDType::F32, total)?;
    if total > 0 {
        let sd = owned_dense_tensor(&ctx, scores, OP)?;
        let bd = owned_dense_tensor(&ctx, bias, OP)?;
        let md = mask.map(|mk| owned_dense_tensor(&ctx, mk, OP)).transpose()?;
        let mask_arg = md.as_ref().zip(mask_strides).map(|(d, (b_stride, h_stride, m_stride))| MaskBuf {
            buf: d.raw(),
            b_stride,
            h_stride,
            m_stride,
        });
        softmax_bias_mask_forward(
            &ctx,
            sd.raw(),
            bd.raw(),
            mask_arg,
            y_buf.raw(),
            BiasMaskSoftmaxConfig { b, h, m, n },
        )
        .core()?;
    }

    let out = tensor_from_buffer(dev, CoreDType::F32, [b, h, m, n], y_buf)?;
    let grad_on = folo_core::is_grad_enabled();
    let need_scores = grad_on && scores.requires_grad();
    let need_bias = grad_on && bias.requires_grad();
    let need_mask = grad_on && mask.is_some_and(Tensor::requires_grad);
    if !(need_scores || need_bias || need_mask) {
        return Ok(Some(out));
    }

    let has_mask = mask.is_some();
    let mask_shape = mask.map(|mk| mk.shape().clone());
    let mut inputs: Vec<&Tensor> = Vec::with_capacity(3);
    inputs.push(scores);
    inputs.push(bias);
    if let Some(mk) = mask {
        inputs.push(mk);
    }
    // `y_saved` aliases `out`'s `StorageCell` so `ModifiedInPlace` catches in-place mutation of `out`.
    let y_saved = out.detach();
    let saved_refs = [&y_saved];
    let y_bwd = y_saved.detach();
    let ctx_bwd = ctx.clone();

    Tensor::custom_op_only_saved(OP_NODE, &inputs, &saved_refs, out, move |g| {
        check_device_eq(OP_BWD, dev, g.device())?;
        check_shape_eq(OP_BWD, &[b, h, m, n], g.shape())?;
        let g32 = match g.dtype() {
            CoreDType::F32 => g.detach(),
            CoreDType::F16 => {
                let _ng = no_grad();
                g.detach().to_dtype(CoreDType::F32)?
            }
            dtype => return Err(Error::UnsupportedDType { op: OP_BWD, dtype }),
        };
        let dx_buf = alloc_poison_min4(&ctx_bwd, CoreDType::F32, total)?;
        if total > 0 {
            let _p = profile::scope(|| format!("softmax_bias_mask_bwd {b}x{h}x{m}x{n}"));
            let yd = owned_dense_tensor(&ctx_bwd, &y_bwd, OP_BWD)?;
            let gd = owned_dense_tensor(&ctx_bwd, &g32, OP_BWD)?;
            softmax_backward_dim(
                &ctx_bwd,
                yd.raw(),
                gd.raw(),
                dx_buf.raw(),
                (rows, n, 1),
                false,
                crate::DType::F32,
            )
            .core()?;
        }
        let d_logits = tensor_from_buffer(dev, CoreDType::F32, [b, h, m, n], dx_buf)?;
        let mut grads = Vec::with_capacity(2 + usize::from(has_mask));
        grads.push(need_scores.then(|| d_logits.clone()));
        grads.push(need_bias.then(|| d_logits.clone()));
        if has_mask {
            let dm = if need_mask {
                let _ng = no_grad();
                Some(d_logits.sum_to(mask_shape.as_ref().unwrap())?)
            } else {
                None
            };
            grads.push(dm);
        }
        Ok(grads)
    })
    .map(Some)
}
