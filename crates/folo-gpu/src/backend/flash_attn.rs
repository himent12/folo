//! Differentiable GPU tensor wrapper for FlashAttention-2 with a broadcast per-window binary
//! key-padding mask ([`try_flash_attn_key_mask`]).

use folo_core::{DType as CoreDType, Error, Result, Shape, Tensor, no_grad};

use super::convert::{Core, kdt};
use super::storage::{alloc_poison_min4, owned_dense_tensor};
use super::tensor_from_buffer;
use super::validate::{
    check_device_eq, check_dtype_eq, check_same_shape, check_shape_eq, ctx_ready, inv_arg, inv_shape,
    storage_bytes_fit,
};
use super::vit::{align_grad, qkv_bias_fits, wrap_bias_grad};
use crate::kernels::flash_attn::{self, FlashAttnConfig, FlashAttnGradOut, KeyMask};
use crate::kernels::strided;
use crate::kernels::vit::{
    VitQkvConfig, vit_qkv_pack_bias_bwd, vit_qkv_pack_bwd, vit_qkv_split_bias_fwd, vit_qkv_split_fwd,
};
use crate::profile;

/// Fused differentiable online-softmax FlashAttention-2 with a broadcast per-window binary
/// key-padding mask (`key_mask: [num_win, N_kv]`, `F32`).
///
/// - `q`: `[B_total, H, N_q, hd]`, `k`, `v`: `[B_total, H, N_kv, hd]` (`F32` or `F16` on the same GPU).
/// - `key_mask`: `[num_win, N_kv]` (`F32` on the same GPU, where `num_win` divides `B_total`).
///   Broadcasts across batch and heads via `win_idx = (bh / H) % num_win` with zero repeat or copy.
///   Entries `>= 0.0` (e.g. `0.0`) mark valid keys; entries `< 0.0` (e.g. `-1e9`, `-inf`) or `NaN`
///   mask the key out completely (`P[:, k] = 0`, `dK[k] = 0`, `dV[k] = 0`, zero leakage even from
///   non-finite masked `K`/`V` rows).
/// - All-masked query rows (whether from `key_mask`, `causal`, or their combination) produce exact
///   `O = 0.0`, `LSE = -inf`, and zero gradients with no `NaN`.
/// - Dispatches Tensor-Core `coop_f16` (`fwd_coop` + `bwd_coop`) when `ctx.tensor_cores()`,
///   `dtype == F16`, and `hd ∈ {16, 32, ..., 128}` (`hd % 16 == 0`), and portable scalar/subgroup
///   or streaming `F32`/`F16` kernels otherwise — staying within `<= 8` storage buffers on every path
///   by packing `(LSE, D)` into one `vec2<f32>` buffer (`flash_attn_bwd_d_ld[_copy]`) in backward.
/// - When `q/k/v` are `F16` and backward receives an `F32` upstream gradient `g`, runs backward in
///   `F32` (promoting saved `q, k, v, o` without narrowing `g`) before casting gradients back to
///   `F16`, preventing premature `F16` upstream overflow on scaled gradients whose reduced `dV`/`dK`
///   fit in `F16`.
/// - When `!shader_f16` and inputs are `F16`, casts to `F32` on-device (preserving autograd) and casts
///   the output back to `F16`.
/// - Under `!is_grad_enabled()` (or detached inputs), skips `LSE` and autograd nodes for direct
///   `ForwardPlans` capture & bit-exact replay.
/// - Returns `Ok(None)` on CPU, when `key_mask.requires_grad()` under active grad tracking, or when
///   shapes/storage exceed adapter limits (a tracked `F16` call must also fit its `F32` backward).
#[allow(clippy::too_many_arguments)]
pub fn try_flash_attn_key_mask(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    key_mask: &Tensor,
    scale: f32,
    causal: bool,
    past_len: usize,
    out_bnhd: bool,
) -> Result<Option<Tensor>> {
    const OP: &str = "flash_attn_key_mask";
    const OP_BWD: &str = "flash_attn_key_mask_bwd";

    let dev = q.device();
    check_device_eq(OP, dev, k.device())?;
    check_device_eq(OP, dev, v.device())?;
    check_device_eq(OP, dev, key_mask.device())?;
    if dev.is_cpu() {
        return Ok(None);
    }
    if !scale.is_finite() {
        return Err(inv_arg(OP, format!("scale must be finite (got {scale})")));
    }

    let dt = q.dtype();
    if !matches!(dt, CoreDType::F32 | CoreDType::F16) {
        return Ok(None);
    }
    check_dtype_eq(OP, dt, k.dtype())?;
    check_dtype_eq(OP, dt, v.dtype())?;
    check_dtype_eq(OP, CoreDType::F32, key_mask.dtype())?;

    let (b, heads, n_q, head_dim) =
        q.dims4().map_err(|_| inv_shape(OP, q.shape(), "expected [B, H, N_q, D]"))?;
    let (bk, hk, n_kv, hdk) = k.dims4().map_err(|_| inv_shape(OP, k.shape(), "expected [B, H, N_kv, D]"))?;
    if (bk, hk, hdk) != (b, heads, head_dim) {
        return Err(Error::ShapeMismatch {
            op: OP,
            lhs: Shape::new(&[b, heads, n_kv, head_dim]),
            rhs: k.shape().clone(),
        });
    }
    check_same_shape(OP, k.shape(), v.shape())?;
    let (num_win, mask_nkv) =
        key_mask.dims2().map_err(|_| inv_shape(OP, key_mask.shape(), "expected [num_win, N_kv]"))?;
    if mask_nkv != n_kv {
        return Err(Error::ShapeMismatch {
            op: OP,
            lhs: Shape::new(&[num_win, n_kv]),
            rhs: key_mask.shape().clone(),
        });
    }
    if num_win == 0 {
        if b > 0 {
            return Err(inv_shape(OP, key_mask.shape(), "num_win must be positive when batch > 0"));
        }
    } else if !b.is_multiple_of(num_win) {
        return Err(inv_shape(
            OP,
            key_mask.shape(),
            format!("batch {b} is not divisible by num_win {num_win}"),
        ));
    }

    let grad_on = folo_core::is_grad_enabled();
    if grad_on && key_mask.requires_grad() {
        return Ok(None);
    }
    let need = if grad_on { [q.requires_grad(), k.requires_grad(), v.requires_grad()] } else { [false; 3] };
    let track = need.iter().any(|&x| x);
    let min_bufs = if !track {
        5
    } else if need[1] || need[2] {
        8
    } else {
        7
    };
    let Some(ctx) = ctx_ready(dev, min_bufs, false) else { return Ok(None) };

    let has_f16 = ctx.caps().shader_f16;
    let work_dt = if dt == CoreDType::F16 && !has_f16 { CoreDType::F32 } else { dt };

    let lim = ctx.caps().max_workgroups_per_dim as usize;
    let Some(bh) = b.checked_mul(heads) else { return Ok(None) };
    if head_dim == 0 || head_dim > flash_attn::GEN_MAX_HD || bh > lim || n_q > lim || n_kv > lim {
        return Ok(None);
    }
    let Some(lse_elems) = bh.checked_mul(n_q) else { return Ok(None) };
    let Some(q_elems) = lse_elems.checked_mul(head_dim) else { return Ok(None) };
    let Some(kv_elems) = bh.checked_mul(n_kv).and_then(|v| v.checked_mul(head_dim)) else { return Ok(None) };
    let Some(mask_elems) = num_win.checked_mul(n_kv) else { return Ok(None) };
    let Some(ld_elems) = lse_elems.checked_mul(2) else { return Ok(None) };
    if q_elems.max(kv_elems).max(mask_elems) > u32::MAX as usize {
        return Ok(None);
    }
    if causal && past_len < n_kv {
        let Some(span) = past_len.checked_add(n_q).and_then(|v| v.checked_add(64)) else { return Ok(None) };
        if span > u32::MAX as usize {
            return Ok(None);
        }
    }
    // An `F32` upstream gradient runs the backward of an `F16` op in `F32` (below), so a tracked call must
    // fit its operands and gradients at that size too: decline here rather than fail in `.backward()`.
    let widest_dt = if track { CoreDType::F32 } else { work_dt };
    if storage_bytes_fit(&ctx, widest_dt, q_elems).is_none()
        || storage_bytes_fit(&ctx, widest_dt, kv_elems).is_none()
        || storage_bytes_fit(&ctx, CoreDType::F32, mask_elems).is_none()
        || (track
            && (storage_bytes_fit(&ctx, CoreDType::F32, lse_elems).is_none()
                || storage_bytes_fit(&ctx, CoreDType::F32, ld_elems).is_none()))
    {
        return Ok(None);
    }

    if work_dt != dt {
        let q32 = q.to_dtype(CoreDType::F32)?;
        let k32 = k.to_dtype(CoreDType::F32)?;
        let v32 = v.to_dtype(CoreDType::F32)?;
        let Some(o32) =
            try_flash_attn_key_mask(&q32, &k32, &v32, key_mask, scale, causal, past_len, out_bnhd)?
        else {
            return Ok(None);
        };
        return Ok(Some(o32.to_dtype(CoreDType::F16)?));
    }

    let o_shape = if out_bnhd { [b, n_q, heads, head_dim] } else { [b, heads, n_q, head_dim] };
    let cfg =
        FlashAttnConfig { b, heads, n_q, n_kv, head_dim, scale, causal, past_len, out_bnhd, dtype: kdt(dt) };
    let _p = profile::scope(|| {
        format!(
            "flash_attn_key_mask {b}x{heads}x{n_q}x{n_kv}x{head_dim} win={num_win} causal={} bnhd={} {dt:?}",
            causal as u8, out_bnhd as u8
        )
    });

    let o_buf = alloc_poison_min4(&ctx, dt, q_elems)?;
    let lse_buf = track.then(|| alloc_poison_min4(&ctx, CoreDType::F32, lse_elems)).transpose()?;
    if q_elems > 0 && kv_elems > 0 {
        let qd = owned_dense_tensor(&ctx, q, OP)?;
        let kd = owned_dense_tensor(&ctx, k, OP)?;
        let vd = owned_dense_tensor(&ctx, v, OP)?;
        let md = owned_dense_tensor(&ctx, key_mask, OP)?;
        flash_attn::flash_attn_forward_masked(
            &ctx,
            qd.raw(),
            kd.raw(),
            vd.raw(),
            o_buf.raw(),
            lse_buf.as_ref().map(|b| b.raw()),
            Some(KeyMask { buf: md.raw(), num_win }),
            cfg,
        )
        .core()?;
    } else if q_elems > 0 {
        strided::fill_words(&ctx, o_buf.raw(), (q_elems * kdt(dt).size()).div_ceil(4), 0, 0).core()?;
        if let Some(l) = &lse_buf {
            let ni = f32::NEG_INFINITY.to_bits();
            strided::fill_words(&ctx, l.raw(), lse_elems, ni, ni).core()?;
        }
    }

    let out = tensor_from_buffer(dev, dt, o_shape, o_buf)?;
    if !track {
        return Ok(Some(out));
    }

    let lse_t = tensor_from_buffer(dev, CoreDType::F32, [b, heads, n_q], lse_buf.unwrap())?;
    let out_save = out.detach();
    let saved_refs = [q, k, v, key_mask, &out_save, &lse_t];
    let (q_s, k_s, v_s, m_s, o_s, lse_s) =
        (q.detach(), k.detach(), v.detach(), key_mask.detach(), out_save.detach(), lse_t.detach());
    let ctx_bwd = ctx.clone();

    Tensor::custom_op_only_saved(OP, &[q, k, v], &saved_refs, out, move |g| {
        check_device_eq(OP_BWD, dev, g.device())?;
        check_shape_eq(OP_BWD, &o_shape, g.shape())?;
        if !matches!(g.dtype(), CoreDType::F32 | CoreDType::F16) {
            return Err(Error::UnsupportedDType { op: OP_BWD, dtype: g.dtype() });
        }
        // Keep `F32` upstream gradients in `F32` when forward ran in `F16` so scaled seeds > `F16::MAX`
        // whose reduced `dQ`/`dK`/`dV` fit in `F16` never overflow from premature `g -> F16` narrowing.
        let bwd_dt = if g.dtype() == CoreDType::F32 && dt == CoreDType::F16 { CoreDType::F32 } else { dt };
        let bwd_cfg = FlashAttnConfig { dtype: kdt(bwd_dt), ..cfg };
        let _p = profile::scope(|| {
            format!(
                "flash_attn_key_mask_bwd {b}x{heads}x{n_q}x{n_kv}x{head_dim} win={num_win} causal={} {bwd_dt:?}",
                causal as u8
            )
        });
        let dq_buf = need[0].then(|| alloc_poison_min4(&ctx_bwd, bwd_dt, q_elems)).transpose()?;
        let dk_buf = need[1].then(|| alloc_poison_min4(&ctx_bwd, bwd_dt, kv_elems)).transpose()?;
        let dv_buf = need[2].then(|| alloc_poison_min4(&ctx_bwd, bwd_dt, kv_elems)).transpose()?;
        if q_elems > 0 && kv_elems > 0 {
            let align = |t: &Tensor| -> Result<Tensor> {
                if t.dtype() == bwd_dt {
                    Ok(t.detach())
                } else {
                    let _ng = no_grad();
                    t.detach().to_dtype(bwd_dt)
                }
            };
            let (q_w, k_w, v_w, o_w, g_w) =
                (align(&q_s)?, align(&k_s)?, align(&v_s)?, align(&o_s)?, align(g)?);
            let qd = owned_dense_tensor(&ctx_bwd, &q_w, OP_BWD)?;
            let kd = owned_dense_tensor(&ctx_bwd, &k_w, OP_BWD)?;
            let vd = owned_dense_tensor(&ctx_bwd, &v_w, OP_BWD)?;
            let od = owned_dense_tensor(&ctx_bwd, &o_w, OP_BWD)?;
            let gd = owned_dense_tensor(&ctx_bwd, &g_w, OP_BWD)?;
            let ld = owned_dense_tensor(&ctx_bwd, &lse_s, OP_BWD)?;
            let md = owned_dense_tensor(&ctx_bwd, &m_s, OP_BWD)?;
            flash_attn::flash_attn_backward_masked(
                &ctx_bwd,
                qd.raw(),
                kd.raw(),
                vd.raw(),
                od.raw(),
                gd.raw(),
                ld.raw(),
                Some(KeyMask { buf: md.raw(), num_win }),
                FlashAttnGradOut {
                    dq: dq_buf.as_ref().map(|b| b.raw()),
                    dk: dk_buf.as_ref().map(|b| b.raw()),
                    dv: dv_buf.as_ref().map(|b| b.raw()),
                },
                bwd_cfg,
            )
            .core()?;
        } else {
            for (buf, elems) in [(&dq_buf, q_elems), (&dk_buf, kv_elems), (&dv_buf, kv_elems)] {
                if elems > 0
                    && let Some(buf) = buf
                {
                    strided::fill_words(&ctx_bwd, buf.raw(), (elems * kdt(bwd_dt).size()).div_ceil(4), 0, 0)
                        .core()?;
                }
            }
        }
        let finish = |buf: Option<crate::GpuBuffer>, shape: [usize; 4]| -> Result<Option<Tensor>> {
            let Some(buf) = buf else { return Ok(None) };
            let t = tensor_from_buffer(dev, bwd_dt, shape, buf)?;
            if bwd_dt == dt {
                Ok(Some(t))
            } else {
                let _ng = no_grad();
                t.to_dtype(dt).map(Some)
            }
        };
        let dq = finish(dq_buf, [b, heads, n_q, head_dim])?;
        let dk = finish(dk_buf, [b, heads, n_kv, head_dim])?;
        let dv = finish(dv_buf, [b, heads, n_kv, head_dim])?;
        Ok(vec![dq, dk, dv])
    })
    .map(Some)
}

/// End-to-end fused differentiable ViT QKV head split/pack and key-padding masked FlashAttention-2
/// over packed `qkv: [B_total, seq, 3 * C]` (`F32` or `F16`) and broadcast mask
/// `key_mask: [num_win, seq]` (`F32`), returning `[B_total, seq, C]`.
///
/// Follows the exact binary key-mask and all-masked query-row contract of [`try_flash_attn_key_mask`]
/// (`>= 0.0` valid, `< 0.0` or `NaN` masked; all-masked rows emit `O = 0.0`, `LSE = -inf`, zero grads):
/// - Forward runs 2 dispatches (`vit_qkv_split` + `flash_attn_fwd_*_mask[_lse]` with `out_bnhd = true`).
/// - Backward runs 4 dispatches (`flash_attn_bwd_d_ld[_copy]` + `bwd_dkv` + `bwd_dq` + single-pass
///   `vit_qkv_pack_bwd` over `(dQ, dK, dV)` together — avoiding 3× `dQKV` buffers and 2× `add`s).
///   When `qkv` is `F16` and upstream `g` is `F32`, runs FlashAttention backward in `F32` before casting
///   `(dQ, dK, dV)` back to `F16` for `vit_qkv_pack_bwd`, preventing premature `g -> F16` overflow (a bias
///   gradient sums the `F32` values, and the pack rounds `dQKV`).
/// - Saves only `(Q, K, V, key_mask, O, LSE)` via [`Tensor::custom_op_only_saved`] (never `qkv`).
/// - Stays within `<= 8` storage buffers on every path, supports `!shader_f16` via on-device `F32`
///   promotion, and under `!is_grad_enabled()` skips `LSE` and autograd for `ForwardPlans` replay.
pub fn try_vit_qkv_flash_attn_key_mask(
    qkv: &Tensor,
    heads: usize,
    key_mask: &Tensor,
    scale: f32,
) -> Result<Option<Tensor>> {
    try_vit_qkv_bias_flash_attn_key_mask(qkv, None, heads, key_mask, scale)
}

/// The `F32` `x` rounded to `F16` and back. Its gradient passes through unrounded, which the casts' would not.
fn round_to_f16(x: &Tensor) -> Result<Tensor> {
    let y = {
        let _ng = no_grad();
        x.detach().to_dtype(CoreDType::F16)?.to_dtype(CoreDType::F32)?
    };
    Tensor::custom_op_no_saved("round_to_f16", &[x], y, |g| Ok(vec![Some(g.detach())]))
}

/// [`try_vit_qkv_flash_attn_key_mask`] of `qkv + bias`, as [`crate::try_vit_qkv_bias_flash_attn`] is of
/// [`crate::try_vit_qkv_flash_attn`]. The bias also reaches the padding of `qkv`, which the mask hides: a masked key
/// has zero gradients, and so has a padded query whose output is dropped. Without `shader-f16`, an `F16` `qkv + bias`
/// is still rounded to `F16` before the `F32` attention.
pub fn try_vit_qkv_bias_flash_attn_key_mask(
    qkv: &Tensor,
    bias: Option<&Tensor>,
    heads: usize,
    key_mask: &Tensor,
    scale: f32,
) -> Result<Option<Tensor>> {
    const OP: &str = "vit_qkv_flash_attn_key_mask";
    const OP_BWD: &str = "vit_qkv_flash_attn_key_mask_bwd";

    let dev = qkv.device();
    check_device_eq(OP, dev, key_mask.device())?;
    if dev.is_cpu() || heads == 0 {
        return Ok(None);
    }
    if !scale.is_finite() {
        return Err(inv_arg(OP, format!("scale must be finite (got {scale})")));
    }
    let dt = qkv.dtype();
    if !matches!(dt, CoreDType::F32 | CoreDType::F16) {
        return Ok(None);
    }
    check_dtype_eq(OP, CoreDType::F32, key_mask.dtype())?;

    let (b, seq, c3) = qkv.dims3().map_err(|_| inv_shape(OP, qkv.shape(), "expected [B, N, 3*C]"))?;
    let Some(denom) = heads.checked_mul(3) else { return Ok(None) };
    if c3 == 0 || !c3.is_multiple_of(denom) {
        return Ok(None);
    }
    let head_dim = c3 / denom;
    let c = heads * head_dim;
    let (num_win, mask_n) =
        key_mask.dims2().map_err(|_| inv_shape(OP, key_mask.shape(), "expected [num_win, N]"))?;
    if mask_n != seq {
        return Err(Error::ShapeMismatch {
            op: OP,
            lhs: Shape::new(&[num_win, seq]),
            rhs: key_mask.shape().clone(),
        });
    }
    if num_win == 0 {
        if b > 0 {
            return Err(inv_shape(OP, key_mask.shape(), "num_win must be positive when batch > 0"));
        }
    } else if !b.is_multiple_of(num_win) {
        return Err(inv_shape(
            OP,
            key_mask.shape(),
            format!("batch {b} is not divisible by num_win {num_win}"),
        ));
    }

    let grad_on = folo_core::is_grad_enabled();
    if grad_on && key_mask.requires_grad() {
        return Ok(None);
    }
    let (need_qkv, need_b) =
        (grad_on && qkv.requires_grad(), grad_on && bias.is_some_and(Tensor::requires_grad));
    let track = need_qkv || need_b;
    let Some(ctx) = ctx_ready(dev, if track { 8 } else { 5 }, false) else { return Ok(None) };
    let work_dt = if dt == CoreDType::F16 && !ctx.caps().shader_f16 { CoreDType::F32 } else { dt };
    if bias.is_some_and(|t| b == 0 || seq == 0 || !qkv_bias_fits(&ctx, t, dev, c3)) {
        return Ok(None);
    }

    let lim = ctx.caps().max_workgroups_per_dim as usize;
    let Some(bh) = b.checked_mul(heads) else { return Ok(None) };
    if head_dim == 0 || head_dim > flash_attn::GEN_MAX_HD || bh > lim || seq > lim {
        return Ok(None);
    }
    let Some(lse_elems) = bh.checked_mul(seq) else { return Ok(None) };
    let Some(out_elems) = lse_elems.checked_mul(head_dim) else { return Ok(None) };
    let Some(qkv_elems) = out_elems.checked_mul(3) else { return Ok(None) };
    let Some(mask_elems) = num_win.checked_mul(seq) else { return Ok(None) };
    let Some(ld_elems) = lse_elems.checked_mul(2) else { return Ok(None) };
    let div = if head_dim.is_multiple_of(4) { 4 } else { 1 };
    if (qkv_elems / div).max(out_elems / div) > u32::MAX as usize
        || out_elems.max(mask_elems) > u32::MAX as usize
    {
        return Ok(None);
    }
    // `qkv_elems = 3 * out_elems`, so fitting `qkv` in `F16` also covers the `F32` backward operands.
    if storage_bytes_fit(&ctx, work_dt, qkv_elems).is_none()
        || storage_bytes_fit(&ctx, work_dt, out_elems).is_none()
        || storage_bytes_fit(&ctx, CoreDType::F32, mask_elems).is_none()
        || (track
            && (storage_bytes_fit(&ctx, CoreDType::F32, lse_elems).is_none()
                || storage_bytes_fit(&ctx, CoreDType::F32, ld_elems).is_none()))
    {
        return Ok(None);
    }

    if work_dt != dt {
        let qkv32 = qkv.to_dtype(CoreDType::F32)?;
        let qkv32 = match bias {
            Some(t) => round_to_f16(&qkv32.add(&t.to_dtype(CoreDType::F32)?)?)?,
            None => qkv32,
        };
        let Some(o32) = try_vit_qkv_flash_attn_key_mask(&qkv32, heads, key_mask, scale)? else {
            return Ok(None);
        };
        return Ok(Some(o32.to_dtype(CoreDType::F16)?));
    }

    let qkv_cfg = VitQkvConfig { b, n: seq, heads, head_dim, window: None, dtype: kdt(dt) };
    let fa_cfg = FlashAttnConfig {
        b,
        heads,
        n_q: seq,
        n_kv: seq,
        head_dim,
        scale,
        causal: false,
        past_len: 0,
        out_bnhd: true,
        dtype: kdt(dt),
    };
    let _p = profile::scope(|| format!("{OP} {b}x{seq}x{c} h={heads} win={num_win} {dt:?}"));

    if out_elems == 0 {
        let out_buf = alloc_poison_min4(&ctx, dt, 0)?;
        let out = tensor_from_buffer(dev, dt, [b, seq, c], out_buf)?;
        if !track {
            return Ok(Some(out));
        }
        let ctx_bwd = ctx.clone();
        return Tensor::custom_op_no_saved(OP, &[qkv], out, move |g| {
            check_device_eq(OP_BWD, dev, g.device())?;
            check_shape_eq(OP_BWD, &[b, seq, c], g.shape())?;
            let dqkv_buf = alloc_poison_min4(&ctx_bwd, dt, 0)?;
            Ok(vec![Some(tensor_from_buffer(dev, dt, [b, seq, c3], dqkv_buf)?)])
        })
        .map(Some);
    }

    let q_buf = alloc_poison_min4(&ctx, dt, out_elems)?;
    let k_buf = alloc_poison_min4(&ctx, dt, out_elems)?;
    let v_buf = alloc_poison_min4(&ctx, dt, out_elems)?;
    let o_buf = alloc_poison_min4(&ctx, dt, out_elems)?;
    let lse_buf = track.then(|| alloc_poison_min4(&ctx, CoreDType::F32, lse_elems)).transpose()?;
    {
        let qkv_d = owned_dense_tensor(&ctx, qkv, OP)?;
        if let Some(t) = bias {
            let bd = owned_dense_tensor(&ctx, t, OP)?;
            let outs = [q_buf.raw(), k_buf.raw(), v_buf.raw()];
            vit_qkv_split_bias_fwd(&ctx, qkv_d.raw(), (bd.raw(), kdt(t.dtype())), outs, qkv_cfg).core()?;
        } else {
            vit_qkv_split_fwd(&ctx, qkv_d.raw(), q_buf.raw(), k_buf.raw(), v_buf.raw(), qkv_cfg).core()?;
        }
    }
    {
        let md = owned_dense_tensor(&ctx, key_mask, OP)?;
        flash_attn::flash_attn_forward_masked(
            &ctx,
            q_buf.raw(),
            k_buf.raw(),
            v_buf.raw(),
            o_buf.raw(),
            lse_buf.as_ref().map(|b| b.raw()),
            Some(KeyMask { buf: md.raw(), num_win }),
            fa_cfg,
        )
        .core()?;
    }

    let out = tensor_from_buffer(dev, dt, [b, seq, c], o_buf)?;
    if !track {
        return Ok(Some(out));
    }

    let q_t = tensor_from_buffer(dev, dt, [b, heads, seq, head_dim], q_buf)?;
    let k_t = tensor_from_buffer(dev, dt, [b, heads, seq, head_dim], k_buf)?;
    let v_t = tensor_from_buffer(dev, dt, [b, heads, seq, head_dim], v_buf)?;
    let lse_t = tensor_from_buffer(dev, CoreDType::F32, [b, heads, seq], lse_buf.unwrap())?;
    let out_save = out.detach();
    let saved_refs = [&q_t, &k_t, &v_t, key_mask, &out_save, &lse_t];
    let (q_s, k_s, v_s, m_s, o_s, lse_s) =
        (q_t.detach(), k_t.detach(), v_t.detach(), key_mask.detach(), out_save.detach(), lse_t.detach());
    let ctx_bwd = ctx.clone();
    let bias_dt = bias.map(Tensor::dtype);
    let inputs: Vec<&Tensor> = [Some(qkv), bias].into_iter().flatten().collect();

    Tensor::custom_op_only_saved(OP, &inputs, &saved_refs, out, move |g| {
        check_device_eq(OP_BWD, dev, g.device())?;
        check_shape_eq(OP_BWD, &[b, seq, c], g.shape())?;
        if !matches!(g.dtype(), CoreDType::F32 | CoreDType::F16) {
            return Err(Error::UnsupportedDType { op: OP_BWD, dtype: g.dtype() });
        }
        let bwd_dt = if g.dtype() == CoreDType::F32 && dt == CoreDType::F16 { CoreDType::F32 } else { dt };
        let fa_bwd_cfg = FlashAttnConfig { dtype: kdt(bwd_dt), ..fa_cfg };
        let _p = profile::scope(|| format!("{OP_BWD} {b}x{seq}x{c} h={heads} win={num_win} {bwd_dt:?}"));
        let dq_buf = alloc_poison_min4(&ctx_bwd, bwd_dt, out_elems)?;
        let dk_buf = alloc_poison_min4(&ctx_bwd, bwd_dt, out_elems)?;
        let dv_buf = alloc_poison_min4(&ctx_bwd, bwd_dt, out_elems)?;
        {
            let align = |t: &Tensor| align_grad(t, bwd_dt);
            let (q_w, k_w, v_w, o_w, g_w) =
                (align(&q_s)?, align(&k_s)?, align(&v_s)?, align(&o_s)?, align(g)?);
            let qd = owned_dense_tensor(&ctx_bwd, &q_w, OP_BWD)?;
            let kd = owned_dense_tensor(&ctx_bwd, &k_w, OP_BWD)?;
            let vd = owned_dense_tensor(&ctx_bwd, &v_w, OP_BWD)?;
            let od = owned_dense_tensor(&ctx_bwd, &o_w, OP_BWD)?;
            let gd = owned_dense_tensor(&ctx_bwd, &g_w, OP_BWD)?;
            let ld = owned_dense_tensor(&ctx_bwd, &lse_s, OP_BWD)?;
            let md = owned_dense_tensor(&ctx_bwd, &m_s, OP_BWD)?;
            flash_attn::flash_attn_backward_masked(
                &ctx_bwd,
                qd.raw(),
                kd.raw(),
                vd.raw(),
                od.raw(),
                gd.raw(),
                ld.raw(),
                Some(KeyMask { buf: md.raw(), num_win }),
                FlashAttnGradOut { dq: Some(dq_buf.raw()), dk: Some(dk_buf.raw()), dv: Some(dv_buf.raw()) },
                fa_bwd_cfg,
            )
            .core()?;
        }
        let dqkv_buf = alloc_poison_min4(&ctx_bwd, dt, qkv_elems)?;
        let mut d_bias = None;
        if need_b {
            let db_buf = alloc_poison_min4(&ctx_bwd, CoreDType::F32, c3)?;
            let grads = ([dq_buf.raw(), dk_buf.raw(), dv_buf.raw()], kdt(bwd_dt));
            vit_qkv_pack_bias_bwd(&ctx_bwd, grads, dqkv_buf.raw(), db_buf.raw(), qkv_cfg).core()?;
            d_bias = Some(wrap_bias_grad(dev, c3, bias_dt.expect("need_b => bias"), db_buf)?);
        } else {
            let narrow = |buf: crate::GpuBuffer| {
                align_grad(&tensor_from_buffer(dev, bwd_dt, [b, heads, seq, head_dim], buf)?, dt)
            };
            let (dq_t, dk_t, dv_t) = (narrow(dq_buf)?, narrow(dk_buf)?, narrow(dv_buf)?);
            let (dq, dk, dv) = (
                owned_dense_tensor(&ctx_bwd, &dq_t, OP_BWD)?,
                owned_dense_tensor(&ctx_bwd, &dk_t, OP_BWD)?,
                owned_dense_tensor(&ctx_bwd, &dv_t, OP_BWD)?,
            );
            let (dq, dk, dv) = (Some(dq.raw()), Some(dk.raw()), Some(dv.raw()));
            vit_qkv_pack_bwd(&ctx_bwd, dq, dk, dv, dqkv_buf.raw(), qkv_cfg).core()?;
        }
        let dqkv = tensor_from_buffer(dev, dt, [b, seq, c3], dqkv_buf)?;
        let mut grads = vec![need_qkv.then_some(dqkv)];
        if bias_dt.is_some() {
            grads.push(d_bias);
        }
        Ok(grads)
    })
    .map(Some)
}
