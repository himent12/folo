//! Differentiable GPU tensor wrappers for fused ViT QKV head split/pack, divisible windowed QKV
//! partition & unpartition, and end-to-end fused ViT FlashAttention (`try_qkv_split_heads`,
//! `try_vit_window_qkv_split`, `try_vit_window_unpartition`, `try_vit_qkv_flash_attn`).

use folo_core::{DType as CoreDType, Result, Tensor, no_grad};

use super::convert::{Core, kdt};
use super::storage::{alloc_poison_min4, owned_dense_tensor};
use super::tensor_from_buffer;
use super::validate::{check_device_eq, check_shape_eq, ctx_ready, inv_arg, storage_bytes_fit};
use crate::kernels::flash_attn::{self, FlashAttnConfig, FlashAttnGradOut};
use crate::kernels::vit::{
    VitQkvConfig, VitWinUnpartConfig, VitWindowSpec, vit_qkv_pack_bias_bwd, vit_qkv_pack_bwd,
    vit_qkv_split_bias_fwd, vit_qkv_split_fwd, vit_win_unpart_bwd, vit_win_unpart_fwd,
};
use crate::profile;

fn is_gpu_float(dt: CoreDType) -> bool {
    matches!(dt, CoreDType::F32 | CoreDType::F16)
}

fn prep_unpart_grad(ctx: &crate::context::GpuContext, g: &Tensor, op: &'static str) -> Result<Tensor> {
    match g.dtype() {
        CoreDType::F32 => Ok(g.detach()),
        CoreDType::F16 if ctx.caps().shader_f16 => Ok(g.detach()),
        CoreDType::F16 => {
            let _ng = no_grad();
            g.detach().to_dtype(CoreDType::F32)
        }
        dtype => Err(folo_core::Error::UnsupportedDType { op, dtype }),
    }
}

pub(super) fn align_grad(g: &Tensor, dt: CoreDType) -> Result<Tensor> {
    if g.dtype() == dt {
        Ok(g.detach())
    } else {
        let _ng = no_grad();
        g.detach().to_dtype(dt)
    }
}

/// Whether the fused QKV kernels can take `bias` for a `[.., c3]` input on `dev`.
pub(super) fn qkv_bias_fits(
    ctx: &crate::context::GpuContext,
    bias: &Tensor,
    dev: folo_core::Device,
    c3: usize,
) -> bool {
    bias.device() == dev
        && is_gpu_float(bias.dtype())
        && (bias.dtype() == CoreDType::F32 || ctx.caps().shader_f16)
        && bias.dims() == [c3]
        && storage_bytes_fit(ctx, CoreDType::F32, c3).is_some()
}

/// The `F32` `[c3]` bias gradient in `buf`, cast to the bias dtype.
pub(super) fn wrap_bias_grad(
    dev: folo_core::Device,
    c3: usize,
    bias_dt: CoreDType,
    buf: crate::GpuBuffer,
) -> Result<Tensor> {
    align_grad(&tensor_from_buffer(dev, CoreDType::F32, [c3], buf)?, bias_dt)
}

struct SplitMeta {
    b: usize,
    n: usize,
    c: usize,
    heads: usize,
    head_dim: usize,
    num_win: usize,
    seq_w: usize,
    out_elems: usize,
    qkv_elems: usize,
    cfg: VitQkvConfig,
}

fn validate_qkv_split(
    qkv: &Tensor,
    heads: usize,
    window: Option<VitWindowSpec>,
    min_bufs: u32,
) -> Option<(crate::context::GpuContext, SplitMeta)> {
    let dev = qkv.device();
    let dt = qkv.dtype();
    if dev.is_cpu() || !is_gpu_float(dt) || heads == 0 {
        return None;
    }
    let (b, n, c3) = qkv.dims3().ok()?;
    let denom = heads.checked_mul(3)?;
    if c3 == 0 || !c3.is_multiple_of(denom) {
        return None;
    }
    let head_dim = c3 / denom;
    let c = heads * head_dim;
    let (num_win, seq_w) = match window {
        Some(w) => {
            let (_nw_h, _nw_w, nw, sw, total_n) = w.validate("vit_qkv_split").ok()?;
            if n != total_n {
                return None;
            }
            (nw, sw)
        }
        None => (1, n),
    };
    let bw = b.checked_mul(num_win)?;
    let out_elems = bw.checked_mul(heads)?.checked_mul(seq_w)?.checked_mul(head_dim)?;
    let qkv_elems = b.checked_mul(n)?.checked_mul(c3)?;
    let div = if head_dim.is_multiple_of(4) { 4 } else { 1 };
    if (qkv_elems / div).max(out_elems / div) > u32::MAX as usize {
        return None;
    }
    let ctx = ctx_ready(dev, min_bufs, dt == CoreDType::F16)?;
    storage_bytes_fit(&ctx, dt, qkv_elems)?;
    storage_bytes_fit(&ctx, dt, out_elems)?;
    Some((
        ctx,
        SplitMeta {
            b,
            n,
            c,
            heads,
            head_dim,
            num_win,
            seq_w,
            out_elems,
            qkv_elems,
            cfg: VitQkvConfig { b, n, heads, head_dim, window, dtype: kdt(dt) },
        },
    ))
}

fn try_qkv_split_impl(
    qkv: &Tensor,
    heads: usize,
    window: Option<VitWindowSpec>,
) -> Result<Option<(Tensor, Tensor, Tensor)>> {
    const OP: &str = "vit_qkv_split";
    const OP_BWD: &str = "vit_qkv_pack_bwd";
    let Some((ctx, m)) = validate_qkv_split(qkv, heads, window, 4) else { return Ok(None) };
    let (dev, dt) = (qkv.device(), qkv.dtype());
    let bw = m.b * m.num_win;
    let out_shape = [bw, m.heads, m.seq_w, m.head_dim];

    let _p = profile::scope(|| {
        format!("vit_qkv_split win={} {}x{}x{} h={} {dt:?}", window.is_some() as u8, m.b, m.n, m.c, m.heads)
    });
    let q_buf = alloc_poison_min4(&ctx, dt, m.out_elems)?;
    let k_buf = alloc_poison_min4(&ctx, dt, m.out_elems)?;
    let v_buf = alloc_poison_min4(&ctx, dt, m.out_elems)?;
    if m.out_elems > 0 {
        let qkv_d = owned_dense_tensor(&ctx, qkv, OP)?;
        vit_qkv_split_fwd(&ctx, qkv_d.raw(), q_buf.raw(), k_buf.raw(), v_buf.raw(), m.cfg).core()?;
    }
    let mut q = tensor_from_buffer(dev, dt, out_shape, q_buf)?;
    let mut k = tensor_from_buffer(dev, dt, out_shape, k_buf)?;
    let mut v = tensor_from_buffer(dev, dt, out_shape, v_buf)?;

    if folo_core::is_grad_enabled() && qkv.requires_grad() {
        let attach = |out: Tensor, slot: usize| -> Result<Tensor> {
            let ctx_bwd = ctx.clone();
            let cfg = m.cfg;
            let (b, n, c3, qkv_elems) = (m.b, m.n, 3 * m.c, m.qkv_elems);
            Tensor::custom_op_no_saved("vit_qkv_split_gpu", &[qkv], out, move |g| {
                check_device_eq(OP_BWD, dev, g.device())?;
                check_shape_eq(OP_BWD, &out_shape, g.shape())?;
                let g_dt = align_grad(g, dt)?;
                let dqkv_buf = alloc_poison_min4(&ctx_bwd, dt, qkv_elems)?;
                if qkv_elems > 0 {
                    let gd = owned_dense_tensor(&ctx_bwd, &g_dt, OP_BWD)?;
                    let (dq, dk, dv) = match slot {
                        0 => (Some(gd.raw()), None, None),
                        1 => (None, Some(gd.raw()), None),
                        _ => (None, None, Some(gd.raw())),
                    };
                    vit_qkv_pack_bwd(&ctx_bwd, dq, dk, dv, dqkv_buf.raw(), cfg).core()?;
                }
                Ok(vec![Some(tensor_from_buffer(dev, dt, [b, n, c3], dqkv_buf)?)])
            })
        };
        q = attach(q, 0)?;
        k = attach(k, 1)?;
        v = attach(v, 2)?;
    }
    Ok(Some((q, k, v)))
}

/// Fused differentiable GPU QKV head split: splits `qkv: [B, N, 3*C]` (`F32` or `F16`) into
/// contiguous `(Q, K, V)` each `[B, heads, N, C / heads]` in 1 single dispatch (`vit_qkv_split`),
/// with stateless zero-tape-VRAM backward (`custom_op_no_saved`).
pub fn try_qkv_split_heads(qkv: &Tensor, heads: usize) -> Result<Option<(Tensor, Tensor, Tensor)>> {
    try_qkv_split_impl(qkv, heads, None)
}

/// Fused differentiable GPU divisible-window QKV partition + register-token broadcast + head split:
/// maps `qkv: [B, num_reg + gh*gw, 3*C]` (`F32` or `F16`) directly into `(Q, K, V)` each
/// `[B * num_win, heads, num_reg + wh*ww, C / heads]` in 1 single dispatch (`vit_qkv_split`), with
/// stateless zero-tape-VRAM backward (`custom_op_no_saved`) and deterministic ascending-window
/// register-token gradient reduction.
#[allow(clippy::too_many_arguments)]
pub fn try_vit_window_qkv_split(
    qkv: &Tensor,
    heads: usize,
    gh: usize,
    gw: usize,
    wh: usize,
    ww: usize,
    num_reg: usize,
) -> Result<Option<(Tensor, Tensor, Tensor)>> {
    try_qkv_split_impl(qkv, heads, Some(VitWindowSpec { gh, gw, wh, ww, num_reg }))
}

/// Fused differentiable GPU divisible-window unpartition + deterministic register-token mean:
/// maps `out_w: [B * num_win, num_reg + wh*ww, C]` (`F32` or `F16`) directly into
/// `[B, num_reg + gh*gw, C]` in 1 single dispatch (`vit_win_unpart_fwd`), with stateless
/// zero-tape-VRAM backward (`custom_op_no_saved`, `vit_win_unpart_bwd`).
#[allow(clippy::too_many_arguments)]
pub fn try_vit_window_unpartition(
    out_w: &Tensor,
    b: usize,
    gh: usize,
    gw: usize,
    wh: usize,
    ww: usize,
    num_reg: usize,
) -> Result<Option<Tensor>> {
    const OP: &str = "vit_win_unpart_fwd";
    const OP_BWD: &str = "vit_win_unpart_bwd";
    let (dev, dt) = (out_w.device(), out_w.dtype());
    if dev.is_cpu() || !is_gpu_float(dt) {
        return Ok(None);
    }
    let Ok((bw, seq_w, c)) = out_w.dims3() else { return Ok(None) };
    if c == 0 {
        return Ok(None);
    }
    let window = VitWindowSpec { gh, gw, wh, ww, num_reg };
    let Ok((_nw_h, _nw_w, num_win, exp_seq_w, total_n)) = window.validate(OP) else { return Ok(None) };
    if b.checked_mul(num_win) != Some(bw) || seq_w != exp_seq_w {
        return Ok(None);
    }
    let Some(out_elems) = b.checked_mul(total_n).and_then(|bn| bn.checked_mul(c)) else { return Ok(None) };
    let Some(win_elems) = bw.checked_mul(seq_w).and_then(|bs| bs.checked_mul(c)) else { return Ok(None) };
    let div = if c.is_multiple_of(4) { 4 } else { 1 };
    if (out_elems / div).max(win_elems / div) > u32::MAX as usize {
        return Ok(None);
    }
    let Some(ctx) = ctx_ready(dev, 2, dt == CoreDType::F16) else { return Ok(None) };
    if storage_bytes_fit(&ctx, dt, win_elems).is_none() || storage_bytes_fit(&ctx, dt, out_elems).is_none() {
        return Ok(None);
    }
    let cfg = VitWinUnpartConfig { b, c, window, dtype: kdt(dt) };
    let _p = profile::scope(|| format!("vit_win_unpart_fwd {b}x{gh}x{gw} w={wh}x{ww} r={num_reg} {dt:?}"));
    let out_buf = alloc_poison_min4(&ctx, dt, out_elems)?;
    if out_elems > 0 {
        let in_d = owned_dense_tensor(&ctx, out_w, OP)?;
        vit_win_unpart_fwd(&ctx, in_d.raw(), out_buf.raw(), cfg).core()?;
    }
    let out = tensor_from_buffer(dev, dt, [b, total_n, c], out_buf)?;
    if !folo_core::is_grad_enabled() || !out_w.requires_grad() {
        return Ok(Some(out));
    }
    let ctx_bwd = ctx.clone();
    Tensor::custom_op_no_saved("vit_win_unpart_gpu", &[out_w], out, move |g| {
        check_device_eq(OP_BWD, dev, g.device())?;
        check_shape_eq(OP_BWD, &[b, total_n, c], g.shape())?;
        let g_work = prep_unpart_grad(&ctx_bwd, g, OP_BWD)?;
        let din_buf = alloc_poison_min4(&ctx_bwd, dt, win_elems)?;
        if win_elems > 0 {
            let gd = owned_dense_tensor(&ctx_bwd, &g_work, OP_BWD)?;
            vit_win_unpart_bwd(&ctx_bwd, gd.raw(), kdt(g_work.dtype()), din_buf.raw(), cfg).core()?;
        }
        Ok(vec![Some(tensor_from_buffer(dev, dt, [bw, seq_w, c], din_buf)?)])
    })
    .map(Some)
}

/// End-to-end fused differentiable ViT QKV split (with optional divisible window partition and
/// unpartition) and online-softmax FlashAttention over `qkv: [B, total_n, 3*C]` (`F32` or `F16`),
/// returning `attn: [B, total_n, C]`.
///
/// - Global (`window == None`): 2 forward dispatches (`vit_qkv_split` + `flash_attn`) and single-pass
///   `vit_qkv_pack_bwd` after `flash_attn_backward` (1 pack dispatch, zero 3× `add` buffers).
/// - Divisible windowed (`window == Some((gh, gw, wh, ww, num_reg))`): 3 forward dispatches
///   (`vit_qkv_split` + `flash_attn` + `vit_win_unpart_fwd`) and `vit_win_unpart_bwd` +
///   `flash_attn_backward` + single-pass `vit_qkv_pack_bwd` in backward.
/// - Saves only `(Q, K, V, O_w, LSE)` via [`Tensor::custom_op_only_saved`] (never `qkv`).
/// - Under `!is_grad_enabled()` (or detached `qkv`), skips `LSE` and autograd nodes for direct
///   `ForwardPlans` capture & bit-exact replay.
pub fn try_vit_qkv_flash_attn(
    qkv: &Tensor,
    heads: usize,
    scale: f32,
    window: Option<(usize, usize, usize, usize, usize)>,
) -> Result<Option<Tensor>> {
    try_vit_qkv_bias_flash_attn(qkv, None, heads, scale, window)
}

/// [`try_vit_qkv_flash_attn`] of `qkv + bias`, for the `[3 * C]` bias of the layer that made `qkv`.
///
/// The head split adds the bias and the gradient pack sums the bias gradient, so neither needs a pass of its own over
/// `[B, N, 3 * C]`. The sum is `F32` and only then cast to the bias dtype; an `F32` gradient of an `F16` output stays
/// `F32` up to it. `Ok(None)`, with nothing computed, also when the bias does not fit (another device, dtype or shape)
/// or there are no tokens.
pub fn try_vit_qkv_bias_flash_attn(
    qkv: &Tensor,
    bias: Option<&Tensor>,
    heads: usize,
    scale: f32,
    window: Option<(usize, usize, usize, usize, usize)>,
) -> Result<Option<Tensor>> {
    const OP: &str = "vit_qkv_flash_attn";
    const OP_BWD: &str = "vit_qkv_flash_attn_bwd";
    if !scale.is_finite() {
        return Err(inv_arg(OP, format!("scale must be finite (got {scale})")));
    }
    let win_spec = window.map(|(gh, gw, wh, ww, num_reg)| VitWindowSpec { gh, gw, wh, ww, num_reg });
    let grad_on = folo_core::is_grad_enabled();
    let (need_qkv, need_b) =
        (grad_on && qkv.requires_grad(), grad_on && bias.is_some_and(Tensor::requires_grad));
    let track = need_qkv || need_b;
    let min_bufs = if track { 8 } else { 4 + u32::from(bias.is_some()) };
    let Some((ctx, m)) = validate_qkv_split(qkv, heads, win_spec, min_bufs) else { return Ok(None) };
    let (dev, dt) = (qkv.device(), qkv.dtype());
    if bias.is_some_and(|b| m.out_elems == 0 || !qkv_bias_fits(&ctx, b, dev, 3 * m.c)) {
        return Ok(None);
    }
    let bw = m.b * m.num_win;
    let lim = ctx.caps().max_workgroups_per_dim as usize;
    if m.head_dim > flash_attn::GEN_MAX_HD
        || m.out_elems > u32::MAX as usize
        || bw.checked_mul(m.heads).is_none_or(|bh| bh > lim)
        || m.seq_w > lim
    {
        return Ok(None);
    }
    let Some(lse_elems) = bw.checked_mul(m.heads).and_then(|bh| bh.checked_mul(m.seq_w)) else {
        return Ok(None);
    };
    let Some(out_t_elems) = m.b.checked_mul(m.n).and_then(|bn| bn.checked_mul(m.c)) else { return Ok(None) };
    if storage_bytes_fit(&ctx, dt, out_t_elems).is_none()
        || (track && storage_bytes_fit(&ctx, CoreDType::F32, lse_elems).is_none())
    {
        return Ok(None);
    }
    if win_spec.is_some() {
        let div_c = if m.c.is_multiple_of(4) { 4 } else { 1 };
        if (out_t_elems / div_c).max(m.out_elems / div_c) > u32::MAX as usize {
            return Ok(None);
        }
    }

    let fa_cfg = FlashAttnConfig {
        b: bw,
        heads: m.heads,
        n_q: m.seq_w,
        n_kv: m.seq_w,
        head_dim: m.head_dim,
        scale,
        causal: false,
        past_len: 0,
        out_bnhd: true,
        dtype: kdt(dt),
    };
    let _p = profile::scope(|| {
        format!(
            "vit_qkv_flash_attn win={} {}x{}x{} h={} {dt:?}",
            win_spec.is_some() as u8,
            m.b,
            m.n,
            m.c,
            m.heads
        )
    });

    if m.out_elems == 0 {
        let out_buf = alloc_poison_min4(&ctx, dt, out_t_elems)?;
        let out = tensor_from_buffer(dev, dt, [m.b, m.n, m.c], out_buf)?;
        if !track {
            return Ok(Some(out));
        }
        let ctx_bwd = ctx.clone();
        let (b, n, c3, qkv_elems) = (m.b, m.n, 3 * m.c, m.qkv_elems);
        return Tensor::custom_op_no_saved(OP, &[qkv], out, move |g| {
            check_device_eq(OP_BWD, dev, g.device())?;
            check_shape_eq(OP_BWD, &[b, n, c3 / 3], g.shape())?;
            let dqkv_buf = alloc_poison_min4(&ctx_bwd, dt, qkv_elems)?;
            Ok(vec![Some(tensor_from_buffer(dev, dt, [b, n, c3], dqkv_buf)?)])
        })
        .map(Some);
    }

    let q_buf = alloc_poison_min4(&ctx, dt, m.out_elems)?;
    let k_buf = alloc_poison_min4(&ctx, dt, m.out_elems)?;
    let v_buf = alloc_poison_min4(&ctx, dt, m.out_elems)?;
    let ow_buf = alloc_poison_min4(&ctx, dt, m.out_elems)?;
    let lse_buf = track.then(|| alloc_poison_min4(&ctx, CoreDType::F32, lse_elems)).transpose()?;
    {
        let qkv_d = owned_dense_tensor(&ctx, qkv, OP)?;
        if let Some(b) = bias {
            let bd = owned_dense_tensor(&ctx, b, OP)?;
            let outs = [q_buf.raw(), k_buf.raw(), v_buf.raw()];
            vit_qkv_split_bias_fwd(&ctx, qkv_d.raw(), (bd.raw(), kdt(b.dtype())), outs, m.cfg).core()?;
        } else {
            vit_qkv_split_fwd(&ctx, qkv_d.raw(), q_buf.raw(), k_buf.raw(), v_buf.raw(), m.cfg).core()?;
        }
    }
    flash_attn::flash_attn_forward(
        &ctx,
        q_buf.raw(),
        k_buf.raw(),
        v_buf.raw(),
        ow_buf.raw(),
        lse_buf.as_ref().map(|b| b.raw()),
        fa_cfg,
    )
    .core()?;

    let (out, ow_t) = if let Some(w) = win_spec {
        let out_buf = alloc_poison_min4(&ctx, dt, out_t_elems)?;
        let unpart_cfg = VitWinUnpartConfig { b: m.b, c: m.c, window: w, dtype: kdt(dt) };
        vit_win_unpart_fwd(&ctx, ow_buf.raw(), out_buf.raw(), unpart_cfg).core()?;
        let ow_t = track
            .then(|| tensor_from_buffer(dev, dt, [bw, m.seq_w, m.heads, m.head_dim], ow_buf))
            .transpose()?;
        (tensor_from_buffer(dev, dt, [m.b, m.n, m.c], out_buf)?, ow_t)
    } else {
        let out = tensor_from_buffer(dev, dt, [m.b, m.n, m.c], ow_buf)?;
        let ow_t = track.then(|| out.detach());
        (out, ow_t)
    };

    if !track {
        return Ok(Some(out));
    }

    let q_t = tensor_from_buffer(dev, dt, [bw, m.heads, m.seq_w, m.head_dim], q_buf)?;
    let k_t = tensor_from_buffer(dev, dt, [bw, m.heads, m.seq_w, m.head_dim], k_buf)?;
    let v_t = tensor_from_buffer(dev, dt, [bw, m.heads, m.seq_w, m.head_dim], v_buf)?;
    let lse_t = tensor_from_buffer(dev, CoreDType::F32, [bw, m.heads, m.seq_w], lse_buf.unwrap())?;
    let ow_t = ow_t.expect("track => ow_t");
    // In the global path, `ow_t` aliases `out`'s `StorageCell`, so passing `&ow_t` in `saved` also
    // catches in-place mutation of `out` (`ModifiedInPlace`) before `.backward()`.
    let saved_refs = [&q_t, &k_t, &v_t, &ow_t, &lse_t];
    let (q_s, k_s, v_s, ow_s, lse_s) =
        (q_t.detach(), k_t.detach(), v_t.detach(), ow_t.detach(), lse_t.detach());
    let ctx_bwd = ctx.clone();
    let qkv_cfg = m.cfg;
    let (b, n, c, out_elems, qkv_elems) = (m.b, m.n, m.c, m.out_elems, m.qkv_elems);
    let bias_dt = bias.map(Tensor::dtype);
    let inputs: Vec<&Tensor> = [Some(qkv), bias].into_iter().flatten().collect();
    Tensor::custom_op_only_saved(OP, &inputs, &saved_refs, out, move |g| {
        check_device_eq(OP_BWD, dev, g.device())?;
        check_shape_eq(OP_BWD, &[b, n, c], g.shape())?;
        // Narrowing an `F32` gradient before the bias sum could overflow what the sum brings back into range. `F32`
        // operands of `out_elems` fit, because `qkv` with three times as many `F16` elements does.
        let bwd_dt = if need_b && g.dtype() == CoreDType::F32 { CoreDType::F32 } else { dt };
        let _p = profile::scope(|| {
            format!(
                "vit_qkv_flash_attn_bwd win={} {b}x{n}x{c} h={heads} {bwd_dt:?}",
                win_spec.is_some() as u8
            )
        });
        let g_win_buf;
        // Bound to the end: a dense handle alone does not keep the buffer of a cast from being handed out again.
        let g_work;
        let g_dense;
        let grad_fa_buf = if let Some(w) = win_spec {
            // Keep F32 upstream gradients in F32 so register-token `inv_win` division happens before
            // casting to `bwd_dt` (avoiding F16 overflow when `g > 65504` and `g / num_win <= 65504`).
            g_work = prep_unpart_grad(&ctx_bwd, g, OP_BWD)?;
            g_dense = owned_dense_tensor(&ctx_bwd, &g_work, OP_BWD)?;
            g_win_buf = alloc_poison_min4(&ctx_bwd, bwd_dt, out_elems)?;
            let unpart_cfg = VitWinUnpartConfig { b, c, window: w, dtype: kdt(bwd_dt) };
            vit_win_unpart_bwd(&ctx_bwd, g_dense.raw(), kdt(g_work.dtype()), g_win_buf.raw(), unpart_cfg)
                .core()?;
            g_win_buf.raw()
        } else {
            g_work = align_grad(g, bwd_dt)?;
            g_dense = owned_dense_tensor(&ctx_bwd, &g_work, OP_BWD)?;
            g_dense.raw()
        };
        let (q_w, k_w, v_w, o_w) = (
            align_grad(&q_s, bwd_dt)?,
            align_grad(&k_s, bwd_dt)?,
            align_grad(&v_s, bwd_dt)?,
            align_grad(&ow_s, bwd_dt)?,
        );
        let (qd, kd, vd, od, ld) = (
            owned_dense_tensor(&ctx_bwd, &q_w, OP_BWD)?,
            owned_dense_tensor(&ctx_bwd, &k_w, OP_BWD)?,
            owned_dense_tensor(&ctx_bwd, &v_w, OP_BWD)?,
            owned_dense_tensor(&ctx_bwd, &o_w, OP_BWD)?,
            owned_dense_tensor(&ctx_bwd, &lse_s, OP_BWD)?,
        );
        let dq_buf = alloc_poison_min4(&ctx_bwd, bwd_dt, out_elems)?;
        let dk_buf = alloc_poison_min4(&ctx_bwd, bwd_dt, out_elems)?;
        let dv_buf = alloc_poison_min4(&ctx_bwd, bwd_dt, out_elems)?;
        flash_attn::flash_attn_backward(
            &ctx_bwd,
            qd.raw(),
            kd.raw(),
            vd.raw(),
            od.raw(),
            grad_fa_buf,
            ld.raw(),
            FlashAttnGradOut { dq: Some(dq_buf.raw()), dk: Some(dk_buf.raw()), dv: Some(dv_buf.raw()) },
            FlashAttnConfig { dtype: kdt(bwd_dt), ..fa_cfg },
        )
        .core()?;
        let dqkv_buf = alloc_poison_min4(&ctx_bwd, dt, qkv_elems)?;
        let d_bias = if need_b {
            let db_buf = alloc_poison_min4(&ctx_bwd, CoreDType::F32, 3 * c)?;
            let grads = ([dq_buf.raw(), dk_buf.raw(), dv_buf.raw()], kdt(bwd_dt));
            vit_qkv_pack_bias_bwd(&ctx_bwd, grads, dqkv_buf.raw(), db_buf.raw(), qkv_cfg).core()?;
            Some(wrap_bias_grad(dev, 3 * c, bias_dt.expect("need_b => bias"), db_buf)?)
        } else {
            let (dq, dk, dv) = (Some(dq_buf.raw()), Some(dk_buf.raw()), Some(dv_buf.raw()));
            vit_qkv_pack_bwd(&ctx_bwd, dq, dk, dv, dqkv_buf.raw(), qkv_cfg).core()?;
            None
        };
        let dqkv = tensor_from_buffer(dev, dt, [b, n, 3 * c], dqkv_buf)?;
        let mut grads = vec![need_qkv.then_some(dqkv)];
        if bias_dt.is_some() {
            grads.push(d_bias);
        }
        Ok(grads)
    })
    .map(Some)
}
