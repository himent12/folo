//! WebGPU-portable fused GPU inference fast paths for `folo-world` built on
//! [`folo_gpu::group_norm_film_act`] (`adagn_act`), [`folo_gpu::qk_rmsnorm_rope2d`],
//! [`folo_gpu::try_norm_residual_adaln`] (`norm_res_fwd`), and [`folo_gpu::try_gated_residual_add`]
//! (`gated_res_add`).
//!
//! Every helper strictly guards GPU availability, adapter storage-buffer limits, float dtype
//! compatibility, and `!folo_core::is_grad_enabled()`, falling back transparently to the standard
//! differentiable `folo-nn` implementation during training/autograd, on CPU, on constrained adapters,
//! or when `FOLO_NO_FUSED_WORLD_OPS=1` is set for paired A/B benchmarking.

use std::cell::Cell;

use folo_core::{DType, NormAct, Tensor, is_grad_enabled};
use folo_nn::{
    AdaLNZero, DiffMultiHeadAttention, Forward, GroupNorm, LayerNorm, Linear, MultiHeadAttention, RmsNorm,
    RoPE2d,
};

use super::match_dtype;
use crate::error::{Result, WorldError};

thread_local! {
    /// Thread-local runtime override for fused world ops: `0` = inherit env, `1` = disabled, `2` = enabled.
    static FUSED_WORLD_OPS_OVERRIDE: Cell<u8> = const { Cell::new(0) };
    /// Thread-local override to force `folo_gpu::qk_rmsnorm_rope2d` on standard `MultiHeadAttention` even on
    /// adapters with `max_storage_buffers >= 10` (for parity and `ForwardPlans` tests): `0` = auto, `1` = force.
    static FORCE_MHA_QK_ROPE_OVERRIDE: Cell<u8> = const { Cell::new(0) };
}

/// Maximum per-subspace head dimension supported natively by `Tensor::flash_attn`.
const FLASH_ATTN_MAX_HEAD_DIM: usize = 1024;

#[cfg(not(target_arch = "wasm32"))]
fn env_fused_world_ops_disabled() -> bool {
    use std::sync::OnceLock;
    static DISABLED: OnceLock<bool> = OnceLock::new();
    *DISABLED.get_or_init(|| {
        std::env::var_os("FOLO_NO_FUSED_WORLD_OPS").is_some_and(|v| !v.is_empty() && v != "0")
    })
}

#[cfg(target_arch = "wasm32")]
fn env_fused_world_ops_disabled() -> bool {
    false
}

/// Whether WebGPU-portable fused GPU world ops (`adagn_act`, `qk_rmsnorm_rope2d`, `norm_res_fwd`,
/// `gated_res_add`) are enabled.
#[inline]
pub(crate) fn fused_world_ops_enabled() -> bool {
    match FUSED_WORLD_OPS_OVERRIDE.with(Cell::get) {
        1 => false,
        2 => true,
        _ => !env_fused_world_ops_disabled(),
    }
}

/// Run `f` with fused inference-only world ops disabled on the current thread (restoring the previous
/// override on exit/unwind), so activation-checkpointed forward (`with_no_grad`) and backward
/// recomputation (`with_grad`) execute the exact same unfused op graph.
pub(crate) fn with_fused_world_ops_disabled<R>(f: impl FnOnce() -> R) -> R {
    struct Reset(u8);
    impl Drop for Reset {
        fn drop(&mut self) {
            FUSED_WORLD_OPS_OVERRIDE.with(|c| c.set(self.0));
        }
    }
    let prev = FUSED_WORLD_OPS_OVERRIDE.with(|c| c.replace(1));
    let _reset = Reset(prev);
    f()
}

#[inline]
fn force_mha_qk_rope() -> bool {
    FORCE_MHA_QK_ROPE_OVERRIDE.with(Cell::get) != 0
}

/// Compact 2-bit routing state folded into `ForwardPlans` keys so toggling fused-op overrides never
/// replays a stale plan captured under a different routing mode.
#[inline]
pub(crate) fn plan_key_bits() -> u64 {
    u64::from(fused_world_ops_enabled()) | (u64::from(force_mha_qk_rope()) << 1)
}

// The rollout runner reads the routing bits even on CPU. Core carries the forward modes,
// while these two World overrides belong to the caller of this particular step.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn in_cpu_pool<R: Send>(run: impl FnOnce() -> R + Send) -> R {
    struct Restore(u8, u8);
    impl Drop for Restore {
        fn drop(&mut self) {
            FUSED_WORLD_OPS_OVERRIDE.set(self.0);
            FORCE_MHA_QK_ROPE_OVERRIDE.set(self.1);
        }
    }

    let fused = FUSED_WORLD_OPS_OVERRIDE.get();
    let force = FORCE_MHA_QK_ROPE_OVERRIDE.get();
    folo_core::cpu::in_pool(move || {
        let _restore =
            Restore(FUSED_WORLD_OPS_OVERRIDE.replace(fused), FORCE_MHA_QK_ROPE_OVERRIDE.replace(force));
        run()
    })
}

/// Override fused world ops on the current thread (`Some(true)` force-enable, `Some(false)` force-disable,
/// `None` restore env).
///
/// Intended for paired in-process A/B benchmarks and parity tests without mutating process env vars.
#[doc(hidden)]
pub fn set_fused_world_ops_override(enabled: Option<bool>) {
    let v = match enabled {
        None => 0,
        Some(false) => 1,
        Some(true) => 2,
    };
    FUSED_WORLD_OPS_OVERRIDE.with(|c| c.set(v));
}

/// Force standard `MultiHeadAttention` on the current thread to route through
/// `folo_gpu::qk_rmsnorm_rope2d` even on adapters with `>= 10` storage slots (used by GPU parity and
/// `ForwardPlans` replay tests).
#[doc(hidden)]
pub fn set_force_mha_qk_rope_override(force: bool) {
    FORCE_MHA_QK_ROPE_OVERRIDE.with(|c| c.set(u8::from(force)));
}

/// Run `GroupNorm` + optional AdaGN/FiLM + optional activation (`None`, `Gelu`, `Silu`).
///
/// On GPU inference (`!is_grad_enabled()`, `max_storage_buffers >= 6`, compatible float dtypes, and
/// fused world ops enabled), dispatches single-pass [`folo_gpu::group_norm_film_act`] (`adagn_act`)
/// with zero stats-buffer allocation and zero-copy strided `[B, 2*C]` FiLM views. Falls back to
/// [`GroupNorm::forward_film_act`] / [`GroupNorm::forward`] otherwise.
pub(crate) fn group_norm_film_act(
    norm: &GroupNorm,
    x: &Tensor,
    film_scale: Option<&Tensor>,
    film_shift: Option<&Tensor>,
    act: NormAct,
) -> Result<Tensor> {
    if fused_world_ops_enabled()
        && !is_grad_enabled()
        && let Some(out) = try_gpu_adagn_act(norm, x, film_scale, film_shift, act)?
    {
        return Ok(out);
    }
    if film_scale.is_none() && film_shift.is_none() && act == NormAct::None {
        Ok(norm.forward(x)?)
    } else {
        Ok(norm.forward_film_act(x, film_scale, film_shift, act)?)
    }
}

fn gpu_float_ok(dt: DType, has_f16: bool) -> bool {
    dt == DType::F32 || (dt == DType::F16 && has_f16)
}

fn try_gpu_adagn_act(
    norm: &GroupNorm,
    x: &Tensor,
    film_scale: Option<&Tensor>,
    film_shift: Option<&Tensor>,
    act: NormAct,
) -> Result<Option<Tensor>> {
    try_gpu_adagn_act_with_policy(
        norm,
        x,
        film_scale,
        film_shift,
        act,
        false,
        true,
        |caps, _, batch, ng, units| {
            let need_portable = caps.max_storage_buffers < 7 || !caps.subgroups;
            let fast_on_gpu = units <= 1024 || batch.saturating_mul(ng) >= 64;
            !need_portable && !fast_on_gpu
        },
    )
}

/// Shared WebGPU-portable `GroupNorm + optional FiLM + optional activation` GPU inference fast path
/// reused by both `folo-world` and `folo-omni`, parameterized by adapter deferral policy.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn try_gpu_adagn_act_with_policy(
    norm: &GroupNorm,
    x: &Tensor,
    film_scale: Option<&Tensor>,
    film_shift: Option<&Tensor>,
    act: NormAct,
    allow_frozen_autograd: bool,
    swallow_not_supported: bool,
    should_defer: impl FnOnce(&folo_gpu::Capabilities, bool, usize, usize, usize) -> bool,
) -> Result<Option<Tensor>> {
    let dev = x.device();
    if dev.is_cpu() {
        return Ok(None);
    }
    if is_grad_enabled() {
        let frozen = allow_frozen_autograd
            && !x.requires_grad()
            && [norm.weight.as_ref(), norm.bias.as_ref(), film_scale, film_shift]
                .into_iter()
                .flatten()
                .all(|t| !t.requires_grad());
        if !frozen {
            return Ok(None);
        }
    }
    let Some(ctx) = folo_gpu::context_for(dev) else { return Ok(None) };
    let caps = ctx.caps();
    let (has_f16, x_dt, num_groups) = (caps.shader_f16, x.dtype(), norm.num_groups());
    let Ok((batch, channels, height, width)) = x.dims4() else { return Ok(None) };
    if caps.max_storage_buffers < 6
        || !gpu_float_ok(x_dt, has_f16)
        || batch == 0
        || channels == 0
        || channels != norm.num_channels()
        || num_groups == 0
        || !channels.is_multiple_of(num_groups)
        || height == 0
        || width == 0
    {
        return Ok(None);
    }
    let has_film = film_scale.is_some() || film_shift.is_some();
    let m = (channels / num_groups).saturating_mul(height).saturating_mul(width);
    let units = if m.is_multiple_of(4) { m / 4 } else { m };
    if should_defer(caps, has_film, batch, num_groups, units) {
        return Ok(None);
    }
    let dt_ok = |dt: DType| dt == DType::F32 || (dt == DType::F16 && x_dt == DType::F16 && has_f16);
    if [norm.weight.as_ref(), norm.bias.as_ref()]
        .into_iter()
        .flatten()
        .any(|p| p.device() != dev || !dt_ok(p.dtype()))
    {
        return Ok(None);
    }
    let align_film = |f: Option<&Tensor>| -> Result<Option<Option<Tensor>>> {
        let Some(t) = f else { return Ok(Some(None)) };
        let dims = t.dims();
        if t.device() != dev || (dims != [batch, channels] && dims != [batch, channels, 1, 1]) {
            return Ok(None);
        }
        if dt_ok(t.dtype()) {
            Ok(Some(None))
        } else if x_dt == DType::F32 && t.dtype() == DType::F16 {
            Ok(Some(Some(t.to_dtype(DType::F32)?)))
        } else {
            Ok(None)
        }
    };
    let (Some(fs_owned), Some(fb_owned)) = (align_film(film_scale)?, align_film(film_shift)?) else {
        return Ok(None);
    };
    let (fs_ref, fb_ref) = (fs_owned.as_ref().or(film_scale), fb_owned.as_ref().or(film_shift));

    match folo_gpu::group_norm_film_act(
        x,
        num_groups,
        norm.weight.as_ref(),
        norm.bias.as_ref(),
        fs_ref,
        fb_ref,
        norm.epsilon() as f32,
        act,
    ) {
        Ok(y) => Ok(Some(y)),
        Err(folo_core::Error::NotSupported { .. }) if swallow_not_supported => Ok(None),
        Err(e) => Err(WorldError::Core(e)),
    }
}

/// Run [`MultiHeadAttention`] with 2-D RoPE on `[B, N, D]` tokens.
///
/// On GPU adapters with `>= 10` storage buffers, delegates to [`MultiHeadAttention::forward_with`]
/// (which runs 1-dispatch packed `qkv_qk_norm_rope2d` + `flash_attn`). On 7–9 buffer adapters
/// (e.g. the 8-buffer WebGPU baseline where 10-buffer packed QKV falls back to unfused ops) or when
/// forced for parity tests, runs single-dispatch [`folo_gpu::qk_rmsnorm_rope2d`] for `Q` and `K`
/// (`2 → 1` dispatch each) followed by `Tensor::flash_attn_with`.
pub(crate) fn mha_rope2d_tokens(
    attn: &MultiHeadAttention,
    x: &Tensor,
    rope2d: &RoPE2d,
    grid_h: usize,
    grid_w: usize,
) -> Result<Tensor> {
    if fused_world_ops_enabled()
        && !is_grad_enabled()
        && let Some(merged) = try_gpu_mha_qk_rope2d_merged(attn, x, rope2d, grid_h, grid_w)?
    {
        return Ok(attn.out_proj.forward(&merged)?);
    }
    Ok(attn.forward_with(x, None, Some((rope2d, grid_h, grid_w)), None, None)?)
}

fn apply_qk_rope2d(
    raw: &Tensor,
    norm: &RmsNorm,
    rope2d: &RoPE2d,
    grid_h: usize,
    grid_w: usize,
) -> Result<Option<Tensor>> {
    match folo_gpu::qk_rmsnorm_rope2d(
        raw,
        norm.weight.as_ref(),
        &rope2d.cos_h,
        &rope2d.sin_h,
        &rope2d.cos_w,
        &rope2d.sin_w,
        grid_h,
        grid_w,
        norm.epsilon() as f32,
    ) {
        Ok(t) => Ok(Some(t)),
        Err(folo_core::Error::NotSupported { .. }) => Ok(None),
        Err(e) => Err(WorldError::Core(e)),
    }
}

struct GpuQkvRope {
    q: Tensor,
    k: Tensor,
    v: Tensor,
    b: usize,
    n: usize,
    d: usize,
}

#[allow(clippy::too_many_arguments)]
fn try_gpu_qk_rope2d_qkv(
    x: &Tensor,
    qkv: &Linear,
    q_norm: Option<&RmsNorm>,
    k_norm: Option<&RmsNorm>,
    cfg_dim: usize,
    qk_heads: usize,
    qk_hd: usize,
    v_heads: usize,
    v_hd: usize,
    skip_if_packed_qkv: bool,
    rope2d: &RoPE2d,
    grid_h: usize,
    grid_w: usize,
) -> Result<Option<GpuQkvRope>> {
    let dev = x.device();
    let Some(ctx) = folo_gpu::context_for(dev) else { return Ok(None) };
    let (max_bufs, has_f16) = (ctx.caps().max_storage_buffers, ctx.caps().shader_f16);
    let (Some(qn), Some(kn)) = (q_norm, k_norm) else { return Ok(None) };
    let Ok((b, n, d)) = x.dims3() else { return Ok(None) };
    if max_bufs < 7
        || (skip_if_packed_qkv && max_bufs >= 10 && !force_mha_qk_rope())
        || d != cfg_dim
        || b == 0
        || n == 0
        || grid_h.checked_mul(grid_w) != Some(n)
        || qk_hd < 4
        || !qk_hd.is_multiple_of(4)
        || qk_hd > FLASH_ATTN_MAX_HEAD_DIM
        || rope2d.head_dim() != qk_hd
        || grid_h > rope2d.max_h()
        || grid_w > rope2d.max_w()
        || !gpu_float_ok(x.dtype(), has_f16)
        || qkv.weight.device() != dev
        || !rope2d_tables_gpu_ok(rope2d, dev, has_f16)
        || !opt_weight_gpu_ok(qn.weight.as_ref(), dev, has_f16)
        || !opt_weight_gpu_ok(kn.weight.as_ref(), dev, has_f16)
    {
        return Ok(None);
    }
    let proj = qkv.forward(x)?;
    if !gpu_float_ok(proj.dtype(), has_f16) {
        return Ok(None);
    }
    let qd = qk_heads * qk_hd;
    let q_raw = proj.narrow(2, 0, qd)?.reshape([b, n, qk_heads, qk_hd])?.transpose(1, 2)?;
    let k_raw = proj.narrow(2, qd, qd)?.reshape([b, n, qk_heads, qk_hd])?.transpose(1, 2)?;
    let v = proj.narrow(2, 2 * qd, d)?.reshape([b, n, v_heads, v_hd])?.transpose(1, 2)?;
    let Some(q) = apply_qk_rope2d(&q_raw, qn, rope2d, grid_h, grid_w)? else {
        return Ok(None);
    };
    drop(q_raw);
    let Some(k) = apply_qk_rope2d(&k_raw, kn, rope2d, grid_h, grid_w)? else {
        return Ok(None);
    };
    drop((k_raw, proj));
    Ok(Some(GpuQkvRope { q, k, v, b, n, d }))
}

fn linear_proj_for_residual<'a>(layer: &'a Linear, x: &Tensor) -> Result<(Tensor, Option<&'a Tensor>)> {
    if !is_grad_enabled()
        && x.device().is_gpu()
        && x.dtype() == layer.weight.dtype()
        && folo_core::autocast_dtype().is_none()
        && let Some(bias) = layer.bias.as_ref()
        && x.rank() >= 2
    {
        let (o, i) = layer.weight.dims2()?;
        if x.dims().last() == Some(&i) {
            let rows = x.numel() / i.max(1);
            let mut out_shape = x.dims().to_vec();
            *out_shape.last_mut().expect("rank >= 2") = o;
            let y = x.reshape([rows, i])?.matmul(&layer.weight.t()?)?.reshape(out_shape)?;
            return Ok((y, Some(bias)));
        }
    }
    Ok((layer.forward(x)?, None))
}

/// Like [`mha_rope2d_tokens`], but on GPU inference splits off `out_proj.bias` so the caller can fuse
/// `delta + out_proj.bias` directly into the following gated-residual + LayerNorm/AdaLN dispatch.
pub(crate) fn mha_rope2d_tokens_for_residual<'a>(
    attn: &'a MultiHeadAttention,
    x: &Tensor,
    rope2d: &RoPE2d,
    grid_h: usize,
    grid_w: usize,
) -> Result<(Tensor, Option<&'a Tensor>)> {
    if !fused_world_ops_enabled() || is_grad_enabled() || !x.device().is_gpu() {
        return Ok((mha_rope2d_tokens(attn, x, rope2d, grid_h, grid_w)?, None));
    }
    if let Some(merged) = try_gpu_mha_qk_rope2d_merged(attn, x, rope2d, grid_h, grid_w)? {
        return linear_proj_for_residual(&attn.out_proj, &merged);
    }
    let cfg = attn.config();
    let (h, hd) = (cfg.num_heads, cfg.dim / cfg.num_heads);
    let valid_grid = x.dims3().ok().is_some_and(|(b, n, d)| {
        d == cfg.dim
            && b > 0
            && n > 0
            && grid_h.checked_mul(grid_w) == Some(n)
            && rope2d.head_dim() == hd
            && grid_h <= rope2d.max_h()
            && grid_w <= rope2d.max_w()
    });
    if !valid_grid {
        return Ok((attn.forward_with(x, None, Some((rope2d, grid_h, grid_w)), None, None)?, None));
    }
    let ch = rope2d.cos_h.narrow(0, 0, grid_h)?;
    let sh = rope2d.sin_h.narrow(0, 0, grid_h)?;
    let cw = rope2d.cos_w.narrow(0, 0, grid_w)?;
    let sw = rope2d.sin_w.narrow(0, 0, grid_w)?;
    let (qk_norm, w_q, w_k, eps_q, eps_k) = match (&attn.q_norm, &attn.k_norm) {
        (Some(qn), Some(kn)) => {
            (true, qn.weight.as_ref(), kn.weight.as_ref(), qn.epsilon() as f32, kn.epsilon() as f32)
        }
        _ => (false, None, None, 1e-6f32, 1e-6f32),
    };
    let scale = (hd as f64).powf(-0.5) as f32;
    let qkv = attn.qkv.forward(x)?;
    let merged = qkv.fused_qkv_flash_attn(
        h,
        qk_norm,
        w_q,
        w_k,
        eps_q,
        eps_k,
        Some((&ch, &sh, &cw, &sw, grid_h, grid_w)),
        scale,
        cfg.causal,
        true,
    )?;
    drop(qkv);
    linear_proj_for_residual(&attn.out_proj, &merged)
}

fn try_gpu_mha_qk_rope2d_merged(
    attn: &MultiHeadAttention,
    x: &Tensor,
    rope2d: &RoPE2d,
    grid_h: usize,
    grid_w: usize,
) -> Result<Option<Tensor>> {
    let cfg = attn.config();
    let h = cfg.num_heads;
    let hd = cfg.dim / h;
    // Prefer 1-dispatch packed `qkv_qk_norm_rope2d` when `max_storage_buffers >= 10` unless forced;
    // use 7-buffer WebGPU-portable `folo_gpu::qk_rmsnorm_rope2d` on 7..=9 buffer adapters.
    let Some(GpuQkvRope { q, k, v, b, n, d }) = try_gpu_qk_rope2d_qkv(
        x,
        &attn.qkv,
        attn.q_norm.as_ref(),
        attn.k_norm.as_ref(),
        cfg.dim,
        h,
        hd,
        h,
        hd,
        true,
        rope2d,
        grid_h,
        grid_w,
    )?
    else {
        return Ok(None);
    };
    let scale = (hd as f64).powf(-0.5) as f32;
    let out = Tensor::flash_attn_with(&q, &k, &v, scale, cfg.causal, 0, true)?.reshape([b, n, d])?;
    drop((q, k, v));
    Ok(Some(out))
}

/// Run [`DiffMultiHeadAttention`] with 2-D RoPE on `[B, N, D]` tokens.
///
/// On GPU inference (`!is_grad_enabled()`, `max_storage_buffers >= 7`, `qk_norm = true`, compatible
/// `qk_head_dim >= 4 && qk_head_dim % 4 == 0`, and fused world ops enabled), collapses per-subspace
/// `RmsNorm` + `RoPE2d` into one [`folo_gpu::qk_rmsnorm_rope2d`] dispatch for `Q` and one for `K`
/// (`4 → 2` dispatches per block) before the strict-`F32` FlashAttention differential subtraction and
/// per-head `subln` normalisation.
pub(crate) fn diff_attn_rope2d_tokens(
    attn: &DiffMultiHeadAttention,
    x: &Tensor,
    rope2d: &RoPE2d,
    grid_h: usize,
    grid_w: usize,
) -> Result<Tensor> {
    if fused_world_ops_enabled()
        && !is_grad_enabled()
        && let Some(merged) = try_gpu_diff_attn_qk_rope2d_merged(attn, x, rope2d, grid_h, grid_w)?
    {
        return Ok(attn.out_proj.forward(&merged)?);
    }
    Ok(attn.forward_with(x, None, Some((rope2d, grid_h, grid_w)), None)?)
}

/// Like [`diff_attn_rope2d_tokens`], splitting off `out_proj.bias` on GPU inference so the caller can
/// fuse `delta + out_proj.bias` into the following gated-residual + LayerNorm/AdaLN dispatch.
pub(crate) fn diff_attn_rope2d_tokens_for_residual<'a>(
    attn: &'a DiffMultiHeadAttention,
    x: &Tensor,
    rope2d: &RoPE2d,
    grid_h: usize,
    grid_w: usize,
) -> Result<(Tensor, Option<&'a Tensor>)> {
    if fused_world_ops_enabled()
        && !is_grad_enabled()
        && let Some(merged) = try_gpu_diff_attn_qk_rope2d_merged(attn, x, rope2d, grid_h, grid_w)?
    {
        return linear_proj_for_residual(&attn.out_proj, &merged);
    }
    Ok((attn.forward_with(x, None, Some((rope2d, grid_h, grid_w)), None)?, None))
}

fn try_gpu_diff_attn_qk_rope2d_merged(
    attn: &DiffMultiHeadAttention,
    x: &Tensor,
    rope2d: &RoPE2d,
    grid_h: usize,
    grid_w: usize,
) -> Result<Option<Tensor>> {
    let cfg = attn.config();
    let (h, dk, vd) = (cfg.num_heads, attn.qk_head_dim(), attn.v_head_dim());
    if !vd.is_multiple_of(dk) {
        return Ok(None);
    }
    let Some(GpuQkvRope { q, k, v, b, n, d }) = try_gpu_qk_rope2d_qkv(
        x,
        &attn.qkv,
        attn.q_norm.as_ref(),
        attn.k_norm.as_ref(),
        cfg.dim,
        2 * h,
        dk,
        h,
        vd,
        false,
        rope2d,
        grid_h,
        grid_w,
    )?
    else {
        return Ok(None);
    };

    let scale = (dk as f64).powf(-0.5) as f32;
    let v_dt = v.dtype();
    let lam = attn.lambda()?.reshape([1, 1, 1, 1])?;

    // Match `DiffMultiHeadAttention::forward_with`'s O(N) strict-F32 FlashAttention path.
    let ctx_f32 = folo_core::with_autocast(false, || -> Result<Tensor> {
        let q_c = match_dtype(&q, DType::F32)?;
        let k_c = match_dtype(&k, DType::F32)?;
        let v_f32 = match_dtype(&v, DType::F32)?;
        drop((q, k, v));
        let n_chunks = vd / dk;
        let mut chunks = Vec::with_capacity(n_chunks);
        for c in 0..n_chunks {
            let vc = if n_chunks == 1 { v_f32.clone() } else { v_f32.narrow(3, c * dk, dk)? };
            let vc2 =
                vc.unsqueeze(2)?.broadcast_to([b, h, 2, n, dk])?.contiguous()?.reshape([b, 2 * h, n, dk])?;
            drop(vc);
            let o_pair =
                Tensor::flash_attn(&q_c, &k_c, &vc2, scale, cfg.causal)?.reshape([b, h, 2, n, dk])?;
            drop(vc2);
            let o1 = o_pair.narrow(2, 0, 1)?.squeeze(2)?;
            let o2 = o_pair.narrow(2, 1, 1)?.squeeze(2)?;
            chunks.push(o1.sub(&o2.mul(&lam)?)?);
        }
        if chunks.len() == 1 { Ok(chunks.into_iter().next().unwrap()) } else { Ok(Tensor::cat(&chunks, 3)?) }
    })?;
    drop(lam);

    let merged = {
        let normed = folo_core::with_autocast(false, || -> Result<Tensor> {
            let subln_w = attn.subln.weight.as_ref().map(|w| match_dtype(w, DType::F32)).transpose()?;
            let s = ctx_f32
                .rms_norm(subln_w.as_ref(), attn.subln.epsilon() as f32)?
                .mul_scalar(1.0 - cfg.lambda_init)?;
            match_dtype(&s, v_dt)
        })?;
        drop(ctx_f32);
        normed.transpose(1, 2)?.reshape([b, n, d])?
    };
    Ok(Some(merged))
}

fn can_fuse_dit_residual(x: &Tensor, delta: &Tensor) -> bool {
    fused_world_ops_enabled()
        && !is_grad_enabled()
        && folo_core::autocast_dtype().is_none()
        && x.device().is_gpu()
        && x.dtype() == delta.dtype()
}

fn dit_gated_residual_fallback(
    x: &Tensor,
    delta: &Tensor,
    delta_bias: Option<&Tensor>,
    gate: &Tensor,
) -> Result<Tensor> {
    let d = match delta_bias {
        Some(b) => delta.add(b)?,
        None => delta.clone(),
    };
    let gated = AdaLNZero::gate(&d, gate)?;
    Ok(match_dtype(x, gated.dtype())?.add(&gated)?)
}

/// Fused GPU inference `x_out = x + gate * (delta + delta_bias)` + non-affine LayerNorm + AdaLN
/// `y = (1 + scale) * LN(x_out) + shift`, falling back cleanly to unfused ops on CPU, autograd,
/// mixed dtypes, constrained adapters, or when `FOLO_NO_FUSED_WORLD_OPS=1`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn dit_gated_residual_adaln(
    x: &Tensor,
    delta: &Tensor,
    delta_bias: Option<&Tensor>,
    gate: &Tensor,
    norm: &LayerNorm,
    scale: &Tensor,
    shift: &Tensor,
    write_x: bool,
) -> Result<(Option<Tensor>, Tensor)> {
    if can_fuse_dit_residual(x, delta)
        && norm.weight.is_none()
        && norm.bias.is_none()
        && let Some(out) = folo_gpu::try_norm_residual_adaln(
            x,
            delta,
            delta_bias,
            Some(gate),
            Some(scale),
            Some(shift),
            norm.epsilon() as f32,
            write_x,
            x.dtype(),
        )?
    {
        return Ok(out);
    }
    let x_new = dit_gated_residual_fallback(x, delta, delta_bias, gate)?;
    let y = norm.forward_adaln(&x_new, Some(scale), Some(shift))?;
    Ok((write_x.then_some(x_new), y))
}

/// Fused GPU inference `y = x + gate * (delta + delta_bias)` for standalone DiT residual updates
/// (e.g. before midpoint spatial memory or looped step modulation), falling back to unfused ops otherwise.
pub(crate) fn dit_gated_residual_add(
    x: &Tensor,
    delta: &Tensor,
    delta_bias: Option<&Tensor>,
    gate: &Tensor,
) -> Result<Tensor> {
    if can_fuse_dit_residual(x, delta)
        && let Some(y) = folo_gpu::try_gated_residual_add(x, delta, delta_bias, Some(gate), x.dtype())?
    {
        return Ok(y);
    }
    dit_gated_residual_fallback(x, delta, delta_bias, gate)
}

/// Shared GPU/dtype/RoPE/RmsNorm-weight eligibility check for [`folo_gpu::qk_rmsnorm_rope2d`].
#[doc(hidden)]
pub fn qk_rope2d_gpu_eligible(
    dev: folo_core::Device,
    check_dts: &[DType],
    norm_weights: &[Option<&Tensor>],
    rope2d: &RoPE2d,
    head_dim: usize,
    grid_h: usize,
    grid_w: usize,
) -> bool {
    if dev.is_cpu()
        || grid_h == 0
        || grid_w == 0
        || head_dim < 4
        || !head_dim.is_multiple_of(4)
        || head_dim != rope2d.head_dim()
        || grid_h > rope2d.max_h()
        || grid_w > rope2d.max_w()
    {
        return false;
    }
    let Some(ctx) = folo_gpu::context_for(dev) else { return false };
    let caps = ctx.caps();
    let has_f16 = caps.shader_f16;
    caps.max_storage_buffers >= 7
        && check_dts.iter().all(|&dt| gpu_float_ok(dt, has_f16))
        && norm_weights
            .iter()
            .copied()
            .flatten()
            .all(|w| w.device() == dev && gpu_float_ok(w.dtype(), has_f16) && w.dims() == [head_dim])
        && rope2d_tables_gpu_ok(rope2d, dev, has_f16)
}

fn opt_weight_gpu_ok(w: Option<&Tensor>, dev: folo_core::Device, has_f16: bool) -> bool {
    w.is_none_or(|t| t.device() == dev && gpu_float_ok(t.dtype(), has_f16))
}

fn rope2d_tables_gpu_ok(rope2d: &RoPE2d, dev: folo_core::Device, has_f16: bool) -> bool {
    let dt = rope2d.cos_h.dtype();
    gpu_float_ok(dt, has_f16)
        && [&rope2d.cos_h, &rope2d.sin_h, &rope2d.cos_w, &rope2d.sin_w]
            .into_iter()
            .all(|t| t.device() == dev && t.dtype() == dt)
}

#[cfg(all(test, not(target_arch = "wasm32")))]
#[test]
fn cpu_pool_scopes_world_overrides_even_on_unwind() {
    use folo_core::autograd::{is_bn_stats_update_enabled, no_bn_stats_update};
    use folo_core::{autocast, autocast_dtype, no_grad};

    let (_grad, _cast, _stats) = (no_grad(), autocast(), no_bn_stats_update());
    set_fused_world_ops_override(Some(false));
    set_force_mha_qk_rope_override(true);
    in_cpu_pool(|| {
        assert_eq!(plan_key_bits(), 2);
        assert!(!is_grad_enabled() && !is_bn_stats_update_enabled());
        assert_eq!(autocast_dtype(), Some(DType::F16));
        let here = std::thread::current().id();
        assert_eq!(in_cpu_pool(|| std::thread::current().id()), here);
        let panic = std::panic::catch_unwind(|| {
            in_cpu_pool(|| {
                set_fused_world_ops_override(Some(true));
                set_force_mha_qk_rope_override(false);
                panic!("interrupted rollout");
            });
        });
        assert!(panic.is_err());
        assert_eq!(plan_key_bits(), 2);
    });
    assert_eq!(plan_key_bits(), 2);
    set_fused_world_ops_override(None);
    set_force_mha_qk_rope_override(false);
}
