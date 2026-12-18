//! WebGPU-portable fused GPU inference fast paths for `folo-world` built on
//! [`folo_gpu::group_norm_film_act`] (`adagn_act`) and [`folo_gpu::qk_rmsnorm_rope2d`].
//!
//! Every helper strictly guards GPU availability, adapter storage-buffer limits, float dtype
//! compatibility, and `!folo_core::is_grad_enabled()`, falling back transparently to the standard
//! differentiable `folo-nn` implementation during training/autograd, on CPU, on constrained adapters,
//! or when `FOLO_NO_FUSED_WORLD_OPS=1` is set for paired A/B benchmarking.

use std::cell::Cell;

use folo_core::{DType, NormAct, Tensor, is_grad_enabled};
use folo_nn::{DiffMultiHeadAttention, Forward, GroupNorm, MultiHeadAttention, RoPE2d};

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

/// Whether WebGPU-portable fused GPU world ops (`adagn_act`, `qk_rmsnorm_rope2d`) are enabled.
#[inline]
pub(crate) fn fused_world_ops_enabled() -> bool {
    match FUSED_WORLD_OPS_OVERRIDE.with(Cell::get) {
        1 => false,
        2 => true,
        _ => !env_fused_world_ops_disabled(),
    }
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
    let dev = x.device();
    let Some(ctx) = folo_gpu::context_for(dev) else {
        return Ok(None);
    };
    let caps = ctx.caps();
    if caps.max_storage_buffers < 6 {
        return Ok(None);
    }
    let has_f16 = caps.shader_f16;
    let x_dt = x.dtype();
    if !gpu_float_ok(x_dt, has_f16) {
        return Ok(None);
    }
    let Ok((batch, channels, height, width)) = x.dims4() else {
        return Ok(None);
    };
    if channels != norm.num_channels() || height == 0 || width == 0 {
        return Ok(None);
    }
    let num_groups = norm.num_groups();
    // On subgroup-capable desktop GPUs with >= 7 storage slots, `gn_film_fwd`'s 2-pass spatial split
    // distributes huge single-stream feature maps (`units > 1024`, `B * G < 64`) across all SMs,
    // whereas single-workgroup `adagn_act` shines on register-cached layers (`units <= 1024`),
    // high-occupancy batches (`B * G >= 64`), non-subgroup adapters, and 6-buffer WebGPU adapters
    // (where 7-slot `gn_film_fwd` cannot run at all).
    let hw = height.saturating_mul(width);
    let m = (channels / num_groups).saturating_mul(hw);
    let units = if m.is_multiple_of(4) { m / 4 } else { m };
    let need_portable = caps.max_storage_buffers < 7 || !caps.subgroups;
    let fast_on_gpu = units <= 1024 || batch.saturating_mul(num_groups) >= 64;
    if !need_portable && !fast_on_gpu {
        return Ok(None);
    }
    let param_ok = |t: &Tensor| {
        t.device() == dev
            && (t.dtype() == DType::F32 || (t.dtype() == DType::F16 && x_dt == DType::F16 && has_f16))
    };
    for p in [norm.weight.as_ref(), norm.bias.as_ref()].into_iter().flatten() {
        if !param_ok(p) {
            return Ok(None);
        }
    }
    // Match `GroupNorm::forward_film_act`: promote F16 FiLM views when `x` is F32, else pass
    // zero-copy strided `[B, 2*C]` `narrow` views straight into `folo_gpu::group_norm_film_act`.
    let align_film = |f: Option<&Tensor>| -> Result<Option<Option<Tensor>>> {
        let Some(t) = f else { return Ok(Some(None)) };
        if t.device() != dev {
            return Ok(None);
        }
        let dims = t.dims();
        if dims != [batch, channels] && dims != [batch, channels, 1, 1] {
            return Ok(None);
        }
        if t.dtype() == DType::F32 || (t.dtype() == DType::F16 && x_dt == DType::F16 && has_f16) {
            Ok(Some(None))
        } else if x_dt == DType::F32 && t.dtype() == DType::F16 {
            Ok(Some(Some(t.to_dtype(DType::F32)?)))
        } else {
            Ok(None)
        }
    };
    let Some(fs_owned) = align_film(film_scale)? else {
        return Ok(None);
    };
    let Some(fb_owned) = align_film(film_shift)? else {
        return Ok(None);
    };
    let fs_ref = fs_owned.as_ref().or(film_scale);
    let fb_ref = fb_owned.as_ref().or(film_shift);

    match folo_gpu::group_norm_film_act(
        x,
        norm.num_groups(),
        norm.weight.as_ref(),
        norm.bias.as_ref(),
        fs_ref,
        fb_ref,
        norm.epsilon() as f32,
        act,
    ) {
        Ok(y) => Ok(Some(y)),
        Err(folo_core::Error::NotSupported { .. }) => Ok(None),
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
        && let Some(out) = try_gpu_mha_qk_rope2d(attn, x, rope2d, grid_h, grid_w)?
    {
        return Ok(out);
    }
    Ok(attn.forward_with(x, None, Some((rope2d, grid_h, grid_w)), None, None)?)
}

fn try_gpu_mha_qk_rope2d(
    attn: &MultiHeadAttention,
    x: &Tensor,
    rope2d: &RoPE2d,
    grid_h: usize,
    grid_w: usize,
) -> Result<Option<Tensor>> {
    let dev = x.device();
    let Some(ctx) = folo_gpu::context_for(dev) else {
        return Ok(None);
    };
    let max_bufs = ctx.caps().max_storage_buffers;
    let force = force_mha_qk_rope();
    // Prefer 1-dispatch packed `qkv_qk_norm_rope2d` when `max_storage_buffers >= 10` unless forced;
    // use 7-buffer WebGPU-portable `folo_gpu::qk_rmsnorm_rope2d` on 7..=9 buffer adapters.
    if max_bufs < 7 || (max_bufs >= 10 && !force) {
        return Ok(None);
    }
    let (Some(qn), Some(kn)) = (&attn.q_norm, &attn.k_norm) else {
        return Ok(None);
    };
    let Ok((b, n, d)) = x.dims3() else {
        return Ok(None);
    };
    let cfg = attn.config();
    if d != cfg.dim || b == 0 || n == 0 || grid_h.checked_mul(grid_w) != Some(n) {
        return Ok(None);
    }
    let h = cfg.num_heads;
    let hd = d / h;
    if hd < 4 || !hd.is_multiple_of(4) || hd > FLASH_ATTN_MAX_HEAD_DIM {
        return Ok(None);
    }
    if rope2d.head_dim() != hd || grid_h > rope2d.max_h() || grid_w > rope2d.max_w() {
        return Ok(None);
    }
    let has_f16 = ctx.caps().shader_f16;
    if !gpu_float_ok(x.dtype(), has_f16)
        || attn.qkv.weight.device() != dev
        || !rope2d_tables_gpu_ok(rope2d, dev, has_f16)
        || !opt_weight_gpu_ok(qn.weight.as_ref(), dev, has_f16)
        || !opt_weight_gpu_ok(kn.weight.as_ref(), dev, has_f16)
    {
        return Ok(None);
    }
    let qkv = attn.qkv.forward(x)?;
    if !gpu_float_ok(qkv.dtype(), has_f16) {
        return Ok(None);
    }
    let q_raw = qkv.narrow(2, 0, d)?.reshape([b, n, h, hd])?.transpose(1, 2)?;
    let k_raw = qkv.narrow(2, d, d)?.reshape([b, n, h, hd])?.transpose(1, 2)?;
    let v = qkv.narrow(2, 2 * d, d)?.reshape([b, n, h, hd])?.transpose(1, 2)?;

    let q = match folo_gpu::qk_rmsnorm_rope2d(
        &q_raw,
        qn.weight.as_ref(),
        &rope2d.cos_h,
        &rope2d.sin_h,
        &rope2d.cos_w,
        &rope2d.sin_w,
        grid_h,
        grid_w,
        qn.epsilon() as f32,
    ) {
        Ok(t) => t,
        Err(folo_core::Error::NotSupported { .. }) => return Ok(None),
        Err(e) => return Err(WorldError::Core(e)),
    };
    let k = match folo_gpu::qk_rmsnorm_rope2d(
        &k_raw,
        kn.weight.as_ref(),
        &rope2d.cos_h,
        &rope2d.sin_h,
        &rope2d.cos_w,
        &rope2d.sin_w,
        grid_h,
        grid_w,
        kn.epsilon() as f32,
    ) {
        Ok(t) => t,
        Err(folo_core::Error::NotSupported { .. }) => return Ok(None),
        Err(e) => return Err(WorldError::Core(e)),
    };
    let scale = (hd as f64).powf(-0.5) as f32;
    let out = Tensor::flash_attn_with(&q, &k, &v, scale, cfg.causal, 0, true)?.reshape([b, n, d])?;
    Ok(Some(attn.out_proj.forward(&out)?))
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
        && let Some(out) = try_gpu_diff_attn_qk_rope2d(attn, x, rope2d, grid_h, grid_w)?
    {
        return Ok(out);
    }
    Ok(attn.forward_with(x, None, Some((rope2d, grid_h, grid_w)), None)?)
}

fn try_gpu_diff_attn_qk_rope2d(
    attn: &DiffMultiHeadAttention,
    x: &Tensor,
    rope2d: &RoPE2d,
    grid_h: usize,
    grid_w: usize,
) -> Result<Option<Tensor>> {
    let dev = x.device();
    let Some(ctx) = folo_gpu::context_for(dev) else {
        return Ok(None);
    };
    if ctx.caps().max_storage_buffers < 7 {
        return Ok(None);
    }
    let (Some(qn), Some(kn)) = (&attn.q_norm, &attn.k_norm) else {
        return Ok(None);
    };
    let Ok((b, n, d)) = x.dims3() else {
        return Ok(None);
    };
    let cfg = attn.config();
    if d != cfg.dim || b == 0 || n == 0 || grid_h.checked_mul(grid_w) != Some(n) {
        return Ok(None);
    }
    let h = cfg.num_heads;
    let dk = attn.qk_head_dim();
    let vd = attn.v_head_dim();
    if dk < 4 || !dk.is_multiple_of(4) || dk > FLASH_ATTN_MAX_HEAD_DIM || !vd.is_multiple_of(dk) {
        return Ok(None);
    }
    if rope2d.head_dim() != dk || grid_h > rope2d.max_h() || grid_w > rope2d.max_w() {
        return Ok(None);
    }
    let has_f16 = ctx.caps().shader_f16;
    if !gpu_float_ok(x.dtype(), has_f16)
        || attn.qkv.weight.device() != dev
        || !rope2d_tables_gpu_ok(rope2d, dev, has_f16)
        || !opt_weight_gpu_ok(qn.weight.as_ref(), dev, has_f16)
        || !opt_weight_gpu_ok(kn.weight.as_ref(), dev, has_f16)
    {
        return Ok(None);
    }

    let qkv = attn.qkv.forward(x)?;
    if !gpu_float_ok(qkv.dtype(), has_f16) {
        return Ok(None);
    }
    let qd = 2 * h * dk;
    let q_raw = qkv.narrow(2, 0, qd)?.reshape([b, n, 2 * h, dk])?.transpose(1, 2)?;
    let k_raw = qkv.narrow(2, qd, qd)?.reshape([b, n, 2 * h, dk])?.transpose(1, 2)?;
    let v = qkv.narrow(2, 2 * qd, d)?.reshape([b, n, h, vd])?.transpose(1, 2)?;

    let q = match folo_gpu::qk_rmsnorm_rope2d(
        &q_raw,
        qn.weight.as_ref(),
        &rope2d.cos_h,
        &rope2d.sin_h,
        &rope2d.cos_w,
        &rope2d.sin_w,
        grid_h,
        grid_w,
        qn.epsilon() as f32,
    ) {
        Ok(t) => t,
        Err(folo_core::Error::NotSupported { .. }) => return Ok(None),
        Err(e) => return Err(WorldError::Core(e)),
    };
    let k = match folo_gpu::qk_rmsnorm_rope2d(
        &k_raw,
        kn.weight.as_ref(),
        &rope2d.cos_h,
        &rope2d.sin_h,
        &rope2d.cos_w,
        &rope2d.sin_w,
        grid_h,
        grid_w,
        kn.epsilon() as f32,
    ) {
        Ok(t) => t,
        Err(folo_core::Error::NotSupported { .. }) => return Ok(None),
        Err(e) => return Err(WorldError::Core(e)),
    };

    let scale = (dk as f64).powf(-0.5) as f32;
    let v_dt = v.dtype();
    let lam = attn.lambda()?.reshape([1, 1, 1, 1])?;

    // Match `DiffMultiHeadAttention::forward_with`'s O(N) strict-F32 FlashAttention path.
    let ctx_f32 = folo_core::with_autocast(false, || -> Result<Tensor> {
        let q_c = match_dtype(&q, DType::F32)?;
        let k_c = match_dtype(&k, DType::F32)?;
        let v_f32 = match_dtype(&v, DType::F32)?;
        let n_chunks = vd / dk;
        let mut chunks = Vec::with_capacity(n_chunks);
        for c in 0..n_chunks {
            let vc = if n_chunks == 1 { v_f32.clone() } else { v_f32.narrow(3, c * dk, dk)? };
            let vc2 =
                vc.unsqueeze(2)?.broadcast_to([b, h, 2, n, dk])?.contiguous()?.reshape([b, 2 * h, n, dk])?;
            let o_pair =
                Tensor::flash_attn(&q_c, &k_c, &vc2, scale, cfg.causal)?.reshape([b, h, 2, n, dk])?;
            let o1 = o_pair.narrow(2, 0, 1)?.squeeze(2)?;
            let o2 = o_pair.narrow(2, 1, 1)?.squeeze(2)?;
            chunks.push(o1.sub(&o2.mul(&lam)?)?);
        }
        if chunks.len() == 1 { Ok(chunks.into_iter().next().unwrap()) } else { Ok(Tensor::cat(&chunks, 3)?) }
    })?;

    let normed = folo_core::with_autocast(false, || -> Result<Tensor> {
        let subln_w = attn.subln.weight.as_ref().map(|w| match_dtype(w, DType::F32)).transpose()?;
        let s = ctx_f32
            .rms_norm(subln_w.as_ref(), attn.subln.epsilon() as f32)?
            .mul_scalar(1.0 - cfg.lambda_init)?;
        match_dtype(&s, v_dt)
    })?;
    let merged = normed.transpose(1, 2)?.reshape([b, n, d])?;
    Ok(Some(attn.out_proj.forward(&merged)?))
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
