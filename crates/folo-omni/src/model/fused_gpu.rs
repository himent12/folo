//! Inference-only fused WGSL GPU dispatch wrappers for `folo-omni`:
//! - [`group_norm_film_act_infer`]: single-dispatch WebGPU-portable [`folo_gpu::group_norm_film_act`]
//!   (`adagn_act`, 6 storage buffers, zero stats-buffer allocation, zero-copy strided `FiLM` views).
//! - [`adagn_res_block_infer`]: executes [`folo_world::AdaGnResBlock`] using `adagn_act` for both
//!   `norm1` (`GELU`) and `norm2 + film` (`AdaGN + GELU`).
//! - [`qk_rmsnorm_rope2d_infer`]: single-dispatch WebGPU-portable [`folo_gpu::qk_rmsnorm_rope2d`]
//!   (7 storage buffers, zero `rstd` allocation, direct `RoPE2d` table indexing).
//!
//! Set `FOLO_NO_FUSED_OMNI_OPS=1` (or call [`set_fused_omni_ops_enabled`] in paired A/B benches)
//! to bypass these fused GPU entry points on the exact same binary without recompiling.

use std::cell::Cell;
use std::sync::OnceLock;

use folo_core::{DType, NormAct, Tensor, is_grad_enabled};
use folo_nn::{Forward, GroupNorm, MultiHeadAttention, RmsNorm, RoPE2d};
use folo_world::AdaGnResBlock;

use super::ops::match_dtype;
use crate::error::Result;

static DEFAULT_FUSED_OMNI_OPS: OnceLock<bool> = OnceLock::new();

fn default_fused_omni_ops() -> bool {
    *DEFAULT_FUSED_OMNI_OPS.get_or_init(|| {
        #[cfg(not(target_arch = "wasm32"))]
        let disabled = std::env::var_os("FOLO_NO_FUSED_OMNI_OPS")
            .is_some_and(|v| !v.is_empty() && v != "0" && !v.eq_ignore_ascii_case("false"));
        #[cfg(target_arch = "wasm32")]
        let disabled = false;
        !disabled
    })
}

thread_local! {
    /// Thread-local runtime override for fused omni WGSL ops, initialised from `FOLO_NO_FUSED_OMNI_OPS`.
    static FUSED_OMNI_OPS: Cell<bool> = Cell::new(default_fused_omni_ops());
}

/// Whether `folo-omni` dispatches fused WGSL GPU inference kernels (`group_norm_film_act` and
/// `qk_rmsnorm_rope2d`) on the current thread. Enabled by default unless `FOLO_NO_FUSED_OMNI_OPS=1`
/// is set.
#[inline]
pub fn fused_omni_ops_enabled() -> bool {
    FUSED_OMNI_OPS.with(Cell::get)
}

/// Override [`fused_omni_ops_enabled`] on the current thread (primarily for paired A/B benchmarks
/// and parity tests on a single binary without recompiling). Returns the previous state.
pub fn set_fused_omni_ops_enabled(on: bool) -> bool {
    FUSED_OMNI_OPS.with(|c| c.replace(on))
}

/// Maximum per-group units (`(C / G) * H * W / 4` when `VEC4`, else `(C / G) * H * W`) for which
/// single-workgroup-per-group `adagn_act` is preferred over the native 2-pass spatial-split
/// GroupNorm when `ng = B * G < 256` on subgroup-capable adapters with `>= 8` (FiLM) / `>= 6`
/// (plain) storage buffers.
///
/// Matches `ADAGN_CACHE_MAX = GN_CACHE_MAX = 1024`: below this threshold `adagn_act` runs in a
/// single register-cached pass with zero stats-buffer allocation; above it (with small `ng`),
/// native 2-pass spatial-split saturates wide GPU SMs. On non-subgroup adapters (e.g. DX12 WARP /
/// WebGPU) and constrained 6/7-buffer adapters (where 8-buffer split FiLM cannot run), `adagn_act`
/// is always selected regardless of size (matching `folo_world::model::fused_ops`).
const ADAGN_SINGLE_WG_MAX_UNITS_SMALL_NG: usize = 1024;

fn opt_param_dtype_ok(p: &Tensor, x_dt: DType, f16_ok: bool) -> bool {
    match p.dtype() {
        DType::F32 => true,
        DType::F16 => x_dt == DType::F16 && f16_ok,
        _ => false,
    }
}

fn align_film_dtype(x_dt: DType, p: Option<&Tensor>) -> Result<Option<Tensor>> {
    let Some(t) = p else { return Ok(None) };
    if x_dt == DType::F32 && t.dtype() == DType::F16 {
        Ok(Some(t.to_dtype(DType::F32)?))
    } else {
        Ok(Some(t.clone()))
    }
}

/// Execute `GroupNorm + optional FiLM + optional GELU/SiLU`, dispatching PR #1215's single-dispatch
/// [`folo_gpu::group_norm_film_act`] (`adagn_act`) on eligible GPU inference tensors and falling
/// back cleanly to [`GroupNorm::forward_film_act`] / [`GroupNorm::forward`] on CPU, autograd,
/// `FOLO_NO_FUSED_OMNI_OPS=1`, or unsupported adapters/shapes.
pub(crate) fn group_norm_film_act_infer(
    norm: &GroupNorm,
    x: &Tensor,
    film_scale: Option<&Tensor>,
    film_shift: Option<&Tensor>,
    act: NormAct,
) -> Result<Tensor> {
    if fused_omni_ops_enabled()
        && let Some(out) = try_fused_group_norm_film_act(norm, x, film_scale, film_shift, act)?
    {
        return Ok(out);
    }
    if film_scale.is_none() && film_shift.is_none() && act == NormAct::None {
        Ok(norm.forward(x)?)
    } else {
        Ok(norm.forward_film_act(x, film_scale, film_shift, act)?)
    }
}

fn try_fused_group_norm_film_act(
    norm: &GroupNorm,
    x: &Tensor,
    film_scale: Option<&Tensor>,
    film_shift: Option<&Tensor>,
    act: NormAct,
) -> Result<Option<Tensor>> {
    let dev = x.device();
    if dev.is_cpu() {
        return Ok(None);
    }
    let inference_ok = !is_grad_enabled()
        || (!x.requires_grad()
            && norm.weight.as_ref().is_none_or(|t| !t.requires_grad())
            && norm.bias.as_ref().is_none_or(|t| !t.requires_grad())
            && film_scale.is_none_or(|t| !t.requires_grad())
            && film_shift.is_none_or(|t| !t.requires_grad()));
    if !inference_ok {
        return Ok(None);
    }
    let Ok((batch, channels, height, width)) = x.dims4() else {
        return Ok(None);
    };
    let num_groups = norm.num_groups();
    if batch == 0
        || channels == 0
        || channels != norm.num_channels()
        || num_groups == 0
        || !channels.is_multiple_of(num_groups)
        || height == 0
        || width == 0
    {
        return Ok(None);
    }
    let Some(ctx) = folo_gpu::context_for(dev) else {
        return Ok(None);
    };
    let caps = ctx.caps();
    if caps.max_storage_buffers < 6 {
        return Ok(None);
    }
    let x_dt = x.dtype();
    let f16_ok = caps.shader_f16;
    if !(x_dt == DType::F32 || (x_dt == DType::F16 && f16_ok)) {
        return Ok(None);
    }
    // On subgroup-capable adapters with >= 8 (FiLM) / >= 6 (plain) storage buffers, huge
    // low-occupancy groups (`B * G < 256` with very large per-group spatial work) can saturate
    // more SMs via the backend's 2-pass spatial-split kernel, while small/medium groups and
    // non-subgroup adapters (e.g. DX12 WARP / WebGPU) benefit from single-dispatch zero-stats
    // `adagn_act` (matching `folo_world::model::fused_ops::try_gpu_adagn_act`).
    let has_film = film_scale.is_some() || film_shift.is_some();
    let need_backend_slots = if has_film { 8 } else { 6 };
    if caps.subgroups && caps.max_storage_buffers >= need_backend_slots {
        let ng = batch.saturating_mul(num_groups);
        let m = (channels / num_groups).saturating_mul(height).saturating_mul(width);
        let units = if m.is_multiple_of(4) { m / 4 } else { m };
        if ng < 256 && units > ADAGN_SINGLE_WG_MAX_UNITS_SMALL_NG {
            return Ok(None);
        }
    }

    for p in [norm.weight.as_ref(), norm.bias.as_ref()].into_iter().flatten() {
        if p.device() != dev || !opt_param_dtype_ok(p, x_dt, f16_ok) {
            return Ok(None);
        }
    }
    for f in [film_scale, film_shift].into_iter().flatten() {
        let d = f.dims();
        let dt_ok = opt_param_dtype_ok(f, x_dt, f16_ok) || (x_dt == DType::F32 && f.dtype() == DType::F16);
        if f.device() != dev || !dt_ok || (d != [batch, channels] && d != [batch, channels, 1, 1]) {
            return Ok(None);
        }
    }
    let fs = align_film_dtype(x_dt, film_scale)?;
    let fb = align_film_dtype(x_dt, film_shift)?;

    let y = folo_gpu::group_norm_film_act(
        x,
        num_groups,
        norm.weight.as_ref(),
        norm.bias.as_ref(),
        fs.as_ref(),
        fb.as_ref(),
        norm.epsilon() as f32,
        act,
    )?;
    Ok(Some(y))
}

/// Run [`folo_world::AdaGnResBlock`] using fused [`group_norm_film_act_infer`] on GPU inference
/// (preserving zero-copy strided `[B, 2 * C]` `FiLM::project` slices), falling back to
/// `block.forward(x, cond)` on CPU, training/autograd, or when `FOLO_NO_FUSED_OMNI_OPS=1`.
pub(crate) fn adagn_res_block_infer(block: &AdaGnResBlock, x: &Tensor, cond: &Tensor) -> Result<Tensor> {
    if !fused_omni_ops_enabled() || x.device().is_cpu() || is_grad_enabled() {
        return Ok(block.forward(x, cond)?);
    }
    let h = group_norm_film_act_infer(&block.norm1, x, None, None, NormAct::Gelu)?;
    let h = block.conv1.forward(&h)?;
    let (scale, shift) = block.film.project(cond)?;
    let h = group_norm_film_act_infer(&block.norm2, &h, Some(&scale), Some(&shift), NormAct::Gelu)?;
    let res = match &block.skip {
        Some(proj) => proj.forward(x)?,
        None => x.clone(),
    };
    let res = match_dtype(&res, h.dtype())?;
    let p = block.conv2.config().params();
    Ok(h.conv2d_add(&block.conv2.weight, block.conv2.bias.as_ref(), &res, &p)?)
}

/// Execute `optional RmsNorm + 2-D spatial RoPE` on `[B, H, grid_h * grid_w, D]`, dispatching
/// PR #1215's single-dispatch [`folo_gpu::qk_rmsnorm_rope2d`] on eligible GPU inference tensors
/// and falling back cleanly to `RmsNorm::forward` + `RoPE2d::apply` otherwise.
pub(crate) fn qk_rmsnorm_rope2d_infer(
    x: &Tensor,
    norm: Option<&RmsNorm>,
    rope2d: &RoPE2d,
    grid_h: usize,
    grid_w: usize,
) -> Result<Tensor> {
    if fused_omni_ops_enabled()
        && let Some(out) = try_fused_qk_rmsnorm_rope2d(x, norm, rope2d, grid_h, grid_w)?
    {
        return Ok(out);
    }
    let y = match norm {
        Some(n) => n.forward(x)?,
        None => x.clone(),
    };
    Ok(rope2d.apply(&y, grid_h, grid_w)?)
}

/// Pre-`qkv` eligibility check shared by `try_mha_2d_portable_fused` and
/// `DiffBottleneckAttnBlock::forward_tokens` so ineligible inputs fall back before running `qkv`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn can_fuse_qk_rmsnorm_rope2d(
    x: &Tensor,
    qkv_weight: &Tensor,
    q_norm: Option<&RmsNorm>,
    k_norm: Option<&RmsNorm>,
    rope2d: &RoPE2d,
    head_dim: usize,
    grid_h: usize,
    grid_w: usize,
) -> bool {
    if !fused_omni_ops_enabled() || is_grad_enabled() {
        return false;
    }
    let dev = x.device();
    if dev.is_cpu() || qkv_weight.device() != dev {
        return false;
    }
    let (Some(qn), Some(kn)) = (q_norm, k_norm) else {
        return false;
    };
    if grid_h == 0
        || grid_w == 0
        || head_dim < 4
        || !head_dim.is_multiple_of(4)
        || head_dim != rope2d.head_dim()
        || grid_h > rope2d.max_h()
        || grid_w > rope2d.max_w()
    {
        return false;
    }
    let Some(ctx) = folo_gpu::context_for(dev) else {
        return false;
    };
    let caps = ctx.caps();
    if caps.max_storage_buffers < 7 {
        return false;
    }
    let f16_ok = caps.shader_f16;
    let dt_ok = |dt: DType| dt == DType::F32 || (dt == DType::F16 && f16_ok);
    if !dt_ok(x.dtype()) || !dt_ok(qkv_weight.dtype()) {
        return false;
    }
    for w in [qn.weight.as_ref(), kn.weight.as_ref()].into_iter().flatten() {
        if w.device() != dev || !dt_ok(w.dtype()) || w.dims() != [head_dim] {
            return false;
        }
    }
    let tab_dt = rope2d.cos_h.dtype();
    dt_ok(tab_dt)
        && [&rope2d.cos_h, &rope2d.sin_h, &rope2d.cos_w, &rope2d.sin_w]
            .iter()
            .all(|t| t.device() == dev && t.dtype() == tab_dt)
}

fn try_fused_qk_rmsnorm_rope2d(
    x: &Tensor,
    norm: Option<&RmsNorm>,
    rope2d: &RoPE2d,
    grid_h: usize,
    grid_w: usize,
) -> Result<Option<Tensor>> {
    // `folo_gpu::qk_rmsnorm_rope2d` always normalises by `rsqrt(mean(x^2) + eps)` (`weight: None`
    // means unweighted RMSNorm, NOT skipping RMSNorm), so `norm: None` must fall back to pure RoPE.
    let Some(norm) = norm else {
        return Ok(None);
    };
    let dev = x.device();
    if dev.is_cpu() {
        return Ok(None);
    }
    let weight = norm.weight.as_ref();
    let inference_ok = !is_grad_enabled()
        || (!x.requires_grad()
            && weight.is_none_or(|t| !t.requires_grad())
            && !rope2d.cos_h.requires_grad()
            && !rope2d.sin_h.requires_grad()
            && !rope2d.cos_w.requires_grad()
            && !rope2d.sin_w.requires_grad());
    if !inference_ok {
        return Ok(None);
    }
    let Ok((_, _, seq_len, head_dim)) = x.dims4() else {
        return Ok(None);
    };
    if head_dim < 4
        || !head_dim.is_multiple_of(4)
        || head_dim != rope2d.head_dim()
        || grid_h > rope2d.max_h()
        || grid_w > rope2d.max_w()
        || grid_h.checked_mul(grid_w) != Some(seq_len)
    {
        return Ok(None);
    }
    let Some(ctx) = folo_gpu::context_for(dev) else {
        return Ok(None);
    };
    let caps = ctx.caps();
    if caps.max_storage_buffers < 7 {
        return Ok(None);
    }
    let f16_ok = caps.shader_f16;
    let dt_ok = |dt: DType| dt == DType::F32 || (dt == DType::F16 && f16_ok);
    if !dt_ok(x.dtype()) {
        return Ok(None);
    }
    if let Some(w) = weight
        && (w.device() != dev || !dt_ok(w.dtype()) || w.dims() != [head_dim])
    {
        return Ok(None);
    }
    let tab_dt = rope2d.cos_h.dtype();
    if !dt_ok(tab_dt)
        || [&rope2d.cos_h, &rope2d.sin_h, &rope2d.cos_w, &rope2d.sin_w]
            .iter()
            .any(|t| t.device() != dev || t.dtype() != tab_dt)
    {
        return Ok(None);
    }
    let eps = norm.epsilon() as f32;
    let y = folo_gpu::qk_rmsnorm_rope2d(
        x,
        weight,
        &rope2d.cos_h,
        &rope2d.sin_h,
        &rope2d.cos_w,
        &rope2d.sin_w,
        grid_h,
        grid_w,
        eps,
    )?;
    Ok(Some(y))
}

/// WebGPU-portable (`7 <= max_storage_buffers < 10`) fused 2-D attention fast path for standard
/// [`MultiHeadAttention`]: on native GPUs (`max_storage_buffers >= 10`), [`MultiHeadAttention::forward_2d`]
/// already runs 2-dispatch `fused_qkv_flash_attn`; on 8-buffer WebGPU adapters where 10-buffer
/// `qkv_qk_norm_rope2d` is unavailable, this dispatches single-kernel [`qk_rmsnorm_rope2d_infer`]
/// on Q and K before [`Tensor::flash_attn_with`].
pub(crate) fn try_mha_2d_portable_fused(
    attn: &MultiHeadAttention,
    x: &Tensor,
    rope2d: &RoPE2d,
) -> Result<Option<Tensor>> {
    if !fused_omni_ops_enabled() || x.device().is_cpu() || is_grad_enabled() {
        return Ok(None);
    }
    let Some(ctx) = folo_gpu::context_for(x.device()) else {
        return Ok(None);
    };
    let slots = ctx.caps().max_storage_buffers;
    if !(7..10).contains(&slots) {
        return Ok(None);
    }
    let Ok((b, c, gh, gw)) = x.dims4() else {
        return Ok(None);
    };
    let cfg = attn.config();
    if b == 0 || c != cfg.dim {
        return Ok(None);
    }
    let h = cfg.num_heads;
    let hd = c / h;
    if !can_fuse_qk_rmsnorm_rope2d(
        x,
        &attn.qkv.weight,
        attn.q_norm.as_ref(),
        attn.k_norm.as_ref(),
        rope2d,
        hd,
        gh,
        gw,
    ) {
        return Ok(None);
    }
    let n = gh * gw;
    let tokens = x.reshape([b, c, n])?.transpose(1, 2)?;
    let qkv = attn.qkv.forward(&tokens)?;
    let q_raw = qkv.narrow(2, 0, c)?.reshape([b, n, h, hd])?.transpose(1, 2)?;
    let k_raw = qkv.narrow(2, c, c)?.reshape([b, n, h, hd])?.transpose(1, 2)?;
    let v = qkv.narrow(2, 2 * c, c)?.reshape([b, n, h, hd])?.transpose(1, 2)?;
    let q = qk_rmsnorm_rope2d_infer(&q_raw, attn.q_norm.as_ref(), rope2d, gh, gw)?;
    let k = qk_rmsnorm_rope2d_infer(&k_raw, attn.k_norm.as_ref(), rope2d, gh, gw)?;
    let scale = (hd as f64).powf(-0.5) as f32;
    let out = Tensor::flash_attn_with(&q, &k, &v, scale, cfg.causal, 0, true)?.reshape([b, n, c])?;
    let proj = attn.out_proj.forward(&out)?;
    Ok(Some(proj.transpose(1, 2)?.contiguous()?.reshape([b, c, gh, gw])?))
}
