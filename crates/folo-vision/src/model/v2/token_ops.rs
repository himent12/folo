//! Token-stream helpers shared by [`super::VitStaBackbone`] and [`super::ConvNeXtBackbone`]: `F32` LayerNorm, the
//! LayerScale residual and the `Linear → GELU → Linear` tail that a ViT MLP and a ConvNeXt block have in common.

use std::sync::RwLock;

use folo_core::{DType, Tensor};
use folo_nn::{Forward, LayerNorm, Linear, Result};

use super::{cast_if_no_autocast, linear_no_bias_gpu, to_dtype_if_needed, to_f32};

crate::short_fns!(
    pub(super) fn align_input_dtype(x: &Tensor, target: DType) -> folo_core::Result<Tensor> => { let active_ac = folo_core::autocast_dtype().is_some() && folo_core::backend::computes_f16(x.device()); if x.dtype() != target && !active_ac { x.to_dtype(target) } else { Ok(x.clone()) } } => "Cast `x` to `target` unless autocast picks the operand dtypes itself.";
    pub(super) fn compute_dtype(dev: folo_core::Device, weight_dt: DType) -> DType => folo_core::autocast_dtype().filter(|_| folo_core::backend::computes_f16(dev)).unwrap_or(weight_dt) => "The dtype a convolution or linear layer with `weight_dt` weights computes in on `dev`: the autocast dtype where\nautocast is active and `dev` can compute it, else the dtype of the weights.";
    pub(super) fn layer_norm_f32(norm: &LayerNorm, x: &Tensor) -> Result<Tensor> => Ok(folo_core::with_autocast(false, || -> folo_core::Result<Tensor> { let w = norm.weight.as_ref().map(|t| to_f32(t.clone())).transpose()?; let b = norm.bias.as_ref().map(|t| to_f32(t.clone())).transpose()?; x.layer_norm(w.as_ref(), b.as_ref(), norm.epsilon() as f32) })?) => "LayerNorm of an `F32` tensor with `F32` parameters, outside autocast.";
    pub(super) fn layerscale_add(base: &Tensor, delta: &Tensor, ls: &Tensor) -> Result<Tensor> => Ok(folo_core::with_autocast(false, || -> folo_core::Result<Tensor> { base.add(&delta.mul(&to_f32(ls.clone())?.reshape([1, 1, ls.numel()])?)?) })?) => "`base + delta ⊙ ls` on `[B, N, C]` tokens in `F32`, outside autocast.";
);

/// `base + (d + b) ⊙ ls`, in one GPU dispatch when `fuse_add` allows it, cast to `out_dtype`.
pub(super) fn layerscale_add_fused_as(
    base: &Tensor,
    d: Tensor,
    b: Option<&Tensor>,
    ls: &Tensor,
    fuse_add: bool,
    out_dtype: DType,
) -> Result<Tensor> {
    if fuse_add && let Some(y) = folo_gpu::try_gated_residual_add(base, &d, b, Some(ls), out_dtype)? {
        return Ok(y);
    }
    let d32 = match b {
        Some(b) => folo_core::with_autocast(false, || to_f32(d)?.add(&to_f32(b.clone())?))?,
        None => to_f32(d)?,
    };
    Ok(to_dtype_if_needed(layerscale_add(base, &d32, ls)?, out_dtype)?)
}

crate::short_fns!(
    pub(super) fn layerscale_add_fused(base: &Tensor, d: Tensor, b: Option<&Tensor>, ls: &Tensor, fuse_add: bool,) -> Result<Tensor> => layerscale_add_fused_as(base, d, b, ls, fuse_add, DType::F32) => "`base + (d + b) ⊙ ls` in `F32`, in one GPU dispatch when `fuse_add` allows it.";
    pub(super) fn lin_cast(layer: &Linear, inp: &Tensor) -> Result<Tensor> => layer.forward(&cast_if_no_autocast(inp, layer.weight.dtype())?) => "Apply a `Linear` layer with active-precision/weight-dtype casting.";
);

/// Fused GPU `proj + bias + gamma * res + norm2` with exact unfused fallback.
pub(super) fn gpu_proj_res_norm(
    base: &Tensor,
    proj: &Linear,
    inp: &Tensor,
    gamma: &Tensor,
    norm2: &LayerNorm,
    next_dtype: DType,
) -> Result<(Tensor, Tensor)> {
    let (d, b) = linear_no_bias_gpu(proj, &cast_if_no_autocast(inp, proj.weight.dtype())?)?;
    if let Some((Some(t1), n2)) = folo_gpu::try_norm_residual_affine(
        base,
        &d,
        b,
        Some(gamma),
        norm2.weight.as_ref(),
        norm2.bias.as_ref(),
        norm2.epsilon() as f32,
        true,
        next_dtype,
    )? {
        return Ok((t1, n2));
    }
    let t1 = layerscale_add_fused(base, d, b, gamma, true)?;
    let n2 = cast_if_no_autocast(&layer_norm_f32(norm2, &t1)?, next_dtype)?;
    Ok((t1, n2))
}

crate::short_fns!(
    pub(super) fn gpu_proj_gated_res(base: &Tensor, layer: &Linear, inp: &Tensor, gamma: &Tensor, out_dtype: DType,) -> Result<Tensor> => { let (d, b) = linear_no_bias_gpu(layer, &cast_if_no_autocast(inp, layer.weight.dtype())?)?; layerscale_add_fused_as(base, d, b, gamma, true, out_dtype) } => "Fused GPU `linear + bias + gamma * res` (cast to `out_dtype`) with exact unfused fallback.";
);

crate::pub_structs! {
    /// Which fused GPU kernels a token block may use.
    ///
    /// Both passes of a checkpointed block must take the same path, so an adapter with too few storage slots for the
    /// backward kernel gives up the forward kernel as well.
    #[derive(Clone, Copy)]
    pub(super) struct TokenFusion {
        pub attn: bool => "Fused attention (8 slots).",
        pub norm_res: bool => "Fused residual + LayerNorm (9 slots).",
        pub add: bool => "Fused LayerScale residual (7 slots).",
        pub norm_planes: bool => "Fused transpose + LayerNorm + cast of an F16 map (7 slots).",
        pub act: bool => "Fused bias + GELU (5 slots).",
    }
}

impl TokenFusion {
    crate::short_fns!(
        pub(super) fn of(dev: folo_core::Device, in_checkpoint: bool) -> Self => { let slots = folo_gpu::effective_storage_slots(dev).unwrap_or(0); let fits = |need| !in_checkpoint || slots >= need; Self { attn: fits(8), norm_res: fits(9), add: fits(7), norm_planes: fits(7), act: fits(5) } };
    );
}

/// `base + ls ⊙ fc2(GELU(fc1(x)))` on `[B, N, C]` tokens. `base` is `F32`; the MLP runs in `mlp_dt`.
pub(super) fn gelu_mlp_residual(
    base: &Tensor,
    x: &Tensor,
    (fc1, fc2, ls): (&Linear, &Linear, &Tensor),
    mlp_dt: DType,
    fuse: TokenFusion,
) -> Result<Tensor> {
    let on_gpu = base.device().is_gpu();
    let h = if on_gpu && fuse.act {
        let (fc1_d, fc1_b) = linear_no_bias_gpu(fc1, x)?;
        if let Some(y) = folo_gpu::try_bias_act(&fc1_d, fc1_b, folo_gpu::BiasAct::Gelu, mlp_dt)? {
            y
        } else {
            let pre = match fc1_b {
                Some(b) if fc1_d.dtype() == b.dtype() => fc1_d.add(b)?,
                Some(b) => folo_core::with_autocast(false, || to_f32(fc1_d)?.add(&to_f32(b.clone())?))?,
                None => fc1_d,
            };
            to_dtype_if_needed(pre, mlp_dt)?.gelu()?
        }
    } else {
        to_dtype_if_needed(fc1.forward(x)?, mlp_dt)?.gelu()?
    };
    let h = align_input_dtype(&h, fc2.weight.dtype())?;
    if on_gpu && base.dtype() == DType::F32 && fuse.add {
        let (d, b) = linear_no_bias_gpu(fc2, &h)?;
        return layerscale_add_fused(base, d, b, ls, fuse.add);
    }
    layerscale_add(base, &to_f32(fc2.forward(&h)?)?, ls)
}

crate::short_fns!(
    pub(super) fn scene_vector(p5: &Tensor) -> Result<Tensor> => { let (b, c, h, w) = p5.dims4()?; Ok(folo_core::with_autocast(false, || -> folo_core::Result<Tensor> { let gap = to_f32(p5.clone())?.reshape([b, c, h * w])?.mean(2, false)?; gap.reshape([b, c / 2, 2])?.mean(2, false) })?) } => "Global scene vector `[B, c_p5 / 2]` in `F32` for [`super::FullPadGate`]: the mean of `p5` (`[B, c_p5, H, W]`)\nover space, averaged over pairs of channels.";
    fn promote_lru<K: PartialEq>(cache: &mut Vec<(K, Tensor)>, key: &K) -> Option<Tensor> => { let pos = cache.iter().rposition(|(k, _)| k == key)?; let entry = cache.remove(pos); let existing = entry.1.clone(); cache.push(entry); Some(existing) };
);

/// Bounded read-heavy LRU tensor cache lookup/insert, running `build` under `no_grad()`.
pub(super) fn lru_get_or_insert<K: PartialEq>(
    lock: &RwLock<Vec<(K, Tensor)>>,
    key: K,
    capacity: usize,
    build: impl FnOnce() -> Result<Tensor>,
) -> Result<Tensor> {
    let hit = {
        let cache = lock.read().expect("lru cache poisoned");
        cache.iter().rposition(|(k, _)| *k == key).map(|pos| (cache[pos].1.clone(), pos + 1 == cache.len()))
    };
    if let Some((val, is_mru)) = hit {
        return Ok(if is_mru {
            val
        } else {
            promote_lru(&mut lock.write().expect("lru cache poisoned"), &key).unwrap_or(val)
        });
    }
    let val = {
        let _g = folo_core::no_grad();
        build()?
    };
    let mut cache = lock.write().expect("lru cache poisoned");
    if let Some(existing) = promote_lru(&mut cache, &key) {
        return Ok(existing);
    }
    if cache.len() >= capacity {
        cache.remove(0);
    }
    cache.push((key, val.clone()));
    Ok(val)
}

/// Return a cached tensor on `dev`, regenerating via `build_cpu` under `no_grad()` on device switch so
/// switching devices never reads back a GPU tensor or holds the write lock across transfer.
pub(super) fn cached_device_tensor(
    cache: &RwLock<Tensor>,
    dev: folo_core::Device,
    build_cpu: impl FnOnce() -> Result<Tensor>,
) -> Result<Tensor> {
    {
        let guard = cache.read().expect("device tensor cache poisoned");
        if guard.device() == dev {
            return Ok(guard.clone());
        }
    }
    let fresh = {
        let _g = folo_core::no_grad();
        build_cpu()?.to_device(dev)?
    };
    let mut guard = cache.write().expect("device tensor cache poisoned");
    if guard.device() != dev {
        *guard = fresh;
    }
    Ok(guard.clone())
}
