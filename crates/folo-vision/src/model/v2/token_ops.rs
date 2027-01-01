//! Token-stream helpers shared by [`super::VitStaBackbone`] and [`super::ConvNeXtBackbone`]: `F32` LayerNorm, the
//! LayerScale residual and the `Linear → GELU → Linear` tail that a ViT MLP and a ConvNeXt block have in common.

use folo_core::{DType, Tensor};
use folo_nn::{Forward, LayerNorm, Linear, Result};

use super::{linear_no_bias_gpu, to_dtype_if_needed, to_f32};

/// Cast `x` to `target` unless autocast picks the operand dtypes itself.
pub(super) fn align_input_dtype(x: &Tensor, target: DType) -> folo_core::Result<Tensor> {
    let active_ac = folo_core::autocast_dtype().is_some() && folo_core::backend::computes_f16(x.device());
    if x.dtype() != target && !active_ac { x.to_dtype(target) } else { Ok(x.clone()) }
}

/// The dtype a convolution or linear layer with `weight_dt` weights computes in on `dev`: the autocast dtype where
/// autocast is active and `dev` can compute it, else the dtype of the weights.
pub(super) fn compute_dtype(dev: folo_core::Device, weight_dt: DType) -> DType {
    folo_core::autocast_dtype().filter(|_| folo_core::backend::computes_f16(dev)).unwrap_or(weight_dt)
}

/// LayerNorm of an `F32` tensor with `F32` parameters, outside autocast.
pub(super) fn layer_norm_f32(norm: &LayerNorm, x: &Tensor) -> Result<Tensor> {
    Ok(folo_core::with_autocast(false, || -> folo_core::Result<Tensor> {
        let w = norm.weight.as_ref().map(|t| to_f32(t.clone())).transpose()?;
        let b = norm.bias.as_ref().map(|t| to_f32(t.clone())).transpose()?;
        x.layer_norm(w.as_ref(), b.as_ref(), norm.epsilon() as f32)
    })?)
}

/// `base + delta ⊙ ls` on `[B, N, C]` tokens in `F32`, outside autocast.
pub(super) fn layerscale_add(base: &Tensor, delta: &Tensor, ls: &Tensor) -> Result<Tensor> {
    Ok(folo_core::with_autocast(false, || -> folo_core::Result<Tensor> {
        base.add(&delta.mul(&to_f32(ls.clone())?.reshape([1, 1, ls.numel()])?)?)
    })?)
}

/// `base + (d + b) ⊙ ls`, in one GPU dispatch when `fuse_add` allows it.
pub(super) fn layerscale_add_fused(
    base: &Tensor,
    d: Tensor,
    b: Option<&Tensor>,
    ls: &Tensor,
    fuse_add: bool,
) -> Result<Tensor> {
    if fuse_add && let Some(y) = folo_gpu::try_gated_residual_add(base, &d, b, Some(ls), DType::F32)? {
        return Ok(y);
    }
    let d32 = match b {
        Some(b) => folo_core::with_autocast(false, || to_f32(d)?.add(&to_f32(b.clone())?))?,
        None => to_f32(d)?,
    };
    layerscale_add(base, &d32, ls)
}

/// Which fused GPU kernels a token block may use.
///
/// Both passes of a checkpointed block must take the same path, so an adapter with too few storage slots for the
/// backward kernel gives up the forward kernel as well.
#[derive(Clone, Copy)]
pub(super) struct TokenFusion {
    /// Fused attention (8 slots).
    pub attn: bool,
    /// Fused residual + LayerNorm (9 slots).
    pub norm_res: bool,
    /// Fused LayerScale residual (7 slots).
    pub add: bool,
    /// Fused transpose + LayerNorm + cast of an F16 map (7 slots).
    pub norm_planes: bool,
    /// Fused bias + GELU (5 slots).
    pub act: bool,
}

impl TokenFusion {
    pub(super) fn of(dev: folo_core::Device, in_checkpoint: bool) -> Self {
        let slots = folo_gpu::effective_storage_slots(dev).unwrap_or(0);
        let fits = |need| !in_checkpoint || slots >= need;
        Self { attn: fits(8), norm_res: fits(9), add: fits(7), norm_planes: fits(7), act: fits(5) }
    }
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

/// Global scene vector `[B, c_p5 / 2]` in `F32` for [`super::FullPadGate`]: the mean of `p5` (`[B, c_p5, H, W]`)
/// over space, averaged over pairs of channels.
pub(super) fn scene_vector(p5: &Tensor) -> Result<Tensor> {
    let (b, c, h, w) = p5.dims4()?;
    Ok(folo_core::with_autocast(false, || -> folo_core::Result<Tensor> {
        let gap = to_f32(p5.clone())?.reshape([b, c, h * w])?.mean(2, false)?;
        gap.reshape([b, c / 2, 2])?.mean(2, false)
    })?)
}
