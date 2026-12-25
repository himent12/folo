//! Precomputed Vision Foundation Model (VFM) dense P5 / P4 cosine feature distillation (`docs/MODEL.md` §8.9).
//!
//! Student P5 (`stride 32`) and/or P4 (`stride 16`) features (`[B, C_s, H, W]`) are projected through
//! training-only `1×1` Conv2d adapters (`distill_adapter.vfm_p5`, `distill_adapter.vfm_p4`) to
//! `[B, C_vfm, H, W]`, cast to `F32` (AMP-safe), and aligned per spatial cell against
//! augmentation-warped, L2-normalized VFM target features:
//! ```text
//! pred_hat   = pred / sqrt(Σ_c pred² + 1e-12)
//! target_hat = target / sqrt(Σ_c target² + 1e-12)
//! cos[b,y,x] = Σ_c (pred_hat[b,c,y,x] · target_hat[b,c,y,x])
//! cell_loss  = (1 − cos) · mask
//! L_vfm      = gain · B · Σ(cell_loss) / max(Σ(mask), 1)
//! ```
//! Target and mask tensors are strictly detached under `no_grad`. When `gain == 0.0` or
//! `sum(mask) == 0`, returns a graph-connected zero scalar with exact zero gradients.

use folo_core::{DType, Error, Result, Tensor, no_grad};
use folo_nn::Conv2d;

use super::MAX_GAIN;
use super::adapters::forward_adapter_conv;
use crate::loss::invalid;
use crate::loss::terms::sum_fixed_order;

const NORM_EPS_SQ: f32 = 1e-12;

fn check_dtype(t: &Tensor) -> Result<()> {
    match t.dtype() {
        DType::F32 | DType::F16 => Ok(()),
        other => Err(Error::DTypeMismatch { op: "vfm_cosine_loss", expected: DType::F32, got: other }),
    }
}

fn as_f32(t: &Tensor) -> Result<Tensor> {
    match t.dtype() {
        DType::F32 => Ok(t.clone()),
        DType::F16 => t.to_dtype(DType::F32),
        other => Err(Error::DTypeMismatch { op: "vfm_cosine_loss", expected: DType::F32, got: other }),
    }
}

fn zero_vfm_loss(pred: &Tensor) -> Result<Tensor> {
    let dev = pred.device();
    let out = Tensor::zeros_with([], DType::F32, dev)?;
    let shape = pred.shape().clone();
    let dt = pred.dtype();
    Tensor::custom_op("vfm_zero", &[pred], out, move |_| Ok(vec![Some(Tensor::zeros_with(&shape, dt, dev)?)]))
}

/// Masked L2-normalized cosine feature distillation loss on projected P5 features.
///
/// - `pred`: projected student P5 tensor `[B, C_vfm, H, W]` (`F32` or `F16`; computed in `F32`).
/// - `target`: aligned VFM target tensor `[B, C_vfm, H, W]` (`F32` or `F16`, detached internally).
/// - `mask`: binary spatial validity mask `[B, 1, H, W]` (`F32` or `F16`, `1.0` valid / `0.0` pad or
///   missing image; detached internally).
/// - `gain`: non-negative loss weight `∈ [0.0, MAX_GAIN]`.
///
/// Returns a rank-0 `F32` scalar scaled by `gain * B` (matching [`crate::loss::detection_loss`],
/// [`super::distill_loss`], and [`super::cwd_loss`]). When `gain == 0.0` or `sum(mask) == 0`,
/// returns a graph-connected zero scalar with exact zero gradients.
pub fn vfm_cosine_loss(pred: &Tensor, target: &Tensor, mask: &Tensor, gain: f32) -> Result<Tensor> {
    if !(0.0..=MAX_GAIN).contains(&gain) {
        return Err(invalid(format!("vfm_cosine_loss: gain must be in 0..={MAX_GAIN}, got {gain}")));
    }
    let dev = pred.device();
    if target.device() != dev || mask.device() != dev {
        return Err(invalid(format!(
            "vfm_cosine_loss: pred ({dev:?}), target ({:?}), and mask ({:?}) must share a device",
            target.device(),
            mask.device()
        )));
    }
    let (b, c, h, w) = pred
        .dims4()
        .map_err(|_| invalid(format!("vfm_cosine_loss: pred {:?} must be [B, C, H, W]", pred.dims())))?;
    let t_dims = target
        .dims4()
        .map_err(|_| invalid(format!("vfm_cosine_loss: target {:?} must be [B, C, H, W]", target.dims())))?;
    let m_dims = mask
        .dims4()
        .map_err(|_| invalid(format!("vfm_cosine_loss: mask {:?} must be [B, 1, H, W]", mask.dims())))?;
    if t_dims != (b, c, h, w) {
        return Err(invalid(format!(
            "vfm_cosine_loss: target shape {:?} != pred shape {:?}",
            target.dims(),
            pred.dims()
        )));
    }
    if m_dims != (b, 1, h, w) {
        return Err(invalid(format!(
            "vfm_cosine_loss: mask shape {:?} != expected [{b}, 1, {h}, {w}]",
            mask.dims()
        )));
    }
    if b == 0 || c == 0 || h == 0 || w == 0 {
        return Err(invalid(format!("vfm_cosine_loss: shape [{b}, {c}, {h}, {w}] must be non-empty")));
    }

    check_dtype(pred)?;
    check_dtype(target)?;
    check_dtype(mask)?;
    if gain == 0.0 {
        return zero_vfm_loss(pred);
    }
    if folo_gpu::distill::supports_vfm(dev, [b, c, h, w]) {
        return folo_gpu::distill::vfm_cosine_loss(pred, target, mask, gain);
    }

    let pred_f32 = as_f32(pred)?;

    let (target_norm, mask_pos, mask_clean, zero_scalar) = {
        let _g = no_grad();
        let zero = Tensor::zeros_with([], DType::F32, dev)?;
        let m = as_f32(mask)?.detach().contiguous()?;
        let mask_pos = m.gt_scalar(0.0)?;
        let mask_clean = mask_pos.where_cond(&m, &zero)?;
        let t = as_f32(target)?.detach().contiguous()?;
        let t_clean = mask_pos.where_cond(&t, &zero)?;
        let t_inv = t_clean.square()?.sum(1, true)?.add_scalar(NORM_EPS_SQ)?.rsqrt()?;
        (t_clean.mul(&t_inv)?, mask_pos, mask_clean, zero)
    };

    let pred_c = pred_f32.contiguous()?;
    let pred_clean = mask_pos.where_cond(&pred_c, &zero_scalar)?;
    let pred_inv = pred_clean.square()?.sum(1, true)?.add_scalar(NORM_EPS_SQ)?.rsqrt()?;
    let pred_norm = pred_clean.mul(&pred_inv)?;
    let cos = pred_norm.mul(&target_norm)?.sum(1, true)?;
    let cell_loss = cos.rsub_scalar(1.0)?.mul(&mask_clean)?;
    let denom = {
        let _g = no_grad();
        sum_fixed_order(&mask_clean)?.maximum_scalar(1.0)?
    };
    sum_fixed_order(&cell_loss)?.div(&denom)?.mul_scalar(gain * b as f32)
}

fn vfm_projected_cosine_loss(
    op: &str,
    student_feat: &Tensor,
    adapter: &Conv2d,
    target: &Tensor,
    mask: &Tensor,
    gain: f32,
) -> Result<Tensor> {
    let pred = forward_adapter_conv(adapter, student_feat).map_err(|e| match e {
        folo_nn::Error::Core(ce) => ce,
        other => invalid(format!("{op}: adapter forward failed: {other}")),
    })?;
    vfm_cosine_loss(&pred, target, mask, gain)
}

/// Apply the training-only `1×1` P5 projection `adapter` to `student_p5` and evaluate [`vfm_cosine_loss`].
pub fn vfm_p5_cosine_loss(
    student_p5: &Tensor,
    adapter: &Conv2d,
    target: &Tensor,
    mask: &Tensor,
    gain: f32,
) -> Result<Tensor> {
    vfm_projected_cosine_loss("vfm_p5_cosine_loss", student_p5, adapter, target, mask, gain)
}

/// Apply the training-only `1×1` P4 projection `adapter` to `student_p4` and evaluate [`vfm_cosine_loss`].
pub fn vfm_p4_cosine_loss(
    student_p4: &Tensor,
    adapter: &Conv2d,
    target: &Tensor,
    mask: &Tensor,
    gain: f32,
) -> Result<Tensor> {
    vfm_projected_cosine_loss("vfm_p4_cosine_loss", student_p4, adapter, target, mask, gain)
}
