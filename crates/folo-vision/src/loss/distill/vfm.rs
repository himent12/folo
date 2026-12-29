//! Precomputed Vision Foundation Model (VFM) dense cosine and patch affinity distillation (`docs/MODEL.md` §8.9).
//!
//! For cosine distillation, P3, P4 and P5 features (`[B, C_s, H, W]`) are projected through
//! training-only `1×1` Conv2d adapters (`distill_adapter.vfm_p{3,4,5}`) to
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

use folo_core::{DType, Result, Tensor, no_grad};
use folo_nn::Conv2d;

use super::adapters::forward_adapter_conv;
use super::{MAX_GAIN, as_f32_or_f16, check_f32_or_f16};
use crate::loss::terms::sum_fixed_order;
use crate::loss::{invalid, zero_connected};

const NORM_EPS_SQ: f32 = 1e-12;

fn validate(
    op: &'static str,
    pred: &Tensor,
    target: &Tensor,
    mask: &Tensor,
    gain: f32,
    same_channels: bool,
) -> Result<[usize; 4]> {
    loss_error_if!(!(0.0..=MAX_GAIN).contains(&gain), "{op}: gain must be in 0..={MAX_GAIN}, got {gain}");
    let dev = pred.device();
    loss_error_if!(
        target.device() != dev || mask.device() != dev,
        "{op}: pred ({dev:?}), target ({:?}), and mask ({:?}) must share a device",
        target.device(),
        mask.device()
    );
    let (b, c, h, w) =
        pred.dims4().map_err(|_| invalid(format!("{op}: pred {:?} must be [B, C, H, W]", pred.dims())))?;
    let t_dims = target
        .dims4()
        .map_err(|_| invalid(format!("{op}: target {:?} must be [B, C, H, W]", target.dims())))?;
    let m_dims =
        mask.dims4().map_err(|_| invalid(format!("{op}: mask {:?} must be [B, 1, H, W]", mask.dims())))?;
    loss_error_if!(
        t_dims.1 == 0 || (t_dims.0, t_dims.2, t_dims.3) != (b, h, w) || (same_channels && t_dims.1 != c),
        "{op}: target shape {:?} is incompatible with pred shape {:?}",
        target.dims(),
        pred.dims()
    );
    loss_error_if!(
        m_dims != (b, 1, h, w),
        "{op}: mask shape {:?} != expected [{b}, 1, {h}, {w}]",
        mask.dims()
    );
    loss_error_if!(
        b == 0 || c == 0 || h == 0 || w == 0,
        "{op}: shape [{b}, {c}, {h}, {w}] must be non-empty"
    );

    check_f32_or_f16(op, pred)?;
    check_f32_or_f16(op, target)?;
    check_f32_or_f16(op, mask)?;
    Ok([b, c, h, w])
}

// Clean invalid cells before any arithmetic. Multiplication by zero would propagate masked NaNs.
fn normalized_features(
    op: &'static str,
    pred: &Tensor,
    target: &Tensor,
    mask: &Tensor,
) -> Result<(Tensor, Tensor, Tensor)> {
    let zero = Tensor::zeros_with([], DType::F32, pred.device())?;
    let (valid, weights) = {
        let _g = no_grad();
        let mask = as_f32_or_f16(op, mask)?.detach().contiguous()?;
        let valid = mask.gt_scalar(0.0)?;
        let weights = valid.where_cond(&mask, &zero)?;
        (valid, weights)
    };
    let normalize = |x: &Tensor| -> Result<Tensor> {
        let clean = valid.where_cond(&as_f32_or_f16(op, x)?.contiguous()?, &zero)?;
        let inv = clean.square()?.sum(1, true)?.add_scalar(NORM_EPS_SQ)?.rsqrt()?;
        clean.mul(&inv)
    };
    let target = {
        let _g = no_grad();
        normalize(&target.detach())?
    };
    Ok((normalize(pred)?, target, weights))
}

/// Masked L2-normalized cosine feature distillation loss on projected pyramid features.
///
/// - `pred`: projected student tensor `[B, C_vfm, H, W]` (`F32` or `F16`; computed in `F32`).
/// - `target`: aligned VFM target tensor `[B, C_vfm, H, W]` (`F32` or `F16`, detached internally).
/// - `mask`: binary spatial validity mask `[B, 1, H, W]` (`F32` or `F16`, `1.0` valid / `0.0` pad or
///   missing image; detached internally).
/// - `gain`: non-negative loss weight `∈ [0.0, MAX_GAIN]`.
///
/// Returns a rank-0 `F32` scalar scaled by `gain * B` (matching [`crate::loss::detection_loss`],
/// [`super::distill_loss`], and [`super::cwd_loss`]). When `gain == 0.0` or `sum(mask) == 0`,
/// returns a graph-connected zero scalar with exact zero gradients.
pub fn vfm_cosine_loss(pred: &Tensor, target: &Tensor, mask: &Tensor, gain: f32) -> Result<Tensor> {
    const OP: &str = "vfm_cosine_loss";
    let [b, c, h, w] = validate(OP, pred, target, mask, gain, true)?;
    if gain == 0.0 {
        return zero_connected("vfm_zero", &[pred]);
    }
    if folo_gpu::distill::supports_vfm(pred.device(), [b, c, h, w]) {
        return folo_gpu::distill::vfm_cosine_loss(pred, target, mask, gain);
    }

    let (pred_norm, target_norm, mask_clean) = normalized_features(OP, pred, target, mask)?;
    let cos = pred_norm.mul(&target_norm)?.sum(1, true)?;
    let cell_loss = cos.rsub_scalar(1.0)?.mul(&mask_clean)?;
    let denom = {
        let _g = no_grad();
        sum_fixed_order(&mask_clean)?.maximum_scalar(1.0)?
    };
    sum_fixed_order(&cell_loss)?.div(&denom)?.mul_scalar(gain * b as f32)
}

/// Match pairwise patch cosine similarities on raw student and detached teacher P5 features.
/// Each `[B, C, H, W]` input can have a different channel count. The detached `[B, 1, H, W]`
/// mask weights pairs within each image. Returns the F32 mean over all valid pairs times `gain * B`.
pub fn vfm_relation_loss(student: &Tensor, target: &Tensor, mask: &Tensor, gain: f32) -> Result<Tensor> {
    const OP: &str = "vfm_relation_loss";
    let [b, _, h, w] = validate(OP, student, target, mask, gain, false)?;
    if gain == 0.0 {
        return zero_connected("vfm_relation_zero", &[student]);
    }
    let (student, target, weights) = normalized_features(OP, student, target, mask)?;
    let gram = |x: Tensor| -> Result<Tensor> {
        let x = x.reshape([b, x.dims()[1], h * w])?;
        // Explicit F32 matmul bypasses AMP even when called inside an autocast region.
        x.t()?.matmul_as(&x, DType::F32)
    };
    let (teacher_gram, pairs, denom) = {
        let _g = no_grad();
        let m = weights.reshape([b, 1, h * w])?;
        let pairs = m.t()?.mul(&m)?;
        // Sum each image's outer product as (sum m)² without reducing the full pair grid.
        let denom = sum_fixed_order(&m.sum(2, false)?.square()?)?.maximum_scalar(1.0)?;
        (gram(target)?, pairs, denom)
    };
    let diff = gram(student)?.sub(&teacher_gram)?;
    sum_fixed_order(&diff.square()?.mul(&pairs)?)?.div(&denom)?.mul_scalar(gain * b as f32)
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

/// Apply the training-only `1×1` P3 projection `adapter` to `student_p3` and evaluate [`vfm_cosine_loss`].
pub fn vfm_p3_cosine_loss(
    student_p3: &Tensor,
    adapter: &Conv2d,
    target: &Tensor,
    mask: &Tensor,
    gain: f32,
) -> Result<Tensor> {
    vfm_projected_cosine_loss("vfm_p3_cosine_loss", student_p3, adapter, target, mask, gain)
}
