//! Teacher localization-quality IoU-head distillation (`distill.iou_gain`, `docs/MODEL.md` §8.9).
//!
//! For FOLO v2 students trained with `v2_iou_head = true` and a frozen teacher (or multi-teacher
//! ensemble) with `iou_head = true`, distills the teacher's calibrated localization-quality
//! probabilities `p_iou_T = sigmoid(iou_raw_T)` (`[B, 1, A]`, averaged across all teachers that
//! emit `iou_raw`) into the student's `iou_raw_S` (`[B, 1, A]`) via anchor-weighted Bernoulli KL:
//!
//! ```text
//! w_a      = max_c sigmoid(cls_raw_T)[b, c, a]                      // [B, 1, A]
//! KL(z, p) = softplus(z) - z * p - H(p),   H(p) = -p ln p - (1 - p) ln(1 - p)
//! L_kiou   = (1 / N) * sum_{b, a} w_a * KL(iou_raw_S[b, 0, a], p_iou_T[b, 0, a])
//! total    = B * iou_gain * L_kiou,   N = max(target_score_sum, 1.0)
//! ```
//!
//! Teacher probabilities and anchor weights are strictly detached under `no_grad` so gradients flow
//! only into `student_iou_raw`, with closed-form gradient
//! `d(total)/d(iou_raw_S) = B * iou_gain * w_a * (sigmoid(iou_raw_S) - p_iou_T) / N`.

use folo_core::{Result, Tensor, no_grad};

use super::{MAX_GAIN, as_f32_or_f16, bernoulli_entropy, check_f32_or_f16, check_inv_normaliser};
use crate::loss::terms::sum_fixed_order;
use crate::loss::{invalid, zero_connected};

const OP: &str = "iou_distill_loss";

fn iou_distill_unnorm(
    student_iou_raw: &Tensor,
    teacher_iou_prob: &Tensor,
    anchor_weights: &Tensor,
    gain: f32,
) -> Result<(Tensor, Option<usize>)> {
    if !(0.0..=MAX_GAIN).contains(&gain) {
        return Err(invalid(format!("{OP}: gain must be in 0..={MAX_GAIN}, got {gain}")));
    }
    let dev = student_iou_raw.device();
    if teacher_iou_prob.device() != dev || anchor_weights.device() != dev {
        return Err(invalid(format!(
            "{OP}: student_iou_raw ({dev:?}), teacher_iou_prob ({:?}), and anchor_weights ({:?}) must share a device",
            teacher_iou_prob.device(),
            anchor_weights.device()
        )));
    }
    let (b, c, a) = student_iou_raw.dims3().map_err(|_| {
        invalid(format!("{OP}: student_iou_raw {:?} must be [B, 1, A]", student_iou_raw.dims()))
    })?;
    if c != 1 || b == 0 || a == 0 {
        return Err(invalid(format!(
            "{OP}: student_iou_raw {:?} must be [B > 0, 1, A > 0]",
            student_iou_raw.dims()
        )));
    }
    if teacher_iou_prob.dims() != [b, 1, a] || anchor_weights.dims() != [b, 1, a] {
        return Err(invalid(format!(
            "{OP}: teacher_iou_prob {:?} and anchor_weights {:?} must match student_iou_raw [{b}, 1, {a}]",
            teacher_iou_prob.dims(),
            anchor_weights.dims()
        )));
    }

    let s_f32 = as_f32_or_f16(OP, student_iou_raw)?;
    if gain == 0.0 {
        check_f32_or_f16(OP, teacher_iou_prob)?;
        check_f32_or_f16(OP, anchor_weights)?;
        return Ok((zero_connected("iou_distill_zero", &[&s_f32])?, None));
    }

    let (p, h, w) = {
        let _g = no_grad();
        let p = as_f32_or_f16(OP, teacher_iou_prob)?.detach();
        let h = bernoulli_entropy(&p)?;
        let w = as_f32_or_f16(OP, anchor_weights)?.detach();
        (p, h, w)
    };

    let kl = s_f32.softplus()?.sub(&s_f32.mul(&p)?)?.sub(&h)?;
    let weighted = kl.mul(&w)?;
    Ok((sum_fixed_order(&weighted.sum(2, false)?)?, Some(b)))
}

/// Anchor-weighted Bernoulli KL distillation loss for FOLO v2's `iou_out` localization-quality
/// branch (`[B, 1, A]`).
///
/// - `student_iou_raw`: student raw IoU logits `[B, 1, A]` (`F32` or `F16`; computed in `F32`),
///   differentiable.
/// - `teacher_iou_prob`: frozen teacher IoU probabilities `sigmoid(iou_raw_T)` (or ensemble average
///   across IoU-head teachers), `[B, 1, A]`, detached internally under `no_grad`.
/// - `anchor_weights`: per-anchor objectness weights `w_a = max_c p_T[b, c, a]`, `[B, 1, A]`,
///   detached internally under `no_grad`.
/// - `target_score_sum`: unfloored supervised target-score sum `Σ T` (normalized by `max(tss, 1.0)`).
/// - `gain`: non-negative loss weight `∈ [0.0, MAX_GAIN]`.
///
/// Returns a rank-0 `F32` scalar scaled by `B * gain` to match [`super::distill_loss`] and
/// [`crate::loss::detection_loss`] batch scaling. When `gain == 0.0`, validates inputs and returns
/// a graph-connected zero scalar with exact zero gradients.
pub fn iou_distill_loss(
    student_iou_raw: &Tensor,
    teacher_iou_prob: &Tensor,
    anchor_weights: &Tensor,
    target_score_sum: f32,
    gain: f32,
) -> Result<Tensor> {
    let (sum, batch) = iou_distill_unnorm(student_iou_raw, teacher_iou_prob, anchor_weights, gain)?;
    let Some(b) = batch else { return Ok(sum) };
    let n = target_score_sum.max(1.0);
    sum.mul_scalar((b as f32) * gain / n)
}

/// Zero-sync device-normalised variant of [`iou_distill_loss`] taking a detached rank-0 `F32`
/// scalar `inv_normaliser` (`= 1.0 / max(target_score_sum, 1.0)`) on the same device.
pub fn iou_distill_loss_with_inv_normaliser(
    student_iou_raw: &Tensor,
    teacher_iou_prob: &Tensor,
    anchor_weights: &Tensor,
    inv_normaliser: &Tensor,
    gain: f32,
) -> Result<Tensor> {
    check_inv_normaliser(OP, student_iou_raw.device(), inv_normaliser)?;
    let (sum, batch) = iou_distill_unnorm(student_iou_raw, teacher_iou_prob, anchor_weights, gain)?;
    let Some(b) = batch else { return Ok(sum) };
    sum.mul_scalar((b as f32) * gain)?.mul(&inv_normaliser.detach())
}
