//! Offline supervision for fully scored discrete decisions and export of normalized policies.

use folo_core::{DType, Tensor, no_grad, with_autocast};
use folo_nn::{Forward, Linear};

use crate::error::{OmniError, Result};
use crate::model::ops::match_dtype;

use super::{OmniActorCritic, validate_feature_input};

impl OmniActorCritic {
    /// Distill a table of teacher returns into the discrete policy and every live Q critic.
    ///
    /// Supply features `[B, D]`, finite action values `[B, A]` in reward units, a finite positive
    /// temperature in the same units, and optional nonnegative example weights `[B]`. Each row
    /// must score **every** action, e.g. by evaluating all branches of a planner. Missing outcomes
    /// in ordinary logged transitions are unknown and must not be filled in with zero.
    ///
    /// Returns two differentiable F32 scalars. The first is the actor cross-entropy against
    /// `softmax(values / temperature)`. The second is the mean symlog two-hot cross-entropy
    /// across the actions and critic ensemble. Each loss averages weighted examples over B,
    /// so scaling all weights scales both losses. Teacher values and weights are detached.
    /// Gradients reach the features unless the caller detaches them. This method leaves optimizer
    /// steps and target updates to the caller (see [`Self::ema_update_targets`]).
    pub fn distill_action_values(
        &self,
        features: &Tensor,
        values: &Tensor,
        temperature: f32,
        weights: Option<&Tensor>,
    ) -> Result<(Tensor, Tensor)> {
        let Some(critics) = &self.q_critics else {
            return Err(OmniError::Invalid("distill_action_values requires discrete Q critics".into()));
        };
        if !temperature.is_finite() || temperature <= 0.0 || !temperature.recip().is_finite() {
            return Err(OmniError::Invalid(
                "distill_action_values needs a positive finite temperature with finite reciprocal".into(),
            ));
        }
        validate_feature_input(features, self.config.feature_dim, self.device(), "distill_action_values")?;
        let (b, _) = features.dims2()?;
        let a = critics.num_actions();
        if values.dims() != [b, a] || values.device() != self.device() {
            return Err(OmniError::Invalid(format!(
                "distill_action_values expected [{b}, {a}] action values on {:?}",
                self.device()
            )));
        }
        if let Some(w) = weights
            && (w.dims() != [b] || w.device() != self.device())
        {
            return Err(OmniError::Invalid(format!(
                "distill_action_values expected [{b}] example weights on {:?}",
                self.device()
            )));
        }
        let policy = self.forward_actor(features)?;
        let members = self.forward_q_critic_logits(features)?;
        with_autocast(false, || {
            let targets = match_dtype(&values.detach(), DType::F32)?;
            // At low temperature, center first to avoid overflowing a large common
            // return offset. At high temperature, divide first so opposite-sign
            // extremes cannot overflow their difference. Scale both operands by
            // a power of two for temperatures whose F32 reciprocal is subnormal.
            let logits = if temperature < 1.0 {
                targets.sub(&targets.max(1, true)?)?.div_scalar(temperature)?
            } else if temperature > f32::MIN_POSITIVE.recip() {
                targets.mul_scalar(0.125)?.div_scalar(temperature * 0.125)?
            } else {
                targets.div_scalar(temperature)?
            };
            let teacher = logits.softmax(1)?;
            let mut ce = teacher.mul(&policy.discrete_log_probs()?)?.sum(1, false)?.neg()?;
            let action_weights = if let Some(w) = weights {
                let w = match_dtype(&w.detach(), DType::F32)?;
                ce = ce.mul(&w)?;
                Some(w.unsqueeze(1)?.expand([b, a])?.reshape([b * a])?)
            } else {
                None
            };
            let flat = targets.reshape([b * a])?;
            let mut sum = Tensor::zeros_with([], DType::F32, self.device())?;
            for member in &members {
                let logits = member.reshape([b * a, self.config.twohot.num_bins])?;
                let loss = self.twohot_loss_from_logits(&logits, &flat, action_weights.as_ref())?;
                sum = sum.add(&loss)?;
            }
            Ok((ce.mean_all()?, sum.div_scalar(members.len() as f32)?))
        })
    }

    /// Export an independent CPU F32 copy that accepts raw features in place of standardized ones.
    ///
    /// Train the source on `(x - mean) / std` with fixed training-set statistics. This method
    /// folds the same transform into the first linear projection of the actor and every live and
    /// target critic, preserving their distinct weights. The result uses the ordinary checkpoint
    /// format and adds no operations to inference. Use the same positive standard-deviation
    /// floor in training and export. Small scales with large offsets can lose precision.
    /// Rejects excessive F32 cancellation at the training mean. Check representative inputs
    /// on the deployment device before use, especially if converting weights to F16.
    pub fn with_folded_input_normalization(&self, mean: &[f32], std: &[f32]) -> Result<Self> {
        if !self.device().is_cpu() || self.weight_dtype() != DType::F32 {
            return Err(OmniError::Invalid("folding input normalization requires a CPU F32 model".into()));
        }
        let width = self.config.feature_dim;
        if mean.len() != width
            || std.len() != width
            || mean.iter().any(|v| !v.is_finite())
            || std.iter().any(|v| !v.is_finite() || *v <= 0.0)
        {
            return Err(OmniError::Invalid(format!(
                "expected {width} finite means and {width} finite positive standard deviations"
            )));
        }
        let _ng = no_grad();
        let copy = self.clone_weights()?;
        let center = Tensor::from_slice(mean, [1, width])?;
        with_autocast(false, || {
            for projection in copy.input_projections() {
                fold_input(projection, mean, std, &center)?;
            }
            Ok::<_, OmniError>(())
        })?;
        Ok(copy)
    }
}

fn fold_input(projection: &Linear, mean: &[f32], std: &[f32], center: &Tensor) -> Result<()> {
    let bias = projection
        .bias
        .as_ref()
        .ok_or_else(|| OmniError::Invalid("folding requires a biased first projection".into()))?;
    let mut w = projection.weight.to_vec::<f32>()?;
    let original = bias.to_vec::<f32>()?;
    let mut b = original.clone();
    for (row, offset) in w.chunks_exact_mut(mean.len()).zip(&mut b) {
        let mut corrected = f64::from(*offset);
        for ((value, scale), center) in row.iter_mut().zip(std).zip(mean) {
            *value /= scale;
            corrected -= f64::from(*value) * f64::from(*center);
        }
        *offset = corrected as f32;
    }
    if w.iter().chain(&b).any(|v| !v.is_finite()) {
        return Err(OmniError::Invalid("non-finite projection after folding input normalization".into()));
    }
    projection.weight.copy_from(&Tensor::from_vec(w, projection.weight.dims())?)?;
    bias.copy_from(&Tensor::from_vec(b, bias.dims())?)?;
    // The standardized mean is zero, so its original output is exactly the bias.
    // Check the real linear operation, including rounding of the corrected bias.
    let actual = projection.forward(center)?.to_vec::<f32>()?;
    if actual.iter().zip(original).any(|(&a, b)| !a.is_finite() || (a - b).abs() > 1e-4 * (1.0 + b.abs())) {
        return Err(OmniError::Invalid(
            "folding loses precision at the input mean; keep explicit normalization or raise the training scale floor".into(),
        ));
    }
    Ok(())
}
