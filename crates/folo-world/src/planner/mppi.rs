//! Model Predictive Path Integral (MPPI) planner ([`super::PlannerKind::Mppi`]) with numerically
//! stable `f64` softmax importance weighting, exact verified final-trajectory scoring, and
//! warm-start sequence shifting.
//!
//! Compiles cleanly to `wasm32-unknown-unknown`.

use folo_data::world::{Action, ActionSpace};

use super::cem::{DistState, SamplingResult};

/// Compute numerically stable softmax importance weights `softmax((return_b - max_return) / temp)`
/// in `f64`, guaranteeing `sum(weights) == 1.0` with zero overflow or division by zero.
pub(crate) fn softmax_importance_weights(returns: &[f64], temperature: f32) -> Vec<f64> {
    if returns.is_empty() {
        return Vec::new();
    }
    let max_r = returns.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let temp = f64::from(temperature);
    let mut weights = Vec::with_capacity(returns.len());
    let mut sum = 0.0;
    for &ret in returns {
        let w = ((ret - max_r) / temp).exp();
        weights.push(w);
        sum += w;
    }
    if sum > 0.0 && sum.is_finite() {
        weights.iter_mut().for_each(|w| *w /= sum);
    } else {
        weights.fill(1.0 / returns.len() as f64);
    }
    weights
}

impl DistState {
    /// Refit from softmax weights and keep the first highest-return sample.
    pub(super) fn update_mppi(
        &mut self,
        space: &ActionSpace,
        sequences: &[Vec<Action>],
        returns: &[f64],
        temperature: f32,
        last: bool,
    ) -> usize {
        let weights = softmax_importance_weights(returns, temperature);
        let floor = if last { 0.0 } else { 0.15 };
        self.update_weighted(space, sequences, weights.iter().copied().enumerate(), floor, None);
        super::best_branch(returns)
    }

    /// Prefer a verified mode on ties. When it loses, warm-start continuous plans
    /// from the winning sample instead of a possibly unsafe average.
    pub(super) fn select_nominal(
        &mut self,
        best: &mut SamplingResult,
        candidate: Vec<Action>,
        ret: f64,
        surv: f64,
    ) {
        if ret >= best.ret {
            best.seq = candidate;
            best.ret = ret;
            best.surv = surv;
        } else if let Self::Continuous { means, .. } = self {
            for (mean, action) in means.iter_mut().zip(&best.seq) {
                match action {
                    Action::Continuous(values) => mean.clone_from(values),
                    Action::Discrete(_) => mean.fill(0.0),
                }
            }
        }
    }
}
