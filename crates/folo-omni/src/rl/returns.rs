//! DreamerV3 survival-weighted imagination TD(λ) returns ([`compute_imagination_lambda_returns`]),
//! cumulative discount/survival weights ([`compute_survival_weights`]), and percentile EMA return
//! normalization ([`ReturnNormalizer`]).
//!
//! 100% `wasm32-unknown-unknown`-clean with deterministic `f64` inner accumulation.

use serde::{Deserialize, Serialize};

use crate::error::{OmniError, Result};

/// Compute exact DreamerV3 survival-weighted TD(λ) returns backward across `H` imagined steps
/// for `B` parallel trajectories.
///
/// # Arguments
/// - `rewards`: `[H][B]` imagined per-step rewards `r_h` (from neural reward and/or object objectives).
/// - `alive_probs`: `[H][B]` imagined continuation probabilities `alive_h = 1 - done_prob_h` in `[0.0, 1.0]`.
/// - `bootstrap_values`: `[H + 1][B]` slow-EMA target critic values `[V(s_0), ..., V(s_H)]`.
/// - `gamma`: discount factor in `[0.0, 1.0]`.
/// - `lambda`: TD(λ) trace parameter in `[0.0, 1.0]` (`0.0` = 1-step TD, `1.0` = H-step MC + bootstrap,
///   `0.95` = DreamerV3 default).
///
/// # Recursion (`h = H - 1` down to `0`, in `f64`)
/// Let `G_H = V(s_H)` and `cont_h = gamma * alive_h`. Then:
/// `G_h = r_h + cont_h * ((1 - lambda) * V(s_{h + 1}) + lambda * G_{h + 1})`.
/// At the final step `h = H - 1`, `G_H == V(s_H)`, so `G_{H - 1} = r_{H - 1} + cont_{H - 1} * V(s_H)`.
pub fn compute_imagination_lambda_returns(
    rewards: &[Vec<f32>],
    alive_probs: &[Vec<f32>],
    bootstrap_values: &[Vec<f32>],
    gamma: f32,
    lambda: f32,
) -> Result<Vec<Vec<f32>>> {
    if !gamma.is_finite() || !(0.0..=1.0).contains(&gamma) {
        return Err(OmniError::Invalid(format!(
            "compute_imagination_lambda_returns: gamma must be finite and in [0.0, 1.0], got {gamma}"
        )));
    }
    if !lambda.is_finite() || !(0.0..=1.0).contains(&lambda) {
        return Err(OmniError::Invalid(format!(
            "compute_imagination_lambda_returns: lambda must be finite and in [0.0, 1.0], got {lambda}"
        )));
    }
    if rewards.len() != alive_probs.len() {
        return Err(OmniError::Invalid(format!(
            "compute_imagination_lambda_returns: rewards horizon ({}) != alive_probs horizon ({})",
            rewards.len(),
            alive_probs.len()
        )));
    }

    let horizon = rewards.len();
    if horizon == 0 {
        if bootstrap_values.len() > 1 {
            return Err(OmniError::Invalid(format!(
                "compute_imagination_lambda_returns: empty horizon expects 0 or 1 bootstrap_values rows, got {}",
                bootstrap_values.len()
            )));
        }
        for (row_idx, row) in bootstrap_values.iter().enumerate() {
            for (b, &v) in row.iter().enumerate() {
                if !v.is_finite() {
                    return Err(OmniError::Invalid(format!(
                        "compute_imagination_lambda_returns: bootstrap_values[{row_idx}][{b}] is non-finite ({v})"
                    )));
                }
            }
        }
        return Ok(Vec::new());
    }
    if bootstrap_values.len() != horizon + 1 {
        return Err(OmniError::Invalid(format!(
            "compute_imagination_lambda_returns: expected {} bootstrap_values rows (H + 1), got {}",
            horizon + 1,
            bootstrap_values.len()
        )));
    }

    let batch = rewards[0].len();
    if batch == 0 {
        return Err(OmniError::Invalid(
            "compute_imagination_lambda_returns: batch size B must be >= 1".into(),
        ));
    }
    for h in 0..horizon {
        if rewards[h].len() != batch || alive_probs[h].len() != batch {
            return Err(OmniError::Invalid(format!(
                "compute_imagination_lambda_returns: step {h} batch mismatch (rewards={}, alive={}, expected {batch})",
                rewards[h].len(),
                alive_probs[h].len()
            )));
        }
        for b in 0..batch {
            let r = rewards[h][b];
            if !r.is_finite() {
                return Err(OmniError::Invalid(format!(
                    "compute_imagination_lambda_returns: rewards[{h}][{b}] is non-finite ({r})"
                )));
            }
            let a = alive_probs[h][b];
            if !a.is_finite() || !(0.0..=1.0).contains(&a) {
                return Err(OmniError::Invalid(format!(
                    "compute_imagination_lambda_returns: alive_probs[{h}][{b}] must be finite and in [0.0, 1.0], got {a}"
                )));
            }
        }
    }
    for (h, row) in bootstrap_values.iter().enumerate() {
        if row.len() != batch {
            return Err(OmniError::Invalid(format!(
                "compute_imagination_lambda_returns: bootstrap_values[{h}] len ({}) != batch ({batch})",
                row.len()
            )));
        }
        for (b, &v) in row.iter().enumerate() {
            if !v.is_finite() {
                return Err(OmniError::Invalid(format!(
                    "compute_imagination_lambda_returns: bootstrap_values[{h}][{b}] is non-finite ({v})"
                )));
            }
        }
    }

    let g = f64::from(gamma);
    let lam = f64::from(lambda);
    let one_minus_lam = 1.0 - lam;
    let mut returns = vec![vec![0.0f32; batch]; horizon];
    let mut next_ret: Vec<f64> = bootstrap_values[horizon].iter().map(|&v| f64::from(v)).collect();

    for h in (0..horizon).rev() {
        for b in 0..batch {
            let r_h = f64::from(rewards[h][b]);
            let cont_h = g * f64::from(alive_probs[h][b]);
            let v_next = f64::from(bootstrap_values[h + 1][b]);
            let ret_h = r_h + cont_h * (one_minus_lam * v_next + lam * next_ret[b]);
            let ret_f32 = ret_h as f32;
            if !ret_f32.is_finite() {
                return Err(OmniError::Invalid(format!(
                    "compute_imagination_lambda_returns: return at step {h}, branch {b} ({ret_h}) overflowed f32"
                )));
            }
            returns[h][b] = ret_f32;
            next_ret[b] = ret_h;
        }
    }

    Ok(returns)
}

/// Compute DreamerV3 cumulative imagined survival/discount weights `w_h` (`[H][B]`):
/// `w_0[b] = 1.0`, `w_h[b] = w_{h - 1}[b] * gamma * alive_{h - 1}[b]`.
pub fn compute_survival_weights(alive_probs: &[Vec<f32>], gamma: f32) -> Result<Vec<Vec<f32>>> {
    if !gamma.is_finite() || !(0.0..=1.0).contains(&gamma) {
        return Err(OmniError::Invalid(format!(
            "compute_survival_weights: gamma must be finite and in [0.0, 1.0], got {gamma}"
        )));
    }
    let horizon = alive_probs.len();
    if horizon == 0 {
        return Ok(Vec::new());
    }
    let batch = alive_probs[0].len();
    if batch == 0 {
        return Err(OmniError::Invalid("compute_survival_weights: batch size B must be >= 1".into()));
    }
    let g = f64::from(gamma);
    let mut weights = vec![vec![0.0f32; batch]; horizon];
    let mut cur = vec![1.0f64; batch];
    for h in 0..horizon {
        if alive_probs[h].len() != batch {
            return Err(OmniError::Invalid(format!(
                "compute_survival_weights: alive_probs[{h}] len ({}) != batch ({batch})",
                alive_probs[h].len()
            )));
        }
        for b in 0..batch {
            let a = alive_probs[h][b];
            if !a.is_finite() || !(0.0..=1.0).contains(&a) {
                return Err(OmniError::Invalid(format!(
                    "compute_survival_weights: alive_probs[{h}][{b}] must be finite and in [0.0, 1.0], got {a}"
                )));
            }
            weights[h][b] = cur[b] as f32;
            cur[b] = (cur[b] * g * f64::from(a)).clamp(0.0, 1.0);
        }
    }
    Ok(weights)
}

/// DreamerV3 percentile EMA return normalizer (Hafner et al., 2023).
///
/// Tracks running EMAs of the 5th (`ema_lo`) and 95th (`ema_hi`) return percentiles across
/// imagination rollouts and divides advantages by `scale = max(ema_hi - ema_lo, floor)`, making
/// policy-gradient updates invariant to arbitrary reward scales while preventing noise amplification
/// on near-constant returns.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ReturnNormalizer {
    /// EMA decay in `[0.0, 1.0)` (default `0.99`).
    pub decay: f32,
    /// Minimum denominator scale floor (`> 0.0`, default `1.0`).
    pub floor: f32,
    /// Lower quantile in `[0.0, 0.5)` (default `0.05`).
    pub low_quantile: f32,
    /// Upper quantile in `(0.5, 1.0]` (default `0.95`).
    pub high_quantile: f32,
    /// Running EMA of the lower return percentile.
    pub ema_lo: f32,
    /// Running EMA of the upper return percentile.
    pub ema_hi: f32,
    /// Whether at least one batch has initialized `(ema_lo, ema_hi)`.
    pub initialized: bool,
}

impl Default for ReturnNormalizer {
    fn default() -> Self {
        Self {
            decay: 0.99,
            floor: 1.0,
            low_quantile: 0.05,
            high_quantile: 0.95,
            ema_lo: 0.0,
            ema_hi: 0.0,
            initialized: false,
        }
    }
}

impl ReturnNormalizer {
    /// Construct a validated [`ReturnNormalizer`] with standard 5th/95th percentile tracking.
    pub fn new(decay: f32, floor: f32) -> Result<Self> {
        let norm = Self { decay, floor, ..Self::default() };
        norm.validate()?;
        Ok(norm)
    }

    /// Validate all normalizer parameters and state.
    pub fn validate(&self) -> Result<()> {
        if !self.decay.is_finite() || !(0.0..1.0).contains(&self.decay) {
            return Err(OmniError::Invalid(format!(
                "ReturnNormalizer: decay must be finite and in [0.0, 1.0), got {}",
                self.decay
            )));
        }
        if !self.floor.is_finite() || self.floor <= 0.0 {
            return Err(OmniError::Invalid(format!(
                "ReturnNormalizer: floor must be finite and > 0.0, got {}",
                self.floor
            )));
        }
        if !self.low_quantile.is_finite()
            || !self.high_quantile.is_finite()
            || !(0.0..=1.0).contains(&self.low_quantile)
            || !(0.0..=1.0).contains(&self.high_quantile)
            || self.low_quantile >= self.high_quantile
        {
            return Err(OmniError::Invalid(format!(
                "ReturnNormalizer: quantiles [{}, {}] must be finite in [0, 1] with low < high",
                self.low_quantile, self.high_quantile
            )));
        }
        if !self.ema_lo.is_finite() || !self.ema_hi.is_finite() {
            return Err(OmniError::Invalid(format!(
                "ReturnNormalizer: non-finite EMA bounds ({}, {})",
                self.ema_lo, self.ema_hi
            )));
        }
        let span = (f64::from(self.ema_hi) - f64::from(self.ema_lo)) as f32;
        if !span.is_finite() {
            return Err(OmniError::Invalid(format!(
                "ReturnNormalizer: non-finite EMA span ({} - {})",
                self.ema_hi, self.ema_lo
            )));
        }
        Ok(())
    }

    /// Current return normalization scale `max(ema_hi - ema_lo, floor)` (or `floor` before the
    /// first [`Self::update`]).
    #[inline]
    pub fn scale(&self) -> f32 {
        if !self.initialized {
            self.floor
        } else {
            ((f64::from(self.ema_hi) - f64::from(self.ema_lo)) as f32).max(self.floor)
        }
    }

    /// Update the 5th/95th percentile EMA statistics from `values` and return the updated [`Self::scale`].
    pub fn update(&mut self, values: &[f32]) -> Result<f32> {
        self.validate()?;
        if values.is_empty() {
            return Err(OmniError::Invalid("ReturnNormalizer::update: values cannot be empty".into()));
        }
        let mut sorted = Vec::with_capacity(values.len());
        for (i, &v) in values.iter().enumerate() {
            if !v.is_finite() {
                return Err(OmniError::Invalid(format!(
                    "ReturnNormalizer::update: values[{i}] is non-finite ({v})"
                )));
            }
            sorted.push(f64::from(v));
        }
        sorted.sort_by(f64::total_cmp);

        let q_lo = linear_quantile(&sorted, f64::from(self.low_quantile)) as f32;
        let q_hi = linear_quantile(&sorted, f64::from(self.high_quantile)) as f32;
        let (new_lo, new_hi) = if !self.initialized {
            (q_lo, q_hi)
        } else {
            let d = f64::from(self.decay);
            let one_m_d = 1.0 - d;
            (
                (d * f64::from(self.ema_lo) + one_m_d * f64::from(q_lo)) as f32,
                (d * f64::from(self.ema_hi) + one_m_d * f64::from(q_hi)) as f32,
            )
        };
        let span = (f64::from(new_hi) - f64::from(new_lo)) as f32;
        if !new_lo.is_finite() || !new_hi.is_finite() || !span.is_finite() {
            return Err(OmniError::Invalid(format!(
                "ReturnNormalizer::update: updated EMA span ({new_hi} - {new_lo}) overflowed f32"
            )));
        }
        self.ema_lo = new_lo;
        self.ema_hi = new_hi;
        self.initialized = true;
        Ok(self.scale())
    }

    /// Compute scale-normalized advantages `(returns[i] - baseline[i]) / self.scale()`.
    pub fn normalize_advantages(&self, returns: &[f32], baseline: &[f32]) -> Result<Vec<f32>> {
        self.validate()?;
        if returns.len() != baseline.len() {
            return Err(OmniError::Invalid(format!(
                "ReturnNormalizer::normalize_advantages: returns len ({}) != baseline len ({})",
                returns.len(),
                baseline.len()
            )));
        }
        let inv_scale = 1.0 / f64::from(self.scale());
        let mut out = Vec::with_capacity(returns.len());
        for (i, (&r, &v)) in returns.iter().zip(baseline).enumerate() {
            if !r.is_finite() || !v.is_finite() {
                return Err(OmniError::Invalid(format!(
                    "ReturnNormalizer::normalize_advantages: non-finite entry at index {i} (r={r}, v={v})"
                )));
            }
            let adv = ((f64::from(r) - f64::from(v)) * inv_scale) as f32;
            if !adv.is_finite() {
                return Err(OmniError::Invalid(format!(
                    "ReturnNormalizer::normalize_advantages: advantage overflow at index {i}"
                )));
            }
            out.push(adv);
        }
        Ok(out)
    }
}

/// Linear-interpolated quantile over a non-empty sorted slice of finite `f64` values.
fn linear_quantile(sorted: &[f64], q: f64) -> f64 {
    let n = sorted.len();
    if n == 1 {
        return sorted[0];
    }
    let pos = q.clamp(0.0, 1.0) * ((n - 1) as f64);
    let lo = pos.floor() as usize;
    let hi = (lo + 1).min(n - 1);
    let frac = pos - (lo as f64);
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}
