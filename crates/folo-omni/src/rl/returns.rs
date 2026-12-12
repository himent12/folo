//! DreamerV3 survival-weighted imagination TD(λ) returns ([`compute_imagination_lambda_returns`]),
//! cumulative discount/survival weights ([`compute_survival_weights`]), and percentile EMA return
//! normalization ([`ReturnNormalizer`]).

use serde::{Deserialize, Serialize};

use crate::error::{OmniError, Result};

fn check_unit_f32(val: f32, label: &str, caller: &str) -> Result<()> {
    if !val.is_finite() || !(0.0..=1.0).contains(&val) {
        return Err(OmniError::Invalid(format!(
            "{caller}: {label} must be finite and in [0.0, 1.0], got {val}"
        )));
    }
    Ok(())
}

/// Compute exact DreamerV3 survival-weighted TD(λ) returns backward across `H` imagined steps
/// for `B` parallel trajectories.
pub fn compute_imagination_lambda_returns(
    rewards: &[Vec<f32>],
    alive_probs: &[Vec<f32>],
    bootstrap_values: &[Vec<f32>],
    gamma: f32,
    lambda: f32,
) -> Result<Vec<Vec<f32>>> {
    const CALLER: &str = "compute_imagination_lambda_returns";
    check_unit_f32(gamma, "gamma", CALLER)?;
    check_unit_f32(lambda, "lambda", CALLER)?;
    if rewards.len() != alive_probs.len() {
        return Err(OmniError::Invalid(format!(
            "{CALLER}: rewards horizon ({}) != alive_probs horizon ({})",
            rewards.len(),
            alive_probs.len()
        )));
    }
    let horizon = rewards.len();
    if horizon == 0 {
        if bootstrap_values.len() > 1 {
            return Err(OmniError::Invalid(format!(
                "{CALLER}: empty horizon expects 0 or 1 bootstrap_values rows, got {}",
                bootstrap_values.len()
            )));
        }
        for (row_idx, row) in bootstrap_values.iter().enumerate() {
            for (b, &v) in row.iter().enumerate() {
                if !v.is_finite() {
                    return Err(OmniError::Invalid(format!(
                        "{CALLER}: bootstrap_values[{row_idx}][{b}] is non-finite ({v})"
                    )));
                }
            }
        }
        return Ok(Vec::new());
    }
    if bootstrap_values.len() != horizon + 1 {
        return Err(OmniError::Invalid(format!(
            "{CALLER}: expected {} bootstrap_values rows (H + 1), got {}",
            horizon + 1,
            bootstrap_values.len()
        )));
    }

    let batch = rewards[0].len();
    if batch == 0 {
        return Err(OmniError::Invalid(format!("{CALLER}: batch size B must be >= 1")));
    }
    for h in 0..horizon {
        if rewards[h].len() != batch || alive_probs[h].len() != batch {
            return Err(OmniError::Invalid(format!(
                "{CALLER}: step {h} batch mismatch (rewards={}, alive={}, expected {batch})",
                rewards[h].len(),
                alive_probs[h].len()
            )));
        }
        for b in 0..batch {
            if !rewards[h][b].is_finite() {
                return Err(OmniError::Invalid(format!(
                    "{CALLER}: rewards[{h}][{b}] is non-finite ({})",
                    rewards[h][b]
                )));
            }
            let a = alive_probs[h][b];
            if !a.is_finite() || !(0.0..=1.0).contains(&a) {
                return Err(OmniError::Invalid(format!(
                    "{CALLER}: alive_probs[{h}][{b}] must be finite and in [0.0, 1.0], got {a}"
                )));
            }
        }
    }
    for (h, row) in bootstrap_values.iter().enumerate() {
        if row.len() != batch {
            return Err(OmniError::Invalid(format!(
                "{CALLER}: bootstrap_values[{h}] len ({}) != batch ({batch})",
                row.len()
            )));
        }
        for (b, &v) in row.iter().enumerate() {
            if !v.is_finite() {
                return Err(OmniError::Invalid(format!(
                    "{CALLER}: bootstrap_values[{h}][{b}] is non-finite ({v})"
                )));
            }
        }
    }

    let (g, lam) = (f64::from(gamma), f64::from(lambda));
    let one_minus_lam = 1.0 - lam;
    let mut returns = vec![vec![0.0f32; batch]; horizon];
    let mut next_ret: Vec<f64> = bootstrap_values[horizon].iter().map(|&v| f64::from(v)).collect();

    for h in (0..horizon).rev() {
        for b in 0..batch {
            let ret_h = f64::from(rewards[h][b])
                + g * f64::from(alive_probs[h][b])
                    * (one_minus_lam * f64::from(bootstrap_values[h + 1][b]) + lam * next_ret[b]);
            let ret_f32 = ret_h as f32;
            if !ret_f32.is_finite() {
                return Err(OmniError::Invalid(format!(
                    "{CALLER}: return at step {h}, branch {b} ({ret_h}) overflowed f32"
                )));
            }
            returns[h][b] = ret_f32;
            next_ret[b] = ret_h;
        }
    }
    Ok(returns)
}

/// Compute DreamerV3 cumulative imagined survival/discount weights `w_h` (`[H][B]`).
pub fn compute_survival_weights(alive_probs: &[Vec<f32>], gamma: f32) -> Result<Vec<Vec<f32>>> {
    const CALLER: &str = "compute_survival_weights";
    check_unit_f32(gamma, "gamma", CALLER)?;
    let horizon = alive_probs.len();
    if horizon == 0 {
        return Ok(Vec::new());
    }
    let batch = alive_probs[0].len();
    if batch == 0 {
        return Err(OmniError::Invalid(format!("{CALLER}: batch size B must be >= 1")));
    }
    let g = f64::from(gamma);
    let mut weights = vec![vec![0.0f32; batch]; horizon];
    let mut cur = vec![1.0f64; batch];
    for h in 0..horizon {
        if alive_probs[h].len() != batch {
            return Err(OmniError::Invalid(format!(
                "{CALLER}: alive_probs[{h}] len ({}) != batch ({batch})",
                alive_probs[h].len()
            )));
        }
        for b in 0..batch {
            let a = alive_probs[h][b];
            if !a.is_finite() || !(0.0..=1.0).contains(&a) {
                return Err(OmniError::Invalid(format!(
                    "{CALLER}: alive_probs[{h}][{b}] must be finite and in [0.0, 1.0], got {a}"
                )));
            }
            weights[h][b] = cur[b] as f32;
            cur[b] = (cur[b] * g * f64::from(a)).clamp(0.0, 1.0);
        }
    }
    Ok(weights)
}

/// DreamerV3 percentile EMA return normalizer (Hafner et al., 2023).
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
        let span = (f64::from(self.ema_hi) - f64::from(self.ema_lo)) as f32;
        if !self.ema_lo.is_finite() || !self.ema_hi.is_finite() || !span.is_finite() {
            return Err(OmniError::Invalid(format!(
                "ReturnNormalizer: non-finite EMA bounds/span ({}, {})",
                self.ema_lo, self.ema_hi
            )));
        }
        Ok(())
    }

    /// Current return normalization scale `max(ema_hi - ema_lo, floor)`.
    #[inline]
    pub fn scale(&self) -> f32 {
        if !self.initialized {
            self.floor
        } else {
            ((f64::from(self.ema_hi) - f64::from(self.ema_lo)) as f32).max(self.floor)
        }
    }

    /// Update the percentile EMA statistics from `values` and return the updated [`Self::scale`].
    pub fn update(&mut self, values: &[f32]) -> Result<f32> {
        self.validate()?;
        if values.is_empty() {
            return Err(OmniError::Invalid("ReturnNormalizer::update: values cannot be empty".into()));
        }
        let mut sorted: Vec<f64> = values
            .iter()
            .enumerate()
            .map(|(i, &v)| {
                if !v.is_finite() {
                    Err(OmniError::Invalid(format!(
                        "ReturnNormalizer::update: values[{i}] is non-finite ({v})"
                    )))
                } else {
                    Ok(f64::from(v))
                }
            })
            .collect::<Result<_>>()?;
        sorted.sort_by(f64::total_cmp);

        let q_lo = linear_quantile(&sorted, f64::from(self.low_quantile)) as f32;
        let q_hi = linear_quantile(&sorted, f64::from(self.high_quantile)) as f32;
        let (new_lo, new_hi) = if !self.initialized {
            (q_lo, q_hi)
        } else {
            let d = f64::from(self.decay);
            let blend = |prev: f32, cur: f32| (d * f64::from(prev) + (1.0 - d) * f64::from(cur)) as f32;
            (blend(self.ema_lo, q_lo), blend(self.ema_hi, q_hi))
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
        returns
            .iter()
            .zip(baseline)
            .enumerate()
            .map(|(i, (&r, &v))| {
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
                Ok(adv)
            })
            .collect()
    }
}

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
