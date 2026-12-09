//! Differentiable Actor policy distributions ([`OmniPolicyDist`]): DreamerV3 unimix categorical
//! (discrete) and bounded tanh-squashed diagonal Gaussian (continuous).
//!
//! All distribution math runs in strict `F32` with autocast disabled so `F16` AMP training
//! preserves exact log-probabilities, tanh Jacobians, and entropies. Compiles cleanly to
//! `wasm32-unknown-unknown`.

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad, with_autocast};
use folo_data::world::{Action, ActionSpace};

use crate::engine::helpers::check_wasm_gpu_readback;
use crate::error::{OmniError, Result};
use crate::model::ops::match_dtype;

/// `0.5 * ln(2 * pi)` for exact Gaussian log-probability.
const HALF_LN_TWO_PI: f32 = 0.918_938_5;

/// `0.5 * (1 + ln(2 * pi))` for exact Gaussian differential entropy.
const HALF_ONE_PLUS_LN_TWO_PI: f32 = 1.418_938_5;

/// Smallest magnitude `|u|` where `f32::tanh(u)` saturates to `±1.0f32` (`0.5 * ln(2^26)`).
const TANH_F32_SAT_U: f64 = 9.010_913_347_279_288;

/// Differentiable Actor policy distribution emitted by [`super::OmniPolicyHead::forward_dist`].
///
/// All distribution math executes in strict `F32` with autocast disabled so `F16` AMP training
/// preserves exact log-probabilities, tanh Jacobians, and entropies.
#[derive(Debug, Clone)]
pub enum OmniPolicyDist {
    /// Discrete unimix categorical policy (`probs = (1 - unimix) * softmax(logits) + unimix / A`).
    Discrete {
        /// Raw action logits `[B, A]` in `F32`.
        logits: Tensor,
        /// Uniform exploration mixture weight in `[0.0, 1.0)`.
        unimix: f32,
    },
    /// Continuous tanh-squashed diagonal Gaussian policy mapped onto `ActionSpace::Continuous`.
    Continuous {
        /// Unsquashed Gaussian mean `[B, D]` in `F32`.
        mean: Tensor,
        /// Unclamped Gaussian log-std `[B, D]` in `F32`.
        log_std: Tensor,
        /// Lower clamp bound on `log_std`.
        log_std_min: f32,
        /// Upper clamp bound on `log_std`.
        log_std_max: f32,
    },
}

impl OmniPolicyDist {
    /// Batch size `B`.
    pub fn batch_size(&self) -> usize {
        match self {
            Self::Discrete { logits, .. } => logits.dims()[0],
            Self::Continuous { mean, .. } => mean.dims()[0],
        }
    }

    /// Device holding the distribution tensors.
    pub fn device(&self) -> Device {
        match self {
            Self::Discrete { logits, .. } => logits.device(),
            Self::Continuous { mean, .. } => mean.device(),
        }
    }

    /// Discrete action probabilities `[B, A]` with DreamerV3 unimix floor applied.
    pub fn discrete_probs(&self) -> Result<Tensor> {
        let Self::Discrete { logits, unimix } = self else {
            return Err(OmniError::Invalid(
                "OmniPolicyDist::discrete_probs called on Continuous distribution".into(),
            ));
        };
        let num_actions = logits.dims()[1];
        with_autocast(false, || -> Result<Tensor> {
            let p_soft = logits.softmax(1)?;
            if *unimix == 0.0 {
                Ok(p_soft)
            } else {
                let floor = *unimix / (num_actions as f32);
                Ok(p_soft.mul_scalar(1.0 - *unimix)?.add_scalar(floor)?)
            }
        })
    }

    /// Discrete log-probabilities `[B, A]` matching [`Self::discrete_probs`] exactly.
    pub fn discrete_log_probs(&self) -> Result<Tensor> {
        let Self::Discrete { logits, unimix } = self else {
            return Err(OmniError::Invalid(
                "OmniPolicyDist::discrete_log_probs called on Continuous distribution".into(),
            ));
        };
        with_autocast(false, || -> Result<Tensor> {
            if *unimix == 0.0 { Ok(logits.log_softmax(1)?) } else { Ok(self.discrete_probs()?.log()?) }
        })
    }

    /// Clamped continuous `log_std [B, D]` in `F32`.
    pub fn clamped_log_std(&self) -> Result<Tensor> {
        let Self::Continuous { log_std, log_std_min, log_std_max, .. } = self else {
            return Err(OmniError::Invalid(
                "OmniPolicyDist::clamped_log_std called on Discrete distribution".into(),
            ));
        };
        with_autocast(false, || Ok(log_std.clamp(*log_std_min, *log_std_max)?))
    }

    /// Exact differentiable log-probability `[B]` for discrete action indices (`[B]` or `[B, 1]`
    /// `U32`/`I64`).
    pub fn log_prob_discrete(&self, action_indices: &Tensor) -> Result<Tensor> {
        let b = self.batch_size();
        let idx = match action_indices.dims() {
            [n] if *n == b => action_indices.reshape([b, 1])?,
            [n, 1] if *n == b => action_indices.clone(),
            dims => {
                return Err(OmniError::Invalid(format!(
                    "OmniPolicyDist::log_prob_discrete: expected [{b}] or [{b}, 1], got {dims:?}"
                )));
            }
        };
        let log_probs = self.discrete_log_probs()?;
        with_autocast(false, || Ok(log_probs.gather(1, &idx)?.reshape([b])?))
    }

    /// Exact differentiable squashed tanh-Gaussian log-probability `[B]` given pre-tanh samples
    /// `raw_u [B, D]` (zero `atanh` precision loss), including the exact numerically stable
    /// softplus tanh + affine scale Jacobian:
    /// `log N(u; mean, std) - sum_d(2 * (ln(2) - u_d - softplus(-2 * u_d)) + log(half_span_d))`.
    pub fn log_prob_continuous_raw(&self, raw_u: &Tensor, action_space: &ActionSpace) -> Result<Tensor> {
        validate_action_space_bounds(action_space, "OmniPolicyDist::log_prob_continuous_raw")?;
        let Self::Continuous { mean, .. } = self else {
            return Err(OmniError::Invalid(
                "OmniPolicyDist::log_prob_continuous_raw called on Discrete distribution".into(),
            ));
        };
        let ActionSpace::Continuous { dim, low, high, .. } = action_space else {
            return Err(OmniError::Invalid(
                "OmniPolicyDist::log_prob_continuous_raw requires ActionSpace::Continuous".into(),
            ));
        };
        let (b, d) = mean.dims2()?;
        if d != *dim {
            return Err(OmniError::Invalid(format!(
                "OmniPolicyDist::log_prob_continuous_raw: mean dim ({d}) != action_space dim ({dim})"
            )));
        }
        if raw_u.dims() != [b, d] {
            return Err(OmniError::Invalid(format!(
                "OmniPolicyDist::log_prob_continuous_raw: expected raw_u [{b}, {d}], got {:?}",
                raw_u.dims()
            )));
        }
        let log_half_span_const: f32 = (0..d)
            .map(|i| {
                let half_span = 0.5 * (f64::from(high[i]) - f64::from(low[i]));
                half_span.ln()
            })
            .sum::<f64>() as f32;
        if !log_half_span_const.is_finite() {
            return Err(OmniError::Invalid(
                "OmniPolicyDist::log_prob_continuous_raw: non-finite log half-span".into(),
            ));
        }

        with_autocast(false, || -> Result<Tensor> {
            let u = match_dtype(&raw_u.detach(), DType::F32)?;
            let log_std = self.clamped_log_std()?;
            let std = log_std.exp()?;
            let z = u.sub(mean)?.div(&std)?;
            let log_gauss = z.square()?.mul_scalar(-0.5)?.sub(&log_std)?.sub_scalar(HALF_LN_TWO_PI)?;
            // Numerically exact SAC / DreamerV3 identity:
            // log(1 - tanh(u)^2) = 2 * (ln(2) - u - softplus(-2 * u))
            let sp = u.mul_scalar(-2.0)?.softplus()?;
            let log_jac = u.neg()?.sub(&sp)?.add_scalar(std::f32::consts::LN_2)?.mul_scalar(2.0)?;
            let per_dim = log_gauss.sub(&log_jac)?;
            Ok(per_dim.sum(1, false)?.sub_scalar(log_half_span_const)?)
        })
    }

    /// Exact differentiable squashed tanh-Gaussian log-probability `[B]` given bounded environment
    /// actions `actions [B, D]` in `[low, high]`.
    ///
    /// Preserves full `f64` interior precision via `0.5 * ln((a - low) / (high - a))` without
    /// premature interior clamping, handles exact endpoints `[low, high]` monotonically, and
    /// rejects non-finite or out-of-range actions with [`OmniError::Invalid`].
    pub fn log_prob_continuous(&self, actions: &Tensor, action_space: &ActionSpace) -> Result<Tensor> {
        validate_action_space_bounds(action_space, "OmniPolicyDist::log_prob_continuous")?;
        check_wasm_gpu_readback(actions.device(), "OmniPolicyDist::log_prob_continuous")?;
        let ActionSpace::Continuous { dim, low, high, .. } = action_space else {
            return Err(OmniError::Invalid(
                "OmniPolicyDist::log_prob_continuous requires ActionSpace::Continuous".into(),
            ));
        };
        let b = self.batch_size();
        if actions.dims() != [b, *dim] {
            return Err(OmniError::Invalid(format!(
                "OmniPolicyDist::log_prob_continuous: expected actions [{b}, {dim}], got {:?}",
                actions.dims()
            )));
        }
        let vals = {
            let _ng = no_grad();
            let a_f32 = match_dtype(&actions.detach(), DType::F32)?;
            let a_cpu = if a_f32.device().is_cpu() { a_f32 } else { a_f32.to_device(Device::Cpu)? };
            a_cpu.to_vec::<f32>()?
        };
        let raw_u_vec =
            invert_continuous_actions_f64(&vals, *dim, low, high, "OmniPolicyDist::log_prob_continuous")?;
        let dev = self.device();
        let mut raw_u = Tensor::from_vec(raw_u_vec, [b, *dim])?;
        if !dev.is_cpu() {
            raw_u = raw_u.to_device(dev)?;
        }
        self.log_prob_continuous_raw(&raw_u, action_space)
    }

    /// Exact differentiable log-probability `[B]` for a slice of host [`Action`]s (`len == B`).
    pub fn log_prob_actions(&self, actions: &[Action], action_space: &ActionSpace) -> Result<Tensor> {
        validate_action_space_bounds(action_space, "OmniPolicyDist::log_prob_actions")?;
        let b = self.batch_size();
        if actions.len() != b {
            return Err(OmniError::Invalid(format!(
                "OmniPolicyDist::log_prob_actions: actions len ({}) != batch ({b})",
                actions.len()
            )));
        }
        let dev = self.device();
        match (self, action_space) {
            (Self::Discrete { logits, .. }, ActionSpace::Discrete { names }) => {
                let num_actions = logits.dims()[1];
                if names.len() != num_actions {
                    return Err(OmniError::Invalid(format!(
                        "OmniPolicyDist::log_prob_actions: ActionSpace size ({}) != logits ({num_actions})",
                        names.len()
                    )));
                }
                let mut ids = Vec::with_capacity(b);
                for (i, act) in actions.iter().enumerate() {
                    let Action::Discrete(a) = *act else {
                        return Err(OmniError::Invalid(format!(
                            "OmniPolicyDist::log_prob_actions: actions[{i}] is continuous for discrete policy"
                        )));
                    };
                    if (a as usize) >= num_actions {
                        return Err(OmniError::Invalid(format!(
                            "OmniPolicyDist::log_prob_actions: actions[{i}] = {a} out of range 0..{num_actions}"
                        )));
                    }
                    ids.push(a);
                }
                let mut idx_t = Tensor::from_vec(ids, [b, 1])?;
                if !dev.is_cpu() {
                    idx_t = idx_t.to_device(dev)?;
                }
                self.log_prob_discrete(&idx_t)
            }
            (Self::Continuous { mean, .. }, ActionSpace::Continuous { dim, low, high, .. }) => {
                let d = mean.dims()[1];
                if *dim != d {
                    return Err(OmniError::Invalid(format!(
                        "OmniPolicyDist::log_prob_actions: ActionSpace dim ({dim}) != mean dim ({d})"
                    )));
                }
                let mut flat = Vec::with_capacity(b * d);
                for (i, act) in actions.iter().enumerate() {
                    let Action::Continuous(vals) = act else {
                        return Err(OmniError::Invalid(format!(
                            "OmniPolicyDist::log_prob_actions: actions[{i}] is discrete for continuous policy"
                        )));
                    };
                    if vals.len() != d {
                        return Err(OmniError::Invalid(format!(
                            "OmniPolicyDist::log_prob_actions: actions[{i}] dim ({}) != {d}",
                            vals.len()
                        )));
                    }
                    flat.extend_from_slice(vals);
                }
                let raw_u_vec =
                    invert_continuous_actions_f64(&flat, d, low, high, "OmniPolicyDist::log_prob_actions")?;
                let mut raw_u = Tensor::from_vec(raw_u_vec, [b, d])?;
                if !dev.is_cpu() {
                    raw_u = raw_u.to_device(dev)?;
                }
                self.log_prob_continuous_raw(&raw_u, action_space)
            }
            _ => Err(OmniError::Invalid(
                "OmniPolicyDist::log_prob_actions: policy distribution kind does not match ActionSpace"
                    .into(),
            )),
        }
    }

    /// Differentiable per-sample policy entropy `[B]` in `F32`:
    /// - Discrete: exact `-sum_a p_a * ln(p_a)` over unimix probabilities.
    /// - Continuous: analytical Gaussian entropy `sum_d (0.5 * (1 + ln(2*pi)) + log_std_d)`.
    pub fn entropy(&self) -> Result<Tensor> {
        with_autocast(false, || -> Result<Tensor> {
            match self {
                Self::Discrete { .. } => {
                    let probs = self.discrete_probs()?;
                    let log_probs = self.discrete_log_probs()?;
                    let zero = Tensor::zeros_with(log_probs.shape().clone(), DType::F32, log_probs.device())?;
                    let safe_lp = probs.eq_scalar(0.0)?.where_cond(&zero, &log_probs)?;
                    Ok(probs.mul(&safe_lp)?.sum(1, false)?.neg()?)
                }
                Self::Continuous { .. } => {
                    let log_std = self.clamped_log_std()?;
                    Ok(log_std.add_scalar(HALF_ONE_PLUS_LN_TWO_PI)?.sum(1, false)?)
                }
            }
        })
    }

    /// Deterministic greedy action for each element in the batch (`len == B`).
    pub fn greedy_actions(&self, action_space: &ActionSpace) -> Result<Vec<Action>> {
        validate_action_space_bounds(action_space, "OmniPolicyDist::greedy_actions")?;
        check_wasm_gpu_readback(self.device(), "OmniPolicyDist::greedy_actions")?;
        let _ng = no_grad();
        match (self, action_space) {
            (Self::Discrete { logits, .. }, ActionSpace::Discrete { names }) => {
                let (b, a) = logits.dims2()?;
                if names.len() != a {
                    return Err(OmniError::Invalid(format!(
                        "OmniPolicyDist::greedy_actions: ActionSpace size ({}) != logits ({a})",
                        names.len()
                    )));
                }
                let cpu =
                    if logits.device().is_cpu() { logits.clone() } else { logits.to_device(Device::Cpu)? };
                let vals = cpu.to_vec::<f32>()?;
                let mut out = Vec::with_capacity(b);
                for row in vals.chunks_exact(a) {
                    let mut best_i = 0usize;
                    let mut best_v = f32::NEG_INFINITY;
                    for (i, &v) in row.iter().enumerate() {
                        if v > best_v {
                            best_v = v;
                            best_i = i;
                        }
                    }
                    out.push(Action::Discrete(best_i as u32));
                }
                Ok(out)
            }
            (Self::Continuous { mean, .. }, ActionSpace::Continuous { dim, low, high, .. }) => {
                let (b, d) = mean.dims2()?;
                if *dim != d {
                    return Err(OmniError::Invalid(format!(
                        "OmniPolicyDist::greedy_actions: ActionSpace dim ({dim}) != mean ({d})"
                    )));
                }
                let cpu = if mean.device().is_cpu() { mean.clone() } else { mean.to_device(Device::Cpu)? };
                let vals = cpu.to_vec::<f32>()?;
                let mut out = Vec::with_capacity(b);
                for row in vals.chunks_exact(d) {
                    let mut act = Vec::with_capacity(d);
                    for i in 0..d {
                        let y = row[i].tanh();
                        let mid = 0.5 * (f64::from(low[i]) + f64::from(high[i]));
                        let half = 0.5 * (f64::from(high[i]) - f64::from(low[i]));
                        act.push(((mid + half * f64::from(y)) as f32).clamp(low[i], high[i]));
                    }
                    out.push(Action::Continuous(act));
                }
                Ok(out)
            }
            _ => Err(OmniError::Invalid(
                "OmniPolicyDist::greedy_actions: policy kind does not match ActionSpace".into(),
            )),
        }
    }

    /// Deterministically sample one action per batch element using `rng`, also returning the raw
    /// pre-tanh Gaussian samples `Some(raw_u [B, D])` on `self.device()` for continuous policies
    /// (for exact zero-`atanh`-error log-prob evaluation during imagination RL updates).
    pub fn sample_actions_with_raw(
        &self,
        action_space: &ActionSpace,
        rng: &mut Rng,
    ) -> Result<(Vec<Action>, Option<Tensor>)> {
        validate_action_space_bounds(action_space, "OmniPolicyDist::sample_actions_with_raw")?;
        check_wasm_gpu_readback(self.device(), "OmniPolicyDist::sample_actions")?;
        let _ng = no_grad();
        match (self, action_space) {
            (Self::Discrete { logits, .. }, ActionSpace::Discrete { names }) => {
                let (b, a) = logits.dims2()?;
                if names.len() != a {
                    return Err(OmniError::Invalid(format!(
                        "OmniPolicyDist::sample_actions: ActionSpace size ({}) != logits ({a})",
                        names.len()
                    )));
                }
                let probs = self.discrete_probs()?;
                let cpu = if probs.device().is_cpu() { probs } else { probs.to_device(Device::Cpu)? };
                let vals = cpu.to_vec::<f32>()?;
                let mut out = Vec::with_capacity(b);
                for row in vals.chunks_exact(a) {
                    let u = f64::from(rng.uniform(0.0, 1.0));
                    let mut cdf = 0.0f64;
                    let mut picked = a - 1;
                    for (i, &p) in row.iter().enumerate() {
                        cdf += f64::from(p.max(0.0));
                        if u < cdf {
                            picked = i;
                            break;
                        }
                    }
                    out.push(Action::Discrete(picked as u32));
                }
                Ok((out, None))
            }
            (Self::Continuous { mean, .. }, ActionSpace::Continuous { dim, low, high, .. }) => {
                let (b, d) = mean.dims2()?;
                if *dim != d {
                    return Err(OmniError::Invalid(format!(
                        "OmniPolicyDist::sample_actions: ActionSpace dim ({dim}) != mean ({d})"
                    )));
                }
                let dev = mean.device();
                let std = self.clamped_log_std()?.exp()?;
                let mean_cpu = if dev.is_cpu() { mean.clone() } else { mean.to_device(Device::Cpu)? };
                let std_cpu = if dev.is_cpu() { std } else { std.to_device(Device::Cpu)? };
                let mv = mean_cpu.to_vec::<f32>()?;
                let sv = std_cpu.to_vec::<f32>()?;
                let mut raw_u_buf = Vec::with_capacity(b * d);
                let mut out = Vec::with_capacity(b);
                for row in 0..b {
                    let mut act = Vec::with_capacity(d);
                    for i in 0..d {
                        let idx = row * d + i;
                        let u = mv[idx] + sv[idx] * rng.normal();
                        raw_u_buf.push(u);
                        let y = u.tanh();
                        let mid = 0.5 * (f64::from(low[i]) + f64::from(high[i]));
                        let half = 0.5 * (f64::from(high[i]) - f64::from(low[i]));
                        act.push(((mid + half * f64::from(y)) as f32).clamp(low[i], high[i]));
                    }
                    out.push(Action::Continuous(act));
                }
                let mut raw_u = Tensor::from_vec(raw_u_buf, [b, d])?;
                if !dev.is_cpu() {
                    raw_u = raw_u.to_device(dev)?;
                }
                Ok((out, Some(raw_u)))
            }
            _ => Err(OmniError::Invalid(
                "OmniPolicyDist::sample_actions: policy kind does not match ActionSpace".into(),
            )),
        }
    }

    /// Deterministically sample one action per batch element using `rng`.
    pub fn sample_actions(&self, action_space: &ActionSpace, rng: &mut Rng) -> Result<Vec<Action>> {
        Ok(self.sample_actions_with_raw(action_space, rng)?.0)
    }

    /// Repeat each batch row `k` consecutive times (`[p_0, ..., p_0, p_1, ..., p_1, ...]`) so
    /// BeamSearch can evaluate all `k` child actions of every unique parent without re-running
    /// perception or `forward_actor`.
    pub(crate) fn repeat_interleave(&self, k: usize) -> Result<Self> {
        if k == 0 {
            return Err(OmniError::Invalid("OmniPolicyDist::repeat_interleave: k must be >= 1".into()));
        }
        if k == 1 {
            return Ok(self.clone());
        }
        let b = self.batch_size();
        let mut ids = Vec::with_capacity(b * k);
        for p in 0..b {
            for _ in 0..k {
                ids.push(p as u32);
            }
        }
        let dev = self.device();
        let mut idx = Tensor::from_vec(ids, [b * k])?;
        if !dev.is_cpu() {
            idx = idx.to_device(dev)?;
        }
        match self {
            Self::Discrete { logits, unimix } => {
                Ok(Self::Discrete { logits: logits.index_select(0, &idx)?, unimix: *unimix })
            }
            Self::Continuous { mean, log_std, log_std_min, log_std_max } => Ok(Self::Continuous {
                mean: mean.index_select(0, &idx)?,
                log_std: log_std.index_select(0, &idx)?,
                log_std_min: *log_std_min,
                log_std_max: *log_std_max,
            }),
        }
    }
}

/// Invert bounded continuous environment actions `[B, D]` into exact pre-tanh `raw_u` in `f64`
/// without premature interior clamping, rejecting non-finite or out-of-range values and mapping
/// exact endpoints `[low, high]` monotonically beyond every interior `f32` value.
fn invert_continuous_actions_f64(
    vals: &[f32],
    dim: usize,
    low: &[f32],
    high: &[f32],
    caller: &str,
) -> Result<Vec<f32>> {
    let mut raw_u = Vec::with_capacity(vals.len());
    for (idx, &a) in vals.iter().enumerate() {
        let d = idx % dim;
        let lo = low[d];
        let hi = high[d];
        if !a.is_finite() || a < lo || a > hi {
            return Err(OmniError::Invalid(format!(
                "{caller}: continuous action dim {d} value {a} is out of bounds [{lo}, {hi}]"
            )));
        }
        let u_f64 = if a == lo {
            let near = lo.next_up();
            let interior_u = if near < hi {
                0.5 * ((f64::from(near) - f64::from(lo)) / (f64::from(hi) - f64::from(near))).ln()
            } else {
                -TANH_F32_SAT_U
            };
            interior_u.min(-TANH_F32_SAT_U) - 0.5
        } else if a == hi {
            let near = hi.next_down();
            let interior_u = if near > lo {
                0.5 * ((f64::from(near) - f64::from(lo)) / (f64::from(hi) - f64::from(near))).ln()
            } else {
                TANH_F32_SAT_U
            };
            interior_u.max(TANH_F32_SAT_U) + 0.5
        } else {
            let num = f64::from(a) - f64::from(lo);
            let den = f64::from(hi) - f64::from(a);
            0.5 * (num / den).ln()
        };
        let u = u_f64 as f32;
        if !u.is_finite() {
            return Err(OmniError::Invalid(format!(
                "{caller}: continuous action dim {d} value {a} produced non-finite pre-tanh inverse"
            )));
        }
        raw_u.push(u);
    }
    Ok(raw_u)
}

/// Validate `ActionSpace` structural invariants and strictly positive finite continuous bounds,
/// mapping any error to [`OmniError::Invalid`] before indexing or clamping.
pub(crate) fn validate_action_space_bounds(space: &ActionSpace, caller: &str) -> Result<()> {
    space.validate().map_err(|e| OmniError::Invalid(format!("{caller}: invalid ActionSpace: {e}")))?;
    if let ActionSpace::Continuous { dim, low, high, .. } = space {
        for i in 0..*dim {
            let half_span = 0.5 * (f64::from(high[i]) - f64::from(low[i]));
            if !half_span.is_finite() || half_span <= 0.0 || !((1.0 / half_span) as f32).is_finite() {
                return Err(OmniError::Invalid(format!(
                    "{caller}: continuous action dim {i} requires strictly positive finite span (low={}, high={})",
                    low[i], high[i]
                )));
            }
        }
    }
    Ok(())
}
