//! Differentiable Actor policy distributions ([`OmniPolicyDist`]): DreamerV3 unimix categorical
//! (discrete) and bounded tanh-squashed diagonal Gaussian (continuous).

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad, with_autocast};
use folo_data::world::{Action, ActionSpace};

use crate::engine::helpers::check_wasm_gpu_readback;
use crate::error::{OmniError, Result};
use crate::model::ops::match_dtype;

const HALF_LN_TWO_PI: f32 = 0.918_938_5;
const HALF_ONE_PLUS_LN_TWO_PI: f32 = 1.418_938_5;
const TANH_F32_SAT_U: f64 = 9.010_913_347_279_288;

#[inline]
fn move_to(t: Tensor, dev: Device) -> Result<Tensor> {
    Ok(if t.device() == dev { t } else { t.to_device(dev)? })
}

#[inline]
fn to_cpu_f32_vec(t: &Tensor) -> Result<Vec<f32>> {
    Ok(move_to(t.clone(), Device::Cpu)?.to_vec::<f32>()?)
}

#[inline]
fn squash_u_to_bound(u: f32, lo: f32, hi: f32) -> f32 {
    let mid = 0.5 * (f64::from(lo) + f64::from(hi));
    let half = 0.5 * (f64::from(hi) - f64::from(lo));
    ((mid + half * f64::from(u.tanh())) as f32).clamp(lo, hi)
}

/// Differentiable Actor policy distribution emitted by [`super::OmniPolicyHead::forward_dist`].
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
                Ok(p_soft.mul_scalar(1.0 - *unimix)?.add_scalar(*unimix / (num_actions as f32))?)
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

    /// Exact differentiable log-probability `[B]` for discrete action indices (`[B]` or `[B, 1]`).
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

    /// Exact differentiable squashed tanh-Gaussian log-probability `[B]` given pre-tanh `raw_u [B, D]`.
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
        let log_half_span_const: f32 =
            (0..d).map(|i| (0.5 * (f64::from(high[i]) - f64::from(low[i]))).ln()).sum::<f64>() as f32;
        if !log_half_span_const.is_finite() {
            return Err(OmniError::Invalid(
                "OmniPolicyDist::log_prob_continuous_raw: non-finite log half-span".into(),
            ));
        }

        with_autocast(false, || -> Result<Tensor> {
            let u = match_dtype(&raw_u.detach(), DType::F32)?;
            let log_std = self.clamped_log_std()?;
            let z = u.sub(mean)?.div(&log_std.exp()?)?;
            let log_gauss = z.square()?.mul_scalar(-0.5)?.sub(&log_std)?.sub_scalar(HALF_LN_TWO_PI)?;
            let sp = u.mul_scalar(-2.0)?.softplus()?;
            let log_jac = u.neg()?.sub(&sp)?.add_scalar(std::f32::consts::LN_2)?.mul_scalar(2.0)?;
            Ok(log_gauss.sub(&log_jac)?.sum(1, false)?.sub_scalar(log_half_span_const)?)
        })
    }

    fn log_prob_continuous_slice(
        &self,
        vals: &[f32],
        b: usize,
        action_space: &ActionSpace,
        caller: &str,
    ) -> Result<Tensor> {
        let ActionSpace::Continuous { dim, low, high, .. } = action_space else {
            return Err(OmniError::Invalid(format!("{caller} requires ActionSpace::Continuous")));
        };
        let raw_u_vec = invert_continuous_actions_f64(vals, *dim, low, high, caller)?;
        let raw_u = move_to(Tensor::from_vec(raw_u_vec, [b, *dim])?, self.device())?;
        self.log_prob_continuous_raw(&raw_u, action_space)
    }

    /// Exact differentiable squashed tanh-Gaussian log-probability `[B]` given bounded environment
    /// actions `actions [B, D]` in `[low, high]`.
    pub fn log_prob_continuous(&self, actions: &Tensor, action_space: &ActionSpace) -> Result<Tensor> {
        validate_action_space_bounds(action_space, "OmniPolicyDist::log_prob_continuous")?;
        check_wasm_gpu_readback(actions.device(), "OmniPolicyDist::log_prob_continuous")?;
        let ActionSpace::Continuous { dim, .. } = action_space else {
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
            to_cpu_f32_vec(&match_dtype(&actions.detach(), DType::F32)?)?
        };
        self.log_prob_continuous_slice(&vals, b, action_space, "OmniPolicyDist::log_prob_continuous")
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
                let ids: Vec<u32> = actions
                    .iter()
                    .enumerate()
                    .map(|(i, act)| {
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
                        Ok(a)
                    })
                    .collect::<Result<_>>()?;
                let idx_t = move_to(Tensor::from_vec(ids, [b, 1])?, dev)?;
                self.log_prob_discrete(&idx_t)
            }
            (Self::Continuous { mean, .. }, ActionSpace::Continuous { dim, .. }) => {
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
                self.log_prob_continuous_slice(&flat, b, action_space, "OmniPolicyDist::log_prob_actions")
            }
            _ => Err(OmniError::Invalid(
                "OmniPolicyDist::log_prob_actions: policy distribution kind does not match ActionSpace"
                    .into(),
            )),
        }
    }

    /// Differentiable per-sample policy entropy `[B]` in `F32`.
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
                    Ok(self.clamped_log_std()?.add_scalar(HALF_ONE_PLUS_LN_TWO_PI)?.sum(1, false)?)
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
                let (_, a) = logits.dims2()?;
                if names.len() != a {
                    return Err(OmniError::Invalid(format!(
                        "OmniPolicyDist::greedy_actions: ActionSpace size ({}) != logits ({a})",
                        names.len()
                    )));
                }
                Ok(to_cpu_f32_vec(logits)?
                    .chunks_exact(a)
                    .map(|row| {
                        let (mut best_i, mut best_v) = (0usize, f32::NEG_INFINITY);
                        for (i, &v) in row.iter().enumerate() {
                            if v > best_v {
                                best_v = v;
                                best_i = i;
                            }
                        }
                        Action::Discrete(best_i as u32)
                    })
                    .collect())
            }
            (Self::Continuous { mean, .. }, ActionSpace::Continuous { dim, low, high, .. }) => {
                let (_, d) = mean.dims2()?;
                if *dim != d {
                    return Err(OmniError::Invalid(format!(
                        "OmniPolicyDist::greedy_actions: ActionSpace dim ({dim}) != mean ({d})"
                    )));
                }
                Ok(to_cpu_f32_vec(mean)?
                    .chunks_exact(d)
                    .map(|row| {
                        Action::Continuous(
                            (0..d).map(|i| squash_u_to_bound(row[i], low[i], high[i])).collect(),
                        )
                    })
                    .collect())
            }
            _ => Err(OmniError::Invalid(
                "OmniPolicyDist::greedy_actions: policy kind does not match ActionSpace".into(),
            )),
        }
    }

    /// Deterministically sample one action per batch element using `rng`, also returning raw pre-tanh
    /// samples `Some(raw_u [B, D])` for continuous policies.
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
                let (_, a) = logits.dims2()?;
                if names.len() != a {
                    return Err(OmniError::Invalid(format!(
                        "OmniPolicyDist::sample_actions: ActionSpace size ({}) != logits ({a})",
                        names.len()
                    )));
                }
                let vals = to_cpu_f32_vec(&self.discrete_probs()?)?;
                let out = vals
                    .chunks_exact(a)
                    .map(|row| {
                        let u = f64::from(rng.uniform(0.0, 1.0));
                        let mut cdf = 0.0f64;
                        for (i, &p) in row.iter().enumerate() {
                            cdf += f64::from(p.max(0.0));
                            if u < cdf {
                                return Action::Discrete(i as u32);
                            }
                        }
                        Action::Discrete((a - 1) as u32)
                    })
                    .collect();
                Ok((out, None))
            }
            (Self::Continuous { mean, .. }, ActionSpace::Continuous { dim, low, high, .. }) => {
                let (b, d) = mean.dims2()?;
                if *dim != d {
                    return Err(OmniError::Invalid(format!(
                        "OmniPolicyDist::sample_actions: ActionSpace dim ({dim}) != mean ({d})"
                    )));
                }
                let mv = to_cpu_f32_vec(mean)?;
                let sv = to_cpu_f32_vec(&self.clamped_log_std()?.exp()?)?;
                let mut raw_u_buf = Vec::with_capacity(b * d);
                let mut out = Vec::with_capacity(b);
                for row in 0..b {
                    let act = (0..d)
                        .map(|i| {
                            let u = mv[row * d + i] + sv[row * d + i] * rng.normal();
                            raw_u_buf.push(u);
                            squash_u_to_bound(u, low[i], high[i])
                        })
                        .collect();
                    out.push(Action::Continuous(act));
                }
                let raw_u = move_to(Tensor::from_vec(raw_u_buf, [b, d])?, mean.device())?;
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

    pub(crate) fn repeat_interleave(&self, k: usize) -> Result<Self> {
        if k == 0 {
            return Err(OmniError::Invalid("OmniPolicyDist::repeat_interleave: k must be >= 1".into()));
        }
        if k == 1 {
            return Ok(self.clone());
        }
        let b = self.batch_size();
        let ids: Vec<u32> = (0..b).flat_map(|p| std::iter::repeat_n(p as u32, k)).collect();
        let idx = move_to(Tensor::from_vec(ids, [b * k])?, self.device())?;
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

fn invert_continuous_actions_f64(
    vals: &[f32],
    dim: usize,
    low: &[f32],
    high: &[f32],
    caller: &str,
) -> Result<Vec<f32>> {
    vals.iter()
        .enumerate()
        .map(|(idx, &a)| {
            let d = idx % dim;
            let (lo, hi) = (low[d], high[d]);
            if !a.is_finite() || a < lo || a > hi {
                return Err(OmniError::Invalid(format!(
                    "{caller}: continuous action dim {d} value {a} is out of bounds [{lo}, {hi}]"
                )));
            }
            let u_f64 = if a == lo {
                -TANH_F32_SAT_U
            } else if a == hi {
                TANH_F32_SAT_U
            } else {
                0.5 * ((f64::from(a) - f64::from(lo)) / (f64::from(hi) - f64::from(a))).ln()
            };
            let u = u_f64 as f32;
            if !u.is_finite() {
                return Err(OmniError::Invalid(format!(
                    "{caller}: continuous action dim {d} value {a} produced non-finite pre-tanh inverse"
                )));
            }
            Ok(u)
        })
        .collect()
}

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
