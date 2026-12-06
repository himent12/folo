//! Discounted survival-weighted trajectory scoring, extensible [`BranchScorer`] hook, and shared
//! chunked batched trajectory evaluation over [`BatchedRolloutEngine`].
//!
//! Compiles cleanly to `wasm32-unknown-unknown`. Note that [`TrajectoryAccumulator::accumulate_step`]
//! performs synchronous readbacks of `step.reward_tensor` and `step.done_logits` (matching
//! [`BatchedRolloutStep::rewards`] / [`BatchedRolloutStep::done_probs`]), which work on native
//! CPU/GPU and `wasm32` CPU tensors; browser WebGPU callers should transfer those tensors
//! asynchronously via `folo_gpu::download_many_async` and pass the decoded slices to
//! [`TrajectoryAccumulator::accumulate_values`].

use folo_core::{DType, Device, no_grad};
use folo_data::mix_seed;
use folo_data::world::Action;

use crate::batched_rollout::{
    BatchedNoiseMode, BatchedRolloutEngine, BatchedRolloutState, BatchedRolloutStep,
};
use crate::error::{Result, WorldError};
use crate::model::{WorldModel, WorldValueHead};

use super::PlannerConfig;

/// Per-step evaluation context passed to a custom [`BranchScorer`].
pub struct BranchScoreContext<'a> {
    /// Batched rollout output (`raw_latents`, optional `reward_tensor`, optional `done_logits`).
    pub step: &'a BatchedRolloutStep,
    /// Number of active candidate branches occupying slots `0..active_branches` (remaining slots in
    /// the engine's fixed batch are padding).
    pub active_branches: usize,
    /// 0-based macro-horizon index (`0..config.horizon`).
    pub horizon_step: usize,
    /// 0-based action-repeat sub-step (`0..config.action_repeat`).
    pub repeat_step: usize,
    /// 0-based global rollout transition index (`horizon_step * action_repeat + repeat_step`).
    pub rollout_step: usize,
    /// Actions applied to the active branches on this transition (`actions.len() == active_branches`).
    pub actions: &'a [Action],
    /// Model-predicted rewards for `0..active_branches` (`0.0` when the model has no reward head).
    pub model_rewards: &'a [f32],
    /// Model-predicted termination probabilities in `[0.0, 1.0]` for `0..active_branches` (`0.0`
    /// when the model has no done head).
    pub model_done_probs: &'a [f32],
}

/// Optional custom per-step scoring hook for [`super::WorldPlanner`].
///
/// Enables heuristic rewards, latent goal-distance shaping, or custom terminal detection even on
/// world models trained without auxiliary reward/done heads. Any closure with matching signature
/// implements this trait automatically.
pub trait BranchScorer {
    /// Compute `(rewards, done_probs)` for the `ctx.active_branches` active trajectories.
    ///
    /// Both returned vectors must have length `ctx.active_branches` and contain only finite values
    /// (`done_probs` are clamped to `[0.0, 1.0]` by the accumulator).
    fn score_step(&mut self, ctx: &BranchScoreContext<'_>) -> Result<(Vec<f32>, Vec<f32>)>;
}

impl<F> BranchScorer for F
where
    F: FnMut(&BranchScoreContext<'_>) -> Result<(Vec<f32>, Vec<f32>)>,
{
    fn score_step(&mut self, ctx: &BranchScoreContext<'_>) -> Result<(Vec<f32>, Vec<f32>)> {
        self(ctx)
    }
}

enum InnerScorer<'a> {
    Owned(Box<dyn BranchScorer + 'a>),
    Borrowed(&'a mut (dyn BranchScorer + 'a)),
}

impl InnerScorer<'_> {
    fn score_step(&mut self, ctx: &BranchScoreContext<'_>) -> Result<(Vec<f32>, Vec<f32>)> {
        match self {
            Self::Owned(s) => s.score_step(ctx),
            Self::Borrowed(s) => s.score_step(ctx),
        }
    }
}

/// `wasm32`-clean [`BranchScorer`] that bootstraps imagined rollout returns at the terminal
/// horizon step (`ctx.rollout_step + 1 == terminal_horizon_steps`) using a [`WorldValueHead`].
///
/// On every non-final rollout step, passes through `(rewards, done_probs)` from the optional inner
/// [`BranchScorer`] (or directly from the world model's reward/done heads when no inner scorer is
/// attached). On the final rollout step `H - 1`, slices `ctx.step.raw_latents` to
/// `0..ctx.active_branches`, runs `value_head.predict_value` under [`folo_core::no_grad`], and
/// adds `discount * (1.0 - done_prob) * value_weight * V(s_H)` to that step's reward.
///
/// Combined with [`TrajectoryAccumulator`] (`survival_weighting = true`), which weights step
/// `H - 1` by `discount^(H - 1) * S_{H - 1}`, this yields the exact survival-discounted
/// bootstrapped return:
///
/// `R_total = sum_{t=0}^{H-1} gamma^t * (S_t * r_t - terminal_penalty * S_t * d_t)
///            + gamma^H * S_H * value_weight * V(s_H)`
///
/// where `S_H = S_{H - 1} * (1 - d_{H - 1})`.
pub struct ValueBootstrappedScorer<'a> {
    value_head: &'a WorldValueHead,
    inner: Option<InnerScorer<'a>>,
    terminal_horizon_steps: usize,
    discount: f32,
    value_weight: f32,
}

impl<'a> ValueBootstrappedScorer<'a> {
    /// Construct a [`ValueBootstrappedScorer`] using model reward/done heads for intermediate steps
    /// and `value_head` for terminal bootstrapping at `terminal_horizon_steps` (`config.horizon *
    /// config.action_repeat`), with default `value_weight = 1.0`.
    pub fn new(value_head: &'a WorldValueHead, terminal_horizon_steps: usize, discount: f32) -> Result<Self> {
        if terminal_horizon_steps == 0 {
            return Err(WorldError::Invalid(
                "ValueBootstrappedScorer: terminal_horizon_steps must be >= 1".into(),
            ));
        }
        if !discount.is_finite() || discount <= 0.0 || discount > 1.0 {
            return Err(WorldError::Invalid(format!(
                "ValueBootstrappedScorer: discount must be finite and in (0.0, 1.0], got {discount}"
            )));
        }
        Ok(Self { value_head, inner: None, terminal_horizon_steps, discount, value_weight: 1.0 })
    }

    /// Construct a [`ValueBootstrappedScorer`] matching `config.horizon * config.action_repeat`
    /// and `config.discount`.
    pub fn from_planner_config(value_head: &'a WorldValueHead, config: &PlannerConfig) -> Result<Self> {
        let terminal_steps = config.horizon.checked_mul(config.action_repeat).ok_or_else(|| {
            WorldError::Invalid(format!(
                "ValueBootstrappedScorer: horizon ({}) * action_repeat ({}) overflows usize",
                config.horizon, config.action_repeat
            ))
        })?;
        Self::new(value_head, terminal_steps, config.discount)
    }

    /// Attach an owned inner [`BranchScorer`] (or closure) producing per-step `(rewards, done_probs)`.
    pub fn with_inner<S: BranchScorer + 'a>(mut self, scorer: S) -> Self {
        self.inner = Some(InnerScorer::Owned(Box::new(scorer)));
        self
    }

    /// Attach a mutably borrowed inner [`BranchScorer`] producing per-step `(rewards, done_probs)`.
    pub fn with_inner_ref(mut self, scorer: &'a mut (dyn BranchScorer + 'a)) -> Self {
        self.inner = Some(InnerScorer::Borrowed(scorer));
        self
    }

    /// Set the scalar multiplier applied to the terminal value estimate `V(s_H)` (default `1.0`,
    /// must be finite and `>= 0.0`).
    pub fn with_value_weight(mut self, value_weight: f32) -> Result<Self> {
        if !value_weight.is_finite() || value_weight < 0.0 {
            return Err(WorldError::Invalid(format!(
                "ValueBootstrappedScorer: value_weight must be finite and >= 0.0, got {value_weight}"
            )));
        }
        self.value_weight = value_weight;
        Ok(self)
    }

    /// Borrow the underlying [`WorldValueHead`].
    pub fn value_head(&self) -> &'a WorldValueHead {
        self.value_head
    }

    /// Total rollout transitions (`horizon * action_repeat`) at which terminal bootstrapping triggers.
    pub fn terminal_horizon_steps(&self) -> usize {
        self.terminal_horizon_steps
    }

    /// Discount factor `gamma` used for the terminal bootstrap term `gamma * (1 - d_{H-1}) * V(s_H)`.
    pub fn discount(&self) -> f32 {
        self.discount
    }

    /// Scalar multiplier applied to `V(s_H)`.
    pub fn value_weight(&self) -> f32 {
        self.value_weight
    }
}

impl BranchScorer for ValueBootstrappedScorer<'_> {
    fn score_step(&mut self, ctx: &BranchScoreContext<'_>) -> Result<(Vec<f32>, Vec<f32>)> {
        let active = ctx.active_branches;
        let (mut rewards, done_probs) = match self.inner.as_mut() {
            Some(inner) => {
                let (r, d) = inner.score_step(ctx)?;
                if r.len() != active || d.len() != active {
                    return Err(WorldError::Invalid(format!(
                        "ValueBootstrappedScorer: inner scorer returned ({}, {}) entries, expected ({active}, {active})",
                        r.len(),
                        d.len()
                    )));
                }
                (r, d)
            }
            None => (ctx.model_rewards.to_vec(), ctx.model_done_probs.to_vec()),
        };

        if active == 0
            || ctx.rollout_step.saturating_add(1) != self.terminal_horizon_steps
            || self.value_weight == 0.0
        {
            return Ok((rewards, done_probs));
        }

        let batch = ctx.step.batch_size();
        if active > batch {
            return Err(WorldError::Invalid(format!(
                "ValueBootstrappedScorer: active_branches ({active}) exceeds step batch_size ({batch})"
            )));
        }
        let active_latents = if active == batch {
            ctx.step.raw_latents.clone()
        } else {
            ctx.step.raw_latents.narrow(0, 0, active)?
        };

        let vals = {
            let _ng = no_grad();
            let v = self.value_head.predict_value(&active_latents)?;
            let v_cpu = if v.device().is_cpu() { v } else { v.to_device(Device::Cpu)? };
            v_cpu.to_vec::<f32>()?
        };
        if vals.len() != active {
            return Err(WorldError::Invalid(format!(
                "ValueBootstrappedScorer: value_head returned {} values, expected {active}",
                vals.len()
            )));
        }

        let gamma = f64::from(self.discount);
        let weight = f64::from(self.value_weight);
        for b in 0..active {
            let r = rewards[b];
            let d = done_probs[b];
            let v = vals[b];
            if !r.is_finite() || !d.is_finite() || !v.is_finite() {
                return Err(WorldError::Invalid(format!(
                    "ValueBootstrappedScorer: branch {b} has non-finite reward ({r}), done_prob ({d}), or value ({v})"
                )));
            }
            let cont = (1.0 - f64::from(d).clamp(0.0, 1.0)).clamp(0.0, 1.0);
            let total = f64::from(r) + gamma * cont * weight * f64::from(v);
            rewards[b] = checked_f64_to_f32(
                total,
                &format!("ValueBootstrappedScorer branch {b} bootstrapped reward"),
            )?;
        }

        Ok((rewards, done_probs))
    }
}

/// Narrow a finite `f64` scalar to `f32`, returning [`WorldError::Invalid`] if the narrowed value
/// overflows to `±inf` or is `NaN`.
#[inline]
pub(crate) fn checked_f64_to_f32(val: f64, label: &str) -> Result<f32> {
    let f = val as f32;
    if !f.is_finite() {
        return Err(WorldError::Invalid(format!("{label} ({val}) is non-finite in f32")));
    }
    Ok(f)
}

/// Accumulates discounted, optionally survival-weighted returns across parallel candidate branches.
///
/// For each rollout transition `t` (`discount_pow = gamma^t`), each active branch `b` updates:
/// - When `survival_weighting == true`:
///   `return_b += gamma^t * (surv_b * reward_{b,t} - terminal_penalty * surv_b * done_prob_{b,t})`
/// - When `survival_weighting == false`:
///   `return_b += gamma^t * (reward_{b,t} - terminal_penalty * done_prob_{b,t})`
/// - Always: `surv_b *= 1.0 - done_prob_{b,t}.clamp(0.0, 1.0)`
#[derive(Debug, Clone)]
pub struct TrajectoryAccumulator {
    returns: Vec<f64>,
    survivals: Vec<f64>,
    discount: f64,
    terminal_penalty: f64,
    survival_weighting: bool,
}

impl TrajectoryAccumulator {
    /// Create an accumulator for `count` branches starting at `return = 0.0` and `survival = 1.0`.
    pub fn new(count: usize, discount: f32, terminal_penalty: f32, survival_weighting: bool) -> Self {
        Self {
            returns: vec![0.0; count],
            survivals: vec![1.0; count],
            discount: f64::from(discount),
            terminal_penalty: f64::from(terminal_penalty),
            survival_weighting,
        }
    }

    /// Create an accumulator initialised from existing `(returns, survivals)` (e.g. expanded beam
    /// children inheriting their parent beam's cumulative return and survival probability).
    pub fn from_initial(
        returns: Vec<f64>,
        survivals: Vec<f64>,
        discount: f32,
        terminal_penalty: f32,
        survival_weighting: bool,
    ) -> Result<Self> {
        if returns.len() != survivals.len() {
            return Err(WorldError::Invalid(format!(
                "TrajectoryAccumulator::from_initial: returns len {} != survivals len {}",
                returns.len(),
                survivals.len()
            )));
        }
        Ok(Self {
            returns,
            survivals,
            discount: f64::from(discount),
            terminal_penalty: f64::from(terminal_penalty),
            survival_weighting,
        })
    }

    /// Accumulate one rollout step at 0-based `rollout_step` using per-branch `rewards` and
    /// `done_probs` (each of length `self.returns.len()`).
    ///
    /// Updates are atomic: if any branch has a non-finite input or overflows `f64`, no branch state
    /// is mutated.
    pub fn accumulate_values(
        &mut self,
        rollout_step: usize,
        rewards: &[f32],
        done_probs: &[f32],
    ) -> Result<()> {
        let n = self.returns.len();
        if rewards.len() != n || done_probs.len() != n {
            return Err(WorldError::Invalid(format!(
                "TrajectoryAccumulator: expected {n} rewards and done_probs, got {} and {}",
                rewards.len(),
                done_probs.len()
            )));
        }
        let done_f64: Vec<f64> = done_probs.iter().map(|&d| f64::from(d)).collect();
        let alive_f64: Vec<f64> =
            done_f64.iter().map(|&d| (1.0 - d.clamp(0.0, 1.0)).clamp(0.0, 1.0)).collect();
        self.accumulate_f64_probs(rollout_step, rewards, &done_f64, &alive_f64)
    }

    fn accumulate_f64_probs(
        &mut self,
        rollout_step: usize,
        rewards: &[f32],
        done_probs: &[f64],
        alive_probs: &[f64],
    ) -> Result<()> {
        let n = self.returns.len();
        if rewards.len() != n || done_probs.len() != n || alive_probs.len() != n {
            return Err(WorldError::Invalid(format!(
                "TrajectoryAccumulator: expected {n} rewards, done_probs, and alive_probs, got {}, {}, and {}",
                rewards.len(),
                done_probs.len(),
                alive_probs.len()
            )));
        }
        let gamma_t = self.discount.powf(rollout_step as f64);
        let mut next_returns = Vec::with_capacity(n);
        let mut next_survivals = Vec::with_capacity(n);
        for b in 0..n {
            let r = rewards[b];
            let d_raw = done_probs[b];
            let a_raw = alive_probs[b];
            if !r.is_finite() || !d_raw.is_finite() || !a_raw.is_finite() {
                return Err(WorldError::Invalid(format!(
                    "TrajectoryAccumulator: branch {b} step {rollout_step} produced non-finite reward ({r}) or done_prob ({d_raw})"
                )));
            }
            let d = d_raw.clamp(0.0, 1.0);
            let a = a_raw.clamp(0.0, 1.0);
            let s = self.survivals[b];
            let step_val = if self.survival_weighting {
                s * f64::from(r) - self.terminal_penalty * s * d
            } else {
                f64::from(r) - self.terminal_penalty * d
            };
            let next_ret = self.returns[b] + gamma_t * step_val;
            if !next_ret.is_finite() {
                return Err(WorldError::Invalid(format!(
                    "TrajectoryAccumulator: branch {b} step {rollout_step} return overflowed to non-finite"
                )));
            }
            next_returns.push(next_ret);
            next_survivals.push((s * a).clamp(0.0, 1.0));
        }
        self.returns = next_returns;
        self.survivals = next_survivals;
        Ok(())
    }

    /// Extract rewards & done probabilities for slots `0..active_branches` from `step` (ignoring
    /// inactive padding lanes and falling back to `0.0` when heads are absent), invoke the optional
    /// [`BranchScorer`], and accumulate into `self`.
    ///
    /// Performs synchronous readbacks of `step.reward_tensor` and `step.done_logits` when present
    /// (native CPU/GPU and `wasm32` CPU; browser WebGPU callers should read those tensors
    /// asynchronously and call [`Self::accumulate_values`]).
    #[allow(clippy::too_many_arguments)]
    pub fn accumulate_step<'a>(
        &mut self,
        step: &BatchedRolloutStep,
        active_branches: usize,
        horizon_step: usize,
        repeat_step: usize,
        rollout_step: usize,
        actions: &[Action],
        scorer: Option<&mut (dyn BranchScorer + 'a)>,
    ) -> Result<()> {
        if active_branches != self.returns.len() {
            return Err(WorldError::Invalid(format!(
                "TrajectoryAccumulator::accumulate_step: active_branches ({active_branches}) != accumulator len ({})",
                self.returns.len()
            )));
        }
        if actions.len() < active_branches {
            return Err(WorldError::Invalid(format!(
                "TrajectoryAccumulator::accumulate_step: actions len ({}) < active_branches ({active_branches})",
                actions.len()
            )));
        }
        let scores = extract_step_scores(step, active_branches)?;
        if let Some(scorer) = scorer {
            let model_dones_f32: Vec<f32> =
                scores.done_probs_f64.iter().map(|&p| (p as f32).clamp(0.0, 1.0)).collect();
            let ctx = BranchScoreContext {
                step,
                active_branches,
                horizon_step,
                repeat_step,
                rollout_step,
                actions: &actions[..active_branches],
                model_rewards: &scores.rewards,
                model_done_probs: &model_dones_f32,
            };
            let (custom_rewards, custom_dones) = scorer.score_step(&ctx)?;
            if custom_rewards.len() != active_branches || custom_dones.len() != active_branches {
                return Err(WorldError::Invalid(format!(
                    "BranchScorer::score_step returned ({}, {}) entries, expected ({active_branches}, {active_branches})",
                    custom_rewards.len(),
                    custom_dones.len()
                )));
            }
            self.accumulate_values(rollout_step, &custom_rewards, &custom_dones)
        } else {
            self.accumulate_f64_probs(
                rollout_step,
                &scores.rewards,
                &scores.done_probs_f64,
                &scores.alive_probs_f64,
            )
        }
    }

    /// Current cumulative returns in `f64`.
    pub fn returns_f64(&self) -> &[f64] {
        &self.returns
    }

    /// Current cumulative survival probabilities in `f64`.
    pub fn survivals_f64(&self) -> &[f64] {
        &self.survivals
    }

    /// Consume this accumulator and return full-precision `(returns, survivals)` in `f64`,
    /// validating that every entry is finite.
    pub(crate) fn finish_f64(self) -> Result<(Vec<f64>, Vec<f64>)> {
        for (b, (&r, &s)) in self.returns.iter().zip(&self.survivals).enumerate() {
            if !r.is_finite() || !s.is_finite() {
                return Err(WorldError::Invalid(format!(
                    "TrajectoryAccumulator::finish_f64: branch {b} return ({r}) or survival ({s}) is non-finite"
                )));
            }
        }
        Ok((self.returns, self.survivals))
    }

    /// Convert accumulated `(returns, survivals)` to `f32`, validating finiteness.
    pub fn finish(self) -> Result<(Vec<f32>, Vec<f32>)> {
        let mut out_r = Vec::with_capacity(self.returns.len());
        let mut out_s = Vec::with_capacity(self.survivals.len());
        for (b, (&r, &s)) in self.returns.iter().zip(&self.survivals).enumerate() {
            let rf = checked_f64_to_f32(r, &format!("TrajectoryAccumulator::finish branch {b} return"))?;
            let sf = checked_f64_to_f32(
                s.clamp(0.0, 1.0),
                &format!("TrajectoryAccumulator::finish branch {b} survival"),
            )?;
            out_r.push(rf);
            out_s.push(sf);
        }
        Ok((out_r, out_s))
    }
}

pub(crate) struct ExtractedStepScores {
    pub rewards: Vec<f32>,
    pub done_probs_f64: Vec<f64>,
    pub alive_probs_f64: Vec<f64>,
}

/// Extract per-branch model rewards and full-precision `f64` `(P(done), P(running))` probabilities
/// for slots `0..active_branches`, slicing head tensors to active lanes **before** decoding and
/// validating so inactive padding lanes cannot abort a valid search and small survival probabilities
/// (e.g. logits `[0, 20]`) are never cancelled to zero by `1.0 - (p_done as f32)`.
pub(crate) fn extract_step_scores(
    step: &BatchedRolloutStep,
    active_branches: usize,
) -> Result<ExtractedStepScores> {
    let b = step.batch_size();
    if active_branches > b {
        return Err(WorldError::Invalid(format!(
            "extract_step_scores: active_branches ({active_branches}) exceeds step batch_size ({b})"
        )));
    }
    if active_branches == 0 {
        return Ok(ExtractedStepScores {
            rewards: Vec::new(),
            done_probs_f64: Vec::new(),
            alive_probs_f64: Vec::new(),
        });
    }

    // Validate full-batch reward shape, then slice to `0..active_branches` before decoding.
    let reward_view = match &step.reward_tensor {
        Some(t) => {
            if t.dims() != [b, 1] && t.dims() != [b] {
                return Err(WorldError::Invalid(format!(
                    "BatchedRolloutStep::rewards: expected reward_tensor shape [{b}, 1] or [{b}], got {:?}",
                    t.dims()
                )));
            }
            Some(if active_branches == b { t.clone() } else { t.narrow(0, 0, active_branches)? })
        }
        None => None,
    };
    let reward_step = BatchedRolloutStep {
        frames: None,
        raw_latents: if active_branches == b {
            step.raw_latents.clone()
        } else {
            step.raw_latents.narrow(0, 0, active_branches)?
        },
        reward_tensor: reward_view,
        done_logits: None,
        step: step.step,
    };
    let rewards = match reward_step.rewards()? {
        Some(v) => v,
        None => vec![0.0; active_branches],
    };

    // Decode both `P(terminated)` and `P(running)` directly in `f64` from active-lane logits.
    let (done_probs_f64, alive_probs_f64) = match &step.done_logits {
        Some(t) => {
            if t.dims() != [b, 2] {
                return Err(WorldError::Invalid(format!(
                    "BatchedRolloutStep::done_probs: expected done_logits shape [{b}, 2], got {:?}",
                    t.dims()
                )));
            }
            let active_logits =
                if active_branches == b { t.clone() } else { t.narrow(0, 0, active_branches)? };
            let vals = active_logits.to_dtype(DType::F32)?.to_vec::<f32>()?;
            let mut dones = Vec::with_capacity(active_branches);
            let mut alives = Vec::with_capacity(active_branches);
            for (branch, &[l0, l1]) in vals.as_chunks::<2>().0.iter().enumerate() {
                if !l0.is_finite() || !l1.is_finite() {
                    return Err(WorldError::Invalid(format!(
                        "BatchedRolloutStep::done_probs: branch {branch} contains non-finite logits ({l0}, {l1})"
                    )));
                }
                let diff = f64::from(l0) - f64::from(l1);
                let (p_done, p_alive) = if diff >= 0.0 {
                    let e = (-diff).exp();
                    let denom = 1.0 + e;
                    (e / denom, 1.0 / denom)
                } else {
                    let e = diff.exp();
                    let denom = 1.0 + e;
                    (1.0 / denom, e / denom)
                };
                dones.push(p_done.clamp(0.0, 1.0));
                alives.push(p_alive.clamp(0.0, 1.0));
            }
            (dones, alives)
        }
        None => (vec![0.0; active_branches], vec![1.0; active_branches]),
    };

    Ok(ExtractedStepScores { rewards, done_probs_f64, alive_probs_f64 })
}

/// Full-precision `f64` scored trajectory evaluation outputs.
pub(crate) struct BatchEvalOutput {
    pub returns: Vec<f64>,
    pub survivals: Vec<f64>,
    pub imagined_steps: usize,
}

/// Evaluate `sequences` (each of length `config.horizon`) in chunks of `engine.batch_size()`
/// starting from `root_state`, using `step_batch_latents` (zero pixel/VAE decoding).
///
/// Under [`BatchedNoiseMode::Shared`] (CRN), every chunk restores the exact same `root_state`
/// `(seed, rng_counter)` so evaluation is mathematically invariant to `engine.batch_size()`.
/// Under [`BatchedNoiseMode::Independent`], each chunk receives a distinct deterministically mixed
/// seed so chunks do not duplicate independent noise realizations.
pub(crate) fn evaluate_trajectories<'a, W: WorldModel>(
    engine: &mut BatchedRolloutEngine<W>,
    root_state: &BatchedRolloutState,
    sequences: &[Vec<Action>],
    config: &PlannerConfig,
    iter_tag: u64,
    mut scorer: Option<&mut (dyn BranchScorer + 'a)>,
) -> Result<BatchEvalOutput> {
    let total = sequences.len();
    let batch_size = engine.batch_size();
    let horizon = config.horizon;
    let repeat = config.action_repeat;
    let mut returns = Vec::with_capacity(total);
    let mut survivals = Vec::with_capacity(total);
    let mut imagined_steps = 0usize;
    let mut step_actions: Vec<Action> = Vec::with_capacity(batch_size);

    for (chunk_idx, chunk) in sequences.chunks(batch_size).enumerate() {
        let chunk_len = chunk.len();
        let mut chunk_root = root_state.clone();
        if matches!(engine.noise_mode(), BatchedNoiseMode::Independent) && (chunk_idx > 0 || iter_tag > 0) {
            chunk_root.seed = mix_seed(&[root_state.seed, iter_tag, chunk_idx as u64, 0x4D50_4349]);
        }
        engine.restore_state(chunk_root)?;

        let mut acc = TrajectoryAccumulator::new(
            chunk_len,
            config.discount,
            config.terminal_penalty,
            config.survival_weighting,
        );

        for h in 0..horizon {
            step_actions.clear();
            for seq in chunk {
                step_actions.push(seq[h].clone());
            }
            let pad_action = step_actions[0].clone();
            while step_actions.len() < batch_size {
                step_actions.push(pad_action.clone());
            }
            for r in 0..repeat {
                let rollout_step = h * repeat + r;
                let step = engine.step_batch_latents(&step_actions)?;
                imagined_steps = imagined_steps.saturating_add(chunk_len);
                acc.accumulate_step(
                    &step,
                    chunk_len,
                    h,
                    r,
                    rollout_step,
                    &step_actions,
                    scorer.as_deref_mut(),
                )?;
            }
        }

        let (chunk_r, chunk_s) = acc.finish_f64()?;
        returns.extend(chunk_r);
        survivals.extend(chunk_s);
    }

    Ok(BatchEvalOutput { returns, survivals, imagined_steps })
}
