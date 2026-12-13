//! Discounted survival-weighted trajectory scoring, extensible [`BranchScorer`] hook, and shared
//! chunked batched trajectory evaluation over [`BatchedRolloutEngine`].
//!
//! Compiles cleanly to `wasm32-unknown-unknown`. Note that [`TrajectoryAccumulator::accumulate_step`]
//! performs synchronous readbacks of `step.reward_tensor` and `step.done_logits` (matching
//! [`BatchedRolloutStep::rewards`] / [`BatchedRolloutStep::done_probs`]), which work on native
//! CPU/GPU and `wasm32` CPU tensors; browser WebGPU callers should transfer those tensors
//! asynchronously via `folo_gpu::download_many_async` and pass the decoded slices to
//! [`TrajectoryAccumulator::accumulate_values`].

use folo_core::{Device, Tensor};
use folo_data::mix_seed;
use folo_data::world::Action;

use crate::batched_rollout::{
    BatchedNoiseMode, BatchedRolloutEngine, BatchedRolloutState, BatchedRolloutStep,
};
use crate::codec::tensor_to_cpu_f32;
use crate::error::{Result, WorldError};
use crate::model::WorldModel;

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

/// Full-precision per-step scoring output returned by [`BranchScorer::score_step_f64`].
#[derive(Debug, Clone)]
pub struct StepScore {
    /// Per-branch immediate step rewards in `f64` (`len == active_branches`).
    pub rewards: Vec<f64>,
    /// Per-branch termination probabilities in `[0.0, 1.0]` (`len == active_branches`).
    pub done_probs: Vec<f64>,
    /// Per-branch continuation probabilities `1 - done_prob` in `[0.0, 1.0]` (`len == active_branches`).
    pub alive_probs: Vec<f64>,
    /// Optional per-branch terminal contribution (`discount * value_weight * V(s_H)`) in `f64`,
    /// accumulated at `gamma^rollout_step * S_{rollout_step + 1}`.
    pub terminal_bonus_survival_weighted: Option<Vec<f64>>,
    /// Optional per-branch unweighted terminal contribution (`discount * value_weight * V(s_H)`) in
    /// `f64`, accumulated at `gamma^rollout_step`.
    pub terminal_bonus_unweighted: Option<Vec<f64>>,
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

    /// Optional pre-flight check invoked by [`super::WorldPlanner`] before starting a rollout
    /// search so channel, device, horizon, or discount mismatches fail fast without wasting ODE
    /// steps.
    fn validate_for_rollout(
        &self,
        _latent_channels: usize,
        _context_len: usize,
        _device: Device,
        _config: &PlannerConfig,
    ) -> Result<()> {
        Ok(())
    }

    /// Optional full-precision `f64` scoring hook used by [`TrajectoryAccumulator::accumulate_step`].
    ///
    /// Receives the model's full-precision `f64` `(done_probs, alive_probs)` and optional post-step
    /// rollout `context` (`[B, C_z * L, H_z, W_z]`, already clamped when pixel `clamp_output` is
    /// enabled). Default implementation delegates to [`Self::score_step`].
    fn score_step_f64(
        &mut self,
        ctx: &BranchScoreContext<'_>,
        _model_done_probs_f64: &[f64],
        _model_alive_probs_f64: &[f64],
        _post_context: Option<&Tensor>,
    ) -> Result<StepScore> {
        let active = ctx.active_branches;
        let (custom_rewards, custom_dones) = self.score_step(ctx)?;
        if custom_rewards.len() != active || custom_dones.len() != active {
            return Err(WorldError::Invalid(format!(
                "BranchScorer::score_step returned ({}, {}) entries, expected ({active}, {active})",
                custom_rewards.len(),
                custom_dones.len()
            )));
        }
        let rewards = slice_f32_to_f64(&custom_rewards);
        let done_probs = slice_f32_to_f64(&custom_dones);
        let alive_probs = dones_to_alive_f64(&done_probs);
        Ok(StepScore {
            rewards,
            done_probs,
            alive_probs,
            terminal_bonus_survival_weighted: None,
            terminal_bonus_unweighted: None,
        })
    }
}

impl<F> BranchScorer for F
where
    F: FnMut(&BranchScoreContext<'_>) -> Result<(Vec<f32>, Vec<f32>)>,
{
    fn score_step(&mut self, ctx: &BranchScoreContext<'_>) -> Result<(Vec<f32>, Vec<f32>)> {
        self(ctx)
    }
}

#[inline]
pub(crate) fn slice_f32_to_f64(vals: &[f32]) -> Vec<f64> {
    vals.iter().map(|&v| f64::from(v)).collect()
}

#[inline]
pub(crate) fn dones_to_alive_f64(dones: &[f64]) -> Vec<f64> {
    dones.iter().map(|&d| (1.0 - d.clamp(0.0, 1.0)).clamp(0.0, 1.0)).collect()
}

#[inline]
pub(crate) fn narrow_batch(t: &Tensor, batch: usize, active: usize) -> Result<Tensor> {
    Ok(if active == batch { t.clone() } else { t.narrow(0, 0, active)? })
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
        let rew_f64 = slice_f32_to_f64(rewards);
        let done_f64 = slice_f32_to_f64(done_probs);
        let alive_f64 = dones_to_alive_f64(&done_f64);
        self.accumulate_f64_full(rollout_step, &rew_f64, &done_f64, &alive_f64, None, None)
    }

    fn accumulate_f64_full(
        &mut self,
        rollout_step: usize,
        rewards: &[f64],
        done_probs: &[f64],
        alive_probs: &[f64],
        terminal_bonus_survival_weighted: Option<&[f64]>,
        terminal_bonus_unweighted: Option<&[f64]>,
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
        let bonuses = [
            (terminal_bonus_survival_weighted, true, "survival-weighted"),
            (terminal_bonus_unweighted, false, "unweighted"),
        ];
        for &(tb, _, kind) in &bonuses {
            if let Some(tb) = tb
                && tb.len() != n
            {
                return Err(WorldError::Invalid(format!(
                    "TrajectoryAccumulator: expected {n} {kind} terminal_bonus entries, got {}",
                    tb.len()
                )));
            }
        }
        let gamma_t = self.discount.powf(rollout_step as f64);
        let mut next_returns = Vec::with_capacity(n);
        let mut next_survivals = Vec::with_capacity(n);
        for b in 0..n {
            let (r, d_raw, a_raw) = (rewards[b], done_probs[b], alive_probs[b]);
            if !r.is_finite() || !d_raw.is_finite() || !a_raw.is_finite() {
                return Err(WorldError::Invalid(format!(
                    "TrajectoryAccumulator: branch {b} step {rollout_step} produced non-finite reward ({r}) or done_prob ({d_raw})"
                )));
            }
            let d = d_raw.clamp(0.0, 1.0);
            let a = a_raw.clamp(0.0, 1.0);
            let s = self.survivals[b];
            let next_surv = (s * a).clamp(0.0, 1.0);
            let step_val = if self.survival_weighting {
                s * r - self.terminal_penalty * s * d
            } else {
                r - self.terminal_penalty * d
            };
            let mut term_val = 0.0f64;
            for &(tb, surv_weighted, kind) in &bonuses {
                if let Some(tb) = tb {
                    let bonus = tb[b];
                    if !bonus.is_finite() {
                        return Err(WorldError::Invalid(format!(
                            "TrajectoryAccumulator: branch {b} step {rollout_step} produced non-finite {kind} terminal bonus ({bonus})"
                        )));
                    }
                    term_val += if surv_weighted { next_surv * bonus } else { bonus };
                }
            }
            let next_ret = self.returns[b] + gamma_t * step_val + gamma_t * term_val;
            if !next_ret.is_finite() {
                return Err(WorldError::Invalid(format!(
                    "TrajectoryAccumulator: branch {b} step {rollout_step} return overflowed to non-finite"
                )));
            }
            next_returns.push(next_ret);
            next_survivals.push(next_surv);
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
        self.accumulate_step_with_context(
            step,
            None,
            active_branches,
            horizon_step,
            repeat_step,
            rollout_step,
            actions,
            scorer,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn accumulate_step_with_context<'a>(
        &mut self,
        step: &BatchedRolloutStep,
        post_context: Option<&Tensor>,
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
            let scored =
                scorer.score_step_f64(&ctx, &scores.done_probs_f64, &scores.alive_probs_f64, post_context)?;
            self.accumulate_f64_full(
                rollout_step,
                &scored.rewards,
                &scored.done_probs,
                &scored.alive_probs,
                scored.terminal_bonus_survival_weighted.as_deref(),
                scored.terminal_bonus_unweighted.as_deref(),
            )
        } else {
            let rew_f64 = slice_f32_to_f64(&scores.rewards);
            self.accumulate_f64_full(
                rollout_step,
                &rew_f64,
                &scores.done_probs_f64,
                &scores.alive_probs_f64,
                None,
                None,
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
            Some(narrow_batch(t, b, active_branches)?)
        }
        None => None,
    };
    let reward_step = BatchedRolloutStep {
        frames: None,
        raw_latents: narrow_batch(&step.raw_latents, b, active_branches)?,
        reward_tensor: reward_view,
        done_logits: None,
        step: step.step,
    };
    let rewards = reward_step.rewards()?.unwrap_or_else(|| vec![0.0; active_branches]);

    // Decode both `P(terminated)` and `P(running)` directly in `f64` from active-lane logits.
    let (done_probs_f64, alive_probs_f64) = match &step.done_logits {
        Some(t) => {
            if t.dims() != [b, 2] {
                return Err(WorldError::Invalid(format!(
                    "BatchedRolloutStep::done_probs: expected done_logits shape [{b}, 2], got {:?}",
                    t.dims()
                )));
            }
            let vals = tensor_to_cpu_f32(&narrow_batch(t, b, active_branches)?)?;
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

/// Roll out `repeat` latent steps of `step_actions`, accumulating active-branch scores into `acc`
/// and adding `active_branches * repeat` to `imagined_steps`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn rollout_repeat_steps<'a, W: WorldModel>(
    engine: &mut BatchedRolloutEngine<W>,
    acc: &mut TrajectoryAccumulator,
    step_actions: &[Action],
    active_branches: usize,
    horizon_step: usize,
    repeat: usize,
    scorer: &mut Option<&mut (dyn BranchScorer + 'a)>,
    imagined_steps: &mut usize,
) -> Result<()> {
    for r in 0..repeat {
        let rollout_step = horizon_step * repeat + r;
        let step = engine.step_batch_latents(step_actions)?;
        *imagined_steps = imagined_steps.saturating_add(active_branches);
        acc.accumulate_step_with_context(
            &step,
            Some(&engine.state().context),
            active_branches,
            horizon_step,
            r,
            rollout_step,
            step_actions,
            scorer.as_deref_mut(),
        )?;
    }
    Ok(())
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
            rollout_repeat_steps(
                engine,
                &mut acc,
                &step_actions,
                chunk_len,
                h,
                repeat,
                &mut scorer,
                &mut imagined_steps,
            )?;
        }

        let (chunk_r, chunk_s) = acc.finish_f64()?;
        returns.extend(chunk_r);
        survivals.extend(chunk_s);
    }

    Ok(BatchEvalOutput { returns, survivals, imagined_steps })
}
