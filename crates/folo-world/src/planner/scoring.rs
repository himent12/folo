//! Discounted survival-weighted trajectory scoring, extensible [`BranchScorer`] hook, and shared
//! chunked batched trajectory evaluation over [`BatchedRolloutEngine`].
//!
//! Compiles cleanly to `wasm32-unknown-unknown`.

use folo_data::mix_seed;
use folo_data::world::Action;

use crate::batched_rollout::{
    BatchedNoiseMode, BatchedRolloutEngine, BatchedRolloutState, BatchedRolloutStep,
};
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
    /// Actions applied on this transition (`actions.len() >= active_branches`).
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
    /// `done_probs` (each of length `self.len()`).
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
        let gamma_t = self.discount.powf(rollout_step as f64);
        for b in 0..n {
            let r = rewards[b];
            let d_raw = done_probs[b];
            if !r.is_finite() || !d_raw.is_finite() {
                return Err(WorldError::Invalid(format!(
                    "TrajectoryAccumulator: branch {b} step {rollout_step} produced non-finite reward ({r}) or done_prob ({d_raw})"
                )));
            }
            let d = f64::from(d_raw.clamp(0.0, 1.0));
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
            self.returns[b] = next_ret;
            self.survivals[b] = (s * (1.0 - d)).clamp(0.0, 1.0);
        }
        Ok(())
    }

    /// Extract rewards & done probabilities from `step` (falling back to `0.0` when heads are
    /// absent), invoke the optional [`BranchScorer`], and accumulate into `self`.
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
        let (model_rewards, model_dones) = extract_step_scores(step, active_branches)?;
        if let Some(scorer) = scorer {
            let ctx = BranchScoreContext {
                step,
                active_branches,
                horizon_step,
                repeat_step,
                rollout_step,
                actions,
                model_rewards: &model_rewards,
                model_done_probs: &model_dones,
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
            self.accumulate_values(rollout_step, &model_rewards, &model_dones)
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

    /// Convert accumulated `(returns, survivals)` to `f32`, validating finiteness.
    pub fn finish(self) -> Result<(Vec<f32>, Vec<f32>)> {
        let mut out_r = Vec::with_capacity(self.returns.len());
        let mut out_s = Vec::with_capacity(self.survivals.len());
        for (b, (&r, &s)) in self.returns.iter().zip(&self.survivals).enumerate() {
            let rf = r as f32;
            let sf = (s as f32).clamp(0.0, 1.0);
            if !rf.is_finite() || !sf.is_finite() {
                return Err(WorldError::Invalid(format!(
                    "TrajectoryAccumulator::finish: branch {b} return ({rf}) or survival ({sf}) is non-finite"
                )));
            }
            out_r.push(rf);
            out_s.push(sf);
        }
        Ok((out_r, out_s))
    }
}

/// Extract per-branch model rewards and termination probabilities for slots `0..active_branches`,
/// defaulting to `0.0` when the model omits reward or done heads.
pub(crate) fn extract_step_scores(
    step: &BatchedRolloutStep,
    active_branches: usize,
) -> Result<(Vec<f32>, Vec<f32>)> {
    let b = step.batch_size();
    if active_branches > b {
        return Err(WorldError::Invalid(format!(
            "extract_step_scores: active_branches ({active_branches}) exceeds step batch_size ({b})"
        )));
    }
    let rewards = match step.rewards()? {
        Some(mut v) => {
            v.truncate(active_branches);
            v
        }
        None => vec![0.0; active_branches],
    };
    let done_probs = match step.done_probs()? {
        Some(mut v) => {
            v.truncate(active_branches);
            for p in &mut v {
                *p = p.clamp(0.0, 1.0);
            }
            v
        }
        None => vec![0.0; active_branches],
    };
    Ok((rewards, done_probs))
}

/// Scored full-horizon trajectory evaluation outputs.
pub(crate) struct BatchEvalOutput {
    pub returns: Vec<f32>,
    pub survivals: Vec<f32>,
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

        let (chunk_r, chunk_s) = acc.finish()?;
        returns.extend(chunk_r);
        survivals.extend(chunk_s);
    }

    Ok(BatchEvalOutput { returns, survivals, imagined_steps })
}
