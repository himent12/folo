//! Real-time, `wasm32`-clean GPU Model Predictive Control (MPC) Planner Suite over
//! [`BatchedRolloutEngine`].
//!
//! Provides four trajectory-optimization planners sharing one unified API ([`WorldPlanner`]),
//! discounted survival-weighted trajectory scoring ([`TrajectoryAccumulator`] and optional
//! [`BranchScorer`]), Common Random Numbers ([`BatchedNoiseMode::Shared`]), latent-only rollout
//! lookahead (`step_batch_latents`, skipping VAE pixel decoding), and receding-horizon warm-start
//! shifting:
//!
//! - [`PlannerKind::Exhaustive`]: exact tree search over all `A^H` discrete action sequences.
//! - [`PlannerKind::BeamSearch`]: batched beam search using on-device
//!   [`BatchedRolloutEngine::select_branches`] pruning.
//! - [`PlannerKind::Cem`]: Cross-Entropy Method over discrete categorical or bounded continuous
//!   diagonal Gaussian trajectory distributions.
//! - [`PlannerKind::Mppi`]: Model Predictive Path Integral with numerically stable softmax
//!   importance weighting.
//!
//! Compiles cleanly to `wasm32-unknown-unknown`. Synchronous planning methods
//! (`WorldPlanner::plan_from_*`) execute on native CPU/GPU and `wasm32` CPU tensors; on browser
//! WebGPU (`wasm32` + GPU tensors), blocking GPU→CPU readbacks of `reward_tensor` / `done_logits`
//! are unsupported (browser WebGPU planners should drive `BatchedRolloutEngine::step_batch_latents`
//! with `folo_gpu::download_many_async` and [`TrajectoryAccumulator::accumulate_values`]).

mod beam;
mod cem;
mod exhaustive;
mod mppi;
mod scoring;
mod value_bootstrap;

use folo_core::rng::Rng;
use folo_data::{
    Image, mix_seed,
    world::{Action, ActionSpace},
};
use serde::{Deserialize, Serialize};

use crate::batched_rollout::{BatchedNoiseMode, BatchedRolloutEngine, BatchedRolloutState};
use crate::config::WorldActionConfig;
use crate::error::{Result, WorldError};
use crate::model::WorldModel;
use crate::rollout::RolloutState;
use crate::sampler::SampleConfig;

use self::beam::{BeamWarmStart, branch_factor, plan_beam};
use self::cem::{CemWarmStart, plan_cem};
use self::exhaustive::plan_exhaustive;
use self::mppi::{MppiWarmStart, plan_mppi};

pub use self::scoring::{BranchScoreContext, BranchScorer, StepScore, TrajectoryAccumulator};
pub use self::value_bootstrap::ValueBootstrappedScorer;

/// Planning algorithm executed by [`WorldPlanner`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PlannerKind {
    /// Exact tree search evaluating every discrete action sequence in `A^H` (bounded by
    /// `PlannerConfig::max_branches`).
    Exhaustive,
    /// Batched beam search expanding the top `beam_width` trajectories per step and pruning
    /// on-device via [`BatchedRolloutEngine::select_branches`].
    BeamSearch,
    /// Cross-Entropy Method iterating elite selection and momentum distribution updates.
    #[default]
    Cem,
    /// Model Predictive Path Integral with softmax importance-weighted trajectory updates.
    Mppi,
}

mod noise_mode_serde {
    use serde::{Deserialize, Deserializer, Serializer};

    use crate::batched_rollout::BatchedNoiseMode;

    pub fn serialize<S: Serializer>(mode: &BatchedNoiseMode, s: S) -> Result<S::Ok, S::Error> {
        let name = match mode {
            BatchedNoiseMode::Shared => "shared",
            BatchedNoiseMode::Independent => "independent",
        };
        s.serialize_str(name)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<BatchedNoiseMode, D::Error> {
        let s = String::deserialize(d)?;
        match s.as_str() {
            "shared" => Ok(BatchedNoiseMode::Shared),
            "independent" => Ok(BatchedNoiseMode::Independent),
            other => Err(serde::de::Error::custom(format!(
                "unknown BatchedNoiseMode `{other}` (expected \"shared\" or \"independent\")"
            ))),
        }
    }
}

/// Configuration for [`WorldPlanner`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct PlannerConfig {
    /// Planning algorithm (`Exhaustive`, `BeamSearch`, `Cem`, or `Mppi`).
    pub kind: PlannerKind,
    /// Number of planned macro-actions (`H >= 1`).
    pub horizon: usize,
    /// Per-step reward discount factor `gamma` in `(0.0, 1.0]`.
    pub discount: f32,
    /// Non-negative penalty subtracted proportionally to termination probability (`>= 0.0`).
    pub terminal_penalty: f32,
    /// Multiply future rewards and penalties by cumulative survival probability `prod (1 - p_done)`.
    pub survival_weighting: bool,
    /// Carry and shift (`step t <- step t+1`) the optimized plan across consecutive planning calls.
    pub warm_start: bool,
    /// Deterministic RNG seed for action sampling and frame-context rollout seeding.
    pub seed: u64,
    /// Number of consecutive world-model transitions per planned macro-action (`>= 1`).
    pub action_repeat: usize,
    /// Noise sharing mode across parallel branches (default [`BatchedNoiseMode::Shared`] CRN).
    #[serde(with = "noise_mode_serde")]
    pub noise_mode: BatchedNoiseMode,
    /// Maximum `A^H` sequence count allowed by [`PlannerKind::Exhaustive`].
    pub max_branches: usize,
    /// Number of surviving beams kept after each step of [`PlannerKind::BeamSearch`].
    pub beam_width: usize,
    /// Number of continuous candidate actions expanded per beam in [`PlannerKind::BeamSearch`].
    pub continuous_branch_factor: usize,
    /// Candidate trajectories evaluated per iteration of [`PlannerKind::Cem`] or [`PlannerKind::Mppi`].
    pub num_samples: usize,
    /// Top trajectories retained to refit the distribution in [`PlannerKind::Cem`].
    pub num_elites: usize,
    /// Number of optimization rounds for [`PlannerKind::Cem`] or [`PlannerKind::Mppi`].
    pub iterations: usize,
    /// Initial Gaussian exploration standard deviation (in action units) for continuous planners.
    pub init_std: f32,
    /// Lower bound on Gaussian standard deviation for continuous CEM / iterative MPPI.
    pub min_std: f32,
    /// Exponential moving-average retention factor in `[0.0, 1.0)` for CEM distribution updates
    /// (`new = momentum * old + (1 - momentum) * elite_fit`).
    pub momentum: f32,
    /// Softmax inverse-temperature (`lambda > 0.0`) for [`PlannerKind::Mppi`].
    pub temperature: f32,
}

impl Default for PlannerConfig {
    fn default() -> Self {
        Self {
            kind: PlannerKind::Cem,
            horizon: 6,
            discount: 0.99,
            terminal_penalty: 0.0,
            survival_weighting: true,
            warm_start: true,
            seed: 0,
            action_repeat: 1,
            noise_mode: BatchedNoiseMode::Shared,
            max_branches: 1024,
            beam_width: 8,
            continuous_branch_factor: 8,
            num_samples: 32,
            num_elites: 8,
            iterations: 3,
            init_std: 0.5,
            min_std: 0.05,
            momentum: 0.25,
            temperature: 1.0,
        }
    }
}

impl PlannerConfig {
    /// Preset for exact [`PlannerKind::Exhaustive`] tree search over `horizon` steps.
    pub fn exhaustive(horizon: usize) -> Self {
        Self { kind: PlannerKind::Exhaustive, horizon, ..Self::default() }
    }

    /// Preset for [`PlannerKind::BeamSearch`] with `horizon` and `beam_width`.
    pub fn beam_search(horizon: usize, beam_width: usize) -> Self {
        Self { kind: PlannerKind::BeamSearch, horizon, beam_width, ..Self::default() }
    }

    /// Preset for [`PlannerKind::Cem`] with `horizon`, `num_samples`, `num_elites`, and `iterations`.
    pub fn cem(horizon: usize, num_samples: usize, num_elites: usize, iterations: usize) -> Self {
        Self { kind: PlannerKind::Cem, horizon, num_samples, num_elites, iterations, ..Self::default() }
    }

    /// Preset for [`PlannerKind::Mppi`] with `horizon`, `num_samples`, and softmax `temperature`.
    pub fn mppi(horizon: usize, num_samples: usize, temperature: f32) -> Self {
        Self {
            kind: PlannerKind::Mppi,
            horizon,
            num_samples,
            num_elites: num_samples.clamp(1, 8),
            iterations: 1,
            temperature,
            ..Self::default()
        }
    }

    /// Set the discount factor `gamma` in `(0.0, 1.0]`.
    pub fn with_discount(mut self, discount: f32) -> Self {
        self.discount = discount;
        self
    }

    /// Set the non-negative terminal penalty subtracted on predicted terminations.
    pub fn with_terminal_penalty(mut self, penalty: f32) -> Self {
        self.terminal_penalty = penalty;
        self
    }

    /// Enable or disable survival-probability weighting across future steps.
    pub fn with_survival_weighting(mut self, on: bool) -> Self {
        self.survival_weighting = on;
        self
    }

    /// Enable or disable receding-horizon warm-start shifting between planning calls.
    pub fn with_warm_start(mut self, on: bool) -> Self {
        self.warm_start = on;
        self
    }

    /// Set the deterministic planner seed.
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Set the number of consecutive transitions per planned macro-action (`>= 1`).
    pub fn with_action_repeat(mut self, action_repeat: usize) -> Self {
        self.action_repeat = action_repeat;
        self
    }

    /// Set the batched noise sharing mode (`Shared` CRN vs `Independent`).
    pub fn with_noise_mode(mut self, noise_mode: BatchedNoiseMode) -> Self {
        self.noise_mode = noise_mode;
        self
    }

    /// Set the continuous exploration standard deviation bounds `(init_std, min_std)`.
    pub fn with_std(mut self, init_std: f32, min_std: f32) -> Self {
        self.init_std = init_std;
        self.min_std = min_std;
        self
    }

    /// Set the CEM momentum factor in `[0.0, 1.0)`.
    pub fn with_momentum(mut self, momentum: f32) -> Self {
        self.momentum = momentum;
        self
    }

    /// Set the number of optimization iterations (CEM / iterative MPPI).
    pub fn with_iterations(mut self, iterations: usize) -> Self {
        self.iterations = iterations;
        self
    }

    /// Set the continuous candidate branch factor per beam for [`PlannerKind::BeamSearch`].
    pub fn with_continuous_branch_factor(mut self, factor: usize) -> Self {
        self.continuous_branch_factor = factor;
        self
    }

    /// Set the maximum allowed `A^H` branch count for [`PlannerKind::Exhaustive`].
    pub fn with_max_branches(mut self, max_branches: usize) -> Self {
        self.max_branches = max_branches;
        self
    }

    /// Strictly validate every hyperparameter against `action_space`.
    pub fn validate(&self, action_space: &ActionSpace) -> Result<()> {
        action_space.validate()?;
        if self.horizon == 0 {
            return Err(WorldError::Invalid("PlannerConfig: horizon must be >= 1".into()));
        }
        if self.action_repeat == 0 {
            return Err(WorldError::Invalid("PlannerConfig: action_repeat must be >= 1".into()));
        }
        if self.horizon.checked_mul(self.action_repeat).is_none() {
            return Err(WorldError::Invalid(format!(
                "PlannerConfig: horizon ({}) * action_repeat ({}) overflows usize",
                self.horizon, self.action_repeat
            )));
        }
        if !self.discount.is_finite() || self.discount <= 0.0 || self.discount > 1.0 {
            return Err(WorldError::Invalid(format!(
                "PlannerConfig: discount must be finite and in (0.0, 1.0], got {}",
                self.discount
            )));
        }
        if !self.terminal_penalty.is_finite() || self.terminal_penalty < 0.0 {
            return Err(WorldError::Invalid(format!(
                "PlannerConfig: terminal_penalty must be finite and >= 0.0, got {}",
                self.terminal_penalty
            )));
        }
        if self.max_branches == 0 {
            return Err(WorldError::Invalid("PlannerConfig: max_branches must be >= 1".into()));
        }
        if self.beam_width == 0 {
            return Err(WorldError::Invalid("PlannerConfig: beam_width must be >= 1".into()));
        }
        if self.continuous_branch_factor == 0 {
            return Err(WorldError::Invalid("PlannerConfig: continuous_branch_factor must be >= 1".into()));
        }
        if self.num_samples == 0 {
            return Err(WorldError::Invalid("PlannerConfig: num_samples must be >= 1".into()));
        }
        if self.num_elites == 0 {
            return Err(WorldError::Invalid("PlannerConfig: num_elites must be >= 1".into()));
        }
        if self.iterations == 0 {
            return Err(WorldError::Invalid("PlannerConfig: iterations must be >= 1".into()));
        }
        if !self.init_std.is_finite() || self.init_std <= 0.0 {
            return Err(WorldError::Invalid(format!(
                "PlannerConfig: init_std must be finite and > 0.0, got {}",
                self.init_std
            )));
        }
        if !self.min_std.is_finite() || self.min_std <= 0.0 || self.min_std > self.init_std {
            return Err(WorldError::Invalid(format!(
                "PlannerConfig: min_std must be finite and in (0.0, init_std={}], got {}",
                self.init_std, self.min_std
            )));
        }
        if !self.momentum.is_finite() || !(0.0..1.0).contains(&self.momentum) {
            return Err(WorldError::Invalid(format!(
                "PlannerConfig: momentum must be finite and in [0.0, 1.0), got {}",
                self.momentum
            )));
        }
        if !self.temperature.is_finite() || self.temperature <= 0.0 {
            return Err(WorldError::Invalid(format!(
                "PlannerConfig: temperature must be finite and > 0.0, got {}",
                self.temperature
            )));
        }

        match self.kind {
            PlannerKind::Exhaustive => match action_space {
                ActionSpace::Discrete { names } => {
                    let total = checked_pow_usize(names.len(), self.horizon).ok_or_else(|| {
                        WorldError::Invalid(format!(
                            "PlannerConfig: Exhaustive {}^{} overflows usize",
                            names.len(),
                            self.horizon
                        ))
                    })?;
                    if total > self.max_branches {
                        return Err(WorldError::Invalid(format!(
                            "PlannerConfig: Exhaustive {}^{} = {total} exceeds max_branches ({})",
                            names.len(),
                            self.horizon,
                            self.max_branches
                        )));
                    }
                }
                ActionSpace::Continuous { .. } => {
                    return Err(WorldError::Invalid(
                        "PlannerConfig: Exhaustive planner requires ActionSpace::Discrete".into(),
                    ));
                }
            },
            PlannerKind::BeamSearch => {
                let k = branch_factor(action_space, self);
                if self.beam_width.checked_mul(k).is_none() {
                    return Err(WorldError::Invalid(format!(
                        "PlannerConfig: beam_width ({}) * branch_factor ({k}) overflows usize",
                        self.beam_width
                    )));
                }
            }
            PlannerKind::Cem => {
                if self.num_elites > self.num_samples {
                    return Err(WorldError::Invalid(format!(
                        "PlannerConfig: num_elites ({}) must be <= num_samples ({})",
                        self.num_elites, self.num_samples
                    )));
                }
            }
            PlannerKind::Mppi => {}
        }

        Ok(())
    }
}

/// Output of one MPC planning call.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PlanResult {
    /// Immediate macro-action recommended for execution (`action_sequence[0]`).
    pub best_action: Action,
    /// Full planned macro-action sequence of length `PlannerConfig::horizon`.
    pub action_sequence: Vec<Action>,
    /// Expected discounted (and optionally survival-weighted) cumulative return of the plan.
    pub expected_return: f32,
    /// Predicted survival probability `prod_t (1 - done_prob_t)` in `[0.0, 1.0]` over the plan.
    pub survival_prob: f32,
    /// Total candidate branches / trajectories evaluated during this planning call.
    pub branches_evaluated: usize,
    /// Total single-branch imagined rollout transitions executed during this planning call.
    pub imagined_steps: usize,
}

#[derive(Debug, Clone)]
enum WarmStartState {
    Beam(BeamWarmStart),
    Cem(CemWarmStart),
    Mppi(MppiWarmStart),
}

impl WarmStartState {
    fn shift(&mut self, action_space: &ActionSpace) {
        match self {
            Self::Beam(b) => b.shift(action_space),
            Self::Cem(c) => c.shift(action_space),
            Self::Mppi(m) => m.shift(action_space),
        }
    }

    fn nominal_sequence(&self) -> Vec<Action> {
        match self {
            Self::Beam(b) => b.nominal.clone(),
            Self::Cem(c) => c.nominal_sequence(),
            Self::Mppi(m) => m.nominal_sequence(),
        }
    }
}

/// Unified GPU Model Predictive Control planner over any [`WorldModel`] via [`BatchedRolloutEngine`].
///
/// Compiles cleanly to `wasm32-unknown-unknown` and runs synchronously on native CPU/GPU and
/// `wasm32` CPU backends. On browser WebGPU (`wasm32` + GPU tensors), blocking readbacks of
/// `reward_tensor` / `done_logits` are rejected by the browser backend; drive
/// [`BatchedRolloutEngine::step_batch_latents`] asynchronously via `folo_gpu::download_many_async`
/// and score decoded slices with [`TrajectoryAccumulator::accumulate_values`].
pub struct WorldPlanner<W: WorldModel> {
    engine: BatchedRolloutEngine<W>,
    action_space: ActionSpace,
    config: PlannerConfig,
    warm_start: Option<WarmStartState>,
    warm_start_pending_shift: bool,
    plan_step: u64,
}

impl<W: WorldModel> WorldPlanner<W> {
    /// Compute the recommended [`BatchedRolloutEngine`] batch size for `(config, action_space)`.
    ///
    /// - `Exhaustive`: `min(A^H, 64)` (larger trees are chunked automatically).
    /// - `BeamSearch`: `beam_width * branch_factor` (capped at `256`, keeping the zero-extract
    ///   `select_branches` GPU path active for standard beam widths).
    /// - `Cem` / `Mppi`: `num_samples`.
    pub fn recommended_batch_size(config: &PlannerConfig, action_space: &ActionSpace) -> Result<usize> {
        config.validate(action_space)?;
        let batch = match config.kind {
            PlannerKind::Exhaustive => {
                let a = action_space.size();
                let total = checked_pow_usize(a, config.horizon).unwrap_or(config.max_branches);
                total.clamp(1, 64)
            }
            PlannerKind::BeamSearch => {
                let k = branch_factor(action_space, config);
                config.beam_width.saturating_mul(k).clamp(1, 256)
            }
            PlannerKind::Cem | PlannerKind::Mppi => config.num_samples.max(1),
        };
        Ok(batch)
    }

    /// Construct a [`WorldPlanner`] owning a freshly sized [`BatchedRolloutEngine`].
    pub fn new(
        model: W,
        sample_cfg: SampleConfig,
        action_space: ActionSpace,
        config: PlannerConfig,
    ) -> Result<Self> {
        config.validate(&action_space)?;
        validate_action_space_matches_model(&action_space, &model.config().action)?;
        let batch_size = Self::recommended_batch_size(&config, &action_space)?;
        let mut engine = BatchedRolloutEngine::new(model, sample_cfg, batch_size, config.seed)?;
        engine.set_noise_mode(config.noise_mode);
        Ok(Self {
            engine,
            action_space,
            config,
            warm_start: None,
            warm_start_pending_shift: false,
            plan_step: 0,
        })
    }

    /// Wrap an existing [`BatchedRolloutEngine`] (with any `batch_size >= 1`; planners chunk
    /// cleanly when candidate counts exceed `engine.batch_size()`).
    pub fn from_engine(
        mut engine: BatchedRolloutEngine<W>,
        action_space: ActionSpace,
        config: PlannerConfig,
    ) -> Result<Self> {
        config.validate(&action_space)?;
        validate_action_space_matches_model(&action_space, &engine.model().config().action)?;
        engine.set_noise_mode(config.noise_mode);
        Ok(Self {
            engine,
            action_space,
            config,
            warm_start: None,
            warm_start_pending_shift: false,
            plan_step: 0,
        })
    }

    /// Borrow the underlying [`BatchedRolloutEngine`].
    pub fn engine(&self) -> &BatchedRolloutEngine<W> {
        &self.engine
    }

    /// Mutably borrow the underlying [`BatchedRolloutEngine`].
    pub fn engine_mut(&mut self) -> &mut BatchedRolloutEngine<W> {
        &mut self.engine
    }

    /// Consume this planner and return the underlying [`BatchedRolloutEngine`].
    pub fn into_engine(self) -> BatchedRolloutEngine<W> {
        self.engine
    }

    /// Active [`PlannerConfig`].
    pub fn config(&self) -> &PlannerConfig {
        &self.config
    }

    /// Replace the active [`PlannerConfig`], updating the engine's noise mode and clearing any
    /// incompatible warm-start state if `kind`, `horizon`, `action_repeat`, or `warm_start` changed.
    pub fn set_config(&mut self, config: PlannerConfig) -> Result<()> {
        config.validate(&self.action_space)?;
        let reset_ws = config.kind != self.config.kind
            || config.horizon != self.config.horizon
            || config.action_repeat != self.config.action_repeat
            || !config.warm_start;
        self.engine.set_noise_mode(config.noise_mode);
        self.config = config;
        if reset_ws {
            self.reset_warm_start();
        }
        Ok(())
    }

    /// Action space planned over.
    pub fn action_space(&self) -> &ActionSpace {
        &self.action_space
    }

    /// Clear any cached receding-horizon warm-start distribution and reset the internal step counter.
    pub fn reset_warm_start(&mut self) {
        self.warm_start = None;
        self.warm_start_pending_shift = false;
        self.plan_step = 0;
    }

    /// Explicitly shift the cached warm-start plan forward by one macro-step (`step t <- step t+1`,
    /// re-initialising step `H - 1` to the uninformed prior) and advance the planner's step counter.
    ///
    /// Consecutive `plan_from_*` calls also shift automatically when `PlannerConfig::warm_start` is
    /// `true`, without double-shifting if `advance_warm_start()` was already called explicitly.
    pub fn advance_warm_start(&mut self) {
        if let Some(ref mut ws) = self.warm_start {
            ws.shift(&self.action_space);
        }
        self.warm_start_pending_shift = false;
        self.plan_step = self.plan_step.wrapping_add(1);
    }

    /// Inspect the current warm-start nominal action sequence, if any.
    pub fn warm_start_sequence(&self) -> Option<Vec<Action>> {
        self.warm_start.as_ref().map(WarmStartState::nominal_sequence)
    }

    /// Plan from a single-stream [`RolloutState`] (carrying forward its context frames, action
    /// history, optional recurrent spatial memory, and Philox RNG stream with zero pixel
    /// re-encoding).
    ///
    /// Transactional on error: if reset or planning fails, the underlying engine state, warm-start
    /// cache, and step counter are restored to their pre-call values.
    pub fn plan_from_state(&mut self, state: &RolloutState) -> Result<PlanResult> {
        let prev_engine = self.engine.fork_state();
        let res = (|| -> Result<PlanResult> {
            self.engine.reset_from_rollout_state(state)?;
            let root_state = self.engine.fork_state();
            self.plan_from_batched_root(&root_state, None)
        })();
        if res.is_err() {
            let _ = self.engine.restore_state(prev_engine);
        }
        res
    }

    /// Plan from a single-stream [`RolloutState`] using a custom [`BranchScorer`] callback/closure.
    ///
    /// Transactional on error: if reset or planning fails, the underlying engine state, warm-start
    /// cache, and step counter are restored to their pre-call values.
    pub fn plan_from_state_with_scorer<S: BranchScorer>(
        &mut self,
        state: &RolloutState,
        scorer: &mut S,
    ) -> Result<PlanResult> {
        let prev_engine = self.engine.fork_state();
        let res = (|| -> Result<PlanResult> {
            self.engine.reset_from_rollout_state(state)?;
            let root_state = self.engine.fork_state();
            self.plan_from_batched_root(&root_state, Some(scorer))
        })();
        if res.is_err() {
            let _ = self.engine.restore_state(prev_engine);
        }
        res
    }

    /// Plan directly from recent RGB context [`Image`]s (oldest to newest, no prior action history).
    ///
    /// Unlike [`Self::plan_from_state`], frame-based planning initializes recurrent spatial memory
    /// to zero for stateful models. Transactional on error.
    pub fn plan_from_context_frames(&mut self, frames: &[Image]) -> Result<PlanResult> {
        self.plan_from_context_frames_with_actions(frames, &[])
    }

    /// Plan directly from recent RGB context [`Image`]s and chronological `context_actions`
    /// transitioning between consecutive context frames (initializing recurrent spatial memory to
    /// zero for stateful models). Transactional on error.
    pub fn plan_from_context_frames_with_actions(
        &mut self,
        frames: &[Image],
        context_actions: &[Action],
    ) -> Result<PlanResult> {
        let prev_engine = self.engine.fork_state();
        let res = (|| -> Result<PlanResult> {
            let step_idx = self.effective_plan_step();
            let rollout_seed = mix_seed(&[self.config.seed, step_idx, 0x504C_414E]);
            self.engine.reset_broadcast(frames, context_actions, Some(rollout_seed))?;
            let root_state = self.engine.fork_state();
            self.plan_from_batched_root(&root_state, None)
        })();
        if res.is_err() {
            let _ = self.engine.restore_state(prev_engine);
        }
        res
    }

    /// Plan from recent RGB context [`Image`]s and `context_actions` with a custom [`BranchScorer`]
    /// (initializing recurrent spatial memory to zero for stateful models). Transactional on error.
    pub fn plan_from_context_frames_with_scorer<S: BranchScorer>(
        &mut self,
        frames: &[Image],
        context_actions: &[Action],
        scorer: &mut S,
    ) -> Result<PlanResult> {
        let prev_engine = self.engine.fork_state();
        let res = (|| -> Result<PlanResult> {
            let step_idx = self.effective_plan_step();
            let rollout_seed = mix_seed(&[self.config.seed, step_idx, 0x504C_414E]);
            self.engine.reset_broadcast(frames, context_actions, Some(rollout_seed))?;
            let root_state = self.engine.fork_state();
            self.plan_from_batched_root(&root_state, Some(scorer))
        })();
        if res.is_err() {
            let _ = self.engine.restore_state(prev_engine);
        }
        res
    }

    fn effective_plan_step(&self) -> u64 {
        if self.config.warm_start && self.warm_start_pending_shift {
            self.plan_step.wrapping_add(1)
        } else {
            self.plan_step
        }
    }

    fn plan_from_batched_root<'a>(
        &mut self,
        root_state: &BatchedRolloutState,
        scorer: Option<&mut (dyn BranchScorer + 'a)>,
    ) -> Result<PlanResult> {
        if let Some(ref s) = scorer {
            let model = self.engine.model();
            let mcfg = model.config();
            s.validate_for_rollout(mcfg.latent_channels, mcfg.context_len, model.device(), &self.config)?;
        }
        let will_shift = self.config.warm_start && self.warm_start_pending_shift;
        let effective_step = self.effective_plan_step();
        let shifted_ws = if self.config.warm_start {
            self.warm_start.clone().map(|mut ws| {
                if will_shift {
                    ws.shift(&self.action_space);
                }
                ws
            })
        } else {
            None
        };
        let mut rng = Rng::seed(mix_seed(&[self.config.seed, effective_step, 0x4D50_4352]));

        let (result, next_ws) = match self.config.kind {
            PlannerKind::Exhaustive => {
                let res =
                    plan_exhaustive(&mut self.engine, root_state, &self.action_space, &self.config, scorer)?;
                (res, None)
            }
            PlannerKind::BeamSearch => {
                let ws = match &shifted_ws {
                    Some(WarmStartState::Beam(b)) => Some(b),
                    _ => None,
                };
                let (res, new_ws) = plan_beam(
                    &mut self.engine,
                    root_state,
                    &self.action_space,
                    &self.config,
                    &mut rng,
                    ws,
                    scorer,
                )?;
                (res, Some(WarmStartState::Beam(new_ws)))
            }
            PlannerKind::Cem => {
                let ws = match &shifted_ws {
                    Some(WarmStartState::Cem(c)) => Some(c),
                    _ => None,
                };
                let (res, new_ws) = plan_cem(
                    &mut self.engine,
                    root_state,
                    &self.action_space,
                    &self.config,
                    &mut rng,
                    ws,
                    scorer,
                )?;
                (res, Some(WarmStartState::Cem(new_ws)))
            }
            PlannerKind::Mppi => {
                let ws = match &shifted_ws {
                    Some(WarmStartState::Mppi(m)) => Some(m),
                    _ => None,
                };
                let (res, new_ws) = plan_mppi(
                    &mut self.engine,
                    root_state,
                    &self.action_space,
                    &self.config,
                    &mut rng,
                    ws,
                    scorer,
                )?;
                (res, Some(WarmStartState::Mppi(new_ws)))
            }
        };

        self.plan_step = effective_step;
        if self.config.warm_start {
            self.warm_start = next_ws;
            self.warm_start_pending_shift = self.warm_start.is_some();
        } else {
            self.warm_start = None;
            self.warm_start_pending_shift = false;
        }
        Ok(result)
    }
}

pub(crate) fn validate_action_space_matches_model(
    space: &ActionSpace,
    model_action: &WorldActionConfig,
) -> Result<()> {
    match (space, model_action) {
        (ActionSpace::Discrete { names }, WorldActionConfig::Discrete { num_actions })
            if names.len() == *num_actions =>
        {
            Ok(())
        }
        (ActionSpace::Continuous { dim, .. }, WorldActionConfig::Continuous { dim: model_dim })
            if *dim == *model_dim =>
        {
            Ok(())
        }
        _ => Err(WorldError::Invalid(format!(
            "WorldPlanner: ActionSpace {space:?} does not match model WorldActionConfig {model_action:?}"
        ))),
    }
}

pub(crate) fn checked_pow_usize(base: usize, exp: usize) -> Option<usize> {
    let mut acc = 1usize;
    for _ in 0..exp {
        acc = acc.checked_mul(base)?;
    }
    Some(acc)
}

#[inline]
pub(crate) fn midpoint_f32(lo: f32, hi: f32) -> f32 {
    (((f64::from(lo) + f64::from(hi)) * 0.5) as f32).clamp(lo, hi)
}

pub(crate) fn midpoint_action(action_space: &ActionSpace) -> Action {
    match action_space {
        ActionSpace::Discrete { .. } => Action::Discrete(0),
        ActionSpace::Continuous { dim, low, high, .. } => {
            Action::Continuous((0..*dim).map(|d| midpoint_f32(low[d], high[d])).collect())
        }
    }
}

pub(crate) fn sample_continuous_perturbation(
    center: &[f32],
    std: f32,
    low: &[f32],
    high: &[f32],
    rng: &mut Rng,
) -> Action {
    let vals = (0..center.len()).map(|d| (center[d] + std * rng.normal()).clamp(low[d], high[d])).collect();
    Action::Continuous(vals)
}

pub(crate) fn sample_categorical(probs: &[f32], rng: &mut Rng) -> usize {
    let mut total = 0.0f64;
    let mut last_positive = 0usize;
    for (i, &p) in probs.iter().enumerate() {
        let v = f64::from(p.max(0.0));
        if v > 0.0 {
            total += v;
            last_positive = i;
        }
    }
    if total <= 0.0 || !total.is_finite() {
        return probs.len().saturating_sub(1);
    }
    let target = rng.next_f64() * total;
    let mut cdf = 0.0f64;
    for (i, &p) in probs.iter().enumerate() {
        let v = f64::from(p.max(0.0));
        if v > 0.0 {
            cdf += v;
            if target < cdf {
                return i;
            }
        }
    }
    last_positive
}
