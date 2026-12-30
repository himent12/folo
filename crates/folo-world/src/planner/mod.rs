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

use folo_core::{Tensor, no_grad, rng::Rng};
use folo_data::{
    Image, mix_seed,
    world::{Action, ActionSpace},
};
use serde::{Deserialize, Serialize};

use crate::batched_rollout::{BatchedNoiseMode, BatchedRolloutEngine, BatchedRolloutState};
use crate::config::WorldActionConfig;
use crate::error::{
    Result, WorldError, check_finite_nonneg_f32, check_finite_pos_f32, check_half_open_f32, check_pos_usize,
};
use crate::model::WorldModel;
use crate::rollout::RolloutState;
use crate::sampler::SampleConfig;

use self::beam::plan_beam;
use self::cem::plan_sampling;
use self::exhaustive::plan_exhaustive;

pub use self::scoring::{BranchScoreContext, BranchScorer, StepScore, TrajectoryAccumulator};
pub use self::value_bootstrap::ValueBootstrappedScorer;
#[doc(hidden)]
pub use self::{
    beam::{
        Beam, BeamWarmStart, branch_factor, expand_beam_actions, expand_for_beam, insert_chunked_beam,
        prepare_in_place_step, prune_in_place_beams, sorted_indices_desc,
    },
    cem::{DistState, DistWarmStart, SamplingResult, SamplingSearch, finalize_plan_result},
    exhaustive::{best_branch, child_lanes, exhaustive_sequences},
    scoring::{chunk_root_state, decode_done_logits_f64, decode_symlog_rewards, pad_actions_to_batch},
};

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

    /// Set the continuous exploration standard deviation bounds `(init_std, min_std)`.
    pub fn with_std(mut self, init_std: f32, min_std: f32) -> Self {
        (self.init_std, self.min_std) = (init_std, min_std);
        self
    }

    /// Validate and size a rollout batch for either the World or Omni engine.
    #[doc(hidden)]
    pub fn recommended_batch_size(&self, action_space: &ActionSpace) -> Result<usize> {
        self.validate(action_space)?;
        let batch = match self.kind {
            PlannerKind::Exhaustive => {
                let a = action_space.size();
                let total = checked_pow_usize(a, self.horizon).unwrap_or(self.max_branches);
                total.clamp(1, 64)
            }
            PlannerKind::BeamSearch => {
                let k = branch_factor(action_space, self);
                self.beam_width.saturating_mul(k).clamp(1, 256)
            }
            PlannerKind::Cem | PlannerKind::Mppi => self.num_samples.max(1),
        };
        Ok(batch)
    }

    /// Strictly validate every hyperparameter against `action_space`.
    pub fn validate(&self, action_space: &ActionSpace) -> Result<()> {
        action_space.validate()?;
        for (val, name) in [
            (self.horizon, "PlannerConfig: horizon"),
            (self.action_repeat, "PlannerConfig: action_repeat"),
            (self.max_branches, "PlannerConfig: max_branches"),
            (self.beam_width, "PlannerConfig: beam_width"),
            (self.continuous_branch_factor, "PlannerConfig: continuous_branch_factor"),
            (self.num_samples, "PlannerConfig: num_samples"),
            (self.num_elites, "PlannerConfig: num_elites"),
            (self.iterations, "PlannerConfig: iterations"),
        ] {
            check_pos_usize(val, name)?;
        }
        invalid_if!(
            self.horizon.checked_mul(self.action_repeat).is_none(),
            "PlannerConfig: horizon ({}) * action_repeat ({}) overflows usize",
            self.horizon,
            self.action_repeat
        );
        check_half_open_f32(self.discount, 1.0, "PlannerConfig: discount")?;
        check_finite_nonneg_f32(self.terminal_penalty, "PlannerConfig: terminal_penalty")?;
        check_finite_pos_f32(self.init_std, "PlannerConfig: init_std")?;
        check_half_open_f32(self.min_std, self.init_std, "PlannerConfig: min_std")?;
        invalid_if!(
            !self.momentum.is_finite() || !(0.0..1.0).contains(&self.momentum),
            "PlannerConfig: momentum must be finite and in [0.0, 1.0), got {}",
            self.momentum
        );
        check_finite_pos_f32(self.temperature, "PlannerConfig: temperature")?;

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
                    invalid_if!(
                        total > self.max_branches,
                        "PlannerConfig: Exhaustive {}^{} = {total} exceeds max_branches ({})",
                        names.len(),
                        self.horizon,
                        self.max_branches
                    );
                }
                ActionSpace::Continuous { .. } => {
                    return Err(WorldError::Invalid(
                        "PlannerConfig: Exhaustive planner requires ActionSpace::Discrete".into(),
                    ));
                }
            },
            PlannerKind::BeamSearch => {
                let k = branch_factor(action_space, self);
                invalid_if!(
                    self.beam_width.checked_mul(k).is_none(),
                    "PlannerConfig: beam_width ({}) * branch_factor ({k}) overflows usize",
                    self.beam_width
                );
            }
            PlannerKind::Cem => {
                invalid_if!(
                    self.num_elites > self.num_samples,
                    "PlannerConfig: num_elites ({}) must be <= num_samples ({})",
                    self.num_elites,
                    self.num_samples
                );
            }
            PlannerKind::Mppi => {}
        }

        Ok(())
    }
}

impl_with_setters!(PlannerConfig {
    /// Set the discount factor `gamma` in `(0.0, 1.0]`.
    with_discount(discount: f32) => discount,
    /// Set the non-negative terminal penalty subtracted on predicted terminations.
    with_terminal_penalty(penalty: f32) => terminal_penalty,
    /// Enable or disable survival-probability weighting across future steps.
    with_survival_weighting(on: bool) => survival_weighting,
    /// Enable or disable receding-horizon warm-start shifting between planning calls.
    with_warm_start(on: bool) => warm_start,
    /// Set the deterministic planner seed.
    with_seed(seed: u64) => seed,
    /// Set the number of consecutive transitions per planned macro-action (`>= 1`).
    with_action_repeat(action_repeat: usize) => action_repeat,
    /// Set the batched noise sharing mode (`Shared` CRN vs `Independent`).
    with_noise_mode(noise_mode: BatchedNoiseMode) => noise_mode,
    /// Set the CEM momentum factor in `[0.0, 1.0)`.
    with_momentum(momentum: f32) => momentum,
    /// Set the number of optimization iterations (CEM / iterative MPPI).
    with_iterations(iterations: usize) => iterations,
    /// Set the continuous candidate branch factor per beam for [`PlannerKind::BeamSearch`].
    with_continuous_branch_factor(factor: usize) => continuous_branch_factor,
    /// Set the maximum allowed `A^H` branch count for [`PlannerKind::Exhaustive`].
    with_max_branches(max_branches: usize) => max_branches,
});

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
    /// Imagined single-branch transitions of all evaluated trajectories. Exhaustive search imagines a prefix
    /// that several of them share once, so it can execute fewer.
    pub imagined_steps: usize,
}

/// Persisted warm-start payload carried across receding-horizon planning calls.
#[doc(hidden)]
#[derive(Debug, Clone)]
pub enum WarmStartState {
    /// Nominal action sequence for beam search.
    Beam(BeamWarmStart),
    /// Action-distribution parameters for CEM / MPPI sampling planners.
    Dist(DistWarmStart),
}

impl WarmStartState {
    /// Shift the stored warm-start sequence forward by one macro-step.
    pub fn shift(&mut self, action_space: &ActionSpace) {
        match self {
            Self::Beam(b) => b.shift(action_space),
            Self::Dist(d) => d.shift(action_space),
        }
    }

    /// Return the nominal action sequence represented by this warm-start state.
    pub fn nominal_sequence(&self) -> Vec<Action> {
        match self {
            Self::Beam(b) => b.nominal.clone(),
            Self::Dist(d) => d.nominal_sequence(),
        }
    }
}

/// Shared receding-horizon warm-start & step counter state for [`WorldPlanner`] and async WebGPU planners.
#[doc(hidden)]
#[derive(Debug, Clone, Default)]
pub struct WarmStartTracker {
    state: Option<WarmStartState>,
    pending_shift: bool,
    plan_step: u64,
}

impl WarmStartTracker {
    /// Clear warm-start state and reset the planning step counter to zero.
    pub fn reset(&mut self) {
        self.state = None;
        self.pending_shift = false;
        self.plan_step = 0;
    }

    /// Advance the warm-start state by one executed step and increment the step counter.
    pub fn advance(&mut self, action_space: &ActionSpace) {
        if let Some(ref mut ws) = self.state {
            ws.shift(action_space);
        }
        self.pending_shift = false;
        self.plan_step = self.plan_step.wrapping_add(1);
    }

    /// Return the current warm-start nominal action sequence, if initialized.
    pub fn nominal_sequence(&self) -> Option<Vec<Action>> {
        self.state.as_ref().map(WarmStartState::nominal_sequence)
    }

    /// Return the step counter that will be used for the next planning call.
    pub fn effective_step(&self, warm_start: bool) -> u64 {
        if warm_start && self.pending_shift { self.plan_step.wrapping_add(1) } else { self.plan_step }
    }

    /// Whether switching from `old` to `new` planner config invalidates cached warm-start state.
    pub fn should_reset(old: &PlannerConfig, new: &PlannerConfig, include_seed: bool) -> bool {
        new.kind != old.kind
            || new.horizon != old.horizon
            || new.action_repeat != old.action_repeat
            || (include_seed && new.seed != old.seed)
            || !new.warm_start
    }

    /// Prepare `(effective_step, shifted_warm_start, rng)` for a planning call without mutating self.
    pub fn prepare(
        &self,
        config: &PlannerConfig,
        action_space: &ActionSpace,
    ) -> (u64, Option<WarmStartState>, Rng) {
        let will_shift = config.warm_start && self.pending_shift;
        let effective_step = self.effective_step(config.warm_start);
        let shifted = config
            .warm_start
            .then(|| {
                self.state.clone().map(|mut ws| {
                    if will_shift {
                        ws.shift(action_space);
                    }
                    ws
                })
            })
            .flatten();
        let rng = Rng::seed(mix_seed(&[config.seed, effective_step, 0x4D50_4352]));
        (effective_step, shifted, rng)
    }

    /// Commit the completed planning step and resulting warm-start state.
    pub fn commit(&mut self, config: &PlannerConfig, effective_step: u64, next: Option<WarmStartState>) {
        self.plan_step = effective_step;
        self.state = if config.warm_start { next } else { None };
        self.pending_shift = self.state.is_some();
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
    ws: WarmStartTracker,
}

impl<W: WorldModel> WorldPlanner<W> {
    /// Compute the recommended [`BatchedRolloutEngine`] batch size for `(config, action_space)`.
    ///
    /// - `Exhaustive`: `min(A^H, 64)` (larger trees are chunked automatically).
    /// - `BeamSearch`: `beam_width * branch_factor` (capped at `256`, keeping the zero-extract
    ///   `select_branches` GPU path active for standard beam widths).
    /// - `Cem` / `Mppi`: `num_samples`.
    pub fn recommended_batch_size(config: &PlannerConfig, action_space: &ActionSpace) -> Result<usize> {
        config.recommended_batch_size(action_space)
    }

    /// Construct a [`WorldPlanner`] owning a freshly sized [`BatchedRolloutEngine`].
    pub fn new(
        model: W,
        sample_cfg: SampleConfig,
        action_space: ActionSpace,
        config: PlannerConfig,
    ) -> Result<Self> {
        let batch_size = Self::recommended_batch_size(&config, &action_space)?;
        validate_action_space_matches_model(&action_space, &model.config().action)?;
        let engine = BatchedRolloutEngine::new(model, sample_cfg, batch_size, config.seed)?;
        Self::from_engine(engine, action_space, config)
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
        Ok(Self { engine, action_space, config, ws: WarmStartTracker::default() })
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
        let reset_ws = WarmStartTracker::should_reset(&self.config, &config, false);
        self.engine.set_noise_mode(config.noise_mode);
        self.config = config;
        if reset_ws {
            self.ws.reset();
        }
        Ok(())
    }

    /// Action space planned over.
    pub fn action_space(&self) -> &ActionSpace {
        &self.action_space
    }

    /// Clear any cached receding-horizon warm-start distribution and reset the internal step counter.
    pub fn reset_warm_start(&mut self) {
        self.ws.reset();
    }

    /// Explicitly shift the cached warm-start plan forward by one macro-step (`step t <- step t+1`,
    /// re-initialising step `H - 1` to the uninformed prior) and advance the planner's step counter.
    ///
    /// Consecutive `plan_from_*` calls also shift automatically when `PlannerConfig::warm_start` is
    /// `true`, without double-shifting if `advance_warm_start()` was already called explicitly.
    pub fn advance_warm_start(&mut self) {
        self.ws.advance(&self.action_space);
    }

    /// Inspect the current warm-start nominal action sequence, if any.
    pub fn warm_start_sequence(&self) -> Option<Vec<Action>> {
        self.ws.nominal_sequence()
    }

    /// Plan from a single-stream [`RolloutState`] (carrying forward its context frames, action
    /// history, optional recurrent spatial memory, and Philox RNG stream with zero pixel
    /// re-encoding). Transactional on error.
    pub fn plan_from_state(&mut self, state: &RolloutState) -> Result<PlanResult> {
        self.plan_after_reset(|this| this.engine.reset_from_rollout_state(state), None)
    }

    /// Plan from a single-stream [`RolloutState`] using a custom [`BranchScorer`] callback/closure.
    /// Transactional on error.
    pub fn plan_from_state_with_scorer<S: BranchScorer>(
        &mut self,
        state: &RolloutState,
        scorer: &mut S,
    ) -> Result<PlanResult> {
        self.plan_after_reset(|this| this.engine.reset_from_rollout_state(state), Some(scorer))
    }

    /// Plan directly from recent RGB context [`Image`]s (oldest to newest, no prior action history).
    /// Transactional on error.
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
        self.plan_after_reset(|this| this.reset_frames_seeded(frames, context_actions), None)
    }

    /// Plan from recent RGB context [`Image`]s and `context_actions` with a custom [`BranchScorer`]
    /// (initializing recurrent spatial memory to zero for stateful models). Transactional on error.
    pub fn plan_from_context_frames_with_scorer<S: BranchScorer>(
        &mut self,
        frames: &[Image],
        context_actions: &[Action],
        scorer: &mut S,
    ) -> Result<PlanResult> {
        self.plan_after_reset(|this| this.reset_frames_seeded(frames, context_actions), Some(scorer))
    }

    fn reset_frames_seeded(&mut self, frames: &[Image], context_actions: &[Action]) -> Result<()> {
        let rollout_seed =
            mix_seed(&[self.config.seed, self.ws.effective_step(self.config.warm_start), 0x504C_414E]);
        self.engine.reset_broadcast(frames, context_actions, Some(rollout_seed))
    }

    fn plan_after_reset<'a>(
        &mut self,
        reset: impl FnOnce(&mut Self) -> Result<()>,
        scorer: Option<&mut (dyn BranchScorer + 'a)>,
    ) -> Result<PlanResult> {
        let prev_engine = snapshot_state(&self.engine)?;
        let res = (|| {
            reset(self)?;
            let root_state = snapshot_state(&self.engine)?;
            self.plan_from_batched_root(&root_state, scorer)
        })();
        if res.is_err() {
            let _ = self.engine.restore_state(prev_engine);
        }
        res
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
        let (effective_step, shifted_ws, mut rng) = self.ws.prepare(&self.config, &self.action_space);

        let (result, next_ws) = match self.config.kind {
            PlannerKind::Exhaustive => (
                plan_exhaustive(&mut self.engine, root_state, &self.action_space, &self.config, scorer)?,
                None,
            ),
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
            PlannerKind::Cem | PlannerKind::Mppi => {
                let ws = match &shifted_ws {
                    Some(WarmStartState::Dist(d)) => Some(d),
                    _ => None,
                };
                let (res, new_ws) = plan_sampling(
                    &mut self.engine,
                    root_state,
                    &self.action_space,
                    &self.config,
                    &mut rng,
                    ws,
                    scorer,
                )?;
                (res, Some(WarmStartState::Dist(new_ws)))
            }
        };

        self.ws.commit(&self.config, effective_step, next_ws);
        Ok(result)
    }
}

/// Engine state to return to after other branches have run. See [`own_memory`].
fn snapshot_state<W: WorldModel>(engine: &BatchedRolloutEngine<W>) -> Result<BatchedRolloutState> {
    let mut state = engine.fork_state();
    own_memory(&mut state.memory)?;
    Ok(state)
}

/// Copy the memory of a saved state. It is the model's own output tensor, and a model may write its next
/// output into the same buffer. The engine computes the rest of the state itself.
fn own_memory(memory: &mut Option<Tensor>) -> Result<()> {
    if let Some(memory) = memory {
        let _ng = no_grad();
        let copy = Tensor::zeros_like(memory)?;
        copy.copy_from(memory)?;
        *memory = copy;
    }
    Ok(())
}

pub(crate) fn validate_action_space_matches_model(
    space: &ActionSpace,
    model_action: &WorldActionConfig,
) -> Result<()> {
    let space_cfg = WorldActionConfig::from_action_space(space)?;
    invalid_if!(
        space_cfg != *model_action,
        "WorldPlanner: ActionSpace {space:?} does not match model WorldActionConfig {model_action:?}"
    );
    Ok(())
}

pub(crate) fn checked_pow_usize(base: usize, exp: usize) -> Option<usize> {
    (0..exp).try_fold(1usize, |acc, _| acc.checked_mul(base))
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
