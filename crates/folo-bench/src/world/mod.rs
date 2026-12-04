//! Deterministic 4-axis World Model Benchmark Suite.
//!
//! Evaluates any world-model contestant ([`WorldEntry`]) across FOLO's built-in IEEE-exact synthetic
//! environments (`arena`, `breakout`, `drive`) along four complementary axes:
//!
//! 1. **Horizon Decay & Motion Fidelity** ([`HorizonMetrics`], [`HorizonStepMetrics`]): per-step PSNR
//!    (finite-capped at [`MAX_PSNR_DB`]), SSIM, L1, MSE, temporal motion delta L1 & error, and gain over
//!    copying the last context frame, with summary anchors at `h = 1, 4, 8, 16, 32`.
//! 2. **Counterfactual Action Sensitivity** ([`CounterfactualMetrics`]): paired contrasting action rollouts
//!    from exact `Environment::clone_box()` branch points measuring `acs_accuracy`, `acs_divergence`,
//!    `gt_divergence`, and `divergence_ratio`.
//! 3. **Entity Tracking & Object Permanence** ([`EntityTrackingMetrics`]): colour-signature centroid error and
//!    presence precision/recall/F1 via [`folo_data::world::track_entities_by_color`].
//! 4. **Reward & Done Calibration** ([`RewardDoneMetrics`]): optional MAE, RMSE, non-zero reward sign accuracy,
//!    and terminal (`done`) precision/recall/F1 when the entry emits reward and/or done predictions.
//!
//! Pure in-memory library: zero file IO, zero platform `libm` calls, bit-identical outputs and fingerprints
//! across Linux/Windows, debug/release builds, and rayon thread counts.

pub mod config;
pub mod eval;
pub mod report;

use folo_data::world::{Action, ActionSpace, DoneFlag, EnvConfig, Environment, create_env};
use folo_data::{Image, Rng};

pub use config::{
    DEFAULT_ENTITY_COLOR_TOL, MAX_BENCH_FRAME_BYTES, MAX_WORLD_RESOLUTION, MIN_WORLD_RESOLUTION,
    WorldBenchConfig,
};
pub use eval::{evaluate_world_entry, evaluate_world_suite};
pub use report::{
    CounterfactualMetrics, EntityTrackingMetrics, HORIZON_ANCHORS, HorizonMetrics, HorizonStepMetrics,
    RewardDoneMetrics, WorldBenchReport, WorldBenchSummary, WorldEnvReport,
};

/// Engine version of the 4-axis world-model benchmark suite (independent from detection [`crate::ENGINE_VERSION`]).
///
/// Included in [`WorldBenchReport::engine_version`] and [`WorldBenchReport::fingerprint`]. Bump whenever
/// environment rollouts, counterfactual probes, or metric definitions change intentionally.
pub const WORLD_BENCH_ENGINE_VERSION: u32 = 1;

/// Finite upper cap (in dB) for exact-match or ultra-low-MSE PSNR so reports never emit `Infinity` or `NaN`.
pub const MAX_PSNR_DB: f64 = 100.0;

/// Errors returned by the world-model benchmark suite.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WorldBenchError {
    /// Invalid [`WorldBenchConfig`] parameter.
    Config(String),
    /// Ground-truth environment creation or metric error.
    Env(String),
    /// Contestant ([`WorldEntry`]) failed or produced an invalid frame / non-finite reward.
    Entry(String),
}

impl std::fmt::Display for WorldBenchError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            WorldBenchError::Config(msg) => write!(f, "invalid world benchmark config: {msg}"),
            WorldBenchError::Env(msg) => write!(f, "world benchmark environment error: {msg}"),
            WorldBenchError::Entry(msg) => write!(f, "world benchmark entry error: {msg}"),
        }
    }
}

impl std::error::Error for WorldBenchError {}

/// Convenience result alias for `folo_bench::world`.
pub type Result<T> = std::result::Result<T, WorldBenchError>;

/// Single-step prediction returned by [`WorldEntry::step`].
#[derive(Clone, Debug, PartialEq)]
pub struct WorldStepPrediction {
    /// Predicted next RGB frame (must match the environment resolution).
    pub frame: Image,
    /// Optional predicted scalar reward for this transition.
    pub reward: Option<f32>,
    /// Optional predicted termination flag for this transition.
    pub done: Option<DoneFlag>,
}

/// Ground-truth rollout prefix passed to [`WorldEntry::reset`] at the start of an episode rollout or
/// counterfactual branch.
#[derive(Clone, Debug)]
pub struct WorldRolloutContext {
    /// Canonical environment name (`"arena"`, `"breakout"`, or `"drive"`).
    pub env_name: String,
    /// Environment configuration used to build the ground-truth trajectory.
    pub env_config: EnvConfig,
    /// Action space accepted by the environment.
    pub action_space: ActionSpace,
    /// Deterministic seed passed to `Environment::reset` for this episode.
    pub episode_seed: u64,
    /// Complete sequence of actions taken from episode reset (`step = 0`) up to this rollout/branch point.
    pub prefix_actions: Vec<Action>,
    /// Chronological context frames ending at the rollout start (`len == context_len`).
    pub context_frames: Vec<Image>,
    /// Actions transitioning between consecutive `context_frames` (`len == context_len - 1`).
    pub context_actions: Vec<Action>,
}

/// Contestant evaluated by [`evaluate_world_entry`] and [`evaluate_world_suite`].
pub trait WorldEntry {
    /// Display name recorded in [`WorldBenchReport::entry_name`].
    fn name(&self) -> &str;

    /// Resets the entry to predict forward from the end of `ctx.context_frames`.
    fn reset(&mut self, ctx: &WorldRolloutContext) -> Result<()>;

    /// Predicts the next frame (and optional reward / done flag) after applying `action`.
    fn step(&mut self, action: &Action) -> Result<WorldStepPrediction>;

    /// Optional cheap state clone for counterfactual branching from the current state.
    ///
    /// Returning `Some` avoids a second [`reset`](Self::reset) when running paired counterfactual branches.
    /// Returning `None` (the default) tells the harness to call [`reset`](Self::reset) again from the
    /// recorded [`WorldRolloutContext`] before running the second branch.
    fn fork(&self) -> Option<Box<dyn WorldEntry>> {
        None
    }
}

/// Built-in reference entry backed by the exact ground-truth simulator.
///
/// Replays `(episode_seed, prefix_actions)` on [`WorldEntry::reset`] and steps the simulator directly on
/// [`WorldEntry::step`], serving as the upper-bound sanity oracle (PSNR = `MAX_PSNR_DB`, SSIM = `1.0`,
/// L1 = `0.0`, ACS accuracy = `Some(1.0)` on eligible pairs, entity error = `Some(0.0)`, reward MAE =
/// `Some(0.0)`, and `done_f1 = Some(1.0)` whenever natural terminations occur).
pub struct OracleEnvEntry {
    name: String,
    env: Option<Box<dyn Environment>>,
}

impl Default for OracleEnvEntry {
    fn default() -> Self {
        Self::new()
    }
}

impl OracleEnvEntry {
    /// Creates an oracle entry named `"oracle"`.
    pub fn new() -> Self {
        Self { name: "oracle".into(), env: None }
    }

    /// Creates an oracle entry with a custom display name.
    pub fn named(name: impl Into<String>) -> Self {
        Self { name: name.into(), env: None }
    }
}

impl WorldEntry for OracleEnvEntry {
    fn name(&self) -> &str {
        &self.name
    }

    fn reset(&mut self, ctx: &WorldRolloutContext) -> Result<()> {
        let mut env = create_env(&ctx.env_name, ctx.env_config.clone())
            .map_err(|e| WorldBenchError::Env(e.to_string()))?;
        env.reset(ctx.episode_seed);
        for action in &ctx.prefix_actions {
            env.step(action);
        }
        self.env = Some(env);
        Ok(())
    }

    fn step(&mut self, action: &Action) -> Result<WorldStepPrediction> {
        let env = self
            .env
            .as_mut()
            .ok_or_else(|| WorldBenchError::Entry("OracleEnvEntry::step called before reset".into()))?;
        let out = env.step(action);
        Ok(WorldStepPrediction { frame: out.frame, reward: Some(out.reward), done: Some(out.done) })
    }

    fn fork(&self) -> Option<Box<dyn WorldEntry>> {
        self.env.as_ref().map(|env| {
            Box::new(Self { name: self.name.clone(), env: Some(env.clone_box()) }) as Box<dyn WorldEntry>
        })
    }
}

/// Naive copy-last-frame baseline entry.
///
/// Always repeats the final context frame verbatim, emits `reward = Some(0.0)`, and emits
/// `done = Some(DoneFlag::Running)`. Guarantees `copy_last_delta_psnr == 0.0`, `acs_divergence == 0.0`,
/// and `acs_accuracy == Some(0.0)` on eligible pairs.
#[derive(Clone, Debug)]
pub struct CopyLastEntry {
    name: String,
    last_frame: Option<Image>,
}

impl Default for CopyLastEntry {
    fn default() -> Self {
        Self::new()
    }
}

impl CopyLastEntry {
    /// Creates a copy-last baseline entry named `"copy-last"`.
    pub fn new() -> Self {
        Self { name: "copy-last".into(), last_frame: None }
    }

    /// Creates a copy-last baseline entry with a custom display name.
    pub fn named(name: impl Into<String>) -> Self {
        Self { name: name.into(), last_frame: None }
    }
}

impl WorldEntry for CopyLastEntry {
    fn name(&self) -> &str {
        &self.name
    }

    fn reset(&mut self, ctx: &WorldRolloutContext) -> Result<()> {
        let frame = ctx.context_frames.last().cloned().ok_or_else(|| {
            WorldBenchError::Entry("CopyLastEntry::reset received empty context_frames".into())
        })?;
        self.last_frame = Some(frame);
        Ok(())
    }

    fn step(&mut self, _action: &Action) -> Result<WorldStepPrediction> {
        let frame = self
            .last_frame
            .clone()
            .ok_or_else(|| WorldBenchError::Entry("CopyLastEntry::step called before reset".into()))?;
        Ok(WorldStepPrediction { frame, reward: Some(0.0), done: Some(DoneFlag::Running) })
    }

    fn fork(&self) -> Option<Box<dyn WorldEntry>> {
        Some(Box::new(self.clone()))
    }
}

/// Diagnostic baseline that simulates real physics but ignores incoming actions (always applies the action
/// space's default no-op action).
///
/// Useful for verifying that Axis 2 (`acs_accuracy == Some(0.0)` on eligible pairs, `acs_divergence == 0.0`)
/// catches action-blind video generators even when their single-frame visual quality is sharp.
pub struct ConstantActionEntry {
    name: String,
    env: Option<Box<dyn Environment>>,
    fixed_action: Option<Action>,
}

impl Default for ConstantActionEntry {
    fn default() -> Self {
        Self::new()
    }
}

impl ConstantActionEntry {
    /// Creates a constant-action baseline named `"constant-action"`.
    pub fn new() -> Self {
        Self { name: "constant-action".into(), env: None, fixed_action: None }
    }
}

impl WorldEntry for ConstantActionEntry {
    fn name(&self) -> &str {
        &self.name
    }

    fn reset(&mut self, ctx: &WorldRolloutContext) -> Result<()> {
        let mut env = create_env(&ctx.env_name, ctx.env_config.clone())
            .map_err(|e| WorldBenchError::Env(e.to_string()))?;
        env.reset(ctx.episode_seed);
        for action in &ctx.prefix_actions {
            env.step(action);
        }
        self.fixed_action = Some(ctx.action_space.default_action());
        self.env = Some(env);
        Ok(())
    }

    fn step(&mut self, _action: &Action) -> Result<WorldStepPrediction> {
        let env = self
            .env
            .as_mut()
            .ok_or_else(|| WorldBenchError::Entry("ConstantActionEntry::step called before reset".into()))?;
        let fixed = self
            .fixed_action
            .as_ref()
            .ok_or_else(|| WorldBenchError::Entry("ConstantActionEntry::step missing fixed action".into()))?;
        let out = env.step(fixed);
        Ok(WorldStepPrediction { frame: out.frame, reward: Some(out.reward), done: Some(out.done) })
    }

    fn fork(&self) -> Option<Box<dyn WorldEntry>> {
        self.env.as_ref().map(|env| {
            Box::new(Self {
                name: self.name.clone(),
                env: Some(env.clone_box()),
                fixed_action: self.fixed_action.clone(),
            }) as Box<dyn WorldEntry>
        })
    }
}

/// Configurable perturbed oracle entry that adds deterministic integer RGB noise `[-pixel_noise, +pixel_noise]`
/// to each oracle frame (and optionally suppresses reward/done outputs).
///
/// Zero `libm` calls: uses [`folo_data::Rng`] derived from `(seed, episode_seed, prefix_len)`.
pub struct NoisyOracleEntry {
    name: String,
    seed: u64,
    pixel_noise: u8,
    emit_reward: bool,
    emit_done: bool,
    env: Option<Box<dyn Environment>>,
    rng: Rng,
}

impl NoisyOracleEntry {
    /// Creates a perturbed oracle entry with symmetric integer RGB noise in `[-pixel_noise, +pixel_noise]`.
    pub fn new(seed: u64, pixel_noise: u8) -> Self {
        Self {
            name: format!("noisy-oracle-{pixel_noise}"),
            seed,
            pixel_noise,
            emit_reward: true,
            emit_done: true,
            env: None,
            rng: Rng::new(seed),
        }
    }

    /// Configures whether reward and done predictions are emitted (`false` tests optional Axis 4 omission).
    pub fn with_heads(mut self, emit_reward: bool, emit_done: bool) -> Self {
        self.emit_reward = emit_reward;
        self.emit_done = emit_done;
        self
    }
}

impl WorldEntry for NoisyOracleEntry {
    fn name(&self) -> &str {
        &self.name
    }

    fn reset(&mut self, ctx: &WorldRolloutContext) -> Result<()> {
        let mut env = create_env(&ctx.env_name, ctx.env_config.clone())
            .map_err(|e| WorldBenchError::Env(e.to_string()))?;
        env.reset(ctx.episode_seed);
        for action in &ctx.prefix_actions {
            env.step(action);
        }
        self.env = Some(env);
        self.rng = Rng::derive(&[self.seed, ctx.episode_seed, ctx.prefix_actions.len() as u64]);
        Ok(())
    }

    fn step(&mut self, action: &Action) -> Result<WorldStepPrediction> {
        let env = self
            .env
            .as_mut()
            .ok_or_else(|| WorldBenchError::Entry("NoisyOracleEntry::step called before reset".into()))?;
        let mut out = env.step(action);
        if self.pixel_noise > 0 {
            let amp = self.pixel_noise as i32;
            let span = (2 * amp + 1) as usize;
            for ch in &mut out.frame.data {
                let delta = self.rng.below(span) as i32 - amp;
                *ch = (*ch as i32 + delta).clamp(0, 255) as u8;
            }
        }
        Ok(WorldStepPrediction {
            frame: out.frame,
            reward: self.emit_reward.then_some(out.reward),
            done: self.emit_done.then_some(out.done),
        })
    }

    fn fork(&self) -> Option<Box<dyn WorldEntry>> {
        self.env.as_ref().map(|env| {
            Box::new(Self {
                name: self.name.clone(),
                seed: self.seed,
                pixel_noise: self.pixel_noise,
                emit_reward: self.emit_reward,
                emit_done: self.emit_done,
                env: Some(env.clone_box()),
                rng: self.rng.clone(),
            }) as Box<dyn WorldEntry>
        })
    }
}

/// Adapter that disables [`WorldEntry::fork`] on any wrapped entry (`fork()` always returns `None`),
/// forcing the counterfactual harness onto its reset-from-context fallback path.
pub struct NoForkEntry<E>(pub E);

impl<E: WorldEntry> WorldEntry for NoForkEntry<E> {
    fn name(&self) -> &str {
        self.0.name()
    }

    fn reset(&mut self, ctx: &WorldRolloutContext) -> Result<()> {
        self.0.reset(ctx)
    }

    fn step(&mut self, action: &Action) -> Result<WorldStepPrediction> {
        self.0.step(action)
    }

    fn fork(&self) -> Option<Box<dyn WorldEntry>> {
        None
    }
}
