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
pub const MAX_PSNR_DB: f64 = folo_data::world::metrics::MAX_PSNR_DB;

crate::define_bench_error! {
    /// Errors returned by the world-model benchmark suite.
    pub enum WorldBenchError ("world") {
        Config => "Invalid [`WorldBenchConfig`] parameter.",
        Env => "Ground-truth environment creation or metric error.",
        Entry => "Contestant ([`WorldEntry`]) failed or produced an invalid frame / non-finite reward.",
    }
}

/// Convenience result alias for `folo_bench::world`.
pub type Result<T> = std::result::Result<T, WorldBenchError>;

crate::bench_structs! {
    /// Single-step prediction returned by [`WorldEntry::step`].
    @plain WorldStepPrediction {
        pub frame: Image => "Predicted next RGB frame (must match the environment resolution).",
        pub reward: Option<f32> => "Optional predicted scalar reward for this transition.", pub done: Option<DoneFlag> => "Optional predicted termination flag for this transition.",
    }
    /// Ground-truth rollout prefix passed to [`WorldEntry::reset`] at the start of an episode rollout or
    /// counterfactual branch.
    @plain_dbg WorldRolloutContext {
        pub env_name: String => "Canonical environment name (`\"arena\"`, `\"breakout\"`, or `\"drive\"`).", pub env_config: EnvConfig => "Environment configuration used to build the ground-truth trajectory.",
        pub action_space: ActionSpace => "Action space accepted by the environment.", pub episode_seed: u64 => "Deterministic seed passed to `Environment::reset` for this episode.",
        pub prefix_actions: Vec<Action> => "Complete sequence of actions taken from episode reset (`step = 0`) up to this rollout/branch point.",
        pub context_frames: Vec<Image> => "Chronological context frames ending at the rollout start (`len == context_len`).", pub context_actions: Vec<Action> => "Actions transitioning between consecutive `context_frames` (`len == context_len - 1`).",
    }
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

/// Creates an environment matching `ctx`, resets with `ctx.episode_seed`, and replays `ctx.prefix_actions`.
pub(crate) fn replay_env(ctx: &WorldRolloutContext) -> std::result::Result<Box<dyn Environment>, String> {
    let mut env = create_env(&ctx.env_name, ctx.env_config.clone()).map_err(|e| e.to_string())?;
    env.reset(ctx.episode_seed);
    for action in &ctx.prefix_actions {
        env.step(action);
    }
    Ok(env)
}

macro_rules! impl_sim_world_entry {
    ($ty:ident, reset: |$rs:ident, $ctx:ident| $rbody:block, step: |$ss:ident, $act:ident| $sbody:block, fork: |$fs:ident, $env:ident| $fbody:expr) => {
        impl WorldEntry for $ty {
            fn name(&self) -> &str { &self.name }
            fn reset(&mut self, $ctx: &WorldRolloutContext) -> Result<()> {
                let $rs = self;
                $rs.env = Some(replay_env($ctx).map_err(WorldBenchError::Env)?);
                $rbody
                Ok(())
            }
            fn step(&mut self, $act: &Action) -> Result<WorldStepPrediction> { let $ss = self; $sbody }
            fn fork(&self) -> Option<Box<dyn WorldEntry>> {
                let $fs = self;
                $fs.env.as_ref().map(|$env| Box::new($fbody) as _)
            }
        }
    };
}

/// Built-in reference entry backed by the exact ground-truth simulator.
pub struct OracleEnvEntry {
    name: String,
    env: Option<Box<dyn Environment>>,
}
crate::impl_named_default!(
    OracleEnvEntry,
    "oracle",
    "Creates an oracle entry named `\"oracle\"`.",
    "Creates an oracle entry with a custom display name.",
    |name| Self { name: name.into(), env: None }
);

crate::short_fns!(
    fn require_env<'a>(env: &'a mut Option<Box<dyn Environment>>, label: &str) -> Result<&'a mut (dyn Environment + 'static)> => env.as_deref_mut().ok_or_else(|| WorldBenchError::Entry(format!("{label}::step called before reset")));
    fn step_pred(out: folo_data::world::StepOut) -> WorldStepPrediction => WorldStepPrediction { frame: out.frame, reward: Some(out.reward), done: Some(out.done) };
);

impl_sim_world_entry!(OracleEnvEntry,
    reset: |_this, _ctx| {},
    step: |this, action| { Ok(step_pred(require_env(&mut this.env, "OracleEnvEntry")?.step(action))) },
    fork: |this, e| Self { name: this.name.clone(), env: Some(e.clone_box()) }
);

/// Naive copy-last-frame baseline entry.
#[derive(Clone, Debug)]
pub struct CopyLastEntry {
    name: String,
    last_frame: Option<Image>,
}
crate::impl_named_default!(
    CopyLastEntry,
    "copy-last",
    "Creates a copy-last baseline entry named `\"copy-last\"`.",
    "Creates a copy-last baseline entry with a custom display name.",
    |name| Self { name: name.into(), last_frame: None }
);

impl WorldEntry for CopyLastEntry {
    crate::short_fns!(
        fn name(&self) -> &str => &self.name;
        fn fork(&self) -> Option<Box<dyn WorldEntry>> => Some(Box::new(self.clone()));
    );
    fn reset(&mut self, ctx: &WorldRolloutContext) -> Result<()> {
        self.last_frame = Some(ctx.context_frames.last().cloned().ok_or_else(|| {
            WorldBenchError::Entry("CopyLastEntry::reset received empty context_frames".into())
        })?);
        Ok(())
    }
    fn step(&mut self, _action: &Action) -> Result<WorldStepPrediction> {
        let frame = self
            .last_frame
            .clone()
            .ok_or_else(|| WorldBenchError::Entry("CopyLastEntry::step called before reset".into()))?;
        Ok(WorldStepPrediction { frame, reward: Some(0.0), done: Some(DoneFlag::Running) })
    }
}

/// Diagnostic baseline that simulates real physics but ignores incoming actions (always applies the action
/// space's default no-op action).
pub struct ConstantActionEntry {
    name: String,
    env: Option<Box<dyn Environment>>,
    fixed_action: Option<Action>,
}
crate::impl_default!(ConstantActionEntry { name: "constant-action".into(), env: None, fixed_action: None });
impl ConstantActionEntry {
    crate::short_fns!(pub fn new() -> Self => Self::default() => "Creates a constant-action baseline named `\"constant-action\"`.";);
}
impl_sim_world_entry!(ConstantActionEntry,
    reset: |this, ctx| { this.fixed_action = Some(ctx.action_space.default_action()); },
    step: |this, _action| {
        let env = require_env(&mut this.env, "ConstantActionEntry")?;
        let fixed = this.fixed_action.as_ref().ok_or_else(|| WorldBenchError::Entry("ConstantActionEntry::step missing fixed action".into()))?;
        Ok(step_pred(env.step(fixed)))
    },
    fork: |this, e| Self { name: this.name.clone(), env: Some(e.clone_box()), fixed_action: this.fixed_action.clone() }
);

/// Configurable perturbed oracle entry that adds deterministic integer RGB noise `[-pixel_noise, +pixel_noise]`
/// to each oracle frame (and optionally suppresses reward/done outputs).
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
    crate::short_fns!(pub fn with_heads(mut self, emit_reward: bool, emit_done: bool) -> Self => { (self.emit_reward, self.emit_done) = (emit_reward, emit_done); self } => "Configures whether reward and done predictions are emitted (`false` tests optional Axis 4 omission).";);
}
impl_sim_world_entry!(NoisyOracleEntry,
    reset: |this, ctx| { this.rng = Rng::derive(&[this.seed, ctx.episode_seed, ctx.prefix_actions.len() as u64]); },
    step: |this, action| {
        let mut out = require_env(&mut this.env, "NoisyOracleEntry")?.step(action);
        if this.pixel_noise > 0 {
            let (amp, span) = (this.pixel_noise as i32, (2 * this.pixel_noise as i32 + 1) as usize);
            for ch in &mut out.frame.data { *ch = (*ch as i32 + this.rng.below(span) as i32 - amp).clamp(0, 255) as u8; }
        }
        Ok(WorldStepPrediction { frame: out.frame, reward: this.emit_reward.then_some(out.reward), done: this.emit_done.then_some(out.done) })
    },
    fork: |this, env| Self { name: this.name.clone(), env: Some(env.clone_box()), rng: this.rng.clone(), ..*this }
);

/// Adapter that disables [`WorldEntry::fork`] on any wrapped entry (`fork()` always returns `None`),
/// forcing the counterfactual harness onto its reset-from-context fallback path.
pub struct NoForkEntry<E>(pub E);
impl<E: WorldEntry> WorldEntry for NoForkEntry<E> {
    crate::short_fns!(
        fn name(&self) -> &str => self.0.name();
        fn reset(&mut self, ctx: &WorldRolloutContext) -> Result<()> => self.0.reset(ctx);
        fn step(&mut self, action: &Action) -> Result<WorldStepPrediction> => self.0.step(action);
        fn fork(&self) -> Option<Box<dyn WorldEntry>> => None;
    );
}
