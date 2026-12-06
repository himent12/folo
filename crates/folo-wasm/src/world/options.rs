//! Configuration, metadata, and step-output types for [`super::WorldRuntime`].

use std::fmt;

use folo_data::world::{Action, ActionSpace};
use folo_world::{BatchedNoiseMode, OdeSolver, PlanResult, PlannerConfig, PlannerKind, SampleConfig};
use serde::{Deserialize, Serialize};

use crate::detector::{Backend, BackendChoice};

/// Requested precision for [`super::WorldRuntime::load`] (`WorldLoadOptions.precision`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum WorldPrecisionChoice {
    /// Automatic precision (`f32` default across CPU and WebGPU).
    #[default]
    Auto,
    /// `f16` weights and activations on WebGPU when `shader-f16` is available (falls back to `f32` elsewhere).
    F16,
    /// `f32` weights and activations on every backend.
    F32,
}

impl WorldPrecisionChoice {
    /// `"auto"`, `"f16"`, or `"f32"`.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::F16 => "f16",
            Self::F32 => "f32",
        }
    }
}

impl fmt::Display for WorldPrecisionChoice {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Active numeric precision reported by [`WorldInfo::precision`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum WorldPrecision {
    /// `f32` weights and activations.
    #[default]
    F32,
    /// `f16` weights and activations on WebGPU (`shader-f16`).
    F16,
}

impl WorldPrecision {
    /// `"f32"` or `"f16"`.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::F16 => "f16",
        }
    }
}

impl fmt::Display for WorldPrecision {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Options of [`super::WorldRuntime::load`] (JS: `WorldLoadOptions`; camelCase, unknown fields ignored).
#[derive(Clone, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct WorldLoadOptions {
    /// `auto` (default), `webgpu`, or `cpu`.
    pub backend: BackendChoice,
    /// `auto` (default), `f16`, or `f32`. Requesting `f16` casts model weights and rollout tensors to `f16`
    /// on WebGPU when `shader-f16` is available, falling back to `f32` otherwise.
    pub precision: WorldPrecisionChoice,
    /// Optional default ODE solver override (`"euler"`, `"midpoint"`, or `"heun"`).
    pub solver: Option<OdeSolver>,
    /// Optional default ODE denoising step count override (`>= 1`).
    pub denoise_steps: Option<u32>,
    /// Optional initial Philox RNG seed (defaults to `0`).
    pub seed: Option<u64>,
}

impl WorldLoadOptions {
    /// Validate load options before touching the model or GPU.
    pub fn validate(&self) -> Result<(), String> {
        if let Some(0) = self.denoise_steps {
            return Err("denoiseSteps must be >= 1, got 0".into());
        }
        Ok(())
    }
}

/// Per-step or configuration override options (JS: `WorldStepOptions`; camelCase, unknown fields ignored).
#[derive(Clone, Debug, Default, PartialEq, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct WorldStepOptions {
    /// Optional ODE solver override (`"euler"`, `"midpoint"`, or `"heun"`).
    pub solver: Option<OdeSolver>,
    /// Optional denoising step count override (`>= 1`).
    pub denoise_steps: Option<u32>,
    /// Optional classifier-free guidance scale override (finite, `>= 0.0`; `1.0` disables CFG).
    pub cfg_scale: Option<f32>,
}

impl WorldStepOptions {
    /// Validate explicit option overrides.
    pub fn validate(&self) -> Result<(), String> {
        if let Some(0) = self.denoise_steps {
            return Err("denoiseSteps must be >= 1, got 0".into());
        }
        if let Some(scale) = self.cfg_scale
            && (!scale.is_finite() || scale < 0.0)
        {
            return Err(format!("cfgScale must be finite and >= 0, got {scale}"));
        }
        Ok(())
    }

    /// Overlay `self` onto `base` and validate the resulting [`SampleConfig`].
    pub fn apply_to(&self, base: &SampleConfig) -> Result<SampleConfig, String> {
        self.validate()?;
        let mut cfg = *base;
        if let Some(solver) = self.solver {
            cfg.solver = solver;
        }
        if let Some(steps) = self.denoise_steps {
            cfg.num_steps = steps as usize;
        }
        if let Some(scale) = self.cfg_scale {
            cfg.cfg_scale = scale;
        }
        cfg.validate().map_err(|e| e.to_string())?;
        Ok(cfg)
    }
}

/// Metadata and runtime diagnostics reported by [`super::WorldRuntime::info`] (JS: `WorldInfo`).
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct WorldInfo {
    /// Model architecture scale, e.g. `"folo-world-n"` or `"folo-world-tiny"`.
    pub arch: String,
    /// Frame width in pixels.
    pub width: u32,
    /// Frame height in pixels.
    pub height: u32,
    /// Number of past context frames concatenated along channels.
    pub context_frames: usize,
    /// Whether the flow backbone operates in a paired `WorldVae` latent space (`false` for pixel-space models).
    pub latent_space: bool,
    /// Recurrent `SpatialMemoryCell` bottleneck memory channel width (`0` for stateless Markov models).
    pub memory_channels: usize,
    /// Active default ODE solver (`"euler"`, `"midpoint"`, or `"heun"`).
    pub default_solver: OdeSolver,
    /// Active default ODE denoising step count.
    pub default_denoise_steps: u32,
    /// Action space accepted by the model.
    pub action_space: ActionSpace,
    /// Whether the model predicts scalar step rewards.
    pub predict_reward: bool,
    /// Whether the model predicts episode termination (`done`).
    pub predict_done: bool,
    /// Total learnable parameter count (including paired `WorldVae` parameters when `latent_space` is `true`).
    pub params: usize,
    /// Backend in use (`"webgpu"` or `"cpu"`).
    pub backend: Backend,
    /// Active floating precision (`"f32"` or `"f16"`).
    pub precision: WorldPrecision,
    /// Device string (`"gpu:0"` or `"cpu"`).
    pub device: String,
    /// GPU adapter name when disclosed on WebGPU (`None` on CPU or when hidden by the browser).
    pub adapter: Option<String>,
    /// Reason `backend: "auto"` fell back to the CPU, if it did.
    pub fallback: Option<String>,
    /// Reason `precision: "f16"` fell back to `f32`, if it did.
    pub precision_fallback: Option<String>,
    /// Whether CPU kernels were compiled with wasm SIMD128.
    pub simd128: bool,
    /// CPU thread count (`1` on wasm32).
    pub threads: usize,
    /// Active built-in shadow environment name when seeded via `reset_env`, if any.
    pub shadow_env: Option<String>,
}

/// Output of one autoregressive world-model step ([`super::WorldRuntime::step_discrete`] /
/// [`super::WorldRuntime::step_continuous`]).
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct WorldStepOutput {
    /// 1-based step index since the last reset.
    pub step: u64,
    /// Output frame width in pixels.
    pub width: u32,
    /// Output frame height in pixels.
    pub height: u32,
    /// Tight RGBA bytes (`width * height * 4`, alpha = 255), ready for HTML5 `<canvas>` `ImageData`.
    pub rgba: Vec<u8>,
    /// Predicted scalar reward (inverted from symlog), if the model has a reward head.
    pub reward: Option<f32>,
    /// Predicted episode termination flag, if the model has a done head.
    pub done: Option<bool>,
    /// End-to-end step wall time in milliseconds (including async GPU readback and RGBA packing).
    pub latency_ms: f64,
    /// Optional ground-truth RGBA frame from the shadow built-in environment (for Real vs Model split-screen).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub real_rgba: Option<Vec<u8>>,
    /// Optional ground-truth scalar reward from the shadow built-in environment.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub real_reward: Option<f32>,
    /// Optional ground-truth episode termination flag from the shadow built-in environment.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub real_done: Option<bool>,
}

/// MPC planning strategy exposed by `FoloWorld.plan` (`"exhaustive"`, `"beam"`, `"cem"`, or `"mppi"`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum WorldPlanStrategy {
    /// Exact tree search over all `A^H` discrete action sequences (bounded by `branches`).
    Exhaustive,
    /// Batched beam search with on-device pruning (`"beam"` or alias `"beam_search"`).
    #[serde(alias = "beam_search", alias = "beamSearch")]
    Beam,
    /// Cross-Entropy Method over discrete categorical or continuous diagonal Gaussian trajectories.
    Cem,
    /// Model Predictive Path Integral with softmax importance-weighted trajectory updates.
    Mppi,
}

impl WorldPlanStrategy {
    /// Default strategy for `action_space` (`Beam` for discrete, `Cem` for continuous).
    pub const fn default_for(action_space: &ActionSpace) -> Self {
        match action_space {
            ActionSpace::Discrete { .. } => Self::Beam,
            ActionSpace::Continuous { .. } => Self::Cem,
        }
    }

    /// Canonical lowercase JS name (`"exhaustive"`, `"beam"`, `"cem"`, `"mppi"`).
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Exhaustive => "exhaustive",
            Self::Beam => "beam",
            Self::Cem => "cem",
            Self::Mppi => "mppi",
        }
    }

    /// Convert to [`PlannerKind`].
    pub const fn to_planner_kind(self) -> PlannerKind {
        match self {
            Self::Exhaustive => PlannerKind::Exhaustive,
            Self::Beam => PlannerKind::BeamSearch,
            Self::Cem => PlannerKind::Cem,
            Self::Mppi => PlannerKind::Mppi,
        }
    }

    /// Convert from [`PlannerKind`].
    pub const fn from_planner_kind(kind: PlannerKind) -> Self {
        match kind {
            PlannerKind::Exhaustive => Self::Exhaustive,
            PlannerKind::BeamSearch => Self::Beam,
            PlannerKind::Cem => Self::Cem,
            PlannerKind::Mppi => Self::Mppi,
        }
    }
}

impl fmt::Display for WorldPlanStrategy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Parallel noise sharing mode for `FoloWorld.plan` (`"shared"` CRN or `"independent"`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum WorldNoiseMode {
    /// Common Random Numbers (CRN): identical noise broadcast across branches.
    #[default]
    Shared,
    /// Independent per-branch Gaussian draws.
    Independent,
}

impl WorldNoiseMode {
    /// Convert to [`BatchedNoiseMode`].
    pub const fn to_batched_noise_mode(self) -> BatchedNoiseMode {
        match self {
            Self::Shared => BatchedNoiseMode::Shared,
            Self::Independent => BatchedNoiseMode::Independent,
        }
    }
}

/// Options of [`super::WorldRuntime::plan`] and [`super::WorldRuntime::plan_and_step`]
/// (JS: `WorldPlanOptions`; camelCase, unknown fields ignored).
#[derive(Clone, Debug, Default, PartialEq, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct WorldPlanOptions {
    /// Planning strategy (`"exhaustive"`, `"beam"`, `"cem"`, or `"mppi"`). Defaults to `"beam"` for
    /// discrete action spaces and `"cem"` for continuous action spaces.
    pub strategy: Option<WorldPlanStrategy>,
    /// Number of planned macro-actions (`>= 1`, default `6`).
    pub horizon: Option<usize>,
    /// Candidate trajectory / branch budget (`>= 1`): sets `num_samples` for `cem`/`mppi` (default `32`),
    /// `max_branches` for `exhaustive` (default `1024`), `continuous_branch_factor` for continuous `beam`
    /// (default `8`), or derives `beam_width = max(1, branches / num_actions)` for discrete `beam` when
    /// `beamWidth` is omitted.
    #[serde(alias = "numSamples", alias = "budget")]
    pub branches: Option<usize>,
    /// Surviving beams kept per step of `"beam"` (`>= 1`, default `8`).
    pub beam_width: Option<usize>,
    /// Optimization rounds for `"cem"` (default `3`) or `"mppi"` (default `1`).
    pub iterations: Option<usize>,
    /// Top elite trajectories refitted per round of `"cem"` (`1..=branches`).
    #[serde(alias = "numElites")]
    pub elites: Option<usize>,
    /// Softmax inverse-temperature (`> 0`, default `1.0`) for `"mppi"`.
    pub temperature: Option<f32>,
    /// Per-step reward discount factor in `(0, 1]` (default `0.99`).
    pub discount: Option<f32>,
    /// Non-negative terminal penalty subtracted proportionally to `P(done)` (default `0.0`).
    pub terminal_penalty: Option<f32>,
    /// Weight future rewards/penalties by cumulative survival probability (default `true`).
    pub survival_weighting: Option<bool>,
    /// Carry and shift the optimized plan across consecutive calls (default `true`).
    pub warm_start: Option<bool>,
    /// Consecutive world-model transitions per planned macro-action (`>= 1`, default `1`).
    pub action_repeat: Option<usize>,
    /// Initial Gaussian exploration std for continuous planners (`> 0`, default `0.5`).
    pub init_std: Option<f32>,
    /// Minimum Gaussian exploration std for continuous planners (`(0, initStd]`, default `0.05`).
    pub min_std: Option<f32>,
    /// CEM momentum retention factor in `[0, 1)` (default `0.25`).
    pub momentum: Option<f32>,
    /// Batched noise sharing mode (`"shared"` CRN default, or `"independent"`).
    pub noise_mode: Option<WorldNoiseMode>,
    /// Deterministic RNG seed (defaults to the runtime's load-time `default_seed`).
    pub seed: Option<u64>,
    /// Optional ODE solver override for imagined planning rollouts.
    pub solver: Option<OdeSolver>,
    /// Optional ODE denoising step count override (`>= 1`) for imagined planning rollouts.
    pub denoise_steps: Option<u32>,
    /// Optional classifier-free guidance scale override (`>= 0`) for imagined planning rollouts.
    pub cfg_scale: Option<f32>,
}

/// Maximum browser MPC planning horizon (`H <= 256`) so malicious/mistyped options reject cleanly
/// before allocating trajectory buffers on `wasm32`.
pub const MAX_WORLD_PLAN_HORIZON: usize = 256;
/// Maximum browser MPC candidate/branch count (`<= 4096`) to bound GPU/WASM workspace allocations.
pub const MAX_WORLD_PLAN_BRANCHES: usize = 4096;
/// Maximum browser MPC optimization iterations (`<= 256`).
pub const MAX_WORLD_PLAN_ITERATIONS: usize = 256;
/// Maximum browser MPC action repeat (`<= 64`).
pub const MAX_WORLD_PLAN_ACTION_REPEAT: usize = 64;
/// Maximum ODE denoising steps per imagined transition during browser MPC planning (`<= 64`).
pub const MAX_WORLD_PLAN_DENOISE_STEPS: u32 = 64;
/// Maximum total imagined single-branch transitions per browser `plan()` call (`<= 65_536`).
pub const MAX_WORLD_PLAN_IMAGINED_STEPS: usize = 65_536;
/// Maximum total ODE velocity evaluations (`imagined_steps * denoise_steps * nfe_per_step`) per
/// browser `plan()` call (`<= 262_144`) so combined options cannot freeze the tab or OOM WebGPU.
pub const MAX_WORLD_PLAN_NFE_WORK: usize = 262_144;

impl WorldPlanOptions {
    /// Resolve and strictly validate [`WorldPlanOptions`] against `action_space` and `base_sample`.
    pub fn resolve(
        &self,
        action_space: &ActionSpace,
        base_sample: &SampleConfig,
        default_seed: u64,
    ) -> Result<(PlannerConfig, SampleConfig), String> {
        let strategy = self.strategy.unwrap_or_else(|| WorldPlanStrategy::default_for(action_space));
        let kind = strategy.to_planner_kind();
        let defaults = PlannerConfig::default();

        let horizon = self.horizon.unwrap_or(defaults.horizon);
        if horizon == 0 || horizon > MAX_WORLD_PLAN_HORIZON {
            return Err(format!("plan: horizon must be in 1..={MAX_WORLD_PLAN_HORIZON}, got {horizon}"));
        }
        let discount = self.discount.unwrap_or(defaults.discount);
        let terminal_penalty = self.terminal_penalty.unwrap_or(defaults.terminal_penalty);
        let survival_weighting = self.survival_weighting.unwrap_or(defaults.survival_weighting);
        let warm_start = self.warm_start.unwrap_or(defaults.warm_start);
        let action_repeat = self.action_repeat.unwrap_or(defaults.action_repeat);
        if action_repeat == 0 || action_repeat > MAX_WORLD_PLAN_ACTION_REPEAT {
            return Err(format!(
                "plan: actionRepeat must be in 1..={MAX_WORLD_PLAN_ACTION_REPEAT}, got {action_repeat}"
            ));
        }
        let noise_mode = self.noise_mode.map_or(defaults.noise_mode, WorldNoiseMode::to_batched_noise_mode);
        let seed = self.seed.unwrap_or(default_seed);
        let init_std = self.init_std.unwrap_or(defaults.init_std);
        let min_std = match self.min_std {
            Some(v) => v,
            None => defaults.min_std.min(init_std),
        };
        let momentum = self.momentum.unwrap_or(defaults.momentum);
        let temperature = self.temperature.unwrap_or(defaults.temperature);

        if let Some(b) = self.branches
            && (b == 0 || b > MAX_WORLD_PLAN_BRANCHES)
        {
            return Err(format!("plan: branches must be in 1..={MAX_WORLD_PLAN_BRANCHES}, got {b}"));
        }
        if let Some(w) = self.beam_width
            && (w == 0 || w > MAX_WORLD_PLAN_BRANCHES)
        {
            return Err(format!("plan: beamWidth must be in 1..={MAX_WORLD_PLAN_BRANCHES}, got {w}"));
        }
        if let Some(i) = self.iterations
            && (i == 0 || i > MAX_WORLD_PLAN_ITERATIONS)
        {
            return Err(format!("plan: iterations must be in 1..={MAX_WORLD_PLAN_ITERATIONS}, got {i}"));
        }
        if let Some(e) = self.elites
            && (e == 0 || e > MAX_WORLD_PLAN_BRANCHES)
        {
            return Err(format!("plan: elites must be in 1..={MAX_WORLD_PLAN_BRANCHES}, got {e}"));
        }

        let max_branches = match (kind, self.branches) {
            (PlannerKind::Exhaustive, Some(b)) => b,
            _ => defaults.max_branches,
        };
        let num_samples = match (kind, self.branches) {
            (PlannerKind::Cem | PlannerKind::Mppi, Some(b)) => b,
            _ => defaults.num_samples,
        };
        let num_elites = match self.elites {
            Some(e) => e,
            None => (num_samples / 4).clamp(1, 8).min(num_samples),
        };
        let iterations = match self.iterations {
            Some(i) => i,
            None => match kind {
                PlannerKind::Mppi => 1,
                PlannerKind::Cem => defaults.iterations,
                PlannerKind::Exhaustive | PlannerKind::BeamSearch => 1,
            },
        };
        let continuous_branch_factor = match (kind, self.branches) {
            (PlannerKind::BeamSearch, Some(b)) if matches!(action_space, ActionSpace::Continuous { .. }) => b,
            _ => defaults.continuous_branch_factor,
        };
        let beam_width = match self.beam_width {
            Some(w) => w,
            None => match (kind, self.branches, action_space) {
                (PlannerKind::BeamSearch, Some(b), ActionSpace::Discrete { names }) => {
                    (b / names.len().max(1)).max(1)
                }
                _ => defaults.beam_width,
            },
        };

        let cfg = PlannerConfig {
            kind,
            horizon,
            discount,
            terminal_penalty,
            survival_weighting,
            warm_start,
            seed,
            action_repeat,
            noise_mode,
            max_branches,
            beam_width,
            continuous_branch_factor,
            num_samples,
            num_elites,
            iterations,
            init_std,
            min_std,
            momentum,
            temperature,
        };
        cfg.validate(action_space).map_err(|e| e.to_string())?;
        if kind == PlannerKind::BeamSearch {
            let k = match action_space {
                ActionSpace::Discrete { names } => names.len(),
                ActionSpace::Continuous { .. } => cfg.continuous_branch_factor,
            };
            let expanded = cfg.beam_width.saturating_mul(k);
            if expanded > MAX_WORLD_PLAN_BRANCHES {
                return Err(format!(
                    "plan: beamWidth ({}) * branchFactor ({k}) = {expanded} exceeds browser cap ({MAX_WORLD_PLAN_BRANCHES})",
                    cfg.beam_width
                ));
            }
        }

        let sample_opts = WorldStepOptions {
            solver: self.solver,
            denoise_steps: self.denoise_steps,
            cfg_scale: self.cfg_scale,
        };
        let sample_cfg = sample_opts.apply_to(base_sample)?;
        if sample_cfg.num_steps > MAX_WORLD_PLAN_DENOISE_STEPS as usize {
            return Err(format!(
                "plan: denoiseSteps ({}) exceeds browser planning cap ({MAX_WORLD_PLAN_DENOISE_STEPS})",
                sample_cfg.num_steps
            ));
        }
        let rollout_substeps = cfg.horizon.saturating_mul(cfg.action_repeat);
        let branch_work = match kind {
            PlannerKind::Exhaustive => {
                let mut total = 1usize;
                let a = action_space.size();
                for _ in 0..cfg.horizon {
                    total = total.saturating_mul(a);
                }
                total.saturating_mul(rollout_substeps)
            }
            PlannerKind::BeamSearch => {
                let k = match action_space {
                    ActionSpace::Discrete { names } => names.len(),
                    ActionSpace::Continuous { .. } => cfg.continuous_branch_factor,
                };
                cfg.beam_width.saturating_mul(k).saturating_mul(rollout_substeps)
            }
            PlannerKind::Cem | PlannerKind::Mppi => {
                cfg.num_samples.saturating_mul(cfg.iterations).saturating_mul(rollout_substeps)
            }
        };
        if branch_work > MAX_WORLD_PLAN_IMAGINED_STEPS {
            return Err(format!(
                "plan: combined imagined transitions ({branch_work}) exceeds browser cap ({MAX_WORLD_PLAN_IMAGINED_STEPS}); reduce horizon, branches, iterations, or actionRepeat"
            ));
        }
        let nfe_per_step = match sample_cfg.solver {
            OdeSolver::Euler => 1usize,
            OdeSolver::Midpoint | OdeSolver::Heun => 2usize,
        };
        let total_nfe = branch_work.saturating_mul(sample_cfg.num_steps).saturating_mul(nfe_per_step);
        if total_nfe > MAX_WORLD_PLAN_NFE_WORK {
            return Err(format!(
                "plan: combined ODE work ({total_nfe} evaluations) exceeds browser cap ({MAX_WORLD_PLAN_NFE_WORK}); reduce horizon, branches, iterations, actionRepeat, or denoiseSteps"
            ));
        }
        Ok((cfg, sample_cfg))
    }
}

/// JS-friendly untagged action value (`number` for discrete, `number[]` for continuous).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum WorldActionValue {
    /// Discrete action index (`0..num_actions`).
    Discrete(u32),
    /// Continuous action vector (`len == dim`).
    Continuous(Vec<f32>),
}

impl From<&Action> for WorldActionValue {
    fn from(action: &Action) -> Self {
        match action {
            Action::Discrete(i) => Self::Discrete(*i),
            Action::Continuous(v) => Self::Continuous(v.clone()),
        }
    }
}

impl WorldActionValue {
    /// Convert back to [`Action`].
    pub fn to_action(&self) -> Action {
        match self {
            Self::Discrete(i) => Action::Discrete(*i),
            Self::Continuous(v) => Action::Continuous(v.clone()),
        }
    }
}

/// Output of one MPC planning call ([`super::WorldRuntime::plan`]; JS: `WorldPlanResult`).
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct WorldPlanResult {
    /// Strategy executed (`"exhaustive"`, `"beam"`, `"cem"`, or `"mppi"`).
    pub strategy: WorldPlanStrategy,
    /// Immediate macro-action recommended for execution (passable directly to `step(plan.action)`).
    pub action: WorldActionValue,
    /// Discrete action index when the model uses a discrete action space, else `None` (`null` in JS).
    pub action_index: Option<u32>,
    /// Human-readable discrete action label (e.g. `"right"`) when available, else `None` (`null` in JS).
    pub action_name: Option<String>,
    /// Full planned macro-action sequence of length `horizon`.
    pub action_sequence: Vec<WorldActionValue>,
    /// Expected discounted (and optionally survival-weighted) cumulative return.
    pub expected_return: f32,
    /// Predicted cumulative survival probability in `[0, 1]` over the planned horizon.
    pub survival_prob: f32,
    /// Total candidate branches / trajectories evaluated during this call.
    pub branches_evaluated: usize,
    /// Total single-branch imagined rollout transitions executed during this call.
    pub imagined_steps: usize,
    /// End-to-end planning wall time in milliseconds.
    pub planning_ms: f64,
}

impl WorldPlanResult {
    /// Construct a [`WorldPlanResult`] from a core [`PlanResult`] and model [`ActionSpace`].
    pub(crate) fn from_plan_result(
        kind: PlannerKind,
        res: PlanResult,
        action_space: &ActionSpace,
        planning_ms: f64,
    ) -> Self {
        let action = WorldActionValue::from(&res.best_action);
        let (action_index, action_name) = match (&res.best_action, action_space) {
            (Action::Discrete(idx), ActionSpace::Discrete { names }) => {
                (Some(*idx), names.get(*idx as usize).cloned())
            }
            (Action::Discrete(idx), _) => (Some(*idx), None),
            (Action::Continuous(_), _) => (None, None),
        };
        let action_sequence = res.action_sequence.iter().map(WorldActionValue::from).collect();
        Self {
            strategy: WorldPlanStrategy::from_planner_kind(kind),
            action,
            action_index,
            action_name,
            action_sequence,
            expected_return: res.expected_return,
            survival_prob: res.survival_prob,
            branches_evaluated: res.branches_evaluated,
            imagined_steps: res.imagined_steps,
            planning_ms,
        }
    }

    /// Return the recommended immediate action as a [`folo_data::world::Action`].
    pub fn best_action(&self) -> Action {
        self.action.to_action()
    }
}

/// Output of [`super::WorldRuntime::plan_and_step`].
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct WorldPlanAndStepOutput {
    /// MPC plan selected from the pre-step world state.
    pub plan: WorldPlanResult,
    /// Rollout step produced by executing `plan.action`.
    pub step: WorldStepOutput,
}
