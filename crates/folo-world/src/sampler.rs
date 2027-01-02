//! Device-resident Rectified Flow ODE integrators ([`OdeSolver::Euler`], [`OdeSolver::Midpoint`],
//! [`OdeSolver::Heun`], [`OdeSolver::UniPc2`]) with optional classifier-free guidance (CFG) and zero
//! host-to-device uploads inside the ODE loop so multi-step integration compiles into a single
//! [`folo_gpu::ForwardPlans::run_many`] plan.

mod color;
mod endpoint;
mod motion;

pub use endpoint::{OdeEndpoint, trajectory_midpoint};

use folo_api::WorldOdeSolver;
use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor};
use serde::{Deserialize, Serialize};

use crate::batched_rollout::helpers::own_memory;
use crate::config::WorldActionConfig;
use crate::error::{
    Result, WorldError, check_finite_nonneg_f32, check_finite_pos_f32, check_pos_usize, check_unit_f32,
};
use crate::model::{
    EvaluationCache, SolveCache, VelocityOutput, VelocityRequest, WorldModel, match_dtype_into,
};

/// Explicit ODE solver for integrating `dx/dt = v_theta(x, context, t, tau, action)` from `t = 0` to `1`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum OdeSolver {
    /// First-order explicit Euler (`1` NFE per step).
    #[default]
    Euler,
    /// Second-order explicit midpoint (`2` NFE per step).
    Midpoint,
    /// Second-order Heun predictor-corrector (`2` NFE per step).
    Heun,
    /// Second-order variable-step Adams-Bashforth / UniPC-2 multi-step predictor (`1` NFE per step).
    ///
    /// Uses explicit Euler on step `0`, then reuses the previous velocity `v_{k-1}` on steps
    /// `k >= 1` via `x_{k+1} = x_k + dt_k * (v_k + 0.5 * (dt_k / dt_{k-1}) * (v_k - v_{k-1}))`,
    /// achieving `O(dt^2)` 2nd-order convergence on uniform and non-uniform schedules at half the
    /// NFEs of [`Self::Midpoint`] and [`Self::Heun`].
    #[serde(alias = "unipc", alias = "uni_pc2", alias = "ab2")]
    UniPc2,
}

impl OdeSolver {
    /// Numeric tag suitable for [`folo_gpu::ForwardPlans`] keys.
    pub const fn plan_tag(self) -> u64 {
        match self {
            Self::Euler => 0,
            Self::Midpoint => 1,
            Self::Heun => 2,
            Self::UniPc2 => 3,
        }
    }

    /// Convert from the wire [`WorldOdeSolver`] enum.
    pub fn from_api(solver: WorldOdeSolver) -> Result<Self> {
        match solver {
            WorldOdeSolver::Euler => Ok(Self::Euler),
            WorldOdeSolver::Midpoint => Ok(Self::Midpoint),
            WorldOdeSolver::Heun => Ok(Self::Heun),
            WorldOdeSolver::UniPc2 => Ok(Self::UniPc2),
            WorldOdeSolver::Unknown => Err(WorldError::Invalid("unsupported WorldOdeSolver::Unknown".into())),
        }
    }

    /// Convert to the wire [`WorldOdeSolver`] enum.
    pub const fn to_api(self) -> WorldOdeSolver {
        match self {
            Self::Euler => WorldOdeSolver::Euler,
            Self::Midpoint => WorldOdeSolver::Midpoint,
            Self::Heun => WorldOdeSolver::Heun,
            Self::UniPc2 => WorldOdeSolver::UniPc2,
        }
    }
}

/// Flow-time discretization schedule from `t = 0.0` to `t = 1.0`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum TimeSchedule {
    /// Uniform linear steps `t_k = k / N`.
    #[default]
    Uniform,
    /// SD3/Flux-style shifted time schedule `t(u) = s * u / ((1 - u) + s * u)` with finite `s > 0`.
    ///
    /// Values `s > 1` allocate finer steps near `t = 1` (high-frequency detail); values
    /// `0 < s < 1` allocate finer steps near `t = 0` (early structure); `s = 1` matches
    /// [`Self::Uniform`].
    Shifted(f32),
    /// Half-cosine schedule `t(u) = 0.5 * (1 - cos(pi * u))`, concentrating finer steps near both
    /// `t = 0` and `t = 1`.
    Cosine,
}

impl TimeSchedule {
    /// Validate schedule parameters (`Shifted(s)` requires finite `s > 0.0`).
    pub fn validate(&self) -> Result<()> {
        if let Self::Shifted(shift) = *self {
            check_finite_pos_f32(shift, "TimeSchedule::Shifted shift")?;
        }
        Ok(())
    }

    /// Evaluate the schedule at grid index `step` out of `num_steps` (`t_at(0, N) == 0.0`,
    /// `t_at(N, N) == 1.0`).
    pub fn t_at(self, step: usize, num_steps: usize) -> f32 {
        if step == 0 {
            return 0.0;
        }
        if step >= num_steps {
            return 1.0;
        }
        let u = (step as f64) / (num_steps as f64);
        match self {
            Self::Uniform => (step as f32) / (num_steps as f32),
            Self::Shifted(shift) => {
                let s = f64::from(shift);
                ((s * u) / ((1.0 - u) + s * u)) as f32
            }
            Self::Cosine => (0.5 * (1.0 - (std::f64::consts::PI * u).cos())) as f32,
        }
    }

    /// Numeric `(tag, param_bits)` pair suitable for [`folo_gpu::ForwardPlans`] keys.
    pub fn plan_key_parts(self) -> (u64, u64) {
        match self {
            Self::Uniform => (0, 0),
            Self::Shifted(shift) => (1, u64::from(canonical_f32_bits(shift))),
            Self::Cosine => (2, 0),
        }
    }
}

/// Canonical bit pattern for finite `f32` plan keys (normalizes `-0.0` to `+0.0`).
#[doc(hidden)]
#[inline]
pub fn canonical_f32_bits(v: f32) -> u32 {
    if v == 0.0 { 0.0f32.to_bits() } else { v.to_bits() }
}

/// Validate codec compatibility and `[B, C_z, H, W]` / `[B, C_z * L, H, W]` shapes for ODE sampling,
/// returning batch size `B`.
#[doc(hidden)]
pub fn validate_sampler_inputs<W: WorldModel + ?Sized>(
    model: &W,
    context: &Tensor,
    z0: &Tensor,
    cfg: &SampleConfig,
    caller: &str,
) -> Result<usize> {
    cfg.validate_for_codec(model.codec())?;
    let c_z = model.codec().latent_channels();
    invalid_if!(
        c_z != model.config().latent_channels,
        "{caller}: codec latent_channels ({c_z}) != model.config().latent_channels ({})",
        model.config().latent_channels
    );
    invalid_if!(
        model.config().latent_space && model.codec().is_pixel_identity(),
        "{caller}: latent-space model (latent_space=true) cannot run with PixelIdentityCodec; pair it with a SpatialCodec"
    );
    let expected_ctx_c = c_z * model.config().context_len;
    let (b, cz, hz, wz) = expect_dims!(z0, dims4, "{caller}: z0 must be [B, {c_z}, H, W]")?;
    invalid_if!(cz != c_z, "{caller}: z0 must have {c_z} latent channels, got {cz}");
    let (bc, cc, hc, wc) =
        expect_dims!(context, dims4, "{caller}: context must be [B, {expected_ctx_c}, H, W]")?;
    invalid_if!(
        (bc, cc, hc, wc) != (b, expected_ctx_c, hz, wz),
        "{caller}: z0 [{b}, {c_z}, {hz}, {wz}] incompatible with context [{bc}, {cc}, {hc}, {wc}] (expected {expected_ctx_c} context channels)"
    );
    Ok(b)
}

/// Configuration for [`sample_next_frame`] and [`sample_next_frame_from_noise`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SampleConfig {
    /// ODE integrator.
    pub solver: OdeSolver,
    /// Number of integration steps (`>= 1`).
    pub num_steps: usize,
    /// Classifier-free guidance scale (`1.0` disables CFG; `> 1.0` amplifies action conditioning).
    pub cfg_scale: f32,
    /// Context noise conditioning scalar `tau` passed during inference (typically `0.0`).
    pub context_noise_level: f32,
    /// Clamp the integrated pixel-space frame to `[-1.0, 1.0]` after the final ODE step.
    ///
    /// Applied only when `model.codec().is_pixel_identity()` is `true`; skipped for non-pixel latent
    /// codecs (such as [`crate::WorldVae`]) whose Gaussian latent codes naturally exceed `[-1.0, 1.0]`.
    pub clamp_output: bool,
    /// At each pixel, pull small RGB deviations toward the closest color in the
    /// previous frame's 3×3 neighborhood. Feed the result back on the next step.
    /// Inference only, for clamped RGB pixel models. Disabled by default.
    #[serde(skip_serializing_if = "crate::config::is_false")]
    pub color_feedback: bool,
    /// Apply a learned correction from the predicted RGB patch and up to two
    /// history frames before advancing context. Inference only, off by default.
    /// Mutually exclusive with analytic color feedback.
    #[serde(skip_serializing_if = "crate::config::is_false")]
    pub motion_feedback: bool,
    /// Flow-time discretization schedule from `t = 0.0` to `t = 1.0` (default [`TimeSchedule::Uniform`]).
    pub schedule: TimeSchedule,
    /// CFG variance-rescaling strength `phi` in `[0.0, 1.0]` (Lin et al., 2024; `0.0` disables
    /// rescaling). Active only when [`Self::uses_cfg`] is `true`.
    pub cfg_rescale: f32,
    /// When `true`, initialize the ODE at `z0 = 0` instead of Gaussian noise (`N(0, I)`), yielding
    /// a seed-independent deterministic ODE trajectory (default `false`).
    ///
    /// Honored by [`sample_next_frame`], [`sample_next_frame_with_memory`] (which leave `rng`
    /// untouched), [`crate::RolloutEngine`], and [`crate::BatchedRolloutEngine`] (whose per-step
    /// `rng_counter` still advances monotonically). Caller-supplied-noise APIs
    /// ([`sample_next_frame_from_noise*`]) always integrate from the caller's `z0`.
    pub deterministic_init: bool,
    /// Solve from `z0` and `-z0` with the same action, context and incoming memory.
    /// Average both raw endpoints, conditioned heads and next memory **before**
    /// clamping, optional RGB feedback or decoding. This costs two trajectories
    /// per prediction and still consumes one noise draw. Off by default.
    /// Mutually exclusive with [`Self::deterministic_init`].
    #[serde(skip_serializing_if = "crate::config::is_false")]
    pub antithetic_mean: bool,
}

impl Default for SampleConfig {
    fn default() -> Self {
        Self {
            solver: OdeSolver::Euler,
            num_steps: 4,
            cfg_scale: 1.0,
            context_noise_level: 0.0,
            clamp_output: true,
            color_feedback: false,
            motion_feedback: false,
            schedule: TimeSchedule::Uniform,
            cfg_rescale: 0.0,
            deterministic_init: false,
            antithetic_mean: false,
        }
    }
}

impl SampleConfig {
    /// Construct a [`SampleConfig`] with `solver` and `num_steps`.
    pub fn new(solver: OdeSolver, num_steps: usize) -> Self {
        Self { solver, num_steps, ..Self::default() }
    }

    /// Whether the state update includes a correction after the ODE solve.
    pub fn uses_rgb_feedback(&self) -> bool {
        self.color_feedback || self.motion_feedback
    }

    /// Validate all fields.
    pub fn validate(&self) -> Result<()> {
        invalid_if!(
            self.antithetic_mean && self.deterministic_init,
            "antithetic_mean and deterministic_init are mutually exclusive"
        );
        self.validate_feedback()?;
        check_pos_usize(self.num_steps, "SampleConfig::num_steps")?;
        check_finite_nonneg_f32(self.cfg_scale, "SampleConfig::cfg_scale")?;
        check_unit_f32(self.context_noise_level, "SampleConfig::context_noise_level")?;
        self.schedule.validate()?;
        check_unit_f32(self.cfg_rescale, "SampleConfig::cfg_rescale")
    }

    /// True if classifier-free guidance requires an unconditioned pass.
    #[inline]
    pub fn uses_cfg(&self) -> bool {
        (self.cfg_scale - 1.0).abs() > 1e-6
    }
}

impl_with_setters!(SampleConfig {
    /// Set the CFG scale (`1.0` disables CFG).
    with_cfg_scale(cfg_scale: f32) => cfg_scale,
    /// Set the inference context noise conditioning level `tau`.
    with_context_noise_level(tau: f32) => context_noise_level,
    /// Set the flow-time discretization [`TimeSchedule`].
    with_schedule(schedule: TimeSchedule) => schedule,
    /// Set the CFG variance-rescaling strength `phi` in `[0.0, 1.0]` (`0.0` disables rescaling).
    with_cfg_rescale(cfg_rescale: f32) => cfg_rescale,
    /// Enable or disable deterministic zero-noise initialization (`z0 = 0` at `t = 0`).
    with_deterministic_init(deterministic_init: bool) => deterministic_init,
    /// Average opposite trajectories to make one point forecast per step.
    with_antithetic_mean(enabled: bool) => antithetic_mean,
    /// Enable or disable bounded local RGB color feedback after the last solver stage.
    with_color_feedback(enabled: bool) => color_feedback,
    /// Enable the local motion correction for clamped RGB pixel models.
    with_motion_feedback(enabled: bool) => motion_feedback,
});

/// Device-resident result for one environment step. With antithetic averaging,
/// the raw endpoint, heads and next memory are means over both trajectories.
#[derive(Debug, Clone)]
pub struct SampleOutput {
    /// Sampled next frame/latent `[B, C_z, H, W]` (clamped to `[-1.0, 1.0]` when `clamp_output` is set
    /// and the model uses the pixel identity codec). Includes color feedback when enabled.
    pub frame: Tensor,
    /// Pre-clamp ODE output `[B, C_z, H, W]` preserved so evaluators can detect non-finite rollouts
    /// before clamping maps `±inf` or `NaN` into finite bounds.
    pub raw_frame: Tensor,
    /// Optional symlog reward `[B, 1]` from the final conditioned evaluation.
    pub reward: Option<Tensor>,
    /// Optional 2-class done logits `[B, 2]` from the final conditioned evaluation.
    pub done_logits: Option<Tensor>,
    /// Optional updated recurrent spatial memory state `[B, C_mem, H_b, W_b]` from the final
    /// conditioned evaluation (all ODE substeps read the same incoming `h_{t-1}` so memory advances
    /// exactly once per environment step).
    pub memory: Option<Tensor>,
}

/// Integrate the Rectified Flow ODE from `t = 0` to `t = 1` starting from caller-supplied device-resident
/// Gaussian noise `z0` (`[B, C_z, H_z, W_z]`).
///
/// Delegates to [`sample_next_frame_from_noise_with_memory`] with `memory = None`.
pub fn sample_next_frame_from_noise<W: WorldModel + ?Sized>(
    model: &W,
    context: &Tensor,
    action: &Tensor,
    z0: &Tensor,
    cfg: &SampleConfig,
) -> Result<SampleOutput> {
    sample_next_frame_from_noise_with_memory(model, context, action, z0, None, cfg)
}

/// Integrate the Rectified Flow ODE from `t = 0` to `t = 1` starting from caller-supplied device-resident
/// Gaussian noise `z0` (`[B, C_z, H_z, W_z]`) and optional incoming recurrent spatial memory `memory`
/// (`h_{t-1}`).
///
/// If `cfg.antithetic_mean` is set, the second trajectory starts at the negative
/// of the caller's noise. Both use the same schedule, context, action and memory.
/// Average the raw endpoints before applying any output constraints.
///
/// Every ODE substep reads the same incoming `memory` (`h_{t-1}`), and only the final conditioned
/// evaluation's [`VelocityOutput::memory_out`] is returned as [`SampleOutput::memory`] (`h_t`), so
/// recurrent state advances exactly once per environment step regardless of `cfg.num_steps` or solver.
///
/// Performs **zero host-to-device uploads**: timestep scalars `t_k`, context noise `tau`, and optional CFG
/// null actions are filled purely via device kernels (`Tensor::full_with` / `Tensor::zeros_with`), making
/// the entire multi-step integration directly recordable inside a single [`folo_gpu::ForwardPlans::run_many`].
pub fn sample_next_frame_from_noise_with_memory<W: WorldModel + ?Sized>(
    model: &W,
    context: &Tensor,
    action: &Tensor,
    z0: &Tensor,
    memory: Option<&Tensor>,
    cfg: &SampleConfig,
) -> Result<SampleOutput> {
    let b = validate_sampler_inputs(model, context, z0, cfg, "sample_next_frame")?;
    let (_, _, hz, wz) = z0.dims4()?;

    let device = z0.device();
    let dtype = z0.dtype();
    // Normalize signed `-0.0` to `+0.0` so eager execution matches canonical `ForwardPlans` keys.
    let tau_val = if cfg.context_noise_level == 0.0 { 0.0 } else { cfg.context_noise_level };
    let tau = Tensor::full_with([b], tau_val as f64, dtype, device)?;
    let null_action = if cfg.uses_cfg() {
        Some(make_null_action(&model.config().action, b, action, dtype, device)?)
    } else {
        None
    };

    // Only the action, context and time schedule are shared across trajectories.
    // Each velocity evaluation creates its own CFG pair and its own input stem.
    let repeated = cfg.antithetic_mean
        || cfg.num_steps > 1
        || cfg.solver == OdeSolver::Midpoint
        || null_action.is_some();
    let mut solve = if repeated && !folo_core::is_grad_enabled() {
        model.native_sampler().map(|backbone| (backbone, SolveCache::default()))
    } else {
        None
    };
    // Every evaluation reads the incoming memory, and the last conditioned one returns the next. A custom
    // model may write into the buffer of either while other evaluations of this solve still run.
    let own_memories = repeated && solve.is_none() && !folo_core::is_grad_enabled();
    let mut incoming = memory.filter(|_| own_memories).cloned();
    own_memory(&mut incoming)?;
    let memory = incoming.as_ref().or(memory);
    let own_next_memory = own_memories && (null_action.is_some() || cfg.antithetic_mean);
    let midpoint = cfg.solver == OdeSolver::Midpoint;
    let branches = if null_action.is_some() { 2 } else { 1 };
    let batch_grid = device.is_gpu() && batch_grid_fits(b, cfg.num_steps, midpoint, branches);
    let mut times = Vec::new();
    let mut opposites = false;
    if device.is_gpu()
        && cfg.num_steps <= 8
        && let Some((backbone, cache)) = &mut solve
        && (batch_grid || (b == 1 && (null_action.is_none() || backbone.can_pair(hz, wz))))
    {
        for i in 0..cfg.num_steps {
            let t = cfg.schedule.t_at(i, cfg.num_steps);
            times.push(Tensor::full_with([1], t as f64, dtype, device)?);
            if midpoint {
                let mid = 0.5 * (t + cfg.schedule.t_at(i + 1, cfg.num_steps));
                times.push(Tensor::full_with([1], mid as f64, dtype, device)?);
            }
        }
        // With CFG off, both lanes can advance different trajectories at the
        // same flow time. The auxiliary predictions are averaged only at the
        // final conditioned evaluation. CFG itself already occupies both lanes.
        opposites = b == 1 && cfg.antithetic_mean && null_action.is_none() && backbone.can_pair(hz, wz);
        backbone.prepare(cache, &times, &tau, action, null_action.as_ref(), opposites)?;
    }
    let paired = b == 1 && !times.is_empty() && null_action.is_some();
    let mut eval = |x_t: &Tensor, stage: usize, time: f32, last: bool| -> Result<VelocityOutput> {
        let t = if let Some(t) = times.get(stage) {
            t.broadcast_to([b])?
        } else {
            Tensor::full_with([b], time as f64, dtype, device)?
        };
        let primary;
        let (input, joint) = if opposites {
            primary = x_t.narrow(0, 0, 1)?;
            (&primary, Some(x_t))
        } else {
            (x_t, None)
        };
        let mut pair = (null_action.is_some() && !paired).then(EvaluationCache::default);
        let mut predict = |action: &Tensor, null: bool| {
            if let Some((backbone, cache)) = &mut solve {
                backbone.predict(VelocityRequest {
                    x_t: input,
                    joint,
                    context,
                    t: &t,
                    tau: &tau,
                    action,
                    // Each serial CFG evaluation reads a whole batch of rows.
                    stage: if batch_grid { stage * branches + usize::from(null) } else { stage },
                    memory,
                    need_heads: last && !null,
                    null,
                    solve: Some(cache),
                    pair: pair.as_mut(),
                })
            } else {
                model.predict_velocity_with_memory(x_t, context, &t, &tau, action, memory)
            }
        };
        let mut cond = predict(action, false)?;
        if last && own_next_memory {
            own_memory(&mut cond.memory_out)?;
        }
        let uncond = if paired {
            let null = cond.velocity.narrow(0, 1, 1)?;
            cond.velocity = cond.velocity.narrow(0, 0, 1)?;
            Some(null)
        } else {
            null_action.as_ref().map(|a| predict(a, true).map(|o| o.velocity)).transpose()?
        };
        guide_velocity(x_t, cond, uncond, cfg.cfg_scale, cfg.cfg_rescale)
    };

    let interleaved = midpoint && !times.is_empty();
    if opposites {
        let mut endpoint = {
            let start = Tensor::cat(&[z0.clone(), z0.mul_scalar(-1.)?], 0)?;
            integrate(&start, cfg, interleaved, &mut eval)?
        };
        // The model has already combined the auxiliary outputs. The two
        // states must stay distinct all the way through the final solver step.
        let raw = endpoint.raw_frame;
        endpoint.raw_frame = trajectory_midpoint(&raw.narrow(0, 0, 1)?, &raw.narrow(0, 1, 1)?)?;
        drop(raw);
        return endpoint.finish(cfg, context, model.codec().is_pixel_identity());
    }
    let endpoint = integrate(z0, cfg, interleaved, &mut eval)?;
    let endpoint = if cfg.antithetic_mean {
        endpoint.midpoint(integrate(&z0.mul_scalar(-1.)?, cfg, interleaved, &mut eval)?)?
    } else {
        endpoint
    };
    endpoint.finish(cfg, context, model.codec().is_pixel_identity())
}

// Keep batched projections within 16 rows, the smallest cooperative
// matrix tile. Only the conditioning work changes batch width.
fn batch_grid_fits(batch: usize, steps: usize, midpoint: bool, branches: usize) -> bool {
    let stages = steps.saturating_mul(if midpoint { 2 } else { 1 });
    batch > 1 && batch.saturating_mul(stages).saturating_mul(branches) <= 16
}

#[test]
fn batched_grid_budget_counts_midpoints_and_guidance() {
    assert!(batch_grid_fits(4, 4, false, 1));
    assert!(batch_grid_fits(2, 2, true, 2));
    assert!(!batch_grid_fits(2, 3, true, 2));
    assert!(!batch_grid_fits(2, usize::MAX, true, 2));
    assert!(!batch_grid_fits(1, 2, false, 1));
}

fn integrate(
    z0: &Tensor,
    cfg: &SampleConfig,
    interleaved: bool,
    eval: &mut impl FnMut(&Tensor, usize, f32, bool) -> Result<VelocityOutput>,
) -> Result<OdeEndpoint> {
    let mut x = z0.clone();
    let mut prev: Option<(Tensor, f32)> = None;
    let mut last_reward = None;
    let mut last_done = None;
    let mut last_memory = None;
    for step in 0..cfg.num_steps {
        let t0 = cfg.schedule.t_at(step, cfg.num_steps);
        let t1 = cfg.schedule.t_at(step + 1, cfg.num_steps);
        let dt = t1 - t0;
        let stage = if interleaved { 2 * step } else { step };
        let last = step + 1 == cfg.num_steps;

        let (reward, done_logits, memory_out) = match cfg.solver {
            OdeSolver::Euler => {
                let out = eval(&x, stage, t0, last)?;
                x = x.add(&out.velocity.mul_scalar(dt)?)?;
                (out.reward, out.done_logits, out.memory_out)
            }
            OdeSolver::Midpoint => {
                let x_mid = {
                    let out1 = eval(&x, stage, t0, false)?;
                    x.add(&out1.velocity.mul_scalar(0.5 * dt)?)?
                };
                let out2 = eval(&x_mid, stage + 1, 0.5 * (t0 + t1), last)?;
                drop(x_mid);
                x = x.add(&out2.velocity.mul_scalar(dt)?)?;
                (out2.reward, out2.done_logits, out2.memory_out)
            }
            OdeSolver::Heun => {
                let out1 = eval(&x, stage, t0, last)?;
                let x_pred = x.add(&out1.velocity.mul_scalar(dt)?)?;
                if !last {
                    let out2 = eval(&x_pred, stage + 1, t1, false)?;
                    drop(x_pred);
                    let v_avg = out1.velocity.add(&out2.velocity)?.mul_scalar(0.5 * dt)?;
                    drop(out1);
                    x = x.add(&v_avg)?;
                    (out2.reward, out2.done_logits, out2.memory_out)
                } else {
                    // Final Heun step finishes at t = 1 via explicit Euler (standard EDM Alg. 1).
                    x = x_pred;
                    (out1.reward, out1.done_logits, out1.memory_out)
                }
            }
            OdeSolver::UniPc2 => {
                let VelocityOutput { velocity, reward, done_logits, memory_out } = eval(&x, stage, t0, last)?;
                let ab2 = prev.as_ref().and_then(|(pv, pdt)| {
                    (*pdt > 0.0).then_some(0.5 * (dt / *pdt)).filter(|r| r.is_finite()).map(|r| (pv, r))
                });
                let v_step = if let Some((prev_v, half_ratio)) = ab2 {
                    let dv = velocity.sub(prev_v)?;
                    if last {
                        prev = None;
                    }
                    velocity.add(&dv.mul_scalar(half_ratio)?)?
                } else {
                    velocity.clone()
                };
                x = x.add(&v_step.mul_scalar(dt)?)?;
                if !last {
                    prev = Some((velocity, dt));
                }
                (reward, done_logits, memory_out)
            }
        };
        last_reward = reward;
        last_done = done_logits;
        last_memory = memory_out;
    }

    Ok(OdeEndpoint { raw_frame: x, reward: last_reward, done_logits: last_done, memory: last_memory })
}

/// Sample the next frame using on-device Philox Gaussian noise (`Tensor::randn_on`, or `z0 = 0` when
/// `cfg.deterministic_init` is `true`, leaving `rng` untouched) and [`sample_next_frame_from_noise`].
pub fn sample_next_frame<W: WorldModel + ?Sized>(
    model: &W,
    context: &Tensor,
    action: &Tensor,
    cfg: &SampleConfig,
    rng: &mut Rng,
) -> Result<SampleOutput> {
    sample_next_frame_with_memory(model, context, action, None, cfg, rng)
}

/// Sample the next frame with optional incoming recurrent memory `memory` using on-device Philox
/// Gaussian noise (`Tensor::randn_on`, or `z0 = 0` when `cfg.deterministic_init` is `true`, leaving
/// `rng` untouched) and [`sample_next_frame_from_noise_with_memory`].
pub fn sample_next_frame_with_memory<W: WorldModel + ?Sized>(
    model: &W,
    context: &Tensor,
    action: &Tensor,
    memory: Option<&Tensor>,
    cfg: &SampleConfig,
    rng: &mut Rng,
) -> Result<SampleOutput> {
    cfg.validate_for_codec(model.codec())?;
    let c_z = model.codec().latent_channels();
    let (b, _, h, w) =
        expect_dims!(context, dims4, "sample_next_frame: context must be [B, {}*L, H, W]", c_z)?;
    let z0 = if cfg.deterministic_init {
        Tensor::zeros_with([b, c_z, h, w], context.dtype(), context.device())?
    } else {
        Tensor::randn_on([b, c_z, h, w], 0.0, 1.0, context.dtype(), context.device(), rng)?
    };
    sample_next_frame_from_noise_with_memory(model, context, action, &z0, memory, cfg)
}

fn guide_velocity(
    x: &Tensor,
    mut cond: VelocityOutput,
    uncond: Option<Tensor>,
    cfg_scale: f32,
    cfg_rescale: f32,
) -> Result<VelocityOutput> {
    let Some(uncond) = uncond else {
        if cond.velocity.dtype() != x.dtype() {
            cond.velocity = cond.velocity.to_dtype(x.dtype())?;
        }
        return Ok(cond);
    };
    let blend_cfg = |c: Tensor, u: Tensor| -> Result<Tensor> {
        let delta = c.sub(&u)?;
        drop(c);
        let scaled = delta.mul_scalar(cfg_scale)?;
        drop(delta);
        Ok(u.add(&scaled)?)
    };
    let velocity = if cfg_rescale > 0.0 {
        // Lin et al. (2024) per-sample CFG variance rescaling in F32 with zero host sync.
        let anchored_std = |t: &Tensor| -> Result<Tensor> {
            let anchor = t.narrow(1, 0, 1)?.narrow(2, 0, 1)?.narrow(3, 0, 1)?;
            Ok(t.sub(&anchor)?.var([1, 2, 3], false, true)?.maximum_scalar(0.0)?.sqrt()?)
        };
        let cond_f32 = match_dtype_into(cond.velocity, DType::F32)?;
        let uncond_f32 = match_dtype_into(uncond, DType::F32)?;
        let std_cond = anchored_std(&cond_f32)?;
        let guided_f32 = blend_cfg(cond_f32, uncond_f32)?;
        let std_cfg = anchored_std(&guided_f32)?;
        let eps = Tensor::full_with([1, 1, 1, 1], 1e-6, DType::F32, x.device())?;
        let one = Tensor::full_with([1, 1, 1, 1], 1.0, DType::F32, x.device())?;
        let factor = std_cfg.gt(&eps)?.where_cond(&std_cond.div(&std_cfg.maximum_scalar(1e-6)?)?, &one)?;
        drop((std_cond, std_cfg, eps, one));
        let rescaled = guided_f32.mul(&factor)?;
        drop(factor);
        let blended = if cfg_rescale == 1.0 {
            drop(guided_f32);
            rescaled
        } else {
            let a = rescaled.mul_scalar(cfg_rescale)?;
            drop(rescaled);
            let b = guided_f32.mul_scalar(1.0 - cfg_rescale)?;
            drop(guided_f32);
            a.add(&b)?
        };
        match_dtype_into(blended, x.dtype())?
    } else {
        blend_cfg(match_dtype_into(cond.velocity, x.dtype())?, match_dtype_into(uncond, x.dtype())?)?
    };
    Ok(VelocityOutput {
        velocity,
        reward: cond.reward,
        done_logits: cond.done_logits,
        memory_out: cond.memory_out,
    })
}

fn make_null_action(
    cfg: &WorldActionConfig,
    batch: usize,
    action: &Tensor,
    dtype: DType,
    device: Device,
) -> Result<Tensor> {
    match *cfg {
        WorldActionConfig::Discrete { num_actions } => match action.dims() {
            [b] if *b == batch => Ok(Tensor::full_with([batch], num_actions as f64, DType::U32, device)?),
            [b, l] if *b == batch => {
                Ok(Tensor::full_with([batch, *l], num_actions as f64, DType::U32, device)?)
            }
            dims => Err(WorldError::Invalid(format!(
                "sample_next_frame: discrete action must have shape [{batch}] or [{batch}, L], got {dims:?}"
            ))),
        },
        // Trailing column is `cond_flag = 0.0`, keeping dropped CFG distinct from real zero actions.
        WorldActionConfig::Continuous { dim } => match action.dims() {
            [b, d] if *b == batch && (*d == dim || *d == dim + 1) => {
                Ok(Tensor::zeros_with([batch, dim + 1], dtype, device)?)
            }
            [b, l, d] if *b == batch && (*d == dim || *d == dim + 1) => {
                Ok(Tensor::zeros_with([batch, *l, dim + 1], dtype, device)?)
            }
            dims => Err(WorldError::Invalid(format!(
                "sample_next_frame: continuous action must have shape [{batch}, {dim}|{}] or [{batch}, L, {dim}|{}], got {dims:?}",
                dim + 1,
                dim + 1
            ))),
        },
    }
}
