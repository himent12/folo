//! Device-resident Rectified Flow ODE integrators ([`OdeSolver::Euler`], [`OdeSolver::Midpoint`],
//! [`OdeSolver::Heun`]) with optional classifier-free guidance (CFG) and zero host-to-device uploads inside
//! the ODE loop so multi-step integration compiles into a single [`folo_gpu::ForwardPlans::run_many`] plan.

use folo_api::WorldOdeSolver;
use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor};
use serde::{Deserialize, Serialize};

use crate::config::WorldActionConfig;
use crate::error::{Result, WorldError};
use crate::model::{VelocityOutput, WorldModel};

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
}

impl OdeSolver {
    /// Numeric tag suitable for [`folo_gpu::ForwardPlans`] keys.
    pub const fn plan_tag(self) -> u64 {
        match self {
            Self::Euler => 0,
            Self::Midpoint => 1,
            Self::Heun => 2,
        }
    }

    /// Convert from the wire [`WorldOdeSolver`] enum.
    pub fn from_api(solver: WorldOdeSolver) -> Result<Self> {
        match solver {
            WorldOdeSolver::Euler => Ok(Self::Euler),
            WorldOdeSolver::Midpoint => Ok(Self::Midpoint),
            WorldOdeSolver::Heun => Ok(Self::Heun),
            WorldOdeSolver::Unknown => Err(WorldError::Invalid("unsupported WorldOdeSolver::Unknown".into())),
        }
    }

    /// Convert to the wire [`WorldOdeSolver`] enum.
    pub const fn to_api(self) -> WorldOdeSolver {
        match self {
            Self::Euler => WorldOdeSolver::Euler,
            Self::Midpoint => WorldOdeSolver::Midpoint,
            Self::Heun => WorldOdeSolver::Heun,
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
        if let Self::Shifted(shift) = *self
            && (!shift.is_finite() || shift <= 0.0)
        {
            return Err(WorldError::Invalid(format!(
                "TimeSchedule::Shifted shift must be finite and > 0.0, got {shift}"
            )));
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
#[inline]
pub(crate) fn canonical_f32_bits(v: f32) -> u32 {
    if v == 0.0 { 0.0f32.to_bits() } else { v.to_bits() }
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
}

impl Default for SampleConfig {
    fn default() -> Self {
        Self {
            solver: OdeSolver::Euler,
            num_steps: 4,
            cfg_scale: 1.0,
            context_noise_level: 0.0,
            clamp_output: true,
            schedule: TimeSchedule::Uniform,
            cfg_rescale: 0.0,
            deterministic_init: false,
        }
    }
}

impl SampleConfig {
    /// Construct a [`SampleConfig`] with `solver` and `num_steps`.
    pub fn new(solver: OdeSolver, num_steps: usize) -> Self {
        Self { solver, num_steps, ..Self::default() }
    }

    /// Set the CFG scale (`1.0` disables CFG).
    pub fn with_cfg_scale(mut self, cfg_scale: f32) -> Self {
        self.cfg_scale = cfg_scale;
        self
    }

    /// Set the inference context noise conditioning level `tau`.
    pub fn with_context_noise_level(mut self, tau: f32) -> Self {
        self.context_noise_level = tau;
        self
    }

    /// Set the flow-time discretization [`TimeSchedule`].
    pub fn with_schedule(mut self, schedule: TimeSchedule) -> Self {
        self.schedule = schedule;
        self
    }

    /// Set the CFG variance-rescaling strength `phi` in `[0.0, 1.0]` (`0.0` disables rescaling).
    pub fn with_cfg_rescale(mut self, cfg_rescale: f32) -> Self {
        self.cfg_rescale = cfg_rescale;
        self
    }

    /// Enable or disable deterministic zero-noise initialization (`z0 = 0` at `t = 0`).
    pub fn with_deterministic_init(mut self, deterministic_init: bool) -> Self {
        self.deterministic_init = deterministic_init;
        self
    }

    /// Validate all fields.
    pub fn validate(&self) -> Result<()> {
        if self.num_steps == 0 {
            return Err(WorldError::Invalid("SampleConfig::num_steps must be >= 1".into()));
        }
        if !self.cfg_scale.is_finite() || self.cfg_scale < 0.0 {
            return Err(WorldError::Invalid(format!(
                "SampleConfig::cfg_scale must be finite and >= 0.0, got {}",
                self.cfg_scale
            )));
        }
        if !self.context_noise_level.is_finite() || !(0.0..=1.0).contains(&self.context_noise_level) {
            return Err(WorldError::Invalid(format!(
                "SampleConfig::context_noise_level must be finite and in [0.0, 1.0], got {}",
                self.context_noise_level
            )));
        }
        self.schedule.validate()?;
        if !self.cfg_rescale.is_finite() || !(0.0..=1.0).contains(&self.cfg_rescale) {
            return Err(WorldError::Invalid(format!(
                "SampleConfig::cfg_rescale must be finite and in [0.0, 1.0], got {}",
                self.cfg_rescale
            )));
        }
        Ok(())
    }

    /// True if classifier-free guidance requires an unconditioned pass.
    #[inline]
    pub fn uses_cfg(&self) -> bool {
        (self.cfg_scale - 1.0).abs() > 1e-6
    }
}

/// Device-resident output of one ODE sampling pass.
#[derive(Debug, Clone)]
pub struct SampleOutput {
    /// Sampled next frame/latent `[B, C_z, H, W]` (clamped to `[-1.0, 1.0]` when `clamp_output` is set
    /// and the model uses the pixel identity codec).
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
    cfg.validate()?;
    let c_z = model.codec().latent_channels();
    if c_z != model.config().latent_channels {
        return Err(WorldError::Invalid(format!(
            "sample_next_frame: codec latent_channels ({c_z}) != model.config().latent_channels ({})",
            model.config().latent_channels
        )));
    }
    if model.config().latent_space && model.codec().is_pixel_identity() {
        return Err(WorldError::Invalid(
            "sample_next_frame: latent-space model (latent_space=true) cannot run with PixelIdentityCodec; pair it with a SpatialCodec via LatentFlowWorldModel".into(),
        ));
    }
    let expected_ctx_c = c_z * model.config().context_len;
    let (b, cz, hz, wz) = z0.dims4().map_err(|_| {
        WorldError::Invalid(format!("sample_next_frame: z0 must be [B, {c_z}, H, W], got {:?}", z0.dims()))
    })?;
    if cz != c_z {
        return Err(WorldError::Invalid(format!(
            "sample_next_frame: z0 must have {c_z} latent channels, got {cz}"
        )));
    }
    let (bc, cc, hc, wc) = context.dims4().map_err(|_| {
        WorldError::Invalid(format!(
            "sample_next_frame: context must be [B, {expected_ctx_c}, H, W], got {:?}",
            context.dims()
        ))
    })?;
    if (bc, cc, hc, wc) != (b, expected_ctx_c, hz, wz) {
        return Err(WorldError::Invalid(format!(
            "sample_next_frame: z0 [{b}, {c_z}, {hz}, {wz}] incompatible with context [{bc}, {cc}, {hc}, {wc}] (expected {expected_ctx_c} context channels)"
        )));
    }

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

    let mut x = z0.clone();
    let mut last_reward = None;
    let mut last_done = None;
    let mut last_memory = None;

    for step in 0..cfg.num_steps {
        let t0 = cfg.schedule.t_at(step, cfg.num_steps);
        let t1 = cfg.schedule.t_at(step + 1, cfg.num_steps);
        let dt = t1 - t0;
        let t0_tensor = Tensor::full_with([b], t0 as f64, dtype, device)?;

        match cfg.solver {
            OdeSolver::Euler => {
                let out = eval_velocity(
                    model,
                    &x,
                    context,
                    &t0_tensor,
                    &tau,
                    action,
                    null_action.as_ref(),
                    memory,
                    cfg.cfg_scale,
                    cfg.cfg_rescale,
                )?;
                x = x.add(&out.velocity.mul_scalar(dt)?)?;
                last_reward = out.reward;
                last_done = out.done_logits;
                last_memory = out.memory_out;
            }
            OdeSolver::Midpoint => {
                let out1 = eval_velocity(
                    model,
                    &x,
                    context,
                    &t0_tensor,
                    &tau,
                    action,
                    null_action.as_ref(),
                    memory,
                    cfg.cfg_scale,
                    cfg.cfg_rescale,
                )?;
                let x_mid = x.add(&out1.velocity.mul_scalar(0.5 * dt)?)?;
                let t_mid = Tensor::full_with([b], (0.5 * (t0 + t1)) as f64, dtype, device)?;
                let out2 = eval_velocity(
                    model,
                    &x_mid,
                    context,
                    &t_mid,
                    &tau,
                    action,
                    null_action.as_ref(),
                    memory,
                    cfg.cfg_scale,
                    cfg.cfg_rescale,
                )?;
                x = x.add(&out2.velocity.mul_scalar(dt)?)?;
                last_reward = out2.reward;
                last_done = out2.done_logits;
                last_memory = out2.memory_out;
            }
            OdeSolver::Heun => {
                let out1 = eval_velocity(
                    model,
                    &x,
                    context,
                    &t0_tensor,
                    &tau,
                    action,
                    null_action.as_ref(),
                    memory,
                    cfg.cfg_scale,
                    cfg.cfg_rescale,
                )?;
                let x_pred = x.add(&out1.velocity.mul_scalar(dt)?)?;
                if step + 1 < cfg.num_steps {
                    let t1_tensor = Tensor::full_with([b], t1 as f64, dtype, device)?;
                    let out2 = eval_velocity(
                        model,
                        &x_pred,
                        context,
                        &t1_tensor,
                        &tau,
                        action,
                        null_action.as_ref(),
                        memory,
                        cfg.cfg_scale,
                        cfg.cfg_rescale,
                    )?;
                    let v_avg = out1.velocity.add(&out2.velocity)?.mul_scalar(0.5 * dt)?;
                    x = x.add(&v_avg)?;
                    last_reward = out2.reward;
                    last_done = out2.done_logits;
                    last_memory = out2.memory_out;
                } else {
                    // Final Heun step finishes at t = 1 via explicit Euler (standard EDM Alg. 1).
                    x = x_pred;
                    last_reward = out1.reward;
                    last_done = out1.done_logits;
                    last_memory = out1.memory_out;
                }
            }
        }
    }

    let should_clamp = cfg.clamp_output && model.codec().is_pixel_identity();
    let (frame, raw_frame) = if should_clamp { (x.clamp(-1.0, 1.0)?, x) } else { (x.clone(), x) };
    Ok(SampleOutput { frame, raw_frame, reward: last_reward, done_logits: last_done, memory: last_memory })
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
    cfg.validate()?;
    let c_z = model.codec().latent_channels();
    let (b, _, h, w) = context.dims4().map_err(|_| {
        WorldError::Invalid(format!(
            "sample_next_frame: context must be [B, {}*L, H, W], got {:?}",
            c_z,
            context.dims()
        ))
    })?;
    let z0 = if cfg.deterministic_init {
        Tensor::zeros_with([b, c_z, h, w], context.dtype(), context.device())?
    } else {
        Tensor::randn_on([b, c_z, h, w], 0.0, 1.0, context.dtype(), context.device(), rng)?
    };
    sample_next_frame_from_noise_with_memory(model, context, action, &z0, memory, cfg)
}

#[allow(clippy::too_many_arguments)]
fn eval_velocity<W: WorldModel + ?Sized>(
    model: &W,
    x: &Tensor,
    context: &Tensor,
    t: &Tensor,
    tau: &Tensor,
    action: &Tensor,
    null_action: Option<&Tensor>,
    memory: Option<&Tensor>,
    cfg_scale: f32,
    cfg_rescale: f32,
) -> Result<VelocityOutput> {
    let mut cond = model.predict_velocity_with_memory(x, context, t, tau, action, memory)?;
    let Some(null_act) = null_action else {
        if cond.velocity.dtype() != x.dtype() {
            cond.velocity = cond.velocity.to_dtype(x.dtype())?;
        }
        return Ok(cond);
    };
    let uncond = model.predict_velocity_with_memory(x, context, t, tau, null_act, memory)?;
    let velocity = if cfg_rescale > 0.0 {
        // Lin et al. (2024) per-sample CFG variance rescaling in F32 with zero host sync.
        // Promote before forming the guided velocity so F16 guidance cannot overflow before
        // rescaling brings the magnitude back into range.
        let cond_f32 = if cond.velocity.dtype() == DType::F32 {
            cond.velocity
        } else {
            cond.velocity.to_dtype(DType::F32)?
        };
        let uncond_f32 = if uncond.velocity.dtype() == DType::F32 {
            uncond.velocity
        } else {
            uncond.velocity.to_dtype(DType::F32)?
        };
        let guided_f32 = uncond_f32.add(&cond_f32.sub(&uncond_f32)?.mul_scalar(cfg_scale)?)?;
        // Anchor each sample to its first element before variance reduction so exactly constant
        // fields reduce to 0.0 without F32 summation roundoff crossing the epsilon threshold.
        let anchor_cond = cond_f32.narrow(1, 0, 1)?.narrow(2, 0, 1)?.narrow(3, 0, 1)?;
        let anchor_cfg = guided_f32.narrow(1, 0, 1)?.narrow(2, 0, 1)?.narrow(3, 0, 1)?;
        let std_cond =
            cond_f32.sub(&anchor_cond)?.var([1, 2, 3], false, true)?.maximum_scalar(0.0)?.sqrt()?;
        let std_cfg =
            guided_f32.sub(&anchor_cfg)?.var([1, 2, 3], false, true)?.maximum_scalar(0.0)?.sqrt()?;
        let eps = Tensor::full_with([1, 1, 1, 1], 1e-6, DType::F32, x.device())?;
        let one = Tensor::full_with([1, 1, 1, 1], 1.0, DType::F32, x.device())?;
        let has_var = std_cfg.gt(&eps)?;
        let raw_factor = std_cond.div(&std_cfg.maximum_scalar(1e-6)?)?;
        let factor = has_var.where_cond(&raw_factor, &one)?;
        let rescaled = guided_f32.mul(&factor)?;
        let blended = if cfg_rescale == 1.0 {
            rescaled
        } else {
            rescaled.mul_scalar(cfg_rescale)?.add(&guided_f32.mul_scalar(1.0 - cfg_rescale)?)?
        };
        if blended.dtype() == x.dtype() { blended } else { blended.to_dtype(x.dtype())? }
    } else {
        let cond_v = if cond.velocity.dtype() == x.dtype() {
            cond.velocity
        } else {
            cond.velocity.to_dtype(x.dtype())?
        };
        let uncond_v = if uncond.velocity.dtype() == x.dtype() {
            uncond.velocity
        } else {
            uncond.velocity.to_dtype(x.dtype())?
        };
        uncond_v.add(&cond_v.sub(&uncond_v)?.mul_scalar(cfg_scale)?)?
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
