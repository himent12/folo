//! Device-resident Rectified Flow ODE sampler for [`OmniModel`] extracting
//! [`OmniPerceptionContext`] **ONCE** per environment step outside the ODE substep loop and
//! emitting [`FuturePyramid`] on the final conditioned evaluation.
//!
//! Performs zero host-to-device uploads inside the ODE loop so multi-step integration compiles into
//! a single [`folo_gpu::ForwardPlans::run_many`] command list on GPU.

use folo_core::{DType, Device, Tensor};
use folo_world::{OdeSolver, SampleConfig, WorldActionConfig};

use crate::error::{OmniError, Result};
use crate::model::{FuturePyramid, OmniPerceptionContext, OmniVelocityOutput};

use super::OmniModel;

/// Device-resident output of one [`sample_next_frame_omni`] ODE integration pass.
#[derive(Debug, Clone)]
pub struct OmniSampleOutput {
    /// Sampled next frame/latent `[B, C_z, H_op, W_op]` (clamped to `[-1.0, 1.0]` when
    /// `cfg.clamp_output` is set and the model uses the pixel identity codec).
    pub frame: Tensor,
    /// Pre-clamp ODE output `[B, C_z, H_op, W_op]` preserving non-finites for divergence checks.
    pub raw_frame: Tensor,
    /// Optional symlog reward `[B, 1]` from the final conditioned evaluation.
    pub reward: Option<Tensor>,
    /// Optional 2-class done logits `[B, 2]` (`[running, done]`) from the final conditioned evaluation.
    pub done_logits: Option<Tensor>,
    /// Optional updated recurrent spatial memory `[B, C_mem, H_op/8, W_op/8]` from the final
    /// conditioned evaluation (all ODE substeps read the same incoming `h_{t-1}`).
    pub memory: Option<Tensor>,
    /// Optional World → Vision [`FuturePyramid`] emitted on the final conditioned evaluation when
    /// `emit_future == true`.
    pub future_pyramid: Option<FuturePyramid>,
}

/// Integrate the Rectified Flow ODE from `t = 0` to `t = 1` starting from device-resident `z0`
/// (`[B, C_z, H_op, W_op]`), extracting [`OmniPerceptionContext`] **ONCE** outside the ODE loop
/// (or reusing caller-supplied `cached_ctx`) and emitting [`FuturePyramid`] only on the final
/// conditioned ODE evaluation when `emit_future == true`.
///
/// Supports `Euler`, `Midpoint`, and `Heun` solvers, `Uniform` / `Shifted` / `Cosine` schedules,
/// classifier-free guidance (`cfg_scale`), and Lin et al. (2024) per-sample CFG variance rescaling
/// (`cfg_rescale`), matching [`folo_world::sample_next_frame_from_noise_with_memory`] numerically.
#[allow(clippy::too_many_arguments)]
pub fn sample_next_frame_omni<M: OmniModel + ?Sized>(
    model: &M,
    context: &Tensor,
    action: &Tensor,
    z0: &Tensor,
    memory: Option<&Tensor>,
    cached_ctx: Option<&OmniPerceptionContext>,
    cfg: &SampleConfig,
    emit_future: bool,
) -> Result<OmniSampleOutput> {
    Ok(sample_next_frame_omni_cached(model, context, action, z0, memory, cached_ctx, None, cfg, emit_future)?
        .0)
}

/// Internal variant of [`sample_next_frame_omni`] accepting an optional cached `prev_n3`
/// (`[B, neck_c3, H/8, W/8]`) to avoid re-encoding `c_prev` on consecutive rollout steps and
/// returning `(OmniSampleOutput, next_prev_n3)` so engines can carry `n3(c_last)` forward inside
/// a single [`folo_gpu::ForwardPlans::run_many`] command list.
#[allow(clippy::too_many_arguments)]
pub(crate) fn sample_next_frame_omni_cached<M: OmniModel + ?Sized>(
    model: &M,
    context: &Tensor,
    action: &Tensor,
    z0: &Tensor,
    memory: Option<&Tensor>,
    cached_ctx: Option<&OmniPerceptionContext>,
    prev_n3: Option<&Tensor>,
    cfg: &SampleConfig,
    emit_future: bool,
) -> Result<(OmniSampleOutput, Option<Tensor>)> {
    cfg.validate()?;
    let codec = model.codec();
    let c_z = codec.latent_channels();
    let world_cfg = model.config();
    if c_z != world_cfg.latent_channels {
        return Err(OmniError::Invalid(format!(
            "sample_next_frame_omni: codec latent_channels ({c_z}) != model.config().latent_channels ({})",
            world_cfg.latent_channels
        )));
    }
    if world_cfg.latent_space && codec.is_pixel_identity() {
        return Err(OmniError::Invalid(
            "sample_next_frame_omni: latent-space model cannot run with PixelIdentityCodec; pair it with WorldVae via LatentOmniModel".into(),
        ));
    }

    let expected_ctx_c = c_z * world_cfg.context_len;
    let (b, cz, hz, wz) = z0.dims4().map_err(|_| {
        OmniError::Invalid(format!(
            "sample_next_frame_omni: z0 must be [B, {c_z}, H, W], got {:?}",
            z0.dims()
        ))
    })?;
    if cz != c_z {
        return Err(OmniError::Invalid(format!(
            "sample_next_frame_omni: z0 must have {c_z} latent channels, got {cz}"
        )));
    }
    let (bc, cc, hc, wc) = context.dims4().map_err(|_| {
        OmniError::Invalid(format!(
            "sample_next_frame_omni: context must be [B, {expected_ctx_c}, H, W], got {:?}",
            context.dims()
        ))
    })?;
    if (bc, cc, hc, wc) != (b, expected_ctx_c, hz, wz) {
        return Err(OmniError::Invalid(format!(
            "sample_next_frame_omni: z0 [{b}, {c_z}, {hz}, {wz}] incompatible with context [{bc}, {cc}, {hc}, {wc}] (expected {expected_ctx_c} context channels)"
        )));
    }

    let omni = model.omni_model();
    // Extract perception context ONCE outside the ODE substep loop when `object_prior` is enabled
    // and caller did not already provide a cached context. When `prev_n3` is supplied, only
    // `c_last` (`B` frames instead of `2*B`) is encoded.
    let owned_ctx;
    let step_ctx: Option<&OmniPerceptionContext> = if omni.object_prior.is_some() {
        match cached_ctx {
            Some(c) => Some(c),
            None => {
                owned_ctx = omni.extract_perception_context_with_prev_n3(context, prev_n3)?;
                Some(&owned_ctx)
            }
        }
    } else {
        None
    };
    let next_prev_n3 = if world_cfg.context_len >= 2 { step_ctx.map(|c| c.n3.clone()) } else { None };

    let device = z0.device();
    let dtype = z0.dtype();
    let tau_val = if cfg.context_noise_level == 0.0 { 0.0 } else { cfg.context_noise_level };
    let tau = Tensor::full_with([b], tau_val as f64, dtype, device)?;
    let null_action = if cfg.uses_cfg() {
        Some(make_null_action(&world_cfg.action, b, action, dtype, device)?)
    } else {
        None
    };

    let mut x = z0.clone();
    let mut last_reward = None;
    let mut last_done = None;
    let mut last_memory = None;
    let mut last_future = None;

    for step in 0..cfg.num_steps {
        let is_last_step = step + 1 == cfg.num_steps;
        let t0 = cfg.schedule.t_at(step, cfg.num_steps);
        let t1 = cfg.schedule.t_at(step + 1, cfg.num_steps);
        let dt = t1 - t0;
        let t0_tensor = Tensor::full_with([b], t0 as f64, dtype, device)?;

        match cfg.solver {
            OdeSolver::Euler => {
                let out = eval_velocity_omni(
                    omni,
                    &x,
                    context,
                    &t0_tensor,
                    &tau,
                    action,
                    null_action.as_ref(),
                    memory,
                    step_ctx,
                    cfg.cfg_scale,
                    cfg.cfg_rescale,
                    emit_future && is_last_step,
                )?;
                x = x.add(&out.velocity.mul_scalar(dt)?)?;
                last_reward = out.reward;
                last_done = out.done_logits;
                last_memory = out.memory_out;
                last_future = out.future_pyramid;
            }
            OdeSolver::Midpoint => {
                let out1 = eval_velocity_omni(
                    omni,
                    &x,
                    context,
                    &t0_tensor,
                    &tau,
                    action,
                    null_action.as_ref(),
                    memory,
                    step_ctx,
                    cfg.cfg_scale,
                    cfg.cfg_rescale,
                    false,
                )?;
                let x_mid = x.add(&out1.velocity.mul_scalar(0.5 * dt)?)?;
                let t_mid = Tensor::full_with([b], (0.5 * (t0 + t1)) as f64, dtype, device)?;
                let out2 = eval_velocity_omni(
                    omni,
                    &x_mid,
                    context,
                    &t_mid,
                    &tau,
                    action,
                    null_action.as_ref(),
                    memory,
                    step_ctx,
                    cfg.cfg_scale,
                    cfg.cfg_rescale,
                    emit_future && is_last_step,
                )?;
                x = x.add(&out2.velocity.mul_scalar(dt)?)?;
                last_reward = out2.reward;
                last_done = out2.done_logits;
                last_memory = out2.memory_out;
                last_future = out2.future_pyramid;
            }
            OdeSolver::Heun => {
                let out1 = eval_velocity_omni(
                    omni,
                    &x,
                    context,
                    &t0_tensor,
                    &tau,
                    action,
                    null_action.as_ref(),
                    memory,
                    step_ctx,
                    cfg.cfg_scale,
                    cfg.cfg_rescale,
                    emit_future && is_last_step,
                )?;
                let x_pred = x.add(&out1.velocity.mul_scalar(dt)?)?;
                if !is_last_step {
                    let t1_tensor = Tensor::full_with([b], t1 as f64, dtype, device)?;
                    let out2 = eval_velocity_omni(
                        omni,
                        &x_pred,
                        context,
                        &t1_tensor,
                        &tau,
                        action,
                        null_action.as_ref(),
                        memory,
                        step_ctx,
                        cfg.cfg_scale,
                        cfg.cfg_rescale,
                        false,
                    )?;
                    let v_avg = out1.velocity.add(&out2.velocity)?.mul_scalar(0.5 * dt)?;
                    x = x.add(&v_avg)?;
                    last_reward = out2.reward;
                    last_done = out2.done_logits;
                    last_memory = out2.memory_out;
                    last_future = out2.future_pyramid;
                } else {
                    // Final Heun step finishes at t = 1 via explicit Euler (EDM Alg. 1).
                    x = x_pred;
                    last_reward = out1.reward;
                    last_done = out1.done_logits;
                    last_memory = out1.memory_out;
                    last_future = out1.future_pyramid;
                }
            }
        }
    }

    let should_clamp = cfg.clamp_output && codec.is_pixel_identity();
    let (frame, raw_frame) = if should_clamp { (x.clamp(-1.0, 1.0)?, x) } else { (x.clone(), x) };
    Ok((
        OmniSampleOutput {
            frame,
            raw_frame,
            reward: last_reward,
            done_logits: last_done,
            memory: last_memory,
            future_pyramid: last_future,
        },
        next_prev_n3,
    ))
}

#[allow(clippy::too_many_arguments)]
fn eval_velocity_omni(
    omni: &crate::model::FoloOmniModel,
    x: &Tensor,
    context: &Tensor,
    t: &Tensor,
    tau: &Tensor,
    action: &Tensor,
    null_action: Option<&Tensor>,
    memory: Option<&Tensor>,
    cached_ctx: Option<&OmniPerceptionContext>,
    cfg_scale: f32,
    cfg_rescale: f32,
    emit_future: bool,
) -> Result<OmniVelocityOutput> {
    let mut cond = omni.predict_velocity_omni(x, context, t, tau, action, memory, cached_ctx, emit_future)?;
    let Some(null_act) = null_action else {
        if cond.velocity.dtype() != x.dtype() {
            cond.velocity = cond.velocity.to_dtype(x.dtype())?;
        }
        return Ok(cond);
    };
    let uncond = omni.predict_velocity_omni(x, context, t, tau, null_act, memory, cached_ctx, false)?;
    let velocity = if cfg_rescale > 0.0 {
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
    Ok(OmniVelocityOutput {
        velocity,
        reward: cond.reward,
        done_logits: cond.done_logits,
        memory_out: cond.memory_out,
        future_pyramid: cond.future_pyramid,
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
            dims => Err(OmniError::Invalid(format!(
                "sample_next_frame_omni: discrete action must have shape [{batch}] or [{batch}, L], got {dims:?}"
            ))),
        },
        WorldActionConfig::Continuous { dim } => match action.dims() {
            [b, d] if *b == batch && (*d == dim || *d == dim + 1) => {
                Ok(Tensor::zeros_with([batch, dim + 1], dtype, device)?)
            }
            [b, l, d] if *b == batch && (*d == dim || *d == dim + 1) => {
                Ok(Tensor::zeros_with([batch, *l, dim + 1], dtype, device)?)
            }
            dims => Err(OmniError::Invalid(format!(
                "sample_next_frame_omni: continuous action must have shape [{batch}, {dim}|{}] or [{batch}, L, {dim}|{}], got {dims:?}",
                dim + 1,
                dim + 1
            ))),
        },
    }
}
