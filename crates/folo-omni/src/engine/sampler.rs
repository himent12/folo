//! Device-resident Rectified Flow ODE sampler for [`OmniModel`] extracting
//! [`OmniPerceptionContext`] **ONCE** per environment step outside the ODE substep loop and
//! emitting [`FuturePyramid`] at the last conditioned ODE evaluation with `t <= 0.5`.
//!
//! Performs zero host-to-device uploads inside the ODE loop so multi-step integration compiles into
//! a single [`folo_gpu::ForwardPlans::run_many`] command list on GPU.

use folo_core::{DType, Device, Tensor};
use folo_world::{OdeSolver, SampleConfig, WorldActionConfig};

use crate::error::{OmniError, Result};
use crate::model::{FuturePyramid, OmniPerceptionContext, OmniVelocityOutput, PreparedObjectPrior};

use super::OmniModel;
use super::helpers::tile_batch;

/// Maximum ODE flow time `t` at which [`sample_next_frame_omni`] emits [`FuturePyramid`].
///
/// Aligns multi-step ODE inference (`num_steps = 4, 8`, etc.) with the dense low-`t` (`t <= 0.5`,
/// ~77% of logit-normal flow samples) flow-time conditioning regime of `OmniObjective` instead of
/// the sparse `t > 0.5` tail, keeping both newly trained and legacy checkpoints within the trained
/// `t <= 0.5` timestep range with zero extra ODE evaluations.
const FUTURE_PYRAMID_MAX_T: f32 = 0.5;
const FUTURE_PYRAMID_T_EPS: f32 = 1e-6;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EvalStage {
    First,
    Second,
}

/// Select the single `(step, stage)` conditioned ODE evaluation that emits [`FuturePyramid`]:
/// the last conditioned evaluation whose flow time satisfies `t <= FUTURE_PYRAMID_MAX_T`
/// (with a tiny `1e-6` tolerance so exact `0.5` grid points are always included).
///
/// For `Heun`, any interior corrector evaluation at `t1 <= 0.5` is immediately followed by
/// `step + 1` stage 1 at `t0 == t1` using the 2nd-order corrected state, so `Heun` always selects
/// `EvalStage::First` just like `Euler`.
///
/// Because `t_at(0, num_steps) == 0.0 <= 0.5`, `(0, EvalStage::First)` is always a valid fallback.
fn select_future_pyramid_eval(cfg: &SampleConfig) -> (usize, EvalStage) {
    let limit = FUTURE_PYRAMID_MAX_T + FUTURE_PYRAMID_T_EPS;
    let mut chosen = (0usize, EvalStage::First);
    for step in 0..cfg.num_steps {
        let t0 = cfg.schedule.t_at(step, cfg.num_steps);
        let t1 = cfg.schedule.t_at(step + 1, cfg.num_steps);
        match cfg.solver {
            OdeSolver::Euler | OdeSolver::Heun => {
                if t0 <= limit {
                    chosen = (step, EvalStage::First);
                }
            }
            OdeSolver::Midpoint => {
                if t0 <= limit {
                    chosen = (step, EvalStage::First);
                }
                let t_mid = 0.5 * (t0 + t1);
                if t_mid <= limit {
                    chosen = (step, EvalStage::Second);
                }
            }
        }
    }
    chosen
}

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
    /// Optional World → Vision [`FuturePyramid`] emitted on the last conditioned ODE evaluation
    /// with `t <= 0.5` when `emit_future == true`.
    pub future_pyramid: Option<FuturePyramid>,
}

/// Integrate the Rectified Flow ODE from `t = 0` to `t = 1` starting from device-resident `z0`
/// (`[B, C_z, H_op, W_op]`), extracting [`OmniPerceptionContext`] **ONCE** outside the ODE loop
/// (or reusing caller-supplied `cached_ctx`) and emitting [`FuturePyramid`] once on the last
/// conditioned ODE evaluation with `t <= 0.5` when `emit_future == true` (zero extra ODE evals).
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
    Ok(sample_next_frame_omni_cached(
        model,
        context,
        action,
        z0,
        memory,
        cached_ctx,
        None,
        cfg,
        emit_future,
        false,
    )?
    .0)
}

fn validate_sampler_inputs<M: OmniModel + ?Sized>(
    model: &M,
    context: &Tensor,
    z0: &Tensor,
    cfg: &SampleConfig,
) -> Result<usize> {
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
    Ok(b)
}

/// Internal variant of [`sample_next_frame_omni`] accepting an optional cached `prev_n3`
/// (`[B, neck_c3, H/8, W/8]`) and `broadcast_root` flag (when all `B > 1` rows of `context` and
/// `prev_n3` are identical broadcast copies, perception + `ObjectPriorInjector` + grounding run
/// ONCE at `B = 1` and tile across `B`), returning `(OmniSampleOutput, next_prev_n3)`.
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
    broadcast_root: bool,
) -> Result<(OmniSampleOutput, Option<Tensor>)> {
    sample_next_frame_omni_cached_opts(
        model,
        context,
        action,
        z0,
        memory,
        cached_ctx,
        prev_n3,
        cfg,
        emit_future,
        broadcast_root,
        true,
    )
}

/// Internal variant of [`sample_next_frame_omni_cached`] with an explicit `compute_reward_done`
/// flag so callers that discard reward/done outputs (such as 1-step PSNR validation) skip
/// [`crate::OmniRewardDoneHead`] and its object-prior grounding projection completely.
#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn sample_next_frame_omni_opts<M: OmniModel + ?Sized>(
    model: &M,
    context: &Tensor,
    action: &Tensor,
    z0: &Tensor,
    memory: Option<&Tensor>,
    cached_ctx: Option<&OmniPerceptionContext>,
    prev_n3: Option<&Tensor>,
    cfg: &SampleConfig,
    emit_future: bool,
    compute_reward_done: bool,
) -> Result<(OmniSampleOutput, Option<Tensor>)> {
    sample_next_frame_omni_cached_opts(
        model,
        context,
        action,
        z0,
        memory,
        cached_ctx,
        prev_n3,
        cfg,
        emit_future,
        false,
        compute_reward_done,
    )
}

#[allow(clippy::too_many_arguments)]
fn sample_next_frame_omni_cached_opts<M: OmniModel + ?Sized>(
    model: &M,
    context: &Tensor,
    action: &Tensor,
    z0: &Tensor,
    memory: Option<&Tensor>,
    cached_ctx: Option<&OmniPerceptionContext>,
    prev_n3: Option<&Tensor>,
    cfg: &SampleConfig,
    emit_future: bool,
    broadcast_root: bool,
    compute_reward_done: bool,
) -> Result<(OmniSampleOutput, Option<Tensor>)> {
    let b = validate_sampler_inputs(model, context, z0, cfg)?;
    let omni = model.omni_model();
    let world_cfg = model.config();
    let want_grounding = compute_reward_done && omni.dynamics.has_reward_done();

    let (prepared_prior, next_prev_n3): (Option<PreparedObjectPrior>, Option<Tensor>) =
        if omni.object_prior.is_some() {
            match cached_ctx {
                Some(c) => {
                    let prior = omni.prepare_object_prior(c, want_grounding)?;
                    let np3 = (world_cfg.context_len >= 2).then(|| c.n3.clone());
                    (prior, np3)
                }
                None if broadcast_root && b > 1 => {
                    let ctx_1 = context.narrow(0, 0, 1)?;
                    let pn3_1 = prev_n3.map(|p| p.narrow(0, 0, 1)).transpose()?;
                    let pctx_1 = omni.extract_perception_context_with_prev_n3(&ctx_1, pn3_1.as_ref())?;
                    let prior_1 = omni.prepare_object_prior(&pctx_1, want_grounding)?;
                    let np3 =
                        if world_cfg.context_len >= 2 { Some(tile_batch(&pctx_1.n3, b)?) } else { None };
                    drop(pctx_1);
                    let tiled_prior = match prior_1 {
                        Some(p) => Some(PreparedObjectPrior {
                            spatial: tile_batch(&p.spatial, b)?,
                            cond: tile_batch(&p.cond, b)?,
                            grounding: p.grounding.as_ref().map(|g| tile_batch(g, b)).transpose()?,
                        }),
                        None => None,
                    };
                    (tiled_prior, np3)
                }
                None => {
                    let pctx = omni.extract_perception_context_with_prev_n3(context, prev_n3)?;
                    let prior = omni.prepare_object_prior(&pctx, want_grounding)?;
                    let np3 = (world_cfg.context_len >= 2).then_some(pctx.n3);
                    (prior, np3)
                }
            }
        } else {
            (None, None)
        };

    let sampled = sample_next_frame_omni_prepared_opts(
        model,
        context,
        action,
        z0,
        memory,
        prepared_prior.as_ref(),
        cfg,
        emit_future,
        compute_reward_done,
    )?;
    Ok((sampled, next_prev_n3))
}

/// Core ODE integrator consuming an already-computed [`PreparedObjectPrior`] (zero redundant
/// `ObjectPriorInjector` or `OmniRewardDoneHead` passes across substeps and CFG evaluations).
#[allow(clippy::too_many_arguments)]
pub(crate) fn sample_next_frame_omni_prepared<M: OmniModel + ?Sized>(
    model: &M,
    context: &Tensor,
    action: &Tensor,
    z0: &Tensor,
    memory: Option<&Tensor>,
    prepared_prior: Option<&PreparedObjectPrior>,
    cfg: &SampleConfig,
    emit_future: bool,
) -> Result<OmniSampleOutput> {
    sample_next_frame_omni_prepared_opts(
        model,
        context,
        action,
        z0,
        memory,
        prepared_prior,
        cfg,
        emit_future,
        true,
    )
}

#[allow(clippy::too_many_arguments)]
fn sample_next_frame_omni_prepared_opts<M: OmniModel + ?Sized>(
    model: &M,
    context: &Tensor,
    action: &Tensor,
    z0: &Tensor,
    memory: Option<&Tensor>,
    prepared_prior: Option<&PreparedObjectPrior>,
    cfg: &SampleConfig,
    emit_future: bool,
    compute_reward_done: bool,
) -> Result<OmniSampleOutput> {
    let b = validate_sampler_inputs(model, context, z0, cfg)?;
    let codec = model.codec();
    let world_cfg = model.config();

    let omni = model.omni_model();
    let device = z0.device();
    let dtype = z0.dtype();
    let tau_val = if cfg.context_noise_level == 0.0 { 0.0 } else { cfg.context_noise_level };
    let tau = Tensor::full_with([b], tau_val as f64, dtype, device)?;
    let null_action = if cfg.uses_cfg() {
        Some(make_null_action(&world_cfg.action, b, action, dtype, device)?)
    } else {
        None
    };

    let future_eval = select_future_pyramid_eval(cfg);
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
        let emit_first = emit_future && future_eval == (step, EvalStage::First);
        let emit_second = emit_future && future_eval == (step, EvalStage::Second);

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
                    prepared_prior,
                    cfg.cfg_scale,
                    cfg.cfg_rescale,
                    emit_first,
                    compute_reward_done && is_last_step,
                )?;
                let step_v = if dt == 1.0 { out.velocity } else { out.velocity.mul_scalar(dt)? };
                x = x.add(&step_v)?;
                if is_last_step {
                    last_reward = out.reward;
                    last_done = out.done_logits;
                    last_memory = out.memory_out;
                }
                if out.future_pyramid.is_some() {
                    last_future = out.future_pyramid;
                }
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
                    prepared_prior,
                    cfg.cfg_scale,
                    cfg.cfg_rescale,
                    emit_first,
                    false,
                )?;
                if out1.future_pyramid.is_some() {
                    last_future = out1.future_pyramid;
                }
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
                    prepared_prior,
                    cfg.cfg_scale,
                    cfg.cfg_rescale,
                    emit_second,
                    compute_reward_done && is_last_step,
                )?;
                let step_v = if dt == 1.0 { out2.velocity } else { out2.velocity.mul_scalar(dt)? };
                x = x.add(&step_v)?;
                if is_last_step {
                    last_reward = out2.reward;
                    last_done = out2.done_logits;
                    last_memory = out2.memory_out;
                }
                if out2.future_pyramid.is_some() {
                    last_future = out2.future_pyramid;
                }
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
                    prepared_prior,
                    cfg.cfg_scale,
                    cfg.cfg_rescale,
                    emit_first,
                    compute_reward_done && is_last_step,
                )?;
                if out1.future_pyramid.is_some() {
                    last_future = out1.future_pyramid;
                }
                let x_pred =
                    if dt == 1.0 { x.add(&out1.velocity)? } else { x.add(&out1.velocity.mul_scalar(dt)?)? };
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
                        prepared_prior,
                        cfg.cfg_scale,
                        cfg.cfg_rescale,
                        false,
                        false,
                    )?;
                    let v_avg = out1.velocity.add(&out2.velocity)?.mul_scalar(0.5 * dt)?;
                    x = x.add(&v_avg)?;
                } else {
                    // Final Heun step finishes at t = 1 via explicit Euler (EDM Alg. 1).
                    x = x_pred;
                    last_reward = out1.reward;
                    last_done = out1.done_logits;
                    last_memory = out1.memory_out;
                }
            }
        }
    }

    let should_clamp = cfg.clamp_output && codec.is_pixel_identity();
    let (frame, raw_frame) = if should_clamp { (x.clamp(-1.0, 1.0)?, x) } else { (x.clone(), x) };
    Ok(OmniSampleOutput {
        frame,
        raw_frame,
        reward: last_reward,
        done_logits: last_done,
        memory: last_memory,
        future_pyramid: last_future,
    })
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
    prepared_prior: Option<&PreparedObjectPrior>,
    cfg_scale: f32,
    cfg_rescale: f32,
    emit_future: bool,
    compute_reward_done: bool,
) -> Result<OmniVelocityOutput> {
    let mut cond = omni.predict_velocity_omni_prepared(
        x,
        context,
        t,
        tau,
        action,
        memory,
        prepared_prior,
        emit_future,
        compute_reward_done,
    )?;
    let Some(null_act) = null_action else {
        if cond.velocity.dtype() != x.dtype() {
            cond.velocity = cond.velocity.to_dtype(x.dtype())?;
        }
        return Ok(cond);
    };
    let uncond = omni.predict_velocity_omni_prepared(
        x,
        context,
        t,
        tau,
        null_act,
        memory,
        prepared_prior,
        false,
        false,
    )?;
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

#[cfg(test)]
mod tests {
    use folo_world::{OdeSolver, SampleConfig, TimeSchedule};

    use super::{EvalStage, FUTURE_PYRAMID_MAX_T, FUTURE_PYRAMID_T_EPS, select_future_pyramid_eval};

    #[test]
    fn select_future_pyramid_eval_aligns_with_low_t_regime() {
        let cases = [
            (SampleConfig::new(OdeSolver::Euler, 1), (0, EvalStage::First), 0.0f32),
            (SampleConfig::new(OdeSolver::Euler, 2), (1, EvalStage::First), 0.5),
            (SampleConfig::new(OdeSolver::Euler, 3), (1, EvalStage::First), 1.0 / 3.0),
            (SampleConfig::new(OdeSolver::Euler, 4), (2, EvalStage::First), 0.5),
            (SampleConfig::new(OdeSolver::Euler, 8), (4, EvalStage::First), 0.5),
            (
                SampleConfig::new(OdeSolver::Euler, 4).with_schedule(TimeSchedule::Cosine),
                (2, EvalStage::First),
                0.5,
            ),
            (
                SampleConfig::new(OdeSolver::Euler, 4).with_schedule(TimeSchedule::Shifted(3.0)),
                (1, EvalStage::First),
                0.5,
            ),
            (
                SampleConfig::new(OdeSolver::Euler, 4).with_schedule(TimeSchedule::Shifted(10.0)),
                (0, EvalStage::First),
                0.0,
            ),
            (SampleConfig::new(OdeSolver::Midpoint, 1), (0, EvalStage::Second), 0.5),
            (SampleConfig::new(OdeSolver::Midpoint, 2), (1, EvalStage::First), 0.5),
            (SampleConfig::new(OdeSolver::Midpoint, 4), (2, EvalStage::First), 0.5),
            (SampleConfig::new(OdeSolver::Heun, 1), (0, EvalStage::First), 0.0),
            (SampleConfig::new(OdeSolver::Heun, 2), (1, EvalStage::First), 0.5),
            (SampleConfig::new(OdeSolver::Heun, 4), (2, EvalStage::First), 0.5),
        ];

        for (cfg, want_eval, want_t) in cases {
            let got = select_future_pyramid_eval(&cfg);
            assert_eq!(got, want_eval, "mismatch for {cfg:?}");
            let t0 = cfg.schedule.t_at(got.0, cfg.num_steps);
            let t1 = cfg.schedule.t_at(got.0 + 1, cfg.num_steps);
            let got_t = match (cfg.solver, got.1) {
                (_, EvalStage::First) => t0,
                (OdeSolver::Midpoint, EvalStage::Second) => 0.5 * (t0 + t1),
                (OdeSolver::Euler | OdeSolver::Heun, EvalStage::Second) => unreachable!(),
            };
            assert!(
                got_t <= FUTURE_PYRAMID_MAX_T + FUTURE_PYRAMID_T_EPS,
                "chosen t={got_t} exceeded cap for {cfg:?}"
            );
            assert!((got_t - want_t).abs() < 1e-5, "t={got_t} != want {want_t} for {cfg:?}");
        }
    }
}
