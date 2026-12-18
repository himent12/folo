//! Device-resident Rectified Flow ODE sampler for [`OmniModel`] extracting
//! [`OmniPerceptionContext`] **ONCE** per environment step outside the ODE substep loop and
//! emitting [`FuturePyramid`] at the last conditioned ODE evaluation with `t <= 0.5`.

use folo_core::{DType, Device, Tensor, is_grad_enabled};
use folo_world::sampler::{OdeEndpoint, trajectory_midpoint};
use folo_world::{OdeSolver, SampleConfig, WorldActionConfig};

use crate::error::{OmniError, Result, ensure_omni};
use crate::model::dynamics::{OdePairMode, PreparedOdeCond, midpoint_two_lanes};
use crate::model::{FuturePyramid, OmniPerceptionContext, OmniVelocityOutput, PreparedObjectPrior};

use super::helpers::{extract_perception_context_for_model, tile_batch};
use super::{OmniModel, cast_dtype};

const FUTURE_PYRAMID_MAX_T: f32 = 0.5;
const FUTURE_PYRAMID_T_EPS: f32 = 1e-6;
/// Maximum dynamics operating spatial area (`H_op * W_op`) eligible for two-lane opposite-noise
/// GPU batching in `F16` / AMP (`512x512`, covering `320x96`, `640x192`, `512x288`, `640x384`,
/// and latent `d4` HD where cooperative Tensor Core convolutions accelerate both `B = 1` and `B = 2`).
const MAX_PAIRED_ANTITHETIC_PIXELS_F16: usize = 512 * 512;
/// Maximum dynamics operating spatial area eligible for two-lane opposite-noise GPU batching in
/// `F32` (`128x128`), keeping the `1.16x–1.25x` small-grid win without regressing larger grids
/// where NVIDIA Vulkan's `B = 1`-only `conv_halo` direct 3×3 kernel fires (`(H/2)*(W/2) >= 3840`).
const MAX_PAIRED_ANTITHETIC_PIXELS_F32: usize = 128 * 128;
/// Maximum ODE step count eligible for two-lane opposite-noise GPU batching (matching `folo-world`).
const MAX_PAIRED_ANTITHETIC_STEPS: usize = 8;

#[inline]
fn can_use_paired_antithetic(
    cfg: &SampleConfig,
    is_cfg: bool,
    b: usize,
    hw: [usize; 2],
    dtype: DType,
    device: Device,
) -> bool {
    let is_f16_path = dtype == DType::F16 || folo_core::autocast_dtype() == Some(DType::F16);
    let max_pixels =
        if is_f16_path { MAX_PAIRED_ANTITHETIC_PIXELS_F16 } else { MAX_PAIRED_ANTITHETIC_PIXELS_F32 };
    cfg!(not(target_arch = "wasm32"))
        && cfg.antithetic_mean
        && !is_cfg
        && b == 1
        && device.is_gpu()
        && !is_grad_enabled()
        && cfg.num_steps <= MAX_PAIRED_ANTITHETIC_STEPS
        && hw[0].saturating_mul(hw[1]) <= max_pixels
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EvalStage {
    First,
    Second,
}

fn select_future_pyramid_eval(cfg: &SampleConfig) -> (usize, EvalStage) {
    let limit = FUTURE_PYRAMID_MAX_T + FUTURE_PYRAMID_T_EPS;
    let mut chosen = (0usize, EvalStage::First);
    for step in 0..cfg.num_steps {
        let t0 = cfg.schedule.t_at(step, cfg.num_steps);
        let t1 = cfg.schedule.t_at(step + 1, cfg.num_steps);
        if t0 <= limit {
            chosen = (step, EvalStage::First);
        }
        if matches!(cfg.solver, OdeSolver::Midpoint) && 0.5 * (t0 + t1) <= limit {
            chosen = (step, EvalStage::Second);
        }
    }
    chosen
}

/// Device-resident output of one [`sample_next_frame_omni`] ODE integration pass.
/// In antithetic mode the endpoint, heads, memory and future features
/// are averaged across two trajectories before the frame is finalized.
#[derive(Debug, Clone)]
pub struct OmniSampleOutput {
    /// Sampled next frame/latent `[B, C_z, H_op, W_op]` (clamped to `[-1.0, 1.0]` when
    /// `cfg.clamp_output` is set and the model uses the pixel identity codec). Includes
    /// the local RGB correction when `cfg.uses_rgb_feedback()` is true.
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
/// (or reusing caller-supplied `cached_ctx`). Each trajectory emits [`FuturePyramid`] on
/// its last conditioned evaluation with `t <= 0.5` when `emit_future == true`. Antithetic
/// trajectories share the prepared perception prior and average their three scales
/// before the anticipation head is evaluated.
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
    Ok(sample_next_frame_omni_cached_opts(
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
        true,
        true,
    )?
    .0)
}

fn validate_sampler_inputs<M: OmniModel + ?Sized>(
    model: &M,
    context: &Tensor,
    z0: &Tensor,
    cfg: &SampleConfig,
) -> Result<usize> {
    let codec = model.codec();
    cfg.validate_for_codec(codec)?;
    let c_z = codec.latent_channels();
    let world_cfg = model.config();
    ensure_omni!(
        c_z == world_cfg.latent_channels,
        "sample_next_frame_omni: codec latent_channels ({c_z}) != model.config().latent_channels ({})",
        world_cfg.latent_channels
    );
    ensure_omni!(
        !(world_cfg.latent_space && codec.is_pixel_identity()),
        "sample_next_frame_omni: latent-space model cannot run with PixelIdentityCodec; pair it with WorldVae via LatentOmniModel"
    );
    let expected_ctx_c = c_z * world_cfg.context_len;
    let (b, cz, hz, wz) = z0.dims4().map_err(|_| {
        OmniError::Invalid(format!(
            "sample_next_frame_omni: z0 must be [B, {c_z}, H, W], got {:?}",
            z0.dims()
        ))
    })?;
    ensure_omni!(cz == c_z, "sample_next_frame_omni: z0 must have {c_z} latent channels, got {cz}");
    let (bc, cc, hc, wc) = context.dims4().map_err(|_| {
        OmniError::Invalid(format!(
            "sample_next_frame_omni: context must be [B, {expected_ctx_c}, H, W], got {:?}",
            context.dims()
        ))
    })?;
    ensure_omni!(
        (bc, cc, hc, wc) == (b, expected_ctx_c, hz, wz),
        "sample_next_frame_omni: z0 [{b}, {c_z}, {hz}, {wz}] incompatible with context [{bc}, {cc}, {hc}, {wc}] (expected {expected_ctx_c} context channels)"
    );
    Ok(b)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn sample_next_frame_omni_cached_cfg<M: OmniModel + ?Sized>(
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
    allow_cfg: bool,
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
        allow_cfg,
    )
}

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
        true,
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
    allow_cfg: bool,
) -> Result<(OmniSampleOutput, Option<Tensor>)> {
    let b = validate_sampler_inputs(model, context, z0, cfg)?;
    let omni = model.omni_model();
    let world_cfg = model.config();
    let want_grounding = compute_reward_done && omni.dynamics.has_reward_done();

    let tau_val = if cfg.context_noise_level == 0.0 { 0.0 } else { cfg.context_noise_level };
    let maybe_refine = |ctx_in: &OmniPerceptionContext,
                        ctx_frames: &Tensor,
                        act_in: &Tensor,
                        mem_in: Option<&Tensor>|
     -> Result<Option<OmniPerceptionContext>> {
        if omni.config().bridge_loops <= 1 {
            return Ok(None);
        }
        let b_eff = ctx_frames.dims4()?.0;
        let tau_t = Tensor::full_with([b_eff], tau_val as f64, ctx_frames.dtype(), ctx_frames.device())?;
        crate::model::bridge::refine_ctx_for_dynamics(omni, ctx_in, ctx_frames, &tau_t, act_in, mem_in)
    };
    let (prepared_prior, next_prev_n3) = if omni.object_prior.is_some() {
        match cached_ctx {
            Some(c) => {
                let refined = maybe_refine(c, context, action, memory)?;
                let eff = refined.as_ref().unwrap_or(c);
                (
                    omni.prepare_object_prior(eff, want_grounding)?,
                    (world_cfg.context_len >= 2).then(|| c.n3.clone()),
                )
            }
            None if broadcast_root && b > 1 => {
                let ctx_1 = context.narrow(0, 0, 1)?;
                let pn3_1 = prev_n3.map(|p| p.narrow(0, 0, 1)).transpose()?;
                let pctx_1 = extract_perception_context_for_model(model, &ctx_1, pn3_1.as_ref())?;
                let np3 = (world_cfg.context_len >= 2).then(|| tile_batch(&pctx_1.n3, b)).transpose()?;
                let tiled_prior = if omni.config().bridge_loops > 1 {
                    let pctx_b = pctx_1.try_map(|t| tile_batch(t, b))?;
                    drop(pctx_1);
                    let refined_b = maybe_refine(&pctx_b, context, action, memory)?;
                    let eff_b = refined_b.as_ref().unwrap_or(&pctx_b);
                    omni.prepare_object_prior(eff_b, want_grounding)?
                } else {
                    let prior_1 = omni.prepare_object_prior(&pctx_1, want_grounding)?;
                    drop(pctx_1);
                    prior_1
                        .map(|p| -> Result<PreparedObjectPrior> {
                            Ok(PreparedObjectPrior {
                                spatial: tile_batch(&p.spatial, b)?,
                                cond: tile_batch(&p.cond, b)?,
                                grounding: p.grounding.as_ref().map(|g| tile_batch(g, b)).transpose()?,
                            })
                        })
                        .transpose()?
                };
                (tiled_prior, np3)
            }
            None => {
                let pctx = extract_perception_context_for_model(model, context, prev_n3)?;
                let refined = maybe_refine(&pctx, context, action, memory)?;
                let eff = refined.as_ref().unwrap_or(&pctx);
                let prior = omni.prepare_object_prior(eff, want_grounding)?;
                (prior, (world_cfg.context_len >= 2).then_some(pctx.n3))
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
        allow_cfg,
    )?;
    Ok((sampled, next_prev_n3))
}

struct CfgPreparedInputs {
    context_2b: Tensor,
    tau_2b: Tensor,
    action_2b: Tensor,
    memory_2b: Option<Tensor>,
    prior_spatial_2b: Option<Tensor>,
    prior_cond_2b: Option<Tensor>,
}

struct CfgRescaleConsts {
    eps: Tensor,
    one: Tensor,
}

enum OdeEvalState<'a> {
    Hoisted {
        prepared: PreparedOdeCond,
        rescale_consts: Option<CfgRescaleConsts>,
    },
    Unhoisted {
        context: &'a Tensor,
        tau: Option<Tensor>,
        action: &'a Tensor,
        memory: Option<&'a Tensor>,
        prepared_prior: Option<&'a PreparedObjectPrior>,
        cfg_inputs: Option<CfgPreparedInputs>,
        rescale_consts: Option<CfgRescaleConsts>,
        t_batch: usize,
        cond_batch: usize,
        dtype: DType,
        device: Device,
    },
}

fn ode_eval_count(cfg: &SampleConfig) -> usize {
    match cfg.solver {
        OdeSolver::Euler | OdeSolver::UniPc2 => cfg.num_steps,
        OdeSolver::Midpoint => cfg.num_steps.saturating_mul(2),
        OdeSolver::Heun => cfg.num_steps.saturating_mul(2).saturating_sub(1).max(1),
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn sample_next_frame_omni_prepared_opts<M: OmniModel + ?Sized>(
    model: &M,
    context: &Tensor,
    action: &Tensor,
    z0: &Tensor,
    memory: Option<&Tensor>,
    prepared_prior: Option<&PreparedObjectPrior>,
    cfg: &SampleConfig,
    emit_future: bool,
    compute_reward_done: bool,
    allow_cfg: bool,
) -> Result<OmniSampleOutput> {
    let b = validate_sampler_inputs(model, context, z0, cfg)?;
    let (_, _, hz, wz) = z0.dims4()?;
    let codec = model.codec();
    let world_cfg = model.config();
    let omni = model.omni_model();
    let device = z0.device();
    let dtype = z0.dtype();
    let tau_val = if cfg.context_noise_level == 0.0 { 0.0 } else { cfg.context_noise_level };
    let is_cfg = allow_cfg && cfg.uses_cfg();
    let paired_antithetic = can_use_paired_antithetic(cfg, is_cfg, b, [hz, wz], dtype, device);
    let pair_mode = if is_cfg {
        OdePairMode::Cfg
    } else if paired_antithetic {
        OdePairMode::Antithetic
    } else {
        OdePairMode::Single
    };
    let rescale_consts = (is_cfg && cfg.cfg_rescale > 0.0)
        .then(|| -> Result<CfgRescaleConsts> {
            Ok(CfgRescaleConsts {
                eps: Tensor::full_with([1, 1, 1, 1], 1e-6, DType::F32, device)?,
                one: Tensor::full_with([1, 1, 1, 1], 1.0, DType::F32, device)?,
            })
        })
        .transpose()?;

    let eval_state = if !is_grad_enabled() {
        let action_2b =
            is_cfg.then(|| make_cfg_action_pair(&world_cfg.action, b, action, dtype, device)).transpose()?;
        let eff_action = action_2b.as_ref().unwrap_or(action);
        let hoist_in_conv = device.is_gpu() && (pair_mode.is_paired() || ode_eval_count(cfg) > 1);
        let (prior_spatial, prior_cond, grounding) = match prepared_prior {
            Some(p) => (Some(&p.spatial), Some(&p.cond), p.grounding.as_ref()),
            None => (None, None, None),
        };
        let prepared = omni.dynamics.prepare_ode_cond(
            context,
            eff_action,
            tau_val,
            dtype,
            device,
            b,
            pair_mode,
            hoist_in_conv,
            memory,
            prior_spatial,
            prior_cond,
            grounding,
        )?;
        OdeEvalState::Hoisted { prepared, rescale_consts }
    } else {
        let dup = |t: &Tensor| Tensor::cat(&[t.clone(), t.clone()], 0);
        let tau = (!is_cfg).then(|| Tensor::full_with([b], tau_val as f64, dtype, device)).transpose()?;
        let cfg_inputs = is_cfg
            .then(|| -> Result<CfgPreparedInputs> {
                Ok(CfgPreparedInputs {
                    context_2b: dup(context)?,
                    tau_2b: Tensor::full_with([b * 2], tau_val as f64, dtype, device)?,
                    action_2b: make_cfg_action_pair(&world_cfg.action, b, action, dtype, device)?,
                    memory_2b: memory.map(dup).transpose()?,
                    prior_spatial_2b: prepared_prior.map(|p| dup(&p.spatial)).transpose()?,
                    prior_cond_2b: prepared_prior.map(|p| dup(&p.cond)).transpose()?,
                })
            })
            .transpose()?;
        OdeEvalState::Unhoisted {
            context,
            tau,
            action,
            memory,
            prepared_prior,
            cfg_inputs,
            rescale_consts,
            t_batch: if is_cfg { b * 2 } else { b },
            cond_batch: b,
            dtype,
            device,
        }
    };

    // The two trajectories see the same prepared context, action, object prior
    // and incoming memory. Neither can consume the other's updated state.
    let solve = |start: &Tensor| {
        integrate(start, cfg, emit_future, compute_reward_done, |x_in, t, emit_f, rd, mem| {
            eval_velocity_omni(omni, &eval_state, x_in, t, cfg.cfg_scale, cfg.cfg_rescale, emit_f, rd, mem)
        })
    };
    let (endpoint, future_pyramid) = if paired_antithetic {
        let start = Tensor::cat(&[z0.clone(), z0.mul_scalar(-1.0)?], 0)?;
        let (mut ep, fp) = solve(&start)?;
        ep.raw_frame = midpoint_two_lanes(&ep.raw_frame)?;
        (ep, fp)
    } else {
        let (mut ep, mut fp) = solve(z0)?;
        if cfg.antithetic_mean {
            let (other, pyramid) = solve(&z0.mul_scalar(-1.0)?)?;
            ep = ep.midpoint(other)?;
            fp = match (fp, pyramid) {
                (Some(a), Some(b)) => Some(FuturePyramid {
                    f3: trajectory_midpoint(&a.f3, &b.f3)?,
                    f4: trajectory_midpoint(&a.f4, &b.f4)?,
                    f5: trajectory_midpoint(&a.f5, &b.f5)?,
                }),
                (None, None) => None,
                _ => {
                    return Err(OmniError::Invalid(
                        "antithetic trajectories disagree on future features".into(),
                    ));
                }
            };
        }
        (ep, fp)
    };
    let out = endpoint.finish(cfg, context, codec.is_pixel_identity())?;
    Ok(OmniSampleOutput {
        frame: out.frame,
        raw_frame: out.raw_frame,
        reward: out.reward,
        done_logits: out.done_logits,
        memory: out.memory,
        future_pyramid,
    })
}

fn integrate(
    z0: &Tensor,
    cfg: &SampleConfig,
    emit_future: bool,
    compute_reward_done: bool,
    eval: impl Fn(&Tensor, f32, bool, bool, bool) -> Result<OmniVelocityOutput>,
) -> Result<(OdeEndpoint, Option<FuturePyramid>)> {
    let future_eval = select_future_pyramid_eval(cfg);
    let mut x = z0.clone();
    let mut prev: Option<(Tensor, f32)> = None;
    let (mut last_reward, mut last_done, mut last_memory, mut last_future) = (None, None, None, None);
    let step_add = |base: &Tensor, v: &Tensor, scale: f32| -> Result<Tensor> {
        Ok(if scale == 1.0 { base.add(v)? } else { base.add(&v.mul_scalar(scale)?)? })
    };

    for step in 0..cfg.num_steps {
        let is_last = step + 1 == cfg.num_steps;
        let t0 = cfg.schedule.t_at(step, cfg.num_steps);
        let t1 = cfg.schedule.t_at(step + 1, cfg.num_steps);
        let dt = t1 - t0;
        let emit_first = emit_future && future_eval == (step, EvalStage::First);
        let emit_second = emit_future && future_eval == (step, EvalStage::Second);
        let final_out = match cfg.solver {
            OdeSolver::Euler => {
                let out = eval(&x, t0, emit_first, compute_reward_done && is_last, is_last)?;
                x = step_add(&x, &out.velocity, dt)?;
                out
            }
            OdeSolver::Midpoint => {
                let out1 = eval(&x, t0, emit_first, false, false)?;
                if out1.future_pyramid.is_some() {
                    last_future = out1.future_pyramid;
                }
                let x_mid = x.add(&out1.velocity.mul_scalar(0.5 * dt)?)?;
                let out2 =
                    eval(&x_mid, 0.5 * (t0 + t1), emit_second, compute_reward_done && is_last, is_last)?;
                x = step_add(&x, &out2.velocity, dt)?;
                out2
            }
            OdeSolver::Heun => {
                let out1 = eval(&x, t0, emit_first, compute_reward_done && is_last, is_last)?;
                let x_pred = step_add(&x, &out1.velocity, dt)?;
                if !is_last {
                    let out2 = eval(&x_pred, t1, false, false, false)?;
                    x = x.add(&out1.velocity.add(&out2.velocity)?.mul_scalar(0.5 * dt)?)?;
                } else {
                    // Final Heun step finishes at t = 1 via explicit Euler (EDM Alg. 1).
                    x = x_pred;
                }
                out1
            }
            OdeSolver::UniPc2 => {
                let out = eval(&x, t0, emit_first, compute_reward_done && is_last, is_last)?;
                let ab2_coeff = prev.as_ref().and_then(|(prev_v, prev_dt)| {
                    if *prev_dt > 0.0 {
                        let half_ratio = 0.5 * (dt / *prev_dt);
                        half_ratio.is_finite().then_some((prev_v, half_ratio))
                    } else {
                        None
                    }
                });
                if let Some((prev_v, half_ratio)) = ab2_coeff {
                    let v_eff = out.velocity.add(&out.velocity.sub(prev_v)?.mul_scalar(half_ratio)?)?;
                    x = step_add(&x, &v_eff, dt)?;
                } else {
                    x = step_add(&x, &out.velocity, dt)?;
                }
                if !is_last {
                    prev = Some((out.velocity.clone(), dt));
                }
                out
            }
        };
        if final_out.future_pyramid.is_some() {
            last_future = final_out.future_pyramid;
        }
        if is_last {
            last_reward = final_out.reward;
            last_done = final_out.done_logits;
            last_memory = final_out.memory_out;
        }
    }

    Ok((
        OdeEndpoint { raw_frame: x, reward: last_reward, done_logits: last_done, memory: last_memory },
        last_future,
    ))
}

fn apply_cfg_guidance(
    velocity_2b: &Tensor,
    cond_batch: usize,
    out_dtype: DType,
    cfg_scale: f32,
    cfg_rescale: f32,
    rescale_consts: Option<&CfgRescaleConsts>,
) -> Result<Tensor> {
    let work_dtype = if cfg_rescale > 0.0 { DType::F32 } else { out_dtype };
    let vel = cast_dtype(velocity_2b.clone(), work_dtype)?;
    let cond = vel.narrow(0, 0, cond_batch)?;
    let uncond = vel.narrow(0, cond_batch, cond_batch)?;
    let guided = uncond.add(&cond.sub(&uncond)?.mul_scalar(cfg_scale)?)?;
    if cfg_rescale <= 0.0 {
        return Ok(guided);
    }
    let anchor = |t: &Tensor| t.narrow(1, 0, 1)?.narrow(2, 0, 1)?.narrow(3, 0, 1);
    let std_of = |t: &Tensor| -> Result<Tensor> {
        Ok(t.sub(&anchor(t)?)?.var([1, 2, 3], false, true)?.maximum_scalar(0.0)?.sqrt()?)
    };
    let std_cond = std_of(&cond)?;
    let std_cfg = std_of(&guided)?;
    let owned_consts;
    let consts = match rescale_consts {
        Some(c) => c,
        None => {
            owned_consts = CfgRescaleConsts {
                eps: Tensor::full_with([1, 1, 1, 1], 1e-6, DType::F32, velocity_2b.device())?,
                one: Tensor::full_with([1, 1, 1, 1], 1.0, DType::F32, velocity_2b.device())?,
            };
            &owned_consts
        }
    };
    let raw_factor = std_cond.div(&std_cfg.maximum_scalar(1e-6)?)?;
    let factor = std_cfg.gt(&consts.eps)?.where_cond(&raw_factor, &consts.one)?;
    let blended = if cfg_rescale == 1.0 {
        guided.mul(&factor)?
    } else if velocity_2b.device().is_gpu() {
        guided.mul(&factor.mul_scalar(cfg_rescale)?.add_scalar(1.0 - cfg_rescale)?)?
    } else {
        guided.mul(&factor)?.mul_scalar(cfg_rescale)?.add(&guided.mul_scalar(1.0 - cfg_rescale)?)?
    };
    cast_dtype(blended, out_dtype)
}

#[allow(clippy::too_many_arguments)]
fn eval_velocity_omni(
    omni: &crate::model::FoloOmniModel,
    state: &OdeEvalState<'_>,
    x: &Tensor,
    t_val: f32,
    cfg_scale: f32,
    cfg_rescale: f32,
    emit_future: bool,
    compute_reward_done: bool,
    return_memory: bool,
) -> Result<OmniVelocityOutput> {
    match state {
        OdeEvalState::Hoisted { prepared, rescale_consts } => {
            let is_cfg = prepared.pair_mode == OdePairMode::Cfg;
            let x_2b;
            let x_in = if is_cfg {
                x_2b = Tensor::cat(&[x.clone(), x.clone()], 0)?;
                &x_2b
            } else {
                x
            };
            let dyn_out = omni.dynamics.forward_prepared(
                x_in,
                prepared,
                t_val,
                compute_reward_done,
                return_memory,
                emit_future,
            )?;
            let future_pyramid = emit_future
                .then(|| -> Result<FuturePyramid> {
                    let d3 = dyn_out.d3_cond.as_ref().expect("d3_cond when emit_future");
                    let cond = dyn_out.cond_eff_cond.as_ref().expect("cond_eff_cond when emit_future");
                    let fp = omni.future_adapter.forward(d3, cond)?;
                    if prepared.pair_mode == OdePairMode::Antithetic {
                        Ok(FuturePyramid {
                            f3: midpoint_two_lanes(&fp.f3)?,
                            f4: midpoint_two_lanes(&fp.f4)?,
                            f5: midpoint_two_lanes(&fp.f5)?,
                        })
                    } else {
                        Ok(fp)
                    }
                })
                .transpose()?;
            let velocity = if is_cfg {
                apply_cfg_guidance(
                    &dyn_out.velocity,
                    prepared.cond_batch,
                    x.dtype(),
                    cfg_scale,
                    cfg_rescale,
                    rescale_consts.as_ref(),
                )?
            } else {
                cast_dtype(dyn_out.velocity, x.dtype())?
            };
            Ok(OmniVelocityOutput {
                velocity,
                reward: dyn_out.reward,
                done_logits: dyn_out.done_logits,
                memory_out: dyn_out.memory_out,
                future_pyramid,
            })
        }
        OdeEvalState::Unhoisted {
            context,
            tau,
            action,
            memory,
            prepared_prior,
            cfg_inputs,
            rescale_consts,
            t_batch,
            cond_batch,
            dtype,
            device,
        } => {
            let t_tensor = Tensor::full_with([*t_batch], t_val as f64, *dtype, *device)?;
            let Some(cfg_in) = cfg_inputs else {
                let mut cond = omni.predict_velocity_omni_prepared(
                    x,
                    context,
                    &t_tensor,
                    tau.as_ref().expect("tau tensor when CFG is disabled"),
                    action,
                    *memory,
                    *prepared_prior,
                    emit_future,
                    compute_reward_done,
                )?;
                cond.velocity = cast_dtype(cond.velocity, x.dtype())?;
                return Ok(cond);
            };
            let x_2b = Tensor::cat(&[x.clone(), x.clone()], 0)?;
            let batched = omni.predict_velocity_omni_cfg_batched(
                &x_2b,
                &cfg_in.context_2b,
                &t_tensor,
                &cfg_in.tau_2b,
                &cfg_in.action_2b,
                cfg_in.memory_2b.as_ref(),
                cfg_in.prior_spatial_2b.as_ref(),
                cfg_in.prior_cond_2b.as_ref(),
                prepared_prior.and_then(|p| p.grounding.as_ref()),
                *cond_batch,
                emit_future,
                compute_reward_done,
                return_memory,
            )?;
            let velocity = apply_cfg_guidance(
                &batched.velocity,
                *cond_batch,
                x.dtype(),
                cfg_scale,
                cfg_rescale,
                rescale_consts.as_ref(),
            )?;
            Ok(OmniVelocityOutput {
                velocity,
                reward: batched.reward,
                done_logits: batched.done_logits,
                memory_out: batched.memory_out,
                future_pyramid: batched.future_pyramid,
            })
        }
    }
}

fn make_cfg_action_pair(
    cfg: &WorldActionConfig,
    batch: usize,
    action: &Tensor,
    dtype: DType,
    device: Device,
) -> Result<Tensor> {
    match *cfg {
        WorldActionConfig::Discrete { num_actions } => {
            let act_dt = action.dtype();
            ensure_omni!(
                matches!(act_dt, DType::U32 | DType::I64),
                "sample_next_frame_omni: discrete action must have dtype U32 or I64, got {act_dt}"
            );
            let null_act = match action.dims() {
                [b] if *b == batch => Tensor::full_with([batch], num_actions as f64, act_dt, device)?,
                [b, l] if *b == batch => Tensor::full_with([batch, *l], num_actions as f64, act_dt, device)?,
                dims => {
                    return Err(OmniError::Invalid(format!(
                        "sample_next_frame_omni: discrete action must have shape [{batch}] or [{batch}, L], got {dims:?}"
                    )));
                }
            };
            Ok(Tensor::cat(&[action.clone(), null_act], 0)?)
        }
        WorldActionConfig::Continuous { dim } => {
            let act_cast = cast_dtype(action.clone(), dtype)?;
            let (cond_act, null_act) = match *act_cast.dims() {
                [b, d] if b == batch && (d == dim || d == dim + 1) => {
                    let cond = if d == dim {
                        Tensor::cat(&[act_cast, Tensor::full_with([batch, 1], 1.0, dtype, device)?], 1)?
                    } else {
                        act_cast
                    };
                    (cond, Tensor::zeros_with([batch, dim + 1], dtype, device)?)
                }
                [b, l, d] if b == batch && (d == dim || d == dim + 1) => {
                    let cond = if d == dim {
                        Tensor::cat(&[act_cast, Tensor::full_with([batch, l, 1], 1.0, dtype, device)?], 2)?
                    } else {
                        act_cast
                    };
                    (cond, Tensor::zeros_with([batch, l, dim + 1], dtype, device)?)
                }
                ref dims => {
                    return Err(OmniError::Invalid(format!(
                        "sample_next_frame_omni: continuous action must have shape [{batch}, {dim}|{}] or [{batch}, L, {dim}|{}], got {dims:?}",
                        dim + 1,
                        dim + 1
                    )));
                }
            };
            Ok(Tensor::cat(&[cond_act, null_act], 0)?)
        }
    }
}

#[cfg(test)]
mod tests {
    use folo_core::{DType, Device, Tensor};
    use folo_world::{OdeSolver, SampleConfig, TimeSchedule};

    use super::{
        CfgRescaleConsts, EvalStage, FUTURE_PYRAMID_MAX_T, FUTURE_PYRAMID_T_EPS, apply_cfg_guidance,
        select_future_pyramid_eval,
    };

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
                (OdeSolver::Euler | OdeSolver::Heun | OdeSolver::UniPc2, EvalStage::Second) => unreachable!(),
            };
            assert!(
                got_t <= FUTURE_PYRAMID_MAX_T + FUTURE_PYRAMID_T_EPS,
                "chosen t={got_t} exceeded cap for {cfg:?}"
            );
            assert!((got_t - want_t).abs() < 1e-5, "t={got_t} != want {want_t} for {cfg:?}");
        }
    }

    #[test]
    fn apply_cfg_guidance_handles_zero_std_and_rescale_one() {
        let v_cpu = Tensor::from_slice(
            &[2.0f32, 2.0, 2.0, 2.0, 1.0, 3.0, 1.0, 3.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0],
            [4, 1, 2, 2],
        )
        .unwrap();
        let mut devs = vec![Device::Cpu];
        if let Some(gdev) = crate::test_util::gpu() {
            devs.push(gdev);
        }
        for dev in devs {
            let v = v_cpu.to_device(dev).unwrap();
            let consts = CfgRescaleConsts {
                eps: Tensor::full_with([1, 1, 1, 1], 1e-6, DType::F32, dev).unwrap(),
                one: Tensor::full_with([1, 1, 1, 1], 1.0, DType::F32, dev).unwrap(),
            };
            for (rescale, want_row1) in [(0.7f32, [1.3f32, 3.9, 1.3, 3.9]), (1.0f32, [1.0, 3.0, 1.0, 3.0])] {
                let got = apply_cfg_guidance(&v, 2, DType::F32, 2.0, rescale, Some(&consts))
                    .unwrap()
                    .to_device(Device::Cpu)
                    .unwrap()
                    .to_vec::<f32>()
                    .unwrap();
                assert!(got.iter().all(|x| x.is_finite()), "dev={dev:?} rescale={rescale}: non-finite");
                let want = [3.0f32, 3.0, 3.0, 3.0, want_row1[0], want_row1[1], want_row1[2], want_row1[3]];
                for (i, (&a, &b)) in got.iter().zip(&want).enumerate() {
                    assert!((a - b).abs() < 1e-5, "dev={dev:?} rescale={rescale}[{i}]: got {a}, want {b}");
                }
            }
        }
    }
}
