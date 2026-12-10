//! Validation and state-materialization helpers for [`super::BatchedOmniRolloutEngine`].

use folo_core::{DType, Device, Tensor, TensorId, no_grad, with_autocast};
use folo_gpu::ForwardPlans;
use folo_vision::nms::{Detection, NmsConfig};
use folo_world::SampleConfig;

#[inline]
pub(super) fn make_broadcast_root_tag(engine_id: u64, context: &Tensor) -> (u64, TensorId, u64) {
    (engine_id, context.id(), context.storage_version())
}

use crate::error::{OmniError, Result};
use crate::model::{FoloOmniModel, FuturePyramid, PreparedObjectPrior};

use super::super::OmniModel;
use super::super::helpers::{
    check_wasm_gpu_readback, encode_prev_n3_from_context, ensure_tight_dense, future_pyramid_pixel_hw,
    make_prev_n3_tag, resolve_restored_prev_n3, tile_batch, validate_action_history, validate_future_pyramid,
    validate_memory, validate_prev_n3,
};
use super::super::rollout::OmniRolloutState;
use super::state::{BatchedOmniState, FuturePyramidTag, PrevFutureF3Tag};

/// Validate that `context` has 4-D NCHW shape `[expected_b, expected_c, H, W]` with `H, W >= 32`
/// divisible by 32, returning `(H, W)`.
pub(super) fn validate_context_shape(
    context: &Tensor,
    expected_b: usize,
    expected_c: usize,
    caller: &str,
) -> Result<(usize, usize)> {
    let (cb, c, h, w) = context.dims4().map_err(|_| {
        OmniError::Invalid(format!(
            "{caller}: expected [{expected_b}, {expected_c}, H, W], got {:?}",
            context.dims()
        ))
    })?;
    if cb != expected_b
        || c != expected_c
        || h < 32
        || w < 32
        || !h.is_multiple_of(32)
        || !w.is_multiple_of(32)
    {
        return Err(OmniError::Invalid(format!(
            "{caller}: invalid context shape [{cb}, {c}, {h}, {w}] (expected [{expected_b}, {expected_c}, H>=32 (%32), W>=32 (%32)])"
        )));
    }
    Ok((h, w))
}

/// Validate a single-stream [`OmniRolloutState`] and broadcast it across `batch_size` lanes.
#[allow(clippy::too_many_arguments)]
pub(super) fn broadcast_rollout_state<M: OmniModel>(
    model: &M,
    engine_id: u64,
    state: &OmniRolloutState,
    batch_size: usize,
    device: Device,
    dtype: DType,
    caller: &str,
) -> Result<BatchedOmniState> {
    let cfg = model.config();
    let expected_c = model.codec().latent_channels() * cfg.context_len;
    let (h, w) = validate_context_shape(&state.context, 1, expected_c, caller)?;
    if state.context.device() != device || state.context.dtype() != dtype {
        return Err(OmniError::Invalid(format!(
            "{caller}: state ({:?}, {}) != engine ({:?}, {})",
            state.context.device(),
            state.context.dtype(),
            device,
            dtype
        )));
    }
    validate_action_history(&state.action_history, &cfg.action, 1, cfg.context_len, device, dtype, caller)?;
    validate_memory(model, &state.memory, 1, [h, w], device, dtype, caller)?;
    validate_future_pyramid(model.omni_model(), &state.last_future, 1, [h, w], device, dtype, caller)?;

    let _ng = no_grad();
    let context = tile_batch(&state.context, batch_size)?;
    let action_history = tile_batch(&state.action_history, batch_size)?;
    let memory = match &state.memory {
        Some(m) => Some(tile_batch(m, batch_size)?),
        None => None,
    };
    let last_future = match &state.last_future {
        Some(fp) => Some(FuturePyramid {
            f3: tile_batch(&fp.f3, batch_size)?,
            f4: tile_batch(&fp.f4, batch_size)?,
            f5: tile_batch(&fp.f5, batch_size)?,
        }),
        None => None,
    };
    let omni = model.omni_model();
    let expected_tag = make_prev_n3_tag(engine_id, &state.context, omni);
    let prev_n3 = if let Some(p) = &state.prev_n3
        && state.prev_n3_tag == Some(expected_tag)
        && validate_prev_n3(omni, &state.prev_n3, 1, [h, w], device, dtype, caller).is_ok()
    {
        Some(tile_batch(p, batch_size)?)
    } else {
        match encode_prev_n3_from_context(model, &state.context, dtype)? {
            Some(single_n3) => Some(tile_batch(&single_n3, batch_size)?),
            None => None,
        }
    };
    let prev_n3_tag = prev_n3.as_ref().map(|_| make_prev_n3_tag(engine_id, &context, omni));
    let broadcast_root_tag = Some(make_broadcast_root_tag(engine_id, &context));
    Ok(BatchedOmniState {
        context,
        action_history,
        memory,
        last_future,
        last_future_tag: None,
        prev_n3,
        prev_n3_tag,
        prev_future_f3: None,
        prev_future_f3_tag: None,
        broadcast_root: true,
        broadcast_root_tag,
        batch_size,
        step: state.step,
        seed: state.seed,
        philox_counter: state.philox_counter,
    })
}

/// Validate a [`BatchedOmniState`] against the engine and materialize tight dense copies.
#[allow(clippy::too_many_arguments)]
pub(super) fn validate_and_clone_batched_state<M: OmniModel>(
    model: &M,
    engine_id: u64,
    state: &BatchedOmniState,
    batch_size: usize,
    device: Device,
    dtype: DType,
    future_weights_sig: Option<u64>,
    caller: &str,
) -> Result<BatchedOmniState> {
    if state.batch_size != batch_size {
        return Err(OmniError::Invalid(format!(
            "{caller}: state batch_size {} != engine batch_size {batch_size}",
            state.batch_size
        )));
    }
    let cfg = model.config();
    let expected_c = model.codec().latent_channels() * cfg.context_len;
    let (h, w) = validate_context_shape(&state.context, batch_size, expected_c, caller)?;
    if state.context.device() != device || state.context.dtype() != dtype {
        return Err(OmniError::Invalid(format!(
            "{caller}: state ({:?}, {}) != engine ({:?}, {})",
            state.context.device(),
            state.context.dtype(),
            device,
            dtype
        )));
    }
    validate_action_history(
        &state.action_history,
        &cfg.action,
        batch_size,
        cfg.context_len,
        device,
        dtype,
        caller,
    )?;
    validate_memory(model, &state.memory, batch_size, [h, w], device, dtype, caller)?;
    validate_future_pyramid(
        model.omni_model(),
        &state.last_future,
        batch_size,
        [h, w],
        device,
        dtype,
        caller,
    )?;
    let _ng = no_grad();
    let context = ensure_tight_dense(&state.context)?;
    let action_history = ensure_tight_dense(&state.action_history)?;
    let memory = match &state.memory {
        Some(m) => Some(ensure_tight_dense(m)?),
        None => None,
    };
    let last_future = match &state.last_future {
        Some(fp) => Some(FuturePyramid {
            f3: ensure_tight_dense(&fp.f3)?,
            f4: ensure_tight_dense(&fp.f4)?,
            f5: ensure_tight_dense(&fp.f5)?,
        }),
        None => None,
    };
    let omni = model.omni_model();
    let keep_prev_future_f3 = match (&state.prev_future_f3, state.prev_future_f3_tag, future_weights_sig) {
        (Some(pf3), Some(tag), Some(sig)) => {
            tag == PrevFutureF3Tag::new_with_sig(engine_id, &state.context, pf3, sig)
                && validate_prev_n3(omni, &state.prev_future_f3, batch_size, [h, w], device, dtype, caller)
                    .is_ok()
        }
        _ => false,
    };
    let (prev_future_f3, prev_future_f3_tag) = if keep_prev_future_f3 && let Some(sig) = future_weights_sig {
        let pf3 = ensure_tight_dense(state.prev_future_f3.as_ref().expect("checked"))?;
        let tag = PrevFutureF3Tag::new_with_sig(engine_id, &context, &pf3, sig);
        (Some(pf3), Some(tag))
    } else {
        (None, None)
    };
    let (prev_n3, prev_n3_tag) = if prev_future_f3.is_some() && state.prev_n3.is_none() {
        // Restoring a snapshot taken after a `FuturePyramidReuse` step: keep exact `prev_n3`
        // absent so `restore_state` neither triggers an unexpected encoder pass nor alters
        // subsequent `FuturePyramidReuse` `delta_n3` semantics.
        (None, None)
    } else {
        resolve_restored_prev_n3(
            model,
            engine_id,
            &state.context,
            &context,
            &state.prev_n3,
            state.prev_n3_tag,
            batch_size,
            [h, w],
            device,
            dtype,
            caller,
        )?
    };
    let keep_broadcast = state.broadcast_root
        && state.broadcast_root_tag == Some(make_broadcast_root_tag(engine_id, &state.context));
    let broadcast_root_tag = keep_broadcast.then(|| make_broadcast_root_tag(engine_id, &context));
    let keep_future_tag = match (&state.last_future, state.last_future_tag, future_weights_sig) {
        (Some(fp), Some(tag), Some(sig)) => {
            tag == FuturePyramidTag::new_with_sig(engine_id, &state.context, fp, sig)
        }
        _ => false,
    };
    let last_future_tag = if keep_future_tag && let Some(sig) = future_weights_sig {
        last_future.as_ref().map(|fp| FuturePyramidTag::new_with_sig(engine_id, &context, fp, sig))
    } else {
        None
    };
    Ok(BatchedOmniState {
        context,
        action_history,
        memory,
        last_future,
        last_future_tag,
        prev_n3,
        prev_n3_tag,
        prev_future_f3,
        prev_future_f3_tag,
        broadcast_root: keep_broadcast,
        broadcast_root_tag,
        batch_size,
        step: state.step,
        seed: state.seed,
        philox_counter: state.philox_counter,
    })
}

/// Run batched perception + [`crate::ObjectPriorInjector`] + optional pooled object grounding inside
/// its own cached [`ForwardPlans`] (`perception_plans`), separate from the dynamics UNet plan so:
/// 1. F32 `B = 16` perception (~45 MiB) and dynamics (~225 MiB) both stay well under the 256 MiB
///    `MAX_PLAN_BYTES_EACH` cap and achieve 100% GPU plan replays.
/// 2. `broadcast_root = true` runs perception at `B = 1` and tiles compact priors to `B`, feeding
///    straight into the exact same cached dynamics plan as `broadcast_root = false`!
#[allow(clippy::too_many_arguments)]
pub(super) fn run_batched_perception_planned(
    omni: &FoloOmniModel,
    perception_plans: &ForwardPlans,
    externals: &[Tensor],
    context: &Tensor,
    prev_n3: Option<&Tensor>,
    batch_size: usize,
    use_broadcast_root: bool,
    want_grounding: bool,
) -> Result<(Option<PreparedObjectPrior>, Option<Tensor>)> {
    if omni.object_prior.is_none() {
        return Ok((None, None));
    }
    let context_len = omni.config().context_len;
    let has_prev_n3 = prev_n3.is_some();
    let emit_next_prev_n3 = context_len >= 2;
    const PRIOR_PLAN_FULL_ENCODE: u64 = 0;
    let plan_key = [
        PRIOR_PLAN_FULL_ENCODE,
        u64::from(use_broadcast_root),
        u64::from(has_prev_n3),
        u64::from(want_grounding),
        u64::from(emit_next_prev_n3),
        context_len as u64,
        batch_size as u64,
    ];
    let mut inputs: Vec<&Tensor> = Vec::with_capacity(2);
    inputs.push(context);
    if let Some(pn3) = prev_n3 {
        inputs.push(pn3);
    }
    let list_ext = |f: &mut dyn FnMut(&Tensor)| {
        for t in externals {
            f(t);
        }
    };
    let mut outs = perception_plans.run_many::<OmniError>(&plan_key, &inputs, &list_ext, |ins| {
        let prev_in = has_prev_n3.then(|| ins[1]);
        let (prior, next_n3) = if use_broadcast_root && batch_size > 1 {
            let ctx_1 = ins[0].narrow(0, 0, 1)?;
            let pn3_1 = prev_in.map(|p| p.narrow(0, 0, 1)).transpose()?;
            let pctx_1 = omni.extract_perception_context_with_prev_n3(&ctx_1, pn3_1.as_ref())?;
            let prior_1 = omni
                .prepare_object_prior(&pctx_1, want_grounding)?
                .ok_or_else(|| OmniError::Invalid("missing object_prior".into()))?;
            let np3 = if emit_next_prev_n3 { Some(tile_batch(&pctx_1.n3, batch_size)?) } else { None };
            drop(pctx_1);
            let tiled = PreparedObjectPrior {
                spatial: tile_batch(&prior_1.spatial, batch_size)?,
                cond: tile_batch(&prior_1.cond, batch_size)?,
                grounding: prior_1.grounding.as_ref().map(|g| tile_batch(g, batch_size)).transpose()?,
            };
            (tiled, np3)
        } else {
            let pctx = omni.extract_perception_context_with_prev_n3(ins[0], prev_in)?;
            let prior = omni
                .prepare_object_prior(&pctx, want_grounding)?
                .ok_or_else(|| OmniError::Invalid("missing object_prior".into()))?;
            let np3 = if emit_next_prev_n3 {
                // When `!has_prev_n3`, `pctx.n3` is a narrowed view from the `[2*B]` batch;
                // ensure tight dense buffer so `ForwardPlans::run_many` accepts it cleanly.
                Some(if has_prev_n3 { pctx.n3 } else { ensure_tight_dense(&pctx.n3)? })
            } else {
                None
            };
            (prior, np3)
        };
        let mut out = Vec::with_capacity(4);
        out.push(prior.spatial);
        out.push(prior.cond);
        if let Some(g) = prior.grounding {
            out.push(g);
        }
        if let Some(n3) = next_n3 {
            out.push(n3);
        }
        Ok(out)
    })?;
    let next_prev_n3 = if emit_next_prev_n3 { outs.pop() } else { None };
    let grounding = if want_grounding { outs.pop() } else { None };
    let (Some(cond), Some(spatial)) = (outs.pop(), outs.pop()) else {
        return Err(OmniError::Invalid("run_batched_perception_planned: missing prior outputs".into()));
    };
    Ok((Some(PreparedObjectPrior { spatial, cond, grounding }), next_prev_n3))
}

/// Build Vision → World [`PreparedObjectPrior`] directly from the preceding imagination step's
/// V-JEPA-aligned [`FuturePyramid`] (`{ f3, f4, f5 }`) inside its own cached [`ForwardPlans`] slot
/// (`PRIOR_PLAN_FUTURE_REUSE = 1`), skipping `OmniPerceptionEncoder` and `OmniNeck` completely.
///
/// Returns `(Some(PreparedObjectPrior), next_prev_future_f3)` where `next_prev_future_f3` is
/// `future.f3.clone()` outside `run_many` (avoiding returning an input buffer verbatim as a plan
/// output), stored strictly in `BatchedOmniState::prev_future_f3` rather than exact `prev_n3`.
#[allow(clippy::too_many_arguments)]
pub(super) fn run_batched_future_prior_planned(
    omni: &FoloOmniModel,
    perception_plans: &ForwardPlans,
    externals: &[Tensor],
    future: &FuturePyramid,
    prev_n3: Option<&Tensor>,
    batch_size: usize,
    want_grounding: bool,
) -> Result<(Option<PreparedObjectPrior>, Option<Tensor>)> {
    if omni.object_prior.is_none() {
        return Ok((None, None));
    }
    let context_len = omni.config().context_len;
    let has_prev_n3 = prev_n3.is_some();
    let emit_next_prev_f3 = context_len >= 2;
    const PRIOR_PLAN_FUTURE_REUSE: u64 = 1;
    let plan_key = [
        PRIOR_PLAN_FUTURE_REUSE,
        u64::from(has_prev_n3),
        u64::from(want_grounding),
        u64::from(emit_next_prev_f3),
        context_len as u64,
        batch_size as u64,
    ];
    let mut inputs: Vec<&Tensor> = Vec::with_capacity(4);
    inputs.push(&future.f3);
    inputs.push(&future.f4);
    inputs.push(&future.f5);
    if let Some(pn3) = prev_n3 {
        inputs.push(pn3);
    }
    let list_ext = |f: &mut dyn FnMut(&Tensor)| {
        for t in externals {
            f(t);
        }
    };
    let mut outs = perception_plans.run_many::<OmniError>(&plan_key, &inputs, &list_ext, |ins| {
        let fp_in = FuturePyramid { f3: ins[0].clone(), f4: ins[1].clone(), f5: ins[2].clone() };
        let prev_in = has_prev_n3.then(|| ins[3]);
        let pctx = omni.extract_perception_context_from_future(&fp_in, prev_in)?;
        let prior = omni
            .prepare_object_prior(&pctx, want_grounding)?
            .ok_or_else(|| OmniError::Invalid("missing object_prior".into()))?;
        let mut out = Vec::with_capacity(3);
        out.push(prior.spatial);
        out.push(prior.cond);
        if let Some(g) = prior.grounding {
            out.push(g);
        }
        Ok(out)
    })?;
    let grounding = if want_grounding { outs.pop() } else { None };
    let (Some(cond), Some(spatial)) = (outs.pop(), outs.pop()) else {
        return Err(OmniError::Invalid("run_batched_future_prior_planned: missing prior outputs".into()));
    };
    let next_prev_future_f3 = emit_next_prev_f3.then(|| future.f3.clone());
    Ok((Some(PreparedObjectPrior { spatial, cond, grounding }), next_prev_future_f3))
}

/// Decode a latent tensor `[N, C_z, H_op, W_op]` using explicit `cfg.clamp_output`.
pub(super) fn decode_batched_latents<M: OmniModel>(
    model: &M,
    device: Device,
    dtype: DType,
    latents: &Tensor,
    cfg: &SampleConfig,
) -> Result<Tensor> {
    cfg.validate()?;
    let codec = model.codec();
    let c_z = codec.latent_channels();
    let (n, c, h, w) = latents.dims4().map_err(|_| {
        OmniError::Invalid(format!(
            "BatchedOmniRolloutEngine::decode_latents: expected [N, {c_z}, H, W], got {:?}",
            latents.dims()
        ))
    })?;
    if n == 0 || c != c_z || h == 0 || w == 0 {
        return Err(OmniError::Invalid(format!(
            "BatchedOmniRolloutEngine::decode_latents: invalid shape [{n}, {c}, {h}, {w}]"
        )));
    }
    if latents.device() != device {
        return Err(OmniError::Invalid(format!(
            "BatchedOmniRolloutEngine::decode_latents: device {:?} != engine device {device:?}",
            latents.device()
        )));
    }
    let _ng = no_grad();
    with_autocast(false, || -> Result<Tensor> {
        let mut z = ensure_tight_dense(latents)?;
        if z.dtype() != dtype {
            z = z.to_dtype(dtype)?;
        }
        if codec.is_pixel_identity() {
            if cfg.clamp_output { Ok(z.clamp(-1.0, 1.0)?) } else { Ok(z) }
        } else {
            Ok(codec.decode(&z)?.mul_scalar(2.0)?.sub_scalar(1.0)?)
        }
    })
}

/// Decode the leading `active_branches` (`<= B`) branches of `step_future` in ONE batched
/// `decode_future_head_eval` pass using `future_head_plans`.
pub(super) fn decode_active_branch_detections_inner(
    omni: &FoloOmniModel,
    device: Device,
    future_head_plans: &ForwardPlans,
    step_future: &FuturePyramid,
    active_branches: usize,
    nms: &NmsConfig,
    iou_alpha: f32,
) -> Result<Vec<Vec<Detection>>> {
    let (b, _, _, _) = step_future.f3.dims4().map_err(|_| {
        OmniError::Invalid(format!(
            "BatchedOmniRolloutEngine::decode_branch_detections: expected 4-D f3, got {:?}",
            step_future.f3.dims()
        ))
    })?;
    if active_branches > b {
        return Err(OmniError::Invalid(format!(
            "BatchedOmniRolloutEngine::decode_branch_detections: active_branches ({active_branches}) > batch ({b})"
        )));
    }
    if active_branches == 0 {
        return Ok(Vec::new());
    }
    check_wasm_gpu_readback(device, "BatchedOmniRolloutEngine::decode_branch_detections")?;
    let input_hw = future_pyramid_pixel_hw(step_future, omni)?;
    let _ng = no_grad();
    with_autocast(false, || -> Result<Vec<Vec<Detection>>> {
        let sliced;
        let fp = if active_branches == b {
            step_future
        } else {
            sliced = FuturePyramid {
                f3: step_future.f3.narrow(0, 0, active_branches)?.contiguous()?,
                f4: step_future.f4.narrow(0, 0, active_branches)?.contiguous()?,
                f5: step_future.f5.narrow(0, 0, active_branches)?.contiguous()?,
            };
            &sliced
        };
        omni.decode_future_detections_planned(fp, input_hw, nms, iou_alpha, Some(future_head_plans))
    })
}
