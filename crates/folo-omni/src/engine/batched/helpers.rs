//! Validation and state-materialization helpers for [`super::BatchedOmniRolloutEngine`].

use folo_core::{DType, Device, Tensor, no_grad};

use crate::error::{OmniError, Result};
use crate::model::FuturePyramid;

use super::super::OmniModel;
use super::super::helpers::{
    encode_prev_n3_from_context, ensure_tight_dense, make_prev_n3_tag, resolve_restored_prev_n3, tile_batch,
    validate_action_history, validate_future_pyramid, validate_memory, validate_prev_n3,
};
use super::super::rollout::OmniRolloutState;
use super::state::BatchedOmniState;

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
    Ok(BatchedOmniState {
        context,
        action_history,
        memory,
        last_future,
        prev_n3,
        prev_n3_tag,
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
    let (prev_n3, prev_n3_tag) = resolve_restored_prev_n3(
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
    )?;
    Ok(BatchedOmniState {
        context,
        action_history,
        memory,
        last_future,
        prev_n3,
        prev_n3_tag,
        batch_size,
        step: state.step,
        seed: state.seed,
        philox_counter: state.philox_counter,
    })
}
