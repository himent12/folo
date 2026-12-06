//! Internal tensor-tiling, action-batch encoding, and state-validation helpers for
//! [`super::BatchedRolloutEngine`].

use folo_core::{DType, Device, Tensor, no_grad};
use folo_data::world::Action;

use crate::config::WorldActionConfig;
use crate::error::{Result, WorldError};
use crate::model::WorldModel;

/// Ensure `t` is a detached, contiguous, zero-offset tensor whose backing storage length matches
/// `t.numel()` exactly (avoiding GPU `ForwardPlans` replay misses or `B×` VRAM retention when a
/// tensor originates from a `narrow()` slice).
pub(super) fn ensure_tight_dense(t: &Tensor) -> Result<Tensor> {
    let tight =
        t.is_contiguous() && t.layout().offset() == 0 && t.with_view(|v| v.storage.len()) == t.numel();
    if tight {
        return Ok(t.detach());
    }
    let _ng = no_grad();
    let dst = Tensor::zeros_like(t)?;
    dst.copy_from(t)?;
    Ok(dst)
}

/// Validate that `dims` element count and byte size for `dtype` do not exceed `isize::MAX`
/// (Rust's `Vec` / slice byte limit, crucial on 32-bit `wasm32`).
pub(super) fn checked_shape_bytes(dims: &[usize], dtype: DType, label: &str) -> Result<usize> {
    let mut numel = 1usize;
    for &d in dims {
        numel = numel
            .checked_mul(d)
            .ok_or_else(|| WorldError::Invalid(format!("{label}: shape {dims:?} overflows element count")))?;
    }
    let bytes = numel.checked_mul(dtype.size_in_bytes()).ok_or_else(|| {
        WorldError::Invalid(format!("{label}: shape {dims:?} ({dtype}) overflows byte size"))
    })?;
    if bytes > isize::MAX as usize {
        return Err(WorldError::Invalid(format!(
            "{label}: shape {dims:?} ({dtype}, {bytes} bytes) exceeds allocation limit {}",
            isize::MAX
        )));
    }
    Ok(bytes)
}

/// Broadcast a `[1, d1, ...]` tensor to a tight, contiguous `[batch_size, d1, ...]` tensor on the
/// same device without host transfers.
pub(super) fn tile_batch(single: &Tensor, batch_size: usize) -> Result<Tensor> {
    let dims = single.dims();
    if dims.is_empty() || dims[0] != 1 {
        return Err(WorldError::Invalid(format!("tile_batch: expected leading batch dim 1, got {dims:?}")));
    }
    if batch_size == 1 {
        return ensure_tight_dense(single);
    }
    let mut target = dims.to_vec();
    target[0] = batch_size;
    checked_shape_bytes(&target, single.dtype(), "tile_batch")?;
    Ok(single.broadcast_to(target)?.contiguous()?)
}

pub(super) fn init_batched_memory<W: WorldModel>(
    model: &W,
    batch_size: usize,
    latent_hw: [usize; 2],
    dtype: DType,
    device: Device,
) -> Result<Option<Tensor>> {
    let Some(shape) = model.memory_shape(batch_size, latent_hw) else {
        return Ok(None);
    };
    if shape.contains(&0) {
        return Err(WorldError::Invalid(format!(
            "BatchedRolloutEngine: invalid memory_shape {shape:?} for batch_size {batch_size}, latent_hw {latent_hw:?}"
        )));
    }
    checked_shape_bytes(&shape, dtype, "BatchedRolloutEngine memory")?;
    Ok(Some(Tensor::zeros_with(shape, dtype, device)?))
}

pub(super) fn empty_batched_action_history(
    cfg: &WorldActionConfig,
    batch_size: usize,
    context_len: usize,
    dtype: DType,
    device: Device,
) -> Result<Tensor> {
    Ok(match *cfg {
        WorldActionConfig::Discrete { num_actions } => {
            checked_shape_bytes(
                &[batch_size, context_len],
                DType::U32,
                "BatchedRolloutEngine action_history",
            )?;
            Tensor::full_with([batch_size, context_len], num_actions as f64, DType::U32, device)?
        }
        WorldActionConfig::Continuous { dim } => {
            let stride = dim.checked_add(1).ok_or_else(|| {
                WorldError::Invalid(format!("BatchedRolloutEngine: continuous action dim {dim} overflows"))
            })?;
            checked_shape_bytes(
                &[batch_size, context_len, stride],
                dtype,
                "BatchedRolloutEngine action_history",
            )?;
            Tensor::zeros_with([batch_size, context_len, stride], dtype, device)?
        }
    })
}

pub(super) fn build_single_action_history(
    cfg: &WorldActionConfig,
    context_len: usize,
    context_actions: &[Action],
    dtype: DType,
    device: Device,
) -> Result<Tensor> {
    build_batched_action_history(cfg, context_len, &[context_actions], dtype, device)
}

pub(super) fn build_batched_action_history(
    cfg: &WorldActionConfig,
    context_len: usize,
    episode_actions: &[&[Action]],
    dtype: DType,
    device: Device,
) -> Result<Tensor> {
    let b = episode_actions.len();
    if b == 0 {
        return Err(WorldError::Invalid(
            "build_batched_action_history: episode_actions cannot be empty".into(),
        ));
    }
    let max_keep = context_len.saturating_sub(1);
    if max_keep == 0 || episode_actions.iter().all(|a| a.is_empty()) {
        return empty_batched_action_history(cfg, b, context_len, dtype, device);
    }
    match *cfg {
        WorldActionConfig::Discrete { num_actions } => {
            checked_shape_bytes(&[b, context_len], DType::U32, "BatchedRolloutEngine action_history")?;
            let mut buf = vec![num_actions as u32; b * context_len];
            for (branch, context_actions) in episode_actions.iter().enumerate() {
                let keep = context_actions.len().min(max_keep);
                if keep == 0 {
                    continue;
                }
                let tail_start = context_actions.len() - keep;
                let tail = &context_actions[tail_start..];
                let row_base = branch * context_len;
                let start_slot = context_len - keep;
                for (offset, act) in tail.iter().enumerate() {
                    match act {
                        Action::Discrete(idx) if (*idx as usize) < num_actions => {
                            buf[row_base + start_slot + offset] = *idx;
                        }
                        other => {
                            return Err(WorldError::Invalid(format!(
                                "branch {branch} context_actions[{}] {other:?} invalid for Discrete({num_actions})",
                                tail_start + offset
                            )));
                        }
                    }
                }
            }
            let t = Tensor::from_vec(buf, [b, context_len])?;
            Ok(if device.is_cpu() { t } else { t.to_device(device)? })
        }
        WorldActionConfig::Continuous { dim } => {
            let stride = dim.checked_add(1).ok_or_else(|| {
                WorldError::Invalid(format!("BatchedRolloutEngine: continuous action dim {dim} overflows"))
            })?;
            checked_shape_bytes(&[b, context_len, stride], dtype, "BatchedRolloutEngine action_history")?;
            let mut buf = vec![0.0f32; b * context_len * stride];
            for (branch, context_actions) in episode_actions.iter().enumerate() {
                let keep = context_actions.len().min(max_keep);
                if keep == 0 {
                    continue;
                }
                let tail_start = context_actions.len() - keep;
                let tail = &context_actions[tail_start..];
                let row_base = branch * context_len * stride;
                let start_slot = context_len - keep;
                for (offset, act) in tail.iter().enumerate() {
                    match act {
                        Action::Continuous(vals)
                            if vals.len() == dim && vals.iter().all(|v| v.is_finite()) =>
                        {
                            let base = row_base + (start_slot + offset) * stride;
                            buf[base..base + dim].copy_from_slice(vals);
                            buf[base + dim] = 1.0;
                        }
                        other => {
                            return Err(WorldError::Invalid(format!(
                                "branch {branch} context_actions[{}] {other:?} invalid for Continuous({dim})",
                                tail_start + offset
                            )));
                        }
                    }
                }
            }
            let mut t = Tensor::from_vec(buf, [b, context_len, stride])?;
            if dtype != DType::F32 {
                t = t.to_dtype(dtype)?;
            }
            Ok(if device.is_cpu() { t } else { t.to_device(device)? })
        }
    }
}

pub(super) fn prepare_action_batch_tensor(
    action_cfg: &WorldActionConfig,
    actions: &[Action],
    batch_size: usize,
    use_history: bool,
    dtype: DType,
    device: Device,
) -> Result<Tensor> {
    if actions.len() != batch_size {
        return Err(WorldError::Invalid(format!(
            "BatchedRolloutEngine::step_batch: got {} actions for batch_size {batch_size}",
            actions.len()
        )));
    }
    match action_cfg {
        WorldActionConfig::Discrete { num_actions } => {
            let mut ids = Vec::with_capacity(batch_size);
            for (branch, act) in actions.iter().enumerate() {
                match act {
                    Action::Discrete(idx) if (*idx as usize) < *num_actions => ids.push(*idx),
                    Action::Discrete(idx) => {
                        return Err(WorldError::Invalid(format!(
                            "BatchedRolloutEngine::step_batch: actions[{branch}] discrete action {idx} out of range 0..{num_actions}"
                        )));
                    }
                    other => {
                        return Err(WorldError::Invalid(format!(
                            "BatchedRolloutEngine::step_batch: actions[{branch}] {other:?} does not match Discrete({num_actions})"
                        )));
                    }
                }
            }
            let t = if use_history {
                Tensor::from_vec(ids, [batch_size, 1])?
            } else {
                Tensor::from_vec(ids, [batch_size])?
            };
            Ok(if device.is_cpu() { t } else { t.to_device(device)? })
        }
        WorldActionConfig::Continuous { dim } => {
            let stride = if use_history { *dim + 1 } else { *dim };
            let mut buf = Vec::with_capacity(batch_size * stride);
            for (branch, act) in actions.iter().enumerate() {
                match act {
                    Action::Continuous(vals) => {
                        if vals.len() != *dim {
                            return Err(WorldError::Invalid(format!(
                                "BatchedRolloutEngine::step_batch: actions[{branch}] continuous length {} != expected dim {dim}",
                                vals.len()
                            )));
                        }
                        if vals.iter().any(|v| !v.is_finite()) {
                            return Err(WorldError::Invalid(format!(
                                "BatchedRolloutEngine::step_batch: actions[{branch}] contains non-finite value"
                            )));
                        }
                        buf.extend_from_slice(vals);
                        if use_history {
                            buf.push(1.0);
                        }
                    }
                    other => {
                        return Err(WorldError::Invalid(format!(
                            "BatchedRolloutEngine::step_batch: actions[{branch}] {other:?} does not match Continuous({dim})"
                        )));
                    }
                }
            }
            let mut t = if use_history {
                Tensor::from_vec(buf, [batch_size, 1, *dim + 1])?
            } else {
                Tensor::from_vec(buf, [batch_size, *dim])?
            };
            if dtype != DType::F32 {
                t = t.to_dtype(dtype)?;
            }
            if !device.is_cpu() {
                t = t.to_device(device)?;
            }
            Ok(t)
        }
    }
}

pub(super) fn validate_action_history(
    action_history: &Tensor,
    action_cfg: &WorldActionConfig,
    batch_size: usize,
    context_len: usize,
    device: Device,
    dtype: DType,
    caller: &str,
) -> Result<()> {
    let expected_dt = match action_cfg {
        WorldActionConfig::Discrete { .. } => DType::U32,
        WorldActionConfig::Continuous { .. } => dtype,
    };
    let valid_shape = match action_cfg {
        WorldActionConfig::Discrete { .. } => action_history.dims() == [batch_size, context_len],
        WorldActionConfig::Continuous { dim } => action_history.dims() == [batch_size, context_len, dim + 1],
    };
    if !valid_shape || action_history.device() != device || action_history.dtype() != expected_dt {
        return Err(WorldError::Invalid(format!(
            "{caller}: invalid action_history ({:?}, {:?}, {})",
            action_history.dims(),
            action_history.device(),
            action_history.dtype(),
        )));
    }
    Ok(())
}

pub(super) fn validate_memory<W: WorldModel>(
    model: &W,
    memory: &Option<Tensor>,
    batch_size: usize,
    latent_hw: [usize; 2],
    device: Device,
    dtype: DType,
    caller: &str,
) -> Result<()> {
    match (model.memory_shape(batch_size, latent_hw), memory) {
        (None, None) => Ok(()),
        (Some(expected_shape), _) if expected_shape.contains(&0) => Err(WorldError::Invalid(format!(
            "{caller}: invalid memory_shape {expected_shape:?} for batch_size {batch_size}, latent_hw {latent_hw:?}"
        ))),
        (Some(expected_shape), Some(mem)) => {
            if mem.dims() != expected_shape || mem.device() != device || mem.dtype() != dtype {
                return Err(WorldError::Invalid(format!(
                    "{caller}: invalid memory ({:?}, {:?}, {}), expected ({expected_shape:?}, {:?}, {})",
                    mem.dims(),
                    mem.device(),
                    mem.dtype(),
                    device,
                    dtype,
                )));
            }
            Ok(())
        }
        (Some(expected_shape), None) => Err(WorldError::Invalid(format!(
            "{caller}: missing recurrent memory tensor (expected {expected_shape:?})"
        ))),
        (None, Some(mem)) => Err(WorldError::Invalid(format!(
            "{caller}: unexpected recurrent memory tensor {:?} for stateless model",
            mem.dims()
        ))),
    }
}
