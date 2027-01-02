//! Internal tensor-tiling, action-batch encoding, and state-validation helpers for
//! [`super::BatchedRolloutEngine`].

use std::cell::Cell;
use std::collections::HashMap;

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad, with_autocast};
use folo_data::world::Action;
use folo_gpu::ForwardPlans;

use crate::codec::{to_device_dtype, to_device_if_needed};
use crate::config::WorldActionConfig;
use crate::error::{Result, WorldError};
use crate::model::WorldModel;
use crate::sampler::{SampleConfig, canonical_f32_bits, sample_next_frame_from_noise_with_memory};

/// Validate codec/config invariants shared by [`crate::RolloutEngine`] and
/// [`super::BatchedRolloutEngine`], returning `(c_z, ds, latent_h, latent_w)`.
#[doc(hidden)]
pub fn validate_rollout_model<W: WorldModel + ?Sized>(
    model: &W,
    caller: &str,
) -> Result<(usize, usize, usize, usize)> {
    let cfg = model.config();
    let codec = model.codec();
    let (c_z, ds) = (codec.latent_channels(), codec.spatial_downsample());
    invalid_if!(
        c_z == 0 || ds == 0,
        "{caller}: codec latent_channels ({c_z}) and spatial_downsample ({ds}) must be >= 1"
    );
    invalid_if!(
        c_z != cfg.latent_channels,
        "{caller}: codec latent_channels ({c_z}) != model.config().latent_channels ({}); wrap latent backbones with a paired SpatialCodec (e.g. LatentFlowWorldModel)",
        cfg.latent_channels
    );
    invalid_if!(
        cfg.latent_space && codec.is_pixel_identity(),
        "{caller}: latent-space model (latent_space=true) cannot run with PixelIdentityCodec; pair it with a SpatialCodec via LatentFlowWorldModel"
    );
    let [w, h] = cfg.image_size;
    invalid_if!(
        !(w as usize).is_multiple_of(ds) || !(h as usize).is_multiple_of(ds),
        "{caller}: image_size [{w}, {h}] must be divisible by codec spatial_downsample {ds}"
    );
    Ok((c_z, ds, (h as usize) / ds, (w as usize) / ds))
}

/// Encode `[-1, 1]` RGB context tensor `[B, 3 * L, H, W]` through `model.codec()` into
/// `[B, C_z * L, H_z, W_z]` aligned to `(device, dtype)`.
pub(crate) fn encode_context_rgb<W: WorldModel>(
    model: &W,
    ctx_rgb: Tensor,
    batch_size: usize,
    device: Device,
    dtype: DType,
    tight: bool,
) -> Result<Tensor> {
    let cfg = model.config();
    let codec = model.codec();
    let (c_z, ds) = (codec.latent_channels(), codec.spatial_downsample());
    let _ng = no_grad();
    with_autocast(false, || -> Result<Tensor> {
        let mut ctx = if codec.is_pixel_identity() {
            ctx_rgb
        } else {
            let [w, h] = cfg.image_size;
            let total_frames = batch_size.checked_mul(cfg.context_len).ok_or_else(|| {
                WorldError::Invalid(format!(
                    "encode_context_rgb: batch {batch_size} * context_len {} overflows",
                    cfg.context_len
                ))
            })?;
            let latents = {
                let pixels_neg_one = ctx_rgb.reshape([total_frames, 3, h as usize, w as usize])?;
                drop(ctx_rgb);
                codec.encode_neg_one(&pixels_neg_one)?
            };
            let (lb, lc, lh, lw) = latents.dims4()?;
            invalid_if!(
                lb != total_frames || lc != c_z || lh != (h as usize) / ds || lw != (w as usize) / ds,
                "codec::encode returned {:?}, expected [{total_frames}, {c_z}, {}, {}]",
                latents.dims(),
                (h as usize) / ds,
                (w as usize) / ds
            );
            latents.reshape([batch_size, c_z * cfg.context_len, lh, lw])?
        };
        if tight {
            ctx = ensure_tight_dense(&ctx)?;
        }
        to_device_dtype(ctx, device, dtype)
    })
}

/// Validate `context_actions.len() <= frames.len().saturating_sub(1)` for frame-based resets.
pub(crate) fn validate_context_actions_len(
    frames_len: usize,
    actions_len: usize,
    caller: impl std::fmt::Display,
) -> Result<()> {
    let max_actions = frames_len.saturating_sub(1);
    invalid_if!(
        actions_len > max_actions,
        "{caller}: got {actions_len} context_actions for {frames_len} frames (at most {max_actions} transitions between consecutive frames)"
    );
    Ok(())
}

/// Validate `(context, action_history, memory)` together, returning `(latent_h, latent_w)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn validate_full_state<W: WorldModel>(
    model: &W,
    context: &Tensor,
    action_history: &Tensor,
    memory: &Option<Tensor>,
    batch_size: usize,
    device: Device,
    dtype: DType,
    caller: &str,
) -> Result<(usize, usize)> {
    let cfg = model.config();
    let expected_c = model.codec().latent_channels() * cfg.context_len;
    let (h, w) = validate_state_context(context, batch_size, expected_c, device, dtype, caller)?;
    validate_action_history(action_history, &cfg.action, batch_size, cfg.context_len, device, dtype, caller)?;
    validate_memory(model, memory, batch_size, [h, w], device, dtype, caller)?;
    Ok((h, w))
}

/// Validate a 4-D state context tensor `[expected_b, expected_c, H>0, W>0]` on `(device, dtype)`.
pub(crate) fn validate_state_context(
    context: &Tensor,
    expected_b: usize,
    expected_c: usize,
    device: Device,
    dtype: DType,
    caller: &str,
) -> Result<(usize, usize)> {
    let (b, c, h, w) = context
        .dims4()
        .map_err(|_| WorldError::Invalid(format!("{caller}: invalid context shape {:?}", context.dims())))?;
    invalid_if!(
        b != expected_b || c != expected_c || h == 0 || w == 0,
        "{caller}: context shape [{b}, {c}, {h}, {w}] does not match [{expected_b}, {expected_c}, H>0, W>0]"
    );
    invalid_if!(
        context.device() != device || context.dtype() != dtype,
        "{caller}: state ({:?}, {}) does not match engine ({device:?}, {dtype})",
        context.device(),
        context.dtype()
    );
    Ok((h, w))
}

/// Validate `sampled.memory` against `expected_mem_shape` and align dtype to `engine_dtype`.
pub(crate) fn validate_step_memory(
    expected_mem_shape: Option<[usize; 4]>,
    memory: Option<Tensor>,
    engine_device: Device,
    engine_dtype: DType,
    caller: &str,
) -> Result<Option<Tensor>> {
    match (expected_mem_shape, memory) {
        (Some(exp_shape), Some(next_mem)) => {
            invalid_if!(
                next_mem.dims() != exp_shape || next_mem.device() != engine_device,
                "{caller}: model returned memory ({:?}, {:?}), expected ({exp_shape:?}, {engine_device:?})",
                next_mem.dims(),
                next_mem.device(),
            );
            Ok(Some(if next_mem.dtype() == engine_dtype {
                next_mem
            } else {
                next_mem.to_dtype(engine_dtype)?
            }))
        }
        (Some(exp_shape), None) => Err(WorldError::Invalid(format!(
            "{caller}: stateful model omitted memory_out (expected {exp_shape:?})"
        ))),
        (None, Some(next_mem)) => Err(WorldError::Invalid(format!(
            "{caller}: stateless model unexpectedly returned memory_out {:?}",
            next_mem.dims()
        ))),
        (None, None) => Ok(None),
    }
}

/// Generate initial noise for one rollout step from its seed and counter.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn sample_step_z0(
    batch: usize,
    c_z: usize,
    h: usize,
    w: usize,
    seed: u64,
    rng_counter: u64,
    deterministic_init: bool,
    dtype: DType,
    device: Device,
) -> Result<Tensor> {
    if deterministic_init {
        Ok(Tensor::zeros_with([batch, c_z, h, w], dtype, device)?)
    } else {
        let mut step_rng = Rng::seed(folo_data::mix_seed(&[seed, rng_counter, 0x574F_524C]));
        Ok(Tensor::randn_on([batch, c_z, h, w], 0.0, 1.0, dtype, device, &mut step_rng)?)
    }
}

/// Gather rows `slots` along dim 0 from `(context, action_history, memory)`, optionally ensuring
/// tight zero-offset dense storage.
pub(crate) fn select_state_rows(
    context: &Tensor,
    action_history: &Tensor,
    memory: Option<&Tensor>,
    slots: &[usize],
    device: Device,
    tight: bool,
) -> Result<(Tensor, Tensor, Option<Tensor>)> {
    let _ng = no_grad();
    let ids: Vec<u32> = slots.iter().map(|&s| s as u32).collect();
    let idx = to_device_if_needed(Tensor::from_vec(ids, [slots.len()])?, device)?;
    let gather = |t: &Tensor| -> Result<Tensor> {
        let sel = t.index_select(0, &idx)?;
        if tight { ensure_tight_dense(&sel) } else { Ok(sel) }
    };
    Ok((gather(context)?, gather(action_history)?, memory.map(gather).transpose()?))
}

/// Ensure `t` is a detached, contiguous, zero-offset tensor whose backing storage length matches
/// `t.numel()` exactly (avoiding GPU `ForwardPlans` replay misses or `B×` VRAM retention when a
/// tensor originates from a `narrow()` slice).
#[doc(hidden)]
pub fn ensure_tight_dense(t: &Tensor) -> Result<Tensor> {
    let tight =
        t.is_contiguous() && t.layout().offset() == 0 && t.with_view(|v| v.storage.len()) == t.numel();
    if tight {
        return Ok(t.detach());
    }
    dense_copy(t)
}

/// Copy `t` into dense storage of its own.
fn dense_copy(t: &Tensor) -> Result<Tensor> {
    let _ng = no_grad();
    let dst = Tensor::zeros_like(t)?;
    dst.copy_from(t)?;
    Ok(dst)
}

/// Copy a memory state that is still read after other model calls. It is the model's own output tensor, and a
/// custom model may write its next output into the same buffer.
pub(crate) fn own_memory(memory: &mut Option<Tensor>) -> Result<()> {
    if let Some(memory) = memory {
        *memory = dense_copy(memory)?;
    }
    Ok(())
}

/// Validate that `dims` element count and byte size for `dtype` do not exceed `isize::MAX`
/// (Rust's `Vec` / slice byte limit, crucial on 32-bit `wasm32`).
#[doc(hidden)]
pub fn checked_shape_bytes(dims: &[usize], dtype: DType, label: &str) -> Result<usize> {
    let numel = dims
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| WorldError::Invalid(format!("{label}: shape {dims:?} overflows element count")))?;
    let bytes = numel.checked_mul(dtype.size_in_bytes()).ok_or_else(|| {
        WorldError::Invalid(format!("{label}: shape {dims:?} ({dtype}) overflows byte size"))
    })?;
    invalid_if!(
        bytes > isize::MAX as usize,
        "{label}: shape {dims:?} ({dtype}, {bytes} bytes) exceeds allocation limit {}",
        isize::MAX
    );
    Ok(bytes)
}

/// Broadcast a `[1, d1, ...]` tensor to a tight, contiguous `[batch_size, d1, ...]` tensor on the
/// same device without host transfers.
#[doc(hidden)]
pub fn tile_batch(single: &Tensor, batch_size: usize) -> Result<Tensor> {
    let dims = single.dims();
    invalid_if!(dims.is_empty() || dims[0] != 1, "tile_batch: expected leading batch dim 1, got {dims:?}");
    if batch_size == 1 {
        return ensure_tight_dense(single);
    }
    let mut target = dims.to_vec();
    target[0] = batch_size;
    checked_shape_bytes(&target, single.dtype(), "tile_batch")?;
    Ok(single.broadcast_to(target)?.contiguous()?)
}

/// Allocate a zero-initialised recurrent memory tensor with explicit `mem_dtype` when `shape` is `Some`.
#[doc(hidden)]
pub fn init_memory_with_dtype(
    shape: Option<[usize; 4]>,
    batch_size: usize,
    latent_hw: [usize; 2],
    mem_dtype: DType,
    device: Device,
    caller: &str,
) -> Result<Option<Tensor>> {
    let Some(shape) = shape else {
        return Ok(None);
    };
    invalid_if!(
        shape.contains(&0),
        "{caller}: invalid memory_shape {shape:?} for batch_size {batch_size}, latent_hw {latent_hw:?}"
    );
    checked_shape_bytes(&shape, mem_dtype, caller)?;
    Ok(Some(Tensor::zeros_with(shape, mem_dtype, device)?))
}

pub(crate) fn init_batched_memory<W: WorldModel>(
    model: &W,
    batch_size: usize,
    latent_hw: [usize; 2],
    dtype: DType,
    device: Device,
) -> Result<Option<Tensor>> {
    init_memory_with_dtype(
        model.memory_shape(batch_size, latent_hw),
        batch_size,
        latent_hw,
        model.memory_dtype(dtype),
        device,
        "BatchedRolloutEngine memory",
    )
}

/// Pre-cache discrete action tensors `0..num_actions` (plus optional null token at `num_actions`) on `device`.
#[doc(hidden)]
pub fn build_discrete_action_cache(
    cfg: &WorldActionConfig,
    use_history: bool,
    include_null: bool,
    device: Device,
) -> Result<Vec<Tensor>> {
    let WorldActionConfig::Discrete { num_actions } = *cfg else {
        return Ok(Vec::new());
    };
    let shape: &[usize] = if use_history { &[1, 1] } else { &[1] };
    let count = num_actions + usize::from(include_null);
    (0..count).map(|i| Ok(Tensor::full_with(shape, i as f64, DType::U32, device)?)).collect()
}

/// Build an initial batched action-history tensor filled with null tokens.
#[doc(hidden)]
pub fn empty_batched_action_history(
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

/// Build a single-episode (`B = 1`) right-aligned action history tensor from chronological `context_actions`.
#[doc(hidden)]
pub fn build_single_action_history(
    cfg: &WorldActionConfig,
    context_len: usize,
    context_actions: &[Action],
    dtype: DType,
    device: Device,
) -> Result<Tensor> {
    build_batched_action_history(cfg, context_len, &[context_actions], dtype, device)
}

fn visit_action_tail(
    episode_actions: &[&[Action]],
    context_len: usize,
    mut on_act: impl FnMut(usize, usize, usize, &Action) -> Result<()>,
) -> Result<()> {
    let max_keep = context_len.saturating_sub(1);
    for (branch, context_actions) in episode_actions.iter().enumerate() {
        let keep = context_actions.len().min(max_keep);
        if keep == 0 {
            continue;
        }
        let (tail_start, start_slot) = (context_actions.len() - keep, context_len - keep);
        for (offset, act) in context_actions[tail_start..].iter().enumerate() {
            on_act(branch, start_slot + offset, tail_start + offset, act)?;
        }
    }
    Ok(())
}

pub(super) fn build_batched_action_history(
    cfg: &WorldActionConfig,
    context_len: usize,
    episode_actions: &[&[Action]],
    dtype: DType,
    device: Device,
) -> Result<Tensor> {
    let b = episode_actions.len();
    invalid_if!(b == 0, "build_batched_action_history: episode_actions cannot be empty");
    if context_len <= 1 || episode_actions.iter().all(|a| a.is_empty()) {
        return empty_batched_action_history(cfg, b, context_len, dtype, device);
    }
    match *cfg {
        WorldActionConfig::Discrete { num_actions } => {
            checked_shape_bytes(&[b, context_len], DType::U32, "BatchedRolloutEngine action_history")?;
            let mut buf = vec![num_actions as u32; b * context_len];
            visit_action_tail(episode_actions, context_len, |branch, slot, orig_i, act| match *act {
                Action::Discrete(idx) if (idx as usize) < num_actions => {
                    buf[branch * context_len + slot] = idx;
                    Ok(())
                }
                ref other => Err(WorldError::Invalid(format!(
                    "branch {branch} context_actions[{orig_i}] {other:?} invalid for Discrete({num_actions})"
                ))),
            })?;
            to_device_if_needed(Tensor::from_vec(buf, [b, context_len])?, device)
        }
        WorldActionConfig::Continuous { dim } => {
            let stride = dim.checked_add(1).ok_or_else(|| {
                WorldError::Invalid(format!("BatchedRolloutEngine: continuous action dim {dim} overflows"))
            })?;
            checked_shape_bytes(&[b, context_len, stride], dtype, "BatchedRolloutEngine action_history")?;
            let mut buf = vec![0.0f32; b * context_len * stride];
            visit_action_tail(episode_actions, context_len, |branch, slot, orig_i, act| match act {
                Action::Continuous(vals) if vals.len() == dim && vals.iter().all(|v| v.is_finite()) => {
                    let base = (branch * context_len + slot) * stride;
                    buf[base..base + dim].copy_from_slice(vals);
                    buf[base + dim] = 1.0;
                    Ok(())
                }
                other => Err(WorldError::Invalid(format!(
                    "branch {branch} context_actions[{orig_i}] {other:?} invalid for Continuous({dim})"
                ))),
            })?;
            to_device_dtype(Tensor::from_vec(buf, [b, context_len, stride])?, device, dtype)
        }
    }
}

/// Build a batched null action token tensor on `(dtype, device)`.
#[doc(hidden)]
pub fn null_action_batch_tensor(
    cfg: &WorldActionConfig,
    batch_size: usize,
    use_history: bool,
    dtype: DType,
    device: Device,
) -> Result<Tensor> {
    Ok(match *cfg {
        WorldActionConfig::Discrete { num_actions } => {
            let shape: &[usize] = if use_history { &[batch_size, 1] } else { &[batch_size] };
            Tensor::full_with(shape, num_actions as f64, DType::U32, device)?
        }
        WorldActionConfig::Continuous { dim } => {
            let shape: &[usize] =
                if use_history { &[batch_size, 1, dim + 1] } else { &[batch_size, dim + 1] };
            Tensor::zeros_with(shape, dtype, device)?
        }
    })
}

/// Build a single-item (`B = 1`) null action token on `(dtype, device)`.
#[doc(hidden)]
pub fn null_action_step_tensor(
    cfg: &WorldActionConfig,
    use_history: bool,
    dtype: DType,
    device: Device,
) -> Result<Tensor> {
    null_action_batch_tensor(cfg, 1, use_history, dtype, device)
}

/// Validate a slice of actions against `action_cfg`.
#[doc(hidden)]
pub fn validate_action_slice(action_cfg: &WorldActionConfig, actions: &[Action], caller: &str) -> Result<()> {
    for (idx, act) in actions.iter().enumerate() {
        match (action_cfg, act) {
            (WorldActionConfig::Discrete { num_actions }, Action::Discrete(a)) => {
                invalid_if!(
                    (*a as usize) >= *num_actions,
                    "{caller}: actions[{idx}] discrete action {a} out of range 0..{num_actions}"
                );
            }
            (WorldActionConfig::Continuous { dim }, Action::Continuous(vals)) => {
                invalid_if!(
                    vals.len() != *dim,
                    "{caller}: actions[{idx}] continuous action length {} != expected dim {dim}",
                    vals.len()
                );
                invalid_if!(
                    vals.iter().any(|v| !v.is_finite()),
                    "{caller}: actions[{idx}] continuous action contains non-finite value"
                );
            }
            (cfg, other) => {
                invalid_if!(true, "{caller}: actions[{idx}] {other:?} does not match {cfg:?}");
            }
        }
    }
    Ok(())
}

/// Validate and pack a single (`B = 1`) step action on `(dtype, device)`.
#[doc(hidden)]
pub fn encode_single_action_tensor(
    action_cfg: &WorldActionConfig,
    action: &Action,
    use_history: bool,
    dtype: DType,
    device: Device,
) -> Result<Tensor> {
    prepare_action_batch_tensor_for(
        action_cfg,
        std::slice::from_ref(action),
        1,
        use_history,
        dtype,
        device,
        "encode_single_action_tensor",
    )
}

/// Validate and pack the actions for one step on the rollout device with an explicit caller label.
#[doc(hidden)]
pub fn prepare_action_batch_tensor_for(
    action_cfg: &WorldActionConfig,
    actions: &[Action],
    batch_size: usize,
    use_history: bool,
    dtype: DType,
    device: Device,
    caller: &str,
) -> Result<Tensor> {
    invalid_if!(
        actions.len() != batch_size,
        "{caller}: got {} actions for batch_size {batch_size}",
        actions.len()
    );
    match *action_cfg {
        WorldActionConfig::Discrete { num_actions } => {
            let mut ids = Vec::with_capacity(batch_size);
            for (idx, act) in actions.iter().enumerate() {
                match *act {
                    Action::Discrete(a) if (a as usize) < num_actions => ids.push(a),
                    Action::Discrete(a) => invalid_if!(
                        true,
                        "{caller}: actions[{idx}] discrete action {a} out of range 0..{num_actions}"
                    ),
                    ref other => {
                        invalid_if!(true, "{caller}: actions[{idx}] {other:?} does not match {action_cfg:?}")
                    }
                }
            }
            let shape: &[usize] = if use_history { &[batch_size, 1] } else { &[batch_size] };
            to_device_if_needed(Tensor::from_vec(ids, shape)?, device)
        }
        WorldActionConfig::Continuous { dim } => {
            let stride = dim + usize::from(use_history);
            let mut buf = Vec::with_capacity(batch_size * stride);
            for (idx, act) in actions.iter().enumerate() {
                match act {
                    Action::Continuous(vals) => {
                        invalid_if!(
                            vals.len() != dim,
                            "{caller}: actions[{idx}] continuous action length {} != expected dim {dim}",
                            vals.len()
                        );
                        invalid_if!(
                            vals.iter().any(|v| !v.is_finite()),
                            "{caller}: actions[{idx}] continuous action contains non-finite value"
                        );
                        buf.extend_from_slice(vals);
                        if use_history {
                            buf.push(1.0);
                        }
                    }
                    other => {
                        invalid_if!(true, "{caller}: actions[{idx}] {other:?} does not match {action_cfg:?}")
                    }
                }
            }
            let shape: &[usize] = if use_history { &[batch_size, 1, dim + 1] } else { &[batch_size, dim] };
            to_device_dtype(Tensor::from_vec(buf, shape)?, device, dtype)
        }
    }
}

/// Validate and pack the actions for one step on the rollout device.
pub(crate) fn prepare_action_batch_tensor(
    action_cfg: &WorldActionConfig,
    actions: &[Action],
    batch_size: usize,
    use_history: bool,
    dtype: DType,
    device: Device,
) -> Result<Tensor> {
    prepare_action_batch_tensor_for(
        action_cfg,
        actions,
        batch_size,
        use_history,
        dtype,
        device,
        "BatchedRolloutEngine::step_batch",
    )
}

/// Validate an action-history tensor's shape, device, and dtype.
#[doc(hidden)]
pub fn validate_action_history(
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
    invalid_if!(
        !valid_shape || action_history.device() != device || action_history.dtype() != expected_dt,
        "{caller}: invalid action_history ({:?}, {:?}, {})",
        action_history.dims(),
        action_history.device(),
        action_history.dtype(),
    );
    Ok(())
}

/// Validate an optional recurrent memory tensor against `expected_shape`, `device`, and `mem_dtype`.
#[doc(hidden)]
pub fn validate_memory_with_dtype(
    expected_shape: Option<[usize; 4]>,
    memory: &Option<Tensor>,
    batch_size: usize,
    latent_hw: [usize; 2],
    device: Device,
    mem_dtype: DType,
    caller: &str,
) -> Result<()> {
    match (expected_shape, memory) {
        (None, None) => Ok(()),
        (Some(exp), _) if exp.contains(&0) => Err(WorldError::Invalid(format!(
            "{caller}: invalid memory_shape {exp:?} for batch_size {batch_size}, latent_hw {latent_hw:?}"
        ))),
        (Some(exp), Some(mem)) => {
            invalid_if!(
                mem.dims() != exp || mem.device() != device || mem.dtype() != mem_dtype,
                "{caller}: invalid memory ({:?}, {:?}, {}), expected ({exp:?}, {:?}, {})",
                mem.dims(),
                mem.device(),
                mem.dtype(),
                device,
                mem_dtype,
            );
            Ok(())
        }
        (Some(exp), None) => {
            Err(WorldError::Invalid(format!("{caller}: missing recurrent memory tensor (expected {exp:?})")))
        }
        (None, Some(mem)) => Err(WorldError::Invalid(format!(
            "{caller}: unexpected recurrent memory tensor {:?} for stateless model",
            mem.dims()
        ))),
    }
}

pub(crate) fn validate_memory<W: WorldModel>(
    model: &W,
    memory: &Option<Tensor>,
    batch_size: usize,
    latent_hw: [usize; 2],
    device: Device,
    dtype: DType,
    caller: &str,
) -> Result<()> {
    validate_memory_with_dtype(
        model.memory_shape(batch_size, latent_hw),
        memory,
        batch_size,
        latent_hw,
        device,
        model.memory_dtype(dtype),
        caller,
    )
}

pub(crate) type PlanSlotKey = ([u64; 15], usize, usize, usize);

pub(crate) struct PlannedStepOutput {
    pub frames: Option<Tensor>,
    pub raw_latents: Tensor,
    pub next_context: Tensor,
    pub next_action_history: Option<Tensor>,
    pub next_memory: Option<Tensor>,
    pub reward_tensor: Option<Tensor>,
    pub done_logits: Option<Tensor>,
}

/// Manage cached ODE plans, model tensors and output slots shared by both rollout engines.
pub(crate) struct RolloutPlanRunner {
    plans: ForwardPlans,
    slot_masks: HashMap<PlanSlotKey, u8>,
    externals: Vec<Tensor>,
    pub(crate) device: Device,
    pub(crate) dtype: DType,
}

impl RolloutPlanRunner {
    /// Create an empty plan cache with the model tensors available to each replay.
    pub(crate) fn new<W: WorldModel>(model: &W) -> Self {
        Self {
            plans: ForwardPlans::new(),
            slot_masks: HashMap::new(),
            externals: model.named_tensors().into_iter().map(|nt| nt.tensor).collect(),
            device: model.device(),
            dtype: model.weight_dtype(),
        }
    }

    /// Enable or disable replay of captured forward plans.
    pub(crate) fn set_plans_enabled(&self, on: bool) {
        self.plans.set_enabled(on);
    }

    /// Count completed forward plan replays.
    pub(crate) fn plan_replays(&self) -> u64 {
        self.plans.replays()
    }

    /// Return the reason plan capture or replay was refused, if available.
    pub(crate) fn plan_refusal(&self) -> Option<String> {
        self.plans.refusal()
    }

    /// Shared [`ForwardPlans::run_many`] ODE integration, output slot-mask verification, and state
    /// advancement core used by both [`crate::RolloutEngine`] (`batch_size = 1`) and
    /// [`super::BatchedRolloutCore`].
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn step<W: WorldModel>(
        &mut self,
        model: &W,
        state_context: &Tensor,
        state_action_history: &Tensor,
        state_memory: Option<&Tensor>,
        z0_input: &Tensor,
        action_tensor: &Tensor,
        cfg: &SampleConfig,
        batch_size: usize,
        [h, w]: [usize; 2],
        use_history: bool,
        decode_frames: bool,
        tile_z0: bool,
        check_schema_stability: bool,
        caller: &str,
    ) -> Result<PlannedStepOutput> {
        let (plans, slot_masks, externals, device, dtype) =
            (&self.plans, &mut self.slot_masks, &self.externals, self.device, self.dtype);
        let codec = model.codec();
        let c_z = codec.latent_channels();
        let is_pixel_identity = codec.is_pixel_identity();
        let model_cfg = model.config();
        let context_len = model_cfg.context_len;
        let has_rd = model_cfg.predict_reward_done;
        let expected_mem_shape = model.memory_shape(batch_size, [h, w]);
        let has_memory = expected_mem_shape.is_some();
        invalid_if!(
            has_memory != state_memory.is_some(),
            "{caller}: state memory presence ({}) disagrees with model memory_shape ({expected_mem_shape:?})",
            state_memory.is_some()
        );

        let (sched_tag, sched_param_bits) = cfg.schedule.plan_key_parts();
        let plan_key = [
            cfg.solver.plan_tag(),
            cfg.num_steps as u64,
            canonical_f32_bits(cfg.cfg_scale) as u64,
            canonical_f32_bits(cfg.context_noise_level) as u64,
            u64::from(cfg.clamp_output)
                | (u64::from(cfg.color_feedback) << 1)
                | (u64::from(cfg.motion_feedback) << 2),
            sched_tag,
            sched_param_bits,
            canonical_f32_bits(cfg.cfg_rescale) as u64,
            u64::from(cfg.deterministic_init)
                | (u64::from(cfg.antithetic_mean) << 1)
                | (crate::model::fused_ops::plan_key_bits() << 2),
            context_len as u64,
            u64::from(has_rd),
            u64::from(use_history),
            u64::from(has_memory),
            u64::from(decode_frames),
            u64::from(tile_z0),
        ];
        let slot_key = (plan_key, batch_size, h, w);

        let list_ext = |f: &mut dyn FnMut(&Tensor)| {
            for t in externals {
                f(t);
            }
        };

        const SLOT_RGB_FRAME: u8 = 1 << 0;
        const SLOT_NEXT_CTX: u8 = 1 << 1;
        const SLOT_RAW_LATENT: u8 = 1 << 2;
        const SLOT_REWARD: u8 = 1 << 3;
        const SLOT_DONE: u8 = 1 << 4;
        const SLOT_NEXT_ACT_HIST: u8 = 1 << 5;
        const SLOT_NEXT_MEMORY: u8 = 1 << 6;
        let recorded_mask = Cell::new(None::<u8>);

        // Omit `state_action_history` from plan inputs when `!use_history` (`context_len == 1` or a
        // single-action `WorldModel`), avoiding GPU buffer-aliasing rejections on repeated discrete
        // actions and preserving the `[B]` / `[B, A]` action contract for custom models.
        let mut active_inputs: Vec<&Tensor> = vec![state_context, z0_input, action_tensor];
        let hist_idx = use_history.then(|| {
            active_inputs.push(state_action_history);
            active_inputs.len() - 1
        });
        let mem_idx = state_memory.map(|m| {
            active_inputs.push(m);
            active_inputs.len() - 1
        });

        let expected_mask = slot_masks.get(&slot_key).copied();
        let outs = plans.run_many::<WorldError>(&plan_key, &active_inputs, &list_ext, |ins| {
            let z0_tiled;
            let z0_ref = if tile_z0 {
                z0_tiled = tile_batch(ins[1], batch_size)?;
                &z0_tiled
            } else {
                ins[1]
            };
            let full_action = match hist_idx {
                Some(hi) => Tensor::cat(&[ins[hi].narrow(1, 1, context_len - 1)?, ins[2].clone()], 1)?,
                None => ins[2].clone(),
            };
            let sampled = sample_next_frame_from_noise_with_memory(
                model,
                ins[0],
                &full_action,
                z0_ref,
                mem_idx.map(|mi| ins[mi]),
                cfg,
            )?;

            let (mut mask, mut out) = (0u8, Vec::with_capacity(7));
            let mut push = |bit: u8, t: Tensor| {
                out.push(t);
                mask |= bit;
            };
            // Every tensor pushed to `out` must own a distinct whole GPU buffer so
            // `ForwardPlans::run_many` never rejects aliased outputs.
            let next_ctx_aliases_rgb = decode_frames && is_pixel_identity && context_len == 1;
            let mut frame = Some(sampled.frame);
            if decode_frames {
                let rgb = if is_pixel_identity {
                    if next_ctx_aliases_rgb { frame.take() } else { frame.clone() }.expect("sampled frame")
                } else {
                    model.codec().decode_neg_one(frame.as_ref().expect("sampled frame"))?
                };
                push(SLOT_RGB_FRAME, rgb);
            }
            if !next_ctx_aliases_rgb {
                let f = frame.take().expect("sampled frame");
                let next_ctx = if context_len > 1 {
                    Tensor::cat(&[ins[0].narrow(1, c_z, c_z * (context_len - 1))?, f], 1)?
                } else {
                    f
                };
                push(SLOT_NEXT_CTX, next_ctx);
            }
            if (is_pixel_identity && cfg.clamp_output) || !((decode_frames && is_pixel_identity) || context_len == 1) {
                push(SLOT_RAW_LATENT, sampled.raw_frame);
            }
            if let Some(r) = sampled.reward {
                push(SLOT_REWARD, r);
            }
            if let Some(d) = sampled.done_logits {
                push(SLOT_DONE, d);
            }
            if use_history {
                push(SLOT_NEXT_ACT_HIST, full_action);
            }
            if let Some(next_mem) = validate_step_memory(
                expected_mem_shape,
                sampled.memory,
                device,
                model.memory_dtype(dtype),
                caller,
            )? {
                push(SLOT_NEXT_MEMORY, next_mem);
            }
            invalid_if!(
                check_schema_stability && expected_mask.is_some_and(|prev| prev != mask),
                "{caller}: model changed output schema (mask {mask:#x} != cached {:#x}) for identical plan signature",
                expected_mask.unwrap_or(0)
            );
            recorded_mask.set(Some(mask));
            Ok(out)
        })?;

        let slot_mask = match recorded_mask.get() {
            Some(m) => {
                slot_masks.insert(slot_key, m);
                m
            }
            None => expected_mask.ok_or_else(|| {
                WorldError::Invalid(format!("{caller}: missing cached output slot mask for replayed plan"))
            })?,
        };
        invalid_if!(
            outs.len() != slot_mask.count_ones() as usize,
            "{caller}: output count {} does not match slot mask {slot_mask:#x} ({} slots)",
            outs.len(),
            slot_mask.count_ones()
        );

        let mut iter = outs.into_iter();
        let mut take = |bit: u8| ((slot_mask & bit) != 0).then(|| iter.next().expect("planned output"));
        let frames = take(SLOT_RGB_FRAME);
        let next_context = take(SLOT_NEXT_CTX).unwrap_or_else(|| {
            frames.as_ref().expect("frames output when next_context aliases frames").clone()
        });
        let raw_latents = take(SLOT_RAW_LATENT).unwrap_or_else(|| {
            if decode_frames && is_pixel_identity {
                frames.as_ref().expect("frames output when raw_latents aliases frames").clone()
            } else {
                next_context.clone()
            }
        });
        let (reward_tensor, done_logits) = (take(SLOT_REWARD), take(SLOT_DONE));
        let (next_action_history, next_memory) = (take(SLOT_NEXT_ACT_HIST), take(SLOT_NEXT_MEMORY));

        Ok(PlannedStepOutput {
            frames,
            raw_latents,
            next_context,
            next_action_history,
            next_memory,
            reward_tensor,
            done_logits,
        })
    }
}
