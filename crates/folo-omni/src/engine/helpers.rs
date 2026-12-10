//! Shared tensor, action-history, codec, and state validation helpers for `folo-omni` engines.

use std::hash::{Hash, Hasher};
use std::sync::atomic::{AtomicU64, Ordering};

use folo_core::{DType, Device, Tensor, TensorId, no_grad, with_autocast};
use folo_data::Image;
use folo_data::world::Action;
use folo_nn::Module;
use folo_world::{WorldActionConfig, image_to_neg_one_tensor, images_to_context_tensor};

use crate::error::{OmniError, Result};
use crate::model::{FoloOmniModel, FuturePyramid};

use super::OmniModel;

/// Canonical bit pattern for finite `f32` `ForwardPlans` keys (normalizes `-0.0` to `+0.0`).
#[inline]
pub(crate) fn canonical_f32_bits(v: f32) -> u32 {
    if v == 0.0 { 0.0f32.to_bits() } else { v.to_bits() }
}

/// Guard synchronous GPU→CPU readbacks on `wasm32-unknown-unknown` WebGPU where blocking maps
/// are unsupported by the browser runtime.
#[inline]
pub(crate) fn check_wasm_gpu_readback(device: Device, caller: &str) -> Result<()> {
    #[cfg(target_arch = "wasm32")]
    if !device.is_cpu() {
        return Err(OmniError::Invalid(format!(
            "{caller}: synchronous GPU readback is unsupported on wasm32 WebGPU; use async download helpers on device tensors instead"
        )));
    }
    #[cfg(not(target_arch = "wasm32"))]
    let _ = (device, caller);
    Ok(())
}

/// Ensure `t` is a detached, contiguous, zero-offset tensor whose backing storage length matches
/// `t.numel()` exactly (avoiding GPU `ForwardPlans` replay misses or oversized storage retention).
pub(crate) fn ensure_tight_dense(t: &Tensor) -> Result<Tensor> {
    let tight =
        t.is_contiguous() && t.layout().offset() == 0 && t.with_view(|v| v.storage.len()) == t.numel();
    if tight {
        return Ok(if t.requires_grad() { t.detach() } else { t.clone() });
    }
    let _ng = no_grad();
    let dst = Tensor::zeros_like(t)?;
    dst.copy_from(t)?;
    Ok(dst)
}

/// Provenance tag validating that a cached `prev_n3` tensor matches the originating engine
/// instance, the exact `context` tensor identity & storage version, and the live perception
/// (`encoder` + `neck`) parameter versions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PrevN3Tag {
    pub(crate) engine_id: u64,
    pub(crate) context_id: TensorId,
    pub(crate) context_version: u64,
    pub(crate) weights_sig: u64,
}

/// Allocate a unique monotonic engine instance ID for `prev_n3` provenance tracking.
pub(crate) fn next_engine_id() -> u64 {
    static NEXT_ENGINE_ID: AtomicU64 = AtomicU64::new(1);
    NEXT_ENGINE_ID.fetch_add(1, Ordering::Relaxed)
}

struct Fnv1a64(u64);

impl Fnv1a64 {
    const OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0000_0100_0000_01b3;

    fn new() -> Self {
        Self(Self::OFFSET)
    }
}

impl Hasher for Fnv1a64 {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 ^= u64::from(b);
            self.0 = self.0.wrapping_mul(Self::PRIME);
        }
    }
}

fn hash_module_tensors(m: &dyn Module, h: &mut Fnv1a64) {
    m.visit_tensors(&mut |_, t, _| {
        t.id().hash(h);
        t.storage_version().hash(h);
    });
    m.visit_children(&mut |_, child| hash_module_tensors(child, h));
}

/// Deterministic 64-bit signature of the perception `encoder` + `neck` tensor identities and
/// storage mutation versions, invalidating cached `prev_n3` whenever weights change.
pub(crate) fn perception_weights_sig(omni: &FoloOmniModel) -> u64 {
    let mut h = Fnv1a64::new();
    hash_module_tensors(&omni.encoder, &mut h);
    hash_module_tensors(&omni.neck, &mut h);
    h.finish()
}

/// Build a [`PrevN3Tag`] binding `prev_n3` to `(engine_id, context, omni.encoder + omni.neck)`.
pub(crate) fn make_prev_n3_tag(engine_id: u64, context: &Tensor, omni: &FoloOmniModel) -> PrevN3Tag {
    PrevN3Tag {
        engine_id,
        context_id: context.id(),
        context_version: context.storage_version(),
        weights_sig: perception_weights_sig(omni),
    }
}

/// Provenance tag validating that a cached [`crate::model::PreparedObjectPrior`] matches the exact
/// `context` tensor identity & storage version and the live `encoder` / `neck` / `detect_head` /
/// `object_prior` parameter versions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PreparedPriorTag {
    pub(crate) context_id: TensorId,
    pub(crate) context_version: u64,
    pub(crate) weights_sig: u64,
}

/// Deterministic 64-bit signature of the weights that feed [`crate::model::PreparedObjectPrior`]
/// (`encoder`, `neck`, `detect_head`, and `object_prior`).
pub(crate) fn object_prior_weights_sig(omni: &FoloOmniModel) -> u64 {
    let mut h = Fnv1a64::new();
    hash_module_tensors(&omni.encoder, &mut h);
    hash_module_tensors(&omni.neck, &mut h);
    hash_module_tensors(&omni.detect_head, &mut h);
    if let Some(inj) = &omni.object_prior {
        hash_module_tensors(inj, &mut h);
    }
    h.finish()
}

/// Deterministic 64-bit signature of the weights that produce and interpret a [`FuturePyramid`]
/// (`encoder`, `neck`, `detect_head`, optional `object_prior`, `future_adapter`, and `dynamics`),
/// invalidating cached `last_future` and `prev_future_f3` whenever any relevant weight mutates.
pub(crate) fn future_pyramid_weights_sig(omni: &FoloOmniModel) -> u64 {
    let mut h = Fnv1a64::new();
    hash_module_tensors(&omni.encoder, &mut h);
    hash_module_tensors(&omni.neck, &mut h);
    hash_module_tensors(&omni.detect_head, &mut h);
    if let Some(inj) = &omni.object_prior {
        hash_module_tensors(inj, &mut h);
    }
    hash_module_tensors(&omni.future_adapter, &mut h);
    hash_module_tensors(&omni.dynamics, &mut h);
    h.finish()
}

fn collect_module_tensors(m: &dyn Module, out: &mut Vec<Tensor>) {
    m.visit_tensors(&mut |_, t, _| out.push(t.clone()));
    m.visit_children(&mut |_, child| collect_module_tensors(child, out));
}

/// Collect a flat tensor list in the exact same traversal order as [`future_pyramid_weights_sig`]
/// so [`super::BatchedOmniRolloutEngine`] can cache `(storage_write_epoch, weights_sig)` in O(1)
/// with zero module-tree traversal on hot rollout steps.
pub(crate) fn collect_future_pyramid_weight_tensors(omni: &FoloOmniModel) -> Vec<Tensor> {
    let mut out = Vec::new();
    collect_module_tensors(&omni.encoder, &mut out);
    collect_module_tensors(&omni.neck, &mut out);
    collect_module_tensors(&omni.detect_head, &mut out);
    if let Some(inj) = &omni.object_prior {
        collect_module_tensors(inj, &mut out);
    }
    collect_module_tensors(&omni.future_adapter, &mut out);
    collect_module_tensors(&omni.dynamics, &mut out);
    out
}

/// Compute the FNV-1a `(id, storage_version)` signature of a pre-collected tensor slice, matching
/// [`future_pyramid_weights_sig`] bit-for-bit.
pub(crate) fn hash_tensor_slice(tensors: &[Tensor]) -> u64 {
    let mut h = Fnv1a64::new();
    for t in tensors {
        t.id().hash(&mut h);
        t.storage_version().hash(&mut h);
    }
    h.finish()
}

/// Build a [`PreparedPriorTag`] binding a cached `PreparedObjectPrior` to `(context, live weights)`.
pub(crate) fn make_prepared_prior_tag(context: &Tensor, omni: &FoloOmniModel) -> PreparedPriorTag {
    PreparedPriorTag {
        context_id: context.id(),
        context_version: context.storage_version(),
        weights_sig: object_prior_weights_sig(omni),
    }
}

/// Validate an optional cached `prev_n3` tensor against model shape, device, dtype, and
/// `object_prior.is_some() && context_len >= 2`.
pub(crate) fn validate_prev_n3(
    omni: &FoloOmniModel,
    prev_n3: &Option<Tensor>,
    expected_b: usize,
    latent_hw: [usize; 2],
    device: Device,
    dtype: DType,
    caller: &str,
) -> Result<()> {
    let enabled = omni.object_prior.is_some() && omni.config().context_len >= 2;
    match (enabled, prev_n3) {
        (_, None) => Ok(()),
        (false, Some(p)) => Err(OmniError::Invalid(format!(
            "{caller}: unexpected prev_n3 {:?} when object_prior is disabled or context_len < 2",
            p.dims()
        ))),
        (true, Some(p)) => {
            let [h, w] = latent_hw;
            let exp_dims = [expected_b, omni.config().scale.spec().neck[0], h / 8, w / 8];
            if p.dims() != exp_dims || p.device() != device || p.dtype() != dtype {
                return Err(OmniError::Invalid(format!(
                    "{caller}: invalid prev_n3 ({:?}, {:?}, {}), expected ({exp_dims:?}, {:?}, {})",
                    p.dims(),
                    p.device(),
                    p.dtype(),
                    device,
                    dtype,
                )));
            }
            Ok(())
        }
    }
}

/// Compute tight, dense `prev_n3 = n3(c_prev)` from `context` (`[B, C_z * L, H_op, W_op]`) inside
/// `no_grad()` + `with_autocast(false, ...)` when `object_prior.is_some() && context_len >= 2`.
pub(crate) fn encode_prev_n3_from_context<M: OmniModel + ?Sized>(
    model: &M,
    context: &Tensor,
    dtype: DType,
) -> Result<Option<Tensor>> {
    let omni = model.omni_model();
    let l = omni.config().context_len;
    if omni.object_prior.is_none() || l < 2 {
        return Ok(None);
    }
    let c_z = model.codec().latent_channels();
    let _ng = no_grad();
    with_autocast(false, || -> Result<Option<Tensor>> {
        let c_prev = context.narrow(1, c_z * (l - 2), c_z)?;
        let mut n3 = omni.encode_frame_n3(&c_prev)?;
        if n3.dtype() != dtype {
            n3 = n3.to_dtype(dtype)?;
        }
        Ok(Some(ensure_tight_dense(&n3)?))
    })
}

/// Reuse `src_prev_n3` in O(1) when its provenance tag matches `(engine_id, src_context, weights)`
/// and it passes [`validate_prev_n3`]; otherwise recompute it cleanly from `dst_context`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn resolve_restored_prev_n3<M: OmniModel + ?Sized>(
    model: &M,
    engine_id: u64,
    src_context: &Tensor,
    dst_context: &Tensor,
    src_prev_n3: &Option<Tensor>,
    src_tag: Option<PrevN3Tag>,
    expected_b: usize,
    latent_hw: [usize; 2],
    device: Device,
    dtype: DType,
    caller: &str,
) -> Result<(Option<Tensor>, Option<PrevN3Tag>)> {
    let omni = model.omni_model();
    let expected_tag = make_prev_n3_tag(engine_id, src_context, omni);
    let prev_n3 = if let Some(p) = src_prev_n3
        && src_tag == Some(expected_tag)
        && validate_prev_n3(omni, src_prev_n3, expected_b, latent_hw, device, dtype, caller).is_ok()
    {
        Some(ensure_tight_dense(p)?)
    } else {
        encode_prev_n3_from_context(model, dst_context, dtype)?
    };
    let tag = prev_n3.as_ref().map(|_| make_prev_n3_tag(engine_id, dst_context, omni));
    Ok((prev_n3, tag))
}

/// Validate that `dims` element count and byte size for `dtype` do not exceed `isize::MAX`.
pub(crate) fn checked_shape_bytes(dims: &[usize], dtype: DType, label: &str) -> Result<usize> {
    let mut numel = 1usize;
    for &d in dims {
        numel = numel
            .checked_mul(d)
            .ok_or_else(|| OmniError::Invalid(format!("{label}: shape {dims:?} overflows element count")))?;
    }
    let bytes = numel.checked_mul(dtype.size_in_bytes()).ok_or_else(|| {
        OmniError::Invalid(format!("{label}: shape {dims:?} ({dtype}) overflows byte size"))
    })?;
    if bytes > isize::MAX as usize {
        return Err(OmniError::Invalid(format!(
            "{label}: shape {dims:?} ({dtype}, {bytes} bytes) exceeds allocation limit {}",
            isize::MAX
        )));
    }
    Ok(bytes)
}

/// Broadcast a `[1, d1, ...]` tensor to a tight, contiguous `[batch_size, d1, ...]` tensor on device.
pub(crate) fn tile_batch(single: &Tensor, batch_size: usize) -> Result<Tensor> {
    let dims = single.dims();
    if dims.is_empty() || dims[0] != 1 {
        return Err(OmniError::Invalid(format!("tile_batch: expected leading batch dim 1, got {dims:?}")));
    }
    if batch_size == 1 {
        return ensure_tight_dense(single);
    }
    let mut target = dims.to_vec();
    target[0] = batch_size;
    checked_shape_bytes(&target, single.dtype(), "tile_batch")?;
    Ok(single.broadcast_to(target)?.contiguous()?)
}

/// Numerically stable 2-class softmax termination probability `P(terminated)` in `[0.0, 1.0]`
/// computed in `f64` from raw `[running, done]` logits without device readback.
pub(crate) fn done_prob_from_logits(running: f32, done: f32) -> Result<f32> {
    let diff = f64::from(done) - f64::from(running);
    if diff.is_nan() {
        return Err(OmniError::Invalid(format!(
            "done_logits produced indeterminate probability: [{running}, {done}]"
        )));
    }
    let prob = if diff >= 0.0 {
        1.0 / (1.0 + (-diff).exp())
    } else {
        let e = diff.exp();
        e / (1.0 + e)
    };
    Ok((prob as f32).clamp(0.0, 1.0))
}

/// Numerically stable `f64` pair `(P(terminated), P(running))` from finite `[running, done]` logits
/// (preserving precision for tiny survival probabilities without `1.0 - (p_done as f32)` cancellation).
pub(crate) fn done_and_alive_probs_f64(running: f32, done: f32, caller: &str) -> Result<(f64, f64)> {
    if !running.is_finite() || !done.is_finite() {
        return Err(OmniError::Invalid(format!("{caller}: non-finite done_logits ({running}, {done})")));
    }
    let diff = f64::from(running) - f64::from(done);
    let (p_done, p_alive) = if diff >= 0.0 {
        let e = (-diff).exp();
        let denom = 1.0 + e;
        (e / denom, 1.0 / denom)
    } else {
        let e = diff.exp();
        let denom = 1.0 + e;
        (1.0 / denom, e / denom)
    };
    Ok((p_done.clamp(0.0, 1.0), p_alive.clamp(0.0, 1.0)))
}

#[inline]
pub(crate) fn neg_one_to_u8(v: f32) -> u8 {
    if !v.is_finite() {
        return 0;
    }
    let u = ((v.clamp(-1.0, 1.0) + 1.0) * 0.5 * 255.0 + 0.5).floor();
    u.clamp(0.0, 255.0) as u8
}

/// Validate that `model`'s codec and `OmniModelConfig` agree and return `(c_z, ds, latent_h, latent_w)`.
pub(crate) fn validate_omni_model_codec<M: OmniModel + ?Sized>(
    model: &M,
    caller: &str,
) -> Result<(usize, usize, usize, usize)> {
    let cfg = model.config();
    let codec = model.codec();
    let c_z = codec.latent_channels();
    let ds = codec.spatial_downsample();
    if c_z == 0 || ds == 0 {
        return Err(OmniError::Invalid(format!(
            "{caller}: codec latent_channels ({c_z}) and spatial_downsample ({ds}) must be >= 1"
        )));
    }
    if c_z != cfg.latent_channels {
        return Err(OmniError::Invalid(format!(
            "{caller}: codec latent_channels ({c_z}) != model.config().latent_channels ({}); wrap latent backbones with LatentOmniModel",
            cfg.latent_channels
        )));
    }
    if cfg.latent_space && codec.is_pixel_identity() {
        return Err(OmniError::Invalid(format!(
            "{caller}: latent-space model (latent_space=true) cannot run with PixelIdentityCodec; pair it with WorldVae via LatentOmniModel"
        )));
    }
    let [w, h] = cfg.image_size;
    if !(w as usize).is_multiple_of(ds) || !(h as usize).is_multiple_of(ds) {
        return Err(OmniError::Invalid(format!(
            "{caller}: image_size [{w}, {h}] must be divisible by codec spatial_downsample {ds}"
        )));
    }
    let latent_h = (h as usize) / ds;
    let latent_w = (w as usize) / ds;
    if latent_h < 32 || latent_w < 32 || !latent_h.is_multiple_of(32) || !latent_w.is_multiple_of(32) {
        return Err(OmniError::Invalid(format!(
            "{caller}: operating latent size {latent_h}x{latent_w} must be >= 32 and divisible by 32"
        )));
    }
    Ok((c_z, ds, latent_h, latent_w))
}

/// Derive pixel resolution `[height_px, width_px]` corresponding to a [`FuturePyramid`].
pub(crate) fn future_pyramid_pixel_hw(future: &FuturePyramid, omni: &FoloOmniModel) -> Result<[usize; 2]> {
    let (_, _, h3, w3) = future.f3.dims4().map_err(|_| {
        OmniError::Invalid(format!(
            "FuturePyramid: expected 4-D NCHW tensor for f3, got {:?}",
            future.f3.dims()
        ))
    })?;
    let stride3 = omni.config().detection_strides()[0] as usize;
    let px_h = h3.checked_mul(stride3).ok_or_else(|| {
        OmniError::Invalid(format!("FuturePyramid: pixel height {h3} * {stride3} overflows usize"))
    })?;
    let px_w = w3.checked_mul(stride3).ok_or_else(|| {
        OmniError::Invalid(format!("FuturePyramid: pixel width {w3} * {stride3} overflows usize"))
    })?;
    Ok([px_h, px_w])
}

pub(crate) fn init_memory<M: OmniModel + ?Sized>(
    model: &M,
    batch_size: usize,
    latent_hw: [usize; 2],
    dtype: DType,
    device: Device,
    caller: &str,
) -> Result<Option<Tensor>> {
    let Some(shape) = model.memory_shape(batch_size, latent_hw) else {
        return Ok(None);
    };
    if shape.contains(&0) {
        return Err(OmniError::Invalid(format!(
            "{caller}: invalid memory_shape {shape:?} for batch_size {batch_size}, latent_hw {latent_hw:?}"
        )));
    }
    checked_shape_bytes(&shape, dtype, caller)?;
    Ok(Some(Tensor::zeros_with(shape, dtype, device)?))
}

/// Pre-cache discrete action tensors `0..num_actions` plus the null token at index `num_actions`
/// on `device` for zero host-to-device uploads per rollout step.
pub(crate) fn build_discrete_action_cache(
    cfg: &WorldActionConfig,
    use_history: bool,
    device: Device,
) -> Result<Vec<Tensor>> {
    match *cfg {
        WorldActionConfig::Discrete { num_actions } => {
            let mut cache = Vec::with_capacity(num_actions + 1);
            for i in 0..=num_actions {
                let t = if use_history {
                    Tensor::full_with([1, 1], i as f64, DType::U32, device)?
                } else {
                    Tensor::full_with([1], i as f64, DType::U32, device)?
                };
                cache.push(t);
            }
            Ok(cache)
        }
        WorldActionConfig::Continuous { .. } => Ok(Vec::new()),
    }
}

pub(crate) fn empty_action_history(
    cfg: &WorldActionConfig,
    batch_size: usize,
    context_len: usize,
    dtype: DType,
    device: Device,
) -> Result<Tensor> {
    Ok(match *cfg {
        WorldActionConfig::Discrete { num_actions } => {
            checked_shape_bytes(&[batch_size, context_len], DType::U32, "action_history")?;
            Tensor::full_with([batch_size, context_len], num_actions as f64, DType::U32, device)?
        }
        WorldActionConfig::Continuous { dim } => {
            let stride = dim.checked_add(1).ok_or_else(|| {
                OmniError::Invalid(format!("action_history: continuous action dim {dim} overflows"))
            })?;
            checked_shape_bytes(&[batch_size, context_len, stride], dtype, "action_history")?;
            Tensor::zeros_with([batch_size, context_len, stride], dtype, device)?
        }
    })
}

pub(crate) fn build_action_history(
    cfg: &WorldActionConfig,
    context_len: usize,
    context_actions: &[Action],
    dtype: DType,
    device: Device,
) -> Result<Tensor> {
    let max_keep = context_len.saturating_sub(1);
    if max_keep == 0 || context_actions.is_empty() {
        return empty_action_history(cfg, 1, context_len, dtype, device);
    }
    let keep = context_actions.len().min(max_keep);
    let tail_start = context_actions.len() - keep;
    let tail = &context_actions[tail_start..];
    let start_slot = context_len - keep;

    match *cfg {
        WorldActionConfig::Discrete { num_actions } => {
            let mut buf = vec![num_actions as u32; context_len];
            for (offset, act) in tail.iter().enumerate() {
                match act {
                    Action::Discrete(idx) if (*idx as usize) < num_actions => {
                        buf[start_slot + offset] = *idx;
                    }
                    other => {
                        return Err(OmniError::Invalid(format!(
                            "context_actions[{}] {other:?} invalid for Discrete({num_actions})",
                            tail_start + offset
                        )));
                    }
                }
            }
            let t = Tensor::from_vec(buf, [1, context_len])?;
            Ok(if device.is_cpu() { t } else { t.to_device(device)? })
        }
        WorldActionConfig::Continuous { dim } => {
            let stride = dim + 1;
            let mut buf = vec![0.0f32; context_len * stride];
            for (offset, act) in tail.iter().enumerate() {
                match act {
                    Action::Continuous(vals) if vals.len() == dim && vals.iter().all(|v| v.is_finite()) => {
                        let base = (start_slot + offset) * stride;
                        buf[base..base + dim].copy_from_slice(vals);
                        buf[base + dim] = 1.0;
                    }
                    other => {
                        return Err(OmniError::Invalid(format!(
                            "context_actions[{}] {other:?} invalid for Continuous({dim})",
                            tail_start + offset
                        )));
                    }
                }
            }
            let mut t = Tensor::from_vec(buf, [1, context_len, stride])?;
            if dtype != DType::F32 {
                t = t.to_dtype(dtype)?;
            }
            Ok(if device.is_cpu() { t } else { t.to_device(device)? })
        }
    }
}

pub(crate) fn prepare_action_batch_tensor(
    action_cfg: &WorldActionConfig,
    actions: &[Action],
    batch_size: usize,
    use_history: bool,
    dtype: DType,
    device: Device,
    caller: &str,
) -> Result<Tensor> {
    if actions.len() != batch_size {
        return Err(OmniError::Invalid(format!(
            "{caller}: got {} actions for batch_size {batch_size}",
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
                        return Err(OmniError::Invalid(format!(
                            "{caller}: actions[{branch}] discrete action {idx} out of range 0..{num_actions}"
                        )));
                    }
                    other => {
                        return Err(OmniError::Invalid(format!(
                            "{caller}: actions[{branch}] {other:?} does not match Discrete({num_actions})"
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
                            return Err(OmniError::Invalid(format!(
                                "{caller}: actions[{branch}] continuous length {} != expected dim {dim}",
                                vals.len()
                            )));
                        }
                        if vals.iter().any(|v| !v.is_finite()) {
                            return Err(OmniError::Invalid(format!(
                                "{caller}: actions[{branch}] contains non-finite value"
                            )));
                        }
                        buf.extend_from_slice(vals);
                        if use_history {
                            buf.push(1.0);
                        }
                    }
                    other => {
                        return Err(OmniError::Invalid(format!(
                            "{caller}: actions[{branch}] {other:?} does not match Continuous({dim})"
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

pub(crate) fn validate_action_history(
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
        return Err(OmniError::Invalid(format!(
            "{caller}: invalid action_history ({:?}, {:?}, {})",
            action_history.dims(),
            action_history.device(),
            action_history.dtype(),
        )));
    }
    Ok(())
}

pub(crate) fn validate_memory<M: OmniModel + ?Sized>(
    model: &M,
    memory: &Option<Tensor>,
    batch_size: usize,
    latent_hw: [usize; 2],
    device: Device,
    dtype: DType,
    caller: &str,
) -> Result<()> {
    match (model.memory_shape(batch_size, latent_hw), memory) {
        (None, None) => Ok(()),
        (Some(expected_shape), _) if expected_shape.contains(&0) => Err(OmniError::Invalid(format!(
            "{caller}: invalid memory_shape {expected_shape:?} for batch_size {batch_size}, latent_hw {latent_hw:?}"
        ))),
        (Some(expected_shape), Some(mem)) => {
            if mem.dims() != expected_shape || mem.device() != device || mem.dtype() != dtype {
                return Err(OmniError::Invalid(format!(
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
        (Some(expected_shape), None) => Err(OmniError::Invalid(format!(
            "{caller}: missing recurrent memory tensor (expected {expected_shape:?})"
        ))),
        (None, Some(mem)) => Err(OmniError::Invalid(format!(
            "{caller}: unexpected recurrent memory tensor {:?} for stateless model",
            mem.dims()
        ))),
    }
}

pub(crate) fn validate_future_pyramid(
    omni: &FoloOmniModel,
    future: &Option<FuturePyramid>,
    batch_size: usize,
    latent_hw: [usize; 2],
    device: Device,
    dtype: DType,
    caller: &str,
) -> Result<()> {
    let Some(fp) = future else {
        return Ok(());
    };
    let [nc3, nc4, nc5] = omni.config().scale.spec().neck;
    let [h, w] = latent_hw;
    let expected = [
        ("f3", &fp.f3, [batch_size, nc3, h / 8, w / 8]),
        ("f4", &fp.f4, [batch_size, nc4, h / 16, w / 16]),
        ("f5", &fp.f5, [batch_size, nc5, h / 32, w / 32]),
    ];
    for (name, t, exp_dims) in expected {
        if t.dims() != exp_dims || t.device() != device || t.dtype() != dtype {
            return Err(OmniError::Invalid(format!(
                "{caller}: invalid last_future.{name} ({:?}, {:?}, {}), expected ({exp_dims:?}, {:?}, {})",
                t.dims(),
                t.device(),
                t.dtype(),
                device,
                dtype,
            )));
        }
    }
    Ok(())
}

/// Encode `frames` (oldest to newest) into `[1, C_z * context_len, H_op, W_op]` via `model.codec()`.
pub(crate) fn encode_context_frames<M: OmniModel + ?Sized>(
    model: &M,
    frames: &[Image],
    device: Device,
    dtype: DType,
) -> Result<Tensor> {
    let cfg = model.config();
    let codec = model.codec();
    let c_z = codec.latent_channels();
    let ds = codec.spatial_downsample();
    let ctx_rgb = images_to_context_tensor(frames, cfg.context_len, cfg.image_size, device, dtype)?;
    if codec.is_pixel_identity() {
        return Ok(ctx_rgb);
    }
    let _ng = no_grad();
    with_autocast(false, || -> Result<Tensor> {
        let [w, h] = cfg.image_size;
        let pixels_01 = ctx_rgb
            .reshape([cfg.context_len, 3, h as usize, w as usize])?
            .add_scalar(1.0)?
            .mul_scalar(0.5)?;
        let latents = codec.encode(&pixels_01)?;
        let (lb, lc, lh, lw) = latents.dims4()?;
        if lb != cfg.context_len || lc != c_z || lh != (h as usize) / ds || lw != (w as usize) / ds {
            return Err(OmniError::Invalid(format!(
                "codec::encode returned {:?}, expected [{}, {c_z}, {}, {}]",
                latents.dims(),
                cfg.context_len,
                (h as usize) / ds,
                (w as usize) / ds
            )));
        }
        let mut out = latents.reshape([1, c_z * cfg.context_len, lh, lw])?;
        if out.dtype() != dtype {
            out = out.to_dtype(dtype)?;
        }
        if out.device() != device {
            out = out.to_device(device)?;
        }
        Ok(out)
    })
}

/// Encode a single RGB [`Image`] into `[1, C_z, H_op, W_op]` in the model's operating space
/// (`[-1, 1]` RGB for pixel mode, or VAE latent via `model.codec()` for latent mode).
pub(crate) fn encode_single_frame<M: OmniModel + ?Sized>(
    model: &M,
    frame: &Image,
    device: Device,
    dtype: DType,
    caller: &str,
) -> Result<Tensor> {
    let cfg = model.config();
    let [ew, eh] = cfg.image_size;
    if frame.width != ew || frame.height != eh {
        return Err(OmniError::Invalid(format!(
            "{caller}: frame resolution {}x{} does not match model image_size {ew}x{eh}",
            frame.width, frame.height
        )));
    }
    let neg1 = image_to_neg_one_tensor(frame, device, dtype)?;
    let codec = model.codec();
    if codec.is_pixel_identity() {
        return Ok(neg1);
    }
    let c_z = codec.latent_channels();
    let ds = codec.spatial_downsample();
    let _ng = no_grad();
    with_autocast(false, || -> Result<Tensor> {
        let pixels_01 = neg1.add_scalar(1.0)?.mul_scalar(0.5)?;
        let mut lat = codec.encode(&pixels_01)?;
        let (lb, lc, lh, lw) = lat.dims4()?;
        if lb != 1 || lc != c_z || lh != (eh as usize) / ds || lw != (ew as usize) / ds {
            return Err(OmniError::Invalid(format!(
                "{caller}: codec::encode returned {:?}, expected [1, {c_z}, {}, {}]",
                lat.dims(),
                (eh as usize) / ds,
                (ew as usize) / ds
            )));
        }
        if lat.dtype() != dtype {
            lat = lat.to_dtype(dtype)?;
        }
        if lat.device() != device {
            lat = lat.to_device(device)?;
        }
        Ok(lat)
    })
}
