//! Shared tensor, action-history, codec, and state validation helpers for `folo-omni` engines.

use std::hash::{Hash, Hasher};
use std::sync::atomic::{AtomicU64, Ordering};

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, TensorId, no_grad, with_autocast};
use folo_data::Image;
use folo_data::world::Action;
use folo_nn::Module;
use folo_world::{WorldActionConfig, image_to_neg_one_tensor, images_to_context_tensor};

use crate::error::{OmniError, Result, bail_omni, check_mul_usize, ensure_omni};
use crate::model::{ActionForecastSampling, FoloOmniModel, FuturePyramid, OmniPerceptionContext};

use super::{OmniModel, cast_dtype_device, check_tensor_spec};

const fn build_u8_lut(scale: f32, bias: f32, last: f32) -> [f32; 256] {
    let mut t = [0.0f32; 256];
    let mut i = 0usize;
    while i < 256 {
        t[i] = i as f32 * scale + bias;
        i += 1;
    }
    t[255] = last;
    t
}

/// Exact `u8 -> [-1.0, 1.0]` lookup table matching `folo_world::image_to_neg_one_tensor`.
pub(crate) const U8_TO_NEG_ONE_LUT: [f32; 256] = build_u8_lut(2.0 / 255.0, -1.0, 1.0);

/// Exact `u8 -> [0.0, 1.0]` lookup table for [`folo_world::WorldVae::encode`] and RL frames.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) const U8_TO_ZERO_ONE_LUT: [f32; 256] = build_u8_lut(1.0 / 255.0, 0.0, 1.0);

/// Convert a flat planar `[-1.0, 1.0]` `F32` slice of `[B, 3, H, W]` frames into RGB [`Image`]s.
pub(crate) fn neg_one_f32_slice_to_images(vals: &[f32], h: usize, w: usize) -> Vec<Image> {
    let plane = h * w;
    let stride = 3 * plane;
    vals.chunks_exact(stride)
        .map(|chunk| {
            let (r, rest) = chunk.split_at(plane);
            let (g, bl) = rest.split_at(plane);
            let mut rgb = vec![0u8; stride];
            for i in 0..plane {
                rgb[i * 3] = neg_one_to_u8(r[i]);
                rgb[i * 3 + 1] = neg_one_to_u8(g[i]);
                rgb[i * 3 + 2] = neg_one_to_u8(bl[i]);
            }
            Image { width: w as u32, height: h as u32, data: rgb }
        })
        .collect()
}

/// Validate a `[B, 3, H, W]` `[-1.0, 1.0]` tensor, transfer to CPU `F32` once, and decode into RGB [`Image`]s.
pub(crate) fn tensor_neg_one_batch_to_images(frames: &Tensor, caller: &str) -> Result<Vec<Image>> {
    let (b, c, h, w) = expect_dims!(frames, dims4, "{caller}: expected [B, 3, H, W]")?;
    ensure_omni!(b > 0 && c == 3 && h > 0 && w > 0, "{caller}: invalid shape [{b}, {c}, {h}, {w}]");
    let vals = frames.to_dtype(DType::F32)?.to_device(Device::Cpu)?.to_vec::<f32>()?;
    Ok(neg_one_f32_slice_to_images(&vals, h, w))
}

/// Canonical bit pattern for finite `f32` `ForwardPlans` keys (normalizes `-0.0` to `+0.0`).
#[inline]
pub(crate) fn canonical_f32_bits(v: f32) -> u32 {
    if v == 0.0 { 0.0f32.to_bits() } else { v.to_bits() }
}

/// Validate that an RGB24 buffer of `byte_len` bytes has positive `(width, height)` and exact
/// `width * height * 3` length, returning `width * height` pixel count.
pub(crate) fn validate_rgb24_dims_len(
    byte_len: usize,
    width: u32,
    height: u32,
    caller: &str,
) -> Result<usize> {
    let (w, h) = (width as usize, height as usize);
    ensure_omni!(w > 0 && h > 0, "{caller}: image dimensions {w}x{h} must be non-zero");
    let pixels = check_mul_usize(caller, "image pixel count", w, h)?;
    let expected = check_mul_usize(caller, "image byte size", pixels, 3)?;
    ensure_omni!(
        byte_len == expected,
        "{caller}: image buffer has {byte_len} bytes, expected {expected} ({w}x{h}x3)"
    );
    Ok(pixels)
}

/// Validate that `image` has positive `(width, height)` and exact `width * height * 3` RGB24
/// payload length, returning `width * height` pixel count.
pub(crate) fn validate_rgb24_image(image: &Image, caller: &str) -> Result<usize> {
    validate_rgb24_dims_len(image.data.len(), image.width, image.height, caller)
}

/// In-plan GPU [`crate::PredictiveFusionGate`] + reliability telemetry switch shared by
/// [`super::OmniReflexRunner`] and [`super::TemporalDetectEngine`].
pub(crate) fn fuse_neck_in_plan(
    gate: Option<&crate::model::PredictiveFusionGate>,
    neck_raw: &crate::model::OmniNeckFeatures,
    prior: Option<&FuturePyramid>,
    rel_params: Option<&Tensor>,
    emit_no_prior_obs: bool,
) -> Result<(crate::model::OmniNeckFeatures, Option<Tensor>)> {
    match (gate, prior, rel_params) {
        (Some(g), Some(p), Some(rp)) => {
            let (fused, tele) = g.forward_gated_with_telemetry(neck_raw, p, rp)?;
            Ok((fused, Some(tele)))
        }
        (Some(g), Some(p), None) => Ok((g.forward(neck_raw, p)?, None)),
        _ => {
            let obs_t = if emit_no_prior_obs {
                Some(crate::uncertainty::surprise::neck_obs_l1_device(neck_raw)?)
            } else {
                None
            };
            Ok((neck_raw.clone(), obs_t))
        }
    }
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

pub(crate) struct Fnv1a64 {
    state: u64,
    prime: u64,
}

impl Fnv1a64 {
    const OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0000_0100_0000_01b3;

    pub(crate) const fn new() -> Self {
        Self { state: Self::OFFSET, prime: Self::PRIME }
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) const fn with_prime(prime: u64) -> Self {
        Self { state: Self::OFFSET, prime }
    }

    #[inline]
    pub(crate) fn bytes(bytes: &[u8]) -> u64 {
        let mut h = Self::new();
        h.write(bytes);
        h.finish()
    }
}

impl Hasher for Fnv1a64 {
    fn finish(&self) -> u64 {
        self.state
    }

    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.state ^= u64::from(b);
            self.state = self.state.wrapping_mul(self.prime);
        }
    }
}

fn hash_module_tensors(m: &dyn Module, h: &mut Fnv1a64) {
    crate::model::each_module_tensor(m, &mut |t| {
        t.id().hash(h);
        t.storage_version().hash(h);
    });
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

fn visit_object_prior_modules(omni: &FoloOmniModel, f: &mut dyn FnMut(&dyn Module)) {
    f(&omni.encoder);
    f(&omni.neck);
    f(&omni.detect_head);
    if let Some(inj) = &omni.object_prior {
        f(inj);
    }
    if omni.config().bridge_loops > 1 {
        if let Some(gate) = &omni.predictive_gate {
            f(gate);
        }
        if let Some(step_mod) = &omni.bridge_step_mod {
            f(step_mod);
        }
    }
}

fn visit_future_pyramid_modules(omni: &FoloOmniModel, f: &mut dyn FnMut(&dyn Module)) {
    visit_object_prior_modules(omni, f);
    f(&omni.future_adapter);
    f(&omni.dynamics);
}

/// Deterministic 64-bit signature of the weights that feed [`crate::model::PreparedObjectPrior`]
/// (`encoder`, `neck`, `detect_head`, and `object_prior`).
pub(crate) fn object_prior_weights_sig(omni: &FoloOmniModel) -> u64 {
    let mut h = Fnv1a64::new();
    visit_object_prior_modules(omni, &mut |m| hash_module_tensors(m, &mut h));
    h.finish()
}

/// Deterministic 64-bit signature of the weights that produce and interpret a [`FuturePyramid`]
/// (`encoder`, `neck`, `detect_head`, optional `object_prior`, `future_adapter`, and `dynamics`),
/// invalidating cached `last_future` and `prev_future_f3` whenever any relevant weight mutates.
pub(crate) fn future_pyramid_weights_sig(omni: &FoloOmniModel) -> u64 {
    let mut h = Fnv1a64::new();
    visit_future_pyramid_modules(omni, &mut |m| hash_module_tensors(m, &mut h));
    h.finish()
}

/// Collect a flat tensor list in the exact same traversal order as [`future_pyramid_weights_sig`]
/// so [`super::BatchedOmniRolloutEngine`] can cache `(storage_write_epoch, weights_sig)` in O(1)
/// with zero module-tree traversal on hot rollout steps.
pub(crate) fn collect_future_pyramid_weight_tensors(omni: &FoloOmniModel) -> Vec<Tensor> {
    let mut out = Vec::new();
    visit_future_pyramid_modules(omni, &mut |m| {
        crate::model::each_module_tensor(m, &mut |t| out.push(t.clone()))
    });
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

fn perception_hw(omni: &FoloOmniModel, [h, w]: [usize; 2]) -> (usize, usize) {
    if omni.config().pixel_perception {
        let ds = omni.config().latent_downsample;
        (h * ds, w * ds)
    } else {
        (h, w)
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
        (false, Some(p)) => bail_omni!(
            "{caller}: unexpected prev_n3 {:?} when object_prior is disabled or context_len < 2",
            p.dims()
        ),
        (true, Some(p)) => {
            let (ph, pw) = perception_hw(omni, latent_hw);
            let exp_dims = [expected_b, omni.config().scale.spec().neck[0], ph / 8, pw / 8];
            check_tensor_spec(p, &exp_dims, device, dtype, format_args!("{caller}: invalid prev_n3"))
        }
    }
}

/// Convert a dynamics-space frame `[B, C_z, H_op, W_op]` into perception-space input (`[-1, 1]`
/// RGB via `model.codec().decode` when `pixel_perception == true`, else identity).
pub(crate) fn frame_for_perception<M: OmniModel + ?Sized>(
    model: &M,
    frame_latent: &Tensor,
) -> Result<Tensor> {
    if !model.omni_model().config().pixel_perception {
        return Ok(frame_latent.clone());
    }
    let decoded_01 = model.codec().decode(frame_latent)?;
    Ok(decoded_01.mul_scalar(2.0)?.sub_scalar(1.0)?)
}

/// Extract [`OmniPerceptionContext`] from a dynamics-space `context` tensor (`[B, C_z * L, H_op, W_op]`),
/// decoding tail latent frame(s) through `model.codec()` when `pixel_perception == true`.
pub(crate) fn extract_perception_context_for_model<M: OmniModel + ?Sized>(
    model: &M,
    context: &Tensor,
    prev_n3: Option<&Tensor>,
) -> Result<OmniPerceptionContext> {
    let omni = model.omni_model();
    if !omni.config().pixel_perception {
        return omni.extract_perception_context_with_prev_n3(context, prev_n3);
    }
    let c_z = model.codec().latent_channels();
    let l = omni.config().context_len;
    let last_lat = if l >= 2 { context.narrow(1, c_z * (l - 1), c_z)? } else { context.clone() };
    let last_rgb = frame_for_perception(model, &last_lat)?;
    let prev_rgb = if l >= 2 && prev_n3.is_none() {
        let prev_lat = context.narrow(1, c_z * (l - 2), c_z)?;
        Some(frame_for_perception(model, &prev_lat)?)
    } else {
        None
    };
    omni.extract_perception_context_from_frames(&last_rgb, prev_rgb.as_ref(), prev_n3)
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
        let frame_in = frame_for_perception(model, &c_prev)?;
        let n3 = crate::model::ops::match_dtype(&omni.encode_frame_n3(&frame_in)?, dtype)?;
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
    let numel = dims.iter().try_fold(1usize, |acc, &d| check_mul_usize(label, "element count", acc, d))?;
    let bytes = check_mul_usize(label, "byte size", numel, dtype.size_in_bytes())?;
    ensure_omni!(
        bytes <= isize::MAX as usize,
        "{label}: shape {dims:?} ({dtype}, {bytes} bytes) exceeds allocation limit {}",
        isize::MAX
    );
    Ok(bytes)
}

/// Broadcast a `[1, d1, ...]` tensor to a tight, contiguous `[batch_size, d1, ...]` tensor on device.
pub(crate) fn tile_batch(single: &Tensor, batch_size: usize) -> Result<Tensor> {
    let dims = single.dims();
    ensure_omni!(!dims.is_empty() && dims[0] == 1, "tile_batch: expected leading batch dim 1, got {dims:?}");
    if batch_size == 1 {
        return ensure_tight_dense(single);
    }
    let mut target = dims.to_vec();
    target[0] = batch_size;
    checked_shape_bytes(&target, single.dtype(), "tile_batch")?;
    Ok(single.broadcast_to(target)?.contiguous()?)
}

#[inline]
fn softmax2_probs_f64(diff_a_minus_b: f64) -> (f64, f64) {
    let e = (-diff_a_minus_b.abs()).exp();
    let d = 1.0 + e;
    let (hi, lo) = ((1.0 / d).clamp(0.0, 1.0), (e / d).clamp(0.0, 1.0));
    if diff_a_minus_b >= 0.0 { (hi, lo) } else { (lo, hi) }
}

/// Numerically stable 2-class softmax termination probability `P(terminated)` in `[0.0, 1.0]`
/// computed in `f64` from raw `[running, done]` logits without device readback.
pub(crate) fn done_prob_from_logits(running: f32, done: f32) -> Result<f32> {
    let diff = f64::from(done) - f64::from(running);
    ensure_omni!(!diff.is_nan(), "done_logits produced indeterminate probability: [{running}, {done}]");
    Ok((softmax2_probs_f64(diff).0 as f32).clamp(0.0, 1.0))
}

/// Numerically stable `f64` pair `(P(terminated), P(running))` from finite `[running, done]` logits
/// (preserving precision for tiny survival probabilities without `1.0 - (p_done as f32)` cancellation).
pub(crate) fn done_and_alive_probs_f64(running: f32, done: f32, caller: &str) -> Result<(f64, f64)> {
    ensure_omni!(
        running.is_finite() && done.is_finite(),
        "{caller}: non-finite done_logits ({running}, {done})"
    );
    let (p_alive, p_done) = softmax2_probs_f64(f64::from(running) - f64::from(done));
    Ok((p_done, p_alive))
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
    let (c_z, ds) = (codec.latent_channels(), codec.spatial_downsample());
    ensure_omni!(
        c_z > 0 && ds > 0,
        "{caller}: codec latent_channels ({c_z}) and spatial_downsample ({ds}) must be >= 1"
    );
    ensure_omni!(
        c_z == cfg.latent_channels,
        "{caller}: codec latent_channels ({c_z}) != model.config().latent_channels ({}); wrap latent backbones with LatentOmniModel",
        cfg.latent_channels
    );
    ensure_omni!(
        !(cfg.latent_space && codec.is_pixel_identity()),
        "{caller}: latent-space model (latent_space=true) cannot run with PixelIdentityCodec; pair it with WorldVae via LatentOmniModel"
    );
    let [w, h] = cfg.image_size;
    ensure_omni!(
        (w as usize).is_multiple_of(ds) && (h as usize).is_multiple_of(ds),
        "{caller}: image_size [{w}, {h}] must be divisible by codec spatial_downsample {ds}"
    );
    let (latent_h, latent_w) = ((h as usize) / ds, (w as usize) / ds);
    let min_div = if model.omni_model().config().pixel_perception { 8 } else { 32 };
    ensure_omni!(
        latent_h >= min_div
            && latent_w >= min_div
            && latent_h.is_multiple_of(min_div)
            && latent_w.is_multiple_of(min_div),
        "{caller}: operating latent size {latent_h}x{latent_w} must be >= {min_div} and divisible by {min_div}"
    );
    Ok((c_z, ds, latent_h, latent_w))
}

/// Derive pixel resolution `[height_px, width_px]` corresponding to a [`FuturePyramid`].
pub(crate) fn future_pyramid_pixel_hw(future: &FuturePyramid, omni: &FoloOmniModel) -> Result<[usize; 2]> {
    let (_, _, h3, w3) = expect_dims!(future.f3, dims4, "FuturePyramid: expected 4-D NCHW tensor for f3")?;
    let stride3 = omni.config().p3_to_p5_strides()[0] as usize;
    Ok([
        check_mul_usize("FuturePyramid", "pixel height", h3, stride3)?,
        check_mul_usize("FuturePyramid", "pixel width", w3, stride3)?,
    ])
}

/// Recurrent spatial memory dtype for `model` running under `engine_dtype`:
/// multi-timescale chrono-initialized memory (`memory_horizon_steps > 0`) carries its state in
/// strict `F32` even during `F16` inference so small slow-lane gates never quantize to zero.
#[inline]
pub(crate) fn memory_dtype<M: OmniModel + ?Sized>(model: &M, engine_dtype: DType) -> DType {
    if model.omni_model().config().memory_horizon_steps > 0 { DType::F32 } else { engine_dtype }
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
    ensure_omni!(
        !shape.contains(&0),
        "{caller}: invalid memory_shape {shape:?} for batch_size {batch_size}, latent_hw {latent_hw:?}"
    );
    let mem_dt = memory_dtype(model, dtype);
    checked_shape_bytes(&shape, mem_dt, caller)?;
    Ok(Some(Tensor::zeros_with(shape, mem_dt, device)?))
}

/// Pre-cache discrete action tensors `0..num_actions` plus the null token at index `num_actions`
/// on `device` for zero host-to-device uploads per rollout step.
pub(crate) fn build_discrete_action_cache(
    cfg: &WorldActionConfig,
    use_history: bool,
    device: Device,
) -> Result<Vec<Tensor>> {
    let WorldActionConfig::Discrete { num_actions } = *cfg else {
        return Ok(Vec::new());
    };
    let shape: &[usize] = if use_history { &[1, 1] } else { &[1] };
    (0..=num_actions).map(|i| Ok(Tensor::full_with(shape, i as f64, DType::U32, device)?)).collect()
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
    let tail = &context_actions[context_actions.len() - keep..];
    let start_slot = context_len - keep;
    validate_action_slice(cfg, tail, "context_actions")?;

    match *cfg {
        WorldActionConfig::Discrete { num_actions } => {
            let mut buf = vec![num_actions as u32; context_len];
            for (offset, act) in tail.iter().enumerate() {
                if let Action::Discrete(idx) = *act {
                    buf[start_slot + offset] = idx;
                }
            }
            let t = Tensor::from_vec(buf, [1, context_len])?;
            Ok(if device.is_cpu() { t } else { t.to_device(device)? })
        }
        WorldActionConfig::Continuous { dim } => {
            let stride = dim + 1;
            let mut buf = vec![0.0f32; context_len * stride];
            for (offset, act) in tail.iter().enumerate() {
                if let Action::Continuous(vals) = act {
                    let base = (start_slot + offset) * stride;
                    buf[base..base + dim].copy_from_slice(vals);
                    buf[base + dim] = 1.0;
                }
            }
            cast_dtype_device(Tensor::from_vec(buf, [1, context_len, stride])?, dtype, device)
        }
    }
}

/// Null steps include a zero conditioning flag for continuous actions, even without history.
pub(super) fn null_action_batch_tensor(
    action_cfg: &WorldActionConfig,
    batch_size: usize,
    use_history: bool,
    dtype: DType,
    device: Device,
) -> Result<Tensor> {
    Ok(match *action_cfg {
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

pub(crate) fn validate_action_slice(
    action_cfg: &WorldActionConfig,
    actions: &[Action],
    caller: &str,
) -> Result<()> {
    for (idx, act) in actions.iter().enumerate() {
        match (action_cfg, act) {
            (WorldActionConfig::Discrete { num_actions }, Action::Discrete(a)) => {
                ensure_omni!(
                    (*a as usize) < *num_actions,
                    "{caller}: actions[{idx}] discrete action {a} out of range 0..{num_actions}"
                );
            }
            (WorldActionConfig::Continuous { dim }, Action::Continuous(vals)) => {
                ensure_omni!(
                    vals.len() == *dim,
                    "{caller}: actions[{idx}] continuous length {} != expected dim {dim}",
                    vals.len()
                );
                ensure_omni!(
                    vals.iter().all(|v| v.is_finite()),
                    "{caller}: actions[{idx}] contains non-finite value"
                );
            }
            (cfg, other) => {
                bail_omni!("{caller}: actions[{idx}] {other:?} does not match model action config {cfg:?}");
            }
        }
    }
    Ok(())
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
    ensure_omni!(
        actions.len() == batch_size,
        "{caller}: got {} actions for batch_size {batch_size}",
        actions.len()
    );
    validate_action_slice(action_cfg, actions, caller)?;
    match action_cfg {
        WorldActionConfig::Discrete { .. } => {
            let ids: Vec<u32> = actions
                .iter()
                .map(|a| match a {
                    Action::Discrete(idx) => *idx,
                    _ => unreachable!(),
                })
                .collect();
            let shape: &[usize] = if use_history { &[batch_size, 1] } else { &[batch_size] };
            let t = Tensor::from_vec(ids, shape)?;
            Ok(if device.is_cpu() { t } else { t.to_device(device)? })
        }
        WorldActionConfig::Continuous { dim } => {
            let stride = if use_history { *dim + 1 } else { *dim };
            let mut buf = Vec::with_capacity(batch_size * stride);
            for act in actions {
                let Action::Continuous(vals) = act else { unreachable!() };
                buf.extend_from_slice(vals);
                if use_history {
                    buf.push(1.0);
                }
            }
            let shape: &[usize] = if use_history { &[batch_size, 1, *dim + 1] } else { &[batch_size, *dim] };
            cast_dtype_device(Tensor::from_vec(buf, shape)?, dtype, device)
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
    let (expected_dt, valid_shape) = match action_cfg {
        WorldActionConfig::Discrete { .. } => {
            (DType::U32, action_history.dims() == [batch_size, context_len])
        }
        WorldActionConfig::Continuous { dim } => {
            (dtype, action_history.dims() == [batch_size, context_len, dim + 1])
        }
    };
    ensure_omni!(
        valid_shape && action_history.device() == device && action_history.dtype() == expected_dt,
        "{caller}: invalid action_history ({:?}, {:?}, {})",
        action_history.dims(),
        action_history.device(),
        action_history.dtype()
    );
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
        (Some(exp), _) if exp.contains(&0) => bail_omni!(
            "{caller}: invalid memory_shape {exp:?} for batch_size {batch_size}, latent_hw {latent_hw:?}"
        ),
        (Some(exp), Some(mem)) => {
            let mem_dt = memory_dtype(model, dtype);
            check_tensor_spec(mem, &exp, device, mem_dt, format_args!("{caller}: invalid memory"))
        }
        (Some(exp), None) => bail_omni!("{caller}: missing recurrent memory tensor (expected {exp:?})"),
        (None, Some(mem)) => {
            bail_omni!("{caller}: unexpected recurrent memory tensor {:?} for stateless model", mem.dims())
        }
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
    let (ph, pw) = perception_hw(omni, latent_hw);
    for (name, t, exp) in [
        ("f3", &fp.f3, [batch_size, nc3, ph / 8, pw / 8]),
        ("f4", &fp.f4, [batch_size, nc4, ph / 16, pw / 16]),
        ("f5", &fp.f5, [batch_size, nc5, ph / 32, pw / 32]),
    ] {
        check_tensor_spec(t, &exp, device, dtype, format_args!("{caller}: invalid last_future.{name}"))?;
    }
    Ok(())
}

pub(super) fn encode_neg_one_batch_via_codec<M: OmniModel + ?Sized>(
    model: &M,
    neg1_nchw: &Tensor,
    n_frames: usize,
    device: Device,
    dtype: DType,
    caller: &str,
) -> Result<Tensor> {
    let cfg = model.config();
    let codec = model.codec();
    let (c_z, ds) = (codec.latent_channels(), codec.spatial_downsample());
    let [w, h] = cfg.image_size;
    let (exp_h, exp_w) = ((h as usize) / ds, (w as usize) / ds);
    let _ng = no_grad();
    with_autocast(false, || -> Result<Tensor> {
        let pixels_01 = neg1_nchw.add_scalar(1.0)?.mul_scalar(0.5)?;
        let latents = codec.encode(&pixels_01)?;
        let (lb, lc, lh, lw) = latents.dims4()?;
        ensure_omni!(
            (lb, lc, lh, lw) == (n_frames, c_z, exp_h, exp_w),
            "{caller}: codec::encode returned {:?}, expected [{n_frames}, {c_z}, {exp_h}, {exp_w}]",
            latents.dims()
        );
        cast_dtype_device(latents, dtype, device)
    })
}

/// Encode `frames` (oldest to newest) into `[1, C_z * context_len, H_op, W_op]` via `model.codec()`.
pub(crate) fn encode_context_frames<M: OmniModel + ?Sized>(
    model: &M,
    frames: &[Image],
    device: Device,
    dtype: DType,
) -> Result<Tensor> {
    let cfg = model.config();
    let ctx_rgb = images_to_context_tensor(frames, cfg.context_len, cfg.image_size, device, dtype)?;
    if model.codec().is_pixel_identity() {
        return Ok(ctx_rgb);
    }
    let [w, h] = cfg.image_size;
    let reshaped = ctx_rgb.reshape([cfg.context_len, 3, h as usize, w as usize])?;
    let lat = encode_neg_one_batch_via_codec(
        model,
        &reshaped,
        cfg.context_len,
        device,
        dtype,
        "encode_context_frames",
    )?;
    let (_, c_z, lh, lw) = lat.dims4()?;
    Ok(lat.reshape([1, c_z * cfg.context_len, lh, lw])?)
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
    let neg1 = normalize_single_frame(model, frame, device, dtype, caller)?;
    if model.codec().is_pixel_identity() {
        return Ok(neg1);
    }
    encode_neg_one_batch_via_codec(model, &neg1, 1, device, dtype, caller)
}

/// Return the dynamics latent and the exact RGB tensor used to build it. A split perception
/// encoder needs the original normalized pixels, not a reconstruction of the latent.
pub(super) fn encode_latent_and_rgb<M: OmniModel + ?Sized>(
    model: &M,
    frame: &Image,
    device: Device,
    dtype: DType,
    caller: &str,
) -> Result<(Tensor, Tensor)> {
    let _ng = no_grad();
    with_autocast(false, || {
        let rgb = normalize_single_frame(model, frame, device, dtype, caller)?;
        let latent = encode_neg_one_batch_via_codec(model, &rgb, 1, device, dtype, caller)?;
        Ok((latent, rgb))
    })
}

#[cfg(test)]
thread_local! {
    static SINGLE_FRAME_NORMALIZE_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
pub(super) fn take_single_frame_normalize_calls() -> usize {
    SINGLE_FRAME_NORMALIZE_CALLS.with(|c| c.replace(0))
}

/// Validate and normalize a single frame.
fn normalize_single_frame<M: OmniModel + ?Sized>(
    model: &M,
    frame: &Image,
    device: Device,
    dtype: DType,
    caller: &str,
) -> Result<Tensor> {
    let [ew, eh] = model.config().image_size;
    ensure_omni!(
        frame.width == ew && frame.height == eh,
        "{caller}: frame resolution {}x{} does not match model image_size {ew}x{eh}",
        frame.width,
        frame.height
    );
    #[cfg(test)]
    SINGLE_FRAME_NORMALIZE_CALLS.with(|c| c.set(c.get() + 1));
    let _ng = no_grad();
    with_autocast(false, || Ok(image_to_neg_one_tensor(frame, device, dtype)?))
}

/// Sample step noise with the rollout stream, independent of the action prior.
pub(super) fn rollout_noise(
    shape: [usize; 4],
    deterministic: bool,
    seed: u64,
    counter: u64,
    dtype: DType,
    device: Device,
) -> Result<Tensor> {
    if deterministic {
        return Ok(Tensor::zeros_with(shape, dtype, device)?);
    }
    let mut rng = Rng::seed(folo_data::mix_seed(&[seed, counter, 0x574F_524C]));
    Ok(Tensor::randn_on(shape, 0.0, 1.0, dtype, device, &mut rng)?)
}

/// Only feed the past L-1 actions to the action prior. Each engine supplies its own RNG domain.
#[allow(clippy::too_many_arguments)]
pub(super) fn autonomous_action<M: OmniModel>(
    model: &M,
    context: &Tensor,
    prev_n3: Option<&Tensor>,
    history: &Tensor,
    memory: Option<&Tensor>,
    sampling: ActionForecastSampling,
    dtype: DType,
    rng_key: [u64; 3],
) -> Result<Tensor> {
    let _ng = no_grad();
    with_autocast(false, || {
        let omni = model.omni_model();
        let len = model.config().context_len;
        let use_history = model.supports_action_history() && len > 1;
        let pctx = omni.extract_perception_context_with_prev_n3(context, prev_n3)?;
        let past = (len > 1).then(|| history.narrow(1, 1, len - 1)).transpose()?;
        let prior = omni.predict_action_prior(&pctx, memory, past.as_ref())?;
        let mut rng = Rng::seed(folo_data::mix_seed(&rng_key));
        let step = prior.to_action_step_tensor(sampling, use_history, dtype, Some(&mut rng))?;
        ensure_tight_dense(&step)
    })
}
