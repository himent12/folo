//! Unsupervised test-time venue adaptation for [`FoloOmniModel`] and [`crate::LatentOmniModel`].
//!
//! Because FOLO-Omni uses pure [`GroupNorm`] (zero `BatchNorm2d` layers), adapting to an unseen
//! venue (new room lighting, camera white balance, exposure, or domain shift) with **zero labeled
//! frames** decomposes cleanly into two GroupNorm-native, `wasm32`-clean mechanisms:
//!
//! 1. **Zero-backprop Photometric Venue Calibration ([`VenueColorProfile`], [`VenueColorCalibrator`])**:
//!    fits per-channel RGB mean/std affine alignment with Bayesian shrinkage (`blend_alpha`) and
//!    safe gain clamping (`max_gain`) from a short unlabeled clip toward a source-venue RGB
//!    profile, compiling the mapping into a deterministic `3 × 256` `u8` LUT (`O(pixels)`, zero
//!    weight mutation, zero GPU syncs, pure IEEE arithmetic).
//! 2. **GroupNorm-Affine Unsupervised Test-Time Adaptation ([`VenueAdaptConfig`],
//!    [`NormAffineSnapshot`], [`VenueAdaptReport`], [`adapt_group_norm_affine`])**:
//!    adapts only the targeted `GroupNorm` affine parameters (`weight`/`bias`, `< 0.5%` of total
//!    weights) over unlabeled frames by minimizing confidence-weighted binary Shannon entropy of
//!    detection class probabilities plus an EATA-style L2 anchor penalty toward the original
//!    source `GroupNorm` affine weights, with exact transactional [`NormAffineSnapshot`] capture,
//!    rollback on any error or non-finite value, and bit-identical restoration.

mod photometric;

use std::any::Any;
use std::collections::HashSet;

use folo_core::{DType, Device, Tensor, TensorId, no_grad, with_autocast, with_grad};
use folo_data::Image;
use folo_nn::{GroupNorm, Module};
use folo_vision::model::HeadMode;
use folo_world::image_to_neg_one_tensor;
use serde::{Deserialize, Serialize};

pub use photometric::{VenueColorCalibrator, VenueColorProfile};

use super::OmniModel;
use super::helpers;
use crate::error::{OmniError, Result, ensure_omni};
use crate::model::fast_infer::host_tensor_to_f32_vec;
use crate::model::{FoloOmniModel, OmniNeckFeatures};
use photometric::validate_rgb_image;

/// Probability clamp epsilon used when computing binary Shannon entropy `-p ln p - (1 - p) ln(1 - p)`.
const ENTROPY_PROB_EPS: f32 = 1e-6;

/// Maximum validated adaptation steps per [`adapt_group_norm_affine`] call.
const MAX_ADAPT_STEPS: usize = 32;

/// Maximum validated batch size per [`adapt_group_norm_affine`] step.
const MAX_ADAPT_BATCH_SIZE: usize = 32;

fn as_f32(t: &Tensor) -> Result<Tensor> {
    if t.dtype() == DType::F32 { Ok(t.clone()) } else { Ok(t.to_dtype(DType::F32)?) }
}

fn acc_add(acc: &mut Option<Tensor>, term: Tensor) -> Result<()> {
    *acc = Some(match acc.take() {
        Some(prev) => prev.add(&term)?,
        None => term,
    });
    Ok(())
}

/// Configuration for GroupNorm-affine unsupervised test-time adaptation
/// ([`adapt_group_norm_affine`]).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct VenueAdaptConfig {
    /// Number of test-time adaptation gradient steps (default `3`, validated `1..=32`).
    pub steps: usize,
    /// Number of unlabeled frames processed per adaptation step (default `4`, validated `1..=32`).
    pub batch_size: usize,
    /// Learning rate for clipped SGD on targeted `GroupNorm` affine parameters (default `1e-3`).
    pub lr: f32,
    /// EATA-style L2 tether weight anchoring adapted `GroupNorm` affine parameters toward their
    /// original source checkpoint values to prevent drift/collapse (default `0.05`, finite `>= 0.0`).
    pub anchor_l2: f32,
    /// Confidence margin in `[0.0, 0.5)` focusing entropy minimization on informative
    /// foreground-like anchors while softly attenuating low-confidence background predictions
    /// (default `0.05`).
    pub min_conf_margin: f32,
    /// Global L2 gradient-norm clip threshold for stable updates (default `1.0`, finite `> 0.0`).
    pub max_grad_norm: f32,
    /// When `false` (default), adapts perception `encoder.*` & `neck.*` `GroupNorm` affine
    /// parameters only; when `true`, includes reachable `dynamics.*` encoder and bottleneck
    /// `GroupNorm` affine parameters (`down.*`, `mid.*`) as well, excluding decoder layers
    /// (`up.*`, `out_norm`) that are not exercised by `FuturePyramid` prediction.
    pub adapt_dynamics: bool,
}

impl Default for VenueAdaptConfig {
    fn default() -> Self {
        Self {
            steps: 3,
            batch_size: 4,
            lr: 1e-3,
            anchor_l2: 0.05,
            min_conf_margin: 0.05,
            max_grad_norm: 1.0,
            adapt_dynamics: false,
        }
    }
}

impl VenueAdaptConfig {
    /// Validate all hyperparameter bounds and finiteness invariants.
    pub fn validate(&self) -> Result<()> {
        ensure_omni!(
            (1..=MAX_ADAPT_STEPS).contains(&self.steps),
            "VenueAdaptConfig: steps ({}) must be in 1..={MAX_ADAPT_STEPS}",
            self.steps
        );
        ensure_omni!(
            (1..=MAX_ADAPT_BATCH_SIZE).contains(&self.batch_size),
            "VenueAdaptConfig: batch_size ({}) must be in 1..={MAX_ADAPT_BATCH_SIZE}",
            self.batch_size
        );
        ensure_omni!(
            self.lr.is_finite() && self.lr > 0.0,
            "VenueAdaptConfig: lr ({}) must be finite and > 0.0",
            self.lr
        );
        ensure_omni!(
            self.anchor_l2.is_finite() && self.anchor_l2 >= 0.0,
            "VenueAdaptConfig: anchor_l2 ({}) must be finite and >= 0.0",
            self.anchor_l2
        );
        ensure_omni!(
            self.min_conf_margin.is_finite() && (0.0..0.5).contains(&self.min_conf_margin),
            "VenueAdaptConfig: min_conf_margin ({}) must be finite in [0.0, 0.5)",
            self.min_conf_margin
        );
        ensure_omni!(
            self.max_grad_norm.is_finite() && self.max_grad_norm > 0.0,
            "VenueAdaptConfig: max_grad_norm ({}) must be finite and > 0.0",
            self.max_grad_norm
        );
        Ok(())
    }

    /// Set the number of adaptation gradient steps (`1..=32`).
    pub fn with_steps(mut self, steps: usize) -> Self {
        self.steps = steps;
        self
    }

    /// Set the batch size per adaptation step (`1..=32`).
    pub fn with_batch_size(mut self, batch_size: usize) -> Self {
        self.batch_size = batch_size;
        self
    }

    /// Set the learning rate (`> 0.0`).
    pub fn with_lr(mut self, lr: f32) -> Self {
        self.lr = lr;
        self
    }

    /// Set the EATA anchor L2 regularization weight (`>= 0.0`).
    pub fn with_anchor_l2(mut self, anchor_l2: f32) -> Self {
        self.anchor_l2 = anchor_l2;
        self
    }

    /// Set the confidence focus margin in `[0.0, 0.5)`.
    pub fn with_min_conf_margin(mut self, min_conf_margin: f32) -> Self {
        self.min_conf_margin = min_conf_margin;
        self
    }

    /// Set the global L2 gradient-norm clip threshold (`> 0.0`).
    pub fn with_max_grad_norm(mut self, max_grad_norm: f32) -> Self {
        self.max_grad_norm = max_grad_norm;
        self
    }

    /// Toggle whether `dynamics.*` `GroupNorm` affine parameters are included alongside
    /// perception `encoder.*` and `neck.*`.
    pub fn with_adapt_dynamics(mut self, adapt_dynamics: bool) -> Self {
        self.adapt_dynamics = adapt_dynamics;
        self
    }
}

/// Collect all learnable `GroupNorm` affine `.weight` and `.bias` parameters under `encoder` and
/// `neck` (plus reachable encoder/bottleneck `dynamics` layers `down.*`/`mid.*` when
/// `adapt_dynamics == true`) in canonical pre-order.
fn collect_group_norm_affine_params(model: &FoloOmniModel, adapt_dynamics: bool) -> Vec<(String, Tensor)> {
    let mut out = Vec::new();
    let mut visit_root = |root_name: &str, root: &dyn Module| {
        root.for_each_module(&mut |path, child| {
            if root_name == "dynamics" && (path.starts_with("up.") || path == "out_norm") {
                return;
            }
            let any: &dyn Any = child;
            if let Some(gn) = any.downcast_ref::<GroupNorm>() {
                if let Some(w) = &gn.weight {
                    out.push((format!("{root_name}.{path}.weight"), w.clone()));
                }
                if let Some(b) = &gn.bias {
                    out.push((format!("{root_name}.{path}.bias"), b.clone()));
                }
            }
        });
    };
    visit_root("encoder", &model.encoder);
    visit_root("neck", &model.neck);
    if adapt_dynamics {
        visit_root("dynamics", &model.dynamics);
    }
    out
}

fn deep_clone_detached(t: &Tensor) -> Result<Tensor> {
    let _ng = no_grad();
    let dst = Tensor::zeros_like(t)?;
    dst.copy_from(t)?;
    Ok(dst)
}

/// On-device snapshot of a [`FoloOmniModel`]'s targeted `GroupNorm` affine parameters (`weight`
/// and `bias`), enabling zero-readback, `wasm32`-clean capture and bit-identical restoration.
#[derive(Debug, Clone)]
pub struct NormAffineSnapshot {
    adapt_dynamics: bool,
    entries: Vec<(String, Tensor)>,
}

impl NormAffineSnapshot {
    /// Capture detached deep copies of all targeted `GroupNorm` `.weight` and `.bias` parameters
    /// on `model.device()` with zero host readback (`wasm32`-safe).
    pub fn capture<M: OmniModel>(model: &M, adapt_dynamics: bool) -> Result<Self> {
        let params = collect_group_norm_affine_params(model.omni_model(), adapt_dynamics);
        let mut entries = Vec::with_capacity(params.len());
        for (name, tensor) in params {
            entries.push((name, deep_clone_detached(&tensor)?));
        }
        Ok(Self { adapt_dynamics, entries })
    }

    /// Transactionally validate names, shapes, devices, dtypes, and non-overlapping writability,
    /// then restore every captured `GroupNorm` affine parameter bit-identically in place.
    ///
    /// Takes `&mut M` so callers cannot race restoration against concurrent inference or
    /// adaptation on the same model.
    pub fn restore<M: OmniModel>(&self, model: &mut M) -> Result<()> {
        self.restore_omni(model.omni_model())
    }

    fn restore_omni(&self, omni: &FoloOmniModel) -> Result<()> {
        let live = collect_group_norm_affine_params(omni, self.adapt_dynamics);
        ensure_omni!(
            live.len() == self.entries.len(),
            "NormAffineSnapshot::restore: snapshot has {} tensors, model has {}",
            self.entries.len(),
            live.len()
        );
        for ((live_name, live_t), (snap_name, snap_t)) in live.iter().zip(&self.entries) {
            ensure_omni!(
                live_name == snap_name,
                "NormAffineSnapshot::restore: parameter name mismatch (`{live_name}` != `{snap_name}`)"
            );
            ensure_omni!(
                live_t.dims() == snap_t.dims(),
                "NormAffineSnapshot::restore: shape mismatch on `{live_name}` ({:?} != {:?})",
                live_t.dims(),
                snap_t.dims()
            );
            ensure_omni!(
                live_t.device() == snap_t.device(),
                "NormAffineSnapshot::restore: device mismatch on `{live_name}` ({:?} != {:?})",
                live_t.device(),
                snap_t.device()
            );
            ensure_omni!(
                live_t.dtype() == snap_t.dtype(),
                "NormAffineSnapshot::restore: dtype mismatch on `{live_name}` ({} != {})",
                live_t.dtype(),
                snap_t.dtype()
            );
            ensure_omni!(
                live_t.layout().is_non_overlapping(),
                "NormAffineSnapshot::restore: target `{live_name}` is a non-writable overlapping/broadcast view"
            );
        }
        let _ng = no_grad();
        for ((_, live_t), (_, snap_t)) in live.iter().zip(&self.entries) {
            live_t.copy_from(snap_t)?;
        }
        Ok(())
    }

    /// Number of captured `GroupNorm` affine parameter tensors.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// True if no `GroupNorm` affine parameter tensors were captured.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

/// Summary metrics returned by [`adapt_group_norm_affine`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VenueAdaptReport {
    /// Number of `GroupNorm` affine parameter tensors adapted.
    pub params_adapted: usize,
    /// Number of unlabeled target frames provided for adaptation.
    pub frames_used: usize,
    /// Number of gradient steps completed.
    pub steps_completed: usize,
    /// Confidence-weighted mean binary Shannon entropy before adaptation.
    pub initial_entropy: f32,
    /// Confidence-weighted mean binary Shannon entropy after adaptation.
    pub final_entropy: f32,
    /// Mean per-tensor L2 parameter shift `mean_k ||theta_k - theta_k^0||_2` from the initial snapshot.
    pub mean_param_shift_l2: f32,
}

/// RAII transaction guard ensuring `GroupNorm` affine weights, all `requires_grad` flags, and
/// original `train/eval` mode are restored atomically on any early error, non-finite value, or panic.
struct AdaptTransaction<'a> {
    omni: &'a FoloOmniModel,
    snapshot: NormAffineSnapshot,
    saved_grad: Vec<(Tensor, bool)>,
    was_training: bool,
    finalized: bool,
}

impl<'a> AdaptTransaction<'a> {
    fn enter(omni: &'a FoloOmniModel, adapt_dynamics: bool, target_ids: &HashSet<TensorId>) -> Result<Self> {
        let snapshot = NormAffineSnapshot::capture(omni, adapt_dynamics)?;
        let was_training = omni.is_training();
        let all_params = omni.named_parameters();
        let mut saved_grad = Vec::with_capacity(all_params.len());
        for (_, p) in all_params {
            let prev = p.requires_grad();
            saved_grad.push((p.clone(), prev));
            p.set_requires_grad(target_ids.contains(&p.id()));
        }
        omni.eval();
        Ok(Self { omni, snapshot, saved_grad, was_training, finalized: false })
    }

    fn restore_flags_and_mode(&self) {
        for (p, prev) in &self.saved_grad {
            p.set_requires_grad(*prev);
        }
        self.omni.set_training(self.was_training);
    }

    fn commit(mut self) {
        self.finalized = true;
        self.restore_flags_and_mode();
    }

    fn rollback(mut self) -> Result<()> {
        self.finalized = true;
        let res = self.snapshot.restore_omni(self.omni);
        self.restore_flags_and_mode();
        res
    }
}

impl Drop for AdaptTransaction<'_> {
    fn drop(&mut self) {
        if !self.finalized {
            let _ = self.snapshot.restore_omni(self.omni);
            self.restore_flags_and_mode();
        }
    }
}

fn scalar_f32(t: &Tensor, caller: &str) -> Result<f32> {
    let cpu = if t.device().is_cpu() { t.clone() } else { t.to_device(Device::Cpu)? };
    let v = host_tensor_to_f32_vec(&cpu)?;
    ensure_omni!(v.len() == 1, "{caller}: expected scalar tensor, got len {}", v.len());
    Ok(v[0])
}

/// Encode all unlabeled RGB frames ONCE under `no_grad()` into model operating space (`[-1, 1]`
/// RGB for pixel-space [`FoloOmniModel`], or `WorldVae` latents for [`crate::LatentOmniModel`]),
/// validating uniform resolution and divisibility constraints up front.
fn encode_unlabeled_frames<M: OmniModel>(
    model: &M,
    frames: &[Image],
    device: Device,
    weight_dt: DType,
) -> Result<(Vec<Tensor>, [usize; 2], [usize; 2])> {
    ensure_omni!(!frames.is_empty(), "adapt_group_norm_affine: unlabeled_frames must not be empty");
    let (c_z, ds, _, _) = helpers::validate_omni_model_codec(model, "adapt_group_norm_affine")?;

    let mut expected_wh: Option<(u32, u32)> = None;
    for (idx, frame) in frames.iter().enumerate() {
        validate_rgb_image(frame, &format!("adapt_group_norm_affine: frame[{idx}]"))?;
        match expected_wh {
            Some((ew, eh)) => ensure_omni!(
                frame.width == ew && frame.height == eh,
                "adapt_group_norm_affine: frame[{idx}] resolution {}x{} != frame[0] resolution {ew}x{eh}",
                frame.width,
                frame.height
            ),
            None => expected_wh = Some((frame.width, frame.height)),
        }
    }
    let (px_w_u32, px_h_u32) = expected_wh.expect("non-empty frames checked");
    let (px_w, px_h) = (px_w_u32 as usize, px_h_u32 as usize);
    ensure_omni!(
        px_w.is_multiple_of(ds) && px_h.is_multiple_of(ds),
        "adapt_group_norm_affine: frame resolution {px_w}x{px_h} must be divisible by codec downsample {ds}"
    );
    let (lat_w, lat_h) = (px_w / ds, px_h / ds);
    ensure_omni!(
        lat_w >= 32 && lat_h >= 32 && lat_w.is_multiple_of(32) && lat_h.is_multiple_of(32),
        "adapt_group_norm_affine: operating spatial size {lat_w}x{lat_h} (from {px_w}x{px_h} / {ds}) must be >= 32 and divisible by 32"
    );

    let codec = model.codec();
    let is_pixel = codec.is_pixel_identity();
    let _ng = no_grad();
    let encoded = with_autocast(false, || -> Result<Vec<Tensor>> {
        let mut out = Vec::with_capacity(frames.len());
        for (idx, frame) in frames.iter().enumerate() {
            let neg1 = image_to_neg_one_tensor(frame, device, weight_dt)?;
            if is_pixel {
                out.push(neg1.detach());
            } else {
                let unit = neg1.add_scalar(1.0)?.mul_scalar(0.5)?;
                let z = codec.encode(&unit)?;
                let (zb, zc, zh, zw) = z.dims4()?;
                ensure_omni!(
                    (zb, zc, zh, zw) == (1, c_z, lat_h, lat_w),
                    "adapt_group_norm_affine: codec::encode(frame[{idx}]) returned {:?}, expected [1, {c_z}, {lat_h}, {lat_w}]",
                    z.dims()
                );
                let z = if z.dtype() == weight_dt { z } else { z.to_dtype(weight_dt)? };
                let z = if z.device() == device { z } else { z.to_device(device)? };
                out.push(z.detach());
            }
        }
        Ok(out)
    })?;

    Ok((encoded, [px_h, px_w], [lat_h, lat_w]))
}

fn extract_cls_logits_from_neck(
    omni: &FoloOmniModel,
    neck: &OmniNeckFeatures,
    pixel_hw: [usize; 2],
) -> Result<Tensor> {
    if omni.detect_head.head_mode() == HeadMode::O2o {
        Ok(omni.detect_head.forward_with_cls_maps_mode(neck, pixel_hw, true)?.0.cls_raw)
    } else {
        let maps = omni.detect_head.forward_cls_maps_only(neck)?;
        let mut flat = Vec::with_capacity(4);
        if let (Some(n2), Some(p2)) = (&neck.n2, &omni.detect_head.p2_level) {
            let m2 = p2.cls_branch.forward_with_feat(n2)?.0;
            let (b, nc, h, w) = m2.dims4()?;
            flat.push(m2.reshape([b, nc, h * w])?);
        }
        for m in maps {
            let (b, nc, h, w) = m.dims4()?;
            flat.push(m.reshape([b, nc, h * w])?);
        }
        Ok(Tensor::cat(&flat, 2)?)
    }
}

/// Confidence-weighted binary Shannon entropy `(weighted_sum, weight_sum)` over raw class logits
/// `[B, nc, A]` in `F32`.
///
/// Computes `H(p) = -p * ln(p) - (1 - p) * ln(1 - p)` with `p = sigmoid(cls_logits)` clamped to
/// `[1e-6, 1 - 1e-6]`, plus a detached `logits - logits` guard so `NaN` or `±Inf` logits poison
/// the returned numerator with `NaN` rather than being silently saturated by `sigmoid`/`clamp`.
fn weighted_binary_entropy_parts(cls_logits: &Tensor, min_conf_margin: f32) -> Result<(Tensor, Tensor)> {
    let logits_f32 = as_f32(cls_logits)?;
    let det_logits = logits_f32.detach();
    let finite_guard = det_logits.sub(&det_logits)?;
    let p = logits_f32.sigmoid()?.clamp(ENTROPY_PROB_EPS, 1.0 - ENTROPY_PROB_EPS)?;
    let one_minus_p = p.rsub_scalar(1.0)?;
    let ent = p.mul(&p.log()?)?.add(&one_minus_p.mul(&one_minus_p.log()?)?)?.neg()?.add(&finite_guard)?;
    if min_conf_margin == 0.0 {
        let num = ent.sum_all()?;
        let den = Tensor::full_with([], ent.numel() as f64, DType::F32, ent.device())?;
        return Ok((num, den));
    }
    let weights = p.detach().div_scalar(min_conf_margin)?.clamp(0.0, 1.0)?;
    Ok((ent.mul(&weights)?.sum_all()?, weights.sum_all()?))
}

/// Confidence-weighted mean binary Shannon entropy over raw class logits `[B, nc, A]` in `F32`.
///
/// When `min_conf_margin > 0.0`, applies continuous detached confidence weights
/// `w = clamp(p_det / min_conf_margin, 0.0, 1.0)` so anchors at or above `min_conf_margin` carry
/// full weight `1.0`, ultra-low-confidence background anchors are smoothly suppressed, and frames
/// where all anchors lie below `min_conf_margin` remain softly weighted with strictly positive
/// denominator and well-defined finite gradients.
#[cfg(test)]
fn weighted_binary_entropy(cls_logits: &Tensor, min_conf_margin: f32) -> Result<Tensor> {
    let (num, den) = weighted_binary_entropy_parts(cls_logits, min_conf_margin)?;
    Ok(num.div(&den.maximum_scalar(ENTROPY_PROB_EPS)?)?)
}

fn gather_batch(encoded_frames: &[Tensor], indices: &[usize]) -> Result<Tensor> {
    if indices.len() == 1 {
        Ok(encoded_frames[indices[0]].clone())
    } else {
        let refs: Vec<&Tensor> = indices.iter().map(|&i| &encoded_frames[i]).collect();
        Ok(Tensor::cat(&refs, 0)?)
    }
}

fn gather_causal_context_batch(
    encoded_frames: &[Tensor],
    indices: &[usize],
    context_len: usize,
) -> Result<Tensor> {
    if context_len == 1 {
        return gather_batch(encoded_frames, indices);
    }
    let mut rows = Vec::with_capacity(indices.len());
    for &idx in indices {
        let mut slots = Vec::with_capacity(context_len);
        for offset in (0..context_len).rev() {
            slots.push(&encoded_frames[idx.saturating_sub(offset)]);
        }
        rows.push(Tensor::cat(&slots, 1)?);
    }
    if rows.len() == 1 {
        Ok(rows.pop().expect("single row"))
    } else {
        let refs: Vec<&Tensor> = rows.iter().collect();
        Ok(Tensor::cat(&refs, 0)?)
    }
}

type EntropyParts = (Tensor, Tensor);

fn compute_batch_entropy_parts<M: OmniModel>(
    model: &M,
    encoded_frames: &[Tensor],
    indices: &[usize],
    pixel_hw: [usize; 2],
    latent_hw: [usize; 2],
    cfg: &VenueAdaptConfig,
) -> Result<(EntropyParts, Option<EntropyParts>)> {
    let omni = model.omni_model();
    let batch = gather_batch(encoded_frames, indices)?;
    let pyr = omni.encoder.forward_neck_inputs_opt(&batch, false)?;
    let neck = omni.neck.forward_from_inputs(&pyr)?;
    let vis_cls = extract_cls_logits_from_neck(omni, &neck, pixel_hw)?;
    let vis_parts = weighted_binary_entropy_parts(&vis_cls, cfg.min_conf_margin)?;

    if !cfg.adapt_dynamics {
        return Ok((vis_parts, None));
    }

    let b = indices.len();
    let dev = omni.device();
    let weight_dt = omni.weight_dtype();
    let c_z = omni.config().latent_channels;
    let ctx_len = omni.config().context_len;
    let [lh, lw] = latent_hw;
    let context = gather_causal_context_batch(encoded_frames, indices, ctx_len)?;
    let x_t = Tensor::zeros_with([b, c_z, lh, lw], weight_dt, dev)?;
    let t = Tensor::zeros_with([b], weight_dt, dev)?;
    let tau = Tensor::zeros_with([b], weight_dt, dev)?;
    let action = helpers::empty_action_history(&omni.config().action, b, ctx_len, weight_dt, dev)?;
    let memory = helpers::init_memory(model, b, latent_hw, weight_dt, dev, "adapt_group_norm_affine")?;
    let fp = omni.predict_future_pyramid_only(&x_t, &context, &t, &tau, &action, memory.as_ref(), None)?;
    let fut_cls = extract_cls_logits_from_neck(omni, &fp.as_neck_features(), pixel_hw)?;
    let fut_parts = weighted_binary_entropy_parts(&fut_cls, cfg.min_conf_margin)?;
    Ok((vis_parts, Some(fut_parts)))
}

fn compute_batch_entropy<M: OmniModel>(
    model: &M,
    encoded_frames: &[Tensor],
    indices: &[usize],
    pixel_hw: [usize; 2],
    latent_hw: [usize; 2],
    cfg: &VenueAdaptConfig,
) -> Result<Tensor> {
    let ((vis_num, vis_den), fut) =
        compute_batch_entropy_parts(model, encoded_frames, indices, pixel_hw, latent_hw, cfg)?;
    let vis_ent = vis_num.div(&vis_den.maximum_scalar(ENTROPY_PROB_EPS)?)?;
    if let Some((fut_num, fut_den)) = fut {
        let fut_ent = fut_num.div(&fut_den.maximum_scalar(ENTROPY_PROB_EPS)?)?;
        Ok(vis_ent.add(&fut_ent)?.mul_scalar(0.5)?)
    } else {
        Ok(vis_ent)
    }
}

fn eval_dataset_entropy<M: OmniModel>(
    model: &M,
    encoded_frames: &[Tensor],
    pixel_hw: [usize; 2],
    latent_hw: [usize; 2],
    cfg: &VenueAdaptConfig,
) -> Result<f32> {
    let _ng = no_grad();
    with_autocast(false, || -> Result<f32> {
        let n = encoded_frames.len();
        let chunk = cfg.batch_size.min(n);
        let mut vis_num_sum = 0.0f64;
        let mut vis_den_sum = 0.0f64;
        let mut fut_num_sum = 0.0f64;
        let mut fut_den_sum = 0.0f64;
        let mut offset = 0usize;
        while offset < n {
            let end = (offset + chunk).min(n);
            let indices: Vec<usize> = (offset..end).collect();
            let ((vn, vd), fut) =
                compute_batch_entropy_parts(model, encoded_frames, &indices, pixel_hw, latent_hw, cfg)?;
            let mut scalars = vec![vn.reshape([1])?, vd.reshape([1])?];
            if let Some((fn_t, fd_t)) = fut {
                scalars.push(fn_t.reshape([1])?);
                scalars.push(fd_t.reshape([1])?);
            }
            let packed = Tensor::cat(&scalars, 0)?;
            let packed_cpu = if packed.device().is_cpu() { packed } else { packed.to_device(Device::Cpu)? };
            let vals = host_tensor_to_f32_vec(&packed_cpu)?;
            ensure_omni!(
                vals.iter().all(|v| v.is_finite()),
                "adapt_group_norm_affine: non-finite entropy statistics ({vals:?})"
            );
            vis_num_sum += f64::from(vals[0]);
            vis_den_sum += f64::from(vals[1]);
            if cfg.adapt_dynamics {
                fut_num_sum += f64::from(vals[2]);
                fut_den_sum += f64::from(vals[3]);
            }
            offset = end;
        }
        let eps = f64::from(ENTROPY_PROB_EPS);
        let vis_ent = vis_num_sum / vis_den_sum.max(eps);
        let out = if cfg.adapt_dynamics {
            let fut_ent = fut_num_sum / fut_den_sum.max(eps);
            0.5 * (vis_ent + fut_ent)
        } else {
            vis_ent
        };
        ensure_omni!(out.is_finite(), "adapt_group_norm_affine: non-finite dataset entropy ({out})");
        Ok(out as f32)
    })
}

fn measure_param_shift_and_check_finite(
    target_params: &[(String, Tensor)],
    snapshot: &NormAffineSnapshot,
) -> Result<f32> {
    let _ng = no_grad();
    let k = target_params.len();
    let mut sq_parts = Vec::with_capacity(k + 1);
    let mut param_check_sq: Option<Tensor> = None;

    for ((_, p), (_, p0)) in target_params.iter().zip(&snapshot.entries) {
        let (p_f32, p0_f32) = (as_f32(p)?, as_f32(p0)?);
        acc_add(&mut param_check_sq, p_f32.square()?.sum_all()?)?;
        sq_parts.push(p_f32.sub(&p0_f32)?.square()?.sum_all()?.reshape([1])?);
    }

    sq_parts.push(param_check_sq.expect("non-empty target_params").reshape([1])?);
    let packed = Tensor::cat(&sq_parts, 0)?;
    let packed_cpu = if packed.device().is_cpu() { packed } else { packed.to_device(Device::Cpu)? };
    let vals = host_tensor_to_f32_vec(&packed_cpu)?;
    ensure_omni!(vals.len() == k + 1, "adapt_group_norm_affine: shift check len {} != {}", vals.len(), k + 1);
    ensure_omni!(
        vals[k].is_finite(),
        "adapt_group_norm_affine: adapted GroupNorm parameters became non-finite"
    );

    let mut l2_sum = 0.0f64;
    for (idx, &d_sq) in vals[..k].iter().enumerate() {
        ensure_omni!(
            d_sq.is_finite(),
            "adapt_group_norm_affine: non-finite shift on `{}` ({d_sq})",
            target_params[idx].0
        );
        l2_sum += f64::from(d_sq).max(0.0).sqrt();
    }
    Ok((l2_sum / (k as f64)) as f32)
}

/// Unsupervised GroupNorm-affine test-time adaptation (Tent / EATA style) for both pixel-space
/// [`FoloOmniModel`] and latent-space [`crate::LatentOmniModel`].
///
/// Adapts **only** the targeted `GroupNorm` affine `.weight` and `.bias` parameters (`encoder.*`
/// and `neck.*` by default, plus reachable `dynamics.down.*` and `dynamics.mid.*` encoder/bottleneck
/// layers when `cfg.adapt_dynamics == true`) using confidence-weighted binary Shannon entropy
/// minimization on raw detection class probabilities paired with EATA L2 anchor regularization
/// toward the original source `GroupNorm` weights. When weights are stored in `F16`, lightweight
/// `F32` master copies are maintained for the targeted `GroupNorm` tensors so small updates
/// accumulate without half-precision underflow.
///
/// Takes `&mut M` so concurrent inference or adaptation cannot observe partially mutated weights,
/// `requires_grad` flags, or temporary `eval` mode. All non-target weights (every `Conv2d`,
/// `Linear`, `detect_head`, `object_prior`, `future_adapter`, `predictive_gate`, `WorldVae`,
/// `dynamics.up.*`, `dynamics.out_norm`, and all of `dynamics` when `adapt_dynamics == false`)
/// remain strictly bit-identical. Works cleanly even when invoked inside an outer `no_grad()`
/// scope (restoring the caller's grad mode on return). On any error or non-finite
/// loss/gradient/parameter, original weights, `requires_grad` flags, and `train/eval` mode are
/// restored transactionally and any rollback failure is surfaced explicitly.
///
/// On `wasm32-unknown-unknown`, GPU (WebGPU) models return [`crate::OmniError::Invalid`] because
/// synchronous scalar readbacks are unsupported by browser WebGPU; CPU models run directly.
pub fn adapt_group_norm_affine<M: OmniModel>(
    model: &mut M,
    unlabeled_frames: &[Image],
    cfg: &VenueAdaptConfig,
) -> Result<VenueAdaptReport> {
    cfg.validate()?;
    let (dev, weight_dt, target_params, target_ids) = {
        let omni = model.omni_model();
        let dev = omni.device();
        let weight_dt = omni.weight_dtype();
        helpers::check_wasm_gpu_readback(dev, "adapt_group_norm_affine")?;

        let target_params = collect_group_norm_affine_params(omni, cfg.adapt_dynamics);
        ensure_omni!(
            !target_params.is_empty(),
            "adapt_group_norm_affine: model contains no affine GroupNorm parameters to adapt"
        );
        let target_ids: HashSet<TensorId> = target_params.iter().map(|(_, p)| p.id()).collect();
        (dev, weight_dt, target_params, target_ids)
    };

    // Encode unlabeled frames ONCE under no_grad() before touching any parameter flags or weights,
    // keeping WorldVae 100% frozen in latent mode and rejecting invalid inputs before mutation.
    let (encoded_frames, pixel_hw, latent_hw) =
        encode_unlabeled_frames(model, unlabeled_frames, dev, weight_dt)?;

    // Capture transactional snapshot, requires_grad flags, and train/eval mode.
    let guard = AdaptTransaction::enter(model.omni_model(), cfg.adapt_dynamics, &target_ids)?;

    let run_result = (|| -> Result<VenueAdaptReport> {
        let initial_entropy = eval_dataset_entropy(model, &encoded_frames, pixel_hw, latent_hw, cfg)?;

        let mut f32_masters: Option<Vec<Tensor>> = if weight_dt != DType::F32 {
            let _ng = no_grad();
            let mut masters = Vec::with_capacity(target_params.len());
            for (_, p) in &target_params {
                masters.push(deep_clone_detached(&as_f32(p)?)?);
            }
            Some(masters)
        } else {
            None
        };

        let n_frames = encoded_frames.len();
        let eff_batch = cfg.batch_size.min(n_frames);

        for step in 0..cfg.steps {
            let start = (step * eff_batch) % n_frames;
            let indices: Vec<usize> = (0..eff_batch).map(|i| (start + i) % n_frames).collect();

            let loss = with_grad(|| {
                with_autocast(false, || -> Result<Tensor> {
                    let mut total =
                        compute_batch_entropy(model, &encoded_frames, &indices, pixel_hw, latent_hw, cfg)?;
                    if cfg.anchor_l2 > 0.0 {
                        let mut l2_acc: Option<Tensor> = None;
                        for ((_, p), (_, p0)) in target_params.iter().zip(&guard.snapshot.entries) {
                            acc_add(&mut l2_acc, as_f32(p)?.sub(&as_f32(p0)?)?.square()?.sum_all()?)?;
                        }
                        if let Some(l2) = l2_acc {
                            total = total.add(&l2.mul_scalar(cfg.anchor_l2)?)?;
                        }
                    }
                    Ok(total)
                })
            })?;

            let loss_val = scalar_f32(&loss, "adapt_group_norm_affine")?;
            ensure_omni!(
                loss_val.is_finite(),
                "adapt_group_norm_affine: non-finite loss ({loss_val}) at step {step}"
            );

            let grads = loss.backward()?;

            let mut norm_sq_t: Option<Tensor> = None;
            let mut step_grads: Vec<(usize, Tensor)> = Vec::with_capacity(target_params.len());
            for (idx, (_, p)) in target_params.iter().enumerate() {
                if let Some(g) = grads.get(p) {
                    let g_f32 = as_f32(g)?;
                    acc_add(&mut norm_sq_t, g_f32.square()?.sum_all()?)?;
                    step_grads.push((idx, g_f32));
                }
            }

            if let Some(nsq_t) = norm_sq_t {
                let norm_sq = scalar_f32(&nsq_t, "adapt_group_norm_affine")?;
                ensure_omni!(
                    norm_sq.is_finite(),
                    "adapt_group_norm_affine: non-finite gradient norm ({norm_sq}) at step {step}"
                );
                let grad_norm = f64::from(norm_sq).max(0.0).sqrt() as f32;
                let clip_scale =
                    if grad_norm > cfg.max_grad_norm { cfg.max_grad_norm / grad_norm } else { 1.0 };
                let eff_lr = cfg.lr * clip_scale;

                let _ng = no_grad();
                for (idx, g_f32) in &step_grads {
                    let (_, p) = &target_params[*idx];
                    if let Some(masters) = f32_masters.as_mut() {
                        masters[*idx].add_scaled_assign(g_f32, -eff_lr)?;
                        p.copy_from(&masters[*idx].to_dtype(p.dtype())?)?;
                    } else {
                        p.add_scaled_assign(g_f32, -eff_lr)?;
                    }
                }
            }
        }

        let mean_param_shift_l2 = measure_param_shift_and_check_finite(&target_params, &guard.snapshot)?;
        let final_entropy = eval_dataset_entropy(model, &encoded_frames, pixel_hw, latent_hw, cfg)?;

        Ok(VenueAdaptReport {
            params_adapted: target_params.len(),
            frames_used: n_frames,
            steps_completed: cfg.steps,
            initial_entropy,
            final_entropy,
            mean_param_shift_l2,
        })
    })();

    match run_result {
        Ok(report) => {
            guard.commit();
            Ok(report)
        }
        Err(primary) => match guard.rollback() {
            Ok(()) => Err(primary),
            Err(rb_err) => {
                Err(OmniError::Invalid(format!("{primary}; transactional rollback also failed: {rb_err}")))
            }
        },
    }
}

#[cfg(test)]
mod tests {
    use folo_core::Tensor;
    use folo_core::rng::Rng;
    use folo_data::Image;

    use super::{
        NormAffineSnapshot, VenueColorCalibrator, VenueColorProfile, collect_group_norm_affine_params,
        weighted_binary_entropy,
    };
    use crate::FoloOmniModel;
    use crate::test_util::{make_img, tiny_disc_cfg};

    #[test]
    fn collect_group_norm_affine_params_respects_adapt_dynamics_scope() {
        let model = FoloOmniModel::new(tiny_disc_cfg(3), &mut Rng::seed(701)).unwrap();
        let perc = collect_group_norm_affine_params(&model, false);
        let with_dyn = collect_group_norm_affine_params(&model, true);

        assert!(!perc.is_empty());
        assert!(with_dyn.len() > perc.len());
        assert!(perc.iter().all(|(n, _)| {
            (n.starts_with("encoder.") || n.starts_with("neck."))
                && (n.ends_with(".weight") || n.ends_with(".bias"))
        }));
        assert!(with_dyn.iter().any(|(n, _)| n.starts_with("dynamics.down.")));
        assert!(with_dyn.iter().any(|(n, _)| n.starts_with("dynamics.mid.")));
        assert!(with_dyn.iter().all(|(n, _)| {
            !n.starts_with("dynamics.up.")
                && !n.starts_with("dynamics.out_norm.")
                && !n.starts_with("detect_head.")
                && !n.starts_with("object_prior.")
                && !n.starts_with("future_adapter.")
                && !n.starts_with("predictive_gate.")
        }));

        let snap_perc = NormAffineSnapshot::capture(&model, false).unwrap();
        let snap_dyn = NormAffineSnapshot::capture(&model, true).unwrap();
        assert_eq!(snap_perc.len(), perc.len());
        assert_eq!(snap_dyn.len(), with_dyn.len());
        assert!(!snap_perc.is_empty());
    }

    #[test]
    fn calibrator_identity_and_flat_channel_lut_exactness() {
        let frames = vec![make_img(1), make_img(2)];
        let prof = VenueColorProfile::from_frames(&frames).unwrap();
        let id = VenueColorCalibrator::fit(prof, &frames, 1.0, 2.0).unwrap();
        assert_eq!(id.gain(), [1.0, 1.0, 1.0]);
        assert_eq!(id.bias(), [0.0, 0.0, 0.0]);
        for f in &frames {
            assert_eq!(id.apply(f).unwrap(), *f);
        }

        for b in 0..=255u8 {
            let flat = Image::new(8, 8, [b, b, b]);
            let flat_cal = VenueColorCalibrator::fit(
                VenueColorProfile::neutral(),
                std::slice::from_ref(&flat),
                1.0,
                3.0,
            )
            .unwrap();
            assert_eq!(flat_cal.gain(), [1.0, 1.0, 1.0]);
            assert!(flat_cal.bias().iter().all(|v| v.is_finite()));
            let shifted = flat_cal.apply(&flat).unwrap();
            assert_eq!(shifted.pixel(0, 0), [128, 128, 128], "flat byte {b} did not map to exact 128");
        }
    }

    #[test]
    fn weighted_binary_entropy_handles_all_below_margin_zero_margin_and_non_finite_logits() {
        let low_logits = Tensor::full([1, 3, 16], -4.6).requires_grad_();
        let ent_soft = weighted_binary_entropy(&low_logits, 0.05).unwrap();
        let ent_unweighted = weighted_binary_entropy(&low_logits, 0.0).unwrap();
        let v_soft = ent_soft.to_vec::<f32>().unwrap()[0];
        let v_unw = ent_unweighted.to_vec::<f32>().unwrap()[0];
        assert!(v_soft.is_finite() && v_soft > 0.0);
        assert!((v_soft - v_unw).abs() < 1e-5);
        let grads = ent_soft.backward().unwrap();
        let g = grads.get(&low_logits).unwrap().to_vec::<f32>().unwrap();
        assert!(g.iter().all(|x| x.is_finite() && *x > 0.0));

        // Non-finite logits (NaN, +Inf, -Inf) must poison entropy with NaN instead of clamping cleanly.
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let poisoned = Tensor::from_slice(&[0.0f32, bad, 0.25, -0.5], [1, 2, 2]).unwrap();
            for margin in [0.0f32, 0.05] {
                let ent = weighted_binary_entropy(&poisoned, margin).unwrap();
                let val = ent.to_vec::<f32>().unwrap()[0];
                assert!(val.is_nan(), "expected NaN entropy for logit={bad} margin={margin}, got {val}");
            }
        }
    }
}
