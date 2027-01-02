//! Unified `wasm32`-clean inference runtimes for [`FoloOmniModel`] and [`LatentOmniModel`]:
//! - [`OmniModel`]: unified trait implemented by both [`FoloOmniModel`] and [`LatentOmniModel`].
//! - [`OmniRolloutEngine`]: single-stream autoregressive rollout engine extracting
//!   [`crate::OmniPerceptionContext`] ONCE per step and compiling the entire step into a cached
//!   [`folo_gpu::ForwardPlans::run_many`] GPU plan.
//! - [`TemporalDetectEngine`]: real-time streaming object detector augmented by world-model
//!   physics priors ([`crate::PredictiveFusionGate`]) and multi-step box anticipation.
//! - [`BatchedOmniRolloutEngine`]: parallel `B`-branch counterfactual rollout engine with Common
//!   Random Numbers, on-device [`BatchedOmniRolloutEngine::select_branches`], and single-pass
//!   batched [`crate::FuturePyramid`] detection decoding.
//! - [`detect_image_tiled`]: SAHI-style tiled high-resolution detection over arbitrary-aspect-ratio
//!   frames (720p/1080p/4K) with batched tile inference, exact letterbox unmapping, and cross-tile
//!   IoS/IoU merging.
//! - [`adaptive_crop`]: strictly causal motion-guided adaptive high-resolution cropping
//!   ([`AdaptiveCropConfig`], [`AdaptiveCropProposer`], [`AdaptiveCropRunner`],
//!   [`merge_full_and_crop_detections`]) with strictly bounded per-frame cost (`<= K` crops/frame)
//!   and full-frame large-object protection.
//! - [`tta`]: multi-scale centered-crop & horizontal-flip Test-Time Augmentation
//!   ([`detect_image_tta`], [`OmniTtaConfig`], [`OmniTtaOutput`]) with cross-view Weighted Box
//!   Fusion.
//! - [`diverse_rollout`]: variance-reduced multi-future Rectified Flow sampling
//!   ([`DiverseNoiseStrategy`], [`sample_diverse_noise`], [`sample_diverse_futures`]) using
//!   antithetic and Gram-Schmidt orthogonalized Gaussian ensembles in a single batched pass.
//! - [`temporal_confidence`]: strictly causal host-side temporal confidence accumulation
//!   ([`TemporalConfidenceFilter`], [`TemporalConfidenceConfig`], [`ConfidenceFilterStats`],
//!   [`PredictedTrackHint`]) combining stationary-gated Bayesian log-odds, hysteresis, kinematic
//!   association, and area-gated stationary-distractor suppression.
//! - [`venue_adapt`]: unsupervised test-time venue adaptation via zero-backprop RGB photometric
//!   calibration ([`VenueColorProfile`], [`VenueColorCalibrator`]) and GroupNorm-affine entropy
//!   minimization ([`VenueAdaptConfig`], [`NormAffineSnapshot`], [`VenueAdaptReport`],
//!   [`adapt_group_norm_affine`]).

pub mod adaptive_crop;
pub mod batched;
pub mod cut_guard;
pub mod diverse_rollout;
pub(crate) mod helpers;
pub mod multimodal;
pub mod preprocess;
pub mod reflex;
pub mod rollout;
pub mod sampler;
pub mod temporal_confidence;
pub mod temporal_detect;
pub mod tiled;
pub mod tracker;
pub mod tta;
pub mod venue_adapt;

use std::collections::HashMap;
use std::hash::Hash;

use folo_core::{DType, Device, Tensor, no_grad};
use folo_data::Image;
use folo_gpu::ForwardPlans;
use folo_vision::nms::{Detection, NmsConfig};
use folo_world::{SampleConfig, WorldModel, symexp_f32};
use helpers::canonical_f32_bits;

use crate::error::{OmniError, Result, ensure_omni};
use crate::model::fast_infer::{
    GpuDetectSpec, candidate_tail_slice, checked_candidate_count, decode_cands_with_tail,
    host_tensor_to_f32_vec, slice_candidate_prefix,
};
use crate::model::{
    ActionForecastSampling, FoloOmniModel, FuturePyramid, LatentOmniModel, PreparedObjectPrior,
};

pub use adaptive_crop::{
    AdaptiveCropConfig, AdaptiveCropOutput, AdaptiveCropProposal, AdaptiveCropProposer, AdaptiveCropRunner,
    AdaptiveCropStats, CropOrigin, CropTrackHint, MAX_ADAPTIVE_CROPS, MotionDiffMode,
    merge_full_and_crop_detections,
};
pub(crate) use batched::ImaginationPrior;
pub use batched::{BatchedOmniRolloutEngine, BatchedOmniState, BatchedOmniStep, BatchedPriorMode};
pub use cut_guard::{CutEvaluation, SceneCutEvent, SceneCutGuardConfig, StreamCutGuard};
pub use diverse_rollout::{
    DiverseFutureConfig, DiverseFutureMetrics, DiverseFutureResult, DiverseNoiseStrategy,
    sample_diverse_futures, sample_diverse_noise,
};
pub use multimodal::{
    ClassHorizonConsensus, FutureBranch, FutureDecodeSource, FutureNoiseStrategy, FutureStepSample,
    HorizonConsensus, MultiFutureConfig, MultiFutureForecast, MultiFutureForecaster, OutcomeMode,
    cluster_trajectories, compute_horizon_consensus, compute_latent_spread, sample_initial_noise,
    trajectory_distance,
};
pub use preprocess::OmniResizePolicy;
pub use reflex::{OmniReflexRunner, ReflexOutput};
pub use rollout::{OmniRolloutEngine, OmniRolloutState, OmniRolloutStep};
pub use sampler::{OmniSampleOutput, sample_next_frame_omni};
pub use temporal_confidence::{
    ConfidenceFilterStats, MAX_LOG_ODDS_CLAMP, MAX_STATIONARY_WINDOW, PredictedTrackHint,
    TemporalConfidenceConfig, TemporalConfidenceFilter,
};
pub use temporal_detect::{
    AnticipatedStep, MAX_PERSISTENCE_OCCLUDED_FRAMES, MAX_PERSISTENCE_SLOTS, PersistentObjectSlot,
    TemporalDetectEngine, TemporalDetectOutput, TemporalPersistenceConfig,
};
pub use tiled::{OmniTileConfig, OmniTiledOutput, detect_image_tiled, unmap_tile_detections};
pub use tracker::{OmniTrackConfig, OmniTracker};
pub use tta::{OmniTtaConfig, OmniTtaOutput, detect_image_tta};
pub use venue_adapt::{
    NormAffineSnapshot, VenueAdaptConfig, VenueAdaptReport, VenueColorCalibrator, VenueColorProfile,
    adapt_group_norm_affine,
};

/// Forecasting mode for autonomous action-free rollouts and multi-step box anticipation.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub enum AutonomousForecastMode {
    /// Automatically select [`Self::ActionPriorGreedy`] when the model has an enabled
    /// [`crate::ActionPriorHead`], otherwise fall back to [`Self::Unconditioned`].
    #[default]
    Auto,
    /// Predict the next action greedily via [`crate::ActionPriorHead`] at every horizon step.
    ActionPriorGreedy,
    /// Sample the next action stochastically from [`crate::ActionPriorHead`] with `temperature > 0.0`.
    ActionPriorSample {
        /// Positive sampling temperature (`> 0.0`, finite).
        temperature: f32,
    },
    /// Step with the CFG null action token at every horizon step (automatically bypassing 2× CFG batching).
    Unconditioned,
}

impl AutonomousForecastMode {
    /// Resolve `self` against whether the model has an enabled [`crate::ActionPriorHead`],
    /// returning `Ok(None)` for unconditioned null-action rollouts or `Ok(Some(sampling))` for
    /// `ActionPriorHead`-driven autonomous rollouts.
    pub(crate) fn resolve(
        self,
        has_action_prior: bool,
        caller: &str,
    ) -> Result<Option<ActionForecastSampling>> {
        match self {
            Self::Auto => Ok(has_action_prior.then_some(ActionForecastSampling::Greedy)),
            Self::Unconditioned => Ok(None),
            Self::ActionPriorGreedy => {
                ensure_omni!(
                    has_action_prior,
                    "{caller}: AutonomousForecastMode::ActionPriorGreedy requires action_prior_head = true"
                );
                Ok(Some(ActionForecastSampling::Greedy))
            }
            Self::ActionPriorSample { temperature } => {
                ensure_omni!(
                    has_action_prior,
                    "{caller}: AutonomousForecastMode::ActionPriorSample requires action_prior_head = true"
                );
                let sampling = ActionForecastSampling::Sample { temperature };
                sampling.validate(caller)?;
                Ok(Some(sampling))
            }
        }
    }
}

/// Unified trait extending [`WorldModel`] with direct access to the underlying [`FoloOmniModel`],
/// implemented for both pixel-space [`FoloOmniModel`] and VAE latent-space [`LatentOmniModel`].
///
/// Allows [`OmniRolloutEngine`], [`TemporalDetectEngine`], [`BatchedOmniRolloutEngine`], and
/// [`crate::OmniPlanner`] to run identically over both pixel-space and 256×256+ latent-space
/// models with zero code duplication.
pub trait OmniModel: WorldModel {
    /// Borrow the underlying [`FoloOmniModel`] (perception encoder, neck, detect head, bridges,
    /// and dynamics core).
    fn omni_model(&self) -> &FoloOmniModel;

    /// Run single-frame detection on an RGB [`Image`] (encoding through the spatial codec when
    /// running in latent space), using inference head semantics.
    ///
    /// Note: this default implementation encodes via `encode_single_frame` and therefore requires
    /// `image` to match `self.omni_model().config().image_size`. Concrete [`FoloOmniModel`] and
    /// [`LatentOmniModel`] implementations override this method to accept any valid resolution
    /// whose latent grid is `>= 32` and divisible by `32`.
    fn detect_image(&self, image: &Image, nms: &NmsConfig, iou_alpha: f32) -> Result<Vec<Detection>> {
        if self.codec().is_pixel_identity() {
            return self.omni_model().detect_image(image, nms, iou_alpha);
        }
        helpers::check_wasm_gpu_readback(self.omni_model().device(), "OmniModel::detect_image")?;
        let _g = no_grad();
        let z = helpers::encode_single_frame(
            self,
            image,
            self.omni_model().device(),
            self.omni_model().weight_dtype(),
            "OmniModel::detect_image",
        )?;
        let (head, _, _) = self.omni_model().forward_vision_inner(&z, None, true)?;
        Ok(head.detections(nms, iou_alpha)?.pop().unwrap_or_default())
    }
}

impl OmniModel for FoloOmniModel {
    #[inline]
    fn omni_model(&self) -> &FoloOmniModel {
        self
    }

    #[inline]
    fn detect_image(&self, image: &Image, nms: &NmsConfig, iou_alpha: f32) -> Result<Vec<Detection>> {
        FoloOmniModel::detect_image(self, image, nms, iou_alpha)
    }
}

impl OmniModel for LatentOmniModel {
    #[inline]
    fn omni_model(&self) -> &FoloOmniModel {
        self.omni()
    }

    #[inline]
    fn detect_image(&self, image: &Image, nms: &NmsConfig, iou_alpha: f32) -> Result<Vec<Detection>> {
        LatentOmniModel::detect_image(self, image, nms, iou_alpha)
    }
}

#[inline]
pub(crate) fn delta_n3_or_zeros(n3: &Tensor, prev_n3: Option<&Tensor>) -> Result<Tensor> {
    match prev_n3 {
        Some(prev) => Ok(n3.sub(prev)?),
        None => Ok(Tensor::zeros_with(n3.dims(), n3.dtype(), n3.device())?),
    }
}

pub(super) type GpuCandReadback<const N: usize> = (Vec<Vec<Detection>>, [Option<Vec<f32>>; N]);

/// Download GPU sparse detection candidate tensors plus optional `f32` auxiliary tensors in ONE
/// primary `download_many` submission (and at most ONE overflow-tail `download_many` if any
/// candidate buffer exceeded `OMNI_CANDIDATE_READBACK`).
pub(super) fn download_gpu_candidates_and_f32<const N: usize>(
    gpu_ctx: &folo_gpu::GpuContext,
    cands: &[(&Tensor, &GpuDetectSpec)],
    extras: [Option<&Tensor>; N],
    nms: &NmsConfig,
    dfl_margin: u32,
    label: &str,
) -> Result<GpuCandReadback<N>> {
    let preps: Vec<_> =
        cands.iter().map(|&(t, s)| slice_candidate_prefix(t, s.num_anchors)).collect::<Result<_>>()?;
    let dl: Vec<&Tensor> = preps.iter().map(|(s, _, _)| s).chain(extras.into_iter().flatten()).collect();
    let mut host = folo_gpu::download_many(gpu_ctx, &dl)?.into_iter();
    let cand_hosts: Vec<Vec<u32>> = (0..cands.len())
        .map(|_| host.next().expect("cand host").to_vec::<u32>().map_err(OmniError::from))
        .collect::<Result<_>>()?;
    let mut extra_hosts: [Option<Vec<f32>>; N] = std::array::from_fn(|_| None);
    for (slot, opt) in extra_hosts.iter_mut().zip(extras) {
        if opt.is_some() {
            *slot = Some(host_tensor_to_f32_vec(&host.next().expect("extra host"))?);
        }
    }
    let counts: Vec<usize> = cands
        .iter()
        .enumerate()
        .map(|(i, &(_, s))| checked_candidate_count(&cand_hosts[i], s.num_anchors, label))
        .collect::<Result<_>>()?;
    let tails: Vec<Option<Tensor>> = cands
        .iter()
        .enumerate()
        .map(|(i, &(t, _))| candidate_tail_slice(t, counts[i], preps[i].1, preps[i].2))
        .collect::<Result<_>>()?;
    let tail_dl: Vec<&Tensor> = tails.iter().filter_map(Option::as_ref).collect();
    let mut th =
        if tail_dl.is_empty() { Vec::new() } else { folo_gpu::download_many(gpu_ctx, &tail_dl)? }.into_iter();
    let dets = cands
        .iter()
        .enumerate()
        .map(|(i, &(_, s))| {
            let tail_h =
                tails[i].as_ref().map(|_| th.next().expect("cand tail").to_vec::<u32>()).transpose()?;
            Ok(decode_cands_with_tail(
                &cand_hosts[i],
                tail_h.as_deref(),
                counts[i],
                preps[i].1,
                s.head_mode,
                nms,
                dfl_margin,
            ))
        })
        .collect::<Result<_>>()?;
    Ok((dets, extra_hosts))
}

/// Decode a batch of host symlog rewards (`len == k`) and 2-class done logits (`len == 2 * k`).
pub(super) fn decode_batch_rewards_and_dones(
    rew_host: Option<&[f32]>,
    done_host: Option<&[f32]>,
    k: usize,
    caller: &str,
) -> Result<OptF32Pair> {
    let rewards = rew_host
        .map(|vals| {
            ensure_omni!(vals.len() == k, "{caller}: reward_tensor len {} != expected {k}", vals.len());
            decode_symlog_rewards(vals, caller)
        })
        .transpose()?;
    let done_probs = done_host
        .map(|vals| {
            ensure_omni!(
                vals.len() == 2 * k,
                "{caller}: done_logits len {} != 2 * expected ({})",
                vals.len(),
                2 * k
            );
            vals.as_chunks::<2>()
                .0
                .iter()
                .map(|&[l0, l1]| Ok(helpers::done_and_alive_probs_f64(l0, l1, caller)?.0 as f32))
                .collect::<Result<Vec<_>>>()
        })
        .transpose()?;
    Ok((rewards, done_probs))
}

#[inline]
pub(super) fn cast_dtype(t: Tensor, dtype: DType) -> Result<Tensor> {
    if t.dtype() == dtype { Ok(t) } else { Ok(t.to_dtype(dtype)?) }
}

#[inline]
pub(super) fn cast_dtype_device(t: Tensor, dtype: DType, device: Device) -> Result<Tensor> {
    let t = cast_dtype(t, dtype)?;
    if t.device() == device { Ok(t) } else { Ok(t.to_device(device)?) }
}

#[inline]
pub(crate) fn map_future_pyramid(
    fp: &FuturePyramid,
    mut f: impl FnMut(&Tensor) -> Result<Tensor>,
) -> Result<FuturePyramid> {
    Ok(FuturePyramid { f3: f(&fp.f3)?, f4: f(&fp.f4)?, f5: f(&fp.f5)? })
}

#[inline]
pub(super) fn pack_flags(bits: &[bool]) -> u64 {
    bits.iter().enumerate().fold(0u64, |acc, (i, &b)| acc | (u64::from(b) << i))
}

#[inline]
pub(crate) fn push_opt_input<'a>(inputs: &mut Vec<&'a Tensor>, t: Option<&'a Tensor>) -> Option<usize> {
    let tensor = t?;
    let idx = inputs.len();
    inputs.push(tensor);
    Some(idx)
}

#[inline]
pub(super) fn push_future_pyramid_inputs<'a>(
    inputs: &mut Vec<&'a Tensor>,
    fp: Option<&'a FuturePyramid>,
) -> Option<[usize; 3]> {
    let p = fp?;
    let base = inputs.len();
    inputs.extend([&p.f3, &p.f4, &p.f5]);
    Some([base, base + 1, base + 2])
}

#[inline]
pub(super) fn read_future_pyramid_inputs(ins: &[&Tensor], idxs: Option<[usize; 3]>) -> Option<FuturePyramid> {
    idxs.map(|[i3, i4, i5]| FuturePyramid { f3: ins[i3].clone(), f4: ins[i4].clone(), f5: ins[i5].clone() })
}

#[inline]
pub(super) fn push_slot(out: &mut Vec<Tensor>, mask: &mut u16, bit: u16, val: Option<Tensor>) {
    if let Some(t) = val {
        out.push(t);
        *mask |= bit;
    }
}

pub(super) fn resolve_slot_mask<K: Eq + Hash>(
    recorded: Option<u16>,
    cache: &mut HashMap<K, u16>,
    key: K,
    caller: &str,
) -> Result<u16> {
    match recorded {
        Some(m) => {
            cache.insert(key, m);
            Ok(m)
        }
        None => cache.get(&key).copied().ok_or_else(|| {
            OmniError::Invalid(format!("{caller}: missing cached output slot mask for replayed plan"))
        }),
    }
}

#[inline]
pub(super) fn take_slot(mask: u16, bit: u16, it: &mut std::vec::IntoIter<Tensor>) -> Option<Tensor> {
    ((mask & bit) != 0).then(|| it.next().expect("slot"))
}

#[inline]
pub(super) fn take_future_pyramid(
    mask: u16,
    bit: u16,
    it: &mut std::vec::IntoIter<Tensor>,
) -> Option<FuturePyramid> {
    ((mask & bit) != 0).then(|| FuturePyramid {
        f3: it.next().expect("future f3"),
        f4: it.next().expect("future f4"),
        f5: it.next().expect("future f5"),
    })
}

pub(super) fn check_tensor_spec(
    t: &Tensor,
    exp_dims: &[usize],
    device: Device,
    dtype: DType,
    label: impl std::fmt::Display,
) -> Result<()> {
    ensure_omni!(
        t.dims() == exp_dims && t.device() == device && t.dtype() == dtype,
        "{label} ({:?}, {:?}, {}), expected ({exp_dims:?}, {device:?}, {dtype})",
        t.dims(),
        t.device(),
        t.dtype()
    );
    Ok(())
}

/// Validate that `context` has 4-D NCHW shape `[expected_b, expected_c, H, W]` with `H, W >= min_div`
/// divisible by `min_div` (`8` for `pixel_perception` latent dynamics, `32` otherwise), returning `(H, W)`.
pub(super) fn validate_context_shape(
    context: &Tensor,
    expected_b: usize,
    expected_c: usize,
    min_div: usize,
    caller: &str,
) -> Result<(usize, usize)> {
    let (cb, c, h, w) =
        expect_dims!(context, dims4, "{caller}: expected [{expected_b}, {expected_c}, H, W]")?;
    ensure_omni!(
        cb == expected_b
            && c == expected_c
            && h >= min_div
            && w >= min_div
            && h.is_multiple_of(min_div)
            && w.is_multiple_of(min_div),
        "{caller}: invalid context shape [{cb}, {c}, {h}, {w}] (expected [{expected_b}, {expected_c}, H>={min_div} (%{min_div}), W>={min_div} (%{min_div})])"
    );
    Ok((h, w))
}

/// Validate `context`, `action_history`, optional `memory`, and optional `last_future` against
/// `model`, `batch_size`, `device`, and `dtype`, returning `(H, W)`.
#[allow(clippy::too_many_arguments)]
pub(super) fn validate_state_common<M: OmniModel>(
    model: &M,
    context: &Tensor,
    action_history: &Tensor,
    memory: &Option<Tensor>,
    last_future: &Option<FuturePyramid>,
    batch_size: usize,
    device: Device,
    dtype: DType,
    caller: &str,
) -> Result<(usize, usize)> {
    let cfg = model.config();
    let expected_c = model.codec().latent_channels() * cfg.context_len;
    let min_div = if model.omni_model().config().pixel_perception { 8 } else { 32 };
    let (h, w) = validate_context_shape(context, batch_size, expected_c, min_div, caller)?;
    ensure_omni!(
        context.device() == device && context.dtype() == dtype,
        "{caller}: state ({:?}, {}) != engine ({device:?}, {dtype})",
        context.device(),
        context.dtype()
    );
    helpers::validate_action_history(
        action_history,
        &cfg.action,
        batch_size,
        cfg.context_len,
        device,
        dtype,
        caller,
    )?;
    helpers::validate_memory(model, memory, batch_size, [h, w], device, dtype, caller)?;
    helpers::validate_future_pyramid(
        model.omni_model(),
        last_future,
        batch_size,
        [h, w],
        device,
        dtype,
        caller,
    )?;
    Ok((h, w))
}

pub(super) type OptF32Pair = (Option<Vec<f32>>, Option<Vec<f32>>);

/// Download up to two optional tensors as `Vec<f32>`, batching both into ONE `folo_gpu::download_many`
/// call when both reside on the same GPU device.
pub(super) fn download_pair_f32(a: Option<&Tensor>, b: Option<&Tensor>) -> Result<OptF32Pair> {
    if let (Some(ta), Some(tb)) = (a, b)
        && !ta.device().is_cpu()
        && ta.device() == tb.device()
        && let Some(ctx) = folo_gpu::context_for(ta.device())
    {
        let mut host = folo_gpu::download_many(&ctx, &[ta, tb])?;
        let vb = host_tensor_to_f32_vec(&host.pop().expect("second"))?;
        let va = host_tensor_to_f32_vec(&host.pop().expect("first"))?;
        return Ok((Some(va), Some(vb)));
    }
    let va = a.map(|t| host_tensor_to_f32_vec(&t.to_device(Device::Cpu)?)).transpose()?;
    let vb = b.map(|t| host_tensor_to_f32_vec(&t.to_device(Device::Cpu)?)).transpose()?;
    Ok((va, vb))
}

/// Download and decode scalar `(reward, done_prob)` in one GPU→CPU transfer when both are present.
pub(super) fn download_reward_and_done_scalar(
    reward_t: Option<&Tensor>,
    done_t: Option<&Tensor>,
    caller: &str,
) -> Result<(Option<f32>, Option<f32>)> {
    for t in [reward_t, done_t].into_iter().flatten() {
        helpers::check_wasm_gpu_readback(t.device(), caller)?;
    }
    let (rv, dv) = download_pair_f32(reward_t, done_t)?;
    let reward = rv
        .map(|v| -> Result<f32> {
            ensure_omni!(v.len() == 1, "{caller}: reward expected 1 value, got {}", v.len());
            decode_symlog_reward(v[0], caller, 0)
        })
        .transpose()?;
    let done_prob = dv
        .map(|v| -> Result<f32> {
            ensure_omni!(v.len() == 2, "{caller}: done_logits expected 2 values, got {}", v.len());
            helpers::done_prob_from_logits(v[0], v[1])
        })
        .transpose()?;
    Ok((reward, done_prob))
}

fn decode_symlog_reward(raw: f32, caller: &str, branch: usize) -> Result<f32> {
    ensure_omni!(raw.is_finite(), "{caller}: branch {branch} contains non-finite symlog reward ({raw})");
    let decoded = symexp_f32(raw);
    ensure_omni!(decoded.is_finite(), "{caller}: branch {branch} symexp({raw}) overflowed");
    Ok(decoded)
}

/// Decode a batch of symlog rewards with finiteness + overflow checks.
pub(crate) fn decode_symlog_rewards(vals: &[f32], caller: &str) -> Result<Vec<f32>> {
    let mut out = Vec::with_capacity(vals.len());
    for (branch, &raw) in vals.iter().enumerate() {
        out.push(decode_symlog_reward(raw, caller, branch)?);
    }
    Ok(out)
}

/// Check optional recurrent memory output against `has_memory`, cast to `dtype`, and optionally
/// materialize a tight dense copy.
pub(super) fn validate_memory_out(
    has_memory: bool,
    mem_out: Option<Tensor>,
    dtype: DType,
    tight: bool,
    err_msg: &str,
) -> Result<Option<Tensor>> {
    match (has_memory, mem_out) {
        (true, Some(m)) => {
            let m = cast_dtype(m, dtype)?;
            Ok(Some(if tight { helpers::ensure_tight_dense(&m)? } else { m }))
        }
        (true, None) => Err(OmniError::Invalid(err_msg.into())),
        (false, _) => Ok(None),
    }
}

// Perception runs inside the single-stream plan. In a batch it already ran in a
// separate plan, even when the model has no object prior.
#[derive(Clone, Copy)]
enum RolloutSource<'a> {
    Single { prev_n3: Option<&'a Tensor> },
    Batch { prior: Option<&'a PreparedObjectPrior>, tile_noise: bool, decode_frames: bool, emit_future: bool },
}

type RolloutMasks = HashMap<([u64; 17], usize, usize, usize), u16>;

struct RolloutPlan<'a, M> {
    model: &'a M,
    cfg: &'a SampleConfig,
    allow_cfg: bool,
    source: RolloutSource<'a>,
    context: &'a Tensor,
    history: Option<&'a Tensor>,
    memory: Option<&'a Tensor>,
    expected_memory: Option<[usize; 4]>,
    device: Device,
    dtype: DType,
}

struct RolloutOutputs {
    frames: Option<Tensor>,
    context: Tensor,
    raw_latents: Tensor,
    reward: Option<Tensor>,
    done_logits: Option<Tensor>,
    history: Option<Tensor>,
    memory: Option<Tensor>,
    future: Option<FuturePyramid>,
    prev_n3: Option<Tensor>,
}

impl<M: OmniModel> RolloutPlan<'_, M> {
    // The first 13 words encode the shared ODE and state layout. The single-stream
    // signature uses only three more words. Its last word is padding in the mask cache.
    fn key(&self, context_len: usize, has_reward_done: bool) -> [u64; 17] {
        let Self { cfg, allow_cfg, history, memory, .. } = *self;
        let suffix = match self.source {
            RolloutSource::Single { prev_n3 } => [1, u64::from(prev_n3.is_some()), u64::from(!allow_cfg), 0],
            RolloutSource::Batch { prior, tile_noise, decode_frames, emit_future } => [
                u64::from(decode_frames),
                u64::from(tile_noise),
                u64::from(emit_future),
                u64::from(prior.is_some()) | (u64::from(prior.is_some_and(|p| p.grounding.is_some())) << 1),
            ],
        };
        let (sched_tag, sched_param_bits) = cfg.schedule.plan_key_parts();
        [
            cfg.solver.plan_tag(),
            cfg.num_steps as u64,
            canonical_f32_bits(if allow_cfg { cfg.cfg_scale } else { 1.0 }) as u64,
            canonical_f32_bits(cfg.context_noise_level) as u64,
            u64::from(cfg.clamp_output)
                | (u64::from(cfg.color_feedback) << 1)
                | (u64::from(cfg.motion_feedback) << 2),
            sched_tag,
            sched_param_bits,
            canonical_f32_bits(if allow_cfg { cfg.cfg_rescale } else { 0.0 }) as u64,
            u64::from(cfg.deterministic_init)
                | (u64::from(cfg.antithetic_mean) << 1)
                | (u64::from(crate::model::fused_omni_ops_enabled()) << 2),
            context_len as u64,
            u64::from(has_reward_done),
            u64::from(history.is_some()),
            u64::from(memory.is_some()),
            suffix[0],
            suffix[1],
            suffix[2],
            suffix[3],
        ]
    }

    fn run(
        self,
        plans: &ForwardPlans,
        masks: &mut RolloutMasks,
        externals: &[Tensor],
        z0: &Tensor,
        action: &Tensor,
    ) -> Result<RolloutOutputs> {
        let Self { model, cfg, context, history, memory, source, .. } = self;
        let (batch, _, h, w) = context.dims4()?;
        let model_cfg = model.config();
        let context_len = model_cfg.context_len;
        let pixel = model.codec().is_pixel_identity();
        let key = self.key(context_len, model_cfg.predict_reward_done);
        // Keep the two GPU signatures and their dynamic input ordering unchanged.
        let mut inputs = Vec::with_capacity(match source {
            RolloutSource::Single { .. } => 6,
            RolloutSource::Batch { .. } => 8,
        });
        inputs.extend([context, z0, action]);
        let hist_idx = push_opt_input(&mut inputs, history);
        let mem_idx = push_opt_input(&mut inputs, memory);
        let extra_start = inputs.len();
        let (caller, step, key_len, decode_frames) = match source {
            RolloutSource::Single { prev_n3 } => {
                push_opt_input(&mut inputs, prev_n3);
                ("OmniRolloutEngine", "OmniRolloutEngine::step", 16, true)
            }
            RolloutSource::Batch { prior, decode_frames, .. } => {
                if let Some(p) = prior {
                    inputs.extend([&p.spatial, &p.cond]);
                    push_opt_input(&mut inputs, p.grounding.as_ref());
                }
                ("BatchedOmniRolloutEngine", "BatchedOmniRolloutEngine::step_batch", 17, decode_frames)
            }
        };

        const RGB: u16 = 1 << 0;
        const CONTEXT: u16 = 1 << 1;
        const RAW: u16 = 1 << 2;
        const REWARD: u16 = 1 << 3;
        const DONE: u16 = 1 << 4;
        const HISTORY: u16 = 1 << 5;
        const MEMORY: u16 = 1 << 6;
        const FUTURE: u16 = 1 << 7;
        const PREV_N3: u16 = 1 << 8;
        let mut recorded = None;
        let list_ext = |f: &mut dyn FnMut(&Tensor)| externals.iter().for_each(f);
        let outputs = plans.run_many::<OmniError>(&key[..key_len], &inputs, &list_ext, |ins| {
            let tiled = matches!(source, RolloutSource::Batch { tile_noise: true, .. })
                .then(|| helpers::tile_batch(ins[1], batch))
                .transpose()?;
            let noise = tiled.as_ref().unwrap_or(ins[1]);
            let full_action = match hist_idx {
                Some(i) => Tensor::cat(&[ins[i].narrow(1, 1, context_len - 1)?, ins[2].clone()], 1)?,
                None => ins[2].clone(),
            };
            let mem = mem_idx.map(|i| ins[i]);
            let (sampled, next_prev_n3) =
                self.sample(ins[0], &full_action, noise, mem, &ins[extra_start..])?;

            // A recorded plan must not return the same buffer in two slots. Reconstruct
            // aliases below for both eager execution and GPU replay.
            let mut mask = 0;
            let mut out = Vec::with_capacity(11);
            if decode_frames {
                out.push(if pixel {
                    sampled.frame.clone()
                } else {
                    model.codec().decode_neg_one(&sampled.frame)?
                });
                mask |= RGB;
            }
            if context_len > 1 {
                let c = model.codec().latent_channels();
                let tail = ins[0].narrow(1, c, c * (context_len - 1))?;
                out.push(Tensor::cat(&[tail, sampled.frame], 1)?);
                mask |= CONTEXT;
            } else if !(decode_frames && pixel) {
                out.push(sampled.frame);
                mask |= CONTEXT;
            }
            // Unclamped pixels can reuse RGB. For a one-frame window the next
            // context also contains the complete latent, including in latent-only mode.
            let frame_emitted = (pixel && decode_frames) || context_len == 1;
            if (pixel && cfg.clamp_output) || !frame_emitted {
                out.push(sampled.raw_frame);
                mask |= RAW;
            }
            for (bit, value) in [
                (REWARD, sampled.reward),
                (DONE, sampled.done_logits),
                (HISTORY, history.is_some().then_some(full_action)),
                (MEMORY, self.checked_memory(sampled.memory, step)?),
            ] {
                push_slot(&mut out, &mut mask, bit, value);
            }
            if let Some(fp) = sampled.future_pyramid {
                out.extend([fp.f3, fp.f4, fp.f5]);
                mask |= FUTURE;
            }
            push_slot(&mut out, &mut mask, PREV_N3, next_prev_n3);
            recorded = Some(mask);
            Ok(out)
        })?;
        let mask = resolve_slot_mask(recorded, masks, (key, batch, h, w), caller)?;
        let mut iter = outputs.into_iter();
        let frames = take_slot(mask, RGB, &mut iter);
        let context = take_slot(mask, CONTEXT, &mut iter).unwrap_or_else(|| {
            frames.as_ref().expect("frames output when next_context aliases frames").clone()
        });
        let raw_latents = take_slot(mask, RAW, &mut iter).unwrap_or_else(|| {
            if decode_frames && pixel {
                frames.as_ref().expect("frames output when raw_latents aliases frames").clone()
            } else {
                context.clone()
            }
        });
        Ok(RolloutOutputs {
            frames,
            context,
            raw_latents,
            reward: take_slot(mask, REWARD, &mut iter),
            done_logits: take_slot(mask, DONE, &mut iter),
            history: take_slot(mask, HISTORY, &mut iter),
            memory: take_slot(mask, MEMORY, &mut iter),
            future: take_future_pyramid(mask, FUTURE, &mut iter),
            prev_n3: take_slot(mask, PREV_N3, &mut iter),
        })
    }

    // All dynamic tensors must come from the recorder's input slice, including the
    // optional P3 feature or the spatial, conditioning and grounding prior tensors.
    fn sample(
        &self,
        context: &Tensor,
        action: &Tensor,
        noise: &Tensor,
        memory: Option<&Tensor>,
        extra: &[&Tensor],
    ) -> Result<(OmniSampleOutput, Option<Tensor>)> {
        let Self { model, cfg, allow_cfg, .. } = *self;
        match self.source {
            RolloutSource::Single { .. } => sampler::sample_next_frame_omni_cached_cfg(
                model,
                context,
                action,
                noise,
                memory,
                None,
                extra.first().copied(),
                cfg,
                true,
                false,
                allow_cfg,
            ),
            RolloutSource::Batch { emit_future, .. } => {
                let prior = extra.first().map(|spatial| PreparedObjectPrior {
                    spatial: (*spatial).clone(),
                    cond: extra[1].clone(),
                    grounding: extra.get(2).copied().cloned(),
                });
                let sampled = sampler::sample_next_frame_omni_prepared_opts(
                    model,
                    context,
                    action,
                    noise,
                    memory,
                    prior.as_ref(),
                    cfg,
                    emit_future,
                    true,
                    allow_cfg,
                )?;
                Ok((sampled, None))
            }
        }
    }

    fn checked_memory(&self, memory: Option<Tensor>, caller: &str) -> Result<Option<Tensor>> {
        match (self.expected_memory, memory) {
            (Some(shape), Some(t)) => {
                ensure_omni!(
                    t.dims() == shape && t.device() == self.device,
                    "{caller}: model returned memory ({:?}, {:?}), expected ({shape:?}, {:?})",
                    t.dims(),
                    t.device(),
                    self.device
                );
                Ok(Some(cast_dtype(t, helpers::memory_dtype(self.model, self.dtype))?))
            }
            (Some(shape), None) => Err(OmniError::Invalid(format!(
                "{caller}: stateful model omitted memory_out (expected {shape:?})"
            ))),
            (None, Some(t)) => Err(OmniError::Invalid(format!(
                "{caller}: stateless model unexpectedly returned memory_out {:?}",
                t.dims()
            ))),
            (None, None) => Ok(None),
        }
    }
}

pub(crate) fn to_cpu_f32_vec(t: &Tensor) -> Result<Vec<f32>> {
    let cpu = if t.device().is_cpu() { t.clone() } else { t.to_device(Device::Cpu)? };
    host_tensor_to_f32_vec(&cpu)
}

pub(crate) fn upload_or_encode_frame_gpu<M: OmniModel>(
    model: &M,
    frame: &Image,
    use_rgb: bool,
    device: Device,
    dtype: DType,
    caller: &str,
) -> Result<Option<Tensor>> {
    if use_rgb {
        crate::model::fast_infer::upload_rgb8_image_gpu(frame, device)
    } else {
        helpers::encode_single_frame(model, frame, device, dtype, caller).map(Some)
    }
}

/// Generate shared NMS, resize-policy, reliability-policy, tracker, and scene-cut-guard accessors
/// for streaming detection runners ([`OmniReflexRunner`] and [`TemporalDetectEngine`]).
macro_rules! stream_runner_common_methods {
    () => {
        /// Enable world-prior-guided multi-object tracking ([`OmniTracker`]) on host-decoded detections.
        pub fn with_tracker(mut self, cfg: OmniTrackConfig) -> Result<Self> {
            self.tracker = Some(OmniTracker::new(cfg)?);
            Ok(self)
        }

        /// Enable, reconfigure, or disable (`None`) the attached [`OmniTracker`].
        pub fn set_tracker(&mut self, cfg: Option<OmniTrackConfig>) -> Result<()> {
            self.tracker = cfg.map(OmniTracker::new).transpose()?;
            Ok(())
        }

        $crate::error::pub_accessors! {
            /// Borrow the attached [`OmniTracker`], if tracking is enabled.
            opt_ref tracker => tracker : OmniTracker;
            /// Active NMS post-processing config.
            ref nms_config => nms : NmsConfig;
            /// Update the active NMS post-processing config.
            set set_nms_config => nms : NmsConfig;
            /// Active incoming-frame resize policy (default [`OmniResizePolicy::Strict`]).
            copy resize_policy => resize_policy : OmniResizePolicy;
            /// Update the incoming-frame resize policy for arbitrary-resolution video streams.
            set set_resize_policy => resize_policy : OmniResizePolicy;
            /// Active predictive fusion reliability gating policy.
            ref reliability_policy => reliability_policy : FusionReliabilityPolicy;
            /// Toggle World → Vision [`crate::PredictiveFusionGate`] blending.
            set set_use_predictive_fusion => use_predictive_fusion : bool;
            /// Active [`SceneCutGuardConfig`].
            call scene_cut_guard_config => cut_guard.config() -> &SceneCutGuardConfig;
            /// Scene-cut event triggered on the most recent committed step, if any.
            call last_scene_cut => cut_guard.last_cut() -> Option<SceneCutEvent>;
            /// Total automatic scene-cut resets triggered since creation or the last manual [`Self::reset`].
            call scene_cut_count => cut_guard.cut_count() -> usize;
        }
        $crate::error::builder_setters! {
            /// Builder-style setter for the incoming-frame resize policy.
            with_resize_policy(resize_policy: OmniResizePolicy);
            /// Builder-style setter for the predictive fusion reliability gating policy.
            with_reliability_policy(reliability_policy: FusionReliabilityPolicy);
        }

        /// Update and validate the active predictive fusion reliability gating policy.
        pub fn set_reliability_policy(&mut self, policy: FusionReliabilityPolicy) -> Result<()> {
            policy.validate()?;
            self.reliability_policy = policy;
            Ok(())
        }

        /// Builder-style setter validating and enabling/configuring the opt-in streaming scene-cut guard.
        pub fn with_scene_cut_guard(mut self, cfg: SceneCutGuardConfig) -> Result<Self> {
            self.set_scene_cut_guard(cfg)?;
            Ok(self)
        }

        /// Validate and update the active [`SceneCutGuardConfig`].
        pub fn set_scene_cut_guard(&mut self, cfg: SceneCutGuardConfig) -> Result<()> {
            self.cut_guard.set_config(cfg)
        }
    };
}

/// Generate shared accessors for autoregressive rollout engines
/// ([`OmniRolloutEngine`] and [`BatchedOmniRolloutEngine`]).
macro_rules! rollout_engine_common_methods {
    ($state:ty) => {
        $crate::error::pub_accessors! {
            /// Borrow the underlying [`OmniModel`].
            ref model => model : M;
            /// Borrow the underlying [`FoloOmniModel`].
            call omni_model => model.omni_model() -> &FoloOmniModel;
            /// Execution device of the model and state tensors.
            copy device => device : Device;
            /// Weight / activation dtype of the model and state tensors.
            copy dtype => dtype : DType;
            /// Active ODE sampling configuration.
            ref sample_config => sample_cfg : SampleConfig;
            /// Current rollout state.
            ref state => state : $state;
            /// Snapshot the current state in O(1) for counterfactual branching.
            call fork_state => state.clone() -> $state;
            /// Number of GPU rollout steps answered from a cached [`ForwardPlans`] command list.
            call plan_replays => plans.replays() -> u64;
            /// Reason the last GPU plan recording was declined, if any.
            call plan_refusal => plans.refusal() -> Option<String>;
        }

        /// Update the active ODE sampling configuration.
        pub fn set_sample_config(&mut self, cfg: SampleConfig) -> Result<()> {
            cfg.validate_for_codec(self.model.codec())?;
            self.sample_cfg = cfg;
            Ok(())
        }
    };
}
pub(super) use {rollout_engine_common_methods, stream_runner_common_methods};
