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
use folo_vision::nms::{Detection, NmsConfig};
use folo_world::{WorldModel, symexp_f32};

use crate::error::{OmniError, Result, ensure_omni};
use crate::model::fast_infer::host_tensor_to_f32_vec;
use crate::model::{ActionForecastSampling, FoloOmniModel, FuturePyramid, LatentOmniModel};

pub use adaptive_crop::{
    AdaptiveCropConfig, AdaptiveCropOutput, AdaptiveCropProposal, AdaptiveCropProposer, AdaptiveCropRunner,
    AdaptiveCropStats, CropOrigin, CropTrackHint, MAX_ADAPTIVE_CROPS, MotionDiffMode,
    merge_full_and_crop_detections,
};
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
pub(super) fn push_opt_input<'a>(inputs: &mut Vec<&'a Tensor>, t: Option<&'a Tensor>) -> Option<usize> {
    let tensor = t?;
    let idx = inputs.len();
    inputs.push(tensor);
    Some(idx)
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
    let (cb, c, h, w) = context.dims4().map_err(|_| {
        OmniError::Invalid(format!(
            "{caller}: expected [{expected_b}, {expected_c}, H, W], got {:?}",
            context.dims()
        ))
    })?;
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
    if let Some(t) = reward_t {
        helpers::check_wasm_gpu_readback(t.device(), caller)?;
    }
    if let Some(t) = done_t {
        helpers::check_wasm_gpu_readback(t.device(), caller)?;
    }
    let (rv, dv) = download_pair_f32(reward_t, done_t)?;
    let reward = match rv {
        Some(v) => {
            ensure_omni!(v.len() == 1, "{caller}: reward expected 1 value, got {}", v.len());
            let raw = v[0];
            ensure_omni!(raw.is_finite(), "{caller}: non-finite symlog reward ({raw})");
            let decoded = symexp_f32(raw);
            ensure_omni!(decoded.is_finite(), "{caller}: symexp({raw}) reward overflowed");
            Some(decoded)
        }
        None => None,
    };
    let done_prob = match dv {
        Some(v) => {
            ensure_omni!(v.len() == 2, "{caller}: done_logits expected 2 values, got {}", v.len());
            Some(helpers::done_prob_from_logits(v[0], v[1])?)
        }
        None => None,
    };
    Ok((reward, done_prob))
}

/// Decode a batch of symlog rewards with finiteness + overflow checks.
pub(crate) fn decode_symlog_rewards(vals: &[f32], caller: &str) -> Result<Vec<f32>> {
    let mut out = Vec::with_capacity(vals.len());
    for (branch, &raw) in vals.iter().enumerate() {
        ensure_omni!(raw.is_finite(), "{caller}: branch {branch} contains non-finite symlog reward ({raw})");
        let decoded = symexp_f32(raw);
        ensure_omni!(decoded.is_finite(), "{caller}: branch {branch} symexp({raw}) overflowed");
        out.push(decoded);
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
