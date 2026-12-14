//! Real-time streaming temporal object detector ([`TemporalDetectEngine`]) augmented by
//! world-model physics priors ([`FuturePyramid`] + [`crate::PredictiveFusionGate`]) and
//! multi-step future box anticipation ([`TemporalDetectEngine::anticipate`]).

mod gpu_plan;
mod persistence;

pub use persistence::{
    MAX_PERSISTENCE_OCCLUDED_FRAMES, MAX_PERSISTENCE_SLOTS, PersistentObjectSlot, TemporalPersistenceConfig,
};

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad, with_autocast};
use folo_data::world::Action;
use folo_data::{Image, Letterbox};
use folo_gpu::ForwardPlans;
use folo_vision::model::HeadMode;
use folo_vision::nms::{Detection, NmsConfig};
use folo_world::{OdeSolver, SampleConfig, image_to_neg_one_tensor};

use crate::error::{Result, builder_setters, check_prob_f32, ensure_omni};
use crate::model::{
    FoloOmniModel, FuturePyramid, OmniNeckFeatures, OmniPerceptionContext, PreparedObjectPrior,
};

use super::helpers::{
    PreparedPriorTag, PrevN3Tag, check_wasm_gpu_readback, encode_single_frame, ensure_tight_dense,
    extract_perception_context_for_model, frame_for_perception, future_pyramid_pixel_hw,
    make_prepared_prior_tag, memory_dtype,
};
use super::preprocess::{OmniResizePolicy, prepare_frame_for_policy, unmap_detections};
use super::rollout::{OmniRolloutEngine, OmniRolloutState};
use super::sampler::sample_next_frame_omni_prepared_opts;
use super::{
    AutonomousForecastMode, OmniModel, cast_dtype, download_reward_and_done_scalar, validate_memory_out,
};

/// Whether the 1-step velocity-skipping prior shortcut (`predict_prior_and_reward_only`) matches
/// [`sample_next_frame_omni_prepared`] bit-for-bit.
#[inline]
pub(super) fn can_use_one_step_prior_shortcut(cfg: &SampleConfig) -> bool {
    cfg.num_steps == 1 && !cfg.uses_cfg() && matches!(cfg.solver, OdeSolver::Euler | OdeSolver::Heun)
}

pub(super) fn encode_neck_and_scene(
    omni: &FoloOmniModel,
    frame_latent: &Tensor,
) -> Result<(OmniNeckFeatures, Tensor)> {
    let pyr = omni.encoder.forward_neck_inputs(frame_latent)?;
    let neck_raw = omni.neck.forward_from_inputs(&pyr)?;
    let scene_vec = pyr.scene_vec;
    drop((pyr.s2, pyr.p3, pyr.p4, pyr.p5));
    Ok((neck_raw, scene_vec))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn build_prepared_prior_from_neck(
    omni: &FoloOmniModel,
    neck_raw: &OmniNeckFeatures,
    cls_maps_det: [Tensor; 3],
    scene_vec: Tensor,
    reuse_det_cls: bool,
    prev_n3: Option<&Tensor>,
    want_grounding: bool,
) -> Result<Option<PreparedObjectPrior>> {
    if omni.object_prior.is_none() {
        return Ok(None);
    }
    let [cls3, cls4, cls5] =
        if reuse_det_cls { cls_maps_det } else { omni.detect_head.forward_cls_maps_only(neck_raw)? };
    let delta_n3 = match prev_n3 {
        Some(prev) => neck_raw.n3.sub(prev)?,
        None => Tensor::zeros_with(neck_raw.n3.dims(), neck_raw.n3.dtype(), neck_raw.n3.device())?,
    };
    let ctx = OmniPerceptionContext {
        n3: neck_raw.n3.clone(),
        n4: neck_raw.n4.clone(),
        n5: neck_raw.n5.clone(),
        s3: cls3.sigmoid()?,
        s4: cls4.sigmoid()?,
        s5: cls5.sigmoid()?,
        delta_n3,
        scene_vec,
    };
    omni.prepare_object_prior(&ctx, want_grounding)
}

pub(super) type PriorEvalTuple = (Option<FuturePyramid>, Option<Tensor>, Option<Tensor>, Option<Tensor>);

#[allow(clippy::too_many_arguments)]
pub(super) fn eval_prior_step<M: OmniModel>(
    model: &M,
    context: &Tensor,
    full_action: &Tensor,
    z0: &Tensor,
    memory: Option<&Tensor>,
    prepared_prior: Option<&PreparedObjectPrior>,
    cfg: &SampleConfig,
    compute_rd: bool,
    dtype: DType,
    device: Device,
) -> Result<PriorEvalTuple> {
    if can_use_one_step_prior_shortcut(cfg) {
        let t0 = Tensor::zeros_with([1], dtype, device)?;
        let tau_v = if cfg.context_noise_level == 0.0 { 0.0 } else { cfg.context_noise_level };
        let tau = Tensor::full_with([1], tau_v as f64, dtype, device)?;
        let po = model.omni_model().predict_prior_and_reward_only(
            z0,
            context,
            &t0,
            &tau,
            full_action,
            memory,
            prepared_prior,
            compute_rd,
        )?;
        Ok((Some(po.future_pyramid), po.memory_out, po.reward, po.done_logits))
    } else {
        let sampled = sample_next_frame_omni_prepared_opts(
            model,
            context,
            full_action,
            z0,
            memory,
            prepared_prior,
            cfg,
            true,
            compute_rd,
            true,
        )?;
        Ok((sampled.future_pyramid, sampled.memory, sampled.reward, sampled.done_logits))
    }
}

fn validate_iou_alpha(iou_alpha: f32, caller: &str) -> Result<()> {
    check_prob_f32(caller, "iou_alpha", iou_alpha)
}

/// Output of one streaming frame processed by [`TemporalDetectEngine::reset`] or
/// [`TemporalDetectEngine::detect_next`].
#[derive(Debug, Clone)]
pub struct TemporalDetectOutput {
    /// 0-based frame index (`0` on `reset`, incremented by `1` on every `detect_next`).
    pub frame_index: u64,
    /// Current-frame object detections (using eval/inference head semantics and fused with
    /// [`crate::PredictiveFusionGate`] when enabled and a prior is available).
    pub detections: Vec<Detection>,
    /// Anticipated next-frame (`t + 1`) object detections decoded directly from the world model's
    /// [`FuturePyramid`] with zero pixel re-encoding (empty when `emit_anticipated` is `false`).
    pub anticipated_detections: Vec<Detection>,
    /// Predicted scalar reward for the next transition (if reward/done head and `emit_anticipated`
    /// are enabled).
    pub reward: Option<f32>,
    /// Predicted termination probability `P(terminated)` in `[0.0, 1.0]` (if enabled).
    pub done_prob: Option<f32>,
    /// `true` iff [`crate::PredictiveFusionGate`] fused a world-model prior into `detections`.
    pub used_prior: bool,
    /// Persistent object slots tracked across visible and occluded frames (empty when temporal
    /// persistence is disabled via [`TemporalDetectEngine::with_persistence`]).
    pub persistent_objects: Vec<PersistentObjectSlot>,
}

/// One horizon step returned by [`TemporalDetectEngine::anticipate`].
#[derive(Debug, Clone)]
pub struct AnticipatedStep {
    /// 1-based future horizon offset (`1..=actions.len()`).
    pub horizon: usize,
    /// Anticipated object detections at this horizon decoded directly from [`FuturePyramid`].
    pub detections: Vec<Detection>,
    /// Predicted scalar reward at this horizon (if enabled).
    pub reward: Option<f32>,
    /// Predicted termination probability `P(terminated)` in `[0.0, 1.0]` at this horizon (if enabled).
    pub done_prob: Option<f32>,
}

#[derive(Default)]
pub(super) struct PriorStepOut {
    pub future_pyramid: Option<FuturePyramid>,
    pub next_memory: Option<Tensor>,
    pub anticipated_detections: Vec<Detection>,
    pub reward: Option<f32>,
    pub done_prob: Option<f32>,
}

/// O(1) internal snapshot of [`TemporalDetectEngine`]'s live streaming state used by
/// [`crate::train::evaluate_occlusion_persistence`] to probe reappearance frames without mutating
/// the ongoing occlusion stream.
#[cfg(not(target_arch = "wasm32"))]
#[derive(Clone)]
pub(crate) struct TemporalDetectSnapshot {
    rollout_state: OmniRolloutState,
    pending_prior: Option<FuturePyramid>,
    pending_null_memory: Option<Tensor>,
    prev_n3: Option<Tensor>,
    prev_n3_tag: Option<PrevN3Tag>,
    prev_prepared_prior: Option<PreparedObjectPrior>,
    prev_prepared_prior_tag: Option<PreparedPriorTag>,
    initialized: bool,
    frame_index: u64,
}

/// Real-time streaming object detector augmented by world-model physics priors and multi-step
/// future box anticipation over any [`OmniModel`].
pub struct TemporalDetectEngine<M: OmniModel> {
    pub(super) rollout: OmniRolloutEngine<M>,
    pub(super) nms: NmsConfig,
    pub(super) iou_alpha: f32,
    pub(super) use_predictive_fusion: bool,
    pub(super) emit_anticipated: bool,
    pub(super) emit_reward_done: bool,
    pub(super) resize_policy: OmniResizePolicy,
    pub(super) last_letterbox: Option<Letterbox>,
    pub(super) detect_plans: ForwardPlans,
    pub(super) plans_enabled: AtomicBool,
    pub(super) slot_masks: HashMap<(gpu_plan::TemporalPlanKey, usize, usize), u16>,
    pub(super) pending_prior: Option<FuturePyramid>,
    pub(super) pending_null_memory: Option<Tensor>,
    pub(super) prev_n3: Option<Tensor>,
    pub(super) prev_n3_tag: Option<PrevN3Tag>,
    pub(super) prev_prepared_prior: Option<PreparedObjectPrior>,
    pub(super) prev_prepared_prior_tag: Option<PreparedPriorTag>,
    persistence: Option<persistence::PersistentSlotBank>,
    pub(super) initialized: bool,
    pub(super) frame_index: u64,
}

impl<M: OmniModel> TemporalDetectEngine<M> {
    /// Default fast deterministic prior sampling config (1-step Euler, `deterministic_init = true`).
    pub fn default_sample_config() -> SampleConfig {
        SampleConfig::new(OdeSolver::Euler, 1).with_deterministic_init(true)
    }

    /// Create a [`TemporalDetectEngine`] with the default fast 1-step deterministic [`SampleConfig`].
    pub fn new(model: M, nms: NmsConfig, iou_alpha: f32) -> Result<Self> {
        Self::with_sample_config(model, Self::default_sample_config(), nms, iou_alpha)
    }

    /// Create a [`TemporalDetectEngine`] with an explicit [`SampleConfig`].
    pub fn with_sample_config(
        model: M,
        sample_cfg: SampleConfig,
        nms: NmsConfig,
        iou_alpha: f32,
    ) -> Result<Self> {
        validate_iou_alpha(iou_alpha, "TemporalDetectEngine")?;
        let rollout = OmniRolloutEngine::new(model, sample_cfg, 0)?;
        Ok(Self {
            rollout,
            nms,
            iou_alpha,
            use_predictive_fusion: true,
            emit_anticipated: true,
            emit_reward_done: true,
            resize_policy: OmniResizePolicy::Strict,
            last_letterbox: None,
            detect_plans: ForwardPlans::new(),
            plans_enabled: AtomicBool::new(true),
            slot_masks: HashMap::new(),
            pending_prior: None,
            pending_null_memory: None,
            prev_n3: None,
            prev_n3_tag: None,
            prev_prepared_prior: None,
            prev_prepared_prior_tag: None,
            persistence: None,
            initialized: false,
            frame_index: 0,
        })
    }

    /// Borrow the underlying [`OmniModel`].
    pub fn model(&self) -> &M {
        self.rollout.model()
    }

    /// Borrow the underlying [`OmniRolloutEngine`].
    pub fn rollout_engine(&self) -> &OmniRolloutEngine<M> {
        &self.rollout
    }

    /// Current live rollout state.
    pub fn rollout_state(&self) -> &OmniRolloutState {
        self.rollout.state()
    }

    /// Latest recurrent spatial memory tensor (`[1, C_mem, H_op/8, W_op/8]`), if stateful.
    pub fn latest_memory(&self) -> Option<&Tensor> {
        self.rollout.state().memory.as_ref()
    }

    /// Latest cached stride-8 neck feature map (`[1, neck_c3, H/8, W/8]`), if tracked.
    pub fn latest_prev_n3(&self) -> Option<&Tensor> {
        self.prev_n3.as_ref()
    }

    /// Active NMS post-processing config.
    pub fn nms_config(&self) -> &NmsConfig {
        &self.nms
    }

    /// Update the active NMS post-processing config.
    pub fn set_nms_config(&mut self, nms: NmsConfig) {
        self.nms = nms;
    }

    /// Active IoU score fusion exponent.
    pub fn iou_alpha(&self) -> f32 {
        self.iou_alpha
    }

    /// Update the active IoU score fusion exponent in `[0.0, 1.0]`.
    pub fn set_iou_alpha(&mut self, iou_alpha: f32) -> Result<()> {
        validate_iou_alpha(iou_alpha, "TemporalDetectEngine::set_iou_alpha")?;
        self.iou_alpha = iou_alpha;
        Ok(())
    }

    /// Active ODE sampling configuration for temporal priors and [`Self::anticipate`].
    pub fn sample_config(&self) -> &SampleConfig {
        self.rollout.sample_config()
    }

    /// Update the active ODE sampling configuration.
    pub fn set_sample_config(&mut self, cfg: SampleConfig) -> Result<()> {
        self.rollout.set_sample_config(cfg)
    }

    /// Whether World → Vision [`crate::PredictiveFusionGate`] blending is enabled (default `true`).
    pub fn use_predictive_fusion(&self) -> bool {
        self.use_predictive_fusion
    }

    /// Toggle World → Vision [`crate::PredictiveFusionGate`] blending for clean A/B comparisons.
    pub fn set_use_predictive_fusion(&mut self, on: bool) {
        self.use_predictive_fusion = on;
    }

    /// Whether speculative null-action next-frame anticipation is computed on each frame.
    pub fn emit_anticipated(&self) -> bool {
        self.emit_anticipated
    }

    /// Toggle speculative null-action next-frame anticipation.
    pub fn set_emit_anticipated(&mut self, on: bool) {
        self.emit_anticipated = on;
    }

    /// Whether reward and termination probability are computed during streaming anticipation.
    pub fn emit_reward_done(&self) -> bool {
        self.emit_reward_done
    }

    /// Toggle reward/done head evaluation during streaming detection.
    pub fn set_emit_reward_done(&mut self, on: bool) {
        self.emit_reward_done = on;
    }

    /// Active incoming-frame resize policy (default [`OmniResizePolicy::Strict`]).
    pub fn resize_policy(&self) -> OmniResizePolicy {
        self.resize_policy
    }

    /// Update the incoming-frame resize policy for arbitrary-resolution video streams.
    pub fn set_resize_policy(&mut self, policy: OmniResizePolicy) {
        self.resize_policy = policy;
    }

    builder_setters! {
        /// Builder-style toggle for `use_predictive_fusion`.
        with_predictive_fusion(use_predictive_fusion: bool);
        /// Builder-style toggle for `emit_anticipated`.
        with_emit_anticipated(emit_anticipated: bool);
        /// Builder-style toggle for `emit_reward_done`.
        with_emit_reward_done(emit_reward_done: bool);
        /// Builder-style setter for `resize_policy`.
        with_resize_policy(resize_policy: OmniResizePolicy);
    }

    /// Enable opt-in fused neck feedback and persistent object slot tracking across occlusions.
    pub fn with_persistence(mut self, cfg: TemporalPersistenceConfig) -> Result<Self> {
        self.persistence = Some(persistence::PersistentSlotBank::new(cfg)?);
        Ok(self)
    }

    /// Enable, update, or disable temporal persistence (`None` disables).
    ///
    /// Updating an already-enabled persistence configuration preserves live slots and the
    /// monotonic `slot_id` counter (for example when toggling `feedback_fused_neck` mid-stream).
    pub fn set_persistence(&mut self, cfg: Option<TemporalPersistenceConfig>) -> Result<()> {
        match (self.persistence.as_mut(), cfg) {
            (Some(bank), Some(new_cfg)) => bank.set_config(new_cfg)?,
            (None, Some(new_cfg)) => {
                self.persistence = Some(persistence::PersistentSlotBank::new(new_cfg)?);
            }
            (_, None) => {
                self.persistence = None;
            }
        }
        Ok(())
    }

    /// Active temporal persistence configuration, if enabled.
    pub fn persistence_config(&self) -> Option<&TemporalPersistenceConfig> {
        self.persistence.as_ref().map(persistence::PersistentSlotBank::config)
    }

    /// Current live persistent object slots (empty when disabled or before [`Self::reset`]).
    pub fn persistent_objects(&self) -> &[PersistentObjectSlot] {
        self.persistence.as_ref().map_or(&[], persistence::PersistentSlotBank::slots)
    }

    #[inline]
    pub(super) fn feedback_fused_neck(&self) -> bool {
        self.persistence.as_ref().is_some_and(|b| b.config().feedback_fused_neck)
    }

    /// Enable or disable GPU [`ForwardPlans`] caching for `detect_next` and `anticipate`.
    pub fn set_plans_enabled(&self, on: bool) {
        self.plans_enabled.store(on, Ordering::Relaxed);
        self.detect_plans.set_enabled(on);
        self.rollout.set_plans_enabled(on);
    }

    /// Number of GPU `detect_next` frames answered from a cached [`ForwardPlans`] replay.
    pub fn plan_replays(&self) -> u64 {
        self.detect_plans.replays()
    }

    /// Reason the last GPU `detect_next` plan recording was declined, if any.
    pub fn plan_refusal(&self) -> Option<String> {
        self.detect_plans.refusal()
    }

    /// Most recently predicted [`FuturePyramid`] waiting to fuse into the next observed frame.
    pub fn pending_prior(&self) -> Option<&FuturePyramid> {
        self.pending_prior.as_ref()
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn snapshot_state(&self) -> TemporalDetectSnapshot {
        TemporalDetectSnapshot {
            rollout_state: self.rollout.fork_state(),
            pending_prior: self.pending_prior.clone(),
            pending_null_memory: self.pending_null_memory.clone(),
            prev_n3: self.prev_n3.clone(),
            prev_n3_tag: self.prev_n3_tag,
            prev_prepared_prior: self.prev_prepared_prior.clone(),
            prev_prepared_prior_tag: self.prev_prepared_prior_tag,
            initialized: self.initialized,
            frame_index: self.frame_index,
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn restore_snapshot(&mut self, snap: TemporalDetectSnapshot) -> Result<()> {
        self.rollout.restore_state(&snap.rollout_state)?;
        self.pending_prior = snap.pending_prior;
        self.pending_null_memory = snap.pending_null_memory;
        self.prev_n3 = snap.prev_n3;
        self.prev_n3_tag = snap.prev_n3_tag;
        self.prev_prepared_prior = snap.prev_prepared_prior;
        self.prev_prepared_prior_tag = snap.prev_prepared_prior_tag;
        self.initialized = snap.initialized;
        self.frame_index = snap.frame_index;
        Ok(())
    }

    pub(super) fn commit_frame_state(
        &mut self,
        candidate_state: OmniRolloutState,
        pending_prior: Option<FuturePyramid>,
        pending_null_memory: Option<Tensor>,
        next_prev_n3: Option<Tensor>,
        stored_prior: Option<PreparedObjectPrior>,
        frame_index: u64,
    ) {
        *self.rollout.state_mut() = candidate_state;
        self.pending_prior = pending_prior;
        self.pending_null_memory = pending_null_memory;
        self.prev_n3_tag =
            next_prev_n3.as_ref().map(|_| self.rollout.make_prev_n3_tag(&self.rollout.state().context));
        self.prev_n3 = next_prev_n3;
        self.prev_prepared_prior_tag = stored_prior
            .as_ref()
            .map(|_| make_prepared_prior_tag(&self.rollout.state().context, self.rollout.omni_model()));
        self.prev_prepared_prior = stored_prior;
        self.frame_index = frame_index;
    }

    fn finish_eager_step(
        &mut self,
        neck_raw: &OmniNeckFeatures,
        prepared_prior: Option<PreparedObjectPrior>,
        mut candidate_state: OmniRolloutState,
        detections: Vec<Detection>,
        used_prior: bool,
        frame_index: u64,
    ) -> Result<TemporalDetectOutput> {
        let omni = self.rollout.omni_model();
        let context_len = omni.config().context_len;
        let prior_out = if self.emit_anticipated {
            let po = self.compute_next_prior(&candidate_state, prepared_prior.as_ref())?;
            candidate_state.last_future = po.future_pyramid.clone();
            candidate_state.philox_counter += 1;
            po
        } else {
            PriorStepOut::default()
        };
        let next_prev_n3 = (omni.object_prior.is_some() && context_len >= 2)
            .then(|| ensure_tight_dense(&neck_raw.n3))
            .transpose()?;
        let stored_prior = prepared_prior
            .map(|p| -> Result<PreparedObjectPrior> {
                Ok(PreparedObjectPrior {
                    spatial: ensure_tight_dense(&p.spatial)?,
                    cond: ensure_tight_dense(&p.cond)?,
                    grounding: None,
                })
            })
            .transpose()?;
        self.commit_frame_state(
            candidate_state,
            prior_out.future_pyramid,
            prior_out.next_memory,
            next_prev_n3,
            stored_prior,
            frame_index,
        );
        let [img_w, img_h] = self.rollout.omni_model().config().image_size;
        let persistent_objects = self
            .persistence
            .as_mut()
            .map(|bank| {
                if frame_index == 0 {
                    bank.reset();
                }
                bank.update(&detections, frame_index, [img_h, img_w])
            })
            .unwrap_or_default();
        Ok(TemporalDetectOutput {
            frame_index,
            detections,
            anticipated_detections: prior_out.anticipated_detections,
            reward: prior_out.reward,
            done_prob: prior_out.done_prob,
            used_prior,
            persistent_objects,
        })
    }

    /// Reset the stream on `initial_frame` (frame 0): detects without a prior, initializes the
    /// rolling context ring, and (when `emit_anticipated` is `true`) computes the initial
    /// `pending_prior` and `anticipated_detections`.
    pub fn reset(&mut self, initial_frame: &Image, seed: u64) -> Result<TemporalDetectOutput> {
        let device = self.rollout.device();
        let dtype = self.rollout.dtype();
        check_wasm_gpu_readback(device, "TemporalDetectEngine::reset")?;

        let target_wh = self.rollout.omni_model().config().image_size;
        let (prepared_frame, lb) = prepare_frame_for_policy(
            initial_frame,
            target_wh,
            self.resize_policy,
            "TemporalDetectEngine::reset",
        )?;

        let frame_latent = encode_single_frame(
            self.rollout.model(),
            &prepared_frame,
            device,
            dtype,
            "TemporalDetectEngine::reset",
        )?;

        let _ng = no_grad();
        with_autocast(false, || -> Result<TemporalDetectOutput> {
            let omni = self.rollout.omni_model();
            let [img_w, img_h] = omni.config().image_size;
            let pixel_hw = [img_h, img_w];

            let frame_percept = if omni.config().pixel_perception {
                image_to_neg_one_tensor(&prepared_frame, device, dtype)?
            } else {
                frame_latent.clone()
            };
            let (neck_raw, scene_vec) = encode_neck_and_scene(omni, &frame_percept)?;
            let (head, cls_maps_det) =
                omni.detect_head.forward_with_cls_maps_mode(&neck_raw, pixel_hw, true)?;
            let detections = head.detections(&self.nms, self.iou_alpha)?.pop().unwrap_or_default();

            let context_len = omni.config().context_len;
            let init_ctx = if context_len == 1 {
                frame_latent
            } else {
                let parts: Vec<Tensor> = (0..context_len).map(|_| frame_latent.clone()).collect();
                Tensor::cat(&parts, 1)?
            };

            let eval_o2o = omni.detect_head.head_mode() == HeadMode::O2o;
            let want_grounding =
                self.emit_anticipated && self.emit_reward_done && omni.dynamics.has_reward_done();
            let prepared_prior = build_prepared_prior_from_neck(
                omni,
                &neck_raw,
                cls_maps_det,
                scene_vec,
                !eval_o2o,
                None,
                want_grounding,
            )?;
            let init_prev_n3 = (omni.object_prior.is_some() && context_len >= 2)
                .then(|| ensure_tight_dense(&neck_raw.n3))
                .transpose()?;
            let candidate_state =
                self.rollout.build_reset_state_with_prev_n3(init_ctx, Some(seed), init_prev_n3)?;
            let mut out =
                self.finish_eager_step(&neck_raw, prepared_prior, candidate_state, detections, false, 0)?;
            self.last_letterbox = lb;
            unmap_detections(&mut out.detections, lb.as_ref());
            unmap_detections(&mut out.anticipated_detections, lb.as_ref());
            self.initialized = true;
            Ok(out)
        })
    }

    /// Process the next real observed `frame` (with optional `prev_action` that led from the
    /// previous frame into `frame`).
    pub fn detect_next(
        &mut self,
        frame: &Image,
        prev_action: Option<&Action>,
    ) -> Result<TemporalDetectOutput> {
        ensure_omni!(
            self.initialized,
            "TemporalDetectEngine::detect_next: call reset(initial_frame, seed) first"
        );
        let device = self.rollout.device();
        check_wasm_gpu_readback(device, "TemporalDetectEngine::detect_next")?;

        let target_wh = self.rollout.omni_model().config().image_size;
        let (prepared_frame, lb) = prepare_frame_for_policy(
            frame,
            target_wh,
            self.resize_policy,
            "TemporalDetectEngine::detect_next",
        )?;
        let context_len = self.rollout.model().config().context_len;
        let use_history = self.rollout.model().supports_action_history() && context_len > 1;
        let prev_action_tensor =
            prev_action.map(|act| self.rollout.prepare_action_tensor(act, use_history)).transpose()?;

        let mut out = if !device.is_cpu()
            && self.plans_enabled.load(Ordering::Relaxed)
            && crate::model::fast_infer::can_use_gpu_candidate_decode(
                device,
                &self.nms,
                self.iou_alpha,
                &self.rollout.omni_model().detect_head,
            )
            && let Some(out) = self.detect_next_gpu_planned(&prepared_frame, prev_action_tensor.as_ref())?
        {
            out
        } else {
            self.detect_next_eager(&prepared_frame, prev_action_tensor.as_ref())?
        };
        self.last_letterbox = lb;
        unmap_detections(&mut out.detections, lb.as_ref());
        unmap_detections(&mut out.anticipated_detections, lb.as_ref());
        Ok(out)
    }

    fn detect_next_eager(
        &mut self,
        frame: &Image,
        prev_action_tensor: Option<&Tensor>,
    ) -> Result<TemporalDetectOutput> {
        let device = self.rollout.device();
        let dtype = self.rollout.dtype();
        let frame_latent = encode_single_frame(
            self.rollout.model(),
            frame,
            device,
            dtype,
            "TemporalDetectEngine::detect_next",
        )?;
        let context_len = self.rollout.model().config().context_len;
        let use_history = self.rollout.model().supports_action_history() && context_len > 1;

        let _ng = no_grad();
        with_autocast(false, || -> Result<TemporalDetectOutput> {
            let omni = self.rollout.omni_model();
            let [img_w, img_h] = omni.config().image_size;
            let pixel_hw = [img_h, img_w];

            let frame_percept = if omni.config().pixel_perception {
                image_to_neg_one_tensor(frame, device, dtype)?
            } else {
                frame_latent.clone()
            };
            let (neck_raw, scene_vec) = encode_neck_and_scene(omni, &frame_percept)?;
            let prev_state = self.rollout.state();
            let next_action_history = if use_history {
                let step_tok = match prev_action_tensor {
                    Some(t) => t.clone(),
                    None => self.rollout.null_action_step_tensor(true)?,
                };
                let tail = prev_state.action_history.narrow(1, 1, context_len - 1)?;
                ensure_tight_dense(&Tensor::cat(&[tail, step_tok], 1)?)?
            } else {
                prev_state.action_history.clone()
            };

            let want_fusion = self.use_predictive_fusion && omni.predictive_gate.is_some();
            let has_memory = prev_state.memory.is_some();
            let (action_prior, next_live_memory) = if let Some(act_t) = prev_action_tensor {
                let full_prev_action = if use_history { &next_action_history } else { act_t };
                if want_fusion || has_memory {
                    let prev_pp = self.resolve_prev_prepared_prior(&prev_state.context)?;
                    self.advance_action_transition(
                        &prev_state.context,
                        full_prev_action,
                        prev_state.memory.as_ref(),
                        prev_pp.as_ref(),
                        want_fusion,
                    )?
                } else {
                    (None, None)
                }
            } else {
                let need_null_mem = has_memory && self.pending_null_memory.is_none();
                let need_null_prior = want_fusion && self.pending_prior.is_none();
                if need_null_mem || need_null_prior {
                    let null_act = if use_history {
                        next_action_history.clone()
                    } else {
                        self.rollout.null_action_step_tensor(false)?
                    };
                    let prev_pp = self.resolve_prev_prepared_prior(&prev_state.context)?;
                    let (fp, computed_mem) = self.advance_action_transition(
                        &prev_state.context,
                        &null_act,
                        prev_state.memory.as_ref(),
                        prev_pp.as_ref(),
                        need_null_prior,
                    )?;
                    let next_mem = if has_memory && !need_null_mem {
                        self.pending_null_memory.clone()
                    } else {
                        computed_mem
                    };
                    (fp, next_mem)
                } else {
                    (None, if has_memory { self.pending_null_memory.clone() } else { None })
                }
            };

            let active_prior = action_prior.as_ref().or(self.pending_prior.as_ref());
            let (neck_for_det, used_prior) = match (want_fusion, &omni.predictive_gate, active_prior) {
                (true, Some(gate), Some(prior)) => (gate.forward(&neck_raw, prior)?, true),
                _ => (neck_raw.clone(), false),
            };
            let (head, cls_maps_det) =
                omni.detect_head.forward_with_cls_maps_mode(&neck_for_det, pixel_hw, true)?;
            let detections = head.detections(&self.nms, self.iou_alpha)?.pop().unwrap_or_default();

            let resolved_prev_n3 = self.resolve_prev_n3(&prev_state.context)?;
            let eval_o2o = omni.detect_head.head_mode() == HeadMode::O2o;
            let want_grounding =
                self.emit_anticipated && self.emit_reward_done && omni.dynamics.has_reward_done();
            let feedback_fused = used_prior && self.feedback_fused_neck();
            let neck_for_feedback = if feedback_fused { &neck_for_det } else { &neck_raw };
            let prepared_prior = build_prepared_prior_from_neck(
                omni,
                neck_for_feedback,
                cls_maps_det,
                scene_vec,
                (feedback_fused || !used_prior) && !eval_o2o,
                resolved_prev_n3.as_ref(),
                want_grounding,
            )?;

            let c_z = self.rollout.model().codec().latent_channels();
            let next_context = if context_len > 1 {
                let tail = prev_state.context.narrow(1, c_z, c_z * (context_len - 1))?;
                ensure_tight_dense(&Tensor::cat(&[tail, frame_latent], 1)?)?
            } else {
                ensure_tight_dense(&frame_latent)?
            };
            let state_prev_n3 =
                if omni.object_prior.is_some() && context_len >= 2 { resolved_prev_n3 } else { None };
            let state_prev_n3_tag =
                state_prev_n3.as_ref().map(|_| self.rollout.make_prev_n3_tag(&next_context));
            let candidate_state = OmniRolloutState {
                context: next_context,
                action_history: next_action_history,
                memory: next_live_memory,
                last_future: None,
                prev_n3: state_prev_n3,
                prev_n3_tag: state_prev_n3_tag,
                step: prev_state.step + 1,
                seed: prev_state.seed,
                philox_counter: prev_state.philox_counter,
            };
            let next_frame_index = self.frame_index + 1;
            self.finish_eager_step(
                neck_for_feedback,
                prepared_prior,
                candidate_state,
                detections,
                used_prior,
                next_frame_index,
            )
        })
    }

    /// Fork live state O(1), roll out `actions.len()` imagined future steps, decode
    /// [`FuturePyramid`] detections at every horizon `h = 1..=H`, and restore the live state
    /// completely untouched (even on error).
    pub fn anticipate(&mut self, actions: &[Action]) -> Result<Vec<AnticipatedStep>> {
        ensure_omni!(
            self.initialized,
            "TemporalDetectEngine::anticipate: call reset(initial_frame, seed) first"
        );
        check_wasm_gpu_readback(self.rollout.device(), "TemporalDetectEngine::anticipate")?;

        let saved = self.rollout.fork_state();
        let lb = self.last_letterbox;
        let res = actions
            .iter()
            .enumerate()
            .map(|(idx, act)| {
                let step = self.rollout.step(act)?;
                let mut detections =
                    step.anticipated_detections(self.rollout.omni_model(), &self.nms, self.iou_alpha)?;
                unmap_detections(&mut detections, lb.as_ref());
                let (reward, done_prob) = step.reward_and_done_prob()?;
                Ok(AnticipatedStep { horizon: idx + 1, detections, reward, done_prob })
            })
            .collect();
        let _ = self.rollout.restore_state(&saved);
        res
    }

    /// Fork live state O(1), roll out `horizon` unconditioned future steps (using the CFG null
    /// action token), decode [`FuturePyramid`] detections at every horizon `h = 1..=horizon`, and
    /// restore the live state completely untouched (even on error).
    pub fn anticipate_unconditioned(&mut self, horizon: usize) -> Result<Vec<AnticipatedStep>> {
        self.anticipate_autonomous(horizon, AutonomousForecastMode::Unconditioned)
    }

    /// Fork live state O(1), roll out `horizon` autonomous action-free future steps under `mode`,
    /// decode [`FuturePyramid`] detections at every horizon `h = 1..=horizon`, and restore the
    /// live state completely untouched (even on error).
    pub fn anticipate_autonomous(
        &mut self,
        horizon: usize,
        mode: AutonomousForecastMode,
    ) -> Result<Vec<AnticipatedStep>> {
        ensure_omni!(
            self.initialized,
            "TemporalDetectEngine::anticipate_autonomous: call reset(initial_frame, seed) first"
        );
        check_wasm_gpu_readback(self.rollout.device(), "TemporalDetectEngine::anticipate_autonomous")?;
        let _ = mode.resolve(
            self.rollout.omni_model().action_prior.is_some(),
            "TemporalDetectEngine::anticipate_autonomous",
        )?;

        let saved = self.rollout.fork_state();
        let res = (0..horizon)
            .map(|idx| {
                let (step, _) = self.rollout.step_autonomous_on_device(mode)?;
                let detections =
                    step.anticipated_detections(self.rollout.omni_model(), &self.nms, self.iou_alpha)?;
                let (reward, done_prob) = step.reward_and_done_prob()?;
                Ok(AnticipatedStep { horizon: idx + 1, detections, reward, done_prob })
            })
            .collect();
        let _ = self.rollout.restore_state(&saved);
        res
    }

    pub(super) fn resolve_prev_n3(&self, prev_context: &Tensor) -> Result<Option<Tensor>> {
        let omni = self.rollout.omni_model();
        let context_len = omni.config().context_len;
        if omni.object_prior.is_none() || context_len < 2 {
            return Ok(None);
        }
        let expected_tag = self.rollout.make_prev_n3_tag(prev_context);
        if let Some(pn3) = self.prev_n3.as_ref()
            && self.prev_n3_tag == Some(expected_tag)
        {
            return Ok(Some(pn3.clone()));
        }
        let c_z = self.rollout.model().codec().latent_channels();
        let c_last = prev_context.narrow(1, c_z * (context_len - 1), c_z)?;
        let frame_in = frame_for_perception(self.rollout.model(), &c_last)?;
        let n3 = cast_dtype(omni.encode_frame_n3(&frame_in)?, self.rollout.dtype())?;
        Ok(Some(ensure_tight_dense(&n3)?))
    }

    pub(super) fn resolve_prev_prepared_prior(
        &self,
        prev_context: &Tensor,
    ) -> Result<Option<PreparedObjectPrior>> {
        let omni = self.rollout.omni_model();
        if omni.object_prior.is_none() {
            return Ok(None);
        }
        let expected_tag = make_prepared_prior_tag(prev_context, omni);
        if let Some(pp) = self.prev_prepared_prior.as_ref()
            && self.prev_prepared_prior_tag == Some(expected_tag)
        {
            return Ok(Some(pp.clone()));
        }
        let prev_state = self.rollout.state();
        let valid_state_prev_n3 = (prev_state.prev_n3.is_some()
            && prev_state.prev_n3_tag == Some(self.rollout.make_prev_n3_tag(prev_context)))
        .then_some(prev_state.prev_n3.as_ref())
        .flatten();
        let pctx =
            extract_perception_context_for_model(self.rollout.model(), prev_context, valid_state_prev_n3)?;
        let Some(fresh) = omni.prepare_object_prior(&pctx, false)? else {
            return Ok(None);
        };
        Ok(Some(PreparedObjectPrior {
            spatial: ensure_tight_dense(&fresh.spatial)?,
            cond: ensure_tight_dense(&fresh.cond)?,
            grounding: None,
        }))
    }

    fn advance_action_transition(
        &self,
        prev_context: &Tensor,
        full_prev_action: &Tensor,
        prev_memory: Option<&Tensor>,
        prev_prepared_prior: Option<&PreparedObjectPrior>,
        emit_future: bool,
    ) -> Result<(Option<FuturePyramid>, Option<Tensor>)> {
        let device = self.rollout.device();
        let dtype = self.rollout.dtype();
        let c_z = self.rollout.model().codec().latent_channels();
        let (_, _, h, w) = prev_context.dims4()?;
        let z0 = Tensor::zeros_with([1, c_z, h, w], dtype, device)?;
        let t0 = Tensor::zeros_with([1], dtype, device)?;
        let tau_val = self.rollout.sample_config().context_noise_level;
        let tau = Tensor::full_with([1], if tau_val == 0.0 { 0.0 } else { tau_val as f64 }, dtype, device)?;
        let (fp, mem_out) = self.rollout.omni_model().predict_future_and_memory_only(
            &z0,
            prev_context,
            &t0,
            &tau,
            full_prev_action,
            prev_memory,
            prev_prepared_prior,
            emit_future,
        )?;
        let mem_dt = memory_dtype(self.rollout.model(), dtype);
        let next_mem = validate_memory_out(
            prev_memory.is_some(),
            mem_out,
            mem_dt,
            true,
            "TemporalDetectEngine::detect_next: stateful model omitted memory_out during memory transition",
        )?;
        Ok((fp, next_mem))
    }

    fn compute_next_prior(
        &self,
        state: &OmniRolloutState,
        prepared_prior: Option<&PreparedObjectPrior>,
    ) -> Result<PriorStepOut> {
        let cfg = *self.rollout.sample_config();
        let device = self.rollout.device();
        let dtype = self.rollout.dtype();
        let c_z = self.rollout.model().codec().latent_channels();
        let context_len = self.rollout.model().config().context_len;
        let use_history = self.rollout.model().supports_action_history() && context_len > 1;
        let (_, _, h, w) = state.context.dims4()?;

        let z0 = if cfg.deterministic_init {
            Tensor::zeros_with([1, c_z, h, w], dtype, device)?
        } else {
            let mut rng = Rng::seed(folo_data::mix_seed(&[state.seed, state.philox_counter, 0x5445_4D50]));
            Tensor::randn_on([1, c_z, h, w], 0.0, 1.0, dtype, device, &mut rng)?
        };
        let null_step = self.rollout.null_action_step_tensor(use_history)?;
        let full_action = if use_history {
            Tensor::cat(&[state.action_history.narrow(1, 1, context_len - 1)?, null_step], 1)?
        } else {
            null_step
        };

        let compute_rd = self.emit_reward_done && self.rollout.omni_model().dynamics.has_reward_done();
        let (future_pyramid, mem_out, reward_t, done_t) = eval_prior_step(
            self.rollout.model(),
            &state.context,
            &full_action,
            &z0,
            state.memory.as_ref(),
            prepared_prior,
            &cfg,
            compute_rd,
            dtype,
            device,
        )?;
        let mem_dt = memory_dtype(self.rollout.model(), dtype);
        let next_memory = validate_memory_out(
            state.memory.is_some(),
            mem_out,
            mem_dt,
            true,
            "TemporalDetectEngine: stateful model omitted memory_out during prior step",
        )?;
        let anticipated_detections = match &future_pyramid {
            Some(fp) => {
                let omni = self.rollout.omni_model();
                let input_hw = future_pyramid_pixel_hw(fp, omni)?;
                omni.decode_future_detections_planned(fp, input_hw, &self.nms, self.iou_alpha, None)?
                    .pop()
                    .unwrap_or_default()
            }
            None => Vec::new(),
        };
        let (reward, done_prob) =
            download_reward_and_done_scalar(reward_t.as_ref(), done_t.as_ref(), "TemporalDetectEngine")?;
        Ok(PriorStepOut { future_pyramid, next_memory, anticipated_detections, reward, done_prob })
    }
}
