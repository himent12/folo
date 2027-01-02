//! Real-time streaming temporal object detector ([`TemporalDetectEngine`]) augmented by
//! world-model physics priors ([`FuturePyramid`] + [`crate::PredictiveFusionGate`]) and
//! multi-step future box anticipation ([`TemporalDetectEngine::anticipate`]).

mod anticipate;
mod eager;
mod gpu_plan;
mod persistence;

pub use persistence::{
    MAX_PERSISTENCE_OCCLUDED_FRAMES, MAX_PERSISTENCE_SLOTS, PersistentObjectSlot, TemporalPersistenceConfig,
};

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};

use folo_core::Tensor;
use folo_data::world::Action;
use folo_data::{Image, Letterbox};
use folo_gpu::ForwardPlans;
use folo_vision::nms::{Detection, NmsConfig};
use folo_vision::track::TrackedDetection;
use folo_world::{OdeSolver, SampleConfig};

use crate::error::{Result, builder_setters, check_prob_f32, ensure_omni, pub_accessors};
use crate::model::{FuturePyramid, PreparedObjectPrior};
use crate::uncertainty::surprise::SurpriseTracker;
use crate::uncertainty::{FusionReliabilityPolicy, OmniCalibration, PredictiveUncertainty};

use super::OmniModel;
use super::cut_guard::{SceneCutEvent, SceneCutGuardConfig, StreamCutGuard};
use super::helpers::{PreparedPriorTag, PrevN3Tag, check_wasm_gpu_readback, make_prepared_prior_tag};
use super::preprocess::{OmniResizePolicy, prepare_frame_for_policy, unmap_detections};
use super::rollout::{OmniRolloutEngine, OmniRolloutState};
use super::temporal_confidence::{PredictedTrackHint, TemporalConfidenceConfig, TemporalConfidenceFilter};
use super::tracker::{OmniTrackConfig, OmniTracker};
use eager::{build_prepared_prior_from_neck, encode_neck_and_scene};
use gpu_plan::eval_prior_step;

/// Whether the 1-step velocity-skipping prior shortcut (`predict_prior_and_reward_only`) matches
/// [`sample_next_frame_omni_prepared`] bit-for-bit.
#[inline]
pub(super) fn can_use_one_step_prior_shortcut(cfg: &SampleConfig) -> bool {
    // A single prior evaluation sees only one sign of the initial noise.
    cfg.num_steps == 1
        && !cfg.antithetic_mean
        && !cfg.uses_cfg()
        && matches!(cfg.solver, OdeSolver::Euler | OdeSolver::Heun | OdeSolver::UniPc2)
}

pub(super) type PriorEvalTuple = (Option<FuturePyramid>, Option<Tensor>, Option<Tensor>, Option<Tensor>);

pub(super) struct TransitionFlags {
    pub want_fusion: bool,
    pub has_memory: bool,
    pub has_prev_action: bool,
    pub need_null_mem: bool,
    pub run_null_transition: bool,
    pub run_transition: bool,
    pub transition_emit_future: bool,
    pub use_pending_prior_in: bool,
    pub used_prior: bool,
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
    /// Persistent world-prior-guided multi-object tracks (empty when tracking is disabled).
    pub tracks: Vec<TrackedDetection>,
    /// Optional predictive uncertainty, surprise telemetry, and reliability-gating status
    /// (`None` when [`FusionReliabilityPolicy::enabled`] is `false`).
    pub uncertainty: Option<PredictiveUncertainty>,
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
    /// Optional horizon reliability and uncertainty summary (populated by [`TemporalDetectEngine::anticipate_calibrated`]).
    pub uncertainty: Option<PredictiveUncertainty>,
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
    temporal_confidence: Option<TemporalConfidenceFilter>,
    last_source_size: Option<[u32; 2]>,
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
    pub(super) dynamics_plans: ForwardPlans,
    pub(super) plans_enabled: AtomicBool,
    // For a fixed model only the stage flags affect the output layout. Keep confidence and
    // sampling values in the GPU keys without growing these maps on every threshold change.
    transition_slot_masks: HashMap<u64, u16>,
    detect_slot_masks: HashMap<u64, u16>,
    anticipate_slot_masks: HashMap<u64, u16>,
    pub(super) pending_prior: Option<FuturePyramid>,
    pub(super) pending_null_memory: Option<Tensor>,
    pub(super) prev_n3: Option<Tensor>,
    pub(super) prev_n3_tag: Option<PrevN3Tag>,
    pub(super) prev_prepared_prior: Option<PreparedObjectPrior>,
    pub(super) prev_prepared_prior_tag: Option<PreparedPriorTag>,
    persistence: Option<persistence::PersistentSlotBank>,
    pub(super) temporal_confidence: Option<TemporalConfidenceFilter>,
    pub(super) last_source_size: Option<[u32; 2]>,
    pub(super) tracker: Option<OmniTracker>,
    pub(super) reliability_policy: FusionReliabilityPolicy,
    pub(super) calibration: OmniCalibration,
    pub(super) surprise_tracker: SurpriseTracker,
    pub(super) initialized: bool,
    pub(super) frame_index: u64,
    pub(super) cut_guard: StreamCutGuard,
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
        check_prob_f32("TemporalDetectEngine", "iou_alpha", iou_alpha)?;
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
            dynamics_plans: ForwardPlans::new(),
            plans_enabled: AtomicBool::new(true),
            transition_slot_masks: HashMap::new(),
            detect_slot_masks: HashMap::new(),
            anticipate_slot_masks: HashMap::new(),
            pending_prior: None,
            pending_null_memory: None,
            prev_n3: None,
            prev_n3_tag: None,
            prev_prepared_prior: None,
            prev_prepared_prior_tag: None,
            persistence: None,
            temporal_confidence: None,
            last_source_size: None,
            tracker: None,
            reliability_policy: FusionReliabilityPolicy::default(),
            calibration: OmniCalibration::default(),
            surprise_tracker: SurpriseTracker::new(),
            initialized: false,
            frame_index: 0,
            cut_guard: StreamCutGuard::disabled(),
        })
    }

    pub_accessors! {
        /// Borrow the underlying [`OmniModel`].
        call model => rollout.model() -> &M;
        /// Borrow the underlying [`OmniRolloutEngine`].
        ref rollout_engine => rollout: OmniRolloutEngine<M>;
        /// Current live rollout state.
        call rollout_state => rollout.state() -> &OmniRolloutState;
        /// Latest cached stride-8 neck feature map (`[1, neck_c3, H/8, W/8]`), if tracked.
        opt_ref latest_prev_n3 => prev_n3: Tensor;
        /// Active IoU score fusion exponent.
        copy iou_alpha => iou_alpha: f32;
        /// Active ODE sampling configuration for temporal priors and [`Self::anticipate`].
        call sample_config => rollout.sample_config() -> &SampleConfig;
        /// Whether World → Vision [`crate::PredictiveFusionGate`] blending is enabled (default `true`).
        copy use_predictive_fusion => use_predictive_fusion: bool;
        /// Whether speculative null-action next-frame anticipation is computed on each frame.
        copy emit_anticipated => emit_anticipated: bool;
        /// Toggle speculative null-action next-frame anticipation.
        set set_emit_anticipated => emit_anticipated: bool;
        /// Whether reward and termination probability are computed during streaming anticipation.
        copy emit_reward_done => emit_reward_done: bool;
        /// Toggle reward/done head evaluation during streaming detection.
        set set_emit_reward_done => emit_reward_done: bool;
        /// Active post-hoc confidence and horizon calibration parameters.
        ref calibration => calibration: OmniCalibration;
        /// Replace or clear the pending [`FuturePyramid`] waiting to fuse into the next observed frame.
        set set_pending_prior => pending_prior: Option<FuturePyramid>;
        /// Number of GPU `detect_next` perception/detection passes answered from a cached
        /// [`ForwardPlans`] replay (1 per replayed `detect_next` frame).
        call plan_replays => detect_plans.replays() -> u64;
        /// Number of GPU `detect_next` dynamics passes (action transitions and speculative anticipation)
        /// answered from a cached [`ForwardPlans`] replay.
        call dynamics_plan_replays => dynamics_plans.replays() -> u64;
        /// Reason the last GPU `detect_next` dynamics plan recording was declined, if any.
        call dynamics_plan_refusal => dynamics_plans.refusal() -> Option<String>;
        /// Most recently predicted [`FuturePyramid`] waiting to fuse into the next observed frame.
        opt_ref pending_prior => pending_prior: FuturePyramid;
    }

    /// Latest recurrent spatial memory tensor (`[1, C_mem, H_op/8, W_op/8]`), if stateful.
    pub fn latest_memory(&self) -> Option<&Tensor> {
        self.rollout.state().memory.as_ref()
    }

    super::stream_runner_common_methods!();

    /// Update the active IoU score fusion exponent in `[0.0, 1.0]`.
    pub fn set_iou_alpha(&mut self, iou_alpha: f32) -> Result<()> {
        check_prob_f32("TemporalDetectEngine::set_iou_alpha", "iou_alpha", iou_alpha)?;
        self.iou_alpha = iou_alpha;
        Ok(())
    }

    /// Update the active ODE sampling configuration.
    pub fn set_sample_config(&mut self, cfg: SampleConfig) -> Result<()> {
        self.rollout.set_sample_config(cfg)
    }

    builder_setters! {
        /// Builder-style toggle for `use_predictive_fusion`.
        with_predictive_fusion(use_predictive_fusion: bool);
        /// Builder-style toggle for `emit_anticipated`.
        with_emit_anticipated(emit_anticipated: bool);
        /// Builder-style toggle for `emit_reward_done`.
        with_emit_reward_done(emit_reward_done: bool);
        /// Builder-style setter for post-hoc confidence and horizon calibration.
        with_calibration(calibration: OmniCalibration);
    }

    /// Update and validate the active post-hoc calibration parameters.
    pub fn set_calibration(&mut self, calibration: OmniCalibration) -> Result<()> {
        calibration.validate()?;
        self.calibration = calibration;
        Ok(())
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

    pub(super) fn transition_flags(&self, has_prev_action: bool) -> TransitionFlags {
        let want_fusion = self.use_predictive_fusion && self.rollout.omni_model().predictive_gate.is_some();
        let has_memory = self.rollout.state().memory.is_some();
        let run_action = has_prev_action && (want_fusion || has_memory);
        let need_null_mem = has_memory && self.pending_null_memory.is_none();
        let need_null_prior = want_fusion && self.pending_prior.is_none();
        let run_null_transition = !has_prev_action && (need_null_mem || need_null_prior);
        let transition_emit_future = (run_action && want_fusion) || (run_null_transition && need_null_prior);
        let use_pending_prior_in = want_fusion && !transition_emit_future && self.pending_prior.is_some();
        TransitionFlags {
            want_fusion,
            has_memory,
            has_prev_action,
            need_null_mem,
            run_null_transition,
            run_transition: run_action || run_null_transition,
            transition_emit_future,
            use_pending_prior_in,
            used_prior: transition_emit_future || use_pending_prior_in,
        }
    }

    /// Enable strictly causal host-side temporal confidence accumulation
    /// ([`TemporalConfidenceFilter`]) on decoded detections.
    pub fn with_temporal_confidence(mut self, cfg: TemporalConfidenceConfig) -> Result<Self> {
        self.temporal_confidence = Some(TemporalConfidenceFilter::new(cfg)?);
        Ok(self)
    }

    /// Enable, reconfigure, or disable (`None`) the attached [`TemporalConfidenceFilter`].
    pub fn set_temporal_confidence(&mut self, cfg: Option<TemporalConfidenceConfig>) -> Result<()> {
        self.temporal_confidence = cfg.map(TemporalConfidenceFilter::new).transpose()?;
        Ok(())
    }

    /// Active [`TemporalConfidenceConfig`], if temporal confidence filtering is attached.
    pub fn temporal_confidence_config(&self) -> Option<&TemporalConfidenceConfig> {
        self.temporal_confidence.as_ref().map(TemporalConfidenceFilter::config)
    }

    /// Reset only the attached [`TemporalConfidenceFilter`] state (if any), leaving world-model
    /// rollout, tracker, and persistence state intact.
    pub fn reset_temporal_confidence(&mut self) {
        if let Some(ref mut filter) = self.temporal_confidence {
            filter.reset();
        }
    }

    /// Strictly causal 1-step-ahead predicted centers (in model input coordinates `image_size`,
    /// matching [`TemporalDetectOutput::tracks`] and [`TemporalDetectOutput::persistent_objects`])
    /// from the attached [`TemporalConfidenceFilter`] for confirmed moving tracks (empty when
    /// disabled).
    pub fn temporal_confidence_predictions(&self) -> Vec<PredictedTrackHint> {
        self.temporal_confidence.as_ref().map_or_else(Vec::new, TemporalConfidenceFilter::active_predictions)
    }

    pub(super) fn step_tracker(
        &mut self,
        reset: bool,
        prev_action_supplied: bool,
        detections: &[Detection],
        anticipated: &[Detection],
        frame_wh: [u32; 2],
    ) -> Vec<TrackedDetection> {
        let Some(ref mut trk) = self.tracker else {
            return Vec::new();
        };
        if reset {
            trk.reset();
        } else if prev_action_supplied {
            // `last_anticipated` was computed under the null action on frame `t - 1`; discard it on
            // action-conditioned steps so Kalman motion is not pulled in a wrong null-action direction.
            trk.clear_anticipated_prior();
        }
        trk.update(detections, anticipated, frame_wh)
    }

    /// Enable or disable GPU [`ForwardPlans`] caching for `detect_next` (perception + dynamics)
    /// and `anticipate`.
    pub fn set_plans_enabled(&self, on: bool) {
        self.plans_enabled.store(on, Ordering::Relaxed);
        self.detect_plans.set_enabled(on);
        self.dynamics_plans.set_enabled(on);
        self.rollout.set_plans_enabled(on);
    }

    /// Reason the last GPU `detect_next` plan recording was declined (perception or dynamics), if any.
    pub fn plan_refusal(&self) -> Option<String> {
        self.detect_plans.refusal().or_else(|| self.dynamics_plans.refusal())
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
            temporal_confidence: self.temporal_confidence.clone(),
            last_source_size: self.last_source_size,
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
        self.temporal_confidence = snap.temporal_confidence;
        self.last_source_size = snap.last_source_size;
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

    fn finalize_host_step(
        &mut self,
        mut out: TemporalDetectOutput,
        lb: Option<Letterbox>,
        source_size: [u32; 2],
        reset_stream_state: bool,
        prev_action_supplied: bool,
    ) -> Result<TemporalDetectOutput> {
        let [model_w, model_h] = self.rollout.omni_model().config().image_size;
        let target_wh = [model_w as u32, model_h as u32];
        let source_size_changed = self.last_source_size.is_some_and(|prev| prev != source_size);
        if let Some(ref mut filter) = self.temporal_confidence {
            if reset_stream_state || source_size_changed {
                filter.reset();
            }
            let _ = filter.update(&mut out.detections, target_wh)?;
        }
        self.last_letterbox = lb;
        self.last_source_size = Some(source_size);
        out.persistent_objects = self
            .persistence
            .as_mut()
            .map(|bank| {
                if reset_stream_state {
                    bank.reset();
                }
                bank.update(&out.detections, out.frame_index, [model_h, model_w])
            })
            .unwrap_or_default();
        out.tracks = self.step_tracker(
            reset_stream_state,
            prev_action_supplied,
            &out.detections,
            &out.anticipated_detections,
            target_wh,
        );
        unmap_detections(&mut out.detections, lb.as_ref());
        unmap_detections(&mut out.anticipated_detections, lb.as_ref());
        Ok(out)
    }

    /// Reset the stream on `initial_frame` (frame 0): detects without a prior, initializes the
    /// rolling context ring, clears any scene-cut history/counters and temporal confidence state,
    /// and (when `emit_anticipated` is `true`) computes the initial `pending_prior` and
    /// `anticipated_detections`.
    pub fn reset(&mut self, initial_frame: &Image, seed: u64) -> Result<TemporalDetectOutput> {
        check_wasm_gpu_readback(self.rollout.device(), "TemporalDetectEngine::reset")?;
        let target_wh = self.rollout.omni_model().config().image_size;
        let (prepared_frame, lb) = prepare_frame_for_policy(
            initial_frame,
            target_wh,
            self.resize_policy,
            "TemporalDetectEngine::reset",
        )?;
        let guard_init = self.cut_guard.prepare_reset(initial_frame)?;
        let out = self.run_cold_start_frame(&prepared_frame, seed, 0, "TemporalDetectEngine::reset")?;
        let out =
            self.finalize_host_step(out, lb, [initial_frame.width, initial_frame.height], true, false)?;
        self.initialized = true;
        self.cut_guard.commit_reset(initial_frame, guard_init);
        Ok(out)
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

        let next_frame_index = self.frame_index + 1;
        let cut_eval = self.cut_guard.evaluate_at(frame, next_frame_index)?;
        if cut_eval.is_cut() {
            let seed = self.rollout.state().seed;
            let out = self.run_cold_start_frame(
                &prepared_frame,
                seed,
                next_frame_index,
                "TemporalDetectEngine::detect_next",
            )?;
            let out = self.finalize_host_step(out, lb, [frame.width, frame.height], true, false)?;
            self.cut_guard.commit(frame, cut_eval);
            return Ok(out);
        }

        let out = if !device.is_cpu()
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
        let out = self.finalize_host_step(
            out,
            lb,
            [frame.width, frame.height],
            false,
            prev_action_tensor.is_some(),
        )?;
        self.cut_guard.commit(frame, cut_eval);
        Ok(out)
    }
}
