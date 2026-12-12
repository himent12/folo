//! Real-time streaming temporal object detector ([`TemporalDetectEngine`]) augmented by
//! world-model physics priors ([`FuturePyramid`] + [`crate::PredictiveFusionGate`]) and
//! multi-step future box anticipation ([`TemporalDetectEngine::anticipate`]).
//!
//! On GPU, hot streaming frames compile into a single cached [`folo_gpu::ForwardPlans::run_many`]
//! command list (with decoder-skipping action transitions, velocity-skipping 1-step prior
//! evaluation, in-plan `Tensor::detect_candidates`, and one batched `folo_gpu::download_many`
//! readback for detections, anticipated boxes, reward, and termination probability).

mod gpu_plan;

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad, with_autocast};
use folo_data::Image;
use folo_data::world::Action;
use folo_gpu::ForwardPlans;
use folo_vision::model::HeadMode;
use folo_vision::nms::{Detection, NmsConfig};
use folo_world::{OdeSolver, SampleConfig, symexp_f32};

use crate::error::{OmniError, Result};
use crate::model::{FuturePyramid, OmniPerceptionContext, PreparedObjectPrior};

use super::OmniModel;
use super::helpers::{
    PreparedPriorTag, PrevN3Tag, check_wasm_gpu_readback, done_prob_from_logits, encode_single_frame,
    ensure_tight_dense, future_pyramid_pixel_hw, make_prepared_prior_tag,
};
use super::rollout::{OmniRolloutEngine, OmniRolloutState};
use super::sampler::sample_next_frame_omni_prepared_opts;

/// Whether the 1-step velocity-skipping prior shortcut (`predict_prior_and_reward_only`) matches
/// [`sample_next_frame_omni_prepared`] bit-for-bit: only when `num_steps == 1`, CFG is disabled,
/// and the solver's final conditioned evaluation happens at `(z0, t = 0)` (`Euler` or `Heun`, NOT
/// `Midpoint` whose `is_last_step` evaluation occurs at `(x_mid, t = 0.5)`).
#[inline]
pub(super) fn can_use_one_step_prior_shortcut(cfg: &SampleConfig) -> bool {
    cfg.num_steps == 1 && !cfg.uses_cfg() && matches!(cfg.solver, OdeSolver::Euler | OdeSolver::Heun)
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

pub(super) struct PriorStepOut {
    pub future_pyramid: Option<FuturePyramid>,
    pub next_memory: Option<Tensor>,
    pub anticipated_detections: Vec<Detection>,
    pub reward: Option<f32>,
    pub done_prob: Option<f32>,
}

/// Real-time streaming object detector augmented by world-model physics priors and multi-step
/// future box anticipation over any [`OmniModel`].
///
/// Defaults to a fast 1-step Euler [`SampleConfig`] with `deterministic_init = true` for crisp,
/// deterministic temporal priors, and supports toggling `use_predictive_fusion` (for clean A/B
/// benchmarking) and `emit_anticipated` (skipping speculative null-action future decoding when
/// callers supply known `prev_action` and only need current detections).
pub struct TemporalDetectEngine<M: OmniModel> {
    pub(super) rollout: OmniRolloutEngine<M>,
    pub(super) nms: NmsConfig,
    pub(super) iou_alpha: f32,
    pub(super) use_predictive_fusion: bool,
    pub(super) emit_anticipated: bool,
    pub(super) emit_reward_done: bool,
    pub(super) detect_plans: ForwardPlans,
    pub(super) plans_enabled: AtomicBool,
    pub(super) slot_masks: HashMap<(gpu_plan::TemporalPlanKey, usize, usize), u16>,
    pub(super) pending_prior: Option<FuturePyramid>,
    pub(super) pending_null_memory: Option<Tensor>,
    pub(super) prev_n3: Option<Tensor>,
    pub(super) prev_n3_tag: Option<PrevN3Tag>,
    pub(super) prev_prepared_prior: Option<PreparedObjectPrior>,
    pub(super) prev_prepared_prior_tag: Option<PreparedPriorTag>,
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
        if !iou_alpha.is_finite() || !(0.0..=1.0).contains(&iou_alpha) {
            return Err(OmniError::Invalid(format!(
                "TemporalDetectEngine: iou_alpha must be finite and in [0.0, 1.0], got {iou_alpha}"
            )));
        }
        let rollout = OmniRolloutEngine::new(model, sample_cfg, 0)?;
        Ok(Self {
            rollout,
            nms,
            iou_alpha,
            use_predictive_fusion: true,
            emit_anticipated: true,
            emit_reward_done: true,
            detect_plans: ForwardPlans::new(),
            plans_enabled: AtomicBool::new(true),
            slot_masks: HashMap::new(),
            pending_prior: None,
            pending_null_memory: None,
            prev_n3: None,
            prev_n3_tag: None,
            prev_prepared_prior: None,
            prev_prepared_prior_tag: None,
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
        if !iou_alpha.is_finite() || !(0.0..=1.0).contains(&iou_alpha) {
            return Err(OmniError::Invalid(format!(
                "TemporalDetectEngine::set_iou_alpha: iou_alpha must be finite and in [0.0, 1.0], got {iou_alpha}"
            )));
        }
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

    /// Builder-style toggle for `use_predictive_fusion`.
    pub fn with_predictive_fusion(mut self, on: bool) -> Self {
        self.use_predictive_fusion = on;
        self
    }

    /// Whether speculative null-action next-frame anticipation (`anticipated_detections`, `reward`,
    /// `done_prob`, and `pending_prior`) is computed on each frame (default `true`).
    pub fn emit_anticipated(&self) -> bool {
        self.emit_anticipated
    }

    /// Toggle speculative null-action next-frame anticipation.
    ///
    /// When `false`, streaming detectors that supply known `prev_action` on `detect_next` skip the
    /// speculative null-action dynamics + future-head pass completely while keeping action-conditioned
    /// temporal fusion (`use_predictive_fusion`) and `SpatialMemoryCell` updates bit-identical.
    pub fn set_emit_anticipated(&mut self, on: bool) {
        self.emit_anticipated = on;
    }

    /// Builder-style toggle for `emit_anticipated`.
    pub fn with_emit_anticipated(mut self, on: bool) -> Self {
        self.emit_anticipated = on;
        self
    }

    /// Whether reward and termination probability (`reward`, `done_prob`) are computed during
    /// speculative next-frame anticipation on [`Self::reset`] and [`Self::detect_next`]
    /// (default `true`).
    pub fn emit_reward_done(&self) -> bool {
        self.emit_reward_done
    }

    /// Toggle reward/done head evaluation during streaming detection.
    ///
    /// When `false` (and `emit_anticipated == true`), 1-step Euler/Heun prior prediction skips
    /// the entire 4-level UNet upsampling decoder and [`crate::OmniRewardDoneHead`], producing
    /// bit-identical `detections`, `anticipated_detections`, and recurrent memory while setting
    /// `reward = None` and `done_prob = None`.
    pub fn set_emit_reward_done(&mut self, on: bool) {
        self.emit_reward_done = on;
    }

    /// Builder-style toggle for `emit_reward_done`.
    pub fn with_emit_reward_done(mut self, on: bool) -> Self {
        self.emit_reward_done = on;
        self
    }

    /// Enable or disable GPU [`ForwardPlans`] caching for `detect_next` and `anticipate` (enabled by default).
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

    /// Reset the stream on `initial_frame` (frame 0): detects without a prior, initializes the
    /// rolling context ring, and (when `emit_anticipated` is `true`) computes the initial
    /// `pending_prior` and `anticipated_detections`.
    pub fn reset(&mut self, initial_frame: &Image, seed: u64) -> Result<TemporalDetectOutput> {
        let device = self.rollout.device();
        let dtype = self.rollout.dtype();
        check_wasm_gpu_readback(device, "TemporalDetectEngine::reset")?;

        let frame_latent = encode_single_frame(
            self.rollout.model(),
            initial_frame,
            device,
            dtype,
            "TemporalDetectEngine::reset",
        )?;

        let _ng = no_grad();
        with_autocast(false, || -> Result<TemporalDetectOutput> {
            let omni = self.rollout.omni_model();
            let [img_w, img_h] = omni.config().image_size;
            let pixel_hw = [img_h, img_w];

            let pyr = omni.encoder.forward_neck_inputs(&frame_latent)?;
            let neck_raw = omni.neck.forward_from_inputs(&pyr)?;
            let scene_vec = pyr.scene_vec;
            drop((pyr.s2, pyr.p3, pyr.p4, pyr.p5));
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

            let eval_o2o =
                omni.detect_head.head_mode() == HeadMode::O2o && omni.detect_head.o2o_cls.is_some();
            let prepared_prior = if omni.object_prior.is_some() {
                let cls_maps =
                    if eval_o2o { omni.detect_head.forward_cls_maps_only(&neck_raw)? } else { cls_maps_det };
                let [cls3, cls4, cls5] = cls_maps;
                let delta_n3 =
                    Tensor::zeros_with(neck_raw.n3.dims(), neck_raw.n3.dtype(), neck_raw.n3.device())?;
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
                omni.prepare_object_prior(
                    &ctx,
                    self.emit_anticipated && self.emit_reward_done && omni.dynamics.has_reward_done(),
                )?
            } else {
                None
            };
            let next_prev_n3 = if omni.object_prior.is_some() && context_len >= 2 {
                Some(ensure_tight_dense(&neck_raw.n3)?)
            } else {
                None
            };
            let mut candidate_state =
                self.rollout.build_reset_state_with_prev_n3(init_ctx, Some(seed), next_prev_n3.clone())?;
            let prior_out = if self.emit_anticipated {
                let po = self.compute_next_prior(&candidate_state, prepared_prior.as_ref())?;
                candidate_state.last_future = po.future_pyramid.clone();
                candidate_state.philox_counter += 1;
                po
            } else {
                PriorStepOut {
                    future_pyramid: None,
                    next_memory: None,
                    anticipated_detections: Vec::new(),
                    reward: None,
                    done_prob: None,
                }
            };

            let stored_prior = match prepared_prior {
                Some(p) => Some(PreparedObjectPrior {
                    spatial: ensure_tight_dense(&p.spatial)?,
                    cond: ensure_tight_dense(&p.cond)?,
                    grounding: None,
                }),
                None => None,
            };

            // Atomic commit after all fallible operations succeed (transactional on error).
            *self.rollout.state_mut() = candidate_state;
            self.pending_prior = prior_out.future_pyramid;
            self.pending_null_memory = prior_out.next_memory;
            self.prev_n3_tag =
                next_prev_n3.as_ref().map(|_| self.rollout.make_prev_n3_tag(&self.rollout.state().context));
            self.prev_n3 = next_prev_n3;
            self.prev_prepared_prior_tag = stored_prior
                .as_ref()
                .map(|_| make_prepared_prior_tag(&self.rollout.state().context, self.rollout.omni_model()));
            self.prev_prepared_prior = stored_prior;
            self.frame_index = 0;
            self.initialized = true;

            Ok(TemporalDetectOutput {
                frame_index: 0,
                detections,
                anticipated_detections: prior_out.anticipated_detections,
                reward: prior_out.reward,
                done_prob: prior_out.done_prob,
                used_prior: false,
            })
        })
    }

    /// Process the next real observed `frame` (with optional `prev_action` that led from the
    /// previous frame into `frame`).
    pub fn detect_next(
        &mut self,
        frame: &Image,
        prev_action: Option<&Action>,
    ) -> Result<TemporalDetectOutput> {
        if !self.initialized {
            return Err(OmniError::Invalid(
                "TemporalDetectEngine::detect_next: call reset(initial_frame, seed) first".into(),
            ));
        }
        let device = self.rollout.device();
        check_wasm_gpu_readback(device, "TemporalDetectEngine::detect_next")?;

        // Validate `frame` dimensions and `prev_action` upfront before mutating any state.
        let [ew, eh] = self.rollout.model().config().image_size;
        if frame.width != ew || frame.height != eh {
            return Err(OmniError::Invalid(format!(
                "TemporalDetectEngine::detect_next: frame resolution {}x{} does not match model image_size {ew}x{eh}",
                frame.width, frame.height
            )));
        }
        let context_len = self.rollout.model().config().context_len;
        let use_history = self.rollout.model().supports_action_history() && context_len > 1;
        let prev_action_tensor = match prev_action {
            Some(act) => Some(self.rollout.prepare_action_tensor(act, use_history)?),
            None => None,
        };

        // Fast GPU unified ForwardPlans path (single command list + single download_many readback).
        if !device.is_cpu()
            && self.plans_enabled.load(Ordering::Relaxed)
            && crate::model::fast_infer::can_use_gpu_candidate_decode(
                device,
                &self.nms,
                self.iou_alpha,
                &self.rollout.omni_model().detect_head,
            )
            && let Some(out) = self.detect_next_gpu_planned(frame, prev_action_tensor.as_ref())?
        {
            return Ok(out);
        }

        self.detect_next_eager(frame, prev_action_tensor.as_ref())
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

            // 1. Encode current frame ONCE (dropping dead s0/s1 immediately).
            let pyr = omni.encoder.forward_neck_inputs(&frame_latent)?;
            let neck_raw = omni.neck.forward_from_inputs(&pyr)?;
            let scene_vec = pyr.scene_vec;
            drop((pyr.s2, pyr.p3, pyr.p4, pyr.p5));

            // 2. Stage action history and run decoder-skipping causal transition when needed.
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

            // 3. Optionally fuse prior via PredictiveFusionGate and detect.
            let active_prior = action_prior.as_ref().or(self.pending_prior.as_ref());
            let (neck_for_det, used_prior) = match (want_fusion, &omni.predictive_gate, active_prior) {
                (true, Some(gate), Some(prior)) => (gate.forward(&neck_raw, prior)?, true),
                _ => (neck_raw.clone(), false),
            };

            let (head, cls_maps_det) =
                omni.detect_head.forward_with_cls_maps_mode(&neck_for_det, pixel_hw, true)?;
            let detections = head.detections(&self.nms, self.iou_alpha)?.pop().unwrap_or_default();

            // 4. Build PreparedObjectPrior ONCE reusing `neck_raw` and `scene_vec`.
            let resolved_prev_n3 = self.resolve_prev_n3(&prev_state.context)?;
            let eval_o2o =
                omni.detect_head.head_mode() == HeadMode::O2o && omni.detect_head.o2o_cls.is_some();
            let prepared_prior = if omni.object_prior.is_some() {
                let cls_maps = if !used_prior && !eval_o2o {
                    cls_maps_det
                } else {
                    omni.detect_head.forward_cls_maps_only(&neck_raw)?
                };
                let [cls3, cls4, cls5] = cls_maps;
                let delta_n3 = if context_len >= 2 {
                    match &resolved_prev_n3 {
                        Some(prev) => neck_raw.n3.sub(prev)?,
                        None => {
                            Tensor::zeros_with(neck_raw.n3.dims(), neck_raw.n3.dtype(), neck_raw.n3.device())?
                        }
                    }
                } else {
                    Tensor::zeros_with(neck_raw.n3.dims(), neck_raw.n3.dtype(), neck_raw.n3.device())?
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
                omni.prepare_object_prior(
                    &ctx,
                    self.emit_anticipated && self.emit_reward_done && omni.dynamics.has_reward_done(),
                )?
            } else {
                None
            };

            // 5. Stage next rollout state transactionally.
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
            let mut candidate_state = OmniRolloutState {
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

            // 6. Speculative next-frame prior (skipped cleanly when `emit_anticipated == false`).
            let prior_out = if self.emit_anticipated {
                let po = self.compute_next_prior(&candidate_state, prepared_prior.as_ref())?;
                candidate_state.last_future = po.future_pyramid.clone();
                candidate_state.philox_counter += 1;
                po
            } else {
                PriorStepOut {
                    future_pyramid: None,
                    next_memory: None,
                    anticipated_detections: Vec::new(),
                    reward: None,
                    done_prob: None,
                }
            };

            let next_prev_n3 = if omni.object_prior.is_some() && context_len >= 2 {
                Some(ensure_tight_dense(&neck_raw.n3)?)
            } else {
                None
            };
            let stored_prior = match prepared_prior {
                Some(p) => Some(PreparedObjectPrior {
                    spatial: ensure_tight_dense(&p.spatial)?,
                    cond: ensure_tight_dense(&p.cond)?,
                    grounding: None,
                }),
                None => None,
            };

            // 7. Atomic commit.
            *self.rollout.state_mut() = candidate_state;
            self.pending_prior = prior_out.future_pyramid;
            self.pending_null_memory = prior_out.next_memory;
            self.prev_n3_tag =
                next_prev_n3.as_ref().map(|_| self.rollout.make_prev_n3_tag(&self.rollout.state().context));
            self.prev_n3 = next_prev_n3;
            self.prev_prepared_prior_tag = stored_prior
                .as_ref()
                .map(|_| make_prepared_prior_tag(&self.rollout.state().context, self.rollout.omni_model()));
            self.prev_prepared_prior = stored_prior;
            self.frame_index += 1;

            Ok(TemporalDetectOutput {
                frame_index: self.frame_index,
                detections,
                anticipated_detections: prior_out.anticipated_detections,
                reward: prior_out.reward,
                done_prob: prior_out.done_prob,
                used_prior,
            })
        })
    }

    /// Fork live state O(1), roll out `actions.len()` imagined future steps, decode
    /// [`FuturePyramid`] detections at every horizon `h = 1..=H`, and restore the live state
    /// completely untouched (even on error).
    pub fn anticipate(&mut self, actions: &[Action]) -> Result<Vec<AnticipatedStep>> {
        if !self.initialized {
            return Err(OmniError::Invalid(
                "TemporalDetectEngine::anticipate: call reset(initial_frame, seed) first".into(),
            ));
        }
        check_wasm_gpu_readback(self.rollout.device(), "TemporalDetectEngine::anticipate")?;

        let saved = self.rollout.fork_state();
        let res = (|| -> Result<Vec<AnticipatedStep>> {
            let mut out = Vec::with_capacity(actions.len());
            for (idx, act) in actions.iter().enumerate() {
                let step = self.rollout.step(act)?;
                let detections =
                    step.anticipated_detections(self.rollout.omni_model(), &self.nms, self.iou_alpha)?;
                let (reward, done_prob) = step.reward_and_done_prob()?;
                out.push(AnticipatedStep { horizon: idx + 1, detections, reward, done_prob });
            }
            Ok(out)
        })();

        // Always restore live state untouched (transactional).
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
        let mut n3 = omni.encode_frame_n3(&c_last)?;
        let dtype = self.rollout.dtype();
        if n3.dtype() != dtype {
            n3 = n3.to_dtype(dtype)?;
        }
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
        let valid_state_prev_n3 = if prev_state.prev_n3.is_some()
            && prev_state.prev_n3_tag == Some(self.rollout.make_prev_n3_tag(prev_context))
        {
            prev_state.prev_n3.as_ref()
        } else {
            None
        };
        let pctx = omni.extract_perception_context_with_prev_n3(prev_context, valid_state_prev_n3)?;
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
        let next_mem = match (prev_memory.is_some(), mem_out) {
            (true, Some(m)) => {
                let m = if m.dtype() == dtype { m } else { m.to_dtype(dtype)? };
                Some(ensure_tight_dense(&m)?)
            }
            (true, None) => {
                return Err(OmniError::Invalid(
                    "TemporalDetectEngine::detect_next: stateful model omitted memory_out during memory transition"
                        .into(),
                ));
            }
            (false, _) => None,
        };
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
            let tail = state.action_history.narrow(1, 1, context_len - 1)?;
            Tensor::cat(&[tail, null_step], 1)?
        } else {
            null_step
        };

        let compute_rd = self.emit_reward_done && self.rollout.omni_model().dynamics.has_reward_done();
        let (future_pyramid, mem_out, reward_t, done_t) = if can_use_one_step_prior_shortcut(&cfg) {
            let t0 = Tensor::zeros_with([1], dtype, device)?;
            let tau_val = if cfg.context_noise_level == 0.0 { 0.0 } else { cfg.context_noise_level };
            let tau = Tensor::full_with([1], tau_val as f64, dtype, device)?;
            let po = self.rollout.omni_model().predict_prior_and_reward_only(
                &z0,
                &state.context,
                &t0,
                &tau,
                &full_action,
                state.memory.as_ref(),
                prepared_prior,
                compute_rd,
            )?;
            (Some(po.future_pyramid), po.memory_out, po.reward, po.done_logits)
        } else {
            let sampled = sample_next_frame_omni_prepared_opts(
                self.rollout.model(),
                &state.context,
                &full_action,
                &z0,
                state.memory.as_ref(),
                prepared_prior,
                &cfg,
                true,
                compute_rd,
            )?;
            (sampled.future_pyramid, sampled.memory, sampled.reward, sampled.done_logits)
        };

        let next_memory = match (state.memory.is_some(), mem_out) {
            (true, Some(m)) => {
                let m = if m.dtype() == dtype { m } else { m.to_dtype(dtype)? };
                Some(ensure_tight_dense(&m)?)
            }
            (true, None) => {
                return Err(OmniError::Invalid(
                    "TemporalDetectEngine: stateful model omitted memory_out during prior step".into(),
                ));
            }
            (false, _) => None,
        };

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

        let (reward, done_prob) = download_reward_and_done(reward_t.as_ref(), done_t.as_ref())?;

        Ok(PriorStepOut { future_pyramid, next_memory, anticipated_detections, reward, done_prob })
    }
}

fn download_reward_and_done(
    reward_t: Option<&Tensor>,
    done_t: Option<&Tensor>,
) -> Result<(Option<f32>, Option<f32>)> {
    if let (Some(r), Some(d)) = (reward_t, done_t)
        && !r.device().is_cpu()
        && r.device() == d.device()
        && let Some(ctx) = folo_gpu::context_for(r.device())
    {
        let mut host = folo_gpu::download_many(&ctx, &[r, d])?;
        let dv = crate::model::fast_infer::host_tensor_to_f32_vec(&host.pop().expect("done"))?;
        let rv = crate::model::fast_infer::host_tensor_to_f32_vec(&host.pop().expect("reward"))?;
        if dv.len() != 2 {
            return Err(OmniError::Invalid(format!(
                "TemporalDetectEngine: done_logits expected 2 values, got {}",
                dv.len()
            )));
        }
        return Ok((
            Some(symexp_f32(rv.first().copied().unwrap_or(0.0))),
            Some(done_prob_from_logits(dv[0], dv[1])?),
        ));
    }
    let reward = match reward_t {
        Some(t) => {
            let v = t.to_dtype(DType::F32)?.to_device(Device::Cpu)?.to_vec::<f32>()?;
            Some(symexp_f32(v.first().copied().unwrap_or(0.0)))
        }
        None => None,
    };
    let done_prob = match done_t {
        Some(t) => {
            let v = t.to_dtype(DType::F32)?.to_device(Device::Cpu)?.to_vec::<f32>()?;
            if v.len() != 2 {
                return Err(OmniError::Invalid(format!(
                    "TemporalDetectEngine: done_logits expected 2 values, got {}",
                    v.len()
                )));
            }
            Some(done_prob_from_logits(v[0], v[1])?)
        }
        None => None,
    };
    Ok((reward, done_prob))
}
