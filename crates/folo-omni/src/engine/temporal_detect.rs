//! Real-time streaming temporal object detector ([`TemporalDetectEngine`]) augmented by
//! world-model physics priors ([`FuturePyramid`] + [`crate::PredictiveFusionGate`]) and
//! multi-step future box anticipation ([`TemporalDetectEngine::anticipate`]).

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad, with_autocast};
use folo_data::Image;
use folo_data::world::Action;
use folo_vision::model::HeadMode;
use folo_vision::nms::{Detection, NmsConfig};
use folo_world::{OdeSolver, SampleConfig, symexp_f32};

use crate::error::{OmniError, Result};
use crate::model::{FuturePyramid, OmniPerceptionContext};

use super::OmniModel;
use super::helpers::{
    check_wasm_gpu_readback, done_prob_from_logits, encode_single_frame, ensure_tight_dense,
    future_pyramid_pixel_hw,
};
use super::rollout::{OmniRolloutEngine, OmniRolloutState};
use super::sampler::sample_next_frame_omni;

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
    /// [`FuturePyramid`] with zero pixel re-encoding.
    pub anticipated_detections: Vec<Detection>,
    /// Predicted scalar reward for the next transition (if reward/done head is enabled).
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

struct PriorStepOut {
    future_pyramid: Option<FuturePyramid>,
    anticipated_detections: Vec<Detection>,
    reward: Option<f32>,
    done_prob: Option<f32>,
}

/// Real-time streaming object detector augmented by world-model physics priors and multi-step
/// future box anticipation over any [`OmniModel`].
///
/// Defaults to a fast 1-step Euler [`SampleConfig`] with `deterministic_init = true` for crisp,
/// deterministic temporal priors, and supports toggling `use_predictive_fusion` for clean A/B
/// benchmarking of temporal fusion vs single-frame detection on the exact same model and stream.
pub struct TemporalDetectEngine<M: OmniModel> {
    rollout: OmniRolloutEngine<M>,
    nms: NmsConfig,
    iou_alpha: f32,
    use_predictive_fusion: bool,
    pending_prior: Option<FuturePyramid>,
    prev_n3: Option<Tensor>,
    initialized: bool,
    frame_index: u64,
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
            pending_prior: None,
            prev_n3: None,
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

    /// Most recently predicted [`FuturePyramid`] waiting to fuse into the next observed frame.
    pub fn pending_prior(&self) -> Option<&FuturePyramid> {
        self.pending_prior.as_ref()
    }

    /// Reset the stream on `initial_frame` (frame 0): detects without a prior, initializes the
    /// rolling context ring, and computes the initial `pending_prior` and `anticipated_detections`.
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

            let pyr = omni.encoder.forward(&frame_latent)?;
            let neck_raw = omni.neck.forward(&pyr)?;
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
            let cached_ctx = if omni.object_prior.is_some() {
                let cls_maps =
                    if eval_o2o { omni.detect_head.forward_cls_maps_only(&neck_raw)? } else { cls_maps_det };
                let [cls3, cls4, cls5] = cls_maps;
                let delta_n3 =
                    Tensor::zeros_with(neck_raw.n3.dims(), neck_raw.n3.dtype(), neck_raw.n3.device())?;
                Some(OmniPerceptionContext {
                    n3: neck_raw.n3.clone(),
                    n4: neck_raw.n4.clone(),
                    n5: neck_raw.n5.clone(),
                    s3: cls3.sigmoid()?,
                    s4: cls4.sigmoid()?,
                    s5: cls5.sigmoid()?,
                    delta_n3,
                    scene_vec: pyr.scene_vec,
                })
            } else {
                None
            };
            self.rollout.reset_tensor(init_ctx, Some(seed))?;

            let prior_out = self.compute_next_prior(cached_ctx.as_ref(), false)?;

            self.pending_prior = prior_out.future_pyramid.clone();
            self.rollout.state_mut().last_future = prior_out.future_pyramid;
            self.prev_n3 = Some(ensure_tight_dense(&neck_raw.n3)?);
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
    /// previous frame into `frame`):
    ///
    /// 1. Encodes `frame` to `[-1, 1]` (or latent via `codec`).
    /// 2. Runs vision detection fused with `pending_prior` when `use_predictive_fusion` and
    ///    `predictive_gate` are enabled (always using eval/inference head semantics).
    /// 3. Advances the rolling context & action history with the REAL observed frame & `prev_action`.
    /// 4. Runs one fast dynamics prior step (`emit_future = true`), reusing the already-computed
    ///    current-frame features to produce `next_prior`, `anticipated_detections`, `reward`, and
    ///    `done_prob`.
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
        let dtype = self.rollout.dtype();
        check_wasm_gpu_readback(device, "TemporalDetectEngine::detect_next")?;

        let frame_latent = encode_single_frame(
            self.rollout.model(),
            frame,
            device,
            dtype,
            "TemporalDetectEngine::detect_next",
        )?;

        // Validate `prev_action` upfront before mutating any state.
        let context_len = self.rollout.model().config().context_len;
        let use_history = self.rollout.model().supports_action_history() && context_len > 1;
        let prev_action_tensor = match prev_action {
            Some(act) => Some(self.rollout.prepare_action_tensor(act, use_history)?),
            None => None,
        };

        let _ng = no_grad();
        with_autocast(false, || -> Result<TemporalDetectOutput> {
            let omni = self.rollout.omni_model();
            let [img_w, img_h] = omni.config().image_size;
            let pixel_hw = [img_h, img_w];

            // 1. Encode current frame ONCE.
            let pyr = omni.encoder.forward(&frame_latent)?;
            let neck_raw = omni.neck.forward(&pyr)?;

            // 2. Optionally fuse `pending_prior` via `PredictiveFusionGate`.
            let (neck_for_det, used_prior) =
                match (self.use_predictive_fusion, &omni.predictive_gate, &self.pending_prior) {
                    (true, Some(gate), Some(prior)) => (gate.forward(&neck_raw, prior)?, true),
                    _ => (neck_raw.clone(), false),
                };

            let (head, cls_maps_det) =
                omni.detect_head.forward_with_cls_maps_mode(&neck_for_det, pixel_hw, true)?;
            let detections = head.detections(&self.nms, self.iou_alpha)?.pop().unwrap_or_default();

            // 3. Build cached `OmniPerceptionContext` reusing `neck_raw` and `pyr.scene_vec`
            //    with ZERO redundant encoder or neck passes!
            let eval_o2o =
                omni.detect_head.head_mode() == HeadMode::O2o && omni.detect_head.o2o_cls.is_some();
            let cached_ctx = if omni.object_prior.is_some() {
                let cls_maps = if !used_prior && !eval_o2o {
                    cls_maps_det
                } else {
                    omni.detect_head.forward_cls_maps_only(&neck_raw)?
                };
                let [cls3, cls4, cls5] = cls_maps;
                let delta_n3 = if context_len >= 2 {
                    match &self.prev_n3 {
                        Some(prev) => neck_raw.n3.sub(prev)?,
                        None => {
                            Tensor::zeros_with(neck_raw.n3.dims(), neck_raw.n3.dtype(), neck_raw.n3.device())?
                        }
                    }
                } else {
                    Tensor::zeros_with(neck_raw.n3.dims(), neck_raw.n3.dtype(), neck_raw.n3.device())?
                };
                Some(OmniPerceptionContext {
                    n3: neck_raw.n3.clone(),
                    n4: neck_raw.n4.clone(),
                    n5: neck_raw.n5.clone(),
                    s3: cls3.sigmoid()?,
                    s4: cls4.sigmoid()?,
                    s5: cls5.sigmoid()?,
                    delta_n3,
                    scene_vec: pyr.scene_vec,
                })
            } else {
                None
            };

            // 4. Advance rolling context & action history with the REAL observed frame & action.
            let c_z = self.rollout.model().codec().latent_channels();
            let next_context = if context_len > 1 {
                let tail = self.rollout.state().context.narrow(1, c_z, c_z * (context_len - 1))?;
                ensure_tight_dense(&Tensor::cat(&[tail, frame_latent], 1)?)?
            } else {
                ensure_tight_dense(&frame_latent)?
            };
            let next_action_history = if use_history {
                let step_tok = match prev_action_tensor {
                    Some(t) => t,
                    None => self.rollout.null_action_step_tensor(true)?,
                };
                let tail = self.rollout.state().action_history.narrow(1, 1, context_len - 1)?;
                ensure_tight_dense(&Tensor::cat(&[tail, step_tok], 1)?)?
            } else {
                self.rollout.state().action_history.clone()
            };

            {
                let st = self.rollout.state_mut();
                st.context = next_context;
                st.action_history = next_action_history;
                st.step += 1;
            }

            // 5. Run one fast dynamics prior step (`emit_future = true`) reusing `cached_ctx`.
            let prior_out = self.compute_next_prior(cached_ctx.as_ref(), true)?;

            self.pending_prior = prior_out.future_pyramid.clone();
            self.rollout.state_mut().last_future = prior_out.future_pyramid;
            self.prev_n3 = Some(ensure_tight_dense(&neck_raw.n3)?);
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
                let reward = step.reward()?;
                let done_prob = step.done_prob()?;
                out.push(AnticipatedStep { horizon: idx + 1, detections, reward, done_prob });
            }
            Ok(out)
        })();

        // Always restore live state untouched (transactional).
        let _ = self.rollout.restore_state(&saved);
        res
    }

    fn compute_next_prior(
        &mut self,
        cached_ctx: Option<&OmniPerceptionContext>,
        advance_memory: bool,
    ) -> Result<PriorStepOut> {
        let cfg = *self.rollout.sample_config();
        let device = self.rollout.device();
        let dtype = self.rollout.dtype();
        let c_z = self.rollout.model().codec().latent_channels();
        let context_len = self.rollout.model().config().context_len;
        let use_history = self.rollout.model().supports_action_history() && context_len > 1;
        let (_, _, h, w) = self.rollout.state().context.dims4()?;

        let z0 = if cfg.deterministic_init {
            Tensor::zeros_with([1, c_z, h, w], dtype, device)?
        } else {
            let st = self.rollout.state();
            let mut rng = Rng::seed(folo_data::mix_seed(&[st.seed, st.philox_counter, 0x5445_4D50]));
            Tensor::randn_on([1, c_z, h, w], 0.0, 1.0, dtype, device, &mut rng)?
        };

        let null_step = self.rollout.null_action_step_tensor(use_history)?;
        let full_action = if use_history {
            let tail = self.rollout.state().action_history.narrow(1, 1, context_len - 1)?;
            Tensor::cat(&[tail, null_step], 1)?
        } else {
            null_step
        };

        let sampled = sample_next_frame_omni(
            self.rollout.model(),
            &self.rollout.state().context,
            &full_action,
            &z0,
            self.rollout.state().memory.as_ref(),
            cached_ctx,
            &cfg,
            true,
        )?;

        if advance_memory && let Some(next_mem) = sampled.memory {
            let next_mem = if next_mem.dtype() == dtype { next_mem } else { next_mem.to_dtype(dtype)? };
            self.rollout.state_mut().memory = Some(ensure_tight_dense(&next_mem)?);
        }
        self.rollout.state_mut().philox_counter += 1;

        let anticipated_detections = match &sampled.future_pyramid {
            Some(fp) => {
                let omni = self.rollout.omni_model();
                let input_hw = future_pyramid_pixel_hw(fp, omni)?;
                let head = omni.decode_future_head_eval(fp, input_hw)?;
                head.detections(&self.nms, self.iou_alpha)?.pop().unwrap_or_default()
            }
            None => Vec::new(),
        };

        let reward = match &sampled.reward {
            Some(t) => {
                let v = t.to_dtype(DType::F32)?.to_device(Device::Cpu)?.to_vec::<f32>()?;
                Some(symexp_f32(v.first().copied().unwrap_or(0.0)))
            }
            None => None,
        };
        let done_prob = match &sampled.done_logits {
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

        Ok(PriorStepOut { future_pyramid: sampled.future_pyramid, anticipated_detections, reward, done_prob })
    }
}
