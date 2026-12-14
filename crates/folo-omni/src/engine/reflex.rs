//! Ultra-low-latency 60+ Hz single-plan reflex runtime ([`OmniReflexRunner`]) for [`OmniModel`].
//!
//! Designed for dual-rate **System-1 / System-2** real-time control loops:
//! - **System 1 (60–200+ Hz reflex frames):** Runs pure single-pass perception (`encoder -> neck`),
//!   optional cached [`PredictiveFusionGate`] blending (reusing a [`FuturePyramid`] supplied by a
//!   slower background or strided System-2 pass), [`crate::OmniDetectHead`] + GPU candidate decoding,
//!   and optional [`OmniActorCritic`] feature extraction + Q/policy evaluation inside **one** cached
//!   [`folo_gpu::ForwardPlans::run_many`] command list and **one** [`folo_gpu::download_many`]
//!   readback — with **zero dynamics UNet evaluations** and **zero duplicate encoder passes**.
//! - **System 2 (strided/async 4–10 Hz world-model ticks):** Periodically refreshes
//!   [`FuturePyramid`] and recurrent spatial `memory` via [`super::TemporalDetectEngine`] and pushes
//!   the new tensor handles into [`OmniReflexRunner::set_world_prior`] with zero copies.

use std::sync::atomic::{AtomicBool, Ordering};

use folo_core::backend::DETECT_RECORD_WORDS;
use folo_core::{DType, Device, Tensor, no_grad, with_autocast};
use folo_data::Image;
use folo_gpu::ForwardPlans;
use folo_vision::model::HeadMode;
use folo_vision::nms::{Detection, NmsConfig};
use folo_vision::track::TrackedDetection;

use crate::error::{OmniError, Result, check_prob_f32, ensure_omni};
use crate::model::fast_infer::{
    cached_omni_anchors_tensor, can_use_gpu_candidate_decode, decode_cands_with_tail,
    gpu_detect_candidates_in_plan, host_tensor_to_f32_vec, rgb8_u8_to_neg_one_gpu, slice_candidate_prefix,
    upload_rgb8_image_gpu, validated_total_anchors_for_hw,
};
use crate::model::ops::match_dtype;
use crate::model::{FoloOmniModel, FuturePyramid, OmniNeckFeatures, each_module_tensor};
use crate::rl::features::{extract_rl_features_from_parts, geospatial_static_externals, policy_class_map};
use crate::rl::{OmniActorCritic, OmniActorCriticConfig, OmniCriticAgg, OmniPolicyDist, OmniRlFeatureMode};

use super::helpers::{canonical_f32_bits, check_wasm_gpu_readback, encode_single_frame, ensure_tight_dense};
use super::preprocess::{OmniResizePolicy, prepare_frame_for_policy, unmap_detections};
use super::tracker::{OmniTrackConfig, OmniTracker};
use super::{OmniModel, map_future_pyramid, push_opt_input};

type ReflexPlanKey = [u64; 16];

/// Output of one zero-dynamics single-pass reflex step from [`OmniReflexRunner::step`].
#[derive(Debug, Clone)]
pub struct ReflexOutput {
    /// 0-based monotonically increasing reflex frame counter (reset by [`OmniReflexRunner::reset`]).
    pub frame_index: u64,
    /// Current-frame detections decoded with eval/inference head semantics.
    pub detections: Vec<Detection>,
    /// Optional action scores emitted by [`OmniActorCritic`] in the exact same GPU plan:
    /// - `Q(s, a)` (`[A]`) when `is_q_values == true`,
    /// - discrete `log pi(a|s)` (`[A]`) or continuous `tanh(mean)` (`[D]`) when `is_q_values == false`.
    pub policy_scores: Option<Vec<f32>>,
    /// Optional scalar state value `V(s)` when evaluating state-value critics. Absent in actor-only mode.
    pub state_value: Option<f32>,
    /// `true` when `policy_scores` holds distributional `Q(s, a)` values from a Q-critic ensemble.
    pub is_q_values: bool,
    /// `true` iff a cached [`FuturePyramid`] was fused via [`crate::PredictiveFusionGate`].
    pub used_prior: bool,
    /// `true` iff this frame executed on the cached GPU [`ForwardPlans`] single-plan path.
    pub used_plan: bool,
    /// Persistent multi-object tracks (empty when tracking is disabled).
    pub tracks: Vec<TrackedDetection>,
}

/// Zero-weight-duplication, single-plan 60+ Hz reflex runner borrowing `&M` and `Option<&OmniActorCritic>`.
///
/// Holding no model copy of its own lets dual-rate callers share one GPU-resident [`FoloOmniModel`]
/// across [`super::TemporalDetectEngine`] (System 2) and [`OmniReflexRunner`] (System 1) with zero
/// extra weight VRAM.
pub struct OmniReflexRunner {
    nms: NmsConfig,
    iou_alpha: f32,
    use_predictive_fusion: bool,
    actor_only: bool,
    resize_policy: OmniResizePolicy,
    plans: ForwardPlans,
    plans_enabled: AtomicBool,
    prev_n3: Option<Tensor>,
    cached_prior: Option<FuturePyramid>,
    cached_memory: Option<Tensor>,
    zero_memory: Option<Tensor>,
    tracker: Option<OmniTracker>,
    frame_index: u64,
}

impl OmniReflexRunner {
    /// Construct a new reflex runner with validated NMS and IoU-fusion settings.
    pub fn new(nms: NmsConfig, iou_alpha: f32) -> Result<Self> {
        check_prob_f32("OmniReflexRunner::new", "iou_alpha", iou_alpha)?;
        Ok(Self {
            nms,
            iou_alpha,
            use_predictive_fusion: true,
            actor_only: false,
            resize_policy: OmniResizePolicy::Strict,
            plans: ForwardPlans::new(),
            plans_enabled: AtomicBool::new(true),
            prev_n3: None,
            cached_prior: None,
            cached_memory: None,
            zero_memory: None,
            tracker: None,
            frame_index: 0,
        })
    }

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

    /// Borrow the attached [`OmniTracker`], if tracking is enabled.
    pub fn tracker(&self) -> Option<&OmniTracker> {
        self.tracker.as_ref()
    }

    /// Supply anticipated detections from a System-2 pass to guide the attached [`OmniTracker`] on
    /// the next [`Self::step`] (no-op when tracking is disabled).
    pub fn set_anticipated_prior(&mut self, anticipated: Vec<Detection>) {
        if let Some(ref mut trk) = self.tracker {
            trk.set_anticipated_prior(anticipated);
        }
    }

    /// Use just the actor on each frame. Discrete scores are log probabilities and continuous
    /// scores are tanh-transformed means. This skips all critics and returns no state value.
    /// Defaults to false, which preserves Q scores for Q policies and a value for V policies.
    pub fn set_actor_only(&mut self, on: bool) {
        self.actor_only = on;
    }

    /// Enable or disable cached GPU [`ForwardPlans`] execution (default `true`).
    pub fn set_plans_enabled(&self, on: bool) {
        self.plans_enabled.store(on, Ordering::Relaxed);
        self.plans.set_enabled(on);
    }

    /// Number of reflex steps answered from a cached GPU [`ForwardPlans`] replay.
    pub fn plan_replays(&self) -> u64 {
        self.plans.replays()
    }

    /// Last GPU plan refusal reason, if any.
    pub fn plan_refusal(&self) -> Option<String> {
        self.plans.refusal()
    }

    /// Toggle World -> Vision [`crate::PredictiveFusionGate`] blending of cached priors.
    pub fn set_use_predictive_fusion(&mut self, on: bool) {
        self.use_predictive_fusion = on;
    }

    /// Active incoming-frame resize policy (default [`OmniResizePolicy::Strict`]).
    pub fn resize_policy(&self) -> OmniResizePolicy {
        self.resize_policy
    }

    /// Update the incoming-frame resize policy for arbitrary-resolution video streams.
    pub fn set_resize_policy(&mut self, policy: OmniResizePolicy) {
        self.resize_policy = policy;
    }

    /// Builder-style setter for the incoming-frame resize policy.
    pub fn with_resize_policy(mut self, policy: OmniResizePolicy) -> Self {
        self.resize_policy = policy;
        self
    }

    /// Active NMS configuration.
    pub fn nms_config(&self) -> &NmsConfig {
        &self.nms
    }

    /// Update the active NMS configuration.
    pub fn set_nms_config(&mut self, nms: NmsConfig) {
        self.nms = nms;
    }

    /// Clear temporal `prev_n3`, cached world prior/memory, tracker state, and reset `frame_index` to `0`.
    pub fn reset(&mut self) {
        self.prev_n3 = None;
        self.cached_prior = None;
        self.cached_memory = None;
        if let Some(ref mut trk) = self.tracker {
            trk.reset();
        }
        self.frame_index = 0;
    }

    /// Push refreshed System-2 [`FuturePyramid`] and recurrent spatial `memory` handles into the
    /// reflex cache (zero-copy `Tensor` clones; validated lazily on the next [`Self::step`]).
    pub fn set_world_prior(&mut self, future_pyramid: Option<FuturePyramid>, memory: Option<Tensor>) {
        self.cached_prior = future_pyramid;
        self.cached_memory = memory;
    }

    /// Seed or replace the cached stride-8 `prev_n3` feature map (e.g., right after a System-2
    /// [`super::TemporalDetectEngine`] frame so `delta_n3` stays continuous across the handoff).
    pub fn set_prev_n3(&mut self, prev_n3: Option<Tensor>) {
        self.prev_n3 = prev_n3;
    }

    /// Seed `prev_n3` directly from `frame` using pure perception (`encoder -> neck`), e.g. after a
    /// System-2 [`super::TemporalDetectEngine`] tick on a model with `object_prior = false`.
    pub fn seed_prev_n3_from_frame<M: OmniModel>(&mut self, model: &M, frame: &Image) -> Result<()> {
        let omni = model.omni_model();
        if omni.config().context_len < 2 {
            self.prev_n3 = None;
            return Ok(());
        }
        let device = omni.device();
        let dtype = omni.weight_dtype();
        let (prepared_frame, _) = prepare_frame_for_policy(
            frame,
            omni.config().image_size,
            self.resize_policy,
            "OmniReflexRunner::seed_prev_n3_from_frame",
        )?;
        let frame_in = if omni.config().pixel_perception {
            folo_world::image_to_neg_one_tensor(&prepared_frame, device, dtype)?
        } else {
            encode_single_frame(model, &prepared_frame, device, dtype, "OmniReflexRunner::seed_prev_n3")?
        };
        let _ng = no_grad();
        let n3 = with_autocast(false, || -> Result<Tensor> {
            let pyr = omni.encoder.forward_neck_inputs_opt(&frame_in, false)?;
            let neck = omni.neck.forward_from_inputs(&pyr)?;
            ensure_tight_dense(&neck.n3)
        })?;
        self.prev_n3 = Some(n3);
        Ok(())
    }

    /// Borrow the cached stride-8 `prev_n3` tensor, if populated.
    #[inline]
    pub fn prev_n3(&self) -> Option<&Tensor> {
        self.prev_n3.as_ref()
    }

    /// Advance `frame_index` by 1 without executing reflex inference (used when a System-2 frame
    /// already processed the current tick in dual-rate hybrid mode).
    pub fn advance_external_frame(&mut self) {
        self.frame_index = self.frame_index.wrapping_add(1);
    }

    /// Advance `frame_index` by 1 and update the attached [`OmniTracker`] (if any) using detections
    /// and anticipated priors produced by an external System-2 tick so Kalman coasting ages and
    /// track IDs stay synchronized with the reflex loop.
    pub fn advance_external_frame_with_detections(
        &mut self,
        detections: &[Detection],
        next_anticipated: &[Detection],
        frame_size: [u32; 2],
    ) -> Vec<TrackedDetection> {
        self.frame_index = self.frame_index.wrapping_add(1);
        self.tracker
            .as_mut()
            .map_or_else(Vec::new, |trk| trk.update(detections, next_anticipated, frame_size))
    }

    /// Execute one zero-dynamics reflex step on `frame` using borrowed `model` and optional `ac`.
    pub fn step<M: OmniModel>(
        &mut self,
        model: &M,
        ac: Option<&OmniActorCritic>,
        frame: &Image,
    ) -> Result<ReflexOutput> {
        let omni = model.omni_model();
        let device = omni.device();
        check_wasm_gpu_readback(device, "OmniReflexRunner::step")?;

        let (prepared_frame, lb) = prepare_frame_for_policy(
            frame,
            omni.config().image_size,
            self.resize_policy,
            "OmniReflexRunner::step",
        )?;
        if let Some(actor_critic) = ac {
            validate_ac_compat(omni, actor_critic, device)?;
        }

        let mut out = if !device.is_cpu()
            && self.plans_enabled.load(Ordering::Relaxed)
            && can_use_gpu_candidate_decode(device, &self.nms, self.iou_alpha, &omni.detect_head)
            && let Some(out) = self.step_gpu_planned(model, ac, &prepared_frame)?
        {
            out
        } else {
            self.step_eager(model, ac, &prepared_frame)?
        };
        unmap_detections(&mut out.detections, lb.as_ref());
        Ok(out)
    }

    fn resolve_memory_input(
        &mut self,
        omni: &FoloOmniModel,
        ac: Option<&OmniActorCritic>,
        device: Device,
        dtype: DType,
        h_op: usize,
        w_op: usize,
    ) -> Result<Option<Tensor>> {
        let mem_ch = omni.config().memory_channels;
        if ac.is_none() || mem_ch == 0 {
            return Ok(None);
        }
        let h_mem = (h_op / 8).max(1);
        let w_mem = (w_op / 8).max(1);
        let exp_dims = [1, mem_ch, h_mem, w_mem];
        if let Some(ref mem) = self.cached_memory {
            ensure_omni!(
                mem.device() == device && mem.dims() == exp_dims,
                "OmniReflexRunner: cached memory ({:?}, {:?}) incompatible with expected ({exp_dims:?}, {device:?})",
                mem.dims(),
                mem.device()
            );
            return Ok(Some(ensure_tight_dense(&match_dtype(mem, dtype)?)?));
        }
        let reuse_zero = self
            .zero_memory
            .as_ref()
            .is_some_and(|z| z.device() == device && z.dtype() == dtype && z.dims() == exp_dims);
        if !reuse_zero {
            let _ng = no_grad();
            self.zero_memory = Some(Tensor::zeros_with(exp_dims, dtype, device)?);
        }
        Ok(self.zero_memory.clone())
    }

    fn resolve_prior_input(
        &self,
        omni: &FoloOmniModel,
        device: Device,
        dtype: DType,
        h_op: usize,
        w_op: usize,
    ) -> Result<Option<FuturePyramid>> {
        if !self.use_predictive_fusion || omni.predictive_gate.is_none() {
            return Ok(None);
        }
        let Some(ref p) = self.cached_prior else {
            return Ok(None);
        };
        let spec = omni.config().scale.spec();
        let e3 = [1, spec.neck[0], h_op / 8, w_op / 8];
        let e4 = [1, spec.neck[1], h_op / 16, w_op / 16];
        let e5 = [1, spec.neck[2], h_op / 32, w_op / 32];
        ensure_omni!(
            p.f3.device() == device
                && p.f4.device() == device
                && p.f5.device() == device
                && p.f3.dims() == e3
                && p.f4.dims() == e4
                && p.f5.dims() == e5,
            "OmniReflexRunner: cached FuturePyramid shapes ({:?}, {:?}, {:?}) or device mismatch expected ({e3:?}, {e4:?}, {e5:?}, {device:?})",
            p.f3.dims(),
            p.f4.dims(),
            p.f5.dims()
        );
        Ok(Some(map_future_pyramid(p, |t| ensure_tight_dense(&match_dtype(t, dtype)?))?))
    }

    fn resolve_prev_n3_input(
        &self,
        omni: &FoloOmniModel,
        device: Device,
        dtype: DType,
        h_op: usize,
        w_op: usize,
    ) -> Result<Option<Tensor>> {
        if omni.config().context_len < 2 {
            return Ok(None);
        }
        let Some(ref pn3) = self.prev_n3 else {
            return Ok(None);
        };
        let exp = [1, omni.config().scale.spec().neck[0], h_op / 8, w_op / 8];
        if pn3.device() != device || pn3.dims() != exp {
            return Ok(None);
        }
        Ok(Some(ensure_tight_dense(&match_dtype(pn3, dtype)?)?))
    }

    fn step_gpu_planned<M: OmniModel>(
        &mut self,
        model: &M,
        ac: Option<&OmniActorCritic>,
        frame: &Image,
    ) -> Result<Option<ReflexOutput>> {
        let omni = model.omni_model();
        let device = omni.device();
        let dtype = omni.weight_dtype();
        let Some(gpu_ctx) = folo_gpu::context_for(device) else {
            return Ok(None);
        };

        let use_rgb_input = model.codec().is_pixel_identity() || omni.config().pixel_perception;
        let frame_input = if use_rgb_input {
            match upload_rgb8_image_gpu(frame, device)? {
                Some(u8_t) => u8_t,
                None => return Ok(None),
            }
        } else {
            encode_single_frame(model, frame, device, dtype, "OmniReflexRunner::step")?
        };

        let [img_w, img_h] = omni.config().image_size;
        let pixel_hw = [img_h, img_w];
        let ds_percept = omni.config().perception_downsample();
        let h_percept = img_h / ds_percept;
        let w_percept = img_w / ds_percept;
        let ds_dyn = omni.config().effective_downsample();
        let h_dyn = img_h / ds_dyn;
        let w_dyn = img_w / ds_dyn;
        let strides = omni.detect_head.strides;
        let reg_max = omni.detect_head.reg_max;
        let num_classes = omni.detect_head.num_classes;
        let num_anchors = validated_total_anchors_for_hw(pixel_hw, strides)?;
        let eval_o2o = omni.detect_head.head_mode() == HeadMode::O2o;
        let head_mode = if eval_o2o { HeadMode::O2o } else { HeadMode::O2m };
        let use_iou = omni.detect_head.has_iou_head && self.iou_alpha > 0.0;
        let eff_iou_alpha = if use_iou { self.iou_alpha } else { 0.0 };
        let anchors_t = cached_omni_anchors_tensor(device, pixel_hw, strides)?;

        let prior_in = self.resolve_prior_input(omni, device, dtype, h_percept, w_percept)?;
        let used_prior = prior_in.is_some();
        let mem_in = self.resolve_memory_input(omni, ac, device, dtype, h_dyn, w_dyn)?;
        let context_len = omni.config().context_len;
        let has_ac = ac.is_some();
        let prev_n3_in = if has_ac {
            self.resolve_prev_n3_input(omni, device, dtype, h_percept, w_percept)?
        } else {
            None
        };
        let track_prev_n3 = context_len >= 2;

        let actor_only = has_ac && self.actor_only;
        let ac_is_q = !actor_only && ac.is_some_and(|a| a.config().use_q_critic);
        let feature_mode = ac.map(|a| a.config().feature_mode).unwrap_or_default();
        let ac_is_cont =
            ac.is_some_and(|a| matches!(a.config().action, folo_world::WorldActionConfig::Continuous { .. }));
        let geo_externals = if feature_mode != OmniRlFeatureMode::LegacyPool {
            geospatial_static_externals(h_percept / 8, w_percept / 8, num_classes, device, feature_mode)?
        } else {
            Vec::new()
        };

        let mut active_inputs: Vec<&Tensor> = Vec::with_capacity(6);
        active_inputs.push(&frame_input);
        let prior_idxs = prior_in.as_ref().map(|p| {
            (
                push_opt_input(&mut active_inputs, Some(&p.f3)).unwrap(),
                push_opt_input(&mut active_inputs, Some(&p.f4)).unwrap(),
                push_opt_input(&mut active_inputs, Some(&p.f5)).unwrap(),
            )
        });
        let prev_n3_idx = push_opt_input(&mut active_inputs, prev_n3_in.as_ref());
        let mem_idx = push_opt_input(&mut active_inputs, mem_in.as_ref());

        let flags: u64 = u64::from(use_rgb_input)
            | (u64::from(used_prior) << 1)
            | (u64::from(prev_n3_idx.is_some()) << 2)
            | (u64::from(mem_idx.is_some()) << 3)
            | (u64::from(has_ac) << 4)
            | (u64::from(ac_is_q) << 5)
            | (u64::from(feature_mode == OmniRlFeatureMode::GeoSpatial) << 6)
            | (u64::from(eval_o2o) << 7)
            | (u64::from(use_iou) << 8)
            | (u64::from(track_prev_n3) << 9)
            | (u64::from(ac_is_cont) << 10)
            | (u64::from(feature_mode == OmniRlFeatureMode::ObjectRelations) << 11)
            | (u64::from(actor_only) << 12);
        let dt_tag = match dtype {
            DType::F16 => 1u64,
            _ => 0u64,
        };
        let ac_dt_tag = match ac.map(OmniActorCritic::weight_dtype) {
            Some(DType::F16) => 1u64,
            Some(_) => 2u64,
            None => 0u64,
        };
        let floor = self.nms.candidate_conf_for(head_mode);
        let conf_alpha_bits = (floor.to_bits() as u64) | ((canonical_f32_bits(eff_iou_alpha) as u64) << 32);
        let strides_01 = (strides[0] as u64) | ((strides[1] as u64) << 32);
        let ac_meta_a =
            ac.map_or(0u64, |a| (a.config().feature_dim as u64) | ((a.config().action.size() as u64) << 32));
        let ac_meta_b = ac.map_or(0u64, |a| {
            let agg_bit = match a.config().critic_agg {
                OmniCriticAgg::Min => 0u64,
                OmniCriticAgg::Mean => 1u64,
            };
            (a.config().num_critics as u64) | ((a.config().twohot.num_bins as u64) << 16) | (agg_bit << 48)
        });
        let plan_key: ReflexPlanKey = [
            flags,
            dt_tag,
            ac_dt_tag,
            context_len as u64,
            pixel_hw[0] as u64,
            pixel_hw[1] as u64,
            h_percept as u64,
            w_percept as u64,
            conf_alpha_bits,
            num_classes as u64,
            reg_max as u64,
            strides_01,
            strides[2] as u64,
            omni.config().memory_channels as u64,
            ac_meta_a,
            ac_meta_b,
        ];

        let list_ext = |f: &mut dyn FnMut(&Tensor)| {
            each_module_tensor(&omni.encoder, f);
            each_module_tensor(&omni.neck, f);
            each_module_tensor(&omni.detect_head, f);
            if used_prior && let Some(ref gate) = omni.predictive_gate {
                each_module_tensor(gate, f);
            }
            f(&anchors_t);
            if let Some(actor_critic) = ac {
                each_module_tensor(actor_critic, f);
                f(actor_critic.bins_f32());
            }
            for t in &geo_externals {
                f(t);
            }
        };

        let _ng = no_grad();
        let replays_before = self.plans.replays();
        let outs = with_autocast(false, || -> Result<Vec<Tensor>> {
            self.plans.run_many::<OmniError>(&plan_key, &active_inputs, &list_ext, |ins| {
                let frame_latent = if use_rgb_input {
                    rgb8_u8_to_neg_one_gpu(ins[0], device, dtype)?
                } else {
                    ins[0].clone()
                };

                // 1. Single-pass perception (zero dynamics UNet!).
                let pyr = omni.encoder.forward_neck_inputs_opt(&frame_latent, false)?;
                let neck_raw = omni.neck.forward_from_inputs(&pyr)?;
                drop(pyr);

                let neck_for_det =
                    if let (Some((i3, i4, i5)), Some(gate)) = (prior_idxs, &omni.predictive_gate) {
                        let prior_view =
                            FuturePyramid { f3: ins[i3].clone(), f4: ins[i4].clone(), f5: ins[i5].clone() };
                        gate.forward(&neck_raw, &prior_view)?
                    } else {
                        neck_raw.clone()
                    };

                // 2. Detection head + in-plan GPU candidate extraction.
                let (head, cls_maps_det) =
                    omni.detect_head.forward_with_cls_maps_mode(&neck_for_det, pixel_hw, true)?;
                let Some(det_cands) = gpu_detect_candidates_in_plan(
                    &head.box_raw,
                    &head.cls_raw,
                    head.iou_raw.as_ref(),
                    &anchors_t,
                    reg_max,
                    num_classes,
                    floor,
                    eff_iou_alpha,
                )?
                else {
                    return Ok(Vec::new());
                };
                drop(head);

                let mut out: Vec<Tensor> = Vec::with_capacity(4);
                out.push(det_cands);
                if track_prev_n3 {
                    out.push(neck_raw.n3.clone());
                }

                // 3. Optional fused OmniActorCritic policy/Q evaluation in the EXACT same command list.
                if let Some(actor_critic) = ac {
                    let (scores_f32, val_opt_f32) = eval_reflex_ac(
                        omni,
                        actor_critic,
                        &neck_raw,
                        (!used_prior && !eval_o2o).then_some(&cls_maps_det),
                        prev_n3_idx.map(|pi| ins[pi]),
                        mem_idx.map(|mi| ins[mi]),
                        actor_only,
                    )?;
                    out.push(scores_f32);
                    if let Some(vf) = val_opt_f32 {
                        out.push(vf);
                    }
                }
                Ok(out)
            })
        })?;

        if outs.is_empty() {
            return Ok(None);
        }

        let mut iter = outs.into_iter();
        let det_cands = iter.next().expect("det_cands");
        let next_prev_n3 = track_prev_n3.then(|| iter.next().expect("next_prev_n3"));
        let scores_t = has_ac.then(|| iter.next().expect("policy_scores"));
        let val_t = (has_ac && !actor_only && !ac_is_q).then(|| iter.next().expect("state_value"));

        // ONE single GPU->CPU batched readback for detections + policy/Q scores + optional value!
        const W: usize = DETECT_RECORD_WORDS;
        let (det_cands_slice, cap, row_words) = slice_candidate_prefix(&det_cands, num_anchors)?;

        let mut dl: Vec<&Tensor> = Vec::with_capacity(3);
        dl.push(&det_cands_slice);
        if let Some(ref st) = scores_t {
            dl.push(st);
        }
        if let Some(ref vt) = val_t {
            dl.push(vt);
        }

        let mut host = folo_gpu::download_many(&gpu_ctx, &dl)?.into_iter();
        let det_cands_h = host.next().expect("det_cands host").to_vec::<u32>()?;
        let policy_scores = scores_t
            .as_ref()
            .map(|_| host_tensor_to_f32_vec(&host.next().expect("scores host")))
            .transpose()?;
        let state_value = val_t
            .as_ref()
            .map(|_| -> Result<f32> {
                Ok(host_tensor_to_f32_vec(&host.next().expect("val host"))?
                    .first()
                    .copied()
                    .unwrap_or(f32::NAN))
            })
            .transpose()?;

        let det_n = det_cands_h[0] as usize;
        ensure_omni!(
            det_n <= num_anchors,
            "OmniReflexRunner: detect_candidates reported {det_n} candidates for {num_anchors} anchors"
        );
        let tail_h = if det_n > cap {
            let tail_t = det_cands.narrow(1, row_words, W * (det_n - cap))?;
            Some(
                folo_gpu::download_many(&gpu_ctx, &[&tail_t])?
                    .into_iter()
                    .next()
                    .expect("det tail")
                    .to_vec::<u32>()?,
            )
        } else {
            None
        };
        let detections =
            decode_cands_with_tail(&det_cands_h, tail_h.as_deref(), det_n, cap, head_mode, &self.nms);
        // Materialize fallible `next_prev_n3` BEFORE mutating `self.tracker`, `self.prev_n3`, or
        // `self.frame_index` so an error leaves the runner strictly unchanged (transactional).
        let next_prev_n3_dense = next_prev_n3.as_ref().map(ensure_tight_dense).transpose()?;
        let tracks = self
            .tracker
            .as_mut()
            .map_or_else(Vec::new, |trk| trk.update(&detections, &[], [img_w as u32, img_h as u32]));

        if let Some(n3) = next_prev_n3_dense {
            self.prev_n3 = Some(n3);
        }
        let frame_index = self.frame_index;
        self.frame_index = self.frame_index.wrapping_add(1);
        let used_plan = self.plans.replays() > replays_before;

        Ok(Some(ReflexOutput {
            frame_index,
            detections,
            policy_scores,
            state_value,
            is_q_values: ac_is_q,
            used_prior,
            used_plan,
            tracks,
        }))
    }

    fn step_eager<M: OmniModel>(
        &mut self,
        model: &M,
        ac: Option<&OmniActorCritic>,
        frame: &Image,
    ) -> Result<ReflexOutput> {
        let omni = model.omni_model();
        let device = omni.device();
        let dtype = omni.weight_dtype();
        let [img_w, img_h] = omni.config().image_size;
        let pixel_hw = [img_h, img_w];
        let ds_percept = omni.config().perception_downsample();
        let h_percept = img_h / ds_percept;
        let w_percept = img_w / ds_percept;
        let ds_dyn = omni.config().effective_downsample();
        let h_dyn = img_h / ds_dyn;
        let w_dyn = img_w / ds_dyn;

        let frame_in = if omni.config().pixel_perception {
            folo_world::image_to_neg_one_tensor(frame, device, dtype)?
        } else {
            encode_single_frame(model, frame, device, dtype, "OmniReflexRunner::step")?
        };
        let prior_in = self.resolve_prior_input(omni, device, dtype, h_percept, w_percept)?;
        let used_prior = prior_in.is_some();
        let mem_in = self.resolve_memory_input(omni, ac, device, dtype, h_dyn, w_dyn)?;
        let prev_n3_in = if ac.is_some() {
            self.resolve_prev_n3_input(omni, device, dtype, h_percept, w_percept)?
        } else {
            None
        };
        let eval_o2o = omni.detect_head.head_mode() == HeadMode::O2o;

        let _ng = no_grad();
        let (detections, next_n3, policy_scores, state_value, is_q_values) =
            with_autocast(false, || -> Result<_> {
                let pyr = omni.encoder.forward_neck_inputs_opt(&frame_in, false)?;
                let neck_raw = omni.neck.forward_from_inputs(&pyr)?;
                drop(pyr);

                let neck_for_det: OmniNeckFeatures = match (&prior_in, &omni.predictive_gate) {
                    (Some(p), Some(gate)) => gate.forward(&neck_raw, p)?,
                    _ => neck_raw.clone(),
                };

                let (head, cls_maps_det) =
                    omni.detect_head.forward_with_cls_maps_mode(&neck_for_det, pixel_hw, true)?;
                let detections = head.detections(&self.nms, self.iou_alpha)?.pop().unwrap_or_default();

                let (scores_opt, val_opt, is_q) = if let Some(actor_critic) = ac {
                    let (scores_t, val_t) = eval_reflex_ac(
                        omni,
                        actor_critic,
                        &neck_raw,
                        (!used_prior && !eval_o2o).then_some(&cls_maps_det),
                        prev_n3_in.as_ref(),
                        mem_in.as_ref(),
                        self.actor_only,
                    )?;
                    let scores_vec = scores_t.to_device(Device::Cpu)?.to_vec::<f32>()?;
                    let val_scalar = val_t
                        .map(|vt| -> Result<f32> {
                            Ok(vt
                                .to_device(Device::Cpu)?
                                .to_vec::<f32>()?
                                .first()
                                .copied()
                                .unwrap_or(f32::NAN))
                        })
                        .transpose()?;
                    (Some(scores_vec), val_scalar, !self.actor_only && actor_critic.config().use_q_critic)
                } else {
                    (None, None, false)
                };

                let next_n3 = if omni.config().context_len >= 2 {
                    Some(ensure_tight_dense(&neck_raw.n3)?)
                } else {
                    None
                };
                Ok((detections, next_n3, scores_opt, val_opt, is_q))
            })?;

        self.prev_n3 = next_n3;
        let tracks = self
            .tracker
            .as_mut()
            .map_or_else(Vec::new, |trk| trk.update(&detections, &[], [img_w as u32, img_h as u32]));
        let frame_index = self.frame_index;
        self.frame_index = self.frame_index.wrapping_add(1);
        Ok(ReflexOutput {
            frame_index,
            detections,
            policy_scores,
            state_value,
            is_q_values,
            used_prior,
            used_plan: false,
            tracks,
        })
    }
}

fn validate_ac_compat(omni: &FoloOmniModel, ac: &OmniActorCritic, device: Device) -> Result<()> {
    ensure_omni!(
        ac.device() == device,
        "OmniReflexRunner: OmniActorCritic device {:?} != model device {device:?}",
        ac.device()
    );
    let exp_dim = OmniActorCriticConfig::feature_dim_for_model_mode(omni.config(), ac.config().feature_mode);
    ensure_omni!(
        ac.config().feature_dim == exp_dim,
        "OmniReflexRunner: OmniActorCritic feature_dim ({}) != expected model feature_dim ({exp_dim})",
        ac.config().feature_dim
    );
    Ok(())
}

fn eval_reflex_ac(
    omni: &FoloOmniModel,
    ac: &OmniActorCritic,
    neck_raw: &OmniNeckFeatures,
    class_maps: Option<&[Tensor; 3]>,
    prev_n3: Option<&Tensor>,
    mem: Option<&Tensor>,
    actor_only: bool,
) -> Result<(Tensor, Option<Tensor>)> {
    let s3 = policy_class_map(omni, neck_raw, class_maps, ac.config().feature_mode)?;
    let delta_n3 = match prev_n3 {
        Some(pn3) => neck_raw.n3.sub(pn3)?,
        None => Tensor::zeros_with(neck_raw.n3.dims(), neck_raw.n3.dtype(), neck_raw.n3.device())?,
    };
    let feats = extract_rl_features_from_parts(
        &neck_raw.n3,
        &s3,
        &delta_n3,
        &neck_raw.n5,
        mem,
        ac.config().feature_mode,
    )?;
    if !actor_only && ac.config().use_q_critic {
        return Ok((match_dtype(&ac.predict_q_values(feats.as_tensor())?, DType::F32)?, None));
    }
    let dist = ac.forward_actor(feats.as_tensor())?;
    let scores = match &dist {
        OmniPolicyDist::Discrete { .. } => dist.discrete_log_probs()?,
        OmniPolicyDist::Continuous { mean, .. } => mean.tanh()?,
    };
    let value =
        if actor_only { None } else { Some(match_dtype(&ac.predict_value(feats.as_tensor())?, DType::F32)?) };
    Ok((match_dtype(&scores, DType::F32)?, value))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rl::OmniActorCriticConfig;
    use crate::test_util::{make_img, tiny_disc_cfg};
    use folo_core::rng::Rng;
    use folo_world::image_to_neg_one_tensor;

    #[test]
    fn reflex_matches_direct_q_critic_state_value_prior_and_reset() {
        let cfg = tiny_disc_cfg(3).with_memory_channels(4);
        let model = FoloOmniModel::new(cfg.clone(), &mut Rng::seed(11)).unwrap();
        let q_ac = OmniActorCritic::new(
            OmniActorCriticConfig::sota_for_model(&cfg).with_hidden_dim(16).with_num_critics(2),
            &mut Rng::seed(19),
        )
        .unwrap();
        let nms = NmsConfig { conf: 0.05, iou: 0.5, max_det: 16, ..NmsConfig::default() };
        let mut runner = OmniReflexRunner::new(nms, 0.25).unwrap();
        let (img0, img1) = (make_img(0), make_img(3));
        let zmem = Tensor::zeros([1, 4, 4, 4]);
        let ref_features = |img: &Image, prev_n3: Option<&Tensor>| {
            let (_, neck, cls) = model
                .forward_vision_inner(
                    &image_to_neg_one_tensor(img, Device::Cpu, DType::F32).unwrap(),
                    None,
                    true,
                )
                .unwrap();
            let dn3 = match prev_n3 {
                Some(p) => neck.n3.sub(p).unwrap(),
                None => Tensor::zeros(neck.n3.dims()),
            };
            let f = extract_rl_features_from_parts(
                &neck.n3,
                &cls[0].sigmoid().unwrap(),
                &dn3,
                &neck.n5,
                Some(&zmem),
                q_ac.config().feature_mode,
            )
            .unwrap();
            (f, neck.n3)
        };

        let out0 = runner.step(&model, Some(&q_ac), &img0).unwrap();
        assert!(out0.frame_index == 0 && out0.is_q_values && !out0.used_prior && out0.state_value.is_none());
        let (f0, n3_0) = ref_features(&img0, None);
        let q0_ref = q_ac.predict_q_values(f0.as_tensor()).unwrap().to_vec::<f32>().unwrap();
        assert!(out0.policy_scores.as_ref().unwrap().iter().zip(&q0_ref).all(|(a, b)| (a - b).abs() < 1e-5));

        let out1 = runner.step(&model, Some(&q_ac), &img1).unwrap();
        let (f1, _) = ref_features(&img1, Some(&n3_0));
        let q1_ref = q_ac.predict_q_values(f1.as_tensor()).unwrap().to_vec::<f32>().unwrap();
        assert!(out1.policy_scores.as_ref().unwrap().iter().zip(&q1_ref).all(|(a, b)| (a - b).abs() < 1e-5));

        runner.reset();
        runner.set_actor_only(true);
        let policy = runner.step(&model, Some(&q_ac), &img0).unwrap();
        let actor = q_ac.forward_actor(f0.as_tensor()).unwrap().discrete_log_probs().unwrap();
        assert!(!policy.is_q_values && policy.state_value.is_none());
        assert_eq!(policy.policy_scores.unwrap(), actor.to_vec::<f32>().unwrap());

        runner.set_actor_only(false);
        runner.reset();
        let out0b = runner.step(&model, Some(&q_ac), &img0).unwrap();
        assert_eq!((out0b.frame_index, out0b.policy_scores), (0, out0.policy_scores));

        let v_ac = OmniActorCritic::new(
            OmniActorCriticConfig::for_model(&cfg).with_hidden_dim(16).with_num_critics(2),
            &mut Rng::seed(31),
        )
        .unwrap();
        let spec = cfg.scale.spec();
        let prior = FuturePyramid {
            f3: Tensor::zeros([1, spec.neck[0], 4, 4]),
            f4: Tensor::zeros([1, spec.neck[1], 2, 2]),
            f5: Tensor::zeros([1, spec.neck[2], 1, 1]),
        };
        runner.set_world_prior(Some(prior), Some(Tensor::full([1, 4, 4, 4], 0.25)));
        let ov = runner.step(&model, Some(&v_ac), &make_img(5)).unwrap();
        assert!(
            ov.used_prior
                && !ov.is_q_values
                && ov.policy_scores.as_ref().unwrap().len() == 4
                && ov.state_value.unwrap().is_finite()
        );
        let ono = runner.step(&model, None, &make_img(6)).unwrap();
        assert!(ono.policy_scores.is_none() && ono.state_value.is_none() && ono.used_prior);
    }
}
