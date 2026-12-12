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

use crate::error::{OmniError, Result};
use crate::model::fast_infer::{
    OMNI_CANDIDATE_READBACK, cached_omni_anchors_tensor, can_use_gpu_candidate_decode,
    decode_one_image_records, gpu_detect_candidates_in_plan, host_tensor_to_f32_vec, rgb8_u8_to_neg_one_gpu,
    upload_rgb8_image_gpu, validated_total_anchors_for_hw,
};
use crate::model::ops::match_dtype;
use crate::model::{FoloOmniModel, FuturePyramid, OmniNeckFeatures, each_module_tensor};
use crate::rl::features::{extract_rl_features_from_parts, geospatial_static_externals};
use crate::rl::{OmniActorCritic, OmniActorCriticConfig, OmniCriticAgg, OmniPolicyDist, OmniRlFeatureMode};

use super::OmniModel;
use super::helpers::{canonical_f32_bits, check_wasm_gpu_readback, encode_single_frame, ensure_tight_dense};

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
    /// Optional scalar state value `V(s)` when `ac` uses state-value critics (`is_q_values == false`).
    pub state_value: Option<f32>,
    /// `true` when `policy_scores` holds distributional `Q(s, a)` values from a Q-critic ensemble.
    pub is_q_values: bool,
    /// `true` iff a cached [`FuturePyramid`] was fused via [`crate::PredictiveFusionGate`].
    pub used_prior: bool,
    /// `true` iff this frame executed on the cached GPU [`ForwardPlans`] single-plan path.
    pub used_plan: bool,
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
    plans: ForwardPlans,
    plans_enabled: AtomicBool,
    prev_n3: Option<Tensor>,
    cached_prior: Option<FuturePyramid>,
    cached_memory: Option<Tensor>,
    zero_memory: Option<Tensor>,
    frame_index: u64,
}

impl OmniReflexRunner {
    /// Construct a new reflex runner with validated NMS and IoU-fusion settings.
    pub fn new(nms: NmsConfig, iou_alpha: f32) -> Result<Self> {
        if !iou_alpha.is_finite() || !(0.0..=1.0).contains(&iou_alpha) {
            return Err(OmniError::Invalid(format!(
                "OmniReflexRunner::new: iou_alpha must be finite and in [0.0, 1.0], got {iou_alpha}"
            )));
        }
        Ok(Self {
            nms,
            iou_alpha,
            use_predictive_fusion: true,
            plans: ForwardPlans::new(),
            plans_enabled: AtomicBool::new(true),
            prev_n3: None,
            cached_prior: None,
            cached_memory: None,
            zero_memory: None,
            frame_index: 0,
        })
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

    /// Active NMS configuration.
    pub fn nms_config(&self) -> &NmsConfig {
        &self.nms
    }

    /// Update the active NMS configuration.
    pub fn set_nms_config(&mut self, nms: NmsConfig) {
        self.nms = nms;
    }

    /// Clear temporal `prev_n3`, cached world prior/memory, and reset `frame_index` to `0`.
    pub fn reset(&mut self) {
        self.prev_n3 = None;
        self.cached_prior = None;
        self.cached_memory = None;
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
        let [ew, eh] = omni.config().image_size;
        if frame.width as usize != ew || frame.height as usize != eh {
            return Err(OmniError::Invalid(format!(
                "OmniReflexRunner::seed_prev_n3_from_frame: frame {}x{} != {ew}x{eh}",
                frame.width, frame.height
            )));
        }
        let frame_latent =
            encode_single_frame(model, frame, device, dtype, "OmniReflexRunner::seed_prev_n3")?;
        let _ng = no_grad();
        let n3 = with_autocast(false, || -> Result<Tensor> {
            let pyr = omni.encoder.forward_neck_inputs_opt(&frame_latent, false)?;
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

        let [ew, eh] = omni.config().image_size;
        if frame.width as usize != ew || frame.height as usize != eh {
            return Err(OmniError::Invalid(format!(
                "OmniReflexRunner::step: frame resolution {}x{} does not match model image_size {ew}x{eh}",
                frame.width, frame.height
            )));
        }
        if let Some(actor_critic) = ac {
            validate_ac_compat(omni, actor_critic, device)?;
        }

        if !device.is_cpu()
            && self.plans_enabled.load(Ordering::Relaxed)
            && can_use_gpu_candidate_decode(device, &self.nms, self.iou_alpha, &omni.detect_head)
            && let Some(out) = self.step_gpu_planned(model, ac, frame)?
        {
            return Ok(out);
        }

        self.step_eager(model, ac, frame)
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
            if mem.device() != device || mem.dims() != exp_dims {
                return Err(OmniError::Invalid(format!(
                    "OmniReflexRunner: cached memory ({:?}, {:?}) incompatible with expected ({exp_dims:?}, {device:?})",
                    mem.dims(),
                    mem.device()
                )));
            }
            let cast = match_dtype(mem, dtype)?;
            return Ok(Some(ensure_tight_dense(&cast)?));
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
        if p.f3.device() != device
            || p.f4.device() != device
            || p.f5.device() != device
            || p.f3.dims() != e3
            || p.f4.dims() != e4
            || p.f5.dims() != e5
        {
            return Err(OmniError::Invalid(format!(
                "OmniReflexRunner: cached FuturePyramid shapes ({:?}, {:?}, {:?}) or device mismatch expected ({e3:?}, {e4:?}, {e5:?}, {device:?})",
                p.f3.dims(),
                p.f4.dims(),
                p.f5.dims()
            )));
        }
        Ok(Some(FuturePyramid {
            f3: ensure_tight_dense(&match_dtype(&p.f3, dtype)?)?,
            f4: ensure_tight_dense(&match_dtype(&p.f4, dtype)?)?,
            f5: ensure_tight_dense(&match_dtype(&p.f5, dtype)?)?,
        }))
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

        let is_pixel_identity = model.codec().is_pixel_identity();
        let frame_input = if is_pixel_identity {
            match upload_rgb8_image_gpu(frame, device)? {
                Some(u8_t) => u8_t,
                None => return Ok(None),
            }
        } else {
            encode_single_frame(model, frame, device, dtype, "OmniReflexRunner::step")?
        };

        let [img_w, img_h] = omni.config().image_size;
        let pixel_hw = [img_h, img_w];
        let ds = omni.config().effective_downsample();
        let h_op = img_h / ds;
        let w_op = img_w / ds;
        let strides = omni.detect_head.strides;
        let reg_max = omni.detect_head.reg_max;
        let num_classes = omni.detect_head.num_classes;
        let num_anchors = validated_total_anchors_for_hw(pixel_hw, strides)?;
        let eval_o2o = omni.detect_head.head_mode() == HeadMode::O2o && omni.detect_head.o2o_cls.is_some();
        let head_mode = if eval_o2o { HeadMode::O2o } else { HeadMode::O2m };
        let use_iou = omni.detect_head.has_iou_head && self.iou_alpha > 0.0;
        let eff_iou_alpha = if use_iou { self.iou_alpha } else { 0.0 };
        let anchors_t = cached_omni_anchors_tensor(device, pixel_hw, strides)?;

        let prior_in = self.resolve_prior_input(omni, device, dtype, h_op, w_op)?;
        let used_prior = prior_in.is_some();
        let mem_in = self.resolve_memory_input(omni, ac, device, dtype, h_op, w_op)?;
        let context_len = omni.config().context_len;
        let has_ac = ac.is_some();
        let prev_n3_in =
            if has_ac { self.resolve_prev_n3_input(omni, device, dtype, h_op, w_op)? } else { None };
        let track_prev_n3 = context_len >= 2;

        let ac_is_q = ac.is_some_and(|a| a.config().use_q_critic);
        let ac_is_geo = ac.is_some_and(|a| a.config().feature_mode == OmniRlFeatureMode::GeoSpatial);
        let ac_is_cont =
            ac.is_some_and(|a| matches!(a.config().action, folo_world::WorldActionConfig::Continuous { .. }));
        let geo_externals = if ac_is_geo {
            geospatial_static_externals(h_op / 8, w_op / 8, num_classes, device)?
        } else {
            Vec::new()
        };

        let mut active_inputs: Vec<&Tensor> = Vec::with_capacity(6);
        active_inputs.push(&frame_input);
        let prior_idxs = if let Some(ref p) = prior_in {
            let i3 = active_inputs.len();
            active_inputs.push(&p.f3);
            let i4 = active_inputs.len();
            active_inputs.push(&p.f4);
            let i5 = active_inputs.len();
            active_inputs.push(&p.f5);
            Some((i3, i4, i5))
        } else {
            None
        };
        let prev_n3_idx = if let Some(ref pn3) = prev_n3_in {
            let idx = active_inputs.len();
            active_inputs.push(pn3);
            Some(idx)
        } else {
            None
        };
        let mem_idx = if let Some(ref m) = mem_in {
            let idx = active_inputs.len();
            active_inputs.push(m);
            Some(idx)
        } else {
            None
        };

        let flags: u64 = u64::from(is_pixel_identity)
            | (u64::from(used_prior) << 1)
            | (u64::from(prev_n3_idx.is_some()) << 2)
            | (u64::from(mem_idx.is_some()) << 3)
            | (u64::from(has_ac) << 4)
            | (u64::from(ac_is_q) << 5)
            | (u64::from(ac_is_geo) << 6)
            | (u64::from(eval_o2o) << 7)
            | (u64::from(use_iou) << 8)
            | (u64::from(track_prev_n3) << 9)
            | (u64::from(ac_is_cont) << 10);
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
            h_op as u64,
            w_op as u64,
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
                let frame_latent = if is_pixel_identity {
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
                    let s3 = if !used_prior && !eval_o2o {
                        cls_maps_det[0].sigmoid()?
                    } else {
                        omni.detect_head.forward_p3_cls_map(&neck_raw.n3)?.sigmoid()?
                    };
                    let delta_n3 = if let Some(pi) = prev_n3_idx {
                        neck_raw.n3.sub(ins[pi])?
                    } else {
                        Tensor::zeros_with(neck_raw.n3.dims(), neck_raw.n3.dtype(), device)?
                    };
                    let mem_ref = mem_idx.map(|mi| ins[mi]);
                    let feats = extract_rl_features_from_parts(
                        &neck_raw.n3,
                        &s3,
                        &delta_n3,
                        &neck_raw.n5,
                        mem_ref,
                        actor_critic.config().feature_mode,
                    )?;
                    let (scores_f32, val_opt_f32) = eval_ac_in_graph(actor_critic, feats.as_tensor())?;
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
        let next_prev_n3 = if track_prev_n3 { Some(iter.next().expect("next_prev_n3")) } else { None };
        let scores_t = if has_ac { Some(iter.next().expect("policy_scores")) } else { None };
        let val_t = if has_ac && !ac_is_q { Some(iter.next().expect("state_value")) } else { None };

        // ONE single GPU->CPU batched readback for detections + policy/Q scores + optional value!
        const W: usize = DETECT_RECORD_WORDS;
        let cap = OMNI_CANDIDATE_READBACK.min(num_anchors);
        let row_words = 1 + W * cap;
        let det_cands_slice = if det_cands.dims()[1] == row_words {
            det_cands.clone()
        } else {
            det_cands.narrow(1, 0, row_words)?
        };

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
        let state_value = match val_t {
            Some(_) => {
                let v = host_tensor_to_f32_vec(&host.next().expect("val host"))?;
                Some(v.first().copied().unwrap_or(f32::NAN))
            }
            None => None,
        };

        let det_n = det_cands_h[0] as usize;
        if det_n > num_anchors {
            return Err(OmniError::Invalid(format!(
                "OmniReflexRunner: detect_candidates reported {det_n} candidates for {num_anchors} anchors"
            )));
        }
        let detections = if det_n > cap {
            let tail_t = det_cands.narrow(1, 1 + W * cap, W * (det_n - cap))?;
            let tail_h = folo_gpu::download_many(&gpu_ctx, &[&tail_t])?
                .into_iter()
                .next()
                .expect("det tail")
                .to_vec::<u32>()?;
            let mut full = Vec::with_capacity(W * det_n);
            full.extend_from_slice(&det_cands_h[1..1 + W * cap]);
            full.extend_from_slice(&tail_h);
            decode_one_image_records(&full, head_mode, &self.nms)
        } else {
            decode_one_image_records(&det_cands_h[1..1 + W * det_n], head_mode, &self.nms)
        };

        if let Some(n3) = next_prev_n3 {
            self.prev_n3 = Some(ensure_tight_dense(&n3)?);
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
        let ds = omni.config().effective_downsample();
        let h_op = img_h / ds;
        let w_op = img_w / ds;

        let frame_latent = encode_single_frame(model, frame, device, dtype, "OmniReflexRunner::step")?;
        let prior_in = self.resolve_prior_input(omni, device, dtype, h_op, w_op)?;
        let used_prior = prior_in.is_some();
        let mem_in = self.resolve_memory_input(omni, ac, device, dtype, h_op, w_op)?;
        let prev_n3_in =
            if ac.is_some() { self.resolve_prev_n3_input(omni, device, dtype, h_op, w_op)? } else { None };
        let eval_o2o = omni.detect_head.head_mode() == HeadMode::O2o && omni.detect_head.o2o_cls.is_some();

        let _ng = no_grad();
        let (detections, next_n3, policy_scores, state_value, is_q_values) =
            with_autocast(false, || -> Result<_> {
                let pyr = omni.encoder.forward_neck_inputs_opt(&frame_latent, false)?;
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
                    let s3 = if !used_prior && !eval_o2o {
                        cls_maps_det[0].sigmoid()?
                    } else {
                        omni.detect_head.forward_p3_cls_map(&neck_raw.n3)?.sigmoid()?
                    };
                    let delta_n3 = match &prev_n3_in {
                        Some(pn3) => neck_raw.n3.sub(pn3)?,
                        None => Tensor::zeros_with(neck_raw.n3.dims(), neck_raw.n3.dtype(), device)?,
                    };
                    let feats = extract_rl_features_from_parts(
                        &neck_raw.n3,
                        &s3,
                        &delta_n3,
                        &neck_raw.n5,
                        mem_in.as_ref(),
                        actor_critic.config().feature_mode,
                    )?;
                    let (scores_t, val_t) = eval_ac_in_graph(actor_critic, feats.as_tensor())?;
                    let scores_vec = scores_t.to_device(Device::Cpu)?.to_vec::<f32>()?;
                    let val_scalar = match val_t {
                        Some(vt) => {
                            let vv = vt.to_device(Device::Cpu)?.to_vec::<f32>()?;
                            Some(vv.first().copied().unwrap_or(f32::NAN))
                        }
                        None => None,
                    };
                    (Some(scores_vec), val_scalar, actor_critic.config().use_q_critic)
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
        })
    }
}

fn validate_ac_compat(omni: &FoloOmniModel, ac: &OmniActorCritic, device: Device) -> Result<()> {
    if ac.device() != device {
        return Err(OmniError::Invalid(format!(
            "OmniReflexRunner: OmniActorCritic device {:?} != model device {device:?}",
            ac.device()
        )));
    }
    let exp_dim = OmniActorCriticConfig::feature_dim_for_model_mode(omni.config(), ac.config().feature_mode);
    if ac.config().feature_dim != exp_dim {
        return Err(OmniError::Invalid(format!(
            "OmniReflexRunner: OmniActorCritic feature_dim ({}) != expected model feature_dim ({exp_dim})",
            ac.config().feature_dim
        )));
    }
    Ok(())
}

fn eval_ac_in_graph(ac: &OmniActorCritic, features: &Tensor) -> Result<(Tensor, Option<Tensor>)> {
    if ac.config().use_q_critic {
        let q_vals = ac.predict_q_values(features)?;
        let q_f32 = match_dtype(&q_vals, DType::F32)?;
        return Ok((q_f32, None));
    }
    let dist = ac.forward_actor(features)?;
    let scores = match &dist {
        OmniPolicyDist::Discrete { .. } => dist.discrete_log_probs()?,
        OmniPolicyDist::Continuous { mean, .. } => mean.tanh()?,
    };
    let val = ac.predict_value(features)?;
    Ok((match_dtype(&scores, DType::F32)?, Some(match_dtype(&val, DType::F32)?)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{OmniModelConfig, OmniScale};
    use crate::rl::OmniActorCriticConfig;
    use folo_core::rng::Rng;
    use folo_world::{WorldActionConfig, image_to_neg_one_tensor};

    fn synth_img(w: u32, h: u32, shift: usize) -> Image {
        let mut data = vec![0u8; (w * h * 3) as usize];
        for y in 0..h as usize {
            for x in 0..w as usize {
                let i = (y * (w as usize) + x) * 3;
                data[i] = ((x * 5 + shift * 17) % 255) as u8;
                data[i + 1] = ((y * 7 + shift * 11) % 255) as u8;
                data[i + 2] = (((x ^ y) + shift * 23) % 255) as u8;
            }
        }
        Image::from_raw(w, h, data).expect("synth rgb")
    }

    fn tiny_cfg(mem_ch: usize) -> OmniModelConfig {
        OmniModelConfig {
            scale: OmniScale::TinyTest,
            image_size: [32, 32],
            num_classes: 3,
            context_len: 2,
            memory_channels: mem_ch,
            action: WorldActionConfig::Discrete { num_actions: 4 },
            ..OmniModelConfig::default()
        }
    }

    #[test]
    fn reflex_matches_direct_detect_and_q_critic_across_ticks() {
        let cfg = tiny_cfg(4);
        let model = FoloOmniModel::new(cfg.clone(), &mut Rng::seed(11)).expect("model");
        let ac_cfg = OmniActorCriticConfig::sota_for_model(&cfg).with_hidden_dim(16).with_num_critics(2);
        let ac = OmniActorCritic::new(ac_cfg, &mut Rng::seed(19)).expect("ac");

        let nms = NmsConfig { conf: 0.05, iou: 0.5, max_det: 16, ..NmsConfig::default() };
        let mut runner = OmniReflexRunner::new(nms.clone(), 0.25).expect("runner");

        let img0 = synth_img(32, 32, 0);
        let img1 = synth_img(32, 32, 3);

        let out0 = runner.step(&model, Some(&ac), &img0).expect("tick 0");
        assert_eq!(out0.frame_index, 0);
        assert!(out0.is_q_values);
        assert!(!out0.used_prior);
        assert!(out0.state_value.is_none());
        let q0 = out0.policy_scores.as_ref().expect("q0");
        assert_eq!(q0.len(), 4);

        // Compare tick 0 against manual vision + zero-delta + zero-memory Q-critic pass.
        let t0 = image_to_neg_one_tensor(&img0, Device::Cpu, DType::F32).expect("t0");
        let (head0, neck0, cls0) = model.forward_vision_inner(&t0, None, true).expect("vis0");
        let dets0 = head0.detections(&nms, 0.25).expect("dets0").pop().unwrap_or_default();
        assert_eq!(out0.detections.len(), dets0.len());
        let s3_0 = cls0[0].sigmoid().expect("s3_0");
        let zero_dn3 = Tensor::zeros_with(neck0.n3.dims(), neck0.n3.dtype(), Device::Cpu).expect("zdn3");
        let zero_mem = Tensor::zeros_with([1, 4, 4, 4], neck0.n3.dtype(), Device::Cpu).expect("zmem");
        let feats0 = extract_rl_features_from_parts(
            &neck0.n3,
            &s3_0,
            &zero_dn3,
            &neck0.n5,
            Some(&zero_mem),
            ac.config().feature_mode,
        )
        .expect("feats0");
        let q0_ref = ac.predict_q_values(feats0.as_tensor()).expect("q0_ref").to_vec::<f32>().expect("v0");
        for (a, b) in q0.iter().zip(&q0_ref) {
            assert!((a - b).abs() < 1e-5, "tick 0 Q mismatch: {a} vs {b}");
        }

        // Tick 1 must use real `delta_n3 = n3_1 - n3_0`.
        let out1 = runner.step(&model, Some(&ac), &img1).expect("tick 1");
        assert_eq!(out1.frame_index, 1);
        let q1 = out1.policy_scores.as_ref().expect("q1");
        let t1 = image_to_neg_one_tensor(&img1, Device::Cpu, DType::F32).expect("t1");
        let (_, neck1, cls1) = model.forward_vision_inner(&t1, None, true).expect("vis1");
        let s3_1 = cls1[0].sigmoid().expect("s3_1");
        let dn3_1 = neck1.n3.sub(&neck0.n3).expect("dn3_1");
        let feats1 = extract_rl_features_from_parts(
            &neck1.n3,
            &s3_1,
            &dn3_1,
            &neck1.n5,
            Some(&zero_mem),
            ac.config().feature_mode,
        )
        .expect("feats1");
        let q1_ref = ac.predict_q_values(feats1.as_tensor()).expect("q1_ref").to_vec::<f32>().expect("v1");
        for (a, b) in q1.iter().zip(&q1_ref) {
            assert!((a - b).abs() < 1e-5, "tick 1 Q mismatch: {a} vs {b}");
        }

        // Reset restores frame_index = 0 and reproduces tick 0 bit-for-bit.
        runner.reset();
        let out0_again = runner.step(&model, Some(&ac), &img0).expect("tick 0 after reset");
        assert_eq!(out0_again.frame_index, 0);
        assert_eq!(out0_again.policy_scores, out0.policy_scores);
    }

    #[test]
    fn reflex_supports_state_value_actor_critic_and_cached_world_prior() {
        let cfg = tiny_cfg(4);
        let model = FoloOmniModel::new(cfg.clone(), &mut Rng::seed(29)).expect("model");
        let ac_cfg = OmniActorCriticConfig::for_model(&cfg).with_hidden_dim(16).with_num_critics(2);
        let ac = OmniActorCritic::new(ac_cfg, &mut Rng::seed(31)).expect("ac");

        let mut runner = OmniReflexRunner::new(NmsConfig::default(), 0.25).expect("runner");
        let spec = cfg.scale.spec();
        let prior = FuturePyramid {
            f3: Tensor::zeros_with([1, spec.neck[0], 4, 4], DType::F32, Device::Cpu).expect("f3"),
            f4: Tensor::zeros_with([1, spec.neck[1], 2, 2], DType::F32, Device::Cpu).expect("f4"),
            f5: Tensor::zeros_with([1, spec.neck[2], 1, 1], DType::F32, Device::Cpu).expect("f5"),
        };
        let mem = Tensor::full_with([1, 4, 4, 4], 0.25, DType::F32, Device::Cpu).expect("mem");
        runner.set_world_prior(Some(prior), Some(mem));

        let out = runner.step(&model, Some(&ac), &synth_img(32, 32, 5)).expect("step");
        assert!(out.used_prior);
        assert!(!out.is_q_values);
        assert_eq!(out.policy_scores.as_ref().expect("lp").len(), 4);
        assert!(out.state_value.expect("v").is_finite());

        // Vision-only (no AC) also succeeds cleanly.
        let out_no_ac = runner.step(&model, None, &synth_img(32, 32, 6)).expect("step no ac");
        assert!(out_no_ac.policy_scores.is_none());
        assert!(out_no_ac.state_value.is_none());
        assert!(out_no_ac.used_prior);
    }
}
