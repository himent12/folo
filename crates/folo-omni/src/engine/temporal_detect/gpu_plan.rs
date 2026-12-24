//! Split-stage GPU [`folo_gpu::ForwardPlans`] execution path for [`TemporalDetectEngine::detect_next`].
//!
//! Splits GPU plan recording into compact per-stage command lists so high-resolution streams
//! (e.g. `512x288`, `640x384`) stay well under `MAX_PLAN_BYTES_EACH` (256 MiB) and reuse plans
//! across cold starts, `prev_action = None / Some(...)`, and interleaved `anticipate()` calls:
//! - Stage 1 (`dynamics_plans`, `STAGE_TRANSITION`): optional action/null dynamics transition
//!   (`predict_future_and_memory_only` / `forward_memory_only`).
//! - Stage 2 (`detect_plans`): current-frame perception encoder + neck + optional
//!   `PredictiveFusionGate` + current-frame `OmniDetectHead` + GPU candidates + `ObjectPriorInjector`
//!   + context roll.
//! - Stage 3 (`dynamics_plans`, `STAGE_ANTICIPATE`): optional speculative next-frame dynamics prior
//!   + anticipated `OmniDetectHead` + GPU candidates + packed reward/done.
//!
//! All host-needed outputs (`det_cands`, optional `ant_cands`, optional `reward_done`) are still
//! transferred in ONE single `folo_gpu::download_many` submission.

use std::cell::Cell;

use folo_core::backend::DETECT_RECORD_WORDS;
use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad, with_autocast};
use folo_data::Image;
use folo_vision::model::HeadMode;
use folo_world::{SampleConfig, symexp_f32};

use crate::error::{OmniError, Result, ensure_omni};
use crate::model::fast_infer::{
    cached_omni_anchors_tensor, decode_cands_with_tail, gpu_detect_candidates_in_plan,
    host_tensor_to_f32_vec, pack_strides_key, rgb8_u8_to_neg_one_gpu, slice_candidate_prefix,
    upload_rgb8_image_gpu, validated_total_anchors_for_hw,
};
use crate::model::{FuturePyramid, PreparedObjectPrior};
use crate::uncertainty::surprise::{prepare_planned_reliability, resolve_planned_telemetry};

use super::super::helpers::{
    canonical_f32_bits, done_prob_from_logits, encode_single_frame, ensure_tight_dense, memory_dtype,
};
use super::super::rollout::OmniRolloutState;
use super::super::sampler::sample_next_frame_omni_prepared_opts;
use super::super::{
    OmniModel, cast_dtype, push_opt_input, resolve_slot_mask, take_future_pyramid, take_slot,
    validate_memory_out,
};
use super::{
    PriorEvalTuple, TemporalDetectEngine, TemporalDetectOutput, build_prepared_prior_from_neck,
    can_use_one_step_prior_shortcut, encode_neck_and_scene,
};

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

pub(super) type TransitionPlanKey = [u64; 7];
pub(super) type DetectPlanKey = [u64; 11];
pub(super) type AnticipatePlanKey = [u64; 18];

const STAGE_TRANSITION: u64 = 0;
const STAGE_ANTICIPATE: u64 = 1;

const SLOT_TRANS_FUTURE: u16 = 1 << 0;
const SLOT_TRANS_LIVE_MEM: u16 = 1 << 1;

const SLOT_DET_NEXT_CTX: u16 = 1 << 1;
const SLOT_DET_NEXT_PREV_N3: u16 = 1 << 2;
const SLOT_DET_PRIOR_SPATIAL: u16 = 1 << 3;
const SLOT_DET_PRIOR_COND: u16 = 1 << 4;
const SLOT_DET_PRIOR_GROUNDING: u16 = 1 << 5;
const SLOT_DET_TELEMETRY: u16 = 1 << 6;

const SLOT_ANT_FUTURE: u16 = 1 << 0;
const SLOT_ANT_NULL_MEM: u16 = 1 << 1;
const SLOT_ANT_CANDS: u16 = 1 << 2;
const SLOT_ANT_REWARD_DONE: u16 = 1 << 3;

impl<M: OmniModel> TemporalDetectEngine<M> {
    pub(super) fn detect_next_gpu_planned(
        &mut self,
        frame: &Image,
        prev_action_tensor: Option<&Tensor>,
    ) -> Result<Option<TemporalDetectOutput>> {
        // `pixel_perception` takes both full-res RGB and VAE latents; route through the eager
        // codec-aware path (plan caching for dual RGB+latent inputs is left as a follow-up).
        if self.rollout.omni_model().config().pixel_perception {
            return Ok(None);
        }
        let device = self.rollout.device();
        let dtype = self.rollout.dtype();
        let Some(gpu_ctx) = folo_gpu::context_for(device) else {
            return Ok(None);
        };

        let is_pixel_identity = self.rollout.model().codec().is_pixel_identity();
        let frame_input = if is_pixel_identity {
            let Some(u8_t) = upload_rgb8_image_gpu(frame, device)? else {
                return Ok(None);
            };
            u8_t
        } else {
            encode_single_frame(
                self.rollout.model(),
                frame,
                device,
                dtype,
                "TemporalDetectEngine::detect_next",
            )?
        };

        let _ng = no_grad();
        with_autocast(false, || -> Result<Option<TemporalDetectOutput>> {
            let model = self.rollout.model();
            let omni = self.rollout.omni_model();
            let context_len = model.config().context_len;
            let c_z = model.codec().latent_channels();
            let use_history = model.supports_action_history() && context_len > 1;
            let [img_w, img_h] = omni.config().image_size;
            let pixel_hw = [img_h, img_w];
            let det_strides = omni.detect_head.active_strides(true);
            let ant_strides = &omni.detect_head.strides;
            let reg_max = omni.detect_head.reg_max;
            let num_classes = omni.detect_head.num_classes;
            let det_num_anchors = validated_total_anchors_for_hw(pixel_hw, &det_strides)?;
            let ant_num_anchors = validated_total_anchors_for_hw(pixel_hw, ant_strides)?;
            let eval_o2o = omni.detect_head.head_mode() == HeadMode::O2o;
            let head_mode = if eval_o2o { HeadMode::O2o } else { HeadMode::O2m };
            let use_iou = omni.detect_head.has_iou_head && self.iou_alpha > 0.0;
            let eff_iou_alpha = if use_iou { self.iou_alpha } else { 0.0 };
            let floor = self.nms.candidate_conf_for(head_mode);
            let det_anchors_t = cached_omni_anchors_tensor(device, pixel_hw, &det_strides)?;
            let ant_anchors_t = cached_omni_anchors_tensor(device, pixel_hw, ant_strides)?;
            let (det_s01, det_s23) = pack_strides_key(&det_strides);
            let (ant_s01, ant_s23) = pack_strides_key(ant_strides);

            let prev_state = self.rollout.state();
            let (_, _, h_op, w_op) = prev_state.context.dims4()?;
            let want_fusion = self.use_predictive_fusion && omni.predictive_gate.is_some();
            let has_prev_action = prev_action_tensor.is_some();
            let has_memory = prev_state.memory.is_some();
            let has_pending_null_mem = self.pending_null_memory.is_some();
            let run_action_transition = has_prev_action && (want_fusion || has_memory);
            let need_null_mem = has_memory && !has_pending_null_mem;
            let need_null_prior = want_fusion && self.pending_prior.is_none();
            let run_null_transition = !has_prev_action && (need_null_mem || need_null_prior);
            let run_transition = run_action_transition || run_null_transition;
            let transition_emit_future =
                (run_action_transition && want_fusion) || (run_null_transition && need_null_prior);
            let use_pending_prior_in = want_fusion && !transition_emit_future && self.pending_prior.is_some();
            let used_prior = transition_emit_future || use_pending_prior_in;
            let feedback_fused_neck = self.feedback_fused_neck();
            let feedback_fused = used_prior && feedback_fused_neck;
            let need_prev_prior_spatial = transition_emit_future || omni.dynamics.has_memory_gate();
            let mem_dt = memory_dtype(model, dtype);
            let (frame_energy, rel_params) = prepare_planned_reliability(
                &self.reliability_policy,
                &self.surprise_tracker,
                frame,
                used_prior,
                device,
            )?;
            let use_reliability_gate = rel_params.is_some();
            let emit_anticipated = self.emit_anticipated;
            let sample_cfg = *self.rollout.sample_config();
            let has_rd = emit_anticipated && self.emit_reward_done && omni.dynamics.has_reward_done();
            let need_null_step = emit_anticipated
                || (use_history && !has_prev_action)
                || (run_null_transition && !use_history);
            let null_step_tensor =
                need_null_step.then(|| self.rollout.null_action_step_tensor(use_history)).transpose()?;
            let stochastic_z0 = (emit_anticipated && !sample_cfg.deterministic_init)
                .then(|| {
                    let mut rng = Rng::seed(folo_data::mix_seed(&[
                        prev_state.seed,
                        prev_state.philox_counter,
                        0x5445_4D50,
                    ]));
                    Tensor::randn_on([1, c_z, h_op, w_op], 0.0, 1.0, dtype, device, &mut rng)
                })
                .transpose()?;

            let resolved_prev_n3 = if omni.object_prior.is_some() && context_len >= 2 {
                self.resolve_prev_n3(&prev_state.context)?
            } else {
                None
            };
            let resolved_prev_prior = if omni.object_prior.is_some() && run_transition {
                self.resolve_prev_prepared_prior(&prev_state.context)?
            } else {
                None
            };

            let next_action_history = if use_history {
                let step_tok = prev_action_tensor.or(null_step_tensor.as_ref()).expect("step_tok");
                let tail = prev_state.action_history.narrow(1, 1, context_len - 1)?;
                ensure_tight_dense(&Tensor::cat(&[tail, step_tok.clone()], 1)?)?
            } else {
                prev_state.action_history.clone()
            };
            let emit_no_prior_obs = self.reliability_policy.enabled && !use_reliability_gate;

            let externals = self.rollout.externals();
            let list_model_ext = |f: &mut dyn FnMut(&Tensor)| {
                externals.iter().for_each(&mut *f);
            };
            let list_det_ext = |f: &mut dyn FnMut(&Tensor)| {
                externals.iter().for_each(&mut *f);
                f(&det_anchors_t);
            };
            let list_ant_ext = |f: &mut dyn FnMut(&Tensor)| {
                externals.iter().for_each(&mut *f);
                f(&ant_anchors_t);
            };

            // Stage 1: Optional action/null dynamics transition in `self.dynamics_plans`.
            let (action_prior, computed_live_mem) = if run_transition {
                let full_prev_action = if use_history {
                    &next_action_history
                } else {
                    prev_action_tensor.or(null_step_tensor.as_ref()).expect("step_tok")
                };
                let mut t_inputs: Vec<&Tensor> = Vec::with_capacity(5);
                t_inputs.extend([&prev_state.context, full_prev_action]);
                let prev_mem_idx = push_opt_input(&mut t_inputs, prev_state.memory.as_ref());
                let prev_prior_idxs = resolved_prev_prior.as_ref().map(|pp| {
                    let si = push_opt_input(&mut t_inputs, need_prev_prior_spatial.then_some(&pp.spatial));
                    let ci = push_opt_input(&mut t_inputs, Some(&pp.cond)).expect("cond");
                    (si, ci)
                });
                let trans_flags: u64 = (u64::from(transition_emit_future))
                    | (u64::from(has_memory) << 1)
                    | (u64::from(use_history) << 2)
                    | (u64::from(prev_prior_idxs.is_some()) << 3)
                    | (u64::from(dtype == DType::F16) << 4)
                    | (u64::from(need_prev_prior_spatial) << 5)
                    | (u64::from(mem_dt == DType::F32) << 6)
                    | (u64::from(crate::model::fused_omni_ops_enabled()) << 7);
                let trans_key: TransitionPlanKey = [
                    STAGE_TRANSITION,
                    trans_flags,
                    context_len as u64,
                    canonical_f32_bits(sample_cfg.context_noise_level) as u64,
                    u64::from(omni.object_prior.is_some()),
                    h_op as u64,
                    w_op as u64,
                ];
                let recorded_mask = Cell::new(None::<u16>);
                let t_outs = self.dynamics_plans.run_many::<OmniError>(
                    &trans_key,
                    &t_inputs,
                    &list_model_ext,
                    |ins| {
                        let prev_ctx = ins[0];
                        let full_act = ins[1];
                        let z0 = Tensor::zeros_with([1, c_z, h_op, w_op], dtype, device)?;
                        let t0 = Tensor::zeros_with([1], dtype, device)?;
                        let tau_v = if sample_cfg.context_noise_level == 0.0 {
                            0.0
                        } else {
                            sample_cfg.context_noise_level
                        };
                        let tau = Tensor::full_with([1], tau_v as f64, dtype, device)?;
                        let prev_mem = prev_mem_idx.map(|mi| ins[mi]);
                        let (fp, mem_out) = if transition_emit_future {
                            let prev_pp = prev_prior_idxs.map(|(si, ci)| PreparedObjectPrior {
                                spatial: ins[si.expect("prev_prior.spatial")].clone(),
                                cond: ins[ci].clone(),
                                grounding: None,
                            });
                            omni.predict_future_and_memory_only(
                                &z0,
                                prev_ctx,
                                &t0,
                                &tau,
                                full_act,
                                prev_mem,
                                prev_pp.as_ref(),
                                true,
                            )?
                        } else {
                            let prev_spatial = prev_prior_idxs.and_then(|(si, _)| si.map(|i| ins[i]));
                            let prev_cond = prev_prior_idxs.map(|(_, ci)| ins[ci]);
                            let m = omni.dynamics.forward_memory_only(
                                &z0,
                                prev_ctx,
                                &t0,
                                &tau,
                                full_act,
                                prev_mem,
                                prev_spatial,
                                prev_cond,
                            )?;
                            (None, m)
                        };
                        let mem_cast = validate_memory_out(
                            has_memory,
                            mem_out,
                            mem_dt,
                            false,
                            "TemporalDetectEngine::detect_next: stateful model omitted memory_out",
                        )?;
                        let mut mask = 0u16;
                        let mut out = Vec::with_capacity(4);
                        if let Some(fp) = fp {
                            out.extend([fp.f3, fp.f4, fp.f5]);
                            mask |= SLOT_TRANS_FUTURE;
                        }
                        if let Some(m) = mem_cast {
                            out.push(m);
                            mask |= SLOT_TRANS_LIVE_MEM;
                        }
                        recorded_mask.set(Some(mask));
                        Ok(out)
                    },
                )?;
                let t_mask = resolve_slot_mask(
                    recorded_mask.get(),
                    &mut self.transition_slot_masks,
                    trans_key,
                    "TemporalDetectEngine::transition",
                )?;
                let mut iter = t_outs.into_iter();
                let fp = take_future_pyramid(t_mask, SLOT_TRANS_FUTURE, &mut iter);
                let mem = take_slot(t_mask, SLOT_TRANS_LIVE_MEM, &mut iter);
                (fp, mem)
            } else {
                (None, None)
            };

            // Stage 2: Perception + PredictiveFusionGate + DetectHead + ObjectPrior + context roll
            // in `self.detect_plans` (reused identically across `prev_action = None / Some(...)`).
            let active_prior_ref = action_prior
                .as_ref()
                .or_else(|| use_pending_prior_in.then_some(self.pending_prior.as_ref()).flatten());
            let mut d_inputs: Vec<&Tensor> = Vec::with_capacity(7);
            d_inputs.extend([&frame_input, &prev_state.context]);
            let active_prior_idxs = active_prior_ref.map(|pp| {
                (
                    push_opt_input(&mut d_inputs, Some(&pp.f3)).expect("f3"),
                    push_opt_input(&mut d_inputs, Some(&pp.f4)).expect("f4"),
                    push_opt_input(&mut d_inputs, Some(&pp.f5)).expect("f5"),
                )
            });
            let prev_n3_idx = push_opt_input(&mut d_inputs, resolved_prev_n3.as_ref());
            let rel_params_idx = push_opt_input(&mut d_inputs, rel_params.as_ref());

            let detect_flags: u64 = (u64::from(is_pixel_identity))
                | (u64::from(used_prior) << 1)
                | (u64::from(prev_n3_idx.is_some()) << 2)
                | (u64::from(eval_o2o) << 3)
                | (u64::from(use_iou) << 4)
                | (u64::from(has_rd) << 5)
                | (u64::from(omni.object_prior.is_some()) << 6)
                | (u64::from(omni.predictive_gate.is_some()) << 7)
                | (u64::from(feedback_fused_neck) << 8)
                | (u64::from(use_reliability_gate) << 9)
                | (u64::from(emit_no_prior_obs) << 10)
                | (u64::from(crate::model::fused_omni_ops_enabled()) << 11)
                | (u64::from(det_strides.len() == 4) << 12);
            let detect_key: DetectPlanKey = [
                detect_flags,
                u64::from(dtype == DType::F16),
                context_len as u64,
                pixel_hw[0] as u64,
                pixel_hw[1] as u64,
                (floor.to_bits() as u64) | ((canonical_f32_bits(eff_iou_alpha) as u64) << 32),
                num_classes as u64,
                det_s01,
                det_s23,
                h_op as u64,
                w_op as u64,
            ];
            let recorded_det_mask = Cell::new(None::<u16>);
            let d_outs =
                self.detect_plans.run_many::<OmniError>(&detect_key, &d_inputs, &list_det_ext, |ins| {
                    let frame_latent = if is_pixel_identity {
                        rgb8_u8_to_neg_one_gpu(ins[0], device, dtype)?
                    } else {
                        ins[0].clone()
                    };
                    let prev_ctx = ins[1];
                    let (neck_raw, scene_vec) = encode_neck_and_scene(omni, &frame_latent)?;
                    let prior_fp = active_prior_idxs.map(|(i3, i4, i5)| FuturePyramid {
                        f3: ins[i3].clone(),
                        f4: ins[i4].clone(),
                        f5: ins[i5].clone(),
                    });
                    let (neck_for_det, telemetry_t) =
                        match (want_fusion, &omni.predictive_gate, prior_fp.as_ref(), rel_params_idx) {
                            (true, Some(gate), Some(prior), Some(rpi)) => {
                                let (fused, tele) =
                                    gate.forward_gated_with_telemetry(&neck_raw, prior, ins[rpi])?;
                                (fused, Some(tele))
                            }
                            (true, Some(gate), Some(prior), None) => (gate.forward(&neck_raw, prior)?, None),
                            _ => {
                                let obs_t = if emit_no_prior_obs {
                                    Some(crate::uncertainty::surprise::neck_obs_l1_device(&neck_raw)?)
                                } else {
                                    None
                                };
                                (neck_raw.clone(), obs_t)
                            }
                        };
                    let (det_head, cls_maps_det) =
                        omni.detect_head.forward_with_cls_maps_mode(&neck_for_det, pixel_hw, true)?;
                    let Some(det_cands) = gpu_detect_candidates_in_plan(
                        &det_head.box_raw,
                        &det_head.cls_raw,
                        det_head.iou_raw.as_ref(),
                        &det_anchors_t,
                        reg_max,
                        num_classes,
                        floor,
                        eff_iou_alpha,
                    )?
                    else {
                        return Ok(Vec::new());
                    };
                    drop(det_head);

                    let neck_for_feedback = if feedback_fused { &neck_for_det } else { &neck_raw };
                    let prepared_prior = build_prepared_prior_from_neck(
                        omni,
                        neck_for_feedback,
                        cls_maps_det,
                        scene_vec,
                        (feedback_fused || !used_prior) && !eval_o2o,
                        prev_n3_idx.map(|pi| ins[pi]),
                        has_rd,
                    )?;
                    let next_prev_n3_t = (omni.object_prior.is_some() && context_len >= 2)
                        .then_some(if feedback_fused { neck_for_det.n3 } else { neck_raw.n3 });
                    let next_ctx_emitted = context_len > 1 || is_pixel_identity;
                    let next_context = if context_len > 1 {
                        Tensor::cat(&[prev_ctx.narrow(1, c_z, c_z * (context_len - 1))?, frame_latent], 1)?
                    } else {
                        frame_latent
                    };

                    let mut mask = 0u16;
                    let mut out = Vec::with_capacity(7);
                    out.push(det_cands);
                    if next_ctx_emitted {
                        out.push(next_context);
                        mask |= SLOT_DET_NEXT_CTX;
                    }
                    if let Some(pn3) = next_prev_n3_t {
                        out.push(pn3);
                        mask |= SLOT_DET_NEXT_PREV_N3;
                    }
                    if let Some(pp) = prepared_prior {
                        out.extend([pp.spatial, pp.cond]);
                        mask |= SLOT_DET_PRIOR_SPATIAL | SLOT_DET_PRIOR_COND;
                        if let Some(g) = pp.grounding {
                            out.push(g);
                            mask |= SLOT_DET_PRIOR_GROUNDING;
                        }
                    }
                    if let Some(tele) = telemetry_t {
                        out.push(tele);
                        mask |= SLOT_DET_TELEMETRY;
                    }
                    recorded_det_mask.set(Some(mask));
                    Ok(out)
                })?;

            if d_outs.is_empty() {
                return Ok(None);
            }

            let d_mask = resolve_slot_mask(
                recorded_det_mask.get(),
                &mut self.detect_slot_masks,
                detect_key,
                "TemporalDetectEngine::detect",
            )?;
            let mut d_iter = d_outs.into_iter();
            let det_cands = d_iter.next().expect("det_cands");
            let next_context = match take_slot(d_mask, SLOT_DET_NEXT_CTX, &mut d_iter) {
                Some(c) => c,
                None => ensure_tight_dense(&frame_input)?,
            };
            let next_prev_n3 = take_slot(d_mask, SLOT_DET_NEXT_PREV_N3, &mut d_iter);
            let next_prepared_prior_full = ((d_mask & SLOT_DET_PRIOR_SPATIAL) != 0
                && (d_mask & SLOT_DET_PRIOR_COND) != 0)
                .then(|| PreparedObjectPrior {
                    spatial: d_iter.next().expect("next_prior_spatial"),
                    cond: d_iter.next().expect("next_prior_cond"),
                    grounding: take_slot(d_mask, SLOT_DET_PRIOR_GROUNDING, &mut d_iter),
                });
            let telemetry_t = take_slot(d_mask, SLOT_DET_TELEMETRY, &mut d_iter);
            let next_live_memory = computed_live_mem
                .or_else(|| if has_memory { self.pending_null_memory.clone() } else { None });

            // Stage 3: Optional speculative next-frame dynamics + anticipated DetectHead in
            // `self.dynamics_plans`.
            let (next_future, next_null_memory, ant_cands, reward_done_f32) = if emit_anticipated {
                let null_step = null_step_tensor.as_ref().expect("null_step");
                let mut a_inputs: Vec<&Tensor> = Vec::with_capacity(8);
                a_inputs.extend([&next_context, null_step]);
                let hist_idx = push_opt_input(&mut a_inputs, use_history.then_some(&next_action_history));
                let mem_idx = push_opt_input(&mut a_inputs, next_live_memory.as_ref());
                let pp_idxs = next_prepared_prior_full.as_ref().map(|pp| {
                    (
                        push_opt_input(&mut a_inputs, Some(&pp.spatial)).expect("spatial"),
                        push_opt_input(&mut a_inputs, Some(&pp.cond)).expect("cond"),
                        push_opt_input(&mut a_inputs, pp.grounding.as_ref()),
                    )
                });
                let stoch_z0_idx = push_opt_input(&mut a_inputs, stochastic_z0.as_ref());
                let (sched_tag, sched_param_bits) = sample_cfg.schedule.plan_key_parts();
                let ant_flags: u64 = (u64::from(has_memory))
                    | (u64::from(use_history) << 1)
                    | (u64::from(pp_idxs.is_some()) << 2)
                    | (u64::from(pp_idxs.is_some_and(|(_, _, gi)| gi.is_some())) << 3)
                    | (u64::from(stoch_z0_idx.is_some()) << 4)
                    | (u64::from(eval_o2o) << 5)
                    | (u64::from(use_iou) << 6)
                    | (u64::from(has_rd) << 7)
                    | (u64::from(sample_cfg.deterministic_init) << 8)
                    | (u64::from(sample_cfg.clamp_output) << 9)
                    | (u64::from(dtype == DType::F16) << 10)
                    | (u64::from(mem_dt == DType::F32) << 11)
                    | (u64::from(sample_cfg.color_feedback) << 12)
                    | (u64::from(sample_cfg.antithetic_mean) << 13)
                    | (u64::from(sample_cfg.motion_feedback) << 14)
                    | (u64::from(crate::model::fused_omni_ops_enabled()) << 15);
                let ant_key: AnticipatePlanKey = [
                    STAGE_ANTICIPATE,
                    ant_flags,
                    context_len as u64,
                    pixel_hw[0] as u64,
                    pixel_hw[1] as u64,
                    (floor.to_bits() as u64) | ((canonical_f32_bits(eff_iou_alpha) as u64) << 32),
                    sample_cfg.solver.plan_tag(),
                    sample_cfg.num_steps as u64,
                    canonical_f32_bits(sample_cfg.cfg_scale) as u64,
                    canonical_f32_bits(sample_cfg.context_noise_level) as u64,
                    canonical_f32_bits(sample_cfg.cfg_rescale) as u64,
                    sched_tag,
                    sched_param_bits,
                    num_classes as u64,
                    ant_s01,
                    ant_s23,
                    h_op as u64,
                    w_op as u64,
                ];
                let recorded_ant_mask = Cell::new(None::<u16>);
                let a_outs =
                    self.dynamics_plans.run_many::<OmniError>(&ant_key, &a_inputs, &list_ant_ext, |ins| {
                        let ctx_in = ins[0];
                        let null_tok = ins[1].clone();
                        let full_null_act = if let Some(hi) = hist_idx {
                            Tensor::cat(&[ins[hi].narrow(1, 1, context_len - 1)?, null_tok], 1)?
                        } else {
                            null_tok
                        };
                        let z0_prior = match stoch_z0_idx {
                            Some(zi) => ins[zi].clone(),
                            None => Tensor::zeros_with([1, c_z, h_op, w_op], dtype, device)?,
                        };
                        let mem_in = mem_idx.map(|mi| ins[mi]);
                        let pp_in = pp_idxs.map(|(si, ci, gi)| PreparedObjectPrior {
                            spatial: ins[si].clone(),
                            cond: ins[ci].clone(),
                            grounding: gi.map(|i| ins[i].clone()),
                        });
                        let (fp_opt, null_mem_out, rew_t, done_t) = eval_prior_step(
                            model,
                            ctx_in,
                            &full_null_act,
                            &z0_prior,
                            mem_in,
                            pp_in.as_ref(),
                            &sample_cfg,
                            has_rd,
                            dtype,
                            device,
                        )?;
                        let mut mask = 0u16;
                        let mut out = Vec::with_capacity(6);
                        if let Some(fp) = fp_opt {
                            let (ant_head, _) = omni.detect_head.forward_with_cls_maps_mode(
                                &fp.as_neck_features(),
                                pixel_hw,
                                true,
                            )?;
                            let Some(ant_cands) = gpu_detect_candidates_in_plan(
                                &ant_head.box_raw,
                                &ant_head.cls_raw,
                                ant_head.iou_raw.as_ref(),
                                &ant_anchors_t,
                                reg_max,
                                num_classes,
                                floor,
                                eff_iou_alpha,
                            )?
                            else {
                                return Ok(Vec::new());
                            };
                            drop(ant_head);
                            out.extend([fp.f3, fp.f4, fp.f5]);
                            mask |= SLOT_ANT_FUTURE;
                            if let Some(nm) = validate_memory_out(
                                has_memory,
                                null_mem_out,
                                mem_dt,
                                false,
                                "TemporalDetectEngine: stateful model omitted memory_out during prior step",
                            )? {
                                out.push(nm);
                                mask |= SLOT_ANT_NULL_MEM;
                            }
                            out.push(ant_cands);
                            mask |= SLOT_ANT_CANDS;
                        }
                        if let (Some(r), Some(d)) = (rew_t, done_t) {
                            let packed = if r.dtype() == d.dtype() {
                                Tensor::cat(&[r.reshape([1])?, d.reshape([2])?], 0)?
                            } else {
                                let rf = cast_dtype(r, DType::F32)?;
                                let df = cast_dtype(d, DType::F32)?;
                                Tensor::cat(&[rf.reshape([1])?, df.reshape([2])?], 0)?
                            };
                            out.push(packed);
                            mask |= SLOT_ANT_REWARD_DONE;
                        }
                        recorded_ant_mask.set(Some(mask));
                        Ok(out)
                    })?;
                if a_outs.is_empty() {
                    return Ok(None);
                }
                let a_mask = resolve_slot_mask(
                    recorded_ant_mask.get(),
                    &mut self.anticipate_slot_masks,
                    ant_key,
                    "TemporalDetectEngine::anticipate",
                )?;
                let mut a_iter = a_outs.into_iter();
                (
                    take_future_pyramid(a_mask, SLOT_ANT_FUTURE, &mut a_iter),
                    take_slot(a_mask, SLOT_ANT_NULL_MEM, &mut a_iter),
                    take_slot(a_mask, SLOT_ANT_CANDS, &mut a_iter),
                    take_slot(a_mask, SLOT_ANT_REWARD_DONE, &mut a_iter),
                )
            } else {
                (None, None, None, None)
            };

            // ONE single GPU->CPU submission downloading ALL host-needed tensors together.
            const W: usize = DETECT_RECORD_WORDS;
            let (det_cands_slice, det_cap, det_row_words) =
                slice_candidate_prefix(&det_cands, det_num_anchors)?;
            let (ant_cands_slice, ant_cap, ant_row_words) = match ant_cands.as_ref() {
                Some(t) => {
                    let (s, c, rw) = slice_candidate_prefix(t, ant_num_anchors)?;
                    (Some(s), c, rw)
                }
                None => (None, 0, 0),
            };

            let mut dl: Vec<&Tensor> = Vec::with_capacity(4);
            dl.push(&det_cands_slice);
            if let Some(ref t) = ant_cands_slice {
                dl.push(t);
            }
            if let Some(ref t) = reward_done_f32 {
                dl.push(t);
            }
            if let Some(ref t) = telemetry_t {
                dl.push(t);
            }
            let mut host = folo_gpu::download_many(&gpu_ctx, &dl)?.into_iter();
            let det_cands_h = host.next().expect("det_cands host").to_vec::<u32>()?;
            let ant_cands_h = ant_cands_slice
                .as_ref()
                .map(|_| host.next().expect("ant_cands host").to_vec::<u32>())
                .transpose()?;
            let rd_h = reward_done_f32
                .as_ref()
                .map(|_| host_tensor_to_f32_vec(&host.next().expect("rd host")))
                .transpose()?;
            let tele_h = telemetry_t
                .as_ref()
                .map(|_| host_tensor_to_f32_vec(&host.next().expect("telemetry host")))
                .transpose()?;

            let det_n = det_cands_h[0] as usize;
            ensure_omni!(
                det_n <= det_num_anchors,
                "detect_candidates: {det_n} candidates for {det_num_anchors} anchors"
            );
            let ant_n = ant_cands_h
                .as_ref()
                .map(|v| {
                    let n = v[0] as usize;
                    ensure_omni!(
                        n <= ant_num_anchors,
                        "detect_candidates: {n} anticipated candidates for {ant_num_anchors} anchors"
                    );
                    Ok(n)
                })
                .transpose()?;

            let det_tail_t = (det_n > det_cap)
                .then(|| det_cands.narrow(1, det_row_words, W * (det_n - det_cap)))
                .transpose()?;
            let ant_tail_t = match (&ant_cands, ant_n) {
                (Some(ac), Some(n)) if n > ant_cap => Some(ac.narrow(1, ant_row_words, W * (n - ant_cap))?),
                _ => None,
            };
            let (det_tail_h, ant_tail_h) = if det_tail_t.is_some() || ant_tail_t.is_some() {
                let mut tail_dl: Vec<&Tensor> = Vec::with_capacity(2);
                if let Some(ref t) = det_tail_t {
                    tail_dl.push(t);
                }
                if let Some(ref t) = ant_tail_t {
                    tail_dl.push(t);
                }
                let mut th = folo_gpu::download_many(&gpu_ctx, &tail_dl)?.into_iter();
                (
                    det_tail_t.as_ref().map(|_| th.next().expect("det tail").to_vec::<u32>()).transpose()?,
                    ant_tail_t.as_ref().map(|_| th.next().expect("ant tail").to_vec::<u32>()).transpose()?,
                )
            } else {
                (None, None)
            };

            let dfl_margin = omni.detect_head.dfl_margin;
            let detections = decode_cands_with_tail(
                &det_cands_h,
                det_tail_h.as_deref(),
                det_n,
                det_cap,
                head_mode,
                &self.nms,
                dfl_margin,
            );
            let anticipated_detections = match (&ant_cands_h, ant_n) {
                (Some(ac_h), Some(n)) => decode_cands_with_tail(
                    ac_h,
                    ant_tail_h.as_deref(),
                    n,
                    ant_cap,
                    head_mode,
                    &self.nms,
                    dfl_margin,
                ),
                _ => Vec::new(),
            };
            let (reward, done_prob) = match rd_h {
                Some(v) => {
                    ensure_omni!(
                        v.len() == 3,
                        "TemporalDetectEngine: packed reward/done expected 3 values, got {}",
                        v.len()
                    );
                    (Some(symexp_f32(v[0])), Some(done_prob_from_logits(v[1], v[2])?))
                }
                None => (None, None),
            };

            let next_prepared_prior = next_prepared_prior_full.map(|pp| PreparedObjectPrior {
                spatial: pp.spatial,
                cond: pp.cond,
                grounding: None,
            });
            let state_prev_n3 =
                if omni.object_prior.is_some() && context_len >= 2 { resolved_prev_n3 } else { None };
            let state_prev_n3_tag =
                state_prev_n3.as_ref().map(|_| self.rollout.make_prev_n3_tag(&next_context));
            let candidate_state = OmniRolloutState {
                context: next_context,
                action_history: next_action_history,
                memory: next_live_memory,
                last_future: next_future.clone(),
                prev_n3: state_prev_n3,
                prev_n3_tag: state_prev_n3_tag,
                step: prev_state.step + 1,
                seed: prev_state.seed,
                philox_counter: prev_state.philox_counter + u64::from(emit_anticipated),
            };
            let next_frame_index = self.frame_index + 1;
            let (uncertainty, final_used_prior) = resolve_planned_telemetry(
                tele_h,
                used_prior,
                false,
                &self.reliability_policy,
                &mut self.surprise_tracker,
                frame_energy,
            )?;
            self.commit_frame_state(
                candidate_state,
                next_future,
                next_null_memory,
                next_prev_n3,
                next_prepared_prior,
                next_frame_index,
            );
            Ok(Some(TemporalDetectOutput {
                frame_index: next_frame_index,
                detections,
                anticipated_detections,
                reward,
                done_prob,
                used_prior: final_used_prior,
                persistent_objects: Vec::new(),
                tracks: Vec::new(),
                uncertainty,
            }))
        })
    }
}
