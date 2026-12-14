//! Unified single-plan GPU execution path for [`TemporalDetectEngine::detect_next`].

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
    host_tensor_to_f32_vec, rgb8_u8_to_neg_one_gpu, slice_candidate_prefix, upload_rgb8_image_gpu,
    validated_total_anchors_for_hw,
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

pub(super) type TemporalPlanKey = [u64; 20];

const SLOT_NEXT_CTX: u16 = 1 << 1;
const SLOT_NEXT_ACT_HIST: u16 = 1 << 2;
const SLOT_NEXT_LIVE_MEM: u16 = 1 << 3;
const SLOT_NEXT_PREV_N3: u16 = 1 << 4;
const SLOT_NEXT_PRIOR_SPATIAL: u16 = 1 << 5;
const SLOT_NEXT_PRIOR_COND: u16 = 1 << 6;
const SLOT_NEXT_FUTURE: u16 = 1 << 7;
const SLOT_NEXT_NULL_MEM: u16 = 1 << 8;
const SLOT_ANT_CANDS: u16 = 1 << 9;
const SLOT_REWARD_DONE: u16 = 1 << 11;
const SLOT_TELEMETRY: u16 = 1 << 12;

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
            let strides = omni.detect_head.strides;
            let reg_max = omni.detect_head.reg_max;
            let num_classes = omni.detect_head.num_classes;
            let num_anchors = validated_total_anchors_for_hw(pixel_hw, strides)?;
            let eval_o2o = omni.detect_head.head_mode() == HeadMode::O2o;
            let head_mode = if eval_o2o { HeadMode::O2o } else { HeadMode::O2m };
            let use_iou = omni.detect_head.has_iou_head && self.iou_alpha > 0.0;
            let eff_iou_alpha = if use_iou { self.iou_alpha } else { 0.0 };
            let anchors_t = cached_omni_anchors_tensor(device, pixel_hw, strides)?;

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

            let mut active_inputs: Vec<&Tensor> = Vec::with_capacity(15);
            active_inputs.extend([&frame_input, &prev_state.context]);
            let hist_idx =
                push_opt_input(&mut active_inputs, use_history.then_some(&prev_state.action_history));
            let prev_act_idx = push_opt_input(&mut active_inputs, prev_action_tensor);
            let null_step_idx = push_opt_input(&mut active_inputs, null_step_tensor.as_ref());
            let prev_mem_idx = push_opt_input(
                &mut active_inputs,
                run_transition.then_some(prev_state.memory.as_ref()).flatten(),
            );
            let prev_n3_idx = push_opt_input(&mut active_inputs, resolved_prev_n3.as_ref());
            let prev_prior_idxs = resolved_prev_prior.as_ref().map(|pp| {
                let si = push_opt_input(&mut active_inputs, need_prev_prior_spatial.then_some(&pp.spatial));
                let ci = push_opt_input(&mut active_inputs, Some(&pp.cond)).expect("cond");
                (si, ci)
            });
            let pending_prior_idxs = if use_pending_prior_in && let Some(ref pp) = self.pending_prior {
                Some((
                    push_opt_input(&mut active_inputs, Some(&pp.f3)).expect("f3"),
                    push_opt_input(&mut active_inputs, Some(&pp.f4)).expect("f4"),
                    push_opt_input(&mut active_inputs, Some(&pp.f5)).expect("f5"),
                ))
            } else {
                None
            };
            let pending_null_mem_idx = push_opt_input(
                &mut active_inputs,
                (!run_transition && emit_anticipated).then_some(self.pending_null_memory.as_ref()).flatten(),
            );
            let stoch_z0_idx = push_opt_input(&mut active_inputs, stochastic_z0.as_ref());
            let rel_params_idx = push_opt_input(&mut active_inputs, rel_params.as_ref());

            let emit_no_prior_obs = self.reliability_policy.enabled && !use_reliability_gate;
            let (sched_tag, sched_param_bits) = sample_cfg.schedule.plan_key_parts();
            let flags: u64 = (u64::from(is_pixel_identity))
                | (u64::from(want_fusion) << 1)
                | (u64::from(has_prev_action) << 2)
                | (u64::from(run_action_transition) << 3)
                | (u64::from(run_null_transition) << 4)
                | (u64::from(use_pending_prior_in) << 5)
                | (u64::from(has_memory) << 6)
                | (u64::from(has_pending_null_mem) << 7)
                | (u64::from(prev_n3_idx.is_some()) << 8)
                | (u64::from(prev_prior_idxs.is_some()) << 9)
                | (u64::from(emit_anticipated) << 10)
                | (u64::from(eval_o2o) << 11)
                | (u64::from(use_iou) << 12)
                | (u64::from(has_rd) << 13)
                | (u64::from(use_history) << 14)
                | (u64::from(sample_cfg.deterministic_init) << 15)
                | (u64::from(sample_cfg.clamp_output) << 16)
                | (u64::from(transition_emit_future) << 17)
                | (u64::from(feedback_fused_neck) << 18)
                | (u64::from(need_prev_prior_spatial) << 19)
                | (u64::from(mem_dt == DType::F32) << 20)
                | (u64::from(use_reliability_gate) << 21)
                | (u64::from(emit_no_prior_obs) << 22);
            let floor = self.nms.candidate_conf_for(head_mode);
            let plan_key: TemporalPlanKey = [
                flags,
                u64::from(dtype == DType::F16),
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
                u64::from(pending_null_mem_idx.is_some()),
                u64::from(stoch_z0_idx.is_some()),
                u64::from(omni.object_prior.is_some()),
                u64::from(omni.predictive_gate.is_some()),
                num_classes as u64,
                (strides[0] as u64) | ((strides[1] as u64) << 32),
                strides[2] as u64,
            ];
            let slot_key = (plan_key, h_op, w_op);
            let externals = self.rollout.externals();
            let list_ext = |f: &mut dyn FnMut(&Tensor)| {
                externals.iter().for_each(&mut *f);
                f(&anchors_t);
            };

            let recorded_mask = Cell::new(None::<u16>);
            let outs =
                self.detect_plans.run_many::<OmniError>(&plan_key, &active_inputs, &list_ext, |ins| {
                    let frame_latent = if is_pixel_identity {
                        rgb8_u8_to_neg_one_gpu(ins[0], device, dtype)?
                    } else {
                        ins[0].clone()
                    };
                    let prev_ctx = ins[1];
                    let (neck_raw, scene_vec) = encode_neck_and_scene(omni, &frame_latent)?;

                    let step_tok =
                        || ins[prev_act_idx.unwrap_or_else(|| null_step_idx.expect("null_step"))].clone();
                    let next_act_hist = hist_idx
                        .map(|hi| Tensor::cat(&[ins[hi].narrow(1, 1, context_len - 1)?, step_tok()], 1))
                        .transpose()?;

                    let (action_prior, computed_live_mem) = if run_transition {
                        let full_act = next_act_hist.clone().unwrap_or_else(step_tok);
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
                                &full_act,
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
                                &full_act,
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
                        (fp, mem_cast)
                    } else {
                        (None, None)
                    };

                    let pending_fp = pending_prior_idxs.map(|(i3, i4, i5)| FuturePyramid {
                        f3: ins[i3].clone(),
                        f4: ins[i4].clone(),
                        f5: ins[i5].clone(),
                    });
                    let active_prior = action_prior.as_ref().or(pending_fp.as_ref());
                    let (neck_for_det, telemetry_t) =
                        match (want_fusion, &omni.predictive_gate, active_prior, rel_params_idx) {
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
                        &anchors_t,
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
                    let mut out = Vec::with_capacity(12);
                    out.push(det_cands);
                    if next_ctx_emitted {
                        out.push(next_context.clone());
                        mask |= SLOT_NEXT_CTX;
                    }
                    if let Some(ref ah) = next_act_hist {
                        out.push(ah.clone());
                        mask |= SLOT_NEXT_ACT_HIST;
                    }
                    if let Some(ref lm) = computed_live_mem {
                        out.push(lm.clone());
                        mask |= SLOT_NEXT_LIVE_MEM;
                    }
                    if let Some(pn3) = next_prev_n3_t {
                        out.push(pn3);
                        mask |= SLOT_NEXT_PREV_N3;
                    }
                    if let Some(ref pp) = prepared_prior {
                        out.extend([pp.spatial.clone(), pp.cond.clone()]);
                        mask |= SLOT_NEXT_PRIOR_SPATIAL | SLOT_NEXT_PRIOR_COND;
                    }

                    if emit_anticipated {
                        let null_step = ins[null_step_idx.expect("null_step")].clone();
                        let full_null_act = if let Some(ref ah) = next_act_hist {
                            Tensor::cat(&[ah.narrow(1, 1, context_len - 1)?, null_step], 1)?
                        } else {
                            null_step
                        };
                        let z0_prior = match stoch_z0_idx {
                            Some(zi) => ins[zi].clone(),
                            None => Tensor::zeros_with([1, c_z, h_op, w_op], dtype, device)?,
                        };
                        let mem_for_prior =
                            computed_live_mem.as_ref().or_else(|| pending_null_mem_idx.map(|mi| ins[mi]));
                        let (fp_opt, null_mem_out, rew_t, done_t) = eval_prior_step(
                            model,
                            &next_context,
                            &full_null_act,
                            &z0_prior,
                            mem_for_prior,
                            prepared_prior.as_ref(),
                            &sample_cfg,
                            has_rd,
                            dtype,
                            device,
                        )?;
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
                                &anchors_t,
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
                            mask |= SLOT_NEXT_FUTURE;
                            if let Some(nm) = validate_memory_out(
                                has_memory,
                                null_mem_out,
                                mem_dt,
                                false,
                                "TemporalDetectEngine: stateful model omitted memory_out during prior step",
                            )? {
                                out.push(nm);
                                mask |= SLOT_NEXT_NULL_MEM;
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
                            mask |= SLOT_REWARD_DONE;
                        }
                    }
                    if let Some(tele) = telemetry_t {
                        out.push(tele);
                        mask |= SLOT_TELEMETRY;
                    }
                    recorded_mask.set(Some(mask));
                    Ok(out)
                })?;

            if outs.is_empty() {
                return Ok(None);
            }

            let slot_mask = resolve_slot_mask(
                recorded_mask.get(),
                &mut self.slot_masks,
                slot_key,
                "TemporalDetectEngine",
            )?;
            let mut iter = outs.into_iter();
            let det_cands = iter.next().expect("det_cands");
            let next_context = match take_slot(slot_mask, SLOT_NEXT_CTX, &mut iter) {
                Some(c) => c,
                None => ensure_tight_dense(&frame_input)?,
            };
            let next_action_history = take_slot(slot_mask, SLOT_NEXT_ACT_HIST, &mut iter)
                .unwrap_or_else(|| prev_state.action_history.clone());
            let next_live_memory = take_slot(slot_mask, SLOT_NEXT_LIVE_MEM, &mut iter)
                .or_else(|| if has_memory { self.pending_null_memory.clone() } else { None });
            let next_prev_n3 = take_slot(slot_mask, SLOT_NEXT_PREV_N3, &mut iter);
            let next_prepared_prior = ((slot_mask & SLOT_NEXT_PRIOR_SPATIAL) != 0
                && (slot_mask & SLOT_NEXT_PRIOR_COND) != 0)
                .then(|| PreparedObjectPrior {
                    spatial: iter.next().expect("next_prior_spatial"),
                    cond: iter.next().expect("next_prior_cond"),
                    grounding: None,
                });
            let next_future = take_future_pyramid(slot_mask, SLOT_NEXT_FUTURE, &mut iter);
            let next_null_memory = take_slot(slot_mask, SLOT_NEXT_NULL_MEM, &mut iter);
            let ant_cands = take_slot(slot_mask, SLOT_ANT_CANDS, &mut iter);
            let reward_done_f32 = take_slot(slot_mask, SLOT_REWARD_DONE, &mut iter);
            let telemetry_t = take_slot(slot_mask, SLOT_TELEMETRY, &mut iter);

            // ONE single GPU->CPU submission downloading ALL host-needed tensors together.
            const W: usize = DETECT_RECORD_WORDS;
            let (det_cands_slice, cap, row_words) = slice_candidate_prefix(&det_cands, num_anchors)?;
            let ant_cands_slice = ant_cands
                .as_ref()
                .map(|t| Ok::<_, OmniError>(slice_candidate_prefix(t, num_anchors)?.0))
                .transpose()?;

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
                det_n <= num_anchors,
                "detect_candidates: {det_n} candidates for {num_anchors} anchors"
            );
            let ant_n = ant_cands_h
                .as_ref()
                .map(|v| {
                    let n = v[0] as usize;
                    ensure_omni!(
                        n <= num_anchors,
                        "detect_candidates: {n} anticipated candidates for {num_anchors} anchors"
                    );
                    Ok(n)
                })
                .transpose()?;

            let det_tail_t =
                (det_n > cap).then(|| det_cands.narrow(1, row_words, W * (det_n - cap))).transpose()?;
            let ant_tail_t = match (&ant_cands, ant_n) {
                (Some(ac), Some(n)) if n > cap => Some(ac.narrow(1, row_words, W * (n - cap))?),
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

            let detections =
                decode_cands_with_tail(&det_cands_h, det_tail_h.as_deref(), det_n, cap, head_mode, &self.nms);
            let anticipated_detections = match (&ant_cands_h, ant_n) {
                (Some(ac_h), Some(n)) => {
                    decode_cands_with_tail(ac_h, ant_tail_h.as_deref(), n, cap, head_mode, &self.nms)
                }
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
            let persistent_objects = self
                .persistence
                .as_mut()
                .map(|bank| bank.update(&detections, next_frame_index, pixel_hw))
                .unwrap_or_default();
            let tracks =
                self.step_tracker(false, prev_action_tensor.is_some(), &detections, &anticipated_detections);
            Ok(Some(TemporalDetectOutput {
                frame_index: next_frame_index,
                detections,
                anticipated_detections,
                reward,
                done_prob,
                used_prior: final_used_prior,
                persistent_objects,
                tracks,
                uncertainty,
            }))
        })
    }
}
