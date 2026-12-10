//! Unified single-plan GPU execution path for [`TemporalDetectEngine::detect_next`].
//!
//! Compiles the entire streaming step (`u8 -> [-1, 1]`, `encoder -> neck`, decoder-skipping
//! action transition, optional `PredictiveFusionGate`, current-frame `detect_head + detect_candidates`,
//! `PreparedObjectPrior`, optional 1-step velocity-skipping `compute_next_prior + future_head +
//! detect_candidates`, and packed `[reward, done_0, done_1]` scalar output) into ONE cached
//! [`folo_gpu::ForwardPlans::run_many`] command list followed by ONE single `folo_gpu::download_many`
//! readback.

use std::cell::Cell;

use folo_core::backend::DETECT_RECORD_WORDS;
use folo_core::rng::Rng;
use folo_core::{DType, Tensor, no_grad, with_autocast};
use folo_data::Image;
use folo_vision::model::HeadMode;
use folo_world::symexp_f32;

use crate::error::{OmniError, Result};
use crate::model::fast_infer::{
    OMNI_CANDIDATE_READBACK, cached_omni_anchors_tensor, decode_one_image_records,
    gpu_detect_candidates_in_plan, host_tensor_to_f32_vec, iou_pre_conf, rgb8_u8_to_neg_one_gpu,
    split_packed_iou_host, upload_rgb8_image_gpu, validated_total_anchors_for_hw,
};
use crate::model::{FuturePyramid, OmniPerceptionContext, PreparedObjectPrior};

use super::super::OmniModel;
use super::super::helpers::{
    canonical_f32_bits, done_prob_from_logits, encode_single_frame, ensure_tight_dense,
    make_prepared_prior_tag,
};
use super::super::rollout::OmniRolloutState;
use super::super::sampler::sample_next_frame_omni_prepared_opts;
use super::{TemporalDetectEngine, TemporalDetectOutput, can_use_one_step_prior_shortcut};

pub(super) type TemporalPlanKey = [u64; 20];

const SLOT_DET_IOU: u16 = 1 << 0;
const SLOT_DET_CLS: u16 = 1 << 12;
const SLOT_NEXT_CTX: u16 = 1 << 1;
const SLOT_NEXT_ACT_HIST: u16 = 1 << 2;
const SLOT_NEXT_LIVE_MEM: u16 = 1 << 3;
const SLOT_NEXT_PREV_N3: u16 = 1 << 4;
const SLOT_NEXT_PRIOR_SPATIAL: u16 = 1 << 5;
const SLOT_NEXT_PRIOR_COND: u16 = 1 << 6;
const SLOT_NEXT_FUTURE: u16 = 1 << 7;
const SLOT_NEXT_NULL_MEM: u16 = 1 << 8;
const SLOT_ANT_CANDS: u16 = 1 << 9;
const SLOT_ANT_IOU: u16 = 1 << 10;
const SLOT_ANT_CLS: u16 = 1 << 13;
const SLOT_REWARD_DONE: u16 = 1 << 11;

impl<M: OmniModel> TemporalDetectEngine<M> {
    pub(super) fn detect_next_gpu_planned(
        &mut self,
        frame: &Image,
        prev_action_tensor: Option<&Tensor>,
    ) -> Result<Option<TemporalDetectOutput>> {
        let device = self.rollout.device();
        let dtype = self.rollout.dtype();
        let Some(gpu_ctx) = folo_gpu::context_for(device) else {
            return Ok(None);
        };

        let is_pixel_identity = self.rollout.model().codec().is_pixel_identity();
        let frame_input = if is_pixel_identity {
            match upload_rgb8_image_gpu(frame, device)? {
                Some(u8_t) => u8_t,
                None => return Ok(None),
            }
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
            let model_cfg = model.config();
            let context_len = model_cfg.context_len;
            let c_z = model.codec().latent_channels();
            let use_history = model.supports_action_history() && context_len > 1;
            let [img_w, img_h] = omni.config().image_size;
            let pixel_hw = [img_h, img_w];
            let strides = omni.detect_head.strides;
            let reg_max = omni.detect_head.reg_max;
            let num_classes = omni.detect_head.num_classes;
            let num_anchors = validated_total_anchors_for_hw(pixel_hw, strides)?;
            let eval_o2o =
                omni.detect_head.head_mode() == HeadMode::O2o && omni.detect_head.o2o_cls.is_some();
            let head_mode = if eval_o2o { HeadMode::O2o } else { HeadMode::O2m };
            let use_iou = omni.detect_head.has_iou_head && self.iou_alpha > 0.0;
            let pre_conf = if use_iou { iou_pre_conf(self.nms.conf, self.iou_alpha) } else { self.nms.conf };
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
            let transition_emit_future = if run_action_transition {
                want_fusion
            } else if run_null_transition {
                need_null_prior
            } else {
                false
            };
            let use_pending_prior_in = want_fusion && !transition_emit_future && self.pending_prior.is_some();
            let used_prior = transition_emit_future || use_pending_prior_in;
            let emit_anticipated = self.emit_anticipated;
            let sample_cfg = *self.rollout.sample_config();
            let has_rd = emit_anticipated && self.emit_reward_done && omni.dynamics.has_reward_done();
            let need_null_step = emit_anticipated
                || (use_history && !has_prev_action)
                || (run_null_transition && !use_history);
            let null_step_tensor =
                if need_null_step { Some(self.rollout.null_action_step_tensor(use_history)?) } else { None };
            let stochastic_z0 = if emit_anticipated && !sample_cfg.deterministic_init {
                let mut rng = Rng::seed(folo_data::mix_seed(&[
                    prev_state.seed,
                    prev_state.philox_counter,
                    0x5445_4D50,
                ]));
                Some(Tensor::randn_on([1, c_z, h_op, w_op], 0.0, 1.0, dtype, device, &mut rng)?)
            } else {
                None
            };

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

            let mut active_inputs: Vec<&Tensor> = Vec::with_capacity(14);
            active_inputs.push(&frame_input);
            active_inputs.push(&prev_state.context);
            let hist_idx = if use_history {
                let idx = active_inputs.len();
                active_inputs.push(&prev_state.action_history);
                Some(idx)
            } else {
                None
            };
            let prev_act_idx = if let Some(act_t) = prev_action_tensor {
                let idx = active_inputs.len();
                active_inputs.push(act_t);
                Some(idx)
            } else {
                None
            };
            let null_step_idx = if let Some(ref nt) = null_step_tensor {
                let idx = active_inputs.len();
                active_inputs.push(nt);
                Some(idx)
            } else {
                None
            };
            let prev_mem_idx = if run_transition && let Some(ref m) = prev_state.memory {
                let idx = active_inputs.len();
                active_inputs.push(m);
                Some(idx)
            } else {
                None
            };
            let prev_n3_idx = if let Some(ref pn3) = resolved_prev_n3 {
                let idx = active_inputs.len();
                active_inputs.push(pn3);
                Some(idx)
            } else {
                None
            };
            let prev_prior_idxs = if let Some(ref pp) = resolved_prev_prior {
                let si = if transition_emit_future {
                    let idx = active_inputs.len();
                    active_inputs.push(&pp.spatial);
                    Some(idx)
                } else {
                    None
                };
                let ci = active_inputs.len();
                active_inputs.push(&pp.cond);
                Some((si, ci))
            } else {
                None
            };
            let pending_prior_idxs = if use_pending_prior_in && let Some(ref pp) = self.pending_prior {
                let i3 = active_inputs.len();
                active_inputs.push(&pp.f3);
                let i4 = active_inputs.len();
                active_inputs.push(&pp.f4);
                let i5 = active_inputs.len();
                active_inputs.push(&pp.f5);
                Some((i3, i4, i5))
            } else {
                None
            };
            let pending_null_mem_idx = if !run_transition
                && emit_anticipated
                && let Some(ref pm) = self.pending_null_memory
            {
                let idx = active_inputs.len();
                active_inputs.push(pm);
                Some(idx)
            } else {
                None
            };
            let stoch_z0_idx = if let Some(ref z0) = stochastic_z0 {
                let idx = active_inputs.len();
                active_inputs.push(z0);
                Some(idx)
            } else {
                None
            };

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
                | (u64::from(transition_emit_future) << 17);
            let dt_tag = match dtype {
                DType::F16 => 1u64,
                _ => 0u64,
            };
            let strides_01 = (strides[0] as u64) | ((strides[1] as u64) << 32);
            let strides_2 = strides[2] as u64;
            let plan_key: TemporalPlanKey = [
                flags,
                dt_tag,
                context_len as u64,
                pixel_hw[0] as u64,
                pixel_hw[1] as u64,
                pre_conf.to_bits() as u64,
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
                strides_01,
                strides_2,
            ];
            let slot_key = (plan_key, h_op, w_op);

            let externals = self.rollout.externals();
            let list_ext = |f: &mut dyn FnMut(&Tensor)| {
                for t in externals {
                    f(t);
                }
                f(&anchors_t);
            };

            let recorded_mask = Cell::new(None::<u16>);
            let outs = self.detect_plans.run_many::<OmniError>(&plan_key, &active_inputs, &list_ext, |ins| {
                let frame_latent = if is_pixel_identity {
                    rgb8_u8_to_neg_one_gpu(ins[0], device, dtype)?
                } else {
                    ins[0].clone()
                };
                let prev_ctx = ins[1];

                // 1. Encode current frame ONCE (freeing s0/s1 immediately).
                let pyr = omni.encoder.forward_neck_inputs(&frame_latent)?;
                let neck_raw = omni.neck.forward_from_inputs(&pyr)?;
                let scene_vec = pyr.scene_vec;
                drop((pyr.s2, pyr.p3, pyr.p4, pyr.p5));

                // 2. Action history shift + decoder-skipping action transition (reusing cached prior).
                let next_act_hist = if let Some(hi) = hist_idx {
                    let step_tok = if let Some(ai) = prev_act_idx {
                        ins[ai].clone()
                    } else {
                        ins[null_step_idx.expect("null_step")].clone()
                    };
                    let tail = ins[hi].narrow(1, 1, context_len - 1)?;
                    Some(Tensor::cat(&[tail, step_tok], 1)?)
                } else {
                    None
                };

                let (action_prior, computed_live_mem) = if run_transition {
                    let full_act = if let Some(ref ah) = next_act_hist {
                        ah.clone()
                    } else if let Some(ai) = prev_act_idx {
                        ins[ai].clone()
                    } else {
                        ins[null_step_idx.expect("null_step")].clone()
                    };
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
                        let prev_cond = prev_prior_idxs.map(|(_, ci)| ins[ci]);
                        let m = omni.dynamics.forward_memory_only(
                            &z0, prev_ctx, &t0, &tau, &full_act, prev_mem, prev_cond,
                        )?;
                        (None, m)
                    };
                    let mem_cast = match (has_memory, mem_out) {
                        (true, Some(m)) => {
                            Some(if m.dtype() == dtype { m } else { m.to_dtype(dtype)? })
                        }
                        (true, None) => {
                            return Err(OmniError::Invalid(
                                "TemporalDetectEngine::detect_next: stateful model omitted memory_out"
                                    .into(),
                            ));
                        }
                        (false, _) => None,
                    };
                    (fp, mem_cast)
                } else {
                    (None, None)
                };

                // 3. Fuse prior + detect head + in-plan detect_candidates.
                let pending_fp = pending_prior_idxs.map(|(i3, i4, i5)| FuturePyramid {
                    f3: ins[i3].clone(),
                    f4: ins[i4].clone(),
                    f5: ins[i5].clone(),
                });
                let active_prior = action_prior.as_ref().or(pending_fp.as_ref());
                let neck_for_det = match (want_fusion, &omni.predictive_gate, active_prior) {
                    (true, Some(gate), Some(prior)) => gate.forward(&neck_raw, prior)?,
                    _ => neck_raw.clone(),
                };
                let (det_head, cls_maps_det) =
                    omni.detect_head.forward_with_cls_maps_mode(&neck_for_det, pixel_hw, true)?;
                drop(neck_for_det);
                let Some(det_gpu) = gpu_detect_candidates_in_plan(
                    &det_head.box_raw,
                    &det_head.cls_raw,
                    det_head.iou_raw.as_ref(),
                    &anchors_t,
                    reg_max,
                    num_classes,
                    pre_conf,
                    use_iou,
                )?
                else {
                    return Ok(Vec::new());
                };
                drop(det_head);

                // 4. Build PreparedObjectPrior ONCE for next_context (reusing neck_raw + scene_vec).
                let prepared_prior = if omni.object_prior.is_some() {
                    let cls_maps = if !used_prior && !eval_o2o {
                        cls_maps_det
                    } else {
                        omni.detect_head.forward_cls_maps_only(&neck_raw)?
                    };
                    let [cls3, cls4, cls5] = cls_maps;
                    let delta_n3 = if let Some(pi) = prev_n3_idx {
                        neck_raw.n3.sub(ins[pi])?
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
                    omni.prepare_object_prior(&ctx, has_rd)?
                } else {
                    None
                };
                let next_prev_n3_t = if omni.object_prior.is_some() && context_len >= 2 {
                    Some(neck_raw.n3)
                } else {
                    None
                };

                // 5. Shift next_context.
                let next_ctx_emitted = context_len > 1 || is_pixel_identity;
                let next_context = if context_len > 1 {
                    let tail = prev_ctx.narrow(1, c_z, c_z * (context_len - 1))?;
                    Tensor::cat(&[tail, frame_latent], 1)?
                } else {
                    frame_latent
                };

                // 6. Speculative next-frame prior + future head + in-plan detect_candidates.
                let mut mask = 0u16;
                let mut out = Vec::with_capacity(16);
                out.push(det_gpu.cands);
                if let Some(iou) = det_gpu.iou_packed {
                    out.push(iou);
                    mask |= SLOT_DET_IOU;
                }
                if let Some(cls) = det_gpu.cls_raw {
                    out.push(cls);
                    mask |= SLOT_DET_CLS;
                }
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
                    out.push(pp.spatial.clone());
                    mask |= SLOT_NEXT_PRIOR_SPATIAL;
                    out.push(pp.cond.clone());
                    mask |= SLOT_NEXT_PRIOR_COND;
                }

                if emit_anticipated {
                    let null_step = ins[null_step_idx.expect("null_step")].clone();
                    let full_null_act = if let Some(ref ah) = next_act_hist {
                        let tail = ah.narrow(1, 1, context_len - 1)?;
                        Tensor::cat(&[tail, null_step], 1)?
                    } else {
                        null_step
                    };
                    let z0_prior = if let Some(zi) = stoch_z0_idx {
                        ins[zi].clone()
                    } else {
                        Tensor::zeros_with([1, c_z, h_op, w_op], dtype, device)?
                    };
                    let mem_for_prior = computed_live_mem
                        .as_ref()
                        .or_else(|| pending_null_mem_idx.map(|mi| ins[mi]));
                    let (fp_opt, null_mem_out, rew_t, done_t) =
                        if can_use_one_step_prior_shortcut(&sample_cfg) {
                        let t0 = Tensor::zeros_with([1], dtype, device)?;
                        let tau_v = if sample_cfg.context_noise_level == 0.0 {
                            0.0
                        } else {
                            sample_cfg.context_noise_level
                        };
                        let tau = Tensor::full_with([1], tau_v as f64, dtype, device)?;
                        let po = omni.predict_prior_and_reward_only(
                            &z0_prior,
                            &next_context,
                            &t0,
                            &tau,
                            &full_null_act,
                            mem_for_prior,
                            prepared_prior.as_ref(),
                            has_rd,
                        )?;
                        (Some(po.future_pyramid), po.memory_out, po.reward, po.done_logits)
                    } else {
                        let sampled = sample_next_frame_omni_prepared_opts(
                            model,
                            &next_context,
                            &full_null_act,
                            &z0_prior,
                            mem_for_prior,
                            prepared_prior.as_ref(),
                            &sample_cfg,
                            true,
                            has_rd,
                        )?;
                        (sampled.future_pyramid, sampled.memory, sampled.reward, sampled.done_logits)
                    };

                    if let Some(fp) = fp_opt {
                        let (ant_head, _) = omni.detect_head.forward_with_cls_maps_mode(
                            &fp.as_neck_features(),
                            pixel_hw,
                            true,
                        )?;
                        let Some(ant_gpu) = gpu_detect_candidates_in_plan(
                            &ant_head.box_raw,
                            &ant_head.cls_raw,
                            ant_head.iou_raw.as_ref(),
                            &anchors_t,
                            reg_max,
                            num_classes,
                            pre_conf,
                            use_iou,
                        )?
                        else {
                            return Ok(Vec::new());
                        };
                        drop(ant_head);

                        out.push(fp.f3);
                        out.push(fp.f4);
                        out.push(fp.f5);
                        mask |= SLOT_NEXT_FUTURE;

                        if has_memory {
                            let nm = null_mem_out.ok_or_else(|| {
                                OmniError::Invalid(
                                    "TemporalDetectEngine: stateful model omitted memory_out during prior step"
                                        .into(),
                                )
                            })?;
                            let nm = if nm.dtype() == dtype { nm } else { nm.to_dtype(dtype)? };
                            out.push(nm);
                            mask |= SLOT_NEXT_NULL_MEM;
                        }

                        out.push(ant_gpu.cands);
                        mask |= SLOT_ANT_CANDS;
                        if let Some(aiou) = ant_gpu.iou_packed {
                            out.push(aiou);
                            mask |= SLOT_ANT_IOU;
                        }
                        if let Some(acls) = ant_gpu.cls_raw {
                            out.push(acls);
                            mask |= SLOT_ANT_CLS;
                        }
                    }

                    if let (Some(r), Some(d)) = (rew_t, done_t) {
                        let packed = if r.dtype() == d.dtype() {
                            Tensor::cat(&[r.reshape([1])?, d.reshape([2])?], 0)?
                        } else {
                            let rf = if r.dtype() == DType::F32 { r } else { r.to_dtype(DType::F32)? };
                            let df = if d.dtype() == DType::F32 { d } else { d.to_dtype(DType::F32)? };
                            Tensor::cat(&[rf.reshape([1])?, df.reshape([2])?], 0)?
                        };
                        out.push(packed);
                        mask |= SLOT_REWARD_DONE;
                    }
                }

                recorded_mask.set(Some(mask));
                Ok(out)
            })?;

            if outs.is_empty() {
                return Ok(None);
            }

            let slot_mask = match recorded_mask.get() {
                Some(m) => {
                    self.slot_masks.insert(slot_key, m);
                    m
                }
                None => self.slot_masks.get(&slot_key).copied().ok_or_else(|| {
                    OmniError::Invalid(
                        "TemporalDetectEngine: missing cached output slot mask for replayed plan".into(),
                    )
                })?,
            };

            let mut iter = outs.into_iter();
            let det_cands = iter.next().expect("det_cands");
            let det_iou_packed = if (slot_mask & SLOT_DET_IOU) != 0 { iter.next() } else { None };
            let det_cls = if (slot_mask & SLOT_DET_CLS) != 0 { iter.next() } else { None };
            let next_context = if (slot_mask & SLOT_NEXT_CTX) != 0 {
                iter.next().expect("next_context")
            } else {
                ensure_tight_dense(&frame_input)?
            };
            let next_action_history = if (slot_mask & SLOT_NEXT_ACT_HIST) != 0 {
                iter.next().expect("next_action_history")
            } else {
                prev_state.action_history.clone()
            };
            let next_live_memory = if (slot_mask & SLOT_NEXT_LIVE_MEM) != 0 {
                Some(iter.next().expect("next_live_memory"))
            } else if has_memory {
                self.pending_null_memory.clone()
            } else {
                None
            };
            let next_prev_n3 = if (slot_mask & SLOT_NEXT_PREV_N3) != 0 {
                Some(iter.next().expect("next_prev_n3"))
            } else {
                None
            };
            let next_prepared_prior =
                if (slot_mask & SLOT_NEXT_PRIOR_SPATIAL) != 0 && (slot_mask & SLOT_NEXT_PRIOR_COND) != 0 {
                    let spatial = iter.next().expect("next_prior_spatial");
                    let cond = iter.next().expect("next_prior_cond");
                    Some(PreparedObjectPrior { spatial, cond, grounding: None })
                } else {
                    None
                };
            let next_future = if (slot_mask & SLOT_NEXT_FUTURE) != 0 {
                let f3 = iter.next().expect("next f3");
                let f4 = iter.next().expect("next f4");
                let f5 = iter.next().expect("next f5");
                Some(FuturePyramid { f3, f4, f5 })
            } else {
                None
            };
            let next_null_memory = if (slot_mask & SLOT_NEXT_NULL_MEM) != 0 {
                Some(iter.next().expect("next_null_memory"))
            } else {
                None
            };
            let ant_cands = if (slot_mask & SLOT_ANT_CANDS) != 0 { iter.next() } else { None };
            let ant_iou_packed = if (slot_mask & SLOT_ANT_IOU) != 0 { iter.next() } else { None };
            let ant_cls = if (slot_mask & SLOT_ANT_CLS) != 0 { iter.next() } else { None };
            let reward_done_f32 = if (slot_mask & SLOT_REWARD_DONE) != 0 { iter.next() } else { None };

            // ONE single GPU->CPU submission downloading ALL host-needed tensors together!
            const W: usize = DETECT_RECORD_WORDS;
            let cap = OMNI_CANDIDATE_READBACK.min(num_anchors);
            let row_words = 1 + W * cap;
            let det_cands_slice = if det_cands.dims()[1] == row_words {
                det_cands.clone()
            } else {
                det_cands.narrow(1, 0, row_words)?
            };
            let ant_cands_slice = match &ant_cands {
                Some(ac) => {
                    Some(if ac.dims()[1] == row_words { ac.clone() } else { ac.narrow(1, 0, row_words)? })
                }
                None => None,
            };

            let mut dl: Vec<&Tensor> = Vec::with_capacity(5);
            dl.push(&det_cands_slice);
            if let Some(ref t) = det_iou_packed {
                dl.push(t);
            }
            if let Some(ref t) = ant_cands_slice {
                dl.push(t);
            }
            if let Some(ref t) = ant_iou_packed {
                dl.push(t);
            }
            if let Some(ref t) = reward_done_f32 {
                dl.push(t);
            }

            let mut host = folo_gpu::download_many(&gpu_ctx, &dl)?.into_iter();
            let det_cands_h = host.next().expect("det_cands host").to_vec::<u32>()?;
            let det_iou_packed_h = det_iou_packed
                .as_ref()
                .map(|_| host_tensor_to_f32_vec(&host.next().expect("det_iou host")))
                .transpose()?;
            let ant_cands_h = ant_cands_slice
                .as_ref()
                .map(|_| host.next().expect("ant_cands host").to_vec::<u32>())
                .transpose()?;
            let ant_iou_packed_h = ant_iou_packed
                .as_ref()
                .map(|_| host_tensor_to_f32_vec(&host.next().expect("ant_iou host")))
                .transpose()?;
            let rd_h = reward_done_f32
                .as_ref()
                .map(|_| host_tensor_to_f32_vec(&host.next().expect("rd host")))
                .transpose()?;

            let (det_iou_h, det_ru_h) = match det_iou_packed_h.as_deref() {
                Some(all) => {
                    let (iou, ru) = split_packed_iou_host(all, 1, num_anchors)?;
                    (Some(iou), ru)
                }
                None => (None, None),
            };
            let (ant_iou_h, ant_ru_h) = match ant_iou_packed_h.as_deref() {
                Some(all) => {
                    let (iou, ru) = split_packed_iou_host(all, 1, num_anchors)?;
                    (Some(iou), ru)
                }
                None => (None, None),
            };

            let det_n = det_cands_h[0] as usize;
            if det_n > num_anchors {
                return Err(OmniError::Invalid(format!(
                    "detect_candidates: {det_n} candidates for {num_anchors} anchors"
                )));
            }
            let ant_n = match &ant_cands_h {
                Some(v) => {
                    let n = v[0] as usize;
                    if n > num_anchors {
                        return Err(OmniError::Invalid(format!(
                            "detect_candidates: {n} anticipated candidates for {num_anchors} anchors"
                        )));
                    }
                    Some(n)
                }
                None => None,
            };

            // On rare overflow (> cap), reuse count, prefix records, and IoU already on host and
            // batch ONLY the missing tail slice(s) across both heads into ONE single `download_many`.
            let det_tail_t =
                if det_n > cap { Some(det_cands.narrow(1, 1 + W * cap, W * (det_n - cap))?) } else { None };
            let ant_tail_t = match (&ant_cands, ant_n) {
                (Some(ac), Some(n)) if n > cap => Some(ac.narrow(1, 1 + W * cap, W * (n - cap))?),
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
                let dt =
                    det_tail_t.as_ref().map(|_| th.next().expect("det tail").to_vec::<u32>()).transpose()?;
                let at =
                    ant_tail_t.as_ref().map(|_| th.next().expect("ant tail").to_vec::<u32>()).transpose()?;
                (dt, at)
            } else {
                (None, None)
            };

            let detections = if let Some(tail) = det_tail_h {
                let mut full = Vec::with_capacity(W * det_n);
                full.extend_from_slice(&det_cands_h[1..1 + W * cap]);
                full.extend_from_slice(&tail);
                decode_one_image_records(
                    &full,
                    det_iou_h,
                    det_ru_h,
                    det_cls.as_ref(),
                    0,
                    head_mode,
                    &self.nms,
                    self.iou_alpha,
                )?
            } else {
                decode_one_image_records(
                    &det_cands_h[1..1 + W * det_n],
                    det_iou_h,
                    det_ru_h,
                    det_cls.as_ref(),
                    0,
                    head_mode,
                    &self.nms,
                    self.iou_alpha,
                )?
            };

            let anticipated_detections = match (&ant_cands_h, ant_n) {
                (Some(ac_h), Some(n)) => {
                    if let Some(tail) = ant_tail_h {
                        let mut full = Vec::with_capacity(W * n);
                        full.extend_from_slice(&ac_h[1..1 + W * cap]);
                        full.extend_from_slice(&tail);
                        decode_one_image_records(
                            &full,
                            ant_iou_h,
                            ant_ru_h,
                            ant_cls.as_ref(),
                            0,
                            head_mode,
                            &self.nms,
                            self.iou_alpha,
                        )?
                    } else {
                        decode_one_image_records(
                            &ac_h[1..1 + W * n],
                            ant_iou_h,
                            ant_ru_h,
                            ant_cls.as_ref(),
                            0,
                            head_mode,
                            &self.nms,
                            self.iou_alpha,
                        )?
                    }
                }
                _ => Vec::new(),
            };

            let (reward, done_prob) = match rd_h {
                Some(v) => {
                    if v.len() != 3 {
                        return Err(OmniError::Invalid(format!(
                            "TemporalDetectEngine: packed reward/done expected 3 values, got {}",
                            v.len()
                        )));
                    }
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

            // Atomic commit after all fallible operations succeed.
            *self.rollout.state_mut() = candidate_state;
            self.pending_prior = next_future;
            self.pending_null_memory = next_null_memory;
            self.prev_n3_tag =
                next_prev_n3.as_ref().map(|_| self.rollout.make_prev_n3_tag(&self.rollout.state().context));
            self.prev_n3 = next_prev_n3;
            self.prev_prepared_prior_tag = next_prepared_prior
                .as_ref()
                .map(|_| make_prepared_prior_tag(&self.rollout.state().context, self.rollout.omni_model()));
            self.prev_prepared_prior = next_prepared_prior;
            self.frame_index += 1;

            Ok(Some(TemporalDetectOutput {
                frame_index: self.frame_index,
                detections,
                anticipated_detections,
                reward,
                done_prob,
                used_prior,
            }))
        })
    }
}
