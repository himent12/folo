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

use folo_core::{DType, Device, Tensor, no_grad, with_autocast};
use folo_data::Image;
use folo_world::SampleConfig;

use crate::error::{OmniError, Result, ensure_omni};
use crate::model::dynamics::DynamicsInput;
use crate::model::fast_infer::{
    GpuDetectSpec, candidate_tail_slice, checked_candidate_count, decode_cands_with_tail,
    host_tensor_to_f32_vec, rgb8_u8_to_neg_one_gpu, slice_candidate_prefix,
};
use crate::model::{FuturePyramid, PreparedObjectPrior};
use crate::uncertainty::surprise::{prepare_planned_reliability, resolve_planned_telemetry};

use super::super::helpers::{
    canonical_f32_bits, done_prob_from_logits, encode_latent_and_rgb, ensure_tight_dense, fuse_neck_in_plan,
    memory_dtype,
};
use super::super::sampler::sample_next_frame_omni_prepared_opts;
use super::super::{
    OmniModel, cast_dtype, decode_symlog_reward, pack_flags, push_opt_input, resolve_slot_mask,
    take_future_pyramid, take_slot, upload_or_encode_frame_gpu, validate_memory_out,
};
use super::anticipate::sample_prior_z0;
use super::{
    PriorEvalTuple, TemporalDetectEngine, TemporalDetectOutput, build_prepared_prior_from_neck,
    can_use_one_step_prior_shortcut, encode_neck_and_scene,
};

fn make_t0_tau(context_noise_level: f32, dtype: DType, device: Device) -> Result<(Tensor, Tensor)> {
    let t0 = Tensor::zeros_with([1], dtype, device)?;
    let tau_v = if context_noise_level == 0.0 { 0.0 } else { context_noise_level };
    let tau = Tensor::full_with([1], tau_v as f64, dtype, device)?;
    Ok((t0, tau))
}

#[inline]
fn push_slot(out: &mut Vec<Tensor>, mask: &mut u16, bit: u16, val: Option<Tensor>) {
    if let Some(t) = val {
        out.push(t);
        *mask |= bit;
    }
}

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
        let (t0, tau) = make_t0_tau(cfg.context_noise_level, dtype, device)?;
        let po = model.omni_model().predict_prior_and_reward_only(
            DynamicsInput { x_t: z0, context, t: &t0, tau: &tau, action: full_action, memory },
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

type TransitionPlanKey = [u64; 7];
type DetectPlanKey = [u64; 11];
type AnticipatePlanKey = [u64; 18];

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
        const CALLER: &str = "TemporalDetectEngine::detect_next";
        let device = self.rollout.device();
        let dtype = self.rollout.dtype();
        let Some(gpu_ctx) = folo_gpu::context_for(device) else {
            return Ok(None);
        };
        // Sparse candidate decoding requires five storage buffers. Bail out before running
        // the codec and detector on adapters that would need to repeat both in eager mode.
        if gpu_ctx.caps().max_storage_buffers < 5 {
            return Ok(None);
        }

        let model = self.rollout.model();
        let is_pixel_identity = model.codec().is_pixel_identity();
        let (frame_input, mut perception_rgb) =
            if model.omni_model().config().pixel_perception && !is_pixel_identity {
                // Keep head validation for ranking options and eager abstention/feedback ordering.
                if self.nms.iou_rank_blend != 0.0
                    || self.nms.rank_table.is_some()
                    || self.reliability_policy.enabled
                {
                    return Ok(None);
                }
                // The codec runs once outside the replay, just as for latent-only detection. Keep
                // its exact normalized input for the RGB encoder instead of uploading it again.
                let (latent, rgb) = encode_latent_and_rgb(model, frame, device, dtype, CALLER)?;
                (latent, Some(rgb))
            } else {
                let Some(input) =
                    upload_or_encode_frame_gpu(model, frame, is_pixel_identity, device, dtype, CALLER)?
                else {
                    return Ok(None);
                };
                (input, None)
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
            let det = GpuDetectSpec::prepare(
                &omni.detect_head,
                device,
                pixel_hw,
                omni.detect_head.active_strides(true),
                &self.nms,
                self.iou_alpha,
            )?;
            let ant = GpuDetectSpec::prepare(
                &omni.detect_head,
                device,
                pixel_hw,
                omni.detect_head.strides.to_vec(),
                &self.nms,
                self.iou_alpha,
            )?;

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
                    sample_prior_z0(
                        prev_state.seed,
                        prev_state.philox_counter,
                        c_z,
                        [h_op, w_op],
                        dtype,
                        device,
                        false,
                    )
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

            let next_action_history =
                self.roll_action_history(prev_action_tensor, null_step_tensor.as_ref())?;
            let emit_no_prior_obs = self.reliability_policy.enabled && !use_reliability_gate;

            let externals = self.rollout.externals();
            let list_ext = |extra: Option<&Tensor>, f: &mut dyn FnMut(&Tensor)| {
                externals.iter().for_each(&mut *f);
                if let Some(t) = extra {
                    f(t);
                }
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
                let trans_flags = pack_flags(&[
                    transition_emit_future,
                    has_memory,
                    use_history,
                    prev_prior_idxs.is_some(),
                    dtype == DType::F16,
                    need_prev_prior_spatial,
                    mem_dt == DType::F32,
                    crate::model::fused_omni_ops_enabled(),
                ]);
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
                    &|f| list_ext(None, f),
                    |ins| {
                        let (prev_ctx, full_act) = (ins[0], ins[1]);
                        let z0 = Tensor::zeros_with([1, c_z, h_op, w_op], dtype, device)?;
                        let (t0, tau) = make_t0_tau(sample_cfg.context_noise_level, dtype, device)?;
                        let prev_mem = prev_mem_idx.map(|mi| ins[mi]);
                        let (fp, mem_out) = if transition_emit_future {
                            let prev_pp = prev_prior_idxs.map(|(si, ci)| PreparedObjectPrior {
                                spatial: ins[si.expect("prev_prior.spatial")].clone(),
                                cond: ins[ci].clone(),
                                grounding: None,
                            });
                            omni.predict_future_and_memory_only(
                                DynamicsInput {
                                    x_t: &z0,
                                    context: prev_ctx,
                                    t: &t0,
                                    tau: &tau,
                                    action: full_act,
                                    memory: prev_mem,
                                },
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
                        let (mut mask, mut out) = (0u16, Vec::with_capacity(4));
                        if let Some(fp) = fp {
                            out.extend([fp.f3, fp.f4, fp.f5]);
                            mask |= SLOT_TRANS_FUTURE;
                        }
                        push_slot(&mut out, &mut mask, SLOT_TRANS_LIVE_MEM, mem_cast);
                        recorded_mask.set(Some(mask));
                        Ok(out)
                    },
                )?;
                let t_mask = resolve_slot_mask(
                    recorded_mask.get(),
                    &mut self.transition_slot_masks,
                    trans_flags,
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
            let mut d_inputs: Vec<&Tensor> = Vec::with_capacity(8);
            d_inputs.extend([&frame_input, &prev_state.context]);
            let rgb_idx = push_opt_input(&mut d_inputs, perception_rgb.as_ref());
            let active_prior_idxs = active_prior_ref.map(|pp| {
                (
                    push_opt_input(&mut d_inputs, Some(&pp.f3)).expect("f3"),
                    push_opt_input(&mut d_inputs, Some(&pp.f4)).expect("f4"),
                    push_opt_input(&mut d_inputs, Some(&pp.f5)).expect("f5"),
                )
            });
            let prev_n3_idx = push_opt_input(&mut d_inputs, resolved_prev_n3.as_ref());
            let rel_params_idx = push_opt_input(&mut d_inputs, rel_params.as_ref());

            let detect_flags = pack_flags(&[
                is_pixel_identity,
                used_prior,
                prev_n3_idx.is_some(),
                det.eval_o2o,
                det.use_iou,
                has_rd,
                omni.object_prior.is_some(),
                omni.predictive_gate.is_some(),
                feedback_fused_neck,
                use_reliability_gate,
                emit_no_prior_obs,
                crate::model::fused_omni_ops_enabled(),
                det.strides.len() == 4,
                rgb_idx.is_some(),
            ]);
            let detect_key: DetectPlanKey = [
                detect_flags,
                u64::from(dtype == DType::F16),
                context_len as u64,
                pixel_hw[0] as u64,
                pixel_hw[1] as u64,
                det.conf_alpha_bits(),
                det.num_classes as u64,
                det.strides_key.0,
                det.strides_key.1,
                h_op as u64,
                w_op as u64,
            ];
            let recorded_det_mask = Cell::new(None::<u16>);
            let d_outs = self.detect_plans.run_many::<OmniError>(
                &detect_key,
                &d_inputs,
                &|f| list_ext(Some(&det.anchors), f),
                |ins| {
                    let frame_latent = if is_pixel_identity {
                        rgb8_u8_to_neg_one_gpu(ins[0], device, dtype)?
                    } else {
                        ins[0].clone()
                    };
                    let prev_ctx = ins[1];
                    let perception = rgb_idx.map_or(&frame_latent, |i| ins[i]);
                    let (neck_raw, scene_vec) = encode_neck_and_scene(omni, perception)?;
                    let prior_fp = active_prior_idxs.map(|(i3, i4, i5)| FuturePyramid {
                        f3: ins[i3].clone(),
                        f4: ins[i4].clone(),
                        f5: ins[i5].clone(),
                    });
                    let (neck_for_det, telemetry_t) = fuse_neck_in_plan(
                        want_fusion.then_some(omni.predictive_gate.as_ref()).flatten(),
                        &neck_raw,
                        prior_fp.as_ref(),
                        rel_params_idx.map(|i| ins[i]),
                        emit_no_prior_obs,
                    )?;
                    let (det_head, cls_maps_det) =
                        omni.detect_head.forward_with_cls_maps_mode(&neck_for_det, pixel_hw, true)?;
                    let Some(det_cands) = det.extract_candidates(&det_head)? else {
                        return Ok(Vec::new());
                    };
                    drop(det_head);

                    let neck_for_feedback = if feedback_fused { &neck_for_det } else { &neck_raw };
                    let prepared_prior = build_prepared_prior_from_neck(
                        omni,
                        neck_for_feedback,
                        cls_maps_det,
                        scene_vec,
                        (feedback_fused || !used_prior) && !det.eval_o2o,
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

                    let (mut mask, mut out) = (0u16, Vec::with_capacity(7));
                    out.push(det_cands);
                    push_slot(
                        &mut out,
                        &mut mask,
                        SLOT_DET_NEXT_CTX,
                        next_ctx_emitted.then_some(next_context),
                    );
                    push_slot(&mut out, &mut mask, SLOT_DET_NEXT_PREV_N3, next_prev_n3_t);
                    if let Some(pp) = prepared_prior {
                        out.extend([pp.spatial, pp.cond]);
                        mask |= SLOT_DET_PRIOR_SPATIAL | SLOT_DET_PRIOR_COND;
                        push_slot(&mut out, &mut mask, SLOT_DET_PRIOR_GROUNDING, pp.grounding);
                    }
                    push_slot(&mut out, &mut mask, SLOT_DET_TELEMETRY, telemetry_t);
                    recorded_det_mask.set(Some(mask));
                    Ok(out)
                },
            )?;
            drop(d_inputs);
            drop(perception_rgb.take());

            if d_outs.is_empty() {
                return Ok(None);
            }

            let d_mask = resolve_slot_mask(
                recorded_det_mask.get(),
                &mut self.detect_slot_masks,
                detect_flags,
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
            // Replacing a cleared prior uses zero noise. A passive frame must still commit the
            // cached null-action memory from the original (possibly stochastic) prediction.
            let next_live_memory = if !has_prev_action && has_memory && has_pending_null_mem {
                self.pending_null_memory.clone()
            } else {
                computed_live_mem
            };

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
                let ant_flags = pack_flags(&[
                    has_memory,
                    use_history,
                    pp_idxs.is_some(),
                    pp_idxs.is_some_and(|(_, _, gi)| gi.is_some()),
                    stoch_z0_idx.is_some(),
                    ant.eval_o2o,
                    ant.use_iou,
                    has_rd,
                    sample_cfg.deterministic_init,
                    sample_cfg.clamp_output,
                    dtype == DType::F16,
                    mem_dt == DType::F32,
                    sample_cfg.color_feedback,
                    sample_cfg.antithetic_mean,
                    sample_cfg.motion_feedback,
                    crate::model::fused_omni_ops_enabled(),
                ]);
                let ant_key: AnticipatePlanKey = [
                    STAGE_ANTICIPATE,
                    ant_flags,
                    context_len as u64,
                    pixel_hw[0] as u64,
                    pixel_hw[1] as u64,
                    ant.conf_alpha_bits(),
                    sample_cfg.solver.plan_tag(),
                    sample_cfg.num_steps as u64,
                    canonical_f32_bits(sample_cfg.cfg_scale) as u64,
                    canonical_f32_bits(sample_cfg.context_noise_level) as u64,
                    canonical_f32_bits(sample_cfg.cfg_rescale) as u64,
                    sched_tag,
                    sched_param_bits,
                    ant.num_classes as u64,
                    ant.strides_key.0,
                    ant.strides_key.1,
                    h_op as u64,
                    w_op as u64,
                ];
                let recorded_ant_mask = Cell::new(None::<u16>);
                let a_outs = self.dynamics_plans.run_many::<OmniError>(
                    &ant_key,
                    &a_inputs,
                    &|f| list_ext(Some(&ant.anchors), f),
                    |ins| {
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
                        let (mut mask, mut out) = (0u16, Vec::with_capacity(6));
                        if let Some(fp) = fp_opt {
                            let (ant_head, _) = omni.detect_head.forward_with_cls_maps_mode(
                                &fp.as_neck_features(),
                                pixel_hw,
                                true,
                            )?;
                            let Some(ant_cands) = ant.extract_candidates(&ant_head)? else {
                                return Ok(Vec::new());
                            };
                            drop(ant_head);
                            out.extend([fp.f3, fp.f4, fp.f5]);
                            mask |= SLOT_ANT_FUTURE;
                            let nm = validate_memory_out(
                                has_memory,
                                null_mem_out,
                                mem_dt,
                                false,
                                "TemporalDetectEngine: stateful model omitted memory_out during prior step",
                            )?;
                            push_slot(&mut out, &mut mask, SLOT_ANT_NULL_MEM, nm);
                            push_slot(&mut out, &mut mask, SLOT_ANT_CANDS, Some(ant_cands));
                        }
                        if let (Some(r), Some(d)) = (rew_t, done_t) {
                            let packed = if r.dtype() == d.dtype() {
                                Tensor::cat(&[r.reshape([1])?, d.reshape([2])?], 0)?
                            } else {
                                let (rf, df) = (cast_dtype(r, DType::F32)?, cast_dtype(d, DType::F32)?);
                                Tensor::cat(&[rf.reshape([1])?, df.reshape([2])?], 0)?
                            };
                            push_slot(&mut out, &mut mask, SLOT_ANT_REWARD_DONE, Some(packed));
                        }
                        recorded_ant_mask.set(Some(mask));
                        Ok(out)
                    },
                )?;
                if a_outs.is_empty() {
                    return Ok(None);
                }
                let a_mask = resolve_slot_mask(
                    recorded_ant_mask.get(),
                    &mut self.anticipate_slot_masks,
                    ant_flags,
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
            let (det_slice, det_cap, det_rw) = slice_candidate_prefix(&det_cands, det.num_anchors)?;
            let ant_prep =
                ant_cands.as_ref().map(|t| slice_candidate_prefix(t, ant.num_anchors)).transpose()?;

            let mut dl: Vec<&Tensor> = Vec::with_capacity(4);
            dl.push(&det_slice);
            dl.extend(
                [ant_prep.as_ref().map(|p| &p.0), reward_done_f32.as_ref(), telemetry_t.as_ref()]
                    .into_iter()
                    .flatten(),
            );
            let mut host = folo_gpu::download_many(&gpu_ctx, &dl)?.into_iter();
            let det_h = host.next().expect("det_cands host").to_vec::<u32>()?;
            let ant_h = ant_prep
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

            let det_n = checked_candidate_count(&det_h, det.num_anchors, "detect_candidates")?;
            let ant_n = ant_h
                .as_ref()
                .map(|v| checked_candidate_count(v, ant.num_anchors, "detect_candidates"))
                .transpose()?;

            let det_tail_t = candidate_tail_slice(&det_cands, det_n, det_cap, det_rw)?;
            let ant_tail_t = ant_cands
                .as_ref()
                .zip(ant_prep.as_ref())
                .zip(ant_n)
                .map(|((ac, &(_, cap, rw)), n)| candidate_tail_slice(ac, n, cap, rw))
                .transpose()?
                .flatten();
            let (det_tail_h, ant_tail_h) = if det_tail_t.is_some() || ant_tail_t.is_some() {
                let tail_dl: Vec<&Tensor> =
                    [det_tail_t.as_ref(), ant_tail_t.as_ref()].into_iter().flatten().collect();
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
                &det_h,
                det_tail_h.as_deref(),
                det_n,
                det_cap,
                det.head_mode,
                &self.nms,
                dfl_margin,
            );
            let anticipated_detections = match (&ant_h, ant_n, &ant_prep) {
                (Some(h), Some(n), Some((_, cap, _))) => decode_cands_with_tail(
                    h,
                    ant_tail_h.as_deref(),
                    n,
                    *cap,
                    ant.head_mode,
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
                    (
                        Some(decode_symlog_reward(v[0], "TemporalDetectEngine", 0)?),
                        Some(done_prob_from_logits(v[1], v[2])?),
                    )
                }
                None => (None, None),
            };

            let next_prepared_prior = next_prepared_prior_full.map(|pp| PreparedObjectPrior {
                spatial: pp.spatial,
                cond: pp.cond,
                grounding: None,
            });
            let candidate_state = self.build_next_rollout_state(
                next_context,
                next_action_history,
                next_live_memory,
                next_future.clone(),
                resolved_prev_n3,
                u64::from(emit_anticipated),
            );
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
