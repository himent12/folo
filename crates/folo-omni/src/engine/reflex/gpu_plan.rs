//! Single-plan GPU [`folo_gpu::ForwardPlans::run_many`] execution path for [`OmniReflexRunner`].

use folo_core::backend::DETECT_RECORD_WORDS;
use folo_core::{DType, Tensor, no_grad, with_autocast};
use folo_data::Image;
use folo_vision::model::HeadMode;

use crate::error::{OmniError, Result, ensure_omni};
use crate::model::fast_infer::{
    cached_omni_anchors_tensor, decode_cands_with_tail, gpu_detect_candidates_in_plan,
    host_tensor_to_f32_vec, pack_strides_key, rgb8_u8_to_neg_one_gpu, slice_candidate_prefix,
    upload_rgb8_image_gpu, validated_total_anchors_for_hw,
};
use crate::model::{FuturePyramid, each_module_tensor};
use crate::rl::features::geospatial_static_externals;
use crate::rl::{OmniActorCritic, OmniCriticAgg, OmniRlFeatureMode};
use crate::uncertainty::surprise::{
    neck_obs_l1_device, prepare_planned_reliability, resolve_planned_telemetry,
};

use super::super::helpers::{canonical_f32_bits, encode_single_frame, ensure_tight_dense};
use super::super::{OmniModel, push_opt_input};
use super::{OmniReflexRunner, ReflexOutput, eval_reflex_ac};

type ReflexPlanKey = [u64; 16];

impl OmniReflexRunner {
    pub(super) fn step_gpu_planned<M: OmniModel>(
        &mut self,
        model: &M,
        ac: Option<&OmniActorCritic>,
        frame: &Image,
        clear_temporal: bool,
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
        let strides = omni.detect_head.active_strides(true);
        let reg_max = omni.detect_head.reg_max;
        let num_classes = omni.detect_head.num_classes;
        let num_anchors = validated_total_anchors_for_hw(pixel_hw, &strides)?;
        let eval_o2o = omni.detect_head.head_mode() == HeadMode::O2o;
        let head_mode = if eval_o2o { HeadMode::O2o } else { HeadMode::O2m };
        let use_iou = omni.detect_head.has_iou_head && self.iou_alpha > 0.0;
        let eff_iou_alpha = if use_iou { self.iou_alpha } else { 0.0 };
        let anchors_t = cached_omni_anchors_tensor(device, pixel_hw, &strides)?;

        let stale_prior = !clear_temporal && self.is_prior_stale(omni);
        let prior_in = if clear_temporal || stale_prior {
            None
        } else {
            self.resolve_prior_input(omni, device, dtype, h_percept, w_percept)?
        };
        let used_prior = prior_in.is_some();
        let (frame_energy, rel_params) = prepare_planned_reliability(
            &self.reliability_policy,
            &self.surprise_tracker,
            frame,
            used_prior,
            device,
        )?;
        let use_reliability_gate = rel_params.is_some();
        let emit_no_prior_obs = self.reliability_policy.enabled && !use_reliability_gate;
        let mem_in = self.resolve_memory_input(omni, ac, device, dtype, h_dyn, w_dyn, clear_temporal)?;
        let context_len = omni.config().context_len;
        let has_ac = ac.is_some();
        let prev_n3_in = if has_ac && !clear_temporal {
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

        let mut active_inputs: Vec<&Tensor> = Vec::with_capacity(7);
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
        let rel_params_idx = push_opt_input(&mut active_inputs, rel_params.as_ref());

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
            | (u64::from(actor_only) << 12)
            | (u64::from(use_reliability_gate) << 13)
            | (u64::from(emit_no_prior_obs) << 14)
            | (u64::from(crate::model::fused_omni_ops_enabled()) << 15)
            | (u64::from(strides.len() == 4) << 16);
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
        let (strides_01, strides_23) = pack_strides_key(&strides);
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
            strides_23,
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

                let (neck_for_det, telemetry_t) = match (prior_idxs, &omni.predictive_gate) {
                    (Some((i3, i4, i5)), Some(gate)) => {
                        let pv =
                            FuturePyramid { f3: ins[i3].clone(), f4: ins[i4].clone(), f5: ins[i5].clone() };
                        match rel_params_idx {
                            Some(rpi) => {
                                let (f, t) = gate.forward_gated_with_telemetry(&neck_raw, &pv, ins[rpi])?;
                                (f, Some(t))
                            }
                            None => (gate.forward(&neck_raw, &pv)?, None),
                        }
                    }
                    _ => {
                        let obs_t =
                            if emit_no_prior_obs { Some(neck_obs_l1_device(&neck_raw)?) } else { None };
                        (neck_raw.clone(), obs_t)
                    }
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

                let mut out: Vec<Tensor> = Vec::with_capacity(5);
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
                if let Some(tele) = telemetry_t {
                    out.push(tele);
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
        let telemetry_t =
            (use_reliability_gate || emit_no_prior_obs).then(|| iter.next().expect("telemetry"));

        // ONE single GPU->CPU batched readback for detections + policy/Q scores + optional value + telemetry!
        const W: usize = DETECT_RECORD_WORDS;
        let (det_cands_slice, cap, row_words) = slice_candidate_prefix(&det_cands, num_anchors)?;

        let mut dl: Vec<&Tensor> = Vec::with_capacity(4);
        dl.push(&det_cands_slice);
        if let Some(ref st) = scores_t {
            dl.push(st);
        }
        if let Some(ref vt) = val_t {
            dl.push(vt);
        }
        if let Some(ref tt) = telemetry_t {
            dl.push(tt);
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
        let tele_h = telemetry_t
            .as_ref()
            .map(|_| host_tensor_to_f32_vec(&host.next().expect("telemetry host")))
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
        let detections = decode_cands_with_tail(
            &det_cands_h,
            tail_h.as_deref(),
            det_n,
            cap,
            head_mode,
            &self.nms,
            omni.detect_head.dfl_margin,
        );
        // Materialize fallible `next_prev_n3` and telemetry BEFORE mutating `self.tracker`,
        // `self.prev_n3`, or `self.frame_index` so an error leaves the runner strictly unchanged.
        let next_prev_n3_dense = next_prev_n3.as_ref().map(ensure_tight_dense).transpose()?;
        let (uncertainty, final_used_prior) = resolve_planned_telemetry(
            tele_h,
            used_prior,
            stale_prior,
            &self.reliability_policy,
            &mut self.surprise_tracker,
            frame_energy,
        )?;
        if clear_temporal {
            self.cached_prior = None;
            self.cached_memory = None;
            self.prev_n3 = None;
            self.prior_age_frames = 0;
            self.surprise_tracker.reset();
            if let Some(ref mut trk) = self.tracker {
                trk.reset();
            }
        }
        let tracks = self
            .tracker
            .as_mut()
            .map_or_else(Vec::new, |trk| trk.update(&detections, &[], [img_w as u32, img_h as u32]));
        if let Some(n3) = next_prev_n3_dense {
            self.prev_n3 = Some(n3);
        }
        let frame_index = self.finish_frame_counters();
        let used_plan = self.plans.replays() > replays_before;

        Ok(Some(ReflexOutput {
            frame_index,
            detections,
            policy_scores,
            state_value,
            is_q_values: ac_is_q,
            used_prior: final_used_prior,
            used_plan,
            tracks,
            uncertainty,
        }))
    }
}
