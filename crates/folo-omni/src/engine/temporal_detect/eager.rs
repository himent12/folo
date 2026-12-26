//! Eager / CPU execution path for [`TemporalDetectEngine`] (`reset` cold-start, scene-cut
//! cold-start, and eager `detect_next`).

use folo_core::{Tensor, no_grad, with_autocast};
use folo_data::Image;
use folo_vision::model::HeadMode;
use folo_vision::nms::Detection;
use folo_world::image_to_neg_one_tensor;

use crate::error::Result;
use crate::model::{FoloOmniModel, OmniNeckFeatures, OmniPerceptionContext, PreparedObjectPrior};
use crate::uncertainty::PredictiveUncertainty;
use crate::uncertainty::surprise::{
    fuse_neck_with_reliability_eager, image_frame_energy, seed_reset_uncertainty,
};

use super::super::OmniModel;
use super::super::helpers::{encode_single_frame, ensure_tight_dense};
use super::super::rollout::OmniRolloutState;
use super::{PriorStepOut, TemporalDetectEngine, TemporalDetectOutput};

pub(super) fn encode_neck_and_scene(
    omni: &FoloOmniModel,
    frame_latent: &Tensor,
) -> Result<(OmniNeckFeatures, Tensor)> {
    let pyr = omni.encoder.forward_neck_inputs(frame_latent)?;
    let neck_raw = omni.neck.forward_from_inputs(&pyr)?;
    let scene_vec = pyr.scene_vec;
    drop((pyr.s2, pyr.p3, pyr.p4, pyr.p5));
    Ok((neck_raw, scene_vec))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn build_prepared_prior_from_neck(
    omni: &FoloOmniModel,
    neck_raw: &OmniNeckFeatures,
    cls_maps_det: [Tensor; 3],
    scene_vec: Tensor,
    reuse_det_cls: bool,
    prev_n3: Option<&Tensor>,
    want_grounding: bool,
) -> Result<Option<PreparedObjectPrior>> {
    if omni.object_prior.is_none() {
        return Ok(None);
    }
    let [cls3, cls4, cls5] =
        if reuse_det_cls { cls_maps_det } else { omni.detect_head.forward_cls_maps_only(neck_raw)? };
    let delta_n3 = match prev_n3 {
        Some(prev) => neck_raw.n3.sub(prev)?,
        None => Tensor::zeros_with(neck_raw.n3.dims(), neck_raw.n3.dtype(), neck_raw.n3.device())?,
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
    omni.prepare_object_prior(&ctx, want_grounding)
}

impl<M: OmniModel> TemporalDetectEngine<M> {
    pub(super) fn roll_action_history(
        &self,
        prev_action_tensor: Option<&Tensor>,
        null_step: Option<&Tensor>,
    ) -> Result<Tensor> {
        let context_len = self.rollout.model().config().context_len;
        let use_history = self.rollout.model().supports_action_history() && context_len > 1;
        let prev_hist = &self.rollout.state().action_history;
        if !use_history {
            return Ok(prev_hist.clone());
        }
        let step_tok = match prev_action_tensor.or(null_step) {
            Some(t) => t.clone(),
            None => self.rollout.null_action_step_tensor(true)?,
        };
        let tail = prev_hist.narrow(1, 1, context_len - 1)?;
        ensure_tight_dense(&Tensor::cat(&[tail, step_tok], 1)?)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn build_next_rollout_state(
        &self,
        next_context: Tensor,
        next_action_history: Tensor,
        next_live_memory: Option<Tensor>,
        last_future: Option<crate::model::FuturePyramid>,
        resolved_prev_n3: Option<Tensor>,
        philox_inc: u64,
    ) -> OmniRolloutState {
        let omni = self.rollout.omni_model();
        let prev_state = self.rollout.state();
        let state_prev_n3 = if omni.object_prior.is_some() && omni.config().context_len >= 2 {
            resolved_prev_n3
        } else {
            None
        };
        let state_prev_n3_tag = state_prev_n3.as_ref().map(|_| self.rollout.make_prev_n3_tag(&next_context));
        OmniRolloutState {
            context: next_context,
            action_history: next_action_history,
            memory: next_live_memory,
            last_future,
            prev_n3: state_prev_n3,
            prev_n3_tag: state_prev_n3_tag,
            step: prev_state.step + 1,
            seed: prev_state.seed,
            philox_counter: prev_state.philox_counter + philox_inc,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_eager_step(
        &mut self,
        neck_raw: &OmniNeckFeatures,
        prepared_prior: Option<PreparedObjectPrior>,
        mut candidate_state: OmniRolloutState,
        detections: Vec<Detection>,
        used_prior: bool,
        uncertainty: Option<PredictiveUncertainty>,
        frame_index: u64,
    ) -> Result<TemporalDetectOutput> {
        let omni = self.rollout.omni_model();
        let context_len = omni.config().context_len;
        let prior_out = if self.emit_anticipated {
            let po = self.compute_next_prior(&candidate_state, prepared_prior.as_ref())?;
            candidate_state.last_future = po.future_pyramid.clone();
            candidate_state.philox_counter += 1;
            po
        } else {
            PriorStepOut::default()
        };
        let next_prev_n3 = (omni.object_prior.is_some() && context_len >= 2)
            .then(|| ensure_tight_dense(&neck_raw.n3))
            .transpose()?;
        let stored_prior = prepared_prior
            .map(|p| -> Result<PreparedObjectPrior> {
                Ok(PreparedObjectPrior {
                    spatial: ensure_tight_dense(&p.spatial)?,
                    cond: ensure_tight_dense(&p.cond)?,
                    grounding: None,
                })
            })
            .transpose()?;
        self.commit_frame_state(
            candidate_state,
            prior_out.future_pyramid,
            prior_out.next_memory,
            next_prev_n3,
            stored_prior,
            frame_index,
        );
        Ok(TemporalDetectOutput {
            frame_index,
            detections,
            anticipated_detections: prior_out.anticipated_detections,
            reward: prior_out.reward,
            done_prob: prior_out.done_prob,
            used_prior,
            persistent_objects: Vec::new(),
            tracks: Vec::new(),
            uncertainty,
        })
    }

    fn encode_percept_neck(
        &self,
        frame: &Image,
        frame_latent: &Tensor,
    ) -> Result<(OmniNeckFeatures, Tensor)> {
        let omni = self.rollout.omni_model();
        let frame_percept = if omni.config().pixel_perception {
            image_to_neg_one_tensor(frame, self.rollout.device(), self.rollout.dtype())?
        } else {
            frame_latent.clone()
        };
        encode_neck_and_scene(omni, &frame_percept)
    }

    pub(super) fn run_cold_start_frame(
        &mut self,
        prepared_frame: &Image,
        seed: u64,
        frame_index: u64,
        caller: &str,
    ) -> Result<TemporalDetectOutput> {
        let frame_latent = encode_single_frame(
            self.rollout.model(),
            prepared_frame,
            self.rollout.device(),
            self.rollout.dtype(),
            caller,
        )?;

        let _ng = no_grad();
        with_autocast(false, || -> Result<TemporalDetectOutput> {
            let omni = self.rollout.omni_model();
            let [img_w, img_h] = omni.config().image_size;
            let (neck_raw, scene_vec) = self.encode_percept_neck(prepared_frame, &frame_latent)?;
            let (head, cls_maps_det) =
                omni.detect_head.forward_with_cls_maps_mode(&neck_raw, [img_h, img_w], true)?;
            let detections = head.detections(&self.nms, self.iou_alpha)?.pop().unwrap_or_default();

            let context_len = omni.config().context_len;
            let init_ctx = if context_len == 1 {
                frame_latent
            } else {
                Tensor::cat(&vec![frame_latent; context_len], 1)?
            };

            let eval_o2o = omni.detect_head.head_mode() == HeadMode::O2o;
            let want_grounding =
                self.emit_anticipated && self.emit_reward_done && omni.dynamics.has_reward_done();
            let prepared_prior = build_prepared_prior_from_neck(
                omni,
                &neck_raw,
                cls_maps_det,
                scene_vec,
                !eval_o2o,
                None,
                want_grounding,
            )?;
            let init_prev_n3 = (omni.object_prior.is_some() && context_len >= 2)
                .then(|| ensure_tight_dense(&neck_raw.n3))
                .transpose()?;
            let candidate_state =
                self.rollout.build_reset_state_with_prev_n3(init_ctx, Some(seed), init_prev_n3)?;
            let uncertainty = seed_reset_uncertainty(
                &self.reliability_policy,
                &mut self.surprise_tracker,
                &neck_raw,
                prepared_frame,
            )?;
            self.finish_eager_step(
                &neck_raw,
                prepared_prior,
                candidate_state,
                detections,
                false,
                uncertainty,
                frame_index,
            )
        })
    }

    pub(super) fn detect_next_eager(
        &mut self,
        frame: &Image,
        prev_action_tensor: Option<&Tensor>,
    ) -> Result<TemporalDetectOutput> {
        let frame_latent = encode_single_frame(
            self.rollout.model(),
            frame,
            self.rollout.device(),
            self.rollout.dtype(),
            "TemporalDetectEngine::detect_next",
        )?;
        let context_len = self.rollout.model().config().context_len;
        let use_history = self.rollout.model().supports_action_history() && context_len > 1;

        let _ng = no_grad();
        with_autocast(false, || -> Result<TemporalDetectOutput> {
            let omni = self.rollout.omni_model();
            let [img_w, img_h] = omni.config().image_size;
            let (neck_raw, scene_vec) = self.encode_percept_neck(frame, &frame_latent)?;
            let prev_state = self.rollout.state();
            let next_action_history = self.roll_action_history(prev_action_tensor, None)?;

            let want_fusion = self.use_predictive_fusion && omni.predictive_gate.is_some();
            let has_memory = prev_state.memory.is_some();
            let has_act = prev_action_tensor.is_some();
            let need_null_mem = has_memory && self.pending_null_memory.is_none();
            let need_null_prior = want_fusion && self.pending_prior.is_none();
            let run_transition =
                if has_act { want_fusion || has_memory } else { need_null_mem || need_null_prior };
            let (action_prior, next_live_memory) = if run_transition {
                let owned_null;
                let full_prev_action = if use_history {
                    &next_action_history
                } else if let Some(act_t) = prev_action_tensor {
                    act_t
                } else {
                    owned_null = self.rollout.null_action_step_tensor(false)?;
                    &owned_null
                };
                let prev_pp = self.resolve_prev_prepared_prior(&prev_state.context)?;
                let (fp, computed_mem) = self.advance_action_transition(
                    &prev_state.context,
                    full_prev_action,
                    prev_state.memory.as_ref(),
                    prev_pp.as_ref(),
                    if has_act { want_fusion } else { need_null_prior },
                )?;
                let next_mem = if !has_act && has_memory && !need_null_mem {
                    self.pending_null_memory.clone()
                } else {
                    computed_mem
                };
                (fp, next_mem)
            } else {
                (None, (!has_act && has_memory).then(|| self.pending_null_memory.clone()).flatten())
            };

            let active_prior = action_prior.as_ref().or(self.pending_prior.as_ref());
            let fe = self.reliability_policy.enabled.then(|| image_frame_energy(frame));
            let (neck_for_det, used_prior, uncertainty) = fuse_neck_with_reliability_eager(
                want_fusion.then_some(omni.predictive_gate.as_ref()).flatten(),
                &neck_raw,
                active_prior,
                &self.reliability_policy,
                &mut self.surprise_tracker,
                fe,
                false,
            )?;
            let (head, cls_maps_det) =
                omni.detect_head.forward_with_cls_maps_mode(&neck_for_det, [img_h, img_w], true)?;
            let detections = head.detections(&self.nms, self.iou_alpha)?.pop().unwrap_or_default();

            let resolved_prev_n3 = self.resolve_prev_n3(&prev_state.context)?;
            let eval_o2o = omni.detect_head.head_mode() == HeadMode::O2o;
            let want_grounding =
                self.emit_anticipated && self.emit_reward_done && omni.dynamics.has_reward_done();
            let feedback_fused = used_prior && self.feedback_fused_neck();
            let neck_for_feedback = if feedback_fused { &neck_for_det } else { &neck_raw };
            let prepared_prior = build_prepared_prior_from_neck(
                omni,
                neck_for_feedback,
                cls_maps_det,
                scene_vec,
                (feedback_fused || !used_prior) && !eval_o2o,
                resolved_prev_n3.as_ref(),
                want_grounding,
            )?;

            let c_z = self.rollout.model().codec().latent_channels();
            let next_context = if context_len > 1 {
                let tail = prev_state.context.narrow(1, c_z, c_z * (context_len - 1))?;
                ensure_tight_dense(&Tensor::cat(&[tail, frame_latent], 1)?)?
            } else {
                ensure_tight_dense(&frame_latent)?
            };
            let candidate_state = self.build_next_rollout_state(
                next_context,
                next_action_history,
                next_live_memory,
                None,
                resolved_prev_n3,
                0,
            );
            let next_frame_index = self.frame_index + 1;
            self.finish_eager_step(
                neck_for_feedback,
                prepared_prior,
                candidate_state,
                detections,
                used_prior,
                uncertainty,
                next_frame_index,
            )
        })
    }
}
