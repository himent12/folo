//! SOTA Multi-Task Joint Vision-World Objective ([`OmniObjective`]).

mod assemble;
pub mod config;
pub mod corrupt;
mod det_loss;
pub mod flow_losses;
#[cfg(test)]
mod flow_losses_tests;
mod loss_helpers;
mod loss_types;
pub mod mask;
mod subcell;
mod temporal;

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad, with_autocast};
use folo_data::world::FrameBox;
use folo_nn::Module;
use folo_vision::loss::{ImageTargets, targets_from_normalized};
use folo_vision::model::HeadMode;
use folo_vision::model::v2::HeadOutputV2;

use assemble::{JointLossInputs, assemble_joint_losses};
pub use config::OmniObjectiveConfig;
use corrupt::{
    corrupt_context_last_frame_selected_opts, corrupt_frames_selected_in_space_mask_opts,
    corrupt_target_frames_with_boxes_in_space_mask_opts,
};
pub use corrupt::{
    corrupt_span_with_fixed_rects, corrupt_target_frames, corrupt_target_frames_with_boxes,
    corrupt_target_frames_with_boxes_in_space, corrupt_target_frames_with_small_entity_knockout,
    frame_box_to_occlusion_rect,
};
pub use flow_losses::{
    jepa_future_feat_loss, laplacian_pyramid_flow_loss, scale_grad, scale_perception_ctx_grad,
    straight_flow_loss,
};
#[cfg(target_arch = "wasm32")]
use loss_types::guard_wasm32_gpu_readback;
#[cfg_attr(target_arch = "wasm32", allow(unused_imports))]
pub(crate) use loss_types::{NUM_LOSS_SLOTS, OmniLossTensors, StepPerceptionReuse};
pub use loss_types::{OmniLoss, OmniLossValues};
pub use mask::{
    build_motion_salience_map, build_object_weight_map, build_pseudo_saliency_weight_map,
    combine_frame_boxes, combine_object_and_motion_weight_map,
};

use det_loss::compute_head_detection_loss;
use flow_losses::{compute_omni_shortcut_predictions, compute_straight_flow_reference};
pub use loss_helpers::apply_current_action_dropout;
pub(crate) use loss_helpers::frame_boxes_to_image_targets;
use loss_helpers::{apply_cfg_dropout, extract_past_actions_for_prior, match_dtype, to_device_f32};
use temporal::{
    build_target_neck_reusing_clean_rows, compute_causal_high_t_future_pyramid,
    compute_temporal_prior_and_high_t_causal, detach_perception_ctx, extract_perception_and_optional_head,
    index_select_batch_amp_safe, merge_future_pyramids,
};

use crate::error::{OmniError, Result, ensure_omni};
use crate::model::{FoloOmniModel, FuturePyramid, OmniNeckFeatures, OmniVelocityOpts};

/// Per-step fixed-rect `x1` occlusion overlay supplied by BPTT sustained-occlusion spans so
/// `TemporalOcclusionTraining` masks the exact target entity in `x1_corrupt` while leaving clean
/// `x1` untouched for Rectified Flow, Self-Perceptual, and JEPA targets.
#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
pub(crate) struct SpanOcclusionOverride<'a> {
    pub(crate) x1_rects: &'a [Option<[usize; 4]>],
    pub(crate) pixel_fill: f32,
    /// Compute the returned carried `memory_out` strictly causally from `(z0 = 0, ctx_noisy, t = 0)`
    /// with ZERO dependence on `x1` so clean target pixels never leak into subsequent occluded steps.
    pub(crate) causal_memory_carry: bool,
    /// Optional per-lane mask indicating which lanes have an unmasked `c_last` eligible for
    /// stateless `cur_det` supervision (`false` excludes span-occluded lanes).
    pub(crate) cur_det_valid_lanes: Option<&'a [bool]>,
}

fn slice_head_output_v2(head: &HeadOutputV2, lanes: &[u32], device: Device) -> Result<HeadOutputV2> {
    let idx_cpu = Tensor::from_slice(lanes, [lanes.len()])?;
    let idx = if device.is_cpu() { idx_cpu } else { idx_cpu.to_device(device)? };
    let o2o = head
        .o2o
        .as_ref()
        .map(|(box_raw, cls_raw)| -> Result<(Tensor, Tensor)> {
            Ok((index_select_batch_amp_safe(box_raw, &idx)?, index_select_batch_amp_safe(cls_raw, &idx)?))
        })
        .transpose()?;
    Ok(HeadOutputV2 {
        box_raw: index_select_batch_amp_safe(&head.box_raw, &idx)?,
        cls_raw: index_select_batch_amp_safe(&head.cls_raw, &idx)?,
        iou_raw: head.iou_raw.as_ref().map(|t| index_select_batch_amp_safe(t, &idx)).transpose()?,
        mode: head.mode,
        o2o,
        anchors: head.anchors.clone(),
        reg_max: head.reg_max,
        num_classes: head.num_classes,
    })
}

fn parse_vision_targets(
    model: &FoloOmniModel,
    images_neg1_to_1: &Tensor,
    targets: &[[f32; 6]],
) -> Result<Vec<ImageTargets>> {
    let (b, _, h, w) = images_neg1_to_1.dims4().map_err(|_| {
        OmniError::Invalid(format!(
            "OmniObjective::compute_vision_only_step: expected 4-D [B, C, H, W], got {:?}",
            images_neg1_to_1.dims()
        ))
    })?;
    let ds = model.config().perception_downsample();
    Ok(targets_from_normalized(targets, b, (h * ds) as u32, (w * ds) as u32)?)
}

fn validate_teacher_arch(
    teacher: &FoloOmniModel,
    student: &FoloOmniModel,
    device: Device,
    label: &str,
) -> Result<()> {
    ensure_omni!(
        teacher.device() == device,
        "OmniObjective: {label} teacher device ({:?}) != input device ({device:?})",
        teacher.device()
    );
    ensure_omni!(
        teacher.config().same_architecture(student.config()),
        "OmniObjective: {label} teacher architecture does not match student model"
    );
    Ok(())
}

fn encode_clean_neck(model: &FoloOmniModel, x1_f32: &Tensor) -> Result<OmniNeckFeatures> {
    let _ng = no_grad();
    let x1_cast = match_dtype(x1_f32, model.weight_dtype())?;
    let pyr_next = model.encoder.forward_neck_inputs_opt(&x1_cast, false)?;
    model.neck.forward_from_inputs(&pyr_next)
}

/// Multi-task Vision-World training objective for [`FoloOmniModel`].
#[derive(Debug, Clone)]
pub struct OmniObjective {
    config: OmniObjectiveConfig,
}

impl OmniObjective {
    /// Validate `config` and construct an [`OmniObjective`].
    pub fn new(config: OmniObjectiveConfig) -> Result<Self> {
        config.validate()?;
        Ok(Self { config })
    }

    /// Objective configuration.
    pub fn config(&self) -> &OmniObjectiveConfig {
        &self.config
    }

    /// Compute one **Joint Vision-World** training step.
    #[allow(clippy::too_many_arguments)]
    pub fn compute_joint_step(
        &self,
        model: &FoloOmniModel,
        teacher: Option<&FoloOmniModel>,
        x1: &Tensor,
        context: &Tensor,
        action: &Tensor,
        reward_target: Option<&Tensor>,
        done_target: Option<&Tensor>,
        cur_boxes: Option<&[Vec<FrameBox>]>,
        next_boxes: Option<&[Vec<FrameBox>]>,
        memory: Option<&Tensor>,
        rng: &mut Rng,
    ) -> Result<(OmniLoss, Option<Tensor>)> {
        let device = x1.device();
        #[cfg(target_arch = "wasm32")]
        guard_wasm32_gpu_readback(device, "compute_joint_step")?;
        let (tensors, mem_out) = self.compute_joint_step_tensors(
            model,
            teacher,
            x1,
            context,
            action,
            reward_target,
            done_target,
            cur_boxes,
            next_boxes,
            memory,
            0.5,
            1.0,
            None,
            None,
            1.0,
            rng,
        )?;
        Ok((tensors.into_omni_loss(device)?, mem_out))
    }

    /// Compute one **Vision-Only** training step on static image batches.
    pub fn compute_vision_only_step(
        &self,
        model: &FoloOmniModel,
        images_neg1_to_1: &Tensor,
        targets: &[[f32; 6]],
    ) -> Result<OmniLoss> {
        self.compute_vision_only_step_with_o2m(model, images_neg1_to_1, targets, 0.5)
    }

    /// Compute one **Vision-Only** training step with an explicit `o2m` / `o2o` mixing weight `o2m_w`.
    pub fn compute_vision_only_step_with_o2m(
        &self,
        model: &FoloOmniModel,
        images_neg1_to_1: &Tensor,
        targets: &[[f32; 6]],
        o2m_w: f32,
    ) -> Result<OmniLoss> {
        let img_targets = parse_vision_targets(model, images_neg1_to_1, targets)?;
        self.compute_vision_only_targets(model, images_neg1_to_1, &img_targets, o2m_w)
    }

    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    pub(crate) fn compute_vision_only_step_tensor(
        &self,
        model: &FoloOmniModel,
        images_neg1_to_1: &Tensor,
        targets: &[[f32; 6]],
        o2m_w: f32,
    ) -> Result<(Tensor, bool)> {
        let img_targets = parse_vision_targets(model, images_neg1_to_1, targets)?;
        let (head, _, _) = model.forward_vision(images_neg1_to_1)?;
        let det = compute_head_detection_loss(&head, &img_targets, &self.config, o2m_w)?;
        Ok((det.tensor, det.known_finite))
    }

    /// Compute one **Vision-Only** training step from pre-parsed [`ImageTargets`].
    pub fn compute_vision_only_targets(
        &self,
        model: &FoloOmniModel,
        images_neg1_to_1: &Tensor,
        targets: &[ImageTargets],
        o2m_w: f32,
    ) -> Result<OmniLoss> {
        Ok(self.compute_vision_only_targets_with_head(model, images_neg1_to_1, targets, o2m_w)?.0)
    }

    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    pub(crate) fn compute_vision_only_targets_with_head(
        &self,
        model: &FoloOmniModel,
        images_neg1_to_1: &Tensor,
        targets: &[ImageTargets],
        o2m_w: f32,
    ) -> Result<(OmniLoss, HeadOutputV2)> {
        #[cfg(target_arch = "wasm32")]
        guard_wasm32_gpu_readback(images_neg1_to_1.device(), "compute_vision_only_targets")?;
        let (head, _, _) = model.forward_vision(images_neg1_to_1)?;
        let det_t = compute_head_detection_loss(&head, targets, &self.config, o2m_w)?.tensor;
        let det_val = with_autocast(false, || -> Result<f32> {
            Ok(det_t.detach().to_device(Device::Cpu)?.item::<f32>()?)
        })?;
        let loss = OmniLoss::from_values(
            det_t,
            OmniLossValues { total: det_val, det: det_val, ..Default::default() },
            None,
        );
        Ok((loss, head))
    }

    /// Compute one **World Self-Supervised** training step on unlabeled `.fep` batches (zero GT boxes).
    #[allow(clippy::too_many_arguments)]
    pub fn compute_world_self_supervised_step(
        &self,
        model: &FoloOmniModel,
        teacher: Option<&FoloOmniModel>,
        x1: &Tensor,
        context: &Tensor,
        action: &Tensor,
        reward_target: Option<&Tensor>,
        done_target: Option<&Tensor>,
        memory: Option<&Tensor>,
        rng: &mut Rng,
    ) -> Result<(OmniLoss, Option<Tensor>)> {
        #[cfg(target_arch = "wasm32")]
        guard_wasm32_gpu_readback(x1.device(), "compute_world_self_supervised_step")?;
        self.compute_joint_step(
            model,
            teacher,
            x1,
            context,
            action,
            reward_target,
            done_target,
            None,
            None,
            memory,
            rng,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn compute_joint_step_tensors(
        &self,
        model: &FoloOmniModel,
        teacher: Option<&FoloOmniModel>,
        x1: &Tensor,
        context: &Tensor,
        action: &Tensor,
        reward_target: Option<&Tensor>,
        done_target: Option<&Tensor>,
        cur_boxes: Option<&[Vec<FrameBox>]>,
        next_boxes: Option<&[Vec<FrameBox>]>,
        memory: Option<&Tensor>,
        o2m_w: f32,
        det_loss_scale: f32,
        cur_is_pseudo: Option<&[bool]>,
        next_is_pseudo: Option<&[bool]>,
        pseudo_label_weight: f32,
        rng: &mut Rng,
    ) -> Result<(OmniLossTensors, Option<Tensor>)> {
        let (lt, mem, _) = self.compute_joint_step_tensors_with_reuse(
            model,
            teacher,
            x1,
            context,
            action,
            reward_target,
            done_target,
            cur_boxes,
            next_boxes,
            memory,
            o2m_w,
            det_loss_scale,
            cur_is_pseudo,
            next_is_pseudo,
            pseudo_label_weight,
            None,
            false,
            rng,
        )?;
        Ok((lt, mem))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn compute_joint_step_tensors_with_reuse(
        &self,
        model: &FoloOmniModel,
        teacher: Option<&FoloOmniModel>,
        x1: &Tensor,
        context: &Tensor,
        action: &Tensor,
        reward_target: Option<&Tensor>,
        done_target: Option<&Tensor>,
        cur_boxes: Option<&[Vec<FrameBox>]>,
        next_boxes: Option<&[Vec<FrameBox>]>,
        memory: Option<&Tensor>,
        o2m_w: f32,
        det_loss_scale: f32,
        cur_is_pseudo: Option<&[bool]>,
        next_is_pseudo: Option<&[bool]>,
        pseudo_label_weight: f32,
        prev_n3_reuse: Option<(&Tensor, &[bool])>,
        want_perception_reuse: bool,
        rng: &mut Rng,
    ) -> Result<(OmniLossTensors, Option<Tensor>, Option<StepPerceptionReuse>)> {
        self.compute_joint_step_tensors_with_reuse_and_span(
            model,
            teacher,
            x1,
            context,
            action,
            reward_target,
            done_target,
            cur_boxes,
            next_boxes,
            memory,
            o2m_w,
            det_loss_scale,
            cur_is_pseudo,
            next_is_pseudo,
            pseudo_label_weight,
            prev_n3_reuse,
            want_perception_reuse,
            None,
            rng,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn compute_joint_step_tensors_with_reuse_and_span(
        &self,
        model: &FoloOmniModel,
        teacher: Option<&FoloOmniModel>,
        x1: &Tensor,
        context: &Tensor,
        action: &Tensor,
        reward_target: Option<&Tensor>,
        done_target: Option<&Tensor>,
        cur_boxes: Option<&[Vec<FrameBox>]>,
        next_boxes: Option<&[Vec<FrameBox>]>,
        memory: Option<&Tensor>,
        o2m_w: f32,
        det_loss_scale: f32,
        cur_is_pseudo: Option<&[bool]>,
        next_is_pseudo: Option<&[bool]>,
        pseudo_label_weight: f32,
        prev_n3_reuse: Option<(&Tensor, &[bool])>,
        want_perception_reuse: bool,
        span_override: Option<&SpanOcclusionOverride<'_>>,
        rng: &mut Rng,
    ) -> Result<(OmniLossTensors, Option<Tensor>, Option<StepPerceptionReuse>)> {
        let mcfg = model.config();
        let expected_c = mcfg.latent_channels;
        let (b, c, h, w) = x1.dims4().map_err(|_| {
            OmniError::Invalid(format!(
                "OmniObjective: x1 must be [B, {expected_c}, H, W], got {:?}",
                x1.dims()
            ))
        })?;
        ensure_omni!(c == expected_c, "OmniObjective: x1 must have {expected_c} channels, got {c}");
        let device = x1.device();
        let cfg = &self.config;
        let ds = mcfg.effective_downsample();
        let pixel_hw = [h * ds, w * ds];
        let tau_cap = cfg.max_context_noise.min(mcfg.max_context_noise);

        // 1. Logit-normal flow time t = sigmoid(u), with t_zero_prob exact t = 0.0.
        let mut u_vals = vec![0.0f32; b];
        rng.fill_normal(&mut u_vals, cfg.logit_mean, cfg.logit_std);
        let t_vals: Vec<f32> = u_vals
            .into_iter()
            .map(|u| {
                if cfg.t_zero_prob > 0.0 && rng.next_f32() < cfg.t_zero_prob {
                    0.0
                } else {
                    (1.0 / (1.0 + (-u).exp())).clamp(1e-4, 0.95)
                }
            })
            .collect();
        let t_dev = to_device_f32(&t_vals, [b], device)?;
        let t_4d = t_dev.reshape([b, 1, 1, 1])?;
        let one_minus_t = t_4d.rsub_scalar(1.0)?;

        // 2. Linear interpolant x_t = (1 - t) * z0 + t * x1, target velocity v* = x1 - z0.
        let x1_f32 = match_dtype(x1, DType::F32)?;
        let z0 = Tensor::randn_on([b, c, h, w], 0.0, 1.0, DType::F32, device, rng)?;
        let x_t = if t_vals.iter().all(|&tv| tv == 0.0) {
            z0.clone()
        } else {
            one_minus_t.mul(&z0)?.add(&t_4d.mul(&x1_f32)?)?
        };
        let v_target = x1_f32.sub(&z0)?;

        // 3. Context noise augmentation: tau ~ U(0, tau_cap) with prob context_noise_prob.
        let mut tau_vals = vec![0.0f32; b];
        let mut any_noise = false;
        if cfg.context_noise_prob > 0.0 && tau_cap > 0.0 {
            for tv in &mut tau_vals {
                if rng.next_f32() < cfg.context_noise_prob {
                    *tv = rng.uniform(0.0, tau_cap);
                    any_noise = true;
                }
            }
        }
        let tau_dev = to_device_f32(&tau_vals, [b], device)?;
        let ctx_f32 = match_dtype(context, DType::F32)?;
        let c_last_clean = (cfg.motion_flow_weight > 0.0)
            .then(|| ctx_f32.narrow(1, c * (mcfg.context_len - 1), c))
            .transpose()?;
        let ctx_noisy = if any_noise {
            let eps_c = Tensor::randn_on(ctx_f32.dims(), 0.0, 1.0, DType::F32, device, rng)?;
            let tau_4d = tau_dev.reshape([b, 1, 1, 1])?;
            tau_4d.rsub_scalar(1.0)?.mul(&ctx_f32)?.add(&tau_4d.mul(&eps_c)?)?
        } else {
            ctx_f32
        };

        // 4. Optional CFG action dropout (all slots) + suffix-only current-action dropout (slot L - 1).
        let action_after_cfg =
            apply_cfg_dropout(action, &mcfg.action, b, mcfg.context_len, cfg.cfg_drop_prob, device, rng)?;
        let action_in = apply_current_action_dropout(
            &action_after_cfg,
            &mcfg.action,
            b,
            mcfg.context_len,
            cfg.current_action_drop_prob,
            device,
            rng,
        )?;

        // 5. Extract OmniPerceptionContext and optional current-frame HeadOutputV2 ONCE.
        let cur_det_valid_idx: Option<Vec<u32>> =
            span_override.and_then(|ov| ov.cur_det_valid_lanes).and_then(|mask| {
                (!mask.iter().all(|&ok| ok)).then(|| {
                    mask.iter().enumerate().filter_map(|(bi, &ok)| ok.then_some(bi as u32)).collect()
                })
            });
        let any_valid_cur_det = cur_det_valid_idx.as_ref().is_none_or(|idx| !idx.is_empty());
        let need_cur_det = cfg.det_loss_weight > 0.0 && cur_boxes.is_some() && any_valid_cur_det;
        let has_gt_boxes_for_mask = cur_boxes.is_some() || next_boxes.is_some();
        let need_pseudo_saliency = !has_gt_boxes_for_mask && cfg.obj_flow_weight > 0.0;
        let need_action_prior = cfg.action_prior_loss_weight > 0.0 && model.action_prior.is_some();
        let need_perception = need_cur_det || mcfg.object_prior || need_pseudo_saliency || need_action_prior;
        let need_future_feat = cfg.future_feat_weight > 0.0;
        let need_future_det = cfg.future_det_weight > 0.0 && next_boxes.is_some();
        let need_temporal_det =
            cfg.temporal_det_weight > 0.0 && next_boxes.is_some() && mcfg.predictive_fusion;
        let need_perceptual = cfg.perceptual_loss_weight > 0.0 && teacher.is_some();
        ensure_omni!(
            !(mcfg.pixel_perception
                && (need_perception || need_future_feat || need_temporal_det || need_perceptual)),
            "OmniObjective: pixel_perception=true expects full-resolution RGB inputs for encoder/neck perception; latent-only objective steps require object_prior=false, obj_flow_weight=0, future_feat_weight=0, perceptual_loss_weight=0, and no box/temporal-detection terms"
        );
        let need_prev_n3_det = need_temporal_det
            && cfg.context_corrupt_prob > 0.0
            && cfg.temporal_corrupt_prob > 0.0
            && mcfg.object_prior
            && mcfg.context_len >= 2;

        let effective_prev_n3_mask: Option<Vec<bool>> = prev_n3_reuse.map(|(_, mask)| {
            mask.iter().zip(&tau_vals).map(|(&prev_ok, &tv)| prev_ok && tv == 0.0).collect()
        });
        let effective_prev_n3 =
            prev_n3_reuse.zip(effective_prev_n3_mask.as_deref()).map(|((t, _), m)| (t, m));
        let (perception_ctx, cur_head_opt, prev_n3_det) = if need_perception {
            let (pctx, h_opt, p_det) = extract_perception_and_optional_head(
                model,
                &ctx_noisy,
                need_cur_det,
                need_prev_n3_det,
                mcfg.object_prior || need_action_prior,
                pixel_hw,
                effective_prev_n3,
            )?;
            (Some(pctx), h_opt, p_det)
        } else {
            (None, None, None)
        };
        let saliency_is_o2m = cur_head_opt.as_ref().is_none_or(|h| h.mode == HeadMode::O2m);
        let action_prior_pred = need_action_prior
            .then(|| {
                let pctx = perception_ctx.as_ref().expect("extracted for action_prior");
                let past_act = extract_past_actions_for_prior(action, &mcfg.action, mcfg.context_len)?;
                model.predict_action_prior(pctx, memory, past_act.as_ref())
            })
            .transpose()?;
        let prior_perception_ctx = mcfg.object_prior.then_some(perception_ctx.as_ref()).flatten();
        let dyn_perception_ctx =
            prior_perception_ctx.map(|p| scale_perception_ctx_grad(p, cfg.prior_grad_scale)).transpose()?;

        // 6. Build spatial Object- + Motion-Aware Rectified Flow weight map W [B, 1, H, W].
        let base_weight_map = if has_gt_boxes_for_mask {
            let combined = combine_frame_boxes(cur_boxes, next_boxes, b)?;
            build_object_weight_map(
                &combined,
                h,
                w,
                cfg.obj_mask_feather_px / (ds as f32),
                cfg.obj_flow_weight,
                device,
            )?
        } else if need_pseudo_saliency {
            let s3_det = perception_ctx.as_ref().expect("extracted for pseudo saliency").s3.detach();
            build_pseudo_saliency_weight_map(&s3_det, [h, w], cfg.obj_flow_weight)?
        } else {
            Tensor::full_with([b, 1, h, w], 1.0, DType::F32, device)?
        };
        let weight_map = match &c_last_clean {
            Some(c_last) => {
                let motion_sal = build_motion_salience_map(&x1_f32, c_last)?;
                combine_object_and_motion_weight_map(&base_weight_map, &motion_sal, cfg.motion_flow_weight)?
            }
            None => base_weight_map,
        };

        // 7. Unified velocity + optional reward/done + optional memory + optional low-t FuturePyramid.
        let emit_future = need_future_feat || need_future_det;
        let high_t_idx: Vec<u32> =
            t_vals.iter().enumerate().filter_map(|(bi, &tv)| (tv > 0.5).then_some(bi as u32)).collect();
        let any_low_t = high_t_idx.len() < b;
        let need_reward_done = (cfg.reward_loss_weight > 0.0 && reward_target.is_some())
            || (cfg.done_loss_weight > 0.0 && done_target.is_some());
        let pred = model.predict_velocity_omni_opts(
            &x_t,
            &ctx_noisy,
            &t_dev,
            &tau_dev,
            &action_in,
            memory,
            dyn_perception_ctx.as_ref(),
            OmniVelocityOpts { emit_future: emit_future && any_low_t, compute_reward_done: need_reward_done },
        )?;
        // When sustained-occlusion / gap-carry BPTT will carry `memory_out` into step `k + 1`,
        // compute the carried recurrent state strictly causally from `(z0 = 0, ctx_noisy, t = 0)`
        // rather than from `x_t` (which contains clean `x1` whenever `t > 0`) so hidden future
        // target pixels can never leak through `SpatialMemoryCell` into the next occluded step.
        let memory_out = if span_override.is_some_and(|ov| ov.causal_memory_carry) && mcfg.memory_channels > 0
        {
            let z0_zero = Tensor::zeros_with([b, c, h, w], DType::F32, device)?;
            let t_zero = Tensor::zeros_with([b], DType::F32, device)?;
            let (prior_spatial, prior_cond) = match (&model.object_prior, dyn_perception_ctx.as_ref()) {
                (Some(inj), Some(pctx)) => {
                    let (ps, pc) = inj.forward(pctx)?;
                    (Some(ps), Some(pc))
                }
                _ => (None, None),
            };
            model.dynamics.forward_memory_only(
                &z0_zero,
                &ctx_noisy,
                &t_zero,
                &tau_dev,
                &action_in,
                memory,
                prior_spatial.as_ref(),
                prior_cond.as_ref(),
            )?
        } else {
            pred.memory_out
        };
        let main_future_pyramid = pred.future_pyramid;

        let perceptual_teacher = (cfg.perceptual_loss_weight > 0.0 && !mcfg.latent_space)
            .then(|| teacher.filter(|t| !std::ptr::eq(*t, model)))
            .flatten();
        let need_x1_pred = perceptual_teacher.is_some() || cfg.flow_straightness_weight > 0.0;
        let (v_pred_f32, x1_pred_f32_opt) = with_autocast(false, || -> Result<(Tensor, Option<Tensor>)> {
            let v_f32 = match_dtype(&pred.velocity, DType::F32)?;
            let x1_p = need_x1_pred.then(|| x_t.add(&one_minus_t.mul(&v_f32)?)).transpose()?;
            Ok((v_f32, x1_p))
        })?;

        // 7b. Optional Rectified-Flow Shortcut Self-Consistency distillation.
        let shortcut_pair = (cfg.shortcut_consistency_weight > 0.0)
            .then(|| {
                compute_omni_shortcut_predictions(
                    model,
                    teacher.unwrap_or(model),
                    dyn_perception_ctx.as_ref(),
                    saliency_is_o2m,
                    &x1_f32,
                    &z0,
                    &ctx_noisy,
                    &tau_dev,
                    &action_in,
                    memory,
                    b,
                    cfg.shortcut_dt,
                    cfg.shortcut_batch_fraction,
                    device,
                    rng,
                )
            })
            .transpose()?;

        // 7c. Optional Self-Perceptual multi-scale (P3 + P4 + P5) feature extraction.
        let perceptual_pyrs = perceptual_teacher
            .map(|p_teacher| {
                ensure_omni!(
                    p_teacher.device() == device,
                    "OmniObjective: perceptual teacher device ({:?}) != input device ({device:?})",
                    p_teacher.device()
                );
                ensure_omni!(
                    p_teacher.config().latent_channels == mcfg.latent_channels,
                    "OmniObjective: perceptual teacher latent_channels ({}) != model latent_channels ({})",
                    p_teacher.config().latent_channels,
                    mcfg.latent_channels
                );
                ensure_omni!(
                    !p_teacher.encoder.parameters().iter().any(Tensor::requires_grad),
                    "OmniObjective: perceptual teacher encoder parameters must be frozen (`requires_grad = false`, e.g. via `ModelEma`) so backward never computes gradients for teacher weights"
                );
                let x1_pred_enc =
                    match_dtype(x1_pred_f32_opt.as_ref().expect("computed for perceptual"), p_teacher.weight_dtype())?;
                let pred_pyr = p_teacher.encoder.forward_neck_inputs_opt(&x1_pred_enc, false)?;
                let tgt_pyr = {
                    let _ng = no_grad();
                    let x1_enc = match_dtype(&x1_f32, p_teacher.weight_dtype())?;
                    p_teacher.encoder.forward_neck_inputs_opt(&x1_enc, false)?
                };
                Ok((pred_pyr, tgt_pyr))
            })
            .transpose()?;

        // 7d. Optional Two-Point Straight-Flow trajectory rectification reference.
        let straightness_ref = (cfg.flow_straightness_weight > 0.0)
            .then(|| {
                let sf_teacher = teacher.unwrap_or(model);
                let sf_is_self = std::ptr::eq(sf_teacher, model);
                if !sf_is_self {
                    validate_teacher_arch(sf_teacher, model, device, "straight-flow")?;
                }
                let k_sf = ((b as f64) * (cfg.straightness_batch_fraction as f64)).ceil().clamp(1.0, b as f64)
                    as usize;
                let sf_cached_ctx = (sf_is_self && saliency_is_o2m).then_some(prior_perception_ctx).flatten();
                let x1_ref = compute_straight_flow_reference(
                    sf_teacher,
                    sf_cached_ctx,
                    &x1_f32,
                    &z0,
                    &ctx_noisy,
                    &t_vals,
                    &tau_dev,
                    &action_in,
                    memory,
                    k_sf,
                    b,
                    mcfg.latent_space,
                    device,
                )?;
                Result::Ok((k_sf, x1_ref))
            })
            .transpose()?;

        // 8. Parse next-frame GT targets once if needed.
        let next_targets_opt = (need_future_det || need_temporal_det)
            .then(|| {
                frame_boxes_to_image_targets(
                    next_boxes.expect("checked"),
                    pixel_hw[0] as u32,
                    pixel_hw[1] as u32,
                    mcfg.num_classes,
                )
            })
            .transpose()?;

        // 9. Optional Temporal Occlusion Training forward through PredictiveFusionGate.
        let (temporal_head_opt, temporal_prior_opt, x1_hat_causal_hi, temporal_raw_neck_opt) =
            if need_temporal_det {
                let (x1_sel_opt, ctx_sel_opt, ctx_for_temporal, ctx_corrupted) = if cfg.context_corrupt_prob
                    > 0.0
                    && cfg.temporal_corrupt_prob > 0.0
                {
                    let x1_sel: Vec<bool> =
                        (0..b).map(|_| rng.next_f32() < cfg.temporal_corrupt_prob).collect();
                    let ctx_sel: Vec<bool> =
                        x1_sel.iter().map(|&sel| sel && rng.next_f32() < cfg.context_corrupt_prob).collect();
                    let (ctx_corrupt, did_ctx) = corrupt_context_last_frame_selected_opts(
                        &ctx_noisy,
                        c,
                        mcfg.context_len,
                        cur_boxes,
                        &ctx_sel,
                        cfg.small_entity_knockout_prob,
                        !mcfg.latent_space,
                        rng,
                    )?;
                    (Some(x1_sel), Some(ctx_sel), ctx_corrupt, did_ctx)
                } else {
                    (None, None, ctx_noisy.clone(), false)
                };

                let (temporal_prior, causal_x1_hat_hi) = compute_temporal_prior_and_high_t_causal(
                    model,
                    &ctx_noisy,
                    &ctx_for_temporal,
                    ctx_sel_opt.as_deref(),
                    ctx_corrupted,
                    prior_perception_ctx,
                    prev_n3_det.as_ref(),
                    &tau_dev,
                    &action_in,
                    memory,
                    cfg.temporal_prior_grad,
                    cfg.prior_grad_scale,
                    emit_future,
                    &high_t_idx,
                    b,
                    c,
                    h,
                    w,
                    device,
                )?;
                let (mut x1_corrupt, mut corrupted_mask) = match x1_sel_opt {
                    Some(ref x1_sel) => corrupt_frames_selected_in_space_mask_opts(
                        &x1_f32,
                        next_boxes,
                        x1_sel,
                        cfg.small_entity_knockout_prob,
                        !mcfg.latent_space,
                        rng,
                    )?,
                    None => corrupt_target_frames_with_boxes_in_space_mask_opts(
                        &x1_f32,
                        next_boxes,
                        cfg.temporal_corrupt_prob,
                        cfg.small_entity_knockout_prob,
                        !mcfg.latent_space,
                        rng,
                    )?,
                };
                if let Some(ov) = span_override
                    && ov.x1_rects.iter().any(Option::is_some)
                {
                    let slot_masks: Vec<Vec<bool>> = ov.x1_rects.iter().map(|r| vec![r.is_some()]).collect();
                    let (masked_x1, did_span) = corrupt_span_with_fixed_rects(
                        &x1_corrupt,
                        c,
                        ov.x1_rects,
                        &slot_masks,
                        !mcfg.latent_space,
                        ov.pixel_fill,
                    )?;
                    if did_span {
                        x1_corrupt = masked_x1;
                        for (bi, r) in ov.x1_rects.iter().enumerate() {
                            if r.is_some() {
                                corrupted_mask[bi] = true;
                            }
                        }
                    }
                }
                let (head, neck_raw) =
                    model.forward_vision_with_prior_raw_neck(&x1_corrupt, &temporal_prior)?;
                let temporal_prior_det = FuturePyramid {
                    f3: temporal_prior.f3.detach(),
                    f4: temporal_prior.f4.detach(),
                    f5: temporal_prior.f5.detach(),
                };
                (Some(head), Some(temporal_prior_det), causal_x1_hat_hi, Some((neck_raw, corrupted_mask)))
            } else {
                (None, None, None, None)
            };

        // 10. Optional detached clean next-frame neck features for V-JEPA future_feat loss.
        let target_neck_opt = if need_future_feat {
            let jepa_teacher =
                cfg.jepa_use_ema_target.then(|| teacher.filter(|t| !std::ptr::eq(*t, model))).flatten();
            if let Some(jt) = jepa_teacher {
                validate_teacher_arch(jt, model, device, "JEPA")?;
                if let (Some(pt), Some((_, tgt_pyr))) = (perceptual_teacher, &perceptual_pyrs)
                    && std::ptr::eq(pt, jt)
                {
                    let _ng = no_grad();
                    Some(jt.neck.forward_from_inputs(tgt_pyr)?)
                } else {
                    Some(encode_clean_neck(jt, &x1_f32)?)
                }
            } else if let Some((raw_neck, corr_mask)) = temporal_raw_neck_opt {
                Some(build_target_neck_reusing_clean_rows(model, &x1_f32, &raw_neck, &corr_mask)?)
            } else {
                Some(encode_clean_neck(model, &x1_f32)?)
            }
        } else {
            None
        };

        // 11. Build calibrated FuturePyramid across the full batch.
        let future_pyramid = if emit_future {
            if high_t_idx.is_empty() {
                main_future_pyramid
            } else {
                let fp_high = compute_causal_high_t_future_pyramid(
                    model,
                    x1_hat_causal_hi.as_ref(),
                    &z0,
                    &ctx_noisy,
                    &t_vals,
                    &tau_dev,
                    &action_in,
                    memory,
                    dyn_perception_ctx.as_ref(),
                    &high_t_idx,
                    b,
                    device,
                )?;
                if !any_low_t {
                    Some(fp_high)
                } else {
                    Some(merge_future_pyramids(
                        main_future_pyramid.as_ref().expect("emit_future && any_low_t"),
                        &fp_high,
                        &high_t_idx,
                        b,
                    )?)
                }
            }
        } else {
            None
        };

        // 11b. Optional anticipatory future detection forward on the full calibrated FuturePyramid.
        let future_det_head = need_future_det
            .then(|| {
                let head =
                    model.decode_future_head(future_pyramid.as_ref().expect("emit_future"), pixel_hw)?;
                let fp_scale = t_vals.iter().map(|&tv| (1.0 - tv).max(0.5)).sum::<f32>() / (b as f32);
                Result::Ok((head, next_targets_opt.as_ref().expect("parsed"), fp_scale))
            })
            .transpose()?;

        // 12. Assemble ALL loss reductions strictly in F32 with autocast disabled.
        let filtered_cur_head_storage: Option<HeadOutputV2>;
        let filtered_cur_boxes_storage: Option<Vec<Vec<FrameBox>>>;
        let (eff_cur_head, eff_cur_boxes) = match (&cur_head_opt, cur_boxes, &cur_det_valid_idx) {
            (Some(head), Some(cb), Some(valid_idx)) if !valid_idx.is_empty() => {
                filtered_cur_head_storage = Some(slice_head_output_v2(head, valid_idx, device)?);
                filtered_cur_boxes_storage =
                    Some(valid_idx.iter().map(|&bi| cb[bi as usize].clone()).collect());
                (filtered_cur_head_storage.as_ref(), filtered_cur_boxes_storage.as_deref())
            }
            _ => (cur_head_opt.as_ref(), cur_boxes),
        };
        let loss_tensors = assemble_joint_losses(JointLossInputs {
            cfg,
            num_classes: mcfg.num_classes,
            pixel_hw,
            batch: b,
            h,
            w,
            device,
            o2m_w,
            det_loss_scale,
            cur_is_pseudo,
            next_is_pseudo,
            pseudo_label_weight,
            t_4d: &t_4d,
            one_minus_t: &one_minus_t,
            v_pred_f32: &v_pred_f32,
            v_target: &v_target,
            x1_pred_f32_opt: x1_pred_f32_opt.as_ref(),
            weight_map: &weight_map,
            perceptual_pyrs: perceptual_pyrs.as_ref(),
            straightness_ref: straightness_ref.as_ref().map(|(k, r)| (*k, r)),
            cur_head_opt: eff_cur_head,
            cur_boxes: eff_cur_boxes,
            future_pyramid: future_pyramid.as_ref(),
            target_neck_opt: target_neck_opt.as_ref(),
            future_det_head: future_det_head
                .as_ref()
                .map(|(head, targets, scale)| (head, targets.as_slice(), *scale)),
            temporal_head_opt: temporal_head_opt.as_ref(),
            next_targets_opt: next_targets_opt.as_deref(),
            shortcut_pair,
            reward_pred: pred.reward,
            reward_target,
            done_logits: pred.done_logits,
            done_target,
            action_prior_pred: action_prior_pred.as_ref(),
            raw_action: action,
            action_cfg: &mcfg.action,
            context_len: mcfg.context_len,
            temporal_prior_opt,
        })?;

        let perception_reuse = want_perception_reuse
            .then(|| {
                perception_ctx.as_ref().map(|pctx| StepPerceptionReuse {
                    ctx: (mcfg.object_prior && saliency_is_o2m).then(|| detach_perception_ctx(pctx)),
                    live_n3: pctx.n3.clone(),
                    clean_lanes: tau_vals.iter().map(|&tv| tv == 0.0).collect(),
                })
            })
            .flatten();

        Ok((loss_tensors, memory_out, perception_reuse))
    }
}
