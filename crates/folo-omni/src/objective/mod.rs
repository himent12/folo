//! SOTA Multi-Task Joint Vision-World Objective ([`OmniObjective`]) combining:
//! - **Object-Aware Rectified Flow** (`x1`-MSE + Charbonnier L1 + spatial-gradient edge MSE weighted
//!   by a batch-mean-normalized feathered entity mask or detached detector pseudo-saliency),
//! - **Self-Perceptual Multi-Scale Feature Loss** (`perceptual_loss_weight`): matches `P3 + P4 + P5`
//!   features of `x1_pred = x_t + (1 - t) * v_pred` against clean `x1` through a frozen independent
//!   EMA `teacher.encoder` (Charbonnier L1 + epsilon-normalized cosine direction distance weighted
//!   by `0.25 + 0.75 * t`), flowing gradients strictly through `x1_pred` (never differentiating
//!   `model.encoder` or `teacher.encoder` as the perceptual feature extractor),
//! - **Multi-scale object detection** (`TAL/MAL`, `BCE/VFL/QFL`, `CIoU/R-PIoU`, `DFL`, optional
//!   geometric IoU quality head, and optional NMS-free `O2o` branch) with zero duplicate encoder/neck
//!   passes,
//! - **Calibrated JEPA future feature prediction & anticipatory future detection**: combines fast
//!   low-`t` (`t <= 0.5`) supervision with strictly causal self-generated high-`t` (`t > 0.5`)
//!   `FuturePyramid` calibration (`x_t_hat = (1 - t) * z0 + t * x1_hat_causal.detach()`, zero `x1`
//!   leakage, decoder-skipping bottleneck pass),
//! - **Temporal Occlusion Training** supervising `forward_vision_with_prior` through
//!   [`crate::PredictiveFusionGate`] on deterministically corrupted target frames,
//! - **Optional Rectified-Flow Self-Consistency / Shortcut distillation** and **auxiliary symlog
//!   reward & 2-class done losses**.

pub mod config;
pub mod corrupt;
mod loss_helpers;
pub mod mask;
mod types;

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad, with_autocast};
use folo_data::world::FrameBox;
use folo_nn::Module;
use folo_vision::loss::{ImageTargets, targets_from_normalized};
use folo_vision::model::v2::HeadOutputV2;
use folo_world::symlog;

pub use config::OmniObjectiveConfig;
pub use corrupt::{
    corrupt_target_frames, corrupt_target_frames_with_boxes, corrupt_target_frames_with_boxes_in_space,
};
pub use loss_helpers::jepa_future_feat_loss;
pub use mask::{
    build_motion_salience_map, build_object_weight_map, build_pseudo_saliency_weight_map,
    combine_frame_boxes, combine_object_and_motion_weight_map,
};
pub use types::{OmniLoss, OmniLossValues};

use corrupt::{corrupt_context_last_frame_selected, corrupt_frames_selected_in_space};
pub(crate) use loss_helpers::frame_boxes_to_image_targets;
use loss_helpers::{
    apply_cfg_dropout, build_binary_one_hot_weighted, compute_causal_high_t_future_pyramid,
    compute_head_detection_loss, compute_omni_shortcut_predictions, detach_perception_ctx,
    extract_perception_and_optional_head, match_dtype, merge_future_pyramids, self_perceptual_feature_loss,
    to_device_f32, weighted_charbonnier_mean, weighted_spatial_gradient_mse,
};
pub(crate) use types::OmniLossTensors;
#[cfg(target_arch = "wasm32")]
use types::guard_wasm32_gpu_readback;

use crate::error::{OmniError, Result};
use crate::model::{FoloOmniModel, FuturePyramid};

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

    /// Compute one **Joint Vision-World** training step:
    ///
    /// 1. Extracts [`crate::OmniPerceptionContext`] (and current-frame `HeadOutputV2` when `cur_boxes`
    ///    are provided and `det_loss_weight > 0`) in a **single** encoder+neck pass — zero duplicate
    ///    perception forwards.
    /// 2. Computes **Object-Aware Rectified Flow** (`x1`-MSE + Charbonnier L1 + edge MSE) weighted by
    ///    the combined current+next-frame entity mask (or detached P3 pseudo-saliency if no boxes are
    ///    present), optional **Self-Perceptual** `P3 + P4 + P5` feature matching through an independent
    ///    frozen EMA `teacher.encoder` (requires frozen `teacher.encoder` params with
    ///    `requires_grad = false`, as guaranteed by `ModelEma`; skipped cleanly if `teacher` is `None`
    ///    or aliases `model` so gradients flow only through `x1_pred` and never differentiate
    ///    `model.encoder` as the perceptual judge), plus optional shortcut distillation and symlog
    ///    reward / done losses.
    /// 3. Computes calibrated **JEPA future feature prediction** (`future_feat`, per-sample weighted
    ///    by `(1 - t).max(0.5)`) and **anticipatory future detection** (`future_det`, batch-mean
    ///    detection loss scaled by `mean((1 - t).max(0.5))`): uses the main forward pass for `t <= 0.5`
    ///    and a strictly causal self-generated bottleneck pass
    ///    (`x_t_hat = (1 - t) * z0 + t * x1_hat_causal.detach()`) for `t > 0.5` so high-`t`
    ///    supervision has zero `x1` leakage.
    /// 4. Computes **Temporal Occlusion Training** (`temporal_det`) via `forward_vision_with_prior` on
    ///    deterministically corrupted `x1` using a strictly causal detached `t = 0` `FuturePyramid`
    ///    (zero `x1` leakage).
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
            rng,
        )?;
        Ok((tensors.into_omni_loss(device)?, mem_out))
    }

    /// Compute one **Vision-Only** training step on static image batches `(images_neg1_to_1 [B, C, H, W],
    /// targets [N, 6])`, reusing `folo_vision::loss::detection_loss` / `dual_loss` + `iou_quality_loss`.
    pub fn compute_vision_only_step(
        &self,
        model: &FoloOmniModel,
        images_neg1_to_1: &Tensor,
        targets: &[[f32; 6]],
    ) -> Result<OmniLoss> {
        self.compute_vision_only_step_with_o2m(model, images_neg1_to_1, targets, 0.5)
    }

    /// Compute one **Vision-Only** training step with an explicit `o2m` / `o2o` dual-loss mixing
    /// weight `o2m_w` (from [`folo_vision::loss::o2m_weight`]).
    pub fn compute_vision_only_step_with_o2m(
        &self,
        model: &FoloOmniModel,
        images_neg1_to_1: &Tensor,
        targets: &[[f32; 6]],
        o2m_w: f32,
    ) -> Result<OmniLoss> {
        let (b, _, h, w) = images_neg1_to_1.dims4().map_err(|_| {
            OmniError::Invalid(format!(
                "OmniObjective::compute_vision_only_step: expected 4-D [B, C, H, W], got {:?}",
                images_neg1_to_1.dims()
            ))
        })?;
        let ds = model.config().effective_downsample();
        let pixel_h = (h * ds) as u32;
        let pixel_w = (w * ds) as u32;
        let img_targets = targets_from_normalized(targets, b, pixel_h, pixel_w)?;
        self.compute_vision_only_targets(model, images_neg1_to_1, &img_targets, o2m_w)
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

    /// Compute one **Vision-Only** training/validation step from pre-parsed [`ImageTargets`],
    /// returning both the [`OmniLoss`] and the raw [`HeadOutputV2`] from the exact same forward
    /// pass (enabling zero-extra-forward validation `mAP@50` alongside `val_det_loss`).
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
        let det_t = compute_head_detection_loss(
            &head,
            targets,
            &self.config.loss_cfg,
            self.config.iou_loss_weight,
            o2m_w,
        )?;
        let det_val = with_autocast(false, || -> Result<f32> {
            Ok(det_t.detach().to_device(Device::Cpu)?.item::<f32>()?)
        })?;
        let loss = OmniLoss {
            total: det_t,
            total_value: det_val,
            flow: 0.0,
            perceptual: 0.0,
            det: det_val,
            future_feat: 0.0,
            future_det: 0.0,
            temporal_det: 0.0,
            shortcut: 0.0,
            reward: 0.0,
            done: 0.0,
            temporal_prior: None,
        };
        Ok((loss, head))
    }

    /// Compute one **World Self-Supervised** training step on unlabeled `.fep` batches (zero GT boxes).
    ///
    /// Uses the detached P3 detector class saliency map `s3` via [`build_pseudo_saliency_weight_map`]
    /// for Object-Aware Rectified Flow weighting, keeps `ObjectPriorInjector` active, and optionally
    /// trains self-supervised JEPA `future_feat` alignment.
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
        let device = x1.device();
        #[cfg(target_arch = "wasm32")]
        guard_wasm32_gpu_readback(device, "compute_world_self_supervised_step")?;
        let (tensors, mem_out) = self.compute_joint_step_tensors(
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
            0.5,
            rng,
        )?;
        Ok((tensors.into_omni_loss(device)?, mem_out))
    }

    /// On-device core joint / self-supervised loss step (zero host syncs during forward/loss build)
    /// used directly by both single-step training and multi-step truncated BPTT unrolling.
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
        rng: &mut Rng,
    ) -> Result<(OmniLossTensors, Option<Tensor>)> {
        let mcfg = model.config();
        let expected_c = mcfg.latent_channels;
        let (b, c, h, w) = x1.dims4().map_err(|_| {
            OmniError::Invalid(format!(
                "OmniObjective: x1 must be [B, {expected_c}, H, W], got {:?}",
                x1.dims()
            ))
        })?;
        if c != expected_c {
            return Err(OmniError::Invalid(format!(
                "OmniObjective: x1 must have {expected_c} channels, got {c}"
            )));
        }
        let device = x1.device();
        let cfg = &self.config;
        let ds = mcfg.effective_downsample();
        let pixel_hw = [h * ds, w * ds];
        let tau_cap = cfg.max_context_noise.min(mcfg.max_context_noise);

        // 1. Logit-normal flow time t = sigmoid(u), u ~ N(mu, sigma^2), with t_zero_prob exact t = 0.0.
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
        //    When all flow times are exact t == 0.0, use z0 directly so x_t has zero dependence on x1.
        let all_t_zero = t_vals.iter().all(|&tv| tv == 0.0);
        let x1_f32 = match_dtype(x1, DType::F32)?;
        let z0 = Tensor::randn_on([b, c, h, w], 0.0, 1.0, DType::F32, device, rng)?;
        let x_t = if all_t_zero { z0.clone() } else { one_minus_t.mul(&z0)?.add(&t_4d.mul(&x1_f32)?)? };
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
        let c_last_clean = if cfg.motion_flow_weight > 0.0 {
            Some(ctx_f32.narrow(1, c * (mcfg.context_len - 1), c)?)
        } else {
            None
        };
        let ctx_noisy = if any_noise {
            let eps_c = Tensor::randn_on(ctx_f32.dims(), 0.0, 1.0, DType::F32, device, rng)?;
            let tau_4d = tau_dev.reshape([b, 1, 1, 1])?;
            let keep = tau_4d.rsub_scalar(1.0)?;
            keep.mul(&ctx_f32)?.add(&tau_4d.mul(&eps_c)?)?
        } else {
            ctx_f32
        };

        // 4. Optional CFG action dropout.
        let action_in =
            apply_cfg_dropout(action, &mcfg.action, b, mcfg.context_len, cfg.cfg_drop_prob, device, rng)?;

        // 5. Extract OmniPerceptionContext (and optional current-frame HeadOutputV2) ONCE.
        let need_cur_det = cfg.det_loss_weight > 0.0 && cur_boxes.is_some();
        let has_gt_boxes_for_mask = cur_boxes.is_some() || next_boxes.is_some();
        let need_pseudo_saliency = !has_gt_boxes_for_mask && cfg.obj_flow_weight > 0.0;
        let need_perception = need_cur_det || mcfg.object_prior || need_pseudo_saliency;

        let (perception_ctx, cur_head_opt) = if need_perception {
            let (pctx, h_opt) =
                extract_perception_and_optional_head(model, &ctx_noisy, need_cur_det, pixel_hw)?;
            (Some(pctx), h_opt)
        } else {
            (None, None)
        };

        // 6. Build spatial Object- + Motion-Aware Rectified Flow weight map W [B, 1, H, W] (mean == 1.0).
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
        let weight_map = if let Some(ref c_last) = c_last_clean {
            let motion_sal = build_motion_salience_map(&x1_f32, c_last)?;
            combine_object_and_motion_weight_map(&base_weight_map, &motion_sal, cfg.motion_flow_weight)?
        } else {
            base_weight_map
        };

        // 7. Unified velocity + optional reward/done + optional memory + optional low-t FuturePyramid.
        let need_future_feat = cfg.future_feat_weight > 0.0;
        let need_future_det = cfg.future_det_weight > 0.0 && next_boxes.is_some();
        let need_temporal_det =
            cfg.temporal_det_weight > 0.0 && next_boxes.is_some() && mcfg.predictive_fusion;
        let emit_future = need_future_feat || need_future_det;
        let high_t_idx: Vec<u32> =
            t_vals.iter().enumerate().filter_map(|(bi, &tv)| (tv > 0.5).then_some(bi as u32)).collect();
        let any_low_t = high_t_idx.len() < b;

        let pred = model.predict_velocity_omni(
            &x_t,
            &ctx_noisy,
            &t_dev,
            &tau_dev,
            &action_in,
            memory,
            perception_ctx.as_ref(),
            emit_future && any_low_t,
        )?;
        let memory_out = pred.memory_out;
        let main_future_pyramid = pred.future_pyramid;

        // 7b. Optional Rectified-Flow Shortcut Self-Consistency distillation (reusing perception_ctx).
        let shortcut_pair = if cfg.shortcut_consistency_weight > 0.0 {
            Some(compute_omni_shortcut_predictions(
                model,
                teacher.unwrap_or(model),
                perception_ctx.as_ref(),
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
            )?)
        } else {
            None
        };

        // 7c. Optional Self-Perceptual multi-scale (P3 + P4 + P5) feature extraction via a frozen
        //     independent EMA `teacher.encoder` (pixel-space models only). When `teacher` is `None`
        //     or aliases `model`, skip cleanly so gradients flow only through `x1_pred` and never
        //     differentiate `model.encoder` as the perceptual feature extractor.
        let perceptual_teacher = (cfg.perceptual_loss_weight > 0.0 && !mcfg.latent_space)
            .then(|| teacher.filter(|t| !std::ptr::eq(*t, model)))
            .flatten();
        let perceptual_pyrs = if let Some(p_teacher) = perceptual_teacher {
            if p_teacher.device() != device {
                return Err(OmniError::Invalid(format!(
                    "OmniObjective: perceptual teacher device ({:?}) != input device ({device:?})",
                    p_teacher.device()
                )));
            }
            if p_teacher.config().latent_channels != mcfg.latent_channels {
                return Err(OmniError::Invalid(format!(
                    "OmniObjective: perceptual teacher latent_channels ({}) != model latent_channels ({})",
                    p_teacher.config().latent_channels,
                    mcfg.latent_channels
                )));
            }
            if p_teacher.encoder.parameters().iter().any(Tensor::requires_grad) {
                return Err(OmniError::Invalid(
                    "OmniObjective: perceptual teacher encoder parameters must be frozen (`requires_grad = false`, e.g. via `ModelEma`) so backward never computes gradients for teacher weights"
                        .into(),
                ));
            }
            let x1_pred_f32 = with_autocast(false, || -> Result<Tensor> {
                let v_pred_f32 = match_dtype(&pred.velocity, DType::F32)?;
                Ok(x_t.add(&one_minus_t.mul(&v_pred_f32)?)?)
            })?;
            let x1_pred_enc = match_dtype(&x1_pred_f32, p_teacher.weight_dtype())?;
            let pred_pyr = p_teacher.encoder.forward(&x1_pred_enc)?;
            let tgt_pyr = {
                let _ng = no_grad();
                let x1_enc = match_dtype(&x1_f32, p_teacher.weight_dtype())?;
                p_teacher.encoder.forward(&x1_enc)?
            };
            Some((pred_pyr, tgt_pyr))
        } else {
            None
        };

        // 8. Optional detached clean next-frame neck features for V-JEPA future_feat loss.
        //    When `jepa_use_ema_target = true` and an independent frozen EMA `teacher` is present,
        //    compute targets from `teacher.encoder` + `teacher.neck` (reusing `tgt_pyr` directly
        //    from step 7c whenever `perceptual_teacher` is the same teacher to avoid running
        //    `teacher.encoder(&x1)` twice!).
        let target_neck_opt = if need_future_feat {
            let _ng = no_grad();
            let jepa_teacher =
                cfg.jepa_use_ema_target.then(|| teacher.filter(|t| !std::ptr::eq(*t, model))).flatten();
            if let Some(jt) = jepa_teacher {
                if jt.device() != device {
                    return Err(OmniError::Invalid(format!(
                        "OmniObjective: JEPA teacher device ({:?}) != input device ({device:?})",
                        jt.device()
                    )));
                }
                if !jt.config().same_architecture(mcfg) {
                    return Err(OmniError::Invalid(
                        "OmniObjective: JEPA teacher architecture does not match student model".into(),
                    ));
                }
                if let (Some(pt), Some((_, tgt_pyr))) = (perceptual_teacher, &perceptual_pyrs)
                    && std::ptr::eq(pt, jt)
                {
                    Some(jt.neck.forward(tgt_pyr)?)
                } else {
                    let x1_cast = match_dtype(&x1_f32, jt.weight_dtype())?;
                    let pyr_next = jt.encoder.forward(&x1_cast)?;
                    Some(jt.neck.forward(&pyr_next)?)
                }
            } else {
                let x1_cast = match_dtype(&x1_f32, model.weight_dtype())?;
                let pyr_next = model.encoder.forward(&x1_cast)?;
                Some(model.neck.forward(&pyr_next)?)
            }
        } else {
            None
        };

        // 9. Parse next-frame GT targets once if needed by future_det or temporal_det.
        let next_targets_opt = if need_future_det || need_temporal_det {
            let nb = next_boxes.expect("checked");
            Some(frame_boxes_to_image_targets(nb, pixel_hw[0] as u32, pixel_hw[1] as u32, mcfg.num_classes)?)
        } else {
            None
        };

        // 10. Optional Temporal Occlusion Training forward through PredictiveFusionGate.
        //     ALWAYS uses a strictly causal detached `t = 0` future pyramid (never from `x_t` with
        //     `t > 0` or Gaussian `z0`) computed from deterministic `z0 = 0` (matching
        //     `TemporalDetectEngine`'s known-action causal prior policy) so `x1` can never leak
        //     into the temporal prior and training always matches inference.
        //     When `context_corrupt_prob > 0.0`, on samples selected for target corruption we also
        //     corrupt the immediately preceding frame `c_last` inside a local copy of `ctx_noisy`
        //     (using `cur_boxes` only — zero `x1` leakage!) so `PredictiveFusionGate` learns
        //     sustained 2-frame blackout and persistent low-light recovery.
        //     When high-t FuturePyramid calibration is also active and `c_last` was NOT corrupted,
        //     we reuse `prior_out.velocity` (`x1_hat_causal` at `t = 0, z0 = 0`) for free.
        let (temporal_head_opt, temporal_prior_opt, x1_hat_causal_full) = if need_temporal_det {
            let (x1_sel_opt, ctx_for_temporal, ctx_corrupted) = if cfg.context_corrupt_prob > 0.0
                && cfg.temporal_corrupt_prob > 0.0
            {
                let x1_sel: Vec<bool> = (0..b).map(|_| rng.next_f32() < cfg.temporal_corrupt_prob).collect();
                let ctx_sel: Vec<bool> =
                    x1_sel.iter().map(|&sel| sel && rng.next_f32() < cfg.context_corrupt_prob).collect();
                let (ctx_corrupt, did_ctx) = corrupt_context_last_frame_selected(
                    &ctx_noisy,
                    c,
                    mcfg.context_len,
                    cur_boxes,
                    &ctx_sel,
                    !mcfg.latent_space,
                    rng,
                )?;
                (Some(x1_sel), ctx_corrupt, did_ctx)
            } else {
                (None, ctx_noisy.clone(), false)
            };

            let (detached_prior, causal_x1_hat) = {
                let _ng = no_grad();
                let z0_det = Tensor::zeros_with([b, c, h, w], DType::F32, device)?;
                let t_zero = Tensor::zeros_with([b], DType::F32, device)?;
                let mem_det = memory.map(Tensor::detach);
                let pctx_det = if ctx_corrupted && mcfg.object_prior {
                    Some(model.extract_perception_context(&ctx_for_temporal)?)
                } else {
                    perception_ctx.as_ref().map(detach_perception_ctx)
                };
                let prior_out = model.predict_velocity_omni(
                    &z0_det,
                    &ctx_for_temporal,
                    &t_zero,
                    &tau_dev,
                    &action_in,
                    mem_det.as_ref(),
                    pctx_det.as_ref(),
                    true,
                )?;
                let fp = prior_out.future_pyramid.expect("emit_future = true");
                let x1_hat = if !ctx_corrupted && emit_future && !high_t_idx.is_empty() {
                    let v_f32 = with_autocast(false, || -> Result<Tensor> {
                        let v = match_dtype(&prior_out.velocity, DType::F32)?;
                        Ok(if mcfg.latent_space { v } else { v.clamp(-1.0, 1.0)? })
                    })?;
                    Some(v_f32.detach())
                } else {
                    None
                };
                (FuturePyramid { f3: fp.f3.detach(), f4: fp.f4.detach(), f5: fp.f5.detach() }, x1_hat)
            };
            let (x1_corrupt, _) = match x1_sel_opt {
                Some(ref x1_sel) => {
                    corrupt_frames_selected_in_space(&x1_f32, next_boxes, x1_sel, !mcfg.latent_space, rng)?
                }
                None => corrupt_target_frames_with_boxes_in_space(
                    &x1_f32,
                    next_boxes,
                    cfg.temporal_corrupt_prob,
                    !mcfg.latent_space,
                    rng,
                )?,
            };
            let (head, _, _) = model.forward_vision_with_prior(&x1_corrupt, &detached_prior)?;
            (Some(head), Some(detached_prior), causal_x1_hat)
        } else {
            (None, None, None)
        };

        // 11. Build calibrated FuturePyramid across the full batch:
        //     - `t <= 0.5` rows reuse `main_future_pyramid` (zero extra dynamics compute),
        //     - `t > 0.5` rows replace leaky GT `x_t` with strictly causal self-generated
        //       `x_t_hat = (1 - t) * z0 + t * x1_hat_causal.detach()` through the decoder-skipping
        //       bottleneck path (`predict_future_pyramid_only`), eliminating `x1` leakage while
        //       keeping `FuturePyramidAdapter` calibrated across the full `t in [0, 0.95]` range.
        let future_pyramid = if emit_future {
            if high_t_idx.is_empty() {
                main_future_pyramid
            } else {
                let fp_high = compute_causal_high_t_future_pyramid(
                    model,
                    x1_hat_causal_full.as_ref(),
                    &z0,
                    &ctx_noisy,
                    &t_vals,
                    &tau_dev,
                    &action_in,
                    memory,
                    perception_ctx.as_ref(),
                    &high_t_idx,
                    b,
                    device,
                )?;
                if !any_low_t {
                    Some(fp_high)
                } else {
                    let base = main_future_pyramid.as_ref().expect("emit_future && any_low_t");
                    Some(merge_future_pyramids(base, &fp_high, &high_t_idx, b)?)
                }
            }
        } else {
            None
        };

        // 11b. Optional anticipatory future detection forward on the full calibrated FuturePyramid.
        let future_det_head = if need_future_det {
            let fp = future_pyramid.as_ref().expect("emit_future enabled");
            let head = model.decode_future_head(fp, pixel_hw)?;
            let next_targets = next_targets_opt.as_ref().expect("parsed");
            let fp_scale: f32 = t_vals.iter().map(|&tv| (1.0 - tv).max(0.5)).sum::<f32>() / (b as f32);
            Some((head, next_targets, fp_scale))
        } else {
            None
        };

        // 12. Assemble ALL loss reductions strictly in F32 with autocast disabled.
        let loss_tensors = with_autocast(false, || -> Result<OmniLossTensors> {
            // 12a. Object-Aware Rectified Flow loss.
            let v_pred = match_dtype(&pred.velocity, DType::F32)?;
            let diff = v_pred.sub(&v_target)?;
            let need_x1_err = cfg.x1_loss_weighting || cfg.l1_loss_weight > 0.0 || cfg.edge_loss_weight > 0.0;
            let x1_err = if need_x1_err { Some(diff.mul(&one_minus_t)?) } else { None };
            let mut flow_loss = if cfg.x1_loss_weighting {
                x1_err.as_ref().expect("computed").square()?.mul(&weight_map)?.mean_all()?
            } else {
                diff.square()?.mul(&weight_map)?.mean_all()?
            };
            if cfg.l1_loss_weight > 0.0 {
                let charb = weighted_charbonnier_mean(x1_err.as_ref().expect("computed"), &weight_map)?;
                flow_loss = flow_loss.add(&charb.mul_scalar(cfg.l1_loss_weight)?)?;
            }
            if cfg.edge_loss_weight > 0.0 && (h > 1 || w > 1) {
                let edge =
                    weighted_spatial_gradient_mse(x1_err.as_ref().expect("computed"), &weight_map, h, w)?;
                flow_loss = flow_loss.add(&edge.mul_scalar(cfg.edge_loss_weight)?)?;
            }
            let mut total = flow_loss.clone();

            // 12a-2. Self-Perceptual multi-scale (P3 + P4 + P5) teacher-encoder feature loss.
            //        Weighted by `0.25 + 0.75 * t` in [0.25, 1.0] so high-noise `t ~ 0` uncertainty
            //        never dominates clean high-`t` edge/object sharpening while still supervising
            //        1-step `t = 0` predictions.
            let perceptual_opt = if let Some((pred_pyr, tgt_pyr)) = &perceptual_pyrs {
                let perc_t_weight = t_4d.mul_scalar(0.75)?.add_scalar(0.25)?;
                let pl = self_perceptual_feature_loss(pred_pyr, tgt_pyr, &perc_t_weight)?;
                total = total.add(&pl.mul_scalar(cfg.perceptual_loss_weight)?)?;
                Some(pl)
            } else {
                None
            };

            // 12b. Current-frame object detection loss.
            let det_opt = if let (Some(head), Some(cb)) = (cur_head_opt, cur_boxes) {
                let cur_targets = frame_boxes_to_image_targets(
                    cb,
                    pixel_hw[0] as u32,
                    pixel_hw[1] as u32,
                    mcfg.num_classes,
                )?;
                let dl = compute_head_detection_loss(
                    &head,
                    &cur_targets,
                    &cfg.loss_cfg,
                    cfg.iou_loss_weight,
                    o2m_w,
                )?;
                total = total.add(&dl.mul_scalar(cfg.det_loss_weight)?)?;
                Some(dl)
            } else {
                None
            };

            // 12c. Calibrated V-JEPA future feature pyramid loss weighted per-sample by `(1 - t).max(0.5)`.
            let future_feat_opt = if let (Some(fp), Some(tgt_neck)) = (&future_pyramid, &target_neck_opt) {
                let fp_weight_4d = one_minus_t.maximum_scalar(0.5)?;
                let ff = jepa_future_feat_loss(fp, tgt_neck, &fp_weight_4d, cfg.jepa_cosine_weight)?;
                total = total.add(&ff.mul_scalar(cfg.future_feat_weight)?)?;
                Some(ff)
            } else {
                None
            };

            // 12d. Calibrated anticipatory future detection loss on the full batch, scaled by the
            //      batch mean `mean((1 - t).max(0.5))` to keep TAL batch normalization intact.
            let future_det_opt = if let Some((f_head, next_targets, fp_scale)) = future_det_head {
                let fd_raw = compute_head_detection_loss(
                    &f_head,
                    next_targets,
                    &cfg.loss_cfg,
                    cfg.iou_loss_weight,
                    o2m_w,
                )?;
                let fd = fd_raw.mul_scalar(fp_scale)?;
                total = total.add(&fd.mul_scalar(cfg.future_det_weight)?)?;
                Some(fd)
            } else {
                None
            };

            // 12e. Temporal Occlusion Training loss through PredictiveFusionGate.
            let temporal_det_opt = if let Some(t_head) = temporal_head_opt {
                let next_targets = next_targets_opt.as_ref().expect("parsed");
                let td = compute_head_detection_loss(
                    &t_head,
                    next_targets,
                    &cfg.loss_cfg,
                    cfg.iou_loss_weight,
                    o2m_w,
                )?;
                total = total.add(&td.mul_scalar(cfg.temporal_det_weight)?)?;
                Some(td)
            } else {
                None
            };

            // 12f. Optional Rectified-Flow Shortcut Self-Consistency loss.
            let shortcut_opt = if let Some((v_pred_sc, v_target_sc)) = shortcut_pair {
                let v_pred_f32 = match_dtype(&v_pred_sc, DType::F32)?;
                let sc_loss = v_pred_f32.sub(&v_target_sc)?.square()?.mean_all()?;
                total = total.add(&sc_loss.mul_scalar(cfg.shortcut_consistency_weight)?)?;
                Some(sc_loss)
            } else {
                None
            };

            // 12g. Auxiliary symlog reward MSE.
            let reward_opt = if let (Some(r_pred), Some(r_tgt)) = (pred.reward, reward_target)
                && cfg.reward_loss_weight > 0.0
            {
                let r_pred_f32 = match_dtype(&r_pred, DType::F32)?;
                let r_tgt_f32 = match_dtype(r_tgt, DType::F32)?.reshape([b, 1])?;
                let r_tgt_sym = symlog(&r_tgt_f32)?;
                let r_sq = r_pred_f32.sub(&r_tgt_sym)?.square()?;
                let r_loss = if cfg.aux_low_t_weighting {
                    r_sq.mul(&one_minus_t.reshape([b, 1])?)?.mean_all()?
                } else {
                    r_sq.mean_all()?
                };
                total = total.add(&r_loss.mul_scalar(cfg.reward_loss_weight)?)?;
                Some(r_loss)
            } else {
                None
            };

            // 12h. Auxiliary 2-class done cross-entropy.
            let done_opt = if let (Some(d_logits), Some(d_tgt)) = (pred.done_logits, done_target)
                && cfg.done_loss_weight > 0.0
            {
                let d_logits_f32 = match_dtype(&d_logits, DType::F32)?;
                let log_probs = d_logits_f32.log_softmax(-1)?;
                let weighted_oh = build_binary_one_hot_weighted(d_tgt, b, cfg.done_pos_weight, device)?;
                let per_sample_ce = weighted_oh.mul(&log_probs)?.sum([1], false)?.neg()?;
                let ce = if cfg.aux_low_t_weighting {
                    per_sample_ce.mul(&one_minus_t.reshape([b])?)?.mean_all()?
                } else {
                    per_sample_ce.mean_all()?
                };
                total = total.add(&ce.mul_scalar(cfg.done_loss_weight)?)?;
                Some(ce)
            } else {
                None
            };

            Ok(OmniLossTensors {
                total,
                flow: Some(flow_loss),
                perceptual: perceptual_opt,
                det: det_opt,
                future_feat: future_feat_opt,
                future_det: future_det_opt,
                temporal_det: temporal_det_opt,
                shortcut: shortcut_opt,
                reward: reward_opt,
                done: done_opt,
                temporal_prior: temporal_prior_opt,
            })
        })?;

        Ok((loss_tensors, memory_out))
    }
}
