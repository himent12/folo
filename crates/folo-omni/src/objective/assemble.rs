//! Strict-`F32` loss reduction assembly for [`super::OmniObjective`] (flow MSE/Charbonnier/edge/
//! Laplacian, self-perceptual, two-point Straight-Flow, batched current/future/temporal detection,
//! V-JEPA future feature alignment, shortcut self-consistency, symlog reward, and done CE).

use folo_core::{DType, Device, Tensor, with_autocast};
use folo_data::world::FrameBox;
use folo_vision::loss::ImageTargets;
use folo_vision::model::v2::HeadOutputV2;
use folo_world::symlog;

use super::config::OmniObjectiveConfig;
use super::det_loss::compute_heads_detection_losses_batched;
use super::flow_losses::{
    jepa_future_feat_loss, laplacian_pyramid_flow_loss, normalize_weight_map_f32,
    self_perceptual_feature_loss, straight_flow_loss, weighted_charbonnier_mean,
    weighted_spatial_gradient_mse,
};
use super::loss_helpers::{build_binary_one_hot_weighted, frame_boxes_to_image_targets, match_dtype};
use super::loss_types::OmniLossTensors;
use crate::error::Result;
use crate::model::encoder::NeckInputs;
use crate::model::{FuturePyramid, OmniNeckFeatures};

/// Inputs gathered during the forward stages of [`super::OmniObjective::compute_joint_step_tensors`]
/// and reduced strictly in `F32` by [`assemble_joint_losses`].
pub(super) struct JointLossInputs<'a> {
    pub cfg: &'a OmniObjectiveConfig,
    pub num_classes: usize,
    pub pixel_hw: [usize; 2],
    pub batch: usize,
    pub h: usize,
    pub w: usize,
    pub device: Device,
    pub o2m_w: f32,
    pub det_loss_scale: f32,
    pub t_4d: &'a Tensor,
    pub one_minus_t: &'a Tensor,
    pub v_pred_f32: &'a Tensor,
    pub v_target: &'a Tensor,
    pub x1_pred_f32_opt: Option<&'a Tensor>,
    pub weight_map: &'a Tensor,
    pub perceptual_pyrs: Option<&'a (NeckInputs, NeckInputs)>,
    pub straightness_ref: Option<(usize, &'a Tensor)>,
    pub cur_head_opt: Option<&'a HeadOutputV2>,
    pub cur_boxes: Option<&'a [Vec<FrameBox>]>,
    pub future_pyramid: Option<&'a FuturePyramid>,
    pub target_neck_opt: Option<&'a OmniNeckFeatures>,
    pub future_det_head: Option<(&'a HeadOutputV2, &'a [ImageTargets], f32)>,
    pub temporal_head_opt: Option<&'a HeadOutputV2>,
    pub next_targets_opt: Option<&'a [ImageTargets]>,
    pub shortcut_pair: Option<(Tensor, Tensor)>,
    pub reward_pred: Option<Tensor>,
    pub reward_target: Option<&'a Tensor>,
    pub done_logits: Option<Tensor>,
    pub done_target: Option<&'a Tensor>,
    pub temporal_prior_opt: Option<FuturePyramid>,
}

/// Assemble all joint training loss scalars strictly in `F32` with autocast disabled.
pub(super) fn assemble_joint_losses(inp: JointLossInputs<'_>) -> Result<OmniLossTensors> {
    let cfg = inp.cfg;
    let b = inp.batch;
    let h = inp.h;
    let w = inp.w;

    with_autocast(false, || -> Result<OmniLossTensors> {
        // 12a. Object- + Motion-Aware Rectified Flow loss (MSE + Charbonnier + edge + Laplacian).
        let diff = inp.v_pred_f32.sub(inp.v_target)?;
        let need_x1_err = cfg.x1_loss_weighting
            || cfg.l1_loss_weight > 0.0
            || cfg.edge_loss_weight > 0.0
            || cfg.laplacian_flow_weight > 0.0;
        let x1_err = if need_x1_err { Some(diff.mul(inp.one_minus_t)?) } else { None };
        let mut flow_loss = if cfg.x1_loss_weighting {
            x1_err.as_ref().expect("computed").square()?.mul(inp.weight_map)?.mean_all()?
        } else {
            diff.square()?.mul(inp.weight_map)?.mean_all()?
        };
        if cfg.l1_loss_weight > 0.0 {
            let charb = weighted_charbonnier_mean(x1_err.as_ref().expect("computed"), inp.weight_map)?;
            flow_loss = flow_loss.add(&charb.mul_scalar(cfg.l1_loss_weight)?)?;
        }
        if cfg.edge_loss_weight > 0.0 && (h > 1 || w > 1) {
            let edge =
                weighted_spatial_gradient_mse(x1_err.as_ref().expect("computed"), inp.weight_map, h, w)?;
            flow_loss = flow_loss.add(&edge.mul_scalar(cfg.edge_loss_weight)?)?;
        }
        if cfg.laplacian_flow_weight > 0.0 && h >= 2 && w >= 2 {
            let lap = laplacian_pyramid_flow_loss(x1_err.as_ref().expect("computed"), inp.weight_map)?;
            flow_loss = flow_loss.add(&lap.mul_scalar(cfg.laplacian_flow_weight)?)?;
        }
        let mut total = flow_loss.clone();

        // 12a-2. Self-Perceptual multi-scale (P3 + P4 + P5) teacher-encoder feature loss.
        let perceptual_opt = if let Some((pred_pyr, tgt_pyr)) = inp.perceptual_pyrs {
            let perc_t_weight = inp.t_4d.mul_scalar(0.75)?.add_scalar(0.25)?;
            let pl = self_perceptual_feature_loss(
                [&pred_pyr.p3, &pred_pyr.p4, &pred_pyr.p5],
                [&tgt_pyr.p3, &tgt_pyr.p4, &tgt_pyr.p5],
                &perc_t_weight,
            )?;
            total = total.add(&pl.mul_scalar(cfg.perceptual_loss_weight)?)?;
            Some(pl)
        } else {
            None
        };

        // 12a-3. Two-Point Straight-Flow trajectory rectification loss.
        let straightness_opt = if let Some((k_sf, x1_ref)) = inp.straightness_ref {
            let x1_pred_f32 = inp.x1_pred_f32_opt.expect("computed for straightness");
            let x1_pred_sub = if k_sf == b { x1_pred_f32.clone() } else { x1_pred_f32.narrow(0, 0, k_sf)? };
            let w_sub = if k_sf == b {
                inp.weight_map.clone()
            } else {
                normalize_weight_map_f32(&inp.weight_map.narrow(0, 0, k_sf)?)?
            };
            let sl = straight_flow_loss(&x1_pred_sub, x1_ref, &w_sub)?;
            total = total.add(&sl.mul_scalar(cfg.flow_straightness_weight)?)?;
            Some(sl)
        } else {
            None
        };

        // 12b + 12d + 12e. Batched fused GPU detection losses across current (`det`),
        //                  anticipatory (`future_det`), and temporal (`temporal_det`) heads.
        let cur_targets_opt = if let (Some(_), Some(cb)) = (inp.cur_head_opt, inp.cur_boxes) {
            Some(frame_boxes_to_image_targets(
                cb,
                inp.pixel_hw[0] as u32,
                inp.pixel_hw[1] as u32,
                inp.num_classes,
            )?)
        } else {
            None
        };
        let mut det_specs = Vec::with_capacity(3);
        let cur_slot = if let (Some(head), Some(tgt)) = (inp.cur_head_opt, cur_targets_opt.as_ref()) {
            let idx = det_specs.len();
            det_specs.push((head, tgt.as_slice()));
            Some(idx)
        } else {
            None
        };
        let fut_slot = if let Some((f_head, next_targets, _)) = inp.future_det_head {
            let idx = det_specs.len();
            det_specs.push((f_head, next_targets));
            Some(idx)
        } else {
            None
        };
        let tmp_slot = if let Some(t_head) = inp.temporal_head_opt {
            let next_targets = inp.next_targets_opt.expect("parsed");
            let idx = det_specs.len();
            det_specs.push((t_head, next_targets));
            Some(idx)
        } else {
            None
        };
        let det_losses = compute_heads_detection_losses_batched(
            &det_specs,
            &cfg.loss_cfg,
            cfg.iou_loss_weight,
            inp.o2m_w,
        )?;
        let det_known_finite = det_losses.iter().all(|d| d.known_finite);

        let det_opt = if let Some(idx) = cur_slot {
            let dl = det_losses[idx].tensor.clone();
            let eff_det_w = cfg.det_loss_weight * inp.det_loss_scale;
            total = total.add(&dl.mul_scalar(eff_det_w)?)?;
            Some(dl)
        } else {
            None
        };

        // 12c. Calibrated V-JEPA future feature pyramid loss weighted per-sample by `(1 - t).max(0.5)`.
        let future_feat_opt = if let (Some(fp), Some(tgt_neck)) = (inp.future_pyramid, inp.target_neck_opt) {
            let fp_weight_4d = inp.one_minus_t.maximum_scalar(0.5)?;
            let ff = jepa_future_feat_loss(fp, tgt_neck, &fp_weight_4d, cfg.jepa_cosine_weight)?;
            total = total.add(&ff.mul_scalar(cfg.future_feat_weight)?)?;
            Some(ff)
        } else {
            None
        };

        // 12d. Calibrated anticipatory future detection loss on the full batch.
        let future_det_opt = if let (Some(idx), Some((_, _, fp_scale))) = (fut_slot, inp.future_det_head) {
            let fd = det_losses[idx].tensor.mul_scalar(fp_scale)?;
            total = total.add(&fd.mul_scalar(cfg.future_det_weight)?)?;
            Some(fd)
        } else {
            None
        };

        // 12e. Temporal Occlusion Training loss through PredictiveFusionGate.
        let temporal_det_opt = if let Some(idx) = tmp_slot {
            let td = det_losses[idx].tensor.clone();
            total = total.add(&td.mul_scalar(cfg.temporal_det_weight)?)?;
            Some(td)
        } else {
            None
        };

        // 12f. Optional Rectified-Flow Shortcut Self-Consistency loss.
        let shortcut_opt = if let Some((v_pred_sc, v_target_sc)) = inp.shortcut_pair {
            let v_pred_f32 = match_dtype(&v_pred_sc, DType::F32)?;
            let sc_loss = v_pred_f32.sub(&v_target_sc)?.square()?.mean_all()?;
            total = total.add(&sc_loss.mul_scalar(cfg.shortcut_consistency_weight)?)?;
            Some(sc_loss)
        } else {
            None
        };

        // 12g. Auxiliary symlog reward MSE.
        let reward_opt = if let (Some(r_pred), Some(r_tgt)) = (inp.reward_pred, inp.reward_target)
            && cfg.reward_loss_weight > 0.0
        {
            let r_pred_f32 = match_dtype(&r_pred, DType::F32)?;
            let r_tgt_f32 = match_dtype(r_tgt, DType::F32)?.reshape([b, 1])?;
            let r_tgt_sym = symlog(&r_tgt_f32)?;
            let r_sq = r_pred_f32.sub(&r_tgt_sym)?.square()?;
            let r_loss = if cfg.aux_low_t_weighting {
                r_sq.mul(&inp.one_minus_t.reshape([b, 1])?)?.mean_all()?
            } else {
                r_sq.mean_all()?
            };
            total = total.add(&r_loss.mul_scalar(cfg.reward_loss_weight)?)?;
            Some(r_loss)
        } else {
            None
        };

        // 12h. Auxiliary 2-class done cross-entropy.
        let done_opt = if let (Some(d_logits), Some(d_tgt)) = (inp.done_logits, inp.done_target)
            && cfg.done_loss_weight > 0.0
        {
            let d_logits_f32 = match_dtype(&d_logits, DType::F32)?;
            let log_probs = d_logits_f32.log_softmax(-1)?;
            let weighted_oh = build_binary_one_hot_weighted(d_tgt, b, cfg.done_pos_weight, inp.device)?;
            let per_sample_ce = weighted_oh.mul(&log_probs)?.sum([1], false)?.neg()?;
            let ce = if cfg.aux_low_t_weighting {
                per_sample_ce.mul(&inp.one_minus_t.reshape([b])?)?.mean_all()?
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
            known_finite: det_known_finite,
            flow: Some(flow_loss),
            perceptual: perceptual_opt,
            straightness: straightness_opt,
            det: det_opt,
            future_feat: future_feat_opt,
            future_det: future_det_opt,
            temporal_det: temporal_det_opt,
            shortcut: shortcut_opt,
            reward: reward_opt,
            done: done_opt,
            temporal_prior: inp.temporal_prior_opt,
        })
    })
}
