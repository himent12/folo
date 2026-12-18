//! Strict-`F32` loss reduction assembly for [`super::OmniObjective`].

use folo_core::{DType, Device, Tensor, with_autocast};
use folo_data::world::FrameBox;
use folo_vision::loss::ImageTargets;
use folo_vision::model::v2::HeadOutputV2;
use folo_world::{WorldActionConfig, symlog};

use super::config::OmniObjectiveConfig;
use super::det_loss::compute_heads_detection_losses_batched;
use super::flow_losses::{
    jepa_future_feat_loss, laplacian_pyramid_flow_loss, normalize_weight_map_f32,
    self_perceptual_feature_loss, straight_flow_loss, weighted_charbonnier_mean,
    weighted_spatial_gradient_mse,
};
use super::loss_helpers::{
    build_binary_one_hot_weighted, compute_action_prior_loss, frame_boxes_to_image_targets, match_dtype,
};
use super::loss_types::OmniLossTensors;
use crate::error::Result;
use crate::model::encoder::NeckInputs;
use crate::model::{ActionPriorOutput, FuturePyramid, OmniNeckFeatures};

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
    pub cur_is_pseudo: Option<&'a [bool]>,
    pub next_is_pseudo: Option<&'a [bool]>,
    pub pseudo_label_weight: f32,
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
    pub action_prior_pred: Option<&'a ActionPriorOutput>,
    pub raw_action: &'a Tensor,
    pub action_cfg: &'a WorldActionConfig,
    pub context_len: usize,
    pub temporal_prior_opt: Option<FuturePyramid>,
}

pub(super) fn assemble_joint_losses(inp: JointLossInputs<'_>) -> Result<OmniLossTensors> {
    let (cfg, b, h, w) = (inp.cfg, inp.batch, inp.h, inp.w);

    with_autocast(false, || -> Result<OmniLossTensors> {
        // 12a. Object- + Motion-Aware Rectified Flow loss (MSE + Charbonnier + edge + Laplacian).
        let diff = inp.v_pred_f32.sub(inp.v_target)?;
        let need_x1_err = cfg.x1_loss_weighting
            || cfg.l1_loss_weight > 0.0
            || cfg.edge_loss_weight > 0.0
            || cfg.laplacian_flow_weight > 0.0;
        let x1_err = need_x1_err.then(|| diff.mul(inp.one_minus_t)).transpose()?;
        let mut flow_loss = if cfg.x1_loss_weighting {
            x1_err.as_ref().expect("computed").square()?.mul(inp.weight_map)?.mean_all()?
        } else {
            diff.square()?.mul(inp.weight_map)?.mean_all()?
        };
        if let Some(ref xe) = x1_err {
            if cfg.l1_loss_weight > 0.0 {
                flow_loss = flow_loss
                    .add(&weighted_charbonnier_mean(xe, inp.weight_map)?.mul_scalar(cfg.l1_loss_weight)?)?;
            }
            if cfg.edge_loss_weight > 0.0 && (h > 1 || w > 1) {
                flow_loss = flow_loss.add(
                    &weighted_spatial_gradient_mse(xe, inp.weight_map, h, w)?
                        .mul_scalar(cfg.edge_loss_weight)?,
                )?;
            }
            if cfg.laplacian_flow_weight > 0.0 && h >= 2 && w >= 2 {
                flow_loss = flow_loss.add(
                    &laplacian_pyramid_flow_loss(xe, inp.weight_map)?
                        .mul_scalar(cfg.laplacian_flow_weight)?,
                )?;
            }
        }
        let mut total = flow_loss.clone();
        let mut add_term = |term: Tensor, weight: f32| -> Result<Tensor> {
            total = total.add(&term.mul_scalar(weight)?)?;
            Ok(term)
        };

        let perceptual = inp
            .perceptual_pyrs
            .map(|(pred_pyr, tgt_pyr)| {
                let perc_t_weight = inp.t_4d.mul_scalar(0.75)?.add_scalar(0.25)?;
                let pl = self_perceptual_feature_loss(
                    [&pred_pyr.p3, &pred_pyr.p4, &pred_pyr.p5],
                    [&tgt_pyr.p3, &tgt_pyr.p4, &tgt_pyr.p5],
                    &perc_t_weight,
                )?;
                add_term(pl, cfg.perceptual_loss_weight)
            })
            .transpose()?;

        let straightness = inp
            .straightness_ref
            .map(|(k_sf, x1_ref)| {
                let x1_pred_f32 = inp.x1_pred_f32_opt.expect("computed for straightness");
                let x1_pred_sub =
                    if k_sf == b { x1_pred_f32.clone() } else { x1_pred_f32.narrow(0, 0, k_sf)? };
                let w_sub = if k_sf == b {
                    inp.weight_map.clone()
                } else {
                    normalize_weight_map_f32(&inp.weight_map.narrow(0, 0, k_sf)?)?
                };
                add_term(straight_flow_loss(&x1_pred_sub, x1_ref, &w_sub)?, cfg.flow_straightness_weight)
            })
            .transpose()?;

        // Batched fused GPU detection losses across current, anticipatory, and temporal heads,
        // supporting exact per-row pseudo-label weighting on mixed GT+pseudo batches while keeping
        // the logged `det` loss raw/unscaled for `adaptive_task_balance`.
        let cur_targets_opt = match (inp.cur_head_opt, inp.cur_boxes) {
            (Some(_), Some(cb)) => Some(frame_boxes_to_image_targets(
                cb,
                inp.pixel_hw[0] as u32,
                inp.pixel_hw[1] as u32,
                inp.num_classes,
            )?),
            _ => None,
        };
        enum HeadSlot {
            Whole { slot: usize, all_pseudo: bool },
            Split { gt_slot: usize, pseudo_slot: usize, n_gt: usize, n_pseudo: usize },
        }
        fn plan_head<'a>(
            head_opt: Option<(&'a HeadOutputV2, &'a [ImageTargets])>,
            is_pseudo: Option<&[bool]>,
            pseudo_label_weight: f32,
            device: Device,
            owned: &mut Vec<(HeadOutputV2, Vec<ImageTargets>)>,
            entries: &mut Vec<DetSpecRef<'a>>,
        ) -> Result<Option<HeadSlot>> {
            let Some((head, targets)) = head_opt else { return Ok(None) };
            let n_total = targets.len();
            let Some(mask) = is_pseudo.filter(|m| m.len() == n_total && m.iter().any(|&p| p)) else {
                let slot = entries.len();
                entries.push(DetSpecRef::Borrowed(head, targets));
                return Ok(Some(HeadSlot::Whole { slot, all_pseudo: false }));
            };
            let n_pseudo = mask.iter().filter(|&&p| p).count();
            if n_pseudo == n_total || pseudo_label_weight == 1.0 {
                let slot = entries.len();
                entries.push(DetSpecRef::Borrowed(head, targets));
                return Ok(Some(HeadSlot::Whole { slot, all_pseudo: n_pseudo == n_total }));
            }
            let mut gt_idx = Vec::with_capacity(n_total - n_pseudo);
            let mut ps_idx = Vec::with_capacity(n_pseudo);
            let mut gt_t = Vec::with_capacity(n_total - n_pseudo);
            let mut ps_t = Vec::with_capacity(n_pseudo);
            for (i, &is_p) in mask.iter().enumerate() {
                if is_p {
                    ps_idx.push(i as u32);
                    ps_t.push(targets[i].clone());
                } else {
                    gt_idx.push(i as u32);
                    gt_t.push(targets[i].clone());
                }
            }
            let gt_head = slice_head_v2(head, &gt_idx, device)?;
            let ps_head = slice_head_v2(head, &ps_idx, device)?;
            let gt_owned = owned.len();
            owned.push((gt_head, gt_t));
            let ps_owned = owned.len();
            owned.push((ps_head, ps_t));
            let gt_slot = entries.len();
            entries.push(DetSpecRef::Owned(gt_owned));
            let pseudo_slot = entries.len();
            entries.push(DetSpecRef::Owned(ps_owned));
            Ok(Some(HeadSlot::Split { gt_slot, pseudo_slot, n_gt: n_total - n_pseudo, n_pseudo }))
        }
        let mut owned_heads: Vec<(HeadOutputV2, Vec<ImageTargets>)> = Vec::new();
        let mut raw_entries: Vec<DetSpecRef<'_>> = Vec::with_capacity(6);

        let cur_plan = plan_head(
            inp.cur_head_opt.zip(cur_targets_opt.as_deref()),
            inp.cur_is_pseudo,
            inp.pseudo_label_weight,
            inp.device,
            &mut owned_heads,
            &mut raw_entries,
        )?;
        let fut_plan = plan_head(
            inp.future_det_head.map(|(h, t, _)| (h, t)),
            inp.next_is_pseudo,
            inp.pseudo_label_weight,
            inp.device,
            &mut owned_heads,
            &mut raw_entries,
        )?;
        let tmp_plan = plan_head(
            inp.temporal_head_opt.map(|h| (h, inp.next_targets_opt.expect("parsed"))),
            inp.next_is_pseudo,
            inp.pseudo_label_weight,
            inp.device,
            &mut owned_heads,
            &mut raw_entries,
        )?;

        let det_specs: Vec<(&HeadOutputV2, &[ImageTargets])> = raw_entries
            .iter()
            .map(|r| match *r {
                DetSpecRef::Borrowed(h, t) => (h, t),
                DetSpecRef::Owned(idx) => (&owned_heads[idx].0, owned_heads[idx].1.as_slice()),
            })
            .collect();
        let mut det_losses = compute_heads_detection_losses_batched(
            &det_specs,
            &cfg.loss_cfg,
            cfg.iou_loss_weight,
            inp.o2m_w,
        )?;
        match cur_plan {
            Some(HeadSlot::Whole { slot, .. }) => {
                let (head, targets) = det_specs[slot];
                super::subcell::add(&mut det_losses[slot], head, targets, cfg.subcell_weight)?;
            }
            Some(HeadSlot::Split { gt_slot, pseudo_slot, .. }) => {
                let (gh, gt) = det_specs[gt_slot];
                super::subcell::add(&mut det_losses[gt_slot], gh, gt, cfg.subcell_weight)?;
                let (ph, pt) = det_specs[pseudo_slot];
                super::subcell::add(&mut det_losses[pseudo_slot], ph, pt, cfg.subcell_weight)?;
            }
            None => {}
        }
        let det_known_finite = det_losses.iter().all(|d| d.known_finite);
        let det_tensors: Vec<Tensor> = det_losses.into_iter().map(|d| d.tensor).collect();

        let pw = inp.pseudo_label_weight;
        fn finalize_det(
            det_tensors: &[Tensor],
            plan: Option<HeadSlot>,
            base_w: f32,
            pre_scale: f32,
            pw: f32,
            add_term: &mut impl FnMut(Tensor, f32) -> Result<Tensor>,
        ) -> Result<Option<Tensor>> {
            let Some(plan) = plan else { return Ok(None) };
            let maybe_pre = |t: Tensor| -> Result<Tensor> {
                if pre_scale == 1.0 { Ok(t) } else { Ok(t.mul_scalar(pre_scale)?) }
            };
            match plan {
                HeadSlot::Whole { slot, all_pseudo } => {
                    let raw = maybe_pre(det_tensors[slot].clone())?;
                    let eff_w = if all_pseudo { base_w * pw } else { base_w };
                    if eff_w > 0.0 {
                        add_term(raw.clone(), eff_w)?;
                    }
                    Ok(Some(raw))
                }
                HeadSlot::Split { gt_slot, pseudo_slot, n_gt, n_pseudo } => {
                    let denom = (n_gt + n_pseudo) as f32;
                    let fg = n_gt as f32 / denom;
                    let fp = n_pseudo as f32 / denom;
                    let gt_raw = maybe_pre(det_tensors[gt_slot].clone())?;
                    let ps_raw = maybe_pre(det_tensors[pseudo_slot].clone())?;
                    let raw = gt_raw.mul_scalar(fg)?.add(&ps_raw.mul_scalar(fp)?)?;
                    if base_w > 0.0 {
                        add_term(gt_raw, base_w * fg)?;
                        if pw > 0.0 {
                            add_term(ps_raw, base_w * fp * pw)?;
                        }
                    }
                    Ok(Some(raw))
                }
            }
        }

        let det = finalize_det(
            &det_tensors,
            cur_plan,
            cfg.det_loss_weight * inp.det_loss_scale,
            1.0,
            pw,
            &mut add_term,
        )?;
        let future_feat = inp
            .future_pyramid
            .zip(inp.target_neck_opt)
            .map(|(fp, tgt_neck)| {
                let fp_weight_4d = inp.one_minus_t.maximum_scalar(0.5)?;
                add_term(
                    jepa_future_feat_loss(fp, tgt_neck, &fp_weight_4d, cfg.jepa_cosine_weight)?,
                    cfg.future_feat_weight,
                )
            })
            .transpose()?;
        let future_det = match (fut_plan, inp.future_det_head) {
            (Some(plan), Some((_, _, fp_scale))) => {
                finalize_det(&det_tensors, Some(plan), cfg.future_det_weight, fp_scale, pw, &mut add_term)?
            }
            _ => None,
        };
        let temporal_det =
            finalize_det(&det_tensors, tmp_plan, cfg.temporal_det_weight, 1.0, pw, &mut add_term)?;
        let shortcut = inp
            .shortcut_pair
            .map(|(v_pred_sc, v_target_sc)| {
                let sc = match_dtype(&v_pred_sc, DType::F32)?.sub(&v_target_sc)?.square()?.mean_all()?;
                add_term(sc, cfg.shortcut_consistency_weight)
            })
            .transpose()?;
        let reward = if let (Some(r_pred), Some(r_tgt)) = (inp.reward_pred, inp.reward_target)
            && cfg.reward_loss_weight > 0.0
        {
            let r_tgt_sym = symlog(&match_dtype(r_tgt, DType::F32)?.reshape([b, 1])?)?;
            let r_sq = match_dtype(&r_pred, DType::F32)?.sub(&r_tgt_sym)?.square()?;
            let r_loss = if cfg.aux_low_t_weighting {
                r_sq.mul(&inp.one_minus_t.reshape([b, 1])?)?.mean_all()?
            } else {
                r_sq.mean_all()?
            };
            Some(add_term(r_loss, cfg.reward_loss_weight)?)
        } else {
            None
        };
        let done = if let (Some(d_logits), Some(d_tgt)) = (inp.done_logits, inp.done_target)
            && cfg.done_loss_weight > 0.0
        {
            let log_probs = match_dtype(&d_logits, DType::F32)?.log_softmax(-1)?;
            let weighted_oh = build_binary_one_hot_weighted(d_tgt, b, cfg.done_pos_weight, inp.device)?;
            let per_sample_ce = weighted_oh.mul(&log_probs)?.sum([1], false)?.neg()?;
            let ce = if cfg.aux_low_t_weighting {
                per_sample_ce.mul(&inp.one_minus_t.reshape([b])?)?.mean_all()?
            } else {
                per_sample_ce.mean_all()?
            };
            Some(add_term(ce, cfg.done_loss_weight)?)
        } else {
            None
        };

        let action_prior = if let Some(ap_pred) = inp.action_prior_pred
            && cfg.action_prior_loss_weight > 0.0
        {
            let ap_loss = compute_action_prior_loss(
                ap_pred,
                inp.raw_action,
                inp.action_cfg,
                b,
                inp.context_len,
                inp.device,
            )?;
            Some(add_term(ap_loss, cfg.action_prior_loss_weight)?)
        } else {
            None
        };

        Ok(OmniLossTensors {
            total,
            known_finite: det_known_finite,
            flow: Some(flow_loss),
            perceptual,
            straightness,
            det,
            future_feat,
            future_det,
            temporal_det,
            shortcut,
            reward,
            done,
            action_prior,
            temporal_prior: inp.temporal_prior_opt,
        })
    })
}

enum DetSpecRef<'a> {
    Borrowed(&'a HeadOutputV2, &'a [ImageTargets]),
    Owned(usize),
}

fn slice_head_v2(head: &HeadOutputV2, indices: &[u32], device: Device) -> Result<HeadOutputV2> {
    let idx_cpu = Tensor::from_slice(indices, [indices.len()])?;
    let idx_t = if device.is_cpu() { idx_cpu } else { idx_cpu.to_device(device)? };
    let o2o = match &head.o2o {
        Some((b, c)) => Some((b.index_select(0, &idx_t)?, c.index_select(0, &idx_t)?)),
        None => None,
    };
    let iou_raw = head.iou_raw.as_ref().map(|t| t.index_select(0, &idx_t)).transpose()?;
    let aux_box_raw =
        head.aux_box_raw.iter().map(|t| t.index_select(0, &idx_t)).collect::<folo_core::Result<Vec<_>>>()?;
    Ok(HeadOutputV2 {
        box_raw: head.box_raw.index_select(0, &idx_t)?,
        cls_raw: head.cls_raw.index_select(0, &idx_t)?,
        iou_raw,
        aux_box_raw,
        mode: head.mode,
        o2o,
        anchors: head.anchors.clone(),
        reg_max: head.reg_max,
        num_classes: head.num_classes,
    })
}
