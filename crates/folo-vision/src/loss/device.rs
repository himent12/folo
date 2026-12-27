//! The loss on a folo-gpu device: [`folo_gpu::detect`]'s kernels (assigner, fused BCE, fused CIoU + DFL), and
//! their assignment downloaded in [`assign_batch`]'s form for tests and tools.
//!
//! [`assign_batch`]: super::assign_batch

use folo_core::{Result, Tensor};

use super::{
    BatchAssignment, BoxLossKind, ClsLossKind, ImageTargets, LossConfig, LossItems, LossOutput, check_inputs,
    check_targets, nan_loss,
};
use crate::assign::pseudo_gt_weight;
use crate::boxes::Xyxy;
use crate::decode::Anchors;

type GpuTargetTable<'a> = (Vec<[f32; 4]>, &'a [u32], Option<Vec<f32>>);

fn gpu_targets(targets: &[ImageTargets], pseudo_weight_gamma: f32) -> Vec<GpuTargetTable<'_>> {
    let active = pseudo_weight_gamma > 0.0 && targets.iter().any(|t| t.weights.is_some());
    targets
        .iter()
        .map(|t| {
            let boxes = t.boxes.iter().map(|b| [b.x1, b.y1, b.x2, b.y2]).collect();
            let weights = active.then(|| {
                t.weights
                    .as_ref()
                    .map(|ws| ws.iter().map(|&s| pseudo_gt_weight(s, pseudo_weight_gamma)).collect())
            });
            (boxes, &t.labels[..], weights.flatten())
        })
        .collect()
}
fn image_gts<'a>(tables: &'a [GpuTargetTable<'a>]) -> Vec<folo_gpu::detect::ImageGt<'a>> {
    tables
        .iter()
        .map(|(boxes, labels, weights)| folo_gpu::detect::ImageGt {
            boxes,
            labels,
            weights: weights.as_deref(),
        })
        .collect()
}
fn anchor_table(anchors: &Anchors) -> folo_gpu::detect::AnchorTable<'_> {
    folo_gpu::detect::AnchorTable { points: &anchors.points, strides: &anchors.strides }
}
fn gpu_tal(cfg: &LossConfig) -> folo_gpu::detect::TalSettings {
    let t = &cfg.tal;
    folo_gpu::detect::TalSettings {
        topk: t.topk,
        topk2: t.topk2,
        alpha: t.alpha,
        beta: t.beta,
        eps: t.eps,
        min_box_size: t.min_box_size,
        eps_free: t.eps_free,
        nwd_weight: t.nwd_weight,
        stal_min_px: t.stal_min_px,
    }
}

pub(super) fn detection_loss_device_with_assignment(
    box_raw: &Tensor,
    cls_raw: &Tensor,
    anchors: &Anchors,
    targets: &[ImageTargets],
    cfg: &LossConfig,
) -> Result<(LossOutput, Option<folo_gpu::detect::Assignment>)> {
    let (out, asg) = encode_detection_loss_device(box_raw, cls_raw, anchors, targets, cfg)?;
    let (total_value, items, num_fg, target_score_sum, ok) =
        decode_device_loss_values(&out.stats.to_vec::<f32>()?);
    if !ok {
        return Ok((nan_loss(cls_raw.device())?, None));
    }
    Ok((
        LossOutput {
            total: out.total,
            total_value,
            items,
            num_fg,
            target_score_sum,
            mean_iou_loss: None,
            mean_iou_loss_o2o: None,
        },
        Some(asg),
    ))
}

/// Encodes the GPU detection loss kernels without reading `stats` back to the host.
pub(crate) fn encode_detection_loss_device(
    box_raw: &Tensor,
    cls_raw: &Tensor,
    anchors: &Anchors,
    targets: &[ImageTargets],
    cfg: &LossConfig,
) -> Result<(folo_gpu::detect::DeviceLoss, folo_gpu::detect::Assignment)> {
    let (b, nc, _) = check_inputs(box_raw, cls_raw, anchors, cfg)?;
    check_targets(targets, b, nc)?;
    with_device_targets(anchors, targets, cfg.pseudo_weight_gamma, |anchors, gts| {
        folo_gpu::detect::detection_loss_with_assignment(
            box_raw,
            cls_raw,
            anchors,
            gts,
            &device_loss_settings(cfg),
        )
    })
}

/// Borrow the anchors and packed targets for a dispatch, sharing the same buffers across heads.
pub fn with_device_targets<R>(
    anchors: &Anchors,
    targets: &[ImageTargets],
    pseudo_weight_gamma: f32,
    dispatch: impl FnOnce(&folo_gpu::detect::AnchorTable<'_>, &[folo_gpu::detect::ImageGt<'_>]) -> R,
) -> R {
    let tables = gpu_targets(targets, pseudo_weight_gamma);
    dispatch(&anchor_table(anchors), &image_gts(&tables))
}

/// Convert a loss configuration already checked by [`super::device_loss_supported`].
pub fn device_loss_settings(cfg: &LossConfig) -> folo_gpu::detect::LossSettings {
    folo_gpu::detect::LossSettings {
        reg_max: cfg.reg_max,
        gains: [cfg.box_gain, cfg.cls_gain, cfg.dfl_gain],
        tal: gpu_tal(cfg),
        mal_gamma: cfg.mal_gamma,
        cls_loss: match cfg.cls_loss {
            ClsLossKind::Bce => folo_gpu::detect::ClsLossKind::Bce,
            ClsLossKind::Vfl => folo_gpu::detect::ClsLossKind::Vfl,
            ClsLossKind::Qfl => folo_gpu::detect::ClsLossKind::Qfl,
        },
        vfl_alpha: cfg.vfl_alpha,
        vfl_gamma: cfg.vfl_gamma,
        qfl_beta: cfg.qfl_beta,
        nwd_weight: cfg.nwd_weight,
        box_loss: match cfg.box_loss {
            BoxLossKind::Ciou => folo_gpu::detect::BoxLossKind::Ciou,
            BoxLossKind::Rpiou => folo_gpu::detect::BoxLossKind::Rpiou,
            BoxLossKind::Saeiou => folo_gpu::detect::BoxLossKind::Saeiou,
            other => unreachable!("device_loss_supported excludes {other:?}"),
        },
        rpiou_beta: cfg.rpiou_beta,
        rpiou_kappa: cfg.rpiou_kappa,
        rpiou_delta: cfg.rpiou_delta,
        dfl_ot_weight: cfg.dfl_ot_weight,
        dfl_crps_weight: cfg.dfl_crps_weight,
    }
}

/// Unpack `DeviceLoss::stats` into `(total_value, items, num_fg, target_score_sum, inputs_finite)`.
pub(crate) fn decode_device_loss_values(st: &[f32]) -> (f32, LossItems, usize, f32, bool) {
    if st[6] != 0.0 {
        let nan = f32::NAN;
        return (nan, LossItems { box_: nan, cls: nan, dfl: nan }, 0, 0.0, false);
    }
    (st[0], LossItems { box_: st[1], cls: st[2], dfl: st[3] }, st[4] as usize, st[5], true)
}

/// Unpack pre-downloaded GPU assignment buffers (`picks`, `slots`) into a host [`BatchAssignment`].
/// The sizes and slices must come from the same assignment and matching image targets.
#[allow(clippy::too_many_arguments)]
pub fn assignment_from_device_slices(
    batch: usize,
    num_anchors: usize,
    num_classes: usize,
    targets: &[ImageTargets],
    g: usize,
    k: usize,
    picks: &[u32],
    slots: &[u32],
) -> BatchAssignment {
    if g == 0 || k == 0 {
        return BatchAssignment {
            batch,
            num_anchors,
            num_classes,
            inputs_finite: true,
            ..BatchAssignment::default()
        };
    }
    let mut fg: Vec<(u32, u32, u32, f32, Xyxy)> = (0..batch * g * k)
        .filter(|&s| slots[2 * s + 1] == 1)
        .map(|s| {
            let (i, gi) = (s / (g * k), (s / k) % g);
            (
                i as u32,
                picks[3 * s],
                targets[i].labels[gi],
                f32::from_bits(slots[2 * s]),
                targets[i].boxes[gi],
            )
        })
        .collect();
    fg.sort_by_key(|e| (e.0, e.1));
    let n = fg.len();
    let mut out = BatchAssignment {
        batch,
        num_anchors,
        num_classes,
        inputs_finite: true,
        image: Vec::with_capacity(n),
        anchor: Vec::with_capacity(n),
        label: Vec::with_capacity(n),
        score: Vec::with_capacity(n),
        target: Vec::with_capacity(n),
    };
    for (i, a, l, t, bx) in fg {
        out.image.push(i);
        out.anchor.push(a);
        out.label.push(l);
        out.score.push(t);
        out.target.push(bx);
    }
    out
}

pub(super) fn unpack_device_assignment(
    asg: &folo_gpu::detect::Assignment,
    batch: usize,
    num_anchors: usize,
    num_classes: usize,
    targets: &[ImageTargets],
) -> Result<BatchAssignment> {
    let (picks, slots) = if let Some(ctx) = folo_gpu::context_for(asg.picks.device()) {
        let mut dl = folo_gpu::download_many(&ctx, &[&asg.picks, &asg.slots])?;
        let slots = dl.pop().expect("slots").to_vec::<u32>()?;
        (dl.pop().expect("picks").to_vec::<u32>()?, slots)
    } else {
        (asg.picks.to_vec::<u32>()?, asg.slots.to_vec::<u32>()?)
    };
    Ok(assignment_from_device_slices(
        batch,
        num_anchors,
        num_classes,
        targets,
        asg.desc.g,
        asg.desc.k,
        &picks,
        &slots,
    ))
}

/// [`assign_batch`] on a folo-gpu device, downloaded into [`BatchAssignment`] form (for tests and tools).
///
/// [`assign_batch`]: super::assign_batch
pub fn assign_batch_device(
    box_raw: &Tensor,
    cls_raw: &Tensor,
    anchors: &Anchors,
    targets: &[ImageTargets],
    cfg: &LossConfig,
) -> Result<BatchAssignment> {
    let (b, nc, n_a) = check_inputs(box_raw, cls_raw, anchors, cfg)?;
    check_targets(targets, b, nc)?;
    let tables = gpu_targets(targets, cfg.pseudo_weight_gamma);
    let asg = folo_gpu::detect::assign(
        box_raw,
        cls_raw,
        &anchor_table(anchors),
        &image_gts(&tables),
        cfg.reg_max,
        &gpu_tal(cfg),
    )?;
    if !(box_raw.to_vec::<f32>()?.iter().all(|x| x.is_finite())
        && cls_raw.to_vec::<f32>()?.iter().all(|x| x.is_finite()))
    {
        return Ok(BatchAssignment {
            batch: b,
            num_anchors: n_a,
            num_classes: nc,
            inputs_finite: false,
            ..Default::default()
        });
    }
    unpack_device_assignment(&asg, b, n_a, nc, targets)
}
