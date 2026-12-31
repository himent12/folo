//! The loss on a folo-gpu device: [`folo_gpu::detect`]'s kernels (assigner, fused BCE, fused CIoU + DFL), and
//! their assignment downloaded in [`assign_batch`]'s form for tests and tools.
//!
//! [`assign_batch`]: super::assign_batch

use folo_core::{DType, Result, Tensor};

use super::{
    BatchAssignment, BoxLossKind, ClsLossKind, ImageTargets, LossConfig, LossItems, LossOutput,
    TrainingAssignment, check_head, check_inputs, check_targets, device_loss_supported, nan_loss,
};
use crate::assign::{is_pseudo_ignore, pseudo_gt_weight};
use crate::boxes::Xyxy;
use crate::decode::Anchors;

struct GpuTargetTable<'a> {
    boxes: Vec<[f32; 4]>,
    labels: std::borrow::Cow<'a, [u32]>,
    weights: Option<Vec<f32>>,
    ignore_boxes: Vec<[f32; 4]>,
    ignore_labels: Vec<u32>,
}

fn gpu_targets(
    targets: &[ImageTargets],
    pseudo_weight_gamma: f32,
    pseudo_ignore_below: f32,
) -> Vec<GpuTargetTable<'_>> {
    let active_w = pseudo_weight_gamma > 0.0 && targets.iter().any(|t| t.weights.is_some());
    let active_ign = pseudo_ignore_below > 0.0 && targets.iter().any(|t| t.weights.is_some());
    targets
        .iter()
        .map(|t| {
            let split = active_ign
                && t.weights
                    .as_deref()
                    .is_some_and(|ws| ws.iter().any(|&s| is_pseudo_ignore(s, pseudo_ignore_below)));
            if split {
                let ws = t.weights.as_deref().expect("checked");
                let (mut boxes, mut labels, mut weights, mut ignore_boxes, mut ignore_labels) =
                    (Vec::new(), Vec::new(), active_w.then(Vec::new), Vec::new(), Vec::new());
                for ((b, &l), &s) in t.boxes.iter().zip(&t.labels).zip(ws) {
                    let arr = [b.x1, b.y1, b.x2, b.y2];
                    if is_pseudo_ignore(s, pseudo_ignore_below) {
                        ignore_boxes.push(arr);
                        ignore_labels.push(l);
                    } else {
                        boxes.push(arr);
                        labels.push(l);
                        if let Some(w_out) = weights.as_mut() {
                            w_out.push(pseudo_gt_weight(s, pseudo_weight_gamma));
                        }
                    }
                }
                GpuTargetTable {
                    boxes,
                    labels: std::borrow::Cow::Owned(labels),
                    weights,
                    ignore_boxes,
                    ignore_labels,
                }
            } else {
                let boxes = t.boxes.iter().map(|b| [b.x1, b.y1, b.x2, b.y2]).collect();
                let weights = active_w
                    .then(|| {
                        t.weights
                            .as_ref()
                            .map(|ws| ws.iter().map(|&s| pseudo_gt_weight(s, pseudo_weight_gamma)).collect())
                    })
                    .flatten();
                GpuTargetTable {
                    boxes,
                    labels: std::borrow::Cow::Borrowed(&t.labels),
                    weights,
                    ignore_boxes: Vec::new(),
                    ignore_labels: Vec::new(),
                }
            }
        })
        .collect()
}
fn image_gts<'a>(tables: &'a [GpuTargetTable<'a>]) -> Vec<folo_gpu::detect::ImageGt<'a>> {
    tables
        .iter()
        .map(|t| folo_gpu::detect::ImageGt {
            boxes: &t.boxes,
            labels: &t.labels,
            weights: t.weights.as_deref(),
            ignore_boxes: &t.ignore_boxes,
            ignore_labels: &t.ignore_labels,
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
    class_weights: Option<&Tensor>,
) -> Result<(LossOutput, Option<TrainingAssignment>)> {
    let (out, asg) = encode_detection_loss_device(box_raw, cls_raw, anchors, targets, cfg, class_weights)?;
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
        Some(TrainingAssignment::Device { assignment: asg, stats: out.stats }),
    ))
}

/// Head outputs in the dtype their detection loss reads. The folo-gpu kernels load `F16` logits and round each
/// gradient once, as casting to `F32` and back does, so the casts and `F32` copies are skipped. Two cases
/// still cast: the host terms, and tensors with another gradient consumer (`shared`), whose gradients must be
/// summed in `F32` before they are rounded.
pub(crate) fn loss_head_inputs(
    box_raw: &Tensor,
    cls_raw: &Tensor,
    cfg: &LossConfig,
    shared: bool,
) -> Result<(Tensor, Tensor)> {
    if !shared && device_loss_supported(box_raw, cfg) {
        return Ok((box_raw.clone(), cls_raw.clone()));
    }
    Ok((box_raw.to_dtype(DType::F32)?, cls_raw.to_dtype(DType::F32)?))
}

/// Encodes the GPU detection loss kernels without reading `stats` back to the host. `box_raw` and `cls_raw` may be
/// `F32` or `F16`. `class_weights` is [`super::RunTerms::class_weights`].
pub(crate) fn encode_detection_loss_device(
    box_raw: &Tensor,
    cls_raw: &Tensor,
    anchors: &Anchors,
    targets: &[ImageTargets],
    cfg: &LossConfig,
    class_weights: Option<&Tensor>,
) -> Result<(folo_gpu::detect::DeviceLoss, folo_gpu::detect::Assignment)> {
    let (b, nc, _) = check_head(box_raw, cls_raw, anchors, cfg)?;
    check_targets(targets, b, nc)?;
    with_device_targets(anchors, targets, cfg.pseudo_weight_gamma, cfg.pseudo_ignore_below, |anchors, gts| {
        let settings = device_loss_settings(cfg);
        folo_gpu::detect::detection_loss_weighted(box_raw, cls_raw, anchors, gts, &settings, class_weights)
    })
}

/// Borrow the anchors and packed targets for a dispatch, sharing the same buffers across heads.
pub fn with_device_targets<R>(
    anchors: &Anchors,
    targets: &[ImageTargets],
    pseudo_weight_gamma: f32,
    pseudo_ignore_below: f32,
    dispatch: impl FnOnce(&folo_gpu::detect::AnchorTable<'_>, &[folo_gpu::detect::ImageGt<'_>]) -> R,
) -> R {
    let tables = gpu_targets(targets, pseudo_weight_gamma, pseudo_ignore_below);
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
    pseudo_ignore_below: f32,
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
    let active_idx: Option<Vec<Vec<usize>>> =
        (pseudo_ignore_below > 0.0 && targets.iter().any(|t| t.weights.is_some())).then(|| {
            targets
                .iter()
                .map(|t| match t.weights.as_deref() {
                    Some(ws) => ws
                        .iter()
                        .enumerate()
                        .filter_map(|(j, &w)| (!is_pseudo_ignore(w, pseudo_ignore_below)).then_some(j))
                        .collect(),
                    None => (0..t.boxes.len()).collect(),
                })
                .collect()
        });
    let mut fg: Vec<(u32, u32, u32, f32, Xyxy)> = (0..batch * g * k)
        .filter(|&s| slots[2 * s + 1] == 1)
        .map(|s| {
            let (i, gi) = (s / (g * k), (s / k) % g);
            let orig = active_idx.as_ref().map_or(gi, |idx| idx[i][gi]);
            (
                i as u32,
                picks[3 * s],
                targets[i].labels[orig],
                f32::from_bits(slots[2 * s]),
                targets[i].boxes[orig],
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
        ignore_cls: Vec::new(),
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
    pseudo_ignore_below: f32,
) -> Result<BatchAssignment> {
    let want_ignore = pseudo_ignore_below > 0.0 && targets.iter().any(|t| t.weights.is_some());
    let (picks, slots, dense) = if let Some(ctx) = folo_gpu::context_for(asg.picks.device()) {
        if want_ignore {
            let mut dl = folo_gpu::download_many(&ctx, &[&asg.picks, &asg.slots, &asg.dense])?;
            let dense = dl.pop().expect("dense").to_vec::<u32>()?;
            let slots = dl.pop().expect("slots").to_vec::<u32>()?;
            (dl.pop().expect("picks").to_vec::<u32>()?, slots, Some(dense))
        } else {
            let mut dl = folo_gpu::download_many(&ctx, &[&asg.picks, &asg.slots])?;
            let slots = dl.pop().expect("slots").to_vec::<u32>()?;
            (dl.pop().expect("picks").to_vec::<u32>()?, slots, None)
        }
    } else {
        (
            asg.picks.to_vec::<u32>()?,
            asg.slots.to_vec::<u32>()?,
            want_ignore.then(|| asg.dense.to_vec::<u32>()).transpose()?,
        )
    };
    let mut out = assignment_from_device_slices(
        batch,
        num_anchors,
        num_classes,
        targets,
        pseudo_ignore_below,
        asg.desc.g,
        asg.desc.k,
        &picks,
        &slots,
    );
    if let Some(dense) = dense {
        let ba = batch * num_anchors;
        for i in 0..batch {
            let img_base = i * num_classes;
            let cell_base = i * num_anchors;
            for a in 0..num_anchors {
                let cell = cell_base + a;
                let code = dense[cell];
                if code == u32::MAX {
                    for c in 0..num_classes {
                        out.ignore_cls.push((img_base + c) * num_anchors + a);
                    }
                } else if code > 0 && f32::from_bits(dense[ba + cell]) < 0.0 {
                    out.ignore_cls.push((img_base + (code - 1) as usize) * num_anchors + a);
                }
            }
        }
        out.ignore_cls.sort_unstable();
    }
    Ok(out)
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
    let asg = with_device_targets(
        anchors,
        targets,
        cfg.pseudo_weight_gamma,
        cfg.pseudo_ignore_below,
        |anc, gts| folo_gpu::detect::assign(box_raw, cls_raw, anc, gts, cfg.reg_max, &gpu_tal(cfg)),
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
    unpack_device_assignment(&asg, b, n_a, nc, targets, cfg.pseudo_ignore_below)
}
