//! Fused GPU & host detection + IoU quality loss computation for [`super::OmniObjective`].
//!
//! On GPU (`folo_gpu::detect::supported`), encodes `folo_gpu::detect::detection_loss_with_assignment`
//! across all active heads in a Joint step (`det`, `future_det`, `temporal_det`) with ZERO host
//! syncs, downloads all tiny `(stats, picks, slots)` buffers in ONE batched
//! [`folo_gpu::download_many`] transfer, and applies `iou_quality_loss` on-device — replacing
//! ~24+ mid-step GPU→CPU sync stalls and ~90+ unfused detection kernels with 1 single sync and
//! 3 fused GPU kernels.

use std::borrow::Cow;

use folo_core::{DType, Device, Tensor, with_autocast};
use folo_vision::boxes::Xyxy;
use folo_vision::loss::{
    BatchAssignment, BoxLossKind, ClsLossKind, ImageTargets, LossConfig, assign_batch, detection_loss_host,
    device_loss_supported, dual_loss, loss_with_assignment,
};
use folo_vision::model::HeadMode;
use folo_vision::model::v2::{HeadOutputV2, iou_quality_loss};

use super::loss_helpers::match_dtype;
use crate::error::{Result, ensure_omni};

fn to_gpu_loss_settings(cfg: &LossConfig) -> folo_gpu::detect::LossSettings {
    let t = &cfg.tal;
    folo_gpu::detect::LossSettings {
        reg_max: cfg.reg_max,
        gains: [cfg.box_gain, cfg.cls_gain, cfg.dfl_gain],
        tal: folo_gpu::detect::TalSettings {
            topk: t.topk,
            topk2: t.topk2,
            alpha: t.alpha,
            beta: t.beta,
            eps: t.eps,
            min_box_size: t.min_box_size,
            eps_free: t.eps_free,
            nwd_weight: t.nwd_weight,
            stal_min_px: t.stal_min_px,
        },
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

#[allow(clippy::too_many_arguments)]
fn assignment_from_slices(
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

/// Result of one head's detection + optional IoU quality loss computation.
pub(super) struct HeadDetLoss {
    /// Per-sample mean scalar `F32` loss tensor on the head's device.
    pub(super) tensor: Tensor,
    /// `false` when the assigner or fused GPU kernel already detected non-finite inputs/stats and
    /// returned a detached `NaN` scalar (so trainers skip `backward()` cleanly).
    pub(super) known_finite: bool,
}

/// Whether problem dimensions `(b, a, nc, g, k, reg_max)` satisfy every dispatch, 32-bit indexing,
/// and per-buffer GPU storage binding limit of `folo_gpu::kernels::detect` (`DetectDesc::validate`,
/// `topk_spec`, `bce_forward`, and per-allocation `meta` / `box_raw` / `cls_raw` / `terms` storage
/// buffer sizes) for a GPU context with `(max_workgroups_per_dim, max_workgroup_storage,
/// max_storage_buffer_binding_size)`.
#[allow(clippy::too_many_arguments)]
fn fused_detect_dims_supported(
    b: usize,
    a: usize,
    nc: usize,
    g: usize,
    k: usize,
    reg_max: usize,
    max_workgroups_per_dim: u32,
    max_workgroup_storage: u32,
    max_storage_buffer_binding_size: u64,
) -> bool {
    const BCE_CHUNK: usize = 1024;
    const MIN_STATS_BYTES: u64 = 48;
    if b == 0 || a == 0 || nc == 0 {
        return false;
    }
    if !(1..=folo_gpu::detect::MAX_TOPK).contains(&k)
        || !(2..=folo_gpu::detect::MAX_REG_MAX).contains(&reg_max)
    {
        return false;
    }
    if k.checked_add(1).and_then(|v| v.checked_mul(12)).is_none_or(|v| v > max_workgroup_storage as usize) {
        return false;
    }
    let max_dim = (max_workgroups_per_dim as usize).min(65_535);
    let Some(b_nc) = b.checked_mul(nc) else {
        return false;
    };
    let bce_chunks = a.div_ceil(BCE_CHUNK);
    if b > max_dim || g > max_dim || b_nc > max_dim || bce_chunks > max_dim {
        return false;
    }
    let Some(bg) = b.checked_mul(g) else {
        return false;
    };
    let Some(meta) = a
        .checked_mul(3)
        .and_then(|v| bg.checked_mul(5).and_then(|u| v.checked_add(u)))
        .and_then(|v| v.checked_add(b))
    else {
        return false;
    };
    let Some(box_words) =
        b.checked_mul(4).and_then(|v| v.checked_mul(reg_max)).and_then(|v| v.checked_mul(a))
    else {
        return false;
    };
    let Some(cls_words) = b_nc.checked_mul(a) else {
        return false;
    };
    let Some(term_words) = bg.checked_mul(k).and_then(|v| v.checked_mul(5)) else {
        return false;
    };
    // Every buffer allocated by `folo_gpu::detect::{assign_impl, detection_loss_with_assignment,
    // Saved::backward}` is bounded above by one of these 4 word counts (`meta`, `box_words` >=
    // `pd`/`own`/`dense`, `cls_words` >= `part`, `term_words` >= `picks`/`slots`) or 48 B (`stats`).
    let max_words = meta.max(box_words).max(cls_words).max(term_words);
    if max_words >= (u32::MAX as usize) / 4 {
        return false;
    }
    let Some(max_bytes) = u64::try_from(max_words).ok().and_then(|w| w.checked_mul(4)) else {
        return false;
    };
    max_bytes.max(MIN_STATS_BYTES) <= max_storage_buffer_binding_size
}

fn head_gpu_fused_supported(
    head: &HeadOutputV2,
    targets: &[ImageTargets],
    loss_cfg: &LossConfig,
    gpu_dev: Device,
    max_workgroups_per_dim: u32,
    max_workgroup_storage: u32,
    max_storage_buffer_binding_size: u64,
) -> bool {
    let eff_cfg = LossConfig { reg_max: head.reg_max, ..*loss_cfg };
    let primary_cfg =
        if head.mode == HeadMode::O2o && head.o2o.is_none() { eff_cfg.o2o_branch(true) } else { eff_cfg };
    if head.box_raw.device() != gpu_dev || head.cls_raw.device() != gpu_dev {
        return false;
    }
    if !device_loss_supported(&head.box_raw, &primary_cfg) {
        return false;
    }
    let (Ok((b, ch, a)), Ok((b2, nc, a2))) = (head.box_raw.dims3(), head.cls_raw.dims3()) else {
        return false;
    };
    let Some(exp_ch) = head.reg_max.checked_mul(4) else {
        return false;
    };
    if b != targets.len() || b2 != b || a2 != a || a != head.anchors.len() || ch != exp_ch {
        return false;
    }
    let g = targets.iter().map(|t| t.boxes.len()).max().unwrap_or(0);
    if loss_cfg.pseudo_weight_gamma > 0.0 && targets.iter().any(|t| t.weights.is_some()) {
        let extra_meta = a
            .checked_mul(3)
            .and_then(|v| b.checked_mul(g).and_then(|bg| bg.checked_mul(6)).and_then(|u| v.checked_add(u)))
            .and_then(|v| v.checked_add(b));
        if extra_meta
            .is_none_or(|m| m >= (u32::MAX as usize) / 4 || (m as u64) * 4 > max_storage_buffer_binding_size)
        {
            return false;
        }
    }
    if !fused_detect_dims_supported(
        b,
        a,
        nc,
        g,
        primary_cfg.tal.topk,
        head.reg_max,
        max_workgroups_per_dim,
        max_workgroup_storage,
        max_storage_buffer_binding_size,
    ) {
        return false;
    }
    if let Some((o2o_box, o2o_cls)) = &head.o2o {
        let o2o_cfg = eff_cfg.o2o_branch(true);
        if o2o_box.device() != gpu_dev
            || o2o_cls.device() != gpu_dev
            || !device_loss_supported(o2o_box, &o2o_cfg)
        {
            return false;
        }
        let (Ok((ob, och, oa)), Ok((ob2, onc, oa2))) = (o2o_box.dims3(), o2o_cls.dims3()) else {
            return false;
        };
        if ob != b || ob2 != b || oa != a || oa2 != a || och != exp_ch {
            return false;
        }
        if !fused_detect_dims_supported(
            ob,
            oa,
            onc,
            g,
            o2o_cfg.tal.topk,
            head.reg_max,
            max_workgroups_per_dim,
            max_workgroup_storage,
            max_storage_buffer_binding_size,
        ) {
            return false;
        }
    }
    true
}

/// Expand ground-truth boxes symmetrically by `dfl_margin` pixels (intentionally unclipped at
/// canvas borders, matching `folo-vision`) when `dfl_margin > 0`, borrowing `targets` with zero
/// allocations when `dfl_margin == 0`.
fn expand_targets_for_dfl_margin<'a>(
    targets: &'a [ImageTargets],
    dfl_margin: u32,
) -> Cow<'a, [ImageTargets]> {
    if dfl_margin == 0 {
        return Cow::Borrowed(targets);
    }
    let m = dfl_margin as f32;
    let expanded = targets
        .iter()
        .map(|t| ImageTargets {
            boxes: t.boxes.iter().map(|b| Xyxy::new(b.x1 - m, b.y1 - m, b.x2 + m, b.y2 + m)).collect(),
            labels: t.labels.clone(),
            weights: t.weights.clone(),
        })
        .collect();
    Cow::Owned(expanded)
}

/// One pending GPU fused detection head encoded without host syncs.
struct PendingGpuHead<'a> {
    slot: usize,
    head: &'a HeadOutputV2,
    targets: Cow<'a, [ImageTargets]>,
    box_f32: Tensor,
    iou_raw_f32: Option<Tensor>,
    o2m_loss: folo_gpu::detect::DeviceLoss,
    o2m_asg: Option<folo_gpu::detect::Assignment>,
    o2o_loss: Option<folo_gpu::detect::DeviceLoss>,
}

/// Compute per-sample mean F32 detection loss (`(o2m_or_dual + iou_quality) / B`) for a batch of
/// heads in a single batched GPU sync (for every head within fused GPU detection kernel limits)
/// while falling back cleanly per-head to [`compute_head_detection_loss_host`] otherwise.
pub(super) fn compute_heads_detection_losses_batched(
    heads: &[(&HeadOutputV2, &[ImageTargets])],
    loss_cfg: &LossConfig,
    iou_loss_weight: f32,
    o2m_w: f32,
) -> Result<Vec<HeadDetLoss>> {
    if heads.is_empty() {
        return Ok(Vec::new());
    }
    for (i, (_, targets)) in heads.iter().enumerate() {
        ensure_omni!(!targets.is_empty(), "det_loss: empty targets for head {i}");
        for (im, t) in targets.iter().enumerate() {
            if let Some(ws) = &t.weights {
                ensure_omni!(ws.len() == t.boxes.len(), "det_loss: h{i}[{im}] weights/boxes len mismatch");
                ensure_omni!(ws.iter().all(|w| w.is_finite()), "det_loss: h{i}[{im}] non-finite weight");
            }
        }
    }

    let gpu_ctx = heads
        .iter()
        .find_map(|(h, _)| folo_gpu::context_for(h.box_raw.device()).map(|c| (h.box_raw.device(), c)));
    let Some((gpu_dev, ctx)) = gpu_ctx else {
        return heads
            .iter()
            .map(|&(head, targets)| {
                compute_head_detection_loss_host(head, targets, loss_cfg, iou_loss_weight, o2m_w)
            })
            .collect();
    };

    let caps = ctx.caps();
    let max_storage_bytes = caps.max_buffer_size.min(caps.max_storage_buffer_binding_size);
    let mut results: Vec<Option<HeadDetLoss>> = (0..heads.len()).map(|_| None).collect();
    let mut gpu_slots = Vec::with_capacity(heads.len());
    for (slot, &(head, targets)) in heads.iter().enumerate() {
        if head_gpu_fused_supported(
            head,
            targets,
            loss_cfg,
            gpu_dev,
            caps.max_workgroups_per_dim,
            caps.max_workgroup_storage,
            max_storage_bytes,
        ) {
            gpu_slots.push(slot);
        } else {
            results[slot] =
                Some(compute_head_detection_loss_host(head, targets, loss_cfg, iou_loss_weight, o2m_w)?);
        }
    }

    if !gpu_slots.is_empty() {
        with_autocast(false, || -> Result<()> {
            let mut pending: Vec<PendingGpuHead<'_>> = Vec::with_capacity(gpu_slots.len());

            // Phase 1: Encode ALL supported GPU heads with fused GPU kernels (ZERO host syncs!).
            for slot in gpu_slots {
                let (head, raw_targets) = heads[slot];
                let targets = expand_targets_for_dfl_margin(raw_targets, head.anchors.dfl_margin);
                let eff_cfg = LossConfig { reg_max: head.reg_max, ..*loss_cfg };
                let primary_cfg = if head.mode == HeadMode::O2o && head.o2o.is_none() {
                    eff_cfg.o2o_branch(true)
                } else {
                    eff_cfg
                };
                let box_f32 = match_dtype(&head.box_raw, DType::F32)?;
                let cls_f32 = match_dtype(&head.cls_raw, DType::F32)?;
                let want_iou = head.iou_raw.is_some() && iou_loss_weight > 0.0;

                let (o2m_loss, o2m_asg, o2o_loss) = {
                    let use_w =
                        primary_cfg.pseudo_weight_gamma > 0.0 && targets.iter().any(|t| t.weights.is_some());
                    type GpuGtRow<'a> = (Vec<[f32; 4]>, &'a [u32], Option<Vec<f32>>);
                    let tables: Vec<GpuGtRow<'_>> = targets
                        .iter()
                        .map(|t| {
                            let ws = use_w.then(|| {
                                t.weights.as_ref().map(|ws| {
                                    ws.iter()
                                        .map(|&s| {
                                            folo_vision::assign::pseudo_gt_weight(
                                                s,
                                                primary_cfg.pseudo_weight_gamma,
                                            )
                                        })
                                        .collect()
                                })
                            });
                            (
                                t.boxes.iter().map(|b| [b.x1, b.y1, b.x2, b.y2]).collect(),
                                &t.labels[..],
                                ws.flatten(),
                            )
                        })
                        .collect();
                    let gts: Vec<folo_gpu::detect::ImageGt<'_>> = tables
                        .iter()
                        .map(|(boxes, labels, weights)| folo_gpu::detect::ImageGt {
                            boxes,
                            labels,
                            weights: weights.as_deref(),
                        })
                        .collect();
                    let anchor_table = folo_gpu::detect::AnchorTable {
                        points: &head.anchors.points,
                        strides: &head.anchors.strides,
                    };
                    let primary_settings = to_gpu_loss_settings(&primary_cfg);

                    let (o2m_loss, o2m_asg) = if want_iou {
                        let (l, a) = folo_gpu::detect::detection_loss_with_assignment(
                            &box_f32,
                            &cls_f32,
                            &anchor_table,
                            &gts,
                            &primary_settings,
                        )?;
                        (l, Some(a))
                    } else {
                        let l = folo_gpu::detect::detection_loss(
                            &box_f32,
                            &cls_f32,
                            &anchor_table,
                            &gts,
                            &primary_settings,
                        )?;
                        (l, None)
                    };

                    let o2o_loss = if let Some((o2o_box, o2o_cls)) = &head.o2o {
                        let o2o_settings = to_gpu_loss_settings(&eff_cfg.o2o_branch(true));
                        let o2o_box_f32 = match_dtype(o2o_box, DType::F32)?;
                        let o2o_cls_f32 = match_dtype(o2o_cls, DType::F32)?;
                        Some(folo_gpu::detect::detection_loss(
                            &o2o_box_f32,
                            &o2o_cls_f32,
                            &anchor_table,
                            &gts,
                            &o2o_settings,
                        )?)
                    } else {
                        None
                    };
                    (o2m_loss, o2m_asg, o2o_loss)
                };

                let iou_raw_f32 = if want_iou {
                    Some(match_dtype(head.iou_raw.as_ref().expect("checked"), DType::F32)?)
                } else {
                    None
                };

                pending.push(PendingGpuHead {
                    slot,
                    head,
                    targets,
                    box_f32,
                    iou_raw_f32,
                    o2m_loss,
                    o2m_asg,
                    o2o_loss,
                });
            }

            // Phase 2: Download ALL stats + (when want_iou && g > 0) picks & slots in ONE GPU sync!
            let mut probes: Vec<&Tensor> = Vec::with_capacity(pending.len() * 4);
            for p in &pending {
                probes.push(&p.o2m_loss.stats);
                if let Some(ref asg) = p.o2m_asg
                    && asg.desc.g > 0
                {
                    probes.push(&asg.picks);
                    probes.push(&asg.slots);
                }
                if let Some(ref o2o) = p.o2o_loss {
                    probes.push(&o2o.stats);
                }
            }
            let mut dls = folo_gpu::download_many(&ctx, &probes)?.into_iter();

            // Phase 3: Finalize each head's scalar loss tensor (combining O2M + O2O + IoU quality).
            for p in pending {
                let b = p.targets.len();
                let o2m_stats = dls.next().expect("o2m stats").to_vec::<f32>()?;
                let asg_vecs = if let Some(ref asg) = p.o2m_asg
                    && asg.desc.g > 0
                {
                    let picks = dls.next().expect("picks").to_vec::<u32>()?;
                    let slots = dls.next().expect("slots").to_vec::<u32>()?;
                    Some((asg.desc.g, asg.desc.k, picks, slots))
                } else {
                    None
                };
                let o2o_stats = if p.o2o_loss.is_some() {
                    Some(dls.next().expect("o2o stats").to_vec::<f32>()?)
                } else {
                    None
                };

                let stats_ok = |st: &[f32]| st[6] == 0.0 && st[..4].iter().all(|v| v.is_finite());
                if !stats_ok(&o2m_stats) {
                    results[p.slot] = Some(HeadDetLoss {
                        tensor: Tensor::scalar(f32::NAN).to_device(gpu_dev)?,
                        known_finite: false,
                    });
                    continue;
                }

                let mut total = if let Some(o2o) = p.o2o_loss {
                    if !stats_ok(&o2o_stats.expect("o2o stats")) {
                        results[p.slot] = Some(HeadDetLoss {
                            tensor: Tensor::scalar(f32::NAN).to_device(gpu_dev)?,
                            known_finite: false,
                        });
                        continue;
                    }
                    p.o2m_loss.total.mul_scalar(o2m_w)?.add(&o2o.total.mul_scalar(1.0 - o2m_w)?)?
                } else {
                    p.o2m_loss.total
                };

                if let Some(iou_raw_f32) = p.iou_raw_f32 {
                    let host_asg = match asg_vecs {
                        Some((g, k, picks, slots)) => assignment_from_slices(
                            b,
                            p.head.anchors.len(),
                            p.head.num_classes,
                            p.targets.as_ref(),
                            g,
                            k,
                            &picks,
                            &slots,
                        ),
                        None => BatchAssignment {
                            batch: b,
                            num_anchors: p.head.anchors.len(),
                            num_classes: p.head.num_classes,
                            inputs_finite: true,
                            ..BatchAssignment::default()
                        },
                    };
                    let iou_l = iou_quality_loss(
                        &iou_raw_f32,
                        &p.box_f32,
                        &p.head.anchors,
                        &host_asg,
                        p.head.reg_max,
                        iou_loss_weight,
                    )?;
                    total = total.add(&iou_l)?;
                }

                let tensor = if b > 1 { total.mul_scalar(1.0 / (b as f32))? } else { total };
                results[p.slot] = Some(HeadDetLoss { tensor, known_finite: true });
            }
            Ok(())
        })?;
    }

    Ok(results.into_iter().map(|r| r.expect("every head populated")).collect())
}

/// Compute the current-image detection loss, including any location supervision.
pub(super) fn compute_head_detection_loss(
    head: &HeadOutputV2,
    targets: &[ImageTargets],
    cfg: &super::OmniObjectiveConfig,
    o2m_w: f32,
) -> Result<HeadDetLoss> {
    let mut res = compute_heads_detection_losses_batched(
        &[(head, targets)],
        &cfg.loss_cfg,
        cfg.iou_loss_weight,
        o2m_w,
    )?;
    let mut loss = res.pop().expect("single head result");
    super::subcell::add(&mut loss, head, targets, cfg.subcell_weight)?;
    Ok(loss)
}

fn compute_head_detection_loss_host(
    head: &HeadOutputV2,
    targets: &[ImageTargets],
    loss_cfg: &LossConfig,
    iou_loss_weight: f32,
    o2m_w: f32,
) -> Result<HeadDetLoss> {
    let b = targets.len();
    ensure_omni!(b > 0, "compute_head_detection_loss: empty batch");
    let exp_targets = expand_targets_for_dfl_margin(targets, head.anchors.dfl_margin);
    let targets = exp_targets.as_ref();
    let eff_cfg = LossConfig { reg_max: head.reg_max, ..*loss_cfg };
    let primary_cfg =
        if head.mode == HeadMode::O2o && head.o2o.is_none() { eff_cfg.o2o_branch(true) } else { eff_cfg };
    with_autocast(false, || -> Result<HeadDetLoss> {
        let box_f32 = match_dtype(&head.box_raw, DType::F32)?;
        let cls_f32 = match_dtype(&head.cls_raw, DType::F32)?;
        let want_iou = head.iou_raw.is_some() && iou_loss_weight > 0.0;

        let (o2m, iou_t) = if want_iou {
            let asg = assign_batch(&box_f32, &cls_f32, &head.anchors, targets, &primary_cfg)?;
            if !asg.inputs_finite {
                return Ok(HeadDetLoss {
                    tensor: Tensor::scalar(f32::NAN).to_device(cls_f32.device())?,
                    known_finite: false,
                });
            }
            let o2m = loss_with_assignment(&box_f32, &cls_f32, &head.anchors, &asg, &primary_cfg)?;
            let iou_raw_f32 = match_dtype(head.iou_raw.as_ref().expect("checked"), DType::F32)?;
            let iou_l =
                iou_quality_loss(&iou_raw_f32, &box_f32, &head.anchors, &asg, head.reg_max, iou_loss_weight)?;
            (o2m, Some(iou_l))
        } else {
            let o2m = detection_loss_host(&box_f32, &cls_f32, &head.anchors, targets, &primary_cfg)?;
            (o2m, None)
        };

        if !o2m.is_finite() {
            return Ok(HeadDetLoss { tensor: o2m.total, known_finite: false });
        }

        let mut total = if let Some((o2o_box, o2o_cls)) = &head.o2o {
            let o2o_cfg = eff_cfg.o2o_branch(true);
            let o2o_box_f32 = match_dtype(o2o_box, DType::F32)?;
            let o2o_cls_f32 = match_dtype(o2o_cls, DType::F32)?;
            let o2o = detection_loss_host(&o2o_box_f32, &o2o_cls_f32, &head.anchors, targets, &o2o_cfg)?;
            if !o2o.is_finite() {
                return Ok(HeadDetLoss { tensor: o2o.total, known_finite: false });
            }
            dual_loss(&o2m, &o2o, o2m_w)?.total
        } else {
            o2m.total
        };

        if let Some(iou_l) = iou_t {
            total = total.add(&iou_l)?;
        }

        let tensor = if b > 1 { total.mul_scalar(1.0 / (b as f32))? } else { total };
        Ok(HeadDetLoss { tensor, known_finite: true })
    })
}

#[cfg(test)]
mod tests {
    use folo_core::rng::Rng;
    use folo_core::{Device, Tensor};
    use folo_vision::boxes::Xyxy;
    use folo_vision::decode::make_anchors;
    use folo_vision::loss::{ImageTargets, LossConfig};
    use folo_vision::model::HeadMode;
    use folo_vision::model::v2::HeadOutputV2;

    use super::{
        compute_head_detection_loss, compute_head_detection_loss_host,
        compute_heads_detection_losses_batched, fused_detect_dims_supported, head_gpu_fused_supported,
    };
    use crate::objective::OmniObjectiveConfig;

    #[test]
    fn dfl_margin_gpu_fused_vs_host_parity_subcell_unexpanded_and_stal_fallback() {
        let mut rng = Rng::seed(721);
        let (b, reg_max, nc) = (2usize, 4usize, 3usize);
        let mut anchors = make_anchors(32, 32, &[8, 16, 32], 0.5);
        anchors.dfl_margin = 4;
        let num_anchors = anchors.len();
        // Sub-8px targets (including near border) so unexpanded boxes qualify for `subcell` while
        // `dfl_margin = 4` expanded boxes (11x11 >= 8) would NOT if targets were wrongly mutated.
        let targets = vec![
            ImageTargets { boxes: vec![Xyxy::new(1.0, 1.0, 4.0, 4.0)], labels: vec![0], weights: None },
            ImageTargets { boxes: vec![Xyxy::new(11.0, 11.0, 14.0, 14.0)], labels: vec![2], weights: None },
        ];
        let box_c = Tensor::randn([b, 4 * reg_max, num_anchors], 0.0, 0.5, &mut rng);
        let cls_c = Tensor::randn([b, nc, num_anchors], -1.0, 0.5, &mut rng);
        let iou_c = Tensor::randn([b, 1, num_anchors], 0.0, 0.4, &mut rng);
        let o2o_box_c = Tensor::randn([b, 4 * reg_max, num_anchors], 0.0, 0.5, &mut rng);
        let o2o_cls_c = Tensor::randn([b, nc, num_anchors], -1.0, 0.5, &mut rng);

        let mk_head = |bx: Tensor, cl: Tensor, iou: Tensor, ob: Tensor, oc: Tensor| HeadOutputV2 {
            box_raw: bx,
            cls_raw: cl,
            iou_raw: Some(iou),
            aux_box_raw: Vec::new(),
            mode: HeadMode::O2m,
            o2o: Some((ob, oc)),
            anchors: anchors.clone(),
            reg_max,
            num_classes: nc,
        };
        let mut obj_cfg =
            OmniObjectiveConfig { iou_loss_weight: 0.25, subcell_weight: 0.0, ..Default::default() };
        obj_cfg.loss_cfg.reg_max = reg_max;

        let h_cpu = mk_head(
            box_c.detach().requires_grad_(),
            cls_c.detach().requires_grad_(),
            iou_c.detach().requires_grad_(),
            o2o_box_c.detach().requires_grad_(),
            o2o_cls_c.detach().requires_grad_(),
        );
        let base_cpu = compute_head_detection_loss(&h_cpu, &targets, &obj_cfg, 0.5).unwrap();
        assert!(base_cpu.known_finite);
        let base_val = base_cpu.tensor.item::<f32>().unwrap();
        assert!(base_val.is_finite() && base_val > 0.0);

        // Enabling `subcell_weight = 0.25` with `dfl_margin = 4` MUST still add positive location loss
        // because `subcell::add` sees the caller's unexpanded 3x3 (< 8px) boxes.
        obj_cfg.subcell_weight = 0.25;
        let sub_cpu = compute_head_detection_loss(&h_cpu, &targets, &obj_cfg, 0.5).unwrap();
        assert!(sub_cpu.known_finite);
        let sub_val = sub_cpu.tensor.item::<f32>().unwrap();
        assert!(
            sub_val > base_val + 1e-4,
            "subcell_weight=0.25 must supervise unexpanded <8px boxes even when dfl_margin=4 (base={base_val}, sub={sub_val})"
        );
        let sub_grads = sub_cpu.tensor.backward().unwrap();
        for t in [&h_cpu.box_raw, &h_cpu.cls_raw, h_cpu.iou_raw.as_ref().unwrap()] {
            let g = sub_grads.get(t).unwrap().to_vec::<f32>().unwrap();
            assert!(g.iter().all(|v| v.is_finite()) && g.iter().any(|v| v.abs() > 1e-7));
        }

        // GPU fused vs GPU host-fallback parity with `dfl_margin = 4`, `iou_head`, `o2o_head`, `subcell`.
        let Ok(ctx) = folo_gpu::GpuContext::shared() else { return };
        if ctx.summary().device_type == "Cpu" && std::env::var("FOLO_GPU_TEST_SOFTWARE").is_err() {
            return;
        }
        let Ok(gpu_dev) = folo_gpu::init() else { return };
        let to_gpu_req = |t: &Tensor| t.detach().to_device(gpu_dev).unwrap().requires_grad_();
        let h_gpu_fused = mk_head(
            to_gpu_req(&box_c),
            to_gpu_req(&cls_c),
            to_gpu_req(&iou_c),
            to_gpu_req(&o2o_box_c),
            to_gpu_req(&o2o_cls_c),
        );
        let h_gpu_host = mk_head(
            to_gpu_req(&box_c),
            to_gpu_req(&cls_c),
            to_gpu_req(&iou_c),
            to_gpu_req(&o2o_box_c),
            to_gpu_req(&o2o_cls_c),
        );
        let caps = ctx.caps();
        let max_sb = caps.max_buffer_size.min(caps.max_storage_buffer_binding_size);
        assert!(head_gpu_fused_supported(
            &h_gpu_fused,
            &targets,
            &obj_cfg.loss_cfg,
            gpu_dev,
            caps.max_workgroups_per_dim,
            caps.max_workgroup_storage,
            max_sb,
        ));
        let g_fused = compute_head_detection_loss(&h_gpu_fused, &targets, &obj_cfg, 0.5).unwrap();
        let mut g_host = compute_head_detection_loss_host(
            &h_gpu_host,
            &targets,
            &obj_cfg.loss_cfg,
            obj_cfg.iou_loss_weight,
            0.5,
        )
        .unwrap();
        super::super::subcell::add(&mut g_host, &h_gpu_host, &targets, obj_cfg.subcell_weight).unwrap();
        assert!(g_fused.known_finite && g_host.known_finite);
        let fv = g_fused.tensor.to_device(Device::Cpu).unwrap().item::<f32>().unwrap();
        let hv = g_host.tensor.to_device(Device::Cpu).unwrap().item::<f32>().unwrap();
        assert!((fv - hv).abs() <= 1e-3 + 1e-4 * hv.abs(), "GPU fused {fv} vs GPU host {hv}");
        assert!((fv - sub_val).abs() <= 1e-3 + 1e-4 * sub_val.abs(), "GPU fused {fv} vs CPU {sub_val}");

        let fg = g_fused.tensor.backward().unwrap();
        let hg = g_host.tensor.backward().unwrap();
        for (name, ft, ht) in [
            ("box_raw", &h_gpu_fused.box_raw, &h_gpu_host.box_raw),
            ("cls_raw", &h_gpu_fused.cls_raw, &h_gpu_host.cls_raw),
            ("iou_raw", h_gpu_fused.iou_raw.as_ref().unwrap(), h_gpu_host.iou_raw.as_ref().unwrap()),
            ("o2o_box", &h_gpu_fused.o2o.as_ref().unwrap().0, &h_gpu_host.o2o.as_ref().unwrap().0),
            ("o2o_cls", &h_gpu_fused.o2o.as_ref().unwrap().1, &h_gpu_host.o2o.as_ref().unwrap().1),
        ] {
            let a = fg
                .get(ft)
                .unwrap_or_else(|| panic!("missing fused grad for {name}"))
                .to_device(Device::Cpu)
                .unwrap()
                .to_vec::<f32>()
                .unwrap();
            let b_v = hg
                .get(ht)
                .unwrap_or_else(|| panic!("missing host grad for {name}"))
                .to_device(Device::Cpu)
                .unwrap()
                .to_vec::<f32>()
                .unwrap();
            assert_eq!(a.len(), b_v.len(), "{name} grad len");
            for (i, (&x, &y)) in a.iter().zip(&b_v).enumerate() {
                assert!(
                    x.is_finite() && (x - y).abs() <= 2e-3 + 1e-3 * y.abs(),
                    "{name} grad[{i}]: fused {x} vs host {y}"
                );
            }
        }

        // `stal_min_px = 16.0` runs natively on GPU via fused GPU TAL + STAL.
        let mut stal_cfg = obj_cfg.loss_cfg;
        stal_cfg.tal.stal_min_px = 16.0;
        assert!(head_gpu_fused_supported(
            &h_gpu_fused,
            &targets,
            &stal_cfg,
            gpu_dev,
            caps.max_workgroups_per_dim,
            caps.max_workgroup_storage,
            max_sb,
        ));
        let h_stal_c = mk_head(
            box_c.detach().requires_grad_(),
            cls_c.detach().requires_grad_(),
            iou_c.detach().requires_grad_(),
            o2o_box_c.detach().requires_grad_(),
            o2o_cls_c.detach().requires_grad_(),
        );
        let h_stal_g = mk_head(
            to_gpu_req(&box_c),
            to_gpu_req(&cls_c),
            to_gpu_req(&iou_c),
            to_gpu_req(&o2o_box_c),
            to_gpu_req(&o2o_cls_c),
        );
        let sc = compute_heads_detection_losses_batched(&[(&h_stal_c, &targets)], &stal_cfg, 0.25, 0.5)
            .unwrap()
            .pop()
            .unwrap();
        let sg = compute_heads_detection_losses_batched(&[(&h_stal_g, &targets)], &stal_cfg, 0.25, 0.5)
            .unwrap()
            .pop()
            .unwrap();
        assert!(sc.known_finite && sg.known_finite && sg.tensor.requires_grad());
        let scv = sc.tensor.item::<f32>().unwrap();
        let sgv = sg.tensor.to_device(Device::Cpu).unwrap().item::<f32>().unwrap();
        assert!((scv - sgv).abs() <= 1e-3 + 1e-4 * scv.abs(), "STAL CPU {scv} vs GPU fused {sgv}");
        let sg_grads = sg.tensor.backward().unwrap();
        for t in [&h_stal_g.box_raw, &h_stal_g.cls_raw, h_stal_g.iou_raw.as_ref().unwrap()] {
            let v = sg_grads.get(t).unwrap().to_device(Device::Cpu).unwrap().to_vec::<f32>().unwrap();
            assert!(v.iter().all(|x| x.is_finite()) && v.iter().any(|x| x.abs() > 1e-7));
        }
    }

    #[test]
    fn fused_detect_dims_limits_and_per_head_gpu_fallback() {
        let (wg, sm, b128, b4g) = (65_535u32, 16_384u32, 128u64 << 20, 4u64 << 30);
        assert!(fused_detect_dims_supported(4, 8400, 80, 32, 10, 16, wg, sm, b128));
        assert!(fused_detect_dims_supported(1, 1, 65_535, 0, 1, 2, wg, sm, b128));
        assert!(fused_detect_dims_supported(64, 16, 4, 2000, 64, 16, wg, sm, 256 << 20));
        for &(b, a, nc, g, topk, rm, mwg, msm, mb) in &[
            (64, 16, 4, 2000, 64, 16, wg, sm, b128),
            (64, 8400, 4, 1, 10, 16, wg, sm, b128),
            (64, 8400, 80, 1, 10, 8, wg, sm, b128),
            (2, 1, 32_768, 1, 4, 2, wg, sm, b4g),
            (65_536, 1, 1, 0, 4, 2, wg, sm, b4g),
            (1, 1, 1, 65_536, 4, 2, wg, sm, b4g),
            (1, 65_535 * 1024 + 1, 1, 0, 4, 2, wg, sm, b4g),
            (64, 500_000, 100, 0, 4, 16, wg, sm, b4g),
            (0, 16, 4, 1, 4, 8, wg, sm, b128),
            (1, 0, 4, 1, 4, 8, wg, sm, b128),
            (1, 16, 0, 1, 4, 8, wg, sm, b128),
            (1, 16, 4, 1, 0, 8, wg, sm, b128),
            (1, 16, 4, 1, folo_gpu::detect::MAX_TOPK + 1, 8, wg, sm, b128),
            (1, 16, 4, 1, 4, 1, wg, sm, b128),
            (1, 16, 4, 1, 4, folo_gpu::detect::MAX_REG_MAX + 1, wg, sm, b128),
            (4, 16, 8, 1, 4, 8, 16, sm, b128),
            (1, 16, 4, 1, 10, 8, wg, 64, b128),
            (1, 16, 4, 1, 4, 8, wg, sm, 32),
        ] {
            assert!(!fused_detect_dims_supported(b, a, nc, g, topk, rm, mwg, msm, mb));
        }

        let Ok(ctx) = folo_gpu::GpuContext::shared() else { return };
        if ctx.summary().device_type == "Cpu" {
            return;
        }
        let Ok(gpu_dev) = folo_gpu::init() else { return };
        let mut rng = Rng::seed(711);
        let reg_max = 2usize;
        let targets = vec![
            ImageTargets { boxes: vec![Xyxy::new(1.0, 1.0, 7.0, 7.0)], labels: vec![0], weights: None },
            ImageTargets { boxes: vec![Xyxy::new(1.0, 1.0, 7.0, 7.0)], labels: vec![1], weights: None },
        ];
        let lcfg = LossConfig { reg_max, ..LossConfig::default() };
        let mk =
            |box_t: Tensor, cls_t: Tensor, sz: u32, nc: usize, o2o: Option<(Tensor, Tensor)>| HeadOutputV2 {
                box_raw: box_t,
                cls_raw: cls_t,
                iou_raw: None,
                aux_box_raw: Vec::new(),
                mode: HeadMode::O2m,
                o2o,
                anchors: make_anchors(sz, sz, &[8], 0.5),
                reg_max,
                num_classes: nc,
            };
        let (b0, c0) = (
            Tensor::randn([2, 4 * reg_max, 4], 0.0, 0.5, &mut rng),
            Tensor::randn([2, 4, 4], -1.0, 0.5, &mut rng),
        );
        let (b1, c1) =
            (Tensor::randn([2, 4 * reg_max, 1], 0.0, 0.5, &mut rng), Tensor::full([2, 32_768, 1], -2.0));
        let (h0_c, h1_c) =
            (mk(b0.clone(), c0.clone(), 16, 4, None), mk(b1.clone(), c1.clone(), 8, 32_768, None));
        let (h0_g, h1_g) = (
            mk(
                b0.to_device(gpu_dev).unwrap().requires_grad_(),
                c0.to_device(gpu_dev).unwrap().requires_grad_(),
                16,
                4,
                None,
            ),
            mk(
                b1.to_device(gpu_dev).unwrap().requires_grad_(),
                c1.to_device(gpu_dev).unwrap().requires_grad_(),
                8,
                32_768,
                None,
            ),
        );
        let caps = ctx.caps();
        let max_sb = caps.max_buffer_size.min(caps.max_storage_buffer_binding_size);
        let gpu_ok = |h: &HeadOutputV2| {
            head_gpu_fused_supported(
                h,
                &targets,
                &lcfg,
                gpu_dev,
                caps.max_workgroups_per_dim,
                caps.max_workgroup_storage,
                max_sb,
            )
        };
        assert!(gpu_ok(&h0_g) && !gpu_ok(&h1_g));
        let h0_bad_o2o = mk(h0_g.box_raw.clone(), h0_g.cls_raw.clone(), 16, 4, Some((b0, c0)));
        assert!(!gpu_ok(&h0_bad_o2o));

        let c_res =
            compute_heads_detection_losses_batched(&[(&h0_c, &targets), (&h1_c, &targets)], &lcfg, 0.0, 0.5)
                .unwrap();
        let g_res =
            compute_heads_detection_losses_batched(&[(&h0_g, &targets), (&h1_g, &targets)], &lcfg, 0.0, 0.5)
                .unwrap();
        for i in 0..2 {
            assert!(g_res[i].known_finite && g_res[i].tensor.requires_grad());
            let (cv, gv) = (
                c_res[i].tensor.item::<f32>().unwrap(),
                g_res[i].tensor.to_device(Device::Cpu).unwrap().item::<f32>().unwrap(),
            );
            assert!((cv - gv).abs() <= 1e-3 + 1e-4 * cv.abs());
        }
        let nan_h = mk(
            Tensor::full([2, 4 * reg_max, 4], f32::NAN).to_device(gpu_dev).unwrap(),
            h0_g.cls_raw.clone(),
            16,
            4,
            None,
        );
        let nan_r = compute_heads_detection_losses_batched(&[(&nan_h, &targets)], &lcfg, 0.0, 0.5).unwrap();
        assert!(
            !nan_r[0].known_finite
                && nan_r[0].tensor.to_device(Device::Cpu).unwrap().item::<f32>().unwrap().is_nan()
        );
        for bad_w in [vec![0.5, 0.5], vec![f32::NAN], vec![f32::INFINITY], vec![f32::NEG_INFINITY]] {
            let bt = [ImageTargets { weights: Some(bad_w), ..targets[0].clone() }, targets[1].clone()];
            assert!(compute_heads_detection_losses_batched(&[(&h0_c, &bt)], &lcfg, 0.0, 0.5).is_err());
            assert!(compute_heads_detection_losses_batched(&[(&h0_g, &bt)], &lcfg, 0.0, 0.5).is_err());
        }
    }
}
