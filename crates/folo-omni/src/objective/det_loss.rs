//! Fused GPU & host detection + IoU quality loss computation for [`super::OmniObjective`].
//!
//! On GPU (`folo_gpu::detect::supported`), encodes `folo_gpu::detect::detection_loss_with_assignment`
//! across all active heads in a Joint step (`det`, `future_det`, `temporal_det`) with ZERO host
//! syncs, downloads all tiny `(stats, picks, slots)` buffers in ONE batched
//! [`folo_gpu::download_many`] transfer, and applies `iou_quality_loss` on-device — replacing
//! ~24+ mid-step GPU→CPU sync stalls and ~90+ unfused detection kernels with 1 single sync and
//! 3 fused GPU kernels.

use folo_core::{DType, Device, Tensor, with_autocast};
use folo_vision::boxes::Xyxy;
use folo_vision::loss::{
    BatchAssignment, BoxLossKind, ClsLossKind, ImageTargets, LossConfig, assign_batch, detection_loss_host,
    device_loss_supported, dual_loss, loss_with_assignment,
};
use folo_vision::model::HeadMode;
use folo_vision::model::v2::{HeadOutputV2, iou_quality_loss};

use super::loss_helpers::match_dtype;
use crate::error::{OmniError, Result};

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

/// One pending GPU fused detection head encoded without host syncs.
struct PendingGpuHead<'a> {
    slot: usize,
    head: &'a HeadOutputV2,
    targets: &'a [ImageTargets],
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
        if targets.is_empty() {
            return Err(OmniError::Invalid(format!(
                "compute_heads_detection_losses_batched: empty targets for head {i}"
            )));
        }
    }

    let gpu_ctx = heads
        .iter()
        .find_map(|(h, _)| folo_gpu::context_for(h.box_raw.device()).map(|c| (h.box_raw.device(), c)));
    let Some((gpu_dev, ctx)) = gpu_ctx else {
        let mut out = Vec::with_capacity(heads.len());
        for &(head, targets) in heads {
            out.push(compute_head_detection_loss_host(head, targets, loss_cfg, iou_loss_weight, o2m_w)?);
        }
        return Ok(out);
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
                let (head, targets) = heads[slot];
                let eff_cfg = LossConfig { reg_max: head.reg_max, ..*loss_cfg };
                let primary_cfg = if head.mode == HeadMode::O2o && head.o2o.is_none() {
                    eff_cfg.o2o_branch(true)
                } else {
                    eff_cfg
                };
                let box_f32 = match_dtype(&head.box_raw, DType::F32)?;
                let cls_f32 = match_dtype(&head.cls_raw, DType::F32)?;
                let want_iou = head.iou_raw.is_some() && iou_loss_weight > 0.0;

                let tables: Vec<(Vec<[f32; 4]>, &[u32])> = targets
                    .iter()
                    .map(|t| (t.boxes.iter().map(|b| [b.x1, b.y1, b.x2, b.y2]).collect(), &t.labels[..]))
                    .collect();
                let gts: Vec<folo_gpu::detect::ImageGt<'_>> = tables
                    .iter()
                    .map(|(boxes, labels)| folo_gpu::detect::ImageGt { boxes, labels })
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

                let o2m_ok = o2m_stats[6] == 0.0
                    && o2m_stats[0].is_finite()
                    && o2m_stats[1].is_finite()
                    && o2m_stats[2].is_finite()
                    && o2m_stats[3].is_finite();
                if !o2m_ok {
                    results[p.slot] = Some(HeadDetLoss {
                        tensor: Tensor::scalar(f32::NAN).to_device(gpu_dev)?,
                        known_finite: false,
                    });
                    continue;
                }

                let mut total = if let Some(o2o) = p.o2o_loss {
                    let st = o2o_stats.expect("o2o stats");
                    let o2o_ok = st[6] == 0.0
                        && st[0].is_finite()
                        && st[1].is_finite()
                        && st[2].is_finite()
                        && st[3].is_finite();
                    if !o2o_ok {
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
                            p.targets,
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

/// Compute per-sample mean F32 detection loss (`(o2m_or_dual + iou_quality) / B`) from a single `head`.
pub(super) fn compute_head_detection_loss(
    head: &HeadOutputV2,
    targets: &[ImageTargets],
    loss_cfg: &LossConfig,
    iou_loss_weight: f32,
    o2m_w: f32,
) -> Result<HeadDetLoss> {
    let mut res =
        compute_heads_detection_losses_batched(&[(head, targets)], loss_cfg, iou_loss_weight, o2m_w)?;
    Ok(res.pop().expect("single head result"))
}

fn compute_head_detection_loss_host(
    head: &HeadOutputV2,
    targets: &[ImageTargets],
    loss_cfg: &LossConfig,
    iou_loss_weight: f32,
    o2m_w: f32,
) -> Result<HeadDetLoss> {
    let b = targets.len();
    if b == 0 {
        return Err(OmniError::Invalid("compute_head_detection_loss: empty batch".into()));
    }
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
        compute_heads_detection_losses_batched, fused_detect_dims_supported, head_gpu_fused_supported,
    };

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
            ImageTargets { boxes: vec![Xyxy::new(1.0, 1.0, 7.0, 7.0)], labels: vec![0] },
            ImageTargets { boxes: vec![Xyxy::new(1.0, 1.0, 7.0, 7.0)], labels: vec![1] },
        ];
        let lcfg = LossConfig { reg_max, ..LossConfig::default() };
        let mk =
            |box_t: Tensor, cls_t: Tensor, sz: u32, nc: usize, o2o: Option<(Tensor, Tensor)>| HeadOutputV2 {
                box_raw: box_t,
                cls_raw: cls_t,
                iou_raw: None,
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
        assert!(head_gpu_fused_supported(
            &h0_g,
            &targets,
            &lcfg,
            gpu_dev,
            caps.max_workgroups_per_dim,
            caps.max_workgroup_storage,
            max_sb
        ));
        assert!(!head_gpu_fused_supported(
            &h1_g,
            &targets,
            &lcfg,
            gpu_dev,
            caps.max_workgroups_per_dim,
            caps.max_workgroup_storage,
            max_sb
        ));
        let h0_bad_o2o = mk(h0_g.box_raw.clone(), h0_g.cls_raw.clone(), 16, 4, Some((b0, c0)));
        assert!(!head_gpu_fused_supported(
            &h0_bad_o2o,
            &targets,
            &lcfg,
            gpu_dev,
            caps.max_workgroups_per_dim,
            caps.max_workgroup_storage,
            max_sb
        ));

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
    }
}
