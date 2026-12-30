//! Differentiable CDN box + IoU + classification loss evaluation (fused GPU WGSL fast path via
//! `folo_gpu::{try_sparse_cdn_box_loss, try_sparse_cdn_cls_loss}` plus exact CPU/fallback reference).

use folo_core::Tensor;
use folo_gpu::detect::ClsLossKind as GpuClsLossKind;
use folo_gpu::{CdnBoxLossConfig, CdnClsLossConfig};
use folo_nn::Result;

use super::DnBatch;
use crate::loss::{ClsLossKind, LossConfig};

const EPS: f32 = 1e-7;

pub(in super::super) type DecodedDnBoxes = (Tensor, Tensor, Tensor, Tensor);

/// Differentiably decode `[N, 4 * reg_max]` DFL logits anchored at `(ax, ay, st)` (each `[N]`)
/// into input-pixel coordinates `(x1, y1, x2, y2)` (each `[N]`), applying `remove_dfl_margin`
/// when `dfl_margin > 0`.
#[allow(clippy::too_many_arguments)]
pub(in super::super) fn decode_dn_boxes_raw(
    box_logits: &Tensor,
    ax: &Tensor,
    ay: &Tensor,
    st: &Tensor,
    bins_1d: &Tensor,
    reg_max: usize,
    dfl_margin: u32,
) -> Result<DecodedDnBoxes> {
    let n = ax.numel();
    let dist = box_logits.reshape([n, 4, reg_max])?.softmax(2)?.mul(bins_1d)?.sum(2, false)?;
    let dl = dist.narrow(1, 0, 1)?.squeeze(1)?.mul(st)?;
    let dt = dist.narrow(1, 1, 1)?.squeeze(1)?.mul(st)?;
    let dr = dist.narrow(1, 2, 1)?.squeeze(1)?.mul(st)?;
    let db = dist.narrow(1, 3, 1)?.squeeze(1)?.mul(st)?;
    let mut x1 = ax.sub(&dl)?;
    let mut y1 = ay.sub(&dt)?;
    let mut x2 = ax.add(&dr)?;
    let mut y2 = ay.add(&db)?;
    if dfl_margin > 0 {
        let mf = dfl_margin as f32;
        let dx = x2.sub(&x1)?.relu()?.sub_scalar(0.5)?.mul_scalar(0.5)?.clamp(0.0, mf)?;
        let dy = y2.sub(&y1)?.relu()?.sub_scalar(0.5)?.mul_scalar(0.5)?.clamp(0.0, mf)?;
        x1 = x1.add(&dx)?;
        y1 = y1.add(&dy)?;
        x2 = x2.sub(&dx)?;
        y2 = y2.sub(&dy)?;
    }
    Ok((x1, y1, x2, y2))
}

/// Device-native smooth CIoU + Charbonnier normalized L1 box loss and plain IoU (zero host syncs).
fn dn_box_ciou_l1(
    pd_x1: &Tensor,
    pd_y1: &Tensor,
    pd_x2: &Tensor,
    pd_y2: &Tensor,
    gt_boxes: &Tensor,
    img_h: f32,
    img_w: f32,
) -> folo_core::Result<(Tensor, Tensor)> {
    let gt_x1 = gt_boxes.narrow(1, 0, 1)?.squeeze(1)?;
    let gt_y1 = gt_boxes.narrow(1, 1, 1)?.squeeze(1)?;
    let gt_x2 = gt_boxes.narrow(1, 2, 1)?.squeeze(1)?;
    let gt_y2 = gt_boxes.narrow(1, 3, 1)?.squeeze(1)?;

    let w1 = pd_x2.sub(pd_x1)?.relu()?.add_scalar(EPS)?;
    let h1 = pd_y2.sub(pd_y1)?.relu()?.add_scalar(EPS)?;
    let w2 = gt_x2.sub(&gt_x1)?.relu()?.add_scalar(EPS)?;
    let h2 = gt_y2.sub(&gt_y1)?.relu()?.add_scalar(EPS)?;

    let iw = pd_x2.minimum(&gt_x2)?.sub(&pd_x1.maximum(&gt_x1)?)?.relu()?;
    let ih = pd_y2.minimum(&gt_y2)?.sub(&pd_y1.maximum(&gt_y1)?)?.relu()?;
    let inter = iw.mul(&ih)?;
    let union = w1.mul(&h1)?.add(&w2.mul(&h2)?)?.sub(&inter)?.relu()?.add_scalar(EPS)?;
    let iou = inter.div(&union)?;

    let cw = pd_x2.maximum(&gt_x2)?.sub(&pd_x1.minimum(&gt_x1)?)?.relu()?;
    let ch = pd_y2.maximum(&gt_y2)?.sub(&pd_y1.minimum(&gt_y1)?)?.relu()?;
    let dx = gt_x1.add(&gt_x2)?.sub(pd_x1)?.sub(pd_x2)?;
    let dy = gt_y1.add(&gt_y2)?.sub(pd_y1)?.sub(pd_y2)?;
    let rho2 = dx.square()?.add(&dy.square()?)?.mul_scalar(0.25)?;
    let c2 = cw.square()?.add(&ch.square()?)?.add_scalar(EPS)?;
    let rho2_over_c2 = rho2.div(&c2)?;

    // Smooth device-native aspect term matching CIoU without host sync:
    // atan(w/h) - pi/4 = atan((w - h)/(w + h)) ≈ u / (1 + 0.28125 * u^2).
    let aspect = |w: &Tensor, h: &Tensor| -> folo_core::Result<Tensor> {
        let u = w.sub(h)?.div(&w.add(h)?.add_scalar(EPS)?)?;
        u.div(&u.square()?.mul_scalar(0.28125)?.add_scalar(1.0)?)
    };
    let v = aspect(&w2, &h2)?
        .sub(&aspect(&w1, &h1)?)?
        .square()?
        .mul_scalar(4.0 / (std::f32::consts::PI * std::f32::consts::PI))?;
    let alpha = folo_core::with_no_grad(|| {
        let raw = v.sub(&iou)?.add_scalar(1.0 + EPS)?;
        v.div(&raw.maximum_scalar(EPS)?)
    })?;
    let ciou_loss = iou.rsub_scalar(1.0)?.add(&rho2_over_c2)?.add(&v.mul(&alpha)?)?;

    // Smooth Charbonnier L1 on normalized xyxy coordinates in [0, 1].
    let smooth_abs = |d: Tensor| d.square()?.add_scalar(1e-6)?.sqrt()?.sub_scalar(1e-3);
    let l1 = smooth_abs(pd_x1.sub(&gt_x1)?.div_scalar(img_w)?)?
        .add(&smooth_abs(pd_y1.sub(&gt_y1)?.div_scalar(img_h)?)?)?
        .add(&smooth_abs(pd_x2.sub(&gt_x2)?.div_scalar(img_w)?)?)?
        .add(&smooth_abs(pd_y2.sub(&gt_y2)?.div_scalar(img_h)?)?)?;
    Ok((ciou_loss.add(&l1)?, iou))
}

/// Device-native CDN classification loss supporting Plain BCE, MAL, VFL, and QFL (zero host syncs).
fn dn_cls_loss(
    logits: &Tensor,
    pos_onehot: &Tensor,
    pos_weight: &Tensor,
    active_mask: &Tensor,
    iou_det: &Tensor,
    loss_cfg: &LossConfig,
) -> folo_core::Result<Tensor> {
    let (neg_sc, neg_gm, uses_quality) = match loss_cfg.cls_loss {
        ClsLossKind::Bce => (1.0f32, loss_cfg.mal_gamma, loss_cfg.mal_gamma > 0.0),
        ClsLossKind::Vfl => (loss_cfg.vfl_alpha, loss_cfg.vfl_gamma, true),
        ClsLossKind::Qfl => (1.0f32, loss_cfg.qfl_beta, true),
    };
    let (t_mat, bg_mask) = folo_core::with_no_grad(|| -> folo_core::Result<(Tensor, Tensor)> {
        let q = if uses_quality { iou_det.clamp(0.05, 1.0)?.mul(pos_weight)? } else { pos_weight.clone() };
        let t_mat = pos_onehot.mul(&q.unsqueeze(1)?)?;
        let bg_mask = active_mask.sub(pos_onehot)?;
        Ok((t_mat, bg_mask))
    })?;

    let sp = logits.softplus()?;
    let neg_base = if neg_gm == 2.0 {
        logits.sigmoid()?.square()?.mul(&sp)?
    } else if neg_gm == 1.0 {
        logits.sigmoid()?.mul(&sp)?
    } else if neg_gm > 0.0 {
        logits.neg()?.softplus()?.mul_scalar(-neg_gm)?.exp()?.mul(&sp)?
    } else {
        sp.clone()
    };
    let neg_scaled = if neg_sc == 1.0 { neg_base } else { neg_base.mul_scalar(neg_sc)? };
    let neg_loss = neg_scaled.mul(&bg_mask)?;

    let bce_pos = sp.sub(&logits.mul(&t_mat)?)?;
    let pos_loss = match loss_cfg.cls_loss {
        ClsLossKind::Bce => bce_pos.mul(pos_onehot)?,
        ClsLossKind::Vfl => bce_pos.mul(&t_mat)?,
        ClsLossKind::Qfl if loss_cfg.qfl_beta == 0.0 => bce_pos.mul(pos_onehot)?,
        ClsLossKind::Qfl => {
            let d = logits.sigmoid()?.sub(&t_mat)?;
            let w = if loss_cfg.qfl_beta == 2.0 {
                d.square()?
            } else if loss_cfg.qfl_beta == 1.0 {
                d.square()?.add_scalar(1e-12)?.sqrt()?
            } else {
                d.square()?.add_scalar(1e-12)?.sqrt()?.powf(loss_cfg.qfl_beta)?
            };
            w.mul(&bce_pos)?.mul(pos_onehot)?
        }
    };
    neg_loss.add(&pos_loss)?.sum_all()
}

/// Unfused tensor-composite reference implementation of one decoder layer's CDN loss (`box + cls +
/// optional iou`) strictly in `F32` (used on CPU, as GPU fallback, and for GPU-vs-reference tests).
#[allow(clippy::too_many_arguments)]
pub(in super::super) fn cdn_layer_loss_ref(
    dn: &DnBatch,
    d_box: &Tensor,
    d_cls: &Tensor,
    d_iou: Option<&Tensor>,
    bins_1d: &Tensor,
    reg_max: usize,
    dfl_margin: u32,
    img_h: f32,
    img_w: f32,
    loss_cfg: &LossConfig,
    iou_loss_gain: f32,
) -> Result<(Tensor, DecodedDnBoxes)> {
    let n_tot = dn.b * dn.n_dn;
    let ch_box = 4 * reg_max;
    let nc = dn.dn_cls_base.dims()[2];
    let inv_norm = 1.0 / dn.norm_pos;

    folo_core::with_autocast(false, || -> Result<(Tensor, DecodedDnBoxes)> {
        let box_logits = dn.dn_box_base.add(d_box)?.reshape([n_tot, ch_box])?;
        let (pd_x1, pd_y1, pd_x2, pd_y2) =
            decode_dn_boxes_raw(&box_logits, &dn.dn_ax, &dn.dn_ay, &dn.dn_st, bins_1d, reg_max, dfl_margin)?;
        let (box_per_q, iou) = dn_box_ciou_l1(&pd_x1, &pd_y1, &pd_x2, &pd_y2, &dn.gt_boxes, img_h, img_w)?;
        let l_box = box_per_q.mul(&dn.pos_weight)?.sum_all()?.mul_scalar(loss_cfg.box_gain * inv_norm)?;

        let iou_det = folo_core::with_no_grad(|| iou.clamp(0.0, 1.0))?;
        let cls_logits = dn.dn_cls_base.add(d_cls)?.reshape([n_tot, nc])?;
        let l_cls =
            dn_cls_loss(&cls_logits, &dn.pos_onehot, &dn.pos_weight, &dn.active_mask, &iou_det, loss_cfg)?
                .mul_scalar(loss_cfg.cls_gain * inv_norm)?;

        let mut total = l_box.add(&l_cls)?;
        if let Some(di) = d_iou
            && iou_loss_gain > 0.0
        {
            let iou_logits = di.reshape([n_tot])?;
            let bce_iou = iou_logits.softplus()?.sub(&iou_logits.mul(&iou_det)?)?;
            let l_iou = bce_iou.mul(&dn.pos_weight)?.sum_all()?.mul_scalar(iou_loss_gain * inv_norm)?;
            total = total.add(&l_iou)?;
        }
        Ok((total, (pd_x1, pd_y1, pd_x2, pd_y2)))
    })
}

fn map_cls_loss_kind(kind: ClsLossKind) -> GpuClsLossKind {
    match kind {
        ClsLossKind::Bce => GpuClsLossKind::Bce,
        ClsLossKind::Vfl => GpuClsLossKind::Vfl,
        ClsLossKind::Qfl => GpuClsLossKind::Qfl,
    }
}

/// Evaluate one decoder layer's CDN loss (`box + cls + optional iou`) strictly in `F32`, using the
/// fused differentiable WGSL kernels on GPU (`try_sparse_cdn_box_loss` + `try_sparse_cdn_cls_loss`)
/// with seamless fallback to [`cdn_layer_loss_ref`] on CPU or unsupported dimensions. Also returns
/// the decoded pixel-space boxes `(x1, y1, x2, y2)` sliced zero-copy from `pd_boxes` so iterative
/// CDN layers reuse them directly without repeating `decode_dn_boxes_raw`.
#[allow(clippy::too_many_arguments)]
pub(in super::super) fn cdn_layer_loss(
    dn: &DnBatch,
    d_box: &Tensor,
    d_cls: &Tensor,
    d_iou: Option<&Tensor>,
    bins_1d: &Tensor,
    reg_max: usize,
    dfl_margin: u32,
    img_h: f32,
    img_w: f32,
    loss_cfg: &LossConfig,
    iou_loss_gain: f32,
    need_boxes_grad: bool,
) -> Result<(Tensor, DecodedDnBoxes)> {
    if !d_box.device().is_cpu() {
        let inv_norm = 1.0 / dn.norm_pos;
        let box_cfg = CdnBoxLossConfig {
            reg_max,
            dfl_margin,
            img_h,
            img_w,
            box_scale: loss_cfg.box_gain * inv_norm,
            iou_scale: if d_iou.is_some() && iou_loss_gain > 0.0 { iou_loss_gain * inv_norm } else { 0.0 },
            need_boxes_grad,
        };
        let cls_cfg = CdnClsLossConfig {
            cls_loss: map_cls_loss_kind(loss_cfg.cls_loss),
            mal_gamma: loss_cfg.mal_gamma,
            vfl_alpha: loss_cfg.vfl_alpha,
            vfl_gamma: loss_cfg.vfl_gamma,
            qfl_beta: loss_cfg.qfl_beta,
            cls_scale: loss_cfg.cls_gain * inv_norm,
        };
        if let Some(res) = folo_core::with_autocast(false, || -> Result<Option<(Tensor, DecodedDnBoxes)>> {
            let Some(box_out) = folo_gpu::try_sparse_cdn_box_loss(
                &dn.dn_box_base,
                d_box,
                d_iou,
                &dn.dn_anchors_and_weight,
                &dn.gt_boxes,
                box_cfg,
            )?
            else {
                return Ok(None);
            };
            let l_cls = match folo_gpu::try_sparse_cdn_cls_loss(
                &dn.dn_cls_base,
                d_cls,
                &dn.pos_onehot,
                &dn.pos_weight,
                &dn.active_mask,
                &box_out.iou_det,
                cls_cfg,
            )? {
                Some(l) => l,
                None => {
                    let n_tot = dn.b * dn.n_dn;
                    let nc = dn.dn_cls_base.dims()[2];
                    let cls_logits = dn.dn_cls_base.add(d_cls)?.reshape([n_tot, nc])?;
                    dn_cls_loss(
                        &cls_logits,
                        &dn.pos_onehot,
                        &dn.pos_weight,
                        &dn.active_mask,
                        &box_out.iou_det,
                        loss_cfg,
                    )?
                    .mul_scalar(loss_cfg.cls_gain * inv_norm)?
                }
            };
            let total = box_out.loss.add(&l_cls)?;
            let pd_x1 = box_out.pd_boxes.narrow(1, 0, 1)?.squeeze(1)?;
            let pd_y1 = box_out.pd_boxes.narrow(1, 1, 1)?.squeeze(1)?;
            let pd_x2 = box_out.pd_boxes.narrow(1, 2, 1)?.squeeze(1)?;
            let pd_y2 = box_out.pd_boxes.narrow(1, 3, 1)?.squeeze(1)?;
            Ok(Some((total, (pd_x1, pd_y1, pd_x2, pd_y2))))
        })? {
            return Ok(res);
        }
    }
    cdn_layer_loss_ref(
        dn,
        d_box,
        d_cls,
        d_iou,
        bins_1d,
        reg_max,
        dfl_margin,
        img_h,
        img_w,
        loss_cfg,
        iou_loss_gain,
    )
}
