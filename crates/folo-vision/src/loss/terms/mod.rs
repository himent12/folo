//! The differentiable terms of §7.4 for a fixed assignment ([`loss_with_assignment`]):
//! - [`cls`]: BCE, MAL, Varifocal Loss (VFL), Quality Focal Loss (QFL),
//! - [`box_loss`]: CIoU, Inner-CIoU, Wise-IoU v3, R-PIoU, S-AEIoU, NWD,
//! - [`dfl`]: DFL cross-entropy, 1D Optimal-Transport tail barrier (`OT-DFL`), and `CRPS-DFL`,
//! - [`golsd`]: Global Optimal Localization Self-Distillation (`GO-LSD`) for Looped-FDR heads.

mod box_loss;
mod cls;
mod dfl;
mod golsd;

#[cfg(test)]
pub(crate) use box_loss::saeiou_box_f64;
pub use box_loss::{ciou, inner_ciou_loss, nwd_loss, rpiou_loss, saeiou_loss, wiou_v3_loss};
pub(crate) use dfl::crps_dfl;
pub(crate) use golsd::is_valid_golsd_temp;
pub use golsd::{GOLSD_MAX_TEMP, go_lsd_loss, go_lsd_loss_for_assignment};

use folo_core::{DType, Result, Tensor};

use super::{
    BatchAssignment, BoxLossKind, LossConfig, LossItems, LossOutput, RunTerms, check_inputs, invalid,
};
use crate::assign::{bbox2dist_clamped, dfl_bins, nwd_lambda};
use crate::decode::Anchors;

use box_loss::{algebraic_box_from_logits, nwd_blend_loss_eps, wiou_v3_loss_and_mean};
pub(crate) use cls::cls_loss_sum;
use dfl::ot_dfl_tail;

/// Sum of every element as a rank-0 tensor, in an order that does not depend on thread scheduling: long inputs are
/// summed in rows of 4096 (each row serially), then the row sums the same way.
pub(super) fn sum_fixed_order(x: &Tensor) -> Result<Tensor> {
    const ROW: usize = 4096;
    let n = x.numel();
    let flat = x.flatten_all()?;
    if n <= ROW {
        return flat.sum_all();
    }
    let rows = n.div_ceil(ROW);
    let padded = if rows * ROW > n { flat.pad(&[(0, rows * ROW - n)], 0.0)? } else { flat };
    sum_fixed_order(&padded.reshape([rows, ROW])?.sum(1, false)?)
}

/// `x.flatten_all().index_select(0, idx)` for a CPU tensor, with a backward that scatters into a fresh zeroed
/// buffer (lazily zeroed pages) instead of copying a dense zero tensor.
fn gather_flat_cpu(x: &Tensor, idx: Vec<usize>) -> Result<Tensor> {
    let picked = x.with_f32_slice(|v| idx.iter().map(|&i| v[i]).collect::<Vec<f32>>())?;
    let out = Tensor::from_vec(picked, [idx.len()])?;
    let shape = x.shape().clone();
    Tensor::custom_op("gather_flat", &[x], out, move |g| {
        let mut grad = vec![0f32; shape.numel()];
        g.with_f32_slice(|g| {
            for (&i, &g) in idx.iter().zip(g) {
                grad[i] += g;
            }
        })?;
        Ok(vec![Some(Tensor::from_vec(grad, &shape)?)])
    })
}

/// The differentiable terms of §7.4 for a fixed assignment (from [`assign_batch`] on the same outputs).
///
/// The assignment is a constant, so this is the function whose gradient training uses; [`detection_loss`] is
/// `assign_batch` followed by this. Errors if the assignment does not match the outputs' shapes.
///
/// [`assign_batch`]: super::assign_batch
/// [`detection_loss`]: super::detection_loss
pub fn loss_with_assignment(
    box_raw: &Tensor,
    cls_raw: &Tensor,
    anchors: &Anchors,
    asg: &BatchAssignment,
    cfg: &LossConfig,
) -> Result<LossOutput> {
    loss_with_assignment_in_run(box_raw, cls_raw, anchors, asg, cfg, RunTerms::default())
}

/// [`loss_with_assignment`] with the terms of a training run.
pub(super) fn loss_with_assignment_in_run(
    box_raw: &Tensor,
    cls_raw: &Tensor,
    anchors: &Anchors,
    asg: &BatchAssignment,
    cfg: &LossConfig,
    run: RunTerms<'_>,
) -> Result<LossOutput> {
    loss_impl_in_run(box_raw, cls_raw, anchors, asg, cfg, box_raw.device().is_cpu(), run)
}

/// [`loss_with_assignment`] with the kernel choice explicit: `fused` uses the CPU custom ops, otherwise the
/// device-generic composite of tensor ops. Both give the same values and gradients (the tests compare them).
#[cfg(test)]
pub(super) fn loss_impl(
    box_raw: &Tensor,
    cls_raw: &Tensor,
    anchors: &Anchors,
    asg: &BatchAssignment,
    cfg: &LossConfig,
    fused: bool,
) -> Result<LossOutput> {
    loss_impl_in_run(box_raw, cls_raw, anchors, asg, cfg, fused, RunTerms::default())
}

pub(super) fn loss_impl_in_run(
    box_raw: &Tensor,
    cls_raw: &Tensor,
    anchors: &Anchors,
    asg: &BatchAssignment,
    cfg: &LossConfig,
    fused: bool,
    run: RunTerms<'_>,
) -> Result<LossOutput> {
    let (b, nc, n_a) = check_inputs(box_raw, cls_raw, anchors, cfg)?;
    loss_error_if!(
        (asg.batch, asg.num_classes, asg.num_anchors) != (b, nc, n_a),
        "assignment is for B {} nc {} A {}, outputs are B {b} nc {nc} A {n_a}",
        asg.batch,
        asg.num_classes,
        asg.num_anchors
    );
    let n = asg.num_fg();
    if [asg.image.len(), asg.label.len(), asg.score.len(), asg.target.len()] != [n; 4] {
        return Err(invalid("assignment vectors differ in length"));
    }
    let (dev, r, tss_raw) = (cls_raw.device(), cfg.reg_max, asg.target_score_sum());
    let tss = tss_raw.max(1.0) as f32;
    let (use_ot, use_crps) = (cfg.dfl_ot_weight > 0.0 && r > 2, cfg.dfl_crps_weight > 0.0);
    let need_meta = use_ot || use_crps;
    let (mut idx_cls, mut idx_box, mut anchor4, mut tbox, mut bins, mut bin_w) = (
        Vec::with_capacity(n),
        Vec::with_capacity(n * 4 * r),
        Vec::with_capacity(n * 4),
        Vec::with_capacity(n * 4),
        Vec::with_capacity(n * 8),
        Vec::with_capacity(n * 8),
    );
    let (mut left_bins, mut left_w, mut side_wt) = (
        Vec::with_capacity(if need_meta { n * 4 } else { 0 }),
        Vec::with_capacity(if use_crps { n * 4 } else { 0 }),
        Vec::with_capacity(if need_meta { n * 4 } else { 0 }),
    );
    for k in 0..n {
        let (i, a, c) = (asg.image[k] as usize, asg.anchor[k] as usize, asg.label[k] as usize);
        loss_error_if!(
            i >= b || a >= n_a || c >= nc,
            "assignment entry {k} (image {i}, anchor {a}, class {c}) is out of range"
        );
        idx_cls.push((i * nc + c) * n_a + a);
        let base = i * 4 * r * n_a + a;
        idx_box.extend((0..4 * r).map(|ch| base + ch * n_a));
        let (p, inv) = (anchors.points[a], 1.0 / anchors.strides[a]);
        let g = asg.target[k].scale(inv, inv);
        anchor4.extend([p[0], p[1], p[0], p[1]]);
        tbox.extend([g.x1, g.y1, g.x2, g.y2]);
        let wt = asg.score[k] * 0.25;
        for d in bbox2dist_clamped(p, &g, r) {
            let (j, wl, wr) = dfl_bins(d);
            bins.extend([j as i64, j as i64 + 1]);
            bin_w.extend([wl * wt, wr * wt]);
            if need_meta {
                left_bins.push(j);
                side_wt.push(wt);
            }
            if use_crps {
                left_w.push(wl);
            }
        }
    }
    let mut keys: Vec<usize> = (0..n).map(|k| asg.image[k] as usize * n_a + asg.anchor[k] as usize).collect();
    keys.sort_unstable();
    if keys.windows(2).any(|w| w[0] == w[1]) {
        return Err(invalid("assignment lists an anchor of an image more than once"));
    }
    let total_cls = b * nc * n_a;
    let ign_cls: Vec<usize> = if asg.ignore_cls.is_empty() {
        Vec::new()
    } else {
        if let Some(&bad) = asg.ignore_cls.iter().find(|&&i| i >= total_cls) {
            return Err(invalid(format!("assignment ignore_cls entry {bad} is out of range ({total_cls})")));
        }
        let mut ign = asg.ignore_cls.clone();
        ign.sort_unstable();
        ign.dedup();
        if !idx_cls.is_empty() {
            let mut fg_sorted = idx_cls.clone();
            fg_sorted.sort_unstable();
            ign.retain(|i| fg_sorted.binary_search(i).is_err());
        }
        ign
    };
    let on_dev = |t: Tensor| t.to_device(dev);
    let t = on_dev(Tensor::from_slice(&asg.score, [n])?)?;
    let cls_sum = cls_loss_sum(cls_raw, idx_cls, &asg.score, ign_cls, cfg, run.class_weights, fused)?;

    let (wb, wd, mean_iou_loss) = if n == 0 {
        (Tensor::zeros_with([], DType::F32, dev)?, Tensor::zeros_with([], DType::F32, dev)?, None)
    } else {
        let logits = if fused {
            gather_flat_cpu(box_raw, idx_box)?
        } else {
            let idx =
                on_dev(Tensor::from_vec(idx_box.iter().map(|&i| i as i64).collect(), [idx_box.len()])?)?;
            box_raw.flatten_all()?.index_select(0, &idx)?
        }
        .reshape([n, 4, r])?;

        let need_pd_grad =
            !(matches!(cfg.box_loss, BoxLossKind::Rpiou | BoxLossKind::Saeiou) && cfg.nwd_weight == 0.0);
        let pd = {
            let _g = (!need_pd_grad).then(folo_core::no_grad);
            let proj = on_dev(Tensor::arange(0.0, r as f32, 1.0)?)?;
            let dist = logits.softmax(2)?.mul(&proj)?.sum(2, false)?;
            let sign = on_dev(Tensor::from_slice(&[-1.0f32, -1.0, 1.0, 1.0], [4])?)?;
            on_dev(Tensor::from_vec(anchor4, [n, 4])?)?.add(&dist.mul(&sign)?)?
        };
        let tb = need_pd_grad.then(|| on_dev(Tensor::from_slice(&tbox, [n, 4])?)).transpose()?;
        let nwd = (cfg.nwd_weight > 0.0)
            .then(|| -> Result<_> {
                let lams: Vec<f32> = (0..n).map(|k| nwd_lambda(&asg.target[k], cfg.nwd_weight)).collect();
                let cs: Vec<f32> = (0..n).map(|k| 12.8 / anchors.strides[asg.anchor[k] as usize]).collect();
                let (lam_t, c_t) =
                    (on_dev(Tensor::from_slice(&lams, [n])?)?, on_dev(Tensor::from_vec(cs, [n])?)?);
                let l_nwd = nwd_blend_loss_eps(&pd, tb.as_ref().expect("tb"), &c_t)?;
                Ok((lams, lam_t, l_nwd))
            })
            .transpose()?;
        let reduce_box =
            |bp: Tensor| sum_fixed_order(&bp.mul(&t)?)?.div_scalar(tss)?.mul_scalar(cfg.box_gain);
        let blend_nwd = |lb: Tensor| match &nwd {
            Some((_, lt, ln)) => reduce_box(lt.rsub_scalar(1.0)?.mul(&lb)?.add(&lt.mul(ln)?)?),
            None => reduce_box(lb),
        };
        let mut mean_iou_loss = None;
        let wb = match cfg.box_loss {
            BoxLossKind::Ciou => blend_nwd(ciou(&pd, tb.as_ref().expect("tb"))?.rsub_scalar(1.0)?)?,
            BoxLossKind::InnerCiou => {
                blend_nwd(inner_ciou_loss(&pd, tb.as_ref().expect("tb"), cfg.inner_ratio)?)?
            }
            BoxLossKind::WiouV3 => {
                let (w_per, bm) = wiou_v3_loss_and_mean(
                    &pd,
                    tb.as_ref().expect("tb"),
                    cfg.wiou_alpha,
                    cfg.wiou_delta,
                    run.wiou_iou_mean,
                )?;
                mean_iou_loss = bm;
                blend_nwd(w_per)?
            }
            BoxLossKind::Rpiou | BoxLossKind::Saeiou => {
                let wb_alg = algebraic_box_from_logits(
                    cfg.box_loss,
                    &logits,
                    &pd,
                    &tbox,
                    &asg.score,
                    nwd.as_ref().map(|(l, _, _)| l.as_slice()),
                    tss,
                    cfg.box_gain,
                    cfg.rpiou_beta,
                    cfg.rpiou_kappa,
                    cfg.rpiou_delta,
                )?;
                match &nwd {
                    Some((_, lt, ln)) => wb_alg.add(&reduce_box(lt.mul(ln)?)?)?,
                    None => wb_alg,
                }
            }
        };
        let (bins, bin_w) =
            (on_dev(Tensor::from_vec(bins, [n, 4, 2])?)?, on_dev(Tensor::from_vec(bin_w, [n, 4, 2])?)?);
        let mut wd = sum_fixed_order(&logits.log_softmax(2)?.gather(2, &bins)?.mul(&bin_w)?)?
            .neg()?
            .div_scalar(tss)?
            .mul_scalar(cfg.dfl_gain)?;
        if use_ot {
            wd =
                wd.add(&ot_dfl_tail(&logits, &left_bins, &side_wt, cfg.dfl_ot_weight, tss, cfg.dfl_gain)?)?;
        }
        if use_crps {
            wd = wd.add(&crps_dfl(
                &logits,
                &left_bins,
                &left_w,
                &side_wt,
                cfg.dfl_crps_weight,
                tss,
                cfg.dfl_gain,
            )?)?;
        }
        (wb, wd, mean_iou_loss)
    };
    let wc = cls_sum.div_scalar(tss)?.mul_scalar(cfg.cls_gain)?;
    let items = LossItems { box_: wb.item::<f32>()?, cls: wc.item::<f32>()?, dfl: wd.item::<f32>()? };
    let total = wb.add(&wc)?.add(&wd)?.mul_scalar(b as f32)?;
    let total_value = total.item::<f32>()?;
    Ok(LossOutput {
        total,
        total_value,
        items,
        num_fg: n,
        target_score_sum: tss_raw as f32,
        mean_iou_loss,
        mean_iou_loss_o2o: None,
    })
}
