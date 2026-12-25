//! Single-batch loss, distillation, finiteness checks, and backward execution for [`Trainer`].

use folo_core::{DType, Grads, Tensor};
use folo_nn::{GradScaler, LiveFiniteCheck, RunningStats};

use super::super::distill_step::{KdReport, VfmStepInputs};
use crate::error::Result;
use crate::loss::{
    DistillAssignment, ImageTargets, LossConfig, LossItems, decode_device_loss_values,
    detection_loss_for_distill_with_wiou_mean, detection_loss_with_wiou_mean, encode_detection_loss_device,
    go_lsd_loss_for_assignment, o2m_weight, step_loss,
};
use crate::model::HeadOutput;
use crate::train::Trainer;
use crate::train::teacher::{TeacherBatch, TeacherOutput};

pub(super) struct StepInputs<'a> {
    pub(super) e: u32,
    pub(super) n: usize,
    pub(super) box_raw: Tensor,
    pub(super) cls_raw: Tensor,
    pub(super) iou_raw: Option<Tensor>,
    pub(super) aux_box_raw: Vec<Tensor>,
    pub(super) aux_head_out: Option<(Tensor, Tensor)>,
    pub(super) out: HeadOutput,
    pub(super) targets: &'a [ImageTargets],
    pub(super) loss_cfg: &'a LossConfig,
    pub(super) o2o_cfg: &'a LossConfig,
    pub(super) snapshot: &'a RunningStats,
}

pub(super) struct StepOutcome {
    pub(super) finite: bool,
    pub(super) items: LossItems,
    pub(super) kd: Option<KdReport>,
    pub(super) wiou_means: (Option<f32>, Option<f32>),
    pub(super) grads: Option<Grads>,
}

fn backward_with_scaler(total: &Tensor, scaler: Option<&GradScaler>) -> folo_core::Result<Grads> {
    match scaler {
        Some(sc) => total.mul_scalar(sc.scale() as f32).and_then(|t| t.backward()),
        None => total.backward(),
    }
}

struct PipelinedFlags {
    has_o2o: bool,
    has_aux: bool,
    has_kd: bool,
    has_xkd: bool,
    has_iou: bool,
    has_golsd: bool,
    has_cwd: bool,
    has_vfm_p5: bool,
    has_vfm_p4: bool,
    has_iou_kd: bool,
}

fn unpack_pipelined_probes(
    pending: Vec<folo_gpu::DeferredDownload>,
    flags: &PipelinedFlags,
    w_m: f32,
    aux_head_gain: f32,
    batch_n: usize,
    bn_ok: bool,
) -> Result<(LossItems, Option<KdReport>, bool)> {
    let mut dls = pending.into_iter().map(|d| d.finish()).collect::<folo_core::Result<Vec<_>>>()?.into_iter();
    let o2m_st = dls.next().expect("o2m stats").to_vec::<f32>()?;
    let o2o_st = flags.has_o2o.then(|| dls.next().expect("o2o stats").to_vec::<f32>()).transpose()?;
    let aux_st = flags.has_aux.then(|| dls.next().expect("aux stats").to_vec::<f32>()).transpose()?;
    let kd_st = flags.has_kd.then(|| dls.next().expect("kd stats").to_vec::<f32>()).transpose()?;
    let xkd_st = flags.has_xkd.then(|| dls.next().expect("cross_kd stats").to_vec::<f32>()).transpose()?;
    let read_opt = |present: bool, it: &mut std::vec::IntoIter<Tensor>| -> Result<Option<f32>> {
        present.then(|| it.next().expect("probe").item::<f32>()).transpose().map_err(Into::into)
    };
    let iou_val = read_opt(flags.has_iou, &mut dls)?;
    let golsd_val = read_opt(flags.has_golsd, &mut dls)?;
    let cwd_val = read_opt(flags.has_cwd, &mut dls)?;
    let vfm_val = read_opt(flags.has_vfm_p5, &mut dls)?;
    let vfm_p4_val = read_opt(flags.has_vfm_p4, &mut dls)?;
    let iou_kd_val = read_opt(flags.has_iou_kd, &mut dls)?;

    let (o2m_tv, o2m_items, _, _, mut o2m_ok) = decode_device_loss_values(&o2m_st);
    o2m_ok = o2m_ok && o2m_st[7].is_finite() && o2m_st[7] >= 1.0;
    let o2m_tss = o2m_st[7].max(1.0);
    let (o2o_tv_items, o2o_ok) = match &o2o_st {
        Some(st) => {
            let (tv, it, _, _, ok) = decode_device_loss_values(st);
            (Some((tv, it)), ok)
        }
        None => (None, true),
    };
    let (aux_tv, aux_ok) = match &aux_st {
        Some(st) => (st[0], super::super::aux_head::aux_device_stats_finite(st)),
        None => (0.0, true),
    };
    let (det_kd, kd_ok) = match (&kd_st, &xkd_st) {
        (Some(ks), xs) => {
            let mut ok = ks[2] == 0.0;
            let mut c_val = ks[0] / o2m_tss;
            let mut d_val = ks[1] / o2m_tss;
            if let Some(x) = xs {
                ok = ok && x[2] == 0.0;
                c_val += x[0] / o2m_tss;
                d_val += x[1] / o2m_tss;
            }
            (Some((c_val, d_val)), ok && c_val.is_finite() && d_val.is_finite())
        }
        _ => (None, true),
    };

    let o2m_base_tv = match det_kd {
        Some((c_v, d_v)) => o2m_tv + batch_n as f32 * (c_v + d_v),
        None => o2m_tv,
    };
    let (mut total_val, items) = match o2o_tv_items {
        Some((o_tv, o_it)) => {
            let mix = |a: f32, b: f32| w_m * a + (1.0 - w_m) * b;
            (
                mix(o2m_base_tv, o_tv),
                LossItems {
                    box_: mix(o2m_items.box_, o_it.box_),
                    cls: mix(o2m_items.cls, o_it.cls),
                    dfl: mix(o2m_items.dfl, o_it.dfl),
                },
            )
        }
        None => (o2m_base_tv, o2m_items),
    };
    if flags.has_aux {
        total_val += aux_head_gain * aux_tv;
    }
    let mut extra_ok = true;
    for v in [iou_val, golsd_val, cwd_val, vfm_val, vfm_p4_val, iou_kd_val].into_iter().flatten() {
        if v.is_finite() {
            total_val += v;
        } else {
            extra_ok = false;
        }
    }

    let inv_n = 1.0 / batch_n.max(1) as f32;
    let cwd_item = cwd_val.map(|v| v * inv_n);
    let vfm_item = vfm_val.map(|v| v * inv_n);
    let vfm_p4_item = vfm_p4_val.map(|v| v * inv_n);
    let iou_item = iou_kd_val.map(|v| v * inv_n);
    let kd = (o2m_ok
        && (det_kd.is_some()
            || cwd_item.is_some()
            || vfm_item.is_some()
            || vfm_p4_item.is_some()
            || iou_item.is_some()))
    .then_some(KdReport {
        detector: det_kd,
        cwd: cwd_item,
        vfm: vfm_item,
        vfm_p4: vfm_p4_item,
        iou: iou_item,
    });
    let finite = o2m_ok
        && o2o_ok
        && aux_ok
        && kd_ok
        && extra_ok
        && bn_ok
        && items.is_finite()
        && total_val.is_finite()
        && kd.is_none_or(KdReport::is_finite);
    Ok((items, kd, finite))
}

/// Submit deferred downloads (`probes` + optional batched BN scalar), run speculative backward, drop caller
/// handles via `cleanup`, flush the GPU queue, and return `(pending_probes, bn_finite, grads_res)`.
fn submit_pipelined_backward(
    c: &folo_gpu::GpuContext,
    device: folo_core::Device,
    total: &Tensor,
    scaler: Option<&GradScaler>,
    snapshot: &RunningStats,
    probes: &[&Tensor],
    cleanup: impl FnOnce(),
) -> Result<(Vec<folo_gpu::DeferredDownload>, bool, folo_core::Result<Grads>)> {
    let bn_probe = snapshot.prepare_live_finite_check()?;
    let bn_batched = matches!(&bn_probe, LiveFiniteCheck::DeviceScalar(s) if s.device() == device);
    let mut dl_tensors = probes.to_vec();
    if bn_batched && let LiveFiniteCheck::DeviceScalar(ref s) = bn_probe {
        dl_tensors.push(s);
    }
    let mut pending = folo_gpu::download_many_deferred(c, &dl_tensors)?;
    let grads_res = backward_with_scaler(total, scaler);
    cleanup();
    c.flush();
    let bn_finite = match bn_probe {
        LiveFiniteCheck::Ready(ok) => ok,
        LiveFiniteCheck::DeviceScalar(_) if bn_batched => {
            pending.pop().expect("bn").finish()?.item::<f32>()?.is_finite()
        }
        LiveFiniteCheck::DeviceScalar(s) => s.item::<f32>()?.is_finite(),
    };
    Ok((pending, bn_finite, grads_res))
}

impl Trainer {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_pipelined_step(
        &self,
        c: &folo_gpu::GpuContext,
        inp: StepInputs<'_>,
        teacher_batch: Option<TeacherBatch>,
        student_pyramid: Option<[Tensor; 3]>,
        vfm_inputs: VfmStepInputs,
        cross_out: Option<TeacherOutput>,
        need_kd_asg: bool,
    ) -> Result<StepOutcome> {
        let (o2m_dev, o2m_asg) = encode_detection_loss_device(
            &inp.box_raw,
            &inp.cls_raw,
            &inp.out.anchors,
            inp.targets,
            inp.loss_cfg,
        )?;
        let o2o_dev = inp
            .out
            .o2o
            .as_ref()
            .map(|(b, cl)| -> Result<_> {
                Ok(encode_detection_loss_device(
                    &b.to_dtype(DType::F32)?,
                    &cl.to_dtype(DType::F32)?,
                    &inp.out.anchors,
                    inp.targets,
                    inp.o2o_cfg,
                )?
                .0)
            })
            .transpose()?;
        let aux_dev = super::super::aux_head::encode_aux_device_loss(
            inp.aux_head_out,
            &inp.out.anchors,
            inp.targets,
            inp.loss_cfg,
        )?;
        let inv_tss = if teacher_batch.is_some() && self.cfg.distill.is_some() {
            let _g = folo_core::no_grad();
            Some(o2m_dev.stats.narrow(0, 7, 1)?.squeeze(0)?.recip()?)
        } else {
            None
        };
        let iou_loss = inp
            .iou_raw
            .as_ref()
            .map(|iou_t| {
                folo_gpu::detect::iou_quality_loss(
                    iou_t,
                    &inp.box_raw,
                    &o2m_asg,
                    &o2m_dev.stats,
                    self.cfg.iou_loss_gain,
                )
            })
            .transpose()?;
        let mut golsd_loss: Option<Tensor> = None;
        if inp.loss_cfg.golsd_weight > 0.0 && !inp.aux_box_raw.is_empty() {
            let per_w = inp.loss_cfg.golsd_weight / inp.aux_box_raw.len() as f32;
            for early in &inp.aux_box_raw {
                let lg = folo_gpu::detect::go_lsd_loss(
                    early,
                    &inp.box_raw,
                    &o2m_asg,
                    &o2m_dev.stats,
                    inp.loss_cfg.golsd_temp,
                    per_w,
                )?;
                golsd_loss = Some(match golsd_loss {
                    Some(prev) => prev.add(&lg)?,
                    None => lg,
                });
            }
        }
        let (kd_pair, cross_kd_pair, cwd_loss, iou_kd_loss) =
            match (&teacher_batch, &self.cfg.distill, &inv_tss) {
                (Some(t), Some(d), Some(inv_t)) => {
                    let kd_asg = need_kd_asg.then_some(&o2m_asg);
                    let kd_p = t.loss_device(&inp.box_raw, &inp.cls_raw, inv_t, d, kd_asg)?;
                    let xkd_p =
                        cross_out.as_ref().map(|co| t.cross_loss_device(co, inv_t, d, kd_asg)).transpose()?;
                    let cwd_l = match (&student_pyramid, t.pyramid()) {
                        (Some(sp), Some(tp)) if d.cwd_gain > 0.0 => {
                            Some(crate::loss::distill::cwd_loss(sp, tp, d.cwd_temperature, d.cwd_gain)?)
                        }
                        _ => None,
                    };
                    let iou_kd_l = match (&inp.iou_raw, d.iou_gain > 0.0) {
                        (Some(iou_t), true) => t.iou_loss_device(iou_t, inv_t, d)?,
                        _ => None,
                    };
                    (Some(kd_p), xkd_p, cwd_l, iou_kd_l)
                }
                _ => (None, None, None, None),
            };
        let (vfm_p5_loss, vfm_p4_loss) = vfm_inputs.eval_losses(self.cfg.distill.as_ref(), true)?;
        drop((
            o2m_asg,
            inv_tss,
            teacher_batch,
            student_pyramid,
            vfm_inputs,
            cross_out,
            inp.iou_raw,
            inp.aux_box_raw,
            inp.box_raw,
            inp.cls_raw,
        ));

        let w_m = o2m_weight(inp.e, self.cfg.epochs);
        let mut o2m_plus_kd = o2m_dev.total.clone();
        if let Some((kd_t, _)) = &kd_pair {
            let kd_sum = match &cross_kd_pair {
                Some((xkd_t, _)) => kd_t.add(xkd_t)?,
                None => kd_t.clone(),
            };
            o2m_plus_kd = o2m_plus_kd.add(&kd_sum)?;
        }
        let mut total = match &o2o_dev {
            Some(o) => o2m_plus_kd.mul_scalar(w_m)?.add(&o.total.mul_scalar(1.0 - w_m)?)?,
            None => o2m_plus_kd,
        };
        if let Some(a) = &aux_dev {
            total = total.add(&a.total.mul_scalar(self.cfg.aux_head_gain)?)?;
        }
        for term in [&iou_loss, &golsd_loss, &cwd_loss, &vfm_p5_loss, &vfm_p4_loss, &iou_kd_loss]
            .into_iter()
            .flatten()
        {
            total = total.add(term)?;
        }

        let mut probes: Vec<&Tensor> = Vec::with_capacity(11);
        probes.push(&o2m_dev.stats);
        o2o_dev.as_ref().inspect(|o| probes.push(&o.stats));
        aux_dev.as_ref().inspect(|a| probes.push(&a.stats));
        kd_pair.as_ref().inspect(|(_, st)| probes.push(st));
        cross_kd_pair.as_ref().inspect(|(_, st)| probes.push(st));
        for term in [&iou_loss, &golsd_loss, &cwd_loss, &vfm_p5_loss, &vfm_p4_loss, &iou_kd_loss]
            .into_iter()
            .flatten()
        {
            probes.push(term);
        }
        let flags = PipelinedFlags {
            has_o2o: o2o_dev.is_some(),
            has_aux: aux_dev.is_some(),
            has_kd: kd_pair.is_some(),
            has_xkd: cross_kd_pair.is_some(),
            has_iou: iou_loss.is_some(),
            has_golsd: golsd_loss.is_some(),
            has_cwd: cwd_loss.is_some(),
            has_vfm_p5: vfm_p5_loss.is_some(),
            has_vfm_p4: vfm_p4_loss.is_some(),
            has_iou_kd: iou_kd_loss.is_some(),
        };
        let mut cleanup = Some(inp.out);
        let (pending, bn_ok, grads_res) = submit_pipelined_backward(
            c,
            self.device,
            &total,
            self.scaler.as_ref(),
            inp.snapshot,
            &probes,
            || drop(cleanup.take()),
        )?;
        drop((
            total,
            o2m_dev,
            o2o_dev,
            aux_dev,
            kd_pair,
            cross_kd_pair,
            iou_loss,
            golsd_loss,
            cwd_loss,
            vfm_p5_loss,
            vfm_p4_loss,
            iou_kd_loss,
        ));
        let (items, kd, finite) =
            unpack_pipelined_probes(pending, &flags, w_m, self.cfg.aux_head_gain, inp.n, bn_ok)?;
        Ok(StepOutcome {
            finite,
            items,
            kd,
            wiou_means: (None, None),
            grads: finite.then_some(grads_res).transpose()?,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_standard_step(
        &self,
        ctx: Option<&folo_gpu::GpuContext>,
        inp: StepInputs<'_>,
        teacher_batch: Option<TeacherBatch>,
        student_pyramid: Option<[Tensor; 3]>,
        vfm_inputs: VfmStepInputs,
        cross_out: Option<TeacherOutput>,
        need_kd_asg: bool,
    ) -> Result<StepOutcome> {
        let need_golsd = inp.loss_cfg.golsd_weight > 0.0 && !inp.aux_box_raw.is_empty();
        let (mut loss, mut kd_asg) = detection_loss_for_distill_with_wiou_mean(
            &inp.box_raw,
            &inp.cls_raw,
            &inp.out.anchors,
            inp.targets,
            inp.loss_cfg,
            need_kd_asg || inp.iou_raw.is_some() || need_golsd,
            self.wiou_iou_mean,
        )?;
        let to_host_asg = |asg: &mut Option<DistillAssignment>| -> Result<()> {
            if let Some(a @ DistillAssignment::Device(_)) = asg.as_ref() {
                let h =
                    a.as_host(inp.n, inp.out.num_anchors(), inp.out.num_classes, inp.targets)?.into_owned();
                *asg = Some(DistillAssignment::Host(h));
            }
            Ok(())
        };
        let mut aux_loss: Option<Tensor> = None;
        if (inp.iou_raw.is_some() || need_golsd) && loss.is_finite() && kd_asg.is_some() {
            let need_host = need_kd_asg && teacher_batch.as_ref().is_some_and(TeacherBatch::is_host_targets);
            if need_host {
                to_host_asg(&mut kd_asg)?;
            }
            let host = kd_asg.as_ref().unwrap().as_host(
                inp.n,
                inp.out.num_anchors(),
                inp.out.num_classes,
                inp.targets,
            )?;
            if let Some(iou_t) = &inp.iou_raw {
                aux_loss = Some(crate::model::v2::iou_quality_loss(
                    &iou_t.to_dtype(DType::F32)?,
                    &inp.box_raw,
                    &inp.out.anchors,
                    host.as_ref(),
                    inp.out.reg_max,
                    self.cfg.iou_loss_gain,
                )?);
            }
            if need_golsd {
                let per_w = inp.loss_cfg.golsd_weight / inp.aux_box_raw.len() as f32;
                for early in &inp.aux_box_raw {
                    let lg = go_lsd_loss_for_assignment(
                        early,
                        &inp.box_raw,
                        host.as_ref(),
                        inp.out.reg_max,
                        inp.loss_cfg.golsd_temp,
                        per_w,
                    )?;
                    aux_loss = Some(match aux_loss {
                        Some(prev) => prev.add(&lg)?,
                        None => lg,
                    });
                }
            }
        }
        let iou_loss = aux_loss;
        let (kd, cwd_loss_t, iou_kd_loss_t) = match (&teacher_batch, &self.cfg.distill) {
            (Some(t), Some(d)) if loss.is_finite() => {
                if need_kd_asg && t.is_host_targets() {
                    to_host_asg(&mut kd_asg)?;
                }
                let mut dl = t.loss(
                    &inp.box_raw,
                    &inp.cls_raw,
                    &inp.out.anchors,
                    loss.target_score_sum,
                    d,
                    need_kd_asg.then_some(kd_asg.as_ref()).flatten(),
                )?;
                if let Some(co) = &cross_out {
                    let xdl = t.cross_loss(
                        co,
                        &inp.out.anchors,
                        loss.target_score_sum,
                        d,
                        need_kd_asg.then_some(kd_asg.as_ref()).flatten(),
                    )?;
                    dl.total = dl.total.add(&xdl.total)?;
                    dl.cls += xdl.cls;
                    dl.dfl += xdl.dfl;
                }
                let cwd_l = match (&student_pyramid, t.pyramid()) {
                    (Some(sp), Some(tp)) if d.cwd_gain > 0.0 => {
                        Some(crate::loss::distill::cwd_loss(sp, tp, d.cwd_temperature, d.cwd_gain)?)
                    }
                    _ => None,
                };
                let iou_kd_l = match (&inp.iou_raw, d.iou_gain > 0.0) {
                    (Some(iou_t), true) => t.iou_loss(iou_t, loss.target_score_sum, d)?,
                    _ => None,
                };
                (Some(dl), cwd_l, iou_kd_l)
            }
            _ => (None, None, None),
        };
        let (vfm_loss_t, vfm_p4_loss_t) =
            vfm_inputs.eval_losses(self.cfg.distill.as_ref(), loss.is_finite())?;
        drop((
            kd_asg,
            teacher_batch,
            student_pyramid,
            vfm_inputs,
            cross_out,
            inp.iou_raw,
            inp.aux_box_raw,
            inp.box_raw,
            inp.cls_raw,
        ));
        let aux_head_loss = inp
            .aux_head_out
            .map(|(ab, ac)| {
                detection_loss_with_wiou_mean(
                    &ab,
                    &ac,
                    &inp.out.anchors,
                    inp.targets,
                    inp.loss_cfg,
                    self.wiou_iou_mean,
                )
            })
            .transpose()?;
        let o2o = inp
            .out
            .o2o
            .as_ref()
            .map(|(b, c)| {
                detection_loss_with_wiou_mean(
                    &b.to_dtype(DType::F32)?,
                    &c.to_dtype(DType::F32)?,
                    &inp.out.anchors,
                    inp.targets,
                    inp.o2o_cfg,
                    self.wiou_iou_mean_o2o,
                )
            })
            .transpose()?;
        loss = step_loss(
            loss,
            kd.as_ref(),
            o2o.as_ref().map(|o| (o, o2m_weight(inp.e, self.cfg.epochs))),
            inp.n,
        )?;
        let aux_ok = match aux_head_loss {
            Some(al) if al.is_finite() => {
                loss.total = loss.total.add(&al.total.mul_scalar(self.cfg.aux_head_gain)?)?;
                loss.total_value += self.cfg.aux_head_gain * al.total_value;
                true
            }
            Some(_) => false,
            None => true,
        };
        let bn_probe = inp.snapshot.prepare_live_finite_check()?;
        let (iou_val, cwd_val, vfm_val, vfm_p4_val, iou_kd_val, bn_finite) = {
            let bn_dev = match &bn_probe {
                LiveFiniteCheck::DeviceScalar(s) if s.device() == self.device => Some(s),
                _ => None,
            };
            let aux_opts = [
                iou_loss.as_ref(),
                cwd_loss_t.as_ref(),
                vfm_loss_t.as_ref(),
                vfm_p4_loss_t.as_ref(),
                iou_kd_loss_t.as_ref(),
            ];
            let mut batch_dl: Vec<&Tensor> = Vec::with_capacity(6);
            let mut aux_idx = [None; 5];
            let mut bn_idx = None;
            if ctx.is_some() {
                for (slot, opt) in aux_idx.iter_mut().zip(aux_opts) {
                    if let Some(l) = opt
                        && l.device() == self.device
                    {
                        *slot = Some(batch_dl.len());
                        batch_dl.push(l);
                    }
                }
                if let Some(s) = bn_dev
                    && !batch_dl.is_empty()
                {
                    bn_idx = Some(batch_dl.len());
                    batch_dl.push(s);
                }
            }
            let host = if let (Some(c), true) = (ctx, !batch_dl.is_empty()) {
                folo_gpu::download_many(c, &batch_dl)?
            } else {
                Vec::new()
            };
            let read_aux = |idx: Option<usize>, opt: Option<&Tensor>| -> Result<Option<f32>> {
                match (idx, opt) {
                    (Some(i), _) => Ok(Some(host[i].item::<f32>()?)),
                    (None, Some(l)) => Ok(Some(l.item::<f32>()?)),
                    (None, None) => Ok(None),
                }
            };
            let bn_ok = match (bn_idx, bn_probe) {
                (Some(i), _) => host[i].item::<f32>()?.is_finite(),
                (None, LiveFiniteCheck::Ready(ok)) => ok,
                (None, LiveFiniteCheck::DeviceScalar(s)) => s.item::<f32>()?.is_finite(),
            };
            (
                read_aux(aux_idx[0], aux_opts[0])?,
                read_aux(aux_idx[1], aux_opts[1])?,
                read_aux(aux_idx[2], aux_opts[2])?,
                read_aux(aux_idx[3], aux_opts[3])?,
                read_aux(aux_idx[4], aux_opts[4])?,
                bn_ok,
            )
        };
        let mut extra_ok = true;
        for (term, val) in [
            (iou_loss, iou_val),
            (cwd_loss_t, cwd_val),
            (vfm_loss_t, vfm_val),
            (vfm_p4_loss_t, vfm_p4_val),
            (iou_kd_loss_t, iou_kd_val),
        ] {
            match (term, val) {
                (Some(t), Some(v)) if v.is_finite() => {
                    loss.total = loss.total.add(&t)?;
                    loss.total_value += v;
                }
                (Some(_), _) => extra_ok = false,
                (None, _) => {}
            }
        }
        let inv_n = 1.0 / inp.n.max(1) as f32;
        let cwd_item = cwd_val.map(|v| v * inv_n);
        let vfm_item = vfm_val.map(|v| v * inv_n);
        let vfm_p4_item = vfm_p4_val.map(|v| v * inv_n);
        let iou_item = iou_kd_val.map(|v| v * inv_n);
        let kd = (kd.is_some()
            || cwd_item.is_some()
            || vfm_item.is_some()
            || vfm_p4_item.is_some()
            || iou_item.is_some())
        .then(|| KdReport {
            detector: kd.map(|k| (k.cls, k.dfl)),
            cwd: cwd_item,
            vfm: vfm_item,
            vfm_p4: vfm_p4_item,
            iou: iou_item,
        });
        let finite =
            loss.is_finite() && kd.is_none_or(KdReport::is_finite) && extra_ok && aux_ok && bn_finite;
        let grads = finite.then(|| backward_with_scaler(&loss.total, self.scaler.as_ref())).transpose()?;
        let (items, wiou_means) = (loss.items, (loss.mean_iou_loss, loss.mean_iou_loss_o2o));
        drop((loss, inp.out));
        Ok(StepOutcome { finite, items, kd, wiou_means, grads })
    }
}
