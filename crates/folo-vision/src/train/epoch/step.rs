//! Single-batch loss, distillation, finiteness checks, and backward execution for [`Trainer`].

use folo_core::{DType, Grads, Tensor};
use folo_nn::{GradScaler, LiveFiniteCheck, RunningStats};

use super::super::distill_step::{KdReport, VfmStepInputs};
use crate::error::Result;
use crate::loss::{
    DistillAssignment, DistillConfig, ImageTargets, LossConfig, LossItems, TrainingAssignment,
    decode_device_loss_values, detection_loss_for_distill_with_wiou_mean, detection_loss_with_wiou_mean,
    encode_detection_loss_device, go_lsd_loss_for_assignment, loss_head_inputs, o2m_weight, step_loss,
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
    pub(super) sparse_aux: Vec<(Tensor, Tensor, Option<Tensor>)>,
    pub(super) sparse_cdn_loss: Option<Tensor>,
    pub(super) out: HeadOutput,
    pub(super) targets: &'a [ImageTargets],
    pub(super) loss_cfg: &'a LossConfig,
    pub(super) distill: Option<&'a DistillConfig>,
    pub(super) o2o_cfg: &'a LossConfig,
    pub(super) snapshot: &'a RunningStats,
}

impl StepInputs<'_> {
    pub(super) fn can_pipe(
        &self,
        device: folo_core::Device,
        teacher: Option<&TeacherBatch>,
        cross: Option<&TeacherOutput>,
    ) -> bool {
        let on_device = |t: &Tensor| t.device() == device;
        let supported = |b: &Tensor, c: &Tensor, cfg: &LossConfig| {
            on_device(b) && on_device(c) && crate::loss::device_loss_supported(b, cfg)
        };
        teacher.is_none_or(|t| !t.is_host_targets())
            && cross.is_none_or(|co| on_device(&co.box_raw) && on_device(&co.cls_raw))
            && self.iou_raw.as_ref().is_none_or(on_device)
            && self.aux_box_raw.iter().all(on_device)
            && supported(&self.box_raw, &self.cls_raw, self.loss_cfg)
            && self.aux_head_out.as_ref().is_none_or(|(b, c)| supported(b, c, self.loss_cfg))
            && self
                .sparse_aux
                .iter()
                .all(|(b, c, i)| supported(b, c, self.loss_cfg) && i.as_ref().is_none_or(on_device))
            && self.sparse_cdn_loss.as_ref().is_none_or(on_device)
            && self.out.o2o.as_ref().is_none_or(|(b, c)| supported(b, c, self.o2o_cfg))
    }
}

pub(super) struct StepOutcome {
    pub(super) finite: bool,
    pub(super) items: LossItems,
    pub(super) kd: Option<KdReport>,
    pub(super) wiou_means: (Option<f32>, Option<f32>),
    pub(super) grads: Option<Grads>,
}

/// Gradients of the (loss-scaled) `total`. Every step builds its own graph and walks it once, so the walk
/// consumes it: each activation returns to the buffer pool as soon as its gradient is computed, and the gradients
/// that follow reuse it. Callers drop the head outputs first, since a live tensor would keep its storage.
pub(super) fn backward_with_scaler(total: Tensor, scaler: Option<&GradScaler>) -> folo_core::Result<Grads> {
    let root = match scaler {
        Some(sc) => total.mul_scalar(sc.scale() as f32)?,
        None => total,
    };
    root.backward_consuming()
}

struct PipelinedFlags {
    has_o2o: bool,
    has_aux: bool,
    sparse_aux_count: usize,
    has_kd: bool,
    has_xkd: bool,
    extras: [bool; 10],
}

fn unpack_pipelined_probes(
    pending: Vec<folo_gpu::DeferredDownload>,
    flags: &PipelinedFlags,
    w_m: f32,
    aux_head_gain: f32,
    sparse_aux_gain: f32,
    batch_n: usize,
    bn_ok: bool,
) -> Result<(LossItems, Option<KdReport>, bool)> {
    let mut dls = pending.into_iter().map(|d| d.finish()).collect::<folo_core::Result<Vec<_>>>()?.into_iter();
    let mut next_vec = |present: bool| -> Result<Option<Vec<f32>>> {
        Ok(present.then(|| dls.next().expect("stats").to_vec::<f32>()).transpose()?)
    };
    let o2m_st = next_vec(true)?.expect("o2m stats");
    let o2o_st = next_vec(flags.has_o2o)?;
    let aux_st = next_vec(flags.has_aux)?;
    let mut sparse_aux_sts = Vec::with_capacity(flags.sparse_aux_count);
    for _ in 0..flags.sparse_aux_count {
        sparse_aux_sts.push(next_vec(true)?.expect("sparse aux stats"));
    }
    let kd_st = next_vec(flags.has_kd)?;
    let xkd_st = next_vec(flags.has_xkd)?;
    let mut extra_vals = [None; 10];
    for (slot, &present) in extra_vals.iter_mut().zip(&flags.extras) {
        if present {
            *slot = Some(dls.next().expect("probe").item::<f32>()?);
        }
    }
    let [_, _, cwd, p5v, p4v, p3v, relv, iou_kd, _, _] = extra_vals;
    let kd_vals = [cwd, p5v, p4v, p3v, relv, iou_kd];

    let (o2m_tv, o2m_items, _, _, mut o2m_ok) = decode_device_loss_values(&o2m_st);
    o2m_ok = o2m_ok && o2m_st[7].is_finite() && o2m_st[7] >= 1.0;
    let o2m_tss = o2m_st[7].max(1.0);
    let (o2o_tv_items, o2o_ok) = o2o_st.as_deref().map_or((None, true), |st| {
        let (tv, it, _, _, ok) = decode_device_loss_values(st);
        (Some((tv, it)), ok)
    });
    let (aux_tv, aux_ok) = aux_st
        .as_deref()
        .map_or((0.0, true), |st| (st[0], super::super::aux_head::aux_device_stats_finite(st)));
    let mut sparse_aux_ok = true;
    let mut sparse_aux_tv = 0.0f32;
    if !sparse_aux_sts.is_empty() {
        let per_w = sparse_aux_gain / sparse_aux_sts.len() as f32;
        for st in &sparse_aux_sts {
            if super::super::aux_head::aux_device_stats_finite(st) {
                sparse_aux_tv += per_w * st[0];
            } else {
                sparse_aux_ok = false;
            }
        }
    }
    let (det_kd, kd_ok) = match (&kd_st, &xkd_st) {
        (Some(ks), xs) => {
            let (mut ok, mut c_val, mut d_val) = (ks[2] == 0.0, ks[0] / o2m_tss, ks[1] / o2m_tss);
            if let Some(x) = xs {
                (ok, c_val, d_val) = (ok && x[2] == 0.0, c_val + x[0] / o2m_tss, d_val + x[1] / o2m_tss);
            }
            (Some((c_val, d_val)), ok && c_val.is_finite() && d_val.is_finite())
        }
        _ => (None, true),
    };

    let o2m_base_tv = o2m_tv + det_kd.map_or(0.0, |(c, d)| batch_n as f32 * (c + d));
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
    total_val += sparse_aux_tv;
    let mut extra_ok = true;
    for v in extra_vals.into_iter().flatten() {
        if v.is_finite() {
            total_val += v;
        } else {
            extra_ok = false;
        }
    }

    let kd = build_kd_report(det_kd, kd_vals, batch_n, o2m_ok);
    let finite = o2m_ok
        && o2o_ok
        && aux_ok
        && sparse_aux_ok
        && kd_ok
        && extra_ok
        && bn_ok
        && items.is_finite()
        && total_val.is_finite()
        && kd.is_none_or(KdReport::is_finite);
    Ok((items, kd, finite))
}

fn build_kd_report(
    detector: Option<(f32, f32)>,
    raw: [Option<f32>; 6],
    batch_n: usize,
    ok: bool,
) -> Option<KdReport> {
    if !ok || (detector.is_none() && raw.iter().all(Option::is_none)) {
        return None;
    }
    let inv_n = 1.0 / batch_n.max(1) as f32;
    let [cwd, vfm, vfm_p4, vfm_p3, vfm_rel, iou] = raw.map(|v| v.map(|x| x * inv_n));
    Some(KdReport { detector, cwd, vfm, vfm_p4, vfm_p3, vfm_rel, iou })
}

fn eval_cwd_loss(
    student_pyramid: Option<&[Tensor; 3]>,
    teacher_pyramid: Option<&[Tensor; 3]>,
    d: &crate::loss::DistillConfig,
) -> Result<Option<Tensor>> {
    match (student_pyramid, teacher_pyramid) {
        (Some(sp), Some(tp)) if d.cwd_gain > 0.0 => {
            Ok(Some(crate::loss::distill::cwd_loss(sp, tp, d.cwd_temperature, d.cwd_gain)?))
        }
        _ => Ok(None),
    }
}

fn add_opt_loss(acc: &mut Option<Tensor>, term: Tensor) -> Result<()> {
    *acc = Some(match acc.take() {
        Some(prev) => prev.add(&term)?,
        None => term,
    });
    Ok(())
}

impl StepInputs<'_> {
    // Keep separate probes for the pipeline. The standard step reports their sum.
    fn device_aux_losses(
        &self,
        assignment: &folo_gpu::detect::Assignment,
        stats: &Tensor,
        iou_gain: f32,
    ) -> Result<(Option<Tensor>, Option<Tensor>)> {
        let iou = self
            .iou_raw
            .as_ref()
            .map(|t| folo_gpu::detect::iou_quality_loss(t, &self.box_raw, assignment, stats, iou_gain))
            .transpose()?;
        let mut golsd = None;
        if self.loss_cfg.golsd_weight > 0.0 && !self.aux_box_raw.is_empty() {
            let per_w = self.loss_cfg.golsd_weight / self.aux_box_raw.len() as f32;
            for early in &self.aux_box_raw {
                let term = folo_gpu::detect::go_lsd_loss(
                    early,
                    &self.box_raw,
                    assignment,
                    stats,
                    self.loss_cfg.golsd_temp,
                    per_w,
                )?;
                add_opt_loss(&mut golsd, term)?;
            }
        }
        Ok((iou, golsd))
    }

    pub(super) fn standard_aux_loss(
        &self,
        asg: &TrainingAssignment,
        iou_gain: f32,
    ) -> Result<Option<Tensor>> {
        match asg {
            TrainingAssignment::Device { assignment, stats } => {
                let (mut loss, golsd) = self.device_aux_losses(assignment, stats, iou_gain)?;
                if let Some(term) = golsd {
                    add_opt_loss(&mut loss, term)?;
                }
                Ok(loss)
            }
            TrainingAssignment::Host(host) => {
                let mut loss = None;
                if let Some(iou_t) = &self.iou_raw {
                    loss = Some(crate::model::v2::iou_quality_loss(
                        &iou_t.to_dtype(DType::F32)?,
                        &self.box_raw,
                        &self.out.anchors,
                        host,
                        self.out.reg_max,
                        iou_gain,
                    )?);
                }
                if self.loss_cfg.golsd_weight > 0.0 && !self.aux_box_raw.is_empty() {
                    let per_w = self.loss_cfg.golsd_weight / self.aux_box_raw.len() as f32;
                    for early in &self.aux_box_raw {
                        let term = go_lsd_loss_for_assignment(
                            early,
                            &self.box_raw,
                            host,
                            self.out.reg_max,
                            self.loss_cfg.golsd_temp,
                            per_w,
                        )?;
                        add_opt_loss(&mut loss, term)?;
                    }
                }
                Ok(loss)
            }
        }
    }
}

/// Encode the deferred `probes` and BatchNorm finiteness readbacks, then the backward pass of `total` (consuming
/// its graph), flush the GPU queue, and return `(pending_probes, bn_finite, grads_res)`.
fn submit_pipelined_backward(
    c: &folo_gpu::GpuContext,
    device: folo_core::Device,
    total: Tensor,
    scaler: Option<&GradScaler>,
    snapshot: &RunningStats,
    probes: &[&Tensor],
) -> Result<(Vec<folo_gpu::DeferredDownload>, bool, folo_core::Result<Grads>)> {
    let bn_probe = snapshot.prepare_live_finite_check()?;
    let bn_batched = matches!(&bn_probe, LiveFiniteCheck::DeviceScalar(s) if s.device() == device);
    let mut dl_tensors = probes.to_vec();
    if bn_batched && let LiveFiniteCheck::DeviceScalar(ref s) = bn_probe {
        dl_tensors.push(s);
    }
    let mut pending = folo_gpu::download_many_deferred(c, &dl_tensors)?;
    let grads_res = backward_with_scaler(total, scaler);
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
        mut inp: StepInputs<'_>,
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
            .map(|(b, c)| encode_detection_loss_device(b, c, &inp.out.anchors, inp.targets, inp.o2o_cfg))
            .transpose()?
            .map(|(loss, _)| loss);
        let aux_dev = super::super::aux_head::encode_aux_device_loss(
            inp.aux_head_out.take(),
            &inp.out.anchors,
            inp.targets,
            inp.loss_cfg,
        )?;
        let mut sparse_aux_devs = Vec::with_capacity(inp.sparse_aux.len());
        let mut sparse_aux_iou_loss = None;
        if !inp.sparse_aux.is_empty() && self.cfg.sparse_aux_gain > 0.0 {
            let per_w = self.cfg.sparse_aux_gain / inp.sparse_aux.len() as f32;
            for (ab, ac, ai) in std::mem::take(&mut inp.sparse_aux) {
                let (dev_l, asg_l) =
                    encode_detection_loss_device(&ab, &ac, &inp.out.anchors, inp.targets, inp.loss_cfg)?;
                if let Some(ai_t) = ai {
                    let term = folo_gpu::detect::iou_quality_loss(
                        &ai_t,
                        &ab,
                        &asg_l,
                        &dev_l.stats,
                        per_w * self.cfg.iou_loss_gain,
                    )?;
                    add_opt_loss(&mut sparse_aux_iou_loss, term)?;
                }
                sparse_aux_devs.push(dev_l);
            }
        }
        let sparse_cdn_loss = inp.sparse_cdn_loss.take();
        let inv_tss = (teacher_batch.is_some() && inp.distill.is_some())
            .then(|| {
                let _g = folo_core::no_grad();
                o2m_dev.stats.narrow(0, 7, 1)?.squeeze(0)?.recip()
            })
            .transpose()?;
        let (iou_loss, golsd_loss) =
            inp.device_aux_losses(&o2m_asg, &o2m_dev.stats, self.cfg.iou_loss_gain)?;
        let (kd_pair, cross_kd_pair, cwd_loss, iou_kd_loss) = match (&teacher_batch, inp.distill, &inv_tss) {
            (Some(t), Some(d), Some(inv_t)) => {
                let kd_asg = need_kd_asg.then_some(&o2m_asg);
                let kd_p = t.loss_device(&inp.box_raw, &inp.cls_raw, inv_t, d, kd_asg)?;
                let xkd_p =
                    cross_out.as_ref().map(|co| t.cross_loss_device(co, inv_t, d, kd_asg)).transpose()?;
                let cwd_l = eval_cwd_loss(student_pyramid.as_ref(), t.pyramid(), d)?;
                let iou_kd_l = inp
                    .iou_raw
                    .as_ref()
                    .filter(|_| d.iou_gain > 0.0)
                    .map(|it| t.iou_loss_device(it, inv_t, d))
                    .transpose()?
                    .flatten();
                (Some(kd_p), xkd_p, cwd_l, iou_kd_l)
            }
            _ => (None, None, None, None),
        };
        let [p5, p4, p3, rel] = vfm_inputs.eval_losses(inp.distill, true)?;
        drop((o2m_asg, inv_tss, teacher_batch, student_pyramid, vfm_inputs, cross_out));
        drop((inp.iou_raw, inp.aux_box_raw, inp.box_raw, inp.cls_raw));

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
        if !sparse_aux_devs.is_empty() {
            let per_w = self.cfg.sparse_aux_gain / sparse_aux_devs.len() as f32;
            for sa in &sparse_aux_devs {
                total = total.add(&sa.total.mul_scalar(per_w)?)?;
            }
        }
        let extras = [
            &iou_loss,
            &golsd_loss,
            &cwd_loss,
            &p5,
            &p4,
            &p3,
            &rel,
            &iou_kd_loss,
            &sparse_aux_iou_loss,
            &sparse_cdn_loss,
        ];
        for term in extras.into_iter().flatten() {
            total = total.add(term)?;
        }

        let mut probes: Vec<&Tensor> = Vec::with_capacity(15 + sparse_aux_devs.len());
        probes.push(&o2m_dev.stats);
        o2o_dev.as_ref().inspect(|o| probes.push(&o.stats));
        aux_dev.as_ref().inspect(|a| probes.push(&a.stats));
        for sa in &sparse_aux_devs {
            probes.push(&sa.stats);
        }
        kd_pair.as_ref().inspect(|(_, st)| probes.push(st));
        cross_kd_pair.as_ref().inspect(|(_, st)| probes.push(st));
        probes.extend(extras.into_iter().flatten());
        let flags = PipelinedFlags {
            has_o2o: o2o_dev.is_some(),
            has_aux: aux_dev.is_some(),
            sparse_aux_count: sparse_aux_devs.len(),
            has_kd: kd_pair.is_some(),
            has_xkd: cross_kd_pair.is_some(),
            extras: extras.map(Option::is_some),
        };
        drop(inp.out);
        let (pending, bn_ok, grads_res) =
            submit_pipelined_backward(c, self.device, total, self.scaler.as_ref(), inp.snapshot, &probes)?;
        drop((o2m_dev, o2o_dev, aux_dev, sparse_aux_devs, kd_pair, cross_kd_pair));
        drop((
            iou_loss,
            golsd_loss,
            cwd_loss,
            p5,
            p4,
            p3,
            rel,
            iou_kd_loss,
            sparse_aux_iou_loss,
            sparse_cdn_loss,
        ));
        let (items, kd, finite) = unpack_pipelined_probes(
            pending,
            &flags,
            w_m,
            self.cfg.aux_head_gain,
            self.cfg.sparse_aux_gain,
            inp.n,
            bn_ok,
        )?;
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
        let (mut loss, assignment) = detection_loss_for_distill_with_wiou_mean(
            &inp.box_raw,
            &inp.cls_raw,
            &inp.out.anchors,
            inp.targets,
            inp.loss_cfg,
            need_kd_asg || inp.iou_raw.is_some() || need_golsd,
            self.wiou_iou_mean,
        )?;
        let aux_loss = match &assignment {
            Some(a) if loss.is_finite() && (inp.iou_raw.is_some() || need_golsd) => {
                inp.standard_aux_loss(a, self.cfg.iou_loss_gain)?
            }
            _ => None,
        };
        let mut kd_asg = assignment.filter(|_| need_kd_asg).map(TrainingAssignment::into_distill);
        let (kd, cwd_loss_t, iou_kd_loss_t) = match (&teacher_batch, inp.distill) {
            (Some(t), Some(d)) if loss.is_finite() => {
                if t.is_host_targets()
                    && let Some(a @ DistillAssignment::Device(_)) = &kd_asg
                {
                    let h = a.as_host(
                        inp.n,
                        inp.out.num_anchors(),
                        inp.out.num_classes,
                        inp.targets,
                        inp.loss_cfg.pseudo_ignore_below,
                    )?;
                    kd_asg = Some(DistillAssignment::Host(h.into_owned()));
                }
                let mut dl = t.loss(
                    &inp.box_raw,
                    &inp.cls_raw,
                    &inp.out.anchors,
                    loss.target_score_sum,
                    d,
                    kd_asg.as_ref(),
                )?;
                if let Some(co) = &cross_out {
                    let xdl =
                        t.cross_loss(co, &inp.out.anchors, loss.target_score_sum, d, kd_asg.as_ref())?;
                    dl.total = dl.total.add(&xdl.total)?;
                    dl.cls += xdl.cls;
                    dl.dfl += xdl.dfl;
                }
                let cwd_l = eval_cwd_loss(student_pyramid.as_ref(), t.pyramid(), d)?;
                let iou_kd_l = match (&inp.iou_raw, d.iou_gain > 0.0) {
                    (Some(iou_t), true) => t.iou_loss(iou_t, loss.target_score_sum, d)?,
                    _ => None,
                };
                (Some(dl), cwd_l, iou_kd_l)
            }
            _ => (None, None, None),
        };
        let [p5, p4, p3, rel] = vfm_inputs.eval_losses(inp.distill, loss.is_finite())?;
        drop((kd_asg, teacher_batch, student_pyramid, vfm_inputs, cross_out));
        drop((inp.iou_raw, inp.aux_box_raw, inp.box_raw, inp.cls_raw));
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
        let mut sparse_aux_ok = true;
        let mut sparse_aux_losses = Vec::with_capacity(inp.sparse_aux.len());
        let mut sparse_aux_iou_loss = None;
        if !inp.sparse_aux.is_empty() && self.cfg.sparse_aux_gain > 0.0 {
            let per_w = self.cfg.sparse_aux_gain / inp.sparse_aux.len() as f32;
            for (ab, ac, ai) in inp.sparse_aux {
                let (sl, asg_l) = detection_loss_for_distill_with_wiou_mean(
                    &ab,
                    &ac,
                    &inp.out.anchors,
                    inp.targets,
                    inp.loss_cfg,
                    ai.is_some(),
                    self.wiou_iou_mean,
                )?;
                if sl.is_finite() {
                    if let (Some(ai_t), Some(a)) = (ai, asg_l) {
                        let term = match &a {
                            TrainingAssignment::Device { assignment, stats } => {
                                folo_gpu::detect::iou_quality_loss(
                                    &ai_t,
                                    &ab,
                                    assignment,
                                    stats,
                                    per_w * self.cfg.iou_loss_gain,
                                )?
                            }
                            TrainingAssignment::Host(host) => crate::model::v2::iou_quality_loss(
                                &ai_t.to_dtype(DType::F32)?,
                                &ab,
                                &inp.out.anchors,
                                host,
                                inp.out.reg_max,
                                per_w * self.cfg.iou_loss_gain,
                            )?,
                        };
                        add_opt_loss(&mut sparse_aux_iou_loss, term)?;
                    }
                    sparse_aux_losses.push((sl, per_w));
                } else {
                    sparse_aux_ok = false;
                }
            }
        }
        let sparse_cdn_loss = inp.sparse_cdn_loss;
        let o2o = inp
            .out
            .o2o
            .as_ref()
            .map(|(b, c)| {
                let (b, c) = loss_head_inputs(b, c, inp.o2o_cfg, false)?;
                detection_loss_with_wiou_mean(
                    &b,
                    &c,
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
        for (sl, per_w) in sparse_aux_losses {
            loss.total = loss.total.add(&sl.total.mul_scalar(per_w)?)?;
            loss.total_value += per_w * sl.total_value;
        }
        let bn_probe = inp.snapshot.prepare_live_finite_check()?;
        let extras =
            [aux_loss, cwd_loss_t, p5, p4, p3, rel, iou_kd_loss_t, sparse_aux_iou_loss, sparse_cdn_loss];
        let (aux_vals, bn_finite) = {
            let bn_dev = match &bn_probe {
                LiveFiniteCheck::DeviceScalar(s) if s.device() == self.device => Some(s),
                _ => None,
            };
            let mut batch_dl: Vec<&Tensor> = Vec::with_capacity(10);
            let mut aux_idx = [None; 9];
            let mut bn_idx = None;
            if ctx.is_some() {
                for (slot, opt) in aux_idx.iter_mut().zip(&extras) {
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
            let host = match (ctx, batch_dl.is_empty()) {
                (Some(c), false) => folo_gpu::download_many(c, &batch_dl)?,
                _ => Vec::new(),
            };
            let mut vals = [None; 9];
            for (v, (idx, opt)) in vals.iter_mut().zip(aux_idx.into_iter().zip(&extras)) {
                *v = match (idx, opt) {
                    (Some(i), _) => Some(host[i].item::<f32>()?),
                    (None, Some(l)) => Some(l.item::<f32>()?),
                    (None, None) => None,
                };
            }
            let bn_ok = match (bn_idx, bn_probe) {
                (Some(i), _) => host[i].item::<f32>()?.is_finite(),
                (None, LiveFiniteCheck::Ready(ok)) => ok,
                (None, LiveFiniteCheck::DeviceScalar(s)) => s.item::<f32>()?.is_finite(),
            };
            (vals, bn_ok)
        };
        let mut extra_ok = true;
        for (term, val) in extras.into_iter().zip(aux_vals) {
            match (term, val) {
                (Some(t), Some(v)) if v.is_finite() => {
                    loss.total = loss.total.add(&t)?;
                    loss.total_value += v;
                }
                (Some(_), _) => extra_ok = false,
                (None, _) => {}
            }
        }
        let [_, cwd, p5v, p4v, p3v, relv, iou_kd, _, _] = aux_vals;
        let kd = build_kd_report(kd.map(|k| (k.cls, k.dfl)), [cwd, p5v, p4v, p3v, relv, iou_kd], inp.n, true);
        let finite = loss.is_finite()
            && kd.is_none_or(KdReport::is_finite)
            && extra_ok
            && aux_ok
            && sparse_aux_ok
            && bn_finite;
        let (items, wiou_means) = (loss.items, (loss.mean_iou_loss, loss.mean_iou_loss_o2o));
        drop((o2o, inp.out));
        let grads = finite.then(|| backward_with_scaler(loss.total, self.scaler.as_ref())).transpose()?;
        Ok(StepOutcome { finite, items, kd, wiou_means, grads })
    }
}
