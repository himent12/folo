//! Single-batch loss, distillation, finiteness checks, and backward execution for [`Trainer`].

use folo_core::{DType, Grads, Tensor};
use folo_nn::{GradScaler, LiveFiniteCheck, RunningStats};

use super::super::distill_step::{KdReport, VfmStepInputs};
use crate::error::Result;
use crate::loss::{
    DistillAssignment, ImageTargets, LossConfig, LossItems, assignment_from_device_slices,
    decode_device_loss_values, detection_loss_for_distill_with_wiou_mean, detection_loss_with_wiou_mean,
    encode_detection_loss_device, go_lsd_loss_for_assignment, o2m_weight, step_loss,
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

impl StepOutcome {
    fn pipelined(finite: bool, items: LossItems, grads: Option<Grads>) -> Self {
        Self { finite, items, kd: None, wiou_means: (None, None), grads }
    }
}

fn backward_with_scaler(total: &Tensor, scaler: Option<&GradScaler>) -> folo_core::Result<Grads> {
    match scaler {
        Some(sc) => total.mul_scalar(sc.scale() as f32).and_then(|t| t.backward()),
        None => total.backward(),
    }
}

fn mix_device_loss_stats(o2m_st: &[f32], o2o_st: Option<&[f32]>, w_m: f32) -> (f32, LossItems, bool) {
    let (mut total, mut items, _, _, o2m_ok) = decode_device_loss_values(o2m_st);
    let mut o2o_ok = true;
    if let Some(st) = o2o_st {
        let (o_val, o_items, _, _, ok) = decode_device_loss_values(st);
        o2o_ok = ok;
        let mix = |a: f32, b: f32| w_m * a + (1.0 - w_m) * b;
        total = mix(total, o_val);
        items = LossItems {
            box_: mix(items.box_, o_items.box_),
            cls: mix(items.cls, o_items.cls),
            dfl: mix(items.dfl, o_items.dfl),
        };
    }
    (total, items, o2m_ok && o2o_ok)
}

fn unpack_loss_stats(
    dls: &mut impl Iterator<Item = Tensor>,
    has_o2o: bool,
    has_aux: bool,
    w_m: f32,
) -> Result<(f32, LossItems, bool)> {
    let o2m_st = dls.next().expect("o2m stats").to_vec::<f32>()?;
    let o2o_st = has_o2o.then(|| dls.next().expect("o2o stats").to_vec::<f32>()).transpose()?;
    let aux_ok = if has_aux {
        super::super::aux_head::aux_device_stats_finite(&dls.next().expect("aux stats").to_vec::<f32>()?)
    } else {
        true
    };
    let (total, items, ok) = mix_device_loss_stats(&o2m_st, o2o_st.as_deref(), w_m);
    Ok((total, items, ok && aux_ok))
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
    pub(super) fn run_pipelined_step(
        &self,
        c: &folo_gpu::GpuContext,
        inp: StepInputs<'_>,
    ) -> Result<StepOutcome> {
        let (o2m_dev, o2m_asg) = encode_detection_loss_device(
            &inp.box_raw,
            &inp.cls_raw,
            &inp.out.anchors,
            inp.targets,
            inp.loss_cfg,
        )?;
        drop(inp.cls_raw);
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
        let (w_m, has_o2o, has_aux) =
            (o2m_weight(inp.e, self.cfg.epochs), o2o_dev.is_some(), aux_dev.is_some());
        let mut total = match &o2o_dev {
            Some(o) => o2m_dev.total.mul_scalar(w_m)?.add(&o.total.mul_scalar(1.0 - w_m)?)?,
            None => o2m_dev.total.clone(),
        };
        if let Some(a) = &aux_dev {
            total = total.add(&a.total.mul_scalar(self.cfg.aux_head_gain)?)?;
        }
        let mut probes: Vec<&Tensor> = vec![&o2m_dev.stats];
        o2o_dev.as_ref().inspect(|o| probes.push(&o.stats));
        aux_dev.as_ref().inspect(|a| probes.push(&a.stats));
        let (items, finite, grads_res) = if let Some(iou_t) = inp.iou_raw {
            probes.extend([&o2m_asg.picks, &o2m_asg.slots]);
            let mut dls = folo_gpu::download_many(c, &probes)?.into_iter();
            let (total_val, items, ok) = unpack_loss_stats(&mut dls, has_o2o, has_aux, w_m)?;
            let (picks, slots) =
                (dls.next().expect("picks").to_vec::<u32>()?, dls.next().expect("slots").to_vec::<u32>()?);
            if !(ok && items.is_finite() && total_val.is_finite()) {
                return Ok(StepOutcome::pipelined(false, items, None));
            }
            let host_asg = assignment_from_device_slices(
                inp.n,
                inp.out.num_anchors(),
                inp.out.num_classes,
                inp.targets,
                o2m_asg.desc.g,
                o2m_asg.desc.k,
                &picks,
                &slots,
            );
            let l_iou = crate::model::v2::iou_quality_loss(
                &iou_t.to_dtype(DType::F32)?,
                &inp.box_raw,
                &inp.out.anchors,
                &host_asg,
                inp.out.reg_max,
                self.cfg.iou_loss_gain,
            )?;
            drop((inp.box_raw, iou_t, o2m_asg));
            total = total.add(&l_iou)?;
            let mut cleanup = Some((l_iou, o2m_dev, o2o_dev, aux_dev, inp.out));
            let (mut pending, bn_ok, gr) = submit_pipelined_backward(
                c,
                self.device,
                &total,
                self.scaler.as_ref(),
                inp.snapshot,
                &[&total],
                || drop(cleanup.take()),
            )?;
            drop(total);
            (items, pending.remove(0).finish()?.item::<f32>()?.is_finite() && bn_ok, gr)
        } else {
            drop((inp.box_raw, o2m_asg));
            let mut cleanup = Some(inp.out);
            let (pending, bn_ok, gr) = submit_pipelined_backward(
                c,
                self.device,
                &total,
                self.scaler.as_ref(),
                inp.snapshot,
                &probes,
                || drop(cleanup.take()),
            )?;
            drop((total, o2m_dev, o2o_dev, aux_dev));
            let mut dls =
                pending.into_iter().map(|d| d.finish()).collect::<folo_core::Result<Vec<_>>>()?.into_iter();
            let (tv, items, ok) = unpack_loss_stats(&mut dls, has_o2o, has_aux, w_m)?;
            (items, ok && items.is_finite() && tv.is_finite() && bn_ok, gr)
        };
        Ok(StepOutcome::pipelined(finite, items, finite.then_some(grads_res).transpose()?))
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
