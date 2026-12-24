//! One training epoch (docs/MODEL.md §8.3): batches, forward, loss, backward, optimizer step, events, and ETA.

use std::time::Instant;

use folo_api::{LogLevel, RunEvent};
use folo_core::{DType, Grads, Tensor};
use folo_nn::{BatchNorm2d, GradScaler, LiveFiniteCheck, Module, RunningStats, ScaleUpdate};

use super::feed;
use super::teacher::TeacherBatch;
use super::{BatchSource, MAX_AMP_SKIPS, MAX_NONFINITE_BATCHES, Trainer};
use crate::error::{Error, Result};
use crate::loss::{
    BoxLossKind, DistillAssignment, ImageTargets, LossConfig, LossItems, assignment_from_device_slices,
    decode_device_loss_values, detection_loss_for_distill_with_wiou_mean, detection_loss_with_wiou_mean,
    device_loss_supported, encode_detection_loss_device, go_lsd_loss_for_assignment, o2m_weight, step_loss,
    targets_from_normalized,
};
use crate::model::HeadOutput;

struct RestoreGrad(Vec<(Tensor, bool)>);
impl Drop for RestoreGrad {
    fn drop(&mut self) {
        for (p, prev) in &self.0 {
            p.set_requires_grad(*prev);
        }
    }
}

struct StepInputs<'a> {
    e: u32,
    n: usize,
    box_raw: Tensor,
    cls_raw: Tensor,
    iou_raw: Option<Tensor>,
    aux_box_raw: Vec<Tensor>,
    out: HeadOutput,
    targets: &'a [ImageTargets],
    loss_cfg: &'a LossConfig,
    o2o_cfg: &'a LossConfig,
    snapshot: &'a RunningStats,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct KdReport {
    pub(super) detector: Option<(f32, f32)>,
    pub(super) cwd: Option<f32>,
    pub(super) vfm: Option<f32>,
}

impl KdReport {
    fn is_finite(self) -> bool {
        self.detector.is_none_or(|(c, d)| c.is_finite() && d.is_finite())
            && self.cwd.is_none_or(f32::is_finite)
            && self.vfm.is_none_or(f32::is_finite)
    }

    fn note(self) -> String {
        let mut p = Vec::with_capacity(4);
        if let Some((c, d)) = self.detector {
            p.push(format!("cls {c}"));
            p.push(format!("dfl {d}"));
        }
        if let Some(w) = self.cwd {
            p.push(format!("cwd {w}"));
        }
        if let Some(v) = self.vfm {
            p.push(format!("vfm {v}"));
        }
        format!(" (distillation {})", p.join(", "))
    }
}

struct StepOutcome {
    finite: bool,
    items: LossItems,
    kd: Option<KdReport>,
    wiou_means: (Option<f32>, Option<f32>),
    grads: Option<Grads>,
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
    w_m: f32,
) -> Result<(f32, LossItems, bool)> {
    let o2m_st = dls.next().expect("o2m stats").to_vec::<f32>()?;
    let o2o_st = has_o2o.then(|| dls.next().expect("o2o stats").to_vec::<f32>()).transpose()?;
    Ok(mix_device_loss_stats(&o2m_st, o2o_st.as_deref(), w_m))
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
    /// One epoch of §8.3. Returns mean reported loss over finite batches, or `None` if stopped.
    pub(super) fn train_epoch(&mut self, e: u32, clock: &mut Clock) -> Result<Option<folo_api::Loss>> {
        self.model.train();
        let _bb_guard = (e < self.cfg.freeze_backbone_epochs).then(|| {
            self.model.eval_backbone();
            RestoreGrad(
                self.model
                    .backbone_parameters()
                    .into_iter()
                    .map(|p| {
                        let prev = p.requires_grad();
                        p.set_requires_grad(false);
                        (p, prev)
                    })
                    .collect(),
            )
        });
        if self.cfg.bn_freeze_close_mosaic && self.is_mosaic_closed(e) {
            self.model.for_each_module(&mut |_, m| {
                if let Some(bn) = (m as &dyn std::any::Any).downcast_ref::<BatchNorm2d>() {
                    bn.eval();
                }
            });
        }
        let loss_cfg = self.epoch_loss_cfg(e);
        let o2o_cfg = loss_cfg.o2o_branch(self.cfg.o2o_keeps_tal);
        let need_kd_asg = self.teacher.is_some()
            && self.cfg.distill.as_ref().is_some_and(|d| d.bckd_gamma > 0.0 || d.gt_verify);
        self.acc.zero();
        let (nb, acc_n) = (self.nb, self.accumulate);
        let decay = self.opt.groups().iter().position(|g| g.name == "decay").unwrap_or(0);
        let (mut sum, mut kd_items) = ([0f64; 3], Vec::<KdReport>::new());
        let (mut finite_batches, mut window_finite, mut epoch_images) = (0usize, false, 0usize);
        let (epoch_start, skipped_before) =
            (Instant::now(), self.scaler.as_ref().map_or(0, GradScaler::skipped_steps));
        let ctx = folo_gpu::context_for(self.device);
        self.model.set_o2o_detach(e >= self.cfg.o2o_attached_epochs);
        let mut source = match self.prefetched.take() {
            Some((pe, src)) if pe == e => src,
            _ => self.start_epoch(e)?,
        };
        let phase = self.mosaic_phase(e);
        if !RunningStats::all_finite_eval(&self.model)? {
            return Err(Error::Failed(format!(
                "epoch {}: frozen BatchNorm running statistics contain non-finite values; check loaded weights or checkpoint",
                e + 1
            )));
        }
        let (mut snapshot, mut snapshot_dirty) = (RunningStats::capture_training(&self.model)?, false);
        let (mut k, mut batch_start) = (0usize, Instant::now());
        let in_dt = if self.scaler.is_some() && folo_core::backend::computes_f16(self.device) {
            DType::F16
        } else {
            DType::F32
        };
        let mut prev_hw: Option<(u32, u32)> = None;
        for item in source.by_ref() {
            let (mut batch, staged) = item?;
            let (received, n) = (Instant::now(), batch.len());
            let (bh, bw) = (batch.shape[2] as u32, batch.shape[3] as u32);
            if self.cfg.multi_scale > 0.0
                && prev_hw.is_some_and(|p| p != (bh, bw))
                && let Some(c) = &ctx
            {
                c.trim_pool_to_budget(c.dynamic_shape_pool_budget());
            }
            prev_hw = Some((bh, bw));
            let mut targets = targets_from_normalized(&batch.targets, n, bw, bh)?;
            // The distance for each side is d + margin. Keep the border even at
            // the edge of the canvas so decoding can undo it without moving the centre.
            let margin = self.model.dfl_margin() as f32;
            if margin > 0.0 {
                for image in &mut targets {
                    for b in &mut image.boxes {
                        b.x1 -= margin;
                        b.y1 -= margin;
                        b.x2 += margin;
                        b.y2 += margin;
                    }
                }
            }
            let x = feed::load_batch_tensor(ctx.as_ref(), self.device, &mut batch, staged, in_dt)?;
            let want_vfm = self.cfg.distill.as_ref().is_some_and(|d| d.has_vfm());
            let vfm_batch = if want_vfm {
                let _g = folo_core::no_grad();
                let vt = batch
                    .vfm_target
                    .take()
                    .ok_or_else(|| Error::Failed("missing vfm_target in batch".into()))?;
                let vm =
                    batch.vfm_mask.take().ok_or_else(|| Error::Failed("missing vfm_mask in batch".into()))?;
                let [vb, vc, vh, vw] =
                    batch.vfm_shape.ok_or_else(|| Error::Failed("missing vfm_shape in batch".into()))?;
                Some((
                    Tensor::from_vec(vt, [vb, vc, vh, vw])?.to_device(self.device)?,
                    Tensor::from_vec(vm, [vb, 1, vh, vw])?.to_device(self.device)?,
                ))
            } else {
                None
            };
            let lr = self.sched.lr_at(self.sched.step(), &self.opt.groups()[decay]);
            if snapshot_dirty {
                snapshot.recapture()?;
                snapshot_dirty = false;
            }
            let teacher_batch = self.teacher.as_ref().map(|t| t.batch(&x)).transpose()?;
            let want_cwd =
                self.teacher.is_some() && self.cfg.distill.as_ref().is_some_and(|d| d.cwd_gain > 0.0);
            let want_cross_kd =
                self.teacher.is_some() && self.cfg.distill.as_ref().is_some_and(|d| d.cross_kd_gain > 0.0);
            let (det_out, student_pyramid, vfm_pred, cross_out) = if want_cross_kd
                && let (Some(t), Some(v2)) = (&self.teacher, self.model.as_v2())
            {
                let (v2_out, s_pyr, vp, cross_in) = {
                    let _amp = self.scaler.is_some().then(folo_core::autocast);
                    let (v2_out, pyr, cross_feats) = v2.forward_with_pyramid_and_cross_features(&x)?;
                    let cross_in = match &self.distill_adapters {
                        Some(ad) if ad.has_cross_kd() => ad.project_cross_features(&cross_feats)?,
                        _ => cross_feats,
                    };
                    let s_pyr = want_cwd
                        .then(|| self.distill_adapters.as_ref().expect("cwd adapters").project_pyramid(&pyr))
                        .transpose()?;
                    let vp = want_vfm
                        .then(|| self.distill_adapters.as_ref().expect("vfm adapter").project_vfm_p5(&pyr[2]))
                        .transpose()?;
                    (v2_out, s_pyr, vp, cross_in)
                };
                let co = t.cross_forward(&cross_in)?;
                (crate::model::DetectorOutput::from_v2(v2_out), s_pyr, vp, Some(co))
            } else if want_cwd || want_vfm {
                let (out, s_pyr, vp) = {
                    let _amp = self.scaler.is_some().then(folo_core::autocast);
                    let (out, pyr) = self.model.forward_with_pyramid(&x)?;
                    let ad = self.distill_adapters.as_ref().expect("distill adapters");
                    let s_pyr = want_cwd.then(|| ad.project_pyramid(&pyr)).transpose()?;
                    let vp = want_vfm.then(|| ad.project_vfm_p5(&pyr[2])).transpose()?;
                    (out, s_pyr, vp)
                };
                (out, s_pyr, vp, None)
            } else {
                let out = {
                    let _amp = self.scaler.is_some().then(folo_core::autocast);
                    self.model.forward(&x)?
                };
                (out, None, None, None)
            };
            drop(x);
            let (box_raw, cls_raw) =
                (det_out.head.box_raw.to_dtype(DType::F32)?, det_out.head.cls_raw.to_dtype(DType::F32)?);
            let can_pipe = ctx.is_some()
                && teacher_batch.is_none()
                && vfm_pred.is_none()
                && !(loss_cfg.golsd_weight > 0.0 && !det_out.aux_box_raw.is_empty())
                && box_raw.device() == self.device
                && det_out.iou_raw.as_ref().is_none_or(|t| t.device() == self.device)
                && device_loss_supported(&box_raw, &loss_cfg)
                && det_out
                    .head
                    .o2o
                    .as_ref()
                    .is_none_or(|(b, _)| b.device() == self.device && device_loss_supported(b, &o2o_cfg));
            let inp = StepInputs {
                e,
                n,
                box_raw,
                cls_raw,
                iou_raw: det_out.iou_raw,
                aux_box_raw: det_out.aux_box_raw,
                out: det_out.head,
                targets: &targets,
                loss_cfg: &loss_cfg,
                o2o_cfg: &o2o_cfg,
                snapshot: &snapshot,
            };
            let step = if can_pipe {
                self.run_pipelined_step(ctx.as_ref().expect("checked"), inp)?
            } else {
                self.run_standard_step(
                    ctx.as_ref(),
                    inp,
                    teacher_batch,
                    student_pyramid,
                    vfm_pred.zip(vfm_batch),
                    cross_out,
                    need_kd_asg,
                )?
            };
            if step.finite {
                snapshot_dirty = !snapshot.is_empty();
                if loss_cfg.box_loss == BoxLossKind::WiouV3 {
                    let mom = loss_cfg.wiou_momentum;
                    for (slot, bm) in [
                        (&mut self.wiou_iou_mean, step.wiou_means.0),
                        (&mut self.wiou_iou_mean_o2o, step.wiou_means.1),
                    ] {
                        if let Some(m) = bm
                            && m.is_finite()
                        {
                            *slot = ((1.0 - mom) * *slot + mom * m).max(1e-4);
                        }
                    }
                }
                if let Some(v) = step.kd {
                    kd_items.push(v);
                }
                self.acc.add_owned(step.grads.expect("finite batch produced gradients"))?;
                (window_finite, self.consecutive_bad, finite_batches) = (true, 0, finite_batches + 1);
                for (s, v) in sum.iter_mut().zip([step.items.box_, step.items.cls, step.items.dfl]) {
                    *s += v as f64;
                }
            } else {
                drop(step.grads);
                snapshot.restore()?;
                self.consecutive_bad += 1;
                let bad = self.consecutive_bad;
                let kd_note = step.kd.map_or(String::new(), KdReport::note);
                self.emitter.log(
                    LogLevel::Warn,
                    format!(
                        "epoch {} batch {}: non-finite loss {:?}{kd_note}; skipped ({bad} in a row)",
                        e + 1,
                        k + 1,
                        step.items
                    ),
                );
                if bad >= MAX_NONFINITE_BATCHES {
                    return Err(Error::Failed(format!(
                        "{MAX_NONFINITE_BATCHES} consecutive non-finite batches (epoch {}, batch {}); lower lr0 or check the data",
                        e + 1,
                        k + 1
                    )));
                }
            }
            let mut stepped = false;
            if (k + 1).is_multiple_of(acc_n) || k + 1 == nb {
                if window_finite {
                    stepped = self.optimizer_step(e, k)?;
                }
                self.acc.zero();
                window_finite = false;
                if self.swarm.is_some() && self.intermediate_sync_due(k + 1) {
                    self.average_swarm(e, k + 1, None)?;
                    // A non-finite batch can have restored the previous local snapshot.
                    // Recapture the synchronized running statistics before another rollback.
                    snapshot_dirty = !snapshot.is_empty();
                    if self.stopping() {
                        return Ok(None);
                    }
                }
            }
            epoch_images += n;
            clock.batches[phase] += 1;
            clock.wall[phase] += batch_start.elapsed().as_secs_f64();
            clock.step[phase] += received.elapsed().as_secs_f64();
            self.poll_write()?;
            let elapsed = epoch_start.elapsed().as_secs_f64().max(1e-9);
            if stepped
                && self.cfg.save_every_steps > 0
                && k + 1 < nb
                && self.sched.step() > 0
                && self.sched.step().is_multiple_of(self.cfg.save_every_steps)
            {
                let mean_loss = sum.map(|s| s / finite_batches.max(1) as f64);
                self.record_step_checkpoint(super::checkpoint::StepLogContext {
                    epoch: e,
                    batch: k,
                    nb,
                    opt_step: self.sched.step(),
                    lr,
                    mean_loss,
                    imgs_per_s: epoch_images as f64 / elapsed,
                })?;
            }
            batch_start = Instant::now();
            if step.finite {
                let i = step.items;
                let loss = folo_api::Loss { box_: i.box_, cls: i.cls, dfl: i.dfl, total: i.total() };
                self.emitter.step(
                    RunEvent::Step(folo_api::Step {
                        epoch: e + 1,
                        step: e as u64 * nb as u64 + k as u64 + 1,
                        lr: lr as f32,
                        loss,
                        imgs_per_s: (epoch_images as f64 / elapsed) as f32,
                        eta_s: self.eta(e, k, clock),
                        steps_per_epoch: nb as u64,
                        epochs: self.cfg.epochs,
                    }),
                    k + 1 == nb,
                );
            }
            k += 1;
            if self.stopping() {
                return Ok(None);
            }
        }
        drop(source);
        if k == nb && e + 1 < self.cfg.epochs && !self.stopping() {
            match self.start_epoch(e + 1) {
                Ok(src) => self.prefetched = Some((e + 1, src)),
                Err(err) => self.emitter.log(
                    LogLevel::Warn,
                    format!(
                        "epoch {}'s loader could not start early ({}); it starts with the epoch",
                        e + 2,
                        err.summary()
                    ),
                ),
            }
        }
        if k != nb {
            return Err(Error::Failed(format!("epoch {} delivered {k} of {nb} batches", e + 1)));
        }
        if finite_batches == 0 {
            return Err(Error::Failed(format!("epoch {} had no finite batch", e + 1)));
        }
        if let Some(sc) = &self.scaler {
            self.emitter.log(
                LogLevel::Info,
                format!(
                    "epoch {}: loss scale {}, {} optimizer steps skipped for gradient overflow ({} in the run)",
                    e + 1, sc.scale(), sc.skipped_steps() - skipped_before, sc.skipped_steps()
                ),
            );
        }
        if !kd_items.is_empty() {
            self.emitter.log(LogLevel::Info, distill_line(e, &kd_items));
        }
        let [b, c, d] = sum.map(|s| (s / finite_batches as f64) as f32);
        Ok(Some(folo_api::Loss { box_: b, cls: c, dfl: d, total: b + c + d }))
    }

    fn run_pipelined_step(&self, c: &folo_gpu::GpuContext, inp: StepInputs<'_>) -> Result<StepOutcome> {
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
        let (w_m, has_o2o) = (o2m_weight(inp.e, self.cfg.epochs), o2o_dev.is_some());
        let mut total = match &o2o_dev {
            Some(o) => o2m_dev.total.mul_scalar(w_m)?.add(&o.total.mul_scalar(1.0 - w_m)?)?,
            None => o2m_dev.total.clone(),
        };
        let mut probes: Vec<&Tensor> = vec![&o2m_dev.stats];
        o2o_dev.as_ref().inspect(|o| probes.push(&o.stats));
        let (items, finite, grads_res) = if let Some(iou_t) = inp.iou_raw {
            probes.extend([&o2m_asg.picks, &o2m_asg.slots]);
            let mut dls = folo_gpu::download_many(c, &probes)?.into_iter();
            let (total_val, items, ok) = unpack_loss_stats(&mut dls, has_o2o, w_m)?;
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
            let mut cleanup = Some((l_iou, o2m_dev, o2o_dev, inp.out));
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
            drop((total, o2m_dev, o2o_dev));
            let mut dls =
                pending.into_iter().map(|d| d.finish()).collect::<folo_core::Result<Vec<_>>>()?.into_iter();
            let (tv, items, _) = unpack_loss_stats(&mut dls, has_o2o, w_m)?;
            (items, items.is_finite() && tv.is_finite() && bn_ok, gr)
        };
        Ok(StepOutcome::pipelined(finite, items, finite.then_some(grads_res).transpose()?))
    }

    #[allow(clippy::too_many_arguments)]
    fn run_standard_step(
        &self,
        ctx: Option<&folo_gpu::GpuContext>,
        inp: StepInputs<'_>,
        teacher_batch: Option<TeacherBatch>,
        student_pyramid: Option<[Tensor; 3]>,
        vfm_inputs: Option<(Tensor, (Tensor, Tensor))>,
        cross_out: Option<super::teacher::TeacherOutput>,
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
        let (kd, cwd_loss_t) = match (&teacher_batch, &self.cfg.distill) {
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
                (Some(dl), cwd_l)
            }
            _ => (None, None),
        };
        let vfm_loss_t = match (&vfm_inputs, &self.cfg.distill) {
            (Some((pred, (vt, vm))), Some(d)) if loss.is_finite() && d.vfm_gain > 0.0 => {
                Some(crate::loss::distill::vfm_cosine_loss(pred, vt, vm, d.vfm_gain)?)
            }
            _ => None,
        };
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
        let bn_probe = inp.snapshot.prepare_live_finite_check()?;
        let (iou_val, cwd_val, vfm_val, bn_finite) = {
            let bn_dev = match &bn_probe {
                LiveFiniteCheck::DeviceScalar(s) if s.device() == self.device => Some(s),
                _ => None,
            };
            let mut batch_dl: Vec<&Tensor> = Vec::with_capacity(4);
            let (mut iou_idx, mut cwd_idx, mut vfm_idx, mut bn_idx) = (None, None, None, None);
            if ctx.is_some() {
                for (slot, term) in
                    [(&mut iou_idx, &iou_loss), (&mut cwd_idx, &cwd_loss_t), (&mut vfm_idx, &vfm_loss_t)]
                {
                    if let Some(l) = term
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
            let read = |idx: Option<usize>, term: &Option<Tensor>| -> Result<Option<f32>> {
                Ok(match (idx, term) {
                    (Some(i), _) => Some(host[i].item::<f32>()?),
                    (None, Some(l)) => Some(l.item::<f32>()?),
                    (None, None) => None,
                })
            };
            let bn_ok = match (bn_idx, bn_probe) {
                (Some(i), _) => host[i].item::<f32>()?.is_finite(),
                (None, LiveFiniteCheck::Ready(ok)) => ok,
                (None, LiveFiniteCheck::DeviceScalar(s)) => s.item::<f32>()?.is_finite(),
            };
            (read(iou_idx, &iou_loss)?, read(cwd_idx, &cwd_loss_t)?, read(vfm_idx, &vfm_loss_t)?, bn_ok)
        };
        let mut extra_ok = true;
        for (term, val) in [(iou_loss, iou_val), (cwd_loss_t, cwd_val), (vfm_loss_t, vfm_val)] {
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
        let kd = (kd.is_some() || cwd_item.is_some() || vfm_item.is_some()).then(|| KdReport {
            detector: kd.map(|k| (k.cls, k.dfl)),
            cwd: cwd_item,
            vfm: vfm_item,
        });
        let finite = loss.is_finite() && kd.is_none_or(KdReport::is_finite) && extra_ok && bn_finite;
        let grads = finite.then(|| backward_with_scaler(&loss.total, self.scaler.as_ref())).transpose()?;
        let (items, wiou_means) = (loss.items, (loss.mean_iou_loss, loss.mean_iou_loss_o2o));
        drop((loss, inp.out));
        Ok(StepOutcome { finite, items, kd, wiou_means, grads })
    }

    fn start_epoch(&self, e: u32) -> Result<BatchSource> {
        let iter = match &self.swarm {
            Some(s) => self.loader.epoch_shard(e, s.rank(), s.size())?,
            None => self.loader.epoch(e),
        };
        feed::batch_source(iter, self.device)
    }
    fn is_mosaic_closed(&self, e: u32) -> bool {
        let a = &self.cfg.augment;
        a.mosaic > 0.0 && a.close_mosaic_epochs(self.cfg.epochs) > 0 && !a.mosaic_active(e, self.cfg.epochs)
    }
    fn epoch_loss_cfg(&self, e: u32) -> LossConfig {
        let mut c = self.loss_cfg;
        if c.mal_gamma > 0.0 && self.cfg.transfer {
            let warm = self.cfg.warmup_epochs.ceil() as u32;
            if warm > 0 && e < warm {
                c.mal_gamma *= (e + 1) as f32 / warm as f32;
            }
        }
        c
    }
    fn apply_schedule(&mut self, e: u32) {
        self.sched.apply(self.opt.as_mut());
        let (c, t) = (self.sched.contract(), self.sched.step());
        if self.cfg.backbone_lr_scale != 1.0 && t < c.warmup_iters && c.warmup_bias_lr != 0.0 {
            let shift = (1.0 - t as f64 / c.warmup_iters as f64)
                * c.warmup_bias_lr
                * (1.0 - self.cfg.backbone_lr_scale);
            self.opt
                .groups_mut()
                .iter_mut()
                .filter(|g| g.name == "bias.backbone")
                .for_each(|g| g.lr = (g.lr - shift).max(0.0));
        }
        if self.cfg.cls_lr_close_scale != 1.0 && self.is_mosaic_closed(e) {
            self.opt
                .groups_mut()
                .iter_mut()
                .filter(|g| g.name.ends_with(".cls"))
                .for_each(|g| g.lr *= self.cfg.cls_lr_close_scale);
        }
    }
    fn prepare_and_check_grads(&mut self, e: u32, inv_scale: f32) -> Result<bool> {
        if let Some(ctx) = folo_gpu::context_for(self.device) {
            if self.cfg.clip_grad_norm > 0.0 {
                if let Some(plan) =
                    self.acc.unscale_clip_device_prepare(inv_scale, self.cfg.clip_grad_norm)?
                {
                    let dl = folo_gpu::download_deferred(&ctx, plan.finite_scalar())?;
                    plan.apply()?;
                    ctx.flush();
                    self.apply_schedule(e);
                    return Ok(dl.finish()?.item::<f32>()?.is_finite());
                }
            } else if let Some(flag) = self.acc.unscale_prepare_device(inv_scale)? {
                let dl = folo_gpu::download_deferred(&ctx, &flag)?;
                self.apply_schedule(e);
                return Ok(dl.finish()?.to_vec::<u32>()?[0] == 0);
            }
        }
        self.apply_schedule(e);
        Ok(self.acc.unscale_clip(inv_scale, self.cfg.clip_grad_norm)?)
    }
    pub(super) fn optimizer_step(&mut self, e: u32, k: usize) -> Result<bool> {
        let inv_scale = self.scaler.as_ref().map_or(1.0, GradScaler::inv_scale);
        let finite = self.prepare_and_check_grads(e, inv_scale)?;
        if let Some(scaler) = self.scaler.as_mut() {
            let scale = scaler.scale();
            if scaler.update(!finite) == ScaleUpdate::BackedOff {
                let (streak, now) = (scaler.skip_streak() as usize, scaler.scale());
                self.emitter.log(
                    LogLevel::Info,
                    format!(
                        "epoch {} batch {}: gradient overflow at loss scale {scale}; optimizer step skipped, loss scale {now} ({} skipped in the run)",
                        e + 1, k + 1, scaler.skipped_steps()
                    ),
                );
                if streak >= MAX_AMP_SKIPS {
                    return Err(Error::Failed(format!(
                        "{MAX_AMP_SKIPS} consecutive optimizer steps had non-finite gradients at every loss scale down to {now} (epoch {}, batch {}); train without amp, lower lr0 or check the data",
                        e + 1,
                        k + 1
                    )));
                }
                return Ok(false);
            }
        } else if !finite {
            self.emitter.log(
                LogLevel::Warn,
                format!("epoch {} batch {}: non-finite gradient; optimizer step skipped", e + 1, k + 1),
            );
            return Ok(false);
        }
        self.opt.step(&self.acc)?;
        if let Some(ema) = &mut self.ema {
            ema.update_with_lf(&self.model, self.sched.effective_lf(self.sched.step()))?;
        }
        self.sched.advance();
        Ok(true)
    }
    fn eta(&self, e: u32, k: usize, clock: &Clock) -> f64 {
        (eta_s(clock, self.nb, e, k, self.cfg.epochs, |ep| self.mosaic_phase(ep)) * 10.0).round() / 10.0
    }
    fn mosaic_phase(&self, e: u32) -> usize {
        let a = &self.cfg.augment;
        usize::from(!(a.mosaic > 0.0 && a.mosaic_active(e, self.cfg.epochs)))
    }
}

pub(super) fn distill_line(e: u32, items: &[KdReport]) -> String {
    let has_det = items.iter().any(|r| r.detector.is_some());
    let has_cwd = items.iter().any(|r| r.cwd.is_some());
    let has_vfm = items.iter().any(|r| r.vfm.is_some());
    let mean = |s: &[KdReport]| {
        let n = s.len().max(1) as f64;
        let sum = s.iter().fold([0f64; 4], |a, r| {
            let (c, d) = r.detector.unwrap_or((0.0, 0.0));
            [
                a[0] + c as f64,
                a[1] + d as f64,
                a[2] + r.cwd.unwrap_or(0.0) as f64,
                a[3] + r.vfm.unwrap_or(0.0) as f64,
            ]
        });
        let mut parts = Vec::with_capacity(3);
        if has_det {
            parts.push(format!("cls {:.5} dfl {:.5}", sum[0] / n, sum[1] / n));
        }
        if has_cwd {
            parts.push(format!("cwd {:.5}", sum[2] / n));
        }
        if has_vfm {
            parts.push(format!("vfm {:.5}", sum[3] / n));
        }
        parts.join(" ")
    };
    let q = items.len().div_ceil(4);
    format!(
        "epoch {}: distillation {} over {} batches (first quarter {}, last quarter {})",
        e + 1,
        mean(items),
        items.len(),
        mean(&items[..q]),
        mean(&items[items.len() - q..])
    )
}

#[derive(Default)]
pub(super) struct Clock {
    pub(super) batches: [usize; 2],
    pub(super) wall: [f64; 2],
    pub(super) step: [f64; 2],
    pub(super) val: Option<f64>,
    pub(super) other: Option<f64>,
}

impl Clock {
    pub(super) fn ended_epoch(&mut self, val: f64, other: f64) {
        let lean = |old: Option<f64>, new: f64| Some(old.map_or(new, |o| (o + new) / 2.0));
        (self.val, self.other) = (lean(self.val, val), lean(self.other, other));
    }
    fn per_batch(&self, phase: usize) -> f64 {
        let other = 1 - phase;
        if self.batches[phase] > 0 {
            self.wall[phase] / self.batches[phase] as f64
        } else if self.batches[other] > 0 {
            (if phase == 1 { self.step[other] } else { self.wall[other] }) / self.batches[other] as f64
        } else {
            0.0
        }
    }
}

pub(super) fn eta_s(
    clock: &Clock,
    nb: usize,
    e: u32,
    k: usize,
    epochs: u32,
    phase: impl Fn(u32) -> usize,
) -> f64 {
    let train = (nb - k - 1) as f64 * clock.per_batch(phase(e))
        + (e + 1..epochs).map(|ep| nb as f64 * clock.per_batch(phase(ep))).sum::<f64>();
    let per_val = clock.val.unwrap_or_else(|| 0.1 * clock.per_batch(phase(e)) * nb as f64);
    train + (epochs - e) as f64 * (per_val + clock.other.unwrap_or(0.0))
}
