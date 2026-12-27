//! One training epoch (docs/MODEL.md §8.3): batches, forward, loss, backward, optimizer step, events, and ETA.

mod step;
#[cfg(test)]
mod tests;

use std::time::Instant;

use folo_api::{LogLevel, RunEvent};
use folo_core::{DType, Tensor};
use folo_nn::{BatchNorm2d, GradScaler, Module, RunningStats, ScaleUpdate};

use self::step::StepInputs;
use super::distill_step::{
    KdReport, VfmStepInputs, VfmStepPreds, distill_line, load_vfm_batch_targets, project_vfm_scales,
};
use super::feed;
use super::{BatchSource, MAX_AMP_SKIPS, MAX_NONFINITE_BATCHES, Trainer};
use crate::error::{Error, Result};
use crate::loss::{BoxLossKind, LossConfig, device_loss_supported, targets_from_normalized_with_weights};

struct RestoreGrad(Vec<(Tensor, bool)>);
impl Drop for RestoreGrad {
    fn drop(&mut self) {
        for (p, prev) in &self.0 {
            p.set_requires_grad(*prev);
        }
    }
}

impl Trainer {
    /// One epoch of §8.3. Returns mean reported loss over finite batches, or `None` if stopped.
    pub(super) fn train_epoch(&mut self, e: u32, clock: &mut Clock) -> Result<Option<folo_api::Loss>> {
        self.model.train();
        if let Some(aux) = &self.aux_head {
            aux.train();
        }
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
            let freeze_bn = |m: &dyn Module| {
                m.for_each_module(&mut |_, sub| {
                    if let Some(bn) = (sub as &dyn std::any::Any).downcast_ref::<BatchNorm2d>() {
                        bn.eval();
                    }
                });
            };
            freeze_bn(&self.model);
            if let Some(aux) = &self.aux_head {
                freeze_bn(aux);
            }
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
        let aux_eval_ok = self.aux_head.as_ref().map_or(Ok(true), RunningStats::all_finite_eval)?;
        if !RunningStats::all_finite_eval(&self.model)? || !aux_eval_ok {
            return Err(Error::Failed(format!(
                "epoch {}: frozen BatchNorm running statistics contain non-finite values; check loaded weights or checkpoint",
                e + 1
            )));
        }
        let mut snapshot = RunningStats::capture_training(&self.model)?;
        if let Some(aux) = &self.aux_head {
            snapshot.extend_training(aux)?;
        }
        let mut snapshot_dirty = false;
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
            let tw = (loss_cfg.pseudo_weight_gamma > 0.0 || loss_cfg.pseudo_ignore_below > 0.0)
                .then_some(batch.target_weights.as_deref())
                .flatten();
            let mut targets = targets_from_normalized_with_weights(&batch.targets, tw, n, bw, bh)?;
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
            let want_vfm_p5 = self.cfg.distill.as_ref().is_some_and(|d| d.has_vfm_p5());
            let want_vfm_p4 = self.cfg.distill.as_ref().is_some_and(|d| d.has_vfm_p4());
            let want_vfm = want_vfm_p5 || want_vfm_p4;
            let vfm_batch = load_vfm_batch_targets(&mut batch, self.cfg.distill.as_ref(), self.device)?;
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
            let project_distill = |pyr: &[Tensor; 3]| -> Result<(Option<[Tensor; 3]>, VfmStepPreds)> {
                let s_pyr = want_cwd
                    .then(|| self.distill_adapters.as_ref().expect("cwd adapters").project_pyramid(pyr))
                    .transpose()?;
                let vp = project_vfm_scales(self.distill_adapters.as_ref(), pyr, want_vfm_p5, want_vfm_p4)?;
                Ok((s_pyr, vp))
            };
            let project_cross = |cf: crate::model::v2::CrossKdFeatures| -> Result<_> {
                match &self.distill_adapters {
                    Some(ad) if ad.has_cross_kd() => Ok(ad.project_cross_features(&cf)?),
                    _ => Ok(cf),
                }
            };
            let (det_out, student_pyramid, vfm_preds, cross_out, aux_head_raw) =
                if let Some(aux_head) = &self.aux_head {
                    let v2 = self.model.as_v2().expect("aux_head requires folo2-*");
                    let (v2_out, s_pyr, vp, cross_in, aux_raw) = {
                        let _amp = self.scaler.is_some().then(folo_core::autocast);
                        let taps = v2.forward_training_taps(&x, want_cross_kd)?;
                        let bb_taps = taps.backbone_taps;
                        let aux_raw = aux_head.forward([&bb_taps[0], &bb_taps[1], &bb_taps[2]])?;
                        drop(bb_taps);
                        let cross_in = taps.cross_features.map(project_cross).transpose()?;
                        let (s_pyr, vp) = project_distill(&taps.neck_pyramid)?;
                        (taps.output, s_pyr, vp, cross_in, aux_raw)
                    };
                    let co = match (&self.teacher, cross_in) {
                        (Some(t), Some(ci)) => Some(t.cross_forward(&ci)?),
                        _ => None,
                    };
                    (crate::model::DetectorOutput::from_v2(v2_out), s_pyr, vp, co, Some(aux_raw))
                } else if want_cross_kd && let (Some(t), Some(v2)) = (&self.teacher, self.model.as_v2()) {
                    let (v2_out, s_pyr, vp, cross_in) = {
                        let _amp = self.scaler.is_some().then(folo_core::autocast);
                        let (v2_out, pyr, cross_feats) = v2.forward_with_pyramid_and_cross_features(&x)?;
                        let cross_in = project_cross(cross_feats)?;
                        let (s_pyr, vp) = project_distill(&pyr)?;
                        (v2_out, s_pyr, vp, cross_in)
                    };
                    let co = t.cross_forward(&cross_in)?;
                    (crate::model::DetectorOutput::from_v2(v2_out), s_pyr, vp, Some(co), None)
                } else if want_cwd || want_vfm {
                    let (out, s_pyr, vp) = {
                        let _amp = self.scaler.is_some().then(folo_core::autocast);
                        let (out, pyr) = self.model.forward_with_pyramid(&x)?;
                        let (s_pyr, vp) = project_distill(&pyr)?;
                        (out, s_pyr, vp)
                    };
                    (out, s_pyr, vp, None, None)
                } else {
                    let out = {
                        let _amp = self.scaler.is_some().then(folo_core::autocast);
                        self.model.forward(&x)?
                    };
                    (out, None, VfmStepPreds::none(), None, None)
                };
            drop(x);
            let (box_raw, cls_raw) =
                (det_out.head.box_raw.to_dtype(DType::F32)?, det_out.head.cls_raw.to_dtype(DType::F32)?);
            let aux_head_out = aux_head_raw
                .map(|(ab, ac)| Ok::<_, Error>((ab.to_dtype(DType::F32)?, ac.to_dtype(DType::F32)?)))
                .transpose()?;
            let can_pipe = ctx.is_some()
                && teacher_batch.as_ref().is_none_or(|t| !t.is_host_targets())
                && cross_out.as_ref().is_none_or(|co| {
                    co.box_raw.device() == self.device && co.cls_raw.device() == self.device
                })
                && box_raw.device() == self.device
                && det_out.iou_raw.as_ref().is_none_or(|t| t.device() == self.device)
                && det_out.aux_box_raw.iter().all(|t| t.device() == self.device)
                && device_loss_supported(&box_raw, &loss_cfg)
                && aux_head_out
                    .as_ref()
                    .is_none_or(|(ab, _)| ab.device() == self.device && device_loss_supported(ab, &loss_cfg))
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
                aux_head_out,
                out: det_out.head,
                targets: &targets,
                loss_cfg: &loss_cfg,
                o2o_cfg: &o2o_cfg,
                snapshot: &snapshot,
            };
            let vfm_inputs = VfmStepInputs::zip(vfm_preds, vfm_batch);
            let step = if can_pipe {
                self.run_pipelined_step(
                    ctx.as_ref().expect("checked"),
                    inp,
                    teacher_batch,
                    student_pyramid,
                    vfm_inputs,
                    cross_out,
                    need_kd_asg,
                )?
            } else {
                self.run_standard_step(
                    ctx.as_ref(),
                    inp,
                    teacher_batch,
                    student_pyramid,
                    vfm_inputs,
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

    fn start_epoch(&self, e: u32) -> Result<BatchSource> {
        let iter = match &self.swarm {
            Some(s) => self.loader.epoch_shard(e, s.rank(), s.size())?,
            None => self.loader.epoch(e),
        };
        feed::batch_source(iter, self.device)
    }
    pub(super) fn is_mosaic_closed(&self, e: u32) -> bool {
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

// Only inspect labels already in memory. Custom datasets may supply scores later in get().
pub(super) fn log_soft_scores(
    train: &dyn folo_data::Dataset,
    gamma: f32,
    ignore_below: f32,
    logs: &mut Vec<(LogLevel, String)>,
) {
    let (mut total, mut soft, mut ignored) = (0, 0, 0);
    for i in 0..train.len() {
        let boxes = train.boxes(i).len();
        total += boxes;
        if let Some(scores) = train.weights(i) {
            for &s in scores.iter().take(boxes).filter(|s| s.is_finite()) {
                if crate::assign::is_pseudo_ignore(s, ignore_below) {
                    ignored += 1;
                } else if gamma > 0.0 && crate::assign::pseudo_gt_weight(s, gamma) < 1.0 {
                    soft += 1;
                }
            }
        }
    }
    if gamma > 0.0 {
        logs.push((
            LogLevel::Info,
            format!("With loss.pseudo_weight_gamma {gamma}, available soft scores downweight {soft}/{total} training boxes"),
        ));
        if soft == 0 {
            logs.push((
                LogLevel::Warn,
                "loss.pseudo_weight_gamma is enabled, but training labels show no soft weights below 1.0. \
                 Check YOLO soft_scores.jsonl or COCO score fields. Custom datasets may supply scores only in get()."
                    .into(),
            ));
        }
    }
    if ignore_below > 0.0 {
        logs.push((
            LogLevel::Info,
            format!(
                "With loss.pseudo_ignore_below {ignore_below}, available soft scores mask {ignored}/{total} training boxes as ignore regions"
            ),
        ));
        if ignored == 0 {
            logs.push((
                LogLevel::Warn,
                "loss.pseudo_ignore_below is enabled, but training labels show no soft scores below the threshold. \
                 Check YOLO soft_scores.jsonl or COCO score fields. Custom datasets may supply scores only in get()."
                    .into(),
            ));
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
