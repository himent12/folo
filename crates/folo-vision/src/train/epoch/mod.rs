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
    vfm_scales,
};
use super::feed;
use super::{MAX_AMP_SKIPS, MAX_NONFINITE_BATCHES, Trainer};
use crate::error::{Error, Result};
use crate::loss::{
    BoxLossKind, DistillAnneal, DistillConfig, LossConfig, loss_head_inputs,
    targets_from_normalized_with_weights,
};

fn batch_targets(
    shape: [usize; 4],
    rows: &[[f32; 6]],
    weights: Option<&[f32]>,
) -> folo_core::Result<Vec<crate::loss::ImageTargets>> {
    let [n, _, height, width] = shape;
    targets_from_normalized_with_weights(rows, weights, n, height as u32, width as u32)
}

// The first closed epoch is the endpoint. With no closure, use the last observed epoch.
fn distill_scale(cfg: &DistillConfig, epoch: u32, epochs: u32, closing: u32) -> f32 {
    if closing > 0 && epoch >= epochs.saturating_sub(closing) {
        return cfg.close_scale;
    }
    if cfg.anneal == DistillAnneal::None || cfg.close_scale == 1.0 || epoch == 0 {
        return 1.0;
    }
    let end = epochs.saturating_sub(closing.max(1));
    if epoch >= end {
        return cfg.close_scale;
    }
    let t = f64::from(epoch) / f64::from(end);
    let remaining = if cfg.anneal == DistillAnneal::Cosine {
        0.5 * (1.0 + (std::f64::consts::PI * t).cos())
    } else {
        1.0 - t
    };
    let floor = f64::from(cfg.close_scale);
    (floor + (1.0 - floor) * remaining) as f32
}

// Derive the gains once per epoch from the original recipe. Checkpoints and resumed runs keep
// the original gains, even when the last epochs use only supervised losses.
fn epoch_distill_cfg(cfg: &DistillConfig, epoch: u32, epochs: u32, closing: u32) -> Option<DistillConfig> {
    let scale = distill_scale(cfg, epoch, epochs, closing);
    (scale != 0.0).then(|| cfg.scaled(scale))
}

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
        if let Some(lora) = &self.lora {
            lora.freeze_bn(&self.model);
        }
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
        let closed = self.is_mosaic_closed(e);
        if self.cfg.bn_freeze_close_mosaic && closed {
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
        let epoch_distill = self.epoch_distill(e);
        let distill = epoch_distill.as_ref();
        let with_teacher = self.teacher.is_some() && distill.is_some();
        let need_kd_asg = with_teacher && distill.is_some_and(DistillConfig::needs_assignment);
        let want_cwd = with_teacher && distill.is_some_and(|d| d.cwd_gain > 0.0);
        let want_cross_kd = with_teacher && distill.is_some_and(|d| d.cross_kd_gain > 0.0);
        let want_vfm = distill.is_some_and(DistillConfig::has_vfm);
        let want_sparse_aux = self.cfg.sparse_aux_gain > 0.0;
        let want_sparse_cdn = self.cfg.sparse_cdn_gain > 0.0;
        let want_sparse_train = want_sparse_aux || want_sparse_cdn;
        let swarm_rank = self.swarm.as_ref().map_or(0, |s| s.rank());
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
            if let Some(err) = self.swarm.as_ref().and_then(super::swarm::Swarm::aborted_error) {
                return Err(err);
            }
            let (mut batch, staged, staged_vfm) = item?;
            let (received, n) = (Instant::now(), batch.len());
            let (bh, bw) = (batch.shape[2] as u32, batch.shape[3] as u32);
            if self.cfg.varies_batch_size()
                && prev_hw.is_some_and(|p| p != (bh, bw))
                && let Some(c) = &ctx
            {
                let mut idle = c.dynamic_shape_pool_budget();
                if self.cfg.multi_scale == 0.0 {
                    // Rectangles are similar enough to share most buffers: keeping more is not faster.
                    idle = idle.min(c.vram_stats().peak_live_bytes / 2);
                }
                c.trim_pool_to_budget(idle);
            }
            prev_hw = Some((bh, bw));
            let tw = (loss_cfg.pseudo_weight_gamma > 0.0 || loss_cfg.pseudo_ignore_below > 0.0)
                .then_some(batch.target_weights.as_deref())
                .flatten();
            let mut targets = batch_targets(batch.shape, &batch.targets, tw)?;
            // The distance for each side is d + margin. Keep the border even at
            // the edge of the canvas so decoding can undo it without moving the centre.
            let margin = self.model.dfl_margin() as f32;
            let cdn_pixel_targets = (want_sparse_cdn && margin > 0.0).then(|| targets.clone());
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
            if (e, k) == (0, 0) {
                self.plot_first_batch(&x, &batch);
            }
            let vfm_batch = load_vfm_batch_targets(&mut batch, staged_vfm, distill, self.device)?;
            let lr = self.sched.lr_at(self.sched.step(), &self.opt.groups()[decay]);
            if snapshot_dirty {
                snapshot.recapture()?;
                snapshot_dirty = false;
            }
            let teacher_batch =
                self.teacher.as_ref().filter(|_| with_teacher).map(|t| t.batch(&x)).transpose()?;
            let project_distill = |pyr: &[Tensor; 3]| -> Result<(Option<[Tensor; 3]>, VfmStepPreds)> {
                let s_pyr = want_cwd
                    .then(|| self.distill_adapters.as_ref().expect("cwd adapters").project_pyramid(pyr))
                    .transpose()?;
                let vp = project_vfm_scales(self.distill_adapters.as_ref(), pyr, distill)?;
                Ok((s_pyr, vp))
            };
            let project_cross = |cf: crate::model::v2::CrossKdFeatures| -> Result<_> {
                match &self.distill_adapters {
                    Some(ad) if ad.has_cross_kd() => Ok(ad.project_cross_features(&cf)?),
                    _ => Ok(cf),
                }
            };
            let (det_out, student_pyramid, vfm_preds, cross_in, aux_head_raw, sparse_out) = {
                let _amp = self.scaler.is_some().then(folo_core::autocast);
                if want_sparse_train {
                    let cdn_targets = cdn_pixel_targets.as_deref().unwrap_or(&targets);
                    let sparse_ctx = crate::model::v2::SparseTrainContext {
                        want_aux_layers: want_sparse_aux,
                        cdn: want_sparse_cdn.then(|| crate::model::v2::SparseCdnInput {
                            targets: cdn_targets,
                            cdn_cfg: crate::model::v2::CdnConfig::with_groups(self.cfg.sparse_cdn_groups),
                            loss_cfg: &loss_cfg,
                            iou_loss_gain: self.cfg.iou_loss_gain,
                            cdn_gain: self.cfg.sparse_cdn_gain,
                            seed: crate::model::v2::sparse_cdn_seed(self.cfg.seed, e, k, swarm_rank),
                        }),
                    };
                    let want_pyr = want_cwd || want_vfm;
                    let pass = self.model.forward_sparse_train(
                        &x,
                        self.aux_head.is_some(),
                        want_pyr,
                        want_cross_kd,
                        &sparse_ctx,
                    )?;
                    let aux_raw = match (&self.aux_head, pass.backbone_taps) {
                        (Some(aux_head), Some(bb_taps)) => {
                            Some(aux_head.forward([&bb_taps[0], &bb_taps[1], &bb_taps[2]])?)
                        }
                        _ => None,
                    };
                    let cross_in = pass.cross_features.map(project_cross).transpose()?;
                    let (s_pyr, vp) = match &pass.neck_pyramid {
                        Some(pyr) => project_distill(pyr)?,
                        None => (None, VfmStepPreds::default()),
                    };
                    (pass.output, s_pyr, vp, cross_in, aux_raw, pass.sparse)
                } else if let Some(aux_head) = &self.aux_head {
                    let taps = self.model.forward_training_taps(&x, want_cross_kd)?;
                    let bb_taps = taps.backbone_taps;
                    let aux_raw = aux_head.forward([&bb_taps[0], &bb_taps[1], &bb_taps[2]])?;
                    drop(bb_taps);
                    let cross_in = taps.cross_features.map(project_cross).transpose()?;
                    let (s_pyr, vp) = project_distill(&taps.neck_pyramid)?;
                    (taps.output, s_pyr, vp, cross_in, Some(aux_raw), Default::default())
                } else if want_cross_kd {
                    let (out, pyr, cross_feats) = self.model.forward_with_pyramid_and_cross_features(&x)?;
                    let cross_in = project_cross(cross_feats)?;
                    let (s_pyr, vp) = project_distill(&pyr)?;
                    (out, s_pyr, vp, Some(cross_in), None, Default::default())
                } else if want_cwd || want_vfm {
                    let (out, pyr) = self.model.forward_with_pyramid(&x)?;
                    let (s_pyr, vp) = project_distill(&pyr)?;
                    (out, s_pyr, vp, None, None, Default::default())
                } else {
                    (self.model.forward(&x)?, None, VfmStepPreds::default(), None, None, Default::default())
                }
            };
            let cross_out = match (&self.teacher, cross_in) {
                (Some(t), Some(ci)) => Some(t.cross_forward(&ci)?),
                _ => None,
            };
            drop(x);
            // Distillation adds its own gradient to the one-to-many outputs.
            let (box_raw, cls_raw) = loss_head_inputs(
                &det_out.head.box_raw,
                &det_out.head.cls_raw,
                &loss_cfg,
                teacher_batch.is_some(),
            )?;
            let aux_head_out =
                aux_head_raw.map(|(ab, ac)| loss_head_inputs(&ab, &ac, &loss_cfg, false)).transpose()?;
            let inp = StepInputs {
                e,
                n,
                box_raw,
                cls_raw,
                iou_raw: det_out.iou_raw,
                aux_box_raw: det_out.aux_box_raw,
                aux_head_out,
                sparse_aux: sparse_out.aux_layers,
                sparse_cdn_loss: sparse_out.cdn_loss,
                out: det_out.head,
                targets: &targets,
                loss_cfg: &loss_cfg,
                distill,
                o2o_cfg: &o2o_cfg,
                snapshot: &snapshot,
            };
            let vfm_inputs = VfmStepInputs { preds: vfm_preds, targets: vfm_batch };
            let step = if let Some(c) = &ctx
                && inp.can_pipe(self.device, teacher_batch.as_ref(), cross_out.as_ref())
            {
                self.run_pipelined_step(
                    c,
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
                let mut grads = step.grads.expect("finite batch produced gradients");
                if let Some(lora) = &self.lora {
                    lora.project(&mut grads)?;
                }
                self.acc.add_owned(grads)?;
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
            if let Some(err) = self.swarm.as_ref().and_then(super::swarm::Swarm::aborted_error) {
                return Err(err);
            }
            if self.stopping() || (k < nb && self.out_of_time()) {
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
        if let Some(lora) = &self.lora {
            lora.sync_ema(self.ema.as_ref())?;
        }
        let [b, c, d] = sum.map(|s| (s / finite_batches as f64) as f32);
        Ok(Some(folo_api::Loss { box_: b, cls: c, dfl: d, total: b + c + d }))
    }

    fn start_epoch(&self, e: u32) -> Result<feed::TrainSource> {
        let iter = match &self.swarm {
            Some(s) => self.loader.epoch_shard(e, s.rank(), s.size())?,
            None => self.loader.epoch(e),
        };
        feed::train_source(iter, self.device, vfm_scales(self.epoch_distill(e).as_ref()))
    }
    /// The distillation settings of epoch `e`, or `None` when it trains without any.
    fn epoch_distill(&self, e: u32) -> Option<DistillConfig> {
        let d = self.cfg.distill.as_ref()?;
        epoch_distill_cfg(d, e, self.cfg.epochs, self.mosaic_closing_epochs())
    }
    fn mosaic_closing_epochs(&self) -> u32 {
        let a = &self.cfg.augment;
        if a.mosaic > 0.0 { a.close_mosaic_epochs(self.cfg.epochs) } else { 0 }
    }
    pub(super) fn is_mosaic_closed(&self, e: u32) -> bool {
        let closing = self.mosaic_closing_epochs();
        closing > 0 && e >= self.cfg.epochs - closing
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
        if self.cfg.backbone_layer_decay != 1.0 && t < c.warmup_iters && c.warmup_bias_lr != 0.0 {
            // Scale the entire bias ramp, including its nonzero start. Use the restored base rates
            // to avoid subtractive cancellation for early layers with very small multipliers.
            let progress = t as f64 / c.warmup_iters as f64;
            let lf = self.sched.lf(t);
            for g in self.opt.groups_mut().iter_mut().filter(|g| g.name.starts_with("bias.backbone.")) {
                let start = c.warmup_bias_lr * (g.base_lr / self.resolved.lr0);
                g.lr = start + (g.base_lr * lf - start) * progress;
            }
        } else if self.cfg.backbone_lr_scale != 1.0 && t < c.warmup_iters && c.warmup_bias_lr != 0.0 {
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
        let lf = self.sched.effective_lf(self.sched.step());
        if let Some(lora) = &mut self.lora {
            lora.stepped(self.ema.as_ref().map(|e| e.decay_at_with_lf(e.updates() + 1, lf)))?;
        }
        if let Some(ema) = &mut self.ema {
            ema.update_with_lf(&self.model, lf)?;
        }
        self.sched.advance();
        Ok(true)
    }
    fn eta(&self, e: u32, k: usize, clock: &Clock) -> f64 {
        (eta_s(clock, self.nb, e, k, self.cfg.epochs, |ep| self.mosaic_phase(ep)) * 10.0).round() / 10.0
    }
    /// About how long epoch `e` takes, with its validation and files.
    pub(super) fn epoch_seconds(&self, e: u32, clock: &Clock) -> f64 {
        let after = clock.val.unwrap_or(0.0) + clock.other.unwrap_or(0.0);
        self.nb as f64 * clock.without_first_epoch().per_batch(self.mosaic_phase(e)) + after
    }
    fn mosaic_phase(&self, e: u32) -> usize {
        let a = &self.cfg.augment;
        usize::from(!(a.mosaic > 0.0 && a.mosaic_active(e, self.cfg.epochs)))
    }
}

#[derive(Clone, Copy, Default)]
pub(super) struct Clock {
    pub(super) batches: [usize; 2],
    pub(super) wall: [f64; 2],
    pub(super) step: [f64; 2],
    pub(super) val: Option<f64>,
    pub(super) other: Option<f64>,
    /// `batches`, `wall` and `step` after the first epoch.
    pub(super) first: Option<([usize; 2], [f64; 2], [f64; 2])>,
}

impl Clock {
    pub(super) fn ended_epoch(&mut self, val: f64, other: f64) {
        let lean = |old: Option<f64>, new: f64| Some(old.map_or(new, |o| (o + new) / 2.0));
        (self.val, self.other) = (lean(self.val, val), lean(self.other, other));
        self.first.get_or_insert((self.batches, self.wall, self.step));
    }
    /// The first epoch also compiles shaders. This leaves it out once there is another.
    fn without_first_epoch(&self) -> Clock {
        let mut later = *self;
        if let Some((batches, wall, step)) = self.first.filter(|f| f.0 != self.batches) {
            for phase in 0..2 {
                later.batches[phase] -= batches[phase];
                later.wall[phase] -= wall[phase];
                later.step[phase] -= step[phase];
            }
        }
        later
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
    for (val, count, info, warn) in [
        (
            gamma,
            soft,
            format!(
                "With loss.pseudo_weight_gamma {gamma}, available soft scores downweight {soft}/{total} training boxes"
            ),
            "loss.pseudo_weight_gamma is enabled, but training labels show no soft weights below 1.0.",
        ),
        (
            ignore_below,
            ignored,
            format!(
                "With loss.pseudo_ignore_below {ignore_below}, available soft scores mask {ignored}/{total} training boxes as ignore regions"
            ),
            "loss.pseudo_ignore_below is enabled, but training labels show no soft scores below the threshold.",
        ),
    ] {
        if val > 0.0 {
            logs.push((LogLevel::Info, info));
            if count == 0 {
                logs.push((
                    LogLevel::Warn,
                    format!(
                        "{warn} Check YOLO soft_scores.jsonl or COCO score fields. Custom datasets may supply scores only in get()."
                    ),
                ));
            }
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
