//! The run loop ([`Trainer::run`]): epochs, validation, early stopping, the summary, and status/log events.

use std::time::Instant;

use folo_api::{LogLevel, RunEvent, RunStatus};
use folo_nn::Module;
use folo_nn::io::BestState;

use super::device::{device_loss_message, device_lost, failure_report, resume_advice};
use super::epoch::Clock;
use super::{OptimizerChoice, TrainSummary, Trainer};
use crate::error::{Error, Result};
use crate::val::{ValConfig, ValResult, val_metrics, validate_detector};

/// Whether early stopping has triggered after `completed_epochs` finished (1-based count) given `best` and
/// `patience`. `patience == 0` disables early stopping.
pub fn early_stopped_at(completed_epochs: u64, best: &BestState, patience: u32) -> bool {
    patience > 0
        && completed_epochs > 0
        && best.fitness.is_some()
        && (completed_epochs.min(i64::MAX as u64) as i64 - 1).saturating_sub(best.epoch) >= patience as i64
}

/// Early stopping (§8.7): record `fitness` of 0-based epoch `e` in `best`, returning `(improved, stop)`.
/// `patience == 0` disables early stopping.
pub fn update_best(best: &mut BestState, e: u32, fitness: f64, patience: u32) -> (bool, bool) {
    let improved = fitness.is_finite() && best.fitness.is_none_or(|b| fitness > b);
    if improved {
        *best = BestState { epoch: e as i64, fitness: Some(fitness) };
    }
    (improved, early_stopped_at(u64::from(e) + 1, best, patience))
}

impl Trainer {
    pub(super) fn log_info(&mut self, msg: impl Into<String>) {
        self.emitter.log(LogLevel::Info, msg);
    }

    fn log_warn(&mut self, msg: impl Into<String>) {
        self.emitter.log(LogLevel::Warn, msg);
    }

    /// Run to the end (all epochs, early stopping, or the stop flag).
    pub fn run(&mut self) -> Result<TrainSummary> {
        self.check_at_boundary()?;
        config_error_if!(
            self.cfg.start_record && self.swarm.is_some(),
            "start_record works on one machine, with one or more devices; this run is one worker of several"
        );
        let r = self.keep_start_record().and_then(|()| self.run_unreported());
        self.report_end(r)
    }

    /// Refuses to continue a trainer that stopped inside an epoch.
    pub(super) fn check_at_boundary(&self) -> Result<()> {
        config_error_if!(
            !self.at_boundary,
            "this run stopped inside epoch {}; continue it with Trainer::resume from its last checkpoint",
            self.epoch + 1
        );
        Ok(())
    }

    /// [`Self::run`] with the raw error and no final status event: a local swarm picks the root cause
    /// among its ranks first, then reports it once through rank 0's [`Self::report_end`].
    pub(super) fn run_unreported(&mut self) -> Result<TrainSummary> {
        /// Drops the epoch fed ahead when the run ends, also by a panic. Its feeder thread would otherwise wait
        /// with staged GPU buffers for as long as the trainer lives.
        struct EndPrefetch<'a>(&'a mut Trainer);
        impl Drop for EndPrefetch<'_> {
            fn drop(&mut self) {
                self.0.prefetched = None;
            }
        }
        self.describe_run_to_trackers();
        self.emitter.status(RunStatus::Running, None);
        let run = EndPrefetch(self);
        let r = run.0.run_inner();
        let written = run.0.settle_write();
        r.and_then(|s| written.map(|()| s))
    }

    pub(super) fn report_end(&mut self, r: Result<TrainSummary>) -> Result<TrainSummary> {
        // Not when this trainer's epochs end: other ranks of a local swarm and an epoch fed ahead may still load images
        // then. By now all of them have ended.
        self.finish_disk_cache();
        match r {
            Ok(s) => {
                self.emitter.ended(s.status, s.time_limit.then_some("time_limit"));
                Ok(s)
            }
            Err(e) => {
                let lost = device_lost(&e);
                let last = self.last_saved.as_ref().map(|(p, n)| (p.as_path(), *n));
                // Running out of memory keeps its own error and code, so its resume command is a log line.
                let oom_resume = last.filter(|_| e.is_gpu_out_of_memory()).map(|l| resume_advice(Some(l)));
                let e = if lost { Error::Failed(device_loss_message(&e, last)) } else { e };
                let (line, message) = failure_report(&e, lost);
                self.emitter.log(LogLevel::Error, line);
                if let Some(advice) = oom_resume {
                    self.log_info(advice);
                }
                self.emitter.failed(e.code(), message);
                Err(e)
            }
        }
    }

    fn emit_startup_logs(&mut self) {
        for (level, msg) in std::mem::take(&mut self.pending_logs) {
            self.emitter.log(level, msg);
        }
        let c = self.sched.contract();
        let musgd = if self.resolved.kind == folo_nn::optim::OptimKind::MuSgd {
            let norm = self.cfg.musgd.normuon_beta2.map_or(String::new(), |b| format!(" normuon {b}"));
            let caut = if self.cfg.musgd.cautious { " cautious" } else { "" };
            format!(" muon {} sgd {}{norm}{caut}", self.resolved.musgd.muon, self.resolved.musgd.sgd)
        } else {
            String::new()
        };
        let ema = self.ema.as_ref().map_or_else(String::new, |e| match e.contract().power {
            Some(p) => format!(", EMA PC-PEMA (γ₀ {}, ρ {}, t₀ {})", p.gamma_0, p.rho, p.t_0),
            None => format!(", EMA window {:.0} steps", 1.0 / (1.0 - e.contract().decay)),
        });
        let opt_tag = if self.cfg.optimizer == OptimizerChoice::Auto { "auto →" } else { "optimizer" };
        let sched_tag = self.cfg.effective_lr_schedule().as_str();
        self.log_info(format!(
            "{} ({} params, {} classes) on {}: {} train / {} val images at {}px, batch {} × accumulate {}, \
             {opt_tag} {} lr0 {} momentum {}{musgd}, schedule {sched_tag}, {} batches = {} optimizer steps per epoch, warmup {} steps{ema}",
            self.model.arch(), self.model.num_parameters(), self.data.classes.len(), self.device,
            self.data.train.len(), self.data.val.len(), self.cfg.imgsz, self.cfg.batch, self.accumulate,
            self.resolved.kind.as_str(), self.resolved.lr0, self.resolved.momentum,
            self.nb, c.steps_per_epoch, c.warmup_iters,
        ));
        // A run that was saved before its first epoch also resumes at epoch 0, but from a file.
        if self.epoch == 0 && self.last_saved.is_none() {
            let (images, classes) = (self.schedule_images(), self.data.classes.len());
            let hint = super::optim::step_weight_hint(&self.cfg, &self.resolved, images, classes);
            hint.into_iter().for_each(|h| self.log_info(h));
        }
        if let Some(s) = super::view::summary(&self.cfg, &self.data) {
            self.log_info(s);
        }
        self.log_disk_cache();
        if self.cfg.repeat_factor_t > 0.0 {
            let (n_raw, n_epoch) = (self.data.train.len(), self.loader.epoch_len());
            let factor = n_epoch as f64 / n_raw.max(1) as f64;
            self.log_info(format!(
                "repeat-factor sampling: t={}, epoch samples {n_raw} -> {n_epoch} ({factor:.2}×, {} batches/epoch)",
                self.cfg.repeat_factor_t, self.loader.batches_per_epoch(),
            ));
        }
        if self.model.has_o2o() {
            self.log_info("head o2o: dual assignment (one-to-many + one-to-one losses, weights 0.8 / 0.2 → 0.1 / 0.9 over the run); validation uses the one-to-one head without NMS");
        }
        if let Some(lora) = &self.lora {
            let (summary, warning) = (lora.summary(&self.model), lora.size_warning());
            self.log_info(summary);
            warning.into_iter().for_each(|w| self.log_warn(w));
        }
        if let Some(aux) = &self.aux_head {
            self.log_info(format!(
                "aux backbone head: training-only P3/P4/P5 deep supervision (aux_head_gain {}, {} training-only params, 0 inference params)",
                self.cfg.aux_head_gain, aux.num_parameters()
            ));
        }
        self.warnings.iter().for_each(|w| self.emitter.log(LogLevel::Warn, w.clone()));
        if let Some(s) = &self.scaler {
            self.log_info(format!(
                "mixed precision: f16 activations, convolutions and matrix products on tensor cores, f32 master \
                 weights, loss and BatchNorm statistics; loss scale {} (×{} every {} finite steps, ×{} on overflow)",
                s.scale(), s.growth_factor(), s.growth_interval(), s.backoff_factor()
            ));
        }
        if self.data.val.is_empty() {
            self.log_warn("the dataset has no validation images; validating on the training split");
        }
    }

    fn run_inner(&mut self) -> Result<TrainSummary> {
        if let Some(dir) = &self.opts_dir {
            let p = dir.join("config.json");
            std::fs::write(&p, serde_json::to_string_pretty(&self.run_config()).expect("config serialises"))
                .map_err(|e| Error::io(&p, e))?;
        }
        self.emit_startup_logs();
        let mut plots = self.start_plots();
        self.time.start(self.epoch);
        let (run_start, mut clock, epochs) = (Instant::now(), Clock::default(), self.cfg.epochs);
        let (mut stopped, mut early_stopped, mut epoch_logs) = (false, false, Vec::new());
        if self.epoch < epochs && early_stopped_at(u64::from(self.epoch), &self.best, self.cfg.patience) {
            self.log_info(format!(
                "early stopping: the run already stopped after epoch {} (best epoch {})",
                self.epoch,
                self.best.epoch + 1
            ));
            early_stopped = true;
        }
        while self.epoch < epochs && !early_stopped {
            if let Some(err) = self.swarm.as_ref().and_then(super::swarm::Swarm::aborted_error) {
                return Err(err);
            }
            if self.stopping() {
                stopped = true;
                break;
            }
            let (e, a) = (self.epoch, &self.cfg.augment);
            let mosaic_just_closed =
                e > 0 && a.mosaic > 0.0 && a.mosaic_active(e - 1, epochs) && !a.mosaic_active(e, epochs);
            if mosaic_just_closed {
                self.log_info(format!(
                    "closing mosaic for the last {} epochs",
                    a.close_mosaic_epochs(epochs)
                ));
            }
            let (t0, batches_before) = (Instant::now(), clock.wall[0] + clock.wall[1]);
            self.at_boundary = false;
            let Some(mut train_loss) = self.train_epoch(e, &mut clock)? else {
                stopped = true;
                break;
            };
            if self.swarm.is_some() {
                self.average_swarm(e, 0, Some(&mut train_loss))?;
                if self.stopping() {
                    stopped = true;
                    break;
                }
            }
            let follower = self.swarm.as_ref().is_some_and(|s| s.rank() != 0);
            if self.cfg.ema_bn_recalibrate_batches > 0
                && self.ema.is_some()
                && (e + 1 == epochs || mosaic_just_closed)
            {
                if self.cfg.bn_freeze_close_mosaic && self.is_mosaic_closed(e) {
                    if !follower {
                        self.log_info(format!(
                            "epoch {}: skipped EMA BatchNorm recalibration because bn_freeze_close_mosaic froze BatchNorm running statistics",
                            e + 1
                        ));
                    }
                } else if self.lora.as_ref().is_some_and(|l| !l.trains_bn()) {
                    self.log_info(format!(
                        "epoch {}: skipped EMA BatchNorm recalibration because LoRA keeps the pretrained running statistics (lora_train_bn trains them)",
                        e + 1
                    ));
                } else if !follower || e + 1 < epochs {
                    self.recalibrate_ema_bn(e)?;
                }
            }
            // Only the leader validates and publishes a checkpoint. Followers wait for its
            // early-stop decision and counters before entering the next shuffled epoch.
            if follower {
                self.epoch = e + 1;
                let ended = self.finish_swarm_epoch(false)?;
                early_stopped = ended && !self.time.reached;
                stopped = self.stopping() || self.time.reached;
                if stopped {
                    break;
                }
                continue;
            }
            if self.swarm.is_some() {
                self.reconcile_swarm_scalers(e + 1)?;
                if self.stopping() {
                    stopped = true;
                    break;
                }
            }
            if let Some(err) = self.swarm.as_ref().and_then(super::swarm::Swarm::aborted_error) {
                return Err(err);
            }
            let val = self.validate_epoch()?;
            let metrics = val_metrics(&val.report);
            let (improved, stop) =
                update_best(&mut self.best, e, val.report.map50_95 as f64, self.cfg.patience);
            if improved {
                self.best_metrics = Some(metrics.clone());
            }
            (self.epoch, self.at_boundary) = (e + 1, true);
            let files = self.epoch_files(e, improved, &metrics, &val.samples)?;
            // Only now that the last checkpoint is written: a warning held back with it is lost if it fails.
            self.check_disk_cache();
            let duration_s = t0.elapsed().as_secs_f64();
            if let Some(s) = &self.swarm {
                let epoch_images = self.loader.epoch_len();
                self.log_info(format!(
                    "swarm epoch {} on {} GPUs processed {epoch_images} images at {:.1} images/s including averaging and validation. Step rates are for the leader alone.",
                    e + 1, s.size(), epoch_images as f64 / duration_s.max(1e-9)
                ));
            }
            clock.ended_epoch(
                val.seconds,
                (duration_s - (clock.wall[0] + clock.wall[1] - batches_before) - val.seconds).max(0.0),
            );
            let ep = folo_api::Epoch { epoch: e + 1, train_loss, val: metrics, duration_s };
            if let Some(w) = plots.as_mut().and_then(|p| p.add(&ep, improved.then_some(val.report))) {
                self.log_warn(w);
            }
            epoch_logs.push(ep.clone());
            self.stage_epoch_for_trackers();
            self.write_epoch_files(files, RunEvent::Epoch(ep))?;
            let no_time = !stop && !self.stopping() && self.no_time_for_next_epoch(&clock);
            if self.swarm.is_some() {
                self.finish_swarm_epoch(stop || no_time)?;
            }
            if let Some(mut hook) = self.after_epoch.take() {
                let res = if hook.pauses(self.epoch) {
                    self.settle_write().map(|()| hook.pause(self.epoch, &self.stop))
                } else {
                    Ok(())
                };
                self.after_epoch = Some(hook);
                res?;
            }
            if stop {
                self.log_info(format!(
                    "early stopping: no fitness gain for {} epochs (best epoch {})",
                    self.cfg.patience,
                    self.best.epoch + 1
                ));
                early_stopped = true;
                break;
            }
            if no_time {
                stopped = true;
                break;
            }
        }
        self.settle_write()?;
        if let Some(w) = plots.and_then(super::plots::RunPlots::finish) {
            self.log_warn(w);
        }
        // A stop inside an epoch comes before the averaged weights are brought up to date.
        if let Some(lora) = &self.lora {
            lora.sync_ema(self.ema.as_ref())?;
        }
        let status = if stopped {
            self.log_info(format!("stopped after {} completed epochs", self.epoch));
            RunStatus::Stopped
        } else {
            self.log_info(format!(
                "finished {} epochs in {:.1} s",
                self.epoch,
                run_start.elapsed().as_secs_f64()
            ));
            RunStatus::Completed
        };
        let (last, best_weights) = self.opts_dir.as_ref().map_or((None, None), |dir| {
            let (l, b) = (dir.join("weights/last.folo"), dir.join("weights/best.folo"));
            (l.is_file().then_some(l), b.is_file().then_some(b))
        });
        Ok(TrainSummary {
            status,
            epochs_completed: self.epoch,
            early_stopped,
            time_limit: self.time.reached,
            best: self.best.fitness.map(|f| (self.best.epoch as u32 + 1, f)),
            best_metrics: self.best_metrics.clone(),
            epochs: epoch_logs,
            last,
            best_weights,
        })
    }

    fn recalibrate_ema_bn(&mut self, e: u32) -> Result<()> {
        let Some(ema) = &self.ema else { return Ok(()) };
        let freeze_backbone = e < self.cfg.freeze_backbone_epochs;
        let seed = self.cfg.seed.wrapping_add(0x424e_5245).wrapping_add(e as u64);
        let report = super::bn_recal::recalibrate_bn_stats_with_options(
            ema.module(),
            self.data.train.clone(),
            super::bn_recal::BnRecalOptions {
                imgsz: self.cfg.imgsz,
                batch_size: self.cfg.batch,
                workers: self.cfg.workers,
                seed,
                max_batches: self.cfg.ema_bn_recalibrate_batches,
                freeze_backbone,
            },
        )?;
        if report.restored_on_nonfinite {
            self.log_warn(format!(
                "epoch {}: EMA BatchNorm recalibration hit non-finite statistics over {} clean batches; restored previous running stats",
                e + 1, report.batches
            ));
        } else if report.batches > 0 {
            let (scope, note) = if freeze_backbone {
                ("non-backbone EMA BatchNorm", "; backbone frozen by freeze_backbone_epochs")
            } else {
                ("EMA BatchNorm", "")
            };
            self.log_info(format!(
                "epoch {}: recalibrated {} {scope} layers over {} clean batches ({} images{note})",
                e + 1,
                report.layers,
                report.batches,
                report.images
            ));
        }
        Ok(())
    }

    fn validate_epoch(&mut self) -> Result<ValResult> {
        let ds = if self.data.val.is_empty() { self.data.train.clone() } else { self.data.val.clone() };
        let vc =
            ValConfig { workers: self.cfg.workers, ..ValConfig::new(self.cfg.imgsz, self.cfg.val_batch()) };
        let source = self.ema.as_ref().map_or(&self.model, |e| e.module());
        let fused = source.fused_eval_clone()?;
        fused.set_forward_plans(true);
        validate_detector(&fused, ds, &vc)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn update_best_ignores_nonfinite_fitness_and_does_not_poison_best_state() {
        let mut best = BestState::default();
        for (e, v, p) in [(0, f64::NAN, 1), (1, f64::INFINITY, 1), (2, f64::NEG_INFINITY, 0)] {
            assert_eq!(update_best(&mut best, e, v, p), (false, false));
            assert_eq!(best, BestState::default());
        }
        assert_eq!(update_best(&mut best, 3, 0.42, 2), (true, false));
        assert_eq!(best, BestState { epoch: 3, fitness: Some(0.42) });
        assert_eq!(update_best(&mut best, 4, f64::INFINITY, 2), (false, false));
        assert_eq!(update_best(&mut best, 5, f64::NAN, 2), (false, true));
        assert_eq!(best, BestState { epoch: 3, fitness: Some(0.42) });
    }
}
