//! Epoch, step-budget, and co-training execution loops (`train_epoch`, `run_steps`, `run`) for
//! [`super::OmniTrainer`].

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use folo_data::world::{SequenceBatch, SequenceEpochIter};
use folo_nn::Module;
use folo_nn::io::BestState;
use folo_vision::loss::o2m_weight;

use super::super::checkpoint::{BEST_STAGING_FILENAME, hash_file_128};
use super::super::config::{OmniEpochReport, OmniTrainSummary};
use super::super::latent::OmniLatentEpochIter;
use super::step::{
    PendingMicrobatchLoss, RestoreGrad, accumulate_loss_sums, average_loss_sums, flush_pending_window,
    resolve_single_pending, snapshot_model_cpu,
};
use super::val::{ValMetrics, compute_epoch_fitness};
use super::{BestWeights, OmniTrainer, TrainDataSource};
use crate::error::{OmniError, Result};
use crate::objective::{NUM_LOSS_SLOTS, OmniLossValues};

enum WorldEpochIter {
    Pixel(SequenceEpochIter),
    Latent(OmniLatentEpochIter),
}

impl Iterator for WorldEpochIter {
    type Item = Result<SequenceBatch>;

    fn next(&mut self) -> Option<Self::Item> {
        match self {
            Self::Pixel(it) => it.next().map(|r| r.map_err(OmniError::from)),
            Self::Latent(it) => it.next(),
        }
    }
}

/// Outcome of executing a step-capped training budget via [`OmniTrainer::run_steps`].
#[derive(Debug, Clone)]
pub struct OmniStepBudgetOutcome {
    /// Completed full epochs (`start_epoch` plus any full epochs finished during this call).
    pub epochs_completed: u32,
    /// Attempted optimizer step windows executed during this call (`<= max_steps`).
    pub steps_taken: u64,
    /// Number of attempted step windows skipped due to non-finite loss or gradient overflow (e.g. AMP).
    pub steps_skipped: u64,
    /// Cumulative applied optimizer steps completed across the trainer's lifetime (`step_count()`).
    pub steps_completed: u64,
    /// Sample-weighted loss values of the most recently completed optimizer step window.
    pub final_train_loss: OmniLossValues,
    /// `true` if `stop_flag` interrupted execution before `max_steps` was reached.
    pub stopped: bool,
}

type StepCallback<'a> = dyn FnMut(u64, u64, bool, &OmniLossValues) + Send + 'a;

struct EpochBatchStats {
    train_loss: OmniLossValues,
    last_step_loss: OmniLossValues,
    steps_taken: u64,
    steps_skipped: u64,
    finished_epoch: bool,
    stopped: bool,
}

impl OmniTrainer {
    pub(super) fn ensure_aux_reattached(&self) -> Result<()> {
        if self.pending_aux_resume.as_ref().is_some_and(|s| s.used_aux_vision) && self.aux_vision.is_none() {
            return Err(OmniError::Invalid(
                "resumed checkpoint was co-trained with an auxiliary vision dataset; reattach it via OmniTrainer::with_aux_vision_dataset before running"
                    .into(),
            ));
        }
        Ok(())
    }

    /// Peek and co-accumulate an auxiliary vision batch when due on a finite world window without
    /// permanently consuming the batch or advancing the cadence until `apply_optimizer_step` succeeds.
    ///
    /// Returns `(window_finite, aux_ran)`.
    pub(super) fn maybe_accumulate_aux_vision(
        &mut self,
        window_samples: usize,
        window_finite: bool,
        o2m_w: f32,
        sums: &mut [f64; NUM_LOSS_SLOTS],
        win_sums: &mut [f64; NUM_LOSS_SLOTS],
    ) -> Result<(bool, bool)> {
        if !window_finite
            || !self.aux_vision.as_ref().is_some_and(|aux| aux.is_due(self.cfg.aux_vision_every))
        {
            return Ok((window_finite, false));
        }
        let pending = self.aux_vision.as_mut().expect("checked").take_pending_batch()?;
        let aux_scale = (window_samples.max(1) as f32) * self.cfg.aux_vision_weight;
        let res = self.forward_backward_vision_microbatch(&pending.batch, aux_scale, o2m_w);
        self.aux_vision.as_mut().expect("checked").put_back_pending(pending);
        let (aux_bl, aux_finite) = resolve_single_pending(res?)?;
        if aux_finite {
            let weighted_aux = OmniLossValues {
                total: aux_bl.det * self.cfg.aux_vision_weight,
                det: aux_bl.det,
                ..OmniLossValues::default()
            };
            accumulate_loss_sums(sums, &weighted_aux, window_samples as f64);
            accumulate_loss_sums(win_sums, &weighted_aux, window_samples as f64);
        }
        Ok((aux_finite, true))
    }

    /// Shared batch/accumulation loop powering both [`Self::train_epoch`] and [`Self::run_steps`].
    fn run_epoch_batches(
        &mut self,
        epoch: u32,
        step_limit: Option<u64>,
        stop_flag: Option<&AtomicBool>,
        mut on_step: Option<&mut StepCallback<'_>>,
    ) -> Result<EpochBatchStats> {
        self.ensure_aux_reattached()?;
        if stop_flag.is_some_and(|f| f.load(Ordering::Acquire)) {
            return Ok(EpochBatchStats {
                train_loss: OmniLossValues::default(),
                last_step_loss: OmniLossValues::default(),
                steps_taken: 0,
                steps_skipped: 0,
                finished_epoch: false,
                stopped: true,
            });
        }
        self.model.train();
        let _freeze_guard = (epoch < self.cfg.freeze_encoder_epochs)
            .then(|| RestoreGrad::freeze_encoder_and_neck(&self.model));

        let batches_per_epoch = self.source.batches_per_epoch();
        let steps_per_epoch = batches_per_epoch.div_ceil(self.cfg.grad_accum_steps).max(1) as u64;
        let o2m_w = o2m_weight(epoch, self.cfg.epochs);

        let mut sums = [0.0f64; NUM_LOSS_SLOTS];
        let mut epoch_samples = 0u64;
        let mut finite_samples = 0u64;
        let mut win_sums = [0.0f64; NUM_LOSS_SLOTS];
        let mut win_finite_samples = 0u64;
        let mut pending_window: Vec<(PendingMicrobatchLoss, usize)> =
            Vec::with_capacity(self.cfg.grad_accum_steps.min(batches_per_epoch));
        let mut accum_in_window = 0usize;
        let mut window_samples = 0usize;
        let mut steps_taken = 0u64;
        let mut steps_skipped = 0u64;
        let mut last_step_loss = OmniLossValues::default();
        let mut finished_epoch = true;
        let mut stopped = false;

        enum ActiveEpochIter {
            World { iter: WorldEpochIter, prefix_offset: usize, has_rewards: bool, has_dones: bool },
            Vision { iter: folo_data::EpochIter },
        }
        let active = match &self.source {
            TrainDataSource::World { loader, loader_prefix_offset, has_rewards, has_dones, .. } => {
                ActiveEpochIter::World {
                    iter: WorldEpochIter::Pixel(loader.epoch(epoch)),
                    prefix_offset: *loader_prefix_offset,
                    has_rewards: *has_rewards,
                    has_dones: *has_dones,
                }
            }
            TrainDataSource::LatentWorld { loader, loader_prefix_offset, has_rewards, has_dones, .. } => {
                ActiveEpochIter::World {
                    iter: WorldEpochIter::Latent(loader.epoch(epoch)),
                    prefix_offset: *loader_prefix_offset,
                    has_rewards: *has_rewards,
                    has_dones: *has_dones,
                }
            }
            TrainDataSource::Vision { loader, .. } => ActiveEpochIter::Vision { iter: loader.epoch(epoch) },
        };

        let is_world = matches!(active, ActiveEpochIter::World { .. });
        match active {
            ActiveEpochIter::World { iter, prefix_offset, has_rewards, has_dones } => {
                for (batch_idx, batch_res) in iter.enumerate() {
                    if stop_flag.is_some_and(|f| f.load(Ordering::Acquire)) {
                        pending_window.clear();
                        self.acc.zero();
                        stopped = true;
                        finished_epoch = false;
                        break;
                    }
                    let batch = batch_res?;
                    let b_n = batch.len();
                    if b_n == 0 {
                        continue;
                    }
                    let pending = self.forward_backward_world_microbatch(
                        &batch,
                        b_n as f32,
                        prefix_offset,
                        steps_per_epoch,
                        has_rewards,
                        has_dones,
                        o2m_w,
                    )?;
                    pending_window.push((pending, b_n));
                    epoch_samples += b_n as u64;
                    window_samples += b_n;
                    accum_in_window += 1;

                    let is_last = batch_idx + 1 == batches_per_epoch;
                    if accum_in_window >= self.cfg.grad_accum_steps || is_last {
                        let aux_due =
                            self.aux_vision.as_ref().is_some_and(|aux| aux.is_due(self.cfg.aux_vision_every));
                        let (applied, step_loss, world_loss) = if !aux_due {
                            let applied = self.flush_and_apply_window_no_aux(
                                &mut pending_window,
                                window_samples,
                                &mut sums,
                                &mut finite_samples,
                                &mut win_sums,
                                &mut win_finite_samples,
                            )?;
                            if applied && let Some(ref mut aux) = self.aux_vision {
                                aux.commit_step(self.cfg.aux_vision_every, false);
                            }
                            let sl = average_loss_sums(&win_sums, win_finite_samples, window_samples as u64);
                            (applied, sl, sl)
                        } else {
                            let world_finite = flush_pending_window(
                                &mut pending_window,
                                &mut sums,
                                &mut finite_samples,
                                &mut win_sums,
                                &mut win_finite_samples,
                            )?;
                            let world_loss =
                                average_loss_sums(&win_sums, win_finite_samples, window_samples as u64);
                            let (window_finite, aux_ran) = self.maybe_accumulate_aux_vision(
                                window_samples,
                                world_finite,
                                o2m_w,
                                &mut sums,
                                &mut win_sums,
                            )?;
                            let applied = self.apply_optimizer_step(window_samples, window_finite)?;
                            if applied && let Some(ref mut aux) = self.aux_vision {
                                aux.commit_step(self.cfg.aux_vision_every, aux_ran);
                            }
                            let sl = average_loss_sums(&win_sums, win_finite_samples, window_samples as u64);
                            (applied, sl, world_loss)
                        };
                        if applied {
                            self.record_committed_task_balance(&world_loss);
                        }
                        last_step_loss = step_loss;
                        steps_taken += 1;
                        if !applied {
                            steps_skipped += 1;
                        }
                        accum_in_window = 0;
                        window_samples = 0;
                        win_sums = [0.0f64; NUM_LOSS_SLOTS];
                        win_finite_samples = 0;
                        if let Some(ref mut cb) = on_step {
                            cb(steps_taken, self.optimizer.step_count(), applied, &step_loss);
                        }
                        if step_limit.is_some_and(|limit| steps_taken >= limit) {
                            if !is_last {
                                finished_epoch = false;
                            }
                            break;
                        }
                    }
                }
            }
            ActiveEpochIter::Vision { iter } => {
                for (batch_idx, batch_res) in iter.enumerate() {
                    if stop_flag.is_some_and(|f| f.load(Ordering::Acquire)) {
                        pending_window.clear();
                        self.acc.zero();
                        stopped = true;
                        finished_epoch = false;
                        break;
                    }
                    let batch = batch_res?;
                    let b_n = batch.len();
                    if b_n == 0 {
                        continue;
                    }
                    let pending = self.forward_backward_vision_microbatch(&batch, b_n as f32, o2m_w)?;
                    pending_window.push((pending, b_n));
                    epoch_samples += b_n as u64;
                    window_samples += b_n;
                    accum_in_window += 1;

                    let is_last = batch_idx + 1 == batches_per_epoch;
                    if accum_in_window >= self.cfg.grad_accum_steps || is_last {
                        let applied = self.flush_and_apply_window_no_aux(
                            &mut pending_window,
                            window_samples,
                            &mut sums,
                            &mut finite_samples,
                            &mut win_sums,
                            &mut win_finite_samples,
                        )?;
                        let step_loss =
                            average_loss_sums(&win_sums, win_finite_samples, window_samples as u64);
                        last_step_loss = step_loss;
                        steps_taken += 1;
                        if !applied {
                            steps_skipped += 1;
                        }
                        accum_in_window = 0;
                        window_samples = 0;
                        win_sums = [0.0f64; NUM_LOSS_SLOTS];
                        win_finite_samples = 0;
                        if let Some(ref mut cb) = on_step {
                            cb(steps_taken, self.optimizer.step_count(), applied, &step_loss);
                        }
                        if step_limit.is_some_and(|limit| steps_taken >= limit) {
                            if !is_last {
                                finished_epoch = false;
                            }
                            break;
                        }
                    }
                }
            }
        }

        if !stopped && accum_in_window > 0 {
            let aux_due =
                is_world && self.aux_vision.as_ref().is_some_and(|aux| aux.is_due(self.cfg.aux_vision_every));
            let (applied, step_loss, world_loss) = if !aux_due {
                let applied = self.flush_and_apply_window_no_aux(
                    &mut pending_window,
                    window_samples,
                    &mut sums,
                    &mut finite_samples,
                    &mut win_sums,
                    &mut win_finite_samples,
                )?;
                if is_world
                    && applied
                    && let Some(ref mut aux) = self.aux_vision
                {
                    aux.commit_step(self.cfg.aux_vision_every, false);
                }
                let sl = average_loss_sums(&win_sums, win_finite_samples, window_samples as u64);
                (applied, sl, sl)
            } else {
                let world_finite = flush_pending_window(
                    &mut pending_window,
                    &mut sums,
                    &mut finite_samples,
                    &mut win_sums,
                    &mut win_finite_samples,
                )?;
                let world_loss = average_loss_sums(&win_sums, win_finite_samples, window_samples as u64);
                let (window_finite, aux_ran) = self.maybe_accumulate_aux_vision(
                    window_samples,
                    world_finite,
                    o2m_w,
                    &mut sums,
                    &mut win_sums,
                )?;
                let applied = self.apply_optimizer_step(window_samples, window_finite)?;
                if applied && let Some(ref mut aux) = self.aux_vision {
                    aux.commit_step(self.cfg.aux_vision_every, aux_ran);
                }
                let sl = average_loss_sums(&win_sums, win_finite_samples, window_samples as u64);
                (applied, sl, world_loss)
            };
            if is_world && applied {
                self.record_committed_task_balance(&world_loss);
            }
            last_step_loss = step_loss;
            steps_taken += 1;
            if !applied {
                steps_skipped += 1;
            }
            if let Some(ref mut cb) = on_step {
                cb(steps_taken, self.optimizer.step_count(), applied, &step_loss);
            }
        }

        Ok(EpochBatchStats {
            train_loss: average_loss_sums(&sums, finite_samples, epoch_samples),
            last_step_loss,
            steps_taken,
            steps_skipped,
            finished_epoch,
            stopped,
        })
    }

    /// Execute one full training epoch `epoch` (`0`-based), optional validation, and checkpoint writes.
    ///
    /// Returns `Ok(None)` if `stop_flag` was triggered before the epoch completed.
    pub fn train_epoch(
        &mut self,
        epoch: u32,
        stop_flag: Option<&AtomicBool>,
    ) -> Result<Option<OmniEpochReport>> {
        self.ensure_aux_reattached()?;
        let epoch_start = Instant::now();
        let stats = self.run_epoch_batches(epoch, None, stop_flag, None)?;
        if stats.stopped {
            return Ok(None);
        }
        let train_loss = stats.train_loss;
        let epochs_done = epoch + 1;
        self.start_epoch = epochs_done;

        let should_val = self.cfg.val_every > 0
            && (epochs_done.is_multiple_of(self.cfg.val_every) || epochs_done == self.cfg.epochs);

        let val = if should_val { self.run_validation()? } else { ValMetrics::default() };
        let (fitness, from_val) =
            compute_epoch_fitness(self.cfg.mode, self.cfg.best_metric, &val, &train_loss);

        let is_best = fitness.is_finite()
            && if from_val && !self.best_from_val {
                true
            } else if !from_val && self.best_from_val {
                false
            } else {
                self.best.fitness.is_none_or(|prev| !prev.is_finite() || fitness > prev)
            };
        let new_best_psnr = if from_val { val.val_psnr_1step.filter(|v| v.is_finite()) } else { None };
        let new_best_det = val.val_det_loss.filter(|v| v.is_finite());
        let new_best_map50 = val.val_map50.filter(|v| v.is_finite());

        if let Some(ref dir) = self.run_dir {
            let wdir = dir.join("weights");
            std::fs::create_dir_all(&wdir)?;
            let last_path = wdir.join("last.folo");
            if is_best {
                // Promote any crash-recovered `best.staging.folo` BEFORE reusing that staging path
                // so a failure/crash during the new commit never loses the previous committed peak.
                if matches!(self.best_weights, BestWeights::DiskFile { is_staging: true, .. }) {
                    let _ = self.materialize_best_weights()?;
                }
                // Two-phase crash-safe commit:
                // 1. Write new best weights atomically to `best.staging.folo` and hash its bytes
                //    (leaving the previous `best.folo` untouched if a crash occurs before `last.folo`).
                // 2. Commit `last.folo` recording the new `best.epoch`, `best_step`, and `best_hash`.
                // 3. Atomically promote `best.staging.folo` -> `best.folo`.
                let staging_path = wdir.join(BEST_STAGING_FILENAME);
                let best_path = wdir.join("best.folo");
                self.save_weights(&staging_path, true)?;
                let new_hash = hash_file_128(&staging_path)?;

                let prev_best = self.best;
                let prev_from_val = self.best_from_val;
                let prev_psnr = self.best_val_psnr;
                let prev_det = self.best_val_det_loss;
                let prev_map50 = self.best_val_map50;
                let prev_step = self.best_step;
                let prev_hash = self.best_hash.clone();

                self.best = BestState { epoch: epochs_done as i64, fitness: Some(fitness) };
                self.best_from_val = from_val;
                self.best_val_psnr = new_best_psnr;
                self.best_val_det_loss = new_best_det;
                self.best_val_map50 = new_best_map50;
                self.best_step = Some(self.optimizer.step_count());
                self.best_hash = Some(new_hash);

                if let Err(err) = self.save_checkpoint(&last_path, epochs_done as u64) {
                    self.best = prev_best;
                    self.best_from_val = prev_from_val;
                    self.best_val_psnr = prev_psnr;
                    self.best_val_det_loss = prev_det;
                    self.best_val_map50 = prev_map50;
                    self.best_step = prev_step;
                    self.best_hash = prev_hash;
                    let _ = std::fs::remove_file(&staging_path);
                    return Err(err);
                }

                if let Err(err) = folo_nn::io::rename_over(&staging_path, &best_path) {
                    self.best_weights = BestWeights::DiskFile { path: staging_path, is_staging: true };
                    return Err(err.into());
                }
                self.best_weights = BestWeights::DiskFile { path: best_path, is_staging: false };
            } else {
                // Materialize any deferred pre-resume best (staging promotion, cross-dir carry-over,
                // or standalone exact-peak recovery) BEFORE writing `last.folo`.
                let _ = self.materialize_best_weights()?;
                self.save_checkpoint(&last_path, epochs_done as u64)?;
            }
        } else if is_best {
            let best_src = self.ema_model().unwrap_or(&self.model);
            self.best_weights = BestWeights::CpuSnapshot {
                tensors: snapshot_model_cpu(best_src)?,
                persist_on_checkpoint: false,
            };
            self.best = BestState { epoch: epochs_done as i64, fitness: Some(fitness) };
            self.best_from_val = from_val;
            self.best_val_psnr = new_best_psnr;
            self.best_val_det_loss = new_best_det;
            self.best_val_map50 = new_best_map50;
            self.best_step = Some(self.optimizer.step_count());
            self.best_hash = None;
        }

        let lr = self
            .optimizer
            .groups()
            .iter()
            .find(|g| !g.name.contains('.'))
            .or_else(|| self.optimizer.groups().first())
            .map_or(self.cfg.lr0, |g| g.lr) as f32;
        Ok(Some(OmniEpochReport {
            epoch: epochs_done,
            steps_completed: self.optimizer.step_count(),
            steps_skipped: stats.steps_skipped,
            train_loss,
            val_psnr_1step: val.val_psnr_1step,
            val_det_loss: val.val_det_loss,
            val_map50: val.val_map50,
            lr,
            duration_s: epoch_start.elapsed().as_secs_f64(),
            is_best,
        }))
    }

    /// Execute up to `max_steps` attempted optimizer step windows across epochs using this trainer's
    /// exact loader geometry (Self-Forcing prefix, terminal & rare-class oversampling),
    /// `grad_accum_steps`, AMP scaler, and optimizer accounting.
    ///
    /// Invokes `on_step(step_in_run, total_optimizer_steps, applied, &step_loss)` after each
    /// attempted optimizer step window (`applied == false` indicates an AMP/non-finite skipped
    /// update). Does not run validation or write checkpoints (callers persist `best.folo`/`last.folo`
    /// according to their budget policy).
    pub fn run_steps(
        &mut self,
        max_steps: u64,
        stop_flag: Option<&AtomicBool>,
        mut on_step: Option<&mut StepCallback<'_>>,
    ) -> Result<OmniStepBudgetOutcome> {
        self.ensure_aux_reattached()?;
        let mut total_steps_taken = 0u64;
        let mut total_steps_skipped = 0u64;
        let mut final_loss = OmniLossValues::default();
        let mut stopped = false;
        let mut epoch_cursor = self.start_epoch;

        while total_steps_taken < max_steps {
            let rem = max_steps - total_steps_taken;
            let base_steps = total_steps_taken;
            let mut forward_step =
                |local_step: u64, total_opt_step: u64, applied: bool, loss: &OmniLossValues| {
                    if let Some(ref mut cb) = on_step {
                        cb(base_steps + local_step, total_opt_step, applied, loss);
                    }
                };
            let stats =
                self.run_epoch_batches(epoch_cursor, Some(rem), stop_flag, Some(&mut forward_step))?;
            total_steps_taken += stats.steps_taken;
            total_steps_skipped += stats.steps_skipped;
            if stats.steps_taken > 0 {
                final_loss = stats.last_step_loss;
            }
            if stats.finished_epoch && !stats.stopped && stats.steps_taken > 0 {
                epoch_cursor = epoch_cursor.saturating_add(1);
                self.start_epoch = epoch_cursor;
            }
            if stats.stopped {
                stopped = true;
                break;
            }
            if stats.steps_taken == 0 {
                break;
            }
        }

        Ok(OmniStepBudgetOutcome {
            epochs_completed: self.start_epoch,
            steps_taken: total_steps_taken,
            steps_skipped: total_steps_skipped,
            steps_completed: self.optimizer.step_count(),
            final_train_loss: final_loss,
            stopped,
        })
    }

    /// Run all remaining epochs (`start_epoch..cfg.epochs`), invoking optional `on_epoch` callback
    /// after every completed epoch and honoring `stop_flag` cooperatively.
    pub fn run(
        &mut self,
        stop_flag: Option<Arc<AtomicBool>>,
        mut on_epoch: Option<&mut (dyn FnMut(&OmniEpochReport) + Send)>,
    ) -> Result<OmniTrainSummary> {
        self.ensure_aux_reattached()?;
        let mut reports = Vec::new();
        let mut final_loss = OmniLossValues::default();
        let mut total_steps_skipped = 0u64;
        let mut stopped = false;

        if let Some(ref dir) = self.run_dir {
            std::fs::create_dir_all(dir.join("weights"))?;
        }

        for epoch in self.start_epoch..self.cfg.epochs {
            match self.train_epoch(epoch, stop_flag.as_deref())? {
                Some(report) => {
                    final_loss = report.train_loss;
                    total_steps_skipped += report.steps_skipped;
                    if let Some(ref mut cb) = on_epoch {
                        cb(&report);
                    }
                    reports.push(report);
                }
                None => {
                    stopped = true;
                    break;
                }
            }
        }

        let best_epoch = (self.best.epoch > 0).then_some(self.best.epoch as u32);
        Ok(OmniTrainSummary {
            mode: self.cfg.mode,
            epochs_completed: self.start_epoch,
            steps_completed: self.optimizer.step_count(),
            steps_skipped: total_steps_skipped,
            final_train_loss: final_loss,
            best_val_psnr: self.best_val_psnr,
            best_val_det_loss: self.best_val_det_loss,
            best_val_map50: self.best_val_map50,
            best_epoch,
            stopped,
            epoch_reports: reports,
        })
    }
}
