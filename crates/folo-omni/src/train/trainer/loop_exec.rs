//! Epoch, step-budget, and co-training execution loops (`train_epoch`, `run_steps`, `run`) for
//! [`super::OmniTrainer`].

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use folo_api::OmniTrainMode;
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
use crate::error::{OmniError, Result, ensure_omni};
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

enum ActiveEpochIter {
    World { iter: WorldEpochIter, prefix_offset: usize, has_rewards: bool, has_dones: bool },
    Vision { iter: folo_data::EpochIter },
}

/// Outcome of executing a step-capped training budget via [`OmniTrainer::run_steps`].
#[derive(Debug, Clone)]
pub struct OmniStepBudgetOutcome {
    /// Completed full epochs (`start_epoch` plus any full epochs finished during this call).
    pub epochs_completed: u32,
    /// Attempted optimizer step windows executed during this call (`<= max_steps`).
    pub steps_taken: u64,
    /// Number of attempted step windows skipped due to non-finite loss or gradient overflow.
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

struct WindowAccum {
    sums: [f64; NUM_LOSS_SLOTS],
    epoch_samples: u64,
    finite_samples: u64,
    win_sums: [f64; NUM_LOSS_SLOTS],
    win_finite_samples: u64,
    pending_window: Vec<(PendingMicrobatchLoss, usize)>,
    accum_in_window: usize,
    window_samples: usize,
    steps_taken: u64,
    steps_skipped: u64,
    last_step_loss: OmniLossValues,
}

struct BestMeta {
    best: BestState,
    from_val: bool,
    val_psnr: Option<f32>,
    val_det_loss: Option<f32>,
    val_map50: Option<f32>,
    step: Option<u64>,
    hash: Option<String>,
}

impl OmniTrainer {
    pub(super) fn ensure_aux_reattached(&self) -> Result<()> {
        ensure_omni!(
            !(self.pending_aux_resume.as_ref().is_some_and(|s| s.used_aux_vision)
                && self.aux_vision.is_none()),
            "resumed checkpoint was co-trained with an auxiliary vision dataset; reattach it via OmniTrainer::with_aux_vision_dataset before running"
        );
        Ok(())
    }

    pub(super) fn ensure_teacher_attached(&self) -> Result<()> {
        ensure_omni!(
            !(self.cfg.vision_teacher.enabled && self.vision_teacher.is_none()),
            "OmniTrainer has vision_teacher.enabled = true; attach a FrozenVisionTeacher via OmniTrainer::with_vision_teacher before running"
        );
        if self.cfg.mode == OmniTrainMode::Joint
            && matches!(self.source, TrainDataSource::World { .. })
            && self.source.world_box_classes().is_none()
        {
            ensure_omni!(
                self.vision_teacher.as_ref().is_some_and(|t| t.config().enabled),
                "OmniTrainer in Joint mode without ground-truth box sidecars requires an enabled FrozenVisionTeacher via OmniTrainer::with_vision_teacher"
            );
        }
        Ok(())
    }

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

    fn commit_grad_window(
        &mut self,
        is_world: bool,
        o2m_w: f32,
        st: &mut WindowAccum,
        on_step: &mut Option<&mut StepCallback<'_>>,
    ) -> Result<()> {
        let aux_due =
            is_world && self.aux_vision.as_ref().is_some_and(|aux| aux.is_due(self.cfg.aux_vision_every));
        let (applied, step_loss, world_loss) = if !aux_due {
            let applied = self.flush_and_apply_window_no_aux(
                &mut st.pending_window,
                st.window_samples,
                &mut st.sums,
                &mut st.finite_samples,
                &mut st.win_sums,
                &mut st.win_finite_samples,
            )?;
            if is_world
                && applied
                && let Some(ref mut aux) = self.aux_vision
            {
                aux.commit_step(self.cfg.aux_vision_every, false);
            }
            let sl = average_loss_sums(&st.win_sums, st.win_finite_samples, st.window_samples as u64);
            (applied, sl, sl)
        } else {
            let world_finite = flush_pending_window(
                &mut st.pending_window,
                &mut st.sums,
                &mut st.finite_samples,
                &mut st.win_sums,
                &mut st.win_finite_samples,
            )?;
            let world_loss = average_loss_sums(&st.win_sums, st.win_finite_samples, st.window_samples as u64);
            let (window_finite, aux_ran) = self.maybe_accumulate_aux_vision(
                st.window_samples,
                world_finite,
                o2m_w,
                &mut st.sums,
                &mut st.win_sums,
            )?;
            let applied = self.apply_optimizer_step(st.window_samples, window_finite)?;
            if applied && let Some(ref mut aux) = self.aux_vision {
                aux.commit_step(self.cfg.aux_vision_every, aux_ran);
            }
            let sl = average_loss_sums(&st.win_sums, st.win_finite_samples, st.window_samples as u64);
            (applied, sl, world_loss)
        };
        if is_world && applied {
            self.record_committed_task_balance(&world_loss);
        }
        st.last_step_loss = step_loss;
        st.steps_taken += 1;
        if !applied {
            st.steps_skipped += 1;
        }
        st.accum_in_window = 0;
        st.window_samples = 0;
        st.win_sums = [0.0f64; NUM_LOSS_SLOTS];
        st.win_finite_samples = 0;
        if let Some(cb) = on_step.as_mut() {
            cb(st.steps_taken, self.optimizer.step_count(), applied, &step_loss);
        }
        Ok(())
    }

    fn run_epoch_batches(
        &mut self,
        epoch: u32,
        step_limit: Option<u64>,
        stop_flag: Option<&AtomicBool>,
        mut on_step: Option<&mut StepCallback<'_>>,
    ) -> Result<EpochBatchStats> {
        self.ensure_aux_reattached()?;
        self.ensure_teacher_attached()?;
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
        let _freeze_guard = RestoreGrad::freeze_for_step(
            &self.model,
            self.cfg.adapt_scope,
            epoch < self.cfg.freeze_encoder_epochs,
        );

        let batches_per_epoch = self.source.batches_per_epoch();
        let steps_per_epoch = batches_per_epoch.div_ceil(self.cfg.grad_accum_steps).max(1) as u64;
        let o2m_w = o2m_weight(epoch, self.cfg.epochs);

        let mut st = WindowAccum {
            sums: [0.0f64; NUM_LOSS_SLOTS],
            epoch_samples: 0,
            finite_samples: 0,
            win_sums: [0.0f64; NUM_LOSS_SLOTS],
            win_finite_samples: 0,
            pending_window: Vec::with_capacity(self.cfg.grad_accum_steps.min(batches_per_epoch)),
            accum_in_window: 0,
            window_samples: 0,
            steps_taken: 0,
            steps_skipped: 0,
            last_step_loss: OmniLossValues::default(),
        };
        let (mut finished_epoch, mut stopped) = (true, false);

        let mut active = match &self.source {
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

        let mut batch_idx = 0usize;
        enum NextBatch {
            World(SequenceBatch, usize, bool, bool),
            Vision(folo_data::Batch),
        }
        loop {
            let next_raw = match &mut active {
                ActiveEpochIter::World { iter, prefix_offset, has_rewards, has_dones } => {
                    let Some(r) = iter.next() else { break };
                    r.map(|b| NextBatch::World(b, *prefix_offset, *has_rewards, *has_dones))
                }
                ActiveEpochIter::Vision { iter } => {
                    let Some(r) = iter.next() else { break };
                    r.map(NextBatch::Vision).map_err(OmniError::from)
                }
            };
            if stop_flag.is_some_and(|f| f.load(Ordering::Acquire)) {
                st.pending_window.clear();
                self.acc.zero();
                stopped = true;
                finished_epoch = false;
                break;
            }
            let (pending, b_n) = match next_raw? {
                NextBatch::World(batch, prefix_offset, has_rewards, has_dones) => {
                    let b_n = batch.len();
                    if b_n == 0 {
                        batch_idx += 1;
                        continue;
                    }
                    (
                        self.forward_backward_world_microbatch(
                            &batch,
                            b_n as f32,
                            prefix_offset,
                            steps_per_epoch,
                            has_rewards,
                            has_dones,
                            o2m_w,
                        )?,
                        b_n,
                    )
                }
                NextBatch::Vision(batch) => {
                    let b_n = batch.len();
                    if b_n == 0 {
                        batch_idx += 1;
                        continue;
                    }
                    (self.forward_backward_vision_microbatch(&batch, b_n as f32, o2m_w)?, b_n)
                }
            };
            st.pending_window.push((pending, b_n));
            st.epoch_samples += b_n as u64;
            st.window_samples += b_n;
            st.accum_in_window += 1;

            let is_last = batch_idx + 1 == batches_per_epoch;
            batch_idx += 1;
            if st.accum_in_window >= self.cfg.grad_accum_steps || is_last {
                self.commit_grad_window(is_world, o2m_w, &mut st, &mut on_step)?;
                if step_limit.is_some_and(|limit| st.steps_taken >= limit) {
                    if !is_last {
                        finished_epoch = false;
                    }
                    break;
                }
            }
        }

        if !stopped && st.accum_in_window > 0 {
            self.commit_grad_window(is_world, o2m_w, &mut st, &mut on_step)?;
        }

        Ok(EpochBatchStats {
            train_loss: average_loss_sums(&st.sums, st.finite_samples, st.epoch_samples),
            last_step_loss: st.last_step_loss,
            steps_taken: st.steps_taken,
            steps_skipped: st.steps_skipped,
            finished_epoch,
            stopped,
        })
    }

    fn snapshot_best_meta(&self) -> BestMeta {
        BestMeta {
            best: self.best,
            from_val: self.best_from_val,
            val_psnr: self.best_val_psnr,
            val_det_loss: self.best_val_det_loss,
            val_map50: self.best_val_map50,
            step: self.best_step,
            hash: self.best_hash.clone(),
        }
    }

    fn apply_best_meta(&mut self, m: BestMeta) {
        self.best = m.best;
        self.best_from_val = m.from_val;
        self.best_val_psnr = m.val_psnr;
        self.best_val_det_loss = m.val_det_loss;
        self.best_val_map50 = m.val_map50;
        self.best_step = m.step;
        self.best_hash = m.hash;
    }

    /// Execute one full training epoch `epoch` (`0`-based), optional validation, and checkpoint writes.
    pub fn train_epoch(
        &mut self,
        epoch: u32,
        stop_flag: Option<&AtomicBool>,
    ) -> Result<Option<OmniEpochReport>> {
        self.ensure_aux_reattached()?;
        self.ensure_teacher_attached()?;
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
            && if from_val != self.best_from_val {
                from_val
            } else {
                self.best.fitness.is_none_or(|prev| !prev.is_finite() || fitness > prev)
            };
        let make_best_meta = |hash: Option<String>, step: u64| BestMeta {
            best: BestState { epoch: epochs_done as i64, fitness: Some(fitness) },
            from_val,
            val_psnr: from_val.then_some(val.val_psnr_1step.filter(|v| v.is_finite())).flatten(),
            val_det_loss: val.val_det_loss.filter(|v| v.is_finite()),
            val_map50: val.val_map50.filter(|v| v.is_finite()),
            step: Some(step),
            hash,
        };

        if let Some(ref dir) = self.run_dir {
            let wdir = dir.join("weights");
            std::fs::create_dir_all(&wdir)?;
            let last_path = wdir.join("last.folo");
            if is_best {
                if matches!(self.best_weights, BestWeights::DiskFile { is_staging: true, .. }) {
                    let _ = self.materialize_best_weights()?;
                }
                let staging_path = wdir.join(BEST_STAGING_FILENAME);
                let best_path = wdir.join("best.folo");
                self.save_weights(&staging_path, true)?;
                let new_hash = hash_file_128(&staging_path)?;
                let prev = self.snapshot_best_meta();
                self.apply_best_meta(make_best_meta(Some(new_hash), self.optimizer.step_count()));
                if let Err(err) = self.save_checkpoint(&last_path, epochs_done as u64) {
                    self.apply_best_meta(prev);
                    let _ = std::fs::remove_file(&staging_path);
                    return Err(err);
                }
                if let Err(err) = folo_nn::io::rename_over(&staging_path, &best_path) {
                    self.best_weights = BestWeights::DiskFile { path: staging_path, is_staging: true };
                    return Err(err.into());
                }
                self.best_weights = BestWeights::DiskFile { path: best_path, is_staging: false };
            } else {
                let _ = self.materialize_best_weights()?;
                self.save_checkpoint(&last_path, epochs_done as u64)?;
            }
        } else if is_best {
            let best_src = self.ema_model().unwrap_or(&self.model);
            self.best_weights = BestWeights::CpuSnapshot {
                tensors: snapshot_model_cpu(best_src)?,
                persist_on_checkpoint: false,
            };
            self.apply_best_meta(make_best_meta(None, self.optimizer.step_count()));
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

    /// Execute up to `max_steps` attempted optimizer step windows across epochs.
    pub fn run_steps(
        &mut self,
        max_steps: u64,
        stop_flag: Option<&AtomicBool>,
        mut on_step: Option<&mut StepCallback<'_>>,
    ) -> Result<OmniStepBudgetOutcome> {
        self.ensure_aux_reattached()?;
        self.ensure_teacher_attached()?;
        let (mut total_steps_taken, mut total_steps_skipped) = (0u64, 0u64);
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

    /// Run all remaining epochs (`start_epoch..cfg.epochs`).
    pub fn run(
        &mut self,
        stop_flag: Option<Arc<AtomicBool>>,
        mut on_epoch: Option<&mut (dyn FnMut(&OmniEpochReport) + Send)>,
    ) -> Result<OmniTrainSummary> {
        self.ensure_aux_reattached()?;
        self.ensure_teacher_attached()?;
        let start_pseudo_boxes = self.teacher_pseudo_boxes_generated;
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

        Ok(OmniTrainSummary {
            mode: self.cfg.mode,
            epochs_completed: self.start_epoch,
            steps_completed: self.optimizer.step_count(),
            steps_skipped: total_steps_skipped,
            teacher_pseudo_boxes_generated: self
                .teacher_pseudo_boxes_generated
                .saturating_sub(start_pseudo_boxes),
            final_train_loss: final_loss,
            best_val_psnr: self.best_val_psnr,
            best_val_det_loss: self.best_val_det_loss,
            best_val_map50: self.best_val_map50,
            best_epoch: (self.best.epoch > 0).then_some(self.best.epoch as u32),
            stopped,
            epoch_reports: reports,
        })
    }
}
