//! Rectified Flow world-model trainer with WSD schedule, `PC-PEMA`, AMP + `GradScaler`,
//! `WorldEvent` streaming, cancellation, and bit-exact `.folo` checkpoint resume.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use folo_api::{WorldEpoch, WorldEvent, WorldLoss, WorldStep};
use folo_core::rng::Rng;
use folo_core::{Device, Tensor};
use folo_data::world::{
    FrameNormalize, SequenceBatch, SequenceLoader, SequenceLoaderConfig, StartPadding, WindowSampling,
    WorldDataset,
};
use folo_nn::amp::GradScaler;
use folo_nn::io::{BestState, RngState};
use folo_nn::optim::{GradAccumulator, Optimizer};
use folo_nn::{EmaState, LrSchedule, ModelEma, Module};

use super::config::WorldTrainConfig;
use crate::config::WorldActionConfig;
use crate::error::{Result, WorldError};
use crate::eval::{WorldEvalConfig, WorldEvaluator};
use crate::flow::FlowObjective;
use crate::io::{
    WORLD_FORMAT_SPEC, WorldCheckpointParts, WorldWeightsMeta, inspect_world_meta, resume_world_checkpoint,
    save_world_checkpoint, save_world_weights,
};
use crate::model::FlowWorldModel;
use crate::rollout::RolloutEngine;

/// Summary returned when [`WorldTrainer::train`] finishes or is stopped cleanly.
#[derive(Debug, Clone)]
pub struct WorldTrainSummary {
    /// Total epochs completed (including prior epochs when resumed).
    pub epochs_completed: u32,
    /// Total optimizer steps completed.
    pub steps_completed: u64,
    /// Mean training loss of the final completed epoch.
    pub final_train_loss: WorldLoss,
    /// Best 1-step validation PSNR observed, if validation ran.
    pub best_val_psnr: Option<f32>,
    /// 1-based epoch number achieving `best_val_psnr`.
    pub best_epoch: Option<u32>,
    /// True if training terminated early via the stop flag.
    pub stopped: bool,
}

type EventCallback = Box<dyn FnMut(WorldEvent) + Send>;

/// Deterministic Rectified Flow trainer for [`FlowWorldModel`].
pub struct WorldTrainer {
    cfg: WorldTrainConfig,
    meta: WorldWeightsMeta,
    model: FlowWorldModel,
    ema: Option<ModelEma<FlowWorldModel>>,
    optimizer: Box<dyn Optimizer>,
    schedule: LrSchedule,
    acc: GradAccumulator,
    scaler: Option<GradScaler>,
    objective: FlowObjective,
    loader: SequenceLoader,
    train_has_rewards: bool,
    train_has_dones: bool,
    val_ds: Option<Arc<dyn WorldDataset>>,
    rng: RngState,
    start_epoch: u32,
    best: BestState,
    best_from_val: bool,
    stop: Option<Arc<AtomicBool>>,
    on_event: Option<EventCallback>,
}

impl WorldTrainer {
    /// Create a fresh [`WorldTrainer`] over `train_ds` (and optional `val_ds`).
    pub fn new(
        cfg: WorldTrainConfig,
        train_ds: Arc<dyn WorldDataset>,
        val_ds: Option<Arc<dyn WorldDataset>>,
    ) -> Result<Self> {
        Self::new_with_spec(cfg, WORLD_FORMAT_SPEC, train_ds, val_ds)
    }

    fn new_with_spec(
        cfg: WorldTrainConfig,
        format_spec: u32,
        train_ds: Arc<dyn WorldDataset>,
        val_ds: Option<Arc<dyn WorldDataset>>,
    ) -> Result<Self> {
        cfg.validate()?;
        if cfg.model.latent_space || cfg.model.latent_channels != 3 {
            return Err(WorldError::Invalid(format!(
                "WorldTrainer trains pixel-space RGB models only (got latent_space={}, latent_channels={})",
                cfg.model.latent_space, cfg.model.latent_channels
            )));
        }
        validate_dataset_action_compat(&cfg.model.action, train_ds.action_space())?;
        if let Some(ref vds) = val_ds {
            validate_dataset_action_compat(&cfg.model.action, vds.action_space())?;
            if vds.action_space() != train_ds.action_space() {
                return Err(WorldError::Invalid(format!(
                    "validation dataset action space {:?} does not match training dataset action space {:?}",
                    vds.action_space(),
                    train_ds.action_space()
                )));
            }
        }
        let train_has_rewards = train_ds.has_rewards();
        let train_has_dones = train_ds.has_dones();
        let loader = build_sequence_loader(train_ds.clone(), &cfg)?;
        let batches_per_epoch = loader.batches_per_epoch();
        let steps_per_epoch = batches_per_epoch.div_ceil(cfg.grad_accum_steps) as u64;

        let mut init_rng = Rng::seed(folo_data::mix_seed(&[cfg.seed, 0x1717_0001]));
        let mut model = FlowWorldModel::new_for_spec(cfg.model.clone(), format_spec, &mut init_rng)?;
        if !cfg.device.is_cpu() {
            model.to_device(cfg.device)?;
        }
        model.train();

        let ema = if cfg.use_ema {
            let shadow = model.clone_structure(cfg.seed.wrapping_add(1))?;
            Some(ModelEma::with_power(shadow, &model, cfg.ema_power)?)
        } else {
            None
        };

        let optimizer = cfg.build_optimizer(&model)?;
        let schedule = cfg.build_schedule(steps_per_epoch)?;
        let acc = GradAccumulator::new(&model.parameters());
        let scaler = cfg.amp.then(GradScaler::new);
        let objective = FlowObjective::new(cfg.flow.clone())?;
        let meta = WorldWeightsMeta::new_with_spec(
            cfg.model.clone(),
            format_spec,
            cfg.sample.solver,
            cfg.sample.num_steps,
            Some(train_ds.action_space().clone()),
        )?;
        let rng = RngState {
            seed: cfg.seed,
            streams: BTreeMap::from([(
                "flow".to_string(),
                Rng::seed(folo_data::mix_seed(&[cfg.seed, 0xF100_0001])),
            )]),
        };

        Ok(Self {
            cfg,
            meta,
            model,
            ema,
            optimizer,
            schedule,
            acc,
            scaler,
            objective,
            loader,
            train_has_rewards,
            train_has_dones,
            val_ds,
            rng,
            start_epoch: 0,
            best: BestState::default(),
            best_from_val: false,
            stop: None,
            on_event: None,
        })
    }

    /// Resume training bit-exactly from a saved `.folo` world checkpoint.
    ///
    /// Trajectory-defining settings (`model` architecture/action/size, `flow`, `optimizer`, `batch_size`,
    /// `grad_accum_steps`, `lr0`, `lrf`, `weight_decay`, `warmup_iters`, `wsd_*`, `grad_clip`, `use_ema`,
    /// `ema_power`, `amp`, `seed`) must match the saved checkpoint; runtime/output overrides (`epochs`,
    /// `device`, `save_dir`, `eval_every`, `eval_episodes`, `eval_horizon`, `sample`, `loader_workers`,
    /// `model.grad_checkpoint`) are permitted.
    pub fn resume(
        ckpt_path: impl AsRef<Path>,
        cfg: WorldTrainConfig,
        train_ds: Arc<dyn WorldDataset>,
        val_ds: Option<Arc<dyn WorldDataset>>,
    ) -> Result<Self> {
        let ckpt_meta = inspect_world_meta(&ckpt_path)?;
        let train_space = train_ds.action_space().clone();
        let mut trainer = Self::new_with_spec(cfg, ckpt_meta.spec, train_ds, val_ds)?;
        let ema_ref: Option<&mut dyn EmaState> = match trainer.ema.as_mut() {
            Some(e) => Some(e),
            None => None,
        };
        let resumed =
            resume_world_checkpoint(&ckpt_path, &trainer.model, trainer.optimizer.as_mut(), ema_ref)?;

        let saved_cfg: WorldTrainConfig = serde_json::from_value(resumed.resumed.train_config.clone())
            .map_err(|e| WorldError::Invalid(format!("checkpoint folo.train config is invalid: {e}")))?;
        validate_resume_config_compat(&saved_cfg, &trainer.cfg)?;

        if let Some(ref saved_space) = resumed.meta.action_space
            && saved_space != &train_space
        {
            return Err(WorldError::Invalid(format!(
                "cannot resume: dataset action space {train_space:?} does not match checkpoint action space {saved_space:?}"
            )));
        }

        let want_sched = trainer.schedule.contract();
        let got_sched = resumed.resumed.schedule.contract();
        if want_sched.steps_per_epoch != got_sched.steps_per_epoch || want_sched.kind != got_sched.kind {
            return Err(WorldError::Invalid(format!(
                "cannot resume: checkpoint schedule ({} epochs x {} steps, {:?}) does not match dataset/config ({} epochs x {} steps, {:?})",
                got_sched.epochs,
                got_sched.steps_per_epoch,
                got_sched.kind,
                want_sched.epochs,
                want_sched.steps_per_epoch,
                want_sched.kind
            )));
        }
        if want_sched.epochs < got_sched.epochs {
            return Err(WorldError::Invalid(format!(
                "cannot resume: requested epochs ({}) is smaller than checkpoint schedule epochs ({})",
                want_sched.epochs, got_sched.epochs
            )));
        }

        match (trainer.cfg.amp, resumed.scaler) {
            (true, Some(sc)) => trainer.scaler = Some(sc),
            (true, None) => {
                return Err(WorldError::Invalid(
                    "checkpoint was saved with amp=true but is missing folo.amp scaler state".into(),
                ));
            }
            (false, Some(_)) => {
                return Err(WorldError::Invalid(
                    "checkpoint contains folo.amp scaler state and cannot be resumed with amp=false".into(),
                ));
            }
            (false, None) => trainer.scaler = None,
        }
        if !resumed.resumed.rng.streams.contains_key("flow") {
            return Err(WorldError::Invalid("checkpoint folo.rng is missing required `flow` stream".into()));
        }

        trainer.schedule = if want_sched.epochs > got_sched.epochs {
            let mut extended = got_sched.clone();
            extended.epochs = want_sched.epochs;
            LrSchedule::from_contract(extended)?
        } else {
            resumed.resumed.schedule
        };
        trainer.meta = resumed.meta;
        trainer.meta.model.grad_checkpoint = trainer.cfg.model.grad_checkpoint;
        trainer.meta.default_solver = trainer.cfg.sample.solver;
        trainer.meta.default_denoise_steps = trainer.cfg.sample.num_steps;
        trainer.rng = resumed.resumed.rng;
        trainer.start_epoch = resumed.resumed.epoch as u32;
        trainer.best = resumed.resumed.best;
        trainer.best_from_val = resumed.best_from_val.unwrap_or_else(|| match trainer.best.fitness {
            Some(v) if v > 0.0 => true,
            Some(v) if v < 0.0 => false,
            _ => trainer.val_ds.is_some() && trainer.cfg.eval_every > 0,
        });

        // If resuming into a different save directory, carry over the matching `best.folo` artifact
        // when present so the new directory is not left without a best checkpoint if later epochs do
        // not surpass the restored best metric.
        if let Some(ref save_dir) = trainer.cfg.save_dir {
            let dst_best = save_dir.join("weights").join("best.folo");
            if !dst_best.exists()
                && let Some(src_best) = ckpt_path.as_ref().parent().map(|p| p.join("best.folo"))
                && src_best.is_file()
            {
                if let Some(parent) = dst_best.parent() {
                    std::fs::create_dir_all(parent)?;
                }
                std::fs::copy(&src_best, &dst_best)?;
            }
        }

        trainer.model.train();
        Ok(trainer)
    }

    /// Attach an event listener receiving [`WorldEvent::Step`] and [`WorldEvent::Epoch`].
    pub fn with_event_callback(mut self, cb: impl FnMut(WorldEvent) + Send + 'static) -> Self {
        self.on_event = Some(Box::new(cb));
        self
    }

    /// Attach a cooperative cancellation flag checked before each batch and epoch.
    pub fn with_stop_flag(mut self, stop: Arc<AtomicBool>) -> Self {
        self.stop = Some(stop);
        self
    }

    /// Borrow the live training model.
    pub fn model(&self) -> &FlowWorldModel {
        &self.model
    }

    /// Borrow the EMA shadow model, if enabled.
    pub fn ema_model(&self) -> Option<&FlowWorldModel> {
        self.ema.as_ref().map(ModelEma::module)
    }

    /// Optimizer steps completed so far.
    pub fn step_count(&self) -> u64 {
        self.optimizer.step_count()
    }

    /// Current training metadata stored in saved `.folo` files.
    pub fn weights_meta(&self) -> &WorldWeightsMeta {
        &self.meta
    }

    /// Consume the trainer and return the live training model.
    pub fn into_model(self) -> FlowWorldModel {
        self.model
    }

    /// Consume the trainer and return the EMA model if enabled, otherwise the live model.
    pub fn into_best_model(self) -> FlowWorldModel {
        match self.ema {
            Some(ema) => {
                let shadow = self.model.clone_structure(self.cfg.seed).expect("matching structure");
                let _g = folo_core::no_grad();
                for (dst, src) in shadow.named_tensors().iter().zip(ema.module().named_tensors()) {
                    dst.tensor.copy_from(&src.tensor).expect("copy ema tensor");
                }
                shadow.eval();
                shadow
            }
            None => {
                self.model.eval();
                self.model
            }
        }
    }

    /// Save a resumable `.folo` world checkpoint at `epoch` completed epochs.
    pub fn save_checkpoint(&self, path: impl AsRef<Path>, epoch: u64) -> Result<()> {
        let train_json = serde_json::to_value(&self.cfg)
            .map_err(|e| WorldError::Invalid(format!("serialising train config: {e}")))?;
        let ema_ref: Option<&dyn EmaState> = match self.ema.as_ref() {
            Some(e) => Some(e),
            None => None,
        };
        let parts = WorldCheckpointParts {
            model: &self.model,
            meta: &self.meta,
            ema: ema_ref,
            optimizer: self.optimizer.as_ref(),
            schedule: &self.schedule,
            scaler: self.scaler.as_ref(),
            rng: &self.rng,
            epoch,
            best: self.best,
            best_from_val: self.best_from_val,
            train_config: &train_json,
            metrics: None,
        };
        save_world_checkpoint(path, &parts)
    }

    /// Save inference weights (`folo.kind = "weights"`) from either EMA (if enabled and requested) or live.
    pub fn save_weights(&self, path: impl AsRef<Path>, use_ema: bool) -> Result<()> {
        let m = if use_ema { self.ema_model().unwrap_or(&self.model) } else { &self.model };
        save_world_weights(path, m, &self.meta, None)
    }

    /// Run one full training micro-batch + optimizer step directly (useful for tests & custom loops).
    pub fn step_batch(&mut self, batch: &SequenceBatch) -> Result<WorldLoss> {
        let n = batch.len().max(1);
        let (loss, finite) = self.forward_backward_microbatch(batch, n as f32)?;
        self.apply_optimizer_step(n, finite)?;
        Ok(loss)
    }

    /// Run all remaining epochs (`start_epoch..cfg.epochs`).
    pub fn train(&mut self) -> Result<WorldTrainSummary> {
        let total_epochs = self.cfg.epochs;
        let batches_per_epoch = self.loader.batches_per_epoch();
        let steps_per_epoch = batches_per_epoch.div_ceil(self.cfg.grad_accum_steps) as u64;
        let total_steps = (total_epochs as u64).saturating_mul(steps_per_epoch);

        let mut final_loss = WorldLoss { flow: 0.0, reward: 0.0, done: 0.0, total: 0.0 };
        let mut epochs_done = self.start_epoch;
        let mut stopped = false;

        if let Some(ref dir) = self.cfg.save_dir {
            std::fs::create_dir_all(dir.join("weights"))?;
        }

        for epoch in self.start_epoch..total_epochs {
            if self.is_stopped() {
                stopped = true;
                break;
            }
            let epoch_start = Instant::now();
            self.model.train();

            let mut sum_flow = 0.0f64;
            let mut sum_rew = 0.0f64;
            let mut sum_done = 0.0f64;
            let mut sum_total = 0.0f64;
            let mut epoch_samples = 0u64;

            let mut accum_in_window = 0usize;
            let mut window_samples = 0usize;
            let mut window_flow = 0.0f64;
            let mut window_rew = 0.0f64;
            let mut window_done = 0.0f64;
            let mut window_total = 0.0f64;
            let mut window_finite = true;
            let mut window_t0 = Instant::now();

            let iter = self.loader.epoch(epoch);
            for (batch_idx, batch_res) in iter.enumerate() {
                if self.is_stopped() {
                    stopped = true;
                    break;
                }
                let batch = batch_res?;
                let b_n = batch.len();
                if b_n == 0 {
                    continue;
                }
                if accum_in_window == 0 {
                    window_t0 = Instant::now();
                }
                // Weight each microbatch by its sample count so short tail batches never overweight the window.
                let (bl, mb_finite) = self.forward_backward_microbatch(&batch, b_n as f32)?;
                let w = b_n as f64;
                sum_flow += bl.flow as f64 * w;
                sum_rew += bl.reward as f64 * w;
                sum_done += bl.done as f64 * w;
                sum_total += bl.total as f64 * w;
                epoch_samples += b_n as u64;

                window_flow += bl.flow as f64 * w;
                window_rew += bl.reward as f64 * w;
                window_done += bl.done as f64 * w;
                window_total += bl.total as f64 * w;
                window_samples += b_n;
                window_finite &= mb_finite;
                accum_in_window += 1;

                let is_last_batch = batch_idx + 1 == batches_per_epoch;
                if accum_in_window >= self.cfg.grad_accum_steps || is_last_batch {
                    let stepped = self.apply_optimizer_step(window_samples, window_finite)?;
                    let win_n = window_samples.max(1) as f64;
                    let win_loss = WorldLoss {
                        flow: (window_flow / win_n) as f32,
                        reward: (window_rew / win_n) as f32,
                        done: (window_done / win_n) as f32,
                        total: (window_total / win_n) as f32,
                    };
                    let elapsed_s = window_t0.elapsed().as_secs_f64().max(1e-6);

                    accum_in_window = 0;
                    window_samples = 0;
                    window_flow = 0.0;
                    window_rew = 0.0;
                    window_done = 0.0;
                    window_total = 0.0;
                    window_finite = true;

                    if stepped {
                        let step = self.optimizer.step_count();
                        let samples_per_s = (win_n / elapsed_s) as f32;
                        let rem_steps = total_steps.saturating_sub(step);
                        let eta_s = rem_steps as f64 * elapsed_s;
                        let lr = self.optimizer.groups().first().map_or(self.cfg.lr0, |g| g.lr) as f32;

                        self.emit(WorldEvent::Step(WorldStep {
                            epoch: epoch + 1,
                            step,
                            lr,
                            loss: win_loss,
                            samples_per_s,
                            eta_s,
                            steps_per_epoch,
                            epochs: total_epochs,
                        }));
                    }
                }
            }

            if stopped {
                self.acc.zero();
                break;
            }

            let denom = epoch_samples.max(1) as f64;
            final_loss = WorldLoss {
                flow: (sum_flow / denom) as f32,
                reward: (sum_rew / denom) as f32,
                done: (sum_done / denom) as f32,
                total: (sum_total / denom) as f32,
            };
            epochs_done = epoch + 1;

            // Optional validation pass.
            let should_eval = self.val_ds.is_some()
                && self.cfg.eval_every > 0
                && (epochs_done.is_multiple_of(self.cfg.eval_every) || epochs_done == total_epochs);

            let (val_psnr, val_ssim, copy_last_delta, acs_acc, acs_div, rollout_metrics) = if should_eval {
                let eval_res = self.run_validation()?;
                let r = eval_res.report;
                (r.psnr_1step, r.ssim_1step, r.copy_last_delta_psnr, r.acs_acc, r.acs_div, r.rollout)
            } else {
                (None, 0.0, None, 0.0, 0.0, Vec::new())
            };

            // Track best epoch (higher finite 1-step PSNR if validation ran, otherwise lower finite train loss).
            // Validation PSNR is capped at `MAX_EVAL_PSNR_DB` (100 dB) so exact matches rank highest.
            let (fitness, from_val) = match val_psnr {
                Some(p) if p.is_finite() => (p as f64, true),
                _ => (-(final_loss.total as f64), false),
            };
            let is_best = fitness.is_finite()
                && if from_val && !self.best_from_val {
                    true
                } else if !from_val && self.best_from_val {
                    false
                } else {
                    self.best.fitness.is_none_or(|prev| !prev.is_finite() || fitness > prev)
                };
            if is_best {
                self.best = BestState { epoch: epochs_done as i64, fitness: Some(fitness) };
                self.best_from_val = from_val;
            }

            if let Some(ref dir) = self.cfg.save_dir {
                let wdir = dir.join("weights");
                self.save_checkpoint(wdir.join("last.folo"), epochs_done as u64)?;
                if is_best {
                    self.save_weights(wdir.join("best.folo"), true)?;
                }
            }

            self.emit(WorldEvent::Epoch(WorldEpoch {
                epoch: epochs_done,
                train_loss: final_loss,
                val_psnr_1step: val_psnr,
                val_ssim_1step: val_ssim,
                copy_last_delta_psnr: copy_last_delta,
                acs_acc,
                acs_div,
                rollout: rollout_metrics,
                duration_s: epoch_start.elapsed().as_secs_f64(),
            }));
        }

        let (best_epoch, best_val_psnr) = if self.best.epoch > 0 {
            let bp = self.best_from_val.then(|| self.best.fitness.map(|v| v as f32)).flatten();
            (Some(self.best.epoch as u32), bp)
        } else {
            (None, None)
        };

        Ok(WorldTrainSummary {
            epochs_completed: epochs_done,
            steps_completed: self.optimizer.step_count(),
            final_train_loss: final_loss,
            best_val_psnr,
            best_epoch,
            stopped,
        })
    }

    fn forward_backward_microbatch(
        &mut self,
        batch: &SequenceBatch,
        loss_scale_factor: f32,
    ) -> Result<(WorldLoss, bool)> {
        let (x1, ctx, act, rew, done) = unpack_batch(
            batch,
            &self.cfg.model,
            self.train_has_rewards,
            self.train_has_dones,
            self.cfg.device,
        )?;
        let flow_rng = self
            .rng
            .streams
            .get_mut("flow")
            .ok_or_else(|| WorldError::Invalid("missing `flow` RNG stream".into()))?;

        let fl = {
            let _amp = self.cfg.amp.then(folo_core::autocast);
            self.objective.compute_loss(
                &self.model,
                &x1,
                &ctx,
                &act,
                rew.as_ref(),
                done.as_ref(),
                flow_rng,
            )?
        };
        let loss = WorldLoss { flow: fl.velocity, reward: fl.reward, done: fl.done, total: fl.total_value };

        if !fl.total_value.is_finite() {
            return Ok((loss, false));
        }

        let mut scaled = if (loss_scale_factor - 1.0).abs() > 1e-7 {
            fl.total.mul_scalar(loss_scale_factor)?
        } else {
            fl.total
        };
        if let Some(ref sc) = self.scaler {
            scaled = scaled.mul_scalar(sc.scale() as f32)?;
        }
        let grads = scaled.backward()?;
        self.acc.add(&grads)?;

        Ok((loss, true))
    }

    fn apply_optimizer_step(&mut self, window_samples: usize, window_finite: bool) -> Result<bool> {
        let clip = self.cfg.grad_clip as f64;
        let inv_samples = 1.0f32 / (window_samples.max(1) as f32);
        let finite = if let Some(ref mut sc) = self.scaler {
            let ok = window_finite && self.acc.unscale_clip(sc.inv_scale() * inv_samples, clip)?;
            sc.update(!ok);
            ok
        } else {
            // Gate F32 updates on the exact same gradient finiteness check as AMP (with scale = 1.0).
            window_finite && self.acc.unscale_clip(inv_samples, clip)?
        };

        if finite {
            self.schedule.apply(self.optimizer.as_mut());
            self.optimizer.step(&self.acc)?;
            let lf = self.schedule.effective_lf(self.schedule.step());
            if let Some(ref mut ema) = self.ema {
                ema.update_with_lf(&self.model, lf)?;
            }
            self.schedule.advance();
        }
        self.acc.zero();
        Ok(finite)
    }

    fn run_validation(&self) -> Result<crate::eval::WorldEvalResult> {
        let val_ds = self.val_ds.as_ref().expect("checked");
        let eval_model = self.clone_eval_model()?;
        let mut engine = RolloutEngine::new(eval_model, self.cfg.sample, self.cfg.seed ^ 0xE7A1)?;
        let eval_cfg = WorldEvalConfig {
            sample: self.cfg.sample,
            horizon: self.cfg.eval_horizon,
            max_episodes: self.cfg.eval_episodes,
            counterfactual_pairs: self.cfg.eval_episodes.min(4),
            counterfactual_horizon: self.cfg.eval_horizon.min(4),
            entity_color_tol: 36,
            seed: self.cfg.seed ^ 0xE7A2,
        };
        WorldEvaluator::evaluate_dataset(&mut engine, val_ds.as_ref(), &eval_cfg)
    }

    fn clone_eval_model(&self) -> Result<FlowWorldModel> {
        let src = self.ema_model().unwrap_or(&self.model);
        let dst = src.clone_structure(self.cfg.seed)?;
        let _g = folo_core::no_grad();
        for (d, s) in dst.named_tensors().iter().zip(src.named_tensors()) {
            d.tensor.copy_from(&s.tensor)?;
        }
        dst.eval();
        Ok(dst)
    }

    fn is_stopped(&self) -> bool {
        self.stop.as_ref().is_some_and(|f| f.load(Ordering::Acquire))
    }

    fn emit(&mut self, event: WorldEvent) {
        if let Some(ref mut cb) = self.on_event {
            cb(event);
        }
    }
}

fn build_sequence_loader(ds: Arc<dyn WorldDataset>, cfg: &WorldTrainConfig) -> Result<SequenceLoader> {
    let lcfg = SequenceLoaderConfig {
        batch_size: cfg.batch_size,
        context_len: cfg.model.context_len,
        rollout_len: 1,
        frame_stride: 1,
        size: cfg.model.image_size,
        start_padding: StartPadding::RepeatFirst,
        sampling: WindowSampling::AllWindows,
        u8_frames: false,
        normalize: FrameNormalize::NegOneToOne,
        workers: cfg.loader_workers,
        shuffle: true,
        drop_last: false,
        seed: cfg.seed,
        ..SequenceLoaderConfig::default()
    };
    Ok(SequenceLoader::new(ds, lcfg)?)
}

fn validate_dataset_action_compat(
    model_act: &WorldActionConfig,
    ds_space: &folo_data::world::ActionSpace,
) -> Result<()> {
    let ds_act = WorldActionConfig::from_action_space(ds_space)?;
    if model_act != &ds_act {
        return Err(WorldError::Invalid(format!(
            "model action config {model_act:?} does not match dataset action space {ds_act:?}"
        )));
    }
    Ok(())
}

fn validate_resume_config_compat(saved: &WorldTrainConfig, cur: &WorldTrainConfig) -> Result<()> {
    if !saved.model.same_architecture(&cur.model) {
        return Err(WorldError::Invalid(format!(
            "cannot resume: model config {:?} does not match saved checkpoint {:?}",
            cur.model, saved.model
        )));
    }
    if saved.seed != cur.seed {
        return Err(WorldError::Invalid(format!(
            "cannot resume: seed {} does not match saved checkpoint seed {}",
            cur.seed, saved.seed
        )));
    }
    if saved.batch_size != cur.batch_size || saved.grad_accum_steps != cur.grad_accum_steps {
        return Err(WorldError::Invalid(format!(
            "cannot resume: batch_size/grad_accum_steps ({}/{}) does not match saved checkpoint ({}/{})",
            cur.batch_size, cur.grad_accum_steps, saved.batch_size, saved.grad_accum_steps
        )));
    }
    if saved.amp != cur.amp {
        return Err(WorldError::Invalid(format!(
            "cannot resume: amp={} does not match saved checkpoint amp={}",
            cur.amp, saved.amp
        )));
    }
    if saved.optimizer != cur.optimizer
        || saved.lr0 != cur.lr0
        || saved.lrf != cur.lrf
        || saved.weight_decay != cur.weight_decay
        || saved.warmup_iters != cur.warmup_iters
        || saved.wsd_decay_fraction != cur.wsd_decay_fraction
        || saved.wsd_tail != cur.wsd_tail
        || saved.grad_clip != cur.grad_clip
    {
        return Err(WorldError::Invalid(
            "cannot resume: optimizer, LR schedule, or grad_clip does not match saved checkpoint".into(),
        ));
    }
    if saved.use_ema != cur.use_ema || (saved.use_ema && saved.ema_power != cur.ema_power) {
        return Err(WorldError::Invalid(
            "cannot resume: EMA configuration does not match saved checkpoint".into(),
        ));
    }
    if saved.flow != cur.flow {
        return Err(WorldError::Invalid(
            "cannot resume: FlowObjectiveConfig does not match saved checkpoint".into(),
        ));
    }
    Ok(())
}

type UnpackedBatch = (Tensor, Tensor, Tensor, Option<Tensor>, Option<Tensor>);

fn unpack_batch(
    batch: &SequenceBatch,
    cfg: &crate::config::WorldModelConfig,
    has_rewards: bool,
    has_dones: bool,
    device: Device,
) -> Result<UnpackedBatch> {
    let [b, t, c, h, w] = batch.shape;
    let l = cfg.context_len;
    if c != 3 || t < l + 1 {
        return Err(WorldError::Invalid(format!(
            "SequenceBatch shape {:?} incompatible with context_len={l}",
            batch.shape
        )));
    }
    if batch.frames.is_empty() {
        return Err(WorldError::Invalid("WorldTrainer requires float frames (`u8_frames = false`)".into()));
    }

    let frame_elems = 3 * h * w;
    let ctx_elems = l * frame_elems;
    let mut ctx_buf = Vec::with_capacity(b * ctx_elems);
    let mut x1_buf = Vec::with_capacity(b * frame_elems);
    let steps = t - 1;
    let act_step = l - 1;

    for bi in 0..b {
        let base = bi * t * frame_elems;
        ctx_buf.extend_from_slice(&batch.frames[base..base + ctx_elems]);
        let x1_off = base + ctx_elems;
        x1_buf.extend_from_slice(&batch.frames[x1_off..x1_off + frame_elems]);
    }

    let mut ctx = Tensor::from_vec(ctx_buf, [b, 3 * l, h, w])?;
    let mut x1 = Tensor::from_vec(x1_buf, [b, 3, h, w])?;
    let mut act = match cfg.action {
        WorldActionConfig::Discrete { num_actions } => {
            let null_idx = num_actions as u32;
            let mut a = Vec::with_capacity(b * l);
            for bi in 0..b {
                for slot in 0..l {
                    let idx = bi * steps + slot;
                    let valid = slot == act_step || batch.step_mask.get(idx).copied().unwrap_or(1) != 0;
                    a.push(if valid { batch.actions_discrete[idx] } else { null_idx });
                }
            }
            Tensor::from_vec(a, [b, l])?
        }
        WorldActionConfig::Continuous { dim } => {
            let mut a = Vec::with_capacity(b * l * (dim + 1));
            for bi in 0..b {
                for slot in 0..l {
                    let idx = bi * steps + slot;
                    let valid = slot == act_step || batch.step_mask.get(idx).copied().unwrap_or(1) != 0;
                    if valid {
                        let off = idx * dim;
                        a.extend_from_slice(&batch.actions_continuous[off..off + dim]);
                        a.push(1.0);
                    } else {
                        a.extend(std::iter::repeat_n(0.0f32, dim + 1));
                    }
                }
            }
            Tensor::from_vec(a, [b, l, dim + 1])?
        }
    };

    let mut rew = if cfg.predict_reward_done && has_rewards {
        let mut r = Vec::with_capacity(b);
        for bi in 0..b {
            r.push(batch.rewards[bi * steps + act_step]);
        }
        Some(Tensor::from_vec(r, [b])?)
    } else {
        None
    };
    let mut done = if cfg.predict_reward_done && has_dones {
        let mut d = Vec::with_capacity(b);
        for bi in 0..b {
            d.push(u8::from(batch.dones[bi * steps + act_step] == 1));
        }
        Some(Tensor::from_vec(d, [b])?)
    } else {
        None
    };

    if !device.is_cpu() {
        ctx = ctx.to_device(device)?;
        x1 = x1.to_device(device)?;
        act = act.to_device(device)?;
        rew = rew.map(|t| t.to_device(device)).transpose()?;
        done = done.map(|t| t.to_device(device)).transpose()?;
    }
    Ok((x1, ctx, act, rew, done))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{WorldModelConfig, WorldScale};

    #[test]
    fn unpack_batch_masks_padded_step_mask_slots_to_null_tokens() {
        let frames = vec![0.0f32; 4 * 3 * 8 * 8];
        let step_mask = vec![0u8, 1, 1];
        let batch_disc = SequenceBatch {
            frames: frames.clone(),
            frames_u8: Vec::new(),
            shape: [1, 4, 3, 8, 8],
            actions_discrete: vec![2, 1, 3],
            actions_continuous: Vec::new(),
            action_dim: 0,
            rewards: vec![0.0; 3],
            dones: vec![0u8; 3],
            frame_mask: vec![0, 1, 1, 1],
            step_mask: step_mask.clone(),
            meta: Vec::new(),
        };
        let cfg_d = WorldModelConfig::new(
            WorldScale::TinyTest,
            [8, 8],
            3,
            WorldActionConfig::Discrete { num_actions: 5 },
        );
        let (_, _, act_d, _, _) = unpack_batch(&batch_disc, &cfg_d, false, false, Device::Cpu).unwrap();
        assert_eq!(act_d.dims(), [1, 3]);
        assert_eq!(act_d.to_vec::<u32>().unwrap(), vec![5, 1, 3]);

        let batch_cont = SequenceBatch {
            frames,
            frames_u8: Vec::new(),
            shape: [1, 4, 3, 8, 8],
            actions_discrete: Vec::new(),
            actions_continuous: vec![0.9, -0.8, 0.25, -0.5, 0.1, 0.2],
            action_dim: 2,
            rewards: vec![0.0; 3],
            dones: vec![0u8; 3],
            frame_mask: vec![0, 1, 1, 1],
            step_mask,
            meta: Vec::new(),
        };
        let cfg_c =
            WorldModelConfig::new(WorldScale::TinyTest, [8, 8], 3, WorldActionConfig::Continuous { dim: 2 });
        let (_, _, act_c, _, _) = unpack_batch(&batch_cont, &cfg_c, false, false, Device::Cpu).unwrap();
        assert_eq!(act_c.dims(), [1, 3, 3]);
        assert_eq!(act_c.to_vec::<f32>().unwrap(), vec![0.0, 0.0, 0.0, 0.25, -0.5, 1.0, 0.1, 0.2, 1.0]);
    }
}
