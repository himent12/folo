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
    WorldCheckpointParts, WorldWeightsMeta, resume_world_checkpoint, save_world_checkpoint,
    save_world_weights,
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
    val_ds: Option<Arc<dyn WorldDataset>>,
    rng: RngState,
    start_epoch: u32,
    best: BestState,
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
        cfg.validate()?;
        validate_dataset_action_compat(&cfg.model.action, train_ds.action_space())?;
        let loader = build_sequence_loader(train_ds.clone(), &cfg)?;
        let batches_per_epoch = loader.batches_per_epoch();
        let steps_per_epoch = batches_per_epoch.div_ceil(cfg.grad_accum_steps) as u64;

        let mut init_rng = Rng::seed(folo_data::mix_seed(&[cfg.seed, 0x1717_0001]));
        let mut model = FlowWorldModel::new(cfg.model.clone(), &mut init_rng)?;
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
        let meta = WorldWeightsMeta::new(
            cfg.model.clone(),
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
            val_ds,
            rng,
            start_epoch: 0,
            best: BestState::default(),
            stop: None,
            on_event: None,
        })
    }

    /// Resume training bit-exactly from a saved `.folo` world checkpoint.
    pub fn resume(
        ckpt_path: impl AsRef<Path>,
        cfg: WorldTrainConfig,
        train_ds: Arc<dyn WorldDataset>,
        val_ds: Option<Arc<dyn WorldDataset>>,
    ) -> Result<Self> {
        let mut trainer = Self::new(cfg, train_ds, val_ds)?;
        let ema_ref: Option<&mut dyn EmaState> = match trainer.ema.as_mut() {
            Some(e) => Some(e),
            None => None,
        };
        let resumed =
            resume_world_checkpoint(ckpt_path, &trainer.model, trainer.optimizer.as_mut(), ema_ref)?;
        trainer.meta = resumed.meta;
        trainer.schedule = resumed.resumed.schedule;
        trainer.rng = resumed.resumed.rng;
        trainer.start_epoch = resumed.resumed.epoch as u32;
        trainer.best = resumed.resumed.best;
        if let Some(sc) = resumed.scaler {
            trainer.scaler = Some(sc);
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
        let loss = self.forward_backward_microbatch(batch, 1.0)?;
        self.apply_optimizer_step()?;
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
            let mut batch_count = 0u64;
            let mut accum_in_window = 0usize;

            let iter = self.loader.epoch(epoch);
            for (batch_idx, batch_res) in iter.enumerate() {
                if self.is_stopped() {
                    stopped = true;
                    break;
                }
                let batch = batch_res?;
                let remaining = batches_per_epoch.saturating_sub(batch_idx);
                let window_len = if accum_in_window == 0 {
                    remaining.min(self.cfg.grad_accum_steps).max(1)
                } else {
                    self.cfg.grad_accum_steps.min(accum_in_window + remaining).max(1)
                };
                let scale = 1.0 / (window_len as f32);
                let step_t0 = Instant::now();
                let bl = self.forward_backward_microbatch(&batch, scale)?;
                sum_flow += bl.flow as f64;
                sum_rew += bl.reward as f64;
                sum_done += bl.done as f64;
                sum_total += bl.total as f64;
                batch_count += 1;
                accum_in_window += 1;

                let is_last_batch = batch_idx + 1 == batches_per_epoch;
                if accum_in_window >= self.cfg.grad_accum_steps || is_last_batch {
                    self.apply_optimizer_step()?;
                    accum_in_window = 0;

                    let step = self.optimizer.step_count();
                    let elapsed_s = step_t0.elapsed().as_secs_f64().max(1e-6);
                    let samples_per_s = (batch.len() as f64 / elapsed_s) as f32;
                    let rem_steps = total_steps.saturating_sub(step);
                    let eta_s = rem_steps as f64 * elapsed_s;
                    let lr = self.optimizer.groups().first().map_or(self.cfg.lr0, |g| g.lr) as f32;

                    self.emit(WorldEvent::Step(WorldStep {
                        epoch: epoch + 1,
                        step,
                        lr,
                        loss: bl,
                        samples_per_s,
                        eta_s,
                        steps_per_epoch,
                        epochs: total_epochs,
                    }));
                }
            }

            if stopped {
                self.acc.zero();
                break;
            }

            let denom = batch_count.max(1) as f64;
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

            // Track best epoch (higher 1-step PSNR if available, otherwise lower train loss).
            let fitness = match val_psnr {
                Some(p) if p.is_finite() => p as f64,
                _ => -(final_loss.total as f64),
            };
            let is_best = self.best.fitness.is_none_or(|prev| fitness > prev);
            if is_best {
                self.best = BestState { epoch: epochs_done as i64, fitness: Some(fitness) };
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
            let bp = self.best.fitness.filter(|&v| v > 0.0).map(|v| v as f32);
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
    ) -> Result<WorldLoss> {
        let (x1, ctx, act, rew, done) = unpack_batch(batch, &self.cfg.model, self.cfg.device)?;
        let flow_rng = self.rng.streams.get_mut("flow").expect("flow RNG stream present");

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

        Ok(WorldLoss { flow: fl.velocity, reward: fl.reward, done: fl.done, total: fl.total_value })
    }

    fn apply_optimizer_step(&mut self) -> Result<()> {
        let clip = self.cfg.grad_clip as f64;
        let finite = if let Some(ref mut sc) = self.scaler {
            let ok = self.acc.unscale_clip(sc.inv_scale(), clip)?;
            sc.update(!ok);
            ok
        } else {
            if clip > 0.0 {
                self.acc.clip_grad_norm(clip)?;
            }
            true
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
        Ok(())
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

type UnpackedBatch = (Tensor, Tensor, Tensor, Option<Tensor>, Option<Tensor>);

fn unpack_batch(
    batch: &SequenceBatch,
    cfg: &crate::config::WorldModelConfig,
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
        WorldActionConfig::Discrete { .. } => {
            let mut a = Vec::with_capacity(b);
            for bi in 0..b {
                a.push(batch.actions_discrete[bi * steps + act_step]);
            }
            Tensor::from_vec(a, [b])?
        }
        WorldActionConfig::Continuous { dim } => {
            let mut a = Vec::with_capacity(b * dim);
            for bi in 0..b {
                let off = (bi * steps + act_step) * dim;
                a.extend_from_slice(&batch.actions_continuous[off..off + dim]);
            }
            Tensor::from_vec(a, [b, dim])?
        }
    };

    let (mut rew, mut done) = if cfg.predict_reward_done {
        let mut r = Vec::with_capacity(b);
        let mut d = Vec::with_capacity(b);
        for bi in 0..b {
            r.push(batch.rewards[bi * steps + act_step]);
            d.push(u8::from(batch.dones[bi * steps + act_step] == 1));
        }
        (Some(Tensor::from_vec(r, [b])?), Some(Tensor::from_vec(d, [b])?))
    } else {
        (None, None)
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
