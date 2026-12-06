//! Native trainer for [`super::WorldVae`] over any [`folo_data::world::WorldDataset`] with WSD
//! schedule, `PC-PEMA`, AMP + `GradScaler`, validation reconstruction PSNR, optional RAM frame
//! caching, deterministic `latent_scale` calibration, per-epoch event callbacks, and `.folo` weight
//! saving.

use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad, with_autocast};
use folo_data::world::{ResizeMode, WorldDataset, WorldRamCache, resize_frame};
use folo_nn::amp::GradScaler;
use folo_nn::optim::{AdamW, GradAccumulator, Optimizer, StandardGroups};
use folo_nn::{DecayKind, LrSchedule, ModelEma, Module};
use serde::{Deserialize, Serialize};

pub use super::config::WorldVaeTrainConfig;
use super::io::{WorldVaeMeta, load_world_vae, save_world_vae};
use super::loss::{VaeLoss, VaeLossConfig, mse_to_psnr};
use super::model::WorldVae;
use crate::codec::SpatialCodec;
use crate::error::{Result, WorldError};

/// Lower clamp on calibrated `latent_scale = 1.0 / std(mu)`.
const LATENT_SCALE_MIN: f64 = 0.05;
/// Upper clamp on calibrated `latent_scale = 1.0 / std(mu)`.
const LATENT_SCALE_MAX: f64 = 20.0;
/// Minimum global `std(mu)` required to calibrate `latent_scale` (guards against degenerate constant
/// encoders where `1.0 / std(mu)` would be undefined).
const LATENT_SCALE_MIN_STD: f64 = 1e-12;

/// Per-epoch progress summary emitted by [`WorldVaeTrainer`] when an event callback is registered.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WorldVaeEpochEvent {
    /// 1-based completed epoch index.
    pub epoch: u32,
    /// Total configured epochs for this run.
    pub epochs: u32,
    /// Mean total training loss across the epoch, or `None` when non-finite.
    pub train_loss: Option<f32>,
    /// Mean training reconstruction PSNR (dB) across the epoch, or `None` when non-finite.
    pub train_psnr: Option<f32>,
    /// Finite validation reconstruction PSNR (dB), if validation ran on this epoch.
    pub val_psnr: Option<f32>,
    /// Wall-clock duration of the epoch (including validation and checkpointing) in seconds.
    pub duration_s: f64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum ScaleEstimate {
    Calibrated(f32),
    Unchanged,
    Stopped,
}

/// Summary returned when [`WorldVaeTrainer::train`] completes or stops cleanly.
#[derive(Debug, Clone)]
pub struct WorldVaeTrainSummary {
    /// Total completed epochs.
    pub epochs_completed: u32,
    /// Total completed optimiser steps.
    pub steps_completed: u64,
    /// Mean total training loss of epoch 1.
    pub initial_train_loss: f32,
    /// Mean total training loss of the final epoch.
    pub final_train_loss: f32,
    /// Mean training reconstruction PSNR (dB) of epoch 1.
    pub initial_train_psnr: f32,
    /// Mean training reconstruction PSNR (dB) of the final epoch.
    pub final_train_psnr: f32,
    /// Best finite validation reconstruction PSNR (dB) observed, if validation ran.
    pub best_val_psnr: Option<f32>,
    /// 1-based epoch achieving the best checkpoint (by finite validation PSNR once validation has run,
    /// or by lowest training loss before the first validation epoch).
    pub best_epoch: Option<u32>,
    /// Final `latent_scale` (`z_scaled = mu * latent_scale`) of the trained model (calibrated over
    /// training frames when `cfg.calibrate_latent_scale` is enabled, matching `vae_best.folo` when
    /// saved, otherwise the EMA or live model).
    pub latent_scale: f32,
    /// True if training terminated early via the stop flag.
    pub stopped: bool,
}

type VaeEventCallback = Box<dyn FnMut(WorldVaeEpochEvent) + Send>;

/// Deterministic WSD + EMA + AMP trainer for [`WorldVae`].
pub struct WorldVaeTrainer {
    cfg: WorldVaeTrainConfig,
    meta: WorldVaeMeta,
    model: WorldVae,
    ema: Option<ModelEma<WorldVae>>,
    optimizer: AdamW,
    schedule: LrSchedule,
    acc: GradAccumulator,
    scaler: Option<GradScaler>,
    train_ds: Arc<dyn WorldDataset>,
    train_cache: Option<WorldRamCache>,
    train_frames: Vec<(usize, usize)>,
    val_ds: Option<Arc<dyn WorldDataset>>,
    rng: Rng,
    stop: Option<Arc<AtomicBool>>,
    on_event: Option<VaeEventCallback>,
}

impl WorldVaeTrainer {
    /// Construct a fresh [`WorldVaeTrainer`] over `train_ds` and optional `val_ds`.
    ///
    /// Indexes every individual frame `0..episode_len` across every episode (including final/terminal
    /// frames) without dropping tail frames or decoding duplicate pairs. When `cfg.cache_ram` is
    /// enabled, reserves a [`WorldRamCache`] against the shared process-wide RAM budget.
    pub fn new(
        cfg: WorldVaeTrainConfig,
        train_ds: Arc<dyn WorldDataset>,
        val_ds: Option<Arc<dyn WorldDataset>>,
    ) -> Result<Self> {
        cfg.validate()?;
        let train_frames = collect_frame_indices(train_ds.as_ref())?;
        let train_cache = if cfg.cache_ram {
            Some(WorldRamCache::new_frames(train_ds.clone(), cfg.image_size, ResizeMode::default())?)
        } else {
            None
        };
        let steps_per_epoch = train_frames.len().div_ceil(cfg.batch_size).max(1) as u64;

        let mut init_rng = Rng::seed(folo_data::mix_seed(&[cfg.seed, 0x5641_4501]));
        let mut model = WorldVae::new(cfg.vae.clone(), &mut init_rng)?;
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

        let groups = StandardGroups::from_module(&model).into_groups(cfg.lr0, 0.9, cfg.weight_decay);
        let optimizer = AdamW::new(groups)?;
        let total = (cfg.epochs as u64).saturating_mul(steps_per_epoch);
        let warmup = cfg.warmup_iters.min(total);
        let schedule = LrSchedule::with_warmup_iters(
            DecayKind::Wsd,
            cfg.epochs as u64,
            steps_per_epoch,
            cfg.lrf,
            warmup,
            0.0,
            0.9,
        )?
        .with_wsd(cfg.wsd_decay_fraction, cfg.wsd_tail)?;

        let acc = GradAccumulator::new(&model.parameters());
        let scaler = cfg.amp.then(GradScaler::new);
        let meta = WorldVaeMeta::from_model(&model)?;
        let rng = Rng::seed(folo_data::mix_seed(&[cfg.seed, 0x5641_4502]));

        Ok(Self {
            cfg,
            meta,
            model,
            ema,
            optimizer,
            schedule,
            acc,
            scaler,
            train_ds,
            train_cache,
            train_frames,
            val_ds,
            rng,
            stop: None,
            on_event: None,
        })
    }

    /// Attach a cooperative cancellation flag checked before each batch and epoch.
    pub fn with_stop_flag(mut self, stop: Arc<AtomicBool>) -> Self {
        self.stop = Some(stop);
        self
    }

    /// Register a callback invoked once after each completed epoch with its loss, PSNR, and duration.
    pub fn with_event_callback(mut self, f: impl FnMut(WorldVaeEpochEvent) + Send + 'static) -> Self {
        self.on_event = Some(Box::new(f));
        self
    }

    /// Borrow the live training [`WorldVae`].
    pub fn model(&self) -> &WorldVae {
        &self.model
    }

    /// Borrow the EMA shadow [`WorldVae`], if enabled.
    pub fn ema_model(&self) -> Option<&WorldVae> {
        self.ema.as_ref().map(ModelEma::module)
    }

    /// Borrow the trainer's current [`WorldVaeMeta`] (updated when [`Self::calibrate_latent_scale`] runs).
    pub fn meta(&self) -> &WorldVaeMeta {
        &self.meta
    }

    /// Consume the trainer and return the EMA model if enabled, otherwise the live model (in eval mode).
    pub fn into_best_model(self) -> WorldVae {
        match self.ema {
            Some(ema) => {
                let shadow = ema.module().clone_structure(self.cfg.seed).expect("matching VAE structure");
                let _g = no_grad();
                for (dst, src) in shadow.named_tensors().iter().zip(ema.module().named_tensors()) {
                    dst.tensor.copy_from(&src.tensor).expect("copy VAE EMA tensor");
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

    /// Save `.folo` weights from EMA (if enabled and requested) or the live model.
    pub fn save_weights(
        &self,
        path: impl AsRef<Path>,
        use_ema: bool,
        metrics: Option<serde_json::Value>,
    ) -> Result<()> {
        let m = if use_ema { self.ema_model().unwrap_or(&self.model) } else { &self.model };
        let meta = WorldVaeMeta::from_model(m)?;
        save_world_vae(path, m, &meta, metrics)
    }

    /// Deterministically calibrate `latent_scale = 1.0 / std(mu)` over a capped sample of training
    /// batches in `no_grad` + `F32` eval mode, clamp to `[0.05, 20.0]`, and apply it to the live
    /// model, EMA shadow (if enabled), and stored [`WorldVaeMeta`].
    ///
    /// Returns the resulting `latent_scale` of the primary inference model (EMA when enabled, else
    /// live). If unscaled `mu` contains non-finite values or has near-zero variance (`<= 1e-12`),
    /// leaves the existing `latent_scale` unchanged and returns it.
    pub fn calibrate_latent_scale(&mut self) -> Result<f32> {
        let live_est = self.estimate_live_latent_scale(false)?;
        let ema_est = match self.ema.as_ref() {
            Some(ema) => self.estimate_latent_scale(ema.module(), false)?,
            None => ScaleEstimate::Unchanged,
        };
        self.apply_calibrated_scales(live_est, ema_est)
    }

    fn estimate_live_latent_scale(&mut self, check_stop: bool) -> Result<ScaleEstimate> {
        let was_training = self.model.is_training();
        self.model.eval();
        let res = self.estimate_latent_scale(&self.model, check_stop);
        if was_training {
            self.model.train();
        }
        res
    }

    fn apply_calibrated_scales(&mut self, live_est: ScaleEstimate, ema_est: ScaleEstimate) -> Result<f32> {
        if let ScaleEstimate::Calibrated(scale) = live_est {
            self.model.set_latent_scale(scale)?;
        }
        if let (ScaleEstimate::Calibrated(scale), Some(ema)) = (ema_est, self.ema.as_mut()) {
            ema.with_module_mut(|m| m.set_latent_scale(scale))?;
        }
        let meta = WorldVaeMeta::from_model(self.ema_model().unwrap_or(&self.model))?;
        let scale = meta.vae.latent_scale;
        self.meta = meta;
        Ok(scale)
    }

    /// Estimate `(1.0 / global_std(mu)).clamp(0.05, 20.0)` over a deterministic shuffled sample of
    /// `self.train_frames` (capped to `cfg.calibrate_max_batches` when `> 0`) in `no_grad`, `F32`.
    fn estimate_latent_scale(&self, model: &WorldVae, check_stop: bool) -> Result<ScaleEstimate> {
        let mut order: Vec<usize> = (0..self.train_frames.len()).collect();
        shuffle_indices(&mut order, folo_data::mix_seed(&[self.cfg.seed, 0x5641_4504]));

        let _g = no_grad();
        with_autocast(false, || -> Result<ScaleEstimate> {
            let mut n = 0.0f64;
            let mut mean = 0.0f64;
            let mut m2 = 0.0f64;
            for (idx, chunk_idx) in order.chunks(self.cfg.batch_size).enumerate() {
                if self.cfg.calibrate_max_batches > 0 && idx >= self.cfg.calibrate_max_batches {
                    break;
                }
                if check_stop && self.is_stopped() {
                    return Ok(ScaleEstimate::Stopped);
                }
                let coords: Vec<(usize, usize)> = chunk_idx.iter().map(|&i| self.train_frames[i]).collect();
                let frames = load_frame_batch(
                    self.train_ds.as_ref(),
                    self.train_cache.as_ref(),
                    &coords,
                    self.cfg.image_size,
                    self.cfg.device,
                )?;
                let (mu, _logvar) = model.encode_dist(&frames)?;
                let vals = mu.to_dtype(DType::F32)?.to_vec::<f32>()?;
                if vals.is_empty() {
                    continue;
                }
                let nb = vals.len() as f64;
                let mut batch_sum = 0.0f64;
                for &v in &vals {
                    if !v.is_finite() {
                        return Ok(ScaleEstimate::Unchanged);
                    }
                    batch_sum += v as f64;
                }
                let batch_mean = batch_sum / nb;
                let mut batch_m2 = 0.0f64;
                for &v in &vals {
                    let d = (v as f64) - batch_mean;
                    batch_m2 += d * d;
                }
                if n == 0.0 {
                    n = nb;
                    mean = batch_mean;
                    m2 = batch_m2;
                } else {
                    let total_n = n + nb;
                    let delta = batch_mean - mean;
                    mean += delta * (nb / total_n);
                    m2 += batch_m2 + delta * delta * (n * nb / total_n);
                    n = total_n;
                }
            }
            if n == 0.0 {
                return Ok(ScaleEstimate::Unchanged);
            }
            let std = (m2 / n).sqrt();
            if !std.is_finite() || std <= LATENT_SCALE_MIN_STD {
                return Ok(ScaleEstimate::Unchanged);
            }
            let scale = (1.0 / std).clamp(LATENT_SCALE_MIN, LATENT_SCALE_MAX) as f32;
            Ok(ScaleEstimate::Calibrated(scale))
        })
    }

    /// Compute deterministic reconstruction PSNR (dB) of the current EMA (or live) VAE on `ds`.
    ///
    /// Evaluates every individual frame across every episode (up to `eval_max_batches` when > 0) with
    /// autocast disabled; returns `f32::NAN` if any reconstructed value is non-finite.
    pub fn evaluate(&self, ds: &Arc<dyn WorldDataset>) -> Result<f32> {
        let eval_model = self.ema_model().unwrap_or(&self.model);
        eval_model.eval();
        let val_frames = collect_frame_indices(ds.as_ref())?;
        let _g = no_grad();

        with_autocast(false, || -> Result<f32> {
            let mut total_sq_err = 0.0f64;
            let mut total_elems = 0u64;
            for (idx, chunk) in val_frames.chunks(self.cfg.batch_size).enumerate() {
                if self.cfg.eval_max_batches > 0 && idx >= self.cfg.eval_max_batches {
                    break;
                }
                let frames =
                    load_frame_batch(ds.as_ref(), None, chunk, self.cfg.image_size, self.cfg.device)?;
                let z = eval_model.encode(&frames)?;
                let recon = eval_model.decode(&z)?;
                let diff = recon.to_dtype(DType::F32)?.sub(&frames.to_dtype(DType::F32)?)?;
                let mse = diff.square()?.mean_all()?.to_device(Device::Cpu)?.item::<f32>()?;
                let n = frames.numel() as u64;
                total_sq_err += (mse as f64) * (n as f64);
                total_elems += n;
            }
            if total_elems == 0 {
                return Err(WorldError::Invalid(
                    "WorldVaeTrainer::evaluate: dataset contains no frames".into(),
                ));
            }
            let mean_mse = (total_sq_err / (total_elems as f64)) as f32;
            Ok(mse_to_psnr(mean_mse))
        })
    }

    /// Run `cfg.epochs` epochs of VAE training and return [`WorldVaeTrainSummary`].
    pub fn train(&mut self) -> Result<WorldVaeTrainSummary> {
        if let Some(ref dir) = self.cfg.save_dir {
            std::fs::create_dir_all(dir.join("weights"))?;
        }

        let mut initial_loss = None;
        let mut initial_psnr = None;
        let mut final_loss = 0.0f32;
        let mut final_psnr = 0.0f32;
        let mut best_val_psnr: Option<f32> = None;
        let mut best_fitness: Option<f64> = None;
        let mut best_from_val = false;
        let mut best_epoch: Option<u32> = None;
        let mut last_metrics: Option<serde_json::Value> = None;
        let mut best_metrics: Option<serde_json::Value> = None;
        let mut epochs_done = 0u32;
        let mut stopped = false;

        let mut order: Vec<usize> = (0..self.train_frames.len()).collect();

        for epoch in 0..self.cfg.epochs {
            if self.is_stopped() {
                stopped = true;
                break;
            }
            let epoch_t0 = Instant::now();
            self.model.train();
            shuffle_indices(&mut order, folo_data::mix_seed(&[self.cfg.seed, epoch as u64, 0x5641_4503]));
            let mut sum_loss = 0.0f64;
            let mut sum_rank_loss = 0.0f64;
            let mut sum_mse = 0.0f64;
            let mut samples = 0u64;
            let mut epoch_loss_cfg = self.cfg.loss.clone();
            epoch_loss_cfg.kl_weight = self.cfg.effective_kl_weight(epoch);
            let delta_kl_w = (self.cfg.loss.kl_weight as f64) - (epoch_loss_cfg.kl_weight as f64);

            for chunk_idx in order.chunks(self.cfg.batch_size) {
                if self.is_stopped() {
                    stopped = true;
                    break;
                }
                let coords: Vec<(usize, usize)> = chunk_idx.iter().map(|&i| self.train_frames[i]).collect();
                let b = coords.len();
                let frames = load_frame_batch(
                    self.train_ds.as_ref(),
                    self.train_cache.as_ref(),
                    &coords,
                    self.cfg.image_size,
                    self.cfg.device,
                )?;
                let loss = self.step_batch(&frames, &epoch_loss_cfg)?;
                let batch_rank_loss = if delta_kl_w != 0.0 {
                    (loss.total_value as f64) + delta_kl_w * (loss.kl as f64)
                } else {
                    loss.total_value as f64
                };
                sum_loss += (loss.total_value as f64) * (b as f64);
                sum_rank_loss += batch_rank_loss * (b as f64);
                sum_mse += (loss.mse as f64) * (b as f64);
                samples += b as u64;
            }
            if stopped {
                self.acc.zero();
                break;
            }

            let denom = samples.max(1) as f64;
            final_loss = (sum_loss / denom) as f32;
            let rank_loss = sum_rank_loss / denom;
            final_psnr = mse_to_psnr((sum_mse / denom) as f32);
            if initial_loss.is_none() {
                initial_loss = Some(final_loss);
                initial_psnr = Some(final_psnr);
            }
            epochs_done = epoch + 1;

            let should_eval = self.val_ds.is_some()
                && self.cfg.eval_every > 0
                && (epochs_done.is_multiple_of(self.cfg.eval_every) || epochs_done == self.cfg.epochs);
            let val_psnr = if should_eval {
                let vds = self.val_ds.as_ref().expect("checked").clone();
                let p = self.evaluate(&vds)?;
                p.is_finite().then_some(p)
            } else {
                None
            };

            let (fitness, from_val) = match val_psnr {
                Some(p) => (p as f64, true),
                None if !should_eval && final_loss.is_finite() && rank_loss.is_finite() => {
                    (-rank_loss, false)
                }
                // Validation ran and produced non-finite PSNR (diverged): never overwrite a healthy best.
                None => (f64::NAN, false),
            };
            let is_best = fitness.is_finite()
                && match (best_from_val, from_val, best_fitness) {
                    (_, _, None) => true,
                    (false, true, _) => true,
                    (true, false, _) => false,
                    (_, _, Some(prev)) => !prev.is_finite() || fitness > prev,
                };
            if is_best {
                best_fitness = Some(fitness);
                best_from_val = from_val;
                best_epoch = Some(epochs_done);
                if let Some(p) = val_psnr {
                    best_val_psnr = Some(p);
                }
            }

            let metrics = serde_json::json!({
                "epoch": epochs_done,
                "train_loss": final_loss,
                "train_psnr": final_psnr,
                "val_psnr": val_psnr,
            });
            last_metrics = Some(metrics.clone());
            if is_best {
                best_metrics = Some(metrics.clone());
            }

            if let Some(ref dir) = self.cfg.save_dir {
                let wdir = dir.join("weights");
                self.save_weights(wdir.join("vae_last.folo"), false, Some(metrics.clone()))?;
                if is_best {
                    self.save_weights(wdir.join("vae_best.folo"), true, Some(metrics))?;
                }
            }

            let duration_s = epoch_t0.elapsed().as_secs_f64();
            if let Some(ref mut cb) = self.on_event {
                cb(WorldVaeEpochEvent {
                    epoch: epochs_done,
                    epochs: self.cfg.epochs,
                    train_loss: final_loss.is_finite().then_some(final_loss),
                    train_psnr: final_psnr.is_finite().then_some(final_psnr),
                    val_psnr,
                    duration_s,
                });
            }
        }

        let mut latent_scale = self.ema_model().unwrap_or(&self.model).config().latent_scale;
        if !stopped && epochs_done > 0 && self.cfg.calibrate_latent_scale {
            if self.is_stopped() {
                stopped = true;
            } else {
                let (cal_scale, cal_stopped) =
                    self.finalize_calibrated_weights(epochs_done, best_epoch, last_metrics, best_metrics)?;
                if cal_stopped {
                    stopped = true;
                } else {
                    latent_scale = cal_scale;
                }
            }
        }

        Ok(WorldVaeTrainSummary {
            epochs_completed: epochs_done,
            steps_completed: self.optimizer.step_count(),
            initial_train_loss: initial_loss.unwrap_or(0.0),
            final_train_loss: final_loss,
            initial_train_psnr: initial_psnr.unwrap_or(0.0),
            final_train_psnr: final_psnr,
            best_val_psnr,
            best_epoch,
            latent_scale,
            stopped,
        })
    }

    /// Run stop-aware final calibration across the live model, EMA shadow, and any earlier saved
    /// `vae_best.folo`. Returns `(primary_scale, false)` once all calibrated models and checkpoints
    /// are atomically updated, or `(existing_scale, true)` if cancelled before writing anything.
    fn finalize_calibrated_weights(
        &mut self,
        epochs_done: u32,
        best_epoch: Option<u32>,
        last_metrics: Option<serde_json::Value>,
        best_metrics: Option<serde_json::Value>,
    ) -> Result<(f32, bool)> {
        let existing_scale = self.ema_model().unwrap_or(&self.model).config().latent_scale;
        let live_est = self.estimate_live_latent_scale(true)?;
        if matches!(live_est, ScaleEstimate::Stopped) {
            return Ok((existing_scale, true));
        }
        let ema_est = match self.ema.as_ref() {
            Some(ema) => self.estimate_latent_scale(ema.module(), true)?,
            None => ScaleEstimate::Unchanged,
        };
        if matches!(ema_est, ScaleEstimate::Stopped) {
            return Ok((existing_scale, true));
        }

        let earlier_best = if let Some(ref dir) = self.cfg.save_dir
            && best_epoch.is_some()
            && best_epoch != Some(epochs_done)
        {
            let best_path = dir.join("weights").join("vae_best.folo");
            if best_path.is_file() {
                let (mut best_vae, _) = load_world_vae(&best_path)?;
                if !self.cfg.device.is_cpu() {
                    best_vae.to_device(self.cfg.device)?;
                }
                best_vae.eval();
                let est = self.estimate_latent_scale(&best_vae, true)?;
                if matches!(est, ScaleEstimate::Stopped) {
                    return Ok((existing_scale, true));
                }
                Some((best_path, best_vae, est))
            } else {
                None
            }
        } else {
            None
        };

        if self.is_stopped() {
            return Ok((existing_scale, true));
        }

        let mut latent_scale = self.apply_calibrated_scales(live_est, ema_est)?;
        if let Some(ref dir) = self.cfg.save_dir {
            let wdir = dir.join("weights");
            let live_scale = self.model.config().latent_scale;
            let last_m = with_latent_scale_metric(last_metrics, live_scale);
            self.save_weights(wdir.join("vae_last.folo"), false, last_m)?;

            if best_epoch == Some(epochs_done) {
                let best_m = with_latent_scale_metric(best_metrics, latent_scale);
                self.save_weights(wdir.join("vae_best.folo"), true, best_m)?;
            } else if let Some((best_path, mut best_vae, best_est)) = earlier_best {
                latent_scale = match best_est {
                    ScaleEstimate::Calibrated(s) => {
                        best_vae.set_latent_scale(s)?;
                        let best_meta = WorldVaeMeta::from_model(&best_vae)?;
                        let best_m = with_latent_scale_metric(best_metrics, s);
                        save_world_vae(&best_path, &best_vae, &best_meta, best_m)?;
                        s
                    }
                    ScaleEstimate::Unchanged | ScaleEstimate::Stopped => best_vae.config().latent_scale,
                };
            }
        }
        Ok((latent_scale, false))
    }

    fn step_batch(&mut self, frames: &Tensor, loss_cfg: &VaeLossConfig) -> Result<VaeLoss> {
        let loss = {
            let _amp = self.cfg.amp.then(folo_core::autocast);
            let (mu, logvar) = self.model.encode_dist(frames)?;
            let z = self.model.reparameterize(&mu, &logvar, &mut self.rng)?;
            let recon = self.model.decode_unscaled(&z)?;
            VaeLoss::compute(loss_cfg, &recon, frames, &mu, &logvar)?
        };

        let finite_loss = loss.total_value.is_finite();
        let step_res = (|| -> Result<()> {
            if finite_loss {
                let scaled = match &self.scaler {
                    Some(sc) => loss.total.mul_scalar(sc.scale() as f32)?,
                    None => loss.total.clone(),
                };
                let grads = scaled.backward()?;
                self.acc.add(&grads)?;
            }

            let clip = self.cfg.grad_clip as f64;
            let finite = if let Some(ref mut sc) = self.scaler {
                let ok = finite_loss && self.acc.unscale_clip(sc.inv_scale(), clip)?;
                sc.update(!ok);
                ok
            } else {
                finite_loss && self.acc.unscale_clip(1.0, clip)?
            };

            if finite {
                self.schedule.apply(&mut self.optimizer);
                self.optimizer.step(&self.acc)?;
                let lf = self.schedule.effective_lf(self.schedule.step());
                if let Some(ref mut ema) = self.ema {
                    ema.update_with_lf(&self.model, lf)?;
                }
                self.schedule.advance();
            }
            Ok(())
        })();
        self.acc.zero();
        step_res?;
        Ok(loss)
    }

    fn is_stopped(&self) -> bool {
        self.stop.as_ref().is_some_and(|f| f.load(Ordering::Acquire))
    }
}

fn with_latent_scale_metric(metrics: Option<serde_json::Value>, scale: f32) -> Option<serde_json::Value> {
    metrics.map(|mut v| {
        if let Some(obj) = v.as_object_mut() {
            obj.insert("latent_scale".into(), serde_json::json!(scale));
        }
        v
    })
}

fn collect_frame_indices(ds: &dyn WorldDataset) -> Result<Vec<(usize, usize)>> {
    let mut coords = Vec::new();
    for ep in 0..ds.len() {
        let len = ds.episode_len(ep);
        for f in 0..len {
            coords.push((ep, f));
        }
    }
    if coords.is_empty() {
        return Err(WorldError::Invalid("WorldVaeTrainer: dataset contains no frames".into()));
    }
    Ok(coords)
}

fn shuffle_indices(indices: &mut [usize], seed: u64) {
    let mut rng = Rng::seed(seed);
    for i in (1..indices.len()).rev() {
        let j = (rng.next_u64() as usize) % (i + 1);
        indices.swap(i, j);
    }
}

#[inline]
fn unpack_rgb24_to_chw_01(rgb: &[u8], dst: &mut [f32], hw: usize) {
    let (r, gb) = dst.split_at_mut(hw);
    let (g, b) = gb.split_at_mut(hw);
    for p in 0..hw {
        r[p] = (rgb[p * 3] as f32) * (1.0 / 255.0);
        g[p] = (rgb[p * 3 + 1] as f32) * (1.0 / 255.0);
        b[p] = (rgb[p * 3 + 2] as f32) * (1.0 / 255.0);
    }
}

fn load_frame_batch(
    ds: &dyn WorldDataset,
    cache: Option<&WorldRamCache>,
    coords: &[(usize, usize)],
    target_size: [u32; 2],
    device: Device,
) -> Result<Tensor> {
    let b = coords.len();
    let [tw, th] = target_size;
    let hw = (tw as usize) * (th as usize);
    let mut buf = vec![0.0f32; b * 3 * hw];
    if let Some(ram) = cache {
        ram.fill_chw_01_batch(coords, &mut buf)?;
    } else {
        for (bi, &(ep, fi)) in coords.iter().enumerate() {
            let base = bi * 3 * hw;
            if ds.episode_resolution(ep) == target_size
                && let Some(raw) = ds.get_raw_rgb24(ep, fi)
                && raw.len() == hw * 3
            {
                unpack_rgb24_to_chw_01(raw, &mut buf[base..base + 3 * hw], hw);
                continue;
            }
            let raw = ds.get_frame(ep, fi)?;
            let img = if [raw.width, raw.height] == target_size {
                raw
            } else {
                resize_frame(&raw, target_size, ResizeMode::default())
            };
            if img.data.len() != hw * 3 {
                return Err(WorldError::Invalid(format!(
                    "WorldVaeTrainer: frame ({ep}, {fi}) RGB buffer length {} != expected {}",
                    img.data.len(),
                    hw * 3
                )));
            }
            unpack_rgb24_to_chw_01(&img.data, &mut buf[base..base + 3 * hw], hw);
        }
    }
    let tensor = Tensor::from_vec(buf, [b, 3, th as usize, tw as usize])?;
    Ok(if device.is_cpu() { tensor } else { tensor.to_device(device)? })
}
