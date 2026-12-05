//! Native trainer for [`super::WorldVae`] over any [`folo_data::world::WorldDataset`] with WSD
//! schedule, `PC-PEMA`, AMP + `GradScaler`, validation reconstruction PSNR, and `.folo` weight saving.

use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad};
use folo_data::world::{
    FrameNormalize, SequenceBatch, SequenceLoader, SequenceLoaderConfig, StartPadding, WindowSampling,
    WorldDataset,
};
use folo_nn::amp::GradScaler;
use folo_nn::optim::{AdamW, GradAccumulator, Optimizer, StandardGroups};
use folo_nn::{DecayKind, LrSchedule, ModelEma, Module};

pub use super::config::WorldVaeTrainConfig;
use super::io::{WorldVaeMeta, save_world_vae};
use super::loss::{VaeLoss, mse_to_psnr};
use super::model::WorldVae;
use crate::codec::SpatialCodec;
use crate::error::{Result, WorldError};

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
    /// Best validation reconstruction PSNR (dB) observed, if validation ran.
    pub best_val_psnr: Option<f32>,
    /// 1-based epoch achieving `best_val_psnr`.
    pub best_epoch: Option<u32>,
    /// True if training terminated early via the stop flag.
    pub stopped: bool,
}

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
    loader: SequenceLoader,
    val_ds: Option<Arc<dyn WorldDataset>>,
    rng: Rng,
    stop: Option<Arc<AtomicBool>>,
}

impl WorldVaeTrainer {
    /// Construct a fresh [`WorldVaeTrainer`] over `train_ds` and optional `val_ds`.
    pub fn new(
        cfg: WorldVaeTrainConfig,
        train_ds: Arc<dyn WorldDataset>,
        val_ds: Option<Arc<dyn WorldDataset>>,
    ) -> Result<Self> {
        cfg.validate()?;
        let loader = build_frame_loader(train_ds, &cfg, true)?;
        let steps_per_epoch = (loader.batches_per_epoch().max(1)) as u64;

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
        let meta = WorldVaeMeta::new(cfg.vae.clone())?;
        let rng = Rng::seed(folo_data::mix_seed(&[cfg.seed, 0x5641_4502]));

        Ok(Self { cfg, meta, model, ema, optimizer, schedule, acc, scaler, loader, val_ds, rng, stop: None })
    }

    /// Attach a cooperative cancellation flag checked before each batch and epoch.
    pub fn with_stop_flag(mut self, stop: Arc<AtomicBool>) -> Self {
        self.stop = Some(stop);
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

    /// Consume the trainer and return the EMA model if enabled, otherwise the live model (in eval mode).
    pub fn into_best_model(self) -> WorldVae {
        match self.ema {
            Some(ema) => {
                let shadow = self.model.clone_structure(self.cfg.seed).expect("matching VAE structure");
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
        save_world_vae(path, m, &self.meta, metrics)
    }

    /// Compute deterministic reconstruction PSNR (dB) of the current EMA (or live) VAE on `ds`.
    pub fn evaluate(&self, ds: &Arc<dyn WorldDataset>) -> Result<f32> {
        let eval_model = self.ema_model().unwrap_or(&self.model);
        eval_model.eval();
        let val_loader = build_frame_loader(ds.clone(), &self.cfg, false)?;
        let _g = no_grad();

        let mut total_sq_err = 0.0f64;
        let mut total_elems = 0u64;
        for (idx, batch_res) in val_loader.epoch(0).enumerate() {
            if self.cfg.eval_max_batches > 0 && idx >= self.cfg.eval_max_batches {
                break;
            }
            let batch = batch_res?;
            if batch.is_empty() {
                continue;
            }
            let frames = unpack_first_frames(&batch, self.cfg.device)?;
            let z = eval_model.encode(&frames)?;
            let recon = eval_model.decode(&z)?;
            let diff = recon.to_dtype(DType::F32)?.sub(&frames.to_dtype(DType::F32)?)?;
            let mse = diff.square()?.mean_all()?.to_device(Device::Cpu)?.item::<f32>()?;
            let n = frames.numel() as u64;
            total_sq_err += (mse as f64) * (n as f64);
            total_elems += n;
        }
        let mean_mse = if total_elems > 0 { (total_sq_err / (total_elems as f64)) as f32 } else { 0.0 };
        Ok(mse_to_psnr(mean_mse))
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
        let mut best_epoch: Option<u32> = None;
        let mut epochs_done = 0u32;
        let mut stopped = false;

        for epoch in 0..self.cfg.epochs {
            if self.is_stopped() {
                stopped = true;
                break;
            }
            self.model.train();
            let mut sum_loss = 0.0f64;
            let mut sum_mse = 0.0f64;
            let mut samples = 0u64;

            for batch_res in self.loader.epoch(epoch) {
                if self.is_stopped() {
                    stopped = true;
                    break;
                }
                let batch = batch_res?;
                let b = batch.len();
                if b == 0 {
                    continue;
                }
                let loss = self.step_batch(&batch)?;
                sum_loss += (loss.total_value as f64) * (b as f64);
                sum_mse += (loss.mse as f64) * (b as f64);
                samples += b as u64;
            }
            if stopped {
                self.acc.zero();
                break;
            }

            let denom = samples.max(1) as f64;
            final_loss = (sum_loss / denom) as f32;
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
                Some(self.evaluate(&vds)?)
            } else {
                None
            };

            let fitness = match val_psnr {
                Some(p) if p.is_finite() => p as f64,
                _ => -(final_loss as f64),
            };
            let is_best =
                fitness.is_finite() && best_fitness.is_none_or(|prev| !prev.is_finite() || fitness > prev);
            if is_best {
                best_fitness = Some(fitness);
                best_epoch = Some(epochs_done);
                if let Some(p) = val_psnr {
                    best_val_psnr = Some(p);
                }
            }

            if let Some(ref dir) = self.cfg.save_dir {
                let wdir = dir.join("weights");
                let metrics = Some(serde_json::json!({
                    "epoch": epochs_done,
                    "train_loss": final_loss,
                    "train_psnr": final_psnr,
                    "val_psnr": val_psnr,
                }));
                self.save_weights(wdir.join("vae_last.folo"), false, metrics.clone())?;
                if is_best {
                    self.save_weights(wdir.join("vae_best.folo"), true, metrics)?;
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
            stopped,
        })
    }

    fn step_batch(&mut self, batch: &SequenceBatch) -> Result<VaeLoss> {
        let frames = unpack_first_frames(batch, self.cfg.device)?;
        let loss = {
            let _amp = self.cfg.amp.then(folo_core::autocast);
            let (mu, logvar) = self.model.encode_dist(&frames)?;
            let z = self.model.reparameterize(&mu, &logvar, &mut self.rng)?;
            let recon = self.model.decode_unscaled(&z)?;
            VaeLoss::compute(&self.cfg.loss, &recon, &frames, &mu, &logvar)?
        };

        let finite_loss = loss.total_value.is_finite();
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
        self.acc.zero();
        Ok(loss)
    }

    fn is_stopped(&self) -> bool {
        self.stop.as_ref().is_some_and(|f| f.load(Ordering::Acquire))
    }
}

fn build_frame_loader(
    ds: Arc<dyn WorldDataset>,
    cfg: &WorldVaeTrainConfig,
    shuffle: bool,
) -> Result<SequenceLoader> {
    let lcfg = SequenceLoaderConfig {
        batch_size: cfg.batch_size,
        context_len: 1,
        rollout_len: 1,
        frame_stride: 1,
        size: cfg.image_size,
        start_padding: StartPadding::None,
        sampling: WindowSampling::AllWindows,
        u8_frames: false,
        normalize: FrameNormalize::ZeroToOne,
        workers: cfg.loader_workers,
        shuffle,
        drop_last: false,
        seed: cfg.seed,
        ..SequenceLoaderConfig::default()
    };
    Ok(SequenceLoader::new(ds, lcfg)?)
}

fn unpack_first_frames(batch: &SequenceBatch, device: Device) -> Result<Tensor> {
    let [b, t, c, h, w] = batch.shape;
    if c != 3 || t == 0 {
        return Err(WorldError::Invalid(format!(
            "WorldVaeTrainer: expected [B, T>=1, 3, H, W], got {:?}",
            batch.shape
        )));
    }
    let frame_elems = 3 * h * w;
    let mut buf = Vec::with_capacity(b * frame_elems);
    for bi in 0..b {
        let off = bi * t * frame_elems;
        buf.extend_from_slice(&batch.frames[off..off + frame_elems]);
    }
    let tensor = Tensor::from_vec(buf, [b, 3, h, w])?;
    Ok(if device.is_cpu() { tensor } else { tensor.to_device(device)? })
}
