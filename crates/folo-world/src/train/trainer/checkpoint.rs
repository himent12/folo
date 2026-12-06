//! Checkpoint saving, weights export, and bit-exact `.folo` resume for [`WorldTrainer`].

use std::path::Path;
use std::sync::Arc;

use folo_data::world::{ActionSpace, WorldDataset};
use folo_nn::{EmaState, LrSchedule, Module};

use super::WorldTrainer;
use crate::error::{Result, WorldError};
use crate::io::{
    WorldCheckpointParts, inspect_world_meta, resume_world_checkpoint, save_world_checkpoint,
    save_world_weights,
};
use crate::train::config::{WorldTrainConfig, validate_resume_config_compat};
use crate::train::latent::vae_fingerprint;
use crate::vae::WorldVae;

impl WorldTrainer {
    /// Resume pixel-space training from a saved `.folo` world checkpoint (bit-exact on CPU when
    /// resuming with the same `epochs` budget; extending `epochs` preserves the restored optimizer,
    /// EMA, RNG, and step-based Self-Forcing ramp schedule while extending the WSD decay horizon to
    /// the larger epoch budget).
    ///
    /// Trajectory-defining settings (`model` architecture/action/size, `flow`, `augment`, `optimizer`,
    /// `batch_size`, `grad_accum_steps`, `bptt_steps`, `terminal_oversample`, `self_forcing_prob`,
    /// `self_forcing_ramp_epochs`, `self_forcing_steps`, `context_noise_std`, `lr0`, `lrf`,
    /// `weight_decay`, `warmup_iters`, `wsd_*`, `grad_clip`, `use_ema`, `ema_power`, `amp`, `seed`)
    /// must match the saved checkpoint; runtime/output overrides (`epochs`, `device`, `save_dir`, `eval_every`,
    /// `eval_episodes`, `eval_horizon`, `sample`, `loader_workers`, `cache_ram`,
    /// `model.grad_checkpoint`) are permitted.
    pub fn resume(
        ckpt_path: impl AsRef<Path>,
        cfg: WorldTrainConfig,
        train_ds: Arc<dyn WorldDataset>,
        val_ds: Option<Arc<dyn WorldDataset>>,
    ) -> Result<Self> {
        let ckpt_meta = inspect_world_meta(&ckpt_path)?;
        if ckpt_meta.model.latent_space {
            return Err(WorldError::Invalid(
                "checkpoint is a latent-space world model; use WorldTrainer::resume_latent with a WorldVae"
                    .into(),
            ));
        }
        let train_space = train_ds.action_space().clone();
        let mut trainer = Self::new_with_spec(cfg, ckpt_meta.spec, train_ds, val_ds)?;
        trainer.restore_from_checkpoint(&ckpt_path, &train_space)?;
        Ok(trainer)
    }

    /// Resume latent-space training bit-exactly from a saved latent `.folo` world checkpoint paired
    /// with the same frozen [`WorldVae`].
    pub fn resume_latent(
        ckpt_path: impl AsRef<Path>,
        cfg: WorldTrainConfig,
        vae: WorldVae,
        train_ds: Arc<dyn WorldDataset>,
        val_ds: Option<Arc<dyn WorldDataset>>,
    ) -> Result<Self> {
        let ckpt_meta = inspect_world_meta(&ckpt_path)?;
        if !ckpt_meta.model.latent_space {
            return Err(WorldError::Invalid(
                "checkpoint is a pixel-space world model; use WorldTrainer::resume instead of resume_latent"
                    .into(),
            ));
        }
        if !ckpt_meta.model.same_architecture(&cfg.model) {
            return Err(WorldError::Invalid(
                "cannot resume: model architecture/config does not match checkpoint".into(),
            ));
        }
        let train_space = train_ds.action_space().clone();
        if let Some(ref saved_space) = ckpt_meta.action_space
            && saved_space != &train_space
        {
            return Err(WorldError::Invalid(format!(
                "cannot resume: dataset action space {train_space:?} does not match checkpoint action space {saved_space:?}"
            )));
        }
        let mut trainer = Self::new_latent_with_spec(cfg, ckpt_meta.spec, vae, train_ds, val_ds)?;
        trainer.restore_from_checkpoint(&ckpt_path, &train_space)?;
        Ok(trainer)
    }

    fn restore_from_checkpoint(
        &mut self,
        ckpt_path: impl AsRef<Path>,
        train_space: &ActionSpace,
    ) -> Result<()> {
        let ema_ref: Option<&mut dyn EmaState> = match self.ema.as_mut() {
            Some(e) => Some(e),
            None => None,
        };
        let resumed = resume_world_checkpoint(&ckpt_path, &self.model, self.optimizer.as_mut(), ema_ref)?;

        let saved_cfg: WorldTrainConfig = serde_json::from_value(resumed.resumed.train_config.clone())
            .map_err(|e| WorldError::Invalid(format!("checkpoint folo.train config is invalid: {e}")))?;
        validate_resume_config_compat(&saved_cfg, &self.cfg)?;

        if let Some(ref vae) = self.vae
            && let Some(saved_fp) =
                resumed.resumed.train_config.get("vae_fingerprint").and_then(|v| v.as_u64())
        {
            let cur_fp = vae_fingerprint(vae)?;
            if saved_fp != cur_fp {
                return Err(WorldError::Invalid(
                    "cannot resume: WorldVae config (including latent_scale) or weights do not match checkpoint"
                        .into(),
                ));
            }
        }

        if let Some(ref saved_space) = resumed.meta.action_space
            && saved_space != train_space
        {
            return Err(WorldError::Invalid(format!(
                "cannot resume: dataset action space {train_space:?} does not match checkpoint action space {saved_space:?}"
            )));
        }

        let want_sched = self.schedule.contract();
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

        match (self.cfg.amp, resumed.scaler) {
            (true, Some(sc)) => self.scaler = Some(sc),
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
            (false, None) => self.scaler = None,
        }
        if !resumed.resumed.rng.streams.contains_key("flow") {
            return Err(WorldError::Invalid("checkpoint folo.rng is missing required `flow` stream".into()));
        }

        self.schedule = if want_sched.epochs > got_sched.epochs {
            let mut extended = got_sched.clone();
            extended.epochs = want_sched.epochs;
            LrSchedule::from_contract(extended)?
        } else {
            resumed.resumed.schedule
        };
        self.meta = resumed.meta;
        self.meta.model.grad_checkpoint = self.cfg.model.grad_checkpoint;
        self.meta.default_solver = self.cfg.sample.solver;
        self.meta.default_denoise_steps = self.cfg.sample.num_steps;
        // Pre-BPTT-Self-Forcing checkpoints omit `"bptt_self_forcing"` and were trained purely
        // teacher-forced; default missing markers to `false` so resume stays bit-exact.
        self.bptt_self_forcing =
            resumed.resumed.train_config.get("bptt_self_forcing").and_then(|v| v.as_bool()).unwrap_or(false);
        self.rng = resumed.resumed.rng;
        self.start_epoch = resumed.resumed.epoch as u32;
        self.best = resumed.resumed.best;
        self.best_from_val = resumed.best_from_val.unwrap_or_else(|| match self.best.fitness {
            Some(v) if v > 0.0 => true,
            Some(v) if v < 0.0 => false,
            _ => self.val_ds.is_some() && self.cfg.eval_every > 0,
        });

        // If resuming into a different save directory, carry over the matching `best.folo` artifact
        // when present so the new directory is not left without a best checkpoint if later epochs do
        // not surpass the restored best metric.
        if let Some(ref save_dir) = self.cfg.save_dir {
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

        self.model.train();
        Ok(())
    }

    /// Save a resumable `.folo` world checkpoint at `epoch` completed epochs.
    pub fn save_checkpoint(&self, path: impl AsRef<Path>, epoch: u64) -> Result<()> {
        let mut train_json = serde_json::to_value(&self.cfg)
            .map_err(|e| WorldError::Invalid(format!("serialising train config: {e}")))?;
        if let Some(obj) = train_json.as_object_mut() {
            obj.insert("bptt_self_forcing".into(), serde_json::Value::from(self.bptt_self_forcing));
            if let Some(ref vae) = self.vae {
                let fp = vae_fingerprint(vae)?;
                obj.insert("vae_fingerprint".into(), serde_json::Value::from(fp));
            }
        }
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
}
