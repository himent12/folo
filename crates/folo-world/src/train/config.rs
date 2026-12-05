//! Configuration and validation for [`super::WorldTrainer`].

use std::path::PathBuf;

use folo_core::Device;
use folo_nn::optim::{AdamW, MuSgd, Optimizer, StandardGroups};
use folo_nn::{DecayKind, EmaPowerConfig, LrSchedule, WsdTail};
use serde::{Deserialize, Serialize};

use crate::config::WorldModelConfig;
use crate::error::{Result, WorldError};
use crate::flow::FlowObjectiveConfig;
use crate::model::FlowWorldModel;
use crate::sampler::SampleConfig;

/// Optimizer supported by [`super::WorldTrainer`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum WorldOptimizerChoice {
    /// Decoupled AdamW (`betas = (0.9, 0.999)`).
    #[default]
    AdamW,
    /// Hybrid Muon + SGD (`MuSgd`).
    MuSgd,
}

/// Training hyperparameters for [`super::WorldTrainer`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct WorldTrainConfig {
    /// World model architecture configuration.
    pub model: WorldModelConfig,
    /// Rectified Flow objective settings (logit-normal time, context noise, CFG dropout, auxiliary weights).
    pub flow: FlowObjectiveConfig,
    /// Default ODE sampling config used for validation rollouts and saved in `.folo` metadata.
    pub sample: SampleConfig,
    /// Optimizer choice (`AdamW` or `MuSgd`).
    pub optimizer: WorldOptimizerChoice,
    /// Total training epochs (`>= 1`).
    pub epochs: u32,
    /// Minibatch size (`>= 1`).
    pub batch_size: usize,
    /// Peak learning rate.
    pub lr0: f64,
    /// Final LR fraction (`lr_end / lr0` in `(0, 1]`).
    pub lrf: f64,
    /// Weight decay applied to the `decay` parameter group (`bn` and `bias` always have 0 weight decay).
    pub weight_decay: f64,
    /// Linear warmup steps (clamped automatically to `total_iters`).
    pub warmup_iters: u64,
    /// Fraction of post-warmup WSD schedule spent decaying (`(0, 1]`).
    pub wsd_decay_fraction: f64,
    /// Decay tail shape for the WSD schedule.
    pub wsd_tail: WsdTail,
    /// Global gradient norm clipping threshold (`0.0` disables clipping).
    pub grad_clip: f32,
    /// Gradient accumulation micro-batches per optimizer step (`>= 1`).
    pub grad_accum_steps: usize,
    /// Number of consecutive rollout steps unrolled per training batch for truncated BPTT through
    /// recurrent spatial memory (`>= 1`, default `1`). When `bptt_steps > 1`, [`folo_data::world::SequenceLoader`]
    /// loads `rollout_len = bptt_steps` consecutive targets and averages the flow loss across all steps.
    #[serde(default = "default_bptt_steps")]
    pub bptt_steps: usize,
    /// Maintain a `PC-PEMA` shadow copy of the model for evaluation and best-weights export.
    pub use_ema: bool,
    /// `PC-PEMA` power-law EMA configuration (`t_0 = 0.0` for from-scratch training).
    pub ema_power: EmaPowerConfig,
    /// Enable automatic mixed precision (`f16` autocast + [`folo_nn::amp::GradScaler`]).
    pub amp: bool,
    /// Master deterministic RNG seed.
    pub seed: u64,
    /// Target device (`Device::Cpu` or `Device::Gpu(ordinal)`).
    #[serde(skip)]
    pub device: Device,
    /// Run validation every `eval_every` epochs (`0` disables in-loop validation).
    pub eval_every: u32,
    /// Maximum validation episodes evaluated per validation pass.
    pub eval_episodes: usize,
    /// Autoregressive rollout horizon during validation.
    pub eval_horizon: usize,
    /// Worker threads for [`folo_data::world::SequenceLoader`] (`0` runs inline deterministically).
    pub loader_workers: usize,
    /// Repeat factor (`1..=64`, default `4`, legacy serde default `1`) applied to terminal (`done == 1`)
    /// training transitions when `model.predict_reward_done && train_ds.has_dones()`.
    #[serde(default = "default_legacy_terminal_oversample")]
    pub terminal_oversample: usize,
    /// Probability in `[0.0, 1.0]` (default `0.2`, legacy serde default `0.0`) of replacing the most
    /// recent context frame with a `no_grad` 1-step `t = 0` model prediction after warmup (Self-Forcing).
    /// Active only for single-step training (`bptt_steps == 1`; inactive during multi-step BPTT). When
    /// `bptt_steps == 1` and `model.memory_channels > 0`, both the generated predecessor and supervised
    /// transition start from zero recurrent state.
    #[serde(default = "default_legacy_self_forcing_prob")]
    pub self_forcing_prob: f32,
    /// Optional run directory for writing `weights/last.folo` and `weights/best.folo`.
    pub save_dir: Option<PathBuf>,
}

fn default_bptt_steps() -> usize {
    1
}

fn default_legacy_terminal_oversample() -> usize {
    1
}

fn default_legacy_self_forcing_prob() -> f32 {
    0.0
}
impl Default for WorldTrainConfig {
    fn default() -> Self {
        Self {
            model: WorldModelConfig::default(),
            flow: FlowObjectiveConfig::default(),
            sample: SampleConfig::default(),
            optimizer: WorldOptimizerChoice::AdamW,
            epochs: 50,
            batch_size: 16,
            lr0: 3e-4,
            lrf: 0.05,
            weight_decay: 1e-2,
            warmup_iters: 100,
            wsd_decay_fraction: 0.2,
            wsd_tail: WsdTail::Cosine,
            grad_clip: 1.0,
            grad_accum_steps: 1,
            bptt_steps: 1,
            use_ema: true,
            ema_power: EmaPowerConfig::new(0.0),
            amp: false,
            seed: 0,
            device: Device::Cpu,
            eval_every: 5,
            eval_episodes: 2,
            eval_horizon: 4,
            loader_workers: 0,
            terminal_oversample: 4,
            self_forcing_prob: 0.2,
            save_dir: None,
        }
    }
}

impl WorldTrainConfig {
    /// Validate every training, model, objective, and sampling hyperparameter.
    pub fn validate(&self) -> Result<()> {
        self.model.validate()?;
        self.flow.validate()?;
        self.sample.validate()?;
        if self.epochs == 0 {
            return Err(WorldError::Invalid("epochs must be >= 1".into()));
        }
        if self.batch_size == 0 {
            return Err(WorldError::Invalid("batch_size must be >= 1".into()));
        }
        if !self.lr0.is_finite() || self.lr0 <= 0.0 {
            return Err(WorldError::Invalid(format!("lr0 must be finite and > 0, got {}", self.lr0)));
        }
        if !self.lrf.is_finite() || self.lrf <= 0.0 || self.lrf > 1.0 {
            return Err(WorldError::Invalid(format!("lrf must be finite and in (0, 1], got {}", self.lrf)));
        }
        if !self.weight_decay.is_finite() || self.weight_decay < 0.0 {
            return Err(WorldError::Invalid(format!(
                "weight_decay must be finite and >= 0, got {}",
                self.weight_decay
            )));
        }
        if !self.wsd_decay_fraction.is_finite()
            || self.wsd_decay_fraction <= 0.0
            || self.wsd_decay_fraction > 1.0
        {
            return Err(WorldError::Invalid(format!(
                "wsd_decay_fraction must be in (0, 1], got {}",
                self.wsd_decay_fraction
            )));
        }
        if !self.grad_clip.is_finite() || self.grad_clip < 0.0 {
            return Err(WorldError::Invalid(format!(
                "grad_clip must be finite and >= 0, got {}",
                self.grad_clip
            )));
        }
        if self.grad_accum_steps == 0 {
            return Err(WorldError::Invalid("grad_accum_steps must be >= 1".into()));
        }
        if self.bptt_steps == 0 {
            return Err(WorldError::Invalid("bptt_steps must be >= 1".into()));
        }
        if self.use_ema {
            self.ema_power.validate()?;
        }
        if self.eval_every > 0 && (self.eval_episodes == 0 || self.eval_horizon == 0) {
            return Err(WorldError::Invalid(
                "eval_episodes and eval_horizon must be >= 1 when eval_every > 0".into(),
            ));
        }
        const MAX_TERMINAL_OVERSAMPLE: usize = 64;
        if self.terminal_oversample == 0 || self.terminal_oversample > MAX_TERMINAL_OVERSAMPLE {
            return Err(WorldError::Invalid(format!(
                "terminal_oversample must be in 1..={MAX_TERMINAL_OVERSAMPLE}, got {}",
                self.terminal_oversample
            )));
        }
        if !self.self_forcing_prob.is_finite() || !(0.0..=1.0).contains(&self.self_forcing_prob) {
            return Err(WorldError::Invalid(format!(
                "self_forcing_prob must be finite and in [0.0, 1.0], got {}",
                self.self_forcing_prob
            )));
        }
        Ok(())
    }

    /// Build the WSD [`LrSchedule`] with `warmup_bias_lr = 0.0` for `steps_per_epoch` optimizer steps/epoch.
    pub fn build_schedule(&self, steps_per_epoch: u64) -> Result<LrSchedule> {
        let total = (self.epochs as u64).saturating_mul(steps_per_epoch.max(1));
        let warmup = self.warmup_iters.min(total);
        let sched = LrSchedule::with_warmup_iters(
            DecayKind::Wsd,
            self.epochs as u64,
            steps_per_epoch.max(1),
            self.lrf,
            warmup,
            0.0,
            0.9,
        )?
        .with_wsd(self.wsd_decay_fraction, self.wsd_tail)?;
        Ok(sched)
    }

    /// Build the configured optimizer over [`StandardGroups::from_module`].
    pub fn build_optimizer(&self, model: &FlowWorldModel) -> Result<Box<dyn Optimizer>> {
        let groups = StandardGroups::from_module(model).into_groups(self.lr0, 0.9, self.weight_decay);
        let opt: Box<dyn Optimizer> = match self.optimizer {
            WorldOptimizerChoice::AdamW => Box::new(AdamW::new(groups)?),
            WorldOptimizerChoice::MuSgd => Box::new(MuSgd::new(groups)?),
        };
        Ok(opt)
    }
}
