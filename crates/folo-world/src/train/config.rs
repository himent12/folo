//! Configuration and validation for [`super::WorldTrainer`].

use std::path::PathBuf;

use folo_core::Device;
use folo_data::world::{ActionSpace, FlipActionMap, SequenceAugmentConfig};
use folo_nn::optim::{AdamW, MuSgd, Optimizer, StandardGroups};
use folo_nn::{DecayKind, EmaPowerConfig, LrSchedule, WsdTail};
use serde::{Deserialize, Serialize};

use crate::config::{WorldActionConfig, WorldModelConfig};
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
    /// Cache decoded & resized training episodes in RAM (`folo_data::world::WorldRamCache`) during
    /// pixel-space training so repeated epochs avoid PNG/JPEG disk decoding overhead (default `false`;
    /// ignored in latent mode where [`super::LatentEpisodeCache`] pre-encodes all episodes).
    #[serde(default)]
    pub cache_ram: bool,
    /// Temporally consistent per-window training augmentation (HSV jitter + action-mapped horizontal
    /// flip), passed to [`folo_data::world::SequenceLoaderConfig`] during training only (never
    /// validation). Latent-space pre-encoded training supports `flip_lr` with `flip_action_map` but
    /// rejects pixel-only HSV jitter.
    #[serde(default)]
    pub augment: SequenceAugmentConfig,
    /// Repeat factor (`1..=64`, default `4`, legacy serde default `1`) applied to terminal (`done == 1`)
    /// training transitions when `model.predict_reward_done && train_ds.has_dones()`.
    #[serde(default = "default_legacy_terminal_oversample")]
    pub terminal_oversample: usize,
    /// Probability in `[0.0, 1.0]` (default `0.2`, legacy serde default `0.0`) of replacing the
    /// final context frame slot(s) (`[L - self_forcing_steps .. L]` for `bptt_steps == 1`, or slot
    /// `L - 1` for `bptt_steps > 1`) with detached (`no_grad`) 1-step `t = 0` model predictions
    /// after warmup (Self-Forcing; clamped to `[-1, 1]` in pixel space, unclamped when
    /// `model.latent_space == true`).
    ///
    /// - When `bptt_steps == 1`, samples per microbatch using `self_forcing_steps` extra preceding
    ///   context frames (`T = L + self_forcing_steps + 1`); if `model.memory_channels > 0`, both the
    ///   generated predecessors and supervised transition start from zero recurrent state.
    /// - When `bptt_steps > 1`, samples per eligible non-boundary, unpadded batch lane on each unroll step
    ///   `k = 1..bptt_steps`, generating `x1_hat` from step `k - 1`'s context, action, and detached incoming
    ///   recurrent state while preserving differentiable BPTT memory threading `h_0 -> ... -> h_{K-1}`.
    #[serde(default = "default_legacy_self_forcing_prob")]
    pub self_forcing_prob: f32,
    /// Linear ramp duration in epochs (default `0`) over which effective Self-Forcing probability
    /// ramps from `0.0` at `warmup_iters` to `self_forcing_prob` across `self_forcing_ramp_epochs *
    /// steps_per_epoch` optimizer steps (applies to both `bptt_steps == 1` and `bptt_steps > 1`).
    /// `0` switches immediately to `self_forcing_prob` once `step_count >= warmup_iters`.
    #[serde(default)]
    pub self_forcing_ramp_epochs: u32,
    /// Number of consecutive detached (`no_grad`) 1-step `t = 0` self-generated context rollouts
    /// chained during single-step (`bptt_steps == 1`) Self-Forcing (default `1`, valid
    /// `1..=model.context_len`; ignored when `bptt_steps > 1`, where BPTT unrolling already chains
    /// across steps). When `> 1` and `self_forcing_prob > 0.0`, loads `self_forcing_steps` extra
    /// preceding transitions (`T = L + self_forcing_steps + 1`, keeping `rollout_len = 1` so
    /// episode-final terminal transitions remain included) and substitutes the final
    /// `self_forcing_steps` context slots `[L - K .. L]` on eligible non-boundary lanes.
    #[serde(default = "default_self_forcing_steps")]
    pub self_forcing_steps: usize,
    /// Diffusion Forcing independent per-context-frame zero-mean Gaussian noise standard deviation
    /// (`>= 0.0`, default `0.0` disabled). When `> 0.0`, each conditioned context frame `k` in
    /// `0..context_len` receives an independent noise level `u_k ~ U[0, 1)` on device (`eps * u_k *
    /// context_noise_std`), clamped to `[-1, 1]` in pixel space and unclamped in latent space, while
    /// keeping targets (`x1`), reward/done labels, and Self-Forcing ground truth clean.
    #[serde(default)]
    pub context_noise_std: f32,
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

fn default_self_forcing_steps() -> usize {
    1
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
            cache_ram: false,
            augment: SequenceAugmentConfig::default(),
            terminal_oversample: 4,
            self_forcing_prob: 0.2,
            self_forcing_ramp_epochs: 0,
            self_forcing_steps: 1,
            context_noise_std: 0.0,
            save_dir: None,
        }
    }
}

impl WorldTrainConfig {
    /// Set the linear Self-Forcing probability ramp duration in epochs after `warmup_iters`.
    pub fn with_self_forcing_ramp_epochs(mut self, epochs: u32) -> Self {
        self.self_forcing_ramp_epochs = epochs;
        self
    }

    /// Set the number of chained single-step Self-Forcing rollout steps (`1..=model.context_len`).
    pub fn with_self_forcing_steps(mut self, steps: usize) -> Self {
        self.self_forcing_steps = steps;
        self
    }

    /// Set the Diffusion Forcing per-context-frame Gaussian noise standard deviation (`0.0` disables).
    pub fn with_context_noise_std(mut self, std: f32) -> Self {
        self.context_noise_std = std;
        self
    }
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
        if self.self_forcing_steps == 0 || self.self_forcing_steps > self.model.context_len {
            return Err(WorldError::Invalid(format!(
                "self_forcing_steps must be in 1..={} (model.context_len), got {}",
                self.model.context_len, self.self_forcing_steps
            )));
        }
        if !self.context_noise_std.is_finite() || self.context_noise_std < 0.0 {
            return Err(WorldError::Invalid(format!(
                "context_noise_std must be finite and >= 0.0, got {}",
                self.context_noise_std
            )));
        }
        validate_augment_for_action(&self.augment, &self.model.action)?;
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

/// True if `aug` enables any HSV jitter or horizontal flip augmentation.
pub(super) fn is_augment_active(aug: &SequenceAugmentConfig) -> bool {
    aug.hsv.iter().any(|&g| g > 0.0) || aug.flip_lr > 0.0
}

fn validate_augment_for_action(aug: &SequenceAugmentConfig, action: &WorldActionConfig) -> Result<()> {
    for (name, g) in [("hsv[0]", aug.hsv[0]), ("hsv[1]", aug.hsv[1]), ("hsv[2]", aug.hsv[2])] {
        if !g.is_finite() || g < 0.0 {
            return Err(WorldError::Invalid(format!("augment {name} must be finite and >= 0, got {g}")));
        }
    }
    if !aug.flip_lr.is_finite() || !(0.0..=1.0).contains(&aug.flip_lr) {
        return Err(WorldError::Invalid(format!(
            "augment flip_lr must be finite and in [0.0, 1.0], got {}",
            aug.flip_lr
        )));
    }
    if aug.flip_lr > 0.0 && aug.flip_action_map.is_none() {
        return Err(WorldError::Invalid("augment flip_lr > 0 requires an explicit flip_action_map".into()));
    }
    if let Some(map) = &aug.flip_action_map {
        match (action, map) {
            (WorldActionConfig::Discrete { num_actions }, FlipActionMap::Discrete { perm }) => {
                if perm.len() != *num_actions {
                    return Err(WorldError::Invalid(format!(
                        "flip_action_map perm length {} != {} discrete actions",
                        perm.len(),
                        num_actions
                    )));
                }
                for (i, &target) in perm.iter().enumerate() {
                    if (target as usize) >= *num_actions {
                        return Err(WorldError::Invalid(format!(
                            "flip_action_map perm[{i}] = {target} out of range (num_actions={num_actions})"
                        )));
                    }
                }
            }
            (WorldActionConfig::Continuous { dim }, FlipActionMap::ContinuousNegate { dims }) => {
                for &d in dims {
                    if d >= *dim {
                        return Err(WorldError::Invalid(format!(
                            "flip_action_map dim {d} out of range (dim={dim})"
                        )));
                    }
                }
            }
            _ => {
                return Err(WorldError::Invalid(
                    "flip_action_map kind does not match model action config".into(),
                ));
            }
        }
    }
    Ok(())
}

pub(super) fn validate_dataset_action_compat(
    model_act: &WorldActionConfig,
    ds_space: &ActionSpace,
) -> Result<()> {
    let ds_act = WorldActionConfig::from_action_space(ds_space)?;
    if model_act != &ds_act {
        return Err(WorldError::Invalid(format!(
            "model action config {model_act:?} does not match dataset action space {ds_act:?}"
        )));
    }
    Ok(())
}

pub(super) fn validate_resume_config_compat(saved: &WorldTrainConfig, cur: &WorldTrainConfig) -> Result<()> {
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
    if saved.batch_size != cur.batch_size
        || saved.grad_accum_steps != cur.grad_accum_steps
        || saved.bptt_steps != cur.bptt_steps
    {
        return Err(WorldError::Invalid(format!(
            "cannot resume: batch_size/grad_accum_steps/bptt_steps ({}/{}/{}) does not match saved checkpoint ({}/{}/{})",
            cur.batch_size,
            cur.grad_accum_steps,
            cur.bptt_steps,
            saved.batch_size,
            saved.grad_accum_steps,
            saved.bptt_steps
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
    if saved.augment != cur.augment {
        return Err(WorldError::Invalid(format!(
            "cannot resume: augment config {:?} does not match saved checkpoint {:?}",
            cur.augment, saved.augment
        )));
    }
    if saved.terminal_oversample != cur.terminal_oversample
        || saved.self_forcing_prob.to_bits() != cur.self_forcing_prob.to_bits()
        || saved.self_forcing_ramp_epochs != cur.self_forcing_ramp_epochs
        || saved.self_forcing_steps != cur.self_forcing_steps
    {
        return Err(WorldError::Invalid(format!(
            "cannot resume: terminal_oversample/self_forcing (prob/ramp/steps) ({}/{}/{}/{}) does not match saved checkpoint ({}/{}/{}/{})",
            cur.terminal_oversample,
            cur.self_forcing_prob,
            cur.self_forcing_ramp_epochs,
            cur.self_forcing_steps,
            saved.terminal_oversample,
            saved.self_forcing_prob,
            saved.self_forcing_ramp_epochs,
            saved.self_forcing_steps
        )));
    }
    if saved.context_noise_std != cur.context_noise_std {
        return Err(WorldError::Invalid(format!(
            "cannot resume: context_noise_std {} does not match saved checkpoint {}",
            cur.context_noise_std, saved.context_noise_std
        )));
    }
    Ok(())
}
