//! Configuration and validation for [`super::WorldTrainer`].

use std::path::PathBuf;

use folo_core::Device;
use folo_data::world::{ActionSpace, FlipActionMap, SequenceAugmentConfig};
use folo_nn::optim::{AdamW, MuSgd, Optimizer, StandardGroups};
use folo_nn::{EmaPowerConfig, LrSchedule, WsdTail};
use serde::{Deserialize, Serialize};

use crate::config::{WorldActionConfig, WorldModelConfig};
use crate::error::{
    Result, WorldError, check_finite_nonneg_f32, check_pos_usize, check_range_usize, check_unit_f32,
};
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

folo_data::data_structs! {
    /// Training hyperparameters for [`super::WorldTrainer`].
    #[serde(default)]
    @default WorldTrainConfig {
        pub model: WorldModelConfig => "World model architecture configuration.",
        pub flow: FlowObjectiveConfig => "Rectified Flow objective settings (logit-normal time, context noise, CFG dropout, auxiliary weights).",
        pub sample: SampleConfig => "Default ODE sampling config used for validation rollouts and saved in `.folo` metadata.",
        pub optimizer: WorldOptimizerChoice = WorldOptimizerChoice::AdamW => "Optimizer choice (`AdamW` or `MuSgd`).",
        pub epochs: u32 = 50 => "Total training epochs (`>= 1`).",
        pub batch_size: usize = 16 => "Minibatch size (`>= 1`).",
        pub lr0: f64 = 3e-4 => "Peak learning rate.",
        pub lrf: f64 = 0.05 => "Final LR fraction (`lr_end / lr0` in `(0, 1]`).",
        pub weight_decay: f64 = 1e-2 => "Weight decay applied to the `decay` parameter group (`bn` and `bias` always have 0 weight decay).",
        pub warmup_iters: u64 = 100 => "Linear warmup steps (clamped automatically to `total_iters`).",
        pub wsd_decay_fraction: f64 = 0.2 => "Fraction of post-warmup WSD schedule spent decaying (`(0, 1]`).",
        pub wsd_tail: WsdTail = WsdTail::Cosine => "Decay tail shape for the WSD schedule.",
        pub grad_clip: f32 = 1.0 => "Global gradient norm clipping threshold (`0.0` disables clipping).",
        pub grad_accum_steps: usize = 1 => "Gradient accumulation micro-batches per optimizer step (`>= 1`).",
        @def("default_one_usize") pub bptt_steps: usize = 1 => "Consecutive rollout steps unrolled per training batch for truncated BPTT through recurrent spatial memory (`>= 1`).",
        pub use_ema: bool = true => "Maintain a `PC-PEMA` shadow copy of the model for evaluation and best-weights export.",
        pub ema_power: EmaPowerConfig = EmaPowerConfig::new(0.0) => "`PC-PEMA` power-law EMA configuration (`t_0 = 0.0` for from-scratch training).",
        pub amp: bool => "Enable automatic mixed precision (`f16` autocast + `GradScaler`).",
        pub seed: u64 => "Master deterministic RNG seed.",
        #[serde(skip)] pub device: Device = Device::Cpu => "Target device (`Device::Cpu` or `Device::Gpu(ordinal)`).",
        pub eval_every: u32 = 5 => "Run validation every `eval_every` epochs (`0` disables in-loop validation).",
        pub eval_episodes: usize = 2 => "Maximum validation episodes evaluated per validation pass.",
        pub eval_horizon: usize = 4 => "Autoregressive rollout horizon during validation.",
        pub loader_workers: usize => "Worker threads for `SequenceLoader` (`0` runs inline deterministically).",
        @def pub cache_ram: bool => "Cache decoded & resized training episodes in RAM (`WorldRamCache`) during pixel-space training.",
        @def pub augment: SequenceAugmentConfig => "Temporally consistent per-window training augmentation (HSV jitter + action-mapped horizontal flip).",
        @def("default_one_usize") pub terminal_oversample: usize = 4 => "Repeat factor (`1..=64`, default `4`, legacy serde default `1`) applied to terminal transitions.",
        @def pub self_forcing_prob: f32 = 0.2 => "Probability in `[0.0, 1.0]` (default `0.2`, legacy serde default `0.0`) of Self-Forcing context substitution after warmup.",
        @def pub self_forcing_ramp_epochs: u32 => "Linear ramp duration in epochs (default `0`) over which effective Self-Forcing probability ramps after `warmup_iters`.",
        @def("default_one_usize") pub self_forcing_steps: usize = 1 => "Consecutive detached 1-step `t = 0` self-generated context rollouts chained during `bptt_steps == 1` Self-Forcing.",
        @def pub context_noise_std: f32 => "Diffusion Forcing independent per-context-frame zero-mean Gaussian noise standard deviation (`0.0` disables).",
        pub save_dir: Option<PathBuf> => "Optional run directory for writing `weights/last.folo` and `weights/best.folo`.",
    }
}

const fn default_one_usize() -> usize {
    1
}

impl WorldTrainConfig {
    /// Validate every training, model, objective, and sampling hyperparameter.
    pub fn validate(&self) -> Result<()> {
        self.model.validate()?;
        self.flow.validate()?;
        self.sample.validate_for_model(&self.model)?;
        check_pos_usize(self.epochs as usize, "epochs")?;
        check_pos_usize(self.batch_size, "batch_size")?;
        super::validate_wsd_optim_params(
            self.lr0,
            self.lrf,
            self.weight_decay,
            self.wsd_decay_fraction,
            self.grad_clip,
        )?;
        check_pos_usize(self.grad_accum_steps, "grad_accum_steps")?;
        check_pos_usize(self.bptt_steps, "bptt_steps")?;
        if self.use_ema {
            self.ema_power.validate()?;
        }
        invalid_if!(
            self.eval_every > 0 && (self.eval_episodes == 0 || self.eval_horizon == 0),
            "eval_episodes and eval_horizon must be >= 1 when eval_every > 0"
        );
        check_range_usize(self.terminal_oversample, 1, 64, "terminal_oversample")?;
        check_unit_f32(self.self_forcing_prob, "self_forcing_prob")?;
        check_range_usize(self.self_forcing_steps, 1, self.model.context_len, "self_forcing_steps")?;
        check_finite_nonneg_f32(self.context_noise_std, "context_noise_std")?;
        validate_augment_for_action(&self.augment, &self.model.action)
    }

    /// Build the WSD [`LrSchedule`] with `warmup_bias_lr = 0.0` for `steps_per_epoch` optimizer steps/epoch.
    pub fn build_schedule(&self, steps_per_epoch: u64) -> Result<LrSchedule> {
        Ok(super::build_wsd_schedule(
            self.epochs,
            steps_per_epoch,
            self.lrf,
            self.warmup_iters,
            self.wsd_decay_fraction,
            self.wsd_tail,
        )?)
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

impl_with_setters!(WorldTrainConfig {
    with_self_forcing_ramp_epochs(epochs: u32) => self_forcing_ramp_epochs: "Set the linear Self-Forcing probability ramp duration in epochs after `warmup_iters`.",
    with_self_forcing_steps(steps: usize) => self_forcing_steps: "Set the number of chained single-step Self-Forcing rollout steps (`1..=model.context_len`).",
    with_context_noise_std(std: f32) => context_noise_std: "Set the Diffusion Forcing per-context-frame Gaussian noise standard deviation (`0.0` disables).",
});

fn validate_augment_for_action(aug: &SequenceAugmentConfig, action: &WorldActionConfig) -> Result<()> {
    aug.validate_params().map_err(|e| WorldError::Invalid(e.to_string()))?;
    if let Some(map) = &aug.flip_action_map {
        match (action, map) {
            (WorldActionConfig::Discrete { num_actions }, FlipActionMap::Discrete { perm }) => {
                invalid_if!(
                    perm.len() != *num_actions,
                    "flip_action_map perm length {} != {} discrete actions",
                    perm.len(),
                    num_actions
                );
                for (i, &target) in perm.iter().enumerate() {
                    invalid_if!(
                        (target as usize) >= *num_actions,
                        "flip_action_map perm[{i}] = {target} out of range (num_actions={num_actions})"
                    );
                }
            }
            (WorldActionConfig::Continuous { dim }, FlipActionMap::ContinuousNegate { dims }) => {
                for &d in dims {
                    invalid_if!(d >= *dim, "flip_action_map dim {d} out of range (dim={dim})");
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
    model_act.check_matches_space(ds_space, |got| {
        format!("model action config {model_act:?} does not match dataset action space {got:?}")
    })
}

pub(super) fn validate_resume_config_compat(s: &WorldTrainConfig, c: &WorldTrainConfig) -> Result<()> {
    let opt_key = |x: &WorldTrainConfig| {
        (
            x.optimizer,
            x.lr0,
            x.lrf,
            x.weight_decay,
            x.warmup_iters,
            x.wsd_decay_fraction,
            x.wsd_tail,
            x.grad_clip,
        )
    };
    let sf_key = |x: &WorldTrainConfig| {
        (
            x.terminal_oversample,
            x.self_forcing_prob.to_bits(),
            x.self_forcing_ramp_epochs,
            x.self_forcing_steps,
        )
    };
    for (ok, field) in [
        (s.model.same_architecture(&c.model), "model config"),
        (s.seed == c.seed, "seed"),
        (
            (s.batch_size, s.grad_accum_steps, s.bptt_steps)
                == (c.batch_size, c.grad_accum_steps, c.bptt_steps),
            "batch_size/grad_accum_steps/bptt_steps",
        ),
        (s.amp == c.amp, "amp"),
        (opt_key(s) == opt_key(c), "optimizer, LR schedule, or grad_clip"),
        (s.use_ema == c.use_ema && (!s.use_ema || s.ema_power == c.ema_power), "EMA configuration"),
        (s.flow == c.flow, "FlowObjectiveConfig"),
        (s.augment == c.augment, "augment config"),
        (sf_key(s) == sf_key(c), "terminal_oversample/self_forcing (prob/ramp/steps)"),
        (s.context_noise_std == c.context_noise_std, "context_noise_std"),
    ] {
        invalid_if!(!ok, "cannot resume: {field} does not match saved checkpoint");
    }
    Ok(())
}
