//! Training configuration, validation, optimizer/schedule builders, and reporting structs for
//! [`super::OmniTrainer`].

use folo_api::OmniTrainMode;
use folo_core::Device;
use folo_data::AugmentConfig;
use folo_data::world::{ActionSpace, FlipActionMap, SequenceAugmentConfig};
use folo_nn::optim::{AdamW, MuSgd, Optimizer, StandardGroups};
use folo_nn::{DecayKind, EmaPowerConfig, LrSchedule, WsdTail};
use folo_world::{SampleConfig, WorldActionConfig, WorldOptimizerChoice};
use serde::{Deserialize, Serialize};

use crate::config::OmniModelConfig;
use crate::error::{
    OmniError, Result, check_ge1, check_nonneg_f32, check_nonneg_f64, check_pos_f32, check_pos_f64,
    check_prob_f32, check_range_usize, check_unit_open_lo_f64,
};
use crate::model::FoloOmniModel;
use crate::objective::{OmniLossValues, OmniObjectiveConfig};

/// Criterion used to select `weights/best.folo` during [`super::OmniTrainer`] validation.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OmniBestMetric {
    /// Select by 1-step world validation PSNR in `Joint`/`WorldSelfSupervised` modes, or
    /// negative `val_det_loss` in `VisionOnly` mode (default, backward-compatible).
    #[default]
    ValPsnr,
    /// Select by lowest validation detection loss (`-val_det_loss`), falling back to negative
    /// training loss when detection validation is unavailable.
    ValDetLoss,
    /// Select by a weighted composite of 1-step world validation PSNR (dB) and validation
    /// `mAP@50` (`[0.0, 1.0]`): `psnr_weight * val_psnr_1step + map50_weight * val_map50`.
    ///
    /// Example: `psnr_weight = 1.0, map50_weight = 20.0` (see [`Self::joint_balanced`]) weights
    /// `+0.05` `mAP@50` equally to `+1.0 dB` 1-step PSNR.
    JointComposite {
        /// Weight multiplying `val_psnr_1step` (dB, `>= 0.0`).
        psnr_weight: f32,
        /// Weight multiplying `val_map50` (`[0.0, 1.0]`, `>= 0.0`).
        map50_weight: f32,
    },
}

impl OmniBestMetric {
    /// Balanced joint checkpoint selection (`psnr_weight = 1.0, map50_weight = 20.0`), valuing
    /// `+0.05` `mAP@50` equally to `+1.0 dB` 1-step rollout PSNR.
    pub const fn joint_balanced() -> Self {
        Self::JointComposite { psnr_weight: 1.0, map50_weight: 20.0 }
    }

    /// Validate that composite weights are finite, non-negative, and not both zero.
    pub fn validate(&self) -> Result<()> {
        if let Self::JointComposite { psnr_weight, map50_weight } = *self {
            check_nonneg_f32("OmniBestMetric::JointComposite", "psnr_weight", psnr_weight)?;
            check_nonneg_f32("OmniBestMetric::JointComposite", "map50_weight", map50_weight)?;
            if psnr_weight + map50_weight <= 0.0 {
                return Err(OmniError::Invalid(
                    "OmniBestMetric::JointComposite: psnr_weight + map50_weight must be > 0.0".into(),
                ));
            }
        }
        Ok(())
    }
}

/// Complete training hyperparameters for [`super::OmniTrainer`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct OmniTrainConfig {
    /// Training mode (`Joint`, `VisionOnly`, or `WorldSelfSupervised`).
    pub mode: OmniTrainMode,
    /// Total training epochs (`>= 1`).
    pub epochs: u32,
    /// Minibatch size (`>= 1`).
    pub batch_size: usize,
    /// Optimizer choice (`AdamW` default, or `MuSgd`).
    pub optimizer: WorldOptimizerChoice,
    /// Peak learning rate (default `3e-4`).
    pub lr0: f64,
    /// Learning-rate multiplier applied to `detect_head.*` parameters during `Joint` training
    /// so the YOLO detection head (initialized with `MAL_CLS_BIAS_PRIOR = -4.595`) converges at
    /// detection-scale LR (`~1e-3`) while the Rectified Flow dynamics U-Net stays at `lr0` (`~3e-4`).
    pub head_lr_scale: f64,
    /// Differential learning-rate multiplier applied to `encoder.*` and `neck.*` parameters
    /// (default `1.0`; e.g. `0.25` when warm-starting from pretrained `folo-vision` weights).
    pub encoder_lr_scale: f64,
    /// Differential learning-rate multiplier applied to `dynamics.*`, `future_adapter.*`, and
    /// `object_prior.*` parameters (default `1.0`).
    pub dynamics_lr_scale: f64,
    /// Number of initial epochs (`0..freeze_encoder_epochs`) during which `encoder.*` and `neck.*`
    /// parameters are frozen (bitwise unchanged, zero optimizer updates) while detection heads,
    /// bridges, and dynamics warm up (`0` disables).
    pub freeze_encoder_epochs: u32,
    /// Weight decay applied to the `decay` parameter group (default `1e-2`).
    pub weight_decay: f64,
    /// Linear warmup duration in epochs (`>= 0.0`, converted to `round(warmup_epochs * steps_per_epoch)`).
    pub warmup_epochs: f32,
    /// Final LR ratio (`lr_end / lr0` in `(0, 1]`, default `0.05`).
    #[serde(alias = "lrf")]
    pub lr_min_ratio: f64,
    /// Fraction of post-warmup WSD schedule spent decaying (`(0, 1]`, default `0.2`).
    pub wsd_decay_fraction: f64,
    /// Decay tail shape for the WSD schedule.
    pub wsd_tail: WsdTail,
    /// Global gradient norm clipping threshold (`0.0` disables clipping).
    pub grad_clip: f32,
    /// Gradient accumulation microbatches per optimizer step (`>= 1`).
    pub grad_accum_steps: usize,
    /// Maintain a `PC-PEMA` shadow copy of the model for evaluation and `weights/best.folo` export.
    pub use_ema: bool,
    /// `PC-PEMA` power-law EMA configuration.
    pub ema_power: EmaPowerConfig,
    /// Enable automatic mixed precision (`F16` autocast + [`folo_nn::amp::GradScaler`]).
    pub amp: bool,
    /// Consecutive rollout steps unrolled per world training microbatch for truncated BPTT through
    /// `SpatialMemoryCell` (`>= 1`, default `1`).
    pub bptt_steps: usize,
    /// Probability in `[0.0, 1.0]` of Self-Forcing context substitution after warmup.
    pub self_forcing_prob: f32,
    /// Number of consecutive detached 1-step `t = 0` Self-Forcing rollouts chained when `bptt_steps == 1`.
    pub self_forcing_steps: usize,
    /// Linear ramp duration in epochs over which effective Self-Forcing probability ramps from `0.0`
    /// at warmup end to `self_forcing_prob` (`0` switches immediately).
    pub self_forcing_ramp_epochs: u32,
    /// Diffusion Forcing independent per-context-frame Gaussian noise std (`0.0` disables).
    pub context_noise_std: f32,
    /// Repeat factor (`1..=64`, default `4`) applied to terminal (`done == 1`) transitions.
    pub terminal_oversample: usize,
    /// Maximum repeat factor (`1..=16`, default `1` = disabled) applied to training windows
    /// containing minority-class entity boxes when box sidecars are present (`Joint` mode).
    pub rare_class_oversample: usize,
    /// Interleave 1 auxiliary static-image vision batch every `aux_vision_every` world optimizer
    /// steps when an auxiliary dataset is attached via
    /// [`super::OmniTrainer::with_aux_vision_dataset`] (`0` disables).
    pub aux_vision_every: usize,
    /// Loss weight multiplying the auxiliary vision detection loss during interleaved co-training
    /// (default `1.0`).
    pub aux_vision_weight: f32,
    /// Enable deterministic, resumable EMA running-scale balancing between flow and detection
    /// losses in `Joint` mode (clamped multiplier in `[0.5, 2.5]` applied to `det_loss_weight`;
    /// default `false` for backward compatibility).
    pub adaptive_task_balance: bool,
    /// Criterion used to select `weights/best.folo` during validation (default [`OmniBestMetric::ValPsnr`]).
    pub best_metric: OmniBestMetric,
    /// Cache decoded & resized world episodes in RAM (`WorldRamCache` / `CacheMode::Ram`).
    pub cache_ram: bool,
    /// Temporally consistent sequence augmentation for `Joint` / `WorldSelfSupervised` training.
    pub augment: SequenceAugmentConfig,
    /// Image augmentation for `VisionOnly` training (`None` disables augmentation).
    pub vision_augment: Option<AugmentConfig>,
    /// Multi-task Vision-World objective settings.
    pub objective: OmniObjectiveConfig,
    /// Default ODE sampling config used for validation rollouts and saved in `.folo` metadata.
    pub sample: SampleConfig,
    /// Run validation every `val_every` epochs (`0` disables in-loop validation).
    pub val_every: u32,
    /// Maximum validation episodes evaluated per world validation pass.
    pub val_episodes: usize,
    /// Autoregressive rollout horizon during world validation.
    pub val_horizon: usize,
    /// Worker threads for `SequenceLoader` / `DataLoader` (`0` runs inline deterministically).
    pub loader_workers: usize,
    /// Master deterministic RNG seed.
    pub seed: u64,
    /// Target compute device (`Device::Cpu` or `Device::Gpu(ordinal)`).
    #[serde(skip)]
    pub device: Device,
}

impl Default for OmniTrainConfig {
    fn default() -> Self {
        Self {
            mode: OmniTrainMode::Joint,
            epochs: 50,
            batch_size: 16,
            optimizer: WorldOptimizerChoice::AdamW,
            lr0: 3e-4,
            head_lr_scale: 1.0,
            encoder_lr_scale: 1.0,
            dynamics_lr_scale: 1.0,
            freeze_encoder_epochs: 0,
            weight_decay: 1e-2,
            warmup_epochs: 3.0,
            lr_min_ratio: 0.05,
            wsd_decay_fraction: 0.2,
            wsd_tail: WsdTail::Cosine,
            grad_clip: 5.0,
            grad_accum_steps: 1,
            use_ema: true,
            ema_power: EmaPowerConfig::new(0.0),
            amp: false,
            bptt_steps: 1,
            self_forcing_prob: 0.2,
            self_forcing_steps: 1,
            self_forcing_ramp_epochs: 0,
            context_noise_std: 0.0,
            terminal_oversample: 4,
            rare_class_oversample: 1,
            aux_vision_every: 0,
            aux_vision_weight: 1.0,
            adaptive_task_balance: false,
            best_metric: OmniBestMetric::default(),
            cache_ram: false,
            augment: SequenceAugmentConfig::default(),
            vision_augment: None,
            objective: OmniObjectiveConfig::default(),
            sample: SampleConfig::default(),
            val_every: 5,
            val_episodes: 2,
            val_horizon: 4,
            loader_workers: 0,
            seed: 0,
            device: Device::Cpu,
        }
    }
}

impl OmniTrainConfig {
    /// Validate every training, objective, optimizer, augmentation, and model-compatibility invariant.
    pub fn validate(&self, model_cfg: &OmniModelConfig) -> Result<()> {
        const C: &str = "OmniTrainConfig";
        model_cfg.validate()?;
        self.objective.validate()?;
        self.sample.validate()?;
        self.best_metric.validate()?;
        if matches!(self.mode, OmniTrainMode::Unknown) {
            return Err(OmniError::Invalid(format!("{C}: unsupported OmniTrainMode::Unknown")));
        }
        for (name, v) in [
            ("epochs", self.epochs as usize),
            ("batch_size", self.batch_size),
            ("grad_accum_steps", self.grad_accum_steps),
            ("bptt_steps", self.bptt_steps),
        ] {
            check_ge1(C, name, v)?;
        }
        for (name, v) in [
            ("lr0", self.lr0),
            ("head_lr_scale", self.head_lr_scale),
            ("encoder_lr_scale", self.encoder_lr_scale),
            ("dynamics_lr_scale", self.dynamics_lr_scale),
        ] {
            check_pos_f64(C, name, v)?;
        }
        check_pos_f32(C, "aux_vision_weight", self.aux_vision_weight)?;
        check_unit_open_lo_f64(C, "lr_min_ratio", self.lr_min_ratio)?;
        check_unit_open_lo_f64(C, "wsd_decay_fraction", self.wsd_decay_fraction)?;
        check_nonneg_f64(C, "weight_decay", self.weight_decay)?;
        for (name, v) in [
            ("warmup_epochs", self.warmup_epochs),
            ("grad_clip", self.grad_clip),
            ("context_noise_std", self.context_noise_std),
        ] {
            check_nonneg_f32(C, name, v)?;
        }
        if self.use_ema {
            self.ema_power.validate()?;
        } else if self.mode != OmniTrainMode::VisionOnly
            && !model_cfg.latent_space
            && self.objective.perceptual_loss_weight > 0.0
        {
            return Err(OmniError::Invalid(format!(
                "{C}: perceptual_loss_weight > 0 requires use_ema = true so perceptual gradients flow through the frozen EMA teacher encoder rather than differentiating model.encoder as the perceptual judge"
            )));
        }
        if self.val_every > 0
            && self.mode != OmniTrainMode::VisionOnly
            && (self.val_episodes == 0 || self.val_horizon == 0)
        {
            return Err(OmniError::Invalid(format!(
                "{C}: val_episodes and val_horizon must be >= 1 when val_every > 0"
            )));
        }
        check_range_usize(C, "terminal_oversample", self.terminal_oversample, 1, 64)?;
        check_range_usize(C, "rare_class_oversample", self.rare_class_oversample, 1, 16)?;
        check_prob_f32(C, "self_forcing_prob", self.self_forcing_prob)?;
        check_range_usize(C, "self_forcing_steps", self.self_forcing_steps, 1, model_cfg.context_len)?;
        if self.mode != OmniTrainMode::VisionOnly {
            validate_augment_for_action(&self.augment, &model_cfg.action)?;
        }
        Ok(())
    }

    /// Compute the discrete linear warmup step count for `steps_per_epoch`.
    pub fn warmup_iters(&self, steps_per_epoch: u64) -> u64 {
        let total = (self.epochs as u64).saturating_mul(steps_per_epoch.max(1));
        let raw = ((self.warmup_epochs as f64) * (steps_per_epoch.max(1) as f64)).round() as u64;
        raw.min(total)
    }

    /// Build the WSD [`LrSchedule`] for `steps_per_epoch` optimizer steps per epoch.
    pub fn build_schedule(&self, steps_per_epoch: u64) -> Result<LrSchedule> {
        let warmup = self.warmup_iters(steps_per_epoch);
        let sched = LrSchedule::with_warmup_iters(
            DecayKind::Wsd,
            self.epochs as u64,
            steps_per_epoch.max(1),
            self.lr_min_ratio,
            warmup,
            0.0,
            0.9,
        )?
        .with_wsd(self.wsd_decay_fraction, self.wsd_tail)?;
        Ok(sched)
    }

    /// Build the configured optimizer (`AdamW` or `MuSgd`) over [`StandardGroups::from_module`],
    /// moving `[1, C, 1, 1]` `predictive_gate.*.gamma` scale parameters into the no-decay `bn` group
    /// so neither `AdamW` nor `MuSgd` applies weight decay or Muon orthogonalization to them.
    pub fn build_optimizer(&self, model: &FoloOmniModel) -> Result<Box<dyn Optimizer>> {
        let mut std_groups = StandardGroups::from_module(model);
        let (gate_gammas, decay): (Vec<_>, Vec<_>) = std_groups
            .decay
            .into_iter()
            .partition(|(name, _)| name.contains("predictive_gate.") && name.ends_with(".gamma"));
        std_groups.decay = decay;
        std_groups.bn.extend(gate_gammas);

        let use_head_scale = self.mode == OmniTrainMode::Joint && (self.head_lr_scale - 1.0).abs() > 1e-9;
        let use_encoder_scale = (self.encoder_lr_scale - 1.0).abs() > 1e-9;
        let use_dynamics_scale = (self.dynamics_lr_scale - 1.0).abs() > 1e-9;

        let groups = if use_head_scale || use_encoder_scale || use_dynamics_scale {
            let mut extra_groups: Vec<folo_nn::optim::ParamGroup> = Vec::new();
            let mut push_split =
                |suffix: &str, lr_scale: f64, pred: fn(&str) -> bool, sg: &mut StandardGroups| {
                    let scaled_lr = self.lr0 * lr_scale;
                    let (s_decay, rem_decay): (Vec<_>, Vec<_>) =
                        std::mem::take(&mut sg.decay).into_iter().partition(|(n, _)| pred(n));
                    let (s_bn, rem_bn): (Vec<_>, Vec<_>) =
                        std::mem::take(&mut sg.bn).into_iter().partition(|(n, _)| pred(n));
                    let (s_bias, rem_bias): (Vec<_>, Vec<_>) =
                        std::mem::take(&mut sg.bias).into_iter().partition(|(n, _)| pred(n));
                    sg.decay = rem_decay;
                    sg.bn = rem_bn;
                    sg.bias = rem_bias;
                    if !s_decay.is_empty() {
                        extra_groups.push(
                            folo_nn::optim::ParamGroup::new(format!("decay.{suffix}"), s_decay)
                                .lr(scaled_lr)
                                .momentum(0.9)
                                .weight_decay(self.weight_decay),
                        );
                    }
                    if !s_bn.is_empty() {
                        extra_groups.push(
                            folo_nn::optim::ParamGroup::new(format!("bn.{suffix}"), s_bn)
                                .lr(scaled_lr)
                                .momentum(0.9),
                        );
                    }
                    if !s_bias.is_empty() {
                        extra_groups.push(
                            folo_nn::optim::ParamGroup::new(format!("bias.{suffix}"), s_bias)
                                .lr(scaled_lr)
                                .momentum(0.9),
                        );
                    }
                };
            if use_head_scale {
                push_split("head", self.head_lr_scale, |n| n.starts_with("detect_head."), &mut std_groups);
            }
            if use_encoder_scale {
                push_split(
                    "encoder",
                    self.encoder_lr_scale,
                    |n| n.starts_with("encoder.") || n.starts_with("neck."),
                    &mut std_groups,
                );
            }
            if use_dynamics_scale {
                push_split(
                    "dynamics",
                    self.dynamics_lr_scale,
                    |n| {
                        n.starts_with("dynamics.")
                            || n.starts_with("future_adapter.")
                            || n.starts_with("object_prior.")
                    },
                    &mut std_groups,
                );
            }
            let mut g = std_groups.into_groups(self.lr0, 0.9, self.weight_decay);
            g.extend(extra_groups);
            g
        } else {
            std_groups.into_groups(self.lr0, 0.9, self.weight_decay)
        };
        let opt: Box<dyn Optimizer> = match self.optimizer {
            WorldOptimizerChoice::AdamW => Box::new(AdamW::new(groups)?),
            WorldOptimizerChoice::MuSgd => Box::new(MuSgd::new(groups)?),
        };
        Ok(opt)
    }
}

/// Per-epoch training & optional validation report emitted by [`super::OmniTrainer::train_epoch`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OmniEpochReport {
    /// 1-based completed epoch index.
    pub epoch: u32,
    /// Total optimizer steps completed at the end of this epoch.
    pub steps_completed: u64,
    /// Optimizer step windows skipped during this epoch due to non-finite loss or gradient overflow.
    #[serde(default)]
    pub steps_skipped: u64,
    /// Mean training loss breakdown across all samples in this epoch.
    pub train_loss: OmniLossValues,
    /// Optional 1-step world validation PSNR (dB) when world validation ran on this epoch.
    pub val_psnr_1step: Option<f32>,
    /// Optional vision validation mean detection loss when validation ran on this epoch
    /// (`VisionOnly` with `val_ds`, or `Joint` when `val_ds` carries bounding-box annotations).
    pub val_det_loss: Option<f32>,
    /// Optional validation `mAP@0.50` computed over the exact same detection forward pass as
    /// `val_det_loss` (zero extra forwards) when validation boxes exist.
    #[serde(default)]
    pub val_map50: Option<f32>,
    /// Active learning rate at the end of the epoch.
    pub lr: f32,
    /// Wall-clock duration of this epoch in seconds.
    pub duration_s: f64,
    /// True if this epoch achieved a new best fitness metric.
    pub is_best: bool,
}

/// Summary returned when [`super::OmniTrainer::run`] finishes or stops early.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OmniTrainSummary {
    /// Training mode executed.
    pub mode: OmniTrainMode,
    /// Total epochs completed (including prior epochs when resumed).
    pub epochs_completed: u32,
    /// Total optimizer steps completed.
    pub steps_completed: u64,
    /// Total optimizer step windows skipped across this `run` invocation due to non-finite loss or gradient overflow.
    #[serde(default)]
    pub steps_skipped: u64,
    /// Mean training loss breakdown of the final completed epoch.
    pub final_train_loss: OmniLossValues,
    /// Best 1-step validation PSNR observed, if world validation ran.
    pub best_val_psnr: Option<f32>,
    /// Validation detection loss at `best_epoch`, if detection validation ran (`VisionOnly` with
    /// `val_ds`, or `Joint` when `val_ds` carries bounding-box annotations).
    pub best_val_det_loss: Option<f32>,
    /// Validation `mAP@0.50` at `best_epoch`, if detection validation ran.
    #[serde(default)]
    pub best_val_map50: Option<f32>,
    /// 1-based epoch number achieving the best tracked metric.
    pub best_epoch: Option<u32>,
    /// True if training stopped early via the cooperative stop flag.
    pub stopped: bool,
    /// Chronological reports of epochs completed in this `run` invocation.
    pub epoch_reports: Vec<OmniEpochReport>,
}

/// True if `aug` enables any HSV jitter or horizontal flip augmentation.
pub(super) fn is_augment_active(aug: &SequenceAugmentConfig) -> bool {
    aug.hsv.iter().any(|&g| g > 0.0) || aug.flip_lr > 0.0
}

fn validate_augment_for_action(aug: &SequenceAugmentConfig, action: &WorldActionConfig) -> Result<()> {
    for (name, g) in [("hsv[0]", aug.hsv[0]), ("hsv[1]", aug.hsv[1]), ("hsv[2]", aug.hsv[2])] {
        if !g.is_finite() || g < 0.0 {
            return Err(OmniError::Invalid(format!("augment {name} must be finite and >= 0, got {g}")));
        }
    }
    if !aug.flip_lr.is_finite() || !(0.0..=1.0).contains(&aug.flip_lr) {
        return Err(OmniError::Invalid(format!(
            "augment flip_lr must be finite and in [0.0, 1.0], got {}",
            aug.flip_lr
        )));
    }
    if aug.flip_lr > 0.0 && aug.flip_action_map.is_none() {
        return Err(OmniError::Invalid("augment flip_lr > 0 requires an explicit flip_action_map".into()));
    }
    if let Some(map) = &aug.flip_action_map {
        match (action, map) {
            (WorldActionConfig::Discrete { num_actions }, FlipActionMap::Discrete { perm }) => {
                if perm.len() != *num_actions {
                    return Err(OmniError::Invalid(format!(
                        "flip_action_map perm length {} != {} discrete actions",
                        perm.len(),
                        num_actions
                    )));
                }
                for (i, &target) in perm.iter().enumerate() {
                    if (target as usize) >= *num_actions {
                        return Err(OmniError::Invalid(format!(
                            "flip_action_map perm[{i}] = {target} out of range (num_actions={num_actions})"
                        )));
                    }
                }
            }
            (WorldActionConfig::Continuous { dim }, FlipActionMap::ContinuousNegate { dims }) => {
                for &d in dims {
                    if d >= *dim {
                        return Err(OmniError::Invalid(format!(
                            "flip_action_map dim {d} out of range (dim={dim})"
                        )));
                    }
                }
            }
            _ => {
                return Err(OmniError::Invalid(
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
        return Err(OmniError::Invalid(format!(
            "model action config {model_act:?} does not match dataset action space {ds_act:?}"
        )));
    }
    Ok(())
}

pub(super) fn validate_resume_config_compat(saved: &OmniTrainConfig, cur: &OmniTrainConfig) -> Result<()> {
    if saved.mode != cur.mode {
        return Err(OmniError::Invalid(format!(
            "cannot resume: mode {:?} does not match saved checkpoint mode {:?}",
            cur.mode, saved.mode
        )));
    }
    if saved.seed != cur.seed {
        return Err(OmniError::Invalid(format!(
            "cannot resume: seed {} does not match saved checkpoint seed {}",
            cur.seed, saved.seed
        )));
    }
    if saved.batch_size != cur.batch_size
        || saved.grad_accum_steps != cur.grad_accum_steps
        || saved.bptt_steps != cur.bptt_steps
    {
        return Err(OmniError::Invalid(format!(
            "cannot resume: batch_size/grad_accum_steps/bptt_steps ({}/{}/{}) does not match saved ({}/{}/{})",
            cur.batch_size,
            cur.grad_accum_steps,
            cur.bptt_steps,
            saved.batch_size,
            saved.grad_accum_steps,
            saved.bptt_steps
        )));
    }
    if saved.amp != cur.amp {
        return Err(OmniError::Invalid(format!(
            "cannot resume: amp={} does not match saved amp={}",
            cur.amp, saved.amp
        )));
    }
    if saved.optimizer != cur.optimizer
        || saved.lr0 != cur.lr0
        || saved.head_lr_scale != cur.head_lr_scale
        || saved.encoder_lr_scale != cur.encoder_lr_scale
        || saved.dynamics_lr_scale != cur.dynamics_lr_scale
        || saved.freeze_encoder_epochs != cur.freeze_encoder_epochs
        || saved.lr_min_ratio != cur.lr_min_ratio
        || saved.weight_decay != cur.weight_decay
        || saved.warmup_epochs.to_bits() != cur.warmup_epochs.to_bits()
        || saved.wsd_decay_fraction != cur.wsd_decay_fraction
        || saved.wsd_tail != cur.wsd_tail
        || saved.grad_clip.to_bits() != cur.grad_clip.to_bits()
    {
        return Err(OmniError::Invalid(
            "cannot resume: optimizer, LR schedule, differential LR scales, freeze_encoder_epochs, or grad_clip does not match saved checkpoint".into(),
        ));
    }
    if saved.best_metric != cur.best_metric {
        return Err(OmniError::Invalid("cannot resume: best_metric does not match saved checkpoint".into()));
    }
    if saved.aux_vision_every != cur.aux_vision_every
        || saved.aux_vision_weight.to_bits() != cur.aux_vision_weight.to_bits()
    {
        return Err(OmniError::Invalid(
            "cannot resume: aux_vision co-training config does not match saved checkpoint".into(),
        ));
    }
    if saved.adaptive_task_balance != cur.adaptive_task_balance {
        return Err(OmniError::Invalid(format!(
            "cannot resume: adaptive_task_balance={} does not match saved adaptive_task_balance={}",
            cur.adaptive_task_balance, saved.adaptive_task_balance
        )));
    }
    if saved.use_ema != cur.use_ema || (saved.use_ema && saved.ema_power != cur.ema_power) {
        return Err(OmniError::Invalid(
            "cannot resume: EMA configuration does not match saved checkpoint".into(),
        ));
    }
    if saved.objective != cur.objective {
        return Err(OmniError::Invalid(
            "cannot resume: OmniObjectiveConfig does not match saved checkpoint".into(),
        ));
    }
    if saved.augment != cur.augment || saved.vision_augment != cur.vision_augment {
        return Err(OmniError::Invalid(
            "cannot resume: augmentation config does not match saved checkpoint".into(),
        ));
    }
    if saved.terminal_oversample != cur.terminal_oversample
        || saved.rare_class_oversample != cur.rare_class_oversample
        || saved.self_forcing_prob.to_bits() != cur.self_forcing_prob.to_bits()
        || saved.self_forcing_ramp_epochs != cur.self_forcing_ramp_epochs
        || saved.self_forcing_steps != cur.self_forcing_steps
        || saved.context_noise_std.to_bits() != cur.context_noise_std.to_bits()
    {
        return Err(OmniError::Invalid(
            "cannot resume: terminal_oversample, rare_class_oversample, self_forcing, or context_noise_std does not match saved checkpoint"
                .into(),
        ));
    }
    Ok(())
}
