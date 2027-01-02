//! Configuration and validation for [`super::WorldVae`] and [`super::WorldVaeTrainer`].

#[cfg(not(target_arch = "wasm32"))]
use std::path::PathBuf;

#[cfg(not(target_arch = "wasm32"))]
use folo_core::Device;
#[cfg(not(target_arch = "wasm32"))]
use folo_nn::{EmaPowerConfig, WsdTail};
use serde::{Deserialize, Serialize};

#[cfg(not(target_arch = "wasm32"))]
use super::augment::VaeAugmentConfig;
#[cfg(not(target_arch = "wasm32"))]
use super::loss::VaeLossConfig;
use crate::error::{Result, check_range_usize};
#[cfg(not(target_arch = "wasm32"))]
use crate::error::{check_divisible_hw, check_pos_usize};

/// Spatial 2× upsampling operator used by each decoder stage in [`super::WorldVae`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VaeUpsample {
    /// 2× nearest-neighbour upsampling followed by a residual block (default; byte-compatible with
    /// existing `spec = 1` `.folo` VAE files).
    #[default]
    Nearest,
    /// Learned sub-pixel convolution (`Conv3x3(in_ch -> 4 * out_ch)` followed by `pixel_shuffle(2)`)
    /// and a residual block (`out_ch -> out_ch`) for sharper fine edges without staircasing.
    PixelShuffle,
}

impl VaeUpsample {
    /// Returns `true` when `self` is the legacy default [`VaeUpsample::Nearest`].
    pub fn is_nearest(&self) -> bool {
        matches!(self, Self::Nearest)
    }
}

folo_data::data_structs! {
    /// Serialisable architecture configuration for [`super::WorldVae`].
    #[serde(default)]
    @default WorldVaeConfig {
        pub latent_channels: usize = 8 => "Number of latent channels `C_z >= 1` (default `8`).",
        pub downsample: usize = 8 => "Spatial downsampling factor (`4` or `8`; default `8` maps `256×256×3 → 32×32×8`).",
        pub base_channels: usize = 32 => "Base convolutional channel width at full resolution (default `32`).",
        pub latent_scale: f32 = 1.0 => "Positive scale factor multiplying encoded `mu` so latents have unit std `~1.0` (default `1.0`).",
        pub groups: usize = 8 => "Number of groups in every `GroupNorm` layer (default `8`; must divide `base_channels`).",
        @def #[serde(skip_serializing_if = "VaeUpsample::is_nearest")] pub upsample: VaeUpsample = VaeUpsample::Nearest => "Decoder 2× spatial upsampling operator (omitted during serialisation when `Nearest`).",
    }
}

impl WorldVaeConfig {
    /// Construct a [`WorldVaeConfig`] with the given `latent_channels` and spatial `downsample` (`4` or `8`).
    pub fn new(latent_channels: usize, downsample: usize) -> Self {
        Self { latent_channels, downsample, ..Self::default() }
    }

    /// Canonical informational `folo.arch` label (e.g. `"folo-world-vae-d8c8"`).
    pub fn arch_name(&self) -> String {
        format!("folo-world-vae-d{}c{}", self.downsample, self.latent_channels)
    }

    /// Channel progression from full-resolution stem to latent bottleneck.
    ///
    /// - `downsample == 4`: `[base, 2 * base, 4 * base]` (2 stride-2 stages).
    /// - `downsample == 8`: `[base, 2 * base, 4 * base, 4 * base]` (3 stride-2 stages).
    pub fn stage_channels(&self) -> Vec<usize> {
        let Some(c2) = self.base_channels.checked_mul(2) else {
            return Vec::new();
        };
        let Some(c4) = self.base_channels.checked_mul(4) else {
            return Vec::new();
        };
        match self.downsample {
            4 => vec![self.base_channels, c2, c4],
            8 => vec![self.base_channels, c2, c4, c4],
            _ => Vec::new(),
        }
    }

    /// True if `self` and `other` define identical network tensor shapes (ignoring `latent_scale`,
    /// which is a scalar runtime rescaling).
    pub fn same_architecture(&self, other: &Self) -> bool {
        self.latent_channels == other.latent_channels
            && self.downsample == other.downsample
            && self.base_channels == other.base_channels
            && self.groups == other.groups
            && self.upsample == other.upsample
    }

    /// Validate every configuration invariant (including bounded, overflow-safe channel arithmetic
    /// and invertible `latent_scale`).
    pub fn validate(&self) -> Result<()> {
        const MAX_LATENT_CHANNELS: usize = 512;
        const MAX_BASE_CHANNELS: usize = 1024;
        check_range_usize(self.latent_channels, 1, MAX_LATENT_CHANNELS, "WorldVaeConfig::latent_channels")?;
        invalid_if!(
            self.latent_channels.checked_mul(2).is_none(),
            "WorldVaeConfig::latent_channels overflows posterior width"
        );
        invalid_if!(
            !matches!(self.downsample, 4 | 8),
            "WorldVaeConfig::downsample must be 4 or 8, got {}",
            self.downsample
        );
        check_range_usize(self.base_channels, 1, MAX_BASE_CHANNELS, "WorldVaeConfig::base_channels")?;
        invalid_if!(
            self.base_channels.checked_mul(4).is_none()
                || (self.upsample == VaeUpsample::PixelShuffle
                    && self.base_channels.checked_mul(16).is_none()),
            "WorldVaeConfig::base_channels overflows bottleneck width"
        );
        invalid_if!(
            self.groups == 0 || !self.base_channels.is_multiple_of(self.groups),
            "WorldVaeConfig::base_channels ({}) must be a positive multiple of groups ({})",
            self.base_channels,
            self.groups
        );
        validate_latent_scale(self.latent_scale, "WorldVaeConfig::latent_scale")
    }
}

impl_with_setters!(WorldVaeConfig {
    with_base_channels(base_channels: usize) => base_channels: "Set the base convolutional channel width.",
    with_latent_scale(latent_scale: f32) => latent_scale: "Set the latent normalization scale factor (`> 0.0`).",
    with_groups(groups: usize) => groups: "Set the [`folo_nn::GroupNorm`] group count (must divide `base_channels`).",
    with_upsample(upsample: VaeUpsample) => upsample: "Set the decoder 2× spatial upsampling strategy ([`VaeUpsample::Nearest`] or [`VaeUpsample::PixelShuffle`]).",
});

pub(super) fn validate_latent_scale(scale: f32, label: &str) -> Result<()> {
    invalid_if!(
        !scale.is_finite() || scale <= 0.0 || !(1.0f32 / scale).is_finite(),
        "{label} must be finite, > 0.0, and invertible, got {scale}"
    );
    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
fn default_legacy_kl_warmup_epochs() -> u32 {
    0
}

#[cfg(not(target_arch = "wasm32"))]
folo_data::data_structs! {
    /// Training hyperparameters for [`super::WorldVaeTrainer`].
    #[serde(default)]
    @default WorldVaeTrainConfig {
        pub vae: WorldVaeConfig => "VAE architecture configuration.",
        @def("VaeLossConfig::legacy_default") pub loss: VaeLossConfig => "Composite reconstruction + gradient + SSIM + Laplacian + KL objective weights.",
        @def pub augment: VaeAugmentConfig => "Deterministic per-step training-batch augmentation (strictly training-only).",
        pub image_size: [u32; 2] = [64, 64] => "Target frame `[width, height]` in pixels (divisible by `vae.downsample`).",
        pub epochs: u32 = 20 => "Total training epochs (`>= 1`).",
        pub batch_size: usize = 16 => "Minibatch size (`>= 1`).",
        pub lr0: f64 = 3e-4 => "Peak AdamW learning rate.",
        pub lrf: f64 = 0.05 => "Final LR fraction (`lr_end / lr0` in `(0, 1]`).",
        pub weight_decay: f64 = 1e-2 => "Weight decay on the `decay` parameter group (`GroupNorm` and biases always get `0.0`).",
        pub warmup_iters: u64 = 50 => "Linear warmup steps (clamped automatically to total steps).",
        pub wsd_decay_fraction: f64 = 0.2 => "Fraction of post-warmup WSD schedule spent decaying (`(0, 1]`).",
        pub wsd_tail: WsdTail = WsdTail::Cosine => "WSD decay tail shape.",
        pub grad_clip: f32 = 1.0 => "Global gradient norm clipping threshold (`0.0` disables clipping).",
        pub use_ema: bool = true => "Maintain a `PC-PEMA` shadow copy of the VAE for evaluation and best-weight export.",
        pub ema_power: EmaPowerConfig = EmaPowerConfig::new(0.0) => "`PC-PEMA` power-law EMA configuration (`t_0 = 0.0` for from-scratch training).",
        pub amp: bool => "Enable automatic mixed precision (`f16` autocast + `GradScaler`).",
        @def("default_legacy_kl_warmup_epochs") pub kl_warmup_epochs: u32 = 2 => "Linear KL warmup duration in epochs (`0` disables warmup; clamped automatically to `epochs`).",
        pub seed: u64 => "Master deterministic RNG seed.",
        #[serde(skip)] pub device: Device = Device::Cpu => "Target device (`Device::Cpu` or `Device::Gpu(ordinal)`).",
        pub eval_every: u32 = 1 => "Evaluate validation reconstruction PSNR every `eval_every` epochs (`0` disables validation).",
        pub eval_max_batches: usize = 16 => "Maximum validation batches per evaluation pass (`0` = all validation batches).",
        pub calibrate_latent_scale: bool = true => "Calibrate `latent_scale = 1.0 / std(mu)` over training frames before finalizing weights.",
        pub calibrate_max_batches: usize = 16 => "Maximum training batches sampled during `latent_scale` calibration (`0` = all).",
        pub cache_ram: bool => "Cache decoded & resized training episodes in RAM (`WorldRamCache`) to avoid repeated disk decoding.",
        pub save_dir: Option<PathBuf> => "Optional run directory for saving `weights/vae_last.folo` and `weights/vae_best.folo`.",
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl WorldVaeTrainConfig {
    /// Compute the linearly warmed-up KL weight for 0-based `epoch`.
    ///
    /// When `kl_warmup_epochs == 0` or `loss.kl_weight <= 0.0`, returns `loss.kl_weight` unchanged.
    /// Otherwise clamps `kl_warmup_epochs` to `epochs.max(1)` and scales `loss.kl_weight` by
    /// `min(1.0, (epoch + 1) / eff_warmup)`.
    pub fn effective_kl_weight(&self, epoch: u32) -> f32 {
        if !self.loss.kl_weight.is_finite() || self.kl_warmup_epochs == 0 || self.loss.kl_weight <= 0.0 {
            return self.loss.kl_weight;
        }
        let eff_warmup = self.kl_warmup_epochs.min(self.epochs.max(1));
        let frac = (((epoch as u64) + 1) as f64 / (eff_warmup as f64)).min(1.0);
        let scaled = ((self.loss.kl_weight as f64) * frac) as f32;
        scaled.clamp(self.loss.kl_weight.min(f32::MIN_POSITIVE), self.loss.kl_weight)
    }

    /// Validate every VAE, loss, resolution, and optimiser hyperparameter.
    pub fn validate(&self) -> Result<()> {
        self.vae.validate()?;
        self.loss.validate()?;
        self.augment.validate()?;
        check_divisible_hw(self.image_size, self.vae.downsample, "WorldVaeTrainConfig::image_size")?;
        check_pos_usize(self.epochs as usize, "WorldVaeTrainConfig::epochs")?;
        check_pos_usize(self.batch_size, "WorldVaeTrainConfig::batch_size")?;
        crate::train::validate_wsd_optim_params(
            self.lr0,
            self.lrf,
            self.weight_decay,
            self.wsd_decay_fraction,
            self.grad_clip,
        )?;
        if self.use_ema {
            self.ema_power.validate()?;
        }
        Ok(())
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl_with_setters!(WorldVaeTrainConfig {
    with_amp(amp: bool) => amp: "Enable or disable automatic mixed precision (`f16` autocast + [`folo_nn::amp::GradScaler`]).",
    with_ema(use_ema: bool) => use_ema: "Enable or disable `PC-PEMA` shadow weights for evaluation and best-weight export.",
    with_kl_warmup_epochs(kl_warmup_epochs: u32) => kl_warmup_epochs: "Set the linear KL warmup duration in epochs (`0` disables warmup).",
    with_augment(augment: VaeAugmentConfig) => augment: "Set the training-batch domain augmentation configuration.",
});
