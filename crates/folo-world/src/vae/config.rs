//! Configuration and validation for [`super::WorldVae`] and [`super::WorldVaeTrainer`].

#[cfg(not(target_arch = "wasm32"))]
use std::path::PathBuf;

#[cfg(not(target_arch = "wasm32"))]
use folo_core::Device;
#[cfg(not(target_arch = "wasm32"))]
use folo_nn::{EmaPowerConfig, WsdTail};
use serde::{Deserialize, Serialize};

#[cfg(not(target_arch = "wasm32"))]
use super::loss::VaeLossConfig;
use crate::error::{Result, WorldError};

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

/// Serialisable architecture configuration for [`super::WorldVae`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct WorldVaeConfig {
    /// Number of latent channels `C_z >= 1` (default `8`).
    pub latent_channels: usize,
    /// Spatial downsampling factor (`4` or `8`; default `8` maps `256×256×3 → 32×32×8`).
    pub downsample: usize,
    /// Base convolutional channel width at full resolution (default `32` for fast real-time decode).
    pub base_channels: usize,
    /// Positive scale factor multiplying encoded `mu` (`z_scaled = mu * latent_scale`) so latent
    /// distributions have unit standard deviation `~1.0` for flow matching (default `1.0`).
    pub latent_scale: f32,
    /// Number of groups in every [`folo_nn::GroupNorm`] layer (default `8`; must divide `base_channels`).
    pub groups: usize,
    /// Decoder 2× spatial upsampling operator (default [`VaeUpsample::Nearest`], omitted during
    /// serialisation when `Nearest` to preserve byte-identical v1 `.folo` headers).
    #[serde(default, skip_serializing_if = "VaeUpsample::is_nearest")]
    pub upsample: VaeUpsample,
}

impl Default for WorldVaeConfig {
    fn default() -> Self {
        Self {
            latent_channels: 8,
            downsample: 8,
            base_channels: 32,
            latent_scale: 1.0,
            groups: 8,
            upsample: VaeUpsample::Nearest,
        }
    }
}

impl WorldVaeConfig {
    /// Construct a [`WorldVaeConfig`] with the given `latent_channels` and spatial `downsample` (`4` or `8`).
    pub fn new(latent_channels: usize, downsample: usize) -> Self {
        Self { latent_channels, downsample, ..Self::default() }
    }

    /// Set the base convolutional channel width.
    pub fn with_base_channels(mut self, base_channels: usize) -> Self {
        self.base_channels = base_channels;
        self
    }

    /// Set the latent normalization scale factor (`> 0.0`).
    pub fn with_latent_scale(mut self, latent_scale: f32) -> Self {
        self.latent_scale = latent_scale;
        self
    }

    /// Set the [`folo_nn::GroupNorm`] group count (must divide `base_channels`).
    pub fn with_groups(mut self, groups: usize) -> Self {
        self.groups = groups;
        self
    }

    /// Set the decoder 2× spatial upsampling strategy ([`VaeUpsample::Nearest`] or
    /// [`VaeUpsample::PixelShuffle`]).
    pub fn with_upsample(mut self, upsample: VaeUpsample) -> Self {
        self.upsample = upsample;
        self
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
        if self.latent_channels == 0 || self.latent_channels > MAX_LATENT_CHANNELS {
            return Err(WorldError::Invalid(format!(
                "WorldVaeConfig::latent_channels must be in 1..={MAX_LATENT_CHANNELS}, got {}",
                self.latent_channels
            )));
        }
        if self.latent_channels.checked_mul(2).is_none() {
            return Err(WorldError::Invalid(
                "WorldVaeConfig::latent_channels overflows posterior width".into(),
            ));
        }
        if !matches!(self.downsample, 4 | 8) {
            return Err(WorldError::Invalid(format!(
                "WorldVaeConfig::downsample must be 4 or 8, got {}",
                self.downsample
            )));
        }
        if self.base_channels == 0 || self.base_channels > MAX_BASE_CHANNELS {
            return Err(WorldError::Invalid(format!(
                "WorldVaeConfig::base_channels must be in 1..={MAX_BASE_CHANNELS}, got {}",
                self.base_channels
            )));
        }
        if self.base_channels.checked_mul(4).is_none()
            || (self.upsample == VaeUpsample::PixelShuffle && self.base_channels.checked_mul(16).is_none())
        {
            return Err(WorldError::Invalid(
                "WorldVaeConfig::base_channels overflows bottleneck width".into(),
            ));
        }
        if self.groups == 0 || !self.base_channels.is_multiple_of(self.groups) {
            return Err(WorldError::Invalid(format!(
                "WorldVaeConfig::base_channels ({}) must be a positive multiple of groups ({})",
                self.base_channels, self.groups
            )));
        }
        if !self.latent_scale.is_finite()
            || self.latent_scale <= 0.0
            || !(1.0f32 / self.latent_scale).is_finite()
        {
            return Err(WorldError::Invalid(format!(
                "WorldVaeConfig::latent_scale must be finite, > 0.0, and invertible, got {}",
                self.latent_scale
            )));
        }
        Ok(())
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn default_legacy_kl_warmup_epochs() -> u32 {
    0
}

/// Training hyperparameters for [`super::WorldVaeTrainer`].
#[cfg(not(target_arch = "wasm32"))]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct WorldVaeTrainConfig {
    /// VAE architecture configuration.
    pub vae: WorldVaeConfig,
    /// Composite reconstruction + gradient + SSIM + Laplacian + KL objective weights.
    ///
    /// [`Self::default`] enables `ssim_weight = 0.25` and `laplacian_weight = 0.25`; deserialising
    /// a legacy config that omits `loss` preserves `0.0` for both weights.
    #[serde(default = "VaeLossConfig::legacy_default")]
    pub loss: VaeLossConfig,
    /// Target frame `[width, height]` in pixels (divisible by `vae.downsample`).
    pub image_size: [u32; 2],
    /// Total training epochs (`>= 1`).
    pub epochs: u32,
    /// Minibatch size (`>= 1`).
    pub batch_size: usize,
    /// Peak AdamW learning rate.
    pub lr0: f64,
    /// Final LR fraction (`lr_end / lr0` in `(0, 1]`).
    pub lrf: f64,
    /// Weight decay on the `decay` parameter group (`GroupNorm` and biases always get `0.0`).
    pub weight_decay: f64,
    /// Linear warmup steps (clamped automatically to total steps).
    pub warmup_iters: u64,
    /// Fraction of post-warmup WSD schedule spent decaying (`(0, 1]`).
    pub wsd_decay_fraction: f64,
    /// WSD decay tail shape.
    pub wsd_tail: WsdTail,
    /// Global gradient norm clipping threshold (`0.0` disables clipping).
    pub grad_clip: f32,
    /// Maintain a `PC-PEMA` shadow copy of the VAE for evaluation and best-weight export.
    pub use_ema: bool,
    /// `PC-PEMA` power-law EMA configuration (`t_0 = 0.0` for from-scratch training).
    pub ema_power: EmaPowerConfig,
    /// Enable automatic mixed precision (`f16` autocast + [`folo_nn::amp::GradScaler`]).
    pub amp: bool,
    /// Linear KL warmup duration in epochs (`0` disables warmup; clamped automatically to `epochs`).
    ///
    /// During epoch `e` (0-based), `loss.kl_weight` is scaled by
    /// `min(1.0, (e + 1) / min(kl_warmup_epochs, epochs))` so early epochs prioritise sharp
    /// reconstruction before smoothly tightening the Gaussian latent prior (default `2` in
    /// [`Self::default`]; `0` when deserialising legacy configs that omit this field). Fallback
    /// best-checkpoint ranking without a validation split evaluates epochs under the fixed target
    /// `loss.kl_weight` so warmup annealing never favours an earlier under-regularised epoch.
    #[serde(default = "default_legacy_kl_warmup_epochs")]
    pub kl_warmup_epochs: u32,
    /// Master deterministic RNG seed.
    pub seed: u64,
    /// Target device (`Device::Cpu` or `Device::Gpu(ordinal)`).
    #[serde(skip)]
    pub device: Device,
    /// Evaluate validation reconstruction PSNR every `eval_every` epochs (`0` disables validation).
    pub eval_every: u32,
    /// Maximum validation batches per evaluation pass (`0` = all validation batches).
    pub eval_max_batches: usize,
    /// Calibrate `latent_scale = 1.0 / std(mu)` over training frames before finalizing weights so
    /// encoded latents have unit standard deviation for Rectified Flow (default `true`).
    pub calibrate_latent_scale: bool,
    /// Maximum training batches sampled during `latent_scale` calibration (`0` = all training
    /// batches; default `16`).
    pub calibrate_max_batches: usize,
    /// Cache decoded & resized training episodes in RAM (`folo_data::world::WorldRamCache`) to avoid
    /// repeated disk PNG/JPEG decoding across epochs (default `false`).
    pub cache_ram: bool,
    /// Optional run directory for saving `weights/vae_last.folo` and `weights/vae_best.folo`.
    pub save_dir: Option<PathBuf>,
}

#[cfg(not(target_arch = "wasm32"))]
impl Default for WorldVaeTrainConfig {
    fn default() -> Self {
        Self {
            vae: WorldVaeConfig::default(),
            loss: VaeLossConfig::default(),
            image_size: [64, 64],
            epochs: 20,
            batch_size: 16,
            lr0: 3e-4,
            lrf: 0.05,
            weight_decay: 1e-2,
            warmup_iters: 50,
            wsd_decay_fraction: 0.2,
            wsd_tail: WsdTail::Cosine,
            grad_clip: 1.0,
            use_ema: true,
            ema_power: EmaPowerConfig::new(0.0),
            amp: false,
            kl_warmup_epochs: 2,
            seed: 0,
            device: Device::Cpu,
            eval_every: 1,
            eval_max_batches: 16,
            calibrate_latent_scale: true,
            calibrate_max_batches: 16,
            cache_ram: false,
            save_dir: None,
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl WorldVaeTrainConfig {
    /// Enable or disable automatic mixed precision (`f16` autocast + [`folo_nn::amp::GradScaler`]).
    pub fn with_amp(mut self, amp: bool) -> Self {
        self.amp = amp;
        self
    }

    /// Enable or disable `PC-PEMA` shadow weights for evaluation and best-weight export.
    pub fn with_ema(mut self, use_ema: bool) -> Self {
        self.use_ema = use_ema;
        self
    }

    /// Set the linear KL warmup duration in epochs (`0` disables warmup).
    pub fn with_kl_warmup_epochs(mut self, kl_warmup_epochs: u32) -> Self {
        self.kl_warmup_epochs = kl_warmup_epochs;
        self
    }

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
        let [w, h] = self.image_size;
        let ds = self.vae.downsample as u32;
        if w < ds || h < ds || !w.is_multiple_of(ds) || !h.is_multiple_of(ds) {
            return Err(WorldError::Invalid(format!(
                "WorldVaeTrainConfig::image_size [{w}, {h}] must be >= {ds} and divisible by downsample {ds}"
            )));
        }
        if self.epochs == 0 {
            return Err(WorldError::Invalid("WorldVaeTrainConfig::epochs must be >= 1".into()));
        }
        if self.batch_size == 0 {
            return Err(WorldError::Invalid("WorldVaeTrainConfig::batch_size must be >= 1".into()));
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
        if self.use_ema {
            self.ema_power.validate()?;
        }
        Ok(())
    }
}
