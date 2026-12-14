//! Deterministic photometric, horizontal-flip, and denoising sensor-noise augmentation for
//! [`super::WorldVae`] training batches, plus deterministic unseen-venue domain-shift evaluation.
//!
//! All functions operate on `[B, 3, H, W]` RGB frame tensors in `[0.0, 1.0]` (the canonical pixel
//! domain of [`super::WorldVae`], [`crate::SpatialCodec`], [`super::VaeLoss`], and
//! `WorldVaeTrainer`), run cleanly on CPU, GPU, and `wasm32-unknown-unknown` with zero
//! per-pixel host loops, zero `unsafe`, and zero `libm` calls.
//!
//! ## Denoising VAE contract
//! [`augment_vae_pair`] returns `(encoder_input, recon_target)`:
//! - Spatial flips (`flip_lr_prob`) and photometric transforms (`contrast_jitter`,
//!   `brightness_jitter`, `color_temp_jitter`) apply **identically** to both `encoder_input` and
//!   `recon_target`, clamped to `[0.0, 1.0]`.
//! - Additive zero-`libm` sensor noise (`noise_std`) corrupts **`encoder_input` only**, while
//!   `recon_target` stays noise-free. When `noise_std == 0.0`, `encoder_input` and `recon_target`
//!   are identical.
//! - Augmentation is applied strictly to training batches (never validation or `latent_scale`
//!   calibration).

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad, with_autocast};
use serde::{Deserialize, Serialize};

use super::model::WorldVae;
use crate::codec::{SpatialCodec, to_device_if_needed};
use crate::error::{Result, WorldError};
use crate::model::match_dtype;

/// `sqrt(3)` so continuous uniform noise in `[-SQRT_3 * sigma, +SQRT_3 * sigma]` has nominal
/// pre-clamp mean `0` and standard deviation `sigma` with zero `libm` calls.
const SQRT_3: f32 = 1.732_050_8;

/// Maximum PSNR reported in dB when MSE approaches zero.
const MAX_SHIFT_PSNR_DB: f64 = 100.0;

/// `ln(2)` split into high (33 significant bits) and low parts for IEEE-exact `ieee_ln`.
const LN2_HI: f64 = f64::from_bits(0x3FE6_2E42_FEE0_0000);
const LN2_LO: f64 = f64::from_bits(0x3DEA_39EF_3579_3C76);

/// Deterministic unseen-venue domain-shift photometric presets evaluated by
/// [`evaluate_vae_domain_shift`]: `(contrast_gain, brightness_shift, color_temp_shift)`.
const DOMAIN_SHIFT_PRESETS: [(f32, f32, f32); 4] = [
    // Warm indoor/tungsten white balance.
    (1.0, 0.05, 0.18),
    // Cool shade/fluorescent white balance.
    (1.0, -0.05, -0.18),
    // Low-contrast dim venue.
    (0.72, -0.10, 0.0),
    // High-contrast bright venue.
    (1.28, 0.10, 0.0),
];

/// Deterministic photometric, horizontal-flip, and denoising sensor-noise augmentation settings for
/// [`super::WorldVae`] training batches (`[B, 3, H, W]` RGB frames in `[0.0, 1.0]`).
///
/// All fields default to `0.0` (disabled) so legacy `WorldVaeTrainConfig` JSON (which omits
/// `augment`) deserializes with augmentation disabled and default training runs remain bit-for-bit
/// identical to un-augmented training. Use [`Self::domain_generalization`] for unseen-venue
/// lighting, white-balance, orientation, and sensor-noise robustness.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct VaeAugmentConfig {
    /// Probability in `[0.0, 1.0]` of horizontally mirroring each training frame (default `0.0`).
    pub flip_lr_prob: f32,
    /// Maximum additive luminance shift in `[-b, +b]` on `[0.0, 1.0]` frames, validated in
    /// `[0.0, 1.0]` (default `0.0`).
    pub brightness_jitter: f32,
    /// Maximum multiplicative contrast jitter around mid-gray (`0.5`), drawing a gain in
    /// `[1 - c, 1 + c]`, validated in `[0.0, 0.9]` (default `0.0`).
    pub contrast_jitter: f32,
    /// Maximum inverse R/B white-balance shift `dt` in `[-t, +t]` scaling `(R, G, B)` by
    /// `(1 + dt, 1.0, 1 - dt)` for warm/cool lighting invariance, validated in `[0.0, 0.5]`
    /// (default `0.0`).
    pub color_temp_jitter: f32,
    /// Nominal pre-clamp standard deviation of zero-`libm` additive uniform sensor noise drawn on
    /// the 24-bit half-open Philox grid over `[-sqrt(3) * noise_std, +sqrt(3) * noise_std)` and
    /// applied to encoder inputs only while reconstruction targets remain noise-free, validated
    /// finite in `[0.0, 0.5]` (default `0.0`). Clamping to `[0.0, 1.0]` shifts the realized moments
    /// for pixels near `0.0` or `1.0`.
    pub noise_std: f32,
}

impl Default for VaeAugmentConfig {
    fn default() -> Self {
        Self {
            flip_lr_prob: 0.0,
            brightness_jitter: 0.0,
            contrast_jitter: 0.0,
            color_temp_jitter: 0.0,
            noise_std: 0.0,
        }
    }
}

impl VaeAugmentConfig {
    /// Recommended preset for unseen-venue photometric, white-balance, flip, and denoising
    /// generalization (`flip_lr_prob = 0.5`, `brightness_jitter = 0.15`,
    /// `contrast_jitter = 0.20`, `color_temp_jitter = 0.12`, `noise_std = 0.02`).
    pub fn domain_generalization() -> Self {
        Self {
            flip_lr_prob: 0.5,
            brightness_jitter: 0.15,
            contrast_jitter: 0.20,
            color_temp_jitter: 0.12,
            noise_std: 0.02,
        }
    }

    /// Returns `true` if any augmentation parameter is strictly positive.
    #[inline]
    pub fn is_active(&self) -> bool {
        self.flip_lr_prob > 0.0
            || self.brightness_jitter > 0.0
            || self.contrast_jitter > 0.0
            || self.color_temp_jitter > 0.0
            || self.noise_std > 0.0
    }

    /// Validate that every augmentation parameter is finite and within its documented bounds.
    pub fn validate(&self) -> Result<()> {
        check_closed_range_f32(self.flip_lr_prob, 1.0, "VaeAugmentConfig::flip_lr_prob")?;
        check_closed_range_f32(self.brightness_jitter, 1.0, "VaeAugmentConfig::brightness_jitter")?;
        check_closed_range_f32(self.contrast_jitter, 0.9, "VaeAugmentConfig::contrast_jitter")?;
        check_closed_range_f32(self.color_temp_jitter, 0.5, "VaeAugmentConfig::color_temp_jitter")?;
        check_closed_range_f32(self.noise_std, 0.5, "VaeAugmentConfig::noise_std")?;
        Ok(())
    }
}

/// Clean vs deterministic unseen-venue domain-shift reconstruction quality metrics for a
/// [`WorldVae`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct VaeDomainShiftMetrics {
    /// Reconstruction PSNR (dB, in `[0.0, 100.0]`) on the unmodified clean frames.
    pub clean_psnr: f32,
    /// Mean reconstruction PSNR (dB, in `[0.0, 100.0]`) across the deterministic domain shifts
    /// (warm, cool, low-contrast dim, high-contrast bright).
    pub shifted_psnr: f32,
    /// Ratio `shifted_psnr / clean_psnr` (strictly finite; falls back cleanly when
    /// `clean_psnr <= 1e-6`).
    pub psnr_retention: f32,
    /// Mean absolute reconstruction error in `[0.0, 1.0]` on the clean frames.
    pub clean_mae: f32,
    /// Mean absolute reconstruction error in `[0.0, 1.0]` across the domain-shifted frames.
    pub shifted_mae: f32,
}

/// Apply deterministic [`VaeAugmentConfig`] transforms to a finite `[B, 3, H, W]` RGB batch `x` in
/// `[0.0, 1.0]`, returning `(encoder_input, recon_target)`.
///
/// - **Input precondition:** `x` must contain finite pixel values in `[0.0, 1.0]`. On the active
///   training hot path no host sync is inserted to scan for `NaN`s, so `Tensor::clamp(0.0, 1.0)`
///   maps any stray `NaN` to `0.0` when `cfg.is_active()` (whereas `!cfg.is_active()` returns `x`
///   unchanged).
/// - When `!cfg.is_active()`, returns `(x.clone(), x.clone())` bit-identically without consuming
///   any draws from `rng`.
/// - Horizontal flips and photometric transforms (`contrast_jitter`, `brightness_jitter`,
///   `color_temp_jitter`) apply identically to `encoder_input` and `recon_target`, clamped to
///   `[0.0, 1.0]`.
/// - When `cfg.noise_std > 0.0`, zero-`libm` additive uniform sensor noise (nominal pre-clamp std
///   `noise_std`) is applied to `encoder_input` only (clamped to `[0.0, 1.0]`), leaving
///   `recon_target` noise-free for denoising-VAE training.
/// - Preserves `x`'s [`Device`] and floating [`DType`] (`F32` or `F16`) with zero per-pixel host
///   loops.
pub fn augment_vae_pair(x: &Tensor, cfg: &VaeAugmentConfig, rng: &mut Rng) -> Result<(Tensor, Tensor)> {
    cfg.validate()?;
    let (b, h, w) = validate_rgb_batch(x, "augment_vae_pair")?;
    if !cfg.is_active() {
        return Ok((x.clone(), x.clone()));
    }

    let device = x.device();
    let orig_dtype = x.dtype();
    let _ng = no_grad();
    with_autocast(false, || -> Result<(Tensor, Tensor)> {
        let mut cur = match_dtype(x, DType::F32)?;

        // 1. Per-sample horizontal flip along width (dim 3).
        if cfg.flip_lr_prob > 0.0 {
            let mut flip_mask = Vec::with_capacity(b);
            let mut flip_count = 0usize;
            for _ in 0..b {
                let do_flip = rng.next_f32() < cfg.flip_lr_prob;
                if do_flip {
                    flip_count += 1;
                }
                flip_mask.push(if do_flip { 1.0f32 } else { 0.0f32 });
            }
            if flip_count > 0 && w > 1 {
                let rev_cols: Vec<u32> = (0..w as u32).rev().collect();
                let rev_idx = to_device_if_needed(Tensor::from_vec(rev_cols, [w])?, device)?;
                let flipped = cur.index_select(3, &rev_idx)?;
                cur = if flip_count == b {
                    flipped
                } else {
                    let mask_t = to_device_if_needed(Tensor::from_vec(flip_mask, [b, 1, 1, 1])?, device)?;
                    mask_t.where_cond(&flipped, &cur)?
                };
            }
        }

        // 2. Per-sample fused contrast, brightness, and R/B white-balance affine transform.
        let photometric_active =
            cfg.contrast_jitter > 0.0 || cfg.brightness_jitter > 0.0 || cfg.color_temp_jitter > 0.0;
        let target_f32 = if photometric_active {
            let mut scales = Vec::with_capacity(b * 3);
            let mut biases = Vec::with_capacity(b * 3);
            for _ in 0..b {
                let c_gain = if cfg.contrast_jitter > 0.0 {
                    1.0 + rng.uniform(-cfg.contrast_jitter, cfg.contrast_jitter)
                } else {
                    1.0
                };
                let b_shift = if cfg.brightness_jitter > 0.0 {
                    rng.uniform(-cfg.brightness_jitter, cfg.brightness_jitter)
                } else {
                    0.0
                };
                let dt = if cfg.color_temp_jitter > 0.0 {
                    rng.uniform(-cfg.color_temp_jitter, cfg.color_temp_jitter)
                } else {
                    0.0
                };
                push_affine_rgb_01(c_gain, b_shift, dt, &mut scales, &mut biases);
            }
            apply_affine_rgb_01(&cur, scales, biases, b, device)?
        } else {
            cur.clamp(0.0, 1.0)?
        };

        // 3. Zero-libm additive uniform sensor noise on encoder input only (denoising target stays clean).
        let input_f32 = if cfg.noise_std > 0.0 {
            let half_span = SQRT_3 * cfg.noise_std;
            let noise =
                Tensor::rand_uniform_on([b, 3, h, w], -half_span, half_span, DType::F32, device, rng)?;
            target_f32.add(&noise)?.clamp(0.0, 1.0)?
        } else {
            target_f32.clone()
        };

        let input = match_dtype(&input_f32, orig_dtype)?;
        let target = match_dtype(&target_f32, orig_dtype)?;
        Ok((input, target))
    })
}

/// Apply deterministic [`VaeAugmentConfig`] transforms (including optional sensor noise) to a
/// finite `[B, 3, H, W]` RGB batch `x` in `[0.0, 1.0]`, returning the augmented batch clamped to
/// `[0.0, 1.0]`.
///
/// Callers must supply finite `[0.0, 1.0]` inputs (see [`augment_vae_pair`] for clamping behavior).
/// When `!cfg.is_active()`, returns `x.clone()` bit-identically without consuming any RNG draws.
/// For denoising-VAE training where the reconstruction target must remain noise-free, use
/// [`augment_vae_pair`].
pub fn augment_vae_batch(x: &Tensor, cfg: &VaeAugmentConfig, rng: &mut Rng) -> Result<Tensor> {
    augment_vae_pair(x, cfg, rng).map(|(input, _target)| input)
}

/// Evaluate a trained [`WorldVae`] on unmodified finite `clean_frames` (`[B, 3, H, W]` in
/// `[0.0, 1.0]`) versus 4 deterministic unseen-venue domain shifts (warm white balance, cool white
/// balance, low-contrast dim, high-contrast bright).
///
/// Runs deterministically under `no_grad` with `F32` metric accumulation, one batched readback, and
/// zero-`libm` IEEE logarithm PSNR, returning strictly finite [`VaeDomainShiftMetrics`] (or an
/// error if inputs lie outside finite `[0.0, 1.0]` or the model yields non-finite values).
///
/// - **CPU weight dtype:** CPU evaluation requires `F32` VAE weights (`F16` frames are cast to
///   `F32` automatically; cast CPU `F16` weights via `vae.to_dtype(DType::F32)` or run on GPU).
/// - **Browser WebGPU (`wasm32`):** synchronous GPU readback is unsupported on `wasm32`; call
///   [`evaluate_vae_domain_shift_async`] for WebGPU VAEs or evaluate on CPU.
pub fn evaluate_vae_domain_shift(vae: &WorldVae, clean_frames: &Tensor) -> Result<VaeDomainShiftMetrics> {
    #[cfg(target_arch = "wasm32")]
    if vae.device().is_gpu() {
        return Err(WorldError::Invalid(
            "evaluate_vae_domain_shift: synchronous GPU readback is unsupported on wasm32; \
             call evaluate_vae_domain_shift_async or evaluate on CPU"
                .into(),
        ));
    }
    let stats = build_domain_shift_stats_tensor(vae, clean_frames)?;
    let vals = stats.to_device(Device::Cpu)?.to_vec::<f32>()?;
    finish_domain_shift_metrics(&vals)
}

/// Non-blocking async variant of [`evaluate_vae_domain_shift`] supporting browser WebGPU as well as
/// native GPU and CPU [`WorldVae`] instances via a single [`folo_gpu::download_async`] readback.
///
/// Enforces the same finite `[0.0, 1.0]` frame contract and CPU `F32` VAE weight requirement as
/// [`evaluate_vae_domain_shift`].
pub async fn evaluate_vae_domain_shift_async(
    vae: &WorldVae,
    clean_frames: &Tensor,
) -> Result<VaeDomainShiftMetrics> {
    let stats = build_domain_shift_stats_tensor(vae, clean_frames)?;
    let cpu_stats = if stats.device().is_gpu() {
        let ctx = folo_gpu::context_for(stats.device()).ok_or_else(|| {
            WorldError::Invalid(format!(
                "evaluate_vae_domain_shift_async: no registered GPU context for {:?}",
                stats.device()
            ))
        })?;
        folo_gpu::download_async(&ctx, &stats).await?
    } else {
        stats
    };
    let vals = cpu_stats.to_vec::<f32>()?;
    finish_domain_shift_metrics(&vals)
}

fn build_domain_shift_stats_tensor(vae: &WorldVae, clean_frames: &Tensor) -> Result<Tensor> {
    let (_b, h, w) = validate_rgb_batch(clean_frames, "evaluate_vae_domain_shift")?;
    let ds = vae.spatial_downsample();
    if h < ds || w < ds || !h.is_multiple_of(ds) || !w.is_multiple_of(ds) {
        return Err(WorldError::Invalid(format!(
            "evaluate_vae_domain_shift: spatial size {h}x{w} must be >= {ds} and divisible by {ds}"
        )));
    }

    let device = vae.device();
    if device.is_cpu() && vae.weight_dtype() != DType::F32 {
        return Err(WorldError::Invalid(format!(
            "evaluate_vae_domain_shift: CPU evaluation requires F32 WorldVae weights, got {:?} \
             (convert via `vae.to_dtype(DType::F32)` or move to GPU)",
            vae.weight_dtype()
        )));
    }

    let _ng = no_grad();
    with_autocast(false, || -> Result<Tensor> {
        let clean_f32 = to_device_if_needed(match_dtype(clean_frames, DType::F32)?, device)?;
        let mut scalars = Vec::with_capacity(3 + 2 * (1 + DOMAIN_SHIFT_PRESETS.len()));
        // Pack clean_f32 range & finiteness checks into the same single readback (zero extra syncs).
        scalars.push(clean_f32.min_all()?.reshape([1])?);
        scalars.push(clean_f32.max_all()?.reshape([1])?);
        scalars.push(clean_f32.sum_all()?.reshape([1])?);

        let (clean_mse_t, clean_mae_t) = recon_mse_mae_tensors(vae, &clean_f32)?;
        scalars.push(clean_mse_t);
        scalars.push(clean_mae_t);

        for &(c_gain, b_shift, dt) in &DOMAIN_SHIFT_PRESETS {
            let mut scales = Vec::with_capacity(3);
            let mut biases = Vec::with_capacity(3);
            push_affine_rgb_01(c_gain, b_shift, dt, &mut scales, &mut biases);
            let shifted = apply_affine_rgb_01(&clean_f32, scales, biases, 1, device)?;
            let (mse_t, mae_t) = recon_mse_mae_tensors(vae, &shifted)?;
            scalars.push(mse_t);
            scalars.push(mae_t);
        }

        Ok(Tensor::cat(&scalars, 0)?)
    })
}

fn recon_mse_mae_tensors(vae: &WorldVae, frames_f32: &Tensor) -> Result<(Tensor, Tensor)> {
    let z = vae.encode(frames_f32)?;
    let recon = match_dtype(&vae.decode(&z)?, DType::F32)?;
    let diff = recon.sub(frames_f32)?;
    let mse_t = diff.square()?.mean_all()?.reshape([1])?;
    let mae_t = diff.abs()?.mean_all()?.reshape([1])?;
    Ok((mse_t, mae_t))
}

fn finish_domain_shift_metrics(vals: &[f32]) -> Result<VaeDomainShiftMetrics> {
    let expected = 3 + 2 * (1 + DOMAIN_SHIFT_PRESETS.len());
    if vals.len() != expected {
        return Err(WorldError::Invalid(format!(
            "evaluate_vae_domain_shift: expected {expected} metric scalars, got {}",
            vals.len()
        )));
    }
    let (in_min, in_max, in_sum) = (vals[0] as f64, vals[1] as f64, vals[2] as f64);
    if !in_min.is_finite() || !in_max.is_finite() || !in_sum.is_finite() || in_min < 0.0 || in_max > 1.0 {
        return Err(WorldError::Invalid(format!(
            "evaluate_vae_domain_shift: clean_frames must contain finite values in [0.0, 1.0] \
             (got min={in_min}, max={in_max}, sum={in_sum})"
        )));
    }

    let (clean_psnr, clean_mae) = parse_psnr_mae(vals[3] as f64, vals[4] as f64, "clean")?;
    let mut shift_psnr_sum = 0.0f64;
    let mut shift_mae_sum = 0.0f64;
    for (idx, label) in ["warm", "cool", "low_contrast", "high_contrast"].iter().enumerate() {
        let base = 5 + 2 * idx;
        let (p, m) = parse_psnr_mae(vals[base] as f64, vals[base + 1] as f64, label)?;
        shift_psnr_sum += p;
        shift_mae_sum += m;
    }

    let n_shifts = DOMAIN_SHIFT_PRESETS.len() as f64;
    let shifted_psnr = shift_psnr_sum / n_shifts;
    let shifted_mae = shift_mae_sum / n_shifts;
    let psnr_retention = psnr_retention_ratio(clean_psnr, shifted_psnr);

    let metrics = VaeDomainShiftMetrics {
        clean_psnr: clean_psnr as f32,
        shifted_psnr: shifted_psnr as f32,
        psnr_retention: psnr_retention as f32,
        clean_mae: clean_mae as f32,
        shifted_mae: shifted_mae as f32,
    };
    if !metrics.clean_psnr.is_finite()
        || !metrics.shifted_psnr.is_finite()
        || !metrics.psnr_retention.is_finite()
        || !metrics.clean_mae.is_finite()
        || !metrics.shifted_mae.is_finite()
    {
        return Err(WorldError::Invalid("evaluate_vae_domain_shift: produced non-finite metrics".into()));
    }
    Ok(metrics)
}

#[inline]
fn psnr_retention_ratio(clean_psnr: f64, shifted_psnr: f64) -> f64 {
    if clean_psnr > 1e-6 {
        shifted_psnr / clean_psnr
    } else if shifted_psnr >= clean_psnr {
        1.0
    } else {
        0.0
    }
}

fn parse_psnr_mae(mse: f64, mae: f64, label: &str) -> Result<(f64, f64)> {
    if !mse.is_finite() || !mae.is_finite() || mse < 0.0 || mae < 0.0 {
        return Err(WorldError::Invalid(format!(
            "evaluate_vae_domain_shift ({label}): non-finite or negative reconstruction error (mse={mse}, mae={mae})"
        )));
    }
    Ok((mse_to_psnr_ieee(mse), mae))
}

#[inline]
fn push_affine_rgb_01(c_gain: f32, b_shift: f32, dt: f32, scales: &mut Vec<f32>, biases: &mut Vec<f32>) {
    let wb = [1.0 + dt, 1.0, 1.0 - dt];
    let pre_bias = 0.5 * (1.0 - c_gain) + b_shift;
    for g in wb {
        scales.push(c_gain * g);
        biases.push(pre_bias * g);
    }
}

fn apply_affine_rgb_01(
    x_f32: &Tensor,
    scales: Vec<f32>,
    biases: Vec<f32>,
    b: usize,
    device: Device,
) -> Result<Tensor> {
    let scale_t = to_device_if_needed(Tensor::from_vec(scales, [b, 3, 1, 1])?, device)?;
    let bias_t = to_device_if_needed(Tensor::from_vec(biases, [b, 3, 1, 1])?, device)?;
    Ok(x_f32.mul(&scale_t)?.add(&bias_t)?.clamp(0.0, 1.0)?)
}

fn validate_rgb_batch(x: &Tensor, op: &str) -> Result<(usize, usize, usize)> {
    let (b, c, h, w) = x
        .dims4()
        .map_err(|_| WorldError::Invalid(format!("{op}: expected [B, 3, H, W], got {:?}", x.dims())))?;
    if b == 0 || c != 3 || h == 0 || w == 0 {
        return Err(WorldError::Invalid(format!(
            "{op}: expected [B>=1, 3, H>=1, W>=1], got [{b}, {c}, {h}, {w}]"
        )));
    }
    if !x.dtype().is_float() {
        return Err(WorldError::Invalid(format!(
            "{op}: expected floating-point tensor (F32 or F16), got {:?}",
            x.dtype()
        )));
    }
    Ok((b, h, w))
}

#[inline]
fn check_closed_range_f32(val: f32, hi: f32, name: &str) -> Result<()> {
    if !val.is_finite() || !(0.0..=hi).contains(&val) {
        return Err(WorldError::Invalid(format!("{name} must be finite and in [0.0, {hi}], got {val}")));
    }
    Ok(())
}

/// Convert pixel MSE in `[0.0, 1.0]` to PSNR in dB capped at `100.0` using zero-`libm` IEEE `ln`.
#[inline]
fn mse_to_psnr_ieee(mse: f64) -> f64 {
    if mse <= 1e-10 {
        MAX_SHIFT_PSNR_DB
    } else {
        (-10.0 * ieee_ln(mse) / std::f64::consts::LN_10).clamp(0.0, MAX_SHIFT_PSNR_DB)
    }
}

/// Natural logarithm `ln(x)` for positive finite `f64` using IEEE 754 basic operations only
/// (`+ - * /` and bit extraction, zero `libm`).
fn ieee_ln(x: f64) -> f64 {
    if x == 1.0 {
        return 0.0;
    }
    let mut v = x;
    let mut exp: i32 = 0;
    if v < f64::from_bits(0x0010_0000_0000_0000) {
        v *= f64::from_bits(0x4350_0000_0000_0000);
        exp -= 54;
    }
    let bits = v.to_bits();
    exp += ((bits >> 52) & 0x7FF) as i32 - 1023;
    let mut m = f64::from_bits((bits & 0x000F_FFFF_FFFF_FFFF) | 0x3FF0_0000_0000_0000);
    if m >= std::f64::consts::SQRT_2 {
        m *= 0.5;
        exp += 1;
    }
    let u = (m - 1.0) / (m + 1.0);
    let u2 = u * u;
    let mut term = u;
    let mut sum = u;
    for i in 1..=12 {
        term *= u2;
        sum += term / (2 * i + 1) as f64;
    }
    let k = exp as f64;
    k * LN2_HI + (2.0 * sum + k * LN2_LO)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ieee_ln_and_mse_to_psnr_match_reference_across_orders_of_magnitude() {
        for &mse in &[1e-10, 1e-8, 1e-6, 1e-4, 1e-3, 0.0625, 0.25, 1.0] {
            let got_ln = ieee_ln(mse);
            let want_ln = mse.ln();
            assert!((got_ln - want_ln).abs() < 1e-13, "ieee_ln({mse}): got={got_ln}, want={want_ln}");
            let got_psnr = mse_to_psnr_ieee(mse);
            let want_psnr = if mse <= 1e-10 {
                MAX_SHIFT_PSNR_DB
            } else {
                (-10.0 * mse.log10()).clamp(0.0, MAX_SHIFT_PSNR_DB)
            };
            assert!(
                (got_psnr - want_psnr).abs() < 1e-11,
                "mse_to_psnr_ieee({mse}): got={got_psnr}, want={want_psnr}"
            );
        }
        assert_eq!(mse_to_psnr_ieee(0.0), MAX_SHIFT_PSNR_DB);
        assert_eq!(mse_to_psnr_ieee(1e-12), MAX_SHIFT_PSNR_DB);
        assert!((mse_to_psnr_ieee(0.0625) - 12.041_199_826_559_248).abs() < 1e-11);
    }

    #[test]
    fn push_affine_rgb_01_and_psnr_retention_fallback_match_exact_formulas() {
        let (c_gain, b_shift, dt) = (1.25f32, -0.1f32, 0.2f32);
        let (mut scales, mut biases) = (Vec::new(), Vec::new());
        push_affine_rgb_01(c_gain, b_shift, dt, &mut scales, &mut biases);
        let x = [0.2f32, 0.5, 0.8];
        let wb = [1.0 + dt, 1.0, 1.0 - dt];
        for c in 0..3 {
            let got = x[c] * scales[c] + biases[c];
            let want = wb[c] * (0.5 + c_gain * (x[c] - 0.5) + b_shift);
            assert!((got - want).abs() < 1e-6, "ch={c}: got={got}, want={want}");
        }
        assert_eq!(psnr_retention_ratio(0.0, 0.0), 1.0);
        assert_eq!(psnr_retention_ratio(1e-7, 2.0), 1.0);
        assert_eq!(psnr_retention_ratio(1e-7, 0.0), 0.0);
        assert!((psnr_retention_ratio(20.0, 15.0) - 0.75).abs() < 1e-12);
    }
}
