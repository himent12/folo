//! Zero-backprop per-channel RGB photometric venue calibration ([`VenueColorProfile`],
//! [`VenueColorCalibrator`]).
//!
//! Computes exact per-channel RGB `(mean, std)` via integer 256-bin histograms + two-pass `f64`
//! statistics and compiles the Bayesian-shrunk, gain-clamped affine alignment into a deterministic
//! `3 × 256` `u8` LUT (`O(pixels)`, zero weight mutation, zero GPU syncs, `wasm32`-clean).

use folo_data::Image;
use serde::{Deserialize, Serialize};

use crate::error::{OmniError, Result, ensure_omni};

/// Minimum target channel standard deviation below which a channel is treated as flat/constant
/// during [`VenueColorCalibrator::fit`] (preventing division by zero or noise amplification).
const MIN_CHANNEL_STD: f64 = 1e-3;

pub(crate) fn validate_rgb_image(image: &Image, caller: &str) -> Result<usize> {
    let (w, h) = (image.width as usize, image.height as usize);
    ensure_omni!(w > 0 && h > 0, "{caller}: image dimensions {w}x{h} must be non-zero");
    let pixels = w
        .checked_mul(h)
        .ok_or_else(|| OmniError::Invalid(format!("{caller}: image pixel count {w}x{h} overflows usize")))?;
    let expected = pixels
        .checked_mul(3)
        .ok_or_else(|| OmniError::Invalid(format!("{caller}: image byte size {w}x{h}x3 overflows usize")))?;
    ensure_omni!(
        image.data.len() == expected,
        "{caller}: image buffer has {} bytes, expected {expected} ({w}x{h}x3)",
        image.data.len()
    );
    Ok(pixels)
}

/// Per-channel RGB photometric summary (`mean`, `std`) in normalized `[0.0, 1.0]` space.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct VenueColorProfile {
    /// Per-channel RGB mean in `[0.0, 1.0]`.
    pub mean: [f32; 3],
    /// Per-channel RGB population standard deviation in `[0.0, 1.0]`.
    pub std: [f32; 3],
}

impl VenueColorProfile {
    /// Neutral reference profile (`mean = [0.5; 3]`, `std = [0.25; 3]`).
    pub fn neutral() -> Self {
        Self { mean: [0.5; 3], std: [0.25; 3] }
    }

    /// Validate that all `mean` and `std` values are finite in `[0.0, 1.0]`.
    pub fn validate(&self) -> Result<()> {
        for c in 0..3 {
            let m = self.mean[c];
            let s = self.std[c];
            ensure_omni!(
                m.is_finite() && (0.0..=1.0).contains(&m),
                "VenueColorProfile: mean[{c}] ({m}) must be finite in [0.0, 1.0]"
            );
            ensure_omni!(
                s.is_finite() && (0.0..=1.0).contains(&s),
                "VenueColorProfile: std[{c}] ({s}) must be finite in [0.0, 1.0]"
            );
        }
        Ok(())
    }

    /// Compute exact per-channel RGB `(mean, std)` in `f64` over one or more valid RGB frames.
    fn from_frames_f64(frames: &[Image]) -> Result<([f64; 3], [f64; 3])> {
        ensure_omni!(!frames.is_empty(), "VenueColorProfile::from_frames: frames must not be empty");
        let mut hist = [[0u64; 256]; 3];
        let mut total_pixels: u64 = 0;

        for (idx, frame) in frames.iter().enumerate() {
            let px = validate_rgb_image(frame, &format!("VenueColorProfile::from_frames[{idx}]"))?;
            total_pixels = total_pixels.checked_add(px as u64).ok_or_else(|| {
                OmniError::Invalid("VenueColorProfile::from_frames: total pixel count overflows u64".into())
            })?;
            for rgb in frame.data.as_chunks::<3>().0 {
                hist[0][usize::from(rgb[0])] += 1;
                hist[1][usize::from(rgb[1])] += 1;
                hist[2][usize::from(rgb[2])] += 1;
            }
        }

        let inv_n = 1.0 / (total_pixels as f64);
        let inv_255 = 1.0 / 255.0;
        let mut mean = [0.0f64; 3];
        let mut std = [0.0f64; 3];

        for c in 0..3 {
            // Exact constant-channel shortcut avoids ULP drift from `N * (v / 255) / N`.
            if let Some((v_only, _)) = hist[c].iter().enumerate().find(|(_, count)| **count == total_pixels) {
                mean[c] = (v_only as f64) * inv_255;
                std[c] = 0.0;
                continue;
            }
            let mut sum = 0.0f64;
            for (v, &count) in hist[c].iter().enumerate() {
                if count != 0 {
                    sum += (count as f64) * ((v as f64) * inv_255);
                }
            }
            let mu = (sum * inv_n).clamp(0.0, 1.0);
            let mut sq_diff = 0.0f64;
            for (v, &count) in hist[c].iter().enumerate() {
                if count != 0 {
                    let d = (v as f64) * inv_255 - mu;
                    sq_diff += (count as f64) * (d * d);
                }
            }
            let var = (sq_diff * inv_n).max(0.0);
            mean[c] = mu;
            std[c] = var.sqrt();
        }

        Ok((mean, std))
    }

    /// Fit an exact per-channel RGB profile over one or more valid RGB [`Image`] frames.
    ///
    /// Uses exact integer 256-bin histogram accumulation followed by two-pass `f64` mean and
    /// variance computation (zero catastrophic cancellation, pure IEEE arithmetic + `f64::sqrt`,
    /// deterministic and `wasm32`-clean).
    pub fn from_frames(frames: &[Image]) -> Result<Self> {
        let (mean_f64, std_f64) = Self::from_frames_f64(frames)?;
        Ok(Self {
            mean: [mean_f64[0] as f32, mean_f64[1] as f32, mean_f64[2] as f32],
            std: [std_f64[0] as f32, std_f64[1] as f32, std_f64[2] as f32],
        })
    }
}

/// Zero-backprop per-channel RGB photometric calibrator backed by a precomputed `3 × 256` `u8` LUT.
///
/// Maps unseen-venue frames smoothly toward a source-venue [`VenueColorProfile`] before inference
/// without mutating model weights or synchronizing with the GPU.
#[derive(Debug, Clone, PartialEq)]
pub struct VenueColorCalibrator {
    source: VenueColorProfile,
    target: VenueColorProfile,
    gain: [f32; 3],
    bias: [f32; 3],
    lut: [[u8; 256]; 3],
}

impl VenueColorCalibrator {
    /// Fit a photometric calibrator aligning `target_frames` toward `source`.
    ///
    /// - `blend_alpha` must be finite in `(0.0, 1.0]` (`1.0` applies full affine alignment; smaller
    ///   values shrink smoothly toward the identity mapping).
    /// - `max_gain` must be finite and `>= 1.0`; per-channel gain is clamped to
    ///   `[1.0 / max_gain, max_gain]`, and flat target channels (`std < 1e-3`) keep unit gain
    ///   while still aligning their mean offset safely without division by zero.
    pub fn fit(
        source: VenueColorProfile,
        target_frames: &[Image],
        blend_alpha: f32,
        max_gain: f32,
    ) -> Result<Self> {
        source.validate()?;
        ensure_omni!(
            blend_alpha.is_finite() && blend_alpha > 0.0 && blend_alpha <= 1.0,
            "VenueColorCalibrator::fit: blend_alpha ({blend_alpha}) must be finite in (0.0, 1.0]"
        );
        ensure_omni!(
            max_gain.is_finite() && max_gain >= 1.0,
            "VenueColorCalibrator::fit: max_gain ({max_gain}) must be finite and >= 1.0"
        );
        let (target_mean_f64, target_std_f64) = VenueColorProfile::from_frames_f64(target_frames)?;
        let target = VenueColorProfile {
            mean: [target_mean_f64[0] as f32, target_mean_f64[1] as f32, target_mean_f64[2] as f32],
            std: [target_std_f64[0] as f32, target_std_f64[1] as f32, target_std_f64[2] as f32],
        };

        let alpha = f64::from(blend_alpha);
        let max_g = f64::from(max_gain);
        let min_g = 1.0 / max_g;

        let mut gain = [1.0f32; 3];
        let mut bias = [0.0f32; 3];
        let mut lut = [[0u8; 256]; 3];

        for c in 0..3 {
            if source.mean[c] == target.mean[c] && source.std[c] == target.std[c] {
                gain[c] = 1.0;
                bias[c] = 0.0;
                for v in 0..=255u16 {
                    lut[c][usize::from(v)] = v as u8;
                }
                continue;
            }

            let mu_s = f64::from(source.mean[c]);
            let mu_t = target_mean_f64[c];
            let sig_s = f64::from(source.std[c]);
            let sig_t = target_std_f64[c];

            let g_full = if sig_t < MIN_CHANNEL_STD || source.std[c] == target.std[c] {
                1.0
            } else {
                (sig_s.max(MIN_CHANNEL_STD) / sig_t).clamp(min_g, max_g)
            };

            let g_f64 = (1.0 - alpha) + alpha * g_full;
            let b_f64 = alpha * (mu_s - g_full * mu_t);
            gain[c] = g_f64 as f32;
            bias[c] = b_f64 as f32;

            // Evaluate centered in `f64` so flat channels map without `f32` cancellation drift.
            let target_center = alpha * mu_s + (1.0 - alpha) * mu_t;
            for v in 0..=255u16 {
                let x = f64::from(v) / 255.0;
                let y = (g_f64 * (x - mu_t) + target_center).clamp(0.0, 1.0);
                lut[c][usize::from(v)] = (y * 255.0 + 0.5) as u8;
            }
        }

        Ok(Self { source, target, gain, bias, lut })
    }

    /// Per-channel linear gain applied in `[0.0, 1.0]` RGB space.
    pub fn gain(&self) -> [f32; 3] {
        self.gain
    }

    /// Per-channel additive bias applied in `[0.0, 1.0]` RGB space.
    pub fn bias(&self) -> [f32; 3] {
        self.bias
    }

    /// Source-venue photometric profile passed to [`Self::fit`].
    pub fn source_profile(&self) -> VenueColorProfile {
        self.source
    }

    /// Measured target-venue photometric profile fitted from `target_frames`.
    pub fn target_profile(&self) -> VenueColorProfile {
        self.target
    }

    /// Apply the precomputed `3 × 256` `u8` LUT to a single RGB [`Image`].
    pub fn apply(&self, frame: &Image) -> Result<Image> {
        validate_rgb_image(frame, "VenueColorCalibrator::apply")?;
        let mut data = vec![0u8; frame.data.len()];
        let [lut_r, lut_g, lut_b] = &self.lut;
        for (dst, src) in data.as_chunks_mut::<3>().0.iter_mut().zip(frame.data.as_chunks::<3>().0) {
            dst[0] = lut_r[usize::from(src[0])];
            dst[1] = lut_g[usize::from(src[1])];
            dst[2] = lut_b[usize::from(src[2])];
        }
        Ok(Image { width: frame.width, height: frame.height, data })
    }

    /// Apply the precomputed LUT to every RGB [`Image`] in `frames`.
    pub fn apply_all(&self, frames: &[Image]) -> Result<Vec<Image>> {
        frames.iter().map(|f| self.apply(f)).collect()
    }
}
