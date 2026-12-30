//! Reconstruction + spatial-gradient + patch SSIM + Laplacian sharpness + KL divergence objective
//! for [`super::WorldVae`].

use folo_core::{DType, Tensor, with_autocast};
use serde::{Deserialize, Serialize};

use crate::codec::PackedScalars;
use crate::error::{Result, WorldError, check_finite_nonneg_f32, check_finite_pos_f32};
use crate::flow::{charbonnier_mean, charbonnier_mean_from_sq};
use crate::model::match_dtype;

/// Maximum PSNR reported in dB when MSE approaches zero.
const MAX_VAE_PSNR_DB: f32 = 100.0;
/// SSIM luminance stability constant `C1 = (0.01 * L)^2` for `L = 1.0`.
const SSIM_C1: f32 = 0.01 * 0.01;
/// SSIM contrast-structure stability constant `C2 = (0.03 * L)^2` for `L = 1.0`.
const SSIM_C2: f32 = 0.03 * 0.03;

fn default_legacy_zero() -> f32 {
    0.0
}

/// Hyperparameters for [`VaeLoss::compute`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct VaeLossConfig {
    /// Weight on the smooth Charbonnier L1 pixel reconstruction loss (`>= 0.0`).
    pub l1_weight: f32,
    /// Weight on the pixel MSE reconstruction loss (`>= 0.0`).
    pub mse_weight: f32,
    /// Weight on the spatial-gradient (`dx` / `dy`) edge loss (`>= 0.0`).
    pub grad_weight: f32,
    /// Weight on the differentiable local patch SSIM structural loss `1 - SSIM(recon, target)` (`>= 0.0`).
    ///
    /// Defaults to `0.25` in [`Self::default`] and `0.0` when deserialising legacy configs that omit
    /// this field.
    #[serde(default = "default_legacy_zero")]
    pub ssim_weight: f32,
    /// Weight on the 2nd-order finite-difference (`d2x` / `d2y`) Charbonnier sharpness loss (`>= 0.0`).
    ///
    /// Defaults to `0.25` in [`Self::default`] and `0.0` when deserialising legacy configs that omit
    /// this field.
    #[serde(default = "default_legacy_zero")]
    pub laplacian_weight: f32,
    /// Weight on `KL(q(z|x) || N(0, I))` averaged per latent element (`>= 0.0`).
    pub kl_weight: f32,
    /// Smoothing epsilon for Charbonnier L1 `sqrt(diff^2 + eps^2) - eps` (`> 0.0`).
    pub charbonnier_eps: f32,
}

impl Default for VaeLossConfig {
    fn default() -> Self {
        Self {
            l1_weight: 1.0,
            mse_weight: 1.0,
            grad_weight: 0.5,
            ssim_weight: 0.25,
            laplacian_weight: 0.25,
            kl_weight: 1e-5,
            charbonnier_eps: 1e-3,
        }
    }
}

impl VaeLossConfig {
    /// Legacy pre-SSIM/Laplacian default used when deserialising configs that omit `loss` or the
    /// newer perceptual weights.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn legacy_default() -> Self {
        Self { ssim_weight: 0.0, laplacian_weight: 0.0, ..Self::default() }
    }

    /// Validate every loss weight and smoothing epsilon.
    pub fn validate(&self) -> Result<()> {
        let weights = [
            ("VaeLossConfig::l1_weight", self.l1_weight),
            ("VaeLossConfig::mse_weight", self.mse_weight),
            ("VaeLossConfig::grad_weight", self.grad_weight),
            ("VaeLossConfig::ssim_weight", self.ssim_weight),
            ("VaeLossConfig::laplacian_weight", self.laplacian_weight),
            ("VaeLossConfig::kl_weight", self.kl_weight),
        ];
        for (name, w) in weights {
            check_finite_nonneg_f32(w, name)?;
        }
        check_finite_pos_f32(self.charbonnier_eps, "VaeLossConfig::charbonnier_eps")?;
        invalid_if!(
            weights.iter().all(|&(_, w)| w == 0.0),
            "VaeLossConfig: at least one loss weight must be > 0.0"
        );
        Ok(())
    }
}

/// Differentiable VAE training loss and scalar component breakdown.
#[derive(Debug, Clone)]
pub struct VaeLoss {
    /// Scalar differentiable total loss (`w_l1 * l1 + w_mse * mse + w_grad * grad + w_ssim * ssim_loss + w_lap * laplacian + w_kl * kl`).
    pub total: Tensor,
    /// Mean Charbonnier L1 reconstruction loss.
    pub l1: f32,
    /// Mean squared pixel error in `[0, 1]`.
    pub mse: f32,
    /// Mean spatial-gradient (`dx`/`dy`) Charbonnier edge loss (`0.0` when disabled or frame `< 2×2`).
    pub grad: f32,
    /// Mean differentiable patch SSIM loss `1 - SSIM(recon, target)` (`0.0` when disabled or frame `< 3×3`).
    pub ssim_loss: f32,
    /// Mean 2nd-order finite-difference (`d2x`/`d2y`) Charbonnier sharpness loss (`0.0` when disabled or frame `< 3×3`).
    pub laplacian: f32,
    /// Mean per-element KL divergence `KL(q(z|x) || N(0, I))`.
    pub kl: f32,
    /// Total weighted scalar loss value.
    pub total_value: f32,
    /// Batch reconstruction PSNR in dB computed from `mse` (`[0, 1]` pixel range).
    pub psnr: f32,
}

impl VaeLoss {
    /// Compute the composite VAE loss in `F32` with autocast disabled for AMP numerical safety.
    ///
    /// - `recon`, `target`: `[B, 3, H, W]` RGB frames in `[0, 1]`.
    /// - `mu`, `logvar`: `[B, C_z, H_z, W_z]` posterior parameters from [`super::WorldVae::encode_dist`].
    pub fn compute(
        cfg: &VaeLossConfig,
        recon: &Tensor,
        target: &Tensor,
        mu: &Tensor,
        logvar: &Tensor,
    ) -> Result<Self> {
        let (total, scalars) = Self::compute_deferred(cfg, recon, target, mu, logvar)?;
        let [total_value, mse, kl, l1, grad, ssim_loss, laplacian] = scalars.finish()?;
        let psnr = mse_to_psnr(mse);
        Ok(Self { total, l1, mse, grad, ssim_loss, laplacian, kl, total_value, psnr })
    }

    /// [`Self::compute`] without waiting for the device. The scalars are
    /// `[total, mse, kl, l1, grad, ssim_loss, laplacian]`.
    pub(super) fn compute_deferred(
        cfg: &VaeLossConfig,
        recon: &Tensor,
        target: &Tensor,
        mu: &Tensor,
        logvar: &Tensor,
    ) -> Result<(Tensor, PackedScalars<7>)> {
        cfg.validate()?;
        let (_, _, h, w) = expect_dims!(recon, dims4, "VaeLoss: recon must be [B, 3, H, W]")?;
        invalid_if!(
            recon.dims() != target.dims(),
            "VaeLoss: recon {:?} and target {:?} shapes differ",
            recon.dims(),
            target.dims()
        );
        invalid_if!(
            mu.dims() != logvar.dims(),
            "VaeLoss: mu {:?} and logvar {:?} shapes differ",
            mu.dims(),
            logvar.dims()
        );

        with_autocast(false, || -> Result<(Tensor, PackedScalars<7>)> {
            let recon_f32 = match_dtype(recon, DType::F32)?;
            let target_f32 = match_dtype(target, DType::F32)?;
            let mu_f32 = match_dtype(mu, DType::F32)?;
            let logvar_f32 = match_dtype(logvar, DType::F32)?;
            let eps = cfg.charbonnier_eps;
            let eps_sq = eps * eps;

            let diff = recon_f32.sub(&target_f32)?;
            let sq = diff.square()?;
            let mse_t = sq.mean_all()?;
            let l1_t = charbonnier_mean_from_sq(&sq, eps, eps_sq)?;

            let grad_t = if cfg.grad_weight > 0.0 && h >= 2 && w >= 2 {
                // Preserve the f32 subtraction order before comparing spatial gradients.
                let d1 = |t: &Tensor, ax, n| -> Result<Tensor> {
                    Ok(t.narrow(ax, 1, n - 1)?.sub(&t.narrow(ax, 0, n - 1)?)?)
                };
                let dx_l =
                    charbonnier_mean(&d1(&recon_f32, 3, w)?.sub(&d1(&target_f32, 3, w)?)?, eps, eps_sq)?;
                let dy_l =
                    charbonnier_mean(&d1(&recon_f32, 2, h)?.sub(&d1(&target_f32, 2, h)?)?, eps, eps_sq)?;
                Some(dx_l.add(&dy_l)?.mul_scalar(0.5)?)
            } else {
                None
            };

            let ssim_t = (cfg.ssim_weight > 0.0 && h >= 3 && w >= 3)
                .then(|| compute_patch_ssim_loss(&recon_f32, &target_f32, &diff, &sq, h, w))
                .transpose()?;

            let laplacian_t = if cfg.laplacian_weight > 0.0 && h >= 3 && w >= 3 {
                let d2 = |ax, n| -> Result<Tensor> {
                    let s = diff
                        .narrow(ax, 2, n - 2)?
                        .sub(&diff.narrow(ax, 1, n - 2)?.mul_scalar(2.0)?)?
                        .add(&diff.narrow(ax, 0, n - 2)?)?;
                    charbonnier_mean(&s, eps, eps_sq)
                };
                Some(d2(3, w)?.add(&d2(2, h)?)?.mul_scalar(0.5)?)
            } else {
                None
            };

            // KL(q(z|x) || N(0, I)) = 0.5 * mean(mu^2 + exp(logvar) - 1 - logvar).
            let kl_t = mu_f32
                .square()?
                .add(&logvar_f32.exp()?)?
                .sub_scalar(1.0)?
                .sub(&logvar_f32)?
                .mul_scalar(0.5)?
                .mean_all()?;

            let mut total: Option<Tensor> = None;
            for (opt_t, weight) in [
                (Some(&l1_t), cfg.l1_weight),
                (Some(&mse_t), cfg.mse_weight),
                (grad_t.as_ref(), cfg.grad_weight),
                (ssim_t.as_ref(), cfg.ssim_weight),
                (laplacian_t.as_ref(), cfg.laplacian_weight),
                (Some(&kl_t), cfg.kl_weight),
            ] {
                if let Some(term) = opt_t.filter(|_| weight > 0.0) {
                    let scaled =
                        if (weight - 1.0).abs() > 1e-7 { term.mul_scalar(weight)? } else { term.clone() };
                    total = Some(match total.take() {
                        Some(acc) => acc.add(&scaled)?,
                        None => scaled,
                    });
                }
            }

            let total =
                total.ok_or_else(|| WorldError::Invalid("VaeLoss produced no active terms".into()))?;

            let scalars = PackedScalars::new([
                Some(&total),
                Some(&mse_t),
                Some(&kl_t),
                Some(&l1_t),
                grad_t.as_ref(),
                ssim_t.as_ref(),
                laplacian_t.as_ref(),
            ])?;
            Ok((total, scalars))
        })
    }
}

/// Clamp finite negative rounding noise to `0.0` while preserving `NaN` (since `maximum_scalar`
/// uses IEEE `maxNum` semantics that map `NaN` to `0.0`).
fn clamp_nonneg_preserve_nan(x: &Tensor) -> Result<Tensor> {
    Ok(x.eq(x)?.where_cond(&x.maximum_scalar(0.0)?, x)?)
}

/// Differentiable patch structural dissimilarity `1 - SSIM(recon, target)` computed in `F32` on-device
/// via valid box-window `avg_pool2d` (`5×5` when `min(H, W) >= 5`, else `3×3`, `padding = 0` so there
/// is zero border-padding bias).
///
/// Evaluates the exact algebraic identity
/// `1 - SSIM = (1 - L) + (1 - CS) - (1 - L) * (1 - CS)` with
/// `1 - L = E[d]^2 / (mu_x^2 + mu_y^2 + C1)` and `1 - CS = Var(d) / (Var(x) + Var(y) + C2)` where
/// `d = recon - target`. Computing `1 - SSIM` directly from `d` avoids F32 catastrophic cancellation
/// on identical and flat/nearly-flat patches, keeps finite outputs naturally bounded in `[0, 2)`
/// without a `NaN`-swallowing outer clamp, and propagates `NaN`/`Inf` cleanly to both value and grad.
fn compute_patch_ssim_loss(
    recon: &Tensor,
    target: &Tensor,
    diff: &Tensor,
    diff_sq: &Tensor,
    h: usize,
    w: usize,
) -> Result<Tensor> {
    let (k, c) = (if h >= 5 && w >= 5 { 5 } else { 3 }, recon.dims()[1]);
    // Pack the 4 differentiable channels separately from the 2 target channels so GPU/CPU execute
    // only 2 `avg_pool2d` dispatches in forward and skip pooling backward on non-grad `target`.
    let pooled_x = Tensor::cat(&[recon, diff, &recon.square()?, diff_sq], 1)?.avg_pool2d(k, 1, 0)?;
    let pooled_y = Tensor::cat(&[target, &target.square()?], 1)?.avg_pool2d(k, 1, 0)?;

    let (mu_x_sq, mu_d_sq, mu_y_sq) = (
        pooled_x.narrow(1, 0, c)?.square()?,
        pooled_x.narrow(1, c, c)?.square()?,
        pooled_y.narrow(1, 0, c)?.square()?,
    );
    // Clamp empirical local variances to >= 0.0 (preserving NaN) to guard against tiny negative
    // F32 rounding in `E[X^2] - E[X]^2`, keeping `den_cs >= C2 > 0`.
    let var = |p: &Tensor, slot: usize, mu_sq: &Tensor| {
        clamp_nonneg_preserve_nan(&p.narrow(1, slot * c, c)?.sub(mu_sq)?)
    };
    let sigma_x_sq = var(&pooled_x, 2, &mu_x_sq)?;
    let sigma_d_sq = var(&pooled_x, 3, &mu_d_sq)?;
    let sigma_y_sq = var(&pooled_y, 1, &mu_y_sq)?;

    let one_minus_l = mu_d_sq.div(&mu_x_sq.add(&mu_y_sq)?.add_scalar(SSIM_C1)?)?;
    let one_minus_cs = sigma_d_sq.div(&sigma_x_sq.add(&sigma_y_sq)?.add_scalar(SSIM_C2)?)?;
    Ok(one_minus_l.add(&one_minus_cs)?.sub(&one_minus_l.mul(&one_minus_cs)?)?.mean_all()?)
}

/// Convert pixel MSE in `[0, 1]` to PSNR in dB, capped at `100.0` dB.
///
/// Propagates `f32::NAN` for non-finite MSE so callers never mistake a diverged run for `0.0 dB`.
#[inline]
pub(crate) fn mse_to_psnr(mse: f32) -> f32 {
    if !mse.is_finite() {
        return f32::NAN;
    }
    if mse <= 1e-10 { MAX_VAE_PSNR_DB } else { (-10.0 * mse.log10()).min(MAX_VAE_PSNR_DB) }
}
