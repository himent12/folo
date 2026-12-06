//! Reconstruction + spatial-gradient + patch SSIM + Laplacian sharpness + KL divergence objective
//! for [`super::WorldVae`].

use folo_core::{DType, Device, Tensor, with_autocast};
use serde::{Deserialize, Serialize};

use crate::error::{Result, WorldError};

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
        for (name, w) in [
            ("l1_weight", self.l1_weight),
            ("mse_weight", self.mse_weight),
            ("grad_weight", self.grad_weight),
            ("ssim_weight", self.ssim_weight),
            ("laplacian_weight", self.laplacian_weight),
            ("kl_weight", self.kl_weight),
        ] {
            if !w.is_finite() || w < 0.0 {
                return Err(WorldError::Invalid(format!(
                    "VaeLossConfig::{name} must be finite and >= 0.0, got {w}"
                )));
            }
        }
        if !self.charbonnier_eps.is_finite() || self.charbonnier_eps <= 0.0 {
            return Err(WorldError::Invalid(format!(
                "VaeLossConfig::charbonnier_eps must be finite and > 0.0, got {}",
                self.charbonnier_eps
            )));
        }
        if self.l1_weight == 0.0
            && self.mse_weight == 0.0
            && self.grad_weight == 0.0
            && self.ssim_weight == 0.0
            && self.laplacian_weight == 0.0
            && self.kl_weight == 0.0
        {
            return Err(WorldError::Invalid("VaeLossConfig: at least one loss weight must be > 0.0".into()));
        }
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
        cfg.validate()?;
        let (_, _, h, w) = recon.dims4().map_err(|_| {
            WorldError::Invalid(format!("VaeLoss: recon must be [B, 3, H, W], got {:?}", recon.dims()))
        })?;
        if recon.dims() != target.dims() {
            return Err(WorldError::Invalid(format!(
                "VaeLoss: recon {:?} and target {:?} shapes differ",
                recon.dims(),
                target.dims()
            )));
        }
        if mu.dims() != logvar.dims() {
            return Err(WorldError::Invalid(format!(
                "VaeLoss: mu {:?} and logvar {:?} shapes differ",
                mu.dims(),
                logvar.dims()
            )));
        }

        with_autocast(false, || -> Result<Self> {
            let recon_f32 = to_f32(recon)?;
            let target_f32 = to_f32(target)?;
            let mu_f32 = to_f32(mu)?;
            let logvar_f32 = to_f32(logvar)?;
            let eps = cfg.charbonnier_eps;
            let eps_sq = eps * eps;

            let diff = recon_f32.sub(&target_f32)?;
            let sq = diff.square()?;
            let mse_t = sq.mean_all()?;
            let l1_t = sq.add_scalar(eps_sq)?.sqrt()?.sub_scalar(eps)?.mean_all()?;

            let grad_t = if cfg.grad_weight > 0.0 && h >= 2 && w >= 2 {
                let pred_dx = recon_f32.narrow(3, 1, w - 1)?.sub(&recon_f32.narrow(3, 0, w - 1)?)?;
                let tgt_dx = target_f32.narrow(3, 1, w - 1)?.sub(&target_f32.narrow(3, 0, w - 1)?)?;
                let pred_dy = recon_f32.narrow(2, 1, h - 1)?.sub(&recon_f32.narrow(2, 0, h - 1)?)?;
                let tgt_dy = target_f32.narrow(2, 1, h - 1)?.sub(&target_f32.narrow(2, 0, h - 1)?)?;

                let dx_l = pred_dx
                    .sub(&tgt_dx)?
                    .square()?
                    .add_scalar(eps_sq)?
                    .sqrt()?
                    .sub_scalar(eps)?
                    .mean_all()?;
                let dy_l = pred_dy
                    .sub(&tgt_dy)?
                    .square()?
                    .add_scalar(eps_sq)?
                    .sqrt()?
                    .sub_scalar(eps)?
                    .mean_all()?;
                Some(dx_l.add(&dy_l)?.mul_scalar(0.5)?)
            } else {
                None
            };

            let ssim_t = if cfg.ssim_weight > 0.0 && h >= 3 && w >= 3 {
                Some(compute_patch_ssim_loss(&recon_f32, &target_f32, &diff, &sq, h, w)?)
            } else {
                None
            };

            let laplacian_t = if cfg.laplacian_weight > 0.0 && h >= 3 && w >= 3 {
                let d2x = diff
                    .narrow(3, 2, w - 2)?
                    .sub(&diff.narrow(3, 1, w - 2)?.mul_scalar(2.0)?)?
                    .add(&diff.narrow(3, 0, w - 2)?)?;
                let d2y = diff
                    .narrow(2, 2, h - 2)?
                    .sub(&diff.narrow(2, 1, h - 2)?.mul_scalar(2.0)?)?
                    .add(&diff.narrow(2, 0, h - 2)?)?;

                let d2x_l = d2x.square()?.add_scalar(eps_sq)?.sqrt()?.sub_scalar(eps)?.mean_all()?;
                let d2y_l = d2y.square()?.add_scalar(eps_sq)?.sqrt()?.sub_scalar(eps)?.mean_all()?;
                Some(d2x_l.add(&d2y_l)?.mul_scalar(0.5)?)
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
            let mut add_term = |term: &Tensor, weight: f32| -> Result<()> {
                if weight <= 0.0 {
                    return Ok(());
                }
                let scaled =
                    if (weight - 1.0).abs() > 1e-7 { term.mul_scalar(weight)? } else { term.clone() };
                total = Some(match total.take() {
                    Some(acc) => acc.add(&scaled)?,
                    None => scaled,
                });
                Ok(())
            };
            add_term(&l1_t, cfg.l1_weight)?;
            add_term(&mse_t, cfg.mse_weight)?;
            if let Some(ref gt) = grad_t {
                add_term(gt, cfg.grad_weight)?;
            }
            if let Some(ref st) = ssim_t {
                add_term(st, cfg.ssim_weight)?;
            }
            if let Some(ref lt) = laplacian_t {
                add_term(lt, cfg.laplacian_weight)?;
            }
            add_term(&kl_t, cfg.kl_weight)?;

            let total =
                total.ok_or_else(|| WorldError::Invalid("VaeLoss produced no active terms".into()))?;

            // Single packed GPU->CPU readback for all scalar breakdown values (avoids extra syncs).
            let mut packed = Vec::with_capacity(7);
            packed.push(l1_t.detach().reshape([1])?);
            packed.push(mse_t.detach().reshape([1])?);
            packed.push(kl_t.detach().reshape([1])?);
            packed.push(total.detach().reshape([1])?);
            let grad_idx = if let Some(ref gt) = grad_t {
                let idx = packed.len();
                packed.push(gt.detach().reshape([1])?);
                Some(idx)
            } else {
                None
            };
            let ssim_idx = if let Some(ref st) = ssim_t {
                let idx = packed.len();
                packed.push(st.detach().reshape([1])?);
                Some(idx)
            } else {
                None
            };
            let lap_idx = if let Some(ref lt) = laplacian_t {
                let idx = packed.len();
                packed.push(lt.detach().reshape([1])?);
                Some(idx)
            } else {
                None
            };
            let vals = Tensor::cat(&packed, 0)?.to_device(Device::Cpu)?.to_vec::<f32>()?;
            let (l1, mse, kl, total_value) = (vals[0], vals[1], vals[2], vals[3]);
            let grad = grad_idx.map_or(0.0, |i| vals[i]);
            let ssim_loss = ssim_idx.map_or(0.0, |i| vals[i]);
            let laplacian = lap_idx.map_or(0.0, |i| vals[i]);
            let psnr = mse_to_psnr(mse);
            Ok(Self { total, l1, mse, grad, ssim_loss, laplacian, kl, total_value, psnr })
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
    let k = if h >= 5 && w >= 5 { 5 } else { 3 };
    let c = recon.dims()[1];
    let recon_sq = recon.square()?;
    let target_sq = target.square()?;

    // Pack the 4 differentiable channels separately from the 2 target channels so GPU/CPU execute
    // only 2 `avg_pool2d` dispatches in forward and skip pooling backward on non-grad `target`.
    let pooled_x = Tensor::cat(&[recon, diff, &recon_sq, diff_sq], 1)?.avg_pool2d(k, 1, 0)?;
    let pooled_y = Tensor::cat(&[target, &target_sq], 1)?.avg_pool2d(k, 1, 0)?;

    let mu_x = pooled_x.narrow(1, 0, c)?;
    let mu_d = pooled_x.narrow(1, c, c)?;
    let ex2 = pooled_x.narrow(1, 2 * c, c)?;
    let ed2 = pooled_x.narrow(1, 3 * c, c)?;
    let mu_y = pooled_y.narrow(1, 0, c)?;
    let ey2 = pooled_y.narrow(1, c, c)?;

    let mu_x_sq = mu_x.square()?;
    let mu_y_sq = mu_y.square()?;
    let mu_d_sq = mu_d.square()?;

    // Clamp empirical local variances to >= 0.0 (preserving NaN) to guard against tiny negative
    // F32 rounding in `E[X^2] - E[X]^2`, keeping `den_cs >= C2 > 0`.
    let sigma_x_sq = clamp_nonneg_preserve_nan(&ex2.sub(&mu_x_sq)?)?;
    let sigma_y_sq = clamp_nonneg_preserve_nan(&ey2.sub(&mu_y_sq)?)?;
    let sigma_d_sq = clamp_nonneg_preserve_nan(&ed2.sub(&mu_d_sq)?)?;

    let den_lum = mu_x_sq.add(&mu_y_sq)?.add_scalar(SSIM_C1)?;
    let den_cs = sigma_x_sq.add(&sigma_y_sq)?.add_scalar(SSIM_C2)?;
    let one_minus_l = mu_d_sq.div(&den_lum)?;
    let one_minus_cs = sigma_d_sq.div(&den_cs)?;

    let one_minus_ssim = one_minus_l.add(&one_minus_cs)?.sub(&one_minus_l.mul(&one_minus_cs)?)?;
    Ok(one_minus_ssim.mean_all()?)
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

fn to_f32(t: &Tensor) -> Result<Tensor> {
    if t.dtype() == DType::F32 { Ok(t.clone()) } else { Ok(t.to_dtype(DType::F32)?) }
}
