//! Reconstruction + spatial-gradient edge + KL divergence objective for [`super::WorldVae`].

use folo_core::{DType, Device, Tensor, with_autocast};
use serde::{Deserialize, Serialize};

use crate::error::{Result, WorldError};

/// Maximum PSNR reported in dB when MSE approaches zero.
const MAX_VAE_PSNR_DB: f32 = 100.0;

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
    /// Weight on `KL(q(z|x) || N(0, I))` averaged per latent element (`>= 0.0`).
    pub kl_weight: f32,
    /// Smoothing epsilon for Charbonnier L1 `sqrt(diff^2 + eps^2) - eps` (`> 0.0`).
    pub charbonnier_eps: f32,
}

impl Default for VaeLossConfig {
    fn default() -> Self {
        Self { l1_weight: 1.0, mse_weight: 1.0, grad_weight: 0.5, kl_weight: 1e-5, charbonnier_eps: 1e-3 }
    }
}

impl VaeLossConfig {
    /// Validate every loss weight and smoothing epsilon.
    pub fn validate(&self) -> Result<()> {
        for (name, w) in [
            ("l1_weight", self.l1_weight),
            ("mse_weight", self.mse_weight),
            ("grad_weight", self.grad_weight),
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
        if self.l1_weight == 0.0 && self.mse_weight == 0.0 && self.grad_weight == 0.0 && self.kl_weight == 0.0
        {
            return Err(WorldError::Invalid("VaeLossConfig: at least one loss weight must be > 0.0".into()));
        }
        Ok(())
    }
}

/// Differentiable VAE training loss and scalar component breakdown.
#[derive(Debug, Clone)]
pub struct VaeLoss {
    /// Scalar differentiable total loss (`w_l1 * l1 + w_mse * mse + w_grad * grad + w_kl * kl`).
    pub total: Tensor,
    /// Mean Charbonnier L1 reconstruction loss.
    pub l1: f32,
    /// Mean squared pixel error in `[0, 1]`.
    pub mse: f32,
    /// Mean spatial-gradient (`dx`/`dy`) Charbonnier edge loss.
    pub grad: f32,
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
            add_term(&kl_t, cfg.kl_weight)?;

            let total =
                total.ok_or_else(|| WorldError::Invalid("VaeLoss produced no active terms".into()))?;

            // Single packed GPU->CPU readback for all scalar breakdown values (avoids 5 separate syncs).
            let mut packed = Vec::with_capacity(5);
            packed.push(l1_t.detach().reshape([1])?);
            packed.push(mse_t.detach().reshape([1])?);
            packed.push(kl_t.detach().reshape([1])?);
            packed.push(total.detach().reshape([1])?);
            if let Some(ref gt) = grad_t {
                packed.push(gt.detach().reshape([1])?);
            }
            let vals = Tensor::cat(&packed, 0)?.to_device(Device::Cpu)?.to_vec::<f32>()?;
            let (l1, mse, kl, total_value) = (vals[0], vals[1], vals[2], vals[3]);
            let grad = if grad_t.is_some() { vals[4] } else { 0.0 };
            let psnr = mse_to_psnr(mse);
            Ok(Self { total, l1, mse, grad, kl, total_value, psnr })
        })
    }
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
