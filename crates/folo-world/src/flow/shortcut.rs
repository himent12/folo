//! Zero-sync on-device Rectified-Flow Self-Consistency (Shortcut distillation) and Diffusion
//! Forcing per-frame context noise augmentation helpers.

use folo_core::rng::Rng;
use folo_core::{DType, Tensor, no_grad, with_autocast};

use super::{ConsistencyInputs, ConsistencySlice, lerp_x_t};
use crate::error::{Result, WorldError, check_finite_nonneg_f32};
use crate::model::{WorldModel, match_dtype};

/// Apply Diffusion Forcing independent per-frame zero-mean Gaussian context noise on device with
/// zero host-GPU syncs.
///
/// For each sample `b` and context frame `k` in `0..context_len`, draws an independent noise level
/// `u_{b, k} ~ U[0, 1)` on device via Philox and adds `(u_{b, k} * noise_std) * eps` where
/// `eps ~ N(0, I)`. In pixel space (`!latent_space`), clamps the noisy context to `[-1.0, 1.0]`;
/// in latent space (`latent_space == true`), preserves the unclamped Gaussian latent scale.
///
/// When `noise_std == 0.0`, returns `context.clone()` immediately with zero ops or RNG draws.
pub fn apply_context_noise(
    context: &Tensor,
    context_len: usize,
    latent_channels: usize,
    noise_std: f32,
    latent_space: bool,
    rng: &mut Rng,
) -> Result<Tensor> {
    check_finite_nonneg_f32(noise_std, "context_noise_std")?;
    invalid_if!(
        context_len == 0 || latent_channels == 0,
        "apply_context_noise requires context_len >= 1 and latent_channels >= 1, got ({context_len}, {latent_channels})"
    );
    let expected_cc = context_len
        .checked_mul(latent_channels)
        .ok_or_else(|| WorldError::Invalid("apply_context_noise: channel count overflow".into()))?;
    let (b, cc, h, w) = context.dims4().map_err(|_| {
        WorldError::Invalid(format!(
            "apply_context_noise: context must be [B, {expected_cc}, H, W], got {:?}",
            context.dims()
        ))
    })?;
    invalid_if!(
        cc != expected_cc,
        "apply_context_noise: context channels {cc} != context_len ({context_len}) * latent_channels ({latent_channels})"
    );
    if noise_std == 0.0 {
        return Ok(context.clone());
    }

    let device = context.device();
    let _ng = no_grad();
    with_autocast(false, || -> Result<Tensor> {
        let ctx_f32 = match_dtype(context, DType::F32)?;
        let frame_elems = latent_channels * h * w;
        let frames = b * context_len;
        let ctx_2d = ctx_f32.contiguous()?.reshape([frames, frame_elems])?;
        let u = Tensor::rand_uniform_on([frames, 1], 0.0, 1.0, DType::F32, device, rng)?;
        let sigma = u.mul_scalar(noise_std)?;
        let eps = Tensor::randn_on([frames, frame_elems], 0.0, 1.0, DType::F32, device, rng)?;
        let noisy = ctx_2d.add(&eps.mul(&sigma)?)?.reshape([b, cc, h, w])?;
        if latent_space { Ok(noisy) } else { Ok(noisy.clamp(-1.0, 1.0)?) }
    })
}

/// Evaluate the detached 2-half-step teacher target `0.5 * (v_1 + v_2)` and differentiable student
/// velocity `v_pred` on a deterministic leading `[0..k]` sub-batch slice, entirely on device.
pub(super) fn compute_shortcut_predictions<W: WorldModel + ?Sized>(
    student: &W,
    teacher: &W,
    inputs: &ConsistencyInputs<'_>,
    dt: f32,
    batch_fraction: f32,
    rng: &mut Rng,
) -> Result<(Tensor, Tensor)> {
    let sub = ConsistencySlice::slice(inputs, batch_fraction)?;
    let (t_sc, x_t_sc) = with_autocast(false, || -> Result<(Tensor, Tensor)> {
        // Keep `t_mid = t_sc + dt <= 0.95` so small `dt < 0.05` never enters the models'
        // `max(1 - t, 0.05)` denominator floor, while matching `1 - 2 * dt` for all `dt >= 0.05`.
        let max_t = (1.0f32 - 2.0 * dt).min(0.95 - dt).max(0.0);
        let t_sc = if max_t == 0.0 {
            Tensor::zeros_with([sub.k], DType::F32, inputs.device)?
        } else {
            Tensor::rand_uniform_on([sub.k], 0.0, max_t, DType::F32, inputs.device, rng)?
        };
        let (x_t_sc, _) = lerp_x_t(&sub.z0, &sub.x1, &t_sc, sub.k)?;
        Ok((t_sc, x_t_sc))
    })?;
    sub.eval_two_step(
        student,
        teacher,
        &x_t_sc,
        &t_sc,
        |v1| Ok((x_t_sc.add(&v1.mul_scalar(dt)?)?, t_sc.add_scalar(dt)?)),
        |v1, v2_raw| {
            with_autocast(false, || {
                let v2 = match_dtype(v2_raw, DType::F32)?;
                Ok(v1.add(&v2)?.mul_scalar(0.5)?.detach())
            })
        },
    )
}
