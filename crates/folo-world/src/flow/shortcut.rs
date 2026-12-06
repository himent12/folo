//! Zero-sync on-device Rectified-Flow Self-Consistency (Shortcut distillation) and Diffusion
//! Forcing per-frame context noise augmentation helpers.

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad, with_autocast};

use crate::error::{Result, WorldError};
use crate::model::WorldModel;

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
    if !noise_std.is_finite() || noise_std < 0.0 {
        return Err(WorldError::Invalid(format!(
            "context_noise_std must be finite and >= 0.0, got {noise_std}"
        )));
    }
    if context_len == 0 || latent_channels == 0 {
        return Err(WorldError::Invalid(format!(
            "apply_context_noise requires context_len >= 1 and latent_channels >= 1, got ({context_len}, {latent_channels})"
        )));
    }
    let expected_cc = context_len
        .checked_mul(latent_channels)
        .ok_or_else(|| WorldError::Invalid("apply_context_noise: channel count overflow".into()))?;
    let (b, cc, h, w) = context.dims4().map_err(|_| {
        WorldError::Invalid(format!(
            "apply_context_noise: context must be [B, {expected_cc}, H, W], got {:?}",
            context.dims()
        ))
    })?;
    if cc != expected_cc {
        return Err(WorldError::Invalid(format!(
            "apply_context_noise: context channels {cc} != context_len ({context_len}) * latent_channels ({latent_channels})"
        )));
    }
    if noise_std == 0.0 {
        return Ok(context.clone());
    }

    let device = context.device();
    let _ng = no_grad();
    with_autocast(false, || -> Result<Tensor> {
        let ctx_f32 =
            if context.dtype() == DType::F32 { context.clone() } else { context.to_dtype(DType::F32)? };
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
#[allow(clippy::too_many_arguments)]
pub(super) fn compute_shortcut_predictions<W: WorldModel + ?Sized>(
    student: &W,
    teacher: &W,
    x1_f32: &Tensor,
    z0: &Tensor,
    ctx_noisy: &Tensor,
    tau_dev: &Tensor,
    action_in: &Tensor,
    memory: Option<&Tensor>,
    batch: usize,
    dt: f32,
    batch_fraction: f32,
    device: Device,
    rng: &mut Rng,
) -> Result<(Tensor, Tensor)> {
    let k = ((batch as f64) * (batch_fraction as f64)).ceil().clamp(1.0, batch as f64) as usize;
    let slice_b = |t: &Tensor| -> Result<Tensor> {
        if k == batch { Ok(t.clone()) } else { Ok(t.narrow(0, 0, k)?.contiguous()?) }
    };

    let x1_sc = slice_b(x1_f32)?;
    let z0_sc = slice_b(z0)?;
    let ctx_sc = slice_b(ctx_noisy)?;
    let tau_sc = slice_b(tau_dev)?;
    let act_sc = slice_b(action_in)?;

    let (t_sc, x_t_sc) = with_autocast(false, || -> Result<(Tensor, Tensor)> {
        // Keep `t_mid = t_sc + dt <= 0.95` so small `dt < 0.05` never enters the models'
        // `max(1 - t, 0.05)` denominator floor, while matching `1 - 2 * dt` for all `dt >= 0.05`.
        let max_t = (1.0f32 - 2.0 * dt).min(0.95 - dt).max(0.0);
        let t_sc = if max_t == 0.0 {
            Tensor::zeros_with([k], DType::F32, device)?
        } else {
            Tensor::rand_uniform_on([k], 0.0, max_t, DType::F32, device, rng)?
        };
        let t_4d = t_sc.reshape([k, 1, 1, 1])?;
        let one_minus = t_4d.rsub_scalar(1.0)?;
        let x_t_sc = one_minus.mul(&z0_sc)?.add(&t_4d.mul(&x1_sc)?)?;
        Ok((t_sc, x_t_sc))
    })?;

    // Teacher two-step integration strictly under `no_grad()` so gradients never enter teacher.
    let v_target = {
        let _ng = no_grad();
        let mem_sc_det = memory.map(|m| slice_b(&m.detach())).transpose()?;
        let out1 = teacher.predict_velocity_with_memory(
            &x_t_sc,
            &ctx_sc,
            &t_sc,
            &tau_sc,
            &act_sc,
            mem_sc_det.as_ref(),
        )?;
        let (v1_f32, x_mid, t_mid) = with_autocast(false, || -> Result<(Tensor, Tensor, Tensor)> {
            let v1 = if out1.velocity.dtype() == DType::F32 {
                out1.velocity
            } else {
                out1.velocity.to_dtype(DType::F32)?
            };
            let x_mid = x_t_sc.add(&v1.mul_scalar(dt)?)?;
            let t_mid = t_sc.add_scalar(dt)?;
            Ok((v1, x_mid, t_mid))
        })?;
        let out2 = teacher.predict_velocity_with_memory(
            &x_mid,
            &ctx_sc,
            &t_mid,
            &tau_sc,
            &act_sc,
            mem_sc_det.as_ref(),
        )?;
        with_autocast(false, || -> Result<Tensor> {
            let v2 = if out2.velocity.dtype() == DType::F32 {
                out2.velocity
            } else {
                out2.velocity.to_dtype(DType::F32)?
            };
            Ok(v1_f32.add(&v2)?.mul_scalar(0.5)?.detach())
        })?
    };

    // Student prediction WITH grad (under caller's active autocast state for AMP F16).
    let mem_sc = memory.map(&slice_b).transpose()?;
    let sc_pred =
        student.predict_velocity_with_memory(&x_t_sc, &ctx_sc, &t_sc, &tau_sc, &act_sc, mem_sc.as_ref())?;
    Ok((sc_pred.velocity, v_target))
}
