//! Zero-sync on-device Split-MeanFlow algebraic interval-splitting consistency objective
//! (`arXiv:2505.13447` + SplitMeanFlow — pure first-order autograd, zero JVP overhead,
//! 100% `wgpu` and `wasm32` compatible).
//!
//! On a deterministic leading `[0..k]` sub-batch slice, samples macro-intervals `[r, t]` with
//! `0 <= r < t <= 0.95` and split midpoint `m = r + lambda * (t - r)`, evaluates the detached
//! teacher on the two sub-intervals `(r, m)` and `(m, t)` along the flow trajectory, and enforces
//! the exact algebraic interval-additivity identity:
//!
//! `u_target(z_r, r, t) = ((m - r) / (t - r)) * u_stop(z_r, r, m) + ((t - m) / (t - r)) * u_stop(z_m, m, t)`
//!
//! directly straightening macro-interval trajectories for sharp 1-NFE and 2-NFE rollouts without
//! changing the model's `v_theta` / `x1`-residual interface or `.folo` format.

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad, with_autocast};

use crate::error::{Result, WorldError};
use crate::model::{WorldModel, match_dtype};

/// Maximum interval endpoint `t <= 0.95`, keeping both `r` and `m` strictly away from
/// `FlowWorldModel`'s `max(1 - t, 0.05)` denominator floor.
pub(crate) const MEANFLOW_MAX_T: f32 = 0.95;

/// Minimum interval length `t - r >= 0.05`, ensuring strictly positive sub-intervals
/// `m - r > 0` and `t - m > 0`.
pub(crate) const MEANFLOW_MIN_SPAN: f32 = 0.05;

/// Compute the detached algebraic interval-additivity Split-MeanFlow target velocity:
///
/// `u_target = ((m - r) / (t - r)) * u_rm + ((t - m) / (t - r)) * u_mt`
///
/// where `r`, `m`, and `t` have shape `[B]` (with `0 <= r < m < t <= 0.95`) and `u_rm`, `u_mt`
/// have shape `[B, C, H, W]`. All arithmetic runs in `F32` with autocast disabled and returns a
/// strictly detached target tensor.
pub fn split_meanflow_target(
    u_rm: &Tensor,
    u_mt: &Tensor,
    r: &Tensor,
    m: &Tensor,
    t: &Tensor,
) -> Result<Tensor> {
    let (b, _, _, _) = u_rm.dims4().map_err(|_| {
        WorldError::Invalid(format!("split_meanflow_target: u_rm must be 4-D, got {:?}", u_rm.dims()))
    })?;
    if u_mt.dims() != u_rm.dims() {
        return Err(WorldError::Invalid(format!(
            "split_meanflow_target: u_mt shape {:?} != u_rm shape {:?}",
            u_mt.dims(),
            u_rm.dims()
        )));
    }
    for (name, v) in [("r", r), ("m", m), ("t", t)] {
        if v.dims() != [b] {
            return Err(WorldError::Invalid(format!(
                "split_meanflow_target: {name} must have shape [{b}], got {:?}",
                v.dims()
            )));
        }
    }
    let _ng = no_grad();
    with_autocast(false, || -> Result<Tensor> {
        let r_f32 = match_dtype(r, DType::F32)?;
        let m_f32 = match_dtype(m, DType::F32)?;
        let t_f32 = match_dtype(t, DType::F32)?;
        let span = t_f32.sub(&r_f32)?;
        let w1 = m_f32.sub(&r_f32)?.div(&span)?.reshape([b, 1, 1, 1])?;
        let w2 = t_f32.sub(&m_f32)?.div(&span)?.reshape([b, 1, 1, 1])?;
        let u1 = match_dtype(u_rm, DType::F32)?;
        let u2 = match_dtype(u_mt, DType::F32)?;
        Ok(u1.mul(&w1)?.add(&u2.mul(&w2)?)?.detach())
    })
}

/// Evaluate the detached Split-MeanFlow interval-additivity teacher target and differentiable
/// student velocity prediction on a deterministic leading `[0..k]` sub-batch slice, entirely on
/// device with zero host-GPU syncs.
#[allow(clippy::too_many_arguments)]
pub(super) fn compute_meanflow_predictions<W: WorldModel + ?Sized>(
    student: &W,
    teacher: &W,
    x1_f32: &Tensor,
    z0: &Tensor,
    ctx_noisy: &Tensor,
    tau_dev: &Tensor,
    action_in: &Tensor,
    memory: Option<&Tensor>,
    batch: usize,
    batch_fraction: f32,
    split_ratio: f32,
    device: Device,
    rng: &mut Rng,
) -> Result<(Tensor, Tensor)> {
    let k = ((batch as f64) * (batch_fraction as f64)).ceil().clamp(1.0, batch as f64) as usize;
    let slice_b = |t: &Tensor| -> Result<Tensor> {
        if k == batch { Ok(t.clone()) } else { Ok(t.narrow(0, 0, k)?.contiguous()?) }
    };

    let x1_mf = slice_b(x1_f32)?;
    let z0_mf = slice_b(z0)?;
    let ctx_mf = slice_b(ctx_noisy)?;
    let tau_mf = slice_b(tau_dev)?;
    let act_mf = slice_b(action_in)?;

    let (r, m, t, dt1_4d, z_r) =
        with_autocast(false, || -> Result<(Tensor, Tensor, Tensor, Tensor, Tensor)> {
            let max_r = MEANFLOW_MAX_T - MEANFLOW_MIN_SPAN;
            // Squaring uniform draws concentrates `r` near 0 so 1-NFE and 2-NFE rollout starts receive
            // dense supervision while still spanning the entire `[0, 0.90]` range.
            let u_r = Tensor::rand_uniform_on([k], 0.0, 1.0, DType::F32, device, rng)?;
            let r = u_r.square()?.mul_scalar(max_r)?;

            let u_span = Tensor::rand_uniform_on([k], 0.0, 1.0, DType::F32, device, rng)?;
            let avail = r.rsub_scalar(max_r)?;
            let span = u_span.mul(&avail)?.add_scalar(MEANFLOW_MIN_SPAN)?;
            let t = r.add(&span)?;

            let lambda = if (split_ratio - 0.5).abs() <= 1e-6 {
                Tensor::full_with([k], 0.5, DType::F32, device)?
            } else {
                Tensor::rand_uniform_on([k], split_ratio, 1.0 - split_ratio, DType::F32, device, rng)?
            };
            let dt1 = lambda.mul(&span)?;
            let m = r.add(&dt1)?;

            let r_4d = r.reshape([k, 1, 1, 1])?;
            let one_minus_r = r_4d.rsub_scalar(1.0)?;
            let z_r = one_minus_r.mul(&z0_mf)?.add(&r_4d.mul(&x1_mf)?)?;
            let dt1_4d = dt1.reshape([k, 1, 1, 1])?;
            Ok((r, m, t, dt1_4d, z_r))
        })?;

    // Detached teacher evaluates sub-intervals `(r, m)` and `(m, t)` under `no_grad()`.
    let u_target = {
        let _ng = no_grad();
        let mem_mf_det = memory.map(|mem| slice_b(&mem.detach())).transpose()?;
        let out_rm =
            teacher.predict_velocity_with_memory(&z_r, &ctx_mf, &r, &tau_mf, &act_mf, mem_mf_det.as_ref())?;
        let (u_rm, z_m) = with_autocast(false, || -> Result<(Tensor, Tensor)> {
            let u1 = match_dtype(&out_rm.velocity, DType::F32)?;
            let zm = z_r.add(&u1.mul(&dt1_4d)?)?;
            Ok((u1, zm))
        })?;
        let out_mt =
            teacher.predict_velocity_with_memory(&z_m, &ctx_mf, &m, &tau_mf, &act_mf, mem_mf_det.as_ref())?;
        split_meanflow_target(&u_rm, &out_mt.velocity, &r, &m, &t)?
    };

    // Differentiable student evaluation on the macro-interval `(z_r, r)` (respects active AMP).
    let mem_mf = memory.map(&slice_b).transpose()?;
    let mf_pred =
        student.predict_velocity_with_memory(&z_r, &ctx_mf, &r, &tau_mf, &act_mf, mem_mf.as_ref())?;
    Ok((mf_pred.velocity, u_target))
}
