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
use folo_core::{DType, Tensor, no_grad, with_autocast};

use super::{ConsistencyInputs, ConsistencySlice, lerp_x_t};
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
    invalid_if!(
        u_mt.dims() != u_rm.dims(),
        "split_meanflow_target: u_mt shape {:?} != u_rm shape {:?}",
        u_mt.dims(),
        u_rm.dims()
    );
    for (name, v) in [("r", r), ("m", m), ("t", t)] {
        invalid_if!(
            v.dims() != [b],
            "split_meanflow_target: {name} must have shape [{b}], got {:?}",
            v.dims()
        );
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
pub(super) fn compute_meanflow_predictions<W: WorldModel + ?Sized>(
    student: &W,
    teacher: &W,
    inputs: &ConsistencyInputs<'_>,
    batch_fraction: f32,
    split_ratio: f32,
    rng: &mut Rng,
) -> Result<(Tensor, Tensor)> {
    let sub = ConsistencySlice::slice(inputs, batch_fraction)?;
    let (r, m, t, dt1_4d, z_r) =
        with_autocast(false, || -> Result<(Tensor, Tensor, Tensor, Tensor, Tensor)> {
            let max_r = MEANFLOW_MAX_T - MEANFLOW_MIN_SPAN;
            // Squaring uniform draws concentrates `r` near 0 so 1-NFE and 2-NFE rollout starts receive
            // dense supervision while still spanning the entire `[0, 0.90]` range.
            let r = Tensor::rand_uniform_on([sub.k], 0.0, 1.0, DType::F32, inputs.device, rng)?
                .square()?
                .mul_scalar(max_r)?;
            let u_span = Tensor::rand_uniform_on([sub.k], 0.0, 1.0, DType::F32, inputs.device, rng)?;
            let span = u_span.mul(&r.rsub_scalar(max_r)?)?.add_scalar(MEANFLOW_MIN_SPAN)?;
            let t = r.add(&span)?;
            let lambda = if (split_ratio - 0.5).abs() <= 1e-6 {
                Tensor::full_with([sub.k], 0.5, DType::F32, inputs.device)?
            } else {
                Tensor::rand_uniform_on(
                    [sub.k],
                    split_ratio,
                    1.0 - split_ratio,
                    DType::F32,
                    inputs.device,
                    rng,
                )?
            };
            let dt1 = lambda.mul(&span)?;
            let m = r.add(&dt1)?;
            let (z_r, _) = lerp_x_t(&sub.z0, &sub.x1, &r, sub.k)?;
            Ok((r, m, t, dt1.reshape([sub.k, 1, 1, 1])?, z_r))
        })?;
    sub.eval_two_step(
        student,
        teacher,
        &z_r,
        &r,
        |u1| Ok((z_r.add(&u1.mul(&dt1_4d)?)?, m.clone())),
        |u_rm, u_mt| split_meanflow_target(u_rm, u_mt, &r, &m, &t),
    )
}
