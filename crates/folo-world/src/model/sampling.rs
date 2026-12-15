//! Exact reuse at two different scopes in a single ODE solve. Neither scope lives on the model.

use folo_core::Tensor;
use folo_nn::{Conv2d, Forward};

use super::{CondEmbed, match_dtype};
use crate::error::Result;

/// Fixed for one environment step, including both branches of classifier-free guidance.
#[derive(Default)]
pub(crate) struct SolveCache {
    tau: Option<Tensor>,
    action: [Option<Tensor>; 2],
    residual: Option<Tensor>,
}

/// Shared only by the conditioned and null branches at the *same* (x, t).
/// In particular, two Heun evaluations at the same t can have different x.
#[derive(Default)]
pub(crate) struct EvaluationCache {
    time_noise: Option<Tensor>,
    stem: Option<Tensor>,
    denom: Option<Tensor>,
}

/// Inputs to [`super::WorldModel::predict_velocity_for_sampling`]. The sampler owns the
/// scratch space so replay, fork and subsequent solves always use fresh conditioning.
pub struct VelocityRequest<'a> {
    /// Current noisy frame.
    pub x_t: &'a Tensor,
    /// Stacked context frames.
    pub context: &'a Tensor,
    /// Flow time.
    pub t: &'a Tensor,
    /// Context noise level.
    pub tau: &'a Tensor,
    /// Action or action history for this branch.
    pub action: &'a Tensor,
    /// Incoming memory, fixed throughout the solve.
    pub memory: Option<&'a Tensor>,
    /// Whether to return reward and done predictions, if available.
    pub need_heads: bool,
    pub(crate) null: bool,
    pub(crate) solve: Option<&'a mut SolveCache>,
    pub(crate) pair: Option<&'a mut EvaluationCache>,
}

fn reuse(slot: Option<&mut Option<Tensor>>, compute: impl FnOnce() -> Result<Tensor>) -> Result<Tensor> {
    match slot {
        None => compute(),
        Some(Some(value)) => Ok(value.clone()),
        Some(slot) => Ok(slot.insert(compute()?).clone()),
    }
}

impl<'a> VelocityRequest<'a> {
    // Direct calls (including training) retain the complete autograd graph, without sharing.
    pub(super) fn single(
        x_t: &'a Tensor,
        context: &'a Tensor,
        t: &'a Tensor,
        tau: &'a Tensor,
        action: &'a Tensor,
        memory: Option<&'a Tensor>,
    ) -> Self {
        Self { x_t, context, t, tau, action, memory, need_heads: true, null: false, solve: None, pair: None }
    }

    pub(super) fn condition(&mut self, embed: &CondEmbed, batch: usize) -> Result<Tensor> {
        let Some(cache) = &mut self.solve else {
            return embed.forward(self.t, self.tau, self.action, batch);
        };
        // Preserve (time + tau) + action exactly, including intermediate rounding.
        let time_noise = reuse(self.pair.as_mut().map(|c| &mut c.time_noise), || {
            let ht = embed.encode_time(self.t)?;
            let hu = reuse(Some(&mut cache.tau), || embed.encode_tau(self.tau))?;
            Ok(ht.add(&match_dtype(&hu, ht.dtype())?)?)
        })?;
        let ha = reuse(Some(&mut cache.action[usize::from(self.null)]), || {
            embed.action.forward(self.action, batch)
        })?;
        embed.fuse(&time_noise, &ha)
    }

    pub(super) fn stem(&mut self, conv: &Conv2d) -> Result<Tensor> {
        reuse(self.pair.as_mut().map(|c| &mut c.stem), || {
            let ctx = match_dtype(self.context, self.x_t.dtype())?;
            Ok(conv.forward(&Tensor::cat(&[self.x_t.clone(), ctx], 1)?)?)
        })
    }

    /// x1_hat = (1 - tau) * c_last + delta, v = (x1_hat - x_t) / max(1 - t, 0.05).
    pub(super) fn velocity(&mut self, delta: &Tensor, context_len: usize) -> Result<Tensor> {
        let (b, c_z, _, _) = self.x_t.dims4()?;
        let dt = delta.dtype();
        let base = reuse(self.solve.as_mut().map(|c| &mut c.residual), || {
            let last = match_dtype(&self.context.narrow(1, c_z * (context_len - 1), c_z)?, dt)?;
            let keep = match_dtype(&self.tau.reshape([b, 1, 1, 1])?.rsub_scalar(1.0)?, dt)?;
            Ok(last.mul(&keep)?)
        })?;
        let denom = reuse(self.pair.as_mut().map(|c| &mut c.denom), || {
            match_dtype(&self.t.reshape([b, 1, 1, 1])?.rsub_scalar(1.0)?.maximum_scalar(0.05)?, dt)
        })?;
        Ok(base.add(delta)?.sub(&match_dtype(self.x_t, dt)?)?.div(&denom)?)
    }
}
