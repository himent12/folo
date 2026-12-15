//! Exact reuse at two different scopes in a single ODE solve. Neither scope lives on the model.

use folo_core::Tensor;
use folo_nn::{Conv2d, Forward};

use super::{CondEmbed, DiTWorldModel, FlowWorldModel, VelocityOutput, match_dtype};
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

/// One fixed backbone borrowed for an entire solver invocation. Branches cannot
/// redirect individual requests or pass an existing cache to a different model.
#[non_exhaustive]
pub enum NativeSampler<'a> {
    /// UNet flow backbone.
    Unet(&'a FlowWorldModel),
    /// Transformer flow backbone.
    Dit(&'a DiTWorldModel),
}

impl NativeSampler<'_> {
    pub(crate) fn predict(&self, req: VelocityRequest<'_>) -> Result<VelocityOutput> {
        #[cfg(test)]
        let null = req.null;
        let output = match self {
            Self::Unet(model) => model.forward_velocity(req),
            Self::Dit(model) => model.forward_velocity(req),
        }?;
        #[cfg(test)]
        tests::record(null, &output);
        Ok(output)
    }
}

/// Internal inputs for one branch. The caller owns both caches.
pub(crate) struct VelocityRequest<'a> {
    /// Current noisy frame.
    pub(crate) x_t: &'a Tensor,
    /// Stacked context frames.
    pub(crate) context: &'a Tensor,
    /// Flow time.
    pub(crate) t: &'a Tensor,
    /// Context noise level.
    pub(crate) tau: &'a Tensor,
    /// Action or action history for this branch.
    pub(crate) action: &'a Tensor,
    /// Incoming memory, fixed throughout the solve.
    pub(crate) memory: Option<&'a Tensor>,
    /// Whether to return reward and done predictions, if available.
    pub(crate) need_heads: bool,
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

    pub(super) fn stem(
        &mut self,
        conv: &Conv2d,
        layout: impl FnOnce(Tensor) -> Result<Tensor>,
    ) -> Result<Tensor> {
        // The null branch is the final consumer. Release the full-resolution
        // activation as soon as the first block has consumed it.
        if self.null
            && let Some(stem) = self.pair.as_mut().and_then(|pair| pair.stem.take())
        {
            return Ok(stem);
        }
        reuse(self.pair.as_mut().map(|c| &mut c.stem), || {
            let ctx = match_dtype(self.context, self.x_t.dtype())?;
            layout(conv.forward(&Tensor::cat(&[self.x_t.clone(), ctx], 1)?)?)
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        OdeSolver, SampleConfig, WorldActionConfig, WorldModelConfig, WorldScale,
        sample_next_frame_from_noise,
    };
    use folo_core::{no_grad, rng::Rng};
    use std::cell::RefCell;

    // Observe real native outputs on the calling test thread only. A full-forward
    // fallback produces no events, so equality alone cannot mask lost reuse.
    type Calls = Vec<(bool, bool, bool)>;
    thread_local!(static CALLS: RefCell<Option<Calls>> = const { RefCell::new(None) });

    pub(super) fn record(null: bool, out: &VelocityOutput) {
        CALLS.with_borrow_mut(|calls| {
            if let Some(calls) = calls {
                calls.push((null, out.reward.is_some(), out.done_logits.is_some()));
            }
        });
    }

    #[test]
    fn only_the_final_conditioned_evaluation_emits_heads() -> Result<()> {
        use OdeSolver::{Euler, Heun, Midpoint};
        let cfg = WorldModelConfig::new(
            WorldScale::TinyTest,
            [8, 8],
            2,
            WorldActionConfig::Discrete { num_actions: 3 },
        )
        .with_reward_done(true);
        let model = FlowWorldModel::new(cfg, &mut Rng::seed(33))?;
        let ctx = Tensor::zeros([1, 6, 8, 8]);
        let action = Tensor::from_slice(&[0u32], [1])?;
        let x = Tensor::zeros([1, 3, 8, 8]);
        let calls = |solver, steps, guided: bool| -> Result<Calls> {
            let cfg = SampleConfig::new(solver, steps).with_cfg_scale(if guided { 1.5 } else { 1.0 });
            CALLS.set(Some(vec![]));
            let result = sample_next_frame_from_noise(&model, &ctx, &action, &x, &cfg)?;
            assert!(result.reward.is_some() && result.done_logits.is_some());
            Ok(CALLS.take().unwrap())
        };
        assert!(calls(Euler, 2, true)?.is_empty(), "autograd must bypass the cache");
        let _guard = no_grad();
        for (solver, steps, evaluations) in
            [(Euler, 1, 1), (Heun, 1, 1), (Euler, 2, 2), (Midpoint, 1, 2), (Heun, 2, 3)]
        {
            for guided in [false, true] {
                let mut expected = Vec::new();
                if evaluations > 1 || guided {
                    for i in 1..=evaluations {
                        expected.push((false, i == evaluations, i == evaluations));
                        if guided {
                            expected.push((true, false, false));
                        }
                    }
                }
                assert_eq!(calls(solver, steps, guided)?, expected, "{solver:?} {steps} guided={guided}");
            }
        }
        Ok(())
    }
}
