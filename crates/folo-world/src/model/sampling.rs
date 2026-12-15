//! Exact reuse within one ODE solve. The trajectory stays sequential. The small
//! action/time path can run ahead of it, and a CFG pair can share a batch.

use std::collections::HashMap;
use std::collections::hash_map::Entry;

use folo_core::{Tensor, TensorId};
use folo_nn::{AdaLNZero, AdaLNZeroMod, Conv2d, FiLM, Forward};

use super::{
    CondEmbed, DiTWorldModel, FlowWorldModel, SpatialMemoryCell, VelocityOutput, WorldModel, match_dtype,
};
use crate::WorldScale;
use crate::error::Result;

/// Fixed for one environment step, including both branches of classifier-free guidance.
#[derive(Default)]
pub(crate) struct SolveCache {
    tau: Option<Tensor>,
    action: [Option<Tensor>; 2],
    residual: Option<Tensor>,
    grid: Option<ConditionGrid>,
}

/// All (flow time, action) combinations for one short single-stream solve.
/// Rows are time-major, conditioned first within each pair. Only the small
/// conditioning path is independent of the ODE trajectory.
struct ConditionGrid {
    cond: Tensor,
    lanes: usize,
    // Each projection in a native backbone owns a distinct weight. Key by
    // identity so even equal-width layers cannot reuse each other's parameters.
    films: HashMap<TensorId, (Tensor, Tensor)>,
    norms: HashMap<TensorId, AdaLNZeroMod>,
}

impl ConditionGrid {
    fn rows(&self, stage: usize, x: &Tensor) -> Result<Tensor> {
        Ok(x.narrow(0, stage * self.lanes, self.lanes)?)
    }

    fn film(&mut self, stage: usize, film: &FiLM) -> Result<(Tensor, Tensor)> {
        let id = film.proj.weight.id();
        if let Entry::Vacant(slot) = self.films.entry(id) {
            slot.insert(film.project(&self.cond)?);
        }
        let (scale, shift) = &self.films[&id];
        Ok((self.rows(stage, scale)?, self.rows(stage, shift)?))
    }

    fn norm(&mut self, stage: usize, norm: &AdaLNZero) -> Result<AdaLNZeroMod> {
        let id = norm.proj.weight.id();
        if let Entry::Vacant(slot) = self.norms.entry(id) {
            slot.insert(norm.forward(&self.cond)?);
        }
        let m = &self.norms[&id];
        Ok(AdaLNZeroMod {
            shift_msa: self.rows(stage, &m.shift_msa)?,
            scale_msa: self.rows(stage, &m.scale_msa)?,
            gate_msa: self.rows(stage, &m.gate_msa)?,
            shift_mlp: self.rows(stage, &m.shift_mlp)?,
            scale_mlp: self.rows(stage, &m.scale_mlp)?,
            gate_mlp: self.rows(stage, &m.gate_mlp)?,
        })
    }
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
    /// Keep paired execution on tested interactive geometries. Changing the
    /// batch can change split-K convolution reductions on other UNet grids.
    pub(crate) fn can_pair(&self, h: usize, w: usize) -> bool {
        match self {
            Self::Unet(m) => {
                (h, w) == (64, 64) && m.config().scale == WorldScale::Nano && m.format_spec() >= 2
            }
            Self::Dit(m) => {
                let cfg = m.dit_config();
                // Also bound the doubled patch projection and attention workspace.
                cfg.patch_size <= 4
                    && cfg.embed_dim <= 512
                    && (h / cfg.patch_size).saturating_mul(w / cfg.patch_size) <= 256
            }
        }
    }

    /// Evaluate C[t,g] = MLP((T[t] + U[tau]) + A[g]) for the whole solve.
    /// Keep the action encoders separate: a continuous null action carries an
    /// explicit presence flag even when the caller omitted the real one.
    pub(crate) fn prepare(
        &self,
        cache: &mut SolveCache,
        times: &[Tensor],
        tau: &Tensor,
        action: &Tensor,
        null: Option<&Tensor>,
    ) -> Result<()> {
        let embed = match self {
            Self::Unet(m) => &m.cond_embed,
            Self::Dit(m) => &m.cond_embed,
        };
        let time = embed.encode_time(&Tensor::cat(times, 0)?)?;
        let noise = match_dtype(&embed.encode_tau(tau)?, time.dtype())?;
        let real = embed.action.forward(action, 1)?;
        let actions = match null {
            Some(a) => Tensor::cat(&[real, embed.action.forward(a, 1)?], 0)?,
            None => real,
        };
        let cond = embed.fuse(&time.add(&noise)?.unsqueeze(1)?, &actions)?.flatten(0, 1)?;
        cache.grid = Some(ConditionGrid {
            cond,
            lanes: actions.dims()[0],
            films: HashMap::new(),
            norms: HashMap::new(),
        });
        Ok(())
    }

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

/// Internal inputs for one evaluation or one serial branch. The caller owns both caches.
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
    /// Row in the table of unique solver stages (Heun reuses the next row).
    pub(crate) stage: usize,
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
        Self {
            x_t,
            context,
            t,
            tau,
            action,
            stage: 0,
            memory,
            need_heads: true,
            null: false,
            solve: None,
            pair: None,
        }
    }

    pub(super) fn paired(&self) -> bool {
        self.solve.as_ref().and_then(|s| s.grid.as_ref()).is_some_and(|g| g.lanes == 2)
    }

    // Run the small spatial cell at its original batch width to preserve
    // split-K reduction order. Both lanes read the *same* incoming memory.
    pub(super) fn memory_step(
        &self,
        cell: &SpatialMemoryCell,
        x: &Tensor,
        h: &Tensor,
    ) -> Result<(Tensor, Tensor)> {
        if !self.paired() {
            return cell.forward(x, h);
        }
        let (cond, memory) = cell.forward(&x.narrow(0, 0, 1)?, h)?;
        let (null, _) = cell.forward(&x.narrow(0, 1, 1)?, h)?;
        Ok((Tensor::cat(&[cond, null], 0)?, memory))
    }

    pub(super) fn expand(&self, x: Tensor) -> Result<Tensor> {
        if self.paired() { Ok(Tensor::cat(&[x.clone(), x], 0)?) } else { Ok(x) }
    }

    pub(super) fn film(&mut self, layer: &FiLM, cond: &Tensor) -> Result<(Tensor, Tensor)> {
        match self.solve.as_mut().and_then(|s| s.grid.as_mut()) {
            Some(g) => g.film(self.stage, layer),
            None => Ok(layer.project(cond)?),
        }
    }

    pub(super) fn norm(&mut self, layer: &AdaLNZero, cond: &Tensor) -> Result<AdaLNZeroMod> {
        match self.solve.as_mut().and_then(|s| s.grid.as_mut()) {
            Some(g) => g.norm(self.stage, layer),
            None => Ok(layer.forward(cond)?),
        }
    }

    pub(super) fn condition(&mut self, embed: &CondEmbed, batch: usize) -> Result<Tensor> {
        let Some(cache) = &mut self.solve else {
            return embed.forward(self.t, self.tau, self.action, batch);
        };
        if let Some(grid) = &cache.grid {
            return grid.rows(self.stage, &grid.cond);
        }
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
    fn time_major_rows_keep_each_action_and_projection_distinct() -> Result<()> {
        // Exercise the GPU layout on CPU-only CI. A repeated, out-of-order
        // lookup must neither advance a cursor nor overwrite a different layer.
        let _guard = no_grad();
        let mut rng = Rng::seed(31);
        let cfg = WorldModelConfig::new(
            WorldScale::TinyTest,
            [8, 8],
            2,
            WorldActionConfig::Discrete { num_actions: 3 },
        );
        let model = FlowWorldModel::new(cfg, &mut rng)?;
        let real = Tensor::from_slice(&[1u32, 2], [1, 2])?;
        let null = Tensor::from_slice(&[3u32, 3], [1, 2])?;
        let tau = Tensor::from_slice(&[0.12f32], [1])?;
        let times = [0.0f32, 0.25, 0.5].map(|t| Tensor::from_slice(&[t], [1]).unwrap());
        let mut cache = SolveCache::default();
        NativeSampler::Unet(&model).prepare(&mut cache, &times, &tau, &real, Some(&null))?;
        let grid = cache.grid.as_mut().unwrap();
        let dim = grid.cond.dims()[1];
        let layers = [FiLM::new(dim, 8)?, FiLM::new(dim, 8)?];
        for layer in &layers {
            layer.proj.weight.copy_from(&Tensor::randn([16, dim], 0., 0.1, &mut rng))?;
        }
        for stage in [2, 0, 1, 2] {
            for (lane, action) in [&real, &null].into_iter().enumerate() {
                let cond = model.cond_embed.forward(&times[stage], &tau, action, 1)?;
                for layer in &layers {
                    let (scale, shift) = grid.film(stage, layer)?;
                    let (s, b) = layer.project(&cond)?;
                    for (rows, expected) in [(scale, s), (shift, b)] {
                        let got = rows.narrow(0, lane, 1)?.to_vec::<f32>()?;
                        for (x, y) in got.into_iter().zip(expected.to_vec::<f32>()?) {
                            assert!((x - y).abs() < 1e-5, "stage {stage} lane {lane}: {x} vs {y}");
                        }
                    }
                }
            }
        }
        assert_eq!(grid.films.len(), layers.len());
        Ok(())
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
