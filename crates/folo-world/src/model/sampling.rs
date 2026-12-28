//! Exact reuse within one ODE solve. The trajectory stays sequential. The small
//! action/time path can run ahead of it. Two GPU lanes can carry CFG branches
//! or independent trajectories with opposite initial noise.

use std::collections::HashMap;
use std::collections::hash_map::Entry;

use folo_core::{Tensor, TensorId};
use folo_nn::{AdaLNZero, AdaLNZeroMod, Conv2d, FiLM, Forward};

use super::{
    BottleneckMemory, CondEmbed, DiTWorldModel, FlowWorldModel, VelocityOutput, WorldModel, match_dtype,
};
use crate::WorldScale;
use crate::error::Result;
use crate::sampler::trajectory_midpoint;

/// Fixed for one environment step, including both branches of classifier-free guidance.
#[derive(Default)]
pub(crate) struct SolveCache {
    tau: Option<Tensor>,
    action: [Option<Tensor>; 2],
    residual: Option<Tensor>,
    batch_schedule: Option<BatchSchedule>,
    grid: Option<ConditionGrid>,
}

struct BatchSchedule {
    times: Tensor,
    null_action: Option<Tensor>,
}

/// Rows are ordered by time, then CFG branch, then sample. A single
/// evaluation consumes either the original batch or two paired GPU lanes.
struct ConditionGrid {
    cond: Tensor,
    lanes: usize,
    paired: bool,
    // Each projection in a native backbone owns a distinct weight. Key by
    // identity so even equal-width layers cannot reuse each other's parameters.
    films: HashMap<TensorId, (Tensor, Tensor)>,
    norms: HashMap<TensorId, AdaLNZeroMod>,
}

impl ConditionGrid {
    fn rows(&self, stage: usize, x: &Tensor) -> Result<Tensor> {
        #[cfg(test)]
        tests::GRID_ROWS.set(self.cond.dims()[0]);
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
        let r = |x| self.rows(stage, x);
        Ok(AdaLNZeroMod {
            shift_msa: r(&m.shift_msa)?,
            scale_msa: r(&m.scale_msa)?,
            gate_msa: r(&m.gate_msa)?,
            shift_mlp: r(&m.shift_mlp)?,
            scale_mlp: r(&m.scale_mlp)?,
            gate_mlp: r(&m.gate_mlp)?,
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
        opposites: bool,
    ) -> Result<()> {
        let times = Tensor::cat(times, 0)?;
        if tau.dims()[0] > 1 {
            // Preserve the batched path's error order: validate model geometry
            // and memory presence before inspecting the action history.
            cache.batch_schedule = Some(BatchSchedule { times, null_action: null.cloned() });
            return Ok(());
        }
        let embed = match self {
            Self::Unet(m) => &m.cond_embed,
            Self::Dit(m) => &m.cond_embed,
        };
        cache.grid = Some(ConditionGrid::new(embed, &times, tau, action, null, opposites)?);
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

impl ConditionGrid {
    fn new(
        embed: &CondEmbed,
        times: &Tensor,
        tau: &Tensor,
        action: &Tensor,
        null: Option<&Tensor>,
        opposites: bool,
    ) -> Result<Self> {
        // The sampler supplies one time and one noise level for the entire
        // batch. Broadcast their sum against distinct encoded histories.
        let batch = tau.dims()[0];
        let time = embed.encode_time(times)?;
        let noise = match_dtype(&embed.encode_tau(&tau.narrow(0, 0, 1)?)?, time.dtype())?;
        let real = embed.action.forward(action, batch)?;
        let actions = match null {
            Some(a) => Tensor::cat(&[real, embed.action.forward(a, batch)?], 0)?,
            None => real,
        };
        let cond = embed.fuse(&time.add(&noise)?.unsqueeze(1)?, &actions)?.flatten(0, 1)?;
        let cond = if opposites {
            debug_assert!(batch == 1 && null.is_none());
            // Repeat a complete row before moving to the next time. Both
            // trajectories use exactly the same encoded action.
            Tensor::stack(&[cond.clone(), cond], 1)?.flatten(0, 1)?
        } else {
            cond
        };
        let paired = batch == 1 && (opposites || null.is_some());
        let lanes = if paired { 2 } else { batch };
        Ok(Self { cond, lanes, paired, films: HashMap::new(), norms: HashMap::new() })
    }
}

/// Internal inputs for one evaluation or one serial branch. The caller owns both caches.
pub(crate) struct VelocityRequest<'a> {
    /// Current noisy frame.
    pub(crate) x_t: &'a Tensor,
    /// Both noisy states in solver order for paired opposite starts. The
    /// first lane in x_t keeps validation and conditioning at batch one.
    pub(crate) joint: Option<&'a Tensor>,
    /// Stacked context frames.
    pub(crate) context: &'a Tensor,
    /// Flow time.
    pub(crate) t: &'a Tensor,
    /// Context noise level.
    pub(crate) tau: &'a Tensor,
    /// Action or action history for this branch.
    pub(crate) action: &'a Tensor,
    /// Block of rows for this time and, with serial batched CFG, this branch.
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
            joint: None,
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
        self.solve.as_ref().and_then(|s| s.grid.as_ref()).is_some_and(|g| g.paired)
    }

    // Run the small spatial cell at its original batch width to preserve
    // split-K reduction order. Both lanes read the *same* incoming memory.
    pub(super) fn memory_step(
        &self,
        cell: &BottleneckMemory,
        x: &Tensor,
        h: &Tensor,
    ) -> Result<(Tensor, Tensor)> {
        if !self.paired() {
            return cell.forward(x, h);
        }
        let (cond, memory) = cell.forward(&x.narrow(0, 0, 1)?, h)?;
        let (second, next) = cell.forward(&x.narrow(0, 1, 1)?, h)?;
        let memory = if self.joint.is_some() && self.need_heads {
            trajectory_midpoint(&memory, &next)?
        } else {
            memory
        };
        Ok((Tensor::cat(&[cond, second], 0)?, memory))
    }

    /// Guidance only uses the conditioned heads. Opposite starts need
    /// both predictions, each evaluated at its original batch width.
    pub(super) fn heads(
        &self,
        predict: impl Fn(usize) -> Result<(Tensor, Tensor)>,
    ) -> Result<(Option<Tensor>, Option<Tensor>)> {
        let (r, d) = predict(0)?;
        let (r, d) = if self.joint.is_some() {
            let (rr, dd) = predict(1)?;
            (trajectory_midpoint(&r, &rr)?, trajectory_midpoint(&d, &dd)?)
        } else {
            (r, d)
        };
        Ok((Some(r), Some(d)))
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
        if let Some(schedule) = cache.batch_schedule.take() {
            debug_assert!(!self.null, "the conditioned branch builds the grid first");
            cache.grid = Some(ConditionGrid::new(
                embed,
                &schedule.times,
                self.tau,
                self.action,
                schedule.null_action.as_ref(),
                false,
            )?);
        }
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
        layout: impl Fn(Tensor) -> Result<Tensor>,
    ) -> Result<Tensor> {
        // The null branch is the final consumer. Release the full-resolution
        // activation as soon as the first block has consumed it.
        if self.null
            && let Some(stem) = self.pair.as_mut().and_then(|pair| pair.stem.take())
        {
            return Ok(stem);
        }
        let project = |state: &Tensor| -> Result<Tensor> {
            let ctx = match_dtype(self.context, state.dtype())?;
            layout(conv.forward(&Tensor::cat(&[state.clone(), ctx], 1)?)?)
        };
        let first = reuse(self.pair.as_mut().map(|c| &mut c.stem), || project(self.x_t))?;
        if !self.paired() {
            return Ok(first);
        }
        // CFG shares a stem. The second trajectory sees a distinct noisy
        // state and must run its own projection, including the full context.
        let second = match self.joint {
            Some(both) => project(&both.narrow(0, 1, 1)?)?,
            None => first.clone(),
        };
        Ok(Tensor::cat(&[first, second], 0)?)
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
        let states = self.joint.unwrap_or(self.x_t);
        let mut v = base.add(delta)?;
        drop(base);
        v = v.sub(&match_dtype(states, dt)?)?;
        Ok(v.div(&denom)?)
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
    use std::cell::{Cell, RefCell};

    // Observe real native outputs on the calling test thread only. A full-forward
    // fallback produces no events, so equality alone cannot mask lost reuse.
    type Calls = Vec<(bool, bool, bool)>;
    thread_local!(static CALLS: RefCell<Option<Calls>> = const { RefCell::new(None) });
    thread_local!(pub(super) static GRID_ROWS: Cell<usize> = const { Cell::new(0) });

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
        let (real, null) = (Tensor::from_slice(&[1u32, 2], [1, 2])?, Tensor::from_slice(&[3u32, 3], [1, 2])?);
        let tau = Tensor::from_slice(&[0.12f32], [1])?;
        let times = [0.0f32, 0.25, 0.5].map(|t| Tensor::from_slice(&[t], [1]).unwrap());
        let dim = model.cond_embed.forward(&times[0], &tau, &real, 1)?.dims()[1];
        let layers = [FiLM::new(dim, 8)?, FiLM::new(dim, 8)?];
        for layer in &layers {
            layer.proj.weight.copy_from(&Tensor::randn([16, dim], 0., 0.1, &mut rng))?;
        }
        for (opposites, second) in [(false, &null), (true, &real)] {
            let mut cache = SolveCache::default();
            NativeSampler::Unet(&model).prepare(
                &mut cache,
                &times,
                &tau,
                &real,
                (!opposites).then_some(&null),
                opposites,
            )?;
            let grid = cache.grid.as_mut().unwrap();
            assert_eq!((grid.lanes, grid.cond.dims()), (2, [2 * times.len(), dim].as_slice()));
            for stage in [2, 0, 1, 2] {
                for (lane, action) in [&real, second].into_iter().enumerate() {
                    let cond = model.cond_embed.forward(&times[stage], &tau, action, 1)?;
                    for layer in &layers {
                        let ((scale, shift), (s, b)) = (grid.film(stage, layer)?, layer.project(&cond)?);
                        for (rows, expected) in [(scale, s), (shift, b)] {
                            for (x, y) in rows
                                .narrow(0, lane, 1)?
                                .to_vec::<f32>()?
                                .into_iter()
                                .zip(expected.to_vec::<f32>()?)
                            {
                                assert!((x - y).abs() < 1e-5, "stage {stage} lane {lane}: {x} vs {y}");
                            }
                        }
                    }
                }
            }
            assert_eq!(grid.films.len(), layers.len());
        }
        Ok(())
    }

    #[test]
    fn gpu_sampler_reads_the_batched_grid_only_within_budget() -> Result<()> {
        use folo_nn::Module;
        let Some(dev) = folo_gpu::GpuContext::shared()
            .ok()
            .filter(|c| c.summary().device_type != "Cpu" || std::env::var("FOLO_GPU_TEST_SOFTWARE").is_ok())
            .and_then(|_| folo_gpu::init().ok())
        else {
            return Ok(());
        };
        let _guard = no_grad();
        let cfg = WorldModelConfig::new(
            WorldScale::TinyTest,
            [8, 8],
            2,
            WorldActionConfig::Discrete { num_actions: 3 },
        );
        let mut model = FlowWorldModel::new(cfg, &mut Rng::seed(34))?;
        model.to_device(dev)?;
        model.eval();
        let sample = SampleConfig::new(OdeSolver::Midpoint, 2).with_cfg_scale(1.7);
        // Four times × two CFG branches × B gives 16 rows, then 24.
        for (b, expected) in [(2, 16), (3, 0)] {
            let ctx = Tensor::zeros([b, 6, 8, 8]).to_device(dev)?;
            let z0 = Tensor::zeros([b, 3, 8, 8]).to_device(dev)?;
            let action = Tensor::from_slice(&[1u32, 2, 0][..b], [b])?.to_device(dev)?;
            GRID_ROWS.set(0);
            sample_next_frame_from_noise(&model, &ctx, &action, &z0, &sample)?;
            assert_eq!(GRID_ROWS.take(), expected, "batch {b}");
        }
        Ok(())
    }

    #[test]
    fn batched_grid_separates_guidance_without_pairing_samples() -> Result<()> {
        // Exercise the GPU row layout and deferred validation on CPU-only CI.
        let _guard = no_grad();
        let cfg = WorldModelConfig::new(
            WorldScale::TinyTest,
            [8, 8],
            2,
            WorldActionConfig::Discrete { num_actions: 3 },
        );
        let model = FlowWorldModel::new(cfg, &mut Rng::seed(32))?;
        let real = Tensor::from_slice(&[1u32, 2, 0, 1], [2, 2])?;
        let null = Tensor::from_slice(&[3u32; 4], [2, 2])?;
        let tau = Tensor::from_slice(&[0.12f32; 2], [2])?;
        let times = [0.0f32, 0.25, 0.5].map(|t| Tensor::from_slice(&[t], [1]).unwrap());
        let mut cache = SolveCache::default();
        NativeSampler::Unet(&model).prepare(&mut cache, &times, &tau, &real, Some(&null), false)?;
        assert!(cache.grid.is_none());
        let x = Tensor::zeros([2, 3, 8, 8]);
        let ctx = Tensor::zeros([2, 6, 8, 8]);
        for stage in [0, 1, 1, 2] {
            let t = times[stage].broadcast_to([2])?;
            for (branch, action) in [&real, &null].into_iter().enumerate() {
                let mut req = VelocityRequest::single(&x, &ctx, &t, &tau, action, None);
                req.solve = Some(&mut cache);
                req.stage = 2 * stage + branch;
                req.null = branch == 1;
                let got = req.condition(&model.cond_embed, 2)?;
                assert!(!req.paired());
                let expected = model.cond_embed.forward(&t, &tau, action, 2)?;
                assert_eq!(got.dims(), expected.dims());
                for (x, y) in got.to_vec::<f32>()?.into_iter().zip(expected.to_vec::<f32>()?) {
                    assert!((x - y).abs() < 1e-5, "stage {stage} branch {branch}: {x} vs {y}");
                }
            }
        }
        assert_eq!(cache.grid.unwrap().cond.dims()[0], 12);
        Ok(())
    }

    #[test]
    fn only_the_final_conditioned_evaluation_emits_heads() -> Result<()> {
        use OdeSolver::{Euler, Heun, Midpoint, UniPc2};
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
        for (solver, steps, evaluations) in [
            (Euler, 1, 1),
            (Heun, 1, 1),
            (UniPc2, 1, 1),
            (Euler, 2, 2),
            (UniPc2, 3, 3),
            (Midpoint, 1, 2),
            (Heun, 2, 3),
        ] {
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
