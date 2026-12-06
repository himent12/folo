//! GPU/CPU MPC planning integration for [`super::WorldRuntime`].
//!
//! Lazily caches a [`CpuWorldPlanner`] (backed directly by [`folo_world::WorldPlanner`]) on CPU or a
//! [`GpuAsyncPlanner`] (backed by [`BatchedWorldEngine`] + [`folo_gpu::download_many_async`] +
//! full-precision `f64` [`AsyncTrajectoryAccumulator`]) on WebGPU, sharing model weights via `Arc`
//! with zero tensor duplication and dropping all `RefCell` borrows before `.await`ing GPU readbacks.

mod async_gpu;
mod beam_async;
mod sampling_async;

use folo_world::{FlowWorldModel, WorldPlanner};

#[cfg(test)]
pub(super) use self::async_gpu::{AsyncTrajectoryAccumulator, decode_done_alive_probs_f64};
use self::async_gpu::{GpuAsyncPlanner, GpuWarmSnapshot};
use super::WorldRuntime;
use super::engine::{CpuWorldPlanner, SharedWorldModel};
use super::options::{WorldPlanAndStepOutput, WorldPlanOptions, WorldPlanResult, WorldStepOptions};
use super::step::StepTxnGuard;
use crate::detector::{Instant, err, ms};

pub(super) enum CachedPlanner {
    Cpu(CpuWorldPlanner),
    Gpu(Box<GpuAsyncPlanner>),
}

impl CachedPlanner {
    pub(super) fn reset_warm_start(&mut self) {
        match self {
            Self::Cpu(p) => p.reset_warm_start(),
            Self::Gpu(p) => p.reset_warm_start(),
        }
    }

    fn snapshot_warm_start(&self) -> Option<GpuWarmSnapshot> {
        match self {
            Self::Cpu(_) => None,
            Self::Gpu(p) => Some(p.snapshot_warm_start()),
        }
    }

    fn restore_warm_start(&mut self, snap: Option<GpuWarmSnapshot>) {
        match (self, snap) {
            (Self::Gpu(p), Some(s)) => p.restore_warm_start(s),
            (Self::Cpu(p), _) => p.reset_warm_start(),
            (Self::Gpu(p), None) => p.reset_warm_start(),
        }
    }
}

impl WorldRuntime {
    /// Clear any cached MPC warm-start distribution and reset the planner step counter.
    ///
    /// Increments `planner_reset_epoch` so an in-flight WebGPU `plan()` call also clears its
    /// warm-start upon completion rather than overwriting the reset.
    pub fn reset_planner(&self) {
        let mut inner = self.inner.borrow_mut();
        inner.planner_reset_epoch = inner.planner_reset_epoch.wrapping_add(1);
        if let Some(p) = inner.planner.as_mut() {
            p.reset_warm_start();
        }
    }

    /// Run Model Predictive Control planning from the current rollout state without mutating the
    /// active rollout state or shadow environment.
    pub async fn plan(&self, opts: WorldPlanOptions) -> Result<WorldPlanResult, String> {
        self.plan_at(opts, None).await
    }

    /// Plan from the current rollout state and immediately execute the recommended `best_action`
    /// with `step_opts`, returning both the plan diagnostics and the resulting step output.
    pub async fn plan_and_step(
        &self,
        plan_opts: WorldPlanOptions,
        step_opts: WorldStepOptions,
    ) -> Result<WorldPlanAndStepOutput, String> {
        self.plan_and_step_at(plan_opts, step_opts, None).await
    }

    /// Same as [`Self::plan`], verifying that the runtime is still at `expected_gen` (captured
    /// synchronously at JS call entry) before and after any async GPU readback.
    pub(crate) async fn plan_at(
        &self,
        opts: WorldPlanOptions,
        expected_gen: Option<u64>,
    ) -> Result<WorldPlanResult, String> {
        self.plan_internal(opts, expected_gen).await.map(|(res, _, _)| res)
    }

    async fn plan_internal(
        &self,
        opts: WorldPlanOptions,
        expected_gen: Option<u64>,
    ) -> Result<(WorldPlanResult, Option<GpuWarmSnapshot>, u64), String> {
        let t0 = Instant::now();
        let (plan_gen, reset_epoch, state, plan_cfg, pre_snap, mut planner) = {
            let mut inner = self.inner.borrow_mut();
            if let Some(eg) = expected_gen
                && inner.generation != eg
            {
                return Err("plan cancelled by concurrent reset or restore".into());
            }
            if inner.in_flight_gen.is_some() {
                return Err(
                    "plan: another step or plan is already in flight; await it before calling plan() again"
                        .into(),
                );
            }
            let (plan_cfg, sample_cfg) =
                opts.resolve(&self.action_space, inner.engine.sample_config(), self.default_seed)?;
            let want_batch = WorldPlanner::<SharedWorldModel<FlowWorldModel>>::recommended_batch_size(
                &plan_cfg,
                &self.action_space,
            )
            .map_err(err)?;

            let existing = inner.planner.take();
            let planner = match (self.gpu.is_some(), existing) {
                (false, Some(CachedPlanner::Cpu(mut p))) if p.batch_size() == want_batch => {
                    let seed_changed = p.seed() != plan_cfg.seed;
                    if let Err(e) =
                        p.set_sample_config(sample_cfg).and_then(|()| p.set_config(plan_cfg.clone()))
                    {
                        inner.planner = Some(CachedPlanner::Cpu(p));
                        return Err(err(e));
                    }
                    if seed_changed {
                        p.reset_warm_start();
                    }
                    CachedPlanner::Cpu(p)
                }
                (false, _) => {
                    let p = inner
                        .engine
                        .new_cpu_planner(sample_cfg, self.action_space.clone(), plan_cfg.clone())
                        .map_err(err)?;
                    CachedPlanner::Cpu(p)
                }
                (true, Some(CachedPlanner::Gpu(mut p))) if p.batch_size() == want_batch => {
                    if let Err(e) =
                        p.set_sample_config(sample_cfg).and_then(|()| p.set_config(plan_cfg.clone()))
                    {
                        inner.planner = Some(CachedPlanner::Gpu(p));
                        return Err(e);
                    }
                    CachedPlanner::Gpu(p)
                }
                (true, _) => {
                    let batched =
                        inner.engine.new_batched(sample_cfg, want_batch, plan_cfg.seed).map_err(err)?;
                    CachedPlanner::Gpu(Box::new(GpuAsyncPlanner::new(
                        batched,
                        self.action_space.clone(),
                        plan_cfg.clone(),
                    )))
                }
            };

            let pre_snap = planner.snapshot_warm_start();
            let state = inner.engine.fork_state();
            let plan_gen = inner.generation;
            let reset_epoch = inner.planner_reset_epoch;
            inner.in_flight_gen = Some(plan_gen);
            (plan_gen, reset_epoch, state, plan_cfg, pre_snap, planner)
        };
        let txn = StepTxnGuard { inner: &self.inner, generation: plan_gen };

        let plan_outcome = match &mut planner {
            CachedPlanner::Cpu(p) => p.plan_from_state(&state).map_err(err),
            CachedPlanner::Gpu(p) => p.plan_from_state(&state, self.gpu.as_ref()).await,
        };

        let result = {
            let mut inner = self.inner.borrow_mut();
            let stale = inner.generation != plan_gen;
            let reset_during_plan = inner.planner_reset_epoch != reset_epoch;
            if stale || reset_during_plan {
                planner.reset_warm_start();
            }
            if !stale {
                inner.planner = Some(planner);
                inner.in_flight_gen = None;
            } else if inner.planner.is_none() && inner.in_flight_gen.is_none() {
                inner.planner = Some(planner);
            }
            if stale {
                return Err("plan cancelled by concurrent reset or restore".into());
            }
            plan_outcome?
        };
        drop(txn);

        Ok((
            WorldPlanResult::from_plan_result(plan_cfg.kind, result, &self.action_space, ms(t0)),
            pre_snap,
            reset_epoch,
        ))
    }

    /// Same as [`Self::plan_and_step`], validating `step_opts` upfront before planning and rolling
    /// back planner warm-start state if the subsequent step fails.
    pub(crate) async fn plan_and_step_at(
        &self,
        plan_opts: WorldPlanOptions,
        step_opts: WorldStepOptions,
        expected_gen: Option<u64>,
    ) -> Result<WorldPlanAndStepOutput, String> {
        let entry_gen = {
            let inner = self.inner.borrow();
            if let Some(eg) = expected_gen
                && inner.generation != eg
            {
                return Err("planAndStep cancelled by concurrent reset or restore".into());
            }
            step_opts.apply_to(inner.engine.sample_config())?;
            inner.generation
        };
        let (plan, pre_snap, reset_epoch) = self.plan_internal(plan_opts, Some(entry_gen)).await?;
        let action = plan.best_action();
        match self.step_action_at(action, step_opts, Some(entry_gen)).await {
            Ok(step) => Ok(WorldPlanAndStepOutput { plan, step }),
            Err(e) => {
                let mut inner = self.inner.borrow_mut();
                if inner.generation == entry_gen
                    && inner.planner_reset_epoch == reset_epoch
                    && let Some(p) = inner.planner.as_mut()
                {
                    p.restore_warm_start(pre_snap);
                }
                Err(e)
            }
        }
    }

    /// Test helper: run the WebGPU async planner code path (`GpuAsyncPlanner`) directly on the
    /// runtime's current state (using `self.gpu.as_ref()`, which is `None` on CPU), enabling
    /// deterministic bit-for-bit parity checks against [`folo_world::WorldPlanner`] even on CI
    /// runners without a hardware GPU.
    #[cfg(test)]
    pub(crate) async fn plan_via_async_driver_for_test(
        &self,
        opts: WorldPlanOptions,
    ) -> Result<WorldPlanResult, String> {
        let t0 = Instant::now();
        let (plan_cfg, state, mut gpu_planner) = {
            let inner = self.inner.borrow();
            let (plan_cfg, sample_cfg) =
                opts.resolve(&self.action_space, inner.engine.sample_config(), self.default_seed)?;
            let want_batch = WorldPlanner::<SharedWorldModel<FlowWorldModel>>::recommended_batch_size(
                &plan_cfg,
                &self.action_space,
            )
            .map_err(err)?;
            let batched = inner.engine.new_batched(sample_cfg, want_batch, plan_cfg.seed).map_err(err)?;
            let p = GpuAsyncPlanner::new(batched, self.action_space.clone(), plan_cfg.clone());
            (plan_cfg, inner.engine.fork_state(), p)
        };
        let res = gpu_planner.plan_from_state(&state, self.gpu.as_ref()).await?;
        Ok(WorldPlanResult::from_plan_result(plan_cfg.kind, res, &self.action_space, ms(t0)))
    }
}
