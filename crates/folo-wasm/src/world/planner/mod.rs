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
use super::engine::CpuWorldPlanner;
use super::options::{WorldPlanAndStepOutput, WorldPlanOptions, WorldPlanResult, WorldStepOptions};
use crate::detector::{Instant, err, ms};
use crate::runtime::{SharedModel, TxnGuard, finish_planner_txn, take_or_build_planner};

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

    fn matches_batch(&self, is_gpu: bool, want_batch: usize) -> bool {
        match (is_gpu, self) {
            (false, Self::Cpu(p)) => p.batch_size() == want_batch,
            (true, Self::Gpu(p)) => p.batch_size() == want_batch,
            _ => false,
        }
    }

    fn reconfigure(
        &mut self,
        sample_cfg: folo_world::SampleConfig,
        plan_cfg: folo_world::PlannerConfig,
    ) -> Result<(), String> {
        match self {
            Self::Cpu(p) => {
                let seed_changed = p.seed() != plan_cfg.seed;
                p.set_sample_config(sample_cfg).and_then(|()| p.set_config(plan_cfg)).map_err(err)?;
                if seed_changed {
                    p.reset_warm_start();
                }
                Ok(())
            }
            Self::Gpu(p) => p.set_sample_config(sample_cfg).and_then(|()| p.set_config(plan_cfg)),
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

    fn resolve_plan_batch(
        &self,
        opts: &WorldPlanOptions,
        base_sample: &folo_world::SampleConfig,
    ) -> Result<(folo_world::PlannerConfig, folo_world::SampleConfig, usize), String> {
        let (plan_cfg, sample_cfg) =
            opts.resolve(&self.meta.action_space, base_sample, self.meta.default_seed)?;
        let want_batch = WorldPlanner::<SharedModel<FlowWorldModel>>::recommended_batch_size(
            &plan_cfg,
            &self.meta.action_space,
        )
        .map_err(err)?;
        Ok((plan_cfg, sample_cfg, want_batch))
    }

    async fn plan_internal(
        &self,
        opts: WorldPlanOptions,
        expected_gen: Option<u64>,
    ) -> Result<(WorldPlanResult, Option<GpuWarmSnapshot>, u64), String> {
        let t0 = Instant::now();
        let (plan_gen, reset_epoch, state, plan_cfg, pre_snap, mut planner) = {
            let mut inner = self.inner.borrow_mut();
            let plan_gen = inner.rt.check_entry(
                expected_gen,
                "plan",
                "plan: another step or plan is already in flight; await it before calling plan() again",
            )?;
            let (plan_cfg, sample_cfg, want_batch) =
                self.resolve_plan_batch(&opts, inner.engine.sample_config())?;

            let is_gpu = self.meta.gpu.is_some();
            let inner_ref = &mut *inner;
            let planner = take_or_build_planner(
                &mut inner_ref.planner,
                |p| p.matches_batch(is_gpu, want_batch),
                |p| p.reconfigure(sample_cfg, plan_cfg.clone()),
                || {
                    if is_gpu {
                        let b = inner_ref
                            .engine
                            .new_batched(sample_cfg, want_batch, plan_cfg.seed)
                            .map_err(err)?;
                        Ok(CachedPlanner::Gpu(Box::new(GpuAsyncPlanner::new(
                            b,
                            self.meta.action_space.clone(),
                            plan_cfg.clone(),
                        ))))
                    } else {
                        Ok(CachedPlanner::Cpu(
                            inner_ref
                                .engine
                                .new_cpu_planner(sample_cfg, self.meta.action_space.clone(), plan_cfg.clone())
                                .map_err(err)?,
                        ))
                    }
                },
            )?;

            let pre_snap = planner.snapshot_warm_start();
            let state = inner.engine.fork_state();
            let reset_epoch = inner.rt.planner_reset_epoch;
            inner.rt.in_flight_gen = Some(plan_gen);
            (plan_gen, reset_epoch, state, plan_cfg, pre_snap, planner)
        };
        let txn = TxnGuard::new(&self.inner, plan_gen);

        let plan_outcome = match &mut planner {
            CachedPlanner::Cpu(p) => p.plan_from_state(&state).map_err(err),
            CachedPlanner::Gpu(p) => p.plan_from_state(&state, self.meta.gpu.as_ref()).await,
        };

        let result = {
            let mut inner = self.inner.borrow_mut();
            let inner_ref = &mut *inner;
            finish_planner_txn(
                &mut inner_ref.rt,
                &mut inner_ref.planner,
                planner,
                plan_gen,
                reset_epoch,
                CachedPlanner::reset_warm_start,
            )?;
            plan_outcome?
        };
        drop(txn);

        Ok((
            WorldPlanResult::from_plan_result(plan_cfg.kind, result, &self.meta.action_space, ms(t0)),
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
            let g = inner.rt.check_gen(expected_gen, "planAndStep")?;
            step_opts.apply_to(inner.engine.sample_config())?;
            g
        };
        let (plan, pre_snap, reset_epoch) = self.plan_internal(plan_opts, Some(entry_gen)).await?;
        let action = plan.best_action();
        match self.step_action_at(action, step_opts, Some(entry_gen)).await {
            Ok(step) => Ok(WorldPlanAndStepOutput { plan, step }),
            Err(e) => {
                let mut inner = self.inner.borrow_mut();
                if inner.rt.generation == entry_gen
                    && inner.rt.planner_reset_epoch == reset_epoch
                    && let Some(p) = inner.planner.as_mut()
                {
                    p.restore_warm_start(pre_snap);
                }
                Err(e)
            }
        }
    }

    /// Test helper: run the WebGPU async planner code path (`GpuAsyncPlanner`) directly on the
    /// runtime's current state (using `self.meta.gpu.as_ref()`, which is `None` on CPU), enabling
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
            let (plan_cfg, sample_cfg, want_batch) =
                self.resolve_plan_batch(&opts, inner.engine.sample_config())?;
            let batched = inner.engine.new_batched(sample_cfg, want_batch, plan_cfg.seed).map_err(err)?;
            let p = GpuAsyncPlanner::new(batched, self.meta.action_space.clone(), plan_cfg.clone());
            (plan_cfg, inner.engine.fork_state(), p)
        };
        let res = gpu_planner.plan_from_state(&state, self.meta.gpu.as_ref()).await?;
        Ok(WorldPlanResult::from_plan_result(plan_cfg.kind, res, &self.meta.action_space, ms(t0)))
    }
}
