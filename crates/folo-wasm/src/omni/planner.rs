//! Object-Aware Model Predictive Control planning (`plan` and `plan_and_step`) for
//! [`super::OmniRuntime`].
//!
//! Supported on CPU (both native and `wasm32`) and native GPU. On `wasm32` WebGPU, [`OmniPlanner`]
//! requires synchronous batched head readback, so callers that need in-browser MPC planning should
//! load the model with `{ backend: "cpu" }` (inspectable at runtime via `info().supports_planning`).

use folo_omni::{FoloOmniModel, OmniPlanner};

use super::OmniRuntime;
use super::engine::CachedOmniPlanner;
use super::options::{OmniPlanAndStepOutput, OmniPlanOptions};
use crate::detector::{Instant, err, ms};
use crate::runtime::{SharedModel, TxnGuard, finish_planner_txn, take_or_build_planner};
use crate::world::WorldPlanResult;

impl OmniRuntime {
    /// Run Object-Aware MPC planning from the current rollout state without mutating live rollout or
    /// shadow-environment state.
    pub async fn plan(&self, opts: OmniPlanOptions) -> Result<WorldPlanResult, String> {
        self.plan_at(opts, None).await
    }

    /// Plan from the current rollout state using [`folo_omni::OmniPlanner`] and immediately execute
    /// the recommended action.
    pub async fn plan_and_step(&self, opts: OmniPlanOptions) -> Result<OmniPlanAndStepOutput, String> {
        self.plan_and_step_at(opts, None).await
    }

    pub(crate) async fn plan_at(
        &self,
        opts: OmniPlanOptions,
        expected_gen: Option<u64>,
    ) -> Result<WorldPlanResult, String> {
        let t0 = Instant::now();
        #[cfg(target_arch = "wasm32")]
        if self.meta.gpu.is_some() {
            return Err(
                "plan: Object-Aware MPC planning on wasm32 WebGPU requires async batched head readback; load with { backend: \"cpu\" } to run OmniPlanner in the browser"
                    .into(),
            );
        }

        let (plan_gen, reset_epoch, state, action_space, plan_cfg, mut planner) = {
            let mut inner = self.inner.borrow_mut();
            let plan_gen = inner.rt.check_entry(
                expected_gen,
                "plan",
                "plan: another step or plan is already in flight; await it before calling plan() again",
            )?;
            let action_space = self.effective_action_space(&inner).clone();
            let omni_cfg = inner.engine.omni_config();
            let (plan_cfg, sample_cfg) = opts.resolve(
                &action_space,
                inner.engine.sample_config(),
                self.meta.default_seed,
                &omni_cfg.class_names,
                omni_cfg.num_classes,
            )?;
            let want_batch = OmniPlanner::<SharedModel<FoloOmniModel>>::recommended_batch_size(
                &plan_cfg.planner,
                &action_space,
            )
            .map_err(err)?;

            let inner_ref = &mut *inner;
            let planner = take_or_build_planner(
                &mut inner_ref.planner,
                |p| p.batch_size() == want_batch,
                |p| {
                    let seed_changed = p.seed() != plan_cfg.planner.seed;
                    p.set_sample_config(sample_cfg)
                        .and_then(|()| p.set_config(plan_cfg.clone()))
                        .map_err(err)?;
                    if seed_changed {
                        p.reset_warm_start();
                    }
                    Ok(())
                },
                || {
                    let ac_clone =
                        inner_ref.policy.as_ref().map(|ac| ac.clone_weights()).transpose().map_err(err)?;
                    inner_ref
                        .engine
                        .new_planner(sample_cfg, action_space.clone(), plan_cfg.clone(), ac_clone)
                        .map_err(err)
                },
            )?;

            let state = inner.engine.fork_rollout_state();
            let reset_epoch = inner.rt.planner_reset_epoch;
            inner.rt.in_flight_gen = Some(plan_gen);
            (plan_gen, reset_epoch, state, action_space, plan_cfg, planner)
        };
        let txn = TxnGuard::new(&self.inner, plan_gen);

        let plan_outcome = planner.plan_from_state(&state).map_err(err);

        let result = {
            let mut inner = self.inner.borrow_mut();
            let inner_ref = &mut *inner;
            finish_planner_txn(
                &mut inner_ref.rt,
                &mut inner_ref.planner,
                planner,
                plan_gen,
                reset_epoch,
                CachedOmniPlanner::reset_warm_start,
            )?;
            plan_outcome?
        };
        drop(txn);

        Ok(WorldPlanResult::from_plan_result(plan_cfg.planner.kind, result, &action_space, ms(t0)))
    }

    pub(crate) async fn plan_and_step_at(
        &self,
        opts: OmniPlanOptions,
        expected_gen: Option<u64>,
    ) -> Result<OmniPlanAndStepOutput, String> {
        let entry_gen = self.inner.borrow().rt.check_gen(expected_gen, "planAndStep")?;
        let step_opts = opts.to_step_options();
        let plan = self.plan_at(opts, Some(entry_gen)).await?;
        let step = self.step_action_at(plan.best_action(), step_opts, Some(entry_gen)).await?;
        Ok(OmniPlanAndStepOutput { plan, step })
    }
}
