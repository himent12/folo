//! Object-Aware Model Predictive Control planning (`plan` and `plan_and_step`) for
//! [`super::OmniRuntime`].
//!
//! Supported on CPU (both native and `wasm32`) and native GPU. On `wasm32` WebGPU, [`OmniPlanner`]
//! requires synchronous batched head readback, so callers that need in-browser MPC planning should
//! load the model with `{ backend: "cpu" }` (inspectable at runtime via `info().supports_planning`).

use folo_omni::{FoloOmniModel, OmniPlanner};

use super::OmniRuntime;
use super::engine::SharedOmniModel;
use super::options::{OmniPlanAndStepOutput, OmniPlanOptions};
use super::step::OmniTxnGuard;
use crate::detector::{Instant, err, ms};
use crate::world::WorldPlanResult;

impl OmniRuntime {
    /// Run Object-Aware MPC planning from the current rollout state without mutating live rollout or
    /// shadow-environment state.
    ///
    /// Supported on CPU (native and `wasm32`) and native GPU; returns an error on `wasm32` WebGPU
    /// (load with `{ backend: "cpu" }` when browser planning is needed).
    pub async fn plan(&self, opts: OmniPlanOptions) -> Result<WorldPlanResult, String> {
        self.plan_at(opts, None).await
    }

    /// Plan from the current rollout state using [`folo_omni::OmniPlanner`] (supporting `NeuralReward`,
    /// `Approach`, `Avoid`, `AlignAxis`, and `KeepVisible`) and immediately execute the recommended action.
    ///
    /// Supported on CPU (native and `wasm32`) and native GPU; returns an error on `wasm32` WebGPU
    /// (load with `{ backend: "cpu" }` when browser planning is needed).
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
        if self.gpu.is_some() {
            return Err(
                "plan: Object-Aware MPC planning on wasm32 WebGPU requires async batched head readback; load with { backend: \"cpu\" } to run OmniPlanner in the browser"
                    .into(),
            );
        }

        let (plan_gen, reset_epoch, state, plan_cfg, mut planner) = {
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
            let omni_cfg = inner.engine.omni_config();
            let (plan_cfg, sample_cfg) = opts.resolve(
                &self.action_space,
                inner.engine.sample_config(),
                self.default_seed,
                &omni_cfg.class_names,
                omni_cfg.num_classes,
            )?;
            let want_batch = OmniPlanner::<SharedOmniModel<FoloOmniModel>>::recommended_batch_size(
                &plan_cfg.planner,
                &self.action_space,
            )
            .map_err(err)?;

            let existing = inner.planner.take();
            let planner = match existing {
                Some(mut p) if p.batch_size() == want_batch => {
                    let seed_changed = p.seed() != plan_cfg.planner.seed;
                    if let Err(e) =
                        p.set_sample_config(sample_cfg).and_then(|()| p.set_config(plan_cfg.clone()))
                    {
                        inner.planner = Some(p);
                        return Err(err(e));
                    }
                    if seed_changed {
                        p.reset_warm_start();
                    }
                    p
                }
                _ => inner
                    .engine
                    .new_planner(sample_cfg, self.action_space.clone(), plan_cfg.clone())
                    .map_err(err)?,
            };

            let state = inner.engine.fork_rollout_state();
            let plan_gen = inner.generation;
            let reset_epoch = inner.planner_reset_epoch;
            inner.in_flight_gen = Some(plan_gen);
            (plan_gen, reset_epoch, state, plan_cfg, planner)
        };
        let txn = OmniTxnGuard::new(&self.inner, plan_gen);

        let plan_outcome = planner.plan_from_state(&state).map_err(err);

        let result = {
            let mut inner = self.inner.borrow_mut();
            let stale = inner.generation != plan_gen;
            let reset_during = inner.planner_reset_epoch != reset_epoch;
            if stale || reset_during {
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

        Ok(WorldPlanResult::from_plan_result(plan_cfg.planner.kind, result, &self.action_space, ms(t0)))
    }

    pub(crate) async fn plan_and_step_at(
        &self,
        opts: OmniPlanOptions,
        expected_gen: Option<u64>,
    ) -> Result<OmniPlanAndStepOutput, String> {
        let entry_gen = {
            let inner = self.inner.borrow();
            if let Some(eg) = expected_gen
                && inner.generation != eg
            {
                return Err("planAndStep cancelled by concurrent reset or restore".into());
            }
            inner.generation
        };
        let step_opts = opts.to_step_options();
        let plan = self.plan_at(opts, Some(entry_gen)).await?;
        let action = plan.best_action();
        let step = self.step_action_at(action, step_opts, Some(entry_gen)).await?;
        Ok(OmniPlanAndStepOutput { plan, step })
    }
}
