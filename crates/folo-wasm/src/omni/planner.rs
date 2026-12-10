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

        let (plan_gen, reset_epoch, state, action_space, plan_cfg, mut planner) = {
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
            let action_space = self.effective_action_space(&inner).clone();
            let omni_cfg = inner.engine.omni_config();
            let (plan_cfg, sample_cfg) = opts.resolve(
                &action_space,
                inner.engine.sample_config(),
                self.default_seed,
                &omni_cfg.class_names,
                omni_cfg.num_classes,
            )?;
            let want_batch = OmniPlanner::<SharedOmniModel<FoloOmniModel>>::recommended_batch_size(
                &plan_cfg.planner,
                &action_space,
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
                _ => {
                    let ac_clone =
                        inner.policy.as_ref().map(|ac| ac.clone_weights()).transpose().map_err(err)?;
                    inner
                        .engine
                        .new_planner(sample_cfg, action_space.clone(), plan_cfg.clone(), ac_clone)
                        .map_err(err)?
                }
            };

            let state = inner.engine.fork_rollout_state();
            let plan_gen = inner.generation;
            let reset_epoch = inner.planner_reset_epoch;
            inner.in_flight_gen = Some(plan_gen);
            (plan_gen, reset_epoch, state, action_space, plan_cfg, planner)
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

        Ok(WorldPlanResult::from_plan_result(plan_cfg.planner.kind, result, &action_space, ms(t0)))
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

#[cfg(test)]
mod tests {
    use folo_core::rng::Rng;
    use folo_data::world::{Action, ActionSpace};
    use folo_omni::{
        FoloOmniModel, OmniActorCritic, OmniActorCriticConfig, OmniModelConfig, OmniRlFeatureMode, OmniScale,
        OmniWeightsMeta, write_omni_actor_critic_to_bytes, write_omni_weights_to_bytes,
    };
    use folo_world::{OdeSolver, WorldActionConfig};

    use crate::detector::BackendChoice;
    use crate::omni::{OmniLoadOptions, OmniPlanOptions, OmniRuntime};
    use crate::world::WorldPlanStrategy;

    #[test]
    fn wasm_omni_runtime_loads_v2_geospatial_simnorm_q_critic_policy_and_plans() {
        let space = ActionSpace::Discrete { names: vec!["a0".into(), "a1".into(), "a2".into(), "a3".into()] };
        let mcfg = OmniModelConfig::new(
            OmniScale::TinyTest,
            [32, 32],
            3,
            2,
            WorldActionConfig::Discrete { num_actions: 4 },
        )
        .with_class_names(vec!["player".into(), "star".into(), "hazard".into()])
        .with_reward_done(true)
        .with_object_prior(true);
        let model = FoloOmniModel::new(mcfg.clone(), &mut Rng::seed(3101)).unwrap();
        let meta = OmniWeightsMeta::new(mcfg.clone(), OdeSolver::Euler, 1, Some(space.clone())).unwrap();
        let model_bytes = write_omni_weights_to_bytes(&model, &meta, None).unwrap();

        let ac_cfg = OmniActorCriticConfig::sota_for_model(&mcfg).with_hidden_dim(32).with_num_layers(2);
        assert_eq!(ac_cfg.feature_mode, OmniRlFeatureMode::GeoSpatial);
        assert_eq!(ac_cfg.simnorm_groups, 8);
        assert!(ac_cfg.use_q_critic);
        assert_eq!(ac_cfg.twohot.num_bins, 65);
        let ac = OmniActorCritic::new(ac_cfg, &mut Rng::seed(3102)).unwrap();
        let policy_bytes = write_omni_actor_critic_to_bytes(&ac, &space, None).unwrap();

        let rt = pollster::block_on(OmniRuntime::load_from_bytes(
            &model_bytes,
            OmniLoadOptions { backend: BackendChoice::Cpu, ..Default::default() },
        ))
        .unwrap();
        assert!(!rt.has_policy());
        let pmeta = rt.load_policy_from_bytes(&policy_bytes).unwrap();
        assert!(rt.has_policy());
        assert_eq!(pmeta.config.feature_mode, OmniRlFeatureMode::GeoSpatial);
        assert_eq!(pmeta.config.simnorm_groups, 8);
        assert!(pmeta.config.use_q_critic);
        assert_eq!(pmeta.config.twohot.num_bins, 65);

        let rgba = vec![128u8; 32 * 32 * 4];
        rt.reset_rgba(&rgba, 32, 32, 7).unwrap();
        let act = rt.select_policy_action(true, 9).unwrap();
        assert!(matches!(act, Action::Discrete(i) if i < 4));

        let plan_res = pollster::block_on(rt.plan(OmniPlanOptions {
            strategy: Some(WorldPlanStrategy::Cem),
            horizon: Some(2),
            branches: Some(4),
            iterations: Some(1),
            elites: Some(2),
            policy_prior_fraction: Some(0.5),
            fast_future_prior: Some(true),
            fast_future_rl_features: Some(true),
            ..Default::default()
        }))
        .unwrap();
        assert!(matches!(plan_res.best_action(), Action::Discrete(i) if i < 4));

        rt.clear_policy();
        assert!(!rt.has_policy());
    }
}
