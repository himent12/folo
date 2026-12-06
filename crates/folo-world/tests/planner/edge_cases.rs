//! Edge-case, numerical-precision, transactional-error, padding-lane, CRN noise-sensitivity, and
//! MPPI multimodal-honesty tests for [`WorldPlanner`].

use folo_core::{DType, Device, Tensor};
use folo_data::world::{Action, ActionSpace};
use folo_nn::{Module, NamedTensor, Result as NnResult};
use folo_world::{
    BatchedNoiseMode, BatchedRolloutEngine, BranchScoreContext, OdeSolver, PlannerConfig, Result,
    SampleConfig, TrajectoryAccumulator, VelocityOutput, WorldActionConfig, WorldError, WorldModel,
    WorldModelConfig, WorldPlanner, WorldScale, symlog_f32,
};

use super::{
    MockContinuousWorld, MockDiscreteWorld, continuous_space, discrete_space, solid_image, zero_rollout_state,
};

/// Noise-sensitive discrete mock world whose reward directly incorporates `x_t[b, 0, 0, 0]`
/// (the sampled Philox noise `z0`) AND can optionally inject `NaN` into padding lanes `b >= poison_from`.
struct NoiseSensitiveMockWorld {
    cfg: WorldModelConfig,
    poison_from: Option<usize>,
}

impl NoiseSensitiveMockWorld {
    fn new(num_actions: usize, poison_from: Option<usize>) -> Self {
        let cfg = WorldModelConfig::new(
            WorldScale::TinyTest,
            [8, 8],
            1,
            WorldActionConfig::Discrete { num_actions },
        )
        .with_reward_done(true);
        Self { cfg, poison_from }
    }
}

impl Module for NoiseSensitiveMockWorld {
    fn named_tensors(&self) -> Vec<NamedTensor> {
        Vec::new()
    }
    fn to_device(&mut self, _device: Device) -> NnResult<()> {
        Ok(())
    }
    fn to_dtype(&mut self, _dtype: DType) -> NnResult<()> {
        Ok(())
    }
    fn eval(&self) {}
    fn train(&self) {}
}

impl WorldModel for NoiseSensitiveMockWorld {
    fn config(&self) -> &WorldModelConfig {
        &self.cfg
    }

    fn predict_velocity(
        &self,
        x_t: &Tensor,
        context: &Tensor,
        _t: &Tensor,
        _tau: &Tensor,
        action: &Tensor,
    ) -> Result<VelocityOutput> {
        let (b, c, h, w) = context.dims4()?;
        let x_vals = x_t.to_dtype(DType::F32)?.to_vec::<f32>()?;
        let acts = action.to_vec::<u32>()?;
        let stride = c * h * w;
        let mut rew_symlog = Vec::with_capacity(b);
        let mut done_logits = Vec::with_capacity(b * 2);
        for (bi, &act) in acts.iter().enumerate().take(b) {
            if self.poison_from.is_some_and(|p| bi >= p) {
                rew_symlog.push(f32::NAN);
                done_logits.push(f32::NAN);
                done_logits.push(f32::NAN);
            } else {
                let z = x_vals[bi * stride].clamp(-3.0, 3.0);
                let r = (act as f32) * 0.5 + 0.25 * z;
                rew_symlog.push(symlog_f32(r));
                done_logits.push(0.0);
                done_logits.push(-15.0);
            }
        }
        // Keep velocity dependent on z0 + action (non-cancelling) so rollout latents vary with noise.
        let velocity = Tensor::zeros_like(x_t)?;
        Ok(VelocityOutput {
            velocity,
            reward: Some(Tensor::from_vec(rew_symlog, [b, 1])?),
            done_logits: Some(Tensor::from_vec(done_logits, [b, 2])?),
            memory_out: None,
        })
    }
}

#[test]
fn mppi_reports_verified_scores_on_multimodal_discrete_and_bimodal_continuous_hazards() {
    let sample_cfg = SampleConfig::new(OdeSolver::Euler, 1);

    // 1. Discrete multimodal tie: `[0, 1]` and `[1, 0]` score +5.0 safely, while `[0, 0]` and
    //    `[1, 1]` trigger a deadly hazard (done_prob = 0.99, penalty = 20.0 -> -19.8).
    let d_space = discrete_space(2);
    let d_cfg = WorldModelConfig::new(
        WorldScale::TinyTest,
        [8, 8],
        1,
        WorldActionConfig::Discrete { num_actions: 2 },
    );
    struct ZeroHeadModel(WorldModelConfig);
    impl Module for ZeroHeadModel {
        fn named_tensors(&self) -> Vec<NamedTensor> {
            Vec::new()
        }
        fn to_device(&mut self, _: Device) -> NnResult<()> {
            Ok(())
        }
        fn to_dtype(&mut self, _: DType) -> NnResult<()> {
            Ok(())
        }
        fn eval(&self) {}
        fn train(&self) {}
    }
    impl WorldModel for ZeroHeadModel {
        fn config(&self) -> &WorldModelConfig {
            &self.0
        }
        fn predict_velocity(
            &self,
            x_t: &Tensor,
            _: &Tensor,
            _: &Tensor,
            _: &Tensor,
            _: &Tensor,
        ) -> Result<VelocityOutput> {
            Ok(VelocityOutput {
                velocity: Tensor::zeros_like(x_t)?,
                reward: None,
                done_logits: None,
                memory_out: None,
            })
        }
    }

    let root_d = zero_rollout_state(ZeroHeadModel(d_cfg.clone()));
    let mut d_planner = WorldPlanner::new(
        ZeroHeadModel(d_cfg),
        sample_cfg,
        d_space,
        PlannerConfig::mppi(2, 32, 0.25).with_discount(1.0).with_terminal_penalty(20.0).with_seed(13),
    )
    .unwrap();
    let mut prev_actions: Vec<u32> = Vec::new();
    let mut d_scorer = |ctx: &BranchScoreContext<'_>| -> Result<(Vec<f32>, Vec<f32>)> {
        let mut rews = vec![0.0; ctx.active_branches];
        let mut dones = vec![0.0; ctx.active_branches];
        if ctx.horizon_step == 0 {
            prev_actions = ctx.actions.iter().map(|a| a.as_discrete().unwrap()).collect();
        } else {
            for i in 0..ctx.active_branches {
                let a0 = prev_actions[i];
                let a1 = ctx.actions[i].as_discrete().unwrap();
                if a0 != a1 {
                    rews[i] = 5.0;
                } else {
                    dones[i] = 0.99;
                }
            }
        }
        Ok((rews, dones))
    };
    let res_d = d_planner.plan_from_state_with_scorer(&root_d, &mut d_scorer).unwrap();
    let a0 = res_d.action_sequence[0].as_discrete().unwrap();
    let a1 = res_d.action_sequence[1].as_discrete().unwrap();
    assert_ne!(a0, a1, "Discrete MPPI synthesized hazardous [0,0]/[1,1] from tied safe modes: {res_d:?}");
    assert!((res_d.expected_return - 5.0).abs() < 1e-4, "expected 5.0, got {}", res_d.expected_return);
    assert!((res_d.survival_prob - 1.0).abs() < 1e-4);

    // 2. Continuous bimodal hazard: u in [-1, -0.5] or [0.5, 1] gives +5.0 safely, while |u| < 0.4
    //    (the average of -0.8 and +0.8!) triggers done_prob = 0.99 with terminal_penalty = 20.0.
    let c_space = continuous_space(1, -1.0, 1.0);
    let c_cfg =
        WorldModelConfig::new(WorldScale::TinyTest, [8, 8], 1, WorldActionConfig::Continuous { dim: 1 });
    let root_c = zero_rollout_state(ZeroHeadModel(c_cfg.clone()));
    let mut c_planner = WorldPlanner::new(
        ZeroHeadModel(c_cfg),
        sample_cfg,
        c_space,
        PlannerConfig::mppi(1, 32, 0.25)
            .with_std(0.8, 0.05)
            .with_discount(1.0)
            .with_terminal_penalty(20.0)
            .with_seed(17),
    )
    .unwrap();
    let mut c_scorer = |ctx: &BranchScoreContext<'_>| -> Result<(Vec<f32>, Vec<f32>)> {
        let mut rews = Vec::with_capacity(ctx.active_branches);
        let mut dones = Vec::with_capacity(ctx.active_branches);
        for act in ctx.actions {
            let u = act.as_continuous().unwrap()[0];
            if u.abs() < 0.4 {
                rews.push(0.0);
                dones.push(0.99);
            } else {
                rews.push(5.0);
                dones.push(0.0);
            }
        }
        Ok((rews, dones))
    };
    let res_c = c_planner.plan_from_state_with_scorer(&root_c, &mut c_scorer).unwrap();
    let u = res_c.best_action.as_continuous().unwrap()[0];
    assert!(u.abs() >= 0.4, "Continuous MPPI returned hazardous averaged action u={u} ({res_c:?})");
    assert!((res_c.expected_return - 5.0).abs() < 1e-4);
    assert!((res_c.survival_prob - 1.0).abs() < 1e-4);
}

#[test]
fn failed_plan_is_transactional_and_restores_engine_and_warm_start() {
    let space = discrete_space(4);
    let sample_cfg = SampleConfig::new(OdeSolver::Euler, 1);
    let root = zero_rollout_state(MockDiscreteWorld::new(true));
    let cfg = PlannerConfig::cem(3, 16, 4, 2).with_terminal_penalty(10.0).with_seed(31);

    // 1. State-based entry point: fail on step 1 after step 0 already mutated engine state.
    let mut p_state =
        WorldPlanner::new(MockDiscreteWorld::new(true), sample_cfg, space.clone(), cfg.clone()).unwrap();
    let mut p_ref =
        WorldPlanner::new(MockDiscreteWorld::new(true), sample_cfg, space.clone(), cfg.clone()).unwrap();

    let ok1 = p_state.plan_from_state(&root).unwrap();
    let ref1 = p_ref.plan_from_state(&root).unwrap();
    assert_eq!(ok1, ref1);

    let pre_step = p_state.engine().state().step;
    let pre_rng = p_state.engine().state().rng_counter;
    let pre_ws = p_state.warm_start_sequence();

    let mut fail_mid = |ctx: &BranchScoreContext<'_>| -> Result<(Vec<f32>, Vec<f32>)> {
        if ctx.horizon_step == 1 {
            return Err(WorldError::Invalid("injected mid-horizon scorer failure".into()));
        }
        Ok((ctx.model_rewards.to_vec(), ctx.model_done_probs.to_vec()))
    };
    assert!(p_state.plan_from_state_with_scorer(&root, &mut fail_mid).is_err());
    assert_eq!(p_state.engine().state().step, pre_step);
    assert_eq!(p_state.engine().state().rng_counter, pre_rng);
    assert_eq!(p_state.warm_start_sequence(), pre_ws);

    // Subsequent retry must match a clean non-failing planner identically!
    let ok2 = p_state.plan_from_state(&root).unwrap();
    let ref2 = p_ref.plan_from_state(&root).unwrap();
    assert_eq!(ok2, ref2);

    // 2. Context-frames entry point: fail mid-horizon and verify restoration + retry parity.
    let frames = vec![solid_image(8, 8, [0, 0, 0])];
    let mut p_frames =
        WorldPlanner::new(MockDiscreteWorld::new(true), sample_cfg, space.clone(), cfg.clone()).unwrap();
    let mut p_frames_ref = WorldPlanner::new(MockDiscreteWorld::new(true), sample_cfg, space, cfg).unwrap();

    let f1 = p_frames.plan_from_context_frames(&frames).unwrap();
    let fr1 = p_frames_ref.plan_from_context_frames(&frames).unwrap();
    assert_eq!(f1, fr1);

    let f_pre_step = p_frames.engine().state().step;
    let f_pre_rng = p_frames.engine().state().rng_counter;
    let f_pre_ws = p_frames.warm_start_sequence();
    assert!(p_frames.plan_from_context_frames_with_scorer(&frames, &[], &mut fail_mid).is_err());
    assert_eq!(p_frames.engine().state().step, f_pre_step);
    assert_eq!(p_frames.engine().state().rng_counter, f_pre_rng);
    assert_eq!(p_frames.warm_start_sequence(), f_pre_ws);

    let f2 = p_frames.plan_from_context_frames(&frames).unwrap();
    let fr2 = p_frames_ref.plan_from_context_frames(&frames).unwrap();
    assert_eq!(f2, fr2);
}

#[test]
fn f64_ranking_precision_beam_overflow_and_padding_lane_isolation() {
    let sample_cfg = SampleConfig::new(OdeSolver::Euler, 1);

    // 1. Exhaustive f64 ranking: 1000.0 + 1e-5 must beat 1000.0 + 0.0 (narrowing to f32 would tie!).
    let space2 = discrete_space(2);
    let root = zero_rollout_state(MockDiscreteWorld::new(false));
    let mut exh = WorldPlanner::new(
        MockDiscreteWorld::new(false),
        sample_cfg,
        discrete_space(4),
        PlannerConfig::exhaustive(2).with_discount(1.0),
    )
    .unwrap();
    let mut tiny_delta_scorer = |ctx: &BranchScoreContext<'_>| -> Result<(Vec<f32>, Vec<f32>)> {
        assert_eq!(ctx.actions.len(), ctx.active_branches);
        let mut rews = Vec::with_capacity(ctx.active_branches);
        for act in ctx.actions {
            let a = act.as_discrete().unwrap();
            let r = if ctx.horizon_step == 0 {
                1000.0
            } else if a == 3 {
                1e-5
            } else {
                0.0
            };
            rews.push(r);
        }
        Ok((rews, vec![0.0; ctx.active_branches]))
    };
    let exh_res = exh.plan_from_state_with_scorer(&root, &mut tiny_delta_scorer).unwrap();
    assert_eq!(exh_res.action_sequence[1], Action::Discrete(3));

    // 2. BeamSearch (both in-place and chunked) rejects f32 return overflow rather than returning inf.
    let beam_cfg = PlannerConfig::beam_search(2, 2).with_discount(1.0);
    let mut overflow_scorer = |ctx: &BranchScoreContext<'_>| -> Result<(Vec<f32>, Vec<f32>)> {
        Ok((vec![2.0e38; ctx.active_branches], vec![0.0; ctx.active_branches]))
    };
    let mut beam_fast =
        WorldPlanner::new(MockDiscreteWorld::new(false), sample_cfg, discrete_space(4), beam_cfg.clone())
            .unwrap();
    assert!(beam_fast.plan_from_state_with_scorer(&root, &mut overflow_scorer).is_err());

    let small_eng = BatchedRolloutEngine::new(MockDiscreteWorld::new(false), sample_cfg, 1, 0).unwrap();
    let mut beam_chunked = WorldPlanner::from_engine(small_eng, discrete_space(4), beam_cfg).unwrap();
    assert!(beam_chunked.plan_from_state_with_scorer(&root, &mut overflow_scorer).is_err());

    // 3. Padding lane isolation: batch_size = 4, but only 2 active branches (`Exhaustive` H=1, A=2);
    //    lanes 2..4 return NaN reward & done logits and must NOT abort the search!
    let poison_model = NoiseSensitiveMockWorld::new(2, Some(2));
    let poison_root = zero_rollout_state(NoiseSensitiveMockWorld::new(2, None));
    let eng_pad = BatchedRolloutEngine::new(poison_model, sample_cfg, 4, 7).unwrap();
    let mut pad_planner = WorldPlanner::from_engine(
        eng_pad,
        space2,
        PlannerConfig::exhaustive(1).with_noise_mode(BatchedNoiseMode::Independent),
    )
    .unwrap();
    let pad_res = pad_planner.plan_from_state(&poison_root).unwrap();
    assert!(pad_res.expected_return.is_finite());

    // 4. Public TrajectoryAccumulator::accumulate_values atomicity and short-actions check.
    let mut acc = TrajectoryAccumulator::new(2, 1.0, 0.0, true);
    acc.accumulate_values(0, &[1.0, 2.0], &[0.0, 0.0]).unwrap();
    assert!(acc.accumulate_values(1, &[10.0, f32::NAN], &[0.0, 0.0]).is_err());
    // Branch 0 must remain 1.0 (unmutated) after branch 1 failed.
    assert_eq!(acc.returns_f64(), &[1.0, 2.0]);

    let mut step_eng = BatchedRolloutEngine::new(MockDiscreteWorld::new(true), sample_cfg, 2, 0).unwrap();
    step_eng.reset_from_rollout_state(&root).unwrap();
    let step = step_eng.step_batch_latents(&[Action::Discrete(0), Action::Discrete(1)]).unwrap();
    assert!(acc.accumulate_step(&step, 2, 0, 0, 0, &[Action::Discrete(0)], None).is_err());

    // 5. Extreme done logits `[0.0, 20.0]` preserve tiny `f64` survival probability (~2.06e-9)
    //    instead of cancelling to 0.0 via `1.0 - (p_done as f32)`.
    let mut extreme_step = step;
    extreme_step.reward_tensor = Some(Tensor::from_vec(vec![0.0f32, 0.0], [2, 1]).unwrap());
    extreme_step.done_logits = Some(Tensor::from_vec(vec![0.0f32, 20.0, 0.0, 22.0], [2, 2]).unwrap());
    let mut tiny_acc = TrajectoryAccumulator::new(2, 1.0, 0.0, true);
    tiny_acc
        .accumulate_step(&extreme_step, 2, 0, 0, 0, &[Action::Discrete(0), Action::Discrete(1)], None)
        .unwrap();
    let expected_s0 = (-20.0_f64).exp() / (1.0 + (-20.0_f64).exp());
    let expected_s1 = (-22.0_f64).exp() / (1.0 + (-22.0_f64).exp());
    assert!(tiny_acc.survivals_f64()[0] > 0.0 && (tiny_acc.survivals_f64()[0] - expected_s0).abs() < 1e-14);
    assert!(tiny_acc.survivals_f64()[1] > 0.0 && (tiny_acc.survivals_f64()[1] - expected_s1).abs() < 1e-14);
    assert!(tiny_acc.survivals_f64()[0] > tiny_acc.survivals_f64()[1]);
}

#[test]
fn noise_sensitive_crn_invariance_boundaries_and_set_config_invalidation() {
    let sample_cfg = SampleConfig::new(OdeSolver::Euler, 1);
    let space = discrete_space(3);
    let root = zero_rollout_state(NoiseSensitiveMockWorld::new(3, None));

    // 1. Under Shared CRN on a noise-sensitive model, batch_size = 1, 3, and full batch match identically!
    let configs = [
        PlannerConfig::exhaustive(2).with_seed(42),
        PlannerConfig::beam_search(2, 2).with_seed(42),
        PlannerConfig::cem(2, 8, 3, 2).with_seed(42),
        PlannerConfig::mppi(2, 8, 0.8).with_iterations(2).with_seed(42),
    ];
    for cfg in configs {
        let mut p_full =
            WorldPlanner::new(NoiseSensitiveMockWorld::new(3, None), sample_cfg, space.clone(), cfg.clone())
                .unwrap();
        let eng1 =
            BatchedRolloutEngine::new(NoiseSensitiveMockWorld::new(3, None), sample_cfg, 1, 42).unwrap();
        let mut p_b1 = WorldPlanner::from_engine(eng1, space.clone(), cfg.clone()).unwrap();
        let eng3 =
            BatchedRolloutEngine::new(NoiseSensitiveMockWorld::new(3, None), sample_cfg, 3, 42).unwrap();
        let mut p_b3 = WorldPlanner::from_engine(eng3, space.clone(), cfg).unwrap();

        let r_full = p_full.plan_from_state(&root).unwrap();
        let r_b1 = p_b1.plan_from_state(&root).unwrap();
        let r_b3 = p_b3.plan_from_state(&root).unwrap();
        assert_eq!(r_full, r_b1, "Shared CRN must be invariant to batch_size=1");
        assert_eq!(r_full, r_b3, "Shared CRN must be invariant to batch_size=3");
    }

    // 2. Under Independent noise, branches draw distinct z0 realizations (expected_return differs from Shared).
    let mut p_shared = WorldPlanner::new(
        NoiseSensitiveMockWorld::new(3, None),
        sample_cfg,
        space.clone(),
        PlannerConfig::exhaustive(2).with_noise_mode(BatchedNoiseMode::Shared).with_seed(42),
    )
    .unwrap();
    let mut p_indep = WorldPlanner::new(
        NoiseSensitiveMockWorld::new(3, None),
        sample_cfg,
        space.clone(),
        PlannerConfig::exhaustive(2).with_noise_mode(BatchedNoiseMode::Independent).with_seed(42),
    )
    .unwrap();
    assert_ne!(
        p_shared.plan_from_state(&root).unwrap().expected_return,
        p_indep.plan_from_state(&root).unwrap().expected_return,
        "Independent noise must draw distinct per-branch realizations"
    );

    // 3. Boundary cases: horizon=1, num_samples=1, num_elites=1, batch_size=1, fixed continuous bound low==high.
    let fixed_space = ActionSpace::Continuous {
        dim: 2,
        names: vec!["pinned".into(), "free".into()],
        low: vec![0.25, -0.5],
        high: vec![0.25, 0.5],
    };
    let c_root = zero_rollout_state(MockContinuousWorld::new());
    for cfg in [
        PlannerConfig::beam_search(1, 1).with_continuous_branch_factor(1),
        PlannerConfig::cem(1, 1, 1, 1),
        PlannerConfig::mppi(1, 1, 1.0),
    ] {
        let eng = BatchedRolloutEngine::new(MockContinuousWorld::new(), sample_cfg, 1, 5).unwrap();
        let mut p = WorldPlanner::from_engine(eng, fixed_space.clone(), cfg).unwrap();
        let res = p.plan_from_state(&c_root).unwrap();
        assert_eq!(res.action_sequence.len(), 1);
        assert!(fixed_space.contains(&res.best_action));
        assert_eq!(res.best_action.as_continuous().unwrap()[0], 0.25);
        assert!(res.expected_return.is_finite());
    }

    // 4. set_config clears warm start when action_repeat, horizon, kind, or warm_start=false changes.
    let mut p = WorldPlanner::new(
        NoiseSensitiveMockWorld::new(3, None),
        sample_cfg,
        space,
        PlannerConfig::cem(2, 8, 3, 2).with_action_repeat(1),
    )
    .unwrap();
    let _ = p.plan_from_state(&root).unwrap();
    assert!(p.warm_start_sequence().is_some());
    p.set_config(PlannerConfig::cem(2, 8, 3, 2).with_action_repeat(2)).unwrap();
    assert!(p.warm_start_sequence().is_none(), "changing action_repeat must invalidate warm start");

    let _ = p.plan_from_state(&root).unwrap();
    assert!(p.warm_start_sequence().is_some());
    p.set_config(PlannerConfig::cem(3, 8, 3, 2).with_action_repeat(2)).unwrap();
    assert!(p.warm_start_sequence().is_none(), "changing horizon must invalidate warm start");
}
