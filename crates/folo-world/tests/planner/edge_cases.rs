//! Edge-case, precision, transactional-error, padding-lane, CRN invariance, and MPPI multimodal tests.

use folo_core::{DType, Device, Tensor};
use folo_data::world::{Action, ActionSpace};
use folo_nn::{Module, NamedTensor, Result as NnResult};
use folo_world::{
    BatchedNoiseMode, BatchedRolloutEngine, BranchScoreContext, OdeSolver, PlannerConfig, Result,
    SampleConfig, TrajectoryAccumulator, VelocityOutput, WorldActionConfig, WorldError, WorldModel,
    WorldModelConfig, WorldPlanner, WorldScale, symlog_f32,
};

use super::{
    MockContinuousWorld, MockDiscreteWorld, continuous_space, discrete_space, impl_mock_module, solid_image,
    zero_rollout_state,
};

struct NoiseSensitiveMockWorld {
    cfg: WorldModelConfig,
    poison_from: Option<usize>,
}
impl NoiseSensitiveMockWorld {
    fn new(num_actions: usize, poison_from: Option<usize>) -> Self {
        Self {
            cfg: WorldModelConfig::new(
                WorldScale::TinyTest,
                [8, 8],
                1,
                WorldActionConfig::Discrete { num_actions },
            )
            .with_reward_done(true),
            poison_from,
        }
    }
}
struct ZeroHeadModel(WorldModelConfig);
impl_mock_module!(NoiseSensitiveMockWorld, ZeroHeadModel);

impl WorldModel for NoiseSensitiveMockWorld {
    fn config(&self) -> &WorldModelConfig {
        &self.cfg
    }
    fn predict_velocity(
        &self,
        x_t: &Tensor,
        context: &Tensor,
        _: &Tensor,
        _: &Tensor,
        action: &Tensor,
    ) -> Result<VelocityOutput> {
        let (b, c, h, w) = context.dims4()?;
        let (x_vals, acts, stride) =
            (x_t.to_dtype(DType::F32)?.to_vec::<f32>()?, action.to_vec::<u32>()?, c * h * w);
        let (mut rew, mut done) = (Vec::with_capacity(b), Vec::with_capacity(b * 2));
        for (bi, &act) in acts.iter().enumerate().take(b) {
            if self.poison_from.is_some_and(|p| bi >= p) {
                rew.push(f32::NAN);
                done.extend_from_slice(&[f32::NAN, f32::NAN]);
            } else {
                rew.push(symlog_f32((act as f32) * 0.5 + 0.25 * x_vals[bi * stride].clamp(-3.0, 3.0)));
                done.extend_from_slice(&[0.0, -15.0]);
            }
        }
        Ok(VelocityOutput {
            velocity: Tensor::zeros_like(x_t)?,
            reward: Some(Tensor::from_vec(rew, [b, 1])?),
            done_logits: Some(Tensor::from_vec(done, [b, 2])?),
            memory_out: None,
        })
    }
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

#[test]
fn mppi_multimodal_honesty_and_transactional_recovery() {
    let scfg = SampleConfig::new(OdeSolver::Euler, 1);

    // Discrete multimodal tie: [0,1] and [1,0] safe (+5), [0,0] and [1,1] hazardous.
    let d_cfg = WorldModelConfig::new(
        WorldScale::TinyTest,
        [8, 8],
        1,
        WorldActionConfig::Discrete { num_actions: 2 },
    );
    let root_d = zero_rollout_state(ZeroHeadModel(d_cfg.clone()));
    let mut dp = WorldPlanner::new(
        ZeroHeadModel(d_cfg),
        scfg,
        discrete_space(2),
        PlannerConfig::mppi(2, 32, 0.25).with_discount(1.0).with_terminal_penalty(20.0).with_seed(13),
    )
    .unwrap();
    let mut prev = Vec::new();
    let mut d_scorer = |ctx: &BranchScoreContext<'_>| -> Result<(Vec<f32>, Vec<f32>)> {
        let (mut r, mut d) = (vec![0.0; ctx.active_branches], vec![0.0; ctx.active_branches]);
        if ctx.horizon_step == 0 {
            prev = ctx.actions.iter().map(|a| a.as_discrete().unwrap()).collect();
        } else {
            for i in 0..ctx.active_branches {
                if prev[i] != ctx.actions[i].as_discrete().unwrap() {
                    r[i] = 5.0;
                } else {
                    d[i] = 0.99;
                }
            }
        }
        Ok((r, d))
    };
    let rd = dp.plan_from_state_with_scorer(&root_d, &mut d_scorer).unwrap();
    assert_ne!(rd.action_sequence[0], rd.action_sequence[1]);
    assert!((rd.expected_return - 5.0).abs() < 1e-4 && (rd.survival_prob - 1.0).abs() < 1e-4);

    // Continuous bimodal hazard: |u| < 0.4 triggers hazard.
    let c_cfg =
        WorldModelConfig::new(WorldScale::TinyTest, [8, 8], 1, WorldActionConfig::Continuous { dim: 1 });
    let root_c = zero_rollout_state(ZeroHeadModel(c_cfg.clone()));
    let mut cp = WorldPlanner::new(
        ZeroHeadModel(c_cfg),
        scfg,
        continuous_space(1, -1.0, 1.0),
        PlannerConfig::mppi(1, 32, 0.25)
            .with_std(0.8, 0.05)
            .with_discount(1.0)
            .with_terminal_penalty(20.0)
            .with_seed(17),
    )
    .unwrap();
    let mut c_scorer = |ctx: &BranchScoreContext<'_>| -> Result<(Vec<f32>, Vec<f32>)> {
        let (mut r, mut d) =
            (Vec::with_capacity(ctx.active_branches), Vec::with_capacity(ctx.active_branches));
        for a in ctx.actions {
            if a.as_continuous().unwrap()[0].abs() < 0.4 {
                r.push(0.0);
                d.push(0.99);
            } else {
                r.push(5.0);
                d.push(0.0);
            }
        }
        Ok((r, d))
    };
    let rc = cp.plan_from_state_with_scorer(&root_c, &mut c_scorer).unwrap();
    assert!(
        rc.best_action.as_continuous().unwrap()[0].abs() >= 0.4
            && (rc.expected_return - 5.0).abs() < 1e-4
            && (rc.survival_prob - 1.0).abs() < 1e-4
    );

    // Transactional error recovery on both state & context-frames entry points.
    let (space, cfg, root) = (
        discrete_space(4),
        PlannerConfig::cem(3, 16, 4, 2).with_terminal_penalty(10.0).with_seed(31),
        zero_rollout_state(MockDiscreteWorld::new(true)),
    );
    let frames = vec![solid_image(8, 8, [0, 0, 0])];
    let mut fail_mid = |ctx: &BranchScoreContext<'_>| -> Result<(Vec<f32>, Vec<f32>)> {
        if ctx.horizon_step == 1 {
            return Err(WorldError::Invalid("injected".into()));
        }
        Ok((ctx.model_rewards.to_vec(), ctx.model_done_probs.to_vec()))
    };
    for use_frames in [false, true] {
        let mut p =
            WorldPlanner::new(MockDiscreteWorld::new(true), scfg, space.clone(), cfg.clone()).unwrap();
        let mut pref =
            WorldPlanner::new(MockDiscreteWorld::new(true), scfg, space.clone(), cfg.clone()).unwrap();
        let (r1, rr1) = if use_frames {
            (p.plan_from_context_frames(&frames).unwrap(), pref.plan_from_context_frames(&frames).unwrap())
        } else {
            (p.plan_from_state(&root).unwrap(), pref.plan_from_state(&root).unwrap())
        };
        assert_eq!(r1, rr1);
        let pre = (p.engine().state().step, p.engine().state().rng_counter, p.warm_start_sequence());
        let err = if use_frames {
            p.plan_from_context_frames_with_scorer(&frames, &[], &mut fail_mid)
        } else {
            p.plan_from_state_with_scorer(&root, &mut fail_mid)
        };
        assert!(err.is_err());
        assert_eq!((p.engine().state().step, p.engine().state().rng_counter, p.warm_start_sequence()), pre);
        let (r2, rr2) = if use_frames {
            (p.plan_from_context_frames(&frames).unwrap(), pref.plan_from_context_frames(&frames).unwrap())
        } else {
            (p.plan_from_state(&root).unwrap(), pref.plan_from_state(&root).unwrap())
        };
        assert_eq!(r2, rr2);
    }
}

#[test]
fn f64_precision_overflow_padding_isolation_and_crn_invariance() {
    let scfg = SampleConfig::new(OdeSolver::Euler, 1);
    let root = zero_rollout_state(MockDiscreteWorld::new(false));

    // f64 ranking precision: 1000.0 + 1e-5 beats 1000.0 + 0.0.
    let mut exh = WorldPlanner::new(
        MockDiscreteWorld::new(false),
        scfg,
        discrete_space(4),
        PlannerConfig::exhaustive(2).with_discount(1.0),
    )
    .unwrap();
    let mut delta_s = |ctx: &BranchScoreContext<'_>| -> Result<(Vec<f32>, Vec<f32>)> {
        assert_eq!(ctx.actions.len(), ctx.active_branches);
        Ok((
            ctx.actions
                .iter()
                .map(|a| {
                    if ctx.horizon_step == 0 {
                        1000.0
                    } else if a.as_discrete().unwrap() == 3 {
                        1e-5
                    } else {
                        0.0
                    }
                })
                .collect(),
            vec![0.0; ctx.active_branches],
        ))
    };
    assert_eq!(
        exh.plan_from_state_with_scorer(&root, &mut delta_s).unwrap().action_sequence[1],
        Action::Discrete(3)
    );

    // BeamSearch (in-place and chunked) rejects f32 return overflow.
    let bcfg = PlannerConfig::beam_search(2, 2).with_discount(1.0);
    let mut ovf = |ctx: &BranchScoreContext<'_>| -> Result<(Vec<f32>, Vec<f32>)> {
        Ok((vec![2.0e38; ctx.active_branches], vec![0.0; ctx.active_branches]))
    };
    let mut bf =
        WorldPlanner::new(MockDiscreteWorld::new(false), scfg, discrete_space(4), bcfg.clone()).unwrap();
    let mut bc = WorldPlanner::from_engine(
        BatchedRolloutEngine::new(MockDiscreteWorld::new(false), scfg, 1, 0).unwrap(),
        discrete_space(4),
        bcfg,
    )
    .unwrap();
    assert!(
        bf.plan_from_state_with_scorer(&root, &mut ovf).is_err()
            && bc.plan_from_state_with_scorer(&root, &mut ovf).is_err()
    );

    // Padding lane NaN isolation + TrajectoryAccumulator atomicity & extreme done logits f64 survival.
    let proot = zero_rollout_state(NoiseSensitiveMockWorld::new(2, None));
    let mut pp = WorldPlanner::from_engine(
        BatchedRolloutEngine::new(NoiseSensitiveMockWorld::new(2, Some(2)), scfg, 4, 7).unwrap(),
        discrete_space(2),
        PlannerConfig::exhaustive(1).with_noise_mode(BatchedNoiseMode::Independent),
    )
    .unwrap();
    assert!(pp.plan_from_state(&proot).unwrap().expected_return.is_finite());

    let mut acc = TrajectoryAccumulator::new(2, 1.0, 0.0, true);
    acc.accumulate_values(0, &[1.0, 2.0], &[0.0, 0.0]).unwrap();
    assert!(acc.accumulate_values(1, &[10.0, f32::NAN], &[0.0, 0.0]).is_err());
    assert_eq!(acc.returns_f64(), &[1.0, 2.0]);
    let mut seng = BatchedRolloutEngine::new(MockDiscreteWorld::new(true), scfg, 2, 0).unwrap();
    seng.reset_from_rollout_state(&root).unwrap();
    let mut step = seng.step_batch_latents(&[Action::Discrete(0), Action::Discrete(1)]).unwrap();
    assert!(acc.accumulate_step(&step, 2, 0, 0, 0, &[Action::Discrete(0)], None).is_err());
    step.reward_tensor = Some(Tensor::from_vec(vec![0.0f32, 0.0], [2, 1]).unwrap());
    step.done_logits = Some(Tensor::from_vec(vec![0.0f32, 20.0, 0.0, 22.0], [2, 2]).unwrap());
    let mut tacc = TrajectoryAccumulator::new(2, 1.0, 0.0, true);
    tacc.accumulate_step(&step, 2, 0, 0, 0, &[Action::Discrete(0), Action::Discrete(1)], None).unwrap();
    let (s0, s1) =
        ((-20.0_f64).exp() / (1.0 + (-20.0_f64).exp()), (-22.0_f64).exp() / (1.0 + (-22.0_f64).exp()));
    assert!(
        (tacc.survivals_f64()[0] - s0).abs() < 1e-14
            && (tacc.survivals_f64()[1] - s1).abs() < 1e-14
            && tacc.survivals_f64()[0] > tacc.survivals_f64()[1]
    );

    // Noise-sensitive Shared CRN invariance across batch sizes vs Independent noise.
    let (space3, nroot) = (discrete_space(3), zero_rollout_state(NoiseSensitiveMockWorld::new(3, None)));
    for cfg in [
        PlannerConfig::exhaustive(2).with_seed(42),
        PlannerConfig::beam_search(2, 2).with_seed(42),
        PlannerConfig::cem(2, 8, 3, 2).with_seed(42),
        PlannerConfig::mppi(2, 8, 0.8).with_iterations(2).with_seed(42),
    ] {
        let mut pf =
            WorldPlanner::new(NoiseSensitiveMockWorld::new(3, None), scfg, space3.clone(), cfg.clone())
                .unwrap();
        let mut p1 = WorldPlanner::from_engine(
            BatchedRolloutEngine::new(NoiseSensitiveMockWorld::new(3, None), scfg, 1, 42).unwrap(),
            space3.clone(),
            cfg.clone(),
        )
        .unwrap();
        let mut p3 = WorldPlanner::from_engine(
            BatchedRolloutEngine::new(NoiseSensitiveMockWorld::new(3, None), scfg, 3, 42).unwrap(),
            space3.clone(),
            cfg,
        )
        .unwrap();
        let rf = pf.plan_from_state(&nroot).unwrap();
        assert_eq!(rf, p1.plan_from_state(&nroot).unwrap());
        assert_eq!(rf, p3.plan_from_state(&nroot).unwrap());
    }
    let mut ps = WorldPlanner::new(
        NoiseSensitiveMockWorld::new(3, None),
        scfg,
        space3.clone(),
        PlannerConfig::exhaustive(2).with_noise_mode(BatchedNoiseMode::Shared).with_seed(42),
    )
    .unwrap();
    let mut pi = WorldPlanner::new(
        NoiseSensitiveMockWorld::new(3, None),
        scfg,
        space3.clone(),
        PlannerConfig::exhaustive(2).with_noise_mode(BatchedNoiseMode::Independent).with_seed(42),
    )
    .unwrap();
    assert_ne!(
        ps.plan_from_state(&nroot).unwrap().expected_return,
        pi.plan_from_state(&nroot).unwrap().expected_return
    );

    // Boundary cases (H=1, N=1, pinned continuous bound) + set_config warm-start invalidation.
    let fixed = ActionSpace::Continuous {
        dim: 2,
        names: vec!["p".into(), "f".into()],
        low: vec![0.25, -0.5],
        high: vec![0.25, 0.5],
    };
    let croot = zero_rollout_state(MockContinuousWorld::new());
    for cfg in [
        PlannerConfig::beam_search(1, 1).with_continuous_branch_factor(1),
        PlannerConfig::cem(1, 1, 1, 1),
        PlannerConfig::mppi(1, 1, 1.0),
    ] {
        let mut p = WorldPlanner::from_engine(
            BatchedRolloutEngine::new(MockContinuousWorld::new(), scfg, 1, 5).unwrap(),
            fixed.clone(),
            cfg,
        )
        .unwrap();
        let r = p.plan_from_state(&croot).unwrap();
        assert!(
            r.action_sequence.len() == 1
                && fixed.contains(&r.best_action)
                && r.best_action.as_continuous().unwrap()[0] == 0.25
                && r.expected_return.is_finite()
        );
    }
    let mut wp = WorldPlanner::new(
        NoiseSensitiveMockWorld::new(3, None),
        scfg,
        space3,
        PlannerConfig::cem(2, 8, 3, 2).with_action_repeat(1),
    )
    .unwrap();
    let _ = wp.plan_from_state(&nroot).unwrap();
    assert!(wp.warm_start_sequence().is_some());
    wp.set_config(PlannerConfig::cem(2, 8, 3, 2).with_action_repeat(2)).unwrap();
    assert!(wp.warm_start_sequence().is_none());
    let _ = wp.plan_from_state(&nroot).unwrap();
    wp.set_config(PlannerConfig::cem(3, 8, 3, 2).with_action_repeat(2)).unwrap();
    assert!(wp.warm_start_sequence().is_none());
}
