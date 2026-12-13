//! Deterministic tests for the `wasm32`-clean GPU MPC Planner Suite
//! (`Exhaustive`, `BeamSearch`, `Cem`, `Mppi`).

#[path = "../common/mod.rs"]
pub(crate) mod common;
mod edge_cases;

use common::gpu;
use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor};
use folo_data::Image;
use folo_data::world::{Action, ActionSpace};
use folo_nn::{Module, NamedTensor, Result as NnResult};
use folo_world::{
    BatchedNoiseMode, BatchedRolloutEngine, BranchScoreContext, FlowWorldModel, LatentFlowWorldModel,
    OdeSolver, PlanResult, PlannerConfig, Result, RolloutEngine, SampleConfig, TrajectoryAccumulator,
    VelocityOutput, WorldActionConfig, WorldModel, WorldModelConfig, WorldPlanner, WorldScale, WorldVae,
    WorldVaeConfig, symlog_f32,
};

macro_rules! impl_mock_module {
    ($($t:ty),+ $(,)?) => {$(
        impl Module for $t {
            fn named_tensors(&self) -> Vec<NamedTensor> { Vec::new() }
            fn to_device(&mut self, _: Device) -> NnResult<()> { Ok(()) }
            fn to_dtype(&mut self, _: DType) -> NnResult<()> { Ok(()) }
            fn eval(&self) {}
            fn train(&self) {}
        }
    )+};
}
pub(crate) use impl_mock_module;

pub(crate) fn discrete_space(n: usize) -> ActionSpace {
    ActionSpace::Discrete { names: (0..n).map(|i| format!("a{i}")).collect() }
}

pub(crate) fn continuous_space(dim: usize, low: f32, high: f32) -> ActionSpace {
    ActionSpace::Continuous {
        dim,
        names: (0..dim).map(|i| format!("u{i}")).collect(),
        low: vec![low; dim],
        high: vec![high; dim],
    }
}

pub(crate) fn solid_image(w: u32, h: u32, rgb: [u8; 3]) -> Image {
    Image { width: w, height: h, data: rgb.into_iter().cycle().take((w * h * 3) as usize).collect() }
}

pub(crate) fn done_logit(p: f32) -> f32 {
    if p <= 1e-6 {
        -15.0
    } else if p >= 1.0 - 1e-6 {
        15.0
    } else {
        (p / (1.0 - p)).ln()
    }
}

/// Optimal discrete combo `[2, 1, 3]` (`+2 -> +4 -> +8`); action `0` at step 0 is a deadly trap.
pub(crate) struct MockDiscreteWorld {
    cfg: WorldModelConfig,
    emit_heads: bool,
}
impl MockDiscreteWorld {
    pub(crate) fn new(emit_heads: bool) -> Self {
        Self {
            cfg: WorldModelConfig::new(
                WorldScale::TinyTest,
                [8, 8],
                1,
                WorldActionConfig::Discrete { num_actions: 4 },
            )
            .with_reward_done(emit_heads),
            emit_heads,
        }
    }
}

/// 2-D continuous mock with step-dependent quadratic peaks and a hazard corner (`u0 < -0.65 && u1 < -0.65`).
pub(crate) struct MockContinuousWorld {
    cfg: WorldModelConfig,
}
impl MockContinuousWorld {
    const TARGETS: [[f32; 2]; 3] = [[0.75, -0.55], [-0.45, 0.80], [0.55, 0.60]];
    pub(crate) fn new() -> Self {
        Self {
            cfg: WorldModelConfig::new(
                WorldScale::TinyTest,
                [8, 8],
                1,
                WorldActionConfig::Continuous { dim: 2 },
            )
            .with_reward_done(true),
        }
    }
}

impl_mock_module!(MockDiscreteWorld, MockContinuousWorld);

impl WorldModel for MockDiscreteWorld {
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
        let (ctx_vals, acts, plane) =
            (context.to_dtype(DType::F32)?.to_vec::<f32>()?, action.to_vec::<u32>()?, h * w);
        let stride = c * plane;
        let (mut target_next, mut rew_symlog, mut done_logits) =
            (vec![0.0f32; b * stride], Vec::with_capacity(b), Vec::with_capacity(b * 2));
        for (bi, &act) in acts.iter().enumerate().take(b) {
            let base = bi * stride;
            let (step_idx, combo, trapped) = (
                (ctx_vals[base] * 10.0).round() as i32,
                (ctx_vals[base + plane] * 10.0).round() as i32,
                ctx_vals[base + 2 * plane] > 0.5,
            );
            let (nc, nt, rew, dp) = if trapped {
                (0, true, 50.0, 0.0)
            } else if step_idx == 0 && act == 0 {
                (0, true, 1.0, 0.99)
            } else if step_idx == 0 && act == 2 {
                (1, false, 2.0, 0.0)
            } else if step_idx == 1 && combo == 1 && act == 1 {
                (2, false, 4.0, 0.0)
            } else if step_idx == 2 && combo == 2 && act == 3 {
                (3, false, 8.0, 0.0)
            } else if act == 2 {
                (combo, false, 0.25, 0.0)
            } else {
                (0, false, -0.1, 0.0)
            };
            let (ns, nc_e, nt_e) = (
                ((step_idx + 1).clamp(0, 9) as f32) * 0.1,
                (nc.clamp(0, 9) as f32) * 0.1,
                if nt { 1.0 } else { 0.0 },
            );
            target_next[base..base + plane].fill(ns);
            target_next[base + plane..base + 2 * plane].fill(nc_e);
            target_next[base + 2 * plane..base + 3 * plane].fill(nt_e);
            rew_symlog.push(symlog_f32(rew));
            done_logits.extend_from_slice(&[0.0, done_logit(dp)]);
        }
        let velocity = Tensor::from_vec(target_next, [b, c, h, w])?.sub(x_t)?;
        let (reward, done_logits) = if self.emit_heads {
            (Some(Tensor::from_vec(rew_symlog, [b, 1])?), Some(Tensor::from_vec(done_logits, [b, 2])?))
        } else {
            (None, None)
        };
        Ok(VelocityOutput { velocity, reward, done_logits, memory_out: None })
    }
}

impl WorldModel for MockContinuousWorld {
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
        let (ctx_vals, act_vals, plane) = (
            context.to_dtype(DType::F32)?.to_vec::<f32>()?,
            action.to_dtype(DType::F32)?.to_vec::<f32>()?,
            h * w,
        );
        let stride = c * plane;
        let (mut target_next, mut rew_symlog, mut done_logits) =
            (vec![0.0f32; b * stride], Vec::with_capacity(b), Vec::with_capacity(b * 2));
        for bi in 0..b {
            let base = bi * stride;
            let step_idx = ((ctx_vals[base] * 10.0).round() as usize).min(9);
            let (u0, u1) = (act_vals[bi * 2], act_vals[bi * 2 + 1]);
            let [tx, ty] = Self::TARGETS[step_idx % Self::TARGETS.len()];
            let hazard = u0 < -0.65 && u1 < -0.65;
            let reward = if hazard { 0.0 } else { 3.0 - 2.5 * ((u0 - tx).powi(2) + (u1 - ty).powi(2)) };
            target_next[base..base + plane].fill(((step_idx + 1).min(9) as f32) * 0.1);
            rew_symlog.push(symlog_f32(reward));
            done_logits.extend_from_slice(&[0.0, done_logit(if hazard { 0.99 } else { 0.0 })]);
        }
        Ok(VelocityOutput {
            velocity: Tensor::from_vec(target_next, [b, c, h, w])?.sub(x_t)?,
            reward: Some(Tensor::from_vec(rew_symlog, [b, 1])?),
            done_logits: Some(Tensor::from_vec(done_logits, [b, 2])?),
            memory_out: None,
        })
    }
}

pub(crate) fn zero_rollout_state<W: WorldModel>(model: W) -> folo_world::RolloutState {
    let mut eng = RolloutEngine::new(model, SampleConfig::new(OdeSolver::Euler, 1), 42).unwrap();
    eng.reset_tensor(Tensor::zeros([1, 3, 8, 8]), Some(42)).unwrap();
    eng.fork_state()
}

fn random_baseline<W: WorldModel>(
    model: W,
    root: &folo_world::RolloutState,
    seed: u64,
    mut sample_act: impl FnMut(&mut Rng) -> Action,
) -> f32 {
    let mut eng = BatchedRolloutEngine::new(model, SampleConfig::new(OdeSolver::Euler, 1), 64, 99).unwrap();
    eng.reset_from_rollout_state(root).unwrap();
    let (mut rng, mut acc) = (Rng::seed(seed), TrajectoryAccumulator::new(64, 0.95, 10.0, true));
    for t in 0..3 {
        let acts: Vec<Action> = (0..64).map(|_| sample_act(&mut rng)).collect();
        let step = eng.step_batch_latents(&acts).unwrap();
        acc.accumulate_step(&step, 64, t, 0, t, &acts, None).unwrap();
    }
    let (rets, _) = acc.finish().unwrap();
    rets.iter().sum::<f32>() / rets.len() as f32
}

#[test]
fn config_validation_and_survival_weighted_scoring() {
    let (disc, cont) = (discrete_space(4), continuous_space(2, -1.0, 1.0));
    for cfg in [
        PlannerConfig::exhaustive(3),
        PlannerConfig::beam_search(4, 4),
        PlannerConfig::cem(4, 16, 4, 2),
        PlannerConfig::mppi(4, 16, 1.0),
    ] {
        cfg.validate(&disc).unwrap();
    }
    for cfg in
        [PlannerConfig::beam_search(4, 4), PlannerConfig::cem(4, 16, 4, 2), PlannerConfig::mppi(4, 16, 1.0)]
    {
        cfg.validate(&cont).unwrap();
    }
    let bad_disc = [
        PlannerConfig::cem(0, 16, 4, 2),
        PlannerConfig::cem(3, 16, 4, 2).with_action_repeat(0),
        PlannerConfig::cem(3, 8, 9, 2),
        PlannerConfig::cem(3, 8, 0, 2),
        PlannerConfig::cem(3, 0, 1, 2),
        PlannerConfig::cem(3, 8, 4, 0),
        PlannerConfig::beam_search(3, 0),
        PlannerConfig::exhaustive(4).with_max_branches(64),
    ];
    for cfg in bad_disc {
        assert!(cfg.validate(&disc).is_err());
    }
    for g in [0.0, -0.5, 1.01, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert!(PlannerConfig::cem(3, 16, 4, 2).with_discount(g).validate(&disc).is_err());
    }
    for p in [-0.1, f32::NAN, f32::INFINITY] {
        assert!(PlannerConfig::cem(3, 16, 4, 2).with_terminal_penalty(p).validate(&disc).is_err());
    }
    for t in [0.0, -1.0, f32::NAN, f32::INFINITY] {
        assert!(PlannerConfig::mppi(3, 16, t).validate(&disc).is_err());
    }
    for cfg in [
        PlannerConfig::exhaustive(2),
        PlannerConfig::cem(3, 8, 4, 2).with_std(0.0, 0.0),
        PlannerConfig::cem(3, 8, 4, 2).with_std(0.2, 0.5),
        PlannerConfig::cem(3, 8, 4, 2).with_std(f32::NAN, 0.05),
        PlannerConfig::cem(3, 8, 4, 2).with_momentum(-0.1),
        PlannerConfig::cem(3, 8, 4, 2).with_momentum(1.0),
        PlannerConfig::cem(3, 8, 4, 2).with_momentum(f32::NAN),
    ] {
        assert!(cfg.validate(&cont).is_err());
    }
    assert!(
        WorldPlanner::new(
            MockDiscreteWorld::new(true),
            SampleConfig::new(OdeSolver::Euler, 1),
            cont,
            PlannerConfig::cem(2, 8, 2, 1)
        )
        .is_err()
    );

    let cfg = PlannerConfig::mppi(5, 24, 0.75)
        .with_discount(0.95)
        .with_terminal_penalty(4.0)
        .with_noise_mode(BatchedNoiseMode::Independent)
        .with_action_repeat(2);
    assert_eq!(cfg, serde_json::from_str(&serde_json::to_string(&cfg).unwrap()).unwrap());

    // Exact survival-weighted vs unweighted return math.
    let mut acc = TrajectoryAccumulator::new(3, 0.9, 10.0, true);
    acc.accumulate_values(0, &[1.0, 2.0, 1.0], &[1.0, 0.0, 0.5]).unwrap();
    acc.accumulate_values(1, &[100.0, 3.0, 4.0], &[0.0, 0.0, 0.2]).unwrap();
    let (rets, survs) = acc.finish().unwrap();
    assert!((rets[0] - (-9.0)).abs() < 1e-5 && survs[0] == 0.0);
    assert!((rets[1] - 4.7).abs() < 1e-5 && survs[1] == 1.0);
    assert!((rets[2] - (-3.1)).abs() < 1e-5 && (survs[2] - 0.4).abs() < 1e-5);

    let mut unwt = TrajectoryAccumulator::new(1, 0.9, 10.0, false);
    unwt.accumulate_values(0, &[1.0], &[1.0]).unwrap();
    unwt.accumulate_values(1, &[100.0], &[0.0]).unwrap();
    let (ur, us) = unwt.finish().unwrap();
    assert!((ur[0] - 81.0).abs() < 1e-4 && us[0] == 0.0);
}

#[test]
fn discrete_and_continuous_planners_find_optimal_actions_and_match_chunked_crn() {
    let (d_space, c_space, scfg) =
        (discrete_space(4), continuous_space(2, -1.0, 1.0), SampleConfig::new(OdeSolver::Euler, 1));
    let root_d = zero_rollout_state(MockDiscreteWorld::new(true));
    let expected_opt = vec![Action::Discrete(2), Action::Discrete(1), Action::Discrete(3)];
    let expected_opt_ret = 2.0 + 0.95 * 4.0 + 0.95 * 0.95 * 8.0;
    let rand_d =
        random_baseline(MockDiscreteWorld::new(true), &root_d, 1234, |r| Action::Discrete(r.below(4) as u32));

    for (name, cfg) in [
        (
            "Exhaustive",
            PlannerConfig::exhaustive(3).with_discount(0.95).with_terminal_penalty(10.0).with_seed(7),
        ),
        (
            "BeamSearch",
            PlannerConfig::beam_search(3, 4).with_discount(0.95).with_terminal_penalty(10.0).with_seed(7),
        ),
        ("Cem", PlannerConfig::cem(3, 48, 8, 4).with_discount(0.95).with_terminal_penalty(10.0).with_seed(7)),
        (
            "Mppi",
            PlannerConfig::mppi(3, 64, 0.5)
                .with_iterations(3)
                .with_discount(0.95)
                .with_terminal_penalty(10.0)
                .with_seed(7),
        ),
    ] {
        let mut p = WorldPlanner::new(MockDiscreteWorld::new(true), scfg, d_space.clone(), cfg).unwrap();
        let res = p.plan_from_state(&root_d).unwrap();
        assert_eq!(res.action_sequence, expected_opt, "{name}");
        assert_eq!(res.best_action, Action::Discrete(2));
        assert!(
            res.survival_prob > 0.99
                && res.expected_return > rand_d + 8.0
                && (res.expected_return - expected_opt_ret).abs() < 1e-3
        );
        assert!(res.branches_evaluated > 0 && res.imagined_steps > 0);
    }

    // Chunked BeamSearch (batch_size=2) matches in-place BeamSearch identically under Shared CRN.
    let beam_cfg =
        PlannerConfig::beam_search(3, 4).with_discount(0.95).with_terminal_penalty(10.0).with_seed(7);
    let mut fast_beam =
        WorldPlanner::new(MockDiscreteWorld::new(true), scfg, d_space.clone(), beam_cfg.clone()).unwrap();
    let mut chunked_beam = WorldPlanner::from_engine(
        BatchedRolloutEngine::new(MockDiscreteWorld::new(true), scfg, 2, 7).unwrap(),
        d_space,
        beam_cfg,
    )
    .unwrap();
    assert_eq!(fast_beam.plan_from_state(&root_d).unwrap(), chunked_beam.plan_from_state(&root_d).unwrap());

    // Continuous planners within bounds, avoiding hazard, beating random.
    let root_c = zero_rollout_state(MockContinuousWorld::new());
    let rand_c = random_baseline(MockContinuousWorld::new(), &root_c, 555, |r| {
        Action::Continuous(vec![r.uniform(-1.0, 1.0), r.uniform(-1.0, 1.0)])
    });
    for (name, cfg, max_err) in [
        (
            "BeamSearch",
            PlannerConfig::beam_search(3, 6)
                .with_continuous_branch_factor(16)
                .with_std(0.7, 0.05)
                .with_discount(0.95)
                .with_terminal_penalty(10.0)
                .with_seed(11),
            0.65,
        ),
        (
            "Cem",
            PlannerConfig::cem(3, 48, 8, 5)
                .with_std(0.7, 0.05)
                .with_discount(0.95)
                .with_terminal_penalty(10.0)
                .with_seed(11),
            0.30,
        ),
        (
            "Mppi",
            PlannerConfig::mppi(3, 64, 0.5)
                .with_iterations(4)
                .with_std(0.7, 0.05)
                .with_discount(0.95)
                .with_terminal_penalty(10.0)
                .with_seed(11),
            0.30,
        ),
    ] {
        let mut p = WorldPlanner::new(MockContinuousWorld::new(), scfg, c_space.clone(), cfg).unwrap();
        let res = p.plan_from_state(&root_c).unwrap();
        assert_eq!(res.action_sequence.len(), 3);
        assert!(res.action_sequence.iter().all(|a| c_space.contains(a)));
        assert!(
            res.survival_prob > 0.95 && res.expected_return > rand_c + 3.0 && res.expected_return > 6.5,
            "{name}"
        );
        let u = res.best_action.as_continuous().unwrap();
        assert!(((u[0] - 0.75).powi(2) + (u[1] + 0.55).powi(2)).sqrt() < max_err, "{name}: {u:?}");
    }
}

#[test]
fn determinism_warm_start_and_custom_scorer_with_action_repeat() {
    let (d_space, c_space, scfg) =
        (discrete_space(4), continuous_space(2, -1.0, 1.0), SampleConfig::new(OdeSolver::Euler, 1));
    let (root_d, root_c) =
        (zero_rollout_state(MockDiscreteWorld::new(true)), zero_rollout_state(MockContinuousWorld::new()));
    for cfg in [
        PlannerConfig::exhaustive(2).with_seed(777),
        PlannerConfig::beam_search(3, 4).with_seed(777),
        PlannerConfig::cem(3, 16, 4, 2).with_seed(777),
        PlannerConfig::mppi(3, 16, 0.8).with_iterations(2).with_seed(777),
    ] {
        let mut p1 =
            WorldPlanner::new(MockDiscreteWorld::new(true), scfg, d_space.clone(), cfg.clone()).unwrap();
        let mut p2 = WorldPlanner::new(MockDiscreteWorld::new(true), scfg, d_space.clone(), cfg).unwrap();
        assert_eq!(p1.plan_from_state(&root_d).unwrap(), p2.plan_from_state(&root_d).unwrap());
    }

    // Discrete CEM warm-start shift & reset.
    let mut cem = WorldPlanner::new(
        MockDiscreteWorld::new(true),
        scfg,
        d_space.clone(),
        PlannerConfig::cem(3, 48, 8, 4).with_terminal_penalty(10.0).with_seed(19),
    )
    .unwrap();
    assert!(cem.warm_start_sequence().is_none());
    let r1 = cem.plan_from_state(&root_d).unwrap();
    let ws0 = cem.warm_start_sequence().unwrap();
    assert_eq!(ws0, vec![Action::Discrete(2), Action::Discrete(1), Action::Discrete(3)]);
    cem.advance_warm_start();
    assert_eq!(cem.warm_start_sequence().unwrap(), vec![ws0[1].clone(), ws0[2].clone(), Action::Discrete(0)]);
    cem.reset_warm_start();
    assert!(cem.warm_start_sequence().is_none());
    assert_eq!(r1, cem.plan_from_state(&root_d).unwrap());

    // Continuous MPPI auto-shift matches explicit shift (no double shift).
    let mcfg = PlannerConfig::mppi(3, 32, 0.5).with_iterations(2).with_seed(23);
    let mut m_auto =
        WorldPlanner::new(MockContinuousWorld::new(), scfg, c_space.clone(), mcfg.clone()).unwrap();
    let mut m_exp = WorldPlanner::new(MockContinuousWorld::new(), scfg, c_space, mcfg).unwrap();
    assert_eq!(m_auto.plan_from_state(&root_c).unwrap(), m_exp.plan_from_state(&root_c).unwrap());
    m_exp.advance_warm_start();
    assert_eq!(m_auto.plan_from_state(&root_c).unwrap(), m_exp.plan_from_state(&root_c).unwrap());

    // Custom BranchScorer + action_repeat without reward/done heads.
    let root_no_head = zero_rollout_state(MockDiscreteWorld::new(false));
    let mut plain = WorldPlanner::new(
        MockDiscreteWorld::new(false),
        scfg,
        d_space,
        PlannerConfig::exhaustive(2).with_action_repeat(2),
    )
    .unwrap();
    let pres = plain.plan_from_state(&root_no_head).unwrap();
    assert_eq!(
        (pres.expected_return, pres.survival_prob, pres.branches_evaluated, pres.imagined_steps),
        (0.0, 1.0, 16, 64)
    );
    let mut scorer = |ctx: &BranchScoreContext<'_>| -> Result<(Vec<f32>, Vec<f32>)> {
        assert!(ctx.step.frames.is_none());
        let (mut r, mut d) =
            (Vec::with_capacity(ctx.active_branches), Vec::with_capacity(ctx.active_branches));
        for a in ctx.actions.iter().take(ctx.active_branches) {
            match a {
                Action::Discrete(3) => {
                    r.push(5.0);
                    d.push(0.0);
                }
                Action::Discrete(1) => {
                    r.push(1.0);
                    d.push(1.0);
                }
                _ => {
                    r.push(0.0);
                    d.push(0.0);
                }
            }
        }
        Ok((r, d))
    };
    let sres = plain.plan_from_state_with_scorer(&root_no_head, &mut scorer).unwrap();
    let g = 0.99f32;
    assert_eq!(sres.action_sequence, vec![Action::Discrete(3), Action::Discrete(3)]);
    assert!(
        (sres.expected_return - 5.0 * (1.0 + g + g * g + g.powi(3))).abs() < 1e-3
            && sres.survival_prob == 1.0
    );
}

#[test]
fn real_flow_and_latent_world_models_plan_cpu_and_gpu() {
    let (space, scfg) = (discrete_space(3), SampleConfig::new(OdeSolver::Euler, 1));
    let mcfg = WorldModelConfig::new(
        WorldScale::TinyTest,
        [16, 16],
        2,
        WorldActionConfig::Discrete { num_actions: 3 },
    )
    .with_reward_done(true);
    let frames = vec![solid_image(16, 16, [20, 40, 80]), solid_image(16, 16, [40, 80, 120])];
    let mut planner = WorldPlanner::new(
        FlowWorldModel::new(mcfg, &mut Rng::seed(1)).unwrap(),
        scfg,
        space.clone(),
        PlannerConfig::beam_search(2, 2).with_seed(5),
    )
    .unwrap();
    let res: PlanResult = planner.plan_from_context_frames(&frames).unwrap();
    assert!(
        res.action_sequence.len() == 2
            && space.contains(&res.best_action)
            && res.expected_return.is_finite()
            && (0.0..=1.0).contains(&res.survival_prob)
    );

    planner.set_config(PlannerConfig::cem(2, 6, 2, 2).with_seed(5)).unwrap();
    let cem_res = planner.plan_from_context_frames_with_actions(&frames, &[Action::Discrete(1)]).unwrap();
    planner.set_config(PlannerConfig::mppi(2, 6, 1.0).with_seed(5)).unwrap();
    let mppi_res = planner.plan_from_context_frames(&frames).unwrap();
    assert!(space.contains(&cem_res.best_action) && cem_res.expected_return.is_finite());
    assert!(space.contains(&mppi_res.best_action) && mppi_res.expected_return.is_finite());

    // LatentFlowWorldModel CPU (verifies step_batch_latents skips VAE decode).
    let vcfg = WorldVaeConfig::new(4, 4).with_base_channels(16).with_groups(4);
    let fcfg = WorldModelConfig::new(
        WorldScale::TinyTest,
        [32, 32],
        2,
        WorldActionConfig::Discrete { num_actions: 3 },
    )
    .with_latent_channels(4)
    .with_reward_done(true);
    let latent = LatentFlowWorldModel::new(
        FlowWorldModel::new(fcfg.clone(), &mut Rng::seed(2)).unwrap(),
        WorldVae::new(vcfg.clone(), &mut Rng::seed(3)).unwrap(),
    )
    .unwrap();
    let mut lp =
        WorldPlanner::new(latent, scfg, space.clone(), PlannerConfig::cem(2, 4, 2, 1).with_seed(9)).unwrap();
    let lat_frames = vec![solid_image(32, 32, [60, 100, 140]), solid_image(32, 32, [70, 110, 150])];
    let mut skipped_decode = false;
    let mut check = |ctx: &BranchScoreContext<'_>| -> Result<(Vec<f32>, Vec<f32>)> {
        assert!(ctx.step.frames.is_none());
        skipped_decode = true;
        Ok((ctx.model_rewards.to_vec(), ctx.model_done_probs.to_vec()))
    };
    let lres = lp.plan_from_context_frames_with_scorer(&lat_frames, &[], &mut check).unwrap();
    assert!(skipped_decode && space.contains(&lres.best_action) && lres.expected_return.is_finite());

    // GPU LatentFlowWorldModel ForwardPlans replay.
    let Some(dev) = gpu() else { return };
    let mut gmodel = LatentFlowWorldModel::new(
        FlowWorldModel::new(
            WorldModelConfig::new(
                WorldScale::TinyTest,
                [32, 32],
                2,
                WorldActionConfig::Discrete { num_actions: 4 },
            )
            .with_latent_channels(4)
            .with_reward_done(true),
            &mut Rng::seed(11),
        )
        .unwrap(),
        WorldVae::new(vcfg, &mut Rng::seed(12)).unwrap(),
    )
    .unwrap();
    gmodel.to_device(dev).unwrap();
    gmodel.eval();
    let gspace = discrete_space(4);
    let mut gp =
        WorldPlanner::new(gmodel, scfg, gspace.clone(), PlannerConfig::beam_search(3, 2).with_seed(17))
            .unwrap();
    gp.engine_mut()
        .reset_tensor_broadcast(
            Tensor::randn([1, 8, 8, 8], 0.0, 0.5, &mut Rng::seed(3)).to_device(dev).unwrap(),
            Some(17),
        )
        .unwrap();
    let root = gp.engine().state().branch_state(0).unwrap();
    let r1 = gp.plan_from_state(&root).unwrap();
    let before = gp.engine().plan_replays();
    let r2 = gp.plan_from_state(&root).unwrap();
    assert!(
        gspace.contains(&r1.best_action)
            && gspace.contains(&r2.best_action)
            && r1.expected_return.is_finite()
            && r2.expected_return.is_finite()
    );
    assert!(gp.engine().plan_replays() > before, "refusal={:?}", gp.engine().plan_refusal());
}
