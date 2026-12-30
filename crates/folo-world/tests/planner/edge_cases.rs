//! Edge-case, precision, transactional-error, padding-lane, CRN invariance, and MPPI multimodal tests.

use folo_core::Tensor;
use folo_data::Image;
use folo_data::world::{Action, ActionSpace};
use folo_world::{
    BatchedNoiseMode, BatchedRolloutEngine, BranchScoreContext, BranchScorer, MemoryKind, OdeSolver,
    PlannerConfig, PlannerKind, Result, SampleConfig, StepScore, TrajectoryAccumulator, VelocityOutput,
    WorldError, WorldModel, WorldModelConfig, WorldPlanner, symlog_f32,
};

use super::common::*;
use super::{continuous_world, discrete_world, mk_planner, plan_state, zero_rollout_state};

// A callback forces immediate readback. Pass both probabilities through without
// rounding them to f32 or recovering the survival tail by subtraction.
pub(crate) struct Immediate;
impl BranchScorer for Immediate {
    fn score_step(&mut self, _: &BranchScoreContext<'_>) -> Result<(Vec<f32>, Vec<f32>)> {
        unreachable!()
    }

    fn score_step_f64(
        &mut self,
        ctx: &BranchScoreContext<'_>,
        done: &[f64],
        alive: &[f64],
        post_context: Option<&Tensor>,
    ) -> Result<StepScore> {
        assert!(post_context.is_some());
        Ok(StepScore {
            rewards: ctx.model_rewards.iter().copied().map(f64::from).collect(),
            done_probs: done.to_vec(),
            alive_probs: alive.to_vec(),
            terminal_bonus_survival_weighted: None,
            terminal_bonus_unweighted: None,
        })
    }
}

#[test]
fn gpu_batched_scores_match_immediate_scoring_and_restore_on_failure() -> Result<()> {
    use folo_nn::Module;

    let Some(dev) = gpu() else { return Ok(()) };
    let make = || {
        let model = make_flow(tiny_cfg(8, 2, 2).with_memory_channels(8).with_reward_done(true), 42, dev);
        mk_planner(model, &discrete_space(2), PlannerConfig::beam_search(2, 2))
    };
    let (mut batched, mut immediate) = (make(), make());
    let mut root = batched.engine().state().branch_state(0)?;
    (root.seed, root.step, root.rng_counter) = (81, 7, 13);
    let snapshot = |p: &WorldPlanner<folo_world::FlowWorldModel>| {
        let s = p.engine().state();
        (
            bits(&s.context),
            bits(&s.action_history),
            bits(s.memory.as_ref().unwrap()),
            s.seed,
            s.step,
            s.rng_counter,
            p.warm_start_sequence(),
        )
    };
    for cfg in [
        PlannerConfig::beam_search(2, 2).with_action_repeat(2),
        PlannerConfig::exhaustive(3),
        PlannerConfig::mppi(3, 4, 1.0),
        // Cross the 16-transition readback boundary in both a full and a padded chunk.
        PlannerConfig::cem(6, 5, 2, 1).with_action_repeat(3).with_noise_mode(BatchedNoiseMode::Independent),
    ] {
        batched.set_config(cfg.clone())?;
        immediate.set_config(cfg)?;
        assert_eq!(
            batched.plan_from_state(&root)?,
            immediate.plan_from_state_with_scorer(&root, &mut Immediate)?
        );
        assert_eq!(snapshot(&batched), snapshot(&immediate));
    }

    let before = snapshot(&batched);
    let bias = batched
        .engine()
        .model()
        .named_parameters()
        .into_iter()
        .find(|(name, _)| name.ends_with("reward_out.bias"))
        .unwrap()
        .1;
    let saved = bias.to_device(folo_core::Device::Cpu)?;
    let set = |x: &Tensor| folo_core::with_no_grad(|| bias.copy_from(&x.to_device(dev)?));
    set(&t_f32(&[100.], [1]))?;
    let err = batched.plan_from_state(&root).unwrap_err();
    assert!(err.to_string().contains("symexp"), "{err}");
    assert_eq!(snapshot(&batched), before);
    set(&saved)?;
    assert_eq!(
        batched.plan_from_state(&root)?,
        immediate.plan_from_state_with_scorer(&root, &mut Immediate)?
    );
    assert_eq!(snapshot(&batched), snapshot(&immediate));
    Ok(())
}

/// Rewards depend on the noise, the action and everything imagined before.
#[test]
fn exhaustive_search_imagines_shared_prefixes_once() {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    let calls = Arc::new(AtomicUsize::new(0));
    let make = || {
        let calls = calls.clone();
        FnWorldModel::new(tiny_cfg(8, 1, 3).with_reward_done(true), move |x, context, _, _, action| {
            calls.fetch_add(1, Ordering::Relaxed);
            let b = x.dims()[0];
            let (xs, cs, acts) = (f32s(x), f32s(context), action.to_vec::<u32>()?);
            let (sx, sc) = (xs.len() / b, cs.len() / b);
            let (mut velocity, mut rew, mut done) = (xs.clone(), Vec::new(), Vec::new());
            for i in 0..b {
                let state = cs[i * sc..(i + 1) * sc].iter().sum::<f32>() / sc as f32;
                let act = acts[i] as f32 - 1.0;
                velocity[i * sx..(i + 1) * sx].iter_mut().for_each(|v| *v += 0.3 * act - 0.5 * state);
                rew.push(symlog_f32(state * act + 0.1 * xs[i * sx]));
                done.extend([0.0, -3.0 + state]);
            }
            Ok(VelocityOutput {
                velocity: Tensor::from_vec(velocity, x.dims())?,
                reward: Some(Tensor::from_vec(rew, [b, 1])?),
                done_logits: Some(Tensor::from_vec(done, [b, 2])?),
                memory_out: None,
            })
        })
    };
    let root = zero_rollout_state(make());
    // Batched steps per action. A batch of 4 splits the 3, 9 and 27 prefixes into 1, 3 and 7 groups.
    for (batch, repeat, shared_steps) in [(4, 1, 11), (4, 2, 11), (1, 1, 39), (27, 1, 3), (32, 1, 3)] {
        let sample = SampleConfig::new(OdeSolver::Euler, 1);
        let engine = BatchedRolloutEngine::new(make(), sample, batch, 0).unwrap();
        let config = PlannerConfig::exhaustive(3).with_action_repeat(repeat).with_seed(5);
        let mut planner = WorldPlanner::from_engine(engine, discrete_space(3), config).unwrap();
        calls.store(0, Ordering::Relaxed);
        let shared = planner.plan_from_state(&root).unwrap();
        let shared_calls = calls.swap(0, Ordering::Relaxed);
        let full = planner.plan_from_state_with_scorer(&root, &mut Immediate).unwrap();
        assert!(shared.expected_return.abs() > 1e-3);
        assert_eq!(shared, full, "batch {batch} repeat {repeat}");
        assert_eq!(shared_calls, shared_steps * repeat, "batch {batch} repeat {repeat}");
        assert_eq!(calls.load(Ordering::Relaxed), 27usize.div_ceil(batch) * 3 * repeat);
    }
}

/// Counts steps in its memory and returns it in one of two alternating buffers, so every memory it hands out is
/// overwritten two evaluations later. Each step's reward is half the count.
struct ReusedMemory {
    cfg: WorldModelConfig,
    buffers: [Tensor; 2],
    batch: usize,
    calls: std::sync::atomic::AtomicUsize,
}

impl ReusedMemory {
    fn new(batch: usize) -> Self {
        Self {
            cfg: tiny_cfg(8, 1, 2).with_reward_done(true),
            buffers: std::array::from_fn(|_| Tensor::zeros([batch, 1, 1, 1])),
            batch,
            calls: Default::default(),
        }
    }

    /// All branches share one count, which each buffer holds once and broadcasts.
    fn broadcast(batch: usize) -> Self {
        Self { batch, ..Self::new(1) }
    }
}

impl folo_nn::Module for ReusedMemory {}

impl WorldModel for ReusedMemory {
    fn config(&self) -> &WorldModelConfig {
        &self.cfg
    }
    fn memory_shape(&self, batch: usize, _: [usize; 2]) -> Option<[usize; 4]> {
        Some([batch, 1, 1, 1])
    }
    fn predict_velocity(
        &self,
        _: &Tensor,
        _: &Tensor,
        _: &Tensor,
        _: &Tensor,
        _: &Tensor,
    ) -> Result<VelocityOutput> {
        unreachable!("the engine passes memory")
    }
    fn predict_velocity_with_memory(
        &self,
        x: &Tensor,
        _: &Tensor,
        _: &Tensor,
        _: &Tensor,
        _: &Tensor,
        memory: Option<&Tensor>,
    ) -> Result<VelocityOutput> {
        let b = x.dims()[0];
        let call = self.calls.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        assert_eq!(b, self.batch);
        let buffer = &self.buffers[call % 2];
        let memory = memory.expect("stateful model").narrow(0, 0, buffer.dims()[0])?;
        buffer.copy_from(&memory.add_scalar(1.0)?)?;
        let out = buffer.broadcast_to([b, 1, 1, 1])?;
        let rewards = f32s(&out).into_iter().map(|count| symlog_f32(0.5 * count)).collect();
        Ok(VelocityOutput {
            velocity: Tensor::zeros_like(x)?,
            reward: Some(Tensor::from_vec(rewards, [b, 1])?),
            done_logits: Some(Tensor::from_vec([0.0f32, -30.0].repeat(b), [b, 2])?),
            memory_out: Some(out),
        })
    }
}

#[test]
fn exhaustive_search_keeps_the_memory_of_each_prefix() {
    let sample = SampleConfig::new(OdeSolver::Euler, 1);
    let config = PlannerConfig::exhaustive(3).with_discount(1.0);
    let mut engine = BatchedRolloutEngine::new(ReusedMemory::new(2), sample, 2, 0).unwrap();
    engine.reset_tensor(Tensor::zeros([2, 3, 8, 8]), Some(1)).unwrap();
    let root = engine.fork_state().branch_state(0).unwrap();
    let mut planner = WorldPlanner::from_engine(engine, discrete_space(2), config).unwrap();
    // Every sequence counts 1, 2, 3. A parent overwritten by another branch would count further.
    let plan = planner.plan_from_state(&root).unwrap();
    assert!((plan.expected_return - 3.0).abs() < 1e-5, "{}", plan.expected_return);

    for kind in [MemoryKind::ConvGru, MemoryKind::DeltaNet] {
        let cfg = tiny_cfg(8, 2, 2).with_memory_channels(8).with_memory_kind(kind).with_reward_done(true);
        let make = || make_flow(cfg.clone(), 42, folo_core::Device::Cpu);
        let mut warm = BatchedRolloutEngine::new(make(), sample, 1, 0).unwrap();
        warm.reset_tensor(Tensor::full([1, 6, 8, 8], 0.4), Some(9)).unwrap();
        warm.step_batch_latents(&[Action::Discrete(1)]).unwrap();
        let root = warm.fork_state().branch_state(0).unwrap();
        let engine = BatchedRolloutEngine::new(make(), sample, 3, 0).unwrap();
        let config = PlannerConfig::exhaustive(3);
        let mut planner = WorldPlanner::from_engine(engine, discrete_space(2), config).unwrap();
        let shared = planner.plan_from_state(&root).unwrap();
        let full = planner.plan_from_state_with_scorer(&root, &mut Immediate).unwrap();
        assert_eq!(shared.action_sequence, full.action_sequence, "{kind:?}");
        assert!((shared.expected_return - full.expected_return).abs() < 1e-6, "{kind:?}");
        assert!((shared.survival_prob - full.survival_prob).abs() < 1e-6, "{kind:?}");
    }
}

#[test]
fn every_planner_keeps_its_states_when_the_model_reuses_memory_buffers() {
    let euler = |steps| SampleConfig::new(OdeSolver::Euler, steps);
    let samples = [euler(1), euler(3), euler(1).with_cfg_scale(1.5), euler(2).with_antithetic_mean(true)];
    let base = PlannerConfig::exhaustive(3).with_discount(1.0);
    let sampling =
        |kind| PlannerConfig { kind, num_samples: 4, num_elites: 2, iterations: 2, ..base.clone() };
    let configs = [
        base.clone(),
        PlannerConfig { kind: PlannerKind::BeamSearch, beam_width: 2, ..base.clone() },
        sampling(PlannerKind::Cem),
        sampling(PlannerKind::Mppi),
    ];
    let models: [fn(usize) -> ReusedMemory; 2] = [ReusedMemory::new, ReusedMemory::broadcast];
    let cases = models.iter().flat_map(|model| [1, 2].map(|batch| (model, batch)));
    for ((model, batch), sample) in cases.flat_map(|case| samples.map(|sample| (case, sample))) {
        for config in &configs {
            let model = model(batch);
            let shared = model.buffers[0].dims()[0] < batch;
            let mut engine = BatchedRolloutEngine::new(model, sample, batch, 0).unwrap();
            engine.reset_tensor(Tensor::zeros([batch, 3, 8, 8]), Some(1)).unwrap();
            engine.step_batch_latents(&vec![Action::Discrete(0); batch]).unwrap();
            // The root memory is one of the model's own buffers. It counts 1, so each plan counts 2, 3, 4.
            let root = engine.fork_state().branch_state(0).unwrap();
            let mut planner = WorldPlanner::from_engine(engine, discrete_space(2), config.clone()).unwrap();
            let plan = planner.plan_from_state(&root).unwrap();
            assert!(
                (plan.expected_return - 4.5).abs() < 1e-5,
                "{sample:?} {batch} {shared} {plan:?} {config:?}"
            );
        }
    }
}

#[test]
fn failed_plan_restores_memory_the_model_has_overwritten() {
    struct Fails(usize);
    impl BranchScorer for Fails {
        fn score_step(&mut self, ctx: &BranchScoreContext<'_>) -> Result<(Vec<f32>, Vec<f32>)> {
            self.0 += 1;
            if self.0 == 3 {
                return Err(WorldError::Invalid("scorer failed".into()));
            }
            Ok((ctx.model_rewards.to_vec(), vec![0.0; ctx.model_rewards.len()]))
        }
    }
    let sample = SampleConfig::new(OdeSolver::Euler, 1);
    let mut engine = BatchedRolloutEngine::new(ReusedMemory::new(1), sample, 1, 0).unwrap();
    engine.reset_tensor(Tensor::zeros([1, 3, 8, 8]), Some(1)).unwrap();
    engine.step_batch_latents(&[Action::Discrete(0)]).unwrap();
    let root = engine.fork_state().branch_state(0).unwrap();
    let config = PlannerConfig::exhaustive(3);
    let mut planner = WorldPlanner::from_engine(engine, discrete_space(2), config).unwrap();
    assert!(planner.plan_from_state_with_scorer(&root, &mut Fails(0)).is_err());
    assert_eq!(f32s(planner.engine().state().memory.as_ref().unwrap()), [1.0]);
}

fn noise_sensitive_world(num_actions: usize, poison_from: Option<usize>) -> impl WorldModel {
    FnWorldModel::new(
        tiny_cfg(8, 1, num_actions).with_reward_done(true),
        move |x_t, context, _, _, action| {
            let (b, c, h, w) = context.dims4()?;
            let (x_vals, acts, stride) = (f32s(x_t), action.to_vec::<u32>()?, c * h * w);
            let (mut rew, mut done) = (Vec::with_capacity(b), Vec::with_capacity(b * 2));
            for (bi, &act) in acts.iter().enumerate().take(b) {
                if poison_from.is_some_and(|p| bi >= p) {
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
        },
    )
}

fn zero_head_model(cfg: WorldModelConfig) -> impl WorldModel {
    FnWorldModel::new(cfg, |x, _, _, _, _| Ok(vel_only(Tensor::zeros_like(x)?)))
}

#[test]
fn mppi_multimodal_honesty_and_transactional_recovery() {
    let d_cfg = tiny_cfg(8, 1, 2);
    let root_d = zero_rollout_state(zero_head_model(d_cfg.clone()));
    let mut dp = mk_planner(
        zero_head_model(d_cfg),
        &discrete_space(2),
        PlannerConfig::mppi(2, 32, 0.25).with_discount(1.0).with_terminal_penalty(20.0).with_seed(13),
    );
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
    assert_abs_lt(rd.expected_return, 5.0, 1e-4, "mppi disc ret");
    assert_abs_lt(rd.survival_prob, 1.0, 1e-4, "mppi disc surv");

    let c_cfg = tiny_cont_cfg(8, 1, 1);
    let root_c = zero_rollout_state(zero_head_model(c_cfg.clone()));
    let mut cp = mk_planner(
        zero_head_model(c_cfg),
        &continuous_space_range(1, -1.0, 1.0),
        PlannerConfig::mppi(1, 32, 0.25)
            .with_std(0.8, 0.05)
            .with_discount(1.0)
            .with_terminal_penalty(20.0)
            .with_seed(17),
    );
    let mut c_scorer = |ctx: &BranchScoreContext<'_>| -> Result<(Vec<f32>, Vec<f32>)> {
        Ok(ctx
            .actions
            .iter()
            .map(|a| if a.as_continuous().unwrap()[0].abs() < 0.4 { (0.0, 0.99) } else { (5.0, 0.0) })
            .unzip())
    };
    let rc = cp.plan_from_state_with_scorer(&root_c, &mut c_scorer).unwrap();
    assert!(rc.best_action.as_continuous().unwrap()[0].abs() >= 0.4);
    assert_abs_lt(rc.expected_return, 5.0, 1e-4, "mppi cont ret");
    assert_abs_lt(rc.survival_prob, 1.0, 1e-4, "mppi cont surv");

    let (space, cfg, root, frames) = (
        discrete_space(4),
        PlannerConfig::cem(3, 16, 4, 2).with_terminal_penalty(10.0).with_seed(31),
        zero_rollout_state(discrete_world(true)),
        [Image::new(8, 8, [0, 0, 0])],
    );
    let mut fail_mid = |ctx: &BranchScoreContext<'_>| -> Result<(Vec<f32>, Vec<f32>)> {
        if ctx.horizon_step == 1 {
            return Err(WorldError::Invalid("injected".into()));
        }
        Ok((ctx.model_rewards.to_vec(), ctx.model_done_probs.to_vec()))
    };
    for use_frames in [false, true] {
        let (mut p, mut pref) = (
            mk_planner(discrete_world(true), &space, cfg.clone()),
            mk_planner(discrete_world(true), &space, cfg.clone()),
        );
        let run = |pl: &mut WorldPlanner<_>| {
            if use_frames {
                pl.plan_from_context_frames(&frames).unwrap()
            } else {
                pl.plan_from_state(&root).unwrap()
            }
        };
        assert_eq!(run(&mut p), run(&mut pref));
        let pre = (p.engine().state().step, p.engine().state().rng_counter, p.warm_start_sequence());
        let err = if use_frames {
            p.plan_from_context_frames_with_scorer(&frames, &[], &mut fail_mid)
        } else {
            p.plan_from_state_with_scorer(&root, &mut fail_mid)
        };
        assert!(err.is_err());
        assert_eq!((p.engine().state().step, p.engine().state().rng_counter, p.warm_start_sequence()), pre);
        assert_eq!(run(&mut p), run(&mut pref));
    }
}

#[test]
fn f64_precision_overflow_padding_isolation_and_crn_invariance() {
    let (scfg, root) = (SampleConfig::new(OdeSolver::Euler, 1), zero_rollout_state(discrete_world(false)));

    let mut exh = mk_planner(
        discrete_world(false),
        &discrete_space(4),
        PlannerConfig::exhaustive(2).with_discount(1.0),
    );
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

    let bcfg = PlannerConfig::beam_search(2, 2).with_discount(1.0);
    let mut ovf = |ctx: &BranchScoreContext<'_>| -> Result<(Vec<f32>, Vec<f32>)> {
        Ok((vec![2.0e38; ctx.active_branches], vec![0.0; ctx.active_branches]))
    };
    let mut bf = mk_planner(discrete_world(false), &discrete_space(4), bcfg.clone());
    let mut bc =
        WorldPlanner::from_engine(batched_e(discrete_world(false), scfg, 1, 0), discrete_space(4), bcfg)
            .unwrap();
    assert!(
        bf.plan_from_state_with_scorer(&root, &mut ovf).is_err()
            && bc.plan_from_state_with_scorer(&root, &mut ovf).is_err()
    );

    let proot = zero_rollout_state(noise_sensitive_world(2, None));
    let mut pp = WorldPlanner::from_engine(
        batched_e(noise_sensitive_world(2, Some(2)), scfg, 4, 7),
        discrete_space(2),
        PlannerConfig::exhaustive(1).with_noise_mode(BatchedNoiseMode::Independent),
    )
    .unwrap();
    assert!(pp.plan_from_state(&proot).unwrap().expected_return.is_finite());

    let mut acc = TrajectoryAccumulator::new(2, 1.0, 0.0, true);
    acc.accumulate_values(0, &[1.0, 2.0], &[0.0, 0.0]).unwrap();
    assert!(
        acc.accumulate_values(1, &[10.0, f32::NAN], &[0.0, 0.0]).is_err() && acc.returns_f64() == [1.0, 2.0]
    );
    let mut seng = batched_e(discrete_world(true), scfg, 2, 0);
    seng.reset_from_rollout_state(&root).unwrap();
    let mut step = seng.step_batch_latents(&disc_acts(&[0, 1])).unwrap();
    assert!(acc.accumulate_step(&step, 2, 0, 0, 0, &[Action::Discrete(0)], None).is_err());
    step.reward_tensor = Some(t_f32(&[0.0, 0.0], [2, 1]));
    step.done_logits = Some(t_f32(&[0.0, 20.0, 0.0, 22.0], [2, 2]));
    let mut tacc = TrajectoryAccumulator::new(2, 1.0, 0.0, true);
    tacc.accumulate_step(&step, 2, 0, 0, 0, &disc_acts(&[0, 1]), None).unwrap();
    let (s0, s1) =
        ((-20.0_f64).exp() / (1.0 + (-20.0_f64).exp()), (-22.0_f64).exp() / (1.0 + (-22.0_f64).exp()));
    assert!(
        (tacc.survivals_f64()[0] - s0).abs() < 1e-14
            && (tacc.survivals_f64()[1] - s1).abs() < 1e-14
            && tacc.survivals_f64()[0] > tacc.survivals_f64()[1]
    );

    let (space3, nroot) = (discrete_space(3), zero_rollout_state(noise_sensitive_world(3, None)));
    for cfg in [
        PlannerConfig::exhaustive(2).with_seed(42),
        PlannerConfig::beam_search(2, 2).with_seed(42),
        PlannerConfig::cem(2, 8, 3, 2).with_seed(42),
        PlannerConfig::mppi(2, 8, 0.8).with_iterations(2).with_seed(42),
    ] {
        let rf = plan_state(noise_sensitive_world(3, None), &space3, cfg.clone(), &nroot);
        for b in [1usize, 3] {
            let mut pb = WorldPlanner::from_engine(
                batched_e(noise_sensitive_world(3, None), scfg, b, 42),
                space3.clone(),
                cfg.clone(),
            )
            .unwrap();
            assert_eq!(rf, pb.plan_from_state(&nroot).unwrap());
        }
    }
    let ps = plan_state(
        noise_sensitive_world(3, None),
        &space3,
        PlannerConfig::exhaustive(2).with_noise_mode(BatchedNoiseMode::Shared).with_seed(42),
        &nroot,
    );
    let pi = plan_state(
        noise_sensitive_world(3, None),
        &space3,
        PlannerConfig::exhaustive(2).with_noise_mode(BatchedNoiseMode::Independent).with_seed(42),
        &nroot,
    );
    assert_ne!(ps.expected_return, pi.expected_return);

    let fixed = ActionSpace::Continuous {
        dim: 2,
        names: vec!["p".into(), "f".into()],
        low: vec![0.25, -0.5],
        high: vec![0.25, 0.5],
    };
    let croot = zero_rollout_state(continuous_world());
    for cfg in [
        PlannerConfig::beam_search(1, 1).with_continuous_branch_factor(1),
        PlannerConfig::cem(1, 1, 1, 1),
        PlannerConfig::mppi(1, 1, 1.0),
    ] {
        let r = WorldPlanner::from_engine(batched_e(continuous_world(), scfg, 1, 5), fixed.clone(), cfg)
            .unwrap()
            .plan_from_state(&croot)
            .unwrap();
        assert!(
            r.action_sequence.len() == 1
                && fixed.contains(&r.best_action)
                && r.best_action.as_continuous().unwrap()[0] == 0.25
                && r.expected_return.is_finite()
        );
    }
    let mut wp = mk_planner(
        noise_sensitive_world(3, None),
        &space3,
        PlannerConfig::cem(2, 8, 3, 2).with_action_repeat(1),
    );
    let _ = wp.plan_from_state(&nroot).unwrap();
    assert!(wp.warm_start_sequence().is_some());
    for cfg in [
        PlannerConfig::cem(2, 8, 3, 2).with_action_repeat(2),
        PlannerConfig::cem(3, 8, 3, 2).with_action_repeat(2),
    ] {
        wp.set_config(cfg).unwrap();
        assert!(wp.warm_start_sequence().is_none());
        let _ = wp.plan_from_state(&nroot).unwrap();
    }
}
