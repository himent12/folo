//! Unit tests for [`super::WorldRuntime`] codec packing, option validation, and step transaction guards.

use folo_core::Tensor;
use folo_data::world::{Action, EnvConfig, create_env};
use folo_world::{FlowWorldModel, OdeSolver, SampleConfig, WorldActionConfig, WorldWeightsMeta};

use super::step::{StepTxnGuard, neg_one_planar_to_rgba};
use super::*;
use crate::detector::BackendChoice;

#[test]
fn neg_one_planar_to_rgba_matches_folo_world_codec() {
    let vals = vec![
        -1.0f32,
        0.0,
        1.0,
        f32::NAN, // R
        -2.0,
        0.5,
        2.0,
        f32::INFINITY, // G
        -0.5,
        -0.25,
        0.25,
        f32::NEG_INFINITY, // B
    ];
    let rgba = neg_one_planar_to_rgba(&vals, 2, 2).unwrap();
    let t = Tensor::from_vec(vals, [1, 3, 2, 2]).unwrap();
    let img = folo_world::neg_one_tensor_to_image(&t).unwrap();
    assert_eq!(rgba.len(), 16);
    for i in 0..4 {
        assert_eq!(&rgba[i * 4..i * 4 + 3], &img.data[i * 3..i * 3 + 3]);
        assert_eq!(rgba[i * 4 + 3], 255);
    }
    assert!(neg_one_planar_to_rgba(&[0.0; 11], 2, 2).is_err());
}

#[test]
fn world_options_validate_edge_cases() {
    assert!(WorldLoadOptions::default().validate().is_ok());
    assert!(WorldLoadOptions { denoise_steps: Some(0), ..Default::default() }.validate().is_err());

    let base = SampleConfig::default();
    assert!(WorldStepOptions::default().apply_to(&base).is_ok());
    assert!(WorldStepOptions { denoise_steps: Some(0), ..Default::default() }.apply_to(&base).is_err());
    assert!(WorldStepOptions { cfg_scale: Some(-0.1), ..Default::default() }.apply_to(&base).is_err());
    assert!(WorldStepOptions { cfg_scale: Some(f32::NAN), ..Default::default() }.apply_to(&base).is_err());
    assert!(
        WorldStepOptions { cfg_scale: Some(f32::INFINITY), ..Default::default() }.apply_to(&base).is_err()
    );
    let applied =
        WorldStepOptions { solver: Some(OdeSolver::Heun), denoise_steps: Some(2), cfg_scale: Some(1.5) }
            .apply_to(&base)
            .unwrap();
    assert_eq!((applied.solver, applied.num_steps, applied.cfg_scale), (OdeSolver::Heun, 2, 1.5));
}

#[test]
fn step_txn_generation_and_in_flight_guard_work_cleanly() {
    let mut rng = folo_core::rng::Rng::seed(1);
    let cfg = folo_world::WorldModelConfig::new(
        folo_world::WorldScale::TinyTest,
        [32, 32],
        2,
        WorldActionConfig::Discrete { num_actions: 9 },
    );
    let model = FlowWorldModel::new(cfg.clone(), &mut rng).unwrap();
    let arena_space =
        create_env("arena", EnvConfig { resolution: [32, 32], ..Default::default() }).unwrap().action_space();
    let meta = WorldWeightsMeta::new(cfg, OdeSolver::Euler, 1, Some(arena_space)).unwrap();
    let bytes = folo_world::write_world_weights_to_bytes(&model, &meta, None).unwrap();
    let rt = pollster::block_on(WorldRuntime::load(
        bytes,
        WorldLoadOptions { backend: BackendChoice::Cpu, denoise_steps: Some(1), ..Default::default() },
    ))
    .unwrap();
    rt.reset_env("arena", 7).unwrap();

    // 1. Stale `expected_gen` (simulating a same-turn reset/restore after JS step() entry) cancels cleanly.
    let gen0 = rt.generation();
    rt.reset_env("arena", 8).unwrap();
    let stale =
        pollster::block_on(rt.step_action_at(Action::Discrete(1), WorldStepOptions::default(), Some(gen0)))
            .unwrap_err();
    assert!(stale.contains("cancelled"), "{stale}");
    assert_eq!(rt.inner.borrow().engine.state().step, 0);
    assert_eq!(rt.inner.borrow().in_flight_gen, None);

    // 2. While `in_flight_gen` is active, an overlapping `step` is rejected, and dropping `StepTxnGuard`
    //    clears `in_flight_gen` cleanly so subsequent steps succeed.
    let gen1 = rt.generation();
    rt.inner.borrow_mut().in_flight_gen = Some(gen1);
    {
        let _guard = StepTxnGuard { inner: &rt.inner, generation: gen1 };
        let overlap = pollster::block_on(rt.step_discrete(1, WorldStepOptions::default())).unwrap_err();
        assert!(overlap.contains("already in flight"), "{overlap}");
        // `fork()` while a step is in flight captures the pre-step consistent pair (step 0).
        let h = rt.fork();
        assert_eq!(rt.inner.borrow().snapshots.get(&h).unwrap().state.step, 0);
        rt.drop_snapshot(h);
    }
    assert_eq!(rt.inner.borrow().in_flight_gen, None);
    let ok = pollster::block_on(rt.step_discrete(1, WorldStepOptions::default())).unwrap();
    assert_eq!(ok.step, 1);
}

#[test]
fn world_plan_options_resolve_defaults_and_reject_invalid_configs() {
    let disc = ActionSpace::Discrete { names: vec!["idle".into(), "left".into(), "right".into()] };
    let cont = ActionSpace::Continuous {
        dim: 2,
        names: vec!["steer".into(), "throttle".into()],
        low: vec![-1.0, 0.0],
        high: vec![1.0, 1.0],
    };
    let base = SampleConfig::new(OdeSolver::Euler, 2);

    // Smart strategy defaults: Beam for discrete, Cem for continuous.
    let (cfg_d, sc_d) = WorldPlanOptions::default().resolve(&disc, &base, 42).unwrap();
    assert_eq!(
        (cfg_d.kind, cfg_d.horizon, cfg_d.beam_width, cfg_d.seed, sc_d.num_steps),
        (folo_world::PlannerKind::BeamSearch, 6, 8, 42, 2)
    );
    let (cfg_c, _) = WorldPlanOptions::default().resolve(&cont, &base, 99).unwrap();
    assert_eq!(
        (cfg_c.kind, cfg_c.horizon, cfg_c.num_samples, cfg_c.num_elites, cfg_c.iterations, cfg_c.seed),
        (folo_world::PlannerKind::Cem, 6, 32, 8, 3, 99)
    );

    // Small CEM budget auto-scales default elites instead of failing with `num_elites > num_samples`.
    let (cfg_small_cem, _) = WorldPlanOptions {
        strategy: Some(WorldPlanStrategy::Cem),
        branches: Some(4),
        horizon: Some(2),
        ..Default::default()
    }
    .resolve(&disc, &base, 0)
    .unwrap();
    assert_eq!((cfg_small_cem.num_samples, cfg_small_cem.num_elites), (4, 1));

    // MPPI defaults to 1 iteration unless overridden.
    let (cfg_mppi, _) = WorldPlanOptions { strategy: Some(WorldPlanStrategy::Mppi), ..Default::default() }
        .resolve(&cont, &base, 0)
        .unwrap();
    assert_eq!(cfg_mppi.iterations, 1);

    // Serde accepts camelCase + aliases (`beam_search`, `numSamples`, `budget`, `numElites`).
    let parsed: WorldPlanOptions = serde_json::from_str(
        r#"{"strategy":"beam_search","horizon":3,"budget":12,"beamWidth":2,"discount":0.95,"noiseMode":"independent"}"#,
    )
    .unwrap();
    assert_eq!(
        (parsed.strategy, parsed.horizon, parsed.branches, parsed.beam_width, parsed.noise_mode),
        (Some(WorldPlanStrategy::Beam), Some(3), Some(12), Some(2), Some(WorldNoiseMode::Independent))
    );

    // Reject invalid configs cleanly.
    let bad_disc = [
        WorldPlanOptions { horizon: Some(0), ..Default::default() },
        WorldPlanOptions { branches: Some(0), ..Default::default() },
        WorldPlanOptions { beam_width: Some(0), ..Default::default() },
        WorldPlanOptions { iterations: Some(0), ..Default::default() },
        WorldPlanOptions { elites: Some(0), ..Default::default() },
        WorldPlanOptions { action_repeat: Some(0), ..Default::default() },
        WorldPlanOptions { discount: Some(0.0), ..Default::default() },
        WorldPlanOptions { discount: Some(1.1), ..Default::default() },
        WorldPlanOptions { terminal_penalty: Some(-0.5), ..Default::default() },
        WorldPlanOptions { temperature: Some(0.0), ..Default::default() },
        WorldPlanOptions { momentum: Some(1.0), ..Default::default() },
        WorldPlanOptions { init_std: Some(0.1), min_std: Some(0.2), ..Default::default() },
        WorldPlanOptions {
            strategy: Some(WorldPlanStrategy::Cem),
            branches: Some(4),
            elites: Some(5),
            ..Default::default()
        },
        WorldPlanOptions {
            strategy: Some(WorldPlanStrategy::Exhaustive),
            horizon: Some(3),
            branches: Some(10), // 3^3 = 27 > 10
            ..Default::default()
        },
        WorldPlanOptions { denoise_steps: Some(0), ..Default::default() },
        WorldPlanOptions { cfg_scale: Some(-1.0), ..Default::default() },
    ];
    for opts in bad_disc {
        assert!(opts.resolve(&disc, &base, 0).is_err(), "expected error for {opts:?}");
    }
    // Exhaustive is invalid on continuous action spaces.
    assert!(
        WorldPlanOptions {
            strategy: Some(WorldPlanStrategy::Exhaustive),
            horizon: Some(1),
            ..Default::default()
        }
        .resolve(&cont, &base, 0)
        .is_err()
    );
}

#[test]
fn async_gpu_driver_matches_cpu_world_planner_and_enforces_txn_guards() {
    let mut rng = folo_core::rng::Rng::seed(11);
    let cfg = folo_world::WorldModelConfig::new(
        folo_world::WorldScale::TinyTest,
        [32, 32],
        2,
        WorldActionConfig::Discrete { num_actions: 4 },
    )
    .with_reward_done(true);
    let model = FlowWorldModel::new(cfg.clone(), &mut rng).unwrap();
    let space =
        ActionSpace::Discrete { names: vec!["idle".into(), "up".into(), "down".into(), "fire".into()] };
    let meta = WorldWeightsMeta::new(cfg, OdeSolver::Euler, 1, Some(space)).unwrap();
    let bytes = folo_world::write_world_weights_to_bytes(&model, &meta, None).unwrap();
    let rt = pollster::block_on(WorldRuntime::load(
        bytes,
        WorldLoadOptions {
            backend: BackendChoice::Cpu,
            denoise_steps: Some(1),
            seed: Some(5),
            ..Default::default()
        },
    ))
    .unwrap();
    let frame = vec![128u8; 32 * 32 * 4];
    rt.reset_rgba(&[frame.as_slice()], 32, 32, Some(7)).unwrap();

    // Every strategy on the async WebGPU driver must match CPU WorldPlanner bit-for-bit on action & return.
    for opts in [
        WorldPlanOptions {
            strategy: Some(WorldPlanStrategy::Exhaustive),
            horizon: Some(2),
            branches: Some(16),
            warm_start: Some(false),
            seed: Some(13),
            ..Default::default()
        },
        WorldPlanOptions {
            strategy: Some(WorldPlanStrategy::Beam),
            horizon: Some(2),
            beam_width: Some(2),
            warm_start: Some(false),
            seed: Some(13),
            ..Default::default()
        },
        WorldPlanOptions {
            strategy: Some(WorldPlanStrategy::Cem),
            horizon: Some(2),
            branches: Some(6),
            elites: Some(2),
            iterations: Some(2),
            warm_start: Some(false),
            seed: Some(13),
            ..Default::default()
        },
        WorldPlanOptions {
            strategy: Some(WorldPlanStrategy::Mppi),
            horizon: Some(2),
            branches: Some(6),
            iterations: Some(2),
            temperature: Some(0.5),
            warm_start: Some(false),
            seed: Some(13),
            ..Default::default()
        },
    ] {
        let cpu_res = pollster::block_on(rt.plan(opts.clone())).unwrap();
        let async_res = pollster::block_on(rt.plan_via_async_driver_for_test(opts.clone())).unwrap();
        assert_eq!(cpu_res.strategy, async_res.strategy, "{opts:?}");
        assert_eq!(cpu_res.action, async_res.action, "{opts:?}");
        assert_eq!(cpu_res.action_index, async_res.action_index, "{opts:?}");
        assert_eq!(cpu_res.action_name, async_res.action_name, "{opts:?}");
        assert_eq!(cpu_res.action_sequence, async_res.action_sequence, "{opts:?}");
        assert_eq!(cpu_res.branches_evaluated, async_res.branches_evaluated, "{opts:?}");
        assert_eq!(cpu_res.imagined_steps, async_res.imagined_steps, "{opts:?}");
        assert!(
            (cpu_res.expected_return - async_res.expected_return).abs() <= 1e-5,
            "{opts:?}: cpu={} async={}",
            cpu_res.expected_return,
            async_res.expected_return
        );
        assert!(
            (cpu_res.survival_prob - async_res.survival_prob).abs() <= 1e-5,
            "{opts:?}: cpu={} async={}",
            cpu_res.survival_prob,
            async_res.survival_prob
        );
    }

    // Planning must NOT advance the runtime's rollout step counter.
    assert_eq!(rt.inner.borrow().engine.state().step, 0);

    // Stale generation cancels plan cleanly.
    let gen0 = rt.generation();
    rt.reset_rgba(&[frame.as_slice()], 32, 32, Some(8)).unwrap();
    let stale = pollster::block_on(
        rt.plan_at(WorldPlanOptions { horizon: Some(1), ..Default::default() }, Some(gen0)),
    )
    .unwrap_err();
    assert!(stale.contains("cancelled"), "{stale}");

    // In-flight guard rejects overlapping plan.
    let gen1 = rt.generation();
    rt.inner.borrow_mut().in_flight_gen = Some(gen1);
    {
        let _guard = StepTxnGuard { inner: &rt.inner, generation: gen1 };
        let overlap =
            pollster::block_on(rt.plan(WorldPlanOptions { horizon: Some(1), ..Default::default() }))
                .unwrap_err();
        assert!(overlap.contains("already in flight"), "{overlap}");
    }
    assert_eq!(rt.inner.borrow().in_flight_gen, None);

    // `plan_and_step` with invalid step options fails upfront without stepping.
    let bad_step = pollster::block_on(rt.plan_and_step(
        WorldPlanOptions {
            strategy: Some(WorldPlanStrategy::Beam),
            horizon: Some(1),
            beam_width: Some(1),
            ..Default::default()
        },
        WorldStepOptions { denoise_steps: Some(0), ..Default::default() },
    ))
    .unwrap_err();
    assert!(bad_step.contains("denoiseSteps"), "{bad_step}");
    assert_eq!(rt.inner.borrow().engine.state().step, 0);

    // Oversized browser options (individual and combined work caps) reject cleanly before allocating.
    for huge in [
        WorldPlanOptions { horizon: Some(1_000_000_000), ..Default::default() },
        WorldPlanOptions { branches: Some(1_000_000_000), ..Default::default() },
        WorldPlanOptions { beam_width: Some(1_000_000_000), ..Default::default() },
        WorldPlanOptions {
            strategy: Some(WorldPlanStrategy::Beam),
            beam_width: Some(2000),
            ..Default::default()
        },
        WorldPlanOptions {
            strategy: Some(WorldPlanStrategy::Cem),
            branches: Some(4096),
            horizon: Some(256),
            action_repeat: Some(64),
            ..Default::default()
        },
        WorldPlanOptions { denoise_steps: Some(128), ..Default::default() },
    ] {
        assert!(pollster::block_on(rt.plan(huge.clone())).is_err(), "expected cap error for {huge:?}");
    }

    // `reset_planner()` bumps `planner_reset_epoch` even when `inner.planner` is currently checked out.
    let ep_before = rt.inner.borrow().planner_reset_epoch;
    let saved_planner = rt.inner.borrow_mut().planner.take();
    rt.reset_planner();
    assert_eq!(rt.inner.borrow().planner_reset_epoch, ep_before.wrapping_add(1));
    rt.inner.borrow_mut().planner = saved_planner;
}

#[test]
fn async_accumulator_preserves_f64_survival_on_saturated_done_logits() {
    // Logits [0.0, 20.0] produce P(done) ≈ 1 - 2.0611536e-9 (which rounds to 1.0 in f32),
    // yet native folo_world retains P(alive) = e^-20 / (1 + e^-20) ≈ 2.0611536e-9 in f64.
    let (d0, a0) = super::planner::decode_done_alive_probs_f64(0.0, 20.0).unwrap();
    let (d1, a1) = super::planner::decode_done_alive_probs_f64(0.0, 25.0).unwrap();
    assert!(a0 > 2.0e-9 && a0 < 2.1e-9, "unexpected p_alive for [0, 20]: {a0}");
    assert!(a1 > 1.3e-11 && a1 < 1.5e-11, "unexpected p_alive for [0, 25]: {a1}");

    let mut acc = super::planner::AsyncTrajectoryAccumulator::new(2, 1.0, 0.0, true);
    // Step 0: both branches get 0 reward and saturated done logits.
    acc.accumulate_f64_probs(0, &[0.0, 0.0], &[d0, d1], &[a0, a1]).unwrap();
    // Step 1: both branches get a huge reward; branch 0 has higher survival so must strictly win.
    acc.accumulate_f64_probs(1, &[1e10, 1e10], &[0.0, 0.0], &[1.0, 1.0]).unwrap();
    let rets = acc.returns_f64();
    assert!(rets[0] > 20.0 && rets[0] < 21.0, "expected ~20.61 return, got {}", rets[0]);
    assert!(rets[0] > rets[1], "branch 0 ({}) must beat branch 1 ({})", rets[0], rets[1]);
}
