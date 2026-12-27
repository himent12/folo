//! Unit tests for [`super::WorldRuntime`] codec packing, option validation, and async planner driver.

use folo_core::Tensor;
use folo_data::world::{Action, ActionSpace};
use folo_world::{FlowWorldModel, OdeSolver, PlannerKind, SampleConfig, WorldActionConfig, WorldWeightsMeta};

use super::planner::{AsyncTrajectoryAccumulator, decode_done_alive_probs_f64};
use super::step::neg_one_planar_to_rgba;
use super::*;
use crate::detector::BackendChoice;
use crate::runtime::TxnGuard;

fn tiny_world_runtime(num_actions: usize, seed: u64) -> WorldRuntime {
    let cfg = folo_world::WorldModelConfig::new(
        folo_world::WorldScale::TinyTest,
        [32, 32],
        2,
        WorldActionConfig::Discrete { num_actions },
    )
    .with_reward_done(true);
    let model = FlowWorldModel::new(cfg.clone(), &mut folo_core::rng::Rng::seed(seed)).unwrap();
    let space = ActionSpace::Discrete { names: (0..num_actions).map(|i| format!("a{i}")).collect() };
    let meta = WorldWeightsMeta::new(cfg, OdeSolver::Euler, 1, Some(space)).unwrap();
    let bytes = folo_world::write_world_weights_to_bytes(&model, &meta, None).unwrap();
    pollster::block_on(WorldRuntime::load(
        bytes,
        WorldLoadOptions {
            backend: BackendChoice::Cpu,
            denoise_steps: Some(1),
            seed: Some(5),
            ..Default::default()
        },
    ))
    .unwrap()
}

#[test]
fn neg_one_planar_to_rgba_matches_folo_world_codec() {
    let vals = vec![
        -1.0f32,
        0.0,
        1.0,
        f32::NAN,
        -2.0,
        0.5,
        2.0,
        f32::INFINITY,
        -0.5,
        -0.25,
        0.25,
        f32::NEG_INFINITY,
    ];
    let rgba = neg_one_planar_to_rgba(&vals, 2, 2).unwrap();
    let img = folo_world::neg_one_tensor_to_image(&Tensor::from_vec(vals, [1, 3, 2, 2]).unwrap()).unwrap();
    assert_eq!(rgba.len(), 16);
    for i in 0..4 {
        assert_eq!((&rgba[i * 4..i * 4 + 3], rgba[i * 4 + 3]), (&img.data[i * 3..i * 3 + 3], 255));
    }
    assert!(neg_one_planar_to_rgba(&[0.0; 11], 2, 2).is_err());
}

#[test]
fn world_and_plan_options_validate_and_resolve_defaults() {
    assert!(WorldLoadOptions::default().validate().is_ok());
    assert!(WorldLoadOptions { denoise_steps: Some(0), ..Default::default() }.validate().is_err());

    let base = SampleConfig::new(OdeSolver::Euler, 2);
    assert!(WorldStepOptions::default().apply_to(&base).is_ok());
    for bad in [
        WorldStepOptions { denoise_steps: Some(0), ..Default::default() },
        WorldStepOptions { cfg_scale: Some(-0.1), ..Default::default() },
        WorldStepOptions { cfg_scale: Some(f32::NAN), ..Default::default() },
        WorldStepOptions { cfg_scale: Some(f32::INFINITY), ..Default::default() },
    ] {
        assert!(bad.apply_to(&base).is_err(), "{bad:?}");
    }
    let applied =
        WorldStepOptions { solver: Some(OdeSolver::Heun), denoise_steps: Some(2), cfg_scale: Some(1.5) }
            .apply_to(&base)
            .unwrap();
    assert_eq!((applied.solver, applied.num_steps, applied.cfg_scale), (OdeSolver::Heun, 2, 1.5));

    let disc = ActionSpace::Discrete { names: vec!["idle".into(), "left".into(), "right".into()] };
    let cont = ActionSpace::Continuous {
        dim: 2,
        names: vec!["steer".into(), "throttle".into()],
        low: vec![-1.0, 0.0],
        high: vec![1.0, 1.0],
    };
    let (cfg_d, sc_d) = WorldPlanOptions::default().resolve(&disc, &base, 42).unwrap();
    assert_eq!(
        (cfg_d.kind, cfg_d.horizon, cfg_d.beam_width, cfg_d.seed, sc_d.num_steps),
        (PlannerKind::BeamSearch, 6, 8, 42, 2)
    );
    let (cfg_c, _) = WorldPlanOptions::default().resolve(&cont, &base, 99).unwrap();
    assert_eq!(
        (cfg_c.kind, cfg_c.num_samples, cfg_c.num_elites, cfg_c.iterations, cfg_c.seed),
        (PlannerKind::Cem, 32, 8, 3, 99)
    );

    let json_plan = |s: &str| serde_json::from_str::<WorldPlanOptions>(s).unwrap();
    let (small_cem, _) =
        json_plan(r#"{"strategy":"cem","branches":4,"horizon":2}"#).resolve(&disc, &base, 0).unwrap();
    assert_eq!((small_cem.num_samples, small_cem.num_elites), (4, 1));
    assert_eq!(json_plan(r#"{"strategy":"mppi"}"#).resolve(&cont, &base, 0).unwrap().0.iterations, 1);

    let parsed = json_plan(
        r#"{"strategy":"beam_search","horizon":3,"budget":12,"beamWidth":2,"discount":0.95,"noiseMode":"independent"}"#,
    );
    assert_eq!(
        (parsed.strategy, parsed.horizon, parsed.branches, parsed.beam_width, parsed.noise_mode),
        (Some(WorldPlanStrategy::Beam), Some(3), Some(12), Some(2), Some(WorldNoiseMode::Independent))
    );

    for bad_json in [
        r#"{"horizon":0}"#,
        r#"{"branches":0}"#,
        r#"{"beamWidth":0}"#,
        r#"{"iterations":0}"#,
        r#"{"elites":0}"#,
        r#"{"actionRepeat":0}"#,
        r#"{"discount":0.0}"#,
        r#"{"discount":1.1}"#,
        r#"{"terminalPenalty":-0.5}"#,
        r#"{"temperature":0.0}"#,
        r#"{"momentum":1.0}"#,
        r#"{"initStd":0.1,"minStd":0.2}"#,
        r#"{"strategy":"cem","branches":4,"elites":5}"#,
        r#"{"strategy":"exhaustive","horizon":3,"branches":10}"#,
        r#"{"denoiseSteps":0}"#,
        r#"{"cfgScale":-1.0}"#,
        r#"{"horizon":1000000000}"#,
        r#"{"strategy":"beam","beamWidth":2000}"#,
        r#"{"strategy":"cem","branches":4096,"horizon":256,"actionRepeat":64}"#,
        r#"{"denoiseSteps":128}"#,
    ] {
        assert!(json_plan(bad_json).resolve(&disc, &base, 0).is_err(), "{bad_json}");
    }
    assert!(json_plan(r#"{"strategy":"exhaustive","horizon":1}"#).resolve(&cont, &base, 0).is_err());
}

#[test]
fn async_gpu_driver_matches_cpu_planner_and_enforces_txn_guards() {
    let rt = tiny_world_runtime(4, 11);
    let frame = vec![128u8; 32 * 32 * 4];
    rt.reset_rgba(&[frame.as_slice()], 32, 32, Some(7)).unwrap();

    for opts_json in [
        r#"{"strategy":"exhaustive","horizon":2,"branches":16,"warmStart":false,"seed":13}"#,
        r#"{"strategy":"beam","horizon":2,"beamWidth":2,"warmStart":false,"seed":13}"#,
        r#"{"strategy":"cem","horizon":2,"branches":6,"elites":2,"iterations":2,"warmStart":false,"seed":13}"#,
        r#"{"strategy":"mppi","horizon":2,"branches":6,"iterations":2,"temperature":0.5,"warmStart":false,"seed":13}"#,
    ] {
        let opts: WorldPlanOptions = serde_json::from_str(opts_json).unwrap();
        let cpu = pollster::block_on(rt.plan(opts.clone())).unwrap();
        let gpu_drv = pollster::block_on(rt.plan_via_async_driver_for_test(opts)).unwrap();
        assert_eq!(
            (cpu.strategy, &cpu.action, cpu.action_index, &cpu.action_name),
            (gpu_drv.strategy, &gpu_drv.action, gpu_drv.action_index, &gpu_drv.action_name),
            "{opts_json}"
        );
        assert_eq!(
            (&cpu.action_sequence, cpu.branches_evaluated, cpu.imagined_steps),
            (&gpu_drv.action_sequence, gpu_drv.branches_evaluated, gpu_drv.imagined_steps),
            "{opts_json}"
        );
        assert!(
            cpu.expected_return.is_finite()
                && gpu_drv.expected_return.is_finite()
                && (cpu.expected_return - gpu_drv.expected_return).abs() <= 1e-5,
            "{opts_json}"
        );
        assert!(
            cpu.survival_prob.is_finite()
                && gpu_drv.survival_prob.is_finite()
                && (cpu.survival_prob - gpu_drv.survival_prob).abs() <= 1e-5,
            "{opts_json}"
        );
    }
    assert_eq!(rt.inner.borrow().engine.state().step, 0);

    // Stale generation cancels both step and plan cleanly.
    let gen0 = rt.generation();
    rt.reset_rgba(&[frame.as_slice()], 32, 32, Some(8)).unwrap();
    assert!(
        pollster::block_on(rt.step_action_at(Action::Discrete(1), WorldStepOptions::default(), Some(gen0)))
            .unwrap_err()
            .contains("cancelled")
    );
    assert!(
        pollster::block_on(
            rt.plan_at(WorldPlanOptions { horizon: Some(1), ..Default::default() }, Some(gen0))
        )
        .unwrap_err()
        .contains("cancelled")
    );

    // Active `in_flight_gen` blocks overlapping step/plan while `fork()` still sees step 0; Drop clears it.
    let gen1 = rt.generation();
    rt.inner.borrow_mut().rt.in_flight_gen = Some(gen1);
    {
        let _guard = TxnGuard::new(&rt.inner, gen1);
        assert!(
            pollster::block_on(rt.step_discrete(1, WorldStepOptions::default()))
                .unwrap_err()
                .contains("already in flight")
        );
        assert!(
            pollster::block_on(rt.plan(WorldPlanOptions { horizon: Some(1), ..Default::default() }))
                .unwrap_err()
                .contains("already in flight")
        );
        let h = rt.fork();
        assert_eq!(rt.inner.borrow().rt.snapshots.get(h).unwrap().state.step, 0);
        rt.drop_snapshot(h);
    }
    assert_eq!(rt.inner.borrow().rt.in_flight_gen, None);

    // `plan_and_step` with invalid step options rejects upfront without stepping.
    let bad = pollster::block_on(rt.plan_and_step(
        WorldPlanOptions {
            strategy: Some(WorldPlanStrategy::Beam),
            horizon: Some(1),
            beam_width: Some(1),
            ..Default::default()
        },
        WorldStepOptions { denoise_steps: Some(0), ..Default::default() },
    ))
    .unwrap_err();
    assert!(bad.contains("denoiseSteps") && rt.inner.borrow().engine.state().step == 0);

    // `reset_planner()` bumps epoch even when planner is checked out, and subsequent step succeeds.
    let ep_before = rt.inner.borrow().rt.planner_reset_epoch;
    let saved = rt.inner.borrow_mut().planner.take();
    rt.reset_planner();
    assert_eq!(rt.inner.borrow().rt.planner_reset_epoch, ep_before.wrapping_add(1));
    rt.inner.borrow_mut().planner = saved;
    assert_eq!(pollster::block_on(rt.step_discrete(1, WorldStepOptions::default())).unwrap().step, 1);
}

#[test]
fn async_accumulator_preserves_f64_survival_on_saturated_done_logits() {
    let (d0, a0) = decode_done_alive_probs_f64(0.0, 20.0).unwrap();
    let (d1, a1) = decode_done_alive_probs_f64(0.0, 25.0).unwrap();
    assert!(a0 > 2.0e-9 && a0 < 2.1e-9 && a1 > 1.3e-11 && a1 < 1.5e-11);

    let mut acc = AsyncTrajectoryAccumulator::new(2, 1.0, 0.0, true);
    acc.accumulate_f64_probs(0, &[0.0, 0.0], &[d0, d1], &[a0, a1]).unwrap();
    acc.accumulate_f64_probs(1, &[1e10, 1e10], &[0.0, 0.0], &[1.0, 1.0]).unwrap();
    let rets = acc.returns_f64();
    assert!(rets[0] > 20.0 && rets[0] < 21.0 && rets[0] > rets[1]);
}
