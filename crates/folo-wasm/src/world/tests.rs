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
