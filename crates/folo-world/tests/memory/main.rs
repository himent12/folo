//! Tests for recurrent spatial memory ([`SpatialMemoryCell`]), truncated BPTT training,
//! delayed-cue long-horizon recall, `.folo` IO / bit-exact resume, O(1) `RolloutState` branching,
//! and GPU `ForwardPlans::run_many` parity & replay.

mod bptt_self_forcing;
#[path = "../common/mod.rs"]
pub(crate) mod common;
#[path = "../common/memory.rs"]
mod memory_fixture;
mod rollout_and_contracts;

use memory_fixture::{
    assert_cell_2step_bptt_fd, assert_learns_recall, delayed_cue_dataset, eval_delayed_cue, train_delayed_cue,
};
use std::sync::{Arc, Mutex};

use common::{
    FnMemWorldModel, assert_close, assert_serde_roundtrip, bits, flow_raw, gpu_f16, gpu_vel_inputs,
    perturb_layers, prep_gpu, rand_x_ctx, t_f32, t_u32, tiny_cfg, tiny_train_cfg, to_gpu_dt,
    verify_bit_exact_resume, verify_world_io_and_f16,
};
use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor};
use folo_test_support::TestDir;
use folo_world::{
    OdeSolver, SampleConfig, SpatialMemoryCell, VelocityOutput, WorldActionConfig, WorldModel,
    WorldModelConfig, WorldScale, WorldTrainConfig, WorldTrainer, WorldWeightsMeta,
    sample_next_frame_from_noise_with_memory,
};

#[test]
fn config_memory_channels_cell_finite_diff_and_ode_substep_contract() {
    let base_cfg =
        WorldModelConfig::new(WorldScale::Nano, [64, 64], 4, WorldActionConfig::Discrete { num_actions: 9 });
    assert!(!serde_json::to_string(&base_cfg).unwrap().contains("memory_channels"));
    assert!(
        base_cfg.clone().with_memory_channels(64).validate().is_ok()
            && base_cfg.clone().with_memory_channels(3).validate().is_err()
            && SpatialMemoryCell::new(8, 520, &mut Rng::seed(1)).is_err()
    );
    let mem_cfg = base_cfg.clone().with_memory_channels(64);
    assert!(!base_cfg.same_architecture(&mem_cfg));
    assert_serde_roundtrip(&mem_cfg);

    // SpatialMemoryCell zero-init + 2-step ConvGRU finite-difference gradient check.
    let mut rng = Rng::seed(17);
    let cell = SpatialMemoryCell::new(8, 4, &mut rng).unwrap();
    let (feat, h0) =
        (Tensor::randn([1, 8, 2, 2], 0.0, 0.5, &mut rng), Tensor::randn([1, 4, 2, 2], 0.0, 0.5, &mut rng));
    let (fo, h1) = cell.forward(&feat, &h0).unwrap();
    assert_close(&fo, &feat, 1e-6, 1e-6, "zero-init");
    assert!(h1.dims() == [1, 4, 2, 2] && bits(&h1) != bits(&h0));
    perturb_layers(&cell, 18, 0.35, &["fuse_out."]);
    assert_cell_2step_bptt_fd(
        &cell,
        [1, 8, 2, 2],
        0.4,
        [1, 4, 2, 2],
        "h_in",
        "convgru cell",
        &mut rng,
        |a, h| cell.forward(a, h).unwrap(),
    );

    // ODE substeps all read identical incoming h_{t-1} and emit final conditioned memory_out.
    let scfg = tiny_cfg(16, 2, 4).with_memory_channels(4);
    let (ctx, z0, act, hp) = (
        Tensor::zeros([1, 6, 16, 16]),
        Tensor::zeros([1, 3, 16, 16]),
        t_u32(&[2], [1]),
        Tensor::full_with([1, 4, 2, 2], 7.25, DType::F32, Device::Cpu).unwrap(),
    );
    for (solver, steps, cfg_s, calls_want, tag) in [
        (OdeSolver::Euler, 3, 1.0, 3, 302.0),
        (OdeSolver::Euler, 3, 1.5, 6, 502.0),
        (OdeSolver::Midpoint, 2, 1.0, 4, 402.0),
        (OdeSolver::Heun, 2, 1.0, 3, 302.0),
    ] {
        let seen = Arc::new(Mutex::new(Vec::new()));
        let (seen_cb, calls) = (seen.clone(), Mutex::new(0u32));
        let spy = FnMemWorldModel::new(scfg.clone(), move |x, _, _, _, a, mem| {
            seen_cb.lock().unwrap().push(mem.unwrap().to_vec::<f32>()?[0]);
            let mut c = calls.lock().unwrap();
            *c += 1;
            let (_, _, h, w) = x.dims4()?;
            let v = (*c as f32) * 100.0 + (a.to_vec::<u32>()?[0] as f32);
            Ok(VelocityOutput {
                velocity: Tensor::zeros_like(x)?,
                reward: None,
                done_logits: None,
                memory_out: Some(Tensor::full_with([1, 4, h / 8, w / 8], v as f64, DType::F32, x.device())?),
            })
        })
        .with_mem_shape(|b, hw| [b, 4, hw[0] / 8, hw[1] / 8]);
        let out = sample_next_frame_from_noise_with_memory(
            &spy,
            &ctx,
            &act,
            &z0,
            Some(&hp),
            &SampleConfig::new(solver, steps).with_cfg_scale(cfg_s),
        )
        .unwrap();
        let seen = seen.lock().unwrap();
        assert!(seen.len() == calls_want && seen.iter().all(|&v| (v - 7.25).abs() < 1e-6));
        assert!((out.memory.unwrap().to_vec::<f32>().unwrap()[0] - tag).abs() < 1e-5);
    }
}

#[test]
fn delayed_cue_memory_recall_beats_stateless_and_passes_pure_memory_control() {
    let task = delayed_cue_dataset(8, "noop");
    let stateless = train_delayed_cue(&task.0, tiny_cfg(8, 2, 2).with_memory_channels(0), 85);
    let memory = tiny_cfg(8, 2, 2).with_memory_channels(16);
    assert_learns_recall(&task, memory, eval_delayed_cue(&stateless, &task.1, &task.2), [1, 16, 1, 1]);
}

#[test]
fn weights_io_f16_and_bit_exact_bptt_resume() {
    let dir = TestDir::new("world-memory-io");
    let cfg = tiny_cfg(16, 2, 4).with_memory_channels(16).with_reward_done(true);
    let mut rng = Rng::seed(77);
    let model = flow_raw(cfg.clone(), 77);
    perturb_layers(&model, 77, 0.2, &["out_conv.", "fuse_out"]);
    let meta = WorldWeightsMeta::new(cfg, OdeSolver::Euler, 2, None).unwrap();

    let (x, ctx) = rand_x_ctx(1, 3, 2, 16, 16, 0.5, &mut rng);
    let (t, tau, act, h_in) = (
        t_f32(&[0.25], [1]),
        t_f32(&[0.0], [1]),
        t_u32(&[1, 3], [1, 2]),
        Tensor::randn([1, 16, 2, 2], 0.0, 0.5, &mut rng),
    );
    let (f16_m, want) = verify_world_io_and_f16(
        dir.path(),
        "mem",
        &model,
        &meta,
        &x,
        &ctx,
        &t,
        &tau,
        &act,
        Some(&h_in),
        2e-2,
    );
    if let Some(dev) = gpu_f16() {
        let f16_m = prep_gpu(f16_m, dev, DType::F16, false);
        let (xg, ctxg, tg, taug, actg) = gpu_vel_inputs(dev, DType::F16, &x, &ctx, &t, &tau, &act, false);
        let gf = f16_m
            .predict_velocity_with_memory(
                &xg,
                &ctxg,
                &tg,
                &taug,
                &actg,
                Some(&to_gpu_dt(&h_in, dev, DType::F16, false)),
            )
            .unwrap();
        assert_close(&gf.velocity, &want.velocity, 3e-2, 3e-2, "gpu f16 vel");
        assert_close(
            gf.memory_out.as_ref().unwrap(),
            want.memory_out.as_ref().unwrap(),
            3e-2,
            3e-2,
            "gpu f16 mem",
        );
    }

    // Bit-exact WorldTrainer::resume with memory_channels=16 + bptt_steps=4 + mismatch rejection.
    let (ds, _, _, _) = delayed_cue_dataset(16, "noop");
    let bcfg = WorldTrainConfig {
        model: tiny_cfg(16, 2, 2).with_memory_channels(16),
        lr0: 1e-3,
        bptt_steps: 4,
        seed: 123,
        ..tiny_train_cfg(16, 2, 2, 2)
    };
    let (_, ckpt) = verify_bit_exact_resume(&dir.path().join("resume_run"), bcfg.clone(), ds.clone(), None);
    for bad in [
        WorldTrainConfig { bptt_steps: 2, ..bcfg.clone() },
        WorldTrainConfig { model: bcfg.model.clone().with_memory_channels(8), ..bcfg },
    ] {
        assert!(WorldTrainer::resume(&ckpt, bad, ds.clone(), None).is_err());
    }
}
