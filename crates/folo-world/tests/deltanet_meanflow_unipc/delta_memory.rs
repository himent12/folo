//! Tests for `DeltaMemoryCell` (`MemoryKind::DeltaNet`): config validation & serde compat,
//! zero-init identity, 200-step contractivity, exact rank-1 Householder erasure + orthogonal
//! preservation, 2-step BPTT finite-difference gradient check, UNet/DiT `.folo` IO & bit-exact
//! resume, RolloutEngine/BatchedRolloutEngine/GPU ForwardPlans parity, and long-horizon recall.

use super::memory_fixture::{
    BpttBatch, assert_cell_2step_bptt_fd, assert_gpu_memory_rollout, assert_learns_recall,
    delayed_cue_dataset, eval_delayed_cue, train_delayed_cue,
};

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, with_autocast};
use folo_data::world::Action;
use folo_nn::Module;
use folo_test_support::TestDir;
use folo_world::{
    DeltaMemoryCell, MemoryKind, OdeSolver, SampleConfig, WorldActionConfig, WorldModel, WorldModelConfig,
    WorldScale, WorldTrainConfig, WorldWeightsMeta, default_delta_heads,
};

use super::common::{
    assert_all_err, assert_all_finite, assert_close, assert_fork_restore_exact, assert_serde_roundtrip,
    batched_e, bits, clone_flow_model, disc_acts, dit_raw, f32s, flow_raw, gpu, gpu_f16, perturb_layers,
    rand_x_ctx, rollout_e, row, t_f32, t_u32, tiny_cfg, tiny_dit_cfg, tiny_train_cfg, to_dev,
    verify_bit_exact_resume, verify_world_io_and_f16,
};

#[test]
fn delta_memory_config_zero_init_contractivity_erasure_and_grad_check() {
    let base =
        WorldModelConfig::new(WorldScale::Nano, [64, 64], 4, WorldActionConfig::Discrete { num_actions: 9 });
    assert!(
        !serde_json::to_string(&base).unwrap().contains("memory_kind")
            && base.clone().with_memory_kind(MemoryKind::DeltaNet).validate().is_err()
    );
    let delta_cfg = base.clone().with_memory_channels(32).with_memory_kind(MemoryKind::DeltaNet);
    assert!(delta_cfg.validate().is_ok() && !delta_cfg.same_architecture(&base.with_memory_channels(32)));
    assert_serde_roundtrip(&delta_cfg);
    assert!([4usize, 12, 32, 128, 512].into_iter().all(|c| {
        let h = default_delta_heads(c);
        h >= 1 && c.is_multiple_of(h) && c / h >= 4
    }));
    assert_all_err([(0, 16, 4), (16, 0, 1), (16, 520, 4), (16, 16, 3), (16, 4, 4)], |(i, m, h)| {
        DeltaMemoryCell::new_with_heads(i, m, h, &mut Rng::seed(1))
    });

    let mut rng = Rng::seed(1701);
    let cell = DeltaMemoryCell::new_with_heads(16, 8, 2, &mut rng).unwrap();
    let (feat, s0) =
        (Tensor::randn([2, 16, 2, 2], 0.0, 0.5, &mut rng), Tensor::randn([2, 8, 4, 1], 0.0, 0.5, &mut rng));
    let (fo, s1) = cell.forward(&feat, &s0).unwrap();
    assert_close(&fo, &feat, 1e-6, 1e-6, "delta zero-init identity");
    let (fo_none, s1_none) = cell.forward_opt(&feat, None).unwrap();
    let (fo_zero, s1_zero) = cell.forward(&feat, &Tensor::zeros([2, 8, 4, 1])).unwrap();
    assert_eq!(
        (s1.dims(), bits(&fo_none), bits(&s1_none)),
        (&[2, 8, 4, 1][..], bits(&fo_zero), bits(&s1_zero))
    );

    // 200-step strict contractivity stability + exact rank-1 Householder erasure.
    folo_core::with_no_grad(|| {
        let (mut s, mut max_norm) = (Tensor::zeros([1, 8, 4, 1]), 0.0f32);
        for _ in 0..200 {
            let (_, sn) = cell.forward(&Tensor::randn([1, 16, 2, 2], 0.0, 1.0, &mut rng), &s).unwrap();
            let vals = f32s(&sn);
            assert!(vals.iter().all(|v| v.is_finite()));
            max_norm = max_norm.max(vals.iter().map(|v| v * v).sum::<f32>().sqrt());
            s = sn;
        }
        assert!(max_norm > 1e-3 && max_norm < 50.0);

        let mut hrng = Rng::seed(2026);
        let hcell = DeltaMemoryCell::new_with_heads(4, 4, 1, &mut hrng).unwrap();
        hcell.proj_gates.weight.copy_from(&Tensor::zeros([2, 4])).unwrap();
        hcell.proj_gates.bias.as_ref().unwrap().copy_from(&t_f32(&[99.0f32.ln(), 10.0], [2])).unwrap();
        hcell.proj_qkv.weight.copy_from(&Tensor::zeros([12, 4, 1, 1])).unwrap();
        hcell
            .proj_qkv
            .bias
            .as_ref()
            .unwrap()
            .copy_from(&t_f32(&[0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 5.0, -5.0], [12]))
            .unwrap();
        let s_init = t_f32(
            &[2.0, 0.0, 0.0, 0.0, -2.0, 3.0, 0.0, 0.0, 0.0, -3.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            [1, 4, 4, 1],
        );
        let mat = f32s(&hcell.forward(&Tensor::randn([1, 4, 1, 1], 0.0, 0.5, &mut hrng), &s_init).unwrap().1);
        for (col, want, tol) in [(0, [0.0f32, 0.0, 5.0, -5.0], 1e-2), (1, [0.0, 2.97, -2.97, 0.99], 1e-3)] {
            assert!(want.into_iter().enumerate().all(|(r, w)| (mat[r * 4 + col] - w).abs() < tol));
        }
    });

    // 2-step BPTT finite-difference gradient check.
    let cell_g = DeltaMemoryCell::new_with_heads(8, 8, 2, &mut rng).unwrap();
    perturb_layers(&cell_g, 1702, 0.35, &["fuse_out."]);
    assert_cell_2step_bptt_fd(
        &cell_g,
        [1, 8, 2, 2],
        0.5,
        [1, 8, 4, 1],
        "s_in",
        "delta cell_g",
        &mut rng,
        |a, s| cell_g.forward(a, s).unwrap(),
    );
}

#[test]
fn delta_memory_flow_dit_io_resume_rollout_gpu_plans_and_recall() {
    let mut rng = Rng::seed(3141);
    let cfg = tiny_cfg(32, 2, 4)
        .with_memory_channels(16)
        .with_memory_kind(MemoryKind::DeltaNet)
        .with_reward_done(true);
    let model = flow_raw(cfg.clone(), 41);
    perturb_layers(&model, 3141, 0.15, &["out_conv.", "film.proj.", "fuse_out."]);
    assert_eq!(model.memory_shape(2, [32, 32]), Some([2, 16, 4, 1]));

    let dir = TestDir::new("world-delta-io");
    let meta = WorldWeightsMeta::new(cfg, OdeSolver::UniPc2, 2, None).unwrap();
    let (x_chk, c_chk) = rand_x_ctx(1, 3, 2, 32, 32, 0.5, &mut rng);
    verify_world_io_and_f16(
        dir.path(),
        "delta",
        &model,
        &meta,
        &x_chk,
        &c_chk,
        &Tensor::zeros([1]),
        &Tensor::zeros([1]),
        &t_u32(&[1, 2], [1, 2]),
        Some(&Tensor::randn([1, 16, 4, 1], 0.0, 0.3, &mut rng)),
        2e-2,
    );

    let dit =
        dit_raw(tiny_dit_cfg(16, 2, 4).with_memory_channels(16).with_memory_kind(MemoryKind::DeltaNet), 42);
    let (x_d, c_d) = rand_x_ctx(2, 3, 2, 16, 16, 0.5, &mut rng);
    assert_eq!(
        dit.predict_velocity_with_memory(
            &x_d,
            &c_d,
            &Tensor::zeros([2]),
            &Tensor::zeros([2]),
            &t_u32(&[0, 1, 2, 3], [2, 2]),
            None
        )
        .unwrap()
        .memory_out
        .unwrap()
        .dims(),
        [2, 16, 4, 1]
    );

    let scfg = SampleConfig::new(OdeSolver::UniPc2, 2).with_deterministic_init(true);
    let mut eng = rollout_e(clone_flow_model(&model, Device::Cpu), scfg, 77);
    let mut beng = batched_e(clone_flow_model(&model, Device::Cpu), scfg, 2, 77);
    let init_ctx = Tensor::randn([1, 6, 32, 32], 0.0, 0.5, &mut rng);
    eng.reset_tensor(init_ctx.clone(), Some(77)).unwrap();
    beng.reset_from_rollout_state(eng.state()).unwrap();
    let s1 = eng.step(&Action::Discrete(1)).unwrap();
    assert_close(
        &row(beng.step_batch(&disc_acts(&[1, 2])).unwrap().frames.as_ref().unwrap(), 0),
        &s1.frame,
        1e-5,
        1e-5,
        "batched b0",
    );
    assert_fork_restore_exact(&mut eng, &[Action::Discrete(2)], true);

    let (ds, _, _, _) = delayed_cue_dataset(16, "reveal");
    let train_cfg = WorldTrainConfig {
        model: tiny_cfg(16, 2, 2).with_memory_channels(8).with_memory_kind(MemoryKind::DeltaNet),
        batch_size: 2,
        bptt_steps: 3,
        ..tiny_train_cfg(16, 2, 2, 2)
    };
    verify_bit_exact_resume(&dir.join("resume"), train_cfg, ds, None);

    // Long-horizon delayed cue recall.
    let task = delayed_cue_dataset(8, "reveal");
    let stateless = train_delayed_cue(&task.0, tiny_cfg(8, 2, 2).with_memory_channels(0), 25);
    assert_learns_recall(
        &task,
        tiny_cfg(8, 2, 2).with_memory_channels(16).with_memory_kind(MemoryKind::DeltaNet),
        eval_delayed_cue(&stateless, &task.1, &task.2),
        [1, 16, 4, 1],
    );

    let Some(dev) = gpu() else { return };
    let gpu_m = clone_flow_model(&model, dev);
    let batch = BpttBatch::new(32, &mut rng, [[0, 1, 2, 3], [1, 2, 3, 0]]);
    batch.assert_gpu_parity(&model, &gpu_m, dev, 505, 1e-2);
    let mut ge = rollout_e(gpu_m, scfg, 77);
    assert_gpu_memory_rollout(&mut eng, &mut ge, init_ctx, 77, [1, 2, 3, 0]);

    if let Some(f16_dev) = gpu_f16() {
        let mut amp_m = clone_flow_model(&model, f16_dev);
        let (_, mem_amp) = with_autocast(true, || {
            batch
                .objective
                .compute_loss_with_memory(
                    &amp_m,
                    &to_dev(&batch.frames[0], f16_dev),
                    &to_dev(&batch.contexts[0], f16_dev),
                    &to_dev(&batch.actions[0], f16_dev),
                    None,
                    None,
                    None,
                    &mut Rng::seed(9),
                )
                .unwrap()
        });
        assert_eq!(mem_amp.unwrap().dtype(), DType::F32);
        amp_m.to_dtype(DType::F16).unwrap();
        let mut eng_f16 = rollout_e(amp_m, scfg, 77);
        eng_f16.reset_tensor(Tensor::randn([1, 6, 32, 32], 0.0, 0.5, &mut rng), Some(77)).unwrap();
        assert_all_finite(&eng_f16.step(&Action::Discrete(1)).unwrap().frame, "f16 delta");
        assert_eq!(eng_f16.state().memory.as_ref().unwrap().dtype(), DType::F32);
    }
}
