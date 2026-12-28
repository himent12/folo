//! Tests for `DeltaMemoryCell` (`MemoryKind::DeltaNet`): config validation & serde compat,
//! zero-init identity, 200-step contractivity, exact rank-1 Householder erasure + orthogonal
//! preservation, 2-step BPTT finite-difference gradient check, UNet/DiT `.folo` IO & bit-exact
//! resume, RolloutEngine/BatchedRolloutEngine/GPU ForwardPlans parity, and long-horizon recall.

use super::memory_fixture::{
    BpttBatch, assert_gpu_memory_rollout, assert_memory_swap, delayed_cue_dataset, eval_delayed_cue,
    train_delayed_cue,
};

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad, with_autocast};
use folo_data::world::Action;
use folo_nn::Module;
use folo_test_support::TestDir;
use folo_world::{
    DeltaMemoryCell, MemoryKind, OdeSolver, SampleConfig, WorldActionConfig, WorldModel, WorldModelConfig,
    WorldScale, WorldTrainConfig, WorldWeightsMeta, default_delta_heads,
};

use super::common::{
    assert_all_grads_finite, assert_close, assert_finite_diff_1d, batched_e, bits, clone_flow_model,
    disc_acts, dit_raw, f32s, flow_raw, gpu, gpu_f16, perturb_layers, rollout_e, t_f32, t_u32, tiny_cfg,
    tiny_dit_cfg, tiny_train_cfg, verify_bit_exact_resume, verify_world_io_and_f16,
};

#[test]
fn config_memory_kind_serde_compat_and_validation() {
    let base =
        WorldModelConfig::new(WorldScale::Nano, [64, 64], 4, WorldActionConfig::Discrete { num_actions: 9 });
    assert_eq!(base.memory_kind, MemoryKind::ConvGru);
    let json = serde_json::to_string(&base).unwrap();
    assert!(
        !json.contains("memory_kind")
            && serde_json::from_str::<WorldModelConfig>(&json).unwrap().memory_kind == MemoryKind::ConvGru
    );
    assert!(base.clone().with_memory_kind(MemoryKind::DeltaNet).validate().is_err());

    let delta_cfg = base.clone().with_memory_channels(32).with_memory_kind(MemoryKind::DeltaNet);
    let gru_cfg = base.with_memory_channels(32).with_memory_kind(MemoryKind::ConvGru);
    assert!(delta_cfg.validate().is_ok() && !delta_cfg.same_architecture(&gru_cfg));
    let dj = serde_json::to_string(&delta_cfg).unwrap();
    assert!(
        dj.contains("\"memory_kind\":\"delta_net\"")
            && serde_json::from_str::<WorldModelConfig>(&dj).unwrap() == delta_cfg
    );

    for c in [4usize, 8, 12, 16, 24, 32, 64, 128, 256, 512] {
        let h = default_delta_heads(c);
        assert!(h >= 1 && c.is_multiple_of(h) && c / h >= 4, "c={c} h={h}");
    }
    for (ic, mc, nh) in [(0, 16, 4), (16, 0, 1), (16, 520, 4), (16, 16, 0), (16, 16, 3), (16, 4, 4)] {
        assert!(DeltaMemoryCell::new_with_heads(ic, mc, nh, &mut Rng::seed(1)).is_err());
    }
}

#[test]
fn delta_memory_zero_init_contractivity_erasure_and_grad_check() {
    let mut rng = Rng::seed(1701);
    let cell = DeltaMemoryCell::new_with_heads(16, 8, 2, &mut rng).unwrap();
    assert_eq!((cell.in_channels(), cell.mem_channels(), cell.num_heads(), cell.head_dim()), (16, 8, 2, 4));
    assert_eq!(cell.state_shape(2), [2, 8, 4, 1]);

    // 1. Step-0 exact identity residual + forward_opt(None) == explicit zero state.
    let (feat, s0) =
        (Tensor::randn([2, 16, 2, 2], 0.0, 0.5, &mut rng), Tensor::randn([2, 8, 4, 1], 0.0, 0.5, &mut rng));
    let (fo, s1) = cell.forward(&feat, &s0).unwrap();
    assert_close(&fo, &feat, 1e-6, 1e-6, "delta zero-init identity");
    assert!(s1.dims() == [2, 8, 4, 1] && s1.dtype() == DType::F32 && bits(&s1) != bits(&s0));
    let (fo_none, s1_none) = cell.forward_opt(&feat, None).unwrap();
    let (fo_zero, s1_zero) = cell.forward(&feat, &Tensor::zeros([2, 8, 4, 1])).unwrap();
    assert_eq!((bits(&fo_none), bits(&s1_none)), (bits(&fo_zero), bits(&s1_zero)));

    // 2. 200-step strict contractivity stability test in F32.
    {
        let (_ng, mut s, mut max_norm) = (no_grad(), Tensor::zeros([1, 8, 4, 1]), 0.0f32);
        for step in 0..200 {
            let (_, sn) = cell.forward(&Tensor::randn([1, 16, 2, 2], 0.0, 1.0, &mut rng), &s).unwrap();
            let vals = f32s(&sn);
            assert!(vals.iter().all(|v| v.is_finite()), "non-finite state at step {step}");
            max_norm = max_norm.max(vals.iter().map(|v| v * v).sum::<f32>().sqrt());
            s = sn;
        }
        assert!(max_norm > 1e-3 && max_norm < 50.0, "unexpected 200-step state norm: {max_norm}");
    }

    // 3. Exact rank-1 Householder erasure + orthogonal key preservation.
    {
        let (_ng, mut hrng) = (no_grad(), Rng::seed(2026));
        let hcell = DeltaMemoryCell::new_with_heads(4, 4, 1, &mut hrng).unwrap();
        hcell.proj_gates.weight.copy_from(&Tensor::zeros([2, 4])).unwrap();
        hcell.proj_gates.bias.as_ref().unwrap().copy_from(&t_f32(&[99.0f32.ln(), 10.0], [2])).unwrap();
        hcell.proj_qkv.weight.copy_from(&Tensor::zeros([12, 4, 1, 1])).unwrap();
        let qkv_b = t_f32(&[0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 5.0, -5.0], [12]);
        hcell.proj_qkv.bias.as_ref().unwrap().copy_from(&qkv_b).unwrap();
        let s_init = t_f32(
            &[2.0, 0.0, 0.0, 0.0, -2.0, 3.0, 0.0, 0.0, 0.0, -3.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            [1, 4, 4, 1],
        );
        let mat = f32s(&hcell.forward(&Tensor::randn([1, 4, 1, 1], 0.0, 0.5, &mut hrng), &s_init).unwrap().1);
        for (col, want, tol) in [(0, [0.0f32, 0.0, 5.0, -5.0], 1e-2), (1, [0.0, 2.97, -2.97, 0.99], 1e-3)] {
            for (r, w) in want.into_iter().enumerate() {
                assert!((mat[r * 4 + col] - w).abs() < tol);
            }
        }
    }

    // 4. 2-step BPTT finite-difference gradient check across all inputs & parameters.
    let cell_g = DeltaMemoryCell::new_with_heads(8, 8, 2, &mut rng).unwrap();
    perturb_layers(&cell_g, 1702, 0.35, &["fuse_out."]);
    let (f1, f2, s_in, wf, ws) = (
        Tensor::randn([1, 8, 2, 2], 0.0, 0.5, &mut rng).requires_grad_(),
        Tensor::randn([1, 8, 2, 2], 0.0, 0.5, &mut rng).requires_grad_(),
        Tensor::randn([1, 8, 4, 1], 0.0, 0.4, &mut rng).requires_grad_(),
        Tensor::randn([1, 8, 2, 2], 0.0, 0.5, &mut rng),
        Tensor::randn([1, 8, 4, 1], 0.0, 0.5, &mut rng),
    );
    let eval = |a: &Tensor, b: &Tensor, s: &Tensor| {
        let (y1, s1s) = cell_g.forward(a, s).unwrap();
        let (y2, s2s) = cell_g.forward(b, &s1s).unwrap();
        y1.mul(&wf)
            .unwrap()
            .sum_all()
            .unwrap()
            .add(&y2.mul(&wf).unwrap().sum_all().unwrap())
            .unwrap()
            .add(&s2s.mul(&ws).unwrap().sum_all().unwrap())
            .unwrap()
    };
    let grads = eval(&f1, &f2, &s_in).backward().unwrap();
    assert_all_grads_finite(&cell_g, &grads, Some(1e-6), "delta cell_g");
    for (label, target, is_s) in [("s_in", &s_in, true), ("f1", &f1, false)] {
        assert_finite_diff_1d(
            &f32s(target),
            &f32s(grads.get(target).unwrap()),
            1e-3,
            5e-3,
            2e-2,
            8,
            label,
            |vals| {
                let t = Tensor::from_vec(vals, target.dims()).unwrap();
                if is_s {
                    eval(&f1.detach(), &f2.detach(), &t)
                } else {
                    eval(&t, &f2.detach(), &s_in.detach())
                }
                .item::<f32>()
                .unwrap()
            },
        );
    }
}

#[test]
fn delta_memory_flow_dit_io_resume_rollout_and_gpu_plans() {
    let mut rng = Rng::seed(3141);
    let cfg = tiny_cfg(32, 2, 4)
        .with_memory_channels(16)
        .with_memory_kind(MemoryKind::DeltaNet)
        .with_reward_done(true);
    let model = flow_raw(cfg.clone(), 41);
    perturb_layers(&model, 3141, 0.15, &["out_conv.", "film.proj.", "fuse_out."]);
    assert_eq!(model.memory_shape(2, [32, 32]), Some([2, 16, 4, 1]));

    // 1. .folo bytes + file + F16 export round-trip.
    let dir = TestDir::new("world-delta-io");
    let meta = WorldWeightsMeta::new(cfg, OdeSolver::UniPc2, 2, None).unwrap();
    let (x_chk, c_chk, a_chk, s_chk) = (
        Tensor::randn([1, 3, 32, 32], 0.0, 0.5, &mut rng),
        Tensor::randn([1, 6, 32, 32], 0.0, 0.5, &mut rng),
        t_u32(&[1, 2], [1, 2]),
        Tensor::randn([1, 16, 4, 1], 0.0, 0.3, &mut rng),
    );
    verify_world_io_and_f16(
        dir.path(),
        "delta",
        &model,
        &meta,
        &x_chk,
        &c_chk,
        &Tensor::zeros([1]),
        &Tensor::zeros([1]),
        &a_chk,
        Some(&s_chk),
        2e-2,
    );

    // 2. DiTWorldModel with DeltaNet.
    let dit =
        dit_raw(tiny_dit_cfg(16, 2, 4).with_memory_channels(16).with_memory_kind(MemoryKind::DeltaNet), 42);
    assert_eq!(dit.memory_shape(2, [16, 16]), Some([2, 16, 4, 1]));
    let out_dit = dit
        .predict_velocity_with_memory(
            &Tensor::randn([2, 3, 16, 16], 0.0, 0.5, &mut rng),
            &Tensor::randn([2, 6, 16, 16], 0.0, 0.5, &mut rng),
            &Tensor::zeros([2]),
            &Tensor::zeros([2]),
            &t_u32(&[0, 1, 2, 3], [2, 2]),
            None,
        )
        .unwrap();
    assert_eq!(out_dit.memory_out.as_ref().unwrap().dims(), [2, 16, 4, 1]);

    // 3. RolloutEngine + BatchedRolloutEngine fork/restore parity.
    let scfg = SampleConfig::new(OdeSolver::UniPc2, 2).with_deterministic_init(true);
    let mut eng = rollout_e(clone_flow_model(&model, Device::Cpu), scfg, 77);
    let mut beng = batched_e(clone_flow_model(&model, Device::Cpu), scfg, 2, 77);
    let init_ctx = Tensor::randn([1, 6, 32, 32], 0.0, 0.5, &mut rng);
    eng.reset_tensor(init_ctx.clone(), Some(77)).unwrap();
    beng.reset_from_rollout_state(eng.state()).unwrap();
    let s1 = eng.step(&Action::Discrete(1)).unwrap();
    let bs1 = beng.step_batch(&disc_acts(&[1, 2])).unwrap();
    assert_close(&bs1.frames.as_ref().unwrap().narrow(0, 0, 1).unwrap(), &s1.frame, 1e-5, 1e-5, "batched b0");
    let snap = eng.fork_state();
    let s2a = eng.step(&Action::Discrete(2)).unwrap();
    eng.restore_state(snap).unwrap();
    assert_eq!(bits(&s2a.frame), bits(&eng.step(&Action::Discrete(2)).unwrap().frame));

    // 4. Bit-exact CPU BPTT checkpoint resume with DeltaNet.
    let (ds, _, _, _) = delayed_cue_dataset(16, "reveal");
    let train_cfg = WorldTrainConfig {
        model: tiny_cfg(16, 2, 2).with_memory_channels(8).with_memory_kind(MemoryKind::DeltaNet),
        batch_size: 2,
        bptt_steps: 3,
        use_ema: true,
        ..tiny_train_cfg(16, 2, 2, 2)
    };
    verify_bit_exact_resume(&dir.join("resume"), train_cfg, ds, None);

    // 5. GPU F32 BPTT parity + ForwardPlans::run_many replay + F16 AMP smoke.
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
                    &batch.frames[0].to_device(f16_dev).unwrap(),
                    &batch.contexts[0].to_device(f16_dev).unwrap(),
                    &batch.actions[0].to_device(f16_dev).unwrap(),
                    None,
                    None,
                    None,
                    &mut Rng::seed(9),
                )
                .unwrap()
        });
        assert_eq!(mem_amp.unwrap().dtype(), DType::F32, "DeltaNet state must stay F32 under AMP");
        amp_m.to_dtype(DType::F16).unwrap();
        let mut eng_f16 = rollout_e(amp_m, scfg, 77);
        eng_f16.reset_tensor(Tensor::randn([1, 6, 32, 32], 0.0, 0.5, &mut rng), Some(77)).unwrap();
        for (a, restore) in [(1u32, false), (2, true)] {
            assert_eq!(eng_f16.state().memory.as_ref().unwrap().dtype(), DType::F32);
            if restore {
                let snap = eng_f16.state().clone();
                eng_f16.restore_state(snap).unwrap();
            }
            assert!(f32s(&eng_f16.step(&Action::Discrete(a)).unwrap().frame).iter().all(|v| v.is_finite()));
        }
        assert_eq!(eng_f16.state().memory.as_ref().unwrap().dtype(), DType::F32);
    }
}

#[test]
fn delta_memory_delayed_cue_long_horizon_recall() {
    let (ds, red, blue, gray) = delayed_cue_dataset(8, "reveal");
    let (smse, spsnr, _, _) =
        eval_delayed_cue(&train_delayed_cue(&ds, tiny_cfg(8, 2, 2).with_memory_channels(0), 25), &red, &blue);
    let delta_model = train_delayed_cue(
        &ds,
        tiny_cfg(8, 2, 2).with_memory_channels(16).with_memory_kind(MemoryKind::DeltaNet),
        85,
    );
    let (dmse, dpsnr, dred, dblue) = eval_delayed_cue(&delta_model, &red, &blue);
    assert!(
        dmse < smse * 0.5 && dpsnr > spsnr + 3.0 && dred > 60.0 && dblue < -60.0,
        "DeltaNet recall failed: {dmse} vs {smse}"
    );
    assert_memory_swap(&delta_model, &red, &blue, &gray, [1, 16, 4, 1]);
}
