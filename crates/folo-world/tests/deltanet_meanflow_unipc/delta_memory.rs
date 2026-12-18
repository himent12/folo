//! Tests for `DeltaMemoryCell` (`MemoryKind::DeltaNet`): config validation & serde compat,
//! zero-init identity, 200-step contractivity, exact rank-1 Householder erasure + orthogonal
//! preservation, 2-step BPTT finite-difference gradient check, UNet/DiT `.folo` IO & bit-exact
//! resume, RolloutEngine/BatchedRolloutEngine/GPU ForwardPlans parity, and long-horizon recall.

use std::sync::Arc;

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad, with_autocast};
use folo_data::world::{Action, ActionSpace, EpisodeTransitions, InMemoryEpisode, InMemoryWorldDataset};
use folo_data::{Image, Split};
use folo_nn::Module;
use folo_nn::io::FoloFile;
use folo_test_support::TestDir;
use folo_world::{
    BatchedRolloutEngine, DeltaMemoryCell, DiTWorldModel, FlowObjective, FlowObjectiveConfig, FlowWorldModel,
    MemoryKind, OdeSolver, RolloutEngine, SampleConfig, WorldActionConfig, WorldModel, WorldModelConfig,
    WorldOptimizerChoice, WorldScale, WorldTrainConfig, WorldTrainer, WorldWeightsMeta, default_delta_heads,
    export_world_f16, load_world_weights, load_world_weights_from_bytes,
    sample_next_frame_from_noise_with_memory, save_world_weights, write_world_weights_to_bytes,
};

use super::common::{
    assert_close, bits, clone_flow_model, copy_module_tensors, f32s, gpu, gpu_f16, perturb_layers,
    state_bits, tiny_cfg, tiny_dit_cfg, tiny_train_cfg, verify_bit_exact_resume,
};

#[test]
fn config_memory_kind_serde_compat_and_validation() {
    let base =
        WorldModelConfig::new(WorldScale::Nano, [64, 64], 4, WorldActionConfig::Discrete { num_actions: 9 });
    assert_eq!(base.memory_kind, MemoryKind::ConvGru);
    let json = serde_json::to_string(&base).unwrap();
    assert!(!json.contains("memory_kind"), "default ConvGru must be omitted on serde: {json}");
    let legacy: WorldModelConfig = serde_json::from_str(&json).unwrap();
    assert_eq!(legacy.memory_kind, MemoryKind::ConvGru);

    // DeltaNet requires memory_channels > 0.
    assert!(base.clone().with_memory_kind(MemoryKind::DeltaNet).validate().is_err());

    let delta_cfg = base.clone().with_memory_channels(32).with_memory_kind(MemoryKind::DeltaNet);
    assert!(delta_cfg.validate().is_ok());
    let gru_cfg = base.clone().with_memory_channels(32).with_memory_kind(MemoryKind::ConvGru);
    assert!(!delta_cfg.same_architecture(&gru_cfg));
    let dj = serde_json::to_string(&delta_cfg).unwrap();
    assert!(dj.contains("\"memory_kind\":\"delta_net\""), "got {dj}");
    assert_eq!(serde_json::from_str::<WorldModelConfig>(&dj).unwrap(), delta_cfg);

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

    // 1. Step-0 exact identity residual because fuse_out is zero-initialized.
    let feat = Tensor::randn([2, 16, 2, 2], 0.0, 0.5, &mut rng);
    let s0 = Tensor::randn([2, 8, 4, 1], 0.0, 0.5, &mut rng);
    let (fo, s1) = cell.forward(&feat, &s0).unwrap();
    assert_close(&fo, &feat, 1e-6, 1e-6, "delta zero-init identity");
    assert_eq!(s1.dims(), [2, 8, 4, 1]);
    assert_eq!(s1.dtype(), DType::F32);
    assert_ne!(bits(&s1), bits(&s0));

    // Also verify forward_opt(None) matches explicit zero state.
    let (fo_none, s1_none) = cell.forward_opt(&feat, None).unwrap();
    let (fo_zero, s1_zero) = cell.forward(&feat, &Tensor::zeros([2, 8, 4, 1])).unwrap();
    assert_eq!((bits(&fo_none), bits(&s1_none)), (bits(&fo_zero), bits(&s1_zero)));

    // 2. 200-step strict contractivity stability test in F32 (state never explodes).
    {
        let _ng = no_grad();
        let mut s = Tensor::zeros([1, 8, 4, 1]);
        let mut max_norm = 0.0f32;
        for step in 0..200 {
            let x = Tensor::randn([1, 16, 2, 2], 0.0, 1.0, &mut rng);
            let (_, sn) = cell.forward(&x, &s).unwrap();
            let vals = f32s(&sn);
            assert!(vals.iter().all(|v| v.is_finite()), "non-finite state at step {step}");
            let norm = vals.iter().map(|v| v * v).sum::<f32>().sqrt();
            max_norm = max_norm.max(norm);
            s = sn;
        }
        assert!(max_norm > 1e-3 && max_norm < 50.0, "unexpected 200-step state norm: {max_norm}");
    }

    // 3. Exact rank-1 Householder erasure + orthogonal key preservation.
    //    Construct a 1-head, d=4 cell where proj_qkv/proj_gates are controlled so k_1 = e_0,
    //    k_2 = e_1 are exact orthogonal unit keys.
    {
        let _ng = no_grad();
        let mut hrng = Rng::seed(2026);
        let hcell = DeltaMemoryCell::new_with_heads(4, 4, 1, &mut hrng).unwrap();
        // Make norm identity-like (1x1 feature with unit scale) and set proj_gates weight=0,
        // bias=[ln(99), 10.0] => alpha = 0.99, beta ≈ 1.0.
        hcell.proj_gates.weight.copy_from(&Tensor::zeros([2, 4])).unwrap();
        hcell
            .proj_gates
            .bias
            .as_ref()
            .unwrap()
            .copy_from(&Tensor::from_slice(&[99.0f32.ln(), 10.0], [2]).unwrap())
            .unwrap();
        // Zero proj_qkv weight so k, v come purely from bias: k = e_0, v_new = [0, 0, 5, -5].
        hcell.proj_qkv.weight.copy_from(&Tensor::zeros([12, 4, 1, 1])).unwrap();
        let bias = vec![
            0.0, 1.0, 0.0, 0.0, // q = e_1
            1.0, 0.0, 0.0, 0.0, // k = e_0
            0.0, 0.0, 5.0, -5.0, // v_new
        ];
        hcell.proj_qkv.bias.as_ref().unwrap().copy_from(&Tensor::from_vec(bias, [12]).unwrap()).unwrap();
        // Pre-populate S_0 = v1 * e_0^T + v2 * e_1^T where v1=[2, -2, 0, 0], v2=[0, 3, -3, 1].
        let s_init = Tensor::from_vec(
            vec![
                2.0f32, 0.0, 0.0, 0.0, // row 0
                -2.0, 3.0, 0.0, 0.0, // row 1
                0.0, -3.0, 0.0, 0.0, // row 2
                0.0, 1.0, 0.0, 0.0, // row 3
            ],
            [1, 4, 4, 1],
        )
        .unwrap();
        let x_dummy = Tensor::randn([1, 4, 1, 1], 0.0, 0.5, &mut hrng);
        let (_, s_after) = hcell.forward(&x_dummy, &s_init).unwrap();
        let mat = f32s(&s_after);
        // Column 0 (key e_0) must be erased from [2, -2, 0, 0] and replaced by v_new = [0, 0, 5, -5].
        let col0 = [mat[0], mat[4], mat[8], mat[12]];
        let col1 = [mat[1], mat[5], mat[9], mat[13]];
        for (got, want) in col0.into_iter().zip([0.0f32, 0.0, 5.0, -5.0]) {
            assert!((got - want).abs() < 1e-2, "erased key col0 mismatch: {col0:?}");
        }
        // Column 1 (orthogonal key e_1) must be untouched except for alpha = 0.99 decay.
        for (got, want) in col1.into_iter().zip([0.0f32, 2.97, -2.97, 0.99]) {
            assert!((got - want).abs() < 1e-3, "orthogonal key col1 disturbed: {col1:?}");
        }
    }

    // 4. 2-step BPTT finite-difference gradient check across all inputs & parameters.
    let cell_g = DeltaMemoryCell::new_with_heads(8, 8, 2, &mut rng).unwrap();
    {
        let _ng = no_grad();
        cell_g.fuse_out.weight.copy_from(&Tensor::randn([8, 8, 1, 1], 0.0, 0.35, &mut rng)).unwrap();
        if let Some(ref b) = cell_g.fuse_out.bias {
            b.copy_from(&Tensor::randn([8], 0.0, 0.2, &mut rng)).unwrap();
        }
    }
    let f1 = Tensor::randn([1, 8, 2, 2], 0.0, 0.5, &mut rng).requires_grad_();
    let f2 = Tensor::randn([1, 8, 2, 2], 0.0, 0.5, &mut rng).requires_grad_();
    let s_in = Tensor::randn([1, 8, 4, 1], 0.0, 0.4, &mut rng).requires_grad_();
    let wf = Tensor::randn([1, 8, 2, 2], 0.0, 0.5, &mut rng);
    let ws = Tensor::randn([1, 8, 4, 1], 0.0, 0.5, &mut rng);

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
    for (name, p) in cell_g.named_parameters() {
        let g = grads.get(&p).unwrap_or_else(|| panic!("missing grad on {name}"));
        let v = g.to_vec::<f32>().unwrap();
        assert!(v.iter().all(|x| x.is_finite()), "non-finite grad on {name}");
        assert!(v.iter().any(|x| x.abs() > 1e-6), "zero grad on {name}");
    }
    let eps = 1e-3f32;
    for (label, target, is_s) in [("s_in", &s_in, true), ("f1", &f1, false)] {
        let ana = grads.get(target).unwrap().to_vec::<f32>().unwrap();
        let base = target.detach().to_vec::<f32>().unwrap();
        for idx in 0..base.len().min(8) {
            let (mut p, mut m) = (base.clone(), base.clone());
            p[idx] += eps;
            m[idx] -= eps;
            let (tp, tm) =
                (Tensor::from_vec(p, target.dims()).unwrap(), Tensor::from_vec(m, target.dims()).unwrap());
            let (lp, lm) = if is_s {
                (
                    eval(&f1.detach(), &f2.detach(), &tp).item::<f32>().unwrap(),
                    eval(&f1.detach(), &f2.detach(), &tm).item::<f32>().unwrap(),
                )
            } else {
                (
                    eval(&tp, &f2.detach(), &s_in.detach()).item::<f32>().unwrap(),
                    eval(&tm, &f2.detach(), &s_in.detach()).item::<f32>().unwrap(),
                )
            };
            let fd = (lp - lm) / (2.0 * eps);
            assert!((ana[idx] - fd).abs() < 5e-3 + 2e-2 * fd.abs(), "{label}[{idx}]: {} vs {fd}", ana[idx]);
        }
    }
}

#[test]
fn delta_memory_flow_dit_io_resume_rollout_and_gpu_plans() {
    let mut rng = Rng::seed(3141);
    let cfg = tiny_cfg(32, 2, 4)
        .with_memory_channels(16)
        .with_memory_kind(MemoryKind::DeltaNet)
        .with_reward_done(true);
    let model = FlowWorldModel::new(cfg.clone(), &mut Rng::seed(41)).unwrap();
    perturb_layers(&model, 3141, 0.15, &["out_conv.", "film.proj.", "fuse_out."]);
    assert_eq!(model.memory_shape(2, [32, 32]), Some([2, 16, 4, 1]));

    // 1. .folo bytes + file + F16 export round-trip.
    let dir = TestDir::new("world-delta-io");
    let meta = WorldWeightsMeta::new(cfg.clone(), OdeSolver::UniPc2, 2, None).unwrap();
    let raw = write_world_weights_to_bytes(&model, &meta, None).unwrap();
    let (loaded_b, meta_b) = load_world_weights_from_bytes(raw).unwrap();
    assert_eq!(meta_b, meta);
    assert_eq!(state_bits(&loaded_b), state_bits(&model));
    let wpath = dir.join("delta.folo");
    let f16path = dir.join("delta_f16.folo");
    save_world_weights(&wpath, &model, &meta, None).unwrap();
    export_world_f16(&f16path, &model, &meta, None).unwrap();
    let (loaded_d, _) = load_world_weights(&wpath).unwrap();
    assert_eq!(state_bits(&loaded_d), state_bits(&model));
    assert!(!FoloFile::open(&f16path).unwrap().file_metadata().fused());
    assert!(std::fs::metadata(&f16path).unwrap().len() < std::fs::metadata(&wpath).unwrap().len());
    let (loaded_f16, meta_f16) = load_world_weights(&f16path).unwrap();
    assert_eq!(meta_f16, meta);
    let x_chk = Tensor::randn([1, 3, 32, 32], 0.0, 0.5, &mut rng);
    let c_chk = Tensor::randn([1, 6, 32, 32], 0.0, 0.5, &mut rng);
    let a_chk = Tensor::from_slice(&[1u32, 2], [1, 2]).unwrap();
    let s_chk = Tensor::randn([1, 16, 4, 1], 0.0, 0.3, &mut rng);
    let ref_out = model
        .predict_velocity_with_memory(
            &x_chk,
            &c_chk,
            &Tensor::zeros([1]),
            &Tensor::zeros([1]),
            &a_chk,
            Some(&s_chk),
        )
        .unwrap();
    let f16_out = loaded_f16
        .predict_velocity_with_memory(
            &x_chk,
            &c_chk,
            &Tensor::zeros([1]),
            &Tensor::zeros([1]),
            &a_chk,
            Some(&s_chk),
        )
        .unwrap();
    assert_close(&f16_out.velocity, &ref_out.velocity, 2e-2, 2e-2, "f16 delta vel");
    assert_close(
        f16_out.memory_out.as_ref().unwrap(),
        ref_out.memory_out.as_ref().unwrap(),
        2e-2,
        2e-2,
        "f16 delta state",
    );

    // 2. DiTWorldModel with DeltaNet works cleanly too.
    let dit_cfg = tiny_dit_cfg(16, 2, 4).with_memory_channels(16).with_memory_kind(MemoryKind::DeltaNet);
    let dit = DiTWorldModel::new(dit_cfg, &mut Rng::seed(42)).unwrap();
    assert_eq!(dit.memory_shape(2, [16, 16]), Some([2, 16, 4, 1]));
    let x_dit = Tensor::randn([2, 3, 16, 16], 0.0, 0.5, &mut rng);
    let c_dit = Tensor::randn([2, 6, 16, 16], 0.0, 0.5, &mut rng);
    let a_dit = Tensor::from_slice(&[0u32, 1, 2, 3], [2, 2]).unwrap();
    let out_dit = dit
        .predict_velocity_with_memory(&x_dit, &c_dit, &Tensor::zeros([2]), &Tensor::zeros([2]), &a_dit, None)
        .unwrap();
    assert_eq!(out_dit.memory_out.as_ref().unwrap().dims(), [2, 16, 4, 1]);

    // 3. RolloutEngine + BatchedRolloutEngine fork/restore/select_branches parity.
    let scfg = SampleConfig::new(OdeSolver::UniPc2, 2).with_deterministic_init(true);
    let mut eng = RolloutEngine::new(clone_flow_model(&model, Device::Cpu), scfg, 77).unwrap();
    let mut beng = BatchedRolloutEngine::new(clone_flow_model(&model, Device::Cpu), scfg, 2, 77).unwrap();
    let init_ctx = Tensor::randn([1, 6, 32, 32], 0.0, 0.5, &mut rng);
    eng.reset_tensor(init_ctx.clone(), Some(77)).unwrap();
    beng.reset_from_rollout_state(eng.state()).unwrap();
    let s1 = eng.step(&Action::Discrete(1)).unwrap();
    let bs1 = beng.step_batch(&[Action::Discrete(1), Action::Discrete(2)]).unwrap();
    assert_close(&bs1.frames.as_ref().unwrap().narrow(0, 0, 1).unwrap(), &s1.frame, 1e-5, 1e-5, "batched b0");
    let snap = eng.fork_state();
    let s2a = eng.step(&Action::Discrete(2)).unwrap();
    eng.restore_state(snap).unwrap();
    let s2b = eng.step(&Action::Discrete(2)).unwrap();
    assert_eq!(bits(&s2a.frame), bits(&s2b.frame));

    // 4. Bit-exact CPU BPTT checkpoint resume with DeltaNet.
    let (ds, _, _, _) = build_delayed_cue_dataset(16);
    let train_cfg = WorldTrainConfig {
        model: tiny_cfg(16, 2, 2).with_memory_channels(8).with_memory_kind(MemoryKind::DeltaNet),
        batch_size: 2,
        bptt_steps: 3,
        use_ema: true,
        ..tiny_train_cfg(16, 2, 2, 2)
    };
    verify_bit_exact_resume(&dir.join("resume"), train_cfg, ds.clone(), None);

    // 5. GPU F32 BPTT parity + ForwardPlans::run_many replay + F16 AMP smoke.
    let Some(dev) = gpu() else { return };
    let gpu_m = clone_flow_model(&model, dev);
    let obj = FlowObjective::new(FlowObjectiveConfig {
        context_noise_prob: 0.0,
        cfg_drop_prob: 0.0,
        ..Default::default()
    })
    .unwrap();
    let (x0, x1, c0, c1, a0, a1) = (
        Tensor::randn([2, 3, 32, 32], 0.0, 0.5, &mut rng),
        Tensor::randn([2, 3, 32, 32], 0.0, 0.5, &mut rng),
        Tensor::randn([2, 6, 32, 32], 0.0, 0.5, &mut rng),
        Tensor::randn([2, 6, 32, 32], 0.0, 0.5, &mut rng),
        Tensor::from_slice(&[0u32, 1, 2, 3], [2, 2]).unwrap(),
        Tensor::from_slice(&[1u32, 2, 3, 0], [2, 2]).unwrap(),
    );
    let run2 = |m: &FlowWorldModel, d: Device| {
        let mut r = Rng::seed(505);
        let mv = |t: &Tensor| if d.is_cpu() { t.clone() } else { t.to_device(d).unwrap() };
        let (l0, h0) =
            obj.compute_loss_with_memory(m, &mv(&x0), &mv(&c0), &mv(&a0), None, None, None, &mut r).unwrap();
        let (l1, h1) = obj
            .compute_loss_with_memory(m, &mv(&x1), &mv(&c1), &mv(&a1), None, None, h0.as_ref(), &mut r)
            .unwrap();
        (h1.unwrap(), l0.total.add(&l1.total).unwrap().mul_scalar(0.5).unwrap().backward().unwrap())
    };
    let ((h1c, gc), (h1g, gg)) = (run2(&model, Device::Cpu), run2(&gpu_m, dev));
    assert_close(&h1g, &h1c, 3e-3, 3e-3, "gpu delta bptt h1");
    for ((n, pc), (_, pg)) in model.named_parameters().into_iter().zip(gpu_m.named_parameters()) {
        if n.starts_with("mid.memory.") {
            assert_close(gg.get(&pg).unwrap(), gc.get(&pc).unwrap(), 1e-2, 1e-2, &n);
        }
    }

    let mut ge = RolloutEngine::new(gpu_m, scfg, 77).unwrap();
    eng.reset_tensor(init_ctx.clone(), Some(77)).unwrap();
    ge.reset_tensor(init_ctx, Some(77)).unwrap();
    for a in [1, 2, 3, 0] {
        let (sc, sg) = (eng.step(&Action::Discrete(a)).unwrap(), ge.step(&Action::Discrete(a)).unwrap());
        assert_close(&sg.frame, &sc.frame, 5e-3, 5e-3, "gpu delta frame");
        assert_close(
            ge.state().memory.as_ref().unwrap(),
            eng.state().memory.as_ref().unwrap(),
            5e-3,
            5e-3,
            "gpu delta state",
        );
    }
    assert!(ge.plan_replays() >= 2, "refusal={:?}", ge.plan_refusal());

    if let Some(f16_dev) = gpu_f16() {
        let mut amp_m = clone_flow_model(&model, f16_dev);
        let x_g = x0.to_device(f16_dev).unwrap();
        let c_g = c0.to_device(f16_dev).unwrap();
        let a_g = a0.to_device(f16_dev).unwrap();
        let (_, mem_amp) = with_autocast(true, || {
            obj.compute_loss_with_memory(&amp_m, &x_g, &c_g, &a_g, None, None, None, &mut Rng::seed(9))
                .unwrap()
        });
        assert_eq!(mem_amp.unwrap().dtype(), DType::F32, "DeltaNet state must stay F32 under AMP");
        // Verify F16 weights rollout preserves strict F32 DeltaNet memory across reset, step, and restore_state.
        amp_m.to_dtype(DType::F16).unwrap();
        let mut eng_f16 = RolloutEngine::new(amp_m, scfg, 77).unwrap();
        eng_f16.reset_tensor(Tensor::randn([1, 6, 32, 32], 0.0, 0.5, &mut rng), Some(77)).unwrap();
        assert_eq!(
            eng_f16.state().memory.as_ref().unwrap().dtype(),
            DType::F32,
            "initial DeltaNet memory must stay F32 on F16 engine"
        );
        let out_f16 = eng_f16.step(&Action::Discrete(1)).unwrap();
        assert!(f32s(&out_f16.frame).iter().all(|v| v.is_finite()));
        assert_eq!(
            eng_f16.state().memory.as_ref().unwrap().dtype(),
            DType::F32,
            "stepped DeltaNet memory must stay F32 on F16 engine"
        );
        let snap_f16 = eng_f16.state().clone();
        eng_f16.restore_state(snap_f16).unwrap();
        let out_f16_2 = eng_f16.step(&Action::Discrete(2)).unwrap();
        assert!(f32s(&out_f16_2.frame).iter().all(|v| v.is_finite()));
        assert_eq!(eng_f16.state().memory.as_ref().unwrap().dtype(), DType::F32);
    }
}

fn build_delayed_cue_dataset(size: u32) -> (Arc<InMemoryWorldDataset>, Image, Image, Image) {
    let (red, blue, gray) = (
        Image::new(size, size, [230, 30, 30]),
        Image::new(size, size, [30, 30, 230]),
        Image::new(size, size, [128, 128, 128]),
    );
    let mk = |id: &str, cue: &Image| InMemoryEpisode {
        id: id.into(),
        frames: [0, 1, 1, 1, 1, 1, 1, 0, 1, 1]
            .into_iter()
            .map(|k| if k == 0 { cue.clone() } else { gray.clone() })
            .collect(),
        transitions: EpisodeTransitions {
            actions_discrete: vec![0, 0, 0, 0, 0, 0, 1, 0, 0],
            actions_continuous: Vec::new(),
            rewards: None,
            dones: None,
        },
        meta_json: None,
    };
    let ds = Arc::new(InMemoryWorldDataset {
        split: Split::Train,
        action_space: ActionSpace::Discrete { names: vec!["step".into(), "reveal".into()] },
        fps: 10.0,
        resolution: [size, size],
        has_rewards: false,
        has_dones: false,
        episodes: vec![mk("red_0", &red), mk("blue_0", &blue)],
    });
    (ds, red, blue, gray)
}

fn frame_mse(pred: &Image, target: &Image) -> f64 {
    pred.data.iter().zip(&target.data).map(|(&a, &b)| ((a as f64 - b as f64) / 255.0).powi(2)).sum::<f64>()
        / pred.data.len() as f64
}

fn rb_diff(img: &Image) -> f32 {
    let (r, b) = img
        .data
        .as_chunks::<3>()
        .0
        .iter()
        .fold((0.0f32, 0.0f32), |(rs, bs), p| (rs + p[0] as f32, bs + p[2] as f32));
    (r - b) / (img.width * img.height) as f32
}

fn eval_delayed_cue(model: &FlowWorldModel, red: &Image, blue: &Image) -> (f64, f64, f32, f32) {
    let clone_m = model.clone_structure(1).unwrap();
    copy_module_tensors(&clone_m, model);
    let mut eng = RolloutEngine::new(clone_m, SampleConfig::new(OdeSolver::Euler, 1), 9001).unwrap();
    let (mut mse_sum, mut rb) = (0.0, [0.0f32; 2]);
    for (i, cue) in [red, blue].iter().enumerate() {
        eng.reset_frames(std::slice::from_ref(*cue), Some(9001)).unwrap();
        let mut pred7 = None;
        for step in 0..7 {
            let out = eng.step(&Action::Discrete(if step == 6 { 1 } else { 0 })).unwrap();
            if step == 6 {
                pred7 = Some(out.frame_image().unwrap());
            }
        }
        let p = pred7.unwrap();
        mse_sum += frame_mse(&p, cue);
        rb[i] = rb_diff(&p);
    }
    let mse = mse_sum * 0.5;
    (mse, if mse <= 1e-12 { 100.0 } else { -10.0 * mse.log10() }, rb[0], rb[1])
}

#[test]
fn delta_memory_delayed_cue_long_horizon_recall() {
    let (ds, red, blue, gray) = build_delayed_cue_dataset(8);
    let train_variant = |mem_ch: usize, kind: MemoryKind, epochs: u32| {
        let mut mcfg = tiny_cfg(8, 2, 2).with_memory_channels(mem_ch);
        if mem_ch > 0 {
            mcfg = mcfg.with_memory_kind(kind);
        }
        let cfg = WorldTrainConfig {
            model: mcfg,
            flow: FlowObjectiveConfig {
                t_zero_prob: 1.0,
                x1_loss_weighting: true,
                l1_loss_weight: 0.0,
                edge_loss_weight: 0.0,
                context_noise_prob: 0.0,
                cfg_drop_prob: 0.0,
                ..Default::default()
            },
            optimizer: WorldOptimizerChoice::MuSgd,
            epochs,
            batch_size: 2,
            lr0: 7e-2,
            lrf: 0.2,
            weight_decay: 0.0,
            warmup_iters: 2,
            bptt_steps: 9,
            use_ema: false,
            seed: 42,
            ..tiny_train_cfg(8, 2, 2, epochs)
        };
        let mut tr = WorldTrainer::new(cfg, ds.clone(), None).unwrap();
        tr.train().unwrap();
        tr.into_model()
    };

    let (smse, spsnr, _, _) = eval_delayed_cue(&train_variant(0, MemoryKind::ConvGru, 25), &red, &blue);
    let delta_model = train_variant(16, MemoryKind::DeltaNet, 85);
    let (dmse, dpsnr, dred, dblue) = eval_delayed_cue(&delta_model, &red, &blue);
    assert!(
        dmse < smse * 0.5 && dpsnr > spsnr + 3.0 && dred > 60.0 && dblue < -60.0,
        "DeltaNet delayed recall failed: dmse={dmse} smse={smse} dpsnr={dpsnr} spsnr={spsnr} dred={dred} dblue={dblue}"
    );

    // Pure-memory counterfactual swap control: identical gray context, swap only DeltaNet matrix S_t.
    delta_model.eval();
    let _ng = no_grad();
    let (scfg, z0) =
        (SampleConfig::new(OdeSolver::Euler, 1), Tensor::randn([1, 3, 8, 8], 0.0, 1.0, &mut Rng::seed(707)));
    let (a_cor, a_rev) =
        (Tensor::from_slice(&[0u32, 0], [1, 2]).unwrap(), Tensor::from_slice(&[0u32, 1], [1, 2]).unwrap());
    let to_ctx = |imgs: &[Image]| {
        folo_world::images_to_context_tensor(imgs, 2, [8, 8], Device::Cpu, DType::F32).unwrap()
    };
    let ctx_gg = to_ctx(&[gray.clone(), gray.clone()]);
    let harvest = |cue: &Image| {
        let (c0, c1) = (to_ctx(std::slice::from_ref(cue)), to_ctx(&[cue.clone(), gray.clone()]));
        let mut s = None;
        for step in 0..6 {
            let ctx = match step {
                0 => &c0,
                1 => &c1,
                _ => &ctx_gg,
            };
            s = sample_next_frame_from_noise_with_memory(&delta_model, ctx, &a_cor, &z0, s.as_ref(), &scfg)
                .unwrap()
                .memory;
        }
        s.unwrap()
    };
    let eval_s = |s: &Tensor| {
        let img = folo_world::neg_one_tensor_to_image(
            &sample_next_frame_from_noise_with_memory(&delta_model, &ctx_gg, &a_rev, &z0, Some(s), &scfg)
                .unwrap()
                .frame,
        )
        .unwrap();
        (img.clone(), rb_diff(&img))
    };
    let ((ir, cr), (ib, cb), (iz, _)) =
        (eval_s(&harvest(&red)), eval_s(&harvest(&blue)), eval_s(&Tensor::zeros([1, 16, 4, 1])));
    assert!(cr > 60.0 && cb < -60.0 && (cr - cb) > 140.0, "counterfactual swap: cr={cr}, cb={cb}");
    assert!(
        0.5 * (frame_mse(&ir, &red) + frame_mse(&ib, &blue))
            < 0.25 * 0.5 * (frame_mse(&iz, &red) + frame_mse(&iz, &blue))
    );
}
