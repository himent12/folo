//! Deterministic tests for DreamerV3 symlog two-hot distributional value estimation
//! (`SymlogTwoHot`, `WorldValueHead`), TD(λ) target computation (`compute_lambda_returns`),
//! native value training (`ValueHeadTrainer`), and terminal MPC bootstrapping
//! (`ValueBootstrappedScorer` across `Exhaustive`, `BeamSearch`, `Cem`, and `Mppi`).

mod regressions;

use folo_core::rng::Rng;
use folo_core::testing::{GradCheck, grad_check_with};
use folo_core::{DType, Device, Tensor, no_grad};
use folo_data::{
    Image, Split,
    world::{Action, ActionSpace, DoneFlag, EpisodeTransitions, InMemoryEpisode, InMemoryWorldDataset},
};
use folo_nn::{Module, NamedTensor, Result as NnResult};
use folo_test_support::TestDir;
use folo_world::{
    BranchScoreContext, OdeSolver, PlannerConfig, Result, SampleConfig, SymlogTwoHot,
    ValueBootstrappedScorer, ValueHeadLrSchedule, ValueHeadTrainConfig, ValueHeadTrainer, VelocityOutput,
    WorldActionConfig, WorldModel, WorldModelConfig, WorldPlanner, WorldScale, WorldVae, WorldVaeConfig,
    WorldValueHead, WorldValueHeadConfig, compute_lambda_returns, inspect_world_value_head_meta, symexp_f32,
    symlog_f32,
};

fn gpu() -> Option<Device> {
    let ctx = match folo_gpu::GpuContext::shared() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("note: skipping GPU test, no adapter: {e}");
            return None;
        }
    };
    if ctx.summary().device_type == "Cpu" && std::env::var("FOLO_GPU_TEST_SOFTWARE").is_err() {
        eprintln!("note: skipping GPU test on software adapter {}", ctx.summary().name);
        return None;
    }
    folo_gpu::init().ok()
}

fn solid_image(w: u32, h: u32, rgb: [u8; 3]) -> Image {
    let mut data = Vec::with_capacity((w * h * 3) as usize);
    for _ in 0..(w * h) {
        data.extend_from_slice(&rgb);
    }
    Image { width: w, height: h, data }
}

fn assert_close_f32(got: f32, want: f32, atol: f32, rtol: f32, label: &str) {
    assert!(
        got.is_finite() && (got - want).abs() <= atol + rtol * want.abs(),
        "{label}: got {got}, want {want} (atol={atol}, rtol={rtol})"
    );
}

#[test]
fn symlog_twohot_validation_and_eight_order_roundtrip() {
    assert!(SymlogTwoHot::new(2, 20.0).is_err());
    assert!(SymlogTwoHot::new(254, 20.0).is_err());
    assert!(SymlogTwoHot::new(255, 0.0).is_err());
    assert!(SymlogTwoHot::new(255, -5.0).is_err());
    assert!(SymlogTwoHot::new(255, f32::NAN).is_err());
    assert!(SymlogTwoHot::new(255, 100.0).is_err());

    let codec = SymlogTwoHot::default();
    assert_eq!(codec.num_bins, 255);
    assert_eq!(codec.max_symlog, 20.0);
    let centers = codec.bin_centers();
    assert_eq!(centers.len(), 255);
    assert_eq!(centers[0], -20.0);
    assert_eq!(centers[127], 0.0);
    assert_eq!(centers[254], 20.0);

    // Round-trip across 8 orders of magnitude: [-1e6, +1e6].
    let targets = vec![-1e6f32, -100.0, -1.0, 0.0, 1.0, 100.0, 1e6];
    let t = Tensor::from_vec(targets.clone(), [targets.len()]).unwrap();
    let twohot = codec.encode_twohot(&t).unwrap();
    assert_eq!(twohot.dims(), [targets.len(), 255]);
    assert_eq!(twohot.dtype(), DType::F32);

    // Verify [B, 1] produces identical encoding.
    let twohot_2d = codec.encode_twohot(&t.reshape([targets.len(), 1]).unwrap()).unwrap();
    assert_eq!(twohot.to_vec::<f32>().unwrap(), twohot_2d.to_vec::<f32>().unwrap());

    let rows = twohot.to_vec::<f32>().unwrap();
    for (b, &want_val) in targets.iter().enumerate() {
        let row = &rows[b * 255..(b + 1) * 255];
        let sum: f32 = row.iter().sum();
        assert_close_f32(sum, 1.0, 1e-5, 0.0, &format!("row {b} weight sum"));
        let nonzeros: Vec<(usize, f32)> = row.iter().copied().enumerate().filter(|&(_, w)| w > 0.0).collect();
        assert!(
            nonzeros.len() == 1 || (nonzeros.len() == 2 && nonzeros[1].0 == nonzeros[0].0 + 1),
            "row {b} expected 1 or 2 adjacent nonzero bins, got {nonzeros:?}"
        );
        if want_val == 0.0 {
            assert_eq!(nonzeros, vec![(127, 1.0)], "0.0 must map cleanly to center bin 127");
        }
        let exp_symlog: f32 = row.iter().zip(&centers).map(|(&w, &c)| w * c).sum();
        let decoded = symexp_f32(exp_symlog);
        assert_close_f32(decoded, want_val, 1e-4, 1e-4, &format!("roundtrip value {want_val}"));
    }

    // Boundary clamping beyond +/-symexp(max_symlog) puts exact 1.0 on endpoint bins.
    let extremes = Tensor::from_vec(vec![-1e20f32, 1e20f32], [2]).unwrap();
    let ext_w = codec.encode_twohot(&extremes).unwrap().to_vec::<f32>().unwrap();
    assert_eq!(ext_w[0], 1.0);
    assert!(ext_w[1..255].iter().all(|&w| w == 0.0));
    assert_eq!(ext_w[255 + 254], 1.0);
    assert!(ext_w[255..255 + 254].iter().all(|&w| w == 0.0));

    // decode_expectation matches exact point mass & uniform zero logits.
    let zero_logits = Tensor::zeros([3, 255]);
    let zero_vals = codec.decode_expectation(&zero_logits).unwrap().to_vec::<f32>().unwrap();
    for &v in &zero_vals {
        assert_close_f32(v, 0.0, 1e-5, 0.0, "uniform zero logits expectation");
    }

    // Peaked logits at bin 254 decode to symexp(20.0), and F16 logits promote cleanly to F32.
    let mut peaked = vec![-30.0f32; 255];
    peaked[200] = 30.0;
    let peaked_f32 = Tensor::from_vec(peaked, [1, 255]).unwrap();
    let want_v = symexp_f32(centers[200]);
    let dec_f32 = codec.decode_expectation(&peaked_f32).unwrap().to_vec::<f32>().unwrap()[0];
    assert_close_f32(dec_f32, want_v, 1e-2, 1e-4, "peaked bin F32 decode");
    let dec_f16 =
        codec.decode_expectation(&peaked_f32.to_dtype(DType::F16).unwrap()).unwrap().to_vec::<f32>().unwrap()
            [0];
    assert_close_f32(dec_f16, want_v, 1e-1, 1e-3, "peaked bin F16 decode promoted to F32");
}

#[test]
fn symlog_twohot_loss_and_value_head_finite_difference_grad_check() {
    let codec = SymlogTwoHot::new(11, 5.0).unwrap();
    let mut rng = Rng::seed(1234);
    let logits = Tensor::randn([3, 11], 0.0, 1.0, &mut rng);
    let targets = Tensor::from_vec(vec![-25.0f32, 0.0, 17.5], [3]).unwrap();

    // 1. Finite-difference gradient check on SymlogTwoHot::loss wrt logits.
    let opts = GradCheck { eps: 1e-3, atol: 2e-3, rtol: 1e-2, max_checks: 0, seed: 77 };
    grad_check_with(
        |xs| codec.loss(&xs[0], &targets).map_err(|e| folo_core::Error::Autograd(e.to_string())),
        &[logits],
        &opts,
    )
    .expect("SymlogTwoHot::loss grad_check failed");

    // 2. Finite-difference gradient check through full WorldValueHead -> SymlogTwoHot::loss.
    let cfg = WorldValueHeadConfig::new(3)
        .with_channels(vec![4, 8])
        .with_hidden_dim(8)
        .with_groups(4)
        .with_dist(codec);
    let head = WorldValueHead::new(cfg, &mut Rng::seed(99)).unwrap();

    // Zero-init check first: fresh head outputs exact 0.0 logits and ~0.0 value.
    let x = Tensor::randn([2, 3, 8, 8], 0.0, 1.0, &mut Rng::seed(11));
    let init_logits = head.forward_logits(&x).unwrap().to_vec::<f32>().unwrap();
    assert!(init_logits.iter().all(|&v| v == 0.0), "fresh WorldValueHead must be zero-initialized");
    let init_vals = head.predict_value(&x).unwrap().to_vec::<f32>().unwrap();
    for &v in &init_vals {
        assert_close_f32(v, 0.0, 1e-5, 0.0, "fresh WorldValueHead initial value");
    }

    // Perturb final projection weights from zero so gradients flow non-trivially through the conv trunk.
    {
        let _ng = no_grad();
        let mut prng = Rng::seed(555);
        for (name, p) in head.named_parameters() {
            if name == "out.weight" {
                let w = Tensor::randn(p.shape(), 0.0, 0.2, &mut prng);
                p.copy_from(&w).unwrap();
            }
        }
    }
    let y = Tensor::from_vec(vec![-3.5f32, 12.0], [2]).unwrap();
    let head_opts = GradCheck { eps: 2e-3, atol: 5e-3, rtol: 2e-2, max_checks: 24, seed: 88 };
    grad_check_with(
        |xs| {
            let logits =
                head.forward_logits(&xs[0]).map_err(|e| folo_core::Error::Autograd(e.to_string()))?;
            codec.loss(&logits, &y).map_err(|e| folo_core::Error::Autograd(e.to_string()))
        },
        std::slice::from_ref(&x),
        &head_opts,
    )
    .expect("WorldValueHead input grad_check failed");

    // Verify all parameters receive finite gradients on backward.
    let loss = codec.loss(&head.forward_logits(&x).unwrap(), &y).unwrap();
    let grads = loss.backward().unwrap();
    for (name, p) in head.named_parameters() {
        let g = grads.get(&p).unwrap_or_else(|| panic!("missing grad for {name}"));
        let gv = g.to_vec::<f32>().unwrap();
        assert!(gv.iter().all(|v| v.is_finite()), "non-finite grad in {name}");
        assert!(gv.iter().any(|&v| v.abs() > 1e-9), "zero grad in {name}");
    }
}

#[test]
fn compute_lambda_returns_exact_analytical_running_terminated_truncated() {
    let gamma = 0.9f32;
    let rewards = [1.0f32, 2.0, 3.0, 4.0];
    let boot = [10.0f32, 20.0, 30.0, 40.0, 50.0];

    // Case 1: Mixed [Running, Truncated, Running, Terminated] across lambda = 0.0, 1.0, 0.95.
    let flags = [DoneFlag::Running, DoneFlag::Truncated, DoneFlag::Running, DoneFlag::Terminated];

    // lambda = 0.0 (1-step TD):
    // t=3 (Terminated): G3 = r3 = 4.0 (cont = 0, boot[4] ignored!)
    // t=2 (Running):    G2 = r2 + gamma * boot[3] = 3.0 + 0.9 * 40.0 = 39.0
    // t=1 (Truncated):  G1 = r1 + gamma * boot[2] = 2.0 + 0.9 * 30.0 = 29.0 (bootstraps without death!)
    // t=0 (Running):    G0 = r0 + gamma * boot[1] = 1.0 + 0.9 * 20.0 = 19.0
    let td0 = compute_lambda_returns(&rewards, &flags, &boot, gamma, 0.0).unwrap();
    let want_td0 = [19.0f32, 29.0, 39.0, 4.0];
    for i in 0..4 {
        assert_close_f32(td0[i], want_td0[i], 1e-5, 0.0, &format!("td0[{i}]"));
    }

    // lambda = 1.0 (Monte Carlo with truncation bootstrapping & zero cross-episode leakage):
    // t=3 (Terminated): G3 = 4.0
    // t=2 (Running):    G2 = 3.0 + 0.9 * G3 = 3.0 + 3.6 = 6.6
    // t=1 (Truncated):  G1 = 2.0 + 0.9 * boot[2] = 2.0 + 27.0 = 29.0 (breaks chain, does NOT use G2!)
    // t=0 (Running):    G0 = 1.0 + 0.9 * G1 = 1.0 + 26.1 = 27.1
    let mc = compute_lambda_returns(&rewards, &flags, &boot, gamma, 1.0).unwrap();
    let want_mc = [27.1f32, 29.0, 6.6, 4.0];
    for i in 0..4 {
        assert_close_f32(mc[i], want_mc[i], 1e-5, 0.0, &format!("mc[{i}]"));
    }

    // lambda = 0.95 (DreamerV3 default):
    let g = 0.9f64;
    let l = 0.95f64;
    let g3 = 4.0f64;
    let g2 = 3.0 + g * ((1.0 - l) * 40.0 + l * g3);
    let g1 = 2.0 + g * 30.0; // Truncated: exact bootstrap from boot[2] = 30.0
    let g0 = 1.0 + g * ((1.0 - l) * 20.0 + l * g1);
    let td95 = compute_lambda_returns(&rewards, &flags, &boot, gamma, 0.95).unwrap();
    for (i, &want) in [g0, g1, g2, g3].iter().enumerate() {
        assert_close_f32(td95[i], want as f32, 1e-5, 0.0, &format!("td95[{i}]"));
    }

    // Case 2: Open-ended all-Running episode bootstraps from boot[T] at t = T - 1.
    let all_run = [DoneFlag::Running; 4];
    let run_mc = compute_lambda_returns(&rewards, &all_run, &boot, gamma, 1.0).unwrap();
    let e3 = 4.0 + 0.9 * 50.0;
    let e2 = 3.0 + 0.9 * e3;
    let e1 = 2.0 + 0.9 * e2;
    let e0 = 1.0 + 0.9 * e1;
    for (i, &want) in [e0, e1, e2, e3].iter().enumerate() {
        assert_close_f32(run_mc[i], want as f32, 1e-4, 0.0, &format!("all_run[{i}]"));
    }

    // Validation errors.
    assert!(compute_lambda_returns(&rewards, &flags[..3], &boot, gamma, 0.95).is_err());
    assert!(compute_lambda_returns(&rewards, &flags, &boot[..4], gamma, 0.95).is_err());
    assert!(compute_lambda_returns(&rewards, &flags, &boot, 1.1, 0.95).is_err());
    assert!(compute_lambda_returns(&rewards, &flags, &boot, gamma, -0.1).is_err());
    assert!(compute_lambda_returns(&[f32::NAN], &[DoneFlag::Running], &[0.0, 0.0], 0.99, 0.95).is_err());
    assert!(compute_lambda_returns(&[], &[], &[], 0.99, 0.95).unwrap().is_empty());
}

#[test]
fn world_value_head_folo_save_load_and_bytes_roundtrip() {
    let dir = TestDir::new("folo-value-head-io");
    let cfg = WorldValueHeadConfig::new(4)
        .with_channels(vec![8, 16])
        .with_hidden_dim(16)
        .with_groups(4)
        .with_num_bins(51)
        .with_max_symlog(12.0);
    let head = WorldValueHead::new(cfg.clone(), &mut Rng::seed(42)).unwrap();
    {
        let _ng = no_grad();
        let mut prng = Rng::seed(7);
        for (name, p) in head.named_parameters() {
            if name.starts_with("out.") {
                p.copy_from(&Tensor::randn(p.shape(), 0.0, 0.25, &mut prng)).unwrap();
            }
        }
    }
    head.eval();

    let x = Tensor::randn([3, 4, 8, 8], 0.0, 1.0, &mut Rng::seed(100));
    let ref_logits = head.forward_logits(&x).unwrap().to_vec::<f32>().unwrap();
    let ref_vals = head.predict_value(&x).unwrap().to_vec::<f32>().unwrap();

    // 1. Native .folo file round-trip + metadata inspection.
    let path = dir.path().join("critic.folo");
    head.save_folo(&path).unwrap();
    let meta = inspect_world_value_head_meta(&path).unwrap();
    assert_eq!(meta.value_head, cfg);

    let loaded = WorldValueHead::load_folo(&path, Device::Cpu).unwrap();
    assert_eq!(loaded.config(), &cfg);
    assert_eq!(loaded.forward_logits(&x).unwrap().to_vec::<f32>().unwrap(), ref_logits);
    assert_eq!(loaded.predict_value(&x).unwrap().to_vec::<f32>().unwrap(), ref_vals);

    // 2. wasm32-clean bytes round-trip.
    let bytes = head.to_bytes().unwrap();
    let from_bytes = WorldValueHead::from_bytes(bytes, Device::Cpu).unwrap();
    assert_eq!(from_bytes.forward_logits(&x).unwrap().to_vec::<f32>().unwrap(), ref_logits);
    assert_eq!(from_bytes.predict_value(&x).unwrap().to_vec::<f32>().unwrap(), ref_vals);

    // 3. F16 export + reload parity.
    let f16_path = dir.path().join("critic_f16.folo");
    head.export_f16(&f16_path).unwrap();
    let loaded_f16 = WorldValueHead::load_folo(&f16_path, Device::Cpu).unwrap();
    let f16_vals = loaded_f16.predict_value(&x).unwrap().to_vec::<f32>().unwrap();
    for (i, (&got, &want)) in f16_vals.iter().zip(&ref_vals).enumerate() {
        assert_close_f32(got, want, 5e-2, 2e-2, &format!("f16 reload val[{i}]"));
    }
}

#[test]
fn world_value_head_gpu_f32_and_f16_parity() {
    let Some(dev) = gpu() else { return };
    let cfg = WorldValueHeadConfig::new(8)
        .with_channels(vec![16, 32])
        .with_hidden_dim(32)
        .with_groups(8)
        .with_num_bins(65)
        .with_max_symlog(15.0);
    let cpu_head = WorldValueHead::new(cfg, &mut Rng::seed(314)).unwrap();
    {
        let _ng = no_grad();
        let mut prng = Rng::seed(271);
        for (name, p) in cpu_head.named_parameters() {
            if name.starts_with("out.") {
                p.copy_from(&Tensor::randn(p.shape(), 0.0, 0.2, &mut prng)).unwrap();
            }
        }
    }
    cpu_head.eval();

    let mut gpu_head = cpu_head.clone_weights().unwrap();
    gpu_head.to_device(dev).unwrap();
    gpu_head.eval();

    let x_cpu = Tensor::randn([4, 8, 16, 16], 0.0, 1.0, &mut Rng::seed(999));
    let x_gpu = x_cpu.to_device(dev).unwrap();
    let targets_cpu = Tensor::from_vec(vec![-50.0f32, -1.0, 0.0, 120.0], [4]).unwrap();
    let targets_gpu = targets_cpu.to_device(dev).unwrap();

    let (cpu_logits, cpu_vals, cpu_loss) = {
        let _ng = no_grad();
        let l = cpu_head.forward_logits(&x_cpu).unwrap();
        let v = cpu_head.predict_value(&x_cpu).unwrap();
        let ce = cpu_head.dist().loss(&l, &targets_cpu).unwrap();
        (l.to_vec::<f32>().unwrap(), v.to_vec::<f32>().unwrap(), ce.item::<f32>().unwrap())
    };
    let (gpu_logits, gpu_vals, gpu_loss) = {
        let _ng = no_grad();
        let l = gpu_head.forward_logits(&x_gpu).unwrap();
        let v = gpu_head.predict_value(&x_gpu).unwrap();
        let ce = gpu_head.dist().loss(&l, &targets_gpu).unwrap();
        (
            l.to_device(Device::Cpu).unwrap().to_vec::<f32>().unwrap(),
            v.to_device(Device::Cpu).unwrap().to_vec::<f32>().unwrap(),
            ce.to_device(Device::Cpu).unwrap().item::<f32>().unwrap(),
        )
    };
    for (i, (&g, &c)) in gpu_logits.iter().zip(&cpu_logits).enumerate() {
        assert_close_f32(g, c, 2e-3, 1e-3, &format!("gpu f32 logit[{i}]"));
    }
    for (i, (&g, &c)) in gpu_vals.iter().zip(&cpu_vals).enumerate() {
        assert_close_f32(g, c, 5e-3, 1e-3, &format!("gpu f32 val[{i}]"));
    }
    assert_close_f32(gpu_loss, cpu_loss, 2e-3, 1e-3, "gpu f32 twohot loss");

    // F16 GPU parity (bins_f32 stays F32 and decode_expectation promotes to F32).
    gpu_head.to_dtype(DType::F16).unwrap();
    let x_gpu_f16 = x_gpu.to_dtype(DType::F16).unwrap();
    let gpu_f16_vals = {
        let _ng = no_grad();
        gpu_head.predict_value(&x_gpu_f16).unwrap().to_device(Device::Cpu).unwrap().to_vec::<f32>().unwrap()
    };
    for (i, (&g, &c)) in gpu_f16_vals.iter().zip(&cpu_vals).enumerate() {
        assert_close_f32(g, c, 5e-2, 2e-2, &format!("gpu f16 val[{i}]"));
    }
}

fn step_marked_image(w: u32, h: u32, bg: [u8; 3], step: usize) -> Image {
    let mut img = solid_image(w, h, bg);
    let x0 = (step as u32 * 3).min(w.saturating_sub(3));
    for y in 2..h.saturating_sub(2) {
        for x in x0..(x0 + 3).min(w) {
            let idx = ((y * w + x) * 3) as usize;
            img.data[idx] = 240;
            img.data[idx + 1] = 240;
            img.data[idx + 2] = 240;
        }
    }
    img
}

fn build_synthetic_value_dataset() -> InMemoryWorldDataset {
    let action_space = ActionSpace::Discrete { names: vec!["stay".into(), "go".into()] };
    let mut episodes = Vec::new();
    // 6 high-return episodes (green + step marker -> terminal reward +6.0)
    // 6 low-return episodes (red + step marker -> terminal reward -2.0)
    // Plus 2 truncated episodes (tests Truncated bootstrapping).
    for ep_idx in 0..14 {
        let is_high = ep_idx % 2 == 0;
        let is_truncated = ep_idx >= 12;
        let bg = if is_high { [20, 220, 40] } else { [220, 25, 25] };
        let frames: Vec<Image> = (0..5).map(|t| step_marked_image(16, 16, bg, t)).collect();
        let rewards = if is_high { vec![1.0, 1.0, 2.0, 6.0] } else { vec![-1.0, -1.0, -1.0, -2.0] };
        let last_flag = if is_truncated { DoneFlag::Truncated } else { DoneFlag::Terminated };
        let dones = vec![DoneFlag::Running, DoneFlag::Running, DoneFlag::Running, last_flag];
        episodes.push(InMemoryEpisode {
            id: format!("ep_{ep_idx:02}"),
            frames,
            transitions: EpisodeTransitions {
                actions_discrete: vec![0, 1, 0, 1],
                actions_continuous: Vec::new(),
                rewards: Some(rewards),
                dones: Some(dones),
            },
            meta_json: None,
        });
    }
    InMemoryWorldDataset {
        split: Split::Train,
        action_space,
        fps: 15.0,
        resolution: [16, 16],
        has_rewards: true,
        has_dones: true,
        episodes,
    }
}

#[test]
fn value_head_trainer_converges_and_separates_high_vs_low_return_states() {
    let ds = build_synthetic_value_dataset();
    let model_cfg = WorldValueHeadConfig::new(3)
        .with_channels(vec![8, 16])
        .with_hidden_dim(32)
        .with_groups(4)
        .with_num_bins(51)
        .with_max_symlog(6.0);
    let train_cfg = ValueHeadTrainConfig::new(model_cfg, [16, 16])
        .with_epochs(25)
        .with_batch_size(16)
        .with_td_lambda(0.95, 0.95)
        .with_target_ema_decay(0.98)
        .with_lr(3e-3, ValueHeadLrSchedule::Cosine)
        .with_seed(2026);

    let mut trainer_a = ValueHeadTrainer::new(train_cfg.clone(), &ds, None).unwrap();
    let report_a = trainer_a.train().unwrap();

    assert_eq!(report_a.epoch_losses.len(), 25);
    assert!(report_a.steps_completed > 0);
    let first_loss = report_a.epoch_losses[0];
    let last_loss = *report_a.epoch_losses.last().unwrap();
    assert!(
        last_loss < first_loss * 0.6,
        "expected strong two-hot CE drop: first={first_loss:.4}, last={last_loss:.4}"
    );
    assert!(report_a.final_twohot_ce.is_finite());
    assert!(report_a.final_mse.is_finite() && report_a.final_mse < 4.0, "mse={}", report_a.final_mse);
    assert!(report_a.final_mae.is_finite() && report_a.final_mae < 2.0, "mae={}", report_a.final_mae);

    // Trained head must strongly separate high-return green state from low-return red state.
    let head = trainer_a.into_model();
    let high_img = folo_world::image_to_neg_one_tensor(
        &step_marked_image(16, 16, [20, 220, 40], 0),
        Device::Cpu,
        DType::F32,
    )
    .unwrap();
    let low_img = folo_world::image_to_neg_one_tensor(
        &step_marked_image(16, 16, [220, 25, 25], 0),
        Device::Cpu,
        DType::F32,
    )
    .unwrap();
    let pair = Tensor::cat(&[high_img, low_img], 0).unwrap();
    let preds = {
        let _ng = no_grad();
        head.predict_value(&pair).unwrap().to_vec::<f32>().unwrap()
    };
    assert!(
        preds[0] > 3.0 && preds[1] < -1.0 && preds[0] - preds[1] > 5.0,
        "expected V(high) >> V(low), got V(high)={:.3}, V(low)={:.3}",
        preds[0],
        preds[1]
    );

    // Determinism check: identical seed reproduces identical loss curve & predictions.
    let mut trainer_b = ValueHeadTrainer::new(train_cfg, &ds, None).unwrap();
    let report_b = trainer_b.train().unwrap();
    assert_eq!(report_a.epoch_losses, report_b.epoch_losses);

    // SpatialCodec (WorldVae) latent encoding + Constant LR schedule smoke check.
    let vae_cfg = WorldVaeConfig::new(4, 4).with_base_channels(8).with_groups(4);
    let vae = WorldVae::new(vae_cfg, &mut Rng::seed(17)).unwrap();
    vae.eval();
    let latent_model_cfg = WorldValueHeadConfig::new(4)
        .with_channels(vec![8])
        .with_hidden_dim(16)
        .with_groups(4)
        .with_num_bins(31)
        .with_max_symlog(6.0);
    let latent_cfg = ValueHeadTrainConfig::new(latent_model_cfg, [16, 16])
        .with_epochs(3)
        .with_batch_size(16)
        .with_lr(2e-3, ValueHeadLrSchedule::Constant)
        .with_seed(99);
    let mut latent_trainer = ValueHeadTrainer::new(latent_cfg, &ds, Some(&vae)).unwrap();
    let latent_report = latent_trainer.train().unwrap();
    assert_eq!(latent_report.epoch_losses.len(), 3);
    assert!(latent_report.final_twohot_ce.is_finite());
}

/// Deterministic mock world model where:
/// - Every step gives IDENTICAL immediate reward (`+0.5`) and known `done_prob`:
///   `d_0 = 0.20` on step 0, `d_1 = 0.10` on step 1 (unless `force_final_done == true`, which sets
///   `d_final = 1.0` to test zeroing out terminal value on certain death).
/// - Action `0` drives the state toward `-1.0` (low terminal value).
/// - Action `1` drives the state toward `+1.0` (high terminal value).
///
/// Without `ValueBootstrappedScorer`, Action `0` and Action `1` tie identically on immediate
/// rewards (so deterministic tie-breaking chooses Action `0`). With `ValueBootstrappedScorer`,
/// Action `1` MUST win with exact analytical return:
/// `R_total = sum_{t=0}^{H-1} gamma^t * (S_t * r_t - penalty * S_t * d_t) + gamma^H * S_H * w_v * V(s_H)`.
struct TerminalValueMockWorld {
    cfg: WorldModelConfig,
    step_rewards: Vec<f32>,
    step_done_probs: Vec<f32>,
}

impl TerminalValueMockWorld {
    fn new(step_rewards: Vec<f32>, step_done_probs: Vec<f32>) -> Self {
        let cfg = WorldModelConfig::new(
            WorldScale::TinyTest,
            [8, 8],
            1,
            WorldActionConfig::Discrete { num_actions: 2 },
        )
        .with_reward_done(true);
        Self { cfg, step_rewards, step_done_probs }
    }
}

impl Module for TerminalValueMockWorld {
    fn named_tensors(&self) -> Vec<NamedTensor> {
        Vec::new()
    }
    fn to_device(&mut self, _device: Device) -> NnResult<()> {
        Ok(())
    }
    fn to_dtype(&mut self, _dtype: DType) -> NnResult<()> {
        Ok(())
    }
    fn eval(&self) {}
    fn train(&self) {}
}

impl WorldModel for TerminalValueMockWorld {
    fn config(&self) -> &WorldModelConfig {
        &self.cfg
    }

    fn predict_velocity(
        &self,
        x_t: &Tensor,
        context: &Tensor,
        _t: &Tensor,
        _tau: &Tensor,
        action: &Tensor,
    ) -> Result<VelocityOutput> {
        let (b, c, h, w) = context.dims4()?;
        let ctx_vals = context.to_dtype(DType::F32)?.to_vec::<f32>()?;
        let acts = action.to_vec::<u32>()?;
        let plane = h * w;
        let stride = c * plane;

        let mut target_next = vec![0.0f32; b * stride];
        let mut rew_symlog = Vec::with_capacity(b);
        let mut done_logits = Vec::with_capacity(b * 2);

        for (bi, &act) in acts.iter().enumerate().take(b) {
            let base = bi * stride;
            // Encode step index in channel 0 (`step * 0.1`), accumulated action score in channels 1 & 2.
            let step_idx = (ctx_vals[base] * 10.0).round().max(0.0) as usize;
            let prev_score = ctx_vals[base + plane];
            let delta = if act == 1 { 0.4f32 } else { -0.4f32 };
            let next_score = (prev_score + delta).clamp(-1.0, 1.0);
            let next_step_enc = ((step_idx + 1).min(9) as f32) * 0.1;

            for px in 0..plane {
                target_next[base + px] = next_step_enc;
                target_next[base + plane + px] = next_score;
                target_next[base + 2 * plane + px] = next_score;
            }

            let r = self.step_rewards[step_idx.min(self.step_rewards.len() - 1)];
            let d = self.step_done_probs[step_idx.min(self.step_done_probs.len() - 1)];
            rew_symlog.push(symlog_f32(r));
            let logit = if d <= 1e-6 {
                -30.0f32
            } else if d >= 1.0 - 1e-6 {
                30.0f32
            } else {
                (d / (1.0 - d)).ln()
            };
            done_logits.push(0.0f32);
            done_logits.push(logit);
        }

        let target_t = Tensor::from_vec(target_next, [b, c, h, w])?;
        let velocity = target_t.sub(x_t)?;
        Ok(VelocityOutput {
            velocity,
            reward: Some(Tensor::from_vec(rew_symlog, [b, 1])?),
            done_logits: Some(Tensor::from_vec(done_logits, [b, 2])?),
            memory_out: None,
        })
    }
}

/// Train a tiny deterministic `WorldValueHead` that scores `+score` states high (> +4.0) and
/// `-score` states low (< -4.0) on the 8×8 mock latent format.
fn build_trained_mock_value_head() -> WorldValueHead {
    let make_frame = |step_enc: f32, score: f32| -> Vec<f32> {
        let mut f = vec![0.0f32; 3 * 64];
        f[..64].fill(step_enc);
        f[64..128].fill(score);
        f[128..192].fill(score);
        f
    };
    let mut episodes = Vec::new();
    for score in [-0.8f32, -0.4, 0.0, 0.4, 0.8] {
        let mut frames = Vec::with_capacity(2 * 3 * 64);
        frames.extend(make_frame(0.2, score));
        frames.extend(make_frame(0.3, score));
        episodes.push(folo_world::ValueEpisode {
            num_frames: 2,
            frame_shape: [3, 8, 8],
            frames,
            rewards: vec![score * 10.0],
            dones: vec![DoneFlag::Terminated],
        });
    }
    let model_cfg = WorldValueHeadConfig::new(3)
        .with_channels(vec![8])
        .with_hidden_dim(16)
        .with_groups(4)
        .with_num_bins(41)
        .with_max_symlog(6.0);
    let train_cfg = ValueHeadTrainConfig::new(model_cfg, [8, 8])
        .with_epochs(40)
        .with_batch_size(5)
        .with_td_lambda(0.95, 1.0)
        .with_lr(1e-2, ValueHeadLrSchedule::Cosine)
        .with_seed(123);
    let mut trainer = ValueHeadTrainer::from_episodes(train_cfg, episodes).unwrap();
    let _ = trainer.train().unwrap();
    trainer.into_model()
}

#[test]
fn value_bootstrapped_scorer_flips_all_four_planners_with_exact_survival_discount_math() {
    let value_head = build_trained_mock_value_head();
    let space = ActionSpace::Discrete { names: vec!["low".into(), "high".into()] };
    let sample_cfg = SampleConfig {
        solver: OdeSolver::Euler,
        num_steps: 1,
        cfg_scale: 1.0,
        context_noise_level: 0.0,
        clamp_output: false,
        deterministic_init: true,
        ..SampleConfig::default()
    };
    // Initial frame: step_idx = 0, score = 0.0 (encoded via solid_image(128,128,128) -> ~0.004 in [-1, 1]).
    let init_frame = solid_image(8, 8, [128, 128, 128]);
    let step_rewards = vec![0.5f32, 0.5f32];
    let step_dones = vec![0.20f32, 0.10f32];
    let gamma = 0.9f32;
    let penalty = 0.25f32;
    let value_weight = 1.5f32;

    // 1. Baseline without ValueBootstrappedScorer: all action sequences tie, lexicographic picks Action(0).
    let base_cfg = PlannerConfig::exhaustive(2)
        .with_discount(gamma)
        .with_terminal_penalty(penalty)
        .with_survival_weighting(true)
        .with_seed(7);
    let mut base_planner = WorldPlanner::new(
        TerminalValueMockWorld::new(step_rewards.clone(), step_dones.clone()),
        sample_cfg,
        space.clone(),
        base_cfg.clone(),
    )
    .unwrap();
    let base_res = base_planner.plan_from_context_frames(std::slice::from_ref(&init_frame)).unwrap();
    assert_eq!(base_res.best_action, Action::Discrete(0));

    // Compute exact V(s_H) for the [1, 1] terminal state (`step_enc = 0.2`, `score = 0.8`).
    let mut term_high_buf = vec![0.0f32; 3 * 64];
    term_high_buf[..64].fill(0.2);
    // Initial score from pixel 128 is (128 * 2 / 255 - 1) = 0.00392157; after two +0.4 steps = 0.80392157.
    let init_score = 128.0f32 * (2.0 / 255.0) - 1.0;
    let final_high_score = (init_score + 0.8).clamp(-1.0, 1.0);
    term_high_buf[64..128].fill(final_high_score);
    term_high_buf[128..192].fill(final_high_score);
    let term_high = Tensor::from_vec(term_high_buf, [1, 3, 8, 8]).unwrap();
    let v_high = {
        let _ng = no_grad();
        value_head.predict_value(&term_high).unwrap().to_vec::<f32>().unwrap()[0]
    };
    assert!(v_high > 4.0, "expected high terminal value > 4.0, got {v_high}");

    // Exact analytical survival-discounted bootstrapped return for H = 2:
    // S_0 = 1.0, S_1 = 1 - 0.20 = 0.80, S_2 = 0.80 * (1 - 0.10) = 0.72.
    // R = gamma^0 * (S_0 * r_0 - pen * S_0 * d_0)
    //   + gamma^1 * (S_1 * r_1 - pen * S_1 * d_1)
    //   + gamma^2 * S_2 * value_weight * V(s_2)
    let g = f64::from(gamma);
    let p = f64::from(penalty);
    let s0 = 1.0f64;
    let s1 = 1.0 - 0.20;
    let s2 = s1 * (1.0 - 0.10);
    let expected_total = s0 * 0.5 - p * s0 * 0.20
        + g * (s1 * 0.5 - p * s1 * 0.10)
        + g * g * s2 * f64::from(value_weight) * f64::from(v_high);

    // 2. Test ALL FOUR planners: Exhaustive, BeamSearch, Cem, Mppi!
    let configs = vec![
        ("Exhaustive", base_cfg),
        (
            "BeamSearch",
            PlannerConfig::beam_search(2, 4)
                .with_discount(gamma)
                .with_terminal_penalty(penalty)
                .with_survival_weighting(true)
                .with_seed(7),
        ),
        (
            "Cem",
            PlannerConfig::cem(2, 16, 4, 3)
                .with_discount(gamma)
                .with_terminal_penalty(penalty)
                .with_survival_weighting(true)
                .with_seed(7),
        ),
        (
            "Mppi",
            PlannerConfig::mppi(2, 16, 0.25)
                .with_iterations(2)
                .with_discount(gamma)
                .with_terminal_penalty(penalty)
                .with_survival_weighting(true)
                .with_seed(7),
        ),
    ];

    for (name, cfg) in configs {
        let mut planner = WorldPlanner::new(
            TerminalValueMockWorld::new(step_rewards.clone(), step_dones.clone()),
            sample_cfg,
            space.clone(),
            cfg.clone(),
        )
        .unwrap();
        let mut scorer = ValueBootstrappedScorer::from_planner_config(&value_head, &cfg)
            .unwrap()
            .with_value_weight(value_weight)
            .unwrap();
        let res = planner
            .plan_from_context_frames_with_scorer(std::slice::from_ref(&init_frame), &[], &mut scorer)
            .unwrap();
        assert_eq!(res.best_action, Action::Discrete(1), "{name} must flip to high-value action 1");
        assert_eq!(
            res.action_sequence,
            vec![Action::Discrete(1), Action::Discrete(1)],
            "{name} must select [1, 1]"
        );
        assert_close_f32(
            res.expected_return,
            expected_total as f32,
            2e-3,
            1e-4,
            &format!("{name} exact gamma^H * S_H * V(s_H) return"),
        );
        assert_close_f32(res.survival_prob, s2 as f32, 1e-4, 0.0, &format!("{name} survival_prob"));
    }

    // 3. Test action_repeat = 2 (horizon = 1, terminal_horizon_steps = 2) + inner scorer wrapping +
    //    certain terminal death on final step (`done_prob = 1.0` zeros out V(s_H)!).
    let rep_cfg = PlannerConfig::exhaustive(1)
        .with_action_repeat(2)
        .with_discount(gamma)
        .with_terminal_penalty(0.0)
        .with_survival_weighting(true)
        .with_seed(7);
    let mut rep_planner = WorldPlanner::new(
        TerminalValueMockWorld::new(vec![0.0, 0.0], vec![0.0, 0.0]),
        sample_cfg,
        space,
        rep_cfg.clone(),
    )
    .unwrap();
    let mut dead_scorer = ValueBootstrappedScorer::from_planner_config(&value_head, &rep_cfg)
        .unwrap()
        .with_inner(|ctx: &BranchScoreContext<'_>| {
            // Step 0: r=1.0, done=0.0; Step 1 (final): r=2.0, done=1.0 (certain death => cont=0 => V(s_H) ignored!)
            let r = if ctx.rollout_step == 0 { 1.0 } else { 2.0 };
            let d = if ctx.rollout_step == 0 { 0.0 } else { 1.0 };
            Ok((vec![r; ctx.active_branches], vec![d; ctx.active_branches]))
        });
    let dead_res = rep_planner
        .plan_from_context_frames_with_scorer(std::slice::from_ref(&init_frame), &[], &mut dead_scorer)
        .unwrap();
    // Exact return = 1.0 + 0.9 * 2.0 + 0.0 (V(s_2) multiplied by 1 - 1.0 == 0.0)!
    assert_close_f32(dead_res.expected_return, 1.0 + 0.9 * 2.0, 1e-5, 0.0, "terminal death zeroes bootstrap");
    assert_close_f32(dead_res.survival_prob, 0.0, 1e-6, 0.0, "terminal death survival_prob");
}
