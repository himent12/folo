//! Tests for SOTA [`WorldVae`] upgrades:
//! - Differentiable patch SSIM and 2nd-order Laplacian sharpness losses + finite-difference gradient checks
//! - [`VaeUpsample::PixelShuffle`] architecture, `.folo` IO, header validation, and GPU `ForwardPlans::run_many`
//! - [`WorldVaeTrainer`] KL linear warmup, EMA, AMP, determinism, and reconstruction quality

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad};
use folo_data::world::Action;
use folo_nn::Module;
use folo_test_support::TestDir;
use folo_world::vae::VaeUpsample;
use folo_world::{
    FlowWorldModel, LatentFlowWorldModel, OdeSolver, RolloutEngine, SampleConfig, SpatialCodec, VaeLoss,
    VaeLossConfig, WorldActionConfig, WorldModel, WorldModelConfig, WorldScale, WorldVae, WorldVaeConfig,
    WorldVaeMeta, WorldVaeTrainConfig, WorldVaeTrainer, export_world_vae_f16, inspect_world_vae_meta,
    load_world_vae, load_world_vae_from_bytes, save_world_vae, write_world_vae_to_bytes,
};

use crate::{assert_close, bits, f32s, gpu, state_bits, synth_arena_dataset};

fn finite_diff_check_recon(cfg: &VaeLossConfig, shape: [usize; 4], seed: u64, label: &str) {
    let mut rng = Rng::seed(seed);
    let recon_vals: Vec<f32> = f32s(&Tensor::randn(shape, 0.5, 0.15, &mut rng).clamp(0.05, 0.95).unwrap());
    let target = Tensor::randn(shape, 0.5, 0.15, &mut rng).clamp(0.05, 0.95).unwrap();
    let mu = Tensor::zeros([shape[0], 2, 2, 2]);
    let logvar = Tensor::zeros([shape[0], 2, 2, 2]);

    let recon = Tensor::from_vec(recon_vals.clone(), shape).unwrap().requires_grad_();
    let loss = VaeLoss::compute(cfg, &recon, &target, &mu, &logvar).unwrap();
    let grads = loss.total.backward().unwrap();
    let analytic = f32s(grads.get(&recon).expect("analytic recon grad"));

    let eps = 1e-3f32;
    let mut max_err = 0.0f32;
    let mut max_abs_grad = 0.0f32;
    for i in 0..recon_vals.len() {
        let mut plus = recon_vals.clone();
        plus[i] += eps;
        let mut minus = recon_vals.clone();
        minus[i] -= eps;
        let lp = VaeLoss::compute(cfg, &Tensor::from_vec(plus, shape).unwrap(), &target, &mu, &logvar)
            .unwrap()
            .total_value;
        let lm = VaeLoss::compute(cfg, &Tensor::from_vec(minus, shape).unwrap(), &target, &mu, &logvar)
            .unwrap()
            .total_value;
        let num = (lp - lm) / (2.0 * eps);
        let ana = analytic[i];
        max_abs_grad = max_abs_grad.max(ana.abs());
        let err = (ana - num).abs();
        max_err = max_err.max(err);
        let tol = 2e-3 + 2e-2 * num.abs().max(ana.abs());
        assert!(err <= tol, "{label}[{i}]: analytic={ana:.6}, numeric={num:.6}, err={err:.6} > tol={tol:.6}");
    }
    assert!(max_abs_grad > 1e-5, "{label}: expected non-zero gradients, got max={max_abs_grad}");
    assert!(max_err.is_finite());
}

#[test]
fn vae_loss_ssim_laplacian_values_serde_and_finite_diff_gradients() {
    // 1. Default sets SOTA weights; legacy JSON omitting them defaults to 0.0.
    let def = VaeLossConfig::default();
    assert_eq!(def.ssim_weight, 0.25);
    assert_eq!(def.laplacian_weight, 0.25);
    def.validate().unwrap();

    let legacy_json =
        r#"{"l1_weight":1.0,"mse_weight":1.0,"grad_weight":0.5,"kl_weight":1e-5,"charbonnier_eps":1e-3}"#;
    let legacy: VaeLossConfig = serde_json::from_str(legacy_json).unwrap();
    assert_eq!(legacy.ssim_weight, 0.0);
    assert_eq!(legacy.laplacian_weight, 0.0);
    assert_eq!(legacy.grad_weight, 0.5);

    let full_json = serde_json::to_string(&def).unwrap();
    let rt: VaeLossConfig = serde_json::from_str(&full_json).unwrap();
    assert_eq!(rt, def);

    // Validation catches invalid ssim/laplacian weights and accepts single-term configs.
    assert!(VaeLossConfig { ssim_weight: -0.1, ..def.clone() }.validate().is_err());
    assert!(VaeLossConfig { laplacian_weight: f32::NAN, ..def.clone() }.validate().is_err());
    assert!(VaeLossConfig { ssim_weight: f32::INFINITY, ..def.clone() }.validate().is_err());
    let zero_cfg = VaeLossConfig {
        l1_weight: 0.0,
        mse_weight: 0.0,
        grad_weight: 0.0,
        ssim_weight: 0.0,
        laplacian_weight: 0.0,
        kl_weight: 0.0,
        charbonnier_eps: 1e-3,
    };
    assert!(zero_cfg.validate().is_err());
    let ssim_only = VaeLossConfig { ssim_weight: 1.0, ..zero_cfg.clone() };
    let lap_only = VaeLossConfig { laplacian_weight: 1.0, ..zero_cfg.clone() };
    ssim_only.validate().unwrap();
    lap_only.validate().unwrap();

    // 2. Identical textured tensors give exact 0 SSIM & Laplacian loss; perturbed tensors > 0.
    let mut rng = Rng::seed(1001);
    let img = Tensor::randn([2, 3, 8, 8], 0.5, 0.2, &mut rng).clamp(0.0, 1.0).unwrap();
    let mu = Tensor::zeros([2, 4, 2, 2]);
    let logvar = Tensor::zeros([2, 4, 2, 2]);

    let identical = VaeLoss::compute(&def, &img, &img, &mu, &logvar).unwrap();
    assert_eq!(identical.l1, 0.0);
    assert_eq!(identical.mse, 0.0);
    assert_eq!(identical.grad, 0.0);
    assert!(identical.ssim_loss.abs() <= 1e-6, "identical ssim_loss={}", identical.ssim_loss);
    assert_eq!(identical.laplacian, 0.0);
    assert!(identical.total_value.abs() <= 1e-6);

    // Constant identical tensor (non-dyadic 0.3) also stays numerically near 0 and non-negative.
    let const_img = Tensor::full([1, 3, 8, 8], 0.3);
    let const_loss = VaeLoss::compute(&ssim_only, &const_img, &const_img, &mu, &logvar).unwrap();
    assert!(
        const_loss.ssim_loss >= 0.0 && const_loss.ssim_loss < 1e-4,
        "constant identical ssim_loss={}",
        const_loss.ssim_loss
    );

    let perturbed =
        img.add(&Tensor::randn([2, 3, 8, 8], 0.0, 0.15, &mut rng)).unwrap().clamp(0.0, 1.0).unwrap();
    let ploss = VaeLoss::compute(&def, &perturbed, &img, &mu, &logvar).unwrap();
    assert!(ploss.ssim_loss > 0.01 && ploss.ssim_loss < 2.0, "perturbed ssim_loss={}", ploss.ssim_loss);
    assert!(ploss.laplacian > 0.01, "perturbed laplacian={}", ploss.laplacian);
    let expected_total = def.l1_weight * ploss.l1
        + def.mse_weight * ploss.mse
        + def.grad_weight * ploss.grad
        + def.ssim_weight * ploss.ssim_loss
        + def.laplacian_weight * ploss.laplacian
        + def.kl_weight * ploss.kl;
    assert!(
        (ploss.total_value - expected_total).abs() < 1e-5,
        "total_value={} != weighted sum {}",
        ploss.total_value,
        expected_total
    );

    // Anti-correlated images produce bounded finite SSIM loss in (0.5, 2.0].
    let inverted = img.mul_scalar(-1.0).unwrap().add_scalar(1.0).unwrap();
    let inv_loss = VaeLoss::compute(&ssim_only, &inverted, &img, &mu, &logvar).unwrap();
    assert!(
        inv_loss.ssim_loss.is_finite() && inv_loss.ssim_loss > 0.5 && inv_loss.ssim_loss <= 2.0,
        "inverted ssim_loss={}",
        inv_loss.ssim_loss
    );

    // Legacy config skips SSIM and Laplacian completely.
    let leg_loss = VaeLoss::compute(&legacy, &perturbed, &img, &mu, &logvar).unwrap();
    assert_eq!(leg_loss.ssim_loss, 0.0);
    assert_eq!(leg_loss.laplacian, 0.0);

    // Small 2x2 frames skip SSIM/Laplacian gracefully (while L1/MSE still work).
    let tiny = Tensor::randn([1, 3, 2, 2], 0.5, 0.1, &mut rng).clamp(0.0, 1.0).unwrap();
    let tiny2 = Tensor::randn([1, 3, 2, 2], 0.5, 0.1, &mut rng).clamp(0.0, 1.0).unwrap();
    let tiny_loss = VaeLoss::compute(&def, &tiny, &tiny2, &mu, &logvar).unwrap();
    assert_eq!(tiny_loss.ssim_loss, 0.0);
    assert_eq!(tiny_loss.laplacian, 0.0);

    // 3. Central finite-difference gradient verification for SSIM (5x5 and 3x3 windows), Laplacian, and composite.
    finite_diff_check_recon(&ssim_only, [1, 3, 6, 6], 401, "ssim_5x5");
    finite_diff_check_recon(&ssim_only, [1, 3, 4, 4], 402, "ssim_3x3");
    finite_diff_check_recon(&lap_only, [1, 3, 5, 5], 403, "laplacian");
    finite_diff_check_recon(&def, [1, 3, 6, 6], 404, "composite_sota");
}

#[test]
fn vae_pixel_shuffle_shapes_serde_compat_io_and_autograd() {
    let dir = TestDir::new("world-vae-pixelshuffle");
    let mut rng = Rng::seed(2028);

    // 1. Default Nearest omits `upsample` in JSON for 100% v1 `.folo` byte compatibility.
    let nearest_cfg = WorldVaeConfig::new(8, 8).with_base_channels(8).with_groups(4);
    assert_eq!(nearest_cfg.upsample, VaeUpsample::Nearest);
    let nearest_json = serde_json::to_string(&nearest_cfg).unwrap();
    assert!(!nearest_json.contains("upsample"), "default Nearest must omit upsample: {nearest_json}");
    let nearest_back: WorldVaeConfig = serde_json::from_str(&nearest_json).unwrap();
    assert_eq!(nearest_back, nearest_cfg);

    let ps_cfg = nearest_cfg.clone().with_upsample(VaeUpsample::PixelShuffle);
    assert!(!ps_cfg.same_architecture(&nearest_cfg));
    let ps_json = serde_json::to_string(&ps_cfg).unwrap();
    assert!(ps_json.contains("\"upsample\":\"pixel_shuffle\""), "unexpected json: {ps_json}");
    let ps_back: WorldVaeConfig = serde_json::from_str(&ps_json).unwrap();
    assert_eq!(ps_back, ps_cfg);

    // 2. Forward shapes, autograd flow through up_conv + res, and IO round-trip for downsample=4 and 8.
    for (ds, c_z) in [(4usize, 4usize), (8, 8)] {
        let cfg = WorldVaeConfig::new(c_z, ds)
            .with_base_channels(8)
            .with_groups(4)
            .with_latent_scale(0.5)
            .with_upsample(VaeUpsample::PixelShuffle);
        let vae = WorldVae::new(cfg.clone(), &mut rng).unwrap();
        let meta = WorldVaeMeta::from_model(&vae).unwrap();

        let param_names: Vec<String> = vae.named_parameters().into_iter().map(|(n, _)| n).collect();
        assert!(
            param_names.iter().any(|n| n == "dec.up.0.up_conv.weight"),
            "PixelShuffle decoder must expose up_conv parameters: {param_names:?}"
        );
        assert!(
            !param_names.iter().any(|n| n.starts_with("dec.up.") && n.ends_with(".res.skip.weight")),
            "PixelShuffle decoder res blocks keep out_ch == out_ch (no skip conv)"
        );

        let rgb = Tensor::randn([2, 3, 32, 32], 0.5, 0.2, &mut rng).clamp(0.0, 1.0).unwrap();
        let (mu, logvar) = vae.encode_dist(&rgb).unwrap();
        assert_eq!(mu.dims(), &[2, c_z, 32 / ds, 32 / ds]);
        let z = vae.reparameterize(&mu, &logvar, &mut rng).unwrap();
        let recon = vae.decode_unscaled(&z).unwrap();
        assert_eq!(recon.dims(), &[2, 3, 32, 32]);
        for &v in &f32s(&recon) {
            assert!((0.0..=1.0).contains(&v), "PixelShuffle decoded pixel out of [0, 1]: {v}");
        }

        let loss = VaeLoss::compute(&VaeLossConfig::default(), &recon, &rgb, &mu, &logvar).unwrap();
        let grads = loss.total.backward().unwrap();
        for (name, p) in vae.named_parameters() {
            let g = grads.get(&p).unwrap_or_else(|| panic!("missing grad for `{name}`"));
            let vals = f32s(g);
            assert!(vals.iter().all(|v| v.is_finite()), "non-finite grad in `{name}`");
            let max_abs = vals.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
            assert!(max_abs > 0.0, "zero grad in `{name}`");
        }

        // Bytes round-trip (`wasm32`-clean), disk round-trip, and F16 export round-trip.
        let raw_bytes =
            write_world_vae_to_bytes(&vae, &meta, Some(serde_json::json!({"psnr": 35.0}))).unwrap();
        let (from_bytes, from_bytes_meta) = load_world_vae_from_bytes(raw_bytes).unwrap();
        assert_eq!(from_bytes_meta, meta);
        assert_eq!(state_bits(&from_bytes), state_bits(&vae));

        let disk_path = dir.join(format!("vae-ps-d{ds}.folo"));
        save_world_vae(&disk_path, &vae, &meta, None).unwrap();
        assert_eq!(inspect_world_vae_meta(&disk_path).unwrap(), meta);
        let (from_disk, _) = load_world_vae(&disk_path).unwrap();
        assert_eq!(state_bits(&from_disk), state_bits(&vae));

        let f16_path = dir.join(format!("vae-ps-d{ds}-f16.folo"));
        export_world_vae_f16(&f16_path, &vae, &meta, None).unwrap();
        let (from_f16, f16_meta) = load_world_vae(&f16_path).unwrap();
        assert_eq!(f16_meta, meta);

        let _g = no_grad();
        let y_src = vae.decode(&vae.encode(&rgb).unwrap()).unwrap();
        let y_disk = from_disk.decode(&from_disk.encode(&rgb).unwrap()).unwrap();
        let y_f16 = from_f16.decode(&from_f16.encode(&rgb).unwrap()).unwrap();
        assert_eq!(bits(&y_disk), bits(&y_src));
        assert_close(&y_f16, &y_src, 1.5e-2, 1.5e-2, "PixelShuffle F16 parity");
    }

    // 3. Mismatched meta upsample mode is rejected on write.
    let ps_vae = WorldVae::new(ps_cfg, &mut rng).unwrap();
    let wrong_meta = WorldVaeMeta::new(nearest_cfg).unwrap();
    assert!(write_world_vae_to_bytes(&ps_vae, &wrong_meta, None).is_err());
}

#[test]
fn vae_trainer_kl_warmup_builders_determinism_and_sota_convergence() {
    // 1. Config defaults, builders, serde backward compat, and KL linear warmup math.
    let def = WorldVaeTrainConfig::default();
    assert_eq!(def.kl_warmup_epochs, 2);
    assert!(def.use_ema);
    assert!(!def.amp);

    let built = def.clone().with_amp(true).with_ema(false).with_kl_warmup_epochs(4);
    assert!(built.amp);
    assert!(!built.use_ema);
    assert_eq!(built.kl_warmup_epochs, 4);

    let legacy: WorldVaeTrainConfig = serde_json::from_str("{}").unwrap();
    assert_eq!(legacy.kl_warmup_epochs, 2);

    // Linear KL schedule: epochs=10, kl_warmup_epochs=4 -> 0.25, 0.5, 0.75, 1.0, 1.0.
    let mut sched_cfg = WorldVaeTrainConfig { epochs: 10, kl_warmup_epochs: 4, ..def.clone() };
    sched_cfg.loss.kl_weight = 1e-4;
    assert!((sched_cfg.effective_kl_weight(0) - 0.25e-4).abs() < 1e-9);
    assert!((sched_cfg.effective_kl_weight(1) - 0.50e-4).abs() < 1e-9);
    assert!((sched_cfg.effective_kl_weight(2) - 0.75e-4).abs() < 1e-9);
    assert!((sched_cfg.effective_kl_weight(3) - 1.00e-4).abs() < 1e-9);
    assert!((sched_cfg.effective_kl_weight(9) - 1.00e-4).abs() < 1e-9);

    // Clamped to epochs when kl_warmup_epochs > epochs.
    let mut clamped_cfg = WorldVaeTrainConfig { epochs: 2, kl_warmup_epochs: 10, ..sched_cfg.clone() };
    clamped_cfg.loss.kl_weight = 1e-4;
    assert!((clamped_cfg.effective_kl_weight(0) - 0.5e-4).abs() < 1e-9);
    assert!((clamped_cfg.effective_kl_weight(1) - 1.0e-4).abs() < 1e-9);

    // Disabled when kl_warmup_epochs == 0.
    let disabled_cfg = WorldVaeTrainConfig { kl_warmup_epochs: 0, ..sched_cfg };
    assert_eq!(disabled_cfg.effective_kl_weight(0), 1e-4);

    // 2. Deterministic CPU training with PixelShuffle + SOTA losses (SSIM + Laplacian) + EMA + KL warmup.
    let train_ds = synth_arena_dataset(3, 5, [32, 32], 701);
    let val_ds = synth_arena_dataset(1, 3, [32, 32], 702);
    let sota_cfg = WorldVaeTrainConfig {
        vae: WorldVaeConfig::new(4, 4)
            .with_base_channels(8)
            .with_groups(4)
            .with_upsample(VaeUpsample::PixelShuffle),
        loss: VaeLossConfig::default(),
        image_size: [32, 32],
        epochs: 6,
        batch_size: 6,
        lr0: 5e-3,
        lrf: 0.1,
        weight_decay: 0.0,
        warmup_iters: 2,
        kl_warmup_epochs: 3,
        use_ema: true,
        amp: false,
        seed: 77,
        device: Device::Cpu,
        eval_every: 3,
        eval_max_batches: 4,
        ..WorldVaeTrainConfig::default()
    };

    let mut tr_a = WorldVaeTrainer::new(sota_cfg.clone(), train_ds.clone(), Some(val_ds.clone())).unwrap();
    let sum_a = tr_a.train().unwrap();
    let best_a = tr_a.into_best_model();

    let mut tr_b = WorldVaeTrainer::new(sota_cfg, train_ds, Some(val_ds)).unwrap();
    let sum_b = tr_b.train().unwrap();
    let best_b = tr_b.into_best_model();

    // Bit-exact CPU determinism across runs.
    assert_eq!(sum_a.final_train_loss.to_bits(), sum_b.final_train_loss.to_bits());
    assert_eq!(sum_a.latent_scale.to_bits(), sum_b.latent_scale.to_bits());
    assert_eq!(state_bits(&best_a), state_bits(&best_b));
    assert_eq!(best_a.config().upsample, VaeUpsample::PixelShuffle);
    assert_eq!(best_a.config().latent_scale.to_bits(), sum_a.latent_scale.to_bits());

    // Strong convergence on sharp synthetic frames.
    assert!(
        sum_a.final_train_loss < sum_a.initial_train_loss * 0.75,
        "expected SOTA PixelShuffle loss drop: {:.4} -> {:.4}",
        sum_a.initial_train_loss,
        sum_a.final_train_loss
    );
    assert!(
        sum_a.final_train_psnr > sum_a.initial_train_psnr + 2.5,
        "expected SOTA PixelShuffle PSNR gain: {:.2} -> {:.2} dB",
        sum_a.initial_train_psnr,
        sum_a.final_train_psnr
    );
    // 3. Verify KL warmup actively anneals epoch-1 KL loss during training and EMA shadow tracks live weights.
    let tiny_ds = synth_arena_dataset(1, 2, [32, 32], 703);
    let mut kl_base = WorldVaeTrainConfig {
        vae: WorldVaeConfig::new(4, 4)
            .with_base_channels(8)
            .with_groups(4)
            .with_upsample(VaeUpsample::PixelShuffle),
        image_size: [32, 32],
        epochs: 2,
        batch_size: 3,
        lr0: 2e-3,
        kl_warmup_epochs: 0,
        use_ema: true,
        amp: true,
        calibrate_latent_scale: false,
        seed: 78,
        device: Device::Cpu,
        eval_every: 0,
        ..WorldVaeTrainConfig::default()
    };
    kl_base.loss.kl_weight = 0.2;
    let mut tr_no_warmup = WorldVaeTrainer::new(kl_base.clone(), tiny_ds.clone(), None).unwrap();
    let sum_no_warmup = tr_no_warmup.train().unwrap();
    assert_ne!(
        state_bits(tr_no_warmup.model()),
        state_bits(tr_no_warmup.ema_model().expect("EMA enabled")),
        "PC-PEMA shadow weights should differ from live weights after optimizer steps"
    );

    let mut tr_warmup = WorldVaeTrainer::new(kl_base.with_kl_warmup_epochs(2), tiny_ds, None).unwrap();
    let sum_warmup = tr_warmup.train().unwrap();
    assert!(
        sum_warmup.initial_train_loss < sum_no_warmup.initial_train_loss,
        "KL warmup (0.5x on epoch 1) should reduce epoch-1 total loss: warmup={} vs full={}",
        sum_warmup.initial_train_loss,
        sum_no_warmup.initial_train_loss
    );
}

#[test]
fn gpu_pixel_shuffle_vae_parity_amp_and_forward_plans() {
    let Some(dev) = gpu() else { return };
    let mut rng = Rng::seed(3031);

    // 1. PixelShuffle WorldVae + full SOTA VaeLoss (SSIM + Laplacian) forward & backward GPU-vs-CPU parity.
    let vcfg = WorldVaeConfig::new(8, 8)
        .with_base_channels(8)
        .with_groups(4)
        .with_upsample(VaeUpsample::PixelShuffle);
    let cpu_vae = WorldVae::new(vcfg.clone(), &mut Rng::seed(61)).unwrap();
    let mut gpu_vae = WorldVae::new(vcfg, &mut Rng::seed(61)).unwrap();
    gpu_vae.to_device(dev).unwrap();

    let rgb_cpu = Tensor::randn([2, 3, 64, 64], 0.5, 0.15, &mut rng).clamp(0.0, 1.0).unwrap();
    let rgb_gpu = rgb_cpu.to_device(dev).unwrap();

    let (mu_c, lv_c) = cpu_vae.encode_dist(&rgb_cpu).unwrap();
    let (mu_g, lv_g) = gpu_vae.encode_dist(&rgb_gpu).unwrap();
    let rec_c = cpu_vae.decode_unscaled(&mu_c).unwrap();
    let rec_g = gpu_vae.decode_unscaled(&mu_g).unwrap();
    assert_close(&rec_g, &rec_c, 3e-3, 3e-3, "gpu pixel_shuffle decode");

    let lcfg = VaeLossConfig::default();
    let lc = VaeLoss::compute(&lcfg, &rec_c, &rgb_cpu, &mu_c, &lv_c).unwrap();
    let lg = VaeLoss::compute(&lcfg, &rec_g, &rgb_gpu, &mu_g, &lv_g).unwrap();
    assert!(
        (lg.ssim_loss - lc.ssim_loss).abs() < 3e-3,
        "ssim parity: gpu={} cpu={}",
        lg.ssim_loss,
        lc.ssim_loss
    );
    assert!(
        (lg.laplacian - lc.laplacian).abs() < 3e-3,
        "lap parity: gpu={} cpu={}",
        lg.laplacian,
        lc.laplacian
    );
    assert!(
        (lg.total_value - lc.total_value).abs() < 5e-3,
        "total parity: gpu={} cpu={}",
        lg.total_value,
        lc.total_value
    );

    let gc = lc.total.backward().unwrap();
    let gg = lg.total.backward().unwrap();
    for ((name, pc), (_, pg)) in cpu_vae.named_parameters().into_iter().zip(gpu_vae.named_parameters()) {
        assert_close(
            gg.get(&pg).unwrap(),
            gc.get(&pc).unwrap(),
            1.5e-2,
            1.5e-2,
            &format!("gpu pixel_shuffle grad {name}"),
        );
    }

    // 2. PixelShuffle WorldVae inside LatentFlowWorldModel + RolloutEngine ForwardPlans::run_many (F32 & F16).
    let f16_ok = folo_gpu::context_for(dev).is_some_and(|c| c.caps().shader_f16);
    let dtypes: &[DType] = if f16_ok { &[DType::F32, DType::F16] } else { &[DType::F32] };
    for &dt in dtypes {
        let vae_ps = WorldVae::new(
            WorldVaeConfig::new(8, 8)
                .with_base_channels(8)
                .with_groups(4)
                .with_upsample(VaeUpsample::PixelShuffle),
            &mut Rng::seed(71),
        )
        .unwrap();
        let flow = FlowWorldModel::new(
            WorldModelConfig::new(
                WorldScale::TinyTest,
                [64, 64],
                2,
                WorldActionConfig::Discrete { num_actions: 5 },
            )
            .with_latent_channels(8),
            &mut Rng::seed(72),
        )
        .unwrap();
        let mut planned = LatentFlowWorldModel::new(flow, vae_ps).unwrap();
        let mut eager = LatentFlowWorldModel::new(
            FlowWorldModel::new(planned.config().clone(), &mut Rng::seed(72)).unwrap(),
            planned.vae().clone_weights().unwrap(),
        )
        .unwrap();
        if dt != DType::F32 {
            planned.to_dtype(dt).unwrap();
            eager.to_dtype(dt).unwrap();
        }
        planned.to_device(dev).unwrap();
        eager.to_device(dev).unwrap();
        planned.eval();
        eager.eval();

        let scfg = SampleConfig::new(OdeSolver::Euler, 1);
        let mut eng_p = RolloutEngine::new(planned, scfg, 777).unwrap();
        let mut eng_e = RolloutEngine::new(eager, scfg, 777).unwrap();
        eng_e.set_plans_enabled(false);

        let init_ctx = Tensor::randn([1, 16, 8, 8], 0.0, 0.5, &mut rng);
        eng_p.reset_tensor(init_ctx.clone(), Some(777)).unwrap();
        eng_e.reset_tensor(init_ctx, Some(777)).unwrap();

        let tol = if dt == DType::F16 { 1.5e-2 } else { 1e-4 };
        for i in 0..4 {
            let act = Action::Discrete((i % 5) as u32);
            let op = eng_p.step(&act).unwrap();
            let oe = eng_e.step(&act).unwrap();
            assert_eq!(op.frame.dims(), &[1, 3, 64, 64]);
            assert_close(&op.frame, &oe.frame, tol, tol, "PixelShuffle planned vs eager");
        }
        assert!(
            eng_p.plan_replays() >= 2,
            "expected ForwardPlans replays >= 2 for PixelShuffle ({dt}; replays={}, refusal={:?})",
            eng_p.plan_replays(),
            eng_p.plan_refusal()
        );
    }

    // 3. GPU AMP WorldVaeTrainer with PixelShuffle + SOTA loss + EMA + KL warmup.
    if f16_ok {
        let ds = synth_arena_dataset(1, 4, [32, 32], 808);
        let cfg = WorldVaeTrainConfig {
            vae: WorldVaeConfig::new(4, 4)
                .with_base_channels(8)
                .with_groups(4)
                .with_upsample(VaeUpsample::PixelShuffle),
            image_size: [32, 32],
            epochs: 2,
            batch_size: 2,
            lr0: 2e-3,
            kl_warmup_epochs: 2,
            amp: true,
            use_ema: true,
            seed: 808,
            device: dev,
            eval_every: 1,
            ..WorldVaeTrainConfig::default()
        };
        let mut tr = WorldVaeTrainer::new(cfg, ds.clone(), Some(ds)).unwrap();
        let sum = tr.train().unwrap();
        assert_eq!(sum.epochs_completed, 2);
        assert!(sum.steps_completed >= 2);
        assert!(sum.final_train_loss.is_finite());
        assert!(sum.best_val_psnr.is_some_and(f32::is_finite));
        assert!(sum.latent_scale.is_finite());
    }
}
