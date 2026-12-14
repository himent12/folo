//! Integration tests for [`VaeAugmentConfig`], [`augment_vae_pair`], [`augment_vae_batch`],
//! [`WorldVaeTrainer`] domain-generalization augmentation, and [`evaluate_vae_domain_shift`].

mod common;

use std::sync::Arc;

use common::{assert_close, bits, f32s, gpu, record_env_dataset, state_bits, tiny_vae_train_cfg};
use folo_core::rng::Rng;
use folo_core::{Device, Tensor};
use folo_data::Split;
use folo_data::world::WorldDataset;
use folo_nn::Module;
use folo_test_support::TestDir;
use folo_world::{
    VaeAugmentConfig, VaeDomainShiftMetrics, WorldVae, WorldVaeConfig, WorldVaeTrainConfig, WorldVaeTrainer,
    augment_vae_batch, augment_vae_pair, evaluate_vae_domain_shift, load_world_vae,
};

#[test]
fn vae_augment_config_validation_serde_and_inactive_noop() {
    let def = VaeAugmentConfig::default();
    assert!(!def.is_active());
    def.validate().unwrap();
    assert_eq!(serde_json::from_str::<VaeAugmentConfig>("{}").unwrap(), def);

    let legacy_train: WorldVaeTrainConfig = serde_json::from_str("{}").unwrap();
    assert_eq!(legacy_train.augment, def);
    assert!(!legacy_train.augment.is_active());

    let preset = VaeAugmentConfig::domain_generalization();
    assert_eq!(
        (
            preset.flip_lr_prob,
            preset.brightness_jitter,
            preset.contrast_jitter,
            preset.color_temp_jitter,
            preset.noise_std,
        ),
        (0.5, 0.15, 0.20, 0.12, 0.02)
    );
    assert!(preset.is_active());
    preset.validate().unwrap();
    assert_eq!(
        serde_json::from_str::<VaeAugmentConfig>(&serde_json::to_string(&preset).unwrap()).unwrap(),
        preset
    );

    let bad_configs = [
        VaeAugmentConfig { flip_lr_prob: -0.01, ..def.clone() },
        VaeAugmentConfig { flip_lr_prob: 1.01, ..def.clone() },
        VaeAugmentConfig { flip_lr_prob: f32::NAN, ..def.clone() },
        VaeAugmentConfig { brightness_jitter: -0.1, ..def.clone() },
        VaeAugmentConfig { brightness_jitter: 1.05, ..def.clone() },
        VaeAugmentConfig { brightness_jitter: f32::INFINITY, ..def.clone() },
        VaeAugmentConfig { contrast_jitter: -0.05, ..def.clone() },
        VaeAugmentConfig { contrast_jitter: 0.91, ..def.clone() },
        VaeAugmentConfig { color_temp_jitter: -0.05, ..def.clone() },
        VaeAugmentConfig { color_temp_jitter: 0.51, ..def.clone() },
        VaeAugmentConfig { noise_std: -0.01, ..def.clone() },
        VaeAugmentConfig { noise_std: 0.51, ..def.clone() },
        VaeAugmentConfig { noise_std: f32::NAN, ..def.clone() },
    ];
    for bad in &bad_configs {
        assert!(bad.validate().is_err(), "expected validation error for {bad:?}");
        let train_bad = WorldVaeTrainConfig::default().with_augment(bad.clone());
        assert!(train_bad.validate().is_err(), "train config must reject {bad:?}");
    }

    // Inactive config is a bit-exact no-op and consumes zero RNG draws.
    let mut rng_data = Rng::seed(11);
    let x = Tensor::randn([2, 3, 8, 8], 0.5, 0.2, &mut rng_data).clamp(0.0, 1.0).unwrap();
    let mut rng = Rng::seed(77);
    let state_before = rng.state();
    let (inp, tgt) = augment_vae_pair(&x, &def, &mut rng).unwrap();
    assert_eq!(rng.state(), state_before);
    assert_eq!(bits(&inp), bits(&x));
    assert_eq!(bits(&tgt), bits(&x));
    let single = augment_vae_batch(&x, &def, &mut rng).unwrap();
    assert_eq!(rng.state(), state_before);
    assert_eq!(bits(&single), bits(&x));

    // Invalid configs and bad tensor shapes/dtypes are still rejected even if fields look <= 0.
    assert!(augment_vae_batch(&x, &bad_configs[0], &mut rng).is_err());
    assert!(augment_vae_batch(&x, &bad_configs[2], &mut rng).is_err());
    assert!(augment_vae_batch(&Tensor::zeros([2, 4, 8, 8]), &preset, &mut rng).is_err());
    assert!(augment_vae_batch(&Tensor::zeros([3, 8, 8]), &preset, &mut rng).is_err());
    let u8_t = Tensor::from_vec(vec![128u8; 3 * 4 * 4], [1, 3, 4, 4]).unwrap();
    assert!(augment_vae_batch(&u8_t, &preset, &mut rng).is_err());
}

#[test]
fn vae_augment_denoising_target_separation_clamping_and_determinism() {
    // 1. Exact horizontal mirror when flip_lr_prob = 1.0.
    let (h, w) = (4usize, 6usize);
    let mut ramp = Vec::with_capacity(3 * h * w);
    for c in 0..3 {
        for y in 0..h {
            for x in 0..w {
                ramp.push((c * 100 + y * 10 + x) as f32 / 300.0);
            }
        }
    }
    let img = Tensor::from_vec(ramp.clone(), [1, 3, h, w]).unwrap();
    let flip_cfg = VaeAugmentConfig { flip_lr_prob: 1.0, ..VaeAugmentConfig::default() };
    let (f_in, f_tgt) = augment_vae_pair(&img, &flip_cfg, &mut Rng::seed(1)).unwrap();
    assert_eq!(bits(&f_in), bits(&f_tgt));
    let fv = f32s(&f_in);
    for c in 0..3 {
        for y in 0..h {
            for x in 0..w {
                let got = fv[(c * h + y) * w + x];
                let want = ramp[(c * h + y) * w + (w - 1 - x)];
                assert_eq!(got.to_bits(), want.to_bits());
            }
        }
    }

    // 2. Denoising separation: photometric + flip match between input & target; noise only on input.
    let mut data_rng = Rng::seed(2026);
    let batch = Tensor::randn([4, 3, 16, 16], 0.5, 0.2, &mut data_rng).clamp(0.0, 1.0).unwrap();
    let preset = VaeAugmentConfig::domain_generalization();
    let no_noise = VaeAugmentConfig { noise_std: 0.0, ..preset.clone() };

    let (in_a, tgt_a) = augment_vae_pair(&batch, &preset, &mut Rng::seed(42)).unwrap();
    let (in_b, tgt_b) = augment_vae_pair(&batch, &preset, &mut Rng::seed(42)).unwrap();
    let (in_clean, tgt_clean) = augment_vae_pair(&batch, &no_noise, &mut Rng::seed(42)).unwrap();
    let batch_single = augment_vae_batch(&batch, &preset, &mut Rng::seed(42)).unwrap();
    let (in_other, _) = augment_vae_pair(&batch, &preset, &mut Rng::seed(43)).unwrap();

    // Determinism across identical seeds, distinct across different seeds.
    assert_eq!(bits(&in_a), bits(&in_b));
    assert_eq!(bits(&tgt_a), bits(&tgt_b));
    assert_eq!(bits(&batch_single), bits(&in_a));
    assert_ne!(bits(&in_a), bits(&in_other));

    // Target matches the noise-free photometric + flip output bit-for-bit.
    assert_eq!(bits(&tgt_a), bits(&tgt_clean));
    assert_eq!(bits(&in_clean), bits(&tgt_clean));
    assert_ne!(bits(&in_a), bits(&tgt_a));

    // Strictly clamped to [0.0, 1.0] and input-target difference bounded by sqrt(3) * noise_std.
    let (in_vals, tgt_vals) = (f32s(&in_a), f32s(&tgt_a));
    let max_noise = 1.732_050_8_f32 * preset.noise_std + 1e-5;
    let mut max_diff = 0.0f32;
    for (&iv, &tv) in in_vals.iter().zip(&tgt_vals) {
        assert!((0.0..=1.0).contains(&iv), "input pixel out of [0, 1]: {iv}");
        assert!((0.0..=1.0).contains(&tv), "target pixel out of [0, 1]: {tv}");
        let d = (iv - tv).abs();
        assert!(d <= max_noise, "noise delta {d} exceeded bound {max_noise}");
        max_diff = max_diff.max(d);
    }
    assert!(max_diff > 0.01, "expected visible sensor noise delta, got {max_diff}");

    // 3. Extreme clamping check on [0.0, 1.0] corners under strong jitter + noise.
    let extremes = Tensor::from_vec(
        (0..2 * 3 * 8 * 8).map(|i| if i % 2 == 0 { 0.0f32 } else { 1.0f32 }).collect(),
        [2, 3, 8, 8],
    )
    .unwrap();
    let strong = VaeAugmentConfig {
        flip_lr_prob: 0.5,
        brightness_jitter: 0.9,
        contrast_jitter: 0.85,
        color_temp_jitter: 0.45,
        noise_std: 0.45,
    };
    let (si, st) = augment_vae_pair(&extremes, &strong, &mut Rng::seed(99)).unwrap();
    assert!(f32s(&si).iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v)));
    assert!(f32s(&st).iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v)));

    // 4. Sensor noise calibration: uniform noise on flat mid-gray has mean ~0 and std ~noise_std.
    let gray = Tensor::full([4, 3, 32, 32], 0.5);
    let noise_only = VaeAugmentConfig { noise_std: 0.05, ..VaeAugmentConfig::default() };
    let (ni, nt) = augment_vae_pair(&gray, &noise_only, &mut Rng::seed(314)).unwrap();
    assert_eq!(bits(&nt), bits(&gray));
    let diffs: Vec<f64> = f32s(&ni).iter().map(|&v| v as f64 - 0.5).collect();
    let mean = diffs.iter().sum::<f64>() / diffs.len() as f64;
    let std = (diffs.iter().map(|&d| (d - mean).powi(2)).sum::<f64>() / diffs.len() as f64).sqrt();
    assert!(mean.abs() < 3e-3, "noise mean drift: {mean}");
    assert!((std - 0.05).abs() < 3e-3, "noise std mismatch: {std}");
}

#[test]
fn vae_trainer_domain_augmentation_smoke_and_default_bit_identity() {
    let dir = TestDir::new("world-vae-domain-aug");
    let train_ds: Arc<dyn WorldDataset> = record_env_dataset("arena", 32, 2, 4, 51, Split::Train);
    let val_ds: Arc<dyn WorldDataset> = record_env_dataset("arena", 32, 1, 3, 52, Split::Val);

    // 1. Default inactive config matches explicit zero config bit-for-bit.
    let base_cfg = WorldVaeTrainConfig {
        batch_size: 4,
        lr0: 3e-3,
        seed: 707,
        calibrate_latent_scale: true,
        calibrate_max_batches: 0,
        save_dir: Some(dir.join("base_a")),
        ..tiny_vae_train_cfg(2)
    };
    assert!(!base_cfg.augment.is_active());
    let mut tr_base_a =
        WorldVaeTrainer::new(base_cfg.clone(), train_ds.clone(), Some(val_ds.clone())).unwrap();
    let mut tr_base_b = WorldVaeTrainer::new(
        WorldVaeTrainConfig {
            augment: serde_json::from_str("{}").unwrap(),
            save_dir: Some(dir.join("base_b")),
            ..base_cfg.clone()
        },
        train_ds.clone(),
        Some(val_ds.clone()),
    )
    .unwrap();
    let (sum_a, sum_b) = (tr_base_a.train().unwrap(), tr_base_b.train().unwrap());
    assert_eq!(
        (
            sum_a.final_train_loss.to_bits(),
            sum_a.latent_scale.to_bits(),
            sum_a.best_val_psnr.map(f32::to_bits)
        ),
        (
            sum_b.final_train_loss.to_bits(),
            sum_b.latent_scale.to_bits(),
            sum_b.best_val_psnr.map(f32::to_bits)
        )
    );
    assert_eq!(state_bits(&tr_base_a.into_best_model()), state_bits(&tr_base_b.into_best_model()));

    // 2. Augmented training with domain_generalization(): deterministic, finite, distinct from un-augmented,
    //    and validation remains completely un-augmented (bit-exact across repeated evaluate calls).
    let aug_cfg_a = WorldVaeTrainConfig {
        save_dir: Some(dir.join("aug_a")),
        ..base_cfg.clone().with_augment(VaeAugmentConfig::domain_generalization())
    };
    let aug_cfg_b = WorldVaeTrainConfig { save_dir: Some(dir.join("aug_b")), ..aug_cfg_a.clone() };
    let mut tr_aug_a = WorldVaeTrainer::new(aug_cfg_a, train_ds.clone(), Some(val_ds.clone())).unwrap();
    let mut tr_aug_b = WorldVaeTrainer::new(aug_cfg_b, train_ds, Some(val_ds.clone())).unwrap();
    let (sa, sb) = (tr_aug_a.train().unwrap(), tr_aug_b.train().unwrap());

    assert!(
        sa.final_train_loss.is_finite() && sa.final_train_psnr.is_finite() && sa.latent_scale.is_finite()
    );
    assert!(sa.best_val_psnr.is_some_and(f32::is_finite));
    assert_eq!(
        (sa.final_train_loss.to_bits(), sa.latent_scale.to_bits(), sa.best_val_psnr.map(f32::to_bits)),
        (sb.final_train_loss.to_bits(), sb.latent_scale.to_bits(), sb.best_val_psnr.map(f32::to_bits))
    );
    let val_p1 = tr_aug_a.evaluate(&val_ds).unwrap();
    let val_p2 = tr_aug_a.evaluate(&val_ds).unwrap();
    assert_eq!(val_p1.to_bits(), val_p2.to_bits());

    let (m_aug_a, _) = load_world_vae(dir.join("aug_a/weights/vae_best.folo")).unwrap();
    let (m_aug_b, _) = load_world_vae(dir.join("aug_b/weights/vae_best.folo")).unwrap();
    let (m_base, _) = load_world_vae(dir.join("base_a/weights/vae_best.folo")).unwrap();
    assert_eq!(state_bits(&m_aug_a), state_bits(&m_aug_b));
    assert_ne!(state_bits(&m_aug_a), state_bits(&m_base));
}

#[test]
fn vae_domain_shift_eval_determinism_bounds_and_errors() {
    let vcfg = WorldVaeConfig::new(4, 4).with_base_channels(8).with_groups(4);
    let vae = WorldVae::new(vcfg, &mut Rng::seed(909)).unwrap();
    let mut rng = Rng::seed(910);
    let frames = Tensor::randn([3, 3, 16, 16], 0.5, 0.2, &mut rng).clamp(0.0, 1.0).unwrap();

    let m1 = evaluate_vae_domain_shift(&vae, &frames).unwrap();
    let m2 = evaluate_vae_domain_shift(&vae, &frames).unwrap();
    assert_eq!(m1, m2);
    assert_eq!(
        serde_json::from_str::<VaeDomainShiftMetrics>(&serde_json::to_string(&m1).unwrap()).unwrap(),
        m1
    );
    assert!(m1.clean_psnr.is_finite() && (0.0..=100.0).contains(&m1.clean_psnr));
    assert!(m1.shifted_psnr.is_finite() && (0.0..=100.0).contains(&m1.shifted_psnr));
    assert!(m1.psnr_retention.is_finite() && m1.psnr_retention >= 0.0);
    assert!(m1.clean_mae.is_finite() && (0.0..=1.0).contains(&m1.clean_mae));
    assert!(m1.shifted_mae.is_finite() && (0.0..=1.0).contains(&m1.shifted_mae));
    if m1.clean_psnr > 1e-6 {
        assert!((m1.psnr_retention - m1.shifted_psnr / m1.clean_psnr).abs() < 1e-5);
    }

    // Error checks: bad spatial divisibility, wrong channels, NaN input.
    assert!(evaluate_vae_domain_shift(&vae, &Tensor::zeros([1, 3, 10, 10])).is_err());
    assert!(evaluate_vae_domain_shift(&vae, &Tensor::zeros([1, 4, 16, 16])).is_err());
    let mut nan_v = f32s(&frames);
    nan_v[0] = f32::NAN;
    let nan_t = Tensor::from_vec(nan_v, [3, 3, 16, 16]).unwrap();
    assert!(evaluate_vae_domain_shift(&vae, &nan_t).is_err());
}

#[test]
fn gpu_vae_augment_and_domain_shift_parity() {
    let Some(dev) = gpu() else { return };
    let mut rng = Rng::seed(4040);
    let x_cpu = Tensor::randn([4, 3, 16, 16], 0.5, 0.2, &mut rng).clamp(0.0, 1.0).unwrap();
    let x_gpu = x_cpu.to_device(dev).unwrap();
    let preset = VaeAugmentConfig::domain_generalization();

    let (in_c, tgt_c) = augment_vae_pair(&x_cpu, &preset, &mut Rng::seed(55)).unwrap();
    let (in_g, tgt_g) = augment_vae_pair(&x_gpu, &preset, &mut Rng::seed(55)).unwrap();
    assert_eq!(in_g.device(), dev);
    assert_eq!(tgt_g.device(), dev);
    assert_close(&tgt_g, &tgt_c, 1e-5, 1e-5, "vae aug target gpu parity");
    assert_close(&in_g, &in_c, 1e-5, 1e-5, "vae aug input gpu parity");

    let vcfg = WorldVaeConfig::new(4, 4).with_base_channels(8).with_groups(4);
    let cpu_vae = WorldVae::new(vcfg.clone(), &mut Rng::seed(66)).unwrap();
    let mut gpu_vae = WorldVae::new(vcfg, &mut Rng::seed(66)).unwrap();
    gpu_vae.to_device(dev).unwrap();
    let mc = evaluate_vae_domain_shift(&cpu_vae, &x_cpu).unwrap();
    let mg = evaluate_vae_domain_shift(&gpu_vae, &x_gpu).unwrap();
    assert!((mc.clean_psnr - mg.clean_psnr).abs() < 5e-2, "{mc:?} vs {mg:?}");
    assert!((mc.shifted_psnr - mg.shifted_psnr).abs() < 5e-2, "{mc:?} vs {mg:?}");
    assert!((mc.clean_mae - mg.clean_mae).abs() < 2e-3, "{mc:?} vs {mg:?}");
    assert!((mc.shifted_mae - mg.shifted_mae).abs() < 2e-3, "{mc:?} vs {mg:?}");
    // Also verify CPU tensor passed to GPU VAE works seamlessly.
    let mg_from_cpu = evaluate_vae_domain_shift(&gpu_vae, &x_cpu).unwrap();
    assert_eq!(mg, mg_from_cpu);
    assert_eq!(x_cpu.device(), Device::Cpu);
}
