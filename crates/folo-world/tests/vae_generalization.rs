//! Integration tests for [`VaeAugmentConfig`], [`augment_vae_pair`], [`augment_vae_batch`],
//! [`WorldVaeTrainer`] domain-generalization augmentation, and [`evaluate_vae_domain_shift`].

mod common;

use std::future::Future;
use std::pin::pin;
use std::sync::{Arc, Condvar, Mutex};
use std::task::{Context, Poll, Wake, Waker};

use common::{assert_close, bits, f32s, gpu, record_env_dataset, state_bits, tiny_vae_train_cfg};
use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor};
use folo_data::Split;
use folo_data::world::WorldDataset;
use folo_nn::Module;
use folo_test_support::TestDir;
use folo_world::{
    VaeAugmentConfig, VaeDomainShiftMetrics, WorldVae, WorldVaeConfig, WorldVaeTrainConfig, WorldVaeTrainer,
    augment_vae_batch, augment_vae_pair, evaluate_vae_domain_shift, evaluate_vae_domain_shift_async,
    load_world_vae,
};

struct TestWaker {
    ready: Mutex<bool>,
    cv: Condvar,
}

impl Wake for TestWaker {
    fn wake(self: Arc<Self>) {
        *self.ready.lock().unwrap() = true;
        self.cv.notify_all();
    }
    fn wake_by_ref(self: &Arc<Self>) {
        *self.ready.lock().unwrap() = true;
        self.cv.notify_all();
    }
}

fn block_on<F: Future>(fut: F) -> F::Output {
    let state = Arc::new(TestWaker { ready: Mutex::new(false), cv: Condvar::new() });
    let waker = Waker::from(Arc::clone(&state));
    let mut cx = Context::from_waker(&waker);
    let mut fut = pin!(fut);
    loop {
        if let Poll::Ready(out) = fut.as_mut().poll(&mut cx) {
            return out;
        }
        let mut guard = state.ready.lock().unwrap();
        while !*guard {
            guard = state.cv.wait(guard).unwrap();
        }
        *guard = false;
    }
}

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
    assert!(augment_vae_batch(&Tensor::zeros([0, 3, 8, 8]), &preset, &mut rng).is_err());
    assert!(augment_vae_batch(&Tensor::zeros([2, 4, 8, 8]), &preset, &mut rng).is_err());
    assert!(augment_vae_batch(&Tensor::zeros([3, 8, 8]), &preset, &mut rng).is_err());
    let u8_t = Tensor::from_vec(vec![128u8; 3 * 4 * 4], [1, 3, 4, 4]).unwrap();
    assert!(augment_vae_batch(&u8_t, &preset, &mut rng).is_err());

    // F16 dtype round-trip preservation on CPU (both inactive and active) plus w == 1 edge case.
    let x_f16 = x.to_dtype(DType::F16).unwrap();
    let (f16_in0, f16_tgt0) = augment_vae_pair(&x_f16, &def, &mut Rng::seed(9)).unwrap();
    assert_eq!((f16_in0.dtype(), f16_tgt0.dtype()), (DType::F16, DType::F16));
    let (f16_in1, f16_tgt1) = augment_vae_pair(&x_f16, &preset, &mut Rng::seed(9)).unwrap();
    assert_eq!((f16_in1.dtype(), f16_tgt1.dtype()), (DType::F16, DType::F16));
    let thin = Tensor::full([1, 3, 4, 1], 0.4);
    let flip1 = VaeAugmentConfig { flip_lr_prob: 1.0, ..def };
    let (ti, tt) = augment_vae_pair(&thin, &flip1, &mut Rng::seed(5)).unwrap();
    assert_eq!(bits(&ti), bits(&thin));
    assert_eq!(bits(&tt), bits(&thin));
}

#[test]
fn vae_augment_isolated_photometric_and_mixed_flip_analytical_formulas() {
    let base = Tensor::from_vec(vec![0.25f32, 0.50, 0.75, 0.25, 0.50, 0.75], [2, 3, 1, 1]).unwrap();
    // 1. Contrast jitter keeps mid-gray (0.5) as an exact fixed point while scaling deviations.
    let c_cfg = VaeAugmentConfig { contrast_jitter: 0.4, ..VaeAugmentConfig::default() };
    let (_, c_out) = augment_vae_pair(&base, &c_cfg, &mut Rng::seed(123)).unwrap();
    let cv = f32s(&c_out);
    for lane in 0..2 {
        assert!((cv[lane * 3 + 1] - 0.5).abs() < 1e-6, "contrast must preserve mid-gray");
        assert!(((cv[lane * 3] - 0.5) + (cv[lane * 3 + 2] - 0.5)).abs() < 1e-6);
    }

    // 2. Brightness jitter shifts all 3 RGB channels by the exact same delta per sample.
    let b_cfg = VaeAugmentConfig { brightness_jitter: 0.2, ..VaeAugmentConfig::default() };
    let (_, b_out) = augment_vae_pair(&base, &b_cfg, &mut Rng::seed(124)).unwrap();
    let bv = f32s(&b_out);
    for lane in 0..2 {
        let d0 = bv[lane * 3] - 0.25;
        let d1 = bv[lane * 3 + 1] - 0.50;
        let d2 = bv[lane * 3 + 2] - 0.75;
        assert!((d0 - d1).abs() < 1e-6 && (d1 - d2).abs() < 1e-6);
    }

    // 3. Color-temperature jitter leaves G unchanged and scales R / B inversely around 1.0.
    let t_cfg = VaeAugmentConfig { color_temp_jitter: 0.25, ..VaeAugmentConfig::default() };
    let (_, t_out) = augment_vae_pair(&base, &t_cfg, &mut Rng::seed(125)).unwrap();
    let tv = f32s(&t_out);
    for lane in 0..2 {
        assert!((tv[lane * 3 + 1] - 0.50).abs() < 1e-6, "G channel must stay fixed");
        let r_scale = tv[lane * 3] / 0.25;
        let b_scale = tv[lane * 3 + 2] / 0.75;
        assert!((r_scale + b_scale - 2.0).abs() < 1e-5, "R/B scales must sum to 2.0");
    }

    // 4. Mixed-lane flip + full affine photometric formula verified sample-by-sample against RNG draws.
    let mixed_in = Tensor::from_vec(
        vec![
            0.2, 0.4, 0.3, 0.5, 0.6, 0.8, // lane 0: 3x(1x2)
            0.7, 0.3, 0.5, 0.2, 0.4, 0.6, // lane 1: 3x(1x2)
        ],
        [2, 3, 1, 2],
    )
    .unwrap();
    let full = VaeAugmentConfig {
        flip_lr_prob: 0.5,
        brightness_jitter: 0.1,
        contrast_jitter: 0.2,
        color_temp_jitter: 0.15,
        noise_std: 0.0,
    };
    let mut ref_rng = Rng::seed(808);
    let mut flips = [false; 2];
    for f in &mut flips {
        *f = ref_rng.next_f32() < full.flip_lr_prob;
    }
    let mut expected = vec![0.0f32; 12];
    let src = f32s(&mixed_in);
    for lane in 0..2 {
        let c_gain = 1.0 + ref_rng.uniform(-full.contrast_jitter, full.contrast_jitter);
        let b_shift = ref_rng.uniform(-full.brightness_jitter, full.brightness_jitter);
        let dt = ref_rng.uniform(-full.color_temp_jitter, full.color_temp_jitter);
        let wb = [1.0 + dt, 1.0, 1.0 - dt];
        for c in 0..3 {
            for x in 0..2 {
                let sx = if flips[lane] { 1 - x } else { x };
                let v = src[(lane * 3 + c) * 2 + sx];
                let out = (wb[c] * (0.5 + c_gain * (v - 0.5) + b_shift)).clamp(0.0, 1.0);
                expected[(lane * 3 + c) * 2 + x] = out;
            }
        }
    }
    let (_, got) = augment_vae_pair(&mixed_in, &full, &mut Rng::seed(808)).unwrap();
    for (&g, &w) in f32s(&got).iter().zip(&expected) {
        assert!((g - w).abs() < 1e-6, "mixed flip+affine mismatch: got={g}, want={w}");
    }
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
    let mut tr_aug_a =
        WorldVaeTrainer::new(aug_cfg_a.clone(), train_ds.clone(), Some(val_ds.clone())).unwrap();
    let mut tr_aug_b = WorldVaeTrainer::new(aug_cfg_b, train_ds.clone(), Some(val_ds.clone())).unwrap();
    // Before training updates weights, validation and latent_scale calibration must match an
    // identically initialized un-augmented trainer bit-for-bit (proving neither uses augmentation).
    let mut tr_pre_aug = WorldVaeTrainer::new(
        WorldVaeTrainConfig { save_dir: None, ..aug_cfg_a.clone() },
        train_ds.clone(),
        Some(val_ds.clone()),
    )
    .unwrap();
    let mut tr_pre_base = WorldVaeTrainer::new(
        WorldVaeTrainConfig { save_dir: None, ..base_cfg.clone() },
        train_ds,
        Some(val_ds.clone()),
    )
    .unwrap();
    assert_eq!(
        tr_pre_aug.evaluate(&val_ds).unwrap().to_bits(),
        tr_pre_base.evaluate(&val_ds).unwrap().to_bits()
    );
    assert_eq!(
        tr_pre_aug.calibrate_latent_scale().unwrap().to_bits(),
        tr_pre_base.calibrate_latent_scale().unwrap().to_bits()
    );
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
    let vae = WorldVae::new(vcfg.clone(), &mut Rng::seed(909)).unwrap();
    let mut rng = Rng::seed(910);
    let frames = Tensor::randn([3, 3, 16, 16], 0.5, 0.2, &mut rng).clamp(0.0, 1.0).unwrap();

    let m1 = evaluate_vae_domain_shift(&vae, &frames).unwrap();
    let m2 = evaluate_vae_domain_shift(&vae, &frames).unwrap();
    let m_async = block_on(evaluate_vae_domain_shift_async(&vae, &frames)).unwrap();
    assert_eq!(m1, m2);
    assert_eq!(m1, m_async);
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

    // Known numerical PSNR checks using a zero-weight VAE whose decoder output is constant 0.5.
    let zero_vae = WorldVae::new(vcfg.clone(), &mut Rng::seed(1)).unwrap();
    {
        let _ng = folo_core::no_grad();
        for p in zero_vae.parameters() {
            p.copy_from(&Tensor::zeros(p.shape().clone())).unwrap();
        }
    }
    let m_half = evaluate_vae_domain_shift(&zero_vae, &Tensor::full([1, 3, 16, 16], 0.5)).unwrap();
    assert!((m_half.clean_psnr - 100.0).abs() < 1e-4, "expected 100 dB, got {m_half:?}");
    assert!(m_half.clean_mae < 1e-6);
    let m_quarter = evaluate_vae_domain_shift(&zero_vae, &Tensor::full([1, 3, 16, 16], 0.25)).unwrap();
    assert!(
        (m_quarter.clean_psnr - 12.041_2).abs() < 1e-3,
        "expected ~12.0412 dB for MSE=0.0625, got {m_quarter:?}"
    );
    assert!((m_quarter.clean_mae - 0.25).abs() < 1e-5);

    // CPU F16 frames work with F32 weights, while CPU F16 VAE weights return an explicit error.
    let frames_f16 = frames.to_dtype(DType::F16).unwrap();
    assert!(evaluate_vae_domain_shift(&vae, &frames_f16).is_ok());
    let mut cpu_f16_vae = WorldVae::new(vcfg, &mut Rng::seed(909)).unwrap();
    cpu_f16_vae.to_dtype(DType::F16).unwrap();
    let f16_err = evaluate_vae_domain_shift(&cpu_f16_vae, &frames).unwrap_err().to_string();
    assert!(f16_err.contains("F32"), "expected clear CPU F32 weights error, got: {f16_err}");

    // Error checks: bad spatial divisibility, wrong channels, rank-3, zero batch, U8, NaN, Inf, out-of-[0, 1].
    assert!(evaluate_vae_domain_shift(&vae, &Tensor::zeros([1, 3, 10, 10])).is_err());
    assert!(evaluate_vae_domain_shift(&vae, &Tensor::zeros([1, 4, 16, 16])).is_err());
    assert!(evaluate_vae_domain_shift(&vae, &Tensor::zeros([0, 3, 16, 16])).is_err());
    assert!(evaluate_vae_domain_shift(&vae, &Tensor::zeros([3, 16, 16])).is_err());
    let u8_f = Tensor::from_vec(vec![128u8; 3 * 16 * 16], [1, 3, 16, 16]).unwrap();
    assert!(evaluate_vae_domain_shift(&vae, &u8_f).is_err());
    for bad_val in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.25, 1.25] {
        let mut bad_v = f32s(&frames);
        bad_v[0] = bad_val;
        let bad_t = Tensor::from_vec(bad_v, [3, 3, 16, 16]).unwrap();
        assert!(
            evaluate_vae_domain_shift(&vae, &bad_t).is_err(),
            "expected rejection for clean frame value {bad_val}"
        );
    }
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
    let mg_async = block_on(evaluate_vae_domain_shift_async(&gpu_vae, &x_gpu)).unwrap();
    assert_eq!(mg, mg_async);
    assert!((mc.clean_psnr - mg.clean_psnr).abs() < 5e-2, "{mc:?} vs {mg:?}");
    assert!((mc.shifted_psnr - mg.shifted_psnr).abs() < 5e-2, "{mc:?} vs {mg:?}");
    assert!((mc.clean_mae - mg.clean_mae).abs() < 2e-3, "{mc:?} vs {mg:?}");
    assert!((mc.shifted_mae - mg.shifted_mae).abs() < 2e-3, "{mc:?} vs {mg:?}");
    // Also verify CPU tensor passed to GPU VAE works seamlessly.
    let mg_from_cpu = evaluate_vae_domain_shift(&gpu_vae, &x_cpu).unwrap();
    assert_eq!(mg, mg_from_cpu);
    assert_eq!(x_cpu.device(), Device::Cpu);

    // Verify F16 GPU weights + F16 frames when adapter supports shader-f16.
    if folo_core::backend::computes_f16(dev) {
        let mut gpu_f16 = gpu_vae.clone_weights().unwrap();
        gpu_f16.to_dtype(DType::F16).unwrap();
        let x_gpu_f16 = x_gpu.to_dtype(DType::F16).unwrap();
        let (in_f16, tgt_f16) = augment_vae_pair(&x_gpu_f16, &preset, &mut Rng::seed(55)).unwrap();
        assert_eq!((in_f16.dtype(), tgt_f16.dtype()), (DType::F16, DType::F16));
        let mf16 = evaluate_vae_domain_shift(&gpu_f16, &x_gpu_f16).unwrap();
        assert!((mf16.clean_psnr - mg.clean_psnr).abs() < 0.5, "{mf16:?} vs {mg:?}");
        assert!((mf16.shifted_psnr - mg.shifted_psnr).abs() < 0.5, "{mf16:?} vs {mg:?}");
    }
}
