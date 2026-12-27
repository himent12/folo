//! Integration tests for [`VaeAugmentConfig`], [`augment_vae_pair`], [`augment_vae_batch`],
//! [`WorldVaeTrainer`] domain-generalization augmentation, and [`evaluate_vae_domain_shift`].

mod common;

use std::future::Future;
use std::pin::pin;
use std::sync::{Arc, Condvar, Mutex};
use std::task::{Context, Poll, Wake, Waker};

use common::*;
use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor};
use folo_data::Split;
use folo_data::world::WorldDataset;
use folo_nn::Module;
use folo_test_support::TestDir;
use folo_world::{
    VaeAugmentConfig, WorldVae, WorldVaeTrainConfig, WorldVaeTrainer, augment_vae_batch, augment_vae_pair,
    evaluate_vae_domain_shift, evaluate_vae_domain_shift_async, load_world_vae,
};

struct TestWaker(Mutex<bool>, Condvar);
impl Wake for TestWaker {
    fn wake(self: Arc<Self>) {
        self.wake_by_ref();
    }
    fn wake_by_ref(self: &Arc<Self>) {
        *self.0.lock().unwrap() = true;
        self.1.notify_all();
    }
}
fn block_on<F: Future>(fut: F) -> F::Output {
    let st = Arc::new(TestWaker(Mutex::new(false), Condvar::new()));
    let (waker, mut fut) = (Waker::from(Arc::clone(&st)), pin!(fut));
    let mut cx = Context::from_waker(&waker);
    loop {
        if let Poll::Ready(out) = fut.as_mut().poll(&mut cx) {
            return out;
        }
        let mut g = st.0.lock().unwrap();
        while !*g {
            g = st.1.wait(g).unwrap();
        }
        *g = false;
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

    let preset = VaeAugmentConfig::domain_generalization();
    assert_eq!(
        (
            preset.flip_lr_prob,
            preset.brightness_jitter,
            preset.contrast_jitter,
            preset.color_temp_jitter,
            preset.noise_std
        ),
        (0.5, 0.15, 0.20, 0.12, 0.02)
    );
    assert!(preset.is_active());
    preset.validate().unwrap();
    assert_serde_roundtrip(&preset);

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
        assert!(
            bad.validate().is_err()
                && WorldVaeTrainConfig::default().with_augment(bad.clone()).validate().is_err(),
            "{bad:?}"
        );
    }

    let x = Tensor::randn([2, 3, 8, 8], 0.5, 0.2, &mut Rng::seed(11)).clamp(0.0, 1.0).unwrap();
    let (mut rng, state_before) = (Rng::seed(77), Rng::seed(77).state());
    let (inp, tgt) = augment_vae_pair(&x, &def, &mut rng).unwrap();
    let single = augment_vae_batch(&x, &def, &mut rng).unwrap();
    assert_eq!(
        (rng.state(), bits(&inp), bits(&tgt), bits(&single)),
        (state_before, bits(&x), bits(&x), bits(&x))
    );

    for bad_cfg in [&bad_configs[0], &bad_configs[2]] {
        assert!(augment_vae_batch(&x, bad_cfg, &mut rng).is_err());
    }
    for bad_t in [
        Tensor::zeros([0, 3, 8, 8]),
        Tensor::zeros([2, 4, 8, 8]),
        Tensor::zeros([3, 8, 8]),
        Tensor::from_vec(vec![128u8; 3 * 4 * 4], [1, 3, 4, 4]).unwrap(),
    ] {
        assert!(augment_vae_batch(&bad_t, &preset, &mut rng).is_err());
    }

    let x_f16 = x.to_dtype(DType::F16).unwrap();
    for cfg in [&def, &preset] {
        let (a, b) = augment_vae_pair(&x_f16, cfg, &mut Rng::seed(9)).unwrap();
        assert_eq!((a.dtype(), b.dtype()), (DType::F16, DType::F16));
    }
    let thin = Tensor::full([1, 3, 4, 1], 0.4);
    let (ti, tt) =
        augment_vae_pair(&thin, &VaeAugmentConfig { flip_lr_prob: 1.0, ..def }, &mut Rng::seed(5)).unwrap();
    assert_eq!((bits(&ti), bits(&tt)), (bits(&thin), bits(&thin)));
}

#[test]
fn vae_augment_isolated_photometric_and_mixed_flip_analytical_formulas() {
    let base = t_f32(&[0.25, 0.50, 0.75, 0.25, 0.50, 0.75], [2, 3, 1, 1]);
    let cv = f32s(
        &augment_vae_pair(
            &base,
            &VaeAugmentConfig { contrast_jitter: 0.4, ..Default::default() },
            &mut Rng::seed(123),
        )
        .unwrap()
        .1,
    );
    let bv = f32s(
        &augment_vae_pair(
            &base,
            &VaeAugmentConfig { brightness_jitter: 0.2, ..Default::default() },
            &mut Rng::seed(124),
        )
        .unwrap()
        .1,
    );
    let tv = f32s(
        &augment_vae_pair(
            &base,
            &VaeAugmentConfig { color_temp_jitter: 0.25, ..Default::default() },
            &mut Rng::seed(125),
        )
        .unwrap()
        .1,
    );
    for lane in 0..2 {
        assert_abs_lt(cv[lane * 3 + 1], 0.5, 1e-6, "contrast mid-gray");
        assert_abs_lt((cv[lane * 3] - 0.5) + (cv[lane * 3 + 2] - 0.5), 0.0, 1e-6, "contrast sym");
        let (d0, d1, d2) = (bv[lane * 3] - 0.25, bv[lane * 3 + 1] - 0.50, bv[lane * 3 + 2] - 0.75);
        assert_abs_lt(d0, d1, 1e-6, "bright 0-1");
        assert_abs_lt(d1, d2, 1e-6, "bright 1-2");
        assert_abs_lt(tv[lane * 3 + 1], 0.50, 1e-6, "temp G");
        assert_abs_lt(tv[lane * 3] / 0.25 + tv[lane * 3 + 2] / 0.75, 2.0, 1e-5, "temp R+B");
    }

    let mixed_in = t_f32(&[0.2, 0.4, 0.3, 0.5, 0.6, 0.8, 0.7, 0.3, 0.5, 0.2, 0.4, 0.6], [2, 3, 1, 2]);
    let full = VaeAugmentConfig {
        flip_lr_prob: 0.5,
        brightness_jitter: 0.1,
        contrast_jitter: 0.2,
        color_temp_jitter: 0.15,
        noise_std: 0.0,
    };
    let mut ref_rng = Rng::seed(808);
    let flips = [ref_rng.next_f32() < full.flip_lr_prob, ref_rng.next_f32() < full.flip_lr_prob];
    let (src, mut expected) = (f32s(&mixed_in), vec![0.0f32; 12]);
    for (lane, &flipped) in flips.iter().enumerate() {
        let (c_gain, b_shift, dt) = (
            1.0 + ref_rng.uniform(-full.contrast_jitter, full.contrast_jitter),
            ref_rng.uniform(-full.brightness_jitter, full.brightness_jitter),
            ref_rng.uniform(-full.color_temp_jitter, full.color_temp_jitter),
        );
        let wb = [1.0 + dt, 1.0, 1.0 - dt];
        for c in 0..3 {
            for x in 0..2 {
                let v = src[(lane * 3 + c) * 2 + if flipped { 1 - x } else { x }];
                expected[(lane * 3 + c) * 2 + x] =
                    (wb[c] * (0.5 + c_gain * (v - 0.5) + b_shift)).clamp(0.0, 1.0);
            }
        }
    }
    let (_, got) = augment_vae_pair(&mixed_in, &full, &mut Rng::seed(808)).unwrap();
    let actual = f32s(&got);
    assert_eq!(actual.len(), expected.len());
    for (&g, &w) in actual.iter().zip(&expected) {
        assert_abs_lt(g, w, 1e-6, "mixed flip+affine");
    }
}

#[test]
fn vae_augment_denoising_target_separation_clamping_and_determinism() {
    let (h, w) = (4usize, 6usize);
    let ramp: Vec<f32> = (0..3)
        .flat_map(|c| (0..h).flat_map(move |y| (0..w).map(move |x| (c * 100 + y * 10 + x) as f32 / 300.0)))
        .collect();
    let img = Tensor::from_vec(ramp.clone(), [1, 3, h, w]).unwrap();
    let (f_in, f_tgt) = augment_vae_pair(
        &img,
        &VaeAugmentConfig { flip_lr_prob: 1.0, ..Default::default() },
        &mut Rng::seed(1),
    )
    .unwrap();
    assert_eq!(bits(&f_in), bits(&f_tgt));
    let fv = f32s(&f_in);
    for c in 0..3 {
        for y in 0..h {
            for x in 0..w {
                assert_eq!(fv[(c * h + y) * w + x].to_bits(), ramp[(c * h + y) * w + (w - 1 - x)].to_bits());
            }
        }
    }

    let batch = Tensor::randn([4, 3, 16, 16], 0.5, 0.2, &mut Rng::seed(2026)).clamp(0.0, 1.0).unwrap();
    let preset = VaeAugmentConfig::domain_generalization();
    let (in_a, tgt_a) = augment_vae_pair(&batch, &preset, &mut Rng::seed(42)).unwrap();
    let (in_b, tgt_b) = augment_vae_pair(&batch, &preset, &mut Rng::seed(42)).unwrap();
    let (in_clean, tgt_clean) =
        augment_vae_pair(&batch, &VaeAugmentConfig { noise_std: 0.0, ..preset.clone() }, &mut Rng::seed(42))
            .unwrap();
    let batch_single = augment_vae_batch(&batch, &preset, &mut Rng::seed(42)).unwrap();
    let (in_other, _) = augment_vae_pair(&batch, &preset, &mut Rng::seed(43)).unwrap();
    assert_eq!(
        (bits(&in_a), bits(&tgt_a), bits(&batch_single), bits(&tgt_a), bits(&in_clean)),
        (bits(&in_b), bits(&tgt_b), bits(&in_a), bits(&tgt_clean), bits(&tgt_clean))
    );
    assert!(bits(&in_a) != bits(&in_other) && bits(&in_a) != bits(&tgt_a));

    assert_in_range(&in_a, 0.0, 1.0, "in_a");
    assert_in_range(&tgt_a, 0.0, 1.0, "tgt_a");
    let max_diff = max_abs_diff(&in_a, &tgt_a);
    assert!(
        max_diff.is_finite() && max_diff <= 1.732_050_8_f32 * preset.noise_std + 1e-5 && max_diff > 0.01,
        "max_diff={max_diff}"
    );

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
    assert_in_range(&si, 0.0, 1.0, "si");
    assert_in_range(&st, 0.0, 1.0, "st");

    let gray = Tensor::full([4, 3, 32, 32], 0.5);
    let (ni, nt) = augment_vae_pair(
        &gray,
        &VaeAugmentConfig { noise_std: 0.05, ..Default::default() },
        &mut Rng::seed(314),
    )
    .unwrap();
    assert_eq!(bits(&nt), bits(&gray));
    let (mean, std) = sample_stats_f64(&f32s(&ni));
    assert!((mean - 0.5).abs() < 3e-3 && (std - 0.05).abs() < 3e-3, "mean={mean}, std={std}");
}

#[test]
fn vae_trainer_domain_augmentation_smoke_and_default_bit_identity() {
    let dir = TestDir::new("world-vae-domain-aug");
    let train_ds: Arc<dyn WorldDataset> = arena_ds(2, 4, 32, 51);
    let val_ds: Arc<dyn WorldDataset> = record_env_dataset("arena", 32, 1, 3, 52, Split::Val);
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

    let sum_key = |s: &folo_world::WorldVaeTrainSummary| {
        (s.final_train_loss.to_bits(), s.latent_scale.to_bits(), s.best_val_psnr.map(f32::to_bits))
    };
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
    assert_eq!(sum_key(&tr_base_a.train().unwrap()), sum_key(&tr_base_b.train().unwrap()));
    assert_eq!(state_bits(&tr_base_a.into_best_model()), state_bits(&tr_base_b.into_best_model()));

    let aug_cfg_a = WorldVaeTrainConfig {
        save_dir: Some(dir.join("aug_a")),
        ..base_cfg.clone().with_augment(VaeAugmentConfig::domain_generalization())
    };
    let mut tr_aug_a =
        WorldVaeTrainer::new(aug_cfg_a.clone(), train_ds.clone(), Some(val_ds.clone())).unwrap();
    let mut tr_aug_b = WorldVaeTrainer::new(
        WorldVaeTrainConfig { save_dir: Some(dir.join("aug_b")), ..aug_cfg_a.clone() },
        train_ds.clone(),
        Some(val_ds.clone()),
    )
    .unwrap();
    let mut tr_pre_aug = WorldVaeTrainer::new(
        WorldVaeTrainConfig { save_dir: None, ..aug_cfg_a },
        train_ds.clone(),
        Some(val_ds.clone()),
    )
    .unwrap();
    let mut tr_pre_base = WorldVaeTrainer::new(
        WorldVaeTrainConfig { save_dir: None, ..base_cfg },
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
        sa.final_train_loss.is_finite()
            && sa.final_train_psnr.is_finite()
            && sa.latent_scale.is_finite()
            && sa.best_val_psnr.is_some_and(f32::is_finite)
    );
    assert_eq!(sum_key(&sa), sum_key(&sb));
    assert_eq!(tr_aug_a.evaluate(&val_ds).unwrap().to_bits(), tr_aug_a.evaluate(&val_ds).unwrap().to_bits());
    let (m_aug_a, m_aug_b, m_base) = (
        load_world_vae(dir.join("aug_a/weights/vae_best.folo")).unwrap().0,
        load_world_vae(dir.join("aug_b/weights/vae_best.folo")).unwrap().0,
        load_world_vae(dir.join("base_a/weights/vae_best.folo")).unwrap().0,
    );
    assert!(state_bits(&m_aug_a) == state_bits(&m_aug_b) && state_bits(&m_aug_a) != state_bits(&m_base));
}

#[test]
fn vae_domain_shift_eval_determinism_bounds_and_errors() {
    let vcfg = tiny_vae_cfg(4, 4);
    let vae = WorldVae::new(vcfg.clone(), &mut Rng::seed(909)).unwrap();
    let frames = Tensor::randn([3, 3, 16, 16], 0.5, 0.2, &mut Rng::seed(910)).clamp(0.0, 1.0).unwrap();

    let m1 = evaluate_vae_domain_shift(&vae, &frames).unwrap();
    assert_eq!(m1, evaluate_vae_domain_shift(&vae, &frames).unwrap());
    assert_eq!(m1, block_on(evaluate_vae_domain_shift_async(&vae, &frames)).unwrap());
    assert_serde_roundtrip(&m1);
    assert!(
        (0.0..=100.0).contains(&m1.clean_psnr)
            && (0.0..=100.0).contains(&m1.shifted_psnr)
            && m1.psnr_retention.is_finite()
            && m1.psnr_retention >= 0.0
            && (0.0..=1.0).contains(&m1.clean_mae)
            && (0.0..=1.0).contains(&m1.shifted_mae)
    );
    if m1.clean_psnr > 1e-6 {
        assert_abs_lt(m1.psnr_retention, m1.shifted_psnr / m1.clean_psnr, 1e-5, "retention");
    }

    let zero_vae = WorldVae::new(vcfg.clone(), &mut Rng::seed(1)).unwrap();
    folo_core::with_no_grad(|| {
        zero_vae
            .parameters()
            .into_iter()
            .for_each(|p| p.copy_from(&Tensor::zeros(p.shape().clone())).unwrap())
    });
    let m_half = evaluate_vae_domain_shift(&zero_vae, &Tensor::full([1, 3, 16, 16], 0.5)).unwrap();
    assert_abs_lt(m_half.clean_psnr, 100.0, 1e-4, "half psnr");
    assert!(m_half.clean_mae < 1e-6);
    let m_quarter = evaluate_vae_domain_shift(&zero_vae, &Tensor::full([1, 3, 16, 16], 0.25)).unwrap();
    assert_abs_lt(m_quarter.clean_psnr, 12.041_2, 1e-3, "quarter psnr");
    assert_abs_lt(m_quarter.clean_mae, 0.25, 1e-5, "quarter mae");

    assert!(evaluate_vae_domain_shift(&vae, &frames.to_dtype(DType::F16).unwrap()).is_ok());
    let mut cpu_f16_vae = WorldVae::new(vcfg, &mut Rng::seed(909)).unwrap();
    cpu_f16_vae.to_dtype(DType::F16).unwrap();
    assert!(evaluate_vae_domain_shift(&cpu_f16_vae, &frames).unwrap_err().to_string().contains("F32"));

    for bad_t in [
        Tensor::zeros([1, 3, 10, 10]),
        Tensor::zeros([1, 4, 16, 16]),
        Tensor::zeros([0, 3, 16, 16]),
        Tensor::zeros([3, 16, 16]),
        Tensor::from_vec(vec![128u8; 3 * 16 * 16], [1, 3, 16, 16]).unwrap(),
    ] {
        assert!(evaluate_vae_domain_shift(&vae, &bad_t).is_err());
    }
    for bad_val in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.25, 1.25] {
        let mut bad_v = f32s(&frames);
        bad_v[0] = bad_val;
        assert!(evaluate_vae_domain_shift(&vae, &Tensor::from_vec(bad_v, [3, 3, 16, 16]).unwrap()).is_err());
    }
}

#[test]
fn gpu_vae_augment_and_domain_shift_parity() {
    let Some(dev) = gpu() else { return };
    let x_cpu = Tensor::randn([4, 3, 16, 16], 0.5, 0.2, &mut Rng::seed(4040)).clamp(0.0, 1.0).unwrap();
    let (x_gpu, preset) = (x_cpu.to_device(dev).unwrap(), VaeAugmentConfig::domain_generalization());
    let ((in_c, tgt_c), (in_g, tgt_g)) = (
        augment_vae_pair(&x_cpu, &preset, &mut Rng::seed(55)).unwrap(),
        augment_vae_pair(&x_gpu, &preset, &mut Rng::seed(55)).unwrap(),
    );
    assert_eq!((in_g.device(), tgt_g.device()), (dev, dev));
    assert_close(&tgt_g, &tgt_c, 1e-5, 1e-5, "vae aug target gpu parity");
    assert_close(&in_g, &in_c, 1e-5, 1e-5, "vae aug input gpu parity");

    let vcfg = tiny_vae_cfg(4, 4);
    let cpu_vae = WorldVae::new(vcfg.clone(), &mut Rng::seed(66)).unwrap();
    let mut gpu_vae = WorldVae::new(vcfg, &mut Rng::seed(66)).unwrap();
    gpu_vae.to_device(dev).unwrap();
    let (mc, mg) = (
        evaluate_vae_domain_shift(&cpu_vae, &x_cpu).unwrap(),
        evaluate_vae_domain_shift(&gpu_vae, &x_gpu).unwrap(),
    );
    assert_eq!(mg, block_on(evaluate_vae_domain_shift_async(&gpu_vae, &x_gpu)).unwrap());
    assert_abs_lt(mc.clean_psnr, mg.clean_psnr, 5e-2, "clean psnr");
    assert_abs_lt(mc.shifted_psnr, mg.shifted_psnr, 5e-2, "shifted psnr");
    assert_abs_lt(mc.clean_mae, mg.clean_mae, 2e-3, "clean mae");
    assert_abs_lt(mc.shifted_mae, mg.shifted_mae, 2e-3, "shifted mae");
    assert_eq!(mg, evaluate_vae_domain_shift(&gpu_vae, &x_cpu).unwrap());
    assert_eq!(x_cpu.device(), Device::Cpu);

    if folo_core::backend::computes_f16(dev) {
        let mut gpu_f16 = gpu_vae.clone_weights().unwrap();
        gpu_f16.to_dtype(DType::F16).unwrap();
        let x_gpu_f16 = x_gpu.to_dtype(DType::F16).unwrap();
        let (in_f16, tgt_f16) = augment_vae_pair(&x_gpu_f16, &preset, &mut Rng::seed(55)).unwrap();
        assert_eq!((in_f16.dtype(), tgt_f16.dtype()), (DType::F16, DType::F16));
        let mf16 = evaluate_vae_domain_shift(&gpu_f16, &x_gpu_f16).unwrap();
        assert_abs_lt(mf16.clean_psnr, mg.clean_psnr, 0.5, "f16 clean psnr");
        assert_abs_lt(mf16.shifted_psnr, mg.shifted_psnr, 0.5, "f16 shifted psnr");
    }
}
