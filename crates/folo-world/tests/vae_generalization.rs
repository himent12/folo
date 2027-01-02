//! Integration tests for [`VaeAugmentConfig`], [`augment_vae_pair`], [`augment_vae_batch`],
//! [`WorldVaeTrainer`] domain-generalization augmentation, and [`evaluate_vae_domain_shift`].

mod common;

use std::future::Future;
use std::pin::pin;
use std::sync::Arc;
use std::task::{Context, Poll, Waker};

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

fn block_on<F: Future>(fut: F) -> F::Output {
    let mut fut = pin!(fut);
    let mut cx = Context::from_waker(Waker::noop());
    loop {
        if let Poll::Ready(out) = fut.as_mut().poll(&mut cx) {
            return out;
        }
        std::thread::yield_now();
    }
}

#[test]
fn vae_augment_config_formulas_denoising_and_clamping() {
    let (def, preset) = (VaeAugmentConfig::default(), VaeAugmentConfig::domain_generalization());
    assert!(!def.is_active() && preset.is_active());
    assert_serde_roundtrip(&preset);
    for bad in [
        VaeAugmentConfig { flip_lr_prob: 1.01, ..def.clone() },
        VaeAugmentConfig { brightness_jitter: f32::INFINITY, ..def.clone() },
        VaeAugmentConfig { contrast_jitter: 0.91, ..def.clone() },
        VaeAugmentConfig { color_temp_jitter: 0.51, ..def.clone() },
        VaeAugmentConfig { noise_std: f32::NAN, ..def.clone() },
    ] {
        assert!(
            bad.validate().is_err() && WorldVaeTrainConfig::default().with_augment(bad).validate().is_err()
        );
    }

    let x = rand_rgb([2, 3, 8, 8], 0.2, &mut Rng::seed(11));
    let (mut rng, state_before) = (Rng::seed(77), Rng::seed(77).state());
    let (inp, tgt) = augment_vae_pair(&x, &def, &mut rng).unwrap();
    assert_eq!((rng.state(), bits(&inp), bits(&tgt)), (state_before, bits(&x), bits(&x)));
    assert_all_err(
        [
            Tensor::zeros([0, 3, 8, 8]),
            Tensor::zeros([2, 4, 8, 8]),
            Tensor::from_vec(vec![128u8; 48], [1, 3, 4, 4]).unwrap(),
        ],
        |t| augment_vae_batch(&t, &preset, &mut rng),
    );
    let (af16, bf16) =
        augment_vae_pair(&x.to_dtype(DType::F16).unwrap(), &preset, &mut Rng::seed(9)).unwrap();
    assert_eq!((af16.dtype(), bf16.dtype()), (DType::F16, DType::F16));

    // Exact analytical flip + contrast/brightness/white-balance formula.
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
            for xi in 0..2 {
                let v = src[(lane * 3 + c) * 2 + if flipped { 1 - xi } else { xi }];
                expected[(lane * 3 + c) * 2 + xi] =
                    (wb[c] * (0.5 + c_gain * (v - 0.5) + b_shift)).clamp(0.0, 1.0);
            }
        }
    }
    let (got_in, got_tgt) = augment_vae_pair(&mixed_in, &full, &mut Rng::seed(808)).unwrap();
    assert_eq!(bits(&got_in), bits(&got_tgt));
    assert_slice_close(&f32s(&got_tgt), &expected, 1e-6, 0.0, "mixed flip+affine");

    // Denoising input/target separation, determinism, noise stats & clamping.
    let batch = rand_rgb([4, 3, 16, 16], 0.2, &mut Rng::seed(2026));
    let (in_a, tgt_a) = augment_vae_pair(&batch, &preset, &mut Rng::seed(42)).unwrap();
    let (in_clean, tgt_clean) =
        augment_vae_pair(&batch, &VaeAugmentConfig { noise_std: 0.0, ..preset.clone() }, &mut Rng::seed(42))
            .unwrap();
    let batch_single = augment_vae_batch(&batch, &preset, &mut Rng::seed(42)).unwrap();
    assert!(
        bits(&batch_single) == bits(&in_a)
            && bits(&tgt_a) == bits(&tgt_clean)
            && bits(&in_clean) == bits(&tgt_clean)
            && bits(&in_a) != bits(&tgt_a)
    );
    assert_in_range(&in_a, 0.0, 1.0, "in_a");
    assert!(max_abs_diff(&in_a, &tgt_a) <= 1.732_050_8_f32 * preset.noise_std + 1e-5);

    let gray = Tensor::full([4, 3, 32, 32], 0.5);
    let (ni, nt) =
        augment_vae_pair(&gray, &VaeAugmentConfig { noise_std: 0.05, ..def }, &mut Rng::seed(314)).unwrap();
    assert_eq!(bits(&nt), bits(&gray));
    let (mean, std) = sample_stats_f64(&f32s(&ni));
    assert!((mean - 0.5).abs() < 3e-3 && (std - 0.05).abs() < 3e-3, "mean={mean}, std={std}");
}

#[test]
fn vae_trainer_domain_aug_and_domain_shift_eval() {
    let dir = TestDir::new("world-vae-domain-aug");
    let train_ds: Arc<dyn WorldDataset> = arena_ds(2, 4, 32, 51);
    let val_ds: Arc<dyn WorldDataset> = record_env_dataset("arena", 32, 1, 3, 52, Split::Val);
    let base_cfg = WorldVaeTrainConfig {
        batch_size: 4,
        lr0: 3e-3,
        seed: 707,
        calibrate_latent_scale: true,
        calibrate_max_batches: 0,
        save_dir: Some(dir.join("base")),
        ..tiny_vae_train_cfg(2)
    };
    let aug_cfg = WorldVaeTrainConfig {
        save_dir: Some(dir.join("aug")),
        ..base_cfg.clone().with_augment(VaeAugmentConfig::domain_generalization())
    };
    let mut tr_base = WorldVaeTrainer::new(base_cfg, train_ds.clone(), Some(val_ds.clone())).unwrap();
    let mut tr_aug = WorldVaeTrainer::new(aug_cfg, train_ds, Some(val_ds.clone())).unwrap();
    assert_eq!(tr_aug.evaluate(&val_ds).unwrap().to_bits(), tr_base.evaluate(&val_ds).unwrap().to_bits());
    let (_, sa) = (tr_base.train().unwrap(), tr_aug.train().unwrap());
    assert!(sa.final_train_loss.is_finite() && sa.best_val_psnr.is_some_and(f32::is_finite));
    assert_ne!(
        state_bits(&load_world_vae(dir.join("aug/weights/vae_best.folo")).unwrap().0),
        state_bits(&load_world_vae(dir.join("base/weights/vae_best.folo")).unwrap().0)
    );

    // Domain shift evaluation: determinism, sync/async parity, zero-VAE analytical PSNR/MAE & errors.
    let vcfg = tiny_vae_cfg(4, 4);
    let vae = WorldVae::new(vcfg.clone(), &mut Rng::seed(909)).unwrap();
    let frames = rand_rgb([3, 3, 16, 16], 0.2, &mut Rng::seed(910));
    let m1 = evaluate_vae_domain_shift(&vae, &frames).unwrap();
    assert_eq!(m1, block_on(evaluate_vae_domain_shift_async(&vae, &frames)).unwrap());
    assert_serde_roundtrip(&m1);
    assert!(
        (0.0..=100.0).contains(&m1.clean_psnr)
            && (0.0..=100.0).contains(&m1.shifted_psnr)
            && (0.0..=1.0).contains(&m1.clean_mae)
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
    let m_q = evaluate_vae_domain_shift(&zero_vae, &Tensor::full([1, 3, 16, 16], 0.25)).unwrap();
    assert_abs_lt(m_q.clean_psnr, 12.041_2, 1e-3, "quarter psnr");
    assert_abs_lt(m_q.clean_mae, 0.25, 1e-5, "quarter mae");

    let mut cpu_f16_vae = WorldVae::new(vcfg, &mut Rng::seed(909)).unwrap();
    cpu_f16_vae.to_dtype(DType::F16).unwrap();
    assert!(evaluate_vae_domain_shift(&cpu_f16_vae, &frames).unwrap_err().to_string().contains("F32"));
    assert_all_err([Tensor::zeros([1, 3, 10, 10]), Tensor::zeros([0, 3, 16, 16])], |t| {
        evaluate_vae_domain_shift(&vae, &t)
    });
    assert_all_err([f32::NAN, -0.25, 1.25], |v| {
        let mut bad_v = f32s(&frames);
        bad_v[0] = v;
        evaluate_vae_domain_shift(&vae, &Tensor::from_vec(bad_v, [3, 3, 16, 16]).unwrap())
    });
}

#[test]
fn gpu_vae_augment_and_domain_shift_parity() {
    let Some(dev) = gpu() else { return };
    let x_cpu = rand_rgb([4, 3, 16, 16], 0.2, &mut Rng::seed(4040));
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
    let gpu_vae = prep_gpu(WorldVae::new(vcfg, &mut Rng::seed(66)).unwrap(), dev, DType::F32, false);
    let (mc, mg) = (
        evaluate_vae_domain_shift(&cpu_vae, &x_cpu).unwrap(),
        evaluate_vae_domain_shift(&gpu_vae, &x_gpu).unwrap(),
    );
    assert_eq!(mg, block_on(evaluate_vae_domain_shift_async(&gpu_vae, &x_gpu)).unwrap());
    assert_abs_lt(mc.clean_psnr, mg.clean_psnr, 5e-2, "clean psnr");
    assert_abs_lt(mc.shifted_psnr, mg.shifted_psnr, 5e-2, "shifted psnr");
    assert_abs_lt(mc.clean_mae, mg.clean_mae, 2e-3, "clean mae");
    assert_abs_lt(mc.shifted_mae, mg.shifted_mae, 2e-3, "shifted mae");
    assert!(mg == evaluate_vae_domain_shift(&gpu_vae, &x_cpu).unwrap() && x_cpu.device() == Device::Cpu);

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
