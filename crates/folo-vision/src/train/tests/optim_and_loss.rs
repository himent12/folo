//! Optimizer gradient-finiteness guards, focal classification bias priors, PC-PEMA warmup decay, and
//! Wise-IoU v3 separate `o2o` EMA persistence tests.

use std::sync::Arc;

use folo_nn::Module;

use super::super::*;
use super::{micro, micro_on};

#[test]
fn cpu_optimizer_step_skips_when_grad_norm_is_nonfinite() {
    let mut t = micro(1, 100, TrainOptions::default());
    assert!(t.cfg.clip_grad_norm > 0.0);
    let params = t.model.parameters();
    let p_inf = &params[0];
    let p_huge = &params[1];
    let before: Vec<Vec<u32>> =
        params.iter().map(|p| p.to_vec::<f32>().unwrap().into_iter().map(f32::to_bits).collect()).collect();
    let step_before = t.opt.step_count();
    let sched_before = t.sched.step();
    let ema_before = t.ema.as_ref().map(|e| e.updates());

    // Inject +Inf on one parameter and a huge finite gradient (1e30) on another via backward.
    let g_inf = folo_core::Tensor::full(p_inf.dims(), f32::INFINITY);
    let g_huge = folo_core::Tensor::full(p_huge.dims(), 1.0e30f32);
    let loss = p_inf
        .mul(&g_inf)
        .unwrap()
        .sum_all()
        .unwrap()
        .add(&p_huge.mul(&g_huge).unwrap().sum_all().unwrap())
        .unwrap();
    let grads = loss.backward().unwrap();
    t.acc.add_owned(grads).unwrap();

    t.optimizer_step(0, 0).unwrap();

    assert_eq!(t.opt.step_count(), step_before, "optimizer must not step on non-finite grad norm");
    assert_eq!(t.sched.step(), sched_before, "schedule must not advance on skipped step");
    assert_eq!(t.ema.as_ref().map(|e| e.updates()), ema_before, "EMA must not update on skipped step");
    for (p, want) in params.iter().zip(before) {
        let got: Vec<u32> = p.to_vec::<f32>().unwrap().into_iter().map(f32::to_bits).collect();
        assert_eq!(got, want, "parameter was mutated despite non-finite gradient norm");
    }
}

#[test]
fn cpu_optimizer_step_skips_nonfinite_grad_when_clip_disabled() {
    let mut t = micro(1, 100, TrainOptions::default());
    t.cfg.clip_grad_norm = 0.0;
    let params = t.model.parameters();
    let p_nan = &params[0];
    let before: Vec<Vec<u32>> =
        params.iter().map(|p| p.to_vec::<f32>().unwrap().into_iter().map(f32::to_bits).collect()).collect();
    let (step_before, sched_before, ema_before) =
        (t.opt.step_count(), t.sched.step(), t.ema.as_ref().map(|e| e.updates()));

    let g_nan = folo_core::Tensor::full(p_nan.dims(), f32::NAN);
    let grads = p_nan.mul(&g_nan).unwrap().sum_all().unwrap().backward().unwrap();
    t.acc.add_owned(grads).unwrap();

    t.optimizer_step(0, 0).unwrap();

    assert_eq!(t.opt.step_count(), step_before);
    assert_eq!(t.sched.step(), sched_before);
    assert_eq!(t.ema.as_ref().map(|e| e.updates()), ema_before);
    for (p, want) in params.iter().zip(before) {
        let got: Vec<u32> = p.to_vec::<f32>().unwrap().into_iter().map(f32::to_bits).collect();
        assert_eq!(got, want, "parameter was mutated despite non-finite gradient with clip_grad_norm = 0");
    }
}

#[test]
fn gpu_non_amp_optimizer_step_skips_nonfinite_grad() {
    let ctx = match folo_gpu::GpuContext::shared() {
        Ok(c) => c,
        Err(e) => return eprintln!("note: skipping GPU non-AMP test, no adapter: {e}"),
    };
    if ctx.summary().device_type == "Cpu" && std::env::var("FOLO_GPU_TEST_SOFTWARE").is_err() {
        return eprintln!("note: skipping GPU non-AMP test on software adapter {}", ctx.summary().name);
    }
    let dev = folo_gpu::init().unwrap();
    for clip in [10.0, 0.0] {
        let mut t = micro_on("gpu:0", 1, 100, TrainOptions::default());
        assert!(t.scaler.is_none(), "must exercise non-AMP GPU path");
        t.cfg.clip_grad_norm = clip;
        let params = t.model.parameters();
        let p_inf = &params[0];
        let before: Vec<Vec<u32>> = params
            .iter()
            .map(|p| p.to_vec::<f32>().unwrap().into_iter().map(f32::to_bits).collect())
            .collect();
        let (step_before, sched_before, ema_before) =
            (t.opt.step_count(), t.sched.step(), t.ema.as_ref().map(|e| e.updates()));

        let g_inf = folo_core::Tensor::full(p_inf.dims(), f32::INFINITY).to_device(dev).unwrap();
        let grads = p_inf.mul(&g_inf).unwrap().sum_all().unwrap().backward().unwrap();
        t.acc.add_owned(grads).unwrap();

        t.optimizer_step(0, 0).unwrap();

        assert_eq!(t.opt.step_count(), step_before, "clip={clip}: optimizer must skip non-finite GPU grad");
        assert_eq!(t.sched.step(), sched_before, "clip={clip}: schedule must not advance");
        assert_eq!(t.ema.as_ref().map(|e| e.updates()), ema_before, "clip={clip}: EMA must not update");
        for (p, want) in params.iter().zip(before) {
            let got: Vec<u32> = p.to_vec::<f32>().unwrap().into_iter().map(f32::to_bits).collect();
            assert_eq!(got, want, "clip={clip}: GPU parameter was poisoned by non-finite grad");
        }
    }
}

#[test]
fn vfl_and_qfl_initialize_focal_bias_prior() {
    use crate::loss::{ClsLossKind, LossConfig};
    use folo_data::synthetic::{SyntheticConfig, SyntheticDataset};

    let make_data = |classes: &[&str]| {
        let shapes = SyntheticConfig {
            images: 4,
            classes: classes.iter().map(|s| (*s).into()).collect(),
            imgsz: 64,
            seed: 7,
            val_fraction: 0.5,
            ..SyntheticConfig::default()
        };
        let split = |s| Arc::new(SyntheticDataset::new(shapes.clone(), s).unwrap());
        TrainData {
            train: split(folo_data::Split::Train),
            val: split(folo_data::Split::Val),
            classes: shapes.classes,
        }
    };
    const FOCAL_PRIOR: f32 = -4.595_12;
    const V1_CLS_BIASES: [(&str, u32); 6] = [
        ("head.cls.p3.out.bias", 8),
        ("head.cls.p4.out.bias", 16),
        ("head.cls.p5.out.bias", 32),
        ("head.o2o.cls.p3.out.bias", 8),
        ("head.o2o.cls.p4.out.bias", 16),
        ("head.o2o.cls.p5.out.bias", 32),
    ];
    const V2_CLS_BIASES: [(&str, u32); 6] = [
        ("head.cls.p3.out.bias", 8),
        ("head.cls.p4.out.bias", 16),
        ("head.cls.p5.out.bias", 32),
        ("head.o2o.p3.cls.out.bias", 8),
        ("head.o2o.p4.cls.out.bias", 16),
        ("head.o2o.p5.cls.out.bias", 32),
    ];
    let cases = [
        ("folo-n", LossConfig { cls_loss: ClsLossKind::Vfl, vfl_gamma: 2.0, ..LossConfig::default() }, true),
        ("folo2-n", LossConfig { cls_loss: ClsLossKind::Vfl, vfl_gamma: 2.0, ..LossConfig::default() }, true),
        ("folo-n", LossConfig { cls_loss: ClsLossKind::Qfl, qfl_beta: 2.0, ..LossConfig::default() }, true),
        ("folo2-n", LossConfig { cls_loss: ClsLossKind::Qfl, qfl_beta: 2.0, ..LossConfig::default() }, true),
        ("folo-n", LossConfig { cls_loss: ClsLossKind::Vfl, vfl_gamma: 0.0, ..LossConfig::default() }, false),
        ("folo-n", LossConfig { cls_loss: ClsLossKind::Qfl, qfl_beta: 0.0, ..LossConfig::default() }, false),
        ("folo-n", LossConfig::default(), false),
    ];
    for (arch, loss, expect_focal) in cases {
        let cfg = TrainConfig {
            arch: arch.into(),
            head: crate::model::HeadMode::O2o,
            epochs: 1,
            batch: 2,
            imgsz: 64,
            device: "cpu".into(),
            workers: 0,
            loss,
            augment: folo_data::AugmentConfig::none(),
            ..TrainConfig::default()
        };
        let t = Trainer::new(cfg, make_data(&["circle", "square"]), TrainOptions::default()).unwrap();
        let params: std::collections::HashMap<_, _> = t.detector().named_parameters().into_iter().collect();
        let expected = if arch == "folo2-n" { &V2_CLS_BIASES } else { &V1_CLS_BIASES };
        for &(name, stride) in expected {
            let vals = params
                .get(name)
                .unwrap_or_else(|| panic!("{arch}: missing `{name}`"))
                .to_vec::<f32>()
                .unwrap();
            let want = if expect_focal { FOCAL_PRIOR } else { folo_nn::init::cls_bias_prior(2, stride) };
            assert!(
                vals.iter().all(|v| (v - want).abs() < 1e-5),
                "{arch} {loss:?} `{name}` expected {want}, got {vals:?}"
            );
        }
    }

    // Cross-class `--weights` transfer keeps focal bias prior on skipped cls heads; same-class transfer and
    // checkpoint resume preserve the loaded/saved bias values.
    let dir = folo_test_support::TestDir::new("focal-bias-transfer");
    let src_w = dir.join("src.folo");
    let mut base_cfg = TrainConfig {
        arch: "folo-n".into(),
        head: crate::model::HeadMode::O2o,
        epochs: 2,
        batch: 2,
        imgsz: 64,
        device: "cpu".into(),
        workers: 0,
        loss: LossConfig { cls_loss: ClsLossKind::Vfl, vfl_gamma: 2.0, ..LossConfig::default() },
        augment: folo_data::AugmentConfig::none(),
        ..TrainConfig::default()
    };
    let src =
        Trainer::new(base_cfg.clone(), make_data(&["circle", "square"]), TrainOptions::default()).unwrap();
    for &(name, _) in &V1_CLS_BIASES {
        let p = src.detector().named_parameters().into_iter().find(|(n, _)| n == name).unwrap().1;
        folo_nn::init::constant_(&p, -1.25).unwrap();
    }
    folo_nn::io::save_weights(&src_w, &src.detector().metadata().unwrap(), src.detector()).unwrap();

    // Cross-class transfer (3 classes vs 2): cls head is skipped and keeps FOCAL_PRIOR.
    let t_x = Trainer::new(
        base_cfg.clone(),
        make_data(&["circle", "square", "triangle"]),
        TrainOptions { weights: Some(src_w.clone()), ..TrainOptions::default() },
    )
    .unwrap();
    for &(name, _) in &V1_CLS_BIASES {
        let p = t_x.detector().named_parameters().into_iter().find(|(n, _)| n == name).unwrap().1;
        assert!(p.to_vec::<f32>().unwrap().iter().all(|v| (v - FOCAL_PRIOR).abs() < 1e-5));
    }

    // Same-class transfer: loaded -1.25 overwrites FOCAL_PRIOR.
    let t_same = Trainer::new(
        base_cfg.clone(),
        make_data(&["circle", "square"]),
        TrainOptions { weights: Some(src_w), ..TrainOptions::default() },
    )
    .unwrap();
    for &(name, _) in &V1_CLS_BIASES {
        let p = t_same.detector().named_parameters().into_iter().find(|(n, _)| n == name).unwrap().1;
        assert!(p.to_vec::<f32>().unwrap().iter().all(|v| (v + 1.25).abs() < 1e-5));
    }

    // Checkpoint resume keeps saved cls biases untouched.
    let ckpt = dir.join("last.folo");
    base_cfg.epochs = 2;
    let t_ck = Trainer::new(base_cfg, make_data(&["circle", "square"]), TrainOptions::default()).unwrap();
    for &(name, _) in &V1_CLS_BIASES {
        let p = t_ck.detector().named_parameters().into_iter().find(|(n, _)| n == name).unwrap().1;
        folo_nn::init::constant_(&p, -2.5).unwrap();
    }
    t_ck.save_checkpoint(&ckpt).unwrap();
    let t_res = Trainer::resume(
        &ckpt,
        make_data(&["circle", "square"]),
        TrainOptions::default(),
        ResumeOverrides::default(),
    )
    .unwrap();
    for &(name, _) in &V1_CLS_BIASES {
        let p = t_res.detector().named_parameters().into_iter().find(|(n, _)| n == name).unwrap().1;
        assert!(p.to_vec::<f32>().unwrap().iter().all(|v| (v + 2.5).abs() < 1e-5));
    }
}

#[test]
fn pc_pema_uses_warmup_effective_lf() {
    use folo_data::synthetic::{SyntheticConfig, SyntheticDataset};
    let shapes = SyntheticConfig {
        images: 8,
        classes: vec!["circle".into(), "square".into()],
        imgsz: 64,
        seed: 9,
        val_fraction: 0.25,
        ..SyntheticConfig::default()
    };
    let split = |s| Arc::new(SyntheticDataset::new(shapes.clone(), s).unwrap());
    let data = TrainData {
        train: split(folo_data::Split::Train),
        val: split(folo_data::Split::Val),
        classes: shapes.classes.clone(),
    };
    let cfg = TrainConfig {
        epochs: 10,
        batch: 2,
        nbs: 2,
        imgsz: 64,
        device: "cpu".into(),
        optimizer: OptimizerChoice::Adamw,
        lr0: 0.1,
        warmup_epochs: 3.0,
        ema_mode: folo_nn::EmaMode::Power,
        workers: 0,
        augment: folo_data::AugmentConfig::none(),
        ..TrainConfig::default()
    };
    let mut t = Trainer::new(cfg, data, TrainOptions::default()).unwrap();
    let power = t.ema.as_ref().unwrap().contract().power.expect("PC-PEMA config");
    assert!(t.sched.warmup_iters() > 2);

    // Run two warmup optimizer steps on a single parameter: step 0 has u = 1 (decay = 0, shadow copies model);
    // step 1 has u = 2 (decay > 0) while still inside warmup, so shadow must match `effective_lf(1)`, not `lf(1)`.
    let p0 = t.model.parameters()[0].clone();
    let step_once = |tr: &mut Trainer, p: &folo_core::Tensor| {
        let g = folo_core::Tensor::full(p.dims(), 0.25f32);
        let grads = p.mul(&g).unwrap().sum_all().unwrap().backward().unwrap();
        tr.acc.add_owned(grads).unwrap();
        tr.optimizer_step(0, 0).unwrap();
    };
    step_once(&mut t, &p0);
    let ema_after_1 = t.ema.as_ref().unwrap().module().parameters()[0].to_vec::<f32>().unwrap();
    let lf_raw = t.sched.lf(1);
    let lf_eff = t.sched.effective_lf(1);
    assert!(lf_eff < lf_raw * 0.5);

    step_once(&mut t, &p0);
    let live_after_2 = p0.to_vec::<f32>().unwrap();
    let ema_after_2 = t.ema.as_ref().unwrap().module().parameters()[0].to_vec::<f32>().unwrap();
    let d_eff = power.decay_at(2, lf_eff) as f32;
    let d_raw = power.decay_at(2, lf_raw) as f32;
    assert!(d_eff < d_raw);
    let mut saw_diff = false;
    for ((&prev, &live), &got) in ema_after_1.iter().zip(&live_after_2).zip(&ema_after_2) {
        let want_eff = d_eff * prev + (1.0 - d_eff) * live;
        let want_raw = d_raw * prev + (1.0 - d_raw) * live;
        assert!((got - want_eff).abs() < 1e-6, "EMA shadow {got} must match effective_lf decay {want_eff}");
        if (want_eff - want_raw).abs() > 1e-6 {
            assert!((got - want_raw).abs() > 1e-6);
            saw_diff = true;
        }
    }
    assert!(saw_diff, "parameter must move on warmup step 2 so effective_lf vs lf decay is observable");
}

/// Wise-IoU v3 maintains separate running `L_IoU_bar` EMAs for `o2m` (`wiou_iou_mean`) and `o2o`
/// (`wiou_iou_mean_o2o`), persists both in checkpoints, restores both on resume, and defaults cleanly to `1.0`
/// for older checkpoints that lack `folo.wiou_iou_mean_o2o`.
#[test]
fn wiou_v3_o2o_tracks_independent_ema_and_round_trips_checkpoint() {
    use crate::loss::{BoxLossKind, LossConfig};
    use folo_data::synthetic::{SyntheticConfig, SyntheticDataset};
    use folo_test_support::TestDir;

    let shapes = SyntheticConfig {
        images: 6,
        classes: vec!["circle".into(), "square".into()],
        imgsz: 64,
        seed: 21,
        val_fraction: 0.34,
        ..SyntheticConfig::default()
    };
    let make_data = || {
        let split = |s| Arc::new(SyntheticDataset::new(shapes.clone(), s).unwrap());
        TrainData {
            train: split(folo_data::Split::Train),
            val: split(folo_data::Split::Val),
            classes: shapes.classes.clone(),
        }
    };
    let cfg = TrainConfig {
        arch: "folo-n".into(),
        head: crate::model::HeadMode::O2o,
        epochs: 2,
        batch: 2,
        nbs: 2,
        imgsz: 64,
        device: "cpu".into(),
        optimizer: OptimizerChoice::Adamw,
        lr0: 0.002,
        warmup_epochs: 0.0,
        workers: 0,
        loss: LossConfig { box_loss: BoxLossKind::WiouV3, wiou_momentum: 0.2, ..LossConfig::default() },
        augment: folo_data::AugmentConfig::none(),
        ..TrainConfig::default()
    };

    let dir = TestDir::new("wiou-o2o-ema");
    let mut t = Trainer::new(cfg.clone(), make_data(), TrainOptions::default()).unwrap();
    assert_eq!(t.wiou_iou_mean, 1.0);
    assert_eq!(t.wiou_iou_mean_o2o, 1.0);
    let mut clock = super::super::epoch::Clock::default();
    t.train_epoch(0, &mut clock).unwrap();
    t.epoch = 1;
    assert!(t.wiou_iou_mean.is_finite() && t.wiou_iou_mean > 0.0 && t.wiou_iou_mean != 1.0);
    assert!(t.wiou_iou_mean_o2o.is_finite() && t.wiou_iou_mean_o2o > 0.0 && t.wiou_iou_mean_o2o != 1.0);
    assert_ne!(
        t.wiou_iou_mean.to_bits(),
        t.wiou_iou_mean_o2o.to_bits(),
        "o2m and o2o WIoU v3 EMAs must evolve independently ({} vs {})",
        t.wiou_iou_mean,
        t.wiou_iou_mean_o2o
    );

    let ckpt = dir.join("last.folo");
    t.save_checkpoint(&ckpt).unwrap();
    let f = folo_nn::io::ModelFile::open(&ckpt).unwrap();
    assert!(f.metadata().extra.contains_key(WIOU_IOU_MEAN_KEY));
    assert!(f.metadata().extra.contains_key(WIOU_IOU_MEAN_O2O_KEY));

    let resumed =
        Trainer::resume(&ckpt, make_data(), TrainOptions::default(), ResumeOverrides::default()).unwrap();
    assert_eq!(resumed.wiou_iou_mean.to_bits(), t.wiou_iou_mean.to_bits());
    assert_eq!(resumed.wiou_iou_mean_o2o.to_bits(), t.wiou_iou_mean_o2o.to_bits());

    // Older checkpoint without `folo.wiou_iou_mean_o2o` seeds the o2o EMA from the restored shared EMA.
    let legacy_ckpt = dir.join("legacy-wiou.folo");
    let mut meta = f.metadata().clone();
    meta.extra.remove(WIOU_IOU_MEAN_O2O_KEY);
    let tensors: Vec<(String, folo_core::Tensor)> = f
        .names(folo_nn::io::Namespace::Model)
        .into_iter()
        .chain(f.names(folo_nn::io::Namespace::Ema))
        .chain(f.names(folo_nn::io::Namespace::Optim))
        .chain(f.names(folo_nn::io::Namespace::Sched))
        .map(|n| (n.to_string(), f.tensor(n).unwrap()))
        .collect();
    let hdr = meta.to_map();
    folo_nn::io::safetensors::write_file(&legacy_ckpt, Some(&hdr), &tensors).unwrap();
    drop(f);

    let legacy_res =
        Trainer::resume(&legacy_ckpt, make_data(), TrainOptions::default(), ResumeOverrides::default())
            .unwrap();
    assert_eq!(legacy_res.wiou_iou_mean.to_bits(), t.wiou_iou_mean.to_bits());
    assert_eq!(legacy_res.wiou_iou_mean_o2o.to_bits(), t.wiou_iou_mean.to_bits());

    // An o2m-only model does not emit `folo.wiou_iou_mean_o2o`.
    let o2m_cfg = TrainConfig { head: crate::model::HeadMode::O2m, ..cfg };
    let t_o2m = Trainer::new(o2m_cfg, make_data(), TrainOptions::default()).unwrap();
    let o2m_ckpt = dir.join("o2m.folo");
    t_o2m.save_checkpoint(&o2m_ckpt).unwrap();
    let f_o2m = folo_nn::io::ModelFile::open(&o2m_ckpt).unwrap();
    assert!(f_o2m.metadata().extra.contains_key(WIOU_IOU_MEAN_KEY));
    assert!(!f_o2m.metadata().extra.contains_key(WIOU_IOU_MEAN_O2O_KEY));
}
