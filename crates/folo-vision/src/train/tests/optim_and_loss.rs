//! Optimizer gradient-finiteness guards, focal classification bias priors, PC-PEMA warmup decay, and
//! Wise-IoU v3 separate `o2o` EMA persistence tests.

use folo_nn::Module;
use folo_test_support::TestDir;

use super::super::*;
use super::{gpu_device_or_skip, micro, micro_on, rewrite_checkpoint_meta, small_cfg, synthetic_data};

fn assert_nonfinite_step_skipped(
    t: &mut Trainer,
    make_loss: impl FnOnce(&[folo_core::Tensor]) -> folo_core::Tensor,
) {
    let params = t.model.parameters();
    let bits = |ps: &[folo_core::Tensor]| -> Vec<Vec<u32>> {
        ps.iter().map(|p| p.to_vec::<f32>().unwrap().into_iter().map(f32::to_bits).collect()).collect()
    };
    let (before, state) =
        (bits(&params), (t.opt.step_count(), t.sched.step(), t.ema.as_ref().map(|e| e.updates())));
    t.acc.add_owned(make_loss(&params).backward().unwrap()).unwrap();
    t.optimizer_step(0, 0).unwrap();
    assert_eq!((t.opt.step_count(), t.sched.step(), t.ema.as_ref().map(|e| e.updates())), state);
    assert_eq!(bits(&params), before);
}

#[test]
fn cpu_optimizer_step_skips_nonfinite_grads() {
    let mut t = micro(1, 100, TrainOptions::default());
    assert!(t.cfg.clip_grad_norm > 0.0);
    assert_nonfinite_step_skipped(&mut t, |ps| {
        let a = ps[0].mul(&folo_core::Tensor::full(ps[0].dims(), f32::INFINITY)).unwrap().sum_all().unwrap();
        let b = ps[1].mul(&folo_core::Tensor::full(ps[1].dims(), 1.0e30f32)).unwrap().sum_all().unwrap();
        a.add(&b).unwrap()
    });
    let mut t = micro(1, 100, TrainOptions::default());
    t.cfg.clip_grad_norm = 0.0;
    assert_nonfinite_step_skipped(&mut t, |ps| {
        ps[0].mul(&folo_core::Tensor::full(ps[0].dims(), f32::NAN)).unwrap().sum_all().unwrap()
    });
}

#[test]
fn gpu_non_amp_optimizer_step_skips_nonfinite_grad() {
    let Some(dev) = gpu_device_or_skip() else { return };
    for clip in [10.0, 0.0] {
        let mut t = micro_on("gpu:0", 1, 100, TrainOptions::default());
        assert!(t.scaler.is_none());
        t.cfg.clip_grad_norm = clip;
        assert_nonfinite_step_skipped(&mut t, |ps| {
            let g = folo_core::Tensor::full(ps[0].dims(), f32::INFINITY).to_device(dev).unwrap();
            ps[0].mul(&g).unwrap().sum_all().unwrap()
        });
    }
}

#[test]
fn vfl_and_qfl_initialize_focal_bias_prior() {
    use crate::loss::{ClsLossKind, LossConfig};
    const FOCAL_PRIOR: f32 = -4.595_12;
    const V1: [(&str, u32); 6] = [
        ("head.cls.p3.out.bias", 8),
        ("head.cls.p4.out.bias", 16),
        ("head.cls.p5.out.bias", 32),
        ("head.o2o.cls.p3.out.bias", 8),
        ("head.o2o.cls.p4.out.bias", 16),
        ("head.o2o.cls.p5.out.bias", 32),
    ];
    const V2: [(&str, u32); 6] = [
        ("head.cls.p3.out.bias", 8),
        ("head.cls.p4.out.bias", 16),
        ("head.cls.p5.out.bias", 32),
        ("head.o2o.p3.cls.out.bias", 8),
        ("head.o2o.p4.cls.out.bias", 16),
        ("head.o2o.p5.cls.out.bias", 32),
    ];
    let make_data = |cls: &[&str]| synthetic_data(4, cls, 7, 0.5);
    let make_cfg = |arch: &str, loss: LossConfig| TrainConfig {
        arch: arch.into(),
        head: crate::model::HeadMode::O2o,
        nbs: 64,
        loss,
        ..small_cfg(OptimizerChoice::Auto)
    };
    let assert_biases = |t: &Trainer, table: &[(&str, u32)], want_fn: &dyn Fn(u32) -> f32| {
        let params: std::collections::HashMap<_, _> = t.detector().named_parameters().into_iter().collect();
        for &(name, s) in table {
            let want = want_fn(s);
            assert!(
                params[name].to_vec::<f32>().unwrap().iter().all(|v| (v - want).abs() < 1e-5),
                "`{name}`"
            );
        }
    };
    let vfl_loss = LossConfig { cls_loss: ClsLossKind::Vfl, vfl_gamma: 2.0, ..LossConfig::default() };
    let qfl_loss = LossConfig { cls_loss: ClsLossKind::Qfl, qfl_beta: 2.0, ..LossConfig::default() };
    for (arch, loss, focal) in [
        ("folo-n", vfl_loss, true),
        ("folo2-n", vfl_loss, true),
        ("folo-n", qfl_loss, true),
        ("folo2-n", qfl_loss, true),
        ("folo-n", LossConfig { cls_loss: ClsLossKind::Vfl, vfl_gamma: 0.0, ..LossConfig::default() }, false),
        ("folo-n", LossConfig { cls_loss: ClsLossKind::Qfl, qfl_beta: 0.0, ..LossConfig::default() }, false),
        ("folo-n", LossConfig::default(), false),
    ] {
        let t = Trainer::new(make_cfg(arch, loss), make_data(&["circle", "square"]), TrainOptions::default())
            .unwrap();
        assert_biases(&t, if arch == "folo2-n" { &V2 } else { &V1 }, &|s| {
            if focal { FOCAL_PRIOR } else { folo_nn::init::cls_bias_prior(2, s) }
        });
    }

    let dir = TestDir::new("focal-bias-transfer");
    let (src_w, ckpt, vfl_cfg) = (dir.join("src.folo"), dir.join("last.folo"), make_cfg("folo-n", vfl_loss));
    let set_v1 = |t: &Trainer, val: f32| {
        for &(name, _) in &V1 {
            let p = t.detector().named_parameters().into_iter().find(|(n, _)| n == name).unwrap().1;
            folo_nn::init::constant_(&p, val).unwrap();
        }
    };
    let src =
        Trainer::new(vfl_cfg.clone(), make_data(&["circle", "square"]), TrainOptions::default()).unwrap();
    set_v1(&src, -1.25);
    folo_nn::io::save_weights(&src_w, &src.detector().metadata().unwrap(), src.detector()).unwrap();

    for (cls, want) in
        [(&["circle", "square", "triangle"][..], FOCAL_PRIOR), (&["circle", "square"][..], -1.25)]
    {
        let opts = TrainOptions { weights: Some(src_w.clone()), ..TrainOptions::default() };
        assert_biases(&Trainer::new(vfl_cfg.clone(), make_data(cls), opts).unwrap(), &V1, &|_| want);
    }
    let t_ck = Trainer::new(vfl_cfg, make_data(&["circle", "square"]), TrainOptions::default()).unwrap();
    set_v1(&t_ck, -2.5);
    t_ck.save_checkpoint(&ckpt).unwrap();
    let t_res = Trainer::resume(
        &ckpt,
        make_data(&["circle", "square"]),
        TrainOptions::default(),
        ResumeOverrides::default(),
    )
    .unwrap();
    assert_biases(&t_res, &V1, &|_| -2.5);
}

#[test]
fn pc_pema_uses_warmup_effective_lf() {
    let cfg = TrainConfig {
        epochs: 10,
        lr0: 0.1,
        warmup_epochs: 3.0,
        ema_mode: folo_nn::EmaMode::Power,
        ..small_cfg(OptimizerChoice::Adamw)
    };
    let mut t = Trainer::new(cfg, synthetic_data(8, &["circle", "square"], 9, 0.25), TrainOptions::default())
        .unwrap();
    let power = t.ema.as_ref().unwrap().contract().power.expect("PC-PEMA config");
    assert!(t.sched.warmup_iters() > 2);
    let p0 = t.model.parameters()[0].clone();
    let step_once = |tr: &mut Trainer| {
        let g = p0
            .mul(&folo_core::Tensor::full(p0.dims(), 0.25f32))
            .unwrap()
            .sum_all()
            .unwrap()
            .backward()
            .unwrap();
        tr.acc.add_owned(g).unwrap();
        tr.optimizer_step(0, 0).unwrap();
    };
    step_once(&mut t);
    let ema_1 = t.ema.as_ref().unwrap().module().parameters()[0].to_vec::<f32>().unwrap();
    let (lf_raw, lf_eff) = (t.sched.lf(1), t.sched.effective_lf(1));
    assert!(lf_eff < lf_raw * 0.5);
    step_once(&mut t);
    let live_2 = p0.to_vec::<f32>().unwrap();
    let ema_2 = t.ema.as_ref().unwrap().module().parameters()[0].to_vec::<f32>().unwrap();
    let (d_eff, d_raw) = (power.decay_at(2, lf_eff) as f32, power.decay_at(2, lf_raw) as f32);
    assert!(d_eff < d_raw);
    let mut saw_diff = false;
    for ((&prev, &live), &got) in ema_1.iter().zip(&live_2).zip(&ema_2) {
        let (we, wr) = (d_eff * prev + (1.0 - d_eff) * live, d_raw * prev + (1.0 - d_raw) * live);
        assert!((got - we).abs() < 1e-6);
        if (we - wr).abs() > 1e-6 {
            assert!((got - wr).abs() > 1e-6);
            saw_diff = true;
        }
    }
    assert!(saw_diff);
}

#[test]
fn wiou_v3_o2o_tracks_independent_ema_and_round_trips_checkpoint() {
    use crate::loss::{BoxLossKind, LossConfig};
    let make_data = || synthetic_data(6, &["circle", "square"], 21, 0.34);
    let cfg = TrainConfig {
        head: crate::model::HeadMode::O2o,
        lr0: 0.002,
        loss: LossConfig { box_loss: BoxLossKind::WiouV3, wiou_momentum: 0.2, ..LossConfig::default() },
        ..small_cfg(OptimizerChoice::Adamw)
    };
    let dir = TestDir::new("wiou-o2o-ema");
    let mut t = Trainer::new(cfg.clone(), make_data(), TrainOptions::default()).unwrap();
    assert_eq!((t.wiou_iou_mean, t.wiou_iou_mean_o2o), (1.0, 1.0));
    t.train_epoch(0, &mut super::super::epoch::Clock::default()).unwrap();
    t.epoch = 1;
    assert!(t.wiou_iou_mean.is_finite() && t.wiou_iou_mean > 0.0 && t.wiou_iou_mean != 1.0);
    assert!(t.wiou_iou_mean_o2o.is_finite() && t.wiou_iou_mean_o2o > 0.0 && t.wiou_iou_mean_o2o != 1.0);
    assert_ne!(t.wiou_iou_mean.to_bits(), t.wiou_iou_mean_o2o.to_bits());

    let (ckpt, legacy_ckpt, o2m_ckpt) =
        (dir.join("last.folo"), dir.join("legacy.folo"), dir.join("o2m.folo"));
    t.save_checkpoint(&ckpt).unwrap();
    let f = folo_nn::io::ModelFile::open(&ckpt).unwrap();
    assert!(
        f.metadata().extra.contains_key(WIOU_IOU_MEAN_KEY)
            && f.metadata().extra.contains_key(WIOU_IOU_MEAN_O2O_KEY)
    );
    drop(f);
    let res =
        Trainer::resume(&ckpt, make_data(), TrainOptions::default(), ResumeOverrides::default()).unwrap();
    assert_eq!(
        (res.wiou_iou_mean.to_bits(), res.wiou_iou_mean_o2o.to_bits()),
        (t.wiou_iou_mean.to_bits(), t.wiou_iou_mean_o2o.to_bits())
    );
    rewrite_checkpoint_meta(&ckpt, &legacy_ckpt, |_, hdr| {
        hdr.remove(WIOU_IOU_MEAN_O2O_KEY);
    });
    let lres =
        Trainer::resume(&legacy_ckpt, make_data(), TrainOptions::default(), ResumeOverrides::default())
            .unwrap();
    assert_eq!(
        (lres.wiou_iou_mean.to_bits(), lres.wiou_iou_mean_o2o.to_bits()),
        (t.wiou_iou_mean.to_bits(), t.wiou_iou_mean.to_bits())
    );
    Trainer::new(
        TrainConfig { head: crate::model::HeadMode::O2m, ..cfg },
        make_data(),
        TrainOptions::default(),
    )
    .unwrap()
    .save_checkpoint(&o2m_ckpt)
    .unwrap();
    let fo = folo_nn::io::ModelFile::open(&o2m_ckpt).unwrap();
    assert!(
        fo.metadata().extra.contains_key(WIOU_IOU_MEAN_KEY)
            && !fo.metadata().extra.contains_key(WIOU_IOU_MEAN_O2O_KEY)
    );
}
