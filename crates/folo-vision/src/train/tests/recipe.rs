//! Unit tests for LR schedules (WSD / OneCycle / CosineRestarts) + resume parity, FOLO v2 architecture
//! overrides (`v2_plus`, `v2_iou_head`, `v2_spd_stem`, `v2_fullpad`, `iou_loss_gain`), continuation-safe
//! transfer (`transfer_load_ema`, `transfer_bias_lr_cap`), and EMA BatchNorm recalibration.

use folo_nn::io::{ModelConfig, ModelFile};
use folo_nn::{BatchNorm2d, DecayKind, Module, RunningStats, WsdTail};
use folo_test_support::TestDir;

use super::super::*;
use super::{assert_bit_exact_resume, small_cfg, synthetic_data};

fn detector_bytes(det: &crate::model::Detector) -> Vec<(String, Vec<u8>)> {
    det.named_tensors()
        .into_iter()
        .map(|nt| (nt.name, nt.tensor.to_cpu_storage().unwrap().as_bytes().to_vec()))
        .collect()
}

fn detector_param_bytes(det: &crate::model::Detector) -> Vec<(String, Vec<u8>)> {
    det.named_parameters()
        .into_iter()
        .map(|(n, t)| (n, t.to_cpu_storage().unwrap().as_bytes().to_vec()))
        .collect()
}

#[test]
fn wsd_onecycle_and_cosine_restarts_build_and_resume_bit_exact() {
    let data = synthetic_data(6, &["circle", "square"], 23, 0.34);

    // 1. WSD (Warmup-Stable-Decay) with custom decay fraction and sqrt tail.
    let wsd_cfg = TrainConfig {
        epochs: 2,
        lr_schedule: LrScheduleKind::Wsd,
        wsd_decay_fraction: 0.25,
        wsd_tail: WsdTailKind::Sqrt,
        warmup_epochs: 0.5,
        ..small_cfg(OptimizerChoice::Musgd)
    };
    let res_wsd = assert_bit_exact_resume(wsd_cfg, data.clone(), "train-wsd-resume", |mid| {
        let c = mid.schedule().contract();
        assert_eq!(c.kind, DecayKind::Wsd);
        assert_eq!(c.decay_fraction, Some(0.25));
        assert_eq!(c.wsd_tail, Some(WsdTail::Sqrt));
    });
    assert_eq!(res_wsd.schedule().contract().kind, DecayKind::Wsd);
    assert_eq!(res_wsd.schedule().contract().wsd_tail, Some(WsdTail::Sqrt));

    // 2. OneCycle (warmup_iters must be 0 even with warmup_epochs > 0).
    let oc_cfg = TrainConfig {
        epochs: 2,
        lr_schedule: LrScheduleKind::OneCycle,
        warmup_epochs: 3.0,
        ..small_cfg(OptimizerChoice::Sgd)
    };
    let res_oc = assert_bit_exact_resume(oc_cfg, data.clone(), "train-onecycle-resume", |mid| {
        let c = mid.schedule().contract();
        assert_eq!(c.kind, DecayKind::OneCycle);
        assert_eq!(c.warmup_iters, 0);
        assert_eq!(c.one_cycle_pct_start, Some(folo_nn::DEFAULT_ONE_CYCLE_PCT_START));
        assert_eq!(c.one_cycle_div_factor, Some(folo_nn::DEFAULT_ONE_CYCLE_DIV_FACTOR));
    });
    assert_eq!(res_oc.schedule().contract().kind, DecayKind::OneCycle);

    // 3. CosineRestarts (SGDR) with explicit restarts_cycles.
    let sgdr_cfg = TrainConfig {
        epochs: 2,
        lr_schedule: LrScheduleKind::CosineRestarts,
        restarts_cycles: 2,
        warmup_epochs: 0.0,
        ..small_cfg(OptimizerChoice::Adamw)
    };
    let res_sgdr = assert_bit_exact_resume(sgdr_cfg, data, "train-sgdr-resume", |mid| {
        let c = mid.schedule().contract();
        assert_eq!(c.kind, DecayKind::CosineRestarts);
        assert_eq!(c.restart_mult, Some(1));
        assert!(c.restart_period.unwrap() >= 1);
    });
    assert_eq!(res_sgdr.schedule().contract().kind, DecayKind::CosineRestarts);
}

#[test]
fn v2_arch_overrides_and_iou_loss_gain_build_and_train() {
    let data = synthetic_data(4, &["circle", "square"], 31, 0.5);
    let mut cfg = TrainConfig::for_arch("folo2-n");
    (cfg.epochs, cfg.batch, cfg.nbs, cfg.imgsz, cfg.device, cfg.workers, cfg.warmup_epochs) =
        (1, 2, 2, 64, "cpu".into(), 0, 0.0);
    cfg.augment = folo_data::AugmentConfig::none();
    cfg.v2_plus = Some(true);
    cfg.v2_iou_head = Some(true);
    cfg.v2_spd_stem = Some(false);
    cfg.v2_fullpad = Some(false);
    cfg.iou_loss_gain = 1.5;

    let mut t = Trainer::new(cfg, data.clone(), TrainOptions::default()).unwrap();
    let v2c = t.model_v2().expect("folo2").config();
    assert!(v2c.plus && v2c.iou_head && !v2c.spd_stem && !v2c.fullpad);
    let ema_c = t.ema_model_v2().expect("ema folo2").config();
    assert_eq!(ema_c, v2c);

    let iou_before: Vec<(String, Vec<u8>)> = t
        .detector()
        .named_parameters()
        .into_iter()
        .filter(|(n, _)| n.contains("iou_out"))
        .map(|(n, p)| (n, p.to_cpu_storage().unwrap().as_bytes().to_vec()))
        .collect();
    assert!(!iou_before.is_empty(), "v2_iou_head=Some(true) must create iou_out params");

    let summary = t.run().unwrap();
    assert_eq!(summary.epochs_completed, 1);
    assert!(summary.epochs[0].train_loss.total.is_finite());

    // Transfer from a base v2 checkpoint (iou_head = false) while enabling v2_iou_head = Some(true).
    let dir = TestDir::new("v2-override-transfer");
    let base_ckpt = dir.join("base.folo");
    let mut base_cfg = TrainConfig::for_arch("folo2-n");
    (base_cfg.epochs, base_cfg.batch, base_cfg.nbs, base_cfg.imgsz, base_cfg.device, base_cfg.workers) =
        (1, 2, 2, 64, "cpu".into(), 0);
    base_cfg.augment = folo_data::AugmentConfig::none();
    let base_t = Trainer::new(base_cfg, data.clone(), TrainOptions::default()).unwrap();
    assert!(!base_t.model_v2().unwrap().config().iou_head);
    base_t.save_checkpoint(&base_ckpt).unwrap();

    let mut xfer_cfg = TrainConfig::for_arch("folo2-n");
    (xfer_cfg.epochs, xfer_cfg.batch, xfer_cfg.nbs, xfer_cfg.imgsz, xfer_cfg.device, xfer_cfg.workers) =
        (1, 2, 2, 64, "cpu".into(), 0);
    xfer_cfg.augment = folo_data::AugmentConfig::none();
    xfer_cfg.v2_iou_head = Some(true);
    let xfer_t =
        Trainer::new(xfer_cfg, data, TrainOptions { weights: Some(base_ckpt), ..TrainOptions::default() })
            .unwrap();
    assert!(xfer_t.model_v2().unwrap().config().iou_head);
}

#[test]
fn transfer_load_ema_and_bias_lr_cap_warm_start() {
    let dir = TestDir::new("transfer-ema-cap");
    let data = synthetic_data(4, &["circle", "square"], 41, 0.5);
    let ckpt = dir.join("ckpt.folo");

    // Train 1 epoch so EMA and live model weights diverge, then amplify the difference cleanly.
    let mut src_cfg = small_cfg(OptimizerChoice::Musgd);
    src_cfg.epochs = 1;
    let mut src = Trainer::new(src_cfg, data.clone(), TrainOptions::default()).unwrap();
    src.run().unwrap();
    {
        let _g = folo_core::no_grad();
        src.model().backbone.stem.conv.weight.update_f32(|w| w.iter_mut().for_each(|v| *v += 0.5)).unwrap();
    }
    src.save_checkpoint(&ckpt).unwrap();

    let live_stem = src.model().backbone.stem.conv.weight.to_vec::<f32>().unwrap();
    let ema_stem = src.ema_model().unwrap().backbone.stem.conv.weight.to_vec::<f32>().unwrap();
    assert_ne!(live_stem, ema_stem, "fixture requires distinct live and EMA weights");

    // 1. Default (`transfer_load_ema = false`): loads live model weights, keeps default warmup_bias_lr = 0.1.
    let mut cfg_live = small_cfg(OptimizerChoice::Musgd);
    cfg_live.warmup_epochs = 1.0;
    cfg_live.warmup_bias_lr = 0.1;
    let t_live = Trainer::new(
        cfg_live,
        data.clone(),
        TrainOptions { weights: Some(ckpt.clone()), ..TrainOptions::default() },
    )
    .unwrap();
    assert_eq!(t_live.model().backbone.stem.conv.weight.to_vec::<f32>().unwrap(), live_stem);
    assert!((t_live.optimizer().warmup_bias_lr - 0.1).abs() < 1e-12);

    // 2. Continuation-safe (`transfer_load_ema = true`, `transfer_bias_lr_cap = Some(0.01)`):
    //    loads EMA weights into live & EMA, clamps warmup_bias_lr to 0.01 at iteration 0.
    let mut cfg_ema = small_cfg(OptimizerChoice::Musgd);
    cfg_ema.warmup_epochs = 1.0;
    cfg_ema.warmup_bias_lr = 0.1;
    cfg_ema.transfer_load_ema = true;
    cfg_ema.transfer_bias_lr_cap = Some(0.01);
    let t_ema =
        Trainer::new(cfg_ema, data, TrainOptions { weights: Some(ckpt.clone()), ..TrainOptions::default() })
            .unwrap();
    assert_eq!(t_ema.model().backbone.stem.conv.weight.to_vec::<f32>().unwrap(), ema_stem);
    assert_eq!(t_ema.ema_model().unwrap().backbone.stem.conv.weight.to_vec::<f32>().unwrap(), ema_stem);
    assert!((t_ema.optimizer().warmup_bias_lr - 0.01).abs() < 1e-12);
    assert!((t_ema.schedule().contract().warmup_bias_lr - 0.01).abs() < 1e-12);
    let bias_g = t_ema.param_groups().iter().find(|g| g.name == "bias").expect("bias group");
    assert!((t_ema.schedule().lr_at(0, bias_g) - 0.01).abs() < 1e-12);

    // Also verify Detector::transfer_from_with_ema returns Source::Ema on the checkpoint directly.
    let file = ModelFile::open(&ckpt).unwrap();
    let fresh = crate::model::Detector::new(&ModelConfig::new("n", 2).unwrap()).unwrap();
    let rep = fresh.transfer_from_with_ema(&file, true).unwrap();
    assert_eq!(rep.source, folo_nn::io::Source::Ema);
}

#[test]
fn ema_bn_recalibrate_updates_stats_preserves_weights_and_guards_nonfinite() {
    let data = synthetic_data(6, &["circle", "square"], 53, 0.34);

    for is_v2 in [false, true] {
        let mc = if is_v2 { ModelConfig::new_v2("n", 2).unwrap() } else { ModelConfig::new("n", 2).unwrap() };
        let mut det = crate::model::Detector::new(&mc).unwrap();
        det.set_classes(data.classes.clone()).unwrap();
        det.set_imgsz(64);
        det.eval();

        // Poison BN running stats with distinctive sentinel values so any update is unmistakable.
        {
            let _g = folo_core::no_grad();
            det.for_each_module(&mut |_, m| {
                if let Some(bn) = (m as &dyn std::any::Any).downcast_ref::<BatchNorm2d>() {
                    folo_nn::init::constant_(&bn.running_mean, 99.0).unwrap();
                    folo_nn::init::constant_(&bn.running_var, 77.0).unwrap();
                }
            });
        }
        let params_before = detector_param_bytes(&det);
        let report = recalibrate_bn_stats(&det, data.train.clone(), 64, 2, 0, 123, 2).unwrap();
        assert!(
            report.layers > 0 && report.batches == 2 && report.images == 4 && !report.restored_on_nonfinite
        );
        assert!(!det.is_training(), "recalibrate_bn_stats must restore eval mode");
        assert_eq!(detector_param_bytes(&det), params_before, "weights/gamma/beta must stay untouched");
        assert!(RunningStats::all_finite(&det).unwrap());

        // Every BN running_mean and running_var must have moved away from the sentinel (99, 77) and stay >= 0.
        det.for_each_module(&mut |name, m| {
            if let Some(bn) = (m as &dyn std::any::Any).downcast_ref::<BatchNorm2d>() {
                let rm = bn.running_mean.to_vec::<f32>().unwrap();
                let rv = bn.running_var.to_vec::<f32>().unwrap();
                assert!(rm.iter().all(|v| v.is_finite()) && rv.iter().all(|v| v.is_finite() && *v >= 0.0));
                assert!(
                    rm.iter().any(|&v| (v - 99.0).abs() > 1e-2)
                        && rv.iter().any(|&v| (v - 77.0).abs() > 1e-2),
                    "BN layer {name} did not update"
                );
            }
        });

        // Non-finite guard: corrupt a conv weight with NaN and verify snapshot rollback preserves finite BN stats.
        let before_nan = detector_bytes(&det);
        let first_conv_weight = det
            .named_parameters()
            .into_iter()
            .find(|(n, _)| n.ends_with(".conv.weight"))
            .map(|(_, t)| t)
            .expect("conv weight");
        {
            let _g = folo_core::no_grad();
            folo_nn::init::constant_(&first_conv_weight, f32::NAN).unwrap();
        }
        let nan_rep = recalibrate_bn_stats(&det, data.train.clone(), 64, 2, 0, 123, 1).unwrap();
        assert!(nan_rep.restored_on_nonfinite);
        assert!(!det.is_training());
        assert!(RunningStats::all_finite(&det).unwrap());
        // All BN buffer tensors must match their exact pre-NaN bytes.
        let after_nan: std::collections::HashMap<_, _> = detector_bytes(&det).into_iter().collect();
        for (name, bytes) in before_nan {
            if name.ends_with(".running_mean") || name.ends_with(".running_var") {
                assert_eq!(after_nan[&name], bytes, "BN buffer {name} was not restored");
            }
        }
    }

    // End-to-end Trainer run with `ema_bn_recalibrate_batches = 2` is finite and bit-exact on resume.
    let cfg = TrainConfig { epochs: 2, ema_bn_recalibrate_batches: 2, ..small_cfg(OptimizerChoice::Musgd) };
    let res = assert_bit_exact_resume(cfg, data, "train-bn-recal-resume", |_| {});
    assert!(RunningStats::all_finite(res.ema_detector().unwrap()).unwrap());
}
