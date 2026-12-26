//! Unit tests for LR schedules (WSD / OneCycle / CosineRestarts) + resume parity, FOLO v2 architecture
//! overrides (`v2_plus`, `v2_iou_head`, `v2_spd_stem`, `v2_fullpad`, `iou_loss_gain`), continuation-safe
//! transfer (`transfer_load_ema`, `transfer_bias_lr_cap`), and EMA BatchNorm recalibration.

use folo_nn::io::{ModelConfig, ModelFile};
use folo_nn::{BatchNorm2d, DecayKind, Module, RunningStats, WsdTail};
use folo_test_support::TestDir;

use super::super::*;
use super::{assert_bit_exact_resume, small_cfg, snap_bytes, synthetic_data};

fn detector_param_bytes(det: &crate::model::Detector) -> Vec<(String, Vec<u8>)> {
    det.named_parameters()
        .into_iter()
        .map(|(n, t)| (n, t.to_cpu_storage().unwrap().as_bytes().to_vec()))
        .collect()
}

fn tiny_v2_cfg() -> TrainConfig {
    let mut cfg = TrainConfig::for_arch("folo2-n");
    (cfg.epochs, cfg.batch, cfg.nbs, cfg.imgsz, cfg.device, cfg.workers, cfg.warmup_epochs) =
        (1, 2, 2, 64, "cpu".into(), 0, 0.0);
    cfg.augment = folo_data::AugmentConfig::none();
    cfg
}

#[test]
fn tiny_box_prior_matches_letterboxed_targets_in_all_box_heads_and_ema() {
    use folo_data::{BBox, Image, InMemoryDataset, Sample, Split};
    use std::sync::Arc;

    // Letterboxing rounds 64 x 32.5 to 64 x 33. The small label covers 16.5 px².
    // With both labels the mean is 64.68 px², over one cell. Using the
    // unrounded height would give 63.70 px² and incorrectly apply the prior.
    let split = |split, boxes| {
        Arc::new(InMemoryDataset {
            samples: vec![Sample { image: Image::new(128, 65, [0; 3]), boxes, weights: None }],
            classes: vec!["target".into()],
            split,
        })
    };
    for (arch, tiny) in [("folo-n", true), ("folo2-n", true), ("folo-n", false)] {
        let mut boxes = vec![BBox::new(0, 0.25, 0.5, 0.125, 0.0625)];
        if !tiny {
            boxes.push(BBox::new(0, 0.75, 0.5, 0.1875, 0.285));
        }
        let data = TrainData {
            train: split(Split::Train, boxes),
            val: split(Split::Val, vec![BBox::new(0, 0.5, 0.5, 1.0, 1.0)]),
            classes: vec!["target".into()],
        };
        let cfg = TrainConfig {
            arch: arch.into(),
            head: crate::model::HeadMode::O2o,
            tiny_box_prior: true,
            ..small_cfg(OptimizerChoice::Sgd)
        };
        let trainer = Trainer::new(cfg, data, TrainOptions::default()).unwrap();
        let target = if tiny { (16.5_f32 / 64.0 / 4.0 + 1.0 / 12.0).sqrt() } else { 7.5 };
        for det in [trainer.detector(), trainer.ema_detector().unwrap()] {
            let mut checked = 0;
            for (name, tensor) in det.named_parameters() {
                if name.contains(".box.") && name.ends_with(".out.bias") {
                    for bins in tensor.to_vec::<f32>().unwrap().chunks_exact(det.reg_max()) {
                        let sum: f32 = bins.iter().map(|v| v.exp()).sum();
                        let mean: f32 = bins.iter().enumerate().map(|(i, v)| i as f32 * v.exp() / sum).sum();
                        assert!((mean - target).abs() < 1e-5, "{arch} {name}: {mean} vs {target}");
                    }
                    checked += 1;
                }
            }
            assert_eq!(checked, if det.is_v2() { 3 } else { 6 });
        }
    }
}

#[test]
fn wsd_onecycle_and_cosine_restarts_build_and_resume_bit_exact() {
    let data = synthetic_data(6, &["circle", "square"], 23, 0.34);
    type SchedCheck = fn(&folo_nn::SchedContract);
    let cases: [(&str, TrainConfig, SchedCheck); 3] = [
        (
            "train-wsd-resume",
            TrainConfig {
                epochs: 2,
                lr_schedule: LrScheduleKind::Wsd,
                wsd_decay_fraction: 0.25,
                wsd_tail: WsdTailKind::Sqrt,
                warmup_epochs: 0.5,
                ..small_cfg(OptimizerChoice::Musgd)
            },
            |c| {
                assert_eq!(
                    (c.kind, c.decay_fraction, c.wsd_tail),
                    (DecayKind::Wsd, Some(0.25), Some(WsdTail::Sqrt))
                )
            },
        ),
        (
            "train-onecycle-resume",
            TrainConfig {
                epochs: 2,
                lr_schedule: LrScheduleKind::OneCycle,
                warmup_epochs: 3.0,
                ..small_cfg(OptimizerChoice::Sgd)
            },
            |c| {
                assert_eq!(
                    (c.kind, c.warmup_iters, c.one_cycle_pct_start, c.one_cycle_div_factor),
                    (
                        DecayKind::OneCycle,
                        0,
                        Some(folo_nn::DEFAULT_ONE_CYCLE_PCT_START),
                        Some(folo_nn::DEFAULT_ONE_CYCLE_DIV_FACTOR),
                    )
                );
            },
        ),
        (
            "train-sgdr-resume",
            TrainConfig {
                epochs: 2,
                lr_schedule: LrScheduleKind::CosineRestarts,
                restarts_cycles: 2,
                warmup_epochs: 0.0,
                ..small_cfg(OptimizerChoice::Adamw)
            },
            |c| {
                assert!(
                    c.kind == DecayKind::CosineRestarts
                        && c.restart_mult == Some(1)
                        && c.restart_period.unwrap() >= 1
                )
            },
        ),
    ];
    for (tag, cfg, check) in cases {
        let res = assert_bit_exact_resume(cfg, data.clone(), tag, |mid| check(mid.schedule().contract()));
        check(res.schedule().contract());
    }
}

#[test]
fn compact_box_training_resumes_and_transfers_with_explicit_override() {
    let data = synthetic_data(4, &["circle", "square"], 31, 0.5);
    let mut cfg = small_cfg(OptimizerChoice::Musgd);
    cfg.compact_box = Some(true);
    let req = AutoBatchRequest::from_train_config(&cfg, 80, 100, None, None, None).unwrap();
    assert_eq!(estimate_training_footprint(&req).unwrap().model_params, 2_366_352);
    let resumed = assert_bit_exact_resume(cfg.clone(), data.clone(), "compact-resume", |mid| {
        assert!(mid.model().config().compact_box);
        assert!(mid.ema_model().unwrap().config().compact_box);
    });
    let dir = TestDir::new("compact-transfer");
    let path = dir.join("compact.folo");
    resumed.save_checkpoint(&path).unwrap();
    cfg.arch = "n".into();
    cfg.validate().unwrap();
    for setting in [None, Some(false)] {
        cfg.compact_box = setting;
        let opts = TrainOptions { weights: Some(path.clone()), ..Default::default() };
        let tr = Trainer::new(cfg.clone(), data.clone(), opts).unwrap();
        assert_eq!(tr.model().config().compact_box, setting.unwrap_or(true));
        assert_eq!(tr.ema_model().unwrap().config(), tr.model().config());
    }
    cfg.compact_box = Some(true);
    cfg.arch = "s".into();
    assert!(cfg.validate().unwrap_err().to_string().contains("compact_box"));
    cfg.arch = "folo2-n".into();
    assert!(cfg.validate().unwrap_err().to_string().contains("compact_box"));
}

#[test]
fn v2_arch_overrides_and_iou_loss_gain_build_and_train() {
    let data = synthetic_data(4, &["circle", "square"], 31, 0.5);
    let mut cfg = tiny_v2_cfg();
    (cfg.v2_plus, cfg.v2_iou_head, cfg.v2_spd_stem, cfg.v2_fullpad, cfg.iou_loss_gain) =
        (Some(true), Some(true), Some(false), Some(false), 1.5);
    let mut t = Trainer::new(cfg, data.clone(), TrainOptions::default()).unwrap();
    let v2c = t.model_v2().expect("folo2").config();
    assert!(v2c.plus && v2c.iou_head && !v2c.spd_stem && !v2c.fullpad);
    assert_eq!(t.ema_model_v2().expect("ema folo2").config(), v2c);
    assert!(t.detector().named_parameters().iter().any(|(n, _)| n.contains("iou_out")));
    let summary = t.run().unwrap();
    assert!(summary.epochs_completed == 1 && summary.epochs[0].train_loss.total.is_finite());

    let dir = TestDir::new("v2-override-transfer");
    let base_ckpt = dir.join("base.folo");
    let base_t = Trainer::new(tiny_v2_cfg(), data.clone(), TrainOptions::default()).unwrap();
    assert!(!base_t.model_v2().unwrap().config().iou_head);
    base_t.save_checkpoint(&base_ckpt).unwrap();

    let mut xfer_cfg = tiny_v2_cfg();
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
        let before_nan = snap_bytes(&det, "");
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
        assert!(
            nan_rep.restored_on_nonfinite && !det.is_training() && RunningStats::all_finite(&det).unwrap()
        );
        let after_nan: std::collections::HashMap<_, _> = snap_bytes(&det, "").into_iter().collect();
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

type LogBuffer = Arc<std::sync::Mutex<Vec<(folo_api::LogLevel, String)>>>;

fn collect_log_sink() -> (LogBuffer, EventSink) {
    let logs = Arc::new(std::sync::Mutex::new(Vec::new()));
    let sink_logs = Arc::clone(&logs);
    let sink: EventSink = Box::new(move |ev: &folo_api::RunEvent| {
        if let folo_api::RunEvent::Log(l) = ev {
            sink_logs.lock().unwrap().push((l.level, l.message.clone()));
        }
    });
    (logs, sink)
}

fn bn_running_bytes(det: &crate::model::Detector, prefix: &str) -> Vec<(String, Vec<u8>)> {
    snap_bytes(det, prefix)
        .into_iter()
        .filter(|(n, _)| n.ends_with(".running_mean") || n.ends_with(".running_var"))
        .collect()
}

#[test]
fn bn_freeze_close_mosaic_skips_ema_bn_recalibrate_and_keeps_stats_aligned() {
    let data = synthetic_data(6, &["circle", "square"], 59, 0.34);
    let mut base = small_cfg(OptimizerChoice::Musgd);
    base.epochs = 4;
    base.bn_freeze_close_mosaic = true;
    base.augment =
        folo_data::AugmentConfig { mosaic: 1.0, close_mosaic: 2, ..folo_data::AugmentConfig::none() };

    let mut cfg_recal = base.clone();
    cfg_recal.ema_bn_recalibrate_batches = 2;
    // Backward-compatible: configs setting both flags remain valid.
    cfg_recal.validate().unwrap();

    // Verify live BN running stats actually freeze at end of epoch 2 (before mosaic closes at epoch 3).
    let dir = TestDir::new("bn-freeze-recal-mid");
    let mut mid = Trainer::new(
        base.clone(),
        data.clone(),
        TrainOptions {
            run_dir: Some(dir.to_path_buf()),
            after_epoch: Some(Box::new(super::StopAfter(2))),
            ..TrainOptions::default()
        },
    )
    .unwrap();
    assert_eq!(mid.run().unwrap().epochs_completed, 2);
    let frozen_live_bn = bn_running_bytes(mid.detector(), "");

    let mut baseline = Trainer::new(base, data.clone(), TrainOptions::default()).unwrap();
    assert_eq!(baseline.run().unwrap().epochs_completed, 4);
    assert_eq!(
        bn_running_bytes(baseline.detector(), ""),
        frozen_live_bn,
        "live BN running stats must stay frozen during closed-mosaic epochs 3..=4"
    );

    let (logs, sink) = collect_log_sink();
    let mut guarded =
        Trainer::new(cfg_recal, data.clone(), TrainOptions { events: Some(sink), ..TrainOptions::default() })
            .unwrap();
    assert_eq!(guarded.run().unwrap().epochs_completed, 4);

    // Neither `mosaic_just_closed` (epoch 3) nor final epoch (epoch 4) may overwrite EMA BN stats.
    assert_eq!(snap_bytes(guarded.detector(), ""), snap_bytes(baseline.detector(), ""));
    assert_eq!(
        snap_bytes(guarded.ema_detector().unwrap(), ""),
        snap_bytes(baseline.ema_detector().unwrap(), ""),
        "EMA weights and BN stats must stay bit-exact identical to recal=0 when bn_freeze_close_mosaic freezes BN"
    );

    let msgs = logs.lock().unwrap();
    for ep in [3, 4] {
        let expected = format!(
            "epoch {ep}: skipped EMA BatchNorm recalibration because bn_freeze_close_mosaic froze BatchNorm running statistics"
        );
        assert!(
            msgs.iter().any(|(lvl, m)| *lvl == folo_api::LogLevel::Info && m == &expected),
            "missing expected skip log for epoch {ep}; logs: {msgs:?}"
        );
    }
    assert!(
        !msgs.iter().any(|(_, m)| m.contains("recalibrated")),
        "recalibration must not run on closed-mosaic epochs when bn_freeze_close_mosaic=true; logs: {msgs:?}"
    );

    // When mosaic is never closed (`mosaic = 0.0`), `bn_freeze_close_mosaic` does not freeze BNs, so
    // final-epoch EMA BN recalibration must still run normally.
    let mut no_mosaic = small_cfg(OptimizerChoice::Musgd);
    no_mosaic.epochs = 1;
    no_mosaic.bn_freeze_close_mosaic = true;
    no_mosaic.ema_bn_recalibrate_batches = 2;
    let (nm_logs, nm_sink) = collect_log_sink();
    let mut nm_tr =
        Trainer::new(no_mosaic, data, TrainOptions { events: Some(nm_sink), ..TrainOptions::default() })
            .unwrap();
    assert_eq!(nm_tr.run().unwrap().epochs_completed, 1);
    let nm_msgs = nm_logs.lock().unwrap();
    assert!(
        nm_msgs
            .iter()
            .any(|(lvl, m)| *lvl == folo_api::LogLevel::Info && m.contains("epoch 1: recalibrated")),
        "expected recalibration when mosaic never closed; logs: {nm_msgs:?}"
    );
    assert!(!nm_msgs.iter().any(|(_, m)| m.contains("skipped EMA BatchNorm recalibration")));
}

#[test]
fn ema_bn_recalibrate_runs_when_bn_freeze_close_mosaic_is_false() {
    let data = synthetic_data(6, &["circle", "square"], 61, 0.34);
    let mut base = small_cfg(OptimizerChoice::Musgd);
    base.epochs = 4;
    base.bn_freeze_close_mosaic = false;
    base.augment =
        folo_data::AugmentConfig { mosaic: 1.0, close_mosaic: 2, ..folo_data::AugmentConfig::none() };

    let mut baseline = Trainer::new(base.clone(), data.clone(), TrainOptions::default()).unwrap();
    assert_eq!(baseline.run().unwrap().epochs_completed, 4);

    let mut cfg_recal = base;
    cfg_recal.ema_bn_recalibrate_batches = 2;
    let (logs, sink) = collect_log_sink();
    let mut recal =
        Trainer::new(cfg_recal, data, TrainOptions { events: Some(sink), ..TrainOptions::default() })
            .unwrap();
    assert_eq!(recal.run().unwrap().epochs_completed, 4);

    assert_eq!(
        snap_bytes(recal.detector(), ""),
        snap_bytes(baseline.detector(), ""),
        "EMA BN recalibration must not modify live model tensors"
    );
    assert_ne!(
        bn_running_bytes(recal.ema_detector().unwrap(), ""),
        bn_running_bytes(baseline.ema_detector().unwrap(), ""),
        "EMA BN stats must update when bn_freeze_close_mosaic=false"
    );
    assert!(RunningStats::all_finite(recal.ema_detector().unwrap()).unwrap());

    let msgs = logs.lock().unwrap();
    for ep in [3, 4] {
        assert!(
            msgs.iter().any(|(lvl, m)| {
                *lvl == folo_api::LogLevel::Info
                    && m.starts_with(&format!("epoch {ep}: recalibrated "))
                    && m.contains(" EMA BatchNorm layers over 2 clean batches")
            }),
            "expected recalibration log at epoch {ep}; logs: {msgs:?}"
        );
    }
    assert!(!msgs.iter().any(|(_, m)| m.contains("skipped EMA BatchNorm recalibration")));
}

#[test]
fn ema_bn_recalibrate_preserves_frozen_backbone_during_freeze_backbone_epochs() {
    let data = synthetic_data(6, &["circle", "square"], 67, 0.34);

    // 1. Direct scoped recalibration keeps `backbone.*` BN stats bit-exact while updating neck/head BNs
    //    on both FOLO v1 and FOLO v2.
    for is_v2 in [false, true] {
        let mc = if is_v2 { ModelConfig::new_v2("n", 2).unwrap() } else { ModelConfig::new("n", 2).unwrap() };
        let mut det = crate::model::Detector::new(&mc).unwrap();
        det.set_classes(data.classes.clone()).unwrap();
        det.set_imgsz(64);
        det.eval();

        let (mut total_bn, mut bb_bn) = (0usize, 0usize);
        {
            let _g = folo_core::no_grad();
            det.for_each_module(&mut |name, m| {
                if let Some(bn) = (m as &dyn std::any::Any).downcast_ref::<BatchNorm2d>() {
                    total_bn += 1;
                    if name.starts_with("backbone.") {
                        bb_bn += 1;
                        folo_nn::init::constant_(&bn.running_mean, 1.25).unwrap();
                        folo_nn::init::constant_(&bn.running_var, 2.5).unwrap();
                    } else {
                        folo_nn::init::constant_(&bn.running_mean, 99.0).unwrap();
                        folo_nn::init::constant_(&bn.running_var, 77.0).unwrap();
                    }
                }
            });
        }
        assert!(bb_bn > 0 && total_bn > bb_bn);
        let params_before = detector_param_bytes(&det);
        let bb_bn_before = bn_running_bytes(&det, "backbone.");

        let report = super::super::bn_recal::recalibrate_bn_stats_with_options(
            &det,
            data.train.clone(),
            super::super::bn_recal::BnRecalOptions {
                imgsz: 64,
                batch_size: 2,
                workers: 0,
                seed: 123,
                max_batches: 2,
                freeze_backbone: true,
            },
        )
        .unwrap();
        assert_eq!(report.layers, total_bn - bb_bn);
        assert!(report.batches == 2 && report.images == 4 && !report.restored_on_nonfinite);
        assert!(!det.is_training(), "scoped recalibration must restore eval mode");
        assert_eq!(detector_param_bytes(&det), params_before);
        assert_eq!(
            bn_running_bytes(&det, "backbone."),
            bb_bn_before,
            "frozen backbone BN running stats must remain bit-exact untouched"
        );
        det.for_each_module(&mut |name, m| {
            if !name.starts_with("backbone.")
                && let Some(bn) = (m as &dyn std::any::Any).downcast_ref::<BatchNorm2d>()
            {
                let rm = bn.running_mean.to_vec::<f32>().unwrap();
                let rv = bn.running_var.to_vec::<f32>().unwrap();
                assert!(rm.iter().all(|v| v.is_finite()) && rv.iter().all(|v| v.is_finite() && *v >= 0.0));
                assert!(
                    rm.iter().any(|&v| (v - 99.0).abs() > 1e-2)
                        && rv.iter().any(|&v| (v - 77.0).abs() > 1e-2),
                    "non-backbone BN layer {name} did not update"
                );
            }
        });
    }

    // 2. End-to-end Trainer with `freeze_backbone_epochs = 1` on a 1-epoch run: backbone EMA BN stats
    //    stay bit-exact while non-backbone EMA BN stats recalibrate cleanly.
    let mut cfg_base = small_cfg(OptimizerChoice::Musgd);
    cfg_base.epochs = 1;
    cfg_base.freeze_backbone_epochs = 1;
    let mut tr_base = Trainer::new(cfg_base.clone(), data.clone(), TrainOptions::default()).unwrap();
    assert_eq!(tr_base.run().unwrap().epochs_completed, 1);

    let mut cfg_recal = cfg_base;
    cfg_recal.ema_bn_recalibrate_batches = 2;
    let (logs, sink) = collect_log_sink();
    let mut tr_recal =
        Trainer::new(cfg_recal, data.clone(), TrainOptions { events: Some(sink), ..TrainOptions::default() })
            .unwrap();
    assert_eq!(tr_recal.run().unwrap().epochs_completed, 1);

    assert_eq!(
        snap_bytes(tr_recal.ema_detector().unwrap(), "backbone."),
        snap_bytes(tr_base.ema_detector().unwrap(), "backbone."),
        "EMA backbone weights and BN stats must stay untouched during freeze_backbone_epochs"
    );
    assert_ne!(
        bn_running_bytes(tr_recal.ema_detector().unwrap(), "neck."),
        bn_running_bytes(tr_base.ema_detector().unwrap(), "neck."),
        "neck EMA BN stats should still recalibrate during freeze_backbone_epochs"
    );
    assert_ne!(
        bn_running_bytes(tr_recal.ema_detector().unwrap(), "head."),
        bn_running_bytes(tr_base.ema_detector().unwrap(), "head."),
        "head EMA BN stats should still recalibrate during freeze_backbone_epochs"
    );
    let msgs = logs.lock().unwrap();
    assert!(
        msgs.iter().any(|(lvl, m)| {
            *lvl == folo_api::LogLevel::Info
                && m.contains("non-backbone EMA BatchNorm layers")
                && m.contains("backbone frozen by freeze_backbone_epochs")
        }),
        "expected non-backbone recalibration log; logs: {msgs:?}"
    );

    // 3. When both `bn_freeze_close_mosaic` and `freeze_backbone_epochs` are active on a closed-mosaic
    //    epoch, full-model BN freeze takes precedence and skips recalibration completely.
    let mut both_base = small_cfg(OptimizerChoice::Musgd);
    both_base.epochs = 2;
    both_base.freeze_backbone_epochs = 2;
    both_base.bn_freeze_close_mosaic = true;
    both_base.augment =
        folo_data::AugmentConfig { mosaic: 1.0, close_mosaic: 1, ..folo_data::AugmentConfig::none() };
    let mut both_recal = both_base.clone();
    both_recal.ema_bn_recalibrate_batches = 2;

    let mut t_both_base = Trainer::new(both_base, data.clone(), TrainOptions::default()).unwrap();
    assert_eq!(t_both_base.run().unwrap().epochs_completed, 2);
    let (both_logs, both_sink) = collect_log_sink();
    let mut t_both_recal =
        Trainer::new(both_recal, data, TrainOptions { events: Some(both_sink), ..TrainOptions::default() })
            .unwrap();
    assert_eq!(t_both_recal.run().unwrap().epochs_completed, 2);
    assert_eq!(
        snap_bytes(t_both_recal.ema_detector().unwrap(), ""),
        snap_bytes(t_both_base.ema_detector().unwrap(), ""),
    );
    let bmsgs = both_logs.lock().unwrap();
    assert!(
        bmsgs.iter().any(|(lvl, m)| {
            *lvl == folo_api::LogLevel::Info
                && m == "epoch 2: skipped EMA BatchNorm recalibration because bn_freeze_close_mosaic froze BatchNorm running statistics"
        }),
        "expected bn_freeze_close_mosaic skip log; logs: {bmsgs:?}"
    );
    assert!(!bmsgs.iter().any(|(_, m)| m.contains("recalibrated")));
}

#[test]
fn trainer_transfer_match_classes_populates_live_ema_preserves_focal_prior_and_logs() {
    use folo_data::{BBox, Image, InMemoryDataset, Sample, Split};
    use std::sync::Arc;

    let make_data = |names: &[&str]| {
        let classes: Vec<String> = names.iter().map(|&s| s.to_string()).collect();
        let split = |split| {
            Arc::new(InMemoryDataset {
                samples: vec![
                    Sample {
                        image: Image::new(64, 64, [0; 3]),
                        boxes: vec![BBox::new(0, 0.5, 0.5, 0.3, 0.3)],
                        weights: None,
                    },
                    Sample {
                        image: Image::new(64, 64, [0; 3]),
                        boxes: vec![BBox::new(0, 0.4, 0.4, 0.2, 0.2)],
                        weights: None,
                    },
                ],
                classes: classes.clone(),
                split,
            })
        };
        TrainData { train: split(Split::Train), val: split(Split::Val), classes }
    };

    let dir = TestDir::new("trainer-class-transfer");
    let ckpt = dir.join("src_6cls.folo");

    // Source 6-class folo2-n model with FDR + cls_ctx + iou_head, saved as a full checkpoint with
    // distinct live vs EMA class-output weights.
    let src_data = make_data(&["person", "Dinning Table", "Moniter/TV", "Hair Dryer", "Sofa", "zebra"]);
    let mut src_cfg = tiny_v2_cfg();
    src_cfg.v2_fdr_loops = Some(1);
    src_cfg.v2_fdr_cls_ctx = Some(true);
    src_cfg.v2_iou_head = Some(true);
    let src = Trainer::new(src_cfg, src_data, TrainOptions::default()).unwrap();
    {
        let _g = folo_core::no_grad();
        let stamp = |det: &crate::model::Detector, base: f32| {
            for (name, p) in det.named_parameters() {
                if folo_nn::io::is_class_output(&name) {
                    let dims = p.dims();
                    let row_len: usize = dims[1..].iter().product();
                    let mut v = Vec::with_capacity(dims[0] * row_len);
                    for c in 0..dims[0] {
                        for j in 0..row_len {
                            v.push(base + (c as f32) * 10.0 + (j as f32) * 0.01);
                        }
                    }
                    folo_nn::init::copy_(&p, &folo_core::Tensor::from_vec(v, p.shape().clone()).unwrap())
                        .unwrap();
                }
            }
        };
        stamp(src.detector(), 1.0);
        stamp(src.ema_detector().unwrap(), 200.0);
    }
    src.save_checkpoint(&ckpt).unwrap();

    // Target 4-class dataset: 3 matched (indices 0<-2, 1<-1, 3<-4) and 1 unmatched (index 2).
    let dst_data = make_data(&["tv", "dining table", "custom_only", "couch"]);

    for (load_ema, base) in [(false, 1.0_f32), (true, 200.0_f32)] {
        let mut cfg = tiny_v2_cfg();
        cfg.transfer_match_classes = true;
        cfg.transfer_load_ema = load_ema;
        cfg.ema = true;
        cfg.loss.mal_gamma = 1.5; // enables focal bias prior (-4.59512)
        let tr = Trainer::new(
            cfg,
            dst_data.clone(),
            TrainOptions { weights: Some(ckpt.clone()), ..Default::default() },
        )
        .unwrap();

        assert!(
            tr.pending_logs.iter().any(|(_, msg)| {
                msg.contains("partially transferred 8 classification output tensors by class name")
                    && !msg.contains("keep their fresh initialisation")
            }),
            "expected non-contradictory transfer summary log line, got {:?}",
            tr.pending_logs
        );
        assert!(
            tr.pending_logs.iter().any(|(_, msg)| {
                msg.contains("matched 3 of 4 classes by name across 8 classification output tensors")
            }),
            "expected class-match log line, got {:?}",
            tr.pending_logs
        );

        // Both live and EMA detectors must carry the exact matched rows AND retain focal prior on row 2.
        for det in [tr.detector(), tr.ema_detector().unwrap()] {
            let params: std::collections::HashMap<_, _> = det.named_parameters().into_iter().collect();
            for lv in ["p3", "p4", "p5"] {
                let b = params[&format!("head.cls.{lv}.out.bias")].to_vec::<f32>().unwrap();
                assert!((b[0] - (base + 20.0)).abs() < 1e-5, "{lv} dst 0 <- src 2");
                assert!((b[1] - (base + 10.0)).abs() < 1e-5, "{lv} dst 1 <- src 1");
                assert!((b[2] - (-4.595_12)).abs() < 1e-5, "{lv} unmatched dst 2 keeps focal prior");
                assert!((b[3] - (base + 40.0)).abs() < 1e-5, "{lv} dst 3 <- src 4");

                let w = params[&format!("head.cls.{lv}.out.weight")].to_vec::<f32>().unwrap();
                let row_len = w.len() / 4;
                assert!((w[0] - (base + 20.0)).abs() < 1e-5);
                assert!((w[row_len] - (base + 10.0)).abs() < 1e-5);
                assert!((w[3 * row_len] - (base + 40.0)).abs() < 1e-5);
            }
            let fdr_b = params["head.fdr.cls_delta.bias"].to_vec::<f32>().unwrap();
            assert!((fdr_b[0] - (base + 20.0)).abs() < 1e-5);
            assert!((fdr_b[1] - (base + 10.0)).abs() < 1e-5);
            assert!((fdr_b[2] - 0.0).abs() < 1e-6, "unmatched FDR cls_delta bias stays zero-init");
            assert!((fdr_b[3] - (base + 40.0)).abs() < 1e-5);
        }
    }

    // With `transfer_match_classes = false` (default), class outputs keep focal prior everywhere and no
    // class-match log line is emitted.
    let mut cfg_off = tiny_v2_cfg();
    cfg_off.transfer_match_classes = false;
    cfg_off.loss.mal_gamma = 1.5;
    let tr_off =
        Trainer::new(cfg_off, dst_data, TrainOptions { weights: Some(ckpt), ..Default::default() }).unwrap();
    assert!(!tr_off.pending_logs.iter().any(|(_, msg)| msg.contains("matched ")));
    let p3_b = tr_off
        .detector()
        .named_parameters()
        .into_iter()
        .find(|(n, _)| n == "head.cls.p3.out.bias")
        .unwrap()
        .1
        .to_vec::<f32>()
        .unwrap();
    assert!(p3_b.iter().all(|&v| (v - (-4.595_12)).abs() < 1e-5));
}
