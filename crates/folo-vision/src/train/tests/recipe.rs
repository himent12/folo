//! Unit tests for LR schedules (WSD / OneCycle / CosineRestarts) + resume parity, FOLO v2 architecture
//! overrides (`v2_plus`, `v2_iou_head`, `v2_spd_stem`, `v2_fullpad`, `iou_loss_gain`), continuation-safe
//! transfer (`transfer_load_ema`, `transfer_bias_lr_cap`), and EMA BatchNorm recalibration.

use folo_nn::io::{ModelConfig, ModelFile};
use folo_nn::{BatchNorm2d, DecayKind, Module, RunningStats, WsdTail};
use folo_test_support::TestDir;

use super::super::*;
use super::{assert_bit_exact_resume, small_cfg, snap_bytes, synthetic_data};
use crate::test_util::f32v;

fn detector_param_bytes(det: &crate::model::Detector) -> Vec<(String, Vec<u8>)> {
    det.named_parameters()
        .into_iter()
        .map(|(n, t)| (n, t.to_cpu_storage().unwrap().as_bytes().to_vec()))
        .collect()
}

fn trainer_with_weights(cfg: TrainConfig, data: TrainData, ckpt: &std::path::Path) -> Trainer {
    Trainer::new(cfg, data, TrainOptions { weights: Some(ckpt.to_path_buf()), ..Default::default() }).unwrap()
}

fn tiny_v2_cfg() -> TrainConfig {
    let mut cfg = TrainConfig::for_arch("folo2-n");
    (cfg.epochs, cfg.batch, cfg.nbs, cfg.imgsz, cfg.device, cfg.workers, cfg.warmup_epochs) =
        (1, 2, 2, 64, "cpu".into(), 0, 0.0);
    cfg.augment = folo_data::AugmentConfig::none();
    cfg
}

#[test]
fn setup_errors_precede_partial_transfer_errors() {
    use crate::Error;
    use folo_nn::io::{FileKind, Metadata, safetensors};

    let dir = TestDir::new("transfer-errors");
    let path = dir.join("fused.folo");
    let data = synthetic_data(4, &["circle"], 5, 0.25);
    // This file opens successfully, but a training load must reject it.
    let mut meta =
        Metadata::new(FileKind::Weights, ModelConfig::new("n", 1).unwrap(), data.classes.clone(), 64)
            .unwrap();
    meta.fused = true;
    safetensors::write_file(
        &path,
        Some(&meta.to_map()),
        &[("head.cls.p3.out.bias".into(), folo_core::Tensor::zeros([1]))],
    )
    .unwrap();
    let fail = |cfg, run_dir| {
        let opts = TrainOptions { weights: Some(path.clone()), run_dir, ..Default::default() };
        Trainer::new(cfg, data.clone(), opts).err().expect("invalid setup")
    };
    let cfg = small_cfg(OptimizerChoice::Sgd);
    let bad_opt = TrainConfig { cls_lr_close_scale: 0.5, ..cfg.clone() };
    assert!(matches!(fail(bad_opt, None), Error::Config(m) if m.contains("cls_lr_close_scale")));
    assert!(matches!(fail(cfg.clone(), Some(path.clone())), Error::Io { .. }));
    let run_dir = dir.join("run");
    assert!(
        matches!(fail(cfg, Some(run_dir.clone())), Error::Nn(folo_nn::Error::Load(m)) if m.contains("fused"))
    );
    assert!(run_dir.join("metrics.jsonl").is_file());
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
fn initial_ema_is_an_independent_copy_of_the_seeded_detector() {
    use std::collections::HashSet;

    use crate::model::HeadMode;

    let data = synthetic_data(4, &["square", "circle"], 13, 0.5);
    let mut v1 = small_cfg(OptimizerChoice::Sgd);
    v1.compact_box = Some(true);
    v1.cls_channels = Some(80);
    let mut v2 = tiny_v2_cfg();
    v2.v2_iou_head = Some(true);
    v2.v2_fdr_loops = Some(1);
    v2.v2_fdr_cls_ctx = Some(true);
    v2.v2_fdr_edge_sample = Some(true);
    v2.v2_mhc_neck = Some(true);
    v2.v2_spatial_pe = Some(true);
    v2.v2_area_attn = Some(true);
    v2.v2_aifi_layers = Some(1);
    v2.v2_sparse_refine_k = Some(16);
    v2.v2_sparse_refine_layers = Some(1);
    v2.ema_mode = folo_nn::EmaMode::Power;
    for mut cfg in [v1, v2] {
        cfg.seed = 77123;
        cfg.head = HeadMode::O2o;
        let t = Trainer::new(cfg, data.clone(), TrainOptions::default()).unwrap();
        let (live, ema) = (t.detector(), t.ema_detector().unwrap());
        assert!(live.is_training() && !ema.is_training() && !ema.is_fused());
        assert_eq!(t.ema.as_ref().unwrap().updates(), 0);
        let meta = live.metadata().unwrap();
        assert_eq!(ema.metadata().unwrap().to_map(), meta.to_map());
        assert_eq!(ema.head_mode(), HeadMode::O2o);

        // Neither the live detector nor its shadow may retain placeholder values or use seed zero.
        let reference =
            Detector::from_model_config(&meta.config, &mut folo_core::rng::Rng::seed(t.cfg.seed)).unwrap();
        let params: HashSet<_> =
            t.param_groups().iter().flat_map(|g| g.params.iter().map(|(_, p)| p.id())).collect();
        let mut storage = HashSet::new();
        let (model, shadow) = (live.named_tensors(), ema.named_tensors());
        assert_eq!(model.len(), shadow.len());
        for (a, b) in model.iter().zip(&shadow) {
            let (x, y) = (&a.tensor, &b.tensor);
            assert_eq!((&a.name, a.kind, x.layout()), (&b.name, b.kind, y.layout()));
            assert_eq!((y.device(), y.dtype()), (x.device(), folo_core::DType::F32));
            assert!(storage.insert(x.storage_ptr_id()) && storage.insert(y.storage_ptr_id()), "{}", a.name);
            assert!(x.is_leaf() && y.is_leaf() && !y.requires_grad() && !params.contains(&y.id()));
            assert_eq!(x.requires_grad(), a.kind == folo_nn::TensorKind::Parameter);
            assert_eq!(params.contains(&x.id()), x.requires_grad());
        }
        let expected = snap_bytes(&reference, "");
        assert!(snap_bytes(live, "") == expected);
        assert!(snap_bytes(ema, "") == expected);

        // Verify `Detector::for_ema` skips random init (zero placeholders) and propagates
        // non-default BatchNorm options directly onto every shadow `BatchNorm2d` layer.
        let mut custom_mc = meta.config.clone();
        custom_mc.bn_eps = 1e-5;
        custom_mc.bn_momentum = 0.07;
        let raw_shadow = crate::model::Detector::for_ema(&custom_mc).unwrap();
        let mut bn_checked = 0usize;
        raw_shadow.for_each_module(&mut |_name, m| {
            if let Some(bn) = (m as &dyn std::any::Any).downcast_ref::<BatchNorm2d>() {
                assert_eq!((bn.eps, bn.momentum), (custom_mc.bn_eps, custom_mc.bn_momentum));
                bn_checked += 1;
            }
        });
        assert!(bn_checked > 0);
        let placeholder_keys: &[&str] = if raw_shadow.is_v2() {
            &[
                "backbone.stem.conv.conv.weight",
                "backbone.stage2.rep0.w3x3",
                "backbone.hyper.ffn1.weight",
                "head.fdr.edge_in.weight",
                "head.sparse.layer0.qkv.weight",
            ]
        } else {
            &["backbone.stem.conv.weight", "head.box.p3.out.weight"]
        };
        let raw_map: std::collections::HashMap<_, _> =
            raw_shadow.named_tensors().into_iter().map(|t| (t.name, t.tensor)).collect();
        for key in placeholder_keys {
            let t = raw_map.get(*key).unwrap_or_else(|| panic!("missing `{key}`"));
            assert!(f32v(t).iter().all(|&v| v == 0.0), "expected zero placeholder for `{key}`");
        }
    }
}

#[test]
fn sparse_ema_keeps_seeded_weights_and_copies_transferred_state() {
    let dir = TestDir::new("sparse-ema");
    let path = dir.join("partial.folo");
    let data = synthetic_data(4, &["circle", "square"], 13, 0.5);
    let cfg = TrainConfig { seed: 73, ..tiny_v2_cfg() };
    let model_cfg =
        crate::FoloV2Config::new("n", 2).unwrap().with_sparse_refine_k(16).with_sparse_refine_layers(1);
    let mut reference = FoloV2Model::with_rng(model_cfg, &mut folo_core::rng::Rng::seed(cfg.seed)).unwrap();
    reference.set_classes(data.classes.clone()).unwrap();

    // Inherit the sparse topology from the file, but leave both geometry projections at the run seed.
    let mut supplied = reference.state();
    supplied.retain(|(name, _)| {
        matches!(
            name.as_str(),
            "backbone.stem.conv.bn.running_mean"
                | "head.sparse.out_norm.weight"
                | "head.sparse.delta_cls.bias"
        )
    });
    assert_eq!(supplied.len(), 3);
    for (_, tensor) in &supplied {
        folo_nn::init::constant_(tensor, 0.25).unwrap();
    }
    folo_nn::io::safetensors::write_file(&path, Some(&reference.metadata().unwrap().to_map()), &supplied)
        .unwrap();

    let t = trainer_with_weights(cfg, data, &path);
    let expected = snap_bytes(&reference, "");
    for model in [t.model_v2().unwrap(), t.ema_model_v2().unwrap()] {
        let sparse = model.head.sparse.as_ref().unwrap();
        assert_eq!((sparse.k, sparse.layers.len()), (16, 1));
        let layer = &sparse.layers[0];
        assert!(layer.geo1.bias.is_some() && layer.geo2.bias.is_none());
        assert!(snap_bytes(model, "") == expected);
    }
}

#[test]
fn wsd_onecycle_and_cosine_restarts_build_and_resume_bit_exact() {
    let data = synthetic_data(6, &["circle", "square"], 23, 0.34);
    use LrScheduleKind::{CosineRestarts, OneCycle, Wsd};
    use OptimizerChoice::{Adamw, Musgd, Sgd};
    for (tag, kind, optimizer, warmup_epochs) in [
        ("train-wsd-resume", Wsd, Musgd, 0.5),
        ("train-onecycle-resume", OneCycle, Sgd, 3.0),
        ("train-sgdr-resume", CosineRestarts, Adamw, 0.0),
    ] {
        let mut cfg = TrainConfig { lr_schedule: kind, warmup_epochs, ..small_cfg(optimizer) };
        match kind {
            Wsd => {
                cfg.wsd_decay_fraction = 0.25;
                cfg.wsd_tail = WsdTailKind::Sqrt;
            }
            CosineRestarts => cfg.restarts_cycles = 2,
            _ => {}
        }
        let check = |t: &Trainer| {
            let c = t.schedule().contract();
            match kind {
                Wsd => assert_eq!(
                    (c.kind, c.decay_fraction, c.wsd_tail),
                    (DecayKind::Wsd, Some(0.25), Some(WsdTail::Sqrt))
                ),
                OneCycle => assert_eq!(
                    (c.kind, c.warmup_iters, c.one_cycle_pct_start, c.one_cycle_div_factor),
                    (
                        DecayKind::OneCycle,
                        0,
                        Some(folo_nn::DEFAULT_ONE_CYCLE_PCT_START),
                        Some(folo_nn::DEFAULT_ONE_CYCLE_DIV_FACTOR)
                    )
                ),
                CosineRestarts => assert!(
                    c.kind == DecayKind::CosineRestarts
                        && c.restart_mult == Some(1)
                        && c.restart_period.unwrap() >= 1
                ),
                _ => unreachable!(),
            }
        };
        check(&assert_bit_exact_resume(cfg, data.clone(), tag, check));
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
        let tr = trainer_with_weights(cfg.clone(), data.clone(), &path);
        assert_eq!(
            (tr.model().config().compact_box, tr.ema_model().unwrap().config()),
            (setting.unwrap_or(true), tr.model().config())
        );
    }
    cfg.compact_box = Some(true);
    for arch in ["s", "folo2-n"] {
        cfg.arch = arch.into();
        assert!(cfg.validate().unwrap_err().to_string().contains("compact_box"));
    }
}

#[test]
fn cls_channels_training_resumes_transfers_and_validates() {
    let data = synthetic_data(4, &["circle", "square"], 31, 0.5);
    let mut cfg = small_cfg(OptimizerChoice::Musgd);
    cfg.compact_box = Some(true);
    cfg.cls_channels = Some(80);
    let req = AutoBatchRequest::from_train_config(&cfg, 365, 100, None, None, None).unwrap();
    let mut expected_mc = ModelConfig::new("n", 365).unwrap();
    expected_mc.compact_box = true;
    expected_mc.cls_channels = Some(80);
    let exact_params = crate::model::FoloModel::new(expected_mc.clone()).unwrap().num_parameters();
    assert_eq!(estimate_training_footprint(&req).unwrap().model_params, exact_params);
    let mut o2o_cfg = cfg.clone();
    o2o_cfg.head = crate::model::HeadMode::O2o;
    let o2o_req = AutoBatchRequest::from_train_config(&o2o_cfg, 365, 100, None, None, None).unwrap();
    expected_mc.head = crate::model::HeadMode::O2o.as_str().into();
    let o2o_params = crate::model::FoloModel::new(expected_mc).unwrap().num_parameters();
    assert_eq!(estimate_training_footprint(&o2o_req).unwrap().model_params, o2o_params);

    let resumed = assert_bit_exact_resume(cfg.clone(), data.clone(), "cls-ch-resume", |mid| {
        assert_eq!(mid.model().config().cls_channels, Some(80));
        assert_eq!(mid.ema_model().unwrap().config().cls_channels, Some(80));
    });
    let dir = TestDir::new("cls-ch-transfer");
    let path = dir.join("cls80.folo");
    resumed.save_checkpoint(&path).unwrap();

    // Transfer to 2-class dataset (default c_cls=64 != 80) inherits Some(80) unless overridden.
    for setting in [None, Some(64)] {
        let mut tcfg = cfg.clone();
        tcfg.cls_channels = setting;
        let tr = Trainer::new(
            tcfg,
            data.clone(),
            TrainOptions { weights: Some(path.clone()), ..Default::default() },
        )
        .unwrap();
        assert_eq!(tr.model().config().cls_channels, setting.or(Some(80)));
        assert_eq!(tr.ema_model().unwrap().config(), tr.model().config());
    }
    // Transfer to 80-class dataset keeps canonical cls_channels=None while matching head.c_cls == 80.
    let mut coco_data = data.clone();
    coco_data.classes = (0..80).map(|i| format!("c{i}")).collect();
    let mut t80 = cfg.clone();
    t80.cls_channels = None;
    let tr80 =
        Trainer::new(t80, coco_data, TrainOptions { weights: Some(path.clone()), ..Default::default() })
            .unwrap();
    assert_eq!(tr80.model().config().cls_channels, None);
    assert_eq!(tr80.model().head.c_cls, 80);
    // Cross-scale transfer (folo-n -> folo-s) does not inherit folo-n's cls_channels.
    let mut s_cfg = cfg.clone();
    s_cfg.arch = "folo-s".into();
    s_cfg.compact_box = None;
    s_cfg.cls_channels = None;
    let tr_s =
        Trainer::new(s_cfg, data.clone(), TrainOptions { weights: Some(path.clone()), ..Default::default() })
            .unwrap();
    assert_eq!(tr_s.model().config().cls_channels, None);
    assert_eq!(tr_s.model().head.c_cls, 128);
    // Empty-class dataset still surfaces Error::Dataset rather than ModelConfig's Error::Nn.
    let mut empty_data = data.clone();
    empty_data.classes.clear();
    let mut t_empty = cfg.clone();
    t_empty.cls_channels = None;
    let err = Trainer::new(t_empty, empty_data, TrainOptions { weights: Some(path), ..Default::default() })
        .err()
        .expect("empty classes must fail");
    assert!(matches!(err, crate::error::Error::Dataset(_)), "expected Error::Dataset, got {err:?}");
    // Validation rejects out-of-range and folo2.
    for (arch, val) in [("folo-n", 0), ("folo-n", 4097), ("folo2-n", 80)] {
        let mut bad = cfg.clone();
        bad.arch = arch.into();
        bad.compact_box = None;
        bad.cls_channels = Some(val);
        assert!(bad.validate().unwrap_err().to_string().contains("cls_channels"));
    }
}

#[test]
fn v2_arch_overrides_and_iou_loss_gain_build_and_train() {
    let data = synthetic_data(4, &["circle", "square"], 31, 0.5);
    let mut cfg = tiny_v2_cfg();
    (cfg.v2_plus, cfg.v2_iou_head, cfg.v2_spd_stem, cfg.v2_fullpad, cfg.iou_loss_gain) =
        (Some(true), Some(true), Some(false), Some(false), 1.5);
    let mut t = Trainer::new(cfg, data.clone(), TrainOptions::default()).unwrap();
    let v2c = t.model_v2().expect("folo2").config();
    assert!(
        v2c.plus
            && v2c.iou_head
            && !v2c.spd_stem
            && !v2c.fullpad
            && t.ema_model_v2().expect("ema folo2").config() == v2c
            && t.detector().named_parameters().iter().any(|(n, _)| n.contains("iou_out"))
    );
    let summary = t.run().unwrap();
    assert!(summary.epochs_completed == 1 && summary.epochs[0].train_loss.total.is_finite());

    let dir = TestDir::new("v2-override-transfer");
    let base_ckpt = dir.join("base.folo");
    let base_t = Trainer::new(tiny_v2_cfg(), data.clone(), TrainOptions::default()).unwrap();
    assert!(!base_t.model_v2().unwrap().config().iou_head);
    base_t.save_checkpoint(&base_ckpt).unwrap();

    let xfer_t =
        trainer_with_weights(TrainConfig { v2_iou_head: Some(true), ..tiny_v2_cfg() }, data, &base_ckpt);
    assert!(xfer_t.model_v2().unwrap().config().iou_head);
}

#[test]
fn warm_start_bn_v1() {
    let mut mc = ModelConfig::new("n", 2).unwrap();
    mc.cls_channels = Some(80);
    mc.compact_box = true;
    check_warm_start_bn(mc, small_cfg(OptimizerChoice::Sgd));
}

#[test]
fn warm_start_bn_v2() {
    let mut mc = ModelConfig::new_v2("n", 2).unwrap();
    mc.spd_stem = Some(false);
    check_warm_start_bn(mc, tiny_v2_cfg());
}

fn check_warm_start_bn(mut mc: ModelConfig, mut cfg: TrainConfig) {
    let dir = TestDir::new("warm-start-bn");
    let path = dir.join("init.folo");
    let data = synthetic_data(4, &["circle", "square"], 31, 0.5);
    mc.bn_eps = 1.0 / 1024.0;
    mc.bn_momentum = 0.1;
    let mut src = Detector::new(&mc).unwrap();
    src.set_classes(data.classes.clone()).unwrap();
    folo_nn::io::save_weights(&path, &src.metadata().unwrap(), &src).unwrap();
    cfg.seed = 42;

    // Tensor copies alone cannot check epsilon. Fold the actual layers before any optimizer step.
    let file = ModelFile::open(&path).unwrap();
    let (loaded, _) = Detector::from_file(&file, folo_nn::io::Purpose::Training).unwrap();
    let expected = snap_bytes(&loaded.fused_eval_clone().unwrap(), "");
    let trainer = trainer_with_weights(cfg.clone(), data, &path);
    for det in [trainer.detector(), trainer.ema_detector().unwrap()] {
        let actual = snap_bytes(&det.fused_eval_clone().unwrap(), "");
        assert_eq!(actual.len(), expected.len());
        for ((name, bytes), (want_name, want)) in actual.iter().zip(&expected) {
            assert_eq!(name, want_name);
            assert!(bytes == want, "fused tensor {name} changed at step zero");
        }
        assert_eq!(det.metadata().unwrap().config.bn_momentum, folo_nn::BN_MOMENTUM);
    }

    // Changing the output shape or overriding a block still transfers the BatchNorm statistics.
    if mc.is_v2() {
        cfg.v2_iou_head = Some(true);
    } else {
        cfg.compact_box = Some(false);
    }
    let other = synthetic_data(4, &["circle", "square", "triangle"], 32, 0.5);
    let tuned = trainer_with_weights(cfg, other, &path);
    for det in [tuned.detector(), tuned.ema_detector().unwrap()] {
        let target = det.metadata().unwrap().config;
        assert_eq!((target.num_classes, target.bn_eps), (3, mc.bn_eps));
        if mc.is_v2() {
            assert_eq!((target.spd_stem, target.iou_head), (Some(false), Some(true)));
        } else {
            assert_eq!((target.cls_channels, target.compact_box), (Some(80), false));
        }
    }
}

#[test]
fn warm_start_bn_keeps_the_scratch_default() {
    let dir = TestDir::new("warm-start-scratch");
    let path = dir.join("init.folo");
    let data = synthetic_data(4, &["circle", "square"], 31, 0.5);
    let cfg = small_cfg(OptimizerChoice::Sgd);
    let scratch = Trainer::new(cfg.clone(), data.clone(), TrainOptions::default()).unwrap();
    assert_eq!(scratch.model().config().bn_eps, folo_nn::BN_EPS);
    scratch.model().save(&path).unwrap();
    let tuned = trainer_with_weights(cfg, data, &path);
    assert_eq!(tuned.model().config().bn_eps, folo_nn::BN_EPS);
}

#[test]
fn warm_start_bn_keeps_defaults_for_other_scales_and_families() {
    let dir = TestDir::new("warm-start-defaults");
    let path = dir.join("init.folo");
    let data = synthetic_data(4, &["circle", "square"], 31, 0.5);
    let mut mc = ModelConfig::new("n", 2).unwrap();
    mc.bn_eps = 0.0002;
    FoloModel::new(mc).unwrap().save(&path).unwrap();
    for arch in ["folo2-n", "folo-s"] {
        let cfg = TrainConfig { arch: arch.into(), ..small_cfg(OptimizerChoice::Sgd) };
        let trainer = trainer_with_weights(cfg, data.clone(), &path);
        assert_eq!(trainer.detector().metadata().unwrap().config.bn_eps, folo_nn::BN_EPS);
    }
}

#[test]
fn transfer_load_ema_and_bias_lr_cap_warm_start() {
    let dir = TestDir::new("transfer-ema-cap");
    let data = synthetic_data(4, &["circle", "square"], 41, 0.5);
    let ckpt = dir.join("ckpt.folo");

    // Train 1 epoch so EMA and live model weights diverge, then amplify the difference cleanly.
    let mut src = Trainer::new(
        TrainConfig { epochs: 1, ..small_cfg(OptimizerChoice::Musgd) },
        data.clone(),
        TrainOptions::default(),
    )
    .unwrap();
    src.run().unwrap();
    {
        let _g = folo_core::no_grad();
        src.model().backbone.stem.conv.weight.update_f32(|w| w.iter_mut().for_each(|v| *v += 0.5)).unwrap();
    }
    src.save_checkpoint(&ckpt).unwrap();

    let (live_stem, ema_stem) = (
        f32v(&src.model().backbone.stem.conv.weight),
        f32v(&src.ema_model().unwrap().backbone.stem.conv.weight),
    );
    assert_ne!(live_stem, ema_stem, "fixture requires distinct live and EMA weights");

    // 1. Default (`transfer_load_ema = false`): loads live model weights, keeps default warmup_bias_lr = 0.1.
    let cfg_live =
        TrainConfig { warmup_epochs: 1.0, warmup_bias_lr: 0.1, ..small_cfg(OptimizerChoice::Musgd) };
    let t_live = trainer_with_weights(cfg_live.clone(), data.clone(), &ckpt);
    assert!(
        f32v(&t_live.model().backbone.stem.conv.weight) == live_stem
            && (t_live.optimizer().warmup_bias_lr - 0.1).abs() < 1e-12
    );

    // 2. Continuation-safe (`transfer_load_ema = true`, `transfer_bias_lr_cap = Some(0.01)`).
    let t_ema = trainer_with_weights(
        TrainConfig { transfer_load_ema: true, transfer_bias_lr_cap: Some(0.01), ..cfg_live },
        data,
        &ckpt,
    );
    let bias_g = t_ema.param_groups().iter().find(|g| g.name == "bias").expect("bias group");
    assert!(
        f32v(&t_ema.model().backbone.stem.conv.weight) == ema_stem
            && f32v(&t_ema.ema_model().unwrap().backbone.stem.conv.weight) == ema_stem
            && (t_ema.optimizer().warmup_bias_lr - 0.01).abs() < 1e-12
            && (t_ema.schedule().contract().warmup_bias_lr - 0.01).abs() < 1e-12
            && (t_ema.schedule().lr_at(0, bias_g) - 0.01).abs() < 1e-12
    );

    let file = ModelFile::open(&ckpt).unwrap();
    let fresh = crate::model::Detector::new(&ModelConfig::new("n", 2).unwrap()).unwrap();
    assert_eq!(fresh.transfer_from_with_ema(&file, true).unwrap().source, folo_nn::io::Source::Ema);
}

fn check_recalibration(data: &TrainData, freeze_backbone: bool) {
    for is_v2 in [false, true] {
        let mc = if is_v2 { ModelConfig::new_v2("n", 2).unwrap() } else { ModelConfig::new("n", 2).unwrap() };
        let mut det = crate::model::Detector::new(&mc).unwrap();
        det.set_classes(data.classes.clone()).unwrap();
        det.set_imgsz(64);
        det.eval();

        // Give frozen and recalibrated layers distinct sentinel statistics.
        let frozen = |name: &str| freeze_backbone && name.starts_with("backbone.");
        let (mut total, mut skipped) = (0, 0);
        {
            let _g = folo_core::no_grad();
            det.for_each_module(&mut |name, m| {
                if let Some(bn) = (m as &dyn std::any::Any).downcast_ref::<BatchNorm2d>() {
                    total += 1;
                    let (mean, var) = if frozen(name) {
                        skipped += 1;
                        (1.25, 2.5)
                    } else {
                        (99.0, 77.0)
                    };
                    folo_nn::init::constant_(&bn.running_mean, mean).unwrap();
                    folo_nn::init::constant_(&bn.running_var, var).unwrap();
                }
            });
        }
        let params_before = detector_param_bytes(&det);
        let report = if freeze_backbone {
            assert!(skipped > 0 && total > skipped);
            let before = bn_running_bytes(&det, "backbone.");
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
            assert_eq!((report.layers, bn_running_bytes(&det, "backbone.")), (total - skipped, before));
            report
        } else {
            recalibrate_bn_stats(&det, data.train.clone(), 64, 2, 0, 123, 2).unwrap()
        };
        assert!(
            report.layers > 0
                && report.batches == 2
                && report.images == 4
                && !report.restored_on_nonfinite
                && !det.is_training()
                && detector_param_bytes(&det) == params_before
                && RunningStats::all_finite(&det).unwrap()
        );
        det.for_each_module(&mut |name, m| {
            if !frozen(name)
                && let Some(bn) = (m as &dyn std::any::Any).downcast_ref::<BatchNorm2d>()
            {
                let (rm, rv) = (f32v(&bn.running_mean), f32v(&bn.running_var));
                assert!(
                    rm.iter().all(|v| v.is_finite())
                        && rv.iter().all(|v| v.is_finite() && *v >= 0.0)
                        && rm.iter().any(|&v| (v - 99.0).abs() > 1e-2)
                        && rv.iter().any(|&v| (v - 77.0).abs() > 1e-2),
                    "BN layer {name} did not update"
                );
            }
        });
        if freeze_backbone {
            continue;
        }
        let before_nan = bn_running_bytes(&det, "");
        let first_conv_weight =
            det.named_parameters().into_iter().find(|(n, _)| n.ends_with(".conv.weight")).unwrap().1;
        {
            let _g = folo_core::no_grad();
            folo_nn::init::constant_(&first_conv_weight, f32::NAN).unwrap();
        }
        let nan_rep = recalibrate_bn_stats(&det, data.train.clone(), 64, 2, 0, 123, 1).unwrap();
        assert!(
            nan_rep.restored_on_nonfinite
                && !det.is_training()
                && RunningStats::all_finite(&det).unwrap()
                && bn_running_bytes(&det, "") == before_nan
        );
    }
}

#[test]
fn ema_bn_recalibrate_updates_stats_preserves_weights_and_guards_nonfinite() {
    let data = synthetic_data(6, &["circle", "square"], 53, 0.34);

    check_recalibration(&data, false);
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

fn train_recalibrated(mut cfg: TrainConfig, data: TrainData) -> (Trainer, LogBuffer) {
    cfg.ema_bn_recalibrate_batches = 2;
    let epochs = cfg.epochs;
    let (logs, sink) = collect_log_sink();
    let mut t = Trainer::new(cfg, data, TrainOptions { events: Some(sink), ..Default::default() }).unwrap();
    assert_eq!(t.run().unwrap().epochs_completed, epochs);
    (t, logs)
}

fn compare_recalibration(cfg: TrainConfig, data: &TrainData) -> (Trainer, Trainer, LogBuffer) {
    let mut baseline = Trainer::new(cfg.clone(), data.clone(), TrainOptions::default()).unwrap();
    assert_eq!(baseline.run().unwrap().epochs_completed, cfg.epochs);
    let (recal, logs) = train_recalibrated(cfg, data.clone());
    assert_eq!(
        snap_bytes(recal.detector(), ""),
        snap_bytes(baseline.detector(), ""),
        "recalibration changed live tensors"
    );
    (baseline, recal, logs)
}

fn closed_mosaic(epochs: u32, freeze: bool) -> TrainConfig {
    TrainConfig {
        epochs,
        bn_freeze_close_mosaic: freeze,
        augment: folo_data::AugmentConfig {
            mosaic: 1.0,
            close_mosaic: epochs / 2,
            ..folo_data::AugmentConfig::none()
        },
        ..small_cfg(OptimizerChoice::Musgd)
    }
}

#[track_caller]
fn assert_info_log(logs: &LogBuffer, must_contain: &[&str], must_not_contain: Option<&str>) {
    let msgs = logs.lock().unwrap();
    assert!(
        msgs.iter()
            .any(|(lvl, m)| *lvl == folo_api::LogLevel::Info && must_contain.iter().all(|s| m.contains(s))),
        "missing info log matching {must_contain:?}; logs: {msgs:?}"
    );
    if let Some(ban) = must_not_contain {
        assert!(
            !msgs.iter().any(|(_, m)| m.contains(ban)),
            "unexpected log containing `{ban}`; logs: {msgs:?}"
        );
    }
}

#[track_caller]
fn assert_skipped(logs: LogBuffer, epochs: impl IntoIterator<Item = u32>) {
    for ep in epochs {
        let expected = format!(
            "epoch {ep}: skipped EMA BatchNorm recalibration because bn_freeze_close_mosaic froze BatchNorm running statistics"
        );
        assert_info_log(&logs, &[&expected], Some("recalibrated"));
    }
}
#[test]
fn bn_freeze_close_mosaic_skips_ema_bn_recalibrate_and_keeps_stats_aligned() {
    let data = synthetic_data(6, &["circle", "square"], 59, 0.34);
    let base = closed_mosaic(4, true);
    TrainConfig { ema_bn_recalibrate_batches: 2, ..base.clone() }.validate().unwrap();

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

    let (baseline, guarded, logs) = compare_recalibration(base, &data);
    assert_eq!(bn_running_bytes(baseline.detector(), ""), frozen_live_bn);
    assert_eq!(
        snap_bytes(guarded.ema_detector().unwrap(), ""),
        snap_bytes(baseline.ema_detector().unwrap(), "")
    );
    assert_skipped(logs, 3..=4);

    let mut no_mosaic = small_cfg(OptimizerChoice::Musgd);
    (no_mosaic.epochs, no_mosaic.bn_freeze_close_mosaic) = (1, true);
    let (_, nm_logs) = train_recalibrated(no_mosaic, data);
    assert_info_log(&nm_logs, &["epoch 1: recalibrated"], Some("skipped EMA BatchNorm recalibration"));
}

#[test]
fn ema_bn_recalibrate_runs_when_bn_freeze_close_mosaic_is_false() {
    let data = synthetic_data(6, &["circle", "square"], 61, 0.34);
    let (baseline, recal, logs) = compare_recalibration(closed_mosaic(4, false), &data);
    assert_ne!(
        bn_running_bytes(recal.ema_detector().unwrap(), ""),
        bn_running_bytes(baseline.ema_detector().unwrap(), "")
    );
    assert!(RunningStats::all_finite(recal.ema_detector().unwrap()).unwrap());
    for ep in [3, 4] {
        assert_info_log(
            &logs,
            &[&format!("epoch {ep}: recalibrated "), " EMA BatchNorm layers over 2 clean batches"],
            Some("skipped EMA BatchNorm recalibration"),
        );
    }
}

#[test]
fn ema_bn_recalibrate_preserves_frozen_backbone_during_freeze_backbone_epochs() {
    let data = synthetic_data(6, &["circle", "square"], 67, 0.34);
    check_recalibration(&data, true);

    let mut cfg_base = small_cfg(OptimizerChoice::Musgd);
    (cfg_base.epochs, cfg_base.freeze_backbone_epochs) = (1, 1);
    let (tr_base, tr_recal, logs) = compare_recalibration(cfg_base, &data);
    let (eb, er) = (tr_base.ema_detector().unwrap(), tr_recal.ema_detector().unwrap());
    assert_eq!(snap_bytes(er, "backbone."), snap_bytes(eb, "backbone."));
    for prefix in ["neck.", "head."] {
        assert_ne!(bn_running_bytes(er, prefix), bn_running_bytes(eb, prefix), "{prefix}");
    }
    assert_info_log(
        &logs,
        &["non-backbone EMA BatchNorm layers", "backbone frozen by freeze_backbone_epochs"],
        None,
    );

    let (t_both_base, t_both_recal, both_logs) =
        compare_recalibration(TrainConfig { freeze_backbone_epochs: 2, ..closed_mosaic(2, true) }, &data);
    assert_eq!(
        snap_bytes(t_both_recal.ema_detector().unwrap(), ""),
        snap_bytes(t_both_base.ema_detector().unwrap(), "")
    );
    assert_skipped(both_logs, [2]);
}

#[test]
fn trainer_transfer_match_classes_populates_live_ema_preserves_focal_prior_and_logs() {
    use folo_data::{BBox, Image, InMemoryDataset, Sample, Split};
    use std::sync::Arc;

    let make_data = |names: &[&str]| {
        let classes: Vec<String> = names.iter().map(|&s| s.to_string()).collect();
        let sample = |xy, wh| Sample {
            image: Image::new(64, 64, [0; 3]),
            boxes: vec![BBox::new(0, xy, xy, wh, wh)],
            weights: None,
        };
        let split = |split| {
            Arc::new(InMemoryDataset {
                samples: vec![sample(0.5, 0.3), sample(0.4, 0.2)],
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
    (src_cfg.v2_fdr_loops, src_cfg.v2_fdr_cls_ctx, src_cfg.v2_iou_head) = (Some(1), Some(true), Some(true));
    let src = Trainer::new(src_cfg, src_data, TrainOptions::default()).unwrap();
    {
        let _g = folo_core::no_grad();
        let stamp = |det: &crate::model::Detector, base: f32| {
            for (name, p) in det.named_parameters() {
                if folo_nn::io::is_class_output(&name) {
                    let dims = p.dims();
                    let row_len: usize = dims[1..].iter().product();
                    let v: Vec<f32> = (0..dims[0])
                        .flat_map(|c| (0..row_len).map(move |j| base + c as f32 * 10.0 + j as f32 * 0.01))
                        .collect();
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
        (cfg.transfer_match_classes, cfg.transfer_load_ema, cfg.ema, cfg.loss.mal_gamma) =
            (true, load_ema, true, 1.5);
        let tr = trainer_with_weights(cfg, dst_data.clone(), &ckpt);
        assert!(tr.pending_logs.iter().any(|(_, m)| {
            m.contains("partially transferred 8 classification output tensors by class name")
                && !m.contains("keep their fresh initialisation")
        }));
        assert!(tr.pending_logs.iter().any(|(_, m)| {
            m.contains("matched 3 of 4 classes by name across 8 classification output tensors")
        }));

        for det in [tr.detector(), tr.ema_detector().unwrap()] {
            let params: std::collections::HashMap<_, _> = det.named_parameters().into_iter().collect();
            let check_rows = |v: &[f32], stride: usize, row2: Option<f32>, tag: &str| {
                for (i, want) in
                    [(0, Some(base + 20.0)), (1, Some(base + 10.0)), (2, row2), (3, Some(base + 40.0))]
                {
                    if let Some(w) = want {
                        assert!((v[i * stride] - w).abs() < 1e-5, "{tag} row {i}");
                    }
                }
            };
            for lv in ["p3", "p4", "p5"] {
                check_rows(&f32v(&params[&format!("head.cls.{lv}.out.bias")]), 1, Some(-4.595_12), lv);
                let w = f32v(&params[&format!("head.cls.{lv}.out.weight")]);
                check_rows(&w, w.len() / 4, None, lv);
            }
            let fdr = f32v(&params["head.fdr.cls_delta.bias"]);
            check_rows(&fdr, 1, None, "fdr");
            assert!(fdr[2].abs() < 1e-6, "unmatched FDR cls_delta bias stays zero-init");
        }
    }

    let mut cfg_off = tiny_v2_cfg();
    cfg_off.loss.mal_gamma = 1.5;
    let tr_off = trainer_with_weights(cfg_off, dst_data, &ckpt);
    assert!(!tr_off.pending_logs.iter().any(|(_, msg)| msg.contains("matched ")));
    let p3_b = f32v(
        &tr_off
            .detector()
            .named_parameters()
            .into_iter()
            .find(|(n, _)| n == "head.cls.p3.out.bias")
            .unwrap()
            .1,
    );
    assert!(p3_b.iter().all(|&v| (v - (-4.595_12)).abs() < 1e-5));
}
