//! End-to-end `folo2-*` (FOLO v2-Iso) parity tests across `.folo` IO, `Trainer`, EMA, bit-exact checkpoint
//! save/resume, opt-in `iou_head` supervision + fusion, `auto_batch` VRAM probing, `Evaluator` diagnostics,
//! and `Predictor` (single, batch, SAHI tiled, TTA, ByteTrack, and GPU).

use std::sync::Arc;

use folo_api::RunStatus;
use folo_core::Device;
use folo_data::synthetic::{SyntheticConfig, SyntheticDataset};
use folo_data::{AugmentConfig, Dataset, Image, Split};
use folo_nn::io::{FOLO2_SPEC, FOLO2_SPEC_LEGACY, FileKind, FloatDType, ModelFile, Purpose};
use folo_nn::optim::OptimKind;
use folo_test_support::TestDir;
use folo_vision::export::onnx::{OnnxOptions, export_v2};
use folo_vision::metrics::EvalConfig;
use folo_vision::model::quant::Method;
use folo_vision::tile::TileConfig;
use folo_vision::track::TrackConfig;
use folo_vision::train::{
    AutoBatchRequest, OptimizerChoice, ResumeOverrides, TrainConfig, Trainer, auto_batch_plan,
    estimate_training_footprint,
};
use folo_vision::tta::TtaConfig;
use folo_vision::val::{ValConfig, validate_detector, validate_v2};
use folo_vision::{Detector, Precision, PredictConfig, Predictor};

use crate::*;

const MIB: u64 = 1 << 20;
const GIB: u64 = 1 << 30;

fn shapes(train: usize, val: usize) -> SyntheticConfig {
    shapes_cfg(train, val, 64, 7, &["circle", "square"])
}

fn f2_cfg(epochs: u32, head: HeadMode) -> TrainConfig {
    TrainConfig {
        arch: "folo2-n".into(),
        head,
        device: "cpu".into(),
        batch: 2,
        nbs: 4,
        warmup_epochs: 1.0,
        workers: 1,
        augment: AugmentConfig { close_mosaic: 1, ..AugmentConfig::default() },
        ..micro_train_cfg(epochs)
    }
}

fn iou_w0(m: &FoloV2Model) -> Vec<f32> {
    f32s(&m.head.levels[0].box_branch.iou_out.as_ref().unwrap().weight)
}

#[test]
fn folo2_trainer_default_recipe_ema_and_bit_exact_resume() {
    let ds = shapes(5, 2);
    let data = synth_train_data(&ds);
    let (dir_a, dir_b) = (TestDir::new("folo2-e2e-cont"), TestDir::new("folo2-e2e-resume"));
    let cfg = TrainConfig {
        device: "cpu".into(),
        epochs: 2,
        batch: 2,
        nbs: 4,
        imgsz: 64,
        warmup_epochs: 1.0,
        workers: 1,
        augment: AugmentConfig { close_mosaic: 1, ..Default::default() },
        ..TrainConfig::for_arch("folo2-n")
    };
    let (log_a, log_b2) = run_and_assert_resume_bit_exact_with(
        cfg,
        &data,
        &dir_a,
        &dir_b,
        "folo2 resume",
        |a| {
            assert!(a.detector().is_v2() && a.model_v2().is_some() && a.ema_model_v2().is_some());
            assert_eq!(
                (a.optimizer().kind, a.optimizer().lr0),
                (OptimKind::MuSgd, folo_nn::optim::AUTO_V2_SCRATCH_LR0)
            );
        },
        |b2| assert!(b2.detector().is_v2() && b2.optimizer().lr0 == folo_nn::optim::AUTO_V2_SCRATCH_LR0),
    );
    let (ep_a, ep_b2) = (epochs_of(&log_a), epochs_of(&log_b2));
    assert_eq!(
        (ep_a[1].train_loss.total.to_bits(), ep_a[1].val.map50_95.to_bits()),
        (ep_b2[0].train_loss.total.to_bits(), ep_b2[0].val.map50_95.to_bits())
    );

    // Explicit AdamW bit-exact resume on v2
    let (da_w, db_w) = (TestDir::new("folo2-adamw-cont"), TestDir::new("folo2-adamw-resume"));
    let cfg_w = TrainConfig {
        optimizer: OptimizerChoice::Adamw,
        cautious_wd: false,
        lr0: 1e-3,
        ..TrainConfig {
            device: "cpu".into(),
            epochs: 2,
            batch: 2,
            nbs: 4,
            imgsz: 64,
            warmup_epochs: 1.0,
            workers: 1,
            augment: AugmentConfig { close_mosaic: 1, ..Default::default() },
            ..TrainConfig::for_arch("folo2-n")
        }
    };
    run_and_assert_resume_bit_exact_with(
        cfg_w,
        &data,
        &da_w,
        &db_w,
        "folo2 adamw resume",
        |a| assert_eq!(a.optimizer().kind, OptimKind::AdamW),
        |b2| assert_eq!(b2.optimizer().kind, OptimKind::AdamW),
    );

    let mf = ModelFile::open(dir_a.join("weights/last.folo")).unwrap();
    let meta = mf.metadata();
    assert!(
        (meta.kind, meta.arch.as_str(), meta.imgsz) == (FileKind::Checkpoint, "folo2-n", 64)
            && meta.config.is_v2()
            && mf.tensor_infos().iter().any(|i| i.name.starts_with("ema."))
    );

    // Legacy auto_rule=3 -> AdamW, explicit cautious_wd with AdamW rejected
    let r3_cfg = TrainConfig {
        auto_rule: 3,
        epochs: 1,
        batch: 2,
        nbs: 4,
        imgsz: 64,
        workers: 1,
        device: "cpu".into(),
        ..TrainConfig::for_arch("folo2-n")
    };
    let r3_tr = Trainer::new(r3_cfg, data.clone(), train_opts(None).0).unwrap();
    assert!(
        r3_tr.optimizer().kind == OptimKind::AdamW
            && (r3_tr.run_config()["optimizer"]["weight_decay"].as_f64().unwrap() - 0.0005).abs() < 1e-12
    );
    let adam_cfg = TrainConfig {
        epochs: 1,
        batch: 2,
        nbs: 4,
        imgsz: 64,
        workers: 1,
        device: "cpu".into(),
        ..TrainConfig::for_arch_and_optimizer("folo2-n", OptimizerChoice::Adamw)
    };
    assert!(Trainer::new(TrainConfig { cautious_wd: true, ..adam_cfg }, data, train_opts(None).0).is_err());
}

#[test]
fn folo2_o2o_training_export_transfer_and_predictor_e2e() {
    let (ds_cfg, dir) = (shapes(4, 2), TestDir::new("folo2-o2o-e2e"));
    let cfg = TrainConfig {
        optimizer: OptimizerChoice::Musgd,
        lr0: 0.005,
        warmup_epochs: 0.0,
        augment: AugmentConfig::none(),
        ..f2_cfg(2, HeadMode::O2o)
    };
    let mut trainer = Trainer::new(cfg, synth_train_data(&ds_cfg), train_opts(Some(&dir)).0).unwrap();
    assert_eq!((trainer.run().unwrap().status, trainer.epochs_completed()), (RunStatus::Completed, 2));

    let trained_v2 = trainer.model_v2().unwrap();
    let (exp_f32, exp_f16) = (dir.join("export_f32.folo"), dir.join("export_f16.folo"));
    trained_v2.export(&exp_f32, FloatDType::F32).unwrap();
    trained_v2.export(&exp_f16, FloatDType::F16).unwrap();
    let (mf32, mf16) = (ModelFile::open(&exp_f32).unwrap(), ModelFile::open(&exp_f16).unwrap());
    assert!(
        mf32.metadata().fused
            && mf32.metadata().arch == "folo2-n"
            && mf16.metadata().dtype == FloatDType::F16
    );

    // Transfer to new class count + o2m -> o2o transfer + v1 rejection of folo2 files
    let rep = v2_model(v2_cfg("n", 5).with_head(HeadMode::O2o), None)
        .transfer_from(&ModelFile::open(dir.join("weights/last.folo")).unwrap())
        .unwrap();
    assert!(!rep.loaded.is_empty() && rep.missing.contains(&"head.o2o.p3.suppress.alpha_raw".into()));
    let o2m_path = dir.join("o2m_src.folo");
    let (mut o2m_src, mut o2o_dst) =
        (v2_model(v2_cfg("n", 2), None), v2_model(v2_cfg("n", 2).with_head(HeadMode::O2o), None));
    o2m_src.set_classes(ds_cfg.classes.clone()).unwrap();
    o2o_dst.set_classes(ds_cfg.classes.clone()).unwrap();
    o2m_src.save(&o2m_path).unwrap();
    assert!(
        o2o_dst
            .transfer_from(&ModelFile::open(&o2m_path).unwrap())
            .unwrap()
            .loaded
            .iter()
            .any(|n| n == "head.o2o.p3.cls.out.weight")
    );
    assert!(
        FoloModel::new(ModelConfig::new_v2("n", 2).unwrap()).is_err()
            && FoloModel::from_file(&mf32, Purpose::Inference).is_err()
    );

    // Predictor single/batch/SAHI/TTA/ByteTrack + custom reg_max/in_channels round-trip
    let p = Predictor::open(&exp_f32, PredictConfig { imgsz: 64, ..Default::default() }).unwrap();
    assert!(p.detector().is_v2() && p.arch() == "folo2-n");
    let val_ds = SyntheticDataset::new(ds_cfg, Split::Val).unwrap();
    let (img0, img1) = (val_ds.get(0).unwrap().image, val_ds.get(1).unwrap().image);
    assert_eq!(
        p.predict_batch(&[img0.clone(), img1.clone()]).unwrap()[0].detections.len(),
        p.predict(&img0).unwrap().detections.len()
    );
    assert!(
        p.predict_tiled(&Image::new(160, 128, [128; 3]), &TileConfig::new(64)).unwrap().timing.total_ms
            >= 0.0
    );
    assert_eq!(p.predict_batch_tta(&[img0.clone(), img1.clone()], &TtaConfig::flip_only()).unwrap().len(), 2);
    assert_eq!(p.predict_sequence(&[img0, img1], &TrackConfig::default()).unwrap().len(), 2);

    let mut custom_cfg = v2_cfg("n", 2);
    (custom_cfg.reg_max, custom_cfg.in_channels) = (8, 1);
    let custom_path = dir.join("custom_v2.folo");
    v2_model(custom_cfg.clone(), None).save(&custom_path).unwrap();
    assert_eq!(FoloV2Model::open(&custom_path).unwrap().config(), &custom_cfg);
}

#[test]
fn folo2_iou_head_supervision_validation_and_legacy_spec2_round_trip() {
    let (ds_cfg, dir) = (shapes(4, 3), TestDir::new("folo2-iou-legacy"));
    let mut v2 = v2_model(v2_cfg("n", 2).with_iou_head(true), None);
    v2.set_classes(ds_cfg.classes.clone()).unwrap();
    v2.set_imgsz(64);
    let iou_w_before = iou_w0(&v2);

    let val_ds: Arc<dyn Dataset> = Arc::new(SyntheticDataset::new(ds_cfg.clone(), Split::Val).unwrap());
    let v2_fused = v2.fused_eval_clone().unwrap();
    let vcfg = ValConfig { eval: EvalConfig::with_diagnostics(), workers: 1, ..ValConfig::new(64, 2) };
    let val_res = validate_v2(&v2_fused, val_ds.clone(), &vcfg).unwrap();
    let det_res = validate_detector(&Detector::from(v2_fused), val_ds, &vcfg).unwrap();
    assert_eq!(
        (val_res.report.map50_95.to_bits(), val_res.report.image_diagnostics.len()),
        (det_res.report.map50_95.to_bits(), 3)
    );

    let (iou_path, ckpt_path, td) =
        (dir.join("folo2_iou.folo"), dir.join("iou_ckpt.folo"), synth_train_data(&ds_cfg));
    v2.save(&iou_path).unwrap();
    let train_cfg = TrainConfig {
        batch: 2,
        nbs: 2,
        warmup_epochs: 0.0,
        augment: AugmentConfig::none(),
        ..f2_cfg(1, HeadMode::O2m)
    };
    save_v2_iou_seed_checkpoint(&ckpt_path, &train_cfg, &td);
    let mut resumed =
        Trainer::resume(&ckpt_path, td, train_opts(Some(&dir)).0, ResumeOverrides::default()).unwrap();
    assert!(
        resumed.model_v2().unwrap().config().iou_head
            && resumed.run().unwrap().status == RunStatus::Completed
            && iou_w_before != iou_w0(resumed.model_v2().unwrap())
    );
    let mut ft_opts = train_opts(None).0;
    ft_opts.weights = Some(iou_path);
    let mut ft = Trainer::new(train_cfg, synth_train_data(&ds_cfg), ft_opts).unwrap();
    let ft_before = iou_w0(ft.model_v2().unwrap());
    assert!(
        ft.model_v2().unwrap().config().iou_head
            && ft.run().unwrap().status == RunStatus::Completed
            && ft_before != iou_w0(ft.model_v2().unwrap())
    );

    // Legacy spec=2 save/load/export/onnx/int8/resume round-trip
    let x = rand_img_tensor(1, 64, 64, 99);
    for scale in ["n", "m"] {
        let mut model = v2_model(v2_cfg(scale, 3).with_spec(FOLO2_SPEC_LEGACY), Some(11));
        model.set_classes(vec!["a".into(), "b".into(), "c".into()]).unwrap();
        let (unfused_p, fused_p) =
            (dir.join(format!("leg-{scale}-u.folo")), dir.join(format!("leg-{scale}-f.folo")));
        model.save(&unfused_p).unwrap();
        let (reloaded, rep) =
            FoloV2Model::from_file(&ModelFile::open(&unfused_p).unwrap(), Purpose::Training).unwrap();
        assert!(
            rep.missing.is_empty()
                && reloaded.config().spec == FOLO2_SPEC_LEGACY
                && reloaded.num_parameters() == model.num_parameters()
        );
        model.export(&fused_p, FloatDType::F32).unwrap();
        let mut opened = FoloV2Model::open(&fused_p).unwrap();
        assert!(
            opened.is_fused()
                && opened.config().spec == FOLO2_SPEC_LEGACY
                && !export_v2(&opened, &OnnxOptions::new(64)).unwrap().bytes.is_empty()
        );
        opened.set_int8(Some(calibrate_v2(&opened, &x, Method::MinMax))).unwrap();
        let _ = opened.forward(&x).unwrap();
    }
    let (data, run_dir) = (synth_train_data(&shapes(4, 2)), TestDir::new("folo2-leg-resume"));
    let mut opts1 = train_opts(Some(&run_dir)).0;
    opts1.weights = Some(dir.join("leg-n-u.folo"));
    opts1.after_epoch = Some(Box::new(StopAfter(1)));
    let mut t1 = Trainer::new(f2_cfg(2, HeadMode::O2m), data.clone(), opts1).unwrap();
    assert_eq!(
        (t1.model_v2().unwrap().config().spec, t1.run().unwrap().epochs_completed),
        (FOLO2_SPEC_LEGACY, 1)
    );
    let mut t2 = Trainer::resume(
        run_dir.join("weights/last.folo"),
        data,
        train_opts(Some(&run_dir)).0,
        ResumeOverrides::default(),
    )
    .unwrap();
    assert_eq!(
        (t2.model_v2().unwrap().config().spec, t2.run().unwrap().epochs_completed),
        (FOLO2_SPEC_LEGACY, 2)
    );
}

#[test]
fn auto_batch_folo2_param_count_plan_and_gpu_amp_smoke() {
    for scale in ["n", "s", "m", "l", "x"] {
        for (head, nc) in [(HeadMode::O2m, 80), (HeadMode::O2o, 4)] {
            let mut mconf = ModelConfig::new_v2(scale, nc).unwrap();
            mconf.head = head.as_str().into();
            let model = v2_model(FoloV2Config::from_model_config(&mconf).unwrap(), None);
            let fp = estimate_training_footprint(&AutoBatchRequest {
                num_classes: nc,
                head,
                ..base_auto_batch_req(&format!("folo2-{scale}"))
            })
            .unwrap();
            assert_eq!(fp.model_params, model.num_parameters(), "folo2-{scale} {head:?}");
        }
        for (spec, plus) in [(FOLO2_SPEC, true), (FOLO2_SPEC_LEGACY, false), (FOLO2_SPEC_LEGACY, true)] {
            let mut mconf = ModelConfig::new_v2_spec(scale, 80, spec).unwrap();
            mconf.plus = Some(plus);
            let model = v2_model(FoloV2Config::from_model_config(&mconf).unwrap(), None);
            assert_eq!(
                estimate_training_footprint(
                    &base_auto_batch_req(&format!("folo2-{scale}")).with_model_config(mconf)
                )
                .unwrap()
                .model_params,
                model.num_parameters()
            );
        }
    }
    let req = AutoBatchRequest { requested_batch: 32, ..base_auto_batch_req("folo2-s") };
    let tight = auto_batch_plan(&req, &mem_budget(Some(6 * GIB), 512 * MIB, 512 * MIB)).unwrap();
    let generous = auto_batch_plan(&req, &mem_budget(Some(24 * GIB), 2 * GIB, 2 * GIB)).unwrap();
    assert!(tight.fits && generous.fits && tight.chosen_batch < generous.chosen_batch);

    let _lock = gpu_lock();
    let Some(dev) = gpu_dev() else { return };
    let (ds_cfg, dir) = (shapes(4, 2), TestDir::new("folo2-gpu-smoke"));
    let cfg = TrainConfig {
        device: "gpu".into(),
        amp: folo_vision::train::amp_support(dev).is_ok(),
        batch: 2,
        nbs: 2,
        warmup_epochs: 0.0,
        augment: AugmentConfig::none(),
        ..f2_cfg(1, HeadMode::O2m)
    };
    let mut trainer = Trainer::new(cfg, synth_train_data(&ds_cfg), train_opts(Some(&dir)).0).unwrap();
    assert_eq!(trainer.run().unwrap().status, RunStatus::Completed);
    let prec = if folo_core::backend::computes_f16(dev) { Precision::F16 } else { Precision::F32 };
    let pred = Predictor::open_on(
        dir.join("weights/last.folo"),
        PredictConfig { imgsz: 64, ..Default::default() },
        dev,
        prec,
    )
    .unwrap();
    assert!(pred.detector().is_v2() && pred.detector().device() == dev && Device::Gpu(0) == dev);
    let _ = pred.predict(&SyntheticDataset::new(ds_cfg, Split::Val).unwrap().get(0).unwrap().image).unwrap();
}
