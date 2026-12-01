//! End-to-end `folo2-*` (FOLO v2-Iso) parity tests across `.folo` IO, `Trainer`, EMA, bit-exact checkpoint
//! save/resume, opt-in `iou_head` supervision + fusion, `auto_batch` VRAM probing, `Evaluator` diagnostics,
//! and `Predictor` (single, batch, SAHI tiled, TTA, ByteTrack, and GPU).

mod common;

use std::sync::Arc;

use common::{
    StopAfter, assert_ckpts_eq, base_auto_batch_req, calibrate_v2, epochs_of, f32s, rand_img_tensor,
    save_v2_iou_seed_checkpoint, shapes_cfg, synth_train_data, train_opts,
};
use folo_api::RunStatus;
use folo_core::Device;
use folo_data::synthetic::{SyntheticConfig, SyntheticDataset};
use folo_data::{AugmentConfig, Dataset, Image, Split};
use folo_gpu::{MemoryBudget, MemoryLimits, MemoryUsage};
use folo_nn::Module;
use folo_nn::io::{FOLO2_SPEC, FOLO2_SPEC_LEGACY, FileKind, FloatDType, ModelConfig, ModelFile, Purpose};
use folo_nn::optim::OptimKind;
use folo_test_support::TestDir;
use folo_vision::export::onnx::{OnnxOptions, export_v2};
use folo_vision::metrics::EvalConfig;
use folo_vision::model::HeadMode;
use folo_vision::model::quant::Method;
use folo_vision::tile::TileConfig;
use folo_vision::track::TrackConfig;
use folo_vision::train::{
    AutoBatchRequest, OptimizerChoice, ResumeOverrides, TrainConfig, Trainer, auto_batch_plan,
    estimate_training_footprint,
};
use folo_vision::tta::{PredictOptions, TtaConfig};
use folo_vision::val::{ValConfig, validate_detector, validate_v2};
use folo_vision::{Detector, FoloModel, FoloV2Config, FoloV2Model, Precision, PredictConfig, Predictor};

const MIB: u64 = 1 << 20;
const GIB: u64 = 1 << 30;

fn shapes(train: usize, val: usize, imgsz: u32) -> SyntheticConfig {
    shapes_cfg(train, val, imgsz, 7, &["circle", "square"])
}

fn folo2_config(epochs: u32, head: HeadMode) -> TrainConfig {
    TrainConfig {
        arch: "folo2-n".into(),
        head,
        device: "cpu".into(),
        epochs,
        batch: 2,
        nbs: 4,
        imgsz: 64,
        optimizer: OptimizerChoice::Adamw,
        lr0: 0.002,
        momentum: 0.9,
        warmup_epochs: 1.0,
        workers: 1,
        augment: AugmentConfig { close_mosaic: 1, ..AugmentConfig::default() },
        ..TrainConfig::default()
    }
}

fn iou_w0(m: &FoloV2Model) -> Vec<f32> {
    f32s(&m.head.levels[0].box_branch.iou_out.as_ref().unwrap().weight)
}

#[test]
fn folo2_trainer_ema_checkpoint_and_bit_exact_resume() {
    let ds = shapes(5, 2, 64);
    let data = synth_train_data(&ds);
    let (dir_a, dir_b) = (TestDir::new("folo2-e2e-cont"), TestDir::new("folo2-e2e-resume"));

    let (opts_a, log_a) = train_opts(Some(&dir_a));
    let mut a = Trainer::new(folo2_config(2, HeadMode::O2m), data.clone(), opts_a).unwrap();
    assert!(a.detector().is_v2() && a.model_v2().is_some() && a.ema_model_v2().is_some());
    let sa = a.run().unwrap();
    assert_eq!((sa.status, sa.epochs_completed), (RunStatus::Completed, 2));

    let last_a = dir_a.join("weights/last.folo");
    assert!(last_a.exists() && dir_a.join("weights/best.folo").exists());
    let mf = ModelFile::open(&last_a).unwrap();
    let meta = mf.metadata();
    assert_eq!((meta.kind, meta.arch.as_str(), meta.imgsz), (FileKind::Checkpoint, "folo2-n", 64));
    assert!(meta.config.is_v2() && meta.classes == ds.classes);
    assert!(mf.tensor_infos().iter().any(|i| i.name.starts_with("ema.")));

    let (mut opts_b1, _) = train_opts(Some(&dir_b));
    opts_b1.after_epoch = Some(Box::new(StopAfter(1)));
    let sb1 = Trainer::new(folo2_config(2, HeadMode::O2m), data.clone(), opts_b1).unwrap().run().unwrap();
    assert_eq!((sb1.status, sb1.epochs_completed), (RunStatus::Stopped, 1));

    let (opts_b2, log_b2) = train_opts(Some(&dir_b));
    let mut b2 =
        Trainer::resume(dir_b.join("weights/last.folo"), data, opts_b2, ResumeOverrides::default()).unwrap();
    assert!(b2.detector().is_v2());
    let sb2 = b2.run().unwrap();
    assert_eq!(
        (sb2.status, sb2.epochs_completed, b2.schedule().step()),
        (RunStatus::Completed, 2, a.schedule().step())
    );

    assert_ckpts_eq(&last_a, &dir_b.join("weights/last.folo"), "folo2 resume");
    let (ep_a, ep_b2) = (epochs_of(&log_a), epochs_of(&log_b2));
    assert_eq!((ep_a.len(), ep_b2.len()), (2, 1));
    assert_eq!(ep_a[1].train_loss.total.to_bits(), ep_b2[0].train_loss.total.to_bits());
    assert_eq!(ep_a[1].val.map50_95.to_bits(), ep_b2[0].val.map50_95.to_bits());
}

#[test]
fn folo2_o2o_training_export_transfer_and_predictor_sahi_tta() {
    let ds_cfg = shapes(4, 2, 64);
    let dir = TestDir::new("folo2-o2o-e2e");

    let cfg = TrainConfig {
        optimizer: OptimizerChoice::Musgd,
        lr0: 0.005,
        warmup_epochs: 0.0,
        augment: AugmentConfig::none(),
        ..folo2_config(2, HeadMode::O2o)
    };
    let mut trainer = Trainer::new(cfg, synth_train_data(&ds_cfg), train_opts(Some(&dir)).0).unwrap();
    let sum = trainer.run().unwrap();
    assert_eq!((sum.status, sum.epochs_completed), (RunStatus::Completed, 2));

    let trained_v2 = trainer.model_v2().unwrap();
    let (exp_f32, exp_f16) = (dir.join("export_f32.folo"), dir.join("export_f16.folo"));
    trained_v2.export(&exp_f32, FloatDType::F32).unwrap();
    trained_v2.export(&exp_f16, FloatDType::F16).unwrap();

    let mf32 = ModelFile::open(&exp_f32).unwrap();
    let mf16 = ModelFile::open(&exp_f16).unwrap();
    assert!(mf32.metadata().fused && mf32.metadata().arch == "folo2-n");
    assert!(mf16.metadata().fused && mf16.metadata().dtype == FloatDType::F16);

    // Cross-class transfer skips class outputs and PeakSuppress alpha_raw.
    let ckpt = ModelFile::open(dir.join("weights/last.folo")).unwrap();
    let target_v2 = FoloV2Model::new(FoloV2Config::new("n", 5).unwrap().with_head(HeadMode::O2o)).unwrap();
    let rep = target_v2.transfer_from(&ckpt).unwrap();
    assert!(!rep.loaded.is_empty());
    for l in ["p3", "p4", "p5"] {
        for key in [
            format!("head.cls.{l}.out.weight"),
            format!("head.o2o.{l}.cls.out.weight"),
            format!("head.o2o.{l}.suppress.alpha_raw"),
        ] {
            assert!(rep.missing.contains(&key), "missing {key}");
        }
    }

    // Transfer o2m -> o2o copies head.cls.* into head.o2o.*.cls.*.
    let o2m_path = dir.join("o2m_src.folo");
    let mut o2m_src = FoloV2Model::new(FoloV2Config::new("n", 2).unwrap()).unwrap();
    o2m_src.set_classes(ds_cfg.classes.clone()).unwrap();
    o2m_src.save(&o2m_path).unwrap();
    let mut o2o_dst = FoloV2Model::new(FoloV2Config::new("n", 2).unwrap().with_head(HeadMode::O2o)).unwrap();
    o2o_dst.set_classes(ds_cfg.classes.clone()).unwrap();
    let rep_o2m = o2o_dst.transfer_from(&ModelFile::open(&o2m_path).unwrap()).unwrap();
    assert!(rep_o2m.loaded.iter().any(|n| n == "head.o2o.p3.cls.out.weight"));

    // Predictor::open dispatches folo2-n and supports single, batch, SAHI, TTA, ByteTrack, and o2m override.
    let pcfg = PredictConfig { imgsz: 64, ..PredictConfig::default() };
    let predictor = Predictor::open(&exp_f32, pcfg.clone()).unwrap();
    assert!(predictor.detector().is_v2() && predictor.arch() == "folo2-n");

    let val_ds = SyntheticDataset::new(ds_cfg.clone(), Split::Val).unwrap();
    let (img0, img1) = (val_ds.get(0).unwrap().image, val_ds.get(1).unwrap().image);
    let r0 = predictor.predict(&img0).unwrap();
    let r_batch = predictor.predict_batch(&[img0.clone(), img1.clone()]).unwrap();
    assert_eq!((r_batch.len(), r_batch[0].detections.len()), (2, r0.detections.len()));

    let tile_cfg = TileConfig {
        tile_width: 64,
        tile_height: 64,
        overlap_x: 0.25,
        overlap_y: 0.25,
        ..Default::default()
    };
    assert!(
        predictor.predict_tiled(&Image::new(160, 128, [128; 3]), &tile_cfg).unwrap().timing.total_ms >= 0.0
    );

    let tta_cfg = TtaConfig { scales: vec![1.0, 1.5], hflip: true, ..TtaConfig::default() };
    let tta0 = predictor.predict_tta(&img0, &tta_cfg).unwrap();
    let tta_b = predictor.predict_batch_tta(&[img0.clone(), img1.clone()], &tta_cfg).unwrap();
    assert_eq!((tta_b.len(), tta_b[0].detections.len()), (2, tta0.detections.len()));
    assert_eq!(
        predictor
            .predict_with_options(&img0, &PredictOptions { tta: Some(tta_cfg), tile: None })
            .unwrap()
            .detections
            .len(),
        tta0.detections.len()
    );
    assert_eq!(predictor.predict_sequence(&[img0.clone(), img1], &TrackConfig::default()).unwrap().len(), 2);

    let pred_o2m = Predictor::new_v2(
        FoloV2Model::open(&exp_f32).unwrap(),
        PredictConfig { head: Some(HeadMode::O2m), ..pcfg },
    )
    .unwrap();
    let _ = pred_o2m.predict(&img0).unwrap();

    // FoloModel (v1) explicitly rejects folo2 configs and files.
    assert!(
        FoloModel::new(ModelConfig::new_v2("n", 2).unwrap()).err().unwrap().to_string().contains("folo2")
    );
    assert!(FoloModel::from_file(&mf32, Purpose::Inference).err().unwrap().to_string().contains("folo2"));

    // Non-default FoloV2Config round-trip and omitted optional JSON flags default cleanly.
    let mut custom_cfg = FoloV2Config::new("n", 2).unwrap();
    (custom_cfg.reg_max, custom_cfg.in_channels) = (8, 1);
    let custom_path = dir.join("custom_v2.folo");
    FoloV2Model::new(custom_cfg.clone()).unwrap().save(&custom_path).unwrap();
    assert_eq!(FoloV2Model::open(&custom_path).unwrap().config(), &custom_cfg);
    let parsed: FoloV2Config = serde_json::from_str(
        r#"{"scale":"n","num_classes":2,"in_channels":3,"reg_max":16,"strides":[8,16,32],"head":"o2m","bn_eps":0.001,"bn_momentum":0.03}"#,
    ).unwrap();
    assert!(!parsed.iou_head && parsed.spd_stem && !parsed.plus && parsed.fullpad && !parsed.mal_bias_prior);
}

#[test]
fn folo2_iou_head_supervision_validation_diagnostics_and_prediction() {
    let ds_cfg = shapes(4, 3, 64);
    let dir = TestDir::new("folo2-iou-diag");

    let mut v2 = FoloV2Model::new(FoloV2Config::new("n", 2).unwrap().with_iou_head(true)).unwrap();
    v2.set_classes(ds_cfg.classes.clone()).unwrap();
    v2.set_imgsz(64);
    let iou_w_before = iou_w0(&v2);

    let val_ds: Arc<dyn Dataset> = Arc::new(SyntheticDataset::new(ds_cfg.clone(), Split::Val).unwrap());
    let v2_fused = v2.fused_eval_clone().unwrap();
    let vcfg = ValConfig { eval: EvalConfig::with_diagnostics(), workers: 1, ..ValConfig::new(64, 2) };
    let val_res = validate_v2(&v2_fused, val_ds.clone(), &vcfg).unwrap();
    assert_eq!(val_res.report.image_diagnostics.len(), val_ds.len());
    for d in &val_res.report.image_diagnostics {
        assert_eq!((d.num_truths, d.num_preds), (d.tp + d.fn_count, d.tp + d.fp));
        assert_eq!(d.fp, d.localization_errors + d.class_confusions + d.duplicate_errors + d.background_fp);
    }
    assert_eq!(val_res.report.worst_images(2).len(), 2);

    let det_res = validate_detector(&Detector::from(v2_fused), val_ds.clone(), &vcfg).unwrap();
    assert_eq!(val_res.report.map50_95.to_bits(), det_res.report.map50_95.to_bits());
    assert_eq!(val_res.report.image_diagnostics.len(), det_res.report.image_diagnostics.len());

    let iou_path = dir.join("folo2_iou.folo");
    v2.save(&iou_path).unwrap();
    assert!(FoloV2Model::open(&iou_path).unwrap().config().iou_head);
    let pred = Predictor::open(&iou_path, PredictConfig { imgsz: 64, ..Default::default() }).unwrap();
    let _ = pred.predict(&val_ds.get(0).unwrap().image).unwrap();

    // Trainer::resume and Trainer::new(--weights) both preserve iou_head and supervise iou_out.
    let ckpt_path = dir.join("iou_ckpt.folo");
    let train_cfg = TrainConfig {
        batch: 2,
        nbs: 2,
        warmup_epochs: 0.0,
        augment: AugmentConfig::none(),
        ..folo2_config(1, HeadMode::O2m)
    };
    let td = synth_train_data(&ds_cfg);
    save_v2_iou_seed_checkpoint(&ckpt_path, &train_cfg, &td);

    let mut resumed =
        Trainer::resume(&ckpt_path, td, train_opts(Some(&dir)).0, ResumeOverrides::default()).unwrap();
    assert!(resumed.model_v2().unwrap().config().iou_head);
    assert_eq!(resumed.run().unwrap().status, RunStatus::Completed);
    assert_ne!(iou_w_before, iou_w0(resumed.model_v2().unwrap()));

    let mut ft_opts = train_opts(None).0;
    ft_opts.weights = Some(iou_path);
    let mut ft = Trainer::new(train_cfg, synth_train_data(&ds_cfg), ft_opts).unwrap();
    assert!(ft.model_v2().unwrap().config().iou_head);
    let ft_before = iou_w0(ft.model_v2().unwrap());
    assert_eq!(ft.run().unwrap().status, RunStatus::Completed);
    assert_ne!(ft_before, iou_w0(ft.model_v2().unwrap()));
}

#[test]
fn auto_batch_folo2_param_count_and_plan_parity_across_all_scales() {
    for scale in ["n", "s", "m", "l", "x"] {
        for (head, nc) in [(HeadMode::O2m, 80), (HeadMode::O2o, 4)] {
            let mut mconf = ModelConfig::new_v2(scale, nc).unwrap();
            mconf.head = head.as_str().into();
            let model = FoloV2Model::new(FoloV2Config::from_model_config(&mconf).unwrap()).unwrap();
            let req =
                AutoBatchRequest { num_classes: nc, head, ..base_auto_batch_req(&format!("folo2-{scale}")) };
            let fp = estimate_training_footprint(&req).unwrap();
            assert_eq!(fp.model_params, model.num_parameters(), "folo2-{scale} {head:?} nc={nc}");
            assert!(fp.fixed_bytes > (fp.model_params as u64) * 4);
            assert!(
                fp.per_sample_bytes >= fp.max_single_tensor_per_sample && fp.max_single_tensor_per_sample > 0
            );
        }
        for (spec, plus) in [(FOLO2_SPEC, true), (FOLO2_SPEC_LEGACY, false), (FOLO2_SPEC_LEGACY, true)] {
            let mut mconf = ModelConfig::new_v2_spec(scale, 80, spec).unwrap();
            mconf.plus = Some(plus);
            let model = FoloV2Model::new(FoloV2Config::from_model_config(&mconf).unwrap()).unwrap();
            let req = base_auto_batch_req(&format!("folo2-{scale}")).with_model_config(mconf);
            assert_eq!(estimate_training_footprint(&req).unwrap().model_params, model.num_parameters());
        }
    }

    let budget =
        |vram, mb, sb| MemoryBudget::new(MemoryLimits::new(Some(vram), mb, sb), MemoryUsage::default());
    let req = AutoBatchRequest { requested_batch: 32, ..base_auto_batch_req("folo2-s") };
    let tight_plan = auto_batch_plan(&req, &budget(6 * GIB, 512 * MIB, 512 * MIB)).unwrap();
    let gen_plan = auto_batch_plan(&req, &budget(24 * GIB, 2 * GIB, 2 * GIB)).unwrap();
    assert!(tight_plan.fits && gen_plan.fits && tight_plan.chosen_batch < gen_plan.chosen_batch);

    let o2m_eval = AutoBatchRequest { amp: true, requested_batch: 8, ..base_auto_batch_req("folo2-n") };
    let o2o_eval = AutoBatchRequest { head: HeadMode::O2o, ..o2m_eval.clone() };
    let val_tight = budget(3 * GIB, 512 * MIB, 512 * MIB);
    let (p_o2m, p_o2o) =
        (auto_batch_plan(&o2m_eval, &val_tight).unwrap(), auto_batch_plan(&o2o_eval, &val_tight).unwrap());
    assert!(p_o2m.fits && p_o2o.fits && p_o2o.chosen_val_batch <= p_o2m.chosen_val_batch);
    assert!(
        estimate_training_footprint(&o2o_eval).unwrap().per_sample_bytes
            > estimate_training_footprint(&o2m_eval).unwrap().per_sample_bytes
    );

    let cfg = TrainConfig { auto_batch: true, ..folo2_config(1, HeadMode::O2m) };
    let trainer = Trainer::new(cfg, synth_train_data(&shapes(4, 2, 64)), train_opts(None).0).unwrap();
    assert!(trainer.detector().is_v2());
}

#[test]
fn folo2_gpu_amp_train_and_f16_predict_smoke() {
    folo_gpu::request_tensor_cores();
    let Some(dev) = common::gpu_dev() else { return };
    let ds_cfg = shapes(4, 2, 64);
    let dir = TestDir::new("folo2-gpu-smoke");
    let cfg = TrainConfig {
        device: "gpu".into(),
        amp: folo_vision::train::amp_support(dev).is_ok(),
        batch: 2,
        nbs: 2,
        warmup_epochs: 0.0,
        augment: AugmentConfig::none(),
        ..folo2_config(1, HeadMode::O2m)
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
    assert!(pred.detector().is_v2() && pred.detector().device() == dev);
    let img = SyntheticDataset::new(ds_cfg, Split::Val).unwrap().get(0).unwrap().image;
    let _ = pred.predict(&img).unwrap();
    assert_eq!(Device::Gpu(0), dev);
}

#[test]
fn legacy_spec2_weights_and_checkpoint_round_trip() {
    let dir = TestDir::new("folo2-legacy-spec2");
    let x = rand_img_tensor(1, 64, 64, 99);

    for scale in ["n", "m"] {
        let cfg = FoloV2Config::new(scale, 3).unwrap().with_spec(FOLO2_SPEC_LEGACY);
        let mut model = FoloV2Model::with_rng(cfg, &mut folo_core::rng::Rng::seed(11)).unwrap();
        model.set_classes(vec!["a".into(), "b".into(), "c".into()]).unwrap();
        model.set_imgsz(64);

        let unfused_path = dir.join(format!("legacy-{scale}-unfused.folo"));
        model.save(&unfused_path).unwrap();
        let file = ModelFile::open(&unfused_path).unwrap();
        assert_eq!(file.metadata().config.spec, FOLO2_SPEC_LEGACY);
        let (reloaded, rep) = FoloV2Model::from_file(&file, Purpose::Training).unwrap();
        assert!(rep.missing.is_empty() && rep.skipped.is_empty());
        assert_eq!(
            (reloaded.config().spec, reloaded.num_parameters()),
            (FOLO2_SPEC_LEGACY, model.num_parameters())
        );

        let fused_path = dir.join(format!("legacy-{scale}-fused.folo"));
        model.export(&fused_path, FloatDType::F32).unwrap();
        let mut opened = FoloV2Model::open(&fused_path).unwrap();
        assert!(opened.is_fused() && opened.config().spec == FOLO2_SPEC_LEGACY);
        assert!(!export_v2(&opened, &OnnxOptions::new(64)).unwrap().bytes.is_empty());
        let cal = calibrate_v2(&opened, &x, Method::MinMax);
        opened.set_int8(Some(cal)).unwrap();
        let _ = opened.forward(&x).unwrap();
    }

    let data = synth_train_data(&shapes(4, 2, 64));
    let run_dir = TestDir::new("folo2-legacy-spec2-resume");
    let mut opts1 = train_opts(Some(&run_dir)).0;
    opts1.weights = Some(dir.join("legacy-n-unfused.folo"));
    opts1.after_epoch = Some(Box::new(StopAfter(1)));
    let mut t1 = Trainer::new(folo2_config(2, HeadMode::O2m), data.clone(), opts1).unwrap();
    assert_eq!(t1.model_v2().unwrap().config().spec, FOLO2_SPEC_LEGACY);
    let s1 = t1.run().unwrap();
    assert_eq!((s1.status, s1.epochs_completed), (RunStatus::Stopped, 1));

    let last_ckpt = run_dir.join("weights/last.folo");
    assert_eq!(ModelFile::open(&last_ckpt).unwrap().metadata().config.spec, FOLO2_SPEC_LEGACY);
    let mut t2 =
        Trainer::resume(&last_ckpt, data, train_opts(Some(&run_dir)).0, ResumeOverrides::default()).unwrap();
    assert_eq!(t2.model_v2().unwrap().config().spec, FOLO2_SPEC_LEGACY);
    let s2 = t2.run().unwrap();
    assert_eq!((s2.status, s2.epochs_completed), (RunStatus::Completed, 2));
}

#[test]
fn folo2_default_recipe_train_and_bit_exact_resume() {
    let data = synth_train_data(&shapes(5, 2, 64));
    let (dir_a, dir_b) = (TestDir::new("folo2-recipe-cont"), TestDir::new("folo2-recipe-resume"));
    let cfg = TrainConfig {
        device: "cpu".into(),
        epochs: 2,
        batch: 2,
        nbs: 4,
        imgsz: 64,
        warmup_epochs: 1.0,
        workers: 1,
        augment: AugmentConfig { close_mosaic: 1, ..AugmentConfig::default() },
        ..TrainConfig::for_arch("folo2-n")
    };
    let (opts_a, log_a) = train_opts(Some(&dir_a));
    let mut a = Trainer::new(cfg.clone(), data.clone(), opts_a).unwrap();
    assert_eq!(
        (a.optimizer().kind, a.optimizer().lr0),
        (OptimKind::MuSgd, folo_nn::optim::AUTO_V2_SCRATCH_LR0)
    );
    let sa = a.run().unwrap();
    assert_eq!((sa.status, sa.epochs_completed), (RunStatus::Completed, 2));

    let (mut opts_b1, _) = train_opts(Some(&dir_b));
    opts_b1.after_epoch = Some(Box::new(StopAfter(1)));
    let sb1 = Trainer::new(cfg, data.clone(), opts_b1).unwrap().run().unwrap();
    assert_eq!((sb1.status, sb1.epochs_completed), (RunStatus::Stopped, 1));

    let ckpt = dir_b.join("weights/last.folo");
    let (opts_b2, log_b2) = train_opts(Some(&dir_b));
    let mut b2 = Trainer::resume(&ckpt, data, opts_b2, ResumeOverrides::default()).unwrap();
    assert_eq!(b2.optimizer().lr0, folo_nn::optim::AUTO_V2_SCRATCH_LR0);
    let sb2 = b2.run().unwrap();
    assert_eq!((sb2.status, sb2.epochs_completed), (RunStatus::Completed, 2));

    assert_ckpts_eq(&dir_a.join("weights/last.folo"), &ckpt, "folo2 default recipe");
    assert_eq!(
        epochs_of(&log_a)[1].train_loss.total.to_bits(),
        epochs_of(&log_b2)[0].train_loss.total.to_bits()
    );
}

#[test]
fn folo2_legacy_auto_rule_and_adamw_construct_cleanly_while_explicit_cautious_errors() {
    let data = synth_train_data(&shapes(4, 2, 64));
    let r3_cfg = TrainConfig {
        device: "cpu".into(),
        epochs: 1,
        batch: 2,
        nbs: 4,
        imgsz: 64,
        auto_rule: 3,
        workers: 1,
        ..TrainConfig::for_arch("folo2-n")
    };
    let res = r3_cfg.resolved_train(4, 2);
    assert_eq!(res.optimizer, folo_api::ResolvedOptimizer::Adamw);
    assert!((res.weight_decay - 0.0005).abs() < 1e-12);
    let r3_tr = Trainer::new(r3_cfg.clone(), data.clone(), train_opts(None).0).unwrap();
    assert_eq!(r3_tr.optimizer().kind, OptimKind::AdamW);
    let rc = r3_tr.run_config();
    assert!((rc["optimizer"]["weight_decay"].as_f64().unwrap() - 0.0005).abs() < 1e-12);
    assert!((rc["resolved"]["weight_decay"].as_f64().unwrap() - 0.0005).abs() < 1e-12);

    let r3_nodec = TrainConfig { decoupled_wd: false, ..r3_cfg };
    assert_eq!(
        Trainer::new(r3_nodec, data.clone(), train_opts(None).0).unwrap().optimizer().kind,
        OptimKind::AdamW
    );

    let adam_cfg = TrainConfig {
        device: "cpu".into(),
        epochs: 1,
        batch: 2,
        nbs: 4,
        imgsz: 64,
        workers: 1,
        ..TrainConfig::for_arch_and_optimizer("folo2-n", OptimizerChoice::Adamw)
    };
    assert_eq!(
        Trainer::new(adam_cfg.clone(), data.clone(), train_opts(None).0).unwrap().optimizer().kind,
        OptimKind::AdamW
    );
    assert!(Trainer::new(TrainConfig { cautious_wd: true, ..adam_cfg }, data, train_opts(None).0).is_err());
}
