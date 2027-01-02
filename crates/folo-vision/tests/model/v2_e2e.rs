//! End-to-end `folo2-*` parity tests: `Trainer`, EMA, bit-exact resume, `iou_head`, legacy spec=2,
//! `auto_batch` footprint, `Evaluator` diagnostics, `Predictor`, and GPU AMP smoke.

use std::sync::Arc;

use folo_api::RunStatus;
use folo_core::Device;
use folo_data::synthetic::{SyntheticConfig, SyntheticDataset};
use folo_data::{AugmentConfig, Dataset, Image, Split};
use folo_nn::io::{FOLO2_SPEC, FOLO2_SPEC_LEGACY, FileKind, FloatDType, Purpose};
use folo_nn::optim::OptimKind;
use folo_test_support::TestDir;
use folo_vision::export::onnx::{OnnxOptions, export_v2};
use folo_vision::metrics::EvalConfig;
use folo_vision::model::quant::Method;
use folo_vision::tile::TileConfig;
use folo_vision::track::TrackConfig;
use folo_vision::train::{
    AutoBatchRequest, OptimizerChoice, ResumeOverrides, TrainConfig, Trainer, auto_batch_plan,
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
    let mut c = micro_train_cfg(epochs);
    (c.arch, c.head, c.device, c.batch, c.nbs) = ("folo2-n".into(), head, "cpu".into(), 2, 4);
    (c.warmup_epochs, c.workers, c.augment) =
        (1.0, 1, AugmentConfig { close_mosaic: 1, ..Default::default() });
    c
}

fn iou_w0(m: &FoloV2Model) -> Vec<f32> {
    f32s(&m.head.levels[0].box_branch.iou_out.as_ref().unwrap().weight)
}

#[test]
fn folo2_trainer_resume_o2o_export_transfer_and_predictor_e2e() {
    let (ds, data) = (shapes(5, 2), synth_train_data(&shapes(5, 2)));
    let (dir_a, dir_b) = (TestDir::new("folo2-e2e-cont"), TestDir::new("folo2-e2e-res"));
    let mut cfg = TrainConfig::for_arch("folo2-n");
    (cfg.device, cfg.epochs, cfg.imgsz, cfg.batch, cfg.nbs) = ("cpu".into(), 2, 64, 2, 4);
    (cfg.warmup_epochs, cfg.workers, cfg.augment) =
        (1.0, 1, AugmentConfig { close_mosaic: 1, ..Default::default() });
    let (log_a, log_b2) = run_and_assert_resume_bit_exact_with(
        cfg.clone(),
        &data,
        &dir_a,
        &dir_b,
        "folo2 resume",
        |a| {
            assert!(a.detector().is_v2() && a.ema_model_v2().is_some());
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
    let f_last = mf(dir_a.join("weights/last.folo"));
    assert!((f_last.metadata().kind, f_last.metadata().arch.as_str()) == (FileKind::Checkpoint, "folo2-n"));
    assert!(f_last.tensor_infos().iter().any(|i| i.name.starts_with("ema.")));

    let r3 = Trainer::new(TrainConfig { auto_rule: 3, epochs: 1, ..cfg }, data.clone(), train_opts(None).0)
        .unwrap();
    assert!(
        r3.optimizer().kind == OptimKind::AdamW
            && (r3.run_config()["optimizer"]["weight_decay"].as_f64().unwrap() - 0.0005).abs() < 1e-12
    );
    let mut bad_c = TrainConfig::for_arch_and_optimizer("folo2-n", OptimizerChoice::Adamw);
    (bad_c.cautious_wd, bad_c.epochs, bad_c.batch, bad_c.nbs, bad_c.imgsz, bad_c.workers, bad_c.device) =
        (true, 1, 2, 4, 64, 1, "cpu".into());
    assert!(Trainer::new(bad_c, data, train_opts(None).0).is_err());

    // O2O training, export, transfer, v1 rejection, and Predictor single/batch/SAHI/TTA/ByteTrack
    let (ds4, dir) = (shapes(4, 2), TestDir::new("folo2-o2o-e2e"));
    let mut o2o_c = f2_cfg(2, HeadMode::O2o);
    (o2o_c.optimizer, o2o_c.lr0, o2o_c.warmup_epochs, o2o_c.augment) =
        (OptimizerChoice::Musgd, 0.005, 0.0, AugmentConfig::none());
    let mut tr = Trainer::new(o2o_c, synth_train_data(&ds4), train_opts(Some(&dir)).0).unwrap();
    assert_eq!((tr.run().unwrap().status, tr.epochs_completed()), (RunStatus::Completed, 2));
    let (exp32, exp16) = (dir.join("export_f32.folo"), dir.join("export_f16.folo"));
    tr.model_v2().unwrap().export(&exp32, FloatDType::F32).unwrap();
    tr.model_v2().unwrap().export(&exp16, FloatDType::F16).unwrap();
    let (mf32, mf16) = (mf(&exp32), mf(&exp16));
    assert!(
        mf32.metadata().fused
            && mf16.metadata().dtype == FloatDType::F16
            && FoloModel::from_file(&mf32, Purpose::Inference).is_err()
    );

    let rep = v2_model(v2_cfg("n", 5).with_head(HeadMode::O2o), None)
        .transfer_from(&mf(dir.join("weights/last.folo")))
        .unwrap();
    assert!(!rep.loaded.is_empty() && rep.missing.contains(&"head.o2o.p3.suppress.alpha_raw".into()));
    let (o2m_p, mut o2m_src, mut o2o_dst) = (
        dir.join("o2m_src.folo"),
        v2_model(v2_cfg("n", 2), None),
        v2_model(v2_cfg("n", 2).with_head(HeadMode::O2o), None),
    );
    o2m_src.set_classes(ds.classes.clone()).unwrap();
    o2o_dst.set_classes(ds.classes).unwrap();
    o2m_src.save(&o2m_p).unwrap();
    assert!(
        o2o_dst.transfer_from(&mf(&o2m_p)).unwrap().loaded.iter().any(|n| n == "head.o2o.p3.cls.out.weight")
    );

    let p = Predictor::open(&exp32, PredictConfig { imgsz: 64, ..Default::default() }).unwrap();
    let vds = SyntheticDataset::new(ds4, Split::Val).unwrap();
    let (im0, im1) = (vds.get(0).unwrap().image, vds.get(1).unwrap().image);
    assert_eq!(
        p.predict_batch(&[im0.clone(), im1.clone()]).unwrap()[0].detections.len(),
        p.predict(&im0).unwrap().detections.len()
    );
    assert!(p.predict_tiled(&Image::new(160, 128, [128; 3]), &TileConfig::new(64)).is_ok());
    assert_eq!(p.predict_batch_tta(&[im0.clone(), im1.clone()], &TtaConfig::flip_only()).unwrap().len(), 2);
    assert_eq!(p.predict_sequence(&[im0, im1], &TrackConfig::default()).unwrap().len(), 2);
}

#[test]
fn folo2_iou_head_legacy_spec2_auto_batch_and_gpu_amp_smoke() {
    let (ds_cfg, dir) = (shapes(4, 3), TestDir::new("folo2-iou-legacy"));
    let mut v2 = v2_model(v2_cfg("n", 2).with_iou_head(true), None);
    v2.set_classes(ds_cfg.classes.clone()).unwrap();
    v2.set_imgsz(64);
    let iou_w_before = iou_w0(&v2);
    let val_ds: Arc<dyn Dataset> = Arc::new(SyntheticDataset::new(ds_cfg.clone(), Split::Val).unwrap());
    let v2_fused = v2.fused_eval_clone().unwrap();
    let vcfg = ValConfig { eval: EvalConfig::with_diagnostics(), workers: 1, ..ValConfig::new(64, 2) };
    let vr = validate_v2(&v2_fused, val_ds.clone(), &vcfg).unwrap();
    assert_eq!(
        (vr.report.map50_95.to_bits(), vr.report.image_diagnostics.len()),
        (validate_detector(&Detector::from(v2_fused), val_ds, &vcfg).unwrap().report.map50_95.to_bits(), 3)
    );

    let (iou_p, ckpt_p, td) =
        (dir.join("folo2_iou.folo"), dir.join("iou_ckpt.folo"), synth_train_data(&ds_cfg));
    v2.save(&iou_p).unwrap();
    let mut tcfg = f2_cfg(1, HeadMode::O2m);
    (tcfg.batch, tcfg.nbs, tcfg.warmup_epochs, tcfg.augment) = (2, 2, 0.0, AugmentConfig::none());
    save_v2_iou_seed_checkpoint(&ckpt_p, &tcfg, &td);
    let mut res_tr =
        Trainer::resume(&ckpt_p, td, train_opts(Some(&dir)).0, ResumeOverrides::default()).unwrap();
    assert!(
        res_tr.model_v2().unwrap().config().iou_head && res_tr.run().unwrap().status == RunStatus::Completed
    );
    assert_ne!(iou_w_before, iou_w0(res_tr.model_v2().unwrap()));
    let mut ft_opts = train_opts(None).0;
    ft_opts.weights = Some(iou_p);
    let mut ft = Trainer::new(tcfg, synth_train_data(&ds_cfg), ft_opts).unwrap();
    let ft_b = iou_w0(ft.model_v2().unwrap());
    assert!(ft.run().unwrap().status == RunStatus::Completed && ft_b != iou_w0(ft.model_v2().unwrap()));

    // Legacy spec=2 round-trip, ONNX, int8, and resume
    let x = rand_img_tensor(1, 64, 64, 99);
    let mut leg = v2_model(v2_cfg("n", 3).with_spec(FOLO2_SPEC_LEGACY), Some(11));
    leg.set_classes(["a", "b", "c"].map(String::from).to_vec()).unwrap();
    let (up, fp) = (dir.join("leg-n-u.folo"), dir.join("leg-n-f.folo"));
    leg.save(&up).unwrap();
    let (rel, rep) = FoloV2Model::from_file(&mf(&up), Purpose::Training).unwrap();
    assert!(rep.missing.is_empty() && rel.config().spec == FOLO2_SPEC_LEGACY);
    leg.export(&fp, FloatDType::F32).unwrap();
    let mut opened = FoloV2Model::open(&fp).unwrap();
    assert!(opened.is_fused() && !export_v2(&opened, &OnnxOptions::new(64)).unwrap().bytes.is_empty());
    opened.set_int8(Some(calibrate_v2(&opened, &x, Method::MinMax))).unwrap();
    let _ = opened.forward(&x).unwrap();

    let (data, run_dir) = (synth_train_data(&shapes(4, 2)), TestDir::new("folo2-leg-res"));
    let mut opts1 = train_opts(Some(&run_dir)).0;
    opts1.weights = Some(up);
    opts1.after_epoch = Some(Box::new(StopAfter(1)));
    let mut t1 = Trainer::new(f2_cfg(2, HeadMode::O2m), data.clone(), opts1).unwrap();
    assert_eq!(
        (t1.model_v2().unwrap().config().spec, t1.run().unwrap().epochs_completed),
        (FOLO2_SPEC_LEGACY, 1)
    );
    let last_leg = run_dir.join("weights/last.folo");
    let mut t2 =
        Trainer::resume(last_leg, data, train_opts(Some(&run_dir)).0, ResumeOverrides::default()).unwrap();
    assert_eq!(
        (t2.model_v2().unwrap().config().spec, t2.run().unwrap().epochs_completed),
        (FOLO2_SPEC_LEGACY, 2)
    );

    // auto_batch param counts + budget plan
    for (scale, spec, plus) in
        [("n", FOLO2_SPEC, true), ("s", FOLO2_SPEC_LEGACY, false), ("l", FOLO2_SPEC_LEGACY, true)]
    {
        let mut mc = ModelConfig::new_v2_spec(scale, 80, spec).unwrap();
        mc.plus = Some(plus);
        let m = v2_model(FoloV2Config::from_model_config(&mc).unwrap(), None);
        assert_eq!(
            fp_params(&base_auto_batch_req(&format!("folo2-{scale}")).with_model_config(mc)),
            m.num_parameters()
        );
    }
    let req = AutoBatchRequest { requested_batch: 32, ..base_auto_batch_req("folo2-s") };
    assert!(
        auto_batch_plan(&req, &mem_budget(Some(6 * GIB), 512 * MIB, 512 * MIB)).unwrap().chosen_batch
            < auto_batch_plan(&req, &mem_budget(Some(24 * GIB), 2 * GIB, 2 * GIB)).unwrap().chosen_batch
    );

    // Optional GPU AMP train + Predictor smoke
    let _lock = gpu_lock();
    let Some(dev) = gpu_dev() else { return };
    let (ds_g, dir_g) = (shapes(4, 2), TestDir::new("folo2-gpu-smoke"));
    let mut gcfg = f2_cfg(1, HeadMode::O2m);
    (gcfg.device, gcfg.amp, gcfg.batch, gcfg.nbs) =
        ("gpu".into(), folo_vision::train::amp_support(dev).is_ok(), 2, 2);
    (gcfg.warmup_epochs, gcfg.augment) = (0.0, AugmentConfig::none());
    let gsum =
        Trainer::new(gcfg, synth_train_data(&ds_g), train_opts(Some(&dir_g)).0).unwrap().run().unwrap();
    assert_eq!(gsum.status, RunStatus::Completed);
    let prec = if folo_core::backend::computes_f16(dev) { Precision::F16 } else { Precision::F32 };
    let pred = Predictor::open_on(dir_g.join("weights/last.folo"), pcfg(64, 0.25, 300), dev, prec).unwrap();
    assert!(pred.detector().is_v2() && pred.detector().device() == dev && Device::Gpu(0) == dev);
    let _ = pred.predict(&SyntheticDataset::new(ds_g, Split::Val).unwrap().get(0).unwrap().image).unwrap();
}
