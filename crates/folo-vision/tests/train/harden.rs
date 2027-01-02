//! Pipeline hardening: M4 resume, ONNX, int8, zero-GT, nc=1, extreme images, corrupted `.folo`,
//! and `GradScaler` overflow tests.

use std::sync::Arc;

use crate::*;
use folo_core::Tensor;
use folo_data::{BBox, Image, InMemoryDataset, Sample, Split};
use folo_nn::io::{FloatDType, ModelFile, Purpose};
use folo_nn::{EmaMode, GradScaler};
use folo_vision::PredictConfig;
use folo_vision::cocoeval::CocoEval;
use folo_vision::export::onnx::{OnnxOptions, export_file};
use folo_vision::fusion::{BoxFusion, ScoreRule};
use folo_vision::loss::BoxLossKind;
use folo_vision::model::quant::{self, Calibration, META_KEY, Method};
use folo_vision::model::{FoloModel, HeadMode};
use folo_vision::train::OptimizerChoice;
use folo_vision::val::{ValConfig, val_metrics, validate};

fn tiny_data(train: usize, val: usize, nc: usize) -> TrainData {
    let mut cfg = shapes_cfg(train, val, 64, 17, &["circle", "square", "triangle", "star"][..nc]);
    cfg.max_objects = 2;
    synth_train_data(&cfg)
}

#[test]
fn train_resume_m4_zero_gt_and_single_class_e2e() {
    let data = tiny_data(4, 2, 2);
    let mut cfg = cpu_tiny_train_cfg(2);
    (cfg.optimizer, cfg.lr0, cfg.warmup_epochs, cfg.ema_mode) =
        (OptimizerChoice::Musgd, 0.005, 0.5, EmaMode::Power);
    (cfg.backbone_lr_scale, cfg.freeze_backbone_epochs, cfg.loss.box_loss) = (0.25, 1, BoxLossKind::WiouV3);
    let (dir_full, dir_split) = (TestDir::new("harden-m4-full"), TestDir::new("harden-m4-split"));
    let (log_full, log_split) = run_and_assert_resume_bit_exact(cfg, &data, &dir_full, &dir_split, "m4");
    let (la, lb) = (&epochs_of(&log_full)[1].train_loss, &epochs_of(&log_split)[0].train_loss);
    assert_eq!(
        (la.total.to_bits(), la.box_.to_bits(), la.cls.to_bits()),
        (lb.total.to_bits(), lb.box_.to_bits(), lb.cls.to_bits())
    );
    let (mf_f, mf_s) = (mf(dir_full.join("weights/last.folo")), mf(dir_split.join("weights/last.folo")));
    for purpose in [Purpose::Inference, Purpose::Training] {
        assert_eq!(
            module_bits(&FoloModel::from_file(&mf_f, purpose).unwrap().0),
            module_bits(&FoloModel::from_file(&mf_s, purpose).unwrap().0)
        );
    }

    // Zero-GT val, COCOeval, and train
    let classes = vec!["obj".into(), "other".into()];
    let sample = |w, h, rgb, boxes| Sample { image: Image::new(w, h, rgb), boxes, weights: None };
    let mk_ds = |samples, split| Arc::new(InMemoryDataset { samples, classes: classes.clone(), split });
    let empty_val =
        mk_ds(vec![sample(64, 64, [32, 64, 96], vec![]), sample(64, 48, [120, 80, 40], vec![])], Split::Val);
    let m = fused_v1("n", 2, HeadMode::O2m, 55, true);
    let vcfg = ValConfig { workers: 0, keep_detections: true, ..ValConfig::new(64, 2) };
    let res = validate(&m, empty_val.clone(), &vcfg).unwrap();
    let vm = val_metrics(&res.report);
    assert!(vm.map50 == 0.0 && vm.precision.is_finite() && vm.best_f1_conf.is_none());
    let mut ce = CocoEval::new(2);
    res.detections.iter().for_each(|(i, d)| ce.add_image(*i as u64, d, &[]));
    assert!(ce.compute().ap.is_finite());
    let train_ds = mk_ds(
        vec![
            sample(64, 64, [10, 20, 30], vec![BBox::new(0, 0.5, 0.5, 0.3, 0.3)]),
            sample(64, 64, [40, 50, 60], vec![BBox::new(1, 0.4, 0.6, 0.25, 0.25)]),
        ],
        Split::Train,
    );
    let zdir = TestDir::new("harden-zero-gt");
    let zsum = run_tr(
        cpu_tiny_train_cfg(1),
        TrainData { train: train_ds, val: empty_val, classes },
        dir_opts(&zdir),
    );
    assert!(zsum.epochs[0].val.map50_95.is_finite() && zdir.join("weights/best.folo").is_file());

    // Single-class (nc=1) O2O train -> ONNX -> int8 -> predict
    let nc1_dir = TestDir::new("harden-nc1");
    let c1 = TrainConfig { head: HeadMode::O2o, ..cpu_tiny_train_cfg(1) };
    assert_eq!(run_tr(c1, tiny_data(4, 2, 1), dir_opts(&nc1_dir)).epochs_completed, 1);
    let mf1 = mf(nc1_dir.join("weights/last.folo"));
    let (mut m1, _) = FoloModel::from_file(&mf1, Purpose::Inference).unwrap();
    m1.fuse().unwrap();
    let o1 = export_file(&mf1, &OnnxOptions { decode: true, ..OnnxOptions::new(64) }).unwrap();
    assert_eq!(format!("{:?}", o1.outputs[0].shape[2]), "Value(6)");
    m1.set_int8(Some(calibrate_v1(&m1, &rand_img_tensor(1, 64, 64, 77), Method::Percentile { p: 1e-3 })))
        .unwrap();
    let out1 = Predictor::new(m1, pcfg(64, 0.01, 300))
        .unwrap()
        .predict(&Image::new(48, 32, [100, 120, 140]))
        .unwrap();
    assert!(out1.detections.iter().all(|d| d.class == 0 && d.score.is_finite()));
}

#[test]
fn onnx_extreme_images_corrupted_files_and_grad_scaler_hardening() {
    let dir = TestDir::new("harden-onnx");
    for (scale, head, nc) in [("n", HeadMode::O2o, 3), ("s", HeadMode::O2m, 1)] {
        let m = fused_v1(scale, nc, head, 41, true);
        let (p32, p16) = (dir.join(format!("{scale}-32.folo")), dir.join(format!("{scale}-16.folo")));
        m.export(&p32, FloatDType::F32).unwrap();
        m.export(&p16, FloatDType::F16).unwrap();
        for (p, half, dynamic) in [(&p32, false, false), (&p16, true, true)] {
            let opt = OnnxOptions { half, dynamic, decode: true, max_det: 100, ..OnnxOptions::new(64) };
            let exp = export_file(&mf(p), &opt).unwrap();
            let want = if head == HeadMode::O2o { "end2end" } else { "decoded" };
            assert_eq!(exp.metadata.get("folo.onnx.outputs").map(String::as_str), Some(want));
        }
    }
    let mq = fused_v1("n", 2, HeadMode::O2m, 99, true);
    let mut meta = mq.metadata().unwrap();
    calibrate_v1(&mq, &rand_img_tensor(1, 64, 64, 100), Method::Mse).store(&mut meta).unwrap();
    let pq = dir.join("q.folo");
    folo_nn::io::save_weights(&pq, &meta, &mq).unwrap();
    let qopt = OnnxOptions { decode: true, ..OnnxOptions::new(64) };
    assert_eq!(export_file(&mf(&pq), &qopt).unwrap().outputs[0].name, "detections");

    let imgs = [
        Image::new(1, 1, [200, 100, 50]),
        Image::new(8, 8, [10, 200, 30]),
        Image::new(1000, 1, [80, 90, 100]),
        Image::new(1, 1000, [50, 150, 250]),
    ];
    let cal = calibrate_v1(
        &fused_v1("n", 2, HeadMode::O2m, 12, true),
        &rand_img_tensor(1, 64, 64, 13),
        Method::MinMax,
    );
    for (use_int8, rect) in [(false, true), (true, false)] {
        let mut m = fused_v1("n", 2, HeadMode::O2m, 12, true);
        if use_int8 {
            m.set_int8(Some(cal.clone())).unwrap();
        }
        let pred = Predictor::new(
            m,
            PredictConfig { rect, fusion: BoxFusion::Sebf, score: ScoreRule::DflCgr, ..pcfg(64, 0.0, 300) },
        )
        .unwrap();
        for img in &imgs {
            let (p1, p2) = (pred.predict(img).unwrap(), pred.predict(img).unwrap());
            assert!(!p1.detections.is_empty() && p1.detections == p2.detections);
            assert_in_bounds(&p1.detections, img.width, img.height, 1e-3);
        }
    }
    let pred_rep = Predictor::new(
        fused_v1("n", 2, HeadMode::O2m, 12, true),
        PredictConfig { fusion: BoxFusion::Dfl, score: ScoreRule::DflRepulse, ..pcfg(64, 0.0, 300) },
    )
    .unwrap();
    assert_eq!(
        pred_rep.predict(&imgs[1]).unwrap().detections,
        pred_rep.predict(&imgs[1]).unwrap().detections
    );

    let good = dir.join("good.folo");
    mq.save(&good).unwrap();
    let raw = std::fs::read(&good).unwrap();
    let mut bad_json = raw.clone();
    bad_json[8] = b'!';
    for (name, bytes) in [
        ("empty", &raw[..0]),
        ("tiny", &raw[..4]),
        ("hdr", &raw[..24]),
        ("body", &raw[..raw.len() - 16]),
        ("json", &bad_json[..]),
    ] {
        let p = dir.join(format!("{name}.folo"));
        std::fs::write(&p, bytes).unwrap();
        assert!(ModelFile::open(&p).is_err());
    }
    for payload in [r#"{"version":99,"method":{"kind":"min_max"},"images":1,"ranges":{}}"#, "{not json"] {
        let mut m2 = mq.metadata().unwrap();
        m2.extra.insert(META_KEY.into(), payload.into());
        assert!(Calibration::from_metadata(&m2).is_err());
    }
    let mut cal_b = quant::calib::Calibrator::new();
    assert!(cal_b.observe(&mq, &Tensor::full([1, 3, 64, 64], f32::NAN)).is_err());
    cal_b.next_pass();
    assert!(cal_b.finish(Method::MinMax).is_err());

    let mut scaler = GradScaler::new();
    let s0 = scaler.scale();
    scaler.update(true);
    assert_eq!((scaler.scale(), scaler.skipped_steps(), scaler.skip_streak()), (s0 * 0.5, 1, 1));
    (0..200).for_each(|_| {
        scaler.update(true);
    });
    assert!(scaler.scale().is_finite() && scaler.scale() > 0.0 && scaler.inv_scale().is_finite());
}
