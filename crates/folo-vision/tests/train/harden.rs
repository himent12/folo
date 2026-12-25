//! End-to-end pipeline hardening tests (M4 resume, ONNX export, int8 edge cases, zero-GT, nc=1, extreme images,
//! corrupted `.folo` files, and `GradScaler` overflow).

use std::sync::Arc;

use crate::common::{
    assert_in_bounds, calibrate_v1, cpu_tiny_train_cfg, epochs_of, fused_v1, module_bits, pcfg,
    rand_img_tensor, run_and_assert_resume_bit_exact, shapes_cfg, synth_train_data,
};
use folo_core::Tensor;
use folo_data::{BBox, Image, InMemoryDataset, Sample, Split};
use folo_nn::io::{FloatDType, ModelFile, Purpose};
use folo_nn::{EmaMode, GradScaler};
use folo_test_support::TestDir;
use folo_vision::cocoeval::CocoEval;
use folo_vision::export::onnx::{OnnxOptions, export_file};
use folo_vision::fusion::{BoxFusion, ScoreRule};
use folo_vision::loss::{BoxLossKind, LossConfig};
use folo_vision::model::quant::{self, Calibration, META_KEY, Method};
use folo_vision::model::{FoloModel, HeadMode};
use folo_vision::train::OptimizerChoice;
use folo_vision::val::{ValConfig, val_metrics, validate};
use folo_vision::{PredictConfig, Predictor, TrainConfig, TrainData, TrainOptions, Trainer};

fn tiny_data(train: usize, val: usize, nc: usize) -> TrainData {
    let mut cfg = shapes_cfg(train, val, 64, 17, &["circle", "square", "triangle", "star"][..nc]);
    cfg.max_objects = 2;
    synth_train_data(&cfg)
}

#[test]
fn train_resume_m4_zero_gt_and_single_class_e2e() {
    // M4 bit-exact resume: MuSGD + backbone freeze + Power EMA + WIoU-v3
    let data = tiny_data(4, 2, 2);
    let cfg = TrainConfig {
        optimizer: OptimizerChoice::Musgd,
        lr0: 0.005,
        warmup_epochs: 0.5,
        ema_mode: EmaMode::Power,
        backbone_lr_scale: 0.25,
        freeze_backbone_epochs: 1,
        loss: LossConfig { box_loss: BoxLossKind::WiouV3, ..Default::default() },
        ..cpu_tiny_train_cfg(2)
    };
    let (dir_full, dir_split) = (TestDir::new("harden-m4-full"), TestDir::new("harden-m4-split"));
    let (log_full, log_split) =
        run_and_assert_resume_bit_exact(cfg, &data, &dir_full, &dir_split, "m4 resume");
    let (la, lb) = (&epochs_of(&log_full)[1].train_loss, &epochs_of(&log_split)[0].train_loss);
    assert_eq!(
        (la.total.to_bits(), la.box_.to_bits(), la.cls.to_bits()),
        (lb.total.to_bits(), lb.box_.to_bits(), lb.cls.to_bits())
    );
    let (mf_full, mf_split) = (
        ModelFile::open(dir_full.join("weights/last.folo")).unwrap(),
        ModelFile::open(dir_split.join("weights/last.folo")).unwrap(),
    );
    for purpose in [Purpose::Inference, Purpose::Training] {
        assert_eq!(
            module_bits(&FoloModel::from_file(&mf_full, purpose).unwrap().0),
            module_bits(&FoloModel::from_file(&mf_split, purpose).unwrap().0)
        );
    }

    // Zero-GT dataset produces clean finite val, COCOeval, and train metrics
    let classes = vec!["obj".into(), "other".into()];
    let empty_val = Arc::new(InMemoryDataset {
        samples: vec![
            Sample { image: Image::new(64, 64, [32, 64, 96]), boxes: vec![], weights: None },
            Sample { image: Image::new(64, 48, [120, 80, 40]), boxes: vec![], weights: None },
        ],
        classes: classes.clone(),
        split: Split::Val,
    });
    let m = fused_v1("n", 2, HeadMode::O2m, 55, true);
    let res = validate(
        &m,
        empty_val.clone(),
        &ValConfig { workers: 0, keep_detections: true, ..ValConfig::new(64, 2) },
    )
    .unwrap();
    let vm = val_metrics(&res.report);
    assert!(vm.map50 == 0.0 && vm.precision.is_finite() && vm.best_f1_conf.is_none());
    let mut ce = CocoEval::new(2);
    for (idx, dets) in &res.detections {
        ce.add_image(*idx as u64, dets, &[]);
    }
    assert!(ce.compute().ap.is_finite());
    let train_ds = Arc::new(InMemoryDataset {
        samples: vec![
            Sample {
                image: Image::new(64, 64, [10, 20, 30]),
                boxes: vec![BBox::new(0, 0.5, 0.5, 0.3, 0.3)],
                weights: None,
            },
            Sample {
                image: Image::new(64, 64, [40, 50, 60]),
                boxes: vec![BBox::new(1, 0.4, 0.6, 0.25, 0.25)],
                weights: None,
            },
        ],
        classes: classes.clone(),
        split: Split::Train,
    });
    let zdir = TestDir::new("harden-zero-gt");
    let zsum = Trainer::new(
        cpu_tiny_train_cfg(1),
        TrainData { train: train_ds, val: empty_val, classes },
        TrainOptions { run_dir: Some(zdir.to_path_buf()), ..Default::default() },
    )
    .unwrap()
    .run()
    .unwrap();
    assert!(zsum.epochs[0].val.map50_95.is_finite() && zdir.join("weights/best.folo").is_file());

    // Single-class (nc=1) O2O train -> ONNX -> int8 -> predict
    let nc1_dir = TestDir::new("harden-nc1");
    assert_eq!(
        Trainer::new(
            TrainConfig { head: HeadMode::O2o, ..cpu_tiny_train_cfg(1) },
            tiny_data(4, 2, 1),
            TrainOptions { run_dir: Some(nc1_dir.to_path_buf()), ..Default::default() }
        )
        .unwrap()
        .run()
        .unwrap()
        .epochs_completed,
        1
    );
    let mf1 = ModelFile::open(nc1_dir.join("weights/last.folo")).unwrap();
    let (mut m1, _) = FoloModel::from_file(&mf1, Purpose::Inference).unwrap();
    m1.fuse().unwrap();
    assert_eq!(
        format!(
            "{:?}",
            export_file(&mf1, &OnnxOptions { decode: true, ..OnnxOptions::new(64) }).unwrap().outputs[0]
                .shape[2]
        ),
        "Value(6)"
    );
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
    // ONNX export across sizes/o2o/f16/quantized
    let dir = TestDir::new("harden-onnx");
    for (scale, head, nc) in [("n", HeadMode::O2o, 3), ("s", HeadMode::O2m, 1)] {
        let m = fused_v1(scale, nc, head, 41, true);
        let (p32, p16) = (dir.join(format!("{scale}-32.folo")), dir.join(format!("{scale}-16.folo")));
        m.export(&p32, FloatDType::F32).unwrap();
        m.export(&p16, FloatDType::F16).unwrap();
        for (p, half, dynamic) in [(&p32, false, false), (&p16, true, true)] {
            let exp = export_file(
                &ModelFile::open(p).unwrap(),
                &OnnxOptions { half, dynamic, decode: true, max_det: 100, ..OnnxOptions::new(64) },
            )
            .unwrap();
            assert_eq!(
                exp.metadata.get("folo.onnx.outputs").map(String::as_str),
                Some(if head == HeadMode::O2o { "end2end" } else { "decoded" })
            );
        }
    }
    let mq = fused_v1("n", 2, HeadMode::O2m, 99, true);
    let mut meta = mq.metadata().unwrap();
    calibrate_v1(&mq, &rand_img_tensor(1, 64, 64, 100), Method::Mse).store(&mut meta).unwrap();
    let pq = dir.join("q.folo");
    folo_nn::io::save_weights(&pq, &meta, &mq).unwrap();
    assert_eq!(
        export_file(&ModelFile::open(&pq).unwrap(), &OnnxOptions { decode: true, ..OnnxOptions::new(64) })
            .unwrap()
            .outputs[0]
            .name,
        "detections"
    );

    // Tiny & extreme aspect images across f32/int8/rect/SEBF+DflCgr/DflRepulse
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

    // Corrupted/truncated .folo files + invalid calibration + GradScaler overflow backoff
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
    for _ in 0..200 {
        scaler.update(true);
    }
    assert!(scaler.scale().is_finite() && scaler.scale() > 0.0 && scaler.inv_scale().is_finite());
}
