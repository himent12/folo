//! End-to-end pipeline hardening tests (training resume with M4 options, ONNX export across checkpoints & head
//! modes, int8 calibration/inference edge cases, zero-GT & single-class datasets, extreme/tiny images,
//! corrupted `.folo` files, and post-processing numerical stability).

mod common;

use std::sync::Arc;

use common::{
    assert_in_bounds, calibrate_v1, cpu_tiny_train_cfg, epochs_of, fused_v1, pcfg, rand_img_tensor,
    run_and_assert_resume_bit_exact, shapes_cfg, synth_train_data,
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
fn train_resume_parity_with_m4_options_musgd_freeze_backbone_power_ema_wiou() {
    let data = tiny_data(4, 2, 2);
    let cfg = TrainConfig {
        optimizer: OptimizerChoice::Musgd,
        lr0: 0.005,
        warmup_epochs: 0.5,
        ema_mode: EmaMode::Power,
        backbone_lr_scale: 0.25,
        freeze_backbone_epochs: 1,
        loss: LossConfig { box_loss: BoxLossKind::WiouV3, ..LossConfig::default() },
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
    let mf_full = ModelFile::open(dir_full.join("weights/last.folo")).unwrap();
    let mf_split = ModelFile::open(dir_split.join("weights/last.folo")).unwrap();
    let (ck_full, ck_split) = (mf_full.checkpoint().unwrap(), mf_split.checkpoint().unwrap());
    assert_eq!((ck_full.epoch, ck_full.sched.step), (ck_split.epoch, ck_split.sched.step));
    for purpose in [Purpose::Inference, Purpose::Training] {
        let (m_full, _) = FoloModel::from_file(&mf_full, purpose).unwrap();
        let (m_split, _) = FoloModel::from_file(&mf_split, purpose).unwrap();
        let (s_full, s_split) = (m_full.state(), m_split.state());
        assert_eq!(s_full.len(), s_split.len());
        for (a, b) in s_full.iter().zip(s_split.iter()) {
            assert_eq!(a.0, b.0);
            assert_eq!(
                a.1.to_vec::<f32>().unwrap().iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                b.1.to_vec::<f32>().unwrap().iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "weight mismatch after resume ({purpose:?}) on {}",
                a.0
            );
        }
    }
}

#[test]
fn onnx_export_file_handles_sizes_o2o_f16_and_quantized_checkpoints() {
    let dir = TestDir::new("harden-onnx");
    for (scale, head, nc) in [("n", HeadMode::O2o, 3), ("s", HeadMode::O2m, 1)] {
        let m = fused_v1(scale, nc, head, 41, true);
        let (p_f32, p_f16) = (dir.join(format!("{scale}-f32.folo")), dir.join(format!("{scale}-f16.folo")));
        m.export(&p_f32, FloatDType::F32).unwrap();
        m.export(&p_f16, FloatDType::F16).unwrap();

        for (tag, p, half, dynamic) in
            [("f32-static", &p_f32, false, false), ("f16-dynamic", &p_f16, true, true)]
        {
            let exp = export_file(
                &ModelFile::open(p).unwrap(),
                &OnnxOptions { half, dynamic, decode: true, max_det: 100, ..OnnxOptions::new(64) },
            )
            .unwrap();
            assert!(!exp.bytes.is_empty() && exp.inputs.len() == 1 && exp.outputs.len() == 1);
            assert_eq!((exp.outputs[0].name.as_str(), exp.outputs[0].shape.len()), ("detections", 3));
            assert_eq!(
                exp.metadata.get("folo.onnx.outputs").map(String::as_str),
                Some(if head == HeadMode::O2o { "end2end" } else { "decoded" })
            );
            if head == HeadMode::O2o {
                assert_eq!(
                    (exp.outputs[0].dtype, format!("{:?}", exp.outputs[0].shape[2])),
                    ("float", "Value(6)".into())
                );
            } else {
                assert_eq!(format!("{:?}", exp.outputs[0].shape[2]), format!("Value({})", 4 + nc));
            }
            let out_path = dir.join(format!("{scale}-{tag}.onnx"));
            exp.write_to(&out_path).unwrap();
            assert_eq!(std::fs::read(&out_path).unwrap(), exp.bytes);
        }
    }

    let m = fused_v1("n", 2, HeadMode::O2m, 99, true);
    let mut meta = m.metadata().unwrap();
    calibrate_v1(&m, &rand_img_tensor(1, 64, 64, 100), Method::Mse).store(&mut meta).unwrap();
    let p_q = dir.join("quantized.folo");
    folo_nn::io::save_weights(&p_q, &meta, &m).unwrap();
    let mf_q = ModelFile::open(&p_q).unwrap();
    assert!(Calibration::from_metadata(mf_q.metadata()).unwrap().is_some());
    let exp_q = export_file(&mf_q, &OnnxOptions { decode: true, ..OnnxOptions::new(64) }).unwrap();
    assert!(!exp_q.bytes.is_empty() && exp_q.outputs[0].name == "detections");
}

#[test]
fn zero_gt_dataset_produces_clean_finite_val_and_train_metrics() {
    let classes = vec!["obj".into(), "other".into()];
    let empty_gt_val = Arc::new(InMemoryDataset {
        samples: vec![
            Sample { image: Image::new(64, 64, [32, 64, 96]), boxes: vec![] },
            Sample { image: Image::new(64, 48, [120, 80, 40]), boxes: vec![] },
        ],
        classes: classes.clone(),
        split: Split::Val,
    });
    let m = fused_v1("n", 2, HeadMode::O2m, 55, true);
    let res = validate(
        &m,
        empty_gt_val.clone(),
        &ValConfig { workers: 0, keep_detections: true, ..ValConfig::new(64, 2) },
    )
    .unwrap();
    let vm = val_metrics(&res.report);
    assert!(
        vm.map50 == 0.0
            && vm.map50_95 == 0.0
            && vm.precision.is_finite()
            && vm.recall.is_finite()
            && vm.best_f1_conf.is_none()
    );

    let mut ce = CocoEval::new(classes.len());
    for (idx, dets) in &res.detections {
        ce.add_image(*idx as u64, dets, &[]);
    }
    let summary = ce.compute();
    assert!(summary.ap.is_finite() && summary.ap50.is_finite());

    let train_ds = Arc::new(InMemoryDataset {
        samples: vec![
            Sample { image: Image::new(64, 64, [10, 20, 30]), boxes: vec![BBox::new(0, 0.5, 0.5, 0.3, 0.3)] },
            Sample {
                image: Image::new(64, 64, [40, 50, 60]),
                boxes: vec![BBox::new(1, 0.4, 0.6, 0.25, 0.25)],
            },
        ],
        classes: classes.clone(),
        split: Split::Train,
    });
    let dir = TestDir::new("harden-zero-gt-train");
    let sum = Trainer::new(
        cpu_tiny_train_cfg(1),
        TrainData { train: train_ds, val: empty_gt_val, classes },
        TrainOptions { run_dir: Some(dir.to_path_buf()), ..Default::default() },
    )
    .unwrap()
    .run()
    .unwrap();
    assert!(
        sum.epochs_completed == 1
            && sum.epochs[0].val.map50_95.is_finite()
            && dir.join("weights/last.folo").is_file()
            && dir.join("weights/best.folo").is_file()
    );
}

#[test]
fn single_class_model_works_across_train_val_predict_quantize_and_onnx() {
    let dir = TestDir::new("harden-nc1");
    let cfg = TrainConfig { head: HeadMode::O2o, ..cpu_tiny_train_cfg(1) };
    let sum = Trainer::new(
        cfg,
        tiny_data(4, 2, 1),
        TrainOptions { run_dir: Some(dir.to_path_buf()), ..Default::default() },
    )
    .unwrap()
    .run()
    .unwrap();
    assert_eq!(sum.epochs_completed, 1);

    let mf = ModelFile::open(dir.join("weights/last.folo")).unwrap();
    let (mut m, _) = FoloModel::from_file(&mf, Purpose::Inference).unwrap();
    m.fuse().unwrap();
    assert_eq!(
        format!(
            "{:?}",
            export_file(&mf, &OnnxOptions { decode: true, ..OnnxOptions::new(64) }).unwrap().outputs[0].shape
                [2]
        ),
        "Value(6)"
    );

    m.set_int8(Some(calibrate_v1(&m, &rand_img_tensor(1, 64, 64, 77), Method::Percentile { p: 1e-3 })))
        .unwrap();
    let out = Predictor::new(m, pcfg(64, 0.01, 300))
        .unwrap()
        .predict(&Image::new(48, 32, [100, 120, 140]))
        .unwrap();
    assert!(
        out.detections
            .iter()
            .all(|d| d.class == 0 && d.score.is_finite() && d.bbox.to_array().iter().all(|v| v.is_finite()))
    );
}

#[test]
fn predictor_handles_tiny_and_extreme_aspect_images_in_f32_int8_and_postproc_rules() {
    let imgs = [
        Image::new(1, 1, [200, 100, 50]),
        Image::new(8, 8, [10, 200, 30]),
        Image::new(1000, 1, [80, 90, 100]),
        Image::new(1, 1000, [50, 150, 250]),
    ];
    let mut m_f32 = fused_v1("n", 2, HeadMode::O2m, 12, true);
    let cal = calibrate_v1(&m_f32, &rand_img_tensor(1, 64, 64, 13), Method::MinMax);
    assert!(cal.u8_stem);

    for (use_int8, rect) in [(false, true), (false, false), (true, true), (true, false)] {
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
            assert!(
                !p1.detections.is_empty()
                    && p1.detections == p2.detections
                    && (p1.width, p1.height) == (img.width, img.height)
            );
            assert_in_bounds(&p1.detections, img.width, img.height, 1e-3);
        }
        assert_eq!(pred.predict_batch(&imgs).unwrap().len(), imgs.len());
    }

    m_f32.set_int8(None).unwrap();
    let pred_rep = Predictor::new(
        m_f32,
        PredictConfig { fusion: BoxFusion::Dfl, score: ScoreRule::DflRepulse, ..pcfg(64, 0.0, 300) },
    )
    .unwrap();
    let (a, b) = (pred_rep.predict(&imgs[1]).unwrap(), pred_rep.predict(&imgs[1]).unwrap());
    assert!(!a.detections.is_empty() && a.detections == b.detections);
}

#[test]
fn corrupted_and_truncated_folo_files_fail_cleanly() {
    let dir = TestDir::new("harden-corrupt");
    let m = fused_v1("n", 2, HeadMode::O2m, 23, true);
    let good = dir.join("good.folo");
    m.save(&good).unwrap();
    let raw = std::fs::read(&good).unwrap();

    let mut bad_json = raw.clone();
    bad_json[8] = b'!';
    for (name, bytes) in [
        ("empty.folo", &raw[..0]),
        ("tiny.folo", &raw[..4]),
        ("trunc_hdr.folo", &raw[..24]),
        ("trunc_body.folo", &raw[..raw.len() - 16]),
        ("bad_json.folo", &bad_json[..]),
    ] {
        let p = dir.join(name);
        std::fs::write(&p, bytes).unwrap();
        assert!(ModelFile::open(&p).is_err(), "{name}");
    }
    for payload in [r#"{"version":99,"method":{"kind":"min_max"},"images":1,"ranges":{}}"#, "{not json"] {
        let mut meta = m.metadata().unwrap();
        meta.extra.insert(META_KEY.into(), payload.into());
        assert!(Calibration::from_metadata(&meta).is_err());
    }
    let mut cal = quant::calib::Calibrator::new();
    assert!(cal.observe(&m, &Tensor::full([1, 3, 64, 64], f32::NAN)).is_err());
    cal.next_pass();
    assert!(cal.finish(Method::MinMax).is_err());
}

#[test]
fn grad_scaler_overflow_skips_and_backs_off_cleanly() {
    let mut scaler = GradScaler::new();
    let s0 = scaler.scale();
    scaler.update(true);
    assert_eq!(
        (scaler.scale(), scaler.growth_tracker(), scaler.skipped_steps(), scaler.skip_streak()),
        (s0 * 0.5, 0, 1, 1)
    );
    for _ in 0..200 {
        scaler.update(true);
    }
    assert!(scaler.scale().is_finite() && scaler.scale() > 0.0 && scaler.inv_scale().is_finite());
}
