//! Pipeline hardening (M4 resume, ONNX, int8, zero-GT, nc=1, extreme images, corrupted `.folo`,
//! `GradScaler` overflow) and NorMuon + Cautious MuSGD frontier recipe end-to-end tests.

use std::sync::Arc;

use crate::common::{
    assert_ckpts_eq, assert_in_bounds, calibrate_v1, cpu_tiny_train_cfg, epochs_of, fused_v1, log_messages,
    module_bits, pcfg, rand_img_tensor, run_and_assert_resume_bit_exact, shapes_cfg, synth_train_data,
    train_opts,
};
use crate::{opts_stop, resume, run_dir};
use folo_api::RunStatus;
use folo_core::Tensor;
use folo_data::{AugmentConfig, BBox, Image, InMemoryDataset, Sample, Split};
use folo_nn::io::{FloatDType, ModelFile, Namespace, Purpose};
use folo_nn::optim::{MuonNormMode, NorMuonConfig};
use folo_nn::{EmaMode, GradScaler, Module};
use folo_test_support::TestDir;
use folo_vision::cocoeval::CocoEval;
use folo_vision::export::onnx::{OnnxOptions, export_file};
use folo_vision::fusion::{BoxFusion, ScoreRule};
use folo_vision::loss::{BoxLossKind, LossConfig};
use folo_vision::model::quant::{self, Calibration, META_KEY, Method};
use folo_vision::model::v2::{FoloV2Config, FoloV2Model};
use folo_vision::model::{FoloModel, HeadMode};
use folo_vision::train::OptimizerChoice;
use folo_vision::val::{ValConfig, val_metrics, validate, validate_detector};
use folo_vision::{Error, PredictConfig, Predictor, TrainConfig, TrainData, TrainOptions, Trainer};

fn tiny_data(train: usize, val: usize, nc: usize) -> TrainData {
    let mut cfg = shapes_cfg(train, val, 64, 17, &["circle", "square", "triangle", "star"][..nc]);
    cfg.max_objects = 2;
    synth_train_data(&cfg)
}

#[test]
fn train_resume_m4_zero_gt_and_single_class_e2e() {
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
    let (log_full, log_split) = run_and_assert_resume_bit_exact(cfg, &data, &dir_full, &dir_split, "m4");
    let (la, lb) = (&epochs_of(&log_full)[1].train_loss, &epochs_of(&log_split)[0].train_loss);
    assert_eq!(
        (la.total.to_bits(), la.box_.to_bits(), la.cls.to_bits()),
        (lb.total.to_bits(), lb.box_.to_bits(), lb.cls.to_bits())
    );
    let (mf_f, mf_s) = (
        ModelFile::open(dir_full.join("weights/last.folo")).unwrap(),
        ModelFile::open(dir_split.join("weights/last.folo")).unwrap(),
    );
    for purpose in [Purpose::Inference, Purpose::Training] {
        assert_eq!(
            module_bits(&FoloModel::from_file(&mf_f, purpose).unwrap().0),
            module_bits(&FoloModel::from_file(&mf_s, purpose).unwrap().0)
        );
    }

    // Zero-GT val, COCOeval, and train
    let classes = vec!["obj".into(), "other".into()];
    let sample = |w, h, rgb, boxes| Sample { image: Image::new(w, h, rgb), boxes, weights: None };
    let empty_val = Arc::new(InMemoryDataset {
        samples: vec![sample(64, 64, [32, 64, 96], vec![]), sample(64, 48, [120, 80, 40], vec![])],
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
            sample(64, 64, [10, 20, 30], vec![BBox::new(0, 0.5, 0.5, 0.3, 0.3)]),
            sample(64, 64, [40, 50, 60], vec![BBox::new(1, 0.4, 0.6, 0.25, 0.25)]),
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

#[test]
fn frontier_nano_normuon_cautious_budget_validation_resume_and_w2_val() {
    let mut frontier = FoloV2Model::new(
        FoloV2Config::new("n", 80)
            .unwrap()
            .with_plus(true)
            .with_iou_head(true)
            .with_fdr_loops(1)
            .with_mhc_neck(true),
    )
    .unwrap();
    frontier.fuse().unwrap();
    assert!(frontier.num_parameters() < 2_408_932, "fused {} >= YOLO26n", frontier.num_parameters());

    let frontier_cfg = |epochs| {
        let mut c = crate::common::tiny_v2(epochs, 2);
        (c.seed, c.v2_plus, c.v2_iou_head, c.v2_fdr_loops, c.v2_mhc_neck) =
            (17, Some(true), Some(true), Some(1), Some(true));
        (c.loss.golsd_weight, c.loss.tal.stal_min_px, c.musgd.normuon_beta2, c.musgd.cautious) =
            (0.5, 16.0, Some(0.95), true);
        c
    };

    for cfg in [TrainConfig::default(), TrainConfig::for_arch("folo2-n")] {
        let mut json = serde_json::to_value(&cfg).unwrap();
        assert!(json["musgd"].get("normuon_beta2").is_none() && json["musgd"].get("cautious").is_none());
        json.as_object_mut().unwrap().remove("musgd");
        let legacy: TrainConfig = serde_json::from_value(json).unwrap();
        assert_eq!((legacy.musgd.normuon_beta2, legacy.musgd.cautious), (None, false));
    }
    let mut zero_b2 = frontier_cfg(1);
    zero_b2.musgd.normuon_beta2 = Some(0.0);
    zero_b2.validate().unwrap();
    let en = serde_json::to_value(frontier_cfg(1)).unwrap();
    assert_eq!(serde_json::from_value::<TrainConfig>(en).unwrap().musgd.normuon_beta2, Some(0.95));

    let td = synth_train_data(&shapes_cfg(2, 2, 64, 23, &["circle", "square"]));
    for bad in [1.0, 0.99999999, -0.1, f64::NAN, f64::INFINITY] {
        let mut cfg = frontier_cfg(1);
        cfg.musgd.normuon_beta2 = Some(bad);
        for err in
            [cfg.validate().unwrap_err(), Trainer::new(cfg, td.clone(), train_opts(None).0).err().unwrap()]
        {
            assert!(matches!(&err, Error::Config(m) if m.contains("musgd.normuon_beta2")));
        }
    }
    for (opt_choice, auto_rule) in
        [(OptimizerChoice::Adamw, 5), (OptimizerChoice::Sgd, 5), (OptimizerChoice::Auto, 3)]
    {
        let mut cfg = TrainConfig {
            auto_rule,
            epochs: 1,
            batch: 2,
            nbs: 2,
            imgsz: 64,
            device: "cpu".into(),
            workers: 0,
            augment: AugmentConfig::none(),
            ..TrainConfig::for_arch_and_optimizer("folo2-n", opt_choice)
        };
        (cfg.musgd.normuon_beta2, cfg.musgd.cautious) = (Some(0.95), true);
        assert!(
            Trainer::new(cfg, td.clone(), train_opts(None).0)
                .unwrap()
                .param_groups()
                .iter()
                .all(|g| !g.cautious)
        );
    }
    let mut split_cfg = frontier_cfg(1);
    split_cfg.backbone_lr_scale = 0.25;
    let t_split = Trainer::new(split_cfg, td.clone(), train_opts(None).0).unwrap();
    assert!(
        t_split.param_groups().iter().any(|g| g.name.ends_with(".backbone"))
            && t_split.param_groups().iter().all(|g| g.cautious)
    );

    let (dir_a, dir_b) = (run_dir("frontier-normuon-a"), run_dir("frontier-normuon-b"));
    let (opts_a, log_a) = train_opts(Some(&dir_a));
    let mut a = Trainer::new(frontier_cfg(3), td.clone(), opts_a).unwrap();
    assert!(a.param_groups().iter().all(|g| g.cautious));
    let sum_a = a.run().unwrap();
    assert_eq!((sum_a.status, sum_a.epochs_completed, a.schedule().step()), (RunStatus::Completed, 3, 3));
    assert!(log_messages(&log_a).iter().any(|m| m.contains("normuon 0.95") && m.contains("cautious")));

    let mut b1 = Trainer::new(frontier_cfg(3), td.clone(), opts_stop(&dir_b, 2)).unwrap();
    assert_eq!((b1.run().unwrap().status, b1.schedule().step()), (RunStatus::Stopped, 2));
    let ckpt_b = dir_b.join("weights/last.folo");
    let file = ModelFile::open(&ckpt_b).unwrap();
    let meta = file.checkpoint().unwrap();
    assert_eq!(
        (meta.optim.step, meta.optim.muon_norm),
        (2, Some(MuonNormMode::NorMuon(NorMuonConfig::new(0.95))))
    );
    assert!(
        meta.optim.groups.iter().all(|g| g.cautious)
            && file.names(Namespace::Optim).iter().any(|n| n.ends_with(".normuon_v"))
    );

    let mut b2 = resume(&ckpt_b, td.clone(), train_opts(Some(&dir_b)).0);
    assert!(b2.schedule().step() == 2 && b2.param_groups().iter().all(|g| g.cautious));
    assert_eq!((b2.run().unwrap().status, b2.schedule().step()), (RunStatus::Completed, 3));
    assert_ckpts_eq(&dir_a.join("weights/last.folo"), &ckpt_b, "frontier-normuon-cautious");

    b2.detector().eval();
    let mut val_cfg = ValConfig { workers: 0, ..ValConfig::new(64, 2) };
    (val_cfg.nms.fusion, val_cfg.nms.fusion_iou) = (BoxFusion::W2, 0.6);
    let vr = validate_detector(b2.detector(), td.val.clone(), &val_cfg).unwrap();
    assert!(
        vr.report.map50.is_finite()
            && vr.report.map50_95.is_finite()
            && vr.report.num_images == td.val.len() as u64
    );
}
