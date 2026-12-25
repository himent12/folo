//! End-to-end trainer tests for opt-in weighted multi-teacher distillation (`DistillConfig::teacher_weights`).

use crate::common::{
    StopAfter, log_messages, run_and_assert_resume_bit_exact, shapes_cfg, synth_train_data, train_opts,
    weights_hash,
};
use folo_data::AugmentConfig;
use folo_test_support::TestDir;
use folo_vision::model::HeadMode;
use folo_vision::model::v2::{FoloV2Config, FoloV2Model};
use folo_vision::train::{OptimizerChoice, ResumeOverrides};
use folo_vision::{DistillConfig, TrainConfig, TrainData, TrainOptions, Trainer};

fn data() -> TrainData {
    synth_train_data(&shapes_cfg(8, 2, 64, 3, &["circle", "square"]))
}

fn micro_v2(epochs: u32) -> TrainConfig {
    TrainConfig {
        arch: "folo2-n".into(),
        epochs,
        batch: 4,
        nbs: 4,
        imgsz: 64,
        device: "cpu".into(),
        optimizer: OptimizerChoice::Adamw,
        lr0: 0.002,
        momentum: 0.9,
        warmup_epochs: 0.0,
        workers: 2,
        augment: AugmentConfig::none(),
        ..TrainConfig::default()
    }
}

fn v2_teacher(dir: &TestDir, scale: &str, seed: u64, iou_head: bool) -> String {
    let mut m = FoloV2Model::with_rng(
        FoloV2Config::new(scale, 2).unwrap().with_head(HeadMode::O2m).with_iou_head(iou_head),
        &mut folo_core::rng::Rng::seed(seed),
    )
    .unwrap();
    m.set_classes(vec!["circle".into(), "square".into()]).unwrap();
    m.fuse().unwrap();
    let path = dir.join(format!("teacher-v2-{scale}-{seed}-{iou_head}.folo"));
    m.save(&path).unwrap();
    path.to_string_lossy().into_owned()
}

fn run_hash_and_logs(cfg: TrainConfig) -> (u64, Vec<String>) {
    let (opts, log) = train_opts(None);
    let mut t = Trainer::new(cfg, data(), opts).unwrap();
    t.run().unwrap();
    (weights_hash(&t), log_messages(&log))
}

#[test]
fn weighted_multi_teacher_training_resume_and_validation() {
    let dir = TestDir::new("distill-teacher-weights");
    let t1 = v2_teacher(&dir, "n", 401, true);
    let t2 = v2_teacher(&dir, "s", 402, true);
    let spec = format!("{t1},{t2}");

    // 1. Weighted ensemble is deterministic, differs from equal-weight and flipped weights, and logs normalized `w=`.
    let make_cfg = |epochs: u32, ws: Option<Vec<f32>>| {
        let mut d = DistillConfig::new(&spec);
        d.teacher_weights = ws;
        d.iou_gain = 0.5;
        TrainConfig { v2_iou_head: Some(true), distill: Some(d), ..micro_v2(epochs) }
    };
    let (h_eq, log_eq) = run_hash_and_logs(make_cfg(1, None));
    assert!(!log_eq.iter().any(|l| l.contains("w=")));

    let (h_a, log_a) = run_hash_and_logs(make_cfg(1, Some(vec![4.0, 1.0])));
    let (h_a2, _) = run_hash_and_logs(make_cfg(1, Some(vec![0.8, 0.2])));
    let (h_flip, _) = run_hash_and_logs(make_cfg(1, Some(vec![0.2, 0.8])));
    assert_eq!(h_a, h_a2, "equivalent ratios [4.0, 1.0] and [0.8, 0.2] must match");
    assert_ne!(h_a, h_eq, "weighted ensemble must differ from equal-weight ensemble");
    assert_ne!(h_a, h_flip, "asymmetric teacher weights must respect teacher order");
    assert!(
        log_a
            .iter()
            .any(|l| l.contains("2-teacher ensemble") && l.contains("w=0.800") && l.contains("w=0.200")),
        "logs: {log_a:?}"
    );

    // 2. Bit-exact 2-epoch resume preserves `distill.teacher_weights` in checkpoint `folo.train`.
    let (dir_a, dir_b) = (dir.join("resume-a"), dir.join("resume-b"));
    let (_, log_b2) = run_and_assert_resume_bit_exact(
        make_cfg(2, Some(vec![0.75, 0.25])),
        &data(),
        &dir_a,
        &dir_b,
        "weighted multi-teacher resume",
    );
    assert!(log_messages(&log_b2).iter().any(|l| l.contains("w=0.750") && l.contains("w=0.250")));
    let ckpt_train = folo_nn::io::ModelFile::open(dir_b.join("weights/last.folo"))
        .unwrap()
        .checkpoint()
        .unwrap()
        .train
        .clone();
    assert_eq!(ckpt_train["distill"]["teacher_weights"], serde_json::json!([0.75, 0.25]));

    // 3. Resume override updates `teacher_weights` cleanly and rejects length mismatches cleanly.
    let ov_dir = dir.join("resume-override");
    Trainer::new(
        make_cfg(2, None),
        data(),
        TrainOptions { after_epoch: Some(Box::new(StopAfter(1))), ..train_opts(Some(&ov_dir)).0 },
    )
    .unwrap()
    .run()
    .unwrap();
    let ckpt = ov_dir.join("weights/last.folo");

    let mut bad_ov = DistillConfig::new(&spec);
    bad_ov.teacher_weights = Some(vec![0.5, 0.3, 0.2]);
    let bad_err = Trainer::resume(
        &ckpt,
        data(),
        TrainOptions::default(),
        ResumeOverrides { distill: Some(bad_ov.clone()), ..Default::default() },
    )
    .err()
    .expect("resume with mismatched teacher_weights length must fail");
    assert_eq!(bad_err.code(), "invalid_config");
    assert!(bad_err.to_string().contains("expected 2"), "got: {bad_err}");

    let bad_new = Trainer::new(make_cfg(1, Some(vec![1.0])), data(), TrainOptions::default())
        .err()
        .expect("new run with mismatched teacher_weights length must fail");
    assert_eq!(bad_new.code(), "invalid_config");
    assert!(bad_new.to_string().contains("expected 2"), "got: {bad_new}");

    let mut good_ov = DistillConfig::new(&spec);
    good_ov.iou_gain = 0.5;
    good_ov.teacher_weights = Some(vec![0.9, 0.1]);
    let (opts_ov, log_ov) = train_opts(Some(&ov_dir));
    let mut resumed = Trainer::resume(
        &ckpt,
        data(),
        opts_ov,
        ResumeOverrides { distill: Some(good_ov), ..Default::default() },
    )
    .unwrap();
    let summary = resumed.run().unwrap();
    assert_eq!(summary.epochs_completed, 2);
    assert!(log_messages(&log_ov).iter().any(|l| l.contains("w=0.900") && l.contains("w=0.100")));
}
