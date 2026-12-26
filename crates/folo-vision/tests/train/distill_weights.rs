//! End-to-end trainer tests for opt-in weighted multi-teacher distillation (`DistillConfig::teacher_weights`).

use super::distill::{data, fused_teacher, micro_v2, resume_with, stop_at_one, train};
use crate::common::{log_messages, run_and_assert_resume_bit_exact};
use folo_test_support::TestDir;
use folo_vision::train::ResumeOverrides;
use folo_vision::{DistillConfig, TrainConfig, TrainOptions, Trainer};
#[test]
fn weighted_multi_teacher_training_resume_and_validation() {
    let dir = TestDir::new("distill-teacher-weights");
    let t1 = fused_teacher(&dir, "n", 401, true);
    let t2 = fused_teacher(&dir, "s", 402, true);
    let spec = format!("{t1},{t2}");

    // 1. Weighted ensemble is deterministic, differs from equal-weight and flipped weights, and logs normalized `w=`.
    let make_cfg = |epochs: u32, ws: Option<Vec<f32>>| {
        let mut d = DistillConfig::new(&spec);
        d.teacher_weights = ws;
        d.iou_gain = 0.5;
        TrainConfig { v2_iou_head: Some(true), distill: Some(d), ..micro_v2(epochs) }
    };
    let (h_eq, log_eq) = train(make_cfg(1, None));
    assert!(!log_eq.iter().any(|l| l.contains("w=")));

    let (h_a, log_a) = train(make_cfg(1, Some(vec![4.0, 1.0])));
    let (h_a2, _) = train(make_cfg(1, Some(vec![0.8, 0.2])));
    let (h_flip, _) = train(make_cfg(1, Some(vec![0.2, 0.8])));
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
    stop_at_one(&ov_dir, make_cfg(2, None), data());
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
    let (mut resumed, log_ov) = resume_with(&ov_dir, data(), good_ov, None);
    let summary = resumed.run().unwrap();
    assert_eq!(summary.epochs_completed, 2);
    assert!(log_messages(&log_ov).iter().any(|l| l.contains("w=0.900") && l.contains("w=0.100")));
}
