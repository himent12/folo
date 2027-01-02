//! Weighted multi-teacher ensemble distillation (`teacher_weights` normalization, bit-exact resume, and override validation).

use crate::common::{log_messages, run_and_assert_resume_bit_exact};
use crate::distill::{assert_has_log, data, fused_teacher, micro_v2, resume_with, stop_at_one, train};
use folo_nn::io::ModelFile;
use folo_test_support::TestDir;
use folo_vision::train::ResumeOverrides;
use folo_vision::{DistillConfig, TrainConfig, TrainOptions, Trainer};

#[test]
fn multi_teacher_weights_normalization_resume_and_override_validation() {
    let dir = TestDir::new("distill-weights");
    let (ft1, ft2) = (fused_teacher(&dir, "n", 201, true), fused_teacher(&dir, "s", 202, true));
    let spec = format!("{ft1},{ft2}");
    let w_cfg = |epochs, ws| TrainConfig {
        v2_iou_head: Some(true),
        distill: Some(DistillConfig { iou_gain: 0.5, teacher_weights: ws, ..DistillConfig::new(&spec) }),
        ..micro_v2(epochs)
    };
    let (h_eq, log_eq) = train(w_cfg(1, None));
    let ((hw_a, log_wa), (hw_a2, _), (hw_flip, _)) = (
        train(w_cfg(1, Some(vec![4.0, 1.0]))),
        train(w_cfg(1, Some(vec![0.8, 0.2]))),
        train(w_cfg(1, Some(vec![0.2, 0.8]))),
    );
    assert!(!log_eq.iter().any(|l| l.contains("w=")) && hw_a == hw_a2 && hw_a != h_eq && hw_a != hw_flip);
    assert_has_log(&log_wa, &["2-teacher ensemble", "w=0.800", "w=0.200"]);
    let (_, log_wb) = run_and_assert_resume_bit_exact(
        w_cfg(2, Some(vec![0.75, 0.25])),
        &data(),
        &dir.join("w-a"),
        &dir.join("w-b"),
        "weighted resume",
    );
    assert_has_log(&log_messages(&log_wb), &["w=0.750", "w=0.250"]);
    assert_eq!(
        ModelFile::open(dir.join("w-b/weights/last.folo")).unwrap().checkpoint().unwrap().train["distill"]["teacher_weights"],
        serde_json::json!([0.75, 0.25])
    );

    let ov_dir = dir.join("w-override");
    stop_at_one(&ov_dir, w_cfg(2, None), data());
    let bad_ov = DistillConfig { teacher_weights: Some(vec![0.5, 0.3, 0.2]), ..DistillConfig::new(&spec) };
    for err in [
        Trainer::resume(
            ov_dir.join("weights/last.folo"),
            data(),
            TrainOptions::default(),
            ResumeOverrides { distill: Some(bad_ov), ..Default::default() },
        )
        .err()
        .unwrap(),
        Trainer::new(w_cfg(1, Some(vec![1.0])), data(), TrainOptions::default()).err().unwrap(),
    ] {
        assert!(err.code() == "invalid_config" && err.to_string().contains("expected 2"));
    }
    let (mut rw, log_rw) = resume_with(
        &ov_dir,
        data(),
        DistillConfig { iou_gain: 0.5, teacher_weights: Some(vec![0.9, 0.1]), ..DistillConfig::new(&spec) },
        None,
    );
    assert_eq!(rw.run().unwrap().epochs_completed, 2);
    assert_has_log(&log_messages(&log_rw), &["w=0.900", "w=0.100"]);
}
