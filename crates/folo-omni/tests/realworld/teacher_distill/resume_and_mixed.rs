//! Checkpoint resume fingerprint enforcement, anonymous-model sidecar class-order validation,
//! mixed GT+pseudo per-row loss weighting, Self-Forcing (bptt=1/2), and GPU F16 AMP tests.

use folo_api::OmniTrainMode;
use folo_core::DType;
use folo_core::rng::Rng;
use folo_omni::{
    FoloOmniModel, FrozenVisionTeacher, OmniModelConfig, OmniTrainConfig, OmniTrainer, VisionTeacherConfig,
};
use folo_test_support::TestDir;

use super::common::{arena_classes, gpu, make_arena_world_ds, tiny_arena_model_cfg};
use super::{
    arena_teacher, assert_named_bits_eq, fast_joint_cfg, make_biased_v2_teacher, max_param_diff_prefix,
    mixed_batch, snapshot_named_bits, student_trainer,
};

#[test]
fn teacher_checkpoint_resume_fingerprint_sidecar_order_mixed_batch_and_self_forcing() {
    let dir = TestDir::new("omni-teacher-resume-mixed");
    let raw_dir = TestDir::new("omni-teacher-raw");
    let boxed_dir = TestDir::new("omni-teacher-boxed");
    let raw_ds = make_arena_world_ds(&raw_dir, 2, 4, false, 501);
    let boxed_ds = make_arena_world_ds(&boxed_dir, 2, 4, true, 502);
    let classes = arena_classes();
    let mcfg = tiny_arena_model_cfg(2, 0)
        .with_reward_done(false)
        .with_object_prior(true)
        .with_predictive_fusion(true)
        .with_iou_head(false);

    // 1. WorldSelfSupervised with enabled teacher is rejected; anonymous model with boxed sidecar
    //    rejects an inverted teacher class order; fresh trainer rejects conflicting enabled config.
    let vt_cfg = VisionTeacherConfig {
        enabled: true,
        conf_threshold: 0.35,
        max_detections: 8,
        pseudo_label_weight: 0.5,
        ..VisionTeacherConfig::default()
    };
    let wss_cfg = OmniTrainConfig {
        mode: OmniTrainMode::WorldSelfSupervised,
        ..fast_joint_cfg(1, 2, 503, vt_cfg.clone())
    };
    assert!(wss_cfg.validate(&mcfg).is_err());
    let anon_mcfg = OmniModelConfig { class_names: Vec::new(), ..mcfg.clone() };
    let mut rev_classes = classes.clone();
    rev_classes.reverse();
    let rev_teacher = FrozenVisionTeacher::new(
        make_biased_v2_teacher(classes.len(), &[2.5, -5.0, 2.0, -5.0], 504),
        rev_classes,
        &[],
        vt_cfg.clone(),
    )
    .unwrap();
    let tr_anon =
        student_trainer(&anon_mcfg, 505, &boxed_ds, fast_joint_cfg(1, 2, 506, vt_cfg.clone()), None).unwrap();
    assert!(
        tr_anon.with_vision_teacher(rev_teacher).is_err(),
        "anonymous model with boxed sidecar must reject inverted teacher class order"
    );
    let diff_cfg_teacher =
        arena_teacher(&classes, 504, VisionTeacherConfig { conf_threshold: 0.7, ..vt_cfg.clone() });
    let tr_conflict =
        student_trainer(&mcfg, 505, &raw_ds, fast_joint_cfg(1, 2, 506, vt_cfg.clone()), None).unwrap();
    assert!(tr_conflict.with_vision_teacher(diff_cfg_teacher).is_err());

    // 2. Checkpoint resume: uninterrupted 2-epoch run vs 1+1 resume with exact teacher (bit-exact!),
    //    while missing reattach or attaching a different teacher seed fails cleanly.
    let mk_teacher = |seed: u64| arena_teacher(&classes, seed, vt_cfg.clone());
    let cfg_full = fast_joint_cfg(2, 2, 510, vt_cfg.clone());
    let mut tr_full = student_trainer(&mcfg, 511, &raw_ds, cfg_full.clone(), None)
        .unwrap()
        .with_vision_teacher(mk_teacher(512))
        .unwrap();
    let sum_full = tr_full.run(None, None).unwrap();

    let run_dir = dir.join("ckpt_run");
    let mut tr_part1 = student_trainer(&mcfg, 511, &raw_ds, cfg_full.clone(), Some(run_dir.clone()))
        .unwrap()
        .with_vision_teacher(mk_teacher(512))
        .unwrap();
    let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let stop_flag = stop.clone();
    let mut stop_cb = move |rep: &folo_omni::OmniEpochReport| {
        if rep.epoch >= 1 {
            stop_flag.store(true, std::sync::atomic::Ordering::Relaxed);
        }
    };
    tr_part1.run(Some(stop), Some(&mut stop_cb)).unwrap();
    let ckpt = run_dir.join("weights/last.folo");
    assert!(ckpt.is_file());

    // Resuming without reattaching teacher must fail on run().
    let mut res_missing =
        OmniTrainer::resume_with_config(&ckpt, cfg_full.clone(), raw_ds.clone(), None, None).unwrap();
    assert!(res_missing.run(None, None).is_err());
    // Resuming with DIFFERENT teacher weights (same VisionTeacherConfig!) must fail fingerprint check.
    let res_wrong =
        OmniTrainer::resume_with_config(&ckpt, cfg_full.clone(), raw_ds.clone(), None, None).unwrap();
    assert!(
        res_wrong.with_vision_teacher(mk_teacher(999)).is_err(),
        "different teacher checkpoint with identical config must be rejected by fingerprint"
    );
    // Resuming with the exact same teacher matches uninterrupted run bit-for-bit!
    let mut res_ok = OmniTrainer::resume_with_config(&ckpt, cfg_full, raw_ds.clone(), None, None)
        .unwrap()
        .with_vision_teacher(mk_teacher(512))
        .unwrap();
    let sum_resumed = res_ok.run(None, None).unwrap();
    assert_eq!(sum_full.final_train_loss.total.to_bits(), sum_resumed.final_train_loss.total.to_bits());
    assert_named_bits_eq(
        &snapshot_named_bits(tr_full.model()),
        &snapshot_named_bits(res_ok.model()),
        "teacher checkpoint bit-exact resume",
    );

    // 3. Mixed batch with `pseudo_label_weight = 0.0` must still update `detect_head` from human
    //    GT row 0 (NOT erase human supervision) and keep `adaptive_task_balance` raw det finite!
    let mixed_batch = mixed_batch(&boxed_ds, 520);
    let zero_pw_cfg = VisionTeacherConfig {
        enabled: true,
        override_ground_truth: false,
        pseudo_label_weight: 0.0,
        ..VisionTeacherConfig::default()
    };
    let mut mixed_train_cfg = fast_joint_cfg(1, 2, 521, zero_pw_cfg.clone());
    mixed_train_cfg.adaptive_task_balance = true;
    let mixed_teacher = arena_teacher(&classes, 522, zero_pw_cfg);
    let m_mixed = FoloOmniModel::new(mcfg.clone(), &mut Rng::seed(523)).unwrap();
    let before_mixed = snapshot_named_bits(&m_mixed);
    let mut tr_mixed = OmniTrainer::new_world(m_mixed, boxed_ds, None, mixed_train_cfg, None)
        .unwrap()
        .with_vision_teacher(mixed_teacher)
        .unwrap();
    let mixed_loss = tr_mixed.step_world_batch(&mixed_batch).unwrap();
    assert!(mixed_loss.is_finite() && mixed_loss.det > 0.0);
    assert!(
        max_param_diff_prefix(&before_mixed, &snapshot_named_bits(tr_mixed.model()), "detect_head.") > 1e-6,
        "pseudo_label_weight=0.0 on mixed batch must still train detect_head from GT row 0"
    );

    // 4. Self-Forcing (`self_forcing_prob = 1.0`, `context_noise_std = 0.1`) on both bptt=1 & bptt=2.
    for bptt_steps in [1usize, 2usize] {
        let sf_cfg = OmniTrainConfig {
            bptt_steps,
            self_forcing_prob: 1.0,
            self_forcing_steps: 1,
            context_noise_std: 0.1,
            ..fast_joint_cfg(1, 2, 530 + bptt_steps as u64, vt_cfg.clone())
        };
        let mut tr_sf = student_trainer(&mcfg, 535, &raw_ds, sf_cfg, None)
            .unwrap()
            .with_vision_teacher(mk_teacher(512))
            .unwrap();
        let sum_sf = tr_sf.run(None, None).unwrap();
        assert!(sum_sf.final_train_loss.is_finite() && sum_sf.teacher_pseudo_boxes_generated > 0);
    }

    // 5. Optional GPU F16 teacher + student AMP smoke test when F16 GPU adapter is available.
    if let Some(dev) = gpu()
        && folo_core::backend::computes_f16(dev)
    {
        let mut gpu_v2 = make_biased_v2_teacher(classes.len(), &[2.5, -5.0, 2.0, -5.0], 540);
        gpu_v2.to_device(dev).unwrap();
        gpu_v2.to_dtype(DType::F16).unwrap();
        let gpu_teacher =
            FrozenVisionTeacher::new(gpu_v2, classes.clone(), &classes, vt_cfg.clone()).unwrap();
        let gpu_cfg = OmniTrainConfig { device: dev, amp: true, ..fast_joint_cfg(1, 2, 541, vt_cfg) };
        let mut tr_gpu = student_trainer(&mcfg, 542, &raw_ds, gpu_cfg, None)
            .unwrap()
            .with_vision_teacher(gpu_teacher)
            .unwrap();
        let sum_gpu = tr_gpu.run(None, None).unwrap();
        assert!(sum_gpu.final_train_loss.is_finite() && sum_gpu.teacher_pseudo_boxes_generated > 0);
    }
}
