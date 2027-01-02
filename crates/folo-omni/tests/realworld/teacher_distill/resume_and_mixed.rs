//! Checkpoint resume fingerprint enforcement, anonymous-model sidecar class-order validation,
//! mixed GT+pseudo per-row loss weighting, Self-Forcing (bptt=1/2), and GPU F16 AMP tests.

use super::{arena_teacher, fast_joint_cfg, make_biased_v2_teacher, mixed_batch, student_trainer};
use crate::common::{prelude::*, set_fields, *};

#[test]
fn teacher_checkpoint_resume_fingerprint_sidecar_order_mixed_batch_and_self_forcing() {
    let (dir, raw_dir, boxed_dir) = (
        TestDir::new("omni-teacher-resume-mixed"),
        TestDir::new("omni-teacher-raw"),
        TestDir::new("omni-teacher-boxed"),
    );
    let (raw_ds, boxed_ds) =
        (make_arena_world_ds(&raw_dir, 2, 4, false, 501), make_arena_world_ds(&boxed_dir, 2, 4, true, 502));
    let classes = arena_classes();
    let mcfg = tiny_arena_model_cfg(2, 0)
        .with_reward_done(false)
        .with_object_prior(true)
        .with_predictive_fusion(true)
        .with_iou_head(false);
    let vt_cfg = set_fields!(VisionTeacherConfig::default(); enabled = true, conf_threshold = 0.35, max_detections = 8, pseudo_label_weight = 0.5);
    assert!(
        OmniTrainConfig {
            mode: OmniTrainMode::WorldSelfSupervised,
            ..fast_joint_cfg(1, 2, 503, vt_cfg.clone())
        }
        .validate(&mcfg)
        .is_err()
    );

    let rev_teacher = FrozenVisionTeacher::new(
        make_biased_v2_teacher(classes.len(), &[2.5, -5.0, 2.0, -5.0], 504),
        classes.iter().rev().cloned().collect(),
        &[],
        vt_cfg.clone(),
    )
    .unwrap();
    assert!(
        student_trainer(
            &OmniModelConfig { class_names: Vec::new(), ..mcfg.clone() },
            505,
            &boxed_ds,
            fast_joint_cfg(1, 2, 506, vt_cfg.clone()),
            None
        )
        .unwrap()
        .with_vision_teacher(rev_teacher)
        .is_err()
            && student_trainer(&mcfg, 505, &raw_ds, fast_joint_cfg(1, 2, 506, vt_cfg.clone()), None)
                .unwrap()
                .with_vision_teacher(arena_teacher(
                    &classes,
                    504,
                    VisionTeacherConfig { conf_threshold: 0.7, ..vt_cfg.clone() }
                ))
                .is_err()
    );

    let mk_t = |seed: u64| arena_teacher(&classes, seed, vt_cfg.clone());
    let cfg_full = fast_joint_cfg(2, 2, 510, vt_cfg.clone());
    let mut tr_full = student_trainer(&mcfg, 511, &raw_ds, cfg_full.clone(), None)
        .unwrap()
        .with_vision_teacher(mk_t(512))
        .unwrap();
    let sum_full = tr_full.run(None, None).unwrap();

    let run_dir = dir.join("ckpt_run");
    let mut tr_p1 = student_trainer(&mcfg, 511, &raw_ds, cfg_full.clone(), Some(run_dir.clone()))
        .unwrap()
        .with_vision_teacher(mk_t(512))
        .unwrap();
    run_until_epoch(&mut tr_p1, 1);
    let ckpt = run_dir.join("weights/last.folo");
    assert!(ckpt.is_file());
    let resume =
        || OmniTrainer::resume_with_config(&ckpt, cfg_full.clone(), raw_ds.clone(), None, None).unwrap();
    assert!(resume().run(None, None).is_err() && resume().with_vision_teacher(mk_t(999)).is_err());
    let mut res_ok = resume().with_vision_teacher(mk_t(512)).unwrap();
    let sum_res = res_ok.run(None, None).unwrap();
    assert_eq!(sum_full.final_train_loss.total.to_bits(), sum_res.final_train_loss.total.to_bits());
    assert_named_bits_eq(
        &snapshot_tensor_bits(tr_full.model()),
        &snapshot_tensor_bits(res_ok.model()),
        "resume",
    );

    let mb = mixed_batch(&boxed_ds, 520);
    let zpw = set_fields!(VisionTeacherConfig::default(); enabled = true, override_ground_truth = false, pseudo_label_weight = 0.0);
    let m_mixed = new_model(mcfg.clone(), 523);
    let before = snapshot_tensor_bits(&m_mixed);
    let mut tr_m = OmniTrainer::new_world(
        m_mixed,
        boxed_ds,
        None,
        set_fields!(fast_joint_cfg(1, 2, 521, zpw.clone()); adaptive_task_balance = true),
        None,
    )
    .unwrap()
    .with_vision_teacher(arena_teacher(&classes, 522, zpw))
    .unwrap();
    let ml = tr_m.step_world_batch(&mb).unwrap();
    assert!(
        ml.is_finite()
            && ml.det > 0.0
            && max_param_diff_prefix(&before, &snapshot_tensor_bits(tr_m.model()), "detect_head.") > 1e-6
    );

    for bptt in [1usize, 2] {
        let sf_cfg = set_fields!(fast_joint_cfg(1, 2, 530 + bptt as u64, vt_cfg.clone()); bptt_steps = bptt, self_forcing_prob = 1.0, self_forcing_steps = 1, context_noise_std = 0.1);
        let sum_sf = student_trainer(&mcfg, 535, &raw_ds, sf_cfg, None)
            .unwrap()
            .with_vision_teacher(mk_t(512))
            .unwrap()
            .run(None, None)
            .unwrap();
        assert!(sum_sf.final_train_loss.is_finite() && sum_sf.teacher_pseudo_boxes_generated > 0);
    }

    if let Some(dev) = gpu()
        && folo_core::backend::computes_f16(dev)
    {
        let mut gpu_v2 = make_biased_v2_teacher(classes.len(), &[2.5, -5.0, 2.0, -5.0], 540);
        gpu_v2.to_device(dev).unwrap();
        gpu_v2.to_dtype(DType::F16).unwrap();
        let gt = FrozenVisionTeacher::new(gpu_v2, classes.clone(), &classes, vt_cfg.clone()).unwrap();
        let sum_g = student_trainer(
            &mcfg,
            542,
            &raw_ds,
            OmniTrainConfig { device: dev, amp: true, ..fast_joint_cfg(1, 2, 541, vt_cfg) },
            None,
        )
        .unwrap()
        .with_vision_teacher(gt)
        .unwrap()
        .run(None, None)
        .unwrap();
        assert!(sum_g.final_train_loss.is_finite() && sum_g.teacher_pseudo_boxes_generated > 0);
    }
}
