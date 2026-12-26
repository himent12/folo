//! Integration tests for frozen [`folo_vision::FoloV2Model`] vision-teacher pseudo-labeling and
//! distillation into [`folo_omni::OmniTrainer`].

use std::sync::Arc;

mod resume_and_mixed;

use crate::common::*;
use folo_api::OmniTrainMode;
use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad};
use folo_data::world::{FrameBox, SequenceBatch, WorldDataset};
use folo_nn::Module;
use folo_omni::{
    FrozenVisionTeacher, OmniModelConfig, OmniObjectiveConfig, OmniTrainConfig, OmniTrainer,
    VisionTeacherConfig,
};
use folo_test_support::TestDir;
use folo_vision::loss::LossConfig;
use folo_vision::model::v2::{FoloV2Config, FoloV2Model};
use folo_vision::nms::NmsConfig;

/// Build a compact deterministic `FoloV2Model` whose classification biases are explicitly configured
/// so selected classes fire reliably above `conf_threshold` with localized boxes on 32x32 RGB inputs.
pub(crate) fn make_biased_v2_teacher(num_classes: usize, cls_biases: &[f32], seed: u64) -> FoloV2Model {
    assert_eq!(cls_biases.len(), num_classes);
    let cfg = FoloV2Config::new("n", num_classes).unwrap().with_iou_head(true);
    let reg_max = cfg.reg_max;
    let model = FoloV2Model::with_rng(cfg, &mut Rng::seed(seed)).unwrap();
    {
        let _ng = no_grad();
        let cls_b = Tensor::from_slice(cls_biases, [num_classes]).unwrap();
        let iou_b = Tensor::from_vec(vec![3.0f32], [1]).unwrap();
        let mut box_b_vals = vec![-4.0f32; 4 * reg_max];
        for side in 0..4 {
            box_b_vals[side * reg_max] = 3.0;
            box_b_vals[side * reg_max + 1] = 3.0;
        }
        let box_b = Tensor::from_vec(box_b_vals, [4 * reg_max]).unwrap();
        for lv in &model.head.levels {
            if let Some(ref b) = lv.cls_branch.out.bias {
                b.copy_from(&cls_b).unwrap();
            }
            if let Some(ref b) = lv.box_branch.out.bias {
                b.copy_from(&box_b).unwrap();
            }
            if let Some(ref iou) = lv.box_branch.iou_out
                && let Some(ref b) = iou.bias
            {
                b.copy_from(&iou_b).unwrap();
            }
        }
    }
    model
}

pub(crate) fn arena_teacher(classes: &[String], seed: u64, cfg: VisionTeacherConfig) -> FrozenVisionTeacher {
    FrozenVisionTeacher::new(
        make_biased_v2_teacher(classes.len(), &[2.5, -5.0, 2.0, -5.0], seed),
        classes.to_vec(),
        classes,
        cfg,
    )
    .unwrap()
}

pub(crate) fn student_trainer(
    mcfg: &OmniModelConfig,
    seed: u64,
    ds: &Arc<dyn WorldDataset>,
    cfg: OmniTrainConfig,
    run_dir: Option<std::path::PathBuf>,
) -> folo_omni::Result<OmniTrainer> {
    OmniTrainer::new_world(new_model(mcfg.clone(), seed), ds.clone(), None, cfg, run_dir)
}

pub(crate) fn mixed_batch(ds: &Arc<dyn WorldDataset>, seed: u64) -> SequenceBatch {
    let mut batch = first_world_batch(ds.clone(), 2, true, false, false, seed);
    for slot in &mut batch.frame_boxes.as_mut().unwrap()[1] {
        slot.clear();
    }
    batch
}

pub(crate) fn fast_joint_cfg(
    epochs: u32,
    batch_size: usize,
    seed: u64,
    vt: VisionTeacherConfig,
) -> OmniTrainConfig {
    OmniTrainConfig {
        lr0: 2e-3,
        weight_decay: 1e-2,
        lr_min_ratio: 0.5,
        grad_clip: 5.0,
        amp: false,
        bptt_steps: 1,
        terminal_oversample: 4,
        loader_workers: 0,
        vision_teacher: vt,
        objective: OmniObjectiveConfig {
            t_zero_prob: 0.5,
            context_noise_prob: 0.0,
            cfg_drop_prob: 0.0,
            det_loss_weight: 0.5,
            iou_loss_weight: 0.25,
            obj_flow_weight: 2.0,
            future_feat_weight: 0.0,
            future_det_weight: 0.25,
            temporal_corrupt_prob: 0.0,
            temporal_det_weight: 0.25,
            shortcut_consistency_weight: 0.0,
            flow_straightness_weight: 0.0,
            perceptual_loss_weight: 0.0,
            loss_cfg: LossConfig::default(),
            ..OmniObjectiveConfig::default()
        },
        ..joint_cfg(epochs, batch_size, seed)
    }
}

#[test]
fn config_validation_serde_defaults_class_mismatch_and_remapping() {
    let def = VisionTeacherConfig::default();
    assert!(
        !def.enabled
            && def.conf_threshold == 0.35
            && def.nms_iou == 0.55
            && def.max_detections == 64
            && def.iou_alpha == 0.5
            && def.min_box_side_norm == 0.01
            && def.pseudo_label_weight == 0.5
            && !def.override_ground_truth
            && def.class_map.is_none()
    );
    def.validate().unwrap();
    assert_eq!(serde_json::from_str::<VisionTeacherConfig>("{}").unwrap(), def);
    assert_eq!(serde_json::from_str::<OmniTrainConfig>("{}").unwrap(), OmniTrainConfig::default());

    for bad in [
        VisionTeacherConfig { conf_threshold: 0.0, ..def.clone() },
        VisionTeacherConfig { conf_threshold: -0.1, ..def.clone() },
        VisionTeacherConfig { conf_threshold: 1.0, ..def.clone() },
        VisionTeacherConfig { conf_threshold: 1.2, ..def.clone() },
        VisionTeacherConfig { conf_threshold: f32::NAN, ..def.clone() },
        VisionTeacherConfig { conf_threshold: f32::INFINITY, ..def.clone() },
        VisionTeacherConfig { nms_iou: 0.0, ..def.clone() },
        VisionTeacherConfig { nms_iou: -0.1, ..def.clone() },
        VisionTeacherConfig { nms_iou: 1.01, ..def.clone() },
        VisionTeacherConfig { nms_iou: f32::NAN, ..def.clone() },
        VisionTeacherConfig { nms_iou: f32::INFINITY, ..def.clone() },
        VisionTeacherConfig { max_detections: 0, ..def.clone() },
        VisionTeacherConfig { iou_alpha: -0.01, ..def.clone() },
        VisionTeacherConfig { iou_alpha: 1.01, ..def.clone() },
        VisionTeacherConfig { iou_alpha: f32::NAN, ..def.clone() },
        VisionTeacherConfig { min_box_side_norm: -0.01, ..def.clone() },
        VisionTeacherConfig { min_box_side_norm: 1.0, ..def.clone() },
        VisionTeacherConfig { min_box_side_norm: 1.5, ..def.clone() },
        VisionTeacherConfig { min_box_side_norm: f32::NAN, ..def.clone() },
        VisionTeacherConfig { pseudo_label_weight: -0.01, ..def.clone() },
        VisionTeacherConfig { pseudo_label_weight: f32::NAN, ..def.clone() },
        VisionTeacherConfig { pseudo_label_weight: f32::INFINITY, ..def.clone() },
        VisionTeacherConfig { class_map: Some(Vec::new()), ..def.clone() },
        VisionTeacherConfig { class_map: Some(vec![None, None]), ..def.clone() },
    ] {
        assert!(bad.validate().is_err());
    }
    VisionTeacherConfig {
        nms_iou: 1.0,
        iou_alpha: 0.0,
        min_box_side_norm: 0.0,
        pseudo_label_weight: 0.0,
        ..def.clone()
    }
    .validate()
    .unwrap();
    VisionTeacherConfig { iou_alpha: 1.0, ..def.clone() }.validate().unwrap();

    let student_classes = vec!["actor".to_string(), "target".to_string()];
    let enabled = VisionTeacherConfig { enabled: true, ..def.clone() };
    for (nc, biases, seed, t_cls, cfg) in [
        (2, &[-4.0f32, 2.0][..], 11, vec!["target".into(), "actor".into()], enabled.clone()),
        (3, &[2.0, -4.0, -4.0], 12, vec!["a".into(), "b".into(), "c".into()], enabled.clone()),
        (
            3,
            &[2.0, -4.0, -4.0],
            13,
            vec!["bg".into(), "target".into(), "actor".into()],
            VisionTeacherConfig { class_map: Some(vec![None, Some(2), Some(0)]), ..enabled.clone() },
        ),
    ] {
        assert!(
            FrozenVisionTeacher::new(make_biased_v2_teacher(nc, biases, seed), t_cls, &student_classes, cfg)
                .is_err()
        );
    }

    let remap_cfg = VisionTeacherConfig {
        enabled: true,
        conf_threshold: 0.35,
        class_map: Some(vec![None, Some(1), Some(0)]),
        ..def
    };
    let frames = Tensor::rand_uniform([2, 3, 32, 32], -1.0, 1.0, &mut Rng::seed(15));
    let t_cls = vec!["ignore_me".into(), "target".into(), "actor".into()];

    let teacher_keep = FrozenVisionTeacher::new(
        make_biased_v2_teacher(3, &[-6.0, -6.0, 3.0], 14),
        t_cls.clone(),
        &student_classes,
        remap_cfg.clone(),
    )
    .unwrap();
    let remapped = teacher_keep.pseudo_label_batch(&frames, 2).unwrap();
    assert_eq!(remapped.len(), 2);
    assert!(remapped.iter().map(Vec::len).sum::<usize>() > 0);
    assert!(remapped.iter().flatten().all(|bx| bx.class_id == 0));

    let teacher_drop = FrozenVisionTeacher::new(
        make_biased_v2_teacher(3, &[3.0, -6.0, -6.0], 14),
        t_cls.clone(),
        &student_classes,
        remap_cfg,
    )
    .unwrap();
    assert_eq!(teacher_drop.pseudo_label_batch(&frames, 2).unwrap().iter().map(Vec::len).sum::<usize>(), 0);

    let starve_model = make_biased_v2_teacher(3, &[-6.0, -6.0, 2.5], 14);
    {
        let _ng = no_grad();
        find_param(&starve_model, "head.cls.p3.out.bias")
            .copy_from(&Tensor::from_slice(&[6.0f32, -6.0, -6.0], [3]).unwrap())
            .unwrap();
    }
    let teacher_starve = FrozenVisionTeacher::new(
        starve_model,
        t_cls,
        &student_classes,
        VisionTeacherConfig {
            enabled: true,
            conf_threshold: 0.35,
            max_detections: 1,
            class_map: Some(vec![None, Some(1), Some(0)]),
            ..VisionTeacherConfig::default()
        },
    )
    .unwrap();
    let kept_one = teacher_starve.pseudo_label_batch(&frames, 2).unwrap();
    assert!(kept_one.iter().all(|fb| fb.len() == 1 && fb[0].class_id == 0));

    let u8_frames = Tensor::from_vec(vec![128u8; 3 * 32 * 32], [1, 3, 32, 32]).unwrap();
    assert!(teacher_keep.pseudo_label_batch(&u8_frames, 2).is_err());
    let mut f16_cpu = make_biased_v2_teacher(2, &[2.0, -4.0], 19);
    f16_cpu.to_dtype(DType::F16).unwrap();
    assert!(
        FrozenVisionTeacher::new(f16_cpu, student_classes.clone(), &student_classes, enabled.clone())
            .is_err()
    );
    let mut stored_cls_v2 = make_biased_v2_teacher(2, &[2.0, -4.0], 20);
    stored_cls_v2.set_classes(vec!["target".into(), "actor".into()]).unwrap();
    assert!(FrozenVisionTeacher::new(stored_cls_v2, Vec::new(), &student_classes, enabled).is_err());
}

#[test]
fn pseudo_label_batch_determinism_normalization_filtering_and_frozen_weights() {
    let classes = vec!["actor".to_string(), "target".to_string()];
    let raw_v2 = make_biased_v2_teacher(2, &[2.5, -5.0], 21);
    let ref_v2 = make_biased_v2_teacher(2, &[2.5, -5.0], 21);
    ref_v2.eval();

    let cfg = VisionTeacherConfig {
        enabled: true,
        conf_threshold: 0.35,
        nms_iou: 0.55,
        max_detections: 16,
        iou_alpha: 0.5,
        min_box_side_norm: 0.01,
        ..VisionTeacherConfig::default()
    };
    let retained_w = raw_v2.backbone.stem.conv.conv.weight.clone();
    let teacher = FrozenVisionTeacher::new(raw_v2, classes.clone(), &classes, cfg.clone()).unwrap();
    assert!(!teacher.is_training() && !teacher.any_requires_grad());
    let fp_before = teacher.fingerprint().unwrap();
    {
        let _ng = no_grad();
        retained_w.copy_from(&Tensor::zeros(retained_w.shape().clone())).unwrap();
    }
    assert_eq!(teacher.fingerprint().unwrap(), fp_before);

    let frames_neg1 = Tensor::rand_uniform([2, 3, 32, 32], -1.0, 1.0, &mut Rng::seed(22));
    frames_neg1.set_requires_grad(true);
    let out_a = teacher.pseudo_label_batch(&frames_neg1, 2).unwrap();
    assert_eq!(out_a, teacher.pseudo_label_batch(&frames_neg1, 2).unwrap());
    assert!(out_a.iter().map(Vec::len).sum::<usize>() > 0);

    let ref_boxes: Vec<Vec<FrameBox>> = {
        let _ng = no_grad();
        let rgb01 =
            frames_neg1.detach().add_scalar(1.0).unwrap().mul_scalar(0.5).unwrap().clamp(0.0, 1.0).unwrap();
        let nms = NmsConfig {
            conf: cfg.conf_threshold,
            iou: cfg.nms_iou,
            max_det: cfg.max_detections,
            ..NmsConfig::default()
        };
        ref_v2
            .forward(&rgb01)
            .unwrap()
            .detections(&nms, cfg.iou_alpha)
            .unwrap()
            .into_iter()
            .map(|img_dets| {
                let mut scored: Vec<(f32, FrameBox)> = img_dets
                    .into_iter()
                    .filter_map(|d| {
                        let (x1, y1, x2, y2) = (
                            d.bbox.x1.clamp(0.0, 32.0),
                            d.bbox.y1.clamp(0.0, 32.0),
                            d.bbox.x2.clamp(0.0, 32.0),
                            d.bbox.y2.clamp(0.0, 32.0),
                        );
                        let (w, h) = (((x2 - x1) / 32.0).clamp(0.0, 1.0), ((y2 - y1) / 32.0).clamp(0.0, 1.0));
                        (x2 > x1 && y2 > y1 && w >= cfg.min_box_side_norm && h >= cfg.min_box_side_norm)
                            .then_some((
                                d.score,
                                mk_box(
                                    d.class,
                                    (((x1 + x2) * 0.5) / 32.0).clamp(0.0, 1.0),
                                    (((y1 + y2) * 0.5) / 32.0).clamp(0.0, 1.0),
                                    w,
                                    h,
                                ),
                            ))
                    })
                    .collect();
                scored.sort_by(|(sa, a), (sb, b)| {
                    sb.total_cmp(sa)
                        .then_with(|| a.class_id.cmp(&b.class_id))
                        .then_with(|| a.cx.total_cmp(&b.cx))
                        .then_with(|| a.cy.total_cmp(&b.cy))
                        .then_with(|| a.w.total_cmp(&b.w))
                        .then_with(|| a.h.total_cmp(&b.h))
                });
                scored.into_iter().map(|(_, fb)| fb).collect()
            })
            .collect()
    };
    assert_eq!(out_a, ref_boxes);

    let strict_teacher = FrozenVisionTeacher::new(
        make_biased_v2_teacher(2, &[2.5, -5.0], 21),
        classes.clone(),
        &classes,
        VisionTeacherConfig { min_box_side_norm: 0.90, ..cfg },
    )
    .unwrap();
    assert!(
        strict_teacher.pseudo_label_batch(&frames_neg1, 2).unwrap().iter().map(Vec::len).sum::<usize>()
            < out_a.iter().map(Vec::len).sum::<usize>()
    );
    assert_eq!(fp_before, teacher.fingerprint().unwrap());
}

#[test]
fn end_to_end_box_free_world_training_with_vision_teacher() {
    let ds_dir = TestDir::new("omni-teacher-boxfree-ds");
    let raw_ds = make_arena_world_ds(&ds_dir, 2, 4, false, 301);
    assert!(raw_ds.load_boxes().unwrap().is_none());

    let classes = arena_classes();
    let mcfg = tiny_arena_model_cfg(2, 0)
        .with_reward_done(false)
        .with_object_prior(true)
        .with_predictive_fusion(true)
        .with_iou_head(true);

    assert!(
        student_trainer(&mcfg, 303, &raw_ds, fast_joint_cfg(1, 2, 302, VisionTeacherConfig::default()), None)
            .is_err()
    );

    {
        let latent_cfg = OmniTrainConfig {
            mode: OmniTrainMode::WorldSelfSupervised,
            epochs: 1,
            batch_size: 2,
            use_ema: false,
            val_every: 0,
            seed: 305,
            device: Device::Cpu,
            ..OmniTrainConfig::default()
        };
        let latent_tr = OmniTrainer::new_latent(
            new_model(tiny_latent_arena_cfg().with_reward_done(false), 306),
            tiny_d4_vae(304),
            raw_ds.clone(),
            None,
            latent_cfg,
            None,
        )
        .unwrap();
        assert!(
            latent_tr
                .with_vision_teacher(arena_teacher(
                    &classes,
                    307,
                    VisionTeacherConfig { enabled: true, ..Default::default() }
                ))
                .is_err()
        );
    }

    let vt_cfg = VisionTeacherConfig {
        enabled: true,
        conf_threshold: 0.35,
        nms_iou: 0.55,
        max_detections: 16,
        pseudo_label_weight: 0.5,
        ..VisionTeacherConfig::default()
    };
    assert!(
        student_trainer(&mcfg, 308, &raw_ds, fast_joint_cfg(1, 2, 309, vt_cfg.clone()), None)
            .unwrap()
            .run(None, None)
            .is_err()
    );

    let run_once = || {
        let model = new_model(mcfg.clone(), 310);
        let before_student = snapshot_tensor_bits(&model);
        let teacher = arena_teacher(&classes, 311, vt_cfg.clone());
        let before_teacher = teacher.fingerprint().unwrap();
        let mut trainer = OmniTrainer::new_world(
            model,
            raw_ds.clone(),
            None,
            fast_joint_cfg(2, 2, 312, vt_cfg.clone()),
            None,
        )
        .unwrap()
        .with_vision_teacher(teacher)
        .unwrap();
        let summary = trainer.run(None, None).unwrap();
        assert_eq!(before_teacher, trainer.vision_teacher().unwrap().fingerprint().unwrap());
        (
            before_student,
            snapshot_tensor_bits(trainer.model()),
            summary,
            trainer.teacher_pseudo_boxes_generated(),
        )
    };
    let ((before_a, after_a, sum_a, count_a), (_, after_b, sum_b, count_b)) = (run_once(), run_once());
    assert!(
        sum_a.steps_completed > 0
            && !sum_a.stopped
            && sum_a.final_train_loss.is_finite()
            && sum_a.final_train_loss.det > 0.0
    );
    assert!(count_a > 0 && sum_a.teacher_pseudo_boxes_generated == count_a);
    for prefix in ["detect_head.", "encoder.", "neck."] {
        assert!(max_param_diff_prefix(&before_a, &after_a, prefix) > 1e-6);
    }
    assert_eq!(
        (count_a, sum_a.final_train_loss.total.to_bits(), sum_a.final_train_loss.det.to_bits()),
        (count_b, sum_b.final_train_loss.total.to_bits(), sum_b.final_train_loss.det.to_bits())
    );
    assert_named_bits_eq(&after_a, &after_b, "deterministic parity");

    let bptt_teacher = arena_teacher(&classes, 314, vt_cfg.clone());
    let bptt_fp = bptt_teacher.fingerprint().unwrap();
    let mut bptt_tr = student_trainer(
        &mcfg,
        315,
        &raw_ds,
        OmniTrainConfig { bptt_steps: 2, ..fast_joint_cfg(1, 2, 313, vt_cfg) },
        None,
    )
    .unwrap()
    .with_vision_teacher(bptt_teacher)
    .unwrap();
    let bptt_sum = bptt_tr.run(None, None).unwrap();
    assert!(bptt_sum.final_train_loss.is_finite() && bptt_sum.teacher_pseudo_boxes_generated > 0);
    assert_eq!(bptt_fp, bptt_tr.vision_teacher().unwrap().fingerprint().unwrap());
}

#[test]
fn override_ground_truth_false_preserves_gt_and_disabled_is_bit_identical() {
    let ds_dir = TestDir::new("omni-teacher-gt-ds");
    let boxed_ds = make_arena_world_ds(&ds_dir, 2, 4, true, 401);
    let classes = arena_classes();
    let mcfg = tiny_arena_model_cfg(2, 0)
        .with_reward_done(false)
        .with_object_prior(true)
        .with_predictive_fusion(false)
        .with_iou_head(false);

    let trainer = |cfg| student_trainer(&mcfg, 402, &boxed_ds, fast_joint_cfg(1, 2, 403, cfg), None).unwrap();
    let with_teacher = |cfg: VisionTeacherConfig| {
        trainer(cfg.clone()).with_vision_teacher(arena_teacher(&classes, 404, cfg)).unwrap()
    };
    let mut tr_base = trainer(VisionTeacherConfig::default());
    let sum_base = tr_base.run(None, None).unwrap();
    let snap_base = snapshot_tensor_bits(tr_base.model());

    for (label, mut tr) in [
        (
            "disabled teacher parity",
            trainer(VisionTeacherConfig::default())
                .with_vision_teacher(arena_teacher(
                    &classes,
                    404,
                    VisionTeacherConfig { enabled: false, ..Default::default() },
                ))
                .unwrap(),
        ),
        (
            "override_ground_truth=false",
            with_teacher(VisionTeacherConfig {
                enabled: true,
                override_ground_truth: false,
                pseudo_label_weight: 0.25,
                ..Default::default()
            }),
        ),
    ] {
        let sum = tr.run(None, None).unwrap();
        assert_eq!(tr.teacher_pseudo_boxes_generated(), 0);
        assert_eq!(sum_base.final_train_loss.total.to_bits(), sum.final_train_loss.total.to_bits());
        assert_named_bits_eq(&snap_base, &snapshot_tensor_bits(tr.model()), label);
    }

    let partial_batch = mixed_batch(&boxed_ds, 405);
    assert!(partial_batch.frame_boxes.as_ref().unwrap()[0].iter().any(|f| !f.is_empty()));
    let mut tr_partial = with_teacher(VisionTeacherConfig {
        enabled: true,
        override_ground_truth: false,
        pseudo_label_weight: 0.25,
        ..Default::default()
    });
    assert!(tr_partial.step_world_batch(&partial_batch).unwrap().is_finite());
    assert!(tr_partial.teacher_pseudo_boxes_generated() > 0);

    let mut tr_override = with_teacher(VisionTeacherConfig {
        enabled: true,
        override_ground_truth: true,
        pseudo_label_weight: 0.25,
        ..Default::default()
    });
    let sum_override = tr_override.run(None, None).unwrap();
    assert!(sum_override.final_train_loss.is_finite() && sum_override.teacher_pseudo_boxes_generated > 0);
    assert_ne!(sum_base.final_train_loss.total.to_bits(), sum_override.final_train_loss.total.to_bits());
    assert_eq!(tr_override.vision_teacher().unwrap().dtype(), DType::F32);
}
