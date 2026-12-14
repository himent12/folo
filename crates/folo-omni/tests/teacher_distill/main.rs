//! Integration tests for frozen [`folo_vision::FoloV2Model`] vision-teacher pseudo-labeling and
//! distillation into [`folo_omni::OmniTrainer`].

#[path = "../common/mod.rs"]
pub mod common;

mod resume_and_mixed;

use folo_api::OmniTrainMode;
use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad};
use folo_data::world::{FrameBox, FrameNormalize, SequenceLoader, SequenceLoaderConfig};
use folo_nn::Module;
use folo_omni::{
    FoloOmniModel, FrozenVisionTeacher, OmniModelConfig, OmniObjectiveConfig, OmniScale, OmniTrainConfig,
    OmniTrainer, VisionTeacherConfig,
};
use folo_test_support::TestDir;
use folo_vision::loss::LossConfig;
use folo_vision::model::v2::{FoloV2Config, FoloV2Model};
use folo_vision::nms::NmsConfig;
use folo_world::{WorldActionConfig, WorldVae, WorldVaeConfig};

use common::{arena_classes, make_arena_world_ds, tiny_arena_model_cfg, to_cpu_f32};

pub(crate) fn snapshot_named_bits(m: &dyn Module) -> Vec<(String, Vec<u32>)> {
    let _ng = no_grad();
    m.named_tensors()
        .into_iter()
        .map(|nt| (nt.name, to_cpu_f32(&nt.tensor).into_iter().map(f32::to_bits).collect()))
        .collect()
}

pub(crate) fn assert_named_bits_eq(a: &[(String, Vec<u32>)], b: &[(String, Vec<u32>)], label: &str) {
    assert_eq!(a.len(), b.len(), "{label}: tensor count mismatch");
    for ((na, va), (nb, vb)) in a.iter().zip(b) {
        assert_eq!(na, nb, "{label}: tensor name mismatch");
        assert_eq!(va, vb, "{label}: tensor `{na}` is not bit-identical");
    }
}

pub(crate) fn max_param_diff_prefix(
    before: &[(String, Vec<u32>)],
    after: &[(String, Vec<u32>)],
    prefix: &str,
) -> f32 {
    let mut max_d = 0.0f32;
    let mut matched = 0usize;
    for ((na, va), (nb, vb)) in before.iter().zip(after) {
        assert_eq!(na, nb);
        if na.starts_with(prefix) {
            matched += 1;
            for (&ba, &bb) in va.iter().zip(vb) {
                let d = (f32::from_bits(ba) - f32::from_bits(bb)).abs();
                if d > max_d {
                    max_d = d;
                }
            }
        }
    }
    assert!(matched > 0, "expected at least one tensor with prefix `{prefix}`");
    max_d
}

/// Build a compact deterministic `FoloV2Model` whose classification biases are explicitly configured
/// so selected classes fire reliably above `conf_threshold` with localized boxes on 32×32 RGB inputs.
pub(crate) fn make_biased_v2_teacher(num_classes: usize, cls_biases: &[f32], seed: u64) -> FoloV2Model {
    assert_eq!(cls_biases.len(), num_classes);
    let cfg = FoloV2Config::new("n", num_classes).unwrap().with_iou_head(true);
    let reg_max = cfg.reg_max;
    let model = FoloV2Model::with_rng(cfg, &mut Rng::seed(seed)).unwrap();
    {
        let _ng = no_grad();
        let cls_b = Tensor::from_slice(cls_biases, [num_classes]).unwrap();
        let iou_b = Tensor::from_vec(vec![3.0f32], [1]).unwrap();
        // Bias DFL box bins toward ~0.5–1.0 stride so predicted boxes are localized (~25–50% of 32×32)
        // instead of saturating to full-image [0, 32] x [0, 32].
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

pub(crate) fn fast_joint_cfg(
    epochs: u32,
    batch_size: usize,
    seed: u64,
    vt: VisionTeacherConfig,
) -> OmniTrainConfig {
    OmniTrainConfig {
        mode: OmniTrainMode::Joint,
        epochs,
        batch_size,
        lr0: 2e-3,
        warmup_epochs: 0.0,
        lr_min_ratio: 0.5,
        grad_clip: 5.0,
        use_ema: false,
        amp: false,
        bptt_steps: 1,
        self_forcing_prob: 0.0,
        val_every: 0,
        loader_workers: 0,
        seed,
        device: Device::Cpu,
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
        ..OmniTrainConfig::default()
    }
}

#[test]
fn config_validation_serde_defaults_class_mismatch_and_remapping() {
    let def = VisionTeacherConfig::default();
    assert!(!def.enabled);
    assert_eq!(def.conf_threshold, 0.35);
    assert_eq!(def.nms_iou, 0.55);
    assert_eq!(def.max_detections, 64);
    assert_eq!(def.iou_alpha, 0.5);
    assert_eq!(def.min_box_side_norm, 0.01);
    assert_eq!(def.pseudo_label_weight, 0.5);
    assert!(!def.override_ground_truth);
    assert!(def.class_map.is_none());
    def.validate().unwrap();

    // Backward-compatible serde defaults for both `VisionTeacherConfig` and `OmniTrainConfig`.
    assert_eq!(serde_json::from_str::<VisionTeacherConfig>("{}").unwrap(), def);
    assert_eq!(serde_json::from_str::<OmniTrainConfig>("{}").unwrap(), OmniTrainConfig::default());

    // Invalid numeric ranges are rejected.
    for bad in [0.0, -0.1, 1.0, 1.2, f32::NAN, f32::INFINITY] {
        assert!(VisionTeacherConfig { conf_threshold: bad, ..def.clone() }.validate().is_err());
    }
    for bad in [0.0, -0.1, 1.01, f32::NAN, f32::INFINITY] {
        assert!(VisionTeacherConfig { nms_iou: bad, ..def.clone() }.validate().is_err());
    }
    assert!(VisionTeacherConfig { max_detections: 0, ..def.clone() }.validate().is_err());
    for bad in [-0.01, 1.01, f32::NAN] {
        assert!(VisionTeacherConfig { iou_alpha: bad, ..def.clone() }.validate().is_err());
    }
    for bad in [-0.01, 1.0, 1.5, f32::NAN] {
        assert!(VisionTeacherConfig { min_box_side_norm: bad, ..def.clone() }.validate().is_err());
    }
    for bad in [-0.01, f32::NAN, f32::INFINITY] {
        assert!(VisionTeacherConfig { pseudo_label_weight: bad, ..def.clone() }.validate().is_err());
    }
    assert!(VisionTeacherConfig { class_map: Some(Vec::new()), ..def.clone() }.validate().is_err());
    assert!(VisionTeacherConfig { class_map: Some(vec![None, None]), ..def.clone() }.validate().is_err());

    // Boundary values that must pass validation.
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

    // Class-name mismatch rejection when `class_map == None`.
    let student_classes = vec!["actor".to_string(), "target".to_string()];
    let bad_order = vec!["target".to_string(), "actor".to_string()];
    assert!(
        FrozenVisionTeacher::new(
            make_biased_v2_teacher(2, &[2.0, -4.0], 11),
            bad_order,
            &student_classes,
            VisionTeacherConfig { enabled: true, ..def.clone() },
        )
        .is_err()
    );
    // Teacher class count mismatch rejection when `class_map == None`.
    assert!(
        FrozenVisionTeacher::new(
            make_biased_v2_teacher(3, &[2.0, -4.0, -4.0], 12),
            vec!["a".into(), "b".into(), "c".into()],
            &student_classes,
            VisionTeacherConfig { enabled: true, ..def.clone() },
        )
        .is_err()
    );
    // Out-of-range student ID in `class_map` is rejected.
    assert!(
        FrozenVisionTeacher::new(
            make_biased_v2_teacher(3, &[2.0, -4.0, -4.0], 13),
            vec!["bg".into(), "target".into(), "actor".into()],
            &student_classes,
            VisionTeacherConfig {
                enabled: true,
                class_map: Some(vec![None, Some(2), Some(0)]),
                ..def.clone()
            },
        )
        .is_err()
    );

    // Explicit `class_map` remapping: teacher class 0 dropped (`None`), class 1 -> student 1,
    // class 2 -> student 0.
    let remap_cfg = VisionTeacherConfig {
        enabled: true,
        conf_threshold: 0.35,
        class_map: Some(vec![None, Some(1), Some(0)]),
        ..def
    };
    let mut rng = Rng::seed(15);
    let frames = Tensor::rand_uniform([2, 3, 32, 32], -1.0, 1.0, &mut rng);

    // Teacher firing class 2 -> remapped to student class 0.
    let teacher_keep = FrozenVisionTeacher::new(
        make_biased_v2_teacher(3, &[-6.0, -6.0, 3.0], 14),
        vec!["ignore_me".into(), "target".into(), "actor".into()],
        &student_classes,
        remap_cfg.clone(),
    )
    .unwrap();
    let remapped = teacher_keep.pseudo_label_batch(&frames, 2).unwrap();
    assert_eq!(remapped.len(), 2);
    let total_boxes: usize = remapped.iter().map(Vec::len).sum();
    assert!(total_boxes > 0, "expected remapped teacher class 2 -> student 0 boxes");
    for frame_boxes in &remapped {
        for bx in frame_boxes {
            assert_eq!(bx.class_id, 0, "teacher class 2 must remap to student 0");
        }
    }

    // Teacher firing only ignored class 0 -> dropped cleanly (0 boxes).
    let teacher_drop = FrozenVisionTeacher::new(
        make_biased_v2_teacher(3, &[3.0, -6.0, -6.0], 14),
        vec!["ignore_me".into(), "target".into(), "actor".into()],
        &student_classes,
        remap_cfg,
    )
    .unwrap();
    let dropped = teacher_drop.pseudo_label_batch(&frames, 2).unwrap();
    assert_eq!(
        dropped.iter().map(Vec::len).sum::<usize>(),
        0,
        "teacher class 0 mapped to None must be dropped"
    );

    // High-scoring ignored class 0 on P3 must NOT starve kept class 2 on P4/P5 when max_detections == 1.
    let starve_model = make_biased_v2_teacher(3, &[-6.0, -6.0, 2.5], 14);
    {
        let _ng = no_grad();
        let (_, p3_bias) =
            starve_model.named_parameters().into_iter().find(|(n, _)| n == "head.cls.p3.out.bias").unwrap();
        p3_bias.copy_from(&Tensor::from_slice(&[6.0f32, -6.0, -6.0], [3]).unwrap()).unwrap();
    }
    let teacher_starve = FrozenVisionTeacher::new(
        starve_model,
        vec!["ignore_me".into(), "target".into(), "actor".into()],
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
    assert!(
        kept_one.iter().all(|fb| fb.len() == 1 && fb[0].class_id == 0),
        "ignored class must not consume max_detections=1 before remapping: got {kept_one:?}"
    );

    // Non-float (U8) frame tensor rejected; CPU F16 teacher weights rejected; stored detector classes honored.
    let u8_frames = Tensor::from_vec(vec![128u8; 3 * 32 * 32], [1, 3, 32, 32]).unwrap();
    assert!(teacher_keep.pseudo_label_batch(&u8_frames, 2).is_err());
    let mut f16_cpu = make_biased_v2_teacher(2, &[2.0, -4.0], 19);
    f16_cpu.to_dtype(DType::F16).unwrap();
    assert!(
        FrozenVisionTeacher::new(
            f16_cpu,
            student_classes.clone(),
            &student_classes,
            VisionTeacherConfig { enabled: true, ..VisionTeacherConfig::default() },
        )
        .is_err()
    );
    let mut stored_cls_v2 = make_biased_v2_teacher(2, &[2.0, -4.0], 20);
    stored_cls_v2.set_classes(vec!["target".into(), "actor".into()]).unwrap();
    assert!(
        FrozenVisionTeacher::new(
            stored_cls_v2,
            Vec::new(),
            &student_classes,
            VisionTeacherConfig { enabled: true, ..VisionTeacherConfig::default() },
        )
        .is_err(),
        "stored detector class order mismatch must be rejected even when teacher_classes arg is empty"
    );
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
    // Mutating a parameter handle retained before construction must NOT affect the isolated teacher.
    let retained_w = raw_v2.backbone.stem.conv.conv.weight.clone();
    let teacher = FrozenVisionTeacher::new(raw_v2, classes.clone(), &classes, cfg.clone()).unwrap();
    assert!(!teacher.is_training());
    assert!(!teacher.any_requires_grad());
    let teacher_fp_before = teacher.fingerprint().unwrap();
    {
        let _ng = no_grad();
        retained_w.copy_from(&Tensor::zeros(retained_w.shape().clone())).unwrap();
    }
    assert_eq!(teacher.fingerprint().unwrap(), teacher_fp_before, "teacher must own isolated storage");

    // Build [-1, 1] frames (even with requires_grad=true to verify no_grad isolation).
    let mut rng = Rng::seed(22);
    let frames_neg1 = Tensor::rand_uniform([2, 3, 32, 32], -1.0, 1.0, &mut rng);
    frames_neg1.set_requires_grad(true);

    let out_a = teacher.pseudo_label_batch(&frames_neg1, 2).unwrap();
    let out_b = teacher.pseudo_label_batch(&frames_neg1, 2).unwrap();
    assert_eq!(out_a, out_b, "pseudo_label_batch must be bit-for-bit deterministic");
    assert!(out_a.iter().map(Vec::len).sum::<usize>() > 0, "expected teacher pseudo-boxes");

    // Verify exact [-1, 1] -> [0, 1] normalization and pixel -> normalized FrameBox math
    // against direct reference `FoloV2Model::forward`.
    let ref_boxes: Vec<Vec<FrameBox>> = {
        let _ng = no_grad();
        let rgb01 =
            frames_neg1.detach().add_scalar(1.0).unwrap().mul_scalar(0.5).unwrap().clamp(0.0, 1.0).unwrap();
        let head = ref_v2.forward(&rgb01).unwrap();
        let nms = NmsConfig {
            conf: cfg.conf_threshold,
            iou: cfg.nms_iou,
            max_det: cfg.max_detections,
            ..NmsConfig::default()
        };
        let dets = head.detections(&nms, cfg.iou_alpha).unwrap();
        dets.into_iter()
            .map(|img_dets| {
                let mut scored: Vec<(f32, FrameBox)> = img_dets
                    .into_iter()
                    .filter_map(|d| {
                        let x1 = d.bbox.x1.clamp(0.0, 32.0);
                        let y1 = d.bbox.y1.clamp(0.0, 32.0);
                        let x2 = d.bbox.x2.clamp(0.0, 32.0);
                        let y2 = d.bbox.y2.clamp(0.0, 32.0);
                        if !(x2 > x1 && y2 > y1) {
                            return None;
                        }
                        let w = ((x2 - x1) / 32.0).clamp(0.0, 1.0);
                        let h = ((y2 - y1) / 32.0).clamp(0.0, 1.0);
                        if w < cfg.min_box_side_norm || h < cfg.min_box_side_norm {
                            return None;
                        }
                        Some((
                            d.score,
                            FrameBox {
                                class_id: d.class,
                                cx: (((x1 + x2) * 0.5) / 32.0).clamp(0.0, 1.0),
                                cy: (((y1 + y2) * 0.5) / 32.0).clamp(0.0, 1.0),
                                w,
                                h,
                            },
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
    assert_eq!(out_a, ref_boxes, "pseudo_label_batch must match exact [0,1] + pixel->norm reference");

    // Verify `min_box_side_norm` filters out boxes narrower/shorter than threshold.
    let strict_teacher = FrozenVisionTeacher::new(
        make_biased_v2_teacher(2, &[2.5, -5.0], 21),
        classes.clone(),
        &classes,
        VisionTeacherConfig { min_box_side_norm: 0.90, ..cfg },
    )
    .unwrap();
    let strict_out = strict_teacher.pseudo_label_batch(&frames_neg1, 2).unwrap();
    assert!(
        strict_out.iter().map(Vec::len).sum::<usize>() < out_a.iter().map(Vec::len).sum::<usize>(),
        "strict min_box_side_norm must drop smaller detections"
    );

    // Teacher weights and BN buffers remain bit-identical after inference.
    assert_eq!(
        teacher_fp_before,
        teacher.fingerprint().unwrap(),
        "frozen teacher fingerprint must stay identical after pseudo_label_batch"
    );
}

#[test]
fn end_to_end_box_free_world_training_with_vision_teacher() {
    let ds_dir = TestDir::new("omni-teacher-boxfree-ds");
    let raw_ds = make_arena_world_ds(&ds_dir, 2, 4, false, 301);
    assert!(raw_ds.load_boxes().unwrap().is_none(), "dataset must have ZERO manual box labels");

    let classes = arena_classes();
    let mcfg = tiny_arena_model_cfg(2, 0)
        .with_reward_done(false)
        .with_object_prior(true)
        .with_predictive_fusion(true)
        .with_iou_head(true);

    // 1. Legacy Joint mode without vision_teacher rejects box-free dataset.
    let legacy_cfg = fast_joint_cfg(1, 2, 302, VisionTeacherConfig::default());
    assert!(
        OmniTrainer::new_world(
            FoloOmniModel::new(mcfg.clone(), &mut Rng::seed(303)).unwrap(),
            raw_ds.clone(),
            None,
            legacy_cfg,
            None,
        )
        .is_err()
    );

    // 2. Latent trainer cleanly rejects `with_vision_teacher` (no RGB pixel frames available).
    {
        let vae = WorldVae::new(
            WorldVaeConfig::new(4, 4).with_base_channels(8).with_groups(4),
            &mut Rng::seed(304),
        )
        .unwrap();
        let latent_mcfg = OmniModelConfig::new(
            OmniScale::TinyTest,
            [128, 128],
            classes.len(),
            2,
            WorldActionConfig::Discrete { num_actions: 9 },
        )
        .with_class_names(classes.clone())
        .with_latent(4, 4)
        .with_reward_done(false);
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
            FoloOmniModel::new(latent_mcfg, &mut Rng::seed(306)).unwrap(),
            vae,
            raw_ds.clone(),
            None,
            latent_cfg,
            None,
        )
        .unwrap();
        let vt = FrozenVisionTeacher::new(
            make_biased_v2_teacher(classes.len(), &[2.5, -5.0, 2.0, -5.0], 307),
            classes.clone(),
            &classes,
            VisionTeacherConfig { enabled: true, ..VisionTeacherConfig::default() },
        )
        .unwrap();
        assert!(latent_tr.with_vision_teacher(vt).is_err());
    }

    // 3. Enabled vision_teacher in Joint mode succeeds in `new_world`, requires attaching teacher before `run`.
    let vt_cfg = VisionTeacherConfig {
        enabled: true,
        conf_threshold: 0.35,
        nms_iou: 0.55,
        max_detections: 16,
        pseudo_label_weight: 0.5,
        ..VisionTeacherConfig::default()
    };
    let mut unattached = OmniTrainer::new_world(
        FoloOmniModel::new(mcfg.clone(), &mut Rng::seed(308)).unwrap(),
        raw_ds.clone(),
        None,
        fast_joint_cfg(1, 2, 309, vt_cfg.clone()),
        None,
    )
    .unwrap();
    assert!(unattached.run(None, None).is_err(), "running without attaching teacher must error");

    // 4. Two identical runs on the box-free dataset must be bit-for-bit identical, update both
    // `detect_head` and `encoder`/`neck`, emit finite losses, and leave teacher weights bit-identical.
    let run_once = || {
        let model = FoloOmniModel::new(mcfg.clone(), &mut Rng::seed(310)).unwrap();
        let before_student = snapshot_named_bits(&model);
        let teacher = FrozenVisionTeacher::new(
            make_biased_v2_teacher(classes.len(), &[2.5, -5.0, 2.0, -5.0], 311),
            classes.clone(),
            &classes,
            vt_cfg.clone(),
        )
        .unwrap();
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
        let after_student = snapshot_named_bits(trainer.model());
        assert_eq!(
            before_teacher,
            trainer.vision_teacher().unwrap().fingerprint().unwrap(),
            "frozen teacher fingerprint must stay identical after optimizer steps"
        );
        (before_student, after_student, summary, trainer.teacher_pseudo_boxes_generated())
    };

    let (before_a, after_a, sum_a, count_a) = run_once();
    let (_before_b, after_b, sum_b, count_b) = run_once();

    assert!(sum_a.steps_completed > 0 && !sum_a.stopped);
    assert!(sum_a.final_train_loss.is_finite());
    assert!(sum_a.final_train_loss.det > 0.0, "expected active detection loss from pseudo-boxes");
    assert!(count_a > 0 && sum_a.teacher_pseudo_boxes_generated == count_a);

    // Non-zero gradient updates in both `detect_head` and perception (`encoder.` + `neck.`).
    assert!(
        max_param_diff_prefix(&before_a, &after_a, "detect_head.") > 1e-6,
        "expected non-zero updates in detect_head from teacher pseudo-labels"
    );
    assert!(
        max_param_diff_prefix(&before_a, &after_a, "encoder.") > 1e-6,
        "expected non-zero updates in perception encoder"
    );
    assert!(
        max_param_diff_prefix(&before_a, &after_a, "neck.") > 1e-6,
        "expected non-zero updates in perception neck"
    );

    // Exact deterministic parity across two runs with the same seed.
    assert_eq!(count_a, count_b);
    assert_eq!(sum_a.final_train_loss.total.to_bits(), sum_b.final_train_loss.total.to_bits());
    assert_eq!(sum_a.final_train_loss.det.to_bits(), sum_b.final_train_loss.det.to_bits());
    assert_named_bits_eq(&after_a, &after_b, "deterministic parity across two teacher-distilled runs");

    // 5. Truncated BPTT (`bptt_steps = 2`) with frozen teacher on box-free video also works cleanly.
    let bptt_cfg = OmniTrainConfig { bptt_steps: 2, ..fast_joint_cfg(1, 2, 313, vt_cfg.clone()) };
    let bptt_teacher = FrozenVisionTeacher::new(
        make_biased_v2_teacher(classes.len(), &[2.5, -5.0, 2.0, -5.0], 314),
        classes.clone(),
        &classes,
        vt_cfg,
    )
    .unwrap();
    let bptt_teacher_before = bptt_teacher.fingerprint().unwrap();
    let mut bptt_tr = OmniTrainer::new_world(
        FoloOmniModel::new(mcfg, &mut Rng::seed(315)).unwrap(),
        raw_ds,
        None,
        bptt_cfg,
        None,
    )
    .unwrap()
    .with_vision_teacher(bptt_teacher)
    .unwrap();
    let bptt_sum = bptt_tr.run(None, None).unwrap();
    assert!(bptt_sum.final_train_loss.is_finite() && bptt_sum.teacher_pseudo_boxes_generated > 0);
    assert_eq!(
        bptt_teacher_before,
        bptt_tr.vision_teacher().unwrap().fingerprint().unwrap(),
        "frozen teacher fingerprint must stay identical after BPTT steps"
    );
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

    // Run A: Baseline with NO vision teacher attached.
    let mut tr_base = OmniTrainer::new_world(
        FoloOmniModel::new(mcfg.clone(), &mut Rng::seed(402)).unwrap(),
        boxed_ds.clone(),
        None,
        fast_joint_cfg(1, 2, 403, VisionTeacherConfig::default()),
        None,
    )
    .unwrap();
    let sum_base = tr_base.run(None, None).unwrap();
    let snap_base = snapshot_named_bits(tr_base.model());

    // Run B: Teacher attached with `enabled = false` -> 100% bit-identical to baseline.
    let disabled_teacher = FrozenVisionTeacher::new(
        make_biased_v2_teacher(classes.len(), &[2.5, -5.0, 2.0, -5.0], 404),
        classes.clone(),
        &classes,
        VisionTeacherConfig { enabled: false, ..VisionTeacherConfig::default() },
    )
    .unwrap();
    let mut tr_disabled = OmniTrainer::new_world(
        FoloOmniModel::new(mcfg.clone(), &mut Rng::seed(402)).unwrap(),
        boxed_ds.clone(),
        None,
        fast_joint_cfg(1, 2, 403, VisionTeacherConfig::default()),
        None,
    )
    .unwrap()
    .with_vision_teacher(disabled_teacher)
    .unwrap();
    let sum_disabled = tr_disabled.run(None, None).unwrap();
    assert_eq!(tr_disabled.teacher_pseudo_boxes_generated(), 0);
    assert_eq!(sum_base.final_train_loss.total.to_bits(), sum_disabled.final_train_loss.total.to_bits());
    assert_named_bits_eq(&snap_base, &snapshot_named_bits(tr_disabled.model()), "disabled teacher parity");

    // Run C: Enabled teacher with `override_ground_truth = false` on a fully-boxed dataset
    // preserves all real GT boxes (0 teacher pseudo-boxes generated, bit-identical to baseline!).
    let keep_gt_cfg = VisionTeacherConfig {
        enabled: true,
        override_ground_truth: false,
        pseudo_label_weight: 0.25,
        ..VisionTeacherConfig::default()
    };
    let keep_gt_teacher = FrozenVisionTeacher::new(
        make_biased_v2_teacher(classes.len(), &[2.5, -5.0, 2.0, -5.0], 404),
        classes.clone(),
        &classes,
        keep_gt_cfg.clone(),
    )
    .unwrap();
    let mut tr_keep_gt = OmniTrainer::new_world(
        FoloOmniModel::new(mcfg.clone(), &mut Rng::seed(402)).unwrap(),
        boxed_ds.clone(),
        None,
        fast_joint_cfg(1, 2, 403, keep_gt_cfg.clone()),
        None,
    )
    .unwrap()
    .with_vision_teacher(keep_gt_teacher)
    .unwrap();
    let sum_keep_gt = tr_keep_gt.run(None, None).unwrap();
    assert_eq!(tr_keep_gt.teacher_pseudo_boxes_generated(), 0);
    assert_eq!(sum_base.final_train_loss.total.to_bits(), sum_keep_gt.final_train_loss.total.to_bits());
    assert_named_bits_eq(&snap_base, &snapshot_named_bits(tr_keep_gt.model()), "override_ground_truth=false");

    // Run D: Partially-labeled batch (sample 0 keeps real GT, sample 1 has empty GT and gets pseudo-labels).
    let loader = SequenceLoader::new(
        boxed_ds.clone(),
        SequenceLoaderConfig {
            batch_size: 2,
            context_len: 2,
            rollout_len: 1,
            size: [32, 32],
            normalize: FrameNormalize::NegOneToOne,
            load_boxes: true,
            shuffle: false,
            seed: 405,
            ..SequenceLoaderConfig::default()
        },
    )
    .unwrap();
    let mut partial_batch = loader.epoch(0).next().unwrap().unwrap();
    let real_gt_sample0 = partial_batch.frame_boxes.as_ref().unwrap()[0].clone();
    assert!(real_gt_sample0.iter().any(|f| !f.is_empty()), "sample 0 must have real GT boxes");
    // Clear sample 1's boxes to simulate an unlabeled frame alongside a labeled frame.
    for slot in &mut partial_batch.frame_boxes.as_mut().unwrap()[1] {
        slot.clear();
    }
    let partial_teacher = FrozenVisionTeacher::new(
        make_biased_v2_teacher(classes.len(), &[2.5, -5.0, 2.0, -5.0], 404),
        classes.clone(),
        &classes,
        keep_gt_cfg.clone(),
    )
    .unwrap();
    let mut tr_partial = OmniTrainer::new_world(
        FoloOmniModel::new(mcfg.clone(), &mut Rng::seed(402)).unwrap(),
        boxed_ds.clone(),
        None,
        fast_joint_cfg(1, 2, 403, keep_gt_cfg),
        None,
    )
    .unwrap()
    .with_vision_teacher(partial_teacher)
    .unwrap();
    let partial_loss = tr_partial.step_world_batch(&partial_batch).unwrap();
    assert!(partial_loss.is_finite());
    assert!(
        tr_partial.teacher_pseudo_boxes_generated() > 0,
        "empty sample 1 frames should receive teacher pseudo-boxes while sample 0 preserves real GT"
    );

    // Run E: `override_ground_truth = true` replaces GT boxes with teacher pseudo-labels.
    let override_cfg = VisionTeacherConfig {
        enabled: true,
        override_ground_truth: true,
        pseudo_label_weight: 0.25,
        ..VisionTeacherConfig::default()
    };
    let override_teacher = FrozenVisionTeacher::new(
        make_biased_v2_teacher(classes.len(), &[2.5, -5.0, 2.0, -5.0], 404),
        classes.clone(),
        &classes,
        override_cfg.clone(),
    )
    .unwrap();
    let mut tr_override = OmniTrainer::new_world(
        FoloOmniModel::new(mcfg, &mut Rng::seed(402)).unwrap(),
        boxed_ds,
        None,
        fast_joint_cfg(1, 2, 403, override_cfg),
        None,
    )
    .unwrap()
    .with_vision_teacher(override_teacher)
    .unwrap();
    let sum_override = tr_override.run(None, None).unwrap();
    assert!(sum_override.final_train_loss.is_finite());
    assert!(sum_override.teacher_pseudo_boxes_generated > 0);
    assert_ne!(
        sum_base.final_train_loss.total.to_bits(),
        sum_override.final_train_loss.total.to_bits(),
        "override_ground_truth = true should diverge from GT-only baseline"
    );
    assert_eq!(tr_override.vision_teacher().unwrap().dtype(), DType::F32);
}
