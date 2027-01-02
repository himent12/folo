//! Integration tests for frozen [`folo_vision::FoloV2Model`] vision-teacher pseudo-labeling and
//! distillation into [`folo_omni::OmniTrainer`].

mod resume_and_mixed;

use folo_data::world::SequenceBatch;
use folo_vision::loss::LossConfig;
use folo_vision::model::v2::{FoloV2Config, FoloV2Model};

use crate::common::{prelude::*, set_fields, *};

/// Build a compact deterministic `FoloV2Model` whose classification biases fire reliably on 32x32 RGB.
pub(crate) fn make_biased_v2_teacher(num_classes: usize, cls_biases: &[f32], seed: u64) -> FoloV2Model {
    assert_eq!(cls_biases.len(), num_classes);
    let cfg = FoloV2Config::new("n", num_classes).unwrap().with_iou_head(true);
    let reg_max = cfg.reg_max;
    let model = FoloV2Model::with_rng(cfg, &mut Rng::seed(seed)).unwrap();
    {
        let _ng = no_grad();
        let (cls_b, iou_b) = (t_f32(cls_biases, [num_classes]), t_f32(&[3.0], [1]));
        let mut box_b_vals = vec![-4.0f32; 4 * reg_max];
        for side in 0..4 {
            (box_b_vals[side * reg_max], box_b_vals[side * reg_max + 1]) = (3.0, 3.0);
        }
        let box_b = t_f32(&box_b_vals, [4 * reg_max]);
        for lv in &model.head.levels {
            for (dst, src) in [
                (lv.cls_branch.out.bias.as_ref(), &cls_b),
                (lv.box_branch.out.bias.as_ref(), &box_b),
                (lv.box_branch.iou_out.as_ref().and_then(|c| c.bias.as_ref()), &iou_b),
            ] {
                if let Some(b) = dst {
                    b.copy_from(src).unwrap();
                }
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
    set_fields!(joint_cfg(epochs, batch_size, seed);
        lr0 = 2e-3, weight_decay = 1e-2, lr_min_ratio = 0.5, grad_clip = 5.0, amp = false, bptt_steps = 1,
        terminal_oversample = 4, loader_workers = 0, vision_teacher = vt,
        objective.t_zero_prob = 0.5, objective.context_noise_prob = 0.0, objective.cfg_drop_prob = 0.0,
        objective.det_loss_weight = 0.5, objective.iou_loss_weight = 0.25, objective.obj_flow_weight = 2.0,
        objective.future_feat_weight = 0.0, objective.future_det_weight = 0.25, objective.temporal_corrupt_prob = 0.0,
        objective.temporal_det_weight = 0.25, objective.shortcut_consistency_weight = 0.0,
        objective.flow_straightness_weight = 0.0, objective.perceptual_loss_weight = 0.0,
        objective.loss_cfg = LossConfig::default(),
    )
}

#[test]
fn teacher_validation_remapping_determinism_and_frozen_isolation() {
    let def = VisionTeacherConfig::default();
    assert_eq!(serde_json::from_str::<VisionTeacherConfig>("{}").unwrap(), def);
    check_bad_f32(
        &def,
        VisionTeacherConfig::validate,
        &[
            (|c, v| c.conf_threshold = v, &[0.0, 1.0, f32::NAN]),
            (|c, v| c.nms_iou = v, &[0.0, 1.01]),
            (|c, v| c.pseudo_label_weight = v, &[-0.01, f32::INFINITY]),
        ],
    );
    check_bad_cases(
        [
            set_fields!(def.clone(); max_detections = 0),
            set_fields!(def.clone(); class_map = Some(vec![None, None])),
        ],
        VisionTeacherConfig::validate,
    );

    // Class mismatch rejection + class remapping & unmapped-class starvation guard.
    let s_cls = vec!["actor".to_string(), "target".to_string()];
    let t_cls = vec!["ignore".into(), "target".into(), "actor".into()];
    let enabled = set_fields!(def.clone(); enabled = true);
    assert!(
        FrozenVisionTeacher::new(
            make_biased_v2_teacher(2, &[-4.0, 2.0], 11),
            vec!["target".into(), "actor".into()],
            &s_cls,
            enabled.clone()
        )
        .is_err()
    );

    let remap_cfg = set_fields!(def; enabled = true, conf_threshold = 0.35, class_map = Some(vec![None, Some(1), Some(0)]));
    let frames = Tensor::rand_uniform([2, 3, 32, 32], -1.0, 1.0, &mut Rng::seed(15));
    let t_keep = FrozenVisionTeacher::new(
        make_biased_v2_teacher(3, &[-6.0, -6.0, 3.0], 14),
        t_cls.clone(),
        &s_cls,
        remap_cfg.clone(),
    )
    .unwrap();
    let remapped = t_keep.pseudo_label_batch(&frames, 2).unwrap();
    assert!(remapped.iter().any(|fb| !fb.is_empty()) && remapped.iter().flatten().all(|bx| bx.class_id == 0));
    let t_drop = FrozenVisionTeacher::new(
        make_biased_v2_teacher(3, &[3.0, -6.0, -6.0], 14),
        t_cls.clone(),
        &s_cls,
        remap_cfg.clone(),
    )
    .unwrap();
    assert!(t_drop.pseudo_label_batch(&frames, 2).unwrap().iter().all(Vec::is_empty));
    assert!(
        t_keep
            .pseudo_label_batch(&Tensor::from_vec(vec![128u8; 3 * 32 * 32], [1, 3, 32, 32]).unwrap(), 2)
            .is_err()
    );

    // Frozen isolation + determinism + normalization parity vs reference FoloV2Model.
    let raw_v2 = make_biased_v2_teacher(2, &[2.5, -5.0], 21);
    let retained_w = raw_v2.backbone.first_weight().clone();
    let teacher =
        FrozenVisionTeacher::new(raw_v2, s_cls.clone(), &s_cls, set_fields!(enabled; max_detections = 16))
            .unwrap();
    assert!(!teacher.is_training() && !teacher.any_requires_grad());
    let fp = teacher.fingerprint().unwrap();
    copy_no_grad(&retained_w, &Tensor::zeros(retained_w.dims()));
    assert_eq!(teacher.fingerprint().unwrap(), fp);
    let out_a = teacher.pseudo_label_batch(&frames, 2).unwrap();
    assert!(!out_a.iter().all(Vec::is_empty) && out_a == teacher.pseudo_label_batch(&frames, 2).unwrap());
}

#[test]
fn box_free_training_bptt_and_ground_truth_preservation() {
    let ds_dir = TestDir::new("omni-teacher-boxfree-ds");
    let raw_ds = make_arena_world_ds(&ds_dir, 2, 4, false, 301);
    let classes = arena_classes();
    let mcfg = tiny_arena_model_cfg(2, 0).with_reward_done(false).with_iou_head(true);
    let vt_cfg = set_fields!(VisionTeacherConfig::default(); enabled = true, max_detections = 16);

    assert!(
        student_trainer(&mcfg, 303, &raw_ds, fast_joint_cfg(1, 2, 302, VisionTeacherConfig::default()), None)
            .is_err()
    );
    assert!(
        student_trainer(&mcfg, 308, &raw_ds, fast_joint_cfg(1, 2, 309, vt_cfg.clone()), None)
            .unwrap()
            .run(None, None)
            .is_err()
    );

    // Deterministic box-free training + frozen teacher fingerprint + BPTT=2.
    let run_once = || {
        let model = new_model(mcfg.clone(), 310);
        let before = snapshot_tensor_bits(&model);
        let teacher = arena_teacher(&classes, 311, vt_cfg.clone());
        let fp = teacher.fingerprint().unwrap();
        let mut tr = OmniTrainer::new_world(
            model,
            raw_ds.clone(),
            None,
            fast_joint_cfg(2, 2, 312, vt_cfg.clone()),
            None,
        )
        .unwrap()
        .with_vision_teacher(teacher)
        .unwrap();
        let sum = tr.run(None, None).unwrap();
        assert_eq!(fp, tr.vision_teacher().unwrap().fingerprint().unwrap());
        (before, snapshot_tensor_bits(tr.model()), sum)
    };
    let ((before_a, after_a, sum_a), (_, after_b, sum_b)) = (run_once(), run_once());
    assert!(
        sum_a.final_train_loss.is_finite()
            && sum_a.final_train_loss.det > 0.0
            && sum_a.teacher_pseudo_boxes_generated > 0
    );
    assert!(max_param_diff_prefix(&before_a, &after_a, "detect_head.") > 1e-6);
    assert_eq!(sum_a.final_train_loss.total.to_bits(), sum_b.final_train_loss.total.to_bits());
    assert_named_bits_eq(&after_a, &after_b, "deterministic parity");

    let bptt_sum = student_trainer(
        &mcfg,
        315,
        &raw_ds,
        set_fields!(fast_joint_cfg(1, 2, 313, vt_cfg.clone()); bptt_steps = 2),
        None,
    )
    .unwrap()
    .with_vision_teacher(arena_teacher(&classes, 314, vt_cfg))
    .unwrap()
    .run(None, None)
    .unwrap();
    assert!(bptt_sum.final_train_loss.is_finite() && bptt_sum.teacher_pseudo_boxes_generated > 0);

    // override_ground_truth=false preserves GT bit-identically; partial batch fills missing rows; override=true replaces GT.
    let gt_dir = TestDir::new("omni-teacher-gt-ds");
    let boxed_ds = make_arena_world_ds(&gt_dir, 2, 4, true, 401);
    let mcfg_gt =
        tiny_arena_model_cfg(2, 0).with_reward_done(false).with_predictive_fusion(false).with_iou_head(false);
    let mk_tr = |cfg: VisionTeacherConfig| {
        student_trainer(&mcfg_gt, 402, &boxed_ds, fast_joint_cfg(1, 2, 403, cfg.clone()), None)
            .unwrap()
            .with_vision_teacher(arena_teacher(&classes, 404, cfg))
            .unwrap()
    };
    let mut tr_base = student_trainer(
        &mcfg_gt,
        402,
        &boxed_ds,
        fast_joint_cfg(1, 2, 403, VisionTeacherConfig::default()),
        None,
    )
    .unwrap();
    let sum_base = tr_base.run(None, None).unwrap();
    let snap_base = snapshot_tensor_bits(tr_base.model());

    let vt_keep = set_fields!(VisionTeacherConfig::default(); enabled = true, override_ground_truth = false, pseudo_label_weight = 0.25);
    let mut tr_keep = mk_tr(vt_keep.clone());
    assert_eq!(
        tr_keep.run(None, None).unwrap().final_train_loss.total.to_bits(),
        sum_base.final_train_loss.total.to_bits()
    );
    assert_named_bits_eq(&snap_base, &snapshot_tensor_bits(tr_keep.model()), "preserve GT");

    let mut tr_partial = mk_tr(vt_keep.clone());
    assert!(
        tr_partial.step_world_batch(&mixed_batch(&boxed_ds, 405)).unwrap().is_finite()
            && tr_partial.teacher_pseudo_boxes_generated() > 0
    );

    let mut tr_ov = mk_tr(set_fields!(vt_keep; override_ground_truth = true));
    let sum_ov = tr_ov.run(None, None).unwrap();
    assert!(
        sum_ov.teacher_pseudo_boxes_generated > 0
            && sum_ov.final_train_loss.total.to_bits() != sum_base.final_train_loss.total.to_bits()
    );
}
