use std::sync::Arc;

use folo_data::Split;
use folo_nn::Module;
use folo_omni::{OmniDiagnoseConfig, diagnose_omni_vision_dataset, diagnose_omni_world_split};
use folo_test_support::TestDir;

use super::{ImbalancedWorldDs, make_tiny_vision_ds, mk_box, new_model, tiny_disc_cfg};

#[test]
fn diagnose_world_and_vision_reports_o2m_o2o_stal_and_preserves_mode() {
    // 1. World dataset with one large player + one sub-stride tiny ball (3x3 px on 32x32).
    let ds =
        ImbalancedWorldDs::new(Split::Val, 2, 4, vec!["player".into(), "ball".into()], false, |_ep, fi| {
            let mut boxes = vec![mk_box(0, 0.35, 0.45, 0.35, 0.55)];
            if fi % 2 == 0 {
                // 2.0 x 2.0 px ball centered at (6, 6) -> [5, 5, 7, 7]: contains zero [8, 16, 32] anchors
                // (nearest anchors are stride-8 (4,4) and stride-16 (8,8), both capping DFL IoU at 4/9 = 0.444).
                boxes.push(mk_box(1, 6.0 / 32.0, 6.0 / 32.0, 2.0 / 32.0, 2.0 / 32.0));
            }
            boxes
        });
    let mcfg = tiny_disc_cfg([32, 32], 2, 2, 4)
        .with_class_names(vec!["player".into(), "ball".into()])
        .with_o2o_head(true);
    let model = new_model(mcfg, 42);
    model.eval();
    assert!(!model.is_training());

    let mut cfg = OmniDiagnoseConfig { batch_size: 3, ..OmniDiagnoseConfig::default() };
    let rep = diagnose_omni_world_split(&model, None, &ds, &ds.sidecar, "val", &cfg).unwrap();
    assert!(!model.is_training(), "diagnose must never mutate model train/eval mode");
    assert_eq!(rep.source, "world");
    assert_eq!(rep.split, "val");
    assert_eq!(rep.num_images, 8);
    assert_eq!(rep.strides, vec![8, 16, 32]);
    assert_eq!(rep.tiny.num_images, 8);
    assert_eq!(rep.tiny.num_truths, 12); // 8 players + 4 balls
    assert_eq!(rep.o2m_assign.num_images, 8);
    assert_eq!(rep.o2m_assign.overall.gt_count, 12);
    assert!(rep.o2o_assign.is_some(), "o2o_head=true should populate o2o_assign");

    // The 4 tiny 2.0x2.0 balls centered at (6,6) have no [8, 16, 32] anchor inside and ceiling IoU < 0.5.
    let ball_o2m = &rep.o2m_assign.per_class[1].assign;
    assert_eq!(ball_o2m.gt_count, 4);
    assert_eq!(ball_o2m.gt_without_inside_anchor, 4);
    assert!(ball_o2m.dfl_ceiling_iou.max < 0.5, "got {}", ball_o2m.dfl_ceiling_iou.max);

    // Enabling STAL guarantees zero starved balls; max_images caps evaluated frames cleanly.
    cfg.tal.stal_min_px = 16.0;
    cfg.max_images = Some(5);
    cfg.iou_alpha = Some(0.0);
    let rep_stal = diagnose_omni_world_split(&model, None, &ds, &ds.sidecar, "val", &cfg).unwrap();
    assert_eq!(rep_stal.num_images, 5);
    assert_eq!(rep_stal.iou_alpha, 0.0);
    assert_eq!(rep_stal.o2m_assign.per_class[1].assign.gt_starved, 0);

    // 2. Vision dataset path (YOLO) with rectangular/square loader + max_images cap.
    let dir = TestDir::new("omni-diagnose-vision");
    let (_train_ds, val_ds, vis_cfg) = make_tiny_vision_ds(&dir, 6, 32, 7);
    let vis_model = new_model(vis_cfg, 9);
    vis_model.eval();
    let vcfg = OmniDiagnoseConfig { batch_size: 2, max_images: Some(2), ..OmniDiagnoseConfig::default() };
    let vrep = diagnose_omni_vision_dataset(&vis_model, Arc::clone(&val_ds), "val", &vcfg).unwrap();
    assert_eq!(vrep.source, "vision");
    assert_eq!(vrep.num_images, val_ds.len().min(2) as u64);
    assert_eq!(vrep.o2m_assign.num_images, vrep.num_images);
    assert_eq!(vrep.nms_conf, vcfg.nms.conf);
    assert_eq!(vrep.nms_iou, vcfg.nms.iou);
    assert_eq!(vrep.max_det, vcfg.nms.max_det);

    // 3. Swapped class order with equal class count must be rejected on BOTH world and vision paths.
    let mut swapped_sidecar = ds.sidecar.clone();
    swapped_sidecar.classes = vec!["ball".into(), "player".into()];
    let err_world = diagnose_omni_world_split(&model, None, &ds, &swapped_sidecar, "val", &cfg).unwrap_err();
    assert!(err_world.to_string().contains("class order"), "unexpected world error: {err_world}");

    let mut swapped_vis_cfg = vis_model.config().clone();
    swapped_vis_cfg.class_names.reverse();
    let swapped_vis_model = new_model(swapped_vis_cfg, 10);
    swapped_vis_model.eval();
    let err_vis =
        diagnose_omni_vision_dataset(&swapped_vis_model, Arc::clone(&val_ds), "val", &vcfg).unwrap_err();
    assert!(err_vis.to_string().contains("class order"), "unexpected vision error: {err_vis}");

    // 4. Stripped `o2o_cls = None` with `config.o2o_head = true` must omit `o2o_assign`.
    let mut stripped = new_model(model.config().clone(), 42);
    stripped.detect_head.o2o_cls = None;
    stripped.eval();
    let rep_stripped = diagnose_omni_world_split(&stripped, None, &ds, &ds.sidecar, "val", &cfg).unwrap();
    assert!(!rep_stripped.o2o_head);
    assert!(rep_stripped.o2o_assign.is_none());

    // 5. Invalid TAL parameters (e.g. negative eps) must be rejected by Omni entry points.
    let mut bad_tal = cfg.clone();
    bad_tal.tal.eps = -1.0;
    let err_tal = diagnose_omni_world_split(&model, None, &ds, &ds.sidecar, "val", &bad_tal).unwrap_err();
    assert!(err_tal.to_string().contains("tal.eps"), "unexpected tal error: {err_tal}");

    // 6. Corrupt vision image: fails when inside `--max-images` prefix, succeeds when strictly after prefix.
    let corrupt_dir = TestDir::new("omni-diagnose-corrupt");
    let (_ct, cval, ccfg) = make_tiny_vision_ds(&corrupt_dir, 10, 32, 17);
    assert!(cval.len() >= 2, "need >= 2 val images to exercise prefix and substitution guards");
    let cmodel = new_model(ccfg, 19);
    cmodel.eval();
    let second_img = cval.image_path(1).unwrap().to_path_buf();
    std::fs::write(&second_img, b"not-a-valid-png").unwrap();
    // Prefix of 1 reads only sample 0 (readable) -> must succeed without touching corrupt sample 1.
    let ok_prefix = diagnose_omni_vision_dataset(
        &cmodel,
        Arc::clone(&cval),
        "val",
        &OmniDiagnoseConfig { batch_size: 1, max_images: Some(1), ..OmniDiagnoseConfig::default() },
    )
    .unwrap();
    assert_eq!(ok_prefix.num_images, 1);
    // Evaluating the full split touches sample 1 -> must fail rather than silently duplicating sample 0.
    let err_corrupt = diagnose_omni_vision_dataset(
        &cmodel,
        Arc::clone(&cval),
        "val",
        &OmniDiagnoseConfig { batch_size: 2, ..OmniDiagnoseConfig::default() },
    )
    .unwrap_err();
    assert!(err_corrupt.to_string().contains("unreadable"), "unexpected corrupt error: {err_corrupt}");
}
