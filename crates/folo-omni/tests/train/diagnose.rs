use folo_data::Split;

use crate::prelude::*;
use crate::*;

#[test]
fn diagnose_world_and_vision_reports_o2m_o2o_stal_and_preserves_mode() {
    // 1. World dataset with one large player + one sub-stride tiny ball (3x3 px on 32x32).
    let ds = imbalanced_world_ds(Split::Val, 2, 4, vec!["player".into(), "ball".into()], false, |_ep, fi| {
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
    let sidecar = ds.sidecar.as_ref().unwrap();
    let diag_w = |m: &FoloOmniModel, sc: &folo_data::world::WorldBoxSidecar, c: &OmniDiagnoseConfig| {
        diagnose_omni_world_split(m, None, &ds, sc, "val", c)
    };
    let rep = diag_w(&model, sidecar, &cfg).unwrap();
    assert!(!model.is_training(), "diagnose must never mutate model train/eval mode");
    assert_eq!(
        (
            rep.source.as_str(),
            rep.split.as_str(),
            rep.num_images,
            rep.strides.as_slice(),
            rep.tiny.num_images,
            rep.tiny.num_truths,
            rep.o2m_assign.num_images,
            rep.o2m_assign.overall.gt_count,
            rep.o2o_assign.is_some(),
        ),
        ("world", "val", 8, &[8, 16, 32][..], 8, 12, 8, 12, true)
    );

    let ball = &rep.o2m_assign.per_class[1].assign;
    assert!(ball.gt_count == 4 && ball.gt_without_inside_anchor == 4 && ball.dfl_ceiling_iou.max < 0.5);

    (cfg.tal.stal_min_px, cfg.max_images, cfg.iou_alpha) = (16.0, Some(5), Some(0.0));
    let rep_stal = diag_w(&model, sidecar, &cfg).unwrap();
    assert_eq!(
        (rep_stal.num_images, rep_stal.iou_alpha, rep_stal.o2m_assign.per_class[1].assign.gt_starved),
        (5, 0.0, 0)
    );

    // 2. Vision dataset path (YOLO) + max_images cap.
    let dir = TestDir::new("omni-diagnose-vision");
    let (_, val_ds, vis_cfg) = make_tiny_vision_ds(&dir, 6, 32, 7);
    let diag_v = |m: &FoloOmniModel, ds: &Arc<dyn folo_data::Dataset>, c: &OmniDiagnoseConfig| {
        diagnose_omni_vision_dataset(m, Arc::clone(ds), "val", c)
    };
    let vis_model = to_dev_eval(new_model(vis_cfg, 9), Device::Cpu);
    let vcfg = OmniDiagnoseConfig { batch_size: 2, max_images: Some(2), ..Default::default() };
    let vrep = diag_v(&vis_model, &val_ds, &vcfg).unwrap();
    assert_eq!(
        (
            vrep.source.as_str(),
            vrep.num_images,
            vrep.o2m_assign.num_images,
            vrep.nms_conf,
            vrep.nms_iou,
            vrep.max_det
        ),
        (
            "vision",
            val_ds.len().min(2) as u64,
            vrep.num_images,
            vcfg.nms.conf,
            vcfg.nms.iou,
            vcfg.nms.max_det
        )
    );

    // 3. Swapped class order rejected on BOTH world and vision paths.
    let mut swapped_sc = sidecar.clone();
    swapped_sc.classes = vec!["ball".into(), "player".into()];
    assert!(diag_w(&model, &swapped_sc, &cfg).unwrap_err().to_string().contains("class order"));

    let mut swapped_vcfg = vis_model.config().clone();
    swapped_vcfg.class_names.reverse();
    let swapped_vm = to_dev_eval(new_model(swapped_vcfg, 10), Device::Cpu);
    assert!(diag_v(&swapped_vm, &val_ds, &vcfg).unwrap_err().to_string().contains("class order"));

    // 4. Stripped `o2o_cls = None` omits `o2o_assign`.
    let mut stripped = to_dev_eval(new_model(model.config().clone(), 42), Device::Cpu);
    stripped.detect_head.o2o_cls = None;
    let rep_stripped = diag_w(&stripped, sidecar, &cfg).unwrap();
    assert!(!rep_stripped.o2o_head && rep_stripped.o2o_assign.is_none());

    // 5. Invalid TAL eps rejected.
    let bad_tal = set_fields!(cfg.clone(); tal.eps = -1.0);
    assert!(diag_w(&model, sidecar, &bad_tal).unwrap_err().to_string().contains("tal.eps"));

    // 6. Corrupt vision image: fails inside prefix, succeeds strictly after prefix.
    let corrupt_dir = TestDir::new("omni-diagnose-corrupt");
    let (_, cval, ccfg) = make_tiny_vision_ds(&corrupt_dir, 10, 32, 17);
    assert!(cval.len() >= 2);
    let cmodel = to_dev_eval(new_model(ccfg, 19), Device::Cpu);
    std::fs::write(cval.image_path(1).unwrap(), b"not-a-valid-png").unwrap();
    let ok_prefix = diag_v(
        &cmodel,
        &cval,
        &OmniDiagnoseConfig { batch_size: 1, max_images: Some(1), ..Default::default() },
    )
    .unwrap();
    assert_eq!(ok_prefix.num_images, 1);
    assert!(
        diag_v(&cmodel, &cval, &OmniDiagnoseConfig { batch_size: 2, ..Default::default() })
            .unwrap_err()
            .to_string()
            .contains("unreadable")
    );
}
