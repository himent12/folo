//! Integration tests for multi-scale and horizontal-flip Test-Time Augmentation
//! (`folo_omni::detect_image_tta`, `OmniTtaConfig`, `OmniTtaOutput`).

use crate::common::*;
use folo_core::{DType, Tensor, no_grad};
use folo_nn::Module;
use folo_omni::engine::tta::{
    TtaCropRect, centered_crop_rect, cmp_detection_desc, fuse_tta_views, fuse_tta_views_with_crops,
    unmap_view_detection,
};
use folo_omni::{OmniTtaConfig, detect_image_tta};
use folo_vision::boxes::Xyxy;
use folo_vision::nms::{Detection, NmsConfig};
use folo_world::WorldActionConfig;

fn assert_sorted_and_bounded(dets: &[Detection], img_w: u32, img_h: u32, label: &str) {
    assert_dets_in_bounds(dets, img_w, img_h, label);
    for (i, d) in dets.iter().enumerate() {
        assert!(d.score > 0.0, "{label}[{i}]: non-positive score {}", d.score);
        if i > 0 {
            assert!(cmp_detection_desc(&dets[i - 1], d).is_le(), "{label}: out of order at {i}");
        }
    }
}

#[test]
fn single_view_fast_path_matches_detect_image_on_native_resolution() {
    let model = make_tiny_model(WorldActionConfig::Discrete { num_actions: 4 }, 2, 0, false, 7);
    let img = make_test_image(32, 32, 3);
    let nms = NmsConfig { conf: 0.001, max_det: 32, ..NmsConfig::default() };

    let direct =
        clip_and_sort_dets(model.detect_image(&img, &nms, 0.25).unwrap(), 32.0, 32.0, Some(nms.max_det));
    assert!(!direct.is_empty());

    let tta = detect_image_tta(&model, &img, &nms, 0.25, &OmniTtaConfig::single_view()).unwrap();
    assert_eq!((tta.num_views, tta.image_size), (1, [32, 32]));
    assert_sorted_and_bounded(&tta.detections, 32, 32, "native_single_view");
    assert_eq!(tta.detections, direct);

    let border_model = make_tiny_model(WorldActionConfig::Discrete { num_actions: 4 }, 2, 0, false, 77);
    {
        let _ng = no_grad();
        for lvl in &border_model.detect_head.levels {
            if let Some(bias) = &lvl.box_branch.out.bias {
                let mut vals = vec![-6.0f32; bias.numel()];
                for side in 0..4 {
                    vals[side * 16 + 15] = 8.0;
                }
                bias.copy_from(&Tensor::from_vec(vals, bias.dims()).unwrap()).unwrap();
            }
            if let Some(bias) = &lvl.cls_branch.out.bias {
                bias.copy_from(&Tensor::from_vec(vec![0.5f32; bias.numel()], bias.dims()).unwrap()).unwrap();
            }
        }
    }
    let raw_border = border_model.detect_image(&img, &nms, 0.0).unwrap();
    assert!(
        raw_border.iter().any(|d| d.bbox.x1 < 0.0 || d.bbox.y1 < 0.0 || d.bbox.x2 > 32.0 || d.bbox.y2 > 32.0)
    );
    let clipped_tta =
        detect_image_tta(&border_model, &img, &nms, 0.0, &OmniTtaConfig::single_view()).unwrap();
    assert!(!clipped_tta.detections.is_empty());
    assert_sorted_and_bounded(&clipped_tta.detections, 32, 32, "native_border_clipped");
}

#[test]
fn horizontal_flip_unmapping_asymmetric_boxes_and_class_remap() {
    let (img_size, view_size, full, flip_map) =
        ([96u32, 64u32], [32u32, 32u32], TtaCropRect::full(96, 64), [1u32, 0u32, 2u32]);

    for (flipped, want_box, want_cls, want_score, lbl) in [
        (det_xyxy(24.0, 5.0, 30.0, 17.0, 0.82, 1), Xyxy::new(6.0, 10.0, 24.0, 34.0), 0, 0.82, "left"),
        (det_xyxy(2.0, 10.0, 10.0, 28.0, 0.77, 0), Xyxy::new(66.0, 20.0, 90.0, 56.0), 1, 0.77, "right"),
        (det_xyxy(10.0, 8.0, 18.0, 20.0, 0.65, 2), Xyxy::new(42.0, 16.0, 66.0, 40.0), 2, 0.65, "neutral"),
    ] {
        let u =
            unmap_view_detection(flipped, full, view_size, img_size, true, Some(&flip_map)).unwrap().unwrap();
        assert_box_close(u.bbox, want_box, 1e-5, lbl);
        assert_eq!((u.class, u.score), (want_cls, want_score));
    }
    assert_eq!(
        unmap_view_detection(det_xyxy(24.0, 5.0, 30.0, 17.0, 0.82, 1), full, view_size, img_size, true, None)
            .unwrap()
            .unwrap()
            .class,
        1
    );

    let model = make_tiny_model(WorldActionConfig::Discrete { num_actions: 4 }, 2, 0, false, 19);
    let nms = NmsConfig { conf: 0.001, max_det: 24, classes: Some(vec![0, 2]), ..NmsConfig::default() };
    let out = detect_image_tta(
        &model,
        &make_test_image(96, 64, 5),
        &nms,
        0.0,
        &OmniTtaConfig::flip_only().with_flip_class_map(Some(flip_map.to_vec())),
    )
    .unwrap();
    assert!(
        out.num_views == 2
            && out.image_size == [96, 64]
            && !out.detections.is_empty()
            && out.detections.iter().all(|d| d.class == 0 || d.class == 2)
    );
    assert_sorted_and_bounded(&out.detections, 96, 64, "flip_class_map_e2e");
}

#[test]
fn multi_scale_centered_crop_unmapping_exact_on_landscape_and_portrait() {
    for (img_sz, want_crop, d_plain, d_flip, want_box, lbl) in [
        (
            [160u32, 96u32],
            TtaCropRect { x: 20, y: 12, width: 120, height: 72 },
            det_xyxy(8.0, 8.0, 16.0, 16.0, 0.9, 0),
            det_xyxy(16.0, 8.0, 24.0, 16.0, 0.9, 0),
            Xyxy::new(50.0, 30.0, 80.0, 48.0),
            "landscape",
        ),
        (
            [96, 160],
            TtaCropRect { x: 12, y: 20, width: 72, height: 120 },
            det_xyxy(4.0, 16.0, 12.0, 24.0, 0.85, 2),
            det_xyxy(20.0, 16.0, 28.0, 24.0, 0.85, 2),
            Xyxy::new(21.0, 80.0, 39.0, 110.0),
            "portrait",
        ),
    ] {
        let crop = centered_crop_rect(img_sz[0], img_sz[1], 0.75).unwrap();
        assert_eq!(crop, want_crop);
        assert_box_close(
            unmap_view_detection(d_plain, crop, [32, 32], img_sz, false, None).unwrap().unwrap().bbox,
            want_box,
            1e-5,
            lbl,
        );
        assert_box_close(
            unmap_view_detection(d_flip, crop, [32, 32], img_sz, true, None).unwrap().unwrap().bbox,
            want_box,
            1e-5,
            lbl,
        );
    }

    let model = make_tiny_model(WorldActionConfig::Discrete { num_actions: 4 }, 2, 0, false, 23);
    let nms = NmsConfig { conf: 0.001, max_det: 24, ..NmsConfig::default() };
    let cfg = OmniTtaConfig::default();
    for (w, h, label) in [(160u32, 96u32, "landscape_e2e"), (96u32, 160u32, "portrait_e2e")] {
        let out = detect_image_tta(&model, &make_test_image(w, h, 9), &nms, 0.25, &cfg).unwrap();
        assert!(out.num_views == 4 && out.image_size == [w, h] && !out.detections.is_empty());
        assert_sorted_and_bounded(&out.detections, w, h, label);
    }
}

#[test]
fn cross_view_wbf_ranks_consensus_above_single_view_fp_and_enforces_min_votes() {
    let v0 = vec![det_xyxy(10.0, 10.0, 50.0, 50.0, 0.70, 0), det_xyxy(100.0, 20.0, 130.0, 50.0, 0.90, 0)];
    let v1 = vec![det_xyxy(12.0, 10.0, 52.0, 50.0, 0.60, 0)];

    let fused = fuse_tta_views(&[v0.clone(), v1.clone()], [160, 96], 0.55, 1, 32).unwrap();
    assert!(fused.len() == 2 && (fused[0].score - 0.65).abs() < 1e-6 && (fused[1].score - 0.45).abs() < 1e-6);
    assert_box_close(
        fused[0].bbox,
        Xyxy::new((0.70 * 10.0 + 0.60 * 12.0) / 1.30, 10.0, (0.70 * 50.0 + 0.60 * 52.0) / 1.30, 50.0),
        1e-5,
        "wbf",
    );
    assert_eq!(fused, fuse_tta_views(&[vec![v0[1], v0[0]], v1.clone()], [160, 96], 0.55, 1, 32).unwrap());

    let voted = fuse_tta_views(&[v0, v1], [160, 96], 0.55, 2, 32).unwrap();
    assert_eq!(voted, vec![fused[0]]);

    let same_view_dup =
        vec![det_xyxy(10.0, 10.0, 50.0, 50.0, 0.80, 0), det_xyxy(15.0, 10.0, 55.0, 50.0, 0.70, 0)];
    assert!(fuse_tta_views(&[same_view_dup.clone(), vec![]], [160, 96], 0.55, 2, 32).unwrap().is_empty());
    let single_vote = fuse_tta_views(&[same_view_dup, vec![]], [160, 96], 0.55, 1, 32).unwrap();
    assert!(single_vote.len() == 1 && (single_vote[0].score - 0.40).abs() < 1e-6);
    assert_box_close(single_vote[0].bbox, Xyxy::new(10.0, 10.0, 50.0, 50.0), 1e-6, "same-view dup");

    let exact_box = det_xyxy(12.25, 8.5, 44.75, 40.25, 0.82, 1);
    let fused_exact = fuse_tta_views(&[vec![exact_box], vec![exact_box]], [160, 96], 1.0, 2, 16).unwrap();
    assert!(fused_exact.len() == 1 && fused_exact[0].bbox == exact_box.bbox);

    let (full, zoom) = (TtaCropRect::full(160, 96), centered_crop_rect(160, 96, 0.85).unwrap());
    let border_fused = fuse_tta_views_with_crops(
        &[
            vec![det_xyxy(0.0, 20.0, 12.0, 50.0, 0.96, 0)],
            vec![det_xyxy(0.0, 20.0, 12.0, 50.0, 0.94, 0)],
            vec![],
            vec![],
        ],
        &[full, full, zoom, zoom],
        [160, 96],
        0.55,
        3,
        16,
    )
    .unwrap();
    assert!(border_fused.len() == 1 && (border_fused[0].score - 0.95).abs() < 1e-6);

    let cls_sep = fuse_tta_views(
        &[vec![det_xyxy(20.0, 20.0, 60.0, 60.0, 0.80, 0)], vec![det_xyxy(20.0, 20.0, 60.0, 60.0, 0.80, 1)]],
        [160, 96],
        0.55,
        1,
        32,
    )
    .unwrap();
    assert_eq!((cls_sep.len(), cls_sep[0].class, cls_sep[1].class), (2, 0, 1));

    for bad_det in [
        det_xyxy(0.0, 0.0, 10.0, 10.0, 1.5, 0),
        det_xyxy(f32::NAN, 0.0, 10.0, 10.0, 0.5, 0),
        det_xyxy(0.0, 0.0, 10.0, 10.0, f32::INFINITY, 0),
        det_xyxy(0.0, 0.0, 10.0, 10.0, -0.1, 0),
    ] {
        assert!(fuse_tta_views(&[vec![bad_det]], [64, 64], 0.55, 1, 10).is_err());
    }
    assert!(
        unmap_view_detection(
            det_xyxy(0.0, f32::NEG_INFINITY, 10.0, 10.0, 0.5, 0),
            TtaCropRect::full(64, 64),
            [32, 32],
            [64, 64],
            false,
            None
        )
        .is_err()
    );
}

#[test]
fn end_to_end_pixel_and_latent_models_deterministic_repeatability() {
    let nms = NmsConfig { conf: 0.001, max_det: 20, ..NmsConfig::default() };

    let pixel_model = make_tiny_model(WorldActionConfig::Discrete { num_actions: 4 }, 2, 0, true, 31);
    let img_px = make_test_image(80, 48, 11);
    let cfg = OmniTtaConfig::default();
    let run1 = detect_image_tta(&pixel_model, &img_px, &nms, 0.25, &cfg).unwrap();
    assert_eq!(run1, detect_image_tta(&pixel_model, &img_px, &nms, 0.25, &cfg).unwrap());
    assert!(run1.num_views == 4 && run1.image_size == [80, 48] && !run1.detections.is_empty());
    assert_sorted_and_bounded(&run1.detections, 80, 48, "pixel_tta");

    let latent = make_tiny_latent_model(41);
    let img_native = make_test_image(128, 128, 2);
    let direct_lat = clip_and_sort_dets(
        latent.detect_image(&img_native, &nms, 0.25).unwrap(),
        128.0,
        128.0,
        Some(nms.max_det),
    );
    let single_lat =
        detect_image_tta(&latent, &img_native, &nms, 0.25, &OmniTtaConfig::single_view()).unwrap();
    assert_eq!(
        (single_lat.num_views, single_lat.image_size, &single_lat.detections),
        (1, [128, 128], &direct_lat)
    );
    assert_sorted_and_bounded(&single_lat.detections, 128, 128, "latent_single_view");

    let img_non_native = make_test_image(160, 96, 6);
    let lat_a = detect_image_tta(&latent, &img_non_native, &nms, 0.25, &OmniTtaConfig::flip_only()).unwrap();
    assert_eq!(
        lat_a,
        detect_image_tta(&latent, &img_non_native, &nms, 0.25, &OmniTtaConfig::flip_only()).unwrap()
    );
    assert!(lat_a.num_views == 2 && lat_a.image_size == [160, 96] && !lat_a.detections.is_empty());
    assert_sorted_and_bounded(&lat_a.detections, 160, 96, "latent_tta");
}

#[test]
fn config_serde_and_validation_errors() {
    let def = OmniTtaConfig::default();
    assert!(
        def.flip_lr
            && def.crop_scales == vec![1.0, 0.85]
            && def.fusion_iou == 0.55
            && def.min_view_votes == 1
            && def.flip_class_map.is_none()
    );
    assert_eq!(serde_json::from_str::<OmniTtaConfig>("{}").unwrap(), def);
    assert_json_omits_and_roundtrips(&def, &[]);

    let model = make_tiny_model(WorldActionConfig::Discrete { num_actions: 4 }, 2, 0, false, 53);
    let img = make_test_image(32, 32, 1);
    let nms = NmsConfig::default();

    for bad_scales in
        [vec![], vec![0.25], vec![0.1], vec![-0.5], vec![1.01], vec![f32::NAN], vec![f32::INFINITY]]
    {
        let cfg = OmniTtaConfig::default().with_crop_scales(bad_scales);
        assert!(cfg.validate().is_err() && detect_image_tta(&model, &img, &nms, 0.0, &cfg).is_err());
    }
    for bad_iou in [0.0, -0.2, 1.1, f32::NAN, f32::INFINITY] {
        let cfg = OmniTtaConfig::default().with_fusion_iou(bad_iou);
        assert!(cfg.validate().is_err() && detect_image_tta(&model, &img, &nms, 0.0, &cfg).is_err());
    }
    assert!(OmniTtaConfig::default().with_min_view_votes(0).validate().is_err());
    assert!(OmniTtaConfig::single_view().with_min_view_votes(2).validate().is_err());
    assert!(
        detect_image_tta(
            &model,
            &img,
            &nms,
            0.0,
            &OmniTtaConfig::default()
                .with_flip_lr(false)
                .with_crop_scales(vec![1.0, 1.0])
                .with_min_view_votes(2)
        )
        .is_err()
    );

    for bad_map in [vec![], vec![0, 1], vec![0, 1, 2, 3], vec![0, 1, 3], vec![0, 0, 2], vec![1, 2, 0]] {
        assert!(
            detect_image_tta(
                &model,
                &img,
                &nms,
                0.0,
                &OmniTtaConfig::flip_only().with_flip_class_map(Some(bad_map))
            )
            .is_err()
        );
    }
    for bad_map in [&[99u32, 0][..], &[1, 2, 0][..]] {
        assert!(
            unmap_view_detection(
                det_xyxy(2.0, 2.0, 10.0, 10.0, 0.5, 0),
                TtaCropRect::full(32, 32),
                [32, 32],
                [32, 32],
                true,
                Some(bad_map)
            )
            .is_err()
        );
    }
    for bad_alpha in [-0.01, 1.01, f32::NAN, f32::INFINITY] {
        assert!(detect_image_tta(&model, &img, &nms, bad_alpha, &OmniTtaConfig::single_view()).is_err());
    }
    for bad_nms in [
        NmsConfig { conf: f32::NAN, ..NmsConfig::default() },
        NmsConfig::default().with_per_class_conf([(0, f32::NAN)].into()),
    ] {
        assert!(detect_image_tta(&model, &img, &bad_nms, 0.0, &OmniTtaConfig::single_view()).is_err());
    }

    let pcc_nms = NmsConfig { conf: 0.999, max_det: 24, ..NmsConfig::default() }
        .with_per_class_conf([(0, 0.001), (1, 0.999), (2, 0.999)].into());
    let pcc_out = detect_image_tta(
        &model,
        &make_test_image(37, 25, 11),
        &pcc_nms,
        0.0,
        &OmniTtaConfig::flip_only().with_flip_class_map(Some(vec![1, 0, 2])),
    )
    .unwrap();
    assert!(!pcc_out.detections.is_empty() && pcc_out.detections.iter().all(|d| d.class == 0));
    assert_sorted_and_bounded(&pcc_out.detections, 37, 25, "odd_pcc_flip");

    let thin_out = detect_image_tta(
        &model,
        &make_test_image(1, 32, 3),
        &NmsConfig { conf: 0.001, max_det: 16, ..Default::default() },
        0.0,
        &OmniTtaConfig::default(),
    )
    .unwrap();
    assert_sorted_and_bounded(&thin_out.detections, 1, 32, "thin_1px");

    for bad_img in &invalid_test_images(32) {
        assert!(detect_image_tta(&model, bad_img, &nms, 0.0, &OmniTtaConfig::single_view()).is_err());
    }
    let unwrapped_latent = new_model(tiny_disc_cfg([128, 128], 3, 2, 4).with_latent(4, 4), 99);
    assert!(detect_image_tta(&unwrapped_latent, &img, &nms, 0.0, &OmniTtaConfig::single_view()).is_err());
}

#[test]
fn gpu_f32_and_f16_tta_runs_cleanly_and_replays_vision_plans() {
    let Some(dev) = gpu() else { return };
    let _lock = gpu_plan_lock();
    let mut model = clone_eval_on(
        &make_tiny_model(WorldActionConfig::Discrete { num_actions: 4 }, 2, 0, true, 67),
        dev,
        DType::F32,
    );
    let img = make_test_image(64, 48, 5);
    let nms = NmsConfig { conf: 0.05, max_det: 24, ..NmsConfig::default() };
    let cfg = OmniTtaConfig::default();

    let out = detect_image_tta(&model, &img, &nms, 0.25, &cfg).unwrap();
    assert!(out.num_views == 4 && model.vision_plan_replays() > 0);
    assert_sorted_and_bounded(&out.detections, 64, 48, "gpu_f32_tta");

    if folo_core::backend::computes_f16(dev) {
        model.to_dtype(DType::F16).unwrap();
        let out_f16 = detect_image_tta(&model, &img, &nms, 0.25, &cfg).unwrap();
        assert_eq!(out_f16.num_views, 4);
        assert_sorted_and_bounded(&out_f16.detections, 64, 48, "gpu_f16_tta");
    }
}
