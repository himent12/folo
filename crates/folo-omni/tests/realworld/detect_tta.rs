//! Integration tests for multi-scale and horizontal-flip Test-Time Augmentation
//! (`folo_omni::detect_image_tta`, `OmniTtaConfig`, `OmniTtaOutput`).

use crate::common::{prelude::*, *};
use folo_omni::engine::tta::{
    TtaCropRect, centered_crop_rect, cmp_detection_desc, fuse_tta_views, fuse_tta_views_with_crops,
    unmap_view_detection,
};

fn assert_sorted_and_bounded(dets: &[Detection], img_w: u32, img_h: u32, label: &str) {
    assert_dets_in_bounds(dets, img_w, img_h, label);
    for (i, d) in dets.iter().enumerate() {
        assert!(d.score > 0.0 && (i == 0 || cmp_detection_desc(&dets[i - 1], d).is_le()), "{label}[{i}]");
    }
}

#[test]
fn single_view_flip_crop_unmapping_and_wbf_consensus() {
    let model = make_tiny_model(disc_act(4), 2, 0, false, 7);
    let img = make_test_image(32, 32, 3);
    let nms = NmsConfig { conf: 0.001, max_det: 32, ..NmsConfig::default() };

    let direct =
        clip_and_sort_dets(model.detect_image(&img, &nms, 0.25).unwrap(), 32.0, 32.0, Some(nms.max_det));
    let tta = detect_image_tta(&model, &img, &nms, 0.25, &OmniTtaConfig::single_view()).unwrap();
    assert!(
        !direct.is_empty() && tta.num_views == 1 && tta.image_size == [32, 32] && tta.detections == direct
    );

    let border_model = make_tiny_model(disc_act(4), 2, 0, false, 77);
    for lvl in &border_model.detect_head.levels {
        if let Some(bias) = &lvl.box_branch.out.bias {
            let mut vals = vec![-6.0f32; bias.numel()];
            for side in 0..4 {
                vals[side * 16 + 15] = 8.0;
            }
            copy_no_grad(bias, &t_f32(&vals, bias.dims()));
        }
        if let Some(bias) = &lvl.cls_branch.out.bias {
            copy_no_grad(bias, &Tensor::full(bias.dims(), 0.5));
        }
    }
    assert!(
        border_model
            .detect_image(&img, &nms, 0.0)
            .unwrap()
            .iter()
            .any(|d| d.bbox.x1 < 0.0 || d.bbox.y1 < 0.0 || d.bbox.x2 > 32.0 || d.bbox.y2 > 32.0)
    );
    let clipped = detect_image_tta(&border_model, &img, &nms, 0.0, &OmniTtaConfig::single_view()).unwrap();
    assert!(!clipped.detections.is_empty());
    assert_sorted_and_bounded(&clipped.detections, 32, 32, "border");

    let flip_map = [1u32, 0, 2];
    for (d, want_box, want_cls) in [
        (det_xyxy(24.0, 5.0, 30.0, 17.0, 0.82, 1), Xyxy::new(6.0, 10.0, 24.0, 34.0), 0),
        (det_xyxy(2.0, 10.0, 10.0, 28.0, 0.77, 0), Xyxy::new(66.0, 20.0, 90.0, 56.0), 1),
        (det_xyxy(10.0, 8.0, 18.0, 20.0, 0.65, 2), Xyxy::new(42.0, 16.0, 66.0, 40.0), 2),
    ] {
        let u = unmap_view_detection(d, TtaCropRect::full(96, 64), [32, 32], [96, 64], true, Some(&flip_map))
            .unwrap()
            .unwrap();
        assert_box_close(u.bbox, want_box, 1e-5, "flip");
        assert_eq!(u.class, want_cls);
    }

    let cls_nms = NmsConfig { conf: 0.001, max_det: 24, classes: Some(vec![0, 2]), ..NmsConfig::default() };
    let flip_out = detect_image_tta(
        &model,
        &make_test_image(96, 64, 5),
        &cls_nms,
        0.0,
        &OmniTtaConfig::flip_only().with_flip_class_map(Some(flip_map.to_vec())),
    )
    .unwrap();
    assert!(
        flip_out.num_views == 2
            && !flip_out.detections.is_empty()
            && flip_out.detections.iter().all(|d| d.class == 0 || d.class == 2)
    );
    assert_sorted_and_bounded(&flip_out.detections, 96, 64, "flip_e2e");

    let crop = centered_crop_rect(160, 96, 0.75).unwrap();
    assert_eq!(crop, TtaCropRect { x: 20, y: 12, width: 120, height: 72 });
    for (d, flip) in
        [(det_xyxy(8.0, 8.0, 16.0, 16.0, 0.9, 0), false), (det_xyxy(16.0, 8.0, 24.0, 16.0, 0.9, 0), true)]
    {
        assert_box_close(
            unmap_view_detection(d, crop, [32, 32], [160, 96], flip, None).unwrap().unwrap().bbox,
            Xyxy::new(50.0, 30.0, 80.0, 48.0),
            1e-5,
            "crop",
        );
    }
    let out = detect_image_tta(&model, &make_test_image(160, 96, 9), &nms, 0.25, &OmniTtaConfig::default())
        .unwrap();
    assert!(out.num_views == 4 && out.image_size == [160, 96] && !out.detections.is_empty());
    assert_sorted_and_bounded(&out.detections, 160, 96, "crop_e2e");

    let v0 = vec![det_xyxy(10.0, 10.0, 50.0, 50.0, 0.70, 0), det_xyxy(100.0, 20.0, 130.0, 50.0, 0.90, 0)];
    let v1 = vec![det_xyxy(12.0, 10.0, 52.0, 50.0, 0.60, 0)];
    let fuse = |vs: &[Vec<Detection>], votes| fuse_tta_views(vs, [160, 96], 0.55, votes, 32).unwrap();
    let fused = fuse(&[v0.clone(), v1.clone()], 1);
    assert!(fused.len() == 2 && (fused[0].score - 0.65).abs() < 1e-6 && (fused[1].score - 0.45).abs() < 1e-6);
    assert_box_close(
        fused[0].bbox,
        Xyxy::new((0.70 * 10.0 + 0.60 * 12.0) / 1.30, 10.0, (0.70 * 50.0 + 0.60 * 52.0) / 1.30, 50.0),
        1e-5,
        "wbf",
    );
    assert_eq!(fused, fuse(&[vec![v0[1], v0[0]], v1.clone()], 1));
    assert_eq!(fuse(&[v0, v1], 2), vec![fused[0]]);

    let dup = vec![det_xyxy(10.0, 10.0, 50.0, 50.0, 0.80, 0), det_xyxy(15.0, 10.0, 55.0, 50.0, 0.70, 0)];
    assert!(fuse(&[dup.clone(), vec![]], 2).is_empty());
    let sv = fuse(&[dup, vec![]], 1);
    assert!(sv.len() == 1 && (sv[0].score - 0.40).abs() < 1e-6);
    assert_box_close(sv[0].bbox, Xyxy::new(10.0, 10.0, 50.0, 50.0), 1e-6, "same-view dup");

    let (full, zoom) = (TtaCropRect::full(160, 96), centered_crop_rect(160, 96, 0.85).unwrap());
    let bf = fuse_tta_views_with_crops(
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
    assert!(bf.len() == 1 && (bf[0].score - 0.95).abs() < 1e-6);
    assert_eq!(
        fuse(
            &[
                vec![det_xyxy(20.0, 20.0, 60.0, 60.0, 0.80, 0)],
                vec![det_xyxy(20.0, 20.0, 60.0, 60.0, 0.80, 1)]
            ],
            1
        )
        .len(),
        2
    );
    assert!(
        fuse_tta_views(&[vec![det_xyxy(f32::NAN, 0.0, 10.0, 10.0, 0.5, 0)]], [64, 64], 0.55, 1, 10).is_err()
            && unmap_view_detection(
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
fn pixel_latent_repeatability_and_config_validation() {
    let nms = NmsConfig { conf: 0.001, max_det: 20, ..NmsConfig::default() };
    let def = OmniTtaConfig::default();
    assert_eq!(serde_json::from_str::<OmniTtaConfig>("{}").unwrap(), def);
    assert_json_omits_and_roundtrips(&def, &[]);

    let pixel_model = make_tiny_model(disc_act(4), 2, 0, true, 31);
    let img_px = make_test_image(80, 48, 11);
    let r1 = detect_image_tta(&pixel_model, &img_px, &nms, 0.25, &def).unwrap();
    assert_eq!(r1, detect_image_tta(&pixel_model, &img_px, &nms, 0.25, &def).unwrap());
    assert_sorted_and_bounded(&r1.detections, 80, 48, "pixel_tta");

    let latent = make_tiny_latent_model(41);
    let img_128 = make_test_image(128, 128, 2);
    let direct_lat = clip_and_sort_dets(
        latent.detect_image(&img_128, &nms, 0.25).unwrap(),
        128.0,
        128.0,
        Some(nms.max_det),
    );
    let single_lat = detect_image_tta(&latent, &img_128, &nms, 0.25, &OmniTtaConfig::single_view()).unwrap();
    assert_eq!(
        (single_lat.num_views, single_lat.image_size, &single_lat.detections),
        (1, [128, 128], &direct_lat)
    );
    let lat_a =
        detect_image_tta(&latent, &make_test_image(160, 96, 6), &nms, 0.25, &OmniTtaConfig::flip_only())
            .unwrap();
    assert!(lat_a.num_views == 2 && !lat_a.detections.is_empty());
    assert_sorted_and_bounded(&lat_a.detections, 160, 96, "latent_tta");

    let img = make_test_image(32, 32, 1);
    assert!(
        detect_image_tta(&pixel_model, &img, &nms, f32::NAN, &OmniTtaConfig::single_view()).is_err()
            && detect_image_tta(
                &pixel_model,
                &invalid_test_images(32)[0],
                &nms,
                0.0,
                &OmniTtaConfig::single_view()
            )
            .is_err()
            && detect_image_tta(
                &new_model(tiny_disc_cfg([128, 128], 3, 2, 4).with_latent(4, 4), 99),
                &img,
                &nms,
                0.0,
                &OmniTtaConfig::single_view()
            )
            .is_err()
    );

    let pcc_nms = NmsConfig { conf: 0.999, max_det: 24, ..Default::default() }
        .with_per_class_conf([(0, 0.001), (1, 0.999), (2, 0.999)].into());
    let pcc_out = detect_image_tta(
        &pixel_model,
        &make_test_image(37, 25, 11),
        &pcc_nms,
        0.0,
        &OmniTtaConfig::flip_only().with_flip_class_map(Some(vec![1, 0, 2])),
    )
    .unwrap();
    assert!(!pcc_out.detections.is_empty() && pcc_out.detections.iter().all(|d| d.class == 0));
    assert_sorted_and_bounded(&pcc_out.detections, 37, 25, "odd_pcc_flip");
    let thin = detect_image_tta(&pixel_model, &make_test_image(1, 32, 3), &nms, 0.0, &def).unwrap();
    assert_sorted_and_bounded(&thin.detections, 1, 32, "thin_1px");
}

#[test]
fn gpu_f32_and_f16_tta_runs_cleanly_and_replays_vision_plans() {
    let Some(dev) = gpu() else { return };
    let _lock = gpu_plan_lock();
    let mut model = clone_eval_on(&make_tiny_model(disc_act(4), 2, 0, true, 67), dev, DType::F32);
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
