//! Integration tests for multi-scale and horizontal-flip Test-Time Augmentation
//! (`folo_omni::detect_image_tta`, `OmniTtaConfig`, `OmniTtaOutput`).

use crate::common;

use common::{make_test_image, make_tiny_latent_model, make_tiny_model};
use folo_core::rng::Rng;
use folo_core::{DType, Tensor, no_grad};
use folo_data::Image;
use folo_nn::Module;
use folo_omni::engine::tta::{
    TtaCropRect, centered_crop_rect, cmp_detection_desc, fuse_tta_views, fuse_tta_views_with_crops,
    unmap_view_detection,
};
use folo_omni::{FoloOmniModel, OmniModelConfig, OmniScale, OmniTtaConfig, detect_image_tta};
use folo_vision::boxes::Xyxy;
use folo_vision::nms::{Detection, NmsConfig};
use folo_world::WorldActionConfig;

fn det(x1: f32, y1: f32, x2: f32, y2: f32, score: f32, class: u32) -> Detection {
    Detection { bbox: Xyxy::new(x1, y1, x2, y2), score, class }
}

fn assert_box_close(got: Xyxy, want: Xyxy, eps: f32, label: &str) {
    assert!(
        (got.x1 - want.x1).abs() <= eps
            && (got.y1 - want.y1).abs() <= eps
            && (got.x2 - want.x2).abs() <= eps
            && (got.y2 - want.y2).abs() <= eps,
        "{label}: got {got:?}, want {want:?} (eps={eps})"
    );
}

fn assert_sorted_and_bounded(dets: &[Detection], img_w: u32, img_h: u32, label: &str) {
    let (fw, fh) = (img_w as f32, img_h as f32);
    for (i, d) in dets.iter().enumerate() {
        assert!(
            d.score.is_finite() && d.score > 0.0 && d.score <= 1.0,
            "{label}[{i}]: bad score {}",
            d.score
        );
        assert!(
            d.bbox.x1.is_finite() && d.bbox.y1.is_finite() && d.bbox.x2.is_finite() && d.bbox.y2.is_finite(),
            "{label}[{i}]: non-finite bbox {:?}",
            d.bbox
        );
        assert!(
            d.bbox.x1 >= 0.0 && d.bbox.y1 >= 0.0 && d.bbox.x2 <= fw && d.bbox.y2 <= fh,
            "{label}[{i}]: bbox {:?} outside [0, {fw}] x [0, {fh}]",
            d.bbox
        );
        assert!(d.bbox.x2 > d.bbox.x1 && d.bbox.y2 > d.bbox.y1, "{label}[{i}]: degenerate bbox {:?}", d.bbox);
        if i > 0 {
            assert!(
                cmp_detection_desc(&dets[i - 1], d).is_le(),
                "{label}: out of deterministic order at {i}: {:?} vs {:?}",
                dets[i - 1],
                d
            );
        }
    }
}

#[test]
fn single_view_fast_path_matches_detect_image_on_native_resolution() {
    let model = make_tiny_model(WorldActionConfig::Discrete { num_actions: 4 }, 2, 0, false, 7);
    let img = make_test_image(32, 32, 3);
    let nms = NmsConfig { conf: 0.001, max_det: 32, ..NmsConfig::default() };

    let mut direct: Vec<Detection> = model
        .detect_image(&img, &nms, 0.25)
        .expect("direct detect_image")
        .into_iter()
        .filter_map(|d| {
            let c = d.bbox.clip(32.0, 32.0);
            (c.x2 > c.x1 && c.y2 > c.y1).then_some(Detection { bbox: c, ..d })
        })
        .collect();
    assert!(!direct.is_empty(), "expected non-empty detections on TinyTest model");
    direct.sort_unstable_by(cmp_detection_desc);
    direct.truncate(nms.max_det);

    let tta = detect_image_tta(&model, &img, &nms, 0.25, &OmniTtaConfig::single_view())
        .expect("single-view detect_image_tta");
    assert_eq!(tta.num_views, 1);
    assert_eq!(tta.image_size, [32, 32]);
    assert_sorted_and_bounded(&tta.detections, 32, 32, "native_single_view");
    assert_eq!(tta.detections, direct);

    // Native border-box regression: push box DFL logits so raw DFL decode emits out-of-frame
    // boxes on a 32x32 image, and verify single-view TTA strictly clips them to [0, 32] x [0, 32].
    let border_model = make_tiny_model(WorldActionConfig::Discrete { num_actions: 4 }, 2, 0, false, 77);
    {
        let _ng = no_grad();
        for lvl in &border_model.detect_head.levels {
            if let Some(bias) = &lvl.box_branch.out.bias {
                let mut vals = vec![-6.0f32; bias.numel()];
                for side in 0..4 {
                    vals[side * 16 + 15] = 8.0; // max DFL bin => extends beyond image borders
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
        raw_border.iter().any(|d| d.bbox.x1 < 0.0 || d.bbox.y1 < 0.0 || d.bbox.x2 > 32.0 || d.bbox.y2 > 32.0),
        "test setup must produce an unclamped raw border box"
    );
    let clipped_tta =
        detect_image_tta(&border_model, &img, &nms, 0.0, &OmniTtaConfig::single_view()).unwrap();
    assert!(!clipped_tta.detections.is_empty());
    assert_sorted_and_bounded(&clipped_tta.detections, 32, 32, "native_border_clipped");
}

#[test]
fn horizontal_flip_unmapping_asymmetric_boxes_and_class_remap() {
    // Non-square 96x64 image with explicitly asymmetric left-side vs right-side boxes.
    let img_size = [96u32, 64u32];
    let view_size = [32u32, 32u32];
    let full = TtaCropRect::full(96, 64);
    let flip_map = [1u32, 0u32, 2u32]; // class 0 (left_arrow) <-> class 1 (right_arrow), class 2 invariant

    // Original left-side object at [6, 10, 24, 34] (class 0):
    // In 32x32 view: x in [2, 8], y in [5, 17].
    // In flipped 32x32 view: x in [24, 30], y in [5, 17], appears as class 1.
    let flipped_left = det(24.0, 5.0, 30.0, 17.0, 0.82, 1);
    let unmapped_left = unmap_view_detection(flipped_left, full, view_size, img_size, true, Some(&flip_map))
        .expect("unmap left")
        .expect("valid left box");
    assert_box_close(unmapped_left.bbox, Xyxy::new(6.0, 10.0, 24.0, 34.0), 1e-5, "asymmetric left");
    assert_eq!(unmapped_left.class, 0, "flipped class 1 must remap back to class 0");
    assert_eq!(unmapped_left.score, 0.82);

    // Original right-side object at [66, 20, 90, 56] (class 1):
    // In 32x32 view: x in [22, 30], y in [10, 28].
    // In flipped 32x32 view: x in [2, 10], y in [10, 28], appears as class 0.
    let flipped_right = det(2.0, 10.0, 10.0, 28.0, 0.77, 0);
    let unmapped_right =
        unmap_view_detection(flipped_right, full, view_size, img_size, true, Some(&flip_map))
            .expect("unmap right")
            .expect("valid right box");
    assert_box_close(unmapped_right.bbox, Xyxy::new(66.0, 20.0, 90.0, 56.0), 1e-5, "asymmetric right");
    assert_eq!(unmapped_right.class, 1, "flipped class 0 must remap back to class 1");

    // Invariant class 2 stays class 2; without flip_class_map, class ID is preserved.
    let flipped_neutral = det(10.0, 8.0, 18.0, 20.0, 0.65, 2);
    let unmapped_neutral =
        unmap_view_detection(flipped_neutral, full, view_size, img_size, true, Some(&flip_map))
            .expect("unmap neutral")
            .expect("valid neutral box");
    assert_eq!(unmapped_neutral.class, 2);
    assert_box_close(unmapped_neutral.bbox, Xyxy::new(42.0, 16.0, 66.0, 40.0), 1e-5, "neutral");

    let unmapped_no_map = unmap_view_detection(flipped_left, full, view_size, img_size, true, None)
        .expect("unmap without class map")
        .expect("valid box");
    assert_eq!(unmapped_no_map.class, 1);

    // End-to-end flip TTA with flip_class_map on non-square 96x64 image (including class filter).
    let model = make_tiny_model(WorldActionConfig::Discrete { num_actions: 4 }, 2, 0, false, 19);
    let img = make_test_image(96, 64, 5);
    let nms = NmsConfig { conf: 0.001, max_det: 24, classes: Some(vec![0, 2]), ..NmsConfig::default() };
    let cfg = OmniTtaConfig::flip_only().with_flip_class_map(Some(flip_map.to_vec()));
    let out = detect_image_tta(&model, &img, &nms, 0.0, &cfg).expect("flip TTA with class map");
    assert_eq!(out.num_views, 2);
    assert_eq!(out.image_size, [96, 64]);
    assert!(!out.detections.is_empty());
    assert!(out.detections.iter().all(|d| d.class == 0 || d.class == 2));
    assert_sorted_and_bounded(&out.detections, 96, 64, "flip_class_map_e2e");
}

#[test]
fn multi_scale_centered_crop_unmapping_exact_on_landscape_and_portrait() {
    // Landscape 160x96 at scale 0.75 => crop 120x72 centered at (20, 12).
    let land_crop = centered_crop_rect(160, 96, 0.75).expect("landscape crop");
    assert_eq!(land_crop, TtaCropRect { x: 20, y: 12, width: 120, height: 72 });
    // Box in 32x32 view: [8, 8, 16, 16] => offset + [8*3.75, 8*2.25, 16*3.75, 16*2.25] = [50, 30, 80, 48].
    let d_land = det(8.0, 8.0, 16.0, 16.0, 0.9, 0);
    let u_land = unmap_view_detection(d_land, land_crop, [32, 32], [160, 96], false, None)
        .expect("unmap landscape")
        .expect("valid landscape box");
    assert_box_close(u_land.bbox, Xyxy::new(50.0, 30.0, 80.0, 48.0), 1e-5, "landscape unflipped");
    // Same object in flipped 32x32 view of that crop: x in [32-16, 32-8] = [16, 24].
    let d_land_flip = det(16.0, 8.0, 24.0, 16.0, 0.9, 0);
    let u_land_flip = unmap_view_detection(d_land_flip, land_crop, [32, 32], [160, 96], true, None)
        .expect("unmap landscape flipped")
        .expect("valid landscape flipped box");
    assert_box_close(u_land_flip.bbox, Xyxy::new(50.0, 30.0, 80.0, 48.0), 1e-5, "landscape flipped");

    // Portrait 96x160 at scale 0.75 => crop 72x120 centered at (12, 20).
    let port_crop = centered_crop_rect(96, 160, 0.75).expect("portrait crop");
    assert_eq!(port_crop, TtaCropRect { x: 12, y: 20, width: 72, height: 120 });
    // Box in 32x32 view: [4, 16, 12, 24] => [12 + 4*2.25, 20 + 16*3.75, 12 + 12*2.25, 20 + 24*3.75] = [21, 80, 39, 110].
    let d_port = det(4.0, 16.0, 12.0, 24.0, 0.85, 2);
    let u_port = unmap_view_detection(d_port, port_crop, [32, 32], [96, 160], false, None)
        .expect("unmap portrait")
        .expect("valid portrait box");
    assert_box_close(u_port.bbox, Xyxy::new(21.0, 80.0, 39.0, 110.0), 1e-5, "portrait unflipped");
    // Flipped portrait crop: x in [32-12, 32-4] = [20, 28].
    let d_port_flip = det(20.0, 16.0, 28.0, 24.0, 0.85, 2);
    let u_port_flip = unmap_view_detection(d_port_flip, port_crop, [32, 32], [96, 160], true, None)
        .expect("unmap portrait flipped")
        .expect("valid portrait flipped box");
    assert_box_close(u_port_flip.bbox, Xyxy::new(21.0, 80.0, 39.0, 110.0), 1e-5, "portrait flipped");

    // End-to-end multi-scale TTA on both 160x96 landscape and 96x160 portrait images.
    let model = make_tiny_model(WorldActionConfig::Discrete { num_actions: 4 }, 2, 0, false, 23);
    let nms = NmsConfig { conf: 0.001, max_det: 24, ..NmsConfig::default() };
    let cfg = OmniTtaConfig::default(); // flip_lr=true, crop_scales=[1.0, 0.85] => 4 views
    for (w, h, label) in [(160u32, 96u32, "landscape_e2e"), (96u32, 160u32, "portrait_e2e")] {
        let img = make_test_image(w, h, 9);
        let out = detect_image_tta(&model, &img, &nms, 0.25, &cfg).expect(label);
        assert_eq!(out.num_views, 4);
        assert_eq!(out.image_size, [w, h]);
        assert!(!out.detections.is_empty());
        assert_sorted_and_bounded(&out.detections, w, h, label);
    }
}

#[test]
fn cross_view_wbf_ranks_consensus_above_single_view_fp_and_enforces_min_votes() {
    // View 0 sees a real box (0.70) and a high-confidence false positive (0.90).
    // View 1 confirms the real box (0.60) slightly shifted, and does NOT see the false positive.
    let v0 = vec![det(10.0, 10.0, 50.0, 50.0, 0.70, 0), det(100.0, 20.0, 130.0, 50.0, 0.90, 0)];
    let v1 = vec![det(12.0, 10.0, 52.0, 50.0, 0.60, 0)];

    // min_view_votes = 1: consensus box score = (0.70 + 0.60)/2 = 0.65 > FP score = 0.90/2 = 0.45.
    let fused = fuse_tta_views(&[v0.clone(), v1.clone()], [160, 96], 0.55, 1, 32).expect("wbf v1");
    assert_eq!(fused.len(), 2);
    assert!((fused[0].score - 0.65).abs() < 1e-6, "expected 0.65, got {}", fused[0].score);
    assert!((fused[1].score - 0.45).abs() < 1e-6, "expected 0.45, got {}", fused[1].score);
    let expected_x1 = (0.70 * 10.0 + 0.60 * 12.0) / 1.30;
    let expected_x2 = (0.70 * 50.0 + 0.60 * 52.0) / 1.30;
    assert_box_close(fused[0].bbox, Xyxy::new(expected_x1, 10.0, expected_x2, 50.0), 1e-5, "wbf box");

    // Input detection order independence within views.
    let v0_rev = vec![v0[1], v0[0]];
    let fused_rev = fuse_tta_views(&[v0_rev, v1.clone()], [160, 96], 0.55, 1, 32).expect("wbf rev");
    assert_eq!(fused, fused_rev);

    // min_view_votes = 2: cleanly filters out single-view false positive.
    let voted = fuse_tta_views(&[v0, v1], [160, 96], 0.55, 2, 32).expect("wbf v2");
    assert_eq!(voted.len(), 1);
    assert_eq!(voted[0], fused[0]);

    // Duplicate overlapping boxes from the SAME single view cannot spoof 2 view votes,
    // exceed 1.0, or double-weight cluster geometry.
    let same_view_dup = vec![det(10.0, 10.0, 50.0, 50.0, 0.80, 0), det(15.0, 10.0, 55.0, 50.0, 0.70, 0)];
    let no_spoof =
        fuse_tta_views(&[same_view_dup.clone(), vec![]], [160, 96], 0.55, 2, 32).expect("no spoof");
    assert!(no_spoof.is_empty(), "two overlapping boxes in one view must count as 1 view vote");
    let single_vote = fuse_tta_views(&[same_view_dup, vec![]], [160, 96], 0.55, 1, 32).expect("single vote");
    assert_eq!(single_vote.len(), 1);
    assert!((single_vote[0].score - 0.40).abs() < 1e-6, "best score per view: 0.80 / 2 = 0.40");
    assert_box_close(
        single_vote[0].bbox,
        Xyxy::new(10.0, 10.0, 50.0, 50.0),
        1e-6,
        "same-view duplicate must not shift highest-scoring box geometry",
    );

    // Identical boxes across views stay exact even at fusion_iou = 1.0.
    let exact_box = det(12.25, 8.5, 44.75, 40.25, 0.82, 1);
    let fused_exact =
        fuse_tta_views(&[vec![exact_box], vec![exact_box]], [160, 96], 1.0, 2, 16).expect("iou=1.0");
    assert_eq!(fused_exact.len(), 1);
    assert_eq!(fused_exact[0].bbox, exact_box.bbox);

    // Crop-visibility-aware border calibration & min_view_votes survival:
    // Full frame 160x96 (views 0, 1) + 0.85 centered crop [12, 7, 136x82] (views 2, 3).
    // Border object [0, 20, 12, 50] is completely outside views 2 and 3.
    let full = TtaCropRect::full(160, 96);
    let zoom = centered_crop_rect(160, 96, 0.85).unwrap();
    let border_v0 = vec![det(0.0, 20.0, 12.0, 50.0, 0.96, 0)];
    let border_v1 = vec![det(0.0, 20.0, 12.0, 50.0, 0.94, 0)];
    let border_fused = fuse_tta_views_with_crops(
        &[border_v0, border_v1, vec![], vec![]],
        &[full, full, zoom, zoom],
        [160, 96],
        0.55,
        3, // exceeds the 2 full-frame views, yet border object is covered by 2 views -> survives!
        16,
    )
    .expect("border crop-aware WBF");
    assert_eq!(border_fused.len(), 1, "border object must survive min_view_votes=3 under 0.85 zoom");
    assert!(
        (border_fused[0].score - 0.95).abs() < 1e-6,
        "border score must normalize by 2 visible views (0.95), got {}",
        border_fused[0].score
    );

    // Scores > 1.0 are rejected cleanly.
    assert!(fuse_tta_views(&[vec![det(0.0, 0.0, 10.0, 10.0, 1.5, 0)]], [64, 64], 0.55, 1, 10).is_err());

    // Class-aware: identical coordinates of different classes never fuse.
    let c0 = vec![det(20.0, 20.0, 60.0, 60.0, 0.80, 0)];
    let c1 = vec![det(20.0, 20.0, 60.0, 60.0, 0.80, 1)];
    let cls_sep = fuse_tta_views(&[c0, c1], [160, 96], 0.55, 1, 32).expect("class sep");
    assert_eq!(cls_sep.len(), 2);
    assert_eq!((cls_sep[0].class, cls_sep[1].class), (0, 1), "deterministic tie-break by class asc");

    // Non-finite detections are strictly rejected.
    assert!(fuse_tta_views(&[vec![det(f32::NAN, 0.0, 10.0, 10.0, 0.5, 0)]], [64, 64], 0.55, 1, 10).is_err());
    assert!(
        fuse_tta_views(&[vec![det(0.0, 0.0, 10.0, 10.0, f32::INFINITY, 0)]], [64, 64], 0.55, 1, 10).is_err()
    );
    assert!(fuse_tta_views(&[vec![det(0.0, 0.0, 10.0, 10.0, -0.1, 0)]], [64, 64], 0.55, 1, 10).is_err());
    assert!(
        unmap_view_detection(
            det(0.0, f32::NEG_INFINITY, 10.0, 10.0, 0.5, 0),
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

    // Pixel-space FoloOmniModel: multi-scale + flip deterministic repeatability.
    let pixel_model = make_tiny_model(WorldActionConfig::Discrete { num_actions: 4 }, 2, 0, true, 31);
    let img_px = make_test_image(80, 48, 11);
    let cfg = OmniTtaConfig::default();
    let run1 = detect_image_tta(&pixel_model, &img_px, &nms, 0.25, &cfg).expect("pixel tta run 1");
    let run2 = detect_image_tta(&pixel_model, &img_px, &nms, 0.25, &cfg).expect("pixel tta run 2");
    assert_eq!(run1, run2, "pixel-space detect_image_tta must be bit-deterministically repeatable");
    assert_eq!(run1.num_views, 4);
    assert_eq!(run1.image_size, [80, 48]);
    assert!(!run1.detections.is_empty());
    assert_sorted_and_bounded(&run1.detections, 80, 48, "pixel_tta");

    // LatentOmniModel: single-view fast path matches detect_image at native 128x128,
    // and multi-view flip+scale TTA runs cleanly on non-native resolution.
    let latent = make_tiny_latent_model(41);
    let img_native = make_test_image(128, 128, 2);
    let mut direct_lat: Vec<Detection> = latent
        .detect_image(&img_native, &nms, 0.25)
        .expect("latent detect_image")
        .into_iter()
        .filter_map(|d| {
            let c = d.bbox.clip(128.0, 128.0);
            (c.x2 > c.x1 && c.y2 > c.y1).then_some(Detection { bbox: c, ..d })
        })
        .collect();
    direct_lat.sort_unstable_by(cmp_detection_desc);
    direct_lat.truncate(nms.max_det);
    let single_lat = detect_image_tta(&latent, &img_native, &nms, 0.25, &OmniTtaConfig::single_view())
        .expect("latent single-view tta");
    assert_eq!(single_lat.num_views, 1);
    assert_eq!(single_lat.image_size, [128, 128]);
    assert_sorted_and_bounded(&single_lat.detections, 128, 128, "latent_single_view");
    assert_eq!(single_lat.detections, direct_lat);

    let img_non_native = make_test_image(160, 96, 6);
    let lat_cfg = OmniTtaConfig::flip_only();
    let lat_a = detect_image_tta(&latent, &img_non_native, &nms, 0.25, &lat_cfg).expect("latent tta a");
    let lat_b = detect_image_tta(&latent, &img_non_native, &nms, 0.25, &lat_cfg).expect("latent tta b");
    assert_eq!(lat_a, lat_b, "latent detect_image_tta must be deterministically repeatable");
    assert_eq!(lat_a.num_views, 2);
    assert_eq!(lat_a.image_size, [160, 96]);
    assert!(!lat_a.detections.is_empty());
    assert_sorted_and_bounded(&lat_a.detections, 160, 96, "latent_tta");
}

#[test]
fn config_serde_and_validation_errors() {
    let def = OmniTtaConfig::default();
    assert!(def.flip_lr);
    assert_eq!(def.crop_scales, vec![1.0, 0.85]);
    assert_eq!(def.fusion_iou, 0.55);
    assert_eq!(def.min_view_votes, 1);
    assert_eq!(def.flip_class_map, None);
    assert_eq!(serde_json::from_str::<OmniTtaConfig>("{}").expect("serde default"), def);
    assert_eq!(
        serde_json::from_str::<OmniTtaConfig>(&serde_json::to_string(&def).expect("serialize"))
            .expect("deserialize"),
        def
    );

    let model = make_tiny_model(WorldActionConfig::Discrete { num_actions: 4 }, 2, 0, false, 53);
    let img = make_test_image(32, 32, 1);
    let nms = NmsConfig::default();

    // Invalid crop_scales (empty, <= 0.25, > 1.0, NaN, inf).
    for bad_scales in
        [vec![], vec![0.25], vec![0.1], vec![-0.5], vec![1.01], vec![f32::NAN], vec![f32::INFINITY]]
    {
        let cfg = OmniTtaConfig::default().with_crop_scales(bad_scales);
        assert!(cfg.validate().is_err());
        assert!(detect_image_tta(&model, &img, &nms, 0.0, &cfg).is_err());
    }

    // Invalid fusion_iou (<= 0.0, > 1.0, NaN).
    for bad_iou in [0.0, -0.2, 1.1, f32::NAN, f32::INFINITY] {
        let cfg = OmniTtaConfig::default().with_fusion_iou(bad_iou);
        assert!(cfg.validate().is_err());
        assert!(detect_image_tta(&model, &img, &nms, 0.0, &cfg).is_err());
    }

    // Invalid min_view_votes (0, > configured views, or > resolved unique views after dedup).
    assert!(OmniTtaConfig::default().with_min_view_votes(0).validate().is_err());
    assert!(OmniTtaConfig::single_view().with_min_view_votes(2).validate().is_err());
    let dup_scales_cfg =
        OmniTtaConfig::default().with_flip_lr(false).with_crop_scales(vec![1.0, 1.0]).with_min_view_votes(2);
    assert!(detect_image_tta(&model, &img, &nms, 0.0, &dup_scales_cfg).is_err());

    // Invalid flip_class_map (empty, wrong len, out-of-bounds id, non-bijective, non-involutive).
    for bad_map in [vec![], vec![0, 1], vec![0, 1, 2, 3], vec![0, 1, 3], vec![0, 0, 2], vec![1, 2, 0]] {
        let cfg = OmniTtaConfig::flip_only().with_flip_class_map(Some(bad_map));
        assert!(detect_image_tta(&model, &img, &nms, 0.0, &cfg).is_err());
    }
    assert!(
        unmap_view_detection(
            det(2.0, 2.0, 10.0, 10.0, 0.5, 0),
            TtaCropRect::full(32, 32),
            [32, 32],
            [32, 32],
            true,
            Some(&[99, 0]),
        )
        .is_err()
    );
    assert!(
        unmap_view_detection(
            det(2.0, 2.0, 10.0, 10.0, 0.5, 0),
            TtaCropRect::full(32, 32),
            [32, 32],
            [32, 32],
            true,
            Some(&[1, 2, 0]),
        )
        .is_err()
    );

    // Invalid iou_alpha and non-finite NMS thresholds (including per_class_conf).
    for bad_alpha in [-0.01, 1.01, f32::NAN, f32::INFINITY] {
        assert!(detect_image_tta(&model, &img, &nms, bad_alpha, &OmniTtaConfig::single_view()).is_err());
    }
    let bad_nms = NmsConfig { conf: f32::NAN, ..NmsConfig::default() };
    assert!(detect_image_tta(&model, &img, &bad_nms, 0.0, &OmniTtaConfig::single_view()).is_err());
    let bad_pcc = NmsConfig::default().with_per_class_conf([(0, f32::NAN)].into());
    assert!(detect_image_tta(&model, &img, &bad_pcc, 0.0, &OmniTtaConfig::single_view()).is_err());

    // Asymmetric per_class_conf swaps cleanly with flip_class_map, and odd/1px images work cleanly.
    let pcc_nms = NmsConfig { conf: 0.999, max_det: 24, ..NmsConfig::default() }
        .with_per_class_conf([(0, 0.001), (1, 0.999), (2, 0.999)].into());
    let flip_cfg = OmniTtaConfig::flip_only().with_flip_class_map(Some(vec![1, 0, 2]));
    let odd_img = make_test_image(37, 25, 11);
    let pcc_out = detect_image_tta(&model, &odd_img, &pcc_nms, 0.0, &flip_cfg).expect("pcc + flip_map");
    assert!(!pcc_out.detections.is_empty());
    assert!(
        pcc_out.detections.iter().all(|d| d.class == 0),
        "only class 0 had low threshold 0.001 (swapped to class 1 on flipped view)"
    );
    assert_sorted_and_bounded(&pcc_out.detections, 37, 25, "odd_pcc_flip");

    let thin_1px = make_test_image(1, 32, 3);
    let thin_out = detect_image_tta(
        &model,
        &thin_1px,
        &NmsConfig { conf: 0.001, max_det: 16, ..NmsConfig::default() },
        0.0,
        &OmniTtaConfig::default(),
    )
    .expect("1px axis TTA");
    assert_sorted_and_bounded(&thin_out.detections, 1, 32, "thin_1px");

    // Invalid images (zero dimensions, mismatched buffer size).
    let zero_w = Image { width: 0, height: 32, data: Vec::new() };
    let zero_h = Image { width: 32, height: 0, data: Vec::new() };
    let bad_buf = Image { width: 32, height: 32, data: vec![0u8; 10] };
    for bad_img in [&zero_w, &zero_h, &bad_buf] {
        assert!(detect_image_tta(&model, bad_img, &nms, 0.0, &OmniTtaConfig::single_view()).is_err());
    }

    // Unwrapped latent FoloOmniModel must be rejected (must wrap in LatentOmniModel).
    let lat_cfg = OmniModelConfig::new(
        OmniScale::TinyTest,
        [128, 128],
        3,
        2,
        WorldActionConfig::Discrete { num_actions: 4 },
    )
    .with_latent(4, 4);
    let unwrapped_latent = FoloOmniModel::new(lat_cfg, &mut Rng::seed(99)).expect("unwrapped latent");
    assert!(detect_image_tta(&unwrapped_latent, &img, &nms, 0.0, &OmniTtaConfig::single_view()).is_err());
}

#[test]
fn gpu_f32_and_f16_tta_runs_cleanly_and_replays_vision_plans() {
    let Some(dev) = common::gpu() else {
        return;
    };
    let _lock = common::gpu_plan_lock();
    let mut model = make_tiny_model(WorldActionConfig::Discrete { num_actions: 4 }, 2, 0, true, 67);
    model.to_device(dev).unwrap();
    model.eval();

    let img = make_test_image(64, 48, 5);
    let nms = NmsConfig { conf: 0.05, max_det: 24, ..NmsConfig::default() };
    let cfg = OmniTtaConfig::default(); // 4 views => vision_plans records on view 0 and replays on views 1..3
    let out = detect_image_tta(&model, &img, &nms, 0.25, &cfg).expect("gpu f32 tta");
    assert_eq!(out.num_views, 4);
    assert_sorted_and_bounded(&out.detections, 64, 48, "gpu_f32_tta");
    assert!(
        model.vision_plan_replays() > 0,
        "multi-view GPU TTA must replay cached vision_plans across views"
    );

    if folo_core::backend::computes_f16(dev) {
        model.to_dtype(DType::F16).unwrap();
        let out_f16 = detect_image_tta(&model, &img, &nms, 0.25, &cfg).expect("gpu f16 tta");
        assert_eq!(out_f16.num_views, 4);
        assert_sorted_and_bounded(&out_f16.detections, 64, 48, "gpu_f16_tta");
    }
}
