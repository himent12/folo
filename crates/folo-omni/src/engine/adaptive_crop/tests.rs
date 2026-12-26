use folo_core::rng::Rng;
use folo_data::Image;
use folo_vision::boxes::Xyxy;
use folo_vision::fusion::BoxFusion;
use folo_vision::model::v2::DEFAULT_IOU_FUSION_ALPHA;
use folo_vision::nms::{Detection, NmsConfig};
use folo_vision::tile::{TileMergeMetric, TileRect};

use super::{
    AdaptiveCropConfig, AdaptiveCropProposer, AdaptiveCropRunner, CropOrigin, CropTrackHint,
    MAX_ADAPTIVE_CROPS, MotionDiffMode, merge_full_and_crop_detections,
};
use crate::FoloOmniModel;

fn det(x1: f32, y1: f32, x2: f32, y2: f32, score: f32, class: u32) -> Detection {
    Detection { bbox: Xyxy::new(x1, y1, x2, y2), score, class }
}

fn paint_rect(img: &mut Image, x0: u32, y0: u32, w: u32, h: u32, rgb: [u8; 3]) {
    let x1 = x0.saturating_add(w).min(img.width);
    let y1 = y0.saturating_add(h).min(img.height);
    for y in y0..y1 {
        for x in x0..x1 {
            img.set_pixel(x, y, rgb);
        }
    }
}

fn frame_with_rect(base: &Image, x0: u32, y0: u32, w: u32, h: u32, rgb: [u8; 3]) -> Image {
    let mut img = base.clone();
    paint_rect(&mut img, x0, y0, w, h, rgb);
    img
}

fn rect_contains_point(r: TileRect, px: u32, py: u32) -> bool {
    px >= r.x && px < r.x + r.width && py >= r.y && py < r.y + r.height
}

#[test]
fn config_defaults_serde_and_validation() {
    use AdaptiveCropConfig as C;
    let def: C = serde_json::from_str("{}").unwrap();
    assert_eq!(def, C::default());
    def.validate().unwrap();

    let custom = C::default()
        .with_max_crops(3)
        .with_max_track_crops(2)
        .with_crop_size([320, 240])
        .with_work_width(320)
        .with_cell_size_work(4)
        .with_core_pad_cells(2)
        .with_diff_mode(MotionDiffMode::ThreeFrameMin)
        .with_noise_floor(8)
        .with_pixel_cap(48.0)
        .with_ema_alpha(0.1)
        .with_ema_penalty(3.0)
        .with_surround_radius_cells(2)
        .with_sublinear_gamma(0.6)
        .with_compact_weight(1.2)
        .with_compact_eps(1.0)
        .with_compact_ratio_cap(2.5)
        .with_min_window_salience(0.1)
        .with_sweep_overlap(0.2)
        .with_max_sweep_iou(0.3)
        .with_batch_crops(2)
        .with_pad_value(64)
        .with_crop_classes(Some(vec![1]))
        .with_crop_edge_max_frac(0.2)
        .with_full_frame_protect_area_ratio(0.8)
        .with_merge_metric(TileMergeMetric::Iou)
        .with_merge_threshold(0.45)
        .with_merge_fusion(BoxFusion::None)
        .with_max_det(100);
    custom.validate().unwrap();
    assert_eq!(serde_json::from_str::<C>(&serde_json::to_string(&custom).unwrap()).unwrap(), custom);

    type BadF32 = (fn(C, f32) -> C, &'static [f32]);
    let bad_f32: &[BadF32] = &[
        (C::with_pixel_cap, &[0.0, f32::NAN]),
        (C::with_ema_alpha, &[0.0, 1.01]),
        (C::with_ema_penalty, &[-0.1]),
        (C::with_sublinear_gamma, &[0.0, 1.1]),
        (C::with_compact_weight, &[-0.1]),
        (C::with_compact_eps, &[0.0]),
        (C::with_compact_ratio_cap, &[0.99]),
        (C::with_min_window_salience, &[-0.01]),
        (C::with_sweep_overlap, &[-0.1, 0.9]),
        (C::with_max_sweep_iou, &[-0.1, 1.01]),
        (C::with_crop_edge_max_frac, &[0.0, 1.1]),
        (C::with_full_frame_protect_area_ratio, &[0.0, 1.1]),
        (C::with_merge_threshold, &[-0.1, 1.1]),
    ];
    for &(set, vals) in bad_f32 {
        for &v in vals {
            assert!(set(def.clone(), v).validate().is_err());
        }
    }
    for bad in [
        def.clone().with_max_crops(0),
        def.clone().with_max_crops(MAX_ADAPTIVE_CROPS + 1),
        def.clone().with_max_crops(2).with_max_track_crops(3),
        def.clone().with_crop_size([15, 64]),
        def.clone().with_crop_size([64, 15]),
        def.clone().with_work_width(15),
        def.clone().with_cell_size_work(0),
        def.clone().with_batch_crops(0),
        def.clone().with_max_det(0),
    ] {
        assert!(bad.validate().is_err());
    }
}

#[test]
fn proposer_catches_moving_tiny_dot_in_top1_crop_two_and_three_frame() {
    let cfg = AdaptiveCropConfig::default().with_max_crops(3).with_crop_size([160, 160]).with_work_width(320);
    let mut prop = AdaptiveCropProposer::new(cfg.clone()).unwrap();
    let f0 = Image::new(640, 360, [20, 20, 20]);
    let f1 = frame_with_rect(&f0, 500, 260, 8, 8, [250, 250, 250]);
    let f2 = frame_with_rect(&f0, 520, 270, 8, 8, [250, 250, 250]);

    let p0 = prop.propose_image(&f0, &[]).unwrap().to_vec();
    assert!(
        !p0.is_empty()
            && p0.len() <= 3
            && p0.iter().all(|p| p.origin == CropOrigin::SweepFallback && p.salience == 0.0)
    );
    for (f, px, py) in [(&f1, 504, 264), (&f2, 524, 274)] {
        let p = prop.propose_image(f, &[]).unwrap().to_vec();
        assert!(p[0].origin == CropOrigin::MotionSalience && p[0].salience > 0.0);
        assert!(rect_contains_point(p[0].rect, px, py), "top-1 crop {:?} missed dot", p[0].rect);
    }

    // ThreeFrameMin requires 2 prior frames: frames 0 and 1 use sweep, frame 2 catches dot.
    let mut prop3 = AdaptiveCropProposer::new(cfg.with_diff_mode(MotionDiffMode::ThreeFrameMin)).unwrap();
    for f in [&f0, &f1] {
        assert!(prop3.propose_image(f, &[]).unwrap().iter().all(|p| p.origin == CropOrigin::SweepFallback));
    }
    let p2_3f = prop3.propose_image(&f2, &[]).unwrap().to_vec();
    assert!(p2_3f[0].origin == CropOrigin::MotionSalience && rect_contains_point(p2_3f[0].rect, 524, 274));
}

#[test]
fn proposer_suppresses_stationary_flicker_via_ema() {
    let cfg = AdaptiveCropConfig::default()
        .with_max_crops(1)
        .with_crop_size([120, 120])
        .with_work_width(320)
        .with_ema_alpha(0.15)
        .with_ema_penalty(4.0);
    let mut prop = AdaptiveCropProposer::new(cfg).unwrap();
    let base = Image::new(640, 360, [30, 30, 30]);
    let flicker_on = frame_with_rect(&base, 100, 100, 16, 16, [240, 240, 240]);

    let _ = prop.propose_image(&base, &[]).unwrap();
    let first = prop.propose_image(&flicker_on, &[]).unwrap()[0];
    assert!(first.origin == CropOrigin::MotionSalience && rect_contains_point(first.rect, 108, 108));

    // Repeated stationary flashing at the same cell builds ema_bg until ema_clean -> 0.
    for t in 2..20 {
        let _ = prop.propose_image(if t % 2 == 0 { &base } else { &flicker_on }, &[]).unwrap();
    }
    assert_eq!(prop.propose_image(&flicker_on, &[]).unwrap()[0].origin, CropOrigin::SweepFallback);

    // A genuinely novel moving dot elsewhere immediately wins top-1 over the suppressed flicker.
    let novel = frame_with_rect(&base, 500, 260, 12, 12, [240, 240, 240]);
    let picked = prop.propose_image(&novel, &[]).unwrap()[0];
    assert!(picked.origin == CropOrigin::MotionSalience && rect_contains_point(picked.rect, 506, 266));
}

#[test]
fn proposer_track_prior_clears_core_and_bounds_max_crops() {
    let cfg = AdaptiveCropConfig::default()
        .with_max_crops(2)
        .with_max_track_crops(1)
        .with_crop_size([160, 160])
        .with_work_width(320);
    let mut prop = AdaptiveCropProposer::new(cfg).unwrap();
    let f0 = Image::new(640, 360, [10, 10, 10]);
    let mut f1 = frame_with_rect(&f0, 134, 134, 12, 12, [255, 255, 255]);
    paint_rect(&mut f1, 514, 254, 10, 10, [200, 200, 200]);

    let _ = prop.propose_image(&f0, &[]).unwrap();
    let tracks = [
        CropTrackHint { center_px: [520.0, 260.0], class_id: 1, priority: 0.4 },
        CropTrackHint { center_px: [140.0, 140.0], class_id: 0, priority: 0.9 },
    ];
    let p1 = prop.propose_image(&f1, &tracks).unwrap().to_vec();
    assert_eq!(p1.len(), 2);
    assert!(p1[0].origin == CropOrigin::TrackPrior && rect_contains_point(p1[0].rect, 140, 140));
    assert!(p1[1].origin == CropOrigin::MotionSalience && rect_contains_point(p1[1].rect, 520, 260));

    // Strict max_crops bound holds even with many tracks & motion hotspots.
    let mut prop1 = AdaptiveCropProposer::new(
        AdaptiveCropConfig::default().with_max_crops(1).with_max_track_crops(1).with_crop_size([160, 160]),
    )
    .unwrap();
    let _ = prop1.propose_image(&f0, &[]).unwrap();
    let single = prop1.propose_image(&f1, &tracks).unwrap();
    assert!(single.len() == 1 && single[0].origin == CropOrigin::TrackPrior);

    // Full-frame fast path when crop_size >= frame_size.
    let mut prop_full =
        AdaptiveCropProposer::new(AdaptiveCropConfig::default().with_crop_size([480, 480])).unwrap();
    let full_p = prop_full.propose_image(&Image::new(160, 120, [5, 5, 5]), &[]).unwrap();
    assert_eq!(full_p.len(), 1);
    assert_eq!(full_p[0].rect, TileRect { x: 0, y: 0, width: 160, height: 120 });
    assert!(full_p[0].origin == CropOrigin::SweepFallback && full_p[0].salience == 0.0);
}

#[test]
fn proposer_causality_reset_resolution_switch_and_error_transactionality() {
    let cfg = AdaptiveCropConfig::default().with_max_crops(2).with_crop_size([120, 120]).with_work_width(320);
    let mut a = AdaptiveCropProposer::new(cfg.clone()).unwrap();
    let mut b = AdaptiveCropProposer::new(cfg).unwrap();

    let f0 = Image::new(320, 240, [15, 15, 15]);
    let f1 = frame_with_rect(&f0, 60, 60, 10, 10, [240, 240, 240]);
    let f2 = frame_with_rect(&f0, 240, 180, 10, 10, [240, 240, 240]);
    let f3_a = frame_with_rect(&f0, 180, 40, 10, 10, [240, 240, 240]);
    let f3_b = Image::new(320, 240, [200, 200, 200]);

    let run_seq =
        |p: &mut AdaptiveCropProposer| [&f0, &f1, &f2].map(|f| p.propose_image(f, &[]).unwrap().to_vec());
    let hist_a = run_seq(&mut a);
    assert_eq!(hist_a, run_seq(&mut b));
    let pa3 = a.propose_image(&f3_a, &[]).unwrap().to_vec();
    assert_ne!(pa3, b.propose_image(&f3_b, &[]).unwrap().to_vec());

    // Static round-robin sweep advances cursor across frames.
    let mut sweep = AdaptiveCropProposer::new(
        AdaptiveCropConfig::default().with_max_crops(1).with_crop_size([120, 120]).with_work_width(320),
    )
    .unwrap();
    let s0 = sweep.propose_image(&f0, &[]).unwrap()[0].rect;
    assert_ne!(s0, sweep.propose_image(&f0, &[]).unwrap()[0].rect);

    // reset() reproduces exact bit-identical sequence.
    a.reset();
    assert_eq!(run_seq(&mut a), hist_a);

    // Error transactionality: invalid buffers and non-finite tracks fail without mutating state.
    assert!(a.propose_image(&Image { width: 320, height: 240, data: vec![0; 10] }, &[]).is_err());
    assert!(a.propose_rgb24(&[], 0, 10, &[]).is_err());
    for bad_t in [
        CropTrackHint { center_px: [f32::NAN, 10.0], class_id: 0, priority: 1.0 },
        CropTrackHint { center_px: [10.0, 10.0], class_id: 0, priority: f32::INFINITY },
    ] {
        assert!(a.propose_image(&f3_a, &[bad_t]).is_err());
    }
    assert_eq!(a.propose_image(&f3_a, &[]).unwrap().to_vec(), pa3);

    // Resolution change cleanly re-initializes buffers and resets temporal state to cold start.
    let switched = a.propose_image(&Image::new(480, 320, [10, 10, 10]), &[]).unwrap().to_vec();
    assert!(!switched.is_empty() && switched.iter().all(|p| p.origin == CropOrigin::SweepFallback));
}

#[test]
fn merge_protects_full_frame_large_object_and_filters_interior_edges() {
    let cfg = AdaptiveCropConfig::default();
    let full_person = det(100.0, 100.0, 300.0, 500.0, 0.65, 0);
    let cropped_torso = det(110.0, 130.0, 260.0, 370.0, 0.98, 0);
    let novel_ball = det(140.0, 220.0, 156.0, 236.0, 0.85, 1);
    let interior_crop = TileRect { x: 80, y: 80, width: 320, height: 320 };
    let merged = merge_full_and_crop_detections(
        &[full_person],
        &[(interior_crop, &[cropped_torso, novel_ball])],
        [1280, 720],
        &cfg,
    );
    assert_eq!(merged.len(), 2);
    let p_out = merged.iter().find(|d| d.class == 0).unwrap();
    assert_eq!((p_out.bbox, p_out.score), (full_person.bbox, full_person.score));
    assert_eq!(merged.iter().find(|d| d.class == 1).unwrap().bbox, novel_ball.bbox);

    let truncated_large = det(81.0, 120.0, 180.0, 240.0, 0.95, 0);
    let tiny_at_interior_edge = det(80.5, 200.0, 96.0, 216.0, 0.80, 1);
    let outer_crop = TileRect { x: 0, y: 0, width: 320, height: 320 };
    let large_at_outer_border = det(0.0, 0.0, 120.0, 180.0, 0.90, 0);
    let edge_merged = merge_full_and_crop_detections(
        &[],
        &[(interior_crop, &[truncated_large, tiny_at_interior_edge]), (outer_crop, &[large_at_outer_border])],
        [1280, 720],
        &cfg,
    );
    assert_eq!(edge_merged.len(), 2);
    assert!(edge_merged.iter().any(|d| d.bbox == large_at_outer_border.bbox));
    assert!(edge_merged.iter().any(|d| d.bbox == tiny_at_interior_edge.bbox));

    let class_filtered = merge_full_and_crop_detections(
        &[full_person],
        &[(outer_crop, &[large_at_outer_border, novel_ball])],
        [1280, 720],
        &cfg.clone().with_crop_classes(Some(vec![1])),
    );
    assert_eq!(class_filtered.len(), 2);
    assert!(class_filtered.iter().any(|d| d.bbox == full_person.bbox && d.class == 0));
    assert!(class_filtered.iter().any(|d| d.bbox == novel_ball.bbox && d.class == 1));

    let crop_same_scale = det(104.0, 102.0, 304.0, 502.0, 0.90, 0);
    let ball_dup = det(141.0, 221.0, 157.0, 237.0, 0.72, 1);
    let dedup_merged = merge_full_and_crop_detections(
        &[full_person],
        &[
            (TileRect { x: 60, y: 60, width: 480, height: 480 }, &[crop_same_scale, novel_ball]),
            (TileRect { x: 100, y: 100, width: 320, height: 320 }, &[ball_dup]),
        ],
        [1280, 720],
        &cfg,
    );
    assert_eq!(dedup_merged.len(), 2);
    let refined_p = dedup_merged.iter().find(|d| d.class == 0).unwrap();
    assert!((refined_p.score - 0.90).abs() < 1e-6 && refined_p.bbox.area() + 1e-2 >= full_person.bbox.area());
    assert!(refined_p.bbox.x1 > full_person.bbox.x1 && refined_p.bbox.x1 < crop_same_scale.bbox.x1);
}

#[test]
fn runner_same_model_and_dedicated_subset_class_remap_cpu_e2e() {
    let primary_model = FoloOmniModel::new(
        crate::test_util::tiny_disc_cfg(2).with_class_names(vec!["player".into(), "ball".into()]),
        &mut Rng::seed(11),
    )
    .unwrap();
    let crop_model = FoloOmniModel::new(
        crate::test_util::tiny_disc_cfg(1).with_class_names(vec!["ball".into()]),
        &mut Rng::seed(29),
    )
    .unwrap();

    let f0 = frame_with_rect(&Image::new(96, 64, [30, 40, 50]), 10, 10, 16, 16, [180, 60, 60]);
    let f1 = frame_with_rect(&f0, 70, 40, 6, 6, [250, 250, 250]);
    let nms = NmsConfig { conf: 0.001, iou: 0.7, max_det: 64, ..NmsConfig::default() };
    let acfg = AdaptiveCropConfig::default()
        .with_max_crops(2)
        .with_batch_crops(2)
        .with_crop_size([32, 32])
        .with_work_width(96)
        .with_cell_size_work(4);

    let mut runner = AdaptiveCropRunner::new(acfg.clone()).unwrap();
    let out0 = runner.run_on_frame(&primary_model, &f0, &[], &[], &nms, DEFAULT_IOU_FUSION_ALPHA).unwrap();
    let out1 = runner.run_on_frame(&primary_model, &f1, &[], &[], &nms, DEFAULT_IOU_FUSION_ALPHA).unwrap();
    assert!(out0.proposals.len() <= 2 && out1.proposals.len() <= 2);
    assert_eq!(
        (out1.stats.crops_executed, out1.stats.merged_detections),
        (out1.proposals.len(), out1.detections.len())
    );
    assert!(out1.proposals.iter().any(|p| p.origin == CropOrigin::MotionSalience));
    assert!(out1.detections.iter().all(|d| {
        d.bbox.to_array().iter().all(|v| v.is_finite())
            && d.bbox.x1 >= 0.0
            && d.bbox.x2 <= 96.0
            && d.bbox.y1 >= 0.0
            && d.bbox.y2 <= 64.0
            && d.class < 2
    }));

    runner.reset();
    let out0_rep =
        runner.run_on_frame(&primary_model, &f0, &[], &[], &nms, DEFAULT_IOU_FUSION_ALPHA).unwrap();
    let out1_rep =
        runner.run_on_frame(&primary_model, &f1, &[], &[], &nms, DEFAULT_IOU_FUSION_ALPHA).unwrap();
    assert_eq!((&out0.proposals, &out0.detections), (&out0_rep.proposals, &out0_rep.detections));
    assert_eq!((&out1.proposals, &out1.detections), (&out1_rep.proposals, &out1_rep.detections));

    let full_player = det(8.0, 8.0, 28.0, 28.0, 0.95, 0);
    let mut sub_runner = AdaptiveCropRunner::new(acfg.with_crop_classes(Some(vec![1])))
        .unwrap()
        .with_class_remap(vec![Some(1)]);
    let sub_out = sub_runner
        .run_on_frame(&crop_model, &f0, &[full_player], &[], &nms, DEFAULT_IOU_FUSION_ALPHA)
        .unwrap();
    assert!(sub_out.stats.crop_detections_raw > 0);
    assert!(sub_out.detections.iter().any(|d| d.class == 0 && d.bbox == full_player.bbox));
    assert!(sub_out.detections.iter().any(|d| d.class == 1));
    assert_eq!(sub_out.detections.iter().filter(|d| d.class == 0).count(), 1);
}

#[test]
fn motion_crops_do_not_duplicate_clamped_border_rects_or_overflow_extreme_radii() {
    let base_cfg =
        AdaptiveCropConfig::default().with_crop_size([16, 16]).with_work_width(96).with_cell_size_work(4);
    let mut prop =
        AdaptiveCropProposer::new(base_cfg.clone().with_max_crops(4).with_core_pad_cells(1)).unwrap();
    let f0 = Image::new(96, 64, [20, 20, 20]);
    let mut f1 = frame_with_rect(&f0, 0, 0, 10, 10, [250, 250, 250]);
    paint_rect(&mut f1, 10, 0, 4, 4, [180, 180, 180]);
    let _ = prop.propose_image(&f0, &[]).unwrap();
    let p1 = prop.propose_image(&f1, &[]).unwrap().to_vec();
    assert!(!p1.is_empty());
    for i in 0..p1.len() {
        for j in (i + 1)..p1.len() {
            assert_ne!(p1[i].rect, p1[j].rect);
        }
    }

    let mut prop_ext = AdaptiveCropProposer::new(
        base_cfg.with_max_crops(2).with_surround_radius_cells(usize::MAX).with_core_pad_cells(usize::MAX),
    )
    .unwrap();
    let _ = prop_ext.propose_image(&f0, &[]).unwrap();
    let p_ext = prop_ext.propose_image(&f1, &[]).unwrap();
    assert!(!p_ext.is_empty() && p_ext.len() <= 2);
}

#[test]
fn protected_fragments_do_not_exhaust_max_det_before_merge_protection() {
    let full_player = det(40.0, 40.0, 200.0, 360.0, 0.70, 0);
    let ball = det(320.0, 120.0, 340.0, 140.0, 0.45, 1);
    let merged = merge_full_and_crop_detections(
        &[full_player],
        &[(
            TileRect { x: 0, y: 0, width: 480, height: 480 },
            &[det(50.0, 50.0, 110.0, 110.0, 0.98, 0), det(130.0, 260.0, 190.0, 320.0, 0.96, 0), ball],
        )],
        [1000, 1000],
        &AdaptiveCropConfig::default().with_max_det(2),
    );
    assert_eq!(merged.len(), 2);
    assert!(merged.iter().any(|d| d.class == 0 && d.bbox == full_player.bbox));
    assert!(merged.iter().any(|d| d.class == 1 && d.bbox == ball.bbox));
}

#[test]
fn crop_classes_filters_before_per_crop_max_det() {
    use folo_core::{Tensor, no_grad};
    use folo_nn::Module;

    for o2o_head in [false, true] {
        let model = FoloOmniModel::new(
            crate::test_util::tiny_disc_cfg(2).with_o2o_head(o2o_head),
            &mut Rng::seed(91),
        )
        .unwrap();
        {
            let _ng = no_grad();
            for (name, p) in model.named_parameters() {
                if (name.contains("detect_head.cls.") || name.contains("detect_head.o2o."))
                    && name.ends_with(".out.bias")
                    && p.dims() == [2]
                {
                    let vals = if name.contains(".p3.") { [-2.0f32, 0.8] } else { [2.5f32, 0.2] };
                    p.copy_from(&Tensor::from_slice(&vals, [2]).unwrap()).unwrap();
                }
            }
        }
        model.eval();
        let nms = NmsConfig { conf: 0.05, iou: 0.7, max_det: 1, ..NmsConfig::default() };
        let acfg = AdaptiveCropConfig::default()
            .with_max_crops(1)
            .with_crop_size([32, 32])
            .with_crop_classes(Some(vec![1]))
            .with_max_det(4);
        let out = AdaptiveCropRunner::new(acfg)
            .unwrap()
            .run_on_frame(&model, &Image::new(64, 64, [40, 50, 60]), &[], &[], &nms, DEFAULT_IOU_FUSION_ALPHA)
            .unwrap();
        assert!(out.detections.iter().any(|d| d.class == 1) && out.detections.iter().all(|d| d.class == 1));
    }
}

#[test]
fn sub_cell_crop_size_refines_motion_center_onto_changed_pixels() {
    let cfg = AdaptiveCropConfig::default()
        .with_max_crops(1)
        .with_max_track_crops(0)
        .with_crop_size([16, 16])
        .with_work_width(120)
        .with_cell_size_work(5);
    let mut prop = AdaptiveCropProposer::new(cfg).unwrap();
    let f0 = Image::new(960, 540, [20, 20, 20]);
    let f1 = frame_with_rect(&f0, 400, 400, 8, 8, [250, 250, 250]);
    let _ = prop.propose_image(&f0, &[]).unwrap();
    let props = prop.propose_image(&f1, &[]).unwrap();
    assert!(
        props.len() == 1
            && props[0].origin == CropOrigin::MotionSalience
            && rect_contains_point(props[0].rect, 404, 404)
    );
}
