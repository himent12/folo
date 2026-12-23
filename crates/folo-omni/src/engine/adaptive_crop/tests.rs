use folo_core::rng::Rng;
use folo_data::Image;
use folo_vision::boxes::Xyxy;
use folo_vision::fusion::BoxFusion;
use folo_vision::model::v2::DEFAULT_IOU_FUSION_ALPHA;
use folo_vision::nms::{Detection, NmsConfig};
use folo_vision::tile::{TileMergeMetric, TileRect};
use folo_world::WorldActionConfig;

use super::{
    AdaptiveCropConfig, AdaptiveCropProposer, AdaptiveCropRunner, CropOrigin, CropTrackHint,
    MAX_ADAPTIVE_CROPS, MotionDiffMode, merge_full_and_crop_detections,
};
use crate::{FoloOmniModel, OmniModelConfig, OmniScale};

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

fn rect_contains_point(r: TileRect, px: u32, py: u32) -> bool {
    px >= r.x && px < r.x + r.width && py >= r.y && py < r.y + r.height
}

#[test]
fn config_defaults_serde_and_validation() {
    let def: AdaptiveCropConfig = serde_json::from_str("{}").unwrap();
    assert_eq!(def, AdaptiveCropConfig::default());
    def.validate().unwrap();

    let custom = AdaptiveCropConfig::default()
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
    let json = serde_json::to_string(&custom).unwrap();
    let back: AdaptiveCropConfig = serde_json::from_str(&json).unwrap();
    assert_eq!(back, custom);

    for bad in [
        def.clone().with_max_crops(0),
        def.clone().with_max_crops(MAX_ADAPTIVE_CROPS + 1),
        def.clone().with_max_crops(2).with_max_track_crops(3),
        def.clone().with_crop_size([15, 64]),
        def.clone().with_crop_size([64, 15]),
        def.clone().with_work_width(15),
        def.clone().with_cell_size_work(0),
        def.clone().with_pixel_cap(0.0),
        def.clone().with_pixel_cap(f32::NAN),
        def.clone().with_ema_alpha(0.0),
        def.clone().with_ema_alpha(1.01),
        def.clone().with_ema_penalty(-0.1),
        def.clone().with_sublinear_gamma(0.0),
        def.clone().with_sublinear_gamma(1.1),
        def.clone().with_compact_weight(-0.1),
        def.clone().with_compact_eps(0.0),
        def.clone().with_compact_ratio_cap(0.99),
        def.clone().with_min_window_salience(-0.01),
        def.clone().with_sweep_overlap(-0.1),
        def.clone().with_sweep_overlap(0.9),
        def.clone().with_max_sweep_iou(-0.1),
        def.clone().with_max_sweep_iou(1.01),
        def.clone().with_batch_crops(0),
        def.clone().with_crop_edge_max_frac(0.0),
        def.clone().with_crop_edge_max_frac(1.1),
        def.clone().with_full_frame_protect_area_ratio(0.0),
        def.clone().with_full_frame_protect_area_ratio(1.1),
        def.clone().with_merge_threshold(-0.1),
        def.clone().with_merge_threshold(1.1),
        def.clone().with_max_det(0),
    ] {
        assert!(bad.validate().is_err(), "expected invalid config to fail: {bad:?}");
    }
}

#[test]
fn proposer_catches_moving_tiny_dot_in_top1_crop_two_and_three_frame() {
    let cfg = AdaptiveCropConfig::default().with_max_crops(3).with_crop_size([160, 160]).with_work_width(320);
    let mut prop = AdaptiveCropProposer::new(cfg.clone()).unwrap();

    let f0 = Image::new(640, 360, [20, 20, 20]);
    let mut f1 = f0.clone();
    paint_rect(&mut f1, 500, 260, 8, 8, [250, 250, 250]);
    let mut f2 = f0.clone();
    paint_rect(&mut f2, 520, 270, 8, 8, [250, 250, 250]);

    // Frame 0 cold start uses sweep fallback.
    let p0 = prop.propose_image(&f0, &[]).unwrap().to_vec();
    assert!(!p0.is_empty() && p0.len() <= 3);
    assert!(p0.iter().all(|p| p.origin == CropOrigin::SweepFallback && p.salience == 0.0));

    // Frame 1 catches moving dot in top-1 motion crop.
    let p1 = prop.propose_image(&f1, &[]).unwrap().to_vec();
    assert_eq!(p1[0].origin, CropOrigin::MotionSalience);
    assert!(p1[0].salience > 0.0);
    assert!(rect_contains_point(p1[0].rect, 504, 264), "top-1 crop {:?} missed dot", p1[0].rect);

    // Frame 2 catches moved dot in top-1 motion crop.
    let p2 = prop.propose_image(&f2, &[]).unwrap().to_vec();
    assert_eq!(p2[0].origin, CropOrigin::MotionSalience);
    assert!(rect_contains_point(p2[0].rect, 524, 274), "top-1 crop {:?} missed dot", p2[0].rect);

    // ThreeFrameMin requires 2 prior frames: frames 0 and 1 use sweep, frame 2 catches dot.
    let mut prop3 = AdaptiveCropProposer::new(cfg.with_diff_mode(MotionDiffMode::ThreeFrameMin)).unwrap();
    assert!(prop3.propose_image(&f0, &[]).unwrap().iter().all(|p| p.origin == CropOrigin::SweepFallback));
    assert!(prop3.propose_image(&f1, &[]).unwrap().iter().all(|p| p.origin == CropOrigin::SweepFallback));
    let p2_3f = prop3.propose_image(&f2, &[]).unwrap().to_vec();
    assert_eq!(p2_3f[0].origin, CropOrigin::MotionSalience);
    assert!(rect_contains_point(p2_3f[0].rect, 524, 274), "3-frame crop {:?} missed dot", p2_3f[0].rect);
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
    let mut flicker_on = base.clone();
    paint_rect(&mut flicker_on, 100, 100, 16, 16, [240, 240, 240]);

    // First flicker transition triggers motion salience.
    let _ = prop.propose_image(&base, &[]).unwrap();
    let first = prop.propose_image(&flicker_on, &[]).unwrap()[0];
    assert_eq!(first.origin, CropOrigin::MotionSalience);
    assert!(rect_contains_point(first.rect, 108, 108));

    // Repeated stationary flashing at the same cell builds ema_bg until ema_clean -> 0.
    for t in 2..20 {
        let frame = if t % 2 == 0 { &base } else { &flicker_on };
        let _ = prop.propose_image(frame, &[]).unwrap();
    }
    let suppressed = prop.propose_image(&flicker_on, &[]).unwrap()[0];
    assert_eq!(
        suppressed.origin,
        CropOrigin::SweepFallback,
        "stationary flicker must be suppressed by causal EMA, got {suppressed:?}"
    );

    // A genuinely novel moving dot elsewhere immediately wins top-1 over the suppressed flicker.
    let mut novel = base.clone();
    paint_rect(&mut novel, 500, 260, 12, 12, [240, 240, 240]);
    let picked = prop.propose_image(&novel, &[]).unwrap()[0];
    assert_eq!(picked.origin, CropOrigin::MotionSalience);
    assert!(rect_contains_point(picked.rect, 506, 266), "novel dot missed: {:?}", picked.rect);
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
    let mut f1 = f0.clone();
    // Two distinct moving dots: bright dot near track at (140, 140), second dot at (520, 260).
    paint_rect(&mut f1, 134, 134, 12, 12, [255, 255, 255]);
    paint_rect(&mut f1, 514, 254, 10, 10, [200, 200, 200]);

    let _ = prop.propose_image(&f0, &[]).unwrap();
    let tracks = [
        CropTrackHint { center_px: [520.0, 260.0], class_id: 1, priority: 0.4 },
        CropTrackHint { center_px: [140.0, 140.0], class_id: 0, priority: 0.9 },
    ];
    let p1 = prop.propose_image(&f1, &tracks).unwrap().to_vec();
    assert_eq!(p1.len(), 2);
    assert_eq!(p1[0].origin, CropOrigin::TrackPrior);
    assert!(rect_contains_point(p1[0].rect, 140, 140));
    // Core clearing prevents motion crop from duplicating (140, 140), directing it to (520, 260).
    assert_eq!(p1[1].origin, CropOrigin::MotionSalience);
    assert!(rect_contains_point(p1[1].rect, 520, 260), "second crop should catch un-tracked dot: {p1:?}");

    // Strict max_crops bound holds even with many tracks & motion hotspots.
    let mut prop1 = AdaptiveCropProposer::new(
        AdaptiveCropConfig::default().with_max_crops(1).with_max_track_crops(1).with_crop_size([160, 160]),
    )
    .unwrap();
    let _ = prop1.propose_image(&f0, &[]).unwrap();
    let single = prop1.propose_image(&f1, &tracks).unwrap();
    assert_eq!(single.len(), 1);
    assert_eq!(single[0].origin, CropOrigin::TrackPrior);

    // Full-frame fast path when crop_size >= frame_size.
    let mut prop_full =
        AdaptiveCropProposer::new(AdaptiveCropConfig::default().with_crop_size([480, 480])).unwrap();
    let small = Image::new(160, 120, [5, 5, 5]);
    let full_p = prop_full.propose_image(&small, &[]).unwrap();
    assert_eq!(full_p.len(), 1);
    assert_eq!(full_p[0].rect, TileRect { x: 0, y: 0, width: 160, height: 120 });
    assert_eq!(full_p[0].origin, CropOrigin::SweepFallback);
    assert_eq!(full_p[0].salience, 0.0);
}

#[test]
fn proposer_causality_reset_resolution_switch_and_error_transactionality() {
    let cfg = AdaptiveCropConfig::default().with_max_crops(2).with_crop_size([120, 120]).with_work_width(320);
    let mut a = AdaptiveCropProposer::new(cfg.clone()).unwrap();
    let mut b = AdaptiveCropProposer::new(cfg).unwrap();

    let f0 = Image::new(320, 240, [15, 15, 15]);
    let mut f1 = f0.clone();
    paint_rect(&mut f1, 60, 60, 10, 10, [240, 240, 240]);
    let mut f2 = f0.clone();
    paint_rect(&mut f2, 240, 180, 10, 10, [240, 240, 240]);
    let mut f3_a = f0.clone();
    paint_rect(&mut f3_a, 180, 40, 10, 10, [240, 240, 240]);
    let f3_b = Image::new(320, 240, [200, 200, 200]);

    // Causality invariance: future frame divergence at t=3 never affects t=0..=2.
    let mut hist_a = Vec::new();
    let mut hist_b = Vec::new();
    for f in [&f0, &f1, &f2] {
        hist_a.push(a.propose_image(f, &[]).unwrap().to_vec());
        hist_b.push(b.propose_image(f, &[]).unwrap().to_vec());
    }
    assert_eq!(hist_a, hist_b);
    let pa3 = a.propose_image(&f3_a, &[]).unwrap().to_vec();
    let pb3 = b.propose_image(&f3_b, &[]).unwrap().to_vec();
    assert_ne!(pa3, pb3);

    // Static round-robin sweep advances cursor across frames.
    let mut sweep = AdaptiveCropProposer::new(
        AdaptiveCropConfig::default().with_max_crops(1).with_crop_size([120, 120]).with_work_width(320),
    )
    .unwrap();
    let s0 = sweep.propose_image(&f0, &[]).unwrap()[0].rect;
    let s1 = sweep.propose_image(&f0, &[]).unwrap()[0].rect;
    assert_ne!(s0, s1, "static sweep cursor must advance round-robin");

    // reset() reproduces exact bit-identical sequence.
    a.reset();
    let mut hist_reset = Vec::new();
    for f in [&f0, &f1, &f2] {
        hist_reset.push(a.propose_image(f, &[]).unwrap().to_vec());
    }
    assert_eq!(hist_reset, hist_a);

    // Error transactionality: invalid buffers and non-finite tracks fail without mutating state.
    let bad_img = Image { width: 320, height: 240, data: vec![0; 10] };
    assert!(a.propose_image(&bad_img, &[]).is_err());
    assert!(a.propose_rgb24(&[], 0, 10, &[]).is_err());
    assert!(
        a.propose_image(&f3_a, &[CropTrackHint { center_px: [f32::NAN, 10.0], class_id: 0, priority: 1.0 }])
            .is_err()
    );
    assert!(
        a.propose_image(
            &f3_a,
            &[CropTrackHint { center_px: [10.0, 10.0], class_id: 0, priority: f32::INFINITY }]
        )
        .is_err()
    );
    // Subsequent valid call matches pre-error trajectory bit-identically.
    assert_eq!(a.propose_image(&f3_a, &[]).unwrap().to_vec(), pa3);

    // Resolution change cleanly re-initializes buffers and resets temporal state to cold start.
    let big = Image::new(480, 320, [10, 10, 10]);
    let switched = a.propose_image(&big, &[]).unwrap().to_vec();
    assert!(!switched.is_empty());
    assert!(switched.iter().all(|p| p.origin == CropOrigin::SweepFallback));
}

#[test]
fn merge_protects_full_frame_large_object_and_filters_interior_edges() {
    let cfg = AdaptiveCropConfig::default();

    // 1. Full-frame large object protection against a higher-score cropped torso fragment.
    let full_person = det(100.0, 100.0, 300.0, 500.0, 0.65, 0); // area = 80,000
    let cropped_torso = det(110.0, 130.0, 260.0, 370.0, 0.98, 0); // area = 36,000 (0.45x < 0.75x), IoS = 1.0
    let novel_ball = det(140.0, 220.0, 156.0, 236.0, 0.85, 1); // different class overlapping player
    let interior_crop = TileRect { x: 80, y: 80, width: 320, height: 320 };
    let merged = merge_full_and_crop_detections(
        &[full_person],
        &[(interior_crop, &[cropped_torso, novel_ball])],
        [1280, 720],
        &cfg,
    );
    assert_eq!(merged.len(), 2, "expected full person + novel ball, got {merged:?}");
    let p_out = merged.iter().find(|d| d.class == 0).unwrap();
    assert_eq!(p_out.bbox, full_person.bbox, "full-frame box must not be replaced or shrunk");
    assert_eq!(p_out.score, full_person.score, "suppressed fragment must not alter full-frame score");
    let b_out = merged.iter().find(|d| d.class == 1).unwrap();
    assert_eq!(b_out.bbox, novel_ball.bbox);

    // 2. Interior crop edge filter: drops large truncated box, preserves tiny interior-edge object,
    //    and preserves large box at true outer image border.
    let truncated_large = det(81.0, 120.0, 180.0, 240.0, 0.95, 0); // touches interior left x=80, frac=120/320=0.375 > 0.15
    let tiny_at_interior_edge = det(80.5, 200.0, 96.0, 216.0, 0.80, 1); // touches x=80, frac=16/320=0.05 <= 0.15
    let outer_crop = TileRect { x: 0, y: 0, width: 320, height: 320 };
    let large_at_outer_border = det(0.0, 0.0, 120.0, 180.0, 0.90, 0); // touches outer image border (0, 0) only
    let edge_merged = merge_full_and_crop_detections(
        &[],
        &[(interior_crop, &[truncated_large, tiny_at_interior_edge]), (outer_crop, &[large_at_outer_border])],
        [1280, 720],
        &cfg,
    );
    assert_eq!(edge_merged.len(), 2, "expected outer-border large + interior tiny, got {edge_merged:?}");
    assert!(edge_merged.iter().any(|d| d.bbox == large_at_outer_border.bbox));
    assert!(edge_merged.iter().any(|d| d.bbox == tiny_at_interior_edge.bbox));

    // 3. `crop_classes` filters crop detections without touching full-frame detections.
    let cfg_ball_only = cfg.clone().with_crop_classes(Some(vec![1]));
    let class_filtered = merge_full_and_crop_detections(
        &[full_person],
        &[(outer_crop, &[large_at_outer_border, novel_ball])],
        [1280, 720],
        &cfg_ball_only,
    );
    assert_eq!(class_filtered.len(), 2);
    assert!(class_filtered.iter().any(|d| d.bbox == full_person.bbox && d.class == 0));
    assert!(class_filtered.iter().any(|d| d.bbox == novel_ball.bbox && d.class == 1));

    // 4. Same-scale overlap with full-frame refines without shrinking full-frame box, and overlapping
    //    crops deduplicate duplicate tiny objects into one.
    let crop_same_scale = det(104.0, 102.0, 304.0, 502.0, 0.90, 0); // same area 80,000, shifted 4px
    let ball_dup = det(141.0, 221.0, 157.0, 237.0, 0.72, 1);
    let containing_crop = TileRect { x: 60, y: 60, width: 480, height: 480 };
    let crop2 = TileRect { x: 100, y: 100, width: 320, height: 320 };
    let dedup_merged = merge_full_and_crop_detections(
        &[full_person],
        &[(containing_crop, &[crop_same_scale, novel_ball]), (crop2, &[ball_dup])],
        [1280, 720],
        &cfg,
    );
    assert_eq!(dedup_merged.len(), 2, "duplicate ball across overlapping crops must merge into 1");
    let refined_p = dedup_merged.iter().find(|d| d.class == 0).unwrap();
    assert!((refined_p.score - 0.90).abs() < 1e-6);
    assert!(refined_p.bbox.area() + 1e-2 >= full_person.bbox.area());
    assert!(refined_p.bbox.x1 > full_person.bbox.x1 && refined_p.bbox.x1 < crop_same_scale.bbox.x1);
}

#[test]
fn runner_same_model_and_dedicated_subset_class_remap_cpu_e2e() {
    let primary_cfg = OmniModelConfig::new(
        OmniScale::TinyTest,
        [32, 32],
        2,
        2,
        WorldActionConfig::Discrete { num_actions: 4 },
    )
    .with_class_names(vec!["player".into(), "ball".into()]);
    let crop_cfg = OmniModelConfig::new(
        OmniScale::TinyTest,
        [32, 32],
        1,
        2,
        WorldActionConfig::Discrete { num_actions: 4 },
    )
    .with_class_names(vec!["ball".into()]);

    let primary_model = FoloOmniModel::new(primary_cfg, &mut Rng::seed(11)).unwrap();
    let crop_model = FoloOmniModel::new(crop_cfg, &mut Rng::seed(29)).unwrap();

    let mut f0 = Image::new(96, 64, [30, 40, 50]);
    paint_rect(&mut f0, 10, 10, 16, 16, [180, 60, 60]);
    let mut f1 = f0.clone();
    paint_rect(&mut f1, 70, 40, 6, 6, [250, 250, 250]);

    let nms = NmsConfig { conf: 0.001, iou: 0.7, max_det: 64, ..NmsConfig::default() };
    let acfg = AdaptiveCropConfig::default()
        .with_max_crops(2)
        .with_batch_crops(2)
        .with_crop_size([32, 32])
        .with_work_width(96)
        .with_cell_size_work(4);

    // Same-model runner + reset determinism.
    let mut runner = AdaptiveCropRunner::new(acfg.clone()).unwrap();
    let out0 = runner.run_on_frame(&primary_model, &f0, &[], &[], &nms, DEFAULT_IOU_FUSION_ALPHA).unwrap();
    let out1 = runner.run_on_frame(&primary_model, &f1, &[], &[], &nms, DEFAULT_IOU_FUSION_ALPHA).unwrap();
    assert!(out0.proposals.len() <= 2 && out1.proposals.len() <= 2);
    assert_eq!(out1.stats.crops_executed, out1.proposals.len());
    assert_eq!(out1.stats.merged_detections, out1.detections.len());
    assert!(out1.proposals.iter().any(|p| p.origin == CropOrigin::MotionSalience));
    for d in &out1.detections {
        assert!(
            d.bbox.x1.is_finite()
                && d.bbox.y1.is_finite()
                && d.bbox.x2.is_finite()
                && d.bbox.y2.is_finite()
                && d.bbox.x1 >= 0.0
                && d.bbox.x2 <= 96.0
        );
        assert!(d.bbox.y1 >= 0.0 && d.bbox.y2 <= 64.0 && d.class < 2);
    }

    runner.reset();
    let out0_rep =
        runner.run_on_frame(&primary_model, &f0, &[], &[], &nms, DEFAULT_IOU_FUSION_ALPHA).unwrap();
    let out1_rep =
        runner.run_on_frame(&primary_model, &f1, &[], &[], &nms, DEFAULT_IOU_FUSION_ALPHA).unwrap();
    assert_eq!(out0.proposals, out0_rep.proposals);
    assert_eq!(out0.detections, out0_rep.detections);
    assert_eq!(out1.proposals, out1_rep.proposals);
    assert_eq!(out1.detections, out1_rep.detections);

    // Dedicated 1-class ["ball"] crop model remapped into 2-class ["player", "ball"] primary space.
    let full_player = det(8.0, 8.0, 28.0, 28.0, 0.95, 0);
    let mut sub_runner = AdaptiveCropRunner::new(acfg.with_crop_classes(Some(vec![1])))
        .unwrap()
        .with_class_remap(vec![Some(1)]);
    let sub_out = sub_runner
        .run_on_frame(&crop_model, &f0, &[full_player], &[], &nms, DEFAULT_IOU_FUSION_ALPHA)
        .unwrap();
    assert!(sub_out.stats.crop_detections_raw > 0, "expected raw crop detections at conf=0.001");
    assert!(sub_out.detections.iter().any(|d| d.class == 0 && d.bbox == full_player.bbox));
    // Every non-full-frame detection from the 1-class crop model must be remapped to class 1 ("ball").
    assert!(sub_out.detections.iter().any(|d| d.class == 1));
    assert_eq!(sub_out.detections.iter().filter(|d| d.class == 0).count(), 1);
}

#[test]
fn motion_crops_do_not_duplicate_clamped_border_rects_or_overflow_extreme_radii() {
    // 1. Border hotspot at top-left (Sol scenario: 96x64, K=4, 16x16 crop, 10x10 top-left change)
    //    and Neon scenario (hotspots at cells 0 and core_w) must never emit exact duplicate rects.
    let cfg = AdaptiveCropConfig::default()
        .with_max_crops(4)
        .with_crop_size([16, 16])
        .with_work_width(96)
        .with_cell_size_work(4)
        .with_core_pad_cells(1);
    let mut prop = AdaptiveCropProposer::new(cfg).unwrap();
    let f0 = Image::new(96, 64, [20, 20, 20]);
    let mut f1 = f0.clone();
    paint_rect(&mut f1, 0, 0, 10, 10, [250, 250, 250]);
    paint_rect(&mut f1, 10, 0, 4, 4, [180, 180, 180]);
    let _ = prop.propose_image(&f0, &[]).unwrap();
    let p1 = prop.propose_image(&f1, &[]).unwrap().to_vec();
    assert!(!p1.is_empty());
    for i in 0..p1.len() {
        for j in (i + 1)..p1.len() {
            assert_ne!(p1[i].rect, p1[j].rect, "duplicate clamped border rect emitted: {p1:?}");
        }
    }

    // 2. Extreme surround_radius_cells / core_pad_cells must not overflow usize in debug builds.
    let extreme = AdaptiveCropConfig::default()
        .with_max_crops(2)
        .with_crop_size([16, 16])
        .with_work_width(96)
        .with_cell_size_work(4)
        .with_surround_radius_cells(usize::MAX)
        .with_core_pad_cells(usize::MAX);
    let mut prop_ext = AdaptiveCropProposer::new(extreme).unwrap();
    let _ = prop_ext.propose_image(&f0, &[]).unwrap();
    let p_ext = prop_ext.propose_image(&f1, &[]).unwrap();
    assert!(!p_ext.is_empty() && p_ext.len() <= 2);
}

#[test]
fn protected_fragments_do_not_exhaust_max_det_before_merge_protection() {
    // Sol scenario: max_det = 2, two high-scoring mutually disjoint cropped player fragments inside
    // one intact overview player, plus a lower-scoring tiny ball. Both fragments must be dropped
    // without crowding out the ball during Step 2 crop deduplication.
    let cfg = AdaptiveCropConfig::default().with_max_det(2);
    let crop = TileRect { x: 0, y: 0, width: 480, height: 480 };
    let full_player = det(40.0, 40.0, 200.0, 360.0, 0.70, 0);
    let frag_a = det(50.0, 50.0, 110.0, 110.0, 0.98, 0);
    let frag_b = det(130.0, 260.0, 190.0, 320.0, 0.96, 0);
    let ball = det(320.0, 120.0, 340.0, 140.0, 0.45, 1);

    let merged = merge_full_and_crop_detections(
        &[full_player],
        &[(crop, &[frag_a, frag_b, ball])],
        [1000, 1000],
        &cfg,
    );
    assert_eq!(merged.len(), 2, "expected full player + tiny ball, got {merged:?}");
    assert!(merged.iter().any(|d| d.class == 0 && d.bbox == full_player.bbox));
    assert!(merged.iter().any(|d| d.class == 1 && d.bbox == ball.bbox));
}

#[test]
fn crop_classes_filters_before_per_crop_max_det() {
    use folo_core::{Tensor, no_grad};
    use folo_nn::Module;

    // Verify both O2m and O2o heads keep allowed class 1 even when higher-scoring class 0 anchors
    // exist and per-crop `max_det = 1`.
    for o2o_head in [false, true] {
        let cfg_m = OmniModelConfig::new(
            OmniScale::TinyTest,
            [32, 32],
            2,
            2,
            WorldActionConfig::Discrete { num_actions: 4 },
        )
        .with_o2o_head(o2o_head);
        let model = FoloOmniModel::new(cfg_m, &mut Rng::seed(91)).unwrap();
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

        let f0 = Image::new(64, 64, [40, 50, 60]);
        let nms = NmsConfig { conf: 0.05, iou: 0.7, max_det: 1, ..NmsConfig::default() };
        let acfg = AdaptiveCropConfig::default()
            .with_max_crops(1)
            .with_crop_size([32, 32])
            .with_crop_classes(Some(vec![1]))
            .with_max_det(4);
        let mut runner = AdaptiveCropRunner::new(acfg).unwrap();
        let out = runner.run_on_frame(&model, &f0, &[], &[], &nms, DEFAULT_IOU_FUSION_ALPHA).unwrap();
        assert!(
            out.detections.iter().any(|d| d.class == 1),
            "o2o_head={o2o_head}: class 1 must survive per-crop max_det=1 even when higher-scoring class 0 anchors exist: {:?}",
            out.detections
        );
        assert!(out.detections.iter().all(|d| d.class == 1));
    }
}

#[test]
fn sub_cell_crop_size_refines_motion_center_onto_changed_pixels() {
    // Frame 960x540 with work_width=120 (stride=8) and cell_size_work=5 -> cell_px = 40.
    // An 8x8 dot at (400, 400) sits in the top-left corner of cell (10, 10) [400..440];
    // a 16x16 crop centered on the coarse cell midpoint (420, 420) would be [412..428] and miss it,
    // whereas sub-cell centroid refinement places it squarely over (404, 404).
    let cfg = AdaptiveCropConfig::default()
        .with_max_crops(1)
        .with_max_track_crops(0)
        .with_crop_size([16, 16])
        .with_work_width(120)
        .with_cell_size_work(5);
    let mut prop = AdaptiveCropProposer::new(cfg).unwrap();
    let f0 = Image::new(960, 540, [20, 20, 20]);
    let mut f1 = f0.clone();
    paint_rect(&mut f1, 400, 400, 8, 8, [250, 250, 250]);
    let _ = prop.propose_image(&f0, &[]).unwrap();
    let props = prop.propose_image(&f1, &[]).unwrap();
    assert_eq!(props.len(), 1);
    assert_eq!(props[0].origin, CropOrigin::MotionSalience);
    assert!(
        rect_contains_point(props[0].rect, 404, 404),
        "16x16 crop must cover changed dot at (404,404), got {:?}",
        props[0].rect
    );
}
