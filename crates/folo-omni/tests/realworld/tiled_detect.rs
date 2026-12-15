//! Integration tests for SAHI-style tiled high-resolution detection (`folo_omni::detect_image_tiled`).

use crate::common;

use folo_core::rng::Rng;
use folo_core::{DType, Tensor, no_grad};
use folo_data::{Image, Letterbox, LetterboxOptions};
use folo_nn::Module;
use folo_omni::{
    FoloOmniModel, OmniModelConfig, OmniScale, OmniTileConfig, detect_image_tiled, unmap_tile_detections,
};
use folo_vision::boxes::Xyxy;
use folo_vision::fusion::BoxFusion;
use folo_vision::nms::{Detection, NmsConfig};
use folo_vision::tile::{TileMergeMetric, TileRect, merge_tiled_detections};
use folo_world::WorldActionConfig;

/// Raise classification head biases slightly so untrained tiny test models emit real, deterministic
/// detections across tiles rather than vacuous empty lists.
fn boost_cls_biases(omni: &FoloOmniModel, bias_val: f32) {
    let _ng = no_grad();
    for lvl in &omni.detect_head.levels {
        if let Some(bias) = &lvl.cls_branch.out.bias {
            let vals = vec![bias_val; bias.numel()];
            bias.copy_from(&Tensor::from_vec(vals, bias.dims()).unwrap()).unwrap();
        }
    }
}

fn make_active_tiny_model(hw: [usize; 2], seed: u64) -> FoloOmniModel {
    let mut rng = Rng::seed(seed);
    let cfg =
        OmniModelConfig::new(OmniScale::TinyTest, hw, 3, 2, WorldActionConfig::Discrete { num_actions: 4 })
            .with_iou_head(true);
    let model = FoloOmniModel::new(cfg, &mut rng).unwrap();
    common::perturb_zero_inits(&model, &mut rng);
    boost_cls_biases(&model, 0.25);
    model.eval();
    model
}

fn assert_all_dets_valid_in_bounds(dets: &[Detection], img_w: u32, img_h: u32, label: &str) {
    let (fw, fh) = (img_w as f32, img_h as f32);
    for (i, d) in dets.iter().enumerate() {
        assert!(d.score.is_finite() && (0.0..=1.0).contains(&d.score), "{label}[{i}] bad score: {}", d.score);
        assert!(
            d.bbox.x1.is_finite() && d.bbox.y1.is_finite() && d.bbox.x2.is_finite() && d.bbox.y2.is_finite(),
            "{label}[{i}] non-finite bbox: {:?}",
            d.bbox
        );
        assert!(
            d.bbox.x1 >= 0.0
                && d.bbox.y1 >= 0.0
                && d.bbox.x2 <= fw
                && d.bbox.y2 <= fh
                && d.bbox.x2 > d.bbox.x1
                && d.bbox.y2 > d.bbox.y1,
            "{label}[{i}] out-of-bounds or degenerate bbox {:?} for {img_w}x{img_h}",
            d.bbox
        );
    }
}

fn assert_tiles_cover_image(tiles: &[TileRect], img_w: u32, img_h: u32) {
    assert!(!tiles.is_empty());
    for t in tiles {
        assert!(t.width > 0 && t.height > 0);
        assert!(t.x + t.width <= img_w, "tile {t:?} exceeds width {img_w}");
        assert!(t.y + t.height <= img_h, "tile {t:?} exceeds height {img_h}");
    }
    assert!((0..img_w).all(|x| tiles.iter().any(|t| x >= t.x && x < t.x + t.width)));
    assert!((0..img_h).all(|y| tiles.iter().any(|t| y >= t.y && y < t.y + t.height)));
}

#[test]
fn landscape_and_portrait_tile_coverage_and_exact_unmapping() {
    let nms = NmsConfig { conf: 0.45, iou: 0.5, max_det: 40, ..NmsConfig::default() };

    // Test both square [32, 32] and rectangular [64, 32] models on landscape 320x180 and portrait 180x320.
    for (model_hw, img_w, img_h, tile_w, tile_h) in [
        ([32, 32], 320u32, 180u32, 96u32, 96u32),
        ([32, 32], 180u32, 320u32, 96u32, 96u32),
        ([64, 32], 320u32, 180u32, 128u32, 64u32),
        ([64, 32], 180u32, 320u32, 64u32, 128u32),
    ] {
        let model = make_active_tiny_model(model_hw, 101);
        let img = common::make_test_image(img_w, img_h, 3);
        let cfg = OmniTileConfig::new(tile_w, tile_h).with_overlap(0.2, 0.2).with_batch_tiles(4);

        let out = model.detect_image_tiled(&img, &nms, 0.5, &cfg).unwrap();
        assert_eq!(out.image_size, [img_w, img_h]);
        assert_eq!(out.tile_count, out.tiles.len());
        assert!(out.tile_count > 1, "expected multiple tiles for {img_w}x{img_h} with {tile_w}x{tile_h}");
        assert!(out.full_frame_included);
        assert!(!out.detections.is_empty(), "expected non-empty detections for {img_w}x{img_h}");
        assert_tiles_cover_image(&out.tiles, img_w, img_h);
        assert_all_dets_valid_in_bounds(&out.detections, img_w, img_h, "rect-aspect");

        // Exact aspect-preserving round-trip coordinate check (no X/Y transposition) on both tiles & full frame.
        let opts = LetterboxOptions::default();
        let full_lb = Letterbox::compute(img_w, img_h, model_hw[0] as u32, model_hw[1] as u32, &opts);
        let probe = [img_w as f32 * 0.2, img_h as f32 * 0.65, img_w as f32 * 0.85, img_h as f32 * 0.9];
        let [mx1, my1, mx2, my2] = full_lb.map_xyxy(probe);
        let mapped = unmap_tile_detections(
            &[Detection { bbox: Xyxy::new(mx1, my1, mx2, my2), score: 0.91, class: 2 }],
            &full_lb,
            None,
            [img_w, img_h],
        )
        .unwrap();
        assert_eq!(mapped.len(), 1);
        let b = mapped[0].bbox;
        assert!((b.x1 - probe[0]).abs() < 1e-3 && (b.y1 - probe[1]).abs() < 1e-3);
        assert!((b.x2 - probe[2]).abs() < 1e-3 && (b.y2 - probe[3]).abs() < 1e-3);

        // Also check an interior tile offset round-trip.
        let last_tile = *out.tiles.last().unwrap();
        let tile_lb = Letterbox::compute(
            last_tile.width,
            last_tile.height,
            model_hw[0] as u32,
            model_hw[1] as u32,
            &opts,
        );
        let local = [
            last_tile.width as f32 * 0.15,
            last_tile.height as f32 * 0.55,
            last_tile.width as f32 * 0.75,
            last_tile.height as f32 * 0.9,
        ];
        let [tx1, ty1, tx2, ty2] = tile_lb.map_xyxy(local);
        let mapped_tile = unmap_tile_detections(
            &[Detection { bbox: Xyxy::new(tx1, ty1, tx2, ty2), score: 0.88, class: 1 }],
            &tile_lb,
            Some(last_tile),
            [img_w, img_h],
        )
        .unwrap();
        assert_eq!(mapped_tile.len(), 1);
        let tb = mapped_tile[0].bbox;
        assert!((tb.x1 - (last_tile.x as f32 + local[0])).abs() < 1e-3);
        assert!((tb.y1 - (last_tile.y as f32 + local[1])).abs() < 1e-3);
        assert!((tb.x2 - (last_tile.x as f32 + local[2])).abs() < 1e-3);
        assert!((tb.y2 - (last_tile.y as f32 + local[3])).abs() < 1e-3);
    }
}

#[test]
fn small_image_fast_path_runs_single_tile_and_matches_detect_image() {
    let model = make_active_tiny_model([32, 32], 202);
    let nms = NmsConfig { conf: 0.4, iou: 0.5, max_det: 20, ..NmsConfig::default() };
    let cfg = OmniTileConfig::for_model(model.config()).with_full_image(true);

    // Exact model size: single tile, no redundant full-frame pass, matches detect_image clipped to [0, 32].
    let exact_img = common::make_test_image(32, 32, 7);
    let direct = model.detect_image(&exact_img, &nms, 0.5).unwrap();
    assert!(!direct.is_empty());
    let tiled = detect_image_tiled(&model, &exact_img, &nms, 0.5, &cfg).unwrap();

    assert_eq!(tiled.tile_count, 1);
    assert!(!tiled.full_frame_included);
    assert_eq!(tiled.image_size, [32, 32]);
    assert_eq!(tiled.tiles, vec![TileRect { x: 0, y: 0, width: 32, height: 32 }]);
    assert_all_dets_valid_in_bounds(&tiled.detections, 32, 32, "small-exact");

    // Clip direct detections identically and verify exact match.
    let mut expected: Vec<Detection> = direct
        .into_iter()
        .filter_map(|d| {
            let c = d.bbox.clip(32.0, 32.0);
            (c.x2 > c.x1 && c.y2 > c.y1).then_some(Detection { bbox: c, ..d })
        })
        .collect();
    expected.sort_unstable_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| a.class.cmp(&b.class))
            .then_with(|| a.bbox.x1.total_cmp(&b.bbox.x1))
            .then_with(|| a.bbox.y1.total_cmp(&b.bbox.y1))
            .then_with(|| a.bbox.x2.total_cmp(&b.bbox.x2))
            .then_with(|| a.bbox.y2.total_cmp(&b.bbox.y2))
    });
    assert_eq!(tiled.detections.len(), expected.len());
    for (got, want) in tiled.detections.iter().zip(&expected) {
        assert_eq!(got.class, want.class);
        assert_eq!(got.score.to_bits(), want.score.to_bits());
        assert_eq!(got.bbox, want.bbox);
    }

    // Strictly smaller non-square image: still 1 tile, letterboxed cleanly without distortion.
    let small_rect = common::make_test_image(24, 16, 11);
    let small_out = model.detect_image_tiled(&small_rect, &nms, 0.5, &cfg).unwrap();
    assert_eq!(small_out.tile_count, 1);
    assert!(!small_out.full_frame_included);
    assert_eq!(small_out.image_size, [24, 16]);
    assert_all_dets_valid_in_bounds(&small_out.detections, 24, 16, "small-rect");
}

#[test]
fn batched_vs_unbatched_numerical_parity_and_determinism() {
    let model = make_active_tiny_model([32, 32], 303);
    let img = common::make_test_image(96, 64, 5);
    let nms = NmsConfig { conf: 0.45, iou: 0.5, max_det: 30, ..NmsConfig::default() };

    let cfg_b1 = OmniTileConfig::new(32, 32).with_overlap(0.25, 0.25).with_batch_tiles(1);
    let cfg_b4 = cfg_b1.clone().with_batch_tiles(4);
    let cfg_b16 = cfg_b1.clone().with_batch_tiles(16);

    let out_b1 = detect_image_tiled(&model, &img, &nms, 0.5, &cfg_b1).unwrap();
    let out_b4 = detect_image_tiled(&model, &img, &nms, 0.5, &cfg_b4).unwrap();
    let out_b16 = detect_image_tiled(&model, &img, &nms, 0.5, &cfg_b16).unwrap();
    let out_repeat = detect_image_tiled(&model, &img, &nms, 0.5, &cfg_b4).unwrap();

    assert!(out_b1.tile_count >= 4);
    assert!(!out_b1.detections.is_empty());
    assert_eq!(out_b1.tiles, out_b4.tiles);
    assert_eq!(out_b4, out_repeat, "repeated calls must be bit-for-bit identical");

    for (label, other) in [("batch=4", &out_b4), ("batch=16", &out_b16)] {
        assert_eq!(out_b1.detections.len(), other.detections.len(), "{label}: detection count mismatch");
        for (i, (a, b)) in out_b1.detections.iter().zip(&other.detections).enumerate() {
            assert_eq!(a.class, b.class, "{label}[{i}] class mismatch");
            assert!(
                (a.score - b.score).abs() <= 1e-5,
                "{label}[{i}] score drift: {} vs {}",
                a.score,
                b.score
            );
            for (c, (va, vb)) in a.bbox.to_array().into_iter().zip(b.bbox.to_array()).enumerate() {
                assert!((va - vb).abs() <= 1e-4, "{label}[{i}] coord[{c}] drift: {va} vs {vb}");
            }
        }
    }
}

#[test]
fn latent_omni_model_tiled_end_to_end_and_batch_parity() {
    use folo_omni::LatentOmniModel;
    use folo_world::{WorldVae, WorldVaeConfig};

    let mut rng = Rng::seed(404);
    let mut vae_cfg = WorldVaeConfig::new(4, 4);
    vae_cfg.base_channels = 8;
    vae_cfg.groups = 4;
    vae_cfg.latent_scale = 0.18215;
    let vae = WorldVae::new(vae_cfg, &mut rng).unwrap();
    let mcfg = OmniModelConfig::new(
        OmniScale::TinyTest,
        [128, 128],
        3,
        2,
        WorldActionConfig::Discrete { num_actions: 4 },
    )
    .with_latent(4, 4)
    .with_iou_head(true);
    let omni = FoloOmniModel::new(mcfg, &mut rng).unwrap();
    common::perturb_zero_inits(&omni, &mut rng);
    boost_cls_biases(&omni, 0.25);
    let latent = LatentOmniModel::new(omni, vae).unwrap();
    latent.eval();

    let nms = NmsConfig { conf: 0.45, iou: 0.5, max_det: 20, ..NmsConfig::default() };
    // Model image_size is [128, 128] with VAE downsample 4 and non-unit latent_scale 0.18215.
    let img = common::make_test_image(224, 160, 9);
    let cfg_b1 =
        OmniTileConfig::for_model(latent.omni().config()).with_overlap(0.25, 0.25).with_batch_tiles(1);
    let cfg_b4 = cfg_b1.clone().with_batch_tiles(4);

    let out_b1 = latent.detect_image_tiled(&img, &nms, 0.5, &cfg_b1).unwrap();
    let out_b4 = detect_image_tiled(&latent, &img, &nms, 0.5, &cfg_b4).unwrap();

    assert_eq!(out_b1.image_size, [224, 160]);
    assert!(out_b1.tile_count >= 4);
    assert!(out_b1.full_frame_included);
    assert!(!out_b1.detections.is_empty());
    assert_all_dets_valid_in_bounds(&out_b1.detections, 224, 160, "latent-b1");
    assert_eq!(out_b1.detections.len(), out_b4.detections.len());
    for (a, b) in out_b1.detections.iter().zip(&out_b4.detections) {
        assert_eq!(a.class, b.class);
        assert!((a.score - b.score).abs() <= 1e-5);
        for (va, vb) in a.bbox.to_array().into_iter().zip(b.bbox.to_array()) {
            assert!((va - vb).abs() <= 1e-4);
        }
    }

    // Calling detect_image_tiled directly on an unwrapped latent-space FoloOmniModel must fail cleanly.
    let unwrapped_err = latent.omni().detect_image_tiled(&img, &nms, 0.5, &cfg_b1);
    assert!(unwrapped_err.is_err());

    // Single-tile fast path on LatentOmniModel matches LatentOmniModel::detect_image in boxes & scores.
    let exact_128 = common::make_test_image(128, 128, 2);
    let direct = latent.detect_image(&exact_128, &nms, 0.5).unwrap();
    assert!(!direct.is_empty(), "expected non-empty detections on single-tile LatentOmniModel");
    let tiled_128 = latent.detect_image_tiled(&exact_128, &nms, 0.5, &cfg_b1).unwrap();
    assert_eq!(tiled_128.tile_count, 1);
    assert!(!tiled_128.full_frame_included);
    let mut want: Vec<Detection> = direct
        .into_iter()
        .filter_map(|d| {
            let c = d.bbox.clip(128.0, 128.0);
            (c.x2 > c.x1 && c.y2 > c.y1).then_some(Detection { bbox: c, ..d })
        })
        .collect();
    want.sort_unstable_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| a.class.cmp(&b.class))
            .then_with(|| a.bbox.x1.total_cmp(&b.bbox.x1))
            .then_with(|| a.bbox.y1.total_cmp(&b.bbox.y1))
            .then_with(|| a.bbox.x2.total_cmp(&b.bbox.x2))
            .then_with(|| a.bbox.y2.total_cmp(&b.bbox.y2))
    });
    assert_eq!(tiled_128.detections.len(), want.len());
    for (g, w) in tiled_128.detections.iter().zip(&want) {
        assert_eq!(g.class, w.class);
        assert!((g.score - w.score).abs() <= 1e-5);
        for (vg, vw) in g.bbox.to_array().into_iter().zip(w.bbox.to_array()) {
            assert!((vg - vw).abs() <= 1e-4);
        }
    }
}

#[test]
fn cross_tile_merging_ios_vs_iou_and_full_frame_preservation() {
    // 1. Deterministic cross-tile duplicate & boundary-spanning full-frame box preservation.
    let full_box = Detection { bbox: Xyxy::new(80.0, 40.0, 240.0, 140.0), score: 0.92, class: 0 };
    let frag_left = Detection { bbox: Xyxy::new(80.0, 40.0, 150.0, 140.0), score: 0.81, class: 0 };
    let dup_a = Detection { bbox: Xyxy::new(260.0, 60.0, 290.0, 90.0), score: 0.86, class: 1 };
    let dup_b = Detection { bbox: Xyxy::new(262.0, 61.0, 292.0, 91.0), score: 0.78, class: 1 };
    let bad_nan = Detection { bbox: Xyxy::new(f32::NAN, 10.0, 20.0, 30.0), score: 0.99, class: 0 };

    let ios_cfg = OmniTileConfig::new(128, 128)
        .with_merge_metric(TileMergeMetric::Ios)
        .with_merge_threshold(0.5)
        .with_merge_fusion(BoxFusion::Vote);
    let merged_ios =
        merge_tiled_detections(vec![frag_left, full_box, dup_b, dup_a, bad_nan], 320, 180, &ios_cfg.tile)
            .unwrap();
    // Under IoS: full_box absorbs frag_left (IoS = 1.0 > 0.5), dup_a & dup_b fuse into one refined box, bad_nan dropped.
    assert_eq!(merged_ios.len(), 2);
    assert_eq!(merged_ios[0].class, 0);
    assert_eq!(merged_ios[0].bbox, full_box.bbox);
    assert_eq!(merged_ios[1].class, 1);
    assert!(merged_ios[1].bbox.x1 > 260.0 && merged_ios[1].bbox.x1 < 262.0);

    // Under IoU: frag_left has IoU < 0.5 with full_box so both stay, while dup_a & dup_b still merge.
    let iou_cfg = ios_cfg.clone().with_merge_metric(TileMergeMetric::Iou);
    let merged_iou =
        merge_tiled_detections(vec![frag_left, full_box, dup_b, dup_a], 320, 180, &iou_cfg.tile).unwrap();
    assert_eq!(merged_iou.len(), 3);

    // 2. End-to-end model run toggling full_image, merge metric, fusion, and max_det.
    let model = make_active_tiny_model([32, 32], 505);
    let img = common::make_test_image(96, 64, 13);
    let nms = NmsConfig { conf: 0.45, iou: 0.5, max_det: 30, ..NmsConfig::default() };

    let with_full = OmniTileConfig::new(32, 32)
        .with_full_image(true)
        .with_merge_metric(TileMergeMetric::Ios)
        .with_merge_fusion(BoxFusion::Sebf)
        .with_max_det(5);
    let without_full = with_full.clone().with_full_image(false);

    let out_with = model.detect_image_tiled(&img, &nms, 0.5, &with_full).unwrap();
    let out_without = model.detect_image_tiled(&img, &nms, 0.5, &without_full).unwrap();

    assert!(out_with.full_frame_included);
    assert!(!out_without.full_frame_included);
    assert!(out_with.detections.len() <= 5);
    assert!(out_without.detections.len() <= 5);
    assert_all_dets_valid_in_bounds(&out_with.detections, 96, 64, "with-full");
    assert_all_dets_valid_in_bounds(&out_without.detections, 96, 64, "without-full");
}

#[test]
fn validation_rejects_invalid_configs_alpha_nms_and_images() {
    let model = make_active_tiny_model([32, 32], 606);
    let img = common::make_test_image(64, 64, 1);
    let nms = NmsConfig::default();

    for bad_cfg in [
        OmniTileConfig::new(0, 32),
        OmniTileConfig::new(32, 0),
        OmniTileConfig::new(32, 32).with_overlap(-0.1, 0.2),
        OmniTileConfig::new(32, 32).with_overlap(1.0, 0.2),
        OmniTileConfig::new(32, 32).with_overlap(0.2, f32::NAN),
        OmniTileConfig::new(32, 32).with_batch_tiles(0),
        OmniTileConfig::new(32, 32).with_merge_threshold(-0.01),
        OmniTileConfig::new(32, 32).with_merge_threshold(1.01),
        OmniTileConfig::new(32, 32).with_merge_threshold(f32::NAN),
        OmniTileConfig::new(32, 32).with_max_det(0),
    ] {
        assert!(bad_cfg.validate().is_err(), "expected validate() error for {bad_cfg:?}");
        assert!(detect_image_tiled(&model, &img, &nms, 0.5, &bad_cfg).is_err());
    }

    let ok_cfg = OmniTileConfig::new(32, 32);
    for bad_alpha in [-0.01, 1.01, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert!(detect_image_tiled(&model, &img, &nms, bad_alpha, &ok_cfg).is_err());
    }

    for bad_nms in [
        NmsConfig { conf: -0.1, ..NmsConfig::default() },
        NmsConfig { conf: f32::NAN, ..NmsConfig::default() },
        NmsConfig { iou: 1.5, ..NmsConfig::default() },
        NmsConfig { max_det: 0, ..NmsConfig::default() },
    ] {
        assert!(detect_image_tiled(&model, &img, &bad_nms, 0.5, &ok_cfg).is_err());
    }

    let empty_w = Image { width: 0, height: 32, data: Vec::new() };
    let empty_h = Image { width: 32, height: 0, data: Vec::new() };
    let bad_len = Image { width: 32, height: 32, data: vec![0u8; 10] };
    for bad_img in [&empty_w, &empty_h, &bad_len] {
        assert!(detect_image_tiled(&model, bad_img, &nms, 0.5, &ok_cfg).is_err());
    }

    // Invalid Letterbox geometry (zero/negative/NaN ratio or NaN pad) must be rejected.
    let base_lb = Letterbox::identity(32, 32);
    let sample_det = [Detection { bbox: Xyxy::new(4.0, 4.0, 12.0, 12.0), score: 0.8, class: 0 }];
    for bad_lb in [
        Letterbox { ratio: [0.0, 1.0], ..base_lb },
        Letterbox { ratio: [1.0, -1.0], ..base_lb },
        Letterbox { ratio: [f32::NAN, 1.0], ..base_lb },
        Letterbox { ratio: [1.0, f32::INFINITY], ..base_lb },
        Letterbox { pad: [f32::NAN, 0.0], ..base_lb },
        Letterbox { pad: [0.0, f32::INFINITY], ..base_lb },
    ] {
        assert!(
            unmap_tile_detections(&sample_det, &bad_lb, None, [32, 32]).is_err(),
            "invalid letterbox {bad_lb:?} must be rejected"
        );
    }

    // Narrow 24x96 and 96x24 edge strips with heavy asymmetric letterboxing stay in bounds.
    let strip_nms = NmsConfig { conf: 0.45, iou: 0.5, max_det: 20, ..NmsConfig::default() };
    let strip_cfg = OmniTileConfig::new(32, 32).with_overlap(0.25, 0.25);
    for (w, h, lbl) in [(24u32, 96u32, "strip-tall"), (96u32, 24u32, "strip-wide")] {
        let strip = common::make_test_image(w, h, 15);
        let out = model.detect_image_tiled(&strip, &strip_nms, 0.5, &strip_cfg).unwrap();
        assert!(out.tile_count >= 2);
        assert_tiles_cover_image(&out.tiles, w, h);
        assert_all_dets_valid_in_bounds(&out.detections, w, h, lbl);
    }
}

#[test]
fn gpu_batched_vs_unbatched_parity() {
    let Some(dev) = common::gpu() else {
        return;
    };
    let mut model = make_active_tiny_model([32, 32], 707);
    model.to_device(dev).unwrap();
    model.eval();

    let img = common::make_test_image(96, 64, 4);
    let nms = NmsConfig { conf: 0.45, iou: 0.5, max_det: 20, ..NmsConfig::default() };
    let cfg_b1 = OmniTileConfig::new(32, 32).with_overlap(0.25, 0.25).with_batch_tiles(1);
    let cfg_b4 = cfg_b1.clone().with_batch_tiles(4);

    let out_b1 = model.detect_image_tiled(&img, &nms, 0.5, &cfg_b1).unwrap();
    let out_b4 = model.detect_image_tiled(&img, &nms, 0.5, &cfg_b4).unwrap();
    assert!(!out_b1.detections.is_empty());
    assert_all_dets_valid_in_bounds(&out_b1.detections, 96, 64, "gpu-b1");
    assert_all_dets_valid_in_bounds(&out_b4.detections, 96, 64, "gpu-b4");
    assert_eq!(out_b1.detections.len(), out_b4.detections.len());
    for (a, b) in out_b1.detections.iter().zip(&out_b4.detections) {
        assert_eq!(a.class, b.class);
        assert!((a.score - b.score).abs() <= 1e-3);
        for (va, vb) in a.bbox.to_array().into_iter().zip(b.bbox.to_array()) {
            assert!((va - vb).abs() <= 1e-2);
        }
    }

    // Verify F16 GPU weights run cleanly when the backend supports F16 compute.
    if folo_core::backend::computes_f16(dev) {
        model.to_dtype(DType::F16).unwrap();
        let out_f16 = model.detect_image_tiled(&img, &nms, 0.5, &cfg_b4).unwrap();
        assert!(!out_f16.detections.is_empty());
        assert_all_dets_valid_in_bounds(&out_f16.detections, 96, 64, "gpu-f16-b4");
    }
}
