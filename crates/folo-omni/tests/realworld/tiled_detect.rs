//! Integration tests for SAHI-style tiled high-resolution detection (`folo_omni::detect_image_tiled`).

use crate::common::*;
use folo_core::DType;
use folo_core::rng::Rng;
use folo_data::{Letterbox, LetterboxOptions};
use folo_nn::Module;
use folo_omni::{FoloOmniModel, LatentOmniModel, OmniTileConfig, detect_image_tiled, unmap_tile_detections};
use folo_vision::fusion::BoxFusion;
use folo_vision::nms::NmsConfig;
use folo_vision::tile::{TileMergeMetric, TileRect, merge_tiled_detections};
use folo_world::{WorldVae, WorldVaeConfig};

fn make_active_tiny_model(hw: [usize; 2], seed: u64) -> FoloOmniModel {
    let model = new_perturbed_model(tiny_disc_cfg(hw, 3, 2, 4).with_iou_head(true), seed);
    boost_cls_bias(&model, 0.25);
    model.eval();
    model
}

fn assert_tiles_cover_image(tiles: &[TileRect], img_w: u32, img_h: u32) {
    assert!(!tiles.is_empty());
    assert!(
        tiles
            .iter()
            .all(|t| t.width > 0 && t.height > 0 && t.x + t.width <= img_w && t.y + t.height <= img_h)
    );
    assert!((0..img_w).all(|x| tiles.iter().any(|t| x >= t.x && x < t.x + t.width)));
    assert!((0..img_h).all(|y| tiles.iter().any(|t| y >= t.y && y < t.y + t.height)));
}

#[test]
fn landscape_and_portrait_tile_coverage_and_exact_unmapping() {
    let nms = NmsConfig { conf: 0.45, iou: 0.5, max_det: 40, ..NmsConfig::default() };
    let opts = LetterboxOptions::default();

    for (model_hw, img_w, img_h, tile_w, tile_h) in [
        ([32, 32], 320u32, 180u32, 96u32, 96u32),
        ([32, 32], 180, 320, 96, 96),
        ([64, 32], 320, 180, 128, 64),
        ([64, 32], 180, 320, 64, 128),
    ] {
        let model = make_active_tiny_model(model_hw, 101);
        let cfg = OmniTileConfig::new(tile_w, tile_h).with_overlap(0.2, 0.2).with_batch_tiles(4);
        let out = model.detect_image_tiled(&make_test_image(img_w, img_h, 3), &nms, 0.5, &cfg).unwrap();
        assert!(
            out.image_size == [img_w, img_h]
                && out.tile_count == out.tiles.len()
                && out.tile_count > 1
                && out.full_frame_included
                && !out.detections.is_empty()
        );
        assert_tiles_cover_image(&out.tiles, img_w, img_h);
        assert_dets_in_bounds(&out.detections, img_w, img_h, "rect-aspect");

        let full_lb = Letterbox::compute(img_w, img_h, model_hw[0] as u32, model_hw[1] as u32, &opts);
        let probe = [img_w as f32 * 0.2, img_h as f32 * 0.65, img_w as f32 * 0.85, img_h as f32 * 0.9];
        let [mx1, my1, mx2, my2] = full_lb.map_xyxy(probe);
        let mapped =
            unmap_tile_detections(&[det_xyxy(mx1, my1, mx2, my2, 0.91, 2)], &full_lb, None, [img_w, img_h])
                .unwrap();
        assert_eq!(mapped.len(), 1);
        assert_box_close(
            mapped[0].bbox,
            folo_vision::boxes::Xyxy::new(probe[0], probe[1], probe[2], probe[3]),
            1e-3,
            "full_lb",
        );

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
            &[det_xyxy(tx1, ty1, tx2, ty2, 0.88, 1)],
            &tile_lb,
            Some(last_tile),
            [img_w, img_h],
        )
        .unwrap();
        assert_eq!(mapped_tile.len(), 1);
        assert_box_close(
            mapped_tile[0].bbox,
            folo_vision::boxes::Xyxy::new(
                last_tile.x as f32 + local[0],
                last_tile.y as f32 + local[1],
                last_tile.x as f32 + local[2],
                last_tile.y as f32 + local[3],
            ),
            1e-3,
            "tile_lb",
        );
    }
}

#[test]
fn small_image_fast_path_runs_single_tile_and_matches_detect_image() {
    let model = make_active_tiny_model([32, 32], 202);
    let nms = NmsConfig { conf: 0.4, iou: 0.5, max_det: 20, ..NmsConfig::default() };
    let cfg = OmniTileConfig::for_model(model.config()).with_full_image(true);

    let exact_img = make_test_image(32, 32, 7);
    let direct = model.detect_image(&exact_img, &nms, 0.5).unwrap();
    assert!(!direct.is_empty());
    let tiled = detect_image_tiled(&model, &exact_img, &nms, 0.5, &cfg).unwrap();
    assert!(
        tiled.tile_count == 1
            && !tiled.full_frame_included
            && tiled.image_size == [32, 32]
            && tiled.tiles == vec![TileRect { x: 0, y: 0, width: 32, height: 32 }]
    );
    assert_dets_in_bounds(&tiled.detections, 32, 32, "small-exact");
    assert_detections_bits_eq(
        &tiled.detections,
        &clip_and_sort_dets(direct, 32.0, 32.0, None),
        "small-exact",
    );

    let small_out = model.detect_image_tiled(&make_test_image(24, 16, 11), &nms, 0.5, &cfg).unwrap();
    assert!(small_out.tile_count == 1 && !small_out.full_frame_included && small_out.image_size == [24, 16]);
    assert_dets_in_bounds(&small_out.detections, 24, 16, "small-rect");
}

#[test]
fn batched_vs_unbatched_numerical_parity_and_determinism() {
    let model = make_active_tiny_model([32, 32], 303);
    let img = make_test_image(96, 64, 5);
    let nms = NmsConfig { conf: 0.45, iou: 0.5, max_det: 30, ..NmsConfig::default() };

    let cfg_b1 = OmniTileConfig::new(32, 32).with_overlap(0.25, 0.25).with_batch_tiles(1);
    let out_b1 = detect_image_tiled(&model, &img, &nms, 0.5, &cfg_b1).unwrap();
    let out_b4 = detect_image_tiled(&model, &img, &nms, 0.5, &cfg_b1.clone().with_batch_tiles(4)).unwrap();
    let out_b16 = detect_image_tiled(&model, &img, &nms, 0.5, &cfg_b1.clone().with_batch_tiles(16)).unwrap();

    assert!(out_b1.tile_count >= 4 && !out_b1.detections.is_empty() && out_b1.tiles == out_b4.tiles);
    assert_eq!(out_b4, detect_image_tiled(&model, &img, &nms, 0.5, &cfg_b1.with_batch_tiles(4)).unwrap());
    assert_dets_close(&out_b4.detections, &out_b1.detections, 1e-5, 1e-4, "batch=4");
    assert_dets_close(&out_b16.detections, &out_b1.detections, 1e-5, 1e-4, "batch=16");
}

#[test]
fn latent_omni_model_tiled_end_to_end_and_batch_parity() {
    let mut rng = Rng::seed(404);
    let mut vae_cfg = WorldVaeConfig::new(4, 4);
    (vae_cfg.base_channels, vae_cfg.groups, vae_cfg.latent_scale) = (8, 4, 0.18215);
    let vae = WorldVae::new(vae_cfg, &mut rng).unwrap();
    let omni =
        perturbed_model(tiny_disc_cfg([128, 128], 3, 2, 4).with_latent(4, 4).with_iou_head(true), &mut rng);
    boost_cls_bias(&omni, 0.25);
    let latent = LatentOmniModel::new(omni, vae).unwrap();
    latent.eval();

    let nms = NmsConfig { conf: 0.45, iou: 0.5, max_det: 20, ..NmsConfig::default() };
    let img = make_test_image(224, 160, 9);
    let cfg_b1 =
        OmniTileConfig::for_model(latent.omni().config()).with_overlap(0.25, 0.25).with_batch_tiles(1);
    let out_b1 = latent.detect_image_tiled(&img, &nms, 0.5, &cfg_b1).unwrap();
    let out_b4 = detect_image_tiled(&latent, &img, &nms, 0.5, &cfg_b1.clone().with_batch_tiles(4)).unwrap();
    assert!(
        out_b1.image_size == [224, 160]
            && out_b1.tile_count >= 4
            && out_b1.full_frame_included
            && !out_b1.detections.is_empty()
    );
    assert_dets_in_bounds(&out_b1.detections, 224, 160, "latent-b1");
    assert_dets_close(&out_b1.detections, &out_b4.detections, 1e-5, 1e-4, "latent b1 vs b4");
    assert!(latent.omni().detect_image_tiled(&img, &nms, 0.5, &cfg_b1).is_err());

    let exact_128 = make_test_image(128, 128, 2);
    let direct = latent.detect_image(&exact_128, &nms, 0.5).unwrap();
    assert!(!direct.is_empty());
    let tiled_128 = latent.detect_image_tiled(&exact_128, &nms, 0.5, &cfg_b1).unwrap();
    assert!(tiled_128.tile_count == 1 && !tiled_128.full_frame_included);
    assert_dets_close(
        &tiled_128.detections,
        &clip_and_sort_dets(direct, 128.0, 128.0, None),
        1e-5,
        1e-4,
        "latent single",
    );
}

#[test]
fn cross_tile_merging_ios_vs_iou_and_full_frame_preservation() {
    let full_box = det_xyxy(80.0, 40.0, 240.0, 140.0, 0.92, 0);
    let frag_left = det_xyxy(80.0, 40.0, 150.0, 140.0, 0.81, 0);
    let dup_a = det_xyxy(260.0, 60.0, 290.0, 90.0, 0.86, 1);
    let dup_b = det_xyxy(262.0, 61.0, 292.0, 91.0, 0.78, 1);
    let bad_nan = det_xyxy(f32::NAN, 10.0, 20.0, 30.0, 0.99, 0);

    let ios_cfg = OmniTileConfig::new(128, 128)
        .with_merge_metric(TileMergeMetric::Ios)
        .with_merge_threshold(0.5)
        .with_merge_fusion(BoxFusion::Vote);
    let merged_ios =
        merge_tiled_detections(vec![frag_left, full_box, dup_b, dup_a, bad_nan], 320, 180, &ios_cfg.tile)
            .unwrap();
    assert!(
        merged_ios.len() == 2
            && merged_ios[0].class == 0
            && merged_ios[0].bbox == full_box.bbox
            && merged_ios[1].class == 1
            && merged_ios[1].bbox.x1 > 260.0
            && merged_ios[1].bbox.x1 < 262.0
    );
    assert_eq!(
        merge_tiled_detections(
            vec![frag_left, full_box, dup_b, dup_a],
            320,
            180,
            &ios_cfg.with_merge_metric(TileMergeMetric::Iou).tile
        )
        .unwrap()
        .len(),
        3
    );

    let model = make_active_tiny_model([32, 32], 505);
    let img = make_test_image(96, 64, 13);
    let nms = NmsConfig { conf: 0.45, iou: 0.5, max_det: 30, ..NmsConfig::default() };
    let with_full = OmniTileConfig::new(32, 32)
        .with_full_image(true)
        .with_merge_metric(TileMergeMetric::Ios)
        .with_merge_fusion(BoxFusion::Sebf)
        .with_max_det(5);
    let out_with = model.detect_image_tiled(&img, &nms, 0.5, &with_full).unwrap();
    let out_without = model.detect_image_tiled(&img, &nms, 0.5, &with_full.with_full_image(false)).unwrap();
    assert!(
        out_with.full_frame_included
            && !out_without.full_frame_included
            && out_with.detections.len() <= 5
            && out_without.detections.len() <= 5
    );
    assert_dets_in_bounds(&out_with.detections, 96, 64, "with-full");
    assert_dets_in_bounds(&out_without.detections, 96, 64, "without-full");
}

#[test]
fn validation_rejects_invalid_configs_alpha_nms_and_images() {
    let model = make_active_tiny_model([32, 32], 606);
    let img = make_test_image(64, 64, 1);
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
        assert!(
            bad_cfg.validate().is_err() && detect_image_tiled(&model, &img, &nms, 0.5, &bad_cfg).is_err()
        );
    }
    let ok_cfg = OmniTileConfig::new(32, 32);
    for bad_alpha in [-0.01, 1.01, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert!(detect_image_tiled(&model, &img, &nms, bad_alpha, &ok_cfg).is_err());
    }
    for bad_nms in [
        NmsConfig { conf: -0.1, ..Default::default() },
        NmsConfig { conf: f32::NAN, ..Default::default() },
        NmsConfig { iou: 1.5, ..Default::default() },
        NmsConfig { max_det: 0, ..Default::default() },
    ] {
        assert!(detect_image_tiled(&model, &img, &bad_nms, 0.5, &ok_cfg).is_err());
    }
    for bad_img in &invalid_test_images(32) {
        assert!(detect_image_tiled(&model, bad_img, &nms, 0.5, &ok_cfg).is_err());
    }

    let base_lb = Letterbox::identity(32, 32);
    let sample_det = [det_xyxy(4.0, 4.0, 12.0, 12.0, 0.8, 0)];
    for bad_lb in [
        Letterbox { ratio: [0.0, 1.0], ..base_lb },
        Letterbox { ratio: [1.0, -1.0], ..base_lb },
        Letterbox { ratio: [f32::NAN, 1.0], ..base_lb },
        Letterbox { ratio: [1.0, f32::INFINITY], ..base_lb },
        Letterbox { pad: [f32::NAN, 0.0], ..base_lb },
        Letterbox { pad: [0.0, f32::INFINITY], ..base_lb },
    ] {
        assert!(unmap_tile_detections(&sample_det, &bad_lb, None, [32, 32]).is_err());
    }

    let strip_nms = NmsConfig { conf: 0.45, iou: 0.5, max_det: 20, ..Default::default() };
    let strip_cfg = OmniTileConfig::new(32, 32).with_overlap(0.25, 0.25);
    for (w, h, lbl) in [(24u32, 96u32, "strip-tall"), (96u32, 24u32, "strip-wide")] {
        let out = model.detect_image_tiled(&make_test_image(w, h, 15), &strip_nms, 0.5, &strip_cfg).unwrap();
        assert!(out.tile_count >= 2);
        assert_tiles_cover_image(&out.tiles, w, h);
        assert_dets_in_bounds(&out.detections, w, h, lbl);
    }
}

#[test]
fn gpu_batched_vs_unbatched_parity() {
    let Some(dev) = gpu() else { return };
    let mut model = clone_eval_on(&make_active_tiny_model([32, 32], 707), dev, DType::F32);
    let img = make_test_image(96, 64, 4);
    let nms = NmsConfig { conf: 0.45, iou: 0.5, max_det: 20, ..Default::default() };
    let cfg_b1 = OmniTileConfig::new(32, 32).with_overlap(0.25, 0.25).with_batch_tiles(1);
    let cfg_b4 = cfg_b1.clone().with_batch_tiles(4);

    let out_b1 = model.detect_image_tiled(&img, &nms, 0.5, &cfg_b1).unwrap();
    let out_b4 = model.detect_image_tiled(&img, &nms, 0.5, &cfg_b4).unwrap();
    assert!(!out_b1.detections.is_empty());
    assert_dets_in_bounds(&out_b1.detections, 96, 64, "gpu-b1");
    assert_dets_in_bounds(&out_b4.detections, 96, 64, "gpu-b4");
    assert_dets_close(&out_b1.detections, &out_b4.detections, 1e-3, 1e-2, "gpu b1 vs b4");

    if folo_core::backend::computes_f16(dev) {
        model.to_dtype(DType::F16).unwrap();
        let out_f16 = model.detect_image_tiled(&img, &nms, 0.5, &cfg_b4).unwrap();
        assert!(!out_f16.detections.is_empty());
        assert_dets_in_bounds(&out_f16.detections, 96, 64, "gpu-f16-b4");
    }
}
