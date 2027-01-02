//! Integration tests for SAHI-style tiled high-resolution detection (`folo_omni::detect_image_tiled`).

use crate::common::{prelude::*, *};
use folo_data::{Letterbox, LetterboxOptions};
use folo_vision::fusion::BoxFusion;
use folo_vision::tile::{TileMergeMetric, TileRect, merge_tiled_detections};
use folo_world::{WorldVae, WorldVaeConfig};

fn make_active_tiny_model(hw: [usize; 2], seed: u64) -> FoloOmniModel {
    let model = new_perturbed_model(tiny_disc_cfg(hw, 3, 2, 4).with_iou_head(true), seed);
    boost_cls_bias(&model, 0.25);
    model.eval();
    model
}

fn assert_tiles_cover_image(tiles: &[TileRect], img_w: u32, img_h: u32) {
    assert!(
        !tiles.is_empty()
            && tiles
                .iter()
                .all(|t| t.width > 0 && t.height > 0 && t.x + t.width <= img_w && t.y + t.height <= img_h)
            && (0..img_w).all(|x| tiles.iter().any(|t| x >= t.x && x < t.x + t.width))
            && (0..img_h).all(|y| tiles.iter().any(|t| y >= t.y && y < t.y + t.height))
    );
}

#[test]
fn coverage_unmapping_fast_path_and_batch_parity() {
    let nms = nms_conf_iou_max(0.45, 0.5, 40);
    let opts = LetterboxOptions::default();

    for (model_hw, img_w, img_h, tile_w, tile_h) in
        [([32, 32], 320u32, 180u32, 96u32, 96u32), ([64, 32], 180, 320, 64, 128)]
    {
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
        assert_dets_in_bounds(&out.detections, img_w, img_h, "rect");
        let lt = *out.tiles.last().unwrap();
        let tile_lb = Letterbox::compute(lt.width, lt.height, model_hw[0] as u32, model_hw[1] as u32, &opts);
        let local =
            [lt.width as f32 * 0.15, lt.height as f32 * 0.55, lt.width as f32 * 0.75, lt.height as f32 * 0.9];
        let [mx1, my1, mx2, my2] = tile_lb.map_xyxy(local);
        let mapped = unmap_tile_detections(
            &[det_xyxy(mx1, my1, mx2, my2, 0.9, 1)],
            &tile_lb,
            Some(lt),
            [img_w, img_h],
        )
        .unwrap();
        assert_box_close(
            mapped[0].bbox,
            Xyxy::new(
                lt.x as f32 + local[0],
                lt.y as f32 + local[1],
                lt.x as f32 + local[2],
                lt.y as f32 + local[3],
            ),
            1e-3,
            "tile_lb",
        );
    }

    let model = make_active_tiny_model([32, 32], 202);
    let exact_img = make_test_image(32, 32, 7);
    let direct = model.detect_image(&exact_img, &nms, 0.5).unwrap();
    let tiled = detect_image_tiled(
        &model,
        &exact_img,
        &nms,
        0.5,
        &OmniTileConfig::for_model(model.config()).with_full_image(true),
    )
    .unwrap();
    assert!(
        !direct.is_empty()
            && tiled.tile_count == 1
            && !tiled.full_frame_included
            && tiled.tiles == vec![TileRect { x: 0, y: 0, width: 32, height: 32 }]
    );
    assert_detections_bits_eq(
        &tiled.detections,
        &clip_and_sort_dets(direct, 32.0, 32.0, None),
        "small-exact",
    );
}

#[test]
fn latent_tiled_merging_and_validation() {
    let mut rng = Rng::seed(404);
    let mut vae_cfg = WorldVaeConfig::new(4, 4);
    (vae_cfg.base_channels, vae_cfg.groups, vae_cfg.latent_scale) = (8, 4, 0.18215);
    let vae = WorldVae::new(vae_cfg, &mut rng).unwrap();
    let omni =
        perturbed_model(tiny_disc_cfg([128, 128], 3, 2, 4).with_latent(4, 4).with_iou_head(true), &mut rng);
    boost_cls_bias(&omni, 0.25);
    let latent = LatentOmniModel::new(omni, vae).unwrap();
    latent.eval();

    let nms = nms_conf_iou_max(0.45, 0.5, 20);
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
    assert_dets_close(&out_b1.detections, &out_b4.detections, 1e-5, 1e-4, "latent b1 vs b4");
    assert!(latent.omni().detect_image_tiled(&img, &nms, 0.5, &cfg_b1).is_err());

    let exact_128 = make_test_image(128, 128, 2);
    let direct = latent.detect_image(&exact_128, &nms, 0.5).unwrap();
    let tiled_128 = latent.detect_image_tiled(&exact_128, &nms, 0.5, &cfg_b1).unwrap();
    assert!(tiled_128.tile_count == 1 && !tiled_128.full_frame_included);
    assert_dets_close(
        &tiled_128.detections,
        &clip_and_sort_dets(direct, 128.0, 128.0, None),
        1e-5,
        1e-4,
        "latent single",
    );

    let (full_box, frag, dup_a, dup_b) = (
        det_xyxy(80.0, 40.0, 240.0, 140.0, 0.92, 0),
        det_xyxy(80.0, 40.0, 150.0, 140.0, 0.81, 0),
        det_xyxy(260.0, 60.0, 290.0, 90.0, 0.86, 1),
        det_xyxy(262.0, 61.0, 292.0, 91.0, 0.78, 1),
    );
    let ios_cfg = OmniTileConfig::new(128, 128)
        .with_merge_metric(TileMergeMetric::Ios)
        .with_merge_threshold(0.5)
        .with_merge_fusion(BoxFusion::Vote);
    let merged_ios = merge_tiled_detections(
        vec![frag, full_box, dup_b, dup_a, det_xyxy(f32::NAN, 10.0, 20.0, 30.0, 0.99, 0)],
        320,
        180,
        &ios_cfg.tile,
    )
    .unwrap();
    assert!(
        merged_ios.len() == 2
            && merged_ios[0].bbox == full_box.bbox
            && merged_ios[1].bbox.x1 > 260.0
            && merged_ios[1].bbox.x1 < 262.0
    );
    assert_eq!(
        merge_tiled_detections(
            vec![frag, full_box, dup_b, dup_a],
            320,
            180,
            &ios_cfg.with_merge_metric(TileMergeMetric::Iou).tile
        )
        .unwrap()
        .len(),
        3
    );

    let model = make_active_tiny_model([32, 32], 505);
    let with_full = OmniTileConfig::new(32, 32)
        .with_full_image(true)
        .with_merge_metric(TileMergeMetric::Ios)
        .with_merge_fusion(BoxFusion::Sebf)
        .with_max_det(5);
    let img96 = make_test_image(96, 64, 13);
    let (ow, owo) = (
        model.detect_image_tiled(&img96, &nms, 0.5, &with_full).unwrap(),
        model.detect_image_tiled(&img96, &nms, 0.5, &with_full.with_full_image(false)).unwrap(),
    );
    assert!(
        ow.full_frame_included
            && !owo.full_frame_included
            && ow.detections.len() <= 5
            && owo.detections.len() <= 5
    );

    let ok_cfg = OmniTileConfig::new(32, 32);
    let img64 = make_test_image(64, 64, 1);
    assert!(detect_image_tiled(&model, &img64, &nms, 0.5, &OmniTileConfig::new(0, 32)).is_err());
    assert!(detect_image_tiled(&model, &img64, &nms, f32::NAN, &ok_cfg).is_err());
    assert!(detect_image_tiled(&model, &invalid_test_images(32)[0], &nms, 0.5, &ok_cfg).is_err());
}

#[test]
fn gpu_batched_vs_unbatched_parity() {
    let Some(dev) = gpu() else { return };
    let mut model = clone_eval_on(&make_active_tiny_model([32, 32], 707), dev, DType::F32);
    let img = make_test_image(96, 64, 4);
    let nms = nms_conf_iou_max(0.45, 0.5, 20);
    let cfg_b1 = OmniTileConfig::new(32, 32).with_overlap(0.25, 0.25).with_batch_tiles(1);
    let cfg_b4 = cfg_b1.clone().with_batch_tiles(4);

    let (out_b1, out_b4) = (
        model.detect_image_tiled(&img, &nms, 0.5, &cfg_b1).unwrap(),
        model.detect_image_tiled(&img, &nms, 0.5, &cfg_b4).unwrap(),
    );
    assert!(!out_b1.detections.is_empty());
    assert_dets_in_bounds(&out_b1.detections, 96, 64, "gpu-b1");
    assert_dets_close(&out_b1.detections, &out_b4.detections, 1e-3, 1e-2, "gpu b1 vs b4");
    if folo_core::backend::computes_f16(dev) {
        model.to_dtype(DType::F16).unwrap();
        let out_f16 = model.detect_image_tiled(&img, &nms, 0.5, &cfg_b4).unwrap();
        assert!(!out_f16.detections.is_empty());
        assert_dets_in_bounds(&out_f16.detections, 96, 64, "gpu-f16-b4");
    }
}
