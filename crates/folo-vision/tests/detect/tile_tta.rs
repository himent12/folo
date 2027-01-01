//! End-to-end integration tests for SAHI tiled inference and Test-Time Augmentation (`Predictor`).

use crate::common::{
    assert_dets_close, assert_in_bounds, assert_sorted_scores, det, fused_v1, gpu::noisy_image, gpu_dev,
    gpu_lock, pcfg, rect_pattern_image, v1_pred,
};
use crate::{assert_timing_sum, batch_det_bits, build_v2_biased, q8_v1_pred};
use folo_data::Image;
use folo_test_support::TestDir;
use folo_vision::fusion::{BoxFusion, ScoreRule};
use folo_vision::model::HeadMode;
use folo_vision::predict::ImageView;
use folo_vision::tile::{TileRect, TiledBoxes, compute_tiles, crop_tile, merge_tiled_detections};
use folo_vision::{
    Detection, PredictConfig, PredictOptions, Prediction, Predictor, TileConfig, TileMergeMetric, TtaConfig,
};

fn tile_cfg(sz: u32, ov: f32, full: bool, tb: usize, max_det: usize) -> TileConfig {
    TileConfig {
        tile_width: sz,
        tile_height: sz,
        overlap_x: ov,
        overlap_y: ov,
        full_image: full,
        tile_batch: tb,
        max_det,
        ..Default::default()
    }
}

fn manual_multiscale_tta(
    preds: &[&Predictor],
    img: &Image,
    cfg: &TtaConfig,
    iou: f32,
    max_det: usize,
    batched: bool,
) -> Vec<Detection> {
    let flipped = img.oriented(2);
    let mut manual = Vec::new();
    for p in preds {
        let (d0, d1) = if batched {
            let mut pair = p.predict_batch(&[img.clone(), flipped.clone()]).unwrap();
            (pair.remove(0).detections, pair.remove(0).detections)
        } else {
            (p.predict(img).unwrap().detections, p.predict(&flipped).unwrap().detections)
        };
        manual.extend(d0);
        manual.extend(
            d1.into_iter()
                .map(|d| Detection { bbox: folo_vision::tta::unflip_xyxy_h(d.bbox, img.width), ..d }),
        );
    }
    folo_vision::tta::merge_tta_detections(manual, img.width, img.height, cfg, iou, max_det).unwrap()
}

#[test]
fn sahi_tiled_parity_f32_int8_o2o_batched_and_gpu() {
    // Small image degrades to exact single pass + max_det cap
    let (pred, small) = (v1_pred(2, HeadMode::O2m, 5, true, pcfg(64, 0.0, 50)), rect_pattern_image(64, 48));
    let direct = pred.predict(&small).unwrap();
    assert!(!direct.detections.is_empty());
    assert_eq!(
        pred.predict_tiled(&small, &TileConfig { max_det: 50, ..TileConfig::new(96) }).unwrap().detections,
        direct.detections
    );
    assert_eq!(
        pred.predict_tiled(&small, &TileConfig { max_det: 3, ..TileConfig::new(96) }).unwrap().detections,
        direct.detections[..direct.detections.len().min(3)]
    );

    // Batch-invariance across f32, int8, o2o, and merge modes
    let img = rect_pattern_image(192, 128);
    let m = fused_v1("n", 2, HeadMode::O2m, 19, true);
    let pred_f32 = Predictor::new(m.fused_eval_clone().unwrap(), pcfg(64, 0.0, 30)).unwrap();
    let base_cfg = TileConfig {
        merge_metric: TileMergeMetric::Ios,
        merge_threshold: 0.5,
        merge_fusion: BoxFusion::Vote,
        ..tile_cfg(80, 0.25, true, 1, 40)
    };
    let ref_out = pred_f32.predict_tiled(&img, &base_cfg).unwrap();
    assert!(
        (ref_out.width, ref_out.height) == (192, 128)
            && !ref_out.detections.is_empty()
            && ref_out.detections.len() <= 40
    );
    assert_in_bounds(&ref_out.detections, 192, 128, 0.0);
    for tb in [2usize, 4, 16] {
        assert_eq!(
            pred_f32
                .predict_tiled(&img, &TileConfig { tile_batch: tb, ..base_cfg.clone() })
                .unwrap()
                .detections,
            ref_out.detections
        );
    }
    for (merge_metric, merge_fusion, full_image) in [
        (TileMergeMetric::Iou, BoxFusion::None, false),
        (TileMergeMetric::Ios, BoxFusion::Sebf, true),
        (TileMergeMetric::Iou, BoxFusion::Sebf, false),
    ] {
        let out = pred_f32
            .predict_tiled(&img, &TileConfig { merge_metric, merge_fusion, full_image, ..base_cfg.clone() })
            .unwrap();
        assert!(!out.detections.is_empty());
        assert_in_bounds(&out.detections, 192, 128, 0.0);
    }

    for (tag, p) in [
        ("int8", q8_v1_pred(19, 20, true, pcfg(64, 0.0, 30))),
        ("o2o", v1_pred(3, HeadMode::O2o, 29, true, pcfg(64, 0.0, 20))),
    ] {
        let a = p.predict_tiled(&img, &TileConfig { tile_batch: 1, ..base_cfg.clone() }).unwrap();
        let b = p.predict_tiled(&img, &TileConfig { tile_batch: 8, ..base_cfg.clone() }).unwrap();
        assert!(!a.detections.is_empty() && a.detections == b.detections, "{tag}");
        assert_in_bounds(&a.detections, 192, 128, 0.0);
    }

    // Batched uniform & mixed aspect (rect + square) + optional GPU parity
    let pred_sq =
        Predictor::new(m.fused_eval_clone().unwrap(), PredictConfig { rect: false, ..pcfg(64, 0.0, 25) })
            .unwrap();
    let uniform: Vec<_> = (0..3u32)
        .map(|i| {
            let mut im = rect_pattern_image(160, 160);
            im.fill_rect(20 + (i as i64) * 18, 25, 48 + (i as i64) * 18, 55, [210, 60 + (i as u8) * 35, 220]);
            im
        })
        .collect();
    for full in [true, false] {
        let cfg = tile_cfg(80, 0.25, full, 1, 20);
        let singles: Vec<_> = uniform.iter().map(|im| pred_f32.predict_tiled(im, &cfg).unwrap()).collect();
        for tb in [1usize, 3, 16] {
            let batch = pred_f32
                .predict_batch_tiled(&uniform, &TileConfig { tile_batch: tb, ..cfg.clone() })
                .unwrap();
            assert!(
                batch.len() == uniform.len()
                    && batch.iter().zip(&singles).all(|(g, w)| g.detections == w.detections)
            );
        }
    }
    let mixed = [(64, 48), (180, 96), (96, 180), (180, 35)].map(|(w, h)| rect_pattern_image(w, h));
    for pred in [&pred_f32, &pred_sq] {
        let cfg = tile_cfg(80, 0.2, true, 4, 12);
        let batch = pred.predict_batch_tiled(&mixed, &cfg).unwrap();
        for (got, im) in batch.iter().zip(&mixed) {
            assert_eq!(got.detections, pred.predict_tiled(im, &cfg).unwrap().detections);
            assert_timing_sum(&got.timing);
        }
    }

    let _lock = gpu_lock();
    if let Some(dev) = gpu_dev() {
        let mut mg = m.fused_eval_clone().unwrap();
        mg.to_device(dev).unwrap();
        let pg = Predictor::new(mg, pcfg(64, 0.0, 20)).unwrap();
        let gcfg = tile_cfg(80, 0.25, true, 6, 15);
        for (got, im) in pg.predict_batch_tiled(&uniform[..2], &gcfg).unwrap().iter().zip(&uniform[..2]) {
            assert_dets_close(
                &got.detections,
                &pg.predict_tiled(im, &gcfg).unwrap().detections,
                1e-3,
                0.25,
                "gpu sahi",
            );
        }
    }
}

/// Tiled prediction with an owned copy of every tile, from the public parts.
fn predict_copied_tiles(p: &Predictor, img: &Image, cfg: &TileConfig) -> Vec<Detection> {
    let (mut boxes, mut all) = (TiledBoxes::new(img.width, img.height), Vec::new());
    let mut add = |tile: Option<TileRect>, dets: Vec<Detection>| {
        all.extend(dets.iter().copied());
        boxes.add(tile, dets);
    };
    for rects in compute_tiles(img.width, img.height, cfg).unwrap().chunks(cfg.tile_batch) {
        let copies: Vec<_> = rects.iter().map(|&r| crop_tile(img, r).unwrap()).collect();
        for (&r, pred) in rects.iter().zip(p.predict_batch(&copies).unwrap()) {
            let (x, y) = (r.x as f32, r.y as f32);
            let moved = pred.detections.into_iter().map(|d| Detection { bbox: d.bbox.translate(x, y), ..d });
            add(Some(r), moved.collect());
        }
    }
    if cfg.full_image {
        add(None, p.predict(img).unwrap().detections);
    }
    let merged = boxes.merge(cfg).unwrap();
    // The comparison is only worth something if boxes that are cut between tiles make a difference.
    assert_ne!(merged, merge_tiled_detections(all, img.width, img.height, cfg).unwrap());
    merged
}

/// The pixels of `img` with `channels` bytes per pixel and `pad` more per row. Alpha and padding are noise.
fn packed(img: &Image, channels: usize, bgr: bool, pad: usize) -> (Vec<u8>, usize) {
    let stride = img.width as usize * channels + pad;
    let mut out: Vec<u8> = (0..stride * img.height as usize).map(|i| ((i * 89) >> 3) as u8).collect();
    for (row, src) in out.chunks_exact_mut(stride).zip(img.data.chunks_exact(img.width as usize * 3)) {
        for (o, p) in row.chunks_exact_mut(channels).zip(src.as_chunks::<3>().0) {
            o[..3].copy_from_slice(p);
            if bgr {
                o.swap(0, 2);
            }
        }
    }
    (out, stride)
}

#[track_caller]
fn assert_tiles_match_copies(p: &Predictor, cfg: &TileConfig, tag: &str) {
    let imgs = [noisy_image(300, 200, 1), noisy_image(210, 301, 2)];
    let want: Vec<_> = imgs.iter().map(|img| predict_copied_tiles(p, img, cfg)).collect();
    assert!(want.iter().all(|d| !d.is_empty()), "{tag}: nothing to compare");
    let bits =
        |preds: Vec<Prediction>| batch_det_bits(&preds.into_iter().map(|p| p.detections).collect::<Vec<_>>());

    let buffers = imgs.each_ref().map(|img| {
        [
            packed(img, 3, false, 5),
            packed(img, 4, false, 0),
            packed(img, 3, true, 0),
            packed(img, 4, true, 12),
        ]
    });
    let views: Vec<[ImageView<'_>; 5]> = imgs
        .iter()
        .zip(&buffers)
        .map(|(img, [rgb, rgba, bgr, bgra])| {
            let (w, h) = (img.width, img.height);
            [
                img.into(),
                ImageView::rgb_with_stride(w, h, &rgb.0, rgb.1).unwrap(),
                ImageView::rgba(w, h, &rgba.0).unwrap(),
                ImageView::bgr(w, h, &bgr.0).unwrap(),
                ImageView::bgra_with_stride(w, h, &bgra.0, bgra.1).unwrap(),
            ]
        })
        .collect();
    for ((img, want), views) in imgs.iter().zip(&want).zip(&views) {
        let (w, h) = (img.width, img.height);
        let want = batch_det_bits(std::slice::from_ref(want));
        assert_eq!(bits(vec![p.predict_tiled(img, cfg).unwrap()]), want, "{tag} {w}x{h}");
        for (i, &view) in views.iter().enumerate() {
            let got = p.predict_tiled_view(view, cfg).unwrap();
            assert_eq!((got.width, got.height), (w, h));
            assert_timing_sum(&got.timing);
            assert_eq!(bits(vec![got]), want, "{tag} view {i} {w}x{h}");
        }
    }
    // Two sizes and two formats in one batch.
    let owned = bits(p.predict_batch_tiled(&imgs, cfg).unwrap());
    for i in 0..5 {
        let batch = [views[0][i], views[1][(i + 1) % 5]];
        assert_eq!(bits(p.predict_batch_tiled_views(&batch, cfg).unwrap()), owned, "{tag} batch {i}");
    }
}

/// Tiles of 64 pixels are used as they are, those of 80 are resampled and those of 128 are averaged.
/// The copies get a limit of 300, because tiles give that many boxes to the merge also with a `max_det` of 40.
#[test]
fn borrowed_tiles_predict_like_owned_copies() {
    let v2 = Predictor::new_v2(build_v2_biased(5, 2, HeadMode::O2m, false), pcfg(64, 0.0, 300)).unwrap();
    for (tag, p) in [
        ("v1 o2m", v1_pred(2, HeadMode::O2m, 3, true, pcfg(64, 0.0, 300))),
        ("v1 o2o", v1_pred(2, HeadMode::O2o, 3, true, pcfg(64, 0.0, 300))),
        ("v2", v2),
        ("int8", q8_v1_pred(3, 4, true, pcfg(64, 0.0, 300))),
    ] {
        for (size, full, batch) in [(64, true, 4), (80, false, 3), (128, true, 1)] {
            assert_tiles_match_copies(&p, &tile_cfg(size, 0.25, full, batch, 40), &format!("{tag} {size}"));
        }
    }

    let _lock = gpu_lock();
    if let Some(dev) = gpu_dev() {
        let mut m = fused_v1("n", 2, HeadMode::O2m, 3, true);
        m.to_device(dev).unwrap();
        let p = Predictor::new(m, pcfg(64, 0.0, 300)).unwrap();
        for (size, full) in [(64, true), (80, true), (128, false)] {
            assert_tiles_match_copies(&p, &tile_cfg(size, 0.25, full, 4, 40), &format!("gpu {size}"));
        }
    }
}

#[test]
fn borrowed_tiles_keep_the_error_contract() {
    let p = v1_pred(2, HeadMode::O2m, 5, true, pcfg(64, 0.0, 20));
    let (img, cfg) = (noisy_image(90, 40, 1), tile_cfg(64, 0.2, true, 4, 20));
    assert!(p.predict_batch_tiled_views(&[], &cfg).unwrap().is_empty());
    let bad_cfg = TileConfig { tile_batch: 0, ..cfg.clone() };
    let (empty, short) = (
        Image { width: 0, height: 4, data: Vec::new() },
        Image { width: 90, height: 40, data: vec![0; img.data.len() - 1] },
    );
    for err in [
        p.predict_batch_tiled_views(&[], &bad_cfg).unwrap_err(),
        p.predict_tiled_view((&img).into(), &bad_cfg).unwrap_err(),
        p.predict_tiled_view((&empty).into(), &cfg).unwrap_err(),
        p.predict_batch_tiled_views(&[(&img).into(), (&short).into()], &cfg).unwrap_err(),
    ] {
        assert!(matches!(err, folo_vision::Error::Config(_)), "{err}");
    }
    // An image that fits in one tile is predicted as a whole.
    let small = noisy_image(60, 33, 2);
    let (rgba, _) = packed(&small, 4, false, 0);
    let got = p.predict_tiled_view(ImageView::rgba(60, 33, &rgba).unwrap(), &cfg).unwrap();
    assert_eq!(got.detections, p.predict(&small).unwrap().detections);
}

#[test]
fn tta_multiscale_parity_f32_int8_o2o_and_gpu() {
    let (img, pred) = (rect_pattern_image(128, 96), v1_pred(2, HeadMode::O2m, 13, false, pcfg(64, 0.0, 30)));
    // Single-view identity & cap
    let direct = pred.predict(&img).unwrap();
    let id = TtaConfig { hflip: false, scales: vec![1.0], ..Default::default() };
    assert_eq!(pred.predict_tta(&img, &id).unwrap().detections, direct.detections);
    assert_eq!(
        pred.predict_tta(&img, &TtaConfig { max_det: Some(4), ..id }).unwrap().detections,
        direct.detections[..direct.detections.len().min(4)]
    );

    // Order invariance across fusion modes + hflip equivariance
    for fusion in [BoxFusion::Vote, BoxFusion::Sebf, BoxFusion::None] {
        let a = TtaConfig {
            hflip: true,
            scales: vec![0.5, 1.0, 1.5],
            merge_iou: Some(0.5),
            merge_fusion: fusion,
            class_agnostic: false,
            max_det: Some(25),
        };
        let b = TtaConfig { scales: vec![1.5, 0.5, 1.0], ..a.clone() };
        let (oa, ob) = (pred.predict_tta(&img, &a).unwrap(), pred.predict_tta(&img, &b).unwrap());
        assert!(oa.detections == ob.detections && !oa.detections.is_empty() && oa.detections.len() <= 25);
        assert_sorted_scores(&oa.detections);
        assert_in_bounds(&oa.detections, 128, 96, 0.0);
    }
    let mut grad = Image::new(128, 96, [0; 3]);
    for y in 0..96u32 {
        for x in 0..128u32 {
            grad.set_pixel(
                x,
                y,
                [((x * 2 + y) % 256) as u8, ((x + y * 3) % 256) as u8, (((x * 5) ^ (y * 7)) % 256) as u8],
            );
        }
    }
    grad.fill_rect(12, 16, 46, 54, [245, 30, 30]);
    let (orig, mir) = (
        pred.predict_tta(&grad, &TtaConfig::flip_only()).unwrap(),
        pred.predict_tta(&grad.oriented(2), &TtaConfig::flip_only()).unwrap(),
    );
    let unflipped: Vec<_> = mir
        .detections
        .into_iter()
        .map(|d| Detection { bbox: folo_vision::tta::unflip_xyxy_h(d.bbox, grad.width), ..d })
        .collect();
    assert_dets_close(&orig.detections, &unflipped, 1e-6, 1e-3, "tta hflip equivariance");

    // int8 & o2o determinism
    let pred_q8 = q8_v1_pred(13, 21, false, pcfg(64, 0.0, 30));
    let q8_cfg = TtaConfig::multi_scale(vec![1.0, 1.5]);
    let (q8_a, q8_b) =
        (pred_q8.predict_tta(&img, &q8_cfg).unwrap(), pred_q8.predict_tta(&img, &q8_cfg).unwrap());
    assert!(!q8_a.detections.is_empty() && q8_a.detections == q8_b.detections);
    let pred_o2o = v1_pred(3, HeadMode::O2o, 31, false, pcfg(64, 0.0, 20));
    let o2o_out = pred_o2o.predict_tta(&img, &TtaConfig::multi_scale(vec![0.5, 1.0])).unwrap();
    assert!(!o2o_out.detections.is_empty() && o2o_out.detections.iter().all(|d| d.class < 3));

    // Exact multi-scale manual reference parity + noflip batch + GPU zero-reupload parity
    let mk = |sz| v1_pred(2, HeadMode::O2m, 53, false, PredictConfig { iou: 0.6, ..pcfg(sz, 0.0, 20) });
    let (p64, p32, p96) = (mk(64), mk(32), mk(96));
    let ms = TtaConfig {
        hflip: true,
        scales: vec![0.5, 1.5],
        merge_iou: Some(0.55),
        merge_fusion: BoxFusion::Vote,
        class_agnostic: false,
        max_det: Some(15),
    };
    let got = p64.predict_tta(&img, &ms).unwrap();
    assert_eq!(got.detections, manual_multiscale_tta(&[&p32, &p96], &img, &ms, 0.6, 20, false));
    let noflip = TtaConfig { hflip: false, scales: vec![0.5, 1.5], ..Default::default() };
    let mut img2 = rect_pattern_image(128, 96);
    img2.fill_rect(30, 10, 70, 50, [60, 180, 240]);
    let pair = [img.clone(), img2.clone()];
    for (p, im) in p64.predict_batch_tta(&pair, &noflip).unwrap().iter().zip(&pair) {
        assert_eq!(p.detections, p64.predict_tta(im, &noflip).unwrap().detections);
        assert_timing_sum(&p.timing);
    }

    let _lock = gpu_lock();
    if let Some(dev) = gpu_dev() {
        let base = fused_v1("n", 2, HeadMode::O2m, 71, false);
        let mk_g = |sz| {
            let mut m = base.fused_eval_clone().unwrap();
            m.to_device(dev).unwrap();
            Predictor::new(m, PredictConfig { iou: 0.6, ..pcfg(sz, 0.0, 15) }).unwrap()
        };
        let (g64, g32, g96) = (mk_g(64), mk_g(32), mk_g(96));
        let single = g64.predict_tta(&img, &ms).unwrap();
        assert_eq!(single.detections, manual_multiscale_tta(&[&g32, &g96], &img, &ms, 0.6, 15, true));
        let batch = g64.predict_batch_tta(&[img, img2.clone()], &ms).unwrap();
        assert_dets_close(&batch[0].detections, &single.detections, 1e-3, 0.25, "gpu tta[0]");
        assert_dets_close(
            &batch[1].detections,
            &g64.predict_tta(&img2, &ms).unwrap().detections,
            1e-3,
            0.25,
            "gpu tta[1]",
        );
    }
}

#[test]
fn sahi_and_tta_max_det_override_options_and_errors() {
    // max_det override above & below PredictConfig (including ScoreRule::Consensus)
    let m = fused_v1("n", 2, HeadMode::O2m, 71, true);
    let pred_lo =
        Predictor::new(m.fused_eval_clone().unwrap(), PredictConfig { iou: 0.9, ..pcfg(64, 0.0, 2) })
            .unwrap();
    let pred_ref = Predictor::new(m, PredictConfig { iou: 0.9, ..pcfg(64, 0.0, 12) }).unwrap();
    let img = rect_pattern_image(64, 64);
    let want = pred_ref.predict(&img).unwrap().detections;
    assert!(want.len() > 2);
    let t_hi = TileConfig { tile_width: 128, tile_height: 128, max_det: 12, ..Default::default() };
    let t_lo = TileConfig { max_det: 1, ..t_hi.clone() };
    let a_hi = TtaConfig { hflip: false, scales: vec![1.0], max_det: Some(12), ..Default::default() };
    let a_lo = TtaConfig { max_det: Some(1), ..a_hi.clone() };
    assert_eq!(pred_lo.predict_tiled(&img, &t_hi).unwrap().detections, want);
    assert_eq!(pred_lo.predict_batch_tiled(std::slice::from_ref(&img), &t_hi).unwrap()[0].detections, want);
    assert_eq!(pred_lo.predict_tta(&img, &a_hi).unwrap().detections, want);
    assert_eq!(pred_lo.predict_batch_tta(std::slice::from_ref(&img), &a_hi).unwrap()[0].detections, want);

    let pred_cons = v1_pred(
        2,
        HeadMode::O2m,
        73,
        true,
        PredictConfig { iou: 0.7, score: ScoreRule::Consensus, ..pcfg(64, 0.0, 12) },
    );
    let mut cap1 = pred_cons.predict(&img).unwrap().detections;
    cap1.truncate(1);
    assert_eq!(pred_cons.predict_tiled(&img, &t_lo).unwrap().detections, cap1);
    assert_eq!(pred_cons.predict_tta(&img, &a_lo).unwrap().detections, cap1);

    // Strict `>` merge boundary check
    let (a, b) = (det(0., 0., 20., 10., 0.9, 0), det(10., 0., 30., 10., 0.8, 0));
    let mcfg = TileConfig {
        merge_metric: TileMergeMetric::Ios,
        merge_threshold: folo_vision::boxes::box_iou(&a.bbox, &b.bbox),
        merge_fusion: BoxFusion::Vote,
        ..Default::default()
    };
    let merged = folo_vision::tile::merge_tiled_detections(vec![a, b], 100, 100, &mcfg).unwrap();
    assert!(merged.len() == 1 && merged[0].bbox == a.bbox);

    // File + PredictOptions parity + error paths
    let dir = TestDir::new("tile-tta-opts");
    let img_path = dir.join("scene.png");
    let big = rect_pattern_image(160, 96);
    folo_data::write_image(&big, &img_path, folo_data::ImageFormat::Png).unwrap();
    let tcfg =
        TileConfig { tile_width: 80, tile_height: 80, overlap_x: 0.2, overlap_y: 0.2, ..Default::default() };
    let acfg = TtaConfig::multi_scale(vec![0.5, 1.0]);
    assert_eq!(
        pred_ref.predict_with_options(&big, &PredictOptions::default()).unwrap().detections,
        pred_ref.predict(&big).unwrap().detections
    );
    assert_eq!(
        pred_ref
            .predict_file_with_options(&img_path, &PredictOptions::with_tile(tcfg.clone()))
            .unwrap()
            .detections,
        pred_ref.predict_file_tiled(&img_path, &tcfg).unwrap().detections
    );
    assert_eq!(
        pred_ref
            .predict_file_with_options(&img_path, &PredictOptions::with_tta(acfg.clone()))
            .unwrap()
            .detections,
        pred_ref.predict_file_tta(&img_path, &acfg).unwrap().detections
    );
    assert!(
        pred_ref.predict_batch_tiled(&[], &tcfg).unwrap().is_empty()
            && pred_ref.predict_batch_tta(&[], &acfg).unwrap().is_empty()
    );

    let bad_t = TileConfig { overlap_x: 1.0, ..tcfg };
    let bad_a = TtaConfig { scales: vec![-0.5], ..Default::default() };
    let conflict = PredictOptions { tta: Some(acfg.clone()), tile: Some(TileConfig::default()) };
    assert!(
        pred_ref.predict_tiled(&big, &bad_t).is_err() && pred_ref.predict_batch_tiled(&[], &bad_t).is_err()
    );
    assert!(pred_ref.predict_tta(&big, &bad_a).is_err() && pred_ref.predict_batch_tta(&[], &bad_a).is_err());
    assert!(
        pred_ref.predict_with_options(&big, &conflict).is_err()
            && pred_ref.predict_file_with_options(&img_path, &conflict).is_err()
    );
    for bad_img in
        [Image { width: 0, height: 64, data: vec![] }, Image { width: 64, height: 64, data: vec![0; 10] }]
    {
        assert!(
            pred_ref.predict_tiled(&bad_img, &t_hi).is_err()
                && pred_ref.predict_tta(&bad_img, &acfg).is_err()
        );
    }
}

/// Each view is cut after its score rule, and the merged list after the views.
#[test]
fn a_small_max_det_gives_the_first_boxes_with_tiles_and_views() {
    let img = rect_pattern_image(192, 128);
    let model = fused_v1("n", 2, HeadMode::O2m, 19, true);
    // At these merge thresholds no box replaces or moves one of another view, so only the cuts matter.
    let tile = TileConfig {
        merge_threshold: 1.0,
        merge_fusion: BoxFusion::None,
        ..tile_cfg(80, 0.25, true, 4, 300)
    };
    let tta = TtaConfig { merge_iou: Some(1.0), merge_fusion: BoxFusion::None, ..TtaConfig::flip_only() };
    let run = |max_det: usize, tiled: bool| {
        let cfg =
            PredictConfig { score: ScoreRule::DflRank, fusion: BoxFusion::Sebf, ..pcfg(64, 0.0, max_det) };
        let pred = Predictor::new(model.fused_eval_clone().unwrap(), cfg).unwrap();
        let out = if tiled {
            pred.predict_tiled(&img, &TileConfig { max_det, ..tile.clone() })
        } else {
            pred.predict_tta(&img, &tta)
        };
        out.unwrap().detections
    };
    for tiled in [true, false] {
        let all = run(300, tiled);
        assert!(all.len() > 10, "tiled={tiled}: {} boxes", all.len());
        for max_det in [1, 2, 5, 10] {
            assert_eq!(run(max_det, tiled), all[..max_det], "tiled={tiled} max_det={max_det}");
        }
    }
}

#[test]
fn fitting_one_view_uses_real_pixels_and_falls_back_for_mixed_targets() {
    let make = |imgsz, rect| {
        let cfg = PredictConfig { rect, ..pcfg(imgsz, 0., 12) };
        v1_pred(2, HeadMode::O2m, 47, false, cfg)
    };
    let pred = make(96, false);
    assert!(pred.predict_batch_fit_area(&[], false).unwrap().is_empty());

    // At 2:1, a 128 × 64 canvas fits in the 96² budget without padding.
    let wide = [rect_pattern_image(128, 64), rect_pattern_image(90, 45)];
    let fitted = pred.predict_batch_fit_area(&wide, true).unwrap();
    let reference = make(128, true).predict_batch_refined_edges(&wide).unwrap();
    assert_eq!(fitted.len(), wide.len());
    for (p, r) in fitted.iter().zip(reference) {
        assert!(!p.detections.is_empty());
        assert_eq!(p.detections, r.detections);
    }
    let single = pred.predict_fit_area(&wide[0], true).unwrap();
    assert_dets_close(&single.detections, &fitted[0].detections, 1e-5, 1e-3, "fit area");

    let mixed = [rect_pattern_image(128, 64), rect_pattern_image(64, 128)];
    let actual = pred.predict_batch_fit_area(&mixed, false).unwrap();
    assert_eq!(actual.len(), mixed.len());
    for (p, r) in actual.iter().zip(pred.predict_batch(&mixed).unwrap()) {
        assert_eq!(p.detections, r.detections);
    }
}

#[track_caller]
fn assert_view_batches(
    pred: &Predictor,
    label: &str,
    batch: impl Fn(&Predictor, &[Image]) -> folo_vision::Result<Vec<Prediction>>,
    one: impl Fn(&Predictor, &Image) -> folo_vision::Result<Prediction>,
) {
    let images = [(37, 81), (127, 41), (64, 64)].map(|(w, h)| rect_pattern_image(w, h));
    let results = batch(pred, &images).unwrap();
    assert_eq!(results.len(), images.len());
    for (img, output) in images.iter().zip(results) {
        assert_eq!((img.width, img.height), (output.width, output.height));
        assert_timing_sum(&output.timing);
        let single = one(pred, img).unwrap();
        assert!(!output.detections.is_empty() && output.detections.len() <= 20);
        assert_sorted_scores(&output.detections);
        assert_in_bounds(&output.detections, img.width, img.height, 0.);
        assert_dets_close(&output.detections, &single.detections, 1e-5, 1e-3, label);
    }

    let q8 = q8_v1_pred(13, 21, false, pcfg(64, 0., 12));
    let img = &images[0];
    let out = one(&q8, img).unwrap();
    assert!(!out.detections.is_empty());
    assert_eq!(out.detections, batch(&q8, &images).unwrap()[0].detections);
    assert_in_bounds(&out.detections, img.width, img.height, 0.);
}

#[test]
fn paired_batch_matches_single_images_across_aspect_ratios() {
    let cfg = PredictConfig { score: ScoreRule::DflRank, fusion: BoxFusion::Sebf, ..pcfg(64, 0., 20) };
    let pred = v1_pred(2, HeadMode::O2m, 47, true, cfg);
    assert!(pred.predict_batch_paired(&[], 64).unwrap().is_empty());
    assert!(pred.predict_batch_paired(&[], 63).is_err());

    assert_view_batches(
        &pred,
        "paired views",
        |p, images| p.predict_batch_paired(images, 96),
        |p, image| p.predict_paired(image, 96),
    );
}

#[test]
fn pyramid_batch_matches_single_images_across_aspect_ratios() {
    let cfg = PredictConfig { score: ScoreRule::DflRank, fusion: BoxFusion::Sebf, ..pcfg(64, 0., 20) };
    let pred = v1_pred(2, HeadMode::O2m, 47, true, cfg);
    let sizes = [64, 96, 128, 64];
    assert!(pred.predict_batch_pyramid(&[], sizes).unwrap().is_empty());
    for bad in [[0, 64, 64, 64], [64, 95, 64, 64], [64, 64, 8193, 64], [64, 64, 64, 33]] {
        assert!(pred.predict_batch_pyramid(&[], bad).is_err());
    }

    assert_view_batches(
        &pred,
        "four views",
        |p, images| p.predict_batch_pyramid(images, sizes),
        |p, image| p.predict_pyramid(image, sizes),
    );
}

#[test]
fn refined_pyramid_uses_only_evidence_from_the_same_image() {
    let sizes = [64, 96, 64, 96];
    let images = [(37, 81), (127, 41)].map(|(w, h)| rect_pattern_image(w, h));
    let cfg = || PredictConfig { score: ScoreRule::DflRank, fusion: BoxFusion::Sebf, ..pcfg(64, 0., 12) };
    for pred in [v1_pred(2, HeadMode::O2m, 47, true, cfg()), q8_v1_pred(13, 21, false, cfg())] {
        let paired = pred.predict_batch_refined_pyramid(&images, sizes).unwrap();
        assert_eq!(paired.len(), images.len());
        for (out, img) in paired.iter().zip(&images) {
            let single = pred.predict_refined_pyramid(img, sizes).unwrap();
            assert!(!out.detections.is_empty() && out.detections.len() <= 12);
            assert_sorted_scores(&out.detections);
            assert_in_bounds(&out.detections, img.width, img.height, 0.);
            assert_dets_close(&out.detections, &single.detections, 1e-5, 1e-3, "refined views");
        }
    }
}

#[test]
fn tta_hflip_predictor_and_val_parity_single_and_pyramid() {
    use folo_data::{Dataset, Format, ImageFormat, Split};
    use folo_vision::model::Detector;
    use folo_vision::val::{
        ValConfig, validate_detector, validate_pyramid_detector, validate_refined_edges_detector,
        validate_refined_pyramid_detector,
    };
    use std::sync::Arc;

    let dir = TestDir::new("tta-hflip-val");
    let img_dir = dir.join("images/val");
    let lbl_dir = dir.join("labels/val");
    std::fs::create_dir_all(&img_dir).unwrap();
    std::fs::create_dir_all(&lbl_dir).unwrap();
    std::fs::write(
        dir.join("data.yaml"),
        "path: .\ntrain: images/val\nval: images/val\nnames: [circle, square]\n",
    )
    .unwrap();

    let imgs = [rect_pattern_image(96, 64), rect_pattern_image(64, 64), rect_pattern_image(80, 96)];
    for (i, im) in imgs.iter().enumerate() {
        folo_data::write_image(im, &img_dir.join(format!("im{i}.png")), ImageFormat::Png).unwrap();
        std::fs::write(lbl_dir.join(format!("im{i}.txt")), "0 0.35 0.45 0.25 0.30\n").unwrap();
    }

    let opts = folo_data::OpenOptions { format: Format::Yolo, ..Default::default() };
    let loaded = folo_data::open_splits(dir.path(), &opts, &[Split::Val]).unwrap();
    let ds: Arc<dyn Dataset> = Arc::new(loaded.split(Split::Val).clone());
    let base = fused_v1("n", 2, HeadMode::O2m, 59, false);
    let model = Detector::from(base.fused_eval_clone().unwrap());

    let assert_multiset_close = |got: &[Detection], want: &[Detection], what: &str| {
        assert_eq!(got.len(), want.len(), "{what}: det count");
        let mut matched = vec![false; want.len()];
        for (i, a) in got.iter().enumerate() {
            let pos = want.iter().enumerate().position(|(j, b)| {
                !matched[j]
                    && a.class == b.class
                    && (a.score - b.score).abs() < 1e-4
                    && a.bbox.to_array().into_iter().zip(b.bbox.to_array()).all(|(u, v)| (u - v).abs() < 1e-3)
            });
            let Some(j) = pos else {
                panic!("{what}[{i}]: no close match for {a:?} in {want:?}");
            };
            matched[j] = true;
        }
    };

    let make_pred = |tta_hflip| {
        let cfg = PredictConfig {
            imgsz: 64,
            conf: 0.001,
            iou: 0.78,
            max_det: 16,
            rect: false,
            fusion: BoxFusion::Sebf,
            score: ScoreRule::DflRank,
            tta_hflip,
            ..Default::default()
        };
        let mut p = Predictor::new(base.fused_eval_clone().unwrap(), cfg).unwrap();
        p.set_multi_label(true);
        p
    };
    let make_val = |tta_hflip, workers| {
        let mut vc = ValConfig { samples: 2, keep_detections: true, workers, ..ValConfig::new(64, 2) }
            .with_tta_hflip(tta_hflip);
        vc.nms.conf = 0.001;
        vc.nms.iou = 0.78;
        vc.nms.max_det = 16;
        vc.nms.fusion = BoxFusion::Sebf;
        vc.nms.score = ScoreRule::DflRank;
        vc
    };

    let (pred_off, pred_on) = (make_pred(false), make_pred(true));

    // 1. tta_hflip=false bit-exact parity (single-scale + 4-view pyramid).
    let val_off = validate_detector(&model, ds.clone(), &make_val(false, 0)).unwrap();
    let pr_off = pred_off.predict_batch(&imgs).unwrap();
    for ((_, vd), pd) in val_off.detections.iter().zip(&pr_off) {
        assert_multiset_close(vd, &pd.detections, "single tta_hflip=false");
    }

    // 2. Single-scale 2-view tta_hflip=true parity between Predictor and val (including refine_edges).
    let val_on = validate_detector(&model, ds.clone(), &make_val(true, 0)).unwrap();
    let pr_on = pred_on.predict_batch(&imgs).unwrap();
    assert_eq!(val_on.detections.len(), imgs.len());
    for ((_, vd), pd) in val_on.detections.iter().zip(&pr_on) {
        assert!(!vd.is_empty() && vd.len() <= 16);
        assert_multiset_close(vd, &pd.detections, "single tta_hflip=true");
    }
    let val_edges = validate_refined_edges_detector(&model, ds.clone(), &make_val(true, 0)).unwrap();
    let pr_edges = pred_on.predict_batch_refined_edges(&imgs).unwrap();
    for ((_, vd), pd) in val_edges.detections.iter().zip(&pr_edges) {
        assert_multiset_close(vd, &pd.detections, "refine_edges tta_hflip=true");
    }

    // 3. Multi-scale 8-view pyramid (4 scales x 2 flips) parity + worker-count determinism.
    let sides = [64, 96, 64, 96];
    let val_pyr = validate_pyramid_detector(&model, ds.clone(), &make_val(true, 0), sides).unwrap();
    let pr_pyr = pred_on.predict_batch_pyramid(&imgs, sides).unwrap();
    for ((_, vd), pd) in val_pyr.detections.iter().zip(&pr_pyr) {
        assert!(!vd.is_empty() && vd.len() <= 16);
        assert_multiset_close(vd, &pd.detections, "pyramid 8-view");
    }
    let val_rpyr0 = validate_refined_pyramid_detector(&model, ds.clone(), &make_val(true, 0), sides).unwrap();
    let val_rpyr2 = validate_refined_pyramid_detector(&model, ds.clone(), &make_val(true, 2), sides).unwrap();
    assert_eq!(val_rpyr0.detections, val_rpyr2.detections);
    let pr_rpyr = pred_on.predict_batch_refined_pyramid(&imgs, sides).unwrap();
    for ((_, vd), pd) in val_rpyr0.detections.iter().zip(&pr_rpyr) {
        assert_multiset_close(vd, &pd.detections, "refined-pyramid 8-view");
    }
    let val_rpyr_off =
        validate_refined_pyramid_detector(&model, ds.clone(), &make_val(false, 0), sides).unwrap();
    assert_ne!(val_rpyr0.detections, val_rpyr_off.detections);

    // 4. Adaptive pyramid and adaptive pair parity under tta_hflip=true (Predictor vs val).
    let asc_sides = [64, 96, 128, 160];
    let (val_apyr, val_fourth) = folo_vision::val::validate_adaptive_pyramid_detector(
        &model,
        ds.clone(),
        &make_val(true, 0),
        asc_sides,
    )
    .unwrap();
    let (pr_apyr, pr_fourth) = pred_on.predict_batch_adaptive_pyramid(&imgs, asc_sides).unwrap();
    assert_eq!(val_fourth, pr_fourth.iter().filter(|&&used| used).count());
    for ((_, vd), pd) in val_apyr.detections.iter().zip(&pr_apyr) {
        assert_multiset_close(vd, &pd.detections, "adaptive-pyramid tta_hflip=true");
    }

    let (val_apair, val_chosen) =
        folo_vision::val::validate_adaptive_pair_detector(&model, ds, &make_val(true, 0), asc_sides).unwrap();
    let (pr_apair, pr_chosen) = pred_on.predict_batch_adaptive_pair(&imgs, asc_sides).unwrap();
    let pr_counts = [
        pr_chosen.iter().filter(|&&s| s == asc_sides[1]).count(),
        pr_chosen.iter().filter(|&&s| s == asc_sides[2]).count(),
        pr_chosen.iter().filter(|&&s| s == asc_sides[3]).count(),
    ];
    assert_eq!(val_chosen, pr_counts);
    for ((_, vd), pd) in val_apair.detections.iter().zip(&pr_apair) {
        assert_multiset_close(vd, &pd.detections, "adaptive-pair tta_hflip=true");
    }
}
