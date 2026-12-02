//! End-to-end integration tests for SAHI tiled inference and Test-Time Augmentation (`Predictor`).

use crate::common::{
    assert_dets_close, assert_in_bounds, assert_sorted_scores, det, fused_v1, gpu_dev, gpu_lock, pcfg,
    rect_pattern_image, v1_pred,
};
use crate::{assert_timing_sum, q8_v1_pred};
use folo_data::Image;
use folo_test_support::TestDir;
use folo_vision::fusion::{BoxFusion, ScoreRule};
use folo_vision::model::HeadMode;
use folo_vision::{
    Detection, PredictConfig, PredictOptions, Predictor, TileConfig, TileMergeMetric, TtaConfig,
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

fn check_max_det_override<F, B>(
    seed: u64,
    zero_bias: bool,
    run_one: F,
    run_batch: B,
    run_cap_one: impl Fn(&Predictor, &Image) -> Vec<Detection>,
    run_cap_batch: impl Fn(&Predictor, &[Image]) -> Vec<folo_vision::Prediction>,
) where
    F: Fn(&Predictor, &Image) -> Vec<Detection>,
    B: Fn(&Predictor, &[Image]) -> Vec<folo_vision::Prediction>,
{
    let m = fused_v1("n", 2, HeadMode::O2m, seed, zero_bias);
    let pred_small =
        Predictor::new(m.fused_eval_clone().unwrap(), PredictConfig { iou: 0.9, ..pcfg(64, 0.0, 2) })
            .unwrap();
    let pred_ref = Predictor::new(m, PredictConfig { iou: 0.9, ..pcfg(64, 0.0, 12) }).unwrap();
    let img = rect_pattern_image(64, 64);
    let want = pred_ref.predict(&img).unwrap();
    assert!(want.detections.len() > 2);

    assert_eq!(run_one(&pred_small, &img), want.detections);
    let batch = run_batch(&pred_small, &[img.clone(), img.clone()]);
    assert_eq!(batch.len(), 2);
    assert_eq!((&batch[0].detections, &batch[1].detections), (&want.detections, &want.detections));

    let cons_cfg = PredictConfig { iou: 0.7, score: ScoreRule::Consensus, ..pcfg(64, 0.0, 12) };
    let pred_cons = v1_pred(2, HeadMode::O2m, if zero_bias { 73 } else { seed }, zero_bias, cons_cfg);
    let imgs = [img, rect_pattern_image(64, 48)];
    let capped_batch = run_cap_batch(&pred_cons, &imgs);
    assert_eq!(capped_batch.len(), imgs.len());
    for (got, im) in capped_batch.iter().zip(&imgs) {
        let mut plain = pred_cons.predict(im).unwrap().detections;
        plain.truncate(1);
        assert_eq!((&run_cap_one(&pred_cons, im), &got.detections), (&plain, &plain));
    }
}

#[test]
fn small_image_degrades_to_exact_single_pass() {
    let (pred, img) = (v1_pred(2, HeadMode::O2m, 5, true, pcfg(64, 0.0, 50)), rect_pattern_image(64, 48));
    let direct = pred.predict(&img).unwrap();
    assert!(!direct.detections.is_empty());
    let tiled = pred.predict_tiled(&img, &TileConfig { max_det: 50, ..TileConfig::new(96) }).unwrap();
    assert_eq!(
        (tiled.width, tiled.height, &tiled.detections),
        (direct.width, direct.height, &direct.detections)
    );
    let cap3 = pred.predict_tiled(&img, &TileConfig { max_det: 3, ..TileConfig::new(96) }).unwrap();
    assert_eq!(cap3.detections, direct.detections[..direct.detections.len().min(3)]);
}

#[test]
fn tiled_prediction_is_batch_invariant_across_f32_int8_o2o_and_merge_modes() {
    let img = rect_pattern_image(192, 128);
    let pred_f32 = v1_pred(2, HeadMode::O2m, 19, true, pcfg(64, 0.0, 30));
    let base_cfg = TileConfig {
        merge_metric: TileMergeMetric::Ios,
        merge_threshold: 0.5,
        merge_fusion: BoxFusion::Vote,
        class_agnostic: false,
        ..tile_cfg(80, 0.25, true, 1, 40)
    };
    let ref_out = pred_f32.predict_tiled(&img, &base_cfg).unwrap();
    assert!(
        (ref_out.width, ref_out.height) == (192, 128)
            && !ref_out.detections.is_empty()
            && ref_out.detections.len() <= 40
    );
    assert_in_bounds(&ref_out.detections, 192, 128, 0.0);
    assert!(ref_out.detections.iter().all(|d| d.bbox.x2 > d.bbox.x1 && d.bbox.y2 > d.bbox.y1));

    for tb in [2usize, 4, 16] {
        let cfg = TileConfig { tile_batch: tb, ..base_cfg.clone() };
        assert_eq!(pred_f32.predict_tiled(&img, &cfg).unwrap().detections, ref_out.detections);
    }
    for (merge_metric, merge_fusion, full_image) in [
        (TileMergeMetric::Iou, BoxFusion::None, false),
        (TileMergeMetric::Ios, BoxFusion::Sebf, true),
        (TileMergeMetric::Iou, BoxFusion::Sebf, false),
    ] {
        let cfg = TileConfig { merge_metric, merge_fusion, full_image, ..base_cfg.clone() };
        let out = pred_f32.predict_tiled(&img, &cfg).unwrap();
        assert!(!out.detections.is_empty());
        assert_in_bounds(&out.detections, 192, 128, 0.0);
    }

    let pred_q8 = q8_v1_pred(19, 20, true, pcfg(64, 0.0, 30));
    let (q8_a, q8_b) = (
        pred_q8.predict_tiled(&img, &TileConfig { tile_batch: 1, ..base_cfg.clone() }).unwrap(),
        pred_q8.predict_tiled(&img, &TileConfig { tile_batch: 8, ..base_cfg.clone() }).unwrap(),
    );
    assert!(!q8_a.detections.is_empty() && q8_a.detections == q8_b.detections);

    let pred_o2o = v1_pred(3, HeadMode::O2o, 29, true, pcfg(64, 0.0, 20));
    let o2o_a = pred_o2o.predict_tiled(&img, &TileConfig { tile_batch: 1, ..base_cfg.clone() }).unwrap();
    let t0 = std::time::Instant::now();
    let o2o_b = pred_o2o.predict_tiled(&img, &TileConfig { tile_batch: 8, ..base_cfg }).unwrap();
    let wall_ms = t0.elapsed().as_secs_f64() * 1e3;
    assert!(
        !o2o_a.detections.is_empty()
            && o2o_a.detections == o2o_b.detections
            && o2o_b.timing.total_ms <= wall_ms + 1.0
    );
    assert!(o2o_a.detections.iter().all(|d| d.class < 3));
    assert_in_bounds(&o2o_a.detections, 192, 128, 0.0);
}

#[test]
fn predict_batch_tiled_file_tiled_and_error_handling() {
    let dir = TestDir::new("tiled-predict");
    let pred = v1_pred(2, HeadMode::O2m, 37, true, pcfg(64, 0.0, 25));
    let tcfg =
        TileConfig { tile_width: 80, tile_height: 80, overlap_x: 0.2, overlap_y: 0.2, ..Default::default() };
    assert!(pred.predict_batch_tiled(&[], &tcfg).unwrap().is_empty());

    let imgs = [rect_pattern_image(64, 64), rect_pattern_image(180, 96), rect_pattern_image(96, 180)];
    let batch = pred.predict_batch_tiled(&imgs, &tcfg).unwrap();
    assert_eq!(batch.len(), imgs.len());
    for (got, img) in batch.iter().zip(&imgs) {
        let single = pred.predict_tiled(img, &tcfg).unwrap();
        assert_eq!((&got.detections, got.width, got.height), (&single.detections, img.width, img.height));
        assert_timing_sum(&got.timing);
    }

    let img_path = dir.join("scene.png");
    folo_data::write_image(&imgs[1], &img_path, folo_data::ImageFormat::Png).unwrap();
    let from_file = pred.predict_file_tiled(&img_path, &tcfg).unwrap();
    assert_eq!(
        (&from_file.detections, from_file.width, from_file.height),
        (&batch[1].detections, imgs[1].width, imgs[1].height)
    );

    let bad_cfg = TileConfig { overlap_x: 1.0, ..tcfg.clone() };
    assert!(
        pred.predict_tiled(&imgs[0], &bad_cfg).is_err()
            && pred.predict_batch_tiled(&[], &bad_cfg).is_err()
            && pred.predict_file_tiled(&img_path, &bad_cfg).is_err()
    );
    for bad in [
        Image { width: 0, height: 64, data: vec![] },
        Image { width: 160, height: 160, data: vec![0; 10] },
        Image { width: 64, height: 64, data: vec![0; 10] },
    ] {
        assert!(pred.predict_tiled(&bad, &tcfg).is_err());
    }
}

#[test]
fn batched_sahi_uniform_mixed_timing_and_gpu_parity() {
    let m = fused_v1("n", 2, HeadMode::O2m, 61, true);
    let pred_rect =
        Predictor::new(m.fused_eval_clone().unwrap(), PredictConfig { rect: true, ..pcfg(64, 0.0, 25) })
            .unwrap();
    let pred_sq =
        Predictor::new(m.fused_eval_clone().unwrap(), PredictConfig { rect: false, ..pcfg(64, 0.0, 25) })
            .unwrap();

    let uniform: Vec<_> = (0..4u32)
        .map(|i| {
            let mut im = rect_pattern_image(160, 160);
            im.fill_rect(20 + (i as i64) * 18, 25, 48 + (i as i64) * 18, 55, [210, 60 + (i as u8) * 35, 220]);
            im
        })
        .collect();
    for full_image in [true, false] {
        let base_cfg = tile_cfg(80, 0.25, full_image, 1, 20);
        let singles: Vec<_> =
            uniform.iter().map(|im| pred_rect.predict_tiled(im, &base_cfg).unwrap()).collect();
        for tb in [1usize, 3, 8, 16] {
            let t0 = std::time::Instant::now();
            let batch = pred_rect
                .predict_batch_tiled(&uniform, &TileConfig { tile_batch: tb, ..base_cfg.clone() })
                .unwrap();
            let wall_ms = t0.elapsed().as_secs_f64() * 1e3;
            assert!(
                batch.len() == uniform.len()
                    && batch.iter().zip(&singles).all(|(g, w)| g.detections == w.detections)
            );
            assert!(batch.iter().map(|p| p.timing.total_ms).sum::<f64>() <= wall_ms + 3.0);
        }
    }

    let mixed = [(64, 48), (180, 96), (96, 180), (160, 160), (180, 35), (35, 180)]
        .map(|(w, h)| rect_pattern_image(w, h));
    for full_image in [true, false] {
        let cfg = tile_cfg(80, 0.2, full_image, 4, 12);
        for pred in [&pred_rect, &pred_sq] {
            let batch = pred.predict_batch_tiled(&mixed, &cfg).unwrap();
            assert_eq!(batch.len(), mixed.len());
            for (got, im) in batch.iter().zip(&mixed) {
                assert_eq!(got.detections, pred.predict_tiled(im, &cfg).unwrap().detections);
            }
        }
    }

    let _lock = gpu_lock();
    if let Some(dev) = gpu_dev() {
        let mut m_gpu = m.fused_eval_clone().unwrap();
        m_gpu.to_device(dev).unwrap();
        let pred_gpu = Predictor::new(m_gpu, pcfg(64, 0.0, 20)).unwrap();
        let gpu_cfg = tile_cfg(80, 0.25, true, 6, 15);
        let batch_gpu = pred_gpu.predict_batch_tiled(&uniform[..2], &gpu_cfg).unwrap();
        assert_eq!(batch_gpu.len(), 2);
        for (got, im) in batch_gpu.iter().zip(&uniform[..2]) {
            let single = pred_gpu.predict_tiled(im, &gpu_cfg).unwrap();
            assert_dets_close(&got.detections, &single.detections, 1e-3, 0.25, "gpu sahi batch vs single");
        }
    }
}

#[test]
fn single_tile_sahi_respects_max_det_above_predict_config() {
    let hi = TileConfig { tile_width: 128, tile_height: 128, max_det: 12, ..Default::default() };
    let lo = TileConfig { tile_width: 128, tile_height: 128, max_det: 1, ..Default::default() };
    check_max_det_override(
        71,
        true,
        |p, im| p.predict_tiled(im, &hi).unwrap().detections,
        |p, ims| p.predict_batch_tiled(ims, &hi).unwrap(),
        |p, im| p.predict_tiled(im, &lo).unwrap().detections,
        |p, ims| p.predict_batch_tiled(ims, &lo).unwrap(),
    );

    // Boundary check: exact iou == merge_threshold must NOT fuse under strict `>`.
    let (a, b) = (det(0., 0., 20., 10., 0.9, 0), det(10., 0., 30., 10., 0.8, 0));
    let exact_iou = folo_vision::boxes::box_iou(&a.bbox, &b.bbox);
    let mcfg = TileConfig {
        merge_metric: TileMergeMetric::Ios,
        merge_threshold: exact_iou,
        merge_fusion: BoxFusion::Vote,
        ..Default::default()
    };
    let merged = folo_vision::tile::merge_tiled_detections(vec![a, b], 100, 100, &mcfg).unwrap();
    assert!(merged.len() == 1 && merged[0].bbox == a.bbox);
}

// ---- TTA tests ----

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
fn single_view_tta_matches_direct_predict_bit_for_bit() {
    let (pred, img) = (v1_pred(2, HeadMode::O2m, 7, false, pcfg(64, 0.0, 50)), rect_pattern_image(96, 64));
    let direct = pred.predict(&img).unwrap();
    assert!(!direct.detections.is_empty());
    let id = TtaConfig { hflip: false, scales: vec![1.0], ..Default::default() };
    let tta = pred.predict_tta(&img, &id).unwrap();
    assert_eq!((tta.width, tta.height, &tta.detections), (direct.width, direct.height, &direct.detections));
    assert_eq!(
        pred.predict_with_options(&img, &PredictOptions::with_tta(id.clone())).unwrap().detections,
        direct.detections
    );
    let cap4 = pred.predict_tta(&img, &TtaConfig { max_det: Some(4), ..id }).unwrap();
    assert_eq!(cap4.detections, direct.detections[..direct.detections.len().min(4)]);
}

#[test]
fn tta_is_deterministic_order_invariant_and_works_across_f32_int8_and_o2o() {
    let (img, pred_f32) =
        (rect_pattern_image(128, 96), v1_pred(2, HeadMode::O2m, 13, false, pcfg(64, 0.0, 30)));
    for fusion in [BoxFusion::Vote, BoxFusion::Sebf, BoxFusion::None] {
        let cfg_a = TtaConfig {
            hflip: true,
            scales: vec![0.5, 1.0, 1.5],
            merge_iou: Some(0.5),
            merge_fusion: fusion,
            class_agnostic: false,
            max_det: Some(25),
        };
        let cfg_b = TtaConfig { scales: vec![1.5, 0.5, 1.0], ..cfg_a.clone() };
        let (out_a, out_b) =
            (pred_f32.predict_tta(&img, &cfg_a).unwrap(), pred_f32.predict_tta(&img, &cfg_b).unwrap());
        assert!(
            out_a.detections == out_b.detections
                && !out_a.detections.is_empty()
                && out_a.detections.len() <= 25
        );
        assert_sorted_scores(&out_a.detections);
        assert_in_bounds(&out_a.detections, 128, 96, 0.0);
        assert!(out_a.detections.iter().all(|d| d.bbox.x2 > d.bbox.x1 && d.bbox.y2 > d.bbox.y1));
    }

    let mut grad_img = Image::new(128, 96, [0; 3]);
    for y in 0..96u32 {
        for x in 0..128u32 {
            grad_img.set_pixel(
                x,
                y,
                [((x * 2 + y) % 256) as u8, ((x + y * 3) % 256) as u8, (((x * 5) ^ (y * 7)) % 256) as u8],
            );
        }
    }
    grad_img.fill_rect(12, 16, 46, 54, [245, 30, 30]);
    let (orig, mir) = (
        pred_f32.predict_tta(&grad_img, &TtaConfig::flip_only()).unwrap(),
        pred_f32.predict_tta(&grad_img.oriented(2), &TtaConfig::flip_only()).unwrap(),
    );
    assert!(!orig.detections.is_empty() && orig.detections.len() == mir.detections.len());
    let unflipped: Vec<_> = mir
        .detections
        .into_iter()
        .map(|d| Detection { bbox: folo_vision::tta::unflip_xyxy_h(d.bbox, grad_img.width), ..d })
        .collect();
    assert_dets_close(&orig.detections, &unflipped, 1e-6, 1e-3, "tta hflip equivariance");

    let pred_q8 = q8_v1_pred(13, 21, false, pcfg(64, 0.0, 30));
    let q8_cfg = TtaConfig::multi_scale(vec![1.0, 1.5]);
    let (q8_a, q8_b) =
        (pred_q8.predict_tta(&img, &q8_cfg).unwrap(), pred_q8.predict_tta(&img, &q8_cfg).unwrap());
    assert!(!q8_a.detections.is_empty() && q8_a.detections == q8_b.detections);

    let pred_o2o = v1_pred(3, HeadMode::O2o, 31, false, pcfg(64, 0.0, 20));
    let o2o_out = pred_o2o.predict_tta(&img, &TtaConfig::multi_scale(vec![0.5, 1.0])).unwrap();
    assert!(!o2o_out.detections.is_empty() && o2o_out.detections.iter().all(|d| d.class < 3));
    assert_in_bounds(&o2o_out.detections, 128, 96, 0.0);

    let imgs_b3 = vec![rect_pattern_image(96, 64); 3];
    let t0 = std::time::Instant::now();
    let b3 = pred_o2o.predict_batch_tta(&imgs_b3, &TtaConfig::flip_only()).unwrap();
    let wall_ms = t0.elapsed().as_secs_f64() * 1e3;
    assert_eq!(b3.len(), imgs_b3.len());
    assert!(b3.iter().map(|p| p.timing.total_ms).sum::<f64>() <= wall_ms + 3.0);
}

#[test]
fn multiscale_reference_parity_and_noflip_and_tile_option_paths() {
    let (dir, img) = (TestDir::new("tta-ref-parity"), rect_pattern_image(128, 96));
    let mk = |sz| v1_pred(2, HeadMode::O2m, 53, false, PredictConfig { iou: 0.6, ..pcfg(sz, 0.0, 20) });
    let (pred64, pred32, pred96) = (mk(64), mk(32), mk(96));

    let ms_flip = TtaConfig {
        hflip: true,
        scales: vec![0.5, 1.5],
        merge_iou: Some(0.55),
        merge_fusion: BoxFusion::Vote,
        class_agnostic: false,
        max_det: Some(15),
    };
    let got = pred64.predict_tta(&img, &ms_flip).unwrap();
    assert_eq!(got.detections, manual_multiscale_tta(&[&pred32, &pred96], &img, &ms_flip, 0.6, 20, false));

    let mut want_96 = pred96.predict(&img).unwrap().detections;
    want_96.truncate(12);
    let s15 = TtaConfig { hflip: false, scales: vec![1.5], max_det: Some(12), ..Default::default() };
    assert_eq!(pred64.predict_tta(&img, &s15).unwrap().detections, want_96);

    let noflip_ms = TtaConfig { hflip: false, scales: vec![0.5, 1.5], ..Default::default() };
    let mut img2 = rect_pattern_image(128, 96);
    img2.fill_rect(30, 10, 70, 50, [60, 180, 240]);
    let batch2 = [img.clone(), img2];
    let noflip_batch = pred64.predict_batch_tta(&batch2, &noflip_ms).unwrap();
    assert_eq!(noflip_batch.len(), batch2.len());
    for (p, im) in noflip_batch.iter().zip(&batch2) {
        assert_eq!(p.detections, pred64.predict_tta(im, &noflip_ms).unwrap().detections);
    }
    let ms_b1 = pred64.predict_batch_tta(&batch2[..1], &ms_flip).unwrap();
    assert!(ms_b1.len() == 1 && ms_b1[0].detections == got.detections);

    let single_view = TtaConfig { hflip: false, scales: vec![1.0], max_det: Some(4), ..Default::default() };
    let (fast_b, direct_b) =
        (pred64.predict_batch_tta(&batch2, &single_view).unwrap(), pred64.predict_batch(&batch2).unwrap());
    assert_eq!((fast_b.len(), direct_b.len()), (batch2.len(), batch2.len()));
    for (f, d) in fast_b.iter().zip(&direct_b) {
        assert_eq!(f.detections, d.detections[..d.detections.len().min(4)]);
    }

    let tcfg =
        TileConfig { tile_width: 80, tile_height: 80, overlap_x: 0.2, overlap_y: 0.2, ..Default::default() };
    let tile_opts = PredictOptions::with_tile(tcfg.clone());
    assert_eq!(
        pred64.predict_with_options(&img, &tile_opts).unwrap().detections,
        pred64.predict_tiled(&img, &tcfg).unwrap().detections
    );
    let (opt_b, tile_b) = (
        pred64.predict_batch_with_options(&batch2, &tile_opts).unwrap(),
        pred64.predict_batch_tiled(&batch2, &tcfg).unwrap(),
    );
    assert_eq!((opt_b.len(), tile_b.len()), (batch2.len(), batch2.len()));
    for (a, b) in opt_b.iter().zip(&tile_b) {
        assert_eq!(a.detections, b.detections);
    }
    let path = dir.join("tile_opt.png");
    folo_data::write_image(&img, &path, folo_data::ImageFormat::Png).unwrap();
    assert_eq!(
        pred64.predict_file_with_options(&path, &tile_opts).unwrap().detections,
        pred64.predict_file_tiled(&path, &tcfg).unwrap().detections
    );
}

#[test]
fn batch_file_options_and_error_paths() {
    let dir = TestDir::new("tta-predict");
    let pred = v1_pred(2, HeadMode::O2m, 41, false, pcfg(64, 0.0, 25));
    let tta_cfg = TtaConfig::multi_scale(vec![0.5, 1.0]);
    let tta_opts = PredictOptions::with_tta(tta_cfg.clone());
    assert!(
        pred.predict_batch_tta(&[], &tta_cfg).unwrap().is_empty()
            && pred.predict_batch_with_options(&[], &tta_opts).unwrap().is_empty()
    );

    let mut img_b = rect_pattern_image(96, 64);
    img_b.fill_rect(20, 20, 60, 50, [90, 120, 240]);
    let uniform = [rect_pattern_image(96, 64), img_b];
    let batch = pred.predict_batch_tta(&uniform, &tta_cfg).unwrap();
    assert_eq!(batch.len(), 2);
    for (got, img) in batch.iter().zip(&uniform) {
        let single = pred.predict_tta(img, &tta_cfg).unwrap();
        assert_eq!((&got.detections, got.width, got.height), (&single.detections, img.width, img.height));
        assert_timing_sum(&got.timing);
    }

    let mixed = [rect_pattern_image(96, 64), rect_pattern_image(64, 96)];
    let mixed_out = pred.predict_batch_with_options(&mixed, &tta_opts).unwrap();
    assert_eq!(mixed_out.len(), 2);
    for (p, img) in mixed_out.iter().zip(&mixed) {
        assert_eq!((p.width, p.height), (img.width, img.height));
        assert_in_bounds(&p.detections, img.width, img.height, 0.0);
    }

    let img_path = dir.join("tta_scene.png");
    folo_data::write_image(&uniform[0], &img_path, folo_data::ImageFormat::Png).unwrap();
    assert_eq!(pred.predict_file_tta(&img_path, &tta_cfg).unwrap().detections, batch[0].detections);
    assert_eq!(pred.predict_file_with_options(&img_path, &tta_opts).unwrap().detections, batch[0].detections);
    assert_eq!(
        pred.predict_with_options(&uniform[0], &PredictOptions::default()).unwrap().detections,
        pred.predict(&uniform[0]).unwrap().detections
    );

    let bad_tta = TtaConfig { scales: vec![-0.5], ..Default::default() };
    assert!(
        pred.predict_tta(&uniform[0], &bad_tta).is_err()
            && pred.predict_batch_tta(&[], &bad_tta).is_err()
            && pred.predict_file_tta(&img_path, &bad_tta).is_err()
    );
    let conflict = PredictOptions { tta: Some(tta_cfg.clone()), tile: Some(TileConfig::default()) };
    assert!(
        pred.predict_with_options(&uniform[0], &conflict).is_err()
            && pred.predict_batch_with_options(&[], &conflict).is_err()
            && pred.predict_file_with_options(&img_path, &conflict).is_err()
    );
    assert!(
        pred.predict_tta(&Image { width: 0, height: 64, data: Vec::new() }, &tta_cfg).is_err()
            && pred.predict_tta(&Image { width: 64, height: 64, data: vec![0u8; 10] }, &tta_cfg).is_err()
    );
}

#[test]
fn gpu_multiscale_tta_zero_reupload_matches_independent_scales() {
    let _lock = gpu_lock();
    let Some(dev) = gpu_dev() else { return };
    let (img1, mut img2) = (rect_pattern_image(128, 96), rect_pattern_image(128, 96));
    img2.fill_rect(24, 18, 72, 62, [70, 195, 240]);
    let base = fused_v1("n", 2, HeadMode::O2m, 71, false);
    let mk_gpu = |sz| {
        let mut m = base.fused_eval_clone().unwrap();
        m.to_device(dev).unwrap();
        Predictor::new(m, PredictConfig { iou: 0.6, ..pcfg(sz, 0.0, 15) }).unwrap()
    };
    let (pred64, pred32, pred96) = (mk_gpu(64), mk_gpu(32), mk_gpu(96));
    let tta_cfg = TtaConfig {
        hflip: true,
        scales: vec![0.5, 1.5],
        merge_iou: Some(0.55),
        merge_fusion: BoxFusion::Vote,
        class_agnostic: false,
        max_det: Some(12),
    };
    let single = pred64.predict_tta(&img1, &tta_cfg).unwrap();
    assert_eq!(single.detections, manual_multiscale_tta(&[&pred32, &pred96], &img1, &tta_cfg, 0.6, 15, true));

    let batch = pred64.predict_batch_tta(&[img1, img2.clone()], &tta_cfg).unwrap();
    assert_eq!(batch.len(), 2);
    let single2 = pred64.predict_tta(&img2, &tta_cfg).unwrap();
    assert_dets_close(&batch[0].detections, &single.detections, 1e-3, 0.25, "gpu tta batch[0]");
    assert_dets_close(&batch[1].detections, &single2.detections, 1e-3, 0.25, "gpu tta batch[1]");
}

#[test]
fn single_view_tta_respects_max_det_above_predict_config() {
    let hi = TtaConfig { hflip: false, scales: vec![1.0], max_det: Some(12), ..Default::default() };
    let lo = TtaConfig { hflip: false, scales: vec![1.0], max_det: Some(1), ..Default::default() };
    check_max_det_override(
        83,
        false,
        |p, im| p.predict_tta(im, &hi).unwrap().detections,
        |p, ims| p.predict_batch_tta(ims, &hi).unwrap(),
        |p, im| p.predict_tta(im, &lo).unwrap().detections,
        |p, ims| p.predict_batch_tta(ims, &lo).unwrap(),
    );
}
