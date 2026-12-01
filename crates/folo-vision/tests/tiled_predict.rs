//! End-to-end integration tests for SAHI tiled inference (`folo_vision::tile` wired into `Predictor`).

mod common;

use common::{
    assert_in_bounds, calibrate_v1, det, fused_v1, gpu_dev, pcfg, rand_img_tensor, rect_pattern_image,
    v1_pred,
};
use folo_data::Image;
use folo_test_support::TestDir;
use folo_vision::fusion::BoxFusion;
use folo_vision::model::HeadMode;
use folo_vision::model::quant::Method;
use folo_vision::{PredictConfig, Predictor, TileConfig, TileMergeMetric};

#[test]
fn small_image_degrades_to_exact_single_pass() {
    let pred = v1_pred(2, HeadMode::O2m, 5, true, pcfg(64, 0.0, 50));
    let img = rect_pattern_image(64, 48);
    let direct = pred.predict(&img).unwrap();
    assert!(!direct.detections.is_empty());

    let tiled = pred.predict_tiled(&img, &TileConfig { max_det: 50, ..TileConfig::new(96) }).unwrap();
    assert_eq!(
        (tiled.width, tiled.height, &tiled.detections),
        (direct.width, direct.height, &direct.detections)
    );
    assert_eq!(
        pred.predict_tiled(&img, &TileConfig { max_det: 3, ..TileConfig::new(96) }).unwrap().detections,
        direct.detections[..direct.detections.len().min(3)]
    );
}

#[test]
fn tiled_prediction_is_batch_invariant_across_f32_int8_o2o_and_merge_modes() {
    let img = rect_pattern_image(192, 128);
    let pred_f32 = v1_pred(2, HeadMode::O2m, 19, true, pcfg(64, 0.0, 30));
    let base_cfg = TileConfig {
        tile_width: 80,
        tile_height: 80,
        overlap_x: 0.25,
        overlap_y: 0.25,
        full_image: true,
        tile_batch: 1,
        merge_metric: TileMergeMetric::Ios,
        merge_threshold: 0.5,
        merge_fusion: BoxFusion::Vote,
        class_agnostic: false,
        max_det: 40,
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

    // int8 (u8_stem) & o2o + parallel CPU wall-time check.
    let mut m_q8 = fused_v1("n", 2, HeadMode::O2m, 19, true);
    let cal = calibrate_v1(&m_q8, &rand_img_tensor(1, 64, 64, 20), Method::MinMax);
    assert!(cal.u8_stem);
    m_q8.set_int8(Some(cal)).unwrap();
    let pred_q8 = Predictor::new(m_q8, pcfg(64, 0.0, 30)).unwrap();
    let (q8_a, q8_b) = (
        pred_q8.predict_tiled(&img, &TileConfig { tile_batch: 1, ..base_cfg.clone() }).unwrap(),
        pred_q8.predict_tiled(&img, &TileConfig { tile_batch: 8, ..base_cfg.clone() }).unwrap(),
    );
    assert!(!q8_a.detections.is_empty() && q8_a.detections == q8_b.detections);

    let pred_o2o = v1_pred(3, HeadMode::O2o, 29, true, pcfg(64, 0.0, 20));
    let o2o_a = pred_o2o.predict_tiled(&img, &TileConfig { tile_batch: 1, ..base_cfg.clone() }).unwrap();
    let cfg_o2o_b = TileConfig { tile_batch: 8, ..base_cfg };
    let t0 = std::time::Instant::now();
    let o2o_b = pred_o2o.predict_tiled(&img, &cfg_o2o_b).unwrap();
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
    let tile_cfg =
        TileConfig { tile_width: 80, tile_height: 80, overlap_x: 0.2, overlap_y: 0.2, ..Default::default() };
    assert!(pred.predict_batch_tiled(&[], &tile_cfg).unwrap().is_empty());

    let imgs = [rect_pattern_image(64, 64), rect_pattern_image(180, 96), rect_pattern_image(96, 180)];
    let batch = pred.predict_batch_tiled(&imgs, &tile_cfg).unwrap();
    assert_eq!(batch.len(), imgs.len());
    for (got, img) in batch.iter().zip(&imgs) {
        let single = pred.predict_tiled(img, &tile_cfg).unwrap();
        assert_eq!((&got.detections, got.width, got.height), (&single.detections, img.width, img.height));
        assert!(
            got.timing.preprocess_ms >= 0.0
                && got.timing.inference_ms >= 0.0
                && got.timing.postprocess_ms >= 0.0
        );
        assert!(
            (got.timing.total_ms
                - (got.timing.preprocess_ms + got.timing.inference_ms + got.timing.postprocess_ms))
                .abs()
                < 1e-6
        );
    }

    let img_path = dir.join("scene.png");
    folo_data::write_image(&imgs[1], &img_path, folo_data::ImageFormat::Png).unwrap();
    let from_file = pred.predict_file_tiled(&img_path, &tile_cfg).unwrap();
    assert_eq!(
        (&from_file.detections, from_file.width, from_file.height),
        (&batch[1].detections, imgs[1].width, imgs[1].height)
    );

    let bad_cfg = TileConfig { overlap_x: 1.0, ..tile_cfg.clone() };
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
        assert!(pred.predict_tiled(&bad, &tile_cfg).is_err());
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
        let base_cfg = TileConfig {
            tile_width: 80,
            tile_height: 80,
            overlap_x: 0.25,
            overlap_y: 0.25,
            full_image,
            tile_batch: 1,
            max_det: 20,
            ..Default::default()
        };
        let singles: Vec<_> =
            uniform.iter().map(|im| pred_rect.predict_tiled(im, &base_cfg).unwrap()).collect();
        for tb in [1usize, 3, 8, 16] {
            let cfg = TileConfig { tile_batch: tb, ..base_cfg.clone() };
            let t0 = std::time::Instant::now();
            let batch = pred_rect.predict_batch_tiled(&uniform, &cfg).unwrap();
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
        let cfg = TileConfig {
            tile_width: 80,
            tile_height: 80,
            overlap_x: 0.2,
            overlap_y: 0.2,
            full_image,
            tile_batch: 4,
            max_det: 12,
            ..Default::default()
        };
        for pred in [&pred_rect, &pred_sq] {
            let batch = pred.predict_batch_tiled(&mixed, &cfg).unwrap();
            assert_eq!(batch.len(), mixed.len());
            for (got, im) in batch.iter().zip(&mixed) {
                assert_eq!(got.detections, pred.predict_tiled(im, &cfg).unwrap().detections);
            }
        }
    }

    if let Some(dev) = gpu_dev() {
        let mut m_gpu = m.fused_eval_clone().unwrap();
        m_gpu.to_device(dev).unwrap();
        let pred_gpu = Predictor::new(m_gpu, pcfg(64, 0.0, 20)).unwrap();
        let gpu_cfg = TileConfig {
            tile_width: 80,
            tile_height: 80,
            overlap_x: 0.25,
            overlap_y: 0.25,
            full_image: true,
            tile_batch: 6,
            max_det: 15,
            ..Default::default()
        };
        let batch_gpu = pred_gpu.predict_batch_tiled(&uniform[..2], &gpu_cfg).unwrap();
        assert_eq!(batch_gpu.len(), 2);
        for (got, im) in batch_gpu.iter().zip(&uniform[..2]) {
            let single = pred_gpu.predict_tiled(im, &gpu_cfg).unwrap();
            assert_eq!(got.detections.len(), single.detections.len());
            for (a, b) in got.detections.iter().zip(&single.detections) {
                assert!(
                    a.class == b.class
                        && (a.score - b.score).abs() < 1e-3
                        && a.bbox
                            .to_array()
                            .into_iter()
                            .zip(b.bbox.to_array())
                            .all(|(u, v)| (u - v).abs() < 0.25)
                );
            }
        }
    }
}

#[test]
fn single_tile_sahi_respects_max_det_above_predict_config() {
    let m = fused_v1("n", 2, HeadMode::O2m, 71, true);
    let pred_small =
        Predictor::new(m.fused_eval_clone().unwrap(), PredictConfig { iou: 0.9, ..pcfg(64, 0.0, 2) })
            .unwrap();
    let pred_ref = Predictor::new(m, PredictConfig { iou: 0.9, ..pcfg(64, 0.0, 12) }).unwrap();
    let img = rect_pattern_image(64, 64);
    let want = pred_ref.predict(&img).unwrap();
    assert!(want.detections.len() > 2);

    let tile_cfg = TileConfig { tile_width: 128, tile_height: 128, max_det: 12, ..Default::default() };
    assert_eq!(pred_small.predict_tiled(&img, &tile_cfg).unwrap().detections, want.detections);
    let batch = pred_small.predict_batch_tiled(&[img.clone(), img], &tile_cfg).unwrap();
    assert_eq!(batch.len(), 2);
    assert_eq!((&batch[0].detections, &batch[1].detections), (&want.detections, &want.detections));

    // Boundary check: exact iou == merge_threshold must NOT fuse under strict `>`.
    let (a, b) = (det(0.0, 0.0, 20.0, 10.0, 0.9, 0), det(10.0, 0.0, 30.0, 10.0, 0.8, 0));
    let exact_iou = folo_vision::boxes::box_iou(&a.bbox, &b.bbox);
    let merged = folo_vision::tile::merge_tiled_detections(
        vec![a, b],
        100,
        100,
        &TileConfig {
            merge_metric: TileMergeMetric::Ios,
            merge_threshold: exact_iou,
            merge_fusion: BoxFusion::Vote,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(merged.len() == 1 && merged[0].bbox == a.bbox);

    let pred_cons = v1_pred(
        2,
        HeadMode::O2m,
        73,
        true,
        PredictConfig { iou: 0.7, score: folo_vision::fusion::ScoreRule::Consensus, ..pcfg(64, 0.0, 12) },
    );
    let lower_cap = TileConfig { tile_width: 128, tile_height: 128, max_det: 1, ..Default::default() };
    let imgs = [rect_pattern_image(64, 64), rect_pattern_image(64, 48)];
    let capped_batch = pred_cons.predict_batch_tiled(&imgs, &lower_cap).unwrap();
    assert_eq!(capped_batch.len(), imgs.len());
    for (got, im) in capped_batch.iter().zip(&imgs) {
        let mut plain = pred_cons.predict(im).unwrap().detections;
        plain.truncate(1);
        assert_eq!(
            (&pred_cons.predict_tiled(im, &lower_cap).unwrap().detections, &got.detections),
            (&plain, &plain)
        );
    }
}
