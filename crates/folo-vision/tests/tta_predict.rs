//! End-to-end integration tests for Test-Time Augmentation (`folo_vision::tta` wired into `Predictor`).

mod common;

use common::{
    assert_in_bounds, assert_sorted_scores, calibrate_v1, fused_v1, gpu_dev, pcfg, rand_img_tensor,
    rect_pattern_image, v1_pred,
};
use folo_data::Image;
use folo_test_support::TestDir;
use folo_vision::fusion::BoxFusion;
use folo_vision::model::HeadMode;
use folo_vision::model::quant::Method;
use folo_vision::{Detection, PredictConfig, PredictOptions, Predictor, TileConfig, TtaConfig};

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
    let pred = v1_pred(2, HeadMode::O2m, 7, false, pcfg(64, 0.0, 50));
    let img = rect_pattern_image(96, 64);
    let direct = pred.predict(&img).unwrap();
    assert!(!direct.detections.is_empty());

    let identity = TtaConfig { hflip: false, scales: vec![1.0], ..Default::default() };
    let tta = pred.predict_tta(&img, &identity).unwrap();
    assert_eq!((tta.width, tta.height, &tta.detections), (direct.width, direct.height, &direct.detections));
    assert_eq!(
        pred.predict_with_options(&img, &PredictOptions::with_tta(identity.clone())).unwrap().detections,
        direct.detections
    );
    assert_eq!(
        pred.predict_tta(&img, &TtaConfig { max_det: Some(4), ..identity }).unwrap().detections,
        direct.detections[..direct.detections.len().min(4)]
    );
}

#[test]
fn tta_is_deterministic_order_invariant_and_works_across_f32_int8_and_o2o() {
    let img = rect_pattern_image(128, 96);
    let pred_f32 = v1_pred(2, HeadMode::O2m, 13, false, pcfg(64, 0.0, 30));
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

    // Horizontal-flip equivariance on spatially varied pixels.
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
    for (a, b) in orig.detections.iter().zip(&mir.detections) {
        let unflipped = folo_vision::tta::unflip_xyxy_h(b.bbox, grad_img.width);
        assert!(
            a.class == b.class
                && (a.score - b.score).abs() < 1e-6
                && a.bbox.to_array().into_iter().zip(unflipped.to_array()).all(|(u, v)| (u - v).abs() < 1e-3)
        );
    }

    // int8 (u8_stem) & o2o + parallel CPU wall-time check.
    let mut m_q8 = fused_v1("n", 2, HeadMode::O2m, 13, false);
    let cal = calibrate_v1(&m_q8, &rand_img_tensor(1, 64, 64, 21), Method::MinMax);
    assert!(cal.u8_stem);
    m_q8.set_int8(Some(cal)).unwrap();
    let pred_q8 = Predictor::new(m_q8, pcfg(64, 0.0, 30)).unwrap();
    let q8_cfg = TtaConfig::multi_scale(vec![1.0, 1.5]);
    let (q8_a, q8_b) =
        (pred_q8.predict_tta(&img, &q8_cfg).unwrap(), pred_q8.predict_tta(&img, &q8_cfg).unwrap());
    assert!(!q8_a.detections.is_empty() && q8_a.detections == q8_b.detections);

    let pred_o2o = v1_pred(3, HeadMode::O2o, 31, false, pcfg(64, 0.0, 20));
    let o2o_out = pred_o2o.predict_tta(&img, &TtaConfig::multi_scale(vec![0.5, 1.0])).unwrap();
    assert!(!o2o_out.detections.is_empty() && o2o_out.detections.iter().all(|d| d.class < 3));
    assert_in_bounds(&o2o_out.detections, 128, 96, 0.0);

    let imgs_b3 = vec![rect_pattern_image(96, 64); 3];
    let flip_cfg = TtaConfig::flip_only();
    let t0 = std::time::Instant::now();
    let b3 = pred_o2o.predict_batch_tta(&imgs_b3, &flip_cfg).unwrap();
    let wall_ms = t0.elapsed().as_secs_f64() * 1e3;
    assert_eq!(b3.len(), imgs_b3.len());
    assert!(b3.iter().map(|p| p.timing.total_ms).sum::<f64>() <= wall_ms + 3.0);
}

#[test]
fn multiscale_reference_parity_and_noflip_and_tile_option_paths() {
    let (dir, img) = (TestDir::new("tta-ref-parity"), rect_pattern_image(128, 96));
    let mk = |imgsz| v1_pred(2, HeadMode::O2m, 53, false, PredictConfig { iou: 0.6, ..pcfg(imgsz, 0.0, 20) });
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
    assert_eq!(
        pred64
            .predict_tta(
                &img,
                &TtaConfig { hflip: false, scales: vec![1.5], max_det: Some(12), ..Default::default() }
            )
            .unwrap()
            .detections,
        want_96
    );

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
    assert_eq!(ms_b1.len(), 1);
    assert_eq!(ms_b1[0].detections, got.detections);

    let single_view = TtaConfig { hflip: false, scales: vec![1.0], max_det: Some(4), ..Default::default() };
    let fast_batch = pred64.predict_batch_tta(&batch2, &single_view).unwrap();
    let direct_batch = pred64.predict_batch(&batch2).unwrap();
    assert_eq!((fast_batch.len(), direct_batch.len()), (batch2.len(), batch2.len()));
    for (fast, direct) in fast_batch.iter().zip(&direct_batch) {
        assert_eq!(fast.detections, direct.detections[..direct.detections.len().min(4)]);
    }

    let tile_cfg =
        TileConfig { tile_width: 80, tile_height: 80, overlap_x: 0.2, overlap_y: 0.2, ..Default::default() };
    let tile_opts = PredictOptions::with_tile(tile_cfg.clone());
    assert_eq!(
        pred64.predict_with_options(&img, &tile_opts).unwrap().detections,
        pred64.predict_tiled(&img, &tile_cfg).unwrap().detections
    );
    let opt_batch = pred64.predict_batch_with_options(&batch2, &tile_opts).unwrap();
    let tile_batch = pred64.predict_batch_tiled(&batch2, &tile_cfg).unwrap();
    assert_eq!((opt_batch.len(), tile_batch.len()), (batch2.len(), batch2.len()));
    for (a, b) in opt_batch.iter().zip(&tile_batch) {
        assert_eq!(a.detections, b.detections);
    }
    let path = dir.join("tile_opt.png");
    folo_data::write_image(&img, &path, folo_data::ImageFormat::Png).unwrap();
    assert_eq!(
        pred64.predict_file_with_options(&path, &tile_opts).unwrap().detections,
        pred64.predict_file_tiled(&path, &tile_cfg).unwrap().detections
    );
}

#[test]
fn batch_file_options_and_error_paths() {
    let dir = TestDir::new("tta-predict");
    let pred = v1_pred(2, HeadMode::O2m, 41, false, pcfg(64, 0.0, 25));
    let tta_cfg = TtaConfig::multi_scale(vec![0.5, 1.0]);
    assert!(
        pred.predict_batch_tta(&[], &tta_cfg).unwrap().is_empty()
            && pred
                .predict_batch_with_options(&[], &PredictOptions::with_tta(tta_cfg.clone()))
                .unwrap()
                .is_empty()
    );

    let mut img_b = rect_pattern_image(96, 64);
    img_b.fill_rect(20, 20, 60, 50, [90, 120, 240]);
    let uniform = [rect_pattern_image(96, 64), img_b];
    let batch = pred.predict_batch_tta(&uniform, &tta_cfg).unwrap();
    assert_eq!(batch.len(), 2);
    for (got, img) in batch.iter().zip(&uniform) {
        let single = pred.predict_tta(img, &tta_cfg).unwrap();
        assert_eq!((&got.detections, got.width, got.height), (&single.detections, img.width, img.height));
        assert!(
            (got.timing.total_ms
                - (got.timing.preprocess_ms + got.timing.inference_ms + got.timing.postprocess_ms))
                .abs()
                < 1e-6
        );
    }

    let mixed = [rect_pattern_image(96, 64), rect_pattern_image(64, 96)];
    let mixed_out =
        pred.predict_batch_with_options(&mixed, &PredictOptions::with_tta(tta_cfg.clone())).unwrap();
    assert_eq!(mixed_out.len(), 2);
    for (p, img) in mixed_out.iter().zip(&mixed) {
        assert_eq!((p.width, p.height), (img.width, img.height));
        assert_in_bounds(&p.detections, img.width, img.height, 0.0);
    }

    let img_path = dir.join("tta_scene.png");
    folo_data::write_image(&uniform[0], &img_path, folo_data::ImageFormat::Png).unwrap();
    assert_eq!(pred.predict_file_tta(&img_path, &tta_cfg).unwrap().detections, batch[0].detections);
    assert_eq!(
        pred.predict_file_with_options(&img_path, &PredictOptions::with_tta(tta_cfg.clone()))
            .unwrap()
            .detections,
        batch[0].detections
    );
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
    let Some(dev) = gpu_dev() else { return };
    let (img1, mut img2) = (rect_pattern_image(128, 96), rect_pattern_image(128, 96));
    img2.fill_rect(24, 18, 72, 62, [70, 195, 240]);
    let base = fused_v1("n", 2, HeadMode::O2m, 71, false);
    let mk_gpu = |imgsz| {
        let mut m = base.fused_eval_clone().unwrap();
        m.to_device(dev).unwrap();
        Predictor::new(m, PredictConfig { iou: 0.6, ..pcfg(imgsz, 0.0, 15) }).unwrap()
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
    for (got, want) in
        [(&batch[0].detections, &single.detections), (&batch[1].detections, &single2.detections)]
    {
        assert_eq!(got.len(), want.len());
        for (a, b) in got.iter().zip(want) {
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

#[test]
fn single_view_tta_respects_max_det_above_predict_config() {
    let m = fused_v1("n", 2, HeadMode::O2m, 83, false);
    let pred_small =
        Predictor::new(m.fused_eval_clone().unwrap(), PredictConfig { iou: 0.9, ..pcfg(64, 0.0, 2) })
            .unwrap();
    let pred_ref = Predictor::new(m, PredictConfig { iou: 0.9, ..pcfg(64, 0.0, 12) }).unwrap();
    let img = rect_pattern_image(64, 64);
    let want = pred_ref.predict(&img).unwrap();
    assert!(want.detections.len() > 2);

    let tta_cfg = TtaConfig { hflip: false, scales: vec![1.0], max_det: Some(12), ..Default::default() };
    assert_eq!(pred_small.predict_tta(&img, &tta_cfg).unwrap().detections, want.detections);
    let batch = pred_small.predict_batch_tta(&[img.clone(), img.clone()], &tta_cfg).unwrap();
    assert_eq!(batch.len(), 2);
    assert_eq!((&batch[0].detections, &batch[1].detections), (&want.detections, &want.detections));

    let pred_cons = v1_pred(
        2,
        HeadMode::O2m,
        83,
        false,
        PredictConfig { iou: 0.7, score: folo_vision::fusion::ScoreRule::Consensus, ..pcfg(64, 0.0, 12) },
    );
    let lower_tta = TtaConfig { hflip: false, scales: vec![1.0], max_det: Some(1), ..Default::default() };
    let imgs = [img, rect_pattern_image(64, 48)];
    let capped_batch = pred_cons.predict_batch_tta(&imgs, &lower_tta).unwrap();
    assert_eq!(capped_batch.len(), imgs.len());
    for (got, im) in capped_batch.iter().zip(&imgs) {
        let mut plain = pred_cons.predict(im).unwrap().detections;
        plain.truncate(1);
        assert_eq!(
            (&pred_cons.predict_tta(im, &lower_tta).unwrap().detections, &got.detections),
            (&plain, &plain)
        );
    }
}
