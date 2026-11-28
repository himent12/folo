//! End-to-end integration tests for SAHI tiled inference ([`folo_vision::tile`] wired into [`Predictor`]):
//! single-tile fast-path parity, tile-batch invariance across `f32`/`int8`/`o2o`, cross-tile merging modes,
//! `predict_batch_tiled` & `predict_file_tiled`, and error handling.

use folo_core::rng::Rng;
use folo_core::{Tensor, no_grad};
use folo_data::Image;
use folo_test_support::TestDir;
use folo_vision::fusion::BoxFusion;
use folo_vision::model::quant::{self, Method};
use folo_vision::model::{FoloModel, HeadMode, ModelConfig};
use folo_vision::{PredictConfig, Predictor, TileConfig, TileMergeMetric};

fn fused_model(nc: usize, head: HeadMode, seed: u64) -> FoloModel {
    let mut cfg = ModelConfig::new("n", nc).unwrap();
    cfg.head = head.as_str().to_string();
    cfg.bn_momentum = 0.999;
    let mut m = FoloModel::with_rng(cfg, &mut Rng::seed(seed)).unwrap();
    m.set_classes((0..nc).map(|i| format!("cls{i}")).collect()).unwrap();
    let x = Tensor::rand_uniform([1, 3, 64, 64], 0.0, 1.0, &mut Rng::seed(seed + 11));
    {
        let _g = no_grad();
        m.forward(&x).unwrap();
    }
    m.fuse().unwrap();
    m
}

fn patterned_image(w: u32, h: u32) -> Image {
    let mut img = Image::new(w, h, [24, 32, 48]);
    // Place crisp contrasting squares at several scales/locations across the image.
    img.fill_rect(12, 14, 38, 40, [240, 40, 40]);
    img.fill_rect(w as i64 - 44, h as i64 - 42, w as i64 - 16, h as i64 - 14, [40, 230, 80]);
    img.fill_rect(w as i64 / 2 - 18, h as i64 / 2 - 18, w as i64 / 2 + 18, h as i64 / 2 + 18, [235, 220, 40]);
    img
}

/// When an image fits inside one tile (`width <= tile_width && height <= tile_height`), `predict_tiled`
/// degrades to `predict` with exact bit-for-bit parity (and enforces `tile_cfg.max_det`).
#[test]
fn small_image_degrades_to_exact_single_pass() {
    let m = fused_model(2, HeadMode::O2m, 5);
    let pred =
        Predictor::new(m, PredictConfig { imgsz: 64, conf: 0.0, max_det: 50, ..Default::default() }).unwrap();
    let img = patterned_image(64, 48);

    let direct = pred.predict(&img).unwrap();
    assert!(!direct.detections.is_empty());

    let tiled = pred.predict_tiled(&img, &TileConfig { max_det: 50, ..TileConfig::new(96) }).unwrap();
    assert_eq!(tiled.width, direct.width);
    assert_eq!(tiled.height, direct.height);
    assert_eq!(tiled.detections, direct.detections);

    let capped = pred.predict_tiled(&img, &TileConfig { max_det: 3, ..TileConfig::new(96) }).unwrap();
    assert_eq!(capped.detections.len(), direct.detections.len().min(3));
    assert_eq!(capped.detections, direct.detections[..capped.detections.len()]);
}

/// Tiled inference produces finite, bounded detections, is bit-identical regardless of `tile_batch` chunking,
/// and works across `f32`, `int8` (`u8_stem`), and `o2o` models as well as all merge metrics and fusion modes.
#[test]
fn tiled_prediction_is_batch_invariant_across_f32_int8_o2o_and_merge_modes() {
    let img = patterned_image(192, 128);

    // 1. f32 o2m: tile_batch invariance across 1, 2, 4, 16 and merge mode coverage.
    let m_f32 = fused_model(2, HeadMode::O2m, 19);
    let pred_f32 =
        Predictor::new(m_f32, PredictConfig { imgsz: 64, conf: 0.0, max_det: 30, ..Default::default() })
            .unwrap();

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
    assert_eq!((ref_out.width, ref_out.height), (192, 128));
    assert!(!ref_out.detections.is_empty());
    assert!(ref_out.detections.len() <= 40);
    for d in &ref_out.detections {
        assert!(d.score.is_finite() && (0.0..=1.0).contains(&d.score));
        assert!(d.bbox.x1 >= 0.0 && d.bbox.y1 >= 0.0);
        assert!(d.bbox.x2 <= 192.0 && d.bbox.y2 <= 128.0);
        assert!(d.bbox.x2 > d.bbox.x1 && d.bbox.y2 > d.bbox.y1);
    }

    for tb in [2usize, 4, 16] {
        let out = pred_f32.predict_tiled(&img, &TileConfig { tile_batch: tb, ..base_cfg.clone() }).unwrap();
        assert_eq!(out.detections, ref_out.detections, "tile_batch={tb} diverged from tile_batch=1");
    }

    for (metric, fusion, full_image) in [
        (TileMergeMetric::Iou, BoxFusion::None, false),
        (TileMergeMetric::Ios, BoxFusion::Sebf, true),
        (TileMergeMetric::Iou, BoxFusion::Sebf, false),
    ] {
        let cfg = TileConfig { merge_metric: metric, merge_fusion: fusion, full_image, ..base_cfg.clone() };
        let out = pred_f32.predict_tiled(&img, &cfg).unwrap();
        assert!(!out.detections.is_empty());
        for d in &out.detections {
            assert!(d.score.is_finite());
            assert!(d.bbox.x1 >= 0.0 && d.bbox.y1 >= 0.0 && d.bbox.x2 <= 192.0 && d.bbox.y2 <= 128.0);
        }
    }

    // 2. int8 (direct u8 stem) model.
    let mut m_q8 = fused_model(2, HeadMode::O2m, 19);
    let x = Tensor::rand_uniform([1, 3, 64, 64], 0.0, 1.0, &mut Rng::seed(20));
    let cal = quant::calibrate(&m_q8, || std::iter::once(Ok(x.clone())), Method::MinMax).unwrap();
    assert!(cal.u8_stem);
    m_q8.set_int8(Some(cal)).unwrap();
    let pred_q8 =
        Predictor::new(m_q8, PredictConfig { imgsz: 64, conf: 0.0, max_det: 30, ..Default::default() })
            .unwrap();
    let q8_a = pred_q8.predict_tiled(&img, &TileConfig { tile_batch: 1, ..base_cfg.clone() }).unwrap();
    let q8_b = pred_q8.predict_tiled(&img, &TileConfig { tile_batch: 8, ..base_cfg.clone() }).unwrap();
    assert!(!q8_a.detections.is_empty());
    assert_eq!(q8_a.detections, q8_b.detections, "int8 tiled predictions must be tile_batch-invariant");

    // 3. o2o (NMS-free top-k) head.
    let m_o2o = fused_model(3, HeadMode::O2o, 29);
    let pred_o2o =
        Predictor::new(m_o2o, PredictConfig { imgsz: 64, conf: 0.0, max_det: 20, ..Default::default() })
            .unwrap();
    let o2o_a = pred_o2o.predict_tiled(&img, &TileConfig { tile_batch: 1, ..base_cfg.clone() }).unwrap();
    let t_wall = std::time::Instant::now();
    let o2o_b = pred_o2o.predict_tiled(&img, &TileConfig { tile_batch: 8, ..base_cfg.clone() }).unwrap();
    let wall_ms = t_wall.elapsed().as_secs_f64() * 1e3;
    assert!(!o2o_a.detections.is_empty());
    assert_eq!(o2o_a.detections, o2o_b.detections, "o2o tiled predictions must be tile_batch-invariant");
    assert!(
        o2o_b.timing.total_ms <= wall_ms + 1.0,
        "tiled total_ms ({:.2}) must not double-count parallel CPU wall time ({:.2})",
        o2o_b.timing.total_ms,
        wall_ms
    );
    for d in &o2o_a.detections {
        assert!(d.class < 3);
        assert!(d.bbox.x1 >= 0.0 && d.bbox.y1 >= 0.0 && d.bbox.x2 <= 192.0 && d.bbox.y2 <= 128.0);
    }
}

/// `predict_batch_tiled` and `predict_file_tiled` preserve exact parity with `predict_tiled` and report valid
/// timings and errors.
#[test]
fn predict_batch_tiled_file_tiled_and_error_handling() {
    let dir = TestDir::new("tiled-predict");
    let m = fused_model(2, HeadMode::O2m, 37);
    let pred =
        Predictor::new(m, PredictConfig { imgsz: 64, conf: 0.0, max_det: 25, ..Default::default() }).unwrap();
    let tile_cfg =
        TileConfig { tile_width: 80, tile_height: 80, overlap_x: 0.2, overlap_y: 0.2, ..Default::default() };

    // Empty batch succeeds cleanly.
    assert!(pred.predict_batch_tiled(&[], &tile_cfg).unwrap().is_empty());

    // Mixed-size batch (small single-tile + wide tiled + tall tiled).
    let imgs = vec![patterned_image(64, 64), patterned_image(180, 96), patterned_image(96, 180)];
    let batch = pred.predict_batch_tiled(&imgs, &tile_cfg).unwrap();
    assert_eq!(batch.len(), imgs.len());
    for (got, img) in batch.iter().zip(&imgs) {
        let single = pred.predict_tiled(img, &tile_cfg).unwrap();
        assert_eq!(got.detections, single.detections);
        assert_eq!((got.width, got.height), (img.width, img.height));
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

    // `predict_file_tiled` round-trips through a PNG on disk with exact detection parity.
    let img_path = dir.path().join("scene.png");
    folo_data::write_image(&imgs[1], &img_path, folo_data::ImageFormat::Png).unwrap();
    let from_file = pred.predict_file_tiled(&img_path, &tile_cfg).unwrap();
    assert_eq!(from_file.detections, batch[1].detections);
    assert_eq!((from_file.width, from_file.height), (imgs[1].width, imgs[1].height));

    // Error paths: invalid config, empty image, truncated image buffer.
    let bad_cfg = TileConfig { overlap_x: 1.0, ..tile_cfg.clone() };
    assert!(pred.predict_tiled(&imgs[0], &bad_cfg).is_err());
    assert!(pred.predict_batch_tiled(&[], &bad_cfg).is_err());
    assert!(pred.predict_file_tiled(&img_path, &bad_cfg).is_err());
    let empty_img = Image { width: 0, height: 64, data: Vec::new() };
    assert!(pred.predict_tiled(&empty_img, &tile_cfg).is_err());
    let bad_buf = Image { width: 160, height: 160, data: vec![0u8; 10] };
    assert!(pred.predict_tiled(&bad_buf, &tile_cfg).is_err());
    let bad_small_buf = Image { width: 64, height: 64, data: vec![0u8; 10] };
    assert!(pred.predict_tiled(&bad_small_buf, &tile_cfg).is_err());
}

fn gpu() -> Option<folo_core::Device> {
    let ctx = match folo_gpu::GpuContext::shared() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("note: skipping GPU SAHI test, no adapter: {e}");
            return None;
        }
    };
    if ctx.summary().device_type == "Cpu" && std::env::var("FOLO_GPU_TEST_SOFTWARE").is_err() {
        eprintln!("note: skipping GPU SAHI test on software adapter {}", ctx.summary().name);
        return None;
    }
    folo_gpu::init().ok()
}

/// Cross-image batched `predict_batch_tiled` matches `predict_tiled` bit-for-bit on CPU across uniform batches,
/// mixed single+multi-tile batches (`rect` on and off), `full_image` on/off, and `tile_batch` chunk sizes without
/// double-counting parallel wall time; on GPU it matches single-image `predict_tiled` within f32 tolerance.
#[test]
fn batched_sahi_uniform_mixed_timing_and_gpu_parity() {
    let m = fused_model(2, HeadMode::O2m, 61);
    let pred_rect = Predictor::new(
        m.fused_eval_clone().unwrap(),
        PredictConfig { imgsz: 64, conf: 0.0, max_det: 25, rect: true, ..Default::default() },
    )
    .unwrap();
    let pred_sq = Predictor::new(
        m.fused_eval_clone().unwrap(),
        PredictConfig { imgsz: 64, conf: 0.0, max_det: 25, rect: false, ..Default::default() },
    )
    .unwrap();

    // 1. Uniform 4-image batch across `full_image` and `tile_batch` values (including non-divisible chunking).
    let mut uniform = Vec::new();
    for i in 0..4u32 {
        let mut im = patterned_image(160, 160);
        im.fill_rect(20 + (i as i64) * 18, 25, 48 + (i as i64) * 18, 55, [210, 60 + (i as u8) * 35, 220]);
        uniform.push(im);
    }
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
            let t_wall = std::time::Instant::now();
            let batch = pred_rect.predict_batch_tiled(&uniform, &cfg).unwrap();
            let wall_ms = t_wall.elapsed().as_secs_f64() * 1e3;
            assert_eq!(batch.len(), uniform.len());
            for (got, want) in batch.iter().zip(&singles) {
                assert_eq!(got.detections, want.detections, "full_image={full_image} tile_batch={tb}");
            }
            let sum_total: f64 = batch.iter().map(|p| p.timing.total_ms).sum();
            assert!(
                sum_total <= wall_ms + 3.0,
                "sum of batched SAHI total_ms ({sum_total:.2}) must not exceed wall time ({wall_ms:.2})"
            );
        }
    }

    // 2. Mixed batch combining single-tile + wide + tall + square + narrow-strip images (which produce distinct
    // rectangular tile canvases 80x35 and 35x80 alongside 80x80 tiles) under both `rect=true`/`false` and
    // `full_image=true`/`false`.
    let mixed = vec![
        patterned_image(64, 48),
        patterned_image(180, 96),
        patterned_image(96, 180),
        patterned_image(160, 160),
        patterned_image(180, 35),
        patterned_image(35, 180),
    ];
    for full_image in [true, false] {
        let mixed_cfg = TileConfig {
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
            let batch = pred.predict_batch_tiled(&mixed, &mixed_cfg).unwrap();
            for (got, im) in batch.iter().zip(&mixed) {
                let single = pred.predict_tiled(im, &mixed_cfg).unwrap();
                assert_eq!(
                    got.detections,
                    single.detections,
                    "mixed full_image={full_image} rect={} {}x{}",
                    pred.config().rect,
                    im.width,
                    im.height
                );
            }
        }
    }

    // 3. GPU batched SAHI parity (skips gracefully without a GPU adapter).
    if let Some(dev) = gpu() {
        let mut m_gpu = m.fused_eval_clone().unwrap();
        m_gpu.to_device(dev).unwrap();
        let pred_gpu =
            Predictor::new(m_gpu, PredictConfig { imgsz: 64, conf: 0.0, max_det: 20, ..Default::default() })
                .unwrap();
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
            let single_gpu = pred_gpu.predict_tiled(im, &gpu_cfg).unwrap();
            assert_eq!(got.detections.len(), single_gpu.detections.len());
            for (a, b) in got.detections.iter().zip(&single_gpu.detections) {
                assert_eq!(a.class, b.class);
                assert!(
                    (a.score - b.score).abs() < 1e-3,
                    "GPU SAHI score mismatch: {} vs {}",
                    a.score,
                    b.score
                );
                assert!((a.bbox.x1 - b.bbox.x1).abs() < 0.25 && (a.bbox.y1 - b.bbox.y1).abs() < 0.25);
                assert!((a.bbox.x2 - b.bbox.x2).abs() < 0.25 && (a.bbox.y2 - b.bbox.y2).abs() < 0.25);
            }
        }
    }
}

/// Single-tile SAHI (`predict_tiled` and `predict_batch_tiled`) respects `tile_cfg.max_det` even when it
/// exceeds `PredictConfig::max_det` (and `merge_tiled_detections` uses strict `>` for IoU fusion gating).
#[test]
fn single_tile_sahi_respects_max_det_above_predict_config() {
    let m = fused_model(2, HeadMode::O2m, 71);
    let pred_small_cap = Predictor::new(
        m.fused_eval_clone().unwrap(),
        PredictConfig { imgsz: 64, conf: 0.0, iou: 0.9, max_det: 2, ..Default::default() },
    )
    .unwrap();
    let pred_ref = Predictor::new(
        m,
        PredictConfig { imgsz: 64, conf: 0.0, iou: 0.9, max_det: 12, ..Default::default() },
    )
    .unwrap();

    // Small image fits inside one tile (`tiles.len() == 1`).
    let img = patterned_image(64, 64);
    let want = pred_ref.predict(&img).unwrap();
    assert!(want.detections.len() > 2, "test requires > 2 detections, got {}", want.detections.len());

    let tile_cfg = TileConfig { tile_width: 128, tile_height: 128, max_det: 12, ..Default::default() };
    let got_single = pred_small_cap.predict_tiled(&img, &tile_cfg).unwrap();
    assert_eq!(got_single.detections, want.detections);

    let batch = pred_small_cap.predict_batch_tiled(&[img.clone(), img.clone()], &tile_cfg).unwrap();
    assert_eq!(batch[0].detections, want.detections);
    assert_eq!(batch[1].detections, want.detections);

    // Boundary check: exact `iou == merge_threshold` must NOT be fused into the survivor (strict `>`).
    // Two 20x10 boxes overlapping by 10x10 -> inter = 100, union = 300, IoU = 1/3; with IoS = 100/200 = 0.5
    // (suppressed under IoS threshold 0.4), IoU = 1/3 == threshold must NOT pull the survivor box.
    let a =
        folo_vision::Detection { bbox: folo_vision::Xyxy::new(0.0, 0.0, 20.0, 10.0), score: 0.9, class: 0 };
    let b =
        folo_vision::Detection { bbox: folo_vision::Xyxy::new(10.0, 0.0, 30.0, 10.0), score: 0.8, class: 0 };
    let exact_iou = folo_vision::boxes::box_iou(&a.bbox, &b.bbox);
    let merged = folo_vision::tile::merge_tiled_detections(
        vec![a, b],
        100,
        100,
        &TileConfig {
            merge_metric: folo_vision::tile::TileMergeMetric::Ios,
            merge_threshold: exact_iou,
            merge_fusion: BoxFusion::Vote,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(merged.len(), 1);
    assert_eq!(merged[0].bbox, a.bbox, "iou == merge_threshold must not fuse under strict `>`");

    // Single-tile SAHI parity when `tile_cfg.max_det < PredictConfig::max_det` with score rescoring enabled:
    // both `predict_tiled` and `predict_batch_tiled` run at `max(predictor.max_det, tile_cfg.max_det)` before
    // Consensus rescoring and truncate afterward, returning the exact prefix of ordinary `predict`.
    let m_score = fused_model(2, HeadMode::O2m, 73);
    let pred_consensus = Predictor::new(
        m_score,
        PredictConfig {
            imgsz: 64,
            conf: 0.0,
            iou: 0.7,
            max_det: 12,
            score: folo_vision::fusion::ScoreRule::Consensus,
            ..Default::default()
        },
    )
    .unwrap();
    let lower_cap = TileConfig { tile_width: 128, tile_height: 128, max_det: 1, ..Default::default() };
    let imgs = vec![patterned_image(64, 64), patterned_image(64, 48)];
    let batch_res = pred_consensus.predict_batch_tiled(&imgs, &lower_cap).unwrap();
    for (got, im) in batch_res.iter().zip(&imgs) {
        let single_res = pred_consensus.predict_tiled(im, &lower_cap).unwrap();
        let mut plain = pred_consensus.predict(im).unwrap().detections;
        plain.truncate(lower_cap.max_det);
        assert_eq!(single_res.detections, plain);
        assert_eq!(got.detections, plain);
    }
}
