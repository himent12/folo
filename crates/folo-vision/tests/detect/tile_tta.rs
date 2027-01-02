//! End-to-end integration tests for SAHI tiled inference and Test-Time Augmentation (`Predictor`).

use crate::common::gpu::noisy_image;
use crate::*;
use folo_data::Image;
use folo_test_support::TestDir;
use folo_vision::fusion::{BoxFusion, ScoreRule};
use folo_vision::predict::ImageView;
use folo_vision::tile::{TiledBoxes, compute_tiles, crop_tile, merge_tiled_detections};
use folo_vision::{PredictOptions, Prediction, TileConfig, TileMergeMetric, TtaConfig};

fn tile_cfg(sz: u32, ov: f32, full: bool, tb: usize, max_det: usize) -> TileConfig {
    let mut c = TileConfig::default();
    (c.tile_width, c.tile_height, c.overlap_x, c.overlap_y) = (sz, sz, ov, ov);
    (c.full_image, c.tile_batch, c.max_det) = (full, tb, max_det);
    c
}

fn packed(img: &Image, ch: usize, bgr: bool, pad: usize) -> (Vec<u8>, usize) {
    let stride = img.width as usize * ch + pad;
    let mut out: Vec<u8> = (0..stride * img.height as usize).map(|i| ((i * 89) >> 3) as u8).collect();
    for (row, src) in out.chunks_exact_mut(stride).zip(img.data.chunks_exact(img.width as usize * 3)) {
        for (o, p) in row.chunks_exact_mut(ch).zip(src.as_chunks::<3>().0) {
            o[..3].copy_from_slice(p);
            if bgr {
                o.swap(0, 2);
            }
        }
    }
    (out, stride)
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

#[track_caller]
fn assert_tiles_match_copies(p: &Predictor, cfg: &TileConfig, tag: &str) {
    let imgs = [noisy_image(300, 200, 1), noisy_image(210, 301, 2)];
    let want: Vec<Vec<Detection>> = imgs
        .iter()
        .map(|im| {
            let (mut boxes, mut all) = (TiledBoxes::new(im.width, im.height), Vec::new());
            for rects in compute_tiles(im.width, im.height, cfg).unwrap().chunks(cfg.tile_batch) {
                let copies: Vec<_> = rects.iter().map(|&r| crop_tile(im, r).unwrap()).collect();
                for (&r, pred) in rects.iter().zip(p.predict_batch(&copies).unwrap()) {
                    let dets: Vec<_> = pred
                        .detections
                        .into_iter()
                        .map(|d| Detection { bbox: d.bbox.translate(r.x as f32, r.y as f32), ..d })
                        .collect();
                    all.extend(dets.iter().copied());
                    boxes.add(Some(r), dets);
                }
            }
            if cfg.full_image {
                let d = p.predict(im).unwrap().detections;
                all.extend(d.iter().copied());
                boxes.add(None, d);
            }
            let merged = boxes.merge(cfg).unwrap();
            assert_ne!(merged, merge_tiled_detections(all, im.width, im.height, cfg).unwrap());
            merged
        })
        .collect();
    assert!(want.iter().all(|d| !d.is_empty()), "{tag}: empty");
    let bufs = imgs.each_ref().map(|im| [packed(im, 3, false, 5), packed(im, 4, true, 12)]);
    let views: Vec<[ImageView<'_>; 3]> = imgs
        .iter()
        .zip(&bufs)
        .map(|(im, [rgb, bgra])| {
            [
                im.into(),
                ImageView::rgb_with_stride(im.width, im.height, &rgb.0, rgb.1).unwrap(),
                ImageView::bgra_with_stride(im.width, im.height, &bgra.0, bgra.1).unwrap(),
            ]
        })
        .collect();
    for ((im, w), vs) in imgs.iter().zip(&want).zip(&views) {
        let wb = det_bits(w);
        assert_eq!(pred_bits(&p.predict_tiled(im, cfg).unwrap()), wb, "{tag}");
        for &v in vs {
            let got = p.predict_tiled_view(v, cfg).unwrap();
            assert_timing_sum(&got.timing);
            assert_eq!(pred_bits(&got), wb, "{tag}");
        }
    }
    let owned = batch_pred_bits(&p.predict_batch_tiled(&imgs, cfg).unwrap());
    let got_v = batch_pred_bits(&p.predict_batch_tiled_views(&[views[0][1], views[1][2]], cfg).unwrap());
    assert_eq!(got_v, owned, "{tag}");
}

#[test]
fn sahi_tiled_parity_and_borrowed_views() {
    let pred = v1_pred(2, HeadMode::O2m, 5, true, pcfg(64, 0.0, 50));
    let small = rect_pattern_image(64, 48);
    let direct = pred.predict(&small).unwrap();
    let t96 = |md| TileConfig { max_det: md, ..TileConfig::new(96) };
    assert_eq!(pred.predict_tiled(&small, &t96(50)).unwrap().detections, direct.detections);
    let lim = direct.detections.len().min(3);
    assert_eq!(pred.predict_tiled(&small, &t96(3)).unwrap().detections, direct.detections[..lim]);

    // Batch-invariance across f32/int8/o2o, merge modes, mixed aspects, borrowed views, and GPU
    let img = rect_pattern_image(192, 128);
    let m = fused_v1("n", 2, HeadMode::O2m, 19, true);
    let pred_f32 = Predictor::new(m.fused_eval_clone().unwrap(), pcfg(64, 0.0, 30)).unwrap();
    let mut base = tile_cfg(80, 0.25, true, 1, 40);
    (base.merge_metric, base.merge_threshold, base.merge_fusion) =
        (TileMergeMetric::Ios, 0.5, BoxFusion::Vote);
    let ref_out = pred_f32.predict_tiled(&img, &base).unwrap();
    assert!(!ref_out.detections.is_empty() && ref_out.detections.len() <= 40);
    assert_in_bounds(&ref_out.detections, 192, 128, 0.0);
    let b8 = TileConfig { tile_batch: 8, ..base.clone() };
    assert_eq!(pred_f32.predict_tiled(&img, &b8).unwrap().detections, ref_out.detections);
    let mut sebf_c = base.clone();
    (sebf_c.merge_metric, sebf_c.merge_fusion, sebf_c.full_image) =
        (TileMergeMetric::Iou, BoxFusion::Sebf, false);
    let sebf = pred_f32.predict_tiled(&img, &sebf_c).unwrap();
    assert!(!sebf.detections.is_empty());
    assert_in_bounds(&sebf.detections, 192, 128, 0.0);

    let mixed = [(64, 48), (180, 96), (96, 180)].map(|(w, h)| rect_pattern_image(w, h));
    let tc4 = tile_cfg(80, 0.2, true, 4, 12);
    for (got, im) in pred_f32.predict_batch_tiled(&mixed, &tc4).unwrap().iter().zip(&mixed) {
        assert_eq!(got.detections, pred_f32.predict_tiled(im, &tc4).unwrap().detections);
        assert_timing_sum(&got.timing);
    }

    let c300 = pcfg(64, 0.0, 300);
    let v2p = Predictor::new_v2(build_v2_biased(5, 2, HeadMode::O2m, false), c300.clone()).unwrap();
    for (tag, p, sz, full, tb) in [
        ("v1 o2m", v1_pred(2, HeadMode::O2m, 3, true, c300.clone()), 64, true, 4),
        ("v1 o2o", v1_pred(2, HeadMode::O2o, 3, true, c300.clone()), 80, false, 3),
        ("v2", v2p, 128, true, 1),
        ("int8", q8_v1_pred(3, 4, true, c300), 80, true, 4),
    ] {
        assert_tiles_match_copies(&p, &tile_cfg(sz, 0.25, full, tb, 40), tag);
    }

    let (im90, c64) = (noisy_image(90, 40, 1), tile_cfg(64, 0.2, true, 4, 20));
    assert!(pred.predict_batch_tiled_views(&[], &c64).unwrap().is_empty());
    let bad_cfg = TileConfig { tile_batch: 0, ..c64.clone() };
    let empty = Image { width: 0, height: 4, data: vec![] };
    let short = Image { width: 90, height: 40, data: vec![0; im90.data.len() - 1] };
    for err in [
        pred.predict_batch_tiled_views(&[], &bad_cfg).unwrap_err(),
        pred.predict_tiled_view((&empty).into(), &c64).unwrap_err(),
        pred.predict_batch_tiled_views(&[(&im90).into(), (&short).into()], &c64).unwrap_err(),
    ] {
        assert!(matches!(err, folo_vision::Error::Config(_)), "{err}");
    }

    let _lock = gpu_lock();
    if let Some(dev) = gpu_dev() {
        let mut mg = fused_v1("n", 2, HeadMode::O2m, 3, true);
        mg.to_device(dev).unwrap();
        let pg = Predictor::new(mg, pcfg(64, 0.0, 300)).unwrap();
        for (sz, full) in [(64, true), (80, false)] {
            assert_tiles_match_copies(&pg, &tile_cfg(sz, 0.25, full, 4, 40), &format!("gpu {sz}"));
        }
    }
}

#[test]
fn tta_multiscale_parity_and_max_det_contracts() {
    let (img, pred) = (rect_pattern_image(128, 96), v1_pred(2, HeadMode::O2m, 13, false, pcfg(64, 0.0, 30)));
    let direct = pred.predict(&img).unwrap();
    let id = TtaConfig { hflip: false, scales: vec![1.0], ..Default::default() };
    assert_eq!(pred.predict_tta(&img, &id).unwrap().detections, direct.detections);
    assert_eq!(
        pred.predict_tta(&img, &TtaConfig { max_det: Some(4), ..id }).unwrap().detections,
        direct.detections[..direct.detections.len().min(4)]
    );

    for fusion in [BoxFusion::Vote, BoxFusion::Sebf, BoxFusion::None] {
        let mut a = TtaConfig::default();
        (a.hflip, a.scales, a.merge_iou) = (true, vec![0.5, 1.0, 1.5], Some(0.5));
        (a.merge_fusion, a.class_agnostic, a.max_det) = (fusion, false, Some(25));
        let oa = pred.predict_tta(&img, &a).unwrap();
        let b = TtaConfig { scales: vec![1.5, 0.5, 1.0], ..a };
        assert_eq!(oa.detections, pred.predict_tta(&img, &b).unwrap().detections);
        assert_sorted_scores(&oa.detections);
        assert_in_bounds(&oa.detections, 128, 96, 0.0);
    }

    // Hflip symmetry + manual multiscale TTA parity + batch parity + int8/o2o
    let mut grad = noisy_image(128, 96, 7);
    grad.fill_rect(12, 16, 46, 54, [245, 30, 30]);
    let orig = pred.predict_tta(&grad, &TtaConfig::flip_only()).unwrap();
    let fl = pred.predict_tta(&grad.oriented(2), &TtaConfig::flip_only()).unwrap().detections;
    let unflipped: Vec<_> = fl
        .into_iter()
        .map(|d| Detection { bbox: folo_vision::tta::unflip_xyxy_h(d.bbox, grad.width), ..d })
        .collect();
    assert_dets_close(&orig.detections, &unflipped, 1e-6, 1e-3, "tta hflip");

    let q8 = q8_v1_pred(13, 21, false, pcfg(64, 0.0, 30));
    let q8_cfg = TtaConfig::multi_scale(vec![1.0, 1.5]);
    assert_eq!(
        q8.predict_tta(&img, &q8_cfg).unwrap().detections,
        q8.predict_tta(&img, &q8_cfg).unwrap().detections
    );
    let po = v1_pred(3, HeadMode::O2o, 31, false, pcfg(64, 0.0, 20));
    assert!(!po.predict_tta(&img, &TtaConfig::multi_scale(vec![0.5, 1.0])).unwrap().detections.is_empty());

    let mk = |sz| v1_pred(2, HeadMode::O2m, 53, false, PredictConfig { iou: 0.6, ..pcfg(sz, 0.0, 20) });
    let (p64, p32, p96) = (mk(64), mk(32), mk(96));
    let mut ms = TtaConfig::default();
    (ms.hflip, ms.scales, ms.merge_iou) = (true, vec![0.5, 1.5], Some(0.55));
    (ms.merge_fusion, ms.class_agnostic, ms.max_det) = (BoxFusion::Vote, false, Some(15));
    let want_ms = manual_multiscale_tta(&[&p32, &p96], &img, &ms, 0.6, 20, false);
    assert_eq!(p64.predict_tta(&img, &ms).unwrap().detections, want_ms);
    let pair = [img.clone(), grad];
    let noflip = TtaConfig { hflip: false, scales: vec![0.5, 1.5], ..Default::default() };
    for (p, im) in p64.predict_batch_tta(&pair, &noflip).unwrap().iter().zip(&pair) {
        assert_eq!(p.detections, p64.predict_tta(im, &noflip).unwrap().detections);
    }

    // max_det above/below PredictConfig + strict `>` merge + DflRank prefix + PredictOptions & errors
    let m71 = fused_v1("n", 2, HeadMode::O2m, 71, true);
    let c_lo = PredictConfig { iou: 0.9, ..pcfg(64, 0.0, 2) };
    let pred_lo = Predictor::new(m71.fused_eval_clone().unwrap(), c_lo).unwrap();
    let pred_ref = Predictor::new(m71, PredictConfig { iou: 0.9, ..pcfg(64, 0.0, 12) }).unwrap();
    let im64 = rect_pattern_image(64, 64);
    let want = pred_ref.predict(&im64).unwrap().detections;
    assert!(want.len() > 2);
    let t_hi = TileConfig { tile_width: 128, tile_height: 128, max_det: 12, ..Default::default() };
    let a_hi = TtaConfig { hflip: false, scales: vec![1.0], max_det: Some(12), ..Default::default() };
    assert_eq!(pred_lo.predict_tiled(&im64, &t_hi).unwrap().detections, want);
    assert_eq!(pred_lo.predict_tta(&im64, &a_hi).unwrap().detections, want);

    let (ba, bb) = (det(0., 0., 20., 10., 0.9, 0), det(10., 0., 30., 10., 0.8, 0));
    let mut mc = TileConfig::default();
    (mc.merge_metric, mc.merge_threshold, mc.merge_fusion) =
        (TileMergeMetric::Ios, folo_vision::boxes::box_iou(&ba.bbox, &bb.bbox), BoxFusion::Vote);
    let merged = merge_tiled_detections(vec![ba, bb], 100, 100, &mc).unwrap();
    assert!(merged.len() == 1 && merged[0].bbox == ba.bbox);

    let m19 = fused_v1("n", 2, HeadMode::O2m, 19, true);
    let im192 = rect_pattern_image(192, 128);
    let mut t_no = tile_cfg(80, 0.25, true, 4, 300);
    (t_no.merge_threshold, t_no.merge_fusion) = (1.0, BoxFusion::None);
    let a_no = TtaConfig { merge_iou: Some(1.0), merge_fusion: BoxFusion::None, ..TtaConfig::flip_only() };
    for tiled in [true, false] {
        let run = |md| {
            let c = PredictConfig { score: ScoreRule::DflRank, fusion: BoxFusion::Sebf, ..pcfg(64, 0.0, md) };
            let p = Predictor::new(m19.fused_eval_clone().unwrap(), c).unwrap();
            if tiled {
                p.predict_tiled(&im192, &TileConfig { max_det: md, ..t_no.clone() }).unwrap().detections
            } else {
                p.predict_tta(&im192, &a_no).unwrap().detections
            }
        };
        let all = run(300);
        assert!(all.len() > 10 && run(1) == all[..1] && run(5) == all[..5]);
    }

    let dir = TestDir::new("tile-tta-opts");
    let img_path = dir.join("scene.png");
    folo_data::write_image(&im64, &img_path, folo_data::ImageFormat::Png).unwrap();
    let (tcfg, acfg) = (tile_cfg(80, 0.2, false, 4, 300), TtaConfig::multi_scale(vec![0.5, 1.0]));
    let ot = pred_ref.predict_file_with_options(&img_path, &PredictOptions::with_tile(tcfg.clone())).unwrap();
    assert_eq!(ot.detections, pred_ref.predict_file_tiled(&img_path, &tcfg).unwrap().detections);
    let oa = pred_ref.predict_file_with_options(&img_path, &PredictOptions::with_tta(acfg.clone())).unwrap();
    assert_eq!(oa.detections, pred_ref.predict_file_tta(&img_path, &acfg).unwrap().detections);
    assert!(pred_ref.predict_batch_tiled(&[], &tcfg).unwrap().is_empty());
    assert!(pred_ref.predict_batch_tta(&[], &acfg).unwrap().is_empty());
    assert!(pred_ref.predict_tiled(&im64, &TileConfig { overlap_x: 1.0, ..tcfg }).is_err());
    assert!(pred_ref.predict_tta(&im64, &TtaConfig { scales: vec![-0.5], ..Default::default() }).is_err());
    let both = PredictOptions { tta: Some(acfg), tile: Some(TileConfig::default()) };
    assert!(pred_ref.predict_with_options(&im64, &both).is_err());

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
        let batch = g64.predict_batch_tta(&pair, &ms).unwrap();
        assert_dets_close(&batch[0].detections, &single.detections, 1e-3, 0.25, "gpu tta[0]");
    }
}

#[test]
fn fit_area_paired_pyramid_and_tta_hflip_val_parity() {
    use folo_data::{Dataset, Format, ImageFormat, Split};
    use folo_vision::model::Detector;
    use folo_vision::val::{
        ValConfig, validate_adaptive_pair_detector, validate_adaptive_pyramid_detector, validate_detector,
        validate_pyramid_detector, validate_refined_edges_detector, validate_refined_pyramid_detector,
    };
    use std::sync::Arc;

    // Fit-area + paired + pyramid + refined pyramid single-vs-batch parity
    let make = |sz, rect| v1_pred(2, HeadMode::O2m, 47, false, PredictConfig { rect, ..pcfg(sz, 0., 12) });
    let pred = make(96, false);
    let wide = [rect_pattern_image(128, 64), rect_pattern_image(90, 45)];
    let fitted = pred.predict_batch_fit_area(&wide, true).unwrap();
    for (p, r) in fitted.iter().zip(make(128, true).predict_batch_refined_edges(&wide).unwrap()) {
        assert!(!p.detections.is_empty() && p.detections == r.detections);
    }
    assert_dets_close(
        &pred.predict_fit_area(&wide[0], true).unwrap().detections,
        &fitted[0].detections,
        1e-5,
        1e-3,
        "fit area",
    );

    let rcfg = PredictConfig { score: ScoreRule::DflRank, fusion: BoxFusion::Sebf, ..pcfg(64, 0., 12) };
    let (pv, q8) = (v1_pred(2, HeadMode::O2m, 47, true, rcfg.clone()), q8_v1_pred(13, 21, false, rcfg));
    let imgs = [(37, 81), (127, 41)].map(|(w, h)| rect_pattern_image(w, h));
    assert!(
        pv.predict_batch_paired(&[], 63).is_err() && pv.predict_batch_pyramid(&[], [64, 95, 64, 64]).is_err()
    );
    let sizes = [64, 96, 128, 64];
    for (p, tag) in [(&pv, "f32"), (&q8, "q8")] {
        let chk = |a: Vec<Detection>, b: Vec<Detection>| assert_dets_close(&a, &b, 1e-5, 1e-3, tag);
        chk(
            p.predict_batch_paired(&imgs, 96).unwrap()[0].detections.clone(),
            p.predict_paired(&imgs[0], 96).unwrap().detections,
        );
        chk(
            p.predict_batch_pyramid(&imgs, sizes).unwrap()[0].detections.clone(),
            p.predict_pyramid(&imgs[0], sizes).unwrap().detections,
        );
        let rs = [64, 96, 64, 96];
        chk(
            p.predict_batch_refined_pyramid(&imgs, rs).unwrap()[0].detections.clone(),
            p.predict_refined_pyramid(&imgs[0], rs).unwrap().detections,
        );
    }

    // tta_hflip validator vs predictor parity across single, edges, pyramid, refined pyramid, adaptive
    let dir = TestDir::new("tta-hflip-val");
    let (img_dir, lbl_dir) = (dir.join("images/val"), dir.join("labels/val"));
    std::fs::create_dir_all(&img_dir).unwrap();
    std::fs::create_dir_all(&lbl_dir).unwrap();
    let yaml = "path: .\ntrain: images/val\nval: images/val\nnames: [circle, square]\n";
    std::fs::write(dir.join("data.yaml"), yaml).unwrap();
    let vimgs = [rect_pattern_image(96, 64), rect_pattern_image(64, 64), rect_pattern_image(80, 96)];
    for (i, im) in vimgs.iter().enumerate() {
        folo_data::write_image(im, &img_dir.join(format!("im{i}.png")), ImageFormat::Png).unwrap();
        std::fs::write(lbl_dir.join(format!("im{i}.txt")), "0 0.35 0.45 0.25 0.30\n").unwrap();
    }
    let oo = folo_data::OpenOptions { format: Format::Yolo, ..Default::default() };
    let loaded = folo_data::open_splits(dir.path(), &oo, &[Split::Val]).unwrap();
    let ds: Arc<dyn Dataset> = Arc::new(loaded.split(Split::Val).clone());
    let base = fused_v1("n", 2, HeadMode::O2m, 59, false);
    let model = Detector::from(base.fused_eval_clone().unwrap());

    let check_ms = |val_dets: &[(usize, Vec<Detection>)], pr: &[Prediction], tag: &str| {
        assert_eq!(val_dets.len(), pr.len(), "{tag}");
        for ((_, got), p) in val_dets.iter().zip(pr) {
            let want = &p.detections;
            assert_eq!(got.len(), want.len(), "{tag}");
            let mut matched = vec![false; want.len()];
            for a in got {
                let near = |b: &Detection| {
                    a.class == b.class
                        && (a.score - b.score).abs() < 1e-4
                        && a.bbox
                            .to_array()
                            .into_iter()
                            .zip(b.bbox.to_array())
                            .all(|(u, v)| (u - v).abs() < 1e-3)
                };
                let j = want
                    .iter()
                    .enumerate()
                    .position(|(j, b)| !matched[j] && near(b))
                    .unwrap_or_else(|| panic!("{tag}: no match for {a:?}"));
                matched[j] = true;
            }
        }
    };
    let mut pc_on = pcfg(64, 0.001, 16);
    (pc_on.iou, pc_on.rect, pc_on.fusion, pc_on.score, pc_on.tta_hflip) =
        (0.78, false, BoxFusion::Sebf, ScoreRule::DflRank, true);
    let mut pred_on = Predictor::new(base, pc_on).unwrap();
    pred_on.set_multi_label(true);
    let make_val = |tta_hflip, workers| {
        let mut vc = ValConfig { samples: 2, keep_detections: true, workers, ..ValConfig::new(64, 2) }
            .with_tta_hflip(tta_hflip);
        (vc.nms.conf, vc.nms.iou, vc.nms.max_det, vc.nms.fusion, vc.nms.score) =
            (0.001, 0.78, 16, BoxFusion::Sebf, ScoreRule::DflRank);
        vc
    };
    let (v0, v2, vf0) = (make_val(true, 0), make_val(true, 2), make_val(false, 0));
    let vd = validate_detector(&model, ds.clone(), &v0).unwrap().detections;
    check_ms(&vd, &pred_on.predict_batch(&vimgs).unwrap(), "single");
    let ve = validate_refined_edges_detector(&model, ds.clone(), &v0).unwrap().detections;
    check_ms(&ve, &pred_on.predict_batch_refined_edges(&vimgs).unwrap(), "edges");

    let sides = [64, 96, 64, 96];
    let vp = validate_pyramid_detector(&model, ds.clone(), &v0, sides).unwrap().detections;
    check_ms(&vp, &pred_on.predict_batch_pyramid(&vimgs, sides).unwrap(), "pyr");
    let vr0 = validate_refined_pyramid_detector(&model, ds.clone(), &v0, sides).unwrap();
    let vr2 = validate_refined_pyramid_detector(&model, ds.clone(), &v2, sides).unwrap();
    let vrf = validate_refined_pyramid_detector(&model, ds.clone(), &vf0, sides).unwrap();
    assert!(vr0.detections == vr2.detections && vr0.detections != vrf.detections);
    check_ms(&vr0.detections, &pred_on.predict_batch_refined_pyramid(&vimgs, sides).unwrap(), "rpyr");

    let asc = [64, 96, 128, 160];
    let (va_p, vf) = validate_adaptive_pyramid_detector(&model, ds.clone(), &v0, asc).unwrap();
    let (pa_p, pf) = pred_on.predict_batch_adaptive_pyramid(&vimgs, asc).unwrap();
    assert_eq!(vf, pf.iter().filter(|&&u| u).count());
    check_ms(&va_p.detections, &pa_p, "adaptive-pyr");

    let (va_pair, vc_cnt) = validate_adaptive_pair_detector(&model, ds, &v0, asc).unwrap();
    let (pa_pair, pc) = pred_on.predict_batch_adaptive_pair(&vimgs, asc).unwrap();
    assert_eq!(vc_cnt, [asc[1], asc[2], asc[3]].map(|s| pc.iter().filter(|&&x| x == s).count()));
    check_ms(&va_pair.detections, &pa_pair, "adaptive-pair");
}
