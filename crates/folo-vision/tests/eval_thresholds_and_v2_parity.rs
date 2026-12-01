//! Integration tests for global & per-class F1-optimal confidence threshold calibration, per-class threshold
//! filtering across NMS/Soft-NMS/Matrix-NMS/ELC/Consensus/o2o/dense-vs-lazy, and complete `folo2` inference
//! parity across `f32`/`int8`/`o2m`/`o2o`/`iou_head`/SAHI/TTA/ByteTrack.

mod common;

use std::collections::BTreeMap;
use std::sync::Arc;

use common::{
    assert_dense_eq_lazy_v2, calibrate_v2, det, det_bits, fused_v2, hash_pattern_image, lazy_dets_v1,
    rand_img_tensor, shapes_cfg, truth,
};
use folo_core::rng::Rng;
use folo_core::{Device, Tensor, no_grad};
use folo_data::Split;
use folo_data::synthetic::SyntheticDataset;
use folo_nn::Module;
use folo_vision::boxes::Xyxy;
use folo_vision::fusion::{BoxFusion, ScoreRule};
use folo_vision::metrics::{EvalReport, Evaluator};
use folo_vision::model::HeadMode;
use folo_vision::model::quant::Method;
use folo_vision::model::v2::DEFAULT_IOU_FUSION_ALPHA;
use folo_vision::nms::{
    Candidate, Detection, NmsConfig, NmsKind, nms_candidates, nms_detections, non_max_suppression,
    non_max_suppression_pairs, non_max_suppression_rows, topk_candidates, topk_detections,
};
use folo_vision::tile::{TileConfig, TileMergeMetric};
use folo_vision::track::TrackConfig;
use folo_vision::tta::{PredictOptions, TtaConfig};
use folo_vision::val::{ValConfig, check_config_detector, validate_detector, validate_v2};
use folo_vision::{
    Detector, FoloModel, FoloV2Config, FoloV2Model, ModelConfig, OperatingPoint, PredictConfig, Predictor,
    ThresholdCalibration,
};

fn set_biases(opts: impl IntoIterator<Item = Option<Tensor>>, vals: &[f32]) {
    let _g = no_grad();
    let src = Tensor::from_vec(vals.to_vec(), [vals.len()]).unwrap();
    for b in opts.into_iter().flatten() {
        b.copy_from(&src).unwrap();
    }
}

fn build_v2_model(seed: u64, nc: usize, head: HeadMode, iou_head: bool) -> FoloV2Model {
    let m = fused_v2(FoloV2Config::new("n", nc).unwrap().with_head(head).with_iou_head(iou_head), seed, None);
    let biases: Vec<f32> = (0..nc).map(|c| -0.6 + 0.55 * c as f32).collect();
    let mut targets: Vec<Option<Tensor>> =
        m.head.levels.iter().map(|lv| lv.cls_branch.out.bias.clone()).collect();
    if let Some(o2o) = &m.head.o2o_cls {
        targets.extend(o2o.iter().map(|lv| lv.cls_branch.out.bias.clone()));
    }
    set_biases(targets, &biases);
    m
}

fn cls_scores(dets: &[Detection]) -> Vec<(u32, f32)> {
    dets.iter().map(|d| (d.class, d.score)).collect()
}

#[test]
fn evaluator_per_class_and_global_f1_threshold_calibration_exact() {
    let img0_t = [
        truth(10.0, 10.0, 40.0, 40.0, 0),
        truth(50.0, 10.0, 80.0, 40.0, 1),
        truth(90.0, 10.0, 120.0, 40.0, 2),
    ];
    let img0_p = [
        det(10.0, 10.0, 40.0, 40.0, 0.30, 0),
        det(200.0, 200.0, 220.0, 220.0, 0.15, 0),
        det(50.0, 10.0, 80.0, 40.0, 0.90, 1),
        det(230.0, 200.0, 250.0, 220.0, 0.65, 1),
        det(260.0, 200.0, 280.0, 220.0, 0.55, 1),
        det(290.0, 200.0, 310.0, 220.0, 0.60, 2),
    ];
    let img1_t = [truth(10.0, 50.0, 40.0, 80.0, 0), truth(50.0, 50.0, 80.0, 80.0, 1)];
    let img1_p = [
        det(10.0, 50.0, 40.0, 80.0, 0.25, 0),
        det(50.0, 50.0, 80.0, 80.0, 0.75, 1),
        det(200.0, 240.0, 220.0, 260.0, 0.45, 1),
    ];

    let (mut ev, mut ev_a, mut ev_b) = (Evaluator::new(4), Evaluator::new(4), Evaluator::new(4));
    ev.add_image(&img0_p, &img0_t);
    ev.add_image(&img1_p, &img1_t);
    let report = ev.compute();
    ev_a.add_image(&img0_p, &img0_t);
    ev_b.add_image(&img1_p, &img1_t);
    ev_a.merge(ev_b);
    assert_eq!(ev_a.compute().thresholds, report.thresholds);

    let cal = report.calibrated_thresholds();
    assert!(cal == &report.thresholds && cal.validate().is_ok());
    assert_eq!(
        (cal.global.best_conf, cal.global.best_f1, cal.global.precision, cal.global.recall),
        (report.best_conf, report.f1, report.precision, report.recall)
    );
    assert_eq!(cal.per_class.len(), 3);
    for (idx, (cls, conf, f1, p, r, truths, preds)) in [
        (0u32, 0.25f32, 1.0f32, 1.0f32, 1.0f32, 2u64, 3u64),
        (1, 0.75, 1.0, 1.0, 1.0, 2, 5),
        (2, 1.0, 0.0, 0.0, 0.0, 1, 1),
    ]
    .into_iter()
    .enumerate()
    {
        let c = &cal.per_class[idx];
        assert_eq!((c.class, c.truths, c.preds), (cls, truths, preds));
        assert!(
            (c.best_conf - conf).abs() < 1e-6
                && (c.best_f1 - f1).abs() < 1e-6
                && (c.precision - p).abs() < 1e-6
                && (c.recall - r).abs() < 1e-6
        );
    }
    assert!((cal.macro_f1 - (2.0 / 3.0)).abs() < 1e-6 && cal.macro_f1 > cal.global.best_f1 + 0.05);
    assert!(
        (cal.threshold_for(0) - 0.25).abs() < 1e-6
            && (cal.threshold_for(1) - 0.75).abs() < 1e-6
            && (cal.threshold_for(2) - 1.0).abs() < 1e-6
            && cal.threshold_for(3) == cal.global.best_conf
    );
    let map = cal.per_class_map();
    assert!(map.len() == 3 && !map.contains_key(&3));

    let empty = Evaluator::new(4).compute();
    assert!(
        empty.thresholds.is_empty()
            && empty.thresholds.global == OperatingPoint::default()
            && empty.thresholds.macro_f1 == 0.0
    );

    let json = serde_json::to_string(&report).unwrap();
    assert_eq!(serde_json::from_str::<EvalReport>(&json).unwrap(), report);
    let mut val: serde_json::Value = serde_json::from_str(&json).unwrap();
    val.as_object_mut().unwrap().remove("thresholds");
    assert_eq!(
        serde_json::from_value::<EvalReport>(val).unwrap().thresholds,
        ThresholdCalibration::default()
    );
}

#[test]
fn nms_and_topk_per_class_conf_all_modes_and_variants() {
    let boxes = [0.0, 30.0, 60.0, 90.0, 120.0].map(|x| Xyxy::new(x, 0.0, x + 20.0, 20.0));
    let scores = [0.65, 0.25, 0.05, 0.75, 0.05, 0.05, 0.05, 0.22, 0.05, 0.05, 0.05, 0.40, 0.05, 0.05, 0.50];
    let rows: Vec<f32> = boxes
        .iter()
        .enumerate()
        .flat_map(|(i, b)| b.to_array().into_iter().chain(scores[i * 3..(i + 1) * 3].iter().copied()))
        .collect();

    let cfg = NmsConfig {
        conf: 0.45,
        per_class_conf: Some(BTreeMap::from([(0, 0.70), (1, 0.20)])),
        ..NmsConfig::default()
    };
    let out = non_max_suppression(&boxes, &scores, 3, &cfg);
    assert_eq!(out, non_max_suppression_rows(&rows, 3, &cfg));
    assert_eq!(cls_scores(&out), vec![(0, 0.75), (2, 0.50), (1, 0.22)]);

    let single_cands: Vec<Candidate> = [(0, 0, 0.65), (1, 0, 0.75), (2, 1, 0.22), (3, 2, 0.40), (4, 2, 0.50)]
        .map(|(a, class, score)| Candidate { anchor: a as u32, class, score, bbox: boxes[a] })
        .to_vec();
    assert_eq!(nms_candidates(&single_cands, &cfg), out);
    let raw_dets: Vec<_> =
        single_cands.iter().map(|c| Detection { bbox: c.bbox, score: c.score, class: c.class }).collect();
    assert_eq!(nms_detections(&raw_dets, &cfg), out);

    let cfg_ml = NmsConfig { multi_label: true, ..cfg.clone() };
    let out_ml = non_max_suppression(&boxes, &scores, 3, &cfg_ml);
    let ml_floor = cfg_ml.candidate_conf();
    let pairs: Vec<_> = (0..boxes.len())
        .flat_map(|a| {
            (0..3).filter_map(move |c| {
                (scores[a * 3 + c] > ml_floor).then_some((a as u32, c as u32, scores[a * 3 + c]))
            })
        })
        .collect();
    assert_eq!(non_max_suppression_pairs(pairs, |a| boxes[a as usize], &cfg_ml), out_ml);
    assert_eq!(cls_scores(&out_ml), vec![(0, 0.75), (2, 0.50), (1, 0.25), (1, 0.22)]);

    assert_eq!(
        (topk_detections(&boxes, &scores, 3, &cfg), topk_candidates(&single_cands, &cfg)),
        (out.clone(), out)
    );
    assert_eq!(
        cls_scores(&topk_detections(&boxes, &scores, 3, &cfg_ml)),
        vec![(0, 0.75), (2, 0.50), (1, 0.25)]
    );

    let soft_map = BTreeMap::from([(0, 0.50), (1, 0.10)]);
    let (b_hi, b_lo, b_lo2) =
        (Xyxy::new(0.0, 0.0, 10.0, 10.0), Xyxy::new(1.0, 0.0, 11.0, 10.0), Xyxy::new(0.0, 1.0, 10.0, 11.0));
    let soft_dets = [
        Detection { bbox: b_hi, score: 0.90, class: 0 },
        Detection { bbox: b_lo, score: 0.80, class: 0 },
        Detection { bbox: b_hi, score: 0.90, class: 1 },
        Detection { bbox: b_lo, score: 0.80, class: 1 },
    ];
    let ag_dets = [
        Detection { bbox: b_hi, score: 0.95, class: 0 },
        Detection { bbox: b_lo, score: 0.85, class: 0 },
        Detection { bbox: b_lo2, score: 0.80, class: 1 },
    ];
    for kind in [
        NmsKind::SoftLinear,
        NmsKind::SoftGaussian { sigma: 0.5 },
        NmsKind::MatrixLinear,
        NmsKind::MatrixGaussian { sigma: 0.5 },
    ] {
        let scfg = NmsConfig {
            conf: 0.25,
            iou: 0.5,
            nms_kind: kind,
            per_class_conf: Some(soft_map.clone()),
            ..Default::default()
        };
        let kept = nms_detections(&soft_dets, &scfg);
        assert_eq!(
            (kept.iter().filter(|d| d.class == 0).count(), kept.iter().filter(|d| d.class == 1).count()),
            (1, 2),
            "{kind:?}"
        );
        let ag_cfg = NmsConfig { agnostic: true, ..scfg };
        let ag_kept = nms_detections(&ag_dets, &ag_cfg);
        assert!(
            ag_kept.iter().all(|d| d.score > ag_cfg.conf_for_class(d.class))
                && ag_kept.iter().any(|d| d.class == 1)
                && ag_kept.iter().filter(|d| d.class == 0).count() == 1
        );
    }

    let elc_cfg = NmsConfig {
        conf: 0.25,
        score: ScoreRule::Elc,
        per_class_conf: Some(BTreeMap::from([(0, 0.05), (1, 0.50)])),
        ..Default::default()
    };
    assert_eq!(
        (elc_cfg.candidate_conf_for_class(0), elc_cfg.candidate_conf_for_class(1), elc_cfg.candidate_conf()),
        (0.05, 0.10, 0.05)
    );
    let elc_dets = [
        det(0.0, 0.0, 20.0, 20.0, 0.08, 0),
        det(50.0, 0.0, 70.0, 20.0, 0.40, 1),
        det(100.0, 0.0, 120.0, 20.0, 0.90, 1),
    ];
    assert_eq!(nms_detections(&elc_dets, &elc_cfg).iter().map(|d| d.class).collect::<Vec<_>>(), vec![1, 0]);

    assert!(!serde_json::to_string(&NmsConfig::default()).unwrap().contains("per_class_conf"));
    assert_eq!(serde_json::from_str::<NmsConfig>(&serde_json::to_string(&cfg).unwrap()).unwrap(), cfg);
}

#[test]
fn dense_vs_candidate_first_per_class_conf_bit_exact_v1_and_v2() {
    let nms = NmsConfig {
        conf: 0.40,
        iou: 0.65,
        max_det: 20,
        per_class_conf: Some(BTreeMap::from([(0, 0.55), (1, 0.25)])),
        ..Default::default()
    };
    let x = rand_img_tensor(2, 64, 64, 99);
    let check_nonempty = |dense: &[Vec<Detection>], tag: &str| {
        assert!(dense.iter().any(|v| !v.is_empty()), "{tag}: empty");
        assert!(dense.iter().flatten().all(|d| d.score > nms.conf_for_class(d.class)), "{tag}");
    };
    for mode in [HeadMode::O2m, HeadMode::O2o] {
        let mut cfg = ModelConfig::new("n", 3).unwrap();
        cfg.head = mode.as_str().into();
        let mut m = FoloModel::with_rng(cfg, &mut Rng::seed(101)).unwrap();
        m.eval();
        m.fuse().unwrap();
        let per_level = [[-0.2, -1.5, -1.5], [-1.5, -0.2, -1.5], [0.6, -1.5, 0.5]];
        for (lv, vals) in m.head.levels.iter().zip(&per_level) {
            set_biases([lv.cls_branch.out.bias.clone()], vals);
        }
        if let Some(o2o) = &m.head.o2o {
            for (lv, vals) in o2o.iter().zip(&per_level) {
                set_biases([lv.cls_branch.out.bias.clone()], vals);
            }
        }
        let _g = no_grad();
        let (dense, lazy) = (m.forward(&x).unwrap().detections(&nms).unwrap(), lazy_dets_v1(&m, &x, &nms));
        assert_eq!((dense.len(), lazy.len()), (x.dims()[0], x.dims()[0]), "v1 {mode:?}: batch len");
        for (i, (d, l)) in dense.iter().zip(&lazy).enumerate() {
            assert_eq!(det_bits(d), det_bits(l), "v1 {mode:?} img {i}");
        }
        check_nonempty(&dense, &format!("v1 {mode:?}"));

        let v2 = build_v2_model(202, 3, mode, false);
        let dense_v2 = assert_dense_eq_lazy_v2(&v2, &x, &nms, &format!("v2 {mode:?}"));
        check_nonempty(&dense_v2, &format!("v2 {mode:?}"));
    }
}

#[test]
fn val_calibration_feeds_into_predictor_and_rejects_invalid_thresholds() {
    let ds = Arc::new(
        SyntheticDataset::new(shapes_cfg(2, 2, 64, 11, &["circle", "square", "triangle"]), Split::Val)
            .unwrap(),
    );
    let model = build_v2_model(303, 3, HeadMode::O2m, true);
    let val_cfg = ValConfig { workers: 1, ..ValConfig::new(64, 2) };
    let res = validate_v2(&model, ds.clone(), &val_cfg).unwrap();
    let det_res =
        validate_detector(&Detector::from(model.fused_eval_clone().unwrap()), ds, &val_cfg).unwrap();
    assert_eq!(
        (res.thresholds(), res.per_class_conf()),
        (det_res.thresholds(), res.thresholds().per_class_map())
    );
    assert!(!res.thresholds().is_empty() && res.thresholds().validate().is_ok());

    let detector = Detector::from(model.fused_eval_clone().unwrap());
    for bad in [f32::NAN, -0.05, 1.05, f32::INFINITY] {
        let bad_map = BTreeMap::from([(0, bad)]);
        let mut bad_val = val_cfg.clone();
        bad_val.nms.per_class_conf = Some(bad_map.clone());
        assert!(check_config_detector(&detector, 3, &bad_val).is_err());
        let mut pred = Predictor::new_v2(
            model.fused_eval_clone().unwrap(),
            PredictConfig { imgsz: 64, ..Default::default() },
        )
        .unwrap();
        assert!(pred.set_per_class_conf(Some(bad_map.clone())).is_err());
        assert!(pred.with_per_class_conf(bad_map).is_err());
    }

    let mut predictor =
        Predictor::new_v2(model, PredictConfig { imgsz: 64, conf: 0.30, ..Default::default() })
            .unwrap()
            .with_calibrated_thresholds(res.thresholds())
            .unwrap();
    assert_eq!(
        (predictor.config().conf, predictor.per_class_conf()),
        (res.thresholds().global.best_conf, Some(&res.per_class_conf()))
    );
    let saved_conf = predictor.config().conf;
    predictor.apply_calibrated_thresholds(&ThresholdCalibration::default()).unwrap();
    assert!(predictor.config().conf == saved_conf && predictor.per_class_conf().is_none());
}

#[test]
fn folo2_complete_inference_parity_f32_int8_o2m_o2o_iou_head_sahi_tta_bytetrack_and_per_class_conf() {
    let (img_small, img_large) = (hash_pattern_image(64, 64, 1), hash_pattern_image(96, 80, 2));
    let seq_frames = [1, 2, 3].map(|p| hash_pattern_image(64, 64, p));
    let per_class = BTreeMap::from([(0, 0.72), (1, 0.20), (2, 0.35)]);

    for (label, head_mode, iou_head, use_int8) in [
        ("f32_o2m", HeadMode::O2m, false, false),
        ("f32_o2o", HeadMode::O2o, false, false),
        ("f32_o2m_iou_head", HeadMode::O2m, true, false),
        ("int8_o2m", HeadMode::O2m, false, true),
        ("int8_o2o", HeadMode::O2o, false, true),
    ] {
        let mut model = build_v2_model(505, 3, head_mode, iou_head);
        if use_int8 {
            model
                .set_int8(Some(calibrate_v2(&model, &rand_img_tensor(1, 64, 64, 606), Method::MinMax)))
                .unwrap();
        }
        assert_eq!(model.int8().is_some(), use_int8, "{label}");

        let base_cfg =
            PredictConfig { imgsz: 64, conf: 0.40, iou: 0.65, max_det: 50, rect: true, ..Default::default() };
        let pred = Predictor::new_v2(model.fused_eval_clone().unwrap(), base_cfg.clone())
            .unwrap()
            .with_per_class_conf(per_class.clone())
            .unwrap();
        assert_eq!((pred.device(), pred.detector().int8().is_some()), (Device::Cpu, use_int8));
        let check_thr = |dets: &[Detection], ctx: &str| {
            assert!(
                dets.iter().all(|d| d.score > per_class.get(&d.class).copied().unwrap_or(base_cfg.conf)),
                "{label} ({ctx})"
            );
        };

        // 1. Single, batch & manual prepare/finish parity.
        let p_single = pred.predict(&img_small).unwrap();
        check_thr(&p_single.detections, "predict");
        let p_batch = pred.predict_batch(&[img_small.clone(), img_small.clone()]).unwrap();
        assert_eq!(
            (&p_batch[0].detections, &p_batch[1].detections),
            (&p_single.detections, &p_single.detections)
        );
        if !use_int8 {
            let batch = pred.prepare(std::slice::from_ref(&img_small), true).unwrap();
            let decoded =
                pred.forward_detector(&batch).unwrap().decode_images(DEFAULT_IOU_FUSION_ALPHA).unwrap();
            assert_eq!(pred.finish(&batch, decoded, 3)[0], p_single.detections, "{label}: manual parity");
        }

        // 2. SAHI tiled inference.
        let one_tile = TileConfig {
            tile_width: 64,
            tile_height: 64,
            overlap_x: 0.2,
            overlap_y: 0.2,
            full_image: false,
            max_det: 50,
            ..Default::default()
        };
        assert_eq!(pred.predict_tiled(&img_small, &one_tile).unwrap().detections, p_single.detections);
        let tiled_b1 = TileConfig {
            tile_width: 64,
            tile_height: 64,
            overlap_x: 0.25,
            overlap_y: 0.25,
            tile_batch: 1,
            full_image: true,
            merge_metric: TileMergeMetric::Ios,
            max_det: 50,
            ..Default::default()
        };
        let tiled_b4 = TileConfig { tile_batch: 4, ..tiled_b1.clone() };
        let (p_t1, p_t4) = (
            pred.predict_tiled(&img_large, &tiled_b1).unwrap(),
            pred.predict_tiled(&img_large, &tiled_b4).unwrap(),
        );
        assert_eq!(p_t1.detections, p_t4.detections);
        check_thr(&p_t1.detections, "SAHI");
        assert_eq!(
            pred.predict_with_options(&img_large, &PredictOptions::with_tile(tiled_b4)).unwrap().detections,
            p_t1.detections
        );

        // 3. TTA inference.
        assert_eq!(
            pred.predict_tta(
                &img_small,
                &TtaConfig { scales: vec![1.0], hflip: false, ..Default::default() }
            )
            .unwrap()
            .detections,
            p_single.detections
        );
        let tta_ab = TtaConfig { scales: vec![0.5, 1.0], hflip: true, ..Default::default() };
        let tta_ba = TtaConfig { scales: vec![1.0, 0.5], hflip: true, ..Default::default() };
        let (p_ab, p_ba) =
            (pred.predict_tta(&img_small, &tta_ab).unwrap(), pred.predict_tta(&img_small, &tta_ba).unwrap());
        assert_eq!(p_ab.detections, p_ba.detections);
        check_thr(&p_ab.detections, "TTA");
        assert_eq!(
            pred.predict_batch_tta(&[img_small.clone(), img_small.clone()], &tta_ab).unwrap()[0].detections,
            p_ab.detections
        );
        assert_eq!(
            pred.predict_with_options(&img_small, &PredictOptions::with_tta(tta_ab)).unwrap().detections,
            p_ab.detections
        );

        // 4. ByteTrack predict_sequence clamps high per-class thresholds to ByteTrack floor.
        let trk_cfg =
            TrackConfig { high_thresh: 0.45, low_thresh: 0.15, new_track_thresh: 0.45, ..Default::default() };
        let seq = pred.predict_sequence(&seq_frames, &trk_cfg).unwrap();
        assert_eq!(seq.len(), seq_frames.len());
        for (idx, f) in seq.iter().enumerate() {
            assert!(
                f.frame_index == idx
                    && (f.width, f.height) == (64, 64)
                    && f.timing.total_ms >= 0.0
                    && f.timing.total_ms.is_finite()
            );
        }
        let pred_high = Predictor::new_v2(model.fused_eval_clone().unwrap(), base_cfg.clone())
            .unwrap()
            .with_per_class_conf(BTreeMap::from([(0, 0.99), (1, 0.99), (2, 0.99)]))
            .unwrap();
        let pred_plain = Predictor::new_v2(model, base_cfg).unwrap();
        let seq_high = pred_high.predict_sequence(&seq_frames, &trk_cfg).unwrap();
        let seq_plain = pred_plain.predict_sequence(&seq_frames, &trk_cfg).unwrap();
        assert_eq!(
            (seq_high.len(), seq_plain.len()),
            (seq_frames.len(), seq_frames.len()),
            "{label}: sequence length"
        );
        for (a, b) in seq_high.iter().zip(&seq_plain) {
            assert_eq!(a.tracks, b.tracks, "{label}: ByteTrack floor clamp");
        }
    }
}

#[test]
fn calibrated_handoff_preserves_inclusive_boundaries_and_final_score_filtering() {
    let truths = [
        truth(10.0, 10.0, 30.0, 30.0, 0),
        truth(50.0, 10.0, 70.0, 30.0, 1),
        truth(90.0, 10.0, 110.0, 30.0, 2),
    ];
    let preds = [
        det(10.0, 10.0, 30.0, 30.0, 0.0, 0),
        det(50.0, 10.0, 70.0, 30.0, 0.25, 1),
        det(150.0, 10.0, 170.0, 30.0, 0.15, 1),
        det(90.0, 10.0, 110.0, 30.0, 1.0, 2),
        det(190.0, 10.0, 210.0, 30.0, 0.80, 2),
    ];
    let mut ev = Evaluator::new(3);
    ev.add_image(&preds, &truths);
    let report = ev.compute();
    let cal = report.calibrated_thresholds();
    assert!(
        cal.per_class[0].best_conf == 0.0
            && (cal.per_class[1].best_conf - 0.25).abs() < 1e-6
            && cal.per_class[2].best_conf == 1.0
    );

    let pred = Predictor::new_v2(
        build_v2_model(707, 3, HeadMode::O2m, false),
        PredictConfig { imgsz: 64, ..Default::default() },
    )
    .unwrap()
    .with_calibrated_thresholds(cal)
    .unwrap();
    assert!(pred.conf_inclusive());
    let img = hash_pattern_image(64, 64, 1);
    let batch = pred.prepare(std::slice::from_ref(&img), true).unwrap();
    let boxes: Vec<Xyxy> = preds.iter().map(|d| d.bbox).collect();
    let mut scores = vec![-1.0f32; preds.len() * 3];
    for (i, d) in preds.iter().enumerate() {
        scores[i * 3 + d.class as usize] = d.score;
    }
    let want_pairs = vec![(2, 1.0), (1, 0.25), (0, 0.0)];
    assert_eq!(cls_scores(&pred.finish(&batch, vec![(boxes.clone(), scores.clone())], 3)[0]), want_pairs);

    let inc_cfg = NmsConfig {
        conf: cal.global.best_conf,
        per_class_conf: Some(cal.per_class_map()),
        conf_inclusive: true,
        ..Default::default()
    };
    assert_eq!(topk_detections(&boxes, &scores, 3, &inc_cfg).len(), 3);
    for kind in [
        NmsKind::SoftLinear,
        NmsKind::SoftGaussian { sigma: 0.5 },
        NmsKind::MatrixLinear,
        NmsKind::MatrixGaussian { sigma: 0.5 },
    ] {
        assert_eq!(
            cls_scores(&nms_detections(&preds, &NmsConfig { nms_kind: kind, ..inc_cfg.clone() })),
            want_pairs,
            "{kind:?}"
        );
    }

    let elc_inc = NmsConfig {
        conf: 0.25,
        score: ScoreRule::Elc,
        per_class_conf: Some(BTreeMap::from([(0, 0.05), (1, 0.50)])),
        conf_inclusive: true,
        ..Default::default()
    };
    let elc_out = nms_detections(
        &[
            det(0.0, 0.0, 20.0, 20.0, 0.06, 0),
            det(40.0, 0.0, 60.0, 20.0, 0.40, 0),
            det(80.0, 0.0, 100.0, 20.0, 0.40, 1),
            det(120.0, 0.0, 140.0, 20.0, 0.90, 1),
        ],
        &elc_inc,
    );
    assert!(elc_out.len() == 2 && elc_out.iter().all(|d| d.score >= elc_inc.conf_for_class(d.class)));

    let cons_inc =
        NmsConfig { conf: 0.30, score: ScoreRule::Consensus, conf_inclusive: true, ..Default::default() };
    let mut cons_dets = vec![det(0.0, 0.0, 20.0, 20.0, 0.80, 0)];
    cons_dets.extend(std::iter::repeat_n(det(60.0, 0.0, 80.0, 20.0, 0.80, 0), 4));
    let cons_out = nms_detections(&cons_dets, &cons_inc);
    assert!(cons_out.len() == 1 && cons_out[0].score >= 0.30 && cons_out[0].bbox.x1 == 60.0);

    let nan_cfg =
        NmsConfig { conf: f32::NAN, per_class_conf: Some(BTreeMap::from([(1, 0.20)])), ..Default::default() };
    assert_eq!((nan_cfg.min_conf(), nan_cfg.candidate_conf()), (0.20, 0.20));
}

#[test]
fn o2o_topk_ranks_raw_anchors_before_per_class_filtering_and_is_monotone() {
    let boxes = [Xyxy::new(0.0, 0.0, 20.0, 20.0), Xyxy::new(30.0, 0.0, 50.0, 20.0)];
    let cfg = NmsConfig {
        conf: 0.50,
        max_det: 1,
        per_class_conf: Some(BTreeMap::from([(0, 0.98), (1, 0.20)])),
        ..Default::default()
    };
    assert!(topk_detections(&boxes, &[0.95, 0.05, 0.05, 0.85], 2, &cfg).is_empty());
    let cands = [
        Candidate { anchor: 0, class: 0, score: 0.95, bbox: boxes[0] },
        Candidate { anchor: 1, class: 1, score: 0.85, bbox: boxes[1] },
    ];
    assert!(topk_candidates(&cands, &cfg).is_empty());

    let cfg_ml1 = NmsConfig {
        conf: 0.50,
        max_det: 1,
        multi_label: true,
        per_class_conf: Some(BTreeMap::from([(0, 0.90), (1, 0.20)])),
        ..Default::default()
    };
    let cfg_ml2 = NmsConfig { max_det: 2, ..cfg_ml1.clone() };
    let (s_hi, s_lo) = ([0.85, 0.25, 0.10, 0.70], [0.85, 0.15, 0.10, 0.70]);
    assert!(
        topk_detections(&boxes, &s_hi, 2, &cfg_ml1).is_empty()
            && topk_detections(&boxes, &s_lo, 2, &cfg_ml1).is_empty()
    );
    let (out_hi, out_lo) =
        (topk_detections(&boxes, &s_hi, 2, &cfg_ml2), topk_detections(&boxes, &s_lo, 2, &cfg_ml2));
    assert!(out_hi.len() == 1 && (out_hi[0].class, out_hi[0].score) == (1, 0.70) && out_hi == out_lo);

    let v2 = build_v2_model(808, 3, HeadMode::O2o, false);
    for (lv, vals) in v2.head.o2o_cls.as_ref().unwrap().iter().zip([
        [1.0, -2.0, -2.0],
        [-2.0, 0.0, -2.0],
        [-2.0, -2.0, -2.0],
    ]) {
        set_biases([lv.cls_branch.out.bias.clone()], &vals);
    }
    let tight_nms = NmsConfig {
        conf: 0.50,
        max_det: 1,
        per_class_conf: Some(BTreeMap::from([(0, 0.95), (1, 0.20)])),
        ..Default::default()
    };
    let dense = assert_dense_eq_lazy_v2(&v2, &rand_img_tensor(1, 64, 64, 809), &tight_nms, "tight o2o");
    assert!(dense[0].is_empty());
}

#[test]
fn bytetrack_sequence_preserves_independent_per_class_candidate_floors() {
    let model = build_v2_model(909, 3, HeadMode::O2m, false);
    let frames = [hash_pattern_image(64, 64, 1), hash_pattern_image(64, 64, 2)];
    let cfg = PredictConfig {
        imgsz: 64,
        conf: 0.40,
        iou: 0.65,
        max_det: 50,
        fusion: BoxFusion::Vote,
        ..Default::default()
    };
    let trk_cfg =
        TrackConfig { high_thresh: 0.45, low_thresh: 0.15, new_track_thresh: 0.45, ..Default::default() };
    let pred_base = Predictor::new_v2(model.fused_eval_clone().unwrap(), cfg.clone()).unwrap();
    let pred_c0_low =
        Predictor::new_v2(model, cfg).unwrap().with_per_class_conf(BTreeMap::from([(0, 0.05)])).unwrap();
    let non0 = |f: &folo_vision::SequenceFrame| {
        f.tracks.iter().filter(|t| t.class_id != 0).cloned().collect::<Vec<_>>()
    };
    let seq_base = pred_base.predict_sequence(&frames, &trk_cfg).unwrap();
    let seq_low = pred_c0_low.predict_sequence(&frames, &trk_cfg).unwrap();
    assert_eq!((seq_base.len(), seq_low.len()), (frames.len(), frames.len()));
    for (a, b) in seq_base.iter().zip(&seq_low) {
        assert_eq!(non0(a), non0(b));
    }
}
