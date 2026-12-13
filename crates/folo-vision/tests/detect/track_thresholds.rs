//! ByteTrack tracking (`Predictor::predict_sequence`), per-image error diagnosis (`Evaluator`), global &
//! per-class F1 confidence threshold calibration, and complete `folo2` inference parity.

use std::collections::BTreeMap;
use std::sync::Arc;

use crate::common::{
    assert_dense_eq_lazy_v2, calibrate_v2, det, det_bits, fused_v1, hash_pattern_image, lazy_dets_v1,
    rand_img_tensor, shapes_cfg, truth as gt,
};
use crate::{build_v2_biased, q8_v1_pred, set_biases};
use folo_core::rng::Rng;
use folo_core::{Device, no_grad};
use folo_data::synthetic::SyntheticDataset;
use folo_data::{Image, Split};
use folo_vision::boxes::Xyxy;
use folo_vision::fusion::{BoxFusion, ScoreRule};
use folo_vision::metrics::{EvalConfig, EvalReport, Evaluator, Truth};
use folo_vision::model::HeadMode;
use folo_vision::model::quant::Method;
use folo_vision::model::v2::DEFAULT_IOU_FUSION_ALPHA;
use folo_vision::nms::{
    Candidate, Detection, NmsConfig, NmsKind, nms_candidates, nms_detections, non_max_suppression,
    non_max_suppression_pairs, non_max_suppression_rows, topk_candidates, topk_detections,
};
use folo_vision::tile::{TileConfig, TileMergeMetric};
use folo_vision::track::{ByteTracker, TrackConfig};
use folo_vision::tta::{PredictOptions, TtaConfig};
use folo_vision::val::{ValConfig, check_config_detector, validate_detector, validate_v2};
use folo_vision::{
    Detector, FoloModel, ModelConfig, OperatingPoint, PredictConfig, Predictor, ThresholdCalibration,
};

fn sequence_frames(count: usize, w: u32, h: u32) -> Vec<Image> {
    (0..count)
        .map(|i| {
            let mut img = Image::new(w, h, [20, 28, 42]);
            let dx = (i as i64) * 2;
            img.fill_rect(10 + dx, 14, 34 + dx, 40, [235, 45, 45]);
            img.fill_rect(
                w as i64 - 40 - dx,
                h as i64 - 38,
                w as i64 - 12 - dx,
                h as i64 - 10,
                [45, 225, 85],
            );
            img
        })
        .collect()
}

fn pred_cfg(conf: f32, max_det: usize) -> PredictConfig {
    PredictConfig { imgsz: 64, conf, max_det, ..Default::default() }
}

fn cls_scores(dets: &[Detection]) -> Vec<(u32, f32)> {
    dets.iter().map(|d| (d.class, d.score)).collect()
}

#[test]
fn predict_sequence_matches_manual_tracking_across_f32_int8_o2o_and_per_class_floors() {
    let frames = sequence_frames(10, 96, 64); // > SEQUENCE_BATCH (8) to exercise chunked batching
    let pred = Predictor::new(fused_v1("n", 2, HeadMode::O2m, 61, true), pred_cfg(0.25, 20)).unwrap();
    let pred_low = Predictor::new(fused_v1("n", 2, HeadMode::O2m, 61, true), pred_cfg(0.0, 20)).unwrap();
    let track_cfg = TrackConfig {
        low_thresh: 0.0,
        high_thresh: 0.005,
        new_track_thresh: 0.005,
        match_iou: 0.2,
        second_match_iou: 0.3,
        ..Default::default()
    };

    let seq = pred.predict_sequence(&frames, &track_cfg).unwrap();
    assert_eq!((pred.config().conf, seq.len()), (0.25, frames.len()));
    let mut manual = ByteTracker::new(track_cfg.clone()).unwrap();
    let mut total_tracks = 0usize;
    for (idx, (sf, img)) in seq.iter().zip(&frames).enumerate() {
        assert_eq!((sf.frame_index, sf.width, sf.height), (idx, img.width, img.height));
        assert_eq!(sf.tracks, manual.update(&pred_low.predict(img).unwrap().detections), "frame {idx}");
        assert!(sf.tracks.windows(2).all(|w| w[0].track_id < w[1].track_id));
        total_tracks += sf.tracks.len();
    }
    assert!(total_tracks > 0);

    // Track ID persistence across repeated frames + mixed dimensions + int8 + o2o + ELC
    let stable = pred.predict_sequence(&vec![frames[0].clone(); 3], &track_cfg).unwrap();
    let id0 = stable[0].tracks[0].track_id;
    for (i, sf) in stable.iter().enumerate() {
        let tr = sf.tracks.iter().find(|t| t.track_id == id0).unwrap();
        assert_eq!((tr.age, tr.hits), ((i + 1) as u32, (i + 1) as u32));
    }
    let mixed = [(128, 64), (64, 128), (128, 64)].map(|(w, h)| sequence_frames(1, w, h).pop().unwrap());
    let mut mm = ByteTracker::new(track_cfg.clone()).unwrap();
    for (sf, img) in pred.predict_sequence(&mixed, &track_cfg).unwrap().iter().zip(&mixed) {
        assert_eq!(sf.tracks, mm.update(&pred_low.predict(img).unwrap().detections));
    }
    assert!(
        q8_v1_pred(61, 62, true, pred_cfg(0.25, 20))
            .predict_sequence(&frames[..3], &track_cfg)
            .unwrap()
            .iter()
            .any(|f| !f.tracks.is_empty())
    );
    let o2o_cfg =
        TrackConfig { low_thresh: 0.0, high_thresh: 0.0, new_track_thresh: 0.0, ..track_cfg.clone() };
    assert!(
        Predictor::new(fused_v1("n", 3, HeadMode::O2o, 71, true), pred_cfg(0.25, 15))
            .unwrap()
            .predict_sequence(&frames[..3], &o2o_cfg)
            .unwrap()
            .iter()
            .any(|f| !f.tracks.is_empty())
    );
    assert_eq!(
        Predictor::new(
            fused_v1("n", 2, HeadMode::O2m, 61, true),
            PredictConfig { score: ScoreRule::Elc, ..pred_cfg(0.25, 20) }
        )
        .unwrap()
        .predict_sequence(&frames[..2], &track_cfg)
        .unwrap()
        .len(),
        2
    );

    // Independent per-class candidate floors preserved in ByteTrack
    let v2 = build_v2_biased(909, 3, HeadMode::O2m, false);
    let v2_frames = [hash_pattern_image(64, 64, 1), hash_pattern_image(64, 64, 2)];
    let v2_cfg = PredictConfig {
        imgsz: 64,
        conf: 0.40,
        iou: 0.65,
        max_det: 50,
        fusion: BoxFusion::Vote,
        ..Default::default()
    };
    let v2_trk =
        TrackConfig { high_thresh: 0.45, low_thresh: 0.15, new_track_thresh: 0.45, ..Default::default() };
    let seq_base = Predictor::new_v2(v2.fused_eval_clone().unwrap(), v2_cfg.clone())
        .unwrap()
        .predict_sequence(&v2_frames, &v2_trk)
        .unwrap();
    let seq_low = Predictor::new_v2(v2, v2_cfg)
        .unwrap()
        .with_per_class_conf(BTreeMap::from([(0, 0.05)]))
        .unwrap()
        .predict_sequence(&v2_frames, &v2_trk)
        .unwrap();
    for (a, b) in seq_base.iter().zip(&seq_low) {
        let non0 = |f: &folo_vision::SequenceFrame| {
            f.tracks.iter().filter(|t| t.class_id != 0).cloned().collect::<Vec<_>>()
        };
        assert_eq!(non0(a), non0(b));
    }

    // Empty & error paths
    assert!(pred.predict_sequence(&[], &track_cfg).unwrap().is_empty());
    let bad = TrackConfig { low_thresh: 0.8, high_thresh: 0.5, ..Default::default() };
    assert!(pred.predict_sequence(&[], &bad).is_err() && pred.predict_sequence(&frames[..1], &bad).is_err());
    assert!(pred.predict_sequence(&[Image { width: 0, height: 64, data: Vec::new() }], &track_cfg).is_err());
    assert!(
        pred.predict_sequence(&[Image { width: 64, height: 64, data: vec![0; 10] }], &track_cfg).is_err()
    );
}

#[test]
fn evaluator_diagnostics_and_threshold_calibration_exact() {
    let mut ev_off = Evaluator::new(3);
    ev_off.add_image(&[det(0., 0., 50., 50., 0.9, 0)], &[gt(0., 0., 50., 50., 0)]);
    assert!(
        ev_off.image_diagnostics().is_empty()
            && serde_json::to_value(ev_off.compute()).unwrap().get("image_diagnostics").is_none()
    );

    let cases: [(&str, Vec<Detection>, Vec<Truth>); 4] = [
        ("img_0.jpg", vec![det(10., 10., 60., 60., 0.95, 0)], vec![gt(10., 10., 60., 60., 0)]),
        (
            "img_1.jpg",
            vec![det(35., 10., 85., 60., 0.85, 0), det(200., 200., 240., 240., 0.70, 1)],
            vec![gt(10., 10., 60., 60., 0)],
        ),
        (
            "img_2.jpg",
            vec![
                det(0., 0., 100., 100., 0.92, 0),
                det(1., 1., 99., 99., 0.81, 0),
                det(200., 0., 300., 100., 0.88, 2),
            ],
            vec![gt(0., 0., 100., 100., 0), gt(200., 0., 300., 100., 1)],
        ),
        (
            "img_3.jpg",
            vec![],
            vec![
                gt(0., 0., 40., 40., 0),
                gt(60., 0., 100., 40., 1),
                gt(120., 0., 160., 40., 2),
                gt(180., 0., 220., 40., 0),
            ],
        ),
    ];
    let cfg = EvalConfig::with_diagnostics();
    let (mut seq_ev, mut left, mut right) = (
        Evaluator::with_config(3, cfg.clone()),
        Evaluator::with_config(3, cfg.clone()),
        Evaluator::with_config(3, cfg),
    );
    for (i, (id, preds, truths)) in cases.iter().enumerate() {
        seq_ev.add_image_with_id(*id, preds, truths);
        if i < 2 {
            left.add_image_with_id(*id, preds, truths)
        } else {
            right.add_image_with_id(*id, preds, truths)
        }
    }
    left.merge(right);
    assert_eq!(
        (left.image_diagnostics(), left.worst_images(10)),
        (seq_ev.image_diagnostics(), seq_ev.worst_images(10))
    );
    let d = seq_ev.image_diagnostics();
    assert_eq!((d[0].tp, d[0].fp, d[0].fn_count), (1, 0, 0));
    assert_eq!((d[1].tp, d[1].localization_errors, d[1].background_fp, d[1].fn_count), (0, 1, 1, 1));
    assert_eq!((d[2].tp, d[2].duplicate_errors, d[2].class_confusions, d[2].fn_count), (1, 1, 1, 1));
    assert_eq!((d[3].tp, d[3].fp, d[3].fn_count), (0, 0, 4));
    let rep = seq_ev.compute();
    let worst: Vec<_> = rep.worst_images(10).iter().map(|x| x.image_id.as_deref().unwrap()).collect();
    assert_eq!(worst, vec!["img_3.jpg", "img_1.jpg", "img_2.jpg"]);
    let back: EvalReport = serde_json::from_str(&serde_json::to_string(&rep).unwrap()).unwrap();
    assert_eq!(back.image_diagnostics, rep.image_diagnostics);

    // COCO area filter + NaN config merge
    let mut coco_ev =
        Evaluator::with_config(1, EvalConfig { record_diagnostics: true, ..EvalConfig::coco() });
    coco_ev.add_image(
        &[det(0., 0., 10., 10., 0.9, 0), det(0., 0., 90_000., 100_000., 0.85, 0)],
        &[gt(0., 0., 10., 10., 0), gt(0., 0., 120_000., 100_000., 0)],
    );
    let cd = &coco_ev.compute().image_diagnostics[0];
    assert_eq!((cd.num_truths, cd.num_preds, cd.tp, cd.fp, cd.fn_count), (1, 1, 1, 0, 0));
    let nan_cfg = EvalConfig {
        record_diagnostics: true,
        diag_conf: f32::NAN,
        diag_tp_iou: f32::NAN,
        diag_bg_iou: f32::NAN,
        ..Default::default()
    };
    let (mut na, mut nb) = (Evaluator::with_config(1, nan_cfg.clone()), Evaluator::with_config(1, nan_cfg));
    na.add_image(&[det(0., 0., 10., 10., 0.9, 0)], &[gt(0., 0., 10., 10., 0)]);
    nb.add_image(&[], &[gt(0., 0., 10., 10., 0)]);
    na.merge(nb);
    assert_eq!(na.image_diagnostics()[1].image_index, 1);

    // Global & per-class F1 threshold calibration
    let img0_t = [gt(10., 10., 40., 40., 0), gt(50., 10., 80., 40., 1), gt(90., 10., 120., 40., 2)];
    let img0_p = [
        det(10., 10., 40., 40., 0.30, 0),
        det(200., 200., 220., 220., 0.15, 0),
        det(50., 10., 80., 40., 0.90, 1),
        det(230., 200., 250., 220., 0.65, 1),
        det(260., 200., 280., 220., 0.55, 1),
        det(290., 200., 310., 220., 0.60, 2),
    ];
    let (img1_t, img1_p) = (
        [gt(10., 50., 40., 80., 0), gt(50., 50., 80., 80., 1)],
        [
            det(10., 50., 40., 80., 0.25, 0),
            det(50., 50., 80., 80., 0.75, 1),
            det(200., 240., 220., 260., 0.45, 1),
        ],
    );
    let (mut ev, mut ea, mut eb) = (Evaluator::new(4), Evaluator::new(4), Evaluator::new(4));
    ev.add_image(&img0_p, &img0_t);
    ev.add_image(&img1_p, &img1_t);
    ea.add_image(&img0_p, &img0_t);
    eb.add_image(&img1_p, &img1_t);
    ea.merge(eb);
    let report = ev.compute();
    assert_eq!(ea.compute().thresholds, report.thresholds);
    let cal = report.calibrated_thresholds();
    assert!(cal.validate().is_ok() && cal.global.best_conf == report.best_conf && cal.per_class.len() == 3);
    for (i, (cls, conf, f1, truths, preds)) in
        [(0u32, 0.25f32, 1.0f32, 2u64, 3u64), (1, 0.75, 1.0, 2, 5), (2, 1.0, 0.0, 1, 1)]
            .into_iter()
            .enumerate()
    {
        let c = &cal.per_class[i];
        assert!(
            (c.class, c.truths, c.preds) == (cls, truths, preds)
                && (c.best_conf - conf).abs() < 1e-6
                && (c.best_f1 - f1).abs() < 1e-6
        );
    }
    assert!(
        (cal.macro_f1 - (2.0 / 3.0)).abs() < 1e-6
            && (cal.threshold_for(0) - 0.25).abs() < 1e-6
            && cal.threshold_for(3) == cal.global.best_conf
            && cal.per_class_map().len() == 3
    );
    assert!(Evaluator::new(4).compute().thresholds.global == OperatingPoint::default());
    let mut val: serde_json::Value = serde_json::to_value(&report).unwrap();
    val.as_object_mut().unwrap().remove("thresholds");
    assert_eq!(
        serde_json::from_value::<EvalReport>(val).unwrap().thresholds,
        ThresholdCalibration::default()
    );
}

#[test]
#[should_panic(expected = "config mismatch")]
fn evaluator_merge_panics_on_mismatched_diagnostics_config() {
    let mut a = Evaluator::with_config(1, EvalConfig::with_diagnostics());
    a.merge(Evaluator::new(1));
}

#[test]
fn per_class_conf_nms_topk_inclusive_handoff_and_lazy_parity() {
    let boxes = [0., 30., 60., 90., 120.].map(|x| Xyxy::new(x, 0., x + 20., 20.));
    let scores = [0.65, 0.25, 0.05, 0.75, 0.05, 0.05, 0.05, 0.22, 0.05, 0.05, 0.05, 0.40, 0.05, 0.05, 0.50];
    let rows: Vec<f32> = boxes
        .iter()
        .enumerate()
        .flat_map(|(i, b)| b.to_array().into_iter().chain(scores[i * 3..(i + 1) * 3].iter().copied()))
        .collect();
    let cfg = NmsConfig {
        conf: 0.45,
        per_class_conf: Some(BTreeMap::from([(0, 0.70), (1, 0.20)])),
        ..Default::default()
    };
    let out = non_max_suppression(&boxes, &scores, 3, &cfg);
    assert_eq!(
        (&non_max_suppression_rows(&rows, 3, &cfg), cls_scores(&out)),
        (&out, vec![(0, 0.75), (2, 0.50), (1, 0.22)])
    );
    let cands: Vec<_> = [(0, 0, 0.65), (1, 0, 0.75), (2, 1, 0.22), (3, 2, 0.40), (4, 2, 0.50)]
        .map(|(a, class, score)| Candidate { anchor: a as u32, class, score, bbox: boxes[a] })
        .to_vec();
    let raw_dets: Vec<_> =
        cands.iter().map(|c| Detection { bbox: c.bbox, score: c.score, class: c.class }).collect();
    assert_eq!(
        (
            nms_candidates(&cands, &cfg),
            nms_detections(&raw_dets, &cfg),
            topk_detections(&boxes, &scores, 3, &cfg),
            topk_candidates(&cands, &cfg)
        ),
        (out.clone(), out.clone(), out.clone(), out)
    );

    let cfg_ml = NmsConfig { multi_label: true, ..cfg.clone() };
    let cand_conf = cfg_ml.candidate_conf();
    let out_ml = non_max_suppression(&boxes, &scores, 3, &cfg_ml);
    let pairs: Vec<_> = (0..boxes.len())
        .flat_map(|a| {
            (0..3).filter_map(move |c| {
                (scores[a * 3 + c] > cand_conf).then_some((a as u32, c as u32, scores[a * 3 + c]))
            })
        })
        .collect();
    assert_eq!(
        (non_max_suppression_pairs(pairs, |a| boxes[a as usize], &cfg_ml), cls_scores(&out_ml)),
        (out_ml.clone(), vec![(0, 0.75), (2, 0.50), (1, 0.25), (1, 0.22)])
    );
    assert_eq!(
        cls_scores(&topk_detections(&boxes, &scores, 3, &cfg_ml)),
        vec![(0, 0.75), (2, 0.50), (1, 0.25)]
    );

    // Soft/Matrix NMS + ELC + inclusive calibrated handoff
    let soft_map = BTreeMap::from([(0, 0.50), (1, 0.10)]);
    let (b0, b1, b2) =
        (Xyxy::new(0., 0., 10., 10.), Xyxy::new(1., 0., 11., 10.), Xyxy::new(0., 1., 10., 11.));
    let soft_dets = [
        Detection { bbox: b0, score: 0.90, class: 0 },
        Detection { bbox: b1, score: 0.80, class: 0 },
        Detection { bbox: b0, score: 0.90, class: 1 },
        Detection { bbox: b1, score: 0.80, class: 1 },
    ];
    let ag_dets = [
        Detection { bbox: b0, score: 0.95, class: 0 },
        Detection { bbox: b1, score: 0.85, class: 0 },
        Detection { bbox: b2, score: 0.80, class: 1 },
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
        let ag_kept = nms_detections(&ag_dets, &NmsConfig { agnostic: true, ..scfg });
        assert!(ag_kept.iter().any(|d| d.class == 1) && ag_kept.iter().filter(|d| d.class == 0).count() == 1);
    }

    // Calibrated inclusive boundaries (0.0 / 0.25 / 1.0) + ELC/Consensus final filtering + NaN min_conf
    let mut ev = Evaluator::new(3);
    let c_preds = [
        det(10., 10., 30., 30., 0.0, 0),
        det(50., 10., 70., 30., 0.25, 1),
        det(150., 10., 170., 30., 0.15, 1),
        det(90., 10., 110., 30., 1.0, 2),
        det(190., 10., 210., 30., 0.80, 2),
    ];
    ev.add_image(
        &c_preds,
        &[gt(10., 10., 30., 30., 0), gt(50., 10., 70., 30., 1), gt(90., 10., 110., 30., 2)],
    );
    let cal = ev.compute().thresholds;
    let pred = Predictor::new_v2(build_v2_biased(707, 3, HeadMode::O2m, false), pred_cfg(0.25, 300))
        .unwrap()
        .with_calibrated_thresholds(&cal)
        .unwrap();
    assert!(pred.conf_inclusive());
    let batch = pred.prepare(&[hash_pattern_image(64, 64, 1)], true).unwrap();
    let (c_boxes, mut c_scores) =
        (c_preds.iter().map(|d| d.bbox).collect::<Vec<_>>(), vec![-1.0f32; c_preds.len() * 3]);
    for (i, d) in c_preds.iter().enumerate() {
        c_scores[i * 3 + d.class as usize] = d.score;
    }
    let want_inc = vec![(2, 1.0), (1, 0.25), (0, 0.0)];
    assert_eq!(cls_scores(&pred.finish(&batch, vec![(c_boxes.clone(), c_scores.clone())], 3)[0]), want_inc);
    let inc_cfg = NmsConfig {
        conf: cal.global.best_conf,
        per_class_conf: Some(cal.per_class_map()),
        conf_inclusive: true,
        ..Default::default()
    };
    assert_eq!(topk_detections(&c_boxes, &c_scores, 3, &inc_cfg).len(), 3);
    let elc_inc = NmsConfig {
        conf: 0.25,
        score: ScoreRule::Elc,
        per_class_conf: Some(BTreeMap::from([(0, 0.05), (1, 0.50)])),
        conf_inclusive: true,
        ..Default::default()
    };
    assert_eq!((elc_inc.candidate_conf_for_class(0), elc_inc.candidate_conf_for_class(1)), (0.05, 0.10));
    let elc_out = nms_detections(
        &[
            det(0., 0., 20., 20., 0.06, 0),
            det(40., 0., 60., 20., 0.40, 0),
            det(80., 0., 100., 20., 0.40, 1),
            det(120., 0., 140., 20., 0.90, 1),
        ],
        &elc_inc,
    );
    assert!(elc_out.len() == 2 && elc_out.iter().all(|d| d.score >= elc_inc.conf_for_class(d.class)));
    let nan_cfg =
        NmsConfig { conf: f32::NAN, per_class_conf: Some(BTreeMap::from([(1, 0.20)])), ..Default::default() };
    assert_eq!((nan_cfg.min_conf(), nan_cfg.candidate_conf()), (0.20, 0.20));

    // O2O top-k ranks raw anchors before per-class filtering
    let b2 = [Xyxy::new(0., 0., 20., 20.), Xyxy::new(30., 0., 50., 20.)];
    let o2o_cfg = NmsConfig {
        conf: 0.50,
        max_det: 1,
        per_class_conf: Some(BTreeMap::from([(0, 0.98), (1, 0.20)])),
        ..Default::default()
    };
    assert!(topk_detections(&b2, &[0.95, 0.05, 0.05, 0.85], 2, &o2o_cfg).is_empty());
    let o2o_ml2 = NmsConfig {
        max_det: 2,
        multi_label: true,
        per_class_conf: Some(BTreeMap::from([(0, 0.90), (1, 0.20)])),
        ..o2o_cfg
    };
    assert_eq!(cls_scores(&topk_detections(&b2, &[0.85, 0.25, 0.10, 0.70], 2, &o2o_ml2)), vec![(1, 0.70)]);

    // Dense vs candidate-first bit-exact parity for v1 & v2 (O2M + O2O)
    let nms = NmsConfig {
        conf: 0.40,
        iou: 0.65,
        max_det: 20,
        per_class_conf: Some(BTreeMap::from([(0, 0.55), (1, 0.25)])),
        ..Default::default()
    };
    let x = rand_img_tensor(2, 64, 64, 99);
    for mode in [HeadMode::O2m, HeadMode::O2o] {
        let mut mcfg = ModelConfig::new("n", 3).unwrap();
        mcfg.head = mode.as_str().into();
        let mut m = FoloModel::with_rng(mcfg, &mut Rng::seed(101)).unwrap();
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
        assert!(
            dense.iter().zip(&lazy).all(|(d, l)| det_bits(d) == det_bits(l))
                && dense.iter().any(|v| !v.is_empty())
        );
        let v2 = build_v2_biased(202, 3, mode, false);
        assert!(
            assert_dense_eq_lazy_v2(&v2, &x, &nms, &format!("v2 {mode:?}")).iter().any(|v| !v.is_empty())
        );
    }
}

#[test]
fn val_calibration_and_folo2_complete_inference_parity() {
    let ds = Arc::new(
        SyntheticDataset::new(shapes_cfg(2, 2, 64, 11, &["circle", "square", "triangle"]), Split::Val)
            .unwrap(),
    );
    let model = build_v2_biased(303, 3, HeadMode::O2m, true);
    let val_cfg = ValConfig { workers: 1, ..ValConfig::new(64, 2) };
    let res = validate_v2(&model, ds.clone(), &val_cfg).unwrap();
    let det_res =
        validate_detector(&Detector::from(model.fused_eval_clone().unwrap()), ds, &val_cfg).unwrap();
    assert_eq!(
        (res.thresholds(), res.per_class_conf()),
        (det_res.thresholds(), res.thresholds().per_class_map())
    );
    let detector = Detector::from(model.fused_eval_clone().unwrap());
    for bad in [f32::NAN, -0.05, 1.05, f32::INFINITY] {
        let mut bv = val_cfg.clone();
        bv.nms.per_class_conf = Some(BTreeMap::from([(0, bad)]));
        assert!(check_config_detector(&detector, 3, &bv).is_err());
        assert!(
            Predictor::new_v2(model.fused_eval_clone().unwrap(), pred_cfg(0.25, 300))
                .unwrap()
                .with_per_class_conf(BTreeMap::from([(0, bad)]))
                .is_err()
        );
    }
    let mut predictor = Predictor::new_v2(model, pred_cfg(0.30, 300))
        .unwrap()
        .with_calibrated_thresholds(res.thresholds())
        .unwrap();
    assert_eq!(predictor.per_class_conf(), Some(&res.per_class_conf()));
    predictor.apply_calibrated_thresholds(&ThresholdCalibration::default()).unwrap();
    assert!(predictor.per_class_conf().is_none());

    // Complete folo2 inference parity across f32/int8/o2m/o2o/iou_head + SAHI + TTA + ByteTrack
    let (img_s, img_l) = (hash_pattern_image(64, 64, 1), hash_pattern_image(96, 80, 2));
    let seq_frames = [1, 2, 3].map(|p| hash_pattern_image(64, 64, p));
    let per_class = BTreeMap::from([(0, 0.72), (1, 0.20), (2, 0.35)]);
    let tiled = TileConfig {
        tile_width: 64,
        tile_height: 64,
        overlap_x: 0.25,
        overlap_y: 0.25,
        tile_batch: 4,
        full_image: true,
        merge_metric: TileMergeMetric::Ios,
        max_det: 50,
        ..Default::default()
    };
    let tta = TtaConfig { scales: vec![0.5, 1.0], hflip: true, ..Default::default() };
    let trk =
        TrackConfig { high_thresh: 0.45, low_thresh: 0.15, new_track_thresh: 0.45, ..Default::default() };

    for (label, head_mode, iou_head, use_int8) in [
        ("f32_o2m", HeadMode::O2m, false, false),
        ("f32_o2o", HeadMode::O2o, false, false),
        ("f32_o2m_iou", HeadMode::O2m, true, false),
        ("int8_o2m", HeadMode::O2m, false, true),
        ("int8_o2o", HeadMode::O2o, false, true),
    ] {
        let mut m = build_v2_biased(505, 3, head_mode, iou_head);
        if use_int8 {
            m.set_int8(Some(calibrate_v2(&m, &rand_img_tensor(1, 64, 64, 606), Method::MinMax))).unwrap();
        }
        let cfg =
            PredictConfig { imgsz: 64, conf: 0.40, iou: 0.65, max_det: 50, rect: true, ..Default::default() };
        let pred = Predictor::new_v2(m.fused_eval_clone().unwrap(), cfg.clone())
            .unwrap()
            .with_per_class_conf(per_class.clone())
            .unwrap();
        assert_eq!((pred.device(), pred.detector().int8().is_some()), (Device::Cpu, use_int8), "{label}");
        let single = pred.predict(&img_s).unwrap();
        assert!(
            single.detections.iter().all(|d| d.score > per_class.get(&d.class).copied().unwrap_or(cfg.conf)),
            "{label}"
        );
        assert_eq!(
            pred.predict_batch(&[img_s.clone(), img_s.clone()]).unwrap()[1].detections,
            single.detections
        );
        if !use_int8 {
            let batch = pred.prepare(std::slice::from_ref(&img_s), true).unwrap();
            let decoded =
                pred.forward_detector(&batch).unwrap().decode_images(DEFAULT_IOU_FUSION_ALPHA).unwrap();
            assert_eq!(pred.finish(&batch, decoded, 3)[0], single.detections, "{label}");
        }
        let t_dets = pred.predict_tiled(&img_l, &tiled).unwrap().detections;
        assert_eq!(
            pred.predict_with_options(&img_l, &PredictOptions::with_tile(tiled.clone())).unwrap().detections,
            t_dets
        );
        let a_dets = pred.predict_tta(&img_s, &tta).unwrap().detections;
        assert_eq!(
            pred.predict_with_options(&img_s, &PredictOptions::with_tta(tta.clone())).unwrap().detections,
            a_dets
        );
        // ByteTrack floor clamp: high per-class conf doesn't suppress ByteTrack low_thresh tracks
        let seq_hi = Predictor::new_v2(m.fused_eval_clone().unwrap(), cfg.clone())
            .unwrap()
            .with_per_class_conf(BTreeMap::from([(0, 0.99), (1, 0.99), (2, 0.99)]))
            .unwrap()
            .predict_sequence(&seq_frames, &trk)
            .unwrap();
        let seq_plain = Predictor::new_v2(m, cfg).unwrap().predict_sequence(&seq_frames, &trk).unwrap();
        assert!(seq_hi.iter().zip(&seq_plain).all(|(a, b)| a.tracks == b.tracks), "{label}");
    }
}
