//! ByteTrack tracking (`predict_sequence`), per-image error diagnosis (`Evaluator`), global &
//! per-class F1 confidence threshold calibration, and `folo2` inference parity.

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
use folo_vision::metrics::{EvalConfig, Evaluator, Truth};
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
use folo_vision::{Detector, FoloModel, ModelConfig, PredictConfig, Predictor, ThresholdCalibration};

fn seq_frames(n: usize, w: u32, h: u32) -> Vec<Image> {
    (0..n)
        .map(|i| {
            let (mut img, dx, wi, hi) = (Image::new(w, h, [20, 28, 42]), i as i64 * 2, w as i64, h as i64);
            img.fill_rect(10 + dx, 14, 34 + dx, 40, [235, 45, 45]);
            img.fill_rect(wi - 40 - dx, hi - 38, wi - 12 - dx, hi - 10, [45, 225, 85]);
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
fn predict_sequence_matches_manual_tracking_and_preserves_per_class_floors() {
    let frames = seq_frames(6, 96, 64);
    let pred = Predictor::new(fused_v1("n", 2, HeadMode::O2m, 61, true), pred_cfg(0.25, 20)).unwrap();
    let pred_low = Predictor::new(fused_v1("n", 2, HeadMode::O2m, 61, true), pred_cfg(0.0, 20)).unwrap();
    let tc = TrackConfig {
        low_thresh: 0.0,
        high_thresh: 0.005,
        new_track_thresh: 0.005,
        match_iou: 0.2,
        second_match_iou: 0.3,
        ..Default::default()
    };

    let seq = pred.predict_sequence(&frames, &tc).unwrap();
    assert_eq!((pred.config().conf, seq.len()), (0.25, 6));
    let mut manual = ByteTracker::new(tc.clone()).unwrap();
    let mut total = 0;
    for (i, (sf, im)) in seq.iter().zip(&frames).enumerate() {
        assert_eq!((sf.frame_index, sf.width, sf.height), (i, im.width, im.height));
        assert_eq!(sf.tracks, manual.update(&pred_low.predict(im).unwrap().detections));
        assert!(sf.tracks.windows(2).all(|w| w[0].track_id < w[1].track_id));
        total += sf.tracks.len();
    }
    assert!(total > 0);

    // Int8 + O2O + independent per-class candidate floor + error contracts
    assert!(
        q8_v1_pred(61, 62, true, pred_cfg(0.25, 20))
            .predict_sequence(&frames[..2], &tc)
            .unwrap()
            .iter()
            .any(|f| !f.tracks.is_empty())
    );
    let o2o_tc = TrackConfig { low_thresh: 0.0, high_thresh: 0.0, new_track_thresh: 0.0, ..tc.clone() };
    assert!(
        Predictor::new(fused_v1("n", 3, HeadMode::O2o, 71, true), pred_cfg(0.25, 15))
            .unwrap()
            .predict_sequence(&frames[..2], &o2o_tc)
            .unwrap()
            .iter()
            .any(|f| !f.tracks.is_empty())
    );

    let v2 = build_v2_biased(909, 3, HeadMode::O2m, false);
    let v2_fr = [hash_pattern_image(64, 64, 1), hash_pattern_image(64, 64, 2)];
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
    let p_base = Predictor::new_v2(v2.fused_eval_clone().unwrap(), v2_cfg.clone()).unwrap();
    let p_low =
        Predictor::new_v2(v2, v2_cfg).unwrap().with_per_class_conf(BTreeMap::from([(0, 0.05)])).unwrap();
    let non0 = |f: &folo_vision::SequenceFrame| {
        f.tracks.iter().filter(|t| t.class_id != 0).cloned().collect::<Vec<_>>()
    };
    assert!(
        p_base
            .predict_sequence(&v2_fr, &v2_trk)
            .unwrap()
            .iter()
            .zip(p_low.predict_sequence(&v2_fr, &v2_trk).unwrap())
            .all(|(a, b)| non0(a) == non0(&b))
    );

    assert!(pred.predict_sequence(&[], &tc).unwrap().is_empty());
    assert!(
        pred.predict_sequence(
            &frames[..1],
            &TrackConfig { low_thresh: 0.8, high_thresh: 0.5, ..Default::default() }
        )
        .is_err()
    );
    assert!(pred.predict_sequence(&[Image { width: 0, height: 64, data: vec![] }], &tc).is_err());
}

#[test]
fn evaluator_diagnostics_and_threshold_calibration_exact() {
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
    let [mut seq, mut left, mut right] =
        std::array::from_fn(|_| Evaluator::with_config(3, EvalConfig::with_diagnostics()));
    for (i, (id, ps, ts)) in cases.iter().enumerate() {
        seq.add_image_with_id(*id, ps, ts);
        (if i < 2 { &mut left } else { &mut right }).add_image_with_id(*id, ps, ts);
    }
    left.merge(right);
    assert_eq!(
        (left.image_diagnostics(), left.worst_images(10)),
        (seq.image_diagnostics(), seq.worst_images(10))
    );
    let d = seq.image_diagnostics();
    assert_eq!((d[0].tp, d[0].fp, d[0].fn_count), (1, 0, 0));
    assert_eq!((d[1].tp, d[1].localization_errors, d[1].background_fp, d[1].fn_count), (0, 1, 1, 1));
    assert_eq!((d[2].tp, d[2].duplicate_errors, d[2].class_confusions, d[2].fn_count), (1, 1, 1, 1));
    assert_eq!(d[3].fn_count, 4);
    assert_eq!(
        seq.compute().worst_images(10).iter().map(|x| x.image_id.as_deref().unwrap()).collect::<Vec<_>>(),
        ["img_3.jpg", "img_1.jpg", "img_2.jpg"]
    );

    // COCO area filter + NaN config merge
    let mut cev = Evaluator::with_config(1, EvalConfig { record_diagnostics: true, ..EvalConfig::coco() });
    cev.add_image(
        &[det(0., 0., 10., 10., 0.9, 0), det(0., 0., 90_000., 100_000., 0.85, 0)],
        &[gt(0., 0., 10., 10., 0), gt(0., 0., 120_000., 100_000., 0)],
    );
    let cd = &cev.compute().image_diagnostics[0];
    assert_eq!((cd.num_truths, cd.num_preds, cd.tp, cd.fp, cd.fn_count), (1, 1, 1, 0, 0));
    let ncfg = EvalConfig {
        record_diagnostics: true,
        diag_conf: f32::NAN,
        diag_tp_iou: f32::NAN,
        diag_bg_iou: f32::NAN,
        ..Default::default()
    };
    let (mut na, mut nb) = (Evaluator::with_config(1, ncfg.clone()), Evaluator::with_config(1, ncfg));
    na.add_image(&[det(0., 0., 10., 10., 0.9, 0)], &[gt(0., 0., 10., 10., 0)]);
    nb.add_image(&[], &[gt(0., 0., 10., 10., 0)]);
    na.merge(nb);
    assert_eq!(na.image_diagnostics()[1].image_index, 1);

    // Global & per-class F1 threshold calibration
    let t0 = [gt(10., 10., 40., 40., 0), gt(50., 10., 80., 40., 1), gt(90., 10., 120., 40., 2)];
    let p0 = [
        det(10., 10., 40., 40., 0.30, 0),
        det(200., 200., 220., 220., 0.15, 0),
        det(50., 10., 80., 40., 0.90, 1),
        det(230., 200., 250., 220., 0.65, 1),
        det(260., 200., 280., 220., 0.55, 1),
        det(290., 200., 310., 220., 0.60, 2),
    ];
    let t1 = [gt(10., 50., 40., 80., 0), gt(50., 50., 80., 80., 1)];
    let p1 = [
        det(10., 50., 40., 80., 0.25, 0),
        det(50., 50., 80., 80., 0.75, 1),
        det(200., 240., 220., 260., 0.45, 1),
    ];
    let [mut ev, mut ea, mut eb] = std::array::from_fn(|_| Evaluator::new(4));
    ev.add_image(&p0, &t0);
    ev.add_image(&p1, &t1);
    ea.add_image(&p0, &t0);
    eb.add_image(&p1, &t1);
    ea.merge(eb);
    let report = ev.compute();
    let cal = report.calibrated_thresholds();
    assert!(
        ea.compute().thresholds == report.thresholds
            && cal.validate().is_ok()
            && cal.global.best_conf == report.best_conf
    );
    for (c, (cls, conf, f1, ts, ps)) in
        cal.per_class.iter().zip([(0, 0.25, 1.0, 2, 3), (1, 0.75, 1.0, 2, 5), (2, 1.0, 0.0, 1, 1)])
    {
        assert!(
            (c.class, c.truths, c.preds) == (cls, ts, ps)
                && (c.best_conf - conf).abs() < 1e-6
                && (c.best_f1 - f1).abs() < 1e-6
        );
    }
    assert!(
        (cal.macro_f1 - 2.0 / 3.0).abs() < 1e-6
            && (cal.threshold_for(0) - 0.25).abs() < 1e-6
            && cal.threshold_for(3) == cal.global.best_conf
    );
}

#[test]
#[should_panic(expected = "config mismatch")]
fn evaluator_merge_panics_on_mismatched_diagnostics_config() {
    let mut a = Evaluator::with_config(1, EvalConfig::with_diagnostics());
    a.merge(Evaluator::new(1));
}

#[test]
fn per_class_conf_nms_topk_lazy_and_folo2_inference_parity() {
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
    let raw_d: Vec<_> =
        cands.iter().map(|c| Detection { bbox: c.bbox, score: c.score, class: c.class }).collect();
    assert_eq!(
        (
            nms_candidates(&cands, &cfg),
            nms_detections(&raw_d, &cfg),
            topk_detections(&boxes, &scores, 3, &cfg),
            topk_candidates(&cands, &cfg)
        ),
        (out.clone(), out.clone(), out.clone(), out)
    );

    let cfg_ml = NmsConfig { multi_label: true, ..cfg.clone() };
    let conf_ml = cfg_ml.candidate_conf();
    let out_ml = non_max_suppression(&boxes, &scores, 3, &cfg_ml);
    let pairs: Vec<_> = (0..boxes.len())
        .flat_map(|a| {
            (0..3).filter_map(move |c| {
                (scores[a * 3 + c] > conf_ml).then_some((a as u32, c as u32, scores[a * 3 + c]))
            })
        })
        .collect();
    assert_eq!(
        (non_max_suppression_pairs(pairs, |a| boxes[a as usize], &cfg_ml), cls_scores(&out_ml)),
        (out_ml.clone(), vec![(0, 0.75), (2, 0.50), (1, 0.25), (1, 0.22)])
    );

    // Soft/Matrix NMS + inclusive calibration handoff + ELC candidate floor + O2O class threshold
    let (b0, b1) = (Xyxy::new(0., 0., 10., 10.), Xyxy::new(1., 0., 11., 10.));
    let soft_d = [
        Detection { bbox: b0, score: 0.90, class: 0 },
        Detection { bbox: b1, score: 0.80, class: 0 },
        Detection { bbox: b0, score: 0.90, class: 1 },
        Detection { bbox: b1, score: 0.80, class: 1 },
    ];
    for kind in [
        NmsKind::SoftLinear,
        NmsKind::SoftGaussian { sigma: 0.5 },
        NmsKind::MatrixLinear,
        NmsKind::MatrixGaussian { sigma: 0.5 },
    ] {
        let sc = NmsConfig {
            conf: 0.25,
            iou: 0.5,
            nms_kind: kind,
            per_class_conf: Some(BTreeMap::from([(0, 0.50), (1, 0.10)])),
            ..Default::default()
        };
        let k = nms_detections(&soft_d, &sc);
        assert_eq!(
            (k.iter().filter(|d| d.class == 0).count(), k.iter().filter(|d| d.class == 1).count()),
            (1, 2)
        );
    }
    let elc_inc = NmsConfig {
        conf: 0.25,
        score: ScoreRule::Elc,
        per_class_conf: Some(BTreeMap::from([(0, 0.05), (1, 0.50)])),
        conf_inclusive: true,
        ..Default::default()
    };
    assert_eq!((elc_inc.candidate_conf_for_class(0), elc_inc.candidate_conf_for_class(1)), (0.05, 0.10));
    assert_eq!(
        NmsConfig { conf: f32::NAN, per_class_conf: Some(BTreeMap::from([(1, 0.20)])), ..Default::default() }
            .candidate_conf(),
        0.20
    );
    let b2 = [Xyxy::new(0., 0., 20., 20.), Xyxy::new(30., 0., 50., 20.)];
    assert!(
        topk_detections(
            &b2,
            &[0.95, 0.05, 0.05, 0.85],
            2,
            &NmsConfig {
                conf: 0.50,
                max_det: 1,
                per_class_conf: Some(BTreeMap::from([(0, 0.98), (1, 0.20)])),
                ..Default::default()
            }
        )
        .is_empty()
    );

    // Dense vs candidate-first bit-exact parity for v1 & v2 (O2M + O2O)
    let nms = NmsConfig {
        conf: 0.40,
        iou: 0.65,
        max_det: 20,
        per_class_conf: Some(BTreeMap::from([(0, 0.55), (1, 0.25)])),
        ..Default::default()
    };
    let (x, per_lv) =
        (rand_img_tensor(2, 64, 64, 99), [[-0.2, -1.5, -1.5], [-1.5, -0.2, -1.5], [0.6, -1.5, 0.5]]);
    for mode in [HeadMode::O2m, HeadMode::O2o] {
        let mut mc = ModelConfig::new("n", 3).unwrap();
        mc.head = mode.as_str().into();
        let mut m = FoloModel::with_rng(mc, &mut Rng::seed(101)).unwrap();
        m.fuse().unwrap();
        for br in std::iter::once(m.head.levels.as_slice()).chain(m.head.o2o.as_deref()) {
            for (lv, vals) in br.iter().zip(&per_lv) {
                set_biases([lv.cls_branch.out.bias.clone()], vals);
            }
        }
        let _g = no_grad();
        let (dense, lazy) = (m.forward(&x).unwrap().detections(&nms).unwrap(), lazy_dets_v1(&m, &x, &nms));
        assert!(
            dense.iter().zip(&lazy).all(|(d, l)| det_bits(d) == det_bits(l))
                && dense.iter().any(|v| !v.is_empty())
        );
        assert!(
            assert_dense_eq_lazy_v2(&build_v2_biased(202, 3, mode, false), &x, &nms, &format!("v2 {mode:?}"))
                .iter()
                .any(|v| !v.is_empty())
        );
    }

    // Val calibration + folo2 inference parity across f32/int8/o2m/o2o/iou_head
    let ds = Arc::new(
        SyntheticDataset::new(shapes_cfg(2, 2, 64, 11, &["circle", "square", "triangle"]), Split::Val)
            .unwrap(),
    );
    let model = build_v2_biased(303, 3, HeadMode::O2m, true);
    let val_cfg = ValConfig { workers: 1, ..ValConfig::new(64, 2) };
    let res = validate_v2(&model, ds.clone(), &val_cfg).unwrap();
    let detector = Detector::from(model.fused_eval_clone().unwrap());
    assert_eq!(res.thresholds(), validate_detector(&detector, ds, &val_cfg).unwrap().thresholds());
    for bad in [f32::NAN, -0.05, 1.05] {
        let mut bv = val_cfg.clone();
        bv.nms.per_class_conf = Some(BTreeMap::from([(0, bad)]));
        assert!(check_config_detector(&detector, 3, &bv).is_err());
    }
    let mut pr = Predictor::new_v2(model, pred_cfg(0.30, 300))
        .unwrap()
        .with_calibrated_thresholds(res.thresholds())
        .unwrap();
    assert_eq!(pr.per_class_conf(), Some(&res.per_class_conf()));
    pr.apply_calibrated_thresholds(&ThresholdCalibration::default()).unwrap();
    assert!(pr.per_class_conf().is_none());

    let (img_s, img_l) = (hash_pattern_image(64, 64, 1), hash_pattern_image(96, 80, 2));
    let pcc = BTreeMap::from([(0, 0.72), (1, 0.20), (2, 0.35)]);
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
    for (lbl, hm, iou_h, q8) in [
        ("f32_o2m", HeadMode::O2m, false, false),
        ("f32_o2o", HeadMode::O2o, false, false),
        ("f32_o2m_iou", HeadMode::O2m, true, false),
        ("int8_o2m", HeadMode::O2m, false, true),
    ] {
        let mut m = build_v2_biased(505, 3, hm, iou_h);
        if q8 {
            m.set_int8(Some(calibrate_v2(&m, &rand_img_tensor(1, 64, 64, 606), Method::MinMax))).unwrap();
        }
        let pcfg =
            PredictConfig { imgsz: 64, conf: 0.40, iou: 0.65, max_det: 50, rect: true, ..Default::default() };
        let p = Predictor::new_v2(m, pcfg.clone()).unwrap().with_per_class_conf(pcc.clone()).unwrap();
        assert_eq!((p.device(), p.detector().int8().is_some()), (Device::Cpu, q8), "{lbl}");
        let single = p.predict(&img_s).unwrap();
        assert!(single.detections.iter().all(|d| d.score > pcc.get(&d.class).copied().unwrap_or(pcfg.conf)));
        if !q8 {
            let b = p.prepare(std::slice::from_ref(&img_s), true).unwrap();
            assert_eq!(
                p.finish(
                    &b,
                    p.forward_detector(&b).unwrap().decode_images(DEFAULT_IOU_FUSION_ALPHA).unwrap(),
                    3
                )[0],
                single.detections
            );
        }
        assert_eq!(
            p.predict_with_options(&img_l, &PredictOptions::with_tile(tiled.clone())).unwrap().detections,
            p.predict_tiled(&img_l, &tiled).unwrap().detections
        );
        assert_eq!(
            p.predict_with_options(&img_s, &PredictOptions::with_tta(tta.clone())).unwrap().detections,
            p.predict_tta(&img_s, &tta).unwrap().detections
        );
    }
}
