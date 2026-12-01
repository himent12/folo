//! End-to-end integration tests for ByteTrack tracking (`Predictor::predict_sequence`) and per-image error
//! diagnosis (`Evaluator`).

mod common;

use common::{calibrate_v1, det, fused_v1, rand_img_tensor, truth as gt};
use folo_data::Image;
use folo_vision::model::HeadMode;
use folo_vision::model::quant::Method;
use folo_vision::{
    ByteTracker, Detection, EvalConfig, EvalReport, Evaluator, PredictConfig, Predictor, TrackConfig, Truth,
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

/// `Predictor::predict_sequence` matches manual frame-by-frame prediction at `conf.min(low_thresh)` +
/// `ByteTracker::update` across chunked batches (> 8 frames), preserves `Predictor::config()`, and works across
/// `f32`, `int8` (`u8_stem`), `o2o`, mixed resolutions, and `ScoreRule::Elc`.
#[test]
fn predict_sequence_matches_manual_tracking_across_f32_int8_and_o2o() {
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

    // 1. f32 o2m: lowers det conf without mutating Predictor::config(); matches manual tracking bit-for-bit.
    let t_wall = std::time::Instant::now();
    let seq = pred.predict_sequence(&frames, &track_cfg).unwrap();
    let wall_ms = t_wall.elapsed().as_secs_f64() * 1e3;
    assert_eq!(pred.config().conf, 0.25, "predict_sequence must not mutate Predictor::config");
    assert_eq!(seq.len(), frames.len());
    let mut manual = ByteTracker::new(track_cfg.clone()).unwrap();
    let mut total_tracks = 0usize;
    for (idx, (sf, img)) in seq.iter().zip(&frames).enumerate() {
        assert_eq!((sf.frame_index, sf.width, sf.height), (idx, img.width, img.height));
        assert_eq!(sf.tracks, manual.update(&pred_low.predict(img).unwrap().detections), "frame {idx}");
        assert!(sf.tracks.windows(2).all(|w| w[0].track_id < w[1].track_id));
        total_tracks += sf.tracks.len();
    }
    assert!(total_tracks > 0, "sequence should emit tracked detections");

    // Repeated frames preserve persistent track IDs and increment hits & age monotonically.
    let stable = pred.predict_sequence(&vec![frames[0].clone(); 4], &track_cfg).unwrap();
    let first_id = stable[0].tracks[0].track_id;
    for (i, sf) in stable.iter().enumerate() {
        let tr = sf.tracks.iter().find(|t| t.track_id == first_id).expect("track ID must persist");
        assert_eq!((tr.age, tr.hits), ((i + 1) as u32, (i + 1) as u32));
    }
    let sum_ms: f64 = seq.iter().map(|f| f.timing.total_ms).sum();
    assert!(sum_ms <= wall_ms + 5.0, "sum total_ms ({sum_ms:.2}) > wall ({wall_ms:.2}) + 5ms");

    // 2. int8 (u8_stem) model.
    let mut m_q8 = fused_v1("n", 2, HeadMode::O2m, 61, true);
    let cal = calibrate_v1(&m_q8, &rand_img_tensor(1, 64, 64, 62), Method::MinMax);
    assert!(cal.u8_stem);
    m_q8.set_int8(Some(cal)).unwrap();
    let q8_seq =
        Predictor::new(m_q8, pred_cfg(0.25, 20)).unwrap().predict_sequence(&frames[..3], &track_cfg).unwrap();
    assert!(q8_seq.len() == 3 && q8_seq.iter().any(|f| !f.tracks.is_empty()));

    // 3. o2o (NMS-free top-k) model.
    let pred_o2o = Predictor::new(fused_v1("n", 3, HeadMode::O2o, 71, true), pred_cfg(0.25, 15)).unwrap();
    let o2o_cfg =
        TrackConfig { low_thresh: 0.0, high_thresh: 0.0, new_track_thresh: 0.0, ..track_cfg.clone() };
    let o2o_seq = pred_o2o.predict_sequence(&frames[..3], &o2o_cfg).unwrap();
    assert!(o2o_seq.len() == 3 && o2o_seq.iter().any(|f| !f.tracks.is_empty()));

    // 4. Mixed-resolution sequence matches manual single-frame prediction bit-for-bit.
    let mixed = [(128, 64), (64, 128), (128, 64)].map(|(w, h)| sequence_frames(1, w, h).pop().unwrap());
    let mut mixed_manual = ByteTracker::new(track_cfg.clone()).unwrap();
    for (sf, img) in pred.predict_sequence(&mixed, &track_cfg).unwrap().iter().zip(&mixed) {
        assert_eq!((sf.width, sf.height), (img.width, img.height));
        assert_eq!(sf.tracks, mixed_manual.update(&pred_low.predict(img).unwrap().detections));
    }

    // 5. Calibrated ScoreRule (`Elc`) through `predict_sequence`.
    let pred_elc = Predictor::new(
        fused_v1("n", 2, HeadMode::O2m, 61, true),
        PredictConfig { score: folo_vision::fusion::ScoreRule::Elc, ..pred_cfg(0.25, 20) },
    )
    .unwrap();
    assert_eq!(pred_elc.predict_sequence(&frames[..3], &track_cfg).unwrap().len(), 3);

    // 6. Empty sequence, invalid config, and bad image buffer errors.
    assert!(pred.predict_sequence(&[], &track_cfg).unwrap().is_empty());
    let bad_cfg = TrackConfig { low_thresh: 0.8, high_thresh: 0.5, ..Default::default() };
    assert!(pred.predict_sequence(&[], &bad_cfg).is_err());
    assert!(pred.predict_sequence(&frames[..1], &bad_cfg).is_err());
    assert!(pred.predict_sequence(&[Image { width: 0, height: 64, data: Vec::new() }], &track_cfg).is_err());
    assert!(
        pred.predict_sequence(&[Image { width: 64, height: 64, data: vec![0u8; 10] }], &track_cfg).is_err()
    );
}

/// Wired per-image diagnostics in `Evaluator`: opt-in default, exact categorization, `Evaluator::merge` parity,
/// `coco_compatible` alignment, `EvalReport` JSON round-trip, and NaN threshold normalization.
#[test]
fn evaluator_diagnostics_merge_parity_coco_filter_and_serde() {
    // 1. Default leaves diagnostics off and omits `image_diagnostics` from JSON.
    let mut ev_off = Evaluator::new(3);
    ev_off.add_image(&[det(0.0, 0.0, 50.0, 50.0, 0.9, 0)], &[gt(0.0, 0.0, 50.0, 50.0, 0)]);
    assert!(ev_off.image_diagnostics().is_empty() && ev_off.worst_images(10).is_empty());
    assert!(serde_json::to_value(ev_off.compute()).unwrap().get("image_diagnostics").is_none());

    // 2. Opt-in diagnostics across 4 images: sequential vs split-and-merge parity.
    let cases: [(&str, Vec<Detection>, Vec<Truth>); 4] = [
        (
            "img_0_perfect.jpg",
            vec![det(10.0, 10.0, 60.0, 60.0, 0.95, 0)],
            vec![gt(10.0, 10.0, 60.0, 60.0, 0)],
        ),
        (
            "img_1_loc_and_bg.jpg",
            vec![det(35.0, 10.0, 85.0, 60.0, 0.85, 0), det(200.0, 200.0, 240.0, 240.0, 0.70, 1)],
            vec![gt(10.0, 10.0, 60.0, 60.0, 0)],
        ),
        (
            "img_2_cls_and_dup.jpg",
            vec![
                det(0.0, 0.0, 100.0, 100.0, 0.92, 0),
                det(1.0, 1.0, 99.0, 99.0, 0.81, 0),
                det(200.0, 0.0, 300.0, 100.0, 0.88, 2),
            ],
            vec![gt(0.0, 0.0, 100.0, 100.0, 0), gt(200.0, 0.0, 300.0, 100.0, 1)],
        ),
        (
            "img_3_all_missed.jpg",
            vec![],
            vec![
                gt(0.0, 0.0, 40.0, 40.0, 0),
                gt(60.0, 0.0, 100.0, 40.0, 1),
                gt(120.0, 0.0, 160.0, 40.0, 2),
                gt(180.0, 0.0, 220.0, 40.0, 0),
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
    assert_eq!(left.image_diagnostics(), seq_ev.image_diagnostics());
    assert_eq!(left.worst_images(10), seq_ev.worst_images(10));

    let d = seq_ev.image_diagnostics();
    assert_eq!(d.len(), 4);
    assert_eq!((d[0].image_index, d[0].tp, d[0].fp, d[0].fn_count), (0, 1, 0, 0));
    assert_eq!(
        (d[1].image_index, d[1].tp, d[1].localization_errors, d[1].background_fp, d[1].fn_count),
        (1, 0, 1, 1, 1)
    );
    assert_eq!(
        (d[2].image_index, d[2].tp, d[2].duplicate_errors, d[2].class_confusions, d[2].fn_count),
        (2, 1, 1, 1, 1)
    );
    assert_eq!((d[3].image_index, d[3].tp, d[3].fp, d[3].fn_count), (3, 0, 0, 4));

    let rep = seq_ev.compute();
    let worst_ids: Vec<&str> = rep.worst_images(10).iter().map(|x| x.image_id.as_deref().unwrap()).collect();
    assert_eq!(worst_ids, vec!["img_3_all_missed.jpg", "img_1_loc_and_bg.jpg", "img_2_cls_and_dup.jpg"]);

    let back: EvalReport = serde_json::from_str(&serde_json::to_string(&rep).unwrap()).unwrap();
    assert_eq!(
        (&back.image_diagnostics, back.worst_images(2)),
        (&rep.image_diagnostics, rep.worst_images(2))
    );

    // 3. `coco_compatible: true` ignores out-of-range truths and detections matching them consistently.
    let mut coco_ev =
        Evaluator::with_config(1, EvalConfig { record_diagnostics: true, ..EvalConfig::coco() });
    coco_ev.add_image(
        &[det(0.0, 0.0, 10.0, 10.0, 0.9, 0), det(0.0, 0.0, 90_000.0, 100_000.0, 0.85, 0)],
        &[gt(0.0, 0.0, 10.0, 10.0, 0), gt(0.0, 0.0, 120_000.0, 100_000.0, 0)],
    );
    let coco_rep = coco_ev.compute();
    let cd = &coco_rep.image_diagnostics[0];
    assert_eq!(
        (coco_rep.num_truths, cd.num_truths, cd.num_preds, cd.tp, cd.fp, cd.fn_count),
        (1, 1, 1, 1, 0, 0)
    );
    assert!(coco_rep.worst_images(5).is_empty());

    // 4. Non-finite diagnostic thresholds normalize cleanly and merge without panicking.
    let nan_cfg = EvalConfig {
        record_diagnostics: true,
        diag_conf: f32::NAN,
        diag_tp_iou: f32::NAN,
        diag_bg_iou: f32::NAN,
        ..Default::default()
    };
    let (mut nan_a, mut nan_b) =
        (Evaluator::with_config(1, nan_cfg.clone()), Evaluator::with_config(1, nan_cfg));
    nan_a.add_image(&[det(0.0, 0.0, 10.0, 10.0, 0.9, 0)], &[gt(0.0, 0.0, 10.0, 10.0, 0)]);
    nan_b.add_image(&[], &[gt(0.0, 0.0, 10.0, 10.0, 0)]);
    nan_a.merge(nan_b);
    assert_eq!((nan_a.image_diagnostics().len(), nan_a.image_diagnostics()[1].image_index), (2, 1));
}

#[test]
#[should_panic(expected = "config mismatch")]
fn evaluator_merge_panics_on_mismatched_diagnostics_config() {
    let mut a = Evaluator::with_config(1, EvalConfig::with_diagnostics());
    a.merge(Evaluator::new(1));
}
