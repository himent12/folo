//! Unit tests for [`TemporalConfidenceFilter`], [`TemporalConfidenceConfig`], and causal
//! temporal confidence accumulation invariants.

use folo_vision::boxes::Xyxy;
use folo_vision::nms::Detection;

use super::{
    ConfidenceFilterStats, MAX_LOG_ODDS_CLAMP, MAX_STATIONARY_WINDOW, TemporalConfidenceConfig,
    TemporalConfidenceFilter,
};

fn det_center(cx: f32, cy: f32, w: f32, h: f32, class: u32, score: f32) -> Detection {
    Detection { bbox: Xyxy::new(cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h), score, class }
}

type DetBits = (u32, u32, [u32; 4]);

fn det_bits(d: &Detection) -> DetBits {
    (
        d.class,
        d.score.to_bits(),
        [d.bbox.x1.to_bits(), d.bbox.y1.to_bits(), d.bbox.x2.to_bits(), d.bbox.y2.to_bits()],
    )
}

fn detection_bits(dets: &[Detection]) -> Vec<DetBits> {
    dets.iter().map(det_bits).collect()
}

#[track_caller]
fn rec_filter() -> TemporalConfidenceFilter {
    TemporalConfidenceFilter::new(TemporalConfidenceConfig::recommended()).unwrap()
}

#[track_caller]
fn step(
    filter: &mut TemporalConfidenceFilter,
    mut dets: Vec<Detection>,
    wh: [u32; 2],
) -> (Vec<Detection>, ConfidenceFilterStats) {
    let stats = filter.update(&mut dets, wh).unwrap();
    (dets, stats)
}

#[track_caller]
fn score_near_x(dets: &[Detection], cx: f32) -> f32 {
    dets.iter().find(|d| (d.bbox.center().0 - cx).abs() < 1.0).unwrap().score
}

fn det_sq(cx: f32, cy: f32, s: f32, class: u32, score: f32) -> Detection {
    det_center(cx, cy, s, s, class, score)
}

#[track_caller]
fn assert_same_dets(a: &[Detection], b: &[Detection]) {
    assert_eq!(detection_bits(a), detection_bits(b));
}

#[track_caller]
fn filter_with(
    f: impl FnOnce(TemporalConfidenceConfig) -> TemporalConfidenceConfig,
) -> TemporalConfidenceFilter {
    TemporalConfidenceFilter::new(f(TemporalConfidenceConfig::recommended())).unwrap()
}

#[track_caller]
fn step_sq(
    filter: &mut TemporalConfidenceFilter,
    items: &[(f32, f32, f32, u32, f32)],
    wh: [u32; 2],
) -> (Vec<Detection>, ConfidenceFilterStats) {
    step(filter, items.iter().map(|&(cx, cy, s, c, sc)| det_sq(cx, cy, s, c, sc)).collect(), wh)
}

#[test]
fn config_defaults_recommended_serde_and_validation() {
    use TemporalConfidenceConfig as C;
    let def = C::default();
    assert!(
        !def.enabled
            && def.prior_decay == 0.30
            && def.obs_weight == 1.0
            && def.continuity_gain == 0.70
            && def.base_radius_frac == 0.06
            && def.gap_radius_frac == 0.035
            && def.min_assoc_conf == 0.05
            && def.assoc_cost_score_weight == 0.35
            && def.spawn_conf == 0.15
            && def.max_coast_frames == 4
            && def.miss_decay == 0.70
            && def.miss_penalty == 0.50
            && def.velocity_ema == 0.60
            && def.velocity_damping == 0.85
            && def.min_confirm_hits == 2
            && def.strong_confirm_score == 0.72
            && def.tentative_penalty == 0.80
            && def.stationary_radius_frac == 0.006
            && def.stationary_window == 45
            && def.stationary_grace == 2
            && def.stationary_penalty_per_repeat == 1.20
            && def.stationary_penalty_cap == 6.0
            && def.stationary_record_conf == 0.10
            && def.require_motion_for_boost
            && def.stationary_max_area_frac == Some(0.0005)
            && def.max_area_frac.is_none()
            && def.target_classes.is_none()
            && def.log_odds_clamp == 6.0
            && def.max_tracks == 64
    );
    def.validate().unwrap();

    let rec = C::recommended();
    assert!(rec.enabled && rec.clone().with_enabled(false) == def);
    rec.validate().unwrap();
    assert_eq!(serde_json::from_str::<C>(r#"{"enabled":true}"#).unwrap(), rec);
    assert_eq!(serde_json::from_str::<C>(&serde_json::to_string(&rec).unwrap()).unwrap(), rec);

    let check_bad = |c: C| assert!(c.validate().is_err() && TemporalConfidenceFilter::new(c).is_err());
    type BadF32 = (fn(C, f32) -> C, &'static [f32]);
    let bad_f32: &[BadF32] = &[
        (C::with_prior_decay, &[-0.01, 1.01, f32::NAN]),
        (C::with_obs_weight, &[0.0, -1.0, f32::INFINITY]),
        (C::with_continuity_gain, &[-0.1, f32::NAN]),
        (C::with_base_radius_frac, &[0.0, 1.01]),
        (C::with_gap_radius_frac, &[-0.01, 1.1]),
        (C::with_min_assoc_conf, &[-0.01, 1.1]),
        (C::with_assoc_cost_score_weight, &[-0.1, f32::NAN]),
        (C::with_spawn_conf, &[-0.01, 1.1]),
        (C::with_miss_decay, &[-0.1, 1.1]),
        (C::with_miss_penalty, &[-0.01]),
        (C::with_velocity_ema, &[0.0, 1.1]),
        (C::with_velocity_damping, &[-0.1, 1.1]),
        (C::with_strong_confirm_score, &[-0.01, 1.01]),
        (C::with_tentative_penalty, &[-0.01]),
        (C::with_stationary_radius_frac, &[-0.001, 0.51]),
        (C::with_stationary_penalty_per_repeat, &[-0.1]),
        (C::with_stationary_penalty_cap, &[-0.1]),
        (C::with_stationary_record_conf, &[-0.1, 1.1]),
        (C::with_log_odds_clamp, &[0.0, MAX_LOG_ODDS_CLAMP + 0.1]),
    ];
    for &(set, vals) in bad_f32 {
        for &v in vals {
            check_bad(set(def.clone(), v));
        }
    }
    for &v in &[0.0, 1.01, f32::NAN] {
        check_bad(def.clone().with_stationary_max_area_frac(Some(v)));
        check_bad(def.clone().with_max_area_frac(Some(v)));
    }
    for bad in [
        def.clone().with_min_confirm_hits(0),
        def.clone().with_stationary_window(MAX_STATIONARY_WINDOW + 1),
        def.clone().with_max_tracks(0),
    ] {
        check_bad(bad);
    }
}

#[test]
fn strict_causality_invariance_under_arbitrary_future_mutations() {
    let wh = [1920u32, 1080u32];
    let prefix: Vec<Vec<Detection>> = (0..20usize)
        .map(|t| {
            let mut frame = vec![det_sq(300.0, 240.0, 20.0, 0, 0.72)];
            if !(11..=12).contains(&t) {
                let score = if matches!(t, 8 | 9 | 13) { 0.16 } else { 0.78 };
                frame.push(det_sq(120.0 + 36.0 * t as f32, 500.0 + 4.0 * t as f32, 18.0, 0, score));
            }
            frame
        })
        .collect();

    let future_a = (0..20usize).map(|k| {
        let t = 20 + k;
        vec![
            det_sq(300.0, 240.0, 20.0, 0, 0.99),
            det_sq(120.0 + 36.0 * t as f32, 500.0 + 4.0 * t as f32, 18.0, 0, 0.99),
            det_sq(1500.0 - 25.0 * k as f32, 200.0, 24.0, 1, 0.95),
        ]
    });
    let future_b =
        (0..20usize).map(|k| if k % 3 == 0 { Vec::new() } else { vec![det_sq(900.0, 900.0, 40.0, 2, 0.99)] });

    let run_stream = |mut frames: Vec<Vec<Detection>>| -> Vec<(Vec<DetBits>, ConfidenceFilterStats)> {
        let mut filter = rec_filter();
        frames
            .iter_mut()
            .map(|d| {
                let stats = filter.update(d, wh).unwrap();
                (detection_bits(d), stats)
            })
            .collect()
    };
    let (mut stream_a, mut stream_b) = (prefix.clone(), prefix);
    stream_a.extend(future_a);
    stream_b.extend(future_b);
    let (out_a, out_b) = (run_stream(stream_a), run_stream(stream_b));
    assert_eq!((out_a.len(), out_b.len()), (40, 40));
    assert_eq!(&out_a[..20], &out_b[..20], "prefix frames must be bit-identical regardless of future");
}

#[test]
fn stationary_distractor_suppressed_while_moving_target_retains_weak_frames() {
    let wh = [1920u32, 1080u32];
    let grace = TemporalConfidenceConfig::recommended().stationary_grace;
    let mut filter = rec_filter();
    let (mut decoy_scores, mut moving_scores) = (Vec::with_capacity(15), Vec::with_capacity(15));
    for t in 0..15usize {
        let move_cx = 160.0 + 40.0 * t as f32;
        let move_raw = if t == 8 || t == 9 { 0.15 } else { 0.75 };
        let (dets, stats) =
            step_sq(&mut filter, &[(1700.0, 200.0, 18.0, 0, 0.75), (move_cx, 520.0, 18.0, 0, move_raw)], wh);
        assert_eq!((stats.frames_seen, stats.detections_in, stats.detections_scored), ((t + 1) as u64, 2, 2));
        decoy_scores.push(score_near_x(&dets, 1700.0));
        moving_scores.push(score_near_x(&dets, move_cx));
    }
    assert!(
        decoy_scores[grace + 1] < decoy_scores[grace]
            && decoy_scores[grace + 3..].iter().all(|&s| s < 0.25)
            && *decoy_scores.last().unwrap() < 0.05
            && moving_scores[8] > 0.35
            && moving_scores[9] > 0.25
    );
}

#[test]
fn motion_gate_blocks_stationary_boost_and_min_assoc_blocks_clutter_hijack() {
    let wh = [3840u32, 2160u32];
    let mut filter = rec_filter();
    for _ in 0..=2 {
        assert!(step_sq(&mut filter, &[(500.0, 500.0, 20.0, 1, 0.35)], wh).0[0].score <= 0.351);
    }
    filter.reset();
    let _ = step_sq(&mut filter, &[(1000.0, 900.0, 20.0, 1, 0.80)], wh);
    let (f1, s1) =
        step_sq(&mut filter, &[(1005.0, 900.0, 20.0, 1, 0.002), (1080.0, 900.0, 20.0, 1, 0.80)], wh);
    assert!(s1.matched_tracks == 1 && score_near_x(&f1, 1080.0) > 0.85 && score_near_x(&f1, 1005.0) < 0.01);

    let mut area_filter = filter_with(|c| c.with_max_area_frac(Some(0.0005)));
    for _ in 0..8 {
        let (dets, stats) = step(
            &mut area_filter,
            vec![det_center(1800.0, 1000.0, 80.0, 160.0, 0, 0.62), det_sq(2200.0, 900.0, 20.0, 1, 0.70)],
            wh,
        );
        assert_eq!(stats.detections_scored, 1);
        assert_eq!(dets.iter().find(|d| d.class == 0).unwrap().score.to_bits(), 0.62f32.to_bits());
    }
}

#[test]
fn large_stationary_object_exempt_by_area_gate() {
    let wh = [1920u32, 1080u32];
    let mut filter = rec_filter();
    for t in 0..12usize {
        let (dets, stats) =
            step_sq(&mut filter, &[(500.0, 500.0, 40.0, 0, 0.78), (1200.0, 500.0, 30.0, 0, 0.78)], wh);
        let big = dets.iter().find(|d| (d.bbox.x2 - d.bbox.x1) > 35.0).unwrap();
        let small = dets.iter().find(|d| (d.bbox.x2 - d.bbox.x1) < 35.0).unwrap();
        assert!(big.score >= 0.75 && (t < 6 || (stats.stationary_penalized == 1 && small.score < 0.25)));
    }

    let mut filter_cls = filter_with(|c| c.with_target_classes(Some(vec![1])));
    for t in 0..30usize {
        let (dets, stats) =
            step_sq(&mut filter_cls, &[(400.0, 400.0, 16.0, 0, 0.63), (900.0, 400.0, 16.0, 1, 0.75)], wh);
        assert_eq!((stats.detections_in, stats.detections_scored), (2, 1));
        assert_eq!(dets.iter().find(|d| d.class == 0).unwrap().score.to_bits(), 0.63f32.to_bits());
        assert!(t < 10 || dets.iter().find(|d| d.class == 1).unwrap().score < 0.25);
    }
}

#[test]
fn scene_cut_and_resolution_change_reset_cleanly() {
    let mut filter = rec_filter();
    let (wh_a, wh_b) = ([1280u32, 720u32], [1920u32, 1080u32]);
    for t in 0..12usize {
        let _ = step_sq(
            &mut filter,
            &[(200.0, 200.0, 14.0, 0, 0.75), (100.0 + 30.0 * t as f32, 400.0, 14.0, 0, 0.70)],
            wh_a,
        );
    }
    assert!(!filter.active_predictions().is_empty());

    filter.reset();
    assert!(filter.active_predictions().is_empty());
    for (wh, x, dx, y, size, score) in
        [(wh_a, 300.0, 25.0, 350.0, 16.0, 0.65), (wh_b, 600.0, 40.0, 500.0, 18.0, 0.68)]
    {
        let mut fresh = rec_filter();
        for t in 0..6 {
            let items = [(200.0, 200.0, 14.0, 0, 0.75), (x + dx * t as f32, y, size, 0, score)];
            let (actual, sa) = step_sq(&mut filter, &items, wh);
            let (expected, se) = step_sq(&mut fresh, &items, wh);
            assert_eq!(
                (sa, detection_bits(&actual), filter.active_predictions()),
                (se, detection_bits(&expected), fresh.active_predictions())
            );
        }
    }
}

#[test]
fn invalid_input_is_atomic_and_order_deterministic() {
    let wh = [640u32, 480u32];
    let mut filter = rec_filter();
    let (_, s0) = step_sq(&mut filter, &[(120.0, 200.0, 16.0, 0, 0.80)], wh);
    assert_eq!(s0.frames_seen, 1);
    let preds_before = filter.active_predictions();

    let good = det_sq(140.0, 200.0, 16.0, 0, 0.65);
    for (dims, orig) in [
        (wh, vec![good, det_sq(200.0, 200.0, 10.0, 0, f32::NAN)]),
        (wh, vec![good, det_sq(200.0, 200.0, 10.0, 0, -0.01)]),
        (wh, vec![good, det_sq(200.0, 200.0, 10.0, 0, 1.01)]),
        (wh, vec![good, Detection { bbox: Xyxy::new(f32::INFINITY, 0.0, 10.0, 10.0), score: 0.5, class: 0 }]),
        (wh, vec![good, Detection { bbox: Xyxy::new(20.0, 10.0, 10.0, 30.0), score: 0.5, class: 0 }]),
        (wh, vec![good, Detection { bbox: Xyxy::new(10.0, 40.0, 20.0, 30.0), score: 0.5, class: 0 }]),
        ([0, 480], vec![good]),
        ([640, 0], vec![good]),
    ] {
        let mut buf = orig.clone();
        assert!(filter.update(&mut buf, dims).is_err());
        assert_same_dets(&buf, &orig);
        assert_eq!(filter.active_predictions(), preds_before);
    }

    let mut disabled = TemporalConfidenceFilter::new(TemporalConfidenceConfig::default()).unwrap();
    let orig_disabled = vec![det_sq(50.0, 50.0, 10.0, 1, 0.30), det_sq(90.0, 90.0, 10.0, 0, 0.80)];
    let mut dis_buf = orig_disabled.clone();
    let dis_stats = disabled.update(&mut dis_buf, wh).unwrap();
    assert_eq!((dis_stats.frames_seen, dis_stats.detections_in, dis_stats.detections_scored), (0, 2, 0));
    assert_same_dets(&dis_buf, &orig_disabled);
    assert!(disabled.update(&mut [det_sq(10.0, 10.0, 4.0, 0, f32::NAN)], wh).is_err());

    let (mut f_fwd, mut f_rev) = (rec_filter(), rec_filter());
    for t in 0..8usize {
        let items = vec![
            det_sq(80.0 + 18.0 * t as f32, 100.0, 12.0, 0, 0.60),
            det_sq(500.0 - 15.0 * t as f32, 240.0, 12.0, 0, 0.60),
            det_sq(320.0, 320.0, 10.0, 0, 0.70),
            det_sq(200.0 + 12.0 * t as f32, 400.0, 14.0, 1, 0.55),
        ];
        let (mut a, mut b) = (items.clone(), items);
        b.reverse();
        assert_eq!(f_fwd.update(&mut a, wh).unwrap(), f_rev.update(&mut b, wh).unwrap());
        assert_same_dets(&a, &b);
        assert_eq!(f_fwd.active_predictions(), f_rev.active_predictions());
    }
}

#[test]
fn active_predictions_tracks_confirmed_moving_targets_only() {
    let wh = [1920u32, 1080u32];
    let mut filter = rec_filter();
    for t in 0..10usize {
        let mut dets = vec![
            det_sq(200.0 + 30.0 * t as f32, 100.0 + 10.0 * t as f32, 16.0, 0, 0.75),
            det_sq(1500.0, 300.0, 16.0, 0, 0.80),
        ];
        if t == 9 {
            dets.push(det_sq(800.0, 800.0, 16.0, 1, 0.30));
        }
        let _ = step(&mut filter, dets, wh);
    }
    let preds = filter.active_predictions();
    assert_eq!(preds.len(), 1);
    let p = preds[0];
    assert!(
        (p.class_id, p.confirmed, p.missed_frames) == (0, true, 0)
            && p.confidence > 0.80
            && (p.predicted_center_px[0] - 500.0).abs() < 1.5
            && (p.predicted_center_px[1] - 200.0).abs() < 1.5
    );
    let _ = step(&mut filter, vec![], wh);
    let coast = filter.active_predictions();
    assert!(
        (coast.len(), coast[0].track_id, coast[0].missed_frames) == (1, p.track_id, 1)
            && coast[0].predicted_center_px[0] > 500.0
    );
}

#[test]
fn max_tracks_eviction_prefers_retaining_active_high_confidence_tracks() {
    let wh = [1000u32, 1000u32];
    let mut filter = filter_with(|c| c.with_max_tracks(2));
    let (_, s0) = step_sq(&mut filter, &[(100.0, 100.0, 14.0, 0, 0.90), (500.0, 500.0, 14.0, 0, 0.40)], wh);
    let (_, s1) = step_sq(&mut filter, &[(130.0, 100.0, 14.0, 0, 0.90), (800.0, 800.0, 14.0, 0, 0.85)], wh);
    let preds1 = filter.active_predictions();
    assert_eq!((s0.active_tracks, s1.active_tracks, preds1.len(), preds1[0].missed_frames), (2, 2, 1, 0));
    let (_, s2) = step_sq(&mut filter, &[(160.0, 100.0, 14.0, 0, 0.90), (830.0, 800.0, 14.0, 0, 0.85)], wh);
    let preds2 = filter.active_predictions();
    assert!(s2.active_tracks == 2 && preds2.len() == 2 && preds2.iter().all(|p| p.missed_frames == 0));
}

#[test]
fn motion_gated_predictions_oscillating_target_retirement_guard_and_damping() {
    let wh4k = [3840u32, 2160u32];
    let mut stat_f = rec_filter();
    for _ in 0..4 {
        let _ =
            step_sq(&mut stat_f, &[(600.0, 600.0, 20.0, 0, 0.95), (1800.0, 1000.0, 200.0, 1, 0.95)], wh4k);
        assert!(stat_f.active_predictions().is_empty());
    }

    for xs in [
        [1000.0f32, 1040.0, 1080.0, 1040.0, 1000.0, 1040.0, 1080.0, 1040.0].as_slice(),
        &[1000.0, 1040.0, 1080.0, 1040.0, 1100.0, 1060.0],
    ] {
        let mut osc_f = rec_filter();
        let mut last_score = 0.0f32;
        for (t, &x) in xs.iter().enumerate() {
            let (dets, stats) = step_sq(&mut osc_f, &[(x, 800.0, 20.0, 1, 0.60)], wh4k);
            last_score = dets[0].score;
            if t >= 1 {
                assert_eq!((stats.stationary_penalized, osc_f.active_predictions().len()), (0, 1));
            }
        }
        assert!(last_score >= 0.60);
    }

    let mut guard_f = rec_filter();
    for &mx in &[820.0f32, 880.0, 940.0] {
        let _ = step_sq(&mut guard_f, &[(mx, 800.0, 20.0, 1, 0.70), (1000.0, 800.0, 20.0, 1, 0.70)], wh4k);
    }
    let moving_id = guard_f.active_predictions()[0].track_id;
    let _ = step_sq(&mut guard_f, &[(1000.0, 800.0, 20.0, 1, 0.70)], wh4k);
    let after_occ = guard_f.active_predictions();
    assert_eq!((after_occ.len(), after_occ[0].track_id, after_occ[0].missed_frames), (1, moving_id, 1));

    let mut f_1hit = filter_with(|c| c.with_min_confirm_hits(1).with_require_motion_for_boost(false));
    let (d0, _) = step_sq(&mut f_1hit, &[(300.0, 300.0, 20.0, 0, 0.40)], wh4k);
    assert!((d0[0].score - 0.40).abs() < 1e-4);

    for damp in [0.4f32, 0.0] {
        let mut df = filter_with(|c| c.with_velocity_damping(damp).with_max_coast_frames(4));
        for x in [200.0, 260.0] {
            let _ = step_sq(&mut df, &[(x, 400.0, 20.0, 0, 0.80)], wh4k);
        }
        let mut prev_x = df.active_predictions()[0].predicted_center_px[0];
        for _ in 1..=3 {
            let _ = step(&mut df, vec![], wh4k);
            let cur_x = df.active_predictions()[0].predicted_center_px[0];
            assert!(cur_x >= prev_x - 1e-4);
            prev_x = cur_x;
        }
    }

    assert!(stat_f.is_eligible_detection(&det_sq(100.0, 100.0, 20.0, 0, 0.5), wh4k));
    for bad in [Xyxy::new(f32::NAN, 0.0, 10.0, 10.0), Xyxy::new(20.0, 0.0, 10.0, 10.0)] {
        assert!(!stat_f.is_eligible_detection(&Detection { bbox: bad, score: 0.5, class: 0 }, wh4k));
    }

    let mut flick_f = rec_filter();
    for (t, &mx) in [700.0f32, 760.0, 820.0, 880.0, 940.0].iter().enumerate() {
        let mut dets = vec![det_sq(mx, 800.0, 20.0, 1, 0.70)];
        if t <= 3 {
            dets.push(det_sq(1000.0, 800.0, 20.0, 1, 0.70));
        }
        let _ = step(&mut flick_f, dets, wh4k);
    }
    let moving_track_id = flick_f.active_predictions()[0].track_id;
    let (f5, st5) = step_sq(&mut flick_f, &[(1000.0, 800.0, 20.0, 1, 0.70)], wh4k);
    assert_eq!((st5.matched_tracks, st5.stationary_penalized), (0, 1));
    assert!(f5[0].score < 0.25);
    let after_flick = flick_f.active_predictions();
    assert_eq!(
        (after_flick.len(), after_flick[0].track_id, after_flick[0].missed_frames),
        (1, moving_track_id, 1)
    );

    let mut stale_f = rec_filter();
    for _ in 0..3 {
        let _ = step_sq(&mut stale_f, &[(1000.0, 800.0, 20.0, 1, 0.70)], wh4k);
    }
    for _ in 3..5 {
        let _ = step(&mut stale_f, vec![], wh4k);
    }
    for &mx in &[820.0f32, 880.0, 940.0] {
        let _ = step_sq(&mut stale_f, &[(mx, 800.0, 20.0, 1, 0.70)], wh4k);
    }
    let (arrive, st_arr) = step_sq(&mut stale_f, &[(1000.0, 800.0, 20.0, 1, 0.70)], wh4k);
    assert_eq!((st_arr.matched_tracks, st_arr.stationary_penalized), (1, 0));
    assert!(arrive[0].score >= 0.70);

    // Explicit merge provenance survives BoxFusion::Vote shifts, border clipping, and update_with_tags 3-cycle.
    use crate::engine::adaptive_crop::{AdaptiveCropConfig, merge_full_and_crop_detections_with_origin};
    use folo_vision::fusion::BoxFusion;
    use folo_vision::tile::TileRect;
    let d = |x1, y1, x2, y2, score, class| Detection { bbox: Xyxy::new(x1, y1, x2, y2), score, class };
    let crop_rect = TileRect { x: 100, y: 100, width: 200, height: 200 };
    let mcfg = AdaptiveCropConfig { merge_fusion: BoxFusion::Vote, ..AdaptiveCropConfig::default() };
    let (mut merged, mut from_ov) = merge_full_and_crop_detections_with_origin(
        &[d(150.0, 150.0, 180.0, 180.0, 0.65, 1), d(-2.0, 10.0, 28.0, 40.0, 0.60, 0)],
        &[(crop_rect, &[d(154.0, 150.0, 184.0, 180.0, 0.60, 1), d(220.0, 220.0, 240.0, 240.0, 0.70, 1)])],
        [640, 480],
        &mcfg,
    );
    assert_eq!((merged.len(), &from_ov), (3, &vec![false, true, true]));
    let fused_idx = merged.iter().position(|x| x.bbox.x1 > 150.1 && x.bbox.x1 < 154.0).unwrap();
    assert!(from_ov[fused_idx]);
    assert!(merged.iter().zip(&from_ov).any(|(x, &ov)| x.class == 0 && x.bbox.x1 == 0.0 && ov));
    assert!(merged.iter().zip(&from_ov).any(|(x, &ov)| x.bbox.x1 == 220.0 && !ov));

    let mut tag_f = filter_with(|c| c.with_target_classes(Some(vec![1])));
    assert!(tag_f.update_with_tags(&mut merged, &mut [true], [640, 480]).is_err());
    let _ = tag_f.update_with_tags(&mut merged, &mut from_ov, [640, 480]).unwrap();
    assert_eq!(
        (merged[0].class, from_ov[0], merged[1].bbox.x1, from_ov[1], from_ov[2]),
        (0, true, 220.0, false, true)
    );
    let kept: Vec<_> =
        merged.iter().zip(&from_ov).filter(|(x, ov)| x.score >= if **ov { 0.25 } else { 0.90 }).collect();
    assert!(kept.len() == 2 && kept.iter().all(|(_, ov)| **ov));
}

#[test]
fn temporal_detect_engine_integration_default_parity_reset_and_scene_cut() {
    use folo_core::rng::Rng;
    use folo_core::{Tensor, no_grad};
    use folo_data::Image;
    use folo_nn::Module;
    use folo_vision::model::v2::DEFAULT_IOU_FUSION_ALPHA;
    use folo_vision::nms::NmsConfig;

    use crate::engine::{
        OmniResizePolicy, OmniTrackConfig, SceneCutGuardConfig, TemporalDetectEngine,
        TemporalPersistenceConfig,
    };
    use crate::model::FoloOmniModel;
    use crate::test_util::{make_img, tiny_disc_cfg};

    let model = FoloOmniModel::new(tiny_disc_cfg(3), &mut Rng::seed(77)).unwrap();
    {
        let _ng = no_grad();
        for (name, p) in model.named_parameters() {
            if name.contains("detect_head.cls.") && name.ends_with(".out.bias") && p.dims() == [3] {
                p.copy_from(&Tensor::from_slice(&[0.5f32, 0.2, -0.1], [3]).unwrap()).unwrap();
            }
        }
    }
    model.eval();

    let nms = NmsConfig { conf: 0.05, iou: 0.7, max_det: 16, ..NmsConfig::default() };
    let (f0, f1) = (make_img(1), make_img(2));
    let (f_dark, f_bright) = (Image::new(32, 32, [10, 10, 10]), Image::new(32, 32, [245, 245, 245]));
    let engine = || {
        TemporalDetectEngine::new(model.clone_weights().unwrap(), nms.clone(), DEFAULT_IOU_FUSION_ALPHA)
            .unwrap()
    };

    let mut eng_none = engine();
    let mut eng_dis = engine().with_temporal_confidence(TemporalConfidenceConfig::default()).unwrap();
    assert!(
        eng_none.temporal_confidence_config().is_none()
            && eng_dis.temporal_confidence_config().is_some_and(|c| !c.enabled)
    );
    let (o0_none, o0_dis) = (eng_none.reset(&f0, 11).unwrap(), eng_dis.reset(&f0, 11).unwrap());
    assert!(!o0_none.detections.is_empty());
    assert_same_dets(&o0_none.detections, &o0_dis.detections);
    assert_same_dets(
        &eng_none.detect_next(&f1, None).unwrap().detections,
        &eng_dis.detect_next(&f1, None).unwrap().detections,
    );
    assert!(
        eng_none.temporal_confidence_predictions().is_empty()
            && eng_dis.temporal_confidence_predictions().is_empty()
    );

    let tc_cfg = TemporalConfidenceConfig::recommended();
    let mut eng_on = engine()
        .with_temporal_confidence(tc_cfg.clone())
        .unwrap()
        .with_scene_cut_guard(SceneCutGuardConfig::recommended().with_min_shot_len(1))
        .unwrap();
    let a0 = eng_on.reset(&f_dark, 11).unwrap();
    assert!(
        !a0.detections.is_empty()
            && a0.detections.iter().all(|d| d.score.is_finite() && (0.0..=1.0).contains(&d.score))
            && a0.detections.windows(2).all(|w| w[0].score >= w[1].score)
    );
    let _ = eng_on.detect_next(&f_dark, None).unwrap();

    let cut_out = eng_on.detect_next(&f_bright, None).unwrap();
    assert!(eng_on.last_scene_cut().is_some());
    let post_cut_next = eng_on.detect_next(&f_bright, None).unwrap();
    let mut eng_fresh = engine().with_temporal_confidence(tc_cfg).unwrap();
    let (fresh0, fresh1) =
        (eng_fresh.reset(&f_bright, 11).unwrap(), eng_fresh.detect_next(&f_bright, None).unwrap());
    assert_same_dets(&cut_out.detections, &fresh0.detections);
    assert_same_dets(&post_cut_next.detections, &fresh1.detections);
    assert_same_dets(&eng_on.reset(&f_bright, 11).unwrap().detections, &fresh0.detections);
    eng_on.set_temporal_confidence(None).unwrap();
    assert!(
        eng_on.temporal_confidence_config().is_none() && eng_on.temporal_confidence_predictions().is_empty()
    );
    assert_same_dets(&eng_on.reset(&f0, 11).unwrap().detections, &o0_none.detections);

    // Stretch 96x64 -> 32x32 parity for tracks & persistence in 32x32 coords vs unmapped 96x64 detections.
    let wide = Image::new(96, 64, [120, 160, 200]);
    let stretched_32 = folo_data::world::resize_frame(&wide, [32, 32], Default::default());
    let with_tp = |e: TemporalDetectEngine<FoloOmniModel>| {
        e.with_tracker(OmniTrackConfig::default())
            .unwrap()
            .with_persistence(TemporalPersistenceConfig::default())
            .unwrap()
    };
    let s0 = with_tp(engine().with_resize_policy(OmniResizePolicy::Stretch)).reset(&wide, 11).unwrap();
    let r0 = with_tp(engine()).reset(&stretched_32, 11).unwrap();
    assert!(!s0.detections.is_empty() && !s0.tracks.is_empty() && !s0.persistent_objects.is_empty());
    assert!(s0.detections.iter().any(|d| d.bbox.x2 > 48.0 || d.bbox.y2 > 40.0));
    let t_key = |t: &folo_vision::track::TrackedDetection| {
        (t.track_id, t.class_id, t.bbox.to_array().map(f32::to_bits), t.score.to_bits())
    };
    let p_key = |p: &crate::engine::PersistentObjectSlot| {
        (p.slot_id, p.class_id, p.bbox.to_array().map(f32::to_bits), p.last_conf.to_bits())
    };
    assert_eq!(
        s0.tracks.iter().map(t_key).collect::<Vec<_>>(),
        r0.tracks.iter().map(t_key).collect::<Vec<_>>()
    );
    assert_eq!(
        s0.persistent_objects.iter().map(p_key).collect::<Vec<_>>(),
        r0.persistent_objects.iter().map(p_key).collect::<Vec<_>>()
    );

    // Source resolution change (96x64 -> 192x128) resets TC even with cut_guard disabled.
    let wide_big = Image::new(192, 128, [120, 160, 200]);
    let resize_tc_cfg = TemporalConfidenceConfig::recommended()
        .with_stationary_grace(0)
        .with_stationary_max_area_frac(None)
        .with_stationary_penalty_per_repeat(2.0);
    let stretch = || engine().with_resize_policy(OmniResizePolicy::Stretch);
    let mut eng_resize = stretch().with_temporal_confidence(resize_tc_cfg.clone()).unwrap();
    let mut eng_same_res = stretch().with_temporal_confidence(resize_tc_cfg.clone()).unwrap();
    let mut eng_fresh_tc = stretch();
    for stream in [&mut eng_resize, &mut eng_same_res, &mut eng_fresh_tc] {
        stream.reset(&wide, 11).unwrap();
        stream.detect_next(&wide, None).unwrap();
    }
    eng_fresh_tc.set_temporal_confidence(Some(resize_tc_cfg)).unwrap();
    let (res2, fresh2, same2) = (
        eng_resize.detect_next(&wide_big, None).unwrap(),
        eng_fresh_tc.detect_next(&wide_big, None).unwrap(),
        eng_same_res.detect_next(&wide, None).unwrap(),
    );
    assert!(!res2.detections.is_empty() && res2.detections[0].score > same2.detections[0].score + 0.05);
    assert_same_dets(&res2.detections, &fresh2.detections);
    assert_same_dets(
        &eng_resize.detect_next(&wide_big, None).unwrap().detections,
        &eng_fresh_tc.detect_next(&wide_big, None).unwrap().detections,
    );
}
