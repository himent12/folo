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

#[test]
fn config_defaults_recommended_serde_and_validation() {
    let def = TemporalConfidenceConfig::default();
    assert!(!def.enabled);
    assert_eq!(def.prior_decay, 0.30);
    assert_eq!(def.obs_weight, 1.0);
    assert_eq!(def.continuity_gain, 0.70);
    assert_eq!(def.base_radius_frac, 0.06);
    assert_eq!(def.gap_radius_frac, 0.035);
    assert_eq!(def.min_assoc_conf, 0.05);
    assert_eq!(def.assoc_cost_score_weight, 0.35);
    assert_eq!(def.spawn_conf, 0.15);
    assert_eq!(def.max_coast_frames, 4);
    assert_eq!(def.miss_decay, 0.70);
    assert_eq!(def.miss_penalty, 0.50);
    assert_eq!(def.velocity_ema, 0.60);
    assert_eq!(def.velocity_damping, 0.85);
    assert_eq!(def.min_confirm_hits, 2);
    assert_eq!(def.strong_confirm_score, 0.72);
    assert_eq!(def.tentative_penalty, 0.80);
    assert_eq!(def.stationary_radius_frac, 0.006);
    assert_eq!(def.stationary_window, 45);
    assert_eq!(def.stationary_grace, 2);
    assert_eq!(def.stationary_penalty_per_repeat, 1.20);
    assert_eq!(def.stationary_penalty_cap, 6.0);
    assert_eq!(def.stationary_record_conf, 0.10);
    assert!(def.require_motion_for_boost);
    assert_eq!(def.stationary_max_area_frac, Some(0.0005));
    assert_eq!(def.max_area_frac, None);
    assert_eq!(def.target_classes, None);
    assert_eq!(def.log_odds_clamp, 6.0);
    assert_eq!(def.max_tracks, 64);
    def.validate().unwrap();

    let rec = TemporalConfidenceConfig::recommended();
    assert!(rec.enabled);
    assert_eq!(rec.clone().with_enabled(false), def);
    rec.validate().unwrap();

    let partial: TemporalConfidenceConfig = serde_json::from_str(r#"{"enabled":true}"#).unwrap();
    assert_eq!(partial, rec);
    let rt: TemporalConfidenceConfig = serde_json::from_str(&serde_json::to_string(&rec).unwrap()).unwrap();
    assert_eq!(rt, rec);

    for bad in [
        def.clone().with_prior_decay(-0.01),
        def.clone().with_prior_decay(1.01),
        def.clone().with_prior_decay(f32::NAN),
        def.clone().with_obs_weight(0.0),
        def.clone().with_obs_weight(-1.0),
        def.clone().with_obs_weight(f32::INFINITY),
        def.clone().with_continuity_gain(-0.1),
        def.clone().with_continuity_gain(f32::NAN),
        def.clone().with_base_radius_frac(0.0),
        def.clone().with_base_radius_frac(1.01),
        def.clone().with_gap_radius_frac(-0.01),
        def.clone().with_gap_radius_frac(1.1),
        def.clone().with_min_assoc_conf(-0.01),
        def.clone().with_min_assoc_conf(1.1),
        def.clone().with_assoc_cost_score_weight(-0.1),
        def.clone().with_assoc_cost_score_weight(f32::NAN),
        def.clone().with_spawn_conf(-0.01),
        def.clone().with_spawn_conf(1.1),
        def.clone().with_miss_decay(-0.1),
        def.clone().with_miss_decay(1.1),
        def.clone().with_miss_penalty(-0.01),
        def.clone().with_velocity_ema(0.0),
        def.clone().with_velocity_ema(1.1),
        def.clone().with_velocity_damping(-0.1),
        def.clone().with_velocity_damping(1.1),
        def.clone().with_min_confirm_hits(0),
        def.clone().with_strong_confirm_score(-0.01),
        def.clone().with_strong_confirm_score(1.01),
        def.clone().with_tentative_penalty(-0.01),
        def.clone().with_stationary_radius_frac(-0.001),
        def.clone().with_stationary_radius_frac(0.51),
        def.clone().with_stationary_window(MAX_STATIONARY_WINDOW + 1),
        def.clone().with_stationary_penalty_per_repeat(-0.1),
        def.clone().with_stationary_penalty_cap(-0.1),
        def.clone().with_stationary_record_conf(-0.1),
        def.clone().with_stationary_record_conf(1.1),
        def.clone().with_stationary_max_area_frac(Some(0.0)),
        def.clone().with_stationary_max_area_frac(Some(1.01)),
        def.clone().with_stationary_max_area_frac(Some(f32::NAN)),
        def.clone().with_max_area_frac(Some(0.0)),
        def.clone().with_max_area_frac(Some(1.01)),
        def.clone().with_max_area_frac(Some(f32::NAN)),
        def.clone().with_log_odds_clamp(0.0),
        def.clone().with_log_odds_clamp(MAX_LOG_ODDS_CLAMP + 0.1),
        def.clone().with_max_tracks(0),
    ] {
        assert!(bad.validate().is_err(), "expected invalid config to fail: {bad:?}");
        assert!(TemporalConfidenceFilter::new(bad).is_err());
    }
}

#[test]
fn strict_causality_invariance_under_arbitrary_future_mutations() {
    let wh = [1920u32, 1080u32];
    // Build a 40-frame stream with a moving target, a stationary distractor, and an occlusion gap.
    let mut prefix: Vec<Vec<Detection>> = Vec::with_capacity(20);
    for t in 0..20usize {
        let mut frame = vec![det_center(300.0, 240.0, 20.0, 20.0, 0, 0.72)];
        // Occlusion gap on frames 11..=12; weak frames on 8..=9 and 13.
        if !(11..=12).contains(&t) {
            let score = match t {
                8 | 9 | 13 => 0.16,
                _ => 0.78,
            };
            let cx = 120.0 + 36.0 * (t as f32);
            let cy = 500.0 + 4.0 * (t as f32);
            frame.push(det_center(cx, cy, 18.0, 18.0, 0, score));
        }
        prefix.push(frame);
    }

    // Two wildly different futures for frames 20..40.
    let mut future_a: Vec<Vec<Detection>> = Vec::with_capacity(20);
    let mut future_b: Vec<Vec<Detection>> = Vec::with_capacity(20);
    for k in 0..20usize {
        let t = 20 + k;
        future_a.push(vec![
            det_center(300.0, 240.0, 20.0, 20.0, 0, 0.99),
            det_center(120.0 + 36.0 * (t as f32), 500.0 + 4.0 * (t as f32), 18.0, 18.0, 0, 0.99),
            det_center(1500.0 - 25.0 * (k as f32), 200.0, 24.0, 24.0, 1, 0.95),
        ]);
        future_b.push(if k % 3 == 0 {
            Vec::new()
        } else {
            vec![det_center(900.0, 900.0, 40.0, 40.0, 2, 0.99)]
        });
    }

    let run_stream = |mut frames: Vec<Vec<Detection>>| -> Vec<(Vec<DetBits>, ConfidenceFilterStats)> {
        let mut filter = TemporalConfidenceFilter::new(TemporalConfidenceConfig::recommended()).unwrap();
        frames
            .iter_mut()
            .map(|dets| {
                let stats = filter.update(dets, wh).unwrap();
                let bits = dets.iter().map(det_bits).collect();
                (bits, stats)
            })
            .collect()
    };

    let mut stream_a = prefix.clone();
    stream_a.extend(future_a);
    let mut stream_b = prefix;
    stream_b.extend(future_b);

    let out_a = run_stream(stream_a);
    let out_b = run_stream(stream_b);
    assert_eq!(out_a.len(), 40);
    assert_eq!(out_b.len(), 40);
    for t in 0..20 {
        assert_eq!(out_a[t], out_b[t], "prefix frame {t} must be bit-identical regardless of future");
    }
}

#[test]
fn stationary_distractor_suppressed_while_moving_target_retains_weak_frames() {
    let wh = [1920u32, 1080u32];
    let cfg = TemporalConfidenceConfig::recommended();
    let grace = cfg.stationary_grace;
    let mut filter = TemporalConfidenceFilter::new(cfg).unwrap();

    let mut decoy_scores = Vec::with_capacity(15);
    let mut moving_scores = Vec::with_capacity(15);

    for t in 0..15usize {
        let move_cx = 160.0 + 40.0 * (t as f32);
        let move_cy = 520.0;
        let move_raw = if t == 8 || t == 9 { 0.15 } else { 0.75 };
        let decoy = det_center(1700.0, 200.0, 18.0, 18.0, 0, 0.75);
        let moving = det_center(move_cx, move_cy, 18.0, 18.0, 0, move_raw);
        let mut dets = vec![decoy, moving];
        let stats = filter.update(&mut dets, wh).unwrap();
        assert_eq!(stats.frames_seen, (t + 1) as u64);
        assert_eq!(stats.detections_in, 2);
        assert_eq!(stats.detections_scored, 2);

        let d_score =
            dets.iter().find(|d| (d.bbox.center().0 - 1700.0).abs() < 1.0).expect("decoy present").score;
        let m_score = dets
            .iter()
            .find(|d| (d.bbox.center().0 - move_cx).abs() < 1.0)
            .expect("moving target present")
            .score;
        decoy_scores.push(d_score);
        moving_scores.push(m_score);
    }

    // After stationary_grace frames, stationary penalty ramps rapidly and drops well below 0.25.
    assert!(
        decoy_scores[grace + 1] < decoy_scores[grace],
        "expected stationary decoy to start dropping after grace ({grace}): {decoy_scores:?}"
    );
    for (t, &s) in decoy_scores.iter().enumerate().skip(grace + 3) {
        assert!(s < 0.25, "frame {t}: expected stationary decoy score < 0.25, got {s} ({decoy_scores:?})");
    }
    assert!(
        *decoy_scores.last().unwrap() < 0.05,
        "final stationary decoy should be heavily suppressed: {decoy_scores:?}"
    );

    // Moving target maintains lifted filtered confidence across both weak frames (8 and 9).
    assert!(
        moving_scores[8] > 0.35,
        "frame 8: expected moving target score > 0.35 on weak raw=0.15 frame, got {}",
        moving_scores[8]
    );
    assert!(
        moving_scores[9] > 0.25,
        "frame 9: expected moving target score > 0.25 on second consecutive raw=0.15 frame, got {}",
        moving_scores[9]
    );
}

#[test]
fn motion_gate_blocks_stationary_boost_and_min_assoc_blocks_clutter_hijack() {
    let wh = [3840u32, 2160u32];
    let mut filter = TemporalConfidenceFilter::new(TemporalConfidenceConfig::recommended()).unwrap();

    // 1. A small stationary FP at raw=0.35 must NOT get continuity-boosted above raw=0.35 during
    //    stationary_grace frames (zero displacement -> allow_boost = false).
    for t in 0..=2usize {
        let mut dets = vec![det_center(500.0, 500.0, 20.0, 20.0, 1, 0.35)];
        let _ = filter.update(&mut dets, wh).unwrap();
        assert!(
            dets[0].score <= 0.351,
            "frame {t}: zero-displacement small FP must not be continuity-boosted above 0.35, got {}",
            dets[0].score
        );
    }

    // 2. A sub-threshold 0.002 clutter box sitting closer to a moving track's predicted center
    //    must NOT steal association from the real 0.80 detection inside the same kinematic gate.
    filter.reset();
    let mut f0 = vec![det_center(1000.0, 900.0, 20.0, 20.0, 1, 0.80)];
    let _ = filter.update(&mut f0, wh).unwrap();
    let mut f1 = vec![
        det_center(1005.0, 900.0, 20.0, 20.0, 1, 0.002), // closer, sub-threshold clutter
        det_center(1080.0, 900.0, 20.0, 20.0, 1, 0.80),  // real moving target (+80 px)
    ];
    let s1 = filter.update(&mut f1, wh).unwrap();
    assert_eq!(s1.matched_tracks, 1);
    let real_det = f1.iter().find(|d| (d.bbox.center().0 - 1080.0).abs() < 1.0).unwrap();
    let junk_det = f1.iter().find(|d| (d.bbox.center().0 - 1005.0).abs() < 1.0).unwrap();
    assert!(
        real_det.score > 0.85,
        "real moving target should match track and lift above 0.85, got {}",
        real_det.score
    );
    assert!(junk_det.score < 0.01, "sub-threshold clutter must not hijack track, got {}", junk_det.score);

    // 3. Filter-wide max_area_frac leaves larger objects completely untouched (bit-identical) while
    //    filtering tiny objects in the same frame.
    let mut area_filter = TemporalConfidenceFilter::new(
        TemporalConfidenceConfig::recommended().with_max_area_frac(Some(0.0005)),
    )
    .unwrap();
    for _ in 0..8 {
        // Player-sized 80x160 = 12,800 px^2 (~0.00154 > 0.0005) vs tiny 20x20 = 400 px^2 (~0.000048)
        let mut dets = vec![
            det_center(1800.0, 1000.0, 80.0, 160.0, 0, 0.62),
            det_center(2200.0, 900.0, 20.0, 20.0, 1, 0.70),
        ];
        let stats = area_filter.update(&mut dets, wh).unwrap();
        assert_eq!(stats.detections_scored, 1);
        let player = dets.iter().find(|d| d.class == 0).unwrap();
        assert_eq!(
            player.score.to_bits(),
            0.62f32.to_bits(),
            "object above max_area_frac must stay untouched"
        );
    }
}

#[test]
fn large_stationary_object_exempt_by_area_gate() {
    let wh = [1920u32, 1080u32]; // area = 2,073,600 px^2; 0.05% default gate = 1,036.8 px^2
    let cfg = TemporalConfidenceConfig::recommended();
    let mut filter = TemporalConfidenceFilter::new(cfg).unwrap();

    // Boundary check around default `stationary_max_area_frac = Some(0.0005)` (1,036.8 px^2):
    // 40x40 = 1,600 px^2 (0.077% > 0.05%) stays exempt; 30x30 = 900 px^2 (0.043% <= 0.05%) is penalized.
    for t in 0..12usize {
        let mut dets = vec![
            det_center(500.0, 500.0, 40.0, 40.0, 0, 0.78),
            det_center(1200.0, 500.0, 30.0, 30.0, 0, 0.78),
        ];
        let stats = filter.update(&mut dets, wh).unwrap();
        let big = dets.iter().find(|d| (d.bbox.x2 - d.bbox.x1) > 35.0).unwrap();
        let small = dets.iter().find(|d| (d.bbox.x2 - d.bbox.x1) < 35.0).unwrap();
        assert!(big.score >= 0.75, "frame {t}: object above 0.05% gate must stay exempt, got {}", big.score);
        if t >= 6 {
            assert!(stats.stationary_penalized == 1 && small.score < 0.25);
        }
    }

    // Class exclusion via target_classes: excluded class passes through completely untouched.
    let cfg_cls = TemporalConfidenceConfig::recommended().with_target_classes(Some(vec![1]));
    let mut filter_cls = TemporalConfidenceFilter::new(cfg_cls).unwrap();
    for t in 0..30usize {
        let mut dets = vec![
            det_center(400.0, 400.0, 16.0, 16.0, 0, 0.63), // excluded class 0
            det_center(900.0, 400.0, 16.0, 16.0, 1, 0.75), // target class 1 (small stationary)
        ];
        let stats = filter_cls.update(&mut dets, wh).unwrap();
        assert_eq!(stats.detections_in, 2);
        assert_eq!(stats.detections_scored, 1);
        let c0 = dets.iter().find(|d| d.class == 0).unwrap();
        assert_eq!(
            c0.score.to_bits(),
            0.63f32.to_bits(),
            "frame {t}: excluded class score must be untouched"
        );
        let c1 = dets.iter().find(|d| d.class == 1).unwrap();
        if t >= 10 {
            assert!(c1.score < 0.25, "frame {t}: targeted small stationary decoy must be suppressed");
        }
    }
}

#[test]
fn scene_cut_and_resolution_change_reset_cleanly() {
    let cfg = TemporalConfidenceConfig::recommended();
    let mut filter = TemporalConfidenceFilter::new(cfg.clone()).unwrap();
    let wh_a = [1280u32, 720u32];
    let wh_b = [1920u32, 1080u32];

    // Warm up filter with 12 frames of stationary + moving detections at 1280x720.
    for t in 0..12usize {
        let mut dets = vec![
            det_center(200.0, 200.0, 14.0, 14.0, 0, 0.75),
            det_center(100.0 + 30.0 * (t as f32), 400.0, 14.0, 14.0, 0, 0.70),
        ];
        let _ = filter.update(&mut dets, wh_a).unwrap();
    }
    assert!(!filter.active_predictions().is_empty());

    // 1. Explicit reset() must match a brand-new filter bit-for-bit on subsequent frames.
    filter.reset();
    assert!(filter.active_predictions().is_empty());
    let mut fresh_after_reset = TemporalConfidenceFilter::new(cfg.clone()).unwrap();
    for t in 0..6usize {
        let frame = vec![
            det_center(200.0, 200.0, 14.0, 14.0, 0, 0.75),
            det_center(300.0 + 25.0 * (t as f32), 350.0, 16.0, 16.0, 0, 0.65),
        ];
        let mut d_a = frame.clone();
        let mut d_b = frame;
        let s_a = filter.update(&mut d_a, wh_a).unwrap();
        let s_b = fresh_after_reset.update(&mut d_b, wh_a).unwrap();
        assert_eq!(s_a, s_b);
        assert_eq!(
            d_a.iter().map(det_bits).collect::<Vec<_>>(),
            d_b.iter().map(det_bits).collect::<Vec<_>>()
        );
        assert_eq!(filter.active_predictions(), fresh_after_reset.active_predictions());
    }

    // 2. Resolution change (1280x720 -> 1920x1080) must wipe history and match a fresh filter bit-for-bit.
    let mut fresh_after_resize = TemporalConfidenceFilter::new(cfg).unwrap();
    for t in 0..6usize {
        let frame = vec![
            det_center(200.0, 200.0, 14.0, 14.0, 0, 0.75),
            det_center(600.0 + 40.0 * (t as f32), 500.0, 18.0, 18.0, 0, 0.68),
        ];
        let mut d_a = frame.clone();
        let mut d_b = frame;
        let s_a = filter.update(&mut d_a, wh_b).unwrap();
        let s_b = fresh_after_resize.update(&mut d_b, wh_b).unwrap();
        assert_eq!(s_a, s_b);
        assert_eq!(
            d_a.iter().map(det_bits).collect::<Vec<_>>(),
            d_b.iter().map(det_bits).collect::<Vec<_>>()
        );
        assert_eq!(filter.active_predictions(), fresh_after_resize.active_predictions());
    }
}

#[test]
fn invalid_input_is_atomic_and_order_deterministic() {
    let wh = [640u32, 480u32];
    let cfg = TemporalConfidenceConfig::recommended();
    let mut filter = TemporalConfidenceFilter::new(cfg.clone()).unwrap();

    // Seed one valid frame so state is non-empty.
    let mut seed_frame = vec![det_center(120.0, 200.0, 16.0, 16.0, 0, 0.80)];
    let s0 = filter.update(&mut seed_frame, wh).unwrap();
    assert_eq!(s0.frames_seen, 1);
    let preds_before = filter.active_predictions();

    // Invalid inputs must return Err without mutating `detections` OR filter state.
    let good = det_center(140.0, 200.0, 16.0, 16.0, 0, 0.65);
    let bad_cases = [
        (wh, vec![good, det_center(200.0, 200.0, 10.0, 10.0, 0, f32::NAN)]),
        (wh, vec![good, det_center(200.0, 200.0, 10.0, 10.0, 0, -0.01)]),
        (wh, vec![good, det_center(200.0, 200.0, 10.0, 10.0, 0, 1.01)]),
        (wh, vec![good, Detection { bbox: Xyxy::new(f32::INFINITY, 0.0, 10.0, 10.0), score: 0.5, class: 0 }]),
        (wh, vec![good, Detection { bbox: Xyxy::new(20.0, 10.0, 10.0, 30.0), score: 0.5, class: 0 }]),
        (wh, vec![good, Detection { bbox: Xyxy::new(10.0, 40.0, 20.0, 30.0), score: 0.5, class: 0 }]),
        ([0, 480], vec![good]),
        ([640, 0], vec![good]),
    ];
    for (dims, orig) in bad_cases {
        let mut buf = orig.clone();
        assert!(filter.update(&mut buf, dims).is_err(), "expected Err for dims={dims:?} buf={orig:?}");
        assert_eq!(
            buf.iter().map(det_bits).collect::<Vec<_>>(),
            orig.iter().map(det_bits).collect::<Vec<_>>(),
            "failed update must not mutate detection slice"
        );
        assert_eq!(filter.active_predictions(), preds_before);
    }

    // Disabled filter leaves detections untouched (bit-identical) while still rejecting invalid inputs.
    let mut disabled = TemporalConfidenceFilter::new(TemporalConfidenceConfig::default()).unwrap();
    let orig_disabled =
        vec![det_center(50.0, 50.0, 10.0, 10.0, 1, 0.30), det_center(90.0, 90.0, 10.0, 10.0, 0, 0.80)];
    let mut dis_buf = orig_disabled.clone();
    let dis_stats = disabled.update(&mut dis_buf, wh).unwrap();
    assert_eq!(dis_stats.frames_seen, 0);
    assert_eq!(dis_stats.detections_in, 2);
    assert_eq!(dis_stats.detections_scored, 0);
    assert_eq!(
        dis_buf.iter().map(det_bits).collect::<Vec<_>>(),
        orig_disabled.iter().map(det_bits).collect::<Vec<_>>()
    );
    assert!(disabled.update(&mut [det_center(10.0, 10.0, 4.0, 4.0, 0, f32::NAN)], wh).is_err());

    // Permutation invariance across multi-frame streams (including ties and spawns).
    let mut f_fwd = TemporalConfidenceFilter::new(cfg.clone()).unwrap();
    let mut f_rev = TemporalConfidenceFilter::new(cfg).unwrap();
    for t in 0..8usize {
        let items = vec![
            det_center(80.0 + 18.0 * (t as f32), 100.0, 12.0, 12.0, 0, 0.60),
            det_center(500.0 - 15.0 * (t as f32), 240.0, 12.0, 12.0, 0, 0.60),
            det_center(320.0, 320.0, 10.0, 10.0, 0, 0.70),
            det_center(200.0 + 12.0 * (t as f32), 400.0, 14.0, 14.0, 1, 0.55),
        ];
        let mut a = items.clone();
        let mut b = items;
        b.reverse();
        let sa = f_fwd.update(&mut a, wh).unwrap();
        let sb = f_rev.update(&mut b, wh).unwrap();
        assert_eq!(sa, sb, "frame {t}: stats must be invariant to detection order");
        assert_eq!(
            a.iter().map(det_bits).collect::<Vec<_>>(),
            b.iter().map(det_bits).collect::<Vec<_>>(),
            "frame {t}: outputs must be bit-identical under input permutation"
        );
        assert_eq!(
            f_fwd.active_predictions(),
            f_rev.active_predictions(),
            "frame {t}: active_predictions must be invariant to input permutation"
        );
    }
}

#[test]
fn active_predictions_tracks_confirmed_moving_targets_only() {
    let wh = [1920u32, 1080u32];
    let mut filter = TemporalConfidenceFilter::new(TemporalConfidenceConfig::recommended()).unwrap();

    // Run 10 frames with:
    // - moving target class 0 at (+30, +10) px/frame
    // - stationary decoy class 0 at (1500, 300)
    // - single-frame weak unconfirmed blip class 1 on frame 9 (raw=0.30 < strong_confirm_score)
    for t in 0..10usize {
        let mut dets = vec![
            det_center(200.0 + 30.0 * (t as f32), 100.0 + 10.0 * (t as f32), 16.0, 16.0, 0, 0.75),
            det_center(1500.0, 300.0, 16.0, 16.0, 0, 0.80),
        ];
        if t == 9 {
            dets.push(det_center(800.0, 800.0, 16.0, 16.0, 1, 0.30));
        }
        let _ = filter.update(&mut dets, wh).unwrap();
    }

    let preds = filter.active_predictions();
    assert_eq!(preds.len(), 1, "only confirmed moving target should appear in active_predictions: {preds:?}");
    let p = preds[0];
    assert_eq!(p.class_id, 0);
    assert!(p.confirmed);
    assert_eq!(p.missed_frames, 0);
    assert!(p.confidence > 0.80, "expected high track confidence, got {}", p.confidence);

    // Last observed center at t=9 was (200 + 270, 100 + 90) = (470, 190); velocity converged to (30, 10).
    let expected_cx = 470.0 + 30.0;
    let expected_cy = 190.0 + 10.0;
    assert!(
        (p.predicted_center_px[0] - expected_cx).abs() < 1.5
            && (p.predicted_center_px[1] - expected_cy).abs() < 1.5,
        "expected 1-step predicted center near ({expected_cx}, {expected_cy}), got {:?}",
        p.predicted_center_px
    );

    // One occluded frame coasts the confirmed moving target and advances missed_frames to 1.
    let _ = filter.update(&mut [], wh).unwrap();
    let coast = filter.active_predictions();
    assert_eq!(coast.len(), 1);
    assert_eq!(coast[0].track_id, p.track_id);
    assert_eq!(coast[0].missed_frames, 1);
    assert!(coast[0].predicted_center_px[0] > expected_cx);
}

#[test]
fn max_tracks_eviction_prefers_retaining_active_high_confidence_tracks() {
    let wh = [1000u32, 1000u32];
    let cfg = TemporalConfidenceConfig::recommended().with_max_tracks(2);
    let mut filter = TemporalConfidenceFilter::new(cfg).unwrap();

    // Frame 0: spawn two tracks (A strong, B weaker).
    let mut f0 =
        vec![det_center(100.0, 100.0, 14.0, 14.0, 0, 0.90), det_center(500.0, 500.0, 14.0, 14.0, 0, 0.40)];
    let s0 = filter.update(&mut f0, wh).unwrap();
    assert_eq!(s0.active_tracks, 2);

    // Frame 1: A moves and matches; B misses (gap=1); C spawns (gap=0). Cap=2 must evict coasting B.
    let mut f1 =
        vec![det_center(130.0, 100.0, 14.0, 14.0, 0, 0.90), det_center(800.0, 800.0, 14.0, 14.0, 0, 0.85)];
    let s1 = filter.update(&mut f1, wh).unwrap();
    assert_eq!(s1.active_tracks, 2);
    // Only A has shown frame-to-frame motion so far; C stays out of `active_predictions` until it moves.
    let preds1 = filter.active_predictions();
    assert_eq!(preds1.len(), 1);
    assert_eq!(preds1[0].missed_frames, 0);

    // Frame 2: both A and C move -> both appear in `active_predictions` (proving B was evicted and C kept).
    let mut f2 =
        vec![det_center(160.0, 100.0, 14.0, 14.0, 0, 0.90), det_center(830.0, 800.0, 14.0, 14.0, 0, 0.85)];
    let s2 = filter.update(&mut f2, wh).unwrap();
    assert_eq!(s2.active_tracks, 2);
    let preds2 = filter.active_predictions();
    assert_eq!(preds2.len(), 2);
    assert!(preds2.iter().all(|p| p.missed_frames == 0));
}

#[test]
fn motion_gated_predictions_oscillating_target_retirement_guard_and_damping() {
    let wh4k = [3840u32, 2160u32];

    // 1. Single-frame / repeated zero-velocity high-confidence boxes (both small and large) must
    //    never enter `active_predictions()` before demonstrating motion (`d_pos > stat_radius`).
    let mut stat_f = TemporalConfidenceFilter::new(TemporalConfidenceConfig::recommended()).unwrap();
    for _ in 0..4 {
        let mut dets = vec![
            det_center(600.0, 600.0, 20.0, 20.0, 0, 0.95),
            det_center(1800.0, 1000.0, 200.0, 200.0, 1, 0.95),
        ];
        let _ = stat_f.update(&mut dets, wh4k).unwrap();
        assert!(
            stat_f.active_predictions().is_empty(),
            "zero-displacement stationary objects must never reserve motion prediction hints"
        );
    }

    // 2. Oscillating & zigzagging small targets moving > ~23 px every frame on 4K across nearby
    //    or repeated x coordinates must NOT populate stationary history, get penalized, or retire.
    let seqs: [&[f32]; 2] = [
        &[1000.0, 1040.0, 1080.0, 1040.0, 1000.0, 1040.0, 1080.0, 1040.0],
        &[1000.0, 1040.0, 1080.0, 1040.0, 1100.0, 1060.0],
    ];
    for xs in seqs {
        let mut osc_f = TemporalConfidenceFilter::new(TemporalConfidenceConfig::recommended()).unwrap();
        let mut last_score = 0.0f32;
        for (t, &x) in xs.iter().enumerate() {
            let mut dets = vec![det_center(x, 800.0, 20.0, 20.0, 1, 0.60)];
            let stats = osc_f.update(&mut dets, wh4k).unwrap();
            last_score = dets[0].score;
            if t >= 1 {
                assert_eq!(stats.stationary_penalized, 0, "frame {t}: moving revisit must not be penalized");
                assert_eq!(osc_f.active_predictions().len(), 1, "frame {t}: moving track must stay alive");
            }
        }
        assert!(last_score >= 0.60, "moving target score dropped unexpectedly: {last_score}");
    }

    // 3. Stationary distractor at `repeats == grace + 1` (frame 3) within kinematic gate (~230 px)
    //    of an occluded confirmed moving track must NOT match and retire the moving track.
    let mut guard_f = TemporalConfidenceFilter::new(TemporalConfidenceConfig::recommended()).unwrap();
    let mov_xs = [820.0f32, 880.0, 940.0];
    for &mx in &mov_xs {
        let mut dets = vec![
            det_center(mx, 800.0, 20.0, 20.0, 1, 0.70),
            det_center(1000.0, 800.0, 20.0, 20.0, 1, 0.70), // stationary distractor
        ];
        let _ = guard_f.update(&mut dets, wh4k).unwrap();
    }
    assert_eq!(guard_f.active_predictions().len(), 1);
    let moving_id = guard_f.active_predictions()[0].track_id;
    // Frame 3: moving ball is briefly occluded; only the stationary distractor at x=1000 (`repeats=3`)
    // is present (60 px away from moving track at x=940, well inside the 230 px gate).
    let mut f3 = vec![det_center(1000.0, 800.0, 20.0, 20.0, 1, 0.70)];
    let _ = guard_f.update(&mut f3, wh4k).unwrap();
    let after_occ = guard_f.active_predictions();
    assert_eq!(after_occ.len(), 1, "moving track must coast rather than be retired by nearby distractor");
    assert_eq!(after_occ[0].track_id, moving_id);
    assert_eq!(after_occ[0].missed_frames, 1);

    // 4. `min_confirm_hits == 1` with `require_motion_for_boost = false` confirms immediately on frame 0.
    let cfg_1hit =
        TemporalConfidenceConfig::recommended().with_min_confirm_hits(1).with_require_motion_for_boost(false);
    let mut f_1hit = TemporalConfidenceFilter::new(cfg_1hit).unwrap();
    let mut d0 = vec![det_center(300.0, 300.0, 20.0, 20.0, 0, 0.40)];
    let _ = f_1hit.update(&mut d0, wh4k).unwrap();
    assert!(
        (d0[0].score - 0.40).abs() < 1e-4,
        "min_confirm_hits=1 with require_motion_for_boost=false must omit tentative_penalty, got {}",
        d0[0].score
    );

    // 5. Monotonic coasting prediction for `velocity_damping = 0.4` and `0.0` (must never reverse).
    for damp in [0.4f32, 0.0f32] {
        let mut df = TemporalConfidenceFilter::new(
            TemporalConfidenceConfig::recommended().with_velocity_damping(damp).with_max_coast_frames(4),
        )
        .unwrap();
        let _ = df.update(&mut [det_center(200.0, 400.0, 20.0, 20.0, 0, 0.80)], wh4k).unwrap();
        let _ = df.update(&mut [det_center(260.0, 400.0, 20.0, 20.0, 0, 0.80)], wh4k).unwrap();
        let mut prev_x = df.active_predictions()[0].predicted_center_px[0];
        for gap in 1..=3 {
            let _ = df.update(&mut [], wh4k).unwrap();
            let cur_x = df.active_predictions()[0].predicted_center_px[0];
            assert!(
                cur_x >= prev_x - 1e-4,
                "damp={damp} gap={gap}: predicted center reversed from {prev_x} to {cur_x}"
            );
            prev_x = cur_x;
        }
    }

    // 6. `is_eligible_detection` rejects non-finite and inverted boxes even when `max_area_frac == None`.
    assert!(stat_f.is_eligible_detection(&det_center(100.0, 100.0, 20.0, 20.0, 0, 0.5), wh4k));
    assert!(!stat_f.is_eligible_detection(
        &Detection { bbox: Xyxy::new(f32::NAN, 0.0, 10.0, 10.0), score: 0.5, class: 0 },
        wh4k
    ));
    assert!(!stat_f.is_eligible_detection(
        &Detection { bbox: Xyxy::new(20.0, 0.0, 10.0, 10.0), score: 0.5, class: 0 },
        wh4k
    ));

    // 7. Flickering established stationary distractor (frames 0..=3 present at x=1000, frame 4
    //    omitted, frame 5 returns) must NOT hijack or waive penalties for a nearby occluded
    //    moving track (700 -> 760 -> 820 -> 880 -> 940 -> occluded).
    let mut flick_f = TemporalConfidenceFilter::new(TemporalConfidenceConfig::recommended()).unwrap();
    let track_xs = [700.0f32, 760.0, 820.0, 880.0, 940.0];
    for (t, &mx) in track_xs.iter().enumerate() {
        let mut dets = vec![det_center(mx, 800.0, 20.0, 20.0, 1, 0.70)];
        if t <= 3 {
            dets.push(det_center(1000.0, 800.0, 20.0, 20.0, 1, 0.70));
        }
        let _ = flick_f.update(&mut dets, wh4k).unwrap();
    }
    let before_flick = flick_f.active_predictions();
    assert_eq!(before_flick.len(), 1);
    let moving_track_id = before_flick[0].track_id;
    // Frame 5: moving target occluded, established stationary distractor returns at x=1000 (right
    // on the predicted center 940 + 60 = 1000).
    let mut f5 = vec![det_center(1000.0, 800.0, 20.0, 20.0, 1, 0.70)];
    let st5 = flick_f.update(&mut f5, wh4k).unwrap();
    assert_eq!(
        st5.matched_tracks, 0,
        "returning established stationary distractor must not hijack moving track"
    );
    assert_eq!(
        st5.stationary_penalized, 1,
        "returning established stationary distractor must still be penalized"
    );
    assert!(f5[0].score < 0.25, "returning distractor score should remain suppressed, got {}", f5[0].score);
    let after_flick = flick_f.active_predictions();
    assert_eq!(after_flick.len(), 1);
    assert_eq!(after_flick[0].track_id, moving_track_id);
    assert_eq!(after_flick[0].missed_frames, 1);

    // 7b. Stale stationary run (frames 0..=2 at x=1000, empty on frames 3..=7) must NOT suppress
    //     a moving target arriving through 820 -> 880 -> 940 -> 1000 on frames 5..=8.
    let mut stale_f = TemporalConfidenceFilter::new(TemporalConfidenceConfig::recommended()).unwrap();
    for _ in 0..3 {
        let _ = stale_f.update(&mut [det_center(1000.0, 800.0, 20.0, 20.0, 1, 0.70)], wh4k).unwrap();
    }
    for _ in 3..5 {
        let _ = stale_f.update(&mut [], wh4k).unwrap();
    }
    for &mx in &[820.0f32, 880.0, 940.0] {
        let _ = stale_f.update(&mut [det_center(mx, 800.0, 20.0, 20.0, 1, 0.70)], wh4k).unwrap();
    }
    let mut arrive = vec![det_center(1000.0, 800.0, 20.0, 20.0, 1, 0.70)];
    let st_arr = stale_f.update(&mut arrive, wh4k).unwrap();
    assert_eq!(st_arr.matched_tracks, 1, "moving ball must match through stale empty spot");
    assert_eq!(st_arr.stationary_penalized, 0, "stale empty spot must not penalize arriving ball");
    assert!(arrive[0].score >= 0.70, "arriving ball score dropped to {}", arrive[0].score);

    // 8. Explicit merge provenance (`detection_from_overview`) survives `BoxFusion::Vote` coordinate
    //    shifts, border clipping, and `TemporalConfidenceFilter::update_with_tags` reordering so
    //    `--conf` stays bound to overview clusters while `--crop-conf` stays bound to crop clusters.
    use crate::engine::adaptive_crop::{AdaptiveCropConfig, merge_full_and_crop_detections_with_origin};
    use folo_vision::fusion::BoxFusion;
    use folo_vision::tile::TileRect;

    let crop_rect = TileRect { x: 100, y: 100, width: 200, height: 200 };
    let ov_fused = Detection { bbox: Xyxy::new(150.0, 150.0, 180.0, 180.0), score: 0.65, class: 1 };
    let ov_border = Detection { bbox: Xyxy::new(-2.0, 10.0, 28.0, 40.0), score: 0.60, class: 0 };
    let crop_overlap = Detection { bbox: Xyxy::new(154.0, 150.0, 184.0, 180.0), score: 0.60, class: 1 };
    let crop_only = Detection { bbox: Xyxy::new(220.0, 220.0, 240.0, 240.0), score: 0.70, class: 1 };
    let mcfg = AdaptiveCropConfig { merge_fusion: BoxFusion::Vote, ..AdaptiveCropConfig::default() };
    let (mut merged, mut from_ov) = merge_full_and_crop_detections_with_origin(
        &[ov_fused, ov_border],
        &[(crop_rect, &[crop_overlap, crop_only])],
        [640, 480],
        &mcfg,
    );
    assert_eq!(merged.len(), 3);
    assert_eq!(from_ov.len(), 3);
    // Raw merged order: [crop_only (0.70, cls 1), ov_fused (0.65, cls 1), ov_border (0.60, cls 0)].
    assert_eq!(from_ov, vec![false, true, true]);
    // Confirm vote fusion actually shifted the overview box's x1 away from 150.0 while keeping provenance.
    let fused_idx = merged.iter().position(|d| d.bbox.x1 > 150.1 && d.bbox.x1 < 154.0).unwrap();
    assert!(from_ov[fused_idx], "Vote-fused overview+crop box must keep overview provenance");
    assert!(merged.iter().zip(&from_ov).any(|(d, &ov)| d.class == 0 && d.bbox.x1 == 0.0 && ov));
    assert!(merged.iter().zip(&from_ov).any(|(d, &ov)| d.bbox.x1 == 220.0 && !ov));

    // Scoping TC to class 1 drops class-1 tentative scores below unmanaged class-0 `ov_border` (0.60),
    // forcing a full 3-cycle `[2, 0, 1]` permutation inside `update_with_tags`.
    let mut tag_f = TemporalConfidenceFilter::new(
        TemporalConfidenceConfig::recommended().with_target_classes(Some(vec![1])),
    )
    .unwrap();
    // Atomic mismatch check leaves inputs unchanged.
    assert!(tag_f.update_with_tags(&mut merged, &mut [true], [640, 480]).is_err());
    let _ = tag_f.update_with_tags(&mut merged, &mut from_ov, [640, 480]).unwrap();
    assert_eq!(
        (merged[0].class, from_ov[0], merged[1].bbox.x1, from_ov[1], from_ov[2]),
        (0, true, 220.0, false, true),
        "3-cycle permutation in update_with_tags must keep tags aligned with reordered detections"
    );
    // With `--conf 0.25 --crop-conf 0.90`, both overview-origin boxes (fused & border-clipped)
    // survive while the crop-only box (`0.70` -> tentative ~0.512 < 0.90) is filtered out.
    let kept: Vec<_> =
        merged.iter().zip(&from_ov).filter(|(d, ov)| d.score >= if **ov { 0.25 } else { 0.90 }).collect();
    assert_eq!(
        kept.len(),
        2,
        "both overview-backed boxes must survive --conf 0.25 even with --crop-conf 0.90"
    );
    assert!(kept.iter().all(|(_, ov)| **ov));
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
    let f0 = make_img(1);
    let f1 = make_img(2);
    let f_dark = Image::new(32, 32, [10, 10, 10]);
    let f_bright = Image::new(32, 32, [245, 245, 245]);

    // 1. Default None vs disabled TemporalConfidenceConfig::default() must be bit-identical.
    let mut eng_none =
        TemporalDetectEngine::new(model.clone_weights().unwrap(), nms.clone(), DEFAULT_IOU_FUSION_ALPHA)
            .unwrap();
    let mut eng_dis =
        TemporalDetectEngine::new(model.clone_weights().unwrap(), nms.clone(), DEFAULT_IOU_FUSION_ALPHA)
            .unwrap()
            .with_temporal_confidence(TemporalConfidenceConfig::default())
            .unwrap();
    assert!(eng_none.temporal_confidence_config().is_none());
    assert!(eng_dis.temporal_confidence_config().is_some_and(|c| !c.enabled));

    let o0_none = eng_none.reset(&f0, 11).unwrap();
    let o0_dis = eng_dis.reset(&f0, 11).unwrap();
    assert!(!o0_none.detections.is_empty(), "boosted bias should emit candidate detections");
    assert_eq!(
        o0_none.detections.iter().map(det_bits).collect::<Vec<_>>(),
        o0_dis.detections.iter().map(det_bits).collect::<Vec<_>>()
    );
    let o1_none = eng_none.detect_next(&f1, None).unwrap();
    let o1_dis = eng_dis.detect_next(&f1, None).unwrap();
    assert_eq!(
        o1_none.detections.iter().map(det_bits).collect::<Vec<_>>(),
        o1_dis.detections.iter().map(det_bits).collect::<Vec<_>>()
    );
    assert!(eng_none.temporal_confidence_predictions().is_empty());
    assert!(eng_dis.temporal_confidence_predictions().is_empty());

    // 2. Enabled filter modifies scores causally, stays valid & descending, and resets cleanly on reset().
    let tc_cfg = TemporalConfidenceConfig::recommended();
    let mut eng_on =
        TemporalDetectEngine::new(model.clone_weights().unwrap(), nms.clone(), DEFAULT_IOU_FUSION_ALPHA)
            .unwrap()
            .with_temporal_confidence(tc_cfg.clone())
            .unwrap()
            .with_scene_cut_guard(SceneCutGuardConfig::recommended().with_min_shot_len(1))
            .unwrap();

    let a0 = eng_on.reset(&f_dark, 11).unwrap();
    assert!(!a0.detections.is_empty());
    assert!(a0.detections.iter().all(|d| d.score.is_finite() && (0.0..=1.0).contains(&d.score)));
    assert!(a0.detections.windows(2).all(|w| w[0].score >= w[1].score));
    let _ = eng_on.detect_next(&f_dark, None).unwrap();

    // 3. Hard scene cut (dark -> bright) must reset TemporalConfidenceFilter to match a fresh reset()
    //    engine bit-for-bit on the post-cut frame and following frame.
    let cut_out = eng_on.detect_next(&f_bright, None).unwrap();
    assert!(eng_on.last_scene_cut().is_some(), "dark -> bright must trigger scene cut");
    let post_cut_next = eng_on.detect_next(&f_bright, None).unwrap();

    let mut eng_fresh =
        TemporalDetectEngine::new(model.clone_weights().unwrap(), nms.clone(), DEFAULT_IOU_FUSION_ALPHA)
            .unwrap()
            .with_temporal_confidence(tc_cfg.clone())
            .unwrap();
    let fresh0 = eng_fresh.reset(&f_bright, 11).unwrap();
    let fresh1 = eng_fresh.detect_next(&f_bright, None).unwrap();
    assert_eq!(
        cut_out.detections.iter().map(det_bits).collect::<Vec<_>>(),
        fresh0.detections.iter().map(det_bits).collect::<Vec<_>>(),
        "scene cut must reset temporal confidence filter to match fresh reset()"
    );
    assert_eq!(
        post_cut_next.detections.iter().map(det_bits).collect::<Vec<_>>(),
        fresh1.detections.iter().map(det_bits).collect::<Vec<_>>(),
        "post-cut stream must match fresh stream bit-for-bit"
    );

    // 4. Explicit reset() matches fresh engine bit-for-bit, and set_temporal_confidence(None) disables cleanly.
    let re0 = eng_on.reset(&f_bright, 11).unwrap();
    assert_eq!(
        re0.detections.iter().map(det_bits).collect::<Vec<_>>(),
        fresh0.detections.iter().map(det_bits).collect::<Vec<_>>()
    );
    eng_on.set_temporal_confidence(None).unwrap();
    assert!(eng_on.temporal_confidence_config().is_none());
    assert!(eng_on.temporal_confidence_predictions().is_empty());
    let off0 = eng_on.reset(&f0, 11).unwrap();
    assert_eq!(
        off0.detections.iter().map(det_bits).collect::<Vec<_>>(),
        o0_none.detections.iter().map(det_bits).collect::<Vec<_>>()
    );

    // 5. Resizing policy parity (`Stretch` 96x64 -> 32x32 with `temporal_confidence = None`):
    //    `tracks` and `persistent_objects` stay bit-identical to a `Strict` 32x32 engine (model
    //    coordinates) while `detections` are unmapped to source 96x64 coordinates.
    let wide = Image::new(96, 64, [120, 160, 200]);
    let stretched_32 = folo_data::world::resize_frame(&wide, [32, 32], Default::default());
    let mut eng_stretch =
        TemporalDetectEngine::new(model.clone_weights().unwrap(), nms.clone(), DEFAULT_IOU_FUSION_ALPHA)
            .unwrap()
            .with_resize_policy(OmniResizePolicy::Stretch)
            .with_tracker(OmniTrackConfig::default())
            .unwrap()
            .with_persistence(TemporalPersistenceConfig::default())
            .unwrap();
    let mut eng_strict =
        TemporalDetectEngine::new(model.clone_weights().unwrap(), nms.clone(), DEFAULT_IOU_FUSION_ALPHA)
            .unwrap()
            .with_tracker(OmniTrackConfig::default())
            .unwrap()
            .with_persistence(TemporalPersistenceConfig::default())
            .unwrap();
    let s0 = eng_stretch.reset(&wide, 11).unwrap();
    let r0 = eng_strict.reset(&stretched_32, 11).unwrap();
    assert!(!s0.detections.is_empty() && !s0.tracks.is_empty() && !s0.persistent_objects.is_empty());
    assert!(
        s0.detections.iter().any(|d| d.bbox.x2 > 48.0 || d.bbox.y2 > 40.0),
        "expected unmapped detections to span 96x64 source frame"
    );
    assert_eq!(s0.tracks.len(), r0.tracks.len());
    for (a, b) in s0.tracks.iter().zip(&r0.tracks) {
        assert_eq!(
            (a.track_id, a.class_id, a.bbox.to_array().map(f32::to_bits), a.score.to_bits()),
            (b.track_id, b.class_id, b.bbox.to_array().map(f32::to_bits), b.score.to_bits()),
            "Stretch tracker output must stay bit-exact in 32x32 model coordinates"
        );
    }
    assert_eq!(s0.persistent_objects.len(), r0.persistent_objects.len());
    for (a, b) in s0.persistent_objects.iter().zip(&r0.persistent_objects) {
        assert_eq!(
            (a.slot_id, a.class_id, a.bbox.to_array().map(f32::to_bits), a.last_conf.to_bits()),
            (b.slot_id, b.class_id, b.bbox.to_array().map(f32::to_bits), b.last_conf.to_bits()),
            "Stretch persistence slot must stay bit-exact in 32x32 model coordinates"
        );
    }

    // 6. Standalone `TemporalDetectEngine` with `Stretch` and default disabled scene-cut guard must
    //    still reset `TemporalConfidenceFilter` when source input resolution changes (96x64 -> 192x128).
    let wide_big = Image::new(192, 128, [120, 160, 200]);
    let resize_tc_cfg = TemporalConfidenceConfig::recommended()
        .with_stationary_grace(0)
        .with_stationary_max_area_frac(None)
        .with_stationary_penalty_per_repeat(2.0);
    let mut eng_resize =
        TemporalDetectEngine::new(model.clone_weights().unwrap(), nms.clone(), DEFAULT_IOU_FUSION_ALPHA)
            .unwrap()
            .with_resize_policy(OmniResizePolicy::Stretch)
            .with_temporal_confidence(resize_tc_cfg.clone())
            .unwrap();
    let mut eng_same_res =
        TemporalDetectEngine::new(model.clone_weights().unwrap(), nms.clone(), DEFAULT_IOU_FUSION_ALPHA)
            .unwrap()
            .with_resize_policy(OmniResizePolicy::Stretch)
            .with_temporal_confidence(resize_tc_cfg.clone())
            .unwrap();
    let mut eng_fresh_tc =
        TemporalDetectEngine::new(model.clone_weights().unwrap(), nms, DEFAULT_IOU_FUSION_ALPHA)
            .unwrap()
            .with_resize_policy(OmniResizePolicy::Stretch);

    // Warm two 96x64 frames so stationary history is populated on `eng_resize` and `eng_same_res`,
    // while `eng_fresh_tc` runs identical world-model frames with TC disabled until the resize boundary.
    let _ = eng_resize.reset(&wide, 11).unwrap();
    let _ = eng_resize.detect_next(&wide, None).unwrap();
    let _ = eng_same_res.reset(&wide, 11).unwrap();
    let _ = eng_same_res.detect_next(&wide, None).unwrap();
    let _ = eng_fresh_tc.reset(&wide, 11).unwrap();
    let _ = eng_fresh_tc.detect_next(&wide, None).unwrap();
    eng_fresh_tc.set_temporal_confidence(Some(resize_tc_cfg)).unwrap();

    // Frame 2: `eng_resize` & `eng_fresh_tc` switch to 192x128 (cut_guard disabled); `eng_same_res` stays 96x64.
    let res2 = eng_resize.detect_next(&wide_big, None).unwrap();
    let fresh2 = eng_fresh_tc.detect_next(&wide_big, None).unwrap();
    let same2 = eng_same_res.detect_next(&wide, None).unwrap();
    assert!(!res2.detections.is_empty());
    assert_eq!(
        res2.detections.iter().map(det_bits).collect::<Vec<_>>(),
        fresh2.detections.iter().map(det_bits).collect::<Vec<_>>(),
        "96x64 -> 192x128 resize must reset TemporalConfidenceFilter even with cut_guard disabled"
    );
    assert!(
        res2.detections[0].score > same2.detections[0].score + 0.05,
        "non-resized stream should carry stationary penalty ({}) while resized stream reset ({})",
        same2.detections[0].score,
        res2.detections[0].score
    );
    // Frame 3: following 192x128 frame also stays bit-identical to the fresh filter.
    let res3 = eng_resize.detect_next(&wide_big, None).unwrap();
    let fresh3 = eng_fresh_tc.detect_next(&wide_big, None).unwrap();
    assert_eq!(
        res3.detections.iter().map(det_bits).collect::<Vec<_>>(),
        fresh3.detections.iter().map(det_bits).collect::<Vec<_>>()
    );
}
