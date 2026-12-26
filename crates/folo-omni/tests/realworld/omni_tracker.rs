//! Integration tests for world-prior-guided [`OmniTracker`] and its wiring into
//! [`TemporalDetectEngine`] and [`OmniReflexRunner`].

use crate::common::*;
use folo_omni::{OmniReflexRunner, OmniTrackConfig, OmniTracker, TemporalDetectEngine};
use folo_vision::nms::{Detection, NmsConfig};
use folo_vision::track::{ByteTracker, TrackConfig};

fn det(x: f32, y: f32, w: f32, h: f32, score: f32, class: u32) -> Detection {
    det_xyxy(x, y, x + w, y + h, score, class)
}

#[test]
fn nonlinear_bounce_behind_occluder_preserves_exact_track_id() {
    let true_x = [100.0f32, 112.0, 124.0, 136.0, 148.0, 160.0, 148.0, 136.0, 124.0, 112.0, 100.0];
    let occluded = [false, false, false, false, false, false, true, true, true, false, false];
    let base_cfg = TrackConfig { track_buffer: 10, ..TrackConfig::default() };
    let mut vanilla = ByteTracker::new(base_cfg.clone()).unwrap();
    let mut omni = OmniTracker::new(OmniTrackConfig {
        track: base_cfg,
        world_prior_trust: 0.75,
        prior_match_radius_norm: 0.25,
        emit_coasting: false,
        coast_max_age: 8,
    })
    .unwrap();

    let (mut vanilla_id0, mut omni_id0, mut vanilla_switches, mut omni_switches) = (None, None, 0u32, 0u32);
    for t in 0..true_x.len() {
        let obs = if occluded[t] { Vec::new() } else { vec![det(true_x[t], 100.0, 20.0, 20.0, 0.92, 0)] };
        let next_ant = if t + 1 < true_x.len() {
            vec![det(true_x[t + 1], 100.0, 20.0, 20.0, 0.90, 0)]
        } else {
            Vec::new()
        };
        let (v_out, o_out) = (vanilla.update(&obs), omni.update(&obs, &next_ant, [256, 256]));
        if !occluded[t] {
            assert_eq!((v_out.len(), o_out.len()), (1, 1));
            if *vanilla_id0.get_or_insert(v_out[0].track_id) != v_out[0].track_id {
                vanilla_switches += 1;
            }
            if *omni_id0.get_or_insert(o_out[0].track_id) != o_out[0].track_id {
                omni_switches += 1;
            }
        }
    }
    assert!(vanilla_switches >= 1 && omni_switches == 0 && omni_id0 == Some(1));
}

#[test]
fn empty_prior_bit_identical_parity_and_config_validation() {
    for bad in [
        OmniTrackConfig { world_prior_trust: -0.1, ..Default::default() },
        OmniTrackConfig { world_prior_trust: 1.1, ..Default::default() },
        OmniTrackConfig { world_prior_trust: f32::NAN, ..Default::default() },
        OmniTrackConfig { prior_match_radius_norm: -0.01, ..Default::default() },
        OmniTrackConfig { prior_match_radius_norm: 2.5, ..Default::default() },
        OmniTrackConfig { track: TrackConfig { min_hits: 0, ..Default::default() }, ..Default::default() },
    ] {
        assert!(OmniTracker::new(bad).is_err());
    }

    let tcfg = TrackConfig { track_buffer: 5, ..Default::default() };
    let mut byte = ByteTracker::new(tcfg.clone()).unwrap();
    let mut omni_empty =
        OmniTracker::new(OmniTrackConfig { track: tcfg.clone(), emit_coasting: false, ..Default::default() })
            .unwrap();
    let mut omni_zero = OmniTracker::new(OmniTrackConfig {
        track: tcfg,
        world_prior_trust: 0.0,
        emit_coasting: false,
        ..Default::default()
    })
    .unwrap();

    let seq = [
        vec![det(20.0, 20.0, 30.0, 30.0, 0.9, 0), det(120.0, 80.0, 25.0, 25.0, 0.85, 1)],
        vec![det(28.0, 22.0, 30.0, 30.0, 0.91, 0), det(114.0, 82.0, 25.0, 25.0, 0.84, 1)],
        vec![det(108.0, 84.0, 25.0, 25.0, 0.83, 1)],
        vec![det(44.0, 26.0, 30.0, 30.0, 0.89, 0), det(102.0, 86.0, 25.0, 25.0, 0.86, 1)],
        vec![],
    ];
    let dummy_ant = vec![det(200.0, 200.0, 15.0, 15.0, 0.95, 0)];
    for dets in &seq {
        let r_byte = byte.update(dets);
        assert_eq!(r_byte, omni_empty.update(dets, &[], [256, 256]));
        assert_eq!(r_byte, omni_zero.update(dets, &dummy_ant, [256, 256]));
    }
}

#[test]
fn temporal_detect_engine_and_reflex_runner_emit_stable_tracks() {
    let mcfg = tiny_disc_cfg([32, 32], 3, 2, 4);
    let nms = NmsConfig { conf: 0.001, iou: 0.7, max_det: 16, ..NmsConfig::default() };
    let tcfg = OmniTrackConfig {
        track: TrackConfig {
            low_thresh: 0.001,
            high_thresh: 0.001,
            new_track_thresh: 0.001,
            ..Default::default()
        },
        emit_coasting: false,
        ..Default::default()
    };

    let img0 = make_test_image(32, 32, 0);
    let mut engine_off = TemporalDetectEngine::new(new_model(mcfg.clone(), 17), nms.clone(), 0.25).unwrap();
    assert!(engine_off.reset(&img0, 0).unwrap().tracks.is_empty());

    let mut engine = TemporalDetectEngine::new(new_model(mcfg, 17), nms.clone(), 0.25)
        .unwrap()
        .with_tracker(tcfg.clone())
        .unwrap();
    let f0 = engine.reset(&img0, 0).unwrap();
    assert!(!f0.detections.is_empty() && !f0.tracks.is_empty());
    let ids0: Vec<u64> = f0.tracks.iter().map(|t| t.track_id).collect();
    assert!(ids0.windows(2).all(|w| w[0] < w[1]));

    let f1 = engine.detect_next(&img0, None).unwrap();
    assert!(!f1.tracks.is_empty() && f1.tracks.iter().any(|t| ids0.contains(&t.track_id) && t.hits >= 2));
    assert_eq!(engine.reset(&img0, 0).unwrap().tracks[0].track_id, 1);

    let mut reflex = OmniReflexRunner::new(nms, 0.25).unwrap().with_tracker(tcfg).unwrap();
    let r0 = reflex.step(engine.model(), None, &img0).unwrap();
    assert!(!r0.tracks.is_empty());
    let r1 = reflex.step(engine.model(), None, &img0).unwrap();
    assert!(r1.tracks.iter().any(|t| t.track_id == r0.tracks[0].track_id && t.hits == 2));
    reflex.reset();
    let r2 = reflex.step(engine.model(), None, &img0).unwrap();
    assert_eq!((r2.tracks[0].track_id, r2.tracks[0].hits), (1, 1));

    let prior_det = vec![Detection { bbox: r2.tracks[0].bbox, score: 0.9, class: r2.tracks[0].class_id }];
    reflex.set_anticipated_prior(prior_det.clone());
    assert!(
        reflex
            .advance_external_frame_with_detections(&prior_det, &[], [32, 32])
            .iter()
            .any(|t| t.track_id == r2.tracks[0].track_id && t.hits == 2)
    );
    let r3 = reflex.step(engine.model(), None, &img0).unwrap();
    assert!(
        r3.frame_index == 2 && r3.tracks.iter().any(|t| t.track_id == r2.tracks[0].track_id && t.hits == 3)
    );
}
