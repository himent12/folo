//! Integration tests for world-prior-guided [`OmniTracker`] and its wiring into
//! [`TemporalDetectEngine`] and [`OmniReflexRunner`].

use crate::common::{prelude::*, *};
use folo_vision::track::{ByteTracker, TrackConfig};

fn det(x: f32, y: f32, w: f32, h: f32, score: f32, class: u32) -> Detection {
    det_xyxy(x, y, x + w, y + h, score, class)
}

#[test]
fn nonlinear_bounce_empty_prior_parity_and_engine_wiring() {
    let true_x = [100.0f32, 112.0, 124.0, 136.0, 148.0, 160.0, 148.0, 136.0, 124.0, 112.0, 100.0];
    let occluded = [false, false, false, false, false, false, true, true, true, false, false];
    let base_cfg = TrackConfig { track_buffer: 10, ..TrackConfig::default() };
    let mut vanilla = ByteTracker::new(base_cfg.clone()).unwrap();
    let mut omni = OmniTracker::new(set_fields!(OmniTrackConfig::default();
        track = base_cfg, world_prior_trust = 0.75, prior_match_radius_norm = 0.25, emit_coasting = false, coast_max_age = 8,
    ))
    .unwrap();
    let (mut v_id0, mut o_id0, mut v_sw, mut o_sw) = (None, None, 0u32, 0u32);
    for t in 0..true_x.len() {
        let obs = if occluded[t] { Vec::new() } else { vec![det(true_x[t], 100.0, 20.0, 20.0, 0.92, 0)] };
        let ant = if t + 1 < true_x.len() {
            vec![det(true_x[t + 1], 100.0, 20.0, 20.0, 0.90, 0)]
        } else {
            Vec::new()
        };
        let (v_out, o_out) = (vanilla.update(&obs), omni.update(&obs, &ant, [256, 256]));
        if !occluded[t] {
            assert_eq!((v_out.len(), o_out.len()), (1, 1));
            v_sw += u32::from(*v_id0.get_or_insert(v_out[0].track_id) != v_out[0].track_id);
            o_sw += u32::from(*o_id0.get_or_insert(o_out[0].track_id) != o_out[0].track_id);
        }
    }
    assert!(v_sw >= 1 && o_sw == 0 && o_id0 == Some(1));

    check_bad_cases(
        [
            set_fields!(OmniTrackConfig::default(); world_prior_trust = -0.1),
            set_fields!(OmniTrackConfig::default(); world_prior_trust = 1.1),
            set_fields!(OmniTrackConfig::default(); world_prior_trust = f32::NAN),
            set_fields!(OmniTrackConfig::default(); prior_match_radius_norm = -0.01),
            set_fields!(OmniTrackConfig::default(); prior_match_radius_norm = 2.5),
            set_fields!(OmniTrackConfig::default(); track.min_hits = 0),
        ],
        |c| OmniTracker::new(c.clone()).map(|_| ()),
    );

    let tcfg5 = set_fields!(TrackConfig::default(); track_buffer = 5);
    let mut byte = ByteTracker::new(tcfg5.clone()).unwrap();
    let mut omni_empty = OmniTracker::new(
        set_fields!(OmniTrackConfig::default(); track = tcfg5.clone(), emit_coasting = false),
    )
    .unwrap();
    let mut omni_zero = OmniTracker::new(set_fields!(OmniTrackConfig::default(); track = tcfg5, world_prior_trust = 0.0, emit_coasting = false)).unwrap();
    let dummy_ant = vec![det(200.0, 200.0, 15.0, 15.0, 0.95, 0)];
    for dets in [
        vec![det(20.0, 20.0, 30.0, 30.0, 0.9, 0), det(120.0, 80.0, 25.0, 25.0, 0.85, 1)],
        vec![det(28.0, 22.0, 30.0, 30.0, 0.91, 0), det(114.0, 82.0, 25.0, 25.0, 0.84, 1)],
        vec![det(108.0, 84.0, 25.0, 25.0, 0.83, 1)],
        vec![det(44.0, 26.0, 30.0, 30.0, 0.89, 0), det(102.0, 86.0, 25.0, 25.0, 0.86, 1)],
        vec![],
    ] {
        let r_byte = byte.update(&dets);
        assert_eq!(r_byte, omni_empty.update(&dets, &[], [256, 256]));
        assert_eq!(r_byte, omni_zero.update(&dets, &dummy_ant, [256, 256]));
    }

    let mcfg = tiny_disc_cfg([32, 32], 3, 2, 4);
    let nms = NmsConfig { conf: 0.001, iou: 0.7, max_det: 16, ..NmsConfig::default() };
    let tcfg = set_fields!(OmniTrackConfig::default(); track.low_thresh = 0.001, track.high_thresh = 0.001, track.new_track_thresh = 0.001, emit_coasting = false);
    let img0 = make_test_image(32, 32, 0);
    assert!(td_eng(new_model(mcfg.clone(), 17), &nms, 0.25).reset(&img0, 0).unwrap().tracks.is_empty());

    let mut engine = td_eng(new_model(mcfg, 17), &nms, 0.25).with_tracker(tcfg.clone()).unwrap();
    let f0 = engine.reset(&img0, 0).unwrap();
    let ids0: Vec<u64> = f0.tracks.iter().map(|t| t.track_id).collect();
    assert!(!f0.detections.is_empty() && !ids0.is_empty() && ids0.windows(2).all(|w| w[0] < w[1]));
    let f1 = engine.detect_next(&img0, None).unwrap();
    assert!(f1.tracks.iter().any(|t| ids0.contains(&t.track_id) && t.hits >= 2));
    assert_eq!(engine.reset(&img0, 0).unwrap().tracks[0].track_id, 1);

    let mut reflex = OmniReflexRunner::new(nms, 0.25).unwrap().with_tracker(tcfg).unwrap();
    let r0 = reflex.step(engine.model(), None, &img0).unwrap();
    let r1 = reflex.step(engine.model(), None, &img0).unwrap();
    assert!(
        !r0.tracks.is_empty() && r1.tracks.iter().any(|t| t.track_id == r0.tracks[0].track_id && t.hits == 2)
    );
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
