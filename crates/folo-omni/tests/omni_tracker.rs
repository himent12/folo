//! Integration tests for world-prior-guided [`OmniTracker`] and its wiring into
//! [`TemporalDetectEngine`] and [`OmniReflexRunner`].

use folo_core::rng::Rng;
use folo_data::Image;
use folo_omni::{
    FoloOmniModel, OmniModelConfig, OmniReflexRunner, OmniScale, OmniTrackConfig, OmniTracker,
    TemporalDetectEngine,
};
use folo_vision::boxes::Xyxy;
use folo_vision::nms::{Detection, NmsConfig};
use folo_vision::track::{ByteTracker, TrackConfig};
use folo_world::WorldActionConfig;

fn det(x: f32, y: f32, w: f32, h: f32, score: f32, class: u32) -> Detection {
    Detection { bbox: Xyxy::new(x, y, x + w, y + h), score, class }
}

fn make_frame(phase: u8) -> Image {
    let mut data = Vec::with_capacity(32 * 32 * 3);
    for y in 0..32u32 {
        for x in 0..32u32 {
            data.extend_from_slice(&[
                ((x * 7 + phase as u32 * 19) & 0xFF) as u8,
                ((y * 11 + phase as u32 * 31) & 0xFF) as u8,
                (((x + y) * 5 + phase as u32 * 13) & 0xFF) as u8,
            ]);
        }
    }
    Image { width: 32, height: 32, data }
}

#[test]
fn nonlinear_bounce_behind_occluder_preserves_exact_track_id() {
    // Object moves right at +12 px/f, enters a 3-frame occluder where it bounces off a wall to
    // -12 px/f, then reappears moving left.
    // Frames 0..=4: visible moving right (+12 px/f): x = 100, 112, 124, 136, 148
    // Frame 5: visible at wall: x = 160
    // Frames 6, 7, 8: OCCLUDED (0 detections) while bouncing back left: true x = 148, 136, 124
    // Frames 9, 10: REAPPEARS visible moving left: true x = 112, 100
    let true_x = [100.0f32, 112.0, 124.0, 136.0, 148.0, 160.0, 148.0, 136.0, 124.0, 112.0, 100.0];
    let occluded = [false, false, false, false, false, false, true, true, true, false, false];
    let frame_size = [256u32, 256];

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

    let mut vanilla_id0 = None;
    let mut omni_id0 = None;
    let mut vanilla_switches = 0u32;
    let mut omni_switches = 0u32;

    for t in 0..true_x.len() {
        let obs = if occluded[t] { Vec::new() } else { vec![det(true_x[t], 100.0, 20.0, 20.0, 0.92, 0)] };
        // World model anticipates frame t+1 accurately (including the wall bounce!).
        let next_ant = if t + 1 < true_x.len() {
            vec![det(true_x[t + 1], 100.0, 20.0, 20.0, 0.90, 0)]
        } else {
            Vec::new()
        };

        let v_out = vanilla.update(&obs);
        let o_out = omni.update(&obs, &next_ant, frame_size);

        if !occluded[t] {
            assert_eq!(v_out.len(), 1, "frame {t}: vanilla should emit 1 visible track");
            assert_eq!(o_out.len(), 1, "frame {t}: omni should emit 1 visible track");
            if let Some(id0) = vanilla_id0 {
                if v_out[0].track_id != id0 {
                    vanilla_switches += 1;
                }
            } else {
                vanilla_id0 = Some(v_out[0].track_id);
            }
            if let Some(id0) = omni_id0 {
                if o_out[0].track_id != id0 {
                    omni_switches += 1;
                }
            } else {
                omni_id0 = Some(o_out[0].track_id);
            }
        }
    }

    assert!(
        vanilla_switches >= 1,
        "vanilla linear ByteTracker must drop/switch ID after bounce behind 3-frame occluder"
    );
    assert_eq!(omni_switches, 0, "world-prior-guided OmniTracker must preserve exact original track_id");
    assert_eq!(omni_id0, Some(1));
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
    let mut omni_zero_trust = OmniTracker::new(OmniTrackConfig {
        track: tcfg,
        world_prior_trust: 0.0,
        emit_coasting: false,
        ..Default::default()
    })
    .unwrap();

    let seq: Vec<Vec<Detection>> = vec![
        vec![det(20.0, 20.0, 30.0, 30.0, 0.9, 0), det(120.0, 80.0, 25.0, 25.0, 0.85, 1)],
        vec![det(28.0, 22.0, 30.0, 30.0, 0.91, 0), det(114.0, 82.0, 25.0, 25.0, 0.84, 1)],
        vec![det(108.0, 84.0, 25.0, 25.0, 0.83, 1)], // drop class 0
        vec![det(44.0, 26.0, 30.0, 30.0, 0.89, 0), det(102.0, 86.0, 25.0, 25.0, 0.86, 1)],
        vec![],
    ];
    let dummy_ant = vec![det(200.0, 200.0, 15.0, 15.0, 0.95, 0)];

    for dets in &seq {
        let r_byte = byte.update(dets);
        let r_empty = omni_empty.update(dets, &[], [256, 256]);
        let r_zero = omni_zero_trust.update(dets, &dummy_ant, [256, 256]);
        assert_eq!(r_byte, r_empty, "empty-prior OmniTracker must be bit-identical to ByteTracker");
        assert_eq!(r_byte, r_zero, "zero-trust OmniTracker must be bit-identical to ByteTracker");
    }
}

#[test]
fn temporal_detect_engine_and_reflex_runner_emit_stable_tracks() {
    let mcfg = OmniModelConfig::new(
        OmniScale::TinyTest,
        [32, 32],
        3,
        2,
        WorldActionConfig::Discrete { num_actions: 4 },
    );
    let model = FoloOmniModel::new(mcfg, &mut Rng::seed(17)).unwrap();
    let nms = NmsConfig { conf: 0.001, iou: 0.7, max_det: 16, ..NmsConfig::default() };
    let tcfg = OmniTrackConfig {
        track: TrackConfig {
            low_thresh: 0.001,
            high_thresh: 0.001,
            new_track_thresh: 0.001,
            ..TrackConfig::default()
        },
        emit_coasting: false,
        ..OmniTrackConfig::default()
    };

    // 1. Disabled by default: tracks is empty.
    let img0 = make_frame(0);
    let mut engine_off = TemporalDetectEngine::new(model, nms.clone(), 0.25).unwrap();
    let out_off = engine_off.reset(&img0, 0).unwrap();
    assert!(out_off.tracks.is_empty());

    // 2. Enabled via set_tracker / with_tracker: identical frames preserve exact track IDs.
    let model2 = FoloOmniModel::new(
        OmniModelConfig::new(
            OmniScale::TinyTest,
            [32, 32],
            3,
            2,
            WorldActionConfig::Discrete { num_actions: 4 },
        ),
        &mut Rng::seed(17),
    )
    .unwrap();
    let mut engine =
        TemporalDetectEngine::new(model2, nms.clone(), 0.25).unwrap().with_tracker(tcfg.clone()).unwrap();
    let f0 = engine.reset(&img0, 0).unwrap();
    assert!(!f0.detections.is_empty(), "conf=0.001 should produce candidate boxes");
    assert!(!f0.tracks.is_empty(), "tracker enabled should emit tracks on reset");
    let ids0: Vec<u64> = f0.tracks.iter().map(|t| t.track_id).collect();
    assert!(ids0.windows(2).all(|w| w[0] < w[1]), "track IDs must be strictly sorted ascending");

    let f1 = engine.detect_next(&img0, None).unwrap();
    assert!(!f1.tracks.is_empty());
    let persisted = f1.tracks.iter().filter(|t| ids0.contains(&t.track_id) && t.hits >= 2).count();
    assert!(persisted >= 1, "identical consecutive frame must preserve at least one track_id with hits>=2");

    // Resetting the engine restarts track IDs from 1.
    let f_reset = engine.reset(&img0, 0).unwrap();
    assert_eq!(f_reset.tracks[0].track_id, 1);

    // 3. OmniReflexRunner::with_tracker emits stable tracks and clears on reset.
    let mut reflex = OmniReflexRunner::new(nms, 0.25).unwrap().with_tracker(tcfg).unwrap();
    let r0 = reflex.step(engine.model(), None, &img0).unwrap();
    assert!(!r0.tracks.is_empty());
    let r1 = reflex.step(engine.model(), None, &img0).unwrap();
    assert!(r1.tracks.iter().any(|t| t.track_id == r0.tracks[0].track_id && t.hits == 2));
    reflex.reset();
    let r2 = reflex.step(engine.model(), None, &img0).unwrap();
    assert_eq!(r2.tracks[0].track_id, 1);
    assert_eq!(r2.tracks[0].hits, 1);

    // 4. OmniReflexRunner::set_anticipated_prior is consumed one-shot on the next step, and
    //    advance_external_frame_with_detections keeps the shared tracker synchronized across
    //    System-2 ticks without skipping frames or undercounting hits.
    let prior_det = vec![Detection { bbox: r2.tracks[0].bbox, score: 0.9, class: r2.tracks[0].class_id }];
    reflex.set_anticipated_prior(prior_det.clone());
    let ext_tracks = reflex.advance_external_frame_with_detections(&prior_det, &[], [32, 32]);
    assert!(
        ext_tracks.iter().any(|t| t.track_id == r2.tracks[0].track_id && t.hits == 2),
        "external System-2 handoff must advance tracker hits to 2"
    );
    // Subsequent step sees empty anticipated prior (previous prior was consumed one-shot).
    let r3 = reflex.step(engine.model(), None, &img0).unwrap();
    assert_eq!(r3.frame_index, 2);
    assert!(r3.tracks.iter().any(|t| t.track_id == r2.tracks[0].track_id && t.hits == 3));
}
