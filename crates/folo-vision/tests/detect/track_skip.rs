//! `skip_frames`: a tracker that did not see every camera frame.

use folo_vision::boxes::box_iou;
use folo_vision::obb::{ObbBox, ObbDetection};
use folo_vision::track::{
    BotSortConfig, ByteTracker, FrameContext, MultiObjectTracker, ObbTracker, OcSortConfig, TrackConfig,
    TrackPriorBox, TrackerConfig, TrackerKind,
};
use folo_vision::{Detection, Xyxy};

use crate::common::det;

const KINDS: [TrackerKind; 3] = TrackerKind::ALL;

/// Every kind with the same shared settings.
fn configs(track: TrackConfig) -> [TrackerConfig; 3] {
    [
        TrackerConfig::ByteTrack(track.clone()),
        TrackerConfig::BotSort(BotSortConfig { track: track.clone(), ..Default::default() }),
        TrackerConfig::OcSort(OcSortConfig { track, ..Default::default() }),
    ]
}

/// Three people at camera frame `t`: one walks and comes closer, one runs the other way, one stands still.
fn people(t: u32) -> Vec<Detection> {
    let t = t as f32;
    let shake = (t * 2.3).sin();
    vec![
        det(50.0 + 3.0 * t + shake, 40.0, 90.0 + 3.2 * t, 140.0 + 0.4 * t, 0.9, 0),
        det(900.0 - 9.0 * t, 200.0 + shake, 950.0 - 9.0 * t, 330.0, 0.8, 0),
        det(500.0, 400.0, 560.0, 520.0 + shake, 0.7, 0),
    ]
}

fn turned(detections: &[Detection]) -> Vec<ObbDetection> {
    let turn = |d: &Detection| {
        let b = d.bbox;
        let bbox = ObbBox {
            cx: (b.x1 + b.x2) / 2.0,
            cy: (b.y1 + b.y2) / 2.0,
            w: b.y2 - b.y1,
            h: b.x2 - b.x1,
            angle: 1.2,
        };
        ObbDetection { bbox, score: d.score, class: d.class }
    };
    detections.iter().map(turn).collect()
}

/// A box that stands still.
fn still() -> [Detection; 1] {
    [det(100.0, 100.0, 140.0, 200.0, 0.9, 0)]
}

/// Updates without detections do to an active track what skipped frames should do, so they are the reference.
#[test]
fn skipped_frames_count_like_updates_without_detections() {
    for cfg in KINDS.map(TrackerConfig::from) {
        for pause in [0, 1, 2, 7, 25] {
            let mut skips = MultiObjectTracker::new(cfg.clone()).unwrap();
            for t in 0..12 {
                skips.update(&people(t));
            }
            let mut empty = skips.clone();
            for _ in 0..pause {
                empty.update(&[]);
            }
            // Calls add up.
            skips.skip_frames(pause / 2);
            skips.skip_frames(pause - pause / 2);
            for t in 12 + pause..20 + pause {
                // The second person is not found right after the pause.
                let mut found = people(t);
                if t == 12 + pause {
                    found.remove(1);
                }
                let tracks = skips.update(&found);
                assert_eq!(tracks, empty.update(&found), "{:?} {pause} {t}", skips.kind());
                assert_eq!(skips.coasting_tracks(), empty.coasting_tracks());
                assert_eq!(skips.forecast(3, true), empty.forecast(3, true));
                assert_eq!(skips.frame_id(), u64::from(t) + 1);
                assert!(tracks.iter().all(|track| track.track_id <= 3 && track.age == t + 1));
                for id in 1..=3 {
                    assert_eq!(skips.track_velocity(id), empty.track_velocity(id));
                }
            }
        }
    }
}

#[test]
fn rotated_boxes_count_skipped_frames_too() {
    for kind in KINDS {
        let mut skips = ObbTracker::new(kind).unwrap();
        for t in 0..12 {
            skips.update(&turned(&people(t)));
        }
        let mut empty = skips.clone();
        for _ in 0..9 {
            empty.update(&[]);
        }
        skips.skip_frames(9);
        for t in 21..25 {
            let found = turned(&people(t));
            let tracks = skips.update(&found);
            assert!(tracks.len() == 3 && tracks == empty.update(&found), "{kind:?} {t}");
        }
        assert_eq!((skips.frame_id(), skips.coasting_tracks()), (25, empty.coasting_tracks()));
    }
}

/// Somebody who walks on by more than their own width during a pause.
#[test]
fn a_pause_costs_no_identity_if_the_tracker_knows_of_it() {
    let walker = |t: u32| [det(20.0 + 8.0 * t as f32, 50.0, 60.0 + 8.0 * t as f32, 150.0, 0.9, 0)];
    for kind in KINDS {
        let ids = [0, 14].map(|told| {
            let mut tracker = MultiObjectTracker::new(kind).unwrap();
            for t in 0..20 {
                tracker.update(&walker(t));
            }
            tracker.skip_frames(told);
            tracker.update(&walker(34))[0].track_id
        });
        assert_eq!(ids, [2, 1], "{kind:?}");
    }
}

#[test]
fn a_track_has_one_more_update_after_a_pause_longer_than_the_buffer() {
    let longest = u32::MAX;
    for (track_buffer, pause, misses, id) in
        [(5, 20, 1, 1), (5, 20, 2, 2), (0, 20, 1, 2), (longest, longest, 1, 1), (longest, longest, 2, 2)]
    {
        for cfg in configs(TrackConfig { track_buffer, ..Default::default() }) {
            let mut tracker = MultiObjectTracker::new(cfg).unwrap();
            for _ in 0..3 {
                tracker.update(&still());
            }
            tracker.skip_frames(pause);
            for _ in 0..misses {
                assert!(tracker.update(&[]).is_empty());
            }
            assert_eq!(tracker.lost_count(), usize::from(id == 1));
            assert_eq!(
                tracker.update(&still())[0].track_id,
                id,
                "{:?} {track_buffer} {misses}",
                tracker.kind()
            );
        }
    }
    // One that was lost before the pause is found right after it or never.
    for (misses, id) in [(0, 1), (1, 2)] {
        for cfg in configs(TrackConfig { track_buffer: 5, ..Default::default() }) {
            let mut tracker = MultiObjectTracker::new(cfg).unwrap();
            tracker.update(&still());
            tracker.update(&[]);
            tracker.skip_frames(20);
            for _ in 0..misses {
                tracker.update(&[]);
            }
            assert_eq!(tracker.update(&still())[0].track_id, id, "{:?} {misses}", tracker.kind());
        }
    }
}

/// Nobody looked during the pause, so it says less than an update without detections.
#[test]
fn a_pause_does_not_say_that_an_object_was_gone() {
    // An unsure detection still finds an active track, but not one that was missed.
    let unsure = [Detection { score: 0.3, ..still()[0] }];
    let mut tracker = ByteTracker::default();
    tracker.update(&still());
    let mut missed = tracker.clone();
    tracker.skip_frames(1);
    missed.update(&[]);
    assert!(tracker.update(&unsure).len() == 1 && missed.update(&unsure).is_empty());
    // A track that waits for its second detection is still there.
    for cfg in configs(TrackConfig { min_hits: 2, ..Default::default() }) {
        let mut tracker = MultiObjectTracker::new(cfg).unwrap();
        assert!(tracker.update(&still()).is_empty());
        tracker.skip_frames(3);
        let tracks = tracker.update(&still());
        assert_eq!((tracks[0].track_id, tracks[0].age, tracks[0].hits), (1, 5, 2));
    }
}

#[test]
fn skipped_frames_wait_for_the_next_update_or_reset() {
    for kind in KINDS {
        let mut tracker = MultiObjectTracker::new(kind).unwrap();
        // Before the first update there is nothing to move.
        tracker.skip_frames(4);
        let first = tracker.update(&still());
        assert_eq!((tracker.frame_id(), first[0].track_id, first[0].age), (5, 1, 1));
        // An update that is refused changes nothing.
        tracker.skip_frames(2);
        let two_rows = FrameContext::new().with_embeddings(&[1.0, 0.0, 0.0, 1.0], 2).unwrap();
        assert!(tracker.update_with(&still(), &two_rows).is_err());
        assert_eq!((tracker.frame_id(), tracker.active_tracks()), (5, first));
        assert_eq!((tracker.update(&still())[0].age, tracker.frame_id()), (4, 8));
        tracker.skip_frames(7);
        tracker.reset();
        tracker.update(&still());
        assert_eq!(tracker.frame_id(), 1);
    }
}

#[test]
fn an_endless_pause_ends() {
    for cfg in [30, u32::MAX].map(|track_buffer| configs(TrackConfig { track_buffer, ..Default::default() }))
    {
        for cfg in cfg {
            let mut tracker = MultiObjectTracker::new(cfg).unwrap();
            for _ in 0..3 {
                tracker.update(&still());
            }
            // One frame below the limit of the counters, then past it.
            tracker.skip_frames(u32::MAX - 5);
            assert_eq!(tracker.update(&still())[0].age, u32::MAX - 1);
            for miss in [false, true] {
                tracker.skip_frames(u32::MAX);
                tracker.skip_frames(u32::MAX);
                if miss {
                    assert!(tracker.update(&[]).is_empty());
                }
                for _ in 0..2 {
                    let tracks = tracker.update(&still());
                    assert_eq!(
                        (tracks[0].track_id, tracks[0].age),
                        (1, u32::MAX),
                        "{:?} {miss}",
                        tracker.kind()
                    );
                    assert!(box_iou(&tracks[0].bbox, &still()[0].bbox) > 0.9);
                }
            }
            // `frame_id` has room for all of them.
            assert_eq!(tracker.frame_id(), 5 * u64::from(u32::MAX) + 4);
        }
    }
}

#[test]
fn a_prior_gives_the_speed_per_camera_frame() {
    let mut tracker = ByteTracker::default();
    for _ in 0..3 {
        tracker.update(&still());
    }
    tracker.skip_frames(4);
    let predicted_bbox = Xyxy::new(150.0, 100.0, 190.0, 200.0);
    tracker.update_with_priors(&[], &[TrackPriorBox { track_id: 1, predicted_bbox, trust: 1.0 }]);
    let (vx, vy) = tracker.track_velocity(1).unwrap();
    assert!((vx - 10.0).abs() < 1e-3 && vy.abs() < 1e-3, "{vx} {vy}");
}
