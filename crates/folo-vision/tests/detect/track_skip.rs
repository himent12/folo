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

/// Somebody who stands, 40 by 100 pixels, with the left side at `x`.
fn person(x: f32) -> Detection {
    det(x, 100.0, x + 40.0, 200.0, 0.9, 0)
}

/// The ID of each found box, from left to right.
fn ids(tracker: &mut ByteTracker, skipped: u32, found: &[Detection]) -> Vec<u64> {
    tracker.skip_frames(skipped);
    let mut tracks = tracker.update(found);
    tracks.sort_by(|a, b| a.bbox.x1.total_cmp(&b.bbox.x1));
    tracks.iter().map(|t| t.track_id).collect()
}

/// At about three results per second, the boxes of somebody who walks hardly overlap.
#[test]
fn bytetrack_follows_a_walker_from_the_second_result_on() {
    let mut tracker = ByteTracker::default();
    assert_eq!(ids(&mut tracker, 0, &[person(20.0)]), [1]);
    for k in 1..6 {
        assert_eq!(ids(&mut tracker, 10, &[person(20.0 + 38.5 * k as f32)]), [1]);
        let (vx, vy) = tracker.track_velocity(1).unwrap();
        assert!((vx - 3.5).abs() < 0.01 && vy.abs() < 0.01, "{k}: {vx} {vy}");
    }
}

#[test]
fn a_track_seen_once_only_takes_a_box_that_can_be_its_own() {
    let follows = |cfg: TrackConfig, skipped: u32, next: Detection| {
        let mut tracker = ByteTracker::new(cfg).unwrap();
        tracker.update(&[person(200.0)]);
        ids(&mut tracker, skipped, &[next]) == [1]
    };
    let moved = |dx: f32, dy: f32| det(200.0 + dx, 100.0 + dy, 240.0 + dx, 200.0 + dy, 0.9, 0);
    let high = |height: f32| det(250.0, 150.0 - height / 2.0, 290.0, 150.0 + height / 2.0, 0.9, 0);
    // In 11 frames a center can move by 0.55 of the height, in any direction.
    for (next, follow) in [
        (moved(54.0, 0.0), true),
        (moved(56.0, 0.0), false),
        (moved(-54.0, 0.0), true),
        (moved(-43.0, 33.0), true),
        (moved(-45.0, 34.0), false),
        (high(71.0), true),
        (high(69.0), false),
        (high(142.0), true),
        (high(144.0), false),
        (Detection { score: 0.4, ..moved(50.0, 0.0) }, false),
    ] {
        assert_eq!(follows(TrackConfig::default(), 10, next), follow, "{next:?}");
    }
    for class_aware in [true, false] {
        let other = Detection { class: 1, ..moved(50.0, 0.0) };
        let cfg = TrackConfig { class_aware, ..Default::default() };
        assert_eq!(follows(cfg, 10, other), !class_aware);
    }
    // The nearer box is something else.
    let mut tracker = ByteTracker::default();
    tracker.update(&[person(200.0)]);
    let found = [person(150.0), Detection { class: 1, ..person(245.0) }];
    assert_eq!(ids(&mut tracker, 10, &found), [1, 2]);
    // Without skipped frames nothing changes, also for a box so narrow that one frame takes it out of its own.
    for (skipped, follow) in [(0, false), (1, true)] {
        let mut tracker = ByteTracker::default();
        let narrow = |x: f32| [det(x, 100.0, x + 4.0, 200.0, 0.9, 0)];
        tracker.update(&narrow(200.0));
        assert_eq!(ids(&mut tracker, skipped, &narrow(204.5)) == [1], follow);
    }
    // After a longer pause the nearest box is only a guess. One at the same place is still found.
    for (skipped, dx, follow) in [(90, 200.0, true), (91, 200.0, false), (91, 50.0, false), (91, 5.0, true)] {
        assert_eq!(follows(TrackConfig::default(), skipped, moved(dx, 0.0)), follow, "{skipped} {dx}");
    }
}

/// A box that the matching would refuse, even right on top of the track, does not pull the track away.
#[test]
fn a_track_seen_once_stays_where_it_is_for_a_box_that_it_cannot_match() {
    let mut tracker = ByteTracker::default();
    tracker.update(&[person(0.0)]);
    let narrow = det(67.0, 100.0, 73.0, 200.0, 0.55, 0);
    tracker.skip_frames(10);
    let tracks = tracker.update(&[narrow, Detection { score: 0.4, ..person(0.0) }]);
    assert_eq!(tracks.iter().map(|t| (t.track_id, t.bbox.x1)).collect::<Vec<_>>(), [(1, 0.0)]);

    // The other box is on the left and a little farther away. It only gets the track if the near one can't.
    for (min_hits, width, height, follow) in [
        (1, 8.1, 100.0, true),
        (1, 7.9, 100.0, false),
        (1, 199.0, 100.0, true),
        (1, 201.0, 100.0, false),
        (1, 9.0, 142.0, true),
        (1, 8.6, 142.0, false),
        (1, 11.3, 72.0, true),
        (1, 10.9, 72.0, false),
        (1, 11.9, 100.0, true),
        (2, 11.9, 100.0, false),
        (2, 12.1, 100.0, true),
    ] {
        let mut tracker = ByteTracker::new(TrackConfig { min_hits, ..Default::default() }).unwrap();
        tracker.update(&[person(200.0)]);
        let (w, h) = (width / 2.0, height / 2.0);
        let near = det(270.0 - w, 150.0 - h, 270.0 + w, 150.0 + h, 0.9, 0);
        tracker.skip_frames(10);
        let tracks = tracker.update(&[near, person(146.0)]);
        let first = tracks.iter().find(|t| t.track_id == 1).unwrap();
        assert_eq!(first.bbox.center().0 > 220.0, follow, "{min_hits} {width} {height}");
    }
}

#[test]
fn a_track_that_waits_for_its_second_detection_takes_the_next_box_too() {
    let mut tracker = ByteTracker::new(TrackConfig { min_hits: 2, ..Default::default() }).unwrap();
    assert!(ids(&mut tracker, 0, &[person(200.0)]).is_empty());
    assert_eq!(ids(&mut tracker, 10, &[person(250.0)]), [1]);
    // But not one that was missed in between.
    let mut tracker = ByteTracker::default();
    tracker.update(&[person(200.0)]);
    tracker.update(&[]);
    assert_eq!(ids(&mut tracker, 10, &[person(250.0)]), [2]);
}

/// Somebody walks past a person who was seen once and is covered when the walker is beside them.
#[test]
fn an_older_track_keeps_its_box_beside_a_track_seen_once() {
    for hidden in [false, true] {
        let mut tracker = ByteTracker::default();
        for (k, x) in [0.0, 35.0, 70.0].into_iter().enumerate() {
            assert_eq!(ids(&mut tracker, if k == 0 { 0 } else { 10 }, &[person(x)]), [1]);
        }
        let (walker, other) = (person(105.0), person(170.0));
        if hidden {
            assert_eq!(ids(&mut tracker, 10, &[other]), [2]);
        } else {
            assert_eq!(ids(&mut tracker, 10, &[walker, other]), [1, 2]);
        }
        // The walker is 5 pixels ahead. The other track would fit this box exactly.
        assert_eq!(ids(&mut tracker, 10, &[person(145.0)]), [1], "hidden: {hidden}");
    }
    // Somebody who stands still was also seen only once, but not in the last result.
    let mut tracker = ByteTracker::default();
    for (x, id) in [(200.0, 1), (260.0, 2), (207.0, 1)] {
        assert_eq!(ids(&mut tracker, 10, &[person(x)]), [id]);
    }
}

#[test]
fn tracks_seen_once_share_the_boxes_from_the_nearest_pair_on_in_any_input_order() {
    let first = [(0.0, 0.9), (100.0, 0.8), (300.0, 0.7), (400.0, 0.65)];
    let first = first.map(|(x, score)| Detection { score, ..person(x) });
    // The second track is nearer to both of the first two boxes, but it is nearest to the box on its right. The third
    // and the fourth can both reach the last box, and the fourth is nearer.
    let second = [person(52.0), person(145.0), person(352.0)];
    for turn in 0..12 {
        let (mut a, mut b) = (first, second);
        a.rotate_left(turn % 4);
        b.rotate_left(turn % 3);
        if turn % 2 == 1 {
            b.reverse();
        }
        let mut tracker = ByteTracker::default();
        assert_eq!(ids(&mut tracker, 0, &a), [1, 2, 3, 4]);
        assert_eq!(ids(&mut tracker, 10, &b), [1, 2, 4], "{turn}");
        assert_eq!(tracker.coasting_tracks()[0].track.track_id, 3);
    }
}
