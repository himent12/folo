//! Tracking of what is more than an upright box: masks, keypoints and rotated boxes.

use std::f32::consts::{FRAC_PI_2, FRAC_PI_4};

use folo_data::dataset::seg::BitMask;
use folo_vision::obb::{ObbBox, ObbDetection, rotated_iou};
use folo_vision::pose::{Keypoint, PoseDetection};
use folo_vision::segment::SegDetection;
use folo_vision::track::{
    AffineWarp, BotSortConfig, FrameContext, MultiObjectTracker, ObbTracker, OcSortConfig, PoseSmoother,
    TrackConfig, Trackable, TrackedDetection, TrackedObb, TrackedPose, TrackerConfig, TrackerKind,
};
use folo_vision::{Detection, Xyxy};

use crate::common::det;
use crate::track_scenes::{
    Errors, Random, compose, dancers, diagonal_lanes, follow_turned, follow_upright, inverse, redescribe,
    view,
};

/// Something that cannot be cloned: a tracker that returns one has moved it.
struct Unique {
    detection: Detection,
    index: usize,
}

impl Trackable for Unique {
    fn detection(&self) -> Detection {
        self.detection
    }
}

#[test]
fn objects_are_moved_to_the_tracks_that_boxes_alone_give() {
    let reid = BotSortConfig { with_reid: true, ..Default::default() };
    let configs = TrackerKind::ALL.map(TrackerConfig::from).into_iter().chain([TrackerConfig::BotSort(reid)]);
    let mut rng = Random(5);
    for cfg in configs {
        let (mut tracker, mut plain) =
            (MultiObjectTracker::new(cfg.clone()).unwrap(), MultiObjectTracker::new(cfg).unwrap());
        for (t, mut frame) in dancers(3, 60).into_iter().enumerate() {
            if t % 20 == 19 {
                frame.detections.clear();
            }
            // Some that no track may take: too low a score, or no area.
            frame.detections.insert(0, det(5.0, 5.0, 40.0, 90.0, 0.05, 0));
            frame.detections.push(det(9.0, 5.0, 9.0, 90.0, 0.9, 0));
            let looks: Vec<f32> = (0..3 * frame.detections.len()).map(|_| rng.between(-1.0, 1.0)).collect();
            let context = FrameContext::new().with_embeddings(&looks, 3).unwrap();
            let objects = frame.detections.iter().enumerate();
            let objects: Vec<_> = objects.map(|(index, &detection)| Unique { detection, index }).collect();
            let tracked = tracker.update_objects(objects, &context).unwrap();
            assert_eq!(
                tracked.iter().map(|t| t.track).collect::<Vec<_>>(),
                plain.update_with(&frame.detections, &context).unwrap()
            );
            assert_eq!(tracked.iter().map(|t| t.object.index).collect::<Vec<_>>(), plain.active_sources());
            for t in &tracked {
                assert_eq!(t.object.detection, frame.detections[t.object.index]);
                assert_eq!(t.object.detection.score, t.track.score);
                assert_eq!(Some(t.velocity), plain.track_velocity(t.track.track_id));
            }
            assert_eq!(tracked.is_empty(), frame.detections.len() == 2);
        }
        // An error leaves the tracker as it was.
        let context = FrameContext::new().with_embeddings(&[1.0, 2.0], 2).unwrap();
        let before = tracker.active_tracks();
        assert!(tracker.update_objects(Vec::<Unique>::new(), &context).is_err());
        assert_eq!((tracker.active_tracks(), tracker.frame_id()), (before, 60));
    }
}

/// An object whose mask has a hole at a place of its own.
fn segment(id: usize, x: f32, y: f32, score: f32, class: u32) -> SegDetection {
    let mut pixels = vec![0.0; 320 * 120];
    for (px, py) in (0..40 * 60).map(|i| (i % 40, i / 40)) {
        if px / 8 != id || py / 8 != id {
            pixels[(y as usize + py) * 320 + x as usize + px] = 1.0;
        }
    }
    let mask = BitMask::from_values(&pixels, 320, 120, 0.5);
    let detection = det(x, y, x + 40.0, y + 60.0, score, class);
    SegDetection { detection, mask, probs: None, polygons: Some(vec![vec![[x, y], [x + 40.0, y + 60.0]]]) }
}

#[test]
fn masks_stay_with_their_objects() {
    for kind in TrackerKind::ALL {
        let mut tracker = MultiObjectTracker::new(kind).unwrap();
        let none = FrameContext::new();
        for t in 0..24 {
            // Two of one class pass in front of each other, and one of another class walks along with the first.
            let step = 8.0 * t as f32;
            let mut frame = vec![
                segment(0, 10.0 + step, 10.0, 0.9, 0),
                segment(1, 230.0 - step, 40.0, 0.85, 0),
                segment(2, 14.0 + step, 14.0, 0.8, 1),
            ];
            // The second is hidden for 4 frames.
            let hidden = (16..20).contains(&t);
            if hidden {
                frame.remove(1);
            }
            let by_reference = tracker.clone().update_objects(&frame, &none).unwrap();
            let expected: Vec<_> = by_reference.iter().map(|t| (t.track, t.object.clone())).collect();
            frame.rotate_left(t % 2);
            let tracked = tracker.update_segments(frame, &none).unwrap();
            assert_eq!(tracked.iter().map(|t| (t.track, t.object.clone())).collect::<Vec<_>>(), expected);

            let ids: Vec<u64> = tracked.iter().map(|t| t.track.track_id).collect();
            assert_eq!(ids, if hidden { vec![1, 3] } else { vec![1, 2, 3] }, "{kind} {t}");
            for t in &tracked {
                let id = t.track.track_id as usize - 1;
                let b = t.object.detection.bbox;
                let want = segment(id, b.x1, b.y1, t.track.score, t.track.class_id);
                assert_eq!(t.object, want, "{kind}: the mask of object {id}");
            }
            assert_eq!(tracker.coasting_tracks().len(), hidden as usize);
        }
        assert!(tracker.update_segments(Vec::new(), &none).unwrap().is_empty());
    }
}

/// A person who walks to the right, with a head, a hand that waves and a foot.
fn person(t: usize) -> (Xyxy, [Keypoint; 3]) {
    let x = 40.0 + 6.0 * t as f32;
    let hand = 20.0 * (0.15 * t as f32).sin();
    let at = |dx: f32, dy: f32| Keypoint { x: x + dx, y: 50.0 + dy, score: 0.9 };
    (Xyxy::new(x, 50.0, x + 60.0, 230.0), [at(30.0, 15.0), at(50.0, 80.0 + hand), at(20.0, 175.0)])
}

#[test]
fn keypoints_stay_with_their_tracks_and_can_be_steadied() {
    let distance = |a: &Keypoint, b: &Keypoint| (a.x - b.x).hypot(a.y - b.y);
    for kind in TrackerKind::ALL {
        let (mut tracker, mut rng) = (MultiObjectTracker::new(kind).unwrap(), Random(11));
        let (mut smoother, mut off) = (PoseSmoother::new(0.6).unwrap(), PoseSmoother::new(0.0).unwrap());
        let (mut raw, mut steady) = (0.0, 0.0);
        for t in 0..60 {
            let (b, truth) = person(t);
            let mut near = |v: f32| v + rng.between(-4.0, 4.0);
            let mut seen = truth.map(|k| Keypoint { x: near(k.x), y: near(k.y), ..k });
            let guess = t % 10 == 9;
            if guess {
                // The foot is hidden, and the model guesses.
                seen[2] = Keypoint { x: seen[2].x + 45.0, y: seen[2].y - 40.0, score: 0.05 };
            }
            let detection = Detection { bbox: b, score: 0.9, class: 0 };
            let other = PoseDetection { detection: det(400., 40., 460., 220., 0.7, 0), keypoints: vec![] };
            let frame = vec![other, PoseDetection { detection, keypoints: seen.to_vec() }];
            let mut tracked: Vec<TrackedPose> = tracker.update_poses(frame, &FrameContext::new()).unwrap();
            assert_eq!(tracked.iter().map(|t| t.track.track_id).collect::<Vec<_>>(), [1, 2]);
            assert_eq!(tracked[0].object.keypoints, seen);
            let same = tracked.clone();
            off.smooth(&mut tracked);
            assert_eq!(tracked, same);

            smoother.smooth(&mut tracked);
            let got = &tracked[0].object.keypoints;
            assert!(got.iter().zip(&seen).all(|(a, b)| a.score == b.score));
            if guess {
                assert!(distance(&got[2], &truth[2]) < 12.0 && distance(&seen[2], &truth[2]) > 50.0);
            } else if t > 5 {
                for i in 0..3 {
                    raw += distance(&seen[i], &truth[i]);
                    steady += distance(&got[i], &truth[i]);
                }
            }
        }
        // Without lag, although the person walks.
        assert!(steady < 0.75 * raw, "{kind}: {steady} is not much better than {raw}");

        // A track that was away starts afresh, and what is not finite does not spread.
        let mut one = |smoother: &mut PoseSmoother, x: f32, away: bool| {
            let detection = Detection { bbox: person(60).0, score: 0.9, class: 0 };
            let keypoints = vec![Keypoint { x, y: 60.0, score: 0.5 }];
            let mut poses =
                tracker.update_poses(vec![PoseDetection { detection, keypoints }], &FrameContext::new());
            let poses = poses.as_mut().unwrap();
            smoother.smooth(if away { &mut poses[..0] } else { poses });
            poses[0].object.keypoints[0].x
        };
        one(&mut smoother, 420.0, true);
        assert_eq!(one(&mut smoother, 420.0, false), 420.0);
        assert!(one(&mut smoother, f32::NAN, false).is_nan());
        assert_eq!(one(&mut smoother, 430.0, false), 430.0);
        let mixed = one(&mut smoother, 440.0, false);
        assert!(mixed > 433.0 && mixed < 438.0, "{mixed}");
        smoother.reset();
        assert_eq!(one(&mut smoother, 450.0, false), 450.0);
    }
    for bad in [-0.1, 1.0, f32::NAN] {
        assert!(PoseSmoother::new(bad).is_err());
    }
}

#[test]
fn keypoints_are_steadied_in_any_order_of_the_tracks() {
    let pose = |track_id: u64, x: f32| {
        let (bbox, class) = (Xyxy::new(80.0, 40.0, 160.0, 200.0), 0);
        TrackedPose {
            track: TrackedDetection { track_id, age: 9, hits: 9, class_id: class, score: 0.9, bbox },
            velocity: (0.0, 0.0),
            object: PoseDetection {
                detection: Detection { bbox, score: 0.9, class },
                keypoints: vec![Keypoint { x, y: 60.0, score: 0.5 }],
            },
        }
    };
    let (mut one, mut other) = (PoseSmoother::new(0.5).unwrap(), PoseSmoother::new(0.5).unwrap());
    for step in 0..4 {
        let mut poses: Vec<_> = (1..=7).map(|id| pose(id, 90.0 + (id * step % 5) as f32)).collect();
        let (seen, mut reversed) = (poses.clone(), poses.iter().rev().cloned().collect::<Vec<_>>());
        one.smooth(&mut poses);
        other.smooth(&mut reversed);
        reversed.reverse();
        assert_eq!(poses, reversed);
        assert_eq!(poses == seen, step == 0);
    }
}

fn turned(b: ObbBox, score: f32, class: u32) -> ObbDetection {
    ObbDetection { bbox: b, score, class }
}

/// Every algorithm with what it needs to follow a camera whose motion is known.
fn all() -> Vec<TrackerConfig> {
    let low = OcSortConfig { use_low_scores: true, ..Default::default() };
    TrackerKind::ALL.map(TrackerConfig::from).into_iter().chain([TrackerConfig::OcSort(low)]).collect()
}

#[test]
fn the_description_of_a_rotated_box_does_not_matter() {
    let scene = diagonal_lanes(2, 50, false);
    let mut rng = Random(9);
    for cfg in all() {
        let (mut a, mut b) = (ObbTracker::new(cfg.clone()).unwrap(), ObbTracker::new(cfg).unwrap());
        for frame in &scene {
            let mut other = frame.detections.clone();
            for d in &mut other {
                d.bbox = redescribe(d.bbox, (rng.unit() * 10.0) as i32 - 5);
            }
            let (ta, tb) = (a.update(&frame.detections), b.update(&other));
            assert_eq!(a.active_sources(), b.active_sources());
            assert_eq!(ta.len(), tb.len());
            for (x, y) in ta.iter().zip(&tb) {
                assert_eq!((x.track_id, x.hits, x.age), (y.track_id, y.hits, y.age));
                let close =
                    x.bbox.to_array().iter().zip(y.bbox.to_array()).all(|(p, q)| (p - q).abs() < 0.01);
                assert!(close, "{x:?} {y:?}");
                assert!(x.bbox.w > x.bbox.h && (-FRAC_PI_2..FRAC_PI_2).contains(&x.bbox.angle));
            }
        }
    }
}

#[test]
fn rotated_boxes_keep_the_identities_that_upright_ones_mix_up() {
    for kind in TrackerKind::ALL {
        let (mut turned, mut upright) = (Errors::default(), Errors::default());
        for scene in [1, 2, 3].map(|seed| diagonal_lanes(seed, 80, false)) {
            turned += follow_turned(&mut ObbTracker::new(kind).unwrap(), &scene);
            upright += follow_upright(&mut MultiObjectTracker::new(kind).unwrap(), &scene);
        }
        println!("{kind}: rotated {turned:?}, upright {upright:?}");
        assert!(10 * turned.switches <= upright.switches, "{kind}: {turned:?} {upright:?}");
        assert!(turned.missed * 100 <= turned.objects, "{kind}: {turned:?}");
    }
}

#[test]
fn a_box_that_keeps_turning_keeps_its_track() {
    // Long boxes and a square one, turning by up to a full circle in 15 frames, and hidden for a while. The longer side
    // of the square changes with every error of the detector.
    for (w, h, rate) in [(90.0, 20.0, 0.42), (90.0, 20.0, -0.2), (41.0, 41.0, 0.2)] {
        for cfg in all() {
            let (mut tracker, mut rng) = (ObbTracker::new(cfg).unwrap(), Random(4));
            let kind = tracker.kind();
            let truth = |t: usize| ObbBox::new(100.0 + 3.0 * t as f32, 90.0, w, h, 0.3 + rate * t as f32);
            for t in 0..80 {
                let quarters = (rng.unit() * 6.0) as i32;
                let mut near = |v: f32| v + rng.between(-1.5, 1.5);
                let found = ObbBox { w: near(w), h: near(h), ..truth(t) };
                let seen = [turned(redescribe(found, quarters), 0.9, 0)];
                let hidden = (40..44).contains(&t);
                let tracks = tracker.update(if hidden { &[] } else { &seen });
                assert_eq!(tracks.len(), !hidden as usize);
                assert_eq!(tracker.frame_id(), t as u64 + 1);
                if t > 12 && !hidden {
                    let iou = rotated_iou(&tracks[0].bbox, &truth(t));
                    assert!(
                        tracks[0].track_id == 1 && iou > 0.8,
                        "{kind} {w} {rate} {t}: {iou} {:?}",
                        tracks[0]
                    );
                    // The sides do not change places, and errors of the short one do not grow on the long one.
                    assert!((tracks[0].bbox.w - w).abs() < 2.0, "{kind} {t}: {:?}", tracks[0]);
                }
                if t == 39 {
                    let ahead = tracker.forecast(3, false);
                    let iou = rotated_iou(&ahead[0].bbox, &truth(42));
                    assert!(iou > 0.8, "{kind}: {iou} {:?} instead of {:?}", ahead[0].bbox, truth(42));
                }
            }
        }
    }
}

#[test]
fn rotated_boxes_of_any_size_keep_their_tracks() {
    let ids = |tracks: &[TrackedObb]| tracks.iter().map(|t| t.track_id).collect::<Vec<_>>();
    for cfg in all() {
        let kind = cfg.kind();
        let sizes = [(4096.0, 1.0), (16384.0, 0.5), (3.0, 1000.0), (50.0, 0.05), (0.2, 0.2), (0.05, 0.05)];
        for ((w, h), (cx, cy, angle)) in
            sizes.into_iter().flat_map(|s| [(1.0, 1.0, 0.0), (700.0, 300.0, 0.7)].map(|p| (s, p)))
        {
            let mut tracker = ObbTracker::new(cfg.clone()).unwrap();
            for _ in 0..6 {
                let tracks = tracker.update(&[turned(ObbBox::new(cx, cy, w, h, angle), 1.0, 0)]);
                assert_eq!(ids(&tracks), [1], "{kind} {w} {h}");
                let (b, long, short) = (tracks[0].bbox, w.max(h), w.min(h));
                assert!((b.w / long - 1.0).abs() < 0.01 && (b.h / short - 1.0).abs() < 0.01, "{kind} {b:?}");
            }
        }
        // A step of less than half a side is the same object, and one of more than a side is not, at any size.
        for (side, (step, want)) in
            [0.05, 50.0].into_iter().flat_map(|s| [(0.4, 1), (1.06, 2)].map(|step| (s, step)))
        {
            let mut tracker = ObbTracker::new(cfg.clone()).unwrap();
            let mut at =
                |cx: f32| ids(&tracker.update(&[turned(ObbBox::new(cx, 1.0, side, side, 0.0), 1.0, 0)]));
            assert_eq!((at(1.0), at(1.0 + step * side)), (vec![1], vec![want]), "{kind} {side} {step}");
        }
        // A threshold of 0 matches boxes that are far apart, as for upright boxes, if the class is the same.
        let mut loose = cfg.clone();
        let shared = loose.shared_mut();
        (shared.match_iou, shared.second_match_iou, shared.tentative_match_iou) = (0.0, 0.0, 0.0);
        let mut tracker = ObbTracker::new(loose).unwrap();
        for cx in [60.0, 160.0] {
            let tracks = tracker.update(&[turned(ObbBox::new(cx, 60.0, 30.0, 10.0, 0.0), 1.0, 0)]);
            assert_eq!(ids(&tracks), [1], "{kind}");
        }
        // Equal boxes reach the highest threshold.
        let mut strict = cfg.clone();
        strict.shared_mut().match_iou = 1.0;
        let mut tracker = ObbTracker::new(strict).unwrap();
        for _ in 0..3 {
            let tracks = tracker.update(&[turned(ObbBox::new(60.0, 60.0, 50.0, 16.0, 0.0), 1.0, 0)]);
            assert_eq!(ids(&tracks), [1], "{kind}");
        }
    }
}

/// Nothing is rounded on the way through a tracker: a still box reaches the highest threshold and stays as it is, also
/// when the detections are what the tracker returned.
#[test]
fn still_rotated_boxes_do_not_change_at_all() {
    let mut rng = Random(3);
    // Small boxes far from the origin, very long ones, and random ones with sides from 0.001 to 100,000.
    let mut boxes = vec![
        ObbBox::new(500.0, 500.0, 45.3, 13.1, 0.0),
        ObbBox::new(8192.0, 8192.0, 0.001, 0.001, 0.0),
        ObbBox::new(0.0, 0.0, 4096.0, 0.001, 0.0),
        ObbBox::new(1.0, 1.0, 16384.0, 0.001, 0.0),
        ObbBox::new(0.0, 0.0, 100_000.0, 0.001, -0.02),
        ObbBox::new(0.0, 0.0, 100_000.0, 0.001, -0.8),
    ];
    // Both ends of the range of angles, for boxes, squares and boxes with the short side first, and an endless turn.
    for angle in [0.0, FRAC_PI_4, FRAC_PI_2, 1.0, 1.345_347_1e32].into_iter().flat_map(|a| [a, -a]) {
        let sides = [(45.3, 13.1), (13.1, 45.3), (9.3, 9.3), (100_000.0, 0.001), (0.001, 100_000.0)];
        boxes.extend(sides.map(|(w, h)| ObbBox::new(500.0, 500.0, w, h, angle)));
    }
    boxes.extend((0..300).map(|_| {
        let [w, h] = [(); 2].map(|_| 10f32.powf(rng.between(-2.99, 5.0)));
        ObbBox::new(rng.between(-9000.0, 9000.0), rng.between(0.0, 9000.0), w, h, rng.between(-4.0, 4.0))
    }));
    let half_turn = std::f64::consts::PI;
    let same = |got: ObbBox, b: ObbBox| {
        let (long, short) = (b.w.max(b.h), b.w.min(b.h));
        // An angle in range stays the same, unless the short side came first. Others are rounded once.
        let kept = b.w > b.h && (-FRAC_PI_2..FRAC_PI_2).contains(&b.angle);
        let (from, period) = match b.w.total_cmp(&b.h) {
            std::cmp::Ordering::Less => (b.angle as f64 + half_turn / 2.0, half_turn),
            std::cmp::Ordering::Equal => (b.angle as f64, half_turn / 2.0),
            std::cmp::Ordering::Greater => (b.angle as f64, half_turn),
        };
        let turns = (got.angle as f64 - from) / period;
        [got.cx, got.cy, got.w, got.h] == [b.cx, b.cy, long, short]
            && (-FRAC_PI_2..FRAC_PI_2).contains(&got.angle)
            && match kept {
                true => got.angle == b.angle,
                // The direction of a box that has turned 1e31 times is anyone's guess.
                false => b.angle.abs() > 1e6 || (turns - turns.round()).abs() * period < 1e-7,
            }
    };
    for mut cfg in all() {
        cfg.shared_mut().match_iou = 1.0;
        for b in &boxes {
            let mut tracker = ObbTracker::new(cfg.clone()).unwrap();
            let mut seen = *b;
            for frame in 0..6 {
                let now = tracker.update(&[turned(seen, 1.0, 0)]);
                for tracks in [now, tracker.forecast(1, false)] {
                    assert_eq!(tracks.iter().map(|t| t.track_id).collect::<Vec<_>>(), [1], "{cfg:?} {b:?}");
                    assert!(same(tracks[0].bbox, *b), "{cfg:?} {b:?} {:?}", tracks[0].bbox);
                    if frame >= 2 {
                        seen = tracks[0].bbox;
                    }
                }
            }
        }
    }
}

/// A box along an axis has many exact descriptions, but `f32` holds none of its quarter turns exactly.
#[test]
fn quarter_turns_of_a_thin_box_are_exact() {
    let (long, thin) = (100_000.0, 0.001);
    for quarter in [0, 1] {
        // Every way to write the same box, with up to two whole turns.
        let ways: Vec<ObbBox> = (-8..=8)
            .map(|k| {
                let (w, h) = if (k + quarter) % 2 == 0 { (long, thin) } else { (thin, long) };
                ObbBox::new(500.0, 500.0, w, h, (k as f64 * std::f64::consts::FRAC_PI_2) as f32)
            })
            .collect();
        for mut cfg in all() {
            cfg.shared_mut().match_iou = 1.0;
            let mut tracker = ObbTracker::new(cfg.clone()).unwrap();
            for b in &ways {
                let tracks = tracker.update(&[turned(*b, 1.0, 0)]);
                assert_eq!(tracks.iter().map(|t| t.track_id).collect::<Vec<_>>(), [1], "{cfg:?} {b:?}");
                let (got, want) = (tracks[0].bbox, -FRAC_PI_2 * quarter as f32);
                assert!(
                    [got.w, got.h] == [long, thin] && (got.angle - want).abs() < 1e-12,
                    "{cfg:?} {b:?} {got:?}"
                );
            }
        }
    }
}

/// Boxes whose corners are beyond the end of `f32` break nothing, and other tracks go on.
#[test]
fn enormous_rotated_boxes_do_no_harm() {
    let mut rng = Random(4);
    for cfg in all() {
        for _ in 0..300 {
            let mut tracker = ObbTracker::new(cfg.clone()).unwrap();
            for x in [40.0, 42.0, 44.0, 46.0, 48.0, 50.0] {
                let mut dets = vec![turned(ObbBox::new(x, 40.0, 30.0, 10.0, 0.3), 0.95, 0)];
                dets.extend((0..3).map(|_| {
                    // Of any size, or so near to the end that the corners are beyond it.
                    let [cx, cy, w, h] = [(); 4].map(|_| {
                        let least = if rng.unit() < 0.5 { -2.9 } else { 37.8 };
                        10f32.powf(rng.between(least, 38.5))
                    });
                    turned(ObbBox::new(cx + 1000.0, cy, w, h, rng.between(-4.0, 4.0)), 0.9, 0)
                }));
                let tracks = tracker.update(&dets);
                assert!(tracks.iter().any(|t| t.track_id == 1 && t.bbox.cx < 60.0), "{cfg:?} {tracks:?}");
            }
        }
    }
}

#[test]
fn rotated_tracks_do_not_depend_on_where_the_scene_points() {
    for seed in 1..=4 {
        let scene = diagonal_lanes(seed, 90, true);
        let turn = 0.7 * seed as f32;
        let (s, c) = turn.sin_cos();
        for cfg in all() {
            let (mut a, mut b) = (ObbTracker::new(cfg.clone()).unwrap(), ObbTracker::new(cfg).unwrap());
            for (t, frame) in scene.iter().enumerate() {
                let mut other = frame.detections.clone();
                for ObbDetection { bbox: b, .. } in &mut other {
                    (b.cx, b.cy, b.angle) = (b.cx * c - b.cy * s, b.cx * s + b.cy * c, b.angle + turn);
                }
                let ids = |tracks: Vec<TrackedObb>| tracks.iter().map(|t| t.track_id).collect::<Vec<_>>();
                assert_eq!(ids(a.update(&frame.detections)), ids(b.update(&other)), "{} {t}", a.kind());
                assert_eq!(a.active_sources(), b.active_sources(), "{} {t}", a.kind());
            }
        }
    }
}

#[test]
fn rotated_tracks_follow_the_camera() {
    let ground: Vec<ObbBox> = (0..12)
        .map(|i| {
            ObbBox::new(
                120.0 + 60.0 * (i % 4) as f32,
                100.0 + 60.0 * (i / 4) as f32,
                50.0,
                14.0,
                0.25 * i as f32,
            )
        })
        .collect();
    // The camera rolls by 14° and shifts by about a box from frame to frame.
    let camera = |t: usize| {
        view((400, 300), 210.0 + 20.0 * (t % 3) as f64, 160.0, 1.0 + 0.02 * t as f64, 0.25 * t as f64)
    };
    let seen = |b: &ObbBox, w: &AffineWarp| {
        let corners = b.corners_f64().map(|[x, y]| {
            let (x, y) = w.apply(x, y);
            [x, y]
        });
        ObbBox::from_corners_f64(&corners).unwrap()
    };
    let gated = OcSortConfig { gmc: folo_vision::GmcMethod::SparseBlockFlow, ..Default::default() };
    for cfg in [TrackerConfig::from(TrackerKind::BotSort), TrackerConfig::OcSort(gated)] {
        let mut tracker = ObbTracker::new(cfg).unwrap();
        // The box of each track, by ID.
        let mut owners = Vec::new();
        for t in 0..20 {
            let warp =
                if t == 0 { AffineWarp::IDENTITY } else { compose(&inverse(&camera(t - 1)), &camera(t)) };
            // A third of the boxes is hidden at any time.
            let shown = (0..ground.len()).filter(|i| t < 4 || (i + t / 3) % 3 != 0);
            let shown: Vec<(usize, ObbBox)> = shown.map(|i| (i, seen(&ground[i], &camera(t)))).collect();
            let detections: Vec<_> = shown.iter().map(|(_, b)| turned(*b, 0.9, 0)).collect();
            let context = FrameContext::new().with_warp(warp).unwrap();
            let tracks = tracker.update_with(&detections, &context).unwrap();
            assert_eq!(tracks.len(), shown.len());
            for (track, source) in tracks.iter().zip(tracker.active_sources()) {
                let (i, b) = shown[source];
                if t == 0 {
                    owners.push(i);
                }
                assert_eq!(owners[track.track_id as usize - 1], i, "{} frame {t}", tracker.kind());
                assert!(rotated_iou(&track.bbox, &b) > 0.97);
            }
            for lost in tracker.coasting_tracks() {
                let b = seen(&ground[owners[lost.track.track_id as usize - 1]], &camera(t));
                assert!(rotated_iou(&lost.track.bbox, &b) > 0.9, "{} frame {t}: {lost:?}", tracker.kind());
            }
        }
    }
}

#[test]
fn the_rotated_tracker_has_the_life_cycle_of_the_others() {
    let boxes = [ObbBox::new(60.0, 60.0, 50.0, 16.0, 0.6), ObbBox::new(75.0, 45.0, 50.0, 16.0, 0.6)];
    for mut cfg in all() {
        *cfg.shared_mut() = TrackConfig { min_hits: 2, track_buffer: 2, ..Default::default() };
        let mut tracker = ObbTracker::new(cfg.clone()).unwrap();
        assert_eq!((tracker.config(), tracker.shared_config().min_hits), (&cfg, 2));
        assert_eq!(tracker.uses_pixels(), cfg.kind() == TrackerKind::BotSort);
        let bad = [
            turned(ObbBox::new(f32::NAN, 0.0, 9.0, 9.0, 0.0), 0.9, 0),
            turned(ObbBox::new(5.0, 5.0, 0.0, 9.0, 0.0), 0.9, 0),
            turned(ObbBox::new(5.0, 5.0, 9.0, 9.0, f32::INFINITY), 0.9, 0),
            turned(ObbBox::new(5.0, 5.0, 9.0, 9.0, 0.0), f32::NAN, 0),
        ];
        assert!(tracker.update(&bad).is_empty());
        let mut frame = boxes.map(|b| turned(b, 0.9, 0)).to_vec();
        frame.extend(bad);
        assert!(tracker.update(&frame).is_empty());
        // The second one is another class now, so a new object.
        frame[1].class = 1;
        let tracks = tracker.update(&frame);
        assert_eq!(tracks.iter().map(|t| (t.track_id, t.hits, t.class_id)).collect::<Vec<_>>(), [(1, 2, 0)]);
        assert_eq!(tracker.active_sources(), [0]);
        let tracks = tracker.update(&frame);
        assert_eq!(tracks.iter().map(|t| (t.track_id, t.class_id)).collect::<Vec<_>>(), [(1, 0), (3, 1)]);
        assert_eq!(tracker.active_tracks(), tracks);

        // Embeddings for another number of detections change nothing.
        let context = FrameContext::new().with_embeddings(&[1.0; 4], 4).unwrap();
        assert!(tracker.update_with(&frame, &context).is_err());
        assert_eq!((tracker.active_tracks(), tracker.frame_id()), (tracks, 4));

        for missed in 1..=2 {
            assert!(tracker.update(&[]).is_empty() && tracker.active_sources().is_empty());
            let coasting = tracker.coasting_tracks();
            assert_eq!((tracker.active_count(), tracker.lost_count(), coasting.len()), (0, 2, 2));
            assert!(coasting.iter().all(|c| c.time_since_update == missed));
            assert!(tracker.track_velocity(1).is_some() && tracker.track_velocity(9).is_none());
            assert_eq!((tracker.forecast(1, true).len(), tracker.forecast(1, false).len()), (2, 0));
        }
        let mut back = tracker.clone();
        assert_eq!(back.update(&frame).iter().map(|t| t.track_id).collect::<Vec<_>>(), [1, 3]);
        assert!(tracker.update(&[]).is_empty() && tracker.lost_count() == 0);
        tracker.reset();
        tracker.update(&frame);
        assert_eq!((tracker.update(&frame)[0].track_id, tracker.frame_id()), (1, 2));

        cfg.shared_mut().min_hits = 0;
        assert!(ObbTracker::new(cfg).is_err());
    }
}

#[test]
fn rotated_boxes_match_by_appearance() {
    // Two boxes of different colors cross while they are hidden, each turned by a quarter.
    let place = |swap: bool| {
        let (a, b) = (ObbBox::new(60.0, 60.0, 40.0, 30.0, 0.5), ObbBox::new(72.0, 66.0, 40.0, 30.0, 0.5));
        if swap { [b, a] } else { [a, b] }
    };
    let picture = |boxes: &[ObbBox; 2]| {
        let mut image = folo_data::Image::new(140, 120, [120; 3]);
        for (b, color) in boxes.iter().zip([[220u8, 30, 30], [30, 60, 220]]) {
            let (s, c) = b.angle.sin_cos();
            for (i, p) in image.data.as_chunks_mut::<3>().0.iter_mut().enumerate() {
                let (x, y) = ((i % 140) as f32 + 0.5 - b.cx, (i / 140) as f32 + 0.5 - b.cy);
                if (x * c + y * s).abs() < 0.5 * b.w && (y * c - x * s).abs() < 0.5 * b.h {
                    *p = color;
                }
            }
        }
        image
    };
    for with_reid in [false, true] {
        let cfg = BotSortConfig {
            with_reid,
            proximity_iou: 0.1,
            gmc: folo_vision::GmcMethod::None,
            ..Default::default()
        };
        let mut tracker = ObbTracker::new(TrackerConfig::BotSort(cfg)).unwrap();
        let mut ids = Vec::new();
        for t in 0..8 {
            let boxes = place(t >= 5);
            let image = picture(&boxes);
            let context = FrameContext::new().with_image(&image).unwrap();
            let shown = if (3..5).contains(&t) {
                vec![]
            } else {
                boxes.map(|b| turned(redescribe(b, t), 0.9, 0)).to_vec()
            };
            let tracks = tracker.update_with(&shown, &context).unwrap();
            if t == 2 || t == 5 {
                let sources = tracker.active_sources();
                ids.push(tracks.iter().map(|t| t.track_id).zip(sources).collect::<Vec<_>>());
            }
        }
        // By color the tracks go with the boxes, and without it they stay at their places.
        assert_eq!(ids[1], if with_reid { ids[0].clone() } else { vec![(1, 1), (2, 0)] });
    }
}
