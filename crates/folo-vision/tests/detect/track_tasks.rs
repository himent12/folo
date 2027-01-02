//! Tracking of masks, keypoints, and rotated boxes (`Trackable`, `PoseSmoother`, `ObbTracker`).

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

struct Unique {
    detection: Detection,
    index: usize,
}
impl Trackable for Unique {
    fn detection(&self) -> Detection {
        self.detection
    }
}

fn turned(bbox: ObbBox, score: f32, class: u32) -> ObbDetection {
    ObbDetection { bbox, score, class }
}

fn all() -> Vec<TrackerConfig> {
    TrackerKind::ALL
        .map(TrackerConfig::from)
        .into_iter()
        .chain([TrackerConfig::OcSort(OcSortConfig { use_low_scores: true, ..Default::default() })])
        .collect()
}

fn segment(id: usize, x: f32, y: f32, score: f32, class: u32) -> SegDetection {
    let mut px = vec![0.0; 320 * 120];
    for (i, j) in (0..40 * 60).map(|k| (k % 40, k / 40)) {
        if i / 8 != id || j / 8 != id {
            px[(y as usize + j) * 320 + x as usize + i] = 1.0;
        }
    }
    SegDetection {
        detection: det(x, y, x + 40., y + 60., score, class),
        mask: BitMask::from_values(&px, 320, 120, 0.5),
        probs: None,
        polygons: Some(vec![vec![[x, y], [x + 40., y + 60.]]]),
    }
}

#[test]
fn trackable_objects_masks_and_pose_smoothing() {
    // 1. Generic Trackable parity with update_with + rollback on error
    let cfgs = TrackerKind::ALL
        .map(TrackerConfig::from)
        .into_iter()
        .chain([TrackerConfig::BotSort(BotSortConfig { with_reid: true, ..Default::default() })]);
    let mut rng = Random(5);
    for cfg in cfgs {
        let (mut tr, mut plain) =
            (MultiObjectTracker::new(cfg.clone()).unwrap(), MultiObjectTracker::new(cfg).unwrap());
        for (t, mut fr) in dancers(3, 40).into_iter().enumerate() {
            if t % 20 == 19 {
                fr.detections.clear();
            }
            fr.detections.insert(0, det(5., 5., 40., 90., 0.05, 0));
            fr.detections.push(det(9., 5., 9., 90., 0.9, 0));
            let looks: Vec<f32> = (0..3 * fr.detections.len()).map(|_| rng.between(-1., 1.)).collect();
            let ctx = FrameContext::new().with_embeddings(&looks, 3).unwrap();
            let objs: Vec<_> = fr
                .detections
                .iter()
                .enumerate()
                .map(|(index, &detection)| Unique { detection, index })
                .collect();
            let tracked = tr.update_objects(objs, &ctx).unwrap();
            assert_eq!(
                tracked.iter().map(|t| t.track).collect::<Vec<_>>(),
                plain.update_with(&fr.detections, &ctx).unwrap()
            );
            assert_eq!(tracked.iter().map(|t| t.object.index).collect::<Vec<_>>(), plain.active_sources());
            assert!(tracked.iter().all(|u| u.object.detection == fr.detections[u.object.index]
                && Some(u.velocity) == plain.track_velocity(u.track.track_id)));
        }
        let before = tr.active_tracks();
        assert!(
            tr.update_objects(
                Vec::<Unique>::new(),
                &FrameContext::new().with_embeddings(&[1., 2.], 2).unwrap()
            )
            .is_err()
        );
        assert_eq!((tr.active_tracks(), tr.frame_id()), (before, 40));
    }

    // 2. Masks stay with their objects through crossing & occlusion
    for kind in TrackerKind::ALL {
        let (mut tr, none) = (MultiObjectTracker::new(kind).unwrap(), FrameContext::new());
        for t in 0..24 {
            let step = 8. * t as f32;
            let mut fr = vec![
                segment(0, 10. + step, 10., 0.9, 0),
                segment(1, 230. - step, 40., 0.85, 0),
                segment(2, 14. + step, 14., 0.8, 1),
            ];
            let hidden = (16..20).contains(&t);
            if hidden {
                fr.remove(1);
            }
            fr.rotate_left(t % 2);
            let tracked = tr.update_segments(fr, &none).unwrap();
            assert_eq!(
                tracked.iter().map(|x| x.track.track_id).collect::<Vec<_>>(),
                if hidden { vec![1, 3] } else { vec![1, 2, 3] }
            );
            for x in &tracked {
                let id = x.track.track_id as usize - 1;
                assert_eq!(
                    x.object,
                    segment(
                        id,
                        x.object.detection.bbox.x1,
                        x.object.detection.bbox.y1,
                        x.track.score,
                        x.track.class_id
                    )
                );
            }
            assert_eq!(tr.coasting_tracks().len(), hidden as usize);
        }
    }

    // 3. Keypoints & PoseSmoother (occlusion, NaN safety, reset, order invariance)
    let dist = |a: &Keypoint, b: &Keypoint| (a.x - b.x).hypot(a.y - b.y);
    let person = |t: usize| {
        let (x, hand) = (40. + 6. * t as f32, 20. * (0.15 * t as f32).sin());
        let at = |dx, dy| Keypoint { x: x + dx, y: 50. + dy, score: 0.9 };
        (Xyxy::new(x, 50., x + 60., 230.), [at(30., 15.), at(50., 80. + hand), at(20., 175.)])
    };
    let (mut tr, mut rng) = (MultiObjectTracker::new(TrackerKind::ByteTrack).unwrap(), Random(11));
    let (mut sm, mut off, mut raw, mut steady) =
        (PoseSmoother::new(0.6).unwrap(), PoseSmoother::new(0.0).unwrap(), 0., 0.);
    for t in 0..50 {
        let (b, truth) = person(t);
        let mut seen =
            truth.map(|k| Keypoint { x: k.x + rng.between(-4., 4.), y: k.y + rng.between(-4., 4.), ..k });
        let guess = t % 10 == 9;
        if guess {
            seen[2] = Keypoint { x: seen[2].x + 45., y: seen[2].y - 40., score: 0.05 };
        }
        let fr = vec![
            PoseDetection { detection: det(400., 40., 460., 220., 0.7, 0), keypoints: vec![] },
            PoseDetection {
                detection: Detection { bbox: b, score: 0.9, class: 0 },
                keypoints: seen.to_vec(),
            },
        ];
        let mut tracked: Vec<TrackedPose> = tr.update_poses(fr, &FrameContext::new()).unwrap();
        let same = tracked.clone();
        off.smooth(&mut tracked);
        assert_eq!(tracked, same);
        sm.smooth(&mut tracked);
        let got = &tracked[0].object.keypoints;
        if guess {
            assert!(dist(&got[2], &truth[2]) < 12.0 && dist(&seen[2], &truth[2]) > 50.0);
        } else if t > 5 {
            for i in 0..3 {
                raw += dist(&seen[i], &truth[i]);
                steady += dist(&got[i], &truth[i]);
            }
        }
    }
    assert!(steady < 0.75 * raw);
    let mut one = |sm: &mut PoseSmoother, x: f32, away: bool| {
        let mut ps = tr
            .update_poses(
                vec![PoseDetection {
                    detection: Detection { bbox: person(50).0, score: 0.9, class: 0 },
                    keypoints: vec![Keypoint { x, y: 60., score: 0.5 }],
                }],
                &FrameContext::new(),
            )
            .unwrap();
        sm.smooth(if away { &mut ps[..0] } else { &mut ps });
        ps[0].object.keypoints[0].x
    };
    one(&mut sm, 420., true);
    assert!(
        one(&mut sm, 420., false) == 420.
            && one(&mut sm, f32::NAN, false).is_nan()
            && one(&mut sm, 430., false) == 430.
    );
    assert!((433.0..438.0).contains(&one(&mut sm, 440., false)));
    sm.reset();
    assert_eq!(one(&mut sm, 450., false), 450.);
    for bad in [-0.1, 1.0, f32::NAN] {
        assert!(PoseSmoother::new(bad).is_err());
    }
    let (mut s1, mut s2, bbox) =
        (PoseSmoother::new(0.5).unwrap(), PoseSmoother::new(0.5).unwrap(), Xyxy::new(80., 40., 160., 200.));
    for step in 0..3 {
        let mut ps: Vec<_> = (1..=5)
            .map(|id| TrackedPose {
                track: TrackedDetection { track_id: id, age: 9, hits: 9, class_id: 0, score: 0.9, bbox },
                velocity: (0., 0.),
                object: PoseDetection {
                    detection: Detection { bbox, score: 0.9, class: 0 },
                    keypoints: vec![Keypoint { x: 90. + (id * step % 5) as f32, y: 60., score: 0.5 }],
                },
            })
            .collect();
        let mut rev: Vec<_> = ps.iter().rev().cloned().collect();
        s1.smooth(&mut ps);
        s2.smooth(&mut rev);
        rev.reverse();
        assert_eq!(ps, rev);
    }
}

#[test]
fn obb_tracker_invariance_turning_rotation_and_camera_motion() {
    // Redescription invariance + diagonal_lanes beats upright
    let scene = diagonal_lanes(2, 40, false);
    let mut rng = Random(9);
    for cfg in all() {
        let (mut a, mut b) = (ObbTracker::new(cfg.clone()).unwrap(), ObbTracker::new(cfg).unwrap());
        for fr in &scene {
            let mut other = fr.detections.clone();
            other.iter_mut().for_each(|d| d.bbox = redescribe(d.bbox, (rng.unit() * 10.0) as i32 - 5));
            let (ta, tb) = (a.update(&fr.detections), b.update(&other));
            assert_eq!((a.active_sources(), ta.len()), (b.active_sources(), tb.len()));
            for (x, y) in ta.iter().zip(&tb) {
                assert!(
                    (x.track_id, x.hits, x.age) == (y.track_id, y.hits, y.age)
                        && x.bbox.to_array().iter().zip(y.bbox.to_array()).all(|(p, q)| (p - q).abs() < 0.01)
                );
                assert!(x.bbox.w > x.bbox.h && (-FRAC_PI_2..FRAC_PI_2).contains(&x.bbox.angle));
            }
        }
    }
    for kind in TrackerKind::ALL {
        let (mut rot, mut up) = (Errors::default(), Errors::default());
        for s in [1, 2].map(|seed| diagonal_lanes(seed, 70, false)) {
            rot += follow_turned(&mut ObbTracker::new(kind).unwrap(), &s);
            up += follow_upright(&mut MultiObjectTracker::new(kind).unwrap(), &s);
        }
        assert!(10 * rot.switches <= up.switches && rot.missed * 100 <= rot.objects);
    }

    // Continuously turning boxes (including square) + forecast + rotation equivariance
    for (w, h, rate) in [(90., 20., 0.42), (41., 41., 0.2)] {
        for cfg in all() {
            let (mut tr, mut rng) = (ObbTracker::new(cfg).unwrap(), Random(4));
            let truth = |t: usize| ObbBox::new(100. + 3. * t as f32, 90., w, h, 0.3 + rate * t as f32);
            for t in 0..60 {
                let found =
                    ObbBox { w: w + rng.between(-1.5, 1.5), h: h + rng.between(-1.5, 1.5), ..truth(t) };
                let hidden = (40..44).contains(&t);
                let det_one = [turned(redescribe(found, (rng.unit() * 6.0) as i32), 0.9, 0)];
                let ts = tr.update(if hidden { &[] } else { &det_one });
                if t > 12 && !hidden {
                    assert!(ts[0].track_id == 1 && rotated_iou(&ts[0].bbox, &truth(t)) > 0.8);
                }
                if t == 39 {
                    assert!(rotated_iou(&tr.forecast(3, false)[0].bbox, &truth(42)) > 0.8);
                }
            }
        }
    }
    let (sc, (s, c)) = (diagonal_lanes(2, 60, true), 1.4f32.sin_cos());
    for cfg in all() {
        let (mut a, mut b) = (ObbTracker::new(cfg.clone()).unwrap(), ObbTracker::new(cfg).unwrap());
        for fr in &sc {
            let mut other = fr.detections.clone();
            other.iter_mut().for_each(|ObbDetection { bbox: b, .. }| {
                (b.cx, b.cy, b.angle) = (b.cx * c - b.cy * s, b.cx * s + b.cy * c, b.angle + 1.4)
            });
            let ids = |ts: Vec<TrackedObb>| ts.iter().map(|t| t.track_id).collect::<Vec<_>>();
            assert_eq!(
                (ids(a.update(&fr.detections)), a.active_sources()),
                (ids(b.update(&other)), b.active_sources())
            );
        }
    }

    // Rolling camera warp + coasting
    let ground: Vec<_> = (0..8)
        .map(|i| {
            ObbBox::new(120. + 60. * (i % 4) as f32, 100. + 60. * (i / 4) as f32, 50., 14., 0.25 * i as f32)
        })
        .collect();
    let cam =
        |t: usize| view((400, 300), 210. + 20. * (t % 3) as f64, 160., 1. + 0.02 * t as f64, 0.25 * t as f64);
    let seen = |b: &ObbBox, w: &AffineWarp| {
        ObbBox::from_corners_f64(&b.corners_f64().map(|[x, y]| {
            let (x, y) = w.apply(x, y);
            [x, y]
        }))
        .unwrap()
    };
    for cfg in [
        TrackerConfig::from(TrackerKind::BotSort),
        TrackerConfig::OcSort(OcSortConfig {
            gmc: folo_vision::GmcMethod::SparseBlockFlow,
            ..Default::default()
        }),
    ] {
        let (mut tr, mut owners) = (ObbTracker::new(cfg).unwrap(), Vec::new());
        for t in 0..16 {
            let warp = if t == 0 { AffineWarp::IDENTITY } else { compose(&inverse(&cam(t - 1)), &cam(t)) };
            let shown: Vec<_> = (0..ground.len())
                .filter(|i| t < 4 || (i + t / 3) % 3 != 0)
                .map(|i| (i, seen(&ground[i], &cam(t))))
                .collect();
            let dets: Vec<_> = shown.iter().map(|(_, b)| turned(*b, 0.9, 0)).collect();
            let ts = tr.update_with(&dets, &FrameContext::new().with_warp(warp).unwrap()).unwrap();
            for (tk, src) in ts.iter().zip(tr.active_sources()) {
                let (i, b) = shown[src];
                if t == 0 {
                    owners.push(i);
                }
                assert!(owners[tk.track_id as usize - 1] == i && rotated_iou(&tk.bbox, &b) > 0.97);
            }
            for lost in tr.coasting_tracks() {
                assert!(
                    rotated_iou(
                        &lost.track.bbox,
                        &seen(&ground[owners[lost.track.track_id as usize - 1]], &cam(t))
                    ) > 0.9
                );
            }
        }
    }
}

#[test]
fn obb_tracker_extremes_lifecycle_and_reid() {
    let ids = |ts: &[TrackedObb]| ts.iter().map(|t| t.track_id).collect::<Vec<_>>();
    let mut rng = Random(3);
    let mut boxes = vec![
        ObbBox::new(500., 500., 45.3, 13.1, 0.),
        ObbBox::new(8192., 8192., 0.001, 0.001, 0.),
        ObbBox::new(0., 0., 100_000., 0.001, -0.8),
        ObbBox::new(500., 500., 9.3, 9.3, FRAC_PI_4),
        ObbBox::new(500., 500., 100_000., 0.001, 1.345_347_1e32),
    ];
    boxes.extend((0..40).map(|_| {
        ObbBox::new(
            rng.between(-9000., 9000.),
            rng.between(0., 9000.),
            10f32.powf(rng.between(-2.99, 5.)),
            10f32.powf(rng.between(-2.99, 5.)),
            rng.between(-4., 4.),
        )
    }));
    let same = |got: ObbBox, b: ObbBox| {
        let ((s, c), (gs, gc)) = ((b.angle as f64).sin_cos(), (got.angle as f64).sin_cos());
        let (along, across) = ((gs * c - gc * s).abs(), (gc * c + gs * s).abs());
        let off = match b.w.total_cmp(&b.h) {
            std::cmp::Ordering::Less => across,
            std::cmp::Ordering::Equal => along.min(across),
            std::cmp::Ordering::Greater => along,
        };
        let range = -FRAC_PI_2..FRAC_PI_2;
        [got.cx, got.cy, got.w, got.h] == [b.cx, b.cy, b.w.max(b.h), b.w.min(b.h)]
            && range.contains(&got.angle)
            && if b.w > b.h && range.contains(&b.angle) { got.angle == b.angle } else { off < 1e-7 }
    };
    let quarters = |k: i32| (k as f64 * std::f64::consts::FRAC_PI_2) as f32;
    for mut cfg in all() {
        for (w, h) in [(16384., 0.5), (0.05, 0.05)] {
            let mut tr = ObbTracker::new(cfg.clone()).unwrap();
            for _ in 0..4 {
                let ts = tr.update(&[turned(ObbBox::new(700., 300., w, h, 0.7), 1.0, 0)]);
                assert!(ids(&ts) == [1] && (ts[0].bbox.w / w.max(h) - 1.).abs() < 0.01);
            }
        }
        cfg.shared_mut().match_iou = 1.0;
        for b in &boxes {
            let mut tr = ObbTracker::new(cfg.clone()).unwrap();
            for _ in 0..4 {
                let now = tr.update(&[turned(*b, 1.0, 0)]);
                assert!(ids(&now) == [1] && same(now[0].bbox, *b) && same(tr.forecast(1, false)[0].bbox, *b));
            }
        }
        for k in [-2606, -3, 0, 1, 98, 2605] {
            for (w, h) in [(100_000f32, 0.001f32), (0.001, 100_000.0), (9.3, 9.3)] {
                let want = ObbBox::new(
                    500.,
                    500.,
                    w.max(h),
                    w.min(h),
                    if w == h || (k % 2 == 0) == (w > h) { 0.0 } else { -FRAC_PI_2 },
                );
                let mut tr = ObbTracker::new(cfg.clone()).unwrap();
                for b in [
                    ObbBox::new(500., 500., w, h, quarters(k)),
                    ObbBox::new(500., 500., w, h, quarters(k + 2)),
                    want,
                ] {
                    assert_eq!(
                        tr.update(&[turned(b, 1.0, 0)])
                            .iter()
                            .map(|t| (t.track_id, t.bbox))
                            .collect::<Vec<_>>(),
                        [(1, want)]
                    );
                }
            }
        }
    }
    // Enormous boxes near f32::MAX do no harm
    let mut erng = Random(4);
    for cfg in all() {
        for _ in 0..30 {
            let mut tr = ObbTracker::new(cfg.clone()).unwrap();
            for x in [40., 42., 44., 46.] {
                let mut dets = vec![turned(ObbBox::new(x, 40., 30., 10., 0.3), 0.95, 0)];
                dets.extend((0..3).map(|_| {
                    let [cx, cy, w, h] = [(); 4].map(|_| {
                        let lo = if erng.unit() < 0.5 { -2.9 } else { 37.8 };
                        10f32.powf(erng.between(lo, 38.5))
                    });
                    turned(ObbBox::new(cx + 1000., cy, w, h, erng.between(-4., 4.)), 0.9, 0)
                }));
                assert!(tr.update(&dets).iter().any(|t| t.track_id == 1 && t.bbox.cx < 60.0));
            }
        }
    }

    // Lifecycle, invalid inputs, rollback, reset, and OBB ReID appearance crossing
    let bad = [
        turned(ObbBox::new(f32::NAN, 0., 9., 9., 0.), 0.9, 0),
        turned(ObbBox::new(5., 5., 0., 9., 0.), 0.9, 0),
        turned(ObbBox::new(5., 5., 9., 9., f32::INFINITY), 0.9, 0),
        turned(ObbBox::new(5., 5., 9., 9., 0.), f32::NAN, 0),
    ];
    for mut cfg in all() {
        *cfg.shared_mut() = TrackConfig { min_hits: 2, track_buffer: 2, ..Default::default() };
        let mut tr = ObbTracker::new(cfg.clone()).unwrap();
        assert!(tr.uses_pixels() == (cfg.kind() == TrackerKind::BotSort) && tr.update(&bad).is_empty());
        let mut fr: Vec<_> = [ObbBox::new(60., 60., 50., 16., 0.6), ObbBox::new(75., 45., 50., 16., 0.6)]
            .map(|b| turned(b, 0.9, 0))
            .into_iter()
            .chain(bad.iter().cloned())
            .collect();
        assert!(tr.update(&fr).is_empty());
        fr[1].class = 1;
        assert_eq!(ids(&tr.update(&fr)), [1]);
        let t2 = tr.update(&fr);
        assert_eq!(ids(&t2), [1, 3]);
        assert!(tr.update_with(&fr, &FrameContext::new().with_embeddings(&[1.; 4], 4).unwrap()).is_err());
        assert_eq!((tr.active_tracks(), tr.frame_id()), (t2, 4));
        for missed in 1..=2 {
            assert!(
                tr.update(&[]).is_empty()
                    && tr.lost_count() == 2
                    && tr.coasting_tracks().iter().all(|c| c.time_since_update == missed)
            );
        }
        assert!(tr.update(&[]).is_empty() && tr.lost_count() == 0);
        tr.reset();
        tr.update(&fr);
        assert_eq!((tr.update(&fr)[0].track_id, tr.frame_id()), (1, 2));
        cfg.shared_mut().min_hits = 0;
        assert!(ObbTracker::new(cfg).is_err());
    }

    let (a, b) = (ObbBox::new(60., 60., 40., 30., 0.5), ObbBox::new(72., 66., 40., 30., 0.5));
    for with_reid in [false, true] {
        let mut tr = ObbTracker::new(TrackerConfig::BotSort(BotSortConfig {
            with_reid,
            proximity_iou: 0.1,
            gmc: folo_vision::GmcMethod::None,
            ..Default::default()
        }))
        .unwrap();
        let mut snaps = Vec::new();
        for t in 0..8 {
            let bs = if t >= 5 { [b, a] } else { [a, b] };
            let mut im = folo_data::Image::new(140, 120, [120; 3]);
            for (ob, col) in bs.iter().zip([[220u8, 30, 30], [30, 60, 220]]) {
                let (s, c) = ob.angle.sin_cos();
                for (i, p) in im.data.as_chunks_mut::<3>().0.iter_mut().enumerate() {
                    let (x, y) = ((i % 140) as f32 + 0.5 - ob.cx, (i / 140) as f32 + 0.5 - ob.cy);
                    if (x * c + y * s).abs() < 0.5 * ob.w && (y * c - x * s).abs() < 0.5 * ob.h {
                        *p = col;
                    }
                }
            }
            let shown = if (3..5).contains(&t) {
                vec![]
            } else {
                bs.map(|ob| turned(redescribe(ob, t), 0.9, 0)).to_vec()
            };
            let ts = tr.update_with(&shown, &FrameContext::new().with_image(&im).unwrap()).unwrap();
            if t == 2 || t == 5 {
                snaps.push(ts.iter().map(|x| x.track_id).zip(tr.active_sources()).collect::<Vec<_>>());
            }
        }
        assert_eq!(snaps[1], if with_reid { snaps[0].clone() } else { vec![(1, 1), (2, 0)] });
    }
}
