//! `skip_frames`: a tracker that did not see every camera frame.

use folo_vision::boxes::box_iou;
use folo_vision::obb::{ObbBox, ObbDetection};
use folo_vision::track::{
    BotSortConfig, ByteTracker, FrameContext, MultiObjectTracker, ObbTracker, OcSortConfig, TrackConfig,
    TrackPriorBox, TrackerConfig, TrackerKind,
};
use folo_vision::{Detection, Xyxy};

use crate::common::det;

fn configs(track: TrackConfig) -> [TrackerConfig; 3] {
    [
        TrackerConfig::ByteTrack(track.clone()),
        TrackerConfig::BotSort(BotSortConfig { track: track.clone(), ..Default::default() }),
        TrackerConfig::OcSort(OcSortConfig { track, ..Default::default() }),
    ]
}

fn people(t: u32) -> Vec<Detection> {
    let (t, s) = (t as f32, (t as f32 * 2.3).sin());
    vec![
        det(50. + 3. * t + s, 40., 90. + 3.2 * t, 140. + 0.4 * t, 0.9, 0),
        det(900. - 9. * t, 200. + s, 950. - 9. * t, 330., 0.8, 0),
        det(500., 400., 560., 520. + s, 0.7, 0),
    ]
}

fn turned(ds: &[Detection]) -> Vec<ObbDetection> {
    ds.iter()
        .map(|d| {
            let b = d.bbox;
            ObbDetection {
                bbox: ObbBox {
                    cx: (b.x1 + b.x2) / 2.,
                    cy: (b.y1 + b.y2) / 2.,
                    w: b.y2 - b.y1,
                    h: b.x2 - b.x1,
                    angle: 1.2,
                },
                score: d.score,
                class: d.class,
            }
        })
        .collect()
}

fn person(x: f32) -> Detection {
    det(x, 100., x + 40., 200., 0.9, 0)
}

fn ids(tr: &mut ByteTracker, skipped: u32, found: &[Detection]) -> Vec<u64> {
    tr.skip_frames(skipped);
    let mut ts = tr.update(found);
    ts.sort_by(|a, b| a.bbox.x1.total_cmp(&b.bbox.x1));
    ts.iter().map(|t| t.track_id).collect()
}

#[test]
fn skip_frames_equivalence_buffers_and_u32_limits() {
    let still = [person(100.)];
    // 1. Equivalence with empty updates (upright + OBB) + moving walker ID
    for kind in TrackerKind::ALL {
        for pause in [0, 2, 25] {
            let mut skips = MultiObjectTracker::new(kind).unwrap();
            (0..12).for_each(|t| drop(skips.update(&people(t))));
            let mut empty = skips.clone();
            (0..pause).for_each(|_| drop(empty.update(&[])));
            skips.skip_frames(pause / 2);
            skips.skip_frames(pause - pause / 2);
            for t in 12 + pause..16 + pause {
                let mut found = people(t);
                if t == 12 + pause {
                    found.remove(1);
                }
                let tracks = skips.update(&found);
                assert_eq!(
                    (&tracks, skips.coasting_tracks(), skips.forecast(3, true), skips.frame_id()),
                    (
                        &empty.update(&found),
                        empty.coasting_tracks(),
                        empty.forecast(3, true),
                        u64::from(t) + 1
                    )
                );
            }
        }
        let mut o_sk = ObbTracker::new(kind).unwrap();
        (0..12).for_each(|t| drop(o_sk.update(&turned(&people(t)))));
        let mut o_em = o_sk.clone();
        (0..9).for_each(|_| drop(o_em.update(&[])));
        o_sk.skip_frames(9);
        assert_eq!(o_sk.update(&turned(&people(21))), o_em.update(&turned(&people(21))));

        let walker = |t: u32| [det(20. + 8. * t as f32, 50., 60. + 8. * t as f32, 150., 0.9, 0)];
        let res = [0, 14].map(|told| {
            let mut tr = MultiObjectTracker::new(kind).unwrap();
            (0..20).for_each(|t| drop(tr.update(&walker(t))));
            tr.skip_frames(told);
            tr.update(&walker(34))[0].track_id
        });
        assert_eq!(res, [2, 1]);
    }

    // 2. Buffer expiry, min_hits, error rollback, and u32::MAX saturation
    for (track_buffer, pause, misses, id) in
        [(5, 20, 1, 1), (5, 20, 2, 2), (0, 20, 1, 2), (u32::MAX, u32::MAX, 1, 1)]
    {
        for cfg in configs(TrackConfig { track_buffer, ..Default::default() }) {
            let mut tr = MultiObjectTracker::new(cfg).unwrap();
            (0..3).for_each(|_| drop(tr.update(&still)));
            tr.skip_frames(pause);
            (0..misses).for_each(|_| assert!(tr.update(&[]).is_empty()));
            assert_eq!((tr.lost_count(), tr.update(&still)[0].track_id), (usize::from(id == 1), id));
        }
    }
    let unsure = [Detection { score: 0.3, ..still[0] }];
    let mut bt = ByteTracker::default();
    bt.update(&still);
    let mut missed = bt.clone();
    bt.skip_frames(1);
    missed.update(&[]);
    assert!(bt.update(&unsure).len() == 1 && missed.update(&unsure).is_empty());

    for cfg in configs(TrackConfig { min_hits: 2, ..Default::default() }) {
        let mut tr = MultiObjectTracker::new(cfg).unwrap();
        assert!(tr.update(&still).is_empty());
        tr.skip_frames(3);
        let ts = tr.update(&still);
        assert_eq!((ts[0].track_id, ts[0].age, ts[0].hits), (1, 5, 2));
    }
    for kind in TrackerKind::ALL {
        let mut tr = MultiObjectTracker::new(kind).unwrap();
        tr.skip_frames(4);
        let first = tr.update(&still);
        tr.skip_frames(2);
        assert!(
            tr.update_with(&still, &FrameContext::new().with_embeddings(&[1., 0., 0., 1.], 2).unwrap())
                .is_err()
        );
        assert_eq!((tr.frame_id(), tr.active_tracks()), (5, first));
        assert_eq!((tr.update(&still)[0].age, tr.frame_id()), (4, 8));
        tr.skip_frames(u32::MAX);
        tr.skip_frames(u32::MAX);
        let sat = tr.update(&still);
        assert!(
            sat[0].track_id == 1 && sat[0].age == u32::MAX && box_iou(&sat[0].bbox, &still[0].bbox) > 0.9
        );
    }
}

#[test]
fn skip_frames_priors_single_sighting_gating_and_priority() {
    let mut pt = ByteTracker::default();
    (0..3).for_each(|_| drop(pt.update(&[person(100.)])));
    pt.skip_frames(4);
    pt.update_with_priors(
        &[],
        &[TrackPriorBox { track_id: 1, predicted_bbox: Xyxy::new(150., 100., 190., 200.), trust: 1.0 }],
    );
    let (vx, vy) = pt.track_velocity(1).unwrap();
    assert!((vx - 10.0).abs() < 1e-3 && vy.abs() < 1e-3);

    let mut wt = ByteTracker::default();
    assert_eq!(ids(&mut wt, 0, &[person(20.)]), [1]);
    for k in 1..5 {
        assert_eq!(ids(&mut wt, 10, &[person(20. + 38.5 * k as f32)]), [1]);
        assert!((wt.track_velocity(1).unwrap().0 - 3.5).abs() < 0.01);
    }

    let follows = |cfg: TrackConfig, skipped, next| {
        let mut tr = ByteTracker::new(cfg).unwrap();
        tr.update(&[person(200.)]);
        ids(&mut tr, skipped, &[next]) == [1]
    };
    let moved = |dx: f32, dy: f32| det(200. + dx, 100. + dy, 240. + dx, 200. + dy, 0.9, 0);
    let high = |h: f32| det(250., 150. - h / 2., 290., 150. + h / 2., 0.9, 0);
    for (next, ok) in [
        (moved(54., 0.), true),
        (moved(56., 0.), false),
        (moved(-43., 33.), true),
        (moved(-45., 34.), false),
        (high(71.), true),
        (high(69.), false),
        (high(142.), true),
        (high(144.), false),
        (Detection { score: 0.4, ..moved(50., 0.) }, false),
    ] {
        assert_eq!(follows(TrackConfig::default(), 10, next), ok);
    }
    for class_aware in [true, false] {
        assert_eq!(
            follows(
                TrackConfig { class_aware, ..Default::default() },
                10,
                Detection { class: 1, ..moved(50., 0.) }
            ),
            !class_aware
        );
    }
    for (skipped, dx, ok) in [(90, 200., true), (91, 200., false), (91, 5., true)] {
        assert_eq!(follows(TrackConfig::default(), skipped, moved(dx, 0.)), ok);
    }

    // Aspect/min_hits boundaries, waiting track, older-track priority, input-order invariance
    for (min_hits, w, h, ok) in [
        (1, 8.1, 100., true),
        (1, 7.9, 100., false),
        (1, 199., 100., true),
        (1, 201., 100., false),
        (2, 11.9, 100., false),
        (2, 12.1, 100., true),
    ] {
        let mut t = ByteTracker::new(TrackConfig { min_hits, ..Default::default() }).unwrap();
        t.update(&[person(200.)]);
        t.skip_frames(10);
        let ts = t
            .update(&[det(270. - w / 2., 150. - h / 2., 270. + w / 2., 150. + h / 2., 0.9, 0), person(146.)]);
        assert_eq!(ts.iter().find(|t| t.track_id == 1).unwrap().bbox.center().0 > 220., ok);
    }
    let mut tm = ByteTracker::default();
    tm.update(&[person(200.)]);
    tm.update(&[]);
    assert_eq!(ids(&mut tm, 10, &[person(250.)]), [2]);

    for hidden in [false, true] {
        let mut t = ByteTracker::default();
        for (k, x) in [0., 35., 70.].into_iter().enumerate() {
            assert_eq!(ids(&mut t, if k == 0 { 0 } else { 10 }, &[person(x)]), [1]);
        }
        if hidden {
            assert_eq!(ids(&mut t, 10, &[person(170.)]), [2]);
        } else {
            assert_eq!(ids(&mut t, 10, &[person(105.), person(170.)]), [1, 2]);
        }
        assert_eq!(ids(&mut t, 10, &[person(145.)]), [1]);
    }

    let first = [(0., 0.9), (100., 0.8), (300., 0.7), (400., 0.65)]
        .map(|(x, score)| Detection { score, ..person(x) });
    let second = [person(52.), person(145.), person(352.)];
    for turn in 0..6 {
        let (mut a, mut b) = (first, second);
        a.rotate_left(turn % 4);
        b.rotate_left(turn % 3);
        let mut t = ByteTracker::default();
        assert_eq!(
            (ids(&mut t, 0, &a), ids(&mut t, 10, &b), t.coasting_tracks()[0].track.track_id),
            (vec![1, 2, 3, 4], vec![1, 2, 4], 3)
        );
    }
}
