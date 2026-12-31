//! BoT-SORT, OC-SORT, camera motion compensation, appearance, and the interface over all trackers.

use folo_data::Image;
use folo_vision::model::HeadMode;
use folo_vision::track::{
    APPEARANCE_DIM, AffineWarp, BotSortConfig, BotSortTracker, ByteTracker, CameraMotion, CoastingTrack,
    FrameContext, GmcMethod, MultiObjectTracker, OcSortConfig, OcSortTracker, TrackConfig, TrackerConfig,
    TrackerKind, describe,
};
use folo_vision::{Detection, PredictConfig, Predictor, Xyxy};

use crate::common::{det, fused_v1};
use crate::track_scenes::{
    Errors, Frame, Ground, Random, compose, dancers, follow, inverse, moving_camera, view,
};

/// The largest error of `got` over the corners of a picture.
fn corner_error(got: &AffineWarp, want: &AffineWarp, (w, h): (f64, f64)) -> f64 {
    [(0.0, 0.0), (w, 0.0), (0.0, h), (w, h)]
        .map(|(x, y)| {
            let (g, t) = (got.apply(x, y), want.apply(x, y));
            (g.0 - t.0).hypot(g.1 - t.1)
        })
        .into_iter()
        .fold(0.0, f64::max)
}

fn errors(cfg: impl Into<TrackerConfig>, scene: &[Frame]) -> Errors {
    follow(&mut MultiObjectTracker::new(cfg).unwrap(), scene)
}

#[test]
fn camera_motion_is_measured_to_a_pixel() {
    let (ground, size) = (Ground::new(700, 3), (400u32, 260u32));
    let views = [
        view(size, 330.0, 340.0, 1.0, 0.0),
        view(size, 330.0, 340.0, 1.0, 0.0),
        view(size, 362.5, 331.0, 1.0, 0.0),
        view(size, 362.5, 331.0, 1.05, 0.0),
        view(size, 350.0, 345.0, 1.05, 0.03),
        view(size, 310.0, 320.0, 0.99, 0.0),
    ];
    let mut camera = CameraMotion::new();
    // Something large with a pattern of its own crosses the picture against the camera.
    let object = |i: usize| Xyxy::new(90.0 + 30.0 * i as f32, 60.0, 200.0 + 30.0 * i as f32, 220.0);
    for (i, v) in views.iter().enumerate() {
        let (mut image, o) = (ground.picture(size.0, size.1, v), object(i));
        for k in 0..88i64 {
            let (x, y) = (o.x1 as i64 + k % 8 * 14, o.y1 as i64 + k / 8 * 15);
            image.fill_rect(x, y, x + 14, y + 15, if (k + k / 8) % 2 == 0 { [230; 3] } else { [20; 3] });
        }
        if i % 2 == 1 {
            // The exposure changes too.
            image.data.iter_mut().for_each(|p| *p = (*p as f32 * 0.85) as u8 + 12);
        }
        let got = camera.estimate(size.0, size.1, &image.data, &[o]).unwrap();
        let want = if i == 0 { AffineWarp::IDENTITY } else { compose(&inverse(&views[i - 1]), v) };
        let error = corner_error(&got, &want, (400.0, 260.0));
        assert!(error < 1.0, "frame {i}: off by {error} pixels, {got:?} instead of {want:?}");
    }

    // Nothing to hold on to, another size, a cut to another place, and a picture that is too small.
    let first = ground.picture(size.0, size.1, &views[0]);
    let other = Ground::new(700, 99).picture(size.0, size.1, &views[0]);
    let mut check = |image: &Image| camera.estimate(image.width, image.height, &image.data, &[]).unwrap();
    for image in [&Image::new(400, 260, [90; 3]), &first, &other, &ground.picture(300, 260, &views[0])] {
        assert_eq!(check(image), AffineWarp::IDENTITY);
    }
    assert_eq!(check(&Image::new(40, 30, [9; 3])), AffineWarp::IDENTITY);
    assert!(camera.estimate(400, 260, &first.data[1..], &[]).is_err());
}

#[test]
fn camera_motion_is_found_in_a_narrow_picture() {
    // 16 pixels wide on the coarsest level, where a shift leaves less than one block of 16.
    let (ground, size) = (Ground::new(900, 3), (64, 320));
    let mut camera = CameraMotion::new();
    let [_, got] = [450.0, 474.0].map(|x| {
        let image = ground.picture(size.0, size.1, &view(size, x, 450.0, 0.5, 0.0));
        camera.estimate(size.0, size.1, &image.data, &[]).unwrap()
    });
    assert!(corner_error(&got, &AffineWarp::translation(-12.0, 0.0), (64.0, 320.0)) < 1.0, "{got:?}");
}

#[test]
fn a_small_shake_in_front_of_tiles_stays_small() {
    // A far shift that lines the tiles up exactly fits better than the real one, which falls between two pixels.
    let (w, h) = (640i64, 480i64);
    let picture = |kind: usize, tile: i64, (dx, dy): (i64, i64)| {
        let mut image = Image::new(w as u32, h as u32, [0; 3]);
        for (i, p) in image.data.as_chunks_mut().0.iter_mut().enumerate() {
            let (x, y) = (i as i64 % w - dx + 7200, i as i64 / w - dy + 7200);
            let (half, row) = (tile / 2, y / (tile / 2));
            let light = match kind {
                0 => (x / half + row) % 2 == 0,
                1 => y % half < 2 || (x + row % 2 * half) % tile < 2,
                _ => x % tile >= half || y % (tile * 3 / 2) >= tile,
            };
            *p = [if light { 200 } else { 70 }; 3];
        }
        image
    };
    // The kind, the tile, the camera motion, and how far the estimate is off.
    let mut cases = vec![(0, 38, (2, 0)), (1, 94, (5, 2))];
    for (kind, tile) in [24, 48, 80].iter().flat_map(|&t| [0, 1, 2].map(|kind| (kind, t))) {
        cases.extend([(0, 0), (4, 0), (10, 0), (0, 6)].map(|d| (kind, tile, d)));
    }
    let errors = cases.iter().map(|&(kind, tile, d)| {
        let mut camera = CameraMotion::new();
        let [_, got] = [(0, 0), d].map(|d| picture(kind, tile, d)).map(|i| {
            let warp = camera.estimate(i.width, i.height, &i.data, &[]);
            warp.unwrap()
        });
        ((got.tx - d.0 as f64).hypot(got.ty - d.1 as f64), kind, tile, d)
    });
    let wrong: Vec<_> = errors.filter(|e| e.0 >= 1.0).collect();
    // The two that once went wrong by several tiles must be right, and of the others nearly all.
    assert!(wrong.iter().all(|e| e.0 <= e.2 as f64 && ![38, 94].contains(&e.2)), "{wrong:?}");
    assert!(10 * wrong.len() <= cases.len(), "{wrong:?}");
}

#[test]
fn a_long_pan_over_lines_of_text_is_found() {
    // From afar the lines repeat, so short shifts look good too. Up close only the right one fits.
    let (w, h) = (640i64, 480i64);
    let page = |line: i64, stroke: i64, (dx, dy): (i64, i64)| {
        let mut image = Image::new(w as u32, h as u32, [200; 3]);
        for (i, p) in image.data.as_chunks_mut().0.iter_mut().enumerate() {
            let (x, y) = (i as i64 % w - dx + 7200, i as i64 / w - dy + 7200);
            let seed = (x / stroke) as u64 * 7919 + (y / line) as u64 * 104729;
            if y % line < line / 2 && seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 62 != 0 {
                *p = [70; 3];
            }
        }
        image
    };
    for (line, stroke, d) in [(48, 3, (24, 70)), (56, 4, (0, 80))] {
        let mut camera = CameraMotion::new();
        let [_, got] = [(0, 0), d]
            .map(|d| page(line, stroke, d))
            .map(|i| camera.estimate(i.width, i.height, &i.data, &[]).unwrap());
        let error = (got.tx - d.0 as f64).hypot(got.ty - d.1 as f64);
        assert!(error < 1.0, "lines of {line}, moved by {d:?}: {got:?}");
    }
}

#[test]
fn camera_motion_never_spans_more_than_one_frame() {
    let (ground, size) = (Ground::new(700, 3), (192, 160));
    // Shifts of the picture and of the box, whether pixels are known, and the camera motion if it is.
    type Step = (f64, f32, bool, Option<f64>);
    let oc = OcSortConfig { gmc: GmcMethod::SparseBlockFlow, ..Default::default() };
    let ids = |steps: [Step; 3]| {
        [TrackerKind::BotSort.into(), TrackerConfig::OcSort(oc.clone())].map(|cfg| {
            let mut tracker = MultiObjectTracker::new(cfg).unwrap();
            steps.map(|(picture, moved, pixels, known)| {
                let image =
                    ground.picture(size.0, size.1, &view(size, 350.0 - 2.0 * picture, 350.0, 0.5, 0.0));
                let mut frame = FrameContext::new();
                if pixels {
                    frame = frame.with_image(&image).unwrap();
                }
                if let Some(tx) = known {
                    frame = frame.with_warp(AffineWarp::translation(tx, 0.0)).unwrap();
                }
                let x = 50.0 + moved;
                tracker.update_with(&[det(x, 60.0, x + 14.0, 90.0, 0.9, 0)], &frame).unwrap()[0].track_id
            })
        })
    };
    // The middle frame has no pixels, so nobody knows how the camera moved before or after it.
    assert_eq!(ids([(0.0, 0.0, true, None), (0.0, 0.0, false, None), (12.0, 0.0, true, None)]), [[1; 3]; 2]);
    // A known motion in the middle takes the place of one estimate and leaves the next one alone.
    for known in [None, Some(12.0)] {
        assert_eq!(
            ids([(0.0, 0.0, true, None), (12.0, 12.0, true, known), (24.0, 24.0, true, None)]),
            [[1; 3]; 2]
        );
    }
}

#[test]
fn compensation_keeps_identities_when_the_camera_moves() {
    let scene = moving_camera(1, 44);
    let byte = errors(TrackerKind::ByteTrack, &scene);
    let bot = errors(TrackerKind::BotSort, &scene);
    assert!(byte.switches > 50, "the scene must be hard without compensation: {byte:?}");
    assert!(bot.switches <= 1 && bot.missed == 0, "{bot:?}");
    assert_eq!(bot, errors(TrackerKind::BotSort, &scene), "a run repeats exactly");
    let blind = BotSortConfig { gmc: GmcMethod::None, ..Default::default() };
    assert!(errors(TrackerConfig::BotSort(blind.clone()), &scene).switches > 50);
    let oc = OcSortConfig { gmc: GmcMethod::SparseBlockFlow, ..Default::default() };
    assert!(errors(TrackerConfig::OcSort(oc), &scene).switches <= 1);

    // The same from a known camera motion, without pixels.
    for cfg in [TrackerConfig::BotSort(blind), TrackerKind::OcSort.into()] {
        let mut tracker = MultiObjectTracker::new(cfg).unwrap();
        let mut ids = std::collections::BTreeSet::new();
        for f in &scene {
            let context = FrameContext::new().with_warp(f.warp).unwrap();
            ids.extend(tracker.update_with(&f.detections, &context).unwrap().iter().map(|t| t.track_id));
        }
        assert!(ids.len() <= 14, "{:?} used {} IDs for 14 people", tracker.kind(), ids.len());
    }
}

#[test]
fn observations_keep_identities_through_long_gaps_and_turns() {
    let (mut byte, mut oc) = (Errors::default(), Errors::default());
    for seed in 1..=12 {
        let scene = dancers(seed, 160);
        byte += errors(TrackerKind::ByteTrack, &scene);
        oc += errors(TrackerKind::OcSort, &scene);
    }
    assert!(byte.switches > 100, "the scene must be hard: {byte:?}");
    assert!(10 * oc.switches < 7 * byte.switches && oc.ids < byte.ids, "{oc:?} against {byte:?}");
}

#[test]
fn ocsort_recovers_by_the_last_box_and_replays_the_gap() {
    let at = |x: f32| det(x, 100.0, x + 60.0, 240.0, 0.9, 0);
    let mut tracker = OcSortTracker::default();
    for i in 0..12 {
        tracker.update(&[at(100.0 + 10.0 * i as f32)]);
    }
    assert!((tracker.track_velocity(1).unwrap().0 - 10.0).abs() < 0.5);
    for _ in 0..9 {
        assert!(tracker.update(&[]).is_empty());
    }
    // The prediction is 100 pixels on. The object turned around and comes back out where it went in.
    assert!(tracker.coasting_tracks()[0].track.bbox.x1 > 290.0);
    let found = tracker.update(&[at(190.0)]);
    assert_eq!((found.len(), found[0].track_id, found[0].hits, found[0].age), (1, 1, 13, 22));
    // An active track reports what was observed, not a filtered box.
    assert_eq!(found[0].bbox, at(190.0).bbox);
    // The filter is where it would be had it seen the object on a straight line from 210 back to 190.
    let mut seen = OcSortTracker::default();
    for i in 0..22 {
        seen.update(&[at(if i < 12 { 100.0 + 10.0 * i as f32 } else { 210.0 - 2.0 * (i - 11) as f32 })]);
    }
    let (a, b) = (tracker.forecast(5, false)[0].bbox, seen.forecast(5, false)[0].bbox);
    assert!(a.to_array().iter().zip(b.to_array()).all(|(a, b)| (a - b).abs() < 0.01), "{a:?} {b:?}");

    // ByteTrack loses the same object.
    let mut byte = ByteTracker::default();
    for i in 0..12 {
        byte.update(&[at(100.0 + 10.0 * i as f32)]);
    }
    (0..9).for_each(|_| drop(byte.update(&[])));
    assert_eq!(byte.update(&[at(190.0)])[0].track_id, 2);
}

#[test]
fn ocsort_prefers_the_detection_ahead() {
    let at = |x: f32, score| det(x, 100.0, x + 60.0, 240.0, score, 0);
    for (inertia, expected) in [(0.0, 159.0), (0.6, 187.0)] {
        let mut tracker =
            OcSortTracker::new(OcSortConfig { inertia, delta_t: 1, ..Default::default() }).unwrap();
        for i in 0..8 {
            tracker.update(&[at(100.0 + 9.0 * i as f32, 0.9)]);
        }
        // Last seen at 163 and expected at 172. The detection at 159 is closer, but behind the last position.
        let out = tracker.update(&[at(159.0, 0.9), at(187.0, 0.9)]);
        assert_eq!(out.iter().find(|t| t.track_id == 1).unwrap().bbox.x1, expected, "inertia {inertia}");
    }
}

#[test]
fn appearance_tells_objects_apart() {
    // Two people swap places from one frame to the next. IoU follows the places, appearance the people. The scores
    // of the last frame tell the detections apart.
    let boxes = [det(100., 60., 150., 200., 0.9, 0), det(128., 60., 178., 200., 0.9, 0)];
    let swapped = [det(126., 60., 176., 200., 0.92, 0), det(102., 60., 152., 200., 0.91, 0)];
    let looks = [1.0f32, 0.2, 0.0, 0.0, 0.1, 5.0];
    let first_score = |with_reid: bool, painted: bool| {
        let cfg = BotSortConfig { with_reid, proximity_iou: 0.2, gmc: GmcMethod::None, ..Default::default() };
        let mut tracker = BotSortTracker::new(cfg).unwrap();
        for dets in [&boxes, &boxes, &boxes, &swapped] {
            let mut image = Image::new(320, 240, [120, 125, 130]);
            // The second person is behind the first.
            for (d, color) in dets.iter().zip([[200, 30, 40], [30, 60, 210]]).rev() {
                let [x1, y1, x2, y2] = d.bbox.to_array().map(|v| v as i64);
                image.fill_rect(x1, y1, x2, y2, color);
            }
            let frame = FrameContext::new().with_image(&image).unwrap();
            let frame = if painted { frame } else { frame.with_embeddings(&looks, 3).unwrap() };
            assert_eq!(tracker.update_with(dets, &frame).unwrap().len(), 2);
        }
        tracker.active_tracks()[0].score
    };
    for painted in [false, true] {
        assert_eq!(first_score(false, painted), 0.91, "IoU gives the first track the box in its place");
        assert_eq!(first_score(true, painted), 0.92, "appearance finds the first person");
    }

    // The descriptor: unit length, stable under a small change of light, different for other colors or places.
    let mut image = Image::new(200, 120, [90, 90, 90]);
    image.fill_rect(10, 10, 50, 60, [210, 40, 40]);
    image.fill_rect(10, 60, 50, 110, [40, 50, 200]);
    image.fill_rect(60, 10, 100, 60, [195, 38, 36]);
    image.fill_rect(60, 60, 100, 110, [38, 46, 186]);
    image.fill_rect(110, 10, 150, 60, [40, 50, 200]);
    image.fill_rect(110, 60, 150, 110, [210, 40, 40]);
    let look = |x: f32| {
        let b = Xyxy::new(x, 10.0, x + 40.0, 110.0);
        describe(200, 120, &image.data, &b).unwrap().unwrap()
    };
    let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>();
    let (a, darker, upside_down) = (look(10.0), look(60.0), look(110.0));
    assert_eq!(a.len(), APPEARANCE_DIM);
    assert!((dot(&a, &a) - 1.0).abs() < 1e-5 && dot(&a, &darker) > 0.95 && dot(&a, &upside_down) < 0.2);
    for outside in [Xyxy::new(198.0, 0.0, 260.0, 90.0), Xyxy::new(f32::NAN, 0.0, 9.0, 9.0)] {
        assert_eq!(describe(200, 120, &image.data, &outside).unwrap(), None);
    }
}

#[test]
fn botsort_drops_the_younger_of_two_tracks_on_one_object() {
    let at = |x: f32, score| det(x, 100.0, x + 60.0, 240.0, score, 0);
    let run = |duplicate_iou: f32| {
        let cfg = BotSortConfig { duplicate_iou, ..Default::default() };
        let mut tracker = BotSortTracker::new(cfg).unwrap();
        (0..10).for_each(|_| drop(tracker.update(&[at(100.0, 0.9)])));
        // The box jumps, so a second track starts, and then it settles where the lost one still is.
        tracker.update(&[at(170.0, 0.9)]);
        for x in [150.0, 130.0, 115.0, 104.0, 100.0, 100.0, 100.0] {
            tracker.update(&[at(x, 0.9)]);
        }
        (tracker.active_tracks()[0].track_id, tracker.lost_count())
    };
    assert_eq!(run(0.85), (1, 0));
    assert_eq!(run(1.0).0, run(0.85).0, "the older track wins the detection back either way");
}

#[test]
fn every_kind_works_through_one_interface() {
    let mut rng = Random(11);
    let frames: Vec<Vec<Detection>> = (0..80)
        .map(|t| {
            let mut dets: Vec<Detection> = (0..12)
                .filter_map(|i| {
                    let (x, y) = (40.0 + 45.0 * i as f32 + 2.0 * t as f32, 60.0 + 9.0 * (i % 4) as f32);
                    (rng.unit() < 0.85).then(|| det(x, y, x + 50.0, y + 90.0, rng.between(0.05, 1.0), i % 2))
                })
                .collect();
            dets.push(det(5.0, 5.0, f32::NAN, 9.0, 0.9, 0));
            dets.push(det(30.0, 5.0, 10.0, 9.0, 0.9, 0));
            dets.push(det(5.0, 5.0, 10.0, 9.0, f32::NAN, 0));
            dets
        })
        .collect();
    for kind in TrackerKind::ALL {
        for min_hits in [1, 3] {
            let mut cfg = TrackerConfig::from(kind);
            (cfg.shared_mut().min_hits, cfg.shared_mut().track_buffer) = (min_hits, 5);
            let json = serde_json::to_string(&cfg).unwrap();
            assert_eq!(serde_json::from_str::<TrackerConfig>(&json).unwrap(), cfg);
            let mut tracker = MultiObjectTracker::new(cfg.clone()).unwrap();
            let mut reference = ByteTracker::new(cfg.shared().clone()).unwrap();
            assert_eq!((tracker.kind(), tracker.shared_config()), (kind, cfg.shared()));
            let run = |tracker: &mut MultiObjectTracker, reference: &mut ByteTracker| -> Vec<_> {
                frames
                    .iter()
                    .map(|dets| {
                        let out = tracker.update(dets);
                        assert!(out.windows(2).all(|w| w[0].track_id < w[1].track_id));
                        assert!(
                            out.iter().all(
                                |t| t.hits >= min_hits && t.bbox.to_array().iter().all(|v| v.is_finite())
                            )
                        );
                        assert_eq!((&out, out.len()), (&tracker.active_tracks(), tracker.active_count()));
                        assert_eq!(tracker.forecast(0, false), out);
                        assert_eq!(tracker.coasting_tracks().len(), tracker.lost_count());
                        assert!(
                            tracker.coasting_tracks().iter().all(|c| (1..=5).contains(&c.time_since_update))
                        );
                        if kind == TrackerKind::ByteTrack {
                            assert_eq!(out, reference.update(dets));
                        }
                        out
                    })
                    .collect()
            };
            let once = run(&mut tracker, &mut reference);
            assert!(once.iter().any(|o| o.len() > 5) && tracker.frame_id() == 80);
            tracker.reset();
            reference.reset();
            assert_eq!((tracker.frame_id(), tracker.active_count(), tracker.lost_count()), (0, 0, 0));
            assert_eq!(run(&mut tracker, &mut reference), once, "{kind} repeats after a reset");
        }
        assert_eq!(kind.name().parse::<TrackerKind>().unwrap(), kind);
    }
    assert_eq!("BoT-SORT".parse::<TrackerKind>().unwrap(), TrackerKind::BotSort);
    assert_eq!("oc_sort".parse::<TrackerKind>().unwrap(), TrackerKind::OcSort);
    assert!("sort".parse::<TrackerKind>().is_err());
    let partial: TrackerConfig = serde_json::from_str(r#"{"kind":"botsort","with_reid":true}"#).unwrap();
    assert_eq!(partial, TrackerConfig::BotSort(BotSortConfig { with_reid: true, ..Default::default() }));
}

#[test]
fn bad_input_is_refused_and_changes_nothing() {
    let dets = [det(10.0, 10.0, 60.0, 90.0, 0.9, 0)];
    let context = FrameContext::new();
    assert!(context.with_rgb(4, 4, &[0; 47]).is_err() && context.with_rgb(0, 4, &[]).is_err());
    assert!(context.with_image(&Image { width: 9, height: 9, data: vec![0; 5] }).is_err());
    assert!(context.with_embeddings(&[0.0; 5], 2).is_err() && context.with_embeddings(&[], 0).is_err());
    let nan = AffineWarp { tx: f64::NAN, ..AffineWarp::IDENTITY };
    let mirrored = AffineWarp { a: -1.0, ..AffineWarp::IDENTITY };
    assert!([nan, mirrored].into_iter().all(|w| context.with_warp(w).is_err()));
    for kind in TrackerKind::ALL {
        let mut tracker = MultiObjectTracker::new(kind).unwrap();
        let before = tracker.update(&dets);
        let two_rows = context.with_embeddings(&[1.0, 0.0, 0.0, 1.0], 2).unwrap();
        assert!(tracker.update_with(&dets, &two_rows).is_err());
        assert_eq!((tracker.frame_id(), tracker.active_tracks()), (1, before));
        // An embedding of zeros is no embedding.
        assert_eq!(
            tracker.update_with(&dets, &context.with_embeddings(&[0.0; 2], 2).unwrap()).unwrap()[0].track_id,
            1
        );
    }
    // Warps no camera makes, and tracks that a run of large ones moves out of reach.
    let stretch = |a: f64, d: f64| AffineWarp { a, d, ..AffineWarp::IDENTITY };
    let flat = AffineWarp { b: 1.0, c: 1.0, d: 1.0 + 1e-5, ..AffineWarp::IDENTITY };
    for w in [AffineWarp::translation(1e100, 0.0), stretch(1e9, 1e-9), stretch(1e-3, 1.0), flat] {
        assert!(context.with_warp(w).is_err(), "{w:?}");
    }
    let finite = |t: &CoastingTrack| t.track.bbox.to_array().iter().all(|v| v.is_finite());
    for kind in [TrackerKind::BotSort, TrackerKind::OcSort] {
        for w in [stretch(90.0, 90.0), stretch(0.02, 0.02), AffineWarp::translation(-9e5, 9e5)] {
            let mut tracker = MultiObjectTracker::new(kind).unwrap();
            tracker.update(&dets);
            for _ in 0..30 {
                assert!(tracker.update_with(&[], &context.with_warp(w).unwrap()).unwrap().is_empty());
                assert!(tracker.coasting_tracks().iter().all(finite), "{kind} {w:?}");
            }
        }
    }

    let low = TrackConfig { low_thresh: 0.9, ..Default::default() };
    for bad in [
        TrackerConfig::ByteTrack(low.clone()),
        TrackerConfig::BotSort(BotSortConfig { track: low.clone(), ..Default::default() }),
        TrackerConfig::BotSort(BotSortConfig { proximity_iou: 1.5, ..Default::default() }),
        TrackerConfig::BotSort(BotSortConfig { appearance_dist: f32::NAN, ..Default::default() }),
        TrackerConfig::BotSort(BotSortConfig { appearance_momentum: -0.1, ..Default::default() }),
        TrackerConfig::BotSort(BotSortConfig { duplicate_iou: 2.0, ..Default::default() }),
        TrackerConfig::OcSort(OcSortConfig { track: low, ..Default::default() }),
        TrackerConfig::OcSort(OcSortConfig { delta_t: 0, ..Default::default() }),
        TrackerConfig::OcSort(OcSortConfig { inertia: 1.1, ..Default::default() }),
    ] {
        assert!(bad.validate().is_err() && MultiObjectTracker::new(bad).is_err());
    }
}

#[test]
fn predict_sequence_with_matches_manual_tracking() {
    let ground = Ground::new(300, 8);
    let frames: Vec<Image> = (0..10)
        .map(|i| ground.picture(128, 96, &view((128, 96), 120.0 + 9.0 * i as f64, 130.0, 1.0, 0.0)))
        .collect();
    let predictor = |conf: f32| {
        let cfg = PredictConfig { imgsz: 64, conf, max_det: 20, ..Default::default() };
        Predictor::new(fused_v1("n", 2, HeadMode::O2m, 61, true), cfg).unwrap()
    };
    let (pred, low) = (predictor(0.25), predictor(0.0));
    let shared =
        TrackConfig { low_thresh: 0.0, high_thresh: 0.005, new_track_thresh: 0.005, ..Default::default() };
    let gmc = GmcMethod::SparseBlockFlow;
    let configs = [
        TrackerConfig::ByteTrack(shared.clone()),
        TrackerConfig::BotSort(BotSortConfig {
            track: shared.clone(),
            with_reid: true,
            ..Default::default()
        }),
        TrackerConfig::OcSort(OcSortConfig { track: shared.clone(), gmc, ..Default::default() }),
    ];
    for cfg in configs {
        let mut manual = MultiObjectTracker::new(cfg.clone()).unwrap();
        assert_eq!(manual.uses_pixels(), cfg.kind() != TrackerKind::ByteTrack);
        let got = pred.predict_sequence_with(&frames, &cfg).unwrap();
        for (f, image) in got.iter().zip(&frames) {
            let context = FrameContext::new().with_image(image).unwrap();
            let detections = low.predict(image).unwrap().detections;
            assert_eq!(f.tracks, manual.update_with(&detections, &context).unwrap());
        }
        assert!(got.len() == 10 && got.iter().any(|f| !f.tracks.is_empty()));
    }
    assert!(pred.predict_sequence_with(&[], &TrackerKind::BotSort.into()).unwrap().is_empty());
}
