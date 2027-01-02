//! BoT-SORT, OC-SORT, camera motion compensation, appearance, and `MultiObjectTracker`.

use folo_data::Image;
use folo_vision::model::HeadMode;
use folo_vision::track::{
    APPEARANCE_DIM, AffineWarp, BotSortConfig, BotSortTracker, ByteTracker, CameraMotion, FrameContext,
    GmcMethod, MultiObjectTracker, OcSortConfig, OcSortTracker, TrackConfig, TrackerConfig, TrackerKind,
    describe,
};
use folo_vision::{Detection, PredictConfig, Predictor, Xyxy};

use crate::common::{det, fused_v1};
use crate::track_scenes::{
    Errors, Frame, Ground, Random, compose, dancers, follow, inverse, moving_camera, view,
};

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
fn camera_motion_accuracy_tiles_text_and_single_frame_span() {
    let (ground, size) = (Ground::new(700, 3), (400u32, 260u32));
    let views = [
        view(size, 330., 340., 1.0, 0.0),
        view(size, 362.5, 331., 1.0, 0.0),
        view(size, 362.5, 331., 1.05, 0.0),
        view(size, 350., 345., 1.05, 0.03),
    ];
    let mut cam = CameraMotion::new();
    for (i, v) in views.iter().enumerate() {
        let o = Xyxy::new(90. + 30. * i as f32, 60., 200. + 30. * i as f32, 220.);
        let mut image = ground.picture(size.0, size.1, v);
        for k in 0..88i64 {
            let (x, y) = (o.x1 as i64 + k % 8 * 14, o.y1 as i64 + k / 8 * 15);
            image.fill_rect(x, y, x + 14, y + 15, if (k + k / 8) % 2 == 0 { [230; 3] } else { [20; 3] });
        }
        if i % 2 == 1 {
            image.data.iter_mut().for_each(|p| *p = (*p as f32 * 0.85) as u8 + 12);
        }
        let got = cam.estimate(size.0, size.1, &image.data, &[o]).unwrap();
        let want = if i == 0 { AffineWarp::IDENTITY } else { compose(&inverse(&views[i - 1]), v) };
        assert!(corner_error(&got, &want, (400., 260.)) < 1.0, "frame {i}: {got:?} vs {want:?}");
    }
    let first = ground.picture(size.0, size.1, &views[0]);
    for im in [
        &Image::new(400, 260, [90; 3]),
        &first,
        &ground.picture(300, 260, &views[0]),
        &Image::new(40, 30, [9; 3]),
    ] {
        assert_eq!(cam.estimate(im.width, im.height, &im.data, &[]).unwrap(), AffineWarp::IDENTITY);
    }
    assert!(cam.estimate(400, 260, &first.data[1..], &[]).is_err());

    // Narrow picture + repeating tiles + text pan
    let (gn, nsz, mut ncam) = (Ground::new(900, 3), (64u32, 320u32), CameraMotion::new());
    let [_, ngot] = [450.0, 474.0].map(|x| {
        let im = gn.picture(nsz.0, nsz.1, &view(nsz, x, 450., 0.5, 0.0));
        ncam.estimate(nsz.0, nsz.1, &im.data, &[]).unwrap()
    });
    assert!(corner_error(&ngot, &AffineWarp::translation(-12.0, 0.0), (64., 320.)) < 1.0);

    let (w, h) = (640i64, 480i64);
    for (line, stroke, d) in [(48i64, 3i64, (24i64, 70i64)), (56, 4, (0, 80))] {
        let mut c = CameraMotion::new();
        let [_, g] = [(0, 0), d].map(|(dx, dy)| {
            let mut im = Image::new(w as u32, h as u32, [200; 3]);
            for (i, p) in im.data.as_chunks_mut().0.iter_mut().enumerate() {
                let (x, y) = (i as i64 % w - dx + 7200, i as i64 / w - dy + 7200);
                let seed = (x / stroke) as u64 * 7919 + (y / line) as u64 * 104_729;
                if y % line < line / 2 && seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 62 != 0 {
                    *p = [70; 3];
                }
            }
            c.estimate(im.width, im.height, &im.data, &[]).unwrap()
        });
        assert!((g.tx - d.0 as f64).hypot(g.ty - d.1 as f64) < 1.0);
    }

    // Camera motion never spans more than one frame
    let (g1, sz1, oc) = (
        Ground::new(700, 3),
        (192u32, 160u32),
        OcSortConfig { gmc: GmcMethod::SparseBlockFlow, ..Default::default() },
    );
    let ids = |steps: [(f64, f32, bool, Option<f64>); 3]| {
        [TrackerKind::BotSort.into(), TrackerConfig::OcSort(oc.clone())].map(|cfg| {
            let mut tr = MultiObjectTracker::new(cfg).unwrap();
            steps.map(|(pic, mv, px, known)| {
                let im = g1.picture(sz1.0, sz1.1, &view(sz1, 350. - 2. * pic, 350., 0.5, 0.0));
                let mut fr = FrameContext::new();
                if px {
                    fr = fr.with_image(&im).unwrap();
                }
                if let Some(tx) = known {
                    fr = fr.with_warp(AffineWarp::translation(tx, 0.0)).unwrap();
                }
                tr.update_with(&[det(50. + mv, 60., 64. + mv, 90., 0.9, 0)], &fr).unwrap()[0].track_id
            })
        })
    };
    assert_eq!(ids([(0., 0., true, None), (0., 0., false, None), (12., 0., true, None)]), [[1; 3]; 2]);
    assert_eq!(
        ids([(0., 0., true, None), (12., 12., true, Some(12.0)), (24., 24., true, None)]),
        [[1; 3]; 2]
    );
}

#[test]
fn compensation_ocsort_reid_and_multi_object_tracker_contracts() {
    // Moving-camera compensation + dancers OC-SORT vs ByteTrack
    let scene = moving_camera(1, 44);
    let (byte, bot) = (errors(TrackerKind::ByteTrack, &scene), errors(TrackerKind::BotSort, &scene));
    assert!(byte.switches > 50 && bot.switches <= 1 && bot.missed == 0);
    let blind = BotSortConfig { gmc: GmcMethod::None, ..Default::default() };
    assert!(errors(TrackerConfig::BotSort(blind.clone()), &scene).switches > 50);
    for cfg in [TrackerConfig::BotSort(blind), TrackerKind::OcSort.into()] {
        let mut tr = MultiObjectTracker::new(cfg).unwrap();
        let mut ids = std::collections::BTreeSet::new();
        for f in &scene {
            let ctx = FrameContext::new().with_warp(f.warp).unwrap();
            ids.extend(tr.update_with(&f.detections, &ctx).unwrap().iter().map(|t| t.track_id));
        }
        assert!(ids.len() <= 14);
    }
    assert!(
        errors(
            TrackerConfig::OcSort(OcSortConfig { gmc: GmcMethod::SparseBlockFlow, ..Default::default() }),
            &scene
        )
        .switches
            <= 1
    );
    let (mut db, mut doc) = (Errors::default(), Errors::default());
    for seed in 1..=6 {
        let s = dancers(seed, 140);
        db += errors(TrackerKind::ByteTrack, &s);
        doc += errors(TrackerKind::OcSort, &s);
    }
    assert!(db.switches > 40 && 10 * doc.switches < 7 * db.switches && doc.ids < db.ids);

    // OC-SORT last-box recovery, virtual-trajectory replay, and inertia
    let at = |x: f32| det(x, 100., x + 60., 240., 0.9, 0);
    let (mut oc, mut seen, mut bt) =
        (OcSortTracker::default(), OcSortTracker::default(), ByteTracker::default());
    for i in 0..12 {
        oc.update(&[at(100. + 10. * i as f32)]);
        bt.update(&[at(100. + 10. * i as f32)]);
    }
    assert!((oc.track_velocity(1).unwrap().0 - 10.0).abs() < 0.5);
    for _ in 0..9 {
        assert!(oc.update(&[]).is_empty());
        bt.update(&[]);
    }
    assert!(oc.coasting_tracks()[0].track.bbox.x1 > 290.0 && bt.update(&[at(190.)])[0].track_id == 2);
    let found = oc.update(&[at(190.)]);
    assert_eq!((found[0].track_id, found[0].hits, found[0].age), (1, 13, 22));
    for i in 0..22 {
        seen.update(&[at(if i < 12 { 100. + 10. * i as f32 } else { 210. - 2. * (i - 11) as f32 })]);
    }
    assert!(
        oc.forecast(5, false)[0]
            .bbox
            .to_array()
            .iter()
            .zip(seen.forecast(5, false)[0].bbox.to_array())
            .all(|(a, b)| (a - b).abs() < 0.01)
    );
    for (inertia, exp) in [(0.0, 159.0), (0.6, 187.0)] {
        let mut tr = OcSortTracker::new(OcSortConfig { inertia, delta_t: 1, ..Default::default() }).unwrap();
        for i in 0..8 {
            tr.update(&[at(100. + 9. * i as f32)]);
        }
        assert_eq!(tr.update(&[at(159.), at(187.)]).iter().find(|t| t.track_id == 1).unwrap().bbox.x1, exp);
    }

    // ReID appearance & descriptor + BoT-SORT duplicate drop
    let (boxes, swapped) = (
        [det(100., 60., 150., 200., 0.9, 0), det(128., 60., 178., 200., 0.9, 0)],
        [det(126., 60., 176., 200., 0.92, 0), det(102., 60., 152., 200., 0.91, 0)],
    );
    let looks = [1.0f32, 0.2, 0.0, 0.0, 0.1, 5.0];
    for (painted, with_reid, want) in [(false, false, 0.91), (false, true, 0.92), (true, true, 0.92)] {
        let mut tr = BotSortTracker::new(BotSortConfig {
            with_reid,
            proximity_iou: 0.2,
            gmc: GmcMethod::None,
            ..Default::default()
        })
        .unwrap();
        for ds in [&boxes, &boxes, &boxes, &swapped] {
            let mut im = Image::new(320, 240, [120, 125, 130]);
            for (d, col) in ds.iter().zip([[200, 30, 40], [30, 60, 210]]).rev() {
                let [x1, y1, x2, y2] = d.bbox.to_array().map(|v| v as i64);
                im.fill_rect(x1, y1, x2, y2, col);
            }
            let fr = FrameContext::new().with_image(&im).unwrap();
            let fr = if painted { fr } else { fr.with_embeddings(&looks, 3).unwrap() };
            assert_eq!(tr.update_with(ds, &fr).unwrap().len(), 2);
        }
        assert_eq!(tr.active_tracks()[0].score, want);
    }
    let mut im = Image::new(200, 120, [90; 3]);
    for (x, y, c) in [
        (10, 10, [210, 40, 40]),
        (10, 60, [40, 50, 200]),
        (60, 10, [195, 38, 36]),
        (60, 60, [38, 46, 186]),
        (110, 10, [40, 50, 200]),
        (110, 60, [210, 40, 40]),
    ] {
        im.fill_rect(x, y, x + 40, y + 50, c);
    }
    let look = |x| describe(200, 120, &im.data, &Xyxy::new(x, 10., x + 40., 110.)).unwrap().unwrap();
    let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>();
    let (a, darker, flip) = (look(10.), look(60.), look(110.));
    assert!(
        a.len() == APPEARANCE_DIM
            && (dot(&a, &a) - 1.0).abs() < 1e-5
            && dot(&a, &darker) > 0.95
            && dot(&a, &flip) < 0.2
    );
    assert_eq!(describe(200, 120, &im.data, &Xyxy::new(f32::NAN, 0., 9., 9.)).unwrap(), None);
    let mut dup_tr =
        BotSortTracker::new(BotSortConfig { duplicate_iou: 0.85, ..Default::default() }).unwrap();
    (0..10).for_each(|_| drop(dup_tr.update(&[at(100.)])));
    for x in [170., 150., 130., 115., 104., 100., 100., 100.] {
        dup_tr.update(&[at(x)]);
    }
    assert_eq!((dup_tr.active_tracks()[0].track_id, dup_tr.lost_count()), (1, 0));

    // MultiObjectTracker reset determinism, NaN filtering, bad warps/configs, and predict_sequence_with
    let mut rng = Random(11);
    let frames: Vec<Vec<Detection>> = (0..40)
        .map(|t| {
            let mut ds: Vec<_> = (0..8)
                .filter_map(|i| {
                    let (x, y) = (40. + 45. * i as f32 + 2. * t as f32, 60. + 9. * (i % 4) as f32);
                    (rng.unit() < 0.85).then(|| det(x, y, x + 50., y + 90., rng.between(0.05, 1.0), i % 2))
                })
                .collect();
            ds.extend([det(5., 5., f32::NAN, 9., 0.9, 0), det(30., 5., 10., 9., 0.9, 0)]);
            ds
        })
        .collect();
    for kind in TrackerKind::ALL {
        let mut cfg = TrackerConfig::from(kind);
        (cfg.shared_mut().min_hits, cfg.shared_mut().track_buffer) = (2, 5);
        let mut tr = MultiObjectTracker::new(cfg).unwrap();
        let once: Vec<_> = frames
            .iter()
            .map(|ds| {
                let out = tr.update(ds);
                assert!(
                    out.windows(2).all(|w| w[0].track_id < w[1].track_id)
                        && out == tr.active_tracks()
                        && tr.forecast(0, false) == out
                );
                out
            })
            .collect();
        tr.reset();
        assert_eq!((tr.frame_id(), tr.active_count(), tr.lost_count()), (0, 0, 0));
        assert_eq!(frames.iter().map(|ds| tr.update(ds)).collect::<Vec<_>>(), once);
    }
    let ctx = FrameContext::new();
    assert!(ctx.with_rgb(4, 4, &[0; 47]).is_err() && ctx.with_embeddings(&[0.0; 5], 2).is_err());
    for w in [
        AffineWarp { tx: f64::NAN, ..AffineWarp::IDENTITY },
        AffineWarp { a: -1.0, ..AffineWarp::IDENTITY },
        AffineWarp::translation(1e100, 0.0),
        AffineWarp { a: 1e9, d: 1e-9, ..AffineWarp::IDENTITY },
    ] {
        assert!(ctx.with_warp(w).is_err());
    }
    for bad in [
        TrackerConfig::ByteTrack(TrackConfig { low_thresh: 0.9, ..Default::default() }),
        TrackerConfig::BotSort(BotSortConfig { proximity_iou: 1.5, ..Default::default() }),
        TrackerConfig::BotSort(BotSortConfig { appearance_dist: f32::NAN, ..Default::default() }),
        TrackerConfig::OcSort(OcSortConfig { delta_t: 0, ..Default::default() }),
        TrackerConfig::OcSort(OcSortConfig { inertia: 1.1, ..Default::default() }),
    ] {
        assert!(MultiObjectTracker::new(bad).is_err());
    }

    let g = Ground::new(300, 8);
    let seq_imgs: Vec<Image> =
        (0..6).map(|i| g.picture(128, 96, &view((128, 96), 120. + 9. * i as f64, 130., 1., 0.))).collect();
    let mk_p = |conf| {
        Predictor::new(
            fused_v1("n", 2, HeadMode::O2m, 61, true),
            PredictConfig { imgsz: 64, conf, max_det: 20, ..Default::default() },
        )
        .unwrap()
    };
    let (pred, low_p) = (mk_p(0.25), mk_p(0.0));
    let shared =
        TrackConfig { low_thresh: 0.0, high_thresh: 0.005, new_track_thresh: 0.005, ..Default::default() };
    for cfg in [
        TrackerConfig::ByteTrack(shared.clone()),
        TrackerConfig::BotSort(BotSortConfig {
            track: shared.clone(),
            with_reid: true,
            ..Default::default()
        }),
        TrackerConfig::OcSort(OcSortConfig {
            track: shared,
            gmc: GmcMethod::SparseBlockFlow,
            ..Default::default()
        }),
    ] {
        let mut manual = MultiObjectTracker::new(cfg.clone()).unwrap();
        let got = pred.predict_sequence_with(&seq_imgs, &cfg).unwrap();
        for (f, im) in got.iter().zip(&seq_imgs) {
            assert_eq!(
                f.tracks,
                manual
                    .update_with(
                        &low_p.predict(im).unwrap().detections,
                        &FrameContext::new().with_image(im).unwrap()
                    )
                    .unwrap()
            );
        }
    }
}
