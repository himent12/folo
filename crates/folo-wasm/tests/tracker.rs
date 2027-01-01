//! Native integration tests for `folo-wasm`'s stateful multi-object [`Tracker`].

mod common;

use folo_core::rng::Rng;
use folo_vision::boxes::Xyxy;
use folo_vision::nms::Detection;
use folo_vision::track::{
    BotSortConfig, FrameContext, GmcMethod, MultiObjectTracker, OcSortConfig, TrackerConfig, TrackerKind,
};
use folo_vision::{ByteTracker, FoloV2Config, FoloV2Model, TrackConfig};
use folo_wasm::detector::rgba_to_image;
use folo_wasm::{Detector, TrackInputBox, TrackStateLabel, Tracker, TrackerOptions};

use common::{block_on, from_json, rgba_gradient, save_to_bytes, sorted_json_keys, zero_cls_biases};

fn ibox(x1: f32, y1: f32, x2: f32, y2: f32, score: f32, class: u32, name: Option<&str>) -> TrackInputBox {
    TrackInputBox { class, name: name.map(str::to_string), score, x1, y1, x2, y2 }
}

fn det(b: &TrackInputBox) -> Detection {
    Detection { bbox: Xyxy::new(b.x1, b.y1, b.x2, b.y2), score: b.score, class: b.class }
}

#[test]
fn matches_folo_vision_bytetracker_across_motion_occlusion_and_reset() {
    let mut wasm = Tracker::new(from_json(r#"{"trackBuffer":3,"classes":["person","car"]}"#)).unwrap();
    let mut native = ByteTracker::new(TrackConfig { track_buffer: 3, ..Default::default() }).unwrap();
    assert_eq!((wasm.info().frame_id, wasm.active_tracks(), wasm.config().track_buffer), (0, 0, 3));

    let (mut id_a, mut id_b) = (0u64, 0u64);
    for f in 0..8u32 {
        let (ax, bx) = (50.0 + f as f32 * 12.0, 170.0 - f as f32 * 12.0);
        let mut frame = vec![
            ibox(ax, 100.0, ax + 50.0, 160.0, 0.90, 0, None),
            ibox(bx, 110.0, bx + 50.0, 170.0, 0.88, 1, None),
        ];
        if f % 2 == 1 {
            frame.reverse();
        }
        let got = wasm.update(&frame);
        let want = native.update(&frame.iter().map(det).collect::<Vec<_>>());
        assert_eq!((got.len(), want.len()), (2, 2));
        for (g, w) in got.iter().zip(&want) {
            let want_name = if w.class_id == 0 { "person" } else { "car" };
            assert_eq!(
                (g.track_id, g.age, g.hits, g.state),
                (w.track_id, w.age, w.hits, TrackStateLabel::Tracked)
            );
            assert_eq!((g.class, g.name.as_str(), g.score), (w.class_id, want_name, w.score));
            assert_eq!((g.x1, g.y1, g.x2, g.y2), (w.bbox.x1, w.bbox.y1, w.bbox.x2, w.bbox.y2));
        }
        if f == 0 {
            id_a = got.iter().find(|t| t.class == 0).unwrap().track_id;
            id_b = got.iter().find(|t| t.class == 1).unwrap().track_id;
            assert_ne!(id_a, id_b);
        }
    }

    for _ in 0..2 {
        assert!(wasm.update(&[]).is_empty() && native.update(&[]).is_empty());
    }
    assert_eq!((wasm.active_tracks(), wasm.lost_tracks(), wasm.frame_id()), (0, 2, 10));

    let reappear =
        vec![ibox(170.0, 100.0, 220.0, 160.0, 0.91, 0, None), ibox(50.0, 110.0, 100.0, 170.0, 0.89, 1, None)];
    let got_re = wasm.update(&reappear);
    assert_eq!(native.update(&reappear.iter().map(det).collect::<Vec<_>>()).len(), 2);
    assert!(got_re.iter().any(|t| t.track_id == id_a && t.hits == 9 && t.age == 11));
    assert!(got_re.iter().any(|t| t.track_id == id_b && t.hits == 9 && t.age == 11));

    for _ in 0..4 {
        assert!(wasm.update(&[]).is_empty());
    }
    assert_eq!((wasm.active_tracks(), wasm.lost_tracks()), (0, 0));

    wasm.reset();
    let fresh = wasm.update(&[ibox(10.0, 10.0, 50.0, 50.0, 0.9, 1, None)]);
    assert_eq!((fresh[0].track_id, fresh[0].class, fresh[0].name.as_str()), (1, 1, "car"));
}

#[test]
fn skipped_frames_count_as_in_folo_vision() {
    let at = |t: u32| vec![ibox(10.0 + 8.0 * t as f32, 10.0, 50.0 + 8.0 * t as f32, 60.0, 0.9, 1, Some("a"))];
    for kind in ["bytetrack", "botsort", "ocsort"] {
        let options: TrackerOptions = from_json(&format!(r#"{{"kind":"{kind}"}}"#));
        let mut native = MultiObjectTracker::new(options.kind).unwrap();
        let mut told = Tracker::new(options.clone()).unwrap();
        let mut untold = Tracker::new(options).unwrap();
        for t in 0..10 {
            told.update(&at(t));
            untold.update(&at(t));
            native.update(&at(t).iter().map(det).collect::<Vec<_>>());
        }
        told.skip_frames(4);
        told.skip_frames(5);
        native.skip_frames(9);
        untold.skip_frames(0);
        let (got, lost) = (told.update(&at(19)), untold.update(&at(19)));
        let want = native.update(&at(19).iter().map(det).collect::<Vec<_>>());
        assert_eq!((got.len(), got[0].track_id, got[0].age, told.frame_id()), (1, 1, 20, 20), "{kind}");
        assert_eq!((want[0].track_id, want[0].age, native.frame_id()), (1, 20, 20), "{kind}");
        assert_eq!((got[0].x1, got[0].x2), (want[0].bbox.x1, want[0].bbox.x2), "{kind}");
        assert!(lost.iter().all(|t| t.track_id != 1) && untold.frame_id() == 11, "{kind}");

        told.skip_frames(7);
        told.reset();
        assert_eq!(
            (told.update(&at(0))[0].age, told.frame_id()),
            (1, 1),
            "{kind}: a reset forgets the pause"
        );
    }
}

#[test]
fn occlusion_recovery_label_isolation_min_hits_and_json_contract() {
    // Stage-2 low-confidence recovery + dynamic names cleared on reset.
    let mut trk = Tracker::default();
    for step in 0..=6u32 {
        let cx = 100.0 + step as f32 * 10.0;
        let out = trk.update(&[
            ibox(cx - 30.0, 60.0, cx + 30.0, 140.0, 0.90, 2, Some("bicycle")),
            ibox(400.0, 400.0, 450.0, 450.0, 0.20, 2, Some("bicycle")),
        ]);
        assert_eq!((out.len(), out[0].track_id, out[0].name.as_str()), (1, 1, "bicycle"));
    }
    let rec = trk.update(&[ibox(119.0, 60.0, 179.0, 140.0, 0.20, 2, None)]);
    assert_eq!(
        (rec.len(), rec[0].track_id, rec[0].age, rec[0].hits, rec[0].name.as_str()),
        (1, 1, 8, 8, "bicycle")
    );
    trk.reset();
    assert_eq!(trk.update(&[ibox(10.0, 10.0, 60.0, 60.0, 0.9, 2, None)])[0].name, "class2");

    // Discarded boxes never relabel; same-frame conflicting labels are order-independent.
    let mut iso = Tracker::default();
    assert_eq!(iso.update(&[ibox(20.0, 20.0, 80.0, 80.0, 0.9, 0, Some("person"))])[0].name, "person");
    let t2 = iso.update(&[
        ibox(22.0, 20.0, 82.0, 80.0, 0.9, 0, None),
        ibox(80.0, 20.0, 20.0, 80.0, 0.95, 0, Some("deg")),
        ibox(20.0, 20.0, 80.0, 80.0, f32::NAN, 0, Some("nan")),
        ibox(20.0, 20.0, 80.0, 80.0, 0.05, 0, Some("low")),
    ]);
    assert_eq!((t2.len(), t2[0].name.as_str()), (1, "person"));
    let (a, b) = (
        ibox(10.0, 10.0, 60.0, 60.0, 0.95, 3, Some("truck")),
        ibox(100.0, 100.0, 150.0, 150.0, 0.80, 3, Some("van")),
    );
    let out_fwd = Tracker::default().update(&[a.clone(), b.clone()]);
    assert_eq!(out_fwd, Tracker::default().update(&[b, a]));
    assert!(out_fwd.iter().all(|t| t.name == "truck"));

    // min_hits = 2, JSON contract, and class-agnostic + track_buffer = 0.
    let mut mh = Tracker::new(from_json(r#"{"minHits":2,"classAware":true}"#)).unwrap();
    let good = ibox(20.0, 20.0, 80.0, 80.0, 0.9, 0, Some("dog"));
    assert!(
        mh.update(&[
            good.clone(),
            ibox(80.0, 20.0, 20.0, 80.0, 0.9, 0, None),
            ibox(20.0, 20.0, 80.0, 80.0, f32::NAN, 0, None)
        ])
        .is_empty()
    );
    let conf = mh.update(&[good]);
    assert_eq!((conf.len(), conf[0].track_id, conf[0].hits, conf[0].age), (1, 1, 2, 2));
    assert_eq!(
        sorted_json_keys(&conf[0]),
        ["age", "class", "hits", "name", "score", "state", "track_id", "x1", "x2", "y1", "y2"]
    );
    let ij = serde_json::to_value(mh.info()).unwrap();
    assert_eq!(
        (&ij["frameId"], &ij["activeTracks"], &ij["config"]["minHits"]),
        (&serde_json::json!(2), &serde_json::json!(1), &serde_json::json!(2))
    );

    let mut ag = Tracker::new(from_json(r#"{"classAware":false,"trackBuffer":0}"#)).unwrap();
    ag.update(&[ibox(10.0, 10.0, 60.0, 60.0, 0.9, 0, Some("a"))]);
    let t = ag.update(&[ibox(12.0, 10.0, 62.0, 60.0, 0.25, 2, Some("c"))]);
    assert_eq!((t[0].track_id, t[0].class, t[0].name.as_str()), (1, 2, "c"));
    assert!(ag.update(&[]).is_empty() && ag.lost_tracks() == 0);
}

#[test]
fn js_json_options_invalid_configs_and_folo2_pipeline() {
    let opts: TrackerOptions = serde_json::from_str(
        r#"{"highThresh":0.55,"lowThresh":0.15,"newTrackThresh":0.65,"matchIou":0.25,"secondMatchIou":0.45,"tentativeMatchIou":0.35,"trackBuffer":20,"minHits":2,"classAware":false,"classes":["cat"],"unknown":1}"#,
    )
    .unwrap();
    let cfg = opts.to_track_config().unwrap();
    assert_eq!(
        (
            cfg.high_thresh,
            cfg.low_thresh,
            cfg.new_track_thresh,
            cfg.track_buffer,
            cfg.min_hits,
            cfg.class_aware
        ),
        (0.55, 0.15, 0.65, 20, 2, false)
    );

    let boxes: Vec<TrackInputBox> = serde_json::from_str(
        r#"[{"class":0,"name":"p","score":0.9,"x1":1,"y1":2,"x2":30,"y2":40},{"class_id":1,"score":0.8,"x1":5,"y1":6,"x2":50,"y2":60},{"classId":2,"score":0.7,"x1":7,"y1":8,"x2":70,"y2":80}]"#,
    )
    .unwrap();
    assert_eq!((boxes[0].class, boxes[1].class, boxes[2].class), (0, 1, 2));

    for j in [
        r#"{"highThresh":-0.1}"#,
        r#"{"highThresh":0.5,"lowThresh":0.6}"#,
        r#"{"highThresh":0.5,"newTrackThresh":0.4}"#,
        r#"{"matchIou":1.2}"#,
        r#"{"tentativeMatchIou":-0.5}"#,
        r#"{"minHits":0}"#,
    ] {
        assert!(Tracker::new(from_json(j)).is_err(), "{j}");
    }
    for bad in [
        TrackerOptions { high_thresh: f32::NAN, ..Default::default() },
        TrackerOptions { second_match_iou: f32::INFINITY, ..Default::default() },
    ] {
        assert!(Tracker::new(bad).is_err());
    }

    // End-to-end folo2 -> Tracker wiring.
    let mut m = FoloV2Model::with_rng(FoloV2Config::new("n", 2).unwrap(), &mut Rng::seed(11)).unwrap();
    m.set_classes(vec!["alpha".into(), "beta".into()]).unwrap();
    zero_cls_biases(&m);
    let bytes = save_to_bytes("wasm-v2-track", "v2.folo", |p| m.save(p).unwrap());
    let det = block_on(Detector::load(bytes, from_json(r#"{"backend":"cpu","imgsz":128}"#))).unwrap();
    let rgba = rgba_gradient(128, 96);
    let res =
        block_on(det.detect(&rgba, 128, 96, from_json(r#"{"conf":0.3,"iou":0.7,"maxDet":20}"#))).unwrap();
    assert!(!res.response.boxes.is_empty());

    let mut trk = Tracker::new(TrackerOptions {
        classes: det.info().classes,
        ..from_json(r#"{"highThresh":0.35,"lowThresh":0.2,"newTrackThresh":0.35}"#)
    })
    .unwrap();
    let input: Vec<TrackInputBox> = res.response.boxes.iter().map(TrackInputBox::from).collect();
    let (f1, f2) = (trk.update(&input), trk.update(&input));
    assert!(!f1.is_empty() && f1.len() == f2.len());
    for (a, b) in f1.iter().zip(&f2) {
        assert_eq!((a.track_id, a.age, b.age, a.hits, b.hits), (b.track_id, 1, 2, 1, 2));
    }
}

/// Frame `t` of a camera that moves right by 6 pixels per frame over a static scene of blocks: its pixels, and two
/// objects of which the second is seen with a low score in every third frame.
fn moving_camera(t: u32) -> (Vec<u8>, Vec<TrackInputBox>) {
    let (w, h) = (160u32, 96u32);
    let shade =
        |x: u32, y: u32| ((x / 8).wrapping_mul(2_654_435_761) ^ (y / 8).wrapping_mul(3_266_489_917)) >> 24;
    let rgba = (0..w * h).flat_map(|i| {
        let v = shade(i % w + 6 * t, i / w) as u8;
        [v, v.wrapping_mul(3), 255 - v, 9]
    });
    let at = |x: f32, score, class| {
        let x = x - 6.0 * t as f32;
        ibox(x, 20.0, x + 24.0, 70.0, score, class, None)
    };
    let second = if t % 3 == 2 { 0.3 } else { 0.8 };
    (rgba.collect(), vec![at(60.0, 0.9, 0), at(110.0, second, 1)])
}

#[test]
fn botsort_and_ocsort_match_folo_vision_with_and_without_frames() {
    let track = TrackConfig { track_buffer: 5, ..Default::default() };
    let bot =
        BotSortConfig { track: track.clone(), with_reid: true, appearance_dist: 0.3, ..Default::default() };
    let still =
        BotSortConfig { track: track.clone(), gmc: GmcMethod::None, fuse_score: false, ..Default::default() };
    let oc = OcSortConfig { track: track.clone(), delta_t: 2, inertia: 0.4, ..Default::default() };
    let low = OcSortConfig { use_low_scores: true, gmc: GmcMethod::SparseBlockFlow, ..oc.clone() };
    for (json, cfg, uses_frames) in [
        (r#""kind":"botsort","withReid":true,"appearanceDist":0.3"#, TrackerConfig::BotSort(bot), true),
        (r#""kind":"BoT-SORT","gmc":"none","fuseScore":false"#, TrackerConfig::BotSort(still), false),
        (r#""kind":"ocsort","deltaT":2,"inertia":0.4"#, TrackerConfig::OcSort(oc), false),
        (
            r#""kind":"ocsort","deltaT":2,"inertia":0.4,"useLowScores":true,"gmc":"sparse_block_flow""#,
            TrackerConfig::OcSort(low),
            true,
        ),
        (r#""kind":null"#, TrackerConfig::ByteTrack(track), false),
    ] {
        let opts: TrackerOptions = from_json(&format!(r#"{{"trackBuffer":5,{json}}}"#));
        assert_eq!(opts.to_tracker_config(), Ok(cfg.clone()), "{json}");
        for with_frames in [false, true] {
            let mut wasm = Tracker::new(opts.clone()).unwrap();
            let mut native = MultiObjectTracker::new(cfg.clone()).unwrap();
            assert_eq!(
                (wasm.uses_frames(), wasm.info().uses_frames, wasm.config().kind),
                (uses_frames, uses_frames, cfg.kind())
            );
            let mut seen = 0;
            for t in 0..9 {
                let (rgba, boxes) = moving_camera(t);
                let dets: Vec<Detection> = boxes.iter().map(det).collect();
                let (got, want) = if with_frames {
                    let image = rgba_to_image(&rgba, 160, 96).unwrap();
                    let frame = FrameContext::new().with_image(&image).unwrap();
                    (
                        wasm.update_with_frame(&boxes, &rgba, 160, 96).unwrap(),
                        native.update_with(&dets, &frame).unwrap(),
                    )
                } else {
                    (wasm.update(&boxes), native.update(&dets))
                };
                assert_eq!(got.len(), want.len(), "{json} {t}");
                for (g, w) in got.iter().zip(&want) {
                    assert_eq!(
                        (g.track_id, g.age, g.hits, g.class, g.score),
                        (w.track_id, w.age, w.hits, w.class_id, w.score)
                    );
                    assert_eq!(
                        [g.x1, g.y1, g.x2, g.y2],
                        [w.bbox.x1, w.bbox.y1, w.bbox.x2, w.bbox.y2],
                        "{json} {t}"
                    );
                }
                seen += got.len();
            }
            assert!(seen > 9, "{json}: only {seen} tracked boxes");

            // A frame of the wrong size is refused, and the tracker goes on as if it had not come.
            let before = wasm.info();
            let (rgba, boxes) = moving_camera(9);
            assert!(wasm.update_with_frame(&boxes, &rgba[4..], 160, 96).is_err());
            assert_eq!(wasm.info(), before);
        }
    }
}

#[test]
fn frames_of_a_moving_camera_keep_the_track() {
    // A camera that turns fast: without its motion, the object seems to jump by more than its own width.
    let shifted = |t: u32| {
        let (rgba, _) = moving_camera(3 * t);
        let x = 70.0 - 18.0 * t as f32;
        (rgba, [ibox(x, 20.0, x + 16.0, 70.0, 0.9, 0, None)])
    };
    let ids = |with_frames: bool| -> Vec<u64> {
        let mut tracker = Tracker::new(from_json(r#"{"kind":"botsort"}"#)).unwrap();
        (0..3)
            .flat_map(|t| {
                let (rgba, boxes) = shifted(t);
                let found = if with_frames {
                    tracker.update_with_frame(&boxes, &rgba, 160, 96).unwrap()
                } else {
                    tracker.update(&boxes)
                };
                found.into_iter().map(|b| b.track_id)
            })
            .collect()
    };
    assert_eq!(ids(true), [1, 1, 1]);
    assert_ne!(ids(false), [1, 1, 1]);
}

#[test]
fn tracker_options_belong_to_their_algorithm() {
    let config = |json: &str| serde_json::to_value(Tracker::new(from_json(json)).unwrap().config()).unwrap();
    let shared = sorted_json_keys(&config("{}"));
    assert_eq!(config("{}")["kind"], "bytetrack");
    let own = |json: &str| -> Vec<String> {
        sorted_json_keys(&config(json)).into_iter().filter(|k| !shared.contains(k)).collect()
    };
    assert_eq!(
        own(r#"{"kind":"botsort"}"#),
        [
            "appearanceDist",
            "appearanceMomentum",
            "duplicateIou",
            "fuseScore",
            "gmc",
            "proximityIou",
            "withReid"
        ]
    );
    assert_eq!(own(r#"{"kind":"ocsort"}"#), ["deltaT", "gmc", "inertia", "useLowScores"]);
    assert_eq!(config(r#"{"kind":"botsort"}"#)["gmc"], "sparse_block_flow");
    assert_eq!(config(r#"{"kind":"ocsort"}"#)["gmc"], "none");

    for (json, message) in [
        (r#"{"gmc":"none"}"#, "gmc is not an option of the bytetrack tracker"),
        (r#"{"kind":"botsort","deltaT":3}"#, "deltaT is not an option of the botsort tracker"),
        (r#"{"kind":"ocsort","withReid":false}"#, "withReid is not an option of the ocsort tracker"),
    ] {
        assert_eq!(Tracker::new(from_json(json)).unwrap_err(), message);
    }
    for bad in [
        r#"{"kind":"ocsort","deltaT":0}"#,
        r#"{"kind":"ocsort","inertia":1.5}"#,
        r#"{"kind":"botsort","duplicateIou":-0.1}"#,
        r#"{"kind":"botsort","matchIou":2}"#,
    ] {
        assert!(Tracker::new(from_json(bad)).is_err(), "{bad}");
    }
    common::assert_json_err_all::<TrackerOptions>(&[
        r#"{"kind":"sort"}"#,
        r#"{"kind":"botsort","gmc":"orb"}"#,
    ]);
    assert_eq!(from_json::<TrackerOptions>(r#"{"kind":"oc-sort"}"#).kind, TrackerKind::OcSort);

    // OC-SORT leaves low scores out, so a name that comes with one is not learned either.
    let mut tracker = Tracker::new(from_json(r#"{"kind":"ocsort"}"#)).unwrap();
    tracker.update(&[ibox(10.0, 10.0, 50.0, 50.0, 0.9, 0, Some("cat"))]);
    let out = tracker.update(&[
        ibox(10.0, 10.0, 50.0, 50.0, 0.9, 0, None),
        ibox(100.0, 10.0, 150.0, 50.0, 0.3, 0, Some("dog")),
    ]);
    assert_eq!((out.len(), out[0].name.as_str()), (1, "cat"));
}
