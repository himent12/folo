//! Tracker kinds and frames with pixels, compared with the engine's trackers.

use std::ffi::CStr;
use std::ptr;

use folo_data::Image;
use folo_ffi::{
    FoloDetection, FoloImageView, FoloPixelFormat, FoloStatus, FoloTrackList, FoloTracker, FoloTrackerKind,
    folo_track_list_free, folo_tracker_free, folo_tracker_new_kind, folo_tracker_reset,
    folo_tracker_skip_frames, folo_tracker_update, folo_tracker_update_pixels,
};
use folo_vision::{
    BotSortConfig, Detection, FrameContext, GmcMethod, MultiObjectTracker, OcSortConfig, TrackedDetection,
    TrackerConfig, TrackerKind, Xyxy,
};

use crate::{OwnedPtr, borrow_json, caller_frame, frame_kinds, last_err, output};

const SIZE: (u32, u32) = (240, 180);

fn new_kind(kind: FoloTrackerKind, opts: &CStr) -> OwnedPtr<FoloTracker> {
    let made = output(|out| unsafe { folo_tracker_new_kind(kind.code(), opts.as_ptr(), out) });
    OwnedPtr::new(made, folo_tracker_free)
}

fn update(
    trk: &OwnedPtr<FoloTracker>,
    dets: &[Detection],
    frame: Option<&FoloImageView>,
) -> Vec<TrackedDetection> {
    update_with_sources(trk, dets, frame).0
}

/// The tracks, and the index in `dets` of the detection that each one has.
fn update_with_sources(
    trk: &OwnedPtr<FoloTracker>,
    dets: &[Detection],
    frame: Option<&FoloImageView>,
) -> (Vec<TrackedDetection>, Vec<usize>) {
    let input: Vec<FoloDetection> = dets.iter().map(FoloDetection::from).collect();
    let frame = frame.map_or(ptr::null(), ptr::from_ref);
    let list = output(|out| unsafe {
        folo_tracker_update_pixels(trk.as_mut_ptr(), input.as_ptr(), input.len(), frame, out)
    });
    let list = OwnedPtr::<FoloTrackList>::new(list, folo_track_list_free);
    let l = list.get();
    let json = borrow_json(l.json);
    assert_eq!(json["tracks"].as_array().unwrap().len(), l.count);
    let sources: Vec<usize> = serde_json::from_value(json["sources"].clone()).unwrap();
    let tracks = if l.count == 0 { &[] } else { unsafe { std::slice::from_raw_parts(l.tracks, l.count) } };
    let track = |t: &folo_ffi::FoloTrackedDetection| TrackedDetection {
        track_id: t.track_id,
        age: t.age,
        hits: t.hits,
        class_id: t.class_id,
        score: t.score,
        bbox: Xyxy::new(t.x1, t.y1, t.x2, t.y2),
    };
    let tracks: Vec<_> = tracks.iter().map(track).collect();
    assert_eq!(sources.len(), tracks.len());
    for (track, &source) in tracks.iter().zip(&sources) {
        assert_eq!((track.class_id, track.score), (dets[source].class, dets[source].score));
    }
    (tracks, sources)
}

fn det(x: f32, y: f32) -> Detection {
    Detection { bbox: Xyxy::new(x, y, x + 24.0, y + 40.0), score: 0.9, class: 0 }
}

/// What a camera sees at `left` of a wall of random tiles.
fn wall(left: i64) -> Image {
    let mut img = Image::new(SIZE.0, SIZE.1, [0; 3]);
    for (i, px) in img.data.as_chunks_mut::<3>().0.iter_mut().enumerate() {
        let (x, y) = (i as i64 % i64::from(SIZE.0) + left, i as i64 / i64::from(SIZE.0));
        let tile = ((x / 6) as u32).wrapping_mul(0x9E37_79B1) ^ ((y / 6) as u32).wrapping_mul(0x85EB_CA77);
        let v = tile.wrapping_mul(0xC2B2_AE3D) >> 8;
        *px = [v as u8, (v >> 8) as u8 / 2, (v >> 16) as u8];
    }
    img
}

#[test]
fn pixels_let_trackers_follow_a_moving_camera_in_every_format() {
    // The camera jumps further than the objects are wide, and back.
    let lefts = [300i64, 340, 300, 345, 310, 350];
    let frames = lefts.map(wall);
    let dets = lefts.map(|left| [340.0, 440.0].map(|x| det(x - left as f32, 60.0)));
    let botsort = TrackerConfig::from(TrackerKind::BotSort);
    let ocsort = OcSortConfig { gmc: GmcMethod::SparseBlockFlow, ..Default::default() };
    for (i, (kind, opts, cfg)) in [
        (FoloTrackerKind::BotSort, c"", botsort),
        (FoloTrackerKind::OcSort, cr#"{"gmc":"sparse_block_flow"}"#, TrackerConfig::OcSort(ocsort)),
    ]
    .into_iter()
    .enumerate()
    {
        let mut rust = MultiObjectTracker::new(cfg).unwrap();
        let context = |i: usize| FrameContext::new().with_image(&frames[i]).unwrap();
        let want: Vec<_> =
            (0..frames.len()).map(|i| rust.update_with(&dets[i], &context(i)).unwrap()).collect();
        // Without the pixels, every jump looks like new objects.
        let mut blind = MultiObjectTracker::new(rust_kind(kind)).unwrap();
        let blind: Vec<_> = dets.iter().map(|d| blind.update(d)).collect();
        assert!(want.iter().all(|t| t.iter().map(|t| t.track_id).eq([1, 2])), "{kind:?}: {want:?}");
        assert_ne!(blind, want);

        for (format, pad) in frame_kinds(i) {
            let trk = new_kind(kind, opts);
            let run = || {
                let track = |(img, d): (&Image, &[Detection; 2])| {
                    let (_pixels, view) = caller_frame(img, format, pad);
                    update(&trk, d, Some(&view))
                };
                frames.iter().zip(&dets).map(track).collect::<Vec<_>>()
            };
            assert_eq!(run(), want, "{kind:?} {format:?} {pad}");
            // A reset forgets the last picture too.
            assert_eq!(unsafe { folo_tracker_reset(trk.as_mut_ptr()) }, FoloStatus::Ok.code());
            assert_eq!(run(), want, "{kind:?} {format:?} {pad} after a reset");
        }
        let trk = new_kind(kind, opts);
        assert_eq!(dets.iter().map(|d| update(&trk, d, None)).collect::<Vec<_>>(), blind);
    }
}

fn rust_kind(kind: FoloTrackerKind) -> TrackerKind {
    match kind {
        FoloTrackerKind::ByteTrack => TrackerKind::ByteTrack,
        FoloTrackerKind::BotSort => TrackerKind::BotSort,
        FoloTrackerKind::OcSort => TrackerKind::OcSort,
    }
}

#[test]
fn sources_tell_detections_with_equal_scores_apart() {
    let [a, b, c] = [10.0, 90.0, 170.0].map(|x| det(x, 60.0));
    let weak = Detection { score: 0.01, ..det(200.0, 10.0) };
    let broken = Detection { bbox: Xyxy::new(f32::NAN, 0.0, 9.0, 9.0), ..a };
    // Every frame has the objects in another order, between detections that no tracker can use.
    let scene: [(&[Detection], &[usize]); 6] = [
        (&[weak, broken, a, b, c], &[2, 3, 4]),
        (&[c, broken, a, weak, b], &[2, 4, 0]),
        (&[broken, c, b, a], &[3, 2, 1]),
        (&[broken, b], &[1]),
        (&[weak, broken], &[]),
        (&[], &[]),
    ];
    let img = wall(0);
    let (_pixels, view) = caller_frame(&img, FoloPixelFormat::Bgr24, 0);
    let context = FrameContext::new().with_image(&img).unwrap();
    for kind in [FoloTrackerKind::ByteTrack, FoloTrackerKind::BotSort, FoloTrackerKind::OcSort] {
        for frame in [None, Some(&view)] {
            let trk = new_kind(kind, c"{}");
            for run in 0..2 {
                let mut rust = MultiObjectTracker::new(rust_kind(kind)).unwrap();
                for (t, (dets, want)) in scene.iter().enumerate() {
                    let tracks = match frame {
                        Some(_) => rust.update_with(dets, &context).unwrap(),
                        None => rust.update(dets),
                    };
                    let got = update_with_sources(&trk, dets, frame);
                    let place = format!("{kind:?}, pixels: {}, run {run}, frame {t}", frame.is_some());
                    assert_eq!(got, (tracks, rust.active_sources()), "{place}");
                    assert_eq!(got.1, *want, "{place}");
                }
                assert_eq!(unsafe { folo_tracker_reset(trk.as_mut_ptr()) }, FoloStatus::Ok.code());
            }
        }
    }
}

/// The JSON of an update without pixels.
fn update_json(trk: &OwnedPtr<FoloTracker>, dets: &[Detection]) -> serde_json::Value {
    let input: Vec<FoloDetection> = dets.iter().map(FoloDetection::from).collect();
    let list =
        output(|out| unsafe { folo_tracker_update(trk.as_mut_ptr(), input.as_ptr(), input.len(), out) });
    let list = OwnedPtr::<FoloTrackList>::new(list, folo_track_list_free);
    let json = borrow_json(list.get().json);
    assert_eq!(json["frame_id"], list.get().frame_id);
    json
}

/// Somebody who walks on by more than their own width during a pause of 14 frames.
#[test]
fn skipped_frames_count_as_in_the_engine() {
    let walker = |t: u32| [det(20.0 + 8.0 * t as f32, 60.0)];
    let skip =
        |trk: &OwnedPtr<FoloTracker>, frames| unsafe { folo_tracker_skip_frames(trk.as_mut_ptr(), frames) };
    let (_pixels, good) = caller_frame(&wall(0), FoloPixelFormat::Bgr24, 0);
    let broken = FoloImageView { channels: 5, ..good };
    let cases: [(&[i32], u64); 4] = [(&[0], 2), (&[14], 1), (&[5, 0, 9], 1), (&[i32::MAX; 2], 2)];
    for kind in [FoloTrackerKind::ByteTrack, FoloTrackerKind::BotSort, FoloTrackerKind::OcSort] {
        let silent = new_kind(kind, c"{}");
        let mut before: Vec<_> = (0..20).map(|t| update_json(&silent, &walker(t))).collect();
        before.push(update_json(&silent, &walker(34)));
        for (calls, id) in cases {
            let trk = new_kind(kind, c"{}");
            for run in 0..2 {
                let place = format!("{kind:?} {calls:?}, run {run}");
                let mut rust = MultiObjectTracker::new(rust_kind(kind)).unwrap();
                for t in 0..20 {
                    assert_eq!(update_json(&trk, &walker(t)), before[t as usize], "{place}, frame {t}");
                    rust.update(&walker(t));
                }
                for &frames in calls {
                    assert_eq!(skip(&trk, frames), FoloStatus::Ok.code());
                    rust.skip_frames(frames as u32);
                }
                // Neither a wrong number nor a refused frame changes what was said before.
                for wrong in [-1, i32::MIN] {
                    assert_eq!(skip(&trk, wrong), FoloStatus::InvalidConfig.code());
                    assert!(last_err().0.unwrap().ends_with(&format!("got {wrong}")));
                }
                let mut list: *mut FoloTrackList = ptr::null_mut();
                let status = unsafe {
                    folo_tracker_update_pixels(trk.as_mut_ptr(), ptr::null(), 0, &broken, &mut list)
                };
                assert_eq!((status, list.is_null()), (FoloStatus::InvalidImage.code(), true));

                let got = update_json(&trk, &walker(34));
                let want = rust.update(&walker(34));
                assert_eq!((got["tracks"].as_array().unwrap().len(), want.len()), (1, 1), "{place}");
                assert_eq!(got["tracks"][0]["track_id"], id, "{place}");
                assert_eq!(got["tracks"][0]["age"], want[0].age, "{place}");
                assert_eq!(got["frame_id"], rust.frame_id(), "{place}");
                assert_eq!(got == before[20], calls == [0], "{place}");
                let after = update(&trk, &walker(35), None);
                assert_eq!(after, rust.update(&walker(35)), "{place}");

                // A reset clears the number: the second run starts at frame 1 again.
                assert_eq!(skip(&trk, 7), FoloStatus::Ok.code());
                assert_eq!(unsafe { folo_tracker_reset(trk.as_mut_ptr()) }, FoloStatus::Ok.code());
            }
        }
    }
    let status = unsafe { folo_tracker_skip_frames(ptr::null_mut(), 1) };
    assert_eq!(status, FoloStatus::InvalidHandle.code());
}

#[test]
fn appearance_sees_the_same_colors_in_every_format() {
    // A red and a blue object that trade places.
    let picture = |red: i64, blue: i64| {
        let mut img = Image::new(SIZE.0, SIZE.1, [90; 3]);
        for (x, color) in [(red, [220, 20, 30]), (blue, [30, 20, 220])] {
            img.fill_rect(x, 60, x + 24, 100, color);
        }
        img
    };
    let frames = [(100, 116), (116, 100), (100, 116)].map(|(a, b)| picture(a, b));
    let dets = [100.0, 116.0].map(|x| det(x, 60.0));
    let opts = cr#"{"with_reid":true,"proximity_iou":0.1,"gmc":"none"}"#;
    let cfg =
        BotSortConfig { with_reid: true, proximity_iou: 0.1, gmc: GmcMethod::None, ..Default::default() };
    let follow = |frames: &[Image; 3]| {
        let mut trk = MultiObjectTracker::new(TrackerConfig::BotSort(cfg.clone())).unwrap();
        let context = |img| FrameContext::new().with_image(img).unwrap();
        frames.each_ref().map(|img| trk.update_with(&dets, &context(img)).unwrap())
    };
    let want = follow(&frames);
    // Otherwise the comparison below would pass on frames whose red and blue were mixed up.
    let mut mixed_up = frames.clone();
    folo_data::augment::swap_red_blue(&mut mixed_up[1]);
    assert_ne!(follow(&mixed_up), want);

    for formats in [
        [FoloPixelFormat::Rgb24, FoloPixelFormat::Bgr24, FoloPixelFormat::Rgba32],
        [FoloPixelFormat::Bgra32, FoloPixelFormat::Rgb24, FoloPixelFormat::Bgr24],
    ] {
        let trk = new_kind(FoloTrackerKind::BotSort, opts);
        for ((img, format), want) in frames.iter().zip(formats).zip(&want) {
            let (_pixels, view) = caller_frame(img, format, 0);
            assert_eq!(&update(&trk, &dets, Some(&view)), want, "{format:?}");
        }
    }
}

#[test]
fn kinds_options_and_frames_are_checked_and_errors_change_nothing() {
    let mut out: *mut FoloTracker = ptr::dangling_mut();
    for kind in [-1, 3, i32::MAX] {
        let status = unsafe { folo_tracker_new_kind(kind, ptr::null(), &mut out) };
        assert_eq!((status, out.is_null()), (FoloStatus::InvalidConfig.code(), true));
        assert!(last_err().0.unwrap().contains("tracker kind"));
    }
    let opts = cr#"{"with_reid":true}"#;
    let status = unsafe { folo_tracker_new_kind(FoloTrackerKind::OcSort.code(), opts.as_ptr(), &mut out) };
    assert_eq!(status, FoloStatus::InvalidConfig.code());
    assert_eq!(
        unsafe { folo_tracker_new_kind(0, ptr::null(), ptr::null_mut()) },
        FoloStatus::NullPointer.code()
    );

    let img = wall(0);
    let (_pixels, good) = caller_frame(&img, FoloPixelFormat::Bgr24, 0);
    let mut list: *mut FoloTrackList = ptr::null_mut();
    for kind in [FoloTrackerKind::ByteTrack, FoloTrackerKind::BotSort, FoloTrackerKind::OcSort] {
        let trk = new_kind(kind, c"{}");
        let first = update(&trk, &[det(10.0, 10.0)], Some(&good));
        assert_eq!(first.len(), 1);
        let one = FoloDetection::from(&det(10.0, 10.0));
        for (frame, dets, n, want) in [
            (FoloImageView { channels: 5, ..good }, ptr::from_ref(&one), 1, FoloStatus::InvalidImage),
            (FoloImageView { data_len: 7, ..good }, ptr::from_ref(&one), 1, FoloStatus::InvalidImage),
            (FoloImageView { stride_bytes: 1, ..good }, ptr::from_ref(&one), 1, FoloStatus::InvalidImage),
            (FoloImageView { data: ptr::null(), ..good }, ptr::from_ref(&one), 1, FoloStatus::NullPointer),
            (good, ptr::null(), 1, FoloStatus::NullPointer),
        ] {
            let status = unsafe { folo_tracker_update_pixels(trk.as_mut_ptr(), dets, n, &frame, &mut list) };
            assert_eq!((status, list.is_null()), (want.code(), true), "{kind:?} {frame:?}");
        }
        // The next frame is the second one.
        let next = update(&trk, &[det(10.0, 10.0)], Some(&good));
        assert_eq!((next[0].track_id, next[0].age), (first[0].track_id, first[0].age + 1));
    }
    let status = unsafe { folo_tracker_update_pixels(ptr::null_mut(), ptr::null(), 0, &good, &mut list) };
    assert_eq!(status, FoloStatus::InvalidHandle.code());
}
