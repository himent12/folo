//! ByteTrack FFI parity and model export (`folo`, `folo-f16`, `weights`, `onnx`, `coco_fit`) tests.

use std::ptr;

use folo_ffi::{FoloDetection, FoloStatus, folo_tracker_new, folo_tracker_reset, folo_tracker_update};
use folo_nn::io::ModelFile;
use folo_test_support::TestDir;
use folo_vision::preset::{COCO_CLASSES, metadata_coco_fit};
use folo_vision::{ByteTracker, Detection, TrackConfig, Xyxy};

use crate::{
    borrow_json, cstr, export, info_json, load, output, owned_tracker, owned_tracks, save_tiny_v1,
    save_tiny_v2, take_json,
};

fn fdet(x1: f32, y1: f32, x2: f32, y2: f32, score: f32, class_id: u32) -> FoloDetection {
    FoloDetection { x1, y1, x2, y2, score, class_id }
}

#[test]
fn tracker_matches_rust_bytetrack_and_resets_cleanly() {
    let opts = cstr(
        r#"{"high_thresh":0.5,"low_thresh":0.1,"new_track_thresh":0.6,"track_buffer":5,"min_hits":1,"class_aware":true}"#,
    );
    let trk = owned_tracker(output(|out| unsafe { folo_tracker_new(opts.as_ptr(), out) }));
    let mut rust_trk = ByteTracker::new(TrackConfig { track_buffer: 5, ..Default::default() }).unwrap();

    for step in 0..5u32 {
        let x = 40.0 + step as f32 * 10.0;
        let ffi_dets = [fdet(x, 50.0, x + 40.0, 110.0, 0.90, 0)];
        let rust_dets = [Detection { bbox: Xyxy::new(x, 50.0, x + 40.0, 110.0), score: 0.90, class: 0 }];

        let want = rust_trk.update(&rust_dets);
        let list = owned_tracks(output(|out| unsafe {
            folo_tracker_update(trk.as_mut_ptr(), ffi_dets.as_ptr(), ffi_dets.len(), out)
        }));
        let tl = list.get();
        assert_eq!((tl.frame_id, tl.count), (rust_trk.frame_id(), want.len()));
        let got = unsafe { std::slice::from_raw_parts(tl.tracks, tl.count) };
        assert_eq!(
            (got[0].track_id, got[0].age, got[0].hits, got[0].class_id, got[0].x1.to_bits()),
            (want[0].track_id, want[0].age, want[0].hits, want[0].class_id, want[0].bbox.x1.to_bits())
        );
        assert_eq!(borrow_json(tl.json)["tracks"][0]["track_id"], want[0].track_id);
    }

    // Empty frame (coasting): NULL pointer with count 0 succeeds cleanly.
    let want_empty = rust_trk.update(&[]);
    let empty =
        owned_tracks(output(|out| unsafe { folo_tracker_update(trk.as_mut_ptr(), ptr::null(), 0, out) }));
    assert_eq!((empty.get().count, empty.get().tracks.is_null()), (want_empty.len(), true));
    assert_eq!(borrow_json(empty.get().json)["lost_count"], 1);

    // Reset restores frame_id = 0 and next track_id = 1.
    assert_eq!(unsafe { folo_tracker_reset(trk.as_mut_ptr()) }, FoloStatus::Ok.code());
    let fresh = [fdet(10.0, 10.0, 60.0, 60.0, 0.95, 2)];
    let list =
        owned_tracks(output(|out| unsafe { folo_tracker_update(trk.as_mut_ptr(), fresh.as_ptr(), 1, out) }));
    assert_eq!((list.get().frame_id, list.get().count), (1, 1));
    let got = unsafe { &*list.get().tracks };
    assert_eq!((got.track_id, got.class_id, got.hits), (1, 2, 1));

    // Exercise ByteTrack auto-clamping (high_thresh=0.05 clamps default low_thresh<=0.05), min_hits=2,
    // class_aware=false, and malformed NaN/inverted detection boxes without panicking.
    let edge_opts = cstr(r#"{"high_thresh":0.05,"min_hits":2,"class_aware":false}"#);
    let trk2 = owned_tracker(output(|out| unsafe { folo_tracker_new(edge_opts.as_ptr(), out) }));
    let f1 = [
        fdet(10.0, 10.0, 50.0, 50.0, 0.80, 0),
        fdet(f32::NAN, 0.0, 10.0, 10.0, 0.90, 0),
        fdet(60.0, 60.0, 20.0, 20.0, 0.90, 0),
    ];
    let l1 = owned_tracks(output(|out| unsafe {
        folo_tracker_update(trk2.as_mut_ptr(), f1.as_ptr(), f1.len(), out)
    }));
    assert_eq!(l1.get().count, 0, "min_hits=2 keeps tentative track unconfirmed on frame 1");

    // Frame 2 with different class_id (class_aware=false) confirms the same track!
    let f2 = [fdet(12.0, 11.0, 52.0, 51.0, 0.85, 7)];
    let l2 = owned_tracks(output(|out| unsafe {
        folo_tracker_update(trk2.as_mut_ptr(), f2.as_ptr(), f2.len(), out)
    }));
    assert_eq!(l2.get().count, 1);
    assert_eq!(unsafe { &*l2.get().tracks }.hits, 2);
}

#[test]
fn export_v1_and_v2_formats_preserve_coco_fit_and_validate_options() {
    let dir = TestDir::new("ffi-export");
    let coco_classes: Vec<String> = COCO_CLASSES.iter().map(|s| (*s).to_string()).collect();

    for (tag, is_v2) in [("v1", false), ("v2", true)] {
        let stamped_src = dir.join(format!("{tag}-coco.folo"));
        let custom_src = dir.join(format!("{tag}-custom.folo"));
        if is_v2 {
            save_tiny_v2(&stamped_src, coco_classes.clone(), 64, true);
            save_tiny_v2(&custom_src, coco_classes.clone(), 64, false);
        } else {
            save_tiny_v1(&stamped_src, coco_classes.clone(), 64, true);
            save_tiny_v1(&custom_src, coco_classes.clone(), 64, false);
        }

        // Export stamped checkpoint to folo, folo-f16, weights -> folo.coco_fit = "true" preserved!
        for fmt_name in ["folo", "folo-f16", "weights"] {
            let dst = dir.join(format!("{tag}-{fmt_name}.folo"));
            let meta_json = take_json(output(|out| export(&stamped_src, fmt_name, &dst, None, Some(out))));
            assert_eq!(meta_json["format"], fmt_name);
            assert_eq!(meta_json["coco_fit"], true);
            assert!(dst.exists());

            let reopened = ModelFile::open(&dst).unwrap();
            assert_eq!(metadata_coco_fit(reopened.metadata()), Some(true), "{tag} {fmt_name} coco_fit");

            // Reload via folo_detector_load and confirm coco_fit + coco_o2m tier survive!
            let det = load(&dst, cr#"{"device":"cpu"}"#);
            let info = info_json(det.as_ptr());
            assert_eq!(info["coco_fit"], true);
            assert_eq!(info["checkpoint_profile"], "coco_o2m");
        }

        // Unmarked custom checkpoint (even with 80 COCO names) must NOT be stamped coco_fit!
        let custom_dst = dir.join(format!("{tag}-custom-f16.folo"));
        assert_eq!(export(&custom_src, "folo-f16", &custom_dst, None, None), FoloStatus::Ok.code());
        assert_eq!(metadata_coco_fit(ModelFile::open(&custom_dst).unwrap().metadata()), None);

        // Exporting an already-fused checkpoint as `weights` and ONNX-only options on non-ONNX fail cleanly.
        assert_eq!(
            export(
                &dir.join(format!("{tag}-folo.folo")),
                "weights",
                &dir.join(format!("{tag}-bad-weights.folo")),
                None,
                None
            ),
            FoloStatus::InvalidConfig.code()
        );
        let onnx_opt = cstr(r#"{"imgsz":64}"#);
        assert_eq!(
            export(&stamped_src, "folo", &dir.join(format!("{tag}-bad-opt.folo")), Some(&onnx_opt), None),
            FoloStatus::InvalidConfig.code()
        );

        // ONNX export with dynamic batch succeeds and writes non-empty protobuf bytes.
        let onnx_dst = dir.join(format!("{tag}.onnx"));
        let dyn_opts = cstr(r#"{"imgsz":64,"dynamic_batch":true}"#);
        let onnx_json =
            take_json(output(|out| export(&stamped_src, "onnx", &onnx_dst, Some(&dyn_opts), Some(out))));
        assert_eq!(onnx_json["format"], "onnx");
        assert_eq!(onnx_json["dynamic_batch"], true);
        assert!(onnx_json["bytes"].as_u64().unwrap() > 100 && onnx_dst.exists());

        // ONNX export with decode=true, half=true, and atomic overwrite of existing onnx_dst!
        let dec_opts = cstr(r#"{"imgsz":64,"decode":true,"half":true,"max_det":20}"#);
        let dec_json =
            take_json(output(|out| export(&stamped_src, "onnx", &onnx_dst, Some(&dec_opts), Some(out))));
        assert_eq!(dec_json["dtype"], "f16");
        assert_eq!(dec_json["decode"], true);

        // Mutually exclusive batch + dynamic_batch and directory output_path fail cleanly.
        let conflict = cstr(r#"{"batch":2,"dynamic_batch":true}"#);
        assert_eq!(
            export(&stamped_src, "onnx", &dir.join(format!("{tag}-conflict.onnx")), Some(&conflict), None),
            FoloStatus::InvalidConfig.code()
        );
        assert_eq!(export(&stamped_src, "folo", dir.path(), None, None), FoloStatus::InvalidConfig.code());
    }
}
