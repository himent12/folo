//! ByteTrack FFI parity and model export (formats, `coco_fit`, damaged checkpoints) tests.

use std::path::Path;

use folo_ffi::{FoloDetection, FoloStatus, folo_tracker_reset};
use folo_nn::io::ModelFile;
use folo_test_support::TestDir;
use folo_vision::preset::{COCO_CLASSES, metadata_coco_fit};
use folo_vision::{ByteTracker, Detection, TrackConfig, Xyxy};
use serde_json::json;

use crate::{
    borrow_json, cstr, export, info_json, last_err, load, output, save_tiny, take_json, tracker_new,
    tracker_update,
};

fn fdet(x1: f32, y1: f32, x2: f32, y2: f32, score: f32, class_id: u32) -> FoloDetection {
    FoloDetection { x1, y1, x2, y2, score, class_id }
}

#[test]
fn tracker_matches_rust_bytetrack_and_resets_cleanly() {
    let trk = tracker_new(cr#"{"high_thresh":0.5,"low_thresh":0.1,"new_track_thresh":0.6,"track_buffer":5,"min_hits":1,"class_aware":true}"#);
    let mut rust_trk = ByteTracker::new(TrackConfig { track_buffer: 5, ..Default::default() }).unwrap();

    for step in 0..5u32 {
        let x = 40.0 + step as f32 * 10.0;
        let want = rust_trk.update(&[Detection {
            bbox: Xyxy::new(x, 50.0, x + 40.0, 110.0),
            score: 0.90,
            class: 0,
        }]);
        let list = tracker_update(&trk, Some(&[fdet(x, 50.0, x + 40.0, 110.0, 0.90, 0)]));
        let tl = list.get();
        assert_eq!((tl.frame_id, tl.count), (rust_trk.frame_id(), want.len()));
        let got = unsafe { std::slice::from_raw_parts(tl.tracks, tl.count) };
        assert_eq!(
            (got[0].track_id, got[0].age, got[0].hits, got[0].class_id, got[0].x1.to_bits()),
            (want[0].track_id, want[0].age, want[0].hits, want[0].class_id, want[0].bbox.x1.to_bits())
        );
        assert_eq!(borrow_json(tl.json)["tracks"][0]["track_id"], want[0].track_id);
    }

    let want_empty = rust_trk.update(&[]);
    let empty = tracker_update(&trk, None);
    assert_eq!((empty.get().count, empty.get().tracks.is_null()), (want_empty.len(), true));
    assert_eq!(borrow_json(empty.get().json)["lost_count"], 1);

    assert_eq!(unsafe { folo_tracker_reset(trk.as_mut_ptr()) }, FoloStatus::Ok.code());
    let list = tracker_update(&trk, Some(&[fdet(10.0, 10.0, 60.0, 60.0, 0.95, 2)]));
    assert_eq!((list.get().frame_id, list.get().count), (1, 1));
    let got = unsafe { &*list.get().tracks };
    assert_eq!((got.track_id, got.class_id, got.hits), (1, 2, 1));

    let trk2 = tracker_new(cr#"{"high_thresh":0.05,"min_hits":2,"class_aware":false}"#);
    let l1 = tracker_update(
        &trk2,
        Some(&[
            fdet(10.0, 10.0, 50.0, 50.0, 0.80, 0),
            fdet(f32::NAN, 0.0, 10.0, 10.0, 0.90, 0),
            fdet(60.0, 60.0, 20.0, 20.0, 0.90, 0),
        ]),
    );
    assert_eq!(l1.get().count, 0, "min_hits=2 keeps tentative track unconfirmed on frame 1");
    let l2 = tracker_update(&trk2, Some(&[fdet(12.0, 11.0, 52.0, 51.0, 0.85, 7)]));
    assert_eq!((l2.get().count, unsafe { &*l2.get().tracks }.hits), (1, 2));
}

#[test]
fn export_v1_and_v2_formats_preserve_coco_fit_and_validate_options() {
    let dir = TestDir::new("ffi-export");
    let coco_classes: Vec<String> = COCO_CLASSES.iter().map(|s| (*s).to_string()).collect();

    for (tag, is_v2) in [("v1", false), ("v2", true)] {
        let (stamped_src, custom_src) =
            (dir.join(format!("{tag}-coco.folo")), dir.join(format!("{tag}-custom.folo")));
        save_tiny(is_v2, &stamped_src, coco_classes.clone(), 64, true);
        save_tiny(is_v2, &custom_src, coco_classes.clone(), 64, false);

        for fmt_name in ["folo", "folo-f16", "weights"] {
            let dst = dir.join(format!("{tag}-{fmt_name}.folo"));
            let meta_json = take_json(output(|out| export(&stamped_src, fmt_name, &dst, None, Some(out))));
            assert!(meta_json["format"] == fmt_name && meta_json["coco_fit"] == true && dst.exists());
            assert_eq!(
                metadata_coco_fit(ModelFile::open(&dst).unwrap().metadata()),
                Some(true),
                "{tag} {fmt_name}"
            );
            let det = load(&dst, cr#"{"device":"cpu"}"#);
            let info = info_json(det.as_ptr());
            assert!(info["coco_fit"] == true && info["checkpoint_profile"] == "coco_o2m");
        }

        let custom_dst = dir.join(format!("{tag}-custom-f16.folo"));
        assert_eq!(export(&custom_src, "folo-f16", &custom_dst, None, None), FoloStatus::Ok.code());
        assert_eq!(metadata_coco_fit(ModelFile::open(&custom_dst).unwrap().metadata()), None);

        let onnx_opt = cstr(r#"{"imgsz":64}"#);
        let conflict = cstr(r#"{"batch":2,"dynamic_batch":true}"#);
        for (src, fmt, dst, opt) in [
            (
                dir.join(format!("{tag}-folo.folo")),
                "weights",
                dir.join(format!("{tag}-bad-weights.folo")),
                None,
            ),
            (stamped_src.clone(), "folo", dir.join(format!("{tag}-bad-opt.folo")), Some(onnx_opt.as_c_str())),
            (
                stamped_src.clone(),
                "onnx",
                dir.join(format!("{tag}-conflict.onnx")),
                Some(conflict.as_c_str()),
            ),
            (stamped_src.clone(), "folo", dir.path().to_path_buf(), None),
        ] {
            assert_eq!(export(&src, fmt, &dst, opt, None), FoloStatus::InvalidConfig.code());
        }

        let onnx_dst = dir.join(format!("{tag}.onnx"));
        let onnx_json = take_json(output(|out| {
            export(&stamped_src, "onnx", &onnx_dst, Some(cr#"{"imgsz":64,"dynamic_batch":true}"#), Some(out))
        }));
        assert!(
            onnx_json["format"] == "onnx"
                && onnx_json["dynamic_batch"] == true
                && onnx_json["bytes"].as_u64().unwrap() > 100
                && onnx_dst.exists()
        );

        let dec_json = take_json(output(|out| {
            export(
                &stamped_src,
                "onnx",
                &onnx_dst,
                Some(cr#"{"imgsz":64,"decode":true,"half":true,"max_det":20}"#),
                Some(out),
            )
        }));
        assert!(dec_json["dtype"] == "f16" && dec_json["decode"] == true);

        // The shape of a camera's pictures instead of a square.
        let wide = cr#"{"imgsz":64,"frame":[1280,480]}"#;
        let wide = take_json(output(|out| export(&stamped_src, "onnx", &onnx_dst, Some(wide), Some(out))));
        assert_eq!((&wide["imgsz"], &wide["height"], &wide["width"]), (&json!(64), &json!(32), &json!(64)));
        assert_eq!(wide["inputs"][0]["shape"], json!([1, 3, 32, 64]));
        for (format, options) in [
            ("onnx", cr#"{"frame":[1280,480],"dynamic":true}"#),
            ("onnx", cr#"{"frame":[1280,480],"dynamic_hw":true}"#),
            ("onnx", cr#"{"frame":[1280,0]}"#),
            ("onnx", cr#"{"frame":[1280]}"#),
            ("folo", cr#"{"frame":[1280,480]}"#),
        ] {
            let status = export(&stamped_src, format, &onnx_dst, Some(options), None);
            assert_eq!(status, FoloStatus::InvalidConfig.code(), "{options:?}");
        }
    }
}

/// Writes a checkpoint without averaged weights. One of an older FOLO has no checksum.
fn write_checkpoint(path: &Path, checksum: bool) {
    use folo_nn::io::{
        BestState, CheckpointParts, FileKind, ModelConfig, RngState, checkpoint_contents, safetensors,
        save_checkpoint,
    };
    use folo_nn::optim::{Sgd, StandardGroups};
    use folo_nn::{DecayKind, LrSchedule};
    let mut model = folo_vision::FoloModel::with_rng(
        ModelConfig::new("n", 1).unwrap(),
        &mut folo_core::rng::Rng::seed(1),
    )
    .unwrap();
    model.set_classes(vec!["cat".into()]).unwrap();
    model.set_imgsz(64);
    let mut meta = model.metadata().unwrap();
    meta.kind = FileKind::Checkpoint;
    let parts = CheckpointParts {
        model: &model,
        ema: None,
        optimizer: &Sgd::new(StandardGroups::from_module(&model).into_groups(0.01, 0.9, 0.0)).unwrap(),
        schedule: &LrSchedule::new(DecayKind::Linear, 2, 10, 0.01, 0.0, 0.0, 0.8).unwrap(),
        rng: &RngState::default(),
        epoch: 1,
        best: BestState::default(),
        train_config: &serde_json::json!({}),
    };
    if checksum {
        save_checkpoint(path, &meta, &parts).unwrap();
    } else {
        let (map, tensors) = checkpoint_contents(&meta, &parts).unwrap();
        safetensors::write_file(path, Some(&map), &tensors).unwrap();
    }
}

/// Flips a bit in the middle of the file.
fn damage(path: &Path) {
    let mut bytes = std::fs::read(path).unwrap();
    let middle = bytes.len() / 2;
    bytes[middle] ^= 1;
    std::fs::write(path, bytes).unwrap();
}

#[test]
fn a_damaged_checkpoint_is_not_exported() {
    let dir = TestDir::new("ffi-export-damaged");
    let (src, dst) = (dir.join("last.folo"), dir.join("out.file"));
    write_checkpoint(&src, true);
    damage(&src);
    for format in ["folo", "folo-f16", "weights", "onnx"] {
        assert_eq!(export(&src, format, &dst, None, None), FoloStatus::InvalidWeights.code(), "{format}");
        let message = last_err().0.unwrap();
        assert!(message.contains("/last.folo does not match its checksum"), "{message}");
        assert!(!dst.exists(), "{format}");
    }
    // The same bit again, so the file is whole.
    damage(&src);
    assert_eq!(export(&src, "folo", &dst, None, None), FoloStatus::Ok.code());

    let old = dir.join("old.folo");
    write_checkpoint(&old, false);
    damage(&old);
    assert_eq!(export(&old, "folo", &dst, None, None), FoloStatus::Ok.code());
}
