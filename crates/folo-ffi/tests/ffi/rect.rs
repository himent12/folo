//! `"rect": true`, compared with the engine's own models: wide and tall images without the padding of the square.

use std::ffi::CStr;
use std::slice;

use folo_data::Image;
use folo_data::dataset::pose::KeypointLayout;
use folo_ffi::{FoloImageView, FoloMaskFormat, FoloPixelFormat};
use folo_test_support::TestDir;
use folo_vision::depth;
use folo_vision::model::HeadMode;
use folo_vision::nms::NmsConfig;
use folo_vision::obb::{FoloObbModel, ObbNmsConfig};
use folo_vision::pose::FoloPoseModel;
use folo_vision::predict::InputSize;
use folo_vision::segment::{FoloSegmentModel, SegPredictConfig};
use folo_vision::semseg::FoloSemSegModel;

use crate::classify_obb::{Reference, assert_obbs, detect, open_obb, save_obb};
use crate::semseg_depth::{
    assert_classes, assert_depths, measure, open_depth, open_semseg, save_depth, save_semseg, segment,
};
use crate::tasks::{
    CPU, IMGSZ, assert_poses, assert_segments, open_pose, open_segment, pose_pixels, save_pose, save_segment,
    segment_pixels,
};
use crate::{assert_fields, caller_frame, cstr, synthetic_rgb_image};

/// The sizes of a wide and a tall image, and their trimmed inputs.
const SIZES: [([u32; 2], [u32; 2]); 2] = [([200, 70], [64, 32]), ([31, 77], [32, 64])];

/// Calls `compare` for both inputs of each image. It compares a result with the engine's and gives the JSON.
fn check(options: &str, compare: impl Fn(&Image, &FoloImageView, &CStr, InputSize) -> serde_json::Value) {
    for ([w, h], trimmed) in SIZES {
        assert_eq!(InputSize::rect(IMGSZ).letterbox(w, h).out, trimmed);
        let img = synthetic_rgb_image(w, h);
        let (_pixels, view) = caller_frame(&img, FoloPixelFormat::Bgr24, 5);
        let found = [false, true].map(|rect| {
            let opts = cstr(&format!(r#"{{{options}"rect":{rect}}}"#));
            let json = compare(&img, &view, &opts, InputSize { imgsz: IMGSZ, rect });
            assert_fields!(json["effective"]; "imgsz" => IMGSZ, "rect" => rect);
            ["boxes", "classes", "depth"].map(|key| json[key].clone())
        });
        assert_ne!(found[0], found[1], "{w}x{h}: both inputs give the same, so nothing was compared");
    }
}

#[test]
fn every_task_trims_the_padding_when_asked() {
    let dir = TestDir::new("ffi-rect");
    let path = dir.join("model.folo");
    let nms = NmsConfig { conf: 0.001, max_det: 9, ..Default::default() };

    save_segment(&path, false);
    let (mut rust, model) = (FoloSegmentModel::open(&path).unwrap(), open_segment(&path));
    rust.fuse().unwrap();
    let cfg = SegPredictConfig { nms: nms.clone(), ..Default::default() };
    check(r#""conf":0.001,"max_det":9,"#, |img, view, opts, size| {
        let want = rust.predict(slice::from_ref(img), size, &cfg).unwrap().remove(0);
        assert_segments(segment_pixels(&model, view, opts).get(), &want, FoloMaskFormat::Bits)
    });

    save_pose(&path, true, KeypointLayout::new([5, 3], None).unwrap());
    let (mut rust, model) = (FoloPoseModel::open(&path).unwrap(), open_pose(&path));
    rust.fuse().unwrap();
    check(r#""conf":0.001,"max_det":9,"#, |img, view, opts, size| {
        let want = rust.predict(slice::from_ref(img), size, &nms).unwrap().remove(0);
        assert_poses(pose_pixels(&model, view, opts).get(), &want, 5)
    });

    save_obb(&path, false, HeadMode::O2m);
    let (mut rust, model) = (FoloObbModel::open(&path).unwrap(), open_obb(&path, CPU));
    rust.fuse().unwrap();
    let nms = ObbNmsConfig { conf: 0.001, max_det: 9, ..Default::default() };
    check(r#""conf":0.001,"max_det":9,"#, |img, view, opts, size| {
        let want = Reference::new(&rust, img, size).detect(&nms);
        assert!(!want.is_empty());
        assert_obbs(detect(&model, view, opts).get(), &want)
    });

    save_semseg(&path, false);
    let (mut rust, model) = (FoloSemSegModel::open(&path).unwrap(), open_semseg(&path, CPU));
    rust.fuse().unwrap();
    check("", |img, view, opts, size| {
        let want = rust.predict(slice::from_ref(img), size).unwrap().remove(0);
        assert_classes(segment(&model, view, opts).get(), &want)
    });

    save_depth(&path, true);
    let (mut rust, model) = (depth::FoloDepthModel::open(&path).unwrap(), open_depth(&path, CPU));
    rust.fuse().unwrap();
    check("", |img, view, opts, size| {
        let want = rust.predict(slice::from_ref(img), size).unwrap().remove(0);
        assert_depths(measure(&model, view, opts).get(), &want)
    });
}
