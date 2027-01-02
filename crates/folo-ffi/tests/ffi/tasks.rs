//! Segmentation, pose and `folo_model_inspect_task`, compared with the engine's own models.

use std::ffi::{CStr, c_char};
#[cfg(unix)]
use std::io::Write as _;
use std::path::Path;
use std::{ptr, slice};

use folo_core::{Tensor, no_grad, rng::Rng};
use folo_data::dataset::pose::KeypointLayout;
use folo_data::dataset::seg::BitMask;
use folo_data::{Image, ImageFormat, write_image};
use folo_ffi::{
    FoloDetection, FoloImageView, FoloMaskFormat, FoloPixelFormat, FoloPoseModel, FoloPoseResult,
    FoloSegmentModel, FoloSegmentResult, FoloStatus, FoloTracker, folo_classify_free, folo_classify_load,
    folo_depth_free, folo_depth_load, folo_detector_free, folo_detector_load, folo_model_inspect_task,
    folo_obb_free, folo_obb_load, folo_pose_free, folo_pose_info_json, folo_pose_load,
    folo_pose_predict_file, folo_pose_predict_image, folo_pose_result_free, folo_segment_free,
    folo_segment_info_json, folo_segment_load, folo_segment_predict_file, folo_segment_predict_image,
    folo_segment_result_free, folo_semseg_free, folo_semseg_load, folo_string_free, folo_tracker_reset,
};
use folo_nn::Module;
use folo_nn::io::{CustomMetadata, FileKind, FileMetadata, TaskKind, save_weights_any};
use folo_test_support::TestDir;
use folo_vision::model::HeadMode;
use folo_vision::nms::NmsConfig;
use folo_vision::pose::{self, PoseDetection, TaskModel};
use folo_vision::segment::{self, SegDetection, SegPredictConfig};
use folo_vision::{Detection, ModelConfig};

use crate::classify_obb::{save_classify, save_obb, warm_up_on_images};
use crate::semseg_depth::{save_depth, save_semseg};
use crate::{
    OwnedPtr, WARM_UP_MOMENTUM, assert_fields, borrow_json, caller_frame, cstr, ffi_helpers, frame_kinds,
    last_err, output, path_cstr, save_tiny_v1, synthetic_rgb_image, take_json,
};

pub(crate) const CPU: &CStr = cr#"{"device":"cpu"}"#;
pub(crate) const IMGSZ: u32 = 64;

pub(crate) fn config(is_v2: bool) -> ModelConfig {
    let cfg = if is_v2 { ModelConfig::new_v2("n", 2) } else { ModelConfig::new("n", 2) };
    ModelConfig { bn_momentum: WARM_UP_MOMENTUM, ..cfg.unwrap() }
}

/// Names the classes, sets the input size and switches to evaluation mode.
fn finish(model: &mut impl TaskModel) {
    model.detector_mut().set_classes(vec!["cat".into(), "dog \"x\"".into()]).unwrap();
    model.detector_mut().set_imgsz(IMGSZ);
    model.eval();
}

pub(crate) fn save_segment(path: &Path, is_v2: bool) {
    let mut model = segment::FoloSegmentModel::new(&config(is_v2), &mut Rng::seed(41)).unwrap();
    warm_up_on_images(|x| model.forward(x));
    finish(&mut model);
    model.save(path).unwrap();
}

pub(crate) fn save_pose(path: &Path, is_v2: bool, layout: KeypointLayout) {
    let mut model = pose::FoloPoseModel::new(&config(is_v2), layout, &mut Rng::seed(43)).unwrap();
    warm_up_on_images(|x| model.forward(x));
    finish(&mut model);
    model.save(path).unwrap();
}

/// Replaces every value of each named parameter in `model`.
pub(crate) fn damage_params(model: &impl Module, updates: &[(&str, f32)]) {
    let params = model.named_parameters();
    let _guard = no_grad();
    for &(name, value) in updates {
        let (_, param) = params.iter().find(|(n, _)| n == name).unwrap();
        let values = vec![value; param.dims().iter().product()];
        param.copy_from(&Tensor::from_vec(values, param.dims()).unwrap()).unwrap();
    }
}

/// Asserts that a non-finite network output returned `FoloStatus::Internal` with `needle` in the error message.
#[track_caller]
pub(crate) fn assert_nonfinite_err(status: i32, is_null: bool, needle: &str) {
    assert_eq!((status, is_null), (FoloStatus::Internal.code(), true));
    let (message, code) = last_err();
    assert!(message.unwrap().contains(needle), "{:?}", last_err());
    assert_eq!(code.as_deref(), Some("internal"));
}

ffi_helpers! {
    pub(crate) owned open_segment(path: &Path) -> FoloSegmentModel, folo_segment_free =>
        |out| folo_segment_load(path_cstr(path).as_ptr(), CPU.as_ptr(), out);
    pub(crate) owned open_pose(path: &Path) -> FoloPoseModel, folo_pose_free =>
        |out| folo_pose_load(path_cstr(path).as_ptr(), CPU.as_ptr(), out);
    pub(crate) owned segment_pixels(model: &OwnedPtr<FoloSegmentModel>, view: &FoloImageView, opts: &CStr) -> FoloSegmentResult, folo_segment_result_free =>
        |out| folo_segment_predict_image(model.as_ptr(), view, opts.as_ptr(), out);
    owned segment_file(model: &OwnedPtr<FoloSegmentModel>, path: &Path, opts: &CStr) -> FoloSegmentResult, folo_segment_result_free =>
        |out| folo_segment_predict_file(model.as_ptr(), path_cstr(path).as_ptr(), opts.as_ptr(), out);
    pub(crate) owned pose_pixels(model: &OwnedPtr<FoloPoseModel>, view: &FoloImageView, opts: &CStr) -> FoloPoseResult, folo_pose_result_free =>
        |out| folo_pose_predict_image(model.as_ptr(), view, opts.as_ptr(), out);
    owned pose_file(model: &OwnedPtr<FoloPoseModel>, path: &Path, opts: &CStr) -> FoloPoseResult, folo_pose_result_free =>
        |out| folo_pose_predict_file(model.as_ptr(), path_cstr(path).as_ptr(), opts.as_ptr(), out);
}

macro_rules! check_task_pair_errors {
    (
        models: ($a:expr, $b:expr), paths: [$($int8_load:ident($int8_path:expr)),+ $(,)?],
        a: ($a_img:ident, $a_file:ident, $a_info:ident, $a_free:ident, $a_res_free:ident),
        b: ($b_img:ident, $b_file:ident, $b_info:ident, $b_free:ident, $b_res_free:ident),
        bad_opts: [$($bad_opt:expr),+ $(,)?],
        before_free: $before_free:block
    ) => {{
        let img = synthetic_rgb_image(20, 10);
        let (_pixels, good) = caller_frame(&img, FoloPixelFormat::Bgr24, 0);
        let call = |view: *const FoloImageView, opts: &CStr, want: FoloStatus| {
            let (mut oa, mut ob) = (ptr::dangling_mut(), ptr::dangling_mut());
            let status = [
                unsafe { $a_img($a.as_ptr(), view, opts.as_ptr(), &mut oa) },
                unsafe { $b_img($b.as_ptr(), view, opts.as_ptr(), &mut ob) },
            ];
            assert_eq!(status, [want.code(); 2], "{opts:?}: {:?}", last_err());
            assert!(oa.is_null() && ob.is_null());
        };
        call(ptr::null(), c"", FoloStatus::NullPointer);
        for view in [
            FoloImageView { data: ptr::null(), ..good },
            FoloImageView { width: 0, ..good },
            FoloImageView { height: 0, ..good },
            FoloImageView { channels: 1, ..good },
            FoloImageView { channels: 2, ..good },
            FoloImageView { data_len: good.data_len - 1, ..good },
            FoloImageView { stride_bytes: 59, ..good },
            FoloImageView { channels: FoloPixelFormat::Bgra32.code(), ..good },
        ] {
            let want = if view.data.is_null() { FoloStatus::NullPointer } else { FoloStatus::InvalidImage };
            call(&view, c"", want);
        }
        for opts in [$($bad_opt),+] {
            call(&good, opts, FoloStatus::InvalidConfig);
        }
        $before_free
        let (mut oa, null) = (ptr::null_mut(), FoloStatus::NullPointer.code());
        assert_eq!(unsafe { $a_file($a.as_ptr(), ptr::null(), ptr::null(), &mut oa) }, null);
        assert_eq!(unsafe { $b_img($b.as_ptr(), &good, ptr::null(), ptr::null_mut()) }, null);
        let int8 = cr#"{"precision":"int8"}"#;
        $(
            let p = path_cstr($int8_path);
            let mut m = ptr::dangling_mut();
            let status = unsafe { $int8_load(p.as_ptr(), int8.as_ptr(), &mut m) };
            assert_eq!((status, m.is_null()), (FoloStatus::NotSupported.code(), true));
        )+
        let mut json: *mut c_char = ptr::null_mut();
        let invalid = FoloStatus::InvalidHandle.code();
        let (a_raw, b_raw) = ($a.as_mut_ptr(), $b.as_mut_ptr());
        assert_eq!(unsafe { $a_info(b_raw.cast(), &mut json) }, invalid);
        assert_eq!(unsafe { $b_info(a_raw.cast(), &mut json) }, invalid);
        unsafe {
            $a_free(a_raw);
            $a_free(a_raw);
            $b_free(b_raw);
            $a_free(ptr::null_mut());
            $b_free(ptr::null_mut());
            $a_res_free(ptr::null_mut());
            $b_res_free(ptr::null_mut());
        }
        call(&good, c"", FoloStatus::InvalidHandle);
    }};
}
pub(crate) use check_task_pair_errors;

/// The array of a result, which is NULL when it is empty.
///
/// # Safety
/// `ptr` must be NULL or point to `len` values that live through `'a`.
#[track_caller]
pub(crate) unsafe fn array<'a, T>(ptr: *const T, len: usize) -> &'a [T] {
    assert_eq!(ptr.is_null(), len == 0);
    if len == 0 { &[] } else { unsafe { slice::from_raw_parts(ptr, len) } }
}

/// Part of a result's JSON. It holds the shortest text of each `f32`, so floats are compared as `f32`, not as
/// the `f64` values of `serde_json::json!`.
#[track_caller]
pub(crate) fn read<T: serde::de::DeserializeOwned>(json: &serde_json::Value) -> T {
    serde_json::from_value(json.clone()).unwrap()
}

fn assert_boxes<'a>(
    got: &[FoloDetection],
    json: &serde_json::Value,
    want: impl Iterator<Item = &'a Detection>,
) {
    let want: Vec<_> = want.map(FoloDetection::from).collect();
    assert_eq!(got, want);
    assert!(!want.is_empty(), "nothing found, so nothing compared");
    let boxes = json["boxes"].as_array().unwrap();
    assert_eq!(boxes.len(), want.len());
    for (b, d) in boxes.iter().zip(&want) {
        assert_fields!(b; "class" => d.class_id, "name" => ["cat", "dog \"x\""][d.class_id as usize]);
        let values = ["score", "x1", "y1", "x2", "y2"].map(|k| read::<f32>(&b[k]));
        assert_eq!(values, [d.score, d.x1, d.y1, d.x2, d.y2]);
    }
}

#[track_caller]
pub(crate) fn assert_segments(
    result: &FoloSegmentResult,
    want: &[SegDetection],
    format: FoloMaskFormat,
) -> serde_json::Value {
    let json = borrow_json(result.json);
    let n = result.num_detections;
    // SAFETY: The result owns these arrays until it is freed.
    let (dets, masks) = unsafe { (array(result.detections, n), array(result.masks, n)) };
    assert_boxes(dets, &json, want.iter().map(|d| &d.detection));
    assert_eq!(result.mask_format, format.code());
    let mut bytes = 0;
    for ((m, want), b) in masks.iter().zip(want).zip(json["boxes"].as_array().unwrap()) {
        assert_fields!(b["mask"]; "x" => m.x, "y" => m.y, "width" => m.width, "height" => m.height, "area" => m.area);
        assert_eq!(m.area, want.mask.count());
        let [x0, y0, x1, y1] = want.mask.bounds().unwrap_or_default();
        assert_eq!([m.x, m.y, m.width, m.height].map(|v| v as usize), [x0, y0, x1 - x0, y1 - y0]);
        // SAFETY: As documented for `FoloMask::data`.
        let data = unsafe { array(m.data, m.height as usize * m.stride_bytes) };
        if !data.is_empty() {
            assert_eq!(m.data.addr(), result.mask_data.addr() + bytes);
        }
        bytes += data.len();
        // The whole mask again, from the window.
        let mut mask = BitMask::new(want.mask.width(), want.mask.height());
        for (y, row) in data.chunks_exact(m.stride_bytes.max(1)).enumerate() {
            for x in 0..m.width as usize {
                let set = match format {
                    FoloMaskFormat::Bits => row[x / 8] >> (7 - x % 8) & 1 == 1,
                    FoloMaskFormat::Bytes => row[x] == 255,
                };
                if set {
                    mask.fill_span(y0 + y, x0 + x, x0 + x + 1);
                }
            }
        }
        assert_eq!(mask, want.mask);
    }
    assert_eq!(bytes, result.mask_data_len);
    json
}

/// `img` with red and blue exchanged. It has to give other results, or the comparisons would not notice a format that
/// is read in the wrong order.
pub(crate) fn swapped(img: &Image) -> Image {
    let mut img = img.clone();
    img.data.as_chunks_mut::<3>().0.iter_mut().for_each(|px| px.swap(0, 2));
    img
}

/// Large and small images, an enlargement, and sizes that need a prefilter.
pub(crate) fn images() -> Vec<Image> {
    [(200, 130), (64, 64), (401, 303), (20, 50)].map(|(w, h)| synthetic_rgb_image(w, h)).to_vec()
}

#[test]
fn segments_match_the_engine_in_every_pixel_and_mask_format() {
    let dir = TestDir::new("ffi-segment");
    for is_v2 in [false, true] {
        let weights = dir.join(format!("seg-{is_v2}.folo"));
        save_segment(&weights, is_v2);
        let mut rust = segment::FoloSegmentModel::open(&weights).unwrap();
        rust.fuse().unwrap();
        let model = open_segment(&weights);
        let info = take_json(output(|out| unsafe { folo_segment_info_json(model.as_ptr(), out) }));
        assert_fields!(info; "task" => "segment", "family" => "folo-segment", "device" => "cpu", "precision" => "f32", "imgsz" => IMGSZ, "num_classes" => 2, "num_protos" => 32);
        assert_eq!(info["arch"], rust.metadata().unwrap().arch);

        let nms = NmsConfig { conf: 0.001, iou: 0.6, max_det: 9, ..Default::default() };
        let cfg = SegPredictConfig { nms, mask_threshold: 0.45, polygons: true, probs: false };
        let common = r#""conf":0.001,"iou":0.6,"max_det":9,"mask_threshold":0.45"#;
        let bits = cstr(&format!(r#"{{{common},"polygons":true}}"#));
        let bytes = cstr(&format!(r#"{{{common},"mask_format":"bytes","detailed_timing":true}}"#));
        let (mut masks, mut swapped_masks) = (Vec::new(), Vec::new());
        for (i, img) in images().into_iter().enumerate() {
            let want = rust.predict(slice::from_ref(&img), IMGSZ, &cfg).unwrap().remove(0);
            masks.extend(want.iter().map(|d| d.mask.clone()));
            let other = rust.predict(&[swapped(&img)], IMGSZ, &cfg).unwrap().remove(0);
            swapped_masks.extend(other.into_iter().map(|d| d.mask));
            for (format, pad) in frame_kinds(i) {
                let (_pixels, view) = caller_frame(&img, format, pad);
                let result = segment_pixels(&model, &view, &bits);
                assert_eq!((result.get().width, result.get().height), (img.width, img.height));
                let json = assert_segments(result.get(), &want, FoloMaskFormat::Bits);
                assert_fields!(json["image"]; "width" => img.width, "height" => img.height);
                assert_fields!(json["effective"]; "imgsz" => IMGSZ, "max_det" => 9, "nms_kind" => "standard");
                assert_eq!(read::<f32>(&json["effective"]["mask_threshold"]), 0.45);
                for (b, d) in json["boxes"].as_array().unwrap().iter().zip(&want) {
                    assert_eq!(read::<Option<Vec<Vec<[f32; 2]>>>>(&b["polygons"]), d.polygons);
                }
                let result = segment_pixels(&model, &view, &bytes);
                let json = assert_segments(result.get(), &want, FoloMaskFormat::Bytes);
                assert!(json["boxes"][0].get("polygons").is_none());
                let t = result.get().timing;
                assert!(t.inference_ms > 0.0 && t.total_ms >= t.inference_ms);
            }
        }
        assert!(masks.iter().any(|m| m.count() > 0));
        assert_ne!(masks, swapped_masks);

        // A file, and nothing found.
        let (img, file) = (&images()[0], dir.join("a.png"));
        write_image(img, &file, ImageFormat::Png).unwrap();
        let want = rust.predict(slice::from_ref(img), IMGSZ, &cfg).unwrap().remove(0);
        assert_segments(segment_file(&model, &file, &bits).get(), &want, FoloMaskFormat::Bits);
        let (_pixels, view) = caller_frame(img, FoloPixelFormat::Bgr24, 0);
        let empty = segment_pixels(&model, &view, cr#"{"conf":1.0}"#);
        let e = empty.get();
        assert!(
            e.num_detections == 0 && e.detections.is_null() && e.masks.is_null() && e.mask_data.is_null()
        );
        assert_eq!(borrow_json(e.json)["boxes"], serde_json::json!([]));
    }
}

#[track_caller]
pub(crate) fn assert_poses(
    result: &FoloPoseResult,
    want: &[PoseDetection],
    kpt_count: usize,
) -> serde_json::Value {
    let json = borrow_json(result.json);
    let (n, k, stride) = (result.num_detections, result.kpt_count as usize, result.kpt_stride as usize);
    // SAFETY: The result owns these arrays until it is freed.
    let (dets, keypoints) = unsafe { (array(result.detections, n), array(result.keypoints, n * k * stride)) };
    assert_boxes(dets, &json, want.iter().map(|d| &d.detection));
    assert_eq!((k, stride), (kpt_count, 3));
    assert_eq!(json["kpt_count"], kpt_count);
    let flat = |d: &PoseDetection| d.keypoints.iter().flat_map(|k| [k.x, k.y, k.score]).collect::<Vec<_>>();
    assert_eq!(keypoints, want.iter().flat_map(flat).collect::<Vec<_>>());
    for (b, own) in json["boxes"].as_array().unwrap().iter().zip(keypoints.chunks(k * stride)) {
        assert_eq!(read::<Vec<[f32; 3]>>(&b["keypoints"]).as_flattened(), own);
    }
    json
}

#[test]
fn poses_match_the_engine_in_every_pixel_format() {
    let dir = TestDir::new("ffi-pose");
    // COCO's keypoints with visibility, and a layout without it.
    let layouts = [KeypointLayout::coco(), KeypointLayout::new([5, 2], None).unwrap()];
    for (is_v2, layout) in [false, true].into_iter().zip(layouts) {
        let weights = dir.join(format!("pose-{is_v2}.folo"));
        let [k, d] = layout.kpt_shape;
        save_pose(&weights, is_v2, layout.clone());
        let mut rust = pose::FoloPoseModel::open(&weights).unwrap();
        rust.fuse().unwrap();
        let model = open_pose(&weights);
        let info = take_json(output(|out| unsafe { folo_pose_info_json(model.as_ptr(), out) }));
        assert_fields!(info; "task" => "pose", "device" => "cpu", "kpt_shape" => [k, d], "flip_idx" => layout.flip_idx, "classes" => ["cat", "dog \"x\""]);

        let nms = NmsConfig { conf: 0.01, iou: 0.6, max_det: 9, multi_label: true, ..Default::default() };
        let opts = cr#"{"conf":0.01,"iou":0.6,"max_det":9,"multi_label":true}"#;
        for (i, img) in images().into_iter().enumerate() {
            let want = rust.predict(slice::from_ref(&img), IMGSZ, &nms).unwrap().remove(0);
            assert_ne!(rust.predict(&[swapped(&img)], IMGSZ, &nms).unwrap()[0], want);
            for (format, pad) in frame_kinds(i) {
                let (_pixels, view) = caller_frame(&img, format, pad);
                let json = assert_poses(pose_pixels(&model, &view, opts).get(), &want, k);
                assert_eq!(json["effective"]["multi_label"], true);
                assert!(json["effective"].get("mask_threshold").is_none());
            }
        }

        // A file at another input size, and nothing found.
        let (img, file) = (&images()[0], dir.join("a.png"));
        write_image(img, &file, ImageFormat::Png).unwrap();
        let want = rust.predict(slice::from_ref(img), 96, &nms).unwrap().remove(0);
        let opts = cr#"{"conf":0.01,"iou":0.6,"max_det":9,"multi_label":true,"imgsz":96}"#;
        assert_poses(pose_file(&model, &file, opts).get(), &want, k);
        let (_pixels, view) = caller_frame(img, FoloPixelFormat::Bgra32, 0);
        let empty = pose_pixels(&model, &view, cr#"{"conf":1.0}"#);
        let e = empty.get();
        assert!(e.num_detections == 0 && e.detections.is_null() && e.keypoints.is_null());
        assert_eq!(e.kpt_count as usize, k);
    }
}

pub(crate) fn inspect(path: &Path) -> String {
    let path = path_cstr(path);
    let task = output(|out| unsafe { folo_model_inspect_task(path.as_ptr(), out) });
    // SAFETY: The call succeeded, so `task` is one string, freed once.
    let text = unsafe { CStr::from_ptr(task) }.to_str().unwrap().to_string();
    unsafe { folo_string_free(task) };
    text
}

/// What each loader says about a file: detectors, segmentation, pose, classification, oriented boxes, semantic
/// segmentation, depth.
fn load_status(path: &Path) -> [i32; 7] {
    let path = path_cstr(path);
    macro_rules! status {
        ($($load:ident, $free:ident;)*) => {[$({
            let mut model = ptr::dangling_mut();
            // SAFETY: The strings and the slot live through the call. A failure stores NULL, which is safe to free.
            unsafe {
                let status = $load(path.as_ptr(), CPU.as_ptr(), &mut model);
                assert_eq!(status == 0, !model.is_null());
                $free(model);
                status
            }
        }),*]};
    }
    status! {
        folo_detector_load, folo_detector_free;
        folo_segment_load, folo_segment_free;
        folo_pose_load, folo_pose_free;
        folo_classify_load, folo_classify_free;
        folo_obb_load, folo_obb_free;
        folo_semseg_load, folo_semseg_free;
        folo_depth_load, folo_depth_free;
    }
}

/// Metadata of a file for a task that has no loader here.
fn other_task(task: &str) -> FileMetadata {
    let config = serde_json::json!({ "family": format!("folo-{task}"), "spec": 1 });
    let task = TaskKind::Other(task.into());
    FileMetadata::Custom(CustomMetadata::new(task, FileKind::Weights, "folo-n", config).unwrap())
}

#[test]
fn the_task_of_a_file_is_known_before_it_is_opened() {
    let dir = TestDir::new("ffi-inspect");
    let tasks = ["detect", "segment", "pose", "classify", "obb", "semseg", "depth", "caption"];
    let paths = tasks.map(|task| dir.join(task));
    save_tiny_v1(&paths[0], vec!["a".into()], IMGSZ, false);
    save_segment(&paths[1], false);
    save_pose(&paths[2], false, KeypointLayout::new([3, 3], None).unwrap());
    save_classify(&paths[3], false);
    save_obb(&paths[4], false, HeadMode::O2m);
    save_semseg(&paths[5], false);
    save_depth(&paths[6], false);
    let layer = folo_nn::Conv2d::new(folo_nn::Conv2dConfig::new(1, 1, 1), &mut Rng::seed(0));
    save_weights_any(&paths[7], &other_task(tasks[7]), &layer).unwrap();
    // Each kind of model refuses the files of the others.
    for (i, path) in paths.iter().enumerate() {
        assert_eq!(inspect(path), tasks[i]);
        let mut want = [FoloStatus::InvalidWeights.code(); 7];
        if let Some(fits) = want.get_mut(i) {
            *fits = 0;
        }
        assert_eq!(load_status(path), want, "{path:?}");
    }

    // Files that are not models.
    let text = dir.join("text");
    std::fs::write(&text, "not a model").unwrap();
    let mut out: *mut c_char = ptr::dangling_mut();
    for (path, want) in [
        (text.as_path(), FoloStatus::InvalidWeights),
        (&dir.join("missing"), FoloStatus::Io),
        (Path::new(""), FoloStatus::InvalidConfig),
    ] {
        let c = path_cstr(path);
        assert_eq!(unsafe { folo_model_inspect_task(c.as_ptr(), &mut out) }, want.code(), "{path:?}");
        assert!(out.is_null());
        assert_eq!(load_status(path), [want.code(); 7], "{path:?}");
    }
    assert_eq!(unsafe { folo_model_inspect_task(ptr::null(), &mut out) }, FoloStatus::NullPointer.code());
    assert_eq!(
        unsafe { folo_model_inspect_task(c"x".as_ptr(), ptr::null_mut()) },
        FoloStatus::NullPointer.code()
    );
}

/// A file with more weights than memory. They are a hole in the file, so it needs no space on a Unix disk.
#[cfg(unix)]
#[test]
fn the_task_of_a_file_is_read_without_its_weights() {
    let dir = TestDir::new("ffi-inspect-huge");
    let path = dir.join("huge.folo");
    let bytes = 1_u64 << 36;
    let mut header = serde_json::to_vec(&serde_json::json!({
        "__metadata__": other_task("caption").to_map(),
        "w": { "dtype": "F32", "shape": [bytes / 4], "data_offsets": [0, bytes] },
    }))
    .unwrap();
    header.resize(header.len().next_multiple_of(8), b' ');
    let mut file = std::fs::File::create(&path).unwrap();
    file.write_all(&(header.len() as u64).to_le_bytes()).unwrap();
    file.write_all(&header).unwrap();
    file.set_len(8 + header.len() as u64 + bytes).unwrap();
    assert_eq!(inspect(&path), "caption");
}

#[test]
fn task_models_check_handles_pointers_images_and_options() {
    let dir = TestDir::new("ffi-task-errors");
    let (seg_path, pose_path) = (dir.join("seg.folo"), dir.join("pose.folo"));
    save_segment(&seg_path, false);
    save_pose(&pose_path, false, KeypointLayout::new([3, 3], None).unwrap());
    let (seg, pose) = (open_segment(&seg_path), open_pose(&pose_path));
    let missing = path_cstr(&dir.join("missing.png"));
    assert_eq!(
        unsafe { folo_tracker_reset(seg.as_mut_ptr().cast::<FoloTracker>()) },
        FoloStatus::InvalidHandle.code()
    );
    check_task_pair_errors! {
        models: (seg, pose), paths: [folo_segment_load(&seg_path)],
        a: (folo_segment_predict_image, folo_segment_predict_file, folo_segment_info_json, folo_segment_free, folo_segment_result_free),
        b: (folo_pose_predict_image, folo_pose_predict_file, folo_pose_info_json, folo_pose_free, folo_pose_result_free),
        bad_opts: [c"{", cr#"{"conf":2}"#, cr#"{"preset":"fast"}"#, cr#"{"nms_kind":"soft_linear"}"#],
        before_free: {
            let (mut s, mut p) = (ptr::null_mut(), ptr::null_mut());
            for (opts, want) in [(cr#"{"max_det":0}"#, FoloStatus::InvalidConfig), (c"", FoloStatus::Io)] {
                let (path, opts) = (missing.as_ptr(), opts.as_ptr());
                assert_eq!(unsafe { folo_segment_predict_file(seg.as_ptr(), path, opts, &mut s) }, want.code());
                assert_eq!(unsafe { folo_pose_predict_file(pose.as_ptr(), path, opts, &mut p) }, want.code());
            }
        }
    }
}
