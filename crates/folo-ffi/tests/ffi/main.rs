//! Integration tests for `folo-ffi` (C ABI soundness, parity, tracking, export, and real models).

mod predict;
mod real_models;
mod soundness;
mod tracker_export;

use std::ffi::{CStr, CString, c_char};
use std::path::Path;
use std::ptr;

use folo_core::rng::Rng;
use folo_data::Image;
use folo_ffi::{
    FoloDetector, FoloImageView, FoloPrediction, FoloStatus, folo_detector_info_json, folo_detector_load,
    folo_detector_predict_file, folo_detector_predict_rgb, folo_export, folo_last_error,
    folo_last_error_code, folo_string_free,
};
use folo_nn::Module;
use folo_vision::model::v2::{FoloV2Config, FoloV2Model};
use folo_vision::model::{FoloModel, HeadMode, ModelConfig};

pub(crate) fn cstr(s: &str) -> CString {
    CString::new(s).expect("test string has no interior NUL")
}

pub(crate) fn path_cstr(p: &Path) -> CString {
    cstr(p.to_str().expect("test path is valid UTF-8"))
}

// Only for successful calls. Soundness tests exercise raw output slots and failure codes directly.
#[track_caller]
fn output<T>(call: impl FnOnce(&mut *mut T) -> i32) -> *mut T {
    let mut out = ptr::null_mut();
    let status = call(&mut out);
    assert_eq!(status, FoloStatus::Ok.code(), "{:?}", last_err());
    assert!(!out.is_null());
    out
}

fn load(path: &Path, opts: &CStr) -> *mut FoloDetector {
    output(|out| unsafe { folo_detector_load(path_cstr(path).as_ptr(), opts.as_ptr(), out) })
}

fn info_json(det: *const FoloDetector) -> serde_json::Value {
    take_json(output(|out| unsafe { folo_detector_info_json(det, out) }))
}

#[track_caller]
fn predict_file(det: *const FoloDetector, path: &CStr, opts: &CStr) -> *mut FoloPrediction {
    output(|out| unsafe { folo_detector_predict_file(det, path.as_ptr(), opts.as_ptr(), out) })
}

#[track_caller]
fn predict_rgb(det: *const FoloDetector, img: &Image, opts: Option<&CStr>) -> *mut FoloPrediction {
    let opts = opts.map_or(ptr::null(), CStr::as_ptr);
    output(|out| unsafe {
        folo_detector_predict_rgb(det, img.data.as_ptr(), img.data.len(), img.width, img.height, opts, out)
    })
}

fn rgb_view(img: &Image) -> FoloImageView {
    FoloImageView {
        data: img.data.as_ptr(),
        data_len: img.data.len(),
        width: img.width,
        height: img.height,
        channels: 3,
        stride_bytes: 0,
    }
}

fn export(src: &Path, format: &str, dst: &Path, opts: Option<&CStr>, out: Option<&mut *mut c_char>) -> i32 {
    // All strings live through the call. Exercise both the optional summary and NULL output paths.
    unsafe {
        folo_export(
            path_cstr(src).as_ptr(),
            cstr(format).as_ptr(),
            path_cstr(dst).as_ptr(),
            opts.map_or(ptr::null(), CStr::as_ptr),
            out.map_or(ptr::null_mut(), ptr::from_mut),
        )
    }
}

fn assert_pred_matches_rust(p: &FoloPrediction, rust_pred: &folo_vision::Prediction) -> serde_json::Value {
    assert_eq!((p.width, p.height), (rust_pred.width, rust_pred.height));
    assert_eq!(p.num_detections, rust_pred.detections.len());
    let slice = if p.num_detections == 0 {
        &[]
    } else {
        assert!(!p.detections.is_null());
        // SAFETY: The prediction owns this many detections until the matching free.
        unsafe { std::slice::from_raw_parts(p.detections, p.num_detections) }
    };
    for (got, want) in slice.iter().zip(&rust_pred.detections) {
        assert_eq!(got.class_id, want.class);
        assert_eq!(got.score.to_bits(), want.score.to_bits());
        assert_eq!(got.x1.to_bits(), want.bbox.x1.to_bits());
        assert_eq!(got.y1.to_bits(), want.bbox.y1.to_bits());
        assert_eq!(got.x2.to_bits(), want.bbox.x2.to_bits());
        assert_eq!(got.y2.to_bits(), want.bbox.y2.to_bits());
    }
    let json = borrow_json(p.json);
    assert_eq!(json["boxes"].as_array().unwrap().len(), rust_pred.detections.len());
    assert!(json["effective"].is_object());
    assert!(json["timing"]["total_ms"].as_f64().unwrap() >= 0.0);
    json
}

pub(crate) fn last_err() -> (Option<String>, Option<String>) {
    let msg_ptr = folo_last_error();
    let code_ptr = folo_last_error_code();
    let msg = if msg_ptr.is_null() {
        None
    } else {
        Some(unsafe { CStr::from_ptr(msg_ptr) }.to_str().unwrap().to_string())
    };
    let code = if code_ptr.is_null() {
        None
    } else {
        Some(unsafe { CStr::from_ptr(code_ptr) }.to_str().unwrap().to_string())
    };
    (msg, code)
}

pub(crate) fn take_json(ptr: *mut c_char) -> serde_json::Value {
    assert!(!ptr.is_null(), "expected non-null JSON pointer");
    let s = unsafe { CStr::from_ptr(ptr) }.to_str().unwrap().to_string();
    unsafe { folo_string_free(ptr) };
    serde_json::from_str(&s).expect("FFI returned valid JSON")
}

pub(crate) fn borrow_json(ptr: *const c_char) -> serde_json::Value {
    assert!(!ptr.is_null(), "expected non-null embedded JSON pointer");
    let s = unsafe { CStr::from_ptr(ptr) }.to_str().unwrap();
    serde_json::from_str(s).expect("embedded FFI JSON is valid")
}

pub(crate) fn save_tiny_v1(path: &Path, classes: Vec<String>, imgsz: u32, coco_fit: bool) {
    let nc = classes.len();
    let mut rng = Rng::seed(17);
    let mut model = FoloModel::with_rng(ModelConfig::new("n", nc).unwrap(), &mut rng).unwrap();
    model.set_classes(classes).unwrap();
    model.set_imgsz(imgsz);
    model.set_coco_fit(coco_fit);
    model.eval();
    model.save(path).unwrap();
}

pub(crate) fn save_tiny_v2(path: &Path, classes: Vec<String>, imgsz: u32, coco_fit: bool) {
    let nc = classes.len();
    let mut rng = Rng::seed(23);
    let mut model = FoloV2Model::with_rng(FoloV2Config::new("n", nc).unwrap(), &mut rng).unwrap();
    model.set_classes(classes).unwrap();
    model.set_imgsz(imgsz);
    model.set_coco_fit(coco_fit);
    model.eval();
    model.save(path).unwrap();
}

pub(crate) fn save_tiny_v2_o2o_iou(path: &Path, classes: Vec<String>, imgsz: u32) {
    let nc = classes.len();
    let mut rng = Rng::seed(29);
    let mut cfg = FoloV2Config::new("n", nc).unwrap();
    cfg.head = HeadMode::O2o;
    cfg.iou_head = true;
    let mut model = FoloV2Model::with_rng(cfg, &mut rng).unwrap();
    model.set_classes(classes).unwrap();
    model.set_imgsz(imgsz);
    model.eval();
    model.save(path).unwrap();
}

pub(crate) fn synthetic_rgb_image(w: u32, h: u32) -> Image {
    folo_vision::preset::synthetic_probe_image(w, h)
}
