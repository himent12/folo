//! Integration tests for `folo-ffi` (C ABI soundness, parity, tracking, export, and real models).

mod predict;
mod real_models;
mod soundness;
mod tracker_export;

use std::ffi::{CStr, CString, c_char};
use std::path::Path;

use folo_core::rng::Rng;
use folo_data::Image;
use folo_ffi::{folo_last_error, folo_last_error_code, folo_string_free};
use folo_nn::Module;
use folo_vision::model::v2::{FoloV2Config, FoloV2Model};
use folo_vision::model::{FoloModel, HeadMode, ModelConfig};

pub(crate) fn cstr(s: &str) -> CString {
    CString::new(s).expect("test string has no interior NUL")
}

pub(crate) fn path_cstr(p: &Path) -> CString {
    cstr(p.to_str().expect("test path is valid UTF-8"))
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
