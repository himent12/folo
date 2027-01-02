//! Integration tests for `folo-ffi`: the header, soundness, parity with the engine, tracking, export, real models.

mod classify_obb;
mod header;
mod postprocess;
mod predict;
mod real_models;
mod rect;
mod semseg_depth;
mod soundness;
mod tasks;
mod tracker_export;
mod trackers;

use std::ffi::{CStr, CString, c_char};
use std::path::Path;
use std::ptr;

use folo_core::rng::Rng;
use folo_core::{Tensor, no_grad};
use folo_data::Image;
use folo_ffi::{
    FoloBatchPrediction, FoloDetection, FoloDetector, FoloImageView, FoloPixelFormat, FoloPrediction,
    FoloStatus, FoloTrackList, FoloTracker, folo_batch_prediction_free, folo_detector_free,
    folo_detector_info_json, folo_detector_load, folo_detector_predict_batch_files,
    folo_detector_predict_batch_rgb, folo_detector_predict_file, folo_detector_predict_image,
    folo_detector_predict_rgb, folo_detector_predict_rgba, folo_detector_profile_file,
    folo_detector_profile_rgb, folo_export, folo_last_error, folo_last_error_code, folo_prediction_free,
    folo_string_free, folo_track_list_free, folo_tracker_free, folo_tracker_new, folo_tracker_update,
};
use folo_nn::Module;
use folo_vision::model::v2::{FoloV2Config, FoloV2Model};
use folo_vision::model::{FoloModel, HeadMode, ModelConfig};
use folo_vision::preset::{InferencePreset, InferenceTask, PresetOverrides, resolve_inference};
use folo_vision::{Detector, Prediction, Predictor};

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

/// RAII wrapper for heap-allocated FFI pointers in tests (auto-frees on drop, even on assertion panic).
pub(crate) struct OwnedPtr<T> {
    ptr: *mut T,
    free: unsafe extern "C" fn(*mut T),
}

impl<T> OwnedPtr<T> {
    pub(crate) fn new(ptr: *mut T, free: unsafe extern "C" fn(*mut T)) -> Self {
        assert!(!ptr.is_null());
        Self { ptr, free }
    }
    pub(crate) fn as_ptr(&self) -> *const T {
        self.ptr
    }
    pub(crate) fn as_mut_ptr(&self) -> *mut T {
        self.ptr
    }
    pub(crate) fn get(&self) -> &T {
        unsafe { &*self.ptr }
    }
}

impl<T> Drop for OwnedPtr<T> {
    fn drop(&mut self) {
        unsafe { (self.free)(self.ptr) };
    }
}

macro_rules! ffi_helpers {
    ($($vis:vis owned $fn:ident($($p:ident: $pt:ty),*) -> $ret:ty, $free:ident => |$out:ident| $call:expr;)*) => {$(
        #[track_caller]
        $vis fn $fn($($p: $pt),*) -> OwnedPtr<$ret> {
            OwnedPtr::new(output(|$out| unsafe { $call }), $free)
        }
    )*};
}
pub(crate) use ffi_helpers;

ffi_helpers! {
    owned load(path: &Path, opts: &CStr) -> FoloDetector, folo_detector_free =>
        |out| folo_detector_load(path_cstr(path).as_ptr(), opts.as_ptr(), out);
    owned predict_file(det: *const FoloDetector, path: &CStr, opts: &CStr) -> FoloPrediction, folo_prediction_free =>
        |out| folo_detector_predict_file(det, path.as_ptr(), opts.as_ptr(), out);
    owned predict_rgb(det: *const FoloDetector, img: &Image, opts: Option<&CStr>) -> FoloPrediction, folo_prediction_free =>
        |out| folo_detector_predict_rgb(det, img.data.as_ptr(), img.data.len(), img.width, img.height, opts.map_or(ptr::null(), CStr::as_ptr), out);
    owned predict_rgba(det: *const FoloDetector, rgba: &[u8], w: u32, h: u32, opts: &CStr) -> FoloPrediction, folo_prediction_free =>
        |out| folo_detector_predict_rgba(det, rgba.as_ptr(), rgba.len(), w, h, opts.as_ptr(), out);
    owned predict_image(det: *const FoloDetector, view: &FoloImageView, opts: &CStr) -> FoloPrediction, folo_prediction_free =>
        |out| folo_detector_predict_image(det, view, opts.as_ptr(), out);
    owned predict_batch_files(det: *const FoloDetector, paths: &[*const c_char], opts: &CStr) -> FoloBatchPrediction, folo_batch_prediction_free =>
        |out| folo_detector_predict_batch_files(det, paths.as_ptr(), paths.len(), opts.as_ptr(), out);
    owned predict_batch_rgb(det: *const FoloDetector, views: Option<&[FoloImageView]>, opts: Option<&CStr>) -> FoloBatchPrediction, folo_batch_prediction_free =>
        |out| { let (p, n) = views.map_or((ptr::null(), 0), |v| (v.as_ptr(), v.len())); folo_detector_predict_batch_rgb(det, p, n, opts.map_or(ptr::null(), CStr::as_ptr), out) };
    owned tracker_new(opts: &CStr) -> FoloTracker, folo_tracker_free =>
        |out| folo_tracker_new(opts.as_ptr(), out);
    owned tracker_update(trk: &OwnedPtr<FoloTracker>, dets: Option<&[FoloDetection]>) -> FoloTrackList, folo_track_list_free =>
        |out| { let (p, n) = dets.map_or((ptr::null(), 0), |d| (d.as_ptr(), d.len())); folo_tracker_update(trk.as_mut_ptr(), p, n, out) };
}

#[track_caller]
fn info_json(det: *const FoloDetector) -> serde_json::Value {
    take_json(output(|out| unsafe { folo_detector_info_json(det, out) }))
}

#[track_caller]
fn profile_rgb_json(det: *const FoloDetector, img: Option<&Image>, opts: &CStr) -> serde_json::Value {
    let (p, n, w, h) =
        img.map_or((ptr::null(), 0, 0, 0), |i| (i.data.as_ptr(), i.data.len(), i.width, i.height));
    take_json(output(|out| unsafe { folo_detector_profile_rgb(det, p, n, w, h, opts.as_ptr(), out) }))
}

#[track_caller]
fn profile_file_json(det: *const FoloDetector, path: Option<&CStr>, opts: &CStr) -> serde_json::Value {
    take_json(output(|out| unsafe {
        folo_detector_profile_file(det, path.map_or(ptr::null(), CStr::as_ptr), opts.as_ptr(), out)
    }))
}

pub(crate) const PRESETS: [(&str, InferencePreset); 3] = [
    ("fast", InferencePreset::Fast),
    ("balanced", InferencePreset::Balanced),
    ("accurate", InferencePreset::Accurate),
];

macro_rules! assert_fields {
    ($val:expr; $($k:literal => $v:expr),+ $(,)?) => {{
        let val = &$val;
        $(assert_eq!(val[$k], serde_json::json!($v), "field `{}` in {val}", $k);)+
    }};
}
pub(crate) use assert_fields;

pub(crate) fn rust_predictor(
    weights: &Path,
    preset: InferencePreset,
    ov: &PresetOverrides,
    int8: bool,
) -> Predictor {
    let det = if int8 { Detector::open_int8(weights) } else { Detector::open(weights) }.unwrap();
    let resolved =
        resolve_inference(&det.checkpoint_profile(), Some(preset), InferenceTask::Predict, ov).unwrap();
    Predictor::from_resolved(det, &resolved).unwrap()
}

fn rust_ref_pred(weights: &Path, img: &Image, preset: InferencePreset, ov: &PresetOverrides) -> Prediction {
    rust_predictor(weights, preset, ov, false).predict(img).unwrap()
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

/// The pixels of `img` in `format`, with `pad` bytes after each row, and their view. Alpha and padding are noise.
pub(crate) fn caller_frame(img: &Image, format: FoloPixelFormat, pad: usize) -> (Vec<u8>, FoloImageView) {
    let channels = (format.code() & 0xff) as usize;
    let stride = img.width as usize * channels + pad;
    let mut data: Vec<u8> = (0..stride * img.height as usize).map(|i| (i * 37 + 11) as u8).collect();
    for (row, src) in data.chunks_mut(stride).zip(img.data.chunks(img.width as usize * 3)) {
        for (px, &[r, g, b]) in row.chunks_mut(channels).zip(src.as_chunks::<3>().0) {
            let blue_first = matches!(format, FoloPixelFormat::Bgr24 | FoloPixelFormat::Bgra32);
            px[..3].copy_from_slice(&if blue_first { [b, g, r] } else { [r, g, b] });
        }
    }
    let view = FoloImageView {
        data: data.as_ptr(),
        data_len: data.len(),
        width: img.width,
        height: img.height,
        channels: format.code(),
        stride_bytes: if pad == 0 { 0 } else { stride },
    };
    (data, view)
}

pub(crate) const FORMATS: [FoloPixelFormat; 4] =
    [FoloPixelFormat::Rgb24, FoloPixelFormat::Rgba32, FoloPixelFormat::Bgr24, FoloPixelFormat::Bgra32];

/// Every pixel format, half of them with bytes after each row. An even and an odd `i` pad different ones.
pub(crate) fn frame_kinds(i: usize) -> impl Iterator<Item = (FoloPixelFormat, usize)> {
    FORMATS.into_iter().enumerate().map(move |(j, format)| (format, (i + j) % 2 * 7))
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

#[track_caller]
fn assert_pred_matches_rust(p: &FoloPrediction, rust_pred: &Prediction) -> serde_json::Value {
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
    let opt_str =
        |p: *const c_char| (!p.is_null()).then(|| unsafe { CStr::from_ptr(p) }.to_str().unwrap().to_string());
    (opt_str(folo_last_error()), opt_str(folo_last_error_code()))
}

#[track_caller]
pub(crate) fn take_json(ptr: *mut c_char) -> serde_json::Value {
    assert!(!ptr.is_null(), "expected non-null JSON pointer");
    let s = unsafe { CStr::from_ptr(ptr) }.to_str().unwrap().to_string();
    unsafe { folo_string_free(ptr) };
    serde_json::from_str(&s).expect("FFI returned valid JSON")
}

#[track_caller]
pub(crate) fn borrow_json(ptr: *const c_char) -> serde_json::Value {
    assert!(!ptr.is_null(), "expected non-null embedded JSON pointer");
    let s = unsafe { CStr::from_ptr(ptr) }.to_str().unwrap();
    serde_json::from_str(s).expect("embedded FFI JSON is valid")
}

/// Batch norm takes its statistics from the one batch of [`warm_up`].
pub(crate) const WARM_UP_MOMENTUM: f64 = 0.999;

/// Sets the batch norm statistics of a new model through its `forward`. Without them its signal fades out on the way
/// to the head, and it finds the same boxes in every image.
pub(crate) fn warm_up<T, E: std::fmt::Debug>(forward: impl FnOnce(&Tensor) -> Result<T, E>) {
    let _guard = no_grad();
    forward(&Tensor::rand_uniform([1, 3, 64, 64], 0.0, 1.0, &mut Rng::seed(5))).unwrap();
}

pub(crate) fn save_tiny(is_v2: bool, path: &Path, classes: Vec<String>, imgsz: u32, coco_fit: bool) {
    if is_v2 {
        save_v2_with(path, FoloV2Config::new("n", classes.len()).unwrap(), 23, classes, imgsz, coco_fit);
    } else {
        save_tiny_v1(path, classes, imgsz, coco_fit);
    }
}

pub(crate) fn save_tiny_v1(path: &Path, classes: Vec<String>, imgsz: u32, coco_fit: bool) {
    let mut cfg = ModelConfig::new("n", classes.len()).unwrap();
    cfg.bn_momentum = WARM_UP_MOMENTUM;
    let mut model = FoloModel::with_rng(cfg, &mut Rng::seed(17)).unwrap();
    warm_up(|x| model.forward(x));
    model.set_classes(classes).unwrap();
    model.set_imgsz(imgsz);
    model.set_coco_fit(coco_fit);
    model.eval();
    model.save(path).unwrap();
}

pub(crate) fn save_tiny_v2_o2o_iou(path: &Path, classes: Vec<String>, imgsz: u32) {
    let mut cfg = FoloV2Config::new("n", classes.len()).unwrap();
    cfg.head = HeadMode::O2o;
    cfg.iou_head = true;
    save_v2_with(path, cfg, 29, classes, imgsz, false);
}

fn save_v2_with(
    path: &Path,
    mut cfg: FoloV2Config,
    seed: u64,
    classes: Vec<String>,
    imgsz: u32,
    coco_fit: bool,
) {
    cfg.bn_momentum = WARM_UP_MOMENTUM;
    let mut model = FoloV2Model::with_rng(cfg, &mut Rng::seed(seed)).unwrap();
    warm_up(|x| model.forward(x));
    model.set_classes(classes).unwrap();
    model.set_imgsz(imgsz);
    if coco_fit {
        model.set_coco_fit(true);
    }
    model.eval();
    model.save(path).unwrap();
}

pub(crate) fn synthetic_rgb_image(w: u32, h: u32) -> Image {
    folo_vision::preset::synthetic_probe_image(w, h)
}
