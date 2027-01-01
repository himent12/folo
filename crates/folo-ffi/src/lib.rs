//! Versioned, panic-safe C ABI shared library (`cdylib` + `rlib`) over FOLO's native Rust engine.
//!
//! Matches `include/folo.h` symbol-for-symbol and struct-for-struct. Every `extern "C"` entrypoint
//! catches Rust panics before crossing the FFI boundary, validates pointers, UTF-8 strings,
//! dimensions, strides, and JSON options up front, and records thread-local errors retrievable via
//! [`folo_last_error`] and [`folo_last_error_code`].

mod detector;
mod device;
mod error;
mod export;
mod ingest;
mod options;
mod postprocess;
mod results;
mod task;
mod tracker;
mod types;

use std::ffi::{CStr, c_char};
use std::path::Path;
use std::sync::Arc;

use folo_vision::TrackerKind;
use folo_vision::predict::ImageView;

use crate::detector::{
    DETECTORS, DetectorHandle, detector_info_json, load_detector, predict_batch_files, predict_batch_views,
    predict_file, predict_view, profile_detector_handle, validate_profile_options,
};
use crate::device::devices_report;
use crate::error::{
    FfiError, FfiResult, alloc_owned_cstring, clear_last_error, ffi_free_guard, ffi_guard, ffi_out,
    free_owned_cstring, last_error_code_ptr, last_error_ptr, read_cstr, read_cstr_lazy, read_opt_cstr,
    to_json,
};
use crate::export::export_model;
use crate::ingest::{borrow_frame, borrow_image};
use crate::options::{
    ClassifyOptions, ExportOptions, LoadOptions, MapOptions, ObbOptions, PostprocessModel,
    PostprocessOptions, PredictOptions, ProfileOptions, TaskOptions, TrackerOptions,
};
use crate::postprocess::postprocess;
use crate::task::{
    CLASSIFY_MODELS, DEPTH_MODELS, OBB_MODELS, POSE_MODELS, SEGMENT_MODELS, SEMSEG_MODELS, Source,
    TaskHandle, TaskNet, classify_info_json, depth_info_json, inspect_task, obb_info_json, pose_info_json,
    predict_classify, predict_depth, predict_obb, predict_pose, predict_segment, predict_semseg,
    segment_info_json, semseg_info_json,
};
use crate::tracker::{
    TRACKERS, create_tracker, reset_tracker, skip_tracker_frames, tracker_kind, update_tracker_handle,
    update_tracker_pixels,
};
use crate::types::{
    HandleTable, free_batch_prediction, free_classify_result, free_depth_result, free_obb_result,
    free_pose_result, free_prediction, free_segment_result, free_semseg_result, free_track_list,
};

pub use crate::error::FoloStatus;
pub use crate::types::{
    FoloBatchPrediction, FoloClassScore, FoloClassShare, FoloClassifyModel, FoloClassifyResult,
    FoloDepthModel, FoloDepthResult, FoloDetection, FoloDetector, FoloImageView, FoloMask, FoloMaskFormat,
    FoloObbDetection, FoloObbModel, FoloObbResult, FoloPixelFormat, FoloPoseModel, FoloPoseResult,
    FoloPrediction, FoloSegmentModel, FoloSegmentResult, FoloSemsegModel, FoloSemsegResult, FoloTiming,
    FoloTrackList, FoloTrackedDetection, FoloTracker, FoloTrackerKind,
};

/// Current C ABI version (`FOLO_ABI_VERSION` in `include/folo.h`).
pub const FOLO_ABI_VERSION: u32 = 1;

static VERSION_CSTR: &CStr =
    match CStr::from_bytes_with_nul(concat!(env!("CARGO_PKG_VERSION"), "\0").as_bytes()) {
        Ok(s) => s,
        Err(_) => c"0.0.0",
    };

fn check_slice_bounds<I>(
    ptr: *const I,
    count: usize,
    ptr_name: &str,
    count_label: &str,
    min_elem: usize,
) -> FfiResult<()> {
    if count == 0 {
        return Ok(());
    }
    crate::error::ensure_ffi! {
        !ptr.is_null() => FfiError::null_ptr(ptr_name);
        count.checked_mul(size_of::<I>().max(min_elem)).is_some_and(|b| b <= isize::MAX as usize) =>
            FfiError::invalid_config(format!("{count_label} {count} exceeds platform limit"));
    }
    Ok(())
}

unsafe fn read_slice_checked<'a, I>(
    ptr: *const I,
    count: usize,
    ptr_name: &str,
    count_label: &str,
    min_elem: usize,
) -> FfiResult<&'a [I]> {
    check_slice_bounds(ptr, count, ptr_name, count_label, min_elem)?;
    if count == 0 {
        return Ok(&[]);
    }
    // SAFETY: Non-null and byte count fits in `isize::MAX`; caller guarantees aligned readable slice.
    Ok(unsafe { std::slice::from_raw_parts(ptr, count) })
}

unsafe fn read_batch_and_reserve<'a, I, E>(
    ptr: *const I,
    count: usize,
    ptr_name: &str,
) -> FfiResult<(&'a [I], Vec<E>)> {
    check_slice_bounds(ptr, count, ptr_name, "batch count", size_of::<E>())?;
    let mut vec = Vec::new();
    vec.try_reserve_exact(count).map_err(|_| {
        FfiError::invalid_config(format!("batch count {count} cannot be allocated on this machine"))
    })?;
    // SAFETY: Bounds validated and `count` reserved; `count == 0` returns an empty slice.
    let slice = if count == 0 { &[] } else { unsafe { std::slice::from_raw_parts(ptr, count) } };
    Ok((slice, vec))
}

unsafe fn predict_context(
    detector: *const FoloDetector,
    options_json: *const c_char,
) -> FfiResult<(Arc<DetectorHandle>, PredictOptions)> {
    let handle = DETECTORS.lookup(detector)?;
    // SAFETY: Caller guarantees readable NUL-terminated string when non-null.
    let opts = PredictOptions::parse(unsafe { read_opt_cstr(options_json, "options_json")? })?;
    Ok((handle, opts))
}

unsafe fn load_task<M: TaskNet, C>(
    table: &HandleTable<TaskHandle<M>, C>,
    model_path: *const c_char,
    options_json: *const c_char,
) -> FfiResult<*mut C> {
    // SAFETY: Caller guarantees readable NUL-terminated strings when non-null.
    let path = unsafe { read_cstr(model_path, "model_path")? };
    let opts = LoadOptions::parse(unsafe { read_opt_cstr(options_json, "options_json")? })?;
    task::load(table, Path::new(path), &opts)
}

unsafe fn predict_task<H, O, R>(
    handle: &H,
    source: FfiResult<Source<'_>>,
    options_json: *const c_char,
    parse: impl FnOnce(Option<&str>) -> FfiResult<O>,
    predict: impl FnOnce(&H, Source<'_>, &O) -> FfiResult<*mut R>,
) -> FfiResult<*mut R> {
    let source = source?;
    // SAFETY: Caller guarantees readable NUL-terminated string when non-null.
    let opts = parse(unsafe { read_opt_cstr(options_json, "options_json")? })?;
    predict(handle, source, &opts)
}

/// # Safety
/// As [`borrow_frame`], for a non-null `image`.
unsafe fn pixels<'a>(image: *const FoloImageView) -> FfiResult<Source<'a>> {
    if image.is_null() {
        return Err(FfiError::null_ptr("image"));
    }
    // SAFETY: Not null, and the caller guarantees the rest.
    Ok(Source::Pixels(unsafe { borrow_frame(&*image)? }))
}

/// # Safety
/// `path` must be NULL or a NUL-terminated string that is readable during `'a`.
unsafe fn image_file<'a>(path: *const c_char) -> FfiResult<Source<'a>> {
    // SAFETY: Forwarded from the caller.
    Ok(Source::File(Path::new(unsafe { read_cstr(path, "image_path")? })))
}

unsafe fn profile_with(
    detector: *const FoloDetector,
    image_path: *const c_char,
    options_json: *const c_char,
    fallback: impl FnOnce() -> FfiResult<Option<folo_data::Image>>,
) -> FfiResult<*mut c_char> {
    let handle = DETECTORS.lookup(detector)?;
    // Validate the optional path before options, but defer disk I/O until after validation.
    // SAFETY: The caller guarantees readable, NUL-terminated strings when non-null.
    let path = unsafe { read_opt_cstr(image_path, "image_path")? };
    let opts = ProfileOptions::parse(unsafe { read_opt_cstr(options_json, "options_json")? })?;
    validate_profile_options(&handle, &opts)?;
    let probe = match path {
        Some(p) => Some(folo_data::read_image(Path::new(p)).map_err(FfiError::from_data)?),
        None => fallback()?,
    };
    alloc_owned_cstring(profile_detector_handle(&handle, probe.as_ref(), &opts)?)
}

macro_rules! ffi_free {
    ($($(#[$m:meta])* fn $name:ident($arg:ident: *mut $ty:ty) => $body:expr;)*) => {$(
        $(#[$m])*
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $name($arg: *mut $ty) {
            ffi_free_guard(|| $body);
        }
    )*};
}

macro_rules! ffi_predict_packed {
    ($($(#[$m:meta])* fn $name:ident($data:ident, $len:ident, $format:expr);)*) => {$(
        $(#[$m])*
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $name(
            detector: *const FoloDetector, $data: *const u8, $len: usize, width: u32, height: u32,
            options_json: *const c_char, out_prediction: *mut *mut FoloPrediction,
        ) -> i32 {
            let view = FoloImageView::packed($data, $len, width, height, $format);
            // SAFETY: The view lives through the call. Data, options and output follow the caller's contract.
            unsafe { folo_detector_predict_image(detector, &view, options_json, out_prediction) }
        }
    )*};
}

macro_rules! ffi_out_fns {
    ($($(#[$m:meta])* fn $name:ident($($p:ident: $pt:ty),* $(,)?) -> ($out:ident: *mut *mut $ot:ty) => $body:expr;)*) => {$(
        $(#[$m])*
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $name($($p: $pt,)* $out: *mut *mut $ot) -> i32 {
            // SAFETY: Caller guarantees valid pointer arguments and writable output slot when non-null.
            unsafe { ffi_out($out, stringify!($out), || $body) }
        }
    )*};
}

macro_rules! ffi_simple {
    ($($(#[$m:meta])* fn $name:ident() $(-> $ret:ty)? => $body:expr;)*) => {$(
        $(#[$m])*
        #[unsafe(no_mangle)]
        pub extern "C" fn $name() $(-> $ret)? { $body }
    )*};
}

ffi_simple! {
    /// Returns [`FOLO_ABI_VERSION`].
    fn folo_abi_version() -> u32 => FOLO_ABI_VERSION;
    /// Returns a borrowed, static NUL-terminated UTF-8 library version string (do not free).
    fn folo_version() -> *const c_char => VERSION_CSTR.as_ptr();
    /// Returns a borrowed pointer to the thread-local error message from the last failed call,
    /// or NULL if the last call succeeded. Valid until the next non-free FOLO call on the current thread.
    fn folo_last_error() -> *const c_char => last_error_ptr();
    /// Returns a borrowed pointer to the thread-local snake_case error code from the last failed call,
    /// or NULL if the last call succeeded.
    fn folo_last_error_code() -> *const c_char => last_error_code_ptr();
    /// Clears the thread-local error state on the current thread.
    fn folo_clear_error() => clear_last_error();
}

ffi_free! {
    /// Frees a heap-allocated string returned through an `out_json` parameter.
    /// Safe on NULL; non-null pointers must be freed at most once. Does not modify `folo_last_error()`.
    ///
    /// # Safety
    /// `s` must be NULL or a live pointer previously returned via an `out_json` output parameter of this library.
    fn folo_string_free(s: *mut c_char) => unsafe { free_owned_cstring(s) };
    /// Frees a [`FoloDetector`] handle. Safe on NULL and double-free safe (monotonic handle registry).
    ///
    /// # Safety
    /// `detector` must be NULL or an opaque handle returned by [`folo_detector_load`].
    fn folo_detector_free(detector: *mut FoloDetector) => DETECTORS.remove(detector);
    /// Frees a [`FoloPrediction`]. Safe on NULL; non-null pointers must be freed at most once.
    ///
    /// # Safety
    /// `prediction` must be NULL or a live pointer returned by a `folo_detector_predict_*` function.
    fn folo_prediction_free(prediction: *mut FoloPrediction) => unsafe { free_prediction(prediction) };
    /// Frees a [`FoloBatchPrediction`] and all owned [`FoloPrediction`] items.
    /// Safe on NULL; non-null pointers must be freed at most once.
    ///
    /// # Safety
    /// `batch` must be NULL or a live pointer returned by `folo_detector_predict_batch_*`.
    fn folo_batch_prediction_free(batch: *mut FoloBatchPrediction) => unsafe { free_batch_prediction(batch) };
    /// Frees a [`FoloTracker`] handle. Safe on NULL and double-free safe (monotonic handle registry).
    ///
    /// # Safety
    /// `tracker` must be NULL or an opaque handle returned by [`folo_tracker_new`] or [`folo_tracker_new_kind`].
    fn folo_tracker_free(tracker: *mut FoloTracker) => TRACKERS.remove(tracker);
    /// Frees a [`FoloTrackList`]. Safe on NULL; non-null pointers must be freed at most once.
    ///
    /// # Safety
    /// `list` must be NULL or a live pointer returned by [`folo_tracker_update`] or [`folo_tracker_update_pixels`].
    fn folo_track_list_free(list: *mut FoloTrackList) => unsafe { free_track_list(list) };
    /// Frees a [`FoloSegmentModel`] handle. Safe on NULL and double-free safe (monotonic handle registry).
    ///
    /// # Safety
    /// `model` must be NULL or an opaque handle returned by [`folo_segment_load`].
    fn folo_segment_free(model: *mut FoloSegmentModel) => SEGMENT_MODELS.remove(model);
    /// Frees a [`FoloSegmentResult`] with its masks. Safe on NULL; non-null pointers must be freed at most once.
    ///
    /// # Safety
    /// `result` must be NULL or a live pointer returned by a `folo_segment_predict_*` function.
    fn folo_segment_result_free(result: *mut FoloSegmentResult) => unsafe { free_segment_result(result) };
    /// Frees a [`FoloPoseModel`] handle. Safe on NULL and double-free safe (monotonic handle registry).
    ///
    /// # Safety
    /// `model` must be NULL or an opaque handle returned by [`folo_pose_load`].
    fn folo_pose_free(model: *mut FoloPoseModel) => POSE_MODELS.remove(model);
    /// Frees a [`FoloPoseResult`] with its keypoints. Safe on NULL; non-null pointers must be freed at most once.
    ///
    /// # Safety
    /// `result` must be NULL or a live pointer returned by a `folo_pose_predict_*` function.
    fn folo_pose_result_free(result: *mut FoloPoseResult) => unsafe { free_pose_result(result) };
    /// Frees a [`FoloClassifyModel`] handle. Safe on NULL and double-free safe (monotonic handle registry).
    ///
    /// # Safety
    /// `model` must be NULL or an opaque handle returned by [`folo_classify_load`].
    fn folo_classify_free(model: *mut FoloClassifyModel) => CLASSIFY_MODELS.remove(model);
    /// Frees a [`FoloClassifyResult`] with its arrays and class names. Safe on NULL; non-null pointers must be freed at most once.
    ///
    /// # Safety
    /// `result` must be NULL or a live pointer returned by a `folo_classify_predict_*` function.
    fn folo_classify_result_free(result: *mut FoloClassifyResult) => unsafe { free_classify_result(result) };
    /// Frees a [`FoloObbModel`] handle. Safe on NULL and double-free safe (monotonic handle registry).
    ///
    /// # Safety
    /// `model` must be NULL or an opaque handle returned by [`folo_obb_load`].
    fn folo_obb_free(model: *mut FoloObbModel) => OBB_MODELS.remove(model);
    /// Frees a [`FoloObbResult`] with its boxes. Safe on NULL; non-null pointers must be freed at most once.
    ///
    /// # Safety
    /// `result` must be NULL or a live pointer returned by a `folo_obb_predict_*` function.
    fn folo_obb_result_free(result: *mut FoloObbResult) => unsafe { free_obb_result(result) };
    /// Frees a [`FoloSemsegModel`] handle. Safe on NULL and double-free safe (monotonic handle registry).
    ///
    /// # Safety
    /// `model` must be NULL or an opaque handle returned by [`folo_semseg_load`].
    fn folo_semseg_free(model: *mut FoloSemsegModel) => SEMSEG_MODELS.remove(model);
    /// Frees a [`FoloSemsegResult`] with its arrays and class names. Safe on NULL; non-null pointers must be freed at most once.
    ///
    /// # Safety
    /// `result` must be NULL or a live pointer returned by a `folo_semseg_predict_*` function.
    fn folo_semseg_result_free(result: *mut FoloSemsegResult) => unsafe { free_semseg_result(result) };
    /// Frees a [`FoloDepthModel`] handle. Safe on NULL and double-free safe (monotonic handle registry).
    ///
    /// # Safety
    /// `model` must be NULL or an opaque handle returned by [`folo_depth_load`].
    fn folo_depth_free(model: *mut FoloDepthModel) => DEPTH_MODELS.remove(model);
    /// Frees a [`FoloDepthResult`] with its depths. Safe on NULL; non-null pointers must be freed at most once.
    ///
    /// # Safety
    /// `result` must be NULL or a live pointer returned by a `folo_depth_predict_*` function.
    fn folo_depth_result_free(result: *mut FoloDepthResult) => unsafe { free_depth_result(result) };
}

ffi_out_fns! {
    /// Enumerates available compute devices (CPU + physical wgpu GPUs) as JSON.
    /// Free `*out_json` at most once with [`folo_string_free`].
    ///
    /// # Safety
    /// `out_json` must be a valid, aligned, writable pointer to `*mut c_char`.
    fn folo_devices_json() -> (out_json: *mut *mut c_char) => alloc_owned_cstring(to_json(&devices_report())?);
    /// Loads a v1 (`folo-*`) or v2 (`folo2-*`) `.folo` checkpoint for inference.
    ///
    /// # Safety
    /// - `model_path` must be a valid NUL-terminated UTF-8 C string.
    /// - `options_json` must be NULL or a valid NUL-terminated UTF-8 C string.
    /// - `out_detector` must be a valid, aligned, writable pointer to `*mut FoloDetector`.
    fn folo_detector_load(model_path: *const c_char, options_json: *const c_char) -> (out_detector: *mut *mut FoloDetector) => {
        let path_str = read_cstr(model_path, "model_path")?;
        let opts = LoadOptions::parse(read_opt_cstr(options_json, "options_json")?)?;
        DETECTORS.insert(load_detector(Path::new(path_str), &opts)?)
    };
    /// Returns loaded detector metadata as JSON. Free `*out_json` at most once with [`folo_string_free`].
    ///
    /// # Safety
    /// `out_json` must be a valid, aligned, writable pointer to `*mut c_char`.
    fn folo_detector_info_json(detector: *const FoloDetector) -> (out_json: *mut *mut c_char) => {
        let handle = DETECTORS.lookup(detector)?;
        alloc_owned_cstring(detector_info_json(&handle)?)
    };
    /// Runs inference on an image file on disk. Free `*out_prediction` at most once with [`folo_prediction_free`].
    ///
    /// # Safety
    /// - `image_path` must be a valid NUL-terminated UTF-8 C string.
    /// - `options_json` must be NULL or a valid NUL-terminated UTF-8 C string.
    /// - `out_prediction` must be a valid, aligned, writable pointer to `*mut FoloPrediction`.
    fn folo_detector_predict_file(detector: *const FoloDetector, image_path: *const c_char, options_json: *const c_char) -> (out_prediction: *mut *mut FoloPrediction) => {
        let handle = DETECTORS.lookup(detector)?;
        let path_str = read_cstr(image_path, "image_path")?;
        let opts = PredictOptions::parse(read_opt_cstr(options_json, "options_json")?)?;
        predict_file(&handle, Path::new(path_str), &opts)
    };
    /// Runs inference on a borrowed [`FoloImageView`] (any [`FoloPixelFormat`], optional row stride).
    /// Free `*out_prediction` at most once with [`folo_prediction_free`].
    ///
    /// # Safety
    /// - `image` must be a valid, aligned pointer to a [`FoloImageView`] whose `data` holds `data_len` readable,
    ///   initialized bytes that do not change during the call.
    /// - `options_json` must be NULL or a valid NUL-terminated UTF-8 C string.
    /// - `out_prediction` must be a valid, aligned, writable pointer to `*mut FoloPrediction`.
    fn folo_detector_predict_image(detector: *const FoloDetector, image: *const FoloImageView, options_json: *const c_char) -> (out_prediction: *mut *mut FoloPrediction) => {
        let handle = DETECTORS.lookup(detector)?;
        if image.is_null() {
            return Err(FfiError::null_ptr("image"));
        }
        let opts = PredictOptions::parse(read_opt_cstr(options_json, "options_json")?)?;
        predict_view(&handle, borrow_image(&*image)?, &opts, 0.0)
    };
    /// Chooses the boxes of one picture from the output of a detector that another runtime ran, such as an exported
    /// graph. Free `*out_prediction` at most once with [`folo_prediction_free`].
    ///
    /// # Safety
    /// - If `rows_len > 0`, `rows` must be an aligned pointer to `rows_len` readable, initialized `f32`s that do not
    ///   change during the call.
    /// - `model_json` must be a valid NUL-terminated UTF-8 C string.
    /// - `options_json` must be NULL or a valid NUL-terminated UTF-8 C string.
    /// - `out_prediction` must be a valid, aligned, writable pointer to `*mut FoloPrediction`.
    fn folo_postprocess(rows: *const f32, rows_len: usize, width: u32, height: u32, model_json: *const c_char, options_json: *const c_char) -> (out_prediction: *mut *mut FoloPrediction) => {
        let rows = read_slice_checked(rows, rows_len, "rows", "rows_len", 0)?;
        let model = PostprocessModel::parse(Some(read_cstr(model_json, "model_json")?))?;
        let opts = PostprocessOptions::parse(read_opt_cstr(options_json, "options_json")?)?;
        postprocess(rows, width, height, &model, &opts)
    };
    /// Runs batched inference on `count` image file paths. Free `*out_batch` at most once with [`folo_batch_prediction_free`].
    ///
    /// # Safety
    /// - If `count > 0`, `image_paths` must be an aligned pointer to `count` valid NUL-terminated UTF-8 C strings.
    /// - `options_json` must be NULL or a valid NUL-terminated UTF-8 C string.
    /// - `out_batch` must be a valid, aligned, writable pointer to `*mut FoloBatchPrediction`.
    fn folo_detector_predict_batch_files(detector: *const FoloDetector, image_paths: *const *const c_char, count: usize, options_json: *const c_char) -> (out_batch: *mut *mut FoloBatchPrediction) => {
        let (handle, opts) = predict_context(detector, options_json)?;
        let (raw_ptrs, mut paths) = read_batch_and_reserve::<*const c_char, &Path>(image_paths, count, "image_paths")?;
        for (idx, &p) in raw_ptrs.iter().enumerate() {
            paths.push(Path::new(read_cstr_lazy(p, || format!("image_paths[{idx}]"))?));
        }
        predict_batch_files(&handle, &paths, &opts)
    };
    /// Runs batched inference on `count` borrowed [`FoloImageView`] buffers. Their formats, strides and sizes can
    /// differ, whatever the function's name says.
    /// Free `*out_batch` at most once with [`folo_batch_prediction_free`].
    ///
    /// # Safety
    /// - If `count > 0`, `images` must be an aligned pointer to `count` valid [`FoloImageView`] structs, each
    ///   as for [`folo_detector_predict_image`].
    /// - `options_json` must be NULL or a valid NUL-terminated UTF-8 C string.
    /// - `out_batch` must be a valid, aligned, writable pointer to `*mut FoloBatchPrediction`.
    fn folo_detector_predict_batch_rgb(detector: *const FoloDetector, images: *const FoloImageView, count: usize, options_json: *const c_char) -> (out_batch: *mut *mut FoloBatchPrediction) => {
        let (handle, opts) = predict_context(detector, options_json)?;
        let (images, mut views) = read_batch_and_reserve::<FoloImageView, ImageView<'_>>(images, count, "images")?;
        for image in images {
            views.push(borrow_image(image)?);
        }
        predict_batch_views(&handle, &views, &opts, 0.0)
    };
    /// Profiles `fast`, `balanced`, and `accurate` presets on the detector's live device and weights.
    /// Pass `image_path == NULL` (or `""`) to use FOLO's deterministic synthetic probe image.
    /// Free `*out_json` at most once with [`folo_string_free`].
    ///
    /// # Safety
    /// - `image_path` must be NULL or a valid NUL-terminated UTF-8 C string.
    /// - `options_json` must be NULL or a valid NUL-terminated UTF-8 C string.
    /// - `out_json` must be a valid, aligned, writable pointer to `*mut c_char`.
    fn folo_detector_profile_file(detector: *const FoloDetector, image_path: *const c_char, options_json: *const c_char) -> (out_json: *mut *mut c_char) => {
        profile_with(detector, image_path, options_json, || Ok(None))
    };
    /// Profiles `fast`, `balanced`, and `accurate` presets using a borrowed RGB probe buffer
    /// (or FOLO's deterministic synthetic probe when `rgb_data == NULL && rgb_len == 0 && width == 0 && height == 0`).
    /// Free `*out_json` at most once with [`folo_string_free`].
    ///
    /// # Safety
    /// - When non-null, `rgb_data` must hold `rgb_len` readable, initialized bytes that do not change during the call.
    /// - `options_json` must be NULL or a valid NUL-terminated UTF-8 C string.
    /// - `out_json` must be a valid, aligned, writable pointer to `*mut c_char`.
    fn folo_detector_profile_rgb(detector: *const FoloDetector, rgb_data: *const u8, rgb_len: usize, width: u32, height: u32, options_json: *const c_char) -> (out_json: *mut *mut c_char) => {
        profile_with(detector, std::ptr::null(), options_json, || {
            if rgb_data.is_null() && rgb_len == 0 && width == 0 && height == 0 {
                Ok(None)
            } else {
                let view = FoloImageView::packed(rgb_data, rgb_len, width, height, FoloPixelFormat::Rgb24);
                Ok(Some(borrow_image(&view)?.to_image()))
            }
        })
    };
    /// Reads `folo.task` of a `.folo` file without loading its weights: `"detect"`, `"segment"`, `"pose"`,
    /// `"classify"`, `"obb"`, `"semseg"`, `"depth"` or another name.
    /// Free `*out_task` at most once with [`folo_string_free`].
    ///
    /// # Safety
    /// - `model_path` must be a valid NUL-terminated UTF-8 C string.
    /// - `out_task` must be a valid, aligned, writable pointer to `*mut c_char`.
    fn folo_model_inspect_task(model_path: *const c_char) -> (out_task: *mut *mut c_char) => {
        inspect_task(Path::new(read_cstr(model_path, "model_path")?))
    };
    /// Loads a `.folo` segmentation model for inference. Free with [`folo_segment_free`].
    ///
    /// # Safety
    /// - `model_path` must be a valid NUL-terminated UTF-8 C string.
    /// - `options_json` must be NULL or a valid NUL-terminated UTF-8 C string.
    /// - `out_model` must be a valid, aligned, writable pointer to `*mut FoloSegmentModel`.
    fn folo_segment_load(model_path: *const c_char, options_json: *const c_char) -> (out_model: *mut *mut FoloSegmentModel) => {
        load_task(&SEGMENT_MODELS, model_path, options_json)
    };
    /// Returns segmentation model metadata as JSON. Free `*out_json` at most once with [`folo_string_free`].
    ///
    /// # Safety
    /// `out_json` must be a valid, aligned, writable pointer to `*mut c_char`.
    fn folo_segment_info_json(model: *const FoloSegmentModel) -> (out_json: *mut *mut c_char) => {
        alloc_owned_cstring(segment_info_json(&*SEGMENT_MODELS.lookup(model)?)?)
    };
    /// Finds and outlines the objects in a borrowed [`FoloImageView`].
    /// Free `*out_result` at most once with [`folo_segment_result_free`].
    ///
    /// # Safety
    /// - `image` must be as for [`folo_detector_predict_image`].
    /// - `options_json` must be NULL or a valid NUL-terminated UTF-8 C string.
    /// - `out_result` must be a valid, aligned, writable pointer to `*mut FoloSegmentResult`.
    fn folo_segment_predict_image(model: *const FoloSegmentModel, image: *const FoloImageView, options_json: *const c_char) -> (out_result: *mut *mut FoloSegmentResult) => {
        predict_task(&*SEGMENT_MODELS.lookup(model)?, pixels(image), options_json, TaskOptions::parse, predict_segment)
    };
    /// Finds and outlines the objects in an image file on disk.
    /// Free `*out_result` at most once with [`folo_segment_result_free`].
    ///
    /// # Safety
    /// - `image_path` must be a valid NUL-terminated UTF-8 C string.
    /// - `options_json` must be NULL or a valid NUL-terminated UTF-8 C string.
    /// - `out_result` must be a valid, aligned, writable pointer to `*mut FoloSegmentResult`.
    fn folo_segment_predict_file(model: *const FoloSegmentModel, image_path: *const c_char, options_json: *const c_char) -> (out_result: *mut *mut FoloSegmentResult) => {
        predict_task(&*SEGMENT_MODELS.lookup(model)?, image_file(image_path), options_json, TaskOptions::parse, predict_segment)
    };
    /// Loads a `.folo` pose model for inference. Free with [`folo_pose_free`].
    ///
    /// # Safety
    /// - `model_path` must be a valid NUL-terminated UTF-8 C string.
    /// - `options_json` must be NULL or a valid NUL-terminated UTF-8 C string.
    /// - `out_model` must be a valid, aligned, writable pointer to `*mut FoloPoseModel`.
    fn folo_pose_load(model_path: *const c_char, options_json: *const c_char) -> (out_model: *mut *mut FoloPoseModel) => {
        load_task(&POSE_MODELS, model_path, options_json)
    };
    /// Returns pose model metadata as JSON. Free `*out_json` at most once with [`folo_string_free`].
    ///
    /// # Safety
    /// `out_json` must be a valid, aligned, writable pointer to `*mut c_char`.
    fn folo_pose_info_json(model: *const FoloPoseModel) -> (out_json: *mut *mut c_char) => {
        alloc_owned_cstring(pose_info_json(&*POSE_MODELS.lookup(model)?)?)
    };
    /// Finds the objects in a borrowed [`FoloImageView`] and their keypoints.
    /// Free `*out_result` at most once with [`folo_pose_result_free`].
    ///
    /// # Safety
    /// - `image` must be as for [`folo_detector_predict_image`].
    /// - `options_json` must be NULL or a valid NUL-terminated UTF-8 C string.
    /// - `out_result` must be a valid, aligned, writable pointer to `*mut FoloPoseResult`.
    fn folo_pose_predict_image(model: *const FoloPoseModel, image: *const FoloImageView, options_json: *const c_char) -> (out_result: *mut *mut FoloPoseResult) => {
        predict_task(&*POSE_MODELS.lookup(model)?, pixels(image), options_json, TaskOptions::parse, predict_pose)
    };
    /// Finds the objects in an image file on disk and their keypoints.
    /// Free `*out_result` at most once with [`folo_pose_result_free`].
    ///
    /// # Safety
    /// - `image_path` must be a valid NUL-terminated UTF-8 C string.
    /// - `options_json` must be NULL or a valid NUL-terminated UTF-8 C string.
    /// - `out_result` must be a valid, aligned, writable pointer to `*mut FoloPoseResult`.
    fn folo_pose_predict_file(model: *const FoloPoseModel, image_path: *const c_char, options_json: *const c_char) -> (out_result: *mut *mut FoloPoseResult) => {
        predict_task(&*POSE_MODELS.lookup(model)?, image_file(image_path), options_json, TaskOptions::parse, predict_pose)
    };
    /// Loads a `.folo` image classifier for inference. Free with [`folo_classify_free`].
    ///
    /// # Safety
    /// - `model_path` must be a valid NUL-terminated UTF-8 C string.
    /// - `options_json` must be NULL or a valid NUL-terminated UTF-8 C string.
    /// - `out_model` must be a valid, aligned, writable pointer to `*mut FoloClassifyModel`.
    fn folo_classify_load(model_path: *const c_char, options_json: *const c_char) -> (out_model: *mut *mut FoloClassifyModel) => {
        load_task(&CLASSIFY_MODELS, model_path, options_json)
    };
    /// Returns classifier metadata as JSON. Free `*out_json` at most once with [`folo_string_free`].
    ///
    /// # Safety
    /// `out_json` must be a valid, aligned, writable pointer to `*mut c_char`.
    fn folo_classify_info_json(model: *const FoloClassifyModel) -> (out_json: *mut *mut c_char) => {
        alloc_owned_cstring(classify_info_json(&*CLASSIFY_MODELS.lookup(model)?)?)
    };
    /// Classifies the central square of a borrowed [`FoloImageView`].
    /// Free `*out_result` at most once with [`folo_classify_result_free`].
    ///
    /// # Safety
    /// - `image` must be as for [`folo_detector_predict_image`].
    /// - `options_json` must be NULL or a valid NUL-terminated UTF-8 C string.
    /// - `out_result` must be a valid, aligned, writable pointer to `*mut FoloClassifyResult`.
    fn folo_classify_predict_image(model: *const FoloClassifyModel, image: *const FoloImageView, options_json: *const c_char) -> (out_result: *mut *mut FoloClassifyResult) => {
        predict_task(&*CLASSIFY_MODELS.lookup(model)?, pixels(image), options_json, ClassifyOptions::parse, predict_classify)
    };
    /// Classifies the central square of an image file on disk.
    /// Free `*out_result` at most once with [`folo_classify_result_free`].
    ///
    /// # Safety
    /// - `image_path` must be a valid NUL-terminated UTF-8 C string.
    /// - `options_json` must be NULL or a valid NUL-terminated UTF-8 C string.
    /// - `out_result` must be a valid, aligned, writable pointer to `*mut FoloClassifyResult`.
    fn folo_classify_predict_file(model: *const FoloClassifyModel, image_path: *const c_char, options_json: *const c_char) -> (out_result: *mut *mut FoloClassifyResult) => {
        predict_task(&*CLASSIFY_MODELS.lookup(model)?, image_file(image_path), options_json, ClassifyOptions::parse, predict_classify)
    };
    /// Loads a `.folo` oriented-box detector for inference. Free with [`folo_obb_free`].
    ///
    /// # Safety
    /// - `model_path` must be a valid NUL-terminated UTF-8 C string.
    /// - `options_json` must be NULL or a valid NUL-terminated UTF-8 C string.
    /// - `out_model` must be a valid, aligned, writable pointer to `*mut FoloObbModel`.
    fn folo_obb_load(model_path: *const c_char, options_json: *const c_char) -> (out_model: *mut *mut FoloObbModel) => {
        load_task(&OBB_MODELS, model_path, options_json)
    };
    /// Returns oriented-box detector metadata as JSON. Free `*out_json` at most once with [`folo_string_free`].
    ///
    /// # Safety
    /// `out_json` must be a valid, aligned, writable pointer to `*mut c_char`.
    fn folo_obb_info_json(model: *const FoloObbModel) -> (out_json: *mut *mut c_char) => {
        alloc_owned_cstring(obb_info_json(&*OBB_MODELS.lookup(model)?)?)
    };
    /// Finds the oriented boxes of the objects in a borrowed [`FoloImageView`].
    /// Free `*out_result` at most once with [`folo_obb_result_free`].
    ///
    /// # Safety
    /// - `image` must be as for [`folo_detector_predict_image`].
    /// - `options_json` must be NULL or a valid NUL-terminated UTF-8 C string.
    /// - `out_result` must be a valid, aligned, writable pointer to `*mut FoloObbResult`.
    fn folo_obb_predict_image(model: *const FoloObbModel, image: *const FoloImageView, options_json: *const c_char) -> (out_result: *mut *mut FoloObbResult) => {
        predict_task(&*OBB_MODELS.lookup(model)?, pixels(image), options_json, ObbOptions::parse, predict_obb)
    };
    /// Finds the oriented boxes of the objects in an image file on disk.
    /// Free `*out_result` at most once with [`folo_obb_result_free`].
    ///
    /// # Safety
    /// - `image_path` must be a valid NUL-terminated UTF-8 C string.
    /// - `options_json` must be NULL or a valid NUL-terminated UTF-8 C string.
    /// - `out_result` must be a valid, aligned, writable pointer to `*mut FoloObbResult`.
    fn folo_obb_predict_file(model: *const FoloObbModel, image_path: *const c_char, options_json: *const c_char) -> (out_result: *mut *mut FoloObbResult) => {
        predict_task(&*OBB_MODELS.lookup(model)?, image_file(image_path), options_json, ObbOptions::parse, predict_obb)
    };
    /// Loads a `.folo` semantic segmentation model for inference. Free with [`folo_semseg_free`].
    ///
    /// # Safety
    /// - `model_path` must be a valid NUL-terminated UTF-8 C string.
    /// - `options_json` must be NULL or a valid NUL-terminated UTF-8 C string.
    /// - `out_model` must be a valid, aligned, writable pointer to `*mut FoloSemsegModel`.
    fn folo_semseg_load(model_path: *const c_char, options_json: *const c_char) -> (out_model: *mut *mut FoloSemsegModel) => {
        load_task(&SEMSEG_MODELS, model_path, options_json)
    };
    /// Returns semantic segmentation model metadata as JSON. Free `*out_json` at most once with [`folo_string_free`].
    ///
    /// # Safety
    /// `out_json` must be a valid, aligned, writable pointer to `*mut c_char`.
    fn folo_semseg_info_json(model: *const FoloSemsegModel) -> (out_json: *mut *mut c_char) => {
        alloc_owned_cstring(semseg_info_json(&*SEMSEG_MODELS.lookup(model)?)?)
    };
    /// Gives every pixel of a borrowed [`FoloImageView`] a class.
    /// Free `*out_result` at most once with [`folo_semseg_result_free`].
    ///
    /// # Safety
    /// - `image` must be as for [`folo_detector_predict_image`].
    /// - `options_json` must be NULL or a valid NUL-terminated UTF-8 C string.
    /// - `out_result` must be a valid, aligned, writable pointer to `*mut FoloSemsegResult`.
    fn folo_semseg_predict_image(model: *const FoloSemsegModel, image: *const FoloImageView, options_json: *const c_char) -> (out_result: *mut *mut FoloSemsegResult) => {
        predict_task(&*SEMSEG_MODELS.lookup(model)?, pixels(image), options_json, MapOptions::parse, predict_semseg)
    };
    /// Gives every pixel of an image file on disk a class.
    /// Free `*out_result` at most once with [`folo_semseg_result_free`].
    ///
    /// # Safety
    /// - `image_path` must be a valid NUL-terminated UTF-8 C string.
    /// - `options_json` must be NULL or a valid NUL-terminated UTF-8 C string.
    /// - `out_result` must be a valid, aligned, writable pointer to `*mut FoloSemsegResult`.
    fn folo_semseg_predict_file(model: *const FoloSemsegModel, image_path: *const c_char, options_json: *const c_char) -> (out_result: *mut *mut FoloSemsegResult) => {
        predict_task(&*SEMSEG_MODELS.lookup(model)?, image_file(image_path), options_json, MapOptions::parse, predict_semseg)
    };
    /// Loads a `.folo` depth model for inference. Free with [`folo_depth_free`].
    ///
    /// # Safety
    /// - `model_path` must be a valid NUL-terminated UTF-8 C string.
    /// - `options_json` must be NULL or a valid NUL-terminated UTF-8 C string.
    /// - `out_model` must be a valid, aligned, writable pointer to `*mut FoloDepthModel`.
    fn folo_depth_load(model_path: *const c_char, options_json: *const c_char) -> (out_model: *mut *mut FoloDepthModel) => {
        load_task(&DEPTH_MODELS, model_path, options_json)
    };
    /// Returns depth model metadata as JSON. Free `*out_json` at most once with [`folo_string_free`].
    ///
    /// # Safety
    /// `out_json` must be a valid, aligned, writable pointer to `*mut c_char`.
    fn folo_depth_info_json(model: *const FoloDepthModel) -> (out_json: *mut *mut c_char) => {
        alloc_owned_cstring(depth_info_json(&*DEPTH_MODELS.lookup(model)?)?)
    };
    /// Measures how far away every pixel of a borrowed [`FoloImageView`] is.
    /// Free `*out_result` at most once with [`folo_depth_result_free`].
    ///
    /// # Safety
    /// - `image` must be as for [`folo_detector_predict_image`].
    /// - `options_json` must be NULL or a valid NUL-terminated UTF-8 C string.
    /// - `out_result` must be a valid, aligned, writable pointer to `*mut FoloDepthResult`.
    fn folo_depth_predict_image(model: *const FoloDepthModel, image: *const FoloImageView, options_json: *const c_char) -> (out_result: *mut *mut FoloDepthResult) => {
        predict_task(&*DEPTH_MODELS.lookup(model)?, pixels(image), options_json, MapOptions::parse, predict_depth)
    };
    /// Measures how far away every pixel of an image file on disk is.
    /// Free `*out_result` at most once with [`folo_depth_result_free`].
    ///
    /// # Safety
    /// - `image_path` must be a valid NUL-terminated UTF-8 C string.
    /// - `options_json` must be NULL or a valid NUL-terminated UTF-8 C string.
    /// - `out_result` must be a valid, aligned, writable pointer to `*mut FoloDepthResult`.
    fn folo_depth_predict_file(model: *const FoloDepthModel, image_path: *const c_char, options_json: *const c_char) -> (out_result: *mut *mut FoloDepthResult) => {
        predict_task(&*DEPTH_MODELS.lookup(model)?, image_file(image_path), options_json, MapOptions::parse, predict_depth)
    };
    /// Creates a ByteTrack multi-object tracker handle. Free with [`folo_tracker_free`].
    ///
    /// # Safety
    /// - `options_json` must be NULL or a valid NUL-terminated UTF-8 C string.
    /// - `out_tracker` must be a valid, aligned, writable pointer to `*mut FoloTracker`.
    fn folo_tracker_new(options_json: *const c_char) -> (out_tracker: *mut *mut FoloTracker) => {
        create_tracker(TrackerOptions::parse(read_opt_cstr(options_json, "options_json")?, TrackerKind::ByteTrack)?)
    };
    /// Creates a tracker of the [`FoloTrackerKind`] with the value `kind`. Free with [`folo_tracker_free`].
    ///
    /// # Safety
    /// - `options_json` must be NULL or a valid NUL-terminated UTF-8 C string.
    /// - `out_tracker` must be a valid, aligned, writable pointer to `*mut FoloTracker`.
    fn folo_tracker_new_kind(kind: i32, options_json: *const c_char) -> (out_tracker: *mut *mut FoloTracker) => {
        let kind = tracker_kind(kind)?;
        create_tracker(TrackerOptions::parse(read_opt_cstr(options_json, "options_json")?, kind)?)
    };
    /// Advances the tracker by one frame and returns active confirmed tracks.
    /// Free `*out_tracks` at most once with [`folo_track_list_free`].
    ///
    /// # Safety
    /// - If `num_detections > 0`, `detections` must be an aligned pointer to `num_detections` readable [`FoloDetection`]s.
    /// - `out_tracks` must be a valid, aligned, writable pointer to `*mut FoloTrackList`.
    fn folo_tracker_update(tracker: *mut FoloTracker, detections: *const FoloDetection, num_detections: usize) -> (out_tracks: *mut *mut FoloTrackList) => {
        let handle = TRACKERS.lookup(tracker)?;
        let slice = read_slice_checked(detections, num_detections, "detections", "num_detections", 0)?;
        update_tracker_handle(&handle, slice)
    };
    /// [`folo_tracker_update`] with the frame that the detections are from, for camera motion compensation and
    /// matching by appearance. `frame` may be NULL.
    /// Free `*out_tracks` at most once with [`folo_track_list_free`].
    ///
    /// # Safety
    /// - If `num_detections > 0`, `detections` must be an aligned pointer to `num_detections` readable [`FoloDetection`]s.
    /// - If non-null, `frame` must be as `image` for [`folo_detector_predict_image`].
    /// - `out_tracks` must be a valid, aligned, writable pointer to `*mut FoloTrackList`.
    fn folo_tracker_update_pixels(tracker: *mut FoloTracker, detections: *const FoloDetection, num_detections: usize, frame: *const FoloImageView) -> (out_tracks: *mut *mut FoloTrackList) => {
        let handle = TRACKERS.lookup(tracker)?;
        let slice = read_slice_checked(detections, num_detections, "detections", "num_detections", 0)?;
        if frame.is_null() {
            update_tracker_handle(&handle, slice)
        } else {
            update_tracker_pixels(&handle, slice, &*frame)
        }
    };
}

ffi_predict_packed! {
    /// Runs inference on a borrowed tightly-packed HWC RGB `u8` buffer (`rgb_len == width * height * 3`).
    /// Free `*out_prediction` at most once with [`folo_prediction_free`].
    ///
    /// # Safety
    /// - When non-null, `rgb_data` must hold `rgb_len` readable, initialized bytes that do not change during the call.
    /// - `options_json` must be NULL or a valid NUL-terminated UTF-8 C string.
    /// - `out_prediction` must be a valid, aligned, writable pointer to `*mut FoloPrediction`.
    fn folo_detector_predict_rgb(rgb_data, rgb_len, FoloPixelFormat::Rgb24);
    /// Runs inference on a borrowed tightly-packed HWC RGBA `u8` buffer (`rgba_len == width * height * 4`).
    /// Free `*out_prediction` at most once with [`folo_prediction_free`].
    ///
    /// # Safety
    /// - When non-null, `rgba_data` must hold `rgba_len` readable, initialized bytes that do not change during the call.
    /// - `options_json` must be NULL or a valid NUL-terminated UTF-8 C string.
    /// - `out_prediction` must be a valid, aligned, writable pointer to `*mut FoloPrediction`.
    fn folo_detector_predict_rgba(rgba_data, rgba_len, FoloPixelFormat::Rgba32);
}

/// Notes that `frames` camera frames passed without a detection, such as frames that had to be dropped. The next update
/// moves and ages every track by them too. Calls add up until then. A negative number is an error and changes nothing.
///
/// # Safety
/// `tracker` must be an opaque handle returned by [`folo_tracker_new`] or [`folo_tracker_new_kind`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn folo_tracker_skip_frames(tracker: *mut FoloTracker, frames: i32) -> i32 {
    ffi_guard(|| skip_tracker_frames(tracker, frames))
}

/// Resets all tracker state and frame/ID counters.
///
/// # Safety
/// `tracker` must be an opaque handle returned by [`folo_tracker_new`] or [`folo_tracker_new_kind`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn folo_tracker_reset(tracker: *mut FoloTracker) -> i32 {
    ffi_guard(|| reset_tracker(tracker))
}

/// Exports a `.folo` checkpoint to `"folo"`, `"folo-f16"`, `"weights"`, or `"onnx"`,
/// preserving `folo.coco_fit` compatibility metadata on `.folo` outputs.
///
/// `out_json` is optional (may be NULL). When non-NULL, free `*out_json` at most once with [`folo_string_free`].
///
/// # Safety
/// - `model_path`, `format`, and `output_path` must be valid NUL-terminated UTF-8 C strings.
/// - `options_json` must be NULL or a valid NUL-terminated UTF-8 C string.
/// - If non-null, `out_json` must be a valid, aligned, writable pointer to `*mut c_char`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn folo_export(
    model_path: *const c_char,
    format: *const c_char,
    output_path: *const c_char,
    options_json: *const c_char,
    out_json: *mut *mut c_char,
) -> i32 {
    ffi_guard(|| {
        if !out_json.is_null() {
            // SAFETY: Caller guarantees `out_json` is writable when non-null.
            unsafe { *out_json = std::ptr::null_mut() };
        }
        // SAFETY: Caller guarantees readable NUL-terminated strings when non-null.
        let model_str = unsafe { read_cstr(model_path, "model_path")? };
        let format_str = unsafe { read_cstr(format, "format")? };
        let output_str = unsafe { read_cstr(output_path, "output_path")? };
        let opts = ExportOptions::parse(unsafe { read_opt_cstr(options_json, "options_json")? })?;
        let summary = export_model(Path::new(model_str), format_str, Path::new(output_str), &opts)?;
        if !out_json.is_null() {
            // SAFETY: Validated non-null above.
            unsafe { *out_json = alloc_owned_cstring(summary)? };
        }
        Ok(())
    })
}
