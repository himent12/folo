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
mod options;
mod tracker;
mod types;

use std::ffi::{CStr, c_char};
use std::path::Path;
use std::sync::Arc;

use crate::detector::{
    DETECTORS, DetectorHandle, detector_info_json, load_detector, predict_batch_files, predict_batch_owned,
    predict_file, predict_image_owned, profile_detector_handle, validate_profile_options,
};
use crate::device::devices_report;
use crate::error::{
    FfiError, FfiResult, alloc_owned_cstring, clear_last_error, ffi_free_guard, ffi_guard, ffi_out,
    free_owned_cstring, last_error_code_ptr, last_error_ptr, read_cstr, read_cstr_lazy, read_opt_cstr,
    to_json,
};
use crate::export::export_model;
use crate::options::{ExportOptions, LoadOptions, PredictOptions, ProfileOptions, TrackerOptions};
use crate::tracker::{TRACKERS, create_tracker, reset_tracker, update_tracker_handle};
use crate::types::{free_batch_prediction, free_prediction, free_track_list, image_from_view};

pub use crate::error::FoloStatus;
pub use crate::types::{
    FoloBatchPrediction, FoloDetection, FoloDetector, FoloImageView, FoloPrediction, FoloTiming,
    FoloTrackList, FoloTrackedDetection, FoloTracker,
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
    if ptr.is_null() {
        return Err(FfiError::null_ptr(ptr_name));
    }
    if count.checked_mul(size_of::<I>().max(min_elem)).is_none_or(|b| b > isize::MAX as usize) {
        return Err(FfiError::invalid_config(format!("{count_label} {count} exceeds platform limit")));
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

unsafe fn profile_with(
    detector: *const FoloDetector,
    image_path: *const c_char,
    options_json: *const c_char,
    out_json: *mut *mut c_char,
    fallback: impl FnOnce() -> FfiResult<Option<folo_data::Image>>,
) -> i32 {
    let profile = || {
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
    };
    // SAFETY: The caller guarantees a writable output slot when non-null.
    unsafe { ffi_out(out_json, "out_json", profile) }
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
    ($($(#[$m:meta])* fn $name:ident($data:ident, $len:ident, $ch:expr);)*) => {$(
        $(#[$m])*
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $name(
            detector: *const FoloDetector, $data: *const u8, $len: usize, width: u32, height: u32,
            options_json: *const c_char, out_prediction: *mut *mut FoloPrediction,
        ) -> i32 {
            let view = FoloImageView::packed($data, $len, width, height, $ch);
            // SAFETY: The view lives through the call. Data, options and output follow the caller's contract.
            unsafe { folo_detector_predict_image(detector, &view, options_json, out_prediction) }
        }
    )*};
}

/// Returns [`FOLO_ABI_VERSION`].
#[unsafe(no_mangle)]
pub extern "C" fn folo_abi_version() -> u32 {
    FOLO_ABI_VERSION
}

/// Returns a borrowed, static NUL-terminated UTF-8 library version string (do not free).
#[unsafe(no_mangle)]
pub extern "C" fn folo_version() -> *const c_char {
    VERSION_CSTR.as_ptr()
}

/// Returns a borrowed pointer to the thread-local error message from the last failed call,
/// or NULL if the last call succeeded. Valid until the next non-free FOLO call on the current thread.
#[unsafe(no_mangle)]
pub extern "C" fn folo_last_error() -> *const c_char {
    last_error_ptr()
}

/// Returns a borrowed pointer to the thread-local snake_case error code from the last failed call,
/// or NULL if the last call succeeded.
#[unsafe(no_mangle)]
pub extern "C" fn folo_last_error_code() -> *const c_char {
    last_error_code_ptr()
}

/// Clears the thread-local error state on the current thread.
#[unsafe(no_mangle)]
pub extern "C" fn folo_clear_error() {
    clear_last_error();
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
    /// `tracker` must be NULL or an opaque handle returned by [`folo_tracker_new`].
    fn folo_tracker_free(tracker: *mut FoloTracker) => TRACKERS.remove(tracker);
    /// Frees a [`FoloTrackList`]. Safe on NULL; non-null pointers must be freed at most once.
    ///
    /// # Safety
    /// `list` must be NULL or a live pointer returned by [`folo_tracker_update`].
    fn folo_track_list_free(list: *mut FoloTrackList) => unsafe { free_track_list(list) };
}

/// Enumerates available compute devices (CPU + physical wgpu GPUs) as JSON.
/// Free `*out_json` at most once with [`folo_string_free`].
///
/// # Safety
/// `out_json` must be a valid, aligned, writable pointer to `*mut c_char`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn folo_devices_json(out_json: *mut *mut c_char) -> i32 {
    // SAFETY: The caller guarantees a writable output slot when non-null.
    unsafe { ffi_out(out_json, "out_json", || alloc_owned_cstring(to_json(&devices_report())?)) }
}

/// Loads a v1 (`folo-*`) or v2 (`folo2-*`) `.folo` checkpoint for inference.
///
/// # Safety
/// - `model_path` must be a valid NUL-terminated UTF-8 C string.
/// - `options_json` must be NULL or a valid NUL-terminated UTF-8 C string.
/// - `out_detector` must be a valid, aligned, writable pointer to `*mut FoloDetector`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn folo_detector_load(
    model_path: *const c_char,
    options_json: *const c_char,
    out_detector: *mut *mut FoloDetector,
) -> i32 {
    // SAFETY: Caller guarantees readable NUL-terminated strings and writable output slot when non-null.
    unsafe {
        ffi_out(out_detector, "out_detector", || {
            let path_str = read_cstr(model_path, "model_path")?;
            let opts = LoadOptions::parse(read_opt_cstr(options_json, "options_json")?)?;
            DETECTORS.insert(load_detector(Path::new(path_str), &opts)?)
        })
    }
}

/// Returns loaded detector metadata as JSON. Free `*out_json` at most once with [`folo_string_free`].
///
/// # Safety
/// `out_json` must be a valid, aligned, writable pointer to `*mut c_char`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn folo_detector_info_json(
    detector: *const FoloDetector,
    out_json: *mut *mut c_char,
) -> i32 {
    // SAFETY: The caller guarantees a writable output slot when non-null.
    unsafe {
        ffi_out(out_json, "out_json", || {
            let h = DETECTORS.lookup(detector)?;
            alloc_owned_cstring(detector_info_json(&h)?)
        })
    }
}

/// Runs inference on an image file on disk. Free `*out_prediction` at most once with [`folo_prediction_free`].
///
/// # Safety
/// - `image_path` must be a valid NUL-terminated UTF-8 C string.
/// - `options_json` must be NULL or a valid NUL-terminated UTF-8 C string.
/// - `out_prediction` must be a valid, aligned, writable pointer to `*mut FoloPrediction`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn folo_detector_predict_file(
    detector: *const FoloDetector,
    image_path: *const c_char,
    options_json: *const c_char,
    out_prediction: *mut *mut FoloPrediction,
) -> i32 {
    // SAFETY: Caller guarantees readable strings and writable output slot when non-null.
    unsafe {
        ffi_out(out_prediction, "out_prediction", || {
            let handle = DETECTORS.lookup(detector)?;
            let path_str = read_cstr(image_path, "image_path")?;
            let opts = PredictOptions::parse(read_opt_cstr(options_json, "options_json")?)?;
            predict_file(&handle, Path::new(path_str), &opts)
        })
    }
}

ffi_predict_packed! {
    /// Runs inference on a borrowed tightly-packed HWC RGB `u8` buffer (`rgb_len == width * height * 3`).
    /// Free `*out_prediction` at most once with [`folo_prediction_free`].
    ///
    /// # Safety
    /// - `rgb_data` must be readable for `rgb_len` bytes when non-null.
    /// - `options_json` must be NULL or a valid NUL-terminated UTF-8 C string.
    /// - `out_prediction` must be a valid, aligned, writable pointer to `*mut FoloPrediction`.
    fn folo_detector_predict_rgb(rgb_data, rgb_len, 3);
    /// Runs inference on a borrowed tightly-packed HWC RGBA `u8` buffer (`rgba_len == width * height * 4`).
    /// Free `*out_prediction` at most once with [`folo_prediction_free`].
    ///
    /// # Safety
    /// - `rgba_data` must be readable for `rgba_len` bytes when non-null.
    /// - `options_json` must be NULL or a valid NUL-terminated UTF-8 C string.
    /// - `out_prediction` must be a valid, aligned, writable pointer to `*mut FoloPrediction`.
    fn folo_detector_predict_rgba(rgba_data, rgba_len, 4);
}

/// Runs inference on a borrowed [`FoloImageView`] (RGB or RGBA, optional row stride).
/// Free `*out_prediction` at most once with [`folo_prediction_free`].
///
/// # Safety
/// - `image` must be a valid, aligned pointer to a [`FoloImageView`] whose `data` is readable for `data_len` bytes.
/// - `options_json` must be NULL or a valid NUL-terminated UTF-8 C string.
/// - `out_prediction` must be a valid, aligned, writable pointer to `*mut FoloPrediction`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn folo_detector_predict_image(
    detector: *const FoloDetector,
    image: *const FoloImageView,
    options_json: *const c_char,
    out_prediction: *mut *mut FoloPrediction,
) -> i32 {
    // SAFETY: Caller guarantees valid `image` view, readable `options_json`, and writable output slot.
    unsafe {
        ffi_out(out_prediction, "out_prediction", || {
            let handle = DETECTORS.lookup(detector)?;
            if image.is_null() {
                return Err(FfiError::null_ptr("image"));
            }
            let opts = PredictOptions::parse(read_opt_cstr(options_json, "options_json")?)?;
            predict_image_owned(&handle, &image_from_view(&*image)?, &opts, 0.0)
        })
    }
}

/// Runs batched inference on `count` image file paths. Free `*out_batch` at most once with [`folo_batch_prediction_free`].
///
/// # Safety
/// - If `count > 0`, `image_paths` must be an aligned pointer to `count` valid NUL-terminated UTF-8 C strings.
/// - `options_json` must be NULL or a valid NUL-terminated UTF-8 C string.
/// - `out_batch` must be a valid, aligned, writable pointer to `*mut FoloBatchPrediction`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn folo_detector_predict_batch_files(
    detector: *const FoloDetector,
    image_paths: *const *const c_char,
    count: usize,
    options_json: *const c_char,
    out_batch: *mut *mut FoloBatchPrediction,
) -> i32 {
    // SAFETY: Caller guarantees readable `options_json`, `count` C-string pointers, and writable output slot.
    unsafe {
        ffi_out(out_batch, "out_batch", || {
            let (handle, opts) = predict_context(detector, options_json)?;
            let (raw_ptrs, mut paths) =
                read_batch_and_reserve::<*const c_char, &Path>(image_paths, count, "image_paths")?;
            for (idx, &p) in raw_ptrs.iter().enumerate() {
                paths.push(Path::new(read_cstr_lazy(p, || format!("image_paths[{idx}]"))?));
            }
            predict_batch_files(&handle, &paths, &opts)
        })
    }
}

/// Runs batched inference on `count` borrowed [`FoloImageView`] buffers (RGB or RGBA, optional stride).
/// Free `*out_batch` at most once with [`folo_batch_prediction_free`].
///
/// # Safety
/// - If `count > 0`, `images` must be an aligned pointer to `count` valid [`FoloImageView`] structs.
/// - `options_json` must be NULL or a valid NUL-terminated UTF-8 C string.
/// - `out_batch` must be a valid, aligned, writable pointer to `*mut FoloBatchPrediction`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn folo_detector_predict_batch_rgb(
    detector: *const FoloDetector,
    images: *const FoloImageView,
    count: usize,
    options_json: *const c_char,
    out_batch: *mut *mut FoloBatchPrediction,
) -> i32 {
    // SAFETY: Caller guarantees readable `options_json`, `count` valid views, and writable output slot.
    unsafe {
        ffi_out(out_batch, "out_batch", || {
            let (handle, opts) = predict_context(detector, options_json)?;
            let (views, mut owned) =
                read_batch_and_reserve::<FoloImageView, folo_data::Image>(images, count, "images")?;
            for view in views {
                owned.push(image_from_view(view)?);
            }
            predict_batch_owned(&handle, &owned, &opts, 0.0)
        })
    }
}

/// Profiles `fast`, `balanced`, and `accurate` presets on the detector's live device and weights.
/// Pass `image_path == NULL` (or `""`) to use FOLO's deterministic synthetic probe image.
/// Free `*out_json` at most once with [`folo_string_free`].
///
/// # Safety
/// - `image_path` must be NULL or a valid NUL-terminated UTF-8 C string.
/// - `options_json` must be NULL or a valid NUL-terminated UTF-8 C string.
/// - `out_json` must be a valid, aligned, writable pointer to `*mut c_char`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn folo_detector_profile_file(
    detector: *const FoloDetector,
    image_path: *const c_char,
    options_json: *const c_char,
    out_json: *mut *mut c_char,
) -> i32 {
    // SAFETY: Caller guarantees readable strings and writable output slot when non-null.
    unsafe { profile_with(detector, image_path, options_json, out_json, || Ok(None)) }
}

/// Profiles `fast`, `balanced`, and `accurate` presets using a borrowed RGB probe buffer
/// (or FOLO's deterministic synthetic probe when `rgb_data == NULL && rgb_len == 0 && width == 0 && height == 0`).
/// Free `*out_json` at most once with [`folo_string_free`].
///
/// # Safety
/// - When non-null, `rgb_data` must be readable for `rgb_len` bytes.
/// - `options_json` must be NULL or a valid NUL-terminated UTF-8 C string.
/// - `out_json` must be a valid, aligned, writable pointer to `*mut c_char`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn folo_detector_profile_rgb(
    detector: *const FoloDetector,
    rgb_data: *const u8,
    rgb_len: usize,
    width: u32,
    height: u32,
    options_json: *const c_char,
    out_json: *mut *mut c_char,
) -> i32 {
    // SAFETY: Caller guarantees readable buffer/strings and writable output slot when non-null.
    unsafe {
        profile_with(detector, std::ptr::null(), options_json, out_json, || {
            if rgb_data.is_null() && rgb_len == 0 && width == 0 && height == 0 {
                Ok(None)
            } else {
                Ok(Some(image_from_view(&FoloImageView::packed(rgb_data, rgb_len, width, height, 3))?))
            }
        })
    }
}

/// Creates a ByteTrack multi-object tracker handle. Free with [`folo_tracker_free`].
///
/// # Safety
/// - `options_json` must be NULL or a valid NUL-terminated UTF-8 C string.
/// - `out_tracker` must be a valid, aligned, writable pointer to `*mut FoloTracker`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn folo_tracker_new(
    options_json: *const c_char,
    out_tracker: *mut *mut FoloTracker,
) -> i32 {
    // SAFETY: Caller guarantees readable string and writable output slot when non-null.
    unsafe {
        ffi_out(out_tracker, "out_tracker", || {
            create_tracker(TrackerOptions::parse(read_opt_cstr(options_json, "options_json")?)?)
        })
    }
}

/// Advances the tracker by one frame and returns active confirmed tracks.
/// Free `*out_tracks` at most once with [`folo_track_list_free`].
///
/// # Safety
/// - If `num_detections > 0`, `detections` must be an aligned pointer to `num_detections` readable [`FoloDetection`]s.
/// - `out_tracks` must be a valid, aligned, writable pointer to `*mut FoloTrackList`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn folo_tracker_update(
    tracker: *mut FoloTracker,
    detections: *const FoloDetection,
    num_detections: usize,
    out_tracks: *mut *mut FoloTrackList,
) -> i32 {
    // SAFETY: Caller guarantees readable elements when non-zero and writable output slot.
    unsafe {
        ffi_out(out_tracks, "out_tracks", || {
            let handle = TRACKERS.lookup(tracker)?;
            let slice = read_slice_checked(detections, num_detections, "detections", "num_detections", 0)?;
            update_tracker_handle(&handle, slice)
        })
    }
}

/// Resets all tracker state and frame/ID counters.
///
/// # Safety
/// `tracker` must be an opaque handle returned by [`folo_tracker_new`].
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
