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

use crate::detector::{
    detector_info_json, insert_detector, load_detector, lookup_detector, predict_batch_files,
    predict_batch_owned, predict_file, predict_image_owned, profile_detector_handle, remove_detector,
    validate_profile_options,
};
use crate::device::devices_report;
use crate::error::{
    FfiError, alloc_owned_cstring, clear_last_error, ffi_free_guard, ffi_guard, free_owned_cstring,
    init_out_ptr, last_error_code_ptr, last_error_ptr, read_cstr, read_opt_cstr,
};
use crate::export::export_model;
use crate::options::{ExportOptions, LoadOptions, PredictOptions, ProfileOptions, TrackerOptions};
use crate::tracker::{create_tracker, lookup_tracker, remove_tracker, reset_tracker, update_tracker_handle};
use crate::types::{
    free_batch_prediction, free_prediction, free_track_list, image_from_rgb, image_from_rgba, image_from_view,
};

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

fn validate_and_reserve<I, E>(count: usize, ptr_is_null: bool, ptr_name: &str) -> Result<Vec<E>, FfiError> {
    if count == 0 {
        return Ok(Vec::new());
    }
    if ptr_is_null {
        return Err(FfiError::null_ptr(ptr_name));
    }
    let max_elem = size_of::<I>().max(size_of::<E>());
    if count.checked_mul(max_elem).is_none_or(|b| b > isize::MAX as usize) {
        return Err(FfiError::invalid_config(format!("batch count {count} exceeds platform limit")));
    }
    let mut vec = Vec::new();
    vec.try_reserve_exact(count).map_err(|_| {
        FfiError::invalid_config(format!("batch count {count} cannot be allocated on this machine"))
    })?;
    Ok(vec)
}

/* -------------------------------------------------------------------------- */
/* Version, diagnostics, and heap string cleanup                              */
/* -------------------------------------------------------------------------- */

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

/// Frees a heap-allocated string returned through an `out_json` parameter.
/// Safe on NULL; non-null pointers must be freed at most once. Does not modify `folo_last_error()`.
///
/// # Safety
/// `s` must be NULL or a live pointer previously returned via an `out_json` output parameter of this library.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn folo_string_free(s: *mut c_char) {
    // SAFETY: Caller guarantees `s` is NULL or a live string from `out_json`.
    ffi_free_guard(|| unsafe { free_owned_cstring(s) });
}

/* -------------------------------------------------------------------------- */
/* Devices                                                                    */
/* -------------------------------------------------------------------------- */

/// Enumerates available compute devices (CPU + physical wgpu GPUs) as JSON.
/// Free `*out_json` at most once with [`folo_string_free`].
///
/// # Safety
/// `out_json` must be a valid, aligned, writable pointer to `*mut c_char`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn folo_devices_json(out_json: *mut *mut c_char) -> i32 {
    ffi_guard(|| {
        // SAFETY: Caller contract guarantees `out_json` is valid when non-null.
        unsafe { init_out_ptr(out_json, "out_json")? };
        let report = devices_report();
        let json = serde_json::to_string(&report)
            .map_err(|e| FfiError::internal(format!("JSON serialization failed: {e}")))?;
        let ptr = alloc_owned_cstring(json)?;
        // SAFETY: Validated non-null above.
        unsafe { *out_json = ptr };
        Ok(())
    })
}

/* -------------------------------------------------------------------------- */
/* Detector lifecycle, inference, and hardware profiling                      */
/* -------------------------------------------------------------------------- */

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
    ffi_guard(|| {
        // SAFETY: Validated non-null inside helper.
        unsafe { init_out_ptr(out_detector, "out_detector")? };
        // SAFETY: Caller guarantees readable NUL-terminated strings when non-null.
        let path_str = unsafe { read_cstr(model_path, "model_path")? };
        let opts_str = unsafe { read_opt_cstr(options_json, "options_json")? };
        let opts = LoadOptions::parse(opts_str)?;
        let handle = load_detector(Path::new(path_str), &opts)?;
        let raw = insert_detector(handle)?;
        // SAFETY: `out_detector` validated non-null above.
        unsafe { *out_detector = raw };
        Ok(())
    })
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
    ffi_guard(|| {
        // SAFETY: Validated non-null inside helper.
        unsafe { init_out_ptr(out_json, "out_json")? };
        let handle = lookup_detector(detector)?;
        let json = detector_info_json(&handle)?;
        let ptr = alloc_owned_cstring(json)?;
        // SAFETY: `out_json` validated non-null above.
        unsafe { *out_json = ptr };
        Ok(())
    })
}

/// Frees a [`FoloDetector`] handle. Safe on NULL and double-free safe (monotonic handle registry).
///
/// # Safety
/// `detector` must be NULL or an opaque handle returned by [`folo_detector_load`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn folo_detector_free(detector: *mut FoloDetector) {
    ffi_free_guard(|| remove_detector(detector));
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
    ffi_guard(|| {
        // SAFETY: Validated non-null inside helper.
        unsafe { init_out_ptr(out_prediction, "out_prediction")? };
        let handle = lookup_detector(detector)?;
        // SAFETY: Caller guarantees readable NUL-terminated strings when non-null.
        let path_str = unsafe { read_cstr(image_path, "image_path")? };
        let opts_str = unsafe { read_opt_cstr(options_json, "options_json")? };
        let opts = PredictOptions::parse(opts_str)?;
        let pred = predict_file(&handle, Path::new(path_str), &opts)?;
        // SAFETY: `out_prediction` validated non-null above.
        unsafe { *out_prediction = pred };
        Ok(())
    })
}

/// Runs inference on a borrowed tightly-packed HWC RGB `u8` buffer (`rgb_len == width * height * 3`).
/// Free `*out_prediction` at most once with [`folo_prediction_free`].
///
/// # Safety
/// - `rgb_data` must be readable for `rgb_len` bytes when non-null.
/// - `options_json` must be NULL or a valid NUL-terminated UTF-8 C string.
/// - `out_prediction` must be a valid, aligned, writable pointer to `*mut FoloPrediction`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn folo_detector_predict_rgb(
    detector: *const FoloDetector,
    rgb_data: *const u8,
    rgb_len: usize,
    width: u32,
    height: u32,
    options_json: *const c_char,
    out_prediction: *mut *mut FoloPrediction,
) -> i32 {
    ffi_guard(|| {
        // SAFETY: Validated non-null inside helper.
        unsafe { init_out_ptr(out_prediction, "out_prediction")? };
        let handle = lookup_detector(detector)?;
        // SAFETY: Caller guarantees readable string and byte slice when non-null.
        let opts_str = unsafe { read_opt_cstr(options_json, "options_json")? };
        let opts = PredictOptions::parse(opts_str)?;
        let img = unsafe { image_from_rgb(rgb_data, rgb_len, width, height)? };
        let pred = predict_image_owned(&handle, &img, &opts, 0.0)?;
        // SAFETY: `out_prediction` validated non-null above.
        unsafe { *out_prediction = pred };
        Ok(())
    })
}

/// Runs inference on a borrowed tightly-packed HWC RGBA `u8` buffer (`rgba_len == width * height * 4`).
/// Free `*out_prediction` at most once with [`folo_prediction_free`].
///
/// # Safety
/// - `rgba_data` must be readable for `rgba_len` bytes when non-null.
/// - `options_json` must be NULL or a valid NUL-terminated UTF-8 C string.
/// - `out_prediction` must be a valid, aligned, writable pointer to `*mut FoloPrediction`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn folo_detector_predict_rgba(
    detector: *const FoloDetector,
    rgba_data: *const u8,
    rgba_len: usize,
    width: u32,
    height: u32,
    options_json: *const c_char,
    out_prediction: *mut *mut FoloPrediction,
) -> i32 {
    ffi_guard(|| {
        // SAFETY: Validated non-null inside helper.
        unsafe { init_out_ptr(out_prediction, "out_prediction")? };
        let handle = lookup_detector(detector)?;
        // SAFETY: Caller guarantees readable string and byte slice when non-null.
        let opts_str = unsafe { read_opt_cstr(options_json, "options_json")? };
        let opts = PredictOptions::parse(opts_str)?;
        let img = unsafe { image_from_rgba(rgba_data, rgba_len, width, height)? };
        let pred = predict_image_owned(&handle, &img, &opts, 0.0)?;
        // SAFETY: `out_prediction` validated non-null above.
        unsafe { *out_prediction = pred };
        Ok(())
    })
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
    ffi_guard(|| {
        // SAFETY: Validated non-null inside helper.
        unsafe { init_out_ptr(out_prediction, "out_prediction")? };
        let handle = lookup_detector(detector)?;
        if image.is_null() {
            return Err(FfiError::null_ptr("image"));
        }
        // SAFETY: Caller guarantees aligned, valid `image` view and readable `options_json`.
        let opts_str = unsafe { read_opt_cstr(options_json, "options_json")? };
        let opts = PredictOptions::parse(opts_str)?;
        let view = unsafe { &*image };
        let img = unsafe { image_from_view(view)? };
        let pred = predict_image_owned(&handle, &img, &opts, 0.0)?;
        // SAFETY: `out_prediction` validated non-null above.
        unsafe { *out_prediction = pred };
        Ok(())
    })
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
    ffi_guard(|| {
        // SAFETY: Validated non-null inside helper.
        unsafe { init_out_ptr(out_batch, "out_batch")? };
        let handle = lookup_detector(detector)?;
        // SAFETY: Caller guarantees readable `options_json` when non-null.
        let opts_str = unsafe { read_opt_cstr(options_json, "options_json")? };
        let opts = PredictOptions::parse(opts_str)?;

        let mut path_strs: Vec<&Path> =
            validate_and_reserve::<*const c_char, &Path>(count, image_paths.is_null(), "image_paths")?;
        if count > 0 {
            // SAFETY: Non-null, bounded, and reserved above; caller guarantees `count` aligned readable pointers.
            let raw_ptrs = unsafe { std::slice::from_raw_parts(image_paths, count) };
            for (idx, &p) in raw_ptrs.iter().enumerate() {
                let label = format!("image_paths[{idx}]");
                // SAFETY: Caller guarantees valid NUL-terminated C strings.
                let s = unsafe { read_cstr(p, &label)? };
                path_strs.push(Path::new(s));
            }
        }

        let batch = predict_batch_files(&handle, &path_strs, &opts)?;
        // SAFETY: `out_batch` validated non-null above.
        unsafe { *out_batch = batch };
        Ok(())
    })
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
    ffi_guard(|| {
        // SAFETY: Validated non-null inside helper.
        unsafe { init_out_ptr(out_batch, "out_batch")? };
        let handle = lookup_detector(detector)?;
        // SAFETY: Caller guarantees readable `options_json` when non-null.
        let opts_str = unsafe { read_opt_cstr(options_json, "options_json")? };
        let opts = PredictOptions::parse(opts_str)?;

        let mut owned: Vec<folo_data::Image> =
            validate_and_reserve::<FoloImageView, folo_data::Image>(count, images.is_null(), "images")?;
        if count > 0 {
            // SAFETY: Non-null, bounded, and reserved above; caller guarantees `count` aligned valid views.
            let views = unsafe { std::slice::from_raw_parts(images, count) };
            for view in views {
                // SAFETY: Caller guarantees each view's `data` is readable for `data_len` bytes.
                owned.push(unsafe { image_from_view(view)? });
            }
        }

        let batch = predict_batch_owned(&handle, &owned, &opts, 0.0)?;
        // SAFETY: `out_batch` validated non-null above.
        unsafe { *out_batch = batch };
        Ok(())
    })
}

/// Frees a [`FoloPrediction`]. Safe on NULL; non-null pointers must be freed at most once.
///
/// # Safety
/// `prediction` must be NULL or a live pointer returned by a `folo_detector_predict_*` function.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn folo_prediction_free(prediction: *mut FoloPrediction) {
    // SAFETY: Caller guarantees `prediction` is NULL or live.
    ffi_free_guard(|| unsafe { free_prediction(prediction) });
}

/// Frees a [`FoloBatchPrediction`] and all owned [`FoloPrediction`] items.
/// Safe on NULL; non-null pointers must be freed at most once.
///
/// # Safety
/// `batch` must be NULL or a live pointer returned by `folo_detector_predict_batch_*`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn folo_batch_prediction_free(batch: *mut FoloBatchPrediction) {
    // SAFETY: Caller guarantees `batch` is NULL or live.
    ffi_free_guard(|| unsafe { free_batch_prediction(batch) });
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
    ffi_guard(|| {
        // SAFETY: Validated non-null inside helper.
        unsafe { init_out_ptr(out_json, "out_json")? };
        let handle = lookup_detector(detector)?;
        // SAFETY: Caller guarantees readable strings when non-null.
        let path_opt = unsafe { read_opt_cstr(image_path, "image_path")? };
        let opts_str = unsafe { read_opt_cstr(options_json, "options_json")? };
        let opts = ProfileOptions::parse(opts_str)?;
        // Validate profiling options against checkpoint capabilities before touching disk.
        validate_profile_options(&handle, &opts)?;
        let probe = match path_opt {
            Some(p) => Some(folo_data::read_image(Path::new(p)).map_err(FfiError::from_data)?),
            None => None,
        };
        let json = profile_detector_handle(&handle, probe.as_ref(), &opts)?;
        let ptr = alloc_owned_cstring(json)?;
        // SAFETY: `out_json` validated non-null above.
        unsafe { *out_json = ptr };
        Ok(())
    })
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
    ffi_guard(|| {
        // SAFETY: Validated non-null inside helper.
        unsafe { init_out_ptr(out_json, "out_json")? };
        let handle = lookup_detector(detector)?;
        // SAFETY: Caller guarantees readable string when non-null.
        let opts_str = unsafe { read_opt_cstr(options_json, "options_json")? };
        let opts = ProfileOptions::parse(opts_str)?;
        validate_profile_options(&handle, &opts)?;
        let probe = if rgb_data.is_null() && rgb_len == 0 && width == 0 && height == 0 {
            None
        } else {
            // SAFETY: Caller guarantees `rgb_data` is readable for `rgb_len` bytes when non-null.
            Some(unsafe { image_from_rgb(rgb_data, rgb_len, width, height)? })
        };
        let json = profile_detector_handle(&handle, probe.as_ref(), &opts)?;
        let ptr = alloc_owned_cstring(json)?;
        // SAFETY: `out_json` validated non-null above.
        unsafe { *out_json = ptr };
        Ok(())
    })
}

/* -------------------------------------------------------------------------- */
/* ByteTrack multi-object tracker                                             */
/* -------------------------------------------------------------------------- */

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
    ffi_guard(|| {
        // SAFETY: Validated non-null inside helper.
        unsafe { init_out_ptr(out_tracker, "out_tracker")? };
        // SAFETY: Caller guarantees readable string when non-null.
        let opts_str = unsafe { read_opt_cstr(options_json, "options_json")? };
        let cfg = TrackerOptions::parse(opts_str)?;
        let ptr = create_tracker(cfg)?;
        // SAFETY: `out_tracker` validated non-null above.
        unsafe { *out_tracker = ptr };
        Ok(())
    })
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
    ffi_guard(|| {
        // SAFETY: Validated non-null inside helper.
        unsafe { init_out_ptr(out_tracks, "out_tracks")? };
        // Validate handle before inspecting detection pointers (consistent with folo_detector_*).
        let handle = lookup_tracker(tracker)?;
        let slice = if num_detections == 0 {
            &[][..]
        } else {
            if detections.is_null() {
                return Err(FfiError::null_ptr("detections"));
            }
            if num_detections.checked_mul(size_of::<FoloDetection>()).is_none_or(|b| b > isize::MAX as usize)
            {
                return Err(FfiError::invalid_config(format!(
                    "num_detections {num_detections} exceeds platform limit"
                )));
            }
            // SAFETY: Non-null and bounded above; caller guarantees aligned readable elements.
            unsafe { std::slice::from_raw_parts(detections, num_detections) }
        };
        let list = update_tracker_handle(&handle, slice)?;
        // SAFETY: `out_tracks` validated non-null above.
        unsafe { *out_tracks = list };
        Ok(())
    })
}

/// Resets all tracker state and frame/ID counters.
///
/// # Safety
/// `tracker` must be an opaque handle returned by [`folo_tracker_new`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn folo_tracker_reset(tracker: *mut FoloTracker) -> i32 {
    ffi_guard(|| reset_tracker(tracker))
}

/// Frees a [`FoloTracker`] handle. Safe on NULL and double-free safe (monotonic handle registry).
///
/// # Safety
/// `tracker` must be NULL or an opaque handle returned by [`folo_tracker_new`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn folo_tracker_free(tracker: *mut FoloTracker) {
    ffi_free_guard(|| remove_tracker(tracker));
}

/// Frees a [`FoloTrackList`]. Safe on NULL; non-null pointers must be freed at most once.
///
/// # Safety
/// `list` must be NULL or a live pointer returned by [`folo_tracker_update`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn folo_track_list_free(list: *mut FoloTrackList) {
    // SAFETY: Caller guarantees `list` is NULL or live.
    ffi_free_guard(|| unsafe { free_track_list(list) });
}

/* -------------------------------------------------------------------------- */
/* Model export                                                               */
/* -------------------------------------------------------------------------- */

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
        let opts_str = unsafe { read_opt_cstr(options_json, "options_json")? };
        let opts = ExportOptions::parse(opts_str)?;
        let summary = export_model(Path::new(model_str), format_str, Path::new(output_str), &opts)?;
        if !out_json.is_null() {
            let ptr = alloc_owned_cstring(summary)?;
            // SAFETY: Validated non-null above.
            unsafe { *out_json = ptr };
        }
        Ok(())
    })
}
