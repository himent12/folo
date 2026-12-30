/*
 * FOLO Native C ABI Header (folo-ffi)
 *
 * Versioned, panic-safe C99/C++ interface to FOLO's Rust object detection,
 * hardware preset profiling, ByteTrack multi-object tracking, and model export
 * engine.
 *
 * Conventions:
 * - Every function returning int32_t returns FOLO_OK (0) on success and a
 *   positive FoloStatus code on failure.
 * - On failure, folo_last_error() returns a thread-local UTF-8 message and
 *   folo_last_error_code() returns a stable snake_case code string (both
 *   borrowed; do not free; invalidated by the next non-free FOLO call on the
 *   same thread).
 * - Output pointer parameters (`out_*`) are always set to NULL on failure.
 * - Opaque handle cleanup (`folo_detector_free`, `folo_tracker_free`) is safe
 *   on NULL, double-free, and subsequent use-after-free (returns
 *   FOLO_ERR_INVALID_HANDLE).
 * - Heap-allocated result pointers (`char*`, `FoloPrediction*`,
 *   `FoloBatchPrediction*`, `FoloTrackList*`) are NULL-safe and must be freed
 *   at most once with their matching `*_free` function.
 * - JSON strings embedded inside result structs (`FoloPrediction.json`,
 *   `FoloBatchPrediction.json`, `FoloTrackList.json`) are `const char*` owned
 *   by their enclosing struct; do NOT pass them to folo_string_free().
 */

#ifndef FOLO_FFI_H
#define FOLO_FFI_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/** Current C ABI version returned by folo_abi_version(). */
#define FOLO_ABI_VERSION 1u

/** Status codes returned by FOLO C ABI functions. */
typedef enum FoloStatus {
    FOLO_OK = 0,
    FOLO_ERR_NULL_POINTER = 1,
    FOLO_ERR_INVALID_UTF8 = 2,
    FOLO_ERR_INVALID_CONFIG = 3,
    FOLO_ERR_INVALID_HANDLE = 4,
    FOLO_ERR_INVALID_IMAGE = 5,
    FOLO_ERR_INVALID_WEIGHTS = 6,
    FOLO_ERR_IO = 7,
    FOLO_ERR_DEVICE_NOT_FOUND = 8,
    FOLO_ERR_GPU_OOM = 9,
    FOLO_ERR_NOT_SUPPORTED = 10,
    FOLO_ERR_INTERNAL = 11,
    FOLO_ERR_PANIC = 12
} FoloStatus;

/** Opaque handle to a loaded FOLO detector (v1 folo-* or v2 folo2-*). */
typedef struct FoloDetector FoloDetector;

/** Opaque handle to a ByteTrack multi-object tracker. */
typedef struct FoloTracker FoloTracker;

/** One detected bounding box in original image pixels (xyxy). */
typedef struct FoloDetection {
    float x1;
    float y1;
    float x2;
    float y2;
    float score;
    uint32_t class_id;
} FoloDetection;

/** Per-stage inference timing breakdown in milliseconds. */
typedef struct FoloTiming {
    double preprocess_ms;
    double inference_ms;
    double postprocess_ms;
    double total_ms;
} FoloTiming;

/** Single-image prediction result (free with folo_prediction_free). */
typedef struct FoloPrediction {
    uint32_t width;
    uint32_t height;
    FoloDetection* detections;
    size_t num_detections;
    FoloTiming timing;
    /** Full JSON response (owned by this FoloPrediction; do not free separately). */
    const char* json;
} FoloPrediction;

/** Batch prediction result (free with folo_batch_prediction_free). */
typedef struct FoloBatchPrediction {
    /** Array of `count` FoloPrediction structs (owned by this batch). */
    FoloPrediction* items;
    size_t count;
    /** Full batch JSON response (owned by this batch; do not free separately). */
    const char* json;
} FoloBatchPrediction;

/** Borrowed HWC u8 image buffer view (RGB or RGBA, optional row stride). */
typedef struct FoloImageView {
    const uint8_t* data;
    /** Bytes at `data`: all initialized, row padding included, and not modified during a call. */
    size_t data_len;
    uint32_t width;
    uint32_t height;
    /** Channel count: 3 (RGB) or 4 (RGBA). */
    uint32_t channels;
    /** Row stride in bytes; 0 means tightly packed (`width * channels`). */
    size_t stride_bytes;
} FoloImageView;

/** One active tracked object emitted by ByteTrack. */
typedef struct FoloTrackedDetection {
    uint64_t track_id;
    uint32_t age;
    uint32_t hits;
    uint32_t class_id;
    float score;
    float x1;
    float y1;
    float x2;
    float y2;
} FoloTrackedDetection;

/** Active tracks returned by folo_tracker_update (free with folo_track_list_free). */
typedef struct FoloTrackList {
    FoloTrackedDetection* tracks;
    size_t count;
    uint64_t frame_id;
    /** Full JSON response (owned by this FoloTrackList; do not free separately). */
    const char* json;
} FoloTrackList;

/* -------------------------------------------------------------------------- */
/* Version, diagnostics, and heap string cleanup                              */
/* -------------------------------------------------------------------------- */

/** Returns FOLO_ABI_VERSION. */
uint32_t folo_abi_version(void);

/** Returns the static FOLO library version string (borrowed; do not free). */
const char* folo_version(void);

/**
 * Returns the thread-local error message from the last failed FOLO call on the
 * current thread, or NULL if the last call succeeded. Borrowed; do not free.
 * Valid until the next non-free FOLO call on the same thread.
 */
const char* folo_last_error(void);

/**
 * Returns the thread-local stable snake_case error code from the last failed
 * FOLO call on the current thread, or NULL if the last call succeeded.
 * Borrowed; do not free. Valid until the next non-free FOLO call on the same
 * thread.
 */
const char* folo_last_error_code(void);

/** Clears the thread-local error state on the current thread. */
void folo_clear_error(void);

/**
 * Frees a heap-allocated UTF-8 string returned via an `out_json` parameter.
 * Safe on NULL; each non-NULL string must be freed at most once. Does not
 * modify folo_last_error().
 */
void folo_string_free(char* s);

/* -------------------------------------------------------------------------- */
/* Devices                                                                    */
/* -------------------------------------------------------------------------- */

/**
 * Enumerates available compute devices (CPU + physical wgpu GPUs) as JSON.
 * Free `*out_json` with folo_string_free().
 */
int32_t folo_devices_json(char** out_json);

/* -------------------------------------------------------------------------- */
/* Detector lifecycle, inference, and hardware profiling                      */
/* -------------------------------------------------------------------------- */

/**
 * Loads a v1 (`folo-*`) or v2 (`folo2-*`) `.folo` checkpoint for inference.
 *
 * `options_json` may be NULL or empty for defaults. Supported JSON fields:
 * - `device`: `"auto"` (default), `"cpu"`, `"gpu"`, `"gpu:<n>"`, `"cuda"`, `"cuda:<n>"`
 * - `precision`: `"f32"` (default), `"f16"`, `"int8"`
 * - `imgsz`: optional positive multiple of 32 in `32..=8192`
 * - `tensor_cores`: optional bool (default false)
 */
int32_t folo_detector_load(
    const char* model_path,
    const char* options_json,
    FoloDetector** out_detector
);

/**
 * Returns loaded detector metadata as JSON (arch, family, scale, task, device,
 * precision, classes, head_mode, coco_fit, checkpoint_profile, ...).
 * Free `*out_json` with folo_string_free().
 */
int32_t folo_detector_info_json(
    const FoloDetector* detector,
    char** out_json
);

/** Frees a FoloDetector handle. Safe on NULL and double-free safe. */
void folo_detector_free(FoloDetector* detector);

/**
 * Runs inference on an image file on disk.
 *
 * `options_json` may be NULL or empty (`preset` defaults to `"balanced"`).
 * Supported JSON fields: `preset` (`"fast"|"balanced"|"accurate"`), `conf`,
 * `iou`, `imgsz`, `max_det`, `rect`, `head`, `fusion`, `fusion_iou`, `score`,
 * `nms_kind`, `nms_sigma`, `iou_alpha`, `iou_rank_blend`, `refine_edges`,
 * `multi_label`, `per_class_conf`, `conf_inclusive`, `detailed_timing`.
 */
int32_t folo_detector_predict_file(
    const FoloDetector* detector,
    const char* image_path,
    const char* options_json,
    FoloPrediction** out_prediction
);

/**
 * Runs inference on a borrowed tightly-packed HWC RGB uint8 buffer
 * (`rgb_len == width * height * 3`).
 */
int32_t folo_detector_predict_rgb(
    const FoloDetector* detector,
    const uint8_t* rgb_data,
    size_t rgb_len,
    uint32_t width,
    uint32_t height,
    const char* options_json,
    FoloPrediction** out_prediction
);

/**
 * Runs inference on a borrowed tightly-packed HWC RGBA uint8 buffer
 * (`rgba_len == width * height * 4`).
 */
int32_t folo_detector_predict_rgba(
    const FoloDetector* detector,
    const uint8_t* rgba_data,
    size_t rgba_len,
    uint32_t width,
    uint32_t height,
    const char* options_json,
    FoloPrediction** out_prediction
);

/**
 * Runs inference on a borrowed FoloImageView (3-channel RGB or 4-channel RGBA,
 * with optional row stride_bytes).
 */
int32_t folo_detector_predict_image(
    const FoloDetector* detector,
    const FoloImageView* image,
    const char* options_json,
    FoloPrediction** out_prediction
);

/** Runs batched inference on `count` image file paths. */
int32_t folo_detector_predict_batch_files(
    const FoloDetector* detector,
    const char* const* image_paths,
    size_t count,
    const char* options_json,
    FoloBatchPrediction** out_batch
);

/** Runs batched inference on `count` borrowed FoloImageView buffers (RGB/RGBA). */
int32_t folo_detector_predict_batch_rgb(
    const FoloDetector* detector,
    const FoloImageView* images,
    size_t count,
    const char* options_json,
    FoloBatchPrediction** out_batch
);

/** Frees a FoloPrediction. Safe on NULL; each non-NULL pointer must be freed at most once. */
void folo_prediction_free(FoloPrediction* prediction);

/** Frees a FoloBatchPrediction and all owned items. Safe on NULL; each non-NULL pointer must be freed at most once. */
void folo_batch_prediction_free(FoloBatchPrediction* batch);

/**
 * Profiles `fast`, `balanced`, and `accurate` presets on the detector's live
 * hardware and checkpoint, returning an InferenceProfileReport as JSON.
 *
 * `image_path` may be NULL or empty to use FOLO's deterministic synthetic probe.
 * `options_json` may be NULL or empty. Supported fields: `budget_ms`,
 * `override_preset`, `task`, `imgsz`, `rect`, `conf`, `max_det`, `head`,
 * `warmup`, `repeats`.
 * Free `*out_json` with folo_string_free().
 */
int32_t folo_detector_profile_file(
    const FoloDetector* detector,
    const char* image_path,
    const char* options_json,
    char** out_json
);

/**
 * Profiles `fast`, `balanced`, and `accurate` presets using a borrowed RGB
 * probe buffer (or synthetic probe when `rgb_data == NULL && rgb_len == 0 &&
 * width == 0 && height == 0`).
 * Free `*out_json` with folo_string_free().
 */
int32_t folo_detector_profile_rgb(
    const FoloDetector* detector,
    const uint8_t* rgb_data,
    size_t rgb_len,
    uint32_t width,
    uint32_t height,
    const char* options_json,
    char** out_json
);

/* -------------------------------------------------------------------------- */
/* ByteTrack multi-object tracker                                             */
/* -------------------------------------------------------------------------- */

/**
 * Creates a ByteTrack tracker handle.
 *
 * `options_json` may be NULL or empty for defaults. Supported fields:
 * `high_thresh`, `low_thresh`, `new_track_thresh`, `match_iou`,
 * `second_match_iou`, `tentative_match_iou`, `track_buffer`, `min_hits`,
 * `class_aware`.
 */
int32_t folo_tracker_new(
    const char* options_json,
    FoloTracker** out_tracker
);

/**
 * Advances the tracker by one frame with `num_detections` detections.
 * `detections` may be NULL when `num_detections == 0`.
 * Free `*out_tracks` with folo_track_list_free().
 */
int32_t folo_tracker_update(
    FoloTracker* tracker,
    const FoloDetection* detections,
    size_t num_detections,
    FoloTrackList** out_tracks
);

/** Resets all active, tentative, and coasting tracks and ID/frame counters. */
int32_t folo_tracker_reset(FoloTracker* tracker);

/** Frees a FoloTracker handle. Safe on NULL and double-free safe. */
void folo_tracker_free(FoloTracker* tracker);

/** Frees a FoloTrackList. Safe on NULL; each non-NULL pointer must be freed at most once. */
void folo_track_list_free(FoloTrackList* list);

/* -------------------------------------------------------------------------- */
/* Model export                                                               */
/* -------------------------------------------------------------------------- */

/**
 * Exports a `.folo` checkpoint to `"folo"` (fused f32), `"folo-f16"` (fused
 * f16), `"weights"` (unfused f32), or `"onnx"` (opset 17), preserving
 * `folo.coco_fit` metadata on `.folo` outputs. Writes atomically via a sibling
 * temporary file and overwrites `output_path` if it already exists.
 *
 * `options_json` may be NULL or empty. ONNX-only options: `imgsz`, `batch`,
 * `dynamic`, `dynamic_batch`, `dynamic_hw`, `half`, `project_neck`, `decode`,
 * `max_det`, `head`.
 * `out_json` is optional (may be NULL). If non-NULL, free `*out_json` with
 * folo_string_free().
 */
int32_t folo_export(
    const char* model_path,
    const char* format,
    const char* output_path,
    const char* options_json,
    char** out_json
);

#ifdef __cplusplus
}
#endif

#endif /* FOLO_FFI_H */
