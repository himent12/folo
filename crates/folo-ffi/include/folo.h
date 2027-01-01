/*
 * FOLO Native C ABI Header (folo-ffi)
 *
 * Versioned, panic-safe C99/C++ interface to FOLO's Rust engine: object
 * detection, instance segmentation, pose estimation, image classification,
 * oriented boxes, semantic segmentation, depth estimation, hardware preset
 * profiling, multi-object tracking (ByteTrack, BoT-SORT, OC-SORT) and model
 * export.
 *
 * Conventions:
 * - Every function returning int32_t returns FOLO_OK (0) on success and a
 *   positive FoloStatus code on failure.
 * - On failure, folo_last_error() returns a thread-local UTF-8 message and
 *   folo_last_error_code() returns a stable snake_case code string (both
 *   borrowed; do not free; invalidated by the next non-free FOLO call on the
 *   same thread).
 * - Output pointer parameters (`out_*`) are always set to NULL on failure.
 * - Opaque handle cleanup (`folo_detector_free`, `folo_segment_free`,
 *   `folo_pose_free`, `folo_classify_free`, `folo_obb_free`,
 *   `folo_semseg_free`, `folo_depth_free`, `folo_tracker_free`) is safe on NULL,
 *   double-free, and subsequent use-after-free (returns
 *   FOLO_ERR_INVALID_HANDLE).
 * - Heap-allocated result pointers (`char*`, `FoloPrediction*`,
 *   `FoloBatchPrediction*`, `FoloSegmentResult*`, `FoloPoseResult*`,
 *   `FoloClassifyResult*`, `FoloObbResult*`, `FoloSemsegResult*`,
 *   `FoloDepthResult*`, `FoloTrackList*`) are NULL-safe and must be freed at most
 *   once with their matching `*_free` function. Pass the pointer that the call
 *   returned.
 * - Do not change the pointers, sizes, counts and strides in a result struct:
 *   its `*_free` function needs them to release the memory. To drop objects,
 *   copy the ones to keep. Boxes, keypoints, scores and the pixels of masks and
 *   maps may be changed.
 * - The `json` member of a result struct, and the `name` of a FoloClassScore or
 *   a FoloClassShare, are `const char*` owned by that result; do NOT pass them
 *   to folo_string_free().
 * - Symbols, enum values and structs are only ever added within one
 *   FOLO_ABI_VERSION. Existing ones keep their layout and meaning.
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

/**
 * Pixel formats of a FoloImageView, set in its `channels` member. The names give
 * the byte order in memory. The low byte is the number of bytes per pixel, so
 * the plain channel counts 3 and 4 mean RGB and RGBA. Alpha is ignored.
 *
 * The same pixels give bit-identical results in every format. Every kind of
 * model reads all of them in place, without a converted copy of the frame.
 */
typedef enum FoloPixelFormat {
    FOLO_PIXEL_RGB24 = 3,
    FOLO_PIXEL_RGBA32 = 4,
    /** `B G R`, as OpenCV stores images. */
    FOLO_PIXEL_BGR24 = 0x103,
    FOLO_PIXEL_BGRA32 = 0x104
} FoloPixelFormat;

/** How FoloMask.data stores a mask (`mask_format` option of folo_segment_predict_*). */
typedef enum FoloMaskFormat {
    /**
     * One bit per pixel, rows padded to whole bytes, the leftmost pixel in the
     * highest bit: `data[y * stride_bytes + x / 8] >> (7 - x % 8) & 1`.
     */
    FOLO_MASK_BITS = 0,
    /** One byte per pixel, 0 or 255: `data[y * stride_bytes + x]`. */
    FOLO_MASK_BYTES = 1
} FoloMaskFormat;

/** Tracking algorithms for folo_tracker_new_kind(). */
typedef enum FoloTrackerKind {
    /** IoU in two stages. The fastest, for a camera that stands still. */
    FOLO_TRACKER_BYTETRACK = 0,
    /** Follows a moving camera, and can match by appearance. */
    FOLO_TRACKER_BOTSORT = 1,
    /** For objects that turn, cross and disappear for a while. */
    FOLO_TRACKER_OCSORT = 2
} FoloTrackerKind;

/** Opaque handle to a loaded FOLO detector (v1 folo-* or v2 folo2-*). */
typedef struct FoloDetector FoloDetector;

/** Opaque handle to a loaded segmentation model (`folo.task` is "segment"). */
typedef struct FoloSegmentModel FoloSegmentModel;

/** Opaque handle to a loaded pose model (`folo.task` is "pose"). */
typedef struct FoloPoseModel FoloPoseModel;

/** Opaque handle to a loaded image classifier (`folo.task` is "classify"). */
typedef struct FoloClassifyModel FoloClassifyModel;

/** Opaque handle to a loaded oriented-box detector (`folo.task` is "obb"). */
typedef struct FoloObbModel FoloObbModel;

/** Opaque handle to a loaded semantic segmentation model (`folo.task` is "semseg"). */
typedef struct FoloSemsegModel FoloSemsegModel;

/** Opaque handle to a loaded depth model (`folo.task` is "depth"). */
typedef struct FoloDepthModel FoloDepthModel;

/** Opaque handle to a multi-object tracker. */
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

/** Borrowed HWC u8 image buffer view (any FoloPixelFormat, optional row stride). */
typedef struct FoloImageView {
    const uint8_t* data;
    /**
     * Bytes at `data`: all initialized, row padding included, and not modified during a call.
     * With a stride, the last row may end with its pixels.
     */
    size_t data_len;
    uint32_t width;
    uint32_t height;
    /** A FoloPixelFormat value. The channel counts 3 (RGB) and 4 (RGBA) are two of them. */
    uint32_t channels;
    /** Row stride in bytes; 0 means tightly packed (`width` times the bytes per pixel). */
    size_t stride_bytes;
} FoloImageView;

/**
 * The mask of one object: a window of the image around all of its pixels.
 * Mask pixel (column, row) is image pixel (`x + column`, `y + row`). Pixels
 * outside the window do not belong to the object.
 */
typedef struct FoloMask {
    uint32_t x;
    uint32_t y;
    /** 0, like `height`, for an object whose mask is empty. */
    uint32_t width;
    uint32_t height;
    /** Bytes from one row to the next. */
    size_t stride_bytes;
    /** Number of pixels in the mask. */
    uint64_t area;
    /** `height * stride_bytes` bytes in FoloSegmentResult.mask_data; NULL if the mask is empty. */
    const uint8_t* data;
} FoloMask;

/** Objects and masks of one image (free with folo_segment_result_free). */
typedef struct FoloSegmentResult {
    /** Size of the image. */
    uint32_t width;
    uint32_t height;
    /** Array of `num_detections` boxes, best first (owned by this result). */
    FoloDetection* detections;
    /** Array of `num_detections` masks: `masks[i]` belongs to `detections[i]` (owned by this result). */
    FoloMask* masks;
    size_t num_detections;
    /** The pixels of all masks, one after the other (owned by this result; NULL when empty). */
    uint8_t* mask_data;
    size_t mask_data_len;
    /** The FoloMaskFormat of all masks. */
    uint32_t mask_format;
    FoloTiming timing;
    /** Full JSON response (owned by this FoloSegmentResult; do not free separately). */
    const char* json;
} FoloSegmentResult;

/** Objects and keypoints of one image (free with folo_pose_result_free). */
typedef struct FoloPoseResult {
    /** Size of the image. */
    uint32_t width;
    uint32_t height;
    /** Array of `num_detections` boxes, best first (owned by this result). */
    FoloDetection* detections;
    size_t num_detections;
    /**
     * `x, y, conf` of every keypoint, in image pixels (owned by this result).
     * Keypoint `k` of `detections[i]` starts at
     * `keypoints[(i * kpt_count + k) * kpt_stride]`. `conf` is the probability
     * that the keypoint is there, or 1 for models that do not predict it.
     */
    float* keypoints;
    /** Keypoints per detection. */
    uint32_t kpt_count;
    /** Floats from one keypoint to the next (3). */
    uint32_t kpt_stride;
    FoloTiming timing;
    /** Full JSON response (owned by this FoloPoseResult; do not free separately). */
    const char* json;
} FoloPoseResult;

/** One class of a classified image. */
typedef struct FoloClassScore {
    uint32_t class_id;
    /** Probability of the class in [0, 1]. */
    float score;
    /** Class name (owned by the FoloClassifyResult; do not free separately). */
    const char* name;
} FoloClassScore;

/** Class probabilities of one image (free with folo_classify_result_free). */
typedef struct FoloClassifyResult {
    uint32_t width;
    uint32_t height;
    /** The `num_top` most likely classes, best first: `top[0]` is the answer. */
    FoloClassScore* top;
    /** The `top_k` option, or `num_classes` if there are fewer classes. */
    size_t num_top;
    /** Probability of every class: `scores[class_id]`. They add up to 1. */
    float* scores;
    size_t num_classes;
    FoloTiming timing;
    /** Full JSON response (owned by this FoloClassifyResult; do not free separately). */
    const char* json;
} FoloClassifyResult;

/** One detected oriented box in original image pixels. */
typedef struct FoloObbDetection {
    /** Centre. */
    float cx;
    float cy;
    /** Side along the direction of `angle`, and the other side. */
    float w;
    float h;
    /** Rotation in radians in [0, pi/2), clockwise on screen, as in OpenCV. */
    float angle;
    /** The corners `x0, y0, x1, y1, x2, y2, x3, y3` in drawing order. They can lie outside the image. */
    float corners[8];
    float score;
    uint32_t class_id;
} FoloObbDetection;

/** Oriented boxes of one image (free with folo_obb_result_free). */
typedef struct FoloObbResult {
    uint32_t width;
    uint32_t height;
    /** Best first. NULL when there are none. */
    FoloObbDetection* detections;
    size_t num_detections;
    FoloTiming timing;
    /** Full JSON response (owned by this FoloObbResult; do not free separately). */
    const char* json;
} FoloObbResult;

/** How much of an image one class covers. */
typedef struct FoloClassShare {
    uint32_t class_id;
    /** Number of pixels of the class, and their part of the image in (0, 1]. */
    uint64_t pixels;
    double fraction;
    /** Class name (owned by the FoloSemsegResult; do not free separately). */
    const char* name;
} FoloClassShare;

/** The class of every pixel of one image (free with folo_semseg_result_free). */
typedef struct FoloSemsegResult {
    /** Size of the image and of `class_map`. */
    uint32_t width;
    uint32_t height;
    /** Class id of each of the `width * height` pixels: `class_map[y * width + x]`. */
    uint8_t* class_map;
    size_t class_map_len;
    /** The classes that have pixels, the largest first, equal ones by id. */
    FoloClassShare* shares;
    size_t num_shares;
    FoloTiming timing;
    /** Full JSON response (owned by this FoloSemsegResult; do not free separately). */
    const char* json;
} FoloSemsegResult;

/** The depth of every pixel of one image (free with folo_depth_result_free). */
typedef struct FoloDepthResult {
    /** Size of the image and of `depth`. */
    uint32_t width;
    uint32_t height;
    /**
     * Depth of each of the `width * height` pixels, `depth[y * width + x]`, in
     * the unit of the training data (metres for metric data).
     */
    float* depth;
    size_t depth_len;
    /** The smallest and the largest value in `depth`, and the mean of all. */
    float min_depth;
    float max_depth;
    float mean_depth;
    FoloTiming timing;
    /** Full JSON response (owned by this FoloDepthResult; do not free separately). */
    const char* json;
} FoloDepthResult;

/** One active tracked object. */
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

/** Active tracks returned by folo_tracker_update* (free with folo_track_list_free). */
typedef struct FoloTrackList {
    FoloTrackedDetection* tracks;
    size_t count;
    uint64_t frame_id;
    /**
     * Full JSON response (owned by this FoloTrackList; do not free separately).
     * `sources[i]` is the index in `detections` of the one that `tracks[i]` was
     * matched to in this frame. Libraries before that field do not have it.
     */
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
/* Model files                                                                */
/* -------------------------------------------------------------------------- */

/**
 * Reads the task of a `.folo` file without loading its weights, to choose the
 * function that loads it: "detect" (folo_detector_load()), "segment", "pose",
 * "classify", "obb", "semseg", "depth" (folo_<task>_load()) or another name.
 * Free `*out_task` with folo_string_free().
 */
int32_t folo_model_inspect_task(
    const char* model_path,
    char** out_task
);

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
 * - `tensor_cores`: optional bool. `true` asks for the GPU's tensor cores also where they are not on by default, and
 *   `false` turns them off (docs/GPU.md, Tensor cores). The first model on a GPU decides for the process.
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
 * Runs inference on a borrowed FoloImageView: RGB, RGBA, BGR or BGRA, with
 * optional row stride_bytes.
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

/**
 * Runs batched inference on `count` borrowed FoloImageView buffers. Their
 * formats, strides and sizes can differ, BGR and BGRA included.
 */
int32_t folo_detector_predict_batch_rgb(
    const FoloDetector* detector,
    const FoloImageView* images,
    size_t count,
    const char* options_json,
    FoloBatchPrediction** out_batch
);

/**
 * Chooses the boxes of one picture from the output of a one-to-many detector
 * that another runtime ran, such as a graph exported with `decode`. This is what
 * `preset: "balanced"` adds to plain NMS there: fused boxes, and for models
 * fitted to COCO also new scores.
 *
 * `rows` holds `rows_len` floats: for every place of the head `x1, y1, x2, y2` in
 * pixels of the `width` x `height` canvas, then a score in 0..1 for every class.
 * Places go stride by stride, each from left to right and top to bottom, as in a
 * FOLO export. Pass all of them, not only those over `conf`. Both sides of the
 * canvas are multiples of 32 in 32..=8192. The boxes come back in its pixels.
 *
 * `model_json` says what the model is. Required: `classes` (their names),
 * `strides` (such as `[8,16,32]`, each in 1..=8192) and `reg_max`. Optional:
 * `coco_fit` (the `folo.coco_fit` mark, default false), `iou_head` (default
 * false), `in_channels` (default 3) and `arch`.
 *
 * `options_json` may be NULL or empty. Supported fields: `preset`
 * (`"fast"|"balanced"`, default `"balanced"`), `task` (`"predict"|"val"`, for the
 * defaults of `conf` and `multi_label`), `conf`, `iou`, `max_det`,
 * `multi_label`, `fusion`, `fusion_iou`, `score`, `per_class_conf` and
 * `conf_inclusive`. What needs the box distribution is refused: the preset
 * `"accurate"`, the fusion `"dfl"`, and the scores `"dfl-rank"` and
 * `"dfl-consensus"`. `effective` in the result's JSON says what ran.
 */
int32_t folo_postprocess(
    const float* rows,
    size_t rows_len,
    uint32_t width,
    uint32_t height,
    const char* model_json,
    const char* options_json,
    FoloPrediction** out_prediction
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
/* Instance segmentation                                                      */
/* -------------------------------------------------------------------------- */

/**
 * Loads a `.folo` segmentation model for inference. `options_json` is as for
 * folo_detector_load(), without precision "int8".
 */
int32_t folo_segment_load(
    const char* model_path,
    const char* options_json,
    FoloSegmentModel** out_model
);

/**
 * Returns segmentation model metadata as JSON (arch, family, task, device,
 * precision, imgsz, classes, num_protos, ...).
 * Free `*out_json` with folo_string_free().
 */
int32_t folo_segment_info_json(
    const FoloSegmentModel* model,
    char** out_json
);

/** Frees a FoloSegmentModel handle. Safe on NULL and double-free safe. */
void folo_segment_free(FoloSegmentModel* model);

/**
 * Finds and outlines the objects in a borrowed FoloImageView.
 *
 * `options_json` may be NULL or empty for defaults. Supported JSON fields:
 * - `conf` (0.25), `iou` (0.7), `imgsz` (the model's), `max_det` (300)
 * - `rect` (false): the image is padded to a square of `imgsz`. With true, only
 *   to the next multiple of 32, so 1280x720 runs at 640x384 instead of 640x640:
 *   40% fewer input pixels. Results can change. Neither speed nor accuracy
 *   has been compared.
 * - `nms_kind`: `"standard"` (default) or `"diou"`
 * - `multi_label`, `per_class_conf`, `conf_inclusive`, `detailed_timing`
 * - `mask_threshold` (0.5): probability above which a pixel is in the mask
 * - `mask_format`: `"bits"` (default) or `"bytes"`
 * - `polygons`: also write each mask's outlines to the JSON (default false)
 */
int32_t folo_segment_predict_image(
    const FoloSegmentModel* model,
    const FoloImageView* image,
    const char* options_json,
    FoloSegmentResult** out_result
);

/** folo_segment_predict_image() for an image file on disk. */
int32_t folo_segment_predict_file(
    const FoloSegmentModel* model,
    const char* image_path,
    const char* options_json,
    FoloSegmentResult** out_result
);

/** Frees a FoloSegmentResult with its masks. Safe on NULL; each non-NULL pointer must be freed at most once. */
void folo_segment_result_free(FoloSegmentResult* result);

/* -------------------------------------------------------------------------- */
/* Pose estimation                                                            */
/* -------------------------------------------------------------------------- */

/**
 * Loads a `.folo` pose model for inference. `options_json` is as for
 * folo_detector_load(), without precision "int8".
 */
int32_t folo_pose_load(
    const char* model_path,
    const char* options_json,
    FoloPoseModel** out_model
);

/**
 * Returns pose model metadata as JSON (arch, family, task, device, precision,
 * imgsz, classes, kpt_shape, flip_idx, ...).
 * Free `*out_json` with folo_string_free().
 */
int32_t folo_pose_info_json(
    const FoloPoseModel* model,
    char** out_json
);

/** Frees a FoloPoseModel handle. Safe on NULL and double-free safe. */
void folo_pose_free(FoloPoseModel* model);

/**
 * Finds the objects in a borrowed FoloImageView and their keypoints.
 *
 * `options_json` is as for folo_segment_predict_image(), without
 * `mask_threshold`, `mask_format` and `polygons`.
 */
int32_t folo_pose_predict_image(
    const FoloPoseModel* model,
    const FoloImageView* image,
    const char* options_json,
    FoloPoseResult** out_result
);

/** folo_pose_predict_image() for an image file on disk. */
int32_t folo_pose_predict_file(
    const FoloPoseModel* model,
    const char* image_path,
    const char* options_json,
    FoloPoseResult** out_result
);

/** Frees a FoloPoseResult with its keypoints. Safe on NULL; each non-NULL pointer must be freed at most once. */
void folo_pose_result_free(FoloPoseResult* result);

/* -------------------------------------------------------------------------- */
/* Image classification                                                       */
/* -------------------------------------------------------------------------- */

/**
 * Loads a `.folo` image classifier for inference. `options_json` is as for
 * folo_detector_load(), without precision "int8".
 */
int32_t folo_classify_load(
    const char* model_path,
    const char* options_json,
    FoloClassifyModel** out_model
);

/**
 * Returns classifier metadata as JSON (arch, family, task, device, precision,
 * imgsz, classes, embed, ...).
 * Free `*out_json` with folo_string_free().
 */
int32_t folo_classify_info_json(
    const FoloClassifyModel* model,
    char** out_json
);

/** Frees a FoloClassifyModel handle. Safe on NULL and double-free safe. */
void folo_classify_free(FoloClassifyModel* model);

/**
 * Classifies a borrowed FoloImageView. The model sees the central square of the
 * image, as in validation. For another part, pass a view of that part, with
 * the row pitch of the whole image in `stride_bytes` (not 0).
 *
 * `options_json` may be NULL or empty for defaults. Supported JSON fields:
 * - `top_k` (5): how many of the most likely classes to list in `top`
 * - `imgsz` (the model's), `detailed_timing`
 *
 * Fails with FOLO_ERR_INTERNAL if the scores of the model are not finite
 * numbers: its weights are damaged, or too large for f16.
 */
int32_t folo_classify_predict_image(
    const FoloClassifyModel* model,
    const FoloImageView* image,
    const char* options_json,
    FoloClassifyResult** out_result
);

/** folo_classify_predict_image() for an image file on disk. */
int32_t folo_classify_predict_file(
    const FoloClassifyModel* model,
    const char* image_path,
    const char* options_json,
    FoloClassifyResult** out_result
);

/** Frees a FoloClassifyResult with its arrays and class names. Safe on NULL; each non-NULL pointer must be freed at most once. */
void folo_classify_result_free(FoloClassifyResult* result);

/* -------------------------------------------------------------------------- */
/* Oriented boxes                                                             */
/* -------------------------------------------------------------------------- */

/**
 * Loads a `.folo` oriented-box detector for inference. `options_json` is as for
 * folo_detector_load(), without precision "int8".
 */
int32_t folo_obb_load(
    const char* model_path,
    const char* options_json,
    FoloObbModel** out_model
);

/**
 * Returns oriented-box detector metadata as JSON (arch, family, task, device,
 * precision, imgsz, classes, head_mode, has_o2o, ...).
 * Free `*out_json` with folo_string_free().
 */
int32_t folo_obb_info_json(
    const FoloObbModel* model,
    char** out_json
);

/** Frees a FoloObbModel handle. Safe on NULL and double-free safe. */
void folo_obb_free(FoloObbModel* model);

/**
 * Finds the oriented boxes of the objects in a borrowed FoloImageView.
 *
 * `options_json` may be NULL or empty for defaults. Supported JSON fields:
 * - `conf` (0.25), `imgsz` (the model's), `max_det` (300), `detailed_timing`
 * - `rect` (false): as for folo_segment_predict_image()
 * - `iou` (0.45): exact IoU of the rotated boxes above which the one with the
 *   lower score is dropped
 * - `agnostic_nms` (false): let boxes of different classes drop each other
 * - `classes`: ids or names of the only classes to look for, such as
 *   `[0, "ship"]`. Applies before `iou` and `max_det`. An unknown class is an
 *   error, and an empty list finds nothing.
 * Models with a one-to-one head run no NMS: `iou` and `agnostic_nms` do nothing.
 */
int32_t folo_obb_predict_image(
    const FoloObbModel* model,
    const FoloImageView* image,
    const char* options_json,
    FoloObbResult** out_result
);

/** folo_obb_predict_image() for an image file on disk. */
int32_t folo_obb_predict_file(
    const FoloObbModel* model,
    const char* image_path,
    const char* options_json,
    FoloObbResult** out_result
);

/** Frees a FoloObbResult with its boxes. Safe on NULL; each non-NULL pointer must be freed at most once. */
void folo_obb_result_free(FoloObbResult* result);

/* -------------------------------------------------------------------------- */
/* Semantic segmentation                                                      */
/* -------------------------------------------------------------------------- */

/**
 * Loads a `.folo` semantic segmentation model for inference. `options_json` is
 * as for folo_detector_load(), without precision "int8".
 */
int32_t folo_semseg_load(
    const char* model_path,
    const char* options_json,
    FoloSemsegModel** out_model
);

/**
 * Returns model metadata as JSON (arch, family, task, device, precision, imgsz,
 * classes, ignore_index, ...). Free `*out_json` with folo_string_free().
 */
int32_t folo_semseg_info_json(const FoloSemsegModel* model, char** out_json);

/** Frees a FoloSemsegModel handle. Safe on NULL and double-free safe. */
void folo_semseg_free(FoloSemsegModel* model);

/**
 * Gives every pixel of a borrowed FoloImageView a class.
 *
 * `options_json` may be NULL or empty for defaults. Supported JSON fields:
 * `imgsz` (the model's), `detailed_timing`, and `rect` (false) as for
 * folo_segment_predict_image().
 *
 * Fails with FOLO_ERR_INTERNAL if the scores of the model are not finite
 * numbers: its weights are damaged, or too large for f16.
 */
int32_t folo_semseg_predict_image(
    const FoloSemsegModel* model,
    const FoloImageView* image,
    const char* options_json,
    FoloSemsegResult** out_result
);

/** folo_semseg_predict_image() for an image file on disk. */
int32_t folo_semseg_predict_file(
    const FoloSemsegModel* model,
    const char* image_path,
    const char* options_json,
    FoloSemsegResult** out_result
);

/** Frees a FoloSemsegResult with its arrays and class names. Safe on NULL; each non-NULL pointer must be freed at most once. */
void folo_semseg_result_free(FoloSemsegResult* result);

/* -------------------------------------------------------------------------- */
/* Depth estimation                                                           */
/* -------------------------------------------------------------------------- */

/** Loads a `.folo` depth model for inference. `options_json` is as for folo_semseg_load(). */
int32_t folo_depth_load(
    const char* model_path,
    const char* options_json,
    FoloDepthModel** out_model
);

/**
 * Returns model metadata as JSON (arch, family, task, device, precision, imgsz,
 * min_depth, max_depth, ...). Free `*out_json` with folo_string_free().
 */
int32_t folo_depth_info_json(const FoloDepthModel* model, char** out_json);

/** Frees a FoloDepthModel handle. Safe on NULL and double-free safe. */
void folo_depth_free(FoloDepthModel* model);

/**
 * Measures how far away every pixel of a borrowed FoloImageView is. Every depth
 * is between `min_depth` and `max_depth` of folo_depth_info_json(). Options and
 * errors are those of folo_semseg_predict_image().
 */
int32_t folo_depth_predict_image(
    const FoloDepthModel* model,
    const FoloImageView* image,
    const char* options_json,
    FoloDepthResult** out_result
);

/** folo_depth_predict_image() for an image file on disk. */
int32_t folo_depth_predict_file(
    const FoloDepthModel* model,
    const char* image_path,
    const char* options_json,
    FoloDepthResult** out_result
);

/** Frees a FoloDepthResult with its depths. Safe on NULL; each non-NULL pointer must be freed at most once. */
void folo_depth_result_free(FoloDepthResult* result);

/* -------------------------------------------------------------------------- */
/* Multi-object trackers                                                      */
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
 * Creates a tracker of a FoloTrackerKind.
 *
 * `options_json` may be NULL or empty for defaults. Every kind accepts the
 * fields of folo_tracker_new(). OC-SORT uses `low_thresh` and
 * `second_match_iou` only with `use_low_scores`, and `tentative_match_iou`
 * never. In addition:
 * - FOLO_TRACKER_BOTSORT: `gmc` (`"sparse_block_flow"` by default, or
 *   `"none"`), `fuse_score`, `with_reid`, `proximity_iou`, `appearance_dist`,
 *   `appearance_momentum`, `duplicate_iou`
 * - FOLO_TRACKER_OCSORT: `gmc` (`"none"` by default), `delta_t`, `inertia`,
 *   `use_low_scores`
 *
 * A field of another kind is an error (FOLO_ERR_INVALID_CONFIG).
 */
int32_t folo_tracker_new_kind(
    int32_t kind,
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

/**
 * folo_tracker_update() with the frame that the detections are from. BoT-SORT
 * (and OC-SORT with `gmc`) finds the camera's motion in it, and BoT-SORT with
 * `with_reid` compares colors. ByteTrack only checks that the view is valid.
 *
 * `frame` may be NULL when there are no pixels for this frame. It is borrowed
 * for the call only. Tightly packed RGB is read in place, and so is tightly
 * packed BGR without `with_reid`; other layouts are copied once.
 * On an error the tracker is unchanged.
 */
int32_t folo_tracker_update_pixels(
    FoloTracker* tracker,
    const FoloDetection* detections,
    size_t num_detections,
    const FoloImageView* frame,
    FoloTrackList** out_tracks
);

/**
 * Tells the tracker that `frames` camera frames passed without a detection,
 * for example because your program had to drop them. The next
 * folo_tracker_update() or folo_tracker_update_pixels() moves and ages every
 * track by them too, so an object that moved on can keep its ID. `frame_id`,
 * `age` and `track_buffer` then count camera frames.
 *
 * The frame of that update is not one of them: with numbered frames, pass
 * `number - last - 1`. Calls add up. An update that returns an error does not
 * use them up, and folo_tracker_reset() clears them. A negative number is an
 * error (FOLO_ERR_INVALID_CONFIG) and changes nothing.
 */
int32_t folo_tracker_skip_frames(FoloTracker* tracker, int32_t frames);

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
 * `options_json` may be NULL or empty. ONNX-only options: `imgsz`, `frame`
 * (`[width, height]` of a camera's pictures: the graph gets their shape
 * instead of a square), `batch`, `dynamic`, `dynamic_batch`, `dynamic_hw`,
 * `half`, `project_neck`, `decode`, `max_det`, `head`.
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
