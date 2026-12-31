# Native C ABI (`folo-ffi`)

`folo-ffi` builds FOLO's Rust vision engine into a standalone, panic-safe C99/C++ shared library (`folo_ffi.dll` on
Windows, `libfolo_ffi.so` on Linux, `libfolo_ffi.dylib` on macOS) with zero external ML framework or CPython linker
dependencies.

It exposes:
- Device discovery (`cpu` + physical `wgpu` GPUs: Vulkan, DX12, Metal) and precision selection (`f32`, `f16`, `int8`).
- Loading both v1 (`folo-*`) and v2 (`folo2-*`) `.folo` checkpoints, including quantized CPU `int8` checkpoints.
- Single-image and batched inference from disk files, tightly packed HWC RGB/RGBA `uint8_t` buffers, or strided
  `FoloImageView` buffers with full `fast` / `balanced` / `accurate` inference presets and overrides.
- Automatic hardware latency-budget preset profiling (`folo_detector_profile_file` / `folo_detector_profile_rgb`),
  matching `folo profile`.
- Stateful ByteTrack multi-object tracking (`folo_tracker_*`).
- Atomic model export to `folo`, `folo-f16`, `weights`, and `onnx`, preserving `folo.coco_fit` metadata.

The complete C header is [`crates/folo-ffi/include/folo.h`](../crates/folo-ffi/include/folo.h).

## Building the shared library

```sh
cargo build --release -p folo-ffi
```

Link against `target/release/libfolo_ffi.so` (Linux), `target/release/libfolo_ffi.dylib` (macOS), or
`target/release/folo_ffi.dll.lib` + `folo_ffi.dll` (Windows), and add `-I crates/folo-ffi/include` to your compiler
flags.

## ABI, soundness, and ownership rules

- **Versioned ABI**: call `folo_abi_version()` and compare against `FOLO_ABI_VERSION` (`1`) before using structs.
  `folo_version()` returns the static crate version string (borrowed; do not free).
- **No unwinding across FFI**: every `extern "C"` entrypoint wraps execution in `std::panic::catch_unwind`. If a
  panic ever occurs, it returns `FOLO_ERR_PANIC` (`12`) and records the message in thread-local storage.
- **Thread-local errors**: every function returning `int32_t` returns `FOLO_OK` (`0`) on success or a positive
  `FoloStatus` code on error. On error, `folo_last_error()` returns a borrowed NUL-terminated UTF-8 message and
  `folo_last_error_code()` returns a stable snake_case code string (`invalid_config`, `invalid_weights`,
  `device_not_found`, `gpu_out_of_memory`, `null_pointer`, `invalid_utf8`, `invalid_handle`, `invalid_image`,
  `io_error`, `not_supported`, `internal`, `panic`). Both are valid until the next FOLO call on the same thread;
  `*_free` functions do not overwrite them.
- **Deterministic out-pointers**: every output pointer (`out_detector`, `out_prediction`, `out_batch`, `out_tracks`,
  `out_tracker`, `out_json`) is cleared to `NULL` before any fallible work runs.
- **Opaque handle safety**: `FoloDetector*` and `FoloTracker*` are opaque handles backed by thread-safe registries
  using non-reused monotonic tokens. Null, forged, cross-type, or already-freed handles return
  `FOLO_ERR_INVALID_HANDLE` instead of dereferencing invalid memory, and `folo_detector_free()` /
  `folo_tracker_free()` are safe on `NULL` and double-free.
- **Caller pixels are only borrowed for the call**: `folo_detector_predict_rgb`, `_rgba`, `_image` and `_batch_rgb`
  check every view first, then read the pixels where they are, without converting the frame to packed RGB first. A
  detector keeps no copy of a frame between calls. On the CPU, reductions by a whole number go through a small buffer
  per thread, which can hold all of a tiny frame. On a GPU the frame is written once, into its upload buffer. All
  `data_len` bytes, row padding included, must be initialized, and no thread may write to them until the call returns:
  edge refinement on a GPU reads them again after the network has run. After that you may reuse or free the source.
  `folo_detector_profile_rgb` copies its probe once, because it predicts it many times.
- **Channel order is RGB or RGBA**: there is no BGR layout. Swap red and blue before the call, as the Python SDK does
  for `bgr=True`. Alpha is ignored.
- **Heap result ownership**:
  - Free `out_json` strings with `folo_string_free()`, predictions with `folo_prediction_free()`, batch predictions
    with `folo_batch_prediction_free()`, and track lists with `folo_track_list_free()`.
  - All `*_free` functions safely accept `NULL` and leave `folo_last_error()` untouched. Each non-`NULL` heap result
    pointer (`char*`, `FoloPrediction*`, `FoloBatchPrediction*`, `FoloTrackList*`) must be freed **at most once**.
  - Embedded `const char* json` fields inside `FoloPrediction`, `FoloBatchPrediction`, and `FoloTrackList` are owned
    by their enclosing struct; do **not** pass them to `folo_string_free()`.

## Status codes (`FoloStatus`)

| Value | Symbol | `folo_last_error_code()` | Meaning |
|---:|---|---|---|
| 0 | `FOLO_OK` | *(NULL)* | Success |
| 1 | `FOLO_ERR_NULL_POINTER` | `null_pointer` | Required pointer argument was `NULL` |
| 2 | `FOLO_ERR_INVALID_UTF8` | `invalid_utf8` | C string was not valid UTF-8 |
| 3 | `FOLO_ERR_INVALID_CONFIG` | `invalid_config` | Malformed JSON, unknown field, invalid enum, or out-of-range option |
| 4 | `FOLO_ERR_INVALID_HANDLE` | `invalid_handle` | `NULL`, unknown, freed, or wrong-type opaque handle |
| 5 | `FOLO_ERR_INVALID_IMAGE` | `invalid_image` | Zero/overflowing dimensions, bad channels/stride/length, or unreadable image |
| 6 | `FOLO_ERR_INVALID_WEIGHTS` | `invalid_weights` | Invalid `.folo` file, metadata, or missing `folo.quant` calibration for `int8` |
| 7 | `FOLO_ERR_IO` | `io_error` | Filesystem read/write error |
| 8 | `FOLO_ERR_DEVICE_NOT_FOUND` | `device_not_found` | Requested `gpu:<n>` adapter is unavailable |
| 9 | `FOLO_ERR_GPU_OOM` | `gpu_out_of_memory` | GPU out of memory or buffer exceeded device limit |
| 10 | `FOLO_ERR_NOT_SUPPORTED` | `not_supported` | Requested feature is unsupported on this machine |
| 11 | `FOLO_ERR_INTERNAL` | `internal` | Unexpected engine failure |
| 12 | `FOLO_ERR_PANIC` | `panic` | Rust panic caught at the FFI boundary |

## Exported API overview

### Devices & model lifecycle

- `folo_devices_json(char** out_json)` — returns `{"default_device": "...", "devices": [...]}` listing `cpu` (with
  active SIMD/int8 kernel info) and ranked physical `gpu:<n>` adapters (`vulkan` / `dx12` / `metal`, VRAM,
  `shader_f16`, `tensor_cores`).
- `folo_detector_load(model_path, options_json, FoloDetector** out_detector)` — `options_json` (optional; unknown
  keys rejected) supports:
  - `device`: `"auto"` (default), `"cpu"`, `"gpu"`, `"gpu:<n>"`, `"cuda"`, `"cuda:<n>"`.
  - `precision`: `"f32"` (default), `"f16"` (falls back to `f32` with `precision_fallback` when unavailable), or
    `"int8"` (CPU only; requires `folo.quant` calibration metadata).
  - `imgsz`: optional default input size (multiple of 32 in `32..=8192`).
  - `tensor_cores`: optional bool (default `false`).
- `folo_detector_info_json(detector, char** out_json)` — returns model metadata (`arch`, `family`, `scale`, `task`,
  `device`, `adapter`, `precision`, `precision_fallback`, `tensor_cores`, `tensor_cores_status`, `imgsz`,
  `model_imgsz`, `in_channels`, `num_classes`, `classes`, `head_mode`, `has_o2o`, `has_iou_head`, `coco_fit`,
  `checkpoint_profile`, `is_int8`).
- `folo_detector_free(detector)` — releases the detector handle.

### Inference & profiling

- `folo_detector_predict_file(detector, image_path, options_json, out_prediction)`
- `folo_detector_predict_rgb(detector, rgb_data, rgb_len, width, height, options_json, out_prediction)`
- `folo_detector_predict_rgba(detector, rgba_data, rgba_len, width, height, options_json, out_prediction)`
- `folo_detector_predict_image(detector, FoloImageView* image, options_json, out_prediction)` — supports 3-channel
  RGB or 4-channel RGBA with optional row `stride_bytes` (`0` = tightly packed).
- `folo_detector_predict_batch_files(detector, image_paths, count, options_json, out_batch)`
- `folo_detector_predict_batch_rgb(detector, FoloImageView* images, count, options_json, out_batch)`

Every single-image prediction returns both compact C structs (`FoloPrediction.detections[0..num_detections]` and
`FoloPrediction.timing`) and full JSON in `FoloPrediction.json` (`image`, `boxes` with `class`, `name`, `score`,
`x1`/`y1`/`x2`/`y2`, `timing`, `device`, `precision`, `effective` settings including `preset`, `conf`, `iou`, `imgsz`,
`max_det`, `rect`, `head`, `fusion`, `score`, `nms_kind`, `refine_edges`, `multi_label`, plus top-level
`iou_rank_blend` when non-zero). Batched calls return `FoloBatchPrediction.items[0..count]` plus
`FoloBatchPrediction.json` (`count`, `device`, `precision`, `effective`, optional `iou_rank_blend`, and `results`).
`preprocess_ms` covers all work from the caller's pixels to the network input. Files add their read and decode time.

Filename batches, including Python's `Detector.predict_batch`, preserve input order and report the first
failing path. After validation, FOLO decodes regular JPEG and PNG files of up to 8 MiB and 4096 pixels per side in
parallel on the existing Rayon pool. This applies to Windows disk paths and to Linux when `/proc/thread-self/fd` is
available. Larger files, other platforms, UNC paths, guarded reads and special files use the serial reader. Each
result's `preprocess_ms` includes the elapsed time to read and decode the batch divided by the number of images.

Parallel decoding needs memory beyond the batch's RGB images. Each call holds at most:

- 32 files read ahead, with 32 MiB of encoded data together;
- 33.5 megapixels decoding at once (sixteen 1080p or four 4K images), which takes up to 268 MB of decoder buffers in
  the worst case, 16-bit RGBA PNG;
- 8 MiB for the header of each file decoding at the time: a PNG's expanded metadata or a copy of the JPEG file.

These limits are per call, so calls that run at the same time add up.

Supported `options_json` fields for prediction (omitting `preset` defaults to `"balanced"`, matching `folo predict`;
optional booleans accept JSON `null` as `false`):
`preset` (`"fast"`, `"balanced"`, `"accurate"`), `conf`, `iou`, `imgsz`, `max_det`, `rect`, `head` (`"o2m"`, `"o2o"`,
`"end2end"`), `fusion` (`"none"`, `"vote"`, `"dfl"`, `"sebf"`, `"w2"`), `fusion_iou`, `score` (`"none"`,
`"consensus"`, `"elc"`, `"dfl-consensus"`, `"dfl-repulse"`, `"dfl-cgr"`, `"dfl-cgr-diou"`, `"dfl-loop"`,
`"dfl-rank"`), `nms_kind` (string `"standard"`, `"diou"`, `"soft_linear"`, `"soft_gaussian"`, `"matrix_linear"`,
`"matrix_gaussian"`, or tagged JSON object such as `{"kind":"soft_gaussian","sigma":0.5}`), `nms_sigma`, `iou_alpha`,
`iou_rank_blend`, `refine_edges`, `multi_label`, `per_class_conf` (`{"0": 0.4, ...}`), `conf_inclusive`,
`detailed_timing`.

- `folo_detector_profile_file(detector, image_path, options_json, out_json)` — pass `image_path = NULL` (or `""`) for
  FOLO's deterministic synthetic probe image.
- `folo_detector_profile_rgb(detector, rgb_data, rgb_len, width, height, options_json, out_json)` — pass all zeros /
  `NULL` to use the synthetic probe image.

Supported `options_json` fields for profiling: `budget_ms`, `override_preset`, `task` (`"predict"` | `"val"`), `imgsz`,
`rect`, `conf`, `max_det`, `head`, `warmup`, `repeats`. The returned JSON matches [`InferenceProfileReport`](API.md).

### ByteTrack tracking & model export

- `folo_tracker_new(options_json, out_tracker)` — options: `high_thresh`, `low_thresh`, `new_track_thresh`,
  `match_iou`, `second_match_iou`, `tentative_match_iou`, `track_buffer`, `min_hits`, `class_aware`.
- `folo_tracker_update(tracker, detections, num_detections, out_tracks)` — returns `FoloTrackList` with C structs
  (`track_id`, `age`, `hits`, `class_id`, `score`, `x1`, `y1`, `x2`, `y2`), `frame_id`, and `FoloTrackList.json`
  (`frame_id`, `active_count`, `lost_count`, and `tracks`).
- `folo_tracker_reset(tracker)` / `folo_tracker_free(tracker)` / `folo_track_list_free(list)`.
- `folo_export(model_path, format, output_path, options_json, out_json)` — `format` is `"folo"`, `"folo-f16"`,
  `"weights"`, or `"onnx"`. Writes atomically via a sibling temporary file and overwrites `output_path` if it already
  exists. Preserves `folo.coco_fit` metadata across `.folo` exports (stripping `folo.quant` on `folo-f16`). ONNX-only
  options: `imgsz`, `batch`, `dynamic`, `dynamic_batch`, `dynamic_hw`, `half`, `project_neck`, `decode`, `max_det`,
  `head`. `out_json` may be `NULL`; when non-`NULL`, returns summary JSON (`path`, `bytes`, `format`, `dtype`, `fused`,
  `source`, `arch`, `classes`, `coco_fit`, `seconds`, plus ONNX `opset`/`inputs`/`outputs` fields).

## Minimal C example

```c
#include <stdio.h>
#include "folo.h"

int main(void) {
    if (folo_abi_version() != FOLO_ABI_VERSION) {
        fprintf(stderr, "ABI mismatch\n");
        return 1;
    }

    FoloDetector* det = NULL;
    if (folo_detector_load("folo-n.folo", "{\"device\":\"auto\"}", &det) != FOLO_OK) {
        fprintf(stderr, "load failed (%s): %s\n", folo_last_error_code(), folo_last_error());
        return 1;
    }

    FoloPrediction* pred = NULL;
    if (folo_detector_predict_file(det, "photo.jpg", "{\"preset\":\"balanced\"}", &pred) != FOLO_OK) {
        fprintf(stderr, "predict failed: %s\n", folo_last_error());
        folo_detector_free(det);
        return 1;
    }

    printf("%zu detections in %.2f ms\n", pred->num_detections, pred->timing.total_ms);
    for (size_t i = 0; i < pred->num_detections; ++i) {
        const FoloDetection* b = &pred->detections[i];
        printf("  class=%u score=%.3f [%.1f, %.1f, %.1f, %.1f]\n",
               b->class_id, b->score, b->x1, b->y1, b->x2, b->y2);
    }

    folo_prediction_free(pred);
    folo_detector_free(det);
    return 0;
}
```
