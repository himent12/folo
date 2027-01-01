# Native C ABI (`folo-ffi`)

`folo-ffi` builds FOLO's Rust vision engine into a standalone, panic-safe C99/C++ shared library (`folo_ffi.dll` on
Windows, `libfolo_ffi.so` on Linux, `libfolo_ffi.dylib` on macOS) with zero external ML framework or CPython linker
dependencies.

It exposes:
- Device discovery (`cpu` + physical `wgpu` GPUs: Vulkan, DX12, Metal) and precision selection (`f32`, `f16`, `int8`).
- Loading both v1 (`folo-*`) and v2 (`folo2-*`) `.folo` checkpoints, including quantized CPU `int8` checkpoints.
- Single-image and batched inference from disk files or borrowed HWC `uint8_t` buffers (RGB, RGBA, BGR and BGRA,
  tightly packed or strided) with full `fast` / `balanced` / `accurate` inference presets and overrides.
- Instance segmentation (`folo_segment_*`), pose estimation (`folo_pose_*`), image classification
  (`folo_classify_*`), oriented boxes (`folo_obb_*`), semantic segmentation (`folo_semseg_*`) and depth
  (`folo_depth_*`) from the same kinds of input, and `folo_model_inspect_task` to see which kind of model a `.folo`
  file holds.
- Automatic hardware latency-budget preset profiling (`folo_detector_profile_file` / `folo_detector_profile_rgb`),
  matching `folo profile`.
- Stateful multi-object tracking (`folo_tracker_*`) with ByteTrack, BoT-SORT or OC-SORT, optionally with the frame's
  pixels for camera motion compensation and matching by appearance.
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
  Within one version, symbols, enum values and structs are only added.
  `folo_version()` returns the static crate version string (borrowed; do not free).
- **No unwinding across FFI**: every `extern "C"` entrypoint wraps execution in `std::panic::catch_unwind`. If a
  panic ever occurs, it returns `FOLO_ERR_PANIC` (`12`) and records the message in thread-local storage.
- **Thread-local errors**: every function returning `int32_t` returns `FOLO_OK` (`0`) on success or a positive
  `FoloStatus` code on error. On error, `folo_last_error()` returns a borrowed NUL-terminated UTF-8 message and
  `folo_last_error_code()` returns a stable snake_case code string (`invalid_config`, `invalid_weights`,
  `device_not_found`, `gpu_out_of_memory`, `null_pointer`, `invalid_utf8`, `invalid_handle`, `invalid_image`,
  `io_error`, `not_supported`, `internal`, `panic`). Both are valid until the next FOLO call on the same thread;
  `*_free` functions do not overwrite them.
- **Deterministic out-pointers**: every output pointer (`out_*`) is cleared to `NULL` before any fallible work runs.
- **Opaque handle safety**: `FoloDetector*`, `FoloSegmentModel*`, `FoloPoseModel*`, `FoloClassifyModel*`,
  `FoloObbModel*`, `FoloSemsegModel*`, `FoloDepthModel*` and `FoloTracker*` are opaque handles backed by thread-safe
  registries using non-reused monotonic tokens. Null, forged, cross-type, or already-freed handles return
  `FOLO_ERR_INVALID_HANDLE` instead of dereferencing invalid memory, and `folo_detector_free()`,
  `folo_segment_free()`, `folo_pose_free()`, `folo_classify_free()`, `folo_obb_free()`, `folo_semseg_free()`,
  `folo_depth_free()` and `folo_tracker_free()` are safe on `NULL` and double-free. Any thread may use a handle. Calls
  on the same handle take turns.
- **Caller pixels are only borrowed for the call**: `folo_detector_predict_rgb`, `_rgba`, `_image` and `_batch_rgb`,
  and the `_predict_image` functions of all other kinds of model check every view first, then read the pixels where
  they are, without converting the frame to packed RGB first. A model keeps no copy of a frame between calls. On the CPU, reductions by a whole number go through
  a small buffer per thread, which can hold all of a tiny frame. On a GPU, a detector writes the frame once, into its
  upload buffer. The other kinds of model make the network input on the CPU and upload only that. All `data_len` bytes,
  row padding included, must be initialized, and no thread may write to them until the call returns: edge refinement on
  a GPU reads them again after the network has run. After that you may reuse or free the source.
  `folo_detector_profile_rgb` copies its probe once, because it predicts it many times.
- **Memory kept for reuse**: on the CPU, the library holds on to freed buffers, up to 1 GiB. Under a memory limit on
  Linux it is a quarter of the limit and at least 64 MiB, read once when the first model is loaded or exported
  ([DOCKER.md](DOCKER.md#memory-limits)).
- **Pixel formats**: `FoloImageView.channels` takes a `FoloPixelFormat`: `FOLO_PIXEL_RGB24` (3), `FOLO_PIXEL_RGBA32`
  (4), `FOLO_PIXEL_BGR24` or `FOLO_PIXEL_BGRA32`. The plain channel counts 3 and 4 still mean RGB and RGBA. Pass
  OpenCV and Windows bitmap frames as BGR or BGRA instead of converting them: red and blue trade places while the
  network input is made, and the results are bit for bit those of the converted frame. Alpha is ignored.
- **Heap result ownership**:
  - Free `out_json` and `out_task` strings with `folo_string_free()`, predictions with `folo_prediction_free()`, batch
    predictions with `folo_batch_prediction_free()`, the results of the other models with
    `folo_segment_result_free()`, `folo_pose_result_free()`, `folo_classify_result_free()`, `folo_obb_result_free()`,
    `folo_semseg_result_free()` and `folo_depth_result_free()`, and track lists with `folo_track_list_free()`.
  - All `*_free` functions safely accept `NULL` and leave `folo_last_error()` untouched. Each non-`NULL` heap result
    pointer must be freed **at most once**. Pass the pointer that the call returned.
  - Do **not** change the pointers, sizes, counts and strides in a result struct. Its `*_free` function needs them to
    release the memory, so lowering `num_detections` to drop objects corrupts the heap. Copy the objects to keep
    instead. Boxes, keypoints, scores and the pixels of masks and maps may be changed.
  - Arrays and the `const char*` fields `json` and `name` inside a result struct are owned by it; do **not** free them
    separately or pass them to `folo_string_free()`.

## Status codes (`FoloStatus`)

| Value | Symbol | `folo_last_error_code()` | Meaning |
|---:|---|---|---|
| 0 | `FOLO_OK` | *(NULL)* | Success |
| 1 | `FOLO_ERR_NULL_POINTER` | `null_pointer` | Required pointer argument was `NULL` |
| 2 | `FOLO_ERR_INVALID_UTF8` | `invalid_utf8` | C string was not valid UTF-8 |
| 3 | `FOLO_ERR_INVALID_CONFIG` | `invalid_config` | Malformed JSON, unknown field, invalid enum, or out-of-range option |
| 4 | `FOLO_ERR_INVALID_HANDLE` | `invalid_handle` | `NULL`, unknown, freed, or wrong-type opaque handle |
| 5 | `FOLO_ERR_INVALID_IMAGE` | `invalid_image` | Zero/overflowing dimensions, bad pixel format/stride/length, or unreadable image |
| 6 | `FOLO_ERR_INVALID_WEIGHTS` | `invalid_weights` | Invalid `.folo` file or metadata, a model for another task, or missing `folo.quant` calibration for `int8` |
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
- `folo_model_inspect_task(model_path, char** out_task)` — reads `folo.task` without loading the weights: `"detect"`,
  `"segment"`, `"pose"`, `"classify"`, `"obb"`, `"semseg"`, `"depth"`, or any other name a file may carry. Only the
  header is read, so this is quick for a file of any size. Open these seven with `folo_detector_load`,
  `folo_segment_load`, `folo_pose_load`, `folo_classify_load`, `folo_obb_load`, `folo_semseg_load` and
  `folo_depth_load`. Each of those refuses the files of the others.
- `folo_detector_load(model_path, options_json, FoloDetector** out_detector)` — `options_json` (optional; unknown
  keys rejected) supports:
  - `device`: `"auto"` (default), `"cpu"`, `"gpu"`, `"gpu:<n>"`, `"cuda"`, `"cuda:<n>"`.
  - `precision`: `"f32"` (default), `"f16"` (falls back to `f32` with `precision_fallback` when unavailable), or
    `"int8"` (CPU only; requires `folo.quant` calibration metadata).
  - `imgsz`: optional default input size (multiple of 32 in `32..=8192`).
  - `tensor_cores`: optional bool. `true` asks for the GPU's tensor cores also where they are not on by default, and
    `false` turns them off ([GPU.md](GPU.md#tensor-cores-cooperative-matrices)). The first model on a GPU decides for
    the process.
- `folo_detector_info_json(detector, char** out_json)` — returns model metadata (`arch`, `family`, `scale`, `task`,
  `device`, `adapter`, `precision`, `precision_fallback`, `tensor_cores`, `tensor_cores_status`, `imgsz`,
  `model_imgsz`, `in_channels`, `num_classes`, `classes`, `head_mode`, `has_o2o`, `has_iou_head`, `coco_fit`,
  `checkpoint_profile`, `is_int8`).
- `folo_detector_free(detector)` — releases the detector handle.

### Inference & profiling

- `folo_detector_predict_file(detector, image_path, options_json, out_prediction)`
- `folo_detector_predict_rgb(detector, rgb_data, rgb_len, width, height, options_json, out_prediction)`
- `folo_detector_predict_rgba(detector, rgba_data, rgba_len, width, height, options_json, out_prediction)`
- `folo_detector_predict_image(detector, FoloImageView* image, options_json, out_prediction)` — any
  `FoloPixelFormat`, with optional row `stride_bytes` (`0` = tightly packed).
- `folo_detector_predict_batch_files(detector, image_paths, count, options_json, out_batch)`
- `folo_detector_predict_batch_rgb(detector, FoloImageView* images, count, options_json, out_batch)` — formats, strides
  and sizes can differ within a batch, BGR and BGRA included.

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

### Boxes from another runtime

`folo_postprocess(rows, rows_len, width, height, model_json, options_json, out_prediction)` chooses the boxes of one picture
when ONNX Runtime, OpenVINO, TensorRT or another runtime ran the detector. It needs no loaded model. Use it with a graph
from `folo export --format onnx --decode` and a one-to-many head. A one-to-one head gives final boxes already.

- **`rows`** is the output `detections` of one picture: for every place `x1, y1, x2, y2` in pixels of the canvas, then the
  score of every class from 0 to 1. Pass all rows in the order of the graph, also those with low scores: boxes are fused
  before `conf` counts. `rows` is only read during the call.
- **`width` and `height`** are those of the graph's input, both multiples of 32 from 32 to 8192. The boxes come back in
  pixels of that canvas, so map them to your picture yourself.
- **`model_json`** needs `classes` (names), `strides` (`[8, 16, 32]`, each from 1 to 8192) and `reg_max`. Optional:
  `coco_fit` (`false`), `iou_head` (`false`), `in_channels` (3) and `arch`. An exported ONNX file has them in its
  [metadata](CLI.md#onnx-export).
- **`options_json`** takes `preset` (`"balanced"` or `"fast"`), `task` (`"predict"` or `"val"`, which sets the defaults of
  `conf` and `multi_label`), `conf`, `iou`, `max_det`, `multi_label`, `fusion`, `fusion_iou`, `score`, `per_class_conf` and
  `conf_inclusive`. Unknown fields are refused.

`balanced` fuses boxes. For a model with the [COCO mark](CLI.md#coco-mark) it also scores them again with `dfl-loop`, where
weights use `dfl-rank`. The graph does not give the distribution of each side of a box, so what needs it is an error: the
preset `accurate`, the fusion `dfl`, and the scores `dfl-rank` and `dfl-consensus`.

The result is a `FoloPrediction`, with `effective` in its JSON as for a detector. Free it with `folo_prediction_free()`.

### Instance segmentation

- `folo_segment_load(model_path, options_json, FoloSegmentModel** out_model)` — options as for `folo_detector_load`,
  without `int8`.
- `folo_segment_info_json(model, out_json)` — `arch`, `family`, `task`, `device`, `adapter`, `precision`,
  `precision_fallback`, `tensor_cores`, `imgsz`, `model_imgsz`, `in_channels`, `num_classes`, `classes`, `num_protos`.
- `folo_segment_predict_image(model, FoloImageView* image, options_json, out_result)`
- `folo_segment_predict_file(model, image_path, options_json, out_result)`
- `folo_segment_result_free(result)` / `folo_segment_free(model)`

`options_json` fields: `conf` (0.25), `iou` (0.7), `imgsz`, `rect` (`false`), `max_det` (300), `nms_kind` (`"standard"`
or `"diou"`), `multi_label`, `per_class_conf`, `conf_inclusive`, `detailed_timing`, `mask_threshold` (0.5),
`mask_format` (`"bits"` or `"bytes"`) and `polygons` (`false`). Presets, box fusion and score rules are for detection
only.

By default the image is padded to an `imgsz` square. `"rect": true` leaves out the padding that it does not need, as
detectors do by default: 1280x720 runs at 640x384 instead of 640x640, which is 40% fewer input pixels. Results can
change, and neither speed nor accuracy has been compared ([VISION.md](VISION.md#shape-of-the-input)). `effective` says
which of the two was used. All models below take `rect` except classifiers.

`FoloSegmentResult` holds `num_detections` boxes in `detections` and as many masks in `masks`. A `FoloMask` covers only
the window of the image that has the object's pixels: `x`, `y`, `width` and `height` place it, `area` counts its pixels,
and `data` points to `height` rows of `stride_bytes`. An empty mask has no window and a `NULL` `data`. All masks lie one
after the other in `mask_data`, so one copy of `mask_data_len` bytes takes them all.

| `mask_format` | Pixel `(column, row)` of the window | Size |
|---|---|---|
| `"bits"` (`FOLO_MASK_BITS`) | `data[row * stride_bytes + column / 8] >> (7 - column % 8) & 1`, as `numpy.unpackbits` reads it | 1 bit per pixel, rows padded to whole bytes |
| `"bytes"` (`FOLO_MASK_BYTES`) | `data[row * stride_bytes + column]`, 0 or 255 | 1 byte per pixel |

While a call runs, each object also takes one bit per pixel of the whole image. Lower `max_det` for very large images.

`FoloSegmentResult.json` has `image`, `boxes`, `timing`, `device`, `precision` and `effective`. A box has the fields of
a detection and `mask` (`x`, `y`, `width`, `height`, `area`). With `polygons`, it also has the mask's outlines as lists
of `[x, y]` in image pixels, largest first.

### Pose estimation

- `folo_pose_load(model_path, options_json, FoloPoseModel** out_model)` — options as for `folo_detector_load`, without
  `int8`.
- `folo_pose_info_json(model, out_json)` — as for segmentation, with `kpt_shape` and `flip_idx` in place of
  `num_protos`.
- `folo_pose_predict_image(model, FoloImageView* image, options_json, out_result)`
- `folo_pose_predict_file(model, image_path, options_json, out_result)`
- `folo_pose_result_free(result)` / `folo_pose_free(model)`

`options_json` fields are those of segmentation without `mask_threshold`, `mask_format` and `polygons`.

`FoloPoseResult` holds `num_detections` boxes in `detections` and all keypoints in one flat `float` array. Keypoint `k`
of detection `i` is `x, y, conf` at `keypoints[(i * kpt_count + k) * kpt_stride]`, in image pixels. `conf` is the
probability that the keypoint is there, and 1 for models that do not predict it. In `FoloPoseResult.json`, each box has
its `keypoints` as a list of `[x, y, conf]`.

On a GPU without `detailed_timing`, `inference_ms` of all these models but classifiers only covers handing the work to
the device, and `postprocess_ms` includes waiting for it.

### Image classification

- `folo_classify_load(model_path, options_json, FoloClassifyModel** out_model)` — options as for `folo_detector_load`,
  without `int8`.
- `folo_classify_info_json(model, out_json)` — as for segmentation, with `embed` (the channels before the last layer) in
  place of `num_protos`.
- `folo_classify_predict_image(model, FoloImageView* image, options_json, out_result)`
- `folo_classify_predict_file(model, image_path, options_json, out_result)`
- `folo_classify_result_free(result)` / `folo_classify_free(model)`

`options_json` fields: `top_k` (5), `imgsz` and `detailed_timing`.

The model sees the central square of the image, scaled to `imgsz`, as in validation. The rest does not count. To
classify another part, such as the box of a detector, pass a view of it:

- `data`: the first pixel of the part.
- `width` and `height`: those of the part.
- `stride_bytes`: the bytes from one row of the whole image to the next. Do not pass `0`, even if the whole image has no
  padding: its rows are `width * bytes per pixel` of the whole image apart.
- `data_len`: the bytes from `data` to the end of the whole image.

`FoloClassifyResult` holds the `num_top` most likely classes in `top`, best first, each with `class_id`, `score` and
`name`. There are `top_k` of them, or all classes if the model has fewer. `scores[class_id]` is the probability of every
class. `FoloClassifyResult.json` has `image`, `top` (`class`, `name`, `score`), `timing`, `device`, `precision` and
`effective` (`imgsz`, `top_k`). It leaves out the other probabilities.

A probability is always a finite number. If a model gives others, because its weights are damaged or too large for
`f16`, the call fails with `FOLO_ERR_INTERNAL`.

`inference_ms` always includes waiting for the device, because the probabilities are read back with it.

### Oriented boxes

- `folo_obb_load(model_path, options_json, FoloObbModel** out_model)` — options as for `folo_detector_load`, without
  `int8`.
- `folo_obb_info_json(model, out_json)` — as for segmentation, with `head_mode` and `has_o2o` in place of `num_protos`.
- `folo_obb_predict_image(model, FoloImageView* image, options_json, out_result)`
- `folo_obb_predict_file(model, image_path, options_json, out_result)`
- `folo_obb_result_free(result)` / `folo_obb_free(model)`

| `options_json` field | Default | Meaning |
|---|---|---|
| `conf` | 0.25 | Lowest score |
| `iou` | 0.45 | Exact IoU of two rotated boxes above which the one with the lower score is dropped |
| `max_det` | 300 | Most boxes per image |
| `classes` | all | Ids or names of the only classes to look for, such as `[0, "ship"]` |
| `agnostic_nms` | `false` | Let boxes of different classes drop each other |
| `imgsz` | the model's | Side of the square input |
| `rect` | `false` | Leave out the padding that the image does not need, as for [segmentation](#instance-segmentation) |
| `detailed_timing` | `false` | Wait for the device before `inference_ms` ends |

`classes` applies before `iou` and `max_det`, so objects of other classes neither drop a wanted box nor use up
`max_det`. The letters A to Z in a name match in either case, but an exact name wins. An unknown class is an error, and
an empty list finds nothing. Models with a one-to-one head (`head_mode` is `"o2o"`) run no NMS, so `iou` and
`agnostic_nms` do nothing.

A `FoloObbDetection` has the centre `cx, cy`, the sides `w` and `h`, and `angle` in radians in `[0, π/2)`: `w` lies
along the angle, which turns clockwise on screen, as in OpenCV. `corners` has the same box as `x0, y0, …, x3, y3` in
drawing order. All are in image pixels, and corners can lie outside the image. `FoloObbResult.json` has `image`,
`boxes`, `timing`, `device`, `precision` and `effective`. A box has `class`, `name`, `score`, `cx`, `cy`, `w`, `h`,
`angle` and `corners` as a list of `[x, y]`.

### Semantic segmentation

- `folo_semseg_load(model_path, options_json, FoloSemsegModel** out_model)` — options as for `folo_detector_load`,
  without `int8`.
- `folo_semseg_info_json(model, out_json)` — as for instance segmentation, with `ignore_index` (what the training masks call a
  pixel without a class) in place of `num_protos`.
- `folo_semseg_predict_image(model, FoloImageView* image, options_json, out_result)`
- `folo_semseg_predict_file(model, image_path, options_json, out_result)`
- `folo_semseg_result_free(result)` / `folo_semseg_free(model)`

`options_json` fields: `imgsz`, `detailed_timing` and `rect` (`false`), which leaves out the padding that the image does
not need, as for [instance segmentation](#instance-segmentation). The map has the size of the image either way.

`FoloSemsegResult.class_map` has one byte for each pixel of the image, row by row without padding:
`class_map[y * width + x]` is the pixel's class id. Every pixel gets the class with the highest score, so the map never
holds `ignore_index`. `shares` lists the classes that have pixels, the largest first: `class_id`, `pixels`, `fraction`
(of the image, 0 to 1) and `name`. `FoloSemsegResult.json` has `image`, `classes` (`class`, `name`, `pixels`,
`fraction`), `timing`, `device`, `precision` and `effective` (`imgsz`, `rect`). It leaves out the map.

The map takes time and memory for every pixel of the image. If a coarser map is enough, pass a smaller image.

### Depth

- `folo_depth_load(model_path, options_json, FoloDepthModel** out_model)` — options as for `folo_detector_load`,
  without `int8`.
- `folo_depth_info_json(model, out_json)` — as for instance segmentation, with `min_depth` and `max_depth`, the range
  of the model, in place of `num_protos`. `classes` is empty.
- `folo_depth_predict_image(model, FoloImageView* image, options_json, out_result)`
- `folo_depth_predict_file(model, image_path, options_json, out_result)`
- `folo_depth_result_free(result)` / `folo_depth_free(model)`

`options_json` fields: `imgsz`, `detailed_timing` and `rect` (`false`), which leaves out the padding that the image does
not need, as for [instance segmentation](#instance-segmentation). The map has the size of the image either way.

`FoloDepthResult.depth` has one `float` for each pixel of the image, row by row without padding:
`depth[y * width + x]` is how far away it is, in the unit of the training data (metres for metric data). `min_depth`,
`max_depth` and `mean_depth` are those of this map. `FoloDepthResult.json` has `image`, `depth` (`min`, `max`,
`mean`), `timing`, `device`, `precision` and `effective` (`imgsz`, `rect`). It leaves out the map.

If a semantic segmentation or depth model gives values that are not finite numbers, because its weights are damaged or
too large for `f16`, the call fails with `FOLO_ERR_INTERNAL`.

### How close results are to the Rust API

Detection, both kinds of segmentation, pose and depth give exactly the results of the Rust API. Classification and
oriented boxes scale pixels to `[0, 1]` as detection does, and `FoloClassifier::predict` and the Rust
`FoloObbModel::predict` round this scaling differently in the last bit. Their scores and boxes can therefore differ
in the last digits. When two classes or boxes are almost equal, or a score is very close to `conf`, this can also
change which one is in the result.

### Tracking & model export

- `folo_tracker_new(options_json, out_tracker)` — a ByteTrack tracker. Options: `high_thresh`, `low_thresh`,
  `new_track_thresh`, `match_iou`, `second_match_iou`, `tentative_match_iou`, `track_buffer`, `min_hits`, `class_aware`.
- `folo_tracker_new_kind(kind, options_json, out_tracker)` — a tracker of any kind. All accept the options above, but
  OC-SORT uses `low_thresh` and `second_match_iou` only with `use_low_scores`, and `tentative_match_iou` never. An
  option of another kind is an error:

  | `kind` | For | More options |
  |---|---|---|
  | `FOLO_TRACKER_BYTETRACK` (0) | a camera that stands still | |
  | `FOLO_TRACKER_BOTSORT` (1) | a moving camera, or objects that look different | `gmc` (`"sparse_block_flow"`, or `"none"`), `fuse_score`, `with_reid`, `proximity_iou`, `appearance_dist`, `appearance_momentum`, `duplicate_iou` |
  | `FOLO_TRACKER_OCSORT` (2) | objects that turn, cross and disappear for a while | `gmc` (`"none"`, or `"sparse_block_flow"`), `delta_t`, `inertia`, `use_low_scores` |
- `folo_tracker_update(tracker, detections, num_detections, out_tracks)` — returns `FoloTrackList` with C structs
  (`track_id`, `age`, `hits`, `class_id`, `score`, `x1`, `y1`, `x2`, `y2`), `frame_id`, and `FoloTrackList.json`
  (`frame_id`, `active_count`, `lost_count`, `tracks`, and `sources`). `sources[i]` is the index in `detections` of the one
  that `tracks[i]` was matched to in this frame, for its mask or anything else you have for it. Older libraries leave
  `sources` out.
- `folo_tracker_update_pixels(tracker, detections, num_detections, FoloImageView* frame, out_tracks)` — the same with
  the frame that the detections are from. `gmc` finds the camera's motion in it, and `with_reid` compares the objects'
  colors. Without pixels (`folo_tracker_update`, or a `NULL` frame), BoT-SORT and OC-SORT still work, but by position
  alone. Tightly packed RGB is read in place, and so is tightly packed BGR unless `with_reid` is on. Other layouts are
  copied to packed RGB once. A tracker that has no use for pixels only checks that the view is valid.
- `folo_tracker_skip_frames(tracker, frames)` — says before an update that `frames` camera frames passed without a
  detection, for example because your program had to drop them. Every track then moves and ages by them too, so an
  object that moved on can keep its ID ([VISION.md](VISION.md#multi-object-tracking)). From then on `frame_id`, `age`
  and `track_buffer` count camera frames, so do not use `frame_id` as an index of your results. The frame of the update
  itself does not count: with numbered frames, pass `number - last - 1`, or 0 if the camera starts counting again. If
  the same frame comes twice, leave the second one out, since every update counts as a frame. Calls add up, an update
  that returns an error does not use them up, and a reset clears them. The number is signed: a negative one is
  `FOLO_ERR_INVALID_CONFIG` and changes nothing. Without a call every result stays as it is.
- `folo_tracker_reset(tracker)` / `folo_tracker_free(tracker)` / `folo_track_list_free(list)`.
- `folo_export(model_path, format, output_path, options_json, out_json)` — `format` is `"folo"`, `"folo-f16"`,
  `"weights"`, or `"onnx"`. Writes atomically via a sibling temporary file and overwrites `output_path` if it already
  exists. Preserves `folo.coco_fit` metadata across `.folo` exports (stripping `folo.quant` on `folo-f16`). ONNX-only
  options: `imgsz`, `frame` (`[width, height]` of a camera's pictures, which gives the graph their shape instead of a
  square; not with `dynamic` or `dynamic_hw`), `batch`, `dynamic`, `dynamic_batch`, `dynamic_hw`, `half`,
  `project_neck`, `decode`, `max_det`, `head`. `out_json` may be `NULL`; when non-`NULL`, returns summary JSON (`path`,
  `bytes`, `format`, `dtype`, `fused`, `source`, `arch`, `classes`, `coco_fit`, `seconds`, plus ONNX fields such as
  `opset`, `imgsz` (the longer side), `height`, `width`, `inputs` and `outputs`). A checkpoint whose averaged weights do
  not match their [checksum](FORMAT.md#checksum-of-a-checkpoint) is refused (`invalid_weights`).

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

## Masks and tracks of an OpenCV frame

```c
/* `bgr` is `rows` rows of `cols` BGR pixels, `step` bytes apart (cv::Mat's data, rows, cols and step). */
int32_t outline_and_track(const FoloSegmentModel* model, FoloTracker* tracker,
                          const uint8_t* bgr, uint32_t cols, uint32_t rows, size_t step) {
    /* The last row ends with its pixels, so this also holds for a cv::Mat that is a region of a larger one. */
    FoloImageView frame = {bgr, step * (rows - 1) + cols * (size_t)3, cols, rows, FOLO_PIXEL_BGR24, step};

    FoloSegmentResult* found = NULL;
    int32_t status = folo_segment_predict_image(model, &frame, "{\"mask_format\":\"bytes\"}", &found);
    if (status != FOLO_OK) return status;
    for (size_t i = 0; i < found->num_detections; ++i) {
        const FoloMask* m = &found->masks[i];
        printf("class=%u: %llu pixels at (%u, %u)\n", found->detections[i].class_id,
               (unsigned long long)m->area, m->x, m->y);
    }

    FoloTrackList* tracks = NULL;
    status = folo_tracker_update_pixels(tracker, found->detections, found->num_detections, &frame, &tracks);
    if (status == FOLO_OK) printf("%zu tracks\n", tracks->count);
    folo_track_list_free(tracks);
    folo_segment_result_free(found);
    return status;
}
```

Create the tracker once with `folo_tracker_new_kind(FOLO_TRACKER_BOTSORT, NULL, &tracker)`.

## Class and oriented boxes of a frame

```c
/* `classifier` and `obb` come from folo_classify_load() and folo_obb_load(). `frame` is as above. */
int32_t classify_and_find_ships(const FoloClassifyModel* classifier, const FoloObbModel* obb,
                                const FoloImageView* frame) {
    FoloClassifyResult* scene = NULL;
    int32_t status = folo_classify_predict_image(classifier, frame, "{\"top_k\":3}", &scene);
    if (status != FOLO_OK) return status;
    for (size_t i = 0; i < scene->num_top; ++i) {
        printf("%s: %.1f%%\n", scene->top[i].name, 100.0 * scene->top[i].score);
    }
    folo_classify_result_free(scene);

    FoloObbResult* ships = NULL;
    status = folo_obb_predict_image(obb, frame, "{\"classes\":[\"ship\"],\"conf\":0.4}", &ships);
    if (status != FOLO_OK) return status;
    for (size_t i = 0; i < ships->num_detections; ++i) {
        const FoloObbDetection* s = &ships->detections[i];
        printf("ship at (%.0f, %.0f), %.0f x %.0f, turned %.2f rad\n", s->cx, s->cy, s->w, s->h, s->angle);
    }
    folo_obb_result_free(ships);
    return FOLO_OK;
}
```

## Ground and distances of a frame

```c
/* `semseg` and `depth` come from folo_semseg_load() and folo_depth_load(). `frame` is as above. */
int32_t road_ahead(const FoloSemsegModel* semseg, const FoloDepthModel* depth, const FoloImageView* frame) {
    FoloSemsegResult* ground = NULL;
    int32_t status = folo_semseg_predict_image(semseg, frame, NULL, &ground);
    if (status != FOLO_OK) return status;
    for (size_t i = 0; i < ground->num_shares; ++i) {
        printf("%s: %.1f%% of the image\n", ground->shares[i].name, 100.0 * ground->shares[i].fraction);
    }

    FoloDepthResult* far = NULL;
    status = folo_depth_predict_image(depth, frame, NULL, &far);
    if (status == FOLO_OK) {
        /* Both maps have the size of the frame, so one index fits both. */
        size_t middle = (size_t)(frame->height - 1) * frame->width + frame->width / 2;
        printf("class %u at the bottom, %.1f away\n", ground->class_map[middle], far->depth[middle]);
    }
    folo_depth_result_free(far);
    folo_semseg_result_free(ground);
    return status;
}
```
