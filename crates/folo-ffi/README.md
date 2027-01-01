# folo-ffi

`folo-ffi` exposes FOLO's native Rust object detection, instance segmentation, pose estimation, image classification,
oriented boxes, semantic segmentation, depth estimation, hardware preset profiling, multi-object tracking (ByteTrack,
BoT-SORT, OC-SORT) and `.folo`/ONNX export engine through a versioned, panic-safe **C99/C++ ABI shared library**
(`cdylib` + `rlib`) with zero CPython or external ML framework linker dependencies.

The public C header lives at [`include/folo.h`](include/folo.h), and [docs/FFI.md](../../docs/FFI.md) is the full
ABI, memory-ownership, error-handling, and integration guide.

## Where things are

| Path | What it holds |
|---|---|
| `include/folo.h` | Self-contained C99/C++ header: `FOLO_ABI_VERSION`, `FoloStatus`, the enums for pixel formats, mask formats and tracker kinds, all handles and structs, and every exported `folo_*` symbol |
| `src/lib.rs` | Exported `extern "C"` symbols (`folo_abi_version`, `folo_version`, `folo_last_error`, `folo_last_error_code`, `folo_clear_error`, `folo_string_free`, `folo_devices_json`, `folo_model_inspect_task`, `folo_detector_*`, `folo_postprocess`, `folo_prediction_free`, `folo_batch_prediction_free`, `folo_segment_*`, `folo_pose_*`, `folo_classify_*`, `folo_obb_*`, `folo_semseg_*`, `folo_depth_*`, `folo_tracker_*`, `folo_track_list_free`, `folo_export`) |
| `src/error.rs` | `FoloStatus` (`#[repr(i32)]`), TLS-teardown-safe `LAST_ERROR`, `catch_unwind` FFI panic guard, and safe UTF-8/out-pointer/CString helpers |
| `src/types.rs` | `#[repr(C)]` FFI structs and enums, the handle registry, and the allocation and release of every result |
| `src/ingest.rs` | Overflow-checked `FoloImageView` validation, which borrows the caller's RGB, RGBA, BGR or BGRA pixels, or their central square, as a `folo_vision::predict::ImageView`, and packed pixels for the trackers |
| `src/results.rs` | The JSON of predictions, batches and track lists, written straight into one buffer with the exact bytes `serde_json` gives |
| `src/device.rs` | Physical wgpu GPU enumeration (`folo_devices_json`), multi-GPU `auto`/`cpu`/`gpu:<n>` backend registration honoring `FOLO_GPU_ADAPTER`, and `f32`/`f16`/`int8` precision resolution |
| `src/options.rs` | Strict (`deny_unknown_fields`) JSON parsers for load, predict (with `folo_vision::preset::bindings` and `resolve_inference`), segmentation and pose, classification, oriented boxes, class and depth maps, `folo_postprocess`, profile, tracker, and export options |
| `src/detector.rs` | Thread-safe opaque handle table for `FoloDetector`, `.folo` loading (`folo-*` and `folo2-*`, including CPU `int8`), single/batch prediction, bounded parallel decoding of filename batches, and hardware preset profiling |
| `src/postprocess.rs` | `folo_postprocess`: the boxes of a detector that another runtime ran, chosen by the rules of the presets without the box distribution |
| `src/task/` | All tasks but detection. `mod.rs`: loading, prediction and timing that they share, and `folo_model_inspect_task`. `segment.rs`: masks cut to their window and packed. `pose.rs`: keypoints. `classify.rs`: class probabilities and the best classes. `obb.rs`: oriented boxes and the class filter. `semseg.rs`: the class of every pixel and how much each class covers. `depth.rs`: the depth of every pixel |
| `src/tracker.rs` | Thread-safe opaque handle table for `FoloTracker` over `folo_vision::MultiObjectTracker`, updates with a frame's pixels, and skipped frames |
| `src/export.rs` | Atomic `.folo` (`folo`, `folo-f16`, `weights`) and ONNX (opset 17) export preserving `folo.coco_fit` metadata |
| `benches/bridge.rs` | C ABI latency and throughput: caller frames (640x640 to 4K, RGB, RGBA, BGR, BGRA and strided), two threads on one detector, result JSON, tracker updates and JPEG batches from disk |
| `tests/ffi/` | Integration test binary (`main.rs`, `header.rs`, `soundness.rs`, `predict.rs`, `postprocess.rs`, `tasks.rs`, `classify_obb.rs`, `semseg_depth.rs`, `rect.rs`, `trackers.rs`, `tracker_export.rs`, `real_models.rs`). `header.rs` lets the C compilers on the machine check `folo.h` against the Rust layouts |

## Building & testing

```sh
cargo build --release -p folo-ffi
cargo test -p folo-ffi
```

The release build emits the native shared library under `target/release/`:
- Windows: `folo_ffi.dll` (plus `folo_ffi.dll.lib`)
- Linux: `libfolo_ffi.so`
- macOS: `libfolo_ffi.dylib`

`cargo bench -p folo-ffi --bench bridge` times the C ABI end to end and separates what it adds around the predictor
(option parsing, result structs and JSON) and what it takes from caller pixels to the network input.
`FOLO_BENCH_ONLY=tracker` runs one of its five sections. The file's header lists them and the environment variables.

## Further reading

- [FFI.md](../../docs/FFI.md): C ABI reference, memory safety guarantees, JSON option schemas, and C/C++ examples.
- [ARCHITECTURE.md](../../docs/ARCHITECTURE.md): how `folo-ffi` fits into the workspace.
- Neighbours: [folo-vision](../folo-vision/README.md), [folo-gpu](../folo-gpu/README.md), [folo-wasm](../folo-wasm/README.md).
