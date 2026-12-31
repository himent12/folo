# folo-ffi

`folo-ffi` exposes FOLO's native Rust object detection, hardware preset profiling, ByteTrack multi-object tracking,
and `.folo`/ONNX export engine through a versioned, panic-safe **C99/C++ ABI shared library** (`cdylib` + `rlib`)
with zero CPython or external ML framework linker dependencies.

The public C header lives at [`include/folo.h`](include/folo.h), and [docs/FFI.md](../../docs/FFI.md) is the full
ABI, memory-ownership, error-handling, and integration guide.

## Where things are

| Path | What it holds |
|---|---|
| `include/folo.h` | Self-contained C99/C++ header (`FOLO_ABI_VERSION`, `FoloStatus`, `FoloDetector`, `FoloTracker`, `FoloPrediction`, `FoloBatchPrediction`, `FoloImageView`, `FoloTrackList`, and every exported `folo_*` symbol) |
| `src/lib.rs` | Exported `extern "C"` symbols (`folo_abi_version`, `folo_version`, `folo_last_error`, `folo_last_error_code`, `folo_clear_error`, `folo_string_free`, `folo_devices_json`, `folo_detector_*`, `folo_prediction_free`, `folo_batch_prediction_free`, `folo_tracker_*`, `folo_track_list_free`, `folo_export`) |
| `src/error.rs` | `FoloStatus` (`#[repr(i32)]`), TLS-teardown-safe `LAST_ERROR`, `catch_unwind` FFI panic guard, and safe UTF-8/out-pointer/CString helpers |
| `src/types.rs` | `#[repr(C)]` FFI structs and leak-free RAII staging for single/batch/track allocations |
| `src/ingest.rs` | Overflow-checked `FoloImageView` validation, which borrows the caller's RGB, RGBA or strided pixels as a `folo_vision::predict::ImageView` |
| `src/results.rs` | The JSON of predictions, batches and track lists, written straight into one buffer with the exact bytes `serde_json` gives |
| `src/device.rs` | Physical wgpu GPU enumeration (`folo_devices_json`), multi-GPU `auto`/`cpu`/`gpu:<n>` backend registration honoring `FOLO_GPU_ADAPTER`, and `f32`/`f16`/`int8` precision resolution |
| `src/options.rs` | Strict (`deny_unknown_fields`) JSON parsers for load, predict (with `folo_vision::preset::bindings` and `resolve_inference`), profile, tracker, and export options |
| `src/detector.rs` | Thread-safe opaque handle table for `FoloDetector`, `.folo` loading (`folo-*` and `folo2-*`, including CPU `int8`), single/batch prediction, bounded parallel decoding of filename batches, and hardware preset profiling |
| `src/tracker.rs` | Thread-safe opaque handle table for `FoloTracker` over `folo_vision::ByteTracker` |
| `src/export.rs` | Atomic `.folo` (`folo`, `folo-f16`, `weights`) and ONNX (opset 17) export preserving `folo.coco_fit` metadata |
| `benches/bridge.rs` | C ABI latency and throughput: caller frames (640x640 to 4K, RGB, RGBA and strided), two threads on one detector, result JSON, tracker updates and JPEG batches from disk |
| `tests/ffi/` | Integration test binary (`main.rs`, `soundness.rs`, `predict.rs`, `tracker_export.rs`, `real_models.rs`) |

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
