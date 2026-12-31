# Python SDK (`folo`)

The native FOLO Python SDK (`python/folo/`) gives Python 3.9–3.13 applications direct, typed access to FOLO's Rust
object detection, hardware preset profiling, ByteTrack multi-object tracking, and `.folo`/ONNX export engine over
[`folo-ffi`](FFI.md) (`ctypes`).

- **Zero required dependencies**: installs and runs on Python 3.9–3.13 stdlib alone — no PyTorch, ONNX Runtime,
  CUDA, or CPython C-extension build toolchain (`python3-dev` / `maturin`).
- **Optional NumPy & Pillow interop**: pass C-contiguous or row-strided HWC `uint8` RGB or RGBA `numpy.ndarray`
  buffers and, with Pillow 13 or newer, most `PIL.Image.Image` objects directly to Rust with zero extra buffer copy, or
  pass file paths or raw byte buffers.
- **Exact parity with `folo predict`**: shares the same `folo-vision` engine, `fast` / `balanced` / `accurate`
  presets, `folo.coco_fit` metadata rules, and `folo profile` hardware benchmarking.

## Install a release wheel

Each [release](https://github.com/himent12/folo/releases) with binaries has one wheel per platform, once one is
published as `latest` ([RELEASE.md](RELEASE.md)); until then, use a checkout as below. A wheel holds the SDK, the
native library and the `folo` program with Studio embedded, so it needs no Rust and no other package:

```sh
pip install https://github.com/himent12/folo/releases/download/v0.1.0/folo-0.1.0-py3-none-manylinux_2_17_x86_64.whl
python -c "import folo; print(folo.devices())"
folo doctor
```

| system | end of the wheel's name |
|---|---|
| Windows x64 | `win_amd64.whl` |
| Linux x86_64, glibc 2.17 or newer | `manylinux_2_17_x86_64.whl` |
| Linux arm64, glibc 2.17 or newer | `manylinux_2_17_aarch64.whl` |
| macOS 11 or newer on Apple silicon, when the release has it | `macosx_11_0_arm64.whl` |

The version is in the file name, so there is no `latest` link: take the address from the release page. Add extras as
`pip install "folo[numpy] @ https://github.com/..."`. The wheels are not on PyPI, so `pip install folo` does not get
them. Alpine Linux (musl) has no wheel.

To build the wheel of your own machine from a checkout, see [scripts/README.md](../scripts/README.md#build_wheelpy).

## Setup from a checkout

```sh
# 1. Build the native C-ABI shared library
cargo build --release -p folo-ffi

# 2. Install the Python package (editable), or set PYTHONPATH=python
pip install -e python
```

Optional runtime extras:

```sh
pip install -e "python[numpy]"   # optional NumPy interop
pip install -e "python[pillow]"  # optional Pillow interop
pip install -e "python[all]"     # both
```

### Native library discovery order

`folo` locates `folo_ffi.dll` (Windows), `libfolo_ffi.so` (Linux), or `libfolo_ffi.dylib` (macOS) automatically in
this order and verifies `folo_abi_version() == 1` on load:

1. Explicit `lib="/path/to/libfolo_ffi.so"` keyword argument on `Detector`, `Tracker`, `devices`, or `export`.
2. `FOLO_LIB` environment variable (exact file path or directory containing the library).
3. Bundled wheel locations (`folo/_libs/` or `folo/`).
4. `CARGO_TARGET_DIR/{release,fast,debug}/` and repository `target/{release,fast,debug}/`.
5. Platform system library search path.

## Quick start

```python
import folo

# Inspect available CPU / GPU devices
report = folo.devices()
print("default:", report.default_device)
for dev in report.devices:
    print(f"  {dev.id}: {dev.name} ({dev.backend}, f16={dev.shader_f16})")

# Load a v1 (folo-n) or v2 (folo-s / folo2-*) .folo checkpoint
with folo.Detector("folo-n.folo", device="auto", precision="f32") as det:
    print(det.info.family, det.info.checkpoint_profile, len(det.classes))

    # Single-image prediction (defaults to preset="balanced")
    res = det.predict("photo.jpg", preset="balanced", conf=0.25)
    print(f"{len(res)} detections in {res.timing.total_ms:.2f} ms")
    for box in res:
        print(f"  {box.class_name} ({box.class_id}): {box.conf:.3f} xyxy={box.xyxy} xywh={box.xywh}")

    # Shorthand call syntax
    fast_res = det("photo.jpg", preset="fast")

    # Batched prediction (homogeneous path or buffer batches run as one native batch call)
    batch = det.predict_batch(["a.jpg", "b.jpg"], preset="balanced")
```

## Accepted image sources (`source`)

`Detector.predict`, `Detector.predict_batch`, and `Detector.profile` accept any of:

| Source type | Notes |
|---|---|
| `str` / `pathlib.Path` | Image file decoded natively by `folo-data` (JPEG, PNG, BMP, WebP). |
| `numpy.ndarray` | HWC `uint8` RGB (`C=3`) or RGBA (`C=4`). C-contiguous and row-strided RGB/RGBA slices (such as `img[y1:y2, x1:x2]`) pass a borrowed pointer to Rust with **zero extra copy**. Pass `bgr=True` for OpenCV BGR/BGRA frames. |
| `PIL.Image.Image` | Uses `RGB` / `RGBA` directly; other modes (e.g. `L`, `P`) convert automatically. Pillow 13.0 and newer lend their pixels with **zero extra copy**, except images over Pillow's 16 MiB block size (about 4 megapixels), which are copied. Older versions always copy: their export can crash the process. |
| `folo.ImageInput(data, width, height, channels=3, stride_bytes=0, bgr=False)` | Raw `bytes`, `bytearray`, or `memoryview` buffer with explicit geometry and optional row stride. |
| `(buffer, width, height[, channels[, stride_bytes]])` | Compact tuple shorthand for `ImageInput`. |

For OpenCV, pass the frame directly to `det.predict(frame, bgr=True)`. The SDK swaps red and blue in a
separate packed RGB or RGBA buffer, preserving alpha, and leaves the frame unchanged. It uses OpenCV for the swap when
your program has imported `cv2`, then NumPy, then the standard library; the pixels are the same. You can pass cropped
or stepped views without making a contiguous copy first.

**Do not change a borrowed image until the call returns**, also not from another thread. With `bgr=True`, and for arrays
and views whose rows are not contiguous, the SDK reads a copy instead. Otherwise it borrows:

- NumPy arrays, `bytearray`s and writable `memoryview`s, always. Copy them yourself if your iterator reuses one buffer
  for every frame.
- Pillow images (13.0 and newer) and, with NumPy imported, read-only `memoryview`s: in `predict` and `profile`, and in
  `predict_batch` when you pass a list or tuple of only paths, NumPy arrays, Pillow's own image types, `ImageInput`s and
  buffer tuples. From any other iterable, or next to an object of another type, it copies these two as it reads them:
  iterators such as `PIL.ImageSequence` decode every frame into the same image, and a custom object's `tobytes()` may
  change an image before it in the list.

## Hardware latency-budget profiling

`Detector.profile(...)` mirrors [`folo profile`](CLI.md) — measuring `fast`, `balanced`, and `accurate` on the
detector's live CPU or GPU and recommending the highest-accuracy preset that fits `budget_ms`:

```python
with folo.Detector("folo-s.folo", device="auto") as det:
    prof = det.profile(budget_ms=15.0)  # source=None uses FOLO's deterministic synthetic probe
    print(f"recommended={prof.recommended} meets_budget={prof.meets_budget}: {prof.reason}")
    for entry in prof.presets:
        print(f"  {entry.preset:8s} median={entry.median_ms:.2f} ms ({entry.fps:.1f} FPS)")
```

## ByteTrack multi-object tracking

Feed `PredictionResult` objects directly into `folo.Tracker`:

```python
with folo.Detector("folo-n.folo") as det, folo.Tracker(track_buffer=30, min_hits=1) as trk:
    for frame in frames:  # paths, NumPy arrays, or PIL images
        pred = det.predict(frame, preset="fast")
        tracked = trk.update(pred)
        for obj in tracked:
            print(f"id={obj.track_id} {obj.class_name} hits={obj.hits} box={obj.xyxy}")
    trk.reset()
```

`Tracker.update` also accepts lists of `DetectionBox`, 6-tuples `(x1, y1, x2, y2, score, class_id)`, or dicts with
`x1/y1/x2/y2/score|conf/class_id|class`.

## Model export (`folo.coco_fit` preserved)

```python
import folo

# Fused FP16 .folo checkpoint (preserves folo.coco_fit metadata)
exp = folo.export("folo-n.folo", "folo-f16", "folo-n-f16.folo")
print(exp.bytes, exp.coco_fit)

# ONNX opset 17 with dynamic batch axis
onnx_exp = folo.export("folo-s.folo", "onnx", "folo-s.onnx", imgsz=640, dynamic_batch=True)
print(onnx_exp.opset, onnx_exp.bytes)
```

Supported formats: `"folo"` (fused `f32`), `"folo-f16"` (fused `f16`), `"weights"` (unfused `f32`), and `"onnx"`
(opset 17, with optional `imgsz`, `batch`, `dynamic`, `dynamic_batch`, `dynamic_hw`, `half`, `project_neck`,
`decode`, `max_det`, and `head`).

## Resource management, types, and errors

- **Deterministic cleanup**: use `with folo.Detector(...) as det:` and `with folo.Tracker(...) as trk:`, or call
  `.close()` explicitly (idempotent). Finalizers (`__del__`) also release native handles on GC, and every per-call
  native prediction/JSON buffer is freed immediately in `finally:` blocks.
- **Typed results** (`folo/py.typed`): `DetectionBox` (`.xyxy`, `.xywh`, `.tlwh`, `.area`, `.conf`/`.score`,
  `.class_id`, `.class_name`, `.track_id`, `.age`, `.hits`), `Timing`, `EffectiveInference`, `PredictionResult`,
  `TrackResult`, `DeviceInfo`, `DevicesReport`, `DetectorInfo`, `PresetProfileEntry`, `ProfileReport`,
  `ExportResult`. `.raw_json` of a prediction or track result is parsed the first time you read it, so a loop that
  only uses the typed fields does not pay for it.
- **Exception hierarchy**: every native error raises a typed subclass of `folo.FoloError` carrying `.status`
  (`FoloStatus`) and `.code` (snake_case): `FoloLibraryNotFoundError`, `FoloAbiMismatchError`,
  `FoloNullPointerError`, `FoloInvalidUtf8Error`, `FoloInvalidConfigError`, `FoloInvalidHandleError`,
  `FoloInvalidImageError`, `FoloInvalidWeightsError`, `FoloIoError`, `FoloDeviceNotFoundError`,
  `FoloGpuOomError`, `FoloNotSupportedError`, `FoloInternalError`, and `FoloPanicError`.

## Testing

```sh
cargo build -p folo-ffi -p folo-cli
PYTHONPATH=python python -m unittest discover -s python/tests -p "test_*.py" -v
```

If you also have a `target/release/` build alongside a newer `target/debug/` build, pass `FOLO_LIB` (and optionally
`FOLO_CLI`) explicitly so discovery pins the intended binary. Set `FOLO_REAL_CHECKPOINTS_DIR` to a folder containing
`folo-n.folo`, `folo-s.folo`, and `coco_139_rgb.png` to run the published `models-v2` CPU + GPU exact parity,
tracking, `folo.coco_fit` export, and 200-call soak tests too.

`python python/benchmarks/bench_sdk.py --baseline <other checkout>/python` compares the SDK's own time per frame (image
conversion, options, results, tracking) with another checkout, taking turns in one process. It needs only the standard
library, times NumPy, Pillow and OpenCV input when they are installed, and with `--weights` times real predictions.
