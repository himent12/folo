# Python SDK (`folo`)

The native FOLO Python SDK (`python/folo/`) gives Python 3.9–3.13 applications direct, typed access to FOLO's Rust
object detection, hardware preset profiling, ByteTrack multi-object tracking, and `.folo`/ONNX export engine over
[`folo-ffi`](FFI.md) (`ctypes`).

There are two ways to use it:

- [`folo.Folo`](#one-object-for-everything-folofolo) (also `folo.YOLO`): one object that predicts, tracks, validates,
  trains, profiles and exports. Start here.
- [`folo.Detector`](#the-detector-directly) and [`folo.Tracker`](#bytetrack-multi-object-tracking): the native handles
  that `Folo` is built on, with nothing in between.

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
pip install https://github.com/himent12/folo/releases/download/v0.1.0/folo-0.1.0-py3-none-manylinux_2_28_x86_64.whl
python -c "import folo; print(folo.devices())"
folo doctor
```

| system | end of the wheel's name |
|---|---|
| Windows x64 | `win_amd64.whl` |
| Linux x86_64, glibc 2.28 or newer | `manylinux_2_28_x86_64.whl` |
| Linux arm64, glibc 2.28 or newer | `manylinux_2_28_aarch64.whl` |
| macOS 11 or newer on Apple silicon, when the release has it | `macosx_11_0_arm64.whl` |

The version is in the file name, so there is no `latest` link: take the address from the release page. Add extras as
`pip install "folo[numpy] @ https://github.com/..."`. The wheels are not on PyPI, so `pip install folo` does not get
them. Alpine Linux (musl) has no wheel.

To build the wheel of your own machine from a checkout, see [scripts/README.md](../scripts/README.md#build_wheelpy).

## Setup from a checkout

```sh
# 1. Build the native C-ABI shared library
cargo build --release -p folo-ffi

# 2. For training, validation, videos, downloads and int8 weights, build the folo program too
cargo build --release -p folo-cli

# 3. Install the Python package (editable), or set PYTHONPATH=python
pip install -e python
```

Optional runtime extras:

```sh
pip install -e "python[numpy]"   # optional NumPy interop
pip install -e "python[pillow]"  # optional Pillow interop, and drawing
pip install -e "python[pandas]"  # optional Results.to_df()
pip install -e "python[all]"     # all three
```

The extras `openvino`, `ncnn` and `mnn` install the converters of those [export formats](#deployment-formats).

### Native library discovery order

`folo` locates `folo_ffi.dll` (Windows), `libfolo_ffi.so` (Linux), or `libfolo_ffi.dylib` (macOS) automatically in
this order and verifies `folo_abi_version() == 1` on load:

1. Explicit `lib="/path/to/libfolo_ffi.so"` keyword argument on `Detector`, `Tracker`, `devices`, or `export`.
2. `FOLO_LIB` environment variable (exact file path or directory containing the library).
3. Bundled wheel locations (`folo/_libs/` or `folo/`).
4. `CARGO_TARGET_DIR/{release,fast,debug}/` and repository `target/{release,fast,debug}/`.
5. Platform system library search path.

The `folo` program is looked up in a similar order: the `cli=` argument of `Folo`, `FOLO_CLI`, the package (`folo/_bin/`),
the same `target` folders, then `PATH`.

## One object for everything: `folo.Folo`

```python
import folo

model = folo.Folo("folo-n", auto_download=True)  # or a file: folo.Folo("runs/train/weights/best.folo", device="gpu:0")

result = model("photo.jpg", conf=0.3)            # the same as model.predict(...)
print(result.verbose())                          # 2 person, 1 dog, 14.2 ms
for box in result.boxes:
    print(box.class_name, box.conf, box.xyxy)
result.save("photo-boxes.jpg")                   # needs Pillow

metrics = model.val("data.yaml")
print(metrics.map50_95, metrics.per_class[0].name)

run = model.train("data.yaml", epochs=50, on_event=print)
print(run.best_weights, run.metrics.map50_95)    # and `model` now uses the best weights

model.export("onnx", dynamic=True)
model.close()                                    # or: with folo.Folo("folo-n") as model:
```

`weights` is a `.folo` file or a published name (`folo weights list`). A name that is not in the weight cache is only
downloaded with `auto_download=True`, which runs `folo weights pull`. `pretrained=False` takes an architecture such as
`folo2-n` instead and trains it from scratch. The network is loaded the first time this process needs it, so an object
that only trains, validates or exports takes no memory for it.

### Predict

`model.predict(source, conf=, iou=, preset=, batch=1, stream=False, save=False, save_dir=)` takes every
[image source](#accepted-image-sources-source) and every option of `Detector.predict`, and also:

| `source` | Returns |
|---|---|
| one image | one `Results` |
| a folder (searched recursively, in name order), a list, or an `(N, H, W, C)` array | a list |
| an iterator of frames | a list, or with `stream=True` a generator that holds one batch in memory at a time |
| a video file, or an `http(s)://` or `rtsp(s)://` stream | the same, one `Results` per frame |

Videos run through the `folo` program and ffmpeg, without the native library. They also take the options of
`folo predict`, such as `vid_stride=2` or `max_frames=100`. Their results hold no pixels, so `plot()` does not work on
them, but `save=True` writes one annotated MP4. A camera has no end, so a URL needs `stream=True` or `max_frames`,
unless it is an `http(s)://` one that names a video file.

The program runs until the last frame, or until the generator is closed. That happens by itself when you leave a loop
written as `for result in model.track(..., stream=True)`. If you keep the generator in a variable, close it:

```python
from contextlib import closing

with closing(model.track("clip.mp4", stream=True)) as results:
    for result in results:
        if 7 in result.boxes.id:
            break                                # the program finishes its frame and stops here
```

`save=True` writes annotated copies to a new `runs/predict` or `runs/track` folder, `save_dir=` to a folder of your
choice. No input image is ever replaced. Frames without a name become `image_000000.jpg` and so on, always with a number that is
still free, also when you pass one frame per call. With `batch` over 1, images of different shapes share a square canvas,
which can move scores slightly.

Images in memory are [borrowed](#accepted-image-sources-source). Frames of an iterator are copied when a list or a batch
has to keep them. With `stream=True` and `batch=1` each result holds the iterator's own frame.

### Results

| | |
|---|---|
| `result.boxes` | A sequence of `DetectionBox` with one list per column: `.xyxy`, `.xywh` (centre and size), `.xyxyn`, `.xywhn` (fractions of the image), `.conf`, `.cls`, `.id` (`None` unless tracked), `.data`, and `.numpy()`. |
| `result.names`, `.orig_shape`, `.speed`, `.path` | Class names by id, `(height, width)`, milliseconds per stage, and the source file. |
| `result.summary()`, `.to_json()`, `.to_df()` | One entry per box. `normalize=True` gives fractions. `to_df()` needs pandas. |
| `result.plot()`, `.save(path)` | The image with its boxes, as a `PIL.Image` or a file. Needs Pillow. |
| `result.save_txt(path, save_conf=False)` | YOLO labels: `class cx cy w h [conf] [track id]`. Replaces an existing file. |
| `result.save_crop(folder)` | Each box as an image, in one folder per class. Needs Pillow. |
| `result.prediction`, `.tracks` | The native `PredictionResult` and, when tracked, `TrackResult`. |
| `result.probs`, `.obb`, `.masks`, `.keypoints` | Typed containers for other tasks. `None` for a detection model. |

The columns are plain Python lists. One image gives one `Results`, not a list, and it is true even when nothing was
found. It keeps the image you passed, not a copy, so draw before you change it.

### Track

```python
for result in model.track("clip.mp4", stream=True):
    print(result.boxes.id, result.boxes.xyxy)

while (frame := camera.read()) is not None:      # your own loop: one frame per call
    result = model.track(frame, persist=True, bgr=True)
```

`track` takes what `predict` takes and gives every box an `id` (ByteTrack). `persist=True` continues the tracks of the
previous call, and `reset_tracker()` ends them. `tracker={"track_buffer": 60}` passes options of `folo.Tracker`. Leave
`conf` out unless you want weak boxes gone: ByteTrack uses them to keep a track through an occlusion. With `conf`, only
boxes that score over it are tracked. A tracked frame without boxes has an empty `id` list, not `None`.

### Validate and train

`val` and `train` run `folo val` and `folo train`. Their named arguments cover the common settings, and every other flag
of the command works as a keyword with underscores: `patience=20` is `--patience 20`, `cos_lr=True` is `--cos-lr`.

- `val(data, split=, imgsz=, batch=, conf=, iou=, preset=)` returns `ValMetrics`: `map50`, `map50_95`, `precision`,
  `recall`, `per_class`, and the whole record in `raw`.
- `train(data, epochs=, imgsz=, batch=, recipe=, project=, name=, resume=, overrides=)` starts from the object's weights
  and returns `TrainResult`: `best_weights`, `last_weights`, `metrics`, `run_dir`, `history`. `overrides` sets any other
  training key (`--set KEY=VALUE`). `on_event` gets every progress record while it runs (`step`, `epoch`, `log`, `done`).
  An exception from it, or Ctrl+C, stops the run after its current batch. The call returns when the run has ended. A run
  that needs over a minute for that is ended by force, and so is any run when you press Ctrl+C again.
- `lora_rank` is passed on as `--lora-rank`. A `folo` program without that flag refuses it.

A failed command raises `FoloCliError` with the program's message, `.code`, `.hint` and `.exit_code`.

### Deployment formats

`model.export(format, output=None, half=False, int8=False, dynamic=False, imgsz=None, batch=None, ...)` writes any format
in `folo.SUPPORTED_EXPORT_FORMATS`:

| Format | Output | Needs | `int8` | Validated |
|---|---|---|---|---|
| `folo` | fused `.folo` weights | `folo` program for `int8` | with `data=` | yes |
| `onnx` | ONNX opset 17 | | | yes |
| `triton` | model repository with `config.pbtxt` and `labels.txt` | | | no |
| `deepstream` | `nvinfer` config, labels, box parser source and `Makefile` | | | no |
| `tensorrt` (`engine`) | `.engine` for this GPU | `trtexec` or `tensorrt` | | no |
| `openvino` | IR folder | `openvino` | | no |
| `coreml` (`mlpackage`) | `.mlpackage` | `coremltools onnx2torch "torch==2.7.*"` | | no |
| `tflite` (`litert`) | `.tflite`, NHWC input | `onnx2tf` | | no |
| `ncnn` | `.param` and `.bin` folder | `pnnx`, or `onnx2ncnn` without `half` | | no |
| `mnn` | `.mnn` | `MNN` | weights only | no |
| `rknn` | `.rknn` for `target="rk3588"` | `rknn-toolkit2` | with `data=` | no |

Everything but `folo` starts from FOLO's own ONNX export. **Validated** means that FOLO's tests run the exported file and
compare its boxes. The other formats follow the documentation of their tools, so compare a converted model with `model(...)`
on a few images before you rely on it. `ExportResult.validated` says the same in code.

```python
print(model.export("tensorrt", half=True, dry_run=True))  # the plan: every command, and what is not installed
model.export("triton", "repo", name="shapes", max_batch_size=8)
model.export("deepstream", "ds", batch=4, conf=0.3)       # then run `make` in ds/ on the DeepStream machine
```

- `dry_run=True` returns the `ExportPlan` and writes nothing. A missing converter raises `FoloMissingToolError` with the
  install command, also before anything is written.
- The graph decodes its boxes by default, unlike `folo.export`: one `detections` output with corners in input pixels and a
  score per class, before NMS. A one-to-one head gives final `x1 y1 x2 y2 score class` rows. `decode=False` keeps the raw
  outputs. ncnn always gets the raw outputs, because `pnnx` converts the decode step wrongly. rknn gets them by default
  with `int8=True`, because boxes and scores cannot share one int8 scale.
- `data=` is a dataset for `folo`, as in `val`. For rknn it is a folder of images, or a text file with one image per line.
- An existing file is replaced, and a folder keeps its other files. When a file cannot be replaced, the export fails and
  all old ones stay. A Core ML package is replaced as a whole, so only over an empty folder or another package without
  files of yours in it.
- Images go in as RGB in 0..1, centred on a gray (114) canvas. DeepStream pads with black instead, which can move scores
  near the edges slightly.
- Triton options: `name`, `version`, `backend` (`onnxruntime` or `tensorrt`), `max_batch_size` (0 turns batching off),
  `preferred_batch_sizes`, `max_queue_delay_us`, `instances`, `gpus`, `cpu`, and `tensorrt=True` to run the ONNX file
  through TensorRT. DeepStream options: `conf`, `iou`, `gpu_id`, `interval`, `gie_unique_id`.

## The detector directly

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

## Native export (`folo.coco_fit` preserved)

`folo.export` is the native export that `Folo.export` builds on. It writes raw head outputs unless you pass `decode=True`.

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
  `ExportResult`, and from `Folo` also `Results`, `Boxes`, `ValMetrics`, `ClassMetrics`, `TrainResult` and
  `ExportPlan`. `.raw_json` of a prediction or track result is parsed the first time you read it, so a loop that
  only uses the typed fields does not pay for it.
- **Exception hierarchy**: every native error raises a typed subclass of `folo.FoloError` carrying `.status`
  (`FoloStatus`) and `.code` (snake_case): `FoloLibraryNotFoundError`, `FoloAbiMismatchError`,
  `FoloNullPointerError`, `FoloInvalidUtf8Error`, `FoloInvalidConfigError`, `FoloInvalidHandleError`,
  `FoloInvalidImageError`, `FoloInvalidWeightsError`, `FoloIoError`, `FoloDeviceNotFoundError`,
  `FoloGpuOomError`, `FoloNotSupportedError`, `FoloInternalError`, and `FoloPanicError`. The `folo` program adds
  `FoloCliError` and `FoloCliNotFoundError`. `FoloMissingToolError` is also an `ImportError`.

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
