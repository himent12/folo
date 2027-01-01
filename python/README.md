# FOLO Python SDK (`python/folo`)

Zero-required-dependency, typed Python 3.9–3.13 SDK backed directly by FOLO's native Rust C-ABI shared library
([`crates/folo-ffi`](../crates/folo-ffi/README.md)) over `ctypes`. No PyTorch, ONNX Runtime, CUDA, or CPython C
extension build toolchain required.

Full documentation: [docs/PYTHON.md](../docs/PYTHON.md).

## Quick setup from a checkout

```sh
# 1. Build the native shared library once
cargo build --release -p folo-ffi

# 2. For training, validation, videos, downloads, int8 weights, and exports of segmentation and pose models,
#    build the folo program too
cargo build --release -p folo-cli

# 3. Install the pure-Python package in editable mode (or set PYTHONPATH=python)
pip install -e python
```

NumPy (`pip install -e "python[numpy]"`) and Pillow (`pip install -e "python[pillow]"`) are optional runtime extras:
C-contiguous and row-strided HWC `uint8` RGB/RGBA NumPy arrays and, with Pillow 13 or newer, most Pillow images are
passed to Rust with zero extra buffer copy. So are OpenCV frames, with `det.predict(frame, bgr=True)`.

## Quick example

```python
import folo

model = folo.Folo("folo-n", auto_download=True)    # folo.YOLO is the same class
result = model("photo.jpg")
print(result.verbose(), result.boxes.xyxy)

for frame in model.track("clip.mp4", stream=True):
    print(frame.boxes.id)

masks = folo.Folo("shapes-seg.folo")("photo.jpg").masks    # a pose model gives .keypoints
print(masks.xy[0], masks.data[0].area)
print(folo.Folo("harbor-obb.folo")("aerial.jpg").obb.xywhr)    # rotated boxes. A classification model gives .probs
print(folo.Folo("street-depth.folo")("photo.jpg").depth.pixels[400, 320])    # distance. Semantic segmentation: .class_map

model.train("data.yaml", epochs=50)
print(model.val("data.yaml").map50_95)
model.export("triton", "repo", name="shapes")

model.export("onnx", "shapes.onnx")
print(folo.Folo("shapes.onnx")("photo.jpg").boxes.xyxy)    # runs in ONNX Runtime
print(model.benchmark("data.yaml", formats=["folo", "onnx"]))

door = folo.solutions.ObjectCounter([(100, 400), (900, 400)])
for frame in model.track("clip.mp4", stream=True):
    door.update(frame)
print(door.in_count, door.out_count)
```

Or use the native handles directly:

```python
import folo

print(folo.devices())

with folo.Detector("folo-n.folo", device="auto", precision="f32") as det:
    res = det.predict("photo.jpg", preset="balanced")
    for box in res:
        print(box.class_name, f"{box.conf:.3f}", box.xyxy)

    # Automatic latency-budget preset selection (matching `folo profile`)
    report = det.profile(budget_ms=10.0)
    print("recommended:", report.recommended, report.reason)
```

## Shared library discovery order

1. Explicit `lib="/path/to/libfolo_ffi.so"` keyword argument on `Detector`, `Tracker`, `devices`, or `export`.
2. `FOLO_LIB` environment variable (file path or directory containing `folo_ffi.dll` / `libfolo_ffi.so` / `libfolo_ffi.dylib`).
3. Bundled wheel locations (`folo/_libs/` or `folo/`).
4. `CARGO_TARGET_DIR/{release,fast,debug}/` and repo checkout `target/{release,fast,debug}/`.
5. System library search path.

`Folo` finds the `folo` program in a similar order: `cli=`, `FOLO_CLI`, the build of the library that `lib=` or `FOLO_LIB`
names, `folo/_bin/`, the same `target` folders, `PATH`.

## Running the test suite

```sh
cargo build -p folo-ffi -p folo-cli
PYTHONPATH=python python -m unittest discover -s python/tests -p "test_*.py" -v
```

Set `FOLO_LIB` to a `debug/` or `release/` build directory to pin that build, both its library and its `folo` program.

## Layout and benchmark

- `folo/model.py`: `Folo`, one object for everything. `folo/results.py`, `folo/_draw.py`: its results and drawing.
- `folo/_sources.py`: folders, lists and iterators to single images. `folo/_video.py`: videos and streams, through the
  `folo` program. `folo/_weights.py`: published names and `.folo` metadata.
- `folo/_cli.py`: runs `folo ... --json` and yields its records. It turns keyword options into flags, so new flags need no
  change here.
- `folo/export_formats.py`: the format table, option checks and plans. `folo/_converters.py`: one driver per format, which
  returns its steps without running them. `folo/_serving.py`, `folo/_templates/`: Triton and DeepStream files.
- `folo/runtimes.py`: exported models in ONNX Runtime, OpenVINO and TensorRT. `folo/_letterbox.py`, `folo/_select.py`,
  `folo/_evaluate.py`: NumPy copies of FOLO's resize, box selection and accuracy, which have to change with the Rust code.
  So does `folo/_canvas.py`, the size of the canvas that a picture or a camera gets, which plans of an export need without
  NumPy.
  `folo/_balanced.py`: `preset="balanced"` for an exported model, which FOLO's library runs (`folo_postprocess`).
  `folo/_dataset.py`: labels through `folo dataset export`. `folo/benchmark.py`: `Folo.benchmark`.
- `folo/callbacks.py`: training callbacks, and the loggers for W&B, MLflow, ClearML and CSV. `folo/_training.py`: the LoRA and
  tracker arguments of `Folo.train` as `--set` keys, and which settings a logger may send.
- `folo/solutions/`: counting, zones, queues, speed, distances, repetitions, heat maps and anonymization. `_common.py` has what
  they share.
- `folo/detector.py` and `folo/tracker.py` expose detection and tracking. `folo/tasks.py` handles instance segmentation,
  pose, classification, oriented boxes, semantic segmentation and depth. `folo/_ffi.py` calls the C ABI through `ctypes`.
- `folo/maps.py` defines `ClassMap` and `DepthMap` for per-pixel labels and distances, with NumPy views and PNG export.
  `tests/test_semseg_depth.py` covers both tasks, including drawing and PNG output.
- `folo/_images.py`, `folo/_pillow.py`: image sources to borrowed or packed pixels.
- `folo/_decode.py`: native results to the dataclasses of `folo/types.py`, reading JSON only where a field needs it.
- `benchmarks/bench_sdk.py`: the SDK's own time per frame, taking turns with another checkout (`--baseline`). Start here
  before you change a hot path:

```sh
python python/benchmarks/bench_sdk.py --baseline ../folo-main/python
```
