# FOLO Python SDK (`python/folo`)

Zero-required-dependency, typed Python 3.9–3.13 SDK backed directly by FOLO's native Rust C-ABI shared library
([`crates/folo-ffi`](../crates/folo-ffi/README.md)) over `ctypes`. No PyTorch, ONNX Runtime, CUDA, or CPython C
extension build toolchain required.

Full documentation: [docs/PYTHON.md](../docs/PYTHON.md).

## Quick setup from a checkout

```sh
# 1. Build the native shared library once
cargo build --release -p folo-ffi

# 2. Install the pure-Python package in editable mode (or set PYTHONPATH=python)
pip install -e python
```

NumPy (`pip install -e "python[numpy]"`) and Pillow (`pip install -e "python[pillow]"`) are optional runtime extras:
C-contiguous and row-strided HWC `uint8` RGB/RGBA NumPy arrays and, with Pillow 13 or newer, most Pillow images are
passed to Rust with zero extra buffer copy. For OpenCV frames, `det.predict(frame, bgr=True)` swaps red and blue in a
separate buffer.

## Quick example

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

## Running the test suite

```sh
cargo build -p folo-ffi -p folo-cli
PYTHONPATH=python python -m unittest discover -s python/tests -p "test_*.py" -v
```

Pass `FOLO_LIB` (and optionally `FOLO_CLI`) if you want to pin a specific `debug/` or `release/` build directory.

## Layout and benchmark

- `folo/detector.py`, `folo/tracker.py`: the public handles. `folo/_ffi.py`: the C ABI over `ctypes`.
- `folo/_images.py`, `folo/_pillow.py`: image sources to borrowed or packed pixels.
- `folo/_decode.py`: native results to the dataclasses of `folo/types.py`, reading JSON only where a field needs it.
- `benchmarks/bench_sdk.py`: the SDK's own time per frame, taking turns with another checkout (`--baseline`). Start here
  before you change a hot path:

```sh
python python/benchmarks/bench_sdk.py --baseline ../folo-main/python
```
