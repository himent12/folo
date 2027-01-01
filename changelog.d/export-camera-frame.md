Added
- `folo export --format onnx --frame 1280x720` makes a graph in the shape of your camera's pictures instead of a square:
  640x384 at 640 pixels, which is 40% less to compute. In Python, `export(format, frame=(1280, 720))` does it for ONNX and
  every format made from it, such as TensorRT and Core ML. The default stays a square
  ([docs/CLI.md](docs/CLI.md#onnx-export), [docs/PYTHON.md](docs/PYTHON.md#deployment-formats)).
