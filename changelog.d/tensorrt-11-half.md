Fixed
- Python: `export("tensorrt", half=True)`, and `"triton"` with `backend="tensorrt"`, work with TensorRT 11, which no longer
  has a switch for FP16. They failed with an `AttributeError` or an error from `trtexec`. Engines that TensorRT 11 builds
  with `half=True` take and give `float16`, except for the final boxes of a one-to-one head, which stay `float32`. The
  `.metadata.json` next to an engine now names its `input_type`
  ([docs/PYTHON.md](docs/PYTHON.md#deployment-formats)).
