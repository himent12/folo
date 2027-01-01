Fixed
- Python: `export("tensorrt", half=True)`, and `"triton"` with `backend="tensorrt"`, work with TensorRT 11, which no longer
  has a switch for FP16. They failed with an `AttributeError` or an error from `trtexec`. Engines from TensorRT 11 take and
  give `float16`. The `.metadata.json` next to an engine now names its `input_type`
  ([docs/PYTHON.md](docs/PYTHON.md#deployment-formats)).
