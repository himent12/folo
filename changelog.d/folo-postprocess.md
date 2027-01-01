Added
- C library: `folo_postprocess` chooses the boxes of a detector that another runtime ran, such as an exported ONNX graph, by
  the rules of `--preset balanced` ([docs/FFI.md](docs/FFI.md#boxes-from-another-runtime)).
