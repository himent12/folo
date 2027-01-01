Fixed
- `folo export --format onnx` keeps the mark of a published COCO model also when its file does not hold the mark itself and
  FOLO knows it by its checksum. `.folo` exports did this already.
