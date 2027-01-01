Fixed
- `folo predict --save DIR`: the annotated copy of a PNG no longer replaces the measured depth map of that image when `DIR`
  leads to the `depths` folder of its dataset. This is a `usage` error for every model ([docs/CLI.md](docs/CLI.md#depth)).
- `folo export --max-det` is a `usage` error where it has no effect: for `.folo` files, and for ONNX graphs without
  `--decode` or without a one-to-one head. Such an export used to ignore it.
