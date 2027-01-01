Added
- `folo val`, `folo predict` and `folo export` run depth models. `val` compares them with measured depth maps, and
  `predict --save DIR --save-maps` writes a picture and a 16-bit depth map of each image ([docs/CLI.md](docs/CLI.md#depth)).
  Rust programs: `DepthReport` has the new field `in_range_share` and `DepthEntry` the new field `normalized`.
