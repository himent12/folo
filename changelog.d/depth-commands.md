Added
- **Depth models on the command line**: `folo train --task depth` trains a model that says how far away each pixel is, on
  images with measured depth maps. `folo val`, `folo predict` and `folo export` run it. `val` compares it with measured
  depth maps, and `predict --save DIR --save-maps` writes a picture and a 16-bit depth map of each image
  ([docs/CLI.md](docs/CLI.md#depth)). Rust programs: `FoloDepthModel::set_range` is new, `DepthReport` has the new field
  `in_range_share` and `DepthEntry` the new field `normalized`.
