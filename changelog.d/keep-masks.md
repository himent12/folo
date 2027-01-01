Fixed
- `folo predict --save DIR` no longer replaces the semantic segmentation mask of a PNG when `DIR` leads to the `masks`
  folder of its dataset. This is a `usage` error for every model, as for a depth map ([docs/CLI.md](docs/CLI.md#image-folders-in-folo-predict)).
- `folo predict --save-crop` no longer writes crops to a folder that holds the labels, depth maps or masks of an input.
