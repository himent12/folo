Fixed
- Tiled detection (`folo predict --tile`, `predict_tiled`, `detectTiled`, `detect_image_tiled`) could return a box cut off
  at the edge of a tile instead of the box of the whole object. On COCO photos with `folo-n`, tiled AP rises from
  29.3 to 38.4 ([docs/VISION.md](docs/VISION.md#tiled-inference-sahi)).
- `detect_image_tiled` and `AdaptiveCropRunner` in folo-omni could return more boxes per tile than `max_det` when a tile
  with padding was in the same batch. Boxes on the padding of a tile no longer affect its other
  boxes. A one-to-one head now applies `per_class_conf` after `max_det`, like folo-vision.
