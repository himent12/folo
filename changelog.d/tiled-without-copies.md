Added
- **Tiled detection without copies**: tiles are read from the rows of the frame, and `Predictor::predict_tiled_view` takes
  borrowed RGB, RGBA, BGR and BGRA frames. `ImageView::crop` gives a part of a frame without a copy
  ([docs/VISION.md](docs/VISION.md#borrowed-frames)).
