Added
- Models for masks, keypoints, oriented boxes, classes of pixels and depth can leave out the padding of images that are
  not square, as detectors do: `InputSize::rect` in Rust, `"rect": true` in C and `rect=True` in Python. 1280x720 then
  runs at 640x384 instead of 640x640, which is 40% fewer input pixels. Results can change, and neither speed nor
  accuracy has been compared. The square stays the default ([docs/VISION.md](docs/VISION.md#shape-of-the-input)).
