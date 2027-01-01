Added
- Models for masks, keypoints, oriented boxes, classes of pixels and depth can leave out the padding of images that are
  not square, as detectors do: `InputSize::rect` in Rust, `"rect": true` in C and `rect=True` in Python. 1280x720 then
  runs at 640x384 instead of 640x640, which is 40% less work. Results differ slightly, and how the accuracy compares has
  not been measured. The square stays the default ([docs/VISION.md](docs/VISION.md#shape-of-the-input)).
