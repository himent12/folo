Added
- Rust: `skip_frames(n)` tells a tracker that `n` camera frames passed without a detection, for example because a live
  camera is faster than the detector. Objects that moved on in the meantime can keep their IDs, and `track_buffer`
  still counts camera frames ([docs/VISION.md](docs/VISION.md#multi-object-tracking)).
