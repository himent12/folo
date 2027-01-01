Added
- C and Python: `folo_tracker_skip_frames` and `Tracker.skip_frames(n)` tell a tracker that `n` camera frames passed
  without a detection, for example because your program had to drop them. Objects that moved on in the meantime can keep
  their IDs. Without a call nothing changes ([docs/PYTHON.md](docs/PYTHON.md#track),
  [docs/FFI.md](docs/FFI.md#tracking--model-export)).
