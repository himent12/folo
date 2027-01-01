Fixed
- `folo predict` and Python: video files with a varying frame rate, as many screen recordings have, got wrong times in
  `timestamp_ms`, and `--save-video` played too slowly. A made-up clip of 2.0 seconds ended at 6.7 seconds. The frames,
  boxes and tracks stay the same. Times change only for files whose average and highest frame rate differ, and a little
  for some short clips with a steady rate. If you corrected these times yourself, check whether
  you still need to. If `ffmpeg` cannot name the rate, FOLO uses the same rate as before
  ([docs/CLI.md](docs/CLI.md#live-streaming-in-folo-predict)).
