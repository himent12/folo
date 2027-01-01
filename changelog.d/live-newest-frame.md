Changed
- `folo predict` uses only the newest frame of a webcam, an `rtsp(s)://` or an MJPEG stream. Before, a model that was
  slower than the camera fell behind it, and the results got older and older. `dropped` in the records counts the frames
  that were left out, and Python warns once. `--every-frame` (`every_frame=True`) predicts every frame as before, and
  so does `--save-video` ([docs/CLI.md](docs/CLI.md#live-streaming-in-folo-predict)).
