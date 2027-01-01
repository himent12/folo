Added
- `folo predict --rect` leaves out the padding that an image does not need for models that find masks, keypoints,
  oriented boxes or depths: 1280x720 runs at 640x384 instead of 640x640. The square stays their default
  ([docs/CLI.md](docs/CLI.md#input-of-the-other-models)).
