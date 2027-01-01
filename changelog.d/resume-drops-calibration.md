Fixed
- `folo train --resume` kept the COCO mark and the calibration tables of a checkpoint, although the next epochs change
  its weights. It now drops them, as `--weights` already did. Attach them to the finished model again
  ([docs/CLI.md](docs/CLI.md#detector-calibration-tables)).
