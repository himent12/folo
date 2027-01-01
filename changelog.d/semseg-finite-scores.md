Fixed
- Rust: a semantic segmentation model with damaged weights gave every pixel class 0, and `validate` a normal-looking
  report. `predict`, `validate` and `semseg::class_masks` now return an error when the scores are NaN or infinite
  ([docs/VISION.md](docs/VISION.md#semantic-segmentation)).
