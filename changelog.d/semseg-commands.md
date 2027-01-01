Added
- **Semantic segmentation on the command line**: `folo val`, `folo predict` and `folo export` take models that give every
  pixel a class. `val` gives the mean IoU and the scores of each class, and `predict --save DIR --save-maps` a coloured
  picture and a mask of each image. `--rect` leaves out the padding that an image does not need. Training such a model
  still needs the Rust API ([docs/CLI.md](docs/CLI.md#semantic-segmentation)). Rust:
  `dataset::semseg::open_semseg_splits` opens only some splits.
