Fixed
- With `transfer_match_classes=true`, fine-tuning a V1 Nano to another class count copied the biases of classes with the
  same name without their weights, and reported the classes as transferred. Now both stay fresh. The log says what was not
  loaded and why, and how `--set cls_channels=80` keeps the class branch of the COCO weights
  ([docs/MODEL.md](docs/MODEL.md#class-branch-width-when-fine-tuning)).
