Added
- `folo weights tables --coco-fit` marks a model that you trained on COCO, so that `--preset balanced` and `accurate`
  use the score and edge rules fitted on COCO. Until now only the published models got them. On one FOLO-n that
  was worth 0.6 AP. `--clear-coco-fit` removes the mark, and `folo describe` shows it as `coco_fit`
  ([docs/CLI.md](docs/CLI.md#coco-mark)).
