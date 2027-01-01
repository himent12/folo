Added
- `folo describe MODEL.folo` and `folo val` say how far the run of a training checkpoint got, for example
  `12 of 30 epochs completed`, and give `epochs_completed` and `epochs` under `--json`. Before, the `last.folo` of a run
  that broke off looked like that of a finished one ([docs/CLI.md](docs/CLI.md#commands)).
