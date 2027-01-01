Fixed
- `folo train --resume runs/<name>` said that the folder does not exist, although it was there. `--resume` now takes the
  folder of a run and goes on from its `weights/last.folo`. So do `folo world train`, `folo omni train` and
  `model.train(resume=...)` in Python. A folder without that file is named as such.
- `folo train --resume last.folo`, called inside the `weights` folder of a run, went on in a new folder below it. It
  goes on in the folder of the run.
