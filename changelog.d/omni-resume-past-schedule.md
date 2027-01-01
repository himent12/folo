Fixed
- `folo omni train --steps N`, resumed again and again, could write a `last.folo` that no command opened any more
  (`step 4 is past the end (2)`), so the training since the first run was lost. Such files open now, and training goes
  on from them. Version 0.1.0 still refuses them. A resumed run also says when its learning-rate schedule has ended and
  that a larger `--epochs` makes it longer ([docs/OMNI.md](docs/OMNI.md)).
