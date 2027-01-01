Fixed
- `folo train --resume` trained on with a checkpoint whose tensors were partly zeros or from another file, for example
  after a broken copy. New checkpoints have a checksum, and a file that does not match it is refused. Older ones resume
  as before ([docs/FORMAT.md](docs/FORMAT.md#checksum-of-a-checkpoint)).
