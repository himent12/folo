Fixed
- `folo world export`, `folo omni export` and the export of a World model in Studio wrote a damaged file without a word
  if the checkpoint was damaged, for example by a broken copy. They now refuse a `last.folo` whose weights do not match
  their checksum. `best.folo` of these runs and checkpoints of older versions have no checksum and work as before
  ([docs/CLI.md](docs/CLI.md#damaged-checkpoints)).
