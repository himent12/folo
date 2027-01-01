Fixed
- `folo export`, `quantize`, `weights condense`, `weights soup` and `weights tables` wrote a damaged file without a word
  if the checkpoint was damaged, for example by a broken copy. They now refuse a checkpoint whose weights do not match
  their checksum, and so do `folo.export` in Python, the C API and Studio. Checkpoints of older versions have no
  checksum and work as before ([docs/CLI.md](docs/CLI.md#damaged-checkpoints)).
