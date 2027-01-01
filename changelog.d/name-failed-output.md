Fixed
- When a disk was full, `folo export`, `folo quantize` and `folo weights tables` said `<writer>: No space left on
  device`, and so did `folo.export` in Python. The message now names the output file. Without `--output` it names the
  folder, because an older file can have the usual name.
