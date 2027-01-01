Fixed
- `folo weights soup`, `folo train --weights` and `folo train --teacher` did not say which file was damaged or not a
  `.folo` file. They now name it, and `--teacher` also names a file whose tensors do not fit its model.
- When the disk was full, `folo train` and `folo weights soup` said `<writer>: No space left on device`. The message now
  names the file that could not be written.
