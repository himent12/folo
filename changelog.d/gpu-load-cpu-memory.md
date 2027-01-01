Fixed
- A process that loads a detector onto a GPU kept most of the memory of the loaded weights in the CPU buffer cache, about
  14 MiB for `folo-n` and more for larger models, and hardly ever used it again. Most of it is now given back.
