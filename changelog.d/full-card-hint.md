Changed
- When the graphics card runs out of memory during `folo predict` or `folo val`, the hint fits the run if it was in f32 and
  the card can calculate in f16. It suggests `--half`, or `--precision f16` in place of `--precision f32`, and a smaller
  `--batch` only if it was above 1.
