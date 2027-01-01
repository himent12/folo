Changed
- When the graphics card runs out of memory, `folo predict` and `folo val` suggest what fits the run: `--half` if it was in
  f32 and the card can calculate in f16, and a smaller `--batch` only if it was above 1.
