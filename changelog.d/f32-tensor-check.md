Changed
- `folo predict`, `folo val` and `folo profile` in `f32` no longer check the GPU's tensor cores when they start. Only
  `f16` uses them.
