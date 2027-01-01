Changed
- `folo predict`, `folo val` and `folo profile` in `f32` no longer enable or self-test the GPU's tensor cores when they
  start unless `--tensor-cores` is passed or `FOLO_GPU_TENSOR_CORES` is set to a non-blank value (blank counts as
  unset). Only `f16` uses them.
