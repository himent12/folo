Added
- Added an off-by-default GPU opt-in (`FOLO_GPU_EXPERIMENTAL_SHORT_CONV_TILES=1` or
  `GpuContext::set_experimental_short_conv_tiles(true)`) that lets eligible batch-1 ungrouped F16 tensor-core
  inference convolutions (`1×1` and stride-1 `3×3`, `pad = 1`, `M <= 32`) use shorter tiles (`32×32`, `32×64`,
  `16×32`, `16×64`) when default wide tiles yield fewer than 64 workgroups and split-K partitions stay unchanged.
  Default behavior, training, gradient paths, and standalone `gemm_cat` are unchanged
  ([docs/GPU.md](docs/GPU.md#tensor-cores-cooperative-matrices)).
