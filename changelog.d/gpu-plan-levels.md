Added
- `FOLO_GPU_PLAN_LEVELS=1` lets the GPU run steps of a repeated prediction at the same time when they don't need each
  other. The results stay the same, and a model needs about 5 to 10 MB more GPU memory at 640 px for each input shape.
  For a Nano model that is about 210 MB at most. It is off by default, because the gain is not measured reliably yet
  ([docs/GPU.md](docs/GPU.md)).
