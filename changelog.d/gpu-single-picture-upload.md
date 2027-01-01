Changed
- Detection of a single picture on the GPU takes less time, for example about 9% less with FOLO Nano on an RTX 4090
  under Linux (0.85 instead of 0.93 ms for a 640x480 picture). This applies to calls with up to 1.25 MiB of RGB pixels,
  which includes a 640x640 picture. Larger pictures and larger batches take as long as before.
