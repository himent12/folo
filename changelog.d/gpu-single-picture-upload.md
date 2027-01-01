Changed
- Detection of a single picture on the GPU takes less time. In a first test with FOLO Nano on an RTX 4090 under Linux, a
  640x480 picture took 0.85 instead of 0.93 ms. This applies to calls with up to 1.25 MiB of RGB pixels, which includes
  a 640x640 picture. Larger calls and other pixel formats such as RGBA work as before.
