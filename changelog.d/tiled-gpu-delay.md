Fixed
- On the GPU, predicting a large image in tiles could take about twice as long as usual from the start to the end of a
  run, while other runs were fast. Seen with Vulkan on an RTX 4080 SUPER ([docs/GPU.md](docs/GPU.md)).
