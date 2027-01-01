Fixed
- GPU: training with `stal_min_px` (off by default) could crash on Mesa's software driver before version 26.2.0, when a
  small object took a place from another one. Real graphics cards were not affected.
