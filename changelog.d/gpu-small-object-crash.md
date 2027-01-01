Fixed
- GPU: training with `stal_min_px` (off by default) could crash on Mesa's software driver before version 26.2.0, when a
  small object had to find a free place in the assignment. We have seen this crash only on that driver.
