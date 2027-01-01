Fixed
- GPU: on graphics drivers that drop a rounding step, detection scores were wrong by up to 41%, so detections were missing or
  extra. We measured this with Mesa's software driver. AMD cards before the RX 6000 series under Linux are probably affected
  too, but we couldn't test one. NVIDIA cards gave correct scores before.
