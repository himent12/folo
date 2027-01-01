Fixed
- GPU: on some Linux graphics drivers, detection scores were wrong by up to 41%, so detections were missing or extra. This
  affects Mesa's software driver and probably AMD cards before the RX 6000 series. NVIDIA cards were not affected.
