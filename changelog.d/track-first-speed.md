Changed
- ByteTrack gives people who walk fewer new IDs when results are slow, for example in Studio with a model on the CPU. At
  2.7 results per second, the 23 people and cars counted in a public street video now get 113 IDs instead of 164. It
  only changes something after `skip_frames`, which Studio uses ([docs/VISION.md](docs/VISION.md)).
