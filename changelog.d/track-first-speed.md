Changed
- ByteTrack keeps the IDs of people who walk when results are slow, for example in Studio with a model on the CPU. At 2.7
  results per second, 100 drawn walkers now change their ID 96 times instead of 367. On a public street video, the 23
  counted people and cars get 115 IDs instead of 167. It only changes something after `skip_frames`, which Studio uses
  ([docs/VISION.md](docs/VISION.md)).
