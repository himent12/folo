Fixed
- `folo val` of detectors, and their training on this computer or on your own server, left out images that are missing,
  unreadable or have a broken label without saying so, which changes the score. Both now warn with the number of images
  and, when possible, an example. `folo val --json` has `skipped_images` ([docs/DATA.md](docs/DATA.md#robustness)).
