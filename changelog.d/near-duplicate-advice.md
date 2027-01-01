Fixed
- `folo dataset check --perceptual` advised to remove every near-duplicate it reports, although different images with
  the same background, such as frames of a fixed camera, can match. It now advises to compare them first. Its help no
  longer promises to find cropped copies, and the docs say what it finds
  ([docs/DATA.md](docs/DATA.md#what-the-near-duplicate-check-finds)).
