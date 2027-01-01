Fixed
- `folo serve` kept the CPU memory of earlier predictions and training runs, up to 1 GiB, until it ended, also after it had
  dropped its idle models. It now gives that memory back after 30 seconds without a request or run, like GPU memory
  ([docs/SERVER.md](docs/SERVER.md)).
