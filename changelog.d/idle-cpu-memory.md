Fixed
- `folo serve` kept the CPU memory of earlier predictions and training runs, up to 1 GiB, until it ended, also after it had
  dropped its idle models. It now gives that memory back after 5 minutes without a request or run, together with the models
  ([docs/SERVER.md](docs/SERVER.md)).
