Fixed
- `folo serve` kept the CPU memory of earlier predictions, exports and training runs, up to 1 GiB, until it ended, also
  after it had dropped its idle models. It now frees that memory once nothing has used it for 5 minutes. On Linux with
  glibc the system gets it back, elsewhere the C library may keep some of it ([docs/SERVER.md](docs/SERVER.md)).
