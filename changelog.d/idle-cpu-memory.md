Fixed
- `folo serve` kept the CPU memory of earlier predictions, exports and training runs, up to 1 GiB, until it ended, also
  after it had dropped its idle models. It now frees that memory after about 5 minutes without use. On Linux with glibc
  the C library is asked to return it to the system, elsewhere it may keep some of it
  ([docs/SERVER.md](docs/SERVER.md)).
