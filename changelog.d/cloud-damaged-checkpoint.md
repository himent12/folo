Fixed
- Resuming a cloud run with a damaged `weights/last.folo` rented a machine first. It is now refused before anything is
  rented, and the run stays as it was. A checkpoint copied from the worker is also checked before it replaces the last
  good one, so a damaged copy no longer costs you that one ([docs/CLOUD.md](docs/CLOUD.md)).
