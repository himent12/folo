Added
- `GET /api/runs/{id}/cli` has a `warning` when the command would not load the weights files the run used: its start
  weights or a teacher is another file now, or the command cannot name them
  ([docs/API.md](docs/API.md#throughput-and-estimates)).
