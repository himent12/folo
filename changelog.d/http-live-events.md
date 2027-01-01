Fixed
- Over a slow link, a live event over plain HTTP sometimes waited one network round trip behind the event before it.
  Studio could then show the log line of an epoch twice until it loaded the log again
  ([docs/SERVER.md](docs/SERVER.md#serving-latency)).
