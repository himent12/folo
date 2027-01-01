Fixed
- A cloud run that had finished its training ended as failed and offered no model when only `best.folo` could not be
  copied, for example because the machine disappeared during that copy. It now ends as completed with the weights of its
  last epoch as its model, and its log says that the better weights may be lost ([docs/CLOUD.md](docs/CLOUD.md)).
