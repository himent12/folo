Added
- `folo train --set start_record=true` shows later what a model was trained on. Before the first step, the run writes
  the SHA-256 of every image, label and weights file it uses and its starting state into the folder `start/`. Every
  weights file of the run names that record, also after `folo export` and `folo quantize`. The run stops and names the
  file if an image has changed when it is read again, or an image or label at a resume. Off by default
  ([docs/FORMAT.md](docs/FORMAT.md#start-record-of-a-run)).
