Fixed
- A new training run no longer starts from a damaged checkpoint or learns from a damaged teacher. Such a run looked
  normal, because names and shapes of the tensors were right. `folo train --weights`, `--teacher` and
  `folo omni train --transfer-from` now stop with `invalid_weights`, and so does a run through the server or Python. If
  the averaged weights of the file are whole, the message says how to start from those.
