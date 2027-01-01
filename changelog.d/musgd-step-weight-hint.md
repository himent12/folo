Added
- `folo train --optimizer musgd` says at the start of a new CNN detector run from scratch that other step weights did
  better in short tests, and how to set them. `--optimizer auto` already uses them, and nothing said that the two differ.
  No setting changes ([docs/CLI.md](docs/CLI.md#commands)).
