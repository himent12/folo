Changed
- `folo train` says once at the start when the GPU can train in mixed precision (`--amp`) and the images have 640 px or
  more. Nothing changes in the run or in the `--json` records, and `--set amp=false` turns the note off
  ([docs/CLI.md](docs/CLI.md#commands)).
- When `--batch auto` finds no batch that fits, the error proposes `--amp` only to a run without it, and says how to find
  out whether the GPU can do it.
