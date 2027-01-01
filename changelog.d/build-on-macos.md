Fixed
- macOS: FOLO builds from source again. Before, `cargo install --path crates/folo-cli` stopped with an error about Vulkan
  in `folo-gpu`. The memory of the graphics card is not shown on a Mac
  ([docs/QUICKSTART.md](docs/QUICKSTART.md#1-get-folo)).
