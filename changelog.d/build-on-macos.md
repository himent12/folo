Fixed
- macOS: FOLO can be built from source. Before, `cargo install --path crates/folo-cli` stopped with an error about Vulkan
  in `folo-gpu`. FOLO does not show the memory of the graphics card on a Mac
  ([docs/QUICKSTART.md](docs/QUICKSTART.md#1-get-folo)).
