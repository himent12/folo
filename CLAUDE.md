Follow [AGENTS.md](AGENTS.md), then read [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and the README of the
crate or folder you change.

Before opening a pull request to `main`, run the relevant workspace checks: `cargo fmt --all`,
`cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace`, `bash tools/file-size.sh`,
and `(cd site && npm run check)` for Markdown changes.
