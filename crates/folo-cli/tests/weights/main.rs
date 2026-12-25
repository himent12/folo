//! `folo weights` end-to-end integration tests:
//! - `pull.rs`: `folo weights pull` against a loopback release server and `gh` fallback.
//! - `soup.rs`: `folo weights soup` weighted averaging, `--fuse-bn`, opt-in `--recalibrate-data` SWA
//!   BatchNorm recalibration (v1, `folo2-n`, Frontier v2), checkpoints/EMA, and error/temp hygiene.
//! - `greedy_soup.rs`: opt-in Greedy Validation-Guided Model Soup (`--greedy-data`), `--greedy-min-delta`,
//!   `--half`, combined `--recalibrate-data` + `--fuse-bn`, single-winner selection, and error hygiene.

#[path = "../common/mod.rs"]
mod common;

mod greedy_soup;
mod pull;
mod soup;
