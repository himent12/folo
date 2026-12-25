//! `folo weights` end-to-end integration tests:
//! - `pull.rs`: `folo weights pull` against a loopback release server and `gh` fallback.
//! - `soup.rs`: `folo weights soup` weighted averaging, `--fuse-bn`, opt-in `--recalibrate-data` SWA
//!   BatchNorm recalibration (v1, `folo2-n`, Frontier v2), checkpoints/EMA, and error/temp hygiene.

#[path = "../common/mod.rs"]
mod common;

mod pull;
mod soup;
