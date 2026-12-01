//! Vision benchmarks end to end over HTTP (docs/API.md, Vision benchmarks; docs/BENCH.md), on the CPU with tiny
//! synthetic datasets and untrained (or one-epoch) folo-n models, and scripted agents in place of the Claude Code
//! and Codex CLIs.

mod agents;
mod benchmarks;
#[path = "../common/mod.rs"]
mod common;
mod external;
mod harness;
mod loops;
mod model_entries;
mod restarts;
