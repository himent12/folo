//! Integration tests: every endpoint of docs/API.md in mock mode through `tower::ServiceExt::oneshot`, plus SSE,
//! the real store, static files, CORS and compression.

#[path = "../common/mod.rs"]
mod common;
mod datasets;
mod folo2;
mod http;
mod metrics;
mod models;
mod runs;
mod system;
