//! The cloud control plane end to end (docs/CLOUD.md) against in-process workers.

#[path = "../common/mod.rs"]
mod common;
mod failures;
mod harness;
mod lifecycle;
mod lost_instances;
mod preemption;
mod remote;
mod routes;
