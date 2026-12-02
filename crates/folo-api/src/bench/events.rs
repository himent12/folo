//! The SSE events of a benchmark's stream (`GET /api/bench/benchmarks/{id}/events`).

use serde::{Deserialize, Serialize};

use crate::{Bench, BenchEntry, BenchLoop};

api_structs! {
    /// SSE `removed` payload of a benchmark's stream: an entry or a loop was deleted.
    [Eq]
    BenchRemoved { pub id: String => "The deleted entry's or loop's id." }
}

/// One event of `GET /api/bench/benchmarks/{id}/events`. On the wire the SSE `event:` field is
/// [`BenchEvent::name`] and `data:` is the JSON of the payload alone.
#[derive(Clone, Debug, PartialEq)]
pub enum BenchEvent {
    /// `bench`: the benchmark after a change (name, plan, entry count, best entry).
    Bench(Box<Bench>),
    /// `entry`: an entry after a change (created, progress, done, failed).
    Entry(Box<BenchEntry>),
    /// `loop`: a loop after a change.
    Loop(Box<BenchLoop>),
    /// `removed`: an entry or a loop was deleted.
    Removed(BenchRemoved),
}

sse_event!(BenchEvent { Bench(p) => "bench", Entry(p) => "entry", Loop(p) => "loop", Removed(p) => "removed" });
