//! The SSE events of a benchmark's stream (`GET /api/bench/benchmarks/{id}/events`).

use serde::{Deserialize, Serialize};

use crate::{Bench, BenchEntry, BenchLoop};

api_structs! {
    /// SSE `removed` payload of a benchmark's stream: an entry or a loop was deleted.
    [Eq]
    BenchRemoved { pub id: String => "The deleted entry's or loop's id." }
}

api_sse_enum! {
    /// One event of `GET /api/bench/benchmarks/{id}/events`. On the wire the SSE `event:` field is
    /// [`BenchEvent::name`] and `data:` is the JSON of the payload alone.
    pub enum BenchEvent {
        Bench(Box<Bench>) = "bench" => "`bench`: the benchmark after a change (name, plan, entry count, best entry).",
        Entry(Box<BenchEntry>) = "entry" => "`entry`: an entry after a change (created, progress, done, failed).",
        Loop(Box<BenchLoop>) = "loop" => "`loop`: a loop after a change.",
        Removed(BenchRemoved) = "removed" => "`removed`: an entry or a loop was deleted.",
    }
}
