//! Vision benchmarks for the MCP tools and `folo bench` (docs/BENCH.md; docs/MCP.md and docs/CLI.md).

mod compare;
pub mod hints;
mod ops;

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use folo_api::{
    Bench, BenchCatalog, BenchEntry, BenchEntryList, BenchList, BenchPrediction, BenchPredictions,
    BenchResult, CreateBench, StartBenchEntry,
};
use folo_client::encode;
use folo_server::Store;
use folo_server::bench::{Benches, CreateGeneratedBench};
use folo_server::store::{FEATURE_BENCH_GENERATED_SOURCE, FEATURE_BENCH_UPLOAD_SAFE};
use http::StatusCode;

pub(crate) use ops::summary;
pub use ops::{Contestant, MAX_PART_BOXES, read_predictions};

use crate::errors::Error;
use crate::proxy::HttpStore;

/// Where benchmark calls go. Cheap to clone.
#[derive(Clone)]
pub enum Benchmarks {
    /// A store's benchmarks, in this process.
    Store(Arc<dyn Store>),
    /// A running `folo serve`.
    Http(Arc<HttpStore>),
}

enum Via<'a> {
    Here(&'a Benches, &'a dyn Store),
    Http(&'a HttpStore),
}

macro_rules! bench_dispatch {
    ($($vis:vis fn $name:ident(&self $(, $arg:ident : $ty:ty)*) -> Result<$ret:ty, Error> {
        http($h:ident) => $http:expr,
        here($b:ident, $s:ident) => $here:expr $(,)?
    })*) => {$(
        $vis fn $name(&self $(, $arg: $ty)*) -> Result<$ret, Error> {
            match self.via()? {
                Via::Http($h) => $http,
                Via::Here($b, $s) => $here,
            }
        }
    )*};
}

impl Benchmarks {
    fn via(&self) -> Result<Via<'_>, Error> {
        Ok(match self {
            Benchmarks::Store(s) => Via::Here(s.benches()?, &**s),
            Benchmarks::Http(h) => {
                if !h.has_feature(folo_api::FEATURE_VISION_BENCH)? {
                    return Err(Error::new(
                        StatusCode::NOT_IMPLEMENTED,
                        "not_implemented",
                        format!("the folo serve at {} has no vision benchmarks", h.base()),
                    )
                    .hint("a `folo serve --mock` has none, nor one from before them: use a real server of this version"));
                }
                Via::Http(h)
            }
        })
    }

    /// These calls with every request to a server ending by `deadline` (in process, the same calls).
    pub fn until(&self, deadline: Instant) -> Benchmarks {
        match self {
            Benchmarks::Http(h) => Benchmarks::Http(Arc::new(h.until(deadline))),
            here => here.clone(),
        }
    }

    /// Fails where there are no benchmarks (mock, or server without `vision_bench`).
    pub fn check(&self) -> Result<(), Error> {
        self.via().map(|_| ())
    }

    /// Makes a benchmark from deterministic generated scenes and returns its [`BenchDetail`].
    pub fn create_generated_bench(
        &self,
        req: CreateGeneratedBench,
    ) -> Result<crate::types::bench::BenchDetail, Error> {
        Ok(ops::detail(self.create_generated(req)?, &[]))
    }

    /// Whether this backend supports client-chosen `entry_id` and conditional `?only_if_open=true[&delete=true]` stops.
    pub(super) fn supports_upload_safe(&self) -> bool {
        match self {
            Benchmarks::Store(s) => s.benches().is_ok(),
            Benchmarks::Http(h) => h.has_feature(FEATURE_BENCH_UPLOAD_SAFE).unwrap_or(false),
        }
    }

    /// `POST /api/bench/benchmarks/{id}/entries`.
    pub fn start_entry(&self, id: &str, req: StartBenchEntry) -> Result<BenchEntry, Error> {
        self.start_entry_with_id(id, req, None)
    }

    bench_dispatch! {
        pub fn catalog(&self) -> Result<BenchCatalog, Error> {
            http(h) => h.get("/bench/catalog"), here(b, _s) => Ok(b.catalog())
        }
        pub fn list(&self) -> Result<Vec<Bench>, Error> {
            http(h) => Ok(h.get::<BenchList>("/bench/benchmarks")?.benchmarks), here(b, _s) => Ok(b.list())
        }
        pub fn get(&self, id: &str) -> Result<Bench, Error> {
            http(h) => h.get(&bench_path(id, "")?), here(b, _s) => b.get(id)
        }
        pub fn create(&self, req: CreateBench) -> Result<Bench, Error> {
            http(h) => h.post("/bench/benchmarks", &req), here(b, s) => b.create(s, req)
        }
        pub fn create_generated(&self, req: CreateGeneratedBench) -> Result<Bench, Error> {
            http(h) => {
                if !h.has_feature(FEATURE_BENCH_GENERATED_SOURCE)? {
                    return Err(Error::new(
                        StatusCode::NOT_IMPLEMENTED, "not_implemented",
                        format!("the folo serve at {} is too old for generated benchmark sources", h.base()),
                    ).hint("update folo serve, or create a benchmark from a dataset or labeling job"));
                }
                let src = &req.source;
                h.post("/bench/benchmarks", &serde_json::json!({
                    "name": req.name, "description": req.description, "plan": req.plan,
                    "source": { "kind": "generated", "images": src.images, "classes": src.classes, "imgsz": src.imgsz, "seed": src.seed, "vary_aspect": src.vary_aspect },
                }))
            },
            here(b, _s) => b.create_generated(req)
        }
        pub fn delete(&self, id: &str) -> Result<(), Error> {
            http(h) => h.delete_req(&bench_path(id, "")?), here(b, _s) => b.delete(id)
        }
        pub fn entries(&self, id: &str) -> Result<Vec<BenchEntry>, Error> {
            http(h) => Ok(h.get::<BenchEntryList>(&bench_path(id, "/entries")?)?.entries), here(b, _s) => b.entries(id)
        }
        pub fn entry(&self, id: &str, entry_id: &str) -> Result<BenchEntry, Error> {
            http(h) => h.get(&entry_path(id, entry_id, "")?), here(b, _s) => b.entry(id, entry_id)
        }
        pub(super) fn start_entry_with_id(&self, id: &str, req: StartBenchEntry, entry_id: Option<&str>) -> Result<BenchEntry, Error> {
            http(h) => {
                let mut path = bench_path(id, "/entries")?;
                if let Some(eid) = entry_id && h.has_feature(FEATURE_BENCH_UPLOAD_SAFE)? {
                    path.push_str(&format!("?entry_id={}", encode(eid)));
                }
                h.post(&path, &req)
            },
            here(b, s) => b.start_entry_with_id(s, id, req, entry_id.map(str::to_string))
        }
        pub fn add_predictions(&self, id: &str, entry_id: &str, predictions: Vec<BenchPrediction>) -> Result<BenchEntry, Error> {
            http(h) => h.post(&entry_path(id, entry_id, "/predictions")?, &BenchPredictions { predictions }),
            here(b, _s) => b.add_predictions(id, entry_id, predictions)
        }
        pub fn finish(&self, id: &str, entry_id: &str) -> Result<BenchEntry, Error> {
            http(h) => h.post_empty(&entry_path(id, entry_id, "/finish")?), here(b, _s) => b.finish_open(id, entry_id)
        }
        pub fn result(&self, id: &str, entry_id: &str) -> Result<BenchResult, Error> {
            http(h) => h.get(&entry_path(id, entry_id, "/result")?), here(b, _s) => b.result(id, entry_id)
        }
        pub fn stop_entry(&self, id: &str, entry_id: &str) -> Result<BenchEntry, Error> {
            http(h) => h.post_empty(&entry_path(id, entry_id, "/stop")?), here(b, _s) => b.stop_entry(id, entry_id)
        }
        pub(super) fn discard_open_entry(&self, id: &str, entry_id: &str) -> Result<BenchEntry, Error> {
            http(h) => h.post_empty(&entry_path(id, entry_id, "/stop?only_if_open=true&delete=true")?),
            here(b, _s) => b.discard_open_entry(id, entry_id)
        }
        pub fn delete_entry(&self, id: &str, entry_id: &str) -> Result<(), Error> {
            http(h) => h.delete_req(&entry_path(id, entry_id, "")?), here(b, _s) => b.delete_entry(id, entry_id)
        }
    }
}

/// Generates a unique client-chosen benchmark entry id (`be_` + 16 lowercase hex chars).
pub(super) fn fresh_entry_id(bench_id: &str, name: &str) -> String {
    static SEQ: AtomicU64 = AtomicU64::new(1);
    let seq = SEQ.fetch_add(1, Ordering::Relaxed);
    let nanos = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_nanos() as u64);
    let pid = std::process::id() as u64;
    let mut h = 0xCBF2_9CE4_8422_2325u64;
    for chunk in [
        &seq.to_le_bytes()[..],
        &nanos.to_le_bytes()[..],
        &pid.to_le_bytes()[..],
        bench_id.as_bytes(),
        name.as_bytes(),
    ] {
        for &b in chunk {
            h = (h ^ b as u64).wrapping_mul(0x0100_0000_01B3);
        }
    }
    h = (h ^ (h >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h = (h ^ (h >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    format!("be_{:016x}", h ^ (h >> 31))
}

fn bench_path(id: &str, rest: &str) -> Result<String, Error> {
    if id.is_empty() || matches!(id, "." | "..") {
        return Err(Error::new(
            StatusCode::NOT_FOUND,
            "bench_not_found",
            format!("benchmark '{id}' does not exist"),
        ));
    }
    Ok(format!("/bench/benchmarks/{}{rest}", encode(id)))
}

fn entry_path(id: &str, entry_id: &str, rest: &str) -> Result<String, Error> {
    let base = bench_path(id, "")?;
    if entry_id.is_empty() || matches!(entry_id, "." | "..") {
        return Err(Error::new(
            StatusCode::NOT_FOUND,
            "bench_entry_not_found",
            format!("benchmark '{id}' has no entry '{entry_id}'"),
        ));
    }
    Ok(format!("{base}/entries/{}{rest}", encode(entry_id)))
}
