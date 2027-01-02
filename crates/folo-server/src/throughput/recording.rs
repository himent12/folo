//! [`Throughput`]: the table in memory and on disk, and sample recording.

use std::path::PathBuf;
use std::sync::Mutex;
use std::time::Instant;

use folo_api::{PhaseKind, RunEstimate, ThroughputTable};

use crate::index::write_atomic;
use crate::util::{rfc3339, unix_now};

use super::api_table::table;
use super::run_estimate::{EstimateInput, estimate};
use super::{DeviceId, InferRecord, InferSample, Series, TableFile, TrainRecord, TrainSample, WRITE_EVERY};

struct Inner {
    file: TableFile,
    dirty: bool,
    last_write: Option<Instant>,
}

/// Persisted (real store) or in-memory (mock) throughput table.
pub struct Throughput {
    path: Option<PathBuf>,
    inner: Mutex<Inner>,
}

fn upsert<T>(rows: &mut Vec<T>, matches: impl Fn(&T) -> bool, make: impl FnOnce() -> T) -> &mut T {
    let i = rows.iter().position(matches).unwrap_or_else(|| {
        rows.push(make());
        rows.len() - 1
    });
    &mut rows[i]
}

impl Throughput {
    crate::util::delegate_methods! {
        fn new(path: Option<PathBuf>, file: TableFile) -> Throughput => Throughput { path, inner: Mutex::new(Inner { file, dirty: false, last_write: None }) };
        /// Creates a table that is never persisted.
        pub fn in_memory(file: TableFile) -> Throughput => Self::new(None, file);
        /// Returns a snapshot of the persisted table.
        pub fn file(&self) -> TableFile => self.inner.lock().unwrap().file.clone();
        /// Writes any pending samples to disk.
        pub fn flush(&self) => self.write(&mut self.inner.lock().unwrap());
        /// `GET /api/system/throughput`.
        pub fn table(&self, auto: &DeviceId, devices: &[DeviceId]) -> ThroughputTable => table(&self.inner.lock().unwrap().file, auto, devices);
        /// `POST /api/runs/estimate`.
        pub fn estimate(&self, input: &EstimateInput) -> RunEstimate => estimate(&self.inner.lock().unwrap().file.training, input);
    }

    /// Opens `path` (missing or malformed files start an empty table).
    pub fn open(path: PathBuf) -> Throughput {
        let file = std::fs::read(&path)
            .ok()
            .and_then(|bytes| {
                serde_json::from_slice(&bytes)
                    .map_err(|e| tracing::warn!("{}: {e}; starting a new throughput table", path.display()))
                    .ok()
            })
            .unwrap_or_default();
        Self::new(Some(path), file)
    }

    /// Adds a training sample and writes the file immediately.
    pub fn record_train(&self, s: TrainSample) -> TrainRecord {
        let mut inner = self.inner.lock().unwrap();
        let r = upsert(
            &mut inner.file.training,
            |r| r.key == s.key,
            || TrainRecord {
                key: s.key.clone(),
                mosaic: Series::default(),
                close_mosaic: Series::default(),
                val: Series::default(),
                startup: Series::default(),
                peak_vram_bytes: None,
                probes: 0,
                updated: String::new(),
            },
        );
        if let Some(v) = s.train_imgs_per_s {
            match s.phase {
                PhaseKind::Mosaic => r.mosaic.push(v),
                PhaseKind::CloseMosaic => r.close_mosaic.push(v),
            }
        }
        if let Some(v) = s.val_imgs_per_s {
            r.val.push(v);
        }
        if let Some(v) = s.startup_s {
            r.startup.push(v);
        }
        if let Some(b) = s.peak_vram_bytes.filter(|&b| b > 0) {
            r.peak_vram_bytes = Some(r.peak_vram_bytes.map_or(b, |m| m.max(b)));
        }
        r.probes += u64::from(s.probe);
        r.updated = rfc3339(unix_now());
        let out = r.clone();
        inner.dirty = true;
        self.write(&mut inner);
        out
    }

    /// Adds a prediction; flushed at most every [`WRITE_EVERY`] or on [`Throughput::flush`].
    pub fn record_infer(&self, s: InferSample) -> InferRecord {
        let mut inner = self.inner.lock().unwrap();
        let r = upsert(
            &mut inner.file.inference,
            |r| r.key == s.key,
            || InferRecord {
                key: s.key.clone(),
                total: Series::default(),
                inference: Series::default(),
                updated: String::new(),
            },
        );
        r.total.push(s.total_ms);
        r.inference.push(s.inference_ms);
        r.updated = rfc3339(unix_now());
        let out = r.clone();
        inner.dirty = true;
        if inner.last_write.is_none_or(|t| t.elapsed() >= WRITE_EVERY) {
            self.write(&mut inner);
        }
        out
    }

    fn write(&self, inner: &mut Inner) {
        let Some(path) = self.path.as_ref().filter(|_| inner.dirty) else { return };
        let bytes = serde_json::to_vec_pretty(&inner.file).expect("the table serializes");
        match write_atomic(path, &bytes) {
            Ok(()) => {
                inner.dirty = false;
                inner.last_write = Some(Instant::now());
            }
            Err(e) => tracing::warn!("writing {}: {e}", path.display()),
        }
    }
}
