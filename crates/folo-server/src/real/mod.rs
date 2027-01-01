//! `RealStore`: disk-backed datasets, training runs, models, inference, uploads, cloud runs, labeling, and benchmarks.
//!
//! Data dir layout:
//! - `datasets.json`, `datasets.removed.json`: dataset registry and tombstones (`registry`).
//! - `cache/datasets/<id>.json`, `cache/thumbs/<id>/`: dataset indexes and JPEG thumbnails.
//! - `datasets/<name>/`: synthetic and uploaded datasets.
//! - `runs/<id>/`: training runs ([`crate::runs`]); `models/`: `.folo` files; `exports/`: exported models.
//! - `cache/eval/<model id>.json`, `cache/weights/<model id>.<hash>.*`: cached evals and derived weights.
//! - `throughput.json`: measured throughput table; `uploads/<id>/`, `uploads.json`: upload sessions/fingerprints.
//! - `cloud/connections.json`, `cloud/instances/`: cloud control plane; `label/<id>/`: labeling; `bench/<id>/`: benches.
//! - `world/datasets.json`, `world/datasets/`, `world/runs/<id>/`, `world/models/`: world datasets, training runs, and models ([`crate::world`]).
//! - `rl/base_models.json`, `rl/envs/<id>.json`, `rl/runs/<id>/`, `rl/policies.json`, `rl/policies/`: RL base models, environments, runs, and policies ([`crate::rl`]).
//!
//! Files: `mod.rs`, `store.rs`, `datasets.rs`, `registry.rs`, `thumbs.rs`, `deletion.rs`, `training.rs`,
//! `models.rs`, `uploads.rs`, `gpu_idle.rs`, `tests.rs`.

mod datasets;
mod deletion;
mod gpu_idle;
mod models;
mod registry;
mod store;
mod thumbs;
mod training;
mod uploads;

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, RwLock};
use std::time::{Duration, Instant};

use folo_api::{DatasetFormat, Splits};
use folo_data::ImageDecoder;
use serde::{Deserialize, Serialize};

use crate::bench::Benches;
use crate::cloud::{self, Cloud};
use crate::engine::Predictors;
use crate::error::{Error, Result};
use crate::index::Index;
use crate::label::Labeler;
use crate::models::Models;
use crate::rl::RlService;
use crate::runs::Runs;
use crate::throughput::Throughput;
use crate::uploads::Uploads;
use crate::world::Worlds;
use datasets::load_or_build;
use gpu_idle::{GpuIdle, spawn_idle_sweeper};
use registry::{RegistryCache, read_registry};
use thumbs::ThumbCache;

/// Minimum interval between dataset fingerprint re-checks.
pub const RECHECK_EVERY: Duration = Duration::from_secs(5);
/// Maximum images `POST /api/datasets/synthetic` generates.
pub const MAX_SYNTHETIC_IMAGES: u64 = 100_000;
/// Maximum wait for the active run during [`Store::shutdown`](crate::store::Store::shutdown).
pub const SHUTDOWN_WAIT: Duration = Duration::from_secs(60);
/// Memory of uploaded images kept for the next ones, enough for two 4K photos.
const IMAGE_MEMORY: usize = 64 << 20;
/// Idle time before releasing that memory and the GPU buffer pool's after inference.
pub const GPU_IDLE_RELEASE: Duration = Duration::from_secs(30);
/// Idle time before dropping cached predictors and releasing the engine's CPU buffers.
pub const PREDICTOR_IDLE: Duration = Duration::from_secs(300);

pub(super) use crate::util::{lock_m, read_rw, write_rw};

#[derive(Clone, Debug, Serialize, Deserialize)]
struct Registration {
    id: String,
    name: String,
    path: String,
    format: DatasetFormat,
    created: String,
    #[serde(default)]
    classes: Vec<String>,
    #[serde(default)]
    splits: Splits,
}

enum State {
    Pending,
    Ready(Arc<Index>),
    Failed(Error),
}

struct Slot {
    state: State,
    checked: Instant,
    checking: bool,
}

struct Entry {
    id: String,
    reg: Mutex<Registration>,
    slot: Mutex<Slot>,
    ready: Condvar,
    deleted: Mutex<bool>,
    shared: AtomicBool,
    rollback_token: Option<String>,
}

impl Entry {
    fn with_rollback(reg: Registration, state: State, rollback_token: Option<String>) -> Entry {
        Entry {
            id: reg.id.clone(),
            reg: Mutex::new(reg),
            slot: Mutex::new(Slot { state, checked: Instant::now(), checking: false }),
            ready: Condvar::new(),
            deleted: Mutex::new(false),
            shared: AtomicBool::new(rollback_token.is_none()),
            rollback_token,
        }
    }

    fn write_cache(&self, write: impl FnOnce()) {
        let deleted = lock_m(&self.deleted);
        if !*deleted {
            write();
        }
    }

    fn reg(&self) -> Registration {
        lock_m(&self.reg).clone()
    }

    fn set(&self, state: State) {
        let mut slot = lock_m(&self.slot);
        (slot.state, slot.checked, slot.checking) = (state, Instant::now(), false);
        self.ready.notify_all();
    }

    fn current(&self) -> Result<Arc<Index>> {
        let mut slot = lock_m(&self.slot);
        loop {
            match &slot.state {
                State::Pending => slot = self.ready.wait(slot).unwrap_or_else(|p| p.into_inner()),
                State::Ready(i) => return Ok(i.clone()),
                State::Failed(e) => return Err(e.clone()),
            }
        }
    }
}

#[derive(Default)]
struct EntryTable {
    list: Vec<Arc<Entry>>,
    by_id: HashMap<String, Arc<Entry>>,
}

impl EntryTable {
    fn from_entries(list: Vec<Arc<Entry>>) -> Self {
        let by_id = list.iter().map(|e| (e.id.clone(), e.clone())).collect();
        Self { list, by_id }
    }
    fn get(&self, id: &str) -> Option<Arc<Entry>> {
        self.by_id.get(id).cloned()
    }
    fn insert(&mut self, entry: Arc<Entry>) {
        self.by_id.insert(entry.id.clone(), entry.clone());
        self.list.push(entry);
    }
    fn remove(&mut self, id: &str) -> Option<Arc<Entry>> {
        let removed = self.by_id.remove(id)?;
        self.list.retain(|e| e.id != id);
        Some(removed)
    }
}

/// Disk-backed [`Store`](crate::Store) implementation.
pub struct RealStore {
    data_dir: PathBuf,
    entries: RwLock<EntryTable>,
    registry: Mutex<RegistryCache>,
    thumbs: Mutex<ThumbCache>,
    registry_unread: AtomicBool,
    files: RwLock<()>,
    recheck_every: Duration,
    runs: Arc<Runs>,
    models: Models,
    predictors: Arc<Predictors>,
    images: Arc<ImageDecoder>,
    idle: Arc<GpuIdle>,
    device: String,
    precision: folo_vision::Precision,
    throughput: Arc<Throughput>,
    digests: crate::cli::Digests,
    uploads: Arc<Uploads>,
    cloud: Arc<Cloud>,
    labeler: Labeler,
    benches: Option<Benches>,
    worlds: Worlds,
    rl: RlService,
}

impl RealStore {
    /// Checks that core subdirectories under `data_dir` are readable directories where they exist.
    pub fn check_layout(data_dir: &Path) -> std::result::Result<(), String> {
        for name in ["runs", "label", "bench", "datasets", "models", "uploads", "world", "rl"] {
            let p = data_dir.join(name);
            let unread = |e| format!("cannot read the folder {}: {e}", p.display());
            let meta = match std::fs::metadata(&p) {
                Ok(meta) => meta,
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
                Err(e) => return Err(unread(e)),
            };
            if !meta.is_dir() {
                return Err(format!(
                    "{} is a file, where the data dir keeps the folder {name}/: move the file away and start again",
                    p.display()
                ));
            }
            std::fs::read_dir(&p).map_err(unread)?;
        }
        Ok(())
    }

    /// Opens the store rooted at `data_dir` with FOLO's default cloud providers.
    pub fn open(data_dir: PathBuf) -> RealStore {
        Self::open_inner(data_dir, folo_cloud::providers(), cloud::Tuning::default(), true)
    }

    #[cfg(test)]
    pub(crate) fn runs_for_test(&self) -> &Arc<Runs> {
        &self.runs
    }

    /// Opens the store without vision benchmarks (`folo mcp --confine`).
    pub fn open_without_benches(data_dir: PathBuf) -> RealStore {
        Self::open_inner(data_dir, folo_cloud::providers(), cloud::Tuning::default(), false)
    }

    /// Opens the store with custom cloud providers and timings.
    pub fn open_with_cloud(
        data_dir: PathBuf,
        providers: Vec<Arc<dyn folo_cloud::Provider>>,
        tuning: cloud::Tuning,
    ) -> RealStore {
        Self::open_inner(data_dir, providers, tuning, true)
    }

    fn open_inner(
        data_dir: PathBuf,
        providers: Vec<Arc<dyn folo_cloud::Provider>>,
        tuning: cloud::Tuning,
        open_benches: bool,
    ) -> RealStore {
        let registry_unread = AtomicBool::new(false);
        let mut registry_cache = RegistryCache::default();
        let before_stamps = RegistryCache::stamps(&data_dir);
        let regs = match read_registry(&data_dir) {
            Ok(file) => {
                registry_cache.seed(&data_dir, before_stamps, &file);
                file.datasets
            }
            Err(e) => {
                tracing::error!(
                    "{e}; listing, registering and unregistering datasets is disabled until it is fixed and folo serve \
                     started again"
                );
                registry_unread.store(true, Ordering::SeqCst);
                Vec::new()
            }
        };
        let entries: Vec<_> =
            regs.into_iter().map(|r| Arc::new(Entry::with_rollback(r, State::Pending, None))).collect();
        if !entries.is_empty() {
            let (todo, dir) = (entries.clone(), data_dir.clone());
            if let Err(err) = std::thread::Builder::new().name("folo-index".into()).spawn(move || {
                use rayon::prelude::*;
                todo.par_iter().for_each(|e| load_or_build(&dir, e));
            }) {
                tracing::error!("could not start the indexing thread: {err}");
                entries
                    .iter()
                    .for_each(|e| e.set(State::Failed(Error::internal("indexing thread did not start"))));
            }
        }
        let throughput = Arc::new(Throughput::open(data_dir.join(crate::throughput::FILE)));
        let runs = Runs::open(data_dir.join("runs"), throughput.clone());
        let predictors = Arc::new(Predictors::default());
        let images = Arc::new(ImageDecoder::new(IMAGE_MEMORY));
        let idle = Arc::new(GpuIdle::new());
        let benches = open_benches.then(|| {
            let idle = idle.clone();
            let guard: crate::bench::InferenceGuard = Arc::new(move |device| {
                let g = idle.using();
                g.on(device);
                Box::new(g)
            });
            Benches::open(&data_dir, Some(guard))
        });
        spawn_idle_sweeper(
            Arc::downgrade(&idle),
            Arc::downgrade(&predictors),
            Arc::downgrade(&images),
            Arc::downgrade(&runs),
        );
        let uploads = Uploads::open(&data_dir);
        let cloud = Arc::new(Cloud::with(&data_dir, providers, tuning));
        cloud.recover_and_reap(&runs);
        let worlds = Worlds::open_with_cloud(&data_dir, Some(cloud.clone()));
        let rl = RlService::open(&data_dir);
        RealStore {
            labeler: Labeler::open(&data_dir),
            models: Models::new(data_dir.clone()),
            data_dir,
            entries: RwLock::new(EntryTable::from_entries(entries)),
            registry: Mutex::new(registry_cache),
            thumbs: Mutex::new(ThumbCache::default()),
            registry_unread,
            files: RwLock::new(()),
            recheck_every: RECHECK_EVERY,
            runs,
            predictors,
            images,
            idle,
            device: "auto".into(),
            precision: folo_vision::Precision::F32,
            throughput,
            digests: Default::default(),
            uploads,
            cloud,
            benches,
            worlds,
            rl,
        }
    }

    crate::util::delegate_methods! {
        /// Sets inference/validation precision (default `F32`).
        pub fn precision(mut self, precision: folo_vision::Precision) -> RealStore => { self.precision = precision; self };
        /// Test support: trains world models with `WorldScale::TinyTest` for fast CPU integration tests.
        #[doc(hidden)]
        pub fn tiny_world_scale(self, on: bool) -> RealStore => { self.worlds.set_tiny_scale(on); self };
        /// Enable the private one-job exchange on a provisioned Colab worker.
        #[doc(hidden)]
        pub fn colab_swarm_worker(self, enabled: bool) -> RealStore => { if enabled { self.runs.swarm.get_or_init(|| Arc::new(crate::SwarmWorker::new(false))); } self };
        /// In-process integration tests only, permitting ephemeral IPv4 loopback peers.
        #[doc(hidden)]
        pub fn loopback_swarm_worker(self) -> RealStore => { self.runs.swarm.get_or_init(|| Arc::new(crate::SwarmWorker::new(true))); self };
        /// Overrides GPU pool and predictor idle release timeouts.
        pub fn gpu_idle_release(self, pool: Duration, predictors: Duration) -> RealStore => { self.idle.release_after_ms.store(pool.as_millis() as u64, Ordering::Relaxed); self.idle.predictors_after_ms.store(predictors.as_millis() as u64, Ordering::Relaxed); self };
        /// Overrides upload session idle timeout.
        pub fn upload_idle(self, idle: Duration) -> RealStore => { self.uploads.set_idle(idle); self };
        /// Test support: pauses training runs after each epoch while `on` is true.
        #[doc(hidden)]
        pub fn hold_runs_after_epochs(&self, on: bool) => self.runs.hold_after_epochs(on);
        /// Overrides the timeout for open external benchmark entries.
        pub fn bench_open_timeout(self, timeout: Duration) -> RealStore => { if let Some(b) = &self.benches { b.set_open_timeout(timeout); } self };
        /// Test support: runs one open-benchmark expiry sweep at `now`.
        #[doc(hidden)]
        pub fn expire_bench_entries_at(&self, now: Instant) => if let Some(b) = &self.benches { b.expire_open_entries_at(now); };
        /// Test support: holds benchmark model entries before grading while `on` is true.
        #[doc(hidden)]
        pub fn hold_bench_entries(&self, on: bool) => if let Some(b) = &self.benches { b.hold_entries(on); };
        /// Test support: replaces labeling agents with scripted ones.
        #[doc(hidden)]
        pub fn label_agents(mut self, agents: Vec<Arc<dyn crate::label::Agent>>) -> RealStore => { self.labeler.set_agents(agents); self };
        /// Test support: overrides labeling save interval.
        #[doc(hidden)]
        pub fn label_save_every(mut self, every: Duration) -> RealStore => { self.labeler.set_save_every(every); self };
        /// Test support: overrides labeling transient fault backoff.
        #[doc(hidden)]
        pub fn label_transient_backoff(mut self, backoff: Duration) -> RealStore => { self.labeler.set_transient_backoff(backoff); self };
        /// Overrides the dataset fingerprint re-check interval.
        pub fn recheck_every(mut self, every: Duration) -> RealStore => { self.recheck_every = every; self };
    }

    /// Sets default inference/eval device (`auto`, `cpu`, `gpu:<n>`).
    pub fn device(mut self, device: impl Into<String>) -> RealStore {
        self.device = device.into();
        if let Some(benches) = &self.benches {
            benches.set_device(&self.device);
        }
        self.worlds.set_device(&self.device);
        self.rl.set_device(&self.device);
        self
    }

    /// Lists downloaded published weights under `dir` as models.
    pub fn published_weights(mut self, dir: impl Into<PathBuf>) -> RealStore {
        self.models.set_published(Some(dir.into()));
        self
    }
}

impl Drop for RealStore {
    fn drop(&mut self) {
        self.cloud.shutdown();
        if let Some(benches) = &self.benches {
            benches.shutdown();
        }
        self.labeler.shutdown();
        self.rl.shutdown(None);
        self.worlds.shutdown(None);
        self.runs.shutdown(None);
    }
}

#[cfg(test)]
mod tests;
