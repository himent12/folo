//! Registered datasets: cached index loading, re-checking, registration, and rollback-safe unregistration.

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::Instant;

use axum::http::StatusCode;
use folo_api::{Dataset, DatasetFormat};

use crate::error::{Error, Result};
use crate::index::{Fingerprint, INDEX_VERSION, Index, default_name, free_name, write_atomic};
use crate::runs::DatasetRef;
use crate::store::Store;
use crate::util::{claim_dir, fnv1a, rfc3339, unique_id, unix_now};

use super::registry::{Gains, RegistryFile, Tombstone, read_registry, registry_path, tombstones_path};
use super::{Entry, EntryTable, RealStore, Registration, State, lock_m, read_rw, write_rw};

struct CheckingGuard<'a>(&'a Entry, bool);
impl Drop for CheckingGuard<'_> {
    fn drop(&mut self) {
        if self.1 {
            lock_m(&self.0.slot).checking = false;
        }
    }
}

pub(super) enum Naming {
    Default,
    Given(String),
    Unique(String),
}

fn new_rollback_token() -> String {
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    let seq = NEXT.fetch_add(1, Ordering::Relaxed);
    let mut rnd = [0u8; 12];
    let _ = getrandom::fill(&mut rnd);
    let mut out = format!("{seq:x}-");
    for b in rnd {
        use std::fmt::Write;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

impl RealStore {
    pub(super) fn entry(&self, id: &str) -> Result<Arc<Entry>> {
        self.entries.read().unwrap().get(id).ok_or_else(|| Error::not_found("dataset", id))
    }

    pub(super) fn read_registry_cached(&self) -> Result<RegistryFile> {
        lock_m(&self.registry).read(&self.data_dir)
    }

    pub(super) fn fresh_index(&self, e: &Entry) -> Result<Arc<Index>> {
        let current = e.current();
        {
            let mut slot = e.slot.lock().unwrap();
            if slot.checking || slot.checked.elapsed() < self.recheck_every {
                return current;
            }
            slot.checking = true;
        }
        let mut guard = CheckingGuard(e, true);
        if let Ok(cur) = &current
            && Fingerprint::of(&cur.watched, &cur.excluded) == cur.fingerprint
        {
            let mut slot = e.slot.lock().unwrap();
            (slot.checked, slot.checking, guard.1) = (Instant::now(), false, false);
            return current;
        }
        let reg = e.reg();
        tracing::info!(id = %reg.id, "dataset files changed; re-indexing");
        let res = build_and_cache(&self.data_dir, e, &reg, |idx| self.snapshot(e, idx));
        guard.1 = false;
        res
    }

    fn snapshot(&self, e: &Entry, idx: &Index) {
        let _list = self.entries.write().unwrap();
        let changed = {
            let mut r = e.reg.lock().unwrap();
            let changed = r.classes != idx.classes || r.splits != idx.splits;
            (r.classes, r.splits) = (idx.classes.clone(), idx.splits);
            changed
        };
        if changed && let Ok(mut file) = self.read_registry_cached() {
            let r = e.reg();
            file.datasets.iter_mut().filter(|x| x.id == r.id).for_each(|x| *x = r.clone());
            if let Err(err) = lock_m(&self.registry).write(&self.data_dir, &mut file, Gains::Registration) {
                tracing::warn!("{err}");
            }
        }
    }

    pub(super) fn meta(reg: &Registration, idx: Option<&Index>) -> Dataset {
        Dataset {
            id: reg.id.clone(),
            name: reg.name.clone(),
            path: folo_api::json::path(&reg.path),
            format: idx.map_or(reg.format, |i| i.format),
            classes: idx.map_or_else(|| reg.classes.clone(), |i| i.classes.clone()),
            created: reg.created.clone(),
            splits: idx.map_or(reg.splits, |i| i.splits),
            stats: idx.map(|i| i.stats.clone()),
            revision: idx.map(|i| i.fingerprint.hash.clone()),
        }
    }

    pub(super) fn registry_loaded(&self) -> Result<()> {
        if !self.registry_unread.load(Ordering::SeqCst) {
            return Ok(());
        }
        let n = read_registry(&self.data_dir)?.datasets.len();
        if n == 0 {
            self.registry_unread.store(false, Ordering::SeqCst);
            return Ok(());
        }
        let (path, s) = (registry_path(&self.data_dir), if n == 1 { "" } else { "s" });
        Err(Error::new(
            StatusCode::INTERNAL_SERVER_ERROR,
            "internal",
            format!("{} lists {n} dataset{s} this server did not load when it started", path.display()),
        )
        .hint("restart folo serve to load them"))
    }

    pub(super) fn register(&self, name: Naming, path: String, format: DatasetFormat) -> Result<Dataset> {
        self.register_tracked(name, path, format, false).map(|(ds, _)| ds)
    }

    pub(super) fn register_tracked(
        &self,
        name: Naming,
        path: String,
        format: DatasetFormat,
        exclusive: bool,
    ) -> Result<(Dataset, Option<String>)> {
        self.registry_loaded()?;
        let path = crate::index::resolve_input_path(&path).to_string_lossy().into_owned();
        let want = std::fs::canonicalize(&path).ok();
        let same = |table: &EntryTable| {
            let want = want.as_ref()?;
            table.iter().find_map(|e| {
                let r_path = {
                    let r = e.reg.lock().unwrap();
                    if format != DatasetFormat::Auto && format != r.format {
                        return None;
                    }
                    r.path.clone()
                };
                (std::fs::canonicalize(&r_path).ok().as_ref() == Some(want)).then(|| e.clone())
            })
        };
        let existing = {
            let table = self.entries.read().unwrap();
            same(&table).map(|e| {
                e.shared.store(true, Ordering::SeqCst);
                e.id().to_string()
            })
        };
        if let Some(id) = existing {
            return self.get_dataset(&id).map(|ds| (ds, None));
        }
        crate::index::preflight(&path, format)?;
        let _files = read_rw(&self.files);
        let idx = Arc::new(Index::build(&path, format, &own_state(&self.data_dir))?);
        let mut table = self.entries.write().unwrap();
        if let Some(e) = same(&table) {
            e.shared.store(true, Ordering::SeqCst);
            let id = e.id().to_string();
            drop(table);
            return self.get_dataset(&id).map(|ds| (ds, None));
        }
        let mut file = self.read_registry_cached()?;
        let used = self.run_dataset_ids();
        let live = |id: &str| table.contains(id);
        let back = want
            .as_deref()
            .and_then(|w| file.tombstones.iter().position(|t| t.is(w, idx.format) && !live(&t.id)));
        let id = match back {
            Some(i) => file.tombstones.remove(i).id,
            None => unique_id("ds", fnv1a(path.as_bytes()) ^ unix_now().to_bits(), |id| {
                live(id) || file.holds(id) || used.contains(id)
            }),
        };
        let taken = |n: &str| {
            let lo = n.to_lowercase();
            table.iter().any(|e| e.reg.lock().unwrap().name.to_lowercase() == lo)
                || file.datasets.iter().any(|r| r.name.to_lowercase() == lo)
        };
        let name = match name {
            Naming::Given(n) if !n.trim().is_empty() => n,
            Naming::Unique(n) if !n.trim().is_empty() => free_name(n, taken),
            _ => default_name(Path::new(&path), taken),
        };
        let reg = Registration {
            id,
            name,
            path,
            format: idx.format,
            created: rfc3339(unix_now()),
            classes: idx.classes.clone(),
            splits: idx.splits,
        };
        file.datasets.push(reg.clone());
        self.save_registry(&mut file, Gains::Registration)?;
        let out = Self::meta(&reg, Some(&idx));
        let rollback = exclusive.then(new_rollback_token);
        let entry = Arc::new(Entry::with_rollback(reg, State::Ready(idx.clone()), rollback.clone()));
        save_index(&self.data_dir, &entry, &idx);
        table.insert(entry);
        Ok((out, rollback))
    }

    fn run_dataset_ids(&self) -> HashSet<String> {
        self.runs.entries().iter().map(|e| e.dataset().id).collect()
    }

    pub(super) fn save_registry(&self, file: &mut RegistryFile, gains: Gains) -> Result<()> {
        let used = self.run_dataset_ids();
        file.prune(&|id| used.contains(id));
        lock_m(&self.registry).write(&self.data_dir, file, gains)
    }

    pub(super) fn unregister(&self, id: &str) -> Result<()> {
        self.registry_loaded()?;
        self.unregister_locked(id, self.entries.write().unwrap())
    }

    pub(super) fn unregister_if_unused(&self, id: &str, token: &str) -> Result<()> {
        let _files = write_rw(&self.files);
        self.registry_loaded()?;
        let table = self.entries.write().unwrap();
        let entry = table.get(id).ok_or_else(|| Error::not_found("dataset", id))?;
        let in_use = |msg: &str| Error::conflict("dataset_in_use", format!("dataset '{id}' {msg}"));
        if entry.rollback_token.as_deref() != Some(token) {
            return Err(in_use("registration does not match rollback token"));
        }
        if entry.shared.load(Ordering::SeqCst) {
            return Err(in_use("is shared by another caller"));
        }
        if self.runs.entries().iter().any(|e| e.dataset().id == id) {
            return Err(in_use("is referenced by a training run"));
        }
        if self.benches.as_ref().is_some_and(|b| b.references_dataset(id)) {
            return Err(in_use("is referenced by a benchmark"));
        }
        self.unregister_locked(id, table)
    }

    fn unregister_locked(
        &self,
        id: &str,
        mut table: std::sync::RwLockWriteGuard<'_, EntryTable>,
    ) -> Result<()> {
        let mut file = self.read_registry_cached()?;
        let entry = table.get(id);
        let reg = entry
            .as_ref()
            .map(|e| e.reg())
            .or_else(|| file.datasets.iter().find(|r| r.id == id).cloned())
            .ok_or_else(|| Error::not_found("dataset", id))?;
        file.datasets.retain(|r| r.id != id);
        file.tombstones.retain(|t| t.id != id);
        file.tombstones.push(Tombstone::of(&reg, rfc3339(unix_now())));
        self.save_registry(&mut file, Gains::Tombstone)?;
        table.remove(id);
        let _deleted = entry.as_ref().map(|e| {
            let mut d = e.deleted.lock().unwrap();
            *d = true;
            d
        });
        lock_m(&self.thumbs).evict_dataset(id);
        let _ = std::fs::remove_file(index_path(&self.data_dir, id));
        let _ = std::fs::remove_dir_all(self.thumbs_dir(id));
        Ok(())
    }

    pub(super) fn thumbs_dir(&self, id: &str) -> PathBuf {
        self.data_dir.join("cache").join("thumbs").join(id)
    }

    pub(super) fn dataset_ref(&self, e: &Entry) -> DatasetRef {
        let r = e.reg();
        DatasetRef { id: r.id, name: r.name, path: r.path, format: r.format, classes: r.classes }
    }

    pub(super) fn claim_dataset_dir(&self, base: &str) -> Result<PathBuf> {
        let parent = self.data_dir.join("datasets");
        claim_dir(&parent, base)
            .map_err(|e| Error::internal(format!("creating a folder in {}: {e}", parent.display())))
    }
}

fn folder_gone(err: Error, reg: &Registration) -> Error {
    if err.body.code != "path_not_found" || Path::new(&reg.path).exists() {
        return err;
    }
    let (name, path) = (&reg.name, folo_data::paths::shown(&reg.path));
    Error::new(
        StatusCode::NOT_FOUND,
        "path_not_found",
        format!("the folder of dataset '{name}' is gone: '{path}' does not exist"),
    )
    .hint(format!(
        "move the folder back (FOLO picks it up again within seconds), or unregister the dataset with \
         DELETE /api/datasets/{} (its files are never deleted)",
        reg.id
    ))
}

fn own_state(dir: &Path) -> Vec<PathBuf> {
    vec![dir.join("cache"), dir.join("label"), dir.join("bench"), registry_path(dir), tombstones_path(dir)]
}

pub(super) fn index_path(dir: &Path, id: &str) -> PathBuf {
    dir.join("cache").join("datasets").join(format!("{id}.json"))
}

fn save_index(dir: &Path, e: &Entry, idx: &Index) {
    if folo_data::guard::installed() {
        return;
    }
    let (id, path) = (e.id(), index_path(dir, e.id()));
    let bytes = serde_json::to_vec(idx).expect("indexes serialize");
    e.write_cache(|| {
        if let Err(err) = write_atomic(&path, &bytes) {
            tracing::warn!("caching the index of {id} in {}: {err}", path.display());
        }
    });
}

fn build_and_cache(
    dir: &Path,
    e: &Entry,
    reg: &Registration,
    on_ready: impl FnOnce(&Index),
) -> Result<Arc<Index>> {
    match Index::build(&reg.path, reg.format, &own_state(dir)).map_err(|err| folder_gone(err, reg)) {
        Ok(idx) => {
            let idx = Arc::new(idx);
            save_index(dir, e, &idx);
            on_ready(&idx);
            e.set(State::Ready(idx.clone()));
            Ok(idx)
        }
        Err(err) => {
            e.set(State::Failed(err.clone()));
            Err(err)
        }
    }
}

pub(super) fn load_or_build(dir: &Path, e: &Entry) {
    let reg = e.reg();
    let cached = (!folo_data::guard::installed())
        .then(|| std::fs::read(index_path(dir, &reg.id)).ok())
        .flatten()
        .and_then(|b| serde_json::from_slice::<Index>(&b).ok())
        .filter(|i| i.version == INDEX_VERSION && i.is_fresh());
    if let Some(idx) = cached {
        tracing::debug!(id = %reg.id, "loaded the cached index");
        e.set(State::Ready(Arc::new(idx)));
        return;
    }
    let t0 = Instant::now();
    if let Err(err) = build_and_cache(dir, e, &reg, |idx| {
        tracing::info!(id = %reg.id, images = idx.images.len(), secs = t0.elapsed().as_secs_f32(), "indexed");
    }) {
        tracing::warn!(id = %reg.id, path = %reg.path, "indexing failed: {err}");
    }
}
