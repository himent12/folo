//! Real-store models: `.folo` header metadata, bounded LRU caches, `<data dir>/models` scanning, published
//! weights, `/eval` + `POST /api/val`, preset profiling (`/profile`), derived `/weights`, and `/export`.
//!
//! Files: `mod.rs`, `meta.rs`, `weights.rs`, `eval.rs`, `profile.rs`, `export.rs`, `tests.rs`.

mod eval;
mod export;
mod meta;
mod profile;
mod weights;

#[cfg(test)]
mod tests;

use std::borrow::Borrow;
use std::collections::{HashMap, HashSet};
use std::hash::Hash;
use std::path::{Component, Path, PathBuf};
use std::sync::{Arc, Mutex};

use folo_api::ModelSource;

use crate::engine::FileKey;
use crate::error::{Error, Result};

pub use eval::{EVAL_BATCH, check_val_params, val_with_spec};
pub(crate) use eval::{check_val_fields, summarize_diagnostics};
pub use export::onnx_export;
pub use meta::{FileMeta, ModelRef, file_model_id, model_of};
pub(crate) use meta::{gflops_640, other_task, read_meta, require_detector};
pub use profile::{checkpoint_profile_for_model, profile_predictor_for_api};
pub(crate) use profile::{copy_canonical_samples, empty_profile_samples, profile_overrides};

use eval::EvalCache;
use weights::DerivedLocks;

pub(crate) const MAX_META_CACHE: usize = 4096;
pub(crate) const MAX_SKIPPED_CACHE: usize = 512;
pub(crate) const MAX_FILE_ID_CACHE: usize = 4096;
pub(crate) const MAX_EVAL_CACHE: usize = 128;

pub(super) use crate::util::lock_m;

pub(super) fn file_mtime_nanos(fk: &FileKey) -> u128 {
    fk.modified.and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map_or(0, |d| d.as_nanos())
}

pub(crate) struct BoundedCache<K, V> {
    cap: usize,
    clock: u64,
    entries: HashMap<K, (u64, V)>,
}

impl<K: Eq + Hash, V> BoundedCache<K, V> {
    crate::util::delegate_methods! {
        pub(crate) fn new(cap: usize) -> Self => Self { cap, clock: 0, entries: HashMap::new() };
        fn tick(&mut self) -> u64 => { self.clock = self.clock.wrapping_add(1); self.clock };
        pub(crate) fn cap(&self) -> usize => self.cap;
        #[cfg(test)]
        pub(crate) fn len(&self) -> usize => self.entries.len();
    }

    pub(crate) fn get<Q: Hash + Eq + ?Sized>(&mut self, key: &Q) -> Option<&V>
    where
        K: Borrow<Q>,
    {
        let stamp = self.tick();
        self.entries.get_mut(key).map(|(last, val)| {
            *last = stamp;
            &*val
        })
    }

    pub(crate) fn insert(&mut self, key: K, val: V) -> Option<V>
    where
        K: Clone,
    {
        if self.cap == 0 {
            return None;
        }
        let stamp = self.tick();
        if let Some((last, existing)) = self.entries.get_mut(&key) {
            *last = stamp;
            return Some(std::mem::replace(existing, val));
        }
        if self.entries.len() >= self.cap
            && let Some(oldest) = self.entries.iter().min_by_key(|(_, (t, _))| *t).map(|(k, _)| k.clone())
        {
            self.entries.remove(&oldest);
        }
        self.entries.insert(key, (stamp, val));
        None
    }

    pub(crate) fn remove<Q: Hash + Eq + ?Sized>(&mut self, key: &Q) -> Option<V>
    where
        K: Borrow<Q>,
    {
        self.entries.remove(key).map(|(_, v)| v)
    }

    pub(crate) fn contains_key<Q: Hash + Eq + ?Sized>(&self, key: &Q) -> bool
    where
        K: Borrow<Q>,
    {
        self.entries.contains_key(key)
    }
}

fn is_regular_model_file(models_dir: &Path, path: &Path) -> bool {
    if !path.extension().is_some_and(|x| x.eq_ignore_ascii_case("folo")) {
        return false;
    }
    let Ok(rel) = path.strip_prefix(models_dir) else { return false };
    let mut components = rel.components().peekable();
    if components.peek().is_none() {
        return false;
    }
    let mut cur = models_dir.to_path_buf();
    while let Some(comp) = components.next() {
        let Component::Normal(part) = comp else { return false };
        cur.push(part);
        let Ok(meta) = std::fs::symlink_metadata(&cur) else { return false };
        let ft = meta.file_type();
        if ft.is_symlink() || if components.peek().is_some() { !ft.is_dir() } else { !ft.is_file() } {
            return false;
        }
    }
    true
}

/// Metadata, eval, file-id, and derived-weights caches.
pub struct Models {
    data_dir: PathBuf,
    published_dir: Option<PathBuf>,
    meta: Mutex<BoundedCache<PathBuf, (FileKey, Arc<FileMeta>)>>,
    evals: Mutex<EvalCache>,
    skipped: Mutex<BoundedCache<PathBuf, FileKey>>,
    by_id: Mutex<BoundedCache<String, PathBuf>>,
    derived: Mutex<DerivedLocks>,
}

impl Models {
    /// Creates caches rooted at `data_dir`.
    pub fn new(data_dir: PathBuf) -> Models {
        Models::with_caps(data_dir, MAX_META_CACHE, MAX_SKIPPED_CACHE, MAX_FILE_ID_CACHE, MAX_EVAL_CACHE)
    }

    pub(crate) fn with_caps(
        data_dir: PathBuf,
        meta_cap: usize,
        skipped_cap: usize,
        file_id_cap: usize,
        eval_cap: usize,
    ) -> Models {
        Models {
            data_dir,
            published_dir: None,
            meta: Mutex::new(BoundedCache::new(meta_cap)),
            evals: Mutex::new(EvalCache::new(eval_cap)),
            skipped: Mutex::new(BoundedCache::new(skipped_cap)),
            by_id: Mutex::new(BoundedCache::new(file_id_cap)),
            derived: Mutex::default(),
        }
    }

    /// Logs once per file version that `path` was skipped due to `err`.
    pub fn warn_skipped(&self, path: &Path, err: &Error) -> bool {
        let Ok(key) = FileKey::of(path) else { return false };
        if lock_m(&self.skipped).insert(path.to_path_buf(), key.clone()).as_ref() == Some(&key) {
            return false;
        }
        tracing::warn!("skipping {}: {err}", path.display());
        true
    }

    crate::util::delegate_methods! {
        /// Sets the `folo weights` cache directory listed as published models.
        pub fn set_published(&mut self, dir: Option<PathBuf>) => { self.published_dir = dir; };
        /// Returns the configured published weights cache directory.
        pub fn published_dir(&self) -> Option<&Path> => self.published_dir.as_deref();
        /// Lists downloaded published weights as models.
        pub fn published(&self) -> Vec<ModelRef> => self.published_dir.as_deref().map_or_else(Vec::new, |dir| folo_api::weights::PUBLISHED.iter().filter_map(|p| self.published_entry(dir, p)).collect());
        /// Looks up one downloaded published model by `name`.
        pub fn published_model(&self, name: &str) -> Option<ModelRef> => self.published_entry(self.published_dir.as_ref()?, folo_api::weights::find(name)?);
        /// Directory scanned for `.folo` files.
        pub fn models_dir(&self) -> PathBuf => self.data_dir.join("models");
        /// Reads header metadata for `path`, cached by [`FileKey`].
        pub fn meta(&self, path: &Path) -> Result<Arc<FileMeta>> => self.meta_inner(path, true);
    }

    fn published_entry(&self, dir: &Path, p: &folo_api::weights::Published) -> Option<ModelRef> {
        let path = dir.join(p.asset);
        if !path.is_file() {
            return None;
        }
        match self.meta(&path) {
            Ok(meta) => {
                let mut model = model_of(p.name.to_string(), p.name.to_string(), &meta, None, meta.metrics);
                model.source = Some(ModelSource::Published);
                model.about = Some(p.about.to_string());
                Some(ModelRef::new(model, path, None).with_arch_name(meta.arch_name.clone()))
            }
            Err(e) => {
                self.warn_skipped(&path, &e);
                None
            }
        }
    }

    fn meta_inner(&self, path: &Path, insert_on_miss: bool) -> Result<Arc<FileMeta>> {
        let key = FileKey::of(path).map_err(|e| Error::internal(format!("{}: {e}", path.display())))?;
        if let Some((k, m)) = lock_m(&self.meta).get(path)
            && *k == key
        {
            return Ok(m.clone());
        }
        let m = Arc::new(read_meta(path)?);
        let mut guard = lock_m(&self.meta);
        if insert_on_miss || guard.contains_key(path) {
            guard.insert(path.to_path_buf(), (key, m.clone()));
        }
        Ok(m)
    }

    fn file_model_at(&self, path: PathBuf, insert_meta: bool, insert_by_id: bool) -> Option<ModelRef> {
        match self.meta_inner(&path, insert_meta) {
            Ok(meta) => {
                let id = file_model_id(&path);
                let name =
                    path.file_stem().map_or_else(|| "model".into(), |s| s.to_string_lossy().into_owned());
                let model = model_of(id.clone(), name, &meta, None, meta.metrics);
                if insert_by_id {
                    lock_m(&self.by_id).insert(id, path.clone());
                }
                Some(ModelRef::new(model, path, None).with_arch_name(meta.arch_name.clone()))
            }
            Err(e) => {
                self.warn_skipped(&path, &e);
                None
            }
        }
    }

    fn collect_model_files(&self) -> Vec<PathBuf> {
        let dir = self.models_dir();
        if !dir.is_dir() {
            return Vec::new();
        }
        let mut files: Vec<_> = walkdir::WalkDir::new(&dir)
            .into_iter()
            .filter_map(|e| e.ok())
            .filter(|e| e.file_type().is_file())
            .map(|e| e.into_path())
            .filter(|p| p.extension().is_some_and(|x| x.eq_ignore_ascii_case("folo")))
            .collect();
        files.sort();
        files
    }

    /// Looks up one `.folo` file model under `<data dir>/models` by `id`.
    pub fn file_model(&self, id: &str) -> Option<ModelRef> {
        let dir = self.models_dir();
        let cached = lock_m(&self.by_id).get(id).cloned();
        if let Some(path) = cached {
            if is_regular_model_file(&dir, &path) && file_model_id(&path) == id {
                if let Some(m) = self.file_model_at(path.clone(), true, true) {
                    return Some(m);
                }
            } else {
                lock_m(&self.meta).remove(&path);
                lock_m(&self.skipped).remove(&path);
            }
            lock_m(&self.by_id).remove(id);
        }
        self.collect_model_files()
            .into_iter()
            .filter(|p| file_model_id(p) == id)
            .find_map(|p| self.file_model_at(p, true, true))
    }

    /// Recursively scans `<data dir>/models` for `.folo` files.
    pub fn scan(&self) -> Vec<ModelRef> {
        let files = self.collect_model_files();
        let mut meta_budget = lock_m(&self.meta).cap();
        let mut id_budget = lock_m(&self.by_id).cap();
        let (mut seen_ids, mut out) = (HashSet::new(), Vec::with_capacity(files.len()));
        for path in files {
            let allow_meta = meta_budget > 0;
            let Some(m) = self.file_model_at(path, allow_meta, false) else { continue };
            meta_budget = meta_budget.saturating_sub(usize::from(allow_meta));
            if seen_ids.insert(m.model.id.clone()) {
                let mut by_id = lock_m(&self.by_id);
                if id_budget > 0 || by_id.contains_key(&m.model.id) {
                    by_id.insert(m.model.id.clone(), m.path.clone());
                    id_budget = id_budget.saturating_sub(usize::from(id_budget > 0));
                }
            }
            out.push(m);
        }
        out
    }
}
