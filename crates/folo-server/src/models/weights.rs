//! Cached derived weights (`cache/weights/` for `f16` and `onnx`) with per-`(model, variant)` locking.

use std::collections::HashMap;
use std::hash::Hash;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, RwLock, Weak};

use folo_vision::train::{Reads, check_weights};

use crate::engine::{self, FileKey, engine_error};
use crate::error::{Error, Result};
use crate::store::{WeightsFormat, weights_io};
use crate::util::fnv1a;

use super::export::{export_folo_f16, onnx_export};
use super::{ModelRef, Models, file_mtime_nanos, lock_m};

/// A new number leaves the files behind that an older server made. Before v3, it did not compare the checksum.
const DERIVED_CACHE_VERSION: &str = "v3";

#[derive(Default)]
pub(super) struct DerivedLocks {
    pub(super) models: HashMap<String, Weak<RwLock<()>>>,
    pub(super) variants: HashMap<(String, String), Weak<Mutex<()>>>,
}

fn weak_get_or_insert<K: Eq + Hash, V: Default>(map: &mut HashMap<K, Weak<V>>, key: K) -> Arc<V> {
    if let Some(lock) = map.get(&key).and_then(Weak::upgrade) {
        return lock;
    }
    map.retain(|_, w| w.strong_count() > 0);
    let lock = Arc::new(V::default());
    map.insert(key, Arc::downgrade(&lock));
    lock
}

impl DerivedLocks {
    pub(super) fn model(&mut self, id: &str) -> Arc<RwLock<()>> {
        weak_get_or_insert(&mut self.models, id.to_string())
    }

    pub(super) fn pair(&mut self, id: &str, variant: &str) -> (Arc<RwLock<()>>, Arc<Mutex<()>>) {
        let model = self.model(id);
        let var = weak_get_or_insert(&mut self.variants, (id.to_string(), variant.to_string()));
        (model, var)
    }
}

fn cache_variant(format: WeightsFormat) -> String {
    match format {
        WeightsFormat::Onnx(s) => {
            let on: Vec<&str> = [("decode", s.decode), ("dynamic", s.dynamic), ("half", s.half)]
                .into_iter()
                .filter_map(|(n, on)| on.then_some(n))
                .collect();
            if on.is_empty() { "onnx".into() } else { format!("{}.onnx", on.join("-")) }
        }
        _ => "f16.folo".into(),
    }
}

impl Models {
    pub(super) fn weights_cache(&self) -> PathBuf {
        self.data_dir.join("cache").join("weights")
    }

    /// Returns an open handle to cached derived weights (`f16` or `onnx`) for `m`, exporting on cache miss.
    pub fn derived_weights(&self, m: &ModelRef, format: WeightsFormat) -> Result<(PathBuf, std::fs::File)> {
        let (id, variant, dir) = (m.model.id.as_str(), cache_variant(format), self.weights_cache());
        for attempt in 0..3 {
            let fk = FileKey::of(&m.path).map_err(|e| weights_io(e, &m.path, id))?;
            let key = fnv1a(
                format!("{DERIVED_CACHE_VERSION}|{}|{}|{}", fk.path.display(), fk.len, file_mtime_nanos(&fk))
                    .as_bytes(),
            );
            let version = format!("{id}.{key:016x}.");
            let out = dir.join(format!("{version}{variant}"));
            let open = || match std::fs::File::open(&out) {
                Ok(f) => Ok(Some(f)),
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
                Err(e) => Err(Error::internal(format!("{}: {e}", out.display()))),
            };
            if let Some(f) = open()? {
                return Ok((out, f));
            }
            let (model_lock, variant_lock) = lock_m(&self.derived).pair(id, &variant);
            let _model_guard = model_lock.read().unwrap_or_else(|p| p.into_inner());
            let _variant_guard = lock_m(&variant_lock);
            if let Some(f) = open()? {
                return Ok((out, f));
            }
            if !m.path.is_file() {
                return Err(Error::not_found("model", id));
            }
            if attempt < 2 && FileKey::of(&m.path).ok().as_ref() != Some(&fk) {
                continue;
            }
            let file = engine::read_model_file(&m.path)
                .map_err(|e| if m.path.exists() { e } else { Error::not_found("model", id) })?;
            check_weights(&m.path, file.as_folo_file(), Reads::Averaged).map_err(engine_error)?;
            std::fs::create_dir_all(&dir)
                .map_err(|e| Error::internal(format!("creating {}: {e}", dir.display())))?;
            match format {
                WeightsFormat::Onnx(switches) => {
                    onnx_export(&file, switches)?.write_to(&out).map_err(engine_error)?
                }
                _ => export_folo_f16(&file, &out)?,
            }
            let Some(f) = open()? else {
                if attempt < 2 {
                    continue;
                }
                return Err(Error::internal(format!("{} vanished", out.display())));
            };
            drop(_variant_guard);
            drop(_model_guard);
            if self.has_stale_weights(id, &version) {
                let _write_guard = model_lock.write().unwrap_or_else(|p| p.into_inner());
                if FileKey::of(&m.path).ok().as_ref() == Some(&fk) {
                    self.remove_weights(id, Some(&version));
                }
            }
            return Ok((out, f));
        }
        unreachable!()
    }

    /// Removes all cached derived weights for model `id`, waiting for any in-flight export of `id`.
    pub fn forget_weights(&self, id: &str) {
        let model_lock = lock_m(&self.derived).model(id);
        let _guard = model_lock.write().unwrap_or_else(|p| p.into_inner());
        self.remove_weights(id, None);
    }

    fn stale_weight_paths(&self, id: &str, keep: Option<&str>) -> Vec<PathBuf> {
        let prefix = format!("{id}.");
        let Ok(entries) = std::fs::read_dir(self.weights_cache()) else { return Vec::new() };
        entries
            .flatten()
            .filter(|e| {
                let name = e.file_name();
                let s = name.to_string_lossy();
                s.starts_with(&prefix) && !keep.is_some_and(|k| s.starts_with(k))
            })
            .map(|e| e.path())
            .collect()
    }

    pub(super) fn has_stale_weights(&self, id: &str, keep_version: &str) -> bool {
        !self.stale_weight_paths(id, Some(keep_version)).is_empty()
    }

    pub(super) fn remove_weights(&self, id: &str, keep: Option<&str>) {
        for path in self.stale_weight_paths(id, keep) {
            let _ = std::fs::remove_file(path);
        }
    }
}
