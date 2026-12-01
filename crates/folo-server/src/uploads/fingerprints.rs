//! Remembered upload fingerprints (`<data dir>/uploads.json`), cached in memory and written atomically.

use std::path::PathBuf;
use std::sync::Mutex;

use folo_api::UploadKind;
use serde::{Deserialize, Serialize};

use crate::index::write_atomic;

use super::lock_m;

/// One finished upload remembered in `uploads.json`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Known {
    pub(super) kind: UploadKind,
    pub(super) fingerprint: String,
    pub id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
}

pub(super) struct Fingerprints {
    path: PathBuf,
    cache: Mutex<Option<Vec<Known>>>,
    #[cfg(test)]
    pub(super) disk_reads: std::sync::atomic::AtomicUsize,
}

impl Fingerprints {
    pub(super) fn new(path: PathBuf) -> Fingerprints {
        Fingerprints {
            path,
            cache: Mutex::default(),
            #[cfg(test)]
            disk_reads: std::sync::atomic::AtomicUsize::new(0),
        }
    }

    pub(super) fn cleanup_stale_temps(&self) {
        let (Some(parent), Some(name)) = (self.path.parent(), self.path.file_name().and_then(|n| n.to_str()))
        else {
            return;
        };
        let prefix = format!(".{name}.");
        let Ok(entries) = std::fs::read_dir(parent) else { return };
        for entry in entries.flatten() {
            if entry.file_name().to_str().is_some_and(|s| is_atomic_temp_name(s, &prefix))
                && let Err(e) = std::fs::remove_file(entry.path())
                && e.kind() != std::io::ErrorKind::NotFound
            {
                tracing::warn!("removing stale upload temp file {}: {e}", entry.path().display());
            }
        }
    }

    fn read_disk(&self) -> Option<Vec<Known>> {
        #[cfg(test)]
        self.disk_reads.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let bytes = match std::fs::read(&self.path) {
            Ok(b) => b,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Some(Vec::new()),
            Err(e) => {
                tracing::warn!("reading {}: {e}", self.path.display());
                return None;
            }
        };
        Some(serde_json::from_slice(&bytes).unwrap_or_else(|e| {
            tracing::warn!(
                "{} is malformed ({e}); it is replaced on the next finished upload",
                self.path.display()
            );
            Vec::new()
        }))
    }

    fn load<'a>(&self, cache: &'a mut Option<Vec<Known>>) -> Option<&'a mut Vec<Known>> {
        if cache.is_none() {
            *cache = self.read_disk();
        }
        cache.as_mut()
    }

    pub(super) fn find(&self, kind: UploadKind, fingerprint: &str) -> Option<Known> {
        let mut cache = lock_m(&self.cache);
        self.load(&mut cache)?.iter().find(|k| k.kind == kind && k.fingerprint == fingerprint).cloned()
    }

    pub(super) fn write(&self, k: Known) {
        let mut cache = lock_m(&self.cache);
        let Some(list) = self.load(&mut cache) else { return };
        let mut next = list.clone();
        next.retain(|x| x.kind != k.kind || x.fingerprint != k.fingerprint);
        next.push(k);
        let bytes = serde_json::to_vec_pretty(&next).expect("fingerprints serialize");
        match write_atomic(&self.path, &bytes) {
            Ok(()) => *list = next,
            Err(e) => tracing::warn!("writing {}: {e}", self.path.display()),
        }
    }
}

fn is_atomic_temp_name(name: &str, prefix: &str) -> bool {
    name.strip_prefix(prefix)
        .and_then(|s| s.strip_suffix(".tmp"))
        .and_then(|mid| mid.split_once('.'))
        .is_some_and(|(pid, seq)| {
            !pid.is_empty()
                && !seq.is_empty()
                && pid.bytes().all(|b| b.is_ascii_digit())
                && seq.bytes().all(|b| b.is_ascii_digit())
        })
}
