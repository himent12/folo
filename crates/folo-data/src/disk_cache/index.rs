//! What is in the cache folder, so that the size limit and the statistics need no listing of it.

use super::DiskCacheStats;
use super::entry::{self, Kind};
use std::collections::{HashMap, VecDeque};
use std::io::{ErrorKind, Result};
use std::path::Path;
use std::time::{Duration, SystemTime};

/// A temporary file this old was left by a writer that was stopped: writing an entry takes well under a second.
const ABANDONED: Duration = Duration::from_secs(3600);

#[derive(Clone, Copy, Debug)]
struct Slot {
    len: u64,
    /// Read or written since the cache was opened.
    used: bool,
    /// Counted already, but its file is not there yet.
    writing: bool,
}

/// The entries of the folder, as far as this process knows, and the counters.
#[derive(Debug, Default)]
pub(super) struct Index {
    slots: HashMap<u128, Slot>,
    /// Entries found when the cache was opened, the oldest first. Some may be gone or used by now.
    found: VecDeque<u128>,
    bytes: u64,
    hits: u64,
    pub misses: u64,
    stored: u64,
    evicted: u64,
    write_errors: u64,
}

impl Index {
    /// Lists `dir`, and removes the temporary files of writers that were stopped.
    pub fn scan(dir: &Path, now: SystemTime) -> Result<Self> {
        let mut index = Index::default();
        let mut found = Vec::new();
        for file in std::fs::read_dir(dir)? {
            let file = file?;
            let kind = entry::kind(&file.file_name());
            if kind == Kind::Other {
                continue;
            }
            // Another process may have removed the file since it was listed.
            let Some(meta) = file.metadata().ok().filter(|m| m.is_file()) else { continue };
            let modified = meta.modified().unwrap_or(now);
            if let Kind::Entry(key) = kind {
                index.slots.insert(key, Slot { len: meta.len(), used: false, writing: false });
                index.bytes += meta.len();
                found.push((modified, key));
            } else if now.duration_since(modified).is_ok_and(|age| age > ABANDONED) {
                let _ = std::fs::remove_file(file.path());
            }
        }
        found.sort_unstable();
        index.found = found.into_iter().map(|(_, key)| key).collect();
        Ok(index)
    }

    pub fn stats(&self) -> DiskCacheStats {
        DiskCacheStats {
            hits: self.hits,
            misses: self.misses,
            stored: self.stored,
            evicted: self.evicted,
            write_errors: self.write_errors,
            entries: self.slots.len() as u64,
            bytes: self.bytes,
        }
    }

    /// Entry `key`, of `len` bytes, was read. Another process may have written it.
    pub fn hit(&mut self, key: u128, len: u64) {
        self.hits += 1;
        self.insert(key, Slot { len, used: true, writing: false });
    }

    fn insert(&mut self, key: u128, slot: Slot) {
        self.bytes += slot.len;
        self.bytes -= self.slots.insert(key, slot).map_or(0, |old| old.len);
    }

    fn remove(&mut self, key: u128) {
        self.bytes -= self.slots.remove(&key).map_or(0, |slot| slot.len);
    }

    /// Deletes the file of entry `key`. Returns whether it is gone.
    fn delete(&mut self, dir: &Path, key: u128) -> bool {
        let gone = match std::fs::remove_file(entry::path(dir, key)) {
            Ok(()) => true,
            Err(e) => e.kind() == ErrorKind::NotFound,
        };
        if gone {
            self.remove(key);
        }
        gone
    }

    /// Entry `key` could not be used: it is missing, out of date or damaged. One that is being written right now stays.
    pub fn forget(&mut self, dir: &Path, key: u128) {
        if self.slots.get(&key).is_some_and(|slot| !slot.writing) {
            self.delete(dir, key);
        }
    }

    /// Makes room for `need` bytes within `max`, by deleting entries that were not used since the cache was opened.
    pub fn make_room(&mut self, dir: &Path, need: u64, max: u64) -> bool {
        let Some(rest) = max.checked_sub(need) else { return false };
        while self.bytes > rest {
            let Some(key) = self.found.pop_front() else { return false };
            if self.slots.get(&key).is_some_and(|slot| !slot.used) && self.delete(dir, key) {
                self.evicted += 1;
            }
        }
        true
    }

    /// Counts an entry that is about to be written ([`Index::finish`] ends it). `false` if there is no room, or if
    /// another thread has stored the same image.
    pub fn reserve(&mut self, dir: &Path, key: u128, len: u64, max: Option<u64>) -> bool {
        if self.slots.contains_key(&key) || max.is_some_and(|max| !self.make_room(dir, len, max)) {
            return false;
        }
        self.insert(key, Slot { len, used: true, writing: true });
        true
    }

    /// The entry of [`Index::reserve`] was written, or could not be.
    pub fn finish(&mut self, key: u128, written: bool) {
        if !written {
            self.write_errors += 1;
            self.remove(key);
        } else if let Some(slot) = self.slots.get_mut(&key) {
            self.stored += 1;
            slot.writing = false;
        }
    }

    /// Deletes every file of the cache.
    pub fn clear(&mut self, dir: &Path) -> Result<()> {
        let mut result = Ok(());
        for file in std::fs::read_dir(dir)? {
            let file = file?;
            if entry::kind(&file.file_name()) != Kind::Other
                && let Err(e) = std::fs::remove_file(file.path())
                && e.kind() != ErrorKind::NotFound
            {
                result = Err(e);
            }
        }
        // What is left: files that could not be deleted, and entries that another thread is writing.
        let left = Index::scan(dir, SystemTime::now())?;
        self.slots.retain(|key, slot| slot.writing || left.slots.contains_key(key));
        self.bytes = self.slots.values().map(|slot| slot.len).sum();
        result
    }
}
