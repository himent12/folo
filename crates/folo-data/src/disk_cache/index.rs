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
    /// Which file of this name it is: another number for each file that is written.
    version: u64,
    /// Read, written or [claimed](Index::claim) since the cache was opened.
    used: bool,
    /// Counted already, but its file is not there yet.
    writing: bool,
}

/// How writing an entry ended.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum End {
    Written,
    NoRoom,
    Failed,
}

/// The entries of the folder, as far as this process knows, and the counters.
#[derive(Debug, Default)]
pub(super) struct Index {
    slots: HashMap<u128, Slot>,
    /// The entries that may be evicted, the oldest first. Some may be gone or used by now.
    found: VecDeque<u128>,
    versions: u64,
    bytes: u64,
    /// Bytes of the entries that are not in use.
    idle: u64,
    /// Bytes of the entries whose files are not there yet.
    writing: u64,
    hits: u64,
    pub misses: u64,
    stored: u64,
    evicted: u64,
    write_errors: u64,
    no_room: u64,
}

fn list(dir: &Path) -> Result<std::fs::ReadDir> {
    crate::guard::check(dir).and_then(|()| std::fs::read_dir(dir))
}

impl Index {
    /// Lists `dir`, and removes the temporary files of writers that were stopped, and entries above `max_age`.
    pub fn scan(dir: &Path, now: SystemTime, max_age: Option<Duration>) -> Result<Self> {
        let mut index = Index::default();
        let above = |age: Duration, modified| now.duration_since(modified).is_ok_and(|a| a > age);
        let mut found = Vec::new();
        for file in list(dir)? {
            let file = file?;
            let kind = entry::kind(&file.file_name());
            if kind == Kind::Other {
                continue;
            }
            // Another process may have removed the file since it was listed.
            let Some(meta) = file.metadata().ok().filter(|m| m.is_file()) else { continue };
            let modified = meta.modified().unwrap_or(now);
            if let Kind::Entry(key) = kind {
                let old = max_age.is_some_and(|age| above(age, modified));
                if old && std::fs::remove_file(file.path()).is_ok() {
                    continue;
                }
                index.insert(key, meta.len(), false, false);
                found.push((modified, key));
            } else if above(ABANDONED, modified) {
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
            no_room: self.no_room,
            entries: self.slots.len() as u64,
            bytes: self.bytes,
        }
    }

    /// Whether entry `key` is there, as far as this process knows.
    pub fn contains(&self, key: u128) -> bool {
        self.slots.contains_key(&key)
    }

    /// Bytes of the entries on the drive, without those that are still to be written.
    pub fn on_disk(&self) -> u64 {
        self.bytes - self.writing
    }

    /// The caller is going to read entry `key`, if it is there, so it is not evicted.
    pub fn claim(&mut self, key: u128) {
        if let Some(&slot) = self.slots.get(&key) {
            self.set(key, Some(Slot { used: true, ..slot }));
        }
    }

    fn new_version(&mut self) -> u64 {
        self.versions += 1;
        self.versions
    }

    /// Replaces or removes the slot of `key`, and keeps the sums.
    fn set(&mut self, key: u128, slot: Option<Slot>) {
        let idle = |slot: Slot| if slot.used { 0 } else { slot.len };
        let writing = |slot: Slot| if slot.writing { slot.len } else { 0 };
        if let Some(new) = slot {
            self.bytes += new.len;
            self.idle += idle(new);
            self.writing += writing(new);
        }
        let old = match slot {
            Some(new) => self.slots.insert(key, new),
            None => self.slots.remove(&key),
        };
        if let Some(old) = old {
            self.bytes -= old.len;
            self.idle -= idle(old);
            self.writing -= writing(old);
        }
    }

    /// Counts entry `key` and returns its version.
    fn insert(&mut self, key: u128, len: u64, used: bool, writing: bool) -> u64 {
        let version = self.new_version();
        self.set(key, Some(Slot { len, version, used, writing }));
        version
    }

    /// Entry `key` is about to be read, without the lock. From now on it is in use, so it is not evicted. Returns its
    /// version, for [`Index::hit`] or [`Index::forget`]: by then another thread may have replaced or deleted the file.
    pub fn look(&mut self, key: u128) -> Option<u64> {
        let slot = *self.slots.get(&key)?;
        self.set(key, Some(Slot { used: true, ..slot }));
        Some(slot.version)
    }

    /// Entry `key`, of `len` bytes, was read. `seen` is what [`Index::look`] returned.
    pub fn hit(&mut self, dir: &Path, key: u128, seen: Option<u64>, len: u64) {
        self.hits += 1;
        match self.slots.get(&key).copied() {
            // Another process may have replaced it by one of another length.
            Some(slot) if Some(slot.version) == seen && !slot.writing => {
                self.set(key, Some(Slot { len, ..slot }));
            }
            // Another process wrote it, unless this one has deleted it since.
            None if seen.is_none() => {
                if let Ok(meta) = std::fs::metadata(entry::path(dir, key)) {
                    self.insert(key, meta.len(), true, false);
                }
            }
            _ => {}
        }
    }

    /// Deletes the file of entry `key`. Returns whether it is gone. If not, because another program has it open, then
    /// [`Index::make_room`] tries again later.
    fn delete(&mut self, dir: &Path, key: u128) -> bool {
        let gone = match std::fs::remove_file(entry::path(dir, key)) {
            Ok(()) => true,
            Err(e) => e.kind() == ErrorKind::NotFound,
        };
        if gone {
            self.set(key, None);
        } else if let Some(&slot) = self.slots.get(&key) {
            self.set(key, Some(Slot { used: false, ..slot }));
            if !self.found.contains(&key) {
                self.found.push_back(key);
            }
        }
        gone
    }

    /// Entry `key` could not be used: it is missing, out of date or damaged. `seen` is what [`Index::look`] returned:
    /// an entry that was written since then stays, and so does one that is being written.
    pub fn forget(&mut self, dir: &Path, key: u128, seen: Option<u64>) {
        self.misses += 1;
        if self.slots.get(&key).is_some_and(|slot| Some(slot.version) == seen && !slot.writing) {
            self.delete(dir, key);
        }
    }

    /// What the other entries may take, if `need` bytes fit within `max` once those that are not in use are gone.
    fn rest(&self, need: u64, max: u64) -> Option<u64> {
        max.checked_sub(need).filter(|&rest| self.bytes - self.idle <= rest)
    }

    /// Whether to make entry `key` of `need` bytes: it is not being written already, and would find room within `max`.
    /// Counts it if there is no room.
    pub fn wants(&mut self, key: u128, need: u64, max: Option<u64>) -> bool {
        if self.slots.contains_key(&key) {
            return false;
        }
        let fits = max.is_none_or(|max| self.rest(need, max).is_some());
        self.no_room += u64::from(!fits);
        fits
    }

    /// Makes room for `need` bytes within `max`, by deleting entries that are not in use. If all of them are too few, it
    /// deletes none.
    pub fn make_room(&mut self, dir: &Path, need: u64, max: u64) -> bool {
        let Some(rest) = self.rest(need, max) else { return false };
        // Once each: those that cannot be deleted come back at the end.
        for _ in 0..self.found.len() {
            if self.bytes <= rest {
                break;
            }
            let Some(key) = self.found.pop_front() else { break };
            if self.slots.get(&key).is_some_and(|slot| !slot.used) && self.delete(dir, key) {
                self.evicted += 1;
            }
        }
        self.bytes <= rest
    }

    /// Counts an entry that is about to be written, and returns its version for [`Index::finish`]. `None` if there is no
    /// room, or if another thread has stored the same image.
    pub fn reserve(&mut self, dir: &Path, key: u128, len: u64, max: Option<u64>) -> Option<u64> {
        if self.slots.contains_key(&key) {
            return None;
        }
        if max.is_some_and(|max| !self.make_room(dir, len, max)) {
            self.no_room += 1;
            return None;
        }
        Some(self.insert(key, len, true, true))
    }

    /// The entry of [`Index::reserve`] was written, or was not.
    pub fn finish(&mut self, dir: &Path, key: u128, reserved: u64, end: End) {
        // A thread that looked before the file was there must not delete it.
        let version = self.new_version();
        let Some(&slot) = self.slots.get(&key) else { return };
        self.set(key, Some(Slot { version, writing: false, ..slot }));
        if slot.version != reserved {
            self.delete(dir, key);
        } else if end == End::Written {
            self.stored += 1;
        } else {
            self.write_errors += u64::from(end == End::Failed);
            self.no_room += u64::from(end == End::NoRoom);
            self.set(key, None);
        }
    }

    /// Deletes every file of the cache.
    pub fn clear(&mut self, dir: &Path) -> Result<()> {
        let mut result = Ok(());
        for file in list(dir)? {
            let file = file?;
            if entry::kind(&file.file_name()) != Kind::Other
                && let Err(e) = std::fs::remove_file(file.path())
                && e.kind() != ErrorKind::NotFound
            {
                result = Err(e);
            }
        }
        // What is left: files that could not be deleted, and entries that another thread is writing. These get a new
        // version, by which `finish` knows that they were cleared.
        let left = Index::scan(dir, SystemTime::now(), None)?;
        let version = self.new_version();
        self.slots.retain(|key, slot| {
            if slot.writing {
                slot.version = version;
            }
            slot.used = slot.writing;
            slot.writing || left.slots.contains_key(key)
        });
        self.found = left.found;
        let sum =
            |of: fn(&Slot) -> bool| self.slots.values().filter(|&slot| of(slot)).map(|slot| slot.len).sum();
        (self.bytes, self.idle, self.writing) =
            (sum(|_| true), sum(|slot| !slot.used), sum(|slot| slot.writing));
        result
    }
}

/// Each test plays what two threads do, in an order that threads only take by chance.
#[cfg(test)]
mod tests {
    use super::*;
    use folo_test_support::TestDir;

    /// Entries and bytes as counted, which must be what is in the folder.
    #[track_caller]
    fn counted(index: &Index, dir: &Path) -> (u64, u64) {
        let on_disk = Index::scan(dir, SystemTime::now(), None).unwrap().stats();
        let stats = index.stats();
        assert_eq!((stats.entries, stats.bytes), (on_disk.entries, on_disk.bytes));
        let idle = index.slots.values().filter(|slot| !slot.used).map(|slot| slot.len).sum::<u64>();
        assert_eq!((index.idle, index.writing), (idle, 0));
        (stats.entries, stats.bytes)
    }

    fn file(dir: &Path, key: u128, len: usize) {
        std::fs::write(entry::path(dir, key), vec![0; len]).unwrap();
    }

    /// Stores an entry as one thread does.
    fn store(index: &mut Index, dir: &Path, key: u128, len: usize) {
        let reserved = index.reserve(dir, key, len as u64, None).unwrap();
        file(dir, key, len);
        index.finish(dir, key, reserved, End::Written);
    }

    #[test]
    fn an_entry_that_is_being_read_is_not_evicted() {
        let dir = TestDir::new("disk-cache-index-evict");
        file(&dir, 1, 100);
        file(&dir, 2, 100);
        let mut index = Index::scan(&dir, SystemTime::now(), None).unwrap();
        let seen = index.look(1);
        // 1 is the older one, but 2 has to go.
        let reserved = index.reserve(&dir, 3, 100, Some(200)).unwrap();
        file(&dir, 3, 100);
        index.finish(&dir, 3, reserved, End::Written);
        assert!(index.reserve(&dir, 4, 100, Some(200)).is_none());
        index.hit(&dir, 1, seen, 100);
        assert_eq!((counted(&index, &dir), index.evicted), ((2, 200), 1));
        assert!(entry::path(&dir, 1).exists());
    }

    #[test]
    fn nothing_is_evicted_for_an_entry_that_does_not_fit() {
        let dir = TestDir::new("disk-cache-index-room");
        file(&dir, 1, 40);
        file(&dir, 2, 50);
        let mut index = Index::scan(&dir, SystemTime::now(), None).unwrap();
        index.look(2);
        assert!(index.reserve(&dir, 3, 60, Some(100)).is_none());
        assert_eq!((counted(&index, &dir), index.evicted), ((2, 90), 0));
        let reserved = index.reserve(&dir, 3, 50, Some(100)).unwrap();
        file(&dir, 3, 50);
        index.finish(&dir, 3, reserved, End::Written);
        assert_eq!((counted(&index, &dir), index.evicted), ((2, 100), 1));
    }

    #[test]
    fn a_claimed_entry_stays_and_others_make_way() {
        let dir = TestDir::new("disk-cache-index-claim");
        file(&dir, 1, 100);
        file(&dir, 2, 100);
        let mut index = Index::scan(&dir, SystemTime::now(), None).unwrap();
        index.claim(1);
        index.claim(7);
        assert!(index.wants(3, 100, Some(200)) && !index.wants(3, 101, Some(200)));
        // An entry that is there, or on its way, is no question of room.
        assert!(!index.wants(1, 101, Some(200)));
        store(&mut index, &dir, 3, 100);
        assert!(index.make_room(&dir, 0, 200) && !index.make_room(&dir, 1, 200));
        assert_eq!((counted(&index, &dir), index.evicted, index.no_room), ((2, 200), 1, 1));
        assert!(entry::path(&dir, 1).exists() && !index.contains(7));
    }

    /// A folder in place of the file cannot be deleted either, on any system.
    #[test]
    fn an_entry_that_cannot_be_deleted_is_tried_again() {
        let dir = TestDir::new("disk-cache-index-locked");
        file(&dir, 1, 100);
        file(&dir, 2, 100);
        let mut index = Index::scan(&dir, SystemTime::now(), None).unwrap();
        let locked = entry::path(&dir, 1);
        let lock = || {
            std::fs::remove_file(&locked).unwrap();
            std::fs::create_dir(&locked).unwrap();
        };
        let unlock = || {
            std::fs::remove_dir(&locked).unwrap();
            file(&dir, 1, 100);
        };
        lock();
        assert!(index.reserve(&dir, 3, 150, Some(200)).is_none());
        assert_eq!((index.stats().bytes, index.evicted), (100, 1));
        unlock();
        assert_eq!(counted(&index, &dir), (1, 100));
        // The same for one that was found out of date.
        lock();
        for _ in 0..3 {
            let seen = index.look(1);
            index.forget(&dir, 1, seen);
        }
        assert_eq!((index.stats().bytes, index.found.len()), (100, 1));
        unlock();
        assert!(index.make_room(&dir, 150, 200));
        assert_eq!((counted(&index, &dir), index.evicted), ((0, 0), 2));
    }

    #[test]
    fn a_late_hit_does_not_bring_back_a_deleted_entry() {
        let dir = TestDir::new("disk-cache-index-hit");
        let mut index = Index::default();
        store(&mut index, &dir, 1, 100);
        let seen = index.look(1);
        index.clear(&dir).unwrap();
        index.hit(&dir, 1, seen, 100);
        assert_eq!(counted(&index, &dir), (0, 0));

        // The same for an entry of another process, which counts from the first hit.
        file(&dir, 1, 100);
        let seen = index.look(1);
        index.clear(&dir).unwrap();
        index.hit(&dir, 1, seen, 100);
        assert_eq!(counted(&index, &dir), (0, 0));
        file(&dir, 1, 100);
        let seen = index.look(1);
        index.hit(&dir, 1, seen, 100);
        assert_eq!(counted(&index, &dir), (1, 100));
        file(&dir, 1, 70);
        let seen = index.look(1);
        index.hit(&dir, 1, seen, 70);
        assert_eq!((counted(&index, &dir), index.hits), ((1, 70), 4));

        // Replaced by this process while it was read: the length of the new one counts.
        let seen = index.look(1);
        index.forget(&dir, 1, seen);
        store(&mut index, &dir, 1, 50);
        index.hit(&dir, 1, seen, 70);
        assert_eq!(counted(&index, &dir), (1, 50));
    }

    #[test]
    fn a_late_miss_does_not_delete_a_newer_entry() {
        let dir = TestDir::new("disk-cache-index-miss");
        let mut index = Index::default();
        store(&mut index, &dir, 1, 100);
        // Two threads find the entry out of date, and the first has replaced it by the time the second says so.
        let seen = [index.look(1), index.look(1)];
        index.forget(&dir, 1, seen[0]);
        assert_eq!(counted(&index, &dir), (0, 0));
        store(&mut index, &dir, 1, 60);
        index.forget(&dir, 1, seen[1]);
        assert_eq!(counted(&index, &dir), (1, 60));

        // A thread looks while the entry is being written, and finds no file yet.
        let reserved = index.reserve(&dir, 2, 40, None).unwrap();
        let seen = [index.look(2), index.look(2)];
        index.forget(&dir, 2, seen[0]);
        file(&dir, 2, 40);
        index.finish(&dir, 2, reserved, End::Written);
        index.forget(&dir, 2, seen[1]);
        assert_eq!((counted(&index, &dir), index.misses), ((2, 100), 4));
    }

    #[test]
    fn an_entry_cleared_while_it_is_written_is_not_counted() {
        let dir = TestDir::new("disk-cache-index-clear");
        let mut index = Index::default();
        // Cleared after the rename, before it, and so early that the rename fails.
        for (before, after) in [(true, false), (false, true), (false, false)] {
            let reserved = index.reserve(&dir, 1, 100, None).unwrap();
            if before {
                file(&dir, 1, 100);
            }
            index.clear(&dir).unwrap();
            if after {
                file(&dir, 1, 100);
            }
            index.finish(&dir, 1, reserved, if before || after { End::Written } else { End::Failed });
            assert_eq!(counted(&index, &dir), (0, 0));
        }
        assert_eq!((index.stored, index.write_errors), (0, 0));
        store(&mut index, &dir, 1, 100);
        assert_eq!((counted(&index, &dir), index.stored), ((1, 100), 1));
    }
}
