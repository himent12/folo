//! Small helpers: single-flight, hashing, seeded RNG, RFC 3339 formatting, and folder helpers.

use std::collections::HashMap;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, RwLock, RwLockReadGuard, RwLockWriteGuard};
use std::time::{SystemTime, UNIX_EPOCH};

/// Defines concise delegating or compact-bodied functions and methods while preserving `self` hygiene.
macro_rules! delegate_methods {
    () => {};
    (@gen [$($head:tt)*] [$($g:tt)*] > ($($args:tt)*) $(-> $ret:ty)? => $body:expr; $($rest:tt)*) => {
        $($head)* < $($g)* > ($($args)*) $(-> $ret)? { $body }
        $crate::util::delegate_methods!($($rest)*);
    };
    (@gen [$($head:tt)*] [$($g:tt)*] > ($($args:tt)*) $(-> $ret:ty)? { $($body:tt)* } $($rest:tt)*) => {
        $($head)* < $($g)* > ($($args)*) $(-> $ret)? { $($body)* }
        $crate::util::delegate_methods!($($rest)*);
    };
    (@gen [$($head:tt)*] [$($g:tt)*] >> ($($args:tt)*) $(-> $ret:ty)? => $body:expr; $($rest:tt)*) => {
        $($head)* < $($g)* > > ($($args)*) $(-> $ret)? { $body }
        $crate::util::delegate_methods!($($rest)*);
    };
    (@gen [$($head:tt)*] [$($g:tt)*] >> ($($args:tt)*) $(-> $ret:ty)? { $($body:tt)* } $($rest:tt)*) => {
        $($head)* < $($g)* > > ($($args)*) $(-> $ret)? { $($body)* }
        $crate::util::delegate_methods!($($rest)*);
    };
    (@gen [$($head:tt)*] [$($g:tt)*] $t:tt $($rest:tt)*) => {
        $crate::util::delegate_methods!(@gen [$($head)*] [$($g)* $t] $($rest)*);
    };
    ($(#[$m:meta])* $vis:vis const fn $name:ident < $($rest:tt)*) => { $crate::util::delegate_methods!(@gen [$(#[$m])* $vis const fn $name] [] $($rest)*); };
    ($(#[$m:meta])* $vis:vis async fn $name:ident < $($rest:tt)*) => { $crate::util::delegate_methods!(@gen [$(#[$m])* $vis async fn $name] [] $($rest)*); };
    ($(#[$m:meta])* $vis:vis fn $name:ident < $($rest:tt)*) => { $crate::util::delegate_methods!(@gen [$(#[$m])* $vis fn $name] [] $($rest)*); };
    ($(#[$m:meta])* $vis:vis const fn $name:ident($($args:tt)*) $(-> $ret:ty)? { $($body:tt)* } $($rest:tt)*) => {
        $(#[$m])* $vis const fn $name($($args)*) $(-> $ret)? { $($body)* }
        $crate::util::delegate_methods!($($rest)*);
    };
    ($(#[$m:meta])* $vis:vis fn $name:ident($($args:tt)*) $(-> $ret:ty)? => $body:expr; $($rest:tt)*) => {
        $(#[$m])* $vis fn $name($($args)*) $(-> $ret)? { $body }
        $crate::util::delegate_methods!($($rest)*);
    };
    ($(#[$m:meta])* $vis:vis fn $name:ident($($args:tt)*) $(-> $ret:ty)? { $($body:tt)* } $($rest:tt)*) => {
        $(#[$m])* $vis fn $name($($args)*) $(-> $ret)? { $($body)* }
        $crate::util::delegate_methods!($($rest)*);
    };
    ($(#[$m:meta])* $vis:vis async fn $name:ident($($args:tt)*) $(-> $ret:ty)? => $body:expr; $($rest:tt)*) => {
        $(#[$m])* $vis async fn $name($($args)*) $(-> $ret)? { $body }
        $crate::util::delegate_methods!($($rest)*);
    };
    ($(#[$m:meta])* $vis:vis async fn $name:ident($($args:tt)*) $(-> $ret:ty)? { $($body:tt)* } $($rest:tt)*) => {
        $(#[$m])* $vis async fn $name($($args)*) $(-> $ret)? { $($body)* }
        $crate::util::delegate_methods!($($rest)*);
    };
}
pub(crate) use delegate_methods;

delegate_methods! {
    /// Returns `Ok(())` when `ok` is true, else calls `err`.
    pub(crate) fn ensure<E>(ok: bool, err: impl FnOnce() -> E) -> std::result::Result<(), E> { if ok { Ok(()) } else { Err(err()) } }
    /// Acquires a mutex, recovering from poison.
    pub(crate) fn lock_m<T>(m: &Mutex<T>) -> MutexGuard<'_, T> { m.lock().unwrap_or_else(std::sync::PoisonError::into_inner) }
    /// Acquires a read lock, recovering from poison.
    pub(crate) fn read_rw<T>(rw: &RwLock<T>) -> RwLockReadGuard<'_, T> { rw.read().unwrap_or_else(std::sync::PoisonError::into_inner) }
    /// Acquires a write lock, recovering from poison.
    pub(crate) fn write_rw<T>(rw: &RwLock<T>) -> RwLockWriteGuard<'_, T> { rw.write().unwrap_or_else(std::sync::PoisonError::into_inner) }
}

/// Single-flight coordination shared by concurrent callers for the same key.
pub(crate) struct Flight<T> {
    state: Mutex<FlightState<T>>,
    ready: Condvar,
    #[cfg(test)]
    waiters: std::sync::atomic::AtomicUsize,
}

enum FlightState<T> {
    Running,
    Done(T),
    Aborted,
}

impl<T: Clone> Flight<T> {
    pub(crate) fn new() -> Arc<Self> {
        Arc::new(Self {
            state: Mutex::new(FlightState::Running),
            ready: Condvar::new(),
            #[cfg(test)]
            waiters: std::sync::atomic::AtomicUsize::new(0),
        })
    }

    #[cfg(test)]
    pub(crate) fn waiters(&self) -> usize {
        self.waiters.load(std::sync::atomic::Ordering::SeqCst)
    }

    pub(crate) fn wait(&self) -> Option<T> {
        let mut st = lock_m(&self.state);
        #[cfg(test)]
        let mut counted = false;
        loop {
            match &*st {
                FlightState::Running => {
                    #[cfg(test)]
                    if !counted {
                        self.waiters.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                        counted = true;
                    }
                    st = self.ready.wait(st).unwrap_or_else(std::sync::PoisonError::into_inner);
                }
                FlightState::Done(v) => return Some(v.clone()),
                FlightState::Aborted => return None,
            }
        }
    }

    pub(crate) fn finish(&self, value: T) {
        *lock_m(&self.state) = FlightState::Done(value);
        self.ready.notify_all();
    }

    pub(crate) fn abort(&self) {
        let mut st = lock_m(&self.state);
        if matches!(*st, FlightState::Running) {
            *st = FlightState::Aborted;
            self.ready.notify_all();
        }
    }
}

/// Coordinates concurrent callers computing `key` under `state`: returns a cached hit immediately,
/// waits on an in-flight leader, or runs `compute` outside the lock with a panic-safe abort guard.
pub(crate) fn single_flight<S, K, V>(
    state: &Mutex<S>,
    key: K,
    mut lookup: impl FnMut(&mut S, &K) -> Option<V>,
    mut flights: impl FnMut(&mut S) -> &mut HashMap<K, Arc<Flight<V>>>,
    mut compute: impl FnMut() -> V,
    mut commit: impl FnMut(&mut S, &K, &V, bool),
) -> V
where
    K: Eq + std::hash::Hash + Clone,
    V: Clone,
{
    struct Abort<
        'a,
        S,
        K: Eq + std::hash::Hash,
        V: Clone,
        F: FnMut(&mut S) -> &mut HashMap<K, Arc<Flight<V>>>,
    > {
        state: &'a Mutex<S>,
        key: K,
        flight: Arc<Flight<V>>,
        flights: F,
        done: bool,
    }
    impl<S, K: Eq + std::hash::Hash, V: Clone, F: FnMut(&mut S) -> &mut HashMap<K, Arc<Flight<V>>>> Drop
        for Abort<'_, S, K, V, F>
    {
        fn drop(&mut self) {
            if !self.done {
                let mut st = lock_m(self.state);
                let map = (self.flights)(&mut st);
                if map.get(&self.key).is_some_and(|c| Arc::ptr_eq(c, &self.flight)) {
                    map.remove(&self.key);
                }
                drop(st);
                self.flight.abort();
            }
        }
    }
    loop {
        let mine = {
            let mut st = lock_m(state);
            if let Some(val) = lookup(&mut st, &key) {
                return val;
            }
            let map = flights(&mut st);
            if let Some(existing) = map.get(&key).cloned() {
                drop(st);
                if let Some(res) = existing.wait() {
                    return res;
                }
                continue;
            }
            let created = Flight::new();
            map.insert(key.clone(), created.clone());
            created
        };
        let mut guard =
            Abort { state, key: key.clone(), flight: mine.clone(), flights: &mut flights, done: false };
        let outcome = compute();
        {
            let mut st = lock_m(guard.state);
            let map = (guard.flights)(&mut st);
            let still_active = map.get(&guard.key).is_some_and(|c| Arc::ptr_eq(c, &mine));
            if still_active {
                map.remove(&guard.key);
            }
            commit(&mut st, &guard.key, &outcome, still_active);
        }
        mine.finish(outcome.clone());
        guard.done = true;
        return outcome;
    }
}

/// Atomic rename retry policy shared by store metadata files.
pub(crate) const STORE_RETRY: folo_nn::io::RenameRetry = folo_nn::io::RenameRetry::BRIEF;

/// Atomically writes `bytes` to `path` via a sibling temporary file (`private` sets `0o600` + `sync_all`).
pub(crate) fn write_atomic_file(path: &Path, bytes: &[u8], private: bool) -> std::io::Result<()> {
    static N: AtomicU64 = AtomicU64::new(0);
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let tmp = path.with_file_name(format!(
        ".{name}.{}.{}.tmp",
        std::process::id(),
        N.fetch_add(1, Ordering::Relaxed)
    ));
    let written = if private {
        let mut opts = std::fs::OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        std::os::unix::fs::OpenOptionsExt::mode(&mut opts, 0o600);
        opts.open(&tmp).and_then(|mut f| f.write_all(bytes).and_then(|()| f.sync_all()))
    } else {
        std::fs::write(&tmp, bytes)
    };
    written.and_then(|()| folo_nn::io::rename_over_with(&tmp, path, STORE_RETRY).map(drop)).inspect_err(
        |_| {
            let _ = std::fs::remove_file(&tmp);
        },
    )
}

/// Walks regular files under `root` and returns `(file_count, total_bytes, fnv1a_content_hash)`.
pub(crate) fn dir_content_digest(root: &Path) -> Option<(usize, u64, u64)> {
    let mut entries: Vec<(String, u64, u128)> = Vec::new();
    for entry in walkdir::WalkDir::new(root).into_iter().flatten() {
        if !entry.file_type().is_file() {
            continue;
        }
        let rel = entry.path().strip_prefix(root).ok()?.to_string_lossy().replace('\\', "/");
        let md = entry.metadata().ok()?;
        let mtime = mtime_nanos(&md);
        entries.push((rel, md.len(), mtime));
    }
    if entries.is_empty() {
        return None;
    }
    entries.sort_by(|a, b| a.0.cmp(&b.0));
    let (mut total, mut hash) = (0u64, 0xcbf2_9ce4_8422_2325u64);
    for (rel, len, mtime) in &entries {
        total = total.saturating_add(*len);
        hash ^= fnv1a(rel.as_bytes());
        hash = hash.wrapping_mul(0x0100_0000_01b3) ^ *len;
        hash = hash.wrapping_mul(0x0100_0000_01b3) ^ (*mtime as u64);
    }
    Some((entries.len(), total, hash))
}

fn remove_if_exists(path: &Path, res: std::io::Result<()>) -> crate::error::Result<()> {
    match res {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(crate::error::Error::io(format!("removing {}: {e}", path.display()))),
    }
}

delegate_methods! {
    /// Removes `path` (file), ignoring `NotFound`.
    pub(crate) fn remove_file_if_exists(path: &Path) -> crate::error::Result<()> => remove_if_exists(path, std::fs::remove_file(path));
    /// Removes `dir` recursively, ignoring `NotFound`.
    pub(crate) fn remove_dir_if_exists(dir: &Path) -> crate::error::Result<()> => remove_if_exists(dir, std::fs::remove_dir_all(dir));
}

/// Formats up to `max` items separated by `", "`, appending `" (+N more)"` if truncated.
pub(crate) fn fmt_sample_list(items: &[String], max: usize) -> String {
    let head = items.iter().take(max).map(String::as_str).collect::<Vec<_>>().join(", ");
    if items.len() > max { format!("{head} (+{} more)", items.len() - max) } else { head }
}

#[cfg(test)]
pub(crate) struct Rendezvous {
    arrived: Mutex<(usize, bool)>,
    cv: Condvar,
}

#[cfg(test)]
impl Rendezvous {
    pub(crate) fn new() -> Self {
        Self { arrived: Mutex::new((0, false)), cv: Condvar::new() }
    }

    pub(crate) fn arrive(&self, timeout: std::time::Duration) -> bool {
        let deadline = std::time::Instant::now() + timeout;
        let mut st = self.arrived.lock().unwrap_or_else(|p| p.into_inner());
        st.0 += 1;
        if st.0 >= 2 {
            st.1 = true;
            self.cv.notify_all();
            return true;
        }
        while !st.1 {
            let Some(left) = deadline.checked_duration_since(std::time::Instant::now()) else {
                st.1 = true;
                self.cv.notify_all();
                return false;
            };
            let (guard, res) = self.cv.wait_timeout(st, left).unwrap_or_else(|p| p.into_inner());
            st = guard;
            if res.timed_out() && st.0 < 2 {
                st.1 = true;
                self.cv.notify_all();
                return false;
            }
        }
        st.0 >= 2
    }
}

/// Wait up to the test deadline for the given condition.
#[cfg(test)]
pub(crate) fn wait_until(cond: impl Fn() -> bool) -> bool {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    while std::time::Instant::now() < deadline {
        if cond() {
            return true;
        }
        std::thread::yield_now();
    }
    false
}

/// Runs a leader and a waiter concurrently against a single-flight cache, asserting the waiter
/// parks before releasing the leader. When `panic_leader` is true, the leader unwinds cleanly.
#[cfg(test)]
pub(crate) fn run_single_flight_pair<V: Send>(
    leader: impl FnOnce(&std::sync::Barrier, &std::sync::Barrier) -> V + Send,
    waiter: impl FnOnce() -> V + Send,
    is_parked: impl Fn() -> bool,
    panic_leader: bool,
) -> (Option<V>, V) {
    let (entered, release) = (std::sync::Barrier::new(2), std::sync::Barrier::new(2));
    std::thread::scope(|s| {
        let h1 = s.spawn(|| {
            if panic_leader {
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| leader(&entered, &release))).ok()
            } else {
                Some(leader(&entered, &release))
            }
        });
        entered.wait();
        let h2 = s.spawn(waiter);
        let parked = wait_until(&is_parked);
        release.wait();
        let out = (h1.join().unwrap(), h2.join().unwrap());
        assert!(parked, "waiter did not park in Flight::wait");
        out
    })
}

/// Runs two distinct keys concurrently and asserts they overlap via [`Rendezvous`].
#[cfg(test)]
pub(crate) fn run_single_flight_parallel<T: Send + Sync>(keys: [T; 2], f: impl Fn(&T, &Rendezvous) + Sync) {
    let both = Rendezvous::new();
    std::thread::scope(|s| {
        let hs: Vec<_> = keys.iter().map(|k| s.spawn(|| f(k, &both))).collect();
        hs.into_iter().for_each(|h| h.join().unwrap());
    });
}

/// Captures formatted `tracing` output inside `f` and passes a closure reading the captured text.
#[cfg(test)]
pub(crate) fn with_captured_logs(f: impl FnOnce(&dyn Fn() -> String)) {
    #[derive(Clone, Default)]
    struct Captured(Arc<Mutex<Vec<u8>>>);
    impl std::io::Write for Captured {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            lock_m(&self.0).extend_from_slice(buf);
            Ok(buf.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    let log = Captured::default();
    let sink = log.clone();
    let sub = tracing_subscriber::fmt().with_ansi(false).with_writer(move || sink.clone()).finish();
    let read = || String::from_utf8_lossy(&lock_m(&log.0)).into_owned();
    tracing::subscriber::with_default(sub, || f(&read));
}

/// Verifies OpenAI strict JSON schema compliance (`additionalProperties: false`, all properties required).
#[cfg(test)]
pub(crate) fn assert_openai_strict_schema(v: &serde_json::Value) {
    if v["type"] == "object" {
        assert_eq!(v["additionalProperties"], false, "{v}");
        let props: Vec<&String> =
            v["properties"].as_object().expect("object must have properties").keys().collect();
        let req: Vec<&str> = v["required"]
            .as_array()
            .expect("object must have required")
            .iter()
            .map(|r| r.as_str().unwrap())
            .collect();
        assert_eq!(props, req, "{v}");
        v["properties"].as_object().unwrap().values().for_each(assert_openai_strict_schema);
    } else if v["type"] == "array" {
        assert_openai_strict_schema(&v["items"]);
    }
    for key in ["anyOf", "oneOf", "allOf"] {
        if let Some(arr) = v.get(key).and_then(serde_json::Value::as_array) {
            arr.iter().for_each(assert_openai_strict_schema);
        }
    }
}

delegate_methods! {
    /// Reads and deserializes a JSON file, returning `None` if missing or unreadable.
    pub(crate) fn read_json<T: serde::de::DeserializeOwned>(path: &Path) -> Option<T> { std::fs::read(path).ok().and_then(|b| serde_json::from_slice(&b).ok()) }
    /// Missing catalogs start empty. Keep malformed JSON visible in the startup log.
    pub(crate) fn read_catalog<T: serde::de::DeserializeOwned + Default>(path: &Path) -> T { std::fs::read(path).ok().and_then(|b| serde_json::from_slice(&b).map_err(|e| tracing::warn!("ignoring unreadable {}: {e}", path.display())).ok()).unwrap_or_default() }
    /// Sorts items newest first by `(created, id)` descending.
    pub(crate) fn sort_newest<T>(items: &mut [T], key: impl Fn(&T) -> (&str, &str)) { items.sort_by(|a, b| { let ((ac, ai), (bc, bi)) = (key(a), key(b)); bc.cmp(ac).then_with(|| bi.cmp(ai)) }); }
    /// Removes `path` (file), ignoring `NotFound` and warning on other IO errors.
    pub(crate) fn remove_file_warn(path: &Path, what: &str) { if let Err(e) = std::fs::remove_file(path) && e.kind() != std::io::ErrorKind::NotFound { tracing::warn!("removing {what} {}: {e}", path.display()); } }
    /// Best-effort pretty JSON write, logging a warning on failure.
    pub(crate) fn write_pretty_warn(path: &Path, value: &impl serde::Serialize) { if let Err(e) = write_pretty(path, value) { tracing::warn!("{e}"); } }
    /// File modification timestamp in Unix nanoseconds (0 when unavailable).
    pub(crate) fn mtime_nanos(meta: &std::fs::Metadata) -> u128 { meta.modified().ok().and_then(|t| t.duration_since(UNIX_EPOCH).ok()).map_or(0, |d| d.as_nanos()) }
    /// File modification timestamp in Unix seconds (0.0 when unavailable).
    pub(crate) fn mtime_secs(meta: &std::fs::Metadata) -> f64 { meta.modified().ok().and_then(|t| t.duration_since(UNIX_EPOCH).ok()).map_or(0.0, |d| d.as_secs_f64()) }
    /// Trims an optional string and filters out blanks.
    pub(crate) fn trimmed(s: Option<&str>) -> Option<&str> => s.map(str::trim).filter(|s| !s.is_empty());
    /// `(byte_len, mtime_nanos)` stamp for file cache validation.
    pub(crate) fn file_stamp(meta: &std::fs::Metadata) -> (u64, u128) => (meta.len(), mtime_nanos(meta));
    /// FNV-1a 64-bit hash of `bytes`.
    pub fn fnv1a(bytes: &[u8]) -> u64 => bytes.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &b| (h ^ b as u64).wrapping_mul(0x0000_0100_0000_01b3));
    /// Deterministic noise in `[-1, 1)` for a tuple of keys.
    pub fn noise(keys: &[u64]) -> f32 => ((keys.iter().fold(0x5eed_u64, |h, &k| mix64(h ^ k)) >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0;
    /// Seconds since the Unix epoch now.
    pub fn unix_now() -> f64 => SystemTime::now().duration_since(UNIX_EPOCH).map_or(0.0, |d| d.as_secs_f64());
    /// Formats Unix milliseconds as RFC 3339 UTC with millisecond precision.
    pub fn rfc3339_millis(unix_ms: i64) -> String => format!("{}.{:03}Z", &rfc3339(unix_ms.div_euclid(1000) as f64)[..19], unix_ms.rem_euclid(1000));
    /// Short lowercase hex id with prefix (e.g. `ds_8f2c`).
    pub fn short_id(prefix: &str, h: u64) -> String => format!("{prefix}_{:04x}", (mix64(h) >> 48) as u16);
    fn copy_order(dir: &Path, id: &str) -> (bool, PathBuf) => (dir.file_name() != Some(std::ffi::OsStr::new(id)), dir.to_path_buf());
    /// Store a pretty-printed JSON record, distinguishing serialization failures from disk errors.
    pub(crate) fn write_pretty(path: &Path, value: &impl serde::Serialize) -> crate::error::Result<()> { use crate::error::Error; let bytes = serde_json::to_vec_pretty(value).map_err(|e| Error::internal(format!("serializing {}: {e}", path.display())))?; crate::index::write_atomic(path, &bytes).map_err(|e| Error::io_at("writing", path, e)) }
    /// Formats Unix seconds as RFC 3339 UTC with second precision.
    pub fn rfc3339(unix_secs: f64) -> String { let secs = unix_secs.floor() as i64; let (y, m, d) = civil_from_days(secs.div_euclid(86_400)); let tod = secs.rem_euclid(86_400); format!("{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}Z", tod / 3600, (tod / 60) % 60, tod % 60) }
    /// Parses RFC 3339 UTC (second or millisecond precision) to Unix milliseconds.
    pub fn parse_rfc3339_millis(s: &str) -> Option<i64> { match s.len() { 20 => Some(parse_rfc3339(s)? as i64 * 1000), 24 if s.as_bytes()[19] == b'.' && s.ends_with('Z') => Some(parse_rfc3339(&format!("{}Z", &s[..19]))? as i64 * 1000 + s.get(20..23)?.parse::<i64>().ok()?), _ => None } }
    /// Parses `YYYY-MM-DDTHH:MM:SSZ` to Unix seconds.
    pub fn parse_rfc3339(s: &str) -> Option<f64> { let b = s.as_bytes(); if b.len() != 20 || b[4] != b'-' || b[7] != b'-' || b[10] != b'T' || b[19] != b'Z' { return None; } let num = |r: std::ops::Range<usize>| s.get(r)?.parse::<i64>().ok(); Some((days_from_civil(num(0..4)?, num(5..7)?, num(8..10)?) * 86_400 + num(11..13)? * 3600 + num(14..16)? * 60 + num(17..19)?) as f64) }
    fn civil_from_days(z: i64) -> (i64, u32, u32) { let z = z + 719_468; let (era, doe) = (z.div_euclid(146_097), z.rem_euclid(146_097)); let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365; let doy = doe - (365 * yoe + yoe / 4 - yoe / 100); let mp = (5 * doy + 2) / 153; let d = (doy - (153 * mp + 2) / 5 + 1) as u32; let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32; (yoe + era * 400 + i64::from(m <= 2), m, d) }
    fn days_from_civil(y: i64, m: i64, d: i64) -> i64 { let y = y - i64::from(m <= 2); let (era, yoe) = (y.div_euclid(400), y.rem_euclid(400)); era * 146_097 + yoe * 365 + yoe / 4 - yoe / 100 + (153 * ((m + 9) % 12) + 2) / 5 + d - 1 - 719_468 }
    /// First [`short_id`] derived from `seed` for which `taken` is false.
    pub fn unique_id(prefix: &str, mut h: u64, taken: impl Fn(&str) -> bool) -> String { loop { let id = short_id(prefix, h); if !taken(&id) { return id; } h = mix64(h); } }
    fn is_device_name(s: &str) -> bool { matches!(s.as_bytes(), b"con" | b"prn" | b"aux" | b"nul") || matches!(s.as_bytes(), [b'c', b'o', b'm', d] | [b'l', b'p', b't', d] if d.is_ascii_digit()) }
}

/// SplitMix64 finaliser.
pub fn mix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// Deterministic SplitMix64 RNG.
#[derive(Clone, Debug)]
pub struct Rng(u64);

impl Rng {
    /// Next raw 64 bits.
    pub fn next_u64(&mut self) -> u64 {
        let out = mix64(self.0);
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        out
    }

    delegate_methods! {
        /// Seeds a new generator.
        pub fn new(seed: u64) -> Rng => Rng(mix64(seed));
        /// Uniform in `[0, 1)`.
        pub fn f32(&mut self) -> f32 => (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32;
        /// Uniform in `[lo, hi)`.
        pub fn range(&mut self, lo: f32, hi: f32) -> f32 => lo + (hi - lo) * self.f32();
        /// Uniform integer in `[0, n)`.
        pub fn below(&mut self, n: u64) -> u64 => self.next_u64() % n;
        /// True with probability `p`.
        pub fn chance(&mut self, p: f32) -> bool => self.f32() < p;
    }
}

/// Converts a display name into a portable lowercase folder slug (avoiding Windows device names).
pub fn slug(name: &str, fallback: &str) -> String {
    let mut s = String::new();
    for c in name.trim().chars() {
        if c.is_ascii_alphanumeric() {
            s.push(c.to_ascii_lowercase());
        } else if !s.ends_with('-') && !s.is_empty() {
            s.push('-');
        }
    }
    let s: String = s.chars().take(48).collect();
    let s = s.trim_end_matches('-');
    if s.is_empty() {
        fallback.into()
    } else if is_device_name(s) {
        format!("{s}-set")
    } else {
        s.into()
    }
}

/// Atomically claims `parent/base`, or `parent/base-2`, `-3`, ... if already taken.
pub fn claim_dir(parent: &Path, base: &str) -> std::io::Result<PathBuf> {
    std::fs::create_dir_all(parent)?;
    let (mut dir, mut n) = (parent.join(base), 1u32);
    loop {
        match std::fs::create_dir(&dir) {
            Ok(()) => return Ok(dir),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                n += 1;
                dir = parent.join(format!("{base}-{n}"));
            }
            Err(e) => return Err(e),
        }
    }
}

/// Deduplicates `(folder, id, record)` entries by `id`, preferring the folder named `id`.
pub fn one_per_id<T>(what: &str, mut loaded: Vec<(PathBuf, String, T)>) -> Vec<(PathBuf, T)> {
    loaded.sort_by_cached_key(|(dir, id, _)| copy_order(dir, id));
    let (mut seen, mut out) = (HashMap::<String, PathBuf>::new(), Vec::new());
    for (dir, id, record) in loaded {
        if let Some(first) = seen.get(&id) {
            tracing::warn!(
                "skipping {}: {what} {id} is loaded from {} already",
                dir.display(),
                first.display()
            );
            continue;
        }
        seen.insert(id, dir.clone());
        out.push((dir, record));
    }
    out
}

/// Groups subfolders under `root` holding `file` by JSON `id`, ordering readable copies first.
pub fn folders_by_id(root: &Path, file: &str, readable: impl Fn(&[u8]) -> bool) -> Vec<Vec<PathBuf>> {
    #[derive(serde::Deserialize)]
    struct Head {
        id: String,
    }
    let mut found: Vec<(PathBuf, String, bool)> = std::fs::read_dir(root)
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path())
        .filter(|dir| dir.join(file).is_file())
        .map(|dir| {
            let bytes = std::fs::read(dir.join(file)).ok();
            let id = bytes
                .as_deref()
                .and_then(|b| serde_json::from_slice::<Head>(b).ok())
                .map_or_else(|| format!("\0{}", dir.display()), |h| h.id);
            let ok = bytes.as_deref().is_some_and(&readable);
            (dir, id, ok)
        })
        .collect();
    found.sort_by_cached_key(|(dir, id, ok)| (!*ok, copy_order(dir, id)));
    let (mut at, mut groups) = (HashMap::new(), Vec::<Vec<PathBuf>>::new());
    for (dir, id, _) in found {
        let i = *at.entry(id).or_insert_with(|| {
            groups.push(Vec::new());
            groups.len() - 1
        });
        groups[i].push(dir);
    }
    groups
}

/// Loads the first working folder in each group produced by [`folders_by_id`], logging skips.
pub fn load_first<T, E: std::fmt::Display>(
    what: &str,
    groups: Vec<Vec<PathBuf>>,
    mut load: impl FnMut(&Path) -> std::result::Result<T, E>,
) -> Vec<T> {
    let mut out = Vec::new();
    for dirs in groups {
        let mut loaded: Option<&PathBuf> = None;
        for dir in &dirs {
            if let Some(first) = loaded {
                tracing::warn!(
                    "skipping {}: {what} is loaded from {} already",
                    dir.display(),
                    first.display()
                );
                continue;
            }
            match load(dir) {
                Ok(record) => {
                    out.push(record);
                    loaded = Some(dir);
                }
                Err(err) => tracing::warn!("skipping {what} {}: {err}", dir.display()),
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn folders_slugs_times_and_rng_helpers() {
        let t = folo_test_support::TestDir::new("util-helpers");
        let root = t.join("label");
        for (dir, body) in [
            ("lj_1", r#"{"id":"lj_1","version":1}"#),
            ("lj_1 - Copy", r#"{"id":"lj_1","version":1}"#),
            ("lj_2", r#"{"id":"lj_2","version":999}"#),
            ("lj_2 - Copy", r#"{"id":"lj_2","version":1}"#),
            ("lj_3", r#"{"id":"lj_3"}"#),
            ("lj_3 - Copy", r#"{"id":"lj_3"}"#),
            ("broken", "{"),
        ] {
            std::fs::create_dir_all(root.join(dir)).unwrap();
            std::fs::write(root.join(dir).join("job.json"), body).unwrap();
        }
        std::fs::create_dir_all(root.join("empty")).unwrap();
        let readable =
            |b: &[u8]| serde_json::from_slice::<serde_json::Value>(b).is_ok_and(|v| v["version"] == 1);
        let mut groups = folders_by_id(&root, "job.json", readable);
        groups.sort();
        let names = |dirs: &[&str]| dirs.iter().map(|d| root.join(d)).collect::<Vec<_>>();
        assert_eq!(
            groups,
            [
                names(&["broken"]),
                names(&["lj_1", "lj_1 - Copy"]),
                names(&["lj_2 - Copy", "lj_2"]),
                names(&["lj_3", "lj_3 - Copy"]),
            ]
        );
        let loaded = load_first("labeling job", groups, |dir| {
            let name = dir.file_name().unwrap().to_string_lossy().into_owned();
            if name == "lj_1" || name == "broken" || name.starts_with("lj_3") {
                Err("cannot load")
            } else {
                Ok(name)
            }
        });
        assert_eq!(loaded, ["lj_1 - Copy", "lj_2 - Copy"]);

        let p = |s: &str| PathBuf::from("/data/label").join(s);
        let dup = vec![
            (p("lj_1 - Copy"), "lj_1".into(), 1),
            (p("lj_2"), "lj_2".into(), 2),
            (p("lj_1"), "lj_1".into(), 3),
            (p("backup-b"), "lj_9".into(), 4),
            (p("backup-a"), "lj_9".into(), 5),
        ];
        assert_eq!(one_per_id("job", dup).into_iter().map(|(_, r)| r).collect::<Vec<_>>(), [3, 2, 5]);
        for name in ["set", "set-2", "set-3"] {
            let dir = claim_dir(&t.join("datasets"), "set").unwrap();
            assert!(dir.is_dir() && dir.file_name().unwrap() == name);
        }

        let ms = 1_794_300_000_250;
        let s = rfc3339_millis(ms);
        assert!(s.len() == 24 && s.ends_with(".250Z") && s.starts_with(&rfc3339(ms as f64 / 1000.0)[..19]));
        assert_eq!(
            (
                parse_rfc3339_millis(&s),
                parse_rfc3339_millis(&rfc3339(1_794_300_000.0)),
                parse_rfc3339_millis("2026-11-10"),
                parse_rfc3339_millis("2026-11-10T07:22:50,123Z"),
            ),
            (Some(ms), Some(1_794_300_000_000), None, None)
        );
        assert!(
            rfc3339_millis(ms) < rfc3339_millis(ms + 1) && rfc3339_millis(ms + 1) < rfc3339_millis(ms + 1000)
        );
        assert_eq!(
            (
                rfc3339(0.0).as_str(),
                rfc3339(1_794_117_600.0).as_str(),
                parse_rfc3339("2026-11-08T06:00:00Z"),
                parse_rfc3339("2024-02-29T23:59:59Z").map(rfc3339).as_deref(),
                parse_rfc3339("nope"),
            ),
            (
                "1970-01-01T00:00:00Z",
                "2026-11-08T06:00:00Z",
                Some(1_794_117_600.0),
                Some("2024-02-29T23:59:59Z"),
                None
            )
        );

        for (inp, fb, exp) in [
            ("Shapes 1k!", "synthetic", "shapes-1k"),
            ("  --  ", "synthetic", "synthetic"),
            ("a__b", "x", "a-b"),
            ("NUL", "synthetic", "nul-set"),
            ("con", "synthetic", "con-set"),
            ("Aux.txt", "synthetic", "aux-txt"),
            ("COM1", "synthetic", "com1-set"),
            ("lpt9", "x", "lpt9-set"),
            ("console", "x", "console"),
            ("com10", "x", "com10"),
        ] {
            assert_eq!(slug(inp, fb), exp, "{inp}");
        }
        assert_eq!(slug(&format!("{} b", "a".repeat(47)), "x"), "a".repeat(47));

        let first = unique_id("m", 42, |_| false);
        let second = unique_id("m", 42, |id| id == first);
        assert!(second != first && second.starts_with("m_") && second.len() == 6);
        let (mut a, mut b) = (Rng::new(7), Rng::new(7));
        for k in 0..1000u64 {
            let x = a.f32();
            assert!(x == b.f32() && (0.0..1.0).contains(&x) && (-1.0..1.0).contains(&noise(&[k, 3])));
        }
    }
}
