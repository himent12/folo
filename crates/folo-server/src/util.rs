//! Small helpers: single-flight, hashing, seeded RNG, RFC 3339 formatting, and folder helpers.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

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
        let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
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
                    st = self.ready.wait(st).unwrap_or_else(|p| p.into_inner());
                }
                FlightState::Done(v) => return Some(v.clone()),
                FlightState::Aborted => return None,
            }
        }
    }

    pub(crate) fn finish(&self, value: T) {
        *self.state.lock().unwrap_or_else(|p| p.into_inner()) = FlightState::Done(value);
        self.ready.notify_all();
    }

    pub(crate) fn abort(&self) {
        let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        if matches!(*st, FlightState::Running) {
            *st = FlightState::Aborted;
            self.ready.notify_all();
        }
    }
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

/// Missing catalogs start empty. Keep malformed JSON visible in the startup log.
pub(crate) fn read_catalog<T: serde::de::DeserializeOwned + Default>(path: &Path) -> T {
    std::fs::read(path)
        .ok()
        .and_then(|bytes| {
            serde_json::from_slice(&bytes)
                .map_err(|e| tracing::warn!("ignoring unreadable {}: {e}", path.display()))
                .ok()
        })
        .unwrap_or_default()
}

/// Store a pretty-printed JSON record, distinguishing serialization failures from disk errors.
pub(crate) fn write_pretty(path: &Path, value: &impl serde::Serialize) -> crate::error::Result<()> {
    use crate::error::Error;
    let bytes = serde_json::to_vec_pretty(value)
        .map_err(|e| Error::internal(format!("serializing {}: {e}", path.display())))?;
    crate::index::write_atomic(path, &bytes)
        .map_err(|e| Error::io(format!("writing {}: {e}", path.display())))
}

/// FNV-1a 64-bit hash of `bytes`.
pub fn fnv1a(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &b| (h ^ b as u64).wrapping_mul(0x0000_0100_0000_01b3))
}

/// SplitMix64 finaliser.
pub fn mix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// Deterministic noise in `[-1, 1)` for a tuple of keys.
pub fn noise(keys: &[u64]) -> f32 {
    let h = keys.iter().fold(0x5eed_u64, |h, &k| mix64(h ^ k));
    ((h >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
}

/// Deterministic SplitMix64 RNG.
#[derive(Clone, Debug)]
pub struct Rng(u64);

impl Rng {
    /// Seeds a new generator.
    pub fn new(seed: u64) -> Rng {
        Rng(mix64(seed))
    }

    /// Next raw 64 bits.
    pub fn next_u64(&mut self) -> u64 {
        let out = mix64(self.0);
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        out
    }

    /// Uniform in `[0, 1)`.
    pub fn f32(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }

    /// Uniform in `[lo, hi)`.
    pub fn range(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.f32()
    }

    /// Uniform integer in `[0, n)`.
    pub fn below(&mut self, n: u64) -> u64 {
        self.next_u64() % n
    }

    /// True with probability `p`.
    pub fn chance(&mut self, p: f32) -> bool {
        self.f32() < p
    }
}

/// Seconds since the Unix epoch now.
pub fn unix_now() -> f64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0.0, |d| d.as_secs_f64())
}

/// Formats Unix seconds as RFC 3339 UTC with second precision.
pub fn rfc3339(unix_secs: f64) -> String {
    let secs = unix_secs.floor() as i64;
    let (y, m, d) = civil_from_days(secs.div_euclid(86_400));
    let tod = secs.rem_euclid(86_400);
    format!("{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}Z", tod / 3600, (tod / 60) % 60, tod % 60)
}

/// Formats Unix milliseconds as RFC 3339 UTC with millisecond precision.
pub fn rfc3339_millis(unix_ms: i64) -> String {
    format!("{}.{:03}Z", &rfc3339(unix_ms.div_euclid(1000) as f64)[..19], unix_ms.rem_euclid(1000))
}

/// Parses RFC 3339 UTC (second or millisecond precision) to Unix milliseconds.
pub fn parse_rfc3339_millis(s: &str) -> Option<i64> {
    match s.len() {
        20 => Some(parse_rfc3339(s)? as i64 * 1000),
        24 if s.as_bytes()[19] == b'.' && s.ends_with('Z') => {
            let ms = s.get(20..23)?.parse::<i64>().ok()?;
            Some(parse_rfc3339(&format!("{}Z", &s[..19]))? as i64 * 1000 + ms)
        }
        _ => None,
    }
}

/// Parses `YYYY-MM-DDTHH:MM:SSZ` to Unix seconds.
pub fn parse_rfc3339(s: &str) -> Option<f64> {
    let b = s.as_bytes();
    if b.len() != 20 || b[4] != b'-' || b[7] != b'-' || b[10] != b'T' || b[19] != b'Z' {
        return None;
    }
    let num = |r: std::ops::Range<usize>| s.get(r)?.parse::<i64>().ok();
    let (y, mo, d) = (num(0..4)?, num(5..7)?, num(8..10)?);
    let (h, mi, se) = (num(11..13)?, num(14..16)?, num(17..19)?);
    Some((days_from_civil(y, mo, d) * 86_400 + h * 3600 + mi * 60 + se) as f64)
}

fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let (era, doe) = (z.div_euclid(146_097), z.rem_euclid(146_097));
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (yoe + era * 400 + i64::from(m <= 2), m, d)
}

fn days_from_civil(y: i64, m: i64, d: i64) -> i64 {
    let y = y - i64::from(m <= 2);
    let (era, yoe) = (y.div_euclid(400), y.rem_euclid(400));
    let doy = (153 * ((m + 9) % 12) + 2) / 5 + d - 1;
    era * 146_097 + yoe * 365 + yoe / 4 - yoe / 100 + doy - 719_468
}

/// First [`short_id`] derived from `seed` for which `taken` is false.
pub fn unique_id(prefix: &str, mut h: u64, taken: impl Fn(&str) -> bool) -> String {
    loop {
        let id = short_id(prefix, h);
        if !taken(&id) {
            return id;
        }
        h = mix64(h);
    }
}

/// Short lowercase hex id with prefix (e.g. `ds_8f2c`).
pub fn short_id(prefix: &str, h: u64) -> String {
    format!("{prefix}_{:04x}", (mix64(h) >> 48) as u16)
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

fn is_device_name(s: &str) -> bool {
    match s.as_bytes() {
        b"con" | b"prn" | b"aux" | b"nul" => true,
        [b'c', b'o', b'm', d] | [b'l', b'p', b't', d] => d.is_ascii_digit(),
        _ => false,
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

fn copy_order(dir: &Path, id: &str) -> (bool, PathBuf) {
    (dir.file_name() != Some(std::ffi::OsStr::new(id)), dir.to_path_buf())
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
    fn folders_are_picked_by_id_before_loading() {
        let t = folo_test_support::TestDir::new("util-folders-by-id");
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
    }

    #[test]
    fn copies_of_a_folder_load_once() {
        let p = |s: &str| PathBuf::from("/data/label").join(s);
        let loaded = vec![
            (p("lj_1 - Copy"), "lj_1".into(), 1),
            (p("lj_2"), "lj_2".into(), 2),
            (p("lj_1"), "lj_1".into(), 3),
            (p("backup-b"), "lj_9".into(), 4),
            (p("backup-a"), "lj_9".into(), 5),
        ];
        assert_eq!(one_per_id("job", loaded).into_iter().map(|(_, r)| r).collect::<Vec<_>>(), [3, 2, 5]);
    }

    #[test]
    fn millisecond_times_round_trip_and_sort_as_time() {
        let t = 1_794_300_000_250;
        let s = rfc3339_millis(t);
        assert_eq!(s.len(), 24);
        assert!(s.ends_with(".250Z") && s.starts_with(&rfc3339(t as f64 / 1000.0)[..19]), "{s}");
        assert_eq!(parse_rfc3339_millis(&s), Some(t));
        assert_eq!(parse_rfc3339_millis(&rfc3339(1_794_300_000.0)), Some(1_794_300_000_000));
        assert!(
            rfc3339_millis(t) < rfc3339_millis(t + 1) && rfc3339_millis(t + 1) < rfc3339_millis(t + 1000)
        );
        assert_eq!(parse_rfc3339_millis("2026-11-10"), None);
        assert_eq!(parse_rfc3339_millis("2026-11-10T07:22:50,123Z"), None);
    }

    #[test]
    fn slugs_and_windows_device_names() {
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
    }

    #[test]
    fn claimed_folders_get_a_suffix_when_taken() {
        let parent = folo_test_support::TestDir::new("util-claim-dir");
        for name in ["set", "set-2", "set-3"] {
            let dir = claim_dir(&parent.join("datasets"), "set").unwrap();
            assert!(dir.is_dir() && dir.file_name().unwrap() == name);
        }
    }

    #[test]
    fn rfc3339_known_values() {
        assert_eq!(rfc3339(0.0), "1970-01-01T00:00:00Z");
        assert_eq!(rfc3339(1_794_117_600.0), "2026-11-08T06:00:00Z");
        assert_eq!(parse_rfc3339("2026-11-08T06:00:00Z"), Some(1_794_117_600.0));
        assert_eq!(
            parse_rfc3339("2024-02-29T23:59:59Z").map(rfc3339).as_deref(),
            Some("2024-02-29T23:59:59Z")
        );
        assert_eq!(parse_rfc3339("nope"), None);
    }

    #[test]
    fn unique_id_and_rng() {
        let first = unique_id("m", 42, |_| false);
        let second = unique_id("m", 42, |id| id == first);
        assert!(second != first && second.starts_with("m_") && second.len() == 6);
        let (mut a, mut b) = (Rng::new(7), Rng::new(7));
        for k in 0..1000u64 {
            let x = a.f32();
            assert!(x == b.f32() && (0.0..1.0).contains(&x));
            assert!((-1.0..1.0).contains(&noise(&[k, 3])));
        }
    }
}
