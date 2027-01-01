//! The dataset scan cache: what opening a large dataset learnt about its files, kept on disk so the next open
//! skips the work (docs/DATA.md, Scan cache). Bump [`FORMAT`] when the scan's rules change.

pub(crate) mod coco;
pub(crate) mod probe;

use std::cell::RefCell;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

static DIR: Mutex<Option<PathBuf>> = Mutex::new(None);
/// Files of a dataset in one folder below which the folder is neither listed nor cached.
pub const MIN_FILES: usize = 256;
/// Version of the cached data; part of every file's header.
pub(crate) const FORMAT: u32 = 5;
const MAGIC: &[u8; 8] = b"FOLOSCAN";
const MAX_CACHE_FILE: u64 = 1 << 30;
const KINDS: [&str; 2] = [coco::KIND, probe::KIND];
static TMP_SEQ: AtomicU64 = AtomicU64::new(0);
const MAX_AGE: Duration = Duration::from_secs(60 * 86_400);
/// The most the cache folder's files may take together.
pub const MAX_TOTAL: u64 = 2 << 30;
const SETTLE: Duration = Duration::from_secs(2);

/// Caches dataset scans in `dir` from now on (`None`, the default, turns the cache off).
pub fn set_scan_cache_dir(dir: Option<PathBuf>) {
    *DIR.lock().unwrap_or_else(|p| p.into_inner()) = dir;
}

/// The folder set by [`set_scan_cache_dir`].
pub fn scan_cache_dir() -> Option<PathBuf> {
    DIR.lock().unwrap_or_else(|p| p.into_inner()).clone()
}

#[derive(Clone, Debug)]
pub(crate) struct Settings {
    pub dir: Option<PathBuf>,
    pub min_files: usize,
    pub list: bool,
    pub now: Option<SystemTime>,
}

thread_local! {
    static OVERRIDE: RefCell<Option<Settings>> = const { RefCell::new(None) };
}

impl Settings {
    pub fn current() -> Self {
        let mut s = OVERRIDE
            .with(|o| o.borrow().clone())
            .unwrap_or_else(|| Self::new(scan_cache_dir(), crate::guard::installed()));
        if super::file_log::current().is_some() {
            // A recorded dataset needs the content of every file, which a cached result does not have.
            s.dir = None;
        }
        s
    }

    fn new(dir: Option<PathBuf>, guarded: bool) -> Self {
        Settings { dir: (!guarded).then_some(dir).flatten(), min_files: MIN_FILES, list: !guarded, now: None }
    }
}

#[cfg(test)]
pub(crate) fn with_settings<T>(settings: Settings, f: impl FnOnce() -> T) -> T {
    let prev = OVERRIDE.with(|o| o.replace(Some(settings)));
    let out = f();
    OVERRIDE.with(|o| *o.borrow_mut() = prev);
    out
}

/// A file's length and modification time (nanoseconds since Unix epoch).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Stamp {
    pub len: u64,
    pub mtime: i64,
}

impl Stamp {
    pub fn of(m: &std::fs::Metadata) -> Option<Self> {
        let mtime = match m.modified().ok()?.duration_since(UNIX_EPOCH) {
            Ok(d) => i64::try_from(d.as_nanos()).ok()?,
            Err(e) => -i64::try_from(e.duration().as_nanos()).ok()?,
        };
        Some(Stamp { len: m.len(), mtime })
    }

    pub fn settled(&self, now: SystemTime) -> bool {
        let Ok(now) = now.duration_since(UNIX_EPOCH) else { return false };
        let now = i64::try_from(now.as_nanos()).unwrap_or(i64::MAX);
        self.mtime <= now.saturating_sub(SETTLE.as_nanos() as i64)
    }
}

/// 64-bit FNV-1a: cache file names and checksums.
pub(crate) fn fnv(data: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let (chunks, rest) = data.as_chunks::<8>();
    for c in chunks {
        h = (h ^ u64::from_le_bytes(*c)).wrapping_mul(0x0000_0100_0000_01b3);
    }
    for &b in rest {
        h = (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

macro_rules! enc_le {
    ($($t:ident),*) => { $(pub fn $t(&mut self, v: $t) { self.0.extend_from_slice(&v.to_le_bytes()); })* };
}
macro_rules! dec_le {
    ($($t:ident),*) => {
        $(pub fn $t(&mut self) -> Option<$t> { Some($t::from_le_bytes(self.take(size_of::<$t>())?.try_into().ok()?)) })*
    };
}

/// Little-endian encoder of cache contents.
#[derive(Default)]
pub(crate) struct Enc(pub Vec<u8>);
impl Enc {
    enc_le!(u32, u64, i64);
    pub fn u8(&mut self, v: u8) {
        self.0.push(v);
    }
    pub fn f32s<const N: usize>(&mut self, arr: [f32; N]) {
        for v in arr {
            self.u32(v.to_bits());
        }
    }
    pub fn str(&mut self, s: &str) {
        self.u64(s.len() as u64);
        self.0.extend_from_slice(s.as_bytes());
    }
    pub fn opt<T>(&mut self, v: Option<&T>, f: impl FnOnce(&mut Self, &T)) {
        match v {
            Some(x) => {
                self.u8(1);
                f(self, x);
            }
            None => self.u8(0),
        }
    }
    pub fn opt_str(&mut self, s: Option<&str>) {
        self.opt(s.as_ref(), |e, s| e.str(s));
    }
    pub fn path(&mut self, p: &Path) -> Option<()> {
        self.str(p.to_str()?);
        Some(())
    }
    pub fn str_slice(&mut self, items: &[String]) {
        self.slice(items, |e, s| e.str(s));
    }
    pub fn u32_slice(&mut self, items: &[u32]) {
        self.slice(items, |e, &v| e.u32(v));
    }
    pub fn stamp(&mut self, s: Stamp) {
        self.u64(s.len);
        self.i64(s.mtime);
    }
    pub fn len(&mut self, n: usize) {
        self.u64(n as u64);
    }
    pub fn slice<T>(&mut self, items: &[T], mut f: impl FnMut(&mut Self, &T)) {
        self.len(items.len());
        for item in items {
            f(self, item);
        }
    }
    pub fn try_slice<T>(
        &mut self,
        items: &[T],
        mut f: impl FnMut(&mut Self, &T) -> Option<()>,
    ) -> Option<()> {
        self.len(items.len());
        for item in items {
            f(self, item)?;
        }
        Some(())
    }
}

/// Decoder matching [`Enc`]; every read is checked (`None` on a short or malformed buffer).
pub(crate) struct Dec<'a>(pub &'a [u8]);
impl<'a> Dec<'a> {
    dec_le!(u32, u64, i64);
    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        let (a, b) = self.0.split_at_checked(n)?;
        self.0 = b;
        Some(a)
    }
    pub fn u8(&mut self) -> Option<u8> {
        Some(self.take(1)?[0])
    }
    pub fn f32s<const N: usize>(&mut self) -> Option<[f32; N]> {
        let mut out = [0.0; N];
        for slot in &mut out {
            *slot = f32::from_bits(self.u32()?);
        }
        Some(out)
    }
    pub fn str(&mut self) -> Option<&'a str> {
        let n = usize::try_from(self.u64()?).ok()?;
        std::str::from_utf8(self.take(n)?).ok()
    }
    pub fn string(&mut self) -> Option<String> {
        Some(self.str()?.to_string())
    }
    pub fn path(&mut self) -> Option<PathBuf> {
        Some(PathBuf::from(self.str()?))
    }
    pub fn opt<T>(&mut self, f: impl FnOnce(&mut Self) -> Option<T>) -> Option<Option<T>> {
        match self.u8()? {
            0 => Some(None),
            1 => Some(Some(f(self)?)),
            _ => None,
        }
    }
    pub fn opt_str(&mut self) -> Option<Option<&'a str>> {
        self.opt(Self::str)
    }
    pub fn str_vec(&mut self) -> Option<Vec<String>> {
        self.vec(8, Self::string)
    }
    pub fn u32_vec(&mut self) -> Option<Vec<u32>> {
        self.vec(4, Self::u32)
    }
    pub fn stamp(&mut self) -> Option<Stamp> {
        Some(Stamp { len: self.u64()?, mtime: self.i64()? })
    }
    pub fn len(&mut self, min_item: usize) -> Option<usize> {
        let n = usize::try_from(self.u64()?).ok()?;
        (n.checked_mul(min_item.max(1))? <= self.0.len()).then_some(n)
    }
    pub fn vec<T>(&mut self, min_item: usize, mut f: impl FnMut(&mut Self) -> Option<T>) -> Option<Vec<T>> {
        let n = self.len(min_item)?;
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            out.push(f(self)?);
        }
        Some(out)
    }
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

fn file_for(dir: &Path, kind: &str, key: &str) -> PathBuf {
    dir.join(format!("{kind}-{:016x}.bin", fnv(key.as_bytes())))
}

pub(crate) fn read(dir: &Path, kind: &str, key: &str) -> Option<Vec<u8>> {
    let mut f = std::fs::File::open(file_for(dir, kind, key)).ok()?;
    let file_len = f.metadata().ok()?.len();
    if file_len > MAX_CACHE_FILE {
        return None;
    }
    let head_len = 8 + 4 + 8 + kind.len() + 8 + key.len() + 8 + 8;
    let mut head = vec![0; head_len];
    f.read_exact(&mut head).ok()?;
    let mut d = Dec(&head);
    if d.take(8)? != MAGIC || d.u32()? != FORMAT || d.str()? != kind || d.str()? != key {
        return None;
    }
    let (sum, len) = (d.u64()?, d.u64()?);
    if (head_len as u64).checked_add(len)? != file_len {
        return None;
    }
    let mut payload = Vec::with_capacity(usize::try_from(len).ok()?);
    f.take(len + 1).read_to_end(&mut payload).ok()?;
    (payload.len() as u64 == len && fnv(&payload) == sum).then_some(payload)
}

pub(crate) fn write(dir: &Path, kind: &str, key: &str, payload: &[u8]) {
    if payload.len() as u64 + (key.len() + kind.len() + 64) as u64 > MAX_CACHE_FILE
        || std::fs::create_dir_all(dir).is_err()
    {
        return;
    }
    let mut e = Enc::default();
    e.0.extend_from_slice(MAGIC);
    e.u32(FORMAT);
    e.str(kind);
    e.str(key);
    e.u64(fnv(payload));
    e.u64(payload.len() as u64);
    e.0.extend_from_slice(payload);
    let path = file_for(dir, kind, key);
    let tmp = dir.join(format!(
        ".{}.{}-{}.tmp",
        path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default(),
        std::process::id(),
        TMP_SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    if std::fs::write(&tmp, &e.0).is_err() || std::fs::rename(&tmp, &path).is_err() {
        let _ = std::fs::remove_file(&tmp);
        return;
    }
    prune_to(dir, &path, MAX_TOTAL);
}

fn prune_to(dir: &Path, keep: &Path, max_total: u64) {
    let Ok(rd) = std::fs::read_dir(dir) else { return };
    let now = SystemTime::now();
    let mut files = Vec::new();
    for e in rd.flatten() {
        if !e.file_name().to_str().is_some_and(is_cache_name) {
            continue;
        }
        let Some(m) = e.metadata().ok().filter(|m| m.is_file()) else { continue };
        let modified = m.modified().unwrap_or(now);
        if now.duration_since(modified).is_ok_and(|age| age > MAX_AGE) {
            let _ = std::fs::remove_file(e.path());
        } else {
            files.push((modified, m.len(), e.path()));
        }
    }
    let mut total: u64 = files.iter().map(|f| f.1).sum();
    files.sort();
    for (_, len, path) in files {
        if total <= max_total {
            break;
        }
        if path != keep
            && match std::fs::remove_file(&path) {
                Ok(()) => true,
                Err(e) => e.kind() == std::io::ErrorKind::NotFound,
            }
        {
            total -= len;
        }
    }
}

fn is_cache_name(name: &str) -> bool {
    let cache_file = |n: &str| {
        KINDS.iter().any(|k| {
            n.strip_prefix(k)
                .and_then(|r| r.strip_prefix('-'))
                .and_then(|r| r.strip_suffix(".bin"))
                .is_some_and(|h| h.len() == 16 && h.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')))
        })
    };
    let digits = |n: &str| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit());
    if let Some(t) = name.strip_prefix('.').and_then(|n| n.strip_suffix(".tmp"))
        && let Some((file, ids)) = t.rsplit_once('.')
        && let Some((pid, n)) = ids.split_once('-')
    {
        return cache_file(file) && digits(pid) && digits(n);
    }
    cache_file(name)
}

#[cfg(test)]
mod tests;
