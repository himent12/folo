//! `--cache ram`: every training image decoded once and kept resized (long side `imgsz`, as the transform resizes
//! it), so later epochs skip the JPEG decode and the resize (about 89% of a mosaic sample for 1080p JPEGs).
//!
//! The cache holds exactly what [`crate::augment::resize_long_side`] makes of the decoded image, plus the decoded
//! size. The transform's own resize of such an image is the identity (rows are copied), and its letterbox
//! geometry is computed from the original size ([`crate::augment::Fetched::orig_size`]), so a batch is the same, pixel
//! for pixel and box for box, with or without the cache. Images are cached the first time a worker loads them
//! (any order: the result does not depend on it); an image that cannot be read is not cached.

use crate::augment::{fit_rect_dims, resize_fit_rect, resize_long_side};
use crate::dataset::Dataset;
use crate::error::{DataError, Result};
use crate::image::Sample;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

crate::data_enums! {
    /// How [`crate::DataLoader`] keeps images between epochs.
    @plain Clone, Copy, Debug, Default, PartialEq, Eq CacheMode {
        #[default] None => "Decode every image every time.",
        Ram => "Keep every image decoded and resized in memory (`--cache ram`).",
        Disk => "Keep every image decoded and shrunk in files (`--cache disk`), for datasets that do not fit in memory. See [`crate::disk_cache`].",
    }
}

/// Part of the available memory a RAM cache may take.
pub const RAM_CACHE_SHARE: f64 = 0.8;

/// A cached image: the sample resized, and its decoded size.
pub(crate) type Entry = Arc<(Sample, [u32; 2])>;

/// Bytes the live RAM caches of this process reserved (each its [`ram_cache_bytes`], from creation to drop), so
/// two loaders created before either fills are not both admitted against the same free memory. A cache that has
/// filled counts twice (in its reservation and in the memory it took): a further cache is refused rather than
/// risked.
pub(crate) static RESERVED: AtomicU64 = AtomicU64::new(0);

/// Bytes reserved in a pool ([`RESERVED`]), given back on drop.
pub(crate) struct Reservation {
    pool: &'static AtomicU64,
    bytes: u64,
}

impl Reservation {
    /// Reserves `need` bytes of `pool` if they fit, with what is reserved already, in [`RAM_CACHE_SHARE`] of
    /// `free`; else the bytes reserved already.
    pub(crate) fn take(pool: &'static AtomicU64, need: u64, free: u64) -> std::result::Result<Self, u64> {
        let cap = (RAM_CACHE_SHARE * free as f64) as u64;
        let mut reserved = pool.load(Ordering::SeqCst);
        loop {
            let total = reserved.checked_add(need).filter(|&t| t <= cap).ok_or(reserved)?;
            match pool.compare_exchange_weak(reserved, total, Ordering::SeqCst, Ordering::SeqCst) {
                Ok(_) => return Ok(Reservation { pool, bytes: need }),
                Err(now) => reserved = now,
            }
        }
    }

    /// Reserves `need` bytes from the shared process-wide RAM cache budget, returning a descriptive config error if
    /// it does not fit in [`RAM_CACHE_SHARE`] of [`available_memory`].
    pub(crate) fn take_shared(
        need: u64,
        prefix: &str,
        detail: &str,
        avail_label: &str,
        hint: &str,
    ) -> Result<Self> {
        let free = available_memory();
        Self::take(&RESERVED, need, free).map_err(|others| {
            let held = if others > 0 {
                format!(" (other RAM caches of this process hold {})", gib(others))
            } else {
                String::new()
            };
            DataError::Config(format!(
                "{prefix} needs {} {detail}, more than {:.0}% of the {} {avail_label}{held}; {hint}",
                gib(need),
                RAM_CACHE_SHARE * 100.0,
                gib(free)
            ))
        })
    }
}

impl Drop for Reservation {
    fn drop(&mut self) {
        self.pool.fetch_sub(self.bytes, Ordering::SeqCst);
    }
}

#[derive(Clone, Copy, Debug)]
enum CacheResize {
    None,
    LongSide(u32),
    FitRect([u32; 2]),
}

/// Images decoded once (optionally resized to `imgsz`), by dataset index.
///
/// Safe to share across multiple [`crate::DataLoader`] instances (for example, ranks of an
/// in-process multi-GPU swarm) via `Arc<RamCache>` so the dataset is reserved and cached once.
pub struct RamCache {
    resize: CacheResize,
    slots: Vec<OnceLock<Entry>>,
    _reserved: Reservation,
}

/// The size of an image after [`resize_long_side`] to `long`.
fn resized(w: u32, h: u32, long: u32) -> (u64, u64) {
    let r = long as f64 / w.max(h) as f64;
    (((w as f64 * r).round() as u64).max(1), ((h as f64 * r).round() as u64).max(1))
}

/// Bytes a cached image takes besides its pixels and boxes: its slot, the shared entry and the entry's
/// reference counts.
const ENTRY_OVERHEAD: u64 = (size_of::<OnceLock<Entry>>()
    + size_of::<(Sample, [u32; 2])>()
    + 2 * size_of::<std::sync::atomic::AtomicUsize>()) as u64;

/// Bytes a RAM cache of `ds` at `imgsz` holds: every image resized (its size from the dataset when known, else a
/// full `imgsz x imgsz`), 3 bytes a pixel, plus its boxes and its entry.
pub fn ram_cache_bytes(ds: &dyn Dataset, imgsz: u32) -> u64 {
    ram_cache_bytes_inner(ds, CacheResize::LongSide(imgsz), [imgsz, imgsz])
}

/// Bytes a RAM cache of `ds` fitted to rectangular `size = [width, height]` holds: every image fitted to `size`
/// preserving aspect ratio (fallback `width x height` when unknown), 3 bytes a pixel, plus its boxes and entry.
/// Returns `u64::MAX` for a zero dimension, which cannot form a cache.
pub fn ram_cache_bytes_rect(ds: &dyn Dataset, size: [u32; 2]) -> u64 {
    if size.contains(&0) {
        return u64::MAX;
    }
    if size[0] == size[1] {
        return ram_cache_bytes(ds, size[0]);
    }
    ram_cache_bytes_inner(ds, CacheResize::FitRect(size), size)
}

fn ram_cache_bytes_inner(ds: &dyn Dataset, resize: CacheResize, fallback: [u32; 2]) -> u64 {
    (0..ds.len())
        .map(|i| {
            let (w, h) =
                ds.image_size(i).filter(|&(w, h)| w > 0 && h > 0).unwrap_or((fallback[0], fallback[1]));
            let (rw, rh) = match resize {
                CacheResize::LongSide(sz) => resized(w, h, sz),
                CacheResize::FitRect([ow, oh]) => {
                    let (fw, fh) = fit_rect_dims(w, h, ow, oh);
                    (fw as u64, fh as u64)
                }
                CacheResize::None => (w as u64, h as u64),
            };
            rw.saturating_mul(rh)
                .saturating_mul(3)
                .saturating_add(size_of_val(ds.boxes(i)) as u64)
                .saturating_add(ds.weights(i).map_or(0, |w| size_of_val(w) as u64))
                .saturating_add(ENTRY_OVERHEAD)
        })
        .fold(0u64, u64::saturating_add)
}

/// Memory this process can still take, in bytes: what the system has available, and on Linux no more than the
/// tightest memory limit of its cgroups ([`tightest`]: a container, a systemd scope, any ancestor).
pub(crate) fn available_memory() -> u64 {
    let host = host_available();
    of_own_cgroups(cgroup_free).map_or(host, |free| host.min(free))
}

/// The tightest memory limit that the cgroups of this process set (a container, a systemd scope, any ancestor), in
/// bytes, whatever is in use. `None` without a limit, and on systems other than Linux. A container with cgroup v2
/// may not see the groups above its own, so a limit set only there can be missing. `folo` and the C library size
/// the CPU buffer cache by it (`folo_core::cpu::fit_buffer_cache`).
pub fn memory_limit() -> Option<u64> {
    of_own_cgroups(cgroup_limit_from_above)
}

/// [`tightest`] for this process.
fn of_own_cgroups(at: fn(&std::path::Path, bool) -> Option<u64>) -> Option<u64> {
    if !cfg!(target_os = "linux") {
        return None;
    }
    let read = |name: &str| std::fs::read_to_string(name).ok();
    tightest(&read("/proc/self/cgroup")?, &read("/proc/self/mountinfo")?, at)
}

/// The memory the system has available, in bytes (0 when it can't say), as sysinfo's `available_memory` gives it.
/// Windows and Linux read it themselves so the crate (and FOLO Desktop) does not build sysinfo there: Windows'
/// `GlobalMemoryStatusEx` `ullAvailPhys`, Linux's `/proc/meminfo` ([`meminfo_available`]).
#[cfg(windows)]
fn host_available() -> u64 {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    // SAFETY: MEMORYSTATUSEX is plain integers, for which all zeroes is a valid value.
    let mut status: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    status.dwLength = size_of::<MEMORYSTATUSEX>() as u32;
    // SAFETY: `status` is a writable MEMORYSTATUSEX whose `dwLength` is set, as the call requires.
    if unsafe { GlobalMemoryStatusEx(&mut status) } == 0 {
        return 0;
    }
    status.ullAvailPhys
}

#[cfg(target_os = "linux")]
fn host_available() -> u64 {
    std::fs::read_to_string("/proc/meminfo").map_or(0, |text| meminfo_available(&text))
}

/// Elsewhere (macOS and the rest) sysinfo's figure.
#[cfg(not(any(windows, target_os = "linux")))]
fn host_available() -> u64 {
    let mut sys = sysinfo::System::new();
    sys.refresh_memory();
    sys.available_memory()
}

/// Available bytes from `/proc/meminfo`'s text: `MemAvailable`, or on kernels before 3.14, which lack it,
/// `MemFree + Buffers + Cached + SReclaimable - Shmem` (sysinfo's rule). Values are KiB though written "kB".
#[cfg(any(target_os = "linux", test))]
fn meminfo_available(meminfo: &str) -> u64 {
    let field = |key: &str| {
        meminfo.lines().find_map(|line| {
            let (k, v) = line.split_once(':')?;
            (k == key).then(|| v.trim_start().split(' ').next()?.parse::<u64>().ok())?
        })
    };
    if let Some(kib) = field("MemAvailable") {
        return kib.saturating_mul(1024);
    }
    let kib = |key| field(key).unwrap_or(0).saturating_mul(1024);
    kib("MemFree")
        .saturating_add(kib("Buffers"))
        .saturating_add(kib("Cached"))
        .saturating_add(kib("SReclaimable"))
        .saturating_sub(kib("Shmem"))
}

/// A mounted cgroup hierarchy that limits memory: cgroup v2, or v1 with the `memory` controller (alone or
/// co-mounted with others).
struct CgroupMount {
    /// The cgroup path the mount shows at its mount point (`/` unless a subtree is mounted).
    root: String,
    point: std::path::PathBuf,
    v2: bool,
}

/// `/proc/self/mountinfo`'s octal escapes (`\040` for a space) undone.
fn unescape(field: &str) -> String {
    let b = field.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'\\'
            && i + 3 < b.len()
            && (b'0'..=b'3').contains(&b[i + 1])
            && b[i + 2..i + 4].iter().all(|c| (b'0'..=b'7').contains(c))
        {
            out.push((b[i + 1] - b'0') * 64 + (b[i + 2] - b'0') * 8 + (b[i + 3] - b'0'));
            i += 4;
        } else {
            out.push(b[i]);
            i += 1;
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// The memory-limiting cgroup hierarchies in `/proc/self/mountinfo`'s text.
fn cgroup_mounts(mountinfo: &str) -> Vec<CgroupMount> {
    mountinfo
        .lines()
        .filter_map(|line| {
            let (pre, post) = line.split_once(" - ")?;
            let pre: Vec<&str> = pre.split(' ').collect();
            let mut post = post.split(' ');
            let (fstype, _source, options) = (post.next()?, post.next()?, post.next().unwrap_or(""));
            let v2 = match fstype {
                "cgroup2" => true,
                "cgroup" if options.split(',').any(|o| o == "memory") => false,
                _ => return None,
            };
            Some(CgroupMount { root: unescape(pre.get(3)?), point: unescape(pre.get(4)?).into(), v2 })
        })
        .collect()
}

/// The least that `at` ([`cgroup_free`] or [`cgroup_limit_from_above`]) gives for the process's cgroups, given the text
/// of `/proc/self/cgroup` and `/proc/self/mountinfo`: for the process's cgroup in every memory-limiting hierarchy
/// (cgroup v2 `0::path`, v1 lines naming the `memory` controller), translated through each mount of that hierarchy
/// (its root and mount point, so a co-mounted controller or a mounted subtree resolves), the cgroup's directory
/// and each ancestor up to the mount point. `None` when no level has a limit.
fn tightest(
    proc_cgroup: &str,
    mountinfo: &str,
    at: impl Fn(&std::path::Path, bool) -> Option<u64>,
) -> Option<u64> {
    let mounts = cgroup_mounts(mountinfo);
    let mut least: Option<u64> = None;
    for line in proc_cgroup.lines() {
        let mut parts = line.splitn(3, ':');
        let (Some(_), Some(controllers), Some(path)) = (parts.next(), parts.next(), parts.next()) else {
            continue;
        };
        let v2 = controllers.is_empty();
        if !v2 && !controllers.split(',').any(|c| c == "memory") {
            continue;
        }
        for m in mounts.iter().filter(|m| m.v2 == v2) {
            // The cgroup's path below the mount's root; a cgroup outside the mounted subtree is not visible there.
            let rel = if m.root == "/" {
                path
            } else {
                match path.strip_prefix(m.root.as_str()) {
                    Some(r) if r.is_empty() || r.starts_with('/') => r,
                    _ => continue,
                }
            };
            let mut dir = m.point.join(rel.trim_start_matches('/'));
            loop {
                if let Some(bytes) = at(&dir, v2) {
                    least = Some(least.map_or(bytes, |l| l.min(bytes)));
                }
                if dir == m.point || !dir.pop() || !dir.starts_with(&m.point) {
                    break;
                }
            }
        }
    }
    least
}

/// The number in the file `name` of the cgroup at `dir`; `None` for `max` and for a file that can't be read.
fn cgroup_number(dir: &std::path::Path, name: &str) -> Option<u64> {
    std::fs::read_to_string(dir.join(name)).ok()?.trim().parse().ok()
}

/// The memory limit of the cgroup at `dir`: `memory.max` in v2, `memory.limit_in_bytes` in v1.
fn cgroup_limit(dir: &std::path::Path, v2: bool) -> Option<u64> {
    if v2 {
        cgroup_number(dir, "memory.max")
    } else {
        cgroup_number(dir, "memory.limit_in_bytes").filter(is_v1_limit)
    }
}

/// v1 reports "no limit" as a huge number (the largest page-aligned i64).
fn is_v1_limit(bytes: &u64) -> bool {
    *bytes < 1 << 62
}

/// [`cgroup_limit`], in v1 also the tightest limit of the groups above `dir` from its `memory.stat`: a mounted
/// subtree hides their directories.
fn cgroup_limit_from_above(dir: &std::path::Path, v2: bool) -> Option<u64> {
    let own = cgroup_limit(dir, v2);
    if v2 {
        return own;
    }
    let stat = std::fs::read_to_string(dir.join("memory.stat")).ok();
    let above = stat.and_then(|s| stat_value(&s, "hierarchical_memory_limit")).filter(is_v1_limit);
    own.into_iter().chain(above).min()
}

/// What the memory limit of the cgroup at `dir` still allows: the limit less the usage, the reclaimable inactive
/// file cache not counted as used (as `docker stats` counts it). v2: `memory.current` / `inactive_file`; v1:
/// `memory.usage_in_bytes` / `total_inactive_file`.
fn cgroup_free(dir: &std::path::Path, v2: bool) -> Option<u64> {
    let limit = cgroup_limit(dir, v2)?;
    let (usage, inactive) = if v2 {
        ("memory.current", "inactive_file")
    } else {
        ("memory.usage_in_bytes", "total_inactive_file")
    };
    let usage = cgroup_number(dir, usage)?;
    let stat = std::fs::read_to_string(dir.join("memory.stat")).ok();
    let reclaimable = stat.and_then(|s| stat_value(&s, inactive)).unwrap_or(0);
    Some(limit.saturating_sub(usage.saturating_sub(reclaimable)))
}

/// The value of `key` in a cgroup `memory.stat` (`key value` lines).
fn stat_value(stat: &str, key: &str) -> Option<u64> {
    stat.lines().find_map(|l| l.strip_prefix(key)?.strip_prefix(' ')?.trim().parse().ok())
}

pub(crate) fn gib(b: u64) -> String {
    format!("{:.1} GiB", b as f64 / (1u64 << 30) as f64)
}

impl RamCache {
    /// A cache for `ds` at `imgsz`, after checking that it fits, with what the other live caches of this process
    /// reserved, in [`RAM_CACHE_SHARE`] of the memory available to this process (an error saying how much it
    /// needs otherwise). Its size stays reserved until it is dropped.
    pub fn new(ds: &dyn Dataset, imgsz: u32) -> Result<Self> {
        Self::new_inner(ds, CacheResize::LongSide(imgsz), [imgsz, imgsz])
    }

    /// A cache for `ds` pre-resized to fit inside rectangular `size = [width, height]` (matching
    /// `Letterbox::compute(..., default).resized` so batches stay bit-exact with [`CacheMode::None`]).
    pub fn new_rect(ds: &dyn Dataset, size: [u32; 2]) -> Result<Self> {
        if size[0] == size[1] {
            return Self::new(ds, size[0]);
        }
        Self::new_inner(ds, CacheResize::FitRect(size), size)
    }

    /// A cache for `ds` storing original decoded images without pre-resizing (used when `multi_scale > 0.0` or with
    /// rectangular training batches, so every resolution resizes directly from the decoded image, matching
    /// `CacheMode::None` bit for bit).
    /// Requires every dataset entry to report its dimensions via [`Dataset::image_size`] so the memory reservation
    /// is exact.
    pub fn new_raw(ds: &dyn Dataset, fallback_imgsz: u32) -> Result<Self> {
        if (0..ds.len()).any(|i| ds.image_size(i).is_none_or(|(w, h)| w == 0 || h == 0)) {
            return Err(DataError::Config(
                "--cache ram with multi_scale > 0 or rect requires known image dimensions for every image so RAM usage \
                 can be bounded safely; open the dataset with image verification enabled or disable --cache ram"
                    .into(),
            ));
        }
        Self::new_inner(ds, CacheResize::None, [fallback_imgsz, fallback_imgsz])
    }

    fn new_inner(ds: &dyn Dataset, resize: CacheResize, fallback: [u32; 2]) -> Result<Self> {
        let need = ram_cache_bytes_inner(ds, resize, fallback);
        let size_note = match resize {
            CacheResize::LongSide(sz) => format!("at imgsz {sz}"),
            CacheResize::FitRect([ow, oh]) => format!("at size {ow}x{oh}"),
            CacheResize::None => "at full decoded resolution (multi-scale or rect)".to_string(),
        };
        let reserved = Reservation::take_shared(
            need,
            "--cache ram",
            &format!("for {} images {size_note}", ds.len()),
            "of memory available to this process",
            "train without --cache, with a smaller --imgsz, or on fewer images",
        )?;
        Ok(RamCache { resize, slots: (0..ds.len()).map(|_| OnceLock::new()).collect(), _reserved: reserved })
    }

    /// Creates a shared cache matching a square [`crate::DataLoader`] configured with `imgsz` and `multi_scale`.
    pub fn for_square_loader(ds: &dyn Dataset, imgsz: u32, multi_scale: f32) -> Result<Arc<Self>> {
        if multi_scale > 0.0 {
            let max_w = crate::loader::multi_scale_bounds(imgsz, multi_scale).1.max(imgsz);
            Self::new_raw(ds, max_w).map(Arc::new)
        } else {
            Self::new(ds, imgsz).map(Arc::new)
        }
    }

    /// Number of dataset slots tracked by this cache.
    pub fn len(&self) -> usize {
        self.slots.len()
    }

    /// Whether this cache tracks zero images.
    pub fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }

    /// Whether this cache holds what a square loader with `cfg` needs.
    pub(crate) fn matches(&self, cfg: &crate::LoaderConfig) -> bool {
        if cfg.multi_scale > 0.0 || cfg.rect {
            matches!(self.resize, CacheResize::None)
        } else {
            matches!(self.resize, CacheResize::LongSide(sz) if sz == cfg.imgsz)
        }
    }

    /// Sample `i` resized, and its decoded size, shared from the cache (loaded with `load` and kept on first
    /// access). Callers must treat the returned entry as read-only and never recycle its pixel buffer.
    pub(crate) fn get(&self, i: usize, load: impl FnOnce() -> Result<Sample>) -> Result<Entry> {
        let slot = &self.slots[i];
        if let Some(e) = slot.get() {
            return Ok(e.clone());
        }
        let mut decoded = Some(load()?);
        // Workers racing on one image may each decode it; only the one whose `get_or_init` wins resizes it, and
        // the others take the kept entry (the same pixels) and recycle their decode.
        let entry = slot
            .get_or_init(|| {
                let s = decoded.take().expect("decoded once");
                let orig = [s.image.width, s.image.height];
                // Kept for the whole run: exactly its size (a pooled buffer of a larger class would hold memory
                // the cache's reservation does not count).
                let mut kept = match self.resize {
                    CacheResize::LongSide(sz) => resize_long_side(s, sz),
                    CacheResize::FitRect([ow, oh]) => resize_fit_rect(s, ow, oh),
                    CacheResize::None => s,
                };
                kept.image.data.shrink_to_fit();
                Arc::new((kept, orig))
            })
            .clone();
        if let Some(unused) = decoded {
            crate::buffers::recycle(unused.image.data);
        }
        Ok(entry)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bbox::BBox;
    use crate::dataset::{InMemoryDataset, Split};
    use crate::image::Image;

    fn sample(w: u32, h: u32) -> Sample {
        Sample {
            image: Image { width: w, height: h, data: (0..w * h * 3).map(|k| (k * 7 % 251) as u8).collect() },
            boxes: vec![BBox::new(0, 0.5, 0.5, 0.2, 0.3)],
            weights: None,
        }
    }

    #[test]
    fn cache_reservations_meminfo_and_cgroups() {
        let ds = InMemoryDataset {
            samples: vec![sample(200, 120), sample(30, 50)],
            classes: vec!["a".into()],
            split: Split::Train,
        };
        let cache = RamCache::new(&ds, 64).unwrap();
        for (i, size, orig) in [(0, [64, 38], [200, 120]), (1, [38, 64], [30, 50])] {
            let entry = cache.get(i, || ds.get(i)).unwrap();
            assert_eq!(([entry.0.image.width, entry.0.image.height], entry.1), (size, orig));
            assert_eq!(entry.0, resize_long_side(ds.get(i).unwrap(), 64));
            assert!(Arc::ptr_eq(&entry, cache.slots[i].get().unwrap()));
            assert!(Arc::ptr_eq(&cache.get(i, || panic!("loaded twice")).unwrap(), &entry));
        }

        static POOL: AtomicU64 = AtomicU64::new(0);
        let a = Reservation::take(&POOL, 500, 1000).unwrap();
        assert_eq!(Reservation::take(&POOL, 500, 1000).err(), Some(500));
        let b = Reservation::take(&POOL, 300, 1000).unwrap();
        drop(a);
        let c = Reservation::take(&POOL, 500, 1000).unwrap();
        drop((b, c));
        assert_eq!(POOL.load(Ordering::SeqCst), 0);

        let root = folo_test_support::TestDir::new("data-cgroup");
        let write = |rel: &str, name: &str, text: &str| {
            let d = root.join(rel);
            std::fs::create_dir_all(&d).unwrap();
            std::fs::write(d.join(name), text).unwrap();
        };
        let mount = |r: &str, p: &str, fs: &str, opts: &str| {
            format!(
                "30 23 0:26 {r} {} rw,nosuid shared:4 - {fs} cgroup {opts}\n",
                root.join(p).to_string_lossy().replace('\\', "/").replace(' ', "\\040")
            )
        };
        let free = |cgroup: &str, mounts: &str| tightest(cgroup, mounts, cgroup_free);
        let limit = |cgroup: &str, mounts: &str| tightest(cgroup, mounts, cgroup_limit_from_above);
        let v2 = mount("/", "v2", "cgroup2", "rw,nsdelegate");
        for (rel, f, v) in [
            ("v2/user.slice/run.scope", "memory.max", "max\n"),
            ("v2/user.slice/run.scope", "memory.current", "10\n"),
            ("v2/user.slice", "memory.max", "1000\n"),
            ("v2/user.slice", "memory.current", "900\n"),
            ("v2/user.slice", "memory.stat", "active_file 5\ninactive_file 300\n"),
        ] {
            write(rel, f, v);
        }
        assert_eq!(free("0::/user.slice/run.scope\n", &v2), Some(400));
        assert_eq!(limit("0::/user.slice/run.scope\n", &v2), Some(1000));
        write("v2/user.slice", "memory.current", "600\n");
        assert_eq!(free("0::/user.slice/run.scope\n", &v2), Some(700));
        assert_eq!(limit("0::/user.slice/run.scope\n", &v2), Some(1000), "the limit depends on the usage");
        std::fs::remove_file(root.join("v2/user.slice/memory.current")).unwrap();
        assert_eq!(limit("0::/user.slice/run.scope\n", &v2), Some(1000));
        write("v2/user.slice/run.scope", "memory.max", "50\n");
        assert_eq!(
            (
                free("0::/user.slice/run.scope\n", &v2),
                free("0::/user.slice/run.scope\n", ""),
                free("4:memory:/user.slice\n", &v2)
            ),
            (Some(40), None, None)
        );
        assert_eq!(limit("0::/user.slice/run.scope\n", &v2), Some(50));
        assert_eq!(limit("0::/other.slice\n", &v2), None);

        let v1 = mount("/", "cpu,memory", "cgroup", "rw,cpu,memory");
        for (rel, f, v) in [
            ("cpu,memory/docker/abc", "memory.limit_in_bytes", "2000\n"),
            ("cpu,memory/docker/abc", "memory.usage_in_bytes", "500\n"),
            ("cpu,memory/docker", "memory.limit_in_bytes", "9223372036854771712\n"),
            ("cpu,memory/docker", "memory.usage_in_bytes", "1\n"),
        ] {
            write(rel, f, v);
        }
        assert_eq!(free("12:cpu,memory:/docker/abc\n", &v1), Some(1500));
        assert_eq!(limit("12:cpu,memory:/docker/abc\n", &v1), Some(2000));
        assert_eq!(limit("12:cpu,memory:/docker\n", &v1), None);
        assert_eq!(free("12:cpu,memory:/docker/abc\n0::/user.slice/run.scope\n", &(v1 + &v2)), Some(40));

        // A mounted v1 subtree hides the tighter group above, and `memory.stat` still names its limit.
        let hidden = mount("/p/c", "hidden", "cgroup", "rw,memory");
        write("hidden", "memory.limit_in_bytes", "9223372036854771712\n");
        write("hidden", "memory.usage_in_bytes", "1\n");
        write("hidden", "memory.stat", "cache 7\nhierarchical_memory_limit 9223372036854771712\n");
        assert_eq!(limit("4:memory:/p/c\n", &hidden), None);
        write("hidden", "memory.stat", "cache 7\nhierarchical_memory_limit 536870912\n");
        assert_eq!(limit("4:memory:/p/c\n", &hidden), Some(512 << 20));
        assert_eq!(free("4:memory:/p/c\n", &hidden), None, "what is free needs the usage of the same group");
        write("hidden", "memory.limit_in_bytes", "1000\n");
        assert_eq!(limit("4:memory:/p/c\n", &hidden), Some(1000));
        assert_eq!(free("4:memory:/p/c\n", &hidden), Some(999));

        let sub = mount("/tenant", "sub dir", "cgroup2", "rw");
        for (rel, f, v) in [
            ("sub dir/job", "memory.max", "300\n"),
            ("sub dir/job", "memory.current", "100\n"),
            ("sub dir", "memory.max", "5000\n"),
            ("sub dir", "memory.current", "0\n"),
        ] {
            write(rel, f, v);
        }
        assert_eq!(
            (free("0::/tenant/job\n", &sub), free("0::/elsewhere/job\n", &sub), free("", &sub)),
            (Some(200), None, None)
        );
        assert_eq!(limit("0::/tenant/job\n", &sub), Some(300));

        assert_eq!(
            (unescape(r"/sys/fs/cgroup/a\040b"), unescape(r"x\134y\011"), unescape(r"\400\777\08\12")),
            ("/sys/fs/cgroup/a b".into(), "x\\y\t".into(), r"\400\777\08\12".into())
        );
        assert_eq!(
            meminfo_available("MemTotal: 32000000 kB\nMemFree: 100 kB\nMemAvailable: 2000000 kB\n"),
            2_000_000 * 1024
        );
        assert_eq!(
            meminfo_available(
                "MemFree: 100 kB\nBuffers: 20 kB\nCached: 300 kB\nShmem: 50 kB\nSReclaimable: 30 kB\n"
            ),
            400 * 1024
        );
        assert_eq!(
            (meminfo_available("MemAvailable: x kB\nMemFree: 7 kB\n"), meminfo_available("")),
            (7 * 1024, 0)
        );
        assert_eq!(
            (
                stat_value("active_file 7\ninactive_file_x 1\ninactive_file 4096\n", "inactive_file"),
                stat_value("inactive_file 4096\n", "total_inactive_file")
            ),
            (Some(4096), None)
        );
        #[cfg(any(windows, target_os = "linux"))]
        assert!(host_available() > 0);
    }
}
