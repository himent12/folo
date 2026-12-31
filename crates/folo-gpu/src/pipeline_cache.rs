//! Persistent on-disk pipeline cache (`wgpu::PipelineCache`) with checksummed header and atomic writes.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, Weak};
use std::time::{Duration, SystemTime};

use crate::lock_unpoison;

static DIR: Mutex<Option<PathBuf>> = Mutex::new(None);
static OPEN: Mutex<Vec<Weak<DiskCache>>> = Mutex::new(Vec::new());

/// Cache files larger than this are neither loaded nor written.
pub const MAX_FILE: u64 = 256 << 20;
const STALE_TMP: Duration = Duration::from_secs(3600);
static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

const MAGIC: &[u8; 8] = b"FOLOPIPE";
const FORMAT: u32 = 1;
#[cfg(not(target_arch = "wasm32"))]
const QUIET: Duration = Duration::from_millis(1000);

/// Sets the folder for persistent pipeline caches (`None` disables the cache).
pub fn set_pipeline_cache_dir(dir: Option<PathBuf>) {
    *lock_unpoison(&DIR) = dir;
}

/// Returns the folder set by [`set_pipeline_cache_dir`].
pub fn pipeline_cache_dir() -> Option<PathBuf> {
    lock_unpoison(&DIR).clone()
}

/// Saves all open pipeline caches and kernel lists with unsaved compilations now. Call it before the process exits:
/// it first ends background compilation ([`GpuContext::precompile`](crate::GpuContext::precompile)), which can crash
/// the driver while the process shuts down. Kernels it had not reached compile on first use. Stop loading models and
/// starting runs before this call: background compilation they start later is not waited for.
pub fn save_pipeline_caches() {
    #[cfg(not(target_arch = "wasm32"))]
    crate::context::stop_precompile_workers();
    #[cfg(not(target_arch = "wasm32"))]
    crate::pipeline::trace::report();
    #[cfg(not(target_arch = "wasm32"))]
    crate::kernel_list::save_all();
    let open: Vec<Arc<DiskCache>> = {
        let mut v = lock_unpoison(&OPEN);
        v.retain(|w| w.strong_count() > 0);
        v.iter().filter_map(Weak::upgrade).collect()
    };
    for d in open {
        d.save();
    }
}

pub(crate) fn file_for(dir: &Path, info: &wgpu::AdapterInfo) -> Option<PathBuf> {
    wgpu::util::pipeline_cache_key(info).map(|k| dir.join(format!("{k}.bin")))
}

pub(crate) fn wanted(adapter: &wgpu::Adapter, dir: Option<&Path>) -> Option<PathBuf> {
    adapter
        .features()
        .contains(wgpu::Features::PIPELINE_CACHE)
        .then(|| file_for(dir?, &adapter.get_info()))
        .flatten()
}

fn identity(info: &wgpu::AdapterInfo) -> String {
    format!(
        "folo-gpu {}; {:?} {:04x}:{:04x} {}; driver {} {}",
        env!("CARGO_PKG_VERSION"),
        info.backend,
        info.vendor,
        info.device,
        info.name,
        info.driver,
        info.driver_info
    )
}

/// 64-bit FNV-1a checksum (8 bytes per step).
pub(crate) fn checksum(data: &[u8]) -> u64 {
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

pub(crate) fn decode<'a>(file: &'a [u8], identity: &str) -> Option<&'a [u8]> {
    decode_as(MAGIC, FORMAT, file, identity)
}

pub(crate) fn decode_as<'a>(
    magic: &[u8; 8],
    format: u32,
    file: &'a [u8],
    identity: &str,
) -> Option<&'a [u8]> {
    let mut r = file;
    let mut take = |n: usize| -> Option<&'a [u8]> {
        let (a, b) = r.split_at_checked(n)?;
        r = b;
        Some(a)
    };
    if take(8)? != magic || u32::from_le_bytes(take(4)?.try_into().ok()?) != format {
        return None;
    }
    let id_len = u32::from_le_bytes(take(4)?.try_into().ok()?) as usize;
    if take(id_len)? != identity.as_bytes() {
        return None;
    }
    let len = u64::from_le_bytes(take(8)?.try_into().ok()?);
    let sum = u64::from_le_bytes(take(8)?.try_into().ok()?);
    let payload = take(usize::try_from(len).ok()?)?;
    (r.is_empty() && checksum(payload) == sum).then_some(payload)
}

#[cfg(test)]
pub(crate) fn decode_for_test(file: &[u8]) -> bool {
    let Some(id_len) = file.get(12..16).map(|b| u32::from_le_bytes(b.try_into().expect("4 bytes")) as usize)
    else {
        return false;
    };
    let Some(id) = file.get(16..16 + id_len).and_then(|b| std::str::from_utf8(b).ok()) else { return false };
    decode(file, id).is_some()
}

pub(crate) fn encode(payload: &[u8], identity: &str) -> Vec<u8> {
    encode_as(MAGIC, FORMAT, payload, identity)
}

pub(crate) fn encode_as(magic: &[u8; 8], format: u32, payload: &[u8], identity: &str) -> Vec<u8> {
    let mut out = Vec::with_capacity(payload.len() + identity.len() + 32);
    out.extend_from_slice(magic);
    out.extend_from_slice(&format.to_le_bytes());
    out.extend_from_slice(&(identity.len() as u32).to_le_bytes());
    out.extend_from_slice(identity.as_bytes());
    out.extend_from_slice(&(payload.len() as u64).to_le_bytes());
    out.extend_from_slice(&checksum(payload).to_le_bytes());
    out.extend_from_slice(payload);
    out
}

pub(crate) fn write_atomic(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let dir = path.parent().unwrap_or(Path::new("."));
    let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let n = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp = dir.join(format!(".{name}.{}-{n}.tmp", std::process::id()));
    std::fs::write(&tmp, bytes).and_then(|_| std::fs::rename(&tmp, path)).inspect_err(|_| {
        let _ = std::fs::remove_file(&tmp);
    })
}

pub(crate) fn make_folder(path: &Path) {
    if let Some(dir) = path.parent() {
        let _ = std::fs::create_dir_all(dir);
    }
}

fn is_tmp_of(name: &str, file: &str) -> bool {
    let digits = |n: &str| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit());
    name.strip_prefix('.')
        .and_then(|n| n.strip_prefix(file))
        .and_then(|n| n.strip_prefix('.'))
        .and_then(|n| n.strip_suffix(".tmp"))
        .and_then(|n| n.split_once('-'))
        .is_some_and(|(pid, n)| digits(pid) && digits(n))
}

pub(crate) fn remove_stale_tmp(path: &Path) {
    let (Some(dir), Some(file)) = (path.parent(), path.file_name().and_then(|n| n.to_str())) else { return };
    let Ok(rd) = std::fs::read_dir(dir) else { return };
    let now = SystemTime::now();
    for e in rd.flatten() {
        if !e.file_name().to_str().is_some_and(|n| is_tmp_of(n, file)) {
            continue;
        }
        let stale = e
            .metadata()
            .ok()
            .filter(|m| m.is_file())
            .and_then(|m| m.modified().ok())
            .and_then(|t| now.duration_since(t).ok())
            .is_some_and(|age| age > STALE_TMP);
        if stale {
            let _ = std::fs::remove_file(e.path());
        }
    }
}

pub(crate) struct DiskCache {
    pub cache: wgpu::PipelineCache,
    path: PathBuf,
    identity: String,
    pub loaded: bool,
    compiled: AtomicU64,
    saved: AtomicU64,
    writing: Mutex<()>,
}

impl DiskCache {
    pub fn open(device: &wgpu::Device, info: &wgpu::AdapterInfo, path: PathBuf) -> Arc<Self> {
        make_folder(&path);
        remove_stale_tmp(&path);
        let identity = identity(info);
        let file = std::fs::metadata(&path)
            .ok()
            .filter(|m| m.len() <= MAX_FILE)
            .and_then(|_| std::fs::read(&path).ok());
        let data = file.as_deref().and_then(|f| decode(f, &identity));
        // SAFETY: `data` passed FOLO's adapter/version identity and checksum checks, and wgpu re-validates with `fallback: true`.
        let cache = unsafe {
            device.create_pipeline_cache(&wgpu::PipelineCacheDescriptor {
                label: Some("folo-gpu pipeline cache"),
                data,
                fallback: true,
            })
        };
        let disk = Arc::new(Self {
            cache,
            path,
            identity,
            loaded: data.is_some(),
            compiled: AtomicU64::new(0),
            saved: AtomicU64::new(0),
            writing: Mutex::new(()),
        });
        {
            let mut open = lock_unpoison(&OPEN);
            open.retain(|w| w.strong_count() > 0);
            open.push(Arc::downgrade(&disk));
        }
        #[cfg(not(target_arch = "wasm32"))]
        spawn_saver(Arc::downgrade(&disk));
        disk
    }

    pub fn compiled(&self) {
        self.compiled.fetch_add(1, Ordering::Relaxed);
    }

    pub fn save(&self) {
        let _w = lock_unpoison(&self.writing);
        let n = self.compiled.load(Ordering::Relaxed);
        if n == self.saved.load(Ordering::Relaxed) {
            return;
        }
        let Some(data) = self.cache.get_data() else { return };
        let file = encode(&data, &self.identity);
        if file.len() as u64 > MAX_FILE || write_atomic(&self.path, &file).is_ok() {
            self.saved.store(n, Ordering::Relaxed);
        }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for DiskCache {
    fn drop(&mut self) {
        self.save();
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn spawn_saver(disk: Weak<DiskCache>) {
    let _ = std::thread::Builder::new().name("folo-gpu-pipeline-cache".into()).spawn(move || {
        let mut seen = 0;
        loop {
            std::thread::sleep(QUIET);
            let Some(d) = disk.upgrade() else { return };
            let n = d.compiled.load(Ordering::Relaxed);
            if n == seen && n != d.saved.load(Ordering::Relaxed) {
                d.save();
            }
            seen = n;
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn header_round_trips_and_rejects_changes() {
        let payload: Vec<u8> = (0..1000u32).map(|i| (i * 7) as u8).collect();
        let file = encode(&payload, "id a");
        assert_eq!(decode(&file, "id a"), Some(&payload[..]));
        assert_eq!(decode(&file, "id b"), None);
        for n in 0..file.len() {
            assert_eq!(decode(&file[..n], "id a"), None, "truncated to {n}");
        }
        for i in [0, 9, 13, 20, 30, file.len() / 2, file.len() - 1] {
            let mut bad = file.clone();
            bad[i] ^= 1;
            assert_eq!(decode(&bad, "id a"), None, "bit flipped at {i}");
        }
        let mut longer = file.clone();
        longer.push(0);
        assert_eq!(decode(&longer, "id a"), None);
    }

    #[test]
    fn temporary_file_names() {
        let file = "wgpu_pipeline_cache_vulkan_10de_2702.bin";
        assert!(is_tmp_of(&format!(".{file}.1234-0.tmp"), file));
        assert!(is_tmp_of(&format!(".{file}.1-56.tmp"), file));
        for other in [
            format!("{file}.1234-0.tmp"),
            format!(".{file}.1234.tmp"),
            format!(".{file}.x-0.tmp"),
            format!(".{file}.1-0.tmp.keep"),
            ".other.bin.1-0.tmp".to_string(),
            "notes.tmp".to_string(),
        ] {
            assert!(!is_tmp_of(&other, file), "{other}");
        }
    }
}
