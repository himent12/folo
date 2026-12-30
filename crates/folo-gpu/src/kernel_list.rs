//! Recorded kernel lists (`kernels-*.list`) used by [`crate::GpuContext::precompile`] to warm pipelines.
#![cfg_attr(target_arch = "wasm32", allow(dead_code, unused_imports, unused_variables))]

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, Weak};

use crate::kernels::bounds::{MAX_INT, precompilable};
use crate::lock_unpoison;
use crate::pipeline::{KernelKey, Spec};
use crate::pipeline_cache::{checksum, decode_as, encode_as, make_folder, remove_stale_tmp, write_atomic};

/// Maximum list file size in bytes.
pub const MAX_FILE: u64 = 1 << 20;
/// Maximum kernels recorded in one list.
pub const MAX_ENTRIES: usize = 4096;
/// Maximum list files kept per folder.
pub const MAX_LISTS: usize = 64;
const MAX_NAMES: usize = 1024;

const MAGIC: &[u8; 8] = b"FOLOKLST";
const FORMAT: u32 = 1;
const PREFIX: &str = "kernels-";
const SUFFIX: &str = ".list";

fn kind_prefix(info: &wgpu::AdapterInfo, kind: &str) -> String {
    let backend = format!("{:?}", info.backend).to_ascii_lowercase();
    format!("{PREFIX}{backend}-{:04x}-{:04x}-{:016x}-", info.vendor, info.device, checksum(kind.as_bytes()))
}

pub(crate) fn path_for(dir: &Path, info: &wgpu::AdapterInfo, kind: &str, shape: &str) -> PathBuf {
    dir.join(format!("{}{:016x}{SUFFIX}", kind_prefix(info, kind), checksum(shape.as_bytes())))
}

fn list_files(dir: &Path, prefix: &str) -> Vec<(std::time::SystemTime, PathBuf)> {
    let Ok(rd) = std::fs::read_dir(dir) else { return Vec::new() };
    rd.flatten()
        .filter(|e| e.file_name().to_str().is_some_and(|n| n.starts_with(prefix) && n.ends_with(SUFFIX)))
        .filter_map(|e| Some((e.metadata().ok().filter(|m| m.is_file())?.modified().ok()?, e.path())))
        .collect()
}

pub(crate) fn neighbours(dir: &Path, info: &wgpu::AdapterInfo, kind: &str, exact: &Path) -> Vec<PathBuf> {
    let mut found: Vec<_> =
        list_files(dir, &kind_prefix(info, kind)).into_iter().filter(|(_, p)| p != exact).collect();
    found.sort_by_key(|f| std::cmp::Reverse(f.0));
    found.into_iter().map(|(_, p)| p).collect()
}

pub(crate) fn identity_for(info: &wgpu::AdapterInfo, kind: &str) -> String {
    format!(
        "folo-gpu {}; {:?} {:04x}:{:04x} {}; kernels {kind}",
        env!("CARGO_PKG_VERSION"),
        info.backend,
        info.vendor,
        info.device,
        info.name
    )
}

fn intern(name: &str) -> Option<&'static str> {
    static NAMES: Mutex<Option<HashSet<&'static str>>> = Mutex::new(None);
    let mut guard = lock_unpoison(&NAMES);
    let names = guard.get_or_insert_with(HashSet::new);
    if let Some(n) = names.get(name) {
        return Some(n);
    }
    if names.len() >= MAX_NAMES {
        return None;
    }
    let n: &'static str = Box::leak(name.to_owned().into_boxed_str());
    names.insert(n);
    Some(n)
}

fn decode_line(line: &str) -> Option<KernelKey> {
    let mut fields = line.split(' ');
    let name = fields.next()?;
    let spec = Spec::decode_fields(fields, MAX_INT, intern)?;
    let def = crate::kernels::find_def(name, &spec)?;
    precompilable(def.name, &spec).then_some(KernelKey { name: def.name, spec })
}

pub(crate) fn encode(keys: &[KernelKey], identity: &str) -> Vec<u8> {
    let budget = MAX_FILE as usize - identity.len() - 64;
    let (mut text, mut line) = (String::new(), String::new());
    for k in keys.iter().take(MAX_ENTRIES) {
        line.clear();
        line.push_str(k.name);
        line.push(' ');
        k.spec.encode_fields(&mut line);
        line.push('\n');
        if text.len() + line.len() > budget {
            break;
        }
        text.push_str(&line);
    }
    encode_as(MAGIC, FORMAT, text.as_bytes(), identity)
}

pub(crate) fn decode(file: &[u8], identity: &str) -> Option<Vec<KernelKey>> {
    let text = std::str::from_utf8(decode_as(MAGIC, FORMAT, file, identity)?).ok()?;
    let mut seen = HashSet::new();
    Some(text.lines().take(MAX_ENTRIES).filter_map(decode_line).filter(|k| seen.insert(k.clone())).collect())
}

#[cfg(test)]
pub(crate) fn decode_payload_for_test(file: &[u8], identity: &str) -> Vec<u8> {
    decode_as(MAGIC, FORMAT, file, identity).expect("a valid list").to_vec()
}

#[cfg(test)]
pub(crate) fn encode_text_for_test(text: &str, identity: &str) -> Vec<u8> {
    encode_as(MAGIC, FORMAT, text.as_bytes(), identity)
}

pub(crate) fn read(path: &Path, identity: &str) -> Vec<KernelKey> {
    remove_stale_tmp(path);
    std::fs::metadata(path)
        .ok()
        .filter(|m| m.is_file() && m.len() <= MAX_FILE)
        .and_then(|_| std::fs::read(path).ok())
        .and_then(|f| decode(&f, identity))
        .unwrap_or_default()
}

pub(crate) fn write(path: &Path, identity: &str, keys: &[KernelKey]) -> std::io::Result<()> {
    write_atomic(path, &encode(keys, identity))?;
    if let Some(dir) = path.parent() {
        prune(dir, MAX_LISTS);
    }
    Ok(())
}

fn prune(dir: &Path, keep: usize) {
    let mut lists = list_files(dir, PREFIX);
    if lists.len() <= keep {
        return;
    }
    lists.sort();
    for (_, p) in &lists[..lists.len() - keep] {
        let _ = std::fs::remove_file(p);
    }
}

pub(crate) struct Recording {
    pub tag: String,
    path: PathBuf,
    identity: String,
    state: Mutex<RecState>,
    writing: Mutex<()>,
    looked: AtomicU64,
}

#[derive(Default)]
struct RecState {
    used: Vec<KernelKey>,
    seen: HashSet<KernelKey>,
    on_disk: HashSet<KernelKey>,
    new: usize,
    changes: u64,
    retired: bool,
}

struct Open {
    recs: Vec<Weak<Recording>>,
    saver: bool,
}

static OPEN: Mutex<Open> = Mutex::new(Open { recs: Vec::new(), saver: false });

impl Open {
    fn live(&mut self) -> Vec<Arc<Recording>> {
        self.recs.retain(|w| w.strong_count() > 0);
        self.recs.iter().filter_map(Weak::upgrade).collect()
    }
}

impl Recording {
    pub fn open(tag: &str, path: PathBuf, identity: String, on_disk: &[KernelKey]) -> Arc<Self> {
        make_folder(&path);
        let rec = Arc::new(Self {
            tag: tag.to_owned(),
            path,
            identity,
            state: Mutex::new(RecState { on_disk: on_disk.iter().cloned().collect(), ..RecState::default() }),
            writing: Mutex::new(()),
            looked: AtomicU64::new(0),
        });
        let mut open = lock_unpoison(&OPEN);
        open.recs.retain(|w| w.strong_count() > 0);
        open.recs.push(Arc::downgrade(&rec));
        #[cfg(not(target_arch = "wasm32"))]
        if !open.saver {
            open.saver = spawn_saver();
        }
        rec
    }

    pub fn used(&self, key: &KernelKey) {
        let mut s = lock_unpoison(&self.state);
        if s.retired || s.used.len() >= MAX_ENTRIES || s.seen.contains(key) {
            return;
        }
        s.seen.insert(key.clone());
        s.used.push(key.clone());
        if !s.on_disk.contains(key) {
            s.new += 1;
        }
        s.changes += 1;
    }

    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    fn look(&self) {
        let n = lock_unpoison(&self.state).changes;
        if self.looked.swap(n, Ordering::Relaxed) == n {
            self.save();
        }
    }

    pub fn retire(&self) {
        self.save();
        let mut s = lock_unpoison(&self.state);
        s.retired = true;
        s.new = 0;
    }

    pub fn save(&self) {
        let _w = lock_unpoison(&self.writing);
        let keys = {
            let s = lock_unpoison(&self.state);
            if s.new == 0 {
                return;
            }
            s.used.clone()
        };
        if write(&self.path, &self.identity, &keys).is_ok() {
            let mut s = lock_unpoison(&self.state);
            s.new = s.used.len() - keys.len();
            s.on_disk = keys.into_iter().collect();
        }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    #[cfg(test)]
    pub fn keys(&self) -> Vec<KernelKey> {
        lock_unpoison(&self.state).used.clone()
    }
}

impl Drop for Recording {
    fn drop(&mut self) {
        self.save();
    }
}

pub(crate) fn save_all() {
    let open = lock_unpoison(&OPEN).live();
    for r in open {
        r.save();
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn spawn_saver() -> bool {
    let run = || loop {
        std::thread::sleep(std::time::Duration::from_millis(1000));
        let live = {
            let mut open = lock_unpoison(&OPEN);
            let live = open.live();
            if live.is_empty() {
                open.saver = false;
                return;
            }
            live
        };
        for r in &live {
            r.look();
        }
    };
    std::thread::Builder::new().name("folo-gpu-kernel-lists".into()).spawn(run).is_ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(name: &'static str, spec: Spec) -> KernelKey {
        KernelKey { name, spec }
    }

    #[test]
    fn a_late_save_never_makes_a_removed_folder_again() {
        let root = folo_test_support::TestDir::new("gpu-late-save");
        let dir = root.join("lists");
        let rec = Recording::open("late", dir.join("late.list"), "id".into(), &[]);
        assert!(dir.is_dir(), "made when the recording opens");
        std::fs::remove_dir_all(&dir).unwrap();
        rec.used(&key("unary", Spec::new().i32("OP", 1)));
        rec.retire();
        assert!(!dir.exists(), "not made again by the last save");
    }

    #[test]
    fn lists_round_trip_and_reject_changes() {
        let keys = vec![
            key("gemm", Spec::new().u32("BM", 64).bool("ACC", true).f16(true)),
            key("unary", Spec::new().i32("OP", -3).f32("ALPHA", 0.25)),
            key("bn_stats", Spec::new()),
            key("optim_many", Spec::new().u32("MODE", 1).u32("J", 7).u32("NS", 1)),
            key("coop_gemm", Spec::new().u32("TILE", 2).f16(true).coop(true)),
        ];
        let file = encode(&keys, "id a");
        assert_eq!(decode(&file, "id a").as_deref(), Some(&keys[..]));
        assert_eq!(decode(&file, "id b"), None, "another adapter, driver, version or tag");
        let mut bad = file.clone();
        let mid = bad.len() / 2;
        bad[mid] ^= 1;
        assert_eq!(decode(&bad, "id a"), None);
    }

    #[test]
    fn unusable_lines_are_skipped() {
        let text = "gemm - BM=u64\nno_such_kernel - X=u1\ngemm - 1BAD=u1\ngemm - BM=q3\ngemm x\nunary - OP=i-2\n\
                    gemm - BM=u64\noptim_many - J=u99\noptim_many - J=u3 NS=u7\noptim_many - MODE=u1 J=u3 NS=u2\n";
        let file = encode_as(MAGIC, FORMAT, text.as_bytes(), "id");
        let got = decode(&file, "id").unwrap();
        let names: Vec<String> = got.iter().map(|k| format!("{} {}", k.name, k.spec.describe())).collect();
        assert_eq!(names, ["gemm BM=64", "unary OP=-2", "optim_many MODE=1 J=3 NS=2"]);
    }

    #[test]
    fn constants_no_call_site_sets_are_skipped() {
        let text = "conv_split_finish - S=u4294967295\nconv_split_finish - S=u9\nconv_split_finish - S=u4\n\
                    unary - OP=u65537\nunary - OP=i-65537\nunary - OP=u65536\n\
                    gemm - BM=u4294967295 BN=u64\ngemm_cat - CAT=u100000\ngemm_cat - CAT=u3\n\
                    coop_gemm hc BK=u65536\nconv2d_depthwise - KH=u65536 KW=u65536\n\
                    conv2d_depthwise - KH=u5 KW=u5 SW=u1 DH=u1 DW=u1\nconv2d_depthwise_grad - KH=u9 KW=u9 MODE=u1\n\
                    ew1 - KIND=u1 RANK=u60000\nmove - EB=u0 MODE=u0 RANK=u2\nscatter - EB=u4 RANK=u8\n\
                    tal_topk - K=u65536 WG=u128\ndet_box - R=u16 K=u10 MODE=u0\n\
                    muon_gather - J=u4294967295 NESTEROV=b1\nmuon_gather - J=u17 NESTEROV=b1\n\
                    muon_gather - J=u3 NESTEROV=b1\nmuon_apply - J=u16\nmuon_dw_lmo - J=u2 NESTEROV=b1\n\
                    muon_gemm - MODE=u7\nmuon_norm -\n\
                    optim_many - J=u4294967295 NS=u1\n";
        let file = encode_as(MAGIC, FORMAT, text.as_bytes(), "id");
        let got = decode(&file, "id").unwrap();
        let names: Vec<String> = got.iter().map(|k| format!("{} {}", k.name, k.spec.describe())).collect();
        assert_eq!(
            names,
            [
                "conv_split_finish S=4",
                "unary OP=65536",
                "gemm_cat CAT=3",
                "conv2d_depthwise KH=5 KW=5 SW=1 DH=1 DW=1",
                "scatter EB=4 RANK=8",
                "det_box R=16 K=10 MODE=0",
                "muon_gather J=3 NESTEROV=1",
                "muon_apply J=16",
                "muon_dw_lmo J=2 NESTEROV=1",
                "muon_norm ",
            ]
        );
    }

    #[test]
    fn every_kernel_name_is_unique() {
        let mut names = HashSet::new();
        for d in crate::kernels::all_defs() {
            assert!(names.insert(d.name), "two kernels named {}", d.name);
        }
        for many in [
            "optim_many",
            "optim_many_hetero",
            "ema_update_many",
            "unscale_check_many",
            "unscale_check_and_norm_many",
            "norm_partials_many",
            "scale_many",
            "muon_gather",
            "muon_apply",
            "muon_dw_lmo",
        ] {
            assert!(!names.contains(many), "{many} is built per layout");
        }
        for (name, n) in [("muon_gather", 2 * 3 + 3), ("muon_apply", 3 + 2), ("muon_dw_lmo", 3 * 3 + 1)] {
            let def = crate::kernels::find_def(name, &Spec::new().u32("J", 3)).unwrap();
            assert_eq!((def.name, def.storage.len()), (name, n), "{name}: three matrices");
        }
    }

    #[test]
    fn a_retired_recording_never_writes_again() {
        let dir = folo_test_support::TestDir::new("gpu-kernel-list-retire");
        let path = dir.join(format!("{PREFIX}r{SUFFIX}"));
        let rec = Recording::open("t", path.clone(), "id".into(), &[]);
        rec.used(&key("gemm", Spec::new().u32("BM", 64)));
        rec.retire();
        assert_eq!(read(&path, "id").len(), 1, "retiring writes what the file lacks");
        std::fs::remove_file(&path).unwrap();
        rec.used(&key("unary", Spec::new().u32("OP", 1)));
        rec.save();
        drop(rec);
        assert!(!path.exists(), "a retired recording wrote its list again");
    }

    #[test]
    fn prune_keeps_the_newest_lists() {
        let dir = folo_test_support::TestDir::new("gpu-kernel-lists");
        for i in 0..5 {
            let p = dir.join(format!("{PREFIX}{i}{SUFFIX}"));
            std::fs::write(&p, b"x").unwrap();
            let t = std::time::SystemTime::UNIX_EPOCH + std::time::Duration::from_secs(1_000_000 + i);
            std::fs::File::options().write(true).open(&p).unwrap().set_modified(t).unwrap();
        }
        std::fs::write(dir.join("other.bin"), b"x").unwrap();
        prune(&dir, 3);
        let mut left: Vec<String> =
            std::fs::read_dir(&dir).unwrap().map(|e| e.unwrap().file_name().into_string().unwrap()).collect();
        left.sort();
        assert_eq!(left, ["kernels-2.list", "kernels-3.list", "kernels-4.list", "other.bin"]);
    }
}
