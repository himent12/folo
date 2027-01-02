//! Disk dataset [`Index`] and [`Fingerprint`] built via `folo-data`, plus thumbnail caching.

use std::collections::HashSet;
use std::path::{Component, Path, PathBuf};
use std::sync::OnceLock;

use axum::http::StatusCode;
use folo_api::{
    BBox, DatasetFormat, DatasetIssue, DatasetStats, Histogram, ImageInfo, ImagePage, IssueSeverity, Split,
    Splits,
};
use rayon::ThreadPool;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::error::{Error, Result};
use crate::store::{ImageData, ImageQuery, IssueQuery};
#[cfg(test)]
use crate::util::STORE_RETRY;
use crate::util::{delegate_methods, fnv1a, mtime_nanos};

pub mod links;

use folo_data::paths::relative_to;
pub use folo_data::paths::{lexical, normalize as absolute};
pub use links::{coco_dangling_annotation_links, dangling_link_message, enrich_dangling_symlinks};

/// Most classes a dataset may have.
pub const MAX_CLASSES: usize = 4096;

/// Bumped whenever the cached [`Index`] layout or its derivation changes, so old caches are rebuilt.
pub const INDEX_VERSION: u32 = 9;

/// Summary of every file under a dataset's folders (count, total bytes, and FNV-1a hash of paths/sizes/mtimes).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Fingerprint {
    /// Files seen.
    pub files: u64,
    /// Their total size in bytes.
    pub bytes: u64,
    /// FNV-1a over `(path, size, mtime)` of each file, in sorted path order (hex).
    pub hash: String,
}

impl Fingerprint {
    /// Walks `dirs` recursively (skipping `exclude` and atomic temp files) to compute a [`Fingerprint`].
    pub fn of(dirs: &[PathBuf], exclude: &[PathBuf]) -> Fingerprint {
        Fingerprint::on(dirs, exclude, None, PROBE_BATCH)
    }

    /// [`Fingerprint::of`] on the threads of `pool` (`None` for [`probe_pool`]'s), `batch` entries at a time. Neither
    /// changes the result.
    fn on(dirs: &[PathBuf], exclude: &[PathBuf], pool: Option<&ThreadPool>, batch: usize) -> Fingerprint {
        let visited = HashSet::new();
        let mut w = Walk { exclude, pool, batch, visited, hash: FNV_OFFSET, files: 0, bytes: 0 };
        for dir in dirs {
            if !links::guard_allows_probe(dir) {
                continue;
            }
            w.feed(dir.to_string_lossy().as_bytes());
            w.feed(&[u8::from(dir.exists())]);
            w.visited.clear();
            w.visit(dir, dir, Probe::of(dir, exclude));
        }
        Fingerprint { files: w.files, bytes: w.bytes, hash: format!("{:016x}", w.hash) }
    }
}

const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;

/// Folders with fewer entries than this are read on the calling thread.
const PROBE_PAR_MIN: usize = 64;

/// Entries of one folder probed at a time, so that a huge folder's metadata is never in memory all at once.
const PROBE_BATCH: usize = 4096;

/// Most threads that read file metadata. More were hardly faster on a 28-thread PC, and 8 took 1.6 times as long.
const PROBE_THREADS: usize = 16;

/// The threads that read file metadata, started by the first large folder. They are not the global rayon pool's: a
/// page of images must not wait behind CPU inference or the indexing of other datasets. `None` (read on the calling
/// thread) when the system gives no threads.
fn probe_pool() -> Option<&'static ThreadPool> {
    static POOL: OnceLock<Option<ThreadPool>> = OnceLock::new();
    POOL.get_or_init(|| {
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get().min(PROBE_THREADS));
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .thread_name(|i| format!("folo-probe-{i}"))
            .build()
            .inspect_err(|e| tracing::warn!("no threads to check datasets with, so checks are slower: {e}"))
            .ok()
    })
    .as_ref()
}

/// What a [`Walk`] needs from the file system about one path.
enum Probe {
    /// Excluded, or refused by the read guard: leaves no trace in the hash.
    Skipped,
    Dir,
    File {
        len: u64,
        mtime: u128,
    },
    /// Neither a file nor a folder (a socket, a device).
    Other,
    /// Its metadata cannot be read (a dangling link).
    Unreadable,
}

impl Probe {
    fn of(p: &Path, exclude: &[PathBuf]) -> Probe {
        if excluded(p, exclude) || !links::guard_allows_probe(p) {
            return Probe::Skipped;
        }
        match std::fs::metadata(p) {
            Ok(md) if md.is_dir() => Probe::Dir,
            Ok(md) if md.is_file() => Probe::File { len: md.len(), mtime: mtime_nanos(&md) },
            Ok(_) => Probe::Other,
            Err(_) => Probe::Unreadable,
        }
    }
}

/// A [`Fingerprint`] being taken. Paths are hashed in sorted order, whatever order their probes finish in.
struct Walk<'a> {
    exclude: &'a [PathBuf],
    pool: Option<&'a ThreadPool>,
    batch: usize,
    /// Folders seen below the current root, so that a link back up ends the walk.
    visited: HashSet<PathBuf>,
    hash: u64,
    files: u64,
    bytes: u64,
}

impl Walk<'_> {
    fn feed(&mut self, data: &[u8]) {
        for &b in data {
            self.hash = (self.hash ^ b as u64).wrapping_mul(0x0000_0100_0000_01b3);
        }
    }

    /// Probes `paths` (entries of one folder), in their order. This is nearly all of a fingerprint's time: one or two
    /// system calls per file.
    fn probe_all(&self, paths: &[PathBuf]) -> Vec<Probe> {
        let exclude = self.exclude;
        if paths.len() >= PROBE_PAR_MIN
            && let Some(pool) = self.pool.or(probe_pool())
        {
            return pool.install(|| {
                paths.par_iter().with_min_len(PROBE_PAR_MIN / 4).map(|p| Probe::of(p, exclude)).collect()
            });
        }
        paths.iter().map(|p| Probe::of(p, exclude)).collect()
    }

    /// Feeds `cur` and everything below it to the hash.
    fn visit(&mut self, root: &Path, cur: &Path, probe: Probe) {
        let rel = cur.strip_prefix(root).unwrap_or(cur).to_string_lossy();
        match probe {
            Probe::Skipped | Probe::Other => {}
            Probe::Dir => {
                self.feed(rel.as_bytes());
                self.feed(b"/");
                if std::fs::canonicalize(cur).is_ok_and(|c| !self.visited.insert(c)) {
                    return;
                }
                let Ok(rd) = std::fs::read_dir(cur) else { return };
                let mut children: Vec<PathBuf> = rd.flatten().map(|e| e.path()).collect();
                children.sort_by(|a, b| a.file_name().cmp(&b.file_name()));
                for batch in children.chunks(self.batch) {
                    for (child, probe) in batch.iter().zip(self.probe_all(batch)) {
                        self.visit(root, child, probe);
                    }
                }
            }
            Probe::File { len, mtime } => {
                self.feed(rel.as_bytes());
                self.feed(&len.to_le_bytes());
                self.feed(&mtime.to_le_bytes());
                self.files += 1;
                self.bytes += len;
            }
            Probe::Unreadable => {
                self.feed(rel.as_bytes());
                self.feed(b"!");
                self.feed(&[u8::from(std::fs::symlink_metadata(cur).is_ok())]);
                if let Ok(target) = std::fs::read_link(cur) {
                    self.feed(target.to_string_lossy().as_bytes());
                }
                self.feed(b"\0");
            }
        }
    }
}

fn excluded(p: &Path, exclude: &[PathBuf]) -> bool {
    let p = lexical(p);
    exclude.iter().any(|x| {
        if p.starts_with(x) {
            return true;
        }
        let (Some(dir), Some(name)) = (x.parent(), x.file_name()) else { return false };
        let prefix = format!(".{}.", name.to_string_lossy());
        p.parent() == Some(dir)
            && p.file_name()
                .map(|n| n.to_string_lossy())
                .is_some_and(|n| n.starts_with(&prefix) && n.ends_with(".tmp"))
    })
}

/// One image of an [`Index`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct IndexImage {
    /// Path relative to [`Index::root`] with `/` separators (or absolute if outside).
    pub file: String,
    /// Split.
    pub split: Split,
    /// Width in pixels (after EXIF orientation).
    pub width: u32,
    /// Height in pixels.
    pub height: u32,
    /// Ground truth in pixel `xyxy`.
    pub boxes: Vec<BBox>,
}

/// Everything the API serves about a dataset, built once with `folo-data`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Index {
    /// [`INDEX_VERSION`] when built.
    pub version: u32,
    /// The files the index was built from.
    pub fingerprint: Fingerprint,
    /// The folders the fingerprint covers.
    pub watched: Vec<PathBuf>,
    /// Paths the fingerprint skips.
    pub excluded: Vec<PathBuf>,
    /// The registered folder (or the folder of a registered file).
    pub base: PathBuf,
    /// The dataset root as `folo-data` resolves it; image and issue paths are relative to it.
    pub root: PathBuf,
    /// Format that was read.
    pub format: DatasetFormat,
    /// Class names.
    pub classes: Vec<String>,
    /// Images per split.
    pub splits: Splits,
    /// Label statistics.
    pub stats: DatasetStats,
    /// Images in split order, then path order; the image id is the position.
    pub images: Vec<IndexImage>,
    /// What `folo dataset check --headers-only` finds, files relative to `root`.
    pub issues: Vec<DatasetIssue>,
}

use crate::runs::data_format;
use crate::world::from_data_split as api_split;

/// The API stats object of `folo-data` statistics.
pub fn api_stats(s: folo_data::DatasetStats) -> DatasetStats {
    let hist = |h: folo_data::Histogram| Histogram { edges: h.edges, counts: h.counts };
    DatasetStats {
        boxes: s.boxes,
        empty_images: s.empty_images,
        broken_labels: s.broken_labels,
        class_counts: s.class_counts,
        box_size_hist: hist(s.box_size_hist),
        boxes_per_image_hist: hist(s.boxes_per_image_hist),
    }
}

/// Maps a `folo-data` error on dataset `path` to the API's error codes.
pub fn data_error(e: folo_data::DataError, path: &str) -> Error {
    use folo_data::DataError;
    match e {
        DataError::Io { source, .. } if source.kind() == std::io::ErrorKind::NotFound => {
            let path = folo_data::paths::shown(path);
            Error::new(StatusCode::NOT_FOUND, "path_not_found", format!("'{path}' does not exist")).hint(
                "pass the dataset root: the folder holding data.yaml, images/ + labels/, annotations/, or Annotations/ + JPEGImages/",
            )
        }
        DataError::Format(m) if m.starts_with(folo_data::UNDETECTED) => {
            if let Some(below) = dataset_below(Path::new(path), DIAGNOSE_ENTRIES) {
                let (shown, below) = (folo_data::paths::shown(path), folo_data::paths::shown(below));
                return Error::new(
                    StatusCode::BAD_REQUEST,
                    "unknown_format",
                    format!("'{shown}' is not a dataset folder, but '{below}' inside it holds a dataset"),
                )
                .hint(format!(
                    "register '{below}': the folder holding data.yaml, images/ + labels/, annotations/, or Annotations/ + JPEGImages/"
                ));
            }
            match images_under(Path::new(path), DIAGNOSE_ENTRIES) {
                0 => Error::new(StatusCode::BAD_REQUEST, "unknown_format", m),
                n => {
                    let (path, s) = (folo_data::paths::shown(path), if n == 1 { "" } else { "s" });
                    Error::new(
                        StatusCode::BAD_REQUEST,
                        "unknown_format",
                        format!("'{path}' has {n} image{s} but no labels"),
                    )
                    .hint(
                        "label them first (FOLO Studio: Datasets, Label images), or add YOLO labels/, COCO \
                         annotations/ JSON, or Pascal VOC Annotations/ XML",
                    )
                }
            }
        }
        DataError::Format(m) => Error::invalid_dataset(m),
        DataError::Unfinished(_) => Error::new(StatusCode::BAD_REQUEST, "dataset_unfinished", e.to_string())
            .hint(folo_data::unfinished::HINT),
        DataError::Config(m) => Error::invalid_body(m),
        e => Error::internal(e.to_string()),
    }
}

pub(crate) const DIAGNOSE_ENTRIES: usize = 20_000;

pub(crate) fn dataset_below(dir: &Path, mut budget: usize) -> Option<PathBuf> {
    fn folders(dir: &Path, budget: &mut usize) -> Vec<PathBuf> {
        if folo_data::guard::check(dir).is_err() {
            return Vec::new();
        }
        let Ok(entries) = std::fs::read_dir(dir) else { return Vec::new() };
        let mut dirs = Vec::new();
        for e in entries {
            if *budget == 0 || dirs.len() == 64 {
                break;
            }
            *budget -= 1;
            if let Ok(e) = e
                && e.path().is_dir()
            {
                dirs.push(e.path());
            }
        }
        dirs.sort();
        dirs
    }
    let first = folders(dir, &mut budget);
    first.iter().find(|d| looks_like_dataset(d, &mut budget)).cloned().or_else(|| {
        first
            .iter()
            .find_map(|d| folders(d, &mut budget).into_iter().find(|d| looks_like_dataset(d, &mut budget)))
    })
}

fn looks_like_dataset(dir: &Path, budget: &mut usize) -> bool {
    let mut charge = |n: usize| -> bool {
        let ok = *budget >= n;
        *budget = budget.saturating_sub(n);
        ok
    };
    if folo_data::guard::check(dir).is_err() {
        return false;
    }
    let named = ["data.yaml", "data.yml", "dataset.yaml", "dataset.yml"].map(|n| dir.join(n));
    let splits = ["train", "valid", "val", "test"];
    if !charge(named.len() + 6 + 2 * splits.len()) {
        return false;
    }
    if named.iter().any(|p| p.is_file())
        || (dir.join("images").is_dir() && dir.join("labels").is_dir())
        || ((dir.join("Annotations").is_dir() || dir.join("annotations").is_dir())
            && (dir.join("JPEGImages").is_dir() || dir.join("jpegimages").is_dir()))
        || splits.iter().any(|s| dir.join(s).join("images").is_dir())
        || splits.iter().any(|s| dir.join(s).join("_annotations.coco.json").is_file())
    {
        return true;
    }
    let ext = |p: &Path, want: &[&str]| {
        p.extension().and_then(|e| e.to_str()).is_some_and(|e| want.iter().any(|w| e.eq_ignore_ascii_case(w)))
    };
    let name = |p: &Path| p.file_name().and_then(|n| n.to_str()).unwrap_or("").to_ascii_lowercase();
    let annotations = dir.join("annotations");
    let listed =
        folo_data::guard::check(&annotations).ok().and_then(|()| std::fs::read_dir(&annotations).ok());
    for e in listed.into_iter().flatten() {
        if !charge(1) {
            return false;
        }
        let Ok(e) = e else { continue };
        let (p, n) = (e.path(), name(&e.path()));
        if ext(&p, &["json"])
            && !n.starts_with("captions")
            && !n.starts_with("person_keypoints")
            && p.is_file()
        {
            return true;
        }
    }
    for e in std::fs::read_dir(dir).into_iter().flatten() {
        if !charge(1) {
            return false;
        }
        let Ok(e) = e else { continue };
        let (p, n) = (e.path(), name(&e.path()));
        let coco = ext(&p, &["json"])
            && (n.contains("coco") || n.starts_with("instances") || n.contains("annotations"));
        if (coco && p.is_file()) || (ext(&p, &["yaml", "yml"]) && yaml_has_train(&p)) {
            return true;
        }
    }
    false
}

fn yaml_has_train(p: &Path) -> bool {
    use std::io::Read;
    let regular = |m: std::io::Result<std::fs::Metadata>| m.is_ok_and(|m| m.is_file());
    if !regular(std::fs::metadata(p)) || folo_data::guard::check(p).is_err() {
        return false;
    }
    let Ok(file) = open_without_waiting(p) else { return false };
    let mut head = String::new();
    regular(file.metadata())
        && file.take(64 << 10).read_to_string(&mut head).is_ok()
        && head.lines().any(|l| l.trim_start_matches('\u{feff}').starts_with("train:"))
}

#[cfg(unix)]
const O_NONBLOCK: Option<i32> = if cfg!(any(
    target_vendor = "apple",
    target_os = "freebsd",
    target_os = "openbsd",
    target_os = "netbsd",
    target_os = "dragonfly"
)) {
    Some(0x4)
} else if cfg!(any(target_os = "solaris", target_os = "illumos")) {
    Some(0x80)
} else if cfg!(any(target_os = "linux", target_os = "android")) {
    if cfg!(any(
        target_arch = "mips",
        target_arch = "mips64",
        target_arch = "mips32r6",
        target_arch = "mips64r6"
    )) {
        Some(0x80)
    } else if cfg!(any(target_arch = "sparc", target_arch = "sparc64")) {
        Some(0x4000)
    } else {
        Some(0o4000)
    }
} else {
    None
};

fn open_without_waiting(p: &Path) -> std::io::Result<std::fs::File> {
    let mut open = std::fs::OpenOptions::new();
    open.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        let flag = O_NONBLOCK.ok_or_else(|| {
            std::io::Error::new(std::io::ErrorKind::Unsupported, "O_NONBLOCK is not known here")
        })?;
        open.custom_flags(flag);
    }
    open.open(p)
}

fn images_under(dir: &Path, budget: usize) -> usize {
    walkdir::WalkDir::new(dir)
        .max_depth(4)
        .into_iter()
        .take(budget)
        .filter_map(std::result::Result::ok)
        .filter(|e| e.file_type().is_file() && folo_data::is_image_path(e.path()))
        .count()
}

/// Checks that `path` exists and looks like a dataset without walking it.
pub fn preflight(path: &str, format: DatasetFormat) -> Result<()> {
    let p = resolve_input_path(path);
    if !p.exists() {
        return Err(data_error(
            folo_data::DataError::Io { path: p, source: std::io::ErrorKind::NotFound.into() },
            path,
        ));
    }
    folo_data::detect_format(&p, data_format(format)).map(|_| ()).map_err(|e| data_error(e, path))
}

/// Cleans surrounding whitespace/quotes from a requested dataset path and requires it to be absolute.
pub fn requested_path(raw: &str) -> Result<String> {
    let t = raw.trim();
    let t = ['"', '\''].iter().find_map(|&q| t.strip_prefix(q)?.strip_suffix(q)).unwrap_or(t).trim();
    if t.is_empty() {
        return Err(Error::invalid_body("path must not be empty"));
    }
    if !Path::new(t).is_absolute() {
        let example = if cfg!(windows) { "C:/data/my-dataset" } else { "/data/my-dataset" };
        return Err(Error::invalid_body(format!("'{t}' is not a full path")).hint(format!(
            "use the folder's full path on the machine running folo serve, such as {example}"
        )));
    }
    Ok(t.to_string())
}

/// Derives a default dataset name from `path`, suffixing `-2`, `-3`, ... while `taken` returns true.
pub fn default_name(path: &Path, taken: impl Fn(&str) -> bool) -> String {
    let name = |p: Option<&Path>| p.and_then(Path::file_name).map(|n| n.to_string_lossy().into_owned());
    let base = if path.is_file() {
        let dir = path.parent();
        let yaml =
            path.extension().is_some_and(|e| e.eq_ignore_ascii_case("yaml") || e.eq_ignore_ascii_case("yml"));
        match name(dir) {
            Some(d) if yaml => Some(d),
            Some(d) if d.eq_ignore_ascii_case("annotations") => name(dir.and_then(Path::parent)),
            _ => path.file_stem().map(|n| n.to_string_lossy().into_owned()),
        }
    } else {
        name(Some(path))
    };
    free_name(base.filter(|b| !b.trim().is_empty()).unwrap_or_else(|| "dataset".into()), taken)
}

/// Returns `base`, or the first `base-2`, `base-3`, ... not claimed by `taken`.
pub fn free_name(base: String, taken: impl Fn(&str) -> bool) -> String {
    if !taken(&base) {
        return base;
    }
    (2..).map(|n| format!("{base}-{n}")).find(|n| !taken(n)).expect("some number is free")
}

fn push_parent(out: &mut PathBuf) {
    #[cfg(unix)]
    if !out.as_os_str().is_empty()
        && !matches!(out.components().next_back(), Some(Component::ParentDir))
        && let Ok(canon) = std::fs::canonicalize(&*out)
    {
        *out = canon;
    }
    match out.components().next_back() {
        Some(Component::Normal(_)) => {
            let _ = out.pop();
        }
        Some(Component::RootDir | Component::Prefix(_)) => {}
        None | Some(Component::ParentDir | Component::CurDir) => out.push(".."),
    }
}

fn resolve_dotdot(p: &Path) -> PathBuf {
    if !p
        .components()
        .any(|c| matches!(c, Component::ParentDir) || matches!(c, Component::Normal(s) if s == ".."))
    {
        return lexical(p);
    }
    let mut out = PathBuf::new();
    for c in p.components() {
        match c {
            Component::CurDir => {}
            Component::Normal(s) if s == "." => {}
            Component::ParentDir => push_parent(&mut out),
            Component::Normal(s) if s == ".." => push_parent(&mut out),
            other => out.push(other),
        }
    }
    out
}

pub(crate) fn resolve_abs(p: &Path) -> PathBuf {
    resolve_dotdot(&std::path::absolute(p).unwrap_or_else(|_| p.to_path_buf()))
}

pub(crate) fn resolve_input_path(path: &str) -> PathBuf {
    resolve_abs(Path::new(path))
}

fn add_watch_dir(dirs: &mut Vec<PathBuf>, d: PathBuf) {
    if dirs.iter().any(|w| d.starts_with(w)) {
        return;
    }
    dirs.retain(|w| !w.starts_with(&d));
    dirs.push(d);
}

fn watch_dirs(input_path: &Path, base: &Path, ds: &folo_data::LoadedDataset) -> Vec<PathBuf> {
    let mut dirs = vec![base.to_path_buf()];
    add_watch_dir(&mut dirs, resolve_dotdot(&ds.root));
    for abs in
        ds.sources.iter().map(|s| resolve_dotdot(s)).chain(
            links::diagnostic_watch_paths(input_path, &ds.root, ds.format).iter().map(|s| resolve_abs(s)),
        )
    {
        if links::guard_allows_probe(&abs) {
            add_watch_dir(&mut dirs, abs);
        }
    }
    dirs.sort();
    dirs
}

/// Returns the canonical paths that the dataset at `path` reads its images and labels from.
pub fn reads(path: &str, format: DatasetFormat) -> std::result::Result<Vec<PathBuf>, String> {
    let p = resolve_input_path(path);
    let base = if p.is_file() { p.parent().unwrap_or(&p).to_path_buf() } else { p.clone() };
    let opts = folo_data::OpenOptions { format: data_format(format), verify_images: false };
    let ds = folo_data::open_with(&p, &opts).map_err(|e| e.to_string())?;
    let mut out = Vec::new();
    for s in [base, ds.root].into_iter().chain(ds.sources) {
        let s = resolve_dotdot(&s);
        out.push(resolved(&s).map_err(|e| format!("{}: {e}", folo_data::paths::shown(&s)))?);
    }
    out.sort();
    out.dedup();
    Ok(out)
}

fn resolved(p: &Path) -> std::io::Result<PathBuf> {
    let (mut at, mut rest) = (p, Vec::new());
    loop {
        match std::fs::canonicalize(at) {
            Ok(c) => {
                if rest.is_empty() && c.is_dir() {
                    std::fs::read_dir(&c)?;
                }
                return Ok(rest.iter().rev().fold(c, |c, r| c.join(r)));
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => match (at.file_name(), at.parent()) {
                (Some(name), Some(parent)) => {
                    rest.push(name);
                    at = parent;
                }
                _ => return Err(e),
            },
            Err(e) => return Err(e),
        }
    }
}

impl Index {
    /// Builds an [`Index`] for the dataset at `path` using `folo-data`.
    pub fn build(path: &str, format: DatasetFormat, exclude: &[PathBuf]) -> Result<Index> {
        let excluded: Vec<PathBuf> = exclude.iter().map(|x| absolute(x)).collect();
        let p = resolve_input_path(path);
        preflight(path, format)?;
        let base = if p.is_file() { p.parent().unwrap_or(&p).to_path_buf() } else { p.clone() };
        let opts = folo_data::OpenOptions { format: data_format(format), verify_images: true };
        let check_opts = folo_data::check::CheckOptions { format: data_format(format), decode: false };
        let (mut watched, mut attempt) = (vec![base.clone()], 0);
        let (ds, report, fingerprint) = loop {
            let fingerprint = Fingerprint::of(&watched, &excluded);
            let ds = folo_data::open_with(&p, &opts).map_err(|e| data_error(e, path))?;
            let now = watch_dirs(&p, &base, &ds);
            attempt += 1;
            if now == watched || attempt == 3 {
                let mut report = folo_data::check::check(&p, &check_opts).map_err(|e| data_error(e, path))?;
                links::enrich_dangling_symlinks(&p, &mut report);
                watched = now;
                break (ds, report, fingerprint);
            }
            watched = now;
        };
        if ds.classes.len() > MAX_CLASSES {
            return Err(Error::new(
                StatusCode::BAD_REQUEST,
                "invalid_dataset",
                format!("the dataset has {} classes; at most {MAX_CLASSES} are supported", ds.classes.len()),
            ));
        }
        let root = resolve_abs(&ds.root);
        let issues = report
            .issues
            .iter()
            .map(|i| DatasetIssue {
                kind: i.kind.as_str().to_string(),
                severity: match i.severity() {
                    folo_data::check::Severity::Error => IssueSeverity::Error,
                    folo_data::check::Severity::Warning => IssueSeverity::Warning,
                    folo_data::check::Severity::Info => IssueSeverity::Info,
                },
                file: relative_to(&resolve_abs(&i.file), &root),
                line: i.line.map(|l| l.min(u32::MAX as usize) as u32),
                message: i.message.clone(),
                fix: i.fix.clone(),
            })
            .collect();
        let stats = api_stats(ds.stats());
        let [train, val, test] = ds.split_sizes();
        let mut images = Vec::with_capacity(train + val + test);
        for split in folo_data::Split::ALL {
            for e in ds.split(split).entries() {
                let (w, h) = e.size.unwrap_or_else(|| folo_data::probe_size(&e.image).unwrap_or((0, 0)));
                let file = relative_to(&resolve_abs(&e.image), &root);
                let boxes = e
                    .boxes
                    .iter()
                    .map(|b| {
                        let [x1, y1, x2, y2] = b.clipped().pixel_xyxy(w, h);
                        BBox { class: b.class, x1, y1, x2, y2 }
                    })
                    .collect();
                images.push(IndexImage { file, split: api_split(split), width: w, height: h, boxes });
            }
        }
        let format = match ds.format {
            folo_data::Format::Coco => DatasetFormat::Coco,
            folo_data::Format::Voc => DatasetFormat::Auto,
            _ => DatasetFormat::Yolo,
        };
        Ok(Index {
            version: INDEX_VERSION,
            fingerprint,
            watched,
            excluded,
            base,
            root,
            format,
            classes: ds.classes,
            splits: Splits { train: train as u64, val: val as u64, test: test as u64 },
            stats,
            images,
            issues,
        })
    }

    delegate_methods! {
        /// A page of issues.
        pub fn list_issues(&self, q: &IssueQuery) -> folo_api::IssuePage => q.page(self.issues.iter());
        /// True when the files under the watched folders match the fingerprint this index was built from.
        pub fn is_fresh(&self) -> bool => self.version == INDEX_VERSION && Fingerprint::of(&self.watched, &self.excluded) == self.fingerprint;
        /// The file of an image.
        pub fn image_path(&self, image_id: &str) -> Result<PathBuf> => { let im = self.at(image_id)?; Ok(if Path::new(&im.file).is_absolute() { PathBuf::from(&im.file) } else { self.root.join(&im.file) }) };
        /// Size and ground truth of an image.
        pub fn truth(&self, image_id: &str) -> Result<(u32, u32, Vec<BBox>)> => { let im = self.at(image_id)?; Ok((im.width, im.height, im.boxes.clone())) };
    }

    fn at(&self, image_id: &str) -> Result<&IndexImage> {
        image_id
            .parse::<usize>()
            .ok()
            .filter(|i| i.to_string() == image_id)
            .and_then(|i| self.images.get(i))
            .ok_or_else(|| Error::not_found("image", image_id))
    }

    fn split_slice(&self, split: Split) -> Option<(usize, &[IndexImage])> {
        let train = usize::try_from(self.splits.train).ok()?;
        let val = usize::try_from(self.splits.val).ok()?;
        let test = usize::try_from(self.splits.test).ok()?;
        if train.checked_add(val)?.checked_add(test)? != self.images.len() {
            return None;
        }
        let (start, len) = match split {
            Split::Train => (0, train),
            Split::Val => (train, val),
            Split::Test => (train + val, test),
        };
        let slice = self.images.get(start..start + len)?;
        if slice.first().is_some_and(|im| im.split != split)
            || slice.last().is_some_and(|im| im.split != split)
        {
            return None;
        }
        Some((start, slice))
    }

    /// Returns a page of images, slicing contiguously when split layout allows.
    pub fn list_images(&self, q: &ImageQuery) -> ImagePage {
        let to_info = |id: usize, im: &IndexImage| ImageInfo {
            id: id.to_string(),
            file: im.file.clone(),
            split: im.split,
            width: im.width,
            height: im.height,
            boxes: im.boxes.clone(),
        };
        let (base, slice, split_filter) = match q.split {
            None => (0, self.images.as_slice(), None),
            Some(split) => match self.split_slice(split) {
                Some((base, sl)) => (base, sl, None),
                None => (0, self.images.as_slice(), Some(split)),
            },
        };
        if split_filter.is_none() && q.class.is_none() {
            let start = usize::try_from(q.offset).unwrap_or(usize::MAX).min(slice.len());
            let end = start.saturating_add(usize::try_from(q.limit).unwrap_or(usize::MAX)).min(slice.len());
            let images =
                slice[start..end].iter().enumerate().map(|(j, im)| to_info(base + start + j, im)).collect();
            return ImagePage { total: slice.len() as u64, images };
        }
        let (mut total, mut images) = (0u64, Vec::new());
        for (i, im) in slice.iter().enumerate() {
            if split_filter.is_none_or(|s| s == im.split)
                && q.class.is_none_or(|c| im.boxes.iter().any(|b| b.class == c))
            {
                if total >= q.offset && (images.len() as u64) < q.limit {
                    images.push(to_info(base + i, im));
                }
                total += 1;
            }
        }
        ImagePage { total, images }
    }
}

fn content_type(path: &Path) -> &'static str {
    match path.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase().as_str() {
        "png" => "image/png",
        "bmp" => "image/bmp",
        "webp" => "image/webp",
        _ => "image/jpeg",
    }
}

/// Reads an image file or a cached JPEG thumbnail resized to `thumb` on its long side.
pub fn read_image(path: &Path, thumb: Option<u32>, cache: Option<&Path>) -> Result<ImageData> {
    read_image_with(path, thumb, cache, |file, bytes| {
        write_atomic(file, bytes)
            .unwrap_or_else(|e| tracing::warn!("caching thumbnail {}: {e}", file.display()))
    })
}

fn missing_image_error(path: &Path, e: std::io::Error) -> Error {
    if e.kind() == std::io::ErrorKind::NotFound {
        Error::new(StatusCode::NOT_FOUND, "image_not_found", format!("{} no longer exists", path.display()))
            .hint("the dataset changed on disk; reload the image list")
    } else {
        Error::internal(format!("reading {}: {e}", path.display()))
    }
}

/// Reads and decodes a dataset image file on disk.
pub fn decode_image(path: &Path) -> Result<folo_data::Image> {
    folo_data::read_image(path).map_err(|e| match e {
        folo_data::DataError::Io { source, .. } => missing_image_error(path, source),
        e => Error::new(StatusCode::UNPROCESSABLE_ENTITY, "image_decode_failed", e.to_string()),
    })
}

/// Like [`read_image`], passing any newly generated thumbnail to `save` instead of writing it directly.
pub fn read_image_with(
    path: &Path,
    thumb: Option<u32>,
    cache: Option<&Path>,
    save: impl FnOnce(&Path, &[u8]),
) -> Result<ImageData> {
    let missing = |e: std::io::Error| missing_image_error(path, e);
    folo_data::guard::check(path).map_err(missing)?;
    let Some(side) = thumb else {
        let bytes = std::fs::read(path).map_err(missing)?;
        return Ok(ImageData { content_type: content_type(path), bytes, immutable: false });
    };
    let md = std::fs::metadata(path).map_err(missing)?;
    let key = format!("{}|{}|{}|{side}", path.display(), md.len(), mtime_nanos(&md));
    let cached = cache.map(|dir| dir.join(format!("{:016x}.jpg", fnv1a(key.as_bytes()))));
    if let Some(c) = &cached
        && let Ok(bytes) = std::fs::read(c)
    {
        return Ok(ImageData { content_type: "image/jpeg", bytes, immutable: false });
    }
    let img = decode_image(path)?;
    let long = img.width.max(img.height);
    let img = if side < long {
        let scale = side as f64 / long as f64;
        folo_data::resize::resize(
            &img,
            ((img.width as f64 * scale).round() as u32).max(1),
            ((img.height as f64 * scale).round() as u32).max(1),
        )
    } else {
        img
    };
    let bytes = folo_data::encode(&img, folo_data::ImageFormat::Jpeg(85))
        .map_err(|e| Error::internal(e.to_string()))?;
    if let Some(c) = &cached {
        save(c, &bytes);
    }
    Ok(ImageData { content_type: "image/jpeg", bytes, immutable: false })
}

/// Atomically writes `bytes` to `path` via a sibling temporary file and brief rename retry.
pub fn write_atomic(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    crate::util::write_atomic_file(path, bytes, false)
}

#[cfg(test)]
mod tests;
