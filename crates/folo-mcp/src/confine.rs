//! `--confine` for datasets and labeling jobs: process-wide [`folo_data::guard`] enforcement plus pre-read
//! reporting (`path_outside_data_dir`) and local-proxy manifest/symlink verification.

use std::collections::{HashMap, HashSet};
use std::path::{Component, Path, PathBuf};
use std::sync::{Arc, Mutex};

use folo_api::DatasetFormat;
use folo_server::Store;
use folo_server::store::{ImageQuery, IssueQuery};
use http::StatusCode;

use crate::errors::Error;
use crate::paths::{CONFINE_HINT, PathPolicy};
use crate::proxy::HttpStore;

/// Parses legacy/non-canonical IPv4 literals accepted by POSIX `inet_aton` / OS resolvers (`127.1`, `0`,
/// `2130706433`, `0x7f000001`, `0177.0.0.1`).
fn parse_legacy_ipv4(host: &str) -> Option<std::net::Ipv4Addr> {
    let parts: Vec<&str> = host.split('.').collect();
    if parts.is_empty() || parts.len() > 4 || parts.iter().any(|p| p.is_empty()) {
        return None;
    }
    let nums: Vec<u64> = parts
        .into_iter()
        .map(|s| {
            if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
                (!hex.is_empty() && hex.bytes().all(|b| b.is_ascii_hexdigit()))
                    .then(|| u64::from_str_radix(hex, 16).ok())
                    .flatten()
            } else if s.len() > 1 && s.starts_with('0') {
                s.bytes().all(|b| matches!(b, b'0'..=b'7')).then(|| u64::from_str_radix(s, 8).ok()).flatten()
            } else {
                s.bytes().all(|b| b.is_ascii_digit()).then(|| s.parse::<u64>().ok()).flatten()
            }
        })
        .collect::<Option<_>>()?;
    let addr = match nums.as_slice() {
        [a] if *a <= 0xffff_ffff => *a as u32,
        [a, b] if *a <= 0xff && *b <= 0x00ff_ffff => ((*a as u32) << 24) | (*b as u32),
        [a, b, c] if *a <= 0xff && *b <= 0xff && *c <= 0xffff => {
            ((*a as u32) << 24) | ((*b as u32) << 16) | (*c as u32)
        }
        [a, b, c, d] if *a <= 0xff && *b <= 0xff && *c <= 0xff && *d <= 0xff => {
            ((*a as u32) << 24) | ((*b as u32) << 16) | ((*c as u32) << 8) | (*d as u32)
        }
        _ => return None,
    };
    Some(std::net::Ipv4Addr::from(addr))
}

fn is_local_hostname(host: &str) -> bool {
    let bare = host.strip_suffix(".local").or_else(|| host.strip_suffix(".LOCAL")).unwrap_or(host);
    ["COMPUTERNAME", "HOSTNAME"].iter().any(|var| {
        std::env::var(var)
            .ok()
            .is_some_and(|n| !n.is_empty() && n.trim_end_matches('.').eq_ignore_ascii_case(bare))
    })
}

/// True when `url` targets this machine (loopback, unspecified, `localhost`, `*.localhost`, legacy IPv4
/// loopback literals, local hostname, empty host, or non-http(s) scheme).
pub(crate) fn is_local_url(url: &str) -> bool {
    let rest = match url.split_once("://") {
        Some((scheme, after))
            if scheme.eq_ignore_ascii_case("http") || scheme.eq_ignore_ascii_case("https") =>
        {
            after
        }
        Some(_) => return true,
        None => url,
    };
    let authority = rest.split(['/', '?', '#']).next().unwrap_or("");
    let authority = authority.rsplit('@').next().unwrap_or(authority);
    let host = if let Some(after) = authority.strip_prefix('[') {
        after.split(']').next().unwrap_or("").split('%').next().unwrap_or("")
    } else {
        authority.split(':').next().unwrap_or("")
    };
    let trimmed = host.trim_end_matches('.');
    if trimmed.is_empty() {
        return true;
    }
    let suffix = b".localhost";
    if trimmed.eq_ignore_ascii_case("localhost")
        || (trimmed.len() > suffix.len()
            && trimmed.as_bytes()[trimmed.len() - suffix.len()..].eq_ignore_ascii_case(suffix))
        || is_local_hostname(trimmed)
    {
        return true;
    }
    let local_v4 = |v4: std::net::Ipv4Addr| v4.is_loopback() || v4.is_unspecified();
    match trimmed.parse::<std::net::IpAddr>() {
        Ok(std::net::IpAddr::V4(v4)) => local_v4(v4),
        Ok(std::net::IpAddr::V6(v6)) => {
            v6.is_loopback() || v6.is_unspecified() || v6.to_ipv4_mapped().is_some_and(local_v4)
        }
        Err(_) => parse_legacy_ipv4(trimmed).is_some_and(local_v4),
    }
}

#[derive(Clone)]
struct ProxyTag {
    path: String,
    format: DatasetFormat,
    watched: Vec<PathBuf>,
    fingerprint: folo_server::Fingerprint,
    canon_hash: u64,
}

type DatasetVerdict = (Option<ProxyTag>, Result<(), Error>);
type JobCheck = (u64, Result<(), Error>);

const WALK_PAGE: u64 = 1000;

fn is_not_found<T>(r: std::io::Result<T>) -> bool {
    matches!(r, Err(e) if e.kind() == std::io::ErrorKind::NotFound)
}

fn forbidden(msg: impl Into<String>) -> Error {
    Error::new(StatusCode::FORBIDDEN, "path_outside_data_dir", msg).hint(CONFINE_HINT)
}

fn resolve_under(base: &Path, file: &str) -> PathBuf {
    let f = Path::new(file);
    if f.is_absolute() { f.to_path_buf() } else { base.join(f) }
}

fn walk_pages(mut step: impl FnMut(u64) -> Result<(u64, u64), Error>) -> Result<(), Error> {
    let mut offset = 0;
    loop {
        let (n, total) = step(offset)?;
        offset += n;
        if n == 0 || offset >= total {
            return Ok(());
        }
    }
}

/// Installs the process-wide read guard for `data_dir`. Unresolvable paths are let through (cannot be opened).
pub fn install_read_guard(policy: &PathPolicy) -> Result<(), Error> {
    let root = policy.canonical_root()?;
    folo_data::guard::install(move |p: &Path| {
        std::fs::canonicalize(p).map_or(true, |c| c.starts_with(&root))
    });
    Ok(())
}

/// Maps any guard-refused read ([`folo_data::guard::DENIED`]) into `403 path_outside_data_dir`.
pub fn map_denied(e: Error) -> Error {
    if e.body.code != "path_outside_data_dir" && e.body.message.contains(folo_data::guard::DENIED) {
        forbidden(e.body.message)
    } else {
        e
    }
}

/// The dataset and labeling-job confinement checker for `--confine`. Cheap to clone.
#[derive(Clone)]
pub struct Confinement {
    policy: PathPolicy,
    proxy: Option<Arc<HttpStore>>,
    cache: Arc<Mutex<HashMap<String, DatasetVerdict>>>,
    jobs: Arc<Mutex<HashMap<String, JobCheck>>>,
}

impl Confinement {
    /// A checker for `policy` (a no-op without `confine`).
    pub fn new(policy: PathPolicy, proxy: Option<Arc<HttpStore>>) -> Confinement {
        Confinement { policy, proxy, cache: Arc::default(), jobs: Arc::default() }
    }

    /// True when the check does anything.
    pub fn active(&self) -> bool {
        self.policy.confine
    }

    /// True when proxying a non-local URL (fast syntactic check, no network calls).
    pub fn has_non_local_proxy_url(&self) -> bool {
        self.proxy.as_ref().is_some_and(|p| !is_local_url(p.base()))
    }

    pub(crate) fn is_verified_remote_proxy(&self) -> Result<bool, Error> {
        let Some(proxy) = &self.proxy else { return Ok(false) };
        if is_local_url(proxy.base()) {
            return Ok(false);
        }
        let Some(remote_dir) = proxy.remote_data_dir()? else { return Ok(false) };
        let p = Path::new(&remote_dir);
        Ok(is_not_found(std::fs::symlink_metadata(p)) && is_not_found(std::fs::canonicalize(p)))
    }

    fn check_yolo_sidecars(
        &self,
        base: &Path,
        root: &Path,
        wrap: &dyn Fn(Error) -> Error,
    ) -> Result<(), Error> {
        let root_dir = if root.is_file() { root.parent().unwrap_or(root) } else { root };
        for rel in ["classes.txt", "labels/classes.txt"] {
            self.policy.check_path_if_present(&base.join(rel)).map_err(wrap)?;
            if root_dir != base {
                self.policy.check_path_if_present(&root_dir.join(rel)).map_err(wrap)?;
            }
        }
        Ok(())
    }

    fn check_yolo_label(
        &self,
        labels: &LabelPaths,
        img: &Path,
        wrap: &dyn Fn(Error) -> Error,
    ) -> Result<(), Error> {
        self.policy.check_path_if_present(&labels.of(img)).map_err(wrap)?;
        self.policy.check_path_if_present(&folo_data::label_path_for(img)).map_err(wrap)
    }

    fn check_discovery_candidates(&self, root: &Path, wrap: &dyn Fn(Error) -> Error) -> Result<(), Error> {
        const LEVEL1: &[&str] = &["annotations", "jpegimages", "imagesets", "train", "val", "valid", "test"];
        const LEVEL2: &[&str] = &["main", "annotations"];
        if !root.is_dir() {
            return Ok(());
        }
        fn check_dir(
            policy: &PathPolicy,
            dir: &Path,
            descend: &[&[&str]],
            wrap: &dyn Fn(Error) -> Error,
        ) -> Result<(), Error> {
            let read_err = |e: std::io::Error| {
                wrap(forbidden(format!("cannot inspect dataset folder {}: {e}", dir.display())))
            };
            for entry in std::fs::read_dir(dir).map_err(read_err)? {
                let entry = entry.map_err(read_err)?;
                let p = entry.path();
                policy.check_path_if_present(&p).map_err(wrap)?;
                if let Some((allowed, rest)) = descend.split_first() {
                    let name = entry.file_name().to_string_lossy().to_ascii_lowercase();
                    if allowed.contains(&name.as_str()) && p.is_dir() {
                        check_dir(policy, &p, rest, wrap)?;
                    }
                }
            }
            Ok(())
        }
        check_dir(&self.policy, root, &[LEVEL1, LEVEL2], wrap)
    }

    /// Computes an FNV-1a hash over canonical targets of watched roots, directories, and symlinks; `None` if any
    /// target fails to canonicalize or escapes `policy.data_dir`.
    fn canonical_signature(&self, watched: &[PathBuf]) -> Option<u64> {
        let canon_root = self.policy.canonical_root().ok()?;
        let (mut h, mut visited) = (0xcbf2_9ce4_8422_2325u64, HashSet::new());
        fn feed(h: &mut u64, data: &[u8]) {
            for &b in data {
                *h = (*h ^ b as u64).wrapping_mul(0x0000_0100_0000_01b3);
            }
        }
        fn visit_node(
            p: &Path,
            canon_root: &Path,
            depth: usize,
            visited: &mut HashSet<PathBuf>,
            h: &mut u64,
        ) -> Option<()> {
            let c = std::fs::canonicalize(p).ok()?;
            if !c.starts_with(canon_root) {
                return None;
            }
            feed(h, p.to_string_lossy().as_bytes());
            feed(h, b"->");
            feed(h, c.to_string_lossy().as_bytes());
            if c.is_dir() && visited.insert(c) {
                if depth > 64 {
                    return None;
                }
                let mut entries: Vec<PathBuf> = std::fs::read_dir(p)
                    .ok()?
                    .collect::<std::io::Result<Vec<_>>>()
                    .ok()?
                    .into_iter()
                    .map(|e| e.path())
                    .collect();
                entries.sort();
                for child in entries {
                    let md = std::fs::symlink_metadata(&child).ok()?;
                    if md.file_type().is_symlink() || md.is_dir() {
                        visit_node(&child, canon_root, depth + 1, visited, h)?;
                    }
                }
            }
            Some(())
        }
        for w in watched {
            match std::fs::symlink_metadata(w) {
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                    feed(&mut h, w.to_string_lossy().as_bytes());
                    feed(&mut h, &[0]);
                }
                Err(_) => return None,
                Ok(_) => visit_node(w, &canon_root, 0, &mut visited, &mut h)?,
            }
        }
        Some(h)
    }

    fn open_and_verify_local(
        &self,
        root: &Path,
        format: DatasetFormat,
        id: &str,
        preserve_format_err: bool,
    ) -> Result<(PathBuf, Vec<PathBuf>, u64), Error> {
        let wrap = |e: Error| if id.is_empty() { e } else { in_dataset(e, id) };
        self.check_discovery_candidates(root, &wrap)?;
        let fmt = match format {
            DatasetFormat::Auto => folo_data::Format::Auto,
            DatasetFormat::Yolo => folo_data::Format::Yolo,
            DatasetFormat::Coco => folo_data::Format::Coco,
        };
        let ds =
            match folo_data::open_with(root, &folo_data::OpenOptions { format: fmt, verify_images: false }) {
                Ok(ds) => ds,
                Err(e @ (folo_data::DataError::Format(_) | folo_data::DataError::Unfinished(_)))
                    if preserve_format_err && !e.to_string().contains(folo_data::guard::DENIED) =>
                {
                    return Err(folo_server::data_error(e, &root.to_string_lossy()));
                }
                Err(e) => {
                    return Err(wrap(forbidden(format!("cannot verify dataset manifest locally: {e}"))));
                }
            };
        let (ds_root, watched) = self.verify_loaded_dataset(root, format, &ds, &wrap)?;
        let canon_hash = self.canonical_signature(&watched).ok_or_else(|| {
            wrap(forbidden(format!("dataset {} contains a symlink outside the data dir", root.display())))
        })?;
        Ok((ds_root, watched, canon_hash))
    }

    fn lookup_registry(&self, store: &dyn Store, id: &str) -> Result<folo_api::Dataset, Error> {
        store.list_datasets().map_err(map_denied)?.into_iter().find(|d| d.id == id).ok_or_else(|| {
            self.cache.lock().unwrap().remove(id);
            Error::not_found("dataset", id)
        })
    }

    /// Validates a local dataset path BEFORE `POST /api/datasets` is sent to a local `folo serve` in confined
    /// proxy mode. Blocking.
    pub fn pre_register_local(&self, path: &Path, format: DatasetFormat) -> Result<(), Error> {
        if !self.policy.confine {
            return Ok(());
        }
        let Some(proxy) = &self.proxy else { return Ok(()) };
        if proxy.is_mock()
            || self.is_verified_remote_proxy()?
            || is_not_found(std::fs::symlink_metadata(path))
        {
            return Ok(());
        }
        self.policy.check_existing_inside(path)?;
        self.open_and_verify_local(path, format, "", true).map(|_| ())
    }

    /// `Ok` when dataset `id` reads nothing outside the data dir (verifying cached local-proxy tags via
    /// [`Self::canonical_signature`] before [`folo_server::Fingerprint`]). Blocking.
    pub fn dataset(&self, store: &dyn Store, id: &str) -> Result<(), Error> {
        if !self.policy.confine || self.is_verified_remote_proxy()? {
            return Ok(());
        }
        if self.proxy.is_some() {
            let d = self.lookup_registry(store, id)?;
            if d.path.starts_with("mock://") {
                return Ok(());
            }
            let cached = self.cache.lock().unwrap().get(id).cloned();
            if let Some((Some(tag), verdict)) = cached
                && tag.path == d.path
                && tag.format == d.format
                && !tag.watched.is_empty()
                && self.canonical_signature(&tag.watched) == Some(tag.canon_hash)
                && folo_server::Fingerprint::of(&tag.watched, &[]) == tag.fingerprint
            {
                return verdict;
            }
            return self.scan_and_cache(store, id, Some(d));
        }
        if let Some((_, r)) = self.cache.lock().unwrap().get(id) {
            return r.clone();
        }
        self.dataset_fresh(store, id)
    }

    /// Revalidates dataset `id` without trusting a cached verdict, refreshing the cache. Blocking.
    pub fn dataset_fresh(&self, store: &dyn Store, id: &str) -> Result<(), Error> {
        if !self.policy.confine || self.is_verified_remote_proxy()? {
            return Ok(());
        }
        let prefetched = if self.proxy.is_some() { Some(self.lookup_registry(store, id)?) } else { None };
        self.scan_and_cache(store, id, prefetched)
    }

    fn scan_and_cache(
        &self,
        store: &dyn Store,
        id: &str,
        prefetched: Option<folo_api::Dataset>,
    ) -> Result<(), Error> {
        let d = match prefetched {
            Some(d) => d,
            None => store.get_dataset(id).map_err(map_denied).inspect_err(|e| {
                if e.body.code == "dataset_not_found" {
                    self.cache.lock().unwrap().remove(id);
                }
            })?,
        };
        match self.scan(store, id, &d).map_err(map_denied) {
            Ok(watched) => {
                let tag = watched.map(|(w, canon_hash)| ProxyTag {
                    path: d.path.clone(),
                    format: d.format,
                    fingerprint: folo_server::Fingerprint::of(&w, &[]),
                    watched: w,
                    canon_hash,
                });
                self.cache.lock().unwrap().insert(id.to_string(), (tag, Ok(())));
                Ok(())
            }
            Err(e) => {
                if e.body.code == "path_outside_data_dir" {
                    let mut cache = self.cache.lock().unwrap();
                    if self.proxy.is_some() {
                        cache.remove(id);
                    } else {
                        cache.insert(id.to_string(), (None, Err(e.clone())));
                    }
                } else if e.body.code == "dataset_not_found" {
                    self.cache.lock().unwrap().remove(id);
                }
                Err(e)
            }
        }
    }

    /// `Ok` when every image of labeling job `id` is inside the data dir (cached until its image list changes).
    pub fn label_job(&self, labels: &crate::label::Labels, id: &str) -> Result<(), Error> {
        if !self.policy.confine || labels.is_remote() {
            return Ok(());
        }
        let files = labels.files(id)?.unwrap_or_default();
        let key = {
            use std::hash::{Hash, Hasher};
            let mut h = std::collections::hash_map::DefaultHasher::new();
            files.hash(&mut h);
            h.finish()
        };
        if let Some((k, r)) = self.jobs.lock().unwrap().get(id)
            && *k == key
        {
            return r.clone();
        }
        let r = self.policy.check_files(files.iter().map(PathBuf::as_path)).map_err(|mut e| {
            if e.body.code == "path_outside_data_dir" {
                e.body.message =
                    format!("labeling job '{id}' has images outside the data dir: {}", e.body.message);
            }
            e
        });
        if r.as_ref().err().is_none_or(|e| e.body.code == "path_outside_data_dir") {
            self.jobs.lock().unwrap().insert(id.to_string(), (key, r.clone()));
        }
        r
    }

    /// Drops the cached result of `id` (after it was unregistered).
    pub fn forget(&self, id: &str) {
        self.cache.lock().unwrap().remove(id);
    }

    fn verify_loaded_dataset(
        &self,
        root: &Path,
        format: DatasetFormat,
        ds: &folo_data::LoadedDataset,
        wrap: &dyn Fn(Error) -> Error,
    ) -> Result<(PathBuf, Vec<PathBuf>), Error> {
        if let Some(denied) = ds.report.issues.iter().find(|i| i.message.contains(folo_data::guard::DENIED)) {
            return Err(wrap(Error::new(
                StatusCode::FORBIDDEN,
                "path_outside_data_dir",
                denied.message.clone(),
            )));
        }
        let ds_root = resolve_dotdot(&ds.root);
        self.policy.check_existing_inside(&ds_root).map_err(wrap)?;
        let root_dir = if root.is_file() { root.parent().unwrap_or(root) } else { root };
        let mut watched = vec![root_dir.to_path_buf(), ds_root.clone()];
        for s in &ds.sources {
            let resolved = resolve_dotdot(s);
            self.policy.check_path_if_present(&resolved).map_err(wrap)?;
            watched.push(resolved);
        }
        let is_yolo = format == DatasetFormat::Yolo
            || (format == DatasetFormat::Auto && ds.format == folo_data::Format::Yolo);
        let yolo_labels = is_yolo.then(|| LabelPaths::new(&ds_root));
        for split in folo_data::Split::ALL {
            for entry in ds.split(split).entries() {
                self.policy.check_path_if_present(&entry.image).map_err(wrap)?;
                if let Some(lbl) = &entry.label {
                    self.policy.check_path_if_present(lbl).map_err(wrap)?;
                }
                if let Some(labels) = &yolo_labels {
                    self.check_yolo_label(labels, &entry.image, wrap)?;
                }
            }
        }
        for issue in &ds.report.issues {
            self.policy.check_path_if_present(&issue.path).map_err(wrap)?;
        }
        if is_yolo {
            self.check_yolo_sidecars(&ds_root, root, wrap)?;
        }
        Ok((ds_root, minimize_watched(watched)))
    }

    fn scan(
        &self,
        store: &dyn Store,
        id: &str,
        d: &folo_api::Dataset,
    ) -> Result<Option<(Vec<PathBuf>, u64)>, Error> {
        if d.path.starts_with("mock://") {
            return Ok(None);
        }
        let wrap = |e: Error| in_dataset(e, id);
        let root = PathBuf::from(&d.path);
        self.policy.check_existing_inside(&root).map_err(&wrap)?;
        let (base, watched) = match store.dataset_root(id)? {
            Some(r) => {
                self.policy.check_existing_inside(&r).map_err(&wrap)?;
                (r, None)
            }
            None => {
                let (ds_root, watched, canon_hash) =
                    self.open_and_verify_local(&root, d.format, id, false)?;
                (ds_root, Some((watched, canon_hash)))
            }
        };
        if d.format == DatasetFormat::Yolo {
            self.check_yolo_sidecars(&base, &root, &wrap)?;
        }
        let yolo_labels = (d.format == DatasetFormat::Yolo).then(|| LabelPaths::new(&base));
        walk_pages(|offset| {
            let page =
                store.list_images(id, &ImageQuery { split: None, offset, limit: WALK_PAGE, class: None })?;
            for im in &page.images {
                let img = resolve_under(&base, &im.file);
                if let Some(labels) = &yolo_labels {
                    self.check_yolo_label(labels, &img, &wrap)?;
                }
                self.policy.check_path_if_present(&img).map_err(&wrap)?;
            }
            Ok((page.images.len() as u64, page.total))
        })?;
        walk_pages(|offset| {
            let page =
                store.list_issues(id, &IssueQuery { offset, limit: WALK_PAGE, ..Default::default() })?;
            for i in &page.issues {
                if i.message.contains(folo_data::guard::DENIED) {
                    return Err(wrap(Error::new(
                        StatusCode::FORBIDDEN,
                        "path_outside_data_dir",
                        i.message.clone(),
                    )));
                }
                if !i.file.is_empty() {
                    self.policy.check_path_if_present(&resolve_under(&base, &i.file)).map_err(&wrap)?;
                }
            }
            Ok((page.issues.len() as u64, page.total))
        })?;
        Ok(watched)
    }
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
    let spelled = Path::new(".").join(p);
    let abs = std::path::absolute(&spelled).unwrap_or(spelled);
    let mut out = PathBuf::new();
    for c in abs.components() {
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

struct LabelPaths {
    root: PathBuf,
    beside: bool,
}

impl LabelPaths {
    fn new(root: &Path) -> Self {
        let resolved = resolve_dotdot(root);
        let comps: Vec<Component> = resolved.components().collect();
        let mirror = comps.iter().rposition(|c| c.as_os_str() == std::ffi::OsStr::new("images")).map(|i| {
            let mut mirror: PathBuf = comps[..i].iter().collect();
            mirror.push("labels");
            mirror.extend(&comps[i + 1..]);
            mirror
        });
        LabelPaths { beside: mirror.as_ref().is_some_and(|m| !m.is_dir()), root: resolved }
    }

    fn of(&self, image: &Path) -> PathBuf {
        let resolved = resolve_dotdot(image);
        let beside = self.beside
            && resolved.strip_prefix(&self.root).is_ok_and(|below| {
                !below.components().any(|c| c.as_os_str() == std::ffi::OsStr::new("images"))
            });
        if beside { resolved.with_extension("txt") } else { folo_data::label_path_for(&resolved) }
    }
}

fn minimize_watched(dirs: Vec<PathBuf>) -> Vec<PathBuf> {
    let mut out: Vec<PathBuf> = Vec::new();
    for d in dirs {
        if !out.iter().any(|w| d.starts_with(w)) {
            out.retain(|w| !w.starts_with(&d));
            out.push(d);
        }
    }
    out.sort();
    out
}

fn in_dataset(mut e: Error, id: &str) -> Error {
    if e.body.code == "path_outside_data_dir" {
        e.body.message = format!("dataset '{id}' reads files outside the data dir: {}", e.body.message);
    }
    e
}

#[path = "confine_world.rs"]
mod world;

#[cfg(test)]
#[path = "confine_tests.rs"]
mod tests;
