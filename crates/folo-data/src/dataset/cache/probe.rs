//! The per-folder half of the scan cache: directory listings, image header probes, and YOLO label parses,
//! keyed by file name and checked against the file's [`Stamp`].

use super::{Dec, Enc, Settings, Stamp};
use crate::bbox::BBox;
use rayon::prelude::*;
use std::collections::HashMap;
use std::ffi::{OsStr, OsString};
use std::path::{Path, PathBuf};
use std::time::SystemTime;

/// What a listing (or a `stat`) says about one path.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Entry {
    /// A regular file, links followed (what [`Path::is_file`] says).
    pub is_file: bool,
    /// Its length and modification time, when known.
    pub stamp: Option<Stamp>,
}

impl Entry {
    fn of(m: &std::fs::Metadata) -> Self {
        Entry { is_file: m.is_file(), stamp: Stamp::of(m) }
    }
}

/// The listed folders of one open (one directory read instead of a stat per file).
#[derive(Default)]
struct Listing {
    dirs: HashMap<PathBuf, HashMap<OsString, Entry>>,
}

impl Listing {
    fn new<'a>(files: impl Iterator<Item = &'a Path>, settings: &Settings) -> Self {
        if !settings.list {
            return Self::default();
        }
        // Counted by spelling first: hashing a `Path` parses it.
        let mut spelled: HashMap<&OsStr, usize> = HashMap::new();
        for d in files.filter_map(Path::parent) {
            *spelled.entry(d.as_os_str()).or_default() += 1;
        }
        let mut counts: HashMap<&Path, usize> = HashMap::new();
        for (d, n) in spelled {
            *counts.entry(Path::new(d)).or_default() += n;
        }
        let wanted: Vec<(&Path, usize)> =
            counts.into_iter().filter(|&(_, n)| n >= settings.min_files.max(1)).collect();
        let dirs =
            wanted.into_par_iter().filter_map(|(d, n)| Some((d.to_path_buf(), list_dir(d, n)?))).collect();
        Listing { dirs }
    }

    fn stat(&self, path: &Path) -> Option<Entry> {
        if let (Some(dir), Some(name)) = (path.parent(), path.file_name())
            && let Some(e) = self.dirs.get(dir).and_then(|m| m.get(name))
        {
            return Some(*e);
        }
        std::fs::metadata(path).ok().map(|m| Entry::of(&m))
    }
}

/// Lists `dir`, which has about `n` files.
fn list_dir(dir: &Path, n: usize) -> Option<HashMap<OsString, Entry>> {
    let mut out = HashMap::with_capacity(n);
    for e in std::fs::read_dir(dir).ok()?.flatten() {
        let Ok(ty) = e.file_type() else { continue };
        if !ty.is_symlink()
            && let Ok(m) = e.metadata()
        {
            out.insert(e.file_name(), Entry::of(&m));
        }
    }
    Some(out)
}

/// What reading an image's header gave.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum ImageProbe {
    Size(u32, u32),
    Corrupt(String),
}

/// What parsing a YOLO label file gave (independent of any `soft_scores.jsonl` sidecar).
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum LabelParse {
    Parsed { boxes: Vec<BBox>, warnings: Vec<String>, raw_lines: u32, dropped_indices: Vec<u32> },
    Broken(String),
}

/// A result learnt during this open, for the cache.
pub(crate) enum Fresh {
    Image(PathBuf, Stamp, ImageProbe),
    Label(PathBuf, Stamp, Option<usize>, LabelParse),
}

#[derive(Default)]
struct DirCache {
    images: HashMap<String, (Stamp, ImageProbe)>,
    labels: HashMap<String, (Stamp, Option<u64>, LabelParse)>,
}

pub(super) const KIND: &str = "dir";

/// The listings and cached results of one [`super::super::build_entries`] call.
pub(crate) struct Probes {
    settings: Settings,
    listing: Listing,
    dirs: HashMap<PathBuf, DirCache>,
    keys: HashMap<PathBuf, String>,
    now: SystemTime,
}

impl Probes {
    pub fn new<'a>(files: impl Iterator<Item = &'a Path>, settings: Settings) -> Self {
        let listing = Listing::new(files, &settings);
        let (mut dirs, mut keys) = (HashMap::new(), HashMap::new());
        if let Some(cache) = &settings.dir {
            let loaded: Vec<_> = listing
                .dirs
                .par_iter()
                .filter_map(|(dir, _)| {
                    let k = key(dir)?;
                    Some((dir, super::read(cache, KIND, &k).and_then(|b| decode(&b)).unwrap_or_default(), k))
                })
                .collect();
            for (dir, cached, k) in loaded {
                dirs.insert(dir.clone(), cached);
                keys.insert(dir.clone(), k);
            }
        }
        let now = settings.now.unwrap_or_else(SystemTime::now);
        Probes { settings, listing, dirs, keys, now }
    }

    pub fn stat(&self, path: &Path) -> Option<Entry> {
        self.listing.stat(path)
    }

    pub fn cacheable(&self, path: &Path, stamp: Option<Stamp>) -> Option<Stamp> {
        let dir = path.parent()?;
        let _name = path.file_name()?.to_str()?;
        stamp.filter(|s| self.dirs.contains_key(dir) && s.settled(self.now))
    }

    pub fn image(&self, path: &Path, stamp: Stamp) -> Option<&ImageProbe> {
        let (s, p) = self.dirs.get(path.parent()?)?.images.get(path.file_name()?.to_str()?)?;
        (*s == stamp).then_some(p)
    }

    pub fn label(&self, path: &Path, stamp: Stamp, num_classes: Option<usize>) -> Option<&LabelParse> {
        let (s, nc, p) = self.dirs.get(path.parent()?)?.labels.get(path.file_name()?.to_str()?)?;
        (*s == stamp && *nc == num_classes.map(|n| n as u64)).then_some(p)
    }

    pub fn save(mut self, fresh: Vec<Fresh>) {
        let Some(cache) = self.settings.dir.take() else { return };
        if fresh.is_empty() {
            return;
        }
        let mut touched: HashMap<PathBuf, DirCache> = HashMap::new();
        for f in fresh {
            let path = match &f {
                Fresh::Image(p, ..) | Fresh::Label(p, ..) => p,
            };
            let (Some(dir), Some(name)) = (path.parent(), path.file_name().and_then(|n| n.to_str())) else {
                continue;
            };
            let name = name.to_string();
            let d = touched.entry(dir.to_path_buf()).or_insert_with(|| {
                let old = self.dirs.remove(dir).unwrap_or_default();
                self.still_valid(dir, old)
            });
            match f {
                Fresh::Image(_, s, p) => {
                    d.images.insert(name, (s, p));
                }
                Fresh::Label(_, s, nc, p) => {
                    d.labels.insert(name, (s, nc.map(|n| n as u64), p));
                }
            }
        }
        for (dir, d) in touched {
            if let Some(k) = self.keys.get(&dir) {
                super::write(&cache, KIND, k, &encode(&d));
            }
        }
    }

    fn still_valid(&self, dir: &Path, mut old: DirCache) -> DirCache {
        let same = |name: &str, s: &Stamp| self.stat(&dir.join(name)).and_then(|e| e.stamp) == Some(*s);
        old.images.retain(|n, (s, _)| same(n, s));
        old.labels.retain(|n, (s, _, _)| same(n, s));
        old
    }
}

fn key(dir: &Path) -> Option<String> {
    std::fs::canonicalize(dir).ok()?.into_os_string().into_string().ok()
}

fn encode(d: &DirCache) -> Vec<u8> {
    let mut e = Enc::default();
    e.len(d.images.len());
    for (name, (s, p)) in &d.images {
        e.str(name);
        e.stamp(*s);
        match p {
            ImageProbe::Size(w, h) => {
                e.u8(0);
                e.u32(*w);
                e.u32(*h);
            }
            ImageProbe::Corrupt(m) => {
                e.u8(1);
                e.str(m);
            }
        }
    }
    e.len(d.labels.len());
    for (name, (s, nc, p)) in &d.labels {
        e.str(name);
        e.stamp(*s);
        e.u64(nc.unwrap_or(u64::MAX));
        match p {
            LabelParse::Parsed { boxes, warnings, raw_lines, dropped_indices } => {
                e.u8(0);
                e.slice(boxes, |e, b| {
                    e.u32(b.class);
                    e.f32s([b.cx, b.cy, b.w, b.h]);
                });
                e.str_slice(warnings);
                e.u32(*raw_lines);
                e.u32_slice(dropped_indices);
            }
            LabelParse::Broken(m) => {
                e.u8(1);
                e.str(m);
            }
        }
    }
    e.0
}

fn decode(bytes: &[u8]) -> Option<DirCache> {
    let mut d = Dec(bytes);
    let mut out = DirCache::default();
    let images = d.len(25)?;
    out.images.reserve(images);
    for _ in 0..images {
        let (name, s) = (d.string()?, d.stamp()?);
        let p = match d.u8()? {
            0 => ImageProbe::Size(d.u32()?, d.u32()?),
            1 => ImageProbe::Corrupt(d.string()?),
            _ => return None,
        };
        out.images.insert(name, (s, p));
    }
    let labels = d.len(33)?;
    out.labels.reserve(labels);
    for _ in 0..labels {
        let (name, s) = (d.string()?, d.stamp()?);
        let nc = Some(d.u64()?).filter(|&n| n != u64::MAX);
        let p = match d.u8()? {
            0 => {
                let boxes = d.vec(20, |d| {
                    let class = d.u32()?;
                    let [cx, cy, w, h] = d.f32s()?;
                    Some(BBox::new(class, cx, cy, w, h))
                })?;
                let (warnings, raw_lines, dropped_indices) = (d.str_vec()?, d.u32()?, d.u32_vec()?);
                let valid = dropped_indices.windows(2).all(|w| w[0] < w[1])
                    && dropped_indices.last().is_none_or(|&last| last < raw_lines)
                    && boxes.len().checked_add(dropped_indices.len()) == Some(raw_lines as usize);
                if !valid {
                    return None;
                }
                LabelParse::Parsed { boxes, warnings, raw_lines, dropped_indices }
            }
            1 => LabelParse::Broken(d.string()?),
            _ => return None,
        };
        out.labels.insert(name, (s, nc, p));
    }
    d.is_empty().then_some(out)
}
