//! Dataset registry (`datasets.json` + `datasets.removed.json`), tombstones, and stat-validated cache.

use std::path::{Path, PathBuf};
use std::time::SystemTime;

use folo_api::DatasetFormat;
use serde::{Deserialize, Serialize};

use crate::error::{Error, Result};
use crate::index::write_atomic;

use super::Registration;

#[derive(Clone, Debug, Default, Deserialize)]
pub(super) struct RegistryFile {
    pub datasets: Vec<Registration>,
    #[serde(default)]
    pub tombstones: Vec<Tombstone>,
    #[serde(skip)]
    pub object: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Gains {
    Registration,
    Tombstone,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(super) struct Tombstone {
    pub id: String,
    pub path: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub canonical: Option<PathBuf>,
    pub format: DatasetFormat,
    pub removed: String,
}

impl Tombstone {
    pub fn of(reg: &Registration, removed: String) -> Tombstone {
        Tombstone {
            id: reg.id.clone(),
            path: reg.path.clone(),
            canonical: std::fs::canonicalize(&reg.path).ok(),
            format: reg.format,
            removed,
        }
    }

    pub fn is(&self, canonical: &Path, format: DatasetFormat) -> bool {
        self.format == format
            && (self.canonical.as_deref() == Some(canonical)
                || std::fs::canonicalize(&self.path).is_ok_and(|p| p == canonical))
    }
}

impl RegistryFile {
    crate::util::delegate_methods! {
        pub fn prune(&mut self, referenced: &dyn Fn(&str) -> bool) => self.tombstones.retain(|t| referenced(&t.id));
        pub fn holds(&self, id: &str) -> bool => self.datasets.iter().any(|r| r.id == id) || self.tombstones.iter().any(|t| t.id == id);
    }
}

crate::util::delegate_methods! {
    pub(super) fn registry_path(dir: &Path) -> PathBuf => dir.join("datasets.json");
    pub(super) fn tombstones_path(dir: &Path) -> PathBuf => dir.join("datasets.removed.json");
    pub(super) fn write_registry(dir: &Path, file: &RegistryFile, gains: Gains) -> Result<()> => write_with(dir, file, gains, &mut write_atomic);
    fn registry_stamps(dir: &Path) -> std::io::Result<RegistryStamps> => Ok((FileStamp::of(&registry_path(dir))?, FileStamp::of(&tombstones_path(dir))?));
}

pub(super) fn read_registry(dir: &Path) -> Result<RegistryFile> {
    let path = registry_path(dir);
    let mut file = match read_text(&path)? {
        None => RegistryFile::default(),
        Some(text) if text.trim_start().starts_with('[') => {
            RegistryFile { datasets: parse(&path, &text)?, ..RegistryFile::default() }
        }
        Some(text) => RegistryFile { object: true, ..parse(&path, &text)? },
    };
    let path = tombstones_path(dir);
    if let Some(text) = read_text(&path)? {
        for t in parse::<Vec<Tombstone>>(&path, &text)? {
            if !file.tombstones.iter().any(|x| x.id == t.id) {
                file.tombstones.push(t);
            }
        }
    }
    let RegistryFile { datasets, tombstones, .. } = &mut file;
    tombstones.retain(|t| !datasets.iter().any(|r| r.id == t.id));
    Ok(file)
}

fn read_text(path: &Path) -> Result<Option<String>> {
    match std::fs::read_to_string(path) {
        Ok(t) => Ok(Some(t)),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(Error::internal(format!("reading {}: {e}", path.display()))),
    }
}

fn parse<T: serde::de::DeserializeOwned>(path: &Path, text: &str) -> Result<T> {
    serde_json::from_str(text).map_err(|e| {
        Error::internal(format!("{} is malformed: {e}", path.display()))
            .hint("fix the JSON by hand or move the file away; FOLO will not overwrite it")
    })
}

pub(super) fn write_with(
    dir: &Path,
    file: &RegistryFile,
    gains: Gains,
    write: &mut dyn FnMut(&Path, &[u8]) -> std::io::Result<()>,
) -> Result<()> {
    let datasets = (registry_path(dir), serde_json::to_vec_pretty(&file.datasets));
    let tombstones = (tombstones_path(dir), serde_json::to_vec_pretty(&file.tombstones));
    let order = match gains {
        Gains::Registration if !file.object => [datasets, tombstones],
        _ => [tombstones, datasets],
    };
    for (path, bytes) in order {
        let bytes = bytes.expect("registrations serialize");
        write(&path, &bytes).map_err(|e| Error::internal(format!("writing {}: {e}", path.display())))?;
    }
    Ok(())
}

/// Platform metadata fingerprint shared by the registry and thumbnail caches.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(super) struct FileStamp {
    pub(super) len: u64,
    pub(super) modified: Option<SystemTime>,
    #[cfg(unix)]
    pub(super) dev: u64,
    #[cfg(unix)]
    pub(super) ino: u64,
    #[cfg(unix)]
    pub(super) ctime: (i64, i64),
    #[cfg(windows)]
    pub(super) created: u64,
}

impl FileStamp {
    pub(super) fn from_metadata(md: &std::fs::Metadata) -> Self {
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            Self {
                len: md.len(),
                modified: md.modified().ok(),
                dev: md.dev(),
                ino: md.ino(),
                ctime: (md.ctime(), md.ctime_nsec()),
            }
        }
        #[cfg(windows)]
        {
            use std::os::windows::fs::MetadataExt;
            Self { len: md.len(), modified: md.modified().ok(), created: md.creation_time() }
        }
        #[cfg(not(any(unix, windows)))]
        {
            Self { len: md.len(), modified: md.modified().ok() }
        }
    }

    fn of(path: &Path) -> std::io::Result<Option<Self>> {
        match std::fs::metadata(path) {
            Ok(md) => Ok(Some(Self::from_metadata(&md))),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(e) => Err(e),
        }
    }
}

pub(super) type RegistryStamps = (Option<FileStamp>, Option<FileStamp>);

#[derive(Default)]
pub(super) struct RegistryCache {
    cached: Option<(RegistryStamps, RegistryFile)>,
    #[cfg(test)]
    pub(super) disk_reads: u64,
}

impl RegistryCache {
    pub(super) fn seed(&mut self, dir: &Path, before: Option<RegistryStamps>, file: &RegistryFile) {
        if let (Some(before), Ok(after)) = (before, registry_stamps(dir))
            && before == after
        {
            self.cached = Some((after, file.clone()));
        }
    }

    pub(super) fn read(&mut self, dir: &Path) -> Result<RegistryFile> {
        let before = registry_stamps(dir).ok();
        if let (Some(stamps), Some((cached_stamps, file))) = (&before, &self.cached)
            && stamps == cached_stamps
        {
            return Ok(file.clone());
        }
        #[cfg(test)]
        {
            self.disk_reads += 1;
        }
        self.cached = None;
        let file = read_registry(dir)?;
        self.seed(dir, before, &file);
        Ok(file)
    }

    pub(super) fn write(&mut self, dir: &Path, file: &mut RegistryFile, gains: Gains) -> Result<()> {
        self.cached = None;
        write_registry(dir, file, gains)?;
        file.object = false;
        if let Ok(stamps) = registry_stamps(dir) {
            self.cached = Some((stamps, file.clone()));
        }
        Ok(())
    }

    pub(super) fn stamps(dir: &Path) -> Option<RegistryStamps> {
        registry_stamps(dir).ok()
    }
}
