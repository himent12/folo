//! [`open_recorded`]: a dataset that knows the SHA-256 of every file it was read from, and refuses other content later.

use super::{Dataset, IssueKind, LoadedDataset, OpenOptions, Split};
use crate::buffers;
use crate::error::{DataError, Result};
use sha2::{Digest, Sha256};
use std::cell::RefCell;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock, RwLock};

#[cfg(test)]
mod tests;

crate::data_enums! {
    /// What a [`LoggedFile`] was read for.
    #[serde(rename_all = "lowercase")]
    [Hash, PartialOrd, Ord] FileRole {
        Image => "A picture.",
        Label => "The labels of one picture (YOLO `.txt`, Pascal VOC `.xml`).",
        Description => "A file about the whole dataset: `data.yaml`, a COCO JSON, image lists, class names, `soft_scores.jsonl`.",
    }
}

crate::data_structs! {
    /// A file that a dataset opened with [`open_recorded`] was read from.
    @plain Clone, Debug, PartialEq, Eq LoggedFile {
        pub path: PathBuf => "The file.",
        pub role: FileRole => "What it was read for.",
        pub sha256: [u8; 32] => "SHA-256 of the bytes that were used.",
    }
    /// A picture that was found while opening but is not part of the dataset.
    @plain Clone, Debug, PartialEq, Eq LeftOut {
        pub image: PathBuf => "The absolute path of the picture, or the name that stands for it in a list, when it was not found.",
        pub file: PathBuf => "The absolute path of the file that is the reason: the picture, also when it is missing, its label file, or the list or JSON that names it.",
        pub kind: IssueKind => "Why it is left out.",
    }
}

thread_local! {
    /// The log that the reads of this thread go to, set on the threads of [`open_recorded`].
    static CURRENT: RefCell<Option<Arc<FileLog>>> = const { RefCell::new(None) };
}

/// The files of a dataset opened with [`open_recorded`]. The first read of a file fixes its content: every later read,
/// while opening or training, has to give the same bytes and fails with [`DataError::Changed`] otherwise. The digest is
/// always of the bytes that are parsed or decoded, so nothing can change between a check and its use.
#[derive(Default)]
pub struct FileLog {
    /// By [normalized](crate::paths::normalize) path, since a list can spell one file in several ways.
    files: RwLock<HashMap<PathBuf, (FileRole, [u8; 32])>>,
    left_out: Mutex<Vec<LeftOut>>,
    changed: OnceLock<PathBuf>,
    /// The dataset folder. From then on, no new files are accepted.
    root: OnceLock<PathBuf>,
}

impl std::fmt::Debug for FileLog {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "FileLog({} files)", self.files.read().unwrap_or_else(|p| p.into_inner()).len())
    }
}

impl FileLog {
    /// Every file, sorted by path.
    pub fn files(&self) -> Vec<LoggedFile> {
        let files = self.files.read().unwrap_or_else(|p| p.into_inner());
        let mut out: Vec<LoggedFile> = files
            .iter()
            .map(|(path, &(role, sha256))| LoggedFile { path: path.clone(), role, sha256 })
            .collect();
        drop(files);
        out.sort_unstable_by(|a, b| a.path.cmp(&b.path));
        out
    }

    /// The SHA-256 of `path`, if it was read.
    pub fn sha256(&self, path: &Path) -> Option<[u8; 32]> {
        self.sha256_of(&crate::paths::normalize(path))
    }

    fn sha256_of(&self, normalized: &Path) -> Option<[u8; 32]> {
        self.files.read().unwrap_or_else(|p| p.into_inner()).get(normalized).map(|f| f.1)
    }

    /// The pictures that are not part of the dataset, sorted by path.
    pub fn left_out(&self) -> Vec<LeftOut> {
        let mut out = self.left_out.lock().unwrap_or_else(|p| p.into_inner()).clone();
        out.sort_by(|a, b| (&a.image, &a.file).cmp(&(&b.image, &b.file)));
        out.dedup();
        out
    }

    /// `path` below the dataset folder, with `/` between its parts. `None` when it is outside of the folder or its name
    /// is not Unicode.
    pub fn relative(&self, path: &Path) -> Option<String> {
        let (root, path) = (crate::paths::normalize(self.root.get()?), crate::paths::normalize(path));
        let parts = path.strip_prefix(&root).ok()?.components();
        let parts: Option<Vec<&str>> = parts.map(|c| c.as_os_str().to_str()).collect();
        parts.filter(|p| !p.is_empty()).map(|p| p.join("/"))
    }

    fn refuse(&self, path: &Path, message: impl Into<String>) -> DataError {
        let _ = self.changed.set(path.to_path_buf());
        DataError::Changed { path: path.to_path_buf(), message: message.into() }
    }

    /// Records `bytes` as the content of `path`, or compares them with what was recorded.
    fn see(&self, path: &Path, role: FileRole, bytes: &[u8]) -> Result<()> {
        let (sha256, key): ([u8; 32], _) = (Sha256::digest(bytes).into(), crate::paths::normalize(path));
        let seen = self.sha256_of(&key).or_else(|| {
            (self.root.get().is_none()).then(|| {
                let mut files = self.files.write().unwrap_or_else(|p| p.into_inner());
                files.entry(key).or_insert((role, sha256)).1
            })
        });
        match seen {
            Some(seen) if seen == sha256 => Ok(()),
            Some(_) => Err(self.refuse(path, "its content is different now")),
            None => Err(self.refuse(path, "it was not read then")),
        }
    }

    /// Notes that the picture `image`, an absolute path or a name from a list, is left out because of `file`.
    pub(crate) fn leave_out(&self, image: impl Into<PathBuf>, file: impl Into<PathBuf>, kind: IssueKind) {
        let left = LeftOut { image: image.into(), file: crate::paths::normalize(&file.into()), kind };
        self.left_out.lock().unwrap_or_else(|p| p.into_inner()).push(left);
    }

    /// [`crate::probe_size`] of a picture that is read completely for the log.
    pub(crate) fn probe_size(&self, image: &Path) -> Result<(u32, u32)> {
        let bytes = buffers::read_file(image)?;
        let size = self
            .see(image, FileRole::Image, &bytes)
            .and_then(|()| crate::image::probe_size_of(image, &bytes));
        buffers::recycle_file(bytes);
        size
    }
}

/// The log of this thread's [`open_recorded`].
pub(crate) fn current() -> Option<Arc<FileLog>> {
    CURRENT.with(|c| c.borrow().clone())
}

/// Sends the reads of this thread to `log` from now on.
pub(crate) fn log_this_thread(log: Arc<FileLog>) {
    CURRENT.with(|c| *c.borrow_mut() = Some(log));
}

/// Tells [`current`] the content of a file that is about to be used.
pub(crate) fn note(path: &Path, role: FileRole, bytes: &[u8]) -> Result<()> {
    current().map_or(Ok(()), |log| log.see(path, role, bytes))
}

/// The guarded [`std::fs::read`] of a label file, for [`current`] too.
pub(crate) fn read_label(path: &Path) -> std::io::Result<Vec<u8>> {
    let bytes = crate::guard::check(path).and_then(|()| std::fs::read(path))?;
    note(path, FileRole::Label, &bytes).map_err(std::io::Error::other)?;
    Ok(bytes)
}

/// The guarded [`std::fs::read_to_string`] of a list or of class names, for [`current`] too.
pub(crate) fn read_text(path: &Path) -> std::io::Result<String> {
    let text = crate::guard::check(path).and_then(|()| std::fs::read_to_string(path))?;
    note(path, FileRole::Description, text.as_bytes()).map_err(std::io::Error::other)?;
    Ok(text)
}

/// [`buffers::read_file`] of a picture of `ds`, whose bytes have to be those of its [`FileLog`] if it has one.
pub(crate) fn read_image_file(ds: &dyn Dataset, path: &Path) -> Result<Vec<u8>> {
    let Some(log) = ds.file_log() else { return buffers::read_file(path) };
    let bytes = buffers::read_file(path)
        .map_err(|e| log.refuse(path, format!("it cannot be read any more ({e})")))?;
    if let Err(e) = log.see(path, FileRole::Image, &bytes) {
        buffers::recycle_file(bytes);
        return Err(e);
    }
    Ok(bytes)
}

/// [`open_splits`](super::open_splits) for a run that has to show what it was trained on. Every file that the dataset is
/// made from is read whole, and its SHA-256 goes into the [`FileLog`] of the splits ([`Dataset::file_log`]). A file that is
/// only looked at to find out the format is not in the log. Later reads of a picture have to give
/// the same bytes. The scan cache, which only compares lengths and times, is not used, and pictures are always checked.
///
/// This reads all pictures, so it takes as long as reading the whole dataset does.
pub fn open_recorded(path: impl AsRef<Path>, opts: &OpenOptions, splits: &[Split]) -> Result<LoadedDataset> {
    let (path, opts) = (path.as_ref(), OpenOptions { verify_images: true, ..*opts });
    let log = Arc::new(FileLog::default());
    let of_thread = log.clone();
    // Own threads, each with the log, so no read on a thread of the shared pool can miss it.
    let pool = rayon::ThreadPoolBuilder::new()
        .thread_name(|i| format!("folo-record-{i}"))
        .start_handler(move |_| log_this_thread(of_thread.clone()))
        .build()
        .map_err(|e| DataError::Config(format!("cannot start the threads that read the dataset: {e}")))?;
    let opened = pool.install(|| super::open_splits(path, &opts, splits));
    drop(pool);
    if let Some(path) = log.changed.get() {
        return Err(log.refuse(path, "its content changed while the dataset was opened"));
    }
    let mut ds = opened?;
    let _ = log.root.set(ds.root.clone());
    for split in [&mut ds.train, &mut ds.val, &mut ds.test] {
        split.log = Some(log.clone());
    }
    Ok(ds)
}
