//! Owner-only atomic file writes and OS file locks (`cloud/.lock` and `runs/<id>/cloud.lock`).

use std::fs::{File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use serde::Serialize;

use crate::error::{Error, Result};

/// Atomically writes `bytes` to `path` with owner-only permissions (0600 on Unix).
pub(crate) fn write_private(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    static N: AtomicU64 = AtomicU64::new(0);
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let tmp = path.with_file_name(format!(
        ".{name}.{}.{}.tmp",
        std::process::id(),
        N.fetch_add(1, Ordering::Relaxed)
    ));
    let mut opts = OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut opts, 0o600);
    let written = opts.open(&tmp).and_then(|mut f| f.write_all(bytes).and_then(|()| f.sync_all()));
    let brief = folo_nn::io::RenameRetry::BRIEF;
    written.and_then(|()| folo_nn::io::rename_over_with(&tmp, path, brief).map(drop)).inspect_err(|_| {
        let _ = std::fs::remove_file(&tmp);
    })
}

/// Serializes `val` as pretty JSON and writes it via [`write_private`], mapping IO errors to `Error::io`.
pub(crate) fn write_json_private<T: Serialize>(path: &Path, val: &T) -> Result<()> {
    let bytes = serde_json::to_vec_pretty(val).expect("cloud files serialize");
    write_private(path, &bytes).map_err(|e| Error::io(format!("writing {}: {e}", path.display())))
}

/// Acquires an exclusive OS lock on `path`, creating parent dirs and the file if needed.
pub(crate) fn lock(path: &Path) -> std::io::Result<File> {
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let file = OpenOptions::new().create(true).truncate(false).write(true).open(path)?;
    file.lock()?;
    Ok(file)
}

/// [`lock`] mapping IO errors to `Error::io`.
pub(crate) fn lock_io(path: &Path) -> Result<File> {
    lock(path).map_err(|e| Error::io(format!("locking {}: {e}", path.display())))
}

/// Exclusive handle on `runs/<id>/cloud.lock` held while a process follows a cloud run.
pub(crate) struct RunLock {
    _file: File,
}

/// Path to `runs/<id>/cloud.lock`.
pub(crate) fn run_lock_path(run_dir: &Path) -> PathBuf {
    run_dir.join("cloud.lock")
}

/// Non-blocking acquire of `run_dir`'s [`RunLock`] (`Ok(None)` if already held, `NotFound` if folder missing).
pub(crate) fn try_lock_run(run_dir: &Path) -> std::io::Result<Option<RunLock>> {
    let file = OpenOptions::new().create(true).truncate(false).write(true).open(run_lock_path(run_dir))?;
    match file.try_lock() {
        Ok(()) => Ok(Some(RunLock { _file: file })),
        Err(std::fs::TryLockError::WouldBlock) => Ok(None),
        Err(std::fs::TryLockError::Error(e)) => Err(e),
    }
}

/// Acquires `run_dir`'s [`RunLock`] or returns `409 run_active` / `Error::io`.
pub(crate) fn try_lock_run_io(run_dir: &Path, run_id: &str) -> Result<RunLock> {
    try_lock_run(run_dir)
        .map_err(|e| Error::io(format!("locking {}: {e}", run_lock_path(run_dir).display())))?
        .ok_or_else(|| crate::runs::followed_elsewhere(run_id))
}

/// Generates `n` cryptographically random bytes as lowercase hex.
pub(crate) fn random_hex(n: usize) -> std::io::Result<String> {
    let mut bytes = vec![0u8; n];
    getrandom::fill(&mut bytes).map_err(|e| std::io::Error::other(format!("no random bytes: {e}")))?;
    Ok(bytes.iter().map(|b| format!("{b:02x}")).collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use folo_test_support::TestDir;

    #[test]
    fn private_files_replace_whole_and_run_locks_exclude() {
        let dir = TestDir::new("cloud-files");
        let p = dir.join("cloud").join("connections.json");
        write_private(&p, b"one").unwrap();
        write_private(&p, b"two").unwrap();
        assert_eq!(std::fs::read(&p).unwrap(), b"two");
        #[cfg(unix)]
        assert_eq!(
            std::os::unix::fs::PermissionsExt::mode(&std::fs::metadata(&p).unwrap().permissions()) & 0o777,
            0o600
        );
        assert_eq!(std::fs::read_dir(p.parent().unwrap()).unwrap().count(), 1);

        let run = dir.join("run_1");
        assert_eq!(try_lock_run(&run).err().map(|e| e.kind()), Some(std::io::ErrorKind::NotFound));
        std::fs::create_dir_all(&run).unwrap();
        let held = try_lock_run(&run).unwrap().expect("free");
        assert!(try_lock_run(&run).unwrap().is_none());
        drop(held);
        assert!(try_lock_run(&run).unwrap().is_some());
        let hex = random_hex(32).unwrap();
        assert!(
            hex.len() == 64 && hex.bytes().all(|b| b.is_ascii_hexdigit()) && hex != random_hex(32).unwrap()
        );
    }
}
