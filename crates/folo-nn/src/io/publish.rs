//! Atomic no-overwrite publishing ([`publish_new`], [`publish_free`]) from a reserved [`temp_path`].
//!
//! Uses `MoveFileExW` without `MOVEFILE_REPLACE_EXISTING` on Windows, `renameat2(RENAME_NOREPLACE)` on Linux
//! (falling back to `hard_link` + `remove_file` where unsupported, and on other Unixes), or `Unsupported`.

use std::io;
use std::path::{Path, PathBuf};

/// The start of every [`temp_path`] name.
pub const TEMP_PREFIX: &str = ".folo-";

/// Create and reserve an empty `.folo-<pid>-<n>.tmp` (≤ 41 chars) in `dir` for [`publish_new`].
pub fn temp_path(dir: &Path) -> io::Result<PathBuf> {
    super::create_unique_temp(|n| dir.join(format!("{TEMP_PREFIX}{}-{n}.tmp", std::process::id())))
        .map(|(p, _)| p)
}

/// Atomically move `tmp` to `path` only if `path` does not exist (`AlreadyExists` leaves `tmp` intact).
pub fn publish_new(tmp: &Path, path: &Path) -> io::Result<()> {
    move_new(tmp, path)
}

/// [`publish_new`] under the first free name of `name(1)`, `name(2)`, ...; returns the name taken.
pub fn publish_free(tmp: &Path, mut name: impl FnMut(u32) -> PathBuf) -> io::Result<PathBuf> {
    for n in 1.. {
        let p = name(n);
        match publish_new(tmp, &p) {
            Ok(()) => return Ok(p),
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {}
            Err(e) => return Err(e),
        }
    }
    unreachable!()
}

#[cfg(windows)]
fn move_new(from: &Path, to: &Path) -> io::Result<()> {
    use windows_sys::Win32::Storage::FileSystem::MoveFileExW;
    let (from, to) = (wide(from)?, wide(to)?);
    // Flags = 0: no REPLACE_EXISTING and no COPY_ALLOWED.
    // SAFETY: both are NUL-terminated UTF-16 buffers valid for the call; return value is checked.
    if unsafe { MoveFileExW(from.as_ptr(), to.as_ptr(), 0) } != 0 {
        Ok(())
    } else {
        Err(io::Error::last_os_error())
    }
}

/// NUL-terminated verbatim (`\\?\`) UTF-16 path so `MoveFileExW` handles paths longer than 260 chars.
#[cfg(windows)]
fn wide(p: &Path) -> io::Result<Vec<u16>> {
    use std::os::windows::ffi::OsStrExt;
    use std::path::{Component, Prefix};
    let abs = std::path::absolute(p)?;
    if abs.as_os_str().encode_wide().any(|c| c == 0) {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "the path holds a NUL character"));
    }
    let (prefix, skip) = match abs.components().next() {
        Some(Component::Prefix(x)) => match x.kind() {
            Prefix::Disk(_) => (r"\\?\", 0),
            Prefix::UNC(..) => (r"\\?\UNC", 1),
            _ => ("", 0),
        },
        _ => ("", 0),
    };
    Ok(prefix.encode_utf16().chain(abs.as_os_str().encode_wide().skip(skip)).chain(Some(0)).collect())
}

#[cfg(target_os = "linux")]
fn move_new(from: &Path, to: &Path) -> io::Result<()> {
    use std::ffi::{CString, c_char, c_int, c_uint};
    use std::os::unix::ffi::OsStrExt;
    unsafe extern "C" {
        fn renameat2(
            olddirfd: c_int,
            oldpath: *const c_char,
            newdirfd: c_int,
            newpath: *const c_char,
            flags: c_uint,
        ) -> c_int;
    }
    let c = |p: &Path| CString::new(p.as_os_str().as_bytes()).map_err(io::Error::from);
    let (old, new) = (c(from)?, c(to)?);
    // SAFETY: both are NUL-terminated C strings valid for the call; return value is checked.
    if unsafe { renameat2(-100, old.as_ptr(), -100, new.as_ptr(), 1) } == 0 {
        return Ok(());
    }
    let e = io::Error::last_os_error();
    match e.kind() {
        io::ErrorKind::Unsupported | io::ErrorKind::InvalidInput => link_new(from, to),
        _ => Err(e),
    }
}

#[cfg(all(unix, not(target_os = "linux")))]
fn move_new(from: &Path, to: &Path) -> io::Result<()> {
    link_new(from, to)
}

#[cfg(not(any(windows, unix)))]
fn move_new(_: &Path, to: &Path) -> io::Result<()> {
    Err(unsupported(to, io::Error::from(io::ErrorKind::Unsupported)))
}

#[cfg(unix)]
fn link_new(from: &Path, to: &Path) -> io::Result<()> {
    match std::fs::hard_link(from, to) {
        Ok(()) => {
            let _ = std::fs::remove_file(from);
            Ok(())
        }
        Err(e) if matches!(e.kind(), io::ErrorKind::Unsupported | io::ErrorKind::PermissionDenied) => {
            Err(unsupported(to, e))
        }
        Err(e) => Err(e),
    }
}

#[cfg(not(windows))]
fn unsupported(to: &Path, e: io::Error) -> io::Error {
    let dir = to.parent().unwrap_or(Path::new("."));
    io::Error::new(
        io::ErrorKind::Unsupported,
        format!(
            "the file system of {} cannot give a file a name without risking an overwrite (no rename that refuses an \
             existing name, no hard link: {e})",
            dir.display()
        ),
    )
}

#[cfg(test)]
mod tests {
    use folo_test_support::TestDir;

    use crate::io::dir_names;

    #[test]
    fn publishing_never_replaces_and_takes_the_next_free_name() {
        let dir = TestDir::new("nn-publish-free");
        let path = dir.join("m.onnx");
        let tmp = super::temp_path(dir.path()).unwrap();
        assert_eq!(std::fs::read(&tmp).unwrap(), b"");
        std::fs::write(&tmp, b"new").unwrap();
        std::fs::write(&path, b"old").unwrap();
        let err = super::publish_new(&tmp, &path).unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::AlreadyExists);
        assert_eq!(std::fs::read(&path).unwrap(), b"old");
        assert_eq!(std::fs::read(&tmp).unwrap(), b"new", "the temporary file stays for the caller");
        let name = |n: u32| dir.join(if n == 1 { "m.onnx".into() } else { format!("m-{n}.onnx") });
        assert_eq!(super::publish_free(&tmp, name).unwrap(), dir.join("m-2.onnx"));
        assert_eq!(std::fs::read(dir.join("m-2.onnx")).unwrap(), b"new");
        assert_eq!(dir_names(&dir), ["m-2.onnx", "m.onnx"]);
    }

    #[test]
    fn a_name_as_long_as_the_file_system_allows_is_published() {
        let dir = TestDir::new("nn-publish-long");
        let name = format!("{}.onnx", "q".repeat(250));
        let path = dir.join(&name);
        let tmp = super::temp_path(dir.path()).unwrap();
        let tmp_name = tmp.file_name().unwrap().to_string_lossy().into_owned();
        assert!(tmp_name.starts_with(super::TEMP_PREFIX) && tmp_name.ends_with(".tmp"), "{tmp_name}");
        assert!(format!("{}{}-{}.tmp", super::TEMP_PREFIX, u32::MAX, u64::MAX).len() <= 41);
        std::fs::write(&tmp, b"done").unwrap();
        super::publish_new(&tmp, &path).unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), b"done");
        assert_eq!(dir_names(&dir), [name]);
    }

    #[test]
    fn a_missing_folder_fails_before_any_work() {
        let dir = TestDir::new("nn-publish-missing");
        assert_eq!(super::temp_path(&dir.join("nope")).unwrap_err().kind(), std::io::ErrorKind::NotFound);
    }
}
