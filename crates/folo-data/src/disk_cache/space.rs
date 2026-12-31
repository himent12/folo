//! Free space on a drive.

use std::path::Path;

/// Bytes this user can still write to the drive that holds the folder `dir`, or `None` if the system does not say.
#[cfg(windows)]
pub fn free_space(dir: &Path) -> Option<u64> {
    // Windows takes a path of more than 260 characters only in the form that `canonicalize` gives.
    ask(dir).or_else(|| ask(&std::fs::canonicalize(dir).ok()?))
}

#[cfg(windows)]
fn ask(dir: &Path) -> Option<u64> {
    use std::os::windows::ffi::OsStrExt;
    use std::ptr::null_mut;
    use windows_sys::Win32::Storage::FileSystem::GetDiskFreeSpaceExW;
    let name: Vec<u16> = dir.as_os_str().encode_wide().chain([0]).collect();
    let mut free = 0;
    // SAFETY: `name` ends with a zero, `free` is a writable `u64`, and the last two results may be left out.
    let ok = unsafe { GetDiskFreeSpaceExW(name.as_ptr(), &mut free, null_mut(), null_mut()) };
    (ok != 0).then_some(free)
}

/// Bytes this user can still write to the drive that holds the folder `dir`, or `None` if the system does not say.
#[cfg(unix)]
#[allow(clippy::unnecessary_cast)] // The fields are `u32` on some systems.
pub fn free_space(dir: &Path) -> Option<u64> {
    use std::os::unix::ffi::OsStrExt;
    let name = std::ffi::CString::new(dir.as_os_str().as_bytes()).ok()?;
    // SAFETY: `statvfs` is plain integers, for which all zeroes is a valid value.
    let mut stat: libc::statvfs = unsafe { std::mem::zeroed() };
    // SAFETY: `name` ends with a zero, and `stat` is a writable `statvfs`.
    if unsafe { libc::statvfs(name.as_ptr(), &mut stat) } != 0 {
        return None;
    }
    // Some file systems leave `f_frsize` at 0.
    let block = if stat.f_frsize > 0 { stat.f_frsize as u64 } else { stat.f_bsize as u64 };
    (stat.f_bavail as u64).checked_mul(block)
}

/// Bytes this user can still write to the drive that holds the folder `dir`, or `None` if the system does not say.
#[cfg(not(any(windows, unix)))]
pub fn free_space(_dir: &Path) -> Option<u64> {
    None
}

#[cfg(all(test, any(windows, unix)))]
mod tests {
    use super::*;

    #[test]
    fn free_space_is_known_for_short_and_long_paths() {
        let dir = folo_test_support::TestDir::new("free-space");
        let long = dir.join("a".repeat(150)).join("b".repeat(150));
        assert_eq!(free_space(&long), None);
        std::fs::create_dir_all(&long).unwrap();
        assert!(free_space(&dir).unwrap() > 0 && free_space(&long).unwrap() > 0);
    }
}
