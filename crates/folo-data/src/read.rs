//! Reading whole files, large ones with several threads.

use std::fs::File;
use std::io::{ErrorKind, Read, Result, Seek};
use std::path::Path;

/// A large file is read in pieces of this many bytes when it is read by several threads.
const PIECE: usize = 4 << 20;

crate::short_fns!(pub(crate) fn read_whole(path: &Path) -> Result<Vec<u8>> => read_open(&mut File::open(path)?) => "[`std::fs::read`]. A large file that comes from the file cache (or from a drive about as fast) is read by several\nthreads, because then copying is what takes the time.";);

/// [`read_whole`] for a file that was just opened.
pub(crate) fn read_open(file: &mut File) -> Result<Vec<u8>> {
    let len = file.metadata().map_or(0, |m| m.len());
    let len = usize::try_from(len).map_err(|_| ErrorKind::OutOfMemory)?;
    if len >= 4 * PIECE {
        if let Some(bytes) = read_in_pieces(file, len) {
            return Ok(bytes);
        }
        // On Windows, reads at a position move the cursor.
        file.rewind()?;
    }
    let mut out = Vec::new();
    out.try_reserve_exact(len)?;
    file.read_to_end(&mut out)?;
    Ok(out)
}

/// `None` when the file is slow to read or changing, or when a read fails: reading it in order then settles it.
fn read_in_pieces(file: &File, len: usize) -> Option<Vec<u8>> {
    use rayon::prelude::*;
    use std::mem::MaybeUninit;
    /// A disk that takes longer for the first piece would only have to seek between several readers.
    const FAST: std::time::Duration = std::time::Duration::from_millis(4);

    fn fill(file: &File, mut at: u64, piece: &mut [MaybeUninit<u8>]) -> Option<()> {
        for part in piece.chunks_mut(256 << 10) {
            part.fill(MaybeUninit::new(0));
            // SAFETY: every byte of `part` was just set, and `u8` has the layout of `MaybeUninit<u8>`.
            let mut left = unsafe { &mut *(part as *mut [MaybeUninit<u8>] as *mut [u8]) };
            while !left.is_empty() {
                let n = read_at(file, left, at).ok().filter(|&n| n > 0)?;
                left = &mut left[n..];
                at += n as u64;
            }
        }
        Some(())
    }

    if cfg!(not(any(unix, windows))) || crate::par::is_serial() || rayon::current_num_threads() < 2 {
        return None;
    }
    let mut out = Vec::new();
    out.try_reserve_exact(len).ok()?;
    let (first, rest) = out.spare_capacity_mut()[..len].split_at_mut_checked(PIECE)?;
    let start = std::time::Instant::now();
    fill(file, 0, first)?;
    if start.elapsed() > FAST {
        return None;
    }
    rest.par_chunks_mut(PIECE).enumerate().try_for_each_init(
        || for_thread(file),
        |file, (i, piece)| fill(file.as_ref().ok()?, (i as u64 + 1) * PIECE as u64, piece),
    )?;
    if read_at(file, &mut [0], len as u64).ok()? != 0 {
        return None;
    }
    // SAFETY: `first` and all of `rest`, so `len` bytes, were set.
    unsafe { out.set_len(len) };
    Some(out)
}

crate::short_fns! {
    #[cfg(unix)] fn read_at(file: &File, buf: &mut [u8], at: u64) -> Result<usize> => std::os::unix::fs::FileExt::read_at(file, buf, at);
    #[cfg(windows)] fn read_at(file: &File, buf: &mut [u8], at: u64) -> Result<usize> => std::os::windows::fs::FileExt::seek_read(file, buf, at);
    #[cfg(not(any(unix, windows)))] fn read_at(_: &File, _: &mut [u8], _: u64) -> Result<usize> => Err(ErrorKind::Unsupported.into());
    #[cfg(not(windows))] fn for_thread(file: &File) -> Result<&File> => Ok(file) => "What one of several threads reads `file` through. Its path is not opened again: that may be a newer file by now.";
}
/// What one of several threads reads `file` through: a handle of its own, because Windows lets only one read at a time
/// use a handle. It is made from `file`, not from its path, which may be a newer file by now.
#[cfg(windows)]
fn for_thread(file: &File) -> Result<File> {
    use std::os::windows::io::{AsRawHandle, FromRawHandle};
    use windows_sys::Win32::Foundation::{GENERIC_READ, INVALID_HANDLE_VALUE};
    use windows_sys::Win32::Storage::FileSystem::{
        FILE_SHARE_DELETE, FILE_SHARE_READ, FILE_SHARE_WRITE, ReOpenFile,
    };
    let share = FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE;
    // SAFETY: the handle belongs to `file`, which stays open during the call.
    let handle = unsafe { ReOpenFile(file.as_raw_handle(), GENERIC_READ, share, 0) };
    if handle == INVALID_HANDLE_VALUE {
        return Err(std::io::Error::last_os_error());
    }
    // SAFETY: the handle was just opened, and only the new `File` owns it.
    Ok(unsafe { File::from_raw_handle(handle) })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn large_files_are_read_exactly() {
        let dir = folo_test_support::TestDir::new("read-whole");
        for len in [0usize, 1000, (16 << 20) - 1, (17 << 20) + 12_345] {
            let (path, want) = (dir.join("f"), (0..len).map(|i| (i * 7 + i / 251) as u8).collect::<Vec<_>>());
            std::fs::write(&path, &want).unwrap();
            assert!(read_whole(&path).unwrap() == want, "{len}");
            let pieces = |len| read_in_pieces(&File::open(&path).unwrap(), len);
            assert!(pieces(len).is_none_or(|got| len >= PIECE && got == want), "{len}");
            // The file is longer or shorter than it was said to be.
            assert!(pieces(len + 1).is_none() && (len == 0 || pieces(len - 1).is_none()), "{len}");
            assert!(crate::par::serial(|| pieces(len)).is_none());
        }
        assert_eq!(read_whole(&dir.join("absent")).unwrap_err().kind(), ErrorKind::NotFound);
        assert_eq!(read_whole(dir.path()).is_err(), std::fs::read(dir.path()).is_err());
    }

    #[test]
    fn a_file_replaced_while_open_is_not_mixed_with_the_new_one() {
        let dir = folo_test_support::TestDir::new("read-replaced");
        let (path, newer, len) = (dir.join("f"), dir.join("newer"), 4 * PIECE + 17);
        std::fs::write(&path, vec![1; len]).unwrap();
        std::fs::write(&newer, vec![2; len]).unwrap();
        let mut file = File::open(&path).unwrap();
        std::fs::rename(&newer, &path).unwrap();
        for _ in 0..5 {
            assert!(read_in_pieces(&file, len).is_none_or(|got| got == vec![1; len]));
        }
        file.rewind().unwrap();
        assert!(read_open(&mut file).unwrap() == vec![1; len]);
        assert!(read_whole(&path).unwrap() == vec![2; len]);
    }
}
