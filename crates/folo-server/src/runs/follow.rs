//! Reading an append-only JSONL file on from where the last read stopped.

use std::fs::{File, Metadata};
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom};
use std::time::SystemTime;

use crate::util::fnv1a;

const HASH_WINDOW: u64 = 512;

/// How much of a file has been read, and what tells that those bytes are still the same.
#[derive(Default)]
pub(super) struct Follow {
    id: Option<(u64, u64)>,
    offset: u64,
    file_len: u64,
    modified: Option<SystemTime>,
    prefix_hash: u64,
    tail_hash: u64,
}

impl Follow {
    crate::util::delegate_methods! {
        /// Bytes read so far, up to the end of a line.
        pub(super) fn offset(&self) -> u64 => self.offset;
    }

    /// True while `file` still starts with the bytes read so far: a file that was replaced or cut short has to be read
    /// again from its start. FOLO only appends to these files, so of bytes changed in place only the first and last 512
    /// read are checked, and the time of the last change while the length is the same.
    pub(super) fn holds(&self, file: &mut File, meta: &Metadata) -> bool {
        self.offset > 0
            && meta.len() >= self.offset
            && file_id(file, meta) == self.id
            && !(meta.len() == self.file_len && meta.modified().ok() != self.modified)
            && verify_windows(file, self.offset, self.prefix_hash, self.tail_hash)
    }

    /// Calls `on_line` with the position and the text of every complete line not read yet. A last line without its
    /// line ending may still be being written: it is returned, and read again the next time.
    pub(super) fn read_new(
        &mut self,
        file: &mut File,
        meta: &Metadata,
        mut on_line: impl FnMut(u64, &[u8]),
    ) -> Option<Vec<u8>> {
        let (mut unfinished, old_offset) = (None, self.offset);
        if meta.len() > self.offset && file.seek(SeekFrom::Start(self.offset)).is_ok() {
            let (mut reader, mut buf) = (BufReader::with_capacity(READ_BYTES, &mut *file), Vec::new());
            loop {
                buf.clear();
                match reader.read_until(b'\n', &mut buf) {
                    Ok(0) | Err(_) => break,
                    Ok(n) if buf.ends_with(b"\n") => {
                        on_line(self.offset, trim_line(&buf));
                        self.offset += n as u64;
                    }
                    Ok(_) => {
                        unfinished = Some(std::mem::take(&mut buf));
                        break;
                    }
                }
            }
        }
        (self.id, self.file_len, self.modified) = (file_id(file, meta), meta.len(), meta.modified().ok());
        if self.offset != old_offset {
            self.prefix_hash = hash_slice(file, 0, self.offset.min(HASH_WINDOW)).unwrap_or(0);
            let tail_start = self.offset.saturating_sub(HASH_WINDOW);
            self.tail_hash = hash_slice(file, tail_start, self.offset - tail_start).unwrap_or(0);
        }
        unfinished
    }
}

/// Bytes read from a history file at a time.
pub(super) const READ_BYTES: usize = 64 * 1024;

/// `line` without its line ending.
pub(super) fn trim_line(line: &[u8]) -> &[u8] {
    let l = line.strip_suffix(b"\n").unwrap_or(line);
    l.strip_suffix(b"\r").unwrap_or(l)
}

fn hash_slice(file: &mut File, start: u64, len: u64) -> Option<u64> {
    let (mut buf, n) = ([0u8; HASH_WINDOW as usize], usize::try_from(len).ok()?.min(HASH_WINDOW as usize));
    file.seek(SeekFrom::Start(start)).ok()?;
    file.read_exact(&mut buf[..n]).ok()?;
    Some(fnv1a(&buf[..n]))
}

fn verify_windows(file: &mut File, offset: u64, prefix_hash: u64, tail_hash: u64) -> bool {
    let tail_start = offset.saturating_sub(HASH_WINDOW);
    hash_slice(file, 0, offset.min(HASH_WINDOW)) == Some(prefix_hash)
        && hash_slice(file, tail_start, offset - tail_start) == Some(tail_hash)
}

/// The volume and the number of `file` on it. They stay the same while it grows, and a file renamed over it has others.
/// Windows may not know them, and on ReFS two files can share a number: then only the other checks of
/// [`Follow::holds`] tell a replaced file.
#[cfg(unix)]
fn file_id(_: &File, meta: &Metadata) -> Option<(u64, u64)> {
    use std::os::unix::fs::MetadataExt;
    Some((meta.dev(), meta.ino()))
}

#[cfg(windows)]
fn file_id(file: &File, _: &Metadata) -> Option<(u64, u64)> {
    use std::os::windows::io::AsRawHandle;
    use windows_sys::Win32::Storage::FileSystem::{BY_HANDLE_FILE_INFORMATION, GetFileInformationByHandle};
    let mut info = BY_HANDLE_FILE_INFORMATION::default();
    // SAFETY: `file` keeps its handle open during the call, which only writes to `info`.
    let known = unsafe { GetFileInformationByHandle(file.as_raw_handle(), &mut info) } != 0;
    let number = u64::from(info.nFileIndexHigh) << 32 | u64::from(info.nFileIndexLow);
    known.then_some((u64::from(info.dwVolumeSerialNumber), number))
}

#[cfg(not(any(unix, windows)))]
fn file_id(_: &File, _: &Metadata) -> Option<(u64, u64)> {
    None
}
