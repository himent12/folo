//! The `.fimg` file of one image. All numbers are little-endian:
//!
//! | bytes | what |
//! |---|---|
//! | 0..8 | `FOLOIMG` and a zero byte |
//! | 8..12 | `u32` format version ([`VERSION`]) |
//! | 12..16 | `u32` `max_side` (0: none) |
//! | 16..24 | `u64` length of the image file |
//! | 24..32 | `i64` modification time of the image file, in nanoseconds since 1970 |
//! | 32..48 | `u128` hash of the image file's absolute path and of `max_side`, which is also the name of the entry |
//! | 48..56 | `u32` width and height of the pixels |
//! | 56..64 | `u32` width and height of the decoded image, before shrinking |
//! | 64..80 | `u128` hash of bytes 0..64 and the pixels |
//! | 80.. | the pixels: `R G B`, rows top to bottom, no padding |

use super::CachedImage;
use crate::audit::Hasher128;
use crate::dataset::cache::Stamp;
use crate::image::Image;
use std::fs::File;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

const MAGIC: &[u8; 8] = b"FOLOIMG\0";
/// Raise it when the layout changes, or when decoding or resizing gives other pixels than before (a test below notices).
const VERSION: u32 = 1;
const TAG: usize = 48;
const SUMMED: usize = 64;
pub(super) const HEADER: usize = 80;
/// Pixels are read and hashed in pieces that fit in a CPU's level 2 cache.
const PIECE: usize = 256 << 10;
const EXTENSION: &str = ".fimg";
const TEMPORARY: &str = ".tmp";

crate::pub_structs! {
    /// The part of the header that is known before the pixels are: an entry is up to date if it starts with these bytes.
    pub(super) struct Tag { pub key: u128, bytes: [u8; TAG], }
}

impl Tag {
    /// The name of the entry for the image file `source`.
    pub fn key(source: &Path, max_side: Option<u32>) -> u128 {
        // The file the system opens: `a/link/../x` and `a/x` are two files when `link` points elsewhere, so `..` is only
        // taken out on Windows, which does so itself.
        let source = std::path::absolute(source).unwrap_or_else(|_| source.to_path_buf());
        let mut hash = Hasher128::new();
        hash.update(source.as_os_str().as_encoded_bytes());
        hash.update(&max_side.unwrap_or(0).to_le_bytes());
        hash.finish()
    }

    crate::short_fns!(pub fn new(source: &Path, stamp: Stamp, max_side: Option<u32>) -> Self => { let key = Self::key(source, max_side); let mut bytes = [0; TAG]; bytes[..8].copy_from_slice(MAGIC); bytes[8..12].copy_from_slice(&VERSION.to_le_bytes()); bytes[12..16].copy_from_slice(&max_side.unwrap_or(0).to_le_bytes()); bytes[16..24].copy_from_slice(&stamp.len.to_le_bytes()); bytes[24..32].copy_from_slice(&stamp.mtime.to_le_bytes()); bytes[32..].copy_from_slice(&key.to_le_bytes()); Tag { key, bytes } };);
}

crate::short_fns! {
    pub(super) fn path(dir: &Path, key: u128) -> PathBuf => dir.join(format!("{key:032x}{EXTENSION}")) => "The file of entry `key`.";
    fn temporary_name(key: u128, process: u32, n: u64) -> String => format!(".{key:032x}{EXTENSION}.{process}-{n}{TEMPORARY}") => "The name of an entry while it is written: write `n` of a process.";
    pub(super) fn temporary(dir: &Path, key: u128) -> PathBuf => { static SEQUENCE: AtomicU64 = AtomicU64::new(0); dir.join(temporary_name(key, std::process::id(), SEQUENCE.fetch_add(1, Ordering::Relaxed))) } => "A name in `dir` that no other write uses, for entry `key` while it is written.";
    pub(super) fn file_len(image: &Image) -> u64 => (HEADER + image.data.len()) as u64 => "Bytes the entry of `image` takes.";
}

crate::pub_enums! {
    /// What a file in the cache folder is, by its name.
    #[derive(Debug, PartialEq)]
    pub(super) enum Kind {
        Entry(u128), Temporary => "An entry being written, or left by a writer that was stopped.", Other => "Not a file of the cache.",
    }
}

pub(super) fn kind(name: &std::ffi::OsStr) -> Kind {
    let entry = |name: &str| {
        let hex = name.strip_suffix(EXTENSION)?;
        let digits = hex.len() == 32 && hex.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'));
        digits.then(|| u128::from_str_radix(hex, 16).ok())?
    };
    let Some(name) = name.to_str() else { return Kind::Other };
    if let Some(key) = entry(name) {
        return Kind::Entry(key);
    }
    let temporary = || {
        let (file, writer) = name.strip_prefix('.')?.strip_suffix(TEMPORARY)?.rsplit_once('.')?;
        let (process, n) = writer.split_once('-')?;
        Some(temporary_name(entry(file)?, process.parse().ok()?, n.parse().ok()?))
    };
    // These files get deleted, so the name must be exactly the one the cache gives: `parse` also takes `+1` and `01`.
    if temporary().is_some_and(|own| own == name) { Kind::Temporary } else { Kind::Other }
}

/// The entry that `tag` describes, or `None` when it is missing, out of date or damaged.
pub(super) fn read(dir: &Path, tag: &Tag) -> Option<CachedImage> {
    let mut file = File::open(path(dir, tag.key)).ok()?;
    let mut head = [0; HEADER];
    file.read_exact(&mut head).ok()?;
    if head[..TAG] != tag.bytes {
        return None;
    }
    let [width, height, orig_w, orig_h] =
        std::array::from_fn(|i| u32::from_le_bytes(std::array::from_fn(|b| head[TAG + 4 * i + b])));
    let len = (width as usize).checked_mul(height as usize)?.checked_mul(3)?;
    // Checked before the buffer is made: a damaged header may give any size.
    if len == 0
        || orig_w == 0
        || orig_h == 0
        || file.metadata().ok()?.len() != (HEADER as u64).checked_add(len as u64)?
    {
        return None;
    }
    let mut data = crate::buffers::scratch(len);
    let mut sum = Hasher128::new();
    sum.update(&head[..SUMMED]);
    let whole = data.chunks_mut(PIECE).try_for_each(|piece| {
        file.read_exact(piece)?;
        sum.update(piece);
        std::io::Result::Ok(())
    });
    if whole.is_err() || sum.finish().to_le_bytes() != head[SUMMED..] {
        crate::buffers::recycle(data);
        return None;
    }
    Some(CachedImage { image: Image { width, height, data }, orig_size: [orig_w, orig_h] })
}

/// Writes the entry of `tag` to a temporary file and renames it, replacing the entry that was there. The data is not
/// forced to the disk: after a power failure the checksum finds what is missing.
pub(super) fn write(dir: &Path, tag: &Tag, decoded: &CachedImage) -> std::io::Result<()> {
    let CachedImage { image, orig_size: [orig_w, orig_h] } = decoded;
    let mut head = [0; HEADER];
    head[..TAG].copy_from_slice(&tag.bytes);
    for (field, value) in
        head[TAG..SUMMED].as_chunks_mut::<4>().0.iter_mut().zip([image.width, image.height, *orig_w, *orig_h])
    {
        *field = value.to_le_bytes();
    }
    let mut sum = Hasher128::new();
    sum.update(&head[..SUMMED]);
    sum.update(&image.data);
    head[SUMMED..].copy_from_slice(&sum.finish().to_le_bytes());

    let temporary = temporary(dir, tag.key);
    // `create_new`: a process with the same id on another machine or in another container may share the folder.
    let written = {
        let mut file = File::create_new(&temporary)?;
        file.write_all(&head).and_then(|()| file.write_all(&image.data))
    };
    written.and_then(|()| std::fs::rename(&temporary, path(dir, tag.key))).inspect_err(|_| {
        let _ = std::fs::remove_file(&temporary);
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Entries from before a change of the decoder or the resize would go on giving the old pixels.
    #[test]
    fn new_pixels_need_a_new_version() {
        let mut sum = Hasher128::new();
        for name in ["s420.jpg", "s444.jpg", "progressive420.jpg"] {
            let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/jpeg").join(name);
            let image = crate::image::read_image(&path).unwrap();
            sum.update(&image.data);
            for side in [image.width.max(image.height) * 2 / 3, image.width.max(image.height) / 4] {
                let (w, h) = crate::augment::fit_rect_dims(image.width, image.height, side, side);
                sum.update(&crate::resize::resize(&image, w, h).data);
            }
        }
        let digest = sum.finish();
        assert_eq!(
            (VERSION, digest),
            (1, 0x466c_7f5d_4c22_d707_2879_aeb1_c1ff_6a1e),
            "other pixels ({digest:#034x}): raise VERSION, then update this test"
        );
    }

    #[test]
    fn only_the_names_the_cache_gives_are_its_files() {
        let key = 0x0123_4567_89ab_cdef_0000_0000_0000_00ff;
        let entry = path(Path::new(""), key).into_os_string().into_string().unwrap();
        assert_eq!(kind(entry.as_ref()), Kind::Entry(key));
        assert_eq!(kind(format!(".{entry}.12-3.tmp").as_ref()), Kind::Temporary);
        for other in [
            "photo.fimg",
            "photo.jpg",
            ".notes.tmp",
            &entry[1..],
            &entry.to_uppercase(),
            &format!("{entry}.12-3.tmp"),
            &format!("+{}", &entry[1..]),
        ] {
            assert_eq!(kind(other.as_ref()), Kind::Other, "{other}");
        }
        let writers = [
            "", "-", "backup", "12", "12-", "-3", "12-3-4", "12-3.4", "a-3", "12-b", "+12-3", "12-03",
            " 12-3",
        ];
        for writer in writers.into_iter().chain(["4294967296-0", "0-18446744073709551616"]) {
            assert_eq!(kind(format!(".{entry}.{writer}.tmp").as_ref()), Kind::Other, "{writer}");
        }
        assert_eq!(kind(format!(".{entry}.4294967295-18446744073709551615.tmp").as_ref()), Kind::Temporary);
    }
}
