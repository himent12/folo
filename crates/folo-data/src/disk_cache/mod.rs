//! Decoded images kept on disk, for a dataset that is slow to decode and does not fit in memory
//! (what YOLO trainers call `cache=disk`).
//!
//! [`DiskImageCache`] keeps one `.fimg` file per image in a folder of its own: the decoded RGB pixels, shrunk first if
//! [`DiskCacheOptions::max_side`] says so. A hit is one read straight into the buffer of the returned
//! [`Image`]. [`CachedDataset`] puts the cache in front of any [`Dataset`](crate::Dataset), so a
//! [`DataLoader`](crate::DataLoader) can use it.
//!
//! - **An entry is used only if it is whole and up to date.** It records the length and the modification time of the
//!   image file, the `max_side` it was made with, and a checksum. If any of them does not match, the image is decoded
//!   again and the entry replaced.
//! - **Several threads and processes can share a folder.** An entry is written to a temporary file and renamed, so
//!   nobody reads half of one. After a crash or a power failure, a damaged entry fails its checksum.
//! - **The cache never makes an image unreadable.** If an entry cannot be written, the decoded image is still returned
//!   and [`DiskCacheStats::write_errors`] counts it.
//!
//! The files are in the module's own format, described in `entry.rs` and in docs/DATA.md (Disk cache of decoded images).

mod dataset;
mod entry;
mod index;

pub use dataset::CachedDataset;

use crate::augment::fit_rect_dims;
use crate::dataset::cache::Stamp;
use crate::error::{DataError, Result, bail_cfg};
use crate::image::{Image, read_image};
use entry::Tag;
use index::Index;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard};
use std::time::SystemTime;

crate::data_structs! {
    /// Settings of a [`DiskImageCache`].
    #[serde(default)]
    @default [Copy, Eq] DiskCacheOptions {
        pub max_side: Option<u32> => "Shrink an image whose longer side is above this to exactly this many pixels before storing it. Smaller images are stored as they are. `None` stores every image in full.",
        pub max_bytes: Option<u64> => "The most the entries may take on disk, or `None` for no limit.",
    }
    /// What a [`DiskImageCache`] did since it was opened, and what it holds.
    [Copy, Eq, Default] DiskCacheStats {
        pub hits: u64 => "Images read from the cache.",
        pub misses: u64 => "Images that had to be decoded: not in the cache, out of date or damaged.",
        pub stored: u64 => "Entries written.",
        pub evicted: u64 => "Entries removed to stay within `max_bytes`.",
        pub write_errors: u64 => "Entries that could not be written, for example because the disk is full.",
        pub entries: u64 => "Entries in the folder.",
        pub bytes: u64 => "Bytes these entries take.",
    }
    /// An image from a [`DiskImageCache`].
    @plain Clone, Debug, PartialEq CachedImage {
        pub image: Image => "The pixels, shrunk if `max_side` asked for it.",
        pub orig_size: [u32; 2] => "Size `[width, height]` of the decoded image, before shrinking.",
    }
}

/// Decoded images on disk. See the [module documentation](self).
///
/// ```no_run
/// use folo_data::disk_cache::{DiskCacheOptions, DiskImageCache};
///
/// # fn main() -> folo_data::Result<()> {
/// let options = DiskCacheOptions { max_side: Some(640), max_bytes: Some(200 << 30) };
/// let cache = DiskImageCache::open("D:/cache/coco", options)?;
/// let first = cache.get_or_decode("coco/images/000000000139.jpg".as_ref())?; // decodes and stores
/// let again = cache.get_or_decode("coco/images/000000000139.jpg".as_ref())?; // reads the stored pixels
/// assert_eq!(first, again);
/// println!("{:?}", cache.stats());
/// # Ok(())
/// # }
/// ```
#[derive(Debug)]
pub struct DiskImageCache {
    dir: PathBuf,
    options: DiskCacheOptions,
    index: Mutex<Index>,
}

impl DiskImageCache {
    /// Opens the cache in `dir`, creating the folder if needed. Entries from earlier runs are kept, except that the
    /// oldest go if they take more than `max_bytes`.
    ///
    /// Give each dataset and each `max_side` its own folder. An image has one entry, so two runs that share a folder but
    /// not `max_side` would replace each other's. The cache touches only files with the names it gives.
    ///
    /// Fails if the process has a [read guard](crate::guard) that refuses `dir`. In an allowed folder, an entry that the
    /// guard refuses is not read, and its image is decoded each time. The guard is about reading only: `max_bytes` and
    /// [`clear`](Self::clear) delete such an entry like any other.
    pub fn open(dir: impl Into<PathBuf>, options: DiskCacheOptions) -> Result<Self> {
        if options.max_side == Some(0) {
            bail_cfg!("the max_side of a disk cache must be at least 1");
        }
        let dir = dir.into();
        let io = |e| DataError::io(&dir, e);
        crate::guard::check(&dir).and_then(|()| std::fs::create_dir_all(&dir)).map_err(io)?;
        let mut index = Index::scan(&dir, SystemTime::now()).map_err(io)?;
        if let Some(max) = options.max_bytes {
            index.make_room(&dir, 0, max);
        }
        Ok(DiskImageCache { dir, options, index: Mutex::new(index) })
    }

    /// The folder that holds the entries.
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// The settings the cache was opened with.
    pub fn options(&self) -> DiskCacheOptions {
        self.options
    }

    /// The image file at `path`: from the cache, or decoded by [`read_image`] and stored for the next time.
    ///
    /// With `max_bytes`, a new entry takes the place of entries this cache has not used since it was opened, the oldest
    /// first. Entries it has used stay. So once the epoch's images fill the limit, the others are decoded every time;
    /// replacing entries instead would only rewrite the cache in each epoch.
    ///
    /// A file changed within the last two seconds is decoded but not stored. A second change that soon could leave its
    /// length and time as they were.
    pub fn get_or_decode(&self, path: &Path) -> Result<CachedImage> {
        let io = |e| DataError::io(path, e);
        // Taken before the pixels are read: if the file changes in between, the entry is out of date from the start.
        let meta = crate::guard::check(path).and_then(|()| std::fs::metadata(path)).map_err(io)?;
        let stamp = Stamp::of(&meta);
        let tag = stamp
            .map(|stamp| Tag::new(path, stamp, self.options.max_side))
            .filter(|tag| crate::guard::allowed(&entry::path(&self.dir, tag.key)));
        if let Some(tag) = &tag {
            let seen = self.index().look(tag.key);
            if let Some(found) = entry::read(&self.dir, tag) {
                self.index().hit(&self.dir, tag.key, seen, entry::file_len(&found.image));
                return Ok(found);
            }
            self.index().forget(&self.dir, tag.key, seen);
        } else {
            self.index().misses += 1;
        }
        let decoded = self.decode(path)?;
        if let Some(tag) = tag.filter(|_| stamp.is_some_and(|s| s.settled(SystemTime::now()))) {
            self.store(&tag, &decoded);
        }
        Ok(decoded)
    }

    fn decode(&self, path: &Path) -> Result<CachedImage> {
        let image = read_image(path)?;
        let (w, h) = (image.width, image.height);
        let image = match self.options.max_side {
            Some(max) if w.max(h) > max => {
                let (nw, nh) = fit_rect_dims(w, h, max, max);
                let small = crate::resize::resize(&image, nw, nh);
                crate::buffers::recycle(image.data);
                small
            }
            _ => image,
        };
        Ok(CachedImage { image, orig_size: [w, h] })
    }

    fn store(&self, tag: &Tag, decoded: &CachedImage) {
        let len = entry::file_len(&decoded.image);
        let reserved = self.index().reserve(&self.dir, tag.key, len, self.options.max_bytes);
        if let Some(reserved) = reserved {
            // Not under the lock: other threads go on reading and writing.
            let written = entry::write(&self.dir, tag, decoded).is_ok();
            self.index().finish(&self.dir, tag.key, reserved, written);
        }
    }

    /// What the cache did since it was opened, and what it holds. Entries that another process adds are counted once
    /// this one reads them.
    pub fn stats(&self) -> DiskCacheStats {
        self.index().stats()
    }

    /// Removes every entry, and what interrupted writes left behind. The folder and other files in it stay.
    pub fn clear(&self) -> Result<()> {
        self.index().clear(&self.dir).map_err(|e| DataError::io(&self.dir, e))
    }

    fn index(&self) -> MutexGuard<'_, Index> {
        self.index.lock().unwrap_or_else(|p| p.into_inner())
    }
}
