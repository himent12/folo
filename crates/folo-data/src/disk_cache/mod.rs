//! Decoded images kept on disk, for a dataset that is slow to decode and does not fit in memory
//! (what YOLO trainers call `cache=disk`).
//!
//! [`DiskImageCache`] keeps one `.fimg` file per image in a folder of its own: the decoded RGB pixels, shrunk first if
//! [`DiskCacheOptions::max_side`] says so. A hit is one read straight into the buffer of the returned
//! [`Image`]. A [`DataLoader`](crate::DataLoader) uses it with [`CacheMode::Disk`](crate::CacheMode::Disk), and
//! [`CachedDataset`] puts it in front of any [`Dataset`](crate::Dataset).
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
mod loader;
mod space;

pub use dataset::CachedDataset;
pub(crate) use loader::LoaderCache;
pub use loader::{DISK_CACHE_SPARE, DiskCacheNeed};
pub use space::free_space;

use crate::augment::fit_rect_dims;
use crate::dataset::cache::Stamp;
use crate::error::{DataError, Result, bail_cfg};
use crate::image::{Image, read_image};
use entry::Tag;
use index::{End, Index};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard};
use std::time::{Duration, SystemTime};

const DAY: Duration = Duration::from_secs(24 * 3600);

crate::data_structs! {
    /// Settings of a [`DiskImageCache`].
    #[serde(default)]
    @default [Copy, Eq] DiskCacheOptions {
        pub max_side: Option<u32> => "Shrink an image whose longer side is above this to exactly this many pixels before storing it. Smaller images are stored as they are. `None` stores every image in full.",
        pub max_bytes: Option<u64> => "The most the entries may take on disk, or `None` for no limit.",
        pub min_free: Option<u64> => "Stop storing images when the drive would have less than this many bytes left, whoever filled it. `None` does not look, and neither does a system that does not say how much is free.",
        pub max_age_days: Option<u32> => "Delete entries that were written longer ago than this when the cache is opened, so that a folder does not keep the images of every dataset it ever saw. `None` keeps them.",
    }
    /// What a [`DiskImageCache`] did since it was opened, and what it holds.
    [Copy, Eq, Default] DiskCacheStats {
        pub hits: u64 => "Images read from the cache.",
        pub misses: u64 => "Images that had to be decoded: not in the cache, out of date or damaged.",
        pub stored: u64 => "Entries written.",
        pub evicted: u64 => "Entries removed to make room for others, within `max_bytes` and `min_free`.",
        pub write_errors: u64 => "Entries that could not be written, for example because the disk is full.",
        pub no_room: u64 => "Images that were not stored, because the entries in use leave no room within `max_bytes` and `min_free`.",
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
/// let options = DiskCacheOptions { max_side: Some(640), max_bytes: Some(200 << 30), ..Default::default() };
/// let cache = DiskImageCache::open("/path/to/cache/coco", options)?;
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
    /// [`free_space`], or the drive that a test imagines.
    space: fn(&Path) -> Option<u64>,
}

/// What the cache has of an image.
enum Found {
    Hit(CachedImage),
    /// With the tag of the entry to write, if the image may be stored.
    Miss(Option<Tag>),
}

impl DiskImageCache {
    /// Opens the cache in `dir`, creating the folder if needed. Entries from earlier runs are kept, except those above
    /// `max_age_days`, and the oldest if they take more than `max_bytes`.
    ///
    /// Datasets can share a folder, and so can caches with another `max_side`: an image has one entry for each. The cache
    /// touches only files with the names it gives.
    ///
    /// Fails if the process has a [read guard](crate::guard) that refuses `dir`. In an allowed folder, an entry that the
    /// guard refuses is not read, and its image is decoded each time. The guard is about reading only: `max_bytes` and
    /// [`clear`](Self::clear) delete such an entry like any other.
    pub fn open(dir: impl Into<PathBuf>, options: DiskCacheOptions) -> Result<Self> {
        if options.max_side == Some(0) {
            bail_cfg!("the max_side of a disk cache must be at least 1");
        }
        let dir = dir.into();
        Self::make_folder(&dir)?;
        let mut index = Index::scan(&dir, SystemTime::now(), options.max_age_days.map(|days| DAY * days))
            .map_err(|e| DataError::io(&dir, e))?;
        if let Some(max) = options.max_bytes {
            index.make_room(&dir, 0, max);
        }
        Ok(DiskImageCache { dir, options, index: Mutex::new(index), space: free_space })
    }

    fn make_folder(dir: &Path) -> Result<()> {
        crate::guard::check(dir)
            .and_then(|()| std::fs::create_dir_all(dir))
            .map_err(|e| DataError::io(dir, e))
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
    /// With `max_bytes` or `min_free`, a new entry takes the place of entries this cache has not used since it was opened,
    /// the oldest first. Entries it has used stay. So once the epoch's images fill the limit, the others are decoded every time;
    /// replacing entries instead would only rewrite the cache in each epoch.
    ///
    /// A file changed within the last two seconds is decoded but not stored. A second change that soon could leave its
    /// length and time as they were.
    pub fn get_or_decode(&self, path: &Path) -> Result<CachedImage> {
        let tag = match self.look(path)? {
            Found::Hit(image) => return Ok(image),
            Found::Miss(tag) => tag,
        };
        let decoded = self.decode(path)?;
        if let Some(tag) = tag
            && let Some(reserved) = self.reserve(&tag, &decoded)
        {
            self.write(&tag, reserved, &decoded);
        }
        Ok(decoded)
    }

    fn look(&self, path: &Path) -> Result<Found> {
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
                return Ok(Found::Hit(found));
            }
            self.index().forget(&self.dir, tag.key, seen);
        } else {
            self.index().misses += 1;
        }
        Ok(Found::Miss(tag.filter(|_| stamp.is_some_and(|s| s.settled(SystemTime::now())))))
    }

    fn decode(&self, path: &Path) -> Result<CachedImage> {
        let image = read_image(path)?;
        let orig_size = [image.width, image.height];
        let [w, h] = self.stored_size(orig_size);
        if [w, h] == orig_size {
            return Ok(CachedImage { image, orig_size });
        }
        let small = crate::resize::resize(&image, w, h);
        crate::buffers::recycle(image.data);
        Ok(CachedImage { image: small, orig_size })
    }

    /// The size at which an image of `[w, h]` pixels is stored.
    fn stored_size(&self, [w, h]: [u32; 2]) -> [u32; 2] {
        match self.options.max_side {
            Some(max) if w.max(h) > max => fit_rect_dims(w, h, max, max).into(),
            _ => [w, h],
        }
    }

    /// The most the folder may hold, when its entries take `on_disk` bytes of the drive and leave `free`.
    fn limit(&self, on_disk: u64, free: Option<u64>) -> Option<u64> {
        let by_space = self
            .options
            .min_free
            .zip(free)
            .map(|(min, free)| on_disk.saturating_add(free).saturating_sub(min));
        self.options.max_bytes.into_iter().chain(by_space).min()
    }

    /// Makes room for the entry of `decoded`, for [`Self::write`]. `None` if there is none, or if the entry is there or
    /// being written.
    fn reserve(&self, tag: &Tag, decoded: &CachedImage) -> Option<u64> {
        let mut index = self.index();
        let max = self.limit(index.on_disk(), self.free());
        index.reserve(&self.dir, tag.key, entry::file_len(&decoded.image), max)
    }

    /// Whether the entry of `tag`, of `len` bytes, is still to be made and would find room now.
    fn wants(&self, tag: &Tag, len: u64) -> bool {
        let mut index = self.index();
        let max = self.limit(index.on_disk(), self.free());
        index.wants(tag.key, len, max)
    }

    /// Free bytes of the drive, if `min_free` needs them. Asked each time, because other programs write to the drive too.
    /// It takes microseconds, and decoding an image milliseconds.
    fn free(&self) -> Option<u64> {
        self.options.min_free.and_then(|_| (self.space)(&self.dir))
    }

    /// Writes an entry. Not under the lock: other threads go on reading and writing.
    fn write(&self, tag: &Tag, reserved: u64, decoded: &CachedImage) {
        // Again, because the entries that made way may have been gone already, and other programs write too.
        let left = self.options.min_free.zip(self.free()).map(|(min, free)| free.saturating_sub(min));
        let end = if left.is_some_and(|left| left < entry::file_len(&decoded.image)) {
            End::NoRoom
        } else if entry::write(&self.dir, tag, decoded).is_ok() || entry::read(&self.dir, tag).is_some() {
            // On Windows, the rename can fail while another process puts the same entry there.
            End::Written
        } else {
            End::Failed
        };
        self.index().finish(&self.dir, tag.key, reserved, end);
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
