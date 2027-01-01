//! The cache of a [`DataLoader`](crate::DataLoader) with [`CacheMode::Disk`](crate::CacheMode::Disk).
//!
//! It keeps images at the size the loader gives them, and with each the size it had before. So the loader resizes
//! nothing, and still computes boxes and letterbox geometry from the original size, as [`crate::RamCache`] does. Where a
//! batch needs another size, the image is loaded from its file, because resizing twice gives other pixels.
//!
//! The drive never holds up a batch: a thread of its own writes the entries. While it is behind, images are loaded as
//! without a cache, and stored when they are loaded again.
//!
//! The loaders of one process that keep the same images in the same folder, such as those of several GPUs, share one
//! cache and its thread.

use super::entry::{self, Tag};
use super::index::End;
use super::{CachedImage, DiskCacheOptions, DiskImageCache, Found};
use crate::augment::{Fetched, FetchedSample, fit_rect_dims};
use crate::buffers;
use crate::dataset::Dataset;
use crate::error::{DataError, Result, bail_cfg};
use crate::image::{Image, Sample};
use crate::jpeg::RowStarts;
use crate::loader::LoaderConfig;
use crossbeam_channel::{Sender, bounded, unbounded};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, Weak};
use std::thread::JoinHandle;

/// Free space that a loader's disk cache leaves on the drive, for checkpoints and other programs.
pub const DISK_CACHE_SPARE: u64 = 10 << 30;
/// So that the tests store images on a full drive too.
#[cfg(test)]
const SPARE: u64 = 0;
#[cfg(not(test))]
const SPARE: u64 = DISK_CACHE_SPARE;
/// As for dataset scans: long enough that a dataset in use is decoded again only now and then.
const MAX_AGE_DAYS: u32 = 60;
/// Bytes of pixels that may wait for the drive. Larger images are not kept.
const MAX_QUEUED: u64 = 128 << 20;

crate::data_structs! {
    /// How much of a dataset the disk cache of a loader holds, and what the rest needs.
    [Copy, Eq, Default] DiskCacheNeed {
        pub images: u64 => "Images of the dataset that the cache keeps: those that have a file, except large JPEGs where it would store them in full, because decoding what a batch shows of them is faster than reading all pixels, and images whose pixels take more than 128 MiB.",
        pub stored: u64 => "Those that have an entry. It may turn out to be out of date.",
        pub bytes: u64 => "Bytes that the entries of all these images take. An image of unknown size counts as a square of `max_side`, or as nothing without `max_side`.",
        pub missing_bytes: u64 => "The part of `bytes` that is not stored yet.",
        pub limit: Option<u64> => "The most the folder may hold now, from `max_bytes`, `min_free` and the free space of the drive. `None` for no limit. Entries of other datasets make way, and what is stored of this one stays.",
    }
}

impl DiskCacheNeed {
    /// Whether all images fit. The images that do not are decoded every time.
    pub fn fits(&self) -> bool {
        self.limit.is_none_or(|limit| self.bytes <= limit)
    }
}

enum Job {
    /// The tag of an entry, what [`DiskImageCache::reserve`] returned, and the image.
    Write(Tag, u64, CachedImage),
    /// Answers when everything before it is written.
    Flush(Sender<()>),
}

/// Folder, `max_side` and `largest` of a cache.
type Key = (PathBuf, Option<u32>, u32);
/// The caches of this process, for other loaders with the same key.
static OPEN: Mutex<Vec<(Key, Weak<LoaderCache>)>> = Mutex::new(Vec::new());

pub(crate) struct LoaderCache {
    cache: Arc<DiskImageCache>,
    /// The long side of the largest batch.
    largest: u32,
    /// Bytes that wait to be written.
    queued: Arc<AtomicU64>,
    /// `None` only while it is dropped.
    writer: Option<(Sender<Job>, JoinHandle<()>)>,
    /// The writer waits while a test holds it.
    #[cfg(test)]
    pause: Arc<Mutex<()>>,
}

/// Two containers can share a folder and a process ID. Retry a name collision, leaving the other probe alone.
fn probe_writable(mut next: impl FnMut() -> PathBuf) -> std::io::Result<()> {
    let mut retries = 16;
    loop {
        let path = next();
        match std::fs::File::create_new(&path) {
            Ok(file) => {
                drop(file);
                return std::fs::remove_file(path);
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists && retries > 0 => retries -= 1,
            Err(e) => return Err(e),
        }
    }
}

impl LoaderCache {
    /// The cache of a loader of `ds` with `cfg`, whose batches have the size `output`, or up to `largest` with
    /// `multi_scale`.
    pub fn open(cfg: &LoaderConfig, output: [u32; 2], largest: u32, ds: &dyn Dataset) -> Result<Arc<Self>> {
        let Some(dir) = &cfg.cache_dir else {
            bail_cfg!("the disk cache needs a folder: set `cache_dir` along with `CacheMode::Disk`");
        };
        // Multi-scale batches and a fixed rectangle need many sizes, or one that `max_side` cannot describe.
        let max_side = (cfg.multi_scale == 0.0 && output[0] == output[1]).then_some(output[0]);
        let key = (std::path::absolute(dir).map_err(|e| DataError::io(dir, e))?, max_side, largest);
        let mut open = OPEN.lock().unwrap_or_else(|p| p.into_inner());
        open.retain(|(_, cache)| cache.strong_count() > 0);
        let shared = open.iter().find(|(k, _)| *k == key).and_then(|(_, cache)| cache.upgrade());
        let cache = match shared {
            Some(cache) => {
                // It may have been deleted or replaced since.
                DiskImageCache::make_folder(dir)?;
                cache
            }
            None => {
                let options = DiskCacheOptions {
                    max_side,
                    max_bytes: None,
                    min_free: Some(SPARE),
                    max_age_days: Some(MAX_AGE_DAYS),
                };
                let cache = Arc::new(Self::new(DiskImageCache::open(dir, options)?, largest)?);
                open.push((key, Arc::downgrade(&cache)));
                cache
            }
        };
        // Otherwise every epoch would decode every image, and nothing would say why.
        probe_writable(|| entry::temporary(dir, 0)).map_err(|e| {
            DataError::Config(format!("the disk cache cannot write to {}: {e}", dir.display()))
        })?;
        drop(open);
        cache.claim(ds);
        Ok(cache)
    }

    fn new(cache: DiskImageCache, largest: u32) -> Result<Self> {
        let (cache, queued) = (Arc::new(cache), Arc::new(AtomicU64::new(0)));
        let (tx, rx) = unbounded::<Job>();
        let (to, waiting) = (cache.clone(), queued.clone());
        #[cfg(test)]
        let pause = Arc::new(Mutex::new(()));
        #[cfg(test)]
        let held = pause.clone();
        let write = move |job| match job {
            Job::Write(tag, reserved, decoded) => {
                #[cfg(test)]
                drop(held.lock().unwrap());
                to.write(&tag, reserved, &decoded);
                waiting.fetch_sub(decoded.image.data.len() as u64, Relaxed);
                buffers::recycle(decoded.image.data);
            }
            Job::Flush(done) => drop(done),
        };
        let thread = std::thread::Builder::new()
            .name("folo-image-cache".into())
            // Its buffers go back to the workers.
            .spawn(move || buffers::pooled(|| rx.into_iter().for_each(write)))
            .map_err(|e| DataError::Config(format!("the disk cache cannot start its thread: {e}")))?;
        Ok(LoaderCache {
            cache,
            largest,
            queued,
            writer: Some((tx, thread)),
            #[cfg(test)]
            pause,
        })
    }

    pub fn cache(&self) -> &Arc<DiskImageCache> {
        &self.cache
    }

    /// The file of image `index` and the length of its entry, if the cache keeps that image. An image of unknown size
    /// counts as a square of `max_side`, or as nothing without it.
    fn keeps<'a>(&self, ds: &'a dyn Dataset, index: usize) -> Option<(&'a Path, u64)> {
        let path = ds.encoded_image(index)?;
        let (size, max_side) = (ds.image_size(index), self.cache.options.max_side);
        let large = || size.is_some_and(|(w, h)| w.max(h) > self.largest);
        let jpeg = || {
            path.extension().is_some_and(|e| e.eq_ignore_ascii_case("jpg") || e.eq_ignore_ascii_case("jpeg"))
        };
        if max_side.is_none() && jpeg() && large() {
            return None;
        }
        let square = [max_side.unwrap_or(0); 2];
        let [w, h] = size.map_or(square, |(w, h)| self.cache.stored_size([w, h])).map(u64::from);
        let pixels = w * h * 3;
        (pixels <= MAX_QUEUED).then_some((path, entry::HEADER as u64 + pixels))
    }

    /// Keeps the entries of `ds` from making way for others: every epoch reads them.
    fn claim(&self, ds: &dyn Dataset) {
        let mut index = self.cache.index();
        for (path, _) in (0..ds.len()).filter_map(|i| self.keeps(ds, i)) {
            index.claim(Tag::key(path, self.cache.options.max_side));
        }
    }

    /// How much of `ds` the cache holds, and whether the rest fits.
    pub fn need(&self, ds: &dyn Dataset) -> DiskCacheNeed {
        let index = self.cache.index();
        let mut need = DiskCacheNeed::default();
        for (path, len) in (0..ds.len()).filter_map(|i| self.keeps(ds, i)) {
            let stored = index.contains(Tag::key(path, self.cache.options.max_side));
            need.images += 1;
            need.stored += u64::from(stored);
            need.bytes += len;
            need.missing_bytes += if stored { 0 } else { len };
        }
        let limit = self.cache.limit(index.on_disk(), self.cache.free());
        need.limit = limit.map(|limit| limit.max(need.bytes - need.missing_bytes));
        need
    }

    /// Sample `index` of `ds` for an output of `size`: once it is resized to that, the same as from
    /// [`FetchedSample::load`], which gets the `notes`.
    pub fn fetch(
        &self,
        ds: &dyn Dataset,
        index: usize,
        size: [u32; 2],
        notes: Option<&Arc<RowStarts>>,
    ) -> Result<FetchedSample> {
        let Some((path, len)) = self.keeps(ds, index) else { return FetchedSample::load(ds, index, notes) };
        let CachedImage { image, orig_size } = match self.cache.look(path)? {
            Found::Hit(found) => found,
            // Only an image that will be stored is worth decoding as a whole.
            Found::Miss(Some(tag)) if self.queue_takes(len) && self.cache.wants(&tag, len) => {
                let decoded = self.cache.decode(path)?;
                self.store(tag, &decoded);
                decoded
            }
            Found::Miss(_) => return FetchedSample::load(ds, index, notes),
        };
        let stored = [image.width, image.height];
        let fitted = fit_rect_dims(orig_size[0], orig_size[1], size[0], size[1]);
        if stored != orig_size && stored != <[u32; 2]>::from(fitted) {
            buffers::recycle(image.data);
            return FetchedSample::load(ds, index, notes);
        }
        let (boxes, weights) = (ds.boxes(index).to_vec(), ds.weights(index).map(<[f32]>::to_vec));
        Ok(FetchedSample::Owned(Fetched { index, sample: Sample { image, boxes, weights }, orig_size }))
    }

    fn queue_takes(&self, len: u64) -> bool {
        self.queued.load(Relaxed) + len <= MAX_QUEUED + entry::HEADER as u64
    }

    /// Hands a copy of `decoded` to the writer, unless the queue is full by now.
    fn store(&self, tag: Tag, decoded: &CachedImage) {
        let Image { width, height, data } = &decoded.image;
        let len = data.len() as u64;
        // Added first, so that workers which arrive together cannot all take the last place.
        if self.queued.fetch_add(len, Relaxed) + len > MAX_QUEUED {
            self.queued.fetch_sub(len, Relaxed);
            return;
        }
        let Some(reserved) = self.cache.reserve(&tag, decoded) else {
            self.queued.fetch_sub(len, Relaxed);
            return;
        };
        let mut copy = buffers::scratch(data.len());
        copy.copy_from_slice(data);
        let image = Image { width: *width, height: *height, data: copy };
        let key = tag.key;
        if !self.send(Job::Write(tag, reserved, CachedImage { image, orig_size: decoded.orig_size })) {
            self.queued.fetch_sub(len, Relaxed);
            self.cache.index().finish(&self.cache.dir, key, reserved, End::Failed);
        }
    }

    /// Returns whether the writer is there to take `job`. It ends early only if it panics.
    fn send(&self, job: Job) -> bool {
        self.writer.as_ref().is_some_and(|(tx, _)| tx.send(job).is_ok())
    }

    /// Waits until the images that were loaded so far are written.
    pub fn flush(&self) {
        let (done, written) = bounded(0);
        if self.send(Job::Flush(done)) {
            // Ends with an error, because the writer only drops its side.
            let _ = written.recv();
        }
    }
}

impl Drop for LoaderCache {
    /// Writes what still waits, so that the next run finds it.
    fn drop(&mut self) {
        if let Some((tx, thread)) = self.writer.take() {
            drop(tx);
            let _ = thread.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::DiskCacheStats;
    use super::*;
    use crate::dataset::{FileDataset, InMemoryDataset, Split};
    use crate::test_util::noisy_image;
    use crate::{AugmentConfig, BBox, Batch, CacheMode, DataLoader, ImageEntry, ImageFormat, encode};
    use folo_test_support::TestDir;
    use std::time::{Duration, SystemTime};

    /// Wide, square and tall images on both sides of [`SIDE`].
    const SHAPES: [[u32; 2]; 7] = [[210, 118], [96, 96], [60, 131], [64, 40], [300, 61], [31, 50], [96, 54]];
    const SIDE: u32 = 96;

    fn is_png(i: usize) -> bool {
        i.is_multiple_of(3)
    }

    fn dataset(dir: &Path, images: usize) -> Arc<dyn Dataset> {
        let entry = |i: usize| {
            let [w, h] = SHAPES[i % SHAPES.len()];
            let (path, format) = if is_png(i) {
                (dir.join(format!("{i}.png")), ImageFormat::Png)
            } else {
                (dir.join(format!("{i}.JPG")), ImageFormat::Jpeg(90))
            };
            std::fs::write(&path, encode(&noisy_image(i as u64, w, h), format).unwrap()).unwrap();
            // The cache does not store files that have just changed.
            let hour_ago = SystemTime::now() - Duration::from_secs(3600);
            std::fs::File::options().write(true).open(&path).unwrap().set_modified(hour_ago).unwrap();
            let at = 0.3 + 0.4 * i as f32 / images as f32;
            ImageEntry {
                image: path,
                label: None,
                boxes: vec![BBox::new(0, at, 0.5, 0.4, 0.5), BBox::new(1, 0.5, at, 0.2, 0.3)],
                weights: Some(vec![0.25 + 0.5 * at, 1.0]),
                size: Some((w, h)),
            }
        };
        let classes = vec!["a".into(), "b".into()];
        Arc::new(FileDataset::new(Split::Train, classes, (0..images).map(entry).collect()))
    }

    fn cfg(cache_dir: &Path) -> LoaderConfig {
        LoaderConfig {
            batch_size: 4,
            imgsz: SIDE,
            workers: 3,
            seed: 7,
            u8_images: true,
            cache: CacheMode::Disk,
            cache_dir: Some(cache_dir.to_path_buf()),
            ..Default::default()
        }
    }

    fn epoch(loader: &DataLoader, epoch: u32) -> Vec<Batch> {
        loader.epoch(epoch).map(|b| b.unwrap()).collect()
    }

    /// The most that [`drive`] holds, and the entry of an image of [`SIDE`] x [`SIDE`], such as 1, 8 and 15.
    const DRIVE: u64 = 1 << 20;
    const LEN: u64 = 80 + 3 * (SIDE * SIDE) as u64;

    /// The free space of a small drive that holds only the folder of the cache.
    fn drive(dir: &Path) -> Option<u64> {
        let files = std::fs::read_dir(dir).ok()?;
        DRIVE.checked_sub(files.filter_map(|f| Some(f.ok()?.metadata().ok()?.len())).sum())
    }

    /// The cache of `ds` in `dir/cache` on a [`drive`] of its own.
    fn open(dir: &Path, ds: &dyn Dataset, options: DiskCacheOptions) -> LoaderCache {
        let mut images = DiskImageCache::open(dir.join("cache"), options).unwrap();
        images.space = drive;
        let cache = LoaderCache::new(images, SIDE).unwrap();
        cache.claim(ds);
        cache
    }

    /// Options for the training size that leave `room` bytes for new entries in an empty folder.
    fn room(room: u64) -> DiskCacheOptions {
        DiskCacheOptions { max_side: Some(SIDE), min_free: Some(DRIVE - room), ..Default::default() }
    }

    /// Once everything is written.
    fn stats(cache: &LoaderCache) -> DiskCacheStats {
        cache.flush();
        assert_eq!(cache.queued.load(Relaxed), 0);
        cache.cache.stats()
    }

    /// Loads image `i`, which must be right, and says whether it was read or decoded as a whole.
    fn load(cache: &LoaderCache, ds: &dyn Dataset, i: usize) -> bool {
        let got = cache.fetch(ds, i, [SIDE; 2], None).unwrap();
        let whole = matches!(got, FetchedSample::Owned(_));
        let want = FetchedSample::load(ds, i, None).unwrap().into_fit_rect([SIDE; 2]).unwrap();
        assert!(*got.into_fit_rect([SIDE; 2]).unwrap().image() == *want.image());
        whole
    }

    fn pixels(sample: FetchedSample) -> Image {
        sample.into_decoded().unwrap().image().clone()
    }

    /// Pixels, boxes, weights, original sizes and letterbox geometry, while the cache fills, once it is full, and in a
    /// later run.
    #[test]
    fn batches_are_the_same_with_and_without_the_cache() {
        let dir = TestDir::new("disk-cache-batches");
        let ds = dataset(&dir, 23);
        let mixed = AugmentConfig { mixup: 0.4, copy_paste: 0.4, degrees: 5.0, ..AugmentConfig::default() };
        let single = AugmentConfig { mosaic: 0.0, ..AugmentConfig::default() };
        for (i, augment) in [None, Some(mixed), Some(single)].into_iter().enumerate() {
            for (multi_scale, rect) in [(0.0, false), (0.0, true), (0.5, false), (0.5, true)] {
                let folder = dir.join(format!("cache-{i}-{multi_scale}-{rect}"));
                let cfg = LoaderConfig { augment, multi_scale, rect, ..cfg(&folder) };
                let plain =
                    DataLoader::new(ds.clone(), LoaderConfig { cache: CacheMode::None, ..cfg.clone() });
                let plain = plain.unwrap();
                let want = [0, 1, 2].map(|e| epoch(&plain, e));
                assert!(want.iter().flatten().any(|b| b.target_weights.is_some()));
                let first = DataLoader::new(ds.clone(), cfg.clone()).unwrap();
                assert!([0, 1, 2].map(|e| epoch(&first, e)) == want, "{augment:?} {multi_scale} {rect}");
                // With `multi_scale`, up to 160 px here, larger JPEGs are not kept.
                let large = |i: &usize| !is_png(*i) && SHAPES[i % 7].iter().any(|&side| side > 160);
                let kept = 23 - if multi_scale > 0.0 { (0..23).filter(large).count() } else { 0 };
                assert_eq!(first.disk_cache_need().unwrap().images, kept as u64);
                let cache = first.disk_cache().unwrap().clone();
                drop(first);
                let done = cache.stats();
                assert_eq!((done.stored, done.entries, done.write_errors), (kept as u64, kept as u64, 0));

                let later = DataLoader::new(ds.clone(), LoaderConfig { workers: 0, ..cfg }).unwrap();
                let need = later.disk_cache_need().unwrap();
                assert_eq!((need.stored, need.missing_bytes), (kept as u64, 0));
                assert!(epoch(&later, 1) == want[1]);
                let stats = later.disk_cache().unwrap().stats();
                assert!(stats.misses == 0 && stats.hits >= kept as u64, "{stats:?}");
            }
        }
    }

    #[test]
    fn a_fixed_rectangle_gives_the_same_batches() {
        let dir = TestDir::new("disk-cache-rectangle");
        let ds = dataset(&dir, 9);
        for size in [[96, 64], [40, 104]] {
            let run = |cache| {
                let loader =
                    DataLoader::new_rect(ds.clone(), LoaderConfig { cache, ..cfg(&dir) }, size).unwrap();
                [0, 1].map(|e| epoch(&loader, e))
            };
            assert!(run(CacheMode::Disk) == run(CacheMode::None));
        }
    }

    /// Only images above the training size are shrunk, and one that a batch needs at another size comes from its file.
    #[test]
    fn images_are_kept_at_the_training_size() {
        let dir = TestDir::new("disk-cache-kept");
        let ds = dataset(&dir, 7);
        for pass in 0..2 {
            let cache = LoaderCache::open(&cfg(&dir.join("cache")), [SIDE; 2], SIDE, &*ds).unwrap();
            for (i, [w, h]) in SHAPES.into_iter().enumerate() {
                let stored = cache.cache.stored_size([w, h]);
                assert_eq!(stored == [w, h], w.max(h) <= SIDE);
                assert_eq!(stored[0].max(stored[1]), w.max(h).min(SIDE));
                let FetchedSample::Owned(got) = cache.fetch(&*ds, i, [SIDE; 2], None).unwrap() else {
                    panic!()
                };
                assert_eq!(
                    ([got.sample.image.width, got.sample.image.height], got.orig_size),
                    (stored, [w, h])
                );
                let whole = FetchedSample::load(&*ds, i, None).unwrap().into_fit_rect([SIDE; 2]).unwrap();
                assert!(
                    *whole.image() == *FetchedSample::Owned(got).into_fit_rect([SIDE; 2]).unwrap().image()
                );
                cache.flush();
                let other = pixels(cache.fetch(&*ds, i, [SIDE, 32], None).unwrap());
                let exact = stored == <[u32; 2]>::from(fit_rect_dims(w, h, SIDE, 32));
                assert_eq!([other.width, other.height], if exact { stored } else { [w, h] });
            }
            let need = cache.need(&*ds);
            assert_eq!((need.images, need.stored, need.missing_bytes), (7, 7, 0));
            let stats = stats(&cache);
            assert_eq!((need.bytes, stats.stored), (stats.bytes, if pass == 0 { 7 } else { 0 }));
        }
    }

    #[test]
    fn the_need_counts_what_is_missing() {
        let dir = TestDir::new("disk-cache-need");
        let ds = &*dataset(&dir, 7);
        // In full: all but the JPEG of 300 x 61 and the one of 60 x 131.
        let len = |i: usize| 80 + u64::from(SHAPES[i][0] * SHAPES[i][1] * 3);
        let bytes = [0, 1, 3, 5, 6].into_iter().map(len).sum();
        let full = open(&dir, ds, DiskCacheOptions::default());
        let none = DiskCacheNeed { images: 5, bytes, missing_bytes: bytes, ..Default::default() };
        assert!(full.need(ds) == none && none.fits());
        for i in 0..3 {
            load(&full, ds, i);
        }
        let (need, stored) = (full.need(ds), len(0) + len(1));
        assert_eq!((need.stored, need.bytes, need.missing_bytes), (2, bytes, bytes - stored));
        assert_eq!(stats(&full).stored, 2);
        let need = |options| open(&dir, ds, options).need(ds);
        // The limit is never below what is stored already.
        let tight = need(DiskCacheOptions { min_free: Some(DRIVE), ..Default::default() });
        assert_eq!((tight.stored, tight.limit, tight.fits()), (2, Some(stored), false));
        let roomy = need(DiskCacheOptions { min_free: Some(DRIVE - bytes), ..Default::default() });
        assert_eq!((roomy.limit, roomy.fits()), (Some(bytes), true));
        // Another size has entries of its own in the same folder, and the others make way for them.
        let small = DiskCacheOptions { max_side: Some(50), max_bytes: Some(bytes / 2), ..Default::default() };
        let small = need(small);
        assert_eq!((small.images, small.stored, small.limit, small.fits()), (7, 0, Some(bytes / 2), true));
        assert!(!need(DiskCacheOptions { max_bytes: Some(bytes / 2), ..Default::default() }).fits());
    }

    /// No batch waits for a drive that is behind, and the queue never holds more than its limit.
    #[test]
    fn images_are_loaded_as_without_a_cache_while_the_queue_is_full() {
        let dir = TestDir::new("disk-cache-queue");
        let ds = &*dataset(&dir, 16);
        let cache = open(&dir, ds, room(DRIVE));
        cache.queued.store(MAX_QUEUED, Relaxed);
        // The pixels of a JPEG stay encoded, as without a cache.
        assert!(!load(&cache, ds, 1) && !load(&cache, ds, 1) && cache.need(ds).stored == 0);

        // Many workers that all find room for the one image that still fits.
        let before = MAX_QUEUED - LEN * 3 / 2;
        cache.queued.store(before, Relaxed);
        let paused = cache.pause.lock().unwrap();
        let start = std::sync::Barrier::new(3);
        std::thread::scope(|scope| {
            for i in [1, 8, 15] {
                let (cache, start) = (&cache, &start);
                scope.spawn(move || {
                    start.wait();
                    load(cache, ds, i);
                });
            }
        });
        assert_eq!((cache.need(ds).stored, cache.queued.load(Relaxed)), (1, before + LEN - 80));
        drop(paused);
        cache.flush();
        assert_eq!(cache.queued.swap(0, Relaxed), before);
        assert!(load(&cache, ds, 1) && load(&cache, ds, 8) && load(&cache, ds, 15));
        assert_eq!(stats(&cache).stored, 3);

        // An image that is larger than the whole queue is left out from the start.
        let huge = |name: &str| ImageEntry {
            image: dir.join(name),
            label: None,
            boxes: Vec::new(),
            weights: None,
            size: Some((8192, 8192)),
        };
        let huge = FileDataset::new(Split::Train, vec!["a".into()], vec![huge("huge.png"), huge("huge.jpg")]);
        assert_eq!(open(&dir, &huge, DiskCacheOptions::default()).need(&huge).images, 0);
        assert_eq!(cache.need(&huge).images, 2);
    }

    /// Images that wait to be written take space too, although the drive does not know of them yet.
    #[test]
    fn the_free_space_is_left_whatever_waits_and_whoever_writes() {
        let dir = TestDir::new("disk-cache-space");
        let ds = &*dataset(&dir, 16);
        let folder = dir.join("cache");
        let left = |options: DiskCacheOptions| drive(&folder).unwrap() >= options.min_free.unwrap();
        // Room for one image and a half.
        let options = room(LEN * 3 / 2);
        let cache = open(&dir, ds, options);
        let paused = cache.pause.lock().unwrap();
        // The second time, the image is on its way already, which says nothing about the space.
        assert!(load(&cache, ds, 1) && !load(&cache, ds, 1));
        assert_eq!(cache.cache.stats().no_room, 0);
        assert!(!load(&cache, ds, 8));
        drop(paused);
        let done = stats(&cache);
        assert_eq!((done.stored, done.no_room, done.write_errors), (1, 1, 0));
        assert!(left(options));
        cache.cache.clear().unwrap();

        // The entry of another size would make way, but another process has deleted it and taken its place.
        let small = open(&dir, ds, DiskCacheOptions { max_side: Some(50), ..Default::default() });
        load(&small, ds, 1);
        let freed = stats(&small).bytes;
        let [entry] = &std::fs::read_dir(&folder).unwrap().map(|f| f.unwrap().path()).collect::<Vec<_>>()[..]
        else {
            panic!("one entry");
        };
        let options = room(LEN + freed / 2);
        let cache = open(&dir, ds, options);
        std::fs::remove_file(entry).unwrap();
        std::fs::write(folder.join("other.bin"), vec![0; freed as usize]).unwrap();
        assert!(load(&cache, ds, 1));
        let done = stats(&cache);
        assert_eq!((done.stored, done.no_room, done.write_errors, done.entries), (0, 1, 0, 0));
        assert!(left(options));
        // It grows again as soon as there is space.
        assert!(!load(&cache, ds, 1));
        std::fs::remove_file(folder.join("other.bin")).unwrap();
        assert!(load(&cache, ds, 1) && stats(&cache).stored == 1 && left(options));
    }

    /// If a run evicted entries that it is going to read, it would write much of its cache again.
    #[test]
    fn a_dataset_that_does_not_fit_keeps_what_it_has() {
        let dir = TestDir::new("disk-cache-partial");
        let (ds, other) = (&*dataset(&dir, 14), dir.join("other"));
        std::fs::create_dir(&other).unwrap();
        let other = &*dataset(&other, 14);
        let options = room(open(&dir, ds, room(DRIVE)).need(ds).bytes / 2);
        let epoch = |ds: &dyn Dataset, order: &mut dyn Iterator<Item = usize>| {
            let cache = open(&dir, ds, options);
            for i in order {
                load(&cache, ds, i);
            }
            stats(&cache)
        };
        let first = epoch(ds, &mut (0..14));
        assert!(first.stored > 2 && first.no_room > 0 && first.evicted == 0, "{first:?}");
        let later = epoch(ds, &mut (0..14).rev());
        assert_eq!((later.hits, later.evicted), (first.stored, 0), "{later:?}");
        let others = epoch(other, &mut (0..14));
        assert!(others.evicted > 2 && others.stored > 2, "{others:?}");

        // A cache that holds everything is complete, however little space is left.
        for i in 0..14 {
            load(&open(&dir, ds, room(DRIVE)), ds, i);
        }
        let need = open(&dir, ds, room(0)).need(ds);
        assert!(need.fits() && need.missing_bytes == 0 && need.images == 14, "{need:?}");
    }

    #[test]
    fn a_flush_waits_for_what_was_loaded_before() {
        let dir = TestDir::new("disk-cache-flush");
        let ds = &*dataset(&dir, 2);
        let cache = open(&dir, ds, room(DRIVE));
        let paused = cache.pause.lock().unwrap();
        load(&cache, ds, 1);
        assert_eq!(cache.cache.stats().stored, 0);
        std::thread::scope(|scope| {
            let flushed = scope.spawn(|| {
                cache.flush();
                cache.cache.stats().stored
            });
            drop(paused);
            assert_eq!(flushed.join().unwrap(), 1);
        });
    }

    #[test]
    fn loaders_with_the_same_images_share_one_cache() {
        let dir = TestDir::new("disk-cache-shared");
        let ds = dataset(&dir, 9);
        let new =
            |imgsz| DataLoader::new(ds.clone(), LoaderConfig { imgsz, ..cfg(&dir.join("cache")) }).unwrap();
        let (a, b, small) = (new(SIDE), new(SIDE), new(64));
        assert!(Arc::ptr_eq(a.disk_cache().unwrap(), b.disk_cache().unwrap()));
        assert!(!Arc::ptr_eq(a.disk_cache().unwrap(), small.disk_cache().unwrap()));
        let batches = std::thread::scope(|scope| {
            let other = scope.spawn(|| epoch(&b, 0));
            (epoch(&a, 0), other.join().unwrap())
        });
        assert!(batches.0 == batches.1);
        a.flush_disk_cache();
        let stats = a.disk_cache().unwrap().stats();
        assert_eq!((stats.stored, stats.entries, stats.write_errors), (9, 9, 0));

        // The folder is checked again for each of them.
        let (folder, moved) = (dir.join("cache"), dir.join("moved"));
        let again = || DataLoader::new(ds.clone(), cfg(&folder));
        std::fs::rename(&folder, &moved).unwrap();
        std::fs::write(&folder, "").unwrap();
        assert!(again().err().expect("an error").to_string().contains("cache"));
        std::fs::remove_file(&folder).unwrap();
        assert!(Arc::ptr_eq(again().unwrap().disk_cache().unwrap(), a.disk_cache().unwrap()));
        std::fs::remove_dir(&folder).unwrap();
        std::fs::rename(&moved, &folder).unwrap();

        drop((a, b));
        assert_eq!(new(SIDE).disk_cache().unwrap().stats().stored, 0);
    }

    #[test]
    fn images_without_a_file_are_not_cached() {
        let dir = TestDir::new("disk-cache-memory");
        let files = dataset(&dir, 5);
        let samples = (0..5).map(|i| files.get(i).unwrap()).collect();
        let ds: Arc<dyn Dataset> =
            Arc::new(InMemoryDataset { samples, classes: vec!["a".into(), "b".into()], split: Split::Train });
        let loader = DataLoader::new(ds.clone(), cfg(&dir.join("cache"))).unwrap();
        let plain = DataLoader::new(ds, LoaderConfig { cache: CacheMode::None, ..cfg(&dir) }).unwrap();
        assert!(epoch(&loader, 0) == epoch(&plain, 0));
        assert!(plain.disk_cache().is_none() && plain.disk_cache_need().is_none());
        assert_eq!(loader.disk_cache().unwrap().stats(), Default::default());
        assert_eq!(loader.disk_cache_need().unwrap().images, 0);
    }

    #[test]
    fn a_probe_collision_leaves_the_other_file_alone() {
        let dir = TestDir::new("disk-cache-probe");
        let (taken, free) = (dir.join("taken"), dir.join("free"));
        std::fs::write(&taken, b"other").unwrap();
        let mut paths = [taken.clone(), free.clone()].into_iter();
        probe_writable(|| paths.next().unwrap()).unwrap();
        assert_eq!(std::fs::read(taken).unwrap(), b"other");
        assert!(!free.exists());
    }

    #[test]
    fn a_folder_that_cannot_be_used_is_an_error_at_the_start() {
        let dir = TestDir::new("disk-cache-refused");
        let ds = dataset(&dir, 2);
        let error = |cfg| DataLoader::new(ds.clone(), cfg).err().expect("an error").to_string();
        assert!(error(LoaderConfig { cache_dir: None, ..cfg(&dir) }).contains("cache_dir"));
        let shown = error(cfg(&dir.join("0.png")));
        assert!(shown.contains("0.png"), "{shown}");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let folder = dir.join("read-only");
            std::fs::create_dir(&folder).unwrap();
            let mode =
                |mode| std::fs::set_permissions(&folder, std::fs::Permissions::from_mode(mode)).unwrap();
            mode(0o555);
            // The administrator may write everywhere.
            if std::fs::write(folder.join("probe"), "").is_err() {
                let shown = error(cfg(&folder));
                assert!(shown.contains("cannot write to") && shown.contains("read-only"), "{shown}");
            }
            mode(0o755);
        }
    }
}
