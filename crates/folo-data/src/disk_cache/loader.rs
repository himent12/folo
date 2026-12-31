//! The cache of a [`DataLoader`](crate::DataLoader) with [`CacheMode::Disk`](crate::CacheMode::Disk).
//!
//! It keeps images at the size the loader gives them, and with each the size it had before. So the loader resizes
//! nothing, and still computes boxes and letterbox geometry from the original size, as [`crate::RamCache`] does. Where a
//! batch needs another size, the image is loaded from its file, because resizing twice gives other pixels.
//!
//! The drive never holds up a batch: a thread of its own writes the entries. While it is behind, images are loaded as
//! without a cache, and stored when they are loaded again.

use super::entry::{self, Tag};
use super::{CachedImage, DiskCacheOptions, DiskImageCache, Found, free_space};
use crate::augment::{Fetched, FetchedSample, fit_rect_dims};
use crate::buffers;
use crate::dataset::Dataset;
use crate::error::{DataError, Result, bail_cfg};
use crate::image::{Image, Sample};
use crate::loader::LoaderConfig;
use crossbeam_channel::{Sender, unbounded};
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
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
/// Bytes of images that may wait for the drive.
const MAX_QUEUED: u64 = 128 << 20;

crate::data_structs! {
    /// How much of a dataset the disk cache of a loader holds, and what the rest needs.
    [Copy, Eq, Default] DiskCacheNeed {
        pub images: u64 => "Images of the dataset that the cache keeps: those that have a file, except large JPEGs where it would store them in full, because decoding what a batch shows of them is faster than reading all pixels.",
        pub stored: u64 => "Those that have an entry. It may turn out to be out of date.",
        pub bytes: u64 => "Bytes that the entries of all these images take. An image of unknown size counts as a square of `max_side`, or as nothing without `max_side`.",
        pub missing_bytes: u64 => "The part of `bytes` that is not stored yet.",
        pub limit: Option<u64> => "The most the folder may hold now, from `max_bytes`, `min_free` and the free space of the drive. `None` for no limit. Entries of other datasets make way.",
    }
}

impl DiskCacheNeed {
    /// Whether all images fit. The images that do not are decoded every time.
    pub fn fits(&self) -> bool {
        self.limit.is_none_or(|limit| self.bytes <= limit)
    }
}

/// An entry to write: its tag, what [`DiskImageCache::reserve`] returned, and the image.
type Job = (Tag, u64, CachedImage);

pub(crate) struct LoaderCache {
    cache: Arc<DiskImageCache>,
    /// The long side of the largest batch.
    largest: u32,
    /// Bytes that wait to be written.
    queued: Arc<AtomicU64>,
    /// The drive or the folder was full. The cache does not grow any more.
    full: AtomicBool,
    /// `None` only while it is dropped.
    writer: Option<(Sender<Job>, JoinHandle<()>)>,
}

impl LoaderCache {
    /// Opens the cache of a loader with `cfg`, whose batches have the size `output`, or up to `largest` with
    /// `multi_scale`.
    pub fn new(cfg: &LoaderConfig, output: [u32; 2], largest: u32) -> Result<Self> {
        let Some(dir) = &cfg.cache_dir else {
            bail_cfg!("the disk cache needs a folder: set `cache_dir` along with `CacheMode::Disk`");
        };
        // Multi-scale batches and a fixed rectangle need many sizes, or one that `max_side` cannot describe.
        let max_side = (cfg.multi_scale == 0.0 && output[0] == output[1]).then_some(output[0]);
        let options = DiskCacheOptions {
            max_side,
            max_bytes: None,
            min_free: Some(SPARE),
            max_age_days: Some(MAX_AGE_DAYS),
        };
        let cache = Arc::new(DiskImageCache::open(dir, options)?);
        // Otherwise every epoch would decode every image, and nothing would say why.
        let probe = entry::temporary(dir, 0);
        std::fs::File::create_new(&probe).and_then(|_| std::fs::remove_file(&probe)).map_err(|e| {
            DataError::Config(format!("the disk cache cannot write to {}: {e}", dir.display()))
        })?;
        Self::around(cache, largest)
    }

    fn around(cache: Arc<DiskImageCache>, largest: u32) -> Result<Self> {
        let queued = Arc::new(AtomicU64::new(0));
        let (tx, rx) = unbounded::<Job>();
        let (to, waiting) = (cache.clone(), queued.clone());
        let thread = std::thread::Builder::new()
            .name("folo-image-cache".into())
            .spawn(move || {
                // Its buffers go back to the workers.
                buffers::pooled(|| {
                    for (tag, reserved, decoded) in rx {
                        to.write(&tag, reserved, &decoded);
                        waiting.fetch_sub(decoded.image.data.len() as u64, Relaxed);
                        buffers::recycle(decoded.image.data);
                    }
                })
            })
            .map_err(|e| DataError::Config(format!("the disk cache cannot start its thread: {e}")))?;
        Ok(LoaderCache { cache, largest, queued, full: AtomicBool::new(false), writer: Some((tx, thread)) })
    }

    pub fn cache(&self) -> &Arc<DiskImageCache> {
        &self.cache
    }

    /// The file of image `index`, if the cache keeps that image.
    fn file<'a>(&self, ds: &'a dyn Dataset, index: usize) -> Option<&'a Path> {
        let path = ds.encoded_image(index)?;
        let shrinks = self.cache.options.max_side.is_some();
        let large = || ds.image_size(index).is_some_and(|(w, h)| w.max(h) > self.largest);
        let jpeg = || {
            path.extension().is_some_and(|e| e.eq_ignore_ascii_case("jpg") || e.eq_ignore_ascii_case("jpeg"))
        };
        (shrinks || !(jpeg() && large())).then_some(path)
    }

    /// How much of `ds` the cache holds, and whether the rest fits.
    pub fn need(&self, ds: &dyn Dataset) -> DiskCacheNeed {
        let options = self.cache.options;
        let free = options.min_free.and_then(|_| free_space(&self.cache.dir));
        let index = self.cache.index();
        let mut need =
            DiskCacheNeed { limit: self.cache.limit(index.stats().bytes, free), ..Default::default() };
        for i in 0..ds.len() {
            let Some(path) = self.file(ds, i) else { continue };
            let square = [options.max_side.unwrap_or(0); 2];
            let [w, h] =
                ds.image_size(i).map_or(square, |(w, h)| self.cache.stored_size([w, h])).map(u64::from);
            let len = entry::HEADER as u64 + w * h * 3;
            let stored = index.contains(Tag::key(path, options.max_side));
            need.images += 1;
            need.stored += u64::from(stored);
            need.bytes += len;
            need.missing_bytes += if stored { 0 } else { len };
        }
        need
    }

    /// Sample `index` of `ds` for an output of `size`: once it is resized to that, the same as from
    /// [`FetchedSample::load`].
    pub fn fetch(&self, ds: &dyn Dataset, index: usize, size: [u32; 2]) -> Result<FetchedSample> {
        let Some(path) = self.file(ds, index) else { return FetchedSample::load(ds, index) };
        let CachedImage { image, orig_size } = match self.cache.look(path)? {
            Found::Hit(found) => found,
            Found::Miss(Some(tag)) if self.takes_more() => {
                let decoded = self.cache.decode(path)?;
                self.store(tag, &decoded);
                decoded
            }
            Found::Miss(_) => return FetchedSample::load(ds, index),
        };
        let stored = [image.width, image.height];
        let fitted = fit_rect_dims(orig_size[0], orig_size[1], size[0], size[1]);
        if stored != orig_size && stored != <[u32; 2]>::from(fitted) {
            buffers::recycle(image.data);
            return FetchedSample::load(ds, index);
        }
        let (boxes, weights) = (ds.boxes(index).to_vec(), ds.weights(index).map(<[f32]>::to_vec));
        Ok(FetchedSample::Owned(Fetched { index, sample: Sample { image, boxes, weights }, orig_size }))
    }

    /// Whether to decode a whole image in order to store it.
    fn takes_more(&self) -> bool {
        self.queued.load(Relaxed) < MAX_QUEUED && !self.full.load(Relaxed)
    }

    /// Hands a copy of `decoded` to the writer.
    fn store(&self, tag: Tag, decoded: &CachedImage) {
        let Some(reserved) = self.cache.reserve(&tag, decoded) else {
            // Another worker may have loaded the same image.
            if !self.cache.index().contains(tag.key) {
                self.full.store(true, Relaxed);
            }
            return;
        };
        let Image { width, height, data } = &decoded.image;
        let mut copy = buffers::scratch(data.len());
        copy.copy_from_slice(data);
        let image = Image { width: *width, height: *height, data: copy };
        self.queued.fetch_add(data.len() as u64, Relaxed);
        let (tx, _) = self.writer.as_ref().expect("the writer lives as long as the cache");
        // The thread ends only when the sender is dropped.
        let _ = tx.send((tag, reserved, CachedImage { image, orig_size: decoded.orig_size }));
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

    fn open(dir: &Path, max_side: Option<u32>, max_bytes: Option<u64>, min_free: Option<u64>) -> LoaderCache {
        let options = DiskCacheOptions { max_side, max_bytes, min_free, max_age_days: None };
        LoaderCache::around(Arc::new(DiskImageCache::open(dir.join("cache"), options).unwrap()), SIDE)
            .unwrap()
    }

    /// Waits until everything is written.
    fn close(cache: LoaderCache) -> Arc<DiskImageCache> {
        cache.cache().clone()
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
            let cache = LoaderCache::new(&cfg(&dir.join("cache")), [SIDE; 2], SIDE).unwrap();
            for (i, [w, h]) in SHAPES.into_iter().enumerate() {
                let stored = cache.cache.stored_size([w, h]);
                assert_eq!(stored == [w, h], w.max(h) <= SIDE);
                assert_eq!(stored[0].max(stored[1]), w.max(h).min(SIDE));
                let FetchedSample::Owned(got) = cache.fetch(&*ds, i, [SIDE; 2]).unwrap() else { panic!() };
                assert_eq!(
                    ([got.sample.image.width, got.sample.image.height], got.orig_size),
                    (stored, [w, h])
                );
                let whole = FetchedSample::load(&*ds, i).unwrap().into_fit_rect([SIDE; 2]).unwrap();
                assert!(
                    *whole.image() == *FetchedSample::Owned(got).into_fit_rect([SIDE; 2]).unwrap().image()
                );
                let other = pixels(cache.fetch(&*ds, i, [SIDE, 32]).unwrap());
                let exact = stored == <[u32; 2]>::from(fit_rect_dims(w, h, SIDE, 32));
                assert_eq!([other.width, other.height], if exact { stored } else { [w, h] });
            }
            let need = cache.need(&*ds);
            assert_eq!((need.images, need.stored, need.missing_bytes), (7, 7, 0));
            let stats = close(cache).stats();
            assert_eq!((need.bytes, stats.stored), (stats.bytes, if pass == 0 { 7 } else { 0 }));
        }
    }

    #[test]
    fn the_need_counts_what_is_missing() {
        let dir = TestDir::new("disk-cache-need");
        let ds = dataset(&dir, 7);
        // In full: all but the JPEG of 300 x 61 and the one of 60 x 131.
        let len = |i: usize| 80 + u64::from(SHAPES[i][0] * SHAPES[i][1] * 3);
        let bytes = [0, 1, 3, 5, 6].into_iter().map(len).sum();
        let full = open(&dir, None, None, None);
        let none = DiskCacheNeed { images: 5, bytes, missing_bytes: bytes, ..Default::default() };
        assert!(full.need(&*ds) == none && none.fits());
        for i in 0..3 {
            full.fetch(&*ds, i, [SIDE; 2]).unwrap();
        }
        let need = full.need(&*ds);
        assert_eq!((need.stored, need.bytes, need.missing_bytes), (2, bytes, bytes - len(0) - len(1)));
        assert_eq!(close(full).stats().stored, 2);
        // Another size has entries of its own in the same folder, and the others make way for them.
        let small = open(&dir, Some(50), Some(bytes / 2), None).need(&*ds);
        assert_eq!((small.images, small.stored, small.limit), (7, 0, Some(bytes / 2)));
        assert!(small.fits() && !open(&dir, None, Some(bytes / 2), None).need(&*ds).fits());
        let free = free_space(&dir).unwrap();
        assert!(free > 0 && open(&dir, None, None, Some(0)).need(&*ds).limit.unwrap() >= len(0) + len(1));
        assert!(free_space(&dir.join("missing")).is_none());
    }

    /// No batch waits for a drive that is full or behind: images are loaded as without a cache.
    #[test]
    fn a_full_or_busy_drive_does_not_hold_up_loading() {
        let dir = TestDir::new("disk-cache-busy");
        let ds = dataset(&dir, 7);
        let load = |cache: &LoaderCache, i| {
            let got = cache.fetch(&*ds, i, [SIDE; 2]).unwrap();
            let whole = matches!(got, FetchedSample::Owned(_));
            let want = FetchedSample::load(&*ds, i).unwrap().into_fit_rect([SIDE; 2]).unwrap();
            assert!(*got.into_fit_rect([SIDE; 2]).unwrap().image() == *want.image());
            whole
        };
        let busy = open(&dir, Some(SIDE), None, None);
        busy.queued.store(MAX_QUEUED, Relaxed);
        // The pixels of a JPEG stay encoded, as without a cache.
        assert!(!load(&busy, 1) && !load(&busy, 1) && busy.need(&*ds).stored == 0);
        busy.queued.store(0, Relaxed);
        assert!(load(&busy, 1) && busy.need(&*ds).stored == 1);
        assert_eq!(close(busy).stats().stored, 1);

        // Entries of earlier runs stay, and are used.
        let full = open(&dir, Some(SIDE), None, Some(u64::MAX));
        assert_eq!((full.need(&*ds).limit, full.need(&*ds).fits()), (Some(0), false));
        assert!(load(&full, 2) && !load(&full, 2) && load(&full, 1));
        let stats = close(full).stats();
        assert_eq!((stats.stored, stats.entries, stats.hits), (0, 1, 1));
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
