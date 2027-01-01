//! `CacheMode::Disk`: a run on cached images gives the bits of a run without a cache, and the log says what it keeps.

use std::collections::BTreeSet;
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, SystemTime};

use folo_data::disk_cache::{DISK_CACHE_SPARE, DiskCacheOptions, DiskImageCache, free_space};
use folo_data::{CacheMode, FileDataset, Image, ImageEntry, ImageFormat, LoaderConfig, Split, write_image};
use folo_test_support::TestDir;

use super::*;

fn cfg() -> TrainConfig {
    let augment = folo_data::AugmentConfig { mixup: 0.3, ..Default::default() };
    TrainConfig { augment, workers: 2, ..small_cfg(OptimizerChoice::Adamw) }
}

/// An entry for `image`, written to `path`.
fn file(path: PathBuf, image: &Image) -> ImageEntry {
    write_image(image, &path, ImageFormat::Png).unwrap();
    // The cache does not store files that have just changed.
    let hour_ago = SystemTime::now() - Duration::from_secs(3600);
    std::fs::File::options().write(true).open(&path).unwrap().set_modified(hour_ago).unwrap();
    let size = Some((image.width, image.height));
    ImageEntry { image: path, label: None, size, boxes: Vec::new(), weights: None }
}

/// Synthetic images in files of different shapes, larger and smaller than the training size.
pub(super) fn data(dir: &Path) -> TrainData {
    let source = synthetic_data(12, &["circle", "square"], 4, 0.25);
    let files = |ds: &Arc<dyn Dataset>, split: Split| -> Arc<dyn Dataset> {
        let entry = |i: usize| {
            let sample = ds.get(i).unwrap();
            let (w, h) = [(90, 50), (64, 64), (44, 100)][i % 3];
            let image = folo_data::resize::resize(&sample.image, w, h);
            ImageEntry { boxes: sample.boxes, ..file(dir.join(format!("{split}-{i}.png")), &image) }
        };
        Arc::new(FileDataset::new(split, source.classes.clone(), (0..ds.len()).map(entry).collect()))
    };
    TrainData {
        train: files(&source.train, Split::Train),
        val: files(&source.val, Split::Val),
        classes: source.classes.clone(),
    }
}

/// The trained tensors, and what the log says about the cache.
type Outcome = (Vec<(String, Vec<u8>)>, Vec<(LogLevel, String)>);

fn run(cfg: TrainConfig, data: &TrainData, cache: Option<&Path>, workers: usize) -> Outcome {
    run_with(cfg, data, cache, workers, |_| None)
}

/// [`run`], with `prepare` between the setup and the run, so before any worker loads an image. It gets the loader of
/// the last worker. If it returns a loader, the images of that one are loaded at the end of each epoch, after the run
/// has looked at the cache for that epoch.
fn run_with(
    cfg: TrainConfig,
    data: &TrainData,
    cache: Option<&Path>,
    workers: usize,
    prepare: impl FnOnce(&DataLoader) -> Option<DataLoader>,
) -> Outcome {
    let (logs, late) = (Arc::new(Mutex::new(Vec::new())), Arc::new(OnceLock::new()));
    let (sink, more) = (logs.clone(), late.clone());
    let opts = TrainOptions {
        cache: if cache.is_some() { CacheMode::Disk } else { CacheMode::None },
        cache_dir: cache.map(Path::to_path_buf),
        events: Some(Box::new(move |e: &RunEvent| match e {
            RunEvent::Log(line) if line.message.starts_with("disk cache ") => {
                sink.lock().unwrap().push((line.level, line.message.clone()));
            }
            RunEvent::Epoch(_) => {
                let batches = more.get().into_iter().flat_map(|loader: &DataLoader| loader.epoch(0));
                batches.for_each(|batch| drop(batch.unwrap()));
            }
            _ => {}
        })),
        ..TrainOptions::default()
    };
    let prepare = |loader: &DataLoader| {
        if let Some(loader) = prepare(loader) {
            assert!(late.set(loader).is_ok());
        }
    };
    let tensors = if workers == 1 {
        let mut t = Trainer::new(cfg, data.clone(), opts).unwrap();
        prepare(&t.loader);
        t.run().unwrap();
        snap_bytes(t.detector(), "")
    } else {
        let mut t = LocalSwarmTrainer::new(cfg, vec![Device::Cpu; workers], data.clone(), opts).unwrap();
        prepare(&t.trainers[workers - 1].loader);
        t.run().unwrap();
        snap_bytes(t.trainers[0].detector(), "")
    };
    (tensors, std::mem::take(&mut logs.lock().unwrap()))
}

/// The first `train` training images of `data`, and one for validation.
fn few(data: &TrainData, train: usize) -> TrainData {
    let first = |ds: &Arc<dyn Dataset>, n: usize| -> Arc<dyn Dataset> {
        let entry = |i: usize| ImageEntry {
            image: ds.image_path(i).unwrap().into(),
            label: None,
            size: ds.image_size(i),
            boxes: ds.boxes(i).to_vec(),
            weights: None,
        };
        Arc::new(FileDataset::new(ds.split(), ds.class_names().to_vec(), (0..n).map(entry).collect()))
    };
    TrainData { train: first(&data.train, train), val: first(&data.val, 1), classes: data.classes.clone() }
}

/// Stores the training images of `data` in `cache`, as a run on them at `imgsz` would.
fn fill(cache: &Path, data: &TrainData, imgsz: u32) {
    let cfg = LoaderConfig {
        imgsz,
        cache: CacheMode::Disk,
        cache_dir: Some(cache.to_path_buf()),
        ..LoaderConfig::default()
    };
    let loader = DataLoader::new(data.train.clone(), cfg).unwrap();
    loader.epoch(0).for_each(|batch| drop(batch.unwrap()));
    loader.flush_disk_cache();
}

/// So many that the last batch is smaller, and that two workers get different numbers of batches.
const IMAGES: usize = 5;

/// A cache folder, how many images are put there before the run, and how many it may hold for the run when that looks.
type Cache<'a> = (&'a str, usize, std::ops::RangeInclusive<usize>);

/// Checks that runs of `cfg` with each of `caches` train the same tensors as one without, and that they log what the
/// cache holds and nothing else. The batches of both epochs have the `sizes` `[h, w]`.
fn assert_same_model(cfg: TrainConfig, workers: usize, sizes: &[[usize; 2]], caches: &[Cache]) {
    let dir = TestDir::new("train-disk-cache");
    // On a drive that is almost full the cache stores nothing, and the runs still agree.
    let roomy = free_space(&dir).is_none_or(|free| free > DISK_CACHE_SPARE + (1 << 30));
    let data = few(&data(&dir), IMAGES);
    let t = Trainer::new(cfg.clone(), data.clone(), TrainOptions::default()).unwrap();
    let shapes = [0, 1].into_iter().flat_map(|e| t.loader.epoch(e)).map(|batch| batch.unwrap().shape);
    assert_eq!(Vec::from_iter(shapes.map(|[_, _, h, w]| [h, w]).collect::<BTreeSet<_>>()), sizes);

    let (want, silent) = run(cfg.clone(), &data, None, workers);
    assert!(silent.is_empty(), "{silent:?}");
    for (name, filled, stored) in caches {
        let cache = dir.join(name);
        if *filled > 0 {
            fill(&cache, &few(&data, *filled), cfg.imgsz);
        }
        let mut used = None;
        let (got, logs) = run_with(cfg.clone(), &data, Some(&cache), workers, |loader| {
            used = Some((loader.disk_cache().unwrap().clone(), loader.config().clone()));
            None
        });
        assert!(got == want, "{workers} workers, {stored:?} stored: {logs:?}");
        if !roomy {
            continue;
        }
        let kept = match cfg.multi_scale {
            0.0 => format!("at up to {} px", cfg.imgsz),
            _ => "in full size".into(),
        };
        let line = |stored| {
            let holds = match stored {
                IMAGES => format!("holds all {IMAGES} training images {kept} (0 MiB)"),
                n => format!("holds {n} of {IMAGES} training images {kept}; this run adds the rest (0 MiB)"),
            };
            [(LogLevel::Info, format!("disk cache {}: {holds}", cache.display()))]
        };
        assert!(stored.clone().any(|n| logs == line(n)), "{workers} workers, {stored:?} stored: {logs:?}");
        // Both epochs load every image, and the run stores those that were not there.
        let (images, loader) = used.unwrap();
        let (stats, there) = (images.stats(), *stored.start());
        assert!(
            stats.hits >= 2 * there as u64
                && (there < IMAGES || stats.misses == 0)
                && stats.stored == (IMAGES - there) as u64,
            "{workers} workers, {stored:?} stored: {stats:?}"
        );
        // The run has closed its cache, so this looks at the folder again, as the next run would.
        let next = DataLoader::new(data.train.clone(), loader).unwrap().disk_cache_need().unwrap();
        assert_eq!(next.stored, IMAGES as u64, "{workers} workers, {stored:?} stored: {next:?}");
    }
}

#[test]
fn a_run_with_the_disk_cache_trains_the_same_model() {
    let cfg = TrainConfig { batch: 4, nbs: 4, ..cfg() };
    assert_same_model(cfg, 1, &[[64, 64]], &[("empty", 0, 0..=0), ("partial", 2, 2..=2)]);
}

#[test]
fn workers_that_fill_the_disk_cache_together_train_the_same_model() {
    // One may have stored any number of images before the other logs what is there.
    assert_same_model(cfg(), 2, &[[64, 64]], &[("cache", 0, 0..=IMAGES)]);
}

#[test]
fn workers_that_share_a_full_disk_cache_train_the_same_model() {
    assert_same_model(cfg(), 2, &[[64, 64]], &[("cache", IMAGES, IMAGES..=IMAGES)]);
}

#[test]
fn rectangles_from_the_disk_cache_train_the_same_model() {
    // A batch is at least 64 px wide and high, so at 64 px all would be squares. The seed is one that gives all shapes.
    let cfg = TrainConfig { rect_train: true, imgsz: 96, seed: 4, ..cfg() };
    assert_same_model(cfg, 1, &[[64, 96], [96, 64], [96, 96]], &[("cache", IMAGES, IMAGES..=IMAGES)]);
}

#[test]
fn several_scales_from_the_disk_cache_train_the_same_model() {
    let cfg = TrainConfig { multi_scale: 0.5, batch: 4, nbs: 4, ..cfg() };
    // The images that are put there are shrunk to 64 px, so they are of no use.
    assert_same_model(cfg, 1, &[[64, 64], [96, 96]], &[("cache", IMAGES, 0..=0)]);
}

#[test]
fn a_cache_that_cannot_work_is_reported() {
    let dir = TestDir::new("train-disk-cache-refused");
    let data = data(&dir);
    let new = |cache_dir| {
        let opts = TrainOptions { cache: CacheMode::Disk, cache_dir, ..TrainOptions::default() };
        Trainer::new(cfg(), data.clone(), opts).err().expect("an error").to_string()
    };
    assert!(new(None).contains("cache_dir"));
    assert!(new(Some(dir.join("train-0.png"))).contains("train-0.png"));

    let memory = synthetic_data(8, &["circle", "square"], 4, 0.25);
    let (_, logs) = run(TrainConfig { epochs: 1, ..cfg() }, &memory, Some(&dir.join("cache")), 1);
    assert_eq!(logs[0].0, LogLevel::Warn);
    assert!(logs[0].1.ends_with("keeps none of the training images: they are not files"), "{logs:?}");
}

#[test]
fn images_that_cannot_be_written_are_reported_once() {
    let dir = TestDir::new("train-disk-cache-gone");
    let data = data(&dir);
    for workers in [1, 2] {
        let cache = dir.join(format!("cache-{workers}"));
        let cfg = TrainConfig { epochs: 1, ..cfg() };
        // Not at the first log line: by then another worker may have stored images.
        let (_, logs) = run_with(cfg, &data, Some(&cache), workers, |_| {
            std::fs::remove_dir(&cache).unwrap();
            None
        });
        assert!(
            logs.len() == 2
                && logs[0].0 == LogLevel::Info
                && logs[1].0 == LogLevel::Warn
                && logs[1].1.contains(" images could not be written so far"),
            "{workers} workers: {logs:?}"
        );
    }
}

/// Only the last image that is loaded fails. Its entry is large, and fails after all of it is written, because a folder
/// has its name. So a run that did not wait for the write would end without a warning.
#[test]
fn a_run_waits_for_its_last_write_to_fail() {
    let dir = TestDir::new("train-disk-cache-last");
    // On a drive that is almost full the cache would not try.
    if free_space(&dir).is_some_and(|free| free < DISK_CACHE_SPARE + (1 << 30)) {
        return;
    }
    let data = data(&dir);
    // An entry is named after the path of its image, so a small image there tells the name.
    let (path, names) = (dir.join("large.png"), dir.join("names"));
    file(path.clone(), &Image::new(8, 8, [114; 3]));
    let other = DiskImageCache::open(&names, DiskCacheOptions::default()).unwrap();
    other.get_or_decode(&path).unwrap();
    let name = std::fs::read_dir(&names).unwrap().next().unwrap().unwrap().file_name();
    let large = file(path, &Image::new(2048, 2048, [114; 3]));
    let large: Arc<dyn Dataset> = Arc::new(FileDataset::new(Split::Train, data.classes.clone(), vec![large]));
    for workers in [1, 2] {
        let cache = dir.join(format!("cache-{workers}"));
        std::fs::create_dir_all(cache.join(&name).join("in-the-way")).unwrap();
        // Images are kept in full size.
        let cfg = TrainConfig { epochs: 1, multi_scale: 0.5, ..cfg() };
        let (_, logs) = run_with(cfg, &data, Some(&cache), workers, |loader| {
            let cfg = LoaderConfig { augment: None, ..loader.config().clone() };
            let late = DataLoader::new(large.clone(), cfg).unwrap();
            assert!(Arc::ptr_eq(late.disk_cache().unwrap(), loader.disk_cache().unwrap()));
            Some(late)
        });
        assert!(
            logs.len() == 2
                && logs[0].0 == LogLevel::Info
                && logs[1].0 == LogLevel::Warn
                && logs[1].1.contains(": 1 images could not be written so far"),
            "{workers} workers: {logs:?}"
        );
    }
}
