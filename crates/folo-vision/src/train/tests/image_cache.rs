//! `CacheMode::Disk`: a run on cached images gives the bits of a run without a cache, and the log says what it keeps.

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

#[test]
fn a_run_with_the_disk_cache_trains_the_same_model() {
    let dir = TestDir::new("train-disk-cache");
    let data = data(&dir);
    let cache = dir.join("cache");
    // On a drive that is almost full the cache stores nothing, and the runs still agree.
    let roomy = free_space(&dir).is_none_or(|free| free > DISK_CACHE_SPARE + (1 << 30));
    // All that the log says when `cache` holds `stored` images at the start.
    let line = |cache: &Path, stored| {
        let holds = match stored {
            9 => "holds all 9 training images at up to 64 px (0 MiB)".into(),
            n => format!("holds {n} of 9 training images at up to 64 px; this run adds the rest (0 MiB)"),
        };
        [(LogLevel::Info, format!("disk cache {}: {holds}", cache.display()))]
    };
    for (rect_train, workers, stored) in [(false, 1, 0), (false, 2, 9), (true, 1, 9)] {
        let cfg = TrainConfig { rect_train, ..cfg() };
        let (want, silent) = run(cfg.clone(), &data, None, workers);
        let (got, logs) = run(cfg, &data, Some(&cache), workers);
        assert!(got == want && silent.is_empty(), "rect {rect_train}, {workers} workers");
        if roomy {
            assert_eq!(logs, line(&cache, stored));
        }
    }
    // Two workers that fill it together. One may have stored any number of images before the other logs what is there.
    let other = dir.join("other");
    let (want, _) = run(cfg(), &data, None, 2);
    let (got, logs) = run(cfg(), &data, Some(&other), 2);
    assert!(got == want && (!roomy || (0..=9).any(|stored| logs == line(&other, stored))), "{logs:?}");
    let (_, logs) = run(cfg(), &data, Some(&other), 2);
    assert!(!roomy || logs == line(&other, 9), "{logs:?}");
    let full = TrainConfig { multi_scale: 0.5, ..cfg() };
    let (want, _) = run(full.clone(), &data, None, 1);
    let (got, logs) = run(full, &data, Some(&cache), 1);
    assert!(got == want && (!roomy || logs[0].1.contains("9 training images in full size")), "{logs:?}");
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
