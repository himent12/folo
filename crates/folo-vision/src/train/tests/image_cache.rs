//! `CacheMode::Disk`: a run on cached images gives the bits of a run without a cache, and the log says what it keeps.

use std::sync::Mutex;
use std::time::{Duration, SystemTime};

use folo_data::disk_cache::{DISK_CACHE_SPARE, free_space};
use folo_data::{CacheMode, FileDataset, ImageEntry, ImageFormat, Split, write_image};
use folo_test_support::TestDir;

use super::*;

fn cfg() -> TrainConfig {
    let augment = folo_data::AugmentConfig { mixup: 0.3, ..Default::default() };
    TrainConfig { augment, workers: 2, ..small_cfg(OptimizerChoice::Adamw) }
}

/// Synthetic images in files of different shapes, larger and smaller than the training size.
pub(super) fn data(dir: &Path) -> TrainData {
    let source = synthetic_data(12, &["circle", "square"], 4, 0.25);
    let files = |ds: &Arc<dyn Dataset>, split: Split| -> Arc<dyn Dataset> {
        let entry = |i: usize| {
            let sample = ds.get(i).unwrap();
            let (w, h) = [(90, 50), (64, 64), (44, 100)][i % 3];
            let path = dir.join(format!("{split}-{i}.png"));
            write_image(&folo_data::resize::resize(&sample.image, w, h), &path, ImageFormat::Png).unwrap();
            // The cache does not store files that have just changed.
            let hour_ago = SystemTime::now() - Duration::from_secs(3600);
            std::fs::File::options().write(true).open(&path).unwrap().set_modified(hour_ago).unwrap();
            ImageEntry { image: path, label: None, size: Some((w, h)), boxes: sample.boxes, weights: None }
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
    let logs = Arc::new(Mutex::new(Vec::new()));
    let sink = logs.clone();
    let opts = TrainOptions {
        cache: if cache.is_some() { CacheMode::Disk } else { CacheMode::None },
        cache_dir: cache.map(Path::to_path_buf),
        events: Some(Box::new(move |e: &RunEvent| {
            if let RunEvent::Log(line) = e
                && line.message.starts_with("disk cache ")
            {
                sink.lock().unwrap().push((line.level, line.message.clone()));
            }
        })),
        ..TrainOptions::default()
    };
    let tensors = if workers == 1 {
        let mut t = Trainer::new(cfg, data.clone(), opts).unwrap();
        t.run().unwrap();
        snap_bytes(t.detector(), "")
    } else {
        let mut t = LocalSwarmTrainer::new(cfg, vec![Device::Cpu; workers], data.clone(), opts).unwrap();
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
    let first = "holds 0 of 9 training images at up to 64 px; this run adds the rest (0 MiB)";
    let filled = "holds all 9 training images at up to 64 px (0 MiB)";
    for (rect_train, workers, says) in [(false, 1, first), (false, 2, filled), (true, 1, filled)] {
        let cfg = TrainConfig { rect_train, ..cfg() };
        let (want, silent) = run(cfg.clone(), &data, None, workers);
        let (got, logs) = run(cfg, &data, Some(&cache), workers);
        assert!(got == want && silent.is_empty(), "rect {rect_train}, {workers} workers");
        if roomy {
            assert_eq!(logs, [(LogLevel::Info, format!("disk cache {}: {says}", cache.display()))]);
        }
    }
    // Two workers that fill it together.
    let other = dir.join("other");
    let (want, _) = run(cfg(), &data, None, 2);
    let (got, logs) = run(cfg(), &data, Some(&other), 2);
    let says = |text| logs.len() == 1 && logs[0].1.contains(text);
    assert!(got == want && (!roomy || says("of 9 training images at up to 64 px")), "{logs:?}");
    let (_, logs) = run(cfg(), &data, Some(&other), 2);
    assert!(!roomy || (logs.len() == 1 && logs[0].1.contains("holds all 9 training images")), "{logs:?}");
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

/// Also when the last image of the run fails, and when another worker of a group loaded it.
#[test]
fn images_that_cannot_be_written_are_reported_once() {
    let dir = TestDir::new("train-disk-cache-gone");
    let data = data(&dir);
    for workers in [1, 2] {
        let cache = dir.join(format!("cache-{workers}"));
        let logs = Arc::new(Mutex::new(Vec::new()));
        let (sink, folder) = (logs.clone(), cache.clone());
        let opts = TrainOptions {
            cache: CacheMode::Disk,
            cache_dir: Some(cache.clone()),
            events: Some(Box::new(move |e: &RunEvent| {
                if let RunEvent::Log(line) = e
                    && line.message.starts_with("disk cache ")
                {
                    // The first line comes before the first image.
                    let _ = std::fs::remove_dir(&folder);
                    sink.lock().unwrap().push((line.level, line.message.clone()));
                }
            })),
            ..TrainOptions::default()
        };
        let cfg = TrainConfig { epochs: 1, ..cfg() };
        if workers == 1 {
            Trainer::new(cfg, data.clone(), opts).unwrap().run().unwrap();
        } else {
            let mut t = LocalSwarmTrainer::new(cfg, vec![Device::Cpu; workers], data.clone(), opts).unwrap();
            t.run().unwrap();
        }
        let logs = std::mem::take(&mut *logs.lock().unwrap());
        let failed = |(level, text): &(LogLevel, String)| {
            *level == LogLevel::Warn && text.contains("images could not be written so far")
        };
        assert!(logs.len() == 2 && failed(&logs[1]), "{workers} workers: {logs:?}");
    }
}
