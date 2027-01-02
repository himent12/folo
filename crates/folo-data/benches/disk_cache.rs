//! Reading decoded images from the disk cache against decoding their JPEG files.
//!
//! `cargo bench -p folo-data --bench disk_cache [-- --images DIR] [--count N] [--rounds N] [--threads A,B] [--work DIR]`
//!
//! `--images` takes the first `--count` (default 200) images of a folder instead of generated ones. All files are read
//! before the timing starts, so they come from the memory of the operating system: the last column says what a drive
//! has to deliver for the cache to be faster than decoding when they do not. `--work` is where the cache goes.

use folo_data::disk_cache::{CachedDataset, DiskCacheOptions, DiskImageCache};
use folo_data::{
    AugmentConfig, DataLoader, Dataset, FileDataset, Image, ImageEntry, ImageFormat, LoaderConfig, Split,
    is_image_path, read_image, write_image,
};
use folo_test_support::TestDir;
use std::hint::black_box;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant, SystemTime};

/// Soft shapes with a little noise, which compress about as well as a photo.
fn generated(seed: usize, (w, h): (usize, usize)) -> Image {
    let mut noise = seed as u32 + 1;
    let data = (0..w * h * 3).map(|i| {
        let (x, y, c) = ((i / 3 % w) as f32, (i / 3 / w) as f32, i % 3);
        noise = noise.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let wave = (x * 0.02 + seed as f32).sin() * (y * 0.03 + c as f32).cos();
        let edge =
            if ((x / 60.0) as usize + (y / 45.0) as usize + seed).is_multiple_of(3) { 40.0 } else { 0.0 };
        (110.0 + 60.0 * wave + edge + (noise >> 29) as f32) as u8
    });
    Image { width: w as u32, height: h as u32, data: data.collect() }
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

/// Seconds that `threads` threads take to load every path once, each as the data loader's workers do.
fn pass(paths: &[PathBuf], threads: usize, load: &(dyn Fn(&Path) + Sync)) -> f64 {
    let next = AtomicUsize::new(0);
    let start = Instant::now();
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| {
                folo_data::par::serial(|| {
                    while let Some(path) = paths.get(next.fetch_add(1, Ordering::Relaxed)) {
                        load(path);
                    }
                })
            });
        }
    });
    start.elapsed().as_secs_f64()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let value = |name: &str| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1));
    let number = |name: &str, default: usize| value(name).map_or(default, |v| v.parse().expect(name));
    let (count, rounds) = (number("--count", 200).max(1), number("--rounds", 9).max(1));
    let threads: Vec<usize> = value("--threads")
        .map_or("1,8", String::as_str)
        .split(',')
        .map(|n| n.parse().expect("--threads"))
        .collect();
    let work = match value("--work") {
        Some(dir) => TestDir::at(Path::new(dir).join("folo-bench-disk-cache")),
        None => TestDir::new("bench-disk-cache"),
    };

    let sets: Vec<(String, Vec<PathBuf>)> = match value("--images") {
        Some(dir) => {
            let files = std::fs::read_dir(dir).expect(dir).map(|e| e.expect(dir).path());
            let mut paths: Vec<_> = files.filter(|p| is_image_path(p)).collect();
            paths.sort();
            paths.truncate(count);
            vec![("photos".into(), paths)]
        }
        None => [(640, 480), (1280, 720), (1920, 1080)]
            .map(|(w, h)| {
                let write = |i| {
                    let path = work.join(format!("{w}x{h}-{i}.jpg"));
                    write_image(&generated(i, (w, h)), &path, ImageFormat::Jpeg(90)).unwrap();
                    // The cache does not store files that have just changed.
                    let hour_ago = SystemTime::now() - Duration::from_secs(3600);
                    std::fs::File::options().write(true).open(&path).unwrap().set_modified(hour_ago).unwrap();
                    path
                };
                // Each distinct picture stands for several, to keep the preparation short.
                (format!("{w}x{h}"), (0..count.min(24)).map(write).collect())
            })
            .into(),
    };

    println!(
        "| images | stored | threads | decode JPEG | disk cache | faster | bytes per image | drive needs |"
    );
    println!("|---|---|---|---|---|---|---|---|");
    for (name, paths) in &sets {
        assert!(!paths.is_empty(), "no images");
        let encoded: u64 = paths.iter().map(|p| p.metadata().unwrap().len()).sum();
        for max_side in [None, Some(640)] {
            let dir = work.join(format!("{name}-{}", max_side.unwrap_or(0)));
            let cache =
                DiskImageCache::open(dir, DiskCacheOptions { max_side, ..Default::default() }).unwrap();
            pass(paths, 8, &|p| drop(cache.get_or_decode(p).unwrap()));
            for p in paths {
                assert_eq!(cache.get_or_decode(p).unwrap().orig_size, {
                    let image = read_image(p).unwrap();
                    [image.width, image.height]
                });
            }
            let cached = cache.stats().bytes;
            for &threads in &threads {
                let (mut decode, mut hit) = (Vec::new(), Vec::new());
                // The first round warms up.
                for round in 0..=rounds {
                    let a = pass(paths, threads, &|p| drop(black_box(read_image(p).unwrap())));
                    let b = pass(paths, threads, &|p| drop(black_box(cache.get_or_decode(p).unwrap())));
                    if round > 0 {
                        decode.push(a);
                        hit.push(b);
                    }
                }
                let (decode, hit) = (median(decode), median(hit));
                let per_image = |seconds: f64| seconds * 1e3 / paths.len() as f64;
                println!(
                    "| {name} | {} | {threads} | {:.3} ms | {:.3} ms | {:.1}x | {:.0} KB, was {:.0} KB | {:.0} MB/s |",
                    max_side.map_or("in full".into(), |max| format!("{max} px")),
                    per_image(decode),
                    per_image(hit),
                    decode / hit,
                    cached as f64 / 1e3 / paths.len() as f64,
                    encoded as f64 / 1e3 / paths.len() as f64,
                    (cached - encoded.min(cached)) as f64 / 1e6 / (decode - hit).max(1e-9),
                );
            }
            assert_eq!(cache.stats().misses, paths.len() as u64);
        }
    }

    println!("\n| images | batches | JPEG files | disk cache | faster |\n|---|---|---|---|---|");
    for (name, paths) in &sets {
        let entry = |p: &PathBuf| ImageEntry {
            image: p.clone(),
            label: None,
            size: None,
            boxes: Vec::new(),
            weights: None,
        };
        let files: Arc<dyn Dataset> =
            Arc::new(FileDataset::new(Split::Train, vec!["thing".into()], paths.iter().map(entry).collect()));
        let cache =
            DiskImageCache::open(work.join(format!("{name}-0")), DiskCacheOptions::default()).unwrap();
        let cached = Arc::new(CachedDataset::new(files.clone(), Arc::new(cache)).unwrap());
        for (batches, augment) in [("letterbox", None), ("mosaic", Some(AugmentConfig::default()))] {
            let config =
                LoaderConfig { batch_size: 8, imgsz: 640, workers: 8, augment, ..Default::default() };
            let loaders =
                [files.clone(), cached.clone()].map(|ds| DataLoader::new(ds, config.clone()).unwrap());
            let mut rates = [Vec::new(), Vec::new()];
            for round in 0..=rounds {
                for (loader, rates) in loaders.iter().zip(&mut rates) {
                    let (start, mut images) = (Instant::now(), 0);
                    for batch in loader.epoch(round as u32) {
                        images += black_box(batch.unwrap()).len();
                    }
                    if round > 0 {
                        rates.push(images as f64 / start.elapsed().as_secs_f64());
                    }
                }
            }
            let [plain, disk] = rates.map(median);
            println!(
                "| {name} | {batches} | {plain:.0} images/s | {disk:.0} images/s | {:.2}x |",
                disk / plain
            );
        }
    }
}
