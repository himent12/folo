//! Data pipeline throughput: stage timings and `DataLoader` images/s.
//!
//! `cargo bench -p folo-data --bench pipeline [-- OPTIONS]`
//!
//! Options: `--images N` (default 256), `--data PATH [--split train|val|test]`, `--imgsz S` (default 640),
//! `--height H` (benchmark loaders at width S and height H, skipping the square-only stage breakdown),
//! `--workers A,B,..` (default `1,8,<cores>`), `--batches N`, `--rounds N` (default 3), `--no-stages`,
//! `--no-val`, `--cache ram|disk [--cache-dir DIR]` (filled before the timing starts), `--rect`,
//! `--multi-scale M`, `--same-epoch`, and env `SCAN_CACHE=DIR`.

use folo_data::augment::{flip_lr, mosaic4, random_affine, random_hsv, resize_long_side};
use folo_data::synthetic::{SyntheticConfig, write_yolo};
use folo_data::{
    AugmentConfig, CacheMode, DataLoader, Dataset, ImageFormat, LetterboxOptions, LoaderConfig, Rng, Split,
    letterbox_sample, open,
};
use std::hint::black_box;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

fn per_image(label: &str, n: usize, mut f: impl FnMut(usize)) {
    f(0);
    let t = Instant::now();
    for i in 0..n {
        f(i);
    }
    let s = t.elapsed().as_secs_f64();
    println!("| {label:<34} | {:>8.3} | {:>9.0} |", s * 1e3 / n as f64, n as f64 / s);
}

struct Args {
    images: usize,
    data: Option<PathBuf>,
    split: Split,
    imgsz: u32,
    height: Option<u32>,
    workers: Vec<usize>,
    batches: usize,
    rounds: usize,
    stages: bool,
    val: bool,
    cache: CacheMode,
    cache_dir: Option<PathBuf>,
    rect: bool,
    multi_scale: f32,
    same_epoch: bool,
}

impl Args {
    fn parse() -> Self {
        let argv: Vec<String> = std::env::args().collect();
        let val =
            |n: &str| argv.iter().position(|a| a == n).and_then(|i| argv.get(i + 1)).map(String::as_str);
        let num = |n: &str, d: usize| val(n).and_then(|v| v.parse().ok()).unwrap_or(d);
        let flag = |n: &str| argv.iter().any(|a| a == n);
        let threads = std::thread::available_parallelism().map_or(8, |n| n.get());
        let mut workers: Vec<usize> = match val("--workers") {
            Some(w) => w.split(',').filter_map(|v| v.parse().ok()).collect(),
            None => vec![1, 8.min(threads), threads],
        };
        workers.dedup();
        let height = val("--height").map(|v| v.parse().expect("--height needs an integer"));
        Args {
            images: num("--images", 256),
            data: val("--data").map(PathBuf::from),
            split: match val("--split") {
                Some("val") => Split::Val,
                Some("test") => Split::Test,
                _ => Split::Train,
            },
            imgsz: val("--imgsz").and_then(|v| v.parse().ok()).unwrap_or(640),
            workers,
            batches: num("--batches", usize::MAX),
            rounds: num("--rounds", 3).max(1),
            height,
            stages: height.is_none() && !flag("--no-stages"),
            val: !flag("--no-val"),
            cache: match val("--cache") {
                Some("ram") => CacheMode::Ram,
                Some("disk") => CacheMode::Disk,
                _ => CacheMode::None,
            },
            cache_dir: val("--cache-dir").map(PathBuf::from),
            rect: flag("--rect"),
            multi_scale: val("--multi-scale").map_or(0.0, |v| v.parse().expect("--multi-scale")),
            same_epoch: flag("--same-epoch"),
        }
    }

    fn bench_loader(
        &self,
        header: &str,
        ds: &Arc<folo_data::FileDataset>,
        warm_batches: usize,
        warm_epoch: u32,
        round_epoch: impl Fn(usize) -> u32,
        make_cfg: impl Fn(usize) -> LoaderConfig,
    ) -> folo_data::Result<()> {
        println!(
            "{header}\n\n| workers | img/s   | range           |\n|---------|---------|-----------------|"
        );
        for &workers in self.workers.iter().filter(|&&w| w > 0) {
            let cfg = make_cfg(workers);
            let loader = match self.height {
                Some(h) => DataLoader::new_rect(ds.clone(), cfg, [self.imgsz, h])?,
                None => DataLoader::new(ds.clone(), cfg)?,
            };
            let first = epoch_rate(&loader, warm_epoch, warm_batches)?;
            if loader.config().cache != CacheMode::None {
                println!("| {workers:>7} | {first:>7.1} | (first epoch)   |");
            }
            let mut rates = (0..self.rounds)
                .map(|r| epoch_rate(&loader, round_epoch(r), self.batches))
                .collect::<folo_data::Result<Vec<_>>>()?;
            rates.sort_by(f64::total_cmp);
            let n = rates.len();
            let med = if n % 2 == 1 { rates[n / 2] } else { (rates[n / 2 - 1] + rates[n / 2]) / 2.0 };
            println!("| {workers:>7} | {med:>7.1} | {:>6.1} - {:>6.1} |", rates[0], rates[n - 1]);
        }
        Ok(())
    }
}

fn epoch_rate(loader: &DataLoader, epoch: u32, batches: usize) -> folo_data::Result<f64> {
    let (t, mut images) = (Instant::now(), 0usize);
    for b in loader.epoch(epoch).take(batches) {
        images += black_box(b?).len();
    }
    Ok(images as f64 / t.elapsed().as_secs_f64())
}

fn main() -> folo_data::Result<()> {
    let mut args = Args::parse();
    if let Some(dir) = std::env::var_os("SCAN_CACHE").filter(|d| !d.is_empty()) {
        folo_data::set_scan_cache_dir(Some(dir.into()));
    }
    let s = args.imgsz;
    let mut scratch = None;
    let dir = match &args.data {
        Some(p) => p.clone(),
        None => {
            let root = std::env::var_os("FOLO_TEST_TMP").map_or_else(std::env::temp_dir, PathBuf::from);
            let dir = root.join(format!("folo-data-bench-{}-{}", args.images, std::process::id()));
            let cfg = SyntheticConfig {
                images: args.images,
                imgsz: 640,
                seed: 0,
                val_fraction: 0.0,
                ..Default::default()
            };
            let t = Instant::now();
            let _ = std::fs::remove_dir_all(&dir);
            write_yolo(&cfg, &dir, ImageFormat::Jpeg(90))?;
            println!("wrote {} synthetic 640px JPEGs in {:.2}s\n", args.images, t.elapsed().as_secs_f64());
            scratch = Some(dir.clone());
            dir
        }
    };
    let t = Instant::now();
    let ds = open(&dir)?;
    let train = Arc::new(ds.split(args.split).clone());
    let n = train.len();
    println!(
        "{}: {n} images ({} split), opened in {:.2}s; canvas {s}x{}\n",
        dir.display(),
        args.split,
        t.elapsed().as_secs_f64(),
        args.height.unwrap_or(s)
    );

    if args.stages {
        println!("Single thread, per image (stages)\n");
        println!("| stage                              | ms/img   | img/s     |");
        println!("|------------------------------------|----------|-----------|");
        let samples: Vec<_> = (0..n.min(64)).map(|i| train.get(i).unwrap()).collect();
        let (m, w, h) = (samples.len(), samples[0].image.width, samples[0].image.height);
        folo_data::par::serial(|| {
            per_image(&format!("decode ({w}x{h} first image)"), n.min(128), |i| {
                black_box(train.get(i).unwrap());
            });
            per_image(&format!("resize long side to {s}"), m, |i| {
                black_box(resize_long_side(samples[i].clone(), s));
            });
            per_image("  (of which: clone the sample)", m, |i| {
                black_box(samples[i].clone());
            });
            per_image(&format!("letterbox {s} (resize + pad)"), m, |i| {
                black_box(letterbox_sample(&samples[i], s, s, &LetterboxOptions::default()));
            });
            let resized: Vec<_> = samples.iter().map(|x| resize_long_side(x.clone(), s)).collect();
            let mut rng = Rng::new(1);
            per_image(&format!("mosaic4 ({} canvas)", 2 * s), m, |i| {
                black_box(mosaic4(
                    [&resized[i], &resized[(i + 1) % m], &resized[(i + 2) % m], &resized[(i + 3) % m]],
                    s,
                    &mut rng,
                ));
            });
            let canvas =
                mosaic4([&resized[0], &resized[1 % m], &resized[2 % m], &resized[3 % m]], s, &mut rng);
            let aug = AugmentConfig::default();
            per_image(&format!("random affine {} -> {s} (default)", 2 * s), m, |_| {
                black_box(random_affine(&canvas, s, s, &aug, &mut rng));
            });
            let rot = AugmentConfig { degrees: 10.0, shear: 2.0, ..aug };
            per_image(&format!("random affine {} -> {s} (rotate)", 2 * s), m, |_| {
                black_box(random_affine(&canvas, s, s, &rot, &mut rng));
            });
            let mut lb = letterbox_sample(&samples[0], s, s, &LetterboxOptions::default()).0;
            per_image(&format!("HSV jitter {s}x{s}"), m, |_| {
                random_hsv(&mut lb.image, [0.015, 0.7, 0.4], &mut rng)
            });
            per_image(&format!("flip left-right {s}x{s}"), m, |_| flip_lr(&mut lb));
        });
        println!();
    }

    // Of its own, so that it is empty at the start, unless `--cache-dir` names one.
    let mut own_cache = None;
    if args.cache == CacheMode::Disk && args.cache_dir.is_none() {
        own_cache = Some(folo_test_support::TestDir::new("bench-pipeline-cache"));
        args.cache_dir = own_cache.as_ref().map(|d| d.to_path_buf());
    }
    let warm = if args.cache != CacheMode::None {
        usize::MAX
    } else if args.same_epoch {
        args.batches
    } else {
        args.batches.min(8)
    };
    args.bench_loader(
        &format!("DataLoader, full train transform (decode + mosaic + affine + HSV + flip + collate to u8), batch 16, median of {} epochs", args.rounds),
        &train, warm, u32::from(args.same_epoch),
        |e| if args.same_epoch { 1 } else { 1 + e as u32 },
        |workers| LoaderConfig { batch_size: 16, imgsz: s, workers, seed: 0, u8_images: true, cache: args.cache, cache_dir: args.cache_dir.clone(), rect: args.rect, multi_scale: args.multi_scale, ..Default::default() },
    )?;
    if args.val {
        args.bench_loader(
            "\nDataLoader, validation (decode + letterbox + collate to u8), batch 32",
            &train,
            args.batches.min(4),
            0,
            |_| 0,
            |workers| LoaderConfig { workers, u8_images: true, ..LoaderConfig::val(32, s) },
        )?;
    }
    drop(own_cache);
    if let Some(dir) = scratch {
        let _ = std::fs::remove_dir_all(&dir);
    }
    Ok(())
}
