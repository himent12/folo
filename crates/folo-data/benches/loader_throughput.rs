//! Repeatable paired CPU concurrency, multi-epoch reuse, and heavy-augmentation throughput benchmark.
//!
//! `cargo bench -p folo-data --bench loader_throughput [-- --workers 1,4,8,16 --images 192 --epochs 5]`
//!
//! `--data PATH` measures the loaders on a dataset on disk (its training split, or `--split val`; at most `--images` of
//! it) instead of synthetic images. The RAM cache tables are skipped when those images do not fit in memory.
//! `--only TEXT` runs only the tables whose title contains `TEXT` (`--only JPEG` for the uncached loaders, `--only RAM`
//! for the cached ones). To compare two commits, build this bench at each, copy both executables aside and alternate
//! them.
//!
//! Measures:
//! 1. Individual hot-stage timings (HSV, Mosaic+LSJ affine, LSJ small-scale `<0.25`, Copy-Paste, full fused
//!    `TrainTransform`, and multi-epoch startup/teardown overhead).
//! 2. End-to-end `DataLoader` `img/s` across realistic 640×640 Mosaic + LSJ `[0.1, 2.0]` + HSV + FlipLR
//!    (and Copy-Paste / multi-scale `0.25` up to 800×800) with `u8_images = true`, `batch_size = 24`,
//!    multi-epoch reuse, and worker counts `1, 4, 8, 16`, for both `CacheMode::Ram` and JPEG decode (also with
//!    the default scale jitter plus Copy-Paste and MixUp, multi-scale, rotation, and validation letterboxing).

use folo_data::augment::{copy_paste, mosaic_affine, random_hsv, resize_long_side};
use folo_data::synthetic::{SyntheticConfig, write_yolo};
use folo_data::{
    AugmentConfig, CacheMode, DataLoader, Dataset, FileDataset, ImageFormat, LoaderConfig, OpenOptions,
    RamCache, Rng, Split, open, open_splits,
};
use folo_test_support::TestDir;
use std::hint::black_box;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

struct Args {
    images: Option<usize>,
    epochs: u32,
    batch_size: usize,
    imgsz: u32,
    workers: Vec<usize>,
    data: Option<PathBuf>,
    split: Split,
    only: Option<String>,
}

impl Args {
    fn parse() -> Self {
        let argv: Vec<String> = std::env::args().collect();
        let val =
            |n: &str| argv.iter().position(|a| a == n).and_then(|i| argv.get(i + 1)).map(String::as_str);
        let num = |n: &str, d: usize| val(n).and_then(|v| v.parse().ok()).unwrap_or(d);
        let workers = match val("--workers") {
            Some(w) => w.split(',').filter_map(|v| v.parse().ok()).collect(),
            None => vec![1, 4, 8, 16],
        };
        Args {
            images: val("--images").and_then(|v| v.parse().ok()),
            epochs: num("--epochs", 4) as u32,
            batch_size: num("--batch", 24),
            imgsz: num("--imgsz", 640) as u32,
            workers,
            data: val("--data").map(PathBuf::from),
            split: if val("--split") == Some("val") { Split::Val } else { Split::Train },
            only: val("--only").map(str::to_owned),
        }
    }
}

fn lsj_aug(copy_paste_prob: f32) -> AugmentConfig {
    AugmentConfig {
        mosaic: 1.0,
        mixup: 0.0,
        copy_paste: copy_paste_prob,
        hsv: [0.015, 0.7, 0.4],
        fliplr: 0.5,
        scale_min: Some(0.1),
        scale_max: Some(2.0),
        translate: 0.1,
        degrees: 0.0,
        shear: 0.0,
        ..AugmentConfig::default()
    }
}

fn stage_bench(label: &str, n: usize, mut f: impl FnMut(usize)) {
    f(0);
    let t = Instant::now();
    for i in 0..n {
        f(i);
    }
    let s = t.elapsed().as_secs_f64();
    println!("| {label:<44} | {:>8.3} | {:>9.1} |", s * 1e3 / n as f64, n as f64 / s);
}

fn run_multi_epoch(loader: &DataLoader, epochs: u32, recycle: bool) -> folo_data::Result<(f64, f64)> {
    let recycler = loader.recycler();
    // Warm epoch 0 (populates RAM cache if enabled and primes page cache).
    for b in loader.epoch(0) {
        let mut b = black_box(b?);
        if recycle {
            recycler.recycle_batch(&mut b);
        }
    }
    let mut rates = Vec::with_capacity(epochs as usize);
    let mut total_imgs = 0usize;
    let t_all = Instant::now();
    for e in 1..=epochs {
        let t = Instant::now();
        let mut imgs = 0usize;
        for b in loader.epoch(e) {
            let mut b = black_box(b?);
            imgs += b.len();
            if recycle {
                recycler.recycle_batch(&mut b);
            }
        }
        total_imgs += imgs;
        rates.push(imgs as f64 / t.elapsed().as_secs_f64());
    }
    let wall_rate = total_imgs as f64 / t_all.elapsed().as_secs_f64();
    rates.sort_by(f64::total_cmp);
    let mid = rates.len() / 2;
    let med = if rates.len() % 2 == 1 { rates[mid] } else { (rates[mid - 1] + rates[mid]) * 0.5 };
    Ok((wall_rate, med))
}

fn bench_table(
    title: &str,
    ds: &Arc<dyn Dataset>,
    args: &Args,
    make_cfg: impl Fn(usize) -> LoaderConfig,
) -> folo_data::Result<()> {
    if args.only.as_ref().is_some_and(|only| !title.contains(only)) {
        return Ok(());
    }
    println!("\n### {title}\n");
    let cfg = make_cfg(1);
    if matches!(cfg.cache, CacheMode::Ram)
        && let Err(e) = RamCache::for_square_loader(&**ds, cfg.imgsz, cfg.multi_scale)
    {
        println!("Skipped, limit `--images` to run it: {e}");
        return Ok(());
    }
    println!("| workers | agg img/s | med img/s |");
    println!("|---------|-----------|-----------|");
    for &w in &args.workers {
        let loader = DataLoader::new(ds.clone(), make_cfg(w))?;
        let (agg, med) = run_multi_epoch(&loader, args.epochs, true)?;
        println!("| {w:>7} | {agg:>9.1} | {med:>9.1} |");
    }
    Ok(())
}

/// Default scale jitter with every mixing augmentation switched on.
fn full_mix_aug() -> AugmentConfig {
    AugmentConfig { mosaic: 1.0, mixup: 0.15, copy_paste: 0.3, ..AugmentConfig::default() }
}

/// Loaders that serve decoded images from memory, so augmentation and collation are all the work.
fn ram_tables(train: &Arc<dyn Dataset>, args: &Args) -> folo_data::Result<()> {
    let base = |w: usize| LoaderConfig {
        batch_size: args.batch_size,
        imgsz: args.imgsz,
        workers: w,
        seed: 0,
        u8_images: true,
        cache: CacheMode::Ram,
        ..Default::default()
    };
    let lsj = "Mosaic + LSJ [0.1, 2.0]";
    bench_table(&format!("DataLoader RAM cache: {lsj} + HSV + FlipLR (u8)"), train, args, |w| {
        LoaderConfig { augment: Some(lsj_aug(0.0)), ..base(w) }
    })?;
    bench_table(
        &format!("DataLoader RAM cache: {lsj} + CopyPaste 0.3 + HSV + FlipLR (u8)"),
        train,
        args,
        |w| LoaderConfig { augment: Some(lsj_aug(0.3)), ..base(w) },
    )?;
    bench_table(
        &format!("DataLoader RAM cache: Multi-Scale ±25% {lsj} + HSV + FlipLR (u8)"),
        train,
        args,
        |w| LoaderConfig { multi_scale: 0.25, augment: Some(lsj_aug(0.0)), ..base(w) },
    )?;
    let mix = "Mosaic + scale [0.5, 1.5] + CopyPaste 0.3 + MixUp 0.15";
    bench_table(&format!("DataLoader RAM cache: {mix} + HSV + FlipLR (u8)"), train, args, |w| {
        LoaderConfig { augment: Some(full_mix_aug()), ..base(w) }
    })?;
    let rotate = AugmentConfig { degrees: 10.0, shear: 2.0, ..lsj_aug(0.0) };
    bench_table(
        &format!("DataLoader RAM cache: {lsj} + Rotate 10 + Shear 2 + HSV + FlipLR (u8)"),
        train,
        args,
        |w| LoaderConfig { augment: Some(rotate), ..base(w) },
    )
}

/// Loaders that decode every image from disk, as training does when the dataset does not fit in memory.
fn jpeg_tables(train: &Arc<dyn Dataset>, args: &Args) -> folo_data::Result<()> {
    let base = |w: usize| LoaderConfig {
        batch_size: args.batch_size,
        imgsz: args.imgsz,
        workers: w,
        seed: 0,
        u8_images: true,
        cache: CacheMode::None,
        ..Default::default()
    };
    let lsj = "Mosaic + LSJ [0.1, 2.0] + HSV + FlipLR (u8)";
    bench_table(&format!("DataLoader JPEG decode: {lsj}"), train, args, |w| LoaderConfig {
        augment: Some(lsj_aug(0.0)),
        ..base(w)
    })?;
    bench_table(&format!("DataLoader JPEG decode: Multi-Scale ±25% {lsj}"), train, args, |w| {
        LoaderConfig { multi_scale: 0.25, augment: Some(lsj_aug(0.0)), ..base(w) }
    })?;
    bench_table(
        "DataLoader JPEG decode: Mosaic + scale [0.5, 1.5] + CopyPaste 0.3 + MixUp 0.15 + HSV + FlipLR (u8)",
        train,
        args,
        |w| LoaderConfig { augment: Some(full_mix_aug()), ..base(w) },
    )?;
    bench_table("DataLoader JPEG decode: validation letterbox (u8)", train, args, |w| LoaderConfig {
        augment: None,
        shuffle: false,
        ..base(w)
    })
}

fn main() -> folo_data::Result<()> {
    let args = Args::parse();
    if let Some(path) = &args.data {
        let all = open_splits(path, &OpenOptions::default(), &[args.split])?.split(args.split).clone();
        let entries = all.entries().iter().take(args.images.unwrap_or(usize::MAX)).cloned().collect();
        let train: Arc<dyn Dataset> =
            Arc::new(FileDataset::new(args.split, all.class_names().to_vec(), entries));
        println!(
            "Dataset: {} images of {}, batch_size={}, imgsz={}",
            train.len(),
            path.display(),
            args.batch_size,
            args.imgsz
        );
        ram_tables(&train, &args)?;
        return jpeg_tables(&train, &args);
    }
    let images = args.images.unwrap_or(192);
    let dir = TestDir::new(&format!("folo-data-thr-bench-{images}"));
    let cfg =
        SyntheticConfig { images, imgsz: args.imgsz, seed: 42, val_fraction: 0.0, ..Default::default() };
    let t0 = Instant::now();
    write_yolo(&cfg, dir.path(), ImageFormat::Jpeg(90))?;
    let ds = open(dir.path())?;
    let train: Arc<dyn Dataset> = Arc::new(ds.split(Split::Train).clone());
    println!(
        "Dataset: {} synthetic {}x{} JPEGs (prepared in {:.2}s), batch_size={}, epochs={}",
        train.len(),
        args.imgsz,
        args.imgsz,
        t0.elapsed().as_secs_f64(),
        args.batch_size,
        args.epochs
    );

    println!("\n### Single-thread hot stages (par::serial)\n");
    println!("| stage                                        | ms/img   | img/s     |");
    println!("|----------------------------------------------|----------|-----------|");
    let m = train.len().min(64);
    let samples: Vec<_> = (0..m).map(|i| resize_long_side(train.get(i).unwrap(), args.imgsz)).collect();
    let mut rng = Rng::new(7);
    let aug_lsj = lsj_aug(0.0);
    let aug_small = AugmentConfig { scale_min: Some(0.10), scale_max: Some(0.24), ..aug_lsj };
    let aug_mid = AugmentConfig { scale_min: Some(0.50), scale_max: Some(1.50), ..aug_lsj };

    folo_data::par::serial(|| {
        stage_bench("mosaic_affine LSJ [0.10, 2.00]", m, |i| {
            black_box(mosaic_affine(
                [&samples[i], &samples[(i + 1) % m], &samples[(i + 2) % m], &samples[(i + 3) % m]],
                args.imgsz,
                &aug_lsj,
                &mut rng,
            ));
        });
        stage_bench("mosaic_affine LSJ small [0.10, 0.24]", m, |i| {
            black_box(mosaic_affine(
                [&samples[i], &samples[(i + 1) % m], &samples[(i + 2) % m], &samples[(i + 3) % m]],
                args.imgsz,
                &aug_small,
                &mut rng,
            ));
        });
        stage_bench("mosaic_affine LSJ mid [0.50, 1.50]", m, |i| {
            black_box(mosaic_affine(
                [&samples[i], &samples[(i + 1) % m], &samples[(i + 2) % m], &samples[(i + 3) % m]],
                args.imgsz,
                &aug_mid,
                &mut rng,
            ));
        });
        let mut hsv_img = samples[0].image.clone();
        stage_bench("HSV jitter 640x640 (in-place)", m, |_| {
            random_hsv(&mut hsv_img, [0.015, 0.7, 0.4], &mut rng);
            black_box(&hsv_img);
        });
        let files: Vec<_> =
            (0..m).map(|i| std::fs::read(train.image_path(i).expect("on disk")).expect("readable")).collect();
        stage_bench("decode() JPEG", m, |i| {
            black_box(folo_data::decode(&files[i]).expect("decodes"));
        });
        let filter = aug_lsj.box_filter();
        let mut cp_dst = samples[0].clone();
        stage_bench("copy_paste 640x640", m, |i| {
            cp_dst.boxes.truncate(samples[0].boxes.len());
            copy_paste(&mut cp_dst, &samples[(i + 1) % m], &filter, &mut rng);
            black_box(&cp_dst);
        });
    });

    // Epoch startup / teardown overhead (20 short epochs of 1 batch each, RAM cached, tiny imgsz=64).
    let tiny_samples: Vec<_> = (0..24).map(|i| resize_long_side(samples[i % m].clone(), 64)).collect();
    let tiny_ds: Arc<dyn Dataset> = Arc::new(folo_data::InMemoryDataset {
        samples: tiny_samples,
        classes: vec!["a".into()],
        split: Split::Train,
    });
    println!("\n### Epoch transition latency (20 epochs × 1 batch of 24 @ 64px)\n");
    println!("| workers | ms/epoch | epochs/s  |");
    println!("|---------|----------|-----------|");
    for &w in &args.workers {
        let loader = DataLoader::new(
            tiny_ds.clone(),
            LoaderConfig {
                batch_size: 24,
                imgsz: 64,
                workers: w,
                u8_images: true,
                augment: None,
                shuffle: false,
                ..Default::default()
            },
        )?;
        let _ = loader.epoch(0).next().transpose()?;
        let n_ep = 20u32;
        let t = Instant::now();
        for e in 1..=n_ep {
            for b in loader.epoch(e) {
                black_box(b?);
            }
        }
        let s = t.elapsed().as_secs_f64();
        println!("| {w:>7} | {:>8.3} | {:>9.1} |", s * 1e3 / n_ep as f64, n_ep as f64 / s);
    }

    ram_tables(&train, &args)?;
    jpeg_tables(&train, &args)
}
