//! Repeatable paired CPU concurrency, multi-epoch reuse, and heavy-augmentation throughput benchmark.
//!
//! `cargo bench -p folo-data --bench loader_throughput [-- --workers 1,4,8,16 --images 192 --epochs 5]`
//!
//! Measures:
//! 1. Individual hot-stage timings (HSV, Mosaic+LSJ affine, LSJ small-scale `<0.25`, Copy-Paste, full fused
//!    `TrainTransform`, and multi-epoch startup/teardown overhead).
//! 2. End-to-end `DataLoader` `img/s` across realistic 640×640 Mosaic + LSJ `[0.1, 2.0]` + HSV + FlipLR
//!    (and Copy-Paste / multi-scale `0.25` up to 800×800) with `u8_images = true`, `batch_size = 24`,
//!    multi-epoch reuse, and worker counts `1, 4, 8, 16`, for both `CacheMode::Ram` and JPEG decode.

use folo_data::augment::{copy_paste, mosaic_affine, random_hsv, resize_long_side};
use folo_data::synthetic::{SyntheticConfig, write_yolo};
use folo_data::{AugmentConfig, CacheMode, DataLoader, Dataset, ImageFormat, LoaderConfig, Rng, Split, open};
use folo_test_support::TestDir;
use std::hint::black_box;
use std::sync::Arc;
use std::time::Instant;

struct Args {
    images: usize,
    epochs: u32,
    batch_size: usize,
    imgsz: u32,
    workers: Vec<usize>,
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
            images: num("--images", 192),
            epochs: num("--epochs", 4) as u32,
            batch_size: num("--batch", 24),
            imgsz: num("--imgsz", 640) as u32,
            workers,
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
    println!("\n### {title}\n");
    println!("| workers | agg img/s | med img/s |");
    println!("|---------|-----------|-----------|");
    for &w in &args.workers {
        let loader = DataLoader::new(ds.clone(), make_cfg(w))?;
        let (agg, med) = run_multi_epoch(&loader, args.epochs, true)?;
        println!("| {w:>7} | {agg:>9.1} | {med:>9.1} |");
    }
    Ok(())
}

fn main() -> folo_data::Result<()> {
    let args = Args::parse();
    let dir = TestDir::new(&format!("folo-data-thr-bench-{}", args.images));
    let cfg = SyntheticConfig {
        images: args.images,
        imgsz: args.imgsz,
        seed: 42,
        val_fraction: 0.0,
        ..Default::default()
    };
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

    // End-to-end DataLoader: RAM cache (pure CPU pipeline) + Mosaic + LSJ [0.1, 2.0] + HSV + FlipLR
    bench_table(
        "DataLoader RAM cache: 640px Mosaic + LSJ [0.1, 2.0] + HSV + FlipLR (u8, bs=24)",
        &train,
        &args,
        |w| LoaderConfig {
            batch_size: args.batch_size,
            imgsz: args.imgsz,
            workers: w,
            seed: 0,
            u8_images: true,
            cache: CacheMode::Ram,
            augment: Some(lsj_aug(0.0)),
            ..Default::default()
        },
    )?;

    // End-to-end DataLoader: RAM cache + Mosaic + LSJ [0.1, 2.0] + Copy-Paste 0.3 + HSV + FlipLR
    bench_table(
        "DataLoader RAM cache: 640px Mosaic + LSJ [0.1, 2.0] + CopyPaste 0.3 + HSV + FlipLR (u8, bs=24)",
        &train,
        &args,
        |w| LoaderConfig {
            batch_size: args.batch_size,
            imgsz: args.imgsz,
            workers: w,
            seed: 0,
            u8_images: true,
            cache: CacheMode::Ram,
            augment: Some(lsj_aug(0.3)),
            ..Default::default()
        },
    )?;

    // End-to-end DataLoader: JPEG decode (CacheMode::None) + Mosaic + LSJ [0.1, 2.0] + HSV + FlipLR
    bench_table(
        "DataLoader JPEG decode: 640px Mosaic + LSJ [0.1, 2.0] + HSV + FlipLR (u8, bs=24)",
        &train,
        &args,
        |w| LoaderConfig {
            batch_size: args.batch_size,
            imgsz: args.imgsz,
            workers: w,
            seed: 0,
            u8_images: true,
            cache: CacheMode::None,
            augment: Some(lsj_aug(0.0)),
            ..Default::default()
        },
    )?;

    // End-to-end DataLoader: Multi-scale 0.25 (480..800px) + Mosaic + LSJ [0.1, 2.0] + HSV + FlipLR (RAM cache)
    bench_table(
        "DataLoader RAM cache: Multi-Scale [480..800] Mosaic + LSJ [0.1, 2.0] + HSV + FlipLR (u8, bs=24)",
        &train,
        &args,
        |w| LoaderConfig {
            batch_size: args.batch_size,
            imgsz: args.imgsz,
            workers: w,
            seed: 0,
            u8_images: true,
            cache: CacheMode::Ram,
            multi_scale: 0.25,
            augment: Some(lsj_aug(0.0)),
            ..Default::default()
        },
    )?;

    Ok(())
}
