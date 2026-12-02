//! Real end-to-end GPU [`Trainer`] throughput and per-window cycle benchmark.
//! Run with `FOLO_GPU_TENSOR_CORES=1 cargo bench -p folo-vision --bench gpu_trainer`
//! (`FOLO_BENCH_ARCHS=folo-n,folo2-n`, `FOLO_BENCH_MODES=f32,amp,o2o-amp`, `FOLO_BENCH_IMGSZ=640`, `FOLO_BENCH_IMAGES=256`).

mod common;

use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use common::{env, env_list, median, ms};
use folo_api::RunEvent;
use folo_data::synthetic::{SyntheticConfig, SyntheticDataset};
use folo_data::{AugmentConfig, CacheMode, Split};
use folo_vision::model::HeadMode;
use folo_vision::train::OptimizerChoice;
use folo_vision::{TrainConfig, TrainData, TrainOptions, Trainer};

fn make_data(images: usize, imgsz: u32) -> TrainData {
    let cfg = SyntheticConfig {
        images: images + 16,
        classes: vec!["circle".into(), "square".into(), "triangle".into(), "star".into()],
        imgsz,
        seed: 7,
        min_objects: 2,
        max_objects: 6,
        empty_fraction: 0.0,
        small_fraction: 0.0,
        vary_aspect: false,
        val_fraction: 16.0 / (images + 16) as f32,
        ..SyntheticConfig::default()
    };
    let train = SyntheticDataset::new(cfg.clone(), Split::Train).expect("train dataset");
    let val = SyntheticDataset::new(cfg.clone(), Split::Val).expect("val dataset");
    TrainData { train: Arc::new(train), val: Arc::new(val), classes: cfg.classes }
}

fn run_case(arch: &str, mode: &str, imgsz: u32, data: TrainData) {
    let (amp, head) = match mode {
        "f32" => (false, HeadMode::O2m),
        "amp" => (true, HeadMode::O2m),
        "o2o-f32" => (false, HeadMode::O2o),
        "o2o-amp" => (true, HeadMode::O2o),
        other => panic!("unknown FOLO_BENCH_MODES entry `{other}`"),
    };
    let cfg = TrainConfig {
        arch: arch.into(),
        epochs: 2,
        batch: 16,
        nbs: 64,
        imgsz,
        optimizer: OptimizerChoice::Sgd,
        lr0: 0.005,
        momentum: 0.937,
        warmup_epochs: 0.0,
        workers: 2,
        augment: AugmentConfig::none(),
        device: "gpu:0".into(),
        amp,
        head,
        ..TrainConfig::default()
    };
    type StepStamp = (u32, u64, Instant, f32);
    let times: Arc<Mutex<Vec<StepStamp>>> = Arc::default();
    let sink = times.clone();
    let opts = TrainOptions {
        step_interval: Duration::ZERO,
        cache: CacheMode::Ram,
        events: Some(Box::new(move |ev| {
            if let RunEvent::Step(s) = ev {
                sink.lock().expect("lock").push((s.epoch, s.step, Instant::now(), s.imgs_per_s));
            }
        })),
        ..TrainOptions::default()
    };
    let n_train = data.train.len();
    let mut trainer = match Trainer::new(cfg, data, opts) {
        Ok(t) => t,
        Err(e) => return println!("  {arch:<8} {mode:<8} skipped ({e})"),
    };
    let (acc, nb, batch) = (trainer.accumulate(), trainer.batches_per_epoch(), trainer.config().batch);
    assert_eq!(trainer.run().expect("train run").epochs_completed, 2);

    let recs = times.lock().expect("lock");
    let ep2: Vec<_> = recs.iter().filter(|r| r.0 == 2).collect();
    if ep2.len() < acc + 2 {
        return println!("  {arch:<8} {mode:<8} too few finite steps in epoch 2 ({}/{nb})", ep2.len());
    }
    let (mut by_pos, mut total_dt_s, mut steady_images) = (vec![Vec::new(); acc], 0.0f64, 0usize);
    for w in ep2.windows(2).filter(|w| w[1].1 == w[0].1 + 1) {
        let dt_ms = ms(w[1].2 - w[0].2);
        let step_in_epoch = ((w[1].1 - 1) as usize) % nb;
        total_dt_s += dt_ms * 1e-3;
        steady_images += n_train.saturating_sub(step_in_epoch * batch).min(batch);
    }
    for i in 1..ep2.len() {
        let step0 = ((ep2[i].1 - 1) as usize) % nb;
        if step0.is_multiple_of(acc)
            && ep2[i].1 == ep2[i - 1].1 + 1
            && i + acc <= ep2.len()
            && (1..acc).all(|j| ep2[i + j].1 == ep2[i + j - 1].1 + 1)
        {
            for j in 0..acc {
                by_pos[j].push(ms(ep2[i + j].2 - ep2[i + j - 1].2));
            }
        }
    }
    let pos_meds: Vec<f64> = by_pos.iter_mut().map(|v| median(v)).collect();
    let cycle_ms: f64 = pos_meds.iter().sum();
    let skips = trainer.loss_scaler().map_or(0, |s| s.skipped_steps());
    println!(
        "  {arch:<8} {mode:<8} steady {:>6.1} img/s  (ep2 {:>6.1})  cycle {:>6.1} ms  pos {:?}  skips {skips}",
        steady_images as f64 / total_dt_s.max(1e-9),
        ep2.last().map_or(0.0, |r| r.3 as f64),
        cycle_ms,
        pos_meds.iter().map(|v| (v * 10.0).round() / 10.0).collect::<Vec<_>>()
    );
}

fn main() {
    folo_gpu::request_tensor_cores();
    let ctx = match folo_gpu::GpuContext::shared() {
        Ok(c) => c,
        Err(e) => return println!("no GPU adapter ({e}); skipping"),
    };
    if folo_gpu::init().is_err() {
        return println!("GPU init failed; skipping");
    }
    let s = ctx.summary();
    let (imgsz, images): (u32, usize) = (env("FOLO_BENCH_IMGSZ", 640), env("FOLO_BENCH_IMAGES", 256));
    println!(
        "folo-vision GPU Trainer bench on {} ({}, tc={}) — {}px, {} images/epoch, batch 16, acc 4",
        s.name,
        s.backend,
        ctx.tensor_cores(),
        imgsz,
        images
    );
    let data = make_data(images, imgsz);
    for arch in env_list("FOLO_BENCH_ARCHS", "folo-n,folo2-n") {
        for mode in env_list("FOLO_BENCH_MODES", "f32,amp,o2o-amp") {
            run_case(&arch, &mode, imgsz, data.clone());
        }
    }
}
