//! End-to-end GPU [`Trainer`] throughput, cycle, and peak-VRAM bench
//! (`FOLO_GPU_TENSOR_CORES=1 cargo bench -p folo-vision --bench gpu_trainer`).
//! Env: `FOLO_BENCH_ARCHS`, `FOLO_BENCH_MODES`, `FOLO_BENCH_IMGSZ`, `FOLO_BENCH_IMAGES`, `FOLO_BENCH_BATCH`,
//! `FOLO_BENCH_ACC`, `FOLO_BENCH_WORKERS`.

mod common;

use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use common::{env, env_list, gpu_init, median, mib, ms};
use folo_api::RunEvent;
use folo_core::DType;
use folo_data::synthetic::{SyntheticConfig, SyntheticDataset, write_yolo};
use folo_data::{AugmentConfig, CacheMode, Dataset, ImageFormat, Split};
use folo_gpu::{GpuContext, PeakMemory};
use folo_nn::Module;
use folo_test_support::TestDir;
use folo_vision::loss::DistillConfig;
use folo_vision::model::HeadMode;
use folo_vision::train::{OptimizerChoice, estimate_training_footprint};
use folo_vision::{AutoBatchRequest, TrainConfig, TrainData, TrainOptions, Trainer};

const VFM_CHANNELS: usize = 384;

fn synthetic(images: usize, imgsz: u32) -> SyntheticConfig {
    SyntheticConfig {
        images: images + 16,
        classes: ["circle", "square", "triangle", "star"].map(Into::into).to_vec(),
        imgsz,
        seed: 7,
        min_objects: 2,
        max_objects: 6,
        empty_fraction: 0.0,
        small_fraction: 0.0,
        vary_aspect: false,
        val_fraction: 16.0 / (images + 16) as f32,
        ..SyntheticConfig::default()
    }
}

fn make_data(images: usize, imgsz: u32) -> TrainData {
    let cfg = synthetic(images, imgsz);
    let split = |s| Arc::new(SyntheticDataset::new(cfg.clone(), s).expect("dataset"));
    TrainData { train: split(Split::Train), val: split(Split::Val), classes: cfg.classes }
}

fn make_vfm_data(images: usize, imgsz: u32, dir: &TestDir) -> (TrainData, String) {
    write_yolo(&synthetic(images, imgsz), &dir.join("ds"), ImageFormat::Png).expect("images");
    let ds = folo_data::open(dir.join("ds")).expect("dataset");
    let (train, val) = (ds.split(Split::Train).clone(), ds.split(Split::Val).clone());
    let files: Vec<String> = (0..train.len())
        .map(|i| train.image_path(i).expect("path").file_name().expect("name").to_string_lossy().into_owned())
        .collect();
    let grid = imgsz as usize / 16;
    let record: Vec<u8> = (0..grid * grid * VFM_CHANNELS).map(|i| (i * 19 % 251) as u8).collect();
    let bin: Vec<u8> =
        files.iter().flat_map(|_| (1.0f32 / 64.0).to_le_bytes().into_iter().chain(record.clone())).collect();
    let meta = serde_json::json!({
        "version": 1, "model": "bench", "license": "Apache-2.0", "grid_h": grid, "grid_w": grid,
        "channels": VFM_CHANNELS, "dtype": "i8", "layout": "hwc", "count": files.len(),
        "record_bytes": 4 + record.len(), "files": files,
    });
    let bank = dir.join("vfm");
    std::fs::create_dir_all(&bank).expect("bank dir");
    std::fs::write(bank.join("meta.json"), meta.to_string()).expect("meta");
    std::fs::write(bank.join("features.bin"), bin).expect("features");
    (
        TrainData { train: Arc::new(train), val: Arc::new(val), classes: ds.classes.clone() },
        bank.to_string_lossy().into_owned(),
    )
}

fn weights_hash(trainer: &Trainer) -> u64 {
    let ema = trainer.ema_detector().map(Module::named_tensors).unwrap_or_default();
    trainer
        .detector()
        .named_tensors()
        .into_iter()
        .chain(ema)
        .filter(|nt| nt.tensor.dtype() == DType::F32)
        .fold(0xcbf2_9ce4_8422_2325, |h, nt| {
            nt.tensor
                .to_vec::<f32>()
                .expect("weights")
                .iter()
                .fold(h, |h, x| (h ^ u64::from(x.to_bits())).wrapping_mul(0x100_0000_01b3))
        })
}

fn run_case(ctx: &GpuContext, spec: &str, mode: &str, imgsz: u32, mut data: TrainData) {
    let (arch, backbone) = spec.split_once('+').map_or((spec, None), |(a, b)| (a, Some(b.to_string())));
    let (batch, acc) = (env("FOLO_BENCH_BATCH", 16usize), env("FOLO_BENCH_ACC", 4usize));
    let (amp, head) = match mode {
        "kd-amp" | "vfm-amp" | "amp" => (true, HeadMode::O2m),
        "f32" => (false, HeadMode::O2m),
        "o2o-f32" => (false, HeadMode::O2o),
        "o2o-amp" => (true, HeadMode::O2o),
        other => panic!("unknown FOLO_BENCH_MODES entry `{other}`"),
    };
    let mut cfg = TrainConfig {
        arch: arch.into(),
        v2_vit_backbone: backbone,
        epochs: 2,
        batch,
        nbs: batch * acc,
        imgsz,
        optimizer: OptimizerChoice::Sgd,
        lr0: 0.005,
        momentum: 0.937,
        warmup_epochs: 0.0,
        workers: env("FOLO_BENCH_WORKERS", 2usize),
        augment: AugmentConfig::none(),
        device: "gpu:0".into(),
        amp,
        head,
        ..TrainConfig::default()
    };
    let tmp = TestDir::new("bench-gpu-trainer");
    if mode.starts_with("kd-") {
        let tcfg = TrainConfig { device: "cpu".into(), amp: false, seed: 11, ..cfg.clone() };
        let path = tmp.join("teacher.folo");
        Trainer::new(tcfg, data.clone(), TrainOptions::default())
            .expect("teacher")
            .save_checkpoint(&path)
            .expect("save");
        cfg.distill = Some(DistillConfig::new(path.to_string_lossy().into_owned()));
    } else if mode.starts_with("vfm-") {
        let bank;
        (data, bank) = make_vfm_data(data.train.len(), imgsz, &tmp);
        cfg.distill = Some(DistillConfig::new_vfm_dual(bank, 1.0, 0.5));
    }
    let teacher = mode.starts_with("kd-").then(|| arch.to_string());
    let vfm = mode.starts_with("vfm-").then_some(VFM_CHANNELS);
    let estimate = AutoBatchRequest::from_train_config(
        &cfg,
        data.classes.len(),
        data.train.len(),
        teacher,
        Some(head),
        None,
    )
    .map(|req| req.with_distill_vfm_channels(vfm).with_distill_vfm_p4_channels(vfm))
    .and_then(|req| estimate_training_footprint(&req))
    .map(|fp| fp.fixed_bytes + batch as u64 * fp.per_sample_bytes)
    .expect("estimate");
    let (times, peak) = (
        Arc::new(Mutex::new(Vec::<(u32, u64, Instant, f32)>::new())),
        Arc::new(Mutex::new((PeakMemory::default(), 0u64))),
    );
    let (sink, peak_sink, ctx) = (times.clone(), peak.clone(), ctx.clone());
    let opts = TrainOptions {
        step_interval: Duration::ZERO,
        cache: CacheMode::Ram,
        events: Some(Box::new(move |ev| {
            if let RunEvent::Step(s) = ev {
                let mut peak = peak_sink.lock().expect("lock");
                match (s.epoch, s.step - u64::from(s.epoch - 1) * s.steps_per_epoch) {
                    (1, _) => peak.1 = peak.1.max(ctx.device_memory().map_or(0, |(a, _)| a)),
                    (2, 1) => ctx.reset_peak_memory(),
                    (2, k) if k == s.steps_per_epoch => peak.0 = ctx.peak_memory(),
                    _ => {}
                }
                sink.lock().expect("lock").push((s.epoch, s.step, Instant::now(), s.imgs_per_s));
            }
        })),
        ..TrainOptions::default()
    };
    let n_train = data.train.len();
    let mut trainer = match Trainer::new(cfg, data, opts) {
        Ok(t) => t,
        Err(e) => return println!("  {spec:<8} {mode:<8} skipped ({e})"),
    };
    let (acc, nb, batch) = (trainer.accumulate(), trainer.batches_per_epoch(), trainer.config().batch);
    assert_eq!(trainer.run().expect("train run").epochs_completed, 2);

    let recs = times.lock().expect("lock");
    let ep2: Vec<_> = recs.iter().filter(|r| r.0 == 2).collect();
    if ep2.len() < acc + 2 {
        return println!("  {spec:<8} {mode:<8} too few finite steps in epoch 2 ({}/{nb})", ep2.len());
    }
    let (mut by_pos, mut total_dt_s, mut steady_images) = (vec![Vec::new(); acc], 0.0f64, 0usize);
    for w in ep2.windows(2).filter(|w| w[1].1 == w[0].1 + 1) {
        total_dt_s += ms(w[1].2 - w[0].2) * 1e-3;
        steady_images += n_train.saturating_sub((((w[1].1 - 1) as usize) % nb) * batch).min(batch);
    }
    for i in 1..ep2.len() {
        if (((ep2[i].1 - 1) as usize) % nb).is_multiple_of(acc)
            && ep2[i].1 == ep2[i - 1].1 + 1
            && i + acc <= ep2.len()
            && (1..acc).all(|j| ep2[i + j].1 == ep2[i + j - 1].1 + 1)
        {
            (0..acc).for_each(|j| by_pos[j].push(ms(ep2[i + j].2 - ep2[i + j - 1].2)));
        }
    }
    let pos_meds: Vec<f64> = by_pos.iter_mut().map(|v| median(v)).collect();
    let (peak, device) = *peak.lock().expect("lock");
    println!(
        "  {spec:<8} {mode:<8} steady {:>6.1} img/s  (ep2 {:>6.1})  cycle {:>6.1} ms  pos {:?}  \
         peak live {:.1} MiB held {:.1} MiB device {:.1} MiB (auto-batch {:.1})  \
         updates {} skips {}  weights {:016x}",
        steady_images as f64 / total_dt_s.max(1e-9),
        ep2.last().map_or(0.0, |r| r.3 as f64),
        pos_meds.iter().sum::<f64>(),
        pos_meds.iter().map(|v| (v * 10.0).round() / 10.0).collect::<Vec<_>>(),
        mib(peak.peak_live_bytes),
        mib(peak.peak_held_bytes),
        mib(device),
        mib(estimate),
        trainer.schedule().step(),
        trainer.loss_scaler().map_or(0, |s| s.skipped_steps()),
        weights_hash(&trainer),
    );
}

fn main() {
    folo_gpu::request_tensor_cores();
    let Some((_, ctx)) = gpu_init("benchmark") else { return };
    let (s, imgsz, images): (_, u32, usize) =
        (ctx.summary(), env("FOLO_BENCH_IMGSZ", 640), env("FOLO_BENCH_IMAGES", 256));
    println!(
        "folo-vision GPU Trainer bench on {} ({}, tc={}) — {imgsz}px, {images} images/epoch",
        s.name,
        s.backend,
        ctx.tensor_cores()
    );
    let data = make_data(images, imgsz);
    for arch in env_list("FOLO_BENCH_ARCHS", "folo-n,folo2-n") {
        for mode in env_list("FOLO_BENCH_MODES", "f32,amp,o2o-amp") {
            run_case(&ctx, &arch, &mode, imgsz, data.clone());
        }
    }
}
