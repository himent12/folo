//! The FOLO detector on the GPU (docs/BENCHMARKS.md's FOLO columns). Run with
//! `cargo bench -p folo-vision --bench gpu` (`FOLO_BENCH_SCALES`, `FOLO_BENCH_PRECISION`,
//! `FOLO_BENCH_SECTIONS`, `FOLO_BENCH_TRAIN`, `FOLO_BENCH_CLIP=1`, `FOLO_BENCH_OPTIM=musgd`).

mod common;

use std::hint::black_box;
use std::time::{Duration, Instant};

use common::{
    Stats, env_list, env_str, gpu_init, gpu_latency, gpu_prec_ready, gpu_rand_input, gpu_throughput, mib,
    parse_precisions, stats_dur,
};
use folo_core::backend::synchronize;
use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad};
use folo_data::{Image, Letterbox, LetterboxOptions};
use folo_gpu::GpuContext;
use folo_nn::optim::{GradAccumulator, MuSgd, Optimizer, Sgd, StandardGroups};
use folo_nn::{GradScaler, Module};
use folo_vision::boxes::Xyxy;
use folo_vision::loss::{ImageTargets, LossConfig, detection_loss, detection_loss_host};
use folo_vision::model::{FoloModel, ModelConfig};
use folo_vision::predict::{Precision, PredictConfig, Predictor, letterbox_on_device_as};

const LATENCY_WARM: Duration = Duration::from_secs(1);
const THROUGHPUT_WARMUP: usize = 3;

fn gpu_load() -> String {
    std::thread::sleep(Duration::from_secs(1));
    std::process::Command::new("nvidia-smi")
        .args(["--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader"])
        .output()
        .ok()
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .map(|s| s.trim().to_string())
        .unwrap_or_else(|| "n/a".into())
}

fn row(name: &str, s: &Stats, batch: usize) {
    println!(
        "  {name:<34} median {:>8.2} ms  p90 {:>8.2}  min {:>8.2}  ({:>6.0} img/s at the median)",
        s.median,
        s.p90,
        s.min,
        batch as f64 * 1e3 / s.median
    );
}

fn bench_infer(scale: &str, dev: Device, ctx: &GpuContext, prec: Precision, tc: bool, sections: &str) {
    ctx.set_tensor_cores(tc);
    let label = if tc { format!("{prec}, tensor cores") } else { prec.to_string() };
    let mut model = FoloModel::new(ModelConfig::new(scale, 80).expect("config")).expect("model");
    println!("\nfolo-{scale} {label}: {} parameters (unfused)", model.num_parameters());
    model.to_device(dev).expect("to_device");
    model.fuse().expect("fuse");
    model.to_dtype(prec.dtype()).expect("to_dtype");
    model.set_forward_plans(true);
    println!("  fused: {} parameters", model.num_parameters());
    let rng = &mut Rng::seed(0);
    let _g = no_grad();

    if sections.contains("forward") {
        println!("  [gpu load before forward: {}]", gpu_load());
        for batch in [1usize, 16] {
            let x = gpu_rand_input(batch, dev, prec, rng);
            let w0 = ctx.work_stats();
            black_box(model.forward(&x).expect("forward"));
            synchronize(dev).expect("sync");
            let w1 = ctx.work_stats();
            ctx.reset_peak_memory();
            let base = ctx.pool_stats().live_bytes;
            let iters = if batch == 1 { 100 } else { 30 };
            let s = gpu_latency(dev, 25, LATENCY_WARM, iters, || {
                drop(black_box(model.forward(&x).expect("forward")))
            });
            let peak = ctx.pool_stats().peak_live_bytes;
            row(&format!("forward b{batch} (fused, {label})"), &s, batch);
            let w2 = ctx.work_stats();
            let t = gpu_throughput(dev, THROUGHPUT_WARMUP, iters, || {
                drop(black_box(model.forward(&x).expect("forward")))
            });
            let w3 = ctx.work_stats();
            println!(
                "    pipelined {:.2} ms/call = {:.0} img/s; {} dispatches, {} submissions, {:.1} new bind groups per \
             call; peak {:.0} MiB (activations {:.0} MiB above weights + input)",
                t,
                batch as f64 * 1e3 / t,
                w1.dispatches - w0.dispatches,
                w1.submissions - w0.submissions,
                (w3.bind_groups - w2.bind_groups) as f64 / (iters + THROUGHPUT_WARMUP) as f64,
                mib(peak),
                mib(peak.saturating_sub(base)),
            );
        }
    }
    if !sections.contains("predict") {
        return;
    }

    println!("  [gpu load before predict: {}]", gpu_load());
    let pred = Predictor::with_precision(model, PredictConfig::default(), prec).expect("predictor");
    assert_eq!(pred.precision(), prec);
    let (model, nms) = (pred.model(), folo_vision::nms::NmsConfig::default());
    type Shape = fn(usize) -> (u32, u32);
    let sizes: [(usize, &str, Shape); 4] = [
        (1, "", |_| (640, 640)),
        (16, "", |_| (640, 640)),
        (16, " 1280x720", |_| (1280, 720)),
        (16, " mixed", |i| [(1280, 720), (720, 1280), (640, 480), (640, 640)][i % 4]),
    ];
    for (batch, shape, wh) in sizes {
        let images: Vec<Image> = (0..batch)
            .map(|i| {
                let (w, h) = wh(i);
                let data = (0..w * h * 3).map(|_| (rng.uniform(0.0, 256.0) as u32).min(255) as u8).collect();
                Image::from_raw(w, h, data).expect("image")
            })
            .collect();
        let mut dets = 0;
        let mut run = || {
            let p = if batch == 1 {
                vec![pred.predict(&images[0]).expect("predict")]
            } else {
                pred.predict_batch(&images).expect("predict")
            };
            dets = p.iter().map(|p| p.detections.len()).sum();
            black_box(p);
        };
        let iters = if batch == 1 { 50 } else { 15 };
        let s = gpu_latency(dev, 10, LATENCY_WARM, iters, &mut run);
        row(&format!("predict b{batch}{shape} (e2e, {label})"), &s, batch);
        let t = gpu_throughput(dev, THROUGHPUT_WARMUP, iters, &mut run);
        println!("    back to back {:.2} ms/call = {:.0} img/s", t, batch as f64 * 1e3 / t);
        if !shape.is_empty() {
            continue;
        }
        let opts = LetterboxOptions { stride: (batch == 1).then_some(32), ..LetterboxOptions::default() };
        let boxes: Vec<Letterbox> =
            images.iter().map(|i| Letterbox::compute(i.width, i.height, 640, 640, &opts)).collect();
        let (mut pre, mut fwd, mut post) = (Vec::new(), Vec::new(), Vec::new());
        for _ in 0..iters {
            let t0 = Instant::now();
            let x = letterbox_on_device_as(&images, &boxes, dev, prec.dtype())
                .expect("letterbox")
                .expect("GPU letterbox");
            synchronize(dev).expect("sync");
            let t1 = Instant::now();
            let out = model.forward(&x).expect("forward");
            synchronize(dev).expect("sync");
            let t2 = Instant::now();
            black_box(out.detections(&nms).expect("detections"));
            pre.push(t1 - t0);
            fwd.push(t2 - t1);
            post.push(t2.elapsed());
        }
        let (a, b, c) = (stats_dur(pre), stats_dur(fwd), stats_dur(post));
        println!(
            "    split (medians): upload + letterbox {:.2} ms, forward {:.2} ms, decode + download + NMS {:.2} ms; \
             {dets} detections in the last call",
            a.median, b.median, c.median
        );
    }
}

fn bench_train(scale: &str, dev: Device, ctx: &GpuContext, amp: bool) {
    let rng = &mut Rng::seed(1);
    let label = if amp { "amp" } else { "f32" };
    let clip = if env_str("FOLO_BENCH_CLIP", "") == "1" { 10.0 } else { 0.0 };
    let label = if clip > 0.0 { format!("{label}, clip {clip}") } else { label.to_string() };
    println!("\nfolo-{scale} training ({label})\n  [gpu load before train: {}]", gpu_load());
    let mut model = FoloModel::new(ModelConfig::new(scale, 80).expect("config")).expect("model");
    model.to_device(dev).expect("to_device");
    let groups = StandardGroups::from_module(&model).into_groups(0.01, 0.937, 5e-4);
    let musgd = env_str("FOLO_BENCH_OPTIM", "") == "musgd";
    let optim = if musgd { "MuSGD" } else { "SGD" };
    let mut opt: Box<dyn Optimizer> = if musgd {
        Box::new(MuSgd::new(groups).expect("musgd"))
    } else {
        Box::new(Sgd::new(groups).expect("sgd"))
    };
    let (mut acc, mut scaler, mut skipped) =
        (GradAccumulator::new(&model.parameters()), GradScaler::new(), 0);
    let x = Tensor::rand_uniform([16, 3, 640, 640], 0.0, 1.0, rng).to_device(dev).expect("upload");
    let targets: Vec<ImageTargets> = (0..16)
        .map(|_| ImageTargets {
            boxes: (0..8)
                .map(|_| {
                    let (cx, cy) = (rng.uniform(64.0, 576.0), rng.uniform(64.0, 576.0));
                    let (w, h) = (rng.uniform(16.0, 128.0), rng.uniform(16.0, 128.0));
                    Xyxy::new(cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0)
                })
                .collect(),
            labels: (0..8).map(|_| (rng.uniform(0.0, 80.0) as u32).min(79)).collect(),
        })
        .collect();
    let lcfg = LossConfig::default();
    let profile: std::cell::RefCell<[Profile; 4]> = Default::default();
    let reserved = std::cell::Cell::new(0u64);
    let mut step = |split: bool, host: bool| {
        let (mut phase, mut enc, mut mark) = (0, [Duration::ZERO; 4], Instant::now());
        let mut sync = |on: bool| {
            enc[phase] = mark.elapsed();
            if on {
                synchronize(dev).expect("sync");
            }
            if split && let Some((_, r)) = ctx.device_memory() {
                reserved.set(reserved.get().max(r));
            }
            for r in ctx.profile_take() {
                let mut p = profile.borrow_mut();
                let e = p[phase].entry(r.label).or_default();
                *e = (e.0 + r.count, e.1 + r.ms);
            }
            phase += 1;
            mark = Instant::now();
        };
        let t0 = Instant::now();
        let out = {
            let _a = amp.then(folo_core::autocast);
            model.forward(&x).expect("forward")
        };
        let (box_raw, cls_raw) =
            (out.box_raw.to_dtype(DType::F32).unwrap(), out.cls_raw.to_dtype(DType::F32).unwrap());
        sync(split);
        let t1 = Instant::now();
        let loss = if host {
            detection_loss_host(&box_raw, &cls_raw, &out.anchors, &targets, &lcfg)
        } else {
            detection_loss(&box_raw, &cls_raw, &out.anchors, &targets, &lcfg)
        }
        .expect("loss");
        sync(split);
        let t2 = Instant::now();
        let total =
            if amp { loss.total.mul_scalar(scaler.scale() as f32).unwrap() } else { loss.total.clone() };
        let grads = total.backward().expect("backward");
        drop((out, box_raw, cls_raw, total, loss));
        sync(split);
        let t3 = Instant::now();
        if amp || clip > 0.0 {
            acc.zero();
            acc.add(&grads).expect("accumulate");
            drop(grads);
            if amp {
                let finite = acc.unscale_clip(scaler.inv_scale(), clip).expect("unscale");
                if finite {
                    opt.step(&acc).expect("step");
                } else {
                    skipped += 1;
                }
                scaler.update(!finite);
            } else {
                acc.clip_grad_norm(clip).expect("clip");
                opt.step(&acc).expect("step");
            }
        } else {
            opt.step(&grads).expect("step");
            drop(grads);
        }
        sync(true);
        (t0.elapsed(), [t1 - t0, t2 - t1, t3 - t2, t3.elapsed()], enc)
    };
    let w0 = ctx.work_stats();
    for _ in 0..3 {
        step(false, false);
    }
    let w1 = ctx.work_stats();
    ctx.reset_peak_memory();
    let misses = ctx.pool_stats().misses;
    let s = stats_dur((0..10).map(|_| step(false, false).0).collect());
    let w2 = ctx.work_stats();
    let misses = ctx.pool_stats().misses - misses;
    let pool = ctx.pool_stats();
    row(&format!("train step b16 ({label}, {optim})"), &s, 16);
    let mut split = |host: bool| {
        step(true, host);
        let runs: Vec<([Duration; 4], [Duration; 4])> = (0..10)
            .map(|_| {
                let r = step(true, host);
                (r.1, r.2)
            })
            .collect();
        let m = |i: usize| stats_dur(runs.iter().map(|r| r.0[i]).collect()).median;
        let e = |i: usize| stats_dur(runs.iter().map(|r| r.1[i]).collect()).median;
        ((m(0), m(1), m(2), m(3)), [e(0), e(1), e(2), e(3)])
    };
    let ((f, l, b, o), enc) = split(false);
    println!(
        "    split (medians, each phase synchronised): forward {f:.1} ms, loss {l:.1} ms, backward {b:.1} ms, \
         {} {o:.1} ms; {} dispatches, {} submissions, {:.0} new bind groups and {:.0} new buffers per step; \
         peak {:.0} MiB live, {:.0} MiB held by the pool (need {:.0} MiB), {:.0} MiB of device memory",
        if amp { format!("unscale + check + {optim}") } else { optim.to_string() },
        (w1.dispatches - w0.dispatches) / 3,
        (w1.submissions - w0.submissions) / 3,
        (w2.bind_groups - w1.bind_groups) as f64 / 10.0,
        misses as f64 / 10.0,
        mib(pool.peak_live_bytes),
        mib(pool.peak_held_bytes),
        mib(pool.need_bytes),
        mib(reserved.get())
    );
    println!(
        "    host encode time of each phase (medians): forward {:.1} ms, loss {:.1} ms, backward {:.1} ms, step {:.1} ms",
        enc[0], enc[1], enc[2], enc[3]
    );
    if !amp && !ctx.profiling() {
        let ((_, l, b, _), _) = split(true);
        println!("    host assigner instead (detection_loss_host): loss {l:.1} ms, backward {b:.1} ms");
    }
    if ctx.profiling() {
        profile.take();
        const STEPS: usize = 5;
        for _ in 0..STEPS {
            step(true, false);
        }
        print_profile(&profile.borrow(), STEPS);
    }
    if amp {
        println!("    loss scale {} after {skipped} skipped steps", scaler.scale());
    }
}

type Profile = std::collections::HashMap<String, (u64, f64)>;

fn print_profile(profile: &[Profile; 4], steps: usize) {
    let per = 1.0 / steps as f64;
    for (name, rows) in ["forward", "loss", "backward", "optimizer"].iter().zip(profile) {
        let total: f64 = rows.values().map(|r| r.1).sum();
        let count: u64 = rows.values().map(|r| r.0).sum();
        println!(
            "    profile {name}: {:.2} ms GPU time in {} dispatches per step",
            total * per,
            count / steps as u64
        );
        let mut groups: Vec<(String, u64, f64)> = Vec::new();
        for (label, &(n, ms)) in rows {
            let tag = label.split(' ').next().unwrap_or(label);
            let kernel = label.rsplit('/').next().unwrap_or("");
            let key = if label.contains('/') { format!("{tag}/{kernel}") } else { tag.to_string() };
            match groups.iter_mut().find(|g| g.0 == key) {
                Some(g) => {
                    g.1 += n;
                    g.2 += ms;
                }
                None => groups.push((key, n, ms)),
            }
        }
        groups.sort_by(|a, b| b.2.total_cmp(&a.2));
        for (key, n, ms) in groups.iter().filter(|g| g.2 * per >= 0.02) {
            println!("      {:>7.2} ms {:>5} x  {key}", ms * per, n / steps as u64);
        }
        let mut top: Vec<_> = rows.iter().collect();
        top.sort_by(|a, b| b.1.1.total_cmp(&a.1.1));
        println!("      largest labels:");
        for (label, (n, ms)) in top.iter().take(45).filter(|r| r.1.1 * per >= 0.05) {
            println!("        {:>7.2} ms {:>4} x  {label}", ms * per, n / steps as u64);
        }
    }
}

fn main() {
    let Some((dev, ctx)) = gpu_init("benchmark") else { return };
    let s = ctx.summary();
    println!("folo-vision GPU bench on {} ({}, driver {})", s.name, s.backend, s.driver);
    let sections = env_str("FOLO_BENCH_SECTIONS", "forward,predict,train");
    let train = env_list("FOLO_BENCH_TRAIN", "f32,amp");
    let precisions = parse_precisions("f32,f16,f16tc");
    let tc = ctx.tensor_cores();
    for scale in env_list("FOLO_BENCH_SCALES", "n,s") {
        for &(_, prec, on) in &precisions {
            if !gpu_prec_ready(dev, &ctx, &scale, prec, on, "\n") {
                continue;
            }
            bench_infer(&scale, dev, &ctx, prec, on, &sections);
        }
        ctx.set_tensor_cores(tc);
        if !sections.contains("train") {
            continue;
        }
        for p in &train {
            match p.as_str() {
                "f32" => bench_train(&scale, dev, &ctx, false),
                "amp" if ctx.caps().coop_f16 && ctx.set_tensor_cores(true) => {
                    bench_train(&scale, dev, &ctx, true);
                    ctx.set_tensor_cores(tc);
                }
                "amp" => println!("\nfolo-{scale} training (amp): skipped ({})", ctx.tensor_cores_status()),
                p => panic!("FOLO_BENCH_TRAIN: f32 and / or amp, got `{p}`"),
            }
        }
    }
}
