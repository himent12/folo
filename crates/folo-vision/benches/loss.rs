//! Detection-loss benchmark: B = 16 at 640x640 (8400 anchors), 80 classes, 8 gts per image, on the CPU,
//! or paired GPU STAL (`stal_min_px = 16.0`) vs host fallback (`detection_loss_host`) on `[B=32, nc=80, A=8400]`
//! when `FOLO_BENCH_GPU_STAL=1`. Set `FOLO_BENCH_GPU_IGNORE=1` for varying pseudo-label density.
//! Run with `cargo bench -p folo-vision --bench loss`.

mod common;

use std::time::Instant;

use common::{
    bench_med_min as bench,
    detections::{Rng, bbox, targets},
    env, env_flag, gpu_init, ms, stats_f64,
};
use folo_core::Tensor;
use folo_core::backend::synchronize;
use folo_vision::assign::TalConfig;
use folo_vision::boxes::Xyxy;
use folo_vision::decode::make_anchors;
use folo_vision::loss::{
    ImageTargets, LossConfig, assign_batch, detection_loss, detection_loss_host, device_loss_supported,
};

fn bench_gpu_stal() {
    let Some((dev, ctx)) = gpu_init("benchmark GPU STAL detection loss") else { return };
    let b: usize = env("FOLO_BENCH_BATCH", 32);
    let nc: usize = env("FOLO_BENCH_NC", 80);
    let gts: usize = env("FOLO_BENCH_GTS", 12);
    let rounds: usize = env("FOLO_BENCH_ROUNDS", 15);
    let reg_max = 16usize;
    let anchors = make_anchors(640, 640, &[8, 16, 32], 0.5);
    let a = anchors.len();
    println!(
        "GPU STAL paired bench on {} ({}): B={b}, nc={nc}, A={a}, gts/img={gts} (half tiny 4..14px, half 24..240px), rounds={rounds}",
        ctx.summary().name,
        ctx.summary().backend
    );

    let mut rng = Rng::new(0x57A1_B34C);
    let reg: Vec<f32> = (0..b * 4 * reg_max * a).map(|_| 2.0 + rng.range(-1.0, 1.0)).collect();
    let cls: Vec<f32> = (0..b * nc * a).map(|_| rng.range(-10.0, -4.0)).collect();
    let bx_gpu = Tensor::from_vec(reg, [b, 4 * reg_max, a]).unwrap().to_device(dev).unwrap();
    let cx_gpu = Tensor::from_vec(cls, [b, nc, a]).unwrap().to_device(dev).unwrap();
    let targets: Vec<ImageTargets> = (0..b)
        .map(|_| {
            let mut boxes = Vec::with_capacity(gts);
            let mut labels = Vec::with_capacity(gts);
            for j in 0..gts {
                let bx = if j < gts / 2 {
                    let (w, h) = (rng.range(4.0, 14.0), rng.range(4.0, 14.0));
                    let (x, y) = (rng.range(0.0, 640.0 - w), rng.range(0.0, 640.0 - h));
                    Xyxy::new(x, y, x + w, y + h)
                } else {
                    bbox(&mut rng, 640.0, 24.0, 240.0)
                };
                boxes.push(bx);
                labels.push(rng.below(nc) as u32);
            }
            ImageTargets { boxes, labels, weights: None }
        })
        .collect();

    let cfg_std = LossConfig::default();
    let cfg_stal =
        LossConfig { tal: TalConfig { stal_min_px: 16.0, ..TalConfig::default() }, ..LossConfig::default() };
    assert!(device_loss_supported(&bx_gpu, &cfg_stal));

    // Warmup & numerical parity check.
    let g_stal = detection_loss(&bx_gpu, &cx_gpu, &anchors, &targets, &cfg_stal).unwrap();
    let h_stal = detection_loss_host(&bx_gpu, &cx_gpu, &anchors, &targets, &cfg_stal).unwrap();
    let g_std = detection_loss(&bx_gpu, &cx_gpu, &anchors, &targets, &cfg_std).unwrap();
    synchronize(dev).unwrap();
    let diff = (g_stal.total_value - h_stal.total_value).abs();
    println!(
        "parity: gpu_stal={:.4} (fg={}) vs host_stal={:.4} (fg={}), diff={diff:.2e}; gpu_std_fg={}",
        g_stal.total_value, g_stal.num_fg, h_stal.total_value, h_stal.num_fg, g_std.num_fg
    );
    assert_eq!(g_stal.num_fg, h_stal.num_fg);
    assert!(diff <= 1e-3 * h_stal.total_value.abs().max(1.0));

    for mode in ["fwd", "fwd+bwd"] {
        let do_bwd = mode == "fwd+bwd";
        let run_one = |use_host: bool, cfg: &LossConfig| -> f64 {
            let (bx, cx) = (bx_gpu.detach().requires_grad_(), cx_gpu.detach().requires_grad_());
            synchronize(dev).unwrap();
            let t0 = Instant::now();
            let out = if use_host {
                detection_loss_host(&bx, &cx, &anchors, &targets, cfg).unwrap()
            } else {
                detection_loss(&bx, &cx, &anchors, &targets, cfg).unwrap()
            };
            if do_bwd {
                let _ = out.total.backward().unwrap();
            }
            synchronize(dev).unwrap();
            ms(t0.elapsed())
        };
        let mut times = [Vec::with_capacity(rounds), Vec::with_capacity(rounds), Vec::with_capacity(rounds)];
        let cases = [(false, &cfg_stal), (false, &cfg_std), (true, &cfg_stal)];
        for _ in 0..2 {
            for &(use_host, cfg) in &cases {
                let _ = run_one(use_host, cfg);
            }
        }
        for r in 0..rounds {
            for idx in if r % 2 == 0 { [0, 2, 1] } else { [2, 1, 0] } {
                times[idx].push(run_one(cases[idx].0, cases[idx].1));
            }
        }
        let [s_gs, s_g0, s_hs] = times.each_mut().map(|v| stats_f64(v));
        println!(
            "[{mode}] GPU stal=16.0: med {:.2} ms (min {:.2}) | GPU stal=0.0: med {:.2} ms (min {:.2}) | Host fallback stal=16.0: med {:.2} ms (min {:.2}) | speedup vs host: {:.2}x (overhead vs stal=0: {:+.2} ms)",
            s_gs.median,
            s_gs.min,
            s_g0.median,
            s_g0.min,
            s_hs.median,
            s_hs.min,
            s_hs.median / s_gs.median,
            s_gs.median - s_g0.median,
        );
    }
}

fn bench_gpu_ignore() {
    let Some((dev, ctx)) = gpu_init("benchmark uncertain regions") else { return };
    let cfg = LossConfig {
        mal_gamma: 1.5,
        pseudo_weight_gamma: 1.,
        pseudo_ignore_below: 0.3,
        ..Default::default()
    };
    let b = 16;
    let anchors = make_anchors(640, 640, &[8, 16, 32], 0.5);
    let bx = Tensor::zeros([b, 64, anchors.len()]).to_device(dev).unwrap();
    let cx = Tensor::zeros([b, 80, anchors.len()]).to_device(dev).unwrap();
    println!("{}: MAL 1.5, B={b}, 640px, 80 classes, 8 active boxes/image", ctx.summary().name);
    for n in [0, 8, 32] {
        let target = ImageTargets {
            boxes: (0..8 + n)
                .map(|i| {
                    let x = (i * 43 % 500) as f32;
                    Xyxy::new(x, x, 100. + x, 125. + x)
                })
                .collect(),
            labels: (0..8 + n).collect(),
            weights: Some((0..8 + n).map(|i| if i < 8 { 1. } else { 0.2 }).collect()),
        };
        let targets = vec![target; b];
        let stats = common::time_ms(5, 40, || {
            let a = bx.detach().requires_grad_();
            let c = cx.detach().requires_grad_();
            let out = detection_loss(&a, &c, &anchors, &targets, &cfg).unwrap();
            let grads = out.total.backward().unwrap();
            ctx.sync().unwrap();
            grads
        });
        println!("{n} ignored/image: forward + backward median {:.3} ms", stats.median);
    }
}

fn main() {
    if env_flag("FOLO_BENCH_GPU_IGNORE") {
        bench_gpu_ignore();
        return;
    }
    if env_flag("FOLO_BENCH_GPU_STAL") {
        bench_gpu_stal();
        return;
    }
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    println!("folo-vision loss bench, {threads} threads available");
    let mut rng = Rng::new(0x1055);
    let (b, nc, reg_max, gts) = (16usize, 80usize, 16usize, 8usize);
    let anchors = make_anchors(640, 640, &[8, 16, 32], 0.5);
    let a = anchors.len();
    let reg: Vec<f32> = (0..b * 4 * reg_max * a).map(|_| 2.0 + rng.range(-1.0, 1.0)).collect();
    let cls: Vec<f32> = (0..b * nc * a).map(|_| rng.range(-12.0, -6.0)).collect();
    let box_raw = Tensor::from_vec(reg, [b, 4 * reg_max, a]).unwrap().requires_grad_();
    let cls_raw = Tensor::from_vec(cls, [b, nc, a]).unwrap().requires_grad_();
    let targets = targets(&mut rng, std::iter::repeat_n(gts, b), nc, 640.0, 12.0, 320.0);
    let cfg = LossConfig::default();

    let out = detection_loss(&box_raw, &cls_raw, &anchors, &targets, &cfg).unwrap();
    println!("B {b}, A {a}, nc {nc}: {} foreground anchors, items {:?}", out.num_fg, out.items);
    bench("assign_batch (decode + TAL, 16 images)", 20, || {
        assign_batch(&box_raw, &cls_raw, &anchors, &targets, &cfg).unwrap()
    });
    bench("detection_loss forward", 20, || {
        detection_loss(&box_raw, &cls_raw, &anchors, &targets, &cfg).unwrap()
    });
    bench("detection_loss forward + backward", 20, || {
        detection_loss(&box_raw, &cls_raw, &anchors, &targets, &cfg).unwrap().total.backward().unwrap()
    });
}
