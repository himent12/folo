//! The distillation term of one COCO training batch on the GPU (docs/MODEL.md §8.9): tensor path vs fused kernel.
//! Run with `cargo bench -p folo-vision --bench kd_step` (`FOLO_BENCH_ROUNDS`, default 5; `FOLO_GPU_PROFILE=1`).

mod common;

use std::time::Instant;

use common::{env, median_dur, stats_f64};
use folo_core::backend::synchronize;
use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor};
use folo_vision::loss::distill::distill_loss_fused;
use folo_vision::loss::{DistillConfig, DistillLoss, DistillTargets, TeacherView, distill_loss};

const B: usize = 16;
const NC: usize = 80;
const A: usize = 8400;
const R: usize = 16;

fn call(dev: Device, fused: bool, s: &[Tensor; 2], t: &[Tensor; 2], cfg: &DistillConfig) -> f32 {
    let (z, x) = (s[0].detach().requires_grad_(), s[1].detach().requires_grad_());
    let out: DistillLoss = if fused {
        distill_loss_fused(&z, &x, &t[0], &t[1], 120.0, cfg).expect("fused")
    } else {
        let view = TeacherView::new(&t[0], &t[1], R, cfg.temperature).expect("view");
        let targets = DistillTargets::new(&view).expect("targets");
        distill_loss(&z, &x, &targets, 120.0, cfg).expect("tensor path")
    };
    drop(out.total.backward().expect("backward"));
    synchronize(dev).expect("sync");
    out.cls + out.dfl
}

fn main() {
    let dev = folo_gpu::init().expect("a GPU");
    let ctx = folo_gpu::context_for(dev).expect("context");
    let rounds: usize = env("FOLO_BENCH_ROUNDS", 5);
    let cfg = DistillConfig::new("t");
    println!("kd_step: {} ({}), B {B}, nc {NC}, A {A}, reg_max {R}", ctx.summary().name, dev);
    let rng = &mut Rng::seed(0);
    let on = |t: Tensor, dt: DType| t.to_device(dev).expect("upload").to_dtype(dt).expect("dtype");
    let s = [
        on(Tensor::randn([B, 4 * R, A], 0.0, 2.0, rng), DType::F32),
        on(Tensor::rand_uniform([B, NC, A], -9.0, 2.0, rng), DType::F32),
    ];
    let t = [
        on(Tensor::randn([B, 4 * R, A], 0.0, 2.0, rng), DType::F16),
        on(Tensor::rand_uniform([B, NC, A], -9.0, 2.0, rng), DType::F16),
    ];
    for fused in [false, true] {
        for _ in 0..5 {
            call(dev, fused, &s, &t, &cfg);
        }
    }
    let (a, b) = (call(dev, false, &s, &t, &cfg), call(dev, true, &s, &t, &cfg));
    println!("reported terms: tensor path {a}, fused {b}");
    if ctx.profiling() {
        for fused in [false, true] {
            ctx.profile_take();
            call(dev, fused, &s, &t, &cfg);
            let rows = ctx.profile_take();
            let total: f64 = rows.iter().map(|r| r.ms).sum();
            println!(
                "{}: GPU {total:.3} ms in {} commands",
                if fused { "fused" } else { "tensor path" },
                rows.iter().map(|r| r.count).sum::<u64>()
            );
            for r in rows.iter().take(12) {
                println!("  {:>8.3} ms {:>4}x {}", r.ms, r.count, r.label);
            }
        }
        return;
    }
    let (mut tp, mut fu) = (Vec::new(), Vec::new());
    for round in 0..rounds {
        for fused in [false, true] {
            let times: Vec<_> = (0..30)
                .map(|_| {
                    let t0 = Instant::now();
                    call(dev, fused, &s, &t, &cfg);
                    t0.elapsed()
                })
                .collect();
            let m = median_dur(times);
            println!(
                "round {round} {}: median {m:.3} ms per call",
                if fused { "fused" } else { "tensor path" }
            );
            if fused { fu.push(m) } else { tp.push(m) }
        }
    }
    let (s0, s1) = (stats_f64(&mut tp), stats_f64(&mut fu));
    let (hi0, hi1) = (*tp.last().unwrap(), *fu.last().unwrap());
    println!("tensor path: median of round medians {:.3} ms (min {:.3}, max {hi0:.3})", s0.median, s0.min);
    println!(
        "fused:       median of round medians {:.3} ms (min {:.3}, max {hi1:.3}); {:.2}x",
        s1.median,
        s1.min,
        s0.median / s1.median
    );
}
