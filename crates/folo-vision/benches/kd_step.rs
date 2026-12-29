//! The distillation term of one COCO training batch on the GPU (docs/MODEL.md §8.9): tensor path vs fused kernel.
//! Run with `cargo bench -p folo-vision --bench kd_step` (`FOLO_BENCH_ROUNDS`, default 5; `FOLO_GPU_PROFILE=1`).

mod common;

use common::{env, stats_f64, time_ms};
use folo_core::backend::synchronize;
use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor};
use folo_vision::loss::distill::{distill_loss_fused, vfm_relation_loss};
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
    if std::env::var_os("FOLO_BENCH_VFM").is_some() {
        let rng = &mut Rng::seed(0);
        for side in [15, 20, 25] {
            let make = |channels, rng: &mut Rng| {
                Tensor::randn([B, channels, side, side], 0.0, 1.0, rng).to_device(dev).unwrap()
            };
            let (student, target) = (make(512, rng).requires_grad_(), make(384, rng));
            let mask = Tensor::full_with([B, 1, side, side], 1.0, DType::F32, dev).unwrap();
            let stats = time_ms(3, 10 * rounds, || {
                let loss = vfm_relation_loss(&student, &target, &mask, 1.0).unwrap();
                drop(loss.backward().unwrap());
                synchronize(dev).unwrap();
            });
            println!(
                "P5 patch affinity F32 B={B} 512/384 channels {side}x{side} forward + backward median {:.3} ms",
                stats.median
            );
        }
        return;
    }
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
            let m = time_ms(0, 30, || call(dev, fused, &s, &t, &cfg)).median;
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
