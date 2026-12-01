//! Shared timing and buffer-allocation helpers for `folo-gpu` micro-benchmarks.
#![allow(dead_code)]

use std::time::Instant;

use folo_core::Device;
use folo_gpu::kernels::conv::Conv2dDesc;
use folo_gpu::kernels::optim::OptimUpdate;
use folo_gpu::{DType, GpuBuffer, GpuContext};

pub fn init_ctx(name: &str) -> Option<GpuContext> {
    match GpuContext::new() {
        Ok(ctx) => {
            println!("adapter: {}", ctx.summary());
            Some(ctx)
        }
        Err(e) => {
            eprintln!("skipping {name} bench: {e}");
            None
        }
    }
}

pub fn init_dev(name: &str) -> Option<(Device, GpuContext)> {
    match folo_gpu::init() {
        Ok(dev) => Some((dev, GpuContext::shared().unwrap())),
        Err(e) => {
            eprintln!("skipping {name} bench: {e}");
            None
        }
    }
}

pub fn dtypes(ctx: &GpuContext) -> &'static [DType] {
    if ctx.caps().shader_f16 { &[DType::F32, DType::F16] } else { &[DType::F32] }
}

pub fn alloc_zeroed(ctx: &GpuContext, bytes: u64) -> GpuBuffer {
    let b = ctx.alloc(bytes).unwrap();
    ctx.clear(b.raw(), b.size());
    b
}

pub fn alloc_conv_bufs(ctx: &GpuContext, d: &Conv2dDesc) -> (GpuBuffer, GpuBuffer, GpuBuffer, GpuBuffer) {
    let (oh, ow) = d.output().unwrap();
    let (kh, kw) = d.win.kernel;
    let es = d.dtype.size() as u64;
    let x = alloc_zeroed(ctx, es * (d.n * d.c_in * d.h * d.w) as u64);
    let w = alloc_zeroed(ctx, es * (d.c_out * d.c_in / d.groups * kh * kw) as u64);
    let b = alloc_zeroed(ctx, es * d.c_out as u64);
    let y = ctx.alloc(es * (d.n * d.c_out * oh * ow) as u64).unwrap();
    (x, w, b, y)
}

pub fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

pub fn time_ms(warmup: usize, iters: usize, mut f: impl FnMut()) -> f64 {
    for _ in 0..warmup {
        f();
    }
    median(
        (0..iters)
            .map(|_| {
                let t = Instant::now();
                f();
                t.elapsed().as_secs_f64() * 1e3
            })
            .collect(),
    )
}

fn best_of_3(iters: usize, mut run: impl FnMut(usize)) -> f64 {
    (0..3)
        .map(|_| {
            let t = Instant::now();
            run(iters);
            t.elapsed().as_secs_f64() / iters as f64
        })
        .fold(f64::INFINITY, f64::min)
}

/// Best of three timed runs of `f` on `ctx` (flushing every 8 dispatches), auto-calibrated to `target_secs`.
pub fn time_ctx(
    ctx: &GpuContext,
    target_secs: f64,
    warmup: usize,
    probe: usize,
    min_iters: usize,
    max_iters: usize,
    mut f: impl FnMut(),
) -> f64 {
    let mut run = |n: usize| {
        for i in 0..n {
            if i % 8 == 7 {
                ctx.flush();
            }
            f();
        }
        ctx.sync().unwrap();
    };
    run(warmup);
    let t = Instant::now();
    run(probe);
    let per = (t.elapsed().as_secs_f64() / probe as f64).max(1e-6);
    let iters = ((target_secs / per) as usize).clamp(min_iters, max_iters);
    best_of_3(iters, run)
}

/// Best of three timed runs of `f` on `dev`, synchronized via `folo_core::backend::synchronize`.
pub fn time_dev(dev: Device, mut f: impl FnMut()) -> f64 {
    let mut run = |n: usize| {
        for _ in 0..n {
            f();
        }
        folo_core::backend::synchronize(dev).unwrap();
    };
    run(3);
    let t = Instant::now();
    run(1);
    let iters = ((0.15 / t.elapsed().as_secs_f64().max(1e-6)) as usize).clamp(3, 300);
    best_of_3(iters, run)
}

pub fn adamw_sample() -> OptimUpdate {
    OptimUpdate::AdamW {
        decay: Some(0.9999),
        beta1: 0.9,
        one_minus_beta1: 0.1,
        beta2: 0.999,
        one_minus_beta2: 0.001,
        step_size: 1e-3,
        bc2_sqrt: 0.99,
        eps: 1e-8,
    }
}
