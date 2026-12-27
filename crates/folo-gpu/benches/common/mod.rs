//! Shared timing, table formatting, and buffer-allocation helpers for `folo-gpu` micro-benchmarks.
#![allow(dead_code)]

use std::time::Instant;

use folo_core::{DType as CoreDType, Device, Tensor, rng::Rng};
use folo_gpu::kernels::conv::Conv2dDesc;
use folo_gpu::kernels::coop::CoopConfig;
use folo_gpu::kernels::optim::{ManyItem, OptimUpdate};
use folo_gpu::{DType, GpuBuffer, GpuContext, GpuTensor};

pub const COOP_CONFIGS: [CoopConfig; 5] =
    [CoopConfig::C128X128, CoopConfig::C64X128, CoopConfig::C64X64, CoopConfig::C32X128, CoopConfig::C16X256];

/// `(target_secs, warmup, probe, min_iters, max_iters)`.
pub type Timing = (f64, usize, usize, usize, usize);
pub const FAST: Timing = (0.06, 5, 5, 5, 300);
pub const STD: Timing = (0.15, 3, 1, 3, 300);
pub const GEMM: Timing = (0.15, 3, 1, 3, 200);
pub const EW: Timing = (0.15, 3, 1, 3, 500);

pub fn env_flag(name: &str) -> bool {
    std::env::var(name).is_ok()
}

pub fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

pub fn dt_label(dt: CoreDType) -> &'static str {
    if dt == CoreDType::F16 { "F16" } else { "F32" }
}

pub fn to_f32(t: &Tensor) -> Tensor {
    if t.dtype() == CoreDType::F32 { t.clone() } else { t.to_dtype(CoreDType::F32).unwrap() }
}

pub fn dev_randn(dev: Device, shape: &[usize], mean: f32, std: f32, dt: CoreDType, rng: &mut Rng) -> Tensor {
    let t = Tensor::randn(shape, mean, std, rng).to_device(dev).unwrap();
    if dt == CoreDType::F16 { t.to_dtype(CoreDType::F16).unwrap() } else { t }
}

pub fn dev_leaf(dev: Device, shape: &[usize], mean: f32, std: f32, dt: CoreDType, rng: &mut Rng) -> Tensor {
    dev_randn(dev, shape, mean, std, dt, rng).detach().requires_grad_()
}

pub fn upload_rand(ctx: &GpuContext, n: usize, dtype: DType, rng: &mut Rng) -> GpuTensor {
    let data: Vec<f32> = (0..n).map(|_| (rng.next_f32() - 0.5) * 0.25).collect();
    GpuTensor::from_slice(ctx, &data, &[n]).unwrap().to_dtype(dtype).unwrap()
}

pub fn trace_count<R>(ctx: &GpuContext, f: impl FnOnce() -> R) -> (R, usize) {
    ctx.trace_begin();
    let r = f();
    (r, ctx.trace_end().len())
}

pub fn max_abs_err(a: &Tensor, b: &Tensor) -> f32 {
    let (av, bv) = (to_f32(a).to_vec::<f32>().unwrap(), to_f32(b).to_vec::<f32>().unwrap());
    av.into_iter().zip(bv).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
}

pub fn measure_loss_vram(
    ctx: &GpuContext,
    f: impl FnOnce() -> Tensor,
    seed: &Tensor,
    sync_mid: bool,
) -> (f64, f64, u64) {
    ctx.sync().unwrap();
    let (base, ws0) = (ctx.vram_stats().live_bytes, ctx.work_stats());
    ctx.reset_peak_memory();
    let loss = f();
    if sync_mid {
        ctx.sync().unwrap();
    }
    let tape = ctx.vram_stats().live_bytes.saturating_sub(base);
    let grads = loss.backward_with(seed).unwrap();
    let ws1 = ctx.work_stats();
    ctx.sync().unwrap();
    let peak = ctx.peak_memory().peak_live_bytes.saturating_sub(base);
    drop((grads, loss));
    ctx.sync().unwrap();
    let waits = (ws1.spin_waits + ws1.blocked_waits) - (ws0.spin_waits + ws0.blocked_waits);
    (tape as f64 / (1024.0 * 1024.0), peak as f64 / (1024.0 * 1024.0), waits)
}

pub fn with_tensor_cores<R>(ctx: &GpuContext, on: bool, f: impl FnOnce() -> R) -> R {
    let prev = ctx.tensor_cores();
    ctx.set_tensor_cores(on);
    let out = f();
    ctx.set_tensor_cores(prev);
    out
}

pub fn init_ctx(name: &str) -> Option<GpuContext> {
    GpuContext::new()
        .map_err(|e| eprintln!("skipping {name} bench: {e}"))
        .ok()
        .inspect(|ctx| println!("adapter: {}", ctx.summary()))
}

pub fn init_dev(name: &str) -> Option<(Device, GpuContext)> {
    folo_gpu::init().map_err(|e| eprintln!("skipping {name} bench: {e}")).ok().map(|dev| {
        let ctx = GpuContext::shared().unwrap();
        println!("adapter: {}", ctx.summary());
        (dev, ctx)
    })
}

/// Skip a benchmark if the adapter cannot bind all its storage buffers.
pub fn init_with_buffers(name: &str, required: u32) -> Option<(Device, GpuContext)> {
    let (dev, ctx) = init_dev(name)?;
    let slots = ctx.caps().max_storage_buffers;
    if slots < required {
        eprintln!("{name}: skipping (max_storage_buffers {slots} < {required})");
        return None;
    }
    Some((dev, ctx))
}

/// Training benchmarks run half precision first when the backend can compute it.
pub fn training_dtypes(dev: Device) -> &'static [folo_core::DType] {
    use folo_core::DType::{F16, F32};
    if folo_core::backend::computes_f16(dev) { &[F16, F32] } else { &[F32] }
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
    let ((oh, ow), (kh, kw), es) = (d.output().unwrap(), d.win.kernel, d.dtype.size() as u64);
    (
        alloc_zeroed(ctx, es * (d.n * d.c_in * d.h * d.w) as u64),
        alloc_zeroed(ctx, es * (d.c_out * d.c_in / d.groups * kh * kw) as u64),
        alloc_zeroed(ctx, es * d.c_out as u64),
        ctx.alloc(es * (d.n * d.c_out * oh * ow) as u64).unwrap(),
    )
}

pub fn alloc_many_optim(ctx: &GpuContext, lens: &[usize]) -> [Vec<GpuBuffer>; 4] {
    [0; 4].map(|_| lens.iter().map(|&n| alloc_zeroed(ctx, DType::F32.bytes(n))).collect())
}

pub fn many_items<'a>(bufs: &'a [Vec<GpuBuffer>; 4], lens: &[usize]) -> Vec<ManyItem<'a>> {
    lens.iter()
        .enumerate()
        .map(|(i, &n)| ManyItem {
            p: bufs[0][i].raw(),
            g: bufs[1][i].raw(),
            s0: Some(bufs[2][i].raw()),
            s1: Some(bufs[3][i].raw()),
            n,
        })
        .collect()
}

pub fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

/// Measure live MiB after forward, peak MiB across both passes and the dispatch count.
/// Hold gradients through the peak sample. The backward pass controls the lifetime of the outputs.
pub fn measure_step(
    ctx: &GpuContext,
    run_fwd: impl FnOnce() -> Vec<Tensor>,
    run_bwd: impl FnOnce(Vec<Tensor>) -> Vec<folo_core::Grads>,
) -> (f64, f64, u64) {
    ctx.sync().unwrap();
    let base = ctx.vram_stats().live_bytes;
    let d0 = ctx.work_stats().dispatches;
    ctx.reset_peak_memory();

    let outs = run_fwd();
    ctx.sync().unwrap();
    let tape_bytes = ctx.vram_stats().live_bytes.saturating_sub(base);

    let gs = run_bwd(outs);
    ctx.sync().unwrap();
    let peak_bytes = ctx.peak_memory().peak_live_bytes.saturating_sub(base);
    let dispatches = ctx.work_stats().dispatches - d0;
    drop(gs);
    ctx.sync().unwrap();
    (tape_bytes as f64 / (1024.0 * 1024.0), peak_bytes as f64 / (1024.0 * 1024.0), dispatches)
}

/// Measure alternating reference and fused runs, returning the median per call for each.
pub fn time_pair<const PAIRS: usize, const WARMUP: usize>(
    ctx: &GpuContext,
    repeats: usize,
    units_per_second: f64,
    mut reference: impl FnMut(),
    mut fused: impl FnMut(),
) -> (f64, f64) {
    let mut samples = [Vec::with_capacity(PAIRS), Vec::with_capacity(PAIRS)];
    for i in 0..PAIRS {
        for side in [i % 2, 1 - i % 2] {
            let mut run = || if side == 0 { reference() } else { fused() };
            for _ in 0..WARMUP {
                run();
            }
            ctx.sync().unwrap();
            let start = Instant::now();
            for _ in 0..repeats {
                run();
            }
            ctx.sync().unwrap();
            let elapsed = start.elapsed().as_secs_f64() * units_per_second / repeats as f64;
            samples[side].push(elapsed);
        }
    }
    let [a, b] = samples;
    (median(a), median(b))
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
pub fn time_ctx(ctx: &GpuContext, (target, warmup, probe, min, max): Timing, mut f: impl FnMut()) -> f64 {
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
    let iters = ((target / (t.elapsed().as_secs_f64() / probe as f64).max(1e-6)) as usize).clamp(min, max);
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
    best_of_3(((0.15 / t.elapsed().as_secs_f64().max(1e-6)) as usize).clamp(3, 300), run)
}

pub fn row(w: usize, (ms_p, rate_p): (usize, usize), name: &str, secs: f64, units: f64) {
    println!("{name:<w$} {:>10.ms_p$} {:>10.rate_p$}", secs * 1e3, units / secs / 1e9);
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

/// Compare an explicit convolution plan with automatic dispatch on the
/// same tensors. Return median microseconds per call and the largest
/// absolute difference between the two outputs.
pub fn conv_pair(ctx: &GpuContext, out: &folo_gpu::GpuTensor, dispatch: impl Fn(bool)) -> (f64, f64, f32) {
    // All-ones is a NaN in both storage formats. Clear the answer before
    // each check so a missing store cannot inherit a correct previous value.
    let verify = |automatic| {
        let words = (out.numel() * out.dtype().size()).div_ceil(4);
        folo_gpu::kernels::strided::fill_words(ctx, out.raw(), words, u32::MAX, u32::MAX).unwrap();
        dispatch(automatic);
        out.to_vec().unwrap()
    };
    let expected = verify(false);
    let got = verify(true);
    let mut max_err = 0.0_f32;
    for (x, y) in expected.into_iter().zip(got) {
        assert!(x.is_finite() && y.is_finite());
        max_err = max_err.max((x - y).abs());
    }
    let (pairs, repeats) =
        (env_usize("FOLO_BENCH_PAIRS", 9).max(1), env_usize("FOLO_BENCH_REPEATS", 128).max(1));
    let mut samples = vec![[0.0_f64; 2]; pairs];
    let use_ts = ctx.profiling();
    for (i, pair) in samples.iter_mut().enumerate() {
        for j in 0..2 {
            let mode = (i + j) % 2;
            for _ in 0..8.min(repeats) {
                dispatch(mode == 1);
            }
            ctx.sync().unwrap();
            if use_ts {
                let _ = ctx.profile_take();
            }
            let now = Instant::now();
            for _ in 0..repeats {
                dispatch(mode == 1);
            }
            ctx.sync().unwrap();
            pair[mode] = if use_ts {
                ctx.profile_take().iter().map(|r| r.ms).sum::<f64>() * 1e3 / repeats as f64
            } else {
                now.elapsed().as_secs_f64() * 1e6 / repeats as f64
            };
        }
    }
    let [old, auto] = [0, 1].map(|mode| {
        let mut x: Vec<f64> = samples.iter().map(|pair| pair[mode]).collect();
        x.sort_by(f64::total_cmp);
        x[x.len() / 2]
    });

    (old, auto, max_err)
}
