//! Shared timing, table formatting, and buffer-allocation helpers for `folo-gpu` micro-benchmarks.
#![allow(dead_code)]

use std::time::Instant;

use folo_core::{DType as CoreDType, Device, Grads, Tensor, rng::Rng, with_no_grad};
use folo_gpu::detect::{BoxLossKind, ClsLossKind, LossSettings, TalSettings};
use folo_gpu::kernels::conv::Conv2dDesc;
use folo_gpu::kernels::coop::CoopConfig;
use folo_gpu::kernels::optim::{ManyItem, OptimUpdate};
use folo_gpu::{DType, GpuBuffer, GpuContext, GpuTensor};
use folo_nn::{LayerNorm, Linear};

pub const COOP_CONFIGS: [CoopConfig; 5] =
    [CoopConfig::C128X128, CoopConfig::C64X128, CoopConfig::C64X64, CoopConfig::C32X128, CoopConfig::C16X256];

/// `(target_secs, warmup, probe, min_iters, max_iters)`.
pub type Timing = (f64, usize, usize, usize, usize);
pub const FAST: Timing = (0.06, 5, 5, 5, 300);
pub const STD: Timing = (0.15, 3, 1, 3, 300);
pub const GEMM: Timing = (0.15, 3, 1, 3, 200);
pub const EW: Timing = (0.15, 3, 1, 3, 500);

/// Construct a standard `Conv2dDesc` with square kernel `k`, stride `s`, padding `p`, and `groups`.
pub fn conv_desc(
    (n, c_in, h, w, c_out, groups): (usize, usize, usize, usize, usize, usize),
    (k, s, p): (usize, usize, usize),
    act: folo_gpu::UnaryOp,
    dtype: DType,
) -> Conv2dDesc {
    Conv2dDesc {
        n,
        c_in,
        h,
        w,
        c_out,
        groups,
        win: folo_gpu::kernels::pooling::Window2d::square(k, s, p),
        act,
        dtype,
    }
}

/// Build a `FlashAttnConfig` with `n_q == n_kv == n`, `scale = hd^-0.5`, and `past_len = 0`.
pub fn flash_cfg(
    [b, heads, n, head_dim]: [usize; 4],
    causal: bool,
    out_bnhd: bool,
    dtype: DType,
) -> folo_gpu::kernels::flash_attn::FlashAttnConfig {
    folo_gpu::kernels::flash_attn::FlashAttnConfig {
        b,
        heads,
        n_q: n,
        n_kv: n,
        head_dim,
        scale: (head_dim as f32).powf(-0.5),
        causal,
        past_len: 0,
        out_bnhd,
        dtype,
    }
}

/// Whether `name` matches comma-separated filter `filter` (empty filter matches everything).
pub fn matches_csv(filter: &str, name: &str, exact: bool) -> bool {
    filter.is_empty()
        || filter.split(',').any(|f| {
            let f = f.trim();
            if exact { name == f } else { name.contains(f) }
        })
}

pub fn env_flag(name: &str) -> bool {
    std::env::var(name).is_ok()
}

pub fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

pub fn dt_label(dt: CoreDType) -> &'static str {
    if dt == CoreDType::F16 { "F16" } else { "F32" }
}

/// Cast `t` to `dt` only when its dtype differs.
pub fn to_dt(t: Tensor, dt: CoreDType) -> Tensor {
    if t.dtype() == dt { t } else { t.to_dtype(dt).unwrap() }
}

/// Print tensor-core status and `shader_f16` capability for `ctx`.
pub fn print_tc_caps(ctx: &GpuContext) {
    println!(
        "tensor_cores: {} ({}), shader_f16: {}",
        ctx.tensor_cores(),
        ctx.tensor_cores_status(),
        ctx.caps().shader_f16
    );
}

/// Print the table header matching [`bench_train_pair`].
pub fn print_train_pair_header(w: usize, vram_w: usize, col0: &str, (a, b, ratio): (&str, &str, &str)) {
    println!(
        "{col0:<w$} {a:>8} {b:>8} {ratio:>8} {:>6} {:>11} {:>vram_w$} {:>8}",
        "wins", "dispatches", "peak_vram", "max_err"
    );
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

/// Build multi-scale `[8, 16, 32]` anchor centers and strides for a square `imgsz × imgsz` input.
pub fn make_anchors(imgsz: usize) -> (Vec<[f32; 2]>, Vec<f32>) {
    let (mut pts, mut strides) = (Vec::new(), Vec::new());
    for s in [8usize, 16, 32] {
        let g = imgsz / s;
        for (y, x) in (0..g).flat_map(|y| (0..g).map(move |x| (y, x))) {
            pts.push([x as f32 + 0.5, y as f32 + 0.5]);
            strides.push(s as f32);
        }
    }
    (pts, strides)
}

/// Build standard CIoU + BCE `LossSettings` for detection loss benchmarks.
pub fn detect_loss_settings(
    reg_max: usize,
    topk: usize,
    topk2: Option<usize>,
    min_box_size: f32,
    mal_gamma: f32,
    recipe: bool,
) -> LossSettings {
    LossSettings {
        reg_max,
        gains: [7.5, 0.5, 1.5],
        tal: TalSettings {
            topk,
            topk2,
            alpha: 0.5,
            beta: 6.0,
            eps: 1e-9,
            min_box_size,
            eps_free: recipe,
            nwd_weight: 0.0,
            stal_min_px: if recipe { 16.0 } else { 0.0 },
        },
        mal_gamma,
        cls_loss: ClsLossKind::Bce,
        vfl_alpha: 0.75,
        vfl_gamma: 2.0,
        qfl_beta: 2.0,
        nwd_weight: 0.0,
        box_loss: BoxLossKind::Ciou,
        rpiou_beta: 0.5,
        rpiou_kappa: 2.0,
        rpiou_delta: 0.5,
        dfl_ot_weight: if recipe { 0.25 } else { 0.0 },
        dfl_crps_weight: 0.0,
    }
}

/// Upload an `f32` slice to a `GpuBuffer` encoded as `dtype` (`F32` or `F16`).
pub fn upload_f32_as(ctx: &GpuContext, vals: &[f32], dtype: DType) -> GpuBuffer {
    match dtype {
        DType::F32 => ctx.upload(bytemuck::cast_slice(vals)).unwrap(),
        DType::F16 => {
            let bytes: Vec<u8> = vals.iter().flat_map(|&v| half::f16::from_f32(v).to_le_bytes()).collect();
            ctx.upload(&bytes).unwrap()
        }
    }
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

/// Measure alternating reference and fused runs, returning `(ref_med, fused_med, fused_wins)`.
pub fn time_pair_wins(
    ctx: &GpuContext,
    pairs: usize,
    warmup: usize,
    repeats: usize,
    units_per_second: f64,
    mut reference: impl FnMut(),
    mut fused: impl FnMut(),
) -> (f64, f64, usize) {
    let (mut ref_s, mut fus_s, mut wins) = (Vec::with_capacity(pairs), Vec::with_capacity(pairs), 0usize);
    for i in 0..pairs {
        let mut pair = [0.0f64; 2];
        for side in [i % 2, 1 - i % 2] {
            let mut run = || if side == 0 { reference() } else { fused() };
            for _ in 0..warmup {
                run();
            }
            ctx.sync().unwrap();
            let start = Instant::now();
            for _ in 0..repeats {
                run();
            }
            ctx.sync().unwrap();
            pair[side] = start.elapsed().as_secs_f64() * units_per_second / repeats as f64;
        }
        if pair[1] < pair[0] {
            wins += 1;
        }
        ref_s.push(pair[0]);
        fus_s.push(pair[1]);
    }
    (median(ref_s), median(fus_s), wins)
}

/// Measure alternating reference and fused runs, returning the median per call for each.
pub fn time_pair<const PAIRS: usize, const WARMUP: usize>(
    ctx: &GpuContext,
    repeats: usize,
    units_per_second: f64,
    reference: impl FnMut(),
    fused: impl FnMut(),
) -> (f64, f64) {
    let (a, b, _) = time_pair_wins(ctx, PAIRS, WARMUP, repeats, units_per_second, reference, fused);
    (a, b)
}

/// Warm up and return the median microseconds per call across `rounds` rounds of `reps` calls on `ctx`.
pub fn time_us_median(
    ctx: &GpuContext,
    warmup: usize,
    rounds: usize,
    reps: usize,
    mut f: impl FnMut(),
) -> f64 {
    for _ in 0..warmup {
        f();
    }
    ctx.sync().unwrap();
    median(
        (0..rounds)
            .map(|_| {
                let t0 = Instant::now();
                for _ in 0..reps {
                    f();
                }
                ctx.sync().unwrap();
                t0.elapsed().as_secs_f64() * 1e6 / reps as f64
            })
            .collect(),
    )
}

/// Measure paired `(tape_mb, peak_mb, dispatches)` for `false` (baseline) and `true` (fused),
/// releasing pooled memory after each pass.
pub fn measure_step_pair(
    ctx: &GpuContext,
    mut run_fwd: impl FnMut(bool) -> Vec<Tensor>,
    mut run_bwd: impl FnMut(Vec<Tensor>) -> Vec<Grads>,
) -> ((f64, f64, u64), (f64, f64, u64)) {
    let a = measure_step(ctx, || run_fwd(false), &mut run_bwd);
    ctx.release_memory().unwrap();
    let b = measure_step(ctx, || run_fwd(true), &mut run_bwd);
    ctx.release_memory().unwrap();
    (a, b)
}

/// Measure paired `(0.0, 0.0, dispatches)` for inference-only `false` (baseline) and `true` (fused).
pub fn trace_count_pair(ctx: &GpuContext, mut f: impl FnMut(bool)) -> ((f64, f64, u64), (f64, f64, u64)) {
    let (_, ad) = trace_count(ctx, || f(false));
    let (_, bd) = trace_count(ctx, || f(true));
    ((0.0, 0.0, ad as u64), (0.0, 0.0, bd as u64))
}

/// Print the standard paired A/B table header (`case`, `*_ms`, `speedup`, `*_disp`, `*_tapeMB`, `*_peakMB`).
pub fn print_ab_header(case_w: usize, (a_ms, b_ms): (&str, &str), (a_p, b_p): (&str, &str)) {
    println!(
        "{:<case_w$} {:>8} {:>8} {:>8} {:>7} {:>7} {:>9} {:>9} {:>9} {:>9}",
        "case",
        a_ms,
        b_ms,
        "speedup",
        format!("{a_p}_disp"),
        format!("{b_p}_disp"),
        format!("{a_p}_tapeMB"),
        format!("{b_p}_tapeMB"),
        format!("{a_p}_peakMB"),
        format!("{b_p}_peakMB"),
    );
}

/// Print one paired A/B benchmark row matching [`print_ab_header`].
pub fn print_ab_row(
    case_w: usize,
    label: &str,
    (a_ms, b_ms): (f64, f64),
    (a_tape, a_peak, a_disp): (f64, f64, u64),
    (b_tape, b_peak, b_disp): (f64, f64, u64),
) {
    println!(
        "{label:<case_w$} {a_ms:>8.3} {b_ms:>8.3} {:>7.2}x {a_disp:>7} {b_disp:>7} {a_tape:>9.2} {b_tape:>9.2} {a_peak:>9.2} {b_peak:>9.2}",
        a_ms / b_ms,
    );
}

/// Construct a random `F32` `Linear` layer with bias on `dev` for training micro-benchmarks.
pub fn mk_linear(dev: Device, i: usize, o: usize, rng: &mut Rng) -> Linear {
    let std = (1.0 / i as f32).sqrt() * 0.5;
    Linear {
        weight: dev_leaf(dev, &[o, i], 0.0, std, CoreDType::F32, rng),
        bias: Some(dev_leaf(dev, &[o], 0.0, 0.05, CoreDType::F32, rng)),
    }
}

/// Construct a random `F32` `LayerNorm` on `dev` for training micro-benchmarks.
pub fn mk_layer_norm(dev: Device, dim: usize, eps: f64, rng: &mut Rng) -> LayerNorm {
    let w = dev_leaf(dev, &[dim], 1.0, 0.05, CoreDType::F32, rng);
    let b = dev_leaf(dev, &[dim], 0.0, 0.05, CoreDType::F32, rng);
    LayerNorm::from_tensors(dim, Some(w), Some(b), eps).unwrap()
}

/// Run a `Linear` matmul without its bias and return `(matmul_out, bias_ref)` for fused bias consumers.
pub fn linear_no_bias<'a>(layer: &'a Linear, inp: &Tensor) -> (Tensor, &'a Tensor) {
    let (o, i) = layer.weight.dims2().unwrap();
    let rows = inp.numel() / i;
    let mut sh = inp.dims().to_vec();
    *sh.last_mut().unwrap() = o;
    let y = inp.reshape([rows, i]).unwrap().matmul(&layer.weight.t().unwrap()).unwrap().reshape(sh).unwrap();
    (y, layer.bias.as_ref().unwrap())
}

/// Unfused AMP bias addition: cached `F16` bias add in forward, `F32` column-sum in backward.
pub fn amp_linear_bias(x: &Tensor, bias: &Tensor) -> Tensor {
    let shape = x.dims().to_vec();
    let d = bias.numel();
    let rows = x.reshape([x.numel() / d, d]).unwrap();
    let out = with_no_grad(|| rows.add(&bias.to_f16_cached().unwrap()).unwrap());
    let (r_req, b_req) = (rows.requires_grad(), bias.requires_grad());
    Tensor::custom_op("linear_bias_autocast", &[&rows, bias], out, move |g| {
        let gr = r_req.then(|| g.clone());
        let gb = b_req.then(|| g.reduce_sum_as([0], false, CoreDType::F32)).transpose()?;
        Ok(vec![gr, gb])
    })
    .unwrap()
    .reshape(shape)
    .unwrap()
}

/// Run a paired alternating A/B training step benchmark printing latency, speedup, wins, dispatch count,
/// peak VRAM, and max absolute error between `run_step(false)` and `run_step(true)`.
#[allow(clippy::too_many_arguments)]
pub fn bench_train_pair(
    ctx: &GpuContext,
    label: &str,
    (label_w, vram_w): (usize, usize),
    prewarm: bool,
    pairs: usize,
    warmup: usize,
    repeats: usize,
    run_step: impl Fn(bool) -> (Tensor, Grads),
) {
    if prewarm {
        for is_fused in [false, true] {
            drop(run_step(is_fused));
            ctx.sync().unwrap();
        }
    }
    let measure = |fused: bool| {
        ctx.sync().unwrap();
        let base = ctx.vram_stats().live_bytes;
        let d0 = ctx.work_stats().dispatches;
        ctx.reset_peak_memory();
        let (y, gs) = run_step(fused);
        ctx.sync().unwrap();
        let peak = ctx.peak_memory().peak_live_bytes.saturating_sub(base) as f64 / (1024.0 * 1024.0);
        let disp = ctx.work_stats().dispatches - d0;
        let out_copy = y.detach().to_device(Device::Cpu).unwrap();
        drop((gs, y));
        ctx.sync().unwrap();
        (out_copy, peak, disp)
    };
    let (yu, peak_u, disp_u) = measure(false);
    let (yf, peak_f, disp_f) = measure(true);
    let err = max_abs_err(&yu, &yf);
    let (u_ms, f_ms, wins) =
        time_pair_wins(ctx, pairs, warmup, repeats, 1e3, || drop(run_step(false)), || drop(run_step(true)));
    println!(
        "{label:<label_w$} {u_ms:>8.2} {f_ms:>8.2} {:>7.2}x {:>3}/{pairs:<2} {:>11} {:>vram_w$} {err:>8.2e}",
        u_ms / f_ms,
        wins,
        format!("{disp_u}->{disp_f}"),
        format!("{peak_u:.0}->{peak_f:.0}MB"),
    );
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
    let [old, auto] = [0, 1].map(|m| median(samples.iter().map(|p| p[m]).collect()));
    (old, auto, max_err)
}
