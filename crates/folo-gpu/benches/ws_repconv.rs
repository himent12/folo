//! Paired A/B timing, dispatch count, and peak/tape VRAM benchmark for fused GPU `ws_repconv_fold`
//! against the previous multi-op composite (`pad` x 4, `add` x 4, `mul` with `[C, C]` `eye`)
//! across individual channel shapes and full `folo2-s` / `folo2-l` / `folo2-x` `WsQARepConv3x3` stacks.

mod common;

use std::time::Instant;

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, with_no_grad};
use folo_gpu::{GpuContext, ws_repconv_fold};

struct Layer {
    w3x3: Tensor,
    w1x3: Tensor,
    w3x1: Tensor,
    w1x1: Tensor,
    gamma_id: Option<Tensor>,
    eye: Option<Tensor>,
    grad_w: Tensor,
}

impl Layer {
    fn new(dev: Device, dt: DType, co: usize, ci: usize, has_gid: bool, rng: &mut Rng) -> Self {
        let mk = |shape: &[usize], rng: &mut Rng| {
            let t = Tensor::randn(shape, 0.0, 0.25, rng).to_device(dev).unwrap();
            let t = if dt == DType::F16 { t.to_dtype(DType::F16).unwrap() } else { t };
            t.detach().requires_grad_()
        };
        let (gamma_id, eye) = if has_gid {
            let g = mk(&[co], rng);
            let e = with_no_grad(|| Tensor::eye(co).to_device(dev).unwrap().to_dtype(dt).unwrap());
            (Some(g), Some(e))
        } else {
            (None, None)
        };
        let grad_w = with_no_grad(|| {
            let t = Tensor::randn([co, ci, 3, 3], 0.0, 0.5, rng).to_device(dev).unwrap();
            if dt == DType::F16 { t.to_dtype(DType::F16).unwrap() } else { t }
        });
        Self {
            w3x3: mk(&[co, ci, 3, 3], rng),
            w1x3: mk(&[co, ci, 1, 3], rng),
            w3x1: mk(&[co, ci, 3, 1], rng),
            w1x1: mk(&[co, ci, 1, 1], rng),
            gamma_id,
            eye,
            grad_w,
        }
    }

    fn unfused_fwd(&self) -> Tensor {
        let mut w = self.w3x3.clone();
        w = w.add(&self.w1x3.pad(&[(1, 1), (0, 0)], 0.0).unwrap()).unwrap();
        w = w.add(&self.w3x1.pad(&[(0, 0), (1, 1)], 0.0).unwrap()).unwrap();
        w = w.add(&self.w1x1.pad(&[(1, 1), (1, 1)], 0.0).unwrap()).unwrap();
        if let (Some(g), Some(eye)) = (&self.gamma_id, &self.eye) {
            let c = self.w3x3.dims()[0];
            let id_1x1 = g.reshape([c, 1]).unwrap().mul(eye).unwrap().reshape([c, c, 1, 1]).unwrap();
            w = w.add(&id_1x1.pad(&[(1, 1), (1, 1)], 0.0).unwrap()).unwrap();
        }
        w
    }

    fn fused_fwd(&self) -> Tensor {
        ws_repconv_fold(&self.w3x3, &self.w1x3, &self.w3x1, &self.w1x1, self.gamma_id.as_ref()).unwrap()
    }
}

/// Exact `WsQARepConv3x3` layer specs (`(co, ci, has_gamma_id)`) of `folo2-s`, `folo2-l`, and `folo2-x` (O2m).
fn model_specs(scale: &str) -> Vec<(usize, usize, bool)> {
    let mut v = Vec::new();
    let mut push = |n: usize, co: usize, ci: usize| {
        for _ in 0..n {
            v.push((co, ci, co == ci));
        }
    };
    match scale {
        "folo2-s" => {
            // stage2(1x32), stage3(2x64), stage4(2x128), stage5(3x192), td4(1x128), out3(1x64), out4(1x128), out5(1x192)
            // head: 3x(box0: 32<-{128,256,384}, box1: 32, cls0: 64)
            push(1, 32, 32);
            push(2, 64, 64);
            push(2, 128, 128);
            push(3, 192, 192);
            push(1, 128, 128);
            push(1, 64, 64);
            push(1, 128, 128);
            push(1, 192, 192);
            push(1, 32, 128);
            push(1, 32, 256);
            push(1, 32, 384);
            push(3, 32, 32);
            push(3, 64, 64);
        }
        "folo2-l" => {
            // stage2(2x64), stage3(4x128), stage4(4x256), stage5(4x256), td4(2x256), out3(2x128), out4(2x256), out5(2x256)
            // head: 3x(box0: 64<-{256,512,512}, box1: 64, cls0: 128)
            push(2, 64, 64);
            push(4, 128, 128);
            push(4, 256, 256);
            push(4, 256, 256);
            push(2, 256, 256);
            push(2, 128, 128);
            push(2, 256, 256);
            push(2, 256, 256);
            push(1, 64, 256);
            push(2, 64, 512);
            push(3, 64, 64);
            push(3, 128, 128);
        }
        "folo2-x" => {
            // stage2(2x80), stage3(4x160), stage4(4x320), stage5(4x320), td4(2x320), out3(2x160), out4(2x320), out5(3x320)
            // head: 3x(box0: 64<-{320,640,640}, box1: 64, cls0: 160)
            push(2, 80, 80);
            push(4, 160, 160);
            push(4, 320, 320);
            push(4, 320, 320);
            push(2, 320, 320);
            push(2, 160, 160);
            push(2, 320, 320);
            push(3, 320, 320);
            push(1, 64, 320);
            push(2, 64, 640);
            push(3, 64, 64);
            push(3, 160, 160);
        }
        _ => unreachable!(),
    }
    v
}

/// Measure (tape_mb_after_fwd, peak_mb_across_fwd_bwd, dispatches_fwd_bwd).
/// For realistic training tape accounting, each layer's `w_eff` is held until its backward (matching F32 conv2d),
/// while `eye` caches for unfused are counted separately via `extra_eye_mb`.
fn measure_stack(ctx: &GpuContext, layers: &[Layer], fused: bool) -> (f64, f64, u64) {
    ctx.sync().unwrap();
    let base = ctx.vram_stats().live_bytes;
    let d0 = ctx.work_stats().dispatches;
    ctx.reset_peak_memory();

    // Forward all layers (holding only `sum_all` / graph root like an AMP step where conv2d holds w16, not w_eff).
    let mut roots = Vec::with_capacity(layers.len());
    for l in layers {
        let w = if fused { l.fused_fwd() } else { l.unfused_fwd() };
        roots.push(w);
    }
    ctx.sync().unwrap();
    let live_with_weff = ctx.vram_stats().live_bytes.saturating_sub(base);

    // Backward all layers.
    let mut grads = Vec::with_capacity(layers.len());
    for (l, w) in layers.iter().zip(roots.drain(..)) {
        grads.push(w.backward_with(&l.grad_w).unwrap());
    }
    ctx.sync().unwrap();
    let peak_bytes = ctx.peak_memory().peak_live_bytes.saturating_sub(base);
    let dispatches = ctx.work_stats().dispatches - d0;
    drop(grads);
    ctx.sync().unwrap();
    (live_with_weff as f64 / (1024.0 * 1024.0), peak_bytes as f64 / (1024.0 * 1024.0), dispatches)
}

fn time_ab_ms(
    ctx: &GpuContext,
    repeats: usize,
    mut unfused: impl FnMut(),
    mut fused: impl FnMut(),
) -> (f64, f64) {
    const PAIRS: usize = 7;
    let mut s_u = Vec::with_capacity(PAIRS);
    let mut s_f = Vec::with_capacity(PAIRS);
    for i in 0..PAIRS {
        for j in 0..2 {
            let run_fused = (i + j) % 2 == 1;
            for _ in 0..3 {
                if run_fused { fused() } else { unfused() }
            }
            ctx.sync().unwrap();
            let t0 = Instant::now();
            for _ in 0..repeats {
                if run_fused { fused() } else { unfused() }
            }
            ctx.sync().unwrap();
            let ms = t0.elapsed().as_secs_f64() * 1e3 / repeats as f64;
            if run_fused { s_f.push(ms) } else { s_u.push(ms) }
        }
    }
    (common::median(s_u), common::median(s_f))
}

fn main() {
    let Some((dev, ctx)) = common::init_dev("ws_repconv") else { return };
    if ctx.caps().max_storage_buffers < 6 {
        eprintln!("ws_repconv: skipping (max_storage_buffers {} < 6)", ctx.caps().max_storage_buffers);
        return;
    }
    let has_f16 = folo_core::backend::computes_f16(dev);
    let dtypes: &[DType] = if has_f16 { &[DType::F16, DType::F32] } else { &[DType::F32] };
    let mut rng = Rng::seed(3200);

    println!("\n=== Full-Model WsQARepConv3x3 Stack Fold Forward + Backward (Unfused vs Fused GPU) ===");
    println!(
        "{:<24} {:<4} {:>8} {:>8} {:>8} {:>10} {:>10} {:>10} {:>10} {:>10} {:>9}",
        "model",
        "dt",
        "unf_ms",
        "fus_ms",
        "speedup",
        "unf_disp",
        "fus_disp",
        "unf_liveMB",
        "fus_liveMB",
        "unf_pkMB",
        "fus_pkMB"
    );

    for &(name, repeats) in &[("folo2-s", 16usize), ("folo2-l", 10), ("folo2-x", 8)] {
        let specs = model_specs(name);
        for &dt in dtypes {
            let layers: Vec<Layer> =
                specs.iter().map(|&(co, ci, gid)| Layer::new(dev, dt, co, ci, gid, &mut rng)).collect();
            let eye_mb: f64 = layers
                .iter()
                .filter_map(|l| l.eye.as_ref().map(|e| e.numel() * dt.size_in_bytes()))
                .sum::<usize>() as f64
                / (1024.0 * 1024.0);

            // Warmup & parity check on first layer
            let wu = layers[0].unfused_fwd();
            let wf = layers[0].fused_fwd();
            let _ = wu.backward_with(&layers[0].grad_w).unwrap();
            let _ = wf.backward_with(&layers[0].grad_w).unwrap();
            let diff = (wu.to_dtype(DType::F32).unwrap().sub(&wf.to_dtype(DType::F32).unwrap()).unwrap())
                .abs()
                .unwrap()
                .to_vec::<f32>()
                .unwrap()
                .into_iter()
                .fold(0.0f32, f32::max);
            assert!(diff < 2e-3, "{name} {dt:?} parity diff {diff}");
            drop((wu, wf));
            ctx.release_memory().unwrap();

            let (u_live, u_pk, u_disp) = measure_stack(&ctx, &layers, false);
            let (f_live, f_pk, f_disp) = measure_stack(&ctx, &layers, true);
            let (u_ms, f_ms) = time_ab_ms(
                &ctx,
                repeats,
                || {
                    for l in &layers {
                        let w = l.unfused_fwd();
                        let _ = w.backward_with(&l.grad_w).unwrap();
                    }
                },
                || {
                    for l in &layers {
                        let w = l.fused_fwd();
                        let _ = w.backward_with(&l.grad_w).unwrap();
                    }
                },
            );
            println!(
                "{:<24} {:<4} {:>8.3} {:>8.3} {:>7.2}x {:>10} {:>10} {:>10.1} {:>10.1} {:>10.1} {:>9.1}",
                format!("{name} ({} blks)", layers.len()),
                if dt == DType::F16 { "F16" } else { "F32" },
                u_ms,
                f_ms,
                u_ms / f_ms,
                u_disp,
                f_disp,
                u_live + eye_mb,
                f_live,
                u_pk + eye_mb,
                f_pk,
            );
            drop(layers);
            ctx.release_memory().unwrap();
        }
    }

    // Also measure pure tape growth when w_eff is consumed & dropped (AMP conv2d_with drops F32 w_eff after w16 cast).
    println!("\n=== Pure Autograd Tape VRAM Delta (w_eff consumed via sum_all, folo2-l 31 blocks, F32) ===");
    let layers: Vec<Layer> = model_specs("folo2-l")
        .iter()
        .map(|&(co, ci, gid)| Layer::new(dev, DType::F32, co, ci, gid, &mut rng))
        .collect();
    let eye_bytes: usize = layers.iter().filter_map(|l| l.eye.as_ref().map(|e| e.numel() * 4)).sum();
    ctx.sync().unwrap();
    let base = ctx.vram_stats().live_bytes;
    let mut u_loss = Tensor::zeros_with([], DType::F32, dev).unwrap();
    for l in &layers {
        u_loss = u_loss.add(&l.unfused_fwd().sum_all().unwrap()).unwrap();
    }
    ctx.sync().unwrap();
    let u_tape = ctx.vram_stats().live_bytes.saturating_sub(base) as f64 / (1024.0 * 1024.0);
    drop(u_loss);
    ctx.sync().unwrap();

    let base_f = ctx.vram_stats().live_bytes;
    let mut f_loss = Tensor::zeros_with([], DType::F32, dev).unwrap();
    for l in &layers {
        f_loss = f_loss.add(&l.fused_fwd().sum_all().unwrap()).unwrap();
    }
    ctx.sync().unwrap();
    let f_tape = ctx.vram_stats().live_bytes.saturating_sub(base_f) as f64 / (1024.0 * 1024.0);
    drop(f_loss);
    println!(
        "folo2-l (31 blks F32): unfused eye_cache={:.2} MiB + tape={:.2} MiB vs fused eye_cache=0.00 MiB + tape={:.4} MiB",
        eye_bytes as f64 / (1024.0 * 1024.0),
        u_tape,
        f_tape
    );
}
