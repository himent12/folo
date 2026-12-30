//! Achieved tensor-core throughput on the GEMMs and convs of real FOLO v2 AMP training steps, per shape.
//!
//! `cargo bench -p folo-gpu --bench tensor_core` (Vulkan, cooperative matrices). `FOLO_TC_ONLY=vit-s,conv` and
//! `FOLO_TC_PASS=fwd,dX,dW` filter, `FOLO_TC_BATCH` sets the 640 px batch (24), `FOLO_BENCH_ROUNDS` the timed
//! rounds and `FOLO_TC_PEAK` the peak in TFLOP/s.
//! `FOLO_TC_CSV=1` prints `case;us;TFLOPS` rows, for pairing two builds of this file (docs/GPU.md, Tensor cores).

mod common;

use std::time::Instant;

use folo_gpu::kernels::conv::{self, Conv2dDesc};
use folo_gpu::kernels::coop;
use folo_gpu::kernels::gemm::GemmDesc;
use folo_gpu::kernels::pooling::Window2d;
use folo_gpu::{DType, GpuContext, GpuTensor, UnaryOp};
use folo_test_support::FixtureRng;

/// 80 SMs x 2.55 GHz x 256 F16 FMA with F32 accumulation per clock x 2, the RTX 4080 SUPER's peak at boost clock.
const PEAK_TFLOPS: f64 = 104.4;

#[derive(Clone, Copy, PartialEq)]
enum Pass {
    Fwd,
    Dx,
    Dw,
}

enum Case {
    /// `x [rows, i] @ weight [o, i]^T` and its gradients, as the autocast tape runs them.
    Linear { rows: usize, i: usize, o: usize },
    /// `n x c_in x side x side -> c_out`, `k x k`, stride `s`.
    Conv { n: usize, c_in: usize, side: usize, c_out: usize, k: usize, s: usize },
}

fn cases(batch: usize) -> Vec<(String, Case)> {
    let mut v = Vec::new();
    let rows = batch * 1604;
    for (tag, d) in [("vit-s", 384), ("vit-b", 768)] {
        for (layer, i, o) in [("qkv", d, 3 * d), ("proj", d, d), ("fc1", d, 4 * d), ("fc2", 4 * d, d)] {
            v.push((format!("{tag} {layer} {rows}x{i}->{o}"), Case::Linear { rows, i, o }));
        }
    }
    // The costliest convs of a folo2-l step, by GPU time.
    for (c_in, side, c_out, k, s) in [
        (896, 80, 256, 1, 1),
        (480, 80, 384, 1, 1),
        (576, 40, 384, 1, 1),
        (768, 20, 384, 1, 1),
        (48, 160, 128, 1, 1),
        (128, 80, 128, 3, 1),
        (192, 40, 192, 3, 1),
        (192, 20, 192, 3, 1),
        (256, 80, 64, 3, 1),
        (48, 320, 48, 3, 2),
        (48, 160, 96, 3, 2),
        (256, 80, 256, 3, 2),
        (384, 40, 384, 3, 2),
    ] {
        v.push((
            format!("conv {k}x{k} s{s} {c_in}->{c_out} @{side}"),
            Case::Conv { n: batch, c_in, side, c_out, k, s },
        ));
    }
    v
}

fn random(ctx: &GpuContext, rng: &mut FixtureRng, len: usize) -> GpuTensor {
    // A repeated block keeps the host side of a 100 M element upload short.
    let block: Vec<half::f16> =
        (0..len.min(65_521)).map(|_| half::f16::from_f32(rng.range(-0.5, 0.5))).collect();
    let data: Vec<half::f16> = block.iter().copied().cycle().take(len).collect();
    GpuTensor::from_f16(ctx, &data, &[len]).unwrap()
}

/// Median microseconds of `run` over `rounds` batches of back-to-back dispatches.
fn time_us(ctx: &GpuContext, rounds: usize, mut run: impl FnMut()) -> f64 {
    let mut batch = |n: usize| {
        let t = Instant::now();
        for i in 0..n {
            if i % 8 == 7 {
                ctx.flush();
            }
            run();
        }
        ctx.sync().unwrap();
        t.elapsed().as_secs_f64() * 1e6 / n as f64
    };
    batch(3);
    let reps = ((12_000.0 / batch(4)) as usize).clamp(4, 256);
    common::median((0..rounds).map(|_| batch(reps)).collect())
}

fn main() {
    folo_gpu::request_tensor_cores();
    let Some(ctx) = common::init_ctx("tensor_core") else { return };
    if !ctx.tensor_cores() {
        eprintln!("skipping tensor_core bench: {}", ctx.tensor_cores_status());
        return;
    }
    let only = std::env::var("FOLO_TC_ONLY").unwrap_or_default();
    let passes = std::env::var("FOLO_TC_PASS").unwrap_or_default();
    let csv = common::env_flag("FOLO_TC_CSV");
    let rounds = common::env_usize("FOLO_BENCH_ROUNDS", 9).max(1);
    let peak = std::env::var("FOLO_TC_PEAK").ok().and_then(|v| v.parse().ok()).unwrap_or(PEAK_TFLOPS);
    if !csv {
        println!("{:<34} {:>4} {:>10} {:>8} {:>6}", "case", "pass", "us", "TFLOP/s", "peak");
    }
    let mut rng = FixtureRng::new(0x7c);
    for (name, case) in cases(common::env_usize("FOLO_TC_BATCH", 24).max(1)) {
        if !only.is_empty() && !only.split(',').any(|f| name.contains(f.trim())) {
            continue;
        }
        let (x_len, y_len, w_len, flops, desc) = match case {
            Case::Linear { rows, i, o } => (rows * i, rows * o, i * o, 2.0 * (rows * i * o) as f64, None),
            Case::Conv { n, c_in, side, c_out, k, s } => {
                let d = Conv2dDesc {
                    n,
                    c_in,
                    h: side,
                    w: side,
                    c_out,
                    groups: 1,
                    win: Window2d::square(k, s, k / 2),
                    act: UnaryOp::Identity,
                    dtype: DType::F16,
                };
                let (oh, ow) = d.output().unwrap();
                let (x, y) = (n * c_in * side * side, n * c_out * oh * ow);
                (x, y, c_out * c_in * k * k, d.flops().unwrap(), Some(d))
            }
        };
        let (x, w, y) =
            (random(&ctx, &mut rng, x_len), random(&ctx, &mut rng, w_len), random(&ctx, &mut rng, y_len));
        for (pass, label) in [(Pass::Fwd, "fwd"), (Pass::Dx, "dX"), (Pass::Dw, "dW")] {
            if !passes.is_empty() && !passes.split(',').any(|p| p.trim() == label) {
                continue;
            }
            // Weight gradients and the gradients of F32 LayerNorm outputs (qkv, fc1) are F32, the rest F16.
            let f32_dx = name.contains("qkv") || name.contains("fc1");
            let (len, out) = match pass {
                Pass::Fwd => (y_len, DType::F16),
                Pass::Dx => (x_len, if f32_dx { DType::F32 } else { DType::F16 }),
                Pass::Dw => (w_len, DType::F32),
            };
            let dst = GpuTensor::empty(&ctx, &[len], out).unwrap();
            let us = match (&desc, &case) {
                (Some(d), _) => time_us(&ctx, rounds, || match pass {
                    Pass::Fwd => drop(conv::conv2d(&ctx, d, x.raw(), w.raw(), None, dst.raw()).unwrap()),
                    Pass::Dx => conv::conv2d_backward_input(&ctx, d, y.raw(), w.raw(), dst.raw()).unwrap(),
                    Pass::Dw => {
                        conv::conv2d_backward_weight_as(&ctx, d, x.raw(), y.raw(), dst.raw(), out).unwrap()
                    }
                }),
                (None, &Case::Linear { rows, i, o }) => {
                    let (g, a, b) = match pass {
                        Pass::Fwd => (GemmDesc::new(rows, o, i, false, true, 1), &x, &w),
                        Pass::Dx => (GemmDesc::new(rows, i, o, false, false, 1), &y, &w),
                        Pass::Dw => (GemmDesc::new(i, o, rows, true, false, 1), &x, &y),
                    };
                    let g = GemmDesc { dtype: DType::F16, ..g };
                    time_us(&ctx, rounds, || {
                        coop::gemm(&ctx, &g, out, a.raw(), b.raw(), None, dst.raw(), None).unwrap()
                    })
                }
                _ => unreachable!("every conv case has a descriptor"),
            };
            let tflops = flops / us / 1e6;
            if csv {
                println!("{name} {label};{us:.2};{tflops:.2}");
            } else {
                println!("{name:<34} {label:>4} {us:>10.1} {tflops:>8.1} {:>5.0}%", 100.0 * tflops / peak);
            }
        }
    }
    assert!(ctx.tensor_cores(), "{}", ctx.tensor_cores_status());
}
