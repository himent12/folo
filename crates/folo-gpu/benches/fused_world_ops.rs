//! Real-GPU A/B latency and dispatch-reduction benchmark for the WebGPU-portable fused World/Omni kernels:
//! 1. `adagn_act` (`GroupNorm + AdaGN/FiLM + GELU/SiLU`) vs unfused composite (`group_norm` + FiLM + act)
//! 2. `qk_rmsnorm_rope2d` (`RmsNorm + RoPE2d`) vs unfused composite (`RmsNorm::forward` + `RoPE2d::apply`)
//!
//! Covers World/Omni Nano and Small shapes across `64x64`, `192x192`, `320x96`, and `640x192` in F32 & F16.

mod common;

use std::time::Instant;

use folo_core::rng::Rng;
use folo_core::{DType, NormAct, Tensor, with_no_grad};
use folo_gpu::{GpuContext, group_norm_film_act, qk_rmsnorm_rope2d};
use folo_nn::{Forward, Module, RmsNorm, RoPE2d};

fn trace_count<R>(ctx: &GpuContext, f: impl FnOnce() -> R) -> (R, usize) {
    ctx.trace_begin();
    let r = f();
    let ops = ctx.trace_end();
    (r, ops.len())
}

fn max_abs_err(a: &Tensor, b: &Tensor) -> f32 {
    let av = a.to_dtype(DType::F32).unwrap().to_vec::<f32>().unwrap();
    let bv = b.to_dtype(DType::F32).unwrap().to_vec::<f32>().unwrap();
    av.into_iter().zip(bv).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
}

/// Alternating paired median timing in microseconds per call.
fn time_ab_us(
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
            for _ in 0..4 {
                if run_fused { fused() } else { unfused() }
            }
            ctx.sync().unwrap();
            let t0 = Instant::now();
            for _ in 0..repeats {
                if run_fused { fused() } else { unfused() }
            }
            ctx.sync().unwrap();
            let us = t0.elapsed().as_secs_f64() * 1e6 / repeats as f64;
            if run_fused {
                s_f.push(us);
            } else {
                s_u.push(us);
            }
        }
    }
    (common::median(s_u), common::median(s_f))
}

#[allow(clippy::too_many_arguments)]
fn unfused_adagn(
    x: &Tensor,
    groups: usize,
    gamma: &Tensor,
    beta: &Tensor,
    scale_4d: &Tensor,
    shift_4d: &Tensor,
    ones_4d: &Tensor,
    eps: f32,
    act: NormAct,
) -> Tensor {
    let gn = x.group_norm(groups, Some(gamma), Some(beta), eps).unwrap();
    let mod_h = gn.mul(&ones_4d.add(scale_4d).unwrap()).unwrap().add(shift_4d).unwrap();
    match act {
        NormAct::None => mod_h,
        NormAct::Gelu => mod_h.gelu().unwrap(),
        NormAct::Silu => mod_h.silu().unwrap(),
    }
}

fn main() {
    let Some((dev, ctx)) = common::init_dev("fused_world_ops") else { return };
    if ctx.caps().max_storage_buffers < 7 {
        eprintln!("fused_world_ops: skipping (max_storage_buffers {} < 7)", ctx.caps().max_storage_buffers);
        return;
    }
    let has_f16 = folo_core::backend::computes_f16(dev);
    let dtypes: &[DType] = if has_f16 { &[DType::F32, DType::F16] } else { &[DType::F32] };
    let mut rng = Rng::seed(2026);

    println!("\n=== 1. Fused GroupNorm + AdaGN/FiLM + Act (`adagn_act`) vs Unfused Composite ===");
    println!(
        "{:<44} {:<4} {:>10} {:>10} {:>8} {:>9} {:>9}",
        "shape (World/Omni)", "dt", "unfused_us", "fused_us", "speedup", "dispatches", "max_err"
    );
    let adagn_cases: &[(&str, [usize; 4], usize, NormAct, usize)] = &[
        // 64x64
        ("64x64 Nano L0 [1,64,64,64] G=8 SiLU", [1, 64, 64, 64], 8, NormAct::Silu, 48),
        ("64x64 Small L1 [1,128,32,32] G=8 SiLU", [1, 128, 32, 32], 8, NormAct::Silu, 64),
        ("64x64 Nano P5 [1,192,8,8] G=8 GELU", [1, 192, 8, 8], 8, NormAct::Gelu, 96),
        ("64x64 Small P5 [1,256,8,8] G=8 GELU", [1, 256, 8, 8], 8, NormAct::Gelu, 96),
        // 192x192
        ("192x192 Nano L0 [1,64,192,192] G=8 SiLU", [1, 64, 192, 192], 8, NormAct::Silu, 24),
        ("192x192 Small L2 [1,192,48,48] G=8 SiLU", [1, 192, 48, 48], 8, NormAct::Silu, 48),
        ("192x192 Small P5 [1,256,24,24] G=8 GELU", [1, 256, 24, 24], 8, NormAct::Gelu, 64),
        // 320x96 (H=96, W=320)
        ("320x96 Nano L0 [1,64,96,320] G=8 SiLU", [1, 64, 96, 320], 8, NormAct::Silu, 24),
        ("320x96 Small L1 [1,128,48,160] G=8 SiLU", [1, 128, 48, 160], 8, NormAct::Silu, 32),
        ("320x96 Nano P5 [1,192,12,40] G=8 GELU", [1, 192, 12, 40], 8, NormAct::Gelu, 64),
        // 640x192 (H=192, W=640)
        ("640x192 Nano L0 [1,64,192,640] G=8 SiLU", [1, 64, 192, 640], 8, NormAct::Silu, 16),
        ("640x192 Nano L1 [1,96,96,320] G=8 SiLU", [1, 96, 96, 320], 8, NormAct::Silu, 20),
        ("640x192 Small L2 [1,192,48,160] G=8 SiLU", [1, 192, 48, 160], 8, NormAct::Silu, 24),
        ("640x192 Small P5 [1,256,24,80] G=8 GELU", [1, 256, 24, 80], 8, NormAct::Gelu, 48),
    ];

    for &(label, [b, c, h, w], groups, act, repeats) in adagn_cases {
        let x0 = Tensor::randn([b, c, h, w], 0.0, 1.0, &mut rng).to_device(dev).unwrap();
        let g0 = Tensor::randn([c], 1.0, 0.1, &mut rng).to_device(dev).unwrap();
        let b0 = Tensor::randn([c], 0.0, 0.1, &mut rng).to_device(dev).unwrap();
        let sc0 = Tensor::randn([b, c], 0.0, 0.2, &mut rng).to_device(dev).unwrap();
        let sh0 = Tensor::randn([b, c], 0.0, 0.2, &mut rng).to_device(dev).unwrap();
        let ones0 = Tensor::ones([b, c, 1, 1]).to_device(dev).unwrap();

        for &dt in dtypes {
            let x = if dt == DType::F32 { x0.clone() } else { x0.to_dtype(dt).unwrap() };
            let g = if dt == DType::F32 { g0.clone() } else { g0.to_dtype(dt).unwrap() };
            let bt = if dt == DType::F32 { b0.clone() } else { b0.to_dtype(dt).unwrap() };
            let sc = if dt == DType::F32 { sc0.clone() } else { sc0.to_dtype(dt).unwrap() };
            let sh = if dt == DType::F32 { sh0.clone() } else { sh0.to_dtype(dt).unwrap() };
            let sc4 = sc.reshape([b, c, 1, 1]).unwrap();
            let sh4 = sh.reshape([b, c, 1, 1]).unwrap();
            let ones4 = if dt == DType::F32 { ones0.clone() } else { ones0.to_dtype(dt).unwrap() };

            let (y_u, du) = trace_count(&ctx, || {
                with_no_grad(|| unfused_adagn(&x, groups, &g, &bt, &sc4, &sh4, &ones4, 1e-5, act))
            });
            let (y_f, df) = trace_count(&ctx, || {
                with_no_grad(|| {
                    group_norm_film_act(&x, groups, Some(&g), Some(&bt), Some(&sc), Some(&sh), 1e-5, act)
                        .unwrap()
                })
            });
            let err = max_abs_err(&y_u, &y_f);
            let (u_us, f_us) = time_ab_us(
                &ctx,
                repeats,
                || {
                    with_no_grad(|| {
                        drop(unfused_adagn(&x, groups, &g, &bt, &sc4, &sh4, &ones4, 1e-5, act));
                    })
                },
                || {
                    with_no_grad(|| {
                        drop(
                            group_norm_film_act(
                                &x,
                                groups,
                                Some(&g),
                                Some(&bt),
                                Some(&sc),
                                Some(&sh),
                                1e-5,
                                act,
                            )
                            .unwrap(),
                        );
                    })
                },
            );
            let dstr = format!("{du}->{df}");
            println!(
                "{label:<44} {:<4} {:>10.1} {:>10.1} {:>7.2}x {:>9} {:>9.2e}",
                if dt == DType::F16 { "F16" } else { "F32" },
                u_us,
                f_us,
                u_us / f_us,
                dstr,
                err
            );
        }
    }

    println!("\n=== 2. Fused QK-RMSNorm + 2D-RoPE (`qk_rmsnorm_rope2d`) vs Unfused Composite ===");
    println!(
        "{:<44} {:<4} {:>10} {:>10} {:>8} {:>9} {:>9}",
        "shape (World/Omni P5/DiT)", "dt", "unfused_us", "fused_us", "speedup", "dispatches", "max_err"
    );
    let qkr_cases: &[(&str, usize, usize, usize, usize, usize, usize)] = &[
        // 64x64 P5 (8x8)
        ("64x64 Nano P5 [1,4,8x8,48]", 1, 4, 8, 8, 48, 128),
        ("64x64 Small P5 [1,4,8x8,64]", 1, 4, 8, 8, 64, 128),
        ("64x64 Small B=4 [4,4,8x8,64]", 4, 4, 8, 8, 64, 96),
        // 192x192 P5 (24x24)
        ("192x192 Nano P5 [1,4,24x24,48]", 1, 4, 24, 24, 48, 96),
        ("192x192 Small P5 [1,4,24x24,64]", 1, 4, 24, 24, 64, 96),
        ("192x192 DiT-S [1,6,24x24,64]", 1, 6, 24, 24, 64, 96),
        // 320x96 P5 (12x40)
        ("320x96 Nano P5 [1,4,12x40,48]", 1, 4, 12, 40, 48, 96),
        ("320x96 Small P5 [1,4,12x40,64]", 1, 4, 12, 40, 64, 96),
        // 640x192 P5 (24x80)
        ("640x192 Nano P5 [1,4,24x80,48]", 1, 4, 24, 80, 48, 64),
        ("640x192 Small P5 [1,4,24x80,64]", 1, 4, 24, 80, 64, 64),
        ("640x192 Wide [1,8,24x80,128]", 1, 8, 24, 80, 128, 48),
    ];

    for &(label, b, heads, gh, gw, hd, repeats) in qkr_cases {
        let seq = gh * gw;
        let x0 = Tensor::randn([b, heads, seq, hd], 0.0, 1.0, &mut rng).to_device(dev).unwrap();
        let w0 = Tensor::randn([hd], 1.0, 0.1, &mut rng).to_device(dev).unwrap();
        let mut rope_f32 = RoPE2d::new(hd, gh, gw).unwrap();
        rope_f32.to_device(dev).unwrap();

        for &dt in dtypes {
            let x = if dt == DType::F32 { x0.clone() } else { x0.to_dtype(dt).unwrap() };
            let w = if dt == DType::F32 { w0.clone() } else { w0.to_dtype(dt).unwrap() };
            let norm = RmsNorm::from_tensors(hd, Some(w.clone()), 1e-6).unwrap();

            let (y_u, du) = trace_count(&ctx, || {
                with_no_grad(|| rope_f32.apply(&norm.forward(&x).unwrap(), gh, gw).unwrap())
            });
            let (y_f, df) = trace_count(&ctx, || {
                with_no_grad(|| {
                    qk_rmsnorm_rope2d(
                        &x,
                        Some(&w),
                        &rope_f32.cos_h,
                        &rope_f32.sin_h,
                        &rope_f32.cos_w,
                        &rope_f32.sin_w,
                        gh,
                        gw,
                        1e-6,
                    )
                    .unwrap()
                })
            });
            let err = max_abs_err(&y_u, &y_f);
            let (u_us, f_us) = time_ab_us(
                &ctx,
                repeats,
                || {
                    with_no_grad(|| {
                        drop(rope_f32.apply(&norm.forward(&x).unwrap(), gh, gw).unwrap());
                    })
                },
                || {
                    with_no_grad(|| {
                        drop(
                            qk_rmsnorm_rope2d(
                                &x,
                                Some(&w),
                                &rope_f32.cos_h,
                                &rope_f32.sin_h,
                                &rope_f32.cos_w,
                                &rope_f32.sin_w,
                                gh,
                                gw,
                                1e-6,
                            )
                            .unwrap(),
                        );
                    })
                },
            );
            let dstr = format!("{du}->{df}");
            println!(
                "{label:<44} {:<4} {:>10.1} {:>10.1} {:>7.2}x {:>9} {:>9.2e}",
                if dt == DType::F16 { "F16" } else { "F32" },
                u_us,
                f_us,
                u_us / f_us,
                dstr,
                err
            );
        }
    }
}
