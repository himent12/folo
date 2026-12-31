//! Real-GPU paired alternating A/B latency and dispatch-reduction benchmark for:
//! 1. `norm_res_fwd` (AdaLN): `x_out = x + gate * (delta + db)` + `LayerNorm + AdaLN` vs unfused composite
//! 2. `norm_res_fwd` (Affine, mixed F32/F16): AIFI / ViT residual + bias + LayerScale + LayerNorm
//! 3. `gated_res_add` (Token & NCHW): standalone gated residual add + bias vs unfused composite
//!
//! Run with `cargo bench -p folo-gpu --bench norm_residual`.

mod common;

use std::time::Instant;

use folo_core::rng::Rng;
use folo_core::{DType, Tensor, with_no_grad};
use folo_gpu::{
    GpuContext, try_gated_residual_add, try_gated_residual_add_nchw, try_norm_residual_adaln,
    try_norm_residual_affine,
};

fn compare_pair(
    ctx: &GpuContext,
    label: &str,
    dt_label: &str,
    repeats: usize,
    unfused: impl Fn() -> Tensor,
    fused: impl Fn() -> Tensor,
) {
    let (y_u, du) = common::trace_count(ctx, || with_no_grad(&unfused));
    let (y_f, df) = common::trace_count(ctx, || with_no_grad(&fused));
    let err = common::max_abs_err(&y_u, &y_f);

    const PAIRS: usize = 9;
    const WARMUP: usize = 6;
    let mut u_samples = Vec::with_capacity(PAIRS);
    let mut f_samples = Vec::with_capacity(PAIRS);
    let mut wins = 0usize;
    for i in 0..PAIRS {
        let mut pair = [0.0f64; 2];
        for side in [i % 2, 1 - i % 2] {
            let run = || {
                if side == 0 {
                    with_no_grad(|| drop(unfused()));
                } else {
                    with_no_grad(|| drop(fused()));
                }
            };
            for _ in 0..WARMUP {
                run();
            }
            ctx.sync().unwrap();
            let t0 = Instant::now();
            for _ in 0..repeats {
                run();
            }
            ctx.sync().unwrap();
            pair[side] = t0.elapsed().as_secs_f64() * 1e6 / repeats as f64;
        }
        if pair[1] < pair[0] {
            wins += 1;
        }
        u_samples.push(pair[0]);
        f_samples.push(pair[1]);
    }
    let (u_us, f_us) = (common::median(u_samples), common::median(f_samples));
    println!(
        "{label:<44} {:<8} {u_us:>9.2} {f_us:>9.2} {:>7.2}x {:>5}/{PAIRS:<2} {:>8} {err:>9.2e}",
        dt_label,
        u_us / f_us,
        wins,
        format!("{du}->{df}")
    );
}

fn main() {
    let Some((dev, ctx)) = common::init_with_buffers("norm_residual", 8) else { return };
    let has_f16 = folo_core::backend::computes_f16(dev);
    let dtypes: &[DType] = if has_f16 { &[DType::F32, DType::F16] } else { &[DType::F32] };
    let mut rng = Rng::seed(2026);

    println!("\n=== 1. Fused Gated-Residual + AdaLN (`norm_res_fwd`) vs Unfused DiT Composite ===");
    println!(
        "{:<44} {:<8} {:>9} {:>9} {:>8} {:>8} {:>8} {:>9}",
        "shape (DiT / Transformer)", "dt", "unfus_us", "fused_us", "speedup", "wins", "disp", "max_err"
    );
    let adaln_cases: &[(&str, usize, usize, usize, bool, bool, usize)] = &[
        ("DiT-N B=1 [1,256,256] +bias write_x", 1, 256, 256, true, true, 128),
        ("DiT-N B=1 [1,256,256] final write_x=0", 1, 256, 256, false, false, 128),
        ("DiT-N B=16 [16,256,256] +bias write_x", 16, 256, 256, true, true, 64),
        ("DiT-S B=1 [1,256,384] +bias write_x", 1, 256, 384, true, true, 128),
        ("DiT-S B=1 [1,256,384] final write_x=0", 1, 256, 384, false, false, 128),
        ("DiT-S B=16 [16,256,384] +bias write_x", 16, 256, 384, true, true, 48),
        ("DiT-M B=1 [1,256,512] +bias write_x", 1, 256, 512, true, true, 96),
        ("DiT-M B=16 [16,256,512] +bias write_x", 16, 256, 512, true, true, 32),
        ("Wide D=768 B=4 [4,256,768] +bias write_x", 4, 256, 768, true, true, 48),
    ];
    for &(label, b, s, d, has_db, write_x, repeats) in adaln_cases {
        let srcs = [
            common::dev_randn(dev, &[b, s, d], 0.0, 1.0, DType::F32, &mut rng),
            common::dev_randn(dev, &[b, s, d], 0.0, 1.0, DType::F32, &mut rng),
            common::dev_randn(dev, &[d], 0.0, 0.2, DType::F32, &mut rng),
            common::dev_randn(dev, &[b, 6 * d], 0.0, 0.25, DType::F32, &mut rng),
        ];
        for &dt in dtypes {
            let [x, delta, db, proj6] = srcs.each_ref().map(|t| t.to_dtype(dt).unwrap());
            let gate = proj6.narrow(1, 2 * d, d).unwrap().reshape([b, 1, d]).unwrap();
            let shift = proj6.narrow(1, 3 * d, d).unwrap().reshape([b, 1, d]).unwrap();
            let scale = proj6.narrow(1, 4 * d, d).unwrap().reshape([b, 1, d]).unwrap();
            let db_opt = has_db.then_some(&db);
            compare_pair(
                &ctx,
                label,
                common::dt_label(dt),
                repeats,
                || {
                    let d_eff = match db_opt {
                        Some(b) => delta.add(b).unwrap(),
                        None => delta.clone(),
                    };
                    let x1 = x.add(&gate.mul(&d_eff).unwrap()).unwrap();
                    x1.layer_norm_adaln(None, None, Some(&scale), Some(&shift), 1e-6).unwrap()
                },
                || {
                    try_norm_residual_adaln(
                        &x,
                        &delta,
                        db_opt,
                        Some(&gate),
                        Some(&scale),
                        Some(&shift),
                        1e-6,
                        write_x,
                        dt,
                    )
                    .unwrap()
                    .unwrap()
                    .1
                },
            );
        }
    }

    println!("\n=== 2. Fused Mixed-Precision Affine Residual + LayerNorm (`norm_res_fwd` AIFI / ViT) ===");
    println!(
        "{:<44} {:<8} {:>9} {:>9} {:>8} {:>8} {:>8} {:>9}",
        "shape (AIFI / ViT)", "dt", "unfus_us", "fused_us", "speedup", "wins", "disp", "max_err"
    );
    let affine_cases: &[(&str, usize, usize, usize, usize)] = &[
        ("AIFI 640p P5 [1,400,256]", 1, 400, 256, 96),
        ("ViT-T 640p [1,1600,192]", 1, 1600, 192, 64),
        ("DINOv2-S 640p [1,1600,384]", 1, 1600, 384, 48),
    ];
    for &(label, b, s, d, repeats) in affine_cases {
        let x32 = common::dev_randn(dev, &[b, s, d], 0.0, 1.0, DType::F32, &mut rng);
        let d32 = common::dev_randn(dev, &[b, s, d], 0.0, 1.0, DType::F32, &mut rng);
        let db32 = common::dev_randn(dev, &[d], 0.0, 0.2, DType::F32, &mut rng);
        let g32 = common::dev_randn(dev, &[d], 0.1, 0.1, DType::F32, &mut rng);
        let w32 = common::dev_randn(dev, &[d], 1.0, 0.1, DType::F32, &mut rng);
        let b32 = common::dev_randn(dev, &[d], 0.0, 0.1, DType::F32, &mut rng);
        let g3d = g32.reshape([1, 1, d]).unwrap();
        for &dt in dtypes {
            let (di, dbi, wi, bi) = (
                d32.to_dtype(dt).unwrap(),
                db32.to_dtype(dt).unwrap(),
                w32.to_dtype(dt).unwrap(),
                b32.to_dtype(dt).unwrap(),
            );
            let mode = if dt == DType::F16 { "F32/F16" } else { "F32" };
            compare_pair(
                &ctx,
                label,
                mode,
                repeats,
                || {
                    let df = di.add(&dbi).unwrap().to_dtype(DType::F32).unwrap();
                    let x1 = x32.add(&df.mul(&g3d).unwrap()).unwrap();
                    let y = x1.layer_norm(Some(&w32), Some(&b32), 1e-6).unwrap();
                    if dt == DType::F16 { y.to_dtype(DType::F16).unwrap() } else { y }
                },
                || {
                    try_norm_residual_affine(
                        &x32,
                        &di,
                        Some(&dbi),
                        Some(&g32),
                        Some(&wi),
                        Some(&bi),
                        1e-6,
                        true,
                        dt,
                    )
                    .unwrap()
                    .unwrap()
                    .1
                },
            );
        }
    }

    println!("\n=== 3. Fused Standalone Gated-Residual Add (`gated_res_add`, Token & NCHW) ===");
    println!(
        "{:<44} {:<8} {:>9} {:>9} {:>8} {:>8} {:>8} {:>9}",
        "shape (Token / AreaAttn NCHW)", "dt", "unfus_us", "fused_us", "speedup", "wins", "disp", "max_err"
    );
    for &(label, b, s, d, repeats) in &[
        ("Token DiT-N B=1 [1,256,256]", 1usize, 256usize, 256usize, 128usize),
        ("Token DiT-S B=16 [16,256,384]", 16, 256, 384, 64),
        ("Token ViT-S [1,1600,384] +bias", 1, 1600, 384, 64),
    ] {
        let x0 = common::dev_randn(dev, &[b, s, d], 0.0, 1.0, DType::F32, &mut rng);
        let d0 = common::dev_randn(dev, &[b, s, d], 0.0, 1.0, DType::F32, &mut rng);
        let db0 = common::dev_randn(dev, &[d], 0.0, 0.2, DType::F32, &mut rng);
        let g0 = common::dev_randn(dev, &[b, d], 0.1, 0.2, DType::F32, &mut rng);
        for &dt in dtypes {
            let [x, dl, db, g] = [&x0, &d0, &db0, &g0].map(|t| t.to_dtype(dt).unwrap());
            let g3 = g.reshape([b, 1, d]).unwrap();
            compare_pair(
                &ctx,
                label,
                common::dt_label(dt),
                repeats,
                || x.add(&dl.add(&db).unwrap().mul(&g3).unwrap()).unwrap(),
                || try_gated_residual_add(&x, &dl, Some(&db), Some(&g3), dt).unwrap().unwrap(),
            );
        }
    }
    for &(label, b, c, h, w, repeats) in &[
        ("NCHW AreaAttn P4 [1,128,40,40]", 1usize, 128usize, 40usize, 40usize, 96usize),
        ("NCHW AreaAttn P5 [1,256,20,20]", 1, 256, 20, 20, 128),
        ("NCHW AreaAttn P4 B=8 [8,128,40,40]", 8, 128, 40, 40, 32),
    ] {
        let x0 = common::dev_randn(dev, &[b, c, h, w], 0.0, 1.0, DType::F32, &mut rng);
        let d0 = common::dev_randn(dev, &[b, c, h, w], 0.0, 1.0, DType::F32, &mut rng);
        let g32 = common::dev_randn(dev, &[c], 0.1, 0.2, DType::F32, &mut rng);
        let g4 = g32.reshape([1, c, 1, 1]).unwrap();
        for &dt in dtypes {
            let (x, dl) = (x0.to_dtype(dt).unwrap(), d0.to_dtype(dt).unwrap());
            compare_pair(
                &ctx,
                label,
                common::dt_label(dt),
                repeats,
                || {
                    let y = x
                        .to_dtype(DType::F32)
                        .unwrap()
                        .add(&dl.to_dtype(DType::F32).unwrap().mul(&g4).unwrap())
                        .unwrap();
                    if dt == DType::F16 { y.to_dtype(DType::F16).unwrap() } else { y }
                },
                || try_gated_residual_add_nchw(&x, &dl, None, Some(&g32), dt).unwrap().unwrap(),
            );
        }
    }
}
