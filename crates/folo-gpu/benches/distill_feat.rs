//! Paired A/B timing + peak VRAM benchmark for fused GPU `cwd_loss` and `vfm_cosine_loss`
//! against the previous multi-op composite autograd implementations on realistic `folo2-l` / `folo2-x`
//! multi-scale training shapes (`B=32/64`, `640p` & `800p`, `F16` AMP and `F32`).

mod common;

use std::time::Instant;

use folo_core::rng::Rng;
use folo_core::{DType, Tensor, with_no_grad};
use folo_gpu::GpuContext;
use folo_gpu::distill::{cwd_loss, vfm_cosine_loss};

fn unfused_cwd(s: &[Tensor; 3], t: &[Tensor; 3], temp: f32, gain: f32) -> Tensor {
    let b = s[0].dims()[0];
    let t2 = temp * temp;
    let mut sum: Option<Tensor> = None;
    for l in 0..3 {
        let [bl, c, h, w] = *s[l].dims() else { panic!("rank 4") };
        let sf = s[l].to_dtype(DType::F32).unwrap().contiguous().unwrap().reshape([bl, c, h * w]).unwrap();
        let sf = if temp == 1.0 { sf } else { sf.div_scalar(temp).unwrap() };
        let log_ps = sf.log_softmax(2).unwrap();
        let (pt, log_pt) = with_no_grad(|| {
            let tf = t[l]
                .to_dtype(DType::F32)
                .unwrap()
                .detach()
                .contiguous()
                .unwrap()
                .reshape([bl, c, h * w])
                .unwrap();
            let tf = if temp == 1.0 { tf } else { tf.div_scalar(temp).unwrap() };
            let lpt = tf.log_softmax(2).unwrap();
            (lpt.exp().unwrap(), lpt)
        });
        let kl = pt
            .mul(&log_pt.sub(&log_ps).unwrap())
            .unwrap()
            .sum(2, false)
            .unwrap()
            .sum_all()
            .unwrap()
            .mul_scalar(t2 / (bl * c) as f32)
            .unwrap();
        sum = Some(match sum {
            Some(prev) => prev.add(&kl).unwrap(),
            None => kl,
        });
    }
    sum.unwrap().mul_scalar(gain * b as f32 / 3.0).unwrap()
}

fn unfused_vfm(pred: &Tensor, target: &Tensor, mask: &Tensor, gain: f32) -> Tensor {
    let dev = pred.device();
    let b = pred.dims()[0];
    let (target_norm, mask_pos, mask_clean, zero) = with_no_grad(|| {
        let zero = Tensor::zeros_with([], DType::F32, dev).unwrap();
        let m = mask.to_dtype(DType::F32).unwrap().detach().contiguous().unwrap();
        let mp = m.gt_scalar(0.0).unwrap();
        let mc = mp.where_cond(&m, &zero).unwrap();
        let t = target.to_dtype(DType::F32).unwrap().detach().contiguous().unwrap();
        let tc = mp.where_cond(&t, &zero).unwrap();
        let ti = tc.square().unwrap().sum(1, true).unwrap().add_scalar(1e-12).unwrap().rsqrt().unwrap();
        (tc.mul(&ti).unwrap(), mp, mc, zero)
    });
    let pc = pred.to_dtype(DType::F32).unwrap().contiguous().unwrap();
    let p_clean = mask_pos.where_cond(&pc, &zero).unwrap();
    let pi = p_clean.square().unwrap().sum(1, true).unwrap().add_scalar(1e-12).unwrap().rsqrt().unwrap();
    let cos = p_clean.mul(&pi).unwrap().mul(&target_norm).unwrap().sum(1, true).unwrap();
    let cell = cos.rsub_scalar(1.0).unwrap().mul(&mask_clean).unwrap();
    let denom = with_no_grad(|| mask_clean.sum_all().unwrap().maximum_scalar(1.0).unwrap());
    cell.sum_all().unwrap().div(&denom).unwrap().mul_scalar(gain * b as f32).unwrap()
}

fn measure_vram_mb(ctx: &GpuContext, f: impl FnOnce() -> Tensor, seed: &Tensor) -> (f64, f64) {
    ctx.sync().unwrap();
    let base = ctx.vram_stats().live_bytes;
    ctx.reset_peak_memory();
    let loss = f();
    ctx.sync().unwrap();
    let tape_bytes = ctx.vram_stats().live_bytes.saturating_sub(base);
    let grads = loss.backward_with(seed).unwrap();
    ctx.sync().unwrap();
    let peak_bytes = ctx.peak_memory().peak_live_bytes.saturating_sub(base);
    drop(grads);
    drop(loss);
    ctx.sync().unwrap();
    (tape_bytes as f64 / (1024.0 * 1024.0), peak_bytes as f64 / (1024.0 * 1024.0))
}

fn time_ab_ms(
    ctx: &GpuContext,
    repeats: usize,
    mut unfused: impl FnMut(),
    mut fused: impl FnMut(),
) -> (f64, f64) {
    const PAIRS: usize = 5;
    let mut s_u = Vec::with_capacity(PAIRS);
    let mut s_f = Vec::with_capacity(PAIRS);
    for i in 0..PAIRS {
        for j in 0..2 {
            let run_fused = (i + j) % 2 == 1;
            for _ in 0..2 {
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
    let Some((dev, ctx)) = common::init_dev("distill_feat") else { return };
    if ctx.caps().max_storage_buffers < 6 {
        eprintln!("distill_feat: skipping (max_storage_buffers {} < 6)", ctx.caps().max_storage_buffers);
        return;
    }
    let has_f16 = folo_core::backend::computes_f16(dev);
    let dtypes: &[DType] = if has_f16 { &[DType::F16, DType::F32] } else { &[DType::F32] };
    let mut rng = Rng::seed(2026);
    let seed = Tensor::full_with([], 1.0, DType::F32, dev).unwrap();

    println!("\n=== 1. CWD Loss [P3, P4, P5] Forward + Backward (Unfused Composite vs Fused GPU) ===");
    println!(
        "{:<34} {:<4} {:>9} {:>9} {:>8} {:>10} {:>10} {:>10} {:>10} {:>9}",
        "config",
        "dt",
        "unf_ms",
        "fus_ms",
        "speedup",
        "unf_tapeMB",
        "fus_tapeMB",
        "unf_pkMB",
        "fus_pkMB",
        "saved_MB"
    );
    let cwd_cases: &[(&str, [[usize; 4]; 3], usize)] = &[
        ("folo2-s 640p B=64 [128,256,512]", [[64, 128, 80, 80], [64, 256, 40, 40], [64, 512, 20, 20]], 5),
        ("folo2-l 640p B=64 [256,512,512]", [[64, 256, 80, 80], [64, 512, 40, 40], [64, 512, 20, 20]], 4),
        ("folo2-l 800p B=64 [256,512,512]", [[64, 256, 100, 100], [64, 512, 50, 50], [64, 512, 25, 25]], 3),
        ("folo2-x 640p B=32 [320,640,640]", [[32, 320, 80, 80], [32, 640, 40, 40], [32, 640, 20, 20]], 4),
        ("folo2-x 800p B=32 [320,640,640]", [[32, 320, 100, 100], [32, 640, 50, 50], [32, 640, 25, 25]], 3),
    ];

    for &(label, dims, repeats) in cwd_cases {
        for &dt in dtypes {
            let mk = |d: [usize; 4], rng: &mut Rng| {
                let t = Tensor::randn(d, 0.0, 1.0, rng).to_device(dev).unwrap();
                if dt == DType::F16 { t.to_dtype(DType::F16).unwrap() } else { t }
            };
            let s = [
                mk(dims[0], &mut rng).detach().requires_grad_(),
                mk(dims[1], &mut rng).detach().requires_grad_(),
                mk(dims[2], &mut rng).detach().requires_grad_(),
            ];
            let t = [mk(dims[0], &mut rng), mk(dims[1], &mut rng), mk(dims[2], &mut rng)];

            // Warmup & parity check
            let l_u = unfused_cwd(&s, &t, 4.0, 1.0);
            let _ = l_u.backward_with(&seed).unwrap();
            let l_f = cwd_loss(&s, &t, 4.0, 1.0).unwrap();
            let _ = l_f.backward_with(&seed).unwrap();
            assert!((l_u.item::<f32>().unwrap() - l_f.item::<f32>().unwrap()).abs() < 1e-1);
            drop((l_u, l_f));
            ctx.release_memory().unwrap();

            let (u_tape, u_pk) = measure_vram_mb(&ctx, || unfused_cwd(&s, &t, 4.0, 1.0), &seed);
            let (f_tape, f_pk) = measure_vram_mb(&ctx, || cwd_loss(&s, &t, 4.0, 1.0).unwrap(), &seed);
            let (u_ms, f_ms) = time_ab_ms(
                &ctx,
                repeats,
                || {
                    let l = unfused_cwd(&s, &t, 4.0, 1.0);
                    let _ = l.backward_with(&seed).unwrap();
                },
                || {
                    let l = cwd_loss(&s, &t, 4.0, 1.0).unwrap();
                    let _ = l.backward_with(&seed).unwrap();
                },
            );
            println!(
                "{label:<34} {:<4} {:>9.2} {:>9.2} {:>7.2}x {:>10.1} {:>10.2} {:>10.1} {:>10.1} {:>9.1}",
                if dt == DType::F16 { "F16" } else { "F32" },
                u_ms,
                f_ms,
                u_ms / f_ms,
                u_tape,
                f_tape,
                u_pk,
                f_pk,
                u_pk - f_pk
            );
            drop((s, t));
            ctx.release_memory().unwrap();
        }
    }

    println!("\n=== 2. Masked VFM Cosine Loss Forward + Backward (Unfused Composite vs Fused GPU) ===");
    println!(
        "{:<34} {:<4} {:>9} {:>9} {:>8} {:>10} {:>10} {:>10} {:>10} {:>9}",
        "config",
        "dt",
        "unf_ms",
        "fus_ms",
        "speedup",
        "unf_tapeMB",
        "fus_tapeMB",
        "unf_pkMB",
        "fus_pkMB",
        "saved_MB"
    );
    let vfm_cases: &[(&str, [usize; 4], usize)] = &[
        ("VFM P5 640p B=64 C=384 20x20", [64, 384, 20, 20], 8),
        ("VFM P4 640p B=64 C=384 40x40", [64, 384, 40, 40], 5),
        ("VFM P4 800p B=64 C=384 50x50", [64, 384, 50, 50], 4),
        ("VFM P4 640p B=64 C=768 40x40", [64, 768, 40, 40], 3),
        ("VFM P4 800p B=32 C=1024 50x50", [32, 1024, 50, 50], 3),
    ];

    for &(label, [b, c, h, w], repeats) in vfm_cases {
        for &dt in dtypes {
            let mk = |d: [usize; 4], rng: &mut Rng| {
                let t = Tensor::randn(d, 0.0, 1.0, rng).to_device(dev).unwrap();
                if dt == DType::F16 { t.to_dtype(DType::F16).unwrap() } else { t }
            };
            let p = mk([b, c, h, w], &mut rng).detach().requires_grad_();
            let t = mk([b, c, h, w], &mut rng);
            let mv: Vec<f32> = (0..b * h * w).map(|i| if i % 8 == 0 { 0.0 } else { 1.0 }).collect();
            let m0 = Tensor::from_vec(mv, [b, 1, h, w]).unwrap().to_device(dev).unwrap();
            let m = if dt == DType::F16 { m0.to_dtype(DType::F16).unwrap() } else { m0 };

            let l_u = unfused_vfm(&p, &t, &m, 1.0);
            let _ = l_u.backward_with(&seed).unwrap();
            let l_f = vfm_cosine_loss(&p, &t, &m, 1.0).unwrap();
            let _ = l_f.backward_with(&seed).unwrap();
            assert!((l_u.item::<f32>().unwrap() - l_f.item::<f32>().unwrap()).abs() < 1e-1);
            drop((l_u, l_f));
            ctx.release_memory().unwrap();

            let (u_tape, u_pk) = measure_vram_mb(&ctx, || unfused_vfm(&p, &t, &m, 1.0), &seed);
            let (f_tape, f_pk) = measure_vram_mb(&ctx, || vfm_cosine_loss(&p, &t, &m, 1.0).unwrap(), &seed);
            let (u_ms, f_ms) = time_ab_ms(
                &ctx,
                repeats,
                || {
                    let l = unfused_vfm(&p, &t, &m, 1.0);
                    let _ = l.backward_with(&seed).unwrap();
                },
                || {
                    let l = vfm_cosine_loss(&p, &t, &m, 1.0).unwrap();
                    let _ = l.backward_with(&seed).unwrap();
                },
            );
            println!(
                "{label:<34} {:<4} {:>9.2} {:>9.2} {:>7.2}x {:>10.1} {:>10.2} {:>10.1} {:>10.1} {:>9.1}",
                if dt == DType::F16 { "F16" } else { "F32" },
                u_ms,
                f_ms,
                u_ms / f_ms,
                u_tape,
                f_tape,
                u_pk,
                f_pk,
                u_pk - f_pk
            );
            drop((p, t, m));
            ctx.release_memory().unwrap();
        }
    }

    // 3. Dual-scale VFM P4+P5 800p B=64 C=384 combined.
    for &dt in dtypes {
        let mk = |d: [usize; 4], rng: &mut Rng| {
            let t = Tensor::randn(d, 0.0, 1.0, rng).to_device(dev).unwrap();
            if dt == DType::F16 { t.to_dtype(DType::F16).unwrap() } else { t }
        };
        let p4 = mk([64, 384, 50, 50], &mut rng).detach().requires_grad_();
        let t4 = mk([64, 384, 50, 50], &mut rng);
        let m4 = Tensor::full_with([64, 1, 50, 50], 1.0, dt, dev).unwrap();
        let p5 = mk([64, 384, 25, 25], &mut rng).detach().requires_grad_();
        let t5 = mk([64, 384, 25, 25], &mut rng);
        let m5 = Tensor::full_with([64, 1, 25, 25], 1.0, dt, dev).unwrap();
        let (u_tape, u_pk) = measure_vram_mb(
            &ctx,
            || unfused_vfm(&p4, &t4, &m4, 0.5).add(&unfused_vfm(&p5, &t5, &m5, 1.0)).unwrap(),
            &seed,
        );
        let (f_tape, f_pk) = measure_vram_mb(
            &ctx,
            || {
                vfm_cosine_loss(&p4, &t4, &m4, 0.5)
                    .unwrap()
                    .add(&vfm_cosine_loss(&p5, &t5, &m5, 1.0).unwrap())
                    .unwrap()
            },
            &seed,
        );
        let (u_ms, f_ms) = time_ab_ms(
            &ctx,
            3,
            || {
                let l = unfused_vfm(&p4, &t4, &m4, 0.5).add(&unfused_vfm(&p5, &t5, &m5, 1.0)).unwrap();
                let _ = l.backward_with(&seed).unwrap();
            },
            || {
                let l = vfm_cosine_loss(&p4, &t4, &m4, 0.5)
                    .unwrap()
                    .add(&vfm_cosine_loss(&p5, &t5, &m5, 1.0).unwrap())
                    .unwrap();
                let _ = l.backward_with(&seed).unwrap();
            },
        );
        println!(
            "{:<34} {:<4} {:>9.2} {:>9.2} {:>7.2}x {:>10.1} {:>10.2} {:>10.1} {:>10.1} {:>9.1}",
            "Dual VFM P4+P5 800p B=64 C=384",
            if dt == DType::F16 { "F16" } else { "F32" },
            u_ms,
            f_ms,
            u_ms / f_ms,
            u_tape,
            f_tape,
            u_pk,
            f_pk,
            u_pk - f_pk
        );
        drop((p4, t4, m4, p5, t5, m5));
        ctx.release_memory().unwrap();
    }
}
