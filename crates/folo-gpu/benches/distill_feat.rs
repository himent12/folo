//! Paired A/B timing + peak VRAM benchmark for fused GPU `cwd_loss` and `vfm_cosine_loss`
//! against the previous multi-op composite autograd implementations on realistic `folo2-l` / `folo2-x`
//! multi-scale training shapes (`B=32/64`, `640p` & `800p`, `F16` AMP and `F32`).

mod common;

use folo_core::rng::Rng;
use folo_core::{DType, Tensor, with_no_grad};
use folo_gpu::GpuContext;
use folo_gpu::distill::{cwd_loss, vfm_cosine_loss};

fn unfused_cwd(s: &[Tensor; 3], t: &[Tensor; 3], temp: f32, gain: f32) -> Tensor {
    let (b, t2) = (s[0].dims()[0], temp * temp);
    let prep = |x: &Tensor, det: bool| {
        let [bl, c, h, w] = *x.dims() else { panic!("rank 4") };
        let f = common::to_f32(x);
        let f = if det { f.detach() } else { f }.contiguous().unwrap().reshape([bl, c, h * w]).unwrap();
        if temp == 1.0 { f } else { f.div_scalar(temp).unwrap() }
    };
    let sum = (0..3)
        .map(|l| {
            let [bl, c, ..] = *s[l].dims() else { panic!("rank 4") };
            let log_ps = prep(&s[l], false).log_softmax(2).unwrap();
            let (pt, log_pt) = with_no_grad(|| {
                let lpt = prep(&t[l], true).log_softmax(2).unwrap();
                (lpt.exp().unwrap(), lpt)
            });
            pt.mul(&log_pt.sub(&log_ps).unwrap())
                .unwrap()
                .sum(2, false)
                .unwrap()
                .sum_all()
                .unwrap()
                .mul_scalar(t2 / (bl * c) as f32)
                .unwrap()
        })
        .reduce(|a, b| a.add(&b).unwrap())
        .unwrap();
    sum.mul_scalar(gain * b as f32 / 3.0).unwrap()
}

fn unfused_vfm(pred: &Tensor, target: &Tensor, mask: &Tensor, gain: f32) -> Tensor {
    let (dev, b) = (pred.device(), pred.dims()[0]);
    let norm =
        |x: &Tensor| x.square().unwrap().sum(1, true).unwrap().add_scalar(1e-12).unwrap().rsqrt().unwrap();
    let (target_norm, mask_pos, mask_clean, zero) = with_no_grad(|| {
        let zero = Tensor::zeros_with([], DType::F32, dev).unwrap();
        let m = common::to_f32(mask).detach().contiguous().unwrap();
        let mp = m.gt_scalar(0.0).unwrap();
        let tc = mp.where_cond(&common::to_f32(target).detach().contiguous().unwrap(), &zero).unwrap();
        let mc = mp.where_cond(&m, &zero).unwrap();
        (tc.mul(&norm(&tc)).unwrap(), mp, mc, zero)
    });
    let p_clean = mask_pos.where_cond(&common::to_f32(pred).contiguous().unwrap(), &zero).unwrap();
    let cos = p_clean.mul(&norm(&p_clean)).unwrap().mul(&target_norm).unwrap().sum(1, true).unwrap();
    let cell = cos.rsub_scalar(1.0).unwrap().mul(&mask_clean).unwrap();
    let denom = with_no_grad(|| mask_clean.sum_all().unwrap().maximum_scalar(1.0).unwrap());
    cell.sum_all().unwrap().div(&denom).unwrap().mul_scalar(gain * b as f32).unwrap()
}

fn print_header() {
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
}

fn run_cmp(
    (ctx, seed, dt): (&GpuContext, &Tensor, DType),
    label: &str,
    repeats: usize,
    check_parity: bool,
    reference: impl Fn() -> Tensor,
    fused: impl Fn() -> Tensor,
) {
    if check_parity {
        let (l_u, l_f) = (reference(), fused());
        let _ = (l_u.backward_with(seed).unwrap(), l_f.backward_with(seed).unwrap());
        assert!((l_u.item::<f32>().unwrap() - l_f.item::<f32>().unwrap()).abs() < 1e-1);
        drop((l_u, l_f));
        ctx.release_memory().unwrap();
    }
    let (u_tape, u_pk, _) = common::measure_loss_vram(ctx, &reference, seed, true);
    let (f_tape, f_pk, _) = common::measure_loss_vram(ctx, &fused, seed, true);
    let (u_ms, f_ms) = common::time_pair::<5, 2>(
        ctx,
        repeats,
        1e3,
        || _ = reference().backward_with(seed).unwrap(),
        || _ = fused().backward_with(seed).unwrap(),
    );
    println!(
        "{label:<34} {:<4} {:>9.2} {:>9.2} {:>7.2}x {:>10.1} {:>10.2} {:>10.1} {:>10.1} {:>9.1}",
        common::dt_label(dt),
        u_ms,
        f_ms,
        u_ms / f_ms,
        u_tape,
        f_tape,
        u_pk,
        f_pk,
        u_pk - f_pk
    );
}

fn main() {
    let Some((dev, ctx)) = common::init_with_buffers("distill_feat", 6) else { return };
    let (dtypes, mut rng) = (common::training_dtypes(dev), Rng::seed(2026));
    let seed = Tensor::full_with([], 1.0, DType::F32, dev).unwrap();

    println!("\n=== 1. CWD Loss [P3, P4, P5] Forward + Backward (Unfused Composite vs Fused GPU) ===");
    print_header();
    let cwd_cases: &[(&str, [[usize; 4]; 3], usize)] = &[
        ("folo2-s 640p B=64 [128,256,512]", [[64, 128, 80, 80], [64, 256, 40, 40], [64, 512, 20, 20]], 5),
        ("folo2-l 640p B=64 [256,512,512]", [[64, 256, 80, 80], [64, 512, 40, 40], [64, 512, 20, 20]], 4),
        ("folo2-l 800p B=64 [256,512,512]", [[64, 256, 100, 100], [64, 512, 50, 50], [64, 512, 25, 25]], 3),
        ("folo2-x 640p B=32 [320,640,640]", [[32, 320, 80, 80], [32, 640, 40, 40], [32, 640, 20, 20]], 4),
        ("folo2-x 800p B=32 [320,640,640]", [[32, 320, 100, 100], [32, 640, 50, 50], [32, 640, 25, 25]], 3),
    ];
    for &(label, dims, repeats) in cwd_cases {
        for &dt in dtypes {
            let s = dims.map(|d| common::dev_leaf(dev, &d, 0.0, 1.0, dt, &mut rng));
            let t = dims.map(|d| common::dev_randn(dev, &d, 0.0, 1.0, dt, &mut rng));
            run_cmp(
                (&ctx, &seed, dt),
                label,
                repeats,
                true,
                || unfused_cwd(&s, &t, 4.0, 1.0),
                || cwd_loss(&s, &t, 4.0, 1.0).unwrap(),
            );
            drop((s, t));
            ctx.release_memory().unwrap();
        }
    }

    println!("\n=== 2. Masked VFM Cosine Loss Forward + Backward (Unfused Composite vs Fused GPU) ===");
    print_header();
    let vfm_cases: &[(&str, [usize; 4], usize)] = &[
        ("VFM P5 640p B=64 C=384 20x20", [64, 384, 20, 20], 8),
        ("VFM P3 640p B=16 C=384 80x80", [16, 384, 80, 80], 4),
        ("VFM P4 640p B=64 C=384 40x40", [64, 384, 40, 40], 5),
        ("VFM P4 800p B=64 C=384 50x50", [64, 384, 50, 50], 4),
        ("VFM P4 640p B=64 C=768 40x40", [64, 768, 40, 40], 3),
        ("VFM P4 800p B=32 C=1024 50x50", [32, 1024, 50, 50], 3),
    ];
    for &(label, d @ [b, _, h, w], repeats) in vfm_cases {
        for &dt in dtypes {
            let p = common::dev_leaf(dev, &d, 0.0, 1.0, dt, &mut rng);
            let t = common::dev_randn(dev, &d, 0.0, 1.0, dt, &mut rng);
            let mv: Vec<f32> = (0..b * h * w).map(|i| if i % 8 == 0 { 0.0 } else { 1.0 }).collect();
            let m0 = Tensor::from_vec(mv, [b, 1, h, w]).unwrap().to_device(dev).unwrap();
            let m = if dt == DType::F16 { m0.to_dtype(DType::F16).unwrap() } else { m0 };
            run_cmp(
                (&ctx, &seed, dt),
                label,
                repeats,
                true,
                || unfused_vfm(&p, &t, &m, 1.0),
                || vfm_cosine_loss(&p, &t, &m, 1.0).unwrap(),
            );
            drop((p, t, m));
            ctx.release_memory().unwrap();
        }
    }

    for &dt in dtypes {
        let p4 = common::dev_leaf(dev, &[64, 384, 50, 50], 0.0, 1.0, dt, &mut rng);
        let t4 = common::dev_randn(dev, &[64, 384, 50, 50], 0.0, 1.0, dt, &mut rng);
        let m4 = Tensor::full_with([64, 1, 50, 50], 1.0, dt, dev).unwrap();
        let p5 = common::dev_leaf(dev, &[64, 384, 25, 25], 0.0, 1.0, dt, &mut rng);
        let t5 = common::dev_randn(dev, &[64, 384, 25, 25], 0.0, 1.0, dt, &mut rng);
        let m5 = Tensor::full_with([64, 1, 25, 25], 1.0, dt, dev).unwrap();
        run_cmp(
            (&ctx, &seed, dt),
            "Dual VFM P4+P5 800p B=64 C=384",
            3,
            false,
            || unfused_vfm(&p4, &t4, &m4, 0.5).add(&unfused_vfm(&p5, &t5, &m5, 1.0)).unwrap(),
            || {
                vfm_cosine_loss(&p4, &t4, &m4, 0.5)
                    .unwrap()
                    .add(&vfm_cosine_loss(&p5, &t5, &m5, 1.0).unwrap())
                    .unwrap()
            },
        );
        drop((p4, t4, m4, p5, t5, m5));
        ctx.release_memory().unwrap();
    }
}
