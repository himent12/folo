//! Train-mode `BatchNorm2d` + fused activation parity tests across all dispatch tiers, zero-copy channel-slice
//! views, subgroup vs portable fallbacks, `F32`/`F16`, and central finite-difference gradient checks.

use folo_core::backend::{Backend, UnaryOp, View};
use folo_core::{DType, Layout, Shape, Tensor, no_grad};

use super::fixtures::{FreshCtx, assert_close_t, dev, f16_round, force_no_subgroups, randn};

struct BnRefOut {
    y: Vec<f32>,
    mean: Vec<f32>,
    inv: Vec<f32>,
    dx: Vec<f32>,
    dw: Vec<f32>,
    db: Vec<f32>,
}

fn act_val_grad(z: f64, act: Option<UnaryOp>) -> (f64, f64) {
    match act {
        Some(UnaryOp::Silu) => {
            let s = 1.0 / (1.0 + (-z).exp());
            (z * s, s * (1.0 + z * (1.0 - s)))
        }
        Some(UnaryOp::Relu) => (z.max(0.0), if z > 0.0 { 1.0 } else { 0.0 }),
        _ => (z, 1.0),
    }
}

/// CPU f64 reference for train-mode BatchNorm2d + optional activation (forward and backward).
fn bn_cpu_ref(
    x: &[f32],
    g: &[f32],
    w: &[f32],
    b: &[f32],
    [n, c, hw]: [usize; 3],
    eps: f64,
    act: Option<UnaryOp>,
) -> BnRefOut {
    let (m_f, total) = ((n * hw) as f64, n * c * hw);
    let (mut mean_out, mut inv_out, mut dw_out, mut db_out) =
        (vec![0.0f32; c], vec![0.0f32; c], vec![0.0f32; c], vec![0.0f32; c]);
    let (mut y_out, mut dx_out) = (vec![0.0f32; total], vec![0.0f32; total]);
    for ch in 0..c {
        let mut sum = 0.0f64;
        for bi in 0..n {
            for &v in &x[(bi * c + ch) * hw..][..hw] {
                sum += v as f64;
            }
        }
        let mean = sum / m_f;
        let mut sq = 0.0f64;
        for bi in 0..n {
            for &v in &x[(bi * c + ch) * hw..][..hw] {
                sq += (v as f64 - mean).powi(2);
            }
        }
        let inv = 1.0 / (sq / m_f + eps).sqrt();
        mean_out[ch] = mean as f32;
        inv_out[ch] = inv as f32;
        let (wc, bc) = (w[ch] as f64, b[ch] as f64);
        let (mut db, mut dw) = (0.0f64, 0.0f64);
        for bi in 0..n {
            let off = (bi * c + ch) * hw;
            for i in 0..hw {
                let xh = (x[off + i] as f64 - mean) * inv;
                let (y, da) = act_val_grad(xh * wc + bc, act);
                y_out[off + i] = y as f32;
                let dz = g[off + i] as f64 * da;
                db += dz;
                dw += dz * xh;
            }
        }
        db_out[ch] = db as f32;
        dw_out[ch] = dw as f32;
        let (db_n, dw_n, sc) = (db / m_f, dw / m_f, wc * inv);
        for bi in 0..n {
            let off = (bi * c + ch) * hw;
            for i in 0..hw {
                let xh = (x[off + i] as f64 - mean) * inv;
                let (_, da) = act_val_grad(xh * wc + bc, act);
                dx_out[off + i] = (sc * (g[off + i] as f64 * da - db_n - xh * dw_n)) as f32;
            }
        }
    }
    BnRefOut { y: y_out, mean: mean_out, inv: inv_out, dx: dx_out, dw: dw_out, db: db_out }
}

#[allow(clippy::too_many_arguments)]
fn check_bn_outputs(
    shape: [usize; 4],
    dt: DType,
    mean: &Tensor,
    inv: &Tensor,
    y: &Tensor,
    dx: &Tensor,
    dw: &Tensor,
    db: &Tensor,
    r: &BnRefOut,
    (m_tol, y_tol, dx_tol, stat_tol): (f32, f32, f32, f32),
    tag: &str,
) {
    let c = shape[1];
    assert_close_t(mean, &Tensor::from_slice(&r.mean, [c]).unwrap(), m_tol, m_tol, &format!("{tag} m"));
    assert_close_t(inv, &Tensor::from_slice(&r.inv, [c]).unwrap(), m_tol, m_tol, &format!("{tag} inv"));
    assert_eq!(y.dtype(), dt, "{tag} y dtype");
    assert_close_t(
        &y.to_dtype(DType::F32).unwrap(),
        &Tensor::from_slice(&r.y, shape).unwrap(),
        y_tol,
        y_tol,
        &format!("{tag} y"),
    );
    assert_eq!(dx.dtype(), dt, "{tag} dx dtype");
    assert_close_t(
        &dx.to_dtype(DType::F32).unwrap(),
        &Tensor::from_slice(&r.dx, shape).unwrap(),
        dx_tol,
        dx_tol,
        &format!("{tag} dx"),
    );
    assert_close_t(dw, &Tensor::from_slice(&r.dw, [c]).unwrap(), stat_tol, stat_tol, &format!("{tag} dw"));
    assert_close_t(db, &Tensor::from_slice(&r.db, [c]).unwrap(), stat_tol, stat_tol, &format!("{tag} db"));
}

fn check_fd(vals: &mut [f32], analytic: &[f32], fd_h: f32, eval: impl Fn(&[f32]) -> f32, label: &str) {
    for i in 0..vals.len() {
        let orig = vals[i];
        vals[i] = orig + fd_h;
        let lp = eval(vals);
        vals[i] = orig - fd_h;
        let lm = eval(vals);
        vals[i] = orig;
        let fd = (lp - lm) / (2.0 * fd_h);
        assert!(
            (analytic[i] - fd).abs() < 3e-3 * fd.abs().max(1.0),
            "finite-diff {label}[{i}]: got {} vs fd {fd}",
            analytic[i]
        );
    }
}

#[test]
fn batch_norm_tiers_strided_and_finite_diff() {
    let dev = dev!();
    let has_f16 = folo_core::backend::computes_f16(dev);
    let _ng = no_grad();
    let eps = 1e-3f64;

    // 1. Dense + channel-slice (`narrow(1, ...)`) parity across every dispatch tier.
    let cases = [
        ([3, 17, 7, 11], 5, Some(UnaryOp::Silu), false, "odd small WG256 REGS4"),
        ([16, 64, 20, 20], 16, Some(UnaryOp::Silu), true, "WG512 REGS4 bwd"),
        ([8, 288, 24, 24], 32, Some(UnaryOp::Relu), false, "C>256 WG256 REGS8"),
        ([16, 32, 40, 40], 16, Some(UnaryOp::Silu), true, "streaming med C=32"),
        ([16, 64, 80, 80], 0, Some(UnaryOp::Silu), false, "streaming large C=64"),
        ([16, 16, 40, 40], 8, Some(UnaryOp::Silu), true, "3-dispatch GRID3D vec4"),
        ([4, 16, 25, 29], 4, None, true, "3-dispatch GRID3D odd tail"),
    ];
    for (idx, &(shape, pad_c, act, test_portable, label)) in cases.iter().enumerate() {
        let [n, c, h, w_dim] = shape;
        let hw = h * w_dim;
        let x_parent = randn(&[n, c + pad_c * 2, h, w_dim], 900 + idx as u64 * 4);
        let g_parent = randn(&[n, c + pad_c * 2, h, w_dim], 901 + idx as u64 * 4);
        let w_cpu = randn(&[c], 902 + idx as u64 * 4).add_scalar(1.0).unwrap();
        let b_cpu = randn(&[c], 903 + idx as u64 * 4);
        let slice_cpu = |t: &Tensor| {
            if pad_c > 0 { t.narrow(1, pad_c, c).unwrap().contiguous().unwrap() } else { t.clone() }
        };
        let (x_slice_cpu, g_slice_cpu) = (slice_cpu(&x_parent), slice_cpu(&g_parent));
        let (wv, bv) = (w_cpu.to_vec::<f32>().unwrap(), b_cpu.to_vec::<f32>().unwrap());
        let ref32 = bn_cpu_ref(
            &x_slice_cpu.to_vec::<f32>().unwrap(),
            &g_slice_cpu.to_vec::<f32>().unwrap(),
            &wv,
            &bv,
            [n, c, hw],
            eps,
            act,
        );
        let (w_g, b_g) = (w_cpu.to_device(dev).unwrap(), b_cpu.to_device(dev).unwrap());
        let (x_p_g, g_p_g) = (x_parent.to_device(dev).unwrap(), g_parent.to_device(dev).unwrap());
        let slice_g = |t: &Tensor| if pad_c > 0 { t.narrow(1, pad_c, c).unwrap() } else { t.clone() };
        let (x_g, g_g) = (slice_g(&x_p_g), slice_g(&g_p_g));

        let modes: &[bool] = if test_portable { &[false, true] } else { &[false] };
        let stat_tol = if n * hw > 50_000 { 5e-3 } else { 2e-3 };
        for &portable in modes {
            let _fg = force_no_subgroups(portable);
            let out = x_g.batch_norm_act_train(&w_g, &b_g, eps, act, None).unwrap().unwrap();
            let (dx, dw, db) = x_g
                .batch_norm_act_train_backward(&g_g, &w_g, &b_g, &out.mean, &out.invstd, act)
                .unwrap()
                .unwrap();
            let tag = format!("bn {label} strided={} portable={portable}", pad_c > 0);
            check_bn_outputs(
                shape,
                DType::F32,
                &out.mean,
                &out.invstd,
                &out.y,
                &dx,
                &dw,
                &db,
                &ref32,
                (2e-4, 3e-4, 5e-4, stat_tol),
                &tag,
            );

            if has_f16 && !portable && label != "C>256 WG256 REGS8" {
                let ref16 = bn_cpu_ref(
                    &f16_round(&x_slice_cpu).to_vec::<f32>().unwrap(),
                    &f16_round(&g_slice_cpu).to_vec::<f32>().unwrap(),
                    &wv,
                    &bv,
                    [n, c, hw],
                    eps,
                    act,
                );
                let (x16_v, g16_v) = (
                    slice_g(&x_p_g.to_dtype(DType::F16).unwrap()),
                    slice_g(&g_p_g.to_dtype(DType::F16).unwrap()),
                );
                let o16 = x16_v.batch_norm_act_train(&w_g, &b_g, eps, act, None).unwrap().unwrap();
                let (dx16, dw16, db16) = x16_v
                    .batch_norm_act_train_backward(&g16_v, &w_g, &b_g, &o16.mean, &o16.invstd, act)
                    .unwrap()
                    .unwrap();
                check_bn_outputs(
                    shape,
                    DType::F16,
                    &o16.mean,
                    &o16.invstd,
                    &o16.y,
                    &dx16,
                    &dw16,
                    &db16,
                    &ref16,
                    (5e-4, 4e-3, 5e-3, stat_tol),
                    &format!("{tag} f16"),
                );
            }
        }
    }

    // 2. Trace check on a fresh context: channel-slice views across all 3 tiers run zero-copy.
    let f = FreshCtx::new(dev);
    let fused_bwd = if f.ctx.caps().max_storage_buffers >= 9 {
        vec!["bn_fused_bwd"]
    } else {
        vec!["bn_bwd_reduce", "bn_bwd_finalize", "bn_bwd_dx"]
    };
    for ([n, c_parent, c_off, c, h, w_dim], exp_fwd, exp_bwd) in [
        ([8usize, 64, 16, 32, 8, 8], vec!["bn_fused_fwd"], fused_bwd.clone()),
        ([16, 64, 16, 32, 40, 40], vec!["bn_fused_fwd"], fused_bwd),
        (
            [16, 32, 8, 16, 40, 40],
            vec!["bn_stats", "bn_finalize", "bn_apply"],
            vec!["bn_bwd_reduce", "bn_bwd_finalize", "bn_bwd_dx"],
        ),
    ] {
        let hw = h * w_dim;
        let parent = f.backend.full(dev, DType::F32, n * c_parent * hw, 1.0).unwrap();
        let l_slice =
            Layout::new(Shape::new(&[n, c, h, w_dim]), vec![c_parent * hw, hw, w_dim, 1].into(), c_off * hw);
        let (_, lc, w) = f.full(&[c], DType::F32, 1.0);
        let b = f.backend.full(dev, DType::F32, c, 0.0).unwrap();
        let ((_, mean, inv), fwd_ops) = f.ops(|| {
            f.backend
                .batch_norm_act(
                    View::new(&parent, &l_slice),
                    View::new(&w, &lc),
                    View::new(&b, &lc),
                    1e-3,
                    Some(UnaryOp::Silu),
                    None,
                )
                .unwrap()
        });
        assert_eq!(fwd_ops, exp_fwd, "strided bn_fwd must avoid copy pre-pass");
        let (_, bwd_ops) = f.ops(|| {
            f.backend
                .batch_norm_act_backward(
                    View::new(&parent, &l_slice),
                    View::new(&parent, &l_slice),
                    View::new(&w, &lc),
                    View::new(&b, &lc),
                    View::new(&mean, &lc),
                    View::new(&inv, &lc),
                    Some(UnaryOp::Silu),
                )
                .unwrap()
        });
        assert_eq!(bwd_ops, exp_bwd, "strided bn_bwd must avoid copy pre-pass");
    }
    f.assert_registered();

    // 3. Central finite-difference gradient check on GPU (SiLU, ReLU, Identity; channel-sliced views).
    let fd_h = 1e-3f32;
    let eval_loss = |x_v: &[f32], w_v: &[f32], b_v: &[f32], g_v: &[f32], shape: [usize; 4], act| -> f32 {
        let xt = Tensor::from_slice(x_v, shape).unwrap().to_device(dev).unwrap();
        let wt = Tensor::from_slice(w_v, [shape[1]]).unwrap().to_device(dev).unwrap();
        let bt = Tensor::from_slice(b_v, [shape[1]]).unwrap().to_device(dev).unwrap();
        let y =
            xt.batch_norm_act_train(&wt, &bt, eps, act, None).unwrap().unwrap().y.to_vec::<f32>().unwrap();
        y.iter().zip(g_v).map(|(&yi, &gi)| yi * gi).sum()
    };
    for (act_idx, act) in [None, Some(UnaryOp::Silu), Some(UnaryOp::Relu)].into_iter().enumerate() {
        let shape = [2usize, 3, 2, 3];
        let [n, c, h, w_dim] = shape;
        let x_vec: Vec<f32> = randn(&shape, 950 + act_idx as u64)
            .to_vec::<f32>()
            .unwrap()
            .into_iter()
            .map(|v| if v.abs() < 0.25 { v.signum() * 0.5 + 0.3 } else { v })
            .collect();
        let g_vec = randn(&shape, 960 + act_idx as u64).to_vec::<f32>().unwrap();
        let w_vec = randn(&[c], 970 + act_idx as u64).add_scalar(1.2).unwrap().to_vec::<f32>().unwrap();
        let b_vec = randn(&[c], 980 + act_idx as u64).add_scalar(0.4).unwrap().to_vec::<f32>().unwrap();

        let pad_slice = |src: &[f32], fill: f32| {
            let mut pad = vec![fill; n * (c + 2) * h * w_dim];
            for bi in 0..n {
                for ch in 0..c {
                    let dst = (bi * (c + 2) + ch + 1) * h * w_dim;
                    pad[dst..dst + h * w_dim].copy_from_slice(&src[(bi * c + ch) * h * w_dim..][..h * w_dim]);
                }
            }
            Tensor::from_vec(pad, [n, c + 2, h, w_dim])
                .unwrap()
                .to_device(dev)
                .unwrap()
                .narrow(1, 1, c)
                .unwrap()
        };
        let (x_g, g_g) = (pad_slice(&x_vec, 99.0), pad_slice(&g_vec, -77.0));
        let (w_g, b_g) = (
            Tensor::from_slice(&w_vec, [c]).unwrap().to_device(dev).unwrap(),
            Tensor::from_slice(&b_vec, [c]).unwrap().to_device(dev).unwrap(),
        );
        let out = x_g.batch_norm_act_train(&w_g, &b_g, eps, act, None).unwrap().unwrap();
        let (dx_t, dw_t, db_t) = x_g
            .batch_norm_act_train_backward(&g_g, &w_g, &b_g, &out.mean, &out.invstd, act)
            .unwrap()
            .unwrap();
        let (dx, dw, db) =
            (dx_t.to_vec::<f32>().unwrap(), dw_t.to_vec::<f32>().unwrap(), db_t.to_vec::<f32>().unwrap());

        check_fd(
            &mut x_vec.clone(),
            &dx,
            fd_h,
            |m| eval_loss(m, &w_vec, &b_vec, &g_vec, shape, act),
            &format!("dx {act:?}"),
        );
        check_fd(
            &mut w_vec.clone(),
            &dw,
            fd_h,
            |m| eval_loss(&x_vec, m, &b_vec, &g_vec, shape, act),
            &format!("dw {act:?}"),
        );
        check_fd(
            &mut b_vec.clone(),
            &db,
            fd_h,
            |m| eval_loss(&x_vec, &w_vec, m, &g_vec, shape, act),
            &format!("db {act:?}"),
        );
    }
    let ctx = crate::GpuContext::shared().unwrap();
    assert!(ctx.kernels_without_registry().is_empty(), "{:?}", ctx.kernels_without_registry());
}
