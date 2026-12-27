//! Train-mode `BatchNorm2d` + fused activation parity tests across all dispatch tiers, zero-copy channel-slice
//! views, subgroup vs portable fallbacks, `F32`/`F16`, and central finite-difference gradient checks.

use folo_core::backend::{Backend, UnaryOp, View};
use folo_core::{DType, Layout, Shape, Tensor, no_grad};

use super::fixtures::{FreshCtx, assert_registered, dev, f16_round, force_no_subgroups, randn};
use crate::tests::amp::{assert_bn_close, cpu_bn_f64, run_bn, tols};
use crate::tests::on_dev;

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
            "fd {label}[{i}]: {} vs {fd}",
            analytic[i]
        );
    }
}

#[test]
fn batch_norm_tiers_strided_and_finite_diff() {
    let (dev, _ng, eps) = (dev!(), no_grad(), 1e-3f64);
    let has_f16 = folo_core::backend::computes_f16(dev);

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
    for (idx, &(shape @ [n, c, h, w_dim], pad_c, act, test_portable, label)) in cases.iter().enumerate() {
        let s0 = 900 + idx as u64 * 4;
        let (x_p, g_p) =
            (randn(&[n, c + pad_c * 2, h, w_dim], s0), randn(&[n, c + pad_c * 2, h, w_dim], s0 + 1));
        let (w_c, b_c) = (randn(&[c], s0 + 2).add_scalar(1.0).unwrap(), randn(&[c], s0 + 3));
        let sl_c = |t: &Tensor| {
            if pad_c > 0 { t.narrow(1, pad_c, c).unwrap().contiguous().unwrap() } else { t.clone() }
        };
        let (x_sc, g_sc) = (sl_c(&x_p), sl_c(&g_p));
        let ref32 =
            cpu_bn_f64(shape, &[x_sc.clone(), g_sc.clone(), w_c.clone(), b_c.clone()], eps, act, None);
        let (w_g, b_g, x_pg, g_pg) =
            (on_dev(w_c.clone(), dev), on_dev(b_c.clone(), dev), on_dev(x_p, dev), on_dev(g_p, dev));
        let sl_g = |t: &Tensor| if pad_c > 0 { t.narrow(1, pad_c, c).unwrap() } else { t.clone() };
        let ins32 = [sl_g(&x_pg), sl_g(&g_pg), w_g.clone(), b_g.clone()];
        let stat_tol = if n * h * w_dim > 50_000 { 5e-3 } else { 2e-3 };
        let mut ts32 = tols((2e-4, 2e-4), (3e-4, 3e-4), (stat_tol, stat_tol), (0.0, 0.0));
        ts32[3] = (5e-4, 5e-4);
        for &portable in if test_portable { &[false, true][..] } else { &[false][..] } {
            let (_fg, tag) =
                (force_no_subgroups(portable), format!("bn {label} strided={} p={portable}", pad_c > 0));
            assert_bn_close(
                &run_bn(&ins32, DType::F32, eps, act, None),
                &ref32,
                DType::F32,
                DType::F32,
                &ts32,
                &tag,
            );
            if has_f16 && !portable && label != "C>256 WG256 REGS8" {
                let ref16 = cpu_bn_f64(
                    shape,
                    &[f16_round(&x_sc), f16_round(&g_sc), w_c.clone(), b_c.clone()],
                    eps,
                    act,
                    None,
                );
                let ins16 = [
                    sl_g(&x_pg.to_dtype(DType::F16).unwrap()),
                    sl_g(&g_pg.to_dtype(DType::F16).unwrap()),
                    w_g.clone(),
                    b_g.clone(),
                ];
                let mut ts16 = tols((5e-4, 5e-4), (4e-3, 4e-3), (stat_tol, stat_tol), (0.0, 0.0));
                ts16[3] = (5e-3, 5e-3);
                assert_bn_close(
                    &run_bn(&ins16, DType::F16, eps, act, None),
                    &ref16,
                    DType::F16,
                    DType::F32,
                    &ts16,
                    &format!("{tag} f16"),
                );
            }
        }
    }

    // 2. Trace check on a fresh context: channel-slice views across all 3 tiers run zero-copy.
    let f = FreshCtx::new(dev);
    let mbwd: &[&str] = &["bn_bwd_reduce", "bn_bwd_finalize", "bn_bwd_dx"];
    let fbwd: &[&str] = if f.ctx.caps().max_storage_buffers >= 9 { &["bn_fused_bwd"] } else { mbwd };
    for ([n, c_parent, c_off, c, h, w_dim], exp_fwd, exp_bwd) in [
        ([8usize, 64, 16, 32, 8, 8], &["bn_fused_fwd"][..], fbwd),
        ([16, 64, 16, 32, 40, 40], &["bn_fused_fwd"][..], fbwd),
        ([16, 32, 8, 16, 40, 40], &["bn_stats", "bn_finalize", "bn_apply"][..], mbwd),
    ] {
        let hw = h * w_dim;
        let parent = f.backend.full(dev, DType::F32, n * c_parent * hw, 1.0).unwrap();
        let l_slice =
            Layout::new(Shape::new(&[n, c, h, w_dim]), vec![c_parent * hw, hw, w_dim, 1].into(), c_off * hw);
        let ((_, lc, w), b) =
            (f.full(&[c], DType::F32, 1.0), f.backend.full(dev, DType::F32, c, 0.0).unwrap());
        let (vs, vw, vb) = (View::new(&parent, &l_slice), View::new(&w, &lc), View::new(&b, &lc));
        let (_, mean, inv) = f.assert_ops(exp_fwd, || {
            f.backend.batch_norm_act(vs, vw, vb, eps as f32, Some(UnaryOp::Silu), None).unwrap()
        });
        f.assert_ops(exp_bwd, || {
            f.backend
                .batch_norm_act_backward(
                    vs,
                    vs,
                    vw,
                    vb,
                    View::new(&mean, &lc),
                    View::new(&inv, &lc),
                    Some(UnaryOp::Silu),
                )
                .unwrap()
        });
    }
    f.assert_registered();

    // 3. Central finite-difference gradient check on GPU (SiLU, ReLU, Identity; channel-sliced views).
    let eval_loss = |x_v: &[f32], w_v: &[f32], b_v: &[f32], g_v: &[f32], shape: [usize; 4], act| -> f32 {
        let (xt, wt, bt) = (
            on_dev(Tensor::from_slice(x_v, shape).unwrap(), dev),
            on_dev(Tensor::from_slice(w_v, [shape[1]]).unwrap(), dev),
            on_dev(Tensor::from_slice(b_v, [shape[1]]).unwrap(), dev),
        );
        xt.batch_norm_act_train(&wt, &bt, eps, act, None)
            .unwrap()
            .unwrap()
            .y
            .to_vec::<f32>()
            .unwrap()
            .iter()
            .zip(g_v)
            .map(|(&yi, &gi)| yi * gi)
            .sum()
    };
    for (act_idx, act) in [None, Some(UnaryOp::Silu), Some(UnaryOp::Relu)].into_iter().enumerate() {
        let shape @ [n, c, h, w_dim] = [2usize, 3, 2, 3];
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
            on_dev(Tensor::from_vec(pad, [n, c + 2, h, w_dim]).unwrap(), dev).narrow(1, 1, c).unwrap()
        };
        let ins = [
            pad_slice(&x_vec, 99.0),
            pad_slice(&g_vec, -77.0),
            on_dev(Tensor::from_slice(&w_vec, [c]).unwrap(), dev),
            on_dev(Tensor::from_slice(&b_vec, [c]).unwrap(), dev),
        ];
        let ([_, _, _, dx_t, dw_t, db_t], _) = run_bn(&ins, DType::F32, eps, act, None);
        check_fd(
            &mut x_vec.clone(),
            &dx_t.to_vec::<f32>().unwrap(),
            1e-3,
            |m| eval_loss(m, &w_vec, &b_vec, &g_vec, shape, act),
            "dx",
        );
        check_fd(
            &mut w_vec.clone(),
            &dw_t.to_vec::<f32>().unwrap(),
            1e-3,
            |m| eval_loss(&x_vec, m, &b_vec, &g_vec, shape, act),
            "dw",
        );
        check_fd(
            &mut b_vec.clone(),
            &db_t.to_vec::<f32>().unwrap(),
            1e-3,
            |m| eval_loss(&x_vec, &w_vec, m, &g_vec, shape, act),
            "db",
        );
    }
    assert_registered(&crate::GpuContext::shared().unwrap());
}
