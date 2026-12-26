//! Fused GPU `LayerNorm`, `RMSNorm`, `softmax_backward`, and `pixel_shuffle` parity tests against CPU
//! (forward + backward, subgroup + portable fallback, `vec4` + scalar, cached + uncached, split-K, and edges).

use folo_core::{DType, Tensor};

use super::fixtures::{
    assert_close_t, assert_registered, check, check_norm_mixed_params, check_one, check_selective_grads,
    close_t, dev, f16_round, f32_t, f32_v, force_no_subgroups, g_full, g_slice, lift, randn, to_dev,
};

#[test]
fn layer_norm_and_rms_norm_match_cpu() {
    let dev = dev!();
    let shapes: &[(&[usize], &str)] = &[
        (&[3, 1], "d=1"),
        (&[4, 3], "d=3 scalar"),
        (&[3, 4], "d=4 vec4"),
        (&[5, 17], "d=17 scalar"),
        (&[2, 3, 19], "3d scalar"),
        (&[2, 4, 8, 16], "4d vec4"),
        (&[3, 768], "d=768 cached"),
        (&[2, 1025], "d=1025 uncached"),
        (&[2, 4100], "d=4100 uncached"),
        (&[300, 64], "outer=300 split-k vec4"),
        (&[300, 17], "outer=300 split-k scalar"),
    ];
    for (idx, &(shape, label)) in shapes.iter().enumerate() {
        let (d, s) = (*shape.last().unwrap(), 300 + idx as u64 * 3);
        let (x, w, b) = (randn(shape, s), randn(&[d], s + 1).add_scalar(1.0).unwrap(), randn(&[d], s + 2));
        let tol = if d > 1000 || shape[0] >= 256 { 2e-3 } else { 2e-4 };
        for portable in [false, true] {
            let _g = force_no_subgroups(portable);
            let ins = [x.clone(), w.clone(), b.clone()];
            check(dev, &ins, tol, 2e-4, &format!("ln {label} p={portable}"), |v| {
                v[0].layer_norm(Some(&v[1]), Some(&v[2]), 1e-5)
            });
            check(dev, &ins[..2], tol, 2e-4, &format!("rms {label} p={portable}"), |v| {
                v[0].rms_norm(Some(&v[1]), 1e-5)
            });
        }
    }

    let (x, w, b) = (randn(&[5, 12], 401), randn(&[12], 402).add_scalar(1.0).unwrap(), randn(&[12], 403));
    check_one(dev, &x, 1e-4, 1e-4, "ln none", |t| t.layer_norm(None, None, 1e-5));
    check(dev, &[x.clone(), w], 1e-4, 1e-4, "ln w-only", |v| v[0].layer_norm(Some(&v[1]), None, 1e-5));
    check(dev, &[x.clone(), b], 1e-4, 1e-4, "ln b-only", |v| v[0].layer_norm(None, Some(&v[1]), 1e-5));
    check_one(dev, &x, 1e-4, 1e-4, "rms none", |t| t.rms_norm(None, 1e-5));
    let (xt, wt, bt) = (randn(&[7, 12], 404), randn(&[7], 405).add_scalar(1.0).unwrap(), randn(&[7], 406));
    check(dev, &[xt.clone(), wt.clone(), bt], 1e-4, 1e-4, "ln transposed", |v| {
        v[0].t()?.layer_norm(Some(&v[1]), Some(&v[2]), 1e-5)
    });
    check(dev, &[xt, wt], 1e-4, 1e-4, "rms transposed", |v| v[0].t()?.rms_norm(Some(&v[1]), 1e-5));

    for need in [[true, true, false], [true, false, true], [true, false, false]] {
        for rows in [4usize, 300] {
            let ins = [randn(&[rows, 16], 410 + rows as u64), randn(&[16], 411), randn(&[16], 412)];
            check_selective_grads(dev, &ins, &need, &randn(&[rows, 16], 413), 5e-4, 2e-4, "ln sel", |v| {
                v[0].layer_norm(Some(&v[1]), Some(&v[2]), 1e-5)
            });
        }
    }
    check_one(dev, &randn(&[2, 12, 3, 4], 920), 0.0, 0.0, "pixel_shuffle", |t| t.pixel_shuffle(2));
    check_one(dev, &randn(&[2, 3, 6, 4], 921), 0.0, 0.0, "pixel_unshuffle", |t| t.pixel_unshuffle(2));
}

#[test]
fn layer_norm_and_rms_norm_edge_cases() {
    let dev = dev!();
    for d in [6usize, 8] {
        let (x, g0) = (g_full([0, d], 0.0, dev).requires_grad_(), g_full([0, d], 0.0, dev));
        let (w, b) = (g_full([d], 1.0, dev).requires_grad_(), g_full([d], 0.0, dev).requires_grad_());
        let y = x.layer_norm(Some(&w), Some(&b), 1e-5).unwrap();
        assert_eq!(y.dims(), &[0, d]);
        let gr = y.backward_with(&g0).unwrap();
        assert_eq!((f32_v(gr.get(&w).unwrap()), f32_v(gr.get(&b).unwrap())), (vec![0.0; d], vec![0.0; d]));
        let gr_r = x.rms_norm(Some(&w), 1e-5).unwrap().backward_with(&g0).unwrap();
        assert_eq!(f32_v(gr_r.get(&w).unwrap()), vec![0.0; d]);
    }

    let big = g_slice(&[1e8f32, 1e8 + 8.0], [2], dev).requires_grad_();
    let dx = f32_v(
        big.layer_norm(None, None, 0.0).unwrap().sum_all().unwrap().backward().unwrap().get(&big).unwrap(),
    );
    assert!((dx[0] + dx[1]).abs() < 1e-6 && (dx[0] - 0.088_388_35).abs() < 1e-5);

    let uncached: Vec<f32> = (0..4100).map(|i| if i < 2050 { 1e37 } else { -1e37 }).collect();
    for portable in [false, true] {
        let _g = force_no_subgroups(portable);
        for vals in [&[1e20f32, -1e20][..], &[1e-23, -1e-23], &[1e20, -1e20, 1e20, -1e20]] {
            let t = g_slice(vals, [1, vals.len()], dev);
            let (yl, yr) =
                (f32_v(&t.layer_norm(None, None, 0.0).unwrap()), f32_v(&t.rms_norm(None, 0.0).unwrap()));
            assert!(yl.iter().zip(&yr).enumerate().all(|(i, (&a, &b))| {
                let w = if i % 2 == 0 { 1.0 } else { -1.0 };
                (a - w).abs() < 1e-5 && (b - w).abs() < 1e-5
            }));
        }
        for val in [1e37f64, 1e38, -1e38] {
            let y = f32_v(&g_full([1, 8], val, dev).layer_norm(None, None, 1e-5).unwrap());
            assert!(y.iter().all(|&v| v.is_finite() && v.abs() < 1e-5));
        }
        for vals in [
            &[1e38f32, 1e38, 1e38, 1e38, -1e38, -1e38, -1e38, -1e38][..],
            &[2e38, 2e38, -2e38, -2e38],
            &[1.5e38, 1.5e38, 1.5e38, -1.5e38, -1.5e38, -1.5e38],
            &uncached[..],
        ] {
            let cpu = Tensor::from_slice(vals, [1, vals.len()]).unwrap();
            let got = cpu.to_device(dev).unwrap().layer_norm(None, None, 0.0).unwrap();
            close_t(&got, &cpu.layer_norm(None, None, 0.0).unwrap(), 1e-5, "mixed huge LN");
        }
    }

    let sp = Tensor::from_slice(&[1.0f32, f32::NAN, 2.0, 3.0, f32::INFINITY, 1.0, 2.0, 3.0], [2, 4]).unwrap();
    let sg = sp.to_device(dev).unwrap();
    close_t(
        &sg.layer_norm(None, None, 1e-5).unwrap(),
        &sp.layer_norm(None, None, 1e-5).unwrap(),
        0.0,
        "ln NaN/Inf",
    );
    close_t(&sg.rms_norm(None, 1e-5).unwrap(), &sp.rms_norm(None, 1e-5).unwrap(), 0.0, "rms NaN/Inf");
}

#[test]
fn softmax_backward_fused_paths_match_cpu() {
    let dev = dev!();
    let cases: &[(&[usize], isize, &str)] = &[
        (&[3, 1], 1, "row d=1"),
        (&[4, 3], 1, "row scalar"),
        (&[4, 16], 1, "row vec4"),
        (&[2, 768], 1, "row d=768"),
        (&[2, 1025], 1, "row uncached"),
        (&[2, 4100], 1, "row vec4 uncached"),
        (&[2, 16, 48], 1, "col vec4"),
        (&[2, 16, 17], 1, "col scalar"),
        (&[2, 64, 12], 1, "col d=64"),
        (&[2, 5, 7], 0, "col dim0"),
    ];
    for (i, &(shape, dim, label)) in cases.iter().enumerate() {
        let x = randn(shape, 500 + i as u64);
        for portable in [false, true] {
            let _g = force_no_subgroups(portable);
            for log in [false, true] {
                check_one(dev, &x, 1e-5, 1e-4, &format!("sm_bwd {label} log={log} p={portable}"), move |t| {
                    if log { t.log_softmax(dim) } else { t.softmax(dim) }
                });
            }
        }
    }

    let ctx = crate::GpuContext::shared().unwrap();
    if folo_core::backend::computes_f16(dev) {
        let f16_cases = [
            ((3usize, 16usize, 1usize), "f16 row vec4"),
            ((3, 13, 1), "f16 row scalar"),
            ((2, 16, 12), "f16 col vec4"),
            ((2, 16, 9), "f16 col scalar"),
        ];
        for &(dims @ (o, d, inn), label) in &f16_cases {
            let n = o * d * inn;
            let x = f16_round(&randn(&[o, d, inn], 600 + n as u64));
            let g = f16_round(&randn(&[o, d, inn], 601 + n as u64));
            for log in [false, true] {
                let y = f16_round(&if log { x.log_softmax(1).unwrap() } else { x.softmax(1).unwrap() });
                let ref_dx = if log {
                    g.sub(&y.exp().unwrap().mul(&g.sum(1, true).unwrap()).unwrap()).unwrap()
                } else {
                    y.mul(&g.sub(&g.mul(&y).unwrap().sum(1, true).unwrap()).unwrap()).unwrap()
                };
                let gy = crate::tests::upload_tensor(&ctx, &f32_v(&y), crate::DType::F16);
                let gg = crate::tests::upload_tensor(&ctx, &f32_v(&g), crate::DType::F16);
                let gdx = crate::tests::empty(&ctx, n, crate::DType::F16);
                crate::kernels::softmax_bwd::softmax_backward_dim(
                    &ctx,
                    gy.raw(),
                    gg.raw(),
                    gdx.raw(),
                    dims,
                    log,
                    crate::DType::F16,
                )
                .unwrap();
                let got = Tensor::from_vec(gdx.to_vec().unwrap(), [o, d, inn]).unwrap();
                close_t(&got, &ref_dx, 5e-3, &format!("{label} log={log}"));
            }
        }
    }
    assert_registered(&ctx);
}

#[test]
fn norm_and_softmax_backward_backend_validation() {
    use folo_core::backend::{Backend, View};
    use folo_core::{Device, Layout, Shape};

    let Some(ctx) = crate::tests::ctx() else { return };
    let backend = crate::GpuBackend::new(ctx, Device::Gpu(0));
    let f32_s = backend.full(Device::Gpu(0), DType::F32, 8, 1.0).unwrap();
    let u32_s = backend.full(Device::Gpu(0), DType::U32, 8, 1.0).unwrap();
    let (l2x4, l2x3) = (Layout::contiguous(Shape::from([2, 4])), Layout::contiguous(Shape::from([2, 3])));
    let l_oob = Layout::new(Shape::from([2, 4]), vec![4, 1].into(), 4);
    let (x, x_u32, x_bad, x_oob) = (
        View::new(&f32_s, &l2x4),
        View::new(&u32_s, &l2x4),
        View::new(&f32_s, &l2x3),
        View::new(&f32_s, &l_oob),
    );
    for bad_eps in [-1e-5, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert!(
            backend.layer_norm(x, None, None, bad_eps).is_err()
                && backend.rms_norm(x, None, bad_eps).is_err()
        );
    }
    for bad in [
        backend.layer_norm(x_u32, None, None, 1e-5).is_err(),
        backend.rms_norm(x_u32, None, 1e-5).is_err(),
        backend.softmax_backward(x_u32, x_u32, 1, false).is_err(),
        backend.layer_norm(x_oob, None, None, 1e-5).is_err(),
        backend.rms_norm(x_oob, None, 1e-5).is_err(),
        backend.softmax_backward(x_oob, x, 1, false).is_err(),
        backend.softmax_backward(x, x_oob, 1, false).is_err(),
        backend.softmax_backward(x, x, 2, false).is_err(),
        backend.softmax_backward(x, x_bad, 1, false).is_err(),
        backend.softmax_backward(x, x_u32, 1, false).is_err(),
    ] {
        assert!(bad);
    }
}

fn norm_cpu_ref(
    x: &[f32],
    grad: &[f32],
    w: &[f32],
    b: &[f32],
    (outer, d): (usize, usize),
    eps: f32,
    rms: bool,
) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
    let (mut y, mut dx, mut dw, mut db) =
        (vec![0.0; outer * d], vec![0.0; outer * d], vec![0.0f64; d], vec![0.0f64; d]);
    for o in 0..outer {
        let (row, gr) = (&x[o * d..(o + 1) * d], &grad[o * d..(o + 1) * d]);
        let mu = if rms { 0.0 } else { row.iter().map(|&v| v as f64).sum::<f64>() / d as f64 };
        let rstd =
            1.0 / (row.iter().map(|&v| (v as f64 - mu).powi(2)).sum::<f64>() / d as f64 + eps as f64).sqrt();
        let (mut s1, mut s2) = (0.0f64, 0.0f64);
        for i in 0..d {
            let (xh, gw) = ((row[i] as f64 - mu) * rstd, gr[i] as f64 * w[i] as f64);
            y[o * d + i] = (xh * w[i] as f64 + if rms { 0.0 } else { b[i] as f64 }) as f32;
            (s1, s2, dw[i], db[i]) = (s1 + gw, s2 + gw * xh, dw[i] + gr[i] as f64 * xh, db[i] + gr[i] as f64);
        }
        let (c1, c2) = (if rms { 0.0 } else { s1 / d as f64 }, s2 / d as f64);
        for i in 0..d {
            let xh = (row[i] as f64 - mu) * rstd;
            dx[o * d + i] = (rstd * (gr[i] as f64 * w[i] as f64 - c1 - xh * c2)) as f32;
        }
    }
    (y, dx, dw.into_iter().map(|v| v as f32).collect(), db.into_iter().map(|v| v as f32).collect())
}

#[test]
fn rms_and_layer_norm_f16_and_extreme_backward_match_cpu() {
    use crate::DType as Gdt;
    use crate::kernels::layer_norm::{
        layer_norm_backward_dtype, layer_norm_forward_dtype, rms_norm_backward_dtype, rms_norm_forward_dtype,
    };
    use crate::tests::{Rng, assert_close, empty, f16_round as f16_round_slice, tensor, upload_tensor};

    let Some(ctx) = crate::tests::ctx() else { return };
    let mut rng = Rng::new(0x58e0_0002);

    for portable in [false, true] {
        let _fg = force_no_subgroups(portable);
        for vals in
            [[1e20f32, -1e20, 1e20, -1e20], [1e-23, -1e-23, 1e-23, -1e-23], [1e35, -1e35, 1e35, -1e35]]
        {
            let (gx, gg) = (tensor(&ctx, &vals, &[4]), tensor(&ctx, &[1.0, 2.0, -1.0, 0.5], &[4]));
            let (gy, grs) = (empty(&ctx, 4, Gdt::F32), empty(&ctx, 1, Gdt::F32));
            let (gdx, gdw) = (empty(&ctx, 4, Gdt::F32), empty(&ctx, 4, Gdt::F32));
            rms_norm_forward_dtype(&ctx, gx.raw(), None, gy.raw(), grs.raw(), 1, 4, 0.0, Gdt::F32).unwrap();
            let args = (gx.raw(), gg.raw(), grs.raw(), gdx.raw(), Some(gdw.raw()));
            rms_norm_backward_dtype(&ctx, args.0, args.1, None, args.2, args.3, args.4, 1, 4, Gdt::F32)
                .unwrap();
            let (got_dx, got_dw) = (gdx.to_vec().unwrap(), gdw.to_vec().unwrap());
            assert!(got_dx.iter().chain(&got_dw).all(|v| v.is_finite()));
            assert_close(&got_dw, &[1.0, -2.0, -1.0, -0.5], 1e-5, 1e-5, "rms ext dw");
        }
    }

    if ctx.caps().shader_f16 {
        for &(outer, d, label) in
            &[(6usize, 32usize, "f16 vec4"), (5, 17, "f16 scalar"), (300, 16, "f16 split-k")]
        {
            let (total, eps) = (outer * d, 1e-4f32);
            let x = f16_round_slice(&rng.vec(total, -1.5, 1.5));
            let grad = f16_round_slice(&rng.vec(total, -1.0, 1.0));
            let (w, b) = (rng.vec(d, 0.5, 1.5), rng.vec(d, -0.5, 0.5));
            let (y_rms, dx_rms, dw_rms, _) = norm_cpu_ref(&x, &grad, &w, &b, (outer, d), eps, true);
            let (y_ln, dx_ln, dw_ln, db_ln) = norm_cpu_ref(&x, &grad, &w, &b, (outer, d), eps, false);
            let (gx, gg) = (upload_tensor(&ctx, &x, Gdt::F16), upload_tensor(&ctx, &grad, Gdt::F16));
            let (gw, gb) = (tensor(&ctx, &w, &[d]), tensor(&ctx, &b, &[d]));
            let (gy, gdx) = (empty(&ctx, total, Gdt::F16), empty(&ctx, total, Gdt::F16));
            let (gm, grs) = (empty(&ctx, outer, Gdt::F32), empty(&ctx, outer, Gdt::F32));
            let (gdw, gdb) = (empty(&ctx, d, Gdt::F32), empty(&ctx, d, Gdt::F32));
            let (xr, gr, wr, br, yr, dxr) =
                (gx.raw(), gg.raw(), Some(gw.raw()), Some(gb.raw()), gy.raw(), gdx.raw());
            let (mr, rsr, dwr, dbr) = (gm.raw(), grs.raw(), Some(gdw.raw()), Some(gdb.raw()));
            let dw_tol = if outer >= 256 { 3e-2 } else { 8e-3 };
            for portable in [false, true] {
                let _fg = force_no_subgroups(portable);
                rms_norm_forward_dtype(&ctx, xr, wr, yr, rsr, outer, d, eps, Gdt::F16).unwrap();
                rms_norm_backward_dtype(&ctx, xr, gr, wr, rsr, dxr, dwr, outer, d, Gdt::F16).unwrap();
                assert_close(&gy.to_vec().unwrap(), &y_rms, 6e-3, 5e-3, label);
                assert_close(&gdx.to_vec().unwrap(), &dx_rms, 8e-3, 6e-3, label);
                assert_close(&gdw.to_vec().unwrap(), &dw_rms, dw_tol, 5e-3, label);

                layer_norm_forward_dtype(&ctx, xr, wr, br, yr, mr, rsr, outer, d, eps, Gdt::F16).unwrap();
                layer_norm_backward_dtype(&ctx, xr, gr, wr, mr, rsr, dxr, dwr, dbr, outer, d, Gdt::F16)
                    .unwrap();
                assert_close(&gy.to_vec().unwrap(), &y_ln, 6e-3, 5e-3, label);
                assert_close(&gdx.to_vec().unwrap(), &dx_ln, 8e-3, 6e-3, label);
                assert_close(&gdw.to_vec().unwrap(), &dw_ln, dw_tol, 5e-3, label);
                assert_close(&gdb.to_vec().unwrap(), &db_ln, dw_tol, 5e-3, label);
            }
        }
    }
    assert_registered(&ctx);
}

#[test]
fn layer_norm_and_rms_norm_f16_amp_mixed_and_uniform() {
    let dev = dev!();
    if !folo_core::backend::computes_f16(dev) {
        return;
    }
    let x_q = f16_round(&randn(&[16, 12], 810));
    let (w_f32, b_f32) = (randn(&[12], 811).add_scalar(1.0).unwrap(), randn(&[12], 812));
    let g_up_f32 = g_full([16, 12], 8192.0, dev);
    let g_up_f16 = g_up_f32.to_dtype(DType::F16).unwrap();

    // 1. Mixed AMP LayerNorm & RMSNorm (> f16::MAX overflow protection).
    let (x16, w32, b32) =
        (lift(&x_q, dev, DType::F16), lift(&w_f32, dev, DType::F32), lift(&b_f32, dev, DType::F32));
    let [x32, wr, br] = [&x_q, &w_f32, &b_f32].map(|t| lift(t, dev, DType::F32));
    let (y16, y32) = (
        x16.layer_norm(Some(&w32), Some(&b32), 1e-5).unwrap(),
        x32.layer_norm(Some(&wr), Some(&br), 1e-5).unwrap(),
    );
    assert_eq!(y16.dtype(), DType::F16);
    close_t(&f32_t(&y16), &y32, 3e-3, "ln mixed f16 y");
    let (g16, g32) = (y16.backward_with(&g_up_f16).unwrap(), y32.backward_with(&g_up_f32).unwrap());
    let (dx16, dw16, db16) = (g16.get(&x16).unwrap(), g16.get(&w32).unwrap(), g16.get(&b32).unwrap());
    assert_eq!((dx16.dtype(), dw16.dtype(), db16.dtype()), (DType::F16, DType::F32, DType::F32));
    assert!(
        f32_v(dw16).iter().all(|v| v.is_finite()) && f32_v(db16).iter().all(|v| (v - 131_072.0).abs() < 1e-1)
    );
    assert_close_t(dw16, g32.get(&wr).unwrap(), 1e-2, 1e-4, "ln mixed dw");
    assert_close_t(db16, g32.get(&br).unwrap(), 1e-1, 1e-5, "ln mixed db");
    assert_close_t(&f32_t(dx16), g32.get(&x32).unwrap(), 10.0, 2e-3, "ln mixed dx");

    let yr16 = lift(&x_q, dev, DType::F16).rms_norm(Some(&lift(&w_f32, dev, DType::F32)), 1e-5).unwrap();
    let yr32 = lift(&x_q, dev, DType::F32).rms_norm(Some(&lift(&w_f32, dev, DType::F32)), 1e-5).unwrap();
    assert_eq!(yr16.dtype(), DType::F16);
    close_t(&f32_t(&yr16), &yr32, 3e-3, "rms mixed y");

    let xp_q = f16_round(&x_q.abs().unwrap().add_scalar(0.5).unwrap());
    let (xpr16, wpr32) = (lift(&xp_q, dev, DType::F16), lift(&w_f32, dev, DType::F32));
    let (xpr32, wpr32_r) = (lift(&xp_q, dev, DType::F32), lift(&w_f32, dev, DType::F32));
    let gr16 = xpr16.rms_norm(Some(&wpr32), 1e-5).unwrap().backward_with(&g_up_f16).unwrap();
    let gr32 = xpr32.rms_norm(Some(&wpr32_r), 1e-5).unwrap().backward_with(&g_up_f32).unwrap();
    let (dxr16, dwr16) = (gr16.get(&xpr16).unwrap(), gr16.get(&wpr32).unwrap());
    assert_eq!((dxr16.dtype(), dwr16.dtype()), (DType::F16, DType::F32));
    assert!(f32_v(dwr16).iter().all(|v| v.is_finite() && *v > 65_504.0));
    assert_close_t(dwr16, gr32.get(&wpr32_r).unwrap(), 1e-1, 1e-4, "rms mixed dw");
    assert_close_t(&f32_t(dxr16), gr32.get(&xpr32).unwrap(), 10.0, 2e-3, "rms mixed dx");

    // 2. All-F16 and mixed-param LayerNorm and RMSNorm forward + backward.
    for &(rows, d) in &[(16usize, 12usize), (5, 17), (2, 4100)] {
        let s = 820 + d as u64;
        let xq = f16_round(&randn(&[rows, d], s));
        let wq = f16_round(&randn(&[d], s + 1).add_scalar(1.0).unwrap());
        let (bq, gs_c) = (f16_round(&randn(&[d], s + 2)), f16_round(&randn(&[rows, d], s + 3)));
        check_norm_mixed_params(dev, (&xq, &wq, &bq, &gs_c), 1e-2, "ln mixed-p", |x, w, b| {
            x.layer_norm(Some(w), Some(b), 1e-5)
        });
        let (xr2, wr2) = (lift(&xq, dev, DType::F32), lift(&wq, dev, DType::F32));
        let (xa, wa) = (lift(&xq, dev, DType::F16), lift(&wq, dev, DType::F16));
        let (yr_ref, ya_rms) =
            (xr2.rms_norm(Some(&wr2), 1e-5).unwrap(), xa.rms_norm(Some(&wa), 1e-5).unwrap());
        assert_eq!(ya_rms.dtype(), DType::F16);
        close_t(&f32_t(&ya_rms), &yr_ref, 4e-3, "rms all-f16 y");
        let gr_ref = yr_ref.backward_with(&gs_c.to_device(dev).unwrap()).unwrap();
        let ga_rms = ya_rms.backward_with(&to_dev(&gs_c, dev, DType::F16)).unwrap();
        let (dxa, dwa) = (ga_rms.get(&xa).unwrap(), ga_rms.get(&wa).unwrap());
        assert_eq!((dxa.dtype(), dwa.dtype()), (DType::F16, DType::F16));
        assert_close_t(&f32_t(dxa), gr_ref.get(&xr2).unwrap(), 1e-2, 6e-3, "rms all-f16 dx");
        assert_close_t(&f32_t(dwa), &f16_round(gr_ref.get(&wr2).unwrap()), 2e-2, 6e-3, "rms all-f16 dw");
    }

    // 3. F32 input rejects F16 parameters.
    let wa = lift(&w_f32, dev, DType::F16);
    assert!(matches!(x32.layer_norm(Some(&wa), None, 1e-5), Err(folo_core::Error::DTypeMismatch { .. })));
    assert!(matches!(x32.rms_norm(Some(&wa), 1e-5), Err(folo_core::Error::DTypeMismatch { .. })));
}
