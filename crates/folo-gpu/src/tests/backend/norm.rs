//! Fused GPU `LayerNorm`, `RMSNorm`, `softmax_backward`, and `pixel_shuffle` parity tests against CPU
//! (forward + backward, subgroup + portable fallback, `vec4` + scalar, cached + uncached, split-K, and edges).

use folo_core::{DType, Tensor};

use super::fixtures::{
    assert_close_t, check, check_one, check_selective_grads, dev, f16_round, force_no_subgroups, lift, randn,
    to_dev,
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
        let d = *shape.last().unwrap();
        let (x, w, b) = (
            randn(shape, 300 + idx as u64 * 3),
            randn(&[d], 301 + idx as u64 * 3).add_scalar(1.0).unwrap(),
            randn(&[d], 302 + idx as u64 * 3),
        );
        let tol = if d > 1000 || shape[0] >= 256 { 2e-3 } else { 2e-4 };
        for portable in [false, true] {
            let _g = force_no_subgroups(portable);
            check(
                dev,
                &[x.clone(), w.clone(), b.clone()],
                tol,
                2e-4,
                &format!("ln {label} p={portable}"),
                |v| v[0].layer_norm(Some(&v[1]), Some(&v[2]), 1e-5),
            );
            check(dev, &[x.clone(), w.clone()], tol, 2e-4, &format!("rms {label} p={portable}"), |v| {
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
            check_selective_grads(
                dev,
                &[randn(&[rows, 16], 410 + rows as u64), randn(&[16], 411), randn(&[16], 412)],
                &need,
                &randn(&[rows, 16], 413),
                5e-4,
                2e-4,
                &format!("ln sel rows={rows} {need:?}"),
                |v| v[0].layer_norm(Some(&v[1]), Some(&v[2]), 1e-5),
            );
        }
    }
    check_one(dev, &randn(&[2, 12, 3, 4], 920), 0.0, 0.0, "pixel_shuffle", |t| t.pixel_shuffle(2));
    check_one(dev, &randn(&[2, 3, 6, 4], 921), 0.0, 0.0, "pixel_unshuffle", |t| t.pixel_unshuffle(2));
}

#[test]
fn layer_norm_and_rms_norm_edge_cases() {
    let dev = dev!();
    for d in [6usize, 8] {
        let (x, w, b, g0) = (
            lift(&Tensor::zeros([0, d]), dev, DType::F32),
            lift(&Tensor::ones([d]), dev, DType::F32),
            lift(&Tensor::zeros([d]), dev, DType::F32),
            Tensor::zeros([0, d]).to_device(dev).unwrap(),
        );
        let y = x.layer_norm(Some(&w), Some(&b), 1e-5).unwrap();
        assert_eq!(y.dims(), &[0, d]);
        let gr = y.backward_with(&g0).unwrap();
        assert_eq!(
            (gr.get(&w).unwrap().to_vec::<f32>().unwrap(), gr.get(&b).unwrap().to_vec::<f32>().unwrap()),
            (vec![0.0; d], vec![0.0; d])
        );
        assert_eq!(
            x.rms_norm(Some(&w), 1e-5)
                .unwrap()
                .backward_with(&g0)
                .unwrap()
                .get(&w)
                .unwrap()
                .to_vec::<f32>()
                .unwrap(),
            vec![0.0; d]
        );
    }

    let big = lift(&Tensor::from_slice(&[100_000_000.0f32, 100_000_008.0], [2]).unwrap(), dev, DType::F32);
    let dx = big
        .layer_norm(None, None, 0.0)
        .unwrap()
        .sum_all()
        .unwrap()
        .backward()
        .unwrap()
        .get(&big)
        .unwrap()
        .to_vec::<f32>()
        .unwrap();
    assert!((dx[0] + dx[1]).abs() < 1e-6 && (dx[0] - 0.088_388_35).abs() < 1e-5);

    let uncached: Vec<f32> = (0..4100).map(|i| if i < 2050 { 1e37 } else { -1e37 }).collect();
    for portable in [false, true] {
        let _g = force_no_subgroups(portable);
        for vals in [vec![1e20f32, -1e20], vec![1e-23f32, -1e-23], vec![1e20, -1e20, 1e20, -1e20]] {
            let t = Tensor::from_slice(&vals, [1, vals.len()]).unwrap().to_device(dev).unwrap();
            let (yl, yr) = (
                t.layer_norm(None, None, 0.0).unwrap().to_vec::<f32>().unwrap(),
                t.rms_norm(None, 0.0).unwrap().to_vec::<f32>().unwrap(),
            );
            for (i, (&a, &b)) in yl.iter().zip(&yr).enumerate() {
                let want = if i % 2 == 0 { 1.0 } else { -1.0 };
                assert!((a - want).abs() < 1e-5 && (b - want).abs() < 1e-5);
            }
        }
        for val in [1e37f32, 1e38f32, -1e38f32] {
            assert!(
                Tensor::from_vec(vec![val; 8], [1, 8])
                    .unwrap()
                    .to_device(dev)
                    .unwrap()
                    .layer_norm(None, None, 1e-5)
                    .unwrap()
                    .to_vec::<f32>()
                    .unwrap()
                    .iter()
                    .all(|&v| v.is_finite() && v.abs() < 1e-5)
            );
        }
        for vals in [
            &[1e38f32, 1e38, 1e38, 1e38, -1e38, -1e38, -1e38, -1e38][..],
            &[2e38, 2e38, -2e38, -2e38],
            &[1.5e38, 1.5e38, 1.5e38, -1.5e38, -1.5e38, -1.5e38],
            &uncached[..],
        ] {
            let cpu = Tensor::from_slice(vals, [1, vals.len()]).unwrap();
            assert_close_t(
                &cpu.to_device(dev).unwrap().layer_norm(None, None, 0.0).unwrap(),
                &cpu.layer_norm(None, None, 0.0).unwrap(),
                1e-5,
                1e-5,
                "mixed huge LN",
            );
        }
    }

    let special =
        Tensor::from_slice(&[1.0f32, f32::NAN, 2.0, 3.0, f32::INFINITY, 1.0, 2.0, 3.0], [2, 4]).unwrap();
    let sg = special.to_device(dev).unwrap();
    assert_close_t(
        &sg.layer_norm(None, None, 1e-5).unwrap(),
        &special.layer_norm(None, None, 1e-5).unwrap(),
        0.0,
        0.0,
        "ln NaN/Inf",
    );
    assert_close_t(
        &sg.rms_norm(None, 1e-5).unwrap(),
        &special.rms_norm(None, 1e-5).unwrap(),
        0.0,
        0.0,
        "rms NaN/Inf",
    );
}

#[test]
fn softmax_backward_fused_paths_match_cpu() {
    let dev = dev!();
    for (i, &(shape, dim, label)) in [
        (&[3usize, 1][..], 1, "row d=1"),
        (&[4, 3], 1, "row scalar"),
        (&[4, 16], 1, "row vec4"),
        (&[2, 768], 1, "row d=768"),
        (&[2, 1025], 1, "row uncached"),
        (&[2, 4100], 1, "row vec4 uncached"),
        (&[2, 16, 48], 1, "col vec4"),
        (&[2, 16, 17], 1, "col scalar"),
        (&[2, 64, 12], 1, "col d=64"),
        (&[2, 5, 7], 0, "col dim0"),
    ]
    .iter()
    .enumerate()
    {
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
        let to_h =
            |t: &Tensor| t.to_vec::<f32>().unwrap().into_iter().map(half::f16::from_f32).collect::<Vec<_>>();
        for &(dims, label) in &[
            ((3usize, 16usize, 1usize), "f16 row vec4"),
            ((3, 13, 1), "f16 row scalar"),
            ((2, 16, 12), "f16 col vec4"),
            ((2, 16, 9), "f16 col scalar"),
        ] {
            let (o, d, inn) = dims;
            let n = o * d * inn;
            let (x, g) = (
                f16_round(&randn(&[o, d, inn], 600 + n as u64)),
                f16_round(&randn(&[o, d, inn], 601 + n as u64)),
            );
            for log in [false, true] {
                let y = f16_round(&if log { x.log_softmax(1).unwrap() } else { x.softmax(1).unwrap() });
                let ref_dx = if log {
                    g.sub(&y.exp().unwrap().mul(&g.sum(1, true).unwrap()).unwrap()).unwrap()
                } else {
                    y.mul(&g.sub(&g.mul(&y).unwrap().sum(1, true).unwrap()).unwrap()).unwrap()
                };
                let (gy, gg, gdx) = (
                    crate::GpuTensor::from_f16(&ctx, &to_h(&y), &[n]).unwrap(),
                    crate::GpuTensor::from_f16(&ctx, &to_h(&g), &[n]).unwrap(),
                    crate::GpuTensor::empty(&ctx, &[n], crate::DType::F16).unwrap(),
                );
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
                assert_close_t(
                    &Tensor::from_vec(gdx.to_vec().unwrap(), [o, d, inn]).unwrap(),
                    &ref_dx,
                    5e-3,
                    5e-3,
                    &format!("{label} log={log}"),
                );
            }
        }
    }
    assert!(ctx.kernels_without_registry().is_empty(), "{:?}", ctx.kernels_without_registry());
}

#[test]
fn norm_and_softmax_backward_backend_validation() {
    use folo_core::backend::{Backend, View};
    use folo_core::{Device, Layout, Shape};

    let Some(ctx) = crate::tests::ctx() else { return };
    let backend = crate::GpuBackend::new(ctx, Device::Gpu(0));
    let (f32_s, u32_s) = (
        backend.full(Device::Gpu(0), DType::F32, 8, 1.0).unwrap(),
        backend.full(Device::Gpu(0), DType::U32, 8, 1.0).unwrap(),
    );
    let (l2x4, l2x3, l_oob) = (
        Layout::contiguous(Shape::from([2, 4])),
        Layout::contiguous(Shape::from([2, 3])),
        Layout::new(Shape::from([2, 4]), vec![4, 1].into(), 4),
    );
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
    for err in [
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
        assert!(err);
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
    use crate::kernels::layer_norm::{
        layer_norm_backward_dtype, layer_norm_forward_dtype, rms_norm_backward_dtype, rms_norm_forward_dtype,
    };
    use crate::tests::{Rng, assert_close, f16_round as f16_round_slice, to_f16};
    use crate::{DType as GpuDType, GpuTensor};

    let Some(ctx) = crate::tests::ctx() else { return };
    let mut rng = Rng::new(0x58e0_0002);

    for portable in [false, true] {
        let _fg = force_no_subgroups(portable);
        for vals in
            [[1e20f32, -1e20, 1e20, -1e20], [1e-23, -1e-23, 1e-23, -1e-23], [1e35, -1e35, 1e35, -1e35]]
        {
            let (gx, gg) = (
                GpuTensor::from_slice(&ctx, &vals, &[4]).unwrap(),
                GpuTensor::from_slice(&ctx, &[1.0f32, 2.0, -1.0, 0.5], &[4]).unwrap(),
            );
            let (gy, grs, gdx, gdw) = (
                GpuTensor::empty(&ctx, &[4], GpuDType::F32).unwrap(),
                GpuTensor::empty(&ctx, &[1], GpuDType::F32).unwrap(),
                GpuTensor::empty(&ctx, &[4], GpuDType::F32).unwrap(),
                GpuTensor::empty(&ctx, &[4], GpuDType::F32).unwrap(),
            );
            rms_norm_forward_dtype(&ctx, gx.raw(), None, gy.raw(), grs.raw(), 1, 4, 0.0, GpuDType::F32)
                .unwrap();
            rms_norm_backward_dtype(
                &ctx,
                gx.raw(),
                gg.raw(),
                None,
                grs.raw(),
                gdx.raw(),
                Some(gdw.raw()),
                1,
                4,
                GpuDType::F32,
            )
            .unwrap();
            let (got_dx, got_dw) = (gdx.to_vec().unwrap(), gdw.to_vec().unwrap());
            assert!(got_dx.iter().all(|v| v.is_finite()) && got_dw.iter().all(|v| v.is_finite()));
            assert_close(&got_dw, &[1.0, -2.0, -1.0, -0.5], 1e-5, 1e-5, "rms ext dw");
        }
    }

    if ctx.caps().shader_f16 {
        for &(outer, d, label) in
            &[(6usize, 32usize, "f16 vec4"), (5, 17, "f16 scalar"), (300, 16, "f16 split-k")]
        {
            let total = outer * d;
            let (x, grad, w, b, eps) = (
                f16_round_slice(&rng.vec(total, -1.5, 1.5)),
                f16_round_slice(&rng.vec(total, -1.0, 1.0)),
                rng.vec(d, 0.5, 1.5),
                rng.vec(d, -0.5, 0.5),
                1e-4f32,
            );
            let (y_rms, dx_rms, dw_rms, _) = norm_cpu_ref(&x, &grad, &w, &b, (outer, d), eps, true);
            let (y_ln, dx_ln, dw_ln, db_ln) = norm_cpu_ref(&x, &grad, &w, &b, (outer, d), eps, false);
            let (gx, gg) = (
                GpuTensor::from_f16(&ctx, &to_f16(&x), &[total]).unwrap(),
                GpuTensor::from_f16(&ctx, &to_f16(&grad), &[total]).unwrap(),
            );
            let (gw, gb) = (
                GpuTensor::from_slice(&ctx, &w, &[d]).unwrap(),
                GpuTensor::from_slice(&ctx, &b, &[d]).unwrap(),
            );
            let (gy, gdx, gm, grs, gdw, gdb) = (
                GpuTensor::empty(&ctx, &[total], GpuDType::F16).unwrap(),
                GpuTensor::empty(&ctx, &[total], GpuDType::F16).unwrap(),
                GpuTensor::empty(&ctx, &[outer], GpuDType::F32).unwrap(),
                GpuTensor::empty(&ctx, &[outer], GpuDType::F32).unwrap(),
                GpuTensor::empty(&ctx, &[d], GpuDType::F32).unwrap(),
                GpuTensor::empty(&ctx, &[d], GpuDType::F32).unwrap(),
            );
            let dw_tol = if outer >= 256 { 3e-2 } else { 8e-3 };
            for portable in [false, true] {
                let _fg = force_no_subgroups(portable);
                rms_norm_forward_dtype(
                    &ctx,
                    gx.raw(),
                    Some(gw.raw()),
                    gy.raw(),
                    grs.raw(),
                    outer,
                    d,
                    eps,
                    GpuDType::F16,
                )
                .unwrap();
                rms_norm_backward_dtype(
                    &ctx,
                    gx.raw(),
                    gg.raw(),
                    Some(gw.raw()),
                    grs.raw(),
                    gdx.raw(),
                    Some(gdw.raw()),
                    outer,
                    d,
                    GpuDType::F16,
                )
                .unwrap();
                assert_close(&gy.to_vec().unwrap(), &y_rms, 6e-3, 5e-3, label);
                assert_close(&gdx.to_vec().unwrap(), &dx_rms, 8e-3, 6e-3, label);
                assert_close(&gdw.to_vec().unwrap(), &dw_rms, dw_tol, 5e-3, label);

                layer_norm_forward_dtype(
                    &ctx,
                    gx.raw(),
                    Some(gw.raw()),
                    Some(gb.raw()),
                    gy.raw(),
                    gm.raw(),
                    grs.raw(),
                    outer,
                    d,
                    eps,
                    GpuDType::F16,
                )
                .unwrap();
                layer_norm_backward_dtype(
                    &ctx,
                    gx.raw(),
                    gg.raw(),
                    Some(gw.raw()),
                    gm.raw(),
                    grs.raw(),
                    gdx.raw(),
                    Some(gdw.raw()),
                    Some(gdb.raw()),
                    outer,
                    d,
                    GpuDType::F16,
                )
                .unwrap();
                assert_close(&gy.to_vec().unwrap(), &y_ln, 6e-3, 5e-3, label);
                assert_close(&gdx.to_vec().unwrap(), &dx_ln, 8e-3, 6e-3, label);
                assert_close(&gdw.to_vec().unwrap(), &dw_ln, dw_tol, 5e-3, label);
                assert_close(&gdb.to_vec().unwrap(), &db_ln, dw_tol, 5e-3, label);
            }
        }
    }
    assert!(ctx.kernels_without_registry().is_empty(), "{:?}", ctx.kernels_without_registry());
}

#[test]
fn layer_norm_and_rms_norm_f16_amp_mixed_and_uniform() {
    let dev = dev!();
    if !folo_core::backend::computes_f16(dev) {
        return;
    }
    let f32_t = |t: &Tensor| t.to_dtype(DType::F32).unwrap();
    let (x_q, w_f32, b_f32) =
        (f16_round(&randn(&[16, 12], 810)), randn(&[12], 811).add_scalar(1.0).unwrap(), randn(&[12], 812));
    let g_up_f32 = Tensor::full([16, 12], 8192.0f32).to_device(dev).unwrap();
    let g_up_f16 = g_up_f32.to_dtype(DType::F16).unwrap();

    // 1. Mixed AMP LayerNorm & RMSNorm (> f16::MAX overflow protection).
    let (x16, w32, b32) =
        (lift(&x_q, dev, DType::F16), lift(&w_f32, dev, DType::F32), lift(&b_f32, dev, DType::F32));
    let (x32, wr, br) =
        (lift(&x_q, dev, DType::F32), lift(&w_f32, dev, DType::F32), lift(&b_f32, dev, DType::F32));
    let (y16, y32) = (
        x16.layer_norm(Some(&w32), Some(&b32), 1e-5).unwrap(),
        x32.layer_norm(Some(&wr), Some(&br), 1e-5).unwrap(),
    );
    assert_eq!(y16.dtype(), DType::F16);
    assert_close_t(&f32_t(&y16), &y32, 3e-3, 3e-3, "ln mixed f16 y");
    let (g16, g32) = (y16.backward_with(&g_up_f16).unwrap(), y32.backward_with(&g_up_f32).unwrap());
    let (dx16, dw16, db16) = (g16.get(&x16).unwrap(), g16.get(&w32).unwrap(), g16.get(&b32).unwrap());
    assert_eq!((dx16.dtype(), dw16.dtype(), db16.dtype()), (DType::F16, DType::F32, DType::F32));
    assert!(
        dw16.to_vec::<f32>().unwrap().iter().all(|v| v.is_finite())
            && db16.to_vec::<f32>().unwrap().iter().all(|v| (v - 131_072.0).abs() < 1e-1)
    );
    assert_close_t(dw16, g32.get(&wr).unwrap(), 1e-2, 1e-4, "ln mixed dw");
    assert_close_t(db16, g32.get(&br).unwrap(), 1e-1, 1e-5, "ln mixed db");
    assert_close_t(&f32_t(dx16), g32.get(&x32).unwrap(), 10.0, 2e-3, "ln mixed dx");

    let yr16 = lift(&x_q, dev, DType::F16).rms_norm(Some(&lift(&w_f32, dev, DType::F32)), 1e-5).unwrap();
    assert_eq!(yr16.dtype(), DType::F16);
    assert_close_t(
        &f32_t(&yr16),
        &lift(&x_q, dev, DType::F32).rms_norm(Some(&lift(&w_f32, dev, DType::F32)), 1e-5).unwrap(),
        3e-3,
        3e-3,
        "rms mixed y",
    );

    let xp_q = f16_round(&x_q.abs().unwrap().add_scalar(0.5).unwrap());
    let (xpr16, wpr32, xpr32, wpr32_r) = (
        lift(&xp_q, dev, DType::F16),
        lift(&w_f32, dev, DType::F32),
        lift(&xp_q, dev, DType::F32),
        lift(&w_f32, dev, DType::F32),
    );
    let (gr16, gr32) = (
        xpr16.rms_norm(Some(&wpr32), 1e-5).unwrap().backward_with(&g_up_f16).unwrap(),
        xpr32.rms_norm(Some(&wpr32_r), 1e-5).unwrap().backward_with(&g_up_f32).unwrap(),
    );
    let (dxr16, dwr16) = (gr16.get(&xpr16).unwrap(), gr16.get(&wpr32).unwrap());
    assert_eq!((dxr16.dtype(), dwr16.dtype()), (DType::F16, DType::F32));
    assert!(dwr16.to_vec::<f32>().unwrap().iter().all(|v| v.is_finite() && *v > 65_504.0));
    assert_close_t(dwr16, gr32.get(&wpr32_r).unwrap(), 1e-1, 1e-4, "rms mixed dw");
    assert_close_t(&f32_t(dxr16), gr32.get(&xpr32).unwrap(), 10.0, 2e-3, "rms mixed dx");

    // 2. All-F16 and mixed-param LayerNorm and RMSNorm forward + backward.
    for &(rows, d) in &[(16usize, 12usize), (5, 17), (2, 4100)] {
        let (xq, wq, bq) = (
            f16_round(&randn(&[rows, d], 820 + d as u64)),
            f16_round(&randn(&[d], 821 + d as u64).add_scalar(1.0).unwrap()),
            f16_round(&randn(&[d], 822 + d as u64)),
        );
        let gs_f32 = f16_round(&randn(&[rows, d], 823 + d as u64)).to_device(dev).unwrap();
        let gs = to_dev(&gs_f32, dev, DType::F16);
        let (xr, wr, br) =
            (lift(&xq, dev, DType::F32), lift(&wq, dev, DType::F32), lift(&bq, dev, DType::F32));
        let y_ln_ref = xr.layer_norm(Some(&wr), Some(&br), 1e-5).unwrap();
        let g_ln_ref = y_ln_ref.backward_with(&gs_f32).unwrap();
        let (xr2, wr2) = (lift(&xq, dev, DType::F32), lift(&wq, dev, DType::F32));
        let y_rms_ref = xr2.rms_norm(Some(&wr2), 1e-5).unwrap();
        let g_rms_ref = y_rms_ref.backward_with(&gs_f32).unwrap();
        let r = |t: &Tensor, dt| if dt == DType::F16 { f16_round(t) } else { t.clone() };
        for (w_dt, b_dt) in [(DType::F16, DType::F16), (DType::F16, DType::F32), (DType::F32, DType::F16)] {
            let (xa, wa, ba) = (lift(&xq, dev, DType::F16), lift(&wq, dev, w_dt), lift(&bq, dev, b_dt));
            let ya = xa.layer_norm(Some(&wa), Some(&ba), 1e-5).unwrap();
            assert_eq!(ya.dtype(), DType::F16);
            assert_close_t(&f32_t(&ya), &y_ln_ref, 4e-3, 4e-3, "ln mixed-p y");
            let ga = ya.backward_with(&gs).unwrap();
            let (dx, dw, db) = (ga.get(&xa).unwrap(), ga.get(&wa).unwrap(), ga.get(&ba).unwrap());
            assert_eq!((dx.dtype(), dw.dtype(), db.dtype()), (DType::F16, w_dt, b_dt));
            assert_close_t(&f32_t(dx), g_ln_ref.get(&xr).unwrap(), 1e-2, 6e-3, "ln mixed-p dx");
            assert_close_t(&f32_t(dw), &r(g_ln_ref.get(&wr).unwrap(), w_dt), 2e-2, 6e-3, "ln mixed-p dw");
            assert_close_t(&f32_t(db), &r(g_ln_ref.get(&br).unwrap(), b_dt), 2e-2, 6e-3, "ln mixed-p db");
        }
        let (xa, wa) = (lift(&xq, dev, DType::F16), lift(&wq, dev, DType::F16));
        let ya_rms = xa.rms_norm(Some(&wa), 1e-5).unwrap();
        assert_eq!(ya_rms.dtype(), DType::F16);
        assert_close_t(&f32_t(&ya_rms), &y_rms_ref, 4e-3, 4e-3, "rms all-f16 y");
        let ga_rms = ya_rms.backward_with(&gs).unwrap();
        assert_eq!(
            (ga_rms.get(&xa).unwrap().dtype(), ga_rms.get(&wa).unwrap().dtype()),
            (DType::F16, DType::F16)
        );
        assert_close_t(
            &f32_t(ga_rms.get(&xa).unwrap()),
            g_rms_ref.get(&xr2).unwrap(),
            1e-2,
            6e-3,
            "rms all-f16 dx",
        );
        assert_close_t(
            &f32_t(ga_rms.get(&wa).unwrap()),
            &f16_round(g_rms_ref.get(&wr2).unwrap()),
            2e-2,
            6e-3,
            "rms all-f16 dw",
        );
    }

    // 3. F32 input rejects F16 parameters.
    let wa = lift(&w_f32, dev, DType::F16);
    assert!(matches!(x32.layer_norm(Some(&wa), None, 1e-5), Err(folo_core::Error::DTypeMismatch { .. })));
    assert!(matches!(x32.rms_norm(Some(&wa), 1e-5), Err(folo_core::Error::DTypeMismatch { .. })));
}
