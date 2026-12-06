//! Fused GPU `GroupNorm` parity, edge-case, F16/AMP, validation, and dispatch-trace tests against CPU.

use folo_core::{DType, Tensor};

use super::fixtures::{assert_close_t, check, check_one, dev, f16_round, force_no_subgroups, randn};
use crate::tests::{register_private_dev, trace_with};

#[test]
fn group_norm_matches_cpu_all_paths() {
    let dev = dev!();
    // Covers HW_VEC4 cached, VEC4 && !HW_VEC4 cross-channel lane-splitting cached (cpg*hw % 4 == 0, hw % 4 != 0),
    // scalar cached, uncached (units > 1024) for all 3 vectorization tiers, and split-K dw/db (m_u >= 2048).
    let cases: &[([usize; 4], usize, &str)] = &[
        ([2, 8, 4, 4], 4, "hw_vec4 cached"),
        ([1, 4, 1, 1], 1, "vec4 cross-ch hw=1"),
        ([2, 4, 1, 2], 2, "vec4 cross-ch hw=2"),
        ([2, 8, 1, 3], 2, "vec4 cross-ch hw=3"),
        ([2, 4, 2, 3], 2, "vec4 cross-ch hw=6"),
        ([2, 6, 3, 5], 3, "scalar cached"),
        ([1, 16, 64, 20], 4, "hw_vec4 uncached"),
        ([1, 8, 33, 33], 2, "vec4 cross-ch uncached"),
        ([1, 3, 33, 35], 3, "scalar uncached"),
        ([8, 8, 32, 32], 4, "split-k dwb_vec4"),
        ([4, 4, 25, 25], 2, "split-k scalar"),
    ];
    for (idx, &(shape, g, label)) in cases.iter().enumerate() {
        let c = shape[1];
        let x = randn(&shape, 1000 + idx as u64 * 3);
        let w = randn(&[c], 1001 + idx as u64 * 3).add_scalar(1.0).unwrap();
        let b = randn(&[c], 1002 + idx as u64 * 3);
        let big = shape.iter().product::<usize>() >= 8192;
        let tol = if big { 2e-3 } else { 2e-4 };
        for portable in [false, true] {
            let _fg = force_no_subgroups(portable);
            let tag = format!("gn {label} p={portable}");
            check(dev, &[x.clone(), w.clone(), b.clone()], tol, 3e-4, &tag, |v| {
                v[0].group_norm(g, Some(&v[1]), Some(&v[2]), 1e-5)
            });
        }
    }

    // Optional affine combinations and non-contiguous permuted NCHW input.
    let (x, w, b) =
        (randn(&[2, 8, 3, 5], 1101), randn(&[8], 1102).add_scalar(1.0).unwrap(), randn(&[8], 1103));
    check_one(dev, &x, 2e-4, 2e-4, "gn none", |t| t.group_norm(4, None, None, 1e-5));
    check(dev, &[x.clone(), w.clone()], 2e-4, 2e-4, "gn w-only", |v| {
        v[0].group_norm(4, Some(&v[1]), None, 1e-5)
    });
    check(dev, &[x.clone(), b.clone()], 2e-4, 2e-4, "gn b-only", |v| {
        v[0].group_norm(4, None, Some(&v[1]), 1e-5)
    });
    let xp = randn(&[2, 3, 5, 8], 1104);
    check(dev, &[xp, w, b], 2e-4, 2e-4, "gn permuted", |v| {
        v[0].permute([0, 3, 1, 2])?.group_norm(4, Some(&v[1]), Some(&v[2]), 1e-5)
    });

    // Selective requires_grad exercising GN_BWD_PARAM (MODE=0/1) on both single-pass and split-K paths.
    for (need_w, need_b) in [(true, false), (false, true), (false, false)] {
        for &(shape, g) in &[([2usize, 8, 4, 4], 4usize), ([8, 8, 32, 32], 4)] {
            let c = shape[1];
            let (x, w, b, go) = (
                randn(&shape, 1120 + shape[0] as u64),
                randn(&[c], 1121),
                randn(&[c], 1122),
                randn(&shape, 1123),
            );
            let run = |d: folo_core::Device| {
                let xd = x.to_device(d).unwrap().detach().requires_grad_();
                let mut wd = w.to_device(d).unwrap().detach();
                let mut bd = b.to_device(d).unwrap().detach();
                if need_w {
                    wd = wd.requires_grad_();
                }
                if need_b {
                    bd = bd.requires_grad_();
                }
                let gr = xd
                    .group_norm(g, Some(&wd), Some(&bd), 1e-5)
                    .unwrap()
                    .backward_with(&go.to_device(d).unwrap())
                    .unwrap();
                (
                    gr.get(&xd).unwrap().clone(),
                    need_w.then(|| gr.get(&wd).unwrap().clone()),
                    need_b.then(|| gr.get(&bd).unwrap().clone()),
                )
            };
            let ((dxc, dwc, dbc), (dxg, dwg, dbg)) = (run(folo_core::Device::Cpu), run(dev));
            let tol = if shape[0] >= 8 { 2e-3 } else { 3e-4 };
            assert_close_t(&dxg, &dxc, tol, 3e-4, &format!("gn sel dx {shape:?} {need_w}/{need_b}"));
            if let (Some(a), Some(b)) = (dwg, dwc) {
                assert_close_t(&a, &b, tol, 3e-4, &format!("gn sel dw {shape:?}"));
            }
            if let (Some(a), Some(b)) = (dbg, dbc) {
                assert_close_t(&a, &b, tol, 3e-4, &format!("gn sel db {shape:?}"));
            }
        }
    }
}

#[test]
fn group_norm_edge_cases_and_validation() {
    use folo_core::backend::{Backend, View};
    use folo_core::{Device, Layout, Shape};

    let dev = dev!();
    // 1. Empty batch N=0 forward + backward yields zero dw/db (F32 and F16).
    let dtypes: &[DType] =
        if folo_core::backend::computes_f16(dev) { &[DType::F32, DType::F16] } else { &[DType::F32] };
    for &dt in dtypes {
        let (x, w, b, g0) = (
            Tensor::zeros([0, 8, 4, 4])
                .to_device(dev)
                .unwrap()
                .to_dtype(dt)
                .unwrap()
                .detach()
                .requires_grad_(),
            Tensor::ones([8]).to_device(dev).unwrap().detach().requires_grad_(),
            Tensor::zeros([8]).to_device(dev).unwrap().detach().requires_grad_(),
            Tensor::zeros([0, 8, 4, 4]).to_device(dev).unwrap().to_dtype(dt).unwrap(),
        );
        let y = x.group_norm(4, Some(&w), Some(&b), 1e-5).unwrap();
        assert_eq!((y.dims(), y.dtype()), (&[0, 8, 4, 4][..], dt));
        let gr = y.backward_with(&g0).unwrap();
        assert_eq!(gr.get(&x).unwrap().dtype(), dt);
        assert_eq!(gr.get(&w).unwrap().to_vec::<f32>().unwrap(), vec![0.0; 8]);
        assert_eq!(gr.get(&b).unwrap().to_vec::<f32>().unwrap(), vec![0.0; 8]);
    }

    // 2. Large-offset translation invariance (`sum(dx) == 0`).
    let big = Tensor::from_slice(&[100_000_000.0f32, 100_000_008.0], [1, 1, 1, 2])
        .unwrap()
        .to_device(dev)
        .unwrap()
        .detach()
        .requires_grad_();
    let dx = big
        .group_norm(1, None, None, 0.0)
        .unwrap()
        .sum_all()
        .unwrap()
        .backward()
        .unwrap()
        .get(&big)
        .unwrap()
        .to_vec::<f32>()
        .unwrap();
    assert!((dx[0] + dx[1]).abs() < 1e-6 && (dx[0] - 0.088_388_35).abs() < 1e-5, "{dx:?}");

    // 3. Extreme finite magnitudes stay finite and match CPU on subgroup + portable paths.
    let uncached: Vec<f32> = (0..4100).map(|i| if i < 2050 { 1e37 } else { -1e37 }).collect();
    for portable in [false, true] {
        let _fg = force_no_subgroups(portable);
        for (vals, shape, g) in [
            (vec![1e20f32, -1e20, 1e20, -1e20], [1usize, 2, 1, 2], 1usize),
            (vec![1e-23, -1e-23, 1e-23, -1e-23], [1, 1, 1, 4], 1),
            (vec![1e35, -1e35, 1e35, -1e35], [1, 1, 2, 2], 1),
            (vec![1e38, 1e38, 1e38, 1e38, -1e38, -1e38, -1e38, -1e38], [1, 2, 2, 2], 1),
            (uncached.clone(), [1, 1, 1, 4100], 1),
        ] {
            let cpu = Tensor::from_vec(vals, shape).unwrap();
            let got = cpu.to_device(dev).unwrap().group_norm(g, None, None, 0.0).unwrap();
            assert_close_t(&got, &cpu.group_norm(g, None, None, 0.0).unwrap(), 1e-5, 1e-5, "gn extreme fwd");
        }
        // Extreme backward (`rstd < 1e-30`) stays finite.
        let x_ext = Tensor::from_slice(&[1e35f32, -1e35, 1e35, -1e35], [1, 1, 2, 2])
            .unwrap()
            .to_device(dev)
            .unwrap()
            .detach()
            .requires_grad_();
        let w_ext = Tensor::ones([1]).to_device(dev).unwrap().detach().requires_grad_();
        let g_ext =
            Tensor::from_slice(&[1.0f32, 2.0, -1.0, 0.5], [1, 1, 2, 2]).unwrap().to_device(dev).unwrap();
        let gr = x_ext.group_norm(1, Some(&w_ext), None, 0.0).unwrap().backward_with(&g_ext).unwrap();
        assert!(gr.get(&x_ext).unwrap().to_vec::<f32>().unwrap().iter().all(|v| v.is_finite()));
        assert!(gr.get(&w_ext).unwrap().to_vec::<f32>().unwrap().iter().all(|v| v.is_finite()));
    }

    // 4. NaN and +Inf propagation match CPU.
    let special =
        Tensor::from_slice(&[1.0f32, f32::NAN, 2.0, 3.0, f32::INFINITY, 1.0, 2.0, 3.0], [1, 2, 2, 2])
            .unwrap();
    assert_close_t(
        &special.to_device(dev).unwrap().group_norm(2, None, None, 1e-5).unwrap(),
        &special.group_norm(2, None, None, 1e-5).unwrap(),
        0.0,
        0.0,
        "gn NaN/Inf",
    );

    // 5. Direct GpuBackend validation.
    let Some(ctx) = crate::tests::ctx() else { return };
    let backend = crate::GpuBackend::new(ctx.clone(), Device::Gpu(0));
    let (f32_s, u32_s) = (
        backend.full(Device::Gpu(0), DType::F32, 16, 1.0).unwrap(),
        backend.full(Device::Gpu(0), DType::U32, 16, 1.0).unwrap(),
    );
    let l4d = Layout::contiguous(Shape::from([1, 4, 2, 2]));
    let l3d = Layout::contiguous(Shape::from([1, 4, 4]));
    let l_oob = Layout::new(Shape::from([1, 4, 2, 2]), vec![16, 4, 2, 1].into(), 4);
    let l_stat = Layout::contiguous(Shape::from([2]));
    let l_bad_stat = Layout::contiguous(Shape::from([3]));
    let l_w = Layout::contiguous(Shape::from([4]));
    let l_bad_w = Layout::contiguous(Shape::from([3]));
    let (x, x_u32, x_3d, x_oob) = (
        View::new(&f32_s, &l4d),
        View::new(&u32_s, &l4d),
        View::new(&f32_s, &l3d),
        View::new(&f32_s, &l_oob),
    );
    let (st, bad_st, bad_w) =
        (View::new(&f32_s, &l_stat), View::new(&f32_s, &l_bad_stat), View::new(&f32_s, &l_bad_w));
    let w_ok = View::new(&f32_s, &l_w);
    for bad_eps in [-1e-5, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert!(backend.group_norm(x, 2, None, None, bad_eps).is_err());
    }
    for err in [
        backend.group_norm(x, 0, None, None, 1e-5).is_err(),
        backend.group_norm(x, 3, None, None, 1e-5).is_err(),
        backend.group_norm(x_3d, 2, None, None, 1e-5).is_err(),
        backend.group_norm(x_u32, 2, None, None, 1e-5).is_err(),
        backend.group_norm(x_oob, 2, None, None, 1e-5).is_err(),
        backend.group_norm(x, 2, Some(bad_w), None, 1e-5).is_err(),
        backend.group_norm_backward(x, x_u32, 2, Some(w_ok), st, st, true, true).is_err(),
        backend.group_norm_backward(x, x_3d, 2, Some(w_ok), st, st, true, true).is_err(),
        backend.group_norm_backward(x, x, 2, Some(w_ok), bad_st, st, true, true).is_err(),
        backend.group_norm_backward(x, x, 2, Some(w_ok), st, bad_st, true, true).is_err(),
    ] {
        assert!(err);
    }
}

#[test]
fn group_norm_and_norm_f16_amp_all_paths_and_zero_cast_trace() {
    let Some((ctx, dev)) = register_private_dev(12) else { return };
    if !ctx.caps().shader_f16 {
        eprintln!("note: skipping f16 group_norm AMP test, adapter has no shader-f16");
        return;
    }
    let lift =
        |t: &Tensor, dt: DType| t.to_device(dev).unwrap().to_dtype(dt).unwrap().detach().requires_grad_();
    let f32_t = |t: &Tensor| t.to_dtype(DType::F32).unwrap();

    // 1. Mixed AMP F16 GroupNorm across HW_VEC4, cross-channel VEC4, scalar, uncached, split-K, subgroup + portable.
    let shapes: &[([usize; 4], usize, &str)] = &[
        ([2, 8, 4, 4], 4, "hw_vec4"),
        ([2, 8, 1, 3], 2, "vec4 cross-ch"),
        ([2, 6, 3, 5], 3, "scalar"),
        ([1, 16, 64, 20], 4, "uncached"),
        ([8, 8, 32, 32], 4, "split-k"),
    ];
    for (idx, &(shape, g, label)) in shapes.iter().enumerate() {
        let c = shape[1];
        let x_q = f16_round(&randn(&shape, 1200 + idx as u64 * 4));
        let w_f32 = randn(&[c], 1201 + idx as u64 * 4).add_scalar(1.0).unwrap();
        let b_f32 = randn(&[c], 1202 + idx as u64 * 4);
        let gu_q = f16_round(&randn(&shape, 1203 + idx as u64 * 4));
        let (x32, wr, br) = (lift(&x_q, DType::F32), lift(&w_f32, DType::F32), lift(&b_f32, DType::F32));
        let y32 = x32.group_norm(g, Some(&wr), Some(&br), 1e-5).unwrap();
        let g32 = y32.backward_with(&gu_q.to_device(dev).unwrap()).unwrap();
        let big = shape.iter().product::<usize>() >= 8192;
        let dw_tol = if big { 6e-2 } else { 1.5e-2 };
        for portable in [false, true] {
            let _fg = force_no_subgroups(portable);
            let (x16, w32, b32) =
                (lift(&x_q, DType::F16), lift(&w_f32, DType::F32), lift(&b_f32, DType::F32));
            let y16 = x16.group_norm(g, Some(&w32), Some(&b32), 1e-5).unwrap();
            assert_eq!(y16.dtype(), DType::F16);
            assert_close_t(&f32_t(&y16), &y32, 4e-3, 4e-3, &format!("gn f16 {label} y p={portable}"));
            let g16 = y16.backward_with(&gu_q.to_device(dev).unwrap().to_dtype(DType::F16).unwrap()).unwrap();
            let (dx16, dw16, db16) = (g16.get(&x16).unwrap(), g16.get(&w32).unwrap(), g16.get(&b32).unwrap());
            assert_eq!((dx16.dtype(), dw16.dtype(), db16.dtype()), (DType::F16, DType::F32, DType::F32));
            assert_close_t(
                &f32_t(dx16),
                g32.get(&x32).unwrap(),
                8e-3,
                6e-3,
                &format!("gn f16 {label} dx p={portable}"),
            );
            assert_close_t(
                dw16,
                g32.get(&wr).unwrap(),
                dw_tol,
                5e-3,
                &format!("gn f16 {label} dw p={portable}"),
            );
            assert_close_t(
                db16,
                g32.get(&br).unwrap(),
                dw_tol,
                5e-3,
                &format!("gn f16 {label} db p={portable}"),
            );
        }
    }

    // 2. Large upstream grad (8192 over 16 pixels -> db = 131_072 > f16::MAX) accumulates in F32 without overflow.
    let x_hi = f16_round(&randn(&[2, 8, 2, 4], 1250));
    let (w_hi, b_hi) = (randn(&[8], 1251).add_scalar(1.0).unwrap(), randn(&[8], 1252));
    let gu_hi_f32 = Tensor::full([2, 8, 2, 4], 8192.0f32).to_device(dev).unwrap();
    let gu_hi_f16 = gu_hi_f32.to_dtype(DType::F16).unwrap();
    let (x16, w32, b32) = (lift(&x_hi, DType::F16), lift(&w_hi, DType::F32), lift(&b_hi, DType::F32));
    let (x32, wr, br) = (lift(&x_hi, DType::F32), lift(&w_hi, DType::F32), lift(&b_hi, DType::F32));
    let g16 = x16.group_norm(4, Some(&w32), Some(&b32), 1e-5).unwrap().backward_with(&gu_hi_f16).unwrap();
    let g32 = x32.group_norm(4, Some(&wr), Some(&br), 1e-5).unwrap().backward_with(&gu_hi_f32).unwrap();
    let (dw16, db16) = (g16.get(&w32).unwrap(), g16.get(&b32).unwrap());
    assert!(db16.to_vec::<f32>().unwrap().iter().all(|v| v.is_finite() && (v - 131_072.0).abs() < 1e-1));
    assert_close_t(dw16, g32.get(&wr).unwrap(), 2e-1, 5e-4, "gn f16 large-grad dw");

    // 3. Mixed param dtypes (F16 weight + F32 bias, and F32 weight + F16 bias) and all-F16 across all 3 vec tiers.
    for &(shape, g) in &[([2usize, 8, 4, 4], 4usize), ([2, 8, 1, 3], 2), ([2, 6, 3, 5], 3)] {
        let c = shape[1];
        let x_q = f16_round(&randn(&shape, 1260 + c as u64));
        let (w_q, b_q) =
            (f16_round(&randn(&[c], 1261).add_scalar(1.0).unwrap()), f16_round(&randn(&[c], 1262)));
        let gu = f16_round(&randn(&shape, 1263)).to_device(dev).unwrap().to_dtype(DType::F16).unwrap();
        for (w_dt, b_dt) in [(DType::F16, DType::F16), (DType::F16, DType::F32), (DType::F32, DType::F16)] {
            let (xa, wa, ba) = (lift(&x_q, DType::F16), lift(&w_q, w_dt), lift(&b_q, b_dt));
            let ya = xa.group_norm(g, Some(&wa), Some(&ba), 1e-5).unwrap();
            assert_eq!(ya.dtype(), DType::F16);
            let ga = ya.backward_with(&gu).unwrap();
            assert_eq!(
                (ga.get(&xa).unwrap().dtype(), ga.get(&wa).unwrap().dtype(), ga.get(&ba).unwrap().dtype()),
                (DType::F16, w_dt, b_dt)
            );
        }
    }

    // 4. Dispatch trace: mixed-AMP F16 GroupNorm, LayerNorm, and RMSNorm emit zero `cast` dispatches.
    let (gn_x, gn_w, gn_b) = (
        lift(&randn(&[2, 16, 8, 8], 1270), DType::F16),
        lift(&randn(&[16], 1271), DType::F32),
        lift(&randn(&[16], 1272), DType::F32),
    );
    let gn_g = gn_x.detach();
    let (_, gn_ops) = trace_with(&ctx, || {
        gn_x.group_norm(4, Some(&gn_w), Some(&gn_b), 1e-5).unwrap().backward_with(&gn_g).unwrap()
    });
    assert_eq!(gn_ops, vec!["gn_fwd", "gn_bwd_dx", "gn_bwd_dwb"]);

    let (ln_x, ln_w, ln_b) = (
        lift(&randn(&[8, 32], 1273), DType::F16),
        lift(&randn(&[32], 1274), DType::F32),
        lift(&randn(&[32], 1275), DType::F32),
    );
    let ln_g = ln_x.detach();
    let (_, ln_ops) = trace_with(&ctx, || {
        ln_x.layer_norm(Some(&ln_w), Some(&ln_b), 1e-5).unwrap().backward_with(&ln_g).unwrap()
    });
    assert_eq!(ln_ops, vec!["norm_fwd", "norm_bwd_dx", "norm_bwd_dwb"]);

    let (_, rms_ops) =
        trace_with(&ctx, || ln_x.rms_norm(Some(&ln_w), 1e-5).unwrap().backward_with(&ln_g).unwrap());
    assert_eq!(rms_ops, vec!["norm_fwd", "norm_bwd_dx", "norm_bwd_param"]);

    assert!(ctx.kernels_without_registry().is_empty(), "{:?}", ctx.kernels_without_registry());
}
