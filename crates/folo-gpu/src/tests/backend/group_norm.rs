//! Fused GPU `GroupNorm` parity, edge-case, F16/AMP, validation, and dispatch-trace tests against CPU.

use folo_core::{DType, NormAct, Tensor};

use super::fixtures::{
    assert_close_t, check, check_one, check_selective_grads, dev, f16_dtypes, f16_round, force_no_subgroups,
    lift, randn, to_dev,
};
use crate::tests::{alloc_private_dev, f32_v, trace_with};

#[test]
fn group_norm_matches_cpu_all_paths() {
    let dev = dev!();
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
        let (x, w, b) = (
            randn(&shape, 1000 + idx as u64 * 3),
            randn(&[c], 1001 + idx as u64 * 3).add_scalar(1.0).unwrap(),
            randn(&[c], 1002 + idx as u64 * 3),
        );
        let tol = if shape.iter().product::<usize>() >= 8192 { 2e-3 } else { 2e-4 };
        for portable in [false, true] {
            let _fg = force_no_subgroups(portable);
            check(
                dev,
                &[x.clone(), w.clone(), b.clone()],
                tol,
                3e-4,
                &format!("gn {label} p={portable}"),
                |v| v[0].group_norm(g, Some(&v[1]), Some(&v[2]), 1e-5),
            );
        }
    }

    let (x, w, b) =
        (randn(&[2, 8, 3, 5], 1101), randn(&[8], 1102).add_scalar(1.0).unwrap(), randn(&[8], 1103));
    for (shape, g, seed) in
        [(&[2usize, 8, 3, 5][..], 4, 1101), (&[2, 8, 4, 4], 4, 1105), (&[1, 12, 4, 6], 3, 1106)]
    {
        check_one(dev, &randn(shape, seed), 2e-4, 2e-4, &format!("gn none {shape:?}"), |t| {
            t.group_norm(g, None, None, 1e-5)
        });
    }
    check(dev, &[x.clone(), w.clone()], 2e-4, 2e-4, "gn w-only", |v| {
        v[0].group_norm(4, Some(&v[1]), None, 1e-5)
    });
    check(dev, &[x.clone(), b.clone()], 2e-4, 2e-4, "gn b-only", |v| {
        v[0].group_norm(4, None, Some(&v[1]), 1e-5)
    });
    check(dev, &[randn(&[2, 3, 5, 8], 1104), w, b], 2e-4, 2e-4, "gn permuted", |v| {
        v[0].permute([0, 3, 1, 2])?.group_norm(4, Some(&v[1]), Some(&v[2]), 1e-5)
    });

    for need in [[true, true, false], [true, false, true], [true, false, false]] {
        for &(shape, g) in &[([2usize, 8, 4, 4], 4usize), ([8, 8, 32, 32], 4)] {
            let c = shape[1];
            let tol = if shape[0] >= 8 { 2e-3 } else { 3e-4 };
            check_selective_grads(
                dev,
                &[randn(&shape, 1120 + shape[0] as u64), randn(&[c], 1121), randn(&[c], 1122)],
                &need,
                &randn(&shape, 1123),
                tol,
                3e-4,
                &format!("gn sel {shape:?} {need:?}"),
                |v| v[0].group_norm(g, Some(&v[1]), Some(&v[2]), 1e-5),
            );
        }
    }
}

#[test]
fn group_norm_edge_cases_and_validation() {
    use folo_core::backend::{Backend, View};
    use folo_core::{Device, Layout, Shape};

    let dev = dev!();
    // 1. Empty batch N=0 forward + backward yields zero dw/db (F32 and F16).
    for dt in f16_dtypes(dev) {
        let (x, w, b) = (
            lift(&Tensor::zeros([0, 8, 4, 4]), dev, dt),
            lift(&Tensor::ones([8]), dev, DType::F32),
            lift(&Tensor::zeros([8]), dev, DType::F32),
        );
        let y = x.group_norm(4, Some(&w), Some(&b), 1e-5).unwrap();
        assert_eq!((y.dims(), y.dtype()), (&[0, 8, 4, 4][..], dt));
        let gr = y.backward_with(&to_dev(&Tensor::zeros([0, 8, 4, 4]), dev, dt)).unwrap();
        assert_eq!(
            (
                gr.get(&x).unwrap().dtype(),
                gr.get(&w).unwrap().to_vec::<f32>().unwrap(),
                gr.get(&b).unwrap().to_vec::<f32>().unwrap()
            ),
            (dt, vec![0.0; 8], vec![0.0; 8])
        );
    }

    // 2. Large-offset translation invariance (`sum(dx) == 0`).
    let big =
        lift(&Tensor::from_slice(&[100_000_000.0f32, 100_000_008.0], [1, 1, 1, 2]).unwrap(), dev, DType::F32);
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

    // 3. Extreme finite magnitudes on subgroup + portable paths.
    let uncached: Vec<f32> = (0..4100).map(|i| if i < 2050 { 1e37 } else { -1e37 }).collect();
    let mut min_pos_vals = vec![0.0f32; 64];
    (min_pos_vals[0], min_pos_vals[1]) = (f32::MIN_POSITIVE, -f32::MIN_POSITIVE);
    let mut g_first = vec![0.0f32; 64];
    g_first[0] = 1.0;
    let x_2e18_v: Vec<f32> = (0..128).map(|i| if i < 64 { 2e18 } else { -2e18 }).collect();
    let mut g_1e38_v = vec![0.0f32; 128];
    (g_1e38_v[0], g_1e38_v[1]) = (1e38, -1e38);
    let inv_s3 = 1.0f32 / 3.0f32.sqrt();
    let s32 = 32.0f32.sqrt();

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
            assert_close_t(
                &cpu.to_device(dev).unwrap().group_norm(g, None, None, 0.0).unwrap(),
                &cpu.group_norm(g, None, None, 0.0).unwrap(),
                1e-5,
                1e-5,
                "gn extreme fwd",
            );
        }

        // Huge asymmetric inputs `[3e38, 3e38, -3e38, 3e38]` (GN + LN).
        let asym =
            lift(&Tensor::from_slice(&[3e38f32, 3e38, -3e38, 3e38], [1, 1, 1, 4]).unwrap(), dev, DType::F32);
        let w_asym = lift(&Tensor::ones([1]), dev, DType::F32);
        let y_asym = asym.group_norm(1, Some(&w_asym), None, 0.0).unwrap();
        for (got, want) in y_asym.to_vec::<f32>().unwrap().iter().zip([inv_s3, inv_s3, -3.0 * inv_s3, inv_s3])
        {
            assert!((got - want).abs() < 1e-5);
        }
        let gr_asym = y_asym
            .backward_with(
                &Tensor::from_slice(&[1.0f32, 0.0, 0.0, 0.0], [1, 1, 1, 4]).unwrap().to_device(dev).unwrap(),
            )
            .unwrap();
        assert!((gr_asym.get(&w_asym).unwrap().to_vec::<f32>().unwrap()[0] - inv_s3).abs() < 1e-5);
        assert!(gr_asym.get(&asym).unwrap().to_vec::<f32>().unwrap().iter().all(|v| v.is_finite()));

        let ln_asym = Tensor::from_slice(&[3e38f32, 3e38, -3e38, 3e38], [1, 4])
            .unwrap()
            .to_device(dev)
            .unwrap()
            .layer_norm(None, None, 0.0)
            .unwrap()
            .to_vec::<f32>()
            .unwrap();
        for (got, want) in ln_asym.iter().zip([inv_s3, inv_s3, -3.0 * inv_s3, inv_s3]) {
            assert!((got - want).abs() < 1e-5);
        }

        // Sub-rstd `MIN_POSITIVE` and extreme `1e35` / `±2e18` backward.
        let (x_min, w_min) = (
            lift(&Tensor::from_vec(min_pos_vals.clone(), [1, 1, 1, 64]).unwrap(), dev, DType::F32),
            lift(&Tensor::ones([1]), dev, DType::F32),
        );
        let y_min = x_min.group_norm(1, Some(&w_min), None, 0.0).unwrap();
        let yv = y_min.to_vec::<f32>().unwrap();
        assert!(
            (yv[0] - s32).abs() < 1e-4 && (yv[1] + s32).abs() < 1e-4 && yv[2..].iter().all(|&v| v == 0.0)
        );
        let gr_min = y_min
            .backward_with(&Tensor::from_vec(g_first.clone(), [1, 1, 1, 64]).unwrap().to_device(dev).unwrap())
            .unwrap();
        assert!(
            (gr_min.get(&w_min).unwrap().to_vec::<f32>().unwrap()[0] - s32).abs() < 1e-4
                && gr_min.get(&x_min).unwrap().to_vec::<f32>().unwrap().iter().all(|v| v.is_finite())
        );

        let (x_ext, w_ext) = (
            lift(&Tensor::from_slice(&[1e35f32, -1e35, 1e35, -1e35], [1, 1, 2, 2]).unwrap(), dev, DType::F32),
            lift(&Tensor::ones([1]), dev, DType::F32),
        );
        let gr = x_ext
            .group_norm(1, Some(&w_ext), None, 0.0)
            .unwrap()
            .backward_with(
                &Tensor::from_slice(&[1.0f32, 2.0, -1.0, 0.5], [1, 1, 2, 2]).unwrap().to_device(dev).unwrap(),
            )
            .unwrap();
        assert!(
            gr.get(&x_ext).unwrap().to_vec::<f32>().unwrap().iter().all(|v| v.is_finite())
                && gr.get(&w_ext).unwrap().to_vec::<f32>().unwrap().iter().all(|v| v.is_finite())
        );

        let x_2e18 = lift(&Tensor::from_vec(x_2e18_v.clone(), [1, 1, 1, 128]).unwrap(), dev, DType::F32);
        let dx_2e18 = x_2e18
            .group_norm(1, None, None, 0.0)
            .unwrap()
            .backward_with(
                &Tensor::from_vec(g_1e38_v.clone(), [1, 1, 1, 128]).unwrap().to_device(dev).unwrap(),
            )
            .unwrap()
            .get(&x_2e18)
            .unwrap()
            .to_vec::<f32>()
            .unwrap();
        assert!(
            (dx_2e18[0] - 5e19).abs() < 1e15
                && (dx_2e18[1] + 5e19).abs() < 1e15
                && dx_2e18[2..].iter().all(|&v| v == 0.0)
        );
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

    // 5. Direct GpuBackend and raw kernel validation.
    let Some(ctx) = crate::tests::ctx() else { return };
    let backend = crate::GpuBackend::new(ctx.clone(), Device::Gpu(0));
    let (f32_s, u32_s) = (
        backend.full(Device::Gpu(0), DType::F32, 16, 1.0).unwrap(),
        backend.full(Device::Gpu(0), DType::U32, 16, 1.0).unwrap(),
    );
    let cpu_empty = folo_core::Storage::Cpu(folo_core::CpuStorage::F32(Vec::new()));
    let (l4d, l4d_empty, l2d_empty, l3d, l_oob, l_stat, l_bad_stat, l_w, l_bad_w) = (
        Layout::contiguous(Shape::from([1, 4, 2, 2])),
        Layout::contiguous(Shape::from([0, 4, 2, 2])),
        Layout::contiguous(Shape::from([0, 4])),
        Layout::contiguous(Shape::from([1, 4, 4])),
        Layout::new(Shape::from([1, 4, 2, 2]), vec![16, 4, 2, 1].into(), 4),
        Layout::contiguous(Shape::from([2, 3])),
        Layout::contiguous(Shape::from([2, 2])),
        Layout::contiguous(Shape::from([4])),
        Layout::contiguous(Shape::from([3])),
    );
    let (x, x_u32, x_3d, x_oob) = (
        View::new(&f32_s, &l4d),
        View::new(&u32_s, &l4d),
        View::new(&f32_s, &l3d),
        View::new(&f32_s, &l_oob),
    );
    let (st, bad_st, bad_w, w_ok) = (
        View::new(&f32_s, &l_stat),
        View::new(&f32_s, &l_bad_stat),
        View::new(&f32_s, &l_bad_w),
        View::new(&f32_s, &l_w),
    );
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
        backend.group_norm(View::new(&cpu_empty, &l4d_empty), 2, None, None, 1e-5).is_err(),
        backend.layer_norm(View::new(&cpu_empty, &l2d_empty), None, None, 1e-5).is_err(),
        backend.rms_norm(View::new(&cpu_empty, &l2d_empty), None, 1e-5).is_err(),
        backend.group_norm_backward(x, x_u32, 2, Some(w_ok), st, true, true, true).is_err(),
        backend.group_norm_backward(x, x_3d, 2, Some(w_ok), st, true, true, true).is_err(),
        backend.group_norm_backward(x, x, 2, Some(w_ok), bad_st, true, true, true).is_err(),
    ] {
        assert!(err);
    }

    let ok = ctx.alloc(64).unwrap();
    let r = ok.raw();
    for bad_eps in [-1.0f32, f32::NAN, f32::INFINITY] {
        assert!(
            crate::kernels::group_norm::group_norm_forward_typed(
                &ctx,
                r,
                None,
                None,
                r,
                r,
                1,
                4,
                4,
                2,
                bad_eps,
                crate::DType::F32
            )
            .is_err()
        );
        assert!(
            crate::kernels::layer_norm::layer_norm_forward_typed(
                &ctx,
                r,
                None,
                None,
                r,
                r,
                r,
                2,
                4,
                bad_eps,
                crate::DType::F32
            )
            .is_err()
        );
        assert!(
            crate::kernels::layer_norm::rms_norm_forward_typed(
                &ctx,
                r,
                None,
                r,
                r,
                2,
                4,
                bad_eps,
                crate::DType::F32
            )
            .is_err()
        );
    }
    let storage_only = |size: u64| {
        ctx.device().unwrap().create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        })
    };
    if ctx.caps().shader_f16 {
        let odd6 = storage_only(6);
        let p16 = Some((&odd6, crate::DType::F16));
        assert!(
            crate::kernels::group_norm::group_norm_forward_typed(
                &ctx,
                r,
                p16,
                None,
                r,
                r,
                1,
                3,
                1,
                1,
                1e-5,
                crate::DType::F16
            )
            .is_err()
        );
        assert!(
            crate::kernels::group_norm::group_norm_backward_typed(
                &ctx,
                r,
                r,
                p16,
                r,
                Some(r),
                None,
                None,
                1,
                3,
                1,
                1,
                crate::DType::F16
            )
            .is_err()
        );
        assert!(
            crate::kernels::layer_norm::layer_norm_forward_typed(
                &ctx,
                &odd6,
                None,
                None,
                r,
                r,
                r,
                1,
                3,
                1e-5,
                crate::DType::F16
            )
            .is_err()
        );
        assert!(
            crate::kernels::layer_norm::rms_norm_forward_typed(
                &ctx,
                r,
                p16,
                r,
                r,
                1,
                3,
                1e-5,
                crate::DType::F16
            )
            .is_err()
        );
        assert!(
            crate::kernels::layer_norm::layer_norm_backward_typed(
                &ctx,
                r,
                r,
                p16,
                r,
                r,
                r,
                None,
                None,
                1,
                3,
                crate::DType::F16
            )
            .is_err()
        );
        assert!(
            crate::kernels::layer_norm::rms_norm_backward_typed(
                &ctx,
                r,
                r,
                p16,
                r,
                r,
                None,
                1,
                3,
                crate::DType::F16
            )
            .is_err()
        );
    }
    let (dw_ro, db_ro) = (storage_only(16), storage_only(16));
    crate::kernels::group_norm::group_norm_backward_typed(
        &ctx,
        r,
        r,
        None,
        r,
        Some(r),
        Some(&dw_ro),
        Some(&db_ro),
        0,
        4,
        4,
        2,
        crate::DType::F32,
    )
    .unwrap();
    crate::kernels::layer_norm::layer_norm_backward_typed(
        &ctx,
        r,
        r,
        None,
        r,
        r,
        r,
        Some(&dw_ro),
        Some(&db_ro),
        0,
        4,
        crate::DType::F32,
    )
    .unwrap();
    ctx.sync().unwrap();
}

#[test]
fn group_norm_and_norm_f16_amp_all_paths_and_zero_cast_trace() {
    let Some((ctx, dev)) = alloc_private_dev() else { return };
    if !ctx.caps().shader_f16 {
        return;
    }
    let f32_t = |t: &Tensor| t.to_dtype(DType::F32).unwrap();

    // 1. Mixed AMP F16 GroupNorm across all vec tiers, uncached, split-K, subgroup + portable.
    for (idx, &(shape, g, label)) in [
        ([2, 8, 4, 4], 4, "hw_vec4"),
        ([2, 8, 1, 3], 2, "vec4 cross-ch"),
        ([2, 6, 3, 5], 3, "scalar"),
        ([1, 16, 64, 20], 4, "uncached"),
        ([8, 8, 32, 32], 4, "split-k"),
    ]
    .iter()
    .enumerate()
    {
        let c = shape[1];
        let (x_q, w_f32, b_f32, gu_q) = (
            f16_round(&randn(&shape, 1200 + idx as u64 * 4)),
            randn(&[c], 1201 + idx as u64 * 4).add_scalar(1.0).unwrap(),
            randn(&[c], 1202 + idx as u64 * 4),
            f16_round(&randn(&shape, 1203 + idx as u64 * 4)),
        );
        let (x32, wr, br) =
            (lift(&x_q, dev, DType::F32), lift(&w_f32, dev, DType::F32), lift(&b_f32, dev, DType::F32));
        let y32 = x32.group_norm(g, Some(&wr), Some(&br), 1e-5).unwrap();
        let g32 = y32.backward_with(&gu_q.to_device(dev).unwrap()).unwrap();
        let dw_tol = if shape.iter().product::<usize>() >= 8192 { 6e-2 } else { 1.5e-2 };
        for portable in [false, true] {
            let _fg = force_no_subgroups(portable);
            let (x16, w32, b32) =
                (lift(&x_q, dev, DType::F16), lift(&w_f32, dev, DType::F32), lift(&b_f32, dev, DType::F32));
            let y16 = x16.group_norm(g, Some(&w32), Some(&b32), 1e-5).unwrap();
            assert_eq!(y16.dtype(), DType::F16);
            assert_close_t(&f32_t(&y16), &y32, 4e-3, 4e-3, &format!("gn f16 {label} y p={portable}"));
            let g16 = y16.backward_with(&to_dev(&gu_q, dev, DType::F16)).unwrap();
            let (dx16, dw16, db16) = (g16.get(&x16).unwrap(), g16.get(&w32).unwrap(), g16.get(&b32).unwrap());
            assert_eq!((dx16.dtype(), dw16.dtype(), db16.dtype()), (DType::F16, DType::F32, DType::F32));
            assert_close_t(&f32_t(dx16), g32.get(&x32).unwrap(), 8e-3, 6e-3, &format!("gn f16 {label} dx"));
            assert_close_t(dw16, g32.get(&wr).unwrap(), dw_tol, 5e-3, &format!("gn f16 {label} dw"));
            assert_close_t(db16, g32.get(&br).unwrap(), dw_tol, 5e-3, &format!("gn f16 {label} db"));
        }
    }

    // 2. Large upstream grad (db = 131_072 > f16::MAX) accumulates in F32 without overflow.
    let (x_hi, w_hi, b_hi) = (
        f16_round(&randn(&[2, 8, 2, 4], 1250)),
        randn(&[8], 1251).add_scalar(1.0).unwrap(),
        randn(&[8], 1252),
    );
    let gu_hi_f32 = Tensor::full([2, 8, 2, 4], 8192.0f32).to_device(dev).unwrap();
    let (x16, w32, b32) =
        (lift(&x_hi, dev, DType::F16), lift(&w_hi, dev, DType::F32), lift(&b_hi, dev, DType::F32));
    let (x32, wr, br) =
        (lift(&x_hi, dev, DType::F32), lift(&w_hi, dev, DType::F32), lift(&b_hi, dev, DType::F32));
    let g16 = x16
        .group_norm(4, Some(&w32), Some(&b32), 1e-5)
        .unwrap()
        .backward_with(&gu_hi_f32.to_dtype(DType::F16).unwrap())
        .unwrap();
    let g32 = x32.group_norm(4, Some(&wr), Some(&br), 1e-5).unwrap().backward_with(&gu_hi_f32).unwrap();
    assert!(
        g16.get(&b32)
            .unwrap()
            .to_vec::<f32>()
            .unwrap()
            .iter()
            .all(|v| v.is_finite() && (v - 131_072.0).abs() < 1e-1)
    );
    assert_close_t(g16.get(&w32).unwrap(), g32.get(&wr).unwrap(), 2e-1, 5e-4, "gn f16 large-grad dw");

    // 3. Mixed param dtypes across all 3 vec tiers + F32 input rejecting F16 param.
    for &(shape, g) in &[([2usize, 8, 4, 4], 4usize), ([2, 8, 1, 3], 2), ([2, 6, 3, 5], 3)] {
        let c = shape[1];
        let (x_q, w_q, b_q, gu_q) = (
            f16_round(&randn(&shape, 1260 + c as u64)),
            f16_round(&randn(&[c], 1261).add_scalar(1.0).unwrap()),
            f16_round(&randn(&[c], 1262)),
            f16_round(&randn(&shape, 1263)),
        );
        let (x32, wr, br) =
            (lift(&x_q, dev, DType::F32), lift(&w_q, dev, DType::F32), lift(&b_q, dev, DType::F32));
        let y32 = x32.group_norm(g, Some(&wr), Some(&br), 1e-5).unwrap();
        let g32 = y32.backward_with(&gu_q.to_device(dev).unwrap()).unwrap();
        let gu = to_dev(&gu_q, dev, DType::F16);
        for (w_dt, b_dt) in [(DType::F16, DType::F16), (DType::F16, DType::F32), (DType::F32, DType::F16)] {
            let (xa, wa, ba) = (lift(&x_q, dev, DType::F16), lift(&w_q, dev, w_dt), lift(&b_q, dev, b_dt));
            let ya = xa.group_norm(g, Some(&wa), Some(&ba), 1e-5).unwrap();
            assert_eq!(ya.dtype(), DType::F16);
            assert_close_t(&f32_t(&ya), &y32, 4e-3, 4e-3, "gn mixed-p y");
            let ga = ya.backward_with(&gu).unwrap();
            let (dx, dw, db) = (ga.get(&xa).unwrap(), ga.get(&wa).unwrap(), ga.get(&ba).unwrap());
            assert_eq!((dx.dtype(), dw.dtype(), db.dtype()), (DType::F16, w_dt, b_dt));
            assert_close_t(&f32_t(dx), g32.get(&x32).unwrap(), 8e-3, 6e-3, "gn mixed-p dx");
            let r = |t: &Tensor, dt| if dt == DType::F16 { f16_round(t) } else { t.clone() };
            assert_close_t(&f32_t(dw), &r(g32.get(&wr).unwrap(), w_dt), 2e-2, 6e-3, "gn mixed-p dw");
            assert_close_t(&f32_t(db), &r(g32.get(&br).unwrap(), b_dt), 2e-2, 6e-3, "gn mixed-p db");
        }
        assert!(matches!(
            x32.group_norm(g, Some(&lift(&w_q, dev, DType::F16)), None, 1e-5),
            Err(folo_core::Error::DTypeMismatch { .. })
        ));
    }

    // 4. F32 upstream gradient seed (70_000.0 > f16::MAX) on F16 norm output.
    let seed_2d = Tensor::full([2, 4], 70_000.0f32).to_device(dev).unwrap();
    let (x_ln, w_ln, b_ln) = (
        lift(&f16_round(&randn(&[2, 4], 1280)), dev, DType::F16),
        lift(&randn(&[4], 1281).add_scalar(1.0).unwrap(), dev, DType::F32),
        lift(&randn(&[4], 1282), dev, DType::F32),
    );
    assert!(
        x_ln.layer_norm(Some(&w_ln), Some(&b_ln), 1e-5)
            .unwrap()
            .backward_with(&seed_2d)
            .unwrap()
            .get(&b_ln)
            .unwrap()
            .to_vec::<f32>()
            .unwrap()
            .iter()
            .all(|v| (v - 140_000.0).abs() < 1e-1)
    );
    let (x_rms, w_rms) = (
        lift(&f16_round(&randn(&[2, 4], 1283).abs().unwrap().add_scalar(0.5).unwrap()), dev, DType::F16),
        lift(&randn(&[4], 1284).add_scalar(1.0).unwrap(), dev, DType::F32),
    );
    assert!(
        x_rms
            .rms_norm(Some(&w_rms), 1e-5)
            .unwrap()
            .backward_with(&seed_2d)
            .unwrap()
            .get(&w_rms)
            .unwrap()
            .to_vec::<f32>()
            .unwrap()
            .iter()
            .all(|v| v.is_finite() && *v > 70_000.0)
    );
    let (x_gn, w_gn, b_gn) = (
        lift(&f16_round(&randn(&[2, 4, 2, 2], 1285)), dev, DType::F16),
        lift(&randn(&[4], 1286).add_scalar(1.0).unwrap(), dev, DType::F32),
        lift(&randn(&[4], 1287), dev, DType::F32),
    );
    assert!(
        x_gn.group_norm(2, Some(&w_gn), Some(&b_gn), 1e-5)
            .unwrap()
            .backward_with(&Tensor::full([2, 4, 2, 2], 70_000.0f32).to_device(dev).unwrap())
            .unwrap()
            .get(&b_gn)
            .unwrap()
            .to_vec::<f32>()
            .unwrap()
            .iter()
            .all(|v| (v - 560_000.0).abs() < 1.0)
    );

    // 5. IEEE-754 RNE F16 overflow threshold (65520 -> ±Inf, 65519 -> ±65504) & NaN preservation.
    for d in [2usize, 4] {
        let x0 = lift(&Tensor::zeros([1, d]), dev, DType::F16);
        let g_ov = to_dev(
            &Tensor::from_vec((0..d).map(|i| if i % 2 == 0 { 1.0 } else { -1.0 }).collect(), [1, d]).unwrap(),
            dev,
            DType::F16,
        );
        let dx = f32_v(
            x0.layer_norm(Some(&Tensor::full([d], 65_524.0f32).to_device(dev).unwrap()), None, 1.0)
                .unwrap()
                .backward_with(&g_ov)
                .unwrap()
                .get(&x0)
                .unwrap(),
        );
        assert!(dx.iter().enumerate().all(|(i, v)| v.is_infinite() && v.is_sign_positive() == (i % 2 == 0)));
        let dx_fin = f32_v(
            x0.layer_norm(Some(&Tensor::full([d], 65_519.0f32).to_device(dev).unwrap()), None, 1.0)
                .unwrap()
                .backward_with(&g_ov)
                .unwrap()
                .get(&x0)
                .unwrap(),
        );
        assert!(dx_fin.iter().all(|v| v.is_finite() && (v.abs() - 65_504.0).abs() < 1.0));
    }
    for hw in [3usize, 4] {
        let x_gn = to_dev(&Tensor::ones([1, 2, 1, hw]), dev, DType::F16);
        let y_ov = f32_v(
            &x_gn
                .group_norm(
                    1,
                    None,
                    Some(
                        &Tensor::from_slice(&[65_520.0f32, -65_520.0], [2]).unwrap().to_device(dev).unwrap(),
                    ),
                    1.0,
                )
                .unwrap(),
        );
        assert!(
            y_ov[..hw].iter().all(|v| *v == f32::INFINITY)
                && y_ov[hw..].iter().all(|v| *v == f32::NEG_INFINITY)
        );
        let y_fin = f32_v(
            &x_gn
                .group_norm(
                    1,
                    None,
                    Some(
                        &Tensor::from_slice(&[65_519.0f32, -65_519.0], [2]).unwrap().to_device(dev).unwrap(),
                    ),
                    1.0,
                )
                .unwrap(),
        );
        assert!(y_fin.iter().all(|v| v.is_finite() && (v.abs() - 65_504.0).abs() < 1.0));
        let y_nan = f32_v(
            &x_gn
                .group_norm(
                    1,
                    None,
                    Some(&Tensor::from_slice(&[f32::NAN, 1.0], [2]).unwrap().to_device(dev).unwrap()),
                    1.0,
                )
                .unwrap(),
        );
        assert!(y_nan[..hw].iter().all(|v| v.is_nan()) && y_nan[hw..].iter().all(|v| (v - 1.0).abs() < 1e-2));
    }
    let y_rms = f32_v(
        &to_dev(&Tensor::ones([1, 4]), dev, DType::F16)
            .rms_norm(
                Some(
                    &Tensor::from_slice(&[65_520.0f32, -65_520.0, 65_519.0, -65_519.0], [4])
                        .unwrap()
                        .to_device(dev)
                        .unwrap(),
                ),
                0.0,
            )
            .unwrap(),
    );
    assert!(
        y_rms[0] == f32::INFINITY
            && y_rms[1] == f32::NEG_INFINITY
            && (y_rms[2] - 65_504.0).abs() < 1.0
            && (y_rms[3] + 65_504.0).abs() < 1.0
    );
    for d in [3usize, 4] {
        let mut wv = vec![1.0f32; d];
        wv[0] = f32::NAN;
        let y_nan = f32_v(
            &to_dev(&Tensor::ones([1, d]), dev, DType::F16)
                .rms_norm(Some(&Tensor::from_vec(wv, [d]).unwrap().to_device(dev).unwrap()), 0.0)
                .unwrap(),
        );
        assert!(y_nan[0].is_nan() && y_nan[1..].iter().all(|v| (v - 1.0).abs() < 1e-2));
    }

    // 6. Dispatch trace: zero `cast` dispatches and frozen-`x` skips `gn_bwd_dx`.
    let (gn_x, gn_w, gn_b) = (
        lift(&randn(&[2, 16, 8, 8], 1270), dev, DType::F16),
        lift(&randn(&[16], 1271), dev, DType::F32),
        lift(&randn(&[16], 1272), dev, DType::F32),
    );
    let gn_g = gn_x.detach();
    assert_eq!(
        trace_with(&ctx, || gn_x
            .group_norm(4, Some(&gn_w), Some(&gn_b), 1e-5)
            .unwrap()
            .backward_with(&gn_g)
            .unwrap())
        .1,
        vec!["gn_fwd", "gn_bwd_dx", "gn_bwd_dwb"]
    );
    let (gn_x_frozen, gn_b_only) = (gn_x.detach(), lift(&randn(&[16], 1276), dev, DType::F32));
    let (gr_b_only, b_only_ops) = trace_with(&ctx, || {
        gn_x_frozen.group_norm(4, None, Some(&gn_b_only), 1e-5).unwrap().backward_with(&gn_g).unwrap()
    });
    assert_eq!(b_only_ops, vec!["gn_fwd", "gn_bwd_param"]);
    assert!(gr_b_only.get(&gn_x_frozen).is_none());
    assert_close_t(
        gr_b_only.get(&gn_b_only).unwrap(),
        &gn_g.to_dtype(DType::F32).unwrap().sum([0, 2, 3], false).unwrap(),
        5e-3,
        1e-3,
        "gn frozen-x db",
    );

    let (ln_x, ln_w, ln_b) = (
        lift(&randn(&[8, 32], 1273), dev, DType::F16),
        lift(&randn(&[32], 1274), dev, DType::F32),
        lift(&randn(&[32], 1275), dev, DType::F32),
    );
    let ln_g = ln_x.detach();
    assert_eq!(
        trace_with(&ctx, || ln_x
            .layer_norm(Some(&ln_w), Some(&ln_b), 1e-5)
            .unwrap()
            .backward_with(&ln_g)
            .unwrap())
        .1,
        vec!["norm_fwd", "norm_bwd_dx", "norm_bwd_dwb"]
    );
    assert_eq!(
        trace_with(&ctx, || ln_x.rms_norm(Some(&ln_w), 1e-5).unwrap().backward_with(&ln_g).unwrap()).1,
        vec!["norm_fwd", "norm_bwd_dx", "norm_bwd_param"]
    );
    assert!(ctx.kernels_without_registry().is_empty(), "{:?}", ctx.kernels_without_registry());
}

#[test]
fn group_norm_spatial_split_portable_and_subgroups() {
    let Some((ctx, dev)) = alloc_private_dev() else { return };
    let (shape, c, g) = ([1usize, 16, 64, 64], 16usize, 4usize);
    let (x, w, b, go) = (
        randn(&shape, 1401),
        randn(&[c], 1402).add_scalar(1.0).unwrap(),
        randn(&[c], 1403),
        randn(&shape, 1406),
    );
    let (fs, fb) =
        (randn(&[1, c], 1404).mul_scalar(0.25).unwrap(), randn(&[1, c], 1405).mul_scalar(0.25).unwrap());
    let (n_el, gl) = (shape.iter().product::<usize>(), shape.iter().product::<usize>() / g);
    let x_mix = Tensor::from_vec(
        (0..n_el)
            .map(|i| {
                let m = if (i % gl) < gl / 2 { 1e13f32 } else { 1.01e13f32 };
                if i % 2 == 0 { m } else { -m }
            })
            .collect(),
        shape,
    )
    .unwrap();

    let run = |d, dt, xi: &Tensor, go_in: &Tensor, act, film: bool, aff: bool| {
        let xg = lift(xi, d, dt);
        let (wg, bg) = (aff.then(|| lift(&w, d, dt)), aff.then(|| lift(&b, d, dt)));
        let (fsg, fbg) = (film.then(|| lift(&fs, d, dt)), film.then(|| lift(&fb, d, dt)));
        let y = if film {
            xg.group_norm_film_act(g, wg.as_ref(), bg.as_ref(), fsg.as_ref(), fbg.as_ref(), 1e-5, act)
                .unwrap()
        } else {
            xg.group_norm_act(g, wg.as_ref(), bg.as_ref(), 1e-5, act).unwrap()
        };
        let dx = y.backward_with(&to_dev(go_in, d, dt)).unwrap().get(&xg).unwrap().clone();
        (y, dx)
    };

    let f32_cases = [
        (NormAct::None, false, "gn_apply_split", "gn_bwd_dx_part", "gn_bwd_dx_apply"),
        (NormAct::Gelu, false, "gn_apply_split", "gn_act_bwd_dx_part", "gn_act_bwd_dx_apply"),
        (NormAct::Silu, true, "gn_film_apply_split", "gn_film_bwd_dx_part", "gn_film_bwd_dx_apply"),
        (NormAct::Gelu, true, "gn_film_apply_split", "gn_film_bwd_dx_part", "gn_film_bwd_dx_apply"),
    ];
    let f32_refs: Vec<_> = f32_cases
        .iter()
        .map(|&(act, film, ..)| run(folo_core::Device::Cpu, DType::F32, &x, &go, act, film, true))
        .collect();
    let (yc_mix, dxc_mix) = run(folo_core::Device::Cpu, DType::F32, &x_mix, &go, NormAct::None, false, false);
    let f16_data = ctx.caps().shader_f16.then(|| {
        let (xq, goq) = (f16_round(&x), f16_round(&go));
        let r0 = run(folo_core::Device::Cpu, DType::F32, &xq, &goq, NormAct::None, false, false);
        let r1 = run(folo_core::Device::Cpu, DType::F32, &xq, &goq, NormAct::Silu, true, true);
        (xq, goq, r0, r1)
    });

    for portable in [false, true] {
        let _fg = force_no_subgroups(portable);
        for (&(act, film, wa, wp, wd), (yc, dxc)) in f32_cases.iter().zip(&f32_refs) {
            let ((yg, dxg), ops) = trace_with(&ctx, || run(dev, DType::F32, &x, &go, act, film, true));
            for req in ["gn_stats_part", wa, wp, wd] {
                assert!(ops.contains(&req));
            }
            assert_close_t(&yg, yc, 5e-4, 5e-4, "split f32 fwd");
            assert_close_t(&dxg, dxc, 5e-4, 5e-4, "split f32 dx");
        }
        let ((ym, dxm), ops_m) =
            trace_with(&ctx, || run(dev, DType::F32, &x_mix, &go, NormAct::None, false, false));
        assert!(ops_m.contains(&"gn_stats_part") && ops_m.contains(&"gn_apply_split"));
        assert_close_t(&ym, &yc_mix, 1e-4, 1e-4, "split mix1e13 fwd");
        assert_close_t(&dxm, &dxc_mix, 1e-17, 1e-4, "split mix1e13 dx");

        if let Some((xq, goq, (yc0, dxc0), (yc1, dxc1))) = &f16_data {
            for (act, film, aff, yc, dxc) in
                [(NormAct::None, false, false, yc0, dxc0), (NormAct::Silu, true, true, yc1, dxc1)]
            {
                let ((yg, dxg), ops) = trace_with(&ctx, || run(dev, DType::F16, xq, goq, act, film, aff));
                assert!(
                    ops.contains(&"gn_stats_part") && (yg.dtype(), dxg.dtype()) == (DType::F16, DType::F16)
                );
                assert_close_t(&yg.to_dtype(DType::F32).unwrap(), yc, 2e-2, 2e-2, "split f16 fwd");
                assert_close_t(&dxg.to_dtype(DType::F32).unwrap(), dxc, 4e-2, 3e-2, "split f16 dx");
            }
        }
    }
    assert!(ctx.kernels_without_registry().is_empty(), "{:?}", ctx.kernels_without_registry());
}
