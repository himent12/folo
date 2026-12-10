//! Fused GPU `GroupNorm` parity, edge-case, F16/AMP, validation, and dispatch-trace tests against CPU.

use folo_core::{DType, NormAct, Tensor};

use super::fixtures::{assert_close_t, check, check_one, dev, f16_round, force_no_subgroups, randn};
use crate::tests::{alloc_private_dev, trace_with};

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
    let mut min_pos_vals = vec![0.0f32; 64];
    min_pos_vals[0] = f32::MIN_POSITIVE;
    min_pos_vals[1] = -f32::MIN_POSITIVE;
    let mut g_first = vec![0.0f32; 64];
    g_first[0] = 1.0;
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
        // Huge asymmetric inputs where `x - mean` would overflow F32 (`3e38 - 1.5e38` vs `-3e38 - 1.5e38`).
        let asym = Tensor::from_slice(&[3e38f32, 3e38, -3e38, 3e38], [1, 1, 1, 4])
            .unwrap()
            .to_device(dev)
            .unwrap()
            .detach()
            .requires_grad_();
        let w_asym = Tensor::ones([1]).to_device(dev).unwrap().detach().requires_grad_();
        let g_asym =
            Tensor::from_slice(&[1.0f32, 0.0, 0.0, 0.0], [1, 1, 1, 4]).unwrap().to_device(dev).unwrap();
        let y_asym = asym.group_norm(1, Some(&w_asym), None, 0.0).unwrap();
        let y_asym_v = y_asym.to_vec::<f32>().unwrap();
        let inv_s3 = 1.0f32 / 3.0f32.sqrt();
        for (got, want) in y_asym_v.iter().zip([inv_s3, inv_s3, -3.0 * inv_s3, inv_s3]) {
            assert!((got - want).abs() < 1e-5, "gn asym fwd p={portable}: {y_asym_v:?}");
        }
        let gr_asym = y_asym.backward_with(&g_asym).unwrap();
        let dw_asym = gr_asym.get(&w_asym).unwrap().to_vec::<f32>().unwrap()[0];
        assert!((dw_asym - inv_s3).abs() < 1e-5, "gn asym dw p={portable}: {dw_asym}");
        assert!(gr_asym.get(&asym).unwrap().to_vec::<f32>().unwrap().iter().all(|v| v.is_finite()));

        // LayerNorm forward also avoids premature `x - mean` overflow on `[3e38, 3e38, -3e38, 3e38]`.
        let ln_asym = Tensor::from_slice(&[3e38f32, 3e38, -3e38, 3e38], [1, 4])
            .unwrap()
            .to_device(dev)
            .unwrap()
            .layer_norm(None, None, 0.0)
            .unwrap()
            .to_vec::<f32>()
            .unwrap();
        for (got, want) in ln_asym.iter().zip([inv_s3, inv_s3, -3.0 * inv_s3, inv_s3]) {
            assert!((got - want).abs() < 1e-5, "ln asym fwd p={portable}: {ln_asym:?}");
        }

        // Tiny sub-rstd input (`[+MIN_POSITIVE, -MIN_POSITIVE, 0*62]`, `eps = 0`) where `1/std` overflows F32:
        // forward `y` and backward `dweight` (~sqrt(32)) and `dx` must remain finite and accurate.
        let x_min = Tensor::from_vec(min_pos_vals.clone(), [1, 1, 1, 64])
            .unwrap()
            .to_device(dev)
            .unwrap()
            .detach()
            .requires_grad_();
        let w_min = Tensor::ones([1]).to_device(dev).unwrap().detach().requires_grad_();
        let g_min = Tensor::from_vec(g_first.clone(), [1, 1, 1, 64]).unwrap().to_device(dev).unwrap();
        let y_min = x_min.group_norm(1, Some(&w_min), None, 0.0).unwrap();
        let y_min_v = y_min.to_vec::<f32>().unwrap();
        let s32 = 32.0f32.sqrt();
        assert!((y_min_v[0] - s32).abs() < 1e-4 && (y_min_v[1] + s32).abs() < 1e-4, "{:?}", &y_min_v[..4]);
        assert!(y_min_v[2..].iter().all(|&v| v == 0.0));
        let gr_min = y_min.backward_with(&g_min).unwrap();
        let dw_min = gr_min.get(&w_min).unwrap().to_vec::<f32>().unwrap()[0];
        assert!((dw_min - s32).abs() < 1e-4, "gn min_pos dw p={portable}: {dw_min}");
        assert!(gr_min.get(&x_min).unwrap().to_vec::<f32>().unwrap().iter().all(|v| v.is_finite()));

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

        // Scaled forward with finite normal combined `rstd` (`x = ±2e18`, `g = ±1e38`, `eps = 0`) must not
        // overflow intermediate `d * rstd_scaled` before applying `scale = 2^-64`.
        let x_2e18_v: Vec<f32> = (0..128).map(|i| if i < 64 { 2e18 } else { -2e18 }).collect();
        let mut g_1e38_v = vec![0.0f32; 128];
        g_1e38_v[0] = 1e38;
        g_1e38_v[1] = -1e38;
        let x_2e18 = Tensor::from_vec(x_2e18_v, [1, 1, 1, 128])
            .unwrap()
            .to_device(dev)
            .unwrap()
            .detach()
            .requires_grad_();
        let g_1e38 = Tensor::from_vec(g_1e38_v, [1, 1, 1, 128]).unwrap().to_device(dev).unwrap();
        let dx_2e18 = x_2e18
            .group_norm(1, None, None, 0.0)
            .unwrap()
            .backward_with(&g_1e38)
            .unwrap()
            .get(&x_2e18)
            .unwrap()
            .to_vec::<f32>()
            .unwrap();
        assert!((dx_2e18[0] - 5e19).abs() < 1e15 && (dx_2e18[1] + 5e19).abs() < 1e15, "{:?}", &dx_2e18[..4]);
        assert!(dx_2e18[2..].iter().all(|&v| v == 0.0), "{:?}", &dx_2e18[..8]);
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

    // 5. Direct GpuBackend and raw kernel validation (including empty-batch device checks, invalid eps, and unaligned F16 buffers).
    let Some(ctx) = crate::tests::ctx() else { return };
    let backend = crate::GpuBackend::new(ctx.clone(), Device::Gpu(0));
    let (f32_s, u32_s) = (
        backend.full(Device::Gpu(0), DType::F32, 16, 1.0).unwrap(),
        backend.full(Device::Gpu(0), DType::U32, 16, 1.0).unwrap(),
    );
    let cpu_empty = folo_core::Storage::Cpu(folo_core::CpuStorage::F32(Vec::new()));
    let l4d = Layout::contiguous(Shape::from([1, 4, 2, 2]));
    let l4d_empty = Layout::contiguous(Shape::from([0, 4, 2, 2]));
    let l2d_empty = Layout::contiguous(Shape::from([0, 4]));
    let l3d = Layout::contiguous(Shape::from([1, 4, 4]));
    let l_oob = Layout::new(Shape::from([1, 4, 2, 2]), vec![16, 4, 2, 1].into(), 4);
    let l_stat = Layout::contiguous(Shape::from([2, 3]));
    let l_bad_stat = Layout::contiguous(Shape::from([2, 2]));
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
        backend.group_norm(View::new(&cpu_empty, &l4d_empty), 2, None, None, 1e-5).is_err(),
        backend.layer_norm(View::new(&cpu_empty, &l2d_empty), None, None, 1e-5).is_err(),
        backend.rms_norm(View::new(&cpu_empty, &l2d_empty), None, 1e-5).is_err(),
        backend.group_norm_backward(x, x_u32, 2, Some(w_ok), st, true, true, true).is_err(),
        backend.group_norm_backward(x, x_3d, 2, Some(w_ok), st, true, true, true).is_err(),
        backend.group_norm_backward(x, x, 2, Some(w_ok), bad_st, true, true, true).is_err(),
    ] {
        assert!(err);
    }

    // Raw kernel validation: invalid eps and unaligned 6-byte F16 storage buffers fail cleanly before dispatch.
    let ok_f32 = ctx.alloc(64).unwrap();
    for bad_eps in [-1.0f32, f32::NAN, f32::INFINITY] {
        assert!(
            crate::kernels::group_norm::group_norm_forward_typed(
                &ctx,
                ok_f32.raw(),
                None,
                None,
                ok_f32.raw(),
                ok_f32.raw(),
                1,
                4,
                4,
                2,
                bad_eps,
                crate::DType::F32,
            )
            .is_err()
        );
        assert!(
            crate::kernels::layer_norm::layer_norm_forward_typed(
                &ctx,
                ok_f32.raw(),
                None,
                None,
                ok_f32.raw(),
                ok_f32.raw(),
                ok_f32.raw(),
                2,
                4,
                bad_eps,
                crate::DType::F32,
            )
            .is_err()
        );
        assert!(
            crate::kernels::layer_norm::rms_norm_forward_typed(
                &ctx,
                ok_f32.raw(),
                None,
                ok_f32.raw(),
                ok_f32.raw(),
                2,
                4,
                bad_eps,
                crate::DType::F32,
            )
            .is_err()
        );
    }
    if ctx.caps().shader_f16 {
        let odd6 = ctx.device().unwrap().create_buffer(&wgpu::BufferDescriptor {
            label: Some("odd6_f16"),
            size: 6,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        assert!(
            crate::kernels::group_norm::group_norm_forward_typed(
                &ctx,
                ok_f32.raw(),
                Some((&odd6, crate::DType::F16)),
                None,
                ok_f32.raw(),
                ok_f32.raw(),
                1,
                3,
                1,
                1,
                1e-5,
                crate::DType::F16,
            )
            .is_err()
        );
        assert!(
            crate::kernels::group_norm::group_norm_backward_typed(
                &ctx,
                ok_f32.raw(),
                ok_f32.raw(),
                Some((&odd6, crate::DType::F16)),
                ok_f32.raw(),
                Some(ok_f32.raw()),
                None,
                None,
                1,
                3,
                1,
                1,
                crate::DType::F16,
            )
            .is_err()
        );
        assert!(
            crate::kernels::layer_norm::layer_norm_forward_typed(
                &ctx,
                &odd6,
                None,
                None,
                ok_f32.raw(),
                ok_f32.raw(),
                ok_f32.raw(),
                1,
                3,
                1e-5,
                crate::DType::F16,
            )
            .is_err()
        );
        assert!(
            crate::kernels::layer_norm::rms_norm_forward_typed(
                &ctx,
                ok_f32.raw(),
                Some((&odd6, crate::DType::F16)),
                ok_f32.raw(),
                ok_f32.raw(),
                1,
                3,
                1e-5,
                crate::DType::F16,
            )
            .is_err()
        );
        assert!(
            crate::kernels::layer_norm::layer_norm_backward_typed(
                &ctx,
                ok_f32.raw(),
                ok_f32.raw(),
                Some((&odd6, crate::DType::F16)),
                ok_f32.raw(),
                ok_f32.raw(),
                ok_f32.raw(),
                None,
                None,
                1,
                3,
                crate::DType::F16,
            )
            .is_err()
        );
        assert!(
            crate::kernels::layer_norm::rms_norm_backward_typed(
                &ctx,
                ok_f32.raw(),
                ok_f32.raw(),
                Some((&odd6, crate::DType::F16)),
                ok_f32.raw(),
                ok_f32.raw(),
                None,
                1,
                3,
                crate::DType::F16,
            )
            .is_err()
        );
    }
    // Raw STORAGE-only buffers (without COPY_DST) work for empty-batch backward (`n == 0`) on both GroupNorm and LayerNorm.
    {
        let storage_only = |size: u64| {
            ctx.device().unwrap().create_buffer(&wgpu::BufferDescriptor {
                label: Some("storage_only"),
                size,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            })
        };
        let dw_ro = storage_only(16);
        let db_ro = storage_only(16);
        crate::kernels::group_norm::group_norm_backward_typed(
            &ctx,
            ok_f32.raw(),
            ok_f32.raw(),
            None,
            ok_f32.raw(),
            Some(ok_f32.raw()),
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
            ok_f32.raw(),
            ok_f32.raw(),
            None,
            ok_f32.raw(),
            ok_f32.raw(),
            ok_f32.raw(),
            Some(&dw_ro),
            Some(&db_ro),
            0,
            4,
            crate::DType::F32,
        )
        .unwrap();
        ctx.sync().unwrap();
    }
}

#[test]
fn group_norm_and_norm_f16_amp_all_paths_and_zero_cast_trace() {
    let Some((ctx, dev)) = alloc_private_dev() else { return };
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

    // 3. Mixed param dtypes (F16 weight + F32 bias, F32 weight + F16 bias, and all-F16) numerical parity across all 3 vec tiers.
    for &(shape, g) in &[([2usize, 8, 4, 4], 4usize), ([2, 8, 1, 3], 2), ([2, 6, 3, 5], 3)] {
        let c = shape[1];
        let x_q = f16_round(&randn(&shape, 1260 + c as u64));
        let (w_q, b_q) =
            (f16_round(&randn(&[c], 1261).add_scalar(1.0).unwrap()), f16_round(&randn(&[c], 1262)));
        let gu_q = f16_round(&randn(&shape, 1263));
        let (x32, wr, br) = (lift(&x_q, DType::F32), lift(&w_q, DType::F32), lift(&b_q, DType::F32));
        let y32 = x32.group_norm(g, Some(&wr), Some(&br), 1e-5).unwrap();
        let g32 = y32.backward_with(&gu_q.to_device(dev).unwrap()).unwrap();
        let gu = gu_q.to_device(dev).unwrap().to_dtype(DType::F16).unwrap();
        for (w_dt, b_dt) in [(DType::F16, DType::F16), (DType::F16, DType::F32), (DType::F32, DType::F16)] {
            let (xa, wa, ba) = (lift(&x_q, DType::F16), lift(&w_q, w_dt), lift(&b_q, b_dt));
            let ya = xa.group_norm(g, Some(&wa), Some(&ba), 1e-5).unwrap();
            assert_eq!(ya.dtype(), DType::F16);
            assert_close_t(
                &f32_t(&ya),
                &y32,
                4e-3,
                4e-3,
                &format!("gn mixed-p {shape:?} {w_dt:?}/{b_dt:?} y"),
            );
            let ga = ya.backward_with(&gu).unwrap();
            let (dx, dw, db) = (ga.get(&xa).unwrap(), ga.get(&wa).unwrap(), ga.get(&ba).unwrap());
            assert_eq!((dx.dtype(), dw.dtype(), db.dtype()), (DType::F16, w_dt, b_dt));
            assert_close_t(&f32_t(dx), g32.get(&x32).unwrap(), 8e-3, 6e-3, "gn mixed-p dx");
            let dw_ref = if w_dt == DType::F16 {
                f16_round(g32.get(&wr).unwrap())
            } else {
                g32.get(&wr).unwrap().clone()
            };
            let db_ref = if b_dt == DType::F16 {
                f16_round(g32.get(&br).unwrap())
            } else {
                g32.get(&br).unwrap().clone()
            };
            assert_close_t(&f32_t(dw), &dw_ref, 2e-2, 6e-3, "gn mixed-p dw");
            assert_close_t(&f32_t(db), &db_ref, 2e-2, 6e-3, "gn mixed-p db");
        }
    }

    // 4. F32 upstream gradient seed (70_000.0 > f16::MAX) on F16 norm output is preserved without narrowing.
    {
        let (x_ln, w_ln, b_ln) = (
            lift(&f16_round(&randn(&[2, 4], 1280)), DType::F16),
            lift(&randn(&[4], 1281).add_scalar(1.0).unwrap(), DType::F32),
            lift(&randn(&[4], 1282), DType::F32),
        );
        let seed_2d = Tensor::full([2, 4], 70_000.0f32).to_device(dev).unwrap();
        let gr_ln = x_ln.layer_norm(Some(&w_ln), Some(&b_ln), 1e-5).unwrap().backward_with(&seed_2d).unwrap();
        assert!(
            gr_ln.get(&b_ln).unwrap().to_vec::<f32>().unwrap().iter().all(|v| (v - 140_000.0).abs() < 1e-1)
        );

        let x_rms =
            lift(&f16_round(&randn(&[2, 4], 1283).abs().unwrap().add_scalar(0.5).unwrap()), DType::F16);
        let w_rms = lift(&randn(&[4], 1284).add_scalar(1.0).unwrap(), DType::F32);
        let gr_rms = x_rms.rms_norm(Some(&w_rms), 1e-5).unwrap().backward_with(&seed_2d).unwrap();
        assert!(
            gr_rms
                .get(&w_rms)
                .unwrap()
                .to_vec::<f32>()
                .unwrap()
                .iter()
                .all(|v| v.is_finite() && *v > 70_000.0)
        );

        let (x_gn, w_gn, b_gn) = (
            lift(&f16_round(&randn(&[2, 4, 2, 2], 1285)), DType::F16),
            lift(&randn(&[4], 1286).add_scalar(1.0).unwrap(), DType::F32),
            lift(&randn(&[4], 1287), DType::F32),
        );
        let seed_4d = Tensor::full([2, 4, 2, 2], 70_000.0f32).to_device(dev).unwrap();
        let gr_gn =
            x_gn.group_norm(2, Some(&w_gn), Some(&b_gn), 1e-5).unwrap().backward_with(&seed_4d).unwrap();
        // 2 * 2 * 2 = 8 elements per channel -> db = 560_000.0.
        assert!(
            gr_gn.get(&b_gn).unwrap().to_vec::<f32>().unwrap().iter().all(|v| (v - 560_000.0).abs() < 1.0)
        );
    }

    // 5. IEEE-754 RNE F16 overflow threshold (|v| >= 65520 -> ±Inf, 65519 -> finite 65504) on scalar & vec4
    //    for both forward `y` and backward `dx` so AMP non-finite checks never miss overflow.
    {
        // Exact AMP dx overflow regression: x=[0,0], w=[65524,65524], eps=1, g=[1,-1] -> dx=[+Inf,-Inf] (scalar & vec4).
        for d in [2usize, 4usize] {
            let x0 = lift(&Tensor::zeros([1, d]), DType::F16);
            let w_ov = Tensor::full([d], 65_524.0f32).to_device(dev).unwrap();
            let g_vals: Vec<f32> = (0..d).map(|i| if i % 2 == 0 { 1.0 } else { -1.0 }).collect();
            let g_ov = Tensor::from_vec(g_vals, [1, d])
                .unwrap()
                .to_device(dev)
                .unwrap()
                .to_dtype(DType::F16)
                .unwrap();
            let dx = x0
                .layer_norm(Some(&w_ov), None, 1.0)
                .unwrap()
                .backward_with(&g_ov)
                .unwrap()
                .get(&x0)
                .unwrap()
                .to_dtype(DType::F32)
                .unwrap()
                .to_vec::<f32>()
                .unwrap();
            for (i, &v) in dx.iter().enumerate() {
                let want_pos = i % 2 == 0;
                assert!(v.is_infinite() && v.is_sign_positive() == want_pos, "ln dx overflow d={d}: {dx:?}");
            }
            // Below threshold (65519.0) rounds to finite ±65504.0.
            let w_fin = Tensor::full([d], 65_519.0f32).to_device(dev).unwrap();
            let dx_fin = x0
                .layer_norm(Some(&w_fin), None, 1.0)
                .unwrap()
                .backward_with(&g_ov)
                .unwrap()
                .get(&x0)
                .unwrap()
                .to_dtype(DType::F32)
                .unwrap()
                .to_vec::<f32>()
                .unwrap();
            assert!(dx_fin.iter().all(|v| v.is_finite() && (v.abs() - 65_504.0).abs() < 1.0), "{dx_fin:?}");
        }
        // Forward y overflow at 65520.0 vs finite at 65519.0 on GroupNorm (scalar hw=3 & HW_VEC4 hw=4) and RMSNorm.
        for hw in [3usize, 4usize] {
            let x_gn = Tensor::ones([1, 2, 1, hw]).to_device(dev).unwrap().to_dtype(DType::F16).unwrap();
            let b_ov = Tensor::from_slice(&[65_520.0f32, -65_520.0], [2]).unwrap().to_device(dev).unwrap();
            let y_ov = x_gn
                .group_norm(1, None, Some(&b_ov), 1.0)
                .unwrap()
                .to_dtype(DType::F32)
                .unwrap()
                .to_vec::<f32>()
                .unwrap();
            assert!(y_ov[..hw].iter().all(|v| v.is_infinite() && v.is_sign_positive()), "{y_ov:?}");
            assert!(y_ov[hw..].iter().all(|v| v.is_infinite() && v.is_sign_negative()), "{y_ov:?}");
            let b_fin = Tensor::from_slice(&[65_519.0f32, -65_519.0], [2]).unwrap().to_device(dev).unwrap();
            let y_fin = x_gn
                .group_norm(1, None, Some(&b_fin), 1.0)
                .unwrap()
                .to_dtype(DType::F32)
                .unwrap()
                .to_vec::<f32>()
                .unwrap();
            assert!(y_fin.iter().all(|v| v.is_finite() && (v.abs() - 65_504.0).abs() < 1.0), "{y_fin:?}");
        }
        let x_rms = Tensor::ones([1, 4]).to_device(dev).unwrap().to_dtype(DType::F16).unwrap();
        let w_rms_ov = Tensor::from_slice(&[65_520.0f32, -65_520.0, 65_519.0, -65_519.0], [4])
            .unwrap()
            .to_device(dev)
            .unwrap();
        let y_rms = x_rms
            .rms_norm(Some(&w_rms_ov), 0.0)
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap()
            .to_vec::<f32>()
            .unwrap();
        assert!(y_rms[0] == f32::INFINITY && y_rms[1] == f32::NEG_INFINITY, "{y_rms:?}");
        assert!((y_rms[2] - 65_504.0).abs() < 1.0 && (y_rms[3] + 65_504.0).abs() < 1.0, "{y_rms:?}");

        // F16 NaN preservation on both scalar (`d = 3`, `hw = 3`) and vec4 (`d = 4`, `hw = 4`) stores.
        for d in [3usize, 4usize] {
            let x_nan = Tensor::ones([1, d]).to_device(dev).unwrap().to_dtype(DType::F16).unwrap();
            let mut w_nan_v = vec![1.0f32; d];
            w_nan_v[0] = f32::NAN;
            let w_nan = Tensor::from_vec(w_nan_v, [d]).unwrap().to_device(dev).unwrap();
            let y_nan = x_nan
                .rms_norm(Some(&w_nan), 0.0)
                .unwrap()
                .to_dtype(DType::F32)
                .unwrap()
                .to_vec::<f32>()
                .unwrap();
            assert!(y_nan[0].is_nan(), "rms f16 nan d={d}: {y_nan:?}");
            assert!(y_nan[1..].iter().all(|v| (v - 1.0).abs() < 1e-2), "rms f16 nan d={d}: {y_nan:?}");
        }
        for hw in [3usize, 4usize] {
            let x_gn = Tensor::ones([1, 2, 1, hw]).to_device(dev).unwrap().to_dtype(DType::F16).unwrap();
            let b_nan = Tensor::from_slice(&[f32::NAN, 1.0], [2]).unwrap().to_device(dev).unwrap();
            let y_nan = x_gn
                .group_norm(1, None, Some(&b_nan), 1.0)
                .unwrap()
                .to_dtype(DType::F32)
                .unwrap()
                .to_vec::<f32>()
                .unwrap();
            assert!(y_nan[..hw].iter().all(|v| v.is_nan()), "gn f16 nan hw={hw}: {y_nan:?}");
            assert!(y_nan[hw..].iter().all(|v| (v - 1.0).abs() < 1e-2), "gn f16 nan hw={hw}: {y_nan:?}");
        }
    }

    // 6. Dispatch trace: mixed-AMP F16 GroupNorm, LayerNorm, and RMSNorm emit zero `cast` dispatches,
    //    and frozen-`x` affine-only GroupNorm skips `gn_bwd_dx`.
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

    let gn_x_frozen = gn_x.detach();
    let gn_b_only = lift(&randn(&[16], 1276), DType::F32);
    let (gr_b_only, b_only_ops) = trace_with(&ctx, || {
        gn_x_frozen.group_norm(4, None, Some(&gn_b_only), 1e-5).unwrap().backward_with(&gn_g).unwrap()
    });
    assert_eq!(b_only_ops, vec!["gn_fwd", "gn_bwd_param"]);
    assert!(gr_b_only.get(&gn_x_frozen).is_none());
    let db_ref = gn_g.to_dtype(DType::F32).unwrap().sum([0, 2, 3], false).unwrap();
    assert_close_t(gr_b_only.get(&gn_b_only).unwrap(), &db_ref, 5e-3, 1e-3, "gn frozen-x db");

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

    // Mixed-scale 1e13 (sh=0) / 1.01e13 (sh=-64) per group exercises `rescale_loop` on both paths.
    let n_el = shape.iter().product::<usize>();
    let gl = n_el / g;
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

    let run = |d: folo_core::Device,
               dt: DType,
               xi: &Tensor,
               go_in: &Tensor,
               act: NormAct,
               film: bool,
               aff: bool| {
        let lift = |t: &Tensor| t.to_device(d).unwrap().to_dtype(dt).unwrap().detach().requires_grad_();
        let xg = lift(xi);
        let (wg, bg) = (aff.then(|| lift(&w)), aff.then(|| lift(&b)));
        let (fsg, fbg) = (film.then(|| lift(&fs)), film.then(|| lift(&fb)));
        let y = if film {
            xg.group_norm_film_act(g, wg.as_ref(), bg.as_ref(), fsg.as_ref(), fbg.as_ref(), 1e-5, act)
                .unwrap()
        } else {
            xg.group_norm_act(g, wg.as_ref(), bg.as_ref(), 1e-5, act).unwrap()
        };
        let go_d = go_in.to_device(d).unwrap().to_dtype(dt).unwrap();
        let dx = y.backward_with(&go_d).unwrap().get(&xg).unwrap().clone();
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
                assert!(ops.contains(&req), "p={portable} {act:?} film={film}: missing {req} in {ops:?}");
            }
            assert_close_t(&yg, yc, 5e-4, 5e-4, &format!("split f32 fwd p={portable} {act:?} film={film}"));
            assert_close_t(&dxg, dxc, 5e-4, 5e-4, &format!("split f32 dx p={portable} {act:?} film={film}"));
        }
        let ((ym, dxm), ops_m) =
            trace_with(&ctx, || run(dev, DType::F32, &x_mix, &go, NormAct::None, false, false));
        assert!(ops_m.contains(&"gn_stats_part") && ops_m.contains(&"gn_apply_split"), "{ops_m:?}");
        assert_close_t(&ym, &yc_mix, 1e-4, 1e-4, &format!("split mix1e13 fwd p={portable}"));
        assert_close_t(&dxm, &dxc_mix, 1e-17, 1e-4, &format!("split mix1e13 dx p={portable}"));

        if let Some((xq, goq, (yc0, dxc0), (yc1, dxc1))) = &f16_data {
            for (act, film, aff, yc, dxc) in
                [(NormAct::None, false, false, yc0, dxc0), (NormAct::Silu, true, true, yc1, dxc1)]
            {
                let ((yg, dxg), ops) = trace_with(&ctx, || run(dev, DType::F16, xq, goq, act, film, aff));
                assert!(ops.contains(&"gn_stats_part"), "f16 p={portable}: {ops:?}");
                assert_eq!((yg.dtype(), dxg.dtype()), (DType::F16, DType::F16));
                assert_close_t(
                    &yg.to_dtype(DType::F32).unwrap(),
                    yc,
                    2e-2,
                    2e-2,
                    &format!("split f16 fwd p={portable} film={film}"),
                );
                assert_close_t(
                    &dxg.to_dtype(DType::F32).unwrap(),
                    dxc,
                    4e-2,
                    3e-2,
                    &format!("split f16 dx p={portable} film={film}"),
                );
            }
        }
    }
    assert!(ctx.kernels_without_registry().is_empty(), "{:?}", ctx.kernels_without_registry());
}
