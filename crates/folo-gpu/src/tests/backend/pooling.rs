//! Max, average and adaptive pooling and nearest upsampling.

use folo_core::backend::{Backend, Pool2dParams, View};
use folo_core::{DType, Layout, Shape, Tensor, no_grad};

use super::fixtures::{
    FreshCtx, assert_close_t, assert_same, check, check_f16_fwd_bwd, check_one, check_same, cpu_f32, dev,
    f16_dtypes, f16_round, randn,
};

fn p2d(k: [usize; 2], s: [usize; 2], p: [usize; 2]) -> Pool2dParams {
    Pool2dParams { kernel: k, stride: s, padding: p }
}

#[test]
fn pooling_and_upsampling() {
    let dev = dev!();
    let x = randn(&[2, 3, 11, 13], 70);
    for (k, s, p, lbl) in [(3, 2, 1, "k3 s2 p1"), (5, 1, 2, "k5 s1 p2 (SPPF)"), (2, 2, 0, "k2 s2")] {
        check_one(dev, &x, 0.0, 0.0, &format!("max_pool {lbl}"), move |t| t.max_pool2d(k, s, p));
    }
    for (k, s, p, lbl) in [(2, 2, 0, "k2 s2"), (3, 1, 1, "k3 s1 p1")] {
        check_one(dev, &x, 1e-6, 1e-5, &format!("avg_pool {lbl}"), move |t| t.avg_pool2d(k, s, p));
    }
    for hw in [[1usize, 1], [3, 5], [11, 13], [20, 7]] {
        check_one(dev, &x, 1e-6, 1e-5, &format!("adaptive {hw:?}"), move |t| t.adaptive_avg_pool2d(hw));
    }
    let tall = Tensor::ones([1, 1, 65536, 1]).to_device(dev).unwrap();
    assert!(tall.adaptive_avg_pool2d([65536, 1]).unwrap_err().to_string().contains("overflows"));
    assert!(tall.adaptive_avg_pool2d([1, 1]).is_ok());
    check_one(dev, &x, 1e-6, 1e-5, "upsample 2x", |t| t.upsample_nearest2d(2));
    check_one(dev, &x, 1e-6, 1e-5, "upsample 2x3", |t| t.upsample_nearest2d_hw([2, 3]));
    // Huge gradients: each window's share is scaled before summing, so nothing overflows.
    let small = randn(&[1, 1, 3, 3], 71);
    let (cs, gs) = (small.detach().requires_grad_(), small.to_device(dev).unwrap().requires_grad_());
    let big = Tensor::full([1, 1, 3, 3], 1e38);
    assert_close_t(
        gs.avg_pool2d(3, 1, 1)
            .unwrap()
            .backward_with(&big.to_device(dev).unwrap())
            .unwrap()
            .get(&gs)
            .unwrap(),
        cs.avg_pool2d(3, 1, 1).unwrap().backward_with(&big).unwrap().get(&cs).unwrap(),
        0.0,
        1e-6,
        "avg_pool backward of 1e38",
    );
    check_one(dev, &Tensor::ones([1, 1, 4, 4]), 0.0, 0.0, "max_pool ties", |t| t.max_pool2d(2, 1, 0));
    check_one(dev, &x, 0.0, 0.0, "max_pool of transposed", |t| t.transpose(2, 3)?.max_pool2d(3, 2, 1));
}

#[test]
fn max_pool2d_values_inference_parity_and_edges() {
    let dev = dev!();
    let ctx = crate::context_for(dev).unwrap();
    let x = randn(&[2, 3, 11, 13], 72);
    let _g = no_grad();
    let shapes = [
        ("sppf k5 s1 p2", p2d([5, 5], [1, 1], [2, 2])),
        ("k3 s2 p1", p2d([3, 3], [2, 2], [1, 1])),
        ("k2 s2 p0", p2d([2, 2], [2, 2], [0, 0])),
        ("asym k3x2 s1x2 p1x0", p2d([3, 2], [1, 2], [1, 0])),
    ];
    let run_pair =
        |src: &Tensor, dt: DType, f: &dyn Fn(&Tensor) -> folo_core::Result<Tensor>, label: &str| {
            let rounded = src.to_dtype(dt).unwrap();
            let want = f(&cpu_f32(&rounded)).unwrap().to_dtype(dt).unwrap();
            let got = f(&rounded.to_device(dev).unwrap()).unwrap();
            assert_eq!(got.dtype(), dt, "{label}: dtype");
            assert_close_t(&got, &want, 0.0, 0.0, label);
        };

    let (nan, inf, ninf) = (f32::NAN, f32::INFINITY, f32::NEG_INFINITY);
    let special = Tensor::from_slice(
        &[nan, 1.0, 2.0, inf, 1.0, inf, nan, 2.0, ninf, ninf, ninf, ninf, -0.0, -inf, -0.0, ninf],
        [1, 4, 2, 2],
    )
    .unwrap();
    let neg_zero = Tensor::from_slice(&[-0.0, -inf, -0.0, ninf], [1, 1, 2, 2]).unwrap();
    let zero_ties =
        Tensor::from_slice(&[-0.0, 0.0, ninf, ninf, 0.0, -0.0, ninf, ninf], [1, 2, 2, 2]).unwrap();
    let mut grid = vec![-1.0f32; 9];
    grid[4] = nan;
    let center_nan = Tensor::from_slice(&grid, [1, 1, 3, 3]).unwrap();

    for dt in f16_dtypes(dev) {
        for (label, p) in &shapes {
            run_pair(&x, dt, &|t| t.max_pool2d_with(p), &format!("max_pool2d_values {dt:?} {label}"));
        }
        run_pair(&x, dt, &|t| t.transpose(2, 3)?.max_pool2d(5, 1, 2), &format!("values {dt:?} transposed"));
        run_pair(&x, dt, &|t| t.narrow(1, 1, 2)?.max_pool2d(5, 1, 2), &format!("values {dt:?} narrowed"));
        run_pair(
            &Tensor::from_slice(&[-42.0f32], [1, 1, 1, 1]).unwrap(),
            dt,
            &|t| t.max_pool2d(5, 1, 2),
            &format!("values {dt:?} 1x1 k5 p2"),
        );
        for dims in [[0, 3, 8, 8], [2, 0, 8, 8]] {
            let got = Tensor::zeros(dims)
                .to_dtype(dt)
                .unwrap()
                .to_device(dev)
                .unwrap()
                .max_pool2d(5, 1, 2)
                .unwrap();
            assert_eq!((got.dims(), got.dtype()), (&dims[..], dt));
        }
        run_pair(&special, dt, &|t| t.max_pool2d(2, 2, 0), &format!("values {dt:?} special"));
        let zr = neg_zero.to_dtype(dt).unwrap();
        assert_same(
            &zr.to_device(dev).unwrap().max_pool2d(2, 2, 0).unwrap(),
            &cpu_f32(&zr).max_pool2d(2, 2, 0).unwrap().to_dtype(dt).unwrap(),
            &format!("values {dt:?} neg zero bits"),
        );
        run_pair(&zero_ties, dt, &|t| t.max_pool2d(2, 2, 0), &format!("values {dt:?} zero ties"));
        run_pair(&center_nan, dt, &|t| t.max_pool2d(3, 1, 1), &format!("values {dt:?} center nan 3x3"));
    }

    // Fallback when window exceeds `Window2d::check_limits()` (> 65,536).
    let small = Tensor::from_slice(&[1.0f32, 2.0, 3.0, 4.0], [1, 1, 2, 2]).unwrap();
    let huge = p2d([1, 1], [65_537, 1], [0, 0]);
    assert_close_t(
        &small.to_device(dev).unwrap().max_pool2d_with(&huge).unwrap(),
        &small.max_pool2d_with(&huge).unwrap(),
        0.0,
        0.0,
        "max_pool2d_values fallback huge stride",
    );

    // Empty-batch plane with huge spatial dim (> i32::MAX) succeeds without error.
    let dummy = ctx.alloc(16).unwrap();
    let w1 = crate::kernels::pooling::Window2d::square(1, 1, 0);
    assert_eq!(
        crate::kernels::pooling::max_pool2d(
            &ctx,
            dummy.raw(),
            dummy.raw(),
            0,
            i32::MAX as usize + 1,
            1,
            &w1,
            crate::DType::F32
        )
        .unwrap(),
        (i32::MAX as usize + 1, 1)
    );

    // Verify `max_pool2d_values` uses value-only `max_pool2d` and skips allocating the I64 index buffer.
    let f = FreshCtx::new(dev);
    let (shape, layout, src) = f.full(&[1, 512, 20, 20], DType::F32, 1.0);
    let sppf = p2d([5, 5], [1, 1], [2, 2]);
    let before = f.ctx.pool_stats().allocated_bytes;
    let (out, ops) = f.ops(|| f.backend.max_pool2d_values(View::new(&src, &layout), &sppf).unwrap());
    let after_values = f.ctx.pool_stats().allocated_bytes;
    assert_eq!(ops, vec!["max_pool2d"]);
    let i64_bytes = (shape.numel() * 8) as u64;
    assert!(after_values.saturating_sub(before) < i64_bytes);
    drop(out);
    let _both = f.backend.max_pool2d(View::new(&src, &layout), &sppf).unwrap();
    assert!(f.ctx.pool_stats().allocated_bytes - after_values >= i64_bytes);
}

#[test]
fn upsample_2x_vec4_and_native_f16_avg_pool2d() {
    let dev = dev!();
    let has_f16 = folo_core::backend::computes_f16(dev);

    for shape in [[1usize, 1, 1, 2], [2, 8, 20, 20], [1, 4, 7, 14], [2, 3, 5, 7]] {
        let x = randn(&shape, 80 + shape[3] as u64);
        assert_close_t(
            &x.to_device(dev).unwrap().upsample_nearest2d(2).unwrap(),
            &x.upsample_nearest2d(2).unwrap(),
            0.0,
            0.0,
            &format!("upsample 2x f32 fwd exact {shape:?}"),
        );
        check_one(dev, &x, 1e-6, 1e-5, &format!("upsample 2x f32 {shape:?}"), |t| t.upsample_nearest2d(2));
        if has_f16 {
            let want = f16_round(&x).upsample_nearest2d(2).unwrap().to_dtype(DType::F16).unwrap();
            let got = x.to_device(dev).unwrap().to_dtype(DType::F16).unwrap().upsample_nearest2d(2).unwrap();
            assert_eq!(got.dtype(), DType::F16);
            assert_close_t(&got, &want, 0.0, 0.0, &format!("upsample 2x f16 {shape:?}"));
        }
    }
    if has_f16 {
        check_f16_fwd_bwd(
            dev,
            &[randn(&[2, 4, 11, 13], 83)],
            84,
            Some(2e-3),
            &[2e-3],
            "f16 avg_pool2d",
            |v| v[0].avg_pool2d(3, 2, 1),
        );
    }

    let f = FreshCtx::new(dev);
    for (dims, expect) in [([1, 4, 10, 12], "upsample_2x_vec4"), ([1, 4, 10, 11], "upsample")] {
        let (_, l, b) = f.full(&dims, DType::F32, 1.0);
        assert_eq!(
            f.ops(|| f.backend.upsample_nearest2d(View::new(&b, &l), [2, 2]).unwrap()).1,
            vec![expect]
        );
    }
    if has_f16 {
        let (s_in, l_in, b_in) = f.full(&[1, 4, 11, 13], DType::F16, 1.0);
        let p = p2d([3, 3], [2, 2], [1, 1]);
        let (b_out, ops1) = f.ops(|| f.backend.avg_pool2d(View::new(&b_in, &l_in), &p).unwrap());
        assert_eq!(ops1, vec!["pool"]);
        let l_out = Layout::contiguous(Shape::new(&[1, 4, 6, 7]));
        assert_eq!(
            f.ops(|| f.backend.avg_pool2d_backward(View::new(&b_out, &l_out), &s_in, &p).unwrap()).1,
            vec!["pool"]
        );
    }
}

#[test]
fn tiled_max_pool_vec4_2x2_and_gap_fast_paths() {
    let dev = dev!();
    let has_f16 = folo_core::backend::computes_f16(dev);
    let sppf = p2d([5, 5], [1, 1], [2, 2]);
    let p2 = p2d([2, 2], [2, 2], [0, 0]);

    // 1. Multi-tile, partial-tile, and 1x1 stride-1 max_pool2d fwd + bwd.
    for &(shape, p) in &[
        ([2usize, 3, 20, 20], sppf),
        ([1, 4, 35, 37], sppf),
        ([2, 2, 17, 19], p2d([3, 3], [1, 1], [1, 1])),
        ([1, 2, 18, 21], p2d([7, 3], [1, 1], [3, 1])),
        ([1, 2, 1, 1], sppf),
        ([1, 2, 17, 18], p2d([2, 2], [1, 1], [1, 1])),
    ] {
        check_one(
            dev,
            &randn(&shape, 90 + shape[2] as u64),
            0.0,
            0.0,
            &format!("tiled {shape:?} {p:?}"),
            move |t| t.max_pool2d_with(&p),
        );
    }
    if has_f16 {
        check_f16_fwd_bwd(
            dev,
            &[randn(&[2, 3, 20, 20], 95)],
            96,
            Some(0.0),
            &[2e-3],
            "tiled f16 max",
            move |v| v[0].max_pool2d_with(&sppf),
        );
    }

    // Bitwise signed-zero preservation on tiled stride-1 value-only path.
    {
        let _g = no_grad();
        let ninf = f32::NEG_INFINITY;
        let z_ninf =
            Tensor::from_slice(&[ninf, ninf, ninf, ninf, -0.0, ninf, ninf, ninf, ninf], [1, 1, 3, 3])
                .unwrap();
        check_same(dev, &z_ninf, "tiled stride-1 -0.0 vs -inf bits", |t| t.max_pool2d(3, 1, 1).unwrap());
        let z_ties =
            Tensor::from_slice(&[-0.0f32, 0.0, 0.0, -0.0, 0.0, -0.0, -0.0, 0.0], [1, 2, 2, 2]).unwrap();
        check_same(dev, &z_ties, "tiled stride-1 signed-zero ties bits", |t| t.max_pool2d(2, 1, 0).unwrap());
    }

    // Exact tie-breaking and first-NaN preservation across tile boundary (row 15..16, col 15..16).
    let mut tie_data = vec![1.0f32; 400];
    tie_data[15 * 20 + 17] = f32::NAN;
    tie_data[16 * 20 + 15] = f32::NAN;
    for i in [3 * 20 + 4, 3 * 20 + 6, 4 * 20 + 3] {
        tie_data[i] = 5.0;
    }
    let tie_t = Tensor::from_slice(&tie_data, [1, 1, 20, 20]).unwrap();
    let (c_in, g_in) =
        (tie_t.detach().requires_grad_(), tie_t.to_device(dev).unwrap().detach().requires_grad_());
    let (c_out, g_out) = (c_in.max_pool2d_with(&sppf).unwrap(), g_in.max_pool2d_with(&sppf).unwrap());
    assert_close_t(&g_out, &c_out, 0.0, 0.0, "tiled max_pool ties+nan fwd");
    let grad_out = randn(&[1, 1, 20, 20], 99);
    assert_close_t(
        g_out.backward_with(&grad_out.to_device(dev).unwrap()).unwrap().get(&g_in).unwrap(),
        c_out.backward_with(&grad_out).unwrap().get(&c_in).unwrap(),
        1e-6,
        1e-6,
        "tiled max_pool ties+nan bwd",
    );

    // 2. Vectorized 2x2 stride-2 avg_pool2d and upsample_nearest2d_backward across even/odd shapes.
    for shape in [[2usize, 4, 20, 20], [1, 3, 18, 24], [2, 3, 7, 10], [1, 2, 5, 7]] {
        let x = randn(&shape, 110 + shape[3] as u64);
        check_one(dev, &x, 1e-6, 1e-5, &format!("avg_pool 2x2 s2 {shape:?}"), |t| t.avg_pool2d(2, 2, 0));
        check_one(dev, &x, 1e-6, 1e-5, &format!("upsample 2x2 {shape:?}"), |t| t.upsample_nearest2d(2));
        if has_f16 {
            check_f16_fwd_bwd(
                dev,
                std::slice::from_ref(&x),
                120 + shape[3] as u64,
                Some(2e-3),
                &[2e-3],
                "f16 avg 2x2",
                |v| v[0].avg_pool2d(2, 2, 0),
            );
            check_f16_fwd_bwd(
                dev,
                std::slice::from_ref(&x),
                130 + shape[3] as u64,
                None,
                &[5e-3],
                "f16 upsample 2x2",
                |v| v[0].upsample_nearest2d(2),
            );
        }
    }

    // 3. Adaptive GAP 1x1 fwd + bwd.
    for shape in [[2usize, 8, 20, 20], [2, 3, 11, 13], [1, 4, 100, 100], [1, 2, 1, 1]] {
        check_one(dev, &randn(&shape, 140 + shape[2] as u64), 1e-5, 1e-5, &format!("GAP {shape:?}"), |t| {
            t.adaptive_avg_pool2d([1, 1])
        });
    }

    // 4. Trace dispatch verification on a fresh context.
    let f = FreshCtx::new(dev);
    let (s_even, l_even, b_even) = f.full(&[1, 4, 16, 16], DType::F32, 1.0);
    let (b_half, ops) = f.ops(|| f.backend.avg_pool2d(View::new(&b_even, &l_even), &p2).unwrap());
    assert_eq!(ops, vec!["pool_2x2_s2_vec4"]);
    let l_half = Layout::contiguous(Shape::new(&[1, 4, 8, 8]));
    assert_eq!(
        f.ops(|| f.backend.avg_pool2d_backward(View::new(&b_half, &l_half), &s_even, &p2).unwrap()).1,
        vec!["avg_2x2_s2_bwd_vec4"]
    );
    assert_eq!(
        f.ops(|| f.backend.upsample_nearest2d_backward(View::new(&b_even, &l_even), [2, 2]).unwrap()).1,
        vec!["pool_2x2_s2_vec4"]
    );

    let (s_odd, l_odd, b_odd) = f.full(&[1, 4, 10, 10], DType::F32, 1.0);
    let (b_odd_out, ops) = f.ops(|| f.backend.avg_pool2d(View::new(&b_odd, &l_odd), &p2).unwrap());
    assert_eq!(ops, vec!["pool"]);
    let l_odd_out = Layout::contiguous(Shape::new(&[1, 4, 5, 5]));
    assert_eq!(
        f.ops(|| f.backend.avg_pool2d_backward(View::new(&b_odd_out, &l_odd_out), &s_odd, &p2).unwrap()).1,
        vec!["pool"]
    );

    let (b_gap, ops) = f.ops(|| f.backend.adaptive_avg_pool2d(View::new(&b_even, &l_even), [1, 1]).unwrap());
    assert_eq!(ops, vec!["reduce_rows"]);
    let l_gap = Layout::contiguous(Shape::new(&[1, 4, 1, 1]));
    assert_eq!(
        f.ops(|| f.backend.adaptive_avg_pool2d_backward(View::new(&b_gap, &l_gap), &s_even).unwrap()).1,
        vec!["adaptive_gap_bwd"]
    );

    let (s_sppf, l_sppf, b_sppf) = f.full(&[1, 4, 20, 20], DType::F32, 1.0);
    assert_eq!(
        f.groups(|| f.backend.max_pool2d_values(View::new(&b_sppf, &l_sppf), &sppf).unwrap()).1,
        vec![("max_pool2d", [4, 1, 1])]
    );
    let ((b_mv, b_mi), tr) = f.groups(|| f.backend.max_pool2d(View::new(&b_sppf, &l_sppf), &sppf).unwrap());
    assert_eq!(tr, vec![("pool_idx", [4, 1, 1])]);
    assert_eq!(
        f.groups(|| f
            .backend
            .max_pool2d_backward(View::new(&b_mv, &l_sppf), View::new(&b_mi, &l_sppf), &s_sppf, &sppf)
            .unwrap())
            .1,
        vec![("pool_bw_idx", [4, 1, 1])]
    );

    for (dims, params, expect) in [
        ([1, 2, 80, 80], sppf, [30, 1, 1]),
        ([1, 4, 21, 21], sppf, [16, 1, 1]),
        ([4, 4, 16, 16], p2, [2, 1, 1]),
    ] {
        let (_, l, b) = f.full(&dims, DType::F32, 1.0);
        assert_eq!(
            f.groups(|| f.backend.max_pool2d_values(View::new(&b, &l), &params).unwrap()).1,
            vec![("max_pool2d", expect)]
        );
    }

    // NaN in every position of a 2x2 window + signed-zero bit preservation on S2_VEC4 (F32 & F16).
    {
        let _g = no_grad();
        let mut vals = vec![1.0f32; 16];
        for i in [0, 3, 8, 15] {
            vals[i] = f32::NAN;
        }
        let t_nan = Tensor::from_vec(vals, [1, 1, 4, 4]).unwrap();
        let ninf = f32::NEG_INFINITY;
        let t_neg0 = Tensor::from_slice(
            &[
                -0.0f32, ninf, ninf, -0.0, ninf, ninf, ninf, ninf, -0.0, -0.0, 2.0, -5.0, ninf, -0.0, -1.0,
                3.0,
            ],
            [1, 1, 4, 4],
        )
        .unwrap();
        for dt in f16_dtypes(dev) {
            let got_v = t_nan
                .to_dtype(dt)
                .unwrap()
                .to_device(dev)
                .unwrap()
                .max_pool2d(2, 2, 0)
                .unwrap()
                .to_dtype(DType::F32)
                .unwrap()
                .to_vec::<f32>()
                .unwrap();
            assert!(got_v.iter().all(|v| v.is_nan()), "S2_VEC4 {dt:?} missed NaN: {got_v:?}");
            let rz = t_neg0.to_dtype(dt).unwrap();
            assert_same(
                &rz.to_device(dev).unwrap().max_pool2d(2, 2, 0).unwrap(),
                &cpu_f32(&rz).max_pool2d(2, 2, 0).unwrap().to_dtype(dt).unwrap(),
                &format!("S2_VEC4 {dt:?} -0.0 bits"),
            );
        }
    }
    f.assert_registered();
}

#[test]
fn stride1_vec4_max_pool_all_tiers_and_edges() {
    let dev = dev!();
    let ctx = crate::context_for(dev).unwrap();
    let shapes = [[1usize, 2, 8, 8], [2, 3, 20, 20], [1, 2, 40, 40], [1, 2, 52, 44]];
    let kernels = [(3usize, 3usize), (5, 5), (7, 7), (3, 5), (5, 7)];

    for dt in f16_dtypes(dev) {
        let tol = if dt == DType::F16 { 1e-2 } else { 1e-5 };
        for shape in shapes {
            let n: usize = shape.iter().product();
            let mut data: Vec<f32> = (0..n).map(|i| (((i * 37 + 13) % 19) as f32 - 9.0) * 0.25).collect();
            let hw = shape[2] * shape[3];
            if hw >= 64 {
                for i in [0, 3, 4, shape[3] + 5, hw - 1] {
                    data[i] = f32::NAN;
                }
            }
            let x_raw = Tensor::from_slice(&data, shape).unwrap().to_dtype(dt).unwrap();
            let x_cpu = cpu_f32(&x_raw);
            let g_data: Vec<f32> = (0..n).map(|i| (((i * 29 + 5) % 17) as f32 - 8.0) * 0.125).collect();
            let g_raw = Tensor::from_slice(&g_data, shape).unwrap().to_dtype(dt).unwrap();
            let g_cpu = cpu_f32(&g_raw);

            for &(kh, kw) in &kernels {
                let p = p2d([kh, kw], [1, 1], [kh / 2, kw / 2]);
                {
                    let _g = no_grad();
                    assert_close_t(
                        &x_raw.to_device(dev).unwrap().max_pool2d_with(&p).unwrap(),
                        &x_cpu.max_pool2d_with(&p).unwrap().to_dtype(dt).unwrap(),
                        0.0,
                        0.0,
                        &format!("max_val {dt:?} {shape:?} {kh}x{kw}"),
                    );
                }
                let (xc, xg) = (
                    x_cpu.detach().requires_grad_(),
                    x_raw.to_device(dev).unwrap().detach().requires_grad_(),
                );
                let (yc, yg) = (xc.max_pool2d_with(&p).unwrap(), xg.max_pool2d_with(&p).unwrap());
                let (gc, gg) = (
                    yc.backward_with(&g_cpu).unwrap(),
                    yg.backward_with(&g_raw.to_device(dev).unwrap()).unwrap(),
                );
                assert_close_t(
                    &yg,
                    &yc.to_dtype(dt).unwrap(),
                    0.0,
                    0.0,
                    &format!("max_idx {dt:?} {shape:?} {kh}x{kw}"),
                );
                assert_close_t(
                    gg.get(&xg).unwrap(),
                    &gc.get(&xc).unwrap().to_dtype(dt).unwrap(),
                    tol,
                    tol,
                    &format!("max_bwd {dt:?} {shape:?} {kh}x{kw}"),
                );
            }
        }
        for side in [8usize, 48] {
            let mut z = vec![f32::NEG_INFINITY; side * side];
            z[0] = -0.0;
            z[side * side / 2 + 3] = -0.0;
            let tz = Tensor::from_slice(&z, [1, 1, side, side]).unwrap().to_dtype(dt).unwrap();
            let _g = no_grad();
            assert_same(
                &tz.to_device(dev).unwrap().max_pool2d(5, 1, 2).unwrap(),
                &cpu_f32(&tz).max_pool2d(5, 1, 2).unwrap().to_dtype(dt).unwrap(),
                &format!("max_val -0.0 {dt:?} {side}x{side}"),
            );
        }
    }

    // Direct kernel-level exact `i64` argmax index verification and synthetic out-of-window rejection.
    use crate::DType as Gdt;
    use crate::kernels::pool_grad::{self, Pool2d};
    let win = Pool2d { kernel: (5, 5), stride: (1, 1), padding: (2, 2) };
    for (h, w) in [(20usize, 20usize), (40, 40), (48, 44)] {
        let hw = h * w;
        let mut vals: Vec<f32> = (0..hw).map(|i| ((i * 11 + 3) % 7) as f32).collect();
        vals[2 * w + 5] = f32::NAN;
        vals[2 * w + 6] = f32::NAN;
        let (gx_buf, gy_buf, gi_buf) = (
            ctx.upload(bytemuck::cast_slice(&vals)).unwrap(),
            ctx.alloc(Gdt::F32.bytes(hw)).unwrap(),
            ctx.alloc(Gdt::F32.bytes(hw * 2)).unwrap(),
        );
        let (xr, yr, ir) = (gx_buf.raw(), gy_buf.raw(), gi_buf.raw());
        pool_grad::max_pool2d_indices(&ctx, xr, yr, ir, (1, h, w), &win, Gdt::F32).unwrap();
        let got_i: Vec<i64> = bytemuck::pod_collect_to_vec(&ctx.read(ir, 0, (hw * 8) as u64).unwrap());
        let mut want_i = vec![0i64; hw];
        for oy in 0..h {
            for ox in 0..w {
                let (mut best, mut bi) = (f32::NEG_INFINITY, -1i64);
                for iy in (oy.saturating_sub(2))..=(oy + 2).min(h - 1) {
                    for ix in (ox.saturating_sub(2))..=(ox + 2).min(w - 1) {
                        let at = (iy * w + ix) as i64;
                        let v = vals[at as usize];
                        if bi < 0 || (!best.is_nan() && (v.is_nan() || v > best)) {
                            (best, bi) = (v, at);
                        }
                    }
                }
                want_i[oy * w + ox] = bi;
            }
        }
        assert_eq!(got_i, want_i, "exact i64 argmax indices {h}x{w}");

        let (g_buf, si_buf, out_buf) = (
            ctx.upload(bytemuck::cast_slice(&vec![1.0f32; hw])).unwrap(),
            ctx.upload(bytemuck::cast_slice(&vec![0i64; hw])).unwrap(),
            ctx.alloc(Gdt::F32.bytes(hw)).unwrap(),
        );
        pool_grad::max_pool2d_backward(
            &ctx,
            g_buf.raw(),
            si_buf.raw(),
            out_buf.raw(),
            (1, h, w),
            &win,
            Gdt::F32,
        )
        .unwrap();
        let raw_gx = ctx.read(out_buf.raw(), 0, (hw * 4) as u64).unwrap();
        let got_gx: &[f32] = bytemuck::cast_slice(&raw_gx);
        assert_eq!(got_gx[0], 9.0, "out-of-window synthetic index leaked on {h}x{w}");
        assert!(got_gx[1..].iter().all(|&v| v == 0.0), "unexpected non-zero grad on {h}x{w}");
    }
    assert!(ctx.kernels_without_registry().is_empty());
}

#[test]
fn upsample_2x2_strided_channel_slice_backward_parity_and_trace() {
    let dev = dev!();
    let has_f16 = folo_core::backend::computes_f16(dev);

    for &(shape, skip_c) in &[([2usize, 4, 20, 20], 4usize), ([3, 5, 11, 14], 3), ([2, 3, 7, 9], 2)] {
        let [n, _c, h, w] = shape;
        let (x, skip) = (randn(&shape, 140 + w as u64), randn(&[n, skip_c, h * 2, w * 2], 150 + w as u64));
        check(dev, &[x.clone(), skip.clone()], 1e-6, 1e-5, &format!("upsample cat bwd {shape:?}"), |v| {
            Tensor::cat(&[&v[1], &v[0].upsample_nearest2d(2)?], 1)
        });
        if has_f16 {
            check_f16_fwd_bwd(
                dev,
                &[x, skip],
                160 + w as u64,
                None,
                &[3e-3, 3e-3],
                &format!("f16 up cat {shape:?}"),
                |v| Tensor::cat(&[&v[1], &v[0].upsample_nearest2d(2)?], 1),
            );
        }
    }

    let f = FreshCtx::new(dev);
    for dt in f16_dtypes(dev) {
        let (n, c_parent, c_off, c, oh, ow) = (4usize, 96usize, 32usize, 64usize, 40usize, 40usize);
        let parent = f.backend.full(dev, dt, n * c_parent * oh * ow, 1.0).unwrap();
        let l_slice = Layout::new(
            Shape::new(&[n, c, oh, ow]),
            vec![c_parent * oh * ow, oh * ow, ow, 1].into(),
            c_off * oh * ow,
        );
        assert_eq!(
            f.ops(|| f.backend.upsample_nearest2d_backward(View::new(&parent, &l_slice), [2, 2]).unwrap()).1,
            vec!["pool_2x2_s2_vec4"]
        );
    }
    f.assert_registered();
}
