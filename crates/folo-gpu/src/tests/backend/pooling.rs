//! Max, average and adaptive pooling and nearest upsampling.

use folo_core::backend::{Backend, Pool2dParams, View};
use folo_core::{DType, Layout, Shape, Tensor, no_grad};

use super::fixtures::{
    FreshCtx, assert_close_t, assert_registered, assert_same, check, check_f16_fwd_bwd, check_one,
    check_same, close_t, cpu_f32, dev, f16_dtypes, f16_round, f32_v, g_full, randn, to_dev,
};
use crate::tests::{read_pod, upload_pod};

fn p2d(k: [usize; 2], s: [usize; 2], p: [usize; 2]) -> Pool2dParams {
    Pool2dParams { kernel: k, stride: s, padding: p }
}

#[track_caller]
fn check_val_dt(
    dev: folo_core::Device,
    src: &Tensor,
    dt: DType,
    lbl: &str,
    f: impl Fn(&Tensor) -> folo_core::Result<Tensor>,
) {
    let r = src.to_dtype(dt).unwrap();
    let want = f(&cpu_f32(&r)).unwrap().to_dtype(dt).unwrap();
    let got = f(&r.to_device(dev).unwrap()).unwrap();
    assert_eq!(got.dtype(), dt, "{lbl}: dtype");
    close_t(&got, &want, 0.0, lbl);
}

#[track_caller]
fn check_same_dt(dev: folo_core::Device, src: &Tensor, dt: DType, lbl: &str, f: impl Fn(&Tensor) -> Tensor) {
    let r = src.to_dtype(dt).unwrap();
    assert_same(&f(&r.to_device(dev).unwrap()), &f(&cpu_f32(&r)).to_dtype(dt).unwrap(), lbl);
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
    let tall = g_full([1, 1, 65536, 1], 1.0, dev);
    assert!(tall.adaptive_avg_pool2d([65536, 1]).unwrap_err().to_string().contains("overflows"));
    assert!(tall.adaptive_avg_pool2d([1, 1]).is_ok());
    check_one(dev, &x, 1e-6, 1e-5, "upsample 2x", |t| t.upsample_nearest2d(2));
    check_one(dev, &x, 1e-6, 1e-5, "upsample 2x3", |t| t.upsample_nearest2d_hw([2, 3]));
    let small = randn(&[1, 1, 3, 3], 71);
    let (cs, gs) = (small.detach().requires_grad_(), to_dev(&small, dev, DType::F32).requires_grad_());
    let big = Tensor::full([1, 1, 3, 3], 1e38);
    let gg = gs.avg_pool2d(3, 1, 1).unwrap().backward_with(&to_dev(&big, dev, DType::F32)).unwrap();
    let gc = cs.avg_pool2d(3, 1, 1).unwrap().backward_with(&big).unwrap();
    assert_close_t(gg.get(&gs).unwrap(), gc.get(&cs).unwrap(), 0.0, 1e-6, "avg_pool backward 1e38");
    check_one(dev, &Tensor::ones([1, 1, 4, 4]), 0.0, 0.0, "max_pool ties", |t| t.max_pool2d(2, 1, 0));
    check_one(dev, &x, 0.0, 0.0, "max_pool transposed", |t| t.transpose(2, 3)?.max_pool2d(3, 2, 1));
}

#[test]
fn max_pool2d_values_inference_parity_and_edges() {
    let (dev, _g) = (dev!(), no_grad());
    let ctx = crate::context_for(dev).unwrap();
    let x = randn(&[2, 3, 11, 13], 72);
    let shapes = [
        ("sppf k5 s1 p2", p2d([5, 5], [1, 1], [2, 2])),
        ("k3 s2 p1", p2d([3, 3], [2, 2], [1, 1])),
        ("k2 s2 p0", p2d([2, 2], [2, 2], [0, 0])),
        ("asym k3x2 s1x2 p1x0", p2d([3, 2], [1, 2], [1, 0])),
    ];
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

    for &dt in f16_dtypes(dev) {
        for (lbl, p) in &shapes {
            check_val_dt(dev, &x, dt, &format!("values {dt:?} {lbl}"), |t| t.max_pool2d_with(p));
        }
        check_val_dt(dev, &x, dt, "transposed", |t| t.transpose(2, 3)?.max_pool2d(5, 1, 2));
        check_val_dt(dev, &x, dt, "narrowed", |t| t.narrow(1, 1, 2)?.max_pool2d(5, 1, 2));
        check_val_dt(dev, &Tensor::from_slice(&[-42.0f32], [1, 1, 1, 1]).unwrap(), dt, "1x1", |t| {
            t.max_pool2d(5, 1, 2)
        });
        for dims in [[0, 3, 8, 8], [2, 0, 8, 8]] {
            let got = Tensor::zeros_with(dims, dt, dev).unwrap().max_pool2d(5, 1, 2).unwrap();
            assert_eq!((got.dims(), got.dtype()), (&dims[..], dt));
        }
        check_val_dt(dev, &special, dt, "special", |t| t.max_pool2d(2, 2, 0));
        check_same_dt(dev, &neg_zero, dt, "neg zero bits", |t| t.max_pool2d(2, 2, 0).unwrap());
        check_val_dt(dev, &zero_ties, dt, "zero ties", |t| t.max_pool2d(2, 2, 0));
        check_val_dt(dev, &center_nan, dt, "center nan", |t| t.max_pool2d(3, 1, 1));
    }

    let small = Tensor::from_slice(&[1.0f32, 2.0, 3.0, 4.0], [1, 1, 2, 2]).unwrap();
    let huge = p2d([1, 1], [65_537, 1], [0, 0]);
    let got_huge = to_dev(&small, dev, DType::F32).max_pool2d_with(&huge).unwrap();
    close_t(&got_huge, &small.max_pool2d_with(&huge).unwrap(), 0.0, "huge stride");

    let dummy = ctx.alloc(16).unwrap();
    let (w1, big_h) = (crate::kernels::pooling::Window2d::square(1, 1, 0), i32::MAX as usize + 1);
    let out_hw = crate::kernels::pooling::max_pool2d(
        &ctx,
        dummy.raw(),
        dummy.raw(),
        0,
        big_h,
        1,
        &w1,
        crate::DType::F32,
    )
    .unwrap();
    assert_eq!(out_hw, (big_h, 1));

    let f = FreshCtx::new(dev);
    let (shape, layout, src) = f.full(&[1, 512, 20, 20], DType::F32, 1.0);
    let (sppf, before, i64_bytes) =
        (p2d([5, 5], [1, 1], [2, 2]), f.ctx.pool_stats().allocated_bytes, (shape.numel() * 8) as u64);
    let out = f.assert_ops(&["max_pool2d"], || {
        f.backend.max_pool2d_values(View::new(&src, &layout), &sppf).unwrap()
    });
    let after_values = f.ctx.pool_stats().allocated_bytes;
    assert!(after_values.saturating_sub(before) < i64_bytes);
    drop(out);
    let _both = f.backend.max_pool2d(View::new(&src, &layout), &sppf).unwrap();
    assert!(f.ctx.pool_stats().allocated_bytes - after_values >= i64_bytes);
}

#[test]
fn upsample_2x_vec4_and_native_f16_avg_pool2d() {
    let (dev, has_f16) = (dev!(), folo_core::backend::computes_f16(dev!()));
    for shape in [[1usize, 1, 1, 2], [2, 8, 20, 20], [1, 4, 7, 14], [2, 3, 5, 7]] {
        let x = randn(&shape, 80 + shape[3] as u64);
        let got_up = to_dev(&x, dev, DType::F32).upsample_nearest2d(2).unwrap();
        close_t(&got_up, &x.upsample_nearest2d(2).unwrap(), 0.0, "upsample 2x f32 exact");
        check_one(dev, &x, 1e-6, 1e-5, &format!("upsample 2x f32 {shape:?}"), |t| t.upsample_nearest2d(2));
        if has_f16 {
            let want = f16_round(&x).upsample_nearest2d(2).unwrap().to_dtype(DType::F16).unwrap();
            let got = to_dev(&x, dev, DType::F16).upsample_nearest2d(2).unwrap();
            assert_eq!(got.dtype(), DType::F16);
            close_t(&got, &want, 0.0, "upsample 2x f16");
        }
    }
    if has_f16 {
        let xs = [randn(&[2, 4, 11, 13], 83)];
        check_f16_fwd_bwd(dev, &xs, 84, Some(2e-3), &[2e-3], "f16 avg_pool2d", |v| v[0].avg_pool2d(3, 2, 1));
    }

    let f = FreshCtx::new(dev);
    for (dims, expect) in [([1, 4, 10, 12], "upsample_2x_vec4"), ([1, 4, 10, 11], "upsample")] {
        let (_, l, b) = f.full(&dims, DType::F32, 1.0);
        f.assert_ops(&[expect], || f.backend.upsample_nearest2d(View::new(&b, &l), [2, 2]).unwrap());
    }
    if has_f16 {
        let ((s_in, l_in, b_in), p) = (f.full(&[1, 4, 11, 13], DType::F16, 1.0), p2d([3, 3], [2, 2], [1, 1]));
        let b_out = f.assert_ops(&["pool"], || f.backend.avg_pool2d(View::new(&b_in, &l_in), &p).unwrap());
        let l_out = Layout::contiguous(Shape::new(&[1, 4, 6, 7]));
        f.assert_ops(&["pool"], || {
            f.backend.avg_pool2d_backward(View::new(&b_out, &l_out), &s_in, &p).unwrap()
        });
    }
}

#[test]
fn tiled_max_pool_vec4_2x2_and_gap_fast_paths() {
    let dev = dev!();
    let has_f16 = folo_core::backend::computes_f16(dev);
    let (sppf, p2) = (p2d([5, 5], [1, 1], [2, 2]), p2d([2, 2], [2, 2], [0, 0]));

    for &(shape, p) in &[
        ([2usize, 3, 20, 20], sppf),
        ([1, 4, 35, 37], sppf),
        ([2, 2, 17, 19], p2d([3, 3], [1, 1], [1, 1])),
        ([1, 2, 18, 21], p2d([7, 3], [1, 1], [3, 1])),
        ([1, 2, 1, 1], sppf),
        ([1, 2, 17, 18], p2d([2, 2], [1, 1], [1, 1])),
    ] {
        let x = randn(&shape, 90 + shape[2] as u64);
        check_one(dev, &x, 0.0, 0.0, &format!("tiled {shape:?}"), move |t| t.max_pool2d_with(&p));
    }
    if has_f16 {
        let xs = [randn(&[2, 3, 20, 20], 95)];
        check_f16_fwd_bwd(dev, &xs, 96, Some(0.0), &[2e-3], "tiled f16 max", move |v| {
            v[0].max_pool2d_with(&sppf)
        });
    }

    {
        let _g = no_grad();
        let ninf = f32::NEG_INFINITY;
        let t0 = Tensor::from_slice(&[ninf, ninf, ninf, ninf, -0.0, ninf, ninf, ninf, ninf], [1, 1, 3, 3])
            .unwrap();
        check_same(dev, &t0, "tiled -0.0", |t| t.max_pool2d(3, 1, 1).unwrap());
        let t1 = Tensor::from_slice(&[-0.0f32, 0.0, 0.0, -0.0, 0.0, -0.0, -0.0, 0.0], [1, 2, 2, 2]).unwrap();
        check_same(dev, &t1, "tiled ties", |t| t.max_pool2d(2, 1, 0).unwrap());
    }

    let mut tie = vec![1.0f32; 400];
    (tie[15 * 20 + 17], tie[16 * 20 + 15]) = (f32::NAN, f32::NAN);
    [3 * 20 + 4, 3 * 20 + 6, 4 * 20 + 3].into_iter().for_each(|i| tie[i] = 5.0);
    let tie_t = Tensor::from_slice(&tie, [1, 1, 20, 20]).unwrap();
    let (c_in, g_in) =
        (tie_t.detach().requires_grad_(), to_dev(&tie_t, dev, DType::F32).detach().requires_grad_());
    let (c_out, g_out) = (c_in.max_pool2d_with(&sppf).unwrap(), g_in.max_pool2d_with(&sppf).unwrap());
    close_t(&g_out, &c_out, 0.0, "tiled max_pool ties+nan fwd");
    let grad_out = randn(&[1, 1, 20, 20], 99);
    let gg = g_out.backward_with(&to_dev(&grad_out, dev, DType::F32)).unwrap();
    let gc = c_out.backward_with(&grad_out).unwrap();
    close_t(gg.get(&g_in).unwrap(), gc.get(&c_in).unwrap(), 1e-6, "tiled max_pool ties+nan bwd");

    for shape in [[2usize, 4, 20, 20], [1, 3, 18, 24], [2, 3, 7, 10], [1, 2, 5, 7]] {
        let x = randn(&shape, 110 + shape[3] as u64);
        check_one(dev, &x, 1e-6, 1e-5, &format!("avg 2x2 {shape:?}"), |t| t.avg_pool2d(2, 2, 0));
        check_one(dev, &x, 1e-6, 1e-5, &format!("up 2x2 {shape:?}"), |t| t.upsample_nearest2d(2));
        if has_f16 {
            let xs = std::slice::from_ref(&x);
            check_f16_fwd_bwd(dev, xs, 120 + shape[3] as u64, Some(2e-3), &[2e-3], "f16 avg 2x2", |v| {
                v[0].avg_pool2d(2, 2, 0)
            });
            check_f16_fwd_bwd(dev, xs, 130 + shape[3] as u64, None, &[5e-3], "f16 up 2x2", |v| {
                v[0].upsample_nearest2d(2)
            });
        }
    }
    for shape in [[2usize, 8, 20, 20], [2, 3, 11, 13], [1, 4, 100, 100], [1, 2, 1, 1]] {
        let x = randn(&shape, 140 + shape[2] as u64);
        check_one(dev, &x, 1e-5, 1e-5, &format!("GAP {shape:?}"), |t| t.adaptive_avg_pool2d([1, 1]));
    }

    let f = FreshCtx::new(dev);
    let (s_even, l_even, b_even) = f.full(&[1, 4, 16, 16], DType::F32, 1.0);
    let b_half = f.assert_ops(&["pool_2x2_s2_vec4"], || {
        f.backend.avg_pool2d(View::new(&b_even, &l_even), &p2).unwrap()
    });
    let l_half = Layout::contiguous(Shape::new(&[1, 4, 8, 8]));
    f.assert_ops(&["avg_2x2_s2_bwd_vec4"], || {
        f.backend.avg_pool2d_backward(View::new(&b_half, &l_half), &s_even, &p2).unwrap()
    });
    f.assert_ops(&["pool_2x2_s2_vec4"], || {
        f.backend.upsample_nearest2d_backward(View::new(&b_even, &l_even), [2, 2]).unwrap()
    });

    let (s_odd, l_odd, b_odd) = f.full(&[1, 4, 10, 10], DType::F32, 1.0);
    let b_odd_out = f.assert_ops(&["pool"], || f.backend.avg_pool2d(View::new(&b_odd, &l_odd), &p2).unwrap());
    let l_odd_out = Layout::contiguous(Shape::new(&[1, 4, 5, 5]));
    f.assert_ops(&["pool"], || {
        f.backend.avg_pool2d_backward(View::new(&b_odd_out, &l_odd_out), &s_odd, &p2).unwrap()
    });

    let b_gap = f.assert_ops(&["reduce_rows"], || {
        f.backend.adaptive_avg_pool2d(View::new(&b_even, &l_even), [1, 1]).unwrap()
    });
    let l_gap = Layout::contiguous(Shape::new(&[1, 4, 1, 1]));
    f.assert_ops(&["adaptive_gap_bwd"], || {
        f.backend.adaptive_avg_pool2d_backward(View::new(&b_gap, &l_gap), &s_even).unwrap()
    });

    let (s_sppf, l_sppf, b_sppf) = f.full(&[1, 4, 20, 20], DType::F32, 1.0);
    f.assert_groups(&[("max_pool2d", [4, 1, 1])], || {
        f.backend.max_pool2d_values(View::new(&b_sppf, &l_sppf), &sppf).unwrap()
    });
    let (b_mv, b_mi) = f.assert_groups(&[("pool_idx", [4, 1, 1])], || {
        f.backend.max_pool2d(View::new(&b_sppf, &l_sppf), &sppf).unwrap()
    });
    f.assert_groups(&[("pool_bw_idx", [4, 1, 1])], || {
        f.backend
            .max_pool2d_backward(View::new(&b_mv, &l_sppf), View::new(&b_mi, &l_sppf), &s_sppf, &sppf)
            .unwrap()
    });

    for (dims, params, expect) in [
        ([1, 2, 80, 80], sppf, [30, 1, 1]),
        ([1, 4, 21, 21], sppf, [16, 1, 1]),
        ([4, 4, 16, 16], p2, [2, 1, 1]),
    ] {
        let (_, l, b) = f.full(&dims, DType::F32, 1.0);
        f.assert_groups(&[("max_pool2d", expect)], || {
            f.backend.max_pool2d_values(View::new(&b, &l), &params).unwrap()
        });
    }

    {
        let _g = no_grad();
        let mut vals = vec![1.0f32; 16];
        [0, 3, 8, 15].into_iter().for_each(|i| vals[i] = f32::NAN);
        let (t_nan, ninf) = (Tensor::from_vec(vals, [1, 1, 4, 4]).unwrap(), f32::NEG_INFINITY);
        let t_neg0 = Tensor::from_slice(
            &[
                -0.0f32, ninf, ninf, -0.0, ninf, ninf, ninf, ninf, -0.0, -0.0, 2.0, -5.0, ninf, -0.0, -1.0,
                3.0,
            ],
            [1, 1, 4, 4],
        )
        .unwrap();
        for &dt in f16_dtypes(dev) {
            assert!(f32_v(&to_dev(&t_nan, dev, dt).max_pool2d(2, 2, 0).unwrap()).iter().all(|v| v.is_nan()));
            check_same_dt(dev, &t_neg0, dt, "S2_VEC4 -0.0 bits", |t| t.max_pool2d(2, 2, 0).unwrap());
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

    for &dt in f16_dtypes(dev) {
        let tol = if dt == DType::F16 { 1e-2 } else { 1e-5 };
        for shape in shapes {
            let (n, hw) = (shape.iter().product::<usize>(), shape[2] * shape[3]);
            let mut data: Vec<f32> = (0..n).map(|i| (((i * 37 + 13) % 19) as f32 - 9.0) * 0.25).collect();
            if hw >= 64 {
                [0, 3, 4, shape[3] + 5, hw - 1].into_iter().for_each(|i| data[i] = f32::NAN);
            }
            let x_raw = Tensor::from_slice(&data, shape).unwrap().to_dtype(dt).unwrap();
            let g_v: Vec<f32> = (0..n).map(|i| (((i * 29 + 5) % 17) as f32 - 8.0) * 0.125).collect();
            let g_raw = Tensor::from_vec(g_v, shape).unwrap().to_dtype(dt).unwrap();
            let (x_cpu, g_cpu) = (cpu_f32(&x_raw), cpu_f32(&g_raw));

            for &(kh, kw) in &kernels {
                let p = p2d([kh, kw], [1, 1], [kh / 2, kw / 2]);
                {
                    let _g = no_grad();
                    let gv = x_raw.to_device(dev).unwrap().max_pool2d_with(&p).unwrap();
                    let cv = x_cpu.max_pool2d_with(&p).unwrap().to_dtype(dt).unwrap();
                    close_t(&gv, &cv, 0.0, "max_val");
                }
                let xc = x_cpu.detach().requires_grad_();
                let xg = x_raw.to_device(dev).unwrap().detach().requires_grad_();
                let (yc, yg) = (xc.max_pool2d_with(&p).unwrap(), xg.max_pool2d_with(&p).unwrap());
                let gc = yc.backward_with(&g_cpu).unwrap();
                let gg = yg.backward_with(&g_raw.to_device(dev).unwrap()).unwrap();
                close_t(&yg, &yc.to_dtype(dt).unwrap(), 0.0, "max_idx");
                close_t(gg.get(&xg).unwrap(), &gc.get(&xc).unwrap().to_dtype(dt).unwrap(), tol, "max_bwd");
            }
        }
        for side in [8usize, 48] {
            let mut z = vec![f32::NEG_INFINITY; side * side];
            (z[0], z[side * side / 2 + 3]) = (-0.0, -0.0);
            let _g = no_grad();
            let t = Tensor::from_slice(&z, [1, 1, side, side]).unwrap();
            check_same_dt(dev, &t, dt, "max_val -0.0", |t| t.max_pool2d(5, 1, 2).unwrap());
        }
    }

    use crate::DType as Gdt;
    use crate::kernels::pool_grad::{self, Pool2d};
    let win = Pool2d { kernel: (5, 5), stride: (1, 1), padding: (2, 2) };
    for (h, w) in [(20usize, 20usize), (40, 40), (48, 44)] {
        let hw = h * w;
        let mut vals: Vec<f32> = (0..hw).map(|i| ((i * 11 + 3) % 7) as f32).collect();
        (vals[2 * w + 5], vals[2 * w + 6]) = (f32::NAN, f32::NAN);
        let (gx_b, gy_b) = (upload_pod(&ctx, &vals), ctx.alloc(Gdt::F32.bytes(hw)).unwrap());
        let gi_b = ctx.alloc(Gdt::F32.bytes(hw * 2)).unwrap();
        pool_grad::max_pool2d_indices(&ctx, gx_b.raw(), gy_b.raw(), gi_b.raw(), (1, h, w), &win, Gdt::F32)
            .unwrap();
        let want_i: Vec<i64> = (0..hw)
            .map(|p| {
                let (oy, ox, mut best, mut bi) = (p / w, p % w, f32::NEG_INFINITY, -1i64);
                for iy in oy.saturating_sub(2)..=(oy + 2).min(h - 1) {
                    for ix in ox.saturating_sub(2)..=(ox + 2).min(w - 1) {
                        let (at, v) = ((iy * w + ix) as i64, vals[iy * w + ix]);
                        if bi < 0 || (!best.is_nan() && (v.is_nan() || v > best)) {
                            (best, bi) = (v, at);
                        }
                    }
                }
                bi
            })
            .collect();
        assert_eq!(read_pod::<i64>(&ctx, gi_b.raw(), hw), want_i, "argmax indices {h}x{w}");

        let (g_b, si_b) = (upload_pod(&ctx, &vec![1.0f32; hw]), upload_pod(&ctx, &vec![0i64; hw]));
        let out_b = ctx.alloc(Gdt::F32.bytes(hw)).unwrap();
        pool_grad::max_pool2d_backward(&ctx, g_b.raw(), si_b.raw(), out_b.raw(), (1, h, w), &win, Gdt::F32)
            .unwrap();
        let got_gx = read_pod::<f32>(&ctx, out_b.raw(), hw);
        assert!(got_gx[0] == 9.0 && got_gx[1..].iter().all(|&v| v == 0.0), "synthetic index leak {h}x{w}");
    }
    assert_registered(&ctx);
}

#[test]
fn upsample_2x2_strided_channel_slice_backward_parity_and_trace() {
    let (dev, has_f16) = (dev!(), folo_core::backend::computes_f16(dev!()));
    for &(shape @ [n, _, h, w], skip_c) in
        &[([2usize, 4, 20, 20], 4usize), ([3, 5, 11, 14], 3), ([2, 3, 7, 9], 2)]
    {
        let (x, skip) = (randn(&shape, 140 + w as u64), randn(&[n, skip_c, h * 2, w * 2], 150 + w as u64));
        let lbl = format!("upsample cat bwd {shape:?}");
        check(dev, &[x.clone(), skip.clone()], 1e-6, 1e-5, &lbl, |v| {
            Tensor::cat(&[&v[1], &v[0].upsample_nearest2d(2)?], 1)
        });
        if has_f16 {
            let lbl16 = format!("f16 up cat {shape:?}");
            check_f16_fwd_bwd(dev, &[x, skip], 160 + w as u64, None, &[3e-3, 3e-3], &lbl16, |v| {
                Tensor::cat(&[&v[1], &v[0].upsample_nearest2d(2)?], 1)
            });
        }
    }

    let f = FreshCtx::new(dev);
    for &dt in f16_dtypes(dev) {
        let (n, c_parent, c_off, c, oh, ow) = (4usize, 96usize, 32usize, 64usize, 40usize, 40usize);
        let parent = f.backend.full(dev, dt, n * c_parent * oh * ow, 1.0).unwrap();
        let strides = vec![c_parent * oh * ow, oh * ow, ow, 1];
        let l_slice = Layout::new(Shape::new(&[n, c, oh, ow]), strides.into(), c_off * oh * ow);
        f.assert_ops(&["pool_2x2_s2_vec4"], || {
            f.backend.upsample_nearest2d_backward(View::new(&parent, &l_slice), [2, 2]).unwrap()
        });
    }
    f.assert_registered();
}

#[test]
fn pooling_rejects_plane_count_overflow_before_dispatch() {
    let device = dev!();
    let backend = crate::backend::GpuBackend::new(crate::GpuContext::shared().unwrap(), device);
    let x = Tensor::zeros_with([1], DType::F32, device).unwrap();
    let shape = Shape::new(&[usize::MAX / 2 + 1, 2, 1, 1]);
    let broadcast = Layout::new(shape, folo_core::DimVec::from_slice(&[0; 4]), 0);
    let result =
        x.with_view(|v| backend.avg_pool2d(View::new(v.storage, &broadcast), &p2d([1; 2], [1; 2], [0; 2])));
    assert!(matches!(result, Err(folo_core::Error::Backend { .. })));
}
