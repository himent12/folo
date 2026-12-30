//! Reductions, softmax and the ordering of `topk`.

use folo_core::backend::{Backend, ReduceOp, View};
use folo_core::{DType, Device, Tensor, autocast};

use super::fixtures::{
    FreshCtx, assert_close_t, assert_same, check, check_f16_fwd_bwd, check_one, check_same, close_t, dev,
    f16_dtypes, f16_randn, f16_round, f32_t, f32_v, force_no_subgroups, randn, to_dev,
};
use crate::tests::{read_pod, upload_pod};

#[test]
fn reductions_and_softmax() {
    let (dev, x) = (dev!(), randn(&[3, 5, 7], 12));
    for dims in [vec![0usize], vec![1], vec![2], vec![0, 2], vec![0, 1, 2]] {
        let (d1, d2, d3, d4) = (dims.clone(), dims.clone(), dims.clone(), dims.clone());
        check_one(dev, &x, 1e-5, 1e-5, &format!("sum {dims:?}"), move |t| t.sum(d1.clone(), false));
        check_one(dev, &x, 1e-5, 1e-5, &format!("mean {dims:?}"), move |t| t.mean(d2.clone(), true));
        check_one(dev, &x, 0.0, 0.0, &format!("max {dims:?}"), move |t| t.max(d3.clone(), false));
        check_one(dev, &x, 0.0, 0.0, &format!("min {dims:?}"), move |t| t.min(d4.clone(), false));
    }
    for d in 0..3 {
        check_one(dev, &x, 0.0, 0.0, "argmax", |t| t.argmax(d, false));
        check_one(dev, &x, 0.0, 0.0, "argmin", |t| t.argmin(d, true));
        check_one(dev, &x, 1e-6, 1e-5, "softmax", |t| t.softmax(d));
        check_one(dev, &x, 1e-5, 1e-5, "log_softmax", |t| t.log_softmax(d));
    }
    check_one(dev, &x, 1e-5, 1e-4, "var transposed", |t| t.transpose(0, 2)?.var([1, 2], true, false));
    check_one(dev, &x, 1e-5, 1e-5, "logsumexp", |t| t.logsumexp(1, false));
    let ties = Tensor::from_slice(&[1.0f32, 3.0, 3.0, 2.0, 0.0, 0.0], [2, 3]).unwrap();
    check_one(dev, &ties, 0.0, 0.0, "max ties", |t| t.max(1, false));
    check_one(dev, &ties, 0.0, 0.0, "argmax ties", |t| t.argmax(1, false));

    let mut v = f32_v(&randn(&[3, 4, 9000], 14));
    [5usize, 9000 * 4 + 17, 9000 * 9 + 8999].into_iter().for_each(|i| v[i] = f32::NAN);
    let nan = Tensor::from_vec(v, [3, 4, 9000]).unwrap();
    for dims in [vec![2usize], vec![0], vec![1], vec![0, 2]] {
        let (d1, d2) = (dims.clone(), dims.clone());
        check_one(dev, &nan, 0.0, 0.0, &format!("max NaN {dims:?}"), move |t| {
            t.detach().max(d1.clone(), false)
        });
        check_one(dev, &nan, 0.0, 0.0, &format!("min NaN {dims:?}"), move |t| {
            t.detach().min(d2.clone(), false)
        });
    }
    check_one(dev, &randn(&[2, 3, 160, 160], 13), 2e-3, 1e-4, "bn statistics", |t| t.sum([0, 2, 3], false));
}

/// The gradient of a bias shared by many tokens sums columns long enough to be split.
#[test]
fn bias_gradient_over_many_tokens_matches_cpu_and_finite_differences() {
    let dev = dev!();
    for (tokens, d) in [(4096usize, 48usize), (1031, 17)] {
        let (x, b, tag) = (f16_randn(&[tokens, d], 31), f16_randn(&[d], 32), format!("bias {tokens}x{d}"));
        let inputs = [x.clone(), b.clone()];
        check(dev, &inputs, 2e-3, 1e-4, &tag, |v| v[0].add(&v[1]));
        for &dt in f16_dtypes(dev) {
            if dt == DType::F16 {
                check_f16_fwd_bwd(dev, &inputs, 33, Some(2e-3), &[2e-3], &tag, |v| v[0].add(&v[1]));
            }
            // Quadratic in the bias, so the central difference is exact up to rounding even with a large step.
            let xg = to_dev(&x, dev, dt);
            let loss = |b: &Tensor| {
                let y = f32_t(&xg.add(b).unwrap());
                y.mul(&y).unwrap().mean([0usize], false).unwrap().sum_all().unwrap()
            };
            let bg = to_dev(&b, dev, dt).detach().requires_grad_();
            let grad = f32_v(&f32_t(loss(&bg).backward().unwrap().get(&bg).unwrap()));
            for j in [0, d / 2, d - 1] {
                let at = |h: f32| {
                    let mut v = f32_v(&b);
                    v[j] += h;
                    let moved = Tensor::from_vec(v, [d]).unwrap();
                    f64::from(f32_v(&loss(&to_dev(&moved, dev, dt)))[0])
                };
                let num = at(0.5) - at(-0.5);
                assert!((f64::from(grad[j]) - num).abs() < 5e-3, "{tag} {dt} [{j}]: {} vs {num}", grad[j]);
            }
        }
    }
}

#[test]
fn softmax_with_infinite_entries() {
    let (dev, inf, nan) = (dev!(), f32::INFINITY, f32::NAN);
    let cases: [[f32; 4]; 9] = [
        [1.0, inf, 2.0, -3.0],
        [inf, inf, 1.0, 0.5],
        [inf, nan, 1.0, 0.0],
        [nan, inf, 1.0, 0.0],
        [-inf, -inf, -inf, -inf],
        [-inf, nan, -inf, -inf],
        [nan, nan, nan, nan],
        [nan, 1.0, 0.5, -2.0],
        [-inf, 3.0, -1.0, -inf],
    ];
    let pad_orient = |rows: &[[f32; 4]], n: usize, dim: usize, fill: &dyn Fn(&[f32; 4]) -> f32| {
        let mut data = Vec::with_capacity(rows.len() * n);
        for row in rows {
            data.extend_from_slice(row);
            data.resize(data.len() + n - row.len(), fill(row));
        }
        let t = Tensor::from_vec(data, [rows.len(), n]).unwrap();
        if dim == 0 { t.t().unwrap().contiguous().unwrap() } else { t }
    };
    let x = Tensor::from_vec(cases.iter().flatten().copied().collect(), [cases.len(), 4]).unwrap();
    for log in [false, true] {
        check_one(dev, &x, 1e-6, 1e-6, &format!("rows cached log={log}"), move |t| {
            if log { t.log_softmax(1) } else { t.softmax(1) }
        });
        check_one(dev, &x, 1e-6, 1e-6, &format!("cols small log={log}"), move |t| {
            if log { t.t()?.log_softmax(0) } else { t.t()?.softmax(0) }
        });
    }
    for (n, lbl, dim) in [(1057usize, "rows uncached", 1usize), (48, "cols general", 0)] {
        let t = pad_orient(&cases, n, dim, &|r| {
            if r.iter().all(|v| *v == -inf || v.is_nan()) { -inf } else { -10.0 }
        });
        for log in [false, true] {
            check_one(dev, &t, 1e-6, 1e-5, &format!("{lbl} log={log}"), move |x| {
                if log { x.log_softmax(dim) } else { x.softmax(dim) }
            });
        }
    }
    let (extreme, huge) = ([[1e4f32, -1e4, 1e4 - 1.0, 0.0]; 2], [[3e38f32, -3e38, 3e38, 0.0]; 2]);
    for (n, lbl, dim) in [
        (4usize, "ext rows cached", 1usize),
        (1057, "ext rows uncached", 1),
        (4, "ext cols small", 0),
        (48, "ext cols general", 0),
    ] {
        let t = pad_orient(&extreme, n, dim, &|_| -1e4);
        check_one(dev, &t, 1e-6, 1e-5, &format!("{lbl} sm"), move |x| x.softmax(dim));
        check_one(dev, &t, 1e-3, 1e-3, &format!("{lbl} lsm"), move |x| x.log_softmax(dim));
        check_same(dev, &pad_orient(&huge, n, dim, &|_| -3e38), &format!("{lbl} 3e38"), |x| {
            x.softmax(dim).unwrap()
        });
    }
}

#[test]
fn online_softmax_paths_and_backward_grads() {
    let dev = dev!();
    let cases: &[(&[usize], usize, &str)] = &[
        (&[3, 16], 1, "rows n=16"),
        (&[2, 256], 1, "rows n=256"),
        (&[2, 400], 1, "rows n=400"),
        (&[2, 1024], 1, "rows n=1024"),
        (&[2, 1025], 1, "rows n=1025"),
        (&[2, 16, 45], 1, "cols d=16"),
        (&[2, 32, 17], 1, "cols d=32"),
        (&[2, 33, 13], 1, "cols d=33"),
        (&[2, 64, 11], 1, "cols d=64"),
    ];
    for &(shape, dim, lbl) in cases {
        let x = randn(shape, 77);
        for log in [false, true] {
            check_one(dev, &x, 1e-6, 1e-5, &format!("{lbl} log={log}"), move |t| {
                if log { t.log_softmax(dim) } else { t.softmax(dim) }
            });
        }
    }
}

#[test]
fn topk_orders_nan_and_infinities_by_total_cmp() {
    let dev = dev!();
    let nan2 = f32::from_bits(0x7fc0_0123);
    let v = [
        0.0f32,
        f32::NAN,
        -1.0,
        f32::NEG_INFINITY,
        1.0,
        f32::INFINITY,
        -f32::NAN,
        2.0,
        nan2,
        -0.0,
        0.0,
        -nan2,
        0.0,
        -0.0,
        -0.0,
        0.0,
    ];
    let t = Tensor::from_slice(&v, [4, 4]).unwrap();
    let tg = to_dev(&t, dev, DType::F32);
    for k in 1..=4 {
        for largest in [true, false] {
            let ((cv, ci), (gv, gi)) = (t.topk(k, largest).unwrap(), tg.topk(k, largest).unwrap());
            assert_same(&gv, &cv, &format!("topk vals k={k} {largest}"));
            assert_same(&gi, &ci, &format!("topk idx k={k} {largest}"));
        }
    }
    let (_, zi) = tg.topk(4, true).unwrap();
    assert_eq!(zi.to_device(Device::Cpu).unwrap().to_vec2::<i64>().unwrap()[3], vec![0, 1, 2, 3]);
}

#[test]
fn topk_bitonic_and_parallel_select_match_cpu() {
    let dev = dev!();
    for &(rows, d, k) in &[(3usize, 1usize, 1usize), (4, 17, 7), (2, 256, 256), (2, 300, 15), (2, 512, 32)] {
        let mut vals = f32_v(&randn(&[rows, d], 101 + d as u64));
        if d >= 6 {
            vals[..6].copy_from_slice(&[
                -0.0,
                0.0,
                f32::from_bits(0x7fc0_0456),
                f32::INFINITY,
                f32::NEG_INFINITY,
                f32::from_bits(0xffc0_0789),
            ]);
        }
        let t = Tensor::from_vec(vals, [rows, d]).unwrap();
        let tg = to_dev(&t, dev, DType::F32);
        for largest in [true, false] {
            let ((cv, ci), (gv, gi)) = (t.topk(k, largest).unwrap(), tg.topk(k, largest).unwrap());
            assert_same(&gv, &cv, &format!("bitonic vals {rows}x{d}"));
            assert_same(&gi, &ci, &format!("bitonic idx {rows}x{d}"));
        }
    }
    for &(rows, d, k) in &[(2usize, 513usize, 12usize), (3, 2051, 20)] {
        let mut vals = f32_v(&randn(&[rows, d], 201 + d as u64));
        for (idx, v) in [
            (0, 5.0),
            (256, 5.0),
            (d - 1, 5.0),
            (d + 1, -0.0),
            (d + 257, 0.0),
            (d + 300, f32::from_bits(0x7fc0_0abc)),
            (d + 512, f32::NEG_INFINITY),
            (2 * d - 1, f32::from_bits(0xffc0_0def)),
        ] {
            vals[idx] = v;
        }
        let t = Tensor::from_vec(vals, [rows, d]).unwrap();
        let tg = to_dev(&t, dev, DType::F32);
        for largest in [true, false] {
            let (cv, ci) = t.topk(k, largest).unwrap();
            for portable in [false, true] {
                let _g = force_no_subgroups(portable);
                let (gv, gi) = tg.topk(k, largest).unwrap();
                assert_same(&gv, &cv, &format!("select vals {rows}x{d} fb={portable}"));
                assert_same(&gi, &ci, &format!("select idx {rows}x{d} fb={portable}"));
            }
        }
    }
}

#[test]
fn subgroup_vs_portable_row_reductions_and_softmax() {
    let dev = dev!();
    for &(rows, n) in &[(3usize, 17usize), (2, 256), (2, 400), (2, 1057)] {
        let x = to_dev(&randn(&[rows, n], 91), dev, DType::F32);
        let run = |portable: bool| {
            let _g = force_no_subgroups(portable);
            (
                x.sum(1, false).unwrap(),
                x.mean(1, false).unwrap(),
                x.max(1, false).unwrap(),
                x.min(1, false).unwrap(),
                x.softmax(1).unwrap(),
                x.log_softmax(1).unwrap(),
            )
        };
        let ((s0, m0, x0, n0, sm0, l0), (s1, m1, x1, n1, sm1, l1)) = (run(false), run(true));
        let tag = format!("sg vs portable {rows}x{n}");
        assert_close_t(&s0, &s1, 1e-4, 1e-5, &format!("{tag} sum"));
        close_t(&m0, &m1, 1e-5, &format!("{tag} mean"));
        assert_same(&x0, &x1, &format!("{tag} max"));
        assert_same(&n0, &n1, &format!("{tag} min"));
        assert_close_t(&sm0, &sm1, 1e-6, 1e-5, &format!("{tag} softmax"));
        close_t(&l0, &l1, 1e-5, &format!("{tag} log_softmax"));
    }
    let (inf, nan) = (f32::INFINITY, f32::NAN);
    let mut vals = vec![-2.0f32; 5 * 300];
    vals[600..900].fill(-inf);
    (vals[17], vals[599], vals[942], vals[1150], vals[1201]) = (nan, inf, inf, nan, 10.0);
    let special = Tensor::from_vec(vals, [5, 300]).unwrap();
    for portable in [false, true] {
        let _g = force_no_subgroups(portable);
        let xg = to_dev(&special, dev, DType::F32);
        close_t(&xg.max(1, false).unwrap(), &special.max(1, false).unwrap(), 0.0, "max nan");
        close_t(&xg.min(1, false).unwrap(), &special.min(1, false).unwrap(), 0.0, "min nan");
        close_t(&xg.sum(1, false).unwrap(), &special.sum(1, false).unwrap(), 0.0, "sum nan");
        check_one(dev, &special, 1e-6, 1e-5, "sm special", |t| t.softmax(1));
        check_one(dev, &special, 1e-6, 1e-5, "lsm special", |t| t.log_softmax(1));
    }
}

#[test]
fn arg_reduce_rows_vec4_split_k_and_nan_ties_match_cpu() {
    use crate::kernels::optim::{ManyItem, OptimUpdate, optimizer_step_many, scale_many, unscale_check_many};

    let dev = dev!();
    let check_arg = |t: &Tensor, tag: &str| {
        let (max_c, min_c, tg) =
            (t.argmax(1, false).unwrap(), t.argmin(1, false).unwrap(), to_dev(t, dev, DType::F32));
        for portable in [false, true] {
            let _g = force_no_subgroups(portable);
            assert_same(&tg.argmax(1, false).unwrap(), &max_c, &format!("argmax {tag} fb={portable}"));
            assert_same(&tg.argmin(1, false).unwrap(), &min_c, &format!("argmin {tag} fb={portable}"));
        }
    };
    let arg_shapes = [
        (4usize, 1usize),
        (8, 31),
        (8, 80),
        (4, 129),
        (4, 256),
        (3, 257),
        (3, 1028),
        (1, 8192),
        (2, 8193),
        (1, 10007),
        (2, 16388),
    ];
    for &(rows, r) in &arg_shapes {
        check_arg(&randn(&[rows, r], 300 + r as u64), &format!("{rows}x{r}"));
    }
    for &(r, lbl) in
        &[(512usize, "vec4 single"), (513, "scalar single"), (10000, "vec4 split"), (10007, "scalar split")]
    {
        let mut data = vec![1.0f32; 7 * r];
        [5, 261, r - 1].into_iter().for_each(|i| data[i] = 9.0);
        (data[r + 3], data[2 * r - 2], data[r + 7], data[2 * r - 1]) =
            (f32::INFINITY, f32::INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY);
        (0..r).for_each(|j| data[2 * r + j] = if j % 2 == 0 { -0.0 } else { 0.0 });
        for lane in 0..4usize {
            let b = (3 + lane) * r;
            (data[b + 256 + lane], data[b + r - 4 + lane], data[b], data[b + 1]) =
                (f32::NAN, f32::NAN, f32::INFINITY, f32::NEG_INFINITY);
        }
        check_arg(&Tensor::from_vec(data, [7, r]).unwrap(), &format!("ties/nan {lbl}"));
    }

    let f = FreshCtx::new(dev);
    for (dims, expect) in [
        ([512usize, 80usize], &["arg_reduce"][..]),
        ([4, 512], &["arg_reduce_rows"]),
        ([1, 16384], &["arg_reduce_rows", "arg_reduce_rows"]),
    ] {
        let (_, l, b) = f.full(&dims, DType::F32, 1.0);
        f.assert_ops(expect, || f.backend.reduce(ReduceOp::ArgMax, View::new(&b, &l), 1).unwrap());
    }

    let lens = [1024usize, 3, 2048, 7];
    let ps: Vec<_> = lens.iter().map(|&n| upload_pod(&f.ctx, &vec![1.5f32; n])).collect();
    let gs: Vec<_> = lens.iter().map(|&n| upload_pod(&f.ctx, &vec![0.25f32; n])).collect();
    let items: Vec<_> = (0..lens.len())
        .map(|i| ManyItem { p: ps[i].raw(), g: gs[i].raw(), s0: None, s1: None, n: lens[i] })
        .collect();
    let sgd = OptimUpdate::Sgd { lr: 0.1, momentum: 0.0, weight_decay: 0.0, nesterov: false };
    f.assert_groups(&[("optim_many", [3, 1, 1]), ("optim_many", [2, 1, 1])], || {
        optimizer_step_many(&f.ctx, &sgd, &items).unwrap()
    });

    let xs: Vec<_> = ps.iter().zip(lens).map(|(b, n)| (b.raw(), n)).collect();
    let (f1, f2, flag) =
        (upload_pod(&f.ctx, &[0.5f32]), upload_pod(&f.ctx, &[2.0f32]), upload_pod(&f.ctx, &[0u32]));
    for tr in [
        f.groups(|| scale_many(&f.ctx, &xs, f1.raw(), f2.raw()).unwrap()).1,
        f.groups(|| unscale_check_many(&f.ctx, &xs, 0.5, flag.raw()).unwrap()).1,
    ] {
        assert_eq!(tr.iter().map(|t| t.1).collect::<Vec<_>>(), vec![[3, 1, 1], [2, 1, 1]]);
    }
    for (b, n) in ps.iter().zip(lens) {
        assert!(read_pod::<f32>(&f.ctx, b.raw(), n).iter().all(|&v| (v - 0.7375).abs() < 1e-6));
    }
    f.assert_registered();
}

#[test]
fn reduce_var_fused_paths_and_edges_match_cpu() {
    let dev = dev!();
    let cases: &[(&[usize], usize, &str)] = &[
        (&[3, 4], 1, "row cached vec4 d=4"),
        (&[4, 17], 1, "row cached scalar d=17"),
        (&[3, 1024], 1, "row cached vec4 d=1024"),
        (&[2, 1025], 1, "row uncached scalar d=1025"),
        (&[2, 4100], 1, "row uncached vec4 d=4100"),
        (&[1, 8192], 1, "row split-k vec4 d=8192"),
        (&[2, 10007], 1, "row split-k scalar d=10007"),
        (&[2, 5, 16], 1, "col small vec4 r=5"),
        (&[2, 16, 12], 1, "col small vec4 r=16"),
        (&[2, 17, 7], 1, "col small scalar r=17"),
        (&[2, 33, 12], 1, "col general vec4 r=33"),
        (&[2, 48, 17], 1, "col general scalar r=48"),
    ];
    for (i, &(shape, dim, lbl)) in cases.iter().enumerate() {
        let (x, tol) = (randn(shape, 700 + i as u64), if shape[dim] > 4000 { 1e-3 } else { 2e-4 });
        for unbiased in [false, true] {
            for portable in [false, true] {
                let _fg = force_no_subgroups(portable);
                check_one(dev, &x, tol, 2e-4, &format!("var {lbl} u={unbiased} fb={portable}"), move |t| {
                    t.var(dim, unbiased, false)
                });
            }
        }
    }

    let single = Tensor::from_slice(&[3.5f32, -2.0, 0.0], [3, 1]).unwrap();
    for (unbiased, lbl) in [(true, "var r=1 unbiased NaN"), (false, "var r=1 biased 0")] {
        let got = to_dev(&single, dev, DType::F32).var(1, unbiased, false).unwrap();
        close_t(&got, &single.var(1, unbiased, false).unwrap(), 0.0, lbl);
    }
    let mut sp = vec![1.0f32; 4 * 9000];
    (sp[17], sp[9042], sp[26999], sp[27001]) = (f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 2.0);
    let (special, a) = (Tensor::from_vec(sp, [4, 9000]).unwrap(), 1_572_864.0f32);
    let pat_v: Vec<f32> = [a - 0.125, a, a, a + 0.125].into_iter().cycle().take(8192).collect();
    let shifted_pat = Tensor::from_vec(pat_v, [1, 8192]).unwrap();
    let shifted_rand = randn(&[2, 9000], 799).add_scalar(1e5).unwrap();
    for portable in [false, true] {
        let _fg = force_no_subgroups(portable);
        let gs = to_dev(&special, dev, DType::F32).var(1, true, false).unwrap();
        close_t(&gs, &special.var(1, true, false).unwrap(), 1e-5, "var split-k special");
        let gp = f32_v(&to_dev(&shifted_pat, dev, DType::F32).var(1, false, false).unwrap())[0];
        assert!((gp - 0.0078125).abs() < 1e-6);
        let gr = to_dev(&shifted_rand, dev, DType::F32).var(1, true, false).unwrap();
        close_t(&gr, &shifted_rand.var(1, true, false).unwrap(), 2e-3, "var split-k 1e5");
    }

    let f = FreshCtx::new(dev);
    for (dims, expect) in [
        (&[4usize, 256][..], &["reduce_var_rows"][..]),
        (&[1, 16384], &["reduce_var_rows", "reduce_var_rows"]),
        (&[2, 16, 12], &["reduce_var_cols"]),
        (&[2, 48, 12], &["reduce_var_cols"]),
    ] {
        let (_, l, b) = f.full(dims, DType::F32, 1.0);
        f.assert_ops(expect, || f.backend.reduce_var(View::new(&b, &l), 1, true).unwrap());
    }
    f.assert_registered();
}

#[test]
fn logsumexp_f16_neg_inf_large_and_autocast() {
    let dev = dev!();
    if !folo_core::backend::computes_f16(dev) {
        eprintln!("note: skipping f16 logsumexp test, adapter has no shader-f16");
        return;
    }
    let rows_c =
        Tensor::from_slice(&[f32::NEG_INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY, 1.0, 2.0, 3.0], [2, 3])
            .unwrap();
    let rows = to_dev(&rows_c, dev, DType::F16);
    let want_row1 = (1.0f64.exp() + 2.0f64.exp() + 3.0f64.exp()).ln() as f32;
    let big_n = Tensor::full_with([1, 70_000], 100.0, DType::F16, dev).unwrap();
    let want_big_n = 100.0f64 + (70_000.0f64).ln();

    for (ac, want_dt, r1_tol, big_tol) in
        [(false, DType::F16, 5e-3f32, 0.2f64), (true, DType::F32, 1e-5, 1e-3)]
    {
        let _a = ac.then(autocast);
        let (y, yb) = (rows.logsumexp(1, false).unwrap(), big_n.logsumexp(1, false).unwrap());
        assert_eq!((y.dtype(), yb.dtype()), (want_dt, want_dt));
        let (v, gb) = (f32_v(&y), f32_v(&yb)[0]);
        assert!(v[0] == f32::NEG_INFINITY && (v[1] - want_row1).abs() < r1_tol);
        assert!(gb.is_finite() && (gb as f64 - want_big_n).abs() < big_tol);
    }

    let x_f32 = to_dev(&f16_round(&randn(&[3, 8], 920)), dev, DType::F32);
    let g_f32 = to_dev(&f16_round(&randn(&[3], 921)), dev, DType::F32);
    let x_ref = x_f32.detach().requires_grad_();
    let dx_ref =
        x_ref.logsumexp(1, false).unwrap().backward_with(&g_f32).unwrap().get(&x_ref).unwrap().clone();
    for (ac, want_y_dt, lbl) in [(false, DType::F16, "lse f16 bwd"), (true, DType::F32, "lse f16 ac bwd")] {
        let xh = x_f32.to_dtype(DType::F16).unwrap().detach().requires_grad_();
        let y = {
            let _a = ac.then(autocast);
            xh.logsumexp(1, false).unwrap()
        };
        assert_eq!(y.dtype(), want_y_dt);
        let g = if ac { g_f32.clone() } else { g_f32.to_dtype(DType::F16).unwrap() };
        let dx = y.backward_with(&g).unwrap().get(&xh).unwrap().clone();
        assert_eq!(dx.dtype(), DType::F16);
        close_t(&f32_t(&dx), &dx_ref, 3e-3, lbl);
    }
}
