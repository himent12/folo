//! Forward and backward results against naive reference implementations, at sizes taking parallel paths.

use folo_core::rng::Rng;
use folo_core::{Conv2dParams, DType, Device, Pool2dParams, Result, Tensor, UnaryOp, no_grad};

fn randn(shape: &[usize], seed: u64) -> Tensor {
    Tensor::randn(shape, 0.0, 1.0, &mut Rng::seed(seed))
}
fn f32s(t: &Tensor) -> Vec<f32> {
    t.to_vec::<f32>().unwrap()
}
fn cp(stride: [usize; 2], padding: [usize; 2], dilation: [usize; 2], groups: usize) -> Conv2dParams {
    Conv2dParams { stride, padding, dilation, groups }
}
fn cp1(s: usize, pad: usize, groups: usize) -> Conv2dParams {
    cp([s; 2], [pad; 2], [1; 2], groups)
}
fn pp(kernel: [usize; 2], stride: [usize; 2], padding: [usize; 2]) -> Pool2dParams {
    Pool2dParams { kernel, stride, padding }
}

fn assert_close(got: &[f32], want: &[f32], tol: f32, what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!((g - w).abs() <= tol * (1.0 + w.abs()), "{what}: elem {i}: {g} vs {w}");
    }
}
fn chk(got: &Tensor, want: &[f32], tol: f32, what: &str) {
    assert_close(&f32s(got), want, tol, what);
}

/// Walk every in-bounds `(out_idx, x_idx, w_idx)` tap of a 2-D convolution.
fn for_conv_taps(
    (n, c, h, wd): (usize, usize, usize, usize),
    (o, cg, kh, kw): (usize, usize, usize, usize),
    [oh, ow]: [usize; 2],
    p: &Conv2dParams,
    mut f: impl FnMut(usize, usize, usize),
) {
    let og = o / p.groups;
    for img in 0..n {
        for oc in 0..o {
            let grp = oc / og;
            for oy in 0..oh {
                for ox in 0..ow {
                    let oi = ((img * o + oc) * oh + oy) * ow + ox;
                    for ci in 0..cg {
                        let ic = grp * cg + ci;
                        for ky in 0..kh {
                            let iy = (oy * p.stride[0] + ky * p.dilation[0]) as isize - p.padding[0] as isize;
                            if !(0..h as isize).contains(&iy) {
                                continue;
                            }
                            for kx in 0..kw {
                                let ix =
                                    (ox * p.stride[1] + kx * p.dilation[1]) as isize - p.padding[1] as isize;
                                if (0..wd as isize).contains(&ix) {
                                    f(
                                        oi,
                                        ((img * c + ic) * h + iy as usize) * wd + ix as usize,
                                        ((oc * cg + ci) * kh + ky) * kw + kx,
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

fn naive_conv(x: &Tensor, w: &Tensor, b: Option<&Tensor>, p: &Conv2dParams) -> Vec<f32> {
    let (xd, wd) = (x.dims4().unwrap(), w.dims4().unwrap());
    let [oh, ow] = p.output_hw(xd.2, xd.3, wd.2, wd.3).unwrap();
    let (xv, wv, mut acc) = (f32s(x), f32s(w), vec![0f64; xd.0 * wd.0 * oh * ow]);
    if let Some(bv) = b.map(f32s) {
        for img in 0..xd.0 {
            for oc in 0..wd.0 {
                acc[(img * wd.0 + oc) * oh * ow..(img * wd.0 + oc + 1) * oh * ow].fill(bv[oc] as f64);
            }
        }
    }
    for_conv_taps(xd, wd, [oh, ow], p, |oi, xi, wi| acc[oi] += xv[xi] as f64 * wv[wi] as f64);
    acc.into_iter().map(|v| v as f32).collect()
}

fn naive_conv_grads(x: &Tensor, w: &Tensor, r: &Tensor, p: &Conv2dParams) -> (Vec<f32>, Vec<f32>) {
    let (xd, wd, (_, _, oh, ow)) = (x.dims4().unwrap(), w.dims4().unwrap(), r.dims4().unwrap());
    let (xv, wv, rv) = (f32s(x), f32s(w), f32s(r));
    let (mut gx, mut gw) = (vec![0f64; xv.len()], vec![0f64; wv.len()]);
    for_conv_taps(xd, wd, [oh, ow], p, |oi, xi, wi| {
        let gr = rv[oi] as f64;
        (gx[xi], gw[wi]) = (gx[xi] + gr * wv[wi] as f64, gw[wi] + gr * xv[xi] as f64);
    });
    (gx.into_iter().map(|v| v as f32).collect(), gw.into_iter().map(|v| v as f32).collect())
}

type ConvCase = (usize, usize, usize, [usize; 2], [usize; 2], Conv2dParams);

fn check_conv_bwd((n, c, o, hw, k, prm): ConvCase, seed: u64, check_x: bool, tag: &str) -> Result<()> {
    let x = randn(&[n, c, hw[0], hw[1]], seed).requires_grad_();
    let w = randn(&[o, c / prm.groups, k[0], k[1]], seed + 100).requires_grad_();
    let y = x.conv2d_with(&w, None, &prm)?;
    let r = randn(y.dims(), seed + 200);
    let g = y.mul(&r)?.sum_all()?.backward()?;
    let (ex, ew) = naive_conv_grads(&x, &w, &r, &prm);
    if check_x {
        chk(g.get(&x).unwrap(), &ex, 1e-4, &format!("{tag} gx"));
    }
    chk(g.get(&w).unwrap(), &ew, 1e-4, &format!("{tag} gw"));
    Ok(())
}

#[test]
fn conv2d_matches_naive() -> Result<()> {
    #[rustfmt::skip]
    let cases: [(ConvCase, bool); 11] = [
        ((2, 3, 4, [9, 7], [3, 3], cp1(1, 1, 1)), true),
        ((3, 4, 6, [8, 8], [3, 3], cp1(2, 1, 2)), false),
        ((1, 3, 5, [10, 9], [3, 2], cp([1, 2], [2, 0], [2, 1], 1)), true),
        ((2, 6, 6, [7, 7], [3, 3], cp1(1, 1, 6)), true),
        ((2, 4, 8, [9, 9], [5, 5], cp1(2, 2, 4)), false),
        ((2, 5, 7, [6, 6], [1, 1], cp1(1, 0, 1)), true),
        ((1, 4, 4, [6, 6], [1, 1], cp1(2, 1, 1)), false),
        ((1, 2, 3, [4, 4], [3, 3], cp1(1, 3, 1)), true),
        ((2, 32, 48, [24, 24], [3, 3], cp1(1, 1, 1)), true),
        ((4, 16, 16, [20, 20], [3, 3], cp1(2, 1, 1)), false),
        ((1, 64, 32, [16, 16], [1, 1], cp1(1, 0, 1)), false),
    ];
    for (i, ((n, c, o, hw, k, prm), bias)) in cases.into_iter().enumerate() {
        let (x, w) = (
            randn(&[n, c, hw[0], hw[1]], 100 + i as u64),
            randn(&[o, c / prm.groups, k[0], k[1]], 200 + i as u64),
        );
        let b = bias.then(|| randn(&[o], 300 + i as u64));
        chk(
            &x.conv2d_with(&w, b.as_ref(), &prm)?,
            &naive_conv(&x, &w, b.as_ref(), &prm),
            1e-4,
            &format!("case {i}"),
        );
    }
    Ok(())
}

#[test]
fn conv2d_backward_matches_naive_over_geometries() -> Result<()> {
    check_conv_bwd((3, 24, 40, [18, 18], [3, 3], cp([2, 1], [1, 1], [1, 2], 2)), 400, true, "at scale")?;
    #[rustfmt::skip]
    let cases: [ConvCase; 24] = [
        (2, 3, 4, [9, 7], [3, 3], cp1(1, 1, 1)),     (2, 4, 6, [9, 8], [3, 3], cp1(2, 1, 2)),
        (1, 3, 5, [11, 10], [5, 5], cp1(3, 2, 1)),   (1, 3, 4, [10, 9], [3, 3], cp1(2, 0, 1)),
        (1, 2, 3, [9, 9], [4, 4], cp1(2, 1, 1)),     (1, 2, 3, [10, 11], [2, 2], cp1(3, 0, 1)),
        (1, 3, 5, [10, 9], [3, 2], cp([1, 2], [2, 0], [2, 1], 1)),
        (1, 2, 3, [9, 9], [3, 3], cp([1, 1], [2, 2], [2, 2], 1)),
        (1, 2, 3, [9, 9], [3, 3], cp([2, 2], [2, 2], [2, 2], 1)),
        (1, 4, 4, [6, 6], [1, 1], cp1(2, 1, 1)),     (1, 4, 4, [7, 7], [1, 1], cp1(2, 0, 1)),
        (1, 2, 3, [4, 4], [3, 3], cp1(1, 3, 1)),     (2, 6, 6, [7, 7], [3, 3], cp1(2, 1, 6)),
        (3, 32, 40, [20, 20], [3, 3], cp1(1, 1, 1)), (3, 16, 24, [21, 21], [3, 3], cp1(2, 1, 1)),
        (1, 48, 64, [16, 16], [1, 1], cp1(1, 0, 1)), (3, 64, 24, [9, 11], [1, 1], cp1(1, 0, 1)),
        (2, 8, 36, [9, 8], [3, 3], cp1(1, 1, 2)),    (5, 24, 20, [30, 27], [3, 3], cp1(1, 1, 1)),
        (2, 3, 4, [1, 2], [3, 3], cp1(2, 1, 1)),     (1, 4, 6, [11, 9], [3, 5], cp([2, 3], [1, 2], [1, 1], 2)),
        (1, 3, 5, [9, 10], [3, 3], cp1(2, 2, 1)),    (1, 2, 3, [8, 8], [1, 1], cp1(3, 1, 1)),
        (2, 64, 64, [16, 16], [3, 3], cp1(2, 1, 1)),
    ];
    for (i, c) in cases.into_iter().enumerate() {
        check_conv_bwd(c, 500 + i as u64, true, &format!("case {i}"))?;
    }
    Ok(())
}

#[test]
fn pooling_and_upsample_match_naive() -> Result<()> {
    let x = randn(&[2, 3, 9, 8], 500);
    let xv = f32s(&x);
    #[rustfmt::skip]
    let p_cases = [pp([2, 2], [2, 2], [0, 0]), pp([3, 3], [2, 2], [1, 1]), pp([5, 5], [1, 1], [2, 2]), pp([3, 2], [1, 2], [1, 0])];
    for p in p_cases {
        let ([oh, ow], mut mx, mut av) = (p.output_hw(9, 8).unwrap(), vec![], vec![]);
        for plane in 0..6 {
            for oy in 0..oh {
                for ox in 0..ow {
                    let (mut m, mut s) = (f32::NEG_INFINITY, 0f32);
                    for ky in 0..p.kernel[0] {
                        let iy = (oy * p.stride[0] + ky) as isize - p.padding[0] as isize;
                        if !(0..9).contains(&iy) {
                            continue;
                        }
                        for kx in 0..p.kernel[1] {
                            let ix = (ox * p.stride[1] + kx) as isize - p.padding[1] as isize;
                            if (0..8).contains(&ix) {
                                let v = xv[plane * 72 + iy as usize * 8 + ix as usize];
                                (m, s) = (m.max(v), s + v);
                            }
                        }
                    }
                    mx.push(m);
                    av.push(s / (p.kernel[0] * p.kernel[1]) as f32);
                }
            }
        }
        chk(&x.max_pool2d_with(&p)?, &mx, 0.0, "max_pool2d");
        chk(&x.avg_pool2d_with(&p)?, &av, 1e-6, "avg_pool2d");
    }
    let mut want = Vec::with_capacity(72);
    for pl in 0..6 {
        for oy in 0..4usize {
            let (y0, y1) = (oy * 9 / 4, ((oy + 1) * 9).div_ceil(4));
            for ox in 0..3usize {
                let (x0, x1) = (ox * 8 / 3, ((ox + 1) * 8).div_ceil(3));
                let s: f32 = (y0..y1).flat_map(|iy| &xv[pl * 72 + iy * 8 + x0..pl * 72 + iy * 8 + x1]).sum();
                want.push(s / ((y1 - y0) * (x1 - x0)) as f32);
            }
        }
    }
    chk(&x.adaptive_avg_pool2d([4, 3])?, &want, 1e-5, "adaptive_avg");
    chk(
        &x.adaptive_avg_pool2d([1, 1])?.flatten_all()?,
        &f32s(&x.mean([2, 3], false)?.flatten_all()?),
        1e-5,
        "gap",
    );
    let u = x.upsample_nearest2d_hw([2, 3])?;
    assert_eq!(u.dims(), &[2, 3, 18, 24]);
    assert!(
        f32s(&u)
            .iter()
            .enumerate()
            .all(|(i, &v)| v == xv[(i / 432) * 72 + ((i % 432) / 48) * 8 + ((i % 432) % 24) / 3])
    );
    let big = randn(&[4, 32, 40, 40], 510);
    assert_eq!(f32s(&big.max_pool2d(5, 1, 2)?), f32s(&big.max_pool2d(3, 1, 1)?.max_pool2d(3, 1, 1)?));
    Ok(())
}

#[test]
fn matmul_and_constructors() -> Result<()> {
    let naive = |a: &[f32], b: &[f32], m: usize, k: usize, n: usize| -> Vec<f32> {
        let mut out = Vec::with_capacity(m * n);
        for i in 0..m {
            for j in 0..n {
                out.push((0..k).map(|p| a[i * k + p] as f64 * b[p * n + j] as f64).sum::<f64>() as f32);
            }
        }
        out
    };
    let (a, b) = (randn(&[2, 3, 5, 7], 600), randn(&[3, 7, 4], 601));
    let c = a.matmul(&b)?;
    assert_eq!(c.dims(), &[2, 3, 5, 4]);
    let (av, bv, cv) = (f32s(&a), f32s(&b), f32s(&c));
    for i in 0..6 {
        assert_close(
            &cv[i * 20..][..20],
            &naive(&av[i * 35..][..35], &bv[(i % 3) * 28..][..28], 5, 7, 4),
            1e-5,
            "batched",
        );
    }
    let (x, w) = (randn(&[4, 6, 33], 602).transpose(0, 1)?, randn(&[33, 9], 603));
    chk(&x.matmul(&w)?, &naive(&f32s(&x.contiguous()?), &f32s(&w), 24, 33, 9), 1e-5, "folded");
    for (m, k, n, sa, sb, name) in
        [(70, 3000, 50, 604, 605, "k-split"), (300, 200, 500, 606, 607, "parallel")]
    {
        let (a, b) = (randn(&[m, k], sa), randn(&[k, n], sb));
        chk(&a.matmul(&b)?, &naive(&f32s(&a), &f32s(&b), m, k, n), 1e-4, name);
    }
    assert!(
        randn(&[2, 3], 0).matmul(&randn(&[4, 2], 1)).is_err()
            && randn(&[3], 0).matmul(&randn(&[3, 2], 1)).is_err()
    );
    assert_eq!(
        (f32s(&Tensor::arange(0., 1., 0.25)?), f32s(&Tensor::arange(3., 0., -1.)?)),
        (vec![0., 0.25, 0.5, 0.75], vec![3., 2., 1.])
    );
    assert!(Tensor::arange(0., 1., 0.).is_err() && Tensor::from_vec(vec![1.0f32, 2.], [3]).is_err());
    assert_eq!(
        (f32s(&Tensor::linspace(0., 1., 5)), f32s(&Tensor::full([2, 2], 3.))),
        (vec![0., 0.25, 0.5, 0.75, 1.], vec![3.; 4])
    );
    assert_eq!(
        (Tensor::eye(3).to_vec2::<f32>()?[1].as_slice(), Tensor::scalar(2.5).item::<f32>()?),
        (&[0., 1., 0.][..], 2.5)
    );
    let u = f32s(&Tensor::rand_uniform([1000], -2., 3., &mut Rng::seed(1)));
    assert!(
        u.iter().all(|&v| (-2.0..3.0).contains(&v))
            && u == f32s(&Tensor::rand_uniform([1000], -2., 3., &mut Rng::seed(1)))
    );
    let z = Tensor::zeros_with([2], DType::I64, Device::Cpu)?;
    assert!(
        z.to_vec::<i64>()? == [0, 0]
            && z.to_vec::<f32>().is_err()
            && f32s(&Tensor::ones([2]).ones_like()?) == [1., 1.]
    );
    Ok(())
}

#[test]
fn fused_conv_act_and_cat_match_composite() -> Result<()> {
    let acts = [None, Some(UnaryOp::Silu), Some(UnaryOp::Relu), Some(UnaryOp::Sigmoid), Some(UnaryOp::Tanh)];
    #[rustfmt::skip]
    let cases = [
        (2, 8, 16, 12, 3, cp1(1, 1, 1)), (1, 16, 16, 20, 3, cp1(2, 1, 16)), (2, 12, 24, 9, 1, cp1(1, 0, 1)),
        (1, 32, 48, 40, 3, cp1(1, 1, 2)), (3, 64, 64, 10, 3, cp1(1, 1, 1)),
    ];
    for (i, &(n, c, o, hw, k, prm)) in cases.iter().enumerate() {
        let _g = no_grad();
        let (x, w, b) = (
            randn(&[n, c, hw, hw], 800 + i as u64),
            randn(&[o, c / prm.groups, k, k], 900 + i as u64).mul_scalar(0.2)?,
            randn(&[o], 1000 + i as u64),
        );
        for act in acts {
            for bias in [None, Some(&b)] {
                let mut want = x.conv2d_with(&w, bias, &prm)?;
                if let Some(op) = act {
                    want = want.unary(op)?;
                }
                let got = x.conv2d_act(&w, bias, &prm, act)?;
                assert_eq!(got.dims(), want.dims());
                chk(&got, &f32s(&want), 1e-5, &format!("case {i} {act:?}"));
            }
        }
    }
    type CatCase<'a> = (usize, &'a [usize], usize, usize, usize, Conv2dParams);
    #[rustfmt::skip]
    let cat_cases: [CatCase<'_>; 5] = [
        (1, &[8, 8, 4], 16, 12, 1, cp1(1, 0, 1)), (2, &[16, 8], 24, 9, 3, cp1(1, 1, 1)),
        (3, &[4, 4, 4, 4], 8, 10, 3, cp1(2, 1, 2)), (1, &[32, 32], 32, 20, 1, cp1(1, 0, 1)),
        (2, &[6, 10], 16, 7, 3, cp1(1, 1, 16)),
    ];
    for (i, &(n, cs, o, hw, k, prm)) in cat_cases.iter().enumerate() {
        let (_g, c): (_, usize) = (no_grad(), cs.iter().sum());
        let (wide, mut parts, mut at) = (randn(&[n, c + 3, hw, hw], 1100 + i as u64), Vec::new(), 0);
        for (j, &ci) in cs.iter().enumerate() {
            parts.push(if j % 2 == 0 {
                wide.narrow(1, 3 + at, ci)?
            } else {
                randn(&[n, ci, hw, hw], 1200 + (i * 10 + j) as u64)
            });
            at += ci;
        }
        let (w, b) = (
            randn(&[o, c / prm.groups, k, k], 1300 + i as u64).mul_scalar(0.2)?,
            randn(&[o], 1400 + i as u64),
        );
        let refs: Vec<&Tensor> = parts.iter().collect();
        let want = Tensor::cat(&refs, 1)?.conv2d_act(&w, Some(&b), &prm, Some(UnaryOp::Silu))?;
        let got = Tensor::conv2d_act_cat(&refs, &w, Some(&b), &prm, Some(UnaryOp::Silu))?;
        assert_eq!((got.dims(), f32s(&got)), (want.dims(), f32s(&want)));
    }
    let (a, bp, w) = (
        randn(&[1, 3, 5, 5], 1500).requires_grad_(),
        randn(&[1, 2, 5, 5], 1501).requires_grad_(),
        randn(&[4, 5, 3, 3], 1502),
    );
    let grads = Tensor::conv2d_act_cat(&[&a, &bp], &w, None, &cp1(1, 1, 1), None)?
        .square()?
        .mean_all()?
        .backward()?;
    assert_eq!((grads.get(&a).unwrap().dims(), grads.get(&bp).unwrap().dims()), (a.dims(), bp.dims()));
    Ok(())
}

#[test]
fn conv2d_edge_cases_recycled_nan_and_overflows() -> Result<()> {
    let prm = cp1(1, 1, 1);
    let (x, w) = (randn(&[1, 512, 4, 5], 1600), randn(&[1024, 512, 3, 3], 1601).mul_scalar(0.05)?);
    chk(&x.conv2d_with(&w, None, &prm)?, &naive_conv(&x, &w, None, &prm), 1e-4, "large K");
    let prm = cp([65536, 65536], [0, 0], [1, 1], 1);
    let (x, w) = (randn(&[1, 2, 4, 4], 1700), randn(&[3, 2, 1, 1], 1701));
    let y = x.conv2d_with(&w, None, &prm)?;
    assert_eq!(y.dims(), [1, 3, 1, 1]);
    chk(&y, &naive_conv(&x, &w, None, &prm), 1e-5, "huge stride");
    let prm = cp([3, 5], [2, 1], [2, 3], 1);
    let (x, w) = (randn(&[2, 3, 11, 13], 1702), randn(&[4, 3, 3, 2], 1703));
    chk(&x.conv2d_with(&w, None, &prm)?, &naive_conv(&x, &w, None, &prm), 1e-4, "3x5 dilated");

    #[rustfmt::skip]
    let nan_cases: [ConvCase; 6] = [
        (1, 32, 8, [11, 11], [3, 3], cp1(1, 1, 1)), (2, 24, 12, [13, 10], [5, 5], cp1(1, 2, 1)),
        (3, 20, 10, [12, 10], [3, 3], cp([1, 1], [2, 2], [2, 2], 1)),
        (2, 48, 16, [11, 13], [3, 3], cp1(1, 1, 2)),
        (1, 20, 8, [9, 17], [3, 5], cp([1, 1], [1, 2], [1, 1], 1)),
        (5, 24, 20, [30, 27], [3, 3], cp1(1, 1, 1)),
    ];
    for (i, case @ (n, c, _, hw, _, prm)) in nan_cases.into_iter().enumerate() {
        let (hq, wq) = (hw[0] + 2 * prm.padding[0], hw[1] + 2 * prm.padding[1]);
        let len = c / prm.groups * (((hq * wq).div_ceil(16) | 1) * 16) + wq + 16;
        assert!(len >= 4096);
        drop((0..2 * n * prm.groups + 4).map(|_| Tensor::full([len], f32::NAN)).collect::<Vec<_>>());
        check_conv_bwd(case, 1800 + i as u64, false, &format!("nan {i}"))?;
    }

    let (x, w, x2) = (Tensor::ones([1, 1, 1, 1]), Tensor::ones([1, 1, 1, 1]), Tensor::ones([1, 1, 2, 2]));
    for pad in [usize::MAX / 2 + 1, 1 << 33] {
        assert!(x.conv2d(&w, None, 1, pad, 1, 1).is_err());
        let (_g, prm) = (no_grad(), cp([1, 1], [pad; 2], [1, 1], 1));
        assert!(x.conv2d_act(&w, None, &prm, None).is_err());
        assert!(Tensor::conv2d_act_cat(&[&x, &x], &Tensor::ones([1, 2, 1, 1]), None, &prm, None).is_err());
    }
    assert!(x2.upsample_nearest2d(usize::MAX / 2 + 1).is_err() && x2.upsample_nearest2d(1 << 33).is_err());
    assert!(
        x2.max_pool2d(usize::MAX, 1, usize::MAX / 2 + 1).is_err()
            && x2.max_pool2d(usize::MAX, 1, usize::MAX / 2).is_err()
    );
    assert!(x2.avg_pool2d(usize::MAX, 1, usize::MAX / 2).is_err());
    if let Ok(y) = x2.avg_pool2d(1 << 33, 1, 1 << 32) {
        assert!(y.dims() == [1, 1, 3, 3] && f32s(&y).iter().all(|v| v.is_finite()));
    }
    Ok(())
}
