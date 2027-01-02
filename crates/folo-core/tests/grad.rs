//! Finite-difference gradient checks for every differentiable op.

use folo_core::rng::Rng;
use folo_core::testing::{GradCheck, grad_check, grad_check_with};
use folo_core::{
    AllDims, Conv2dParams, DType, Error, Pool2dParams, Result, Tensor, UnaryOp, autocast, autocast_dtype,
    checkpoint,
};

fn randn(shape: &[usize], seed: u64) -> Tensor {
    Tensor::randn(shape, 0.0, 1.0, &mut Rng::seed(seed))
}
fn uniform(shape: &[usize], lo: f32, hi: f32, seed: u64) -> Tensor {
    Tensor::rand_uniform(shape, lo, hi, &mut Rng::seed(seed))
}
/// Distinct values `0.037 + 0.1 * k` shuffled: away from kinks and ties.
fn grid(shape: &[usize], seed: u64) -> Tensor {
    let n: usize = shape.iter().product();
    let mut v: Vec<f32> = (0..n).map(|i| 0.037 + 0.1 * (i as f32 - (n / 2) as f32)).collect();
    Rng::seed(seed).shuffle(&mut v);
    Tensor::from_vec(v, shape).unwrap()
}
fn gc(f: impl Fn(&[Tensor]) -> Result<Tensor>, xs: &[Tensor]) {
    grad_check(f, xs).unwrap();
}
fn gcw(f: impl Fn(&[Tensor]) -> Result<Tensor>, xs: &[Tensor], opts: &GradCheck) {
    grad_check_with(f, xs, opts).unwrap();
}
fn check1(f: impl Fn(&Tensor) -> Result<Tensor>, x: Tensor) {
    gc(|v| f(&v[0]), &[x]);
}

macro_rules! check1_each {
    ($x:expr; $($f:expr),+ $(,)?) => { $(check1($f, ($x).clone());)+ };
}
macro_rules! check1_methods {
    ($x:expr; $($m:ident),+ $(,)?) => { $(check1(Tensor::$m, ($x).clone());)+ };
}
macro_rules! gcw1_each {
    ($x:expr, $o:expr; $($f:expr),+ $(,)?) => { $(gcw(|v| ($f)(&v[0]), std::slice::from_ref(&$x), &$o);)+ };
}

#[test]
fn unary_and_binary_ops() -> Result<()> {
    let (x, pos, inside) = (grid(&[3, 5], 1), uniform(&[3, 5], 0.5, 2.0, 2), uniform(&[3, 5], -0.9, 0.9, 6));
    check1_methods!(x; neg, abs, exp, square, sin, cos, tanh, erf, floor, ceil, round, sign, sigmoid, silu, gelu, relu);
    check1(Tensor::gelu, Tensor::from_slice(&[-20.0f32, -10.5, -2.0, 0.0, 2.0, 10.5, 20.0], [7])?);
    let huge = Tensor::from_slice(&[-1e20f32, -20.0, 0.0, 20.0, 1e20], [5])?.requires_grad_();
    assert_eq!(
        huge.gelu()?.sum_all()?.backward()?.get(&huge).unwrap().to_vec::<f32>()?,
        [0.0, 0.0, 0.5, 1.0, 1.0]
    );
    check1_methods!(pos; log, sqrt, rsqrt, recip);
    check1_methods!(inside; asin, acos);
    check1_each!(x;
        |t: &Tensor| t.mul_scalar(2.0)?.atan(), |t: &Tensor| t.mul_scalar(3.0)?.softplus(),
        |t: &Tensor| t.leaky_relu(0.1), |t: &Tensor| t.clamp(-0.5, 0.5), |t: &Tensor| t.powf(3.0),
        |t: &Tensor| t.add_scalar(2.0), |t: &Tensor| t.sub_scalar(2.0), |t: &Tensor| t.mul_scalar(-3.0),
        |t: &Tensor| t.div_scalar(4.0), |t: &Tensor| t.rsub_scalar(1.0),
        |t: &Tensor| t.maximum_scalar(0.05), |t: &Tensor| t.minimum_scalar(0.05),
    );
    check1_each!(pos; |t: &Tensor| t.powf(0.7), |t: &Tensor| t.rdiv_scalar(2.0));
    check1(Tensor::hardswish, uniform(&[3, 5], -2.5, 2.5, 3));
    check1(|t| t.mul_scalar(3.0)?.hardswish(), grid(&[3, 5], 4));
    check1(|t| t.t()?.silu(), randn(&[4, 3], 5));

    let (a, b, bpos) = (randn(&[2, 3, 4], 10), randn(&[3, 1], 11), uniform(&[3, 1], 0.5, 2.0, 12));
    let grad2 =
        |f: fn(&Tensor, &Tensor) -> Result<Tensor>, x: Tensor, y: Tensor| gc(|v| f(&v[0], &v[1]), &[x, y]);
    let ops: [fn(&Tensor, &Tensor) -> Result<Tensor>; 6] = [
        Tensor::add,
        Tensor::sub,
        Tensor::mul,
        Tensor::atan2,
        |x, y| y.atan2(x),
        |x, y| ((x + y)? * 2.0)? - x,
    ];
    for f in ops {
        grad2(f, a.clone(), b.clone());
    }
    grad2(Tensor::div, a.clone(), bpos);
    let (ga, gb) = (grid(&[2, 3, 4], 16), grid(&[3, 1], 17).add_scalar(0.05)?);
    grad2(Tensor::maximum, ga.clone(), gb.clone());
    grad2(Tensor::minimum, ga, gb);
    grad2(Tensor::pow, uniform(&[2, 3, 4], 0.5, 2.0, 13), b);
    grad2(|x, y| x.mul(&y.t()?), randn(&[1, 4], 14), randn(&[4, 3], 15));
    check1(|x| x.mul(x)?.add(x), a);
    Ok(())
}

#[test]
fn views_copies_indexing_and_dtype_roundtrip() -> Result<()> {
    let x = randn(&[2, 3, 4], 20);
    check1_each!(x;
        |x: &Tensor| x.reshape([4, -1]), |x: &Tensor| x.transpose(0, 2)?.reshape([-1]),
        |x: &Tensor| x.permute([2, 0, 1]), |x: &Tensor| x.narrow(1, 1, 2),
        |x: &Tensor| x.slice(2, 0, 4, 3), |x: &Tensor| x.unsqueeze(1)?.squeeze(1),
        |x: &Tensor| x.flatten(1, 2), |x: &Tensor| x.narrow(0, 0, 1)?.broadcast_to([3, 3, 4]),
        |x: &Tensor| x.t()?.contiguous(), |x: &Tensor| x.pad(&[(1, 0), (2, 1)], 0.5),
        |x: &Tensor| x.repeat(&[2, 1, 2, 1]), |x: &Tensor| Ok(x.split(2, 2)?.remove(1)),
        |x: &Tensor| Ok(x.chunk(2, 1)?.remove(0)),
    );
    gc(|v| Tensor::cat(&[&v[0], &v[1], &v[0]], 1), &[x.clone(), randn(&[2, 1, 4], 21)]);
    gc(|v| Tensor::stack(&[&v[0], &v[1]], 3), &[x, randn(&[2, 3, 4], 22)]);

    let (ps_in, pu_in) = (randn(&[2, 12, 3, 4], 24), randn(&[2, 3, 6, 4], 25));
    check1_each!(ps_in; |t: &Tensor| t.pixel_shuffle(1), |t: &Tensor| t.pixel_shuffle(2), |t: &Tensor| t.transpose(2, 3)?.pixel_shuffle(2));
    check1_each!(pu_in; |t: &Tensor| t.pixel_unshuffle(1), |t: &Tensor| t.pixel_unshuffle(2), |t: &Tensor| t.transpose(2, 3)?.pixel_unshuffle(2));
    assert_eq!(ps_in.pixel_shuffle(2)?.pixel_unshuffle(2)?.to_vec::<f32>()?, ps_in.to_vec::<f32>()?);
    assert!(
        ps_in.pixel_shuffle(0).is_err()
            && ps_in.pixel_shuffle(3).is_err()
            && pu_in.pixel_unshuffle(0).is_err()
            && pu_in.pixel_unshuffle(3).is_err()
            && randn(&[2, 4, 4], 26).pixel_shuffle(2).is_err()
            && randn(&[2, 4, 4], 26).pixel_unshuffle(2).is_err()
    );

    let (spd_even, spd_odd) = (randn(&[2, 3, 4, 8], 27), randn(&[2, 3, 6, 6], 28));
    for t in [&spd_even, &spd_odd] {
        check1_each!(t; |t: &Tensor| t.space_to_depth_2x2(), |t: &Tensor| t.transpose(2, 3)?.space_to_depth_2x2());
    }
    for x in [&spd_even, &spd_odd, &spd_odd.transpose(2, 3)?] {
        let (_, _, h, w) = x.dims4()?;
        let parts: Vec<Tensor> = [(0, 0), (0, 1), (1, 0), (1, 1)]
            .into_iter()
            .map(|(r, c)| x.slice(2, r, h, 2)?.slice(3, c, w, 2))
            .collect::<Result<_>>()?;
        assert_eq!(x.space_to_depth_2x2()?.to_vec::<f32>()?, Tensor::cat(&parts, 1)?.to_vec::<f32>()?);
    }
    assert!(
        randn(&[2, 3, 5, 4], 29).space_to_depth_2x2().is_err()
            && randn(&[2, 3, 4, 5], 29).space_to_depth_2x2().is_err()
            && randn(&[2, 4, 4], 29).space_to_depth_2x2().is_err()
    );
    for (in_s, out_s) in [
        ([0, 3, 4, 4], [0, 12, 2, 2]),
        ([2, 0, 4, 4], [2, 0, 2, 2]),
        ([2, 3, 0, 4], [2, 12, 0, 2]),
        ([usize::MAX, 0, 2, 2], [usize::MAX, 0, 1, 1]),
    ] {
        let out = Tensor::from_vec(Vec::<f32>::new(), in_s)?.space_to_depth_2x2()?;
        assert_eq!((out.dims(), out.numel()), (&out_s[..], 0));
    }

    let xr = randn(&[3, 4], 23).requires_grad_();
    let g = xr.to_dtype(DType::F16)?.to_dtype(DType::F32)?.mul_scalar(2.0)?.sum_all()?.backward()?;
    assert_eq!(g.get(&xr).unwrap().to_vec::<f32>()?, [2.0; 12]);

    // Indexing ops.
    let ix = randn(&[4, 5], 30);
    let idx = Tensor::from_slice(&[3i64, 0, 3, 1], [4])?;
    let gidx = Tensor::from_slice(&[0i64, 4, 4, 1, 2, 2, 3, 0], [4, 2])?;
    gc(|v| v[0].index_select(0, &v[1]), &[ix.clone(), idx.clone()]);
    gc(|v| v[0].index_select(1, &v[1]), &[ix.clone(), idx.clone()]);
    gc(|v| v[0].gather(1, &v[1]), &[ix.clone(), gidx.clone()]);
    gc(|v| v[0].scatter_add(1, &v[2], &v[1]), &[ix.clone(), randn(&[4, 2], 31), gidx]);
    gc(|v| v[0].index_add(0, &v[2], &v[1]), &[ix.clone(), randn(&[4, 5], 32), idx]);
    let mask = uniform(&[4, 1], -1.0, 1.0, 33).gt_scalar(0.0)?;
    gc(|v| mask.where_cond(&v[0], &v[1]), &[ix.clone(), randn(&[5], 34)]);
    check1(|t| t.masked_fill(&mask, 2.0), ix);
    check1(|t| Ok(t.topk(2, true)?.0), grid(&[4, 5], 35));
    check1(|t| Ok(t.topk(3, false)?.0), grid(&[4, 5], 36));
    Ok(())
}

#[test]
fn reductions_softmax_norms_and_checkpoint() -> Result<()> {
    let (x, gx) = (randn(&[3, 4, 5], 40), grid(&[3, 4, 5], 41));
    check1_each!(x;
        |x: &Tensor| x.sum(1, false), |x: &Tensor| x.sum([0, 2], true), Tensor::sum_all,
        |x: &Tensor| x.mean([1, 2], false), |x: &Tensor| x.var(2, true, false),
        |x: &Tensor| x.var([0, 1], false, true), |x: &Tensor| x.var(1, true, false),
        |x: &Tensor| x.var(AllDims, false, false), |x: &Tensor| x.transpose(0, 2)?.var(1, false, false),
        |x: &Tensor| x.softmax(-1), |x: &Tensor| x.softmax(1), |x: &Tensor| x.log_softmax(-1),
        |x: &Tensor| x.log_softmax(0), |x: &Tensor| x.logsumexp(2, false),
        |x: &Tensor| x.logsumexp([0, 1], true), |x: &Tensor| x.transpose(0, 2)?.softmax(-1),
    );
    check1_each!(gx; |t: &Tensor| t.max(2, false), |t: &Tensor| t.min([0, 1], true), Tensor::max_all);

    let (nx, nw, nb, eps) = (randn(&[3, 4, 9], 42), randn(&[9], 43), randn(&[9], 44), 1e-4);
    let (x1, w1, b1) = (randn(&[11], 45), randn(&[11], 46), randn(&[11], 47));
    for (a, b, c) in [(nx.clone(), nw.clone(), nb.clone()), (x1.clone(), w1.clone(), b1)] {
        gc(|v| v[0].layer_norm(Some(&v[1]), Some(&v[2]), eps), &[a.clone(), b.clone(), c]);
        gc(|v| v[0].rms_norm(Some(&v[1]), eps), &[a, b]);
    }
    gc(|v| v[0].layer_norm(Some(&v[1]), None, eps), &[nx.clone(), nw.clone()]);
    gc(|v| v[0].layer_norm(None, Some(&v[1]), eps), &[nx.clone(), nb.clone()]);
    check1_each!(nx; |t: &Tensor| t.layer_norm(None, None, eps), |t: &Tensor| t.rms_norm(None, eps));
    gc(|v| v[0].transpose(0, 1)?.layer_norm(Some(&v[1]), Some(&v[2]), eps), &[nx.clone(), nw.clone(), nb]);
    gc(|v| v[0].transpose(0, 1)?.rms_norm(Some(&v[1]), eps), &[nx, nw]);

    let (gx4, gw4, gb4) = (randn(&[2, 6, 3, 4], 48), randn(&[6], 49), randn(&[6], 50));
    gc(|v| v[0].group_norm(3, Some(&v[1]), Some(&v[2]), eps), &[gx4.clone(), gw4.clone(), gb4.clone()]);
    gc(|v| v[0].group_norm(1, Some(&v[1]), None, eps), &[gx4.clone(), gw4.clone()]);
    gc(|v| v[0].group_norm(6, None, Some(&v[1]), eps), &[gx4.clone(), gb4.clone()]);
    check1(|t| t.group_norm(2, None, None, eps), gx4.clone());
    gc(|v| v[0].transpose(2, 3)?.group_norm(3, Some(&v[1]), Some(&v[2]), eps), &[gx4.clone(), gw4, gb4]);
    assert!(
        gx4.group_norm(0, None, None, eps).is_err()
            && gx4.group_norm(4, None, None, eps).is_err()
            && gx4.group_norm(3, None, None, -1e-5).is_err()
            && gx4.group_norm(3, None, None, f32::NAN).is_err()
            && randn(&[2, 6, 4], 51).group_norm(3, None, None, eps).is_err()
            && gx4.group_norm(3, Some(&randn(&[4], 52)), None, eps).is_err()
    );

    // Checkpoint grads and semantics.
    let (cx, cw1, cb1, cw2) =
        (randn(&[2, 4], 110), randn(&[4, 4], 111), randn(&[4], 112), randn(&[4, 3], 113));
    fn block(x: &Tensor, w: &Tensor, b: &Tensor) -> Result<Tensor> {
        let (w, b) = (w.clone(), b.clone());
        checkpoint(&[x], &[w.clone(), b.clone()], move |xs| xs[0].matmul(&w)?.add(&b)?.gelu())
    }
    gc(|v| block(&v[0], &v[1], &v[2]), &[cx.clone(), cw1.clone(), cb1.clone()]);
    gc(
        |v| {
            let (w1, b1, w2) = (v[1].clone(), v[2].clone(), v[3].clone());
            checkpoint(&[&v[0]], &v[1..], move |xs| block(&xs[0], &w1, &b1)?.matmul(&w2))?
                .add(&v[0].matmul(&v[1])?.matmul(&v[3])?)
        },
        &[cx.clone(), cw1.clone(), cb1, cw2],
    );
    let (xl, secret) = (cx.clone().requires_grad_(), cw1.clone().requires_grad_());
    assert!(matches!(
        checkpoint(&[&xl], &[], move |xs| xs[0].matmul(&secret))?.sum_all()?.backward(),
        Err(Error::Autograd(_))
    ));
    assert!(matches!(
        checkpoint(&[&xl], &[cw1.clone().requires_grad_().mul_scalar(2.0)?], |xs| Ok(xs[0].clone())),
        Err(Error::Autograd(_))
    ));
    for (param, op) in
        [(cw1.clone().requires_grad_(), true), (Tensor::from_vec(vec![2.0f32; 8], [2, 4])?, false)]
    {
        let (xi, pc) = (cx.clone().requires_grad_(), param.clone());
        let y = checkpoint(&[&xi], std::slice::from_ref(&param), move |xs| {
            if op { xs[0].matmul(&pc) } else { xs[0].mul(&pc) }
        })?;
        folo_core::with_no_grad(|| param.fill_assign(3.0))?;
        assert!(matches!(y.sum_all()?.backward(), Err(Error::ModifiedInPlace { op: "checkpoint", .. })));
    }
    let seen = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let (seen_c, xa, wa) = (seen.clone(), cx.requires_grad_(), cw1.requires_grad_());
    let wac = wa.clone();
    let ya = {
        let _ac = autocast();
        checkpoint(&[&xa], std::slice::from_ref(&wa), move |xs| {
            seen_c.lock().unwrap().push(autocast_dtype());
            xs[0].matmul(&wac)?.gelu()
        })?
    };
    assert_eq!(autocast_dtype(), None);
    let _ = ya.sum_all()?.backward()?;
    assert_eq!(*seen.lock().unwrap(), vec![Some(DType::F16), Some(DType::F16)]);
    let wac2 = wa.clone();
    assert!(
        !folo_core::with_no_grad(
            || checkpoint(&[&xa], std::slice::from_ref(&wa), move |xs| xs[0].matmul(&wac2))
        )?
        .requires_grad()
    );
    Ok(())
}

#[test]
fn matmul_conv2d_pooling_upsample_and_avx2_grads() -> Result<()> {
    for (sa, sb, seed) in [
        (&[3, 4][..], &[4, 5][..], 50),
        (&[2, 3, 4], &[4, 5], 52),
        (&[2, 3, 4], &[2, 4, 5], 54),
        (&[2, 1, 3, 4], &[3, 4, 2], 56),
        (&[3, 4], &[2, 4, 5], 58),
    ] {
        gc(|v| v[0].matmul(&v[1]), &[randn(sa, seed), randn(sb, seed + 1)]);
    }
    gc(|v| v[0].t()?.matmul(&v[1].t()?), &[randn(&[4, 3], 60), randn(&[5, 4], 61)]);

    let p = |s, pad, d, g| Conv2dParams { stride: s, padding: pad, dilation: d, groups: g };
    let opts = GradCheck { max_checks: 24, ..GradCheck::default() };
    for (n, c, o, hw, k, prm, bias, seed) in [
        (2, 3, 4, [6, 5], [3, 3], p([1, 1], [1, 1], [1, 1], 1), true, 70),
        (1, 4, 6, [7, 7], [3, 3], p([2, 2], [1, 1], [1, 1], 2), false, 71),
        (1, 2, 3, [8, 7], [3, 2], p([1, 1], [2, 2], [2, 2], 1), true, 72),
        (2, 4, 4, [5, 6], [3, 3], p([1, 1], [1, 1], [1, 1], 4), true, 73),
        (1, 3, 6, [6, 6], [3, 3], p([2, 2], [1, 1], [1, 1], 3), false, 74),
        (2, 3, 5, [4, 5], [1, 1], p([1, 1], [0, 0], [1, 1], 1), true, 75),
        (1, 2, 2, [5, 5], [1, 1], p([2, 2], [1, 1], [1, 1], 1), false, 76),
        (1, 2, 3, [7, 6], [2, 3], p([1, 2], [0, 1], [2, 1], 1), true, 77),
    ] {
        let mut ins = vec![
            randn(&[n, c, hw[0], hw[1]], seed),
            randn(&[o, c / prm.groups, k[0], k[1]], seed + 1).mul_scalar(0.5)?,
        ];
        if bias {
            ins.push(randn(&[o], seed + 2));
        }
        gcw(|v| v[0].conv2d_with(&v[1], v.get(2), &prm), &ins, &opts);
    }
    let (x, w, b) = (randn(&[1, 3, 5, 5], 78), randn(&[4, 3, 3, 3], 79).mul_scalar(0.5)?, randn(&[4], 80));
    gcw(
        |v| v[0].conv2d_act(&v[1], Some(&v[2]), &p([1, 1], [1, 1], [1, 1], 1), Some(UnaryOp::Silu)),
        &[x, w, b],
        &opts,
    );
    gc(
        |v| v[0].transpose(2, 3)?.conv2d(&v[1], None, 1, 1, 1, 1),
        &[randn(&[1, 2, 5, 6], 78), randn(&[3, 2, 3, 3], 79)],
    );

    let px = grid(&[2, 3, 7, 6], 80).mul_scalar(0.2)?;
    let asym = Pool2dParams { kernel: [2, 3], stride: [1, 2], padding: [1, 1] };
    check1_each!(px;
        |x: &Tensor| x.max_pool2d(2, 2, 0), |x: &Tensor| x.max_pool2d(3, 2, 1), |x: &Tensor| x.max_pool2d(5, 1, 2),
        |x: &Tensor| x.avg_pool2d(2, 2, 0), |x: &Tensor| x.avg_pool2d(3, 1, 1),
        |x: &Tensor| x.adaptive_avg_pool2d([1, 1]), |x: &Tensor| x.adaptive_avg_pool2d([3, 4]),
        |x: &Tensor| x.upsample_nearest2d(2), |x: &Tensor| x.upsample_nearest2d_hw([1, 3]),
        |t: &Tensor| t.max_pool2d_with(&asym), |t: &Tensor| t.avg_pool2d_with(&asym),
    );
    let wide = grid(&[1, 2, 9, 19], 81).mul_scalar(0.1)?;
    gcw1_each!(wide, opts;
        |x: &Tensor| x.max_pool2d(5, 1, 2), |x: &Tensor| x.max_pool2d(2, 2, 0),
        |x: &Tensor| x.avg_pool2d(3, 1, 1), |x: &Tensor| x.adaptive_avg_pool2d([1, 1]),
        |x: &Tensor| x.adaptive_avg_pool2d([3, 5]),
    );

    // Miniature conv block + head smoke test.
    gcw(
        |v| {
            let u =
                v[0].conv2d(&v[1], None, 1, 1, 1, 1)?.silu()?.avg_pool2d(2, 2, 0)?.upsample_nearest2d(2)?;
            Tensor::cat(&[&u, &v[0].narrow(1, 0, 1)?.repeat(&[1, 4, 1, 1])?], 1)?
                .narrow(1, 0, 4)?
                .conv2d(&v[2], None, 1, 0, 1, 1)?
                .flatten(2, 3)?
                .log_softmax(-1)
        },
        &[
            randn(&[2, 3, 8, 8], 90),
            randn(&[4, 3, 3, 3], 91).mul_scalar(0.3)?,
            randn(&[2, 4, 1, 1], 92).mul_scalar(0.3)?,
        ],
        &GradCheck { max_checks: 16, ..GradCheck::default() },
    );

    // AVX2 16-wide + 8-wide + tail + broadcast paths ([2, 29]).
    let (vx, pos, vb) =
        (grid(&[2, 29], 95), uniform(&[2, 29], 0.5, 3.0, 96), uniform(&[1, 29], -1.0, 1.0, 97));
    let mask = uniform(&[2, 29], -1.0, 1.0, 98).gt_scalar(0.0)?;
    gcw1_each!(vx, opts; Tensor::relu, |x: &Tensor| x.leaky_relu(0.1), |x: &Tensor| x.clamp(-0.5, 0.5));
    gcw(|v| v[0].hardswish(), &[uniform(&[2, 29], -2.5, 2.5, 99)], &opts);
    gcw1_each!(pos, opts; Tensor::sqrt, Tensor::rsqrt, Tensor::recip, |x: &Tensor| x.rdiv_scalar(2.0));
    gcw(|v| v[0].add(&v[1])?.mul(&v[0])?.div(&v[2]), &[vx.clone(), vb.clone(), pos], &opts);
    gcw(|v| v[0].maximum(&v[1]), &[grid(&[2, 29], 100), grid(&[1, 29], 101).add_scalar(0.05)?], &opts);
    gcw(|v| v[0].minimum(&v[1]), &[grid(&[2, 29], 102), grid(&[1, 29], 103).add_scalar(0.05)?], &opts);
    gcw(|v| mask.where_cond(&v[0], &v[1]), &[vx, vb], &opts);
    Ok(())
}
