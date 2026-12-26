//! Unary, binary (broadcasting) and `where` ops with their gradients.

use folo_core::backend::UnaryOp as U;
use folo_core::{Conv2dParams, DType, Result, Tensor};

use super::fixtures::{assert_close_t, check, check_one, dev, randn, uniform};
use crate::tests::on_dev;

#[test]
fn unary_ops_and_gradients() {
    let dev = dev!();
    let ops = [
        U::Neg,
        U::Abs,
        U::Exp,
        U::Log,
        U::Sqrt,
        U::Rsqrt,
        U::Recip,
        U::Square,
        U::Sin,
        U::Cos,
        U::Tanh,
        U::Sigmoid,
        U::Silu,
        U::Gelu,
        U::Relu,
        U::LeakyRelu(0.1),
        U::Hardswish,
        U::Softplus,
        U::Clamp(-0.5, 0.7),
        U::PowScalar(2.0),
        U::PowScalar(0.5),
        U::PowScalar(3.0),
        U::PowScalar(-1.5),
        U::AddScalar(0.5),
        U::MulScalar(-2.0),
        U::RSubScalar(1.0),
        U::RDivScalar(2.0),
        U::DivScalar(4.0),
        U::MaxScalar(0.1),
        U::MinScalar(-0.1),
        U::Floor,
        U::Ceil,
        U::Round,
        U::Sign,
    ];
    for (shape, seed) in [([7usize, 9], 1u64), ([4, 16], 2)] {
        let (x, pos) = (uniform(&shape, -4.0, 4.0, seed), uniform(&shape, 0.1, 4.0, seed + 10));
        for op in ops {
            let inp = if matches!(op, U::Log | U::Sqrt | U::Rsqrt | U::PowScalar(0.5) | U::PowScalar(-1.5)) {
                &pos
            } else {
                &x
            };
            let what = format!("{op:?} {shape:?}");
            check_one(dev, inp, 1e-5, 1e-5, &what, |t| t.unary(op));
            check_one(dev, inp, 1e-5, 1e-5, &format!("{what} transposed"), |t| t.t()?.unary(op));
        }
    }
    let sv = [0.5f32, -0.5, 1.5, -2.5, 2.4999998, 0.0, -0.0, f32::NAN, 100.0, -100.0, 20.0, -20.0];
    let s = Tensor::from_slice(&sv, [12]).unwrap();
    for op in
        [U::Round, U::Sign, U::Relu, U::Abs, U::Floor, U::Ceil, U::Sigmoid, U::Tanh, U::Gelu, U::Softplus]
    {
        assert_close_t(
            &on_dev(s.clone(), dev).unary(op).unwrap(),
            &s.unary(op).unwrap(),
            1e-6,
            1e-6,
            &format!("{op:?} special"),
        );
    }
    let ev = [f32::NEG_INFINITY, -1e20f32, -20.0, -10.0, 0.0, 10.0, 20.0, 1e20, f32::INFINITY, f32::NAN];
    let ext = Tensor::from_slice(&ev, [10]).unwrap();
    let (ec, eg) = (ext.clone().requires_grad_(), on_dev(ext, dev).detach().requires_grad_());
    let (yc, yg, g1) = (ec.gelu().unwrap(), eg.gelu().unwrap(), Tensor::ones([10]));
    assert_close_t(&yg, &yc, 1e-6, 1e-6, "gelu extreme fwd");
    assert_close_t(
        yg.backward_with(&on_dev(g1.clone(), dev)).unwrap().get(&eg).unwrap(),
        yc.backward_with(&g1).unwrap().get(&ec).unwrap(),
        1e-6,
        1e-6,
        "gelu extreme bwd",
    );
    let gelu = crate::kernels::elementwise::UnaryOp::Gelu;
    assert_eq!((gelu.apply(f32::NEG_INFINITY), gelu.apply(f32::INFINITY)), (0.0, f32::INFINITY));

    let (cx, cw, cb) = (
        uniform(&[2, 4, 6, 6], -15.0, 15.0, 99),
        uniform(&[8, 4, 3, 3], -0.5, 0.5, 100),
        uniform(&[8], -1.0, 1.0, 101),
    );
    let p = Conv2dParams { stride: [1, 1], padding: [1, 1], dilation: [1, 1], groups: 1 };
    let _ng = folo_core::no_grad();
    let gconv = on_dev(cx.clone(), dev)
        .conv2d_act(&on_dev(cw.clone(), dev), Some(&on_dev(cb.clone(), dev)), &p, Some(U::Gelu))
        .unwrap();
    assert_close_t(
        &gconv,
        &cx.conv2d_act(&cw, Some(&cb), &p, Some(U::Gelu)).unwrap(),
        1e-4,
        1e-4,
        "conv2d_act gelu",
    );
    let p1 = Conv2dParams::default();
    let inf_x =
        Tensor::from_slice(&[f32::NEG_INFINITY, -20.0, 0.0, 20.0, f32::INFINITY, f32::NAN], [1, 1, 1, 6])
            .unwrap();
    let w1 = Tensor::from_slice(&[1.0f32], [1, 1, 1, 1]).unwrap();
    let ginf =
        on_dev(inf_x.clone(), dev).conv2d_act(&on_dev(w1.clone(), dev), None, &p1, Some(U::Gelu)).unwrap();
    assert_close_t(
        &ginf,
        &inf_x.conv2d_act(&w1, None, &p1, Some(U::Gelu)).unwrap(),
        1e-6,
        1e-6,
        "conv2d_act gelu inf",
    );
}

#[test]
fn binary_ops_broadcasting() {
    let dev = dev!();
    let (a, b, pos, c) = (
        uniform(&[2, 3, 5], -3.0, 3.0, 4),
        uniform(&[3, 1], -3.0, 3.0, 5),
        uniform(&[2, 3, 5], 0.2, 3.0, 6),
        uniform(&[5], -2.0, 2.0, 7),
    );
    type Bin = fn(&Tensor, &Tensor) -> Result<Tensor>;
    for (name, l, r, f) in [
        ("add bcast", &a, &b, Tensor::add as Bin),
        ("sub bcast", &a, &b, Tensor::sub),
        ("mul bcast", &a, &c, Tensor::mul),
        ("div", &a, &pos, Tensor::div),
        ("pow", &pos, &b, Tensor::pow),
        ("maximum", &a, &c, Tensor::maximum),
        ("minimum", &a, &c, Tensor::minimum),
    ] {
        check(dev, &[l.clone(), r.clone()], 1e-5, 1e-5, name, |v| f(&v[0], &v[1]));
    }
    check(dev, &[a.clone(), b], 1e-5, 1e-5, "transposed lhs", |v| v[0].transpose(0, 2)?.mul(&v[1]));
    check_one(dev, &a, 1e-5, 1e-5, "scalar rhs", |t| t.add(&t.sum_all()?));
    check(dev, &[randn(&[2, 4, 6, 6], 8), randn(&[1, 4, 1, 1], 9)], 1e-5, 1e-5, "nchw bias", |v| {
        v[0].add(&v[1])?.mul(&v[1])
    });
    let p = Tensor::from_slice(&[1.0f32, 2.0, f32::NAN, -1.0, 0.0, 3.0], [2, 3]).unwrap();
    let q = Tensor::from_slice(&[1.0f32, 3.0, 2.0], [3]).unwrap();
    for (name, f) in [
        ("eq", Tensor::eq as Bin),
        ("ne", Tensor::ne),
        ("gt", Tensor::gt),
        ("ge", Tensor::ge),
        ("lt", Tensor::lt),
        ("le", Tensor::le),
        ("maximum", Tensor::maximum),
        ("minimum", Tensor::minimum),
    ] {
        check(dev, &[p.clone(), q.clone()], 0.0, 0.0, name, |v| f(&v[0].detach(), &v[1].detach()));
    }
    let (nb, ex) = (
        Tensor::from_slice(&[-2.0f32, -0.5, 0.0, -3.0], [4]).unwrap(),
        Tensor::from_slice(&[3.0f32, 2.0, -1.0, 0.5], [4]).unwrap(),
    );
    assert_close_t(
        &on_dev(nb.clone(), dev).pow(&on_dev(ex.clone(), dev)).unwrap(),
        &nb.pow(&ex).unwrap(),
        1e-6,
        1e-6,
        "pow special",
    );
}

#[test]
fn where_and_masks() {
    let (dev, a, b) = (dev!(), randn(&[3, 4], 10), randn(&[4], 11));
    check(dev, &[a.clone(), b.clone()], 0.0, 0.0, "where f32 mask", |v| {
        v[0].gt_scalar(0.0)?.where_cond(&v[0], &v[1])
    });
    check(dev, &[a.clone(), b], 0.0, 0.0, "where u8 mask", |v| {
        v[1].lt_scalar(0.2)?.to_dtype(DType::U8)?.where_cond(&v[0], &v[1].mul_scalar(3.0)?)
    });
    check_one(dev, &a, 0.0, 0.0, "masked_fill", |t| t.masked_fill(&t.t()?.t()?.gt_scalar(0.5)?, -7.0));
}

#[test]
fn broadcast_vec4_binary_and_where() {
    let dev = dev!();
    let (x, bf) = (randn(&[2, 5, 8, 8], 20), randn(&[1, 7, 1, 1], 21));
    check(dev, &[x.clone(), bf.clone()], 1e-5, 1e-5, "nchw vec4 bcast odd offset", |v| {
        let b = v[1].narrow(1, 1, 5)?;
        v[0].add(&b)?.mul(&b)
    });
    check(dev, &[bf, x.clone()], 1e-5, 1e-5, "lhs bcast vec4", |v| v[0].narrow(1, 1, 5)?.sub(&v[1]));
    check(dev, &[randn(&[5, 4], 22), randn(&[5, 1], 23)], 1e-5, 1e-5, "trailing 4 collapse", |v| {
        v[0].add(&v[1])
    });
    let (v128, s1) = (randn(&[130], 24), randn(&[1], 25));
    check(dev, &[v128.clone(), s1.clone()], 1e-5, 1e-5, "1d scalar bcast vec4", |v| {
        v[0].narrow(0, 0, 128)?.add(&v[1])
    });
    check(dev, &[v128, s1], 1e-5, 1e-5, "1d unaligned offset fallback", |v| {
        v[0].narrow(0, 2, 128)?.add(&v[1])
    });
    check(dev, &[randn(&[4, 1, 16], 26), randn(&[1, 3, 16], 27)], 1e-5, 1e-5, "outer bcast vec4", |v| {
        v[0].mul(&v[1])
    });

    let quad = [x, randn(&[2, 5, 8, 8], 28), randn(&[1, 5, 1, 1], 29), randn(&[1, 5, 1, 1], 30)];
    type Qf = fn(&[Tensor]) -> Result<Tensor>;
    let qcases: [(&str, f32, Qf); 4] = [
        ("where u8 vec4 dense", 0.0, |v| v[0].gt(&v[1])?.to_dtype(DType::U8)?.where_cond(&v[0], &v[1])),
        ("where u8 vec4 bcast cond+rhs", 1e-5, |v| {
            v[2].gt_scalar(0.0)?.to_dtype(DType::U8)?.where_cond(&v[0], &v[3])
        }),
        ("where f32 vec4 bcast lhs", 1e-5, |v| v[0].gt_scalar(0.0)?.where_cond(&v[3], &v[1])),
        ("where f32 vec4 bcast cond", 0.0, |v| v[2].gt_scalar(0.0)?.where_cond(&v[0], &v[1])),
    ];
    qcases.into_iter().for_each(|(nm, tol, f)| check(dev, &quad, tol, tol, nm, f));

    let tv = Tensor::from_slice(&[1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], [2, 4]).unwrap();
    let fv = Tensor::from_slice(&[-1.0f32, -2.0, -3.0, -4.0, -5.0, -6.0, -7.0, -8.0], [2, 4]).unwrap();
    let (tg, fg) = (on_dev(tv.clone(), dev), on_dev(fv.clone(), dev));
    for (cond, lbl) in [
        (
            Tensor::from_slice(&[0.0f32, -0.0, f32::NAN, 1.0, -0.0, 2.0, 0.0, f32::NAN], [2, 4]).unwrap(),
            "dense",
        ),
        (Tensor::from_slice(&[-0.0f32, f32::NAN], [2, 1]).unwrap(), "bcast"),
    ] {
        assert_close_t(
            &on_dev(cond.clone(), dev).where_cond(&tg, &fg).unwrap(),
            &cond.where_cond(&tv, &fv).unwrap(),
            0.0,
            0.0,
            &format!("where f32 special bits {lbl} vec4"),
        );
    }
}
