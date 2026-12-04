//! Unary, binary (broadcasting) and `where` ops with their gradients.

use folo_core::backend::UnaryOp as U;
use folo_core::{DType, Result, Tensor};

use super::fixtures::{assert_close_t, check, check_one, dev, randn, uniform};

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
            let input = if matches!(op, U::Log | U::Sqrt | U::Rsqrt | U::PowScalar(0.5) | U::PowScalar(-1.5))
            {
                &pos
            } else {
                &x
            };
            let what = format!("{op:?} {shape:?}");
            check_one(dev, input, 1e-5, 1e-5, &what, |t| t.unary(op));
            check_one(dev, input, 1e-5, 1e-5, &format!("{what} transposed"), |t| t.t()?.unary(op));
        }
    }
    let s = Tensor::from_slice(
        &[0.5f32, -0.5, 1.5, -2.5, 2.4999998, 0.0, -0.0, f32::NAN, 100.0, -100.0, 20.0, -20.0],
        [12],
    )
    .unwrap();
    for op in
        [U::Round, U::Sign, U::Relu, U::Abs, U::Floor, U::Ceil, U::Sigmoid, U::Tanh, U::Gelu, U::Softplus]
    {
        assert_close_t(
            &s.to_device(dev).unwrap().unary(op).unwrap(),
            &s.unary(op).unwrap(),
            1e-6,
            1e-6,
            &format!("{op:?} special values"),
        );
    }
    // GELU saturation guard on extreme values (+/-20, +/-1e20, +/-inf, NaN) in forward and backward.
    let ext = Tensor::from_slice(
        &[f32::NEG_INFINITY, -1e20f32, -20.0, -10.0, 0.0, 10.0, 20.0, 1e20, f32::INFINITY, f32::NAN],
        [10],
    )
    .unwrap();
    let (ec, eg) = (ext.clone().requires_grad_(), ext.to_device(dev).unwrap().detach().requires_grad_());
    let (yc, yg) = (ec.gelu().unwrap(), eg.gelu().unwrap());
    assert_close_t(&yg, &yc, 1e-6, 1e-6, "gelu extreme fwd");
    let g_ones = Tensor::ones([10]);
    let (dc, dg) = (
        yc.backward_with(&g_ones).unwrap().get(&ec).unwrap().clone(),
        yg.backward_with(&g_ones.to_device(dev).unwrap()).unwrap().get(&eg).unwrap().clone(),
    );
    assert_close_t(&dg, &dc, 1e-6, 1e-6, "gelu extreme bwd");
    assert_eq!(crate::kernels::elementwise::UnaryOp::Gelu.apply(f32::NEG_INFINITY), 0.0);
    assert_eq!(crate::kernels::elementwise::UnaryOp::Gelu.apply(f32::INFINITY), f32::INFINITY);

    // Fused conv2d_act with GELU (exercises unary_fn.wgsl case 11u + convert::conv_act), including +/-inf.
    let cx = uniform(&[2, 4, 6, 6], -15.0, 15.0, 99);
    let cw = uniform(&[8, 4, 3, 3], -0.5, 0.5, 100);
    let cb = uniform(&[8], -1.0, 1.0, 101);
    let p = folo_core::Conv2dParams { stride: [1, 1], padding: [1, 1], dilation: [1, 1], groups: 1 };
    let _ng = folo_core::no_grad();
    assert_close_t(
        &cx.to_device(dev)
            .unwrap()
            .conv2d_act(&cw.to_device(dev).unwrap(), Some(&cb.to_device(dev).unwrap()), &p, Some(U::Gelu))
            .unwrap(),
        &cx.conv2d_act(&cw, Some(&cb), &p, Some(U::Gelu)).unwrap(),
        1e-4,
        1e-4,
        "conv2d_act gelu",
    );
    let p1 = folo_core::Conv2dParams { stride: [1, 1], padding: [0, 0], dilation: [1, 1], groups: 1 };
    let inf_x =
        Tensor::from_slice(&[f32::NEG_INFINITY, -20.0, 0.0, 20.0, f32::INFINITY, f32::NAN], [1, 1, 1, 6])
            .unwrap();
    let w1 = Tensor::from_slice(&[1.0f32], [1, 1, 1, 1]).unwrap();
    assert_close_t(
        &inf_x
            .to_device(dev)
            .unwrap()
            .conv2d_act(&w1.to_device(dev).unwrap(), None, &p1, Some(U::Gelu))
            .unwrap(),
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
    check(dev, &[a.clone(), b.clone()], 1e-5, 1e-5, "add bcast", |v| v[0].add(&v[1]));
    check(dev, &[a.clone(), b.clone()], 1e-5, 1e-5, "sub bcast", |v| v[0].sub(&v[1]));
    check(dev, &[a.clone(), c.clone()], 1e-5, 1e-5, "mul bcast", |v| v[0].mul(&v[1]));
    check(dev, &[a.clone(), pos.clone()], 1e-5, 1e-5, "div", |v| v[0].div(&v[1]));
    check(dev, &[pos, b.clone()], 1e-5, 1e-5, "pow", |v| v[0].pow(&v[1]));
    check(dev, &[a.clone(), c.clone()], 1e-5, 1e-5, "maximum", |v| v[0].maximum(&v[1]));
    check(dev, &[a.clone(), c], 1e-5, 1e-5, "minimum", |v| v[0].minimum(&v[1]));
    check(dev, &[a.clone(), b], 1e-5, 1e-5, "transposed lhs", |v| v[0].transpose(0, 2)?.mul(&v[1]));
    check_one(dev, &a, 1e-5, 1e-5, "scalar rhs", |t| t.add(&t.sum_all()?));
    check(dev, &[randn(&[2, 4, 6, 6], 8), randn(&[1, 4, 1, 1], 9)], 1e-5, 1e-5, "nchw bias", |v| {
        v[0].add(&v[1])?.mul(&v[1])
    });
    let p = Tensor::from_slice(&[1.0f32, 2.0, f32::NAN, -1.0, 0.0, 3.0], [2, 3]).unwrap();
    let q = Tensor::from_slice(&[1.0f32, 3.0, 2.0], [3]).unwrap();
    for (name, f) in [
        ("eq", Tensor::eq as fn(&Tensor, &Tensor) -> Result<Tensor>),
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
    let nb = Tensor::from_slice(&[-2.0f32, -0.5, 0.0, -3.0], [4]).unwrap();
    let ex = Tensor::from_slice(&[3.0f32, 2.0, -1.0, 0.5], [4]).unwrap();
    assert_close_t(
        &nb.to_device(dev).unwrap().pow(&ex.to_device(dev).unwrap()).unwrap(),
        &nb.pow(&ex).unwrap(),
        1e-6,
        1e-6,
        "pow special",
    );
}

#[test]
fn where_and_masks() {
    let dev = dev!();
    let (a, b) = (randn(&[3, 4], 10), randn(&[4], 11));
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
    let (x, bias_full) = (randn(&[2, 5, 8, 8], 20), randn(&[1, 7, 1, 1], 21));
    check(dev, &[x.clone(), bias_full.clone()], 1e-5, 1e-5, "nchw vec4 bcast odd offset", |v| {
        let b = v[1].narrow(1, 1, 5)?;
        v[0].add(&b)?.mul(&b)
    });
    check(dev, &[bias_full, x.clone()], 1e-5, 1e-5, "lhs bcast vec4", |v| v[0].narrow(1, 1, 5)?.sub(&v[1]));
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

    let (y, c_ch, val_ch) = (randn(&[2, 5, 8, 8], 28), randn(&[1, 5, 1, 1], 29), randn(&[1, 5, 1, 1], 30));
    let quad = [x, y, c_ch, val_ch];
    check(dev, &quad, 0.0, 0.0, "where u8 vec4 dense", |v| {
        v[0].gt(&v[1])?.to_dtype(DType::U8)?.where_cond(&v[0], &v[1])
    });
    check(dev, &quad, 1e-5, 1e-5, "where u8 vec4 bcast cond+rhs", |v| {
        v[2].gt_scalar(0.0)?.to_dtype(DType::U8)?.where_cond(&v[0], &v[3])
    });
    check(dev, &quad, 1e-5, 1e-5, "where f32 vec4 bcast lhs", |v| {
        v[0].gt_scalar(0.0)?.where_cond(&v[3], &v[1])
    });
    check(dev, &quad, 0.0, 0.0, "where f32 vec4 bcast cond", |v| {
        v[2].gt_scalar(0.0)?.where_cond(&v[0], &v[1])
    });

    let t_val = Tensor::from_slice(&[1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], [2, 4]).unwrap();
    let f_val = Tensor::from_slice(&[-1.0f32, -2.0, -3.0, -4.0, -5.0, -6.0, -7.0, -8.0], [2, 4]).unwrap();
    let (tg, fg) = (t_val.to_device(dev).unwrap(), f_val.to_device(dev).unwrap());
    for (cond, label) in [
        (
            Tensor::from_slice(&[0.0f32, -0.0, f32::NAN, 1.0, -0.0, 2.0, 0.0, f32::NAN], [2, 4]).unwrap(),
            "dense",
        ),
        (Tensor::from_slice(&[-0.0f32, f32::NAN], [2, 1]).unwrap(), "bcast"),
    ] {
        assert_close_t(
            &cond.to_device(dev).unwrap().where_cond(&tg, &fg).unwrap(),
            &cond.where_cond(&t_val, &f_val).unwrap(),
            0.0,
            0.0,
            &format!("where f32 special bits {label} vec4"),
        );
    }
}
