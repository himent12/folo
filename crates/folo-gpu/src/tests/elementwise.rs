//! Unary, broadcasting binary, pow special cases, and fused bias + activation against CPU references.

use super::{Rng, close, gpu, tensor};
use crate::kernels::elementwise::broadcast_shape;
use crate::{BinaryOp, UnaryOp};

#[test]
fn unary_ops_match_cpu() {
    use UnaryOp::*;
    let ops = [
        Identity,
        Exp,
        Log,
        Sqrt,
        Rsqrt,
        Neg,
        Abs,
        Sigmoid,
        Silu,
        Relu,
        Tanh,
        Gelu,
        LeakyRelu(0.1),
        Hardswish,
        Hardsigmoid,
        Square,
        Recip,
        Sin,
        Cos,
        Floor,
        Ceil,
        Relu6,
    ];
    let (ctx, mut rng) = (gpu!(), Rng::new(1));
    for n in [1027, 1024, 1] {
        for op in ops {
            let x = match op {
                Log | Sqrt | Rsqrt | Recip => rng.vec(n, 0.05, 8.0),
                Exp => rng.vec(n, -10.0, 10.0),
                _ => rng.vec(n, -8.0, 8.0),
            };
            let want: Vec<f32> = x.iter().map(|&v| op.apply(v)).collect();
            let atol = if matches!(op, Sin | Cos) { 1e-5 } else { 2e-6 };
            close(&tensor(&ctx, &x, &[n]).unary(op).unwrap().to_vec().unwrap(), &want, atol, 2e-6);
        }
    }
}

#[test]
fn unary_extremes_are_finite() {
    let (ctx, x) = (gpu!(), [-1e4f32, -100.0, -30.0, 0.0, 30.0, 100.0, 1e4]);
    for op in [UnaryOp::Sigmoid, UnaryOp::Silu, UnaryOp::Tanh, UnaryOp::Gelu] {
        let got = tensor(&ctx, &x, &[7]).unary(op).unwrap().to_vec().unwrap();
        let want: Vec<f32> = x.iter().map(|&v| op.apply(v)).collect();
        assert!(got.iter().all(|v| v.is_finite()), "{op:?}: {got:?}");
        close(&got, &want, 1e-5, 1e-6);
    }
}

fn cpu_binary(op: BinaryOp, a: &[f32], sa: &[usize], b: &[f32], sb: &[usize]) -> (Vec<f32>, Vec<usize>) {
    let out = broadcast_shape(sa, sb).unwrap();
    let r = out.len();
    let pa = [vec![1; r - sa.len()], sa.to_vec()].concat();
    let pb = [vec![1; r - sb.len()], sb.to_vec()].concat();
    let res = (0..out.iter().product())
        .map(|i| {
            let (mut rem, mut ia, mut ib, mut st_a, mut st_b) = (i, 0, 0, 1, 1);
            for d in (0..r).rev() {
                let c = rem % out[d];
                rem /= out[d];
                ia += usize::from(pa[d] != 1) * c * st_a;
                ib += usize::from(pb[d] != 1) * c * st_b;
                (st_a, st_b) = (st_a * pa[d], st_b * pb[d]);
            }
            op.apply(a[ia], b[ib])
        })
        .collect();
    (res, out)
}

#[test]
fn binary_broadcasting_matches_cpu() {
    let (ctx, mut rng) = (gpu!(), Rng::new(2));
    let cases: &[(&[usize], &[usize])] = &[
        (&[1000], &[1000]),
        (&[1024], &[1024]),
        (&[1024], &[1]),
        (&[1], &[1024]),
        (&[2, 4, 8, 8], &[1, 4, 1, 1]),
        (&[1, 4, 1, 1], &[2, 4, 8, 8]),
        (&[4, 1, 16], &[1, 3, 16]),
        (&[3, 4], &[3, 1]),
        (&[2, 3, 5, 7], &[1, 3, 1, 1]),
        (&[4, 1, 6], &[5, 1]),
        (&[7], &[1]),
        (&[1], &[3, 4]),
        (&[2, 3, 4, 5, 6], &[3, 1, 5, 1]),
        (&[1, 1, 1], &[1]),
        (&[3, 1, 2, 1, 2, 1, 2, 1], &[1, 2, 1, 2, 1, 2, 1, 2]),
    ];
    for op in [BinaryOp::Add, BinaryOp::Sub, BinaryOp::Mul, BinaryOp::Div, BinaryOp::Max, BinaryOp::Min] {
        for &(sa, sb) in cases {
            let a = rng.vec(sa.iter().product(), -4.0, 4.0);
            let mut b = rng.vec(sb.iter().product(), -4.0, 4.0);
            if op == BinaryOp::Div {
                b.iter_mut().filter(|v| v.abs() < 0.1).for_each(|v| *v = 0.5);
            }
            let (want, shape) = cpu_binary(op, &a, sa, &b, sb);
            let got = tensor(&ctx, &a, sa).binary(op, &tensor(&ctx, &b, sb)).unwrap();
            assert_eq!(got.shape(), shape.as_slice());
            close(&got.to_vec().unwrap(), &want, 1e-6, 1e-6);
        }
    }
    assert!(tensor(&ctx, &[1.0; 6], &[2, 3]).add(&tensor(&ctx, &[1.0; 4], &[4])).is_err());
}

#[test]
fn pow_follows_powf() {
    let ctx = gpu!();
    let pow = |x: &[f32], sx: &[usize], y: &[f32], sy: &[usize]| {
        tensor(&ctx, x, sx).binary(BinaryOp::Pow, &tensor(&ctx, y, sy)).unwrap().to_vec().unwrap()
    };
    let a = [2.0f32, -2.0, -2.0, -2.0, 0.0, 0.0, 0.0, 3.0, 0.5, -0.5, 4.0, -8.0];
    let b = [3.0f32, 3.0, 2.0, 0.5, 2.0, 0.0, -1.0, 0.0, -2.0, -3.0, 0.5, 1.0 / 3.0];
    let want: Vec<f32> = a.iter().zip(&b).map(|(x, y)| x.powf(*y)).collect();
    close(&pow(&a, &[12], &b, &[12]), &want, 1e-5, 1e-5);

    let (inf, nan) = (f32::INFINITY, f32::NAN);
    let xs = [
        -0.0f32, -0.0, -0.0, 0.0, 1.0, 1.0, nan, nan, nan, 2.0, -1.0, -1.0, 0.5, 0.5, 2.0, -2.0, -inf, -inf,
        -inf, -inf, inf, inf, -2.0, -8.0, -0.5,
    ];
    let ys = [
        -3.0f32, 3.0, 2.0, -2.5, inf, nan, 0.0, -0.0, 2.0, nan, inf, -inf, inf, -inf, inf, -inf, 3.0, -3.0,
        2.0, -0.5, -1.0, 0.5, 0.5, 3.0, -3.0,
    ];
    for ((&x, &y), g) in xs.iter().zip(&ys).zip(pow(&xs, &[xs.len()], &ys, &[ys.len()])) {
        let w = x.powf(y);
        let ok = if w.is_nan() {
            g.is_nan()
        } else if w == 0.0 || w.is_infinite() {
            g.to_bits() == w.to_bits()
        } else {
            (g - w).abs() <= 1e-5 * w.abs()
        };
        assert!(ok, "pow({x}, {y}): got {g}, want {w}");
    }
    let mut rng = Rng::new(3);
    let (x, e) = (rng.vec(4 * 33, 0.1, 3.0), rng.vec(33, -2.0, 2.0));
    close(&pow(&x, &[4, 33], &e, &[33]), &cpu_binary(BinaryOp::Pow, &x, &[4, 33], &e, &[33]).0, 1e-5, 1e-5);
}

#[test]
fn bias_activation_fused() {
    let (ctx, mut rng) = (gpu!(), Rng::new(4));
    for (shape, dim) in [(&[2usize, 5, 3, 3][..], 1), (&[2, 6, 4, 4], 1), (&[7, 12], 1), (&[3, 9], 1)] {
        let (n, c, inner): (usize, usize, usize) =
            (shape.iter().product(), shape[dim], shape[dim + 1..].iter().product());
        let (x, bias) = (rng.vec(n, -3.0, 3.0), rng.vec(c, -1.0, 1.0));
        let (gx, gb) = (tensor(&ctx, &x, shape), tensor(&ctx, &bias, &[c]));
        for act in [UnaryOp::Silu, UnaryOp::Relu, UnaryOp::Identity, UnaryOp::LeakyRelu(0.2)] {
            let want_b: Vec<f32> = (0..n).map(|i| act.apply(x[i] + bias[(i / inner) % c])).collect();
            let want: Vec<f32> = x.iter().map(|&v| act.apply(v)).collect();
            close(&gx.bias_act(Some(&gb), dim, act).unwrap().to_vec().unwrap(), &want_b, 1e-6, 1e-6);
            close(&gx.bias_act(None, dim, act).unwrap().to_vec().unwrap(), &want, 1e-6, 1e-6);
        }
    }
}
