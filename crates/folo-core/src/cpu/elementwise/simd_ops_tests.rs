//! Exhaustive bitwise correctness and edge-case tests for AVX2 elementwise activations, math/arithmetic ops,
//! binary ops, bias epilogues, and `where_cond` kernels.

use super::tests::{assert_bits_eq, assert_same_val, check_bias_segments};
use super::*;
use crate::Shape;

fn check_2op_layouts(
    xs: &[f32],
    ys: &[f32],
    (rows, cols, stride, off_u, off_bc): (usize, usize, usize, usize, usize),
    eval: impl Fn(&[f32], &Layout, &[f32], &Layout) -> Vec<f32>,
    scalar: impl Fn(f32, f32) -> f32,
    tag: &str,
) {
    let l_u = Layout::new(Shape::new(&[rows, cols]), vec![stride, 1].into(), off_u);
    let l_bc = Layout::new(Shape::new(&[rows, cols]), vec![1, 0].into(), off_bc);
    let l_t = Layout::new(Shape::new(&[cols, rows]), vec![1, stride].into(), off_u);
    let l_empty = Layout::contiguous(Shape::new(&[0, cols]));
    let (g11, g10, g01, g00, gtt) = (
        eval(xs, &l_u, ys, &l_u),
        eval(xs, &l_u, ys, &l_bc),
        eval(xs, &l_bc, ys, &l_u),
        eval(xs, &l_bc, ys, &l_bc),
        eval(xs, &l_t, ys, &l_t),
    );
    assert!(eval(&[], &l_empty, &[], &l_empty).is_empty());
    for r in 0..rows {
        for c in 0..cols {
            let idx = r * cols + c;
            let (xu, yu, xb, yb) =
                (xs[off_u + r * stride + c], ys[off_u + r * stride + c], xs[off_bc + r], ys[off_bc + r]);
            assert_same_val(g11[idx], scalar(xu, yu), &format!("{tag} (1,1)"));
            assert_same_val(g10[idx], scalar(xu, yb), &format!("{tag} (1,0)"));
            assert_same_val(g01[idx], scalar(xb, yu), &format!("{tag} (0,1)"));
            assert_same_val(g00[idx], scalar(xb, yb), &format!("{tag} (0,0)"));
            assert_same_val(gtt[c * rows + r], scalar(xu, yu), &format!("{tag} trans"));
        }
    }
}

fn edge_f32_values() -> Vec<f32> {
    let mut v = vec![
        f32::NEG_INFINITY,
        f32::MIN,
        -1e20,
        -100.0,
        -3.5,
        -3.0,
        -2.999_999_5,
        -1.0,
        -0.5,
        -f32::MIN_POSITIVE,
        -f32::from_bits(1),
        -0.0,
        0.0,
        f32::from_bits(1),
        f32::MIN_POSITIVE,
        0.25,
        0.5,
        1.0,
        2.999_999_5,
        3.0,
        3.5,
        100.0,
        1e20,
        f32::MAX,
        f32::INFINITY,
        f32::NAN,
        f32::from_bits(0x7fc0_1234),
        f32::from_bits(0xffc0_4321),
    ];
    while v.len() < 45 {
        v.push((v.len() as f32 * 0.67).sin() * 5.0);
    }
    v
}

fn scalar_unary_ref(op: UnaryOp, v: f32) -> f32 {
    use UnaryOp::*;
    match op {
        Neg => -v,
        Abs => v.abs(),
        Sqrt | PowScalar(0.5) => v.sqrt(),
        Rsqrt => 1.0 / v.sqrt(),
        Recip => 1.0 / v,
        Square | PowScalar(2.0) => v * v,
        Relu => max_num(v, 0.0),
        LeakyRelu(a) => {
            if v > 0.0 {
                v
            } else {
                a * v
            }
        }
        Hardswish => hardswish_scalar(v),
        Clamp(lo, hi) => min_num(max_num(v, lo), hi),
        AddScalar(c) => v + c,
        MulScalar(c) => v * c,
        RSubScalar(c) => c - v,
        RDivScalar(c) => c / v,
        DivScalar(c) => v / c,
        MaxScalar(c) => max_num(v, c),
        MinScalar(c) => min_num(v, c),
        Floor => v.floor(),
        Ceil => v.ceil(),
        Round => v.round(),
        Sign => sign(v),
        _ => unreachable!(),
    }
}

fn scalar_unary_bwd_ref(op: UnaryOp, x: f32, g: f32) -> f32 {
    use UnaryOp::*;
    match op {
        Neg | RSubScalar(_) => -g,
        Abs => g * sign(x),
        AddScalar(_) => g,
        MulScalar(c) => g * c,
        DivScalar(c) => g / c,
        RDivScalar(c) => -(g * (c / x)) / x,
        Sqrt => g * 0.5 / x.sqrt(),
        Rsqrt => -0.5 * g / x.sqrt() / x,
        Recip => -(g / x) / x,
        Square => 2.0 * x * g,
        Relu => {
            if x > 0.0 {
                g
            } else {
                0.0
            }
        }
        LeakyRelu(a) => {
            if x > 0.0 {
                g
            } else {
                a * g
            }
        }
        Hardswish => hardswish_bwd_scalar(x, g),
        Clamp(lo, hi) => {
            if x >= lo && x <= hi {
                g
            } else {
                0.0
            }
        }
        MaxScalar(c) => {
            if x >= c {
                g
            } else {
                0.0
            }
        }
        MinScalar(c) => {
            if x <= c {
                g
            } else {
                0.0
            }
        }
        _ => unreachable!(),
    }
}

fn scalar_binary_ref(op: BinaryOp, a: f32, b: f32) -> f32 {
    use BinaryOp::*;
    match op {
        Add => a + b,
        Sub => a - b,
        Mul => a * b,
        Div => a / b,
        Maximum => max_num(a, b),
        Minimum => min_num(a, b),
        Eq => mask(a == b),
        Ne => mask(a != b),
        Gt => mask(a > b),
        Ge => mask(a >= b),
        Lt => mask(a < b),
        Le => mask(a <= b),
        _ => unreachable!(),
    }
}

#[test]
fn avx2_unary_ops_bit_exact_across_edges_tails_and_layouts() {
    use UnaryOp::*;
    let ops = [
        Neg,
        Abs,
        Sqrt,
        Rsqrt,
        Recip,
        Square,
        Relu,
        LeakyRelu(0.01),
        LeakyRelu(-0.2),
        Hardswish,
        Clamp(-1.5, 2.5),
        Clamp(-0.0, 0.0),
        Clamp(0.0, 0.0),
        Clamp(f32::NAN, 1.0),
        Clamp(-1.0, f32::NAN),
        PowScalar(2.0),
        PowScalar(0.5),
        AddScalar(1.25),
        MulScalar(-0.75),
        RSubScalar(3.0),
        RDivScalar(2.5),
        DivScalar(0.5),
        MaxScalar(0.0),
        MaxScalar(-0.0),
        MaxScalar(f32::NAN),
        MinScalar(0.0),
        MinScalar(-0.0),
        MinScalar(f32::NAN),
        Floor,
        Ceil,
        Round,
        Sign,
    ];
    let xs = edge_f32_values();
    let (rows, cols, stride) = (2usize, 19usize, 22usize);
    let l_unit = Layout::new(Shape::new(&[rows, cols]), vec![stride, 1].into(), 1);
    let l_bc = Layout::new(Shape::new(&[rows, cols]), vec![1, 0].into(), 3);
    let l_trans = Layout::new(Shape::new(&[cols, rows]), vec![1, stride].into(), 1);
    for &op in &ops {
        for len in 0..=33 {
            let got = unary(op, &xs[..len], &Layout::contiguous(Shape::new(&[len])));
            assert_eq!(got.len(), len);
            for (i, &y) in got.iter().enumerate() {
                assert_same_val(y, scalar_unary_ref(op, xs[i]), &format!("{op:?} len={len} i={i}"));
            }
        }
        let (got_u, got_b, got_t) =
            (unary(op, &xs, &l_unit), unary(op, &xs, &l_bc), unary(op, &xs, &l_trans));
        for r in 0..rows {
            for c in 0..cols {
                let want = scalar_unary_ref(op, xs[1 + r * stride + c]);
                assert_same_val(got_u[r * cols + c], want, &format!("{op:?} unit"));
                assert_same_val(got_t[c * rows + r], want, &format!("{op:?} trans"));
                assert_same_val(got_b[r * cols + c], scalar_unary_ref(op, xs[3 + r]), &format!("{op:?} bc"));
            }
        }
    }

    let n_par = PAR_MIN + 29;
    let x_par: Vec<f32> = (0..n_par).map(|i| xs[i % xs.len()]).collect();
    let l_par = Layout::contiguous(Shape::new(&[n_par]));
    for op in
        [Relu, LeakyRelu(0.1), Hardswish, Clamp(-1.0, 1.0), Sqrt, Rsqrt, Recip, Floor, Ceil, Round, Sign]
    {
        let got = unary(op, &x_par, &l_par);
        for i in 0..n_par {
            assert_same_val(got[i], scalar_unary_ref(op, x_par[i]), &format!("par {op:?} i={i}"));
        }
    }

    let mut round_edges = vec![
        0.0f32,
        -0.0,
        f32::from_bits(1),
        -f32::from_bits(1),
        f32::MIN_POSITIVE,
        -f32::MIN_POSITIVE,
        f32::from_bits(0x3eff_fffe),
        f32::from_bits(0x3eff_ffff),
        -f32::from_bits(0x3eff_ffff),
        0.5,
        -0.5,
        f32::from_bits(0x3f00_0001),
        -f32::from_bits(0x3f00_0001),
        1.0 - f32::EPSILON * 0.5,
        -(1.0 - f32::EPSILON * 0.5),
        1.0,
        -1.0,
        f32::from_bits(0x3fbf_ffff),
        -f32::from_bits(0x3fbf_ffff),
        1.5,
        -1.5,
        2.5,
        -2.5,
        4_194_303.0 + 0.25,
        4_194_303.5,
        4_194_303.0 + 0.75,
        4_194_304.0,
        4_194_304.5,
        -4_194_304.5,
        8_388_607.0,
        8_388_607.5,
        -8_388_607.5,
        8_388_608.0,
        -8_388_608.0,
        8_388_609.0,
        -8_388_609.0,
        16_777_216.0,
        -16_777_216.0,
        f32::MAX,
        f32::MIN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        -f32::NAN,
    ];
    while round_edges.len() % 16 != 13 {
        round_edges.push((round_edges.len() as f32) * 0.25 - 10.5);
    }
    let l_re = Layout::contiguous(Shape::new(&[round_edges.len()]));
    for op in [Floor, Ceil, Round, Sign] {
        for (i, (&g, &x)) in unary(op, &round_edges, &l_re).iter().zip(&round_edges).enumerate() {
            assert_same_val(g, scalar_unary_ref(op, x), &format!("edge {op:?} i={i}"));
        }
    }
}

#[test]
fn avx2_unary_backward_bit_exact_across_edges_and_broadcasts() {
    use UnaryOp::*;
    let ops = [
        Neg,
        Abs,
        AddScalar(1.0),
        MulScalar(-2.5),
        RSubScalar(4.0),
        RDivScalar(3.0),
        DivScalar(2.0),
        Sqrt,
        Rsqrt,
        Recip,
        Square,
        Relu,
        LeakyRelu(0.05),
        Hardswish,
        Clamp(-1.5, 2.5),
        Clamp(f32::NAN, 1.0),
        MaxScalar(-0.0),
        MinScalar(0.0),
    ];
    let xs = edge_f32_values();
    let gs: Vec<f32> = (0..xs.len()).map(|i| xs[(i * 7 + 3) % xs.len()]).collect();
    for &op in &ops {
        for len in 0..=25 {
            let l = Layout::contiguous(Shape::new(&[len]));
            let got = unary_backward(op, &xs[..len], &l, &gs[..len], &l);
            for i in 0..len {
                assert_same_val(
                    got[i],
                    scalar_unary_bwd_ref(op, xs[i], gs[i]),
                    &format!("bwd {op:?} len={len}"),
                );
            }
        }
        check_2op_layouts(
            &xs,
            &gs,
            (2, 19, 22, 1, 2),
            |x, lx, g, lg| unary_backward(op, x, lx, g, lg),
            |x, g| scalar_unary_bwd_ref(op, x, g),
            &format!("bwd {op:?}"),
        );
    }
}

#[test]
fn avx2_bias_act_inplace_matches_scalar_across_segments() {
    let xs = edge_f32_values();
    for bias in [-1.5f32, 0.0, 0.25] {
        for op in [None, Some(UnaryOp::Relu), Some(UnaryOp::LeakyRelu(0.1)), Some(UnaryOp::Hardswish)] {
            check_bias_segments(&xs, op, bias, 19, |x| match op {
                None if bias == 0.0 => x,
                None => x + bias,
                Some(u) => scalar_unary_ref(u, x + bias),
            });
        }
    }
}

#[test]
fn avx2_binary_ops_bit_exact_across_all_pairs_and_layouts() {
    use BinaryOp::*;
    let ops = [Add, Sub, Mul, Div, Maximum, Minimum, Eq, Ne, Gt, Ge, Lt, Le];
    let atoms = [
        f32::NEG_INFINITY,
        f32::MIN,
        -2.5,
        -1e-30,
        -f32::from_bits(1),
        -0.0,
        0.0,
        f32::from_bits(1),
        1e-30,
        f32::MIN_POSITIVE,
        2.5,
        42.25,
        f32::MAX,
        f32::INFINITY,
        f32::NAN,
        f32::from_bits(0x7fc0_1111),
    ];
    let (mut a_all, mut b_all) = (
        Vec::with_capacity(atoms.len() * atoms.len() + 15),
        Vec::with_capacity(atoms.len() * atoms.len() + 15),
    );
    for &x in &atoms {
        for &y in &atoms {
            a_all.push(x);
            b_all.push(y);
        }
    }
    for k in 0..15 {
        a_all.push((k as f32) - 5.0);
        b_all.push(2.0 - (k as f32) * 0.5);
    }
    assert_eq!(a_all.len() % 16, 15);

    // Explicit tie-to-right-operand signed-zero checks across SIMD and tail lanes.
    let (pz, nz) = (0.0f32.to_bits(), (-0.0f32).to_bits());
    let sz_a = [0.0f32, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0];
    let sz_b = [-0.0f32, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0];
    let l_sz = Layout::contiguous(Shape::new(&[sz_a.len()]));
    let (max_sz, min_sz) =
        (binary(Maximum, &sz_a, &l_sz, &sz_b, &l_sz), binary(Minimum, &sz_a, &l_sz, &sz_b, &l_sz));
    let (relu_sz, clamp_sz) =
        (unary(UnaryOp::Relu, &sz_a, &l_sz), unary(UnaryOp::Clamp(-0.0, 0.0), &sz_a, &l_sz));
    for i in 0..sz_a.len() {
        let want_tie = if i % 2 == 0 { nz } else { pz };
        assert_eq!((max_sz[i].to_bits(), min_sz[i].to_bits()), (want_tie, want_tie), "signed-zero tie {i}");
        assert_eq!((relu_sz[i].to_bits(), clamp_sz[i].to_bits()), (pz, pz), "signed-zero relu/clamp {i}");
    }

    for &op in &ops {
        for len in [0usize, 1, 3, 4, 7, 8, 11, 19, a_all.len()] {
            let l = Layout::contiguous(Shape::new(&[len]));
            let got = binary(op, &a_all[..len], &l, &b_all[..len], &l);
            for i in 0..len {
                assert_same_val(
                    got[i],
                    scalar_binary_ref(op, a_all[i], b_all[i]),
                    &format!("bin {op:?} len={len}"),
                );
            }
        }
        check_2op_layouts(
            &a_all,
            &b_all,
            (3, 19, 23, 2, 4),
            |a, la, b, lb| binary(op, a, la, b, lb),
            |a, b| scalar_binary_ref(op, a, b),
            &format!("bin {op:?}"),
        );
    }

    let n_par = PAR_MIN + 31;
    let ap: Vec<f32> = (0..n_par).map(|i| a_all[i % a_all.len()]).collect();
    let bp: Vec<f32> = (0..n_par).map(|i| b_all[i % b_all.len()]).collect();
    let lp = Layout::contiguous(Shape::new(&[n_par]));
    for op in [Add, Mul, Div, Maximum, Minimum, Gt] {
        let got = binary(op, &ap, &lp, &bp, &lp);
        for i in 0..n_par {
            assert_same_val(got[i], scalar_binary_ref(op, ap[i], bp[i]), &format!("par bin {op:?}"));
        }
    }
}

#[test]
fn avx2_where3_f32_and_u8_bit_exact_across_all_stride_combos() {
    let (rows, cols, stride) = (4usize, 27usize, 31usize);
    let total = rows * stride + 12;
    let mut cf: Vec<f32> = (0..total).map(|i| if i % 3 == 0 { 0.0 } else { (i as f32) * 0.25 }).collect();
    (cf[2], cf[3], cf[4], cf[5]) = (-0.0, f32::NAN, f32::NEG_INFINITY, -f32::from_bits(1));
    let cu: Vec<u8> = (0..total).map(|i| [0, 1, 127, 128, 255][i % 5]).collect();
    let mut a: Vec<f32> = (0..total).map(|i| i as f32 + 0.125).collect();
    (a[2], a[3]) = (-0.0, f32::from_bits(0x7fc0_2222));
    let mut b: Vec<f32> = (0..total).map(|i| -(i as f32) - 0.5).collect();
    (b[2], b[4]) = (-0.0, f32::from_bits(0x7fc0_3333));

    let ref_where = |c: &[f32], lc: &Layout, a: &[f32], la: &Layout, b: &[f32], lb: &Layout| -> Vec<f32> {
        let mut out = Vec::with_capacity(la.numel());
        let p = RowPlan::<3>::new(
            la.dims(),
            [lc.strides(), la.strides(), lb.strides()],
            [lc.offset(), la.offset(), lb.offset()],
        );
        p.for_rows(0..p.rows, |_, [oc, oa, ob]| {
            for i in 0..p.len {
                out.push(if c[oc + i * p.inner[0]] != 0.0 {
                    a[oa + i * p.inner[1]]
                } else {
                    b[ob + i * p.inner[2]]
                });
            }
        });
        out
    };
    let check =
        |lc: &Layout, la: &Layout, lb: &Layout, cf: &[f32], cu: &[u8], a: &[f32], b: &[f32], tag: &str| {
            let want_f = where3(cf, lc, a, la, b, lb, |v| v != 0.0);
            assert_bits_eq(&want_f, &ref_where(cf, lc, a, la, b, lb), &format!("where3 {tag}"));
            assert_bits_eq(&where3_f32(cf, lc, a, la, b, lb), &want_f, &format!("f32 {tag}"));
            assert_bits_eq(
                &where3_u8(cu, lc, a, la, b, lb),
                &where3(cu, lc, a, la, b, lb, |v| v != 0),
                &format!("u8 {tag}"),
            );
        };
    let make = |si: usize, off: usize| {
        Layout::new(Shape::new(&[rows, cols]), vec![if si == 0 { 1 } else { stride }, si].into(), off)
    };
    for sc in [0, 1] {
        for sa in [0, 1] {
            for sb in [0, 1] {
                check(
                    &make(sc, 1),
                    &make(sa, 2),
                    &make(sb, 3),
                    &cf,
                    &cu,
                    &a,
                    &b,
                    &format!("({sc},{sa},{sb})"),
                );
            }
        }
    }
    for len in 0..=33 {
        let l = Layout::contiguous(Shape::new(&[len]));
        check(&l, &l, &l, &cf[..len], &cu[..len], &a[..len], &b[..len], &format!("len={len}"));
    }
    for l_gen in [
        Layout::new(Shape::new(&[cols, rows]), vec![1, stride].into(), 2),
        Layout::new(Shape::new(&[rows, 11]), vec![stride, 2].into(), 1),
    ] {
        check(&l_gen, &l_gen, &l_gen, &cf, &cu, &a, &b, "general");
    }
    let l_empty = Layout::new(Shape::new(&[0, cols]), vec![cols, 1].into(), 5);
    assert!(where3_f32(&[], &l_empty, &[], &l_empty, &[], &l_empty).is_empty());
    assert!(where3_u8(&[], &l_empty, &[], &l_empty, &[], &l_empty).is_empty());

    let n_par = PAR_MIN + 27;
    let cf_p: Vec<f32> = (0..n_par).map(|i| cf[i % cf.len()]).collect();
    let cu_p: Vec<u8> = (0..n_par).map(|i| cu[i % cu.len()]).collect();
    let a_p: Vec<f32> = (0..n_par).map(|i| a[i % a.len()]).collect();
    let b_p: Vec<f32> = (0..n_par).map(|i| b[i % b.len()]).collect();
    let lp = Layout::contiguous(Shape::new(&[n_par]));
    check(&lp, &lp, &lp, &cf_p, &cu_p, &a_p, &b_p, "parallel");
}
