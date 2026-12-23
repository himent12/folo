use super::simd::silu_epilogue_scalar;
use super::*;
use crate::Shape;

fn special_f32() -> Vec<f32> {
    let sym = [
        0.0f32,
        f32::from_bits(1),
        f32::MIN_POSITIVE,
        1e-30,
        1e-7,
        0.25,
        0.5,
        0.625,
        1.0,
        2.999_999_5,
        3.0,
        3.5,
        10.0,
        20.0,
        40.0,
        52.0,
        88.0,
        90.0,
        100.0,
        110.0,
        1e20,
        f32::MAX,
        f32::INFINITY,
    ];
    let asym = [
        -104.0f32,
        -103.5,
        -95.0,
        -87.3,
        88.72,
        88.8,
        f32::NAN,
        f32::from_bits(0x7fc0_1234),
        f32::from_bits(0xffc0_4321),
    ];
    sym.into_iter().flat_map(|v| [v, -v]).chain(asym).collect()
}

fn sel(c: bool, a: f32, b: f32) -> f32 {
    if c { a } else { b }
}

fn assert_close_or_inf(got: f32, want: f64, tol: f64) {
    if want.is_infinite() || want > f32::MAX as f64 {
        assert_eq!(got, f32::INFINITY);
    } else {
        assert!((got as f64 - want).abs() <= tol, "{got} vs {want} (tol {tol})");
    }
}

fn assert_same_val(got: f32, want: f32, label: &str) {
    if want.is_nan() {
        assert!(got.is_nan(), "{label}: expected NaN, got {got}");
    } else {
        assert_eq!(got.to_bits(), want.to_bits(), "{label}: {got} vs {want}");
    }
}

fn check_slice(got: &[f32], want: &[f32], strict_nan: bool, label: &str) {
    assert_eq!(got.len(), want.len(), "{label}: len");
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        if strict_nan {
            assert_eq!(g.to_bits(), w.to_bits(), "{label}[{i}]: {g} vs {w}");
        } else {
            assert_same_val(g, w, &format!("{label}[{i}]"));
        }
    }
}

pub(super) fn assert_bits_eq(got: &[f32], want: &[f32], label: &str) {
    check_slice(got, want, true, label);
}

pub(super) fn assert_same_slice(got: &[f32], want: &[f32], label: &str) {
    check_slice(got, want, false, label);
}

fn with_special_grads(n: usize, freq: f32) -> Vec<f32> {
    let mut gs: Vec<f32> = (0..n).map(|i| ((i as f32 * freq).sin()) * 2.5).collect();
    for (k, &gv) in
        [0.0f32, -0.0, f32::INFINITY, f32::NEG_INFINITY, f32::from_bits(0x7fc0_5678)].iter().enumerate()
    {
        (gs[k], gs[n - 1 - k]) = (gv, gv);
    }
    gs
}

fn check_bias_segments(
    xs: &[f32],
    op: Option<UnaryOp>,
    bias: f32,
    max_seg: usize,
    want: impl Fn(f32) -> f32,
) {
    let (mut whole, mut pieces, mut at) = (xs.to_vec(), xs.to_vec(), 0);
    bias_act_inplace(op, bias, &mut whole);
    for len in (1..max_seg).cycle() {
        if at >= pieces.len() {
            break;
        }
        let end = (at + len).min(pieces.len());
        bias_act_inplace(op, bias, &mut pieces[at..end]);
        at = end;
    }
    assert_same_slice(&whole, &pieces, &format!("segments {op:?}"));
    for (&x, &y) in xs.iter().zip(&whole) {
        assert_same_val(y, want(x), &format!("bias_act {op:?} bias={bias}"));
    }
}

fn lay(dims: &[usize], strides: &[usize], off: usize) -> Layout {
    Layout::new(Shape::new(dims), strides.into(), off)
}

fn check_2op_layouts(
    xs: &[f32],
    ys: &[f32],
    (rows, cols, stride, off_u, off_bc): (usize, usize, usize, usize, usize),
    eval: impl Fn(&[f32], &Layout, &[f32], &Layout) -> Vec<f32>,
    scalar: impl Fn(f32, f32) -> f32,
    tag: &str,
) {
    let (l_u, l_bc, l_t, l_e) = (
        lay(&[rows, cols], &[stride, 1], off_u),
        lay(&[rows, cols], &[1, 0], off_bc),
        lay(&[cols, rows], &[1, stride], off_u),
        Layout::contiguous(Shape::new(&[0, cols])),
    );
    let (g11, g10, g01, g00, gtt) = (
        eval(xs, &l_u, ys, &l_u),
        eval(xs, &l_u, ys, &l_bc),
        eval(xs, &l_bc, ys, &l_u),
        eval(xs, &l_bc, ys, &l_bc),
        eval(xs, &l_t, ys, &l_t),
    );
    assert!(eval(&[], &l_e, &[], &l_e).is_empty());
    for r in 0..rows {
        for c in 0..cols {
            let (idx, xu, yu, xb, yb) = (
                r * cols + c,
                xs[off_u + r * stride + c],
                ys[off_u + r * stride + c],
                xs[off_bc + r],
                ys[off_bc + r],
            );
            assert_same_val(g11[idx], scalar(xu, yu), tag);
            assert_same_val(g10[idx], scalar(xu, yb), tag);
            assert_same_val(g01[idx], scalar(xb, yu), tag);
            assert_same_val(g00[idx], scalar(xb, yb), tag);
            assert_same_val(gtt[c * rows + r], scalar(xu, yu), tag);
        }
    }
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
        LeakyRelu(a) => sel(v > 0.0, v, a * v),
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
        Relu => sel(x > 0.0, g, 0.0),
        LeakyRelu(a) => sel(x > 0.0, g, a * g),
        Hardswish => hardswish_bwd_scalar(x, g),
        Clamp(lo, hi) => sel(x >= lo && x <= hi, g, 0.0),
        MaxScalar(c) => sel(x >= c, g, 0.0),
        MinScalar(c) => sel(x <= c, g, 0.0),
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
fn fast_exp_erf_and_silu_accuracy() {
    let (mut worst, mut x) = (0f64, -87.3f32);
    while x < 88.72 {
        let (e, t) = (fast_exp(x) as f64, (x as f64).exp());
        worst = worst.max(((e - t) / t).abs());
        x += 0.0137;
    }
    assert!(worst < 4e-7, "fast_exp worst {worst}");
    for x in [88.0f32, 88.5, 88.7, 88.72] {
        let t = (x as f64).exp();
        assert!(((fast_exp(x) as f64 - t) / t).abs() < 4e-7);
    }
    for x in [-88.0f32, -95.0, -100.0, -103.0] {
        let t = (x as f64).exp();
        assert!((fast_exp(x) as f64 - t).abs() <= 2.0 * f32::from_bits(1) as f64 + 1e-6 * t);
    }
    assert_eq!(
        (
            fast_exp(88.8),
            fast_exp(f32::INFINITY),
            fast_exp(-110.0),
            fast_exp(f32::NEG_INFINITY),
            fast_exp(0.0)
        ),
        (f32::INFINITY, f32::INFINITY, 0.0, 0.0, 1.0)
    );
    assert!(fast_exp(f32::NAN).is_nan());

    let erf_ref = |x: f64| {
        let (mut term, mut sum) = (x, x);
        for n in 1..200 {
            term *= -x * x / n as f64;
            sum += term / (2 * n + 1) as f64;
        }
        sum * std::f64::consts::FRAC_2_SQRT_PI
    };
    let (mut worst, mut x) = (0f64, -4.5f32);
    while x <= 4.5 {
        let (got, want) = (erf(x) as f64, erf_ref(x as f64));
        let a = (want.abs() as f32).max(f32::MIN_POSITIVE);
        worst = worst.max((got - want).abs() / (f32::from_bits(a.to_bits() + 1) - a) as f64);
        x += 0.00731;
    }
    assert!(worst <= 2.0, "erf worst {worst} ulp");
    for x in [1e-30f32, 1e-8, -3e-5] {
        let want = x as f64 * std::f64::consts::FRAC_2_SQRT_PI;
        assert!(((erf(x) as f64) - want).abs() <= 1e-7 * want.abs());
    }
    assert_eq!((erf(0.0), erf(10.0), erf(f32::NEG_INFINITY)), (0.0, 1.0, -1.0));
    assert!(erf(-0.0).is_sign_negative() && erf(f32::NAN).is_nan());

    let silu_ref = |x: f64| x / (1.0 + (-x).exp());
    let check_silu = |xs: &[f32]| {
        let mut v = xs.to_vec();
        silu_bias_inplace(&mut v, 0.0);
        for (&x, &y) in xs.iter().zip(&v) {
            let want = silu_ref(x as f64);
            let slack = (x.abs() as f64 + 1.0) * 2.0 * f32::from_bits(1) as f64;
            assert!((y as f64 - want).abs() <= SILU_MAX_REL_ERR * want.abs() + slack);
        }
    };
    check_silu(&(0..400_003).map(|i| -100.0 + i as f32 * 5e-4).collect::<Vec<_>>());
    let mut tails: Vec<f32> = [
        -104.0f32,
        -103.5,
        -95.0,
        -89.0,
        -88.0,
        -87.3,
        -20.0,
        -1e-30,
        1e-30,
        1e-7,
        20.0,
        88.7,
        1e30,
        f32::MAX,
    ]
    .into_iter()
    .chain((0..64).map(|i| -0.5 + i as f32 / 64.0))
    .collect();
    check_silu(&tails);
    let mut sp = vec![f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.0, 0.0, -110.0, -104.0, -89.0, f32::MIN];
    silu_bias_inplace(&mut sp, 0.0);
    assert!(
        sp[0].is_nan()
            && sp[1] == f32::INFINITY
            && sp[2].is_nan()
            && sp[3] == 0.0
            && sp[4] == 0.0
            && sp[5] <= 0.0
            && sp[5] > -1e-40
            && sp[6] <= 0.0
            && sp[6] > -1e-40
            && sp[7] <= 0.0
            && sp[7] > -1e-35
    );
    let mut b = vec![0.5f32; 19];
    silu_bias_inplace(&mut b, -1.5);
    assert!(b.iter().all(|&y| ((y as f64) - silu_ref(-1.0)).abs() < 1e-6));
    tails.extend([0.0f32, -0.0, f32::INFINITY, -110.0, f32::MIN, 3.0, -3.0, 1.0, -1.0, 0.25]);
    let mut avx_out = tails.clone();
    silu_bias_inplace(&mut avx_out, 0.0);
    for (&x, &y) in tails.iter().zip(&avx_out) {
        assert_eq!(silu_epilogue_scalar(x + 0.0).to_bits(), y.to_bits());
    }
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
        for ch in tails.chunks(8) {
            let (mut v, mut got) = ([0f32; 8], [0f32; 8]);
            v[..ch.len()].copy_from_slice(ch);
            unsafe {
                use std::arch::x86_64::*;
                _mm256_storeu_ps(got.as_mut_ptr(), silu8(_mm256_loadu_ps(v.as_ptr())));
            }
            for (&x, &y) in v.iter().zip(&got) {
                assert_eq!(silu_epilogue_scalar(x).to_bits(), y.to_bits());
            }
        }
    }
    assert!(silu_epilogue_scalar(f32::NAN).is_nan());
}

#[test]
fn exp_sigmoid_silu_simd_accuracy_and_edges() {
    let xs: Vec<f32> = (0..100_000).map(|i| -105.0 + i as f32 * 0.002_05).chain(special_f32()).collect();
    assert_ne!(xs.len() % 16, 0);
    let (n, gs) = (xs.len(), with_special_grads(xs.len(), 0.73));
    let mut o = [0; 7].map(|_| vec![0f32; n]);
    simd::exp_slice(&xs, &mut o[0]);
    simd::sigmoid_slice(&xs, &mut o[1]);
    simd::silu_slice(&xs, &mut o[2]);
    simd::exp_bwd_slice(&xs, &gs, &mut o[3]);
    simd::sigmoid_bwd_slice(&xs, &gs, &mut o[4]);
    simd::silu_bwd_slice(&xs, &gs, &mut o[5]);
    simd::softplus_bwd_slice(&xs, &gs, &mut o[6]);
    let sub = f32::from_bits(1) as f64;
    for i in 0..n {
        let (x, g) = (xs[i], gs[i]);
        assert_eq!(
            (o[0][i].to_bits(), o[1][i].to_bits()),
            (simd::exp_scalar(x).to_bits(), simd::sigmoid_scalar(x).to_bits())
        );
        assert_same_val(o[2][i], simd::silu_scalar(x), "silu");
        assert_same_val(o[2][i], silu(x), "public silu");
        assert_same_val(o[3][i], g * simd::exp_scalar(x), "exp_bwd");
        assert_same_val(o[4][i], g * simd::sigmoid_deriv_scalar(x), "sig_bwd");
        assert_same_val(o[5][i], simd::silu_bwd_scalar(x, g), "silu_bwd");
        assert_same_val(o[5][i], silu_backward(x, g), "public silu_bwd");
        assert_same_val(o[6][i], g * simd::sigmoid_scalar(x), "sp_bwd");
        if x.is_nan() {
            assert!(o.iter().all(|v| v[i].is_nan()));
            continue;
        }
        let (x64, g64) = (x as f64, g as f64);
        let we = x64.exp();
        assert_close_or_inf(o[0][i], we, 4e-7 * we + 2.0 * sub);
        let ws = 1.0 / (1.0 + (-x64).exp());
        assert!((o[1][i] as f64 - ws).abs() <= 5e-7 * ws + 2.0 * sub);
        if !g.is_finite() {
            continue;
        }
        let sg = (2.0 * g64.abs() + 1.0) * sub;
        let web = g64 * we;
        if web.is_finite() && web.abs() <= f32::MAX as f64 && we <= f32::MAX as f64 {
            assert!((o[3][i] as f64 - web).abs() <= 5e-7 * web.abs() + sg);
        }
        assert!((o[6][i] as f64 - g64 * ws).abs() <= 6e-7 * (g64 * ws).abs() + sg);
        let ds = (-x64.abs()).exp() / (1.0 + (-x64.abs()).exp()).powi(2);
        assert!((o[4][i] as f64 - g64 * ds).abs() <= 8e-7 * (g64 * ds).abs() + sg);
        if x.is_finite() {
            let wsib = g64 * (ws + x64 * ds);
            let sc = g64.abs() * (ws + x64.abs() * ds);
            assert!(
                (o[5][i] as f64 - wsib).abs()
                    <= 8e-7 * sc + ((x64.abs() + 1.0) * g64.abs() * 2.0 + 1.0) * sub
            );
        }
    }
    assert_eq!(
        (
            simd::exp_scalar(0.0),
            simd::exp_scalar(-0.0),
            simd::sigmoid_scalar(0.0),
            simd::sigmoid_scalar(-0.0)
        ),
        (1.0, 1.0, 0.5, 0.5)
    );
    assert_eq!((simd::silu_bwd_scalar(0.0, 2.0), simd::silu_bwd_scalar(90.0, 2.0)), (1.0, 2.0));
    assert!(simd::exp_scalar(-90.0) > 0.0 && simd::exp_scalar(-90.0) < 1e-38);
    assert!(
        simd::silu_bwd_scalar(f32::INFINITY, 2.0).is_nan()
            && simd::silu_bwd_scalar(f32::NEG_INFINITY, 2.0).is_nan()
    );

    let (g_const, mut bc, mut dense) = (vec![1.25f32; n], vec![0f32; n], vec![0f32; n]);
    type BcFn = fn(&[f32], f32, &mut [f32]);
    type DenseFn = fn(&[f32], &[f32], &mut [f32]);
    for (name, bc_fn, dense_fn) in [
        ("exp_bwd", simd::exp_bwd_broadcast_g as BcFn, simd::exp_bwd_slice as DenseFn),
        ("sig_bwd", simd::sigmoid_bwd_broadcast_g as BcFn, simd::sigmoid_bwd_slice as DenseFn),
        ("silu_bwd", simd::silu_bwd_broadcast_g as BcFn, simd::silu_bwd_slice as DenseFn),
        ("softplus_bwd", simd::softplus_bwd_broadcast_g as BcFn, simd::softplus_bwd_slice as DenseFn),
    ] {
        bc_fn(&xs, 1.25, &mut bc);
        dense_fn(&xs, &g_const, &mut dense);
        assert_same_slice(&bc, &dense, name);
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        use std::arch::wasm32::*;
        let (inp, mut got) = ([f32::NAN, -0.0f32, 0.0, -200.0], [0.0f32; 4]);
        unsafe {
            v128_store(
                got.as_mut_ptr() as *mut v128,
                super::wasm_simd::exp_neg_abs4(v128_load(inp.as_ptr() as *const v128)),
            );
        }
        for (i, (&x, &g)) in inp.iter().zip(&got).enumerate() {
            assert_eq!(g.to_bits(), simd::exp_neg_abs_scalar(x).to_bits(), "exp_neg_abs4 lane {i}");
        }
    }
}

#[test]
fn log_tanh_softplus_gelu_simd_accuracy_and_edges() {
    let mut ln_xs: Vec<f32> = (0..80_000)
        .map(|i| 2.0f64.powf(-126.0 + (i as f64) * (253.0 / 80_000.0)) as f32)
        .chain((0..20_000).map(|i| 0.5 + i as f32 * 7.5e-5))
        .chain([
            f32::from_bits(0x0040_0000),
            f32::from_bits(0x007F_FFFF),
            std::f32::consts::FRAC_1_SQRT_2,
            std::f32::consts::SQRT_2,
            2.0,
        ])
        .chain(special_f32())
        .collect();
    if ln_xs.len().is_multiple_of(16) {
        ln_xs.push(1.5);
    }
    let ln_gs: Vec<f32> = (0..ln_xs.len()).map(|i| ((i as f32 * 0.53).cos()) * 3.0).collect();
    let (mut y_ln, mut b_ln, mut b_ln_bc) =
        (vec![0f32; ln_xs.len()], vec![0f32; ln_xs.len()], vec![0f32; ln_xs.len()]);
    simd_log_tanh::ln_slice(&ln_xs, &mut y_ln);
    simd_log_tanh::log_bwd_slice(&ln_xs, &ln_gs, &mut b_ln);
    simd_log_tanh::log_bwd_broadcast_g(&ln_xs, 1.5, &mut b_ln_bc);
    let check_ln = |x: f32, y: f32| {
        if x.is_nan() {
            assert_eq!(y.to_bits(), x.to_bits());
        } else if x < 0.0 {
            assert!(y.is_nan());
        } else if x == 0.0 {
            assert_eq!(y, f32::NEG_INFINITY);
        } else if x.is_infinite() {
            assert_eq!(y, f32::INFINITY);
        } else {
            let w = (x as f64).ln();
            assert!((y as f64 - w).abs() <= 4e-7 * w.abs() + 2e-7);
        }
    };
    for i in 0..ln_xs.len() {
        let (x, g) = (ln_xs[i], ln_gs[i]);
        assert_eq!(y_ln[i].to_bits(), simd_log_tanh::ln_scalar(x).to_bits());
        assert_same_val(b_ln[i], g / x, "log_bwd");
        assert_same_val(b_ln_bc[i], 1.5 / x, "log_bwd_bc");
        check_ln(x, y_ln[i]);
    }
    assert_eq!(simd_log_tanh::ln_scalar(1.0), 0.0);

    let mut xs: Vec<f32> = (0..100_000)
        .map(|i| -105.0 + i as f32 * 0.002_1)
        .chain((0..1000).map(|i| -1.0 + i as f32 * 0.002))
        .chain(special_f32())
        .collect();
    if xs.len().is_multiple_of(16) {
        xs.push(0.25);
    }
    let (n, gs) = (xs.len(), with_special_grads(xs.len(), 0.71));
    let mut o = [0; 7].map(|_| vec![0f32; n]);
    simd_log_tanh::tanh_slice(&xs, &mut o[0]);
    simd_log_tanh::tanh_bwd_slice(&xs, &gs, &mut o[1]);
    simd_log_tanh::tanh_bwd_broadcast_g(&xs, 1.25, &mut o[2]);
    simd_log_tanh::softplus_slice(&xs, &mut o[3]);
    simd_log_tanh::gelu_slice(&xs, &mut o[4]);
    simd_log_tanh::gelu_bwd_slice(&xs, &gs, &mut o[5]);
    simd_log_tanh::gelu_bwd_broadcast_g(&xs, 1.25, &mut o[6]);
    let (sub, k64) = (f32::from_bits(1) as f64, (2.0f64 / std::f64::consts::PI).sqrt());
    for i in 0..n {
        let (x, g) = (xs[i], gs[i]);
        assert_eq!(
            (o[0][i].to_bits(), o[3][i].to_bits(), o[4][i].to_bits()),
            (
                simd_log_tanh::tanh_scalar(x).to_bits(),
                simd_log_tanh::softplus_scalar(x).to_bits(),
                simd_log_tanh::gelu_scalar(x).to_bits()
            )
        );
        assert_same_val(o[1][i], g * simd_log_tanh::tanh_deriv_scalar(x), "tanh_bwd");
        assert_same_val(o[2][i], 1.25 * simd_log_tanh::tanh_deriv_scalar(x), "tanh_bwd_bc");
        assert_same_val(o[5][i], g * simd_log_tanh::gelu_deriv_scalar(x), "gelu_bwd");
        assert_same_val(o[6][i], 1.25 * simd_log_tanh::gelu_deriv_scalar(x), "gelu_bwd_bc");
        if x.is_nan() {
            assert_eq!(
                (o[0][i].to_bits(), o[3][i].to_bits(), o[4][i].to_bits()),
                (x.to_bits(), x.to_bits(), x.to_bits())
            );
            assert!(o[1][i].is_nan() && o[5][i].is_nan());
            continue;
        }
        let x64 = x as f64;
        assert!((o[0][i] as f64 - x64.tanh()).abs() <= 5e-7 * x64.tanh().abs() + 2.0 * sub);
        let wsp = x64.max(0.0) + (-x64.abs()).exp().ln_1p();
        assert_close_or_inf(o[3][i], wsp, 6e-7 * wsp + 2.0 * sub);
        let wge = if x64.abs() >= 10.0 {
            if x64 >= 0.0 { x64 } else { 0.0 }
        } else {
            0.5 * x64 * (1.0 + (k64 * (x64 + 0.044_715 * x64.powi(3))).tanh())
        };
        assert_close_or_inf(o[4][i], wge, 2e-6 * wge.abs() + 2e-6);
        if g.is_finite() {
            let e2 = (-2.0 * x64.abs()).exp();
            let wtb = g as f64 * (4.0 * e2 / ((1.0 + e2) * (1.0 + e2)));
            assert!((o[1][i] as f64 - wtb).abs() <= 8e-7 * wtb.abs() + (4.0 * (g as f64).abs() + 1.0) * sub);
            let wd = if x64.abs() >= 10.0 {
                if x64 >= 0.0 { 1.0 } else { 0.0 }
            } else {
                let t = (k64 * (x64 + 0.044_715 * x64.powi(3))).tanh();
                0.5 * (1.0 + t + x64 * (1.0 - t * t) * k64 * (1.0 + 3.0 * 0.044_715 * x64 * x64))
            };
            assert!((o[5][i] as f64 - g as f64 * wd).abs() <= 4e-6 * (g as f64).abs().max(1.0));
        }
    }
    assert_eq!(
        (simd_log_tanh::tanh_scalar(0.0).to_bits(), simd_log_tanh::tanh_scalar(-0.0).to_bits()),
        (0.0f32.to_bits(), (-0.0f32).to_bits())
    );
    assert_eq!(
        (simd_log_tanh::gelu_scalar(0.0).to_bits(), simd_log_tanh::gelu_scalar(-0.0).to_bits()),
        (0.0f32.to_bits(), (-0.0f32).to_bits())
    );
    assert_eq!(
        (
            simd_log_tanh::gelu_deriv_scalar(f32::INFINITY),
            simd_log_tanh::gelu_deriv_scalar(f32::NEG_INFINITY)
        ),
        (1.0, 0.0)
    );
    assert!(
        simd_log_tanh::tanh_deriv_scalar(1e-6) <= 1.0
            && simd_log_tanh::tanh_deriv_scalar(1e-6) * f32::MAX <= f32::MAX
            && simd_log_tanh::gelu_deriv_scalar(f32::NAN).is_nan()
    );
}

#[test]
fn vectorized_ops_and_bias_segments_match_across_layouts() {
    let xs_seg: Vec<f32> = (0..1000).map(|i| (i as f32 * 0.37).sin() * 9.0).collect();
    for (op, scalar) in [
        (UnaryOp::Silu, simd::silu_epilogue_scalar as fn(f32) -> f32),
        (UnaryOp::Sigmoid, simd::sigmoid_scalar),
        (UnaryOp::Tanh, simd_log_tanh::tanh_scalar),
        (UnaryOp::Gelu, simd_log_tanh::gelu_scalar),
    ] {
        check_bias_segments(&xs_seg, Some(op), 0.25, 20, |x| scalar(x + 0.25));
    }
    let sp = special_f32();
    for bias in [-1.5f32, 0.0, 0.25] {
        for op in [None, Some(UnaryOp::Relu), Some(UnaryOp::LeakyRelu(0.1)), Some(UnaryOp::Hardswish)] {
            check_bias_segments(&sp, op, bias, 19, |x| match op {
                None if bias == 0.0 => x,
                None => x + bias,
                Some(u) => scalar_unary_ref(u, x + bias),
            });
        }
    }

    let (rows, cols) = (3usize, 29usize);
    let mut x_data: Vec<f32> = (0..rows * (cols + 3)).map(|i| -4.0 + (i as f32) * 0.09).collect();
    let g_data: Vec<f32> = (0..rows * (cols + 3)).map(|i| ((i as f32) * 0.41).cos() * 1.7).collect();
    for r in 0..rows {
        x_data[r * (cols + 3) + 24..r * (cols + 3) + 29].copy_from_slice(&[-0.0, 0.0, -90.0, -103.0, 88.5]);
    }
    let (l_u, l_t, l_bc, l_c, l_empty) = (
        lay(&[rows, cols], &[cols + 3, 1], 0),
        lay(&[cols, rows], &[1, cols + 3], 0),
        lay(&[rows, cols], &[1, 0], 0),
        Layout::contiguous(Shape::new(&[rows, cols])),
        Layout::contiguous(Shape::new(&[0, cols])),
    );
    let (xc, gc, xbc, gbc) = (
        copy_strided(&x_data, &l_u),
        copy_strided(&g_data, &l_u),
        copy_strided(&x_data, &l_bc),
        copy_strided(&g_data, &l_bc),
    );
    let ops = [
        UnaryOp::Exp,
        UnaryOp::Log,
        UnaryOp::Tanh,
        UnaryOp::Sigmoid,
        UnaryOp::Silu,
        UnaryOp::Gelu,
        UnaryOp::Softplus,
    ];
    for op in ops {
        let (ref_y, ty) = (unary(op, &xc, &l_c), unary(op, &x_data, &l_t));
        assert_bits_eq(&unary(op, &x_data, &l_u), &ref_y, "unary unit");
        assert!(
            unary(op, &[], &l_empty).is_empty()
                && unary_backward(op, &[], &l_empty, &[], &l_empty).is_empty()
        );
        let (ref_b, tb) =
            (unary_backward(op, &xc, &l_c, &gc, &l_c), unary_backward(op, &x_data, &l_t, &g_data, &l_t));
        assert_same_slice(&unary_backward(op, &x_data, &l_u, &g_data, &l_u), &ref_b, "bwd (1,1)");
        assert_same_slice(
            &unary_backward(op, &x_data, &l_u, &g_data, &l_bc),
            &unary_backward(op, &xc, &l_c, &gbc, &l_c),
            "bwd (1,0)",
        );
        assert_same_slice(
            &unary_backward(op, &x_data, &l_bc, &g_data, &l_u),
            &unary_backward(op, &xbc, &l_c, &gc, &l_c),
            "bwd (0,1)",
        );
        for r in 0..rows {
            for c in 0..cols {
                assert_eq!(ty[c * rows + r].to_bits(), ref_y[r * cols + c].to_bits());
                assert_same_val(tb[c * rows + r], ref_b[r * cols + c], "bwd trans");
            }
        }
    }
    let n_big = PAR_MIN + 29;
    let x_big: Vec<f32> = (0..n_big).map(|i| -3.0 + (i % 97) as f32 * 0.06).collect();
    let (l_big, l_b, g_dense) = (
        Layout::contiguous(Shape::new(&[n_big])),
        Layout::new(Shape::new(&[n_big]), vec![0].into(), 0),
        vec![0.75f32; n_big],
    );
    for op in ops {
        assert_bits_eq(
            &unary_backward(op, &x_big, &l_big, &[0.75], &l_b),
            &unary_backward(op, &x_big, &l_big, &g_dense, &l_big),
            "par (1,0)",
        );
    }
}

#[test]
fn avx2_unary_forward_and_backward_bit_exact_across_edges() {
    use UnaryOp::*;
    let sp = special_f32();
    let xs = sp.as_slice();
    let gs: Vec<f32> = (0..xs.len()).map(|i| xs[(i * 7 + 3) % xs.len()]).collect();
    let (rows, cols, stride) = (2usize, 19usize, 22usize);
    let (l_u, l_bc, l_t) = (
        lay(&[rows, cols], &[stride, 1], 1),
        lay(&[rows, cols], &[1, 0], 3),
        lay(&[cols, rows], &[1, stride], 1),
    );
    for op in [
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
    ] {
        for len in 0..=33 {
            for (i, &y) in unary(op, &xs[..len], &Layout::contiguous(Shape::new(&[len]))).iter().enumerate() {
                assert_same_val(y, scalar_unary_ref(op, xs[i]), "unary");
            }
        }
        let (gu, gb, gt) = (unary(op, xs, &l_u), unary(op, xs, &l_bc), unary(op, xs, &l_t));
        for r in 0..rows {
            for c in 0..cols {
                let w = scalar_unary_ref(op, xs[1 + r * stride + c]);
                assert_same_val(gu[r * cols + c], w, "u");
                assert_same_val(gt[c * rows + r], w, "t");
                assert_same_val(gb[r * cols + c], scalar_unary_ref(op, xs[3 + r]), "bc");
            }
        }
    }
    let n_par = PAR_MIN + 29;
    let x_par: Vec<f32> = (0..n_par).map(|i| xs[i % xs.len()]).collect();
    let l_par = Layout::contiguous(Shape::new(&[n_par]));
    for op in
        [Relu, LeakyRelu(0.1), Hardswish, Clamp(-1.0, 1.0), Sqrt, Rsqrt, Recip, Floor, Ceil, Round, Sign]
    {
        for (i, &y) in unary(op, &x_par, &l_par).iter().enumerate() {
            assert_same_val(y, scalar_unary_ref(op, x_par[i]), "par");
        }
    }
    let mut round_edges: Vec<f32> = xs
        .iter()
        .copied()
        .chain(
            [0x3eff_fffeu32, 0x3eff_ffff, 0x3f00_0001, 0x3fbf_ffff]
                .into_iter()
                .map(f32::from_bits)
                .chain([
                    1.0 - f32::EPSILON * 0.5,
                    1.5,
                    2.5,
                    4_194_303.0 + 0.25,
                    4_194_303.5,
                    4_194_303.0 + 0.75,
                    4_194_304.0,
                    4_194_304.5,
                    8_388_607.0,
                    8_388_607.5,
                    8_388_608.0,
                    8_388_609.0,
                    16_777_216.0,
                    f32::NAN,
                ])
                .flat_map(|v| [v, -v]),
        )
        .collect();
    while round_edges.len() % 16 != 13 {
        round_edges.push((round_edges.len() as f32) * 0.25 - 10.5);
    }
    let l_re = Layout::contiguous(Shape::new(&[round_edges.len()]));
    for op in [Floor, Ceil, Round, Sign] {
        for (&g, &x) in unary(op, &round_edges, &l_re).iter().zip(&round_edges) {
            assert_same_val(g, scalar_unary_ref(op, x), "round");
        }
    }
    let bwd_ops: &[UnaryOp] = &[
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
    for &op in bwd_ops {
        for len in 0..=25 {
            let l = Layout::contiguous(Shape::new(&[len]));
            for (i, &y) in unary_backward(op, &xs[..len], &l, &gs[..len], &l).iter().enumerate() {
                assert_same_val(y, scalar_unary_bwd_ref(op, xs[i], gs[i]), "bwd");
            }
        }
        check_2op_layouts(
            xs,
            &gs,
            (2, 19, 22, 1, 2),
            |x, lx, g, lg| unary_backward(op, x, lx, g, lg),
            |x, g| scalar_unary_bwd_ref(op, x, g),
            "bwd",
        );
    }
}

#[test]
fn avx2_binary_and_where3_bit_exact_across_all_layouts() {
    use BinaryOp::*;
    let atoms: Vec<f32> = [0.0f32, f32::from_bits(1), 1e-30, 2.5, f32::MAX, f32::INFINITY]
        .into_iter()
        .flat_map(|v| [v, -v])
        .chain([f32::MIN_POSITIVE, 42.25, f32::NAN, f32::from_bits(0x7fc0_1111)])
        .collect();
    let (mut a_all, mut b_all) = (Vec::new(), Vec::new());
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

    let (pz, nz) = (0.0f32.to_bits(), (-0.0f32).to_bits());
    let sz_a: [f32; 10] = std::array::from_fn(|i| if i % 2 == 0 { 0.0 } else { -0.0 });
    let sz_b: [f32; 10] = std::array::from_fn(|i| if i % 2 == 0 { -0.0 } else { 0.0 });
    let l_sz = Layout::contiguous(Shape::new(&[10]));
    let (max_sz, min_sz, relu_sz, clamp_sz) = (
        binary(Maximum, &sz_a, &l_sz, &sz_b, &l_sz),
        binary(Minimum, &sz_a, &l_sz, &sz_b, &l_sz),
        unary(UnaryOp::Relu, &sz_a, &l_sz),
        unary(UnaryOp::Clamp(-0.0, 0.0), &sz_a, &l_sz),
    );
    for i in 0..10 {
        let want_tie = if i % 2 == 0 { nz } else { pz };
        assert_eq!(
            (max_sz[i].to_bits(), min_sz[i].to_bits(), relu_sz[i].to_bits(), clamp_sz[i].to_bits()),
            (want_tie, want_tie, pz, pz)
        );
    }
    for op in [Add, Sub, Mul, Div, Maximum, Minimum, Eq, Ne, Gt, Ge, Lt, Le] {
        for len in [0usize, 1, 3, 4, 7, 8, 11, 19, a_all.len()] {
            let l = Layout::contiguous(Shape::new(&[len]));
            for (i, &y) in binary(op, &a_all[..len], &l, &b_all[..len], &l).iter().enumerate() {
                assert_same_val(y, scalar_binary_ref(op, a_all[i], b_all[i]), "bin");
            }
        }
        check_2op_layouts(
            &a_all,
            &b_all,
            (3, 19, 23, 2, 4),
            |a, la, b, lb| binary(op, a, la, b, lb),
            |a, b| scalar_binary_ref(op, a, b),
            "bin",
        );
    }
    let n_par = PAR_MIN + 31;
    let (ap, bp): (Vec<f32>, Vec<f32>) = (
        (0..n_par).map(|i| a_all[i % a_all.len()]).collect(),
        (0..n_par).map(|i| b_all[i % b_all.len()]).collect(),
    );
    let lp = Layout::contiguous(Shape::new(&[n_par]));
    for op in [Add, Mul, Div, Maximum, Minimum, Gt] {
        for (i, &y) in binary(op, &ap, &lp, &bp, &lp).iter().enumerate() {
            assert_same_val(y, scalar_binary_ref(op, ap[i], bp[i]), "par bin");
        }
    }

    // where3_f32 and where3_u8 across all 8 broadcast/stride combos, tails, general strides, and parallel.
    let (rows, cols, stride) = (4usize, 27usize, 31usize);
    let total = rows * stride + 12;
    let mut cf: Vec<f32> = (0..total).map(|i| if i % 3 == 0 { 0.0 } else { (i as f32) * 0.25 }).collect();
    (cf[2], cf[3], cf[4], cf[5]) = (-0.0, f32::NAN, f32::NEG_INFINITY, -f32::from_bits(1));
    let cu: Vec<u8> = (0..total).map(|i| [0, 1, 127, 128, 255][i % 5]).collect();
    let (mut a, mut b): (Vec<f32>, Vec<f32>) =
        ((0..total).map(|i| i as f32 + 0.125).collect(), (0..total).map(|i| -(i as f32) - 0.5).collect());
    (a[2], a[3], b[2], b[4]) = (-0.0, f32::from_bits(0x7fc0_2222), -0.0, f32::from_bits(0x7fc0_3333));
    let check_w = |lc: &Layout, la: &Layout, lb: &Layout, cf: &[f32], cu: &[u8], a: &[f32], b: &[f32]| {
        let mut ref_f = Vec::with_capacity(la.numel());
        let p = RowPlan::<3>::new(
            la.dims(),
            [lc.strides(), la.strides(), lb.strides()],
            [lc.offset(), la.offset(), lb.offset()],
        );
        p.for_rows(0..p.rows, |_, [oc, oa, ob]| {
            for i in 0..p.len {
                ref_f.push(sel(
                    cf[oc + i * p.inner[0]] != 0.0,
                    a[oa + i * p.inner[1]],
                    b[ob + i * p.inner[2]],
                ));
            }
        });
        assert_bits_eq(&where3(cf, lc, a, la, b, lb, |v| v != 0.0), &ref_f, "where3");
        assert_bits_eq(&where3_f32(cf, lc, a, la, b, lb), &ref_f, "where3_f32");
        assert_bits_eq(
            &where3_u8(cu, lc, a, la, b, lb),
            &where3(cu, lc, a, la, b, lb, |v| v != 0),
            "where3_u8",
        );
    };
    let make = |si: usize, off: usize| lay(&[rows, cols], &[if si == 0 { 1 } else { stride }, si], off);
    for sc in [0, 1] {
        for sa in [0, 1] {
            for sb in [0, 1] {
                check_w(&make(sc, 1), &make(sa, 2), &make(sb, 3), &cf, &cu, &a, &b);
            }
        }
    }
    for len in 0..=33 {
        let l = Layout::contiguous(Shape::new(&[len]));
        check_w(&l, &l, &l, &cf[..len], &cu[..len], &a[..len], &b[..len]);
    }
    for lg in [lay(&[cols, rows], &[1, stride], 2), lay(&[rows, 11], &[stride, 2], 1)] {
        check_w(&lg, &lg, &lg, &cf, &cu, &a, &b);
    }
    let l_e = lay(&[0, cols], &[cols, 1], 5);
    assert!(
        where3_f32(&[], &l_e, &[], &l_e, &[], &l_e).is_empty()
            && where3_u8(&[], &l_e, &[], &l_e, &[], &l_e).is_empty()
    );
    let n_w = PAR_MIN + 27;
    let lp_w = Layout::contiguous(Shape::new(&[n_w]));
    let rep = |s: &[f32]| -> Vec<f32> { (0..n_w).map(|i| s[i % s.len()]).collect() };
    check_w(
        &lp_w,
        &lp_w,
        &lp_w,
        &rep(&cf),
        &(0..n_w).map(|i| cu[i % cu.len()]).collect::<Vec<_>>(),
        &rep(&a),
        &rep(&b),
    );
}

#[test]
fn strided_update_and_copy_into_exact() {
    let ref_upd = |dst: &[f32], dl: &Layout, src: &[f32], sl: &Layout, f: fn(f32, f32) -> f32| {
        let mut out = dst.to_vec();
        let p = RowPlan::<2>::new(dl.dims(), [dl.strides(), sl.strides()], [dl.offset(), sl.offset()]);
        p.for_rows(0..p.rows, |_, [od, os]| {
            for i in 0..p.len {
                out[od + i * p.inner[0]] = f(out[od + i * p.inner[0]], src[os + i * p.inner[1]]);
            }
        });
        out
    };
    for (dims, ds, doff, ss, soff, dlen, slen) in [
        ([5, 19], [19, 1], 3usize, [19, 1], 7usize, 120usize, 120usize),
        ([2, 18_000], [18_000, 1], 0, [18_000, 1], 0, 36_000, 36_000),
        ([6, 25], [29, 1], 2, [31, 1], 5, 200, 210),
        ([6, 25], [29, 1], 1, [1, 0], 4, 200, 20),
        ([1, 40_000], [1, 1], 0, [0, 0], 3, 40_000, 10),
        ([7, 13], [1, 9], 2, [1, 0], 1, 150, 20),
        ([7, 13], [2, 16], 1, [3, 25], 2, 260, 400),
        ([0, 8], [8, 1], 5, [8, 1], 9, 0, 0),
    ] {
        let (dl, sl) = (lay(&dims, &ds, doff), lay(&dims, &ss, soff));
        let (init, src): (Vec<f32>, Vec<f32>) = (
            (0..dlen).map(|i| (i as f32 * 0.13) - 2.0).collect(),
            (0..slen).map(|i| (i as f32 * 0.29) + 1.5).collect(),
        );
        let (mut gc, mut ga) = (init.clone(), init.clone());
        copy_into(&mut gc, &dl, &src, &sl);
        fill_rows_inplace(&mut ga, &dl, &src, &sl, |d, s| d + s);
        assert_eq!(gc, ref_upd(&init, &dl, &src, &sl, |_, s| s));
        assert_eq!(ga, ref_upd(&init, &dl, &src, &sl, |d, s| d + s));
    }
}
