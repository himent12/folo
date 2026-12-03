use super::simd::silu_epilogue_scalar;
use super::*;
use crate::Shape;

pub(super) fn assert_same_val(got: f32, want: f32, label: &str) {
    if want.is_nan() {
        assert!(got.is_nan(), "{label}: expected NaN, got {got} ({:#010x})", got.to_bits());
    } else {
        assert_eq!(
            got.to_bits(),
            want.to_bits(),
            "{label}: {got} ({:#010x}) vs {want} ({:#010x})",
            got.to_bits(),
            want.to_bits()
        );
    }
}

pub(super) fn assert_bits_eq(got: &[f32], want: &[f32], label: &str) {
    assert_eq!(got.len(), want.len(), "{label}: len");
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        assert_eq!(g.to_bits(), w.to_bits(), "{label}[{i}]: {g} vs {w}");
    }
}

pub(super) fn assert_same_slice(got: &[f32], want: &[f32], label: &str) {
    assert_eq!(got.len(), want.len(), "{label}: len");
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        assert_same_val(g, w, &format!("{label}[{i}]"));
    }
}

fn with_special_grads(n: usize, freq: f32) -> Vec<f32> {
    let mut gs: Vec<f32> = (0..n).map(|i| ((i as f32 * freq).sin()) * 2.5).collect();
    for (k, &gv) in
        [0.0f32, -0.0, f32::INFINITY, f32::NEG_INFINITY, f32::from_bits(0x7fc0_5678)].iter().enumerate()
    {
        gs[k] = gv;
        gs[n - 1 - k] = gv;
    }
    gs
}

#[test]
fn fast_exp_accuracy() {
    let (mut worst, mut x) = (0f64, -87.3f32);
    while x < 88.72 {
        let (e, t) = (fast_exp(x) as f64, (x as f64).exp());
        worst = worst.max(((e - t) / t).abs());
        x += 0.0137;
    }
    assert!(worst < 4e-7, "worst relative error {worst}");
    for x in [88.0f32, 88.5, 88.7, 88.72] {
        let (e, t) = (fast_exp(x) as f64, (x as f64).exp());
        assert!(((e - t) / t).abs() < 4e-7, "{x}: {e} vs {t}");
    }
    for x in [-88.0f32, -95.0, -100.0, -103.0] {
        let (e, t) = (fast_exp(x) as f64, (x as f64).exp());
        assert!((e - t).abs() <= 2.0 * f32::from_bits(1) as f64 + 1e-6 * t, "{x}: {e} vs {t}");
    }
    assert_eq!(fast_exp(88.8), f32::INFINITY);
    assert_eq!(fast_exp(f32::INFINITY), f32::INFINITY);
    assert_eq!(fast_exp(-110.0), 0.0);
    assert_eq!(fast_exp(f32::NEG_INFINITY), 0.0);
    assert!(fast_exp(f32::NAN).is_nan());
    assert_eq!(fast_exp(0.0), 1.0);
}

pub(super) fn check_bias_segments(
    xs: &[f32],
    op: Option<UnaryOp>,
    bias: f32,
    max_seg: usize,
    want_fn: impl Fn(f32) -> f32,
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
        assert_same_val(y, want_fn(x), &format!("bias_act {op:?} bias={bias}"));
    }
}

#[test]
fn silu_and_sigmoid_bias_do_not_depend_on_segment_boundaries() {
    let xs: Vec<f32> = (0..1000).map(|i| (i as f32 * 0.37).sin() * 9.0).collect();
    for (op, scalar) in [
        (UnaryOp::Silu, simd::silu_epilogue_scalar as fn(f32) -> f32),
        (UnaryOp::Sigmoid, simd::sigmoid_scalar),
        (UnaryOp::Tanh, simd_log_tanh::tanh_scalar),
        (UnaryOp::Gelu, simd_log_tanh::gelu_scalar),
    ] {
        check_bias_segments(&xs, Some(op), 0.25, 20, |x| scalar(x + 0.25));
    }
}

#[test]
fn silu_avx2_error_bound() {
    let silu_ref = |x: f64| x / (1.0 + (-x).exp());
    let check = |xs: &[f32]| {
        let mut v = xs.to_vec();
        silu_bias_inplace(&mut v, 0.0);
        let mut worst = 0f64;
        for (&x, &y) in xs.iter().zip(&v) {
            let want = silu_ref(x as f64);
            let err = (y as f64 - want).abs();
            let slack = (x.abs() as f64 + 1.0) * 2.0 * f32::from_bits(1) as f64;
            assert!(err <= SILU_MAX_REL_ERR * want.abs() + slack, "silu({x}) = {y}, want {want}");
            if want.abs() > 1e-30 {
                worst = worst.max(err / want.abs());
            }
        }
        worst
    };
    let xs: Vec<f32> = (0..400_003).map(|i| -100.0 + i as f32 * 5e-4).collect();
    let worst = check(&xs);
    let mut tails: Vec<f32> =
        [-104.0f32, -103.5, -95.0, -88.0, -87.3, -20.0, -1e-30, 1e-30, 1e-7, 20.0, 88.7, 1e30, f32::MAX]
            .into_iter()
            .chain((0..64).map(|i| -0.5 + i as f32 / 64.0))
            .collect();
    check(&tails);
    println!("worst relative error of the vectorised SiLU: {worst:e}");
    let mut sp = vec![f32::NAN, f32::INFINITY, -0.0, 0.0, -110.0, f32::MIN, 3.0, -3.0, 1.0];
    silu_bias_inplace(&mut sp, 0.0);
    assert!(
        sp[0].is_nan()
            && sp[1] == f32::INFINITY
            && sp[2] == 0.0
            && sp[3] == 0.0
            && sp[4] <= 0.0
            && sp[4] > -1e-40
    );
    let mut b = vec![0.5f32; 19];
    silu_bias_inplace(&mut b, -1.5);
    assert!(b.iter().all(|&y| ((y as f64) - silu_ref(-1.0)).abs() < 1e-6));

    tails.extend([0.0f32, -0.0, f32::INFINITY, -110.0, f32::MIN, 3.0, -3.0, 1.0, -1.0, 0.25]);
    let mut avx_out = tails.clone();
    silu_bias_inplace(&mut avx_out, 0.0);
    for (&x, &y) in tails.iter().zip(&avx_out) {
        assert_eq!(silu_epilogue_scalar(x + 0.0).to_bits(), y.to_bits(), "silu_bias mismatch at {x}");
    }
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
        for ch in tails.chunks(8) {
            let (mut v, mut got) = ([0f32; 8], [0f32; 8]);
            v[..ch.len()].copy_from_slice(ch);
            // SAFETY: AVX2 and FMA were detected.
            unsafe {
                use std::arch::x86_64::*;
                _mm256_storeu_ps(got.as_mut_ptr(), silu8(_mm256_loadu_ps(v.as_ptr())));
            }
            for (&x, &y) in v.iter().zip(&got) {
                assert_eq!(silu_epilogue_scalar(x).to_bits(), y.to_bits(), "silu8 mismatch at {x}");
            }
        }
    }
    assert!(silu_epilogue_scalar(f32::NAN).is_nan());
}

#[test]
fn exp_sigmoid_silu_simd_accuracy_and_edges() {
    let mut xs: Vec<f32> = (0..100_000).map(|i| -105.0 + i as f32 * 0.002_05).collect();
    xs.extend([
        f32::NEG_INFINITY,
        -110.0,
        -104.0,
        -103.5,
        -95.0,
        -90.0,
        -88.0,
        -87.3,
        -20.0,
        -1.0,
        -1e-30,
        -0.0,
        0.0,
        1e-30,
        1e-7,
        1.0,
        20.0,
        88.0,
        88.72,
        88.8,
        90.0,
        110.0,
        f32::MAX,
        f32::MIN,
        f32::INFINITY,
        f32::NAN,
        f32::from_bits(0x7fc0_1234),
    ]);
    assert_eq!(xs.len() % 16, 11);
    let n = xs.len();
    let gs = with_special_grads(n, 0.73);

    let (mut y_exp, mut y_sig, mut y_silu) = (vec![0f32; n], vec![0f32; n], vec![0f32; n]);
    let (mut b_exp, mut b_sig, mut b_silu, mut b_sp) =
        (vec![0f32; n], vec![0f32; n], vec![0f32; n], vec![0f32; n]);
    simd::exp_slice(&xs, &mut y_exp);
    simd::sigmoid_slice(&xs, &mut y_sig);
    simd::silu_slice(&xs, &mut y_silu);
    simd::exp_bwd_slice(&xs, &gs, &mut b_exp);
    simd::sigmoid_bwd_slice(&xs, &gs, &mut b_sig);
    simd::silu_bwd_slice(&xs, &gs, &mut b_silu);
    simd::softplus_bwd_slice(&xs, &gs, &mut b_sp);

    let sub = f32::from_bits(1) as f64;
    for i in 0..n {
        let (x, g) = (xs[i], gs[i]);
        assert_eq!(y_exp[i].to_bits(), simd::exp_scalar(x).to_bits(), "exp bits at {x}");
        assert_eq!(y_sig[i].to_bits(), simd::sigmoid_scalar(x).to_bits(), "sigmoid bits at {x}");
        assert_same_val(y_silu[i], simd::silu_scalar(x), "silu");
        assert_same_val(y_silu[i], silu(x), "public silu");
        assert_same_val(b_exp[i], g * simd::exp_scalar(x), "exp_bwd");
        assert_same_val(b_sig[i], g * simd::sigmoid_deriv_scalar(x), "sig_bwd");
        assert_same_val(b_silu[i], simd::silu_bwd_scalar(x, g), "silu_bwd");
        assert_same_val(b_silu[i], silu_backward(x, g), "public silu_backward");
        assert_same_val(b_sp[i], g * simd::sigmoid_scalar(x), "softplus_bwd");
        if x.is_nan() {
            assert!(y_exp[i].is_nan() && y_sig[i].is_nan() && y_silu[i].is_nan());
            assert!(b_exp[i].is_nan() && b_sig[i].is_nan() && b_silu[i].is_nan() && b_sp[i].is_nan());
            continue;
        }
        let (x64, g64) = (x as f64, g as f64);
        let want_exp = x64.exp();
        if want_exp.is_infinite() || want_exp > f32::MAX as f64 {
            assert_eq!(y_exp[i], f32::INFINITY, "exp overflow at {x}");
        } else {
            assert!((y_exp[i] as f64 - want_exp).abs() <= 4e-7 * want_exp + 2.0 * sub, "exp({x})");
        }
        let want_sig = 1.0 / (1.0 + (-x64).exp());
        assert!((y_sig[i] as f64 - want_sig).abs() <= 5e-7 * want_sig + 2.0 * sub, "sigmoid({x})");
        if !g.is_finite() {
            continue;
        }
        let slack_g = (2.0 * g64.abs() + 1.0) * sub;
        let want_eb = g64 * want_exp;
        if want_eb.is_finite() && want_eb.abs() <= f32::MAX as f64 && want_exp <= f32::MAX as f64 {
            assert!((b_exp[i] as f64 - want_eb).abs() <= 5e-7 * want_eb.abs() + slack_g, "exp_bwd({x})");
        }
        assert!(
            (b_sp[i] as f64 - g64 * want_sig).abs() <= 6e-7 * (g64 * want_sig).abs() + slack_g,
            "sp_bwd({x})"
        );
        let dsig = (-x64.abs()).exp() / (1.0 + (-x64.abs()).exp()).powi(2);
        assert!((b_sig[i] as f64 - g64 * dsig).abs() <= 8e-7 * (g64 * dsig).abs() + slack_g, "sig_bwd({x})");
        if x.is_finite() {
            let want_sib = g64 * (want_sig + x64 * dsig);
            let scale = g64.abs() * (want_sig + x64.abs() * dsig);
            let slack = ((x64.abs() + 1.0) * g64.abs() * 2.0 + 1.0) * sub;
            assert!((b_silu[i] as f64 - want_sib).abs() <= 8e-7 * scale + slack, "silu_bwd({x})");
        }
    }

    assert_eq!(
        (simd::exp_scalar(0.0), simd::exp_scalar(-0.0), simd::exp_scalar(90.0)),
        (1.0, 1.0, f32::INFINITY)
    );
    assert_eq!((simd::exp_scalar(f32::INFINITY), simd::exp_scalar(f32::NEG_INFINITY)), (f32::INFINITY, 0.0));
    assert!(simd::exp_scalar(-90.0) > 0.0 && simd::exp_scalar(-90.0) < 1e-38);
    assert_eq!(
        (simd::sigmoid_scalar(0.0), simd::sigmoid_scalar(-0.0), simd::sigmoid_scalar(90.0)),
        (0.5, 0.5, 1.0)
    );
    assert_eq!((simd::sigmoid_scalar(f32::INFINITY), simd::sigmoid_scalar(f32::NEG_INFINITY)), (1.0, 0.0));
    assert_eq!(
        (
            2.0 * simd::sigmoid_deriv_scalar(0.0),
            2.0 * simd::sigmoid_deriv_scalar(f32::INFINITY),
            2.0 * simd::sigmoid_deriv_scalar(f32::NEG_INFINITY)
        ),
        (0.5, 0.0, 0.0)
    );
    assert_eq!((simd::silu_bwd_scalar(0.0, 2.0), simd::silu_bwd_scalar(90.0, 2.0)), (1.0, 2.0));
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
        // SAFETY: `inp` and `got` are 4 floats.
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
fn vectorized_ops_match_across_strided_and_broadcast_layouts() {
    let (rows, cols) = (3usize, 29usize);
    let mut x_data: Vec<f32> = (0..rows * (cols + 3)).map(|i| -4.0 + (i as f32) * 0.09).collect();
    let g_data: Vec<f32> = (0..rows * (cols + 3)).map(|i| ((i as f32) * 0.41).cos() * 1.7).collect();
    for r in 0..rows {
        let base = r * (cols + 3);
        x_data[base + 24..base + 29].copy_from_slice(&[-0.0, 0.0, -90.0, -103.0, 88.5]);
    }
    let l_unit = Layout::new(Shape::new(&[rows, cols]), vec![cols + 3, 1].into(), 0);
    let l_trans = Layout::new(Shape::new(&[cols, rows]), vec![1, cols + 3].into(), 0);
    let l_row_bc = Layout::new(Shape::new(&[rows, cols]), vec![1, 0].into(), 0);
    let l_c = Layout::contiguous(Shape::new(&[rows, cols]));
    let l_empty = Layout::contiguous(Shape::new(&[0, cols]));
    let (x_contig, g_contig) = (copy_strided(&x_data, &l_unit), copy_strided(&g_data, &l_unit));
    let (x_row_contig, g_row_contig) = (copy_strided(&x_data, &l_row_bc), copy_strided(&g_data, &l_row_bc));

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
        let ref_y = unary(op, &x_contig, &l_c);
        assert_bits_eq(&unary(op, &x_data, &l_unit), &ref_y, &format!("unary {op:?} unit"));
        let trans_y = unary(op, &x_data, &l_trans);
        for r in 0..rows {
            for c in 0..cols {
                assert_eq!(
                    trans_y[c * rows + r].to_bits(),
                    ref_y[r * cols + c].to_bits(),
                    "unary {op:?} trans"
                );
            }
        }
        assert!(unary(op, &[], &l_empty).is_empty());

        let ref_b = unary_backward(op, &x_contig, &l_c, &g_contig, &l_c);
        assert_same_slice(&unary_backward(op, &x_data, &l_unit, &g_data, &l_unit), &ref_b, "bwd (1,1)");
        assert_same_slice(
            &unary_backward(op, &x_data, &l_unit, &g_data, &l_row_bc),
            &unary_backward(op, &x_contig, &l_c, &g_row_contig, &l_c),
            "bwd (1,0)",
        );
        assert_same_slice(
            &unary_backward(op, &x_data, &l_row_bc, &g_data, &l_unit),
            &unary_backward(op, &x_row_contig, &l_c, &g_contig, &l_c),
            "bwd (0,1)",
        );
        let trans_b = unary_backward(op, &x_data, &l_trans, &g_data, &l_trans);
        for r in 0..rows {
            for c in 0..cols {
                assert_same_val(trans_b[c * rows + r], ref_b[r * cols + c], "bwd non-unit");
            }
        }
        assert!(unary_backward(op, &[], &l_empty, &[], &l_empty).is_empty());
    }

    let n_big = PAR_MIN + 29;
    let x_big: Vec<f32> = (0..n_big).map(|i| -3.0 + (i % 97) as f32 * 0.06).collect();
    let (l_big, l_bc) =
        (Layout::contiguous(Shape::new(&[n_big])), Layout::new(Shape::new(&[n_big]), vec![0].into(), 0));
    let g_dense = vec![0.75f32; n_big];
    for op in ops {
        assert_bits_eq(
            &unary_backward(op, &x_big, &l_big, &[0.75], &l_bc),
            &unary_backward(op, &x_big, &l_big, &g_dense, &l_big),
            &format!("parallel (1,0) bwd {op:?}"),
        );
    }
}

#[test]
fn erf_accuracy() {
    let reference = |x: f64| {
        let (mut term, mut sum) = (x, x);
        for n in 1..200 {
            term *= -x * x / n as f64;
            sum += term / (2 * n + 1) as f64;
        }
        sum * std::f64::consts::FRAC_2_SQRT_PI
    };
    let (mut worst, mut x) = (0f64, -4.5f32);
    while x <= 4.5 {
        let (got, want) = (erf(x) as f64, reference(x as f64));
        let a = (want.abs() as f32).max(f32::MIN_POSITIVE);
        let ulp = (f32::from_bits(a.to_bits() + 1) - a) as f64;
        worst = worst.max((got - want).abs() / ulp);
        x += 0.00731;
    }
    assert!(worst <= 2.0, "worst error {worst} ulp");
    for x in [1e-30f32, 1e-8, -3e-5] {
        let want = x as f64 * std::f64::consts::FRAC_2_SQRT_PI;
        assert!(((erf(x) as f64) - want).abs() <= 1e-7 * want.abs(), "{x}");
    }
    assert_eq!((erf(0.0), erf(10.0), erf(f32::NEG_INFINITY)), (0.0, 1.0, -1.0));
    assert!(erf(-0.0).is_sign_negative() && erf(f32::NAN).is_nan());
}

#[test]
fn log_tanh_softplus_simd_accuracy_and_edges() {
    let mut ln_xs: Vec<f32> = (0..80_000)
        .map(|i| 2.0f64.powf(-126.0 + (i as f64) * (253.0 / 80_000.0)) as f32)
        .chain((0..20_000).map(|i| 0.5 + i as f32 * 7.5e-5))
        .collect();
    ln_xs.extend([
        f32::from_bits(1),
        f32::from_bits(0x0040_0000),
        f32::from_bits(0x007F_FFFF),
        f32::MIN_POSITIVE,
        std::f32::consts::FRAC_1_SQRT_2,
        1.0,
        std::f32::consts::SQRT_2,
        2.0,
        f32::MAX,
        0.0,
        -0.0,
        -1.0,
        -1e-30,
        f32::NEG_INFINITY,
        f32::INFINITY,
        f32::NAN,
        f32::from_bits(0x7fc0_1234),
    ]);
    assert_ne!(ln_xs.len() % 16, 0);
    let ln_gs: Vec<f32> = (0..ln_xs.len()).map(|i| ((i as f32 * 0.53).cos()) * 3.0).collect();
    let (mut y_ln, mut b_ln, mut b_ln_bc) =
        (vec![0f32; ln_xs.len()], vec![0f32; ln_xs.len()], vec![0f32; ln_xs.len()]);
    simd_log_tanh::ln_slice(&ln_xs, &mut y_ln);
    simd_log_tanh::log_bwd_slice(&ln_xs, &ln_gs, &mut b_ln);
    simd_log_tanh::log_bwd_broadcast_g(&ln_xs, 1.5, &mut b_ln_bc);

    for i in 0..ln_xs.len() {
        let (x, g) = (ln_xs[i], ln_gs[i]);
        assert_eq!(y_ln[i].to_bits(), simd_log_tanh::ln_scalar(x).to_bits(), "ln bits at {x}");
        assert_same_val(b_ln[i], g / x, "log_bwd");
        assert_same_val(b_ln_bc[i], 1.5 / x, "log_bwd_bc");
        if x.is_nan() {
            assert_eq!(y_ln[i].to_bits(), x.to_bits(), "ln NaN payload");
        } else if x < 0.0 {
            assert!(y_ln[i].is_nan());
        } else if x == 0.0 {
            assert_eq!(y_ln[i], f32::NEG_INFINITY);
        } else if x.is_infinite() {
            assert_eq!(y_ln[i], f32::INFINITY);
        } else {
            let want = (x as f64).ln();
            assert!((y_ln[i] as f64 - want).abs() <= 4e-7 * want.abs() + 2e-7, "ln({x})");
        }
    }
    assert_eq!(simd_log_tanh::ln_scalar(1.0), 0.0);

    let mut xs: Vec<f32> = (0..100_000)
        .map(|i| -105.0 + i as f32 * 0.002_1)
        .chain((0..1000).map(|i| -1.0 + i as f32 * 0.002))
        .collect();
    xs.extend([
        f32::NEG_INFINITY,
        -110.0,
        -104.0,
        -90.0,
        -52.0,
        -40.0,
        -20.0,
        -10.0,
        -0.625,
        -1e-7,
        -1e-30,
        -f32::from_bits(1),
        -0.0,
        0.0,
        f32::from_bits(1),
        1e-30,
        1e-7,
        0.625,
        10.0,
        20.0,
        40.0,
        52.0,
        90.0,
        110.0,
        f32::MAX,
        f32::MIN,
        f32::INFINITY,
        f32::NAN,
        f32::from_bits(0x7fc0_4321),
    ]);
    assert_ne!(xs.len() % 16, 0);
    let n = xs.len();
    let gs = with_special_grads(n, 0.71);
    let (mut y_th, mut b_th, mut b_th_bc, mut y_sp) =
        (vec![0f32; n], vec![0f32; n], vec![0f32; n], vec![0f32; n]);
    simd_log_tanh::tanh_slice(&xs, &mut y_th);
    simd_log_tanh::tanh_bwd_slice(&xs, &gs, &mut b_th);
    simd_log_tanh::tanh_bwd_broadcast_g(&xs, 1.25, &mut b_th_bc);
    simd_log_tanh::softplus_slice(&xs, &mut y_sp);

    let sub = f32::from_bits(1) as f64;
    for i in 0..n {
        let (x, g) = (xs[i], gs[i]);
        assert_eq!(y_th[i].to_bits(), simd_log_tanh::tanh_scalar(x).to_bits(), "tanh bits at {x}");
        assert_eq!(y_sp[i].to_bits(), simd_log_tanh::softplus_scalar(x).to_bits(), "softplus bits at {x}");
        assert_same_val(b_th[i], g * simd_log_tanh::tanh_deriv_scalar(x), "tanh_bwd");
        assert_same_val(b_th_bc[i], 1.25 * simd_log_tanh::tanh_deriv_scalar(x), "tanh_bwd_bc");
        if x.is_nan() {
            assert_eq!(y_th[i].to_bits(), x.to_bits());
            assert_eq!(y_sp[i].to_bits(), x.to_bits());
            assert!(b_th[i].is_nan());
            continue;
        }
        let x64 = x as f64;
        let want_th = x64.tanh();
        assert!((y_th[i] as f64 - want_th).abs() <= 5e-7 * want_th.abs() + 2.0 * sub, "tanh({x})");
        let want_sp = x64.max(0.0) + (-x64.abs()).exp().ln_1p();
        if want_sp.is_infinite() {
            assert_eq!(y_sp[i], f32::INFINITY);
        } else {
            assert!((y_sp[i] as f64 - want_sp).abs() <= 6e-7 * want_sp + 2.0 * sub, "softplus({x})");
        }
        if g.is_finite() {
            let e2 = (-2.0 * x64.abs()).exp();
            let want_tb = g as f64 * (4.0 * e2 / ((1.0 + e2) * (1.0 + e2)));
            assert!(
                (b_th[i] as f64 - want_tb).abs()
                    <= 8e-7 * want_tb.abs() + (4.0 * (g as f64).abs() + 1.0) * sub
            );
        }
    }
    assert_eq!(simd_log_tanh::tanh_scalar(0.0).to_bits(), 0.0f32.to_bits());
    assert_eq!(simd_log_tanh::tanh_scalar(-0.0).to_bits(), (-0.0f32).to_bits());
    assert_eq!(
        (simd_log_tanh::tanh_scalar(f32::INFINITY), simd_log_tanh::tanh_scalar(f32::NEG_INFINITY)),
        (1.0, -1.0)
    );
    assert_eq!(
        (
            simd_log_tanh::tanh_deriv_scalar(0.0),
            simd_log_tanh::tanh_deriv_scalar(f32::INFINITY),
            simd_log_tanh::tanh_deriv_scalar(f32::NEG_INFINITY)
        ),
        (1.0, 0.0, 0.0)
    );
    assert!(
        simd_log_tanh::tanh_deriv_scalar(1e-6) <= 1.0
            && simd_log_tanh::tanh_deriv_scalar(1e-6) * f32::MAX <= f32::MAX
    );
    assert_eq!(
        (simd_log_tanh::softplus_scalar(f32::INFINITY), simd_log_tanh::softplus_scalar(f32::NEG_INFINITY)),
        (f32::INFINITY, 0.0)
    );

    let (mut y_ge, mut b_ge, mut b_ge_bc) = (vec![0f32; n], vec![0f32; n], vec![0f32; n]);
    simd_log_tanh::gelu_slice(&xs, &mut y_ge);
    simd_log_tanh::gelu_bwd_slice(&xs, &gs, &mut b_ge);
    simd_log_tanh::gelu_bwd_broadcast_g(&xs, 1.25, &mut b_ge_bc);
    let k64 = (2.0f64 / std::f64::consts::PI).sqrt();
    for i in 0..n {
        let (x, g) = (xs[i], gs[i]);
        assert_eq!(y_ge[i].to_bits(), simd_log_tanh::gelu_scalar(x).to_bits(), "gelu bits at {x}");
        assert_same_val(b_ge[i], g * simd_log_tanh::gelu_deriv_scalar(x), "gelu_bwd");
        assert_same_val(b_ge_bc[i], 1.25 * simd_log_tanh::gelu_deriv_scalar(x), "gelu_bwd_bc");
        if x.is_nan() {
            assert_eq!(y_ge[i].to_bits(), x.to_bits());
            assert!(b_ge[i].is_nan());
            continue;
        }
        let x64 = x as f64;
        let want_ge = if x64.abs() >= 10.0 {
            if x64 >= 0.0 { x64 } else { 0.0 }
        } else {
            0.5 * x64 * (1.0 + (k64 * (x64 + 0.044_715 * x64 * x64 * x64)).tanh())
        };
        if want_ge.is_infinite() {
            assert_eq!(y_ge[i], f32::INFINITY);
        } else {
            assert!(
                (y_ge[i] as f64 - want_ge).abs() <= 2e-6 * want_ge.abs() + 2e-6,
                "gelu({x}) = {}, want {want_ge}",
                y_ge[i]
            );
        }
        if g.is_finite() {
            let want_d = if x64.abs() >= 10.0 {
                if x64 >= 0.0 { 1.0 } else { 0.0 }
            } else {
                let u = k64 * (x64 + 0.044_715 * x64 * x64 * x64);
                let t = u.tanh();
                let sech2 = 1.0 - t * t;
                let du = k64 * (1.0 + 3.0 * 0.044_715 * x64 * x64);
                0.5 * (1.0 + t + x64 * sech2 * du)
            };
            let want_gb = g as f64 * want_d;
            assert!(
                (b_ge[i] as f64 - want_gb).abs() <= 4e-6 * (g as f64).abs().max(1.0),
                "gelu_bwd({x}, {g}) = {}, want {want_gb}",
                b_ge[i]
            );
        }
    }
    assert_eq!(simd_log_tanh::gelu_scalar(0.0).to_bits(), 0.0f32.to_bits());
    assert_eq!(simd_log_tanh::gelu_scalar(-0.0).to_bits(), (-0.0f32).to_bits());
    assert_eq!(
        (
            simd_log_tanh::gelu_scalar(20.0),
            simd_log_tanh::gelu_scalar(-20.0),
            simd_log_tanh::gelu_scalar(f32::INFINITY),
            simd_log_tanh::gelu_scalar(f32::NEG_INFINITY),
        ),
        (20.0, 0.0, f32::INFINITY, 0.0)
    );
    assert_eq!(
        (
            simd_log_tanh::gelu_deriv_scalar(20.0),
            simd_log_tanh::gelu_deriv_scalar(-20.0),
            simd_log_tanh::gelu_deriv_scalar(f32::INFINITY),
            simd_log_tanh::gelu_deriv_scalar(f32::NEG_INFINITY),
        ),
        (1.0, 0.0, 1.0, 0.0)
    );
    assert!(simd_log_tanh::gelu_deriv_scalar(f32::NAN).is_nan());
}

#[test]
fn strided_update_and_copy_into_fast_paths() {
    let ref_update = |dst: &[f32], dl: &Layout, src: &[f32], sl: &Layout, f: fn(f32, f32) -> f32| {
        let mut out = dst.to_vec();
        let p = RowPlan::<2>::new(dl.dims(), [dl.strides(), sl.strides()], [dl.offset(), sl.offset()]);
        p.for_rows(0..p.rows, |_, [od, os]| {
            for i in 0..p.len {
                out[od + i * p.inner[0]] = f(out[od + i * p.inner[0]], src[os + i * p.inner[1]]);
            }
        });
        out
    };
    let cases = [
        (vec![5, 19], vec![19, 1], 3usize, vec![19, 1], 7usize, 120usize, 120usize),
        (vec![2, 18_000], vec![18_000, 1], 0, vec![18_000, 1], 0, 36_000, 36_000),
        (vec![6, 25], vec![29, 1], 2, vec![31, 1], 5, 200, 210),
        (vec![6, 25], vec![29, 1], 1, vec![1, 0], 4, 200, 20),
        (vec![1, 40_000], vec![1, 1], 0, vec![0, 0], 3, 40_000, 10),
        (vec![7, 13], vec![1, 9], 2, vec![1, 0], 1, 150, 20),
        (vec![7, 13], vec![2, 16], 1, vec![3, 25], 2, 260, 400),
        (vec![0, 8], vec![8, 1], 5, vec![8, 1], 9, 0, 0),
    ];
    for (dims, ds, doff, ss, soff, dlen, slen) in cases {
        let (dl, sl) = (
            Layout::new(Shape::new(&dims), ds.into(), doff),
            Layout::new(Shape::new(&dims), ss.into(), soff),
        );
        let init_dst: Vec<f32> = (0..dlen).map(|i| (i as f32 * 0.13) - 2.0).collect();
        let src: Vec<f32> = (0..slen).map(|i| (i as f32 * 0.29) + 1.5).collect();
        let (mut got_copy, mut got_add) = (init_dst.clone(), init_dst.clone());
        copy_into(&mut got_copy, &dl, &src, &sl);
        assert_eq!(got_copy, ref_update(&init_dst, &dl, &src, &sl, |_, s| s), "copy_into {dims:?}");
        fill_rows_inplace(&mut got_add, &dl, &src, &sl, |d, s| d + s);
        assert_eq!(got_add, ref_update(&init_dst, &dl, &src, &sl, |d, s| d + s), "strided_update {dims:?}");
    }
}

#[test]
fn transpose_2d_and_copy_strided_f32_bitwise_exact() {
    for &(rows, cols, src_pad, dst_pad) in &[
        (1, 1, 0, 0),
        (7, 9, 0, 0),
        (8, 8, 0, 0),
        (13, 29, 3, 5),
        (32, 32, 0, 0),
        (37, 41, 7, 2),
        (73, 19, 1, 4),
        (257, 193, 5, 3),
    ] {
        let (src_rs, dst_rs) = (cols + src_pad, rows + dst_pad);
        let mut src: Vec<f32> = (0..rows * src_rs).map(|i| (i as f32) * 0.5 - 10.0).collect();
        if src.len() > 3 {
            (src[0], src[1], src[2]) = (-0.0, f32::from_bits(0x7fc0_1234), f32::NEG_INFINITY);
        }
        let mut dst = vec![-999.0f32; cols * dst_rs];
        transpose_f32_2d(&src, src_rs, &mut dst, dst_rs, rows, cols);
        for j in 0..cols {
            for i in 0..rows {
                assert_eq!(
                    dst[j * dst_rs + i].to_bits(),
                    src[i * src_rs + j].to_bits(),
                    "({rows}x{cols}) ({j},{i})"
                );
            }
        }
    }
    let layouts: &[(Vec<usize>, Vec<usize>, usize, usize)] = &[
        (vec![5, 37, 29], vec![37 * 29, 1, 37], 0, 5 * 37 * 29),
        (vec![193, 211], vec![1, 193], 7, 193 * 211 + 10),
        (vec![2, 181, 191], vec![181 * 191, 1, 181], 0, 2 * 181 * 191),
        (vec![6, 73, 83], vec![73 * 83, 1, 73], 0, 6 * 73 * 83),
        (vec![2, 17, 13, 19], vec![19 * 17 * 13, 13, 1, 17 * 13], 0, 2 * 19 * 17 * 13),
        (vec![2, 19, 17, 13], vec![17 * 13 * 19, 1, 13 * 19, 19], 0, 2 * 17 * 13 * 19),
        (vec![15, 11], vec![1, 3], 2, 15 + 10 * 3 + 4),
        (vec![4, 17], vec![1, 0], 1, 10),
        (vec![0, 12], vec![12, 1], 5, 0),
    ];
    for (dims, strides, off, buf_len) in layouts {
        let l = Layout::new(Shape::new(dims), strides.clone().into(), *off);
        let mut src: Vec<f32> = (0..*buf_len).map(|i| (i as f32) * 0.25 - 3.0).collect();
        if *buf_len > 2 {
            (src[0], src[1]) = (-0.0, f32::from_bits(0x7fc0_beef));
        }
        assert_bits_eq(
            &copy_strided_f32(&src, &l),
            &copy_strided(&src, &l),
            &format!("copy_strided_f32 {dims:?}"),
        );
    }
}
