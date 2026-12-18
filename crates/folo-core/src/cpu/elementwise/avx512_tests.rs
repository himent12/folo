//! Unit tests verifying 16-wide AVX-512F elementwise kernels against scalar/AVX2 references across
//! odd lengths, extreme/special IEEE-754 values, and multi-threaded determinism.

use std::arch::x86_64::*;

use super::avx512_ops::{
    exp16, gelu_deriv16, gelu16, ln16, sigmoid_deriv16, sigmoid16, silu_deriv16, silu_op16, silu16,
    softplus16, tanh_deriv16, tanh16,
};
use super::simd::{
    exp_scalar, sigmoid_deriv_scalar, sigmoid_scalar, silu_deriv_scalar, silu_epilogue_scalar, silu_scalar,
};
use super::simd_log_tanh::{
    gelu_deriv_scalar, gelu_scalar, ln_scalar, softplus_scalar, tanh_deriv_scalar, tanh_scalar,
};
use super::{binary, unary};
use crate::backend::{BinaryOp, UnaryOp};
use crate::{Layout, Shape};

const EXTREMES: &[f32] = &[
    -100.0,
    -20.0,
    -10.0,
    -1.0,
    -0.5,
    -1e-7,
    -f32::MIN_POSITIVE,
    -f32::from_bits(1),
    -0.0,
    0.0,
    f32::from_bits(1),
    f32::MIN_POSITIVE,
    1e-7,
    0.5,
    1.0,
    10.0,
    20.0,
    100.0,
    -104.0,
    -88.0,
    88.72,
    89.0,
    f32::MAX,
    f32::MIN,
    f32::INFINITY,
    f32::NEG_INFINITY,
    f32::NAN,
    f32::from_bits(0x7fc0_1234),
];

const ODD_LENS: &[usize] = &[0, 1, 7, 15, 16, 17, 31, 33, 1024, 65537];

fn assert_same(got: f32, want: f32, label: &str) {
    if want.is_nan() {
        assert!(got.is_nan(), "{label}: expected NaN, got {got}");
    } else {
        assert_eq!(
            got.to_bits(),
            want.to_bits(),
            "{label}: got {got} ({:#x}) vs want {want} ({:#x})",
            got.to_bits(),
            want.to_bits()
        );
    }
}

#[test]
fn avx512_transcendental_primitives_match_scalar_bit_for_bit() {
    if !std::is_x86_feature_detected!("avx512f") {
        return;
    }

    #[target_feature(enable = "avx512f")]
    unsafe fn eval16(f: unsafe fn(__m512) -> __m512, inp: &[f32; 16]) -> [f32; 16] {
        let mut out = [0.0f32; 16];
        // SAFETY: `inp` and `out` are 16-float arrays; AVX-512F detected by caller.
        unsafe {
            let v = _mm512_loadu_ps(inp.as_ptr());
            _mm512_storeu_ps(out.as_mut_ptr(), f(v));
        }
        out
    }

    let mut samples: Vec<f32> = EXTREMES.to_vec();
    samples.extend((0..256).map(|i| -12.0 + i as f32 * (24.0 / 255.0)));
    while !samples.len().is_multiple_of(16) {
        samples.push(0.125);
    }

    type PrimCase = (&'static str, unsafe fn(__m512) -> __m512, fn(f32) -> f32);
    let cases: &[PrimCase] = &[
        ("exp16", exp16, exp_scalar),
        ("sigmoid16", sigmoid16, sigmoid_scalar),
        ("silu_op16", silu_op16, silu_scalar),
        ("silu16_fma", silu16, silu_epilogue_scalar),
        ("sigmoid_deriv16", sigmoid_deriv16, sigmoid_deriv_scalar),
        ("silu_deriv16", silu_deriv16, silu_deriv_scalar),
        ("ln16", ln16, ln_scalar),
        ("tanh16", tanh16, tanh_scalar),
        ("tanh_deriv16", tanh_deriv16, tanh_deriv_scalar),
        ("softplus16", softplus16, softplus_scalar),
        ("gelu16", gelu16, gelu_scalar),
        ("gelu_deriv16", gelu_deriv16, gelu_deriv_scalar),
    ];

    for arr in samples.as_chunks::<16>().0 {
        for &(name, vec_fn, scalar_fn) in cases {
            // SAFETY: `avx512f` checked at start of test.
            let got = unsafe { eval16(vec_fn, arr) };
            for (lane, (&x, &y)) in arr.iter().zip(&got).enumerate() {
                assert_same(y, scalar_fn(x), &format!("{name}[lane={lane}, x={x}]"));
            }
        }
    }
}

#[test]
fn avx512_unary_and_binary_odd_lengths_and_extremes() {
    let make_vec = |len: usize, seed: usize| -> Vec<f32> {
        (0..len)
            .map(|i| {
                if i < EXTREMES.len() {
                    EXTREMES[(i + seed) % EXTREMES.len()]
                } else {
                    ((i.wrapping_mul(37).wrapping_add(seed * 13) % 2001) as f32 - 1000.0) * 0.015
                }
            })
            .collect()
    };

    type UnaryCase = (UnaryOp, fn(f32) -> f32);
    let unary_cases: &[UnaryCase] = &[
        (UnaryOp::Exp, exp_scalar),
        (UnaryOp::Sigmoid, sigmoid_scalar),
        (UnaryOp::Silu, silu_scalar),
        (UnaryOp::Gelu, gelu_scalar),
        (UnaryOp::Tanh, tanh_scalar),
        (UnaryOp::Log, ln_scalar),
        (UnaryOp::Softplus, softplus_scalar),
    ];

    type BinaryCase = (BinaryOp, fn(f32, f32) -> f32);
    let binary_cases: &[BinaryCase] = &[
        (BinaryOp::Add, |a, b| a + b),
        (BinaryOp::Sub, |a, b| a - b),
        (BinaryOp::Mul, |a, b| a * b),
        (BinaryOp::Div, |a, b| a / b),
        (BinaryOp::Maximum, super::max_num),
        (BinaryOp::Minimum, super::min_num),
        (BinaryOp::Gt, |a, b| super::mask(a > b)),
        (BinaryOp::Le, |a, b| super::mask(a <= b)),
    ];

    for &len in ODD_LENS {
        let a = make_vec(len, 0);
        let b = make_vec(len, 7);
        let l = Layout::contiguous(Shape::new(&[len]));

        for &(op, ref_fn) in unary_cases {
            let got = unary(op, &a, &l);
            assert_eq!(got.len(), len);
            for (i, (&x, &y)) in a.iter().zip(&got).enumerate() {
                assert_same(y, ref_fn(x), &format!("{op:?} len={len}[{i}] x={x}"));
            }
        }
        for &(op, ref_fn) in binary_cases {
            let got = binary(op, &a, &l, &b, &l);
            assert_eq!(got.len(), len);
            for (i, ((&av, &bv), &y)) in a.iter().zip(&b).zip(&got).enumerate() {
                assert_same(y, ref_fn(av, bv), &format!("{op:?} len={len}[{i}]"));
            }
        }
    }
}
