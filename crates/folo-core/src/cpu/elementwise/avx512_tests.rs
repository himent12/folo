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
use super::tests::{check_binary_contig, check_unary_contig};
use crate::backend::{BinaryOp, UnaryOp};
use crate::cpu::test_support::assert_same_val;

#[rustfmt::skip]
const EXTREMES: &[f32] = &[
    -100.0, -20.0, -10.0, -1.0, -0.5, -1e-7, -f32::MIN_POSITIVE, -f32::from_bits(1), -0.0, 0.0,
    f32::from_bits(1), f32::MIN_POSITIVE, 1e-7, 0.5, 1.0, 10.0, 20.0, 100.0, -104.0, -88.0, 88.72, 89.0,
    f32::MAX, f32::MIN, f32::INFINITY, f32::NEG_INFINITY, f32::NAN, f32::from_bits(0x7fc0_1234),
    f32::from_bits(0xffc0_4321),
];
const ODD_LENS: &[usize] = &[0, 1, 7, 15, 16, 17, 31, 33, 1024, 65537];

#[test]
fn avx512_transcendental_primitives_match_scalar_bit_for_bit() {
    if !std::is_x86_feature_detected!("avx512f") {
        return;
    }
    #[target_feature(enable = "avx512f")]
    unsafe fn eval16(f: unsafe fn(__m512) -> __m512, inp: &[f32; 16]) -> [f32; 16] {
        let mut out = [0.0f32; 16];
        // SAFETY: `inp` and `out` are 16-float arrays; AVX-512F detected by caller.
        unsafe { _mm512_storeu_ps(out.as_mut_ptr(), f(_mm512_loadu_ps(inp.as_ptr()))) };
        out
    }
    let mut samples: Vec<f32> = EXTREMES.to_vec();
    samples.extend((0..256).map(|i| -12.0 + i as f32 * (24.0 / 255.0)));
    samples.resize(samples.len().next_multiple_of(16), 0.125);

    type PrimCase = (&'static str, unsafe fn(__m512) -> __m512, fn(f32) -> f32);
    #[rustfmt::skip]
    let cases: &[PrimCase] = &[
        ("exp16", exp16, exp_scalar), ("sigmoid16", sigmoid16, sigmoid_scalar),
        ("silu_op16", silu_op16, silu_scalar), ("silu16_fma", silu16, silu_epilogue_scalar),
        ("sigmoid_deriv16", sigmoid_deriv16, sigmoid_deriv_scalar), ("silu_deriv16", silu_deriv16, silu_deriv_scalar),
        ("ln16", ln16, ln_scalar), ("tanh16", tanh16, tanh_scalar),
        ("tanh_deriv16", tanh_deriv16, tanh_deriv_scalar), ("softplus16", softplus16, softplus_scalar),
        ("gelu16", gelu16, gelu_scalar), ("gelu_deriv16", gelu_deriv16, gelu_deriv_scalar),
    ];
    for arr in samples.as_chunks::<16>().0 {
        for &(name, vec_fn, scalar_fn) in cases {
            // SAFETY: `avx512f` checked at start of test.
            let got = unsafe { eval16(vec_fn, arr) };
            for (lane, (&x, &y)) in arr.iter().zip(&got).enumerate() {
                assert_same_val(y, scalar_fn(x), &format!("{name}[lane={lane}, x={x}]"));
            }
        }
    }
}

#[test]
fn avx512_unary_and_binary_odd_lengths_and_extremes() {
    use BinaryOp::*;
    use UnaryOp::*;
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
    #[rustfmt::skip]
    let unary_cases = [
        (Exp, exp_scalar as fn(f32) -> f32), (Sigmoid, sigmoid_scalar), (Silu, silu_scalar), (Gelu, gelu_scalar),
        (Tanh, tanh_scalar), (Log, ln_scalar), (Softplus, softplus_scalar),
    ];
    for &len in ODD_LENS {
        let (a, b) = (make_vec(len, 0), make_vec(len, 7));
        for (op, ref_fn) in unary_cases {
            check_unary_contig(op, &a, ref_fn, &format!("len={len}"));
        }
        for op in [Add, Sub, Mul, Div, Maximum, Minimum, Gt, Le] {
            check_binary_contig(op, &a, &b, &format!("len={len}"));
        }
    }
}
