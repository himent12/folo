//! AVX2 vectorised activations, arithmetic/math unary ops, unary backwards, and fused bias+activation epilogues.

#![cfg(target_arch = "x86_64")]

use std::arch::x86_64::*;

use super::simd::{has_avx2, x86_loop};
use super::simd_binary::{max8_exact, min8_exact};
use super::simd_log_tanh::define_simd_ops;
use super::{hardswish_bwd_scalar, hardswish_scalar, map2_with, max_num, min_num, sign};
use crate::Layout;
use crate::backend::UnaryOp;

macro_rules! ops_avx2_v {
    (max_exact $a:expr, $b:expr) => (max8_exact($a, $b));
    (min_exact $a:expr, $b:expr) => (min8_exact($a, $b));
    (sign $a:expr) => (_mm256_and_ps(_mm256_set1_ps(-0.0), $a));
    (or_sign $a:expr, $s:expr) => (_mm256_or_ps($a, $s));
    ($($t:tt)*) => (crate::cpu::simd_avx2!($($t)*));
}

macro_rules! avx2_go1 {
    ($($t:tt)*) => (x86_loop!(@go1 avx2, "avx2", _mm256_set1_ps; $($t)*));
}
macro_rules! avx2_go_bias {
    ($($t:tt)*) => (x86_loop!(@go_bias avx2, "avx2", _mm256_set1_ps, _mm256_add_ps; $($t)*));
}
macro_rules! avx2_go2 {
    ($x:expr, $lx:expr, $g:expr, $lg:expr; $vx:ident, $vg:ident => $ve:expr; $sx:ident, $sg:ident => $se:expr $(; $($p:ident => $vp:ident),+)?) => {{
        let (vv, vs, sv) = x86_loop!(@bin_loops avx2, "avx2", _mm256_set1_ps; $vx, $vg => $ve; $sx, $sg => $se $(; params $($p => $vp),+)?);
        // SAFETY: `has_avx2()` checked by caller.
        Some(map2_with(
            $x, $lx, $g, $lg,
            |a, b, o| unsafe { vv(a, b, o $(, $($p),+)?) },
            |a, b, o| unsafe { vs(a, b, o $(, $($p),+)?) },
            |a, b, o| unsafe { sv(a, b, o $(, $($p),+)?) },
            |$sx, $sg| $se,
        ))
    }};
}

define_simd_ops!(
    ops_avx2_v, [#[target_feature(enable = "avx2")] #[inline]],
    guard_u: |lx| has_avx2(),
    guard_b: |v| has_avx2(),
    go1: avx2_go1, go2: avx2_go2, go_bias: avx2_go_bias,
    unary: try_unary_avx2, bwd: try_unary_backward_avx2, bias_act: try_bias_act_inplace_avx2
);
