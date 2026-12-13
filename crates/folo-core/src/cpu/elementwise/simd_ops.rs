//! AVX2 vectorised activations, arithmetic/math unary ops, unary backwards, and fused bias+activation epilogues.

#![cfg(target_arch = "x86_64")]

use std::arch::x86_64::*;

use super::simd::{avx2_loop_1, avx2_loop_inplace, has_avx2};
use super::simd_binary::{avx2_bin_loops, max8_exact, min8_exact};
use super::simd_log_tanh::define_simd_ops;
use super::{hardswish_bwd_scalar, hardswish_scalar, map1_with, map2_with, max_num, min_num, sign};
use crate::Layout;
use crate::backend::UnaryOp;

macro_rules! ops_avx2_v {
    (max_exact $a:expr, $b:expr) => (max8_exact($a, $b));
    (min_exact $a:expr, $b:expr) => (min8_exact($a, $b));
    ($($t:tt)*) => (crate::cpu::simd_avx2!($($t)*));
}

macro_rules! avx2_go1 {
    ($x:expr, $lx:expr; $v:ident => $ve:expr, $s:ident => $se:expr $(; $($p:ident => $vp:ident),+)?) => {{
        #[target_feature(enable = "avx2")]
        unsafe fn slice(src: &[f32], dst: &mut [f32] $(, $($p: f32),+)?) {
            $($(let $vp = _mm256_set1_ps($p);)+)?
            let (xt, ot) = avx2_loop_1!(src, dst, $v => $ve);
            ot.iter_mut().zip(xt).for_each(|(o, &$s)| *o = $se);
        }
        // SAFETY: `has_avx2()` checked by caller.
        Some(map1_with($x, $lx, |s, o| unsafe { slice(s, o $(, $($p),+)?) }, |$s| $se))
    }};
}

macro_rules! avx2_go2 {
    ($x:expr, $lx:expr, $g:expr, $lg:expr; $vx:ident, $vg:ident => $ve:expr; $sx:ident, $sg:ident => $se:expr $(; $($p:ident => $vp:ident),+)?) => {{
        let (vv, vs, sv) = avx2_bin_loops!($vx, $vg => $ve; $sx, $sg => $se $(; params $($p => $vp),+)?);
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

macro_rules! avx2_go_bias {
    ($v:expr, $bias:expr; $vx:ident => $ve:expr, $sx:ident => $se:expr $(; $($p:ident => $vp:ident),+)?) => {{
        #[target_feature(enable = "avx2")]
        unsafe fn go(v: &mut [f32], bias: f32 $(, $($p: f32),+)?) {
            let b = _mm256_set1_ps(bias);
            $($(let $vp = _mm256_set1_ps($p);)+)?
            let tail = avx2_loop_inplace!(v, raw => { let $vx = _mm256_add_ps(raw, b); $ve });
            tail.iter_mut().for_each(|slot| { let $sx = *slot + bias; *slot = $se; });
        }
        // SAFETY: `has_avx2()` checked by caller.
        unsafe { go($v, $bias $(, $($p),+)?) };
        true
    }};
}

define_simd_ops!(
    ops_avx2_v, [#[target_feature(enable = "avx2")] #[inline]], guard: has_avx2(),
    go1: avx2_go1, go2: avx2_go2, go_bias: avx2_go_bias,
    unary: try_unary_avx2, bwd: try_unary_backward_avx2, bias_act: try_bias_act_inplace_avx2
);
