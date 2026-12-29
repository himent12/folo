//! 16-wide AVX-512F (`__m512`) elementwise activations, transcendental kernels, arithmetic/math unary ops,
//! binary ops, comparisons, and fused bias+activation epilogues.
//!
//! All kernels use pure `avx512f` intrinsics (no `avx512dq`/`avx512bw`/`avx512vl` dependency) and are
//! runtime-dispatched when `avx512f` is detected and `FOLO_NO_AVX512` is unset. Every op executes the exact
//! same IEEE-754 operation sequence as its scalar and AVX2 twins, staying bit-identical across widths.

#![cfg(target_arch = "x86_64")]

use std::arch::x86_64::*;
use std::sync::OnceLock;

use super::simd::{define_exp_silu, x86_loop};
use super::simd_log_tanh::{define_log_tanh, define_simd_ops};
use super::{hardswish_scalar, max_num, min_num, sign};
use crate::Layout;
use crate::backend::{BinaryOp, UnaryOp};

/// Returns `true` when the CPU supports AVX-512F and `FOLO_NO_AVX512` is not set.
#[inline(always)]
pub(crate) fn has_avx512f() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::is_x86_feature_detected!("avx512f") && std::env::var_os("FOLO_NO_AVX512").is_none()
    })
}

// ---------------------------------------------------------------------------
// Pure AVX-512F op table for shared transcendental macros
// ---------------------------------------------------------------------------

macro_rules! avx512_v {
    (ty) => {
        __m512
    };
    (splat $x:expr) => {
        _mm512_set1_ps($x)
    };
    (isplat $x:expr) => {
        _mm512_set1_epi32($x)
    };
    (add $a:expr, $b:expr) => {
        _mm512_add_ps($a, $b)
    };
    (sub $a:expr, $b:expr) => {
        _mm512_sub_ps($a, $b)
    };
    (mul $a:expr, $b:expr) => {
        _mm512_mul_ps($a, $b)
    };
    (div $a:expr, $b:expr) => {
        _mm512_div_ps($a, $b)
    };
    (abs $a:expr) => {
        _mm512_castsi512_ps(_mm512_and_epi32(_mm512_castps_si512($a), _mm512_set1_epi32(0x7FFF_FFFF)))
    };
    (neg_abs $a:expr) => {
        _mm512_castsi512_ps(_mm512_or_epi32(_mm512_castps_si512($a), _mm512_set1_epi32(i32::MIN)))
    };
    (select_sign $pos:expr, $neg:expr, $x:expr) => {
        _mm512_mask_blend_ps(
            _mm512_cmpgt_epi32_mask(_mm512_setzero_si512(), _mm512_castps_si512($x)),
            $pos,
            $neg,
        )
    };
    (sign $a:expr) => {
        _mm512_and_epi32(_mm512_castps_si512($a), _mm512_set1_epi32(i32::MIN))
    };
    (or_sign $a:expr, $s:expr) => {
        _mm512_castsi512_ps(_mm512_or_epi32(_mm512_castps_si512($a), $s))
    };
    (max_b $a:expr, $b:expr) => {
        _mm512_max_ps($a, $b)
    };
    (min_b $a:expr, $b:expr) => {
        _mm512_min_ps($a, $b)
    };
    (ge $a:expr, $b:expr) => {
        _mm512_cmp_ps_mask::<_CMP_GE_OQ>($a, $b)
    };
    (lt $a:expr, $b:expr) => {
        _mm512_cmp_ps_mask::<_CMP_LT_OQ>($a, $b)
    };
    (eq $a:expr, $b:expr) => {
        _mm512_cmp_ps_mask::<_CMP_EQ_OQ>($a, $b)
    };
    (is_nan $a:expr) => {
        _mm512_cmp_ps_mask::<_CMP_UNORD_Q>($a, $a)
    };
    (select $m:expr, $t:expr, $f:expr) => {
        _mm512_mask_blend_ps($m, $f, $t)
    };
    (cast_i $a:expr) => {
        _mm512_castps_si512($a)
    };
    (cast_f $a:expr) => {
        _mm512_castsi512_ps($a)
    };
    (iadd $a:expr, $b:expr) => {
        _mm512_add_epi32($a, $b)
    };
    (isub $a:expr, $b:expr) => {
        _mm512_sub_epi32($a, $b)
    };
    (iand $a:expr, $b:expr) => {
        _mm512_and_epi32($a, $b)
    };
    (ishr $a:expr, $k:literal) => {
        _mm512_srai_epi32::<$k>($a)
    };
    (ishl $a:expr, $k:literal) => {
        _mm512_slli_epi32::<$k>($a)
    };
    (itof $a:expr) => {
        _mm512_cvtepi32_ps($a)
    };
    (mask_i $m:expr, $val:expr) => {
        _mm512_maskz_mov_epi32($m, _mm512_set1_epi32($val))
    };
}

define_exp_silu!(
    avx512_v, [#[target_feature(enable = "avx512f")] #[inline]],
    exp_clamped16, exp_neg_abs16, recip_1_plus16,
    exp16, sigmoid16, silu_op16, sigmoid_deriv16, silu_deriv16
);

define_log_tanh!(
    avx512_v, [#[target_feature(enable = "avx512f")] #[inline]],
    exp_clamped16, exp_neg_abs16, recip_1_plus16,
    ln16, tanh16, tanh_deriv16, softplus16, gelu16, gelu_deriv16
);

/// Fused conv/GEMM epilogue `x * sigmoid(x)` on 16 lanes (AVX-512F FMA), bit-identical to `silu_epilogue_scalar`.
#[target_feature(enable = "avx512f")]
#[inline]
pub(crate) fn silu16(x: __m512) -> __m512 {
    use super::simd::*;
    macro_rules! fm {
        ($a:expr, $b:expr, $c:expr) => {
            _mm512_fmadd_ps($a, $b, $c)
        };
    }
    macro_rules! fnm {
        ($a:expr, $b:expr, $c:expr) => {
            _mm512_fnmadd_ps($a, $b, $c)
        };
    }
    fma_silu_body!(avx512_v, fm, fnm, x)
}

// ---------------------------------------------------------------------------
// AVX-512F unary arithmetic/activation ops and fused bias+activation epilogues
// ---------------------------------------------------------------------------

#[target_feature(enable = "avx512f")]
#[inline]
fn max16_exact(a: __m512, b: __m512) -> __m512 {
    _mm512_mask_blend_ps(_mm512_cmp_ps_mask::<_CMP_UNORD_Q>(b, b), _mm512_max_ps(a, b), a)
}

#[target_feature(enable = "avx512f")]
#[inline]
fn min16_exact(a: __m512, b: __m512) -> __m512 {
    _mm512_mask_blend_ps(_mm512_cmp_ps_mask::<_CMP_UNORD_Q>(b, b), _mm512_min_ps(a, b), a)
}

macro_rules! ops_avx512_v {
    (zero) => (_mm512_setzero_ps());
    (div $a:expr, $b:expr) => (_mm512_div_ps($a, $b));
    (neg $v:expr) => (_mm512_castsi512_ps(_mm512_xor_epi32(_mm512_castps_si512($v), _mm512_set1_epi32(i32::MIN))));
    (sqrt $v:expr) => (_mm512_sqrt_ps($v));
    (max_c $v:expr, $c:expr) => (_mm512_max_ps($v, $c));
    (min_c $v:expr, $c:expr) => (_mm512_min_ps($v, $c));
    (max_exact $a:expr, $b:expr) => (max16_exact($a, $b));
    (min_exact $a:expr, $b:expr) => (min16_exact($a, $b));
    (gt $a:expr, $b:expr) => (_mm512_cmp_ps_mask::<_CMP_GT_OQ>($a, $b));
    (floor $v:expr) => (_mm512_roundscale_ps::<{ _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC }>($v));
    (ceil $v:expr) => (_mm512_roundscale_ps::<{ _MM_FROUND_TO_POS_INF | _MM_FROUND_NO_EXC }>($v));
    (trunc $v:expr) => (_mm512_roundscale_ps::<{ _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC }>($v));
    ($($t:tt)*) => (avx512_v!($($t)*));
}

macro_rules! avx512_go1 {
    ($($t:tt)*) => (x86_loop!(@go1 avx512, "avx512f", _mm512_set1_ps; $($t)*));
}
macro_rules! avx512_go_bias {
    ($($t:tt)*) => (x86_loop!(@go_bias avx512, "avx512f", _mm512_set1_ps, _mm512_add_ps; $($t)*));
}

/// Returns `true` when `l` is contiguous with `>= 16` elements or has a unit-stride innermost dimension `>= 16`.
#[inline]
fn has_wide_inner_run(l: &Layout) -> bool {
    l.numel() >= 16
        && (l.is_contiguous()
            || (l.dims().last().copied().unwrap_or(0) >= 16 && l.strides().last().copied().unwrap_or(0) == 1))
}

define_simd_ops!(
    ops_avx512_v, [#[target_feature(enable = "avx512f")] #[inline]],
    guard_u: |lx| has_avx512f() && has_wide_inner_run(lx),
    guard_b: |v| has_avx512f() && v.len() >= 16,
    go1: avx512_go1, go_bias: avx512_go_bias,
    unary: try_unary_avx512, bias_act: try_bias_act_inplace_avx512
);

/// 16-wide AVX-512F binary op dispatch (`Add`, `Sub`, `Mul`, `Div`, `Maximum`, `Minimum`, `Eq`, `Ne`, `Gt`, `Ge`, `Lt`, `Le`).
pub(super) fn try_binary_avx512(
    op: BinaryOp,
    a: &[f32],
    la: &Layout,
    b: &[f32],
    lb: &Layout,
) -> Option<Vec<f32>> {
    if !has_avx512f()
        || la.numel() < 16
        || (!la.is_contiguous() && la.dims().last().copied().unwrap_or(0) < 16)
        || (!lb.is_contiguous() && lb.dims().last().copied().unwrap_or(0) < 16)
    {
        return None;
    }
    macro_rules! cmp1 {
        ($vx:expr, $vy:expr, $pred:ident) => {
            _mm512_maskz_mov_ps(_mm512_cmp_ps_mask::<$pred>($vx, $vy), _mm512_set1_ps(1.0))
        };
    }
    x86_loop!(
        @try_binary avx512, "avx512f", _mm512_set1_ps, _mm512_add_ps, _mm512_sub_ps, _mm512_mul_ps,
        _mm512_div_ps, max16_exact, min16_exact, cmp1; op, a, la, b, lb
    )
}
