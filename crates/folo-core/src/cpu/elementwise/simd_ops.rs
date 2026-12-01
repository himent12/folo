//! AVX2 vectorised activations, arithmetic/math unary ops, unary backwards, and fused bias+activation epilogues.

#![cfg(target_arch = "x86_64")]

use std::arch::x86_64::*;

use super::simd::{avx2_loop_1, avx2_loop_inplace, has_avx2};
use super::simd_binary::{avx2_bin_loops, max8_exact, min8_exact};
use super::{hardswish_bwd_scalar, hardswish_scalar, map1_with, map2_with, max_num, min_num, sign};
use crate::Layout;
use crate::backend::UnaryOp;

#[target_feature(enable = "avx2")]
#[inline]
fn hardswish8(v: __m256) -> __m256 {
    let clamped = _mm256_min_ps(
        _mm256_max_ps(_mm256_add_ps(v, _mm256_set1_ps(3.0)), _mm256_setzero_ps()),
        _mm256_set1_ps(6.0),
    );
    _mm256_mul_ps(_mm256_mul_ps(v, clamped), _mm256_set1_ps(1.0 / 6.0))
}

#[target_feature(enable = "avx2")]
#[inline]
fn hardswish_bwd8(x: __m256, g: __m256) -> __m256 {
    let c3 = _mm256_set1_ps(3.0);
    let mid = _mm256_mul_ps(
        _mm256_mul_ps(g, _mm256_add_ps(_mm256_mul_ps(_mm256_set1_ps(2.0), x), c3)),
        _mm256_set1_ps(1.0 / 6.0),
    );
    let r = _mm256_blendv_ps(mid, g, _mm256_cmp_ps::<_CMP_GT_OQ>(x, c3));
    _mm256_blendv_ps(r, _mm256_setzero_ps(), _mm256_cmp_ps::<_CMP_LT_OQ>(x, _mm256_set1_ps(-3.0)))
}

/// Exact round-half-away-from-zero (`f32::round`) across all 2^32 binary32 values.
#[target_feature(enable = "avx2")]
#[inline]
fn round_away8(v: __m256) -> __m256 {
    let sign_bit = _mm256_set1_ps(-0.0);
    let r = _mm256_round_ps::<{ _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC }>(_mm256_add_ps(
        _mm256_andnot_ps(sign_bit, v),
        _mm256_set1_ps(f32::from_bits(0x3eff_ffff)),
    ));
    _mm256_or_ps(r, _mm256_and_ps(v, sign_bit))
}

#[target_feature(enable = "avx2")]
#[inline]
fn sign8(v: __m256) -> __m256 {
    let zero = _mm256_setzero_ps();
    let pos = _mm256_and_ps(_mm256_cmp_ps::<_CMP_GT_OQ>(v, zero), _mm256_set1_ps(1.0));
    let neg = _mm256_and_ps(_mm256_cmp_ps::<_CMP_LT_OQ>(v, zero), _mm256_set1_ps(-1.0));
    _mm256_or_ps(pos, neg)
}

/// AVX2 unary forward dispatch. Returns `None` if AVX2 is unavailable or `op` is handled elsewhere.
pub(super) fn try_unary_avx2(op: UnaryOp, x: &[f32], lx: &Layout) -> Option<Vec<f32>> {
    if !has_avx2() {
        return None;
    }
    macro_rules! go {
        ($v:ident => $vexpr:expr, $s:ident => $sexpr:expr $(; params $($p:ident => $vp:ident),+)?) => {{
            #[target_feature(enable = "avx2")]
            unsafe fn slice(src: &[f32], dst: &mut [f32] $(, $($p: f32),+)?) {
                $($(let $vp = _mm256_set1_ps($p);)+)?
                let (xt, ot) = avx2_loop_1!(src, dst, $v => $vexpr);
                ot.iter_mut().zip(xt).for_each(|(o, &$s)| *o = $sexpr);
            }
            // SAFETY: `has_avx2()` checked above.
            Some(map1_with(x, lx, |s, o| unsafe { slice(s, o $(, $($p),+)?) }, |$s| $sexpr))
        }};
    }
    use UnaryOp::*;
    match op {
        Neg => go!(v => _mm256_xor_ps(v, _mm256_set1_ps(-0.0)), s => -s),
        Abs => go!(v => _mm256_andnot_ps(_mm256_set1_ps(-0.0), v), s => s.abs()),
        Sqrt | PowScalar(0.5) => go!(v => _mm256_sqrt_ps(v), s => s.sqrt()),
        Rsqrt => go!(v => _mm256_div_ps(_mm256_set1_ps(1.0), _mm256_sqrt_ps(v)), s => 1.0 / s.sqrt()),
        Recip => go!(v => _mm256_div_ps(_mm256_set1_ps(1.0), v), s => 1.0 / s),
        Square | PowScalar(2.0) => go!(v => _mm256_mul_ps(v, v), s => s * s),
        Relu => go!(v => _mm256_max_ps(v, _mm256_setzero_ps()), s => max_num(s, 0.0)),
        LeakyRelu(a) => go!(
            v => _mm256_blendv_ps(_mm256_mul_ps(av, v), v, _mm256_cmp_ps::<_CMP_GT_OQ>(v, _mm256_setzero_ps())),
            s => if s > 0.0 { s } else { a * s };
            params a => av
        ),
        Hardswish => go!(v => hardswish8(v), s => hardswish_scalar(s)),
        Clamp(lo, hi) if !lo.is_nan() && !hi.is_nan() => go!(
            v => _mm256_min_ps(_mm256_max_ps(v, vlo), vhi),
            s => min_num(max_num(s, lo), hi);
            params lo => vlo, hi => vhi
        ),
        Clamp(lo, hi) => go!(
            v => min8_exact(max8_exact(v, vlo), vhi),
            s => min_num(max_num(s, lo), hi);
            params lo => vlo, hi => vhi
        ),
        AddScalar(c) => go!(v => _mm256_add_ps(v, cv), s => s + c; params c => cv),
        MulScalar(c) => go!(v => _mm256_mul_ps(v, cv), s => s * c; params c => cv),
        RSubScalar(c) => go!(v => _mm256_sub_ps(cv, v), s => c - s; params c => cv),
        RDivScalar(c) => go!(v => _mm256_div_ps(cv, v), s => c / s; params c => cv),
        DivScalar(c) => go!(v => _mm256_div_ps(v, cv), s => s / c; params c => cv),
        MaxScalar(c) if !c.is_nan() => go!(v => _mm256_max_ps(v, cv), s => max_num(s, c); params c => cv),
        MaxScalar(c) => go!(v => max8_exact(v, cv), s => max_num(s, c); params c => cv),
        MinScalar(c) if !c.is_nan() => go!(v => _mm256_min_ps(v, cv), s => min_num(s, c); params c => cv),
        MinScalar(c) => go!(v => min8_exact(v, cv), s => min_num(s, c); params c => cv),
        Floor => go!(v => _mm256_floor_ps(v), s => s.floor()),
        Ceil => go!(v => _mm256_ceil_ps(v), s => s.ceil()),
        Round => go!(v => round_away8(v), s => s.round()),
        Sign => go!(v => sign8(v), s => sign(s)),
        _ => None,
    }
}

/// AVX2 unary backward dispatch. Returns `None` if AVX2 is unavailable or `op` is handled elsewhere.
pub(super) fn try_unary_backward_avx2(
    op: UnaryOp,
    x: &[f32],
    lx: &Layout,
    g: &[f32],
    lg: &Layout,
) -> Option<Vec<f32>> {
    if !has_avx2() {
        return None;
    }
    macro_rules! go2 {
        ($vx:ident, $vg:ident => $vexpr:expr; $sx:ident, $sg:ident => $sexpr:expr $(; params $($p:ident => $vp:ident),+)?) => {{
            let (vv, vs, sv) = avx2_bin_loops!($vx, $vg => $vexpr; $sx, $sg => $sexpr $(; params $($p => $vp),+)?);
            // SAFETY: `has_avx2()` checked above.
            Some(map2_with(
                x, lx, g, lg,
                |a, b, o| unsafe { vv(a, b, o $(, $($p),+)?) },
                |a, b, o| unsafe { vs(a, b, o $(, $($p),+)?) },
                |a, b, o| unsafe { sv(a, b, o $(, $($p),+)?) },
                |$sx, $sg| $sexpr,
            ))
        }};
    }
    use UnaryOp::*;
    match op {
        Neg | RSubScalar(_) => go2!(_vx, vg => _mm256_xor_ps(vg, _mm256_set1_ps(-0.0)); _sx, sg => -sg),
        Abs => go2!(vx, vg => _mm256_mul_ps(vg, sign8(vx)); sx, sg => sg * sign(sx)),
        AddScalar(_) => go2!(_vx, vg => vg; _sx, sg => sg),
        MulScalar(c) => go2!(_vx, vg => _mm256_mul_ps(vg, cv); _sx, sg => sg * c; params c => cv),
        DivScalar(c) => go2!(_vx, vg => _mm256_div_ps(vg, cv); _sx, sg => sg / c; params c => cv),
        RDivScalar(c) => go2!(
            vx, vg => _mm256_div_ps(_mm256_xor_ps(_mm256_mul_ps(vg, _mm256_div_ps(cv, vx)), _mm256_set1_ps(-0.0)), vx);
            sx, sg => -(sg * (c / sx)) / sx;
            params c => cv
        ),
        Sqrt => go2!(
            vx, vg => _mm256_div_ps(_mm256_mul_ps(vg, _mm256_set1_ps(0.5)), _mm256_sqrt_ps(vx));
            sx, sg => sg * 0.5 / sx.sqrt()
        ),
        Rsqrt => go2!(
            vx, vg => _mm256_div_ps(_mm256_div_ps(_mm256_mul_ps(_mm256_set1_ps(-0.5), vg), _mm256_sqrt_ps(vx)), vx);
            sx, sg => -0.5 * sg / sx.sqrt() / sx
        ),
        Recip => go2!(
            vx, vg => _mm256_div_ps(_mm256_xor_ps(_mm256_div_ps(vg, vx), _mm256_set1_ps(-0.0)), vx);
            sx, sg => -(sg / sx) / sx
        ),
        Square => go2!(
            vx, vg => _mm256_mul_ps(_mm256_mul_ps(_mm256_set1_ps(2.0), vx), vg);
            sx, sg => 2.0 * sx * sg
        ),
        Relu => go2!(
            vx, vg => _mm256_and_ps(vg, _mm256_cmp_ps::<_CMP_GT_OQ>(vx, _mm256_setzero_ps()));
            sx, sg => if sx > 0.0 { sg } else { 0.0 }
        ),
        LeakyRelu(a) => go2!(
            vx, vg => _mm256_blendv_ps(_mm256_mul_ps(av, vg), vg, _mm256_cmp_ps::<_CMP_GT_OQ>(vx, _mm256_setzero_ps()));
            sx, sg => if sx > 0.0 { sg } else { a * sg };
            params a => av
        ),
        Hardswish => go2!(vx, vg => hardswish_bwd8(vx, vg); sx, sg => hardswish_bwd_scalar(sx, sg)),
        Clamp(lo, hi) => go2!(
            vx, vg => _mm256_and_ps(vg, _mm256_and_ps(_mm256_cmp_ps::<_CMP_GE_OQ>(vx, vlo), _mm256_cmp_ps::<_CMP_LE_OQ>(vx, vhi)));
            sx, sg => if sx >= lo && sx <= hi { sg } else { 0.0 };
            params lo => vlo, hi => vhi
        ),
        MaxScalar(c) => go2!(
            vx, vg => _mm256_and_ps(vg, _mm256_cmp_ps::<_CMP_GE_OQ>(vx, cv));
            sx, sg => if sx >= c { sg } else { 0.0 };
            params c => cv
        ),
        MinScalar(c) => go2!(
            vx, vg => _mm256_and_ps(vg, _mm256_cmp_ps::<_CMP_LE_OQ>(vx, cv));
            sx, sg => if sx <= c { sg } else { 0.0 };
            params c => cv
        ),
        _ => None,
    }
}

/// AVX2 fused `v[i] = op(v[i] + bias)` for `None`, `Relu`, `LeakyRelu`, and `Hardswish`.
pub(super) fn try_bias_act_inplace_avx2(op: Option<UnaryOp>, bias: f32, v: &mut [f32]) -> bool {
    if !has_avx2() {
        return false;
    }
    macro_rules! go_bias {
        ($vx:ident => $vexpr:expr, $sx:ident => $sexpr:expr $(; params $($p:ident => $vp:ident),+)?) => {{
            #[target_feature(enable = "avx2")]
            unsafe fn go(v: &mut [f32], bias: f32 $(, $($p: f32),+)?) {
                let b = _mm256_set1_ps(bias);
                $($(let $vp = _mm256_set1_ps($p);)+)?
                let tail = avx2_loop_inplace!(v, raw => { let $vx = _mm256_add_ps(raw, b); $vexpr });
                tail.iter_mut().for_each(|slot| { let $sx = *slot + bias; *slot = $sexpr; });
            }
            // SAFETY: `has_avx2()` checked above.
            unsafe { go(v, bias $(, $($p),+)?) };
            true
        }};
    }
    match op {
        None => go_bias!(x => x, s => s),
        Some(UnaryOp::Relu) => go_bias!(x => _mm256_max_ps(x, _mm256_setzero_ps()), s => max_num(s, 0.0)),
        Some(UnaryOp::LeakyRelu(a)) => go_bias!(
            x => _mm256_blendv_ps(_mm256_mul_ps(av, x), x, _mm256_cmp_ps::<_CMP_GT_OQ>(x, _mm256_setzero_ps())),
            s => if s > 0.0 { s } else { a * s };
            params a => av
        ),
        Some(UnaryOp::Hardswish) => go_bias!(x => hardswish8(x), s => hardswish_scalar(s)),
        _ => false,
    }
}
