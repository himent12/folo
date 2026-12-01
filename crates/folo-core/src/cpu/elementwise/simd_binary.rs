//! AVX2 vectorised binary ops (arithmetic, exact IEEE-754 min/max, comparisons) and `where_cond` kernels.

#![cfg(target_arch = "x86_64")]

use std::arch::x86_64::*;

use super::simd::has_avx2;
use super::where_cond::where3_with;
use super::{map2_with, mask, max_num, min_num, where3};
use crate::Layout;
use crate::backend::BinaryOp;

/// Bitwise-exact `f32::max(a, b)` matching `if a > b || b.is_nan() { a } else { b }` (`maxNum`).
#[target_feature(enable = "avx2")]
#[inline]
pub(super) fn max8_exact(a: __m256, b: __m256) -> __m256 {
    _mm256_blendv_ps(_mm256_max_ps(a, b), a, _mm256_cmp_ps::<_CMP_UNORD_Q>(b, b))
}

/// Bitwise-exact `f32::min(a, b)` matching `if a < b || b.is_nan() { a } else { b }` (`minNum`).
#[target_feature(enable = "avx2")]
#[inline]
pub(super) fn min8_exact(a: __m256, b: __m256) -> __m256 {
    _mm256_blendv_ps(_mm256_min_ps(a, b), a, _mm256_cmp_ps::<_CMP_UNORD_Q>(b, b))
}

/// Generate `(vv, vs, sv)` 2x8-unrolled + 8-wide + exact scalar-tail AVX2 kernels for a two-operand op,
/// optionally accepting scalar parameters `$p: f32` broadcast into `$vp: __m256`.
/// Note: `$va/$vb` and `$sa/$sb` MUST be distinct identifiers so vector bindings do not shadow scalar tails.
macro_rules! avx2_bin_loops {
    ($va:ident, $vb:ident => $vexpr:expr; $sa:ident, $sb:ident => $sexpr:expr $(; params $($p:ident => $vp:ident),+)?) => {{
        #[target_feature(enable = "avx2")]
        unsafe fn vv(a: &[f32], b: &[f32], out: &mut [f32] $(, $($p: f32),+)?) {
            $($(let $vp = _mm256_set1_ps($p);)+)?
            let (at, bt, ot) = crate::cpu::elementwise::simd::avx2_loop_2!(a, b, out, $va, $vb => $vexpr);
            ot.iter_mut().zip(at).zip(bt).for_each(|((o, &$sa), &$sb)| *o = $sexpr);
        }
        #[target_feature(enable = "avx2")]
        unsafe fn vs(a: &[f32], $sb: f32, out: &mut [f32] $(, $($p: f32),+)?) {
            $($(let $vp = _mm256_set1_ps($p);)+)?
            let $vb = _mm256_set1_ps($sb);
            let (at, ot) = crate::cpu::elementwise::simd::avx2_loop_1!(a, out, $va => $vexpr);
            ot.iter_mut().zip(at).for_each(|(o, &$sa)| *o = $sexpr);
        }
        #[target_feature(enable = "avx2")]
        unsafe fn sv($sa: f32, b: &[f32], out: &mut [f32] $(, $($p: f32),+)?) {
            $($(let $vp = _mm256_set1_ps($p);)+)?
            let $va = _mm256_set1_ps($sa);
            let (bt, ot) = crate::cpu::elementwise::simd::avx2_loop_1!(b, out, $vb => $vexpr);
            ot.iter_mut().zip(bt).for_each(|(o, &$sb)| *o = $sexpr);
        }
        (vv, vs, sv)
    }};
}
pub(super) use avx2_bin_loops;

/// AVX2 binary op dispatch (`Add`, `Sub`, `Mul`, `Div`, `Maximum`, `Minimum`, `Eq`, `Ne`, `Gt`, `Ge`, `Lt`, `Le`).
pub(super) fn try_binary_avx2(
    op: BinaryOp,
    a: &[f32],
    la: &Layout,
    b: &[f32],
    lb: &Layout,
) -> Option<Vec<f32>> {
    if !has_avx2() {
        return None;
    }
    macro_rules! go2 {
        ($va:ident, $vb:ident => $vexpr:expr; $sa:ident, $sb:ident => $sexpr:expr) => {{
            let (vv, vs, sv) = avx2_bin_loops!($va, $vb => $vexpr; $sa, $sb => $sexpr);
            // SAFETY: `has_avx2()` checked above.
            Some(map2_with(
                a, la, b, lb,
                |x, y, o| unsafe { vv(x, y, o) },
                |x, y, o| unsafe { vs(x, y, o) },
                |x, y, o| unsafe { sv(x, y, o) },
                |$sa, $sb| $sexpr,
            ))
        }};
    }
    macro_rules! cmp {
        ($pred:ident, $op:tt) => {
            go2!(vx, vy => _mm256_and_ps(_mm256_cmp_ps::<$pred>(vx, vy), _mm256_set1_ps(1.0)); sx, sy => mask(sx $op sy))
        };
    }
    use BinaryOp::*;
    match op {
        Add => go2!(vx, vy => _mm256_add_ps(vx, vy); sx, sy => sx + sy),
        Sub => go2!(vx, vy => _mm256_sub_ps(vx, vy); sx, sy => sx - sy),
        Mul => go2!(vx, vy => _mm256_mul_ps(vx, vy); sx, sy => sx * sy),
        Div => go2!(vx, vy => _mm256_div_ps(vx, vy); sx, sy => sx / sy),
        Maximum => go2!(vx, vy => max8_exact(vx, vy); sx, sy => max_num(sx, sy)),
        Minimum => go2!(vx, vy => min8_exact(vx, vy); sx, sy => min_num(sx, sy)),
        Eq => cmp!(_CMP_EQ_OQ, ==),
        Ne => cmp!(_CMP_NEQ_UQ, !=),
        Gt => cmp!(_CMP_GT_OQ, >),
        Ge => cmp!(_CMP_GE_OQ, >=),
        Lt => cmp!(_CMP_LT_OQ, <),
        Le => cmp!(_CMP_LE_OQ, <=),
        Pow | Atan2 => None,
    }
}

// ---------------------------------------------------------------------------
// AVX2 `where3` (`cond != 0 ? a : b`) for F32 and U8 conditions
// ---------------------------------------------------------------------------

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn load_f32_mask8(p: *const f32) -> __m256 {
    // SAFETY: caller guarantees `p` is valid for 8 `f32` reads; `_CMP_NEQ_UQ` matches `c != 0.0` (incl. -0.0, NaN).
    unsafe { _mm256_cmp_ps::<_CMP_NEQ_UQ>(_mm256_loadu_ps(p), _mm256_setzero_ps()) }
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn load_u8_mask8(p: *const u8) -> __m256 {
    // SAFETY: caller guarantees `p` is valid for 8 `u8` reads; `_mm_loadl_epi64` reads 8 bytes.
    let bytes = unsafe { _mm_loadl_epi64(p as *const __m128i) };
    _mm256_castsi256_ps(_mm256_cmpgt_epi32(_mm256_cvtepu8_epi32(bytes), _mm256_setzero_si256()))
}

/// Run a 16+8-wide AVX2 blend over `c` (and optional slice `s`) into `out`, returning remaining tails.
macro_rules! avx2_where_loop {
    ($c:ident, $out:ident, $mask8:ident, |$m:ident| $expr:expr) => {{
        let ((cp, cr), (op, or)) = ($c.as_chunks::<16>(), $out.as_chunks_mut::<16>());
        for (cc, oc) in cp.iter().zip(op) {
            // SAFETY: 16-element chunks.
            unsafe {
                let (cp, dp) = (cc.as_ptr(), oc.as_mut_ptr());
                let $m = $mask8(cp);
                let r0 = $expr;
                let $m = $mask8(cp.add(8));
                let r1 = $expr;
                _mm256_storeu_ps(dp, r0);
                _mm256_storeu_ps(dp.add(8), r1);
            }
        }
        let ((c8, ct), (o8, ot)) = (cr.as_chunks::<8>(), or.as_chunks_mut::<8>());
        for (cc, oc) in c8.iter().zip(o8) {
            // SAFETY: 8-element chunks.
            unsafe {
                let $m = $mask8(cc.as_ptr());
                _mm256_storeu_ps(oc.as_mut_ptr(), $expr);
            }
        }
        (ct, ot)
    }};
    ($c:ident, $s:ident, $out:ident, $mask8:ident, |$m:ident, $vs:ident| $expr:expr) => {{
        let ((cp, cr), (sp, sr), (op, or)) =
            ($c.as_chunks::<16>(), $s.as_chunks::<16>(), $out.as_chunks_mut::<16>());
        for ((cc, sc), oc) in cp.iter().zip(sp).zip(op) {
            // SAFETY: 16-element chunks.
            unsafe {
                let (cp, sp, dp) = (cc.as_ptr(), sc.as_ptr(), oc.as_mut_ptr());
                let ($m, $vs) = ($mask8(cp), _mm256_loadu_ps(sp));
                let r0 = $expr;
                let ($m, $vs) = ($mask8(cp.add(8)), _mm256_loadu_ps(sp.add(8)));
                let r1 = $expr;
                _mm256_storeu_ps(dp, r0);
                _mm256_storeu_ps(dp.add(8), r1);
            }
        }
        let ((c8, ct), (s8, st), (o8, ot)) =
            (cr.as_chunks::<8>(), sr.as_chunks::<8>(), or.as_chunks_mut::<8>());
        for ((cc, sc), oc) in c8.iter().zip(s8).zip(o8) {
            // SAFETY: 8-element chunks.
            unsafe {
                let ($m, $vs) = ($mask8(cc.as_ptr()), _mm256_loadu_ps(sc.as_ptr()));
                _mm256_storeu_ps(oc.as_mut_ptr(), $expr);
            }
        }
        (ct, st, ot)
    }};
}

macro_rules! define_where_avx2 {
    ($fn_name:ident, $c_ty:ty, $mask8:ident, $truthy:expr) => {
        pub(super) fn $fn_name(
            c: &[$c_ty],
            lc: &Layout,
            a: &[f32],
            la: &Layout,
            b: &[f32],
            lb: &Layout,
        ) -> Vec<f32> {
            if !has_avx2() {
                return where3(c, lc, a, la, b, lb, $truthy);
            }
            #[target_feature(enable = "avx2")]
            unsafe fn k111(c: &[$c_ty], a: &[f32], b: &[f32], out: &mut [f32]) {
                let ((cp, cr), (ap, ar), (bp, br), (op, or)) = (
                    c.as_chunks::<16>(),
                    a.as_chunks::<16>(),
                    b.as_chunks::<16>(),
                    out.as_chunks_mut::<16>(),
                );
                for (((cc, ac), bc), oc) in cp.iter().zip(ap).zip(bp).zip(op) {
                    // SAFETY: 16-element chunks.
                    unsafe {
                        let (cp, ap, bp, dp) = (cc.as_ptr(), ac.as_ptr(), bc.as_ptr(), oc.as_mut_ptr());
                        _mm256_storeu_ps(
                            dp,
                            _mm256_blendv_ps(_mm256_loadu_ps(bp), _mm256_loadu_ps(ap), $mask8(cp)),
                        );
                        _mm256_storeu_ps(
                            dp.add(8),
                            _mm256_blendv_ps(
                                _mm256_loadu_ps(bp.add(8)),
                                _mm256_loadu_ps(ap.add(8)),
                                $mask8(cp.add(8)),
                            ),
                        );
                    }
                }
                let ((c8, ct), (a8, at), (b8, bt), (o8, ot)) =
                    (cr.as_chunks::<8>(), ar.as_chunks::<8>(), br.as_chunks::<8>(), or.as_chunks_mut::<8>());
                for (((cc, ac), bc), oc) in c8.iter().zip(a8).zip(b8).zip(o8) {
                    // SAFETY: 8-element chunks.
                    unsafe {
                        _mm256_storeu_ps(
                            oc.as_mut_ptr(),
                            _mm256_blendv_ps(
                                _mm256_loadu_ps(bc.as_ptr()),
                                _mm256_loadu_ps(ac.as_ptr()),
                                $mask8(cc.as_ptr()),
                            ),
                        );
                    }
                }
                ot.iter_mut()
                    .zip(ct)
                    .zip(at)
                    .zip(bt)
                    .for_each(|(((o, &cv), &av), &bv)| *o = if ($truthy)(cv) { av } else { bv });
            }
            #[target_feature(enable = "avx2")]
            unsafe fn k110(c: &[$c_ty], a: &[f32], b: f32, out: &mut [f32]) {
                let bv = _mm256_set1_ps(b);
                let (ct, at, ot) = avx2_where_loop!(c, a, out, $mask8, |m, av| _mm256_blendv_ps(bv, av, m));
                ot.iter_mut()
                    .zip(ct)
                    .zip(at)
                    .for_each(|((o, &cv), &av)| *o = if ($truthy)(cv) { av } else { b });
            }
            #[target_feature(enable = "avx2")]
            unsafe fn k101(c: &[$c_ty], a: f32, b: &[f32], out: &mut [f32]) {
                let av = _mm256_set1_ps(a);
                let (ct, bt, ot) = avx2_where_loop!(c, b, out, $mask8, |m, bv| _mm256_blendv_ps(bv, av, m));
                ot.iter_mut()
                    .zip(ct)
                    .zip(bt)
                    .for_each(|((o, &cv), &bv)| *o = if ($truthy)(cv) { a } else { bv });
            }
            #[target_feature(enable = "avx2")]
            unsafe fn k100(c: &[$c_ty], a: f32, b: f32, out: &mut [f32]) {
                let (av, bv) = (_mm256_set1_ps(a), _mm256_set1_ps(b));
                let (ct, ot) = avx2_where_loop!(c, out, $mask8, |m| _mm256_blendv_ps(bv, av, m));
                ot.iter_mut().zip(ct).for_each(|(o, &cv)| *o = if ($truthy)(cv) { a } else { b });
            }
            // SAFETY: `has_avx2()` checked above; every slice has matching length.
            where3_with(
                c,
                lc,
                a,
                la,
                b,
                lb,
                |c, a, b, o| unsafe { k111(c, a, b, o) },
                |c, a, b, o| unsafe { k110(c, a, b, o) },
                |c, a, b, o| unsafe { k101(c, a, b, o) },
                |c, a, b, o| unsafe { k100(c, a, b, o) },
                $truthy,
            )
        }
    };
}

define_where_avx2!(where3_f32_avx2, f32, load_f32_mask8, |v: f32| v != 0.0);
define_where_avx2!(where3_u8_avx2, u8, load_u8_mask8, |v: u8| v != 0);
