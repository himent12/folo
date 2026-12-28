//! AVX2 vectorised binary ops (arithmetic, exact IEEE-754 min/max, comparisons) and `where_cond` kernels.

#![cfg(target_arch = "x86_64")]

use std::arch::x86_64::*;

use super::simd::{has_avx2, x86_loop};
use super::where_cond::where3_with;
use super::where3;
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
    macro_rules! cmp1 {
        ($vx:expr, $vy:expr, $pred:ident) => {
            _mm256_and_ps(_mm256_cmp_ps::<$pred>($vx, $vy), _mm256_set1_ps(1.0))
        };
    }
    x86_loop!(
        @try_binary avx2, "avx2", _mm256_set1_ps, _mm256_add_ps, _mm256_sub_ps, _mm256_mul_ps,
        _mm256_div_ps, max8_exact, min8_exact, cmp1; op, a, la, b, lb
    )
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
                assert!(c.len() == out.len() && a.len() == out.len() && b.len() == out.len());
                let (cp, ap, bp) = (c.as_ptr(), a.as_ptr(), b.as_ptr());
                let i = x86_loop!(avx2, step; out.len(), out.as_mut_ptr(), |off| _mm256_blendv_ps(
                    _mm256_loadu_ps(bp.add(off)),
                    _mm256_loadu_ps(ap.add(off)),
                    $mask8(cp.add(off)),
                ));
                out[i..]
                    .iter_mut()
                    .zip(&c[i..])
                    .zip(&a[i..])
                    .zip(&b[i..])
                    .for_each(|(((o, &cv), &av), &bv)| *o = if ($truthy)(cv) { av } else { bv });
            }
            #[target_feature(enable = "avx2")]
            unsafe fn k110(c: &[$c_ty], a: &[f32], b: f32, out: &mut [f32]) {
                assert!(c.len() == out.len() && a.len() == out.len());
                let (cp, ap, bv) = (c.as_ptr(), a.as_ptr(), _mm256_set1_ps(b));
                let i = x86_loop!(avx2, step; out.len(), out.as_mut_ptr(), |off| _mm256_blendv_ps(
                    bv,
                    _mm256_loadu_ps(ap.add(off)),
                    $mask8(cp.add(off)),
                ));
                out[i..]
                    .iter_mut()
                    .zip(&c[i..])
                    .zip(&a[i..])
                    .for_each(|((o, &cv), &av)| *o = if ($truthy)(cv) { av } else { b });
            }
            #[target_feature(enable = "avx2")]
            unsafe fn k101(c: &[$c_ty], a: f32, b: &[f32], out: &mut [f32]) {
                assert!(c.len() == out.len() && b.len() == out.len());
                let (cp, bp, av) = (c.as_ptr(), b.as_ptr(), _mm256_set1_ps(a));
                let i = x86_loop!(avx2, step; out.len(), out.as_mut_ptr(), |off| _mm256_blendv_ps(
                    _mm256_loadu_ps(bp.add(off)),
                    av,
                    $mask8(cp.add(off)),
                ));
                out[i..]
                    .iter_mut()
                    .zip(&c[i..])
                    .zip(&b[i..])
                    .for_each(|((o, &cv), &bv)| *o = if ($truthy)(cv) { a } else { bv });
            }
            #[target_feature(enable = "avx2")]
            unsafe fn k100(c: &[$c_ty], a: f32, b: f32, out: &mut [f32]) {
                assert_eq!(c.len(), out.len());
                let (cp, av, bv) = (c.as_ptr(), _mm256_set1_ps(a), _mm256_set1_ps(b));
                let i = x86_loop!(avx2, step; out.len(), out.as_mut_ptr(), |off| _mm256_blendv_ps(
                    bv,
                    av,
                    $mask8(cp.add(off)),
                ));
                out[i..].iter_mut().zip(&c[i..]).for_each(|(o, &cv)| *o = if ($truthy)(cv) { a } else { b });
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
