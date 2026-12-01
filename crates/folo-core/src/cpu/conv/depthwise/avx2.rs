//! AVX2+FMA depthwise convolution kernels and shared AVX2 row/stride-2 accumulation helpers.

use super::{DwPlan, depthwise_plane, dw_simd_plan_body};
use crate::backend::UnaryOp;
use crate::cpu::conv::ConvGeom;
use crate::cpu::gemm::{BiasAct, apply_bias_act_avx2};

/// Dispatch the chosen AVX2 depthwise plan.
///
/// # Safety
/// The CPU supports AVX2 and FMA.
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn run_avx2_plan(
    plan: DwPlan,
    xp: &[f32],
    wk: &[f32],
    op: &mut [f32],
    g: &ConvGeom,
    accumulate: bool,
    epi: Option<BiasAct<'_>>,
    pad: &mut Vec<f32>,
) {
    use std::arch::x86_64::*;
    dw_simd_plan_body!(
        lanes: 8, vec_ty: __m256,
        plan: plan, xp: xp, wk: wk, op: op, g: g,
        accumulate: accumulate, epi: epi, pad: pad,
        splat: |v: f32| _mm256_set1_ps(v),
        load: |p: *const f32| _mm256_loadu_ps(p),
        store: |p: *mut f32, v: __m256| _mm256_storeu_ps(p, v),
        fmadd: |w, x, a| _mm256_fmadd_ps(w, x, a),
        init_acc: |orow: &[f32], x0: usize, nv: usize, acc_flag: bool| init_acc_avx2(orow, x0, nv, acc_flag),
        apply_epi: |a: __m256, act: Option<UnaryOp>, bv: __m256| apply_bias_act_avx2(a, act, bv)
    );
}

#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn depthwise_plane_avx2(xp: &[f32], wk: &[f32], op: &mut [f32], g: &ConvGeom) {
    depthwise_plane(xp, wk, op, g)
}

#[target_feature(enable = "avx2")]
unsafe fn dot_avx2_strided<const S: usize>(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n = a.len();
    if S == 1 {
        assert_eq!(n, b.len());
    } else {
        assert!(n == 0 || (n - 1) * S < b.len(), "dot_stride2_avx2: x slice too short");
    }
    let vec_n = n.min(b.len() / S) / 8 * 8;
    let mut acc = [0f32; 8];
    // SAFETY: `k + 8 <= vec_n <= n` and `S * (k + 8) <= b.len()`.
    unsafe {
        let mut s0 = _mm256_setzero_ps();
        for k in (0..vec_n).step_by(8) {
            let av = _mm256_loadu_ps(a.as_ptr().add(k));
            let bv = if S == 1 {
                _mm256_loadu_ps(b.as_ptr().add(k))
            } else {
                crate::cpu::conv::shifted::deint8_even_odd(b.as_ptr().add(2 * k)).0
            };
            s0 = _mm256_add_ps(s0, _mm256_mul_ps(av, bv));
        }
        _mm256_storeu_ps(acc.as_mut_ptr(), s0);
    }
    let mut s: f32 = (vec_n..n).map(|k| a[k] * b[k * S]).sum();
    acc.into_iter().for_each(|v| s += v);
    s
}

#[target_feature(enable = "avx2")]
pub(super) unsafe fn dot_avx2(a: &[f32], b: &[f32]) -> f32 {
    // SAFETY: AVX2 enabled.
    unsafe { dot_avx2_strided::<1>(a, b) }
}

#[target_feature(enable = "avx2")]
pub(super) unsafe fn dot_stride2_avx2(g: &[f32], x: &[f32]) -> f32 {
    // SAFETY: AVX2 enabled.
    unsafe { dot_avx2_strided::<2>(g, x) }
}

/// Shared 16+8+tail AVX2 row update (`dst[i] += f(src[i])`) and stride-2 scatter update (`dst[2*k] += f(src[k])`).
macro_rules! def_avx2_row_ops {
    ($row_fn:ident, $s2_fn:ident; extra: ($($arg:ident: $aty:ty),*); scale_v: |$sv:ident| $fv:expr; scale_s: |$ss:ident| $fs:expr) => {
        /// # Safety
        /// The CPU supports AVX2.
        #[target_feature(enable = "avx2")]
        pub(in super::super) unsafe fn $row_fn(dst: &mut [f32], src: &[f32], $($arg: $aty),*) {
            use std::arch::x86_64::*;
            assert_eq!(dst.len(), src.len());
            let ((d16, d_rem), (s16, s_rem)) = (dst.as_chunks_mut::<16>(), src.as_chunks::<16>());
            for (dc, sc) in d16.iter_mut().zip(s16) {
                // SAFETY: `[f32; 16]` chunks and AVX2 enabled.
                unsafe {
                    let (dp, sp) = (dc.as_mut_ptr(), sc.as_ptr());
                    let $sv = _mm256_loadu_ps(sp);
                    _mm256_storeu_ps(dp, _mm256_add_ps(_mm256_loadu_ps(dp), $fv));
                    let $sv = _mm256_loadu_ps(sp.add(8));
                    _mm256_storeu_ps(dp.add(8), _mm256_add_ps(_mm256_loadu_ps(dp.add(8)), $fv));
                }
            }
            let ((d8, d_tail), (s8, s_tail)) = (d_rem.as_chunks_mut::<8>(), s_rem.as_chunks::<8>());
            for (dc, sc) in d8.iter_mut().zip(s8) {
                // SAFETY: `[f32; 8]` chunks and AVX2 enabled.
                unsafe {
                    let (dp, sp) = (dc.as_mut_ptr(), sc.as_ptr());
                    let $sv = _mm256_loadu_ps(sp);
                    _mm256_storeu_ps(dp, _mm256_add_ps(_mm256_loadu_ps(dp), $fv));
                }
            }
            d_tail.iter_mut().zip(s_tail).for_each(|(d, &$ss)| *d += $fs);
        }

        /// # Safety
        /// The CPU supports AVX2.
        #[target_feature(enable = "avx2")]
        pub(in super::super) unsafe fn $s2_fn(dst: &mut [f32], src: &[f32], $($arg: $aty),*) {
            use std::arch::x86_64::*;
            let n = src.len();
            assert!(n == 0 || (n - 1) * 2 < dst.len(), "stride2_avx2: dst slice too short");
            let vec_n = n.min(dst.len() / 2) / 8 * 8;
            let zero = _mm256_setzero_ps();
            // SAFETY: `k + 8 <= vec_n <= n` and `2 * (k + 8) <= dst.len()`.
            unsafe {
                for k in (0..vec_n).step_by(8) {
                    let $sv = _mm256_loadu_ps(src.as_ptr().add(k));
                    let p = $fv;
                    let (u_lo, u_hi) = (_mm256_unpacklo_ps(p, zero), _mm256_unpackhi_ps(p, zero));
                    let (add_lo, add_hi) = (_mm256_permute2f128_ps::<0x20>(u_lo, u_hi), _mm256_permute2f128_ps::<0x31>(u_lo, u_hi));
                    let dptr = dst.as_mut_ptr().add(2 * k);
                    let (d0, d1) = (_mm256_loadu_ps(dptr), _mm256_loadu_ps(dptr.add(8)));
                    _mm256_storeu_ps(dptr, _mm256_blend_ps::<0xAA>(_mm256_add_ps(d0, add_lo), d0));
                    _mm256_storeu_ps(dptr.add(8), _mm256_blend_ps::<0xAA>(_mm256_add_ps(d1, add_hi), d1));
                }
            }
            for (k, &$ss) in src.iter().enumerate().skip(vec_n) {
                dst[2 * k] += $fs;
            }
        }
    };
}

def_avx2_row_ops!(mul_add_row_avx2, mul_add_stride2_avx2; extra: (wv: f32); scale_v: |s| _mm256_mul_ps(_mm256_set1_ps(wv), s); scale_s: |s| wv * s);
def_avx2_row_ops!(add_row_avx2, add_stride2_avx2; extra: (); scale_v: |s| s; scale_s: |s| s);

#[target_feature(enable = "avx2")]
#[inline]
fn init_acc_avx2(orow: &[f32], x0: usize, nv: usize, accumulate: bool) -> [std::arch::x86_64::__m256; 4] {
    use std::arch::x86_64::*;
    let mut acc = [_mm256_setzero_ps(); 4];
    if accumulate {
        let ow = orow.len();
        for (v, a) in acc.iter_mut().enumerate().take(nv) {
            let c = x0 + 8 * v;
            if c + 8 <= ow {
                // SAFETY: `c + 8 <= ow == orow.len()`.
                *a = unsafe { _mm256_loadu_ps(orow.as_ptr().add(c)) };
            } else {
                let mut tmp = [0f32; 8];
                let len = ow.saturating_sub(c).min(8);
                tmp[..len].copy_from_slice(&orow[c..c + len]);
                // SAFETY: `tmp` holds 8 floats.
                *a = unsafe { _mm256_loadu_ps(tmp.as_ptr()) };
            }
        }
    }
    acc
}
