//! AVX2+FMA depthwise convolution kernels and shared AVX2 row/stride-2 accumulation helpers.

use super::{DwPlan, depthwise_plane, dw_iy, dw_simd_plan_body};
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
            let n = dst.len();
            assert_eq!(n, src.len());
            let (dp, sp) = (dst.as_mut_ptr(), src.as_ptr());
            // SAFETY: `off + 8 <= n`, lengths asserted above, AVX2 enabled.
            let done = unsafe {
                crate::cpu::simd_step_2x!(n, 8, |off| {
                    let $sv = _mm256_loadu_ps(sp.add(off));
                    _mm256_storeu_ps(dp.add(off), _mm256_add_ps(_mm256_loadu_ps(dp.add(off)), $fv));
                })
            };
            dst[done..].iter_mut().zip(&src[done..]).for_each(|(d, &$ss)| *d += $fs);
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

/// Add `Σ g · x` over eight-column steps `cols` to `acc[row][kx]`, for `x` at `rows[row] + col + kx`. Lanes of the last
/// step outside `cols` are skipped.
///
/// # Safety
/// The CPU supports AVX2 and FMA, `gp` holds `cols.end` floats and every row `cols.end + 2`.
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn add_taps_avx2<const ROWS: usize>(
    gp: *const f32,
    rows: [*const f32; ROWS],
    cols: std::ops::Range<usize>,
    acc: &mut [[std::arch::x86_64::__m256; 3]; ROWS],
) {
    use std::arch::x86_64::*;
    let mut sums = *acc;
    let mut col = cols.start;
    // SAFETY: `col + 8 <= cols.end` for the full steps; the masked loads touch columns below `cols.end` only.
    unsafe {
        while col + 8 <= cols.end {
            let gv = _mm256_loadu_ps(gp.add(col));
            for (sums, row) in sums.iter_mut().zip(rows) {
                for (kx, s) in sums.iter_mut().enumerate() {
                    *s = _mm256_fmadd_ps(gv, _mm256_loadu_ps(row.add(col + kx)), *s);
                }
            }
            col += 8;
        }
        if col < cols.end {
            let lanes = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
            let mask = _mm256_cmpgt_epi32(_mm256_set1_epi32((cols.end - col) as i32), lanes);
            let gv = _mm256_maskload_ps(gp.add(col), mask);
            for (sums, row) in sums.iter_mut().zip(rows) {
                for (kx, s) in sums.iter_mut().enumerate() {
                    *s = _mm256_fmadd_ps(gv, _mm256_maskload_ps(row.add(col + kx), mask), *s);
                }
            }
        }
    }
    *acc = sums;
}

/// Steps [`wgrad_k3_avx2`] adds to one lane before it folds them into the plane's sums. One running sum over a large
/// plane loses the low bits of every later term: 5e-4 of a constant 640×640 plane.
const FOLD_STEPS: usize = 256;

/// One plane's weight gradient for a 3×3 kernel with horizontal stride and dilation 1: `Σ gp[oy, ox] · xp[iy, ix]` for
/// each of the nine taps, all of them summed in registers in one pass over the plane. Taps outside the input are
/// skipped rather than multiplied by zero, so an infinite gradient at the border stays out of them.
#[target_feature(enable = "avx2,fma")]
pub(super) fn wgrad_k3_avx2(xp: &[f32], gp: &[f32], g: &ConvGeom) -> [f32; 9] {
    use std::arch::x86_64::*;
    let ([sh, _], [ph, pw], [dh, _]) = (g.p.stride, g.p.padding, g.p.dilation);
    // Columns whose three taps are all inside the input.
    let lo = pw.min(g.ow);
    let hi = (g.w + pw).saturating_sub(2).clamp(lo, g.ow);
    let zero = [[_mm256_setzero_ps(); 3]; 3];
    let (mut acc, mut total, mut steps) = (zero, zero, 0);
    let mut border = [[0f32; 3]; 3];
    for oy in 0..g.oh {
        let grow = &gp[oy * g.ow..(oy + 1) * g.ow];
        let rows = [0, 1, 2].map(|ky| dw_iy(oy, sh, ky, dh, ph, g.h).map(|iy| &xp[iy * g.w..(iy + 1) * g.w]));
        for (row, border) in rows.iter().zip(&mut border) {
            let Some(row) = row else { continue };
            for ox in (0..lo).chain(hi..g.ow) {
                for (kx, b) in border.iter_mut().enumerate() {
                    if let Some(&x) = (ox + kx).checked_sub(pw).and_then(|ix| row.get(ix)) {
                        *b += grow[ox] * x;
                    }
                }
            }
        }
        if lo == hi {
            continue;
        }
        // Column `ox` reads `row[ox - pw..ox - pw + 3]`, and `hi - pw + 2 <= w`.
        let (gin, cols) = (&grow[lo..hi], 0..hi - lo);
        steps += cols.len().div_ceil(8);
        if steps > FOLD_STEPS {
            for (t, a) in total.as_flattened_mut().iter_mut().zip(acc.as_flattened()) {
                *t = _mm256_add_ps(*t, *a);
            }
            (acc, steps) = (zero, cols.len().div_ceil(8));
        }
        if let [Some(a), Some(b), Some(c)] = rows {
            let rows = [a, b, c].map(|r| r[lo - pw..hi - pw + 2].as_ptr());
            // SAFETY: AVX2+FMA enabled; `gin` holds `hi - lo` floats and each row two more.
            unsafe { add_taps_avx2(gin.as_ptr(), rows, cols, &mut acc) };
        } else {
            for (row, acc) in rows.iter().zip(&mut acc) {
                let Some(row) = row else { continue };
                let row = row[lo - pw..hi - pw + 2].as_ptr();
                // SAFETY: as above.
                unsafe { add_taps_avx2(gin.as_ptr(), [row], cols.clone(), std::array::from_mut(acc)) };
            }
        }
    }
    std::array::from_fn(|t| {
        let mut lanes = [0f32; 8];
        let sum = _mm256_add_ps(total[t / 3][t % 3], acc[t / 3][t % 3]);
        // SAFETY: `lanes` holds 8 floats.
        unsafe { _mm256_storeu_ps(lanes.as_mut_ptr(), sum) };
        lanes.iter().fold(border[t / 3][t % 3], |s, v| s + v)
    })
}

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
