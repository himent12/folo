//! Fixed-point affine warp interior interpolation kernels for `warp.rs`.

use super::{ROUND, SHIFT, WONE, hinterp_px_scalar};
#[cfg(target_arch = "x86_64")]
use crate::simd::has_avx2;

#[cfg(target_arch = "x86_64")]
#[inline]
pub(crate) fn warp_interior_fits_avx2(
    v: &[u32],
    rel_fu0: i64,
    du: i64,
    count: usize,
    min_count: usize,
) -> bool {
    let cols = v.len() / 4;
    let hi_excl = (cols as i128 - 1) << 16;
    let last_rel = rel_fu0 as i128 + (count as i128 - 1) * du as i128;
    has_avx2()
        && count >= min_count
        && (2..=30000).contains(&cols)
        && du.abs() <= 32 << 16
        && (0..hi_excl).contains(&(rel_fu0 as i128))
        && (0..hi_excl).contains(&last_rel)
}

/// Horizontal fixed-point warp interpolation along an interior span, writing interleaved RGB `u8`.
#[inline]
pub(crate) fn warp_hinterp_interior_to_rgb(v: &[u32], rel_fu0: i64, du: i64, out_rgb: &mut [u8]) {
    let count = out_rgb.len() / 3;
    assert_eq!(out_rgb.len(), count * 3);
    #[cfg(target_arch = "x86_64")]
    if warp_interior_fits_avx2(v, rel_fu0, du, count, 6) {
        // SAFETY: CPU supports AVX2; endpoints prove every tap `k < cols - 1` fits in `v` and `rel_fu` fits `i32`.
        unsafe { avx2::hinterp_interior(v, rel_fu0 as i32, du as i32, out_rgb) };
        return;
    }
    warp_hinterp_interior_to_rgb_scalar(v, rel_fu0, du, out_rgb);
}

#[inline]
pub(crate) fn warp_hinterp_interior_to_rgb_scalar(v: &[u32], rel_fu0: i64, du: i64, out_rgb: &mut [u8]) {
    let mut rfu = rel_fu0;
    for px in out_rgb.as_chunks_mut::<3>().0.iter_mut() {
        *px = hinterp_px_scalar(v, (rfu >> 16) as usize * 4, ((rfu >> 5) & (WONE as i64 - 1)) as u32);
        rfu += du;
    }
}

/// Interior span of `warp_general` for a `sw x sh` image (`sstride == sw * 3`), writing interleaved RGB.
#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn warp_general_interior_to_rgb(
    sdata: &[u8],
    sw: usize,
    sh: usize,
    sstride: usize,
    fu0: i64,
    fv0: i64,
    du: i64,
    dv: i64,
    out_rgb: &mut [u8],
) {
    let count = out_rgb.len() / 3;
    assert_eq!(out_rgb.len(), count * 3);
    assert!(sstride == sw.checked_mul(3).expect("stride overflow"));
    assert!(sh.checked_mul(sstride).is_some_and(|need| sdata.len() >= need));
    #[cfg(target_arch = "x86_64")]
    if has_avx2() && count >= 6 && sw >= 2 && sh >= 3 {
        let fu_last = fu0 as i128 + (count as i128 - 1) * du as i128;
        let fv_last = fv0 as i128 + (count as i128 - 1) * dv as i128;
        let (u_hi, v_hi) = ((sw as i128 - 1) << 16, (sh as i128 - 2) << 16);
        if (0..u_hi).contains(&(fu0 as i128))
            && (0..u_hi).contains(&fu_last)
            && (0..v_hi).contains(&(fv0 as i128))
            && (0..v_hi).contains(&fv_last)
        {
            // SAFETY: CPU supports AVX2; endpoints prove every tap has `0 <= ix <= sw - 2`, `0 <= iy <= sh - 3`.
            unsafe { avx2::general_interior(sdata, sstride, fu0, fv0, du, dv, out_rgb) };
            return;
        }
    }
    general_interior_scalar(sdata, sstride, fu0, fv0, du, dv, out_rgb);
}

#[inline]
fn general_interior_scalar(
    sdata: &[u8],
    sstride: usize,
    mut fu: i64,
    mut fv: i64,
    du: i64,
    dv: i64,
    out_rgb: &mut [u8],
) {
    for px in out_rgb.as_chunks_mut::<3>().0.iter_mut() {
        let (ix, iy) = ((fu >> 16) as usize, (fv >> 16) as usize);
        let (wx, wy) = (((fu >> 5) & (WONE as i64 - 1)) as u32, ((fv >> 5) & (WONE as i64 - 1)) as u32);
        (fu, fv) = (fu + du, fv + dv);
        let o = iy * sstride + ix * 3;
        let (r0, r1, iwx, iwy) =
            (&sdata[o..o + 6], &sdata[o + sstride..o + sstride + 6], WONE - wx, WONE - wy);
        for ch in 0..3 {
            let t = r0[ch] as u32 * iwx + r0[ch + 3] as u32 * wx;
            let u = r1[ch] as u32 * iwx + r1[ch + 3] as u32 * wx;
            px[ch] = ((t * iwy + u * wy + ROUND) >> SHIFT) as u8;
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::*;
    use crate::simd::bilinear::interp_pair_avx2;
    use crate::simd::{mask_rgb0_to_rgb, pack_16_i32_to_u8_avx2};
    use std::arch::x86_64::*;

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn hinterp_interior(v: &[u32], rel_fu0: i32, du: i32, out_rgb: &mut [u8]) {
        let (count, vp, op, mut rfu, mut x) =
            (out_rgb.len() / 3, v.as_ptr(), out_rgb.as_mut_ptr(), rel_fu0, 0);
        let (vround, mask) = (_mm256_set1_epi32(ROUND as i32), unsafe { mask_rgb0_to_rgb() });
        while x + 6 <= count {
            let (r0, r1, r2, r3) = (rfu, rfu + du, rfu + 2 * du, rfu + 3 * du);
            rfu = r3 + du;
            // SAFETY: caller guarantees every `k < v.len() / 4 - 1`, and `x * 3 + 16 <= out_rgb.len()`.
            unsafe {
                let p01 = interp_pair_avx2(
                    vp,
                    (r0 >> 16) as usize,
                    (r0 >> 5) & 2047,
                    (r1 >> 16) as usize,
                    (r1 >> 5) & 2047,
                    vround,
                );
                let p23 = interp_pair_avx2(
                    vp,
                    (r2 >> 16) as usize,
                    (r2 >> 5) & 2047,
                    (r3 >> 16) as usize,
                    (r3 >> 5) & 2047,
                    vround,
                );
                _mm_storeu_si128(
                    op.add(x * 3) as *mut __m128i,
                    _mm_shuffle_epi8(pack_16_i32_to_u8_avx2(p01, p23), mask),
                );
            }
            x += 4;
        }
        warp_hinterp_interior_to_rgb_scalar(v, rfu as i64, du as i64, &mut out_rgb[x * 3..]);
    }

    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn sample_pair(
        sp: *const u8,
        sstride: usize,
        fu0: i64,
        fv0: i64,
        fu1: i64,
        fv1: i64,
        shuf: __m128i,
        vround: __m256i,
    ) -> __m256i {
        let (o0, o1) = (
            (fv0 >> 16) as usize * sstride + (fu0 >> 16) as usize * 3,
            (fv1 >> 16) as usize * sstride + (fu1 >> 16) as usize * 3,
        );
        let (wx0, wx1) = (((fu0 >> 5) & 2047) as u32, ((fu1 >> 5) & 2047) as u32);
        let (w0, w1) = (((WONE - wx0) | (wx0 << 16)) as i32, ((WONE - wx1) | (wx1 << 16)) as i32);
        let (wy0, wy1) = (((fv0 >> 5) & 2047) as i32, ((fv1 >> 5) & 2047) as i32);
        let (top01, bot01) = unsafe {
            (
                _mm_unpacklo_epi64(
                    _mm_loadl_epi64(sp.add(o0) as *const __m128i),
                    _mm_loadl_epi64(sp.add(o1) as *const __m128i),
                ),
                _mm_unpacklo_epi64(
                    _mm_loadl_epi64(sp.add(o0 + sstride) as *const __m128i),
                    _mm_loadl_epi64(sp.add(o1 + sstride) as *const __m128i),
                ),
            )
        };
        let w01 =
            _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(_mm_set1_epi32(w0)), _mm_set1_epi32(w1));
        let t01 = _mm256_madd_epi16(_mm256_cvtepu8_epi16(_mm_shuffle_epi8(top01, shuf)), w01);
        let u01 = _mm256_madd_epi16(_mm256_cvtepu8_epi16(_mm_shuffle_epi8(bot01, shuf)), w01);
        let wy01 =
            _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(_mm_set1_epi32(wy0)), _mm_set1_epi32(wy1));
        _mm256_srli_epi32::<22>(_mm256_add_epi32(
            _mm256_add_epi32(
                _mm256_slli_epi32::<11>(t01),
                _mm256_mullo_epi32(_mm256_sub_epi32(u01, t01), wy01),
            ),
            vround,
        ))
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn general_interior(
        sdata: &[u8],
        sstride: usize,
        mut fu: i64,
        mut fv: i64,
        du: i64,
        dv: i64,
        out_rgb: &mut [u8],
    ) {
        let (count, sp, op, mut x) = (out_rgb.len() / 3, sdata.as_ptr(), out_rgb.as_mut_ptr(), 0);
        let (vround, mask) = (_mm256_set1_epi32(ROUND as i32), unsafe { mask_rgb0_to_rgb() });
        let shuf = _mm_setr_epi8(0, 3, 1, 4, 2, 5, -1, -1, 8, 11, 9, 12, 10, 13, -1, -1);
        while x + 6 <= count {
            let ((fu1, fv1), (fu2, fv2), (fu3, fv3)) =
                ((fu + du, fv + dv), (fu + 2 * du, fv + 2 * dv), (fu + 3 * du, fv + 3 * dv));
            // SAFETY: caller guarantees every tap in `0..count` is interior + 8-byte readable; `x * 3 + 16 <= out_rgb.len()`.
            unsafe {
                let p01 = sample_pair(sp, sstride, fu, fv, fu1, fv1, shuf, vround);
                let p23 = sample_pair(sp, sstride, fu2, fv2, fu3, fv3, shuf, vround);
                _mm_storeu_si128(
                    op.add(x * 3) as *mut __m128i,
                    _mm_shuffle_epi8(pack_16_i32_to_u8_avx2(p01, p23), mask),
                );
            }
            (fu, fv, x) = (fu3 + du, fv3 + dv, x + 4);
        }
        general_interior_scalar(sdata, sstride, fu, fv, du, dv, &mut out_rgb[x * 3..]);
    }
}
