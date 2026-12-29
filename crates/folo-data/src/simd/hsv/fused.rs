//! L1-fused `RGB / warp → optional HSV → optional flip_lr → planar (u8 / f32)` AVX2/FMA and scalar kernels.

use super::HsvTables;
use crate::simd::bilinear::{WONE, hinterp_px_scalar};
use crate::simd::planar::{rgb_to_planar_f32_div255, rgb_to_planar_u8};
use crate::simd::{DIV255_LUT, PlanarRow};
#[cfg(target_arch = "x86_64")]
use crate::simd::{has_avx2, has_avx2_fma};

/// Single-pass L1-fused `RGB row → optional HSV → optional flip_lr → planar (u8 or f32/255)`.
#[inline]
pub(crate) fn rgb_row_to_planar_fused(
    src: &[u8],
    hsv: Option<&HsvTables>,
    flip_lr: bool,
    dst: &mut PlanarRow<'_>,
) {
    let w = src.len() / 3;
    assert_eq!(src.len(), w * 3);
    dst.assert_len(w);
    let Some(t) = hsv else {
        match dst {
            PlanarRow::U8 { r, g, b } => rgb_to_planar_u8(src, r, g, b, flip_lr),
            PlanarRow::F32Div255 { r, g, b } => rgb_to_planar_f32_div255(src, r, g, b, flip_lr),
        }
        return;
    };
    #[cfg(target_arch = "x86_64")]
    if w >= 16 {
        if has_avx2_fma() {
            // SAFETY: CPU supports AVX2+FMA and row lengths are asserted to match `w`.
            unsafe { avx2::rgb_row_hsv_to_planar_fma(src, t, flip_lr, dst) };
            return;
        }
        if has_avx2() {
            // SAFETY: CPU supports AVX2 and row lengths are asserted to match `w`.
            unsafe { avx2::rgb_row_hsv_to_planar(src, t, flip_lr, dst) };
            return;
        }
    }
    rgb_row_hsv_to_planar_scalar(src, t, flip_lr, dst);
}

#[inline]
pub(crate) fn rgb_row_hsv_to_planar_scalar(
    src: &[u8],
    t: &HsvTables,
    flip_lr: bool,
    dst: &mut PlanarRow<'_>,
) {
    let pixels = src.as_chunks::<3>().0;
    let w = pixels.len();
    match dst {
        PlanarRow::U8 { r, g, b } => {
            for (x, px) in pixels.iter().enumerate() {
                let (o, d) = (t.apply_pixel(*px), if flip_lr { w - 1 - x } else { x });
                (r[d], g[d], b[d]) = (o[0], o[1], o[2]);
            }
        }
        PlanarRow::F32Div255 { r, g, b } => {
            for (x, px) in pixels.iter().enumerate() {
                let (o, d) = (t.apply_pixel(*px), if flip_lr { w - 1 - x } else { x });
                (r[d], g[d], b[d]) =
                    (DIV255_LUT[o[0] as usize], DIV255_LUT[o[1] as usize], DIV255_LUT[o[2] as usize]);
            }
        }
    }
}

/// Single-pass L1-fused `warp_rows interior → optional HSV → optional flip_lr → planar`.
#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn warp_interior_to_planar_fused(
    v: &[u32],
    rel_fu0: i64,
    du: i64,
    width: usize,
    x_start: usize,
    x_end: usize,
    hsv: Option<&HsvTables>,
    flip_lr: bool,
    dst: &mut PlanarRow<'_>,
) {
    assert!(x_start <= x_end && x_end <= width);
    dst.assert_len(width);
    let count = x_end - x_start;
    if count == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if crate::simd::bilinear::warp_interior_fits_avx2(v, rel_fu0, du, count, 8) {
        if has_avx2_fma() {
            // SAFETY: CPU supports AVX2+FMA; `dst` lengths match `width`, endpoints prove tap bounds.
            unsafe {
                avx2::warp_interior_to_planar_fma(
                    v,
                    rel_fu0 as i32,
                    du as i32,
                    width,
                    x_start,
                    x_end,
                    hsv,
                    flip_lr,
                    dst,
                )
            };
        } else {
            // SAFETY: CPU supports AVX2; `dst` lengths match `width`, endpoints prove tap bounds.
            unsafe {
                avx2::warp_interior_to_planar(
                    v,
                    rel_fu0 as i32,
                    du as i32,
                    width,
                    x_start,
                    x_end,
                    hsv,
                    flip_lr,
                    dst,
                )
            };
        }
        return;
    }
    warp_interior_to_planar_fused_scalar(v, rel_fu0, du, width, x_start, x_end, hsv, flip_lr, dst);
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn warp_interior_to_planar_fused_scalar(
    v: &[u32],
    rel_fu0: i64,
    du: i64,
    width: usize,
    x_start: usize,
    x_end: usize,
    hsv: Option<&HsvTables>,
    flip_lr: bool,
    dst: &mut PlanarRow<'_>,
) {
    let mut rfu = rel_fu0;
    for x in x_start..x_end {
        let mut px = hinterp_px_scalar(v, (rfu >> 16) as usize * 4, ((rfu >> 5) & (WONE as i64 - 1)) as u32);
        rfu += du;
        if let Some(t) = hsv {
            px = t.apply_pixel(px);
        }
        let d = if flip_lr { width - 1 - x } else { x };
        match dst {
            PlanarRow::U8 { r, g, b } => (r[d], g[d], b[d]) = (px[0], px[1], px[2]),
            PlanarRow::F32Div255 { r, g, b } => {
                (r[d], g[d], b[d]) =
                    (DIV255_LUT[px[0] as usize], DIV255_LUT[px[1] as usize], DIV255_LUT[px[2] as usize]);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::*;
    use crate::simd::bilinear::{ROUND, interp_pair_avx2, pack_8_i32_to_u64_avx2, transpose_8_rgb0_i32_avx2};
    use crate::simd::hsv::{hsv_8_i32_avx2, hsv_8_i32_avx2_fma};
    use crate::simd::planar::deinterleave_rgb16_avx2;
    use crate::simd::{
        INV255_HI, INV255_LO, div255_8_avx2_fma, mask_rev8, mask_rev16, pack_16_i32_to_u8_avx2,
    };
    use std::arch::x86_64::*;

    type Rgb8 = (__m256i, __m256i, __m256i);

    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn warp_sample_8(vp: *const u32, rfu: i32, du: i32, du4: i32, vround: __m256i) -> Rgb8 {
        let (r0, r1, r2, r3) = (rfu, rfu + du, rfu + 2 * du, rfu + 3 * du);
        macro_rules! pair {
            ($a:expr, $b:expr) => {
                interp_pair_avx2(
                    vp,
                    ($a >> 16) as usize,
                    ($a >> 5) & 2047,
                    ($b >> 16) as usize,
                    ($b >> 5) & 2047,
                    vround,
                )
            };
        }
        unsafe {
            transpose_8_rgb0_i32_avx2(
                pair!(r0, r0 + du4),
                pair!(r1, r1 + du4),
                pair!(r2, r2 + du4),
                pair!(r3, r3 + du4),
            )
        }
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn rev8_rgb((r, g, b): Rgb8, rev8: __m256i) -> Rgb8 {
        (
            _mm256_permutevar8x32_epi32(r, rev8),
            _mm256_permutevar8x32_epi32(g, rev8),
            _mm256_permutevar8x32_epi32(b, rev8),
        )
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn store_planar16_u8(
        c0: Rgb8,
        c1: Rgb8,
        ptrs: [*mut u8; 3],
        dst_x: usize,
        flip_lr: bool,
        rev16: __m128i,
    ) {
        let lanes = [(c0.0, c1.0, ptrs[0]), (c0.1, c1.1, ptrs[1]), (c0.2, c1.2, ptrs[2])];
        for (a, b, dp) in lanes {
            unsafe {
                let mut p = pack_16_i32_to_u8_avx2(a, b);
                if flip_lr {
                    p = _mm_shuffle_epi8(p, rev16);
                }
                _mm_storeu_si128(dp.add(dst_x) as *mut __m128i, p);
            }
        }
    }

    macro_rules! define_fused_kernels {
        (
            features: [$($feat:literal),+];
            rgb_fn: $rgb_fn:ident;
            warp_fn: $warp_fn:ident;
            hsv_8: $hsv_8:ident;
            init_f32: $init_pat:pat = $init_f32:expr;
            div255: |$f:ident| $div255:expr;
        ) => {
            #[target_feature($(enable = $feat),+)]
            pub(super) unsafe fn $rgb_fn(src: &[u8], t: &HsvTables, flip_lr: bool, dst: &mut PlanarRow<'_>) {
                let (w, sp, mut x) = (src.len() / 3, src.as_ptr(), 0);
                let (rev16, rev8, $init_pat) = (unsafe { mask_rev16() }, unsafe { mask_rev8() }, $init_f32);
                macro_rules! hsv16 {
                    ($ptr:expr, $fast:literal) => {{
                        let (vr, vg, vb) = deinterleave_rgb16_avx2($ptr);
                        let lo = $hsv_8::<$fast>(_mm256_cvtepu8_epi32(vr), _mm256_cvtepu8_epi32(vg), _mm256_cvtepu8_epi32(vb), t);
                        let hi = $hsv_8::<$fast>(
                            _mm256_cvtepu8_epi32(_mm_srli_si128::<8>(vr)),
                            _mm256_cvtepu8_epi32(_mm_srli_si128::<8>(vg)),
                            _mm256_cvtepu8_epi32(_mm_srli_si128::<8>(vb)),
                            t,
                        );
                        (lo, hi)
                    }};
                }
                let fast_hsv = t.fast_v && t.fast_s && !t.zero_sat;
                match dst {
                    PlanarRow::U8 { r, g, b } => {
                        let ptrs = [r.as_mut_ptr(), g.as_mut_ptr(), b.as_mut_ptr()];
                        macro_rules! run_rgb_u8 {
                            ($fast:literal) => {
                                while x + 16 <= w {
                                    // SAFETY: `x + 16 <= w`, so 48 bytes readable at `sp + x * 3` and 16 writable at `dst_x`.
                                    unsafe {
                                        let (lo, hi) = hsv16!(sp.add(x * 3), $fast);
                                        store_planar16_u8(lo, hi, ptrs, if flip_lr { w - x - 16 } else { x }, flip_lr, rev16);
                                    }
                                    x += 16;
                                }
                            };
                        }
                        if fast_hsv {
                            run_rgb_u8!(true);
                        } else {
                            run_rgb_u8!(false);
                        }
                    }
                    PlanarRow::F32Div255 { r, g, b } => {
                        let ptrs = [r.as_mut_ptr(), g.as_mut_ptr(), b.as_mut_ptr()];
                        macro_rules! run_rgb_f32 {
                            ($fast:literal) => {
                                while x + 16 <= w {
                                    // SAFETY: `x + 16 <= w`, so 48 bytes readable at `sp + x * 3` and 16 `f32`s writable at `dst_x`.
                                    unsafe {
                                        let (lo, hi) = hsv16!(sp.add(x * 3), $fast);
                                        let (dst_x, first, second) = if flip_lr {
                                            (w - x - 16, rev8_rgb(hi, rev8), rev8_rgb(lo, rev8))
                                        } else {
                                            (x, lo, hi)
                                        };
                                        for ((a, b), dp) in [first.0, first.1, first.2].into_iter().zip([second.0, second.1, second.2]).zip(ptrs) {
                                            let $f = _mm256_cvtepi32_ps(a);
                                            _mm256_storeu_ps(dp.add(dst_x), $div255);
                                            let $f = _mm256_cvtepi32_ps(b);
                                            _mm256_storeu_ps(dp.add(dst_x + 8), $div255);
                                        }
                                    }
                                    x += 16;
                                }
                            };
                        }
                        if fast_hsv {
                            run_rgb_f32!(true);
                        } else {
                            run_rgb_f32!(false);
                        }
                    }
                }
                if x < w {
                    let rng = if flip_lr { 0..w - x } else { x..w };
                    rgb_row_hsv_to_planar_scalar(&src[x * 3..], t, flip_lr, &mut dst.slice_mut(rng));
                }
            }

            #[target_feature($(enable = $feat),+)]
            #[allow(clippy::too_many_arguments)]
            pub(super) unsafe fn $warp_fn(
                v: &[u32],
                rel_fu0: i32,
                du: i32,
                width: usize,
                x_start: usize,
                x_end: usize,
                hsv: Option<&HsvTables>,
                flip_lr: bool,
                dst: &mut PlanarRow<'_>,
            ) {
                let (vp, vround) = (v.as_ptr(), _mm256_set1_epi32(ROUND as i32));
                let (rev16, rev8, $init_pat) = (unsafe { mask_rev16() }, unsafe { mask_rev8() }, $init_f32);
                let (du4, du8, du16, mut rfu, mut x) = (du * 4, du * 8, du * 16, rel_fu0, x_start);

                match dst {
                    PlanarRow::U8 { r, g, b } => {
                        let ptrs = [r.as_mut_ptr(), g.as_mut_ptr(), b.as_mut_ptr()];
                        macro_rules! run_u8 {
                            ($t_opt:expr, $fast:literal) => {{
                                while x + 16 <= x_end {
                                    // SAFETY: caller guarantees every tap in `x_start..x_end` has `k + 1 < v.len() / 4` and `x + 16 <= width`.
                                    unsafe {
                                        let (mut c0, mut c1) = (
                                            warp_sample_8(vp, rfu, du, du4, vround),
                                            warp_sample_8(vp, rfu + du8, du, du4, vround),
                                        );
                                        if let Some(t) = $t_opt {
                                            (c0, c1) = ($hsv_8::<$fast>(c0.0, c0.1, c0.2, t), $hsv_8::<$fast>(c1.0, c1.1, c1.2, t));
                                        }
                                        store_planar16_u8(c0, c1, ptrs, if flip_lr { width - x - 16 } else { x }, flip_lr, rev16);
                                    }
                                    (rfu, x) = (rfu + du16, x + 16);
                                }
                                if x + 8 <= x_end {
                                    unsafe {
                                        let mut c = warp_sample_8(vp, rfu, du, du4, vround);
                                        if let Some(t) = $t_opt {
                                            c = $hsv_8::<$fast>(c.0, c.1, c.2, t);
                                        }
                                        let dst_x = if flip_lr { width - x - 8 } else { x };
                                        for (ch, dp) in [c.0, c.1, c.2].into_iter().zip(ptrs) {
                                            (dp.add(dst_x) as *mut u64).write_unaligned(pack_8_i32_to_u64_avx2(ch, flip_lr));
                                        }
                                    }
                                    (rfu, x) = (rfu + du8, x + 8);
                                }
                            }};
                        }
                        match hsv {
                            Some(t) if t.fast_v && t.fast_s && !t.zero_sat => run_u8!(Some(t), true),
                            Some(t) => run_u8!(Some(t), false),
                            None => run_u8!(Option::<&HsvTables>::None, false),
                        }
                    }
                    PlanarRow::F32Div255 { r, g, b } => {
                        let ptrs = [r.as_mut_ptr(), g.as_mut_ptr(), b.as_mut_ptr()];
                        macro_rules! run_f32 {
                            ($t_opt:expr, $fast:literal) => {
                                while x + 8 <= x_end {
                                    // SAFETY: caller guarantees every tap in `x_start..x_end` has `k + 1 < v.len() / 4` and `x + 8 <= width`.
                                    unsafe {
                                        let mut c = warp_sample_8(vp, rfu, du, du4, vround);
                                        if let Some(t) = $t_opt {
                                            c = $hsv_8::<$fast>(c.0, c.1, c.2, t);
                                        }
                                        let dst_x = if flip_lr {
                                            c = rev8_rgb(c, rev8);
                                            width - x - 8
                                        } else {
                                            x
                                        };
                                        for (ch, dp) in [c.0, c.1, c.2].into_iter().zip(ptrs) {
                                            let $f = _mm256_cvtepi32_ps(ch);
                                            _mm256_storeu_ps(dp.add(dst_x), $div255);
                                        }
                                    }
                                    (rfu, x) = (rfu + du8, x + 8);
                                }
                            };
                        }
                        match hsv {
                            Some(t) if t.fast_v && t.fast_s && !t.zero_sat => run_f32!(Some(t), true),
                            Some(t) => run_f32!(Some(t), false),
                            None => run_f32!(Option::<&HsvTables>::None, false),
                        }
                    }
                }
                if x < x_end {
                    warp_interior_to_planar_fused_scalar(v, rfu as i64, du as i64, width, x, x_end, hsv, flip_lr, dst);
                }
            }
        };
    }

    define_fused_kernels! {
        features: ["avx2"];
        rgb_fn: rgb_row_hsv_to_planar;
        warp_fn: warp_interior_to_planar;
        hsv_8: hsv_8_i32_avx2;
        init_f32: v255 = _mm256_set1_ps(255.0);
        div255: |f| _mm256_div_ps(f, v255);
    }

    define_fused_kernels! {
        features: ["avx2", "fma"];
        rgb_fn: rgb_row_hsv_to_planar_fma;
        warp_fn: warp_interior_to_planar_fma;
        hsv_8: hsv_8_i32_avx2_fma;
        init_f32: (vhi, vlo) = (_mm256_set1_ps(INV255_HI), _mm256_set1_ps(INV255_LO));
        div255: |f| div255_8_avx2_fma(f, vhi, vlo);
    }
}
