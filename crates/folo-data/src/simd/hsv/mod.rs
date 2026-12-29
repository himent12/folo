//! Bit-exact gather-free AVX2 HSV colour jitter and lookup tables.
//!
//! Mathematical identities verified bit-exact over all 2^24 RGB triples:
//! - Zero `vpgatherdd`: `RECIP[d] = round(2^16 / d)` is exact via `cvtps_epi32(65536.0 / d)` (or `vrcpps` + 1 FMA NR),
//!   `vlut`/`slut` use exact gain scaling, and the 6-sector RGB dispatch uses byte-packed `vpshufb` + `vpsrlvd`.
//! - Exact `/ 255` (`0 <= x <= 65025`): `(x + 127) / 255 == ((x + 128) + ((x + 128) >> 8)) >> 8`.
//! - Exact `/ 65280` (`0 <= y <= 16_646_400`): `let a = (y + 32896) >> 8; (y + 32640) / 65280 == (a + (a >> 8)) >> 8`.

mod fused;

#[cfg(test)]
pub(crate) use fused::{rgb_row_hsv_to_planar_scalar, warp_interior_to_planar_fused_scalar};
pub(crate) use fused::{rgb_row_to_planar_fused, warp_interior_to_planar_fused};

#[cfg(all(test, target_arch = "x86_64"))]
pub(super) use avx2::rcp65536_8_avx2_fma;
#[cfg(target_arch = "x86_64")]
pub(crate) use avx2::{hsv_8_i32_avx2, hsv_8_i32_avx2_fma, hsv_row_inplace_avx2};

/// Hue units per full circle (6 sectors of 256).
pub(crate) const HUE_CIRCLE: i32 = 6 * 256;

/// Compile-time rounded fixed-point reciprocals `round(2^16 / d)` for `d in 1..=255` (`RECIP[0] = 0`).
pub(super) const RECIP: [u32; 256] = {
    let mut t = [0u32; 256];
    let mut d = 1usize;
    while d < 256 {
        t[d] = ((1u32 << 16) + d as u32 / 2) / d as u32;
        d += 1;
    }
    t
};

/// Precomputed integer HSV tables, built once per image.
pub(crate) struct HsvTables {
    pub shift: i32,
    pub slut: [u8; 256],
    pub vlut: [u8; 256],
    /// True when every saturation entry maps to `0`: every pixel becomes `[vlut[max(r, g, b)]; 3]`.
    pub zero_sat: bool,
    #[cfg(target_arch = "x86_64")]
    pub sat_gain: f32,
    #[cfg(target_arch = "x86_64")]
    pub val_gain: f32,
    #[cfg(target_arch = "x86_64")]
    pub fast_s: bool,
    #[cfg(target_arch = "x86_64")]
    pub fast_v: bool,
}

impl HsvTables {
    /// Builds HSV lookup tables, or `None` when the transform is the identity.
    pub(crate) fn new(hue_turns: f32, sat_gain: f32, val_gain: f32) -> Option<Self> {
        let shift = ((hue_turns * HUE_CIRCLE as f32).round() as i32).rem_euclid(HUE_CIRCLE);
        if shift == 0 && sat_gain == 1.0 && val_gain == 1.0 {
            return None;
        }
        let lut = |g: f32| std::array::from_fn(|i| (i as f32 * g).round().clamp(0.0, 255.0) as u8);
        let (slut, vlut) = (lut(sat_gain), lut(val_gain));
        let zero_sat = slut.iter().all(|&v| v == 0);
        #[cfg(target_arch = "x86_64")]
        let (fast_s, fast_v) =
            (avx2::gain_fast_exact(sat_gain, &slut), avx2::gain_fast_exact(val_gain, &vlut));
        Some(HsvTables {
            shift,
            slut,
            vlut,
            zero_sat,
            #[cfg(target_arch = "x86_64")]
            sat_gain,
            #[cfg(target_arch = "x86_64")]
            val_gain,
            #[cfg(target_arch = "x86_64")]
            fast_s,
            #[cfg(target_arch = "x86_64")]
            fast_v,
        })
    }

    /// Applies this HSV transform to one pixel (division-free scalar kernel, bit-exact over all 2^24 RGB triples).
    #[inline]
    pub(crate) fn apply_pixel(&self, px: [u8; 3]) -> [u8; 3] {
        let (r, g, b) = (px[0] as i32, px[1] as i32, px[2] as i32);
        let max = r.max(g).max(b);
        let v = self.vlut[max as usize] as i32;
        if self.zero_sat {
            return [v as u8; 3];
        }
        let delta = max - r.min(g).min(b);
        if delta == 0 {
            return [v as u8; 3];
        }
        let rd = RECIP[delta as usize] as i32;
        let mut h = if max == r {
            ((g - b) * rd) >> 8
        } else if max == g {
            512 + (((b - r) * rd) >> 8)
        } else {
            1024 + (((r - g) * rd) >> 8)
        } + self.shift;
        if h < 0 {
            h += HUE_CIRCLE;
        } else if h >= HUE_CIRCLE {
            h -= HUE_CIRCLE;
        }
        let s = self.slut[((delta * 255 * RECIP[max as usize] as i32 + (1 << 15)) >> 16).min(255) as usize]
            as i32;
        let (sector, frac) = (h >> 8, h & 255);
        let xp = v * (255 - s) + 128;
        let p = (xp + (xp >> 8)) >> 8;
        let sf = s * frac;
        let div65280 = |y: i32| {
            let a = (y + (255 * 128 + 256)) >> 8;
            (a + (a >> 8)) >> 8
        };
        let (q, t) = (div65280(v * (255 * 256 - sf)), div65280(v * (255 * 256 - ((s << 8) - sf))));
        let (r2, g2, b2) = match sector {
            0 => (v, t, p),
            1 => (q, v, p),
            2 => (p, v, t),
            3 => (p, q, v),
            4 => (t, p, v),
            _ => (v, p, q),
        };
        [r2 as u8, g2 as u8, b2 as u8]
    }
}

/// Applies HSV in place on one contiguous slice of interleaved RGB pixels (`pixels * 3` bytes).
#[inline]
pub(crate) fn hsv_row_inplace(row: &mut [u8], t: &HsvTables) {
    if t.zero_sat {
        #[cfg(target_arch = "x86_64")]
        if super::has_avx2() && row.len() >= 48 {
            // SAFETY: CPU supports AVX2.
            unsafe { avx2::hsv_row_zero_sat_inplace(row, t) };
            return;
        }
        hsv_row_zero_sat_inplace(row, &t.vlut);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if super::has_avx2_fma() && row.len() >= 48 {
        // SAFETY: CPU supports AVX2+FMA.
        unsafe { avx2::hsv_row_inplace_avx2_fma(row, t) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if super::has_avx2() && row.len() >= 48 {
        // SAFETY: CPU supports AVX2.
        unsafe { hsv_row_inplace_avx2(row, t) };
        return;
    }
    hsv_row_inplace_scalar(row, t);
}

#[inline]
fn hsv_row_zero_sat_inplace(row: &mut [u8], vlut: &[u8; 256]) {
    for px in row.as_chunks_mut::<3>().0.iter_mut() {
        *px = [vlut[px[0].max(px[1]).max(px[2]) as usize]; 3];
    }
}

#[inline]
pub(crate) fn hsv_row_inplace_scalar(row: &mut [u8], t: &HsvTables) {
    for px in row.as_chunks_mut::<3>().0.iter_mut() {
        *px = t.apply_pixel(*px);
    }
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::*;
    use crate::simd::planar::{deinterleave_rgb16_avx2, interleave_rgb16_avx2};
    use crate::simd::{has_avx2_fma, pack_16_i32_to_u8_avx2, store_luma16_as_rgb_avx2};
    use std::arch::x86_64::*;

    #[target_feature(enable = "fma")]
    #[inline]
    unsafe fn gain_fast_fma_exact(g: f32, lut: &[u8; 256]) -> bool {
        let (vg, vhalf, v255) = (_mm_set_ss(g), _mm_set_ss(0.5), _mm_set_ss(255.0));
        (0..256).all(|i| {
            _mm_cvttss_si32(_mm_min_ss(_mm_fmadd_ss(_mm_set_ss(i as f32), vg, vhalf), v255)) as u8 == lut[i]
        })
    }

    #[inline]
    pub(super) fn gain_fast_exact(g: f32, lut: &[u8; 256]) -> bool {
        g.is_finite()
            && (0.0..=256.0).contains(&g)
            && (0..256).all(|i| (((i as f32) * g + 0.5).min(255.0) as i32) as u8 == lut[i])
            && (!has_avx2_fma() || unsafe { gain_fast_fma_exact(g, lut) })
    }

    /// Exact `RECIP[d] = round(65536.0 / d)` for `d in 1..=255` via `vrcpps` + 1 FMA Newton-Raphson step.
    #[target_feature(enable = "avx2", enable = "fma")]
    #[inline]
    pub(crate) unsafe fn rcp65536_8_avx2_fma(x: __m256, v1: __m256, v65536: __m256) -> __m256i {
        let r0 = _mm256_rcp_ps(x);
        let r1 = _mm256_fmadd_ps(r0, _mm256_fnmadd_ps(x, r0, v1), r0);
        _mm256_cvtps_epi32(_mm256_mul_ps(v65536, r1))
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn div65280_8(y: __m256i, c32896: __m256i) -> __m256i {
        let a = _mm256_srli_epi32::<8>(_mm256_add_epi32(y, c32896));
        _mm256_srli_epi32::<8>(_mm256_add_epi32(a, _mm256_srli_epi32::<8>(a)))
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn sector_chan(vpqw: __m256i, sec_idx: __m256i, lut: __m128i, c255: __m256i) -> __m256i {
        let sh = _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(lut), sec_idx);
        _mm256_and_si256(_mm256_srlv_epi32(vpqw, sh), c255)
    }

    macro_rules! define_hsv_kernels {
        (
            features: [$($feat:literal),+];
            eval_gain: $eval_gain:ident;
            hsv_8: $hsv_8:ident;
            inplace: $inplace:ident;
            mul_add_half: |$fx:ident, $vg:ident, $vhalf:ident| $mul_add_half:expr;
            recip65536: |$x:ident, $v1:ident, $v65536:ident| $recip:expr;
        ) => {
            #[target_feature($(enable = $feat),+)]
            #[inline]
            unsafe fn $eval_gain($fx: __m256, gain: f32, fast: bool) -> __m256i {
                let ($vg, $vhalf, v255) = (_mm256_set1_ps(gain), _mm256_set1_ps(0.5), _mm256_set1_ps(255.0));
                if fast {
                    _mm256_cvttps_epi32(_mm256_min_ps($mul_add_half, v255))
                } else {
                    let p = _mm256_min_ps(_mm256_max_ps(_mm256_mul_ps($fx, $vg), _mm256_setzero_ps()), v255);
                    let fl = _mm256_floor_ps(p);
                    let inc = _mm256_and_si256(
                        _mm256_castps_si256(_mm256_cmp_ps::<_CMP_GE_OQ>(_mm256_sub_ps(p, fl), $vhalf)),
                        _mm256_set1_epi32(1),
                    );
                    _mm256_add_epi32(_mm256_cvttps_epi32(fl), inc)
                }
            }

            #[target_feature($(enable = $feat),+)]
            #[inline]
            pub(crate) unsafe fn $hsv_8<const FAST: bool>(r: __m256i, g: __m256i, b: __m256i, t: &HsvTables) -> (__m256i, __m256i, __m256i) {
                let (c0, c1, c255) = (_mm256_setzero_si256(), _mm256_set1_epi32(1), _mm256_set1_epi32(255));
                let max = _mm256_max_epi32(_mm256_max_epi32(r, g), b);
                let fmax = _mm256_cvtepi32_ps(max);
                let v = unsafe { $eval_gain(fmax, t.val_gain, FAST || t.fast_v) };
                if !FAST && t.zero_sat {
                    return (v, v, v);
                }
                let delta = _mm256_sub_epi32(max, _mm256_min_epi32(_mm256_min_epi32(r, g), b));
                let ($v1, $v65536) = (_mm256_set1_ps(1.0), _mm256_set1_ps(65536.0));
                let $x = _mm256_cvtepi32_ps(_mm256_max_epi32(delta, c1));
                let rd = _mm256_andnot_si256(_mm256_cmpeq_epi32(delta, c0), $recip);
                let $x = _mm256_max_ps(fmax, $v1);
                let rmax = _mm256_andnot_si256(_mm256_cmpeq_epi32(max, c0), $recip);

                let (eq_r, eq_g) = (_mm256_cmpeq_epi32(max, r), _mm256_cmpeq_epi32(max, g));
                let num = _mm256_blendv_epi8(
                    _mm256_blendv_epi8(_mm256_sub_epi32(r, g), _mm256_sub_epi32(b, r), eq_g),
                    _mm256_sub_epi32(g, b),
                    eq_r,
                );
                let c512 = _mm256_set1_epi32(512);
                let off = _mm256_andnot_si256(eq_r, _mm256_add_epi32(c512, _mm256_andnot_si256(eq_g, c512)));

                let c1536 = _mm256_set1_epi32(HUE_CIRCLE);
                let mut h = _mm256_add_epi32(
                    _mm256_add_epi32(off, _mm256_srai_epi32::<8>(_mm256_mullo_epi32(num, rd))),
                    _mm256_set1_epi32(t.shift),
                );
                h = _mm256_add_epi32(h, _mm256_and_si256(c1536, _mm256_srai_epi32::<31>(h)));
                h = _mm256_sub_epi32(h, _mm256_and_si256(c1536, _mm256_cmpgt_epi32(h, _mm256_set1_epi32(HUE_CIRCLE - 1))));

                let delta255 = _mm256_sub_epi32(_mm256_slli_epi32::<8>(delta), delta);
                let s0 = _mm256_min_epi32(
                    _mm256_srli_epi32::<16>(_mm256_add_epi32(_mm256_mullo_epi32(delta255, rmax), _mm256_set1_epi32(1 << 15))),
                    c255,
                );
                let s = unsafe { $eval_gain(_mm256_cvtepi32_ps(s0), t.sat_gain, FAST || t.fast_s) };

                let (sector, frac) = (_mm256_srli_epi32::<8>(h), _mm256_and_si256(h, c255));
                let vs = _mm256_madd_epi16(v, s);
                let v255 = _mm256_sub_epi32(_mm256_slli_epi32::<8>(v), v);
                let xp = _mm256_add_epi32(_mm256_sub_epi32(v255, vs), _mm256_set1_epi32(128));
                let p = _mm256_srli_epi32::<8>(_mm256_add_epi32(xp, _mm256_srli_epi32::<8>(xp)));

                let c32896 = _mm256_set1_epi32(255 * 128 + 256);
                let v65280 = _mm256_slli_epi32::<8>(v255);
                let sf = _mm256_madd_epi16(s, frac);
                let vsf = _mm256_mullo_epi32(v, sf);
                let (q, w) = unsafe {
                    (
                        div65280_8(_mm256_sub_epi32(v65280, vsf), c32896),
                        div65280_8(_mm256_add_epi32(_mm256_sub_epi32(v65280, _mm256_slli_epi32::<8>(vs)), vsf), c32896),
                    )
                };

                let vpqw = _mm256_or_si256(
                    _mm256_or_si256(v, _mm256_slli_epi32::<8>(p)),
                    _mm256_or_si256(_mm256_slli_epi32::<16>(q), _mm256_slli_epi32::<24>(w)),
                );
                let sec_idx = _mm256_or_si256(sector, _mm256_set1_epi32(0x8080_8000u32 as i32));
                unsafe {
                    (
                        sector_chan(vpqw, sec_idx, _mm_setr_epi8(0, 16, 8, 8, 24, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0), c255),
                        sector_chan(vpqw, sec_idx, _mm_setr_epi8(24, 0, 0, 16, 8, 8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0), c255),
                        sector_chan(vpqw, sec_idx, _mm_setr_epi8(8, 8, 24, 0, 0, 16, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0), c255),
                    )
                }
            }

            #[target_feature($(enable = $feat),+)]
            pub(crate) unsafe fn $inplace(row: &mut [u8], t: &HsvTables) {
                let (w, ptr, mut x) = (row.len() / 3, row.as_mut_ptr(), 0);
                macro_rules! run_loop {
                    ($fast:literal) => {
                        while x + 16 <= w {
                            // SAFETY: `x + 16 <= w`, so `ptr.add(x * 3)` has 48 readable & writable bytes.
                            unsafe {
                                let (vr, vg, vb) = deinterleave_rgb16_avx2(ptr.add(x * 3));
                                let (r0, g0, b0) = $hsv_8::<$fast>(
                                    _mm256_cvtepu8_epi32(vr),
                                    _mm256_cvtepu8_epi32(vg),
                                    _mm256_cvtepu8_epi32(vb),
                                    t,
                                );
                                let (r1, g1, b1) = $hsv_8::<$fast>(
                                    _mm256_cvtepu8_epi32(_mm_srli_si128::<8>(vr)),
                                    _mm256_cvtepu8_epi32(_mm_srli_si128::<8>(vg)),
                                    _mm256_cvtepu8_epi32(_mm_srli_si128::<8>(vb)),
                                    t,
                                );
                                interleave_rgb16_avx2(
                                    pack_16_i32_to_u8_avx2(r0, r1),
                                    pack_16_i32_to_u8_avx2(g0, g1),
                                    pack_16_i32_to_u8_avx2(b0, b1),
                                    ptr.add(x * 3),
                                );
                            }
                            x += 16;
                        }
                    };
                }
                if t.fast_v && t.fast_s && !t.zero_sat {
                    run_loop!(true);
                } else {
                    run_loop!(false);
                }
                hsv_row_inplace_scalar(&mut row[x * 3..w * 3], t);
            }
        };
    }

    define_hsv_kernels! {
        features: ["avx2"];
        eval_gain: eval_gain_avx2;
        hsv_8: hsv_8_i32_avx2;
        inplace: hsv_row_inplace_avx2;
        mul_add_half: |fx, vg, vhalf| _mm256_add_ps(_mm256_mul_ps(fx, vg), vhalf);
        recip65536: |x, _v1, v65536| _mm256_cvtps_epi32(_mm256_div_ps(v65536, x));
    }

    define_hsv_kernels! {
        features: ["avx2", "fma"];
        eval_gain: eval_gain_avx2_fma;
        hsv_8: hsv_8_i32_avx2_fma;
        inplace: hsv_row_inplace_avx2_fma;
        mul_add_half: |fx, vg, vhalf| _mm256_fmadd_ps(fx, vg, vhalf);
        recip65536: |x, v1, v65536| unsafe { rcp65536_8_avx2_fma(x, v1, v65536) };
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn hsv_row_zero_sat_inplace(row: &mut [u8], t: &HsvTables) {
        let (w, ptr, mut x) = (row.len() / 3, row.as_mut_ptr(), 0);
        while x + 16 <= w {
            // SAFETY: `x + 16 <= w`, so `ptr.add(x * 3)` has 48 readable & writable bytes.
            unsafe {
                let (vr, vg, vb) = deinterleave_rgb16_avx2(ptr.add(x * 3));
                let vmax = _mm_max_epu8(_mm_max_epu8(vr, vg), vb);
                let v0 = eval_gain_avx2(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(vmax)), t.val_gain, t.fast_v);
                let v1 = eval_gain_avx2(
                    _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128::<8>(vmax))),
                    t.val_gain,
                    t.fast_v,
                );
                store_luma16_as_rgb_avx2(pack_16_i32_to_u8_avx2(v0, v1), ptr.add(x * 3));
            }
            x += 16;
        }
        super::hsv_row_zero_sat_inplace(&mut row[x * 3..w * 3], &t.vlut);
    }
}
