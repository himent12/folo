//! 32-pixel AVX2 + FMA kernel for [`super::HsvTables`] in 16-bit lanes.

use super::{HUE_CIRCLE, HsvTables};
use std::arch::x86_64::*;

crate::pub_structs! {
    /// A gain table as one 16-bit multiply: `lut[i] == min(255, ((i * mul >> 8) + add) >> 7)`.
    #[derive(Clone, Copy)]
    pub(super) struct Gain { mul: i16, add: i16, }
}

impl Gain {
    /// The multiplier and rounding offset that reproduce all 256 entries of `lut`, when some do: about 99% of random
    /// gains below 2.
    pub(super) fn fit(gain: f32, lut: &[u8; 256]) -> Option<Self> {
        if !(0.0..2.0).contains(&gain) {
            return None;
        }
        (0..33i64).map(|k| if k % 2 == 0 { 64 + k / 2 } else { 63 - k / 2 }).find_map(|add| {
            // Entry `v` needs `v * 128 <= (i * mul >> 8) + add`, and less than `(v + 1) * 128` unless it saturates.
            let (mut lo, mut hi) = (0, u16::MAX as i64);
            for (i, &v) in (0i64..).zip(lut).skip(1) {
                lo = lo.max(((v as i64 * 128 - add) * 256 + i - 1).div_euclid(i));
                if v < 255 {
                    hi = hi.min((((v as i64 + 1) * 128 - add) * 256 - 1).div_euclid(i));
                }
            }
            (lo <= hi).then_some(Gain { mul: ((lo + hi) / 2) as u16 as i16, add: add as i16 })
        })
    }

    crate::short_fns!(#[target_feature(enable = "avx2")] #[inline] fn apply(self, x256: __m256i) -> __m256i => { let y = _mm256_add_epi16( _mm256_mulhi_epu16(x256, _mm256_set1_epi16(self.mul)), _mm256_set1_epi16(self.add), ); _mm256_min_epi16(_mm256_srli_epi16::<7>(y), _mm256_set1_epi16(255)) } => "Applies the gain to 16 values given as `x << 8`.";);
}

/// Looks 32 bytes up in a 256-entry table: any gain at all, for about half more time per pixel.
#[target_feature(enable = "avx2")]
#[inline]
fn lookup(x: __m256i, lut: &[u8; 256]) -> __m256i {
    let mut out = _mm256_setzero_si256();
    for (k, row) in lut.as_chunks::<16>().0.iter().enumerate() {
        // SAFETY: `row` holds 16 bytes.
        let row = _mm256_broadcastsi128_si256(unsafe { _mm_loadu_si128(row.as_ptr() as *const __m128i) });
        // Bytes outside this row of 16 end up with bit 7 set, which `pshufb` turns into 0.
        let i = _mm256_sub_epi8(x, _mm256_set1_epi8((k * 16) as i8));
        out = _mm256_or_si256(out, _mm256_shuffle_epi8(row, _mm256_adds_epu8(i, _mm256_set1_epi8(0x70))));
    }
    out
}

/// `round(65536 / d)` and `round(65536 / m)` of 16 lanes, each in `2..=255`, from one reciprocal of `d * m`.
///
/// `vrcpps` returns different bits on Intel and AMD, but this does not: with any estimate within the error it may have
/// (1.5 * 2^-12), one Newton step leaves less than `0.03 / d`, and `65536 / d` is at least `0.5 / d` from halfway
/// between two integers.
#[target_feature(enable = "avx2", enable = "fma")]
#[inline]
fn reciprocals(d: __m256i, m: __m256i) -> (__m256i, __m256i) {
    // Pairing a 16-bit integer with the upper half of 2^23 makes the float `2^23 + d`.
    let (upper, two23) = (_mm256_set1_epi16(0x4B00), _mm256_set1_ps(8_388_608.0));
    let (one, two) = (_mm256_set1_ps(65536.0), _mm256_set1_ps(2.0));
    let half = |d: __m256i, m: __m256i| {
        let d = _mm256_sub_ps(_mm256_castsi256_ps(d), two23);
        let m = _mm256_sub_ps(_mm256_castsi256_ps(m), two23);
        let dm = _mm256_mul_ps(d, m);
        let r = _mm256_rcp_ps(dm);
        let r = _mm256_mul_ps(_mm256_mul_ps(r, one), _mm256_fnmadd_ps(dm, r, two));
        (_mm256_cvtps_epi32(_mm256_mul_ps(m, r)), _mm256_cvtps_epi32(_mm256_mul_ps(d, r)))
    };
    let (d0, m0) = half(_mm256_unpacklo_epi16(d, upper), _mm256_unpacklo_epi16(m, upper));
    let (d1, m1) = half(_mm256_unpackhi_epi16(d, upper), _mm256_unpackhi_epi16(m, upper));
    (_mm256_packus_epi32(d0, d1), _mm256_packus_epi32(m0, m1))
}

crate::short_fns!(#[target_feature(enable = "avx2")] #[inline] fn select(mask: __m256i, a: __m256i, b: __m256i) -> __m256i => _mm256_xor_si256(b, _mm256_and_si256(_mm256_xor_si256(a, b), mask)) => "`a` where `mask` is set, else `b`.";);

/// [`HsvTables::apply_pixel`] on 32 pixels, checked against it for all 2^24 colours. `gains` are the fitted
/// saturation and value gains, or `None` to look both up.
///
/// - Hue: `num * recip >> 8` is the high half of `(num << 8) * recip`, taken as unsigned and corrected by `recip` where
///   `num < 0`. A numerator over `delta = 1`, whose reciprocal needs 17 bits, is doubled over 2 instead. So is
///   `delta / max` for `max = 1`.
/// - Only one of `q` and `t` appears in a pixel, `q` in odd sectors and `t` in even ones, so `m` is computed once from
///   the hue's distance to the nearest even sector boundary.
/// - `x / 255` rounded is `(x + 128) * 257 >> 16`.
///
/// `FITTED` is whether there are `gains`. It gives each case a copy with one caller, which is then inlined.
#[target_feature(enable = "avx2", enable = "fma")]
#[inline]
fn hsv_32<const FITTED: bool>(
    r: __m256i,
    g: __m256i,
    b: __m256i,
    t: &HsvTables,
    gains: Option<(Gain, Gain)>,
) -> (__m256i, __m256i, __m256i) {
    let zero = _mm256_setzero_si256();
    let (one, two) = (_mm256_set1_epi8(1), _mm256_set1_epi8(2));
    let (c128, c255, c257) = (_mm256_set1_epi16(128), _mm256_set1_epi16(255), _mm256_set1_epi16(257));

    let max = _mm256_max_epu8(_mm256_max_epu8(r, g), b);
    let delta = _mm256_sub_epi8(max, _mm256_min_epu8(_mm256_min_epu8(r, g), b));
    let (is_r, eq_g) = (_mm256_cmpeq_epi8(max, r), _mm256_cmpeq_epi8(max, g));
    // Hue numerator `hi - lo`: `g - b` where red is largest, else `b - r` where green is, else `r - g`.
    let hi = select(is_r, g, select(eq_g, b, r));
    let lo = select(is_r, b, select(eq_g, r, g));
    let num = _mm256_sub_epi8(hi, lo);
    let num = _mm256_add_epi8(num, _mm256_and_si256(num, _mm256_cmpeq_epi8(delta, one)));
    let not_negative = _mm256_cmpeq_epi8(_mm256_subs_epu8(lo, hi), zero);
    // Hue offset over 256: 0, 2 or 4 sectors (`eq_g` is -1 where set).
    let offset = _mm256_andnot_si256(is_r, _mm256_add_epi8(_mm256_set1_epi8(4), _mm256_add_epi8(eq_g, eq_g)));
    let delta_s = _mm256_add_epi8(delta, _mm256_and_si256(delta, _mm256_cmpeq_epi8(max, one)));
    let (d2, m2) = (_mm256_max_epu8(delta, two), _mm256_max_epu8(max, two));

    macro_rules! halves {
        ($a:expr, $b:expr) => {
            (_mm256_unpacklo_epi8($a, $b), _mm256_unpackhi_epi8($a, $b))
        };
    }
    let ((d_lo, d_hi), (m_lo, m_hi), (ds_lo, ds_hi)) =
        (halves!(d2, zero), halves!(m2, zero), halves!(delta_s, zero));
    let ((rd_lo, rm_lo), (rd_hi, rm_hi)) = (reciprocals(d_lo, m_lo), reciprocals(d_hi, m_hi));
    // `(delta * 255 * recip + 2^15) >> 16`.
    let saturation = |delta: __m256i, recip: __m256i| {
        let x = _mm256_mullo_epi16(delta, c255);
        _mm256_add_epi16(_mm256_mulhi_epu16(x, recip), _mm256_srli_epi16::<15>(_mm256_mullo_epi16(x, recip)))
    };
    let (s_lo, s_hi) = (saturation(ds_lo, rm_lo), saturation(ds_hi, rm_hi));
    let ((s_lo, s_hi), (v_lo, v_hi)) = match gains {
        Some((sat, val)) => {
            let (max_lo, max_hi) = halves!(zero, max);
            (
                (sat.apply(_mm256_slli_epi16::<8>(s_lo)), sat.apply(_mm256_slli_epi16::<8>(s_hi))),
                (val.apply(max_lo), val.apply(max_hi)),
            )
        }
        None => (
            halves!(lookup(_mm256_packus_epi16(s_lo, s_hi), &t.slut), zero),
            halves!(lookup(max, &t.vlut), zero),
        ),
    };

    let (circle, shift) = (_mm256_set1_epi16(HUE_CIRCLE as i16), _mm256_set1_epi16(t.shift as i16));
    let half =
        |num256: __m256i, not_negative: __m256i, offset: __m256i, rd: __m256i, s: __m256i, v: __m256i| {
            let h = _mm256_sub_epi16(_mm256_mulhi_epu16(num256, rd), _mm256_andnot_si256(not_negative, rd));
            let h = _mm256_add_epi16(_mm256_add_epi16(h, offset), shift);
            // Out of `0..1536` by less than a turn: the smallest as unsigned is the one inside.
            let h = _mm256_min_epu16(
                _mm256_min_epu16(h, _mm256_add_epi16(h, circle)),
                _mm256_sub_epi16(h, circle),
            );
            let away = _mm256_abs_epi16(_mm256_sub_epi16(
                _mm256_set1_epi16(256),
                _mm256_and_si256(h, _mm256_set1_epi16(511)),
            ));
            // `v * (65280 - s * away) / 65280`, rounded.
            let v128 = _mm256_slli_epi16::<7>(v);
            let part = _mm256_sub_epi16(_mm256_set1_epi16(32512), _mm256_mullo_epi16(s, away));
            let m = _mm256_add_epi16(_mm256_add_epi16(v128, _mm256_mulhrs_epi16(v128, part)), c128);
            let p = _mm256_add_epi16(_mm256_mullo_epi16(v, _mm256_sub_epi16(c255, s)), c128);
            (_mm256_mulhi_epu16(m, c257), _mm256_mulhi_epu16(p, c257), _mm256_srli_epi16::<8>(h))
        };
    let ((n_lo, n_hi), (nn_lo, nn_hi), (o_lo, o_hi)) =
        (halves!(zero, num), halves!(not_negative, not_negative), halves!(zero, offset));
    let (mid_lo, p_lo, sector_lo) = half(n_lo, nn_lo, o_lo, rd_lo, s_lo, v_lo);
    let (mid_hi, p_hi, sector_hi) = half(n_hi, nn_hi, o_hi, rd_hi, s_hi, v_hi);
    let (v, m) = (_mm256_packus_epi16(v_lo, v_hi), _mm256_packus_epi16(mid_lo, mid_hi));
    let (p, sector) = (_mm256_packus_epi16(p_lo, p_hi), _mm256_packus_epi16(sector_lo, sector_hi));

    // Sectors 0..6 are (v,m,p) (m,v,p) (p,v,m) (p,m,v) (m,p,v) (v,p,m): one mask byte per sector.
    let channel = |is_v: i64, is_p: i64| {
        let mask = |bytes: i64| _mm256_shuffle_epi8(_mm256_set1_epi64x(bytes), sector);
        select(mask(is_v), v, select(mask(is_p), p, m))
    };
    (
        channel(0x0000_FF00_0000_00FF, 0x0000_0000_FFFF_0000),
        channel(0x0000_0000_00FF_FF00, 0x0000_FFFF_0000_0000),
        channel(0x0000_00FF_FF00_0000, 0x0000_0000_0000_FFFF),
    )
}

/// # Safety
/// Needs AVX2 and FMA. `g` and `b` must be as long as `r`.
#[target_feature(enable = "avx2", enable = "fma")]
pub(super) unsafe fn hsv_planar_inplace(r: &mut [u8], g: &mut [u8], b: &mut [u8], t: &HsvTables) {
    let (w, ptrs) = (r.len(), [r.as_mut_ptr(), g.as_mut_ptr(), b.as_mut_ptr()]);
    macro_rules! run {
        ($fitted:literal, $gains:expr) => {
            for x in (0..w).step_by(32) {
                let (n, mut tail) = (32.min(w - x), [[0u8; 32]; 3]);
                let at = ptrs.map(|p| p.wrapping_add(x));
                let mut px = at;
                // SAFETY: `x..x + n` lies inside each plane, and `px` is `at` only where that is 32 bytes.
                unsafe {
                    if n < 32 {
                        px = tail.each_mut().map(|t| t.as_mut_ptr());
                        (0..3).for_each(|c| std::ptr::copy_nonoverlapping(at[c], px[c], n));
                    }
                    let load = |c: usize| _mm256_loadu_si256(px[c] as *const __m256i);
                    let (r, g, b) = hsv_32::<$fitted>(load(0), load(1), load(2), t, $gains);
                    for (p, v) in px.into_iter().zip([r, g, b]) {
                        _mm256_storeu_si256(p as *mut __m256i, v);
                    }
                    if n < 32 {
                        (0..3).for_each(|c| std::ptr::copy_nonoverlapping(px[c], at[c], n));
                    }
                }
            }
        };
    }
    match t.gains {
        Some(gains) => run!(true, Some(gains)),
        None => run!(false, None),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;

    #[test]
    fn fitted_gains_reproduce_their_tables() {
        let (mut rng, mut fitted) = (Rng::new(5), 0);
        let random = (0..2000).map(|_| rng.uniform(0.0, 2.0));
        for gain in random.chain([0.0, 0.5, 1.0, 1.5, f32::from_bits(0x3eff_ffff), 1e-9, 1.999_999_9]) {
            let lut = std::array::from_fn(|i| (i as f32 * gain).round().clamp(0.0, 255.0) as u8);
            let Some(Gain { mul, add }) = Gain::fit(gain, &lut) else { continue };
            for (i, &want) in lut.iter().enumerate() {
                let y = ((((i as u32) << 8) * mul as u16 as u32) >> 16) + add as u32;
                assert!(y <= u16::MAX as u32 && (y >> 7).min(255) == want as u32, "gain {gain} at {i}");
            }
            fitted += 1;
        }
        assert!(fitted > 1900, "only {fitted} of 2000 random gains fit");
        for gain in [2.0, 300.0, -0.5, f32::INFINITY, f32::NAN] {
            assert!(Gain::fit(gain, &[0; 256]).is_none());
        }
    }
}
