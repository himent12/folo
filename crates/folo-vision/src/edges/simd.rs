//! AVX2 kernels of the RGB edge readout: strip sampling, contrast statistics and the dense layers.
//!
//! The strip kernel holds one interval in each row and one scan in each lane, so all 16 scans are
//! sampled together. It uses no FMA and keeps the order of every sum in [`super::strip_stats_scalar`],
//! which makes its output identical to the portable path bit for bit.

use std::arch::x86_64::*;

use super::{ALONG, Canvas, Pixels, STEPS, StripStats, Strips, Tap, strip_stats_scalar};
use crate::decode::silu8_fma;

const HALVES: usize = ALONG / 8;
/// Intervals rounded up to whole vectors. The extra columns stay zero.
const PADDED: usize = STEPS.next_multiple_of(8);

/// One value per scan.
type Scans = [__m256; HALVES];
/// One value per scan for each of R, G and B.
type Rgb = [Scans; 3];
/// Weighted contrast by scan, then interval.
type Grid = [[f32; PADDED]; ALONG];

const RGB: u8 = 0;
const RGB0: u8 = 1;
const PLANAR_U8: u8 = 2;
const PLANAR_F32: u8 = 3;

/// Raw view of any [`Pixels`] layout. Tap indices count elements of `unit` bytes.
///
/// `ptr` stays at the start of the buffer. `origin` can exceed the index of a single tap, so it is
/// subtracted from byte offsets with wrapping arithmetic, never from the pointer.
#[derive(Clone, Copy)]
pub(super) struct Source {
    ptr: *const u8,
    len: usize,
    unit: usize,
    /// Bytes from one color plane to the next (0 when the colors are interleaved).
    plane: usize,
    /// Elements to subtract from every index.
    origin: usize,
}

impl Source {
    fn new<T>(data: &[T], plane: usize, origin: usize) -> Self {
        let unit = size_of::<T>();
        Self { ptr: data.as_ptr().cast(), len: size_of_val(data), unit, plane: plane * unit, origin }
    }

    pub(super) fn of(pixels: &Pixels<'_>) -> Self {
        match *pixels {
            Pixels::RgbU8 { data, origin } => Self::new(data, 0, origin),
            Pixels::SparseRgbU8 { data, .. } => Self::new(data, 0, 0),
            Pixels::Rgb0U32 { data } => Self::new(data, 0, 0),
            Pixels::PlanarU8 { data, plane } => Self::new(data, plane, 0),
            Pixels::PlanarF32 { data, plane } => Self::new(data, plane, 0),
        }
    }

    /// Whether 8 bytes can be read at every sample of a side, in every color plane. Only a side that
    /// reaches the last pixels of the buffer fails this, because reads cover a neighbor of zero weight.
    ///
    /// If it holds, then for every tap `t` (its `index` or `next`), scan `a` (likewise) and color `c`,
    /// `(t + a - origin) * unit + c * plane` is in `0..=len - 8`.
    pub(super) fn covers(&self, taps: &[Tap; STEPS + 1], along: &[Tap; ALONG]) -> bool {
        let span = |taps: &[Tap]| {
            taps.iter().fold((usize::MAX, 0), |(lo, hi), t| {
                (lo.min(t.index).min(t.next), hi.max(t.index).max(t.next))
            })
        };
        let ((lo, hi), (along_lo, along_hi)) = (span(taps), span(along));
        // Bytes from the start of the buffer to the end of the last read.
        let end = || {
            let last = hi.checked_add(along_hi)?.checked_sub(self.origin)?;
            last.checked_mul(self.unit)?.checked_add(self.plane.checked_mul(2)?)?.checked_add(8)
        };
        lo.saturating_add(along_lo) >= self.origin && end().is_some_and(|end| end <= self.len)
    }

    /// Byte offset of a tap less the origin. It wraps below zero when the other axis holds part of the
    /// origin, and the sum with that axis' offset is back in bounds.
    #[inline(always)]
    fn offset(&self, index: usize) -> usize {
        index.wrapping_sub(self.origin).wrapping_mul(self.unit)
    }

    /// Pointer to 8 readable bytes.
    ///
    /// # Safety
    /// `offset <= self.len - 8`.
    #[inline(always)]
    unsafe fn at(&self, offset: usize) -> *const u8 {
        debug_assert!(offset.checked_add(8).is_some_and(|end| end <= self.len), "{offset} of {}", self.len);
        // SAFETY: `ptr` is the start of a buffer of `len` bytes and the caller keeps `offset` inside it.
        unsafe { self.ptr.add(offset) }
    }
}

/// Load eight 8-byte pairs and split them into their first and second 32-bit words.
///
/// # Safety
/// `base.wrapping_add(at[i])` must be in `0..=src.len - 8` for every `i`. `base` alone may be outside.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn words8(src: &Source, base: usize, at: &[usize; 8]) -> [__m256; 2] {
    // Pixels are unaligned. `_mm_loadl_epi64` accepts that, while `_mm_loadh_pd` reads an aligned `f64`.
    let two = |a: usize, b: usize| unsafe {
        let low = _mm_loadl_epi64(src.at(base.wrapping_add(at[a])).cast());
        let high = _mm_loadl_epi64(src.at(base.wrapping_add(at[b])).cast());
        _mm_castsi128_ps(_mm_unpacklo_epi64(low, high))
    };
    let a = _mm256_insertf128_ps::<1>(_mm256_castps128_ps256(two(0, 1)), two(4, 5));
    let b = _mm256_insertf128_ps::<1>(_mm256_castps128_ps256(two(2, 3)), two(6, 7));
    [_mm256_shuffle_ps::<0x88>(a, b), _mm256_shuffle_ps::<0xDD>(a, b)]
}

/// A pixel and its right-hand neighbor at eight byte offsets, as `[pixel][color]` in `0..=255`.
///
/// # Safety
/// `base.wrapping_add(at[i]) + c * src.plane` must be in `0..=src.len - 8` for every `i` and color `c`.
/// `base` alone may be outside.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn pairs8<const LAYOUT: u8>(src: &Source, base: usize, at: &[usize; 8]) -> [[__m256; 3]; 2] {
    let byte = |v: __m256i| _mm256_cvtepi32_ps(_mm256_and_si256(v, _mm256_set1_epi32(255)));
    let mut out = [[_mm256_setzero_ps(); 3]; 2];
    match LAYOUT {
        RGB | RGB0 => {
            let [lo, hi] = unsafe { words8(src, base, at) }.map(|v| _mm256_castps_si256(v));
            let next = if LAYOUT == RGB {
                // The second pixel starts at the fourth byte.
                _mm256_or_si256(_mm256_srli_epi32::<24>(lo), _mm256_slli_epi32::<8>(hi))
            } else {
                hi
            };
            for (px, v) in out.iter_mut().zip([lo, next]) {
                *px = [byte(v), byte(_mm256_srli_epi32::<8>(v)), byte(_mm256_srli_epi32::<16>(v))];
            }
        }
        PLANAR_U8 => {
            let [out0, out1] = &mut out;
            for (c, (o0, o1)) in out0.iter_mut().zip(out1.iter_mut()).enumerate() {
                let base = base.wrapping_add(c * src.plane);
                let pair =
                    |i: usize| unsafe { src.at(base.wrapping_add(at[i])).cast::<i16>().read_unaligned() };
                let v = _mm_set_epi16(pair(7), pair(6), pair(5), pair(4), pair(3), pair(2), pair(1), pair(0));
                let v = _mm256_cvtepu16_epi32(v);
                (*o0, *o1) = (byte(v), _mm256_cvtepi32_ps(_mm256_srli_epi32::<8>(v)));
            }
        }
        PLANAR_F32 => {
            // `super::f32_norm_to_u8_f32`: the operand order of max sends NaN to zero, like `as u8`.
            let denorm = |v: __m256| {
                let v = _mm256_add_ps(_mm256_mul_ps(v, _mm256_set1_ps(255.0)), _mm256_set1_ps(0.5));
                let v = _mm256_min_ps(_mm256_max_ps(v, _mm256_setzero_ps()), _mm256_set1_ps(255.0));
                _mm256_cvtepi32_ps(_mm256_cvttps_epi32(v))
            };
            let [out0, out1] = &mut out;
            for (c, (o0, o1)) in out0.iter_mut().zip(out1.iter_mut()).enumerate() {
                let [a, b] = unsafe { words8(src, base.wrapping_add(c * src.plane), at) };
                (*o0, *o1) = (denorm(a), denorm(b));
            }
        }
        _ => unreachable!("unknown pixel layout"),
    }
    out
}

/// `(1 - t) * a + t * b`, in the scalar order.
#[inline]
#[target_feature(enable = "avx2")]
fn lerp(a: __m256, b: __m256, inv: __m256, t: __m256) -> __m256 {
    _mm256_add_ps(_mm256_mul_ps(inv, a), _mm256_mul_ps(t, b))
}

/// Fractions of the scans and their complements.
#[inline]
#[target_feature(enable = "avx2")]
fn weights(along: &[Tap; ALONG]) -> [Scans; 2] {
    let f: [f32; ALONG] = std::array::from_fn(|r| along[r].fraction);
    let t: Scans = [0, 8].map(|r| unsafe { _mm256_loadu_ps(f[r..r + 8].as_ptr()) });
    [t.map(|v| _mm256_sub_ps(_mm256_set1_ps(1.), v)), t]
}

#[inline]
#[target_feature(enable = "avx2")]
fn transpose8(v: [__m256; 8]) -> [__m256; 8] {
    let [a, b, c, d, e, f, g, h] = v;
    let (ab, cd, ef, gh) = (
        [_mm256_unpacklo_ps(a, b), _mm256_unpackhi_ps(a, b)],
        [_mm256_unpacklo_ps(c, d), _mm256_unpackhi_ps(c, d)],
        [_mm256_unpacklo_ps(e, f), _mm256_unpackhi_ps(e, f)],
        [_mm256_unpacklo_ps(g, h), _mm256_unpackhi_ps(g, h)],
    );
    let quad = |x: [__m256; 2], y: [__m256; 2]| {
        [
            _mm256_shuffle_ps::<0x44>(x[0], y[0]),
            _mm256_shuffle_ps::<0xEE>(x[0], y[0]),
            _mm256_shuffle_ps::<0x44>(x[1], y[1]),
            _mm256_shuffle_ps::<0xEE>(x[1], y[1]),
        ]
    };
    let (lo, hi) = (quad(ab, cd), quad(ef, gh));
    let mut out = [_mm256_setzero_ps(); 8];
    for k in 0..4 {
        out[k] = _mm256_permute2f128_ps::<0x20>(lo[k], hi[k]);
        out[k + 4] = _mm256_permute2f128_ps::<0x31>(lo[k], hi[k]);
    }
    out
}

/// Sample one side and reduce it. `raw` and `front` need every scan in turn and are left to
/// [`strip_totals`], which reads `grid`.
///
/// # Safety
/// [`Source::covers`] must hold for `taps` and `along`.
#[target_feature(enable = "avx2")]
unsafe fn strip<const LAYOUT: u8, const AXIS: usize>(
    src: &Source,
    taps: &[Tap; STEPS + 1],
    along: &[Tap; ALONG],
    dx: &[f32; STEPS],
    grid: &mut Grid,
) -> StripStats {
    let zero = _mm256_setzero_ps();
    let blank: Rgb = [[zero; HALVES]; 3];
    let [inv_along, t_along] = weights(along);
    // Byte offsets of both rows of every scan (AXIS 0) or of its left column (AXIS 1).
    let offsets: [[[usize; 8]; HALVES]; 2] = std::array::from_fn(|next| {
        std::array::from_fn(|h| {
            std::array::from_fn(|k| {
                let tap = &along[h * 8 + k];
                (if next == 0 { tap.index } else { tap.next }) * src.unit
            })
        })
    });

    // The last pixels read. Fine taps mostly stay on the same row or column.
    let mut rows = [(usize::MAX, blank); 2];
    let mut column = (usize::MAX, [[[[zero; 3]; 2]; HALVES]; 2]);
    let mut sample = |tap: &Tap| -> Rgb {
        let (inv, t) = (_mm256_set1_ps(1. - tap.fraction), _mm256_set1_ps(tap.fraction));
        let mut out = blank;
        if AXIS == 0 {
            // Scans are rows. Both rows of a scan share this tap's pair of columns.
            if column.0 != tap.index {
                column.0 = tap.index;
                let base = src.offset(tap.index);
                for (row, offsets) in column.1.iter_mut().zip(&offsets) {
                    for (half, at) in row.iter_mut().zip(offsets) {
                        *half = unsafe { pairs8::<LAYOUT>(src, base, at) };
                    }
                }
            }
            let [top, bottom] = &column.1;
            for c in 0..3 {
                for h in 0..HALVES {
                    let a = lerp(top[h][0][c], top[h][1][c], inv, t);
                    let b = lerp(bottom[h][0][c], bottom[h][1][c], inv, t);
                    out[c][h] = lerp(a, b, inv_along[h], t_along[h]);
                }
            }
        } else {
            // Scans are columns. Interpolate a row once and share it between neighboring taps.
            let old = rows;
            for (row, at) in rows.iter_mut().zip([tap.index, tap.next]) {
                if let Some(same) = old.iter().find(|(key, _)| *key == at) {
                    *row = *same;
                    continue;
                }
                row.0 = at;
                let base = src.offset(at);
                for h in 0..HALVES {
                    let [a, b] = unsafe { pairs8::<LAYOUT>(src, base, &offsets[0][h]) };
                    for c in 0..3 {
                        row.1[c][h] = lerp(a[c], b[c], inv_along[h], t_along[h]);
                    }
                }
            }
            for (c, out_c) in out.iter_mut().enumerate() {
                for (h, dst) in out_c.iter_mut().enumerate() {
                    *dst = lerp(rows[0].1[c][h], rows[1].1[c][h], inv, t);
                }
            }
        }
        out
    };

    let mut diff = [[zero; HALVES]; PADDED];
    let mut color = [[zero; HALVES]; PADDED];
    let [mut total, mut best, mut direction] = [[zero; HALVES]; 3];
    let abs = |v| _mm256_andnot_ps(_mm256_set1_ps(-0.0), v);
    let mut p = sample(&taps[0]);
    for j in 0..STEPS {
        let q = sample(&taps[j + 1]);
        let factor = _mm256_set1_ps(dx[j]);
        for h in 0..HALVES {
            let [r, g, b] = [0, 1, 2].map(|c| _mm256_sub_ps(p[c][h], q[c][h]));
            let strength = _mm256_add_ps(_mm256_add_ps(abs(r), abs(g)), abs(b));
            let d = _mm256_mul_ps(_mm256_mul_ps(strength, _mm256_set1_ps(1. / 3.)), factor);
            let luma = _mm256_add_ps(_mm256_add_ps(r, _mm256_mul_ps(g, _mm256_set1_ps(2.))), b);
            let s = _mm256_mul_ps(_mm256_mul_ps(luma, _mm256_set1_ps(0.25)), factor);
            total[h] = _mm256_add_ps(total[h], d);
            best[h] = _mm256_max_ps(d, best[h]);
            direction[h] = _mm256_add_ps(direction[h], s);
            (diff[j][h], color[j][h]) = (d, s);
        }
        p = q;
    }

    // Sums over the scans run in scan order, so give each scan its own vectors.
    let scans = |v: Scans| -> [f32; ALONG] {
        let mut out = [0f32; ALONG];
        for (o, v) in out.as_chunks_mut::<8>().0.iter_mut().zip(v) {
            unsafe { _mm256_storeu_ps(o.as_mut_ptr(), v) };
        }
        out
    };
    let mut stats = StripStats::default();
    for v in scans(total) {
        stats.den += v;
    }
    for v in scans(direction) {
        stats.den2 += v.abs();
    }
    let total = scans(total.map(|v| _mm256_add_ps(v, _mm256_set1_ps(36.))));
    let best = scans(best.map(|v| _mm256_add_ps(v, _mm256_set1_ps(9.))));
    for col in (0..PADDED).step_by(8) {
        let mut acc = [zero; 6];
        let mut last = zero;
        for h in 0..HALVES {
            let part = |m: &[Scans; PADDED]| transpose8(std::array::from_fn(|k| m[col + k][h]));
            let (diff, color) = (part(&diff), part(&color));
            for k in 0..8 {
                let (r, v) = (h * 8 + k, diff[k]);
                unsafe { _mm256_storeu_ps(grid[r][col..col + 8].as_mut_ptr(), v) };
                let norm = _mm256_div_ps(v, _mm256_set1_ps(total[r]));
                let slope = _mm256_div_ps(color[k], _mm256_add_ps(v, _mm256_set1_ps(8.)));
                let peak = _mm256_div_ps(v, _mm256_set1_ps(best[r]));
                let agreement = _mm256_mul_ps(slope, last);
                let terms = [v, norm, _mm256_mul_ps(norm, norm), slope, agreement, peak];
                for (a, t) in acc.iter_mut().zip(terms) {
                    *a = _mm256_add_ps(*a, t);
                }
                last = slope;
            }
        }
        for (row, v) in stats.steps.iter_mut().zip(acc) {
            let mut out = [0f32; 8];
            unsafe { _mm256_storeu_ps(out.as_mut_ptr(), v) };
            let n = (STEPS - col).min(8);
            row[col..col + n].copy_from_slice(&out[..n]);
        }
    }
    stats
}

/// `raw` and `front` are one long dependent sum per side. Run the four sides in parallel lanes.
#[target_feature(enable = "avx2")]
fn strip_totals(grids: &[Grid; 4]) -> [[f32; 4]; 2] {
    let (mut raw, mut front) = (_mm_setzero_ps(), _mm_setzero_ps());
    let [a, b, c, d] = grids;
    for (((a, b), c), d) in a.iter().zip(b).zip(c).zip(d) {
        for j in (0..STEPS).step_by(4) {
            let [a, b, c, d] = [a, b, c, d].map(|scan| unsafe { _mm_loadu_ps(scan[j..j + 4].as_ptr()) });
            let (ab, cd) = (_mm_unpacklo_ps(a, b), _mm_unpacklo_ps(c, d));
            let (ab2, cd2) = (_mm_unpackhi_ps(a, b), _mm_unpackhi_ps(c, d));
            let columns = [
                _mm_movelh_ps(ab, cd),
                _mm_movehl_ps(cd, ab),
                _mm_movelh_ps(ab2, cd2),
                _mm_movehl_ps(cd2, ab2),
            ];
            for (k, v) in columns.into_iter().enumerate() {
                raw = _mm_add_ps(raw, v);
                front = if j + k < STEPS / 2 { _mm_add_ps(front, v) } else { _mm_sub_ps(front, v) };
            }
        }
    }
    [raw, front].map(|v| {
        let mut out = [0f32; 4];
        unsafe { _mm_storeu_ps(out.as_mut_ptr(), v) };
        out
    })
}

/// [`strip_stats_scalar`] of all four sides.
#[target_feature(enable = "avx2")]
pub(super) fn strip_stats_avx2(img: &Canvas<'_>, strips: &Strips) -> [StripStats; 4] {
    #[target_feature(enable = "avx2")]
    fn sides<const LAYOUT: u8>(img: &Canvas<'_>, strips: &Strips) -> [StripStats; 4] {
        let src = Source::of(&img.pixels);
        let mut grids = [[[0f32; PADDED]; ALONG]; 4];
        let mut stats: [StripStats; 4] = Default::default();
        let mut covered = [false; 4];
        for (side, (grid, out)) in grids.iter_mut().zip(&mut stats).enumerate() {
            let (taps, along, dx) = (&strips.taps[side], &strips.along[side % 2], &strips.dx[side % 2]);
            covered[side] = src.covers(taps, along);
            // SAFETY: `strip` runs only if `covers` holds for the same source, taps and scans. Each of
            // its reads is then 8 bytes at an offset in `0..=src.len - 8` from the start of the buffer.
            *out = match (covered[side], side % 2) {
                (false, _) => strip_stats_scalar(img, strips, side),
                (true, 0) => unsafe { strip::<LAYOUT, 0>(&src, taps, along, dx, grid) },
                (true, _) => unsafe { strip::<LAYOUT, 1>(&src, taps, along, dx, grid) },
            };
        }
        let [raw, front] = strip_totals(&grids);
        for (side, s) in stats.iter_mut().enumerate().filter(|&(side, _)| covered[side]) {
            (s.raw, s.front) = (raw[side], front[side]);
        }
        stats
    }
    match img.pixels {
        Pixels::RgbU8 { .. } | Pixels::SparseRgbU8 { .. } => sides::<RGB>(img, strips),
        Pixels::Rgb0U32 { .. } => sides::<RGB0>(img, strips),
        Pixels::PlanarU8 { .. } => sides::<PLANAR_U8>(img, strips),
        Pixels::PlanarF32 { .. } => sides::<PLANAR_F32>(img, strips),
    }
}

#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn load_i8x8_as_f32(ptr: *const i8) -> __m256 {
    let v8 = unsafe { _mm_loadl_epi64(ptr.cast::<__m128i>()) };
    _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v8))
}

/// AVX2+FMA `4 × WIDTH × OUTPUT` `i8 -> f32` GEMM + scale/bias + SiLU for `OUTPUT` divisible by 24.
/// Tiles 24 output columns across all 4 sides simultaneously (12 YMM accumulators, zero stack spills,
/// widening each `i8` weight once across all 4 sides).
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn project_avx2_fma<const WIDTH: usize, const OUTPUT: usize>(
    x: &[[f32; WIDTH]; 4],
    matrix: &[[i8; OUTPUT]; WIDTH],
    scale: &[f32; OUTPUT],
    bias: &[f32; OUTPUT],
) -> [[f32; OUTPUT]; 4] {
    debug_assert!(OUTPUT.is_multiple_of(24));
    let mut y = [[0f32; OUTPUT]; 4];
    let mut j0 = 0usize;
    while j0 < OUTPUT {
        let mut accs = [[_mm256_setzero_ps(); 3]; 4];
        for (k, row) in matrix.iter().enumerate() {
            let rp = unsafe { row.as_ptr().add(j0) };
            let ws = [unsafe { load_i8x8_as_f32(rp) }, unsafe { load_i8x8_as_f32(rp.add(8)) }, unsafe {
                load_i8x8_as_f32(rp.add(16))
            }];
            for side in 0..4 {
                let xv = _mm256_set1_ps(x[side][k]);
                for t in 0..3 {
                    accs[side][t] = _mm256_fmadd_ps(xv, ws[t], accs[side][t]);
                }
            }
        }
        #[inline]
        #[target_feature(enable = "avx2")]
        unsafe fn load3(p: *const f32) -> [__m256; 3] {
            unsafe { [_mm256_loadu_ps(p), _mm256_loadu_ps(p.add(8)), _mm256_loadu_ps(p.add(16))] }
        }
        let (sc, bi) = unsafe { (load3(scale.as_ptr().add(j0)), load3(bias.as_ptr().add(j0))) };
        for (side, cols) in accs.into_iter().enumerate() {
            let dst = unsafe { y[side].as_mut_ptr().add(j0) };
            for (t, acc) in cols.into_iter().enumerate() {
                let act = unsafe { silu8_fma(_mm256_fmadd_ps(acc, sc[t], bi[t])) };
                unsafe { _mm256_storeu_ps(dst.add(t * 8), act) };
            }
        }
        j0 += 24;
    }
    y
}
