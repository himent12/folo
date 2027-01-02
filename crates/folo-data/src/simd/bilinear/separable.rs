//! Separable bilinear resampling, horizontal pass first, for warps without rotation, resizes and letterboxes.
//!
//! When every output row reads the same source columns with the same weights, a source row needs interpolating along
//! x only once however many output rows use it, and it can be read where it lies. [`Columns`] holds those columns and
//! turns a source row into exact sums `c0 * (2048 - wx) + c1 * wx`; the `blend_to_*` functions mix two such rows:
//! `((top << 11) + (bot - top) * wy + 2^21) >> 22`. No sum is rounded before that last shift and all fit in 31 bits,
//! so the bytes are those of blending the rows first.
//!
//! A resampled row is stored in blocks of eight pixels, `[R; 8] [G; 8] [B; 8]`, the last block padded.

use super::{ROUND, SHIFT, WBITS, WONE};
use crate::buffers::{ScratchU32, scratch_u32};
use crate::simd::DIV255_LUT;
#[cfg(target_arch = "x86_64")]
use crate::simd::{has_avx2, has_avx2_fma};
use std::ops::Range;

/// Pixels per block.
const LANES: usize = 8;
/// `u32`s per block of a resampled row.
const ROW: usize = 3 * LANES;
/// `u32`s per block of [`Columns::taps`]: 8 weight pairs, 2 x 32 bytes of shuffle control, 8 byte offsets.
const TAPS: usize = 32;
const OFFSETS: usize = 24;
/// Bytes from the start of a pixel's left tap that a kernel may load.
#[cfg(target_arch = "x86_64")]
const LOAD: usize = 16;

crate::pub_structs! {
    /// The source columns and weights of a row of output pixels.
    pub(crate) struct Columns {
        taps: ScratchU32, len: usize,
        #[cfg(target_arch = "x86_64")] descending: bool => "Source columns fall from left to right (a mirrored row).",
        #[cfg(target_arch = "x86_64")] per_load: usize => "Output pixels whose taps one 16-byte load covers: 4, 2 or 1.",
    }
}

impl Columns {
    /// `tap(i)` is the left source column of output pixel `i` and the weight (`0..=2048`) of the column right of it.
    ///
    /// # Panics
    /// If the columns do not run in one direction, or their taps overflow the address space.
    pub(crate) fn new(len: usize, tap: impl Fn(usize) -> (u32, u32)) -> Self {
        let mut taps = scratch_u32(len.div_ceil(LANES).checked_mul(TAPS).expect("resample row overflow"));
        let (mut rises, mut falls, mut span2, mut span4) = (false, false, 0, 0);
        let mut last = None;
        for (b, block) in taps.as_chunks_mut::<TAPS>().0.iter_mut().enumerate() {
            let mut cols = [0u32; LANES];
            for (i, col) in cols.iter_mut().enumerate() {
                let (c, wx) = tap((b * LANES + i).min(len - 1));
                assert!(c < 1 << 30 && wx <= WONE, "resample tap out of range");
                let prev = last.replace(c).unwrap_or(c);
                (rises, falls) = (rises | (c > prev), falls | (c < prev));
                *col = c;
                block[i] = (WONE - wx) | (wx << 16);
                block[OFFSETS + i] = c * 3;
            }
            span2 = cols.as_chunks::<2>().0.iter().map(|p| p[0].abs_diff(p[1])).fold(span2, u32::max);
            span4 = cols.as_chunks::<4>().0.iter().map(|q| q[0].abs_diff(q[3])).fold(span4, u32::max);
        }
        assert!(!(rises && falls), "resample columns change direction");
        let mut this = Columns {
            taps,
            len,
            #[cfg(target_arch = "x86_64")]
            descending: falls,
            #[cfg(target_arch = "x86_64")]
            per_load: if span4 <= 3 {
                4
            } else if span2 <= 3 {
                2
            } else {
                1
            },
        };
        this.plan_shuffles();
        this
    }

    /// Precomputes, per block, how to move the loaded bytes of each pixel's two taps next to each other.
    #[cfg(target_arch = "x86_64")]
    fn plan_shuffles(&mut self) {
        let n = self.per_load;
        for block in self.taps.as_chunks_mut::<TAPS>().0 {
            let mut ctl = [[0x80u8; 32]; 2];
            for i in 0..LANES {
                let group = i / n * n;
                let base = block[OFFSETS + group].min(block[OFFSETS + group + n - 1]);
                let (lane, j, o) = (i / 4 * 16, i % 4, (block[OFFSETS + i] - base) as u8);
                if n == 4 {
                    // One register holds four pixels: `[R pairs, G pairs]` and `[B pairs, 0]`.
                    for (c, at) in [(0, lane + 2 * j), (1, lane + 8 + 2 * j)] {
                        (ctl[0][at], ctl[0][at + 1]) = (o + c, o + c + 3);
                    }
                    (ctl[1][lane + 2 * j], ctl[1][lane + 2 * j + 1]) = (o + 2, o + 5);
                } else {
                    // Two registers hold pixels 0, 1 and 2, 3: `[R pairs, G pairs, B pairs, 0]`. With one pixel per
                    // load, the second of two is loaded eight bytes on.
                    let o = if n == 1 { (j % 2 * 8) as u8 } else { o };
                    for c in 0..3u8 {
                        let at = lane + c as usize * 4 + j % 2 * 2;
                        (ctl[j / 2][at], ctl[j / 2][at + 1]) = (o + c, o + c + 3);
                    }
                }
            }
            for (slot, bytes) in block[LANES..OFFSETS].iter_mut().zip(ctl.as_flattened().as_chunks::<4>().0) {
                *slot = u32::from_le_bytes(*bytes);
            }
        }
    }

    #[cfg(not(target_arch = "x86_64"))]
    fn plan_shuffles(&mut self) {}

    crate::short_fns! {
        #[inline] pub(crate) fn blocks(&self) -> usize => self.len.div_ceil(LANES) => "Blocks of eight output pixels, the last one padded.";
        #[inline] pub(crate) fn row_len(&self) -> usize => self.blocks() * ROW => "`u32`s of a resampled row.";
        #[inline] fn offsets(&self, b: usize) -> (usize, usize) => { let (first, last) = (self.taps[b * TAPS + OFFSETS], self.taps[b * TAPS + TAPS - 1]); (first.min(last) as usize, first.max(last) as usize) } => "Byte offsets, from source column 0, of the leftmost and rightmost left tap of block `b`.";
        #[inline] pub(crate) fn source(&self, b: usize) -> (i64, i64) => { let (lo, hi) = self.offsets(b); ((lo / 3) as i64, (hi / 3) as i64 + 1) } => "First and last source column that block `b` reads.";
    }

    /// Interpolates `blocks` along x from the RGB bytes `src`, which start with source column `first`, into the
    /// resampled row `out`. Columns past its end read as black, so their weight should be 0. `ahead` is how many
    /// bytes further the source row wanted next lies: its cache lines are fetched along the way.
    ///
    /// # Panics
    /// If `blocks` read a column left of `first`, or `out` is not a row of these columns.
    #[inline]
    pub(crate) fn resample(
        &self,
        blocks: Range<usize>,
        src: &[u8],
        first: i64,
        ahead: isize,
        out: &mut [u32],
    ) {
        assert!(blocks.end <= self.blocks() && out.len() == self.row_len(), "resample row bounds");
        if blocks.is_empty() {
            return;
        }
        // Columns run in one direction, so the leftmost is at one of the ends.
        let left = self.source(blocks.start).0.min(self.source(blocks.end - 1).0);
        assert!(left >= first, "resample starts left of its source row");
        #[cfg(target_arch = "x86_64")]
        let Range { start, end } = self.resample_avx2(blocks.clone(), src, first, ahead, out);
        #[cfg(not(target_arch = "x86_64"))]
        let (Range { start, end }, _) = (blocks.start..blocks.start, ahead);
        for rest in [blocks.start..start, end..blocks.end] {
            self.resample_with(rest, out, |col| {
                let at = usize::try_from(col.saturating_sub(first).saturating_mul(3)).ok();
                at.and_then(|at| src.get(at..)?.first_chunk().copied()).unwrap_or([0; 3])
            });
        }
    }

    /// The part of [`Self::resample`] that AVX2 can do: returns the blocks where every load lies in `src`, now done.
    /// No column of `blocks` may be left of `first`.
    #[cfg(target_arch = "x86_64")]
    #[inline]
    fn resample_avx2(
        &self,
        blocks: Range<usize>,
        src: &[u8],
        first: i64,
        ahead: isize,
        out: &mut [u32],
    ) -> Range<usize> {
        let Range { mut start, mut end } = blocks;
        if !has_avx2() {
            return start..start;
        }
        let shift = first.checked_mul(-3).and_then(|shift| isize::try_from(shift).ok());
        let shift = shift.expect("source column overflow");
        // Only the blocks nearest the end of `src` can load past it.
        let fits = |b: usize| {
            let end = self.offsets(b).1.checked_add_signed(shift).and_then(|at| at.checked_add(LOAD));
            end.is_some_and(|end| end <= src.len())
        };
        while start < end && !fits(end - 1) {
            end -= 1;
        }
        while start < end && !fits(start) {
            start += 1;
        }
        if start < end {
            let lo = self.offsets(start).0.min(self.offsets(end - 1).0);
            assert!(lo.checked_add_signed(shift).is_some());
            let (taps, out) = (self.block_taps(start..end), &mut block_rows(out)[start..end]);
            // SAFETY: AVX2 is there. Columns run in one direction, so checking both ends covers every left tap of
            // `start..end`: it lies in `src` with `LOAD` bytes from there.
            unsafe {
                match self.per_load {
                    4 => avx2::resample::<4>(taps, src, shift, self.descending, ahead, out),
                    2 => avx2::resample::<2>(taps, src, shift, self.descending, ahead, out),
                    _ => avx2::resample::<1>(taps, src, shift, self.descending, ahead, out),
                }
            }
        }
        start..end
    }

    /// Interpolates `blocks` along x between the colours `pixel` gives for their source columns.
    #[inline]
    pub(crate) fn resample_with(
        &self,
        blocks: Range<usize>,
        out: &mut [u32],
        pixel: impl Fn(i64) -> [u8; 3],
    ) {
        for (t, o) in self.block_taps(blocks.clone()).iter().zip(&mut block_rows(out)[blocks]) {
            for i in 0..LANES {
                let (w0, w1, col) = (t[i] & 0xffff, t[i] >> 16, (t[OFFSETS + i] / 3) as i64);
                let (left, right) = (pixel(col), pixel(col + 1));
                for c in 0..3 {
                    o[c * LANES + i] = left[c] as u32 * w0 + right[c] as u32 * w1;
                }
            }
        }
    }

    crate::short_fns! {
        #[inline] fn block_taps(&self, blocks: Range<usize>) -> &[[u32; TAPS]] => &self.taps.as_chunks().0[blocks];
        #[inline] pub(crate) fn fill(blocks: Range<usize>, rgb: [u8; 3], out: &mut [u32]) => { for block in &mut block_rows(out)[blocks] { for (lanes, v) in block.as_chunks_mut::<LANES>().0.iter_mut().zip(rgb) { *lanes = [(v as u32) << WBITS; LANES]; } } } => "Writes `blocks` of a row whose source is one flat colour.";
    }
}

crate::short_fns!(#[inline] fn block_rows(row: &mut [u32]) -> &mut [[u32; ROW]] => row.as_chunks_mut().0;);

crate::pub_structs! {
    /// The two resampled rows that the current output row blends, kept while neighbouring output rows reuse them.
    pub(crate) struct RowPair { rows: [ScratchU32; 2], ys: [Option<i64>; 2], }
}

impl RowPair {
    crate::short_fns!(pub(crate) fn new() -> Self => { RowPair { rows: [ScratchU32::empty(), ScratchU32::empty()], ys: [None; 2] } };);

    /// Resampled source rows `y0` and `y1` of `columns`, calling `make` for those not kept from the last call.
    #[inline]
    pub(crate) fn get(
        &mut self,
        columns: &Columns,
        y0: i64,
        y1: i64,
        mut make: impl FnMut(i64, &mut [u32]),
    ) -> (&[u32], &[u32]) {
        if self.ys[0] != Some(y0) && (self.ys[1] == Some(y0) || self.ys[0] == Some(y1)) {
            self.rows.swap(0, 1);
            self.ys.swap(0, 1);
        }
        for (slot, y) in [(0, y0), (1, y1)] {
            if self.ys[slot] != Some(y) && (slot == 0 || y1 != y0) {
                make(y, self.rows[slot].ensure(columns.row_len()));
                self.ys[slot] = Some(y);
            }
        }
        (&self.rows[0], &self.rows[usize::from(y1 != y0)])
    }
}

crate::pub_enums! {
    /// How `blend_to_planar_f32` maps bytes to floats.
    #[derive(Clone, Copy)]
    pub(crate) enum Scale { Mul(f32) => "`v as f32 * s`.", Div255 => "`v as f32 / 255.0`.", }
}

crate::short_fns!(#[inline] fn assert_rows(top: &[u32], bot: &[u32], wy: u32, w: usize) => { let blocks = w.div_ceil(LANES); assert!(top.len() / ROW >= blocks && bot.len() / ROW >= blocks && wy <= WONE, "blend row bounds"); };);

/// Calls `write` with every pixel of the blend of `top` and `bot`.
#[inline]
pub(crate) fn blend_scalar(
    top: &[u32],
    bot: &[u32],
    wy: u32,
    w: usize,
    mut write: impl FnMut(usize, [u8; 3]),
) {
    let rows = top.as_chunks::<ROW>().0.iter().zip(bot.as_chunks::<ROW>().0);
    for (b, (t, u)) in rows.take(w.div_ceil(LANES)).enumerate() {
        let mut v = [0u8; ROW];
        for i in 0..ROW {
            v[i] = ((t[i] * (WONE - wy) + u[i] * wy + ROUND) >> SHIFT) as u8;
        }
        for i in 0..LANES.min(w - b * LANES) {
            write(b * LANES + i, [v[i], v[LANES + i], v[2 * LANES + i]]);
        }
    }
}

/// Blends resampled rows `top` and `bot` (weight `wy` in `0..=2048` on `bot`) into planar `u8`.
#[inline]
pub(crate) fn blend_to_planar_u8(
    top: &[u32],
    bot: &[u32],
    wy: u32,
    r: &mut [u8],
    g: &mut [u8],
    b: &mut [u8],
) {
    let w = r.len();
    assert!(g.len() == w && b.len() == w);
    assert_rows(top, bot, wy, w);
    #[cfg(target_arch = "x86_64")]
    if has_avx2() {
        // SAFETY: AVX2 is there and the lengths were checked.
        unsafe { avx2::to_planar_u8(top, bot, wy, r, g, b) };
        return;
    }
    blend_scalar(top, bot, wy, w, |x, px| (r[x], g[x], b[x]) = (px[0], px[1], px[2]));
}

/// Blends resampled rows into planar `f32`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn blend_to_planar_f32(
    top: &[u32],
    bot: &[u32],
    wy: u32,
    scale: Scale,
    r: &mut [f32],
    g: &mut [f32],
    b: &mut [f32],
) {
    let w = r.len();
    assert!(g.len() == w && b.len() == w);
    assert_rows(top, bot, wy, w);
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        // SAFETY: AVX2 and FMA are there and the lengths were checked.
        unsafe {
            match scale {
                Scale::Mul(s) => avx2::to_planar_f32::<false>(top, bot, wy, s, r, g, b),
                Scale::Div255 => avx2::to_planar_f32::<true>(top, bot, wy, 0.0, r, g, b),
            }
        }
        return;
    }
    blend_scalar(top, bot, wy, w, |x, px| {
        (r[x], g[x], b[x]) = match scale {
            Scale::Mul(s) => (px[0] as f32 * s, px[1] as f32 * s, px[2] as f32 * s),
            Scale::Div255 => {
                (DIV255_LUT[px[0] as usize], DIV255_LUT[px[1] as usize], DIV255_LUT[px[2] as usize])
            }
        }
    });
}

/// Blends resampled rows into interleaved RGB.
#[inline]
pub(crate) fn blend_to_rgb(top: &[u32], bot: &[u32], wy: u32, out: &mut [u8]) {
    let w = out.len() / 3;
    assert_eq!(out.len(), w * 3);
    assert_rows(top, bot, wy, w);
    #[cfg(target_arch = "x86_64")]
    if has_avx2() {
        // SAFETY: AVX2 is there and the lengths were checked.
        unsafe { avx2::to_rgb(top, bot, wy, out) };
        return;
    }
    let out = out.as_chunks_mut::<3>().0;
    blend_scalar(top, bot, wy, w, |x, px| out[x] = px);
}

/// Blends resampled rows into packed `[R, G, B, 0]` words.
#[inline]
pub(crate) fn blend_to_rgb0_u32(top: &[u32], bot: &[u32], wy: u32, out: &mut [u32]) {
    assert_rows(top, bot, wy, out.len());
    #[cfg(target_arch = "x86_64")]
    if has_avx2() {
        // SAFETY: AVX2 is there and the lengths were checked.
        unsafe { avx2::to_rgb0_u32(top, bot, wy, out) };
        return;
    }
    blend_scalar(top, bot, wy, out.len(), |x, [r, g, b]| out[x] = u32::from_le_bytes([r, g, b, 0]));
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::*;
    use crate::simd::bilinear::load_two;
    use crate::simd::{INV255_HI, INV255_LO, div255_8_avx2_fma, mask_rgb0_to_rgb};
    use std::arch::x86_64::*;

    /// # Safety
    /// Needs AVX2. For every left tap of `taps`, `offset + shift` must be in `0..=src.len() - LOAD`.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn resample<const PER_LOAD: usize>(
        taps: &[[u32; TAPS]],
        src: &[u8],
        shift: isize,
        descending: bool,
        ahead: isize,
        out: &mut [[u32; ROW]],
    ) {
        let (sp, zero) = (src.as_ptr().wrapping_offset(shift), _mm256_setzero_si256());
        // The pixel of each group whose taps start leftmost.
        let k = if descending { PER_LOAD - 1 } else { 0 };
        for (t, o) in taps.iter().zip(out) {
            let at = |i: usize| sp.wrapping_add(t[OFFSETS + i] as usize);
            // One line per 64 source bytes: a block spans at most 27, 87 or, with a pixel per load, any number.
            for i in (0..LANES).step_by(if PER_LOAD == 4 { LANES } else { PER_LOAD * 2 }) {
                _mm_prefetch::<_MM_HINT_T0>(at(i).wrapping_offset(ahead) as *const i8);
            }
            // SAFETY: `t` and `o` are whole blocks, and the caller vouches for `LOAD` bytes at every left tap.
            unsafe {
                let tap = |i: usize| _mm256_loadu_si256(t.as_ptr().add(i * LANES) as *const __m256i);
                let (w, c0, c1) = (tap(0), tap(1), tap(2));
                let load = |i: usize| {
                    let lane = |i: usize| {
                        if PER_LOAD == 1 {
                            load_two(at(i), at(i + 1))
                        } else {
                            _mm_loadu_si128(at(i) as *const __m128i)
                        }
                    };
                    _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(lane(i)), lane(i + 4))
                };
                let (rg, b) = if PER_LOAD == 4 {
                    let px = load(k);
                    (_mm256_shuffle_epi8(px, c0), _mm256_shuffle_epi8(px, c1))
                } else {
                    let (p, q) = (_mm256_shuffle_epi8(load(k), c0), _mm256_shuffle_epi8(load(2 + k), c1));
                    (_mm256_unpacklo_epi32(p, q), _mm256_unpackhi_epi32(p, q))
                };
                let sums = [
                    _mm256_madd_epi16(_mm256_unpacklo_epi8(rg, zero), w),
                    _mm256_madd_epi16(_mm256_unpackhi_epi8(rg, zero), w),
                    _mm256_madd_epi16(_mm256_unpacklo_epi8(b, zero), w),
                ];
                for (c, v) in sums.into_iter().enumerate() {
                    _mm256_storeu_si256(o.as_mut_ptr().add(c * LANES) as *mut __m256i, v);
                }
            }
        }
    }

    /// Blends channel `c` of block `b` into eight `i32`s in `0..=255`.
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn blend(top: *const u32, bot: *const u32, b: usize, c: usize, wy: __m256i) -> __m256i {
        let at = b * ROW + c * LANES;
        // SAFETY: the caller passes a block inside both rows.
        let (t, u) = unsafe {
            (
                _mm256_loadu_si256(top.add(at) as *const __m256i),
                _mm256_loadu_si256(bot.add(at) as *const __m256i),
            )
        };
        let round = _mm256_set1_epi32(ROUND as i32);
        _mm256_srli_epi32::<{ SHIFT as i32 }>(_mm256_add_epi32(
            _mm256_add_epi32(_mm256_slli_epi32::<{ WBITS as i32 }>(t), round),
            _mm256_mullo_epi32(_mm256_sub_epi32(u, t), wy),
        ))
    }

    /// # Safety
    /// Needs AVX2. `top` and `bot` must hold `r.len()` pixels in whole blocks, and `g` and `b` as many as `r`.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn to_planar_u8(
        top: &[u32],
        bot: &[u32],
        wy: u32,
        r: &mut [u8],
        g: &mut [u8],
        b: &mut [u8],
    ) {
        let (w, tp, bp, wy) = (r.len(), top.as_ptr(), bot.as_ptr(), _mm256_set1_epi32(wy as i32));
        let order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
        for (c, out) in [r, g, b].into_iter().enumerate() {
            let mut x = 0;
            while x < w {
                let left = w - x;
                // SAFETY: only blocks that hold a pixel below `w` are read, and 32 bytes are stored only when left.
                unsafe {
                    let quarter = |i: usize| {
                        if i * LANES < left {
                            blend(tp, bp, x / LANES + i, c, wy)
                        } else {
                            _mm256_setzero_si256()
                        }
                    };
                    let lo = _mm256_packs_epi32(quarter(0), quarter(1));
                    let hi = _mm256_packs_epi32(quarter(2), quarter(3));
                    let v = _mm256_permutevar8x32_epi32(_mm256_packus_epi16(lo, hi), order);
                    if left >= 32 {
                        _mm256_storeu_si256(out.as_mut_ptr().add(x) as *mut __m256i, v);
                    } else {
                        let mut tail = [0u8; 32];
                        _mm256_storeu_si256(tail.as_mut_ptr() as *mut __m256i, v);
                        out[x..].copy_from_slice(&tail[..left]);
                    }
                }
                x += 32;
            }
        }
    }

    /// # Safety
    /// Needs AVX2 and FMA. `top` and `bot` must hold `r.len()` pixels in whole blocks, and `g` and `b` as many as `r`.
    #[target_feature(enable = "avx2", enable = "fma")]
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn to_planar_f32<const DIV255: bool>(
        top: &[u32],
        bot: &[u32],
        wy: u32,
        scale: f32,
        r: &mut [f32],
        g: &mut [f32],
        b: &mut [f32],
    ) {
        let (tp, bp, wy) = (top.as_ptr(), bot.as_ptr(), _mm256_set1_epi32(wy as i32));
        let (hi, lo, mul) = (_mm256_set1_ps(INV255_HI), _mm256_set1_ps(INV255_LO), _mm256_set1_ps(scale));
        for (c, out) in [r, g, b].into_iter().enumerate() {
            for (block, out) in out.chunks_mut(LANES).enumerate() {
                // SAFETY: the block holds a pixel below `w`, and eight floats are stored only where there are eight.
                unsafe {
                    let f = _mm256_cvtepi32_ps(blend(tp, bp, block, c, wy));
                    let v = if DIV255 { div255_8_avx2_fma(f, hi, lo) } else { _mm256_mul_ps(f, mul) };
                    if out.len() == LANES {
                        _mm256_storeu_ps(out.as_mut_ptr(), v);
                    } else {
                        let mut tail = [0f32; LANES];
                        _mm256_storeu_ps(tail.as_mut_ptr(), v);
                        out.copy_from_slice(&tail[..out.len()]);
                    }
                }
            }
        }
    }

    /// Blends block `b` into eight `[R, G, B, 0]` words.
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn blend_rgb0(top: *const u32, bot: *const u32, b: usize, wy: __m256i) -> __m256i {
        // SAFETY: the caller passes a block inside both rows.
        unsafe {
            let (r, g, b) = (blend(top, bot, b, 0, wy), blend(top, bot, b, 1, wy), blend(top, bot, b, 2, wy));
            _mm256_or_si256(r, _mm256_or_si256(_mm256_slli_epi32::<8>(g), _mm256_slli_epi32::<16>(b)))
        }
    }

    /// # Safety
    /// Needs AVX2. `top` and `bot` must hold `out.len() / 3` pixels in whole blocks.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn to_rgb(top: &[u32], bot: &[u32], wy: u32, out: &mut [u8]) {
        let (tp, bp, wy) = (top.as_ptr(), bot.as_ptr(), _mm256_set1_epi32(wy as i32));
        let pack = _mm256_broadcastsi128_si256(unsafe { mask_rgb0_to_rgb() });
        // Eight pixels are 24 bytes, but the second store ends four bytes further on.
        let store = |block: usize, dp: *mut u8| {
            // SAFETY: the caller passes a block that holds a pixel of `out`, and 28 writable bytes.
            unsafe {
                let v = _mm256_shuffle_epi8(blend_rgb0(tp, bp, block, wy), pack);
                _mm_storeu_si128(dp as *mut __m128i, _mm256_castsi256_si128(v));
                _mm_storeu_si128(dp.add(12) as *mut __m128i, _mm256_extracti128_si256::<1>(v));
            }
        };
        let (mut block, mut at) = (0, 0);
        while at + 28 <= out.len() {
            store(block, out[at..].as_mut_ptr());
            (block, at) = (block + 1, at + 3 * LANES);
        }
        for rest in out[at..].chunks_mut(3 * LANES) {
            let mut tail = [0u8; 28];
            store(block, tail.as_mut_ptr());
            rest.copy_from_slice(&tail[..rest.len()]);
            block += 1;
        }
    }

    /// # Safety
    /// Needs AVX2. `top` and `bot` must hold `out.len()` pixels in whole blocks.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn to_rgb0_u32(top: &[u32], bot: &[u32], wy: u32, out: &mut [u32]) {
        let (tp, bp, wy) = (top.as_ptr(), bot.as_ptr(), _mm256_set1_epi32(wy as i32));
        for (block, out) in out.chunks_mut(LANES).enumerate() {
            // SAFETY: the block holds a pixel of `out`, and eight words are stored only where there are eight.
            unsafe {
                let v = blend_rgb0(tp, bp, block, wy);
                if out.len() == LANES {
                    _mm256_storeu_si256(out.as_mut_ptr() as *mut __m256i, v);
                } else {
                    let mut tail = [0u32; LANES];
                    _mm256_storeu_si256(tail.as_mut_ptr() as *mut __m256i, v);
                    out.copy_from_slice(&tail[..out.len()]);
                }
            }
        }
    }
}
