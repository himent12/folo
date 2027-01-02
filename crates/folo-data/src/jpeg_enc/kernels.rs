//! AVX2 kernels of the JPEG encoder: RGB to YCbCr, forward DCT and quantization of two blocks at a time.
//!
//! `image` transforms 32-bit values one by one. Every value between its two passes fits in 16 bits, and each output is
//! a sum of products with 16-bit constants before its one rounding, so 16-bit multiply-adds give the same results.
//! A register holds one row of both blocks, a block in each 128-bit lane.

use std::arch::x86_64::*;

/// Bytes in a row of two blocks of pixels.
pub(super) const PAIR_BYTES: usize = 48;

/// Position in the block, row by row, of each coefficient in the order of the scan.
pub(super) const ZIGZAG: [u8; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6, 7,
    14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59, 52, 45, 38, 31, 39,
    46, 53, 60, 61, 54, 47, 55, 62, 63,
];

crate::short_fns!(const fn place(position: usize) -> usize => { let (row, column) = (position / 8, position % 8); match row { 0 => column, 4 => 8 + column, 2 | 6 => 16 + 2 * column + row / 4, 1 | 5 => 32 + 2 * column + row / 4, _ => 48 + 2 * column + row / 4, } } => "Where the transform leaves the coefficient at `position` of a block, counted within the block: rows 0 and 4, then\nrows 2 and 6 interleaved, 1 and 5, 3 and 7.";);

/// The index in [`Coefficients`] of each coefficient of the first block, in the order of the scan.
pub(super) const SLOT: [u8; 64] = {
    let mut slot = [0; 64];
    let mut k = 0;
    while k < 64 {
        let at = place(ZIGZAG[k] as usize);
        slot[k] = (at / 8 * 16 + at % 8) as u8;
        k += 1;
    }
    slot
};

crate::pub_structs! {
    #[doc = "Quantized coefficients of two blocks: eight of the first, eight of the second, and so on. See [`SLOT`].\n\n`repr(C)` keeps the fields in order, so that both arrays of 256 bytes are aligned like the whole."]
    #[derive(Clone, Copy)] #[repr(C, align(32))]
    pub(super) struct Coefficients {
        pub magnitude: [u16; 128], pub bits: [i16; 128] => "The value, less one if it is negative: its low bits are those a JPEG stores.",
        pub nonzero: [u64; 2] => "Which coefficients of each block are not zero, in the order of the scan.",
    }
}

impl Coefficients {
    pub const ZERO: Self = Coefficients { magnitude: [0; 128], bits: [0; 128], nonzero: [0; 2] };

    crate::short_fns!(#[inline(always)] pub fn dc(&self, side: usize) -> i32 => { let bits = i32::from(self.bits[8 * side]); bits - (bits >> 31) } => "The DC value of a block.";);
}

crate::pub_structs! {
    #[doc = "Division by the 64 steps of a quantization table, rounded to the nearest with halves away from zero.\n\n`image` divides the magnitude, at most 1024, in `f32`. `(magnitude + half) * scale * reciprocal >> 21` is the same\nquotient for every step from 1 to 255.\n\n`repr(C)` keeps the fields in order, so that all three arrays of 256 bytes are aligned like the whole."]
    #[derive(Clone, Copy)] #[repr(C, align(32))]
    pub(super) struct Quantizer { half: [u16; 128] => "Steps as [`Coefficients`] is laid out.", scale: [u16; 128], reciprocal: [u16; 128], }
}

crate::impl_default!(Quantizer => { Quantizer { half: [0; 128], scale: [0; 128], reciprocal: [0; 128] } };);

impl Quantizer {
    /// `steps` in the order of the scan.
    pub(super) fn new(steps: &[u8; 64]) -> Self {
        let mut q = Quantizer::default();
        for (&step, &slot) in steps.iter().zip(&SLOT) {
            let step = u32::from(step.max(1));
            // The least factor that makes the reciprocal fit 16 bits.
            let scale = 33u32.div_ceil(step);
            for at in [usize::from(slot), usize::from(slot) + 8] {
                q.half[at] = (step / 2) as u16;
                q.scale[at] = scale as u16;
                q.reciprocal[at] = ((1 << 21) / (step * scale) + 1) as u16;
            }
        }
        q
    }

    /// The magnitudes and [`Coefficients::bits`] of row `i` of 16 transformed values, which are 8 times too large.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn row(&self, i: usize, dct: __m256i) -> [__m256i; 2] {
        // SAFETY: the tables are aligned to 32 bytes and hold 8 rows of 16 words.
        let load = |table: &[u16; 128]| unsafe {
            debug_assert!(i < 8);
            _mm256_load_si256(table.as_ptr().add(16 * i).cast())
        };
        let n = _mm256_add_epi16(_mm256_srli_epi16::<3>(_mm256_abs_epi16(dct)), load(&self.half));
        let n = _mm256_mullo_epi16(n, load(&self.scale));
        let magnitude = _mm256_srli_epi16::<5>(_mm256_mulhi_epu16(n, load(&self.reciprocal)));
        [magnitude, _mm256_xor_si256(magnitude, _mm256_srai_epi16::<15>(dct))]
    }
}

crate::short_fns! {
    #[inline] #[target_feature(enable = "avx2")] fn pair(a: i16, b: i16) -> __m256i => _mm256_set1_epi32(i32::from(a as u16) | i32::from(b) << 16) => "`(a, b)` repeated, for `madd` on interleaved pairs.";
    #[inline] #[target_feature(enable = "avx2")] fn interleave<const SHIFT: i32, const UP: i32>(a: __m256i, b: __m256i) -> __m256i => { const { assert!(SHIFT + UP == 16) }; _mm256_blend_epi16::<0xAA>(_mm256_srli_epi32::<SHIFT>(a), _mm256_slli_epi32::<UP>(b)) } => "Two rows as 32-bit values of which bits `SHIFT..SHIFT + 16` count, to interleaved 16-bit values. `UP` is\n`16 - SHIFT`.";
}

/// Eight rows of eight, interleaved in pairs: rows 0 and 4, 2 and 6, 1 and 5, 3 and 7, each as its first four columns
/// and its last four.
type Halves = [[__m256i; 2]; 4];

/// The columns of `rows`.
#[inline]
#[target_feature(enable = "avx2")]
fn transpose(rows: Halves) -> [__m256i; 8] {
    let [r04, r26, r15, r37] = rows;
    let zip = |a: __m256i, b: __m256i| [_mm256_unpacklo_epi16(a, b), _mm256_unpackhi_epi16(a, b)];
    let ([e01, e23], [e45, e67]) = (zip(r04[0], r26[0]), zip(r04[1], r26[1]));
    let ([o01, o23], [o45, o67]) = (zip(r15[0], r37[0]), zip(r15[1], r37[1]));
    let ([c0, c1], [c2, c3]) = (zip(e01, o01), zip(e23, o23));
    let ([c4, c5], [c6, c7]) = (zip(e45, o45), zip(e67, o67));
    [c0, c1, c2, c3, c4, c5, c6, c7]
}

/// One pass of the 8-point forward DCT of libjpeg's `jfdctint.c` over each column. The first pass (`ROWS`) keeps two
/// more bits of precision, the second drops them. With `NEGATE`, it transforms the negated samples.
///
/// Returns rows 0 and 4 of the result, and rows 2 and 6, 1 and 5, 3 and 7 interleaved as in [`Halves`].
#[inline]
#[target_feature(enable = "avx2")]
fn dct<const ROWS: bool, const NEGATE: bool, const SHIFT: i32, const UP: i32>(
    x: [__m256i; 8],
) -> ([__m256i; 2], [[__m256i; 2]; 3]) {
    let add = |a: __m256i, b: __m256i| _mm256_add_epi16(a, b);
    let sub = |a: __m256i, b: __m256i| if NEGATE { _mm256_sub_epi16(b, a) } else { _mm256_sub_epi16(a, b) };
    let (s0, s1, s2, s3) = (add(x[0], x[7]), add(x[1], x[6]), add(x[2], x[5]), add(x[3], x[4]));
    let (d0, d1, d2, d3) = (sub(x[0], x[7]), sub(x[1], x[6]), sub(x[2], x[5]), sub(x[3], x[4]));
    let (e0, e1, e2, e3) = (add(s0, s3), add(s1, s2), sub(s0, s3), sub(s1, s2));
    let (sum, diff) = (add(e0, e1), sub(e0, e1));
    let r04 = if ROWS {
        let sum = if NEGATE { _mm256_sub_epi16(_mm256_setzero_si256(), sum) } else { sum };
        [_mm256_slli_epi16::<2>(sum), _mm256_slli_epi16::<2>(diff)]
    } else {
        let two = _mm256_set1_epi16(2);
        [_mm256_srai_epi16::<2>(add(sum, two)), _mm256_srai_epi16::<2>(add(diff, two))]
    };
    let zip = |a: __m256i, b: __m256i| [_mm256_unpacklo_epi16(a, b), _mm256_unpackhi_epi16(a, b)];
    let (e23, d01, d23) = (zip(e2, e3), zip(d0, d1), zip(d2, d3));
    // `image` rounds the odd rows of both passes with the constant of the first.
    let (even, odd) = (_mm256_set1_epi32(1 << (SHIFT - 1)), _mm256_set1_epi32(1 << 10));
    let half = |i: usize| {
        let even = |a: i16, b: i16| _mm256_add_epi32(_mm256_madd_epi16(e23[i], pair(a, b)), even);
        let odd = |a: i16, b: i16, c: i16, d: i16| {
            let sum = _mm256_add_epi32(
                _mm256_madd_epi16(d01[i], pair(a, b)),
                _mm256_madd_epi16(d23[i], pair(c, d)),
            );
            _mm256_add_epi32(sum, odd)
        };
        [
            interleave::<SHIFT, UP>(even(10703, 4433), even(4433, -10704)),
            interleave::<SHIFT, UP>(odd(11363, 9633, 6437, 2260), odd(6437, -11362, 2261, 9633)),
            interleave::<SHIFT, UP>(odd(9633, -2259, -11362, -6436), odd(2260, -6436, 9633, -11363)),
        ]
    };
    let ([a26, a15, a37], [b26, b15, b37]) = (half(0), half(1));
    (r04, [[a26, b26], [a15, b15], [a37, b37]])
}

/// Transforms and quantizes the blocks of one component, given by the `samples` of `rows` of both.
#[inline]
#[target_feature(enable = "avx2")]
fn component<const NEGATE: bool>(samples: Halves, quantizer: &Quantizer, out: &mut Coefficients) {
    let ([r0, r4], [r26, r15, r37]) = dct::<true, NEGATE, 11, 5>(transpose(samples));
    let r04 = [_mm256_unpacklo_epi16(r0, r4), _mm256_unpackhi_epi16(r0, r4)];
    let ([c0, c4], [c26, c15, c37]) = dct::<false, false, 15, 1>(transpose([r04, r26, r15, r37]));
    let mut bytes = [_mm256_setzero_si256(); 4];
    let rows = [[c0, c4], c26, c15, c37];
    for (i, (two, bytes)) in rows.into_iter().zip(&mut bytes).enumerate() {
        let [a, b] = [quantizer.row(2 * i, two[0]), quantizer.row(2 * i + 1, two[1])];
        // SAFETY: both arrays are aligned to 32 bytes and hold 8 rows of 16 words, and `i < 4`.
        unsafe {
            let (magnitude, bits) = (out.magnitude.as_mut_ptr(), out.bits.as_mut_ptr());
            for (row, [m, b]) in [(2 * i, a), (2 * i + 1, b)] {
                _mm256_store_si256(magnitude.add(16 * row).cast(), m);
                _mm256_store_si256(bits.add(16 * row).cast(), b);
            }
        }
        *bytes = _mm256_packs_epi16(a[0], b[0]);
    }
    out.nonzero = nonzero(bytes);
}

/// For 16 places of the scan each, the byte that comes from each quarter of a block, or -1 for none.
const PICK: [[[i8; 16]; 4]; 4] = {
    let mut pick = [[[-1; 16]; 4]; 4];
    let mut k = 0;
    while k < 64 {
        let at = place(ZIGZAG[k] as usize);
        pick[k / 16][at / 16][k % 16] = (at % 16) as i8;
        k += 1;
    }
    pick
};

/// Bit `k` of each block's word tells whether its coefficient `k` in the order of the scan is not zero.
#[inline]
#[target_feature(enable = "avx2")]
fn nonzero(quarters: [__m256i; 4]) -> [u64; 2] {
    let mut out = [0u64; 2];
    for (i, picks) in PICK.iter().enumerate() {
        let mut bytes = _mm256_setzero_si256();
        for (quarter, pick) in quarters.iter().zip(picks) {
            // SAFETY: `pick` holds 16 bytes.
            let pick = _mm256_broadcastsi128_si256(unsafe { _mm_loadu_si128(pick.as_ptr().cast()) });
            bytes = _mm256_or_si256(bytes, _mm256_shuffle_epi8(*quarter, pick));
        }
        let zero = _mm256_movemask_epi8(_mm256_cmpeq_epi8(bytes, _mm256_setzero_si256()));
        let some = !zero as u32;
        out[0] |= u64::from(some & 0xFFFF) << (16 * i);
        out[1] |= u64::from(some >> 16) << (16 * i);
    }
    out
}

/// Converts eight rows of 16 RGB pixels, and transforms and quantizes the two blocks of luma and of both chromas.
#[inline]
#[target_feature(enable = "avx2")]
pub(super) fn transform(
    rows: [&[u8; PAIR_BYTES]; 8],
    quantizers: &[Quantizer; 2],
    out: &mut [Coefficients; 3],
) {
    // Bytes of four pixels to `[R, G]` and `[B, G]` words, from a load that starts at the first, or 4 bytes earlier.
    let words = |first: i8, second: i8, from: i8| {
        let b = |k: i8, c: i8| 3 * k + c + from;
        _mm256_broadcastsi128_si256(_mm_setr_epi8(
            b(0, first),
            -1,
            b(0, second),
            -1,
            b(1, first),
            -1,
            b(1, second),
            -1,
            b(2, first),
            -1,
            b(2, second),
            -1,
            b(3, first),
            -1,
            b(3, second),
            -1,
        ))
    };
    let shuffles = [[words(0, 1, 0), words(2, 1, 0)], [words(0, 1, 4), words(2, 1, 4)]];
    // Samples less 128 in the top half of each value. The bottom half keeps the fraction. Chroma comes out negated,
    // which lets its constant 32768 fit in 16 bits.
    let (luma, chroma) = (_mm256_set1_epi32((-128 << 16) + 32767), _mm256_set1_epi32(32768));
    let half = |row: &[u8; PAIR_BYTES], i: usize| {
        // SAFETY: `i < 2`, so the last of the 16-byte loads ends at `8 + 24 + 16`, the length of the row.
        let px = unsafe {
            let p = row.as_ptr().add(8 * i);
            _mm256_inserti128_si256::<1>(
                _mm256_castsi128_si256(_mm_loadu_si128(p.cast())),
                _mm_loadu_si128(p.add(24).cast()),
            )
        };
        let (rg, bg) = (_mm256_shuffle_epi8(px, shuffles[i][0]), _mm256_shuffle_epi8(px, shuffles[i][1]));
        let sum = |a: __m256i, b: __m256i, bias: __m256i| {
            _mm256_add_epi32(_mm256_add_epi32(_mm256_madd_epi16(rg, a), _mm256_madd_epi16(bg, b)), bias)
        };
        [
            sum(pair(19595, 19235), pair(7471, 19234), luma),
            sum(pair(11059, 21709), pair(-32768, 0), chroma),
            sum(pair(-32768, 27439), pair(5329, 0), chroma),
        ]
    };
    let zero = _mm256_setzero_si256();
    let mut samples = [[[zero; 2]; 4]; 3];
    for (pair, (a, b)) in [(0, 4), (2, 6), (1, 5), (3, 7)].into_iter().enumerate() {
        for i in 0..2 {
            let (a, b) = (half(rows[a], i), half(rows[b], i));
            for (c, samples) in samples.iter_mut().enumerate() {
                samples[pair][i] = _mm256_blend_epi16::<0xAA>(_mm256_srli_epi32::<16>(a[c]), b[c]);
            }
        }
    }
    let [y, cb, cr] = out;
    component::<false>(samples[0], &quantizers[0], y);
    component::<true>(samples[1], &quantizers[1], cb);
    component::<true>(samples[2], &quantizers[1], cr);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn integer_quantization_equals_float_rounding() {
        for step in 1..=255u8 {
            let q = Quantizer::new(&[step; 64]);
            // The largest magnitude is 8 times 1024, of a flat black block.
            for from in (-8192..8192i32).step_by(16) {
                let dct: [i16; 16] = std::array::from_fn(|i| (from + i as i32) as i16);
                let (mut magnitude, mut bits) = ([0u16; 16], [0i16; 16]);
                if !crate::simd::has_avx2() {
                    return;
                }
                // SAFETY: AVX2 is there, and the arrays hold 32 bytes.
                unsafe {
                    let [m, b] = q.row(3, _mm256_loadu_si256(dct.as_ptr().cast()));
                    _mm256_storeu_si256(magnitude.as_mut_ptr().cast(), m);
                    _mm256_storeu_si256(bits.as_mut_ptr().cast(), b);
                }
                for i in 0..16 {
                    let want = (f32::from(dct[i] / 8) / f32::from(step)).round() as i32;
                    assert_eq!(i32::from(magnitude[i]), want.abs(), "{} / {step}", dct[i]);
                    assert_eq!(i32::from(bits[i]) + i32::from(bits[i] < 0), want, "{} / {step}", dct[i]);
                }
            }
        }
    }
}
