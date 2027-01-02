//! AVX2 pixel kernels of the JPEG decoder: IDCT, triangle upsampling and YCbCr → RGB.
//!
//! Each computes exactly what `zune-jpeg` computes, in a cheaper form. Its IDCT multiplies 32-bit lanes; the same
//! linear combinations are taken here with 16-bit multiply-adds, which is exact as long as the first pass's output
//! fits in 16 bits. [`idct`] checks that and leaves the few other blocks to [`idct_wide`].

use super::huffman::{Block, Read};
use std::arch::x86_64::*;

/// Largest sum of magnitudes in a coefficient column for which the first pass stays within `i16`: its output is at
/// most `5683 / 1024` times that sum.
const MAX_COLUMN: i16 = 5900;

crate::short_fns! {
    #[inline] #[target_feature(enable = "avx2")] fn pair(a: i16, b: i16) -> __m256i => _mm256_set1_epi32(i32::from(a as u16) | i32::from(b) << 16) => "`(a, b)` repeated, for `madd` on interleaved pairs.";
    #[inline] #[target_feature(enable = "avx2")] fn interleave_halves() -> __m256i => _mm256_broadcastsi128_si256(_mm_setr_epi8(0, 1, 8, 9, 2, 3, 10, 11, 4, 5, 12, 13, 6, 7, 14, 15)) => "Shuffle that interleaves the two halves of each 128-bit lane by 16-bit words.";
}

/// One 1-D IDCT over eight columns, then a transpose. Input and output rows are paired `[0|4], [1|5], [2|6], [3|7]`.
/// With `SPARSE`, rows 4 to 7 are zero.
#[inline]
#[target_feature(enable = "avx2")]
fn idct_pass<const SPARSE: bool, const SHIFT: i32>(rows: [__m256i; 4], round: i32) -> [__m256i; 4] {
    let mix = interleave_halves();
    let round = _mm256_set1_epi32(round);
    // `[x|y]` with 8 columns each → x and y interleaved, columns 0-3 in the low lane.
    let zip = |v: __m256i| _mm256_shuffle_epi8(_mm256_permute4x64_epi64::<0xD8>(v), mix);
    let add = |a: __m256i, b: __m256i| _mm256_add_epi32(a, b);
    let sub = |a: __m256i, b: __m256i| _mm256_sub_epi32(a, b);
    let (even, odd) = if SPARSE {
        let r02 = zip(_mm256_permute2x128_si256::<0x20>(rows[0], rows[2]));
        let r13 = zip(_mm256_permute2x128_si256::<0x20>(rows[1], rows[3]));
        let e = |b: i16| add(_mm256_madd_epi16(r02, pair(4096, b)), round);
        let o = |a: i16, b: i16| _mm256_madd_epi16(r13, pair(a, b));
        (
            [e(5352), e(2217), e(-2217), e(-5352)],
            [o(5683, 4816), o(4816, -1129), o(3219, -5681), o(1131, -3218)],
        )
    } else {
        let [r04, r15, r26, r37] = [zip(rows[0]), zip(rows[1]), zip(rows[2]), zip(rows[3])];
        let sum = add(_mm256_madd_epi16(r04, pair(4096, 4096)), round);
        let diff = add(_mm256_madd_epi16(r04, pair(4096, -4096)), round);
        let outer = _mm256_madd_epi16(r26, pair(5352, 2217));
        let inner = _mm256_madd_epi16(r26, pair(2217, -5350));
        let o = |a: i16, b: i16, c: i16, d: i16| {
            add(_mm256_madd_epi16(r15, pair(a, b)), _mm256_madd_epi16(r37, pair(c, d)))
        };
        (
            [add(sum, outer), add(diff, inner), sub(diff, inner), sub(sum, outer)],
            [
                o(5683, 3219, 4816, 1131),
                o(4816, -5681, -1129, -3218),
                o(3219, 1132, -5681, 4816),
                o(1131, 4816, -3218, -5680),
            ],
        )
    };
    let up = |i: usize| _mm256_srai_epi32::<SHIFT>(add(even[i], odd[i]));
    let down = |i: usize| _mm256_srai_epi32::<SHIFT>(sub(even[i], odd[i]));
    // Output rows (0,1), (2,3), (4,5), (6,7), columns 0-3 in the low lane.
    let halves = [
        _mm256_packs_epi32(up(0), up(1)),
        _mm256_packs_epi32(up(2), up(3)),
        _mm256_packs_epi32(down(3), down(2)),
        _mm256_packs_epi32(down(1), down(0)),
    ];
    let [a, b, c, d] = [
        _mm256_shuffle_epi8(halves[0], mix),
        _mm256_shuffle_epi8(halves[1], mix),
        _mm256_shuffle_epi8(halves[2], mix),
        _mm256_shuffle_epi8(halves[3], mix),
    ];
    let (top02, top13) = (_mm256_unpacklo_epi32(a, b), _mm256_unpackhi_epi32(a, b));
    let (low02, low13) = (_mm256_unpacklo_epi32(c, d), _mm256_unpackhi_epi32(c, d));
    [
        _mm256_unpacklo_epi64(top02, low02),
        _mm256_unpackhi_epi64(top02, low02),
        _mm256_unpacklo_epi64(top13, low13),
        _mm256_unpackhi_epi64(top13, low13),
    ]
}

/// Rounding of the first pass (`>> 10`), and of the second (`>> 17`) with the +128 level shift.
const ROUND_ROWS: i32 = 512;
const ROUND_COLUMNS: i32 = 512 + 65536 + (128 << 17);

/// Dequantises and inverse-transforms a block into the 8x8 pixels at `out[at..]`, `stride` apart. An AC value of
/// fewer than 8 bits times any step fits in `i16`; `read.large` must be set when the products of longer ones may not.
#[inline]
#[target_feature(enable = "avx2")]
pub(super) fn idct(
    coefs: &Block,
    dc: i32,
    steps: &Block,
    read: Read,
    out: &mut [u8],
    at: usize,
    stride: usize,
) {
    let dc = dc.wrapping_mul(i32::from(steps.0[0]));
    let out = &mut out[at..at + 7 * stride + 8];
    if read.len <= 1 {
        return fill(dc, out, stride);
    }
    if read.large || i32::from(dc as i16) != dc {
        return idct_wide(coefs, dc, steps, read.len, out, stride);
    }
    let load = |i: usize| {
        // SAFETY: `i < 4`, and both blocks hold 4 x 16 aligned words.
        let (c, q) = unsafe {
            (
                _mm256_load_si256(coefs.0.as_ptr().add(i * 16).cast()),
                _mm256_load_si256(steps.0.as_ptr().add(i * 16).cast()),
            )
        };
        _mm256_mullo_epi16(c, q)
    };
    let mut rows = [load(0), load(1), load(2), load(3)];
    // `coefs` has no DC value of its own.
    rows[0] = _mm256_or_si256(rows[0], _mm256_zextsi128_si256(_mm_cvtsi32_si128(dc & 0xFFFF)));
    let [a, b, c, d] = [
        _mm256_abs_epi16(rows[0]),
        _mm256_abs_epi16(rows[1]),
        _mm256_abs_epi16(rows[2]),
        _mm256_abs_epi16(rows[3]),
    ];
    let sums = _mm256_adds_epi16(_mm256_adds_epi16(a, b), _mm256_adds_epi16(c, d));
    let columns = _mm_adds_epi16(_mm256_castsi256_si128(sums), _mm256_extracti128_si256::<1>(sums));
    // `abs` leaves i16::MIN negative, which only a DC value can reach.
    let high = _mm_cmpgt_epi16(columns, _mm_set1_epi16(MAX_COLUMN));
    if _mm_movemask_epi8(high) != 0 || dc == i32::from(i16::MIN) {
        return idct_wide(coefs, dc, steps, read.len, out, stride);
    }
    let [r04, r15, r26, r37] = if read.len <= 10 {
        idct_pass::<true, 17>(idct_pass::<true, 10>(rows, ROUND_ROWS), ROUND_COLUMNS)
    } else {
        idct_pass::<false, 17>(idct_pass::<false, 10>(rows, ROUND_ROWS), ROUND_COLUMNS)
    };
    let (r0145, r2367) = (_mm256_packus_epi16(r04, r15), _mm256_packus_epi16(r26, r37));
    let (r01, r45) = (_mm256_castsi256_si128(r0145), _mm256_extracti128_si256::<1>(r0145));
    let (r23, r67) = (_mm256_castsi256_si128(r2367), _mm256_extracti128_si256::<1>(r2367));
    let p = out.as_mut_ptr();
    // SAFETY: `out` holds `7 * stride + 8` bytes, so each of the eight 8-byte stores is inside it.
    unsafe {
        for (i, two) in [r01, r23, r45, r67].into_iter().enumerate() {
            _mm_storel_epi64(p.add(2 * i * stride).cast(), two);
            _mm_storel_epi64(p.add((2 * i + 1) * stride).cast(), _mm_unpackhi_epi64(two, two));
        }
    }
}

crate::short_fns!(#[inline] fn fill(dc: i32, out: &mut [u8], stride: usize) => { let v = (dc.wrapping_add(4 + 1024) >> 3).clamp(0, 255) as u8; for y in 0..8 { out[y * stride..y * stride + 8].fill(v); } } => "A block whose only coefficient is the dequantised `dc`.";);

/// The reference IDCT in wrapping 32-bit arithmetic, for blocks whose values do not fit [`idct`]'s 16-bit form.
#[cold]
#[inline(never)]
fn idct_wide(coefs: &Block, dc: i32, steps: &Block, len: usize, out: &mut [u8], stride: usize) {
    let mut v = [0i32; 64];
    for (i, (&c, &q)) in coefs.0.iter().zip(&steps.0).enumerate() {
        // Stored rows are 0 4 1 5 2 6 3 7.
        let row = (i / 16) + 4 * (i / 8 % 2);
        v[row * 8 + i % 8] = i32::from(c) * i32::from(q);
    }
    v[0] = dc;
    if len > 10 && v[1..].iter().all(|&c| c == 0) {
        return fill(dc, out, stride);
    }
    let pass = |r: [i32; 8], round: i32, shift: u32| -> [i32; 8] {
        let dot = |terms: &[(i32, i32)]| {
            terms.iter().fold(0i32, |sum, &(x, k)| sum.wrapping_add(x.wrapping_mul(k)))
        };
        let (sum, diff) = (
            r[0].wrapping_add(r[4]).wrapping_shl(12).wrapping_add(round),
            r[0].wrapping_sub(r[4]).wrapping_shl(12).wrapping_add(round),
        );
        let (outer, inner) = (dot(&[(r[2], 5352), (r[6], 2217)]), dot(&[(r[2], 2217), (r[6], -5350)]));
        let even = [
            sum.wrapping_add(outer),
            diff.wrapping_add(inner),
            diff.wrapping_sub(inner),
            sum.wrapping_sub(outer),
        ];
        let odd = [
            dot(&[(r[1], 5683), (r[3], 4816), (r[5], 3219), (r[7], 1131)]),
            dot(&[(r[1], 4816), (r[3], -1129), (r[5], -5681), (r[7], -3218)]),
            dot(&[(r[1], 3219), (r[3], -5681), (r[5], 1132), (r[7], 4816)]),
            dot(&[(r[1], 1131), (r[3], -3218), (r[5], 4816), (r[7], -5680)]),
        ];
        std::array::from_fn(|i| {
            if i < 4 {
                even[i].wrapping_add(odd[i]) >> shift
            } else {
                even[7 - i].wrapping_sub(odd[7 - i]) >> shift
            }
        })
    };
    for x in 0..8 {
        let column = pass(std::array::from_fn(|y| v[y * 8 + x]), ROUND_ROWS, 10);
        (0..8).for_each(|y| v[y * 8 + x] = column[y]);
    }
    for y in 0..8 {
        let row = pass(std::array::from_fn(|x| v[y * 8 + x]), ROUND_COLUMNS, 17);
        for (o, p) in out[y * stride..y * stride + 8].iter_mut().zip(row) {
            *o = p.clamp(0, 255) as u8;
        }
    }
}

crate::short_fns! {
    #[inline] #[target_feature(enable = "avx2")] fn triangle(near: __m256i, far: __m256i) -> __m256i => { let (weights, two) = (_mm256_set1_epi16(0x0103), _mm256_set1_epi16(2)); let blend = |v: __m256i| _mm256_srli_epi16::<2>(_mm256_add_epi16(_mm256_maddubs_epi16(v, weights), two)); _mm256_packus_epi16(blend(_mm256_unpacklo_epi8(near, far)), blend(_mm256_unpackhi_epi8(near, far))) } => "`(3 * near + far + 2) / 4`.";
    #[inline] fn triangle_px(near: u8, far: u8) -> u8 => ((3 * u16::from(near) + u16::from(far) + 2) >> 2) as u8;
    #[inline(always)] fn steps32(from: usize, to: usize) -> impl Iterator<Item = usize> => { debug_assert!(to - from >= 32); (from..to - 31).step_by(32).chain((!(to - from).is_multiple_of(32)).then_some(to - 32)) } => "Starts of 32-wide steps covering `from..to`, the last one moved back to end at `to`. Needs `to - from >= 32`.";
}

/// The row between chroma row `near` and its neighbour `far`, closer to `near`.
#[inline]
#[target_feature(enable = "avx2")]
pub(super) fn upsample_v(near: &[u8], far: &[u8], out: &mut [u8]) {
    let n = out.len();
    assert!(near.len() == n && far.len() == n);
    if n < 32 {
        near.iter().zip(far).zip(out).for_each(|((&a, &b), o)| *o = triangle_px(a, b));
        return;
    }
    for x in steps32(0, n) {
        // SAFETY: `x + 32 <= n`, the length of all three slices.
        unsafe {
            let near = _mm256_loadu_si256(near.as_ptr().add(x).cast());
            let far = _mm256_loadu_si256(far.as_ptr().add(x).cast());
            _mm256_storeu_si256(out.as_mut_ptr().add(x).cast(), triangle(near, far));
        }
    }
}

/// Doubles a chroma row's width; its first and last values repeat at the edges.
#[inline]
#[target_feature(enable = "avx2")]
pub(super) fn upsample_h(row: &[u8], out: &mut [u8]) {
    let n = row.len();
    assert!(n >= 2 && out.len() == 2 * n);
    (out[0], out[2 * n - 1]) = (row[0], row[n - 1]);
    out[1] = triangle_px(row[0], row[1]);
    out[2 * n - 2] = triangle_px(row[n - 1], row[n - 2]);
    if n < 34 {
        for x in 1..n - 1 {
            (out[2 * x], out[2 * x + 1]) = (triangle_px(row[x], row[x - 1]), triangle_px(row[x], row[x + 1]));
        }
        return;
    }
    for x in steps32(1, n - 1) {
        // SAFETY: `1 <= x` and `x + 33 <= n`, so the loads stay in `row`; `2 * x + 64 <= 2 * n`.
        unsafe {
            let load = |at: usize| _mm256_loadu_si256(row.as_ptr().add(at).cast());
            let (left, right) = (triangle(load(x), load(x - 1)), triangle(load(x), load(x + 1)));
            let (lo, hi) = (_mm256_unpacklo_epi8(left, right), _mm256_unpackhi_epi8(left, right));
            let p = out.as_mut_ptr().add(2 * x);
            _mm256_storeu_si256(p.cast(), _mm256_permute2x128_si256::<0x20>(lo, hi));
            _mm256_storeu_si256(p.add(32).cast(), _mm256_permute2x128_si256::<0x31>(lo, hi));
        }
    }
}

/// Full-range BT.601 in 14-bit fixed point. `out` takes `3 * y.len()` bytes.
#[inline]
#[target_feature(enable = "avx2")]
pub(super) fn ycc_to_rgb(y: &[u8], cb: &[u8], cr: &[u8], out: &mut [u8]) {
    let n = y.len();
    assert!(cb.len() == n && cr.len() == n && out.len() == 3 * n);
    if n < 32 {
        for (((&y, &cb), &cr), px) in y.iter().zip(cb).zip(cr).zip(out.as_chunks_mut::<3>().0) {
            let (y, cb, cr) = (i32::from(y) * 16384 + 8191, i32::from(cb) - 128, i32::from(cr) - 128);
            *px = [y + 22970 * cr, y - 11700 * cr - 5638 * cb, y + 29032 * cb]
                .map(|v| (v >> 14).clamp(0, 255) as u8);
        }
        return;
    }
    let (zero, bias, round) = (_mm256_setzero_si256(), _mm256_set1_epi16(128), _mm256_set1_epi32(8191));
    let (red, blue, green) = (_mm256_set1_epi16(22970), _mm256_set1_epi16(29032), pair(-11700, -5638));
    // Sixteen pixels of 16-bit samples to unclamped R, G, B. `y << 14` is a multiple of the divisor, so the chroma
    // terms round alone. `mulhrs` rounds halves up and the reference down; no chroma value yields a half.
    let convert = |y: __m256i, cb: __m256i, cr: __m256i| {
        let (cb, cr) = (_mm256_sub_epi16(cb, bias), _mm256_sub_epi16(cr, bias));
        let g =
            |crcb: __m256i| _mm256_srai_epi32::<14>(_mm256_add_epi32(_mm256_madd_epi16(crcb, green), round));
        let g = _mm256_packs_epi32(g(_mm256_unpacklo_epi16(cr, cb)), g(_mm256_unpackhi_epi16(cr, cb)));
        [
            _mm256_add_epi16(y, _mm256_mulhrs_epi16(_mm256_add_epi16(cr, cr), red)),
            _mm256_add_epi16(y, g),
            _mm256_add_epi16(y, _mm256_mulhrs_epi16(_mm256_add_epi16(cb, cb), blue)),
        ]
    };
    // Byte `3 * k + first` (mod 16) of the output takes value `k` of its channel: byte `i` takes `11 * i + first`.
    let spread = |first: usize| {
        let order: [u8; 16] = std::array::from_fn(|i| ((11 * i + first) % 16) as u8);
        // SAFETY: `order` holds the 16 bytes loaded.
        _mm256_broadcastsi128_si256(unsafe { _mm_loadu_si128(order.as_ptr().cast()) })
    };
    let (to_r, to_g, to_b) = (spread(0), spread(5), spread(10));
    let second =
        _mm256_broadcastsi128_si256(_mm_setr_epi8(0, -1, 0, 0, -1, 0, 0, -1, 0, 0, -1, 0, 0, -1, 0, 0));
    let third =
        _mm256_broadcastsi128_si256(_mm_setr_epi8(0, 0, -1, 0, 0, -1, 0, 0, -1, 0, 0, -1, 0, 0, -1, 0));
    for x in steps32(0, n) {
        // SAFETY: `x + 32 <= n`, the length of the three inputs, and `out` holds `3 * n` bytes.
        unsafe {
            let load = |s: &[u8]| _mm256_loadu_si256(s.as_ptr().add(x).cast());
            let (y, cb, cr) = (load(y), load(cb), load(cr));
            let lo = convert(
                _mm256_unpacklo_epi8(y, zero),
                _mm256_unpacklo_epi8(cb, zero),
                _mm256_unpacklo_epi8(cr, zero),
            );
            let hi = convert(
                _mm256_unpackhi_epi8(y, zero),
                _mm256_unpackhi_epi8(cb, zero),
                _mm256_unpackhi_epi8(cr, zero),
            );
            let r = _mm256_shuffle_epi8(_mm256_packus_epi16(lo[0], hi[0]), to_r);
            let g = _mm256_shuffle_epi8(_mm256_packus_epi16(lo[1], hi[1]), to_g);
            let b = _mm256_shuffle_epi8(_mm256_packus_epi16(lo[2], hi[2]), to_b);
            let weave = |p, q, s| _mm256_blendv_epi8(_mm256_blendv_epi8(p, q, second), s, third);
            let (p0, p1, p2) = (weave(r, g, b), weave(g, b, r), weave(b, r, g));
            let p = out.as_mut_ptr().add(3 * x);
            _mm256_storeu_si256(p.cast(), _mm256_permute2x128_si256::<0x20>(p0, p1));
            _mm256_storeu_si256(p.add(32).cast(), _mm256_permute2x128_si256::<0x30>(p2, p0));
            _mm256_storeu_si256(p.add(64).cast(), _mm256_permute2x128_si256::<0x31>(p1, p2));
        }
    }
}
