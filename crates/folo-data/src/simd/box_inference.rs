//! Exact 2× and 3× reductions straight from RGB24 to the two host inference layouts.

use std::arch::x86_64::*;

/// Active pixels of one output row, excluding letterbox padding.
pub(crate) enum Output<'a> {
    Planar(&'a mut [f32], &'a mut [f32], &'a mut [f32], f32),
    Rgb0(&'a mut [u32]),
}

/// Reduce one complete band of `factor` source rows if the vector path applies.
pub(crate) fn try_reduce(src: &[u8], factor: usize, out: Output<'_>) -> bool {
    let width = match &out {
        Output::Planar(r, g, b, _) => {
            assert_eq!(r.len(), g.len());
            assert_eq!(r.len(), b.len());
            r.len()
        }
        Output::Rgb0(dst) => dst.len(),
    };
    if width < 8 || !super::has_avx2() {
        return false;
    }
    // SAFETY: AVX2 was detected above.
    unsafe {
        match factor {
            2 => reduce::<2>(src, width, out),
            3 => reduce::<3>(src, width, out),
            _ => return false,
        }
    }
    true
}

/// Load two 16-byte windows, one per lane.
#[target_feature(enable = "avx2")]
#[inline]
fn windows(src: &[u8], offset: usize) -> __m256i {
    // SAFETY: both 16-byte windows are bounds checked. Neither load requires alignment.
    unsafe {
        let lo = _mm_loadu_si128(src[..16].as_ptr().cast());
        let hi = _mm_loadu_si128(src[offset..][..16].as_ptr().cast());
        _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(lo), hi)
    }
}

/// Four horizontal sums in RGB0 order, with 16 bits per channel.
#[target_feature(enable = "avx2")]
#[inline]
fn horizontal<const F: usize>(src: &[u8]) -> __m256i {
    // Pair the first two pixels of each box by channel. maddubs adds each pair without saturation (≤510).
    let pairs = if F == 2 {
        // 24 bytes: the second 16-byte load starts four bytes before the second pair of boxes.
        let mask = _mm256_setr_epi8(
            0, 3, 1, 4, 2, 5, -1, -1, 6, 9, 7, 10, 8, 11, -1, -1, 4, 7, 5, 8, 6, 9, -1, -1, 10, 13, 11, 14,
            12, 15, -1, -1,
        );
        _mm256_shuffle_epi8(windows(src, 8), mask)
    } else {
        // 36 bytes: each lane starts at the first of two 9-byte boxes.
        let mask = _mm_setr_epi8(0, 3, 1, 4, 2, 5, -1, -1, 9, 12, 10, 13, 11, 14, -1, -1);
        _mm256_shuffle_epi8(windows(src, 18), _mm256_broadcastsi128_si256(mask))
    };
    let sum = _mm256_maddubs_epi16(pairs, _mm256_set1_epi8(1));
    if F == 2 {
        return sum;
    }
    // Shift both windows two bytes to include the last pixel, zero-extending each third channel sample.
    let mask = _mm_setr_epi8(4, -1, 5, -1, 6, -1, -1, -1, 13, -1, 14, -1, 15, -1, -1, -1);
    let third = windows(&src[2..], 18);
    _mm256_add_epi16(sum, _mm256_shuffle_epi8(third, _mm256_broadcastsi128_si256(mask)))
}

#[target_feature(enable = "avx2")]
#[inline]
fn boxes<const F: usize>(src: &[u8], stride: usize) -> __m256i {
    let sum = _mm256_add_epi16(horizontal::<F>(src), horizontal::<F>(&src[stride..]));
    if F == 2 {
        return _mm256_srli_epi16::<2>(_mm256_add_epi16(sum, _mm256_set1_epi16(2)));
    }
    let sum = _mm256_add_epi16(sum, horizontal::<F>(&src[2 * stride..]));
    // q = sum + 4 ≤ 2299. Since 9 * 7282 = 65536 + 2 and 2q < 65536, the high half is exactly floor(q / 9).
    _mm256_mulhi_epu16(_mm256_add_epi16(sum, _mm256_set1_epi16(4)), _mm256_set1_epi16(7282))
}

#[target_feature(enable = "avx2")]
fn reduce<const F: usize>(src: &[u8], width: usize, mut out: Output<'_>) {
    assert_eq!(width.checked_mul(3 * F * F), Some(src.len()));
    let stride = width * 3 * F;
    let mut x = 0;
    loop {
        let block = &src[x * 3 * F..];
        let lo = boxes::<F>(block, stride);
        let hi = boxes::<F>(&block[12 * F..], stride);
        // Packing works per lane, giving pixel pairs 01,45,23,67.
        let rgb0 = _mm256_permute4x64_epi64::<0xd8>(_mm256_packus_epi16(lo, hi));
        // SAFETY: each unaligned store has a checked eight-element destination.
        unsafe {
            match &mut out {
                Output::Rgb0(dst) => _mm256_storeu_si256(dst[x..x + 8].as_mut_ptr().cast(), rgb0),
                Output::Planar(r, g, b, scale) => {
                    let mask = _mm256_set1_epi32(255);
                    let k = _mm256_set1_ps(*scale);
                    let red = _mm256_and_si256(rgb0, mask);
                    let green = _mm256_and_si256(_mm256_srli_epi32::<8>(rgb0), mask);
                    let blue = _mm256_srli_epi32::<16>(rgb0);
                    for (dst, v) in [(r, red), (g, green), (b, blue)] {
                        _mm256_storeu_ps(dst[x..x + 8].as_mut_ptr(), _mm256_mul_ps(_mm256_cvtepi32_ps(v), k));
                    }
                }
            }
        }
        if x + 8 == width {
            break;
        }
        // An odd tail redoes at most seven complete boxes, without crossing the row boundary.
        x = (x + 8).min(width - 8);
    }
}
