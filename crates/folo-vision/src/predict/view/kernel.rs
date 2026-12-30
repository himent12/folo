//! Pixel kernels of the host letterbox for borrowed frames. A pixel is one `[R, G, B, 0]` word in memory order.
//!
//! Resampling follows [`folo_data::resize::ResizePlan`] to the last bit: a source row is weighted along x into exact
//! integer sums, two such rows are blended, and only that result is rounded. The AVX2 paths compute the same integers.

use folo_data::resize::RESIZE_WEIGHT_BITS as BITS;

/// Half of the final divisor `2^(2 * BITS)`.
const ROUND: u32 = 1 << (2 * BITS - 1);
const RGB: u32 = 0x00ff_ffff;

/// One resampled pixel: `[R, G, B, _]` sums, scaled by `2^BITS`.
pub(super) type Sums = [u32; 4];

/// The two source columns of one output column.
#[derive(Clone, Copy)]
pub(super) struct Tap {
    /// Byte offset of the left one.
    at: u32,
    /// Weight of the left one in the low half, of the right one in the high half.
    weights: u32,
}

/// Taps that rise from left to right, for `channels` bytes per pixel.
pub(super) fn taps(x0: &[u32], wx: &[u32], channels: usize) -> Vec<Tap> {
    assert!(x0.last().is_none_or(|&x| x < 1 << 30), "source column overflow");
    x0.iter()
        .zip(wx)
        .map(|(&x, &w)| Tap { at: x * channels as u32, weights: ((1 << BITS) - w) | (w << 16) })
        .collect()
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn has_avx2() -> bool {
    std::arch::is_x86_feature_detected!("avx2")
}

/// Packs a row of `channels`-byte pixels.
pub(super) fn unpack(src: &[u8], channels: usize, out: &mut [u32]) {
    if channels == 4 {
        for (o, p) in out.iter_mut().zip(src.as_chunks::<4>().0) {
            *o = u32::from_le_bytes(*p) & RGB;
        }
        return;
    }
    #[cfg(target_arch = "x86_64")]
    let done = if has_avx2() {
        // SAFETY: AVX2 was detected.
        unsafe { avx2::unpack_rgb(src, out) }
    } else {
        0
    };
    #[cfg(not(target_arch = "x86_64"))]
    let done = 0;
    unpack_rgb_scalar(&src[done * 3..], &mut out[done..]);
}

fn unpack_rgb_scalar(src: &[u8], out: &mut [u32]) {
    for (o, &[r, g, b]) in out.iter_mut().zip(src.as_chunks::<3>().0) {
        *o = u32::from_le_bytes([r, g, b, 0]);
    }
}

/// Splits pixels into three planes of `v as f32 * scale`.
pub(super) fn to_planes(words: &[u32], planes: [&mut [f32]; 3], scale: f32) {
    #[cfg(target_arch = "x86_64")]
    if has_avx2() {
        // SAFETY: AVX2 was detected.
        return unsafe { avx2::to_planes(words, planes, scale) };
    }
    to_planes_scalar(words, planes, scale);
}

#[inline(always)]
fn to_planes_scalar(words: &[u32], [r, g, b]: [&mut [f32]; 3], scale: f32) {
    let channel = |w: u32, shift: u32| ((w >> shift) & 255) as i32 as f32 * scale;
    for (((&w, r), g), b) in words.iter().zip(r).zip(g).zip(b) {
        (*r, *g, *b) = (channel(w, 0), channel(w, 8), channel(w, 16));
    }
}

/// Weights one source row along x.
pub(super) fn resample(src: &[u8], channels: usize, taps: &[Tap], out: &mut [Sums]) {
    #[cfg(target_arch = "x86_64")]
    let done = if has_avx2() {
        // SAFETY: AVX2 was detected.
        unsafe { avx2::resample(src, channels, taps, out) }
    } else {
        0
    };
    #[cfg(not(target_arch = "x86_64"))]
    let done = 0;
    resample_scalar(src, channels, &taps[done..], &mut out[done..]);
}

fn resample_scalar(src: &[u8], channels: usize, taps: &[Tap], out: &mut [Sums]) {
    for (o, t) in out.iter_mut().zip(taps) {
        // The last column has no right neighbour. Its weight is 0.
        let pixel = |at: usize| src.get(at..).and_then(|p| p.first_chunk::<3>()).copied().unwrap_or_default();
        let (left, right) = (pixel(t.at as usize), pixel(t.at as usize + channels));
        for c in 0..3 {
            o[c] = left[c] as u32 * (t.weights & 0xffff) + right[c] as u32 * (t.weights >> 16);
        }
    }
}

/// Blends two resampled rows, `wy` being the weight of `bot`, and rounds.
pub(super) fn blend(top: &[Sums], bot: &[Sums], wy: u32, out: &mut [u32]) {
    #[cfg(target_arch = "x86_64")]
    let done = if has_avx2() {
        // SAFETY: AVX2 was detected.
        unsafe { avx2::blend(top, bot, wy, out) }
    } else {
        0
    };
    #[cfg(not(target_arch = "x86_64"))]
    let done = 0;
    blend_scalar(&top[done..], &bot[done..], wy, &mut out[done..]);
}

fn blend_scalar(top: &[Sums], bot: &[Sums], wy: u32, out: &mut [u32]) {
    for ((o, t), b) in out.iter_mut().zip(top).zip(bot) {
        // The difference may wrap. The sum is the exact one again, below 2^31.
        let mix = |c: usize| {
            let sum = (t[c] << BITS).wrapping_add(b[c].wrapping_sub(t[c]).wrapping_mul(wy));
            (sum + ROUND) >> (2 * BITS)
        };
        *o = mix(0) | (mix(1) << 8) | (mix(2) << 16);
    }
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use std::arch::x86_64::*;

    use super::{BITS, RGB, ROUND, Sums, Tap};

    /// Returns the pixels done: blocks of eight whose loads stay inside `src`.
    #[target_feature(enable = "avx2")]
    pub(super) fn unpack_rgb(src: &[u8], out: &mut [u32]) -> usize {
        const LOAD: usize = 28;
        let order =
            _mm256_broadcastsi128_si256(_mm_setr_epi8(0, 1, 2, -1, 3, 4, 5, -1, 6, 7, 8, -1, 9, 10, 11, -1));
        let mut done = 0;
        for out in out.as_chunks_mut::<8>().0 {
            let Some(block) = src.get(done * 3..).and_then(|s| s.first_chunk::<LOAD>()) else { break };
            // SAFETY: bytes 0..16 and 12..28 of `block`, and eight words of `out`.
            unsafe {
                let half = |at: usize| _mm_loadu_si128(block.as_ptr().add(at).cast());
                let px = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(half(0)), half(12));
                _mm256_storeu_si256(out.as_mut_ptr().cast(), _mm256_shuffle_epi8(px, order));
            }
            done += 8;
        }
        done
    }

    #[target_feature(enable = "avx2")]
    pub(super) fn to_planes(words: &[u32], planes: [&mut [f32]; 3], scale: f32) {
        super::to_planes_scalar(words, planes, scale);
    }

    /// Returns the pixels done: pairs whose 8-byte loads stay inside `src`.
    #[target_feature(enable = "avx2")]
    pub(super) fn resample(src: &[u8], channels: usize, taps: &[Tap], out: &mut [Sums]) -> usize {
        // Each channel of the left pixel next to the same channel of the right one, as 16-bit values.
        let c = channels as i8;
        let order = _mm256_broadcastsi128_si256(_mm_setr_epi8(
            0,
            -1,
            c,
            -1,
            1,
            -1,
            c + 1,
            -1,
            2,
            -1,
            c + 2,
            -1,
            -1,
            -1,
            -1,
            -1,
        ));
        let mut done = 0;
        for (t, out) in taps.as_chunks::<2>().0.iter().zip(out.as_chunks_mut::<2>().0) {
            let load = |t: &Tap| src.get(t.at as usize..)?.first_chunk().map(|b| i64::from_le_bytes(*b));
            let (Some(a), Some(b)) = (load(&t[0]), load(&t[1])) else { break };
            let px = _mm256_shuffle_epi8(_mm256_set_epi64x(0, b, 0, a), order);
            let [wa, wb] = t.map(|t| _mm_set1_epi32(t.weights as i32));
            let weights = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(wa), wb);
            // SAFETY: `out` is two pixels of four words.
            unsafe { _mm256_storeu_si256(out.as_mut_ptr().cast(), _mm256_madd_epi16(px, weights)) };
            done += 2;
        }
        done
    }

    /// Returns the pixels done: whole blocks of eight.
    #[target_feature(enable = "avx2")]
    pub(super) fn blend(top: &[Sums], bot: &[Sums], wy: u32, out: &mut [u32]) -> usize {
        let (wy, round) = (_mm256_set1_epi32(wy as i32), _mm256_set1_epi32(ROUND as i32));
        let (order, rgb) = (_mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7), _mm256_set1_epi32(RGB as i32));
        let (top, bot, out) = (top.as_chunks::<8>().0, bot.as_chunks::<8>().0, out.as_chunks_mut::<8>().0);
        let n = out.len().min(top.len()).min(bot.len());
        for ((t, b), out) in top.iter().zip(bot).zip(out) {
            let pair = |i: usize| {
                let load = |s: &[Sums; 8]| {
                    let two: &[Sums; 2] = s[2 * i..].first_chunk().expect("two of eight pixels");
                    // SAFETY: two pixels of four words.
                    unsafe { _mm256_loadu_si256(two.as_ptr().cast()) }
                };
                let (t, b) = (load(t), load(b));
                let sum = _mm256_add_epi32(
                    _mm256_slli_epi32::<{ BITS as i32 }>(t),
                    _mm256_mullo_epi32(_mm256_sub_epi32(b, t), wy),
                );
                _mm256_srli_epi32::<{ 2 * BITS as i32 }>(_mm256_add_epi32(sum, round))
            };
            let lo = _mm256_packus_epi32(pair(0), pair(1));
            let hi = _mm256_packus_epi32(pair(2), pair(3));
            let px = _mm256_permutevar8x32_epi32(_mm256_packus_epi16(lo, hi), order);
            // SAFETY: `out` is eight words.
            unsafe { _mm256_storeu_si256(out.as_mut_ptr().cast(), _mm256_and_si256(px, rgb)) };
        }
        n * 8
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vector_kernels_match_the_scalar_ones_at_every_length() {
        let byte = |i: usize| (i.wrapping_mul(2654435761) >> 11) as u8;
        for n in (1..=35).chain([64, 65]) {
            for channels in [3, 4] {
                let src: Vec<u8> = (0..n * channels).map(byte).collect();
                let mut words = vec![0; n];
                unpack(&src, channels, &mut words);
                for (w, p) in words.iter().zip(src.chunks(channels)) {
                    assert_eq!(w.to_le_bytes(), [p[0], p[1], p[2], 0]);
                }

                let mut planes = vec![0f32; 3 * n];
                let (r, rest) = planes.split_at_mut(n);
                let (g, b) = rest.split_at_mut(n);
                to_planes(&words, [r, g, b], 1.0 / 255.0);
                for (i, v) in planes.iter().enumerate() {
                    let expected = src[i % n * channels + i / n] as f32 * (1.0 / 255.0);
                    assert_eq!(v.to_bits(), expected.to_bits());
                }

                // Two outputs per source column, up to and including the last.
                let x0: Vec<u32> = (0..2 * n as u32).map(|x| x / 2).collect();
                let wx: Vec<u32> =
                    x0.iter().map(|&x| if x as usize == n - 1 { 0 } else { x * 977 % 2049 }).collect();
                let taps = taps(&x0, &wx, channels);
                let (mut top, mut expected) = (vec![[0; 4]; 2 * n], vec![[0; 4]; 2 * n]);
                resample(&src, channels, &taps, &mut top);
                resample_scalar(&src, channels, &taps, &mut expected);
                assert_eq!(top, expected);

                let bot: Vec<Sums> = top.iter().rev().copied().collect();
                for wy in [0, 1, 1023, 2047, 2048] {
                    let (mut got, mut expected) = (vec![0; 2 * n], vec![0; 2 * n]);
                    blend(&top, &bot, wy, &mut got);
                    blend_scalar(&top, &bot, wy, &mut expected);
                    assert_eq!(got, expected);
                }
            }
        }
    }
}
