//! Pixel kernels of the host letterbox for borrowed frames. A pixel is one `[R, G, B, 0]` word in memory order.
//!
//! Resampling follows [`folo_data::resize::ResizePlan`] to the last bit: a source row is weighted along x into exact
//! integer sums, two such rows are blended, and only that result is rounded. The AVX2 paths compute the same integers.

use folo_data::resize::RESIZE_WEIGHT_BITS as BITS;

use super::Layout;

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

crate::short_fns!(
    pub(super) fn taps(x0: &[u32], wx: &[u32], channels: usize) -> Vec<Tap> => { assert!(x0.last().is_none_or(|&x| x < 1 << 30), "source column overflow"); x0.iter().zip(wx).map(|(&x, &w)| Tap { at: x * channels as u32, weights: ((1 << BITS) - w) | (w << 16) }).collect() } => "Taps that rise from left to right, for `channels` bytes per pixel.";
    #[cfg(target_arch = "x86_64")] #[inline] fn has_avx2() -> bool => std::arch::is_x86_feature_detected!("avx2");
    #[inline(always)] fn swapped(word: u32) -> u32 => word.swap_bytes() >> 8 => "The word of a pixel whose red and blue bytes are swapped. The top byte is dropped.";
    pub(super) fn swap_red_blue(words: &mut [u32]) => { words.iter_mut().for_each(|w| *w = swapped(*w)); } => "Exchanges red and blue.";
);

/// Turns a row of borrowed pixels into words.
pub(super) fn unpack(src: &[u8], layout: Layout, out: &mut [u32]) {
    let words = || src.as_chunks::<4>().0.iter().map(|p| u32::from_le_bytes(*p));
    match layout {
        Layout::Rgba => return out.iter_mut().zip(words()).for_each(|(o, w)| *o = w & RGB),
        Layout::Bgra => return out.iter_mut().zip(words()).for_each(|(o, w)| *o = swapped(w)),
        Layout::Rgb | Layout::Bgr => {}
    }
    let bgr = layout.is_bgr();
    #[cfg(target_arch = "x86_64")]
    let done = if has_avx2() {
        // SAFETY: AVX2 was detected.
        unsafe { avx2::unpack3(src, bgr, out) }
    } else {
        0
    };
    #[cfg(not(target_arch = "x86_64"))]
    let done = 0;
    for (o, &[a, g, c]) in out[done..].iter_mut().zip(src[done * 3..].as_chunks::<3>().0) {
        *o = u32::from_le_bytes(if bgr { [c, g, a, 0] } else { [a, g, c, 0] });
    }
}

/// Turns a row of borrowed pixels into packed RGB bytes.
pub(super) fn pack_rgb(src: &[u8], layout: Layout, out: &mut [u8]) {
    match layout {
        Layout::Rgb => return out.copy_from_slice(src),
        Layout::Rgba => return folo_data::rgba_to_rgb(src, out),
        Layout::Bgr | Layout::Bgra => {}
    }
    #[cfg(target_arch = "x86_64")]
    if has_avx2() {
        // SAFETY: AVX2 was detected.
        return unsafe { avx2::pack_swapped(src, layout.channels(), out) };
    }
    pack_swapped_scalar(src, layout.channels(), out);
}

crate::short_fns!(
    #[inline(always)] fn pack_swapped_scalar(src: &[u8], channels: usize, out: &mut [u8]) => { let out = out.as_chunks_mut::<3>().0.iter_mut(); if channels == 3 { out.zip(src.as_chunks::<3>().0).for_each(|(o, &[b, g, r])| *o = [r, g, b]); } else { out.zip(src.as_chunks::<4>().0).for_each(|(o, &[b, g, r, _])| *o = [r, g, b]); } };
);

/// Splits pixels into three planes of `v as f32 * scale`.
pub(super) fn to_planes(words: &[u32], planes: [&mut [f32]; 3], scale: f32) {
    #[cfg(target_arch = "x86_64")]
    if has_avx2() {
        // SAFETY: AVX2 was detected.
        return unsafe { avx2::to_planes(words, planes, scale) };
    }
    to_planes_scalar(words, planes, scale);
}

crate::short_fns!(
    #[inline(always)] fn to_planes_scalar(words: &[u32], [r, g, b]: [&mut [f32]; 3], scale: f32) => { let channel = |w: u32, shift: u32| ((w >> shift) & 255) as i32 as f32 * scale; for (((&w, r), g), b) in words.iter().zip(r).zip(g).zip(b) { (*r, *g, *b) = (channel(w, 0), channel(w, 8), channel(w, 16)); } };
);

/// Weights one source row along x.
pub(super) fn resample(src: &[u8], layout: Layout, taps: &[Tap], out: &mut [Sums]) {
    #[cfg(target_arch = "x86_64")]
    let done = if has_avx2() {
        // SAFETY: AVX2 was detected.
        unsafe { avx2::resample(src, layout, taps, out) }
    } else {
        0
    };
    #[cfg(not(target_arch = "x86_64"))]
    let done = 0;
    resample_scalar(src, layout, &taps[done..], &mut out[done..]);
}

fn resample_scalar(src: &[u8], layout: Layout, taps: &[Tap], out: &mut [Sums]) {
    let channels = layout.channels();
    let order = if layout.is_bgr() { [2, 1, 0] } else { [0, 1, 2] };
    for (o, t) in out.iter_mut().zip(taps) {
        // The last column has no right neighbour. Its weight is 0.
        let pixel = |at: usize| src.get(at..).and_then(|p| p.first_chunk::<3>()).copied().unwrap_or_default();
        let (left, right) = (pixel(t.at as usize), pixel(t.at as usize + channels));
        for (sum, c) in o.iter_mut().zip(order) {
            *sum = left[c] as u32 * (t.weights & 0xffff) + right[c] as u32 * (t.weights >> 16);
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

    use super::{BITS, Layout, RGB, ROUND, Sums, Tap};

    /// Unpacks 3-byte pixels. Returns the pixels done: blocks of eight whose loads stay inside `src`.
    #[target_feature(enable = "avx2")]
    pub(super) fn unpack3(src: &[u8], bgr: bool, out: &mut [u32]) -> usize {
        const LOAD: usize = 28;
        let order = _mm256_broadcastsi128_si256(if bgr {
            _mm_setr_epi8(2, 1, 0, -1, 5, 4, 3, -1, 8, 7, 6, -1, 11, 10, 9, -1)
        } else {
            _mm_setr_epi8(0, 1, 2, -1, 3, 4, 5, -1, 6, 7, 8, -1, 9, 10, 11, -1)
        });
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

    crate::short_fns!(
        #[target_feature(enable = "avx2")] pub(super) fn pack_swapped(src: &[u8], channels: usize, out: &mut [u8]) => { super::pack_swapped_scalar(src, channels, out); };
        #[target_feature(enable = "avx2")] pub(super) fn to_planes(words: &[u32], planes: [&mut [f32]; 3], scale: f32) => { super::to_planes_scalar(words, planes, scale); };
    );

    /// Returns the pixels done: pairs whose 8-byte loads stay inside `src`.
    #[target_feature(enable = "avx2")]
    pub(super) fn resample(src: &[u8], layout: Layout, taps: &[Tap], out: &mut [Sums]) -> usize {
        // Each channel of the left pixel next to the same channel of the right one, as 16-bit values.
        let c = layout.channels() as i8;
        let (red, blue) = if layout.is_bgr() { (2, 0) } else { (0, 2) };
        let order = _mm256_broadcastsi128_si256(_mm_setr_epi8(
            red,
            -1,
            c + red,
            -1,
            1,
            -1,
            c + 1,
            -1,
            blue,
            -1,
            c + blue,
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
            for layout in [Layout::Rgb, Layout::Rgba, Layout::Bgr, Layout::Bgra] {
                let channels = layout.channels();
                let src: Vec<u8> = (0..n * channels).map(byte).collect();
                let order = if layout.is_bgr() { [2, 1, 0] } else { [0, 1, 2] };
                let mut words = vec![0; n];
                unpack(&src, layout, &mut words);
                let mut packed = vec![0; 3 * n];
                pack_rgb(&src, layout, &mut packed);
                for ((w, rgb), p) in words.iter().zip(packed.chunks(3)).zip(src.chunks(channels)) {
                    let [r, g, b] = order.map(|c| p[c]);
                    assert_eq!((w.to_le_bytes(), rgb), ([r, g, b, 0], &[r, g, b][..]), "{layout:?} {n}");
                }
                let mut there_and_back = words.clone();
                swap_red_blue(&mut there_and_back);
                assert!(
                    there_and_back
                        .iter()
                        .zip(&words)
                        .all(|(s, w)| s.to_be_bytes()[1..] == w.to_le_bytes()[..3])
                );
                swap_red_blue(&mut there_and_back);
                assert_eq!(there_and_back, words);

                let mut planes = vec![0f32; 3 * n];
                let (r, rest) = planes.split_at_mut(n);
                let (g, b) = rest.split_at_mut(n);
                to_planes(&words, [r, g, b], 1.0 / 255.0);
                for (i, v) in planes.iter().enumerate() {
                    let expected = src[i % n * channels + order[i / n]] as f32 * (1.0 / 255.0);
                    assert_eq!(v.to_bits(), expected.to_bits());
                }

                // Two outputs per source column, up to and including the last.
                let x0: Vec<u32> = (0..2 * n as u32).map(|x| x / 2).collect();
                let wx: Vec<u32> =
                    x0.iter().map(|&x| if x as usize == n - 1 { 0 } else { x * 977 % 2049 }).collect();
                let taps = taps(&x0, &wx, channels);
                let (mut top, mut expected) = (vec![[0; 4]; 2 * n], vec![[0; 4]; 2 * n]);
                resample(&src, layout, &taps, &mut top);
                resample_scalar(&src, layout, &taps, &mut expected);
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
