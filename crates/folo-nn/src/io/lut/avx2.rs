//! LUT1 escape counts and expansion with AVX2 and F16C, 32 codes at a time. They give the same bits as the scalar
//! reader. No input can make them read or write out of bounds, so they do not rely on the checks before a load.

use std::arch::x86_64::*;

use folo_core::f16;

use super::fast::{Sections, Value, View};

/// Codes unpacked at a time, in blocks of 32. A block fills whole bytes at every width.
const RUN: usize = 1024;

/// Where 32 codes of `BITS` bits are in their `4 * BITS` bytes, which are read as the first 16 and the last 16.
/// Two neighbouring codes start on an even bit and take 8 to 12, so two bytes always hold them.
struct Pairs<const BITS: usize>;

impl<const BITS: usize> Pairs<BITS> {
    /// The two bytes of every pair, for each half. The last 16 bytes may start before the codes of their half.
    const BYTES: [u8; 32] = {
        let (mut at, mut i) = ([0; 32], 0);
        while i < 16 {
            let first = i % 8 * 2 * BITS / 8 + i / 8 * (16 - 2 * BITS);
            at[2 * i] = first as u8;
            // Past the end only for 4 bits, where `SHIFT` drops this byte.
            at[2 * i + 1] = (first + 1) as u8;
            i += 1;
        }
        at
    };
    /// The factor that moves every pair to the top of its 16 bits.
    const SHIFT: [i16; 16] = {
        let (mut by, mut i) = ([0; 16], 0);
        while i < 16 {
            by[i] = 1 << (16 - 2 * BITS - i % 8 * 2 * BITS % 8);
            i += 1;
        }
        by
    };
}

/// Up to 32 packed codes as bytes, in order. Missing codes are zero.
#[inline]
#[target_feature(enable = "avx2")]
fn unpack<const BITS: usize>(packed: &[u8]) -> __m256i {
    const { assert!(BITS == 4 || BITS == 5 || BITS == 6) };
    let mut last = [0; 24];
    let packed = if packed.len() < 4 * BITS {
        last[..packed.len()].copy_from_slice(packed);
        &last
    } else {
        packed
    };
    // SAFETY: Both reads of 16 bytes end inside the first `4 * BITS >= 16` bytes, which `packed` has: it is either at
    // least that long or `last`. The constants have 32 bytes.
    let (pairs, bytes, shift) = unsafe {
        (
            _mm256_loadu2_m128i(packed.as_ptr().add(4 * BITS - 16).cast(), packed.as_ptr().cast()),
            _mm256_loadu_si256(Pairs::<BITS>::BYTES.as_ptr().cast()),
            _mm256_loadu_si256(Pairs::<BITS>::SHIFT.as_ptr().cast()),
        )
    };
    let pairs = _mm256_mullo_epi16(_mm256_shuffle_epi8(pairs, bytes), shift);
    let mask = (1 << BITS) - 1;
    let first = _mm256_srl_epi16(pairs, _mm_cvtsi32_si128(16 - 2 * BITS as i32));
    let second = _mm256_srl_epi16(pairs, _mm_cvtsi32_si128(8 - BITS as i32));
    _mm256_or_si256(
        _mm256_and_si256(first, _mm256_set1_epi16(mask)),
        _mm256_and_si256(second, _mm256_set1_epi16(mask << 8)),
    )
}

/// The number of codes with every bit set. Bits after the last code have to be zero.
#[target_feature(enable = "avx2")]
pub(super) fn count_escapes<const BITS: usize>(packed: &[u8]) -> usize {
    let (escape, zero) = (_mm256_set1_epi8((1 << BITS) - 1), _mm256_setzero_si256());
    let mut total = zero;
    // A byte holds the count of up to 255 blocks.
    for blocks in packed.chunks(255 * 4 * BITS) {
        let mut counts = zero;
        for block in blocks.chunks(4 * BITS) {
            counts = _mm256_sub_epi8(counts, _mm256_cmpeq_epi8(unpack::<BITS>(block), escape));
        }
        total = _mm256_add_epi64(total, _mm256_sad_epu8(counts, zero));
    }
    let total = _mm_add_epi64(_mm256_castsi256_si128(total), _mm256_extracti128_si256::<1>(total));
    (_mm_cvtsi128_si64(total) + _mm_extract_epi64::<1>(total)) as usize
}

/// `table * scale`, rounded to F16, as the low and the high byte of every entry. Each vector holds 16 entries twice.
#[inline]
#[target_feature(enable = "avx2,f16c")]
fn scaled<const BITS: usize>(table: &[f32; 256], scale: __m256) -> [[__m256i; 4]; 2] {
    let mut planes = [[_mm256_setzero_si256(); 4]; 2];
    for (i, entries) in table.as_chunks::<16>().0[..1 << (BITS - 4)].iter().enumerate() {
        // SAFETY: Both reads of eight values are inside the 16 `entries`.
        let (a, b) = unsafe { (_mm256_loadu_ps(entries.as_ptr()), _mm256_loadu_ps(entries.as_ptr().add(8))) };
        let half = |x| _mm256_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(_mm256_mul_ps(x, scale));
        let (a, b, low) = (half(a), half(b), _mm_set1_epi16(0xff));
        let bytes = _mm_packus_epi16(_mm_and_si128(a, low), _mm_and_si128(b, low));
        planes[0][i] = _mm256_broadcastsi128_si256(bytes);
        let bytes = _mm_packus_epi16(_mm_srli_epi16::<8>(a), _mm_srli_epi16::<8>(b));
        planes[1][i] = _mm256_broadcastsi128_si256(bytes);
    }
    planes
}

/// The byte of `plane` for each of 32 codes.
#[inline]
#[target_feature(enable = "avx2")]
fn pick<const BITS: usize>(plane: &[__m256i; 4], codes: __m256i) -> __m256i {
    // A shuffle takes the low four bits, a blend the top bit of a byte.
    let entry = |i: usize| _mm256_shuffle_epi8(plane[i], codes);
    let by_bit4 = |a, b| _mm256_blendv_epi8(a, b, _mm256_slli_epi16::<3>(codes));
    match BITS {
        4 => entry(0),
        5 => by_bit4(entry(0), entry(1)),
        _ => {
            let (a, b) = (by_bit4(entry(0), entry(1)), by_bit4(entry(2), entry(3)));
            _mm256_blendv_epi8(a, b, _mm256_slli_epi16::<2>(codes))
        }
    }
}

/// Write 32 F16 values, or as many as `dst` has room for.
#[inline]
#[target_feature(enable = "avx2,f16c")]
fn store<T: Value>(values: [__m128i; 4], dst: &mut [T]) {
    let mut last = [T::default(); 32];
    let short = dst.len() < 32;
    let out = if short { &mut last } else { dst.first_chunk_mut().expect("32 values") };
    // SAFETY: Every store writes the eight values of its chunk.
    match T::view(out) {
        View::F32(out) => {
            for (out, values) in out.as_chunks_mut::<8>().0.iter_mut().zip(values) {
                unsafe { _mm256_storeu_ps(out.as_mut_ptr(), _mm256_cvtph_ps(values)) };
            }
        }
        View::F16(out) => {
            for (out, values) in out.as_chunks_mut::<8>().0.iter_mut().zip(values) {
                unsafe { _mm_storeu_si128(out.as_mut_ptr().cast(), values) };
            }
        }
    }
    if short {
        dst.copy_from_slice(&last[..dst.len()]);
    }
}

/// The coefficients, with zeros after them.
fn table(book: &[[u8; 2]]) -> [f32; 256] {
    let mut table = [0.; 256];
    for (value, &raw) in table.iter_mut().zip(book) {
        *value = f16::from_le_bytes(raw).to_f32();
    }
    table
}

/// Write the values of all codes to `dst`. Groups can start inside a byte.
///
/// Every step writes 32 values, and the next group overwrites those that are not of this one.
#[target_feature(enable = "avx2,f16c")]
pub(super) fn expand<const BITS: usize, T: Value>(from: Sections, group: usize, dst: &mut [T]) {
    let table = table(from.book);
    let (mut scales, mut literals) = (from.scales.iter(), from.literals.iter());
    // Without literals, no code is an escape.
    let escape = _mm256_set1_epi8(if from.literals.is_empty() { -1 } else { (1 << BITS) - 1 });
    let mut codes = [0u8; RUN + 32];
    let (mut planes, mut left) = ([[_mm256_setzero_si256(); 4]; 2], 0);
    for (run, packed) in from.codes.chunks(RUN / 8 * BITS).enumerate() {
        for (out, block) in codes.as_chunks_mut::<32>().0.iter_mut().zip(packed.chunks(4 * BITS)) {
            // SAFETY: `out` has 32 bytes.
            unsafe { _mm256_storeu_si256(out.as_mut_ptr().cast(), unpack::<BITS>(block)) };
        }
        let dst = &mut dst[run * RUN..];
        let (mut at, len) = (0, dst.len().min(RUN));
        while at < len {
            if left == 0 {
                let scale = f16::from_le_bytes(*scales.next().expect("a scale for every group")).to_f32();
                planes = scaled::<BITS>(&table, _mm256_set1_ps(scale));
                left = group;
            }
            let n = left.min(len - at);
            for start in (at..at + n).step_by(32) {
                let codes: &[u8; 32] = codes[start..].first_chunk().expect("32 bytes after a run");
                // SAFETY: `codes` has 32 bytes.
                let codes = unsafe { _mm256_loadu_si256(codes.as_ptr().cast()) };
                let (low, high) = (pick::<BITS>(&planes[0], codes), pick::<BITS>(&planes[1], codes));
                let (a, b) = (_mm256_unpacklo_epi8(low, high), _mm256_unpackhi_epi8(low, high));
                let values = [
                    _mm256_castsi256_si128(a),
                    _mm256_castsi256_si128(b),
                    _mm256_extracti128_si256::<1>(a),
                    _mm256_extracti128_si256::<1>(b),
                ];
                let dst = &mut dst[start..];
                store(values, dst);
                let mut marked = _mm256_movemask_epi8(_mm256_cmpeq_epi8(codes, escape)) as u32;
                let rest = at + n - start;
                if rest < 32 {
                    marked &= (1 << rest) - 1;
                }
                while marked != 0 {
                    let literal = *literals.next().expect("validated escape count");
                    dst[marked.trailing_zeros() as usize] = T::from_half(f16::from_le_bytes(literal));
                    marked &= marked - 1;
                }
            }
            at += n;
            left -= n;
        }
    }
}

/// [`expand`] for codes of eight bits, whose table is too large to scale for every group.
#[target_feature(enable = "avx2,f16c")]
pub(super) fn expand_bytes<T: Value>(from: Sections, group: usize, dst: &mut [T]) {
    let table = table(from.book);
    for ((dst, codes), &scale) in dst.chunks_mut(group).zip(from.codes.chunks(group)).zip(from.scales) {
        let scale = _mm256_set1_ps(f16::from_le_bytes(scale).to_f32());
        for (dst, codes) in dst.chunks_mut(32).zip(codes.chunks(32)) {
            let mut last = [0; 32];
            let codes = codes.first_chunk().unwrap_or_else(|| {
                last[..codes.len()].copy_from_slice(codes);
                &last
            });
            let mut values = [_mm_setzero_si128(); 4];
            for (values, codes) in values.iter_mut().zip(codes.as_chunks::<8>().0) {
                // Gathers are slow on many processors, and so is a load of eight values that were just stored.
                let [a, b, c, d, e, f, g, h] = codes.map(|code| table[usize::from(code)]);
                let product = _mm256_mul_ps(_mm256_setr_ps(a, b, c, d, e, f, g, h), scale);
                *values = _mm256_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(product);
            }
            store(values, dst);
        }
    }
}
