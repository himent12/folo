//! Preflight and direct CPU F32 expansion for byte-aligned LUT1 groups.
//! Keep the checked scalar reader for arbitrary bit offsets and ambiguous inputs.

use super::{HEADER, Packed, Table};
use crate::Result;
use folo_core::f16;

/// Borrows the same immutable bytes that passed preflight. Never stores a decoded
/// tensor, a per-group index or even a decoded codebook in the load plan.
pub(in crate::io) struct Checked<'a> {
    block: &'a Packed,
    data: &'a [u8],
}

impl Packed {
    /// Validate before the first write. A valid block returns `None` if it needs
    /// the general decoder during the copy pass.
    pub(in crate::io) fn validate<'a>(&'a self, data: &'a [u8]) -> Result<Option<Checked<'a>>> {
        if let Self::Lookup(table) = self
            && !table.can_expand(data)
        {
            // In particular, an overflowing table entry may never be used with
            // that scale. Resolve this and report errors in scalar encounter order.
            table.validate_bytes(data)?;
            return Ok(None);
        }
        Ok(Some(Checked { block: self, data }))
    }
}

impl Checked<'_> {
    /// Expand a preflighted block into its shape-matched destination.
    pub(in crate::io) fn expand(&self, dst: &mut [f32]) {
        match *self.block {
            Packed::ZeroStrip => dst.fill(0.0),
            Packed::Lookup(t) => match t.bits {
                4 => t.expand::<16, 1, 2>(self.data, dst),
                5 => t.expand::<32, 5, 8>(self.data, dst),
                6 => t.expand::<64, 3, 4>(self.data, dst),
                8 => t.expand::<256, 1, 1>(self.data, dst),
                _ => unreachable!("checked LUT1 code width"),
            },
        }
    }
}

impl Table {
    fn can_expand(self, data: &[u8]) -> bool {
        // Amortize table construction over at least 64 outputs. Whole bytes
        // per group imply whole code words and no padding bits. Parse already
        // checked section sizes and ruled out tails without escapes.
        if self.group < 64 || !(self.group * usize::from(self.bits)).is_multiple_of(8) {
            return false;
        }
        let codes = &data[self.end_scales..self.end_codes];
        let literals = data[self.end_codes..].as_chunks::<2>().0;
        let escapes = match (self.bits, self.levels) {
            (4, 15) => count_4bit_escapes(codes),
            (5, 31) => count_5bit_escapes(codes),
            (4, 16) | (5, 32) | (6, 64) | (8, 256) => 0,
            _ => return false,
        };
        if escapes != literals.len() || !literals.iter().all(|&v| f16::from_le_bytes(v).is_finite()) {
            return false;
        }

        // Absolute F16 bit patterns are ordered by magnitude. The maximum also
        // catches any NaN or infinity, including unreferenced coefficients.
        let end_table = HEADER + 2 * self.levels;
        let mut coeff = 0;
        for &raw in data[HEADER..end_table].as_chunks::<2>().0 {
            coeff = coeff.max(u16::from_le_bytes(raw) & 0x7fff);
        }
        let mut scale = 0;
        for &raw in data[end_table..self.end_scales].as_chunks::<2>().0 {
            let bits = u16::from_le_bytes(raw);
            if bits == 0 {
                return false;
            }
            scale = scale.max(bits);
        }
        // The unsigned maximum rejects negative scales (including -0).
        if coeff > f16::MAX.to_bits() || scale > f16::MAX.to_bits() {
            return false;
        }
        // Round exactly as the scalar decoder does, including the overflow tie.
        f16::from_f32(f16::from_bits(coeff).to_f32() * f16::from_bits(scale).to_f32()).is_finite()
    }

    fn expand<const N: usize, const BYTES: usize, const LANES: usize>(self, data: &[u8], dst: &mut [f32]) {
        const { assert!(N.is_power_of_two() && N.trailing_zeros() as usize * LANES == 8 * BYTES) };
        let end_table = HEADER + 2 * self.levels;
        let mut table = [0f32; N];
        for (value, &raw) in table.iter_mut().zip(data[HEADER..end_table].as_chunks::<2>().0) {
            *value = f16::from_le_bytes(raw).to_f32();
        }
        let codes = &data[self.end_scales..self.end_codes];
        let mut literals = data[self.end_codes..].as_chunks::<2>().0.iter();
        let scales = data[end_table..self.end_scales].as_chunks::<2>().0;
        let per_group = self.group / LANES * BYTES;
        debug_assert_eq!(scales.len() * self.group, dst.len());
        debug_assert_eq!(scales.len() * per_group, codes.len());
        for ((group, &raw), packed) in
            dst.chunks_exact_mut(self.group).zip(scales).zip(codes.chunks_exact(per_group))
        {
            let scale = f16::from_le_bytes(raw).to_f32();
            let scaled = scale_table(&table, scale);
            for (out, bytes) in group.as_chunks_mut::<LANES>().0.iter_mut().zip(packed.as_chunks::<BYTES>().0)
            {
                let word = little_word(bytes);
                for (lane, x) in out.iter_mut().enumerate() {
                    let code = (word >> (lane * N.trailing_zeros() as usize)) as usize & (N - 1);
                    // Only the 4- and 5-bit specializations admit escapes.
                    *x = if N <= 32 && code == self.levels {
                        f16::from_le_bytes(*literals.next().expect("validated escape count")).to_f32()
                    } else {
                        scaled[code]
                    };
                }
            }
        }
    }
}

#[inline]
fn little_word<const BYTES: usize>(bytes: &[u8; BYTES]) -> u64 {
    let mut word = [0; 8];
    word[..BYTES].copy_from_slice(bytes);
    u64::from_le_bytes(word)
}

// For each code AND all its bits onto its low bit, then count those bits.
fn count_4bit_escapes(codes: &[u8]) -> usize {
    let (words, tail) = codes.as_chunks::<8>();
    let mut count = 0;
    for &bytes in words {
        let w = u64::from_le_bytes(bytes);
        let pairs = w & (w >> 1);
        count += (pairs & (pairs >> 2) & 0x1111_1111_1111_1111).count_ones() as usize;
    }
    for &byte in tail {
        count += usize::from(byte & 15 == 15) + usize::from(byte >> 4 == 15);
    }
    count
}

fn count_5bit_escapes(codes: &[u8]) -> usize {
    let mut count = 0;
    for bytes in codes.as_chunks::<5>().0 {
        let w = little_word(bytes);
        let pairs = w & (w >> 1);
        count += (pairs & (pairs >> 2) & (w >> 4) & 0x0008_4210_8421).count_ones() as usize;
    }
    count
}

#[inline]
fn scale_table<const N: usize>(table: &[f32; N], scale: f32) -> [f32; N] {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx") && std::is_x86_feature_detected!("f16c") {
        // SAFETY: Both features were detected above.
        return unsafe { scale_f16c(table, scale) };
    }
    table.map(|v| f16::from_f32(v * scale).to_f32())
}

// Multiply in F32, round once to F16, then widen for the destination.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx,f16c")]
unsafe fn scale_f16c<const N: usize>(table: &[f32; N], scale: f32) -> [f32; N] {
    use std::arch::x86_64::*;
    const { assert!(N.is_multiple_of(8)) };
    let mut result = [0.; N];
    let scale = _mm256_set1_ps(scale);
    for (entry, out) in table.as_chunks::<8>().0.iter().zip(result.as_chunks_mut::<8>().0) {
        // SAFETY: Each unaligned load and store spans one full eight-element chunk.
        unsafe {
            let x = _mm256_mul_ps(_mm256_loadu_ps(entry.as_ptr()), scale);
            let h = _mm256_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(x);
            _mm256_storeu_ps(out.as_mut_ptr(), _mm256_cvtph_ps(h));
        }
    }
    result
}
