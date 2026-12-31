//! Preflight and direct CPU expansion of LUT1 blocks to F32 or F16: byte-aligned groups, or almost any with AVX2.
//! Keep the checked scalar reader for other groups and ambiguous inputs.

#[cfg(target_arch = "x86_64")]
use super::avx2;
use super::{HEADER, Packed, Table, TensorInfo, reserve};
use crate::Result;
use folo_core::{Tensor, f16};

/// Borrows the same immutable bytes that passed preflight. Never stores a decoded
/// tensor, a per-group index or even a decoded codebook in the load plan.
pub(in crate::io) struct Checked<'a> {
    block: &'a Packed,
    simd: Option<Simd>,
    data: &'a [u8],
}

/// F32 or F16, the types that weights expand to.
pub(in crate::io) trait Value: Copy + Default {
    fn from_half(v: f16) -> Self;
    #[cfg(target_arch = "x86_64")]
    fn view(out: &mut [Self; 32]) -> View<'_>;
}

#[cfg(target_arch = "x86_64")]
pub(in crate::io) enum View<'a> {
    F32(&'a mut [f32; 32]),
    F16(&'a mut [f16; 32]),
}

impl Value for f32 {
    fn from_half(v: f16) -> Self {
        v.to_f32()
    }

    #[cfg(target_arch = "x86_64")]
    fn view(out: &mut [Self; 32]) -> View<'_> {
        View::F32(out)
    }
}

impl Value for f16 {
    fn from_half(v: f16) -> Self {
        v
    }

    #[cfg(target_arch = "x86_64")]
    fn view(out: &mut [Self; 32]) -> View<'_> {
        View::F16(out)
    }
}

/// Exists only on processors with AVX2 and F16C.
#[derive(Debug, Clone, Copy)]
pub(super) struct Simd(());

impl Simd {
    pub(super) fn detect() -> Option<Self> {
        #[cfg(target_arch = "x86_64")]
        let found = std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("f16c");
        #[cfg(not(target_arch = "x86_64"))]
        let found = false;
        found.then_some(Self(()))
    }
}

impl Packed {
    /// Validate before the first write. A valid block returns `None` if it needs
    /// the general decoder during the copy pass.
    pub(in crate::io) fn validate<'a>(&'a self, data: &'a [u8]) -> Result<Option<Checked<'a>>> {
        self.validate_with(Simd::detect(), data)
    }

    /// [`Self::validate`] for an expansion with or without vector instructions.
    pub(super) fn validate_with<'a>(
        &'a self,
        simd: Option<Simd>,
        data: &'a [u8],
    ) -> Result<Option<Checked<'a>>> {
        let checked = self.checked(simd, data);
        if let (Self::Lookup(table), None) = (self, &checked) {
            // In particular, an overflowing table entry may never be used with
            // that scale. Resolve this and report errors in scalar encounter order.
            table.validate_bytes(data)?;
        }
        Ok(checked)
    }

    /// `None` if the block is invalid or needs the general decoder.
    pub(super) fn checked<'a>(&'a self, simd: Option<Simd>, data: &'a [u8]) -> Option<Checked<'a>> {
        let direct = match self {
            Self::Lookup(table) => table.can_expand(simd, data),
            Self::ZeroStrip => true,
        };
        direct.then_some(Checked { block: self, simd, data })
    }
}

impl Checked<'_> {
    /// Expand a preflighted block into a new F16 tensor.
    pub(in crate::io) fn tensor(&self, info: &TensorInfo) -> Result<Tensor> {
        let mut values = reserve(info)?;
        values.resize(info.numel(), f16::ZERO);
        self.expand(&mut values);
        Ok(Tensor::from_vec(values, info.shape.as_slice())?)
    }

    /// Expand a preflighted block into its shape-matched destination.
    pub(in crate::io) fn expand<T: Value>(&self, dst: &mut [T]) {
        match (*self.block, self.simd) {
            (Packed::ZeroStrip, _) => dst.fill(T::default()),
            #[cfg(target_arch = "x86_64")]
            // SAFETY: a `Simd` proves that this processor has AVX2 and F16C.
            (Packed::Lookup(t), Some(_)) => unsafe {
                match t.bits {
                    4 => avx2::expand::<4, T>(t.sections(self.data), t.group, dst),
                    5 => avx2::expand::<5, T>(t.sections(self.data), t.group, dst),
                    6 => avx2::expand::<6, T>(t.sections(self.data), t.group, dst),
                    8 => avx2::expand_bytes(t.sections(self.data), t.group, dst),
                    _ => unreachable!("checked LUT1 code width"),
                }
            },
            (Packed::Lookup(t), _) => match t.bits {
                4 => t.expand::<16, 1, 2, T>(self.data, dst),
                5 => t.expand::<32, 5, 8, T>(self.data, dst),
                6 => t.expand::<64, 3, 4, T>(self.data, dst),
                8 => t.expand::<256, 1, 1, T>(self.data, dst),
                _ => unreachable!("checked LUT1 code width"),
            },
        }
    }
}

/// The parts of a block after its header. Values are F16.
pub(super) struct Sections<'a> {
    pub book: &'a [[u8; 2]],
    pub scales: &'a [[u8; 2]],
    pub codes: &'a [u8],
    pub literals: &'a [[u8; 2]],
}

impl Table {
    fn sections(self, data: &[u8]) -> Sections<'_> {
        let end_book = HEADER + 2 * self.levels;
        Sections {
            book: data[HEADER..end_book].as_chunks().0,
            scales: data[end_book..self.end_scales].as_chunks().0,
            codes: &data[self.end_scales..self.end_codes],
            literals: data[self.end_codes..].as_chunks().0,
        }
    }

    fn can_expand(self, simd: Option<Simd>, data: &[u8]) -> bool {
        // Amortize table construction. The portable loop also needs whole code words, so whole bytes, per group.
        // Parse already checked section sizes and ruled out tails without escapes.
        let bits = usize::from(self.bits);
        let suited = match simd {
            Some(_) => self.group >= 16,
            None => self.group >= 64 && (self.group * bits).is_multiple_of(8),
        };
        if !suited {
            return false;
        }
        let Sections { book, scales, codes, literals } = self.sections(data);
        // Bits of the last byte that hold codes, or none if all do.
        let used = scales.len() * self.group * bits % 8;
        if used > 0 && codes.last().is_some_and(|last| last >> used != 0) {
            return false;
        }
        let escapes = match (self.bits, self.levels, simd) {
            (4, 16, _) | (5, 32, _) | (6, 64, _) | (8, 256, _) => 0,
            #[cfg(target_arch = "x86_64")]
            // SAFETY: a `Simd` proves that this processor has AVX2.
            (4, 15, Some(_)) => unsafe { avx2::count_escapes::<4>(codes) },
            #[cfg(target_arch = "x86_64")]
            // SAFETY: as above.
            (5, 31, Some(_)) => unsafe { avx2::count_escapes::<5>(codes) },
            (4, 15, _) => count_4bit_escapes(codes),
            (5, 31, _) => count_5bit_escapes(codes),
            _ => return false,
        };
        // Absolute F16 bit patterns are ordered by magnitude, with infinities and NaNs last.
        let largest = |raw: &[[u8; 2]]| raw.iter().fold(0, |max, &v| max.max(u16::from_le_bytes(v) & 0x7fff));
        if escapes != literals.len() || largest(literals) > f16::MAX.to_bits() {
            return false;
        }

        // Also catches unreferenced coefficients.
        let coeff = largest(book);
        let mut scale = 0;
        for &raw in scales {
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

    fn expand<const N: usize, const BYTES: usize, const LANES: usize, T: Value>(
        self,
        data: &[u8],
        dst: &mut [T],
    ) {
        const { assert!(N.is_power_of_two() && N.trailing_zeros() as usize * LANES == 8 * BYTES) };
        let Sections { book, scales, codes, literals } = self.sections(data);
        let mut table = [0f32; N];
        for (value, &raw) in table.iter_mut().zip(book) {
            *value = f16::from_le_bytes(raw).to_f32();
        }
        let mut literals = literals.iter();
        let per_group = self.group / LANES * BYTES;
        debug_assert_eq!(scales.len() * self.group, dst.len());
        debug_assert_eq!(scales.len() * per_group, codes.len());
        for ((group, &raw), packed) in
            dst.chunks_exact_mut(self.group).zip(scales).zip(codes.chunks_exact(per_group))
        {
            let scale = f16::from_le_bytes(raw).to_f32();
            let round = |v: f32| T::from_half(f16::from_f32(v * scale));
            // The packer makes groups of up to 128 weights, for which 256 products take longer than one per weight.
            let scaled = if N < 256 { table.map(round) } else { [T::default(); N] };
            for (out, bytes) in group.as_chunks_mut::<LANES>().0.iter_mut().zip(packed.as_chunks::<BYTES>().0)
            {
                let word = little_word(bytes);
                for (lane, x) in out.iter_mut().enumerate() {
                    let code = (word >> (lane * N.trailing_zeros() as usize)) as usize & (N - 1);
                    // Only the 4- and 5-bit specializations admit escapes.
                    *x = if N <= 32 && code == self.levels {
                        T::from_half(f16::from_le_bytes(*literals.next().expect("validated escape count")))
                    } else if N < 256 {
                        scaled[code]
                    } else {
                        round(table[code])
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
