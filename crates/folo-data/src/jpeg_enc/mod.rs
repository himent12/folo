//! Baseline JPEG encoding with AVX2: the bytes of the `image` crate's encoder, many times faster.
//!
//! **Same bytes as `image`.** The colour conversion, the forward DCT and the rounding of the quantizer are integer
//! forms of what `image` computes, and the headers and the Huffman and quantization tables are read from a file it
//! writes, so its choices stay the only definition. `tests.rs` compares whole files. CPUs without AVX2, and sizes no
//! JPEG can have, are left to `image` ([`encode`] returns `None`).
//!
//! `kernels.rs` turns two blocks of pixels at a time into quantized coefficients. This file codes them. Rows of blocks
//! are coded in bands, several at once for a large image. A band is a plain bit string, and [`Scan`] joins the bands
//! bit by bit, so the file does not depend on the number of threads.
//!
//! The forward DCT is based in part on the work of the Independent JPEG Group (`NOTICE.md`).

mod kernels;
#[cfg(test)]
mod tests;

use kernels::{Coefficients, PAIR_BYTES, Quantizer, SLOT};
use rayon::prelude::*;
use std::ops::Range;
use std::sync::OnceLock;

/// Pixel rows coded as one task when several threads share an image, a multiple of 8.
const BAND_ROWS: usize = 64;
/// RGB bytes below which one thread codes the whole image.
const PARALLEL_BYTES: usize = 256 << 10;
/// Most bytes one block can take: 22 bits of DC and 63 coefficients of 26 bits each.
const BLOCK_BYTES: usize = 208;

/// Codes by `run of zeros << 4 | size of the value`: the Huffman code, shifted left to leave room for the value's bits,
/// above the length of both in the low 5 bits.
type Codes = [u32; 256];

/// All that depends on the quality alone: the header up to the scan, and the tables it declares for luma and chroma.
struct Format {
    header: Vec<u8>,
    /// Where the header holds the height and the width.
    size_at: usize,
    quantizers: [Quantizer; 2],
    dc: [Codes; 2],
    ac: [Codes; 2],
}

impl Format {
    /// The format of a `quality` from 1 to 100, made once.
    fn get(quality: u8) -> Option<&'static Format> {
        static FORMATS: [OnceLock<Option<Box<Format>>>; 100] = [const { OnceLock::new() }; 100];
        let slot = FORMATS.get(usize::from(quality).checked_sub(1)?)?;
        slot.get_or_init(|| Self::new(quality).map(Box::new)).as_deref()
    }

    /// Reads the tables of a small file that `image` writes.
    fn new(quality: u8) -> Option<Self> {
        let mut header = Vec::new();
        image::codecs::jpeg::JpegEncoder::new_with_quality(&mut header, quality)
            .encode(&[0; 192], 8, 8, image::ExtendedColorType::Rgb8)
            .ok()?;
        let mut quantizers = [Quantizer::default(), Quantizer::default()];
        let (mut dc, mut ac) = ([[0; 256]; 2], [[0; 256]; 2]);
        let (mut at, mut size_at) = (2, None);
        // Any other layout than the one this encoder writes is left to `image`: every table once, in a segment of its
        // own, one sample of each component per pixel, and the first tables for luma, the second for chroma.
        let mut tables_read = Vec::new();
        loop {
            let &[0xFF, marker, hi, lo] = header.get(at..at + 4)? else { return None };
            let end = at + 2 + usize::from(u16::from_be_bytes([hi, lo]));
            let body = header.get(at + 4..end)?;
            match marker {
                0xC0 => {
                    let &[8, _, _, _, _, 3, _, 0x11, 0, _, 0x11, 1, _, 0x11, 1] = body else { return None };
                    size_at = Some(at + 5);
                }
                0xDB => {
                    let (&table, steps) = body.split_first()?;
                    *quantizers.get_mut(usize::from(table))? = Quantizer::new(steps.try_into().ok()?);
                    tables_read.push((marker, table));
                }
                0xC4 => {
                    let (&table, codes) = body.split_first()?;
                    let tables = match table >> 4 {
                        0 => &mut dc,
                        1 => &mut ac,
                        _ => return None,
                    };
                    read_codes(codes, tables.get_mut(usize::from(table & 15))?)?;
                    tables_read.push((marker, table));
                }
                0xDA => {
                    let &[3, _, 0, _, 0x11, _, 0x11, 0, 63, 0] = body else { return None };
                    tables_read.sort_unstable();
                    let all = [(0xC4, 0), (0xC4, 1), (0xC4, 0x10), (0xC4, 0x11), (0xDB, 0), (0xDB, 1)];
                    if tables_read != all {
                        return None;
                    }
                    header.truncate(end);
                    return Some(Format { header, size_at: size_at?, quantizers, dc, ac });
                }
                // Application data and comments.
                0xE0..=0xEF | 0xFE => {}
                _ => return None,
            }
            at = end;
        }
    }
}

/// Reads a Huffman table: how many codes there are of each length, then their symbols in order. `None` if it does not
/// have as many symbols as codes.
fn read_codes(table: &[u8], codes: &mut Codes) -> Option<()> {
    let (counts, symbols) = table.split_at_checked(16)?;
    let (mut symbols, mut code) = (symbols.iter(), 0u32);
    for (&count, length) in counts.iter().zip(1u32..) {
        for _ in 0..count {
            let symbol = *symbols.next()?;
            let size = u32::from(symbol & 15);
            codes[usize::from(symbol)] = code << (size + 5) | (length + size);
            code += 1;
        }
        code <<= 1;
    }
    symbols.next().is_none().then_some(())
}

/// Packed RGB rows, `stride` bytes each.
struct Pixels<'a> {
    rgb: &'a [u8],
    width: usize,
    height: usize,
    stride: usize,
}

/// The coded blocks of some rows: whole bytes, without the zero that follows each `0xFF` in a file, and the last
/// `spare` (fewer than 8) bits at the top of `pending`.
struct Band {
    bytes: Vec<u8>,
    pending: u64,
    spare: u32,
}

impl Pixels<'_> {
    /// The coefficients of the blocks at `x` and `x + 8` in the row of blocks at `y`. Past the edges the last pixel
    /// repeats.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn pair(&self, x: usize, y: usize, format: &Format, out: &mut [Coefficients; 3]) {
        let row = |dy: usize| &self.rgb[(y + dy).min(self.height - 1) * self.stride..][..self.stride];
        if self.width - x >= 16 {
            let rows = std::array::from_fn(|dy| {
                row(dy)[3 * x..][..PAIR_BYTES].try_into().expect("a slice of that length")
            });
            return kernels::transform(rows, &format.quantizers, out);
        }
        let mut edge = [[0u8; PAIR_BYTES]; 8];
        for (dy, out) in edge.iter_mut().enumerate() {
            let shown = &row(dy)[3 * x..];
            let last = [shown[shown.len() - 3], shown[shown.len() - 2], shown[shown.len() - 1]];
            out[..shown.len()].copy_from_slice(shown);
            out[shown.len()..].as_chunks_mut::<3>().0.fill(last);
        }
        kernels::transform(edge.each_ref(), &format.quantizers, out);
    }

    /// Codes the rows of blocks that start at pixel rows `rows`.
    #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
    fn band(&self, rows: Range<usize>, format: &Format) -> Band {
        let mut out = [Coefficients::ZERO; 3];
        // A DC value is coded as its difference from the block before.
        let mut dc = [0i32; 3];
        if rows.start > 0 {
            let last = (self.width - 1) / 8;
            self.pair(last / 2 * 16, rows.start - 8, format, &mut out);
            dc = out.each_ref().map(|c| c.dc(last % 2));
        }
        let mut bytes: Vec<u8> = Vec::with_capacity(self.stride * rows.len() / 6);
        let (mut pending, mut spare) = (0, 0);
        for y in rows.step_by(8) {
            bytes.reserve(3 * self.width.div_ceil(8) * BLOCK_BYTES + 8);
            let used = bytes.len();
            // SAFETY: `used` is within the allocation.
            let mut bits = Bits { at: unsafe { bytes.as_mut_ptr().add(used) }, pending, len: spare };
            for x in (0..self.width).step_by(16) {
                self.pair(x, y, format, &mut out);
                for side in 0..(self.width - x).div_ceil(8).min(2) {
                    for (c, (coefs, dc)) in out.iter().zip(&mut dc).enumerate() {
                        let t = c.min(1);
                        // SAFETY: room for BLOCK_BYTES more per block of this row, and 8 for the last write, is
                        // reserved above.
                        unsafe { bits.block(coefs, side, dc, &format.dc[t], &format.ac[t]) };
                    }
                }
            }
            (pending, spare) = (bits.pending, bits.len);
            // SAFETY: `block` has written all bytes from `used` to `at`, inside what is reserved.
            unsafe { bytes.set_len(bits.at.offset_from_unsigned(bytes.as_ptr())) };
        }
        Band { bytes, pending, spare }
    }
}

/// A bit string being written to memory.
struct Bits {
    /// Where the next byte goes.
    at: *mut u8,
    /// Bits not written yet, from the top. Zeros follow them.
    pending: u64,
    /// How many those are, fewer than 8.
    len: u32,
}

impl Bits {
    /// Appends a code from [`Codes`] with the bits of its value, `low`.
    ///
    /// # Safety
    /// 8 bytes at `at` must be writable.
    #[inline(always)]
    unsafe fn put(&mut self, code: u32, low: u32) {
        self.len += code & 31;
        self.pending |= u64::from(code >> 5 | low) << (64 - self.len);
        // SAFETY: the caller vouches for the 8 bytes, of which `at` passes at most 4.
        unsafe {
            self.at.cast::<u64>().write_unaligned(self.pending.to_be());
            self.at = self.at.add((self.len >> 3) as usize);
        }
        self.pending <<= self.len & !7;
        self.len &= 7;
    }

    /// Appends one block. `dc` is the DC value of the block before, and becomes this one's.
    ///
    /// # Safety
    /// [`BLOCK_BYTES`] + 8 bytes at `at` must be writable.
    #[inline]
    #[target_feature(enable = "bmi1,bmi2,lzcnt")]
    unsafe fn block(&mut self, coefs: &Coefficients, side: usize, dc: &mut i32, dcs: &Codes, acs: &Codes) {
        let value = coefs.dc(side);
        let diff = value - std::mem::replace(dc, value);
        let size = 32 - diff.unsigned_abs().leading_zeros();
        let low = (diff + (diff >> 31)) as u32 & ((1 << size) - 1);
        // SAFETY: `BLOCK_BYTES` counts the longest codes of all 64 coefficients, here and below.
        unsafe { self.put(dcs[(size & 15) as usize], low) };
        let (mut nonzero, mut last) = (coefs.nonzero[side] & !1, 0);
        while nonzero != 0 {
            let k = nonzero.trailing_zeros();
            nonzero &= nonzero - 1;
            let mut run = k - last - 1;
            last = k;
            while run > 15 {
                unsafe { self.put(acs[0xF0], 0) };
                run -= 16;
            }
            let at = (usize::from(SLOT[k as usize]) + 8 * side) % 128;
            let size = 32 - u32::from(coefs.magnitude[at]).leading_zeros();
            let low = coefs.bits[at] as u32 & ((1 << size) - 1);
            unsafe { self.put(acs[(run << 4 | size) as usize % 256], low) };
        }
        if last != 63 {
            unsafe { self.put(acs[0], 0) };
        }
    }
}

/// The scan of a file: bits in reading order, with a zero after each byte that is `0xFF`.
struct Scan {
    file: Vec<u8>,
    /// The last `len` (fewer than 8) bits, at the bottom.
    pending: u64,
    len: u32,
}

impl Scan {
    fn byte(&mut self, b: u8) {
        self.file.push(b);
        if b == 0xFF {
            self.file.push(0);
        }
    }

    /// Appends the top `n` bits of `bits`, a multiple of 8 for a full run of bytes. The others are zero.
    #[inline]
    fn bits(&mut self, bits: u64, n: u32) {
        let word = if self.len == 0 { bits } else { self.pending << (64 - self.len) | bits >> self.len };
        let total = self.len + n;
        if n == 64 {
            // The right side has the top bit of every byte that is 0xFF, and possibly of others.
            if word & 0x8080_8080_8080_8080 & !word.wrapping_add(0x0101_0101_0101_0101) == 0 {
                self.file.extend_from_slice(&word.to_be_bytes());
            } else {
                word.to_be_bytes().into_iter().for_each(|b| self.byte(b));
            }
            self.pending = bits & ((1 << self.len) - 1);
            return;
        }
        debug_assert!(total <= 64);
        (0..total / 8).for_each(|i| self.byte((word >> (56 - 8 * i)) as u8));
        self.len = total % 8;
        self.pending = if self.len == 0 { 0 } else { word << (total - self.len) >> (64 - self.len) };
    }

    fn band(&mut self, band: &Band) {
        let (words, rest) = band.bytes.as_chunks();
        for &word in words {
            self.bits(u64::from_be_bytes(word), 64);
        }
        rest.iter().for_each(|&b| self.bits(u64::from(b) << 56, 8));
        self.bits(band.pending, band.spare);
    }

    /// Fills the last byte with ones and ends the file.
    fn finish(mut self) -> Vec<u8> {
        if self.len > 0 {
            self.byte(((self.pending as u32) << (8 - self.len)) as u8 | 0xFF >> self.len);
        }
        self.file.extend_from_slice(&[0xFF, 0xD9]);
        self.file
    }
}

/// Whether this CPU has the instructions [`encode`] needs.
fn supported() -> bool {
    static CPU: OnceLock<bool> = OnceLock::new();
    *CPU.get_or_init(|| {
        std::is_x86_feature_detected!("avx2")
            && std::is_x86_feature_detected!("bmi1")
            && std::is_x86_feature_detected!("bmi2")
            && std::is_x86_feature_detected!("lzcnt")
    })
}

/// A baseline 4:4:4 JPEG of packed `rgb` rows, or `None` when `image` has to write it, or to say what is wrong.
pub(crate) fn encode(rgb: &[u8], width: u32, height: u32, quality: u8) -> Option<Vec<u8>> {
    let size = [u16::try_from(height).ok()?, u16::try_from(width).ok()?];
    let (width, height) = (width as usize, height as usize);
    if !supported() || width == 0 || height == 0 || rgb.len() != 3 * width * height {
        return None;
    }
    let format = Format::get(quality)?;
    let pixels = Pixels { rgb, width, height, stride: 3 * width };
    // SAFETY: the CPU has every feature `band` is compiled for.
    let band = |rows: Range<usize>| unsafe { pixels.band(rows, format) };
    let bands: Vec<Band> = if rgb.len() < PARALLEL_BYTES || crate::par::is_serial() {
        vec![band(0..height)]
    } else {
        let starts = (0..height.div_ceil(BAND_ROWS)).into_par_iter().map(|i| i * BAND_ROWS);
        starts.map(|y| band(y..height.min(y + BAND_ROWS))).collect()
    };
    let coded: usize = bands.iter().map(|b| b.bytes.len()).sum();
    let mut file = Vec::with_capacity(format.header.len() + coded + coded / 64 + 16);
    file.extend_from_slice(&format.header);
    file[format.size_at..format.size_at + 4].copy_from_slice(size.map(u16::to_be_bytes).as_flattened());
    let mut scan = Scan { file, pending: 0, len: 0 };
    bands.iter().for_each(|b| scan.band(b));
    Some(scan.finish())
}
