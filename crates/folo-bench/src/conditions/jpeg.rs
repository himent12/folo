//! The canonical JPEG's encoder: the exact bytes of the `image` crate's baseline encoder, several times faster.
//!
//! It transforms eight blocks at a time in integers and codes bands of rows in parallel. The bands are joined bit
//! by bit, so the bytes do not depend on the thread count. The quantization and Huffman tables are read from a
//! file `image` writes, and the tests compare whole files with `image`, so a new version of it cannot drift away
//! unnoticed (every benchmark's fingerprint depends on these bytes, see [`crate::ENGINE_VERSION`]).
//!
//! The forward DCT is based in part on the work of the Independent JPEG Group (`NOTICE.md`).

use rayon::prelude::*;

/// Blocks transformed at once, a count the compiler turns into SIMD lanes.
const LANES: usize = 8;
type Lanes = [i32; LANES];
type Block = [i16; 64];
/// Pixel rows coded as one task, a multiple of 8.
const BAND: usize = 64;
/// Adds one half before the 16-bit shifts of the colour transform, less the last bit as `image` does.
const HALF: i32 = (1 << 15) - 1;

/// Position in the block (row by row) of each coefficient in scan order.
const ZIGZAG: [u8; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6, 7,
    14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59, 52, 45, 38, 31, 39,
    46, 53, 60, 61, 54, 47, 55, 62, 63,
];

/// Quantization of one component: `(magnitude + half) * reciprocal >> 20` is the rounded quotient.
#[derive(Clone, Copy)]
struct Quantizer {
    half: [i32; 64],
    reciprocal: [i32; 64],
}

impl Quantizer {
    #[inline(always)]
    fn apply(&self, i: usize, dct: i32) -> i16 {
        let sign = dct >> 31;
        // The transform scales by 8. Its largest magnitude times the reciprocal of 1 still fits 32 bits unsigned.
        let magnitude = ((dct ^ sign) - sign) >> 3;
        let q = ((magnitude + self.half[i]) as u32).wrapping_mul(self.reciprocal[i] as u32) >> 20;
        ((q as i32 ^ sign) - sign) as i16
    }
}

/// Huffman codes by symbol: the code above its length in the low 8 bits.
type Codes = [u32; 256];

/// Everything before the scan, and the tables it declares for luma and chroma.
struct Format {
    header: Vec<u8>,
    size_at: usize,
    quantizers: [Quantizer; 2],
    dc: [Codes; 2],
    ac: [Codes; 2],
}

impl Format {
    /// Reads the tables from a small image encoded by `image`, so its choices stay the only definition.
    fn new(quality: u8) -> Option<Self> {
        let mut header = Vec::new();
        image::codecs::jpeg::JpegEncoder::new_with_quality(&mut header, quality)
            .encode(&[0; 192], 8, 8, image::ExtendedColorType::Rgb8)
            .ok()?;
        let mut quantizers = [Quantizer { half: [0; 64], reciprocal: [0; 64] }; 2];
        let (mut dc, mut ac) = ([[0; 256]; 2], [[0; 256]; 2]);
        let (mut at, mut size_at) = (2, None);
        loop {
            let &[0xFF, marker, hi, lo] = header.get(at..at + 4)? else { return None };
            let end = at + 2 + usize::from(u16::from_be_bytes([hi, lo]));
            let body = header.get(at + 4..end)?;
            match marker {
                0xC0 => size_at = Some(at + 5),
                0xDB => {
                    let table = quantizers.get_mut(usize::from(*body.first()?))?;
                    for (&q, &i) in body.get(1..65)?.iter().zip(&ZIGZAG) {
                        table.half[i as usize] = i32::from(q) / 2;
                        table.reciprocal[i as usize] = (1 << 20) / i32::from(q.max(1)) + 1;
                    }
                }
                0xC4 => {
                    let class = *body.first()?;
                    let tables = if class >> 4 == 0 { &mut dc } else { &mut ac };
                    let codes = tables.get_mut(usize::from(class & 15))?;
                    let mut symbols = body.get(17..)?.iter();
                    let mut code = 0;
                    for (&count, length) in body[1..17].iter().zip(1..) {
                        for &symbol in symbols.by_ref().take(usize::from(count)) {
                            codes[usize::from(symbol)] = code << 8 | length;
                            code += 1;
                        }
                        code <<= 1;
                    }
                }
                _ => {}
            }
            at = end;
            if marker == 0xDA {
                break;
            }
        }
        header.truncate(at);
        Some(Self { header, size_at: size_at?, quantizers, dc, ac })
    }
}

#[inline(always)]
fn lanes(f: impl Fn(usize) -> i32) -> Lanes {
    std::array::from_fn(f)
}

/// The 8-point forward DCT of libjpeg's `jfdctint.c`: rows first (`ROWS`, with samples shifted to a zero
/// mean and two extra bits of precision), then columns.
#[inline(always)]
fn dct<const ROWS: bool>(s: [Lanes; 8]) -> [Lanes; 8] {
    let (half, shift) = if ROWS { (1 << 10, 11) } else { (1 << 14, 15) };
    let add = |a: Lanes, b: Lanes| lanes(|i| a[i] + b[i]);
    let sub = |a: Lanes, b: Lanes| lanes(|i| a[i] - b[i]);
    let (s0, s1, s2, s3) = (add(s[0], s[7]), add(s[1], s[6]), add(s[2], s[5]), add(s[3], s[4]));
    let (d0, d1, d2, d3) = (sub(s[0], s[7]), sub(s[1], s[6]), sub(s[2], s[5]), sub(s[3], s[4]));
    let (e0, e1, e2, e3) = (add(s0, s3), add(s1, s2), sub(s0, s3), sub(s1, s2));
    let o0 = lanes(|i| if ROWS { (e0[i] + e1[i] - 1024) << 2 } else { (e0[i] + e1[i] + 2) >> 2 });
    let o4 = lanes(|i| if ROWS { (e0[i] - e1[i]) << 2 } else { (e0[i] - e1[i] + 2) >> 2 });
    let z = lanes(|i| (e2[i] + e3[i]) * 4433 + half);
    let o2 = lanes(|i| (z[i] + e2[i] * 6270) >> shift);
    let o6 = lanes(|i| (z[i] - e3[i] * 15137) >> shift);
    let (a, b) = (add(d0, d2), add(d1, d3));
    // `image` rounds the odd half of both passes with the constant of the first.
    let z = lanes(|i| (a[i] + b[i]) * 9633 + (1 << 10));
    let a = lanes(|i| a[i] * -3196 + z[i]);
    let b = lanes(|i| b[i] * -16069 + z[i]);
    let z = lanes(|i| (d0[i] + d3[i]) * -7373);
    let o1 = lanes(|i| (d0[i] * 12299 + z[i] + a[i]) >> shift);
    let o7 = lanes(|i| (d3[i] * 2446 + z[i] + b[i]) >> shift);
    let z = lanes(|i| (d1[i] + d2[i]) * -20995);
    let o3 = lanes(|i| (d1[i] * 25172 + z[i] + b[i]) >> shift);
    let o5 = lanes(|i| (d2[i] * 16819 + z[i] + a[i]) >> shift);
    [o0, o1, o2, o3, o4, o5, o6, o7]
}

/// Transforms and quantizes the next [`LANES`] blocks of 8 `rows` of samples, into scan order.
#[inline(always)]
fn transform(rows: [&[u8; 8 * LANES]; 8], quantizer: &Quantizer, out: &mut [Block; LANES]) {
    let rows = rows.map(|row| dct::<true>(std::array::from_fn(|x| lanes(|b| row[b * 8 + x].into()))));
    let columns: [_; 8] = std::array::from_fn(|x| dct::<false>(std::array::from_fn(|y| rows[y][x])));
    let quantized: [[i16; LANES]; 64] = std::array::from_fn(|i| {
        let dct = &columns[i % 8][i / 8];
        std::array::from_fn(|b| quantizer.apply(i, dct[b]))
    });
    for (k, &i) in ZIGZAG.iter().enumerate() {
        for (block, &value) in out.iter_mut().zip(&quantized[i as usize]) {
            block[k] = value;
        }
    }
}

#[inline(always)]
fn ycbcr(p: &[u8; 3]) -> [u8; 3] {
    let [r, g, b] = p.map(i32::from);
    let y = 19595 * r + 38469 * g + 7471 * b + HALF;
    let cb = -11059 * r - 21709 * g + 32768 * b + (128 << 16) + HALF;
    let cr = 32768 * r - 27439 * g - 5329 * b + (128 << 16) + HALF;
    [y, cb, cr].map(|v| (v >> 16) as u8)
}

/// Bits in reading order, collected in words of 32. Stuffs a zero after each 0xFF when `STUFF` is set.
struct Bits<const STUFF: bool> {
    bytes: Vec<u8>,
    pending: u64,
    len: u32,
}

impl<const STUFF: bool> Bits<STUFF> {
    fn new(bytes: Vec<u8>) -> Self {
        Self { bytes, pending: 0, len: 0 }
    }

    /// Appends the low `len` (at most 32) bits of `bits`, whose other bits are zero.
    #[inline(always)]
    fn put(&mut self, bits: u32, len: u32) {
        self.pending = self.pending << len | u64::from(bits);
        self.len += len;
        if self.len >= 32 {
            self.len -= 32;
            let word = (self.pending >> self.len) as u32;
            // The right side has the top bit of every byte that is 0xFF, and possibly of others.
            if !STUFF || word & 0x8080_8080 & !word.wrapping_add(0x0101_0101) == 0 {
                self.bytes.extend_from_slice(&word.to_be_bytes());
            } else {
                word.to_be_bytes().into_iter().for_each(|b| self.byte(b));
            }
        }
    }

    fn byte(&mut self, b: u8) {
        self.bytes.push(b);
        if STUFF && b == 0xFF {
            self.bytes.push(0);
        }
    }

    /// Appends the Huffman code of `symbol << 4 | size of value`, then the bits of `value`.
    #[inline(always)]
    fn code(&mut self, codes: &Codes, run: u32, value: i32) {
        let size = 32 - value.unsigned_abs().leading_zeros();
        let low = (value + (value >> 31)) as u32 & ((1 << size) - 1);
        let entry = codes[(run << 4 | size) as usize];
        self.put(entry >> 8 << size | low, (entry & 0xFF) + size);
    }

    #[inline(always)]
    fn block(&mut self, block: &Block, previous_dc: i16, dc: &Codes, ac: &Codes) {
        self.code(dc, 0, i32::from(block[0]) - i32::from(previous_dc));
        let mut nonzero = 0u64;
        for (k, &c) in block.iter().enumerate() {
            nonzero |= u64::from(c != 0) << k;
        }
        nonzero &= !1;
        let mut last = 0;
        while nonzero != 0 {
            let k = nonzero.trailing_zeros();
            nonzero &= nonzero - 1;
            let mut run = k - last - 1;
            last = k;
            while run > 15 {
                self.code(ac, 15, 0);
                run -= 16;
            }
            self.code(ac, run, block[k as usize].into());
        }
        if last != 63 {
            self.code(ac, 0, 0);
        }
    }
}

struct Pixels<'a> {
    rgb: &'a [[u8; 3]],
    width: usize,
    height: usize,
}

impl Pixels<'_> {
    /// Row `y`, or the last one below the image.
    fn row(&self, y: usize) -> &[[u8; 3]] {
        let y = y.min(self.height - 1);
        &self.rgb[y * self.width..][..self.width]
    }

    /// The quantized DC values of the last block in the row of blocks at `y`. The DC of this DCT is exact.
    fn last_dc(&self, y: usize, format: &Format) -> [i16; 3] {
        let mut sums = [-128 * 64; 3];
        for row in (y..y + 8).map(|y| self.row(y)) {
            let from = (self.width - 1) / 8 * 8;
            for x in from..from + 8 {
                let p = ycbcr(&row[x.min(self.width - 1)]);
                sums = std::array::from_fn(|c| sums[c] + i32::from(p[c]));
            }
        }
        std::array::from_fn(|c| format.quantizers[c.min(1)].apply(0, sums[c]))
    }

    /// Encodes the rows of blocks that start at pixel rows `from..to`.
    #[inline(always)]
    fn band(&self, from: usize, to: usize, format: &Format) -> Bits<false> {
        let blocks = self.width.div_ceil(8);
        let groups = blocks.div_ceil(LANES);
        let stride = groups * 8 * LANES;
        let mut samples = vec![0u8; 3 * 8 * stride];
        let mut coefficients = vec![[[0i16; 64]; LANES]; 3 * groups];
        let mut bits = Bits::new(Vec::with_capacity(self.width * (to - from) / 2));
        let mut previous = if from == 0 { [0; 3] } else { self.last_dc(from - 8, format) };
        for y in (from..to).step_by(8) {
            for (dy, planes) in samples.chunks_exact_mut(3 * stride).enumerate() {
                let (luma, chroma) = planes.split_at_mut(stride);
                let (cb, cr) = chroma.split_at_mut(stride);
                let row = self.row(y + dy);
                for (((p, y), cb), cr) in row.iter().zip(&mut *luma).zip(&mut *cb).zip(&mut *cr) {
                    [*y, *cb, *cr] = ycbcr(p);
                }
                for plane in [luma, cb, cr] {
                    let edge = plane[self.width - 1];
                    plane[self.width..].fill(edge);
                }
            }
            for (c, coefficients) in coefficients.chunks_exact_mut(groups).enumerate() {
                for (g, out) in coefficients.iter_mut().enumerate() {
                    let rows = std::array::from_fn(|dy| {
                        let at = (3 * dy + c) * stride + g * 8 * LANES;
                        samples[at..at + 8 * LANES].try_into().expect("a full group of blocks")
                    });
                    transform(rows, &format.quantizers[c.min(1)], out);
                }
            }
            let coefficients = coefficients.as_flattened();
            for b in 0..blocks {
                for (c, previous) in previous.iter_mut().enumerate() {
                    let (block, t) = (&coefficients[c * groups * LANES + b], c.min(1));
                    bits.block(block, *previous, &format.dc[t], &format.ac[t]);
                    *previous = block[0];
                }
            }
        }
        bits
    }
}

/// A baseline 4:4:4 JPEG of packed `rgb` rows. `None` for a size a JPEG cannot have.
pub(super) fn encode(rgb: &[u8], width: usize, height: usize, quality: u8) -> Option<Vec<u8>> {
    let size = [u16::try_from(height).ok()?, u16::try_from(width).ok()?].map(u16::to_be_bytes);
    let pixels = Pixels { rgb: rgb.as_chunks().0, width, height };
    if width == 0 || height == 0 || pixels.rgb.len() < width * height {
        return None;
    }
    let format = Format::new(quality)?;
    let bands: Vec<_> = (0..height.div_ceil(BAND))
        .into_par_iter()
        .map(|band| pixels.band(band * BAND, height.min((band + 1) * BAND), &format))
        .collect();
    let mut out = format.header;
    out[format.size_at..format.size_at + 4].copy_from_slice(size.as_flattened());
    let coded: usize = bands.iter().map(|band| band.bytes.len()).sum();
    out.reserve(coded + coded / 64 + 16);
    let mut scan = Bits::<true>::new(out);
    for band in bands {
        for &word in band.bytes.as_chunks().0 {
            scan.put(u32::from_be_bytes(word), 32);
        }
        scan.put(band.pending as u32 & ((1 << band.len) - 1), band.len);
    }
    // Ones pad the last byte.
    scan.put(0x7F, 7);
    while scan.len >= 8 {
        scan.len -= 8;
        scan.byte((scan.pending >> scan.len) as u8);
    }
    scan.bytes.extend_from_slice(&[0xFF, 0xD9]);
    Some(scan.bytes)
}

#[cfg(test)]
mod tests {
    use folo_core::rng::Rng;

    use super::*;

    fn reference(rgb: &[u8], width: usize, height: usize, quality: u8) -> Vec<u8> {
        let mut out = Vec::new();
        image::codecs::jpeg::JpegEncoder::new_with_quality(&mut out, quality)
            .encode(rgb, width as u32, height as u32, image::ExtendedColorType::Rgb8)
            .unwrap();
        out
    }

    #[test]
    fn files_equal_the_image_crates_byte_for_byte() {
        let mut rng = Rng::seed(9);
        // Partial blocks, partial groups of blocks, and one, two and three bands.
        for (w, h) in [(1, 1), (7, 9), (8, 8), (65, 15), (64, 64), (9, 65), (130, 131)] {
            let noise: Vec<u8> = (0..w * h * 3).map(|_| rng.uniform(0.0, 256.0) as u8).collect();
            // Extremes give the largest coefficients, runs of 0xFF bytes and long runs of zeros.
            let extremes = noise.iter().map(|&v| if v < 128 { 0 } else { 255 }).collect();
            let ramp = (0..w * h * 3).map(|i| (i / 3 % w * 2 + i / 3 / w) as u8).collect();
            let checks =
                (0..w * h * 3).map(|i| if (i / 3 % w / 3 + i / 3 / w / 5) % 2 == 0 { 255 } else { 0 });
            for (kind, rgb) in
                [noise, extremes, ramp, checks.collect(), vec![255; w * h * 3]].iter().enumerate()
            {
                for quality in [0, 1, 20, 50, 95, 100] {
                    let got = encode(rgb, w, h, quality).unwrap();
                    assert!(got == reference(rgb, w, h, quality), "{w}x{h}, image {kind}, quality {quality}");
                }
            }
        }
    }

    #[test]
    fn integer_quantization_equals_float_rounding() {
        for q in 1..=255 {
            let quantizer = Quantizer { half: [q / 2; 64], reciprocal: [(1 << 20) / q + 1; 64] };
            // The largest coefficient is 8 x 128 before the division, with room for rounding.
            for dct in (-1100 * 8..=1100 * 8).step_by(4) {
                let want = ((dct / 8) as f32 / q as f32).round() as i16;
                assert_eq!(quantizer.apply(0, dct), want, "{dct} / {q}");
            }
        }
    }

    #[test]
    fn bytes_do_not_depend_on_threads_and_impossible_sizes_are_refused() {
        let rgb: Vec<u8> = (0..40 * 200 * 3).map(|i| (i * i / 7) as u8).collect();
        let one = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
        assert_eq!(one.install(|| encode(&rgb, 40, 200, 95)), encode(&rgb, 40, 200, 95));
        for (w, h) in [(0, 1), (1, 0), (65_536, 1), (1, 65_536)] {
            assert_eq!(encode(&vec![0; w * h * 3], w, h, 95), None);
        }
        assert_eq!(encode(&rgb, 41, 200, 95), None);
    }
}
