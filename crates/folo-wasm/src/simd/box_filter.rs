//! Integer box prefilter over RGBA rows, bit-exact with `folo_data`'s `box_downsample` rounded mean
//! `(sum + n / 2) / n` on the RGB channels.

use super::simd128_or_scalar;
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
use super::wasm_simd;

/// Most source rows whose `u8` column sums always fit `u16` (`257 * 255 == u16::MAX`).
const MAX_U16_ROWS: usize = 257;

/// Fixed-point bits of [`RoundDiv`].
pub(super) const DIV_BITS: u32 = 23;

/// Rounded division `(sum + n / 2) / n` of a sum of `n` bytes, as one multiply and one shift where that is exact.
#[derive(Clone, Copy)]
pub(super) struct RoundDiv {
    pub(super) n: u32,
    pub(super) half: u32,
    /// `ceil(2^DIV_BITS / n)`, or `None` for blocks too large for an exact `u32` product.
    pub(super) mul: Option<u32>,
}

impl RoundDiv {
    /// Largest block whose reciprocal is exact: a rounded sum is below `256 * n`, and
    /// `floor(x * ceil(2^k / n) / 2^k) == x / n` for every `x < 2^k / n`, so `256 * n * n <= 2^23` suffices. The
    /// product then also stays below `2^32`.
    const MAX_N: u32 = 181;

    pub(super) fn new(n: u32) -> Self {
        let mul = (1..=Self::MAX_N).contains(&n).then(|| (1u32 << DIV_BITS).div_ceil(n));
        Self { n, half: n / 2, mul }
    }

    #[inline(always)]
    pub(super) fn apply(self, sum: u32) -> u8 {
        let x = sum + self.half;
        match self.mul {
            Some(m) => ((x * m) >> DIV_BITS) as u8,
            None => (x / self.n) as u8,
        }
    }
}

/// Averages `fx x fy` blocks of a `w x h` RGBA image into `[R, G, B, _]` pixels, one output row at a time. The last
/// block on an axis may be partial; it averages what is there.
pub(super) struct BoxFilter {
    w: usize,
    h: usize,
    fx: usize,
    fy: usize,
}

impl BoxFilter {
    pub(super) fn new([w, h]: [usize; 2], [fx, fy]: [usize; 2]) -> Self {
        assert!(w > 0 && h > 0 && fx > 0 && fy > 0, "empty box filter");
        Self { w, h, fx, fy }
    }

    /// Output `[width, height]`.
    pub(super) fn size(&self) -> [usize; 2] {
        [self.w.div_ceil(self.fx), self.h.div_ceil(self.fy)]
    }

    /// Writes output row `oy` into `out` (`4 * width` bytes), reusing `sums` for the column sums.
    pub(super) fn row(&self, rgba: &[u8], oy: usize, sums: &mut Vec<u16>, out: &mut [u8]) {
        let (stride, y0) = (self.w * 4, oy * self.fy);
        let ny = self.fy.min(self.h - y0);
        let rows = &rgba[y0 * stride..(y0 + ny) * stride];
        assert_eq!(out.len(), self.size()[0] * 4, "box filter output row length");
        let fits_u32 = self
            .fx
            .checked_mul(ny)
            .and_then(|n| n.checked_mul(256))
            .is_some_and(|v| u32::try_from(v).is_ok());
        if ny > MAX_U16_ROWS || !fits_u32 {
            return self.row_wide(rows, ny, out);
        }
        sums.resize(stride, 0);
        sum_rows(rows, stride, sums);
        hreduce(sums, self.fx, ny as u32, out);
    }

    /// Scalar `u64` sums for blocks too large for the `u16` column and `u32` block sums.
    #[cold]
    fn row_wide(&self, rows: &[u8], ny: usize, out: &mut [u8]) {
        for (ox, dst) in out.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            let (x0, x1) = (ox * self.fx, ((ox + 1) * self.fx).min(self.w));
            let (n, mut s) = ((x1 - x0) as u64 * ny as u64, [0u64; 3]);
            for row in rows.chunks_exact(self.w * 4) {
                for px in row[x0 * 4..x1 * 4].as_chunks::<4>().0 {
                    for c in 0..3 {
                        s[c] += px[c] as u64;
                    }
                }
            }
            *dst = [0, 1, 2, 3].map(|c| if c < 3 { ((s[c] + n / 2) / n) as u8 } else { 0 });
        }
    }
}

/// `sums[i] = Σ rows[y * stride + i]` over at most [`MAX_U16_ROWS`] rows.
fn sum_rows(rows: &[u8], stride: usize, sums: &mut [u16]) {
    assert!(sums.len() == stride && rows.len().is_multiple_of(stride) && rows.len() / stride <= MAX_U16_ROWS);
    simd128_or_scalar!(wasm_simd::sum_rows_u8_to_u16(rows, stride, sums), {
        sums.fill(0);
        for row in rows.chunks_exact(stride) {
            for (acc, &v) in sums.iter_mut().zip(row) {
                *acc += v as u16;
            }
        }
    });
}

/// Sums `fx` columns of `sums` per output pixel and divides by the block's pixel count.
fn hreduce(sums: &[u16], fx: usize, ny: u32, out: &mut [u8]) {
    let w = sums.len() / 4;
    assert!(sums.len() == w * 4 && out.len() == w.div_ceil(fx) * 4);
    let full = w / fx;
    let (body, tail) = out.split_at_mut(full * 4);
    let div = RoundDiv::new(fx as u32 * ny);
    simd128_or_scalar!(wasm_simd::box_hreduce_u16(sums, fx, div, body), hreduce_scalar(sums, fx, div, body));
    if !tail.is_empty() {
        let rest = &sums[full * fx * 4..];
        hreduce_scalar(rest, w - full * fx, RoundDiv::new((w - full * fx) as u32 * ny), tail);
    }
}

/// Portable [`hreduce`] over whole blocks: `sums` holds at least `out.len() / 4` blocks of `fx` pixels.
pub(super) fn hreduce_scalar(sums: &[u16], fx: usize, div: RoundDiv, out: &mut [u8]) {
    for (dst, block) in out.as_chunks_mut::<4>().0.iter_mut().zip(sums.chunks_exact(fx * 4)) {
        let mut s = [0u32; 3];
        for px in block.as_chunks::<4>().0 {
            for c in 0..3 {
                s[c] += px[c] as u32;
            }
        }
        *dst = [div.apply(s[0]), div.apply(s[1]), div.apply(s[2]), 0];
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reciprocal_matches_rounded_division_for_every_sum() {
        for n in 1..=RoundDiv::MAX_N {
            let div = RoundDiv::new(n);
            assert!(div.mul.is_some());
            for sum in 0..=255 * n {
                assert_eq!(div.apply(sum) as u32, (sum + n / 2) / n, "n={n} sum={sum}");
            }
        }
        for n in [RoundDiv::MAX_N + 1, 257, 480, 70_000] {
            let div = RoundDiv::new(n);
            assert!(div.mul.is_none());
            assert_eq!(
                [div.apply(n - n / 2 - 1), div.apply(n - n / 2), div.apply(255 * n)],
                [0, 1, 255],
                "n={n}"
            );
        }
    }

    #[test]
    fn saturated_blocks_do_not_overflow_the_column_or_block_sums() {
        // 257 rows is the last height summed in `u16`; one more takes the wide path. 300 columns exceed the reciprocal.
        for (w, h, fx, fy) in [(5usize, 257usize, 2usize, 257usize), (5, 258, 2, 258), (301, 257, 300, 257)] {
            let filter = BoxFilter::new([w, h], [fx, fy]);
            let (rgba, mut sums) = (vec![255u8; w * h * 4], Vec::new());
            let mut out = vec![0u8; filter.size()[0] * 4];
            filter.row(&rgba, 0, &mut sums, &mut out);
            assert!(out.as_chunks::<4>().0.iter().all(|p| p[..3] == [255; 3]), "{w}x{h} / {fx}x{fy}");
        }
    }
}
