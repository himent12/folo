//! Fast bilinear resize for 8-bit RGB images.
//!
//! Pixel centres are aligned (`src = (dst + 0.5) * scale - 0.5`), so pixel *edges* map linearly and box coordinates
//! scale exactly by `dst / src`. Weights are 11-bit fixed point; rows are processed in parallel. When shrinking by 2x
//! or more an integer box filter runs first so large downscales do not alias.

mod region;

pub(crate) use region::{region_source, resize_region};

use crate::buffers::{ScratchU8, ScratchU32, scratch_u32};
use crate::image::Image;
use crate::par::{for_bands, for_rows};
use crate::simd::assert_image_data;
use crate::simd::bilinear::{
    Columns, RowPair, Scale, blend_to_planar_f32, blend_to_planar_u8, blend_to_rgb, blend_to_rgb0_u32,
};
use crate::simd::box_filter::{box_hreduce_u32_to_u8, sum_rows_u8_to_u32};
#[cfg(target_arch = "x86_64")]
use crate::simd::box_inference::{Output, try_reduce};
use crate::simd::planar::{
    rgb_to_planar_f32_div255, rgb_to_planar_f32_scale, rgb_to_planar_u8, rgb_to_rgb0_u32,
};

/// Fixed-point bits of the bilinear weights (`1 << RESIZE_WEIGHT_BITS` is a weight of 1).
pub const RESIZE_WEIGHT_BITS: u32 = 11;
const BITS: u32 = RESIZE_WEIGHT_BITS;
const ONE: u32 = 1 << BITS;

/// How one axis of a resize samples its (prefiltered) source.
#[derive(Clone, Copy)]
struct Axis {
    scale: f64,
    last: u32,
}

impl Axis {
    /// `dst` outputs over `src` inputs that cover `extent` real pixels: fewer than `src` after a box prefilter whose
    /// last cell is partial.
    #[inline]
    fn new(dst: u32, src: u32, extent: f64) -> Self {
        Axis { scale: extent / dst as f64, last: src - 1 }
    }

    /// The first source index of output `d` and the weight of the next one, which is 0 at the last index.
    #[inline]
    fn tap(self, d: usize) -> (u32, u32) {
        let s = ((d as f64 + 0.5) * self.scale - 0.5).clamp(0.0, self.last as f64);
        let i0 = s.floor() as u32;
        (i0, (((s - i0 as f64) * ONE as f64).round() as u32).min(ONE))
    }

    #[inline]
    fn next(self, i0: u32) -> u32 {
        (i0 + 1).min(self.last)
    }
}

crate::data_structs! {
    /// The exact sampling of [`resize_into`] for a `src_w x src_h` → `width x height` resize, so that another
    /// implementation (the GPU letterbox) can reproduce it bit for bit:
    ///
    /// 1. When shrinking by 2x or more on an axis, an integer box prefilter: the source is reduced to
    ///    `ceil(src_w / fx) x ceil(src_h / fy)` pixels, each channel of a pixel the rounded mean
    ///    `(sum + n / 2) / n` of its `fx x fy` block (the last block on an axis may be partial; `n` counts what is
    ///    there).
    /// 2. Bilinear taps on that image: destination pixel `(x, y)` mixes columns `x0[x]`, `x1[x]` with weight
    ///    `wx[x]` on `x1` and rows `y0[y]`, `y1[y]` with `wy[y]` (weights in `1 / 2^RESIZE_WEIGHT_BITS`):
    ///    `t = top[x0]·(1 − wx) + top[x1]·wx`, `u` likewise on the bottom row, then
    ///    `(t·(1 − wy) + u·wy + 2^(2·BITS − 1)) >> (2·BITS)`, all in integers.
    @plain Clone, Debug, PartialEq, Eq ResizePlan {
        pub prefilter: [u32; 2] => "Box-prefilter factors `[fx, fy]`; `[1, 1]` means no prefilter.",
        pub x0: Vec<u32> => "Left source column of each destination column (prefiltered pixels).",
        pub x1: Vec<u32> => "Right source column of each destination column.",
        pub wx: Vec<u32> => "Weight of `x1`, in `1 / 2^RESIZE_WEIGHT_BITS`.",
        pub y0: Vec<u32> => "Top source row of each destination row.",
        pub y1: Vec<u32> => "Bottom source row of each destination row.",
        pub wy: Vec<u32> => "Weight of `y1`, in `1 / 2^RESIZE_WEIGHT_BITS`.",
    }
}

fn prefilter_grid(src_w: u32, src_h: u32, width: u32, height: u32) -> (u32, u32, u32, u32, f64, f64) {
    let fx = (src_w / width).max(1);
    let fy = (src_h / height).max(1);
    if fx >= 2 || fy >= 2 {
        (fx, fy, src_w.div_ceil(fx), src_h.div_ceil(fy), src_w as f64 / fx as f64, src_h as f64 / fy as f64)
    } else {
        (fx, fy, src_w, src_h, src_w as f64, src_h as f64)
    }
}

/// The [`ResizePlan`] of a `src_w x src_h` → `width x height` resize.
///
/// # Panics
/// If any size is zero.
pub fn resize_plan(src_w: u32, src_h: u32, width: u32, height: u32) -> ResizePlan {
    assert!(width > 0 && height > 0 && src_w > 0 && src_h > 0, "resize to or from an empty image");
    let (fx, fy, pw, ph, ext_w, ext_h) = prefilter_grid(src_w, src_h, width, height);
    let taps = |dst: u32, axis: Axis| {
        let (i0, w): (Vec<u32>, Vec<u32>) = (0..dst as usize).map(|d| axis.tap(d)).unzip();
        let i1: Vec<u32> = i0.iter().map(|&i| axis.next(i)).collect();
        (i0, i1, w)
    };
    let (x0, x1, wx) = taps(width, Axis::new(width, pw, ext_w));
    let (y0, y1, wy) = taps(height, Axis::new(height, ph, ext_h));
    ResizePlan { prefilter: [fx, fy], x0, x1, wx, y0, y1, wy }
}

/// Resizes `src` to `width x height` with bilinear filtering.
pub fn resize(src: &Image, width: u32, height: u32) -> Image {
    assert!(width > 0 && height > 0 && src.width > 0 && src.height > 0, "resize to or from an empty image");
    let fx = (src.width / width).max(1);
    let fy = (src.height / height).max(1);
    if (fx >= 2 || fy >= 2) && src.width == fx * width && src.height == fy * height {
        return box_downsample(src, fx, fy);
    }
    let mut dst = crate::buffers::scratch(crate::simd::rgb_len(width as usize, height as usize));
    resize_into(src, &mut dst, width as usize * 3, 0, width, height);
    Image { width, height, data: dst }
}

/// Resizes `src` into a `width x height` window of a larger RGB buffer: row `y` of the window starts at
/// `dst[y * dst_stride + x_offset * 3]`. `dst` must hold at least `height` rows of `dst_stride` bytes.
pub fn resize_into(src: &Image, dst: &mut [u8], dst_stride: usize, x_offset: usize, width: u32, height: u32) {
    assert!(width > 0 && height > 0 && src.width > 0 && src.height > 0, "resize to or from an empty image");
    let x_end = x_offset
        .checked_add(width as usize)
        .and_then(|n| n.checked_mul(3))
        .expect("resize window overflows usize");
    assert!(x_end <= dst_stride, "resize window exceeds the row stride");
    let total = dst_stride.checked_mul(height as usize).expect("resize destination size overflow");
    let dst = &mut dst[..total];
    let rows = RowResizer::new(src, width, height);
    let row_bytes = width as usize * 3;
    for_bands(dst, dst_stride, |y0, band| {
        let mut scratch = rows.band_scratch();
        for (i, out) in band.chunks_exact_mut(dst_stride).enumerate() {
            rows.row_with_scratch(y0 + i, &mut out[x_offset * 3..x_offset * 3 + row_bytes], &mut scratch);
        }
    });
}

/// The columns that every row of a bilinear resize shares, and where its rows lie.
struct RowPlan {
    columns: Columns,
    rows: Axis,
}

enum RowOp {
    Copy,
    Box(BoxFilter),
    Bilinear(RowPlan),
}

/// Produces rows in any order. For exact integer scales the box filter is the whole resize, so only the
/// requested rows need reducing. A bilinear plan may reuse prefiltered rows across outputs.
pub(crate) struct RowResizer<'a> {
    src: &'a Image,
    /// Materialised only for bilinear sampling after a prefilter or the wide-sum fallback.
    filtered: Option<Image>,
    op: RowOp,
    width: usize,
}

/// Reused across a band of rows.
pub(crate) struct RowScratch {
    /// Vertical box sums.
    sums: ScratchU32,
    /// Source rows resampled along x.
    pair: RowPair,
    /// Checked out only when converting a box-filtered row to planar or packed pixels.
    rgb: ScratchU8,
}

impl<'a> RowResizer<'a> {
    pub(crate) fn new(src: &'a Image, width: u32, height: u32) -> Self {
        assert!(
            width > 0 && height > 0 && src.width > 0 && src.height > 0,
            "resize to or from an empty image"
        );
        assert_image_data(src);
        if src.width == width && src.height == height {
            return RowResizer { src, filtered: None, op: RowOp::Copy, width: width as usize };
        }
        let (fx, fy, pw, ph, ext_w, ext_h) = prefilter_grid(src.width, src.height, width, height);
        if src.width == fx * width && src.height == fy * height {
            let (op, filtered) = match BoxFilter::new(fx, fy) {
                Some(filter) => (RowOp::Box(filter), None),
                None => (RowOp::Copy, Some(box_downsample_wide(src, fx, fy, crate::buffers::scratch_box))),
            };
            return RowResizer { src, filtered, op, width: width as usize };
        }
        // Integer box prefilter for large reductions (reuses bounded TLS scratch outside `pooled()`).
        let filtered = (fx >= 2 || fy >= 2).then(|| box_downsample_pooled(src, fx, fy));
        let columns = Axis::new(width, pw, ext_w);
        let plan = RowPlan {
            columns: Columns::new(width as usize, |d| columns.tap(d)),
            rows: Axis::new(height, ph, ext_h),
        };
        RowResizer { src, filtered, op: RowOp::Bilinear(plan), width: width as usize }
    }

    #[inline]
    fn src_img(&self) -> &Image {
        self.filtered.as_ref().unwrap_or(self.src)
    }

    #[inline]
    fn src_row(&self, y: usize) -> &[u8] {
        let stride = self.width * 3;
        &self.src_img().data[y * stride..(y + 1) * stride]
    }

    /// Returns a non-bilinear row for format conversion.
    #[inline]
    fn rgb_row<'b>(&'b self, y: usize, scratch: &'b mut RowScratch) -> &'b [u8] {
        if let RowOp::Box(filter) = self.op {
            let row = scratch.rgb.ensure(self.width * 3);
            filter.row(self.src, y, row, &mut scratch.sums);
            row
        } else {
            self.src_row(y)
        }
    }

    /// Checks out reusable vertical scratch for a band of rows.
    pub(crate) fn band_scratch(&self) -> RowScratch {
        let sums = match self.op {
            RowOp::Box(_) => scratch_u32(self.src.stride()),
            RowOp::Copy | RowOp::Bilinear(_) => ScratchU32::empty(),
        };
        RowScratch { sums, pair: RowPair::new(), rgb: ScratchU8::empty() }
    }

    /// The two source rows of destination row `y`, resampled along x, and the weight of the second.
    #[inline]
    fn rows<'b>(&self, y: usize, plan: &RowPlan, scratch: &'b mut RowScratch) -> (&'b [u32], &'b [u32], u32) {
        let (y0, wy) = plan.rows.tap(y);
        let y1 = if wy == 0 { y0 } else { plan.rows.next(y0) };
        let (src, columns) = (self.src_img(), &plan.columns);
        let (top, bot) = scratch.pair.get(columns, y0 as i64, y1 as i64, |y, out| {
            columns.resample(
                0..columns.blocks(),
                &src.data[y as usize * src.stride()..],
                0,
                src.stride() as isize,
                out,
            );
        });
        (top, bot, wy)
    }

    /// Writes destination row `y` (`width` interleaved RGB pixels) into `out[..width * 3]`.
    #[inline]
    pub(crate) fn row_with_scratch(&self, y: usize, out: &mut [u8], scratch: &mut RowScratch) {
        let out = &mut out[..self.width * 3];
        let plan = match &self.op {
            RowOp::Copy => return out.copy_from_slice(self.src_row(y)),
            RowOp::Box(filter) => return filter.row(self.src, y, out, &mut scratch.sums),
            RowOp::Bilinear(plan) => plan,
        };
        let (top, bot, wy) = self.rows(y, plan, scratch);
        blend_to_rgb(top, bot, wy, out);
    }

    /// Writes destination row `y` straight into planar `u8` (`r`, `g`, `b` of length `width`).
    #[inline]
    pub(crate) fn row_planar_u8(
        &self,
        y: usize,
        r: &mut [u8],
        g: &mut [u8],
        b: &mut [u8],
        scratch: &mut RowScratch,
    ) {
        let RowOp::Bilinear(plan) = &self.op else {
            rgb_to_planar_u8(self.rgb_row(y, scratch), r, g, b, false);
            return;
        };
        let (top, bot, wy) = self.rows(y, plan, scratch);
        blend_to_planar_u8(top, bot, wy, r, g, b);
    }

    /// Exact integer reductions need no intermediate row for either inference layout.
    #[cfg(target_arch = "x86_64")]
    #[inline]
    fn inference_box(&self, y: usize, out: Output<'_>) -> bool {
        let RowOp::Box(BoxFilter { fx, fy }) = self.op else { return false };
        if fx != fy || !matches!(fx, 2 | 3) {
            return false;
        }
        let band = self.src.stride() * fy;
        try_reduce(&self.src.data[y * band..][..band], fx, out)
    }

    /// Writes destination row `y` straight into planar `f32` (`v as f32 * scale`).
    #[inline]
    pub(crate) fn row_planar_f32_scale(
        &self,
        y: usize,
        scale: f32,
        r: &mut [f32],
        g: &mut [f32],
        b: &mut [f32],
        scratch: &mut RowScratch,
    ) {
        let RowOp::Bilinear(plan) = &self.op else {
            #[cfg(target_arch = "x86_64")]
            if self.inference_box(y, Output::Planar(r, g, b, scale)) {
                return;
            }
            rgb_to_planar_f32_scale(self.rgb_row(y, scratch), r, g, b, scale);
            return;
        };
        let (top, bot, wy) = self.rows(y, plan, scratch);
        blend_to_planar_f32(top, bot, wy, Scale::Mul(scale), r, g, b);
    }

    /// Writes destination row `y` straight into planar `f32` (`v as f32 / 255.0`).
    #[inline]
    pub(crate) fn row_planar_f32_div255(
        &self,
        y: usize,
        r: &mut [f32],
        g: &mut [f32],
        b: &mut [f32],
        scratch: &mut RowScratch,
    ) {
        let RowOp::Bilinear(plan) = &self.op else {
            rgb_to_planar_f32_div255(self.rgb_row(y, scratch), r, g, b, false);
            return;
        };
        let (top, bot, wy) = self.rows(y, plan, scratch);
        blend_to_planar_f32(top, bot, wy, Scale::Div255, r, g, b);
    }

    /// Writes destination row `y` straight into packed `[R, G, B, 0]` `u32` words.
    #[inline]
    pub(crate) fn row_rgb0_u32(&self, y: usize, dst: &mut [u32], scratch: &mut RowScratch) {
        let RowOp::Bilinear(plan) = &self.op else {
            #[cfg(target_arch = "x86_64")]
            if self.inference_box(y, Output::Rgb0(dst)) {
                return;
            }
            rgb_to_rgb0_u32(self.rgb_row(y, scratch), dst);
            return;
        };
        let (top, bot, wy) = self.rows(y, plan, scratch);
        blend_to_rgb0_u32(top, bot, wy, dst);
    }
}

impl Drop for RowResizer<'_> {
    fn drop(&mut self) {
        if let Some(img) = self.filtered.take() {
            crate::buffers::recycle_box(img.data);
        }
    }
}

/// Averages `fx x fy` blocks into a caller-returned buffer (`buffers::scratch`).
fn box_downsample(src: &Image, fx: u32, fy: u32) -> Image {
    box_downsample_alloc(src, fx, fy, crate::buffers::scratch)
}

/// Averages `fx x fy` blocks into a temporary buffer checked out via `buffers::scratch_box` (reused in TLS).
fn box_downsample_pooled(src: &Image, fx: u32, fy: u32) -> Image {
    box_downsample_alloc(src, fx, fy, crate::buffers::scratch_box)
}

/// Averages `fx x fy` blocks. The last block in each direction may be partial; it averages what is there.
///
/// Each output band reuses one `u32` row accumulator (summed with AVX2), then reduces each pixel's `fx` columns
/// and divides with rounding, `(sum + n / 2) / n`, using AVX2 horizontal reduction (or a scalar multiply-shift
/// [`RoundDiv`]). Blocks too large for `u32` sums take the `u64` path.
fn box_downsample_alloc(src: &Image, fx: u32, fy: u32, alloc: fn(usize) -> Vec<u8>) -> Image {
    assert_image_data(src);
    let Some(filter) = BoxFilter::new(fx, fy) else {
        return box_downsample_wide(src, fx, fy, alloc);
    };
    let ow = src.width.div_ceil(fx);
    let oh = src.height.div_ceil(fy);
    let stride = ow as usize * 3;
    let mut out = alloc(stride * oh as usize);
    for_bands(&mut out, stride, |oy0, band| {
        let mut col = scratch_u32(src.stride());
        for (i, row) in band.chunks_exact_mut(stride).enumerate() {
            filter.row(src, oy0 + i, row, &mut col);
        }
    });
    Image { width: ow, height: oh, data: out }
}

/// A box filter whose block sums and rounding fit in `u32`.
#[derive(Clone, Copy)]
struct BoxFilter {
    fx: usize,
    fy: usize,
}

impl BoxFilter {
    fn new(fx: u32, fy: u32) -> Option<Self> {
        (fx as u64 * fy as u64 <= u32::MAX as u64 / 2 / 255)
            .then_some(Self { fx: fx as usize, fy: fy as usize })
    }

    fn row(self, src: &Image, oy: usize, row: &mut [u8], col: &mut [u32]) {
        let Self { fx, fy } = self;
        let stride = src.stride();
        let y0 = oy * fy;
        let y1 = (y0 + fy).min(src.height as usize);
        sum_rows_u8_to_u32(col, &src.data[y0 * stride..y1 * stride], stride);
        let ny = y1 - y0;
        if row.len() * fx == stride {
            return reduce_boxes(col, row, fx, ny);
        }
        // Only a non-integer prefilter can leave a partial last block.
        let full_bytes = row.len() - 3;
        let (body, tail) = col.split_at(full_bytes * fx);
        let (row_body, row_tail) = row.split_at_mut(full_bytes);
        reduce_boxes(body, row_body, fx, ny);
        reduce_boxes(tail, row_tail, tail.len() / 3, ny);
    }
}

/// Reduces blocks of equal size, including a single short block at the right edge.
fn reduce_boxes(body: &[u32], row: &mut [u8], fx: usize, ny: usize) {
    let full_n = (fx * ny) as u32;
    if box_hreduce_u32_to_u8(body, row, fx, full_n) {
        return;
    }
    let full = RoundDiv::new(full_n);
    if fx == 2 && full_n.is_power_of_two() {
        let (shift, half) = (full_n.trailing_zeros(), full_n >> 1);
        for (px, b) in row.as_chunks_mut::<3>().0.iter_mut().zip(body.as_chunks::<6>().0) {
            for c in 0..3 {
                px[c] = ((b[c] + b[c + 3] + half) >> shift) as u8;
            }
        }
    } else if fx == 2 {
        for (px, b) in row.as_chunks_mut::<3>().0.iter_mut().zip(body.as_chunks::<6>().0) {
            for c in 0..3 {
                px[c] = full.div(b[c] + b[c + 3]) as u8;
            }
        }
    } else if fx == 3 {
        for (px, b) in row.as_chunks_mut::<3>().0.iter_mut().zip(body.as_chunks::<9>().0) {
            for c in 0..3 {
                px[c] = full.div(b[c] + b[c + 3] + b[c + 6]) as u8;
            }
        }
    } else {
        for (px, b) in row.as_chunks_mut::<3>().0.iter_mut().zip(body.chunks_exact(fx * 3)) {
            let mut s = [0u32; 3];
            for p in b.as_chunks::<3>().0 {
                for c in 0..3 {
                    s[c] += p[c];
                }
            }
            for c in 0..3 {
                px[c] = full.div(s[c]) as u8;
            }
        }
    }
}

/// `(x + n / 2) / n` for the block sums of [`box_downsample`] (`x <= 255 n`), exactly, as
/// `((x + n / 2) · m) >> 40` with `m = ceil(2^40 / n)`. With `q = x + n / 2 < 256 n`, the product over `2^40` is
/// `q / n + q·e / 2^40` for some `0 <= e < 1`, and the error `q / 2^40 < 256 n / 2^40` stays below `1 / n` (the
/// smallest gap from a non-integer `q / n` to the next integer) while `n <= 2^16`. Larger `n` divide.
#[derive(Clone, Copy)]
struct RoundDiv {
    n: u32,
    m: u64,
}

impl RoundDiv {
    const SHIFT: u32 = 40;

    fn new(n: u32) -> Self {
        debug_assert!(n > 0);
        RoundDiv { n, m: (1u64 << Self::SHIFT).div_ceil(n as u64) }
    }

    #[inline]
    fn div(self, x: u32) -> u32 {
        let q = x as u64 + (self.n / 2) as u64;
        if self.n <= 1 << 16 { ((q * self.m) >> Self::SHIFT) as u32 } else { (q / self.n as u64) as u32 }
    }
}

/// [`box_downsample`] with `u64` sums, for blocks whose sums could overflow `u32`.
fn box_downsample_wide(src: &Image, fx: u32, fy: u32, alloc: fn(usize) -> Vec<u8>) -> Image {
    assert_image_data(src);
    let (w, h) = (src.width as usize, src.height as usize);
    let (fx, fy) = (fx as usize, fy as usize);
    let ow = w.div_ceil(fx);
    let oh = h.div_ceil(fy);
    let mut out = alloc(ow * oh * 3);
    let stride = w * 3;
    for_rows(&mut out, ow * 3, |oy, row| {
        let y0 = oy * fy;
        let y1 = (y0 + fy).min(h);
        let mut acc = vec![0u64; ow * 3];
        for y in y0..y1 {
            let srow = &src.data[y * stride..(y + 1) * stride];
            for ox in 0..ow {
                let x0 = ox * fx;
                let x1 = (x0 + fx).min(w);
                let (mut r, mut g, mut b) = (0u64, 0u64, 0u64);
                for p in srow[x0 * 3..x1 * 3].as_chunks::<3>().0.iter() {
                    r += p[0] as u64;
                    g += p[1] as u64;
                    b += p[2] as u64;
                }
                acc[ox * 3] += r;
                acc[ox * 3 + 1] += g;
                acc[ox * 3 + 2] += b;
            }
        }
        for ox in 0..ow {
            let n = (((ox * fx + fx).min(w) - ox * fx) * (y1 - y0)) as u64;
            for c in 0..3 {
                row[ox * 3 + c] = ((acc[ox * 3 + c] + n / 2) / n) as u8;
            }
        }
    });
    Image { width: ow as u32, height: oh as u32, data: out }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pattern(w: u32, h: u32, shift: u32) -> Image {
        crate::test_util::pattern_img(w, h, |i| (i.wrapping_mul(2654435761) >> shift) as u8)
    }

    #[test]
    fn resize_basics_upscale_downscale_and_parallel() {
        let mut img = Image::new(7, 5, [10, 20, 30]);
        img.set_pixel(3, 2, [200, 100, 0]);
        assert_eq!(resize(&img, 7, 5), img);
        let flat = Image::new(37, 23, [9, 99, 199]);
        for (w, h) in [(80, 40), (5, 3), (36, 23), (1, 1), (200, 7)] {
            assert!(resize(&flat, w, h).data.chunks(3).all(|p| p == [9, 99, 199]));
        }

        let two = Image::from_raw(2, 1, vec![0, 0, 0, 200, 200, 200]).unwrap();
        assert_eq!(resize(&two, 4, 1).data.chunks(3).map(|p| p[0]).collect::<Vec<_>>(), [0, 50, 150, 200]);

        let mut chk = Image::new(64, 64, [0; 3]);
        for y in 0..64 {
            for x in 0..64 {
                if (x + y) % 2 == 0 {
                    chk.set_pixel(x, y, [255; 3]);
                }
            }
        }
        assert!(resize(&chk, 8, 8).data.iter().all(|&v| (120..=135).contains(&v)));

        let huge = Image::new(4096, 4113, [255; 3]);
        assert_eq!(resize(&huge, 1, 1).data, [255; 3]);
        assert!(resize(&huge, 3, 2).data.iter().all(|&v| v == 255));

        let pat = pattern(301, 211, 7);
        assert_eq!(resize(&pat, 640, 480), crate::par::serial(|| resize(&pat, 640, 480)));
    }

    #[test]
    fn round_div_box_downsample_and_pool_reuse() {
        for n in (1..=4096).chain((4097..=1 << 16).step_by(97)).chain([1 << 16, (1 << 16) + 1, 1 << 20]) {
            let d = RoundDiv::new(n);
            for k in 0..=255u32 {
                for x in [k * n, k * n + n / 2, k * n + n - 1] {
                    if x <= 255 * n {
                        assert_eq!(d.div(x), (x + n / 2) / n);
                    }
                }
            }
        }
        for (w, h, fx, fy) in [
            (1280, 720, 2, 2),
            (1921, 1081, 3, 3),
            (37, 23, 5, 2),
            (8, 9, 1, 3),
            (300, 7, 7, 7),
            (5, 5, 5, 5),
        ] {
            let img = pattern(w, h, 9);
            assert_eq!(
                box_downsample(&img, fx, fy),
                box_downsample_wide(&img, fx, fy, crate::buffers::scratch)
            );
        }
        assert!(box_downsample(&Image::new(600, 500, [255; 3]), 300, 250).data.iter().all(|&v| v == 255));

        {
            let _guard = crate::buffers::TEST_POOL_LOCK.lock().unwrap_or_else(|p| p.into_inner());
            let img = Image::new(640, 480, [42, 84, 126]);
            crate::buffers::pooled(|| {
                let p1 = RowResizer::new(&img, 200, 150).filtered.as_ref().unwrap().data.as_ptr();
                let r2 = RowResizer::new(&img, 200, 150);
                assert_eq!(p1, r2.filtered.as_ref().unwrap().data.as_ptr());
            });
        }
    }

    #[test]
    fn exact_box_rows_match_wide_sums_in_every_layout() {
        for (sw, sh, dw, dh) in [
            (2, 2, 1, 1),
            (6, 4, 3, 2),
            (64, 36, 32, 18),
            (96, 60, 32, 20),
            (130, 62, 65, 31),
            (390, 126, 65, 21),
            (17, 21, 17, 7),
            (51, 7, 17, 7),
            (650, 260, 10, 4),
        ] {
            let img = pattern(sw, sh, 11);
            let [fx, fy] = resize_plan(sw, sh, dw, dh).prefilter;
            let want = box_downsample_wide(&img, fx, fy, crate::buffers::scratch);
            assert_eq!(resize(&img, dw, dh), want);
            let stride = want.stride() + 11;
            let mut dst = vec![0xa5; stride * dh as usize + 1];
            resize_into(&img, &mut dst, stride, 2, dw, dh);
            for (row, expected) in dst.chunks_exact(stride).zip(want.data.chunks_exact(want.stride())) {
                assert_eq!(&row[..6], &[0xa5; 6]);
                assert_eq!(&row[6..stride - 5], expected);
                assert_eq!(&row[stride - 5..], &[0xa5; 5]);
            }
            assert_eq!(dst.last(), Some(&0xa5));
            let rows = RowResizer::new(&img, dw, dh);
            assert!(matches!(rows.op, RowOp::Box(_)) && rows.filtered.is_none());
            let (mut scratch, w) = (rows.band_scratch(), dw as usize);
            let (mut r8, mut g8, mut b8) = (vec![0u8; w], vec![0u8; w], vec![0u8; w]);
            let (mut rf, mut gf, mut bf) = (vec![0f32; w], vec![0f32; w], vec![0f32; w]);
            let (mut rs, mut gs, mut bs) = (vec![0f32; w], vec![0f32; w], vec![0f32; w]);
            let mut rgb0 = vec![0u32; w];
            for y in 0..dh as usize {
                rows.row_planar_u8(y, &mut r8, &mut g8, &mut b8, &mut scratch);
                rows.row_planar_f32_div255(y, &mut rf, &mut gf, &mut bf, &mut scratch);
                rows.row_planar_f32_scale(y, 1.0 / 255.0, &mut rs, &mut gs, &mut bs, &mut scratch);
                rows.row_rgb0_u32(y, &mut rgb0, &mut scratch);
                for x in 0..w {
                    let px = want.pixel(x as u32, y as u32);
                    assert_eq!([r8[x], g8[x], b8[x]], px);
                    assert_eq!(
                        [rf[x], gf[x], bf[x]].map(f32::to_bits),
                        px.map(|v| (v as f32 / 255.0).to_bits())
                    );
                    assert_eq!(
                        [rs[x], gs[x], bs[x]].map(f32::to_bits),
                        px.map(|v| (v as f32 * (1.0 / 255.0)).to_bits())
                    );
                    assert_eq!(rgb0[x], u32::from_le_bytes([px[0], px[1], px[2], 0]));
                }
            }
        }
    }
}
