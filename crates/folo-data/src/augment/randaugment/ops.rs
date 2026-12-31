//! The operations that change colours but move nothing, in place. They give the bytes of Pillow's `ImageOps` and
//! `ImageEnhance`, rounding included.

use crate::buffers::scratch_u8;
use crate::image::Image;
use crate::par::for_bands;
use crate::synthetic::raster::with_avx2;

/// What each value of each channel becomes.
type Tables = [[u8; 256]; 3];

fn table(f: impl Fn(u8) -> u8) -> [u8; 256] {
    std::array::from_fn(|v| f(v as u8))
}

/// The rows of `image`, without what its buffer may hold beyond them.
fn pixels(image: &mut Image) -> (&mut [u8], usize) {
    let stride = image.stride();
    (&mut image.data[..stride * image.height as usize], stride)
}

fn map(image: &mut Image, [r, g, b]: &Tables) {
    let (pixels, stride) = pixels(image);
    for_bands(pixels, stride, |_, band| {
        for px in band.as_chunks_mut::<3>().0 {
            *px = [r[px[0] as usize], g[px[1] as usize], b[px[2] as usize]];
        }
    });
}

/// How often each value occurs in each channel.
fn histograms(image: &mut Image) -> [[u32; 256]; 3] {
    let mut counts = [[0; 256]; 3];
    for px in pixels(image).0.as_chunks::<3>().0 {
        for (counts, &v) in counts.iter_mut().zip(px) {
            counts[v as usize] += 1;
        }
    }
    counts
}

pub(super) fn auto_contrast(image: &mut Image) {
    let tables = histograms(image).map(|counts| {
        let low = counts.iter().position(|&n| n > 0).unwrap_or(0);
        let high = counts.iter().rposition(|&n| n > 0).unwrap_or(0);
        if high <= low {
            return table(|v| v);
        }
        // In this order, and cut off instead of rounded, as Pillow does it: the brightest value can become 254.
        let scale = 255.0 / (high - low) as f64;
        let offset = -(low as f64) * scale;
        table(|v| (f64::from(v) * scale + offset) as u8)
    });
    map(image, &tables);
}

pub(super) fn equalize(image: &mut Image) {
    let tables = histograms(image).map(|counts| {
        let brightest = counts.iter().rfind(|&&n| n > 0).map_or(0, |&n| u64::from(n));
        let step = (counts.iter().map(|&n| u64::from(n)).sum::<u64>() - brightest) / 255;
        if step == 0 {
            return table(|v| v);
        }
        let mut below = step / 2;
        counts.map(|n| {
            let level = (below / step).min(255) as u8;
            below += u64::from(n);
            level
        })
    });
    map(image, &tables);
}

/// Inverts the values from `255 - 8.5 m` up.
pub(super) fn solarize(image: &mut Image, m: u32) {
    map(image, &[table(|v| if 2 * u32::from(v) + 17 * m < 510 { v } else { 255 - v }); 3]);
}

/// Clears the lowest `bits` of each value.
pub(super) fn posterize(image: &mut Image, bits: u32) {
    map(image, &[table(|v| v & (0xff << bits)); 3]);
}

/// `v` moved away from `from` (or towards it) so that the distance is `factor` times what it was, cut off to a whole
/// number from 0 to 255. A `factor` outside 0 to 2 counts as 1.
#[inline(always)]
fn blend(from: u8, v: u8, factor: f32) -> u8 {
    let factor = if (0.0..=2.0).contains(&factor) { factor } else { 1.0 };
    let moved = f32::from(from) + factor * (i32::from(v) - i32::from(from)) as f32;
    // SAFETY: with such a factor, `moved` is a number from -510 to 765. The checks of `as` would keep the loops from
    // being vectorised.
    unsafe { moved.to_int_unchecked::<i32>() }.clamp(0, 255) as u8
}

with_avx2! {
    /// [`blend`]s each of `values` with the one in `from`.
    fn blend_all(from: &[u8], values: &mut [u8], factor: f32) = blend_all_body;
}

#[inline(always)]
fn blend_all_body(from: &[u8], values: &mut [u8], factor: f32) {
    for (v, &from) in values.iter_mut().zip(from) {
        *v = blend(from, *v, factor);
    }
}

pub(super) fn brightness(image: &mut Image, factor: f64) {
    map(image, &[table(|v| blend(0, v, factor as f32)); 3]);
}

/// Rec. 601 luminance, as Pillow converts to mode `L`.
#[inline(always)]
fn luma([r, g, b]: [u8; 3]) -> u8 {
    ((19595 * u32::from(r) + 38470 * u32::from(g) + 7471 * u32::from(b) + 0x8000) >> 16) as u8
}

pub(super) fn contrast(image: &mut Image, factor: f64) {
    let pixels = pixels(image).0.as_chunks::<3>().0;
    let (sum, count) = (pixels.iter().map(|&px| u64::from(luma(px))).sum::<u64>(), pixels.len() as u64);
    let mean = ((2 * sum + count) / (2 * count)) as u8;
    map(image, &[table(|v| blend(mean, v, factor as f32)); 3]);
}

with_avx2! {
    /// The brightness of each pixel of `row`, three times.
    fn grey_row(row: &[u8], grey: &mut [u8]) = grey_row_body;
}

#[inline(always)]
fn grey_row_body(row: &[u8], grey: &mut [u8]) {
    for (grey, &px) in grey.as_chunks_mut::<3>().0.iter_mut().zip(row.as_chunks::<3>().0) {
        *grey = [luma(px); 3];
    }
}

pub(super) fn color(image: &mut Image, factor: f64) {
    let (pixels, stride) = pixels(image);
    for_bands(pixels, stride, |_, band| {
        let mut grey = scratch_u8(stride);
        for row in band.chunks_exact_mut(stride) {
            grey_row(row, &mut grey);
            blend_all(&grey, row, factor as f32);
        }
    });
}

with_avx2! {
    /// Pillow's `SMOOTH` filter for the pixels of the middle row, all but the first and the last: weight 5 for the
    /// pixel and 1 for each neighbour, rounded.
    fn smooth_row(rows: [&[u8]; 3], out: &mut [u8]) = smooth_row_body;
}

#[inline(always)]
fn smooth_row_body(rows: [&[u8]; 3], out: &mut [u8]) {
    let n = out.len();
    // What lies left of, at and right of each pixel. Slices of one length need no checks in the loop.
    let [[a, b, c], [d, e, f], [g, h, i]] = rows.map(|row| [&row[..n], &row[3..n + 3], &row[6..n + 6]]);
    for (k, out) in out.iter_mut().enumerate() {
        let at = |column: &[u8]| u16::from(column[k]);
        let sum = at(a) + at(b) + at(c) + at(d) + 5 * at(e) + at(f) + at(g) + at(h) + at(i);
        *out = ((2 * sum + 13) / 26) as u8;
    }
}

/// The pixels at the edges have no smoothed value and stay as they are.
pub(super) fn sharpness(image: &mut Image, factor: f64) {
    let (h, stride) = (image.height as usize, image.stride());
    if image.width < 3 || h < 3 {
        return;
    }
    let mut out = crate::buffers::scratch(stride * h);
    let row = |y: usize| &image.data[y * stride..][..stride];
    for_bands(&mut out, stride, |y0, band| {
        let mut smooth = scratch_u8(stride - 6);
        for (y, out) in (y0..).zip(band.chunks_exact_mut(stride)) {
            out.copy_from_slice(row(y));
            if y > 0 && y + 1 < h {
                smooth_row([row(y - 1), row(y), row(y + 1)], &mut smooth);
                blend_all(&smooth, &mut out[3..stride - 3], factor as f32);
            }
        }
    });
    crate::buffers::recycle(std::mem::replace(&mut image.data, out));
}
