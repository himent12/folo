//! Resizing only a rectangle of the output, from only the source pixels it needs.

use super::{BoxFilter, fill_taps_range, prefilter_grid, reduce_boxes, resize};
use crate::buffers::scratch_u32;
use crate::image::Image;
use crate::par::for_bands;
use crate::simd::assert_image_data;
use crate::simd::bilinear::{hinterp_taps_to_rgb, vblend_rgb_to_rgba32, vshift_rgb_to_rgba32};
use crate::simd::box_filter::sum_rows_u8_to_u32_sub;

/// Computes only the `[rx .. rx + rw) x [ry .. ry + rh)` sub-rectangle of `resize(src, width, height)`,
/// bit-for-bit identical to cropping the full resize while skipping all off-region rows and columns.
pub(crate) fn resize_region(
    src: &Image,
    width: u32,
    height: u32,
    rx: u32,
    ry: u32,
    rw: u32,
    rh: u32,
) -> Image {
    assert!(
        width > 0 && height > 0 && src.width > 0 && src.height > 0,
        "resize_region to or from an empty image"
    );
    assert!(rx.saturating_add(rw) <= width && ry.saturating_add(rh) <= height, "resize_region out of bounds");
    assert_image_data(src);
    if rw == 0 || rh == 0 {
        return Image { width: rw, height: rh, data: Vec::new() };
    }
    if rx == 0 && ry == 0 && rw == width && rh == height {
        return resize(src, width, height);
    }
    let (rxu, ryu, rwu, rhu) = (rx as usize, ry as usize, rw as usize, rh as usize);
    let out_stride = rwu * 3;
    if src.width == width && src.height == height {
        let mut out = crate::buffers::scratch(out_stride * rhu);
        let sstride = src.stride();
        let sx_b = rxu * 3;
        for dy in 0..rhu {
            let s_off = (ryu + dy) * sstride + sx_b;
            out[dy * out_stride..(dy + 1) * out_stride].copy_from_slice(&src.data[s_off..s_off + out_stride]);
        }
        return Image { width: rw, height: rh, data: out };
    }
    let (fx, fy, pw, ph, ext_w, ext_h) = prefilter_grid(src.width, src.height, width, height);
    if (fx >= 2 || fy >= 2) && src.width == fx * width && src.height == fy * height {
        if let Some(filter) = BoxFilter::new(fx, fy) {
            return box_downsample_region(src, filter, rxu, ryu, rwu, rhu);
        }
        let full = resize(src, width, height);
        let cropped = resize_region(&full, width, height, rx, ry, rw, rh);
        crate::buffers::recycle(full.data);
        return cropped;
    }
    let total_taps = 2 * rwu + 3 * rhu;
    let mut taps = scratch_u32(total_taps);
    {
        let (xs, ys) = taps.split_at_mut(2 * rwu);
        let (x0, wx) = xs.split_at_mut(rwu);
        fill_taps_range(width, pw, ext_w, rxu, x0, None, wx);
        let (y0, yrest) = ys.split_at_mut(rhu);
        let (y1, wy) = yrest.split_at_mut(rhu);
        fill_taps_range(height, ph, ext_h, ryu, y0, Some(y1), wy);
    }
    let px_lo = taps[0] as usize;
    let px_hi = (taps[rwu - 1] as usize + 1).min(pw as usize - 1) + 1;
    let sub_cols = px_hi - px_lo;
    let py_lo = taps[2 * rwu] as usize;
    let py_hi = taps[2 * rwu + rhu + rhu - 1] as usize + 1;
    let filtered = if fx >= 2 || fy >= 2 {
        let Some(filter) = BoxFilter::new(fx, fy) else {
            let full = resize(src, width, height);
            let cropped = resize_region(&full, width, height, rx, ry, rw, rh);
            crate::buffers::recycle(full.data);
            return cropped;
        };
        Some(box_downsample_sub_pooled(src, filter, px_lo, py_lo, sub_cols, py_hi - py_lo))
    } else {
        None
    };
    let (src_img, col_off_px, row_off_px) = match filtered.as_ref() {
        Some(f) => (f, 0usize, 0usize),
        None => (src, px_lo, py_lo),
    };
    for v in &mut taps[..rwu] {
        *v -= px_lo as u32;
    }
    for v in &mut taps[2 * rwu..2 * rwu + 2 * rhu] {
        *v -= py_lo as u32;
    }
    let x0 = &taps[..rwu];
    let wx = &taps[rwu..2 * rwu];
    let y0 = &taps[2 * rwu..2 * rwu + rhu];
    let y1 = &taps[2 * rwu + rhu..2 * rwu + 2 * rhu];
    let wy = &taps[2 * rwu + 2 * rhu..2 * rwu + 3 * rhu];

    let mut out = crate::buffers::scratch(out_stride * rhu);
    let sstride = src_img.stride();
    let sub_bytes = sub_cols * 3;
    let col_off_b = col_off_px * 3;
    for_bands(&mut out, out_stride, |dy0, band| {
        let mut v = scratch_u32((sub_cols + 1) * 4);
        let mut cached: Option<(u32, u32, u32)> = None;
        for (bi, drow) in band.chunks_exact_mut(out_stride).enumerate() {
            let dy = dy0 + bi;
            let key = (y0[dy], y1[dy], wy[dy]);
            if cached != Some(key) {
                let top_off = (key.0 as usize + row_off_px) * sstride + col_off_b;
                let top = &src_img.data[top_off..top_off + sub_bytes];
                if key.0 == key.1 || key.2 == 0 {
                    vshift_rgb_to_rgba32(top, &mut v[..sub_cols * 4]);
                } else {
                    let bot_off = (key.1 as usize + row_off_px) * sstride + col_off_b;
                    let bot = &src_img.data[bot_off..bot_off + sub_bytes];
                    vblend_rgb_to_rgba32(top, bot, key.2, &mut v[..sub_cols * 4]);
                }
                let last = (sub_cols - 1) * 4;
                v.copy_within(last..last + 4, sub_cols * 4);
                cached = Some(key);
            }
            // SAFETY: `x0[x] < sub_cols` and `v` has `(sub_cols + 1) * 4` elements with duplicated tail column.
            unsafe { hinterp_taps_to_rgb(&v, x0, wx, drow) };
        }
    });
    if let Some(f) = filtered {
        crate::buffers::recycle_box(f.data);
    }
    Image { width: rw, height: rh, data: out }
}

/// The source pixels `[x0, y0, x1, y1)` that [`resize_region`] reads to make `[rx, ry, rw, rh]` of a
/// `src_w x src_h` → `width x height` resize, so that a caller need not have the others.
pub(crate) fn region_source(
    [src_w, src_h]: [u32; 2],
    [width, height]: [u32; 2],
    [rx, ry, rw, rh]: [u32; 4],
) -> [u32; 4] {
    if rw == 0 || rh == 0 {
        return [0; 4];
    }
    let (fx, fy, pw, ph, ext_w, ext_h) = prefilter_grid(src_w, src_h, width, height);
    if [rx, ry, rw, rh] == [0, 0, width, height] || BoxFilter::new(fx, fy).is_none() {
        return [0, 0, src_w, src_h];
    }
    if src_w == fx * width && src_h == fy * height {
        return [rx * fx, ry * fy, (rx + rw) * fx, (ry + rh) * fy];
    }
    let axis = |dst: u32, grid: u32, extent: f64, factor: u32, start: u32, len: u32, src: u32| {
        let tap = |d: u32| {
            let (mut i0, mut w) = ([0], [0]);
            fill_taps_range(dst, grid, extent, d as usize, &mut i0, None, &mut w);
            i0[0]
        };
        let last = (tap(start + len - 1) + 1).min(grid - 1);
        (tap(start) * factor, ((last + 1) * factor).min(src))
    };
    let (x0, x1) = axis(width, pw, ext_w, fx, rx, rw, src_w);
    let (y0, y1) = axis(height, ph, ext_h, fy, ry, rh, src_h);
    [x0, y0, x1, y1]
}

/// Box-downsamples only the output sub-rectangle `[ox0 .. ox0 + ow) x [oy0 .. oy0 + oh)` (exact multiple).
fn box_downsample_region(
    src: &Image,
    filter: BoxFilter,
    ox0: usize,
    oy0: usize,
    ow: usize,
    oh: usize,
) -> Image {
    box_downsample_sub_alloc(src, filter, ox0, oy0, ow, oh, crate::buffers::scratch)
}

/// Box-downsamples `[ox0 .. ox0 + ow) x [oy0 .. oy0 + oh)` into a pooled TLS box scratch buffer (supports
/// partial trailing blocks when `src` is not an exact multiple of `(fx, fy)`).
fn box_downsample_sub_pooled(
    src: &Image,
    filter: BoxFilter,
    ox0: usize,
    oy0: usize,
    ow: usize,
    oh: usize,
) -> Image {
    box_downsample_sub_alloc(src, filter, ox0, oy0, ow, oh, crate::buffers::scratch_box)
}

fn box_downsample_sub_alloc(
    src: &Image,
    filter: BoxFilter,
    ox0: usize,
    oy0: usize,
    ow: usize,
    oh: usize,
    alloc: fn(usize) -> Vec<u8>,
) -> Image {
    let out_stride = ow * 3;
    let mut out = alloc(out_stride * oh);
    let sstride = src.stride();
    let sx0_b = (ox0 * filter.fx) * 3;
    let sx1_b = ((ox0 + ow) * filter.fx).min(src.width as usize) * 3;
    let sub_src_bytes = sx1_b - sx0_b;
    for_bands(&mut out, out_stride, |dy0, band| {
        let mut col = scratch_u32(sub_src_bytes);
        for (i, row) in band.chunks_exact_mut(out_stride).enumerate() {
            let oy = oy0 + dy0 + i;
            let y0 = oy * filter.fy;
            let y1 = (y0 + filter.fy).min(src.height as usize);
            sum_rows_u8_to_u32_sub(
                &mut col,
                &src.data[y0 * sstride..y1 * sstride],
                sstride,
                sx0_b,
                sub_src_bytes,
            );
            let ny = y1 - y0;
            if row.len() * filter.fx == sub_src_bytes {
                reduce_boxes(&col, row, filter.fx, ny);
            } else {
                let full_bytes = row.len() - 3;
                let (body, tail) = col.split_at(full_bytes * filter.fx);
                let (row_body, row_tail) = row.split_at_mut(full_bytes);
                if !row_body.is_empty() {
                    reduce_boxes(body, row_body, filter.fx, ny);
                }
                reduce_boxes(tail, row_tail, tail.len() / 3, ny);
            }
        }
    });
    Image { width: ow as u32, height: oh as u32, data: out }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resize_region_matches_cropped_full_resize_bit_exact() {
        for &(sw, sh, dw, dh) in &[
            (64, 48, 64, 48),   // identity
            (64, 48, 96, 72),   // upscale
            (64, 48, 45, 33),   // mild downscale (no prefilter)
            (128, 96, 64, 48),  // exact 2x box
            (192, 108, 64, 36), // exact 3x box
            (201, 137, 67, 45), // non-integer prefilter + bilinear (partial last block)
            (150, 99, 31, 19),  // large prefilter + bilinear
            (128, 97, 64, 45),  // exact on one axis only
        ] {
            let src = crate::test_util::pattern_img(sw, sh, |i| (i.wrapping_mul(2654435761) >> 13) as u8);
            let full = resize(&src, dw, dh);
            for &(rx, ry, rw, rh) in &[
                (0, 0, dw, dh),
                (0, 0, 1, 1),
                (dw - 1, dh - 1, 1, 1),
                (dw / 4, dh / 4, (dw / 2).max(1), (dh / 2).max(1)),
                (dw / 3, 0, dw - dw / 3, dh),
                (0, dh / 3, dw, dh - dh / 3),
                (dw / 2, dh / 2, 0, 0),
            ] {
                let got = resize_region(&src, dw, dh, rx, ry, rw, rh);
                // Only the pixels `region_source` names may matter.
                let [x0, y0, x1, y1] = region_source([sw, sh], [dw, dh], [rx, ry, rw, rh]);
                let mut partial = Image::new(sw, sh, [0xA5; 3]);
                for y in y0..y1 {
                    (x0..x1).for_each(|x| partial.set_pixel(x, y, src.pixel(x, y)));
                }
                assert_eq!(resize_region(&partial, dw, dh, rx, ry, rw, rh), got);
                assert_eq!((got.width, got.height), (rw, rh));
                for y in 0..rh {
                    for x in 0..rw {
                        assert_eq!(
                            got.pixel(x, y),
                            full.pixel(rx + x, ry + y),
                            "{sw}x{sh}->{dw}x{dh} crop ({rx},{ry},{rw},{rh}) at ({x},{y})"
                        );
                    }
                }
            }
        }
    }
}
