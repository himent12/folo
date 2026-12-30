//! Fits an RGBA frame into a letterbox window without an intermediate RGB image: straight into planar `f32` (the
//! detector input) or into a packed RGB [`Image`] (the world-model and FOLO-Omni input). Both share one resize
//! driver, bit-exact with `folo_data::Letterbox::apply_planar_f32` / `apply` on the RGB channels.

use std::ops::Range;

use folo_data::resize::{RESIZE_WEIGHT_BITS, resize_plan};
use folo_data::{Image, Letterbox};

use super::box_filter::BoxFilter;
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
use super::wasm_simd;
use super::{RgbaScratch, check_rgba_len, rgba_to_rgb, simd128_or_scalar};

pub(super) const BITS: u32 = RESIZE_WEIGHT_BITS;
pub(super) const ONE: u32 = 1 << BITS;
pub(super) const SHIFT: u32 = 2 * BITS;
pub(super) const HALF: u32 = 1 << (SHIFT - 1);

/// Validated placement of the resized frame inside the output canvas, in pixels.
#[derive(Clone, Copy)]
struct Window {
    out: [usize; 2],
    resized: [usize; 2],
    left: usize,
    top: usize,
}

impl Window {
    fn new(lb: &Letterbox) -> Self {
        let ([ow, oh], [rw, rh]) = (lb.out.map(|v| v as usize), lb.resized.map(|v| v as usize));
        assert!(
            lb.pad[0].is_finite() && lb.pad[1].is_finite() && lb.pad[0] >= 0.0 && lb.pad[1] >= 0.0,
            "invalid letterbox pad {:?}",
            lb.pad
        );
        let [left, top] = lb.pad.map(|v| v as usize);
        assert!(
            left.checked_add(rw).is_some_and(|e| e <= ow) && top.checked_add(rh).is_some_and(|e| e <= oh),
            "letterbox window exceeds output"
        );
        Self { out: [ow, oh], resized: [rw, rh], left, top }
    }

    /// Elements of window row `y` in a canvas of `channels` interleaved values per pixel: the whole canvas row, and
    /// the window's range inside it.
    #[inline]
    fn row(&self, y: usize, channels: usize) -> (Range<usize>, Range<usize>) {
        let stride = self.out[0] * channels;
        let start = (self.top + y) * stride;
        (start..start + stride, self.left * channels..(self.left + self.resized[0]) * channels)
    }
}

/// Bilinear taps of one output row: the vertically blended `[R, G, B, _]` source row in fixed point (with its last
/// pixel repeated), and each output pixel's left column and right-column weight.
struct TapRow<'a> {
    v: &'a [u32],
    x0: &'a [u32],
    wx: &'a [u32],
}

/// Where [`fit_rgba`] writes: padding rows, and window rows (each with its own left and right padding).
trait Canvas {
    fn pad_rows(&mut self, rows: Range<usize>);
    /// Window row `y` from `[R, G, B, _]` pixels that are already at the output resolution.
    fn copy_row(&mut self, y: usize, rgba: &[u8]);
    /// Window row `y` from bilinear taps.
    fn blend_row(&mut self, y: usize, taps: &TapRow<'_>);
}

struct PlanarCanvas<'a> {
    planes: [&'a mut [f32]; 3],
    win: Window,
    pad: f32,
    scale: f32,
}

impl PlanarCanvas<'_> {
    /// The three window rows of row `y`, with the padding on either side filled.
    #[inline]
    fn window_row(&mut self, y: usize) -> [&mut [f32]; 3] {
        let ((row, inner), pad) = (self.win.row(y, 1), self.pad);
        self.planes.each_mut().map(|plane| {
            let row = &mut plane[row.clone()];
            row[..inner.start].fill(pad);
            row[inner.end..].fill(pad);
            &mut row[inner.clone()]
        })
    }
}

impl Canvas for PlanarCanvas<'_> {
    fn pad_rows(&mut self, rows: Range<usize>) {
        let ow = self.win.out[0];
        for plane in &mut self.planes {
            plane[rows.start * ow..rows.end * ow].fill(self.pad);
        }
    }

    #[inline]
    fn copy_row(&mut self, y: usize, rgba: &[u8]) {
        let scale = self.scale;
        let [r, g, b] = self.window_row(y);
        rgba_row_to_planar_f32_scale(rgba, scale, r, g, b);
    }

    #[inline]
    fn blend_row(&mut self, y: usize, taps: &TapRow<'_>) {
        let scale = self.scale;
        let [r, g, b] = self.window_row(y);
        hinterp_to_planar_f32_scale(taps, scale, r, g, b);
    }
}

struct RgbCanvas<'a> {
    data: &'a mut [u8],
    win: Window,
    pad: u8,
}

impl RgbCanvas<'_> {
    #[inline]
    fn window_row(&mut self, y: usize) -> &mut [u8] {
        let (row, inner) = self.win.row(y, 3);
        let row = &mut self.data[row];
        row[..inner.start].fill(self.pad);
        row[inner.end..].fill(self.pad);
        &mut row[inner]
    }
}

impl Canvas for RgbCanvas<'_> {
    fn pad_rows(&mut self, rows: Range<usize>) {
        let stride = self.win.out[0] * 3;
        self.data[rows.start * stride..rows.end * stride].fill(self.pad);
    }

    #[inline]
    fn copy_row(&mut self, y: usize, rgba: &[u8]) {
        rgba_to_rgb(rgba, self.window_row(y));
    }

    #[inline]
    fn blend_row(&mut self, y: usize, taps: &TapRow<'_>) {
        hinterp_to_rgb(taps, self.window_row(y));
    }
}

/// Direct RGBA→planar-`f32` letterbox (bit-exact with `folo_data::Letterbox::apply_planar_f32`), reusing
/// `scratch` across repeated frames (zero per-frame heap allocations for vertical blend and box-prefilter work
/// buffers once warmed up).
///
/// # Panics
/// If `lb.orig != [width, height]`, `rgba.len() != width * height * 4`, `dst.len() != 3 * out_w * out_h`, or the
/// letterbox window lies outside `lb.out`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn letterbox_rgba_planar_f32_with_scratch(
    rgba: &[u8],
    width: u32,
    height: u32,
    lb: &Letterbox,
    pad_value: u8,
    scale: f32,
    dst: &mut [f32],
    scratch: &mut RgbaScratch,
) {
    let size = check_source(rgba, width, height, lb, "letterbox_rgba_planar_f32");
    let plane = canvas_pixels(lb);
    assert_eq!(dst.len(), plane.checked_mul(3).expect("letterbox planar size overflow"));
    if plane == 0 {
        return;
    }
    let (r, rest) = dst.split_at_mut(plane);
    let (g, b) = rest.split_at_mut(plane);
    let win = Window::new(lb);
    let mut canvas = PlanarCanvas { planes: [r, g, b], win, pad: pad_value as f32 * scale, scale };
    fit_rgba(rgba, size, &win, &mut canvas, scratch);
}

/// Direct RGBA→RGB letterbox or stretch, bit-exact with stripping alpha first and then calling
/// `folo_data::Letterbox::apply` (or `folo_data::resize` for a window that fills the canvas), without ever holding
/// the frame as full-resolution RGB.
///
/// # Panics
/// If `lb.orig != [width, height]`, `rgba.len() != width * height * 4`, or the letterbox window lies outside
/// `lb.out`.
pub(crate) fn fit_rgba_to_rgb(
    rgba: &[u8],
    width: u32,
    height: u32,
    lb: &Letterbox,
    pad_value: u8,
    scratch: &mut RgbaScratch,
) -> Image {
    let size = check_source(rgba, width, height, lb, "fit_rgba_to_rgb");
    let mut data = vec![0u8; canvas_pixels(lb).checked_mul(3).expect("letterbox RGB size overflow")];
    if !data.is_empty() {
        let win = Window::new(lb);
        fit_rgba(rgba, size, &win, &mut RgbCanvas { data: &mut data, win, pad: pad_value }, scratch);
    }
    Image { width: lb.out[0], height: lb.out[1], data }
}

fn check_source(rgba: &[u8], width: u32, height: u32, lb: &Letterbox, ctx: &str) -> [usize; 2] {
    assert_eq!(lb.orig, [width, height], "letterbox geometry computed for another size");
    let (w, h, _) = check_rgba_len(rgba, width, height, ctx);
    [w, h]
}

fn canvas_pixels(lb: &Letterbox) -> usize {
    (lb.out[0] as usize).checked_mul(lb.out[1] as usize).expect("letterbox output size overflow")
}

/// Resizes a `w x h` RGBA frame into `win` of `canvas` and fills the padding around it.
fn fit_rgba(
    rgba: &[u8],
    [w, h]: [usize; 2],
    win: &Window,
    canvas: &mut impl Canvas,
    scratch: &mut RgbaScratch,
) {
    let [rw, rh] = win.resized;
    assert!(rw > 0 && rh > 0, "cannot fit a {w}x{h} frame into an empty {rw}x{rh} window");
    canvas.pad_rows(0..win.top);
    canvas.pad_rows(win.top + rh..win.out[1]);

    if [w, h] == [rw, rh] {
        for (y, row) in rgba.chunks_exact(w * 4).enumerate() {
            canvas.copy_row(y, row);
        }
        return;
    }

    let RgbaScratch { v_row, box_sums, box_out, .. } = scratch;
    let [fx, fy] = [(w / rw).max(1), (h / rh).max(1)];
    // An exact integer reduction is the box filter alone: every bilinear tap would land on a pixel with weight 0.
    if [fx * rw, fy * rh] == [w, h] {
        let filter = BoxFilter::new([w, h], [fx, fy]);
        box_out.resize(rw * 4, 0);
        for y in 0..rh {
            filter.row(rgba, y, box_sums, box_out);
            canvas.copy_row(y, box_out);
        }
        return;
    }

    let plan = resize_plan(w as u32, h as u32, rw as u32, rh as u32);
    debug_assert_eq!(plan.prefilter.map(|f| f as usize), [fx, fy]);
    let (src, sw): (&[u8], usize) = if fx >= 2 || fy >= 2 {
        let filter = BoxFilter::new([w, h], [fx, fy]);
        let [pw, ph] = filter.size();
        box_out.resize(pw * ph * 4, 0);
        for (y, row) in box_out.chunks_exact_mut(pw * 4).enumerate() {
            filter.row(rgba, y, box_sums, row);
        }
        (box_out, pw)
    } else {
        (rgba, w)
    };
    assert!(plan.x0.iter().all(|&k| (k as usize) < sw), "resize tap out of source bounds");

    let stride = sw * 4;
    v_row.resize(stride + 4, 0);
    let mut cached: Option<(u32, u32, u32)> = None;
    for y in 0..rh {
        let key = (plan.y0[y], plan.y1[y], plan.wy[y]);
        if cached != Some(key) {
            let (y0, y1, wy) = key;
            let row = |y: u32| &src[y as usize * stride..][..stride];
            if y0 == y1 || wy == 0 {
                vshift_rgba_to_u32(row(y0), &mut v_row[..stride]);
            } else {
                vblend_rgba_to_u32(row(y0), row(y1), wy, &mut v_row[..stride]);
            }
            // Duplicate trailing pixel so `x0 + 1` matches clamped `x1 == sw - 1`.
            v_row.copy_within(stride - 4..stride, stride);
            cached = Some(key);
        }
        canvas.blend_row(y, &TapRow { v: v_row, x0: &plan.x0, wx: &plan.wx });
    }
}

fn rgba_row_to_planar_f32_scale(src: &[u8], scale: f32, r: &mut [f32], g: &mut [f32], b: &mut [f32]) {
    let n = r.len();
    assert!(g.len() == n && b.len() == n && src.len() == n * 4);
    simd128_or_scalar!(wasm_simd::rgba_row_to_planar_f32_scale_simd128(src, scale, r, g, b), {
        for (i, px) in src.as_chunks::<4>().0.iter().enumerate() {
            (r[i], g[i], b[i]) = (px[0] as f32 * scale, px[1] as f32 * scale, px[2] as f32 * scale);
        }
    });
}

fn vshift_rgba_to_u32(src: &[u8], dst: &mut [u32]) {
    assert_eq!(src.len(), dst.len());
    simd128_or_scalar!(wasm_simd::vshift_u8_to_u32_simd128(src, dst), {
        for (d, &s) in dst.iter_mut().zip(src) {
            *d = (s as u32) << BITS;
        }
    });
}

fn vblend_rgba_to_u32(top: &[u8], bot: &[u8], wy: u32, dst: &mut [u32]) {
    assert!(top.len() == dst.len() && bot.len() == dst.len() && wy <= ONE);
    simd128_or_scalar!(wasm_simd::vblend_u8_to_u32_simd128(top, bot, wy, dst), {
        let w0 = ONE - wy;
        for ((d, &t), &b) in dst.iter_mut().zip(top).zip(bot) {
            *d = t as u32 * w0 + b as u32 * wy;
        }
    });
}

/// One horizontally interpolated `[R, G, B]` pixel, rounded back to `0..=255`.
#[inline(always)]
pub(super) fn interp_px(v: &[u32], x0: u32, w1: u32) -> [u32; 3] {
    let (px, w0) = (&v[x0 as usize * 4..][..8], ONE - w1);
    [0, 1, 2].map(|c| (px[c] * w0 + px[4 + c] * w1 + HALF) >> SHIFT)
}

/// Every tap's `x0 + 1` lies inside `v` (checked once per frame by [`fit_rgba`], whose `v` holds one spare pixel).
#[inline]
fn check_taps(t: &TapRow<'_>, n: usize) {
    assert!(t.x0.len() == n && t.wx.len() == n);
    debug_assert!(t.x0.iter().all(|&x| x as usize * 4 + 8 <= t.v.len()) && t.wx.iter().all(|&w| w <= ONE));
}

fn hinterp_to_planar_f32_scale(t: &TapRow<'_>, scale: f32, r: &mut [f32], g: &mut [f32], b: &mut [f32]) {
    let n = r.len();
    assert!(g.len() == n && b.len() == n);
    check_taps(t, n);
    simd128_or_scalar!(wasm_simd::hinterp_to_planar_f32_scale(t.v, t.x0, t.wx, scale, r, g, b), {
        for i in 0..n {
            [r[i], g[i], b[i]] = interp_px(t.v, t.x0[i], t.wx[i]).map(|v| v as f32 * scale);
        }
    });
}

fn hinterp_to_rgb(t: &TapRow<'_>, out: &mut [u8]) {
    let n = out.len() / 3;
    assert_eq!(out.len(), n * 3);
    check_taps(t, n);
    simd128_or_scalar!(wasm_simd::hinterp_to_rgb(t.v, t.x0, t.wx, out), {
        for (i, px) in out.as_chunks_mut::<3>().0.iter_mut().enumerate() {
            *px = interp_px(t.v, t.x0[i], t.wx[i]).map(|v| v as u8);
        }
    });
}
