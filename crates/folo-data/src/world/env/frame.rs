//! The per-frame canvas of the 2D environments: a prepared backdrop, and a frame that copies and re-quantises only
//! the pixels its sprites touch.
//!
//! Drawing blends in `f32`, so a frame cannot start from quantised pixels. Copying the whole `f32` backdrop and
//! quantising the whole canvas for every step costs far more than the sprites do, though: a [`Backdrop`] therefore
//! keeps both forms, and a [`FrameCanvas`] starts from the bytes and tracks one touched span per row. The bytes are
//! those of drawing on a full copy of the backdrop.

use crate::image::Image;
use crate::synthetic::raster::{Canvas, Paint, Prim, Surface, draw, quantize};
use crate::world::augment::apply_rgb_lut;
use std::cell::Cell;

type RgbLut = [[u8; 256]; 3];

crate::pub_structs! {
    /// A static background, ready to draw frames on.
    pub(crate) struct Backdrop { canvas: Canvas, rgb: Vec<u8> => "`canvas` quantised, with `lut` applied.", lut: Option<RgbLut>, }
}

impl Backdrop {
    crate::short_fns! {
        pub(crate) fn new(canvas: Canvas) -> Self => Self::with_lut(canvas, None);
        pub(crate) fn draw_over(&self, paint: impl FnOnce(&mut Canvas)) -> Self => { let mut canvas = self.canvas.clone(); paint(&mut canvas); Self::with_lut(canvas, self.lut) } => "This backdrop with more drawn on it.";
        pub(crate) fn with_lut(canvas: Canvas, lut: Option<RgbLut>) -> Self => { let mut rgb = vec![0; canvas.px.len() * 3]; quantize_rgb(&canvas.px, &mut rgb, lut.as_ref()); Backdrop { canvas, rgb, lut } } => "A backdrop whose frames get `lut` applied to every quantised pixel.";
    }
}

crate::short_fns!(fn quantize_rgb(px: &[[f32; 3]], out: &mut [u8], lut: Option<&RgbLut>) => { quantize(px.as_flattened(), out); if let Some(lut) = lut { apply_rgb_lut(out, lut); } };);

crate::pub_structs! {
    /// `f32` pixels (stale outside this frame's spans) and the touched `[lo, hi)` span of each row.
    #[derive(Default)]
    struct Scratch { px: Vec<[f32; 3]>, spans: Vec<[usize; 2]>, }
}

/// Pixels up to which a thread keeps its scratch canvas between frames (`512x512`, 3 MiB).
const KEEP_PIXELS: usize = 512 * 512;

thread_local! {
    static SCRATCH: Cell<Option<Scratch>> = const { Cell::new(None) };
}

crate::pub_structs! {
    /// One frame being drawn over a [`Backdrop`].
    pub(crate) struct FrameCanvas<'a> { bg: &'a Backdrop, scratch: Scratch, }
}

impl<'a> FrameCanvas<'a> {
    pub(crate) fn new(bg: &'a Backdrop) -> Self {
        let mut scratch = SCRATCH.try_with(Cell::take).ok().flatten().unwrap_or_default();
        let n = bg.canvas.px.len();
        if scratch.px.len() < n {
            // Zero pages come from the system untouched, so a large canvas costs only the rows it draws.
            scratch.px = vec![[0.0; 3]; n];
        }
        scratch.spans.clear();
        scratch.spans.resize(bg.canvas.h, [0, 0]);
        FrameCanvas { bg, scratch }
    }

    crate::short_fns! {
        pub(crate) fn draw(&mut self, prims: &[Prim], paint: &Paint) => { draw(self, prims, paint); };
        pub(crate) fn to_image_clean(&self) -> Image => { let (w, mut data) = (self.bg.canvas.w, self.bg.rgb.clone()); for (y, &[lo, hi]) in self.scratch.spans.iter().enumerate().filter(|(_, [lo, hi])| lo < hi) { let (a, b) = (y * w + lo, y * w + hi); quantize_rgb(&self.scratch.px[a..b], &mut data[a * 3..b * 3], self.bg.lut.as_ref()); } Image { width: w as u32, height: self.bg.canvas.h as u32, data } };
    }
}

impl Surface for FrameCanvas<'_> {
    crate::short_fns!(fn size(&self) -> (usize, usize) => (self.bg.canvas.w, self.bg.canvas.h););

    fn span(&mut self, y: usize, x0: usize, x1: usize) -> &mut [[f32; 3]] {
        let row = y * self.bg.canvas.w;
        if x0 >= x1 {
            return &mut [];
        }
        let (src, dst) = (&self.bg.canvas.px, &mut self.scratch.px);
        let mut fill = |a: usize, b: usize| {
            if a < b {
                dst[row + a..row + b].copy_from_slice(&src[row + a..row + b]);
            }
        };
        let span = &mut self.scratch.spans[y];
        let [lo, hi] = *span;
        if lo == hi {
            fill(x0, x1);
            *span = [x0, x1];
        } else {
            // One span per row: the gap up to a span further along the row is filled in too.
            fill(x0, lo);
            fill(hi, x1);
            *span = [lo.min(x0), hi.max(x1)];
        }
        &mut dst[row + x0..row + x1]
    }
}

impl Drop for FrameCanvas<'_> {
    crate::short_fns!(fn drop(&mut self) => { if self.scratch.px.len() <= KEEP_PIXELS { let scratch = std::mem::take(&mut self.scratch); let _ = SCRATCH.try_with(|s| s.set(Some(scratch))); } };);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;
    use crate::world::env::{fill_canvas_rect, shaded_paint};

    fn noise(w: usize, h: usize, rng: &mut Rng) -> Canvas {
        let mut c = Canvas::new(w, h);
        // Outside [0, 1] too: the quantiser clamps.
        c.px.iter_mut().for_each(|p| *p = std::array::from_fn(|_| rng.uniform(-0.05, 1.05)));
        c
    }

    /// Frames equal drawing on a full copy, for sprites that overlap, leave gaps, and cross every edge.
    #[test]
    fn frames_match_drawing_on_a_full_copy() {
        let mut rng = Rng::new(5);
        for (w, h) in [(64, 48), (33, 70), (600, 500), (64, 48)] {
            let mut lut = [[0u8; 256]; 3];
            lut.iter_mut().flatten().enumerate().for_each(|(i, v)| *v = (i * 7 % 251) as u8);
            for lut in [None, Some(lut)] {
                let bg = noise(w, h, &mut rng);
                let backdrop = Backdrop::with_lut(bg.clone(), lut);
                for _ in 0..6 {
                    let (mut full, mut frame) = (bg.clone(), FrameCanvas::new(&backdrop));
                    for _ in 0..rng.below(9) {
                        let c = [rng.uniform(-9.0, w as f32 + 9.0), rng.uniform(-9.0, h as f32 + 9.0)];
                        let r = rng.uniform(0.2, 14.0);
                        let prims = [
                            Prim::Disc { c, r },
                            Prim::Annulus { c, mid: r, half: 1.2 },
                            Prim::Poly(vec![c, [c[0] + r, c[1] + 2.0], [c[0] - 3.0, c[1] + r]]),
                        ];
                        let k = rng.below(3);
                        let paint = shaded_paint([200, 90, 30], 0.08, ([0.6, 0.6], 0.15), 0.08);
                        full.draw(&prims[k..], &paint);
                        frame.draw(&prims[k..], &paint);
                        let (x, y) = (rng.below(w + 4), rng.below(h + 4));
                        fill_canvas_rect(&mut full, x, y, x + 5, y + 3, [0.3, 0.6, 0.9]);
                        fill_canvas_rect(&mut frame, x, y, x + 5, y + 3, [0.3, 0.6, 0.9]);
                    }
                    let mut want = full.to_image_clean();
                    if let Some(lut) = &lut {
                        apply_rgb_lut(&mut want.data, lut);
                    }
                    assert!(frame.to_image_clean() == want, "{w}x{h} lut={}", lut.is_some());
                }
            }
        }
    }
}
