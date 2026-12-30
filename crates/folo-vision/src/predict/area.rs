//! Single-pass inference with a fixed upper bound on the number of input pixels.

use super::{Image, ImageView, Letterbox, Prediction, Predictor, Result, one_canvas_iter};

/// Pick the pre-trim target. All candidates have sides divisible by 32. At a fixed
/// long side the largest admissible short side dominates smaller choices. Stop at
/// 1.5 times the nominal side to limit both extrapolation and distinct GPU shapes.
pub(crate) fn area_canvas(w: u32, h: u32, side: u32) -> [u32; 2] {
    debug_assert!((32..=8192).contains(&side) && side.is_multiple_of(32));
    let mut best = [side; 2];
    if w == 0 || h == 0 {
        return best;
    }
    let content = |[a, b]: [u32; 2]| {
        let [rw, rh] = Letterbox::compute(w, h, a, b, &Default::default()).resized;
        rw * rh
    };
    let mut pixels = content(best);
    let blocks = side / 32;
    for long in blocks + 1..=(blocks * 3 / 2).min(8192 / 32) {
        let short = blocks * blocks / long;
        let size = if w >= h { [long * 32, short * 32] } else { [short * 32, long * 32] };
        let used = content(size);
        if used > pixels {
            best = size;
            pixels = used;
        }
    }
    best
}

impl Predictor {
    /// Run the detector once, spending up to `imgsz²` pixels on a canvas chosen for this
    /// aspect ratio. Always trims whole strides of padding. Set `refine_edges` to use
    /// the same RGB refinement as [`Self::predict_refined_edges`].
    pub fn predict_fit_area(&self, img: &Image, refine_edges: bool) -> Result<Prediction> {
        let target = area_canvas(img.width, img.height, self.cfg.imgsz);
        let mut out = if self.cfg.tta_hflip {
            self.run_chunks_hflip(&[img.into()], true, target, refine_edges)?
        } else {
            self.run_chunks(&[img], true, target, None, false, refine_edges)?
        };
        Ok(out.pop().expect("one prediction"))
    }

    /// Batch version of [`Self::predict_fit_area`]. Different requested targets in one
    /// batch fall back to the nominal square. Trim only if all cropped shapes agree.
    pub fn predict_batch_fit_area(&self, imgs: &[Image], refine_edges: bool) -> Result<Vec<Prediction>> {
        let Some((first, rest)) = imgs.split_first() else { return Ok(Vec::new()) };
        let canvas = |img: &Image| area_canvas(img.width, img.height, self.cfg.imgsz);
        let target = canvas(first);
        let target = if rest.iter().all(|img| canvas(img) == target) { target } else { [self.cfg.imgsz; 2] };
        let refs: Vec<_> = imgs.iter().map(ImageView::from).collect();
        let rect = one_canvas_iter(refs.iter().map(ImageView::size), target);
        if self.cfg.tta_hflip {
            self.run_chunks_hflip(&refs, rect, target, refine_edges)
        } else {
            self.run_chunks(&refs, rect, target, None, false, refine_edges)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maximizes_resized_pixels_and_keeps_the_shortest_winning_long_side() {
        for side in [32, 64, 128, 480, 640, 8192] {
            for [w, h] in [[640, 427], [321, 242], [200, 200], [179, 503], [1, u32::MAX]] {
                let chosen = area_canvas(w, h, side);
                assert_eq!(area_canvas(h, w, side), [chosen[1], chosen[0]]);
                assert!(chosen.into_iter().all(|n| n.is_multiple_of(32) && n <= 8192));
                assert!(chosen[0] * chosen[1] <= side * side);
                if side == 8192 {
                    assert_eq!(chosen, [side; 2]);
                    continue;
                }
                let merit = |[a, b]: [u32; 2]| {
                    let [rw, rh] = Letterbox::compute(w, h, a, b, &Default::default()).resized;
                    (rw * rh, std::cmp::Reverse(a.max(b)))
                };
                let limit = side * 3 / 2;
                for a in (32..=limit).step_by(32) {
                    for b in (32..=limit).step_by(32) {
                        if a * b <= side * side && a.max(b) >= side {
                            assert!(merit(chosen) >= merit([a, b]), "{w}x{h}, {side}, {chosen:?} vs {a}x{b}");
                        }
                    }
                }
            }
        }
    }
}
