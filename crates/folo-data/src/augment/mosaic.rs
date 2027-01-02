//! 4-image mosaic and mixup.

use super::AugmentConfig;
use super::geometry::random_affine_plane;
use crate::bbox::BBox;
use crate::image::Sample;
use crate::letterbox::PAD_VALUE;
use crate::rng::Rng;
use crate::warp::{Plane, PlaneTiles, Projective, Tile};

crate::pub_structs! {
    /// Geometric placement of one donor tile on a `2*out_w x 2*out_h` mosaic plane.
    #[derive(Clone, Copy, Debug)]
    pub(crate) struct MosaicTileSpec { pub part_idx: u8, pub fitted_size: [u32; 2], pub dst: [i64; 4], pub src: [i64; 2], }
    /// Pixel-independent mosaic layout computed from donor fitted sizes and boxes before resizing pixels.
    pub(crate) struct MosaicPlan {
        pub plane_size: [u32; 2], pub tiles: [Option<MosaicTileSpec>; 4], pub tile_count: usize, pub boxes: Vec<BBox>,
        pub weights: Option<Vec<f32>>, pub orig_areas: Vec<f32>,
    }
}

/// Computes the exact mosaic tile geometry, boxes, weights, and pre-clip box areas from each donor's
/// target fitted dimensions `fitted_sizes` without requiring donor pixels to be resized first.
pub(crate) fn plan_mosaic_rect(
    parts: [&Sample; 4],
    fitted_sizes: [[u32; 2]; 4],
    [out_w, out_h]: [u32; 2],
    rng: &mut Rng,
) -> MosaicPlan {
    let (cw, ch) = (2 * out_w as i64, 2 * out_h as i64);
    let xc = rng.uniform(out_w as f32 * 0.5, out_w as f32 * 1.5) as i64;
    let yc = rng.uniform(out_h as f32 * 0.5, out_h as f32 * 1.5) as i64;
    let mut tiles = [None; 4];
    let mut tile_count = 0usize;
    let total_boxes: usize = parts.iter().map(|p| p.boxes.len()).sum();
    let has_weights = parts.iter().any(|p| p.weights.is_some());
    let (mut boxes, mut orig_areas) = (Vec::with_capacity(total_boxes), Vec::with_capacity(total_boxes));
    let mut weights = has_weights.then(|| Vec::with_capacity(total_boxes));
    for (i, (part, [fw, fh])) in parts.into_iter().zip(fitted_sizes).enumerate() {
        if let Some(pw) = &part.weights {
            assert_eq!(pw.len(), part.boxes.len(), "mosaic part weights length must match boxes length");
        }
        let (w, h) = (fw as i64, fh as i64);
        let (x1a, x2a) = if i % 2 == 0 { ((xc - w).max(0), xc) } else { (xc, (xc + w).min(cw)) };
        let (y1a, y2a) = if i < 2 { ((yc - h).max(0), yc) } else { (yc, (yc + h).min(ch)) };
        if x2a <= x1a || y2a <= y1a {
            continue;
        }
        let x1b = if i % 2 == 0 { w - (x2a - x1a) } else { 0 };
        let y1b = if i < 2 { h - (y2a - y1a) } else { 0 };
        tiles[tile_count] = Some(MosaicTileSpec {
            part_idx: i as u8,
            fitted_size: [fw, fh],
            dst: [x1a, y1a, x2a, y2a],
            src: [x1b, y1b],
        });
        tile_count += 1;
        let (padw, padh) = ((x1a - x1b) as f32, (y1a - y1b) as f32);
        let (tx0, ty0, tx1, ty1) = (x1a as f32, y1a as f32, x2a as f32, y2a as f32);
        let (img_w, img_h) = (fw as f32, fh as f32);
        for (bi, b) in part.boxes.iter().enumerate() {
            let [x1, y1, x2, y2] = b.pixel_xyxy(fw, fh);
            let c = [
                (x1 + padw).clamp(tx0, tx1),
                (y1 + padh).clamp(ty0, ty1),
                (x2 + padw).clamp(tx0, tx1),
                (y2 + padh).clamp(ty0, ty1),
            ];
            if c[2] > c[0] && c[3] > c[1] {
                let orig_area = (x2.clamp(0.0, img_w) - x1.clamp(0.0, img_w)).max(0.0)
                    * (y2.clamp(0.0, img_h) - y1.clamp(0.0, img_h)).max(0.0);
                boxes.push(BBox::from_pixel_xyxy(b.class, c, cw as u32, ch as u32));
                orig_areas.push(orig_area);
                if let Some(ws) = weights.as_mut() {
                    ws.push(part.weights.as_ref().map_or(1.0, |pw| pw[bi]));
                }
            }
        }
    }
    MosaicPlan { plane_size: [cw as u32, ch as u32], tiles, tile_count, boxes, weights, orig_areas }
}

/// Conservative plane-space bounding box `[vx0, vy0, vx1, vy1]` (clamped to `0..plane_w x 0..plane_h`)
/// guaranteed to cover every bilinear tap read by warping `plane_w x plane_h` into `out_w x out_h` via `m`.
/// Returns `None` when the output samples zero plane pixels (singular matrix or completely out of bounds).
pub(crate) fn warp_viewport(
    m: &Projective,
    plane_w: u32,
    plane_h: u32,
    out_w: u32,
    out_h: u32,
) -> Option<[i64; 4]> {
    let (pw, ph) = (plane_w as i64, plane_h as i64);
    if pw == 0 || ph == 0 || out_w == 0 || out_h == 0 {
        return None;
    }
    if m.is_identity() && (plane_w, plane_h) == (out_w, out_h) {
        return Some([0, 0, pw, ph]);
    }
    let inv = m.inverse()?;
    if out_w > 32768 || out_h > 32768 {
        return Some([0, 0, pw, ph]);
    }
    let (x1, y1) = (out_w as f64 - 0.5, out_h as f64 - 0.5);
    let corners = [(0.5, 0.5), (x1, 0.5), (0.5, y1), (x1, y1)].map(|(x, y)| inv.apply(x, y));
    // With the horizon in the picture it can show any part of the plane.
    let [Some(a), Some(b), Some(c), Some(d)] = corners else { return Some([0, 0, pw, ph]) };
    let corners = [a, b, c, d];
    if !corners.iter().all(|&(u, v)| u.is_finite() && v.is_finite()) {
        return Some([0, 0, pw, ph]);
    }
    let (min_u, max_u, min_v, max_v) = corners
        .iter()
        .fold((corners[0].0, corners[0].0, corners[0].1, corners[0].1), |(lu, hu, lv, hv), &(u, v)| {
            (lu.min(u), hu.max(u), lv.min(v), hv.max(v))
        });
    let vx0 = ((min_u - 0.5).floor() as i64).saturating_sub(3).clamp(0, pw);
    let vx1 = ((max_u - 0.5).ceil() as i64).saturating_add(4).clamp(0, pw);
    let vy0 = ((min_v - 0.5).floor() as i64).saturating_sub(3).clamp(0, ph);
    let vy1 = ((max_v - 0.5).ceil() as i64).saturating_add(4).clamp(0, ph);
    (vx0 < vx1 && vy0 < vy1).then_some([vx0, vy0, vx1, vy1])
}

/// Tiles four samples around a random centre on a `2s x 2s` grey canvas (YOLO's mosaic).
///
/// The centre is drawn from `[s/2, 3s/2)` in both axes; image 0 goes top-left of it, 1 top-right, 2 bottom-left and
/// 3 bottom-right, each cropped by the canvas edge. Inputs are normally pre-resized so their long side is `s`. Boxes
/// are offset and clipped to each image's visible tile on the canvas; follow with an affine (as
/// [`crate::TrainTransform`] does) to get back to `s x s` and to drop boxes that became too small.
pub fn mosaic4(parts: [&Sample; 4], s: u32, rng: &mut Rng) -> Sample {
    let (plane, boxes, weights, _) = mosaic_plane_rect(parts, [s, s], rng);
    Sample { image: plane.render(), boxes, weights }
}

crate::short_fns! {
    pub fn mosaic_affine(parts: [&Sample; 4], s: u32, cfg: &AugmentConfig, rng: &mut Rng) -> Sample => mosaic_affine_rect(parts, [s, s], cfg, rng) => "[`random_affine`](super::random_affine) of [`mosaic4`] into `s x s` (the training transform's mosaic), producing\nthe same warped pixels bit for bit and drawing the same numbers from `rng`, without painting the `2s x 2s` canvas:\nthe warp reads the four tiles where they lie on it, and box filtering uses each box's original pre-clip tile area.";
    pub(crate) fn mosaic_affine_rect( parts: [&Sample; 4], out: [u32; 2], cfg: &AugmentConfig, rng: &mut Rng, ) -> Sample => { let (plane, boxes, weights, orig_areas) = mosaic_plane_rect(parts, out, rng); random_affine_plane(&plane, &boxes, weights.as_deref(), Some(&orig_areas), out[0], out[1], cfg, rng) } => "Rectangular generalisation of [`mosaic_affine`] into `out = [out_w, out_h]` from a `2*out_w x 2*out_h` plane.";
    pub(crate) fn mosaic_plane_rect<'a>( parts: [&'a Sample; 4], out: [u32; 2], rng: &mut Rng, ) -> (Plane<'a>, Vec<BBox>, Option<Vec<f32>>, Vec<f32>) => { let (plane, boxes, weights, orig_areas, _) = mosaic_plane_rect_parts(parts, out, rng); (plane, boxes, weights, orig_areas) } => "[`mosaic4`] as its canvas's tiles on a `2*out_w x 2*out_h` grey plane, its clamped boxes, optional soft weights, and pre-clip areas.";
}

/// [`mosaic_plane_rect`] plus the `0..4` donor index corresponding to each tile pushed into `plane.tiles`.
#[allow(clippy::type_complexity)]
pub(crate) fn mosaic_plane_rect_parts<'a>(
    parts: [&'a Sample; 4],
    out: [u32; 2],
    rng: &mut Rng,
) -> (Plane<'a>, Vec<BBox>, Option<Vec<f32>>, Vec<f32>, [u8; 4]) {
    let fitted = parts.map(|p| [p.image.width, p.image.height]);
    let plan = plan_mosaic_rect(parts, fitted, out, rng);
    let mut tiles = PlaneTiles::new();
    let mut tile_parts = [0u8; 4];
    for (ti, spec) in plan.tiles[..plan.tile_count].iter().flatten().enumerate() {
        let idx = spec.part_idx as usize;
        tiles.push(Tile { img: &parts[idx].image, dst: spec.dst, src: spec.src });
        tile_parts[ti] = spec.part_idx;
    }
    (
        Plane { width: plan.plane_size[0], height: plan.plane_size[1], fill: [PAD_VALUE; 3], tiles },
        plan.boxes,
        plan.weights,
        plan.orig_areas,
        tile_parts,
    )
}

/// Concatenates `src_boxes` (and optional `src_weights`) onto `dst_boxes` / `dst_weights`, materialising `1.0`s
/// only when at least one side carries soft weights.
pub(crate) fn extend_boxes_and_weights(
    dst_boxes: &mut Vec<BBox>,
    dst_weights: &mut Option<Vec<f32>>,
    src_boxes: &[BBox],
    src_weights: Option<&[f32]>,
) {
    if let Some(dw) = dst_weights.as_ref() {
        assert_eq!(dw.len(), dst_boxes.len(), "dst weights length must match boxes length");
    }
    if let Some(sw) = src_weights {
        assert_eq!(sw.len(), src_boxes.len(), "src weights length must match boxes length");
    }
    match (dst_weights.as_mut(), src_weights) {
        (None, None) => {}
        (Some(dw), Some(sw)) => dw.extend_from_slice(sw),
        (Some(dw), None) => dw.extend(std::iter::repeat_n(1.0f32, src_boxes.len())),
        (None, Some(sw)) => {
            let mut w = Vec::with_capacity(dst_boxes.len() + sw.len());
            w.resize(dst_boxes.len(), 1.0);
            w.extend_from_slice(sw);
            *dst_weights = Some(w);
        }
    }
    dst_boxes.extend_from_slice(src_boxes);
}

/// Draws the 8-bit fixed-point blend weight `wa ∈ 0..=256` for [`mixup`] (shared with the fused planar path).
#[inline]
pub(crate) fn mixup_weight(rng: &mut Rng) -> u32 {
    // Beta(32, 32) has mean 0.5 and sd ~0.062; a clamped normal is indistinguishable for this purpose.
    let r = (0.5 + 0.0620 * rng.normal()).clamp(0.0, 1.0);
    (r * 256.0).round() as u32
}

/// Blends `other` into `s` (YOLO mixup): `s = r * s + (1 - r) * other` with `r ≈ Beta(32, 32)`, and concatenates
/// the boxes. Both images must have the same size.
pub fn mixup(s: &mut Sample, other: &Sample, rng: &mut Rng) {
    assert_eq!(
        (s.image.width, s.image.height),
        (other.image.width, other.image.height),
        "mixup needs images of the same size"
    );
    let wa = mixup_weight(rng);
    let n = s.image.data.len().min(other.image.data.len());
    crate::simd::planar::mixup_blend_u8(&mut s.image.data[..n], &other.image.data[..n], wa);
    extend_boxes_and_weights(&mut s.boxes, &mut s.weights, &other.boxes, other.weights.as_deref());
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::warp::Affine;

    #[test]
    fn warp_viewport_handles_extreme_finite_translations_without_overflow() {
        for &(tx, ty) in &[
            (1e20, 0.0),
            (-1e20, 0.0),
            (0.0, 1e20),
            (0.0, -1e20),
            (1e20, 1e20),
            (-1e20, -1e20),
            (1e300, -1e300),
        ] {
            let m = Affine::translate(tx, ty);
            assert_eq!(warp_viewport(&m.into(), 1280, 1280, 640, 640), None, "tx={tx}, ty={ty}");
        }
        // Identity & singular matrices still behave as expected.
        assert_eq!(warp_viewport(&Affine::IDENTITY.into(), 640, 640, 640, 640), Some([0, 0, 640, 640]));
        assert_eq!(warp_viewport(&Affine([0.0; 6]).into(), 1280, 1280, 640, 640), None);
    }
}
