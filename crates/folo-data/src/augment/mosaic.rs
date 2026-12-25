//! 4-image mosaic and mixup.

use super::AugmentConfig;
use super::geometry::random_affine_plane;
use crate::bbox::BBox;
use crate::image::Sample;
use crate::letterbox::PAD_VALUE;
use crate::rng::Rng;
use crate::warp::{Plane, PlaneTiles, Tile};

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

/// [`random_affine`](super::random_affine) of [`mosaic4`] into `s x s` (the training transform's mosaic), producing
/// the same warped pixels bit for bit and drawing the same numbers from `rng`, without painting the `2s x 2s` canvas:
/// the warp reads the four tiles where they lie on it, and box filtering uses each box's original pre-clip tile area.
pub fn mosaic_affine(parts: [&Sample; 4], s: u32, cfg: &AugmentConfig, rng: &mut Rng) -> Sample {
    mosaic_affine_rect(parts, [s, s], cfg, rng)
}

/// Rectangular generalisation of [`mosaic_affine`] into `out = [out_w, out_h]` from a `2*out_w x 2*out_h` plane.
pub(crate) fn mosaic_affine_rect(
    parts: [&Sample; 4],
    out: [u32; 2],
    cfg: &AugmentConfig,
    rng: &mut Rng,
) -> Sample {
    let (plane, boxes, weights, orig_areas) = mosaic_plane_rect(parts, out, rng);
    random_affine_plane(&plane, &boxes, weights.as_deref(), Some(&orig_areas), out[0], out[1], cfg, rng)
}

/// [`mosaic4`] as its canvas's tiles on a `2*out_w x 2*out_h` grey plane, its clamped boxes, optional soft weights, and pre-clip areas.
pub(crate) fn mosaic_plane_rect<'a>(
    parts: [&'a Sample; 4],
    out: [u32; 2],
    rng: &mut Rng,
) -> (Plane<'a>, Vec<BBox>, Option<Vec<f32>>, Vec<f32>) {
    let (plane, boxes, weights, orig_areas, _) = mosaic_plane_rect_parts(parts, out, rng);
    (plane, boxes, weights, orig_areas)
}

/// [`mosaic_plane_rect`] plus the `0..4` donor index corresponding to each tile pushed into `plane.tiles`.
#[allow(clippy::type_complexity)]
pub(crate) fn mosaic_plane_rect_parts<'a>(
    parts: [&'a Sample; 4],
    [out_w, out_h]: [u32; 2],
    rng: &mut Rng,
) -> (Plane<'a>, Vec<BBox>, Option<Vec<f32>>, Vec<f32>, [u8; 4]) {
    let (cw, ch) = (2 * out_w as i64, 2 * out_h as i64);
    let xc = rng.uniform(out_w as f32 * 0.5, out_w as f32 * 1.5) as i64;
    let yc = rng.uniform(out_h as f32 * 0.5, out_h as f32 * 1.5) as i64;
    let mut tiles = PlaneTiles::new();
    let mut tile_parts = [0u8; 4];
    let mut tile_count = 0usize;
    let total_boxes: usize = parts.iter().map(|p| p.boxes.len()).sum();
    let has_weights = parts.iter().any(|p| p.weights.is_some());
    let (mut boxes, mut orig_areas) = (Vec::with_capacity(total_boxes), Vec::with_capacity(total_boxes));
    let mut weights = has_weights.then(|| Vec::with_capacity(total_boxes));
    for (i, part) in parts.into_iter().enumerate() {
        if let Some(pw) = &part.weights {
            assert_eq!(pw.len(), part.boxes.len(), "mosaic part weights length must match boxes length");
        }
        let (w, h) = (part.image.width as i64, part.image.height as i64);
        let (x1a, x2a) = if i % 2 == 0 { ((xc - w).max(0), xc) } else { (xc, (xc + w).min(cw)) };
        let (y1a, y2a) = if i < 2 { ((yc - h).max(0), yc) } else { (yc, (yc + h).min(ch)) };
        if x2a <= x1a || y2a <= y1a {
            continue;
        }
        let x1b = if i % 2 == 0 { w - (x2a - x1a) } else { 0 };
        let y1b = if i < 2 { h - (y2a - y1a) } else { 0 };
        tiles.push(Tile { img: &part.image, dst: [x1a, y1a, x2a, y2a], src: [x1b, y1b] });
        tile_parts[tile_count] = i as u8;
        tile_count += 1;
        let (padw, padh) = ((x1a - x1b) as f32, (y1a - y1b) as f32);
        let (tx0, ty0, tx1, ty1) = (x1a as f32, y1a as f32, x2a as f32, y2a as f32);
        let (img_w, img_h) = (part.image.width as f32, part.image.height as f32);
        for (bi, b) in part.boxes.iter().enumerate() {
            let [x1, y1, x2, y2] = b.pixel_xyxy(part.image.width, part.image.height);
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
    (
        Plane { width: cw as u32, height: ch as u32, fill: [PAD_VALUE; 3], tiles },
        boxes,
        weights,
        orig_areas,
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
