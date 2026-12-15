//! Multi-scale and horizontal-flip Test-Time Augmentation ([`detect_image_tta`]) for
//! [`crate::FoloOmniModel`] and [`crate::LatentOmniModel`].
//!
//! Because `FoloOmniModel` operates at a fixed pixel/latent resolution (`RoPE2d` grid and
//! `model.config().image_size`), multi-scale TTA is expressed via centered zoom crops
//! (`crop_scales` in `(0.25, 1.0]`) stretch-resized (`ResizeMode::Stretch`) to
//! `model.config().image_size`, optionally paired with horizontally flipped views (`flip_lr`,
//! with optional involutive [`OmniTtaConfig::flip_class_map`] for directional classes). Per-view
//! detections are unmapped into original-image pixel coordinates `[0, width] x [0, height]` and
//! combined via deterministic crop-visibility-aware Weighted Box Fusion
//! ([`fuse_tta_views_with_crops`] / [`fuse_tta_views`]).

use std::borrow::Cow;
use std::cmp::Ordering;
use std::collections::BTreeMap;

use folo_core::no_grad;
use folo_data::Image;
use folo_data::world::{ResizeMode, resize_frame};
use folo_vision::boxes::Xyxy;
use folo_vision::nms::{Detection, NmsConfig};
use serde::{Deserialize, Serialize};

use crate::error::{
    OmniError, Result, builder_setters, check_ge1, check_prob_f32, check_unit_open_lo_f32, ensure_omni,
};

use super::OmniModel;
use super::helpers::{check_wasm_gpu_readback, encode_single_frame, validate_omni_model_codec};

/// Minimum exclusive centered crop ratio allowed in [`OmniTtaConfig::crop_scales`].
pub const MIN_CROP_SCALE: f32 = 0.25;

/// Default multi-scale centered crop ratios (`[1.0, 0.85]`).
pub const DEFAULT_CROP_SCALES: &[f32] = &[1.0, 0.85];

/// Default cross-view Weighted Box Fusion IoU threshold (`0.55`).
pub const DEFAULT_FUSION_IOU: f32 = 0.55;

/// Configuration for multi-scale and horizontal-flip Test-Time Augmentation
/// ([`detect_image_tta`]).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct OmniTtaConfig {
    /// Include a horizontally flipped view (`x_orig = [W - x2, W - x1]`) at every crop scale.
    pub flip_lr: bool,
    /// Centered crop scale ratios in `(0.25, 1.0]` (`1.0` = full frame; `< 1.0` = centered zoom
    /// region `[round(W * s), round(H * s)]` resized to `model.config().image_size`).
    pub crop_scales: Vec<f32>,
    /// Cross-view Weighted Box Fusion (WBF) IoU threshold in `(0.0, 1.0]`.
    pub fusion_iou: f32,
    /// Minimum number of distinct augmented views that must support a fused detection (`>= 1`).
    pub min_view_votes: usize,
    /// Optional class-ID remapping applied when unflipping detections from horizontally flipped
    /// views (e.g. swapping `left_arrow <-> right_arrow`). When `Some`, its length must match
    /// `model.omni_model().config().num_classes` and it must be a valid involution
    /// (`map[map[c]] == c` for every class `c`, guaranteeing reflection symmetry and bijectivity).
    pub flip_class_map: Option<Vec<u32>>,
}

impl Default for OmniTtaConfig {
    fn default() -> Self {
        Self {
            flip_lr: true,
            crop_scales: DEFAULT_CROP_SCALES.to_vec(),
            fusion_iou: DEFAULT_FUSION_IOU,
            min_view_votes: 1,
            flip_class_map: None,
        }
    }
}

impl OmniTtaConfig {
    /// Fast 2-view horizontal-flip TTA on the full frame (`flip_lr = true`, `crop_scales = [1.0]`).
    pub fn flip_only() -> Self {
        Self { flip_lr: true, crop_scales: vec![1.0], ..Self::default() }
    }

    /// Canonical single-view configuration (`flip_lr = false`, `crop_scales = [1.0]`).
    pub fn single_view() -> Self {
        Self { flip_lr: false, crop_scales: vec![1.0], ..Self::default() }
    }

    builder_setters! {
        /// Enable or disable horizontal-flip augmentation.
        with_flip_lr(flip_lr: bool);
        /// Set centered multi-scale crop ratios in `(0.25, 1.0]`.
        with_crop_scales(crop_scales: Vec<f32>);
        /// Set cross-view Weighted Box Fusion IoU threshold in `(0.0, 1.0]`.
        with_fusion_iou(fusion_iou: f32);
        /// Set minimum distinct view votes required to keep a fused detection (`>= 1`).
        with_min_view_votes(min_view_votes: usize);
        /// Set optional class-ID remapping applied when unflipping horizontally flipped detections.
        with_flip_class_map(flip_class_map: Option<Vec<u32>>);
    }

    /// Validate all model-independent configuration invariants.
    pub fn validate(&self) -> Result<()> {
        ensure_omni!(!self.crop_scales.is_empty(), "OmniTtaConfig: crop_scales must not be empty");
        for (idx, &scale) in self.crop_scales.iter().enumerate() {
            ensure_omni!(
                scale.is_finite() && scale > MIN_CROP_SCALE && scale <= 1.0,
                "OmniTtaConfig: crop_scales[{idx}] must be finite and in ({MIN_CROP_SCALE}, 1.0], got {scale}"
            );
        }
        check_unit_open_lo_f32("OmniTtaConfig", "fusion_iou", self.fusion_iou)?;
        check_ge1("OmniTtaConfig", "min_view_votes", self.min_view_votes)?;
        let orient_mult = if self.flip_lr { 2usize } else { 1usize };
        let max_views = self.crop_scales.len().checked_mul(orient_mult).ok_or_else(|| {
            OmniError::Invalid(format!(
                "OmniTtaConfig: view count overflows usize ({} * {orient_mult})",
                self.crop_scales.len()
            ))
        })?;
        ensure_omni!(
            self.min_view_votes <= max_views,
            "OmniTtaConfig: min_view_votes ({}) exceeds total configured views ({max_views})",
            self.min_view_votes
        );
        if let Some(ref map) = self.flip_class_map {
            ensure_omni!(!map.is_empty(), "OmniTtaConfig: flip_class_map must not be empty");
            for (src, &dst) in map.iter().enumerate() {
                ensure_omni!(
                    (dst as usize) < map.len(),
                    "OmniTtaConfig: flip_class_map[{src}] = {dst} is out of range 0..{}",
                    map.len()
                );
                ensure_omni!(
                    map[dst as usize] as usize == src,
                    "OmniTtaConfig: flip_class_map must be an involution (map[{src}] = {dst}, but map[{dst}] = {})",
                    map[dst as usize]
                );
            }
        }
        Ok(())
    }

    /// Validate all fields including `flip_class_map` length against `num_classes`.
    pub fn validate_for_classes(&self, num_classes: usize) -> Result<()> {
        self.validate()?;
        check_ge1("OmniTtaConfig", "num_classes", num_classes)?;
        if let Some(ref map) = self.flip_class_map {
            ensure_omni!(
                map.len() == num_classes,
                "OmniTtaConfig: flip_class_map len ({}) != model num_classes ({num_classes})",
                map.len()
            );
        }
        Ok(())
    }
}

/// Result of [`detect_image_tta`] in original-image pixel coordinates.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OmniTtaOutput {
    /// Fused detections in original-image pixel coordinates `[0, W] x [0, H]`, sorted in strict
    /// deterministic total order (`score desc`, `class asc`, `x1/y1/x2/y2 asc`).
    pub detections: Vec<Detection>,
    /// Number of augmented views evaluated and fused (`>= 1`).
    pub num_views: usize,
    /// Original input image resolution `[width, height]` in pixels.
    pub image_size: [u32; 2],
}

/// Axis-aligned centered crop region in original-image pixel coordinates.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TtaCropRect {
    /// Left pixel offset (`0..img_w`).
    pub x: u32,
    /// Top pixel offset (`0..img_h`).
    pub y: u32,
    /// Crop width in pixels (`1..=img_w - x`).
    pub width: u32,
    /// Crop height in pixels (`1..=img_h - y`).
    pub height: u32,
}

impl TtaCropRect {
    /// Full-frame crop covering `[0, width) x [0, height)`.
    #[inline]
    pub const fn full(width: u32, height: u32) -> Self {
        Self { x: 0, y: 0, width, height }
    }
}

/// Strict deterministic total ordering for detections:
/// `score` descending, then `class` ascending, then `x1`, `y1`, `x2`, `y2` ascending.
#[inline]
pub fn cmp_detection_desc(a: &Detection, b: &Detection) -> Ordering {
    b.score
        .total_cmp(&a.score)
        .then_with(|| a.class.cmp(&b.class))
        .then_with(|| a.bbox.x1.total_cmp(&b.bbox.x1))
        .then_with(|| a.bbox.y1.total_cmp(&b.bbox.y1))
        .then_with(|| a.bbox.x2.total_cmp(&b.bbox.x2))
        .then_with(|| a.bbox.y2.total_cmp(&b.bbox.y2))
}

/// Compute the centered crop rectangle of ratio `scale` in `(0.25, 1.0]` inside `img_w x img_h`.
pub fn centered_crop_rect(img_w: u32, img_h: u32, scale: f32) -> Result<TtaCropRect> {
    ensure_omni!(
        img_w > 0 && img_h > 0,
        "centered_crop_rect: image dimensions must be non-zero, got {img_w}x{img_h}"
    );
    ensure_omni!(
        scale.is_finite() && scale > MIN_CROP_SCALE && scale <= 1.0,
        "centered_crop_rect: scale must be finite and in ({MIN_CROP_SCALE}, 1.0], got {scale}"
    );
    if scale == 1.0 {
        return Ok(TtaCropRect::full(img_w, img_h));
    }
    let cw = ((f64::from(img_w) * f64::from(scale)).round().clamp(1.0, f64::from(img_w))) as u32;
    let ch = ((f64::from(img_h) * f64::from(scale)).round().clamp(1.0, f64::from(img_h))) as u32;
    let x = (img_w - cw) / 2;
    let y = (img_h - ch) / 2;
    Ok(TtaCropRect { x, y, width: cw, height: ch })
}

#[inline]
fn bbox_is_finite(b: &Xyxy) -> bool {
    b.x1.is_finite() && b.y1.is_finite() && b.x2.is_finite() && b.y2.is_finite()
}

fn validate_detection_finite(det: &Detection, caller: &str) -> Result<()> {
    ensure_omni!(
        det.score.is_finite() && bbox_is_finite(&det.bbox),
        "{caller}: non-finite detection ({det:?})"
    );
    ensure_omni!(
        (0.0..=1.0).contains(&det.score),
        "{caller}: detection score must be in [0.0, 1.0], got {}",
        det.score
    );
    Ok(())
}

/// Map one detection from a resized `[view_w, view_h]` augmented view (optionally horizontally
/// flipped) back into original `[img_w, img_h]` pixel coordinates, remapping class IDs via
/// `flip_class_map` when `flipped` is `true`.
///
/// Rejects non-finite detections with [`OmniError::Invalid`] and returns `Ok(None)` if the mapped
/// box collapses to zero area after clamping to image bounds.
pub fn unmap_view_detection(
    det: Detection,
    crop: TtaCropRect,
    view_size: [u32; 2],
    image_size: [u32; 2],
    flipped: bool,
    flip_class_map: Option<&[u32]>,
) -> Result<Option<Detection>> {
    validate_detection_finite(&det, "unmap_view_detection")?;
    let [vw, vh] = view_size;
    let [img_w, img_h] = image_size;
    ensure_omni!(
        vw > 0 && vh > 0 && img_w > 0 && img_h > 0,
        "unmap_view_detection: view_size {view_size:?} and image_size {image_size:?} must be non-zero"
    );
    ensure_omni!(
        crop.width > 0
            && crop.height > 0
            && crop.x.checked_add(crop.width).is_some_and(|e| e <= img_w)
            && crop.y.checked_add(crop.height).is_some_and(|e| e <= img_h),
        "unmap_view_detection: crop {crop:?} out of bounds for {img_w}x{img_h}"
    );
    let class = if flipped {
        match flip_class_map {
            Some(map) => {
                let mapped = *map.get(det.class as usize).ok_or_else(|| {
                    OmniError::Invalid(format!(
                        "unmap_view_detection: detection class {} out of bounds for flip_class_map (len {})",
                        det.class,
                        map.len()
                    ))
                })?;
                ensure_omni!(
                    (mapped as usize) < map.len() && map[mapped as usize] == det.class,
                    "unmap_view_detection: flip_class_map is not a valid involution at {} -> {mapped}",
                    det.class
                );
                mapped
            }
            None => det.class,
        }
    } else {
        det.class
    };

    let (vw_f, vh_f) = (f64::from(vw), f64::from(vh));
    let (u1, u2) = if flipped {
        ((vw_f - f64::from(det.bbox.x2)).clamp(0.0, vw_f), (vw_f - f64::from(det.bbox.x1)).clamp(0.0, vw_f))
    } else {
        (f64::from(det.bbox.x1).clamp(0.0, vw_f), f64::from(det.bbox.x2).clamp(0.0, vw_f))
    };
    let v1 = f64::from(det.bbox.y1).clamp(0.0, vh_f);
    let v2 = f64::from(det.bbox.y2).clamp(0.0, vh_f);

    let sx = f64::from(crop.width) / vw_f;
    let sy = f64::from(crop.height) / vh_f;
    let (fw, fh) = (f64::from(img_w), f64::from(img_h));
    let x1 = (f64::from(crop.x) + u1 * sx).clamp(0.0, fw) as f32;
    let y1 = (f64::from(crop.y) + v1 * sy).clamp(0.0, fh) as f32;
    let x2 = (f64::from(crop.x) + u2 * sx).clamp(0.0, fw) as f32;
    let y2 = (f64::from(crop.y) + v2 * sy).clamp(0.0, fh) as f32;

    if !(x2 > x1 && y2 > y1) {
        return Ok(None);
    }
    Ok(Some(Detection { bbox: Xyxy::new(x1, y1, x2, y2), score: det.score, class }))
}

#[inline]
fn box_iou_f64(a: [f64; 4], b: [f64; 4]) -> f64 {
    let iw = (a[2].min(b[2]) - a[0].max(b[0])).max(0.0);
    let ih = (a[3].min(b[3]) - a[1].max(b[1])).max(0.0);
    let inter = iw * ih;
    if inter <= 0.0 {
        return 0.0;
    }
    let area_a = (a[2] - a[0]).max(0.0) * (a[3] - a[1]).max(0.0);
    let area_b = (b[2] - b[0]).max(0.0) * (b[3] - b[1]).max(0.0);
    let union = area_a + area_b - inter;
    if union > 0.0 { inter / union } else { 0.0 }
}

#[inline]
fn crop_coverage_f64(b: [f64; 4], crop: TtaCropRect) -> f64 {
    let area = (b[2] - b[0]).max(0.0) * (b[3] - b[1]).max(0.0);
    if area <= 0.0 {
        return 0.0;
    }
    let cx1 = f64::from(crop.x);
    let cy1 = f64::from(crop.y);
    let cx2 = f64::from(crop.x) + f64::from(crop.width);
    let cy2 = f64::from(crop.y) + f64::from(crop.height);
    let iw = (b[2].min(cx2) - b[0].max(cx1)).max(0.0);
    let ih = (b[3].min(cy2) - b[1].max(cy1)).max(0.0);
    ((iw * ih) / area).clamp(0.0, 1.0)
}

#[inline]
fn touches_interior_crop_edge(bbox: Xyxy, crop: TtaCropRect, image_size: [u32; 2]) -> bool {
    const EDGE_EPS: f32 = 1e-3;
    let [img_w, img_h] = image_size;
    let left_int = crop.x > 0 && bbox.x1 <= crop.x as f32 + EDGE_EPS;
    let right_int = crop.x + crop.width < img_w && bbox.x2 >= (crop.x + crop.width) as f32 - EDGE_EPS;
    let top_int = crop.y > 0 && bbox.y1 <= crop.y as f32 + EDGE_EPS;
    let bot_int = crop.y + crop.height < img_h && bbox.y2 >= (crop.y + crop.height) as f32 - EDGE_EPS;
    left_int || right_int || top_int || bot_int
}

struct WbfCluster {
    class: u32,
    weighted_coords: [f64; 4],
    weight_sum: f64,
    fused_box: [f64; 4],
    view_best_score: Vec<f64>,
    distinct_views: usize,
}

/// Fuse per-view detections (already mapped into original `[img_w, img_h]` pixel coordinates)
/// using deterministic class-aware Weighted Box Fusion (WBF), assuming every view covers the full
/// image. See [`fuse_tta_views_with_crops`] for multi-scale crop visibility normalization.
pub fn fuse_tta_views(
    views: &[Vec<Detection>],
    image_size: [u32; 2],
    fusion_iou: f32,
    min_view_votes: usize,
    max_det: usize,
) -> Result<Vec<Detection>> {
    let [img_w, img_h] = image_size;
    ensure_omni!(img_w > 0 && img_h > 0, "fuse_tta_views: image_size must be non-zero, got {image_size:?}");
    let full_crops = vec![TtaCropRect::full(img_w, img_h); views.len()];
    fuse_tta_views_with_crops(views, &full_crops, image_size, fusion_iou, min_view_votes, max_det)
}

/// Fuse per-view detections with crop-visibility-aware Weighted Box Fusion (WBF).
///
/// - Each distinct view contributes **at most its single highest-scoring box** to a cluster's
///   geometry and vote count (preventing duplicate detections inside one view from double-weighting
///   the fused box or spoofing multi-view consensus).
/// - Each cluster's score is normalized by its effective visible views
///   `sum_v(if matched_in_v { 1.0 } else { inter(box, crop_v) / area(box) })`, so detections near
///   the frame border outside zoomed crops retain calibrated confidence in `[0.0, 1.0]` instead of
///   being penalized by views that physically could not see them.
/// - `min_view_votes` is capped per cluster by the number of views covering at least 50% of the
///   cluster (or matching it), so `min_view_votes > full_views` never blinds the image border.
pub fn fuse_tta_views_with_crops(
    views: &[Vec<Detection>],
    view_crops: &[TtaCropRect],
    image_size: [u32; 2],
    fusion_iou: f32,
    min_view_votes: usize,
    max_det: usize,
) -> Result<Vec<Detection>> {
    let [img_w, img_h] = image_size;
    ensure_omni!(
        img_w > 0 && img_h > 0,
        "fuse_tta_views_with_crops: image_size must be non-zero, got {image_size:?}"
    );
    let num_views = views.len();
    ensure_omni!(num_views >= 1, "fuse_tta_views_with_crops: views must not be empty");
    ensure_omni!(
        view_crops.len() == num_views,
        "fuse_tta_views_with_crops: view_crops len ({}) != views len ({num_views})",
        view_crops.len()
    );
    for (vi, crop) in view_crops.iter().enumerate() {
        ensure_omni!(
            crop.width > 0
                && crop.height > 0
                && crop.x.checked_add(crop.width).is_some_and(|e| e <= img_w)
                && crop.y.checked_add(crop.height).is_some_and(|e| e <= img_h),
            "fuse_tta_views_with_crops: view_crops[{vi}] ({crop:?}) out of bounds for {img_w}x{img_h}"
        );
    }
    check_unit_open_lo_f32("fuse_tta_views_with_crops", "fusion_iou", fusion_iou)?;
    ensure_omni!(
        min_view_votes >= 1 && min_view_votes <= num_views,
        "fuse_tta_views_with_crops: min_view_votes ({min_view_votes}) must be in 1..={num_views}"
    );

    let (fw, fh) = (f64::from(img_w), f64::from(img_h));
    let total_raw: usize = views.iter().map(Vec::len).sum();
    let mut entries: Vec<(usize, Detection)> = Vec::with_capacity(total_raw);
    for (view_idx, dets) in views.iter().enumerate() {
        for &det in dets {
            validate_detection_finite(&det, "fuse_tta_views_with_crops")?;
            if det.score == 0.0 {
                continue;
            }
            let x1 = f64::from(det.bbox.x1).clamp(0.0, fw) as f32;
            let y1 = f64::from(det.bbox.y1).clamp(0.0, fh) as f32;
            let x2 = f64::from(det.bbox.x2).clamp(0.0, fw) as f32;
            let y2 = f64::from(det.bbox.y2).clamp(0.0, fh) as f32;
            if x2 > x1 && y2 > y1 {
                entries.push((view_idx, Detection { bbox: Xyxy::new(x1, y1, x2, y2), ..det }));
            }
        }
    }
    if max_det == 0 || entries.is_empty() {
        return Ok(Vec::new());
    }

    entries.sort_unstable_by(|a, b| cmp_detection_desc(&a.1, &b.1).then_with(|| a.0.cmp(&b.0)));

    let thr = f64::from(fusion_iou);
    let mut clusters: Vec<WbfCluster> = Vec::new();
    for (view_idx, det) in entries {
        let coords =
            [f64::from(det.bbox.x1), f64::from(det.bbox.y1), f64::from(det.bbox.x2), f64::from(det.bbox.y2)];
        let s = f64::from(det.score);
        let mut best_match: Option<(usize, f64)> = None;
        for (ci, cluster) in clusters.iter().enumerate() {
            if cluster.class != det.class {
                continue;
            }
            let iou = box_iou_f64(cluster.fused_box, coords);
            if iou >= thr && best_match.is_none_or(|(_, best_iou)| iou > best_iou) {
                best_match = Some((ci, iou));
            }
        }
        if let Some((ci, _)) = best_match {
            let c = &mut clusters[ci];
            // Entries are sorted descending by score, so the first match from `view_idx` is that
            // view's highest-scoring box for this cluster. Absorb lower-scoring same-view
            // duplicates without shifting cluster coordinates or double-weighting geometry.
            if c.view_best_score[view_idx] == 0.0 {
                c.view_best_score[view_idx] = s;
                c.distinct_views += 1;
                c.weight_sum += s;
                for e in 0..4 {
                    c.weighted_coords[e] += s * coords[e];
                    if coords[e] != c.fused_box[e] {
                        c.fused_box[e] = c.weighted_coords[e] / c.weight_sum;
                    }
                }
            }
        } else {
            let mut view_best_score = vec![0.0f64; num_views];
            view_best_score[view_idx] = s;
            clusters.push(WbfCluster {
                class: det.class,
                weighted_coords: [s * coords[0], s * coords[1], s * coords[2], s * coords[3]],
                weight_sum: s,
                fused_box: coords,
                view_best_score,
                distinct_views: 1,
            });
        }
    }

    let mut out = Vec::with_capacity(clusters.len().min(max_det));
    for c in clusters {
        let mut eff_views = 0.0f64;
        let mut covering_views = 0usize;
        for (vi, &crop) in view_crops.iter().enumerate() {
            if c.view_best_score[vi] > 0.0 {
                eff_views += 1.0;
                covering_views += 1;
            } else {
                let cov = crop_coverage_f64(c.fused_box, crop);
                eff_views += cov;
                if cov >= 0.5 {
                    covering_views += 1;
                }
            }
        }
        let req_votes = min_view_votes.min(covering_views.max(1));
        if c.distinct_views < req_votes {
            continue;
        }
        let score_sum: f64 = c.view_best_score.iter().sum();
        let score = if eff_views > 0.0 { (score_sum / eff_views).clamp(0.0, 1.0) as f32 } else { 0.0 };
        if !score.is_finite() || score <= 0.0 {
            continue;
        }
        let x1 = c.fused_box[0].clamp(0.0, fw) as f32;
        let y1 = c.fused_box[1].clamp(0.0, fh) as f32;
        let x2 = c.fused_box[2].clamp(0.0, fw) as f32;
        let y2 = c.fused_box[3].clamp(0.0, fh) as f32;
        if x2 > x1 && y2 > y1 {
            out.push(Detection { bbox: Xyxy::new(x1, y1, x2, y2), score, class: c.class });
        }
    }

    out.sort_unstable_by(cmp_detection_desc);
    out.truncate(max_det);
    Ok(out)
}

fn validate_image(image: &Image, caller: &str) -> Result<()> {
    ensure_omni!(
        image.width > 0 && image.height > 0,
        "{caller}: image dimensions must be non-zero, got {}x{}",
        image.width,
        image.height
    );
    let expected = (image.width as usize)
        .checked_mul(image.height as usize)
        .and_then(|n| n.checked_mul(3))
        .ok_or_else(|| {
        OmniError::Invalid(format!(
            "{caller}: image dimensions {}x{} overflow buffer length",
            image.width, image.height
        ))
    })?;
    ensure_omni!(
        image.data.len() == expected,
        "{caller}: image buffer length {} != {}x{}x3 ({expected})",
        image.data.len(),
        image.width,
        image.height
    );
    Ok(())
}

fn crop_image(image: &Image, rect: TtaCropRect) -> Image {
    let row_bytes = rect.width as usize * 3;
    let mut data = vec![0u8; row_bytes * rect.height as usize];
    let src_stride = image.stride();
    let x_off = rect.x as usize * 3;
    for row in 0..rect.height as usize {
        let src_start = (rect.y as usize + row) * src_stride + x_off;
        let dst_start = row * row_bytes;
        data[dst_start..dst_start + row_bytes].copy_from_slice(&image.data[src_start..src_start + row_bytes]);
    }
    Image { width: rect.width, height: rect.height, data }
}

fn build_flipped_nms<'a>(nms: &'a NmsConfig, flip_class_map: Option<&[u32]>) -> Cow<'a, NmsConfig> {
    let Some(map) = flip_class_map else {
        return Cow::Borrowed(nms);
    };
    if nms.classes.is_none() && nms.per_class_conf.is_none() {
        return Cow::Borrowed(nms);
    }
    let mut flipped = nms.clone();
    if let Some(ref orig_classes) = nms.classes {
        let mut mapped = Vec::new();
        for (flip_c, &orig_c) in map.iter().enumerate() {
            if orig_classes.contains(&orig_c) {
                mapped.push(flip_c as u32);
            }
        }
        flipped.classes = Some(mapped);
    }
    if nms.per_class_conf.is_some() {
        let mut mapped = BTreeMap::new();
        for (flip_c, &orig_c) in map.iter().enumerate() {
            let thr = nms.conf_for_class(orig_c);
            if thr.to_bits() != nms.conf.to_bits() {
                mapped.insert(flip_c as u32, thr);
            }
        }
        flipped.per_class_conf = (!mapped.is_empty()).then_some(mapped);
    }
    Cow::Owned(flipped)
}

fn detect_view_image<M: OmniModel>(
    model: &M,
    view: &Image,
    nms: &NmsConfig,
    iou_alpha: f32,
) -> Result<Vec<Detection>> {
    let omni = model.omni_model();
    let _ng = no_grad();
    if model.codec().is_pixel_identity() {
        omni.detect_image(view, nms, iou_alpha)
    } else {
        let z = encode_single_frame(model, view, omni.device(), omni.weight_dtype(), "detect_image_tta")?;
        let (head, _, _) = omni.forward_vision_inner(&z, None, true)?;
        let mut batch = head.detections(nms, iou_alpha)?;
        Ok(batch.pop().unwrap_or_default())
    }
}

/// Run multi-scale and horizontal-flip Test-Time Augmentation over any [`OmniModel`]
/// ([`crate::FoloOmniModel`] or [`crate::LatentOmniModel`]) on an arbitrary-resolution RGB
/// [`Image`].
///
/// - When `cfg.flip_lr == false` and `cfg.crop_scales == [1.0]`, runs a single canonical view
///   matching single-frame `detect_image` after clipping boxes to `[0, W] x [0, H]`, dropping
///   zero-area boxes, and sorting deterministically (`cmp_detection_desc`).
/// - For multi-scale crops (`scale < 1.0`), extracts the centered `[round(W * s), round(H * s)]`
///   region, stretch-resizes (`ResizeMode::Stretch`) to `model.config().image_size`, runs
///   detection, and maps every box back into `[0, image.width] x [0, image.height]`.
/// - Combines multi-view detections via crop-visibility-aware Weighted Box Fusion
///   ([`fuse_tta_views_with_crops`]) sorted in strict total order (`score desc`, `class asc`,
///   `x1/y1/x2/y2 asc`), keeping border detections calibrated and preventing crop-edge truncation
///   duplicates when a full-frame view is included.
///
/// On `wasm32-unknown-unknown`, GPU (WebGPU) models return [`OmniError::Invalid`] because
/// synchronous readback is unsupported.
pub fn detect_image_tta<M: OmniModel>(
    model: &M,
    image: &Image,
    nms: &NmsConfig,
    iou_alpha: f32,
    cfg: &OmniTtaConfig,
) -> Result<OmniTtaOutput> {
    check_wasm_gpu_readback(model.omni_model().device(), "detect_image_tta")?;
    validate_image(image, "detect_image_tta")?;
    validate_omni_model_codec(model, "detect_image_tta")?;
    check_prob_f32("detect_image_tta", "iou_alpha", iou_alpha)?;
    ensure_omni!(
        nms.conf.is_finite() && nms.iou.is_finite(),
        "detect_image_tta: nms conf ({}) and iou ({}) must be finite",
        nms.conf,
        nms.iou
    );
    if let Some(ref map) = nms.per_class_conf {
        for (&cls, &thr) in map {
            ensure_omni!(
                thr.is_finite() && (0.0..=1.0).contains(&thr),
                "detect_image_tta: nms.per_class_conf[{cls}] must be finite and in [0.0, 1.0], got {thr}"
            );
        }
    }
    let num_classes = model.omni_model().config().num_classes;
    cfg.validate_for_classes(num_classes)?;

    let image_size = [image.width, image.height];
    let model_size = model.config().image_size;
    let full_rect = TtaCropRect::full(image.width, image.height);

    let mut crop_rects = Vec::with_capacity(cfg.crop_scales.len());
    for &scale in &cfg.crop_scales {
        let rect = centered_crop_rect(image.width, image.height, scale)?;
        if !crop_rects.contains(&rect) {
            crop_rects.push(rect);
        }
    }
    let orient_mult = if cfg.flip_lr { 2usize } else { 1usize };
    let num_views = crop_rects.len().checked_mul(orient_mult).ok_or_else(|| {
        OmniError::Invalid(format!(
            "detect_image_tta: view count overflows usize ({} * {orient_mult})",
            crop_rects.len()
        ))
    })?;
    ensure_omni!(
        cfg.min_view_votes <= num_views,
        "detect_image_tta: min_view_votes ({}) exceeds resolved unique view count ({num_views})",
        cfg.min_view_votes
    );

    // Single canonical full-frame view fast path (matches `detect_image` after clipping & sorting).
    if !cfg.flip_lr && crop_rects.len() == 1 && crop_rects[0] == full_rect {
        if image_size == model_size {
            let raw = detect_view_image(model, image, nms, iou_alpha)?;
            let (fw, fh) = (image.width as f32, image.height as f32);
            let mut dets = Vec::with_capacity(raw.len());
            for d in raw {
                validate_detection_finite(&d, "detect_image_tta")?;
                let c = d.bbox.clip(fw, fh);
                if c.x2 > c.x1 && c.y2 > c.y1 {
                    dets.push(Detection { bbox: c, ..d });
                }
            }
            dets.sort_unstable_by(cmp_detection_desc);
            dets.truncate(nms.max_det);
            return Ok(OmniTtaOutput { detections: dets, num_views: 1, image_size });
        }
        let resized = resize_frame(image, model_size, ResizeMode::Stretch);
        let raw = detect_view_image(model, &resized, nms, iou_alpha)?;
        let mut dets = Vec::with_capacity(raw.len());
        for d in raw {
            if let Some(mapped) = unmap_view_detection(d, full_rect, model_size, image_size, false, None)? {
                dets.push(mapped);
            }
        }
        dets.sort_unstable_by(cmp_detection_desc);
        dets.truncate(nms.max_det);
        return Ok(OmniTtaOutput { detections: dets, num_views: 1, image_size });
    }

    let has_full_view = crop_rects.contains(&full_rect);
    let flipped_nms = cfg.flip_lr.then(|| build_flipped_nms(nms, cfg.flip_class_map.as_deref()));
    let mut per_view_dets: Vec<Vec<Detection>> = Vec::with_capacity(num_views);
    let mut per_view_crops: Vec<TtaCropRect> = Vec::with_capacity(num_views);

    for &rect in &crop_rects {
        let is_zoomed_with_full = has_full_view && rect != full_rect;
        let cropped: Cow<'_, Image> =
            if rect == full_rect { Cow::Borrowed(image) } else { Cow::Owned(crop_image(image, rect)) };
        let view_img: Cow<'_, Image> = if [cropped.width, cropped.height] == model_size {
            cropped
        } else {
            Cow::Owned(resize_frame(&cropped, model_size, ResizeMode::Stretch))
        };

        let raw = detect_view_image(model, &view_img, nms, iou_alpha)?;
        let mut mapped = Vec::with_capacity(raw.len());
        for d in raw {
            if let Some(m) = unmap_view_detection(d, rect, model_size, image_size, false, None)?
                && !(is_zoomed_with_full && touches_interior_crop_edge(m.bbox, rect, image_size))
            {
                mapped.push(m);
            }
        }
        per_view_dets.push(mapped);
        per_view_crops.push(rect);

        if let Some(ref f_nms) = flipped_nms {
            let flipped_img = view_img.oriented(2);
            let raw_flip = detect_view_image(model, &flipped_img, f_nms, iou_alpha)?;
            let mut mapped_flip = Vec::with_capacity(raw_flip.len());
            for d in raw_flip {
                if let Some(m) = unmap_view_detection(
                    d,
                    rect,
                    model_size,
                    image_size,
                    true,
                    cfg.flip_class_map.as_deref(),
                )? && !(is_zoomed_with_full && touches_interior_crop_edge(m.bbox, rect, image_size))
                {
                    mapped_flip.push(m);
                }
            }
            per_view_dets.push(mapped_flip);
            per_view_crops.push(rect);
        }
    }

    let detections = if per_view_dets.len() == 1 {
        let mut dets = per_view_dets.pop().unwrap_or_default();
        dets.sort_unstable_by(cmp_detection_desc);
        dets.truncate(nms.max_det);
        dets
    } else {
        fuse_tta_views_with_crops(
            &per_view_dets,
            &per_view_crops,
            image_size,
            cfg.fusion_iou,
            cfg.min_view_votes,
            nms.max_det,
        )?
    };

    Ok(OmniTtaOutput { detections, num_views, image_size })
}
