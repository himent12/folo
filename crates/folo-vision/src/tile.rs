//! Slicing Aided Hyper Inference (SAHI) tiled detection over [`crate::Predictor`].

use std::path::Path;

use folo_data::Image;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::Instant;

use crate::boxes::{IouKind, Xyxy, iou as box_iou};
use crate::error::{Error, Result};
use crate::fusion::{BoxFusion, fuse_boxes_sebf, fuse_boxes_w2};
use crate::nms::Detection;
use crate::predict::{
    ImageView, NmsOverride, Prediction, Predictor, Timing, add_preds_timing, ms, rect_canvas,
};
use crate::tta::run_range_with_oom_fallback;

/// One axis-aligned tile crop inside an image, in original-image pixel coordinates.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TileRect {
    /// Left pixel offset (`0..img_w`).
    pub x: u32,
    /// Top pixel offset (`0..img_h`).
    pub y: u32,
    /// Crop width in pixels (`1..=img_w - x`).
    pub width: u32,
    /// Crop height in pixels (`1..=img_h - y`).
    pub height: u32,
}

/// Overlap metric used when merging detections across overlapping tiles and the optional full-image pass.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum TileMergeMetric {
    /// Intersection-over-Smaller (`inter / min(area_a, area_b)`).
    #[default]
    Ios,
    /// Standard Intersection-over-Union (`inter / union`).
    Iou,
}

/// Settings for tiled inference ([`crate::Predictor::predict_tiled`]).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct TileConfig {
    /// Target tile width in pixels (clamped to image width).
    pub tile_width: u32,
    /// Target tile height in pixels (clamped to image height).
    pub tile_height: u32,
    /// Horizontal overlap ratio between adjacent tiles in `[0.0, 1.0)`.
    pub overlap_x: f32,
    /// Vertical overlap ratio between adjacent tiles in `[0.0, 1.0)`.
    pub overlap_y: f32,
    /// Also run a full-image pass alongside the tiles for large boundary-spanning objects.
    pub full_image: bool,
    /// Maximum number of cropped tiles predicted in one batch.
    pub tile_batch: usize,
    /// Overlap metric used to cluster and suppress cross-tile duplicates.
    pub merge_metric: TileMergeMetric,
    /// Merge overlap threshold in `[0.0, 1.0]`.
    pub merge_threshold: f32,
    /// Box refinement across agreeing cross-tile detections ([`BoxFusion::Vote`] by default).
    pub merge_fusion: BoxFusion,
    /// Merge across different classes (`false`: class-aware).
    pub class_agnostic: bool,
    /// Maximum merged detections kept per image.
    pub max_det: usize,
}

impl Default for TileConfig {
    fn default() -> Self {
        TileConfig {
            tile_width: 640,
            tile_height: 640,
            overlap_x: 0.2,
            overlap_y: 0.2,
            full_image: true,
            tile_batch: 8,
            merge_metric: TileMergeMetric::Ios,
            merge_threshold: 0.5,
            merge_fusion: BoxFusion::Vote,
            class_agnostic: false,
            max_det: 300,
        }
    }
}

pub(crate) fn check_unit(what: &str, v: f32, inclusive_hi: bool) -> Result<()> {
    let ok = v.is_finite() && v >= 0.0 && if inclusive_hi { v <= 1.0 } else { v < 1.0 };
    if ok {
        Ok(())
    } else {
        let hi = if inclusive_hi { "[0, 1]" } else { "[0, 1)" };
        Err(Error::Config(format!("{what} must be finite and in {hi}, got {v}")))
    }
}

impl TileConfig {
    /// Square `tile_size × tile_size` tiled config with default overlap (`0.2`), full-image pass, and IoS merge.
    pub fn new(tile_size: u32) -> Self {
        TileConfig { tile_width: tile_size, tile_height: tile_size, ..Self::default() }
    }

    /// How many boxes each tile and the full-image pass should give to [`TiledBoxes`]: [`Self::max_det`], but at least
    /// 300. The box that drops a cut one can have a lower score, and a small limit would take it away. The best box
    /// could then be one that isn't in a longer list.
    pub fn view_max_det(&self) -> usize {
        self.max_det.max(300)
    }

    /// Validate all fields before slicing or merging.
    pub fn validate(&self) -> Result<()> {
        config_error_if!(
            self.tile_width == 0 || self.tile_height == 0,
            "tile dimensions must be positive, got {}x{}",
            self.tile_width,
            self.tile_height
        );
        check_unit("tile overlap_x", self.overlap_x, false)?;
        check_unit("tile overlap_y", self.overlap_y, false)?;
        if self.tile_batch == 0 {
            return Err(Error::Config("tile_batch must be at least 1".into()));
        }
        check_unit("merge_threshold", self.merge_threshold, true)?;
        if self.max_det == 0 {
            return Err(Error::Config("tile max_det must be at least 1".into()));
        }
        Ok(())
    }
}

impl TileRect {
    /// Whether `bbox` ends at an edge that this tile shares with the rest of the `img_w * img_h` image.
    fn cuts(&self, bbox: &Xyxy, img_w: u32, img_h: u32) -> bool {
        let (left, top) = (self.x as f32 + CUT_MARGIN, self.y as f32 + CUT_MARGIN);
        let (x2, y2) = (self.x.saturating_add(self.width), self.y.saturating_add(self.height));
        (self.x > 0 && bbox.x1 <= left)
            || (self.y > 0 && bbox.y1 <= top)
            || (x2 < img_w && bbox.x2 >= x2 as f32 - CUT_MARGIN)
            || (y2 < img_h && bbox.y2 >= y2 as f32 - CUT_MARGIN)
    }
}

/// How close to an edge of its tile a box counts as cut, in image pixels.
const CUT_MARGIN: f32 = 2.0;
/// A box covers a cut one if more than this part of the cut one is inside it.
const CUT_COVER: f32 = 0.4;
/// Overlap (intersection over the smaller box) from which a cut box that stays removes much weaker ones.
const CUT_OVERLAP: f32 = 0.25;
/// A box is much weaker than a cut one if its score is below this part of the score of the cut one.
const CUT_SCORE: f32 = 0.25;

fn axis_starts(img_len: u32, tile_len: u32, overlap: f32) -> (u32, Vec<u32>) {
    let tw = tile_len.min(img_len);
    if tw == img_len {
        return (tw, vec![0]);
    }
    let overlap_px = ((tw as f64) * (overlap as f64)).round() as u32;
    let stride = tw.saturating_sub(overlap_px.min(tw - 1)).max(1);
    let (mut starts, mut pos) = (Vec::new(), 0u32);
    loop {
        starts.push(pos);
        if pos + tw >= img_len {
            break;
        }
        let next = pos.saturating_add(stride).min(img_len - tw);
        if next == pos {
            break;
        }
        pos = next;
    }
    (tw, starts)
}

/// Compute the uniform overlapping tile grid covering an `img_w × img_h` image.
pub fn compute_tiles(img_w: u32, img_h: u32, cfg: &TileConfig) -> Result<Vec<TileRect>> {
    cfg.validate()?;
    config_error_if!(img_w == 0 || img_h == 0, "cannot tile an empty image ({img_w}x{img_h})");
    let (tw, xs) = axis_starts(img_w, cfg.tile_width, cfg.overlap_x);
    let (th, ys) = axis_starts(img_h, cfg.tile_height, cfg.overlap_y);
    let count = xs
        .len()
        .checked_mul(ys.len())
        .ok_or_else(|| Error::Config(format!("tile grid overflows capacity for {img_w}x{img_h}")))?;
    let mut out = Vec::with_capacity(count);
    for &y in &ys {
        for &x in &xs {
            out.push(TileRect { x, y, width: tw, height: th });
        }
    }
    Ok(out)
}

pub(crate) fn check_image(img: &Image) -> Result<()> {
    config_error_if!(
        img.width == 0 || img.height == 0,
        "cannot predict an empty image ({}x{})",
        img.width,
        img.height
    );
    let expected = (img.width as usize)
        .checked_mul(img.height as usize)
        .and_then(|n| n.checked_mul(3))
        .ok_or_else(|| Error::Config("image dimensions overflow".into()))?;
    config_error_if!(
        img.data.len() != expected,
        "image buffer has {} bytes, expected {}x{}x3 ({expected})",
        img.data.len(),
        img.width,
        img.height
    );
    Ok(())
}

/// Crop `rect` from `img` into `dst`, reusing `dst`'s backing pixel buffer when already sized.
pub fn crop_tile_into(img: &Image, rect: TileRect, dst: &mut Image) -> Result<()> {
    check_image(img)?;
    config_error_if!(
        rect.width == 0
            || rect.height == 0
            || rect.x.checked_add(rect.width).is_none_or(|e| e > img.width)
            || rect.y.checked_add(rect.height).is_none_or(|e| e > img.height),
        "tile {rect:?} is out of bounds for {}x{} image",
        img.width,
        img.height
    );
    let dst_row = rect.width as usize * 3;
    let need = dst_row * rect.height as usize;
    (dst.width, dst.height) = (rect.width, rect.height);
    if dst.data.len() != need {
        dst.data.resize(need, 0);
    }
    let (src_stride, x_off) = (img.stride(), rect.x as usize * 3);
    for row in 0..rect.height as usize {
        let src_start = (rect.y as usize + row) * src_stride + x_off;
        let dst_start = row * dst_row;
        dst.data[dst_start..dst_start + dst_row].copy_from_slice(&img.data[src_start..src_start + dst_row]);
    }
    Ok(())
}

/// Crop `rect` from `img` using contiguous row-slice copies.
pub fn crop_tile(img: &Image, rect: TileRect) -> Result<Image> {
    let mut dst = Image { width: 0, height: 0, data: Vec::new() };
    crop_tile_into(img, rect, &mut dst)?;
    Ok(dst)
}

#[inline]
fn intersection(a: &Xyxy, b: &Xyxy) -> f64 {
    (a.x2.min(b.x2) as f64 - a.x1.max(b.x1) as f64).max(0.0)
        * (a.y2.min(b.y2) as f64 - a.y1.max(b.y1) as f64).max(0.0)
}

fn box_overlap(a: &Xyxy, b: &Xyxy, metric: TileMergeMetric) -> f32 {
    match metric {
        TileMergeMetric::Iou => box_iou(a, b, IouKind::Iou),
        TileMergeMetric::Ios => {
            let inter = intersection(a, b);
            if inter <= 0.0 {
                return 0.0;
            }
            let min_area = ((a.x2 as f64 - a.x1 as f64).max(0.0) * (a.y2 as f64 - a.y1 as f64).max(0.0))
                .min((b.x2 as f64 - b.x1 as f64).max(0.0) * (b.y2 as f64 - b.y1 as f64).max(0.0));
            if min_area <= 0.0 { 0.0 } else { (inter / min_area).min(1.0) as f32 }
        }
    }
}

#[inline]
fn clip_box(b: Xyxy, fw: f32, fh: f32) -> Option<Xyxy> {
    if !b.is_finite() {
        return None;
    }
    let c = b.clip(fw, fh);
    (c.x2 > c.x1 && c.y2 > c.y1).then_some(c)
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct MergeOptions {
    pub metric: TileMergeMetric,
    pub threshold: f32,
    pub fusion: BoxFusion,
    pub class_agnostic: bool,
    pub max_det: usize,
}

/// Merge detections gathered from overlapping tiles (and optional full-image pass) in original-image pixels.
pub fn merge_tiled_detections(
    dets: Vec<Detection>,
    img_w: u32,
    img_h: u32,
    cfg: &TileConfig,
) -> Result<Vec<Detection>> {
    cfg.validate()?;
    merge_detections(
        dets,
        img_w,
        img_h,
        MergeOptions {
            metric: cfg.merge_metric,
            threshold: cfg.merge_threshold,
            fusion: cfg.merge_fusion,
            class_agnostic: cfg.class_agnostic,
            max_det: cfg.max_det,
        },
    )
}

/// The boxes of one image from its tiles and the full-image pass, in pixels of the image, until they are merged.
///
/// A box that ends at an edge between two tiles may show only a part of its object, and can still have a higher score
/// than the box of the whole object. [`merge_tiled_detections`] would then keep the part. [`Self::merge`] looks at such
/// cut boxes last: one stays only where no other box covers much of it, or only boxes with a much lower score.
#[derive(Clone, Debug)]
pub struct TiledBoxes {
    size: [u32; 2],
    whole: Vec<Detection>,
    cut: Vec<Detection>,
}

impl TiledBoxes {
    /// No boxes yet, for an image of `img_w * img_h` pixels.
    pub fn new(img_w: u32, img_h: u32) -> Self {
        TiledBoxes { size: [img_w, img_h], whole: Vec::new(), cut: Vec::new() }
    }

    /// Add the boxes found in `tile`, or in the full image with `None`. They are in pixels of the image.
    pub fn add(&mut self, tile: Option<TileRect>, dets: impl IntoIterator<Item = Detection>) {
        let [w, h] = self.size;
        for d in dets {
            let cut = tile.is_some_and(|t| t.cuts(&d.bbox, w, h));
            if cut { self.cut.push(d) } else { self.whole.push(d) }
        }
    }

    /// Number of boxes added.
    pub fn len(&self) -> usize {
        self.whole.len() + self.cut.len()
    }

    /// Whether no box was added.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Merge the boxes that are not cut with [`merge_tiled_detections`], then add the cut ones that are still needed.
    /// The best box comes first. With equal scores, a cut box comes after the others. The order in which the tiles were
    /// added does not matter. The merge metric and threshold of `cfg` do not apply to cut boxes.
    pub fn merge(self, cfg: &TileConfig) -> Result<Vec<Detection>> {
        Ok(self.merge_with_limit(cfg)?.0)
    }

    /// [`Self::merge`], and the `max_det` that the boxes that are not cut needed for it.
    fn merge_with_limit(self, cfg: &TileConfig) -> Result<(Vec<Detection>, usize)> {
        let [w, h] = self.size;
        let cut = clean_sorted(self.cut, w as f32, h as f32);
        let mut limit = cfg.max_det;
        if cut.is_empty() {
            return Ok((merge_tiled_detections(self.whole, w, h, cfg)?, limit));
        }
        loop {
            let opts = TileConfig { max_det: limit, ..cfg.clone() };
            let whole = merge_tiled_detections(self.whole.clone(), w, h, &opts)?;
            // The boxes left out score at most `lowest`. They matter only if there is room for more boxes, because the
            // cut ones removed some, or if one of them could cover a cut box.
            let lowest = (whole.len() == limit).then(|| whole[limit - 1].score);
            let (out, last_cut) = add_cut(whole, &cut, cfg);
            let settled = |s| out.len() == cfg.max_det && last_cut.is_none_or(|c| s < CUT_SCORE * c);
            if lowest.is_none_or(settled) {
                return Ok((out, limit));
            }
            limit = limit.saturating_mul(2);
        }
    }
}

/// The best `max_det` of `whole` and of the boxes of `cut` that no other box covers, or only much weaker ones, and the
/// lowest score of a cut box among them. Both lists are sorted, the best first.
fn add_cut(mut whole: Vec<Detection>, cut: &[Detection], cfg: &TileConfig) -> (Vec<Detection>, Option<f32>) {
    let mut added: Vec<Detection> = Vec::new();
    for c in cut {
        // Neither this box nor the next ones can be among the best, or change them.
        if whole.partition_point(|d| d.score.total_cmp(&c.score).is_ge()) + added.len() >= cfg.max_det {
            break;
        }
        let same_class = |d: &Detection| cfg.class_agnostic || d.class == c.class;
        let weak = |d: &Detection| d.score < CUT_SCORE * c.score;
        let area = c.bbox.area() as f64;
        let covers = |d: &Detection| intersection(&d.bbox, &c.bbox) > CUT_COVER as f64 * area;
        if whole.iter().chain(&added).any(|d| same_class(d) && !weak(d) && covers(d)) {
            continue;
        }
        let overlaps = |d: &Detection| box_overlap(&d.bbox, &c.bbox, TileMergeMetric::Ios) > CUT_OVERLAP;
        whole.retain(|d| !(same_class(d) && weak(d) && overlaps(d)));
        added.push(*c);
    }
    let last_cut = added.last().map(|d| d.score);
    whole.append(&mut added);
    // Boxes with equal scores keep their order, so that more boxes at the end of `whole` cannot move the others.
    whole.sort_by(|a, b| b.score.total_cmp(&a.score));
    whole.truncate(cfg.max_det);
    (whole, last_cut)
}

/// The finite boxes, clipped to the image, the best first.
fn clean_sorted(dets: Vec<Detection>, fw: f32, fh: f32) -> Vec<Detection> {
    let mut clean: Vec<Detection> = dets
        .into_iter()
        .filter(|d| d.score.is_finite())
        .filter_map(|d| clip_box(d.bbox, fw, fh).map(|bbox| Detection { bbox, ..d }))
        .collect();
    clean.sort_unstable_by(Detection::cmp_desc);
    clean
}

pub(crate) fn merge_detections(
    dets: Vec<Detection>,
    img_w: u32,
    img_h: u32,
    opts: MergeOptions,
) -> Result<Vec<Detection>> {
    config_error_if!(img_w == 0 || img_h == 0, "cannot merge detections for empty image ({img_w}x{img_h})");
    check_unit("merge threshold", opts.threshold, true)?;
    if opts.max_det == 0 {
        return Err(Error::Config("merge max_det must be at least 1".into()));
    }
    let (fw, fh) = (img_w as f32, img_h as f32);
    let clean = clean_sorted(dets, fw, fh);
    if clean.is_empty() {
        return Ok(Vec::new());
    }

    let n = clean.len();
    let (mut kept, mut owners) = (Vec::<usize>::with_capacity(n.min(opts.max_det)), vec![u32::MAX; n]);
    for i in 0..n {
        let cand = &clean[i];
        let matched = kept.iter().enumerate().find_map(|(slot, &k)| {
            ((opts.class_agnostic || clean[k].class == cand.class)
                && box_overlap(&clean[k].bbox, &cand.bbox, opts.metric) > opts.threshold)
                .then_some(slot)
        });
        if let Some(slot) = matched {
            owners[i] = slot as u32;
        } else if kept.len() < opts.max_det {
            owners[i] = kept.len() as u32;
            kept.push(i);
            if kept.len() == opts.max_det && opts.fusion == BoxFusion::None {
                break;
            }
        }
    }

    let fused_boxes: Vec<Xyxy> = match opts.fusion {
        BoxFusion::None => kept.iter().map(|&k| clean[k].bbox).collect(),
        BoxFusion::Vote | BoxFusion::Dfl => {
            let (mut acc, mut sum) = (vec![[0.0f64; 4]; kept.len()], vec![0.0f64; kept.len()]);
            for (i, d) in clean.iter().enumerate() {
                if owners[i] == u32::MAX {
                    continue;
                }
                let slot = owners[i] as usize;
                let owner = kept[slot];
                if i != owner && box_iou(&clean[owner].bbox, &d.bbox, IouKind::Iou) <= opts.threshold {
                    continue;
                }
                let wt = d.score as f64;
                if wt.is_finite() && wt > 0.0 {
                    for (e, v) in d.bbox.to_array().into_iter().enumerate() {
                        acc[slot][e] += wt * v as f64;
                    }
                    sum[slot] += wt;
                }
            }
            kept.iter()
                .enumerate()
                .map(|(slot, &k)| {
                    let (old, s) = (clean[k].bbox, sum[slot]);
                    let raw = if s > 0.0 && s.is_finite() && acc[slot].iter().all(|v| v.is_finite()) {
                        Xyxy::new(
                            (acc[slot][0] / s) as f32,
                            (acc[slot][1] / s) as f32,
                            (acc[slot][2] / s) as f32,
                            (acc[slot][3] / s) as f32,
                        )
                    } else {
                        old
                    };
                    clip_box(raw, fw, fh).unwrap_or(old)
                })
                .collect()
        }
        BoxFusion::Sebf | BoxFusion::W2 => {
            let boxes: Vec<Xyxy> = clean.iter().map(|d| d.bbox).collect();
            let scores: Vec<f32> = clean.iter().map(|d| d.score).collect();
            let classes: Vec<u32> = clean.iter().map(|d| d.class).collect();
            let fuse = if opts.fusion == BoxFusion::W2 { fuse_boxes_w2 } else { fuse_boxes_sebf };
            let raw = fuse(
                &kept,
                &boxes,
                &scores,
                &classes,
                opts.class_agnostic,
                opts.threshold,
                Some(&owners),
                opts.threshold,
                None,
            );
            raw.into_iter().zip(&kept).map(|(b, &k)| clip_box(b, fw, fh).unwrap_or(clean[k].bbox)).collect()
        }
    };

    let mut out: Vec<Detection> = kept
        .into_iter()
        .zip(fused_boxes)
        .map(|(k, bbox)| Detection { bbox, score: clean[k].score, class: clean[k].class })
        .collect();
    out.truncate(opts.max_det);
    Ok(out)
}

fn grouped_mut<K: PartialEq, V>(groups: &mut Vec<(K, Vec<V>)>, key: K) -> &mut Vec<V> {
    if let Some(i) = groups.iter().position(|(k, _)| *k == key) {
        &mut groups[i].1
    } else {
        groups.push((key, Vec::new()));
        &mut groups.last_mut().expect("just pushed").1
    }
}

fn distribute_chunk_timing(
    per_img_timing: &mut [[f64; 3]],
    owners: impl Iterator<Item = usize>,
    preds: &[Prediction],
    batch_wall: f64,
) {
    if preds.is_empty() {
        return;
    }
    let mut scaled = [0.0; 3];
    add_preds_timing(&mut scaled, preds, batch_wall / preds.len() as f64);
    for img_idx in owners {
        for (dst, s) in per_img_timing[img_idx].iter_mut().zip(scaled) {
            *dst += s;
        }
    }
}

impl Predictor {
    fn run_tile_views(&self, views: &[ImageView<'_>], rect: bool, max_det: usize) -> Result<Vec<Prediction>> {
        let (imgsz, ov) = (self.config().imgsz, NmsOverride { conf: None, max_det: Some(max_det) });
        run_range_with_oom_fallback(0..views.len(), &mut |chunk| {
            self.run_chunks(&views[chunk], rect, [imgsz; 2], Some(&ov), false, false)
        })
    }

    /// Decode an image file and predict it with SAHI tiled inference ([`Predictor::predict_tiled`]).
    pub fn predict_file_tiled(&self, path: impl AsRef<Path>, tile_cfg: &TileConfig) -> Result<Prediction> {
        tile_cfg.validate()?;
        self.predict_file_with(path.as_ref(), |img| self.predict_tiled(img, tile_cfg))
    }

    /// Predict one image with Slicing Aided Hyper Inference (SAHI).
    pub fn predict_tiled(&self, img: &Image, tile_cfg: &TileConfig) -> Result<Prediction> {
        Ok(self
            .predict_batch_tiled(std::slice::from_ref(img), tile_cfg)?
            .pop()
            .expect("one image in, one out"))
    }

    /// Predict a batch of images with SAHI tiled inference, in input order.
    pub fn predict_batch_tiled(&self, imgs: &[Image], tile_cfg: &TileConfig) -> Result<Vec<Prediction>> {
        self.predict_batch_tiled_views(&imgs.iter().map(ImageView::from).collect::<Vec<_>>(), tile_cfg)
    }

    /// [`Self::predict_batch_tiled`] from borrowed pixels, in input order. Formats, strides and sizes can differ. See
    /// [`Self::predict_tiled_view`].
    pub fn predict_batch_tiled_views(
        &self,
        imgs: &[ImageView<'_>],
        tile_cfg: &TileConfig,
    ) -> Result<Vec<Prediction>> {
        tile_cfg.validate()?;
        if imgs.is_empty() {
            return Ok(Vec::new());
        }
        imgs.iter().try_for_each(ImageView::check)?;

        let (n, imgsz, rect) = (imgs.len(), self.config().imgsz, self.config().rect);
        // An image that fits one tile gets what `predict` gives, and has no cut boxes.
        let single_max_det = self.config().max_det.max(tile_cfg.max_det);
        let view_max_det = single_max_det.max(tile_cfg.view_max_det());
        type TileGroup = ([u32; 2], Vec<(usize, TileRect)>);
        type FullGroup = (([u32; 2], bool), Vec<usize>);
        let (mut is_single_tile, mut tile_groups, mut full_groups) =
            (vec![false; n], Vec::<TileGroup>::new(), Vec::<FullGroup>::new());

        for (i, img) in imgs.iter().enumerate() {
            let (width, height) = (img.width(), img.height());
            let tiles = compute_tiles(width, height, tile_cfg)?;
            if tiles.len() == 1 {
                if n == 1 {
                    let mut p =
                        self.run_tile_views(imgs, rect, single_max_det)?.pop().expect("one in, one out");
                    p.detections.truncate(tile_cfg.max_det);
                    return Ok(vec![p]);
                }
                is_single_tile[i] = true;
                grouped_mut(&mut full_groups, (rect_canvas(width, height, imgsz, rect), true)).push(i);
            } else {
                let first = tiles[0];
                let tile_canvas = rect_canvas(first.width, first.height, imgsz, rect);
                grouped_mut(&mut tile_groups, tile_canvas).extend(tiles.into_iter().map(|r| (i, r)));
                if tile_cfg.full_image {
                    grouped_mut(&mut full_groups, (rect_canvas(width, height, imgsz, rect), false)).push(i);
                }
            }
        }

        let mut per_img_timing = vec![[0.0f64; 3]; n];
        let mut single_dets = vec![Vec::<Detection>::new(); n];
        let mut boxes: Vec<_> = imgs.iter().map(|i| TiledBoxes::new(i.width(), i.height())).collect();

        for (_, jobs) in &tile_groups {
            for chunk in jobs.chunks(tile_cfg.tile_batch) {
                let t_batch = Instant::now();
                let tiles: Vec<ImageView<'_>> = chunk
                    .iter()
                    .map(|&(img_idx, r)| imgs[img_idx].crop(r.x, r.y, r.width, r.height))
                    .collect::<Result<_>>()?;
                let preds = self.run_tile_views(&tiles, rect, view_max_det)?;
                distribute_chunk_timing(
                    &mut per_img_timing,
                    chunk.iter().map(|&(idx, _)| idx),
                    &preds,
                    ms(t_batch),
                );
                for (pred, &(img_idx, tile)) in preds.into_iter().zip(chunk) {
                    let (ox, oy) = (tile.x as f32, tile.y as f32);
                    let shifted = pred
                        .detections
                        .into_iter()
                        .map(|d| Detection { bbox: d.bbox.translate(ox, oy), ..d });
                    boxes[img_idx].add(Some(tile), shifted);
                }
            }
        }

        for &((_, single), ref idxs) in &full_groups {
            let max_det = if single { single_max_det } else { view_max_det };
            for chunk in idxs.chunks(tile_cfg.tile_batch) {
                let full: Vec<ImageView<'_>> = chunk.iter().map(|&idx| imgs[idx]).collect();
                let t_batch = Instant::now();
                let preds = self.run_tile_views(&full, rect, max_det)?;
                distribute_chunk_timing(&mut per_img_timing, chunk.iter().copied(), &preds, ms(t_batch));
                for (mut pred, &img_idx) in preds.into_iter().zip(chunk) {
                    if single {
                        pred.detections.truncate(tile_cfg.max_det);
                        single_dets[img_idx] = pred.detections;
                    } else {
                        boxes[img_idx].add(None, pred.detections);
                    }
                }
            }
        }

        let t_merge_all = Instant::now();
        let merged: Vec<(Vec<Detection>, f64)> = boxes
            .into_par_iter()
            .zip(single_dets)
            .zip(&is_single_tile)
            .map(|((boxes, single), &is_single)| -> Result<(Vec<Detection>, f64)> {
                if is_single {
                    return Ok((single, 0.0));
                }
                let t0 = Instant::now();
                Ok((boxes.merge(tile_cfg)?, ms(t0)))
            })
            .collect::<Result<_>>()?;
        let merge_wall = ms(t_merge_all);
        let merge_sum: f64 = merged.iter().map(|(_, m)| *m).sum();
        let merge_scale = if merge_sum > 0.0 { merge_wall / merge_sum } else { 0.0 };

        Ok(imgs
            .iter()
            .zip(merged)
            .zip(per_img_timing)
            .map(|((img, (detections, m_ms)), [pre, inf, post])| Prediction {
                width: img.width(),
                height: img.height(),
                detections,
                timing: Timing::new(pre, inf, post + m_ms * merge_scale),
            })
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_util::det;

    #[test]
    fn compute_tiles_crop_and_config_validation() {
        let cfg = TileConfig {
            tile_width: 300,
            tile_height: 200,
            overlap_x: 0.2,
            overlap_y: 0.25,
            ..Default::default()
        };
        let tiles = compute_tiles(800, 500, &cfg).unwrap();
        assert!(
            tiles.len() > 1
                && tiles.iter().all(|t| (t.width, t.height) == (300, 200)
                    && t.x + t.width <= 800
                    && t.y + t.height <= 500)
        );
        assert!((0..800).all(|x| tiles.iter().any(|t| x >= t.x && x < t.x + t.width)));
        assert!((0..500).all(|y| tiles.iter().any(|t| y >= t.y && y < t.y + t.height)));
        assert_eq!(compute_tiles(120, 80, &cfg).unwrap(), [TileRect { x: 0, y: 0, width: 120, height: 80 }]);

        let mut img = Image::new(10, 8, [0, 0, 0]);
        for y in 0..8 {
            for x in 0..10 {
                img.set_pixel(x, y, [x as u8 * 20, y as u8 * 30, (x + y) as u8 * 10]);
            }
        }
        let rect = TileRect { x: 3, y: 2, width: 5, height: 4 };
        let crop = crop_tile(&img, rect).unwrap();
        assert_eq!((crop.width, crop.height), (5, 4));
        assert!((0..4).all(|y| (0..5).all(|x| crop.pixel(x, y) == img.pixel(rect.x + x, rect.y + y))));
        for bad in
            [TileRect { x: 8, y: 0, width: 3, height: 4 }, TileRect { x: 0, y: 0, width: 0, height: 4 }]
        {
            assert!(crop_tile(&img, bad).is_err());
        }

        let mut scratch = Image { width: 0, height: 0, data: Vec::new() };
        crop_tile_into(&img, rect, &mut scratch).unwrap();
        let ptr_before = scratch.data.as_ptr();
        let (rect2, small) =
            (TileRect { x: 1, y: 3, width: 5, height: 4 }, TileRect { x: 0, y: 0, width: 2, height: 2 });
        assert_eq!(scratch, crop);
        crop_tile_into(&img, rect2, &mut scratch).unwrap();
        assert!(scratch.data.as_ptr() == ptr_before && scratch == crop_tile(&img, rect2).unwrap());
        crop_tile_into(&img, small, &mut scratch).unwrap();
        assert_eq!(scratch, crop_tile(&img, small).unwrap());
        assert!(crop_tile_into(&img, TileRect { x: 8, y: 0, width: 3, height: 4 }, &mut scratch).is_err());

        for bad in [
            TileConfig { tile_width: 0, ..Default::default() },
            TileConfig { tile_height: 0, ..Default::default() },
            TileConfig { overlap_x: -0.1, ..Default::default() },
            TileConfig { overlap_x: 1.0, ..Default::default() },
            TileConfig { overlap_y: f32::NAN, ..Default::default() },
            TileConfig { tile_batch: 0, ..Default::default() },
            TileConfig { merge_threshold: 1.1, ..Default::default() },
            TileConfig { merge_threshold: f32::NAN, ..Default::default() },
            TileConfig { max_det: 0, ..Default::default() },
        ] {
            assert!(bad.validate().is_err());
        }
    }

    #[test]
    fn cut_boxes_stay_only_where_nothing_else_is_found() {
        let tile = TileRect { x: 50, y: 60, width: 100, height: 100 };
        let boxes = [
            // Inside, then at the left, top, right and bottom edge, and just past the margin of each.
            (Xyxy::new(80., 80., 120., 120.), false),
            (Xyxy::new(50., 80., 120., 120.), true),
            (Xyxy::new(80., 61.5, 120., 120.), true),
            (Xyxy::new(80., 80., 150., 120.), true),
            (Xyxy::new(80., 80., 120., 158.), true),
            (Xyxy::new(52.5, 62.5, 147.5, 157.5), false),
        ];
        for (bbox, cut) in boxes {
            assert_eq!(tile.cuts(&bbox, 200, 220), cut, "{bbox:?}");
            // An edge of the image cuts nothing off.
            let corner = TileRect { x: 0, y: 0, ..tile };
            assert!(!corner.cuts(&bbox.translate(-50., -60.), 100, 100), "{bbox:?}");
        }

        let cfg = TileConfig::new(100);
        let merge = |cfg: &TileConfig, full: &[Detection], tiles: &[(TileRect, Detection)]| {
            let mut boxes = TiledBoxes::new(200, 220);
            boxes.add(None, full.iter().copied());
            tiles.iter().for_each(|&(t, d)| boxes.add(Some(t), [d]));
            assert_eq!((boxes.len(), boxes.is_empty()), (full.len() + tiles.len(), false));
            boxes.merge(cfg).unwrap()
        };
        let part = det(80., 80., 150., 120., 0.9, 0);
        let whole = |score, class| det(80., 80., 180., 120., score, class);
        // The plain merge keeps the higher score, here that of a part.
        assert_eq!(merge_tiled_detections(vec![whole(0.5, 0), part], 200, 220, &cfg).unwrap()[0].score, 0.9);
        assert_eq!(merge(&cfg, &[whole(0.5, 0)], &[(tile, part)]), [whole(0.5, 0)]);
        // A much weaker box, one of another class, or none at all does not replace the part.
        assert_eq!(merge(&cfg, &[whole(0.2, 0)], &[(tile, part)]), [part]);
        assert_eq!(merge(&cfg, &[whole(0.5, 1)], &[(tile, part)]), [part, whole(0.5, 1)]);
        assert_eq!(merge(&cfg, &[], &[(tile, part)]), [part]);
        let agnostic = TileConfig { class_agnostic: true, ..cfg.clone() };
        assert_eq!(merge(&agnostic, &[whole(0.5, 1)], &[(tile, part)]), [whole(0.5, 1)]);

        // A small box inside the part does not replace it, and only a much weaker one is removed.
        let small = |score| det(90., 90., 110., 110., score, 0);
        assert_eq!(merge(&cfg, &[small(0.5)], &[(tile, part)]), [part, small(0.5)]);
        assert_eq!(merge(&cfg, &[small(0.2)], &[(tile, part)]), [part]);

        // A box inside both tiles, but at an edge of each: the better one stays, in any order of the tiles.
        let (left, right) = (TileRect { x: 0, y: 0, ..tile }, TileRect { x: 80, y: 0, ..tile });
        let (a, b) = (det(82., 20., 98., 28., 0.7, 0), det(82., 20., 98., 28.5, 0.6, 0));
        for tiles in [[(left, a), (right, b)], [(right, b), (left, a)]] {
            assert_eq!(merge(&cfg, &[], &tiles), [a]);
        }
        // `max_det` counts both kinds, and boxes outside the image or without a finite score are dropped.
        let two = TileConfig { max_det: 2, ..cfg };
        let (other, third) = (det(0., 150., 40., 200., 0.8, 0), det(82., 60., 98., 70., 0.3, 0));
        let bad = [(tile, det(250., 80., 300., 90., 0.9, 0)), (tile, det(50., 90., 70., 95., f32::NAN, 0))];
        let tiles = [(left, third), bad[0], (left, a), bad[1]];
        assert_eq!(merge(&two, &[other], &tiles), [other, a]);
    }

    /// `max_det` gives the best boxes of the merge without a limit, also where cut boxes remove others.
    #[test]
    fn max_det_counts_after_cut_boxes() {
        let tiles = compute_tiles(115, 64, &TileConfig::new(64)).unwrap();
        assert_eq!((tiles.len(), tiles[1].x), (2, 51));
        let row = |x1, x2, score| det(x1, 20., x2, 28., score, 0);
        let mut boxes = TiledBoxes::new(115, 64);
        boxes.add(None, [row(50., 55., 0.20), row(58., 64., 0.19)]);
        boxes.add(Some(tiles[0]), [row(50., 64., 0.90)]);
        boxes.add(Some(tiles[1]), [row(90., 98., 0.18)]);
        let two = TileConfig { max_det: 2, ..TileConfig::new(64) };
        assert_eq!(boxes.merge(&two).unwrap(), [row(50., 64., 0.90), row(90., 98., 0.18)]);

        let mut rng = folo_core::rng::Rng::seed(7);
        for case in 0..60 {
            let cfg = TileConfig {
                merge_fusion: [BoxFusion::Vote, BoxFusion::None, BoxFusion::Sebf, BoxFusion::W2][case % 4],
                max_det: usize::MAX,
                ..TileConfig::new(100)
            };
            let mut boxes = TiledBoxes::new(260, 100);
            for tile in compute_tiles(260, 100, &cfg).unwrap().into_iter().map(Some).chain([None]) {
                let (x, w) = tile.map_or((0., 260.), |t| (t.x as f32, 100.));
                for _ in 0..30 {
                    let (a, y, mut score) =
                        (rng.uniform(-10., w - 5.), rng.uniform(0., 80.), rng.uniform(0., 1.).powi(4));
                    if case % 3 == 0 {
                        score = (score * 8.).round() / 8.; // many equal scores
                    }
                    let (x2, y2) = ((a + rng.uniform(5., 40.)).min(w), y + rng.uniform(5., 20.));
                    let d = det(x + a.max(0.), y, x + x2, y2, score, rng.uniform(0., 2.) as u32);
                    boxes.add(tile, [d]);
                }
            }
            let all = boxes.clone().merge(&cfg).unwrap();
            for max_det in [1, 2, 3, 5, 8, 13, 40, 200] {
                let got = boxes.clone().merge(&TileConfig { max_det, ..cfg.clone() }).unwrap();
                assert_eq!(got, all[..max_det.min(all.len())], "case {case}, max_det {max_det}");
            }
        }
    }

    /// More boxes than `max_det` are merged only if they can change the result.
    #[test]
    fn merging_stops_when_the_best_boxes_are_settled() {
        let tiles = compute_tiles(115, 64, &TileConfig::new(64)).unwrap();
        let cfg = TileConfig { max_det: 5, ..TileConfig::new(64) };
        // 200 small boxes, and a cut one that is too weak to matter, that one of them could cover, or that none could.
        for (score, cut, first, limit) in [(0.6, 0.3, 0.6, 5), (0.6, 0.9, 0.9, 320), (0.2, 0.9, 0.9, 5)] {
            let mut boxes = TiledBoxes::new(115, 64);
            for i in 0..200 {
                let (x, y) = ((i % 20 * 5) as f32, (i / 20 * 5) as f32);
                boxes.add(None, [det(x, y, x + 2., y + 2., score, 0)]);
            }
            boxes.add(Some(tiles[0]), [det(50., 20., 64., 28., cut, 0)]);
            let (out, used) = boxes.merge_with_limit(&cfg).unwrap();
            assert_eq!((out.len(), out[0].score, used), (5, first, limit), "{score} {cut}");
        }

        // The box that is not cut wins a tie. A score of 0 is above one of -0.
        for (score, cut, cut_wins) in [(0.5, 0.5, false), (-0.0, 0.0, true), (0.0, -0.0, false)] {
            let (a, b) = (det(90., 20., 98., 28., score, 1), det(50., 20., 64., 28., cut, 0));
            let mut boxes = TiledBoxes::new(115, 64);
            boxes.add(None, [a]);
            boxes.add(Some(tiles[0]), [b]);
            for max_det in [1, 2] {
                let best = boxes.clone().merge(&TileConfig { max_det, ..cfg.clone() }).unwrap()[0];
                assert_eq!(best, if cut_wins { b } else { a }, "{score} {cut}, max_det {max_det}");
            }
        }
    }

    #[test]
    fn ios_iou_vote_and_sebf_tiled_merging() {
        let (full, frag) = (det(100., 100., 300., 200., 0.9, 0), det(100., 100., 180., 200., 0.8, 0));
        let cfg = TileConfig {
            merge_metric: TileMergeMetric::Ios,
            merge_threshold: 0.5,
            merge_fusion: BoxFusion::Vote,
            ..Default::default()
        };
        let merged = merge_tiled_detections(vec![frag, full], 500, 500, &cfg).unwrap();
        assert!(merged.len() == 1 && merged[0].bbox == full.bbox);
        assert_eq!(
            merge_tiled_detections(
                vec![frag, full],
                500,
                500,
                &TileConfig { merge_metric: TileMergeMetric::Iou, ..cfg }
            )
            .unwrap()
            .len(),
            2
        );

        let (d0, d1, other) = (
            det(50., 50., 100., 100., 0.9, 1),
            det(54., 52., 104., 102., 0.6, 1),
            det(51., 51., 101., 101., 0.85, 2),
        );
        for fusion in [BoxFusion::Vote, BoxFusion::Sebf] {
            let c = TileConfig { merge_fusion: fusion, merge_threshold: 0.5, ..Default::default() };
            let (a, b) = (
                merge_tiled_detections(vec![d0, d1, other], 200, 200, &c).unwrap(),
                merge_tiled_detections(vec![other, d1, d0], 200, 200, &c).unwrap(),
            );
            assert!(a == b && a.len() == 2 && a[0].bbox.x1 > 50. && a[0].bbox.x1 < 54.);
        }
        let ag = merge_tiled_detections(
            vec![d0, other],
            200,
            200,
            &TileConfig { class_agnostic: true, merge_fusion: BoxFusion::None, ..Default::default() },
        )
        .unwrap();
        assert!(ag.len() == 1 && ag[0].class == 1);

        let dets = vec![
            det(10., 10., 50., 50., 0.95, 0),
            det(14., 12., 54., 52., 0.85, 0),
            det(100., 10., 140., 50., 0.80, 0),
            det(104., 12., 144., 52., 0.70, 0),
            det(100., 12., 140., 52., 0.65, 1),
            det(104., 14., 144., 54., 0.60, 1),
        ];
        let sebf = merge_tiled_detections(
            dets,
            200,
            200,
            &TileConfig {
                merge_metric: TileMergeMetric::Iou,
                merge_threshold: 0.5,
                merge_fusion: BoxFusion::Sebf,
                ..Default::default()
            },
        )
        .unwrap();
        let strict = |v: f32, lo: f32, hi: f32| v > lo && v < hi;
        assert!(
            sebf.len() == 3
                && strict(sebf[0].bbox.x1, 10.0, 14.0)
                && strict(sebf[1].bbox.x1, 100.0, 104.0)
                && strict(sebf[2].bbox.x1, 100.0, 104.0)
                && strict(sebf[2].bbox.y1, 12.0, 14.0)
        );
    }
}
