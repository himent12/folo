//! Motion-guided adaptive high-resolution cropping ([`AdaptiveCropRunner`]) and full-frame-preserving
//! crop detection merging ([`merge_full_and_crop_detections`]) for [`crate::FoloOmniModel`] and
//! [`crate::LatentOmniModel`].
//!
//! Combines [`AdaptiveCropProposer`] (strictly causal, deterministic, zero-steady-state-allocation
//! motion salience + track priors + sweep fallback) with batched crop inference reusing
//! [`super::tiled`]'s packing, OOM-halving batch fallback, and letterbox unmapping, then merges
//! crop detections with full-frame detections while protecting intact full-frame large objects
//! against higher-score cropped fragments.

pub mod proposer;
#[cfg(test)]
mod tests;

pub use proposer::*;

use folo_core::{no_grad, with_autocast};
use folo_data::{Image, Letterbox, LetterboxOptions};
use folo_vision::boxes::{IouKind, Xyxy, iou as box_iou};
use folo_vision::fusion::{BoxFusion, fuse_boxes_sebf, fuse_boxes_w2};
use folo_vision::nms::{Detection, NmsConfig};
use folo_vision::tile::{TileConfig, TileMergeMetric, TileRect, merge_tiled_detections};
use serde::{Deserialize, Serialize};

use super::tiled::{
    ViewSpec, VisionExecSpec, cmp_det_desc, has_letterbox_padding, pack_view_chunk, release_gpu_pool,
    run_range_with_oom_fallback, run_vision_batch, unmap_tile_detections, uses_dfl_aux, validate_image_for,
    validate_nms_and_alpha_for,
};
use super::{OmniModel, helpers};
use crate::error::{OmniError, Result, ensure_omni};

/// Tolerance in original-frame pixels for detecting whether a crop detection touches an interior
/// crop boundary.
const INTERIOR_EDGE_TOL_PX: f32 = 2.0;

#[cfg(not(target_arch = "wasm32"))]
struct Timer(std::time::Instant);
#[cfg(not(target_arch = "wasm32"))]
impl Timer {
    #[inline]
    fn start() -> Self {
        Self(std::time::Instant::now())
    }
    #[inline]
    fn elapsed_ms(&self) -> f64 {
        self.0.elapsed().as_secs_f64() * 1000.0
    }
}

#[cfg(target_arch = "wasm32")]
struct Timer;
#[cfg(target_arch = "wasm32")]
impl Timer {
    #[inline]
    fn start() -> Self {
        Self
    }
    #[inline]
    fn elapsed_ms(&self) -> f64 {
        0.0
    }
}

/// Per-frame telemetry emitted by [`AdaptiveCropRunner::run_on_frame`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct AdaptiveCropStats {
    /// Total crops proposed for this frame (`<= cfg.max_crops`).
    pub crops_proposed: usize,
    /// Proposals originating from causal track priors.
    pub track_crops: usize,
    /// Proposals originating from inner-core motion salience.
    pub motion_crops: usize,
    /// Proposals originating from round-robin sweep fallback.
    pub sweep_crops: usize,
    /// Crops evaluated through the crop detector.
    pub crops_executed: usize,
    /// Total raw unmapped detections produced across executed crops before filtering.
    pub crop_detections_raw: usize,
    /// Crop detections retained after class allow-list and interior-edge filtering.
    pub crop_detections_kept: usize,
    /// Final merged detections returned for the frame.
    pub merged_detections: usize,
    /// Wall-clock milliseconds spent generating crop proposals (`0.0` on `wasm32`).
    pub propose_ms: f64,
    /// Wall-clock milliseconds spent packing, inferring, and unmapping crops (`0.0` on `wasm32`).
    pub infer_ms: f64,
    /// Wall-clock milliseconds spent filtering, deduplicating, and merging detections (`0.0` on `wasm32`).
    pub merge_ms: f64,
}

/// Combined output of [`AdaptiveCropRunner::run_on_frame`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AdaptiveCropOutput {
    /// Final merged detections in original-frame pixel coordinates `[0, width] x [0, height]`,
    /// sorted deterministically by descending score.
    pub detections: Vec<Detection>,
    /// Per-detection provenance aligned 1-to-1 with [`Self::detections`]: `true` when the merged
    /// cluster originated from a full-frame overview detection (even if refined via box fusion with
    /// an overlapping crop detection or clipped during border sanitization), `false` when it
    /// originated solely from crops.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub detection_from_overview: Vec<bool>,
    /// Proposed crops evaluated on this frame (`<= cfg.max_crops`).
    pub proposals: Vec<AdaptiveCropProposal>,
    /// Per-frame proposal, detection, and timing telemetry.
    pub stats: AdaptiveCropStats,
}

/// Stateful batched runner for motion-guided adaptive high-resolution cropping over any [`OmniModel`].
///
/// Reuses scratch buffers (`crop_scratch`, `planar_buf`) and [`AdaptiveCropProposer`]'s temporal
/// buffers across frames, and supports an optional `class_remap` table when running a dedicated
/// subset/reordered crop detector alongside a primary detector.
#[derive(Clone, Debug)]
pub struct AdaptiveCropRunner {
    proposer: AdaptiveCropProposer,
    crop_scratch: Image,
    planar_buf: Vec<f32>,
    class_remap: Option<Vec<Option<u32>>>,
}

impl AdaptiveCropRunner {
    /// Construct a new adaptive crop runner from a validated [`AdaptiveCropConfig`].
    pub fn new(cfg: AdaptiveCropConfig) -> Result<Self> {
        Ok(Self {
            proposer: AdaptiveCropProposer::new(cfg)?,
            crop_scratch: Image { width: 0, height: 0, data: Vec::new() },
            planar_buf: Vec::new(),
            class_remap: None,
        })
    }

    /// Configure an optional crop-model → primary-model class index remap table.
    ///
    /// Entries mapping to `Some(primary_class)` rewrite `Detection::class` before filtering and
    /// merging; entries mapping to `None` (or out-of-range crop class IDs) are dropped cleanly.
    pub fn with_class_remap(mut self, remap: Vec<Option<u32>>) -> Self {
        self.class_remap = Some(remap);
        self
    }

    /// Replace or clear the active crop-model → primary-model class index remap table.
    pub fn set_class_remap(&mut self, remap: Option<Vec<Option<u32>>>) {
        self.class_remap = remap;
    }

    /// Borrow the active [`AdaptiveCropConfig`].
    #[inline]
    pub fn config(&self) -> &AdaptiveCropConfig {
        self.proposer.config()
    }

    /// Borrow the underlying [`AdaptiveCropProposer`].
    #[inline]
    pub fn proposer(&self) -> &AdaptiveCropProposer {
        &self.proposer
    }

    /// Reset temporal proposer state while preserving scratch buffer capacities.
    pub fn reset(&mut self) {
        self.proposer.reset();
    }

    /// Propose bounded motion-guided crops for `frame`, evaluate `crop_model` on those crops in
    /// bounded chunks (`cfg.batch_crops`, with GPU OOM chunk halving), unmap detections to
    /// original-frame coordinates, apply optional `class_remap`, and merge with `full_frame_dets`
    /// while protecting intact full-frame boxes against cropped fragments.
    pub fn run_on_frame<M: OmniModel + ?Sized>(
        &mut self,
        crop_model: &M,
        frame: &Image,
        full_frame_dets: &[Detection],
        tracks: &[CropTrackHint],
        crop_nms: &NmsConfig,
        iou_alpha: f32,
    ) -> Result<AdaptiveCropOutput> {
        const CALLER: &str = "AdaptiveCropRunner::run_on_frame";
        validate_nms_and_alpha_for(crop_nms, iou_alpha, CALLER)?;
        validate_image_for(frame, CALLER)?;
        let (c_z, _ds, latent_h, latent_w) = helpers::validate_omni_model_codec(crop_model, CALLER)?;

        let omni = crop_model.omni_model();
        let exec = VisionExecSpec {
            device: omni.device(),
            dtype: omni.weight_dtype(),
            c_z,
            latent_hw: [latent_h, latent_w],
        };
        helpers::check_wasm_gpu_readback(exec.device, CALLER)?;

        let [target_w_usize, target_h_usize] = omni.config().image_size;
        let target_w = u32::try_from(target_w_usize).map_err(|_| {
            OmniError::Invalid(format!("{CALLER}: model width {target_w_usize} exceeds u32::MAX"))
        })?;
        let target_h = u32::try_from(target_h_usize).map_err(|_| {
            OmniError::Invalid(format!("{CALLER}: model height {target_h_usize} exceeds u32::MAX"))
        })?;

        let t_prop = Timer::start();
        let proposals: Vec<AdaptiveCropProposal> = self.proposer.propose_image(frame, tracks)?.to_vec();
        let propose_ms = t_prop.elapsed_ms();

        let (mut track_crops, mut motion_crops, mut sweep_crops) = (0usize, 0usize, 0usize);
        for p in &proposals {
            match p.origin {
                CropOrigin::TrackPrior => track_crops += 1,
                CropOrigin::MotionSalience => motion_crops += 1,
                CropOrigin::SweepFallback => sweep_crops += 1,
            }
        }

        let cfg = self.proposer.config().clone();
        // Translate `cfg.crop_classes` (primary class IDs) into crop-model class IDs so per-crop
        // NMS/top-K filters disallowed classes before applying `crop_nms.max_det`.
        let (effective_crop_nms, skip_crop_infer) =
            resolve_effective_crop_nms(crop_nms, cfg.crop_classes.as_deref(), self.class_remap.as_deref());

        let t_infer = Timer::start();
        let lb_opts =
            LetterboxOptions { scale_up: true, stride: None, center: true, pad_value: cfg.pad_value };
        let views: Vec<ViewSpec> = if skip_crop_infer {
            Vec::new()
        } else {
            proposals
                .iter()
                .map(|p| {
                    let rect = p.rect;
                    let lb = if rect.width == target_w && rect.height == target_h {
                        Letterbox::identity(target_w, target_h)
                    } else {
                        Letterbox::compute(rect.width, rect.height, target_w, target_h, &lb_opts)
                    };
                    ViewSpec { crop: Some(rect), letterbox: lb }
                })
                .collect()
        };

        let dfl_aux = uses_dfl_aux(&effective_crop_nms);
        let mut per_crop_dets: Vec<(TileRect, Vec<Detection>)> = Vec::with_capacity(views.len());
        let mut crop_detections_raw = 0usize;

        let _ng = no_grad();
        with_autocast(false, || -> Result<()> {
            let mut on_oom = || release_gpu_pool(exec.device);
            let mut start = 0usize;
            while start < views.len() {
                let end = (start + cfg.batch_crops).min(views.len());
                let chunk_out = run_range_with_oom_fallback(start..end, &mut on_oom, &mut |sub| {
                    let sub_views = &views[sub];
                    let batch_t = pack_view_chunk(
                        frame,
                        sub_views,
                        target_w,
                        target_h,
                        cfg.pad_value,
                        &mut self.crop_scratch,
                        &mut self.planar_buf,
                        CALLER,
                    )?;
                    let batch_dets = run_vision_batch(
                        crop_model,
                        &batch_t,
                        sub_views,
                        exec,
                        &effective_crop_nms,
                        iou_alpha,
                        CALLER,
                    )?;
                    ensure_omni!(
                        batch_dets.len() == sub_views.len(),
                        "{CALLER}: head returned {} detection lists for {} views",
                        batch_dets.len(),
                        sub_views.len()
                    );
                    let mut out_pairs = Vec::with_capacity(sub_views.len());
                    for (dets_raw, view) in batch_dets.into_iter().zip(sub_views) {
                        let rect = view.crop.expect("crop view always has rect");
                        let mut mapped = unmap_tile_detections(
                            &dets_raw,
                            &view.letterbox,
                            Some(rect),
                            [frame.width, frame.height],
                        )?;
                        if dfl_aux
                            && has_letterbox_padding(&view.letterbox)
                            && mapped.len() > effective_crop_nms.max_det
                        {
                            mapped.sort_unstable_by(cmp_det_desc);
                            mapped.truncate(effective_crop_nms.max_det);
                        }
                        let raw_count = mapped.len();
                        if let Some(ref remap) = self.class_remap {
                            mapped.retain_mut(|d| {
                                if let Some(&Some(primary_cls)) = remap.get(d.class as usize) {
                                    d.class = primary_cls;
                                    true
                                } else {
                                    false
                                }
                            });
                        }
                        out_pairs.push((rect, mapped, raw_count));
                    }
                    Ok(out_pairs)
                })?;
                for (rect, mapped, raw_count) in chunk_out {
                    crop_detections_raw += raw_count;
                    per_crop_dets.push((rect, mapped));
                }
                start = end;
            }
            Ok(())
        })?;
        let infer_ms = t_infer.elapsed_ms();

        let t_merge = Timer::start();
        let crop_runs: Vec<(TileRect, &[Detection])> =
            per_crop_dets.iter().map(|(rect, dets)| (*rect, dets.as_slice())).collect();
        let (detections, detection_from_overview, crop_detections_kept) =
            merge_full_and_crop_detections_inner(
                full_frame_dets,
                &crop_runs,
                [frame.width, frame.height],
                &cfg,
            );
        let merge_ms = t_merge.elapsed_ms();

        let stats = AdaptiveCropStats {
            crops_proposed: proposals.len(),
            track_crops,
            motion_crops,
            sweep_crops,
            crops_executed: views.len(),
            crop_detections_raw,
            crop_detections_kept,
            merged_detections: detections.len(),
            propose_ms,
            infer_ms,
            merge_ms,
        };
        Ok(AdaptiveCropOutput { detections, detection_from_overview, proposals, stats })
    }
}

/// Filter, deduplicate, and merge unmapped crop detections with `full_frame` detections in
/// original-image pixel coordinates `[0, frame_wh[0]] x [0, frame_wh[1]]` (`wasm32`-clean).
///
/// 1. Filters each crop detection by finiteness, positive area, optional `cfg.crop_classes`, and
///    interior-crop-edge truncation (`touches_interior_edge && max(bw/cw, bh/ch) > crop_edge_max_frac`).
/// 2. Deduplicates retained crop detections across overlapping crops via class-aware
///    [`folo_vision::tile::merge_tiled_detections`].
/// 3. Merges with `full_frame` detections while protecting intact full-frame boxes against smaller
///    overlapping cropped fragments (`area(c) < full_frame_protect_area_ratio * area(f)` and
///    `IoS(f, c) >= merge_threshold`, even when `c.score > f.score`).
pub fn merge_full_and_crop_detections(
    full_frame: &[Detection],
    crop_runs: &[(TileRect, &[Detection])],
    frame_wh: [u32; 2],
    cfg: &AdaptiveCropConfig,
) -> Vec<Detection> {
    merge_full_and_crop_detections_inner(full_frame, crop_runs, frame_wh, cfg).0
}

#[cfg(test)]
pub(crate) fn merge_full_and_crop_detections_with_origin(
    full_frame: &[Detection],
    crop_runs: &[(TileRect, &[Detection])],
    frame_wh: [u32; 2],
    cfg: &AdaptiveCropConfig,
) -> (Vec<Detection>, Vec<bool>) {
    let (dets, from_overview, _) = merge_full_and_crop_detections_inner(full_frame, crop_runs, frame_wh, cfg);
    (dets, from_overview)
}

fn merge_full_and_crop_detections_inner(
    full_frame: &[Detection],
    crop_runs: &[(TileRect, &[Detection])],
    frame_wh: [u32; 2],
    cfg: &AdaptiveCropConfig,
) -> (Vec<Detection>, Vec<bool>, usize) {
    let [img_w, img_h] = frame_wh;
    if img_w == 0 || img_h == 0 || cfg.max_det == 0 {
        return (Vec::new(), Vec::new(), 0);
    }
    let (fw, fh) = (img_w as f32, img_h as f32);
    let threshold = if cfg.merge_threshold.is_finite() { cfg.merge_threshold.clamp(0.0, 1.0) } else { 0.5 };
    let protect_ratio = if cfg.full_frame_protect_area_ratio.is_finite() {
        cfg.full_frame_protect_area_ratio.clamp(0.0, 1.0)
    } else {
        0.75
    };
    let edge_max_frac =
        if cfg.crop_edge_max_frac.is_finite() { cfg.crop_edge_max_frac.clamp(0.0, 1.0) } else { 0.15 };

    // Step 1: sanitize and filter unmapped crop detections.
    let mut kept_crop_dets = Vec::new();
    for &(crop, dets) in crop_runs {
        if crop.width == 0 || crop.height == 0 {
            continue;
        }
        let crop_x1 = crop.x as f32;
        let crop_y1 = crop.y as f32;
        let crop_x2 = crop.x.saturating_add(crop.width) as f32;
        let crop_y2 = crop.y.saturating_add(crop.height) as f32;
        let cw_f = crop.width as f32;
        let ch_f = crop.height as f32;
        let left_interior = crop.x > 0;
        let right_interior = crop.x.saturating_add(crop.width) < img_w;
        let top_interior = crop.y > 0;
        let bottom_interior = crop.y.saturating_add(crop.height) < img_h;

        for &d in dets {
            let Some(clean) = sanitize_det(d, fw, fh) else {
                continue;
            };
            if let Some(ref allow) = cfg.crop_classes
                && !allow.contains(&clean.class)
            {
                continue;
            }
            let touches_interior_edge = (left_interior && clean.bbox.x1 <= crop_x1 + INTERIOR_EDGE_TOL_PX)
                || (right_interior && clean.bbox.x2 >= crop_x2 - INTERIOR_EDGE_TOL_PX)
                || (top_interior && clean.bbox.y1 <= crop_y1 + INTERIOR_EDGE_TOL_PX)
                || (bottom_interior && clean.bbox.y2 >= crop_y2 - INTERIOR_EDGE_TOL_PX);
            let max_span_frac = (clean.bbox.width() / cw_f).max(clean.bbox.height() / ch_f);
            if touches_interior_edge && max_span_frac > edge_max_frac {
                continue;
            }
            kept_crop_dets.push(clean);
        }
    }
    let crop_detections_kept = kept_crop_dets.len();

    // Step 2: deduplicate kept crop detections across overlapping crops without prematurely
    // truncating at `cfg.max_det` before Step 3 drops protected full-frame fragments.
    let mut deduped_crops = if kept_crop_dets.is_empty() {
        Vec::new()
    } else {
        let tile_cfg = TileConfig {
            merge_metric: cfg.merge_metric,
            merge_threshold: threshold,
            merge_fusion: cfg.merge_fusion,
            class_agnostic: false,
            max_det: kept_crop_dets.len().max(1),
            ..TileConfig::default()
        };
        merge_tiled_detections(kept_crop_dets, img_w, img_h, &tile_cfg).unwrap_or_default()
    };
    deduped_crops.sort_unstable_by(cmp_det_desc);

    // Step 3: full-frame-preserving merge.
    let mut full_clean: Vec<Detection> = full_frame.iter().filter_map(|&d| sanitize_det(d, fw, fh)).collect();
    full_clean.sort_unstable_by(cmp_det_desc);

    struct FullCluster {
        orig: Detection,
        orig_area: f64,
        members: Vec<Detection>,
    }
    struct CropCluster {
        owner: Detection,
        members: Vec<Detection>,
    }

    let mut full_clusters: Vec<FullCluster> = full_clean
        .into_iter()
        .map(|f| FullCluster { orig_area: box_area_f64(&f.bbox), orig: f, members: vec![f] })
        .collect();
    let mut crop_clusters: Vec<CropCluster> = Vec::new();

    for c in deduped_crops {
        let area_c = box_area_f64(&c.bbox);

        // Full-frame large-object protection: suppress cropped fragments strictly smaller than
        // `protect_ratio * area(f)` with `IoS(f, c) >= threshold` even if `c.score > f.score`.
        let protected = full_clusters.iter().any(|fc| {
            fc.orig.class == c.class && area_c < f64::from(protect_ratio) * fc.orig_area && {
                let ios = box_ios(&fc.orig.bbox, &c.bbox);
                ios > 0.0 && ios >= threshold
            }
        });
        if protected {
            continue;
        }

        // Same-scale overlap with an intact full-frame detection.
        let mut best_full: Option<(usize, f32)> = None;
        for (idx, fc) in full_clusters.iter().enumerate() {
            if fc.orig.class != c.class {
                continue;
            }
            let ov = box_overlap(&fc.orig.bbox, &c.bbox, cfg.merge_metric);
            if ov > 0.0 && ov >= threshold && best_full.is_none_or(|(_, best_ov)| ov > best_ov) {
                best_full = Some((idx, ov));
            }
        }
        if let Some((idx, _)) = best_full {
            full_clusters[idx].members.push(c);
            continue;
        }

        // Crop-vs-crop boundary deduplication (covers exact `== threshold`).
        let mut best_crop: Option<(usize, f32)> = None;
        for (idx, cc) in crop_clusters.iter().enumerate() {
            if cc.owner.class != c.class {
                continue;
            }
            let ov = box_overlap(&cc.owner.bbox, &c.bbox, cfg.merge_metric);
            if ov > 0.0 && ov >= threshold && best_crop.is_none_or(|(_, best_ov)| ov > best_ov) {
                best_crop = Some((idx, ov));
            }
        }
        if let Some((idx, _)) = best_crop {
            crop_clusters[idx].members.push(c);
        } else {
            crop_clusters.push(CropCluster { owner: c, members: vec![c] });
        }
    }

    let mut tagged = Vec::with_capacity(full_clusters.len() + crop_clusters.len());
    for fc in full_clusters {
        let det = if fc.members.len() == 1 {
            fc.orig
        } else {
            fuse_cluster(&fc.members, Some((fc.orig.bbox, fc.orig_area)), fw, fh, threshold, cfg.merge_fusion)
        };
        tagged.push((det, true));
    }
    for cc in crop_clusters {
        let det = if cc.members.len() == 1 {
            cc.owner
        } else {
            fuse_cluster(&cc.members, None, fw, fh, threshold, cfg.merge_fusion)
        };
        tagged.push((det, false));
    }

    tagged.sort_unstable_by(|(a, a_ov), (b, b_ov)| cmp_det_desc(a, b).then_with(|| b_ov.cmp(a_ov)));
    tagged.truncate(cfg.max_det);
    let mut out = Vec::with_capacity(tagged.len());
    let mut from_overview = Vec::with_capacity(tagged.len());
    for (det, is_ov) in tagged {
        out.push(det);
        from_overview.push(is_ov);
    }
    (out, from_overview, crop_detections_kept)
}

fn fuse_cluster(
    members: &[Detection],
    full_guard: Option<(Xyxy, f64)>,
    fw: f32,
    fh: f32,
    threshold: f32,
    fusion: BoxFusion,
) -> Detection {
    debug_assert!(!members.is_empty());
    let mut best_idx = 0usize;
    for i in 1..members.len() {
        if cmp_det_desc(&members[i], &members[best_idx]).is_lt() {
            best_idx = i;
        }
    }
    let best = members[best_idx];

    let raw_bbox = match fusion {
        BoxFusion::None => best.bbox,
        BoxFusion::Vote | BoxFusion::Dfl => {
            let mut acc = [0.0f64; 4];
            let mut sum = 0.0f64;
            for d in members {
                let wt = f64::from(d.score);
                if wt.is_finite() && wt > 0.0 {
                    for (e, v) in d.bbox.to_array().into_iter().enumerate() {
                        acc[e] += wt * f64::from(v);
                    }
                    sum += wt;
                }
            }
            if sum > 0.0 && sum.is_finite() && acc.iter().all(|v| v.is_finite()) {
                let cand = Xyxy::new(
                    (acc[0] / sum) as f32,
                    (acc[1] / sum) as f32,
                    (acc[2] / sum) as f32,
                    (acc[3] / sum) as f32,
                );
                clip_valid_box(cand, fw, fh).unwrap_or(best.bbox)
            } else {
                best.bbox
            }
        }
        BoxFusion::Sebf | BoxFusion::W2 => {
            let boxes: Vec<Xyxy> = members.iter().map(|d| d.bbox).collect();
            let scores: Vec<f32> = members.iter().map(|d| d.score).collect();
            let classes: Vec<u32> = members.iter().map(|d| d.class).collect();
            let owners = vec![0u32; members.len()];
            let kept = [best_idx];
            let fused = if fusion == BoxFusion::W2 {
                fuse_boxes_w2(
                    &kept,
                    &boxes,
                    &scores,
                    &classes,
                    false,
                    threshold,
                    Some(&owners),
                    threshold,
                    None,
                )
            } else {
                fuse_boxes_sebf(
                    &kept,
                    &boxes,
                    &scores,
                    &classes,
                    false,
                    threshold,
                    Some(&owners),
                    threshold,
                    None,
                )
            };
            fused.first().copied().and_then(|b| clip_valid_box(b, fw, fh)).unwrap_or(best.bbox)
        }
    };

    // Never shrink a full-frame box when merging with overlapping crop detections (allow f32 ULP rounding).
    let bbox = match full_guard {
        Some((orig_box, orig_area)) if box_area_f64(&raw_bbox) < orig_area * (1.0 - 1e-4) => orig_box,
        _ => raw_bbox,
    };
    Detection { bbox, score: best.score, class: best.class }
}

#[inline]
fn box_is_finite(b: &Xyxy) -> bool {
    b.x1.is_finite() && b.y1.is_finite() && b.x2.is_finite() && b.y2.is_finite()
}

#[inline]
fn clip_valid_box(b: Xyxy, fw: f32, fh: f32) -> Option<Xyxy> {
    if !box_is_finite(&b) {
        return None;
    }
    let c = b.clip(fw, fh);
    (c.x2 > c.x1 && c.y2 > c.y1).then_some(c)
}

#[inline]
fn sanitize_det(d: Detection, fw: f32, fh: f32) -> Option<Detection> {
    if !d.score.is_finite() {
        return None;
    }
    clip_valid_box(d.bbox, fw, fh).map(|bbox| Detection { bbox, score: d.score, class: d.class })
}

#[inline]
fn box_area_f64(b: &Xyxy) -> f64 {
    (f64::from(b.x2) - f64::from(b.x1)).max(0.0) * (f64::from(b.y2) - f64::from(b.y1)).max(0.0)
}

#[inline]
fn box_ios(a: &Xyxy, b: &Xyxy) -> f32 {
    let inter_w = (f64::from(a.x2.min(b.x2)) - f64::from(a.x1.max(b.x1))).max(0.0);
    let inter_h = (f64::from(a.y2.min(b.y2)) - f64::from(a.y1.max(b.y1))).max(0.0);
    let inter = inter_w * inter_h;
    if inter <= 0.0 {
        return 0.0;
    }
    let min_area = box_area_f64(a).min(box_area_f64(b));
    if min_area <= 0.0 { 0.0 } else { (inter / min_area).min(1.0) as f32 }
}

#[inline]
fn box_overlap(a: &Xyxy, b: &Xyxy, metric: TileMergeMetric) -> f32 {
    match metric {
        TileMergeMetric::Iou => box_iou(a, b, IouKind::Iou),
        TileMergeMetric::Ios => box_ios(a, b),
    }
}

/// Translate primary-space `crop_classes` through `class_remap` into crop-model class IDs and
/// intersect with any caller-provided `crop_nms.classes` so per-crop NMS/top-K filters disallowed
/// classes before applying `max_det`.
fn resolve_effective_crop_nms(
    crop_nms: &NmsConfig,
    crop_classes: Option<&[u32]>,
    class_remap: Option<&[Option<u32>]>,
) -> (NmsConfig, bool) {
    let mut mapped_allow: Option<Vec<u32>> = match (crop_classes, class_remap) {
        (Some(allow), Some(remap)) => Some(
            remap
                .iter()
                .enumerate()
                .filter_map(|(crop_cls, &primary)| {
                    primary.filter(|p| allow.contains(p)).map(|_| crop_cls as u32)
                })
                .collect(),
        ),
        (Some(allow), None) => Some(allow.to_vec()),
        (None, Some(remap)) => Some(
            remap
                .iter()
                .enumerate()
                .filter_map(|(crop_cls, &primary)| primary.map(|_| crop_cls as u32))
                .collect(),
        ),
        (None, None) => None,
    };
    if let Some(ref existing) = crop_nms.classes {
        mapped_allow = Some(match mapped_allow {
            Some(ids) => ids.into_iter().filter(|id| existing.contains(id)).collect(),
            None => existing.clone(),
        });
    }
    match mapped_allow {
        Some(mut ids) => {
            ids.sort_unstable();
            ids.dedup();
            let skip = ids.is_empty();
            let mut nms = crop_nms.clone();
            nms.classes = Some(ids);
            (nms, skip)
        }
        None => (crop_nms.clone(), false),
    }
}
