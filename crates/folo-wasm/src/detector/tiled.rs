//! SAHI tiled inference ([`Detector::detect_tiled`]) for `folo-wasm`.
//!
//! Mirrors [`folo_vision::Predictor::predict_tiled`] over browser RGBA inputs:
//! - enforces a browser-safe tile count cap ([`MAX_BROWSER_TILES`]) in `O(1)` before allocating the tile grid,
//!   so adversarial inputs like `tileSize: 1` on a large image reject cleanly instead of exhausting wasm32 memory;
//! - resolves presets and overrides with [`folo_vision::preset::MultiViewMode::Tile`] (skipping preset
//!   `refine_edges` with an advisory note, and rejecting explicit `refineEdges: true`);
//! - on the CPU, crops tiles directly from RGBA into a reusable scratch buffer (zero full-image RGB copy) and
//!   runs each tile through [`Detector::detect_cpu_raw`], matching `Predictor::predict_tiled` bit for bit;
//! - on WebGPU, strips RGBA→RGB once into a reusable scratch buffer, crops tile batches of `tile_batch` tiles,
//!   and predicts each batch via [`Detector::detect_gpu_batch`] (with compact async candidate readback and OOM
//!   chunk-splitting);
//! - when the image fits in a single tile, degrades straight to single-pass inference with zero slicing overhead.

use std::collections::BTreeMap;

use folo_api::InferencePreset;
use folo_data::Image;
use folo_vision::boxes::Xyxy;
use folo_vision::fusion::{BoxFusion, ScoreRule};
use folo_vision::model::HeadMode;
use folo_vision::nms::{Detection, NmsKind};
use folo_vision::preset::{CheckpointProfile, MultiViewMode, ResolvedInference};
use folo_vision::tile::{
    TileConfig, TileMergeMetric, TileRect, compute_tiles, crop_tile, merge_tiled_detections,
};
use serde::{Deserialize, Deserializer};

use crate::simd::crop_rgba_tile;

use super::options::{
    DEFAULT_CONF, DEFAULT_IOU, deserialize_opt_head, deserialize_opt_nms_kind, deserialize_opt_preset,
    deserialize_per_class_conf, resolve_call_inference,
};
use super::{
    DetectResult, Detector, Instant, PooledRgb, PooledRgbaWork, TimingAcc, err, ms, nms_from_resolved,
    validate_rgba,
};

/// Per-call options for SAHI tiled inference ([`Detector::detect_tiled`]).
#[derive(Clone, Debug, PartialEq)]
pub struct TileDetectOptions {
    /// Score threshold in `0..=1` (default `0.25`; fallback for classes absent from `per_class_conf`).
    pub conf: f32,
    /// Per-tile NMS IoU threshold in `0..=1` (default `0.7`).
    pub iou: f32,
    /// Maximum detections kept per tile and after cross-tile merging, at least `1` (default `300`).
    pub max_det: usize,
    /// Optional per-class confidence thresholds (`class_id -> conf`, each finite in `0..=1`).
    pub per_class_conf: Option<BTreeMap<u32, f32>>,
    /// Use inclusive (`score >= conf`) thresholding matching `folo val`'s calibrated F1 operating points
    /// (default `false`: strict `score > conf`).
    pub conf_inclusive: bool,
    /// Convenience square tile size in pixels (`tileWidth` / `tileHeight` override it when set; default `640`).
    pub tile_size: Option<u32>,
    /// Target tile width in pixels (defaults to `tileSize`, or `640`).
    pub tile_width: Option<u32>,
    /// Target tile height in pixels (defaults to `tileSize`, or `640`).
    pub tile_height: Option<u32>,
    /// Convenience symmetric overlap ratio in `[0, 1)` (`overlapX` / `overlapY` override it; default `0.2`).
    pub overlap: Option<f32>,
    /// Horizontal overlap ratio between adjacent tiles in `[0, 1)`.
    pub overlap_x: Option<f32>,
    /// Vertical overlap ratio between adjacent tiles in `[0, 1)`.
    pub overlap_y: Option<f32>,
    /// Also run a full-image pass alongside the tiles to preserve large boundary-spanning objects (default `true`).
    pub full_image: bool,
    /// Maximum cropped tiles predicted per WebGPU batch, at least `1` (default `8`).
    pub tile_batch: usize,
    /// Cross-tile merge overlap metric: `"ios"` (default) or `"iou"`.
    pub merge_metric: TileMergeMetric,
    /// Cross-tile merge overlap threshold in `0..=1` (default `0.5`; also accepts JS alias `mergeIou`).
    pub merge_threshold: f32,
    /// Cross-tile box fusion rule: `"vote"` (default), `"none"`, `"dfl"`, or `"sebf"`.
    pub merge_fusion: BoxFusion,
    /// Merge overlapping detections across different classes (default `false`).
    pub class_agnostic: bool,
    /// Inference preset (`fast`, `balanced`, or `accurate`).
    pub preset: Option<InferencePreset>,
    /// Rectangular stride-32 letterboxing (`Some(false)` forces square; default `true`).
    pub rect: Option<bool>,
    /// Optional evaluation head branch override (`o2m` or `o2o`).
    pub head: Option<HeadMode>,
    /// Optional per-tile post-NMS box fusion override.
    pub fusion: Option<BoxFusion>,
    /// Optional per-tile box fusion cluster IoU threshold in `0..=1`.
    pub fusion_iou: Option<f32>,
    /// Optional per-tile post-NMS score rescoring rule override.
    pub score: Option<ScoreRule>,
    /// Optional per-tile NMS suppression rule override.
    pub nms_kind: Option<NmsKind>,
    /// Optional FOLO v2 localization-quality fusion exponent in `[0, 1)`.
    pub iou_alpha: Option<f32>,
    /// Optional post-rank IoU logit calibration blend weight in `0..=1` (requires `iou_alpha == 0.0`).
    pub iou_rank_blend: Option<f32>,
    /// Optional RGB edge refinement flag (explicit `true` is rejected in tiled mode).
    pub refine_edges: Option<bool>,
    /// True when `conf` was supplied explicitly (even if equal to `0.25`).
    pub conf_explicit: bool,
    /// True when `iou` was supplied explicitly (even if equal to `0.70`).
    pub iou_explicit: bool,
    /// True when `max_det` was supplied explicitly (even if equal to `300`).
    pub max_det_explicit: bool,
}

impl Default for TileDetectOptions {
    fn default() -> Self {
        let def = TileConfig::default();
        TileDetectOptions {
            conf: DEFAULT_CONF,
            iou: DEFAULT_IOU,
            max_det: def.max_det,
            per_class_conf: None,
            conf_inclusive: false,
            tile_size: None,
            tile_width: None,
            tile_height: None,
            overlap: None,
            overlap_x: None,
            overlap_y: None,
            full_image: def.full_image,
            tile_batch: def.tile_batch,
            merge_metric: def.merge_metric,
            merge_threshold: def.merge_threshold,
            merge_fusion: def.merge_fusion,
            class_agnostic: def.class_agnostic,
            preset: None,
            rect: None,
            head: None,
            fusion: None,
            fusion_iou: None,
            score: None,
            nms_kind: None,
            iou_alpha: None,
            iou_rank_blend: None,
            refine_edges: None,
            conf_explicit: false,
            iou_explicit: false,
            max_det_explicit: false,
        }
    }
}

#[derive(Deserialize)]
#[serde(default, rename_all = "camelCase")]
struct TileDetectOptionsRaw {
    conf: Option<f32>,
    iou: Option<f32>,
    max_det: Option<usize>,
    #[serde(default, deserialize_with = "deserialize_per_class_conf")]
    per_class_conf: Option<BTreeMap<u32, f32>>,
    conf_inclusive: bool,
    tile_size: Option<u32>,
    tile_width: Option<u32>,
    tile_height: Option<u32>,
    overlap: Option<f32>,
    overlap_x: Option<f32>,
    overlap_y: Option<f32>,
    #[serde(alias = "fullImagePass")]
    full_image: bool,
    tile_batch: usize,
    merge_metric: TileMergeMetric,
    #[serde(alias = "mergeIou")]
    merge_threshold: f32,
    merge_fusion: BoxFusion,
    class_agnostic: bool,
    #[serde(default, deserialize_with = "deserialize_opt_preset")]
    preset: Option<InferencePreset>,
    rect: Option<bool>,
    #[serde(default, deserialize_with = "deserialize_opt_head")]
    head: Option<HeadMode>,
    fusion: Option<BoxFusion>,
    fusion_iou: Option<f32>,
    score: Option<ScoreRule>,
    #[serde(default, deserialize_with = "deserialize_opt_nms_kind")]
    nms_kind: Option<NmsKind>,
    iou_alpha: Option<f32>,
    iou_rank_blend: Option<f32>,
    refine_edges: Option<bool>,
}

impl Default for TileDetectOptionsRaw {
    fn default() -> Self {
        let def = TileConfig::default();
        Self {
            conf: None,
            iou: None,
            max_det: None,
            per_class_conf: None,
            conf_inclusive: false,
            tile_size: None,
            tile_width: None,
            tile_height: None,
            overlap: None,
            overlap_x: None,
            overlap_y: None,
            full_image: def.full_image,
            tile_batch: def.tile_batch,
            merge_metric: def.merge_metric,
            merge_threshold: def.merge_threshold,
            merge_fusion: def.merge_fusion,
            class_agnostic: def.class_agnostic,
            preset: None,
            rect: None,
            head: None,
            fusion: None,
            fusion_iou: None,
            score: None,
            nms_kind: None,
            iou_alpha: None,
            iou_rank_blend: None,
            refine_edges: None,
        }
    }
}

impl<'de> Deserialize<'de> for TileDetectOptions {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let raw = TileDetectOptionsRaw::deserialize(deserializer)?;
        Ok(TileDetectOptions {
            conf: raw.conf.unwrap_or(DEFAULT_CONF),
            iou: raw.iou.unwrap_or(DEFAULT_IOU),
            max_det: raw.max_det.unwrap_or(TileConfig::default().max_det),
            per_class_conf: raw.per_class_conf,
            conf_inclusive: raw.conf_inclusive,
            tile_size: raw.tile_size,
            tile_width: raw.tile_width,
            tile_height: raw.tile_height,
            overlap: raw.overlap,
            overlap_x: raw.overlap_x,
            overlap_y: raw.overlap_y,
            full_image: raw.full_image,
            tile_batch: raw.tile_batch,
            merge_metric: raw.merge_metric,
            merge_threshold: raw.merge_threshold,
            merge_fusion: raw.merge_fusion,
            class_agnostic: raw.class_agnostic,
            preset: raw.preset,
            rect: raw.rect,
            head: raw.head,
            fusion: raw.fusion,
            fusion_iou: raw.fusion_iou,
            score: raw.score,
            nms_kind: raw.nms_kind,
            iou_alpha: raw.iou_alpha,
            iou_rank_blend: raw.iou_rank_blend,
            refine_edges: raw.refine_edges,
            conf_explicit: raw.conf.is_some(),
            iou_explicit: raw.iou.is_some(),
            max_det_explicit: raw.max_det.is_some(),
        })
    }
}

impl TileDetectOptions {
    /// Select an inference preset (`fast`, `balanced`, or `accurate`).
    pub fn with_preset(mut self, preset: InferencePreset) -> Self {
        self.preset = Some(preset);
        self
    }

    /// Explicitly override the confidence threshold (even when matching the default `0.25`).
    pub fn with_conf(mut self, conf: f32) -> Self {
        self.conf = conf;
        self.conf_explicit = true;
        self
    }

    /// Explicitly override the per-tile NMS IoU threshold (even when matching the legacy default `0.70`).
    pub fn with_iou(mut self, iou: f32) -> Self {
        self.iou = iou;
        self.iou_explicit = true;
        self
    }

    /// Explicitly override the maximum detections per tile and after merging (even when matching `300`).
    pub fn with_max_det(mut self, max_det: usize) -> Self {
        self.max_det = max_det;
        self.max_det_explicit = true;
        self
    }

    /// Validate and resolve into a [`TileConfig`].
    pub fn to_tile_config(&self) -> Result<TileConfig, String> {
        if let Some(0) = self.tile_size {
            return Err("tile_size must be positive, got 0".into());
        }
        if let Some(o) = self.overlap
            && (!o.is_finite() || !(0.0..1.0).contains(&o))
        {
            return Err(format!("tile overlap must be finite and in [0, 1), got {o}"));
        }
        let def = TileConfig::default();
        let tile_cfg = TileConfig {
            tile_width: self.tile_width.unwrap_or_else(|| self.tile_size.unwrap_or(def.tile_width)),
            tile_height: self.tile_height.unwrap_or_else(|| self.tile_size.unwrap_or(def.tile_height)),
            overlap_x: self.overlap_x.unwrap_or_else(|| self.overlap.unwrap_or(def.overlap_x)),
            overlap_y: self.overlap_y.unwrap_or_else(|| self.overlap.unwrap_or(def.overlap_y)),
            full_image: self.full_image,
            tile_batch: self.tile_batch,
            merge_metric: self.merge_metric,
            merge_threshold: self.merge_threshold,
            merge_fusion: self.merge_fusion,
            class_agnostic: self.class_agnostic,
            max_det: self.max_det,
        };
        tile_cfg.validate().map_err(err)?;
        Ok(tile_cfg)
    }

    /// Resolve per-tile preset and overrides against `profile` using [`MultiViewMode::Tile`].
    pub(crate) fn resolve(
        &self,
        profile: &CheckpointProfile,
        loaded_imgsz: u32,
    ) -> Result<ResolvedInference, String> {
        resolve_call_inference(
            profile,
            loaded_imgsz,
            self.preset,
            self.conf,
            self.conf_explicit,
            self.iou,
            self.iou_explicit,
            self.max_det,
            self.max_det_explicit,
            self.rect,
            self.head,
            self.fusion,
            self.fusion_iou,
            self.score,
            self.nms_kind,
            self.iou_alpha,
            self.iou_rank_blend,
            self.refine_edges,
            MultiViewMode::Tile,
        )
    }
}

fn shift_detections(dets: Vec<Detection>, tile: TileRect, out: &mut Vec<Detection>) {
    let (ox, oy) = (tile.x as f32, tile.y as f32);
    out.extend(dets.into_iter().map(|d| Detection {
        bbox: Xyxy::new(d.bbox.x1 + ox, d.bbox.y1 + oy, d.bbox.x2 + ox, d.bbox.y2 + oy),
        ..d
    }));
}

/// Maximum number of tiles allowed in one browser [`Detector::detect_tiled`] call (64×64 grid). Checked in `O(1)`
/// before allocating the tile grid so adversarial `tileSize` / `overlap` combinations reject cleanly instead of
/// hitting wasm32's allocation limits.
pub const MAX_BROWSER_TILES: usize = 4096;

/// Compute the exact number of tiles along one 1D axis in `O(1)` (matching `folo_vision::tile::axis_starts`).
fn axis_tile_count(img_len: u32, tile_len: u32, overlap: f32) -> u64 {
    let tw = tile_len.min(img_len);
    if tw >= img_len {
        return 1;
    }
    let overlap_px = ((tw as f64) * (overlap as f64)).round() as u32;
    let stride = tw.saturating_sub(overlap_px.min(tw - 1)).max(1) as u64;
    let span = (img_len - tw) as u64;
    1 + span.div_ceil(stride)
}

/// Validate in `O(1)` that the tile grid will not exceed [`MAX_BROWSER_TILES`] before calling `compute_tiles`.
pub(crate) fn check_tile_grid_limit(img_w: u32, img_h: u32, cfg: &TileConfig) -> Result<usize, String> {
    let nx = axis_tile_count(img_w, cfg.tile_width, cfg.overlap_x);
    let ny = axis_tile_count(img_h, cfg.tile_height, cfg.overlap_y);
    let total = nx.checked_mul(ny);
    match total {
        Some(n) if n <= MAX_BROWSER_TILES as u64 => Ok(n as usize),
        Some(n) => Err(format!(
            "tile grid has {n} tiles ({nx}x{ny}) for a {img_w}x{img_h} image, exceeding the browser limit of {MAX_BROWSER_TILES}"
        )),
        None => Err(format!(
            "tile grid ({nx}x{ny}) overflows capacity for a {img_w}x{img_h} image (browser limit is {MAX_BROWSER_TILES})"
        )),
    }
}

/// Upper bound on total host RGB crop bytes materialized per WebGPU tile batch so a huge `tileBatch` cannot
/// exhaust the wasm32 linear address space before GPU OOM chunk splitting runs.
const MAX_BROWSER_TILE_BATCH_RGB_BYTES: u64 = 32 * 1024 * 1024;
/// Upper bound on letterboxed `[B, 3, imgsz, imgsz]` F32 input tensor bytes per WebGPU tile batch so many small
/// tiles on a large inference canvas cannot overflow 32-bit `usize` on `wasm32` before GPU OOM splitting runs.
const MAX_BROWSER_TILE_BATCH_TENSOR_BYTES: u64 = 64 * 1024 * 1024;
/// Upper bound on total pre-merge detections accumulated across tiles + full-image pass in the browser so low
/// `conf` + high `maxDet` + thousands of tiles cannot exhaust wasm32 linear memory before merge.
const MAX_BROWSER_TILED_DETECTIONS: usize = 200_000;

fn effective_gpu_tile_batch(tiles: &[TileRect], requested: usize, imgsz: u32) -> usize {
    let req = requested.max(1);
    let max_crop_bytes = tiles
        .iter()
        .map(|t| (t.width as u64).checked_mul(t.height as u64).and_then(|px| px.checked_mul(3)))
        .try_fold(0u64, |acc, b| b.map(|v| acc.max(v)));
    let by_crop = match max_crop_bytes {
        Some(0) => req as u64,
        Some(b) => (MAX_BROWSER_TILE_BATCH_RGB_BYTES / b).max(1),
        None => 1,
    };
    let canvas_f32_bytes = (imgsz as u64).checked_mul(imgsz as u64).and_then(|px| px.checked_mul(3 * 4));
    let by_tensor = match canvas_f32_bytes {
        Some(0) => req as u64,
        Some(b) => (MAX_BROWSER_TILE_BATCH_TENSOR_BYTES / b).max(1),
        None => 1,
    };
    let cap = (req as u64).min(by_crop).min(by_tensor).min(usize::MAX as u64);
    (cap as usize).max(1)
}

fn check_tiled_detection_budget(current: usize, added: usize) -> Result<(), String> {
    match current.checked_add(added) {
        Some(total) if total <= MAX_BROWSER_TILED_DETECTIONS => Ok(()),
        _ => Err(format!(
            "tiled detection exceeded browser limit of {MAX_BROWSER_TILED_DETECTIONS} pre-merge boxes (raise conf, lower maxDet, or reduce tile count)"
        )),
    }
}

impl Detector {
    /// Detect objects using Slicing Aided Hyper Inference (SAHI): slices an RGBA image into uniform overlapping
    /// tiles, runs the tiles (batched on WebGPU; direct RGBA-cropped on CPU), optionally runs a full-image pass,
    /// and merges all detections in original-image coordinates.
    pub async fn detect_tiled(
        &self,
        rgba: &[u8],
        width: u32,
        height: u32,
        opts: TileDetectOptions,
    ) -> Result<DetectResult, String> {
        let t0 = Instant::now();
        validate_rgba(rgba, width, height)?;
        let tile_cfg = opts.to_tile_config()?;
        let profile = self.checkpoint_profile();
        let resolved = opts.resolve(&profile, self.base_cfg.imgsz)?;
        let nms = nms_from_resolved(&resolved, opts.per_class_conf, opts.conf_inclusive)?;
        let cfg = resolved.predict_config();
        let effective = resolved.to_api();
        check_tile_grid_limit(width, height, &tile_cfg)?;
        let tiles = compute_tiles(width, height, &tile_cfg).map_err(err)?;

        // Single-tile fast path: degrade cleanly to single-pass inference with zero cropping overhead.
        if tiles.len() == 1 {
            return self.detect_single_with_cfg(rgba, width, height, &cfg, &nms, false, effective, t0).await;
        }

        let mut timing = TimingAcc::default();
        let mut all_dets: Vec<Detection> = Vec::new();

        if let Some(ctx) = &self.gpu {
            let t_rgb = Instant::now();
            let pooled = PooledRgb::new(self, rgba, width, height)?;
            let full_img = pooled.image();
            timing.pre += ms(t_rgb);

            let batch_cap = effective_gpu_tile_batch(&tiles, tile_cfg.tile_batch, cfg.imgsz);
            for chunk in tiles.chunks(batch_cap) {
                let t_crop = Instant::now();
                let crops: Vec<Image> = chunk
                    .iter()
                    .map(|&r| crop_tile(full_img, r))
                    .collect::<folo_vision::Result<_>>()
                    .map_err(err)?;
                timing.pre += ms(t_crop);

                let (batch_dets, t) = self.detect_gpu_batch(ctx, &crops, &cfg, &nms, false).await?;
                timing.add(t);

                let t_shift = Instant::now();
                for (dets, &tile) in batch_dets.into_iter().zip(chunk) {
                    check_tiled_detection_budget(all_dets.len(), dets.len())?;
                    shift_detections(dets, tile, &mut all_dets);
                }
                timing.post += ms(t_shift);
            }

            if tile_cfg.full_image {
                let (mut full_dets, t) =
                    self.detect_gpu_batch(ctx, std::slice::from_ref(full_img), &cfg, &nms, false).await?;
                timing.add(t);
                let full_boxes = full_dets.pop().expect("one image in, one out");
                check_tiled_detection_budget(all_dets.len(), full_boxes.len())?;
                all_dets.extend(full_boxes);
            }
        } else {
            // Direct CPU RGBA path: reuse a single tile RGBA scratch buffer across all tiles (no full RGB copy).
            let mut tile_rgba = PooledRgbaWork::take(self);
            for &tile in &tiles {
                let t_tile = Instant::now();
                crop_rgba_tile(rgba, width, height, tile, &mut tile_rgba.buf);
                let (dets, t) = self.detect_cpu_raw(
                    &tile_rgba.buf,
                    tile.width,
                    tile.height,
                    cfg.imgsz,
                    cfg.rect,
                    resolved.head,
                    cfg.iou_alpha,
                    false,
                    &nms,
                    t_tile,
                )?;
                timing.add(t);
                let t_shift = Instant::now();
                check_tiled_detection_budget(all_dets.len(), dets.len())?;
                shift_detections(dets, tile, &mut all_dets);
                timing.post += ms(t_shift);
            }
            drop(tile_rgba);

            if tile_cfg.full_image {
                let t_full = Instant::now();
                let (dets, t) = self.detect_cpu_raw(
                    rgba,
                    width,
                    height,
                    cfg.imgsz,
                    cfg.rect,
                    resolved.head,
                    cfg.iou_alpha,
                    false,
                    &nms,
                    t_full,
                )?;
                timing.add(t);
                check_tiled_detection_budget(all_dets.len(), dets.len())?;
                all_dets.extend(dets);
            }
        }

        let t_merge = Instant::now();
        let detections = merge_tiled_detections(all_dets, width, height, &tile_cfg).map_err(err)?;
        timing.post += ms(t_merge);

        Ok(self.build_result(width, height, detections, timing.finish(), effective))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tile_grid_count_matches_compute_tiles_and_rejects_huge_grids_in_o1() {
        for (w, h, tw, th, ox, oy) in [
            (64u32, 64u32, 128u32, 128u32, 0.2f32, 0.2f32),
            (800, 500, 300, 200, 0.2, 0.25),
            (513, 319, 128, 96, 0.0, 0.5),
            (50, 50, 10, 10, 0.9, 0.9),
        ] {
            let cfg = TileConfig {
                tile_width: tw,
                tile_height: th,
                overlap_x: ox,
                overlap_y: oy,
                ..Default::default()
            };
            let got = check_tile_grid_limit(w, h, &cfg).unwrap();
            let want = compute_tiles(w, h, &cfg).unwrap().len();
            assert_eq!(got, want, "{w}x{h} tile {tw}x{th} overlap {ox}/{oy}");
        }

        // Adversarial 12000x12000 with tile_size = 1 (144M tiles) is rejected in O(1) with zero allocation.
        let huge = TileConfig {
            tile_width: 1,
            tile_height: 1,
            overlap_x: 0.0,
            overlap_y: 0.0,
            ..Default::default()
        };
        let err = check_tile_grid_limit(12_000, 12_000, &huge).unwrap_err();
        assert!(err.contains(&MAX_BROWSER_TILES.to_string()), "{err}");
    }

    #[test]
    fn gpu_tile_batch_bounds_host_rgb_and_canvas_memory_and_detection_budget() {
        // 1600x1600 with tileSize=1024, overlap=0.99 produces 3481 tiles (< MAX_BROWSER_TILES);
        // requesting tileBatch=3481 would otherwise try to materialize >10 GiB of RGB crops at once.
        let cfg = TileConfig {
            tile_width: 1024,
            tile_height: 1024,
            overlap_x: 0.99,
            overlap_y: 0.99,
            tile_batch: 3481,
            ..Default::default()
        };
        let tiles = compute_tiles(1600, 1600, &cfg).unwrap();
        assert_eq!(tiles.len(), 3481);
        let cap = effective_gpu_tile_batch(&tiles, cfg.tile_batch, 640);
        assert!((1..=16).contains(&cap), "unexpectedly large tile batch cap: {cap}");
        assert!((cap as u64) * 1024 * 1024 * 3 <= MAX_BROWSER_TILE_BATCH_RGB_BYTES);

        // Small 8x8 tiles on a large 1024x1024 canvas: crops fit in 768 KiB, but 4096 * 3 * 1024 * 1024
        // elements would overflow 32-bit `usize` on wasm32; the tensor byte budget caps the batch safely.
        let small_tiles = vec![TileRect { x: 0, y: 0, width: 8, height: 8 }; 4096];
        let small_cap = effective_gpu_tile_batch(&small_tiles, 4096, 1024);
        let tensor_bytes = (small_cap as u64) * 3 * 1024 * 1024 * 4;
        assert!(small_cap >= 1 && tensor_bytes <= MAX_BROWSER_TILE_BATCH_TENSOR_BYTES);
        assert!(u32::try_from(tensor_bytes).is_ok());

        // Normal 640x640 tiles at imgsz=640 keep the default tileBatch=8 untouched.
        let std_tiles = vec![TileRect { x: 0, y: 0, width: 640, height: 640 }; 16];
        assert_eq!(effective_gpu_tile_batch(&std_tiles, 8, 640), 8);

        // Single huge tile (> budget) still makes progress with batch size 1.
        let giant = vec![TileRect { x: 0, y: 0, width: 4096, height: 4096 }; 2];
        assert_eq!(effective_gpu_tile_batch(&giant, 8, 640), 1);

        // Aggregate detection accumulator cap enforces checked addition.
        assert!(check_tiled_detection_budget(MAX_BROWSER_TILED_DETECTIONS, 0).is_ok());
        assert!(check_tiled_detection_budget(MAX_BROWSER_TILED_DETECTIONS, 1).is_err());
        assert!(check_tiled_detection_budget(usize::MAX, 1).is_err());
    }
}
