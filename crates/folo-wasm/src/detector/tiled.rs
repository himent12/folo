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

use folo_data::Image;
use folo_vision::fusion::BoxFusion;
use folo_vision::nms::Detection;
use folo_vision::preset::MultiViewMode;
use folo_vision::tile::{TileConfig, TileMergeMetric, TileRect, TiledBoxes, compute_tiles, crop_tile};

use crate::simd::crop_rgba_tile;

use super::options::define_detect_options;
use super::{DetectResult, Detector, Instant, PooledRgb, PooledRgbaWork, TimingAcc, err, ms, validate_rgba};

define_detect_options! {
    /// Per-call options for SAHI tiled inference ([`Detector::detect_tiled`]).
    pub struct TileDetectOptions(TileDetectOptionsRaw) {
        let defaults = TileConfig::default();
        /// Convenience square tile size in pixels (`tileWidth` / `tileHeight` override it when set; default `640`).
        pub tile_size: Option<u32> = None,
        /// Target tile width in pixels (defaults to `tileSize`, or `640`).
        pub tile_width: Option<u32> = None,
        /// Target tile height in pixels (defaults to `tileSize`, or `640`).
        pub tile_height: Option<u32> = None,
        /// Convenience symmetric overlap ratio in `[0, 1)` (`overlapX` / `overlapY` override it; default `0.2`).
        pub overlap: Option<f32> = None,
        /// Horizontal overlap ratio between adjacent tiles in `[0, 1)`.
        pub overlap_x: Option<f32> = None,
        /// Vertical overlap ratio between adjacent tiles in `[0, 1)`.
        pub overlap_y: Option<f32> = None,
        /// Also run a full-image pass alongside the tiles to preserve large boundary-spanning objects (default `true`).
        @raw(serde(alias = "fullImagePass"))
        pub full_image: bool = defaults.full_image,
        /// Maximum cropped tiles predicted per WebGPU batch, at least `1` (default `8`).
        pub tile_batch: usize = defaults.tile_batch,
        /// Cross-tile merge overlap metric: `"ios"` (default) or `"iou"`.
        pub merge_metric: TileMergeMetric = defaults.merge_metric,
        /// Cross-tile merge overlap threshold in `0..=1` (default `0.5`; also accepts JS alias `mergeIou`).
        @raw(serde(alias = "mergeIou"))
        pub merge_threshold: f32 = defaults.merge_threshold,
        /// Cross-tile box fusion rule: `"vote"` (default), `"none"`, `"dfl"`, or `"sebf"`.
        pub merge_fusion: BoxFusion = defaults.merge_fusion,
        /// Merge overlapping detections across different classes (default `false`; `agnosticNms` does this too).
        pub class_agnostic: bool = defaults.class_agnostic,
    }
}

impl TileDetectOptions {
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
            tile_width: self.tile_width.or(self.tile_size).unwrap_or(def.tile_width),
            tile_height: self.tile_height.or(self.tile_size).unwrap_or(def.tile_height),
            overlap_x: self.overlap_x.or(self.overlap).unwrap_or(def.overlap_x),
            overlap_y: self.overlap_y.or(self.overlap).unwrap_or(def.overlap_y),
            full_image: self.full_image,
            tile_batch: self.tile_batch,
            merge_metric: self.merge_metric,
            merge_threshold: self.merge_threshold,
            merge_fusion: self.merge_fusion,
            class_agnostic: self.class_agnostic || self.agnostic_nms,
            max_det: self.max_det,
        };
        tile_cfg.validate().map_err(err)?;
        Ok(tile_cfg)
    }
}

/// Add the boxes of one tile, given in its own pixels, to the boxes of the image.
fn add_tile(boxes: &mut TiledBoxes, tile: TileRect, dets: Vec<Detection>) {
    let (ox, oy) = (tile.x as f32, tile.y as f32);
    let shifted = dets.into_iter().map(|d| Detection { bbox: d.bbox.translate(ox, oy), ..d });
    boxes.add(Some(tile), shifted);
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
    let req = requested.max(1) as u64;
    let max_crop = tiles
        .iter()
        .map(|t| (t.width as u64).checked_mul(t.height as u64).and_then(|px| px.checked_mul(3)))
        .try_fold(0u64, |acc, b| b.map(|v| acc.max(v)));
    let canvas_f32 = (imgsz as u64).checked_mul(imgsz as u64).and_then(|px| px.checked_mul(3 * 4));
    let cap_for = |bytes: Option<u64>, budget: u64| match bytes {
        Some(0) => req,
        Some(b) => (budget / b).max(1),
        None => 1,
    };
    let cap = req
        .min(cap_for(max_crop, MAX_BROWSER_TILE_BATCH_RGB_BYTES))
        .min(cap_for(canvas_f32, MAX_BROWSER_TILE_BATCH_TENSOR_BYTES))
        .min(usize::MAX as u64);
    (cap as usize).max(1)
}

/// [`TileConfig::view_max_det`], but never more than `max_det` where `views` tiles and passes could then exceed
/// [`MAX_BROWSER_TILED_DETECTIONS`].
fn view_max_det(cfg: &TileConfig, views: usize) -> usize {
    cfg.view_max_det().min(MAX_BROWSER_TILED_DETECTIONS / views).max(cfg.max_det)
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
        let (resolved, mut nms) = opts.into_call().prepare(self, MultiViewMode::Tile)?;
        check_tile_grid_limit(width, height, &tile_cfg)?;
        let tiles = compute_tiles(width, height, &tile_cfg).map_err(err)?;

        // Single-tile fast path: degrade cleanly to single-pass inference with zero cropping overhead.
        if tiles.len() == 1 {
            return self.detect_single_resolved(rgba, width, height, &resolved, &nms, t0).await;
        }

        let effective = resolved.to_api();
        nms.max_det = view_max_det(&tile_cfg, tiles.len() + usize::from(tile_cfg.full_image));
        let mut timing = TimingAcc::default();
        let mut boxes = TiledBoxes::new(width, height);

        if let Some(ctx) = &self.gpu {
            let (cfg, t_rgb) = (resolved.predict_config(), Instant::now());
            let pooled = PooledRgb::new(&self.scratch, rgba, width, height, false);
            timing.pre += ms(t_rgb);

            for chunk in tiles.chunks(effective_gpu_tile_batch(&tiles, tile_cfg.tile_batch, cfg.imgsz)) {
                let t_crop = Instant::now();
                let crops: Vec<Image> = chunk
                    .iter()
                    .map(|&r| crop_tile(&pooled.as_slice()[0], r))
                    .collect::<folo_vision::Result<_>>()
                    .map_err(err)?;
                timing.pre += ms(t_crop);

                let (batch_dets, t) = self.detect_gpu_batch(ctx, &crops, &cfg, &nms).await?;
                timing.add(t);
                let t_shift = Instant::now();
                for (dets, &tile) in batch_dets.into_iter().zip(chunk) {
                    check_tiled_detection_budget(boxes.len(), dets.len())?;
                    add_tile(&mut boxes, tile, dets);
                }
                timing.post += ms(t_shift);
            }
            if tile_cfg.full_image {
                let (mut full_dets, t) = self.detect_gpu_batch(ctx, pooled.as_slice(), &cfg, &nms).await?;
                timing.add(t);
                let full_boxes = full_dets.pop().expect("one image in, one out");
                check_tiled_detection_budget(boxes.len(), full_boxes.len())?;
                boxes.add(None, full_boxes);
            }
        } else {
            // Direct CPU RGBA path: reuse a single tile RGBA scratch buffer across all tiles (no full RGB copy).
            let mut tile_rgba = PooledRgbaWork::take(self);
            for &tile in &tiles {
                let t_tile = Instant::now();
                crop_rgba_tile(rgba, width, height, tile, &mut tile_rgba.buf);
                let (dets, t) =
                    self.detect_cpu_raw(&tile_rgba.buf, tile.width, tile.height, &resolved, &nms, t_tile)?;
                timing.add(t);
                let t_shift = Instant::now();
                check_tiled_detection_budget(boxes.len(), dets.len())?;
                add_tile(&mut boxes, tile, dets);
                timing.post += ms(t_shift);
            }
            drop(tile_rgba);
            if tile_cfg.full_image {
                let (dets, t) = self.detect_cpu_raw(rgba, width, height, &resolved, &nms, Instant::now())?;
                timing.add(t);
                check_tiled_detection_budget(boxes.len(), dets.len())?;
                boxes.add(None, dets);
            }
        }

        let t_merge = Instant::now();
        let detections = boxes.merge(&tile_cfg).map_err(err)?;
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
        assert!(
            (1..=16).contains(&cap) && (cap as u64) * 1024 * 1024 * 3 <= MAX_BROWSER_TILE_BATCH_RGB_BYTES
        );

        let small_cap =
            effective_gpu_tile_batch(&vec![TileRect { x: 0, y: 0, width: 8, height: 8 }; 4096], 4096, 1024);
        let tensor_bytes = (small_cap as u64) * 3 * 1024 * 1024 * 4;
        assert!(
            small_cap >= 1
                && tensor_bytes <= MAX_BROWSER_TILE_BATCH_TENSOR_BYTES
                && u32::try_from(tensor_bytes).is_ok()
        );

        assert_eq!(
            effective_gpu_tile_batch(&vec![TileRect { x: 0, y: 0, width: 640, height: 640 }; 16], 8, 640),
            8
        );
        assert_eq!(
            effective_gpu_tile_batch(&[TileRect { x: 0, y: 0, width: 4096, height: 4096 }; 2], 8, 640),
            1
        );
        for (max_det, views, want) in [(1, 9, 300), (300, 4096, 300), (1, 4096, 48), (1000, 9, 1000)] {
            assert_eq!(view_max_det(&TileConfig { max_det, ..Default::default() }, views), want);
        }
        assert!(check_tiled_detection_budget(MAX_BROWSER_TILED_DETECTIONS, 0).is_ok());
        assert!(check_tiled_detection_budget(MAX_BROWSER_TILED_DETECTIONS, 1).is_err());
        assert!(check_tiled_detection_budget(usize::MAX, 1).is_err());
    }
}
