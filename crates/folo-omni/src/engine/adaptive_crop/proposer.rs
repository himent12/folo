//! Strictly causal, deterministic, zero-steady-state-allocation motion-guided adaptive crop
//! proposer ([`AdaptiveCropProposer`]).
//!
//! Operates directly on RGB24 pixel buffers with zero `unsafe`, zero `libm`, zero GPU
//! synchronization, and full `wasm32-unknown-unknown` compatibility. Produces at most
//! [`AdaptiveCropConfig::max_crops`] bounded high-resolution crop rectangles per frame using:
//! 1. Causal track-prior crops (from frames `<= t - 1`) with inner-core residual clearing;
//! 2. Inner-core submodular max-coverage over surround-contrast, EMA-background-subtracted motion
//!    salience;
//! 3. Round-robin sweep fallback for cold starts, static scenes, or remaining budget.

use folo_data::{Image, PAD_VALUE};
use folo_vision::fusion::BoxFusion;
use folo_vision::tile::{TileConfig, TileMergeMetric, TileRect, compute_tiles};
use serde::{Deserialize, Serialize};

use crate::error::{
    OmniError, Result, builder_setters, check_ge1, check_nonneg_f32, check_pos_f32, check_prob_f32,
    check_range_usize, check_unit_open_lo_f32, ensure_omni,
};

/// Upper bound on per-frame adaptive crops ([`AdaptiveCropConfig::max_crops`]).
pub const MAX_ADAPTIVE_CROPS: usize = 16;

/// Temporal luma differencing mode for [`AdaptiveCropProposer`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MotionDiffMode {
    /// Two-frame absolute BT.601 luma difference `|L_t - L_{t-1}|` (default).
    #[default]
    TwoFrame,
    /// Three-frame minimum difference `min(|L_t - L_{t-1}|, |L_t - L_{t-2}|)`, suppressing
    /// single-frame ghost trails and isolated transient spikes.
    ThreeFrameMin,
}

/// Origin tag explaining why an [`AdaptiveCropProposal`] was selected.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CropOrigin {
    /// Placed around a causal object track hint from frame `<= t - 1`.
    TrackPrior,
    /// Selected by inner-core submodular max-coverage over motion salience.
    MotionSalience,
    /// Selected round-robin from the frame sweep grid (cold start, static scene, or remaining budget).
    SweepFallback,
}

/// One proposed high-resolution crop window in original-frame pixel coordinates.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct AdaptiveCropProposal {
    /// Axis-aligned crop rectangle in original-image pixel coordinates `[0..width] x [0..height]`.
    pub rect: TileRect,
    /// Selection origin (`track_prior`, `motion_salience`, or `sweep_fallback`).
    pub origin: CropOrigin,
    /// Salience or priority score associated with this proposal (`0.0` for `sweep_fallback`).
    pub salience: f32,
}

/// Causal track or previous-frame detection hint from frame `<= t - 1` fed into
/// [`AdaptiveCropProposer`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct CropTrackHint {
    /// Object center `[cx, cy]` in original-frame pixel coordinates.
    pub center_px: [f32; 2],
    /// Primary-model class identifier.
    pub class_id: u32,
    /// Higher-priority hints are placed first (must be finite).
    pub priority: f32,
}

/// Configuration for motion-guided adaptive high-resolution cropping ([`AdaptiveCropProposer`],
/// [`super::merge_full_and_crop_detections`], and [`super::AdaptiveCropRunner`]).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct AdaptiveCropConfig {
    /// Strict upper bound on proposed crops per frame (`1..=16`, default `4`).
    pub max_crops: usize,
    /// Maximum crops reserved for causal track priors (`<= max_crops`, default `1`).
    pub max_track_crops: usize,
    /// Crop dimensions `[width, height]` in original-frame pixels (each side `>= 16`, default `[480, 480]`).
    pub crop_size: [u32; 2],
    /// Target downsampled working width for integer luma motion estimation (`>= 16`, default `480`).
    pub work_width: u32,
    /// Side length of one motion-grid cell in working-resolution pixels (`>= 1`, default `5`).
    pub cell_size_work: u32,
    /// Margin in cells inset around each crop's inner core to prevent border-ring stalling (default `1`).
    pub core_pad_cells: usize,
    /// Temporal luma differencing mode (default [`MotionDiffMode::TwoFrame`]).
    pub diff_mode: MotionDiffMode,
    /// Dead-zone floor subtracted from per-pixel luma differences before capping (default `12`).
    pub noise_floor: u8,
    /// Upper cap on per-pixel motion difference after subtracting `noise_floor` (`> 0`, default `64.0`).
    pub pixel_cap: f32,
    /// Causal EMA learning rate for stationary background flicker suppression in `(0, 1]` (default `0.08`).
    pub ema_alpha: f32,
    /// Penalty multiplier on `ema_bg` subtracted from raw cell energy (`>= 0`, default `4.0`).
    pub ema_penalty: f32,
    /// Chebyshev radius in cells of the surround ring used for compact-object boost (default `3`).
    pub surround_radius_cells: usize,
    /// Sublinear compression exponent on cleaned cell energy in `(0, 1]` (default `0.5`).
    pub sublinear_gamma: f32,
    /// Weight multiplying the capped center-to-surround compactness ratio (`>= 0`, default `1.5`).
    pub compact_weight: f32,
    /// Denominator floor `eps` in the center-to-surround compactness ratio (`> 0`, default `1.5`).
    pub compact_eps: f32,
    /// Upper cap on the center-to-surround compactness ratio (`>= 1`, default `3.0`).
    pub compact_ratio_cap: f32,
    /// Minimum inner-core residual salience sum required to accept a motion crop (`>= 0`, default `0.20`).
    pub min_window_salience: f32,
    /// Overlap ratio in `[0, 0.9)` used to construct the round-robin sweep fallback grid (default `0.15`).
    pub sweep_overlap: f32,
    /// Maximum allowed IoU in `[0, 1]` between a new track/sweep crop and existing proposals (default `0.25`).
    pub max_sweep_iou: f32,
    /// Maximum crops executed together per forward batch (`>= 1`, default `4`).
    pub batch_crops: usize,
    /// Letterbox padding grey level used when packing crops for the model (default `114`).
    pub pad_value: u8,
    /// Optional allow-list of primary-model class IDs kept from crop detections (`None` keeps all).
    pub crop_classes: Option<Vec<u32>>,
    /// Maximum box span fraction of the crop width/height permitted when a crop box touches an
    /// interior crop boundary in `(0, 1]` (default `0.15`).
    pub crop_edge_max_frac: f32,
    /// Area ratio threshold in `(0, 1]` below which an overlapping crop box (`IoS >= merge_threshold`)
    /// is suppressed to protect the intact full-frame box (default `0.75`).
    pub full_frame_protect_area_ratio: f32,
    /// Overlap metric used for cross-crop deduplication and same-scale merging (default [`TileMergeMetric::Ios`]).
    pub merge_metric: TileMergeMetric,
    /// Overlap threshold in `[0, 1]` for cross-crop deduplication, protection, and merging (default `0.50`).
    pub merge_threshold: f32,
    /// Box refinement strategy for agreeing detections (default [`BoxFusion::Vote`]).
    pub merge_fusion: BoxFusion,
    /// Maximum merged detections returned per frame (`>= 1`, default `300`).
    pub max_det: usize,
}

impl Default for AdaptiveCropConfig {
    fn default() -> Self {
        Self {
            max_crops: 4,
            max_track_crops: 1,
            crop_size: [480, 480],
            work_width: 480,
            cell_size_work: 5,
            core_pad_cells: 1,
            diff_mode: MotionDiffMode::TwoFrame,
            noise_floor: 12,
            pixel_cap: 64.0,
            ema_alpha: 0.08,
            ema_penalty: 4.0,
            surround_radius_cells: 3,
            sublinear_gamma: 0.5,
            compact_weight: 1.5,
            compact_eps: 1.5,
            compact_ratio_cap: 3.0,
            min_window_salience: 0.20,
            sweep_overlap: 0.15,
            max_sweep_iou: 0.25,
            batch_crops: 4,
            pad_value: PAD_VALUE,
            crop_classes: None,
            crop_edge_max_frac: 0.15,
            full_frame_protect_area_ratio: 0.75,
            merge_metric: TileMergeMetric::Ios,
            merge_threshold: 0.50,
            merge_fusion: BoxFusion::Vote,
            max_det: 300,
        }
    }
}

impl AdaptiveCropConfig {
    builder_setters! {
        /// Set the strict upper bound on crops proposed per frame (`1..=16`).
        with_max_crops(max_crops: usize);
        /// Set the maximum crops allocated to causal track priors (`<= max_crops`).
        with_max_track_crops(max_track_crops: usize);
        /// Set the crop dimensions `[width, height]` in original-frame pixels (each side `>= 16`).
        with_crop_size(crop_size: [u32; 2]);
        /// Set the target downsampled working width (`>= 16`).
        with_work_width(work_width: u32);
        /// Set the motion-grid cell size in working-resolution pixels (`>= 1`).
        with_cell_size_work(cell_size_work: u32);
        /// Set the inner-core padding margin in grid cells.
        with_core_pad_cells(core_pad_cells: usize);
        /// Set the temporal luma differencing mode.
        with_diff_mode(diff_mode: MotionDiffMode);
        /// Set the per-pixel luma diff noise floor.
        with_noise_floor(noise_floor: u8);
        /// Set the per-pixel luma diff cap (`> 0`).
        with_pixel_cap(pixel_cap: f32);
        /// Set the causal background EMA learning rate in `(0, 1]`.
        with_ema_alpha(ema_alpha: f32);
        /// Set the background EMA penalty multiplier (`>= 0`).
        with_ema_penalty(ema_penalty: f32);
        /// Set the surround-ring Chebyshev radius in cells.
        with_surround_radius_cells(surround_radius_cells: usize);
        /// Set the sublinear salience compression exponent in `(0, 1]`.
        with_sublinear_gamma(sublinear_gamma: f32);
        /// Set the compact-object surround-ratio weight (`>= 0`).
        with_compact_weight(compact_weight: f32);
        /// Set the compact-object surround-ratio denominator floor (`> 0`).
        with_compact_eps(compact_eps: f32);
        /// Set the compact-object surround-ratio cap (`>= 1`).
        with_compact_ratio_cap(compact_ratio_cap: f32);
        /// Set the minimum inner-core residual salience sum required to emit a motion crop (`>= 0`).
        with_min_window_salience(min_window_salience: f32);
        /// Set the sweep fallback grid overlap ratio in `[0, 0.9)`.
        with_sweep_overlap(sweep_overlap: f32);
        /// Set the maximum IoU allowed between a new track/sweep crop and existing proposals in `[0, 1]`.
        with_max_sweep_iou(max_sweep_iou: f32);
        /// Set the maximum crops executed together per forward batch (`>= 1`).
        with_batch_crops(batch_crops: usize);
        /// Set the letterbox padding grey value.
        with_pad_value(pad_value: u8);
        /// Set the optional primary-model class allow-list kept from crop detections.
        with_crop_classes(crop_classes: Option<Vec<u32>>);
        /// Set the maximum crop-span fraction allowed for interior-crop-edge detections in `(0, 1]`.
        with_crop_edge_max_frac(crop_edge_max_frac: f32);
        /// Set the full-frame large-object protection area ratio in `(0, 1]`.
        with_full_frame_protect_area_ratio(full_frame_protect_area_ratio: f32);
        /// Set the overlap metric used when merging crop and full-frame detections.
        with_merge_metric(merge_metric: TileMergeMetric);
        /// Set the overlap threshold in `[0, 1]` used for deduplication, protection, and merging.
        with_merge_threshold(merge_threshold: f32);
        /// Set the box refinement strategy across agreeing detections.
        with_merge_fusion(merge_fusion: BoxFusion);
        /// Set the maximum merged detections kept per frame (`>= 1`).
        with_max_det(max_det: usize);
    }

    /// Validate all proposer, batching, filtering, and merging invariants.
    pub fn validate(&self) -> Result<()> {
        const CTX: &str = "AdaptiveCropConfig";
        check_range_usize(CTX, "max_crops", self.max_crops, 1, MAX_ADAPTIVE_CROPS)?;
        ensure_omni!(
            self.max_track_crops <= self.max_crops,
            "{CTX}: max_track_crops ({}) must be <= max_crops ({})",
            self.max_track_crops,
            self.max_crops
        );
        ensure_omni!(
            self.crop_size[0] >= 16 && self.crop_size[1] >= 16,
            "{CTX}: crop_size sides must be >= 16, got {:?}",
            self.crop_size
        );
        ensure_omni!(self.work_width >= 16, "{CTX}: work_width must be >= 16, got {}", self.work_width);
        ensure_omni!(
            self.cell_size_work >= 1,
            "{CTX}: cell_size_work must be >= 1, got {}",
            self.cell_size_work
        );
        check_pos_f32(CTX, "pixel_cap", self.pixel_cap)?;
        check_unit_open_lo_f32(CTX, "ema_alpha", self.ema_alpha)?;
        check_nonneg_f32(CTX, "ema_penalty", self.ema_penalty)?;
        check_unit_open_lo_f32(CTX, "sublinear_gamma", self.sublinear_gamma)?;
        check_nonneg_f32(CTX, "compact_weight", self.compact_weight)?;
        check_pos_f32(CTX, "compact_eps", self.compact_eps)?;
        ensure_omni!(
            self.compact_ratio_cap.is_finite() && self.compact_ratio_cap >= 1.0,
            "{CTX}: compact_ratio_cap must be finite and >= 1.0, got {}",
            self.compact_ratio_cap
        );
        check_nonneg_f32(CTX, "min_window_salience", self.min_window_salience)?;
        ensure_omni!(
            self.sweep_overlap.is_finite() && (0.0..0.9).contains(&self.sweep_overlap),
            "{CTX}: sweep_overlap must be finite and in [0.0, 0.9), got {}",
            self.sweep_overlap
        );
        check_prob_f32(CTX, "max_sweep_iou", self.max_sweep_iou)?;
        check_ge1(CTX, "batch_crops", self.batch_crops)?;
        check_unit_open_lo_f32(CTX, "crop_edge_max_frac", self.crop_edge_max_frac)?;
        check_unit_open_lo_f32(CTX, "full_frame_protect_area_ratio", self.full_frame_protect_area_ratio)?;
        check_prob_f32(CTX, "merge_threshold", self.merge_threshold)?;
        check_ge1(CTX, "max_det", self.max_det)?;
        Ok(())
    }
}

/// Strictly causal, deterministic, zero-steady-state-allocation motion-guided crop proposer.
#[derive(Clone, Debug)]
pub struct AdaptiveCropProposer {
    cfg: AdaptiveCropConfig,
    dims: Option<(u32, u32)>,
    stride: u32,
    w_work: usize,
    h_work: usize,
    gw: usize,
    gh: usize,
    curr_luma: Vec<u8>,
    prev_luma: Vec<u8>,
    prev2_luma: Vec<u8>,
    ema_bg: Vec<f32>,
    ema_clean: Vec<f32>,
    salience: Vec<f32>,
    residual: Vec<f64>,
    prefix: Vec<f64>,
    sorted_tracks: Vec<CropTrackHint>,
    sweep_grid: Vec<TileRect>,
    sweep_cursor: usize,
    frames_seen: u64,
    proposals: Vec<AdaptiveCropProposal>,
}

impl AdaptiveCropProposer {
    /// Construct a new proposer from a validated [`AdaptiveCropConfig`].
    pub fn new(cfg: AdaptiveCropConfig) -> Result<Self> {
        cfg.validate()?;
        let cap = cfg.max_crops;
        Ok(Self {
            cfg,
            dims: None,
            stride: 1,
            w_work: 0,
            h_work: 0,
            gw: 0,
            gh: 0,
            curr_luma: Vec::new(),
            prev_luma: Vec::new(),
            prev2_luma: Vec::new(),
            ema_bg: Vec::new(),
            ema_clean: Vec::new(),
            salience: Vec::new(),
            residual: Vec::new(),
            prefix: Vec::new(),
            sorted_tracks: Vec::new(),
            sweep_grid: Vec::new(),
            sweep_cursor: 0,
            frames_seen: 0,
            proposals: Vec::with_capacity(cap),
        })
    }

    /// Borrow the active [`AdaptiveCropConfig`].
    #[inline]
    pub fn config(&self) -> &AdaptiveCropConfig {
        &self.cfg
    }

    /// Reset temporal state (`ema_bg`, `frames_seen`, `sweep_cursor`) while preserving scratch
    /// buffer capacities for zero steady-state reallocations.
    pub fn reset(&mut self) {
        self.ema_bg.fill(0.0);
        self.frames_seen = 0;
        self.sweep_cursor = 0;
        self.proposals.clear();
    }

    /// Propose up to [`AdaptiveCropConfig::max_crops`] bounded high-resolution crop windows from
    /// an RGB [`Image`] and causal track hints (`<= t - 1`).
    pub fn propose_image(
        &mut self,
        frame: &Image,
        tracks: &[CropTrackHint],
    ) -> Result<&[AdaptiveCropProposal]> {
        self.propose_rgb24(&frame.data, frame.width, frame.height, tracks)
    }

    /// Propose up to [`AdaptiveCropConfig::max_crops`] bounded high-resolution crop windows from
    /// an interleaved RGB24 pixel buffer (`width * height * 3` bytes) and causal track hints
    /// (`<= t - 1`).
    pub fn propose_rgb24(
        &mut self,
        rgb: &[u8],
        width: u32,
        height: u32,
        tracks: &[CropTrackHint],
    ) -> Result<&[AdaptiveCropProposal]> {
        validate_rgb24_and_tracks(rgb, width, height, tracks)?;

        if self.dims != Some((width, height)) {
            self.init_for_dims(width, height)?;
        }

        self.proposals.clear();
        let cw = self.cfg.crop_size[0].min(width);
        let ch = self.cfg.crop_size[1].min(height);
        if cw == width && ch == height {
            self.proposals.push(AdaptiveCropProposal {
                rect: TileRect { x: 0, y: 0, width, height },
                origin: CropOrigin::SweepFallback,
                salience: 0.0,
            });
            self.frames_seen = self.frames_seen.saturating_add(1);
            return Ok(&self.proposals);
        }

        // Step 3: strided integer BT.601 luma downsample.
        self.downsample_luma_rgb24(rgb, width);

        // Steps 4-6: causal motion energy, EMA background subtraction, surround-contrast salience.
        let min_frames_for_diff: u64 = match self.cfg.diff_mode {
            MotionDiffMode::TwoFrame => 1,
            MotionDiffMode::ThreeFrameMin => 2,
        };
        let has_motion = self.frames_seen >= min_frames_for_diff;
        if has_motion {
            self.compute_motion_salience();
            for (r, &s) in self.residual.iter_mut().zip(&self.salience) {
                *r = f64::from(s);
            }
        } else {
            self.residual.fill(0.0);
        }

        let cell_px = (self.stride as usize).saturating_mul(self.cfg.cell_size_work as usize).max(1);

        // Step 7: causal track-prior crops with inner-core residual clearing.
        self.select_track_crops(tracks, width, height, cw, ch, cell_px);

        // Step 8: inner-core submodular max-coverage motion crops.
        if has_motion {
            self.select_motion_crops(width, height, cw, ch, cell_px);
        }

        // Step 9: round-robin sweep fallback for remaining budget.
        self.select_sweep_crops();

        // Step 10: O(1) pointer rotation of temporal luma buffers.
        std::mem::swap(&mut self.prev2_luma, &mut self.prev_luma);
        std::mem::swap(&mut self.prev_luma, &mut self.curr_luma);
        self.frames_seen = self.frames_seen.saturating_add(1);
        Ok(&self.proposals)
    }

    fn init_for_dims(&mut self, width: u32, height: u32) -> Result<()> {
        let stride = (width / self.cfg.work_width).max(1);
        let w_work = (width.div_ceil(stride).max(1)) as usize;
        let h_work = (height.div_ceil(stride).max(1)) as usize;
        let cell_sz = self.cfg.cell_size_work as usize;
        let gw = w_work.div_ceil(cell_sz).max(1);
        let gh = h_work.div_ceil(cell_sz).max(1);

        let luma_len = w_work.checked_mul(h_work).ok_or_else(|| {
            OmniError::Invalid(format!(
                "AdaptiveCropProposer: working luma {w_work}x{h_work} overflows usize"
            ))
        })?;
        let grid_len = gw.checked_mul(gh).ok_or_else(|| {
            OmniError::Invalid(format!("AdaptiveCropProposer: motion grid {gw}x{gh} overflows usize"))
        })?;
        let prefix_len = (gw + 1).checked_mul(gh + 1).ok_or_else(|| {
            OmniError::Invalid(format!(
                "AdaptiveCropProposer: prefix table {}x{} overflows usize",
                gw + 1,
                gh + 1
            ))
        })?;

        let cw = self.cfg.crop_size[0].min(width);
        let ch = self.cfg.crop_size[1].min(height);
        let sweep_cfg = TileConfig {
            tile_width: cw,
            tile_height: ch,
            overlap_x: self.cfg.sweep_overlap,
            overlap_y: self.cfg.sweep_overlap,
            ..TileConfig::default()
        };
        let sweep_grid = compute_tiles(width, height, &sweep_cfg)?;

        self.dims = Some((width, height));
        self.stride = stride;
        self.w_work = w_work;
        self.h_work = h_work;
        self.gw = gw;
        self.gh = gh;

        self.curr_luma.resize(luma_len, 0);
        self.prev_luma.resize(luma_len, 0);
        self.prev2_luma.resize(luma_len, 0);
        self.ema_bg.resize(grid_len, 0.0);
        self.ema_bg.fill(0.0);
        self.ema_clean.resize(grid_len, 0.0);
        self.salience.resize(grid_len, 0.0);
        self.residual.resize(grid_len, 0.0);
        self.prefix.resize(prefix_len, 0.0);
        self.sweep_grid = sweep_grid;
        self.sweep_cursor = 0;
        self.frames_seen = 0;
        self.proposals.clear();
        if self.proposals.capacity() < self.cfg.max_crops {
            self.proposals.reserve(self.cfg.max_crops - self.proposals.len());
        }
        Ok(())
    }

    fn downsample_luma_rgb24(&mut self, rgb: &[u8], width: u32) {
        let stride_u = self.stride as usize;
        let row_stride_bytes = (width as usize) * 3;
        let step_bytes = stride_u * 3;
        let w_work = self.w_work;
        for wy in 0..self.h_work {
            let src_row = &rgb[wy * stride_u * row_stride_bytes..];
            let dst_row = &mut self.curr_luma[wy * w_work..(wy + 1) * w_work];
            let mut p = 0usize;
            for dst in dst_row.iter_mut() {
                let r = u32::from(src_row[p]);
                let g = u32::from(src_row[p + 1]);
                let b = u32::from(src_row[p + 2]);
                *dst = ((77 * r + 150 * g + 29 * b) >> 8) as u8;
                p += step_bytes;
            }
        }
    }

    fn compute_motion_salience(&mut self) {
        let (w_work, h_work) = (self.w_work, self.h_work);
        let (gw, gh) = (self.gw, self.gh);
        let cell_sz = self.cfg.cell_size_work as usize;
        let noise_floor = self.cfg.noise_floor;
        let pixel_cap = self.cfg.pixel_cap;
        let ema_alpha = self.cfg.ema_alpha;
        let ema_keep = 1.0 - ema_alpha;
        let ema_penalty = self.cfg.ema_penalty;
        let three_frame = self.cfg.diff_mode == MotionDiffMode::ThreeFrameMin;

        // Step 4: per-cell motion energy + causal EMA background subtraction.
        for cy in 0..gh {
            let y0 = cy * cell_sz;
            let y1 = (y0 + cell_sz).min(h_work);
            for cx in 0..gw {
                let x0 = cx * cell_sz;
                let x1 = (x0 + cell_sz).min(w_work);
                let count = (y1 - y0) * (x1 - x0);
                let mut sum = 0.0f32;
                for y in y0..y1 {
                    let row_off = y * w_work;
                    for x in x0..x1 {
                        let idx = row_off + x;
                        let c = self.curr_luma[idx];
                        let d1 = c.abs_diff(self.prev_luma[idx]);
                        let diff = if three_frame { d1.min(c.abs_diff(self.prev2_luma[idx])) } else { d1 };
                        let floored = diff.saturating_sub(noise_floor);
                        if floored > 0 {
                            sum += f32::from(floored).min(pixel_cap);
                        }
                    }
                }
                let energy = sum / (count as f32);
                let cell_idx = cy * gw + cx;
                let bg = self.ema_bg[cell_idx];
                let clean = (energy - ema_penalty * bg).max(0.0);
                self.ema_clean[cell_idx] = clean;
                self.ema_bg[cell_idx] = ema_keep * bg + ema_alpha * energy;
            }
        }

        // Step 5: 2D prefix sum of ema_clean -> surround-contrast compact-object salience.
        let r = self.cfg.surround_radius_cells;
        let gamma = self.cfg.sublinear_gamma;
        let compact_w = self.cfg.compact_weight;
        let compact_eps = self.cfg.compact_eps;
        let ratio_cap = self.cfg.compact_ratio_cap;
        if r > 0 {
            build_prefix_sum_f32(&self.ema_clean, gw, gh, &mut self.prefix);
        }
        let p_stride = gw + 1;
        for cy in 0..gh {
            let ry0 = cy.saturating_sub(r);
            let ry1 = cy.saturating_add(r).saturating_add(1).min(gh);
            for cx in 0..gw {
                let idx = cy * gw + cx;
                let c_val = self.ema_clean[idx];
                if c_val <= 0.0 {
                    self.salience[idx] = 0.0;
                    continue;
                }
                let base = c_val.powf(gamma);
                if r == 0 || compact_w == 0.0 {
                    self.salience[idx] = base;
                    continue;
                }
                let rx0 = cx.saturating_sub(r);
                let rx1 = cx.saturating_add(r).saturating_add(1).min(gw);
                let ring_count = (ry1 - ry0) * (rx1 - rx0) - 1;
                let e_ring = if ring_count == 0 {
                    0.0
                } else {
                    let total = rect_sum(&self.prefix, p_stride, rx0, ry0, rx1, ry1);
                    ((total - f64::from(c_val)).max(0.0) / (ring_count as f64)) as f32
                };
                let ratio = (c_val / (e_ring + compact_eps)).min(ratio_cap);
                self.salience[idx] = base * (1.0 + compact_w * ratio);
            }
        }
    }

    fn select_track_crops(
        &mut self,
        tracks: &[CropTrackHint],
        width: u32,
        height: u32,
        cw: u32,
        ch: u32,
        cell_px: usize,
    ) {
        let track_budget = self.cfg.max_track_crops.min(self.cfg.max_crops);
        if track_budget == 0 || tracks.is_empty() {
            return;
        }
        self.sorted_tracks.clear();
        self.sorted_tracks.extend_from_slice(tracks);
        self.sorted_tracks.sort_unstable_by(|a, b| {
            b.priority
                .total_cmp(&a.priority)
                .then_with(|| a.class_id.cmp(&b.class_id))
                .then_with(|| a.center_px[0].total_cmp(&b.center_px[0]))
                .then_with(|| a.center_px[1].total_cmp(&b.center_px[1]))
        });

        let max_x = (width - cw) as f64;
        let max_y = (height - ch) as f64;
        let half_w = 0.5 * (cw as f64);
        let half_h = 0.5 * (ch as f64);
        let max_iou = self.cfg.max_sweep_iou;
        let pad = self.cfg.core_pad_cells;

        for idx in 0..self.sorted_tracks.len() {
            if self.proposals.len() >= track_budget {
                break;
            }
            let tr = self.sorted_tracks[idx];
            let rx = (f64::from(tr.center_px[0]) - half_w).round().clamp(0.0, max_x) as u32;
            let ry = (f64::from(tr.center_px[1]) - half_h).round().clamp(0.0, max_y) as u32;
            let rect = TileRect { x: rx, y: ry, width: cw, height: ch };
            if self.proposals.iter().any(|p| tile_rect_iou(p.rect, rect) > max_iou) {
                continue;
            }
            self.proposals.push(AdaptiveCropProposal {
                rect,
                origin: CropOrigin::TrackPrior,
                salience: tr.priority,
            });
            zero_crop_core_residual(&mut self.residual, self.gw, self.gh, rect, width, height, cell_px, pad);
        }
    }

    fn select_motion_crops(&mut self, width: u32, height: u32, cw: u32, ch: u32, cell_px: usize) {
        if self.proposals.len() >= self.cfg.max_crops {
            return;
        }
        let (gw, gh) = (self.gw, self.gh);
        let crop_cells_x = ((cw as usize) / cell_px).clamp(1, gw);
        let crop_cells_y = ((ch as usize) / cell_px).clamp(1, gh);
        let pad = self.cfg.core_pad_cells;
        let pad2 = pad.saturating_mul(2);
        let core_w = crop_cells_x.saturating_sub(pad2).clamp(1, gw);
        let core_h = crop_cells_y.saturating_sub(pad2).clamp(1, gh);
        let min_sal = f64::from(self.cfg.min_window_salience);
        let p_stride = gw + 1;
        let max_x = (width - cw) as f64;
        let max_y = (height - ch) as f64;
        let half_w = 0.5 * (cw as f64);
        let half_h = 0.5 * (ch as f64);

        while self.proposals.len() < self.cfg.max_crops {
            build_prefix_sum_f64(&self.residual, gw, gh, &mut self.prefix);
            let mut best_sum = -1.0f64;
            let mut best_y0 = 0usize;
            let mut best_x0 = 0usize;
            for y0 in 0..=(gh - core_h) {
                let y1 = y0 + core_h;
                for x0 in 0..=(gw - core_w) {
                    let s = rect_sum(&self.prefix, p_stride, x0, y0, x0 + core_w, y1);
                    if s > best_sum {
                        best_sum = s;
                        best_y0 = y0;
                        best_x0 = x0;
                    }
                }
            }
            if best_sum <= 0.0 || best_sum < min_sal {
                break;
            }
            for y in best_y0..best_y0 + core_h {
                let row = y * gw;
                self.residual[row + best_x0..row + best_x0 + core_w].fill(0.0);
            }
            let (mut core_cx, mut core_cy) = (
                (best_x0 as f64 + 0.5 * core_w as f64) * (cell_px as f64),
                (best_y0 as f64 + 0.5 * core_h as f64) * (cell_px as f64),
            );
            // When `crop_size` is finer than one motion grid cell (`cell_px`), refine the center
            // to the energy-weighted work-pixel centroid inside the selected cell window so small
            // crops land squarely on the changed pixels rather than the coarse cell midpoint.
            if (cw as usize) < cell_px || (ch as usize) < cell_px {
                let cell_sz = self.cfg.cell_size_work as usize;
                let wx0 = best_x0 * cell_sz;
                let wx1 = ((best_x0 + core_w) * cell_sz).min(self.w_work);
                let wy0 = best_y0 * cell_sz;
                let wy1 = ((best_y0 + core_h) * cell_sz).min(self.h_work);
                let noise_floor = self.cfg.noise_floor;
                let pixel_cap = f64::from(self.cfg.pixel_cap);
                let three_frame = self.cfg.diff_mode == MotionDiffMode::ThreeFrameMin;
                let mut w_sum = 0.0f64;
                let mut x_acc = 0.0f64;
                let mut y_acc = 0.0f64;
                for wy in wy0..wy1 {
                    let row_off = wy * self.w_work;
                    for wx in wx0..wx1 {
                        let idx = row_off + wx;
                        let c = self.curr_luma[idx];
                        let d1 = c.abs_diff(self.prev_luma[idx]);
                        let diff = if three_frame { d1.min(c.abs_diff(self.prev2_luma[idx])) } else { d1 };
                        let floored = diff.saturating_sub(noise_floor);
                        if floored > 0 {
                            let w = f64::from(floored).min(pixel_cap);
                            w_sum += w;
                            x_acc += w * (wx as f64 + 0.5);
                            y_acc += w * (wy as f64 + 0.5);
                        }
                    }
                }
                if w_sum > 0.0 {
                    let stride_f = f64::from(self.stride);
                    if (cw as usize) < cell_px {
                        core_cx = (x_acc / w_sum) * stride_f;
                    }
                    if (ch as usize) < cell_px {
                        core_cy = (y_acc / w_sum) * stride_f;
                    }
                }
            }
            let rx = (core_cx - half_w).round().clamp(0.0, max_x) as u32;
            let ry = (core_cy - half_h).round().clamp(0.0, max_y) as u32;
            let rect = TileRect { x: rx, y: ry, width: cw, height: ch };
            // Also clear the actual clamped crop's inner core and reject exact border duplicates.
            zero_crop_core_residual(&mut self.residual, gw, gh, rect, width, height, cell_px, pad);
            if self.proposals.iter().any(|p| p.rect == rect) {
                continue;
            }
            self.proposals.push(AdaptiveCropProposal {
                rect,
                origin: CropOrigin::MotionSalience,
                salience: best_sum as f32,
            });
        }
    }

    fn select_sweep_crops(&mut self) {
        let grid_len = self.sweep_grid.len();
        if grid_len == 0 || self.proposals.len() >= self.cfg.max_crops {
            return;
        }
        let max_iou = self.cfg.max_sweep_iou;
        let mut checked = 0usize;
        while self.proposals.len() < self.cfg.max_crops && checked < grid_len {
            let cand = self.sweep_grid[self.sweep_cursor];
            self.sweep_cursor = (self.sweep_cursor + 1) % grid_len;
            checked += 1;
            if self.proposals.iter().all(|p| tile_rect_iou(p.rect, cand) <= max_iou) {
                self.proposals.push(AdaptiveCropProposal {
                    rect: cand,
                    origin: CropOrigin::SweepFallback,
                    salience: 0.0,
                });
            }
        }
    }
}

fn validate_rgb24_and_tracks(rgb: &[u8], width: u32, height: u32, tracks: &[CropTrackHint]) -> Result<()> {
    ensure_omni!(
        width > 0 && height > 0,
        "AdaptiveCropProposer: image dimensions must be positive, got {width}x{height}"
    );
    let expected =
        (width as usize).checked_mul(height as usize).and_then(|p| p.checked_mul(3)).ok_or_else(|| {
            OmniError::Invalid(format!(
                "AdaptiveCropProposer: image dimensions {width}x{height} overflow RGB24 byte length"
            ))
        })?;
    ensure_omni!(
        rgb.len() == expected,
        "AdaptiveCropProposer: RGB24 buffer has {} bytes, expected {width}x{height}x3 ({expected})",
        rgb.len()
    );
    for (i, tr) in tracks.iter().enumerate() {
        ensure_omni!(
            tr.center_px[0].is_finite() && tr.center_px[1].is_finite() && tr.priority.is_finite(),
            "AdaptiveCropProposer: track hint [{i}] contains non-finite coordinates or priority: {tr:?}"
        );
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn zero_crop_core_residual(
    residual: &mut [f64],
    gw: usize,
    gh: usize,
    rect: TileRect,
    width: u32,
    height: u32,
    cell_px: usize,
    pad: usize,
) {
    let cx0 = (rect.x as usize) / cell_px;
    let cx1 = (rect.x as usize + rect.width as usize).div_ceil(cell_px).min(gw);
    let cy0 = (rect.y as usize) / cell_px;
    let cy1 = (rect.y as usize + rect.height as usize).div_ceil(cell_px).min(gh);

    let (kx0, kx1) = inset_cell_span(cx0, cx1, gw, pad, rect.x == 0, rect.x + rect.width >= width);
    let (ky0, ky1) = inset_cell_span(cy0, cy1, gh, pad, rect.y == 0, rect.y + rect.height >= height);
    for y in ky0..ky1 {
        let row = y * gw;
        residual[row + kx0..row + kx1].fill(0.0);
    }
}

#[inline]
fn inset_cell_span(
    c0: usize,
    c1: usize,
    limit: usize,
    pad: usize,
    at_lo_edge: bool,
    at_hi_edge: bool,
) -> (usize, usize) {
    let lo = if at_lo_edge { 0 } else { c0.saturating_add(pad) };
    let hi = if at_hi_edge { limit } else { c1.saturating_sub(pad) };
    if lo < hi {
        (lo.min(limit), hi.min(limit))
    } else {
        let mid = ((c0 + c1) / 2).min(limit.saturating_sub(1));
        (mid, (mid + 1).min(limit))
    }
}

#[inline]
fn build_prefix_sum_f32(src: &[f32], gw: usize, gh: usize, prefix: &mut [f64]) {
    let stride = gw + 1;
    prefix[..stride].fill(0.0);
    for y in 0..gh {
        let p_prev = y * stride;
        let p_row = p_prev + stride;
        let s_row = y * gw;
        prefix[p_row] = 0.0;
        let mut row_acc = 0.0f64;
        for x in 0..gw {
            row_acc += f64::from(src[s_row + x]);
            prefix[p_row + x + 1] = prefix[p_prev + x + 1] + row_acc;
        }
    }
}

#[inline]
fn build_prefix_sum_f64(src: &[f64], gw: usize, gh: usize, prefix: &mut [f64]) {
    let stride = gw + 1;
    prefix[..stride].fill(0.0);
    for y in 0..gh {
        let p_prev = y * stride;
        let p_row = p_prev + stride;
        let s_row = y * gw;
        prefix[p_row] = 0.0;
        let mut row_acc = 0.0f64;
        for x in 0..gw {
            row_acc += src[s_row + x];
            prefix[p_row + x + 1] = prefix[p_prev + x + 1] + row_acc;
        }
    }
}

#[inline]
fn rect_sum(prefix: &[f64], stride: usize, x0: usize, y0: usize, x1: usize, y1: usize) -> f64 {
    prefix[y1 * stride + x1] - prefix[y0 * stride + x1] - prefix[y1 * stride + x0] + prefix[y0 * stride + x0]
}

#[inline]
pub(super) fn tile_rect_iou(a: TileRect, b: TileRect) -> f32 {
    let x1 = a.x.max(b.x);
    let y1 = a.y.max(b.y);
    let x2 = a.x.saturating_add(a.width).min(b.x.saturating_add(b.width));
    let y2 = a.y.saturating_add(a.height).min(b.y.saturating_add(b.height));
    if x2 <= x1 || y2 <= y1 {
        return 0.0;
    }
    let inter = u64::from(x2 - x1) * u64::from(y2 - y1);
    let area_a = u64::from(a.width) * u64::from(a.height);
    let area_b = u64::from(b.width) * u64::from(b.height);
    let union = area_a + area_b - inter;
    if union == 0 { 0.0 } else { (inter as f64 / union as f64) as f32 }
}
