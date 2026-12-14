//! Deterministic shot-boundary / scene-cut detection for world video episodes.
//!
//! Real-world video recordings frequently contain hard cuts, camera switches, or flash frames
//! that silently corrupt recurrent temporal memory, causal velocity targets, and world-model
//! training windows unless detected and split cleanly.
//!
//! Every metric here uses only integer counts and IEEE 754 basic arithmetic (`+ - * /`), with
//! zero platform `libm`, zero `unsafe`, and full `wasm32-unknown-unknown` support so cut
//! decisions are bit-identical across OS, CPU, and build profiles.

use crate::error::{DataError, Result};
use crate::image::Image;
use crate::world::dataset::WorldDataset;
use serde::{Deserialize, Serialize};

/// Number of uniform bins per RGB channel (`0..=255` mapped via `val >> 4`).
const HIST_BINS_PER_CHANNEL: usize = 16;
/// Total number of bins in the 3×16 RGB colour histogram.
const HIST_LEN: usize = 3 * HIST_BINS_PER_CHANNEL;
/// Rolling history length (in non-cut frame transitions) for the adaptive median baseline.
const ADAPTIVE_WINDOW: usize = 8;
/// Minimum non-cut transitions needed before the adaptive ratio gate activates.
const MIN_ADAPTIVE_HISTORY: usize = 3;
/// Absolute RGB L1 floor above which hard cuts bypass the adaptive motion-ratio gate.
const HARD_CUT_L1_FLOOR: f32 = 0.55;

/// Configuration for deterministic shot-boundary / scene-cut detection.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SceneCutConfig {
    /// Minimum normalised RGB L1 frame-to-frame jump in `(0.0, 1.0]` (default `0.35`).
    pub l1_threshold: f32,
    /// Minimum 3×16-bin RGB colour-histogram total-variation distance in `(0.0, 1.0]` (default `0.45`).
    ///
    /// Requiring both L1 and histogram divergence prevents fast camera motion within the same
    /// colour palette from false-triggering while still catching real venue or camera switches.
    pub hist_threshold: f32,
    /// Minimum ratio against the recent local median frame delta, finite `>= 1.0` (default `2.5`).
    ///
    /// Suppresses false cuts in sustained high-motion footage when enough recent history exists,
    /// while absolute hard cuts above `max(l1_threshold, 0.55)` bypass only this adaptive ratio
    /// gate (they still require `hist_threshold` and the `min_shot_len` cooldown).
    pub adaptive_ratio: f32,
    /// Minimum number of frames between consecutive detected cuts, `>= 1` (default `4`).
    ///
    /// Acts as a cooldown / hysteresis window to prevent consecutive cut detections during flash
    /// frames or multi-frame dissolves.
    pub min_shot_len: usize,
}

impl Default for SceneCutConfig {
    fn default() -> Self {
        SceneCutConfig { l1_threshold: 0.35, hist_threshold: 0.45, adaptive_ratio: 2.5, min_shot_len: 4 }
    }
}

impl SceneCutConfig {
    /// Validates every threshold and cooldown field, returning [`DataError::Config`] on invalid input.
    pub fn validate(&self) -> Result<()> {
        if !self.l1_threshold.is_finite() || self.l1_threshold <= 0.0 || self.l1_threshold > 1.0 {
            return Err(DataError::Config(format!(
                "scene cut l1_threshold must be finite and in (0.0, 1.0], got {}",
                self.l1_threshold
            )));
        }
        if !self.hist_threshold.is_finite() || self.hist_threshold <= 0.0 || self.hist_threshold > 1.0 {
            return Err(DataError::Config(format!(
                "scene cut hist_threshold must be finite and in (0.0, 1.0], got {}",
                self.hist_threshold
            )));
        }
        if !self.adaptive_ratio.is_finite() || self.adaptive_ratio < 1.0 {
            return Err(DataError::Config(format!(
                "scene cut adaptive_ratio must be finite and >= 1.0, got {}",
                self.adaptive_ratio
            )));
        }
        if self.min_shot_len == 0 {
            return Err(DataError::Config("scene cut min_shot_len must be >= 1, got 0".into()));
        }
        Ok(())
    }
}

/// One detected shot boundary (hard scene cut) between `frame_index - 1` and `frame_index`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SceneCut {
    /// 0-based index of the first frame belonging to the new shot (always `>= 1`).
    pub frame_index: usize,
    /// Normalised RGB L1 delta in `[0.0, 1.0]` across the boundary.
    pub l1_delta: f32,
    /// 3×16-bin RGB histogram total-variation distance in `[0.0, 1.0]` across the boundary.
    pub hist_delta: f32,
    /// Combined cut score (`0.5 * (l1_delta + hist_delta)`) in `[0.0, 1.0]`.
    pub score: f32,
}

/// Half-open contiguous shot span `[start_frame, end_frame_exclusive)` within an episode.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ShotSpan {
    /// Inclusive first frame index of the shot.
    pub start_frame: usize,
    /// Exclusive end frame index of the shot.
    pub end_frame_exclusive: usize,
}

impl ShotSpan {
    /// Number of frames in this shot span.
    #[inline]
    pub fn len(&self) -> usize {
        self.end_frame_exclusive.saturating_sub(self.start_frame)
    }

    /// True if the shot span contains zero frames.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

fn validate_rgb24(width: u32, height: u32, data: &[u8]) -> Result<usize> {
    if width == 0 || height == 0 {
        return Err(DataError::Config(format!("scene cut image must be non-empty, got {width}x{height}")));
    }
    let pixels = (width as usize)
        .checked_mul(height as usize)
        .ok_or_else(|| DataError::Config(format!("scene cut image dimensions overflow: {width}x{height}")))?;
    let need = pixels
        .checked_mul(3)
        .ok_or_else(|| DataError::Config(format!("scene cut image byte size overflows: {width}x{height}")))?;
    if (need as u64) > u64::MAX / 255 {
        return Err(DataError::Config(format!(
            "scene cut image byte size {need} exceeds 64-bit L1 accumulator bound"
        )));
    }
    if data.len() != need {
        return Err(DataError::Config(format!(
            "scene cut image buffer has {} bytes, expected {width}x{height}x3 ({need})",
            data.len()
        )));
    }
    Ok(pixels)
}

fn validate_pair(a: &Image, b: &Image) -> Result<usize> {
    let pixels = validate_rgb24(a.width, a.height, &a.data)?;
    validate_rgb24(b.width, b.height, &b.data)?;
    if a.width != b.width || a.height != b.height {
        return Err(DataError::Config(format!(
            "scene cut image size mismatch: {}x{} vs {}x{}",
            a.width, a.height, b.width, b.height
        )));
    }
    Ok(pixels)
}

fn rgb_l1_delta(a: &[u8], b: &[u8]) -> f32 {
    let sum_abs: u64 = a.iter().zip(b).map(|(&x, &y)| x.abs_diff(y) as u64).sum();
    (sum_abs as f64 / (a.len() as f64 * 255.0)) as f32
}

fn rgb_histogram(data: &[u8]) -> [u64; HIST_LEN] {
    let mut hist = [0u64; HIST_LEN];
    for px in data.as_chunks::<3>().0 {
        hist[(px[0] >> 4) as usize] += 1;
        hist[HIST_BINS_PER_CHANNEL + (px[1] >> 4) as usize] += 1;
        hist[2 * HIST_BINS_PER_CHANNEL + (px[2] >> 4) as usize] += 1;
    }
    hist
}

fn hist_tv_distance(a: &[u64; HIST_LEN], b: &[u64; HIST_LEN], num_pixels: usize) -> f32 {
    let sum_abs: u64 = a.iter().zip(b).map(|(&x, &y)| x.abs_diff(y)).sum();
    // Each channel sums to `num_pixels`, so total counts sum to `3 * num_pixels`;
    // total-variation distance is `0.5 * sum(|p - q|) = sum(|ca - cb|) / (6 * num_pixels)`.
    (sum_abs as f64 / (6.0 * num_pixels as f64)) as f32
}

/// Normalised RGB L1 difference in `[0.0, 1.0]` between two same-sized non-empty frames.
pub fn frame_l1_delta(a: &Image, b: &Image) -> Result<f32> {
    validate_pair(a, b)?;
    Ok(rgb_l1_delta(&a.data, &b.data))
}

/// 3×16-bin per-channel RGB colour-histogram total-variation distance in `[0.0, 1.0]`.
///
/// Each channel (`R`, `G`, `B`) is binned into 16 uniform buckets (`val >> 4`), normalised so all
/// 48 bins sum to `1.0`, and compared via `0.5 * sum |p_i - q_i|`.
pub fn frame_hist_delta(a: &Image, b: &Image) -> Result<f32> {
    let pixels = validate_pair(a, b)?;
    let ha = rgb_histogram(&a.data);
    let hb = rgb_histogram(&b.data);
    Ok(hist_tv_distance(&ha, &hb, pixels))
}

/// Streaming O(1)-frame-memory scene-cut detector.
///
/// Feed frames sequentially with [`Self::push`] (or [`Self::push_rgb24`] for zero-copy raw RGB24
/// slices) and reuse across episodes via [`Self::reset`] without reallocating the frame buffer.
/// Produces bit-identical results to [`detect_scene_cuts`].
#[derive(Clone, Debug)]
pub struct SceneCutDetector {
    cfg: SceneCutConfig,
    dims: Option<(u32, u32)>,
    prev_data: Vec<u8>,
    prev_hist: [u64; HIST_LEN],
    frame_index: usize,
    last_cut_frame: Option<usize>,
    history: [f32; ADAPTIVE_WINDOW],
    history_len: usize,
    history_pos: usize,
}

impl SceneCutDetector {
    /// Creates a new streaming detector after validating `cfg`.
    pub fn new(cfg: SceneCutConfig) -> Result<Self> {
        cfg.validate()?;
        Ok(SceneCutDetector {
            cfg,
            dims: None,
            prev_data: Vec::new(),
            prev_hist: [0; HIST_LEN],
            frame_index: 0,
            last_cut_frame: None,
            history: [0.0; ADAPTIVE_WINDOW],
            history_len: 0,
            history_pos: 0,
        })
    }

    /// Returns the validated configuration used by this detector.
    #[inline]
    pub fn config(&self) -> SceneCutConfig {
        self.cfg
    }

    /// Number of frames pushed since creation or the last [`Self::reset`].
    #[inline]
    pub fn frames_seen(&self) -> usize {
        self.frame_index
    }

    /// Resets per-episode state while retaining internal buffer capacity for reuse.
    pub fn reset(&mut self) {
        self.dims = None;
        self.prev_data.clear();
        self.prev_hist = [0; HIST_LEN];
        self.frame_index = 0;
        self.last_cut_frame = None;
        self.history = [0.0; ADAPTIVE_WINDOW];
        self.history_len = 0;
        self.history_pos = 0;
    }

    /// Consumes the next [`Image`] frame and returns `Ok(Some(cut))` if it starts a new shot.
    pub fn push(&mut self, frame: &Image) -> Result<Option<SceneCut>> {
        self.push_rgb24(frame.width, frame.height, &frame.data)
    }

    /// Consumes the next raw interleaved `HWC` RGB24 frame slice without allocating an [`Image`].
    pub fn push_rgb24(&mut self, width: u32, height: u32, rgb24: &[u8]) -> Result<Option<SceneCut>> {
        let pixels = validate_rgb24(width, height, rgb24)?;
        let Some((prev_w, prev_h)) = self.dims else {
            self.dims = Some((width, height));
            self.prev_data.clear();
            self.prev_data.extend_from_slice(rgb24);
            self.prev_hist = rgb_histogram(rgb24);
            self.frame_index = 1;
            return Ok(None);
        };
        if width != prev_w || height != prev_h {
            return Err(DataError::Config(format!(
                "scene cut image size mismatch: {prev_w}x{prev_h} vs {width}x{height}"
            )));
        }

        let idx = self.frame_index;
        let l1_delta = rgb_l1_delta(&self.prev_data, rgb24);
        let cur_hist = rgb_histogram(rgb24);
        let hist_delta = hist_tv_distance(&self.prev_hist, &cur_hist, pixels);
        let score = 0.5 * (l1_delta + hist_delta);

        let primary_hit = l1_delta >= self.cfg.l1_threshold && hist_delta >= self.cfg.hist_threshold;
        let in_cooldown = self.last_cut_frame.is_some_and(|last| idx - last < self.cfg.min_shot_len);
        let hard_cut_l1 = self.cfg.l1_threshold.max(HARD_CUT_L1_FLOOR);
        let adaptive_ok = l1_delta >= hard_cut_l1
            || self.history_len < MIN_ADAPTIVE_HISTORY
            || score >= self.cfg.adaptive_ratio * self.median_history();
        let is_cut = primary_hit && !in_cooldown && adaptive_ok;

        self.prev_data.clear();
        self.prev_data.extend_from_slice(rgb24);
        self.prev_hist = cur_hist;
        self.frame_index += 1;

        if is_cut {
            self.last_cut_frame = Some(idx);
            self.history_len = 0;
            self.history_pos = 0;
            Ok(Some(SceneCut { frame_index: idx, l1_delta, hist_delta, score }))
        } else {
            if !(in_cooldown && primary_hit) {
                self.push_history(score);
            }
            Ok(None)
        }
    }

    fn push_history(&mut self, score: f32) {
        self.history[self.history_pos] = score;
        self.history_pos = (self.history_pos + 1) % ADAPTIVE_WINDOW;
        if self.history_len < ADAPTIVE_WINDOW {
            self.history_len += 1;
        }
    }

    fn median_history(&self) -> f32 {
        let n = self.history_len;
        if n == 0 {
            return 0.0;
        }
        let mut sorted = [0.0f32; ADAPTIVE_WINDOW];
        sorted[..n].copy_from_slice(&self.history[..n]);
        sorted[..n].sort_by(f32::total_cmp);
        if n % 2 == 1 { sorted[n / 2] } else { 0.5 * (sorted[n / 2 - 1] + sorted[n / 2]) }
    }
}

/// Detects hard scene cuts in an in-memory sequence of frames.
///
/// Produces bit-identical results to streaming frames through [`SceneCutDetector`].
pub fn detect_scene_cuts(frames: &[Image], cfg: &SceneCutConfig) -> Result<Vec<SceneCut>> {
    let mut detector = SceneCutDetector::new(*cfg)?;
    let mut cuts = Vec::new();
    for frame in frames {
        if let Some(cut) = detector.push(frame)? {
            cuts.push(cut);
        }
    }
    Ok(cuts)
}

/// Splits an episode of `num_frames` frames at `cuts` into non-overlapping [`ShotSpan`]s,
/// discarding any span shorter than `min_frames` (and any empty span).
///
/// Cut indices outside `1..num_frames`, duplicates, or unsorted entries are normalised safely.
pub fn split_into_shots(num_frames: usize, cuts: &[SceneCut], min_frames: usize) -> Vec<ShotSpan> {
    if num_frames == 0 {
        return Vec::new();
    }
    let mut boundaries: Vec<usize> =
        cuts.iter().map(|c| c.frame_index).filter(|&i| i > 0 && i < num_frames).collect();
    boundaries.sort_unstable();
    boundaries.dedup();

    let mut spans = Vec::with_capacity(boundaries.len() + 1);
    let mut start = 0usize;
    for end in boundaries.into_iter().chain(std::iter::once(num_frames)) {
        let len = end.saturating_sub(start);
        if len > 0 && len >= min_frames {
            spans.push(ShotSpan { start_frame: start, end_frame_exclusive: end });
        }
        start = end;
    }
    spans
}

/// Streams every episode of a [`WorldDataset`] through [`SceneCutDetector`] with O(1) frames in memory.
///
/// Returns one `(episode_id, cuts)` entry per episode in dataset order (`cuts` is empty for
/// episodes without detected scene cuts). Uses zero-copy [`WorldDataset::get_raw_rgb24`] whenever
/// available.
pub fn detect_dataset_scene_cuts(
    ds: &dyn WorldDataset,
    cfg: &SceneCutConfig,
) -> Result<Vec<(String, Vec<SceneCut>)>> {
    let mut detector = SceneCutDetector::new(*cfg)?;
    let mut out = Vec::with_capacity(ds.len());
    for ep in 0..ds.len() {
        detector.reset();
        let n = ds.episode_len(ep);
        if n == 0 {
            out.push((ds.episode_id(ep).to_string(), Vec::new()));
            continue;
        }
        let [w, h] = ds.episode_resolution(ep);
        let expected_bytes = (w as usize).checked_mul(h as usize).and_then(|p| p.checked_mul(3));
        let mut ep_cuts = Vec::new();
        for f in 0..n {
            let cut = match (ds.get_raw_rgb24(ep, f), expected_bytes) {
                (Some(raw), Some(need)) if raw.len() == need => detector.push_rgb24(w, h, raw)?,
                _ => {
                    let frame = ds.get_frame(ep, f)?;
                    detector.push(&frame)?
                }
            };
            if let Some(c) = cut {
                ep_cuts.push(c);
            }
        }
        out.push((ds.episode_id(ep).to_string(), ep_cuts));
    }
    Ok(out)
}
