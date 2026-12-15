//! Opt-in streaming scene-cut detection and auto-reset guard ([`StreamCutGuard`]) for
//! [`super::TemporalDetectEngine`] and [`super::OmniReflexRunner`].
//!
//! Operates directly on `&[u8]` RGB24 frames on CPU with zero GPU synchronization, zero `libm`
//! dependencies, zero `unsafe`, and full `wasm32-unknown-unknown` compatibility. Provides a
//! transactional [`StreamCutGuard::evaluate`] / [`StreamCutGuard::commit`] split so failed model
//! forward passes never leave the guard or engine in a half-mutated state.

use folo_data::Image;
use serde::{Deserialize, Serialize};

use crate::error::{Result, builder_setters, check_ge1, check_unit_open_lo_f32, ensure_omni};

/// Number of uniform bins per RGB channel (`256 / 16 = 16` values per bin).
const HIST_BINS: usize = 16;
/// Total marginal histogram bins across R, G, and B channels (`3 * 16 = 48`).
const HIST_TOTAL: usize = 3 * HIST_BINS;
/// Rolling window length for the deterministic median L1 motion baseline.
const MEDIAN_WINDOW: usize = 8;
/// Strong hard-cut L1 floor that bypasses the adaptive median multiplier even in high-motion shots.
const HARD_CUT_L1_FLOOR: f32 = 0.55;

/// Configuration for automatic streaming scene-cut detection and temporal state reset.
///
/// Disabled by default (`enabled: false`) so existing callers incur zero overhead and preserve
/// bit-identical outputs unless they explicitly opt in via [`Self::recommended`] or
/// `.with_enabled(true)`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SceneCutGuardConfig {
    /// Enable automatic scene-cut detection and temporal reset (default `false`).
    pub enabled: bool,
    /// Minimum normalised RGB L1 frame delta in `(0.0, 1.0]` required to trigger a cut (default `0.35`).
    pub l1_threshold: f32,
    /// Minimum 3×16-bin RGB marginal histogram total-variation distance in `(0.0, 1.0]` required to
    /// trigger a cut (default `0.45`).
    pub hist_threshold: f32,
    /// Required ratio `l1_delta / rolling_median_l1` (`>= 1.0`, default `2.5`) unless `l1_delta`
    /// already exceeds `max(l1_threshold, 0.55)` or the baseline median is `0.0`.
    pub adaptive_ratio: f32,
    /// Minimum number of frames in the current shot (`>= 1`, default `4`) before another non-resolution
    /// cut can trigger (cooldown against single-frame flashes and rapid double resets).
    pub min_shot_len: usize,
    /// When `true` (default), a change in consecutive frame `(width, height)` is treated as an
    /// unconditional stream boundary and resets temporal state cleanly.
    pub reset_on_resolution_change: bool,
}

impl Default for SceneCutGuardConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            l1_threshold: 0.35,
            hist_threshold: 0.45,
            adaptive_ratio: 2.5,
            min_shot_len: 4,
            reset_on_resolution_change: true,
        }
    }
}

impl SceneCutGuardConfig {
    /// Recommended opt-in configuration (`enabled: true` with tuned real-world stream defaults).
    pub fn recommended() -> Self {
        Self { enabled: true, ..Self::default() }
    }

    builder_setters! {
        /// Enable or disable the scene-cut guard.
        with_enabled(enabled: bool);
        /// Set the minimum normalised RGB L1 delta in `(0.0, 1.0]`.
        with_l1_threshold(l1_threshold: f32);
        /// Set the minimum RGB marginal histogram total-variation distance in `(0.0, 1.0]`.
        with_hist_threshold(hist_threshold: f32);
        /// Set the adaptive spike multiplier relative to the rolling median (`>= 1.0`).
        with_adaptive_ratio(adaptive_ratio: f32);
        /// Set the minimum shot length cooldown in frames (`>= 1`).
        with_min_shot_len(min_shot_len: usize);
        /// Toggle automatic reset when consecutive frame `(width, height)` changes.
        with_reset_on_resolution_change(reset_on_resolution_change: bool);
    }

    /// Validate all threshold, ratio, and cooldown invariants (even when `enabled == false`).
    pub fn validate(&self) -> Result<()> {
        const CTX: &str = "SceneCutGuardConfig";
        check_unit_open_lo_f32(CTX, "l1_threshold", self.l1_threshold)?;
        check_unit_open_lo_f32(CTX, "hist_threshold", self.hist_threshold)?;
        ensure_omni!(
            self.adaptive_ratio.is_finite() && self.adaptive_ratio >= 1.0,
            "{CTX}: adaptive_ratio must be finite and >= 1.0, got {}",
            self.adaptive_ratio
        );
        check_ge1(CTX, "min_shot_len", self.min_shot_len)?;
        Ok(())
    }
}

/// Diagnostic event describing an automatic scene-cut reset triggered on a streaming frame.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SceneCutEvent {
    /// 0-based frame index observed since engine creation or the last manual `reset()`.
    pub frame_index: u64,
    /// Normalised RGB L1 delta in `[0.0, 1.0]` (`1.0` on a resolution change).
    pub l1_delta: f32,
    /// 3×16-bin RGB marginal colour-histogram total-variation distance in `[0.0, 1.0]`.
    pub hist_delta: f32,
    /// `true` iff this reset was triggered by a change in input `(width, height)`.
    pub resolution_changed: bool,
}

/// Non-mutating evaluation token returned by [`StreamCutGuard::evaluate`] and finalized via
/// [`StreamCutGuard::commit`] once the frame's forward pass succeeds.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CutEvaluation {
    active: bool,
    generation: u64,
    dims: (u32, u32),
    frame_hash: u64,
    curr_hist: [u64; HIST_TOTAL],
    l1_delta: Option<f32>,
    hist_delta: Option<f32>,
    resolution_changed: bool,
    event: Option<SceneCutEvent>,
    record_delta: Option<f32>,
    clear_history: bool,
}

impl CutEvaluation {
    #[inline]
    const fn disabled() -> Self {
        Self {
            active: false,
            generation: 0,
            dims: (0, 0),
            frame_hash: 0,
            curr_hist: [0; HIST_TOTAL],
            l1_delta: None,
            hist_delta: None,
            resolution_changed: false,
            event: None,
            record_delta: None,
            clear_history: false,
        }
    }

    /// `true` iff this frame triggered an automatic scene-cut reset.
    #[inline]
    pub const fn is_cut(&self) -> bool {
        self.event.is_some()
    }

    /// The triggered [`SceneCutEvent`], if any.
    #[inline]
    pub const fn event(&self) -> Option<SceneCutEvent> {
        self.event
    }

    /// Normalised RGB L1 delta compared to the previous frame (`None` when disabled or on frame 0).
    #[inline]
    pub const fn l1_delta(&self) -> Option<f32> {
        self.l1_delta
    }

    /// 3×16-bin RGB histogram total-variation distance compared to the previous frame (`None` when
    /// disabled or on frame 0).
    #[inline]
    pub const fn hist_delta(&self) -> Option<f32> {
        self.hist_delta
    }

    /// `true` iff this frame's `(width, height)` differed from the previously committed frame.
    #[inline]
    pub const fn resolution_changed(&self) -> bool {
        self.resolution_changed
    }
}

/// Prepared initial-frame snapshot for transactional [`StreamCutGuard::commit_reset`].
#[derive(Debug, Clone, Copy)]
pub(crate) struct PreparedGuardReset {
    active: bool,
    dims: (u32, u32),
    hist: [u64; HIST_TOTAL],
}

/// Stateful CPU RGB24 scene-cut detector with deterministic rolling-median baseline and
/// transactional `evaluate` / `commit` updates.
#[derive(Debug, Clone)]
pub struct StreamCutGuard {
    config: SceneCutGuardConfig,
    generation: u64,
    prev_dims: Option<(u32, u32)>,
    prev_rgb: Vec<u8>,
    prev_hist: [u64; HIST_TOTAL],
    delta_ring: [f32; MEDIAN_WINDOW],
    delta_len: usize,
    delta_head: usize,
    frames_observed: usize,
    frames_since_cut: usize,
    cut_count: usize,
    last_cut: Option<SceneCutEvent>,
}

impl StreamCutGuard {
    /// Construct a disabled guard with default thresholds and zero heap allocations.
    pub fn disabled() -> Self {
        Self {
            config: SceneCutGuardConfig::default(),
            generation: 0,
            prev_dims: None,
            prev_rgb: Vec::new(),
            prev_hist: [0; HIST_TOTAL],
            delta_ring: [0.0; MEDIAN_WINDOW],
            delta_len: 0,
            delta_head: 0,
            frames_observed: 0,
            frames_since_cut: 0,
            cut_count: 0,
            last_cut: None,
        }
    }

    /// Construct a guard from a validated [`SceneCutGuardConfig`].
    pub fn new(config: SceneCutGuardConfig) -> Result<Self> {
        config.validate()?;
        Ok(Self { config, ..Self::disabled() })
    }

    /// Borrow the active [`SceneCutGuardConfig`].
    #[inline]
    pub fn config(&self) -> &SceneCutGuardConfig {
        &self.config
    }

    /// Validate and replace the active [`SceneCutGuardConfig`].
    ///
    /// Disabling the guard releases cached frame bytes and clears stale tracking state so
    /// re-enabling later starts cleanly on the next observed frame. Updating thresholds while
    /// already enabled preserves the live shot baseline and cut counters.
    pub fn set_config(&mut self, config: SceneCutGuardConfig) -> Result<()> {
        config.validate()?;
        self.generation = self.generation.wrapping_add(1);
        if !config.enabled {
            self.prev_dims = None;
            self.prev_rgb = Vec::new();
            self.prev_hist = [0; HIST_TOTAL];
            self.delta_ring = [0.0; MEDIAN_WINDOW];
            self.delta_len = 0;
            self.delta_head = 0;
            self.frames_since_cut = 0;
            self.last_cut = None;
        }
        self.config = config;
        Ok(())
    }

    /// Clear all observed frame history, rolling median deltas, `last_cut`, and `cut_count`
    /// while preserving [`Self::config`].
    pub fn reset(&mut self) {
        self.generation = self.generation.wrapping_add(1);
        self.prev_dims = None;
        self.prev_rgb.clear();
        self.prev_hist = [0; HIST_TOTAL];
        self.delta_ring = [0.0; MEDIAN_WINDOW];
        self.delta_len = 0;
        self.delta_head = 0;
        self.frames_observed = 0;
        self.frames_since_cut = 0;
        self.cut_count = 0;
        self.last_cut = None;
    }

    /// Most recent committed step's [`SceneCutEvent`] (`None` if the last step did not cut or
    /// after [`Self::reset`]).
    #[inline]
    pub fn last_cut(&self) -> Option<SceneCutEvent> {
        self.last_cut
    }

    /// Total automatic scene-cut resets committed since creation or the last manual [`Self::reset`].
    #[inline]
    pub fn cut_count(&self) -> usize {
        self.cut_count
    }

    /// Total frames committed to this guard since creation or the last manual [`Self::reset`].
    #[inline]
    pub fn frames_observed(&self) -> usize {
        self.frames_observed
    }

    /// Number of committed frames in the current shot since the initial frame or last scene cut.
    #[inline]
    pub fn frames_since_cut(&self) -> usize {
        self.frames_since_cut
    }

    /// Current deterministic rolling median of up to the last 8 intra-shot L1 frame deltas
    /// (`0.0` before any intra-shot pair has been committed).
    pub fn rolling_median_delta(&self) -> f32 {
        let n = self.delta_len;
        if n == 0 {
            return 0.0;
        }
        let mut buf = [0.0f32; MEDIAN_WINDOW];
        buf[..n].copy_from_slice(&self.delta_ring[..n]);
        buf[..n].sort_by(f32::total_cmp);
        if n % 2 == 1 { buf[n / 2] } else { 0.5 * (buf[n / 2 - 1] + buf[n / 2]) }
    }

    /// Evaluate `frame` without mutating internal state, returning a [`CutEvaluation`] token that
    /// can later be finalized with [`Self::commit`].
    ///
    /// When `self.config.enabled == false`, returns immediately with zero pixel reads and zero
    /// allocations.
    pub fn evaluate(&self, frame: &Image) -> Result<CutEvaluation> {
        self.evaluate_at(frame, self.frames_observed as u64)
    }

    /// Evaluate `frame` using an explicit 0-based `frame_index` for any emitted [`SceneCutEvent`].
    pub(crate) fn evaluate_at(&self, frame: &Image, frame_index: u64) -> Result<CutEvaluation> {
        if !self.config.enabled {
            return Ok(CutEvaluation::disabled());
        }
        let curr_pixels = validate_rgb_image(frame)?;
        let curr_dims = (frame.width, frame.height);
        let (curr_hist, frame_hash) = compute_rgb_hist_and_hash(&frame.data);

        let Some(prev_dims) = self.prev_dims else {
            return Ok(CutEvaluation {
                active: true,
                generation: self.generation,
                dims: curr_dims,
                frame_hash,
                curr_hist,
                l1_delta: None,
                hist_delta: None,
                resolution_changed: false,
                event: None,
                record_delta: None,
                clear_history: false,
            });
        };

        if prev_dims != curr_dims {
            let prev_pixels = (prev_dims.0 as usize).saturating_mul(prev_dims.1 as usize);
            let hist_delta = hist_tv_distance(&self.prev_hist, prev_pixels, &curr_hist, curr_pixels);
            let l1_delta = 1.0f32;
            let event = self.config.reset_on_resolution_change.then_some(SceneCutEvent {
                frame_index,
                l1_delta,
                hist_delta,
                resolution_changed: true,
            });
            return Ok(CutEvaluation {
                active: true,
                generation: self.generation,
                dims: curr_dims,
                frame_hash,
                curr_hist,
                l1_delta: Some(l1_delta),
                hist_delta: Some(hist_delta),
                resolution_changed: true,
                event,
                record_delta: None,
                clear_history: true,
            });
        }

        let l1_delta = rgb_l1_delta(&self.prev_rgb, &frame.data);
        let hist_delta = hist_tv_distance(&self.prev_hist, curr_pixels, &curr_hist, curr_pixels);
        let baseline = self.rolling_median_delta();
        let strong_cut = l1_delta >= self.config.l1_threshold.max(HARD_CUT_L1_FLOOR);
        let adaptive_ok = strong_cut || baseline == 0.0 || l1_delta >= self.config.adaptive_ratio * baseline;
        let triggered = self.frames_since_cut >= self.config.min_shot_len
            && l1_delta >= self.config.l1_threshold
            && hist_delta >= self.config.hist_threshold
            && adaptive_ok;
        let event = triggered.then_some(SceneCutEvent {
            frame_index,
            l1_delta,
            hist_delta,
            resolution_changed: false,
        });

        Ok(CutEvaluation {
            active: true,
            generation: self.generation,
            dims: curr_dims,
            frame_hash,
            curr_hist,
            l1_delta: Some(l1_delta),
            hist_delta: Some(hist_delta),
            resolution_changed: false,
            event,
            record_delta: (!triggered).then_some(l1_delta),
            clear_history: triggered,
        })
    }

    /// Commit a [`CutEvaluation`] produced by [`Self::evaluate`] for the same `frame`.
    ///
    /// No-op when `eval` was produced while disabled, when the guard was subsequently disabled,
    /// reset, reconfigured, or already committed (stale token). Reuses the internal RGB byte buffer
    /// across same-resolution frames to avoid per-frame allocations.
    pub fn commit(&mut self, frame: &Image, eval: CutEvaluation) {
        if !eval.active || !self.config.enabled || eval.generation != self.generation {
            return;
        }
        let expected_bytes = (eval.dims.0 as usize) * (eval.dims.1 as usize) * 3;
        assert_eq!(
            (frame.width, frame.height),
            eval.dims,
            "StreamCutGuard::commit: frame dimensions {:?} do not match evaluated dimensions {:?}",
            (frame.width, frame.height),
            eval.dims
        );
        assert_eq!(
            frame.data.len(),
            expected_bytes,
            "StreamCutGuard::commit: frame byte length {} != expected {expected_bytes}",
            frame.data.len()
        );
        assert_eq!(
            fnv1a_bytes(&frame.data),
            eval.frame_hash,
            "StreamCutGuard::commit: frame RGB payload does not match the evaluated frame"
        );

        self.generation = self.generation.wrapping_add(1);
        self.prev_dims = Some(eval.dims);
        self.prev_rgb.clear();
        self.prev_rgb.extend_from_slice(&frame.data);
        self.prev_hist = eval.curr_hist;
        self.frames_observed = self.frames_observed.saturating_add(1);

        if eval.clear_history {
            self.delta_ring = [0.0; MEDIAN_WINDOW];
            self.delta_len = 0;
            self.delta_head = 0;
        } else if let Some(delta) = eval.record_delta {
            self.delta_ring[self.delta_head] = delta;
            self.delta_head = (self.delta_head + 1) % MEDIAN_WINDOW;
            if self.delta_len < MEDIAN_WINDOW {
                self.delta_len += 1;
            }
        }

        if let Some(ev) = eval.event {
            self.cut_count = self.cut_count.saturating_add(1);
            self.frames_since_cut = 1;
            self.last_cut = Some(ev);
        } else {
            self.frames_since_cut = self.frames_since_cut.saturating_add(1);
            self.last_cut = None;
        }
    }

    /// Convenience one-shot [`Self::evaluate`] + [`Self::commit`] for standalone callers.
    pub fn observe(&mut self, frame: &Image) -> Result<Option<SceneCutEvent>> {
        let eval = self.evaluate(frame)?;
        let ev = eval.event();
        self.commit(frame, eval);
        Ok(ev)
    }

    /// Validate and precompute the initial-frame histogram before committing a manual engine reset.
    pub(crate) fn prepare_reset(&self, initial_frame: &Image) -> Result<PreparedGuardReset> {
        if !self.config.enabled {
            return Ok(PreparedGuardReset { active: false, dims: (0, 0), hist: [0; HIST_TOTAL] });
        }
        validate_rgb_image(initial_frame)?;
        Ok(PreparedGuardReset {
            active: true,
            dims: (initial_frame.width, initial_frame.height),
            hist: compute_rgb_hist(&initial_frame.data),
        })
    }

    /// Atomically reset guard state and seed it with `initial_frame` as frame 0.
    pub(crate) fn commit_reset(&mut self, initial_frame: &Image, prepared: PreparedGuardReset) {
        self.reset();
        if !prepared.active {
            return;
        }
        self.prev_dims = Some(prepared.dims);
        self.prev_rgb.extend_from_slice(&initial_frame.data);
        self.prev_hist = prepared.hist;
        self.frames_observed = 1;
        self.frames_since_cut = 1;
    }
}

fn validate_rgb_image(frame: &Image) -> Result<usize> {
    ensure_omni!(
        frame.width > 0 && frame.height > 0,
        "StreamCutGuard: frame dimensions {}x{} must be non-zero",
        frame.width,
        frame.height
    );
    let pixels = (frame.width as usize).checked_mul(frame.height as usize).ok_or_else(|| {
        crate::error::OmniError::Invalid(format!(
            "StreamCutGuard: frame dimensions {}x{} overflow pixel count",
            frame.width, frame.height
        ))
    })?;
    let expected_bytes = pixels.checked_mul(3).ok_or_else(|| {
        crate::error::OmniError::Invalid(format!(
            "StreamCutGuard: frame dimensions {}x{} overflow RGB24 byte count",
            frame.width, frame.height
        ))
    })?;
    ensure_omni!(
        frame.data.len() == expected_bytes,
        "StreamCutGuard: frame buffer length {} does not match {}x{}x3 ({expected_bytes})",
        frame.data.len(),
        frame.width,
        frame.height
    );
    Ok(pixels)
}

#[inline]
fn fnv1a_bytes(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    hash
}

#[inline]
fn compute_rgb_hist_and_hash(rgb: &[u8]) -> ([u64; HIST_TOTAL], u64) {
    let mut hist = [0u64; HIST_TOTAL];
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for px in rgb.as_chunks::<3>().0 {
        hist[(px[0] >> 4) as usize] += 1;
        hist[HIST_BINS + (px[1] >> 4) as usize] += 1;
        hist[2 * HIST_BINS + (px[2] >> 4) as usize] += 1;
        for &b in px {
            hash ^= u64::from(b);
            hash = hash.wrapping_mul(0x0100_0000_01b3);
        }
    }
    (hist, hash)
}

#[inline]
fn compute_rgb_hist(rgb: &[u8]) -> [u64; HIST_TOTAL] {
    compute_rgb_hist_and_hash(rgb).0
}

#[inline]
fn rgb_l1_delta(prev: &[u8], curr: &[u8]) -> f32 {
    debug_assert_eq!(prev.len(), curr.len());
    if curr.is_empty() {
        return 0.0;
    }
    let sum_abs: u128 = prev.iter().zip(curr.iter()).map(|(&a, &b)| u128::from(a.abs_diff(b))).sum();
    let l1 = (sum_abs as f64) / ((curr.len() as f64) * 255.0);
    (l1 as f32).clamp(0.0, 1.0)
}

#[inline]
fn hist_tv_distance(
    prev: &[u64; HIST_TOTAL],
    prev_pixels: usize,
    curr: &[u64; HIST_TOTAL],
    curr_pixels: usize,
) -> f32 {
    if prev_pixels == 0 || curr_pixels == 0 {
        return 0.0;
    }
    let tv = if prev_pixels == curr_pixels {
        let mut sum_abs: u64 = 0;
        for i in 0..HIST_TOTAL {
            sum_abs = sum_abs.saturating_add(prev[i].abs_diff(curr[i]));
        }
        (sum_abs as f64) / (6.0 * (curr_pixels as f64))
    } else {
        let inv_prev = 1.0 / (prev_pixels as f64);
        let inv_curr = 1.0 / (curr_pixels as f64);
        let mut sum_abs = 0.0f64;
        for i in 0..HIST_TOTAL {
            let p = (prev[i] as f64) * inv_prev;
            let q = (curr[i] as f64) * inv_curr;
            sum_abs += if p >= q { p - q } else { q - p };
        }
        sum_abs / 6.0
    };
    (tv as f32).clamp(0.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn solid(w: u32, h: u32, rgb: [u8; 3]) -> Image {
        Image::new(w, h, rgb)
    }

    #[test]
    fn config_defaults_validation_and_serde() {
        let def = SceneCutGuardConfig::default();
        assert!(!def.enabled);
        assert_eq!(def.l1_threshold, 0.35);
        assert_eq!(def.hist_threshold, 0.45);
        assert_eq!(def.adaptive_ratio, 2.5);
        assert_eq!(def.min_shot_len, 4);
        assert!(def.reset_on_resolution_change);
        def.validate().unwrap();

        let rec = SceneCutGuardConfig::recommended();
        assert!(rec.enabled);
        assert_eq!(rec.clone().with_enabled(false), def);
        rec.validate().unwrap();

        let partial: SceneCutGuardConfig = serde_json::from_str(r#"{"enabled":true}"#).unwrap();
        assert_eq!(partial, rec);
        let json = serde_json::to_string(&rec).unwrap();
        let roundtrip: SceneCutGuardConfig = serde_json::from_str(&json).unwrap();
        assert_eq!(roundtrip, rec);

        for bad in [
            def.clone().with_l1_threshold(0.0),
            def.clone().with_l1_threshold(-0.1),
            def.clone().with_l1_threshold(1.01),
            def.clone().with_l1_threshold(f32::NAN),
            def.clone().with_l1_threshold(f32::INFINITY),
            def.clone().with_hist_threshold(0.0),
            def.clone().with_hist_threshold(-0.5),
            def.clone().with_hist_threshold(1.5),
            def.clone().with_hist_threshold(f32::NAN),
            def.clone().with_hist_threshold(f32::NEG_INFINITY),
            def.clone().with_adaptive_ratio(0.99),
            def.clone().with_adaptive_ratio(f32::NAN),
            def.clone().with_adaptive_ratio(f32::INFINITY),
            def.clone().with_min_shot_len(0),
        ] {
            assert!(bad.validate().is_err(), "expected invalid config to fail: {bad:?}");
        }
    }

    #[test]
    fn exact_l1_hist_tv_and_rolling_median() {
        let black = solid(16, 8, [0, 0, 0]);
        let white = solid(16, 8, [255, 255, 255]);
        let mid = solid(16, 8, [51, 51, 51]); // 51 / 255 == 0.2 exact

        assert_eq!(rgb_l1_delta(&black.data, &black.data), 0.0);
        assert_eq!(rgb_l1_delta(&black.data, &white.data), 1.0);
        assert!((rgb_l1_delta(&black.data, &mid.data) - 0.2).abs() < 1e-6);

        let hb = compute_rgb_hist(&black.data);
        let hw = compute_rgb_hist(&white.data);
        let hm = compute_rgb_hist(&mid.data);
        assert_eq!(hist_tv_distance(&hb, 128, &hb, 128), 0.0);
        assert_eq!(hist_tv_distance(&hb, 128, &hw, 128), 1.0);
        assert_eq!(hist_tv_distance(&hb, 128, &hm, 128), 1.0);

        // Cross-resolution TV distance on identical solid colour is 0.0.
        let black_big = solid(64, 32, [0, 0, 0]);
        let hbig = compute_rgb_hist(&black_big.data);
        assert_eq!(hist_tv_distance(&hb, 128, &hbig, 64 * 32), 0.0);

        // Rolling median determinism over odd/even counts and ring wraparound.
        let mut g = StreamCutGuard::new(SceneCutGuardConfig::recommended().with_min_shot_len(100)).unwrap();
        let vals = [0u8, 10, 30, 30, 50, 60, 60, 70, 90, 95];
        for v in vals {
            assert!(g.observe(&solid(8, 8, [v, v, v])).unwrap().is_none());
        }
        // Last 8 deltas: [20, 0, 20, 10, 0, 10, 20, 5] / 255 -> sorted [0, 0, 5, 10, 10, 20, 20, 20] / 255
        // Median = 10 / 255
        let expected = 10.0f32 / 255.0;
        assert!((g.rolling_median_delta() - expected).abs() < 1e-6);
    }

    #[test]
    fn transactional_evaluate_and_disabled_noop() {
        let mut disabled = StreamCutGuard::disabled();
        // Disabled path skips validation and never mutates state.
        let bogus = Image { width: 0, height: 0, data: Vec::new() };
        let ev = disabled.evaluate(&bogus).unwrap();
        assert!(!ev.is_cut() && ev.l1_delta().is_none());
        disabled.commit(&bogus, ev);
        assert_eq!(disabled.frames_observed(), 0);
        assert_eq!(disabled.cut_count(), 0);

        let mut g = StreamCutGuard::new(SceneCutGuardConfig::recommended().with_min_shot_len(1)).unwrap();
        let a = solid(16, 16, [10, 20, 30]);
        let b = solid(16, 16, [240, 230, 220]);
        assert!(g.observe(&a).unwrap().is_none());
        assert_eq!(g.frames_observed(), 1);

        // Evaluate cut without committing: guard state must remain completely untouched.
        let pending = g.evaluate(&b).unwrap();
        assert!(pending.is_cut());
        assert_eq!(pending.event().unwrap().frame_index, 1);
        assert_eq!(g.frames_observed(), 1);
        assert_eq!(g.cut_count(), 0);
        assert!(g.last_cut().is_none());

        // Invalid frame errors without mutating guard.
        let bad = Image { width: 16, height: 16, data: vec![0; 10] };
        assert!(g.evaluate(&bad).is_err());
        assert_eq!(g.frames_observed(), 1);

        // Now commit the pending evaluation.
        g.commit(&b, pending);
        assert_eq!(g.frames_observed(), 2);
        assert_eq!(g.cut_count(), 1);
        assert_eq!(g.last_cut(), pending.event());

        // Re-committing a stale token or committing after disable/reset must be a strict no-op.
        g.commit(&b, pending);
        assert_eq!(g.frames_observed(), 2);
        assert_eq!(g.cut_count(), 1);

        let pending2 = g.evaluate(&a).unwrap();
        g.set_config(SceneCutGuardConfig::default()).unwrap();
        g.commit(&a, pending2);
        assert_eq!(g.cut_count(), 1);
        assert!(g.last_cut().is_none());
        assert_eq!(g.frames_since_cut(), 0);
    }

    #[test]
    fn adaptive_rolling_median_gates_moderate_jumps_and_allows_spikes_or_hard_floor() {
        // Build a high-motion baseline alternating 0 <-> 64 (l1 = 64/255 ≈ 0.251).
        let mut g = StreamCutGuard::new(
            SceneCutGuardConfig::recommended().with_min_shot_len(4).with_adaptive_ratio(2.0),
        )
        .unwrap();
        let f0 = solid(8, 8, [0, 0, 0]);
        let f64 = solid(8, 8, [64, 64, 64]);
        for i in 0..5 {
            assert!(g.observe(if i % 2 == 0 { &f0 } else { &f64 }).unwrap().is_none());
        }
        // Baseline median ≈ 0.251; threshold 2.0 * 0.251 ≈ 0.502.
        // Jump from 0 -> 102 gives l1 = 0.40 (>= l1_threshold 0.35, < 0.502 and < HARD_CUT_L1_FLOOR 0.55)
        // and hist_delta = 1.0 (>= 0.45): MUST be suppressed by adaptive ratio!
        let f102 = solid(8, 8, [102, 102, 102]);
        let ev_suppressed = g.evaluate(&f102).unwrap();
        assert!(!ev_suppressed.is_cut(), "moderate jump under high-motion baseline must be suppressed");
        // Jump from 0 -> 135 gives l1 = 135/255 ≈ 0.529 (> 2.0 * 0.251 ≈ 0.502, still < 0.55): MUST trigger!
        let f135 = solid(8, 8, [135, 135, 135]);
        assert!(g.evaluate(&f135).unwrap().is_cut(), "spike above adaptive_ratio * baseline must trigger");
        // Hard-cut floor (>= 0.55) triggers even under extreme adaptive_ratio = 10.0.
        g.set_config(SceneCutGuardConfig::recommended().with_min_shot_len(4).with_adaptive_ratio(10.0))
            .unwrap();
        let f150 = solid(8, 8, [150, 150, 150]); // 150/255 ≈ 0.588 >= 0.55
        assert!(g.evaluate(&f150).unwrap().is_cut(), "l1 >= HARD_CUT_L1_FLOOR must bypass adaptive ratio");
    }
}
