//! Strictly causal host-side temporal confidence accumulation ([`TemporalConfidenceFilter`]).
//!
//! Lifts weak moving small-object detections via stationary-gated Bayesian log-odds accumulation,
//! kinematic constant-velocity association, and confirmation hysteresis while suppressing recurring
//! stationary false positives through an area-gated rolling history buffer — without hardcoding
//! class or domain names and without suppressing large stationary objects (e.g. standing players
//! or parked vehicles).
//!
//! 100% deterministic, zero `unsafe`, zero GPU synchronization, and `wasm32-unknown-unknown`-clean.
//! Every frame `t` depends strictly on detections observed at frames `<= t`.

use std::collections::VecDeque;

use folo_vision::nms::Detection;
use serde::{Deserialize, Serialize};

use crate::error::{
    Result, builder_setters, check_ge1, check_nonneg_f32, check_pos_f32, check_prob_f32,
    check_unit_open_lo_f32, ensure_omni,
};

/// Maximum supported rolling stationary history length (`stationary_window`).
pub const MAX_STATIONARY_WINDOW: usize = 1_024;

/// Maximum supported `log_odds_clamp` magnitude.
pub const MAX_LOG_ODDS_CLAMP: f32 = 20.0;

/// Probability clamping epsilon before computing `logit(p) = ln(p / (1 - p))`.
const LOGIT_EPS: f64 = 1e-4;

/// Configuration for [`TemporalConfidenceFilter`].
///
/// Disabled by default (`enabled: false`) so callers opting out incur zero mutation and preserve
/// bit-identical outputs; use [`Self::recommended`] for tuned causal streaming defaults.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct TemporalConfidenceConfig {
    /// Enable causal temporal confidence accumulation (default `false`).
    pub enabled: bool,
    /// Prior log-odds carry factor on matched non-stationary tracks in `[0.0, 1.0]` (default `0.50`).
    pub prior_decay: f32,
    /// Multiplicative weight on `logit(clamp(score, 1e-4, 1 - 1e-4))` (`> 0.0`, default `1.0`).
    pub obs_weight: f32,
    /// Additive log-odds continuity boost `gain * (1 - dist / gate)` on matched non-stationary
    /// tracks (`>= 0.0`, default `1.50`).
    pub continuity_gain: f32,
    /// Base kinematic association gate radius as a fraction of `max(W, H)` in `(0.0, 1.0]`
    /// (default `0.06`).
    pub base_radius_frac: f32,
    /// Extra kinematic gate expansion per missed frame (`gap * gap_radius_frac * max(W, H)`) in
    /// `[0.0, 1.0]` (default `0.035`).
    pub gap_radius_frac: f32,
    /// Maximum consecutive missed frames a track coasts before retirement (default `4`).
    pub max_coast_frames: u32,
    /// Multiplicative log-odds decay applied to coasting tracks on missed frames in `[0.0, 1.0]`
    /// (default `0.70`).
    pub miss_decay: f32,
    /// Additive log-odds penalty subtracted from coasting tracks on missed frames (`>= 0.0`,
    /// default `0.50`).
    pub miss_penalty: f32,
    /// Velocity exponential moving average smoothing factor in `(0.0, 1.0]` (default `0.60`).
    pub velocity_ema: f32,
    /// Per-missed-frame multiplicative velocity damping factor in `[0.0, 1.0]` (default `0.85`).
    pub velocity_damping: f32,
    /// Minimum matched hits required to confirm a non-stationary track (`>= 1`, default `2`).
    pub min_confirm_hits: u32,
    /// Raw single-frame detection confidence in `[0.0, 1.0]` that immediately confirms a
    /// non-stationary track (default `0.72`).
    pub strong_confirm_score: f32,
    /// Log-odds penalty subtracted when emitting the score of an unconfirmed or stationary
    /// detection (`>= 0.0`, default `0.55`).
    pub tentative_penalty: f32,
    /// Stationary repeat radius as a fraction of `max(W, H)` in `[0.0, 0.5]` (default `0.006`,
    /// ~23 px on 4K).
    pub stationary_radius_frac: f32,
    /// Rolling window of past frame snapshots checked for stationary repeats (`0..=1024`,
    /// default `45`). Set `0` to disable stationary-distractor suppression.
    pub stationary_window: usize,
    /// Number of past-frame stationary repeats allowed without penalty (default `3`).
    pub stationary_grace: usize,
    /// Log-odds penalty applied per repeat beyond `stationary_grace` (`>= 0.0`, default `0.75`).
    pub stationary_penalty_per_repeat: f32,
    /// Upper bound on total stationary repeat log-odds penalty (`>= 0.0`, default `6.0`).
    pub stationary_penalty_cap: f32,
    /// Minimum raw detection score in `[0.0, 1.0]` required to record a point into stationary
    /// history or spawn a new track (default `0.12`).
    pub stationary_record_conf: f32,
    /// Optional area-fraction gate in `(0.0, 1.0]` (default `Some(0.01)`): only detections whose
    /// `box_area / (W * H) <= max_area_frac` accumulate or receive stationary penalties, exempting
    /// large stationary objects without hardcoding class names.
    pub stationary_max_area_frac: Option<f32>,
    /// Optional allow-list of class indices scored by the filter (`None` = all classes).
    /// Detections of non-target classes pass through untouched.
    pub target_classes: Option<Vec<u32>>,
    /// Symmetric clamp magnitude on internal track log-odds in `(0.0, 20.0]` (default `8.0`).
    pub log_odds_clamp: f32,
    /// Maximum number of concurrent active + coasting tracks (`>= 1`, default `64`).
    pub max_tracks: usize,
}

impl Default for TemporalConfidenceConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            prior_decay: 0.50,
            obs_weight: 1.0,
            continuity_gain: 1.50,
            base_radius_frac: 0.06,
            gap_radius_frac: 0.035,
            max_coast_frames: 4,
            miss_decay: 0.70,
            miss_penalty: 0.50,
            velocity_ema: 0.60,
            velocity_damping: 0.85,
            min_confirm_hits: 2,
            strong_confirm_score: 0.72,
            tentative_penalty: 0.55,
            stationary_radius_frac: 0.006,
            stationary_window: 45,
            stationary_grace: 3,
            stationary_penalty_per_repeat: 0.75,
            stationary_penalty_cap: 6.0,
            stationary_record_conf: 0.12,
            stationary_max_area_frac: Some(0.01),
            target_classes: None,
            log_odds_clamp: 8.0,
            max_tracks: 64,
        }
    }
}

impl TemporalConfidenceConfig {
    /// Recommended opt-in configuration (`enabled: true` with tuned causal streaming defaults).
    pub fn recommended() -> Self {
        Self { enabled: true, ..Self::default() }
    }

    builder_setters! {
        /// Enable or disable causal temporal confidence accumulation.
        with_enabled(enabled: bool);
        /// Set the prior log-odds carry factor in `[0.0, 1.0]`.
        with_prior_decay(prior_decay: f32);
        /// Set the multiplicative weight on observation log-odds (`> 0.0`).
        with_obs_weight(obs_weight: f32);
        /// Set the additive continuity boost (`>= 0.0`) on matched non-stationary tracks.
        with_continuity_gain(continuity_gain: f32);
        /// Set the base kinematic gate fraction in `(0.0, 1.0]`.
        with_base_radius_frac(base_radius_frac: f32);
        /// Set the per-missed-frame kinematic gate expansion fraction in `[0.0, 1.0]`.
        with_gap_radius_frac(gap_radius_frac: f32);
        /// Set the maximum consecutive missed frames a track coasts before retirement.
        with_max_coast_frames(max_coast_frames: u32);
        /// Set the coasting multiplicative log-odds decay in `[0.0, 1.0]`.
        with_miss_decay(miss_decay: f32);
        /// Set the coasting additive log-odds penalty (`>= 0.0`).
        with_miss_penalty(miss_penalty: f32);
        /// Set the velocity EMA smoothing factor in `(0.0, 1.0]`.
        with_velocity_ema(velocity_ema: f32);
        /// Set the per-missed-frame velocity damping factor in `[0.0, 1.0]`.
        with_velocity_damping(velocity_damping: f32);
        /// Set the minimum hit count (`>= 1`) required to confirm a non-stationary track.
        with_min_confirm_hits(min_confirm_hits: u32);
        /// Set the single-frame raw score threshold in `[0.0, 1.0]` for immediate confirmation.
        with_strong_confirm_score(strong_confirm_score: f32);
        /// Set the log-odds penalty (`>= 0.0`) subtracted on tentative/unconfirmed emissions.
        with_tentative_penalty(tentative_penalty: f32);
        /// Set the stationary repeat radius fraction of `max(W, H)` in `[0.0, 0.5]`.
        with_stationary_radius_frac(stationary_radius_frac: f32);
        /// Set the rolling stationary history length (`0..=1024`).
        with_stationary_window(stationary_window: usize);
        /// Set the stationary repeat grace count before penalties begin.
        with_stationary_grace(stationary_grace: usize);
        /// Set the stationary log-odds penalty per excess repeat (`>= 0.0`).
        with_stationary_penalty_per_repeat(stationary_penalty_per_repeat: f32);
        /// Set the maximum total stationary log-odds penalty (`>= 0.0`).
        with_stationary_penalty_cap(stationary_penalty_cap: f32);
        /// Set the minimum raw score in `[0.0, 1.0]` to record stationary history or spawn tracks.
        with_stationary_record_conf(stationary_record_conf: f32);
        /// Set the optional box area-fraction ceiling in `(0.0, 1.0]` for stationary suppression.
        with_stationary_max_area_frac(stationary_max_area_frac: Option<f32>);
        /// Set the optional class-ID filter (`None` = score all classes).
        with_target_classes(target_classes: Option<Vec<u32>>);
        /// Set the symmetric internal log-odds clamp in `(0.0, 20.0]`.
        with_log_odds_clamp(log_odds_clamp: f32);
        /// Set the maximum number of concurrent tracks (`>= 1`).
        with_max_tracks(max_tracks: usize);
    }

    /// Validate all configuration invariants (even when `enabled == false`).
    pub fn validate(&self) -> Result<()> {
        const CTX: &str = "TemporalConfidenceConfig";
        check_prob_f32(CTX, "prior_decay", self.prior_decay)?;
        check_pos_f32(CTX, "obs_weight", self.obs_weight)?;
        check_nonneg_f32(CTX, "continuity_gain", self.continuity_gain)?;
        check_unit_open_lo_f32(CTX, "base_radius_frac", self.base_radius_frac)?;
        check_prob_f32(CTX, "gap_radius_frac", self.gap_radius_frac)?;
        check_prob_f32(CTX, "miss_decay", self.miss_decay)?;
        check_nonneg_f32(CTX, "miss_penalty", self.miss_penalty)?;
        check_unit_open_lo_f32(CTX, "velocity_ema", self.velocity_ema)?;
        check_prob_f32(CTX, "velocity_damping", self.velocity_damping)?;
        ensure_omni!(
            self.min_confirm_hits >= 1,
            "{CTX}: min_confirm_hits must be >= 1, got {}",
            self.min_confirm_hits
        );
        check_prob_f32(CTX, "strong_confirm_score", self.strong_confirm_score)?;
        check_nonneg_f32(CTX, "tentative_penalty", self.tentative_penalty)?;
        ensure_omni!(
            self.stationary_radius_frac.is_finite() && (0.0..=0.5).contains(&self.stationary_radius_frac),
            "{CTX}: stationary_radius_frac must be finite and in [0.0, 0.5], got {}",
            self.stationary_radius_frac
        );
        ensure_omni!(
            self.stationary_window <= MAX_STATIONARY_WINDOW,
            "{CTX}: stationary_window ({}) exceeds maximum {MAX_STATIONARY_WINDOW}",
            self.stationary_window
        );
        check_nonneg_f32(CTX, "stationary_penalty_per_repeat", self.stationary_penalty_per_repeat)?;
        check_nonneg_f32(CTX, "stationary_penalty_cap", self.stationary_penalty_cap)?;
        check_prob_f32(CTX, "stationary_record_conf", self.stationary_record_conf)?;
        if let Some(max_area) = self.stationary_max_area_frac {
            check_unit_open_lo_f32(CTX, "stationary_max_area_frac", max_area)?;
        }
        ensure_omni!(
            self.log_odds_clamp.is_finite()
                && self.log_odds_clamp > 0.0
                && self.log_odds_clamp <= MAX_LOG_ODDS_CLAMP,
            "{CTX}: log_odds_clamp must be finite and in (0.0, {MAX_LOG_ODDS_CLAMP}], got {}",
            self.log_odds_clamp
        );
        check_ge1(CTX, "max_tracks", self.max_tracks)?;
        Ok(())
    }
}

/// Per-frame telemetry returned by [`TemporalConfidenceFilter::update`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConfidenceFilterStats {
    /// Total frames processed since creation or the last reset / resolution change.
    pub frames_seen: u64,
    /// Total detections supplied on the current frame.
    pub detections_in: usize,
    /// Number of eligible detections whose scores were updated by the filter.
    pub detections_scored: usize,
    /// Number of tracks matched to an eligible detection on the current frame.
    pub matched_tracks: usize,
    /// Number of confirmed tracks alive at the end of the current frame.
    pub confirmed_tracks: usize,
    /// Number of eligible detections that incurred a positive stationary-repeat penalty.
    pub stationary_penalized: usize,
    /// Total active + coasting tracks alive at the end of the current frame.
    pub active_tracks: usize,
}

/// Strictly causal 1-step-ahead center prediction for an active confirmed moving track.
///
/// Exposed by [`TemporalConfidenceFilter::active_predictions`] and
/// [`super::TemporalDetectEngine::temporal_confidence_predictions`] so downstream consumers
/// (such as adaptive motion-crop proposers) can place next-frame crops causally from state `<= t`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct PredictedTrackHint {
    /// Monotonic deterministic track identifier (`1, 2, ...`, reset on [`TemporalConfidenceFilter::reset`]).
    pub track_id: u64,
    /// Object class index matching [`Detection::class`].
    pub class_id: u32,
    /// Causal 1-step-ahead predicted center `[cx, cy]` in frame pixel coordinates.
    pub predicted_center_px: [f32; 2],
    /// Current filtered track confidence `sigmoid(log_odds)` in `[0.0, 1.0]`.
    pub confidence: f32,
    /// Whether this track has satisfied confirmation hysteresis.
    pub confirmed: bool,
    /// Consecutive missed frames (`0` when matched on the latest frame).
    pub missed_frames: u32,
}

#[derive(Clone, Debug)]
struct TrackState {
    track_id: u64,
    class: u32,
    pos: [f64; 2],
    vel: [f64; 2],
    log_odds: f64,
    hits: u32,
    gap: u32,
    confirmed: bool,
}

#[derive(Clone, Copy, Debug)]
struct AssocCandidate {
    track_idx: usize,
    det_idx: usize,
    dist: f64,
    gate: f64,
    norm_dist: f64,
    raw_score: f64,
    track_id: u64,
    bbox: [f32; 4],
}

/// Strictly causal Bayesian log-odds temporal confidence filter with kinematic association and
/// area-gated stationary-distractor suppression.
#[derive(Clone, Debug)]
pub struct TemporalConfidenceFilter {
    cfg: TemporalConfidenceConfig,
    dims: Option<[u32; 2]>,
    frames_seen: u64,
    next_track_id: u64,
    tracks: Vec<TrackState>,
    history: VecDeque<Vec<(u32, f64, f64)>>,
}

#[inline]
fn logit_clamped(p: f64) -> f64 {
    let clamped = p.clamp(LOGIT_EPS, 1.0 - LOGIT_EPS);
    (clamped / (1.0 - clamped)).ln()
}

#[inline]
fn sigmoid_f64(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let ex = x.exp();
        ex / (1.0 + ex)
    }
}

#[inline]
fn predict_track_center(track: &TrackState, velocity_damping: f64) -> [f64; 2] {
    let step = (track.gap as f64) + 1.0;
    let damp = if track.gap == 0 || velocity_damping == 1.0 {
        1.0
    } else if velocity_damping == 0.0 {
        0.0
    } else {
        velocity_damping.powi(track.gap.min(i32::MAX as u32) as i32)
    };
    let factor = step * damp;
    [track.pos[0] + track.vel[0] * factor, track.pos[1] + track.vel[1] * factor]
}

#[inline]
fn cmp_detections_desc(a: &Detection, b: &Detection) -> std::cmp::Ordering {
    b.score
        .total_cmp(&a.score)
        .then_with(|| a.class.cmp(&b.class))
        .then_with(|| a.bbox.x1.total_cmp(&b.bbox.x1))
        .then_with(|| a.bbox.y1.total_cmp(&b.bbox.y1))
        .then_with(|| a.bbox.x2.total_cmp(&b.bbox.x2))
        .then_with(|| a.bbox.y2.total_cmp(&b.bbox.y2))
}

fn validate_update_inputs(detections: &[Detection], frame_wh: [u32; 2]) -> Result<()> {
    const CTX: &str = "TemporalConfidenceFilter::update";
    ensure_omni!(
        frame_wh[0] > 0 && frame_wh[1] > 0,
        "{CTX}: frame_wh must be positive, got {}x{}",
        frame_wh[0],
        frame_wh[1]
    );
    for (idx, d) in detections.iter().enumerate() {
        ensure_omni!(
            d.score.is_finite() && (0.0..=1.0).contains(&d.score),
            "{CTX}: detection[{idx}] score must be finite in [0.0, 1.0], got {}",
            d.score
        );
        let b = d.bbox;
        ensure_omni!(
            b.x1.is_finite() && b.y1.is_finite() && b.x2.is_finite() && b.y2.is_finite(),
            "{CTX}: detection[{idx}] bbox contains non-finite coordinate: {b:?}"
        );
        ensure_omni!(b.x1 <= b.x2 && b.y1 <= b.y2, "{CTX}: detection[{idx}] bbox is inverted: {b:?}");
    }
    Ok(())
}

impl TemporalConfidenceFilter {
    /// Construct a validated [`TemporalConfidenceFilter`].
    pub fn new(cfg: TemporalConfidenceConfig) -> Result<Self> {
        cfg.validate()?;
        Ok(Self {
            cfg,
            dims: None,
            frames_seen: 0,
            next_track_id: 1,
            tracks: Vec::new(),
            history: VecDeque::new(),
        })
    }

    /// Borrow this filter's active configuration.
    #[inline]
    pub fn config(&self) -> &TemporalConfidenceConfig {
        &self.cfg
    }

    /// Reset all active tracks, stationary history, frame counters, and tracked resolution while
    /// retaining allocated container capacities.
    pub fn reset(&mut self) {
        self.tracks.clear();
        self.history.clear();
        self.frames_seen = 0;
        self.next_track_id = 1;
        self.dims = None;
    }

    /// Strictly causal 1-step-ahead predicted centers from current state `<= t` for all confirmed
    /// non-stationary tracks, sorted deterministically by descending `confidence`, then ascending
    /// `track_id`.
    pub fn active_predictions(&self) -> Vec<PredictedTrackHint> {
        if !self.cfg.enabled {
            return Vec::new();
        }
        let damp = f64::from(self.cfg.velocity_damping);
        let mut out: Vec<PredictedTrackHint> = self
            .tracks
            .iter()
            .filter(|k| k.confirmed)
            .map(|k| {
                let pred = predict_track_center(k, damp);
                PredictedTrackHint {
                    track_id: k.track_id,
                    class_id: k.class,
                    predicted_center_px: [pred[0] as f32, pred[1] as f32],
                    confidence: (sigmoid_f64(k.log_odds) as f32).clamp(0.0, 1.0),
                    confirmed: k.confirmed,
                    missed_frames: k.gap,
                }
            })
            .collect();
        out.sort_by(|a, b| b.confidence.total_cmp(&a.confidence).then_with(|| a.track_id.cmp(&b.track_id)));
        out
    }

    #[inline]
    fn is_target_class(&self, class_id: u32) -> bool {
        self.cfg.target_classes.as_ref().is_none_or(|cs| cs.contains(&class_id))
    }

    fn count_stationary_repeats(&self, class_id: u32, center: [f64; 2], stat_radius: f64) -> usize {
        let r2 = stat_radius * stat_radius;
        let mut count = 0usize;
        for snap in &self.history {
            let hit = snap.iter().any(|&(cls, px, py)| {
                if cls != class_id {
                    return false;
                }
                let dx = center[0] - px;
                let dy = center[1] - py;
                dx.abs() <= stat_radius && dy.abs() <= stat_radius && (dx * dx + dy * dy) <= r2
            });
            if hit {
                count += 1;
            }
        }
        count
    }

    /// Update temporal track and stationary-history state causally from `detections` on a frame of
    /// pixel dimensions `frame_wh = [width, height]`, rewriting eligible detection scores in place
    /// and re-sorting `detections` in deterministic descending-score order.
    ///
    /// Input validation is strictly atomic: non-positive `frame_wh`, non-finite / out-of-range
    /// scores, or non-finite / inverted boxes return `Err` without mutating `detections` or filter
    /// state. When `self.config().enabled == false`, returns immediately without mutating
    /// `detections`.
    pub fn update(
        &mut self,
        detections: &mut [Detection],
        frame_wh: [u32; 2],
    ) -> Result<ConfidenceFilterStats> {
        // 1. Atomic input validation before mutating any state or detection.
        validate_update_inputs(detections, frame_wh)?;

        // 2. Disabled pass-through: leave detections and state untouched.
        if !self.cfg.enabled {
            return Ok(ConfidenceFilterStats {
                frames_seen: self.frames_seen,
                detections_in: detections.len(),
                ..Default::default()
            });
        }

        // 3. Resolution change cleanly resets temporal state.
        if self.dims != Some(frame_wh) {
            self.reset();
            self.dims = Some(frame_wh);
        }

        let n_dets = detections.len();
        let n_tracks = self.tracks.len();
        let scale = f64::from(frame_wh[0].max(frame_wh[1]));
        let frame_area = f64::from(frame_wh[0]) * f64::from(frame_wh[1]);
        let stat_radius = f64::from(self.cfg.stationary_radius_frac) * scale;
        let damp = f64::from(self.cfg.velocity_damping);

        // 4. Snapshot raw inputs and compute causal track predictions from state <= t - 1.
        let mut raw_scores = Vec::with_capacity(n_dets);
        let mut centers = Vec::with_capacity(n_dets);
        let mut eligible = Vec::with_capacity(n_dets);
        let mut stationary_eligible = Vec::with_capacity(n_dets);
        let mut repeats = Vec::with_capacity(n_dets);
        let mut detections_scored = 0usize;

        for d in detections.iter() {
            let raw = f64::from(d.score);
            let cx = 0.5 * (f64::from(d.bbox.x1) + f64::from(d.bbox.x2));
            let cy = 0.5 * (f64::from(d.bbox.y1) + f64::from(d.bbox.y2));
            let is_elig = self.is_target_class(d.class);
            let box_area =
                (f64::from(d.bbox.x2) - f64::from(d.bbox.x1)) * (f64::from(d.bbox.y2) - f64::from(d.bbox.y1));
            let is_stat_elig = is_elig
                && self.cfg.stationary_window > 0
                && stat_radius > 0.0
                && self
                    .cfg
                    .stationary_max_area_frac
                    .is_none_or(|max_f| box_area / frame_area <= f64::from(max_f));
            let rep =
                if is_stat_elig { self.count_stationary_repeats(d.class, [cx, cy], stat_radius) } else { 0 };
            if is_elig {
                detections_scored += 1;
            }
            raw_scores.push(raw);
            centers.push([cx, cy]);
            eligible.push(is_elig);
            stationary_eligible.push(is_stat_elig);
            repeats.push(rep);
        }

        let pred_centers: Vec<[f64; 2]> = self.tracks.iter().map(|k| predict_track_center(k, damp)).collect();

        // 5. Deterministic greedy 1-to-1 kinematic association (strictly guarding against stationary
        //    distractors hijacking moving tracks).
        let max_assoc_repeats = self.cfg.stationary_grace.saturating_add(1);
        let base_r = f64::from(self.cfg.base_radius_frac);
        let gap_r = f64::from(self.cfg.gap_radius_frac);
        let mut cands: Vec<AssocCandidate> = Vec::new();
        for (ti, trk) in self.tracks.iter().enumerate() {
            let gate = (base_r + gap_r * f64::from(trk.gap)) * scale;
            let p_pred = pred_centers[ti];
            for (di, d) in detections.iter().enumerate() {
                if !eligible[di] || d.class != trk.class || repeats[di] > max_assoc_repeats {
                    continue;
                }
                let c = centers[di];
                let d_pred = (c[0] - p_pred[0]).hypot(c[1] - p_pred[1]);
                let d_pos = (c[0] - trk.pos[0]).hypot(c[1] - trk.pos[1]);
                let dist = d_pred.min(d_pos);
                if dist <= gate {
                    cands.push(AssocCandidate {
                        track_idx: ti,
                        det_idx: di,
                        dist,
                        gate,
                        norm_dist: dist / gate,
                        raw_score: raw_scores[di],
                        track_id: trk.track_id,
                        bbox: d.bbox.to_array(),
                    });
                }
            }
        }
        cands.sort_by(|a, b| {
            a.norm_dist
                .total_cmp(&b.norm_dist)
                .then_with(|| b.raw_score.total_cmp(&a.raw_score))
                .then_with(|| a.track_id.cmp(&b.track_id))
                .then_with(|| a.bbox[0].total_cmp(&b.bbox[0]))
                .then_with(|| a.bbox[1].total_cmp(&b.bbox[1]))
                .then_with(|| a.bbox[2].total_cmp(&b.bbox[2]))
                .then_with(|| a.bbox[3].total_cmp(&b.bbox[3]))
                .then_with(|| a.det_idx.cmp(&b.det_idx))
        });

        let mut track_match: Vec<Option<(usize, f64, f64)>> = vec![None; n_tracks];
        let mut det_matched = vec![false; n_dets];
        let mut matched_tracks = 0usize;
        for c in cands {
            if track_match[c.track_idx].is_none() && !det_matched[c.det_idx] {
                track_match[c.track_idx] = Some((c.det_idx, c.dist, c.gate));
                det_matched[c.det_idx] = true;
                matched_tracks += 1;
            }
        }

        // 6. Stationary-gated Bayesian log-odds + confirmation hysteresis updates (in f64).
        let obs_w = f64::from(self.cfg.obs_weight);
        let prior_decay = f64::from(self.cfg.prior_decay);
        let cont_gain = f64::from(self.cfg.continuity_gain);
        let miss_decay = f64::from(self.cfg.miss_decay);
        let miss_pen = f64::from(self.cfg.miss_penalty);
        let vel_ema = f64::from(self.cfg.velocity_ema);
        let strong_conf = f64::from(self.cfg.strong_confirm_score);
        let tent_pen = f64::from(self.cfg.tentative_penalty);
        let stat_pen_step = f64::from(self.cfg.stationary_penalty_per_repeat);
        let stat_pen_cap = f64::from(self.cfg.stationary_penalty_cap);
        let record_conf = f64::from(self.cfg.stationary_record_conf);
        let clamp = f64::from(self.cfg.log_odds_clamp);
        let grace = self.cfg.stationary_grace;

        let mut stationary_penalized = 0usize;
        let mut next_tracks: Vec<TrackState> = Vec::with_capacity(n_tracks + n_dets);

        for (ti, mut trk) in self.tracks.drain(..).enumerate() {
            if let Some((di, dist, gate)) = track_match[ti] {
                let raw = raw_scores[di];
                let obs_lo = obs_w * logit_clamped(raw);
                let excess = repeats[di].saturating_sub(grace);
                let stat_pen = (stat_pen_step * (excess as f64)).min(stat_pen_cap);
                let is_stationary = excess > 0;
                if stat_pen > 0.0 {
                    stationary_penalized += 1;
                }
                let carry = if is_stationary { 0.0 } else { prior_decay * trk.log_odds };
                let boost = if is_stationary { 0.0 } else { cont_gain * (1.0 - dist / gate).clamp(0.0, 1.0) };
                trk.log_odds = (carry + obs_lo + boost - stat_pen).clamp(-clamp, clamp);

                let dt = f64::from(trk.gap) + 1.0;
                let c = centers[di];
                let inst_vx = (c[0] - trk.pos[0]) / dt;
                let inst_vy = (c[1] - trk.pos[1]) / dt;
                trk.vel = [
                    vel_ema * inst_vx + (1.0 - vel_ema) * trk.vel[0],
                    vel_ema * inst_vy + (1.0 - vel_ema) * trk.vel[1],
                ];
                trk.pos = c;
                trk.hits = trk.hits.saturating_add(1);
                trk.gap = 0;

                if !is_stationary && (trk.hits >= self.cfg.min_confirm_hits || raw >= strong_conf) {
                    trk.confirmed = true;
                }
                let emit_lo = trk.log_odds - if trk.confirmed && !is_stationary { 0.0 } else { tent_pen };
                detections[di].score = (sigmoid_f64(emit_lo) as f32).clamp(0.0, 1.0);

                if !is_stationary {
                    next_tracks.push(trk);
                }
            } else {
                trk.gap = trk.gap.saturating_add(1);
                trk.log_odds = (miss_decay * trk.log_odds - miss_pen).clamp(-clamp, clamp);
                if trk.gap <= self.cfg.max_coast_frames {
                    next_tracks.push(trk);
                }
            }
        }

        // Score unmatched eligible detections and collect track-spawn candidates.
        let mut spawn_cands: Vec<(usize, f64, bool)> = Vec::new();
        for di in 0..n_dets {
            if !eligible[di] || det_matched[di] {
                continue;
            }
            let raw = raw_scores[di];
            let obs_lo = obs_w * logit_clamped(raw);
            let excess = repeats[di].saturating_sub(grace);
            let stat_pen = (stat_pen_step * (excess as f64)).min(stat_pen_cap);
            let is_stationary = excess > 0;
            if stat_pen > 0.0 {
                stationary_penalized += 1;
            }
            let init_lo = (obs_lo - stat_pen).clamp(-clamp, clamp);
            let confirmed = !is_stationary && raw >= strong_conf;
            let emit_lo = init_lo - if confirmed { 0.0 } else { tent_pen };
            detections[di].score = (sigmoid_f64(emit_lo) as f32).clamp(0.0, 1.0);

            if !is_stationary && raw >= record_conf {
                spawn_cands.push((di, init_lo, confirmed));
            }
        }

        // Spawn tracks in deterministic geometry + raw-score order so input permutations yield
        // identical track IDs and eviction outcomes.
        spawn_cands.sort_by(|&(ai, _, _), &(bi, _, _)| {
            let (a, b) = (&detections[ai], &detections[bi]);
            raw_scores[bi]
                .total_cmp(&raw_scores[ai])
                .then_with(|| a.class.cmp(&b.class))
                .then_with(|| a.bbox.x1.total_cmp(&b.bbox.x1))
                .then_with(|| a.bbox.y1.total_cmp(&b.bbox.y1))
                .then_with(|| a.bbox.x2.total_cmp(&b.bbox.x2))
                .then_with(|| a.bbox.y2.total_cmp(&b.bbox.y2))
                .then_with(|| ai.cmp(&bi))
        });
        for (di, init_lo, confirmed) in spawn_cands {
            let track_id = self.next_track_id;
            self.next_track_id = self.next_track_id.saturating_add(1);
            next_tracks.push(TrackState {
                track_id,
                class: detections[di].class,
                pos: centers[di],
                vel: [0.0, 0.0],
                log_odds: init_lo,
                hits: 1,
                gap: 0,
                confirmed,
            });
        }

        // Enforce max_tracks cap: evict oldest coasting / lowest log-odds tracks first with
        // deterministic tie-breaking on track_id.
        if next_tracks.len() > self.cfg.max_tracks {
            next_tracks.sort_by(|a, b| {
                a.gap
                    .cmp(&b.gap)
                    .then_with(|| b.log_odds.total_cmp(&a.log_odds))
                    .then_with(|| a.track_id.cmp(&b.track_id))
            });
            next_tracks.truncate(self.cfg.max_tracks);
        }
        next_tracks.sort_by_key(|k| k.track_id);
        self.tracks = next_tracks;

        let active_tracks = self.tracks.len();
        let confirmed_tracks = self.tracks.iter().filter(|k| k.confirmed).count();

        // 7. Commit stationary snapshot strictly AFTER scoring frame t, reusing popped buffer capacity.
        if self.cfg.stationary_window > 0 {
            let mut snap = if self.history.len() >= self.cfg.stationary_window {
                let mut recycled = self.history.pop_front().unwrap_or_default();
                recycled.clear();
                recycled
            } else {
                Vec::new()
            };
            while self.history.len() >= self.cfg.stationary_window {
                self.history.pop_front();
            }
            for di in 0..n_dets {
                if stationary_eligible[di] && raw_scores[di] >= record_conf {
                    let c = centers[di];
                    snap.push((detections[di].class, c[0], c[1]));
                }
            }
            self.history.push_back(snap);
        }

        // 8. Re-sort detections in deterministic descending-score order and advance frame counter.
        detections.sort_by(cmp_detections_desc);
        self.frames_seen = self.frames_seen.saturating_add(1);

        Ok(ConfidenceFilterStats {
            frames_seen: self.frames_seen,
            detections_in: n_dets,
            detections_scored,
            matched_tracks,
            confirmed_tracks,
            stationary_penalized,
            active_tracks,
        })
    }
}

#[cfg(test)]
mod tests;
