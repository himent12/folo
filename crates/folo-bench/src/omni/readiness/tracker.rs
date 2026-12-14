//! Deterministic Constant-Velocity Kalman + Greedy IoU Detector+Tracker baseline
//! ([`DetectorKalmanTrackerEntry`]) for head-to-head real-world readiness comparison.
//!
//! Uses a decoupled 4x(2x2) constant-velocity Kalman filter (`(cx, vx)`, `(cy, vy)`, `(w, vw)`, `(h, vh)`)
//! in pure IEEE 754 arithmetic (zero `libm`) paired with class-aware greedy IoU association.

use folo_data::Image;
use folo_data::world::Action;
use folo_vision::{Detection, Xyxy};

use crate::omni::{OmniEntry, OmniStepOut, Result, StatelessOracleVisionEntry};
use crate::world::WorldRolloutContext;

/// Hyperparameters for [`DetectorKalmanTrackerEntry`]'s constant-velocity Kalman tracker.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KalmanTrackerConfig {
    /// Minimum IoU required for same-class greedy track-to-detection matching.
    pub iou_threshold: f32,
    /// Maximum consecutive missed frames before an unmatched track is pruned.
    pub max_age: u32,
    /// Per-missed-frame multiplicative confidence decay applied while coasting through occlusion.
    pub score_decay: f32,
    /// Velocity damping factor applied to box width/height (`vw`, `vh`) during prediction so box
    /// dimensions stay stable across long occlusion spans.
    pub size_vel_damping: f64,
    /// Process noise variance on position/size.
    pub pos_q: f64,
    /// Process noise variance on velocity.
    pub vel_q: f64,
    /// Measurement noise variance on detected box coordinates.
    pub meas_r: f64,
}

impl Default for KalmanTrackerConfig {
    fn default() -> Self {
        Self {
            iou_threshold: 0.10,
            max_age: 20,
            score_decay: 0.97,
            size_vel_damping: 0.75,
            pos_q: 0.25,
            vel_q: 0.10,
            meas_r: 0.25,
        }
    }
}

impl KalmanTrackerConfig {
    /// Returns a validated/sanitized copy so non-finite or out-of-range hyperparameters can never
    /// produce NaN states or negative variances.
    pub fn sanitized(self) -> Self {
        let d = Self::default();
        let finite_clamp = |v: f32, lo: f32, hi: f32, fallback: f32| {
            if v.is_finite() { v.clamp(lo, hi) } else { fallback }
        };
        let finite_clamp_f64 = |v: f64, lo: f64, hi: f64, fallback: f64| {
            if v.is_finite() { v.clamp(lo, hi) } else { fallback }
        };
        let finite_min = |v: f64, lo: f64, fallback: f64| if v.is_finite() { v.max(lo) } else { fallback };
        Self {
            iou_threshold: finite_clamp(self.iou_threshold, 0.0, 1.0, d.iou_threshold),
            max_age: self.max_age,
            score_decay: finite_clamp(self.score_decay, 0.0, 1.0, d.score_decay),
            size_vel_damping: finite_clamp_f64(self.size_vel_damping, 0.0, 1.0, d.size_vel_damping),
            pos_q: finite_min(self.pos_q, 0.0, d.pos_q),
            vel_q: finite_min(self.vel_q, 0.0, d.vel_q),
            meas_r: finite_min(self.meas_r, 1e-9, d.meas_r),
        }
    }
}

/// 1D constant-velocity Kalman filter state `(pos, vel)` with symmetric 2x2 covariance `[[p00, p01], [p01, p11]]`.
#[derive(Clone, Copy, Debug)]
struct KalmanAxis {
    x: f64,
    v: f64,
    p00: f64,
    p01: f64,
    p11: f64,
}

impl KalmanAxis {
    fn new(initial: f64) -> Self {
        // High initial velocity variance so the second observation snaps velocity rapidly to (z1 - z0).
        Self { x: initial, v: 0.0, p00: 1.0, p01: 0.0, p11: 10.0 }
    }

    #[inline]
    fn predict(&mut self, vel_damping: f64, pos_q: f64, vel_q: f64) {
        let d = vel_damping;
        self.v *= d;
        self.x += self.v;
        // Exact damped transition `F = [[1, d], [0, d]]`: `F P F^T + Q`.
        let p00 = self.p00 + 2.0 * d * self.p01 + d * d * self.p11 + pos_q;
        let p01 = d * self.p01 + d * d * self.p11;
        let p11 = d * d * self.p11 + vel_q;
        self.p00 = p00;
        self.p01 = p01;
        self.p11 = p11;
    }

    #[inline]
    fn update(&mut self, meas: f64, meas_r: f64) {
        let innov = meas - self.x;
        let s = (self.p00 + meas_r).max(1e-9);
        let k0 = self.p00 / s;
        let k1 = self.p01 / s;
        self.x += k0 * innov;
        self.v += k1 * innov;
        let p00_old = self.p00;
        let p01_old = self.p01;
        self.p00 = ((1.0 - k0) * p00_old).max(1e-9);
        self.p01 = (1.0 - k0) * p01_old;
        self.p11 = (self.p11 - k1 * p01_old).max(1e-9);
    }
}

#[derive(Clone, Debug)]
struct KalmanTrack {
    id: u64,
    class: u32,
    score: f32,
    time_since_update: u32,
    cx: KalmanAxis,
    cy: KalmanAxis,
    w: KalmanAxis,
    h: KalmanAxis,
}

impl KalmanTrack {
    fn from_detection(id: u64, det: &Detection) -> Self {
        let c = det.bbox.to_cxcywh();
        Self {
            id,
            class: det.class,
            score: det.score.clamp(0.0, 1.0),
            time_since_update: 0,
            cx: KalmanAxis::new(c.cx as f64),
            cy: KalmanAxis::new(c.cy as f64),
            w: KalmanAxis::new((c.w as f64).max(1.0)),
            h: KalmanAxis::new((c.h as f64).max(1.0)),
        }
    }

    fn predict(&mut self, cfg: &KalmanTrackerConfig, frame_size: [u32; 2]) {
        self.cx.predict(1.0, cfg.pos_q, cfg.vel_q);
        self.cy.predict(1.0, cfg.pos_q, cfg.vel_q);
        self.w.predict(cfg.size_vel_damping, cfg.pos_q * 0.25, cfg.vel_q * 0.25);
        self.h.predict(cfg.size_vel_damping, cfg.pos_q * 0.25, cfg.vel_q * 0.25);
        let (wf, hf) = (frame_size[0] as f64, frame_size[1] as f64);
        let max_w = wf.max(1.0);
        let max_h = hf.max(1.0);
        self.w.x = if self.w.x.is_finite() { self.w.x.clamp(1.0, max_w) } else { 1.0 };
        self.h.x = if self.h.x.is_finite() { self.h.x.clamp(1.0, max_h) } else { 1.0 };
        // Keep predicted centers within frame boundaries while coasting.
        let half_w = self.w.x * 0.5;
        let half_h = self.h.x * 0.5;
        if wf > 0.0 && self.cx.x.is_finite() {
            let lo = half_w.min(wf);
            let hi = (wf - half_w).max(0.0);
            self.cx.x = if lo <= hi { self.cx.x.clamp(lo, hi) } else { wf * 0.5 };
        }
        if hf > 0.0 && self.cy.x.is_finite() {
            let lo = half_h.min(hf);
            let hi = (hf - half_h).max(0.0);
            self.cy.x = if lo <= hi { self.cy.x.clamp(lo, hi) } else { hf * 0.5 };
        }
        self.time_since_update = self.time_since_update.saturating_add(1);
    }

    fn update(&mut self, det: &Detection, cfg: &KalmanTrackerConfig) {
        let c = det.bbox.to_cxcywh();
        self.cx.update(c.cx as f64, cfg.meas_r);
        self.cy.update(c.cy as f64, cfg.meas_r);
        self.w.update((c.w as f64).max(1.0), cfg.meas_r);
        self.h.update((c.h as f64).max(1.0), cfg.meas_r);
        self.score = det.score.clamp(0.0, 1.0);
        self.time_since_update = 0;
    }

    fn to_detection(&self, frame_size: [u32; 2], score_decay: f32) -> Option<Detection> {
        let (wf, hf) = (frame_size[0] as f32, frame_size[1] as f32);
        let (cx, cy, w, h) = (self.cx.x as f32, self.cy.x as f32, self.w.x as f32, self.h.x as f32);
        if !(cx.is_finite() && cy.is_finite() && w.is_finite() && h.is_finite() && self.score.is_finite()) {
            return None;
        }
        let x1 = (cx - w * 0.5).clamp(0.0, wf);
        let y1 = (cy - h * 0.5).clamp(0.0, hf);
        let x2 = (cx + w * 0.5).clamp(0.0, wf);
        let y2 = (cy + h * 0.5).clamp(0.0, hf);
        if !(x2 > x1 && y2 > y1) {
            return None;
        }
        let mut score = self.score;
        for _ in 0..self.time_since_update {
            score *= score_decay;
        }
        Some(Detection { bbox: Xyxy::new(x1, y1, x2, y2), score: score.clamp(0.0, 1.0), class: self.class })
    }
}

#[inline]
fn box_is_finite(b: Xyxy) -> bool {
    b.x1.is_finite() && b.y1.is_finite() && b.x2.is_finite() && b.y2.is_finite()
}

#[inline]
fn box_iou(a: Xyxy, b: Xyxy) -> f32 {
    if !(box_is_finite(a) && box_is_finite(b)) {
        return 0.0;
    }
    let ix1 = a.x1.max(b.x1);
    let iy1 = a.y1.max(b.y1);
    let ix2 = a.x2.min(b.x2);
    let iy2 = a.y2.min(b.y2);
    let iw = (ix2 - ix1).max(0.0);
    let ih = (iy2 - iy1).max(0.0);
    let inter = iw * ih;
    if inter <= 0.0 {
        return 0.0;
    }
    let union = a.area() + b.area() - inter;
    if union > 0.0 && union.is_finite() { inter / union } else { 0.0 }
}

/// Deterministic Constant-Velocity Kalman + Greedy IoU Detector+Tracker baseline implementing [`OmniEntry`].
///
/// Wraps any single-frame detector (default [`StatelessOracleVisionEntry`]) so every Omni model can be
/// graded head-to-head against a practical detector+tracker baseline across sustained occlusions, passive
/// tracking, and scene cuts.
pub struct DetectorKalmanTrackerEntry {
    name: String,
    detector: Box<dyn OmniEntry>,
    config: KalmanTrackerConfig,
    tracks: Vec<KalmanTrack>,
    next_track_id: u64,
    frame_size: [u32; 2],
}

impl Default for DetectorKalmanTrackerEntry {
    fn default() -> Self {
        Self::new()
    }
}

impl DetectorKalmanTrackerEntry {
    /// Creates a detector+tracker baseline named `"detector-kalman-tracker"` wrapping
    /// [`StatelessOracleVisionEntry`].
    pub fn new() -> Self {
        Self::named("detector-kalman-tracker")
    }

    /// Creates a detector+tracker baseline with a custom display name wrapping [`StatelessOracleVisionEntry`].
    pub fn named(name: impl Into<String>) -> Self {
        Self::wrapping(name, Box::new(StatelessOracleVisionEntry::new()))
    }

    /// Wraps any [`OmniEntry`] detector inside the constant-velocity Kalman + greedy IoU tracker.
    pub fn wrapping(name: impl Into<String>, detector: Box<dyn OmniEntry>) -> Self {
        Self {
            name: name.into(),
            detector,
            config: KalmanTrackerConfig::default(),
            tracks: Vec::new(),
            next_track_id: 0,
            frame_size: [64, 64],
        }
    }

    /// Replaces the tracker hyperparameters (sanitizing non-finite or out-of-range fields).
    pub fn with_config(mut self, config: KalmanTrackerConfig) -> Self {
        self.config = config.sanitized();
        self
    }

    fn sanitize_input(det: &Detection, frame_size: [u32; 2]) -> Option<Detection> {
        if !(box_is_finite(det.bbox) && det.score.is_finite()) {
            return None;
        }
        let bbox = det.bbox.clip(frame_size[0] as f32, frame_size[1] as f32);
        if !(box_is_finite(bbox) && bbox.x2 > bbox.x1 && bbox.y2 > bbox.y1) {
            return None;
        }
        Some(Detection { bbox, score: det.score.clamp(0.0, 1.0), class: det.class })
    }

    fn step_tracks(&mut self, dets: &[Detection]) -> Vec<Detection> {
        let frame_size = self.frame_size;
        let dets: Vec<Detection> = dets.iter().filter_map(|d| Self::sanitize_input(d, frame_size)).collect();
        for track in &mut self.tracks {
            track.predict(&self.config, frame_size);
        }

        // Collect all valid same-class (iou, track_idx, det_idx) pairs and match greedily in deterministic order.
        let mut pairs: Vec<(f32, usize, usize)> = Vec::new();
        for (ti, track) in self.tracks.iter().enumerate() {
            let Some(pred_det) = track.to_detection(frame_size, 1.0) else {
                continue;
            };
            for (di, det) in dets.iter().enumerate() {
                if det.class != track.class {
                    continue;
                }
                let iou = box_iou(pred_det.bbox, det.bbox);
                if iou >= self.config.iou_threshold {
                    pairs.push((iou, ti, di));
                }
            }
        }
        pairs.sort_by(|a, b| {
            b.0.total_cmp(&a.0)
                .then_with(|| self.tracks[a.1].id.cmp(&self.tracks[b.1].id))
                .then_with(|| a.2.cmp(&b.2))
        });

        let mut matched_tracks = vec![false; self.tracks.len()];
        let mut matched_dets = vec![false; dets.len()];
        for &(_, ti, di) in &pairs {
            if !matched_tracks[ti] && !matched_dets[di] {
                matched_tracks[ti] = true;
                matched_dets[di] = true;
                self.tracks[ti].update(&dets[di], &self.config);
            }
        }

        // Spawn new tracks for unmatched valid detections.
        for (di, det) in dets.iter().enumerate() {
            if !matched_dets[di]
                && det.bbox.x2 > det.bbox.x1
                && det.bbox.y2 > det.bbox.y1
                && det.score.is_finite()
            {
                let id = self.next_track_id;
                self.next_track_id = self.next_track_id.wrapping_add(1);
                self.tracks.push(KalmanTrack::from_detection(id, det));
            }
        }

        // Prune stale tracks beyond `max_age`.
        let max_age = self.config.max_age;
        self.tracks.retain(|t| t.time_since_update <= max_age);

        self.emit_tracks()
    }

    fn predict_only(&mut self) -> Vec<Detection> {
        let frame_size = self.frame_size;
        for track in &mut self.tracks {
            track.predict(&self.config, frame_size);
        }
        let max_age = self.config.max_age;
        self.tracks.retain(|t| t.time_since_update <= max_age);
        self.emit_tracks()
    }

    fn emit_tracks(&self) -> Vec<Detection> {
        let mut out: Vec<(u64, Detection)> = self
            .tracks
            .iter()
            .filter_map(|t| t.to_detection(self.frame_size, self.config.score_decay).map(|d| (t.id, d)))
            .collect();
        out.sort_by(|a, b| b.1.score.total_cmp(&a.1.score).then_with(|| a.0.cmp(&b.0)));
        out.into_iter().map(|(_, d)| d).collect()
    }
}

impl OmniEntry for DetectorKalmanTrackerEntry {
    fn name(&self) -> &str {
        &self.name
    }

    fn detect_static(&mut self, frame: &Image) -> Result<(Vec<Detection>, f64)> {
        self.detector.detect_static(frame)
    }

    fn reset(&mut self, ctx: &WorldRolloutContext) -> Result<()> {
        self.detector.reset(ctx)?;
        self.tracks.clear();
        self.next_track_id = 0;
        self.frame_size = ctx.env_config.resolution;
        // Prime constant-velocity tracks across the clean warmup context frames.
        for frame in &ctx.context_frames {
            self.frame_size = [frame.width, frame.height];
            let (dets, _) = self.detector.detect_static(frame)?;
            let _ = self.step_tracks(&dets);
        }
        Ok(())
    }

    fn step_observe(
        &mut self,
        observed_frame: &Image,
        prev_action: Option<&Action>,
    ) -> Result<Vec<Detection>> {
        self.frame_size = [observed_frame.width, observed_frame.height];
        let dets = self.detector.step_observe(observed_frame, prev_action)?;
        Ok(self.step_tracks(&dets))
    }

    fn step_rollout(&mut self, _action: &Action) -> Result<OmniStepOut> {
        let anticipated = self.predict_only();
        Ok(OmniStepOut {
            frame: None,
            detections: Vec::new(),
            anticipated_detections: anticipated,
            reward: None,
            done: None,
            predicted_action: None,
            step_ms: 0.05,
        })
    }

    fn fork(&self) -> Option<Box<dyn OmniEntry>> {
        self.detector.fork().map(|detector| {
            Box::new(Self {
                name: self.name.clone(),
                detector,
                config: self.config,
                tracks: self.tracks.clone(),
                next_track_id: self.next_track_id,
                frame_size: self.frame_size,
            }) as Box<dyn OmniEntry>
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kalman_axis_predict_propagates_damped_covariance_exactly() {
        let mut ax = KalmanAxis { x: 10.0, v: 4.0, p00: 2.0, p01: 0.5, p11: 3.0 };
        let (d, q0, q1) = (0.75, 0.25, 0.10);
        ax.predict(d, q0, q1);
        assert!((ax.v - 3.0).abs() < 1e-12);
        assert!((ax.x - 13.0).abs() < 1e-12);
        let exp_p00 = 2.0 + 2.0 * d * 0.5 + d * d * 3.0 + q0;
        let exp_p01 = d * 0.5 + d * d * 3.0;
        let exp_p11 = d * d * 3.0 + q1;
        assert!((ax.p00 - exp_p00).abs() < 1e-12);
        assert!((ax.p01 - exp_p01).abs() < 1e-12);
        assert!((ax.p11 - exp_p11).abs() < 1e-12);
    }

    #[test]
    fn box_iou_and_sanitizer_reject_non_finite_and_inverted_boxes() {
        let ok = Xyxy::new(5.0, 5.0, 25.0, 25.0);
        assert_eq!(box_iou(ok, Xyxy::new(f32::NAN, 10.0, 20.0, 20.0)), 0.0);
        assert_eq!(box_iou(ok, Xyxy::new(5.0, 5.0, f32::INFINITY, 25.0)), 0.0);
        assert!(
            DetectorKalmanTrackerEntry::sanitize_input(
                &Detection { bbox: ok, score: f32::NAN, class: 0 },
                [64, 64],
            )
            .is_none()
        );
        assert!(
            DetectorKalmanTrackerEntry::sanitize_input(
                &Detection { bbox: Xyxy::new(20.0, 20.0, 10.0, 10.0), score: 0.9, class: 0 },
                [64, 64],
            )
            .is_none()
        );
    }
}
