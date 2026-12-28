//! Deterministic Constant-Velocity Kalman + Greedy IoU Detector+Tracker baseline
//! ([`DetectorKalmanTrackerEntry`]) for head-to-head real-world readiness comparison.
//!
//! Uses a decoupled 4x(2x2) constant-velocity Kalman filter (`(cx, vx)`, `(cy, vy)`, `(w, vw)`, `(h, vh)`)
//! in pure IEEE 754 arithmetic (zero `libm`) paired with class-aware greedy IoU association.

use folo_data::Image;
use folo_data::world::Action;
use folo_vision::{Detection, Xyxy};

use crate::omni::eval::{box_iou_f32 as box_iou, clip_box, greedy_match_1to1};
use crate::omni::{OmniEntry, OmniStepOut, Result, StatelessOracleVisionEntry};
use crate::world::WorldRolloutContext;

crate::bench_structs! {
    /// Hyperparameters for [`DetectorKalmanTrackerEntry`]'s constant-velocity Kalman tracker.
    @plain [Copy] KalmanTrackerConfig {
        pub iou_threshold: f32 => "Minimum IoU required for same-class greedy track-to-detection matching.", pub max_age: u32 => "Maximum consecutive missed frames before an unmatched track is pruned.",
        pub score_decay: f32 => "Per-missed-frame multiplicative confidence decay applied while coasting through occlusion.",
        pub size_vel_damping: f64 => "Velocity damping factor applied to box width/height (`vw`, `vh`) during prediction so box dimensions stay stable across long occlusion spans.",
        pub pos_q: f64 => "Process noise variance on position/size.", pub vel_q: f64 => "Process noise variance on velocity.",
        pub meas_r: f64 => "Measurement noise variance on detected box coordinates.",
    }
}

crate::impl_default!(KalmanTrackerConfig {
    iou_threshold: 0.10,
    max_age: 20,
    score_decay: 0.97,
    size_vel_damping: 0.75,
    pos_q: 0.25,
    vel_q: 0.10,
    meas_r: 0.25,
});

impl KalmanTrackerConfig {
    /// Returns a validated/sanitized copy so non-finite or out-of-range hyperparameters can never
    /// produce NaN states or negative variances.
    pub fn sanitized(self) -> Self {
        let d = Self::default();
        let clamp = |v: f64, lo: f64, hi: f64, fb: f64| if v.is_finite() { v.clamp(lo, hi) } else { fb };
        Self {
            iou_threshold: clamp(self.iou_threshold as f64, 0.0, 1.0, d.iou_threshold as f64) as f32,
            max_age: self.max_age,
            score_decay: clamp(self.score_decay as f64, 0.0, 1.0, d.score_decay as f64) as f32,
            size_vel_damping: clamp(self.size_vel_damping, 0.0, 1.0, d.size_vel_damping),
            pos_q: clamp(self.pos_q, 0.0, f64::MAX, d.pos_q),
            vel_q: clamp(self.vel_q, 0.0, f64::MAX, d.vel_q),
            meas_r: clamp(self.meas_r, 1e-9, f64::MAX, d.meas_r),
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
    fn predict(&mut self, d: f64, pos_q: f64, vel_q: f64) {
        self.v *= d;
        self.x += self.v;
        // Exact damped transition `F = [[1, d], [0, d]]`: `F P F^T + Q`.
        let (p00, p01, p11) = (self.p00, self.p01, self.p11);
        (self.p00, self.p01, self.p11) =
            (p00 + 2.0 * d * p01 + d * d * p11 + pos_q, d * p01 + d * d * p11, d * d * p11 + vel_q);
    }

    #[inline]
    fn update(&mut self, meas: f64, meas_r: f64) {
        let (innov, s) = (meas - self.x, (self.p00 + meas_r).max(1e-9));
        let (k0, k1, p00_old, p01_old) = (self.p00 / s, self.p01 / s, self.p00, self.p01);
        (self.x, self.v) = (self.x + k0 * innov, self.v + k1 * innov);
        (self.p00, self.p01, self.p11) =
            (((1.0 - k0) * p00_old).max(1e-9), (1.0 - k0) * p01_old, (self.p11 - k1 * p01_old).max(1e-9));
    }
}

#[derive(Clone, Debug)]
struct KalmanTrack {
    id: u64,
    class: u32,
    score: f32,
    time_since_update: u32,
    /// `[cx, cy, w, h]` decoupled constant-velocity Kalman axes.
    axes: [KalmanAxis; 4],
}

impl KalmanTrack {
    fn cxcywh(det: &Detection) -> [f64; 4] {
        let c = det.bbox.to_cxcywh();
        [c.cx as f64, c.cy as f64, (c.w as f64).max(1.0), (c.h as f64).max(1.0)]
    }

    fn from_detection(id: u64, det: &Detection) -> Self {
        Self {
            id,
            class: det.class,
            score: det.score.clamp(0.0, 1.0),
            time_since_update: 0,
            axes: Self::cxcywh(det).map(KalmanAxis::new),
        }
    }

    fn predict(&mut self, cfg: &KalmanTrackerConfig, frame_size: [u32; 2]) {
        for (i, ax) in self.axes.iter_mut().enumerate() {
            let (d, q) = if i < 2 { (1.0, 1.0) } else { (cfg.size_vel_damping, 0.25) };
            ax.predict(d, cfg.pos_q * q, cfg.vel_q * q);
        }
        let bounds = frame_size.map(f64::from);
        for d in 0..2 {
            let b = bounds[d];
            let sz = &mut self.axes[2 + d].x;
            *sz = if sz.is_finite() { sz.clamp(1.0, b.max(1.0)) } else { 1.0 };
            let (half, pos) = (*sz * 0.5, &mut self.axes[d].x);
            if b > 0.0 && pos.is_finite() {
                let (lo, hi) = (half.min(b), (b - half).max(0.0));
                *pos = if lo <= hi { pos.clamp(lo, hi) } else { b * 0.5 };
            }
        }
        self.time_since_update = self.time_since_update.saturating_add(1);
    }

    fn update(&mut self, det: &Detection, cfg: &KalmanTrackerConfig) {
        self.axes.iter_mut().zip(Self::cxcywh(det)).for_each(|(ax, m)| ax.update(m, cfg.meas_r));
        (self.score, self.time_since_update) = (det.score.clamp(0.0, 1.0), 0);
    }

    fn to_detection(&self, frame_size: [u32; 2], score_decay: f32) -> Option<Detection> {
        let (wf, hf) = (frame_size[0] as f32, frame_size[1] as f32);
        let [cx, cy, w, h] = self.axes.map(|a| a.x as f32);
        if ![cx, cy, w, h, self.score].into_iter().all(f32::is_finite) {
            return None;
        }
        let (x1, y1) = ((cx - w * 0.5).clamp(0.0, wf), (cy - h * 0.5).clamp(0.0, hf));
        let (x2, y2) = ((cx + w * 0.5).clamp(0.0, wf), (cy + h * 0.5).clamp(0.0, hf));
        if !(x2 > x1 && y2 > y1) {
            return None;
        }
        let score = (0..self.time_since_update).fold(self.score, |s, _| s * score_decay).clamp(0.0, 1.0);
        Some(Detection { bbox: Xyxy::new(x1, y1, x2, y2), score, class: self.class })
    }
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

crate::impl_named_default!(
    DetectorKalmanTrackerEntry,
    "detector-kalman-tracker",
    "Creates a detector+tracker baseline named `\"detector-kalman-tracker\"` wrapping [`StatelessOracleVisionEntry`].",
    "Creates a detector+tracker baseline with a custom display name wrapping [`StatelessOracleVisionEntry`].",
    |name| Self::wrapping(name, Box::new(StatelessOracleVisionEntry::new()))
);

impl DetectorKalmanTrackerEntry {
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
        if !det.score.is_finite() {
            return None;
        }
        Some(Detection {
            bbox: clip_box(det.bbox, frame_size)?,
            score: det.score.clamp(0.0, 1.0),
            class: det.class,
        })
    }

    fn step_tracks(&mut self, dets: &[Detection]) -> Vec<Detection> {
        let frame_size = self.frame_size;
        let dets: Vec<Detection> = dets.iter().filter_map(|d| Self::sanitize_input(d, frame_size)).collect();
        self.tracks.iter_mut().for_each(|t| t.predict(&self.config, frame_size));

        if !dets.is_empty() {
            let mut pairs: Vec<(f32, usize, usize)> = Vec::new();
            for (ti, track) in self.tracks.iter().enumerate() {
                let Some(pred_det) = track.to_detection(frame_size, 1.0) else { continue };
                for (di, det) in dets.iter().enumerate().filter(|(_, d)| d.class == track.class) {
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
            let (_, matched_dets) = greedy_match_1to1(
                self.tracks.len(),
                dets.len(),
                &pairs,
                |&(_, ti, di)| (ti, di),
                |&(_, ti, di)| self.tracks[ti].update(&dets[di], &self.config),
            );
            for (det, matched) in dets.iter().zip(matched_dets) {
                if !matched {
                    let id = self.next_track_id;
                    self.next_track_id = self.next_track_id.wrapping_add(1);
                    self.tracks.push(KalmanTrack::from_detection(id, det));
                }
            }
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
        Ok(OmniStepOut::boxes_only(self.step_tracks(&[]), 0.05))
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
        let (exp_p00, exp_p01, exp_p11) =
            (2.0 + 2.0 * d * 0.5 + d * d * 3.0 + q0, d * 0.5 + d * d * 3.0, d * d * 3.0 + q1);
        for (got, want) in
            [(ax.v, 3.0), (ax.x, 13.0), (ax.p00, exp_p00), (ax.p01, exp_p01), (ax.p11, exp_p11)]
        {
            assert!((got - want).abs() < 1e-12);
        }
    }

    #[test]
    fn box_iou_and_sanitizer_reject_non_finite_and_inverted_boxes() {
        let ok = Xyxy::new(5.0, 5.0, 25.0, 25.0);
        assert_eq!(
            (
                box_iou(ok, Xyxy::new(f32::NAN, 10.0, 20.0, 20.0)),
                box_iou(ok, Xyxy::new(5.0, 5.0, f32::INFINITY, 25.0))
            ),
            (0.0, 0.0)
        );
        for det in [
            Detection { bbox: ok, score: f32::NAN, class: 0 },
            Detection { bbox: Xyxy::new(20.0, 20.0, 10.0, 10.0), score: 0.9, class: 0 },
        ] {
            assert!(DetectorKalmanTrackerEntry::sanitize_input(&det, [64, 64]).is_none());
        }
    }
}
