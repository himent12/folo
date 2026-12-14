//! First-class `Detector + ByteTracker` baseline ([`DetectorTrackerOmniEntry`],
//! [`OracleDetectorTrackerEntry`]) and honest zero-`libm` head-to-head comparison evaluator
//! ([`evaluate_tracker_comparison`]) against unified Vision-World models.

mod compare;

use std::sync::Arc;

use folo_data::Image;
use folo_data::world::Action;
use folo_vision::boxes::Xyxy;
use folo_vision::track::{ByteTracker, TrackConfig, TrackedDetection};
use folo_vision::{Detection, Predictor};

use super::entries::OracleVisionCore;
use super::{OmniBenchError, OmniEntry, OmniStepOut, Result};
use crate::world::WorldRolloutContext;

pub(super) use compare::assign_gt_ids;
pub use compare::{
    ForecastSplitMetrics, NONLINEAR_EVENT_MASK, TrackerComparisonDelta, TrackerComparisonReport,
    TrackerComparisonSide, TrackingIdentityMetrics, evaluate_tracker_comparison,
};

/// Default maximum consecutive missed frames a coasting track is emitted by
/// [`DetectorTrackerOmniEntry`] and [`OracleDetectorTrackerEntry`].
pub const DEFAULT_TRACKER_COAST_MAX_AGE: u32 = 8;

/// Single-frame stateless object detector plugged into [`DetectorTrackerOmniEntry`].
pub trait StaticFrameDetector {
    /// Detect objects in one RGB frame, returning `(detections, latency_ms)`.
    fn detect(&mut self, frame: &Image) -> Result<(Vec<Detection>, f64)>;

    /// Optional O(1) clone/fork for counterfactual rollout branching.
    fn fork_detector(&self) -> Option<Box<dyn StaticFrameDetector>> {
        None
    }
}

impl StaticFrameDetector for Box<dyn StaticFrameDetector> {
    fn detect(&mut self, frame: &Image) -> Result<(Vec<Detection>, f64)> {
        (**self).detect(frame)
    }

    fn fork_detector(&self) -> Option<Box<dyn StaticFrameDetector>> {
        (**self).fork_detector()
    }
}

/// [`StaticFrameDetector`] adapter wrapping a fused [`folo_vision::Predictor`].
#[derive(Clone)]
pub struct PredictorFrameDetector {
    predictor: Arc<Predictor>,
    class_remap: Option<Arc<[u32]>>,
}

impl PredictorFrameDetector {
    /// Wrap a [`Predictor`] for single-frame detection with O(1) `fork()`.
    pub fn new(predictor: Predictor) -> Self {
        Self::from_arc(Arc::new(predictor))
    }

    /// Wrap a shared [`Arc<Predictor>`].
    pub fn from_arc(predictor: Arc<Predictor>) -> Self {
        Self { predictor, class_remap: None }
    }

    /// Attach an optional class-index remapping table (`model_class -> env_class`).
    pub fn with_class_remap(mut self, remap: Vec<u32>) -> Self {
        self.class_remap = Some(Arc::from(remap));
        self
    }
}

impl StaticFrameDetector for PredictorFrameDetector {
    fn detect(&mut self, frame: &Image) -> Result<(Vec<Detection>, f64)> {
        let pred = self.predictor.predict(frame).map_err(|e| OmniBenchError::Entry(e.to_string()))?;
        let mut dets = pred.detections;
        if let Some(ref map) = self.class_remap {
            for d in &mut dets {
                if let Some(&canonical) = map.get(d.class as usize) {
                    d.class = canonical;
                }
            }
        }
        Ok((dets, pred.timing.total_ms))
    }

    fn fork_detector(&self) -> Option<Box<dyn StaticFrameDetector>> {
        Some(Box::new(self.clone()))
    }
}

/// [`StaticFrameDetector`] adapter wrapping any deterministic closure
/// `Fn(&Image) -> Result<(Vec<Detection>, f64)>`.
pub struct ClosureFrameDetector<F> {
    func: Arc<F>,
}

impl<F> Clone for ClosureFrameDetector<F> {
    fn clone(&self) -> Self {
        Self { func: Arc::clone(&self.func) }
    }
}

impl<F> ClosureFrameDetector<F>
where
    F: Fn(&Image) -> Result<(Vec<Detection>, f64)> + 'static,
{
    /// Wrap a stateless detection closure with O(1) `fork()`.
    pub fn new(func: F) -> Self {
        Self { func: Arc::new(func) }
    }
}

impl<F> StaticFrameDetector for ClosureFrameDetector<F>
where
    F: Fn(&Image) -> Result<(Vec<Detection>, f64)> + 'static,
{
    fn detect(&mut self, frame: &Image) -> Result<(Vec<Detection>, f64)> {
        (self.func)(frame)
    }

    fn fork_detector(&self) -> Option<Box<dyn StaticFrameDetector>> {
        Some(Box::new(self.clone()))
    }
}

/// First-class `Detector + ByteTracker` baseline implementing [`OmniEntry`].
///
/// Primes Kalman box velocities across `ctx.context_frames` on [`OmniEntry::reset`], emits active
/// plus coasting tracks (up to `coast_max_age`) on [`OmniEntry::step_observe`] and
/// [`OmniEntry::step_observe_tracked`], and forecasts `h = 1..=H` via [`ByteTracker::forecast`] on
/// [`OmniEntry::step_rollout`]. Returns `None` from [`OmniEntry::fork`] so counterfactual branches
/// cleanly reset without O(N) track-state cloning.
pub struct DetectorTrackerOmniEntry<D: StaticFrameDetector + 'static> {
    name: String,
    detector: D,
    track_cfg: TrackConfig,
    coast_max_age: u32,
    tracker: ByteTracker,
    resolution: [u32; 2],
    rollout_step: u32,
    primed: bool,
}

impl<D: StaticFrameDetector + 'static> DetectorTrackerOmniEntry<D> {
    /// Construct a `Detector + ByteTracker` entry with default [`TrackConfig`] and coasting age.
    pub fn new(name: impl Into<String>, detector: D) -> Self {
        let track_cfg = TrackConfig::default();
        let tracker = ByteTracker::new(track_cfg.clone()).expect("default TrackConfig is valid");
        Self {
            name: name.into(),
            detector,
            track_cfg,
            coast_max_age: DEFAULT_TRACKER_COAST_MAX_AGE,
            tracker,
            resolution: [64, 64],
            rollout_step: 0,
            primed: false,
        }
    }

    /// Override the underlying [`TrackConfig`].
    pub fn with_track_config(mut self, track_cfg: TrackConfig) -> Result<Self> {
        let tracker =
            ByteTracker::new(track_cfg.clone()).map_err(|e| OmniBenchError::Config(e.to_string()))?;
        self.track_cfg = track_cfg;
        self.tracker = tracker;
        Ok(self)
    }

    /// Set the maximum consecutive missed frames a coasting track is emitted on `step_observe`.
    pub fn with_coast_max_age(mut self, coast_max_age: u32) -> Self {
        self.coast_max_age = coast_max_age;
        self
    }

    /// Borrow the underlying [`ByteTracker`].
    pub fn tracker(&self) -> &ByteTracker {
        &self.tracker
    }
}

impl<D: StaticFrameDetector + 'static> OmniEntry for DetectorTrackerOmniEntry<D> {
    fn name(&self) -> &str {
        &self.name
    }

    fn detect_static(&mut self, frame: &Image) -> Result<(Vec<Detection>, f64)> {
        self.detector.detect(frame)
    }

    fn reset(&mut self, ctx: &WorldRolloutContext) -> Result<()> {
        let last = ctx.context_frames.last().ok_or_else(|| {
            OmniBenchError::Entry("DetectorTrackerOmniEntry::reset received empty context_frames".into())
        })?;
        self.resolution = [last.width, last.height];
        self.tracker.reset();
        self.rollout_step = 0;
        for frame in &ctx.context_frames {
            let (dets, _) = self.detector.detect(frame)?;
            let _ = self.tracker.update(&dets);
        }
        self.primed = true;
        Ok(())
    }

    fn step_observe(
        &mut self,
        observed_frame: &Image,
        prev_action: Option<&Action>,
    ) -> Result<Vec<Detection>> {
        let tracks = self.step_observe_tracked(observed_frame, prev_action)?.unwrap_or_default();
        Ok(tracks
            .into_iter()
            .map(|t| Detection { bbox: t.bbox, score: t.score, class: t.class_id })
            .collect())
    }

    fn step_observe_tracked(
        &mut self,
        observed_frame: &Image,
        _prev_action: Option<&Action>,
    ) -> Result<Option<Vec<TrackedDetection>>> {
        if !self.primed {
            return Err(OmniBenchError::Entry(
                "DetectorTrackerOmniEntry::step_observe called before reset".into(),
            ));
        }
        let (dets, _) = self.detector.detect(observed_frame)?;
        let active = self.tracker.update(&dets);
        Ok(Some(emit_active_and_coasting_tracks(
            &active,
            &self.tracker,
            self.coast_max_age,
            [observed_frame.width, observed_frame.height],
        )))
    }

    fn step_rollout(&mut self, _action: &Action) -> Result<OmniStepOut> {
        if !self.primed {
            return Err(OmniBenchError::Entry(
                "DetectorTrackerOmniEntry::step_rollout called before reset".into(),
            ));
        }
        self.rollout_step = self.rollout_step.saturating_add(1);
        let forecasted = self.tracker.forecast(self.rollout_step, true);
        let anticipated_detections = tracked_to_detections(&forecasted, self.resolution, 1.0);
        Ok(OmniStepOut {
            frame: None,
            detections: Vec::new(),
            anticipated_detections,
            reward: None,
            done: None,
            predicted_action: None,
            step_ms: 0.05,
        })
    }

    fn fork(&self) -> Option<Box<dyn OmniEntry>> {
        None
    }
}

/// Ideal oracle single-frame detector (seeing only unoccluded entities) paired with [`ByteTracker`].
///
/// Serves as the upper bound for what an ideal stateless detector + linear Kalman tracker can achieve
/// without an action-conditioned physics world model.
pub struct OracleDetectorTrackerEntry {
    core: OracleVisionCore,
    track_cfg: TrackConfig,
    coast_max_age: u32,
    tracker: ByteTracker,
    resolution: [u32; 2],
    rollout_step: u32,
    primed: bool,
}

impl Default for OracleDetectorTrackerEntry {
    fn default() -> Self {
        Self::new()
    }
}

impl OracleDetectorTrackerEntry {
    /// Creates an oracle detector+tracker entry named `"oracle-detector-tracker"`.
    pub fn new() -> Self {
        Self::named("oracle-detector-tracker")
    }

    /// Creates an oracle detector+tracker entry with a custom display name.
    pub fn named(name: impl Into<String>) -> Self {
        let track_cfg = TrackConfig::default();
        let tracker = ByteTracker::new(track_cfg.clone()).expect("default TrackConfig is valid");
        Self {
            core: OracleVisionCore::new(name),
            track_cfg,
            coast_max_age: DEFAULT_TRACKER_COAST_MAX_AGE,
            tracker,
            resolution: [64, 64],
            rollout_step: 0,
            primed: false,
        }
    }

    /// Override the underlying [`TrackConfig`].
    pub fn with_track_config(mut self, track_cfg: TrackConfig) -> Result<Self> {
        let tracker =
            ByteTracker::new(track_cfg.clone()).map_err(|e| OmniBenchError::Config(e.to_string()))?;
        self.track_cfg = track_cfg;
        self.tracker = tracker;
        Ok(self)
    }

    /// Set the maximum consecutive missed frames a coasting track is emitted on `step_observe`.
    pub fn with_coast_max_age(mut self, coast_max_age: u32) -> Self {
        self.coast_max_age = coast_max_age;
        self
    }
}

impl OmniEntry for OracleDetectorTrackerEntry {
    fn name(&self) -> &str {
        &self.core.name
    }

    fn detect_static(&mut self, frame: &Image) -> Result<(Vec<Detection>, f64)> {
        self.core.detect_static(frame)
    }

    fn reset(&mut self, ctx: &WorldRolloutContext) -> Result<()> {
        let last = ctx.context_frames.last().ok_or_else(|| {
            OmniBenchError::Entry("OracleDetectorTrackerEntry::reset received empty context_frames".into())
        })?;
        self.core.reset(ctx)?;
        self.resolution = [last.width, last.height];
        self.tracker.reset();
        self.rollout_step = 0;
        for frame in &ctx.context_frames {
            let (dets, _) = self.core.detect_static(frame)?;
            let _ = self.tracker.update(&dets);
        }
        self.primed = true;
        Ok(())
    }

    fn step_observe(
        &mut self,
        observed_frame: &Image,
        prev_action: Option<&Action>,
    ) -> Result<Vec<Detection>> {
        let tracks = self.step_observe_tracked(observed_frame, prev_action)?.unwrap_or_default();
        Ok(tracks
            .into_iter()
            .map(|t| Detection { bbox: t.bbox, score: t.score, class: t.class_id })
            .collect())
    }

    fn step_observe_tracked(
        &mut self,
        observed_frame: &Image,
        prev_action: Option<&Action>,
    ) -> Result<Option<Vec<TrackedDetection>>> {
        if !self.primed {
            return Err(OmniBenchError::Entry(
                "OracleDetectorTrackerEntry::step_observe called before reset".into(),
            ));
        }
        let visible = self.core.observe(observed_frame, prev_action, true, "OracleDetectorTrackerEntry")?;
        let active = self.tracker.update(&visible);
        Ok(Some(emit_active_and_coasting_tracks(
            &active,
            &self.tracker,
            self.coast_max_age,
            [observed_frame.width, observed_frame.height],
        )))
    }

    fn step_rollout(&mut self, action: &Action) -> Result<OmniStepOut> {
        if !self.primed {
            return Err(OmniBenchError::Entry(
                "OracleDetectorTrackerEntry::step_rollout called before reset".into(),
            ));
        }
        // Advance the underlying simulator strictly to populate `clean_cache` for Axis 1
        // `evaluate_clean_detection` while keeping `self.tracker` untouched (pure Kalman forecast).
        let _ = self.core.step_sim(action, "OracleDetectorTrackerEntry", false)?;
        self.rollout_step = self.rollout_step.saturating_add(1);
        let forecasted = self.tracker.forecast(self.rollout_step, true);
        let anticipated_detections = tracked_to_detections(&forecasted, self.resolution, 1.0);
        Ok(OmniStepOut {
            frame: None,
            detections: Vec::new(),
            anticipated_detections,
            reward: None,
            done: None,
            predicted_action: None,
            step_ms: 0.05,
        })
    }

    fn fork(&self) -> Option<Box<dyn OmniEntry>> {
        None
    }
}

fn emit_active_and_coasting_tracks(
    active: &[TrackedDetection],
    tracker: &ByteTracker,
    coast_max_age: u32,
    resolution: [u32; 2],
) -> Vec<TrackedDetection> {
    let mut out: Vec<TrackedDetection> =
        active.iter().filter_map(|t| clamp_tracked(t, resolution, 1.0)).collect();
    if coast_max_age > 0 {
        for ct in tracker.coasting_tracks() {
            if ct.time_since_update <= coast_max_age {
                let decay = (1.0 - 0.05 * ct.time_since_update as f32).max(0.1);
                if let Some(tr) = clamp_tracked(&ct.track, resolution, decay) {
                    out.push(tr);
                }
            }
        }
    }
    out.sort_unstable_by_key(|t| t.track_id);
    out
}

fn clamp_tracked(tr: &TrackedDetection, resolution: [u32; 2], score_scale: f32) -> Option<TrackedDetection> {
    let (wf, hf) = (resolution[0] as f32, resolution[1] as f32);
    if ![tr.bbox.x1, tr.bbox.y1, tr.bbox.x2, tr.bbox.y2, tr.score].into_iter().all(f32::is_finite) {
        return None;
    }
    let x1 = tr.bbox.x1.clamp(0.0, wf);
    let y1 = tr.bbox.y1.clamp(0.0, hf);
    let x2 = tr.bbox.x2.clamp(0.0, wf);
    let y2 = tr.bbox.y2.clamp(0.0, hf);
    (x2 > x1 && y2 > y1).then_some(TrackedDetection {
        track_id: tr.track_id,
        age: tr.age,
        hits: tr.hits,
        class_id: tr.class_id,
        score: (tr.score * score_scale).clamp(0.0, 1.0),
        bbox: Xyxy::new(x1, y1, x2, y2),
    })
}

fn tracked_to_detections(
    tracks: &[TrackedDetection],
    resolution: [u32; 2],
    score_scale: f32,
) -> Vec<Detection> {
    tracks.iter().filter_map(|t| clamp_tracked_to_detection(t, resolution, score_scale)).collect()
}

fn clamp_tracked_to_detection(
    tr: &TrackedDetection,
    resolution: [u32; 2],
    score_scale: f32,
) -> Option<Detection> {
    let (wf, hf) = (resolution[0] as f32, resolution[1] as f32);
    if ![tr.bbox.x1, tr.bbox.y1, tr.bbox.x2, tr.bbox.y2, tr.score].into_iter().all(f32::is_finite) {
        return None;
    }
    let x1 = tr.bbox.x1.clamp(0.0, wf);
    let y1 = tr.bbox.y1.clamp(0.0, hf);
    let x2 = tr.bbox.x2.clamp(0.0, wf);
    let y2 = tr.bbox.y2.clamp(0.0, hf);
    (x2 > x1 && y2 > y1).then_some(Detection {
        bbox: Xyxy::new(x1, y1, x2, y2),
        score: (tr.score * score_scale).clamp(0.0, 1.0),
        class: tr.class_id,
    })
}
