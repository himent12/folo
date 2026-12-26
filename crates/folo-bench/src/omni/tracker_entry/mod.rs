//! First-class `Detector + ByteTracker` baseline ([`DetectorTrackerOmniEntry`],
//! [`OracleDetectorTrackerEntry`]) and honest zero-`libm` head-to-head comparison evaluator
//! ([`evaluate_tracker_comparison`]) against unified Vision-World models.

mod compare;

use std::sync::Arc;

use folo_data::Image;
use folo_data::world::Action;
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

/// Shared ByteTracker lifecycle. Each entry supplies its own visible detections.
struct Tracking {
    tracker: ByteTracker,
    coast_max_age: u32,
    resolution: [u32; 2],
    rollout_step: u32,
    primed: bool,
}

impl Tracking {
    fn new() -> Self {
        Self {
            tracker: ByteTracker::new(TrackConfig::default()).expect("default TrackConfig is valid"),
            coast_max_age: DEFAULT_TRACKER_COAST_MAX_AGE,
            resolution: [64, 64],
            rollout_step: 0,
            primed: false,
        }
    }

    fn prime(
        &mut self,
        ctx: &WorldRolloutContext,
        last: &Image,
        mut detect: impl FnMut(&Image) -> Result<(Vec<Detection>, f64)>,
    ) -> Result<()> {
        self.resolution = [last.width, last.height];
        self.tracker.reset();
        self.rollout_step = 0;
        for frame in &ctx.context_frames {
            let (dets, _) = detect(frame)?;
            self.tracker.update(&dets);
        }
        self.primed = true;
        Ok(())
    }

    fn require_reset(&self, op: &str) -> Result<()> {
        if !self.primed {
            return Err(OmniBenchError::Entry(format!("{op} called before reset")));
        }
        Ok(())
    }

    fn observe(&mut self, frame: &Image, dets: &[Detection]) -> Vec<TrackedDetection> {
        let active = self.tracker.update(dets);
        emit_active_and_coasting_tracks(
            &active,
            &self.tracker,
            self.coast_max_age,
            [frame.width, frame.height],
        )
    }

    fn forecast(&mut self) -> OmniStepOut {
        self.rollout_step = self.rollout_step.saturating_add(1);
        let forecasted = self.tracker.forecast(self.rollout_step, true);
        let anticipated_detections = forecasted
            .iter()
            .filter_map(|t| clamp_tracked(t, self.resolution, 1.0))
            .map(as_detection)
            .collect();
        OmniStepOut::boxes_only(anticipated_detections, 0.05)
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
    tracking: Tracking,
}

impl<D: StaticFrameDetector + 'static> DetectorTrackerOmniEntry<D> {
    /// Construct a `Detector + ByteTracker` entry with default [`TrackConfig`] and coasting age.
    pub fn new(name: impl Into<String>, detector: D) -> Self {
        Self { name: name.into(), detector, tracking: Tracking::new() }
    }

    /// Override the underlying [`TrackConfig`].
    pub fn with_track_config(mut self, track_cfg: TrackConfig) -> Result<Self> {
        self.tracking.tracker =
            ByteTracker::new(track_cfg).map_err(|e| OmniBenchError::Config(e.to_string()))?;
        Ok(self)
    }

    /// Set the maximum consecutive missed frames a coasting track is emitted on `step_observe`.
    pub fn with_coast_max_age(mut self, coast_max_age: u32) -> Self {
        self.tracking.coast_max_age = coast_max_age;
        self
    }

    /// Borrow the underlying [`ByteTracker`].
    pub fn tracker(&self) -> &ByteTracker {
        &self.tracking.tracker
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
        self.tracking.prime(ctx, last, |frame| self.detector.detect(frame))
    }

    fn step_observe(
        &mut self,
        observed_frame: &Image,
        prev_action: Option<&Action>,
    ) -> Result<Vec<Detection>> {
        let tracks = self.step_observe_tracked(observed_frame, prev_action)?.unwrap_or_default();
        Ok(tracks.into_iter().map(as_detection).collect())
    }

    fn step_observe_tracked(
        &mut self,
        observed_frame: &Image,
        _prev_action: Option<&Action>,
    ) -> Result<Option<Vec<TrackedDetection>>> {
        self.tracking.require_reset("DetectorTrackerOmniEntry::step_observe")?;
        let (dets, _) = self.detector.detect(observed_frame)?;
        Ok(Some(self.tracking.observe(observed_frame, &dets)))
    }

    fn step_rollout(&mut self, _action: &Action) -> Result<OmniStepOut> {
        self.tracking.require_reset("DetectorTrackerOmniEntry::step_rollout")?;
        Ok(self.tracking.forecast())
    }
}

/// Ideal oracle single-frame detector (seeing only unoccluded entities) paired with [`ByteTracker`].
///
/// Serves as the upper bound for what an ideal stateless detector + linear Kalman tracker can achieve
/// without an action-conditioned physics world model.
pub struct OracleDetectorTrackerEntry {
    core: OracleVisionCore,
    tracking: Tracking,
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
        Self { core: OracleVisionCore::new(name), tracking: Tracking::new() }
    }

    /// Override the underlying [`TrackConfig`].
    pub fn with_track_config(mut self, track_cfg: TrackConfig) -> Result<Self> {
        self.tracking.tracker =
            ByteTracker::new(track_cfg).map_err(|e| OmniBenchError::Config(e.to_string()))?;
        Ok(self)
    }

    /// Set the maximum consecutive missed frames a coasting track is emitted on `step_observe`.
    pub fn with_coast_max_age(mut self, coast_max_age: u32) -> Self {
        self.tracking.coast_max_age = coast_max_age;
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
        self.tracking.prime(ctx, last, |frame| self.core.detect_static(frame))
    }

    fn step_observe(
        &mut self,
        observed_frame: &Image,
        prev_action: Option<&Action>,
    ) -> Result<Vec<Detection>> {
        let tracks = self.step_observe_tracked(observed_frame, prev_action)?.unwrap_or_default();
        Ok(tracks.into_iter().map(as_detection).collect())
    }

    fn step_observe_tracked(
        &mut self,
        observed_frame: &Image,
        prev_action: Option<&Action>,
    ) -> Result<Option<Vec<TrackedDetection>>> {
        self.tracking.require_reset("OracleDetectorTrackerEntry::step_observe")?;
        let visible = self.core.observe(observed_frame, prev_action, true, "OracleDetectorTrackerEntry")?;
        Ok(Some(self.tracking.observe(observed_frame, &visible)))
    }

    fn step_rollout(&mut self, action: &Action) -> Result<OmniStepOut> {
        self.tracking.require_reset("OracleDetectorTrackerEntry::step_rollout")?;
        // Advance the underlying simulator strictly to populate `clean_cache` for Axis 1
        // `evaluate_clean_detection` while keeping the tracker untouched (pure Kalman forecast).
        let _ = self.core.step_sim(action, "OracleDetectorTrackerEntry", false)?;
        Ok(self.tracking.forecast())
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

pub(super) fn clamp_tracked(
    tr: &TrackedDetection,
    resolution: [u32; 2],
    score_scale: f32,
) -> Option<TrackedDetection> {
    if !tr.score.is_finite() {
        return None;
    }
    Some(TrackedDetection {
        score: (tr.score * score_scale).clamp(0.0, 1.0),
        bbox: super::eval::clip_box(tr.bbox, resolution)?,
        ..*tr
    })
}

fn as_detection(t: TrackedDetection) -> Detection {
    Detection { bbox: t.bbox, score: t.score, class: t.class_id }
}
