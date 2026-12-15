//! Deterministic, zero-`libm`, 128-bit fingerprinted 6-Axis Unified Vision-World Benchmark Suite.
//!
//! Evaluates any unified or single-modality contestant ([`OmniEntry`]) across FOLO's built-in IEEE-exact
//! synthetic world environments (`folo_data::world::ALL_ENV_NAMES`) along six complementary axes returned in
//! [`folo_api::OmniEvalReport`]:
//!
//! 1. **Clean Detection** ([`folo_api::OmniDetectionAxis`]): stateless single-frame `mAP@0.50`,
//!    `mAP@0.50:0.95`, precision, recall, and F1 via [`folo_vision::Evaluator`] against exact
//!    `Environment::render_boxes()`.
//! 2. **Temporal Stress & Occlusion Recovery** ([`folo_api::OmniStressDetectionAxis`]): replays live streams
//!    under deterministic zero-`libm` corruptions (`occlusion`, `noise`, `low_light`, `motion_blur`),
//!    comparing stateless `detect_static` against temporal `step_observe` to measure `recovery_delta_map50`.
//! 3. **Anticipatory Future Detection** ([`folo_api::OmniForecastAxis`]): scores `step_rollout` anticipated
//!    detections at configured future horizons against true future `Environment::render_boxes()`.
//! 4. **World Fidelity, Pixel & Object-Level ACS, Entity Tracking & Reward/Done**
//!    ([`folo_api::OmniWorldAxis`]): finite-capped PSNR (`MAX_PSNR_DB = 100.0`), SSIM, copy-last delta PSNR,
//!    pixel ACS accuracy & divergence, class-0 actor Object-Level ACS accuracy, colour-signature entity
//!    tracking via [`folo_data::world::track_entities_by_color`], reward MAE, and natural termination F1.
//! 5. **Speed** ([`folo_api::OmniSpeedAxis`]): detection latency, rollout step latency, finite rollout FPS,
//!    and optional MPC planning rate.
//! 6. **Closed-Loop MPC Return** (`mpc_episode_return`): optional deterministic closed-loop evaluation when
//!    `eval_mpc_episodes > 0` and the entry implements [`OmniEntry::plan_action`].
//!
//! Pure in-memory library: zero file IO, zero platform `libm` calls, bit-identical deterministic metrics and
//! 128-bit fingerprints across OS, build profiles, and rayon thread counts.

pub mod config;
pub mod entries;
pub mod eval;
pub mod generalization;
pub mod long_memory;
pub mod multimodal;
pub mod readiness;
pub mod stress;
pub mod tracker_entry;

use folo_data::Image;
use folo_data::world::{Action, DoneFlag};
use folo_vision::Detection;
use folo_vision::track::TrackedDetection;

use crate::world::WorldRolloutContext;

pub use config::{OMNI_BENCH_ENGINE_VERSION, OmniBenchConfig};
pub use entries::{
    CopyLastOmniEntry, OmniOracleEntry, StatelessOracleVisionEntry, frame_box_to_xyxy,
    frame_boxes_to_detections, frame_boxes_to_truths,
};
pub use eval::{
    DEFAULT_CALIBRATION_BINS, OmniCalibrationReport, compute_aurc, compute_auroc, compute_ece_brier,
    evaluate_omni_calibration, evaluate_omni_entry,
};
pub use generalization::{
    CameraShift, LightingShift, OMNI_GENERALIZATION_ENGINE_VERSION, OmniGeneralizationConfig,
    OmniGeneralizationReport, OmniVenueMetrics, OmniVenueSpec, ProceduralCopyLastEntry,
    ProceduralOracleOmniEntry, apply_camera_shift, apply_lighting_shift as apply_venue_lighting_shift,
    evaluate_omni_generalization,
};
pub use long_memory::{
    DEFAULT_LONG_MEMORY_DURATIONS, LONG_MEMORY_BENCH_VERSION, LongMemoryConfig, LongMemoryEntry,
    LongMemoryEpisode, LongMemoryFrame, LongMemoryHorizonScore, LongMemoryOccluder, LongMemoryRegime,
    LongMemoryReport, LongMemoryTarget, MAX_LONG_MEMORY_OBJECTS, MAX_LONG_MEMORY_PREDS_PER_FRAME,
    OmniEntryLongMemoryAdapter, PersistentSlotOracleBaseline, ShortBufferMemoryBaseline,
    StatelessMemoryBaseline, evaluate_long_memory, generate_long_memory_episode,
};
pub use multimodal::{
    AmbiguousPrefixContext, AmbiguousScenario, CopyLastMultimodalEntry, GroundTruthFuture,
    ModeAverageBaselineEntry, MultimodalFutureBranch, MultimodalOmniEntry, MultimodalPrediction,
    OMNI_MULTIMODAL_BENCH_VERSION, OmniMultimodalBenchConfig, OmniMultimodalReport, OracleMultimodalEntry,
    ScenarioMultimodalMetrics, evaluate_omni_multimodal,
};
pub use readiness::{
    DEFAULT_OCCLUSION_GAPS, DEFAULT_READINESS_RESOLUTIONS, DetectorKalmanTrackerEntry, KalmanTrackerConfig,
    OMNI_READINESS_ENGINE_VERSION, OmniReadinessConfig, apply_lighting_shift, evaluate_omni_readiness,
};
pub use stress::{
    ALL_STRESS_CONDITIONS, OmniStressCondition, SUPPORTED_STRESS_CONDITIONS, apply_stress,
    validate_stress_condition,
};
pub use tracker_entry::{
    ClosureFrameDetector, DEFAULT_TRACKER_COAST_MAX_AGE, DetectorTrackerOmniEntry, ForecastSplitMetrics,
    NONLINEAR_EVENT_MASK, OracleDetectorTrackerEntry, PredictorFrameDetector, StaticFrameDetector,
    TrackerComparisonDelta, TrackerComparisonReport, TrackerComparisonSide, TrackingIdentityMetrics,
    evaluate_tracker_comparison,
};

/// Errors returned by the 6-axis unified Vision-World benchmark suite.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OmniBenchError {
    /// Invalid [`OmniBenchConfig`] or stress condition parameter.
    Config(String),
    /// Ground-truth environment creation or metric error.
    Env(String),
    /// Contestant ([`OmniEntry`]) failed or returned an invalid frame, timing, or non-finite scalar.
    Entry(String),
}

impl std::fmt::Display for OmniBenchError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            OmniBenchError::Config(msg) => write!(f, "invalid omni benchmark config: {msg}"),
            OmniBenchError::Env(msg) => write!(f, "omni benchmark environment error: {msg}"),
            OmniBenchError::Entry(msg) => write!(f, "omni benchmark entry error: {msg}"),
        }
    }
}

impl std::error::Error for OmniBenchError {}

/// Convenience result alias for `folo_bench::omni`.
pub type Result<T> = std::result::Result<T, OmniBenchError>;

/// Single autoregressive rollout step output returned by [`OmniEntry::step_rollout`].
#[derive(Clone, Debug, PartialEq)]
pub struct OmniStepOut {
    /// Optional imagined next RGB frame (must match environment resolution when `Some`).
    pub frame: Option<Image>,
    /// Optional current-step pixel-space object detections.
    pub detections: Vec<Detection>,
    /// Anticipated pixel-space object detections for the imagined next frame (scored on Axis 3 & Object ACS).
    pub anticipated_detections: Vec<Detection>,
    /// Optional predicted scalar reward for this transition.
    pub reward: Option<f32>,
    /// Optional predicted termination flag for this transition.
    pub done: Option<DoneFlag>,
    /// Optional self-predicted action for this transition (scored against ground-truth future actions
    /// during autonomous rollouts when present).
    pub predicted_action: Option<Action>,
    /// Wall-clock step latency in milliseconds (`>= 0.0`, finite; excluded from deterministic fingerprint).
    pub step_ms: f64,
}

/// Predicted detections and auxiliary scalars at a single future rollout horizon.
#[derive(Clone, Debug, PartialEq)]
pub struct OmniForecastOut {
    /// 1-based future rollout horizon offset.
    pub horizon: u32,
    /// Predicted pixel-space object detections at this horizon.
    pub detections: Vec<Detection>,
    /// Optional predicted scalar reward at this horizon.
    pub reward: Option<f32>,
    /// Optional predicted termination flag at this horizon.
    pub done: Option<DoneFlag>,
}

/// Contestant trait evaluated apples-to-apples by [`evaluate_omni_entry`].
///
/// Detection coordinates use pixel-space [`folo_vision::Xyxy`] matching the frame `[width, height]` and
/// class indices matching [`folo_data::world::env_entity_classes`].
pub trait OmniEntry {
    /// Display name recorded in [`folo_api::OmniEvalReport::entry_name`].
    fn name(&self) -> &str;

    /// Stateless single-frame object detection returning `(detections, latency_ms)`.
    ///
    /// Used for Axis 1 (clean detection) and Axis 2's stateless baseline on stress-corrupted frames.
    /// Must not mutate temporal rollout memory.
    fn detect_static(&mut self, frame: &Image) -> Result<(Vec<Detection>, f64)>;

    /// Resets temporal and world-model state from a ground-truth rollout prefix.
    fn reset(&mut self, ctx: &WorldRolloutContext) -> Result<()>;

    /// Resets temporal and world-model state from a passive (action-free) rollout prefix.
    ///
    /// Clears both `context_actions` and `prefix_actions` before delegating to [`Self::reset`] so
    /// entries receive zero action history when evaluated on unprivileged autonomous forecasting or
    /// passive stress streams. The harness additionally passes a sanitized frames-only context with
    /// an opaque non-simulator `episode_seed`.
    fn reset_passive(&mut self, ctx: &WorldRolloutContext) -> Result<()> {
        let mut passive = ctx.clone();
        passive.context_actions.clear();
        passive.prefix_actions.clear();
        self.reset(&passive)
    }

    /// Whether this entry supports unprivileged passive stress evaluation (`reset_passive` +
    /// `step_observe(..., None)` using observations alone without ground-truth actions or simulator
    /// replay).
    ///
    /// Defaults to `true`; simulator-backed oracles override to `false` to decline Axis 2b cleanly.
    fn supports_passive_stress(&self) -> bool {
        true
    }

    /// Temporal detection on a live observed (possibly stress-corrupted) frame, returning rescued detections.
    fn step_observe(
        &mut self,
        observed_frame: &Image,
        prev_action: Option<&Action>,
    ) -> Result<Vec<Detection>>;

    /// Optional native tracked observation returning persistent [`TrackedDetection`]s with the
    /// contestant's own `track_id`s for head-to-head tracking identity metrics (`IDF1`, `ID
    /// switches`, `post-occlusion re-ID`).
    ///
    /// Returning `Ok(None)` (default) marks this entry as box-only so identity metrics are
    /// reported as unavailable (`None`) rather than synthesized by an external box linker.
    fn step_observe_tracked(
        &mut self,
        _observed_frame: &Image,
        _prev_action: Option<&Action>,
    ) -> Result<Option<Vec<TrackedDetection>>> {
        Ok(None)
    }

    /// Imagines the next world step (optional frame, anticipated detections, reward, done, and `step_ms`).
    fn step_rollout(&mut self, action: &Action) -> Result<OmniStepOut>;

    /// Imagines the next world step without access to any future ground-truth action.
    ///
    /// Returning `Ok(None)` (default) indicates this entry does not support unprivileged action-free
    /// autonomous rollouts (e.g. simulator oracles that require ground-truth actions).
    fn step_rollout_autonomous(&mut self) -> Result<Option<OmniStepOut>> {
        Ok(None)
    }

    /// Optional O(1) state fork for counterfactual branching from the current state.
    ///
    /// Returning `None` (default) causes the evaluator to fall back to [`Self::reset`] for the second branch.
    fn fork(&self) -> Option<Box<dyn OmniEntry>> {
        None
    }

    /// Optional closed-loop MPC action selection returning `Ok(Some((action, plan_ms)))` for Axis 6.
    fn plan_action(&mut self, _ctx: &WorldRolloutContext, _env_name: &str) -> Result<Option<(Action, f64)>> {
        Ok(None)
    }

    /// Optional scalar epistemic/OOD uncertainty estimate (finite, larger = more uncertain)
    /// emitted by the entry after its most recent observation or rollout step.
    ///
    /// Returning `None` (default) preserves full backward compatibility for existing implementors.
    fn last_uncertainty(&self) -> Option<f64> {
        None
    }
}
