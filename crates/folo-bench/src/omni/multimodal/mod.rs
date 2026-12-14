//! Deterministic, zero-`libm`, 128-bit fingerprinted Stochastic Ambiguity Testbed & Best-of-K /
//! CRPS Benchmark for multimodal world-model forecasting (`folo-bench::omni::multimodal`).
//!
//! Evaluates whether an entry represents several plausible future outcomes of an ambiguous scene
//! (rather than collapsing to a single deterministic `t = 0, z0 = 0` conditional expectation) via:
//! - Three zero-`libm` stochastic scenarios ([`AmbiguousScenario`]):
//!   - [`AmbiguousScenario::IntersectionFork`]: bimodal left/right T-junction split.
//!   - [`AmbiguousScenario::OccludedEmergence`]: bimodal left/right emergence from a central occluder.
//!   - [`AmbiguousScenario::StochasticOpponent`]: trimodal straight vs left/right evasive turn.
//! - Strictly proper scoring & multimodal metrics ([`OmniMultimodalReport`]):
//!   - `min_ade_k`, `min_fde_k`: Best-of-`K` centroid trajectory errors over all `K` candidate branches,
//!   - `oracle_k_map50`: `mAP@0.50` of the best class-aware IoU-matched candidate branch per realization,
//!   - `mode_coverage`: fraction of active true modes covered by positive-weight (`w > 0`) branches,
//!   - `mode_prob_brier`: multiclass Brier score against exact ground-truth mode probabilities,
//!   - `crps_centroid`: empirical energy score
//!     `sum_i w_i ||x_i - y||_2 - 0.5 * sum_{i,j} w_i w_j ||x_i - x_j||_2` (strictly proper!),
//!   - `spread_skill_ratio`: `Option<f64>` ensemble spread divided by ensemble-mean RMSE (`Some(1.0)`
//!     for calibrated stochastic ensembles, `None` when ensemble-mean RMSE is zero).
//! - Reference baselines: [`OracleMultimodalEntry`], [`ModeAverageBaselineEntry`], and
//!   [`CopyLastMultimodalEntry`].

mod baselines;
mod eval;
mod scenarios;

use folo_data::Image;
use folo_vision::Detection;
use serde::{Deserialize, Serialize};

use super::{OmniBenchError, Result};
use crate::world::config::validate_resolution;

pub use baselines::{CopyLastMultimodalEntry, ModeAverageBaselineEntry, OracleMultimodalEntry};
pub use eval::evaluate_omni_multimodal;
pub use scenarios::{AmbiguousPrefixContext, AmbiguousScenario, GroundTruthFuture};

/// Engine version of the stochastic ambiguity multimodal benchmark (independent of
/// [`super::OMNI_BENCH_ENGINE_VERSION`] so existing 6-axis golden fingerprints stay untouched).
pub const OMNI_MULTIMODAL_BENCH_VERSION: u32 = 1;

pub(crate) const DEFAULT_RES: [u32; 2] = [64, 64];
pub(crate) const DEFAULT_CONTEXT_LEN: usize = 4;
pub(crate) const DEFAULT_HORIZON: usize = 6;
pub(crate) const NUM_SCENARIO_CLASSES: usize = 2;

/// Maximum total RGB frame buffer size (256 MiB) permitted for prefix frames of one scenario,
/// guarding against runaway allocations at high resolutions and large prefix counts.
pub const MAX_PREFIX_RGB_BYTES: usize = 256 * 1024 * 1024;

/// One predicted future branch returned inside [`MultimodalPrediction`].
#[derive(Clone, Debug, PartialEq)]
pub struct MultimodalFutureBranch {
    /// Predicted pixel-space detections at every future step `1..=horizon`.
    pub step_detections: Vec<Vec<Detection>>,
    /// Optional predicted RGB frames at every future step `1..=horizon`.
    pub step_frames: Option<Vec<Image>>,
}

/// Multimodal prediction over `K` plausible futures for a single [`AmbiguousPrefixContext`].
#[derive(Clone, Debug, PartialEq)]
pub struct MultimodalPrediction {
    /// Candidate future trajectories (`len == num_futures`).
    pub branches: Vec<MultimodalFutureBranch>,
    /// Optional non-negative probability weights summing to `1.0` (uniform `1/K` when `None`).
    pub weights: Option<Vec<f64>>,
}

/// Contestant trait evaluated by [`evaluate_omni_multimodal`].
pub trait MultimodalOmniEntry {
    /// Display name recorded in [`OmniMultimodalReport::entry_name`].
    fn name(&self) -> &str;

    /// Sample or predict `num_futures` plausible future trajectories from `prefix`.
    fn forecast_futures(
        &mut self,
        prefix: &AmbiguousPrefixContext,
        num_futures: usize,
        sample_seed: u64,
    ) -> Result<MultimodalPrediction>;
}

/// Configuration for [`evaluate_omni_multimodal`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct OmniMultimodalBenchConfig {
    /// Ambiguous scenarios evaluated (default: all 3 canonical scenarios).
    pub scenarios: Vec<AmbiguousScenario>,
    /// Frame `[width, height]` in pixels (`32..=1024`; default `[64, 64]`).
    pub resolution: [u32; 2],
    /// Number of observed prefix frames (`>= 1`; default `4`).
    pub context_len: usize,
    /// Forecast horizon in steps (`>= 1`; default `6`).
    pub horizon: usize,
    /// Distinct prefixes evaluated per scenario (`>= 1`; default `8`).
    pub num_prefixes: usize,
    /// Ground-truth stochastic realizations sampled per prefix (`>= 1`; default `16`).
    pub realizations_per_prefix: usize,
    /// Number of predicted futures `K` requested per prefix (`>= 1`; default `8`).
    pub num_futures: usize,
    /// Normalized final-centroid radius for attributing branches to true modes (default `0.15`).
    pub mode_match_radius: f64,
    /// Master deterministic RNG seed (default `0`).
    pub seed: u64,
}

impl Default for OmniMultimodalBenchConfig {
    fn default() -> Self {
        Self {
            scenarios: vec![
                AmbiguousScenario::IntersectionFork { p_left: 0.5 },
                AmbiguousScenario::OccludedEmergence { p_left: 0.5 },
                AmbiguousScenario::StochasticOpponent { turn_prob: 0.6 },
            ],
            resolution: DEFAULT_RES,
            context_len: DEFAULT_CONTEXT_LEN,
            horizon: DEFAULT_HORIZON,
            num_prefixes: 8,
            realizations_per_prefix: 16,
            num_futures: 8,
            mode_match_radius: 0.15,
            seed: 0,
        }
    }
}

impl OmniMultimodalBenchConfig {
    /// Validate every configuration parameter, scenario probability, and prefix frame memory budget.
    pub fn validate(&self) -> Result<()> {
        if self.scenarios.is_empty() {
            return Err(OmniBenchError::Config("scenarios must not be empty".into()));
        }
        for s in &self.scenarios {
            s.validate()?;
        }
        validate_resolution(self.resolution).map_err(OmniBenchError::Config)?;
        if self.context_len == 0
            || self.horizon == 0
            || self.num_prefixes == 0
            || self.realizations_per_prefix == 0
            || self.num_futures == 0
        {
            return Err(OmniBenchError::Config(
                "context_len, horizon, num_prefixes, realizations_per_prefix, and num_futures must be >= 1"
                    .into(),
            ));
        }
        if !self.mode_match_radius.is_finite() || self.mode_match_radius <= 0.0 {
            return Err(OmniBenchError::Config(format!(
                "mode_match_radius must be finite and > 0.0, got {}",
                self.mode_match_radius
            )));
        }
        let frame_bytes = (self.resolution[0] as usize)
            .checked_mul(self.resolution[1] as usize)
            .and_then(|px| px.checked_mul(3));
        let prefix_bytes = frame_bytes
            .and_then(|fb| fb.checked_mul(self.context_len))
            .and_then(|b| b.checked_mul(self.num_prefixes));
        match prefix_bytes {
            Some(bytes) if bytes <= MAX_PREFIX_RGB_BYTES => {}
            Some(bytes) => {
                return Err(OmniBenchError::Config(format!(
                    "prefix RGB buffer budget exceeded: {bytes} bytes > MAX_PREFIX_RGB_BYTES ({MAX_PREFIX_RGB_BYTES})"
                )));
            }
            None => {
                return Err(OmniBenchError::Config("prefix RGB buffer size overflow".into()));
            }
        }
        Ok(())
    }
}

/// Per-scenario multimodal metrics aggregated inside [`OmniMultimodalReport`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ScenarioMultimodalMetrics {
    /// Scenario identifier (`"intersection_fork"`, `"occluded_emergence"`, `"stochastic_opponent"`).
    pub scenario: String,
    /// Best-of-`K` Average Displacement Error over normalized class-0 centroids across all `K`
    /// candidate branches (lower is better).
    pub min_ade_k: f64,
    /// Best-of-`K` Final Displacement Error over normalized class-0 centroids across all `K`
    /// candidate branches (lower is better).
    pub min_fde_k: f64,
    /// `mAP@0.50` of the best class-aware IoU-matched candidate branch `k*` against each
    /// ground-truth realization (higher is better).
    pub oracle_k_map50: f64,
    /// Fraction of active true modes covered by at least one positive-probability (`weight > 0`)
    /// predicted branch in `[0.0, 1.0]`.
    pub mode_coverage: f64,
    /// Multiclass Brier score between predicted mode frequencies and `true_mode_probs()` (lower is better).
    pub mode_prob_brier: f64,
    /// Strictly proper empirical energy score (CRPS) on final-horizon class-0 centroids (lower is better).
    pub crps_centroid: f64,
    /// Ensemble spread divided by ensemble-mean RMSE (`Some(1.0)` = ideal calibration; `Some(0.0)` =
    /// collapsed; `None` when ensemble-mean RMSE is zero so the ratio is undefined).
    pub spread_skill_ratio: Option<f64>,
}

/// Deterministic, 128-bit fingerprinted multimodal ambiguity benchmark report.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OmniMultimodalReport {
    /// Multimodal benchmark engine version ([`OMNI_MULTIMODAL_BENCH_VERSION`]).
    pub engine_version: u32,
    /// Contestant display name.
    pub entry_name: String,
    /// Number of predicted futures `K`.
    pub num_futures: usize,
    /// Macro-averaged `min_ade_k` across all configured scenarios.
    pub min_ade_k: f64,
    /// Macro-averaged `min_fde_k` across all configured scenarios.
    pub min_fde_k: f64,
    /// Macro-averaged `oracle_k_map50` across all configured scenarios.
    pub oracle_k_map50: f64,
    /// Macro-averaged `mode_coverage` across all configured scenarios.
    pub mode_coverage: f64,
    /// Macro-averaged `mode_prob_brier` across all configured scenarios.
    pub mode_prob_brier: f64,
    /// Macro-averaged `crps_centroid` across all configured scenarios.
    pub crps_centroid: f64,
    /// Macro-averaged `spread_skill_ratio` across scenarios with a defined (non-zero RMSE) ratio,
    /// or `None` if every scenario had zero ensemble-mean RMSE.
    pub spread_skill_ratio: Option<f64>,
    /// Individual scenario breakdowns in config order.
    pub scenarios: Vec<ScenarioMultimodalMetrics>,
    /// Canonical 128-bit hex fingerprint over config, entry name, and all metrics.
    pub fingerprint: String,
}
