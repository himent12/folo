//! Predictive uncertainty, surprise telemetry, flow ensemble dispersion, post-hoc calibration,
//! and reliability-gated predictive fusion for `folo-omni` (100% `wasm32`-clean).
//!
//! - [`surprise`]: per-level relative surprise, observation energy ratio tracking (separating
//!   sensor blackouts/low-light from scene cuts/prior mismatches), and on-device reliability gating.
//! - [`ensemble`]: batched K-member Rectified Flow trajectory sampling reusing perception context
//!   once and computing latent dispersion, [`crate::FuturePyramid`] dispersion, reward standard
//!   deviation, predictive terminal entropy, and BALD mutual information.
//! - [`forecast`]: causal box refinement for a sequence of anticipated detections.
//! - [`kalman_fusion`]: precision-weighted Gaussian information-filter (Kalman / Wasserstein)
//!   temporal box fusion with 4-DOF Mahalanobis chi-squared gating.
//! - [`calibration`]: pure-Rust temperature scaling, exponential horizon reliability decay fitting,
//!   finite-sample split-conformal quantiles, and 4-side DFL box uncertainty.

pub mod calibration;
pub mod ensemble;
pub mod forecast;
pub mod kalman_fusion;
pub mod surprise;

use folo_api::OmniUncertaintySummary;
use folo_vision::nms::Detection;
use serde::{Deserialize, Serialize};

use crate::error::{Result, ensure_omni};

pub use calibration::{
    binary_nll_at_temperature, calibrate_detections, dfl_box_uncertainty, dfl_box_uncertainty_at,
    dfl_box_uncertainty_from_logits, fit_conformal_threshold, fit_horizon_decay, fit_temperature_binary,
};
pub use ensemble::{OmniEnsembleOutput, binary_entropy_and_bald_mi, sample_next_frame_omni_ensemble};
pub use forecast::ForecastBoxFilter;
pub use kalman_fusion::{
    CHI2_4DOF_95, CHI2_4DOF_99, CHI2_4DOF_999, FusedBoxPair, FusedTemporalBox, GaussianBox,
    KalmanBoxFusionConfig, KalmanBoxFusionOutput, TemporalFusionSource, fuse_gaussian_box_pair,
    fuse_temporal_detections, fuse_temporal_gaussian_boxes, gaussian_box_mahalanobis_sq, gaussian_box_w2_sq,
};
pub use surprise::{
    DEFAULT_EMA_ALPHA, SURPRISE_EPS, SurpriseTracker, TELEMETRY_LEN, compute_surprise_and_gating,
    image_frame_energy, no_prior_uncertainty, stale_prior_uncertainty,
};

/// Predictive uncertainty, surprise telemetry, ensemble dispersion, and reliability-gating status
/// for one omni perception/world step or forecast horizon.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PredictiveUncertainty {
    /// Mean absolute surprise across neck levels: `mean_l mean(|f_l - n_l|)`.
    pub surprise_l1: f32,
    /// Mean relative surprise across neck levels: `mean_l (mean(|f_l - n_l|) / (mean(|n_l|) + eps))`.
    pub surprise_rel: f32,
    /// Per-level relative surprise `[s_p3, s_p4, s_p5]`.
    pub level_surprise: [f32; 3],
    /// Ratio of current observation energy to its running EMA baseline (drops under blackout/low-light).
    pub obs_energy_ratio: f32,
    /// Mean sigmoid fusion gate activation per pyramid level `[g_p3, g_p4, g_p5]`.
    pub gate_mean: [f32; 3],
    /// Optional mean per-element standard deviation across K sampled next frames/latents.
    pub flow_dispersion: Option<f32>,
    /// Optional mean per-element standard deviation across K sampled [`crate::FuturePyramid`]s.
    pub future_feat_dispersion: Option<f32>,
    /// Optional standard deviation of predicted scalar rewards across K ensemble members.
    pub reward_std: Option<f32>,
    /// Optional predictive Shannon entropy `H(p_bar)` of terminal (`done`) probabilities (nats).
    pub done_entropy: Option<f32>,
    /// Optional BALD mutual information `I = H(p_bar) - (1/K) sum_k H(p^(k)) >= 0` (nats).
    pub done_bald_mi: Option<f32>,
    /// Scalar reliability score in `[0.0, 1.0]`.
    pub reliability: f32,
    /// `true` when predictive prior fusion was abstained due to OOD mismatch or stale prior age.
    pub abstained_prior: bool,
    /// `true` when relative surprise exceeded the reliability threshold on a healthy-energy observation.
    pub ood_flagged: bool,
}

impl PredictiveUncertainty {
    /// Convert into the compact wire-format [`OmniUncertaintySummary`].
    pub fn to_api_summary(&self) -> OmniUncertaintySummary {
        OmniUncertaintySummary {
            surprise_l1: self.surprise_l1,
            surprise_rel: self.surprise_rel,
            obs_energy_ratio: self.obs_energy_ratio,
            reliability: self.reliability,
            abstained_prior: self.abstained_prior,
            ood_flagged: self.ood_flagged,
            flow_dispersion: self.flow_dispersion,
            future_feat_dispersion: self.future_feat_dispersion,
            reward_std: self.reward_std,
            done_entropy: self.done_entropy,
            done_bald_mi: self.done_bald_mi,
        }
    }

    /// Construct a horizon-calibrated forecast uncertainty record with reliability `exp(-lambda * (h - 1))`.
    pub fn from_horizon_decay(horizon: usize, lambda: f32, done_prob: Option<f32>) -> Self {
        let h_offset = horizon.saturating_sub(1) as f32;
        let reliability =
            if lambda > 0.0 && lambda.is_finite() { (-lambda * h_offset).exp().clamp(0.0, 1.0) } else { 1.0 };
        let done_entropy = done_prob.map(calibration::binary_entropy_f32);
        Self {
            surprise_l1: 0.0,
            surprise_rel: 0.0,
            level_surprise: [0.0; 3],
            obs_energy_ratio: 1.0,
            gate_mean: [0.0; 3],
            flow_dispersion: None,
            future_feat_dispersion: None,
            reward_std: None,
            done_entropy,
            done_bald_mi: None,
            reliability,
            abstained_prior: false,
            ood_flagged: false,
        }
    }
}

/// Detection annotated with calibrated confidence, 4-side DFL localization uncertainty,
/// optional ensemble agreement, and reliability gating status.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CalibratedDetection {
    /// Decoded detection (with `det.score` set to `calibrated_score`).
    pub det: Detection,
    /// Original uncalibrated detection confidence score.
    pub raw_score: f32,
    /// Temperature- and horizon-calibrated confidence score in `[0.0, 1.0]`.
    pub calibrated_score: f32,
    /// Mean 4-side DFL bin Shannon entropy in nats (`>= 0.0`).
    pub dfl_entropy: f32,
    /// Per-side `[left, top, right, bottom]` DFL standard deviation in input pixels.
    pub box_std_px: [f32; 4],
    /// Optional fraction of ensemble trajectories agreeing on this detection (`[0.0, 1.0]`).
    pub ensemble_agreement: Option<f32>,
    /// Whether this detection satisfies reliability and conformal gating.
    pub reliable: bool,
}

/// Reliability-gating policy controlling surprise-based abstention, blackout protection,
/// soft attenuation, and cached-prior staleness limits for [`crate::PredictiveFusionGate`].
///
/// Defaults to `enabled: false` for exact bit-identical backward compatibility and zero overhead.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct FusionReliabilityPolicy {
    /// Master switch enabling surprise telemetry and reliability gating (default `false`).
    pub enabled: bool,
    /// Maximum tolerated relative surprise `surprise_rel` on a healthy observation before gating/abstention.
    pub max_surprise_rel: f32,
    /// Minimum observation energy ratio `obs_energy_ratio` considered healthy (below this indicates blackout/low-light).
    pub min_obs_energy_ratio: f32,
    /// When `true`, smoothly attenuates `gamma` between `0.5 * max_surprise_rel` and `max_surprise_rel`
    /// before hard-abstaining above `max_surprise_rel`.
    pub soft_attenuate: bool,
    /// Maximum number of reflex frames a cached prior may be reused without refresh before abstaining.
    pub max_prior_age: u64,
}

impl Default for FusionReliabilityPolicy {
    fn default() -> Self {
        Self {
            enabled: false,
            max_surprise_rel: 1.0,
            min_obs_energy_ratio: 0.25,
            soft_attenuate: false,
            max_prior_age: 8,
        }
    }
}

impl FusionReliabilityPolicy {
    /// Construct a policy with reliability gating enabled and standard defaults.
    pub fn enabled_default() -> Self {
        Self { enabled: true, ..Self::default() }
    }

    /// Toggle `enabled`.
    pub fn with_enabled(mut self, enabled: bool) -> Self {
        self.enabled = enabled;
        self
    }

    /// Set `max_surprise_rel` (must be finite and `> 0.0`).
    pub fn with_max_surprise_rel(mut self, max_surprise_rel: f32) -> Self {
        self.max_surprise_rel = max_surprise_rel;
        self
    }

    /// Set `min_obs_energy_ratio` (must be finite and `>= 0.0`).
    pub fn with_min_obs_energy_ratio(mut self, min_obs_energy_ratio: f32) -> Self {
        self.min_obs_energy_ratio = min_obs_energy_ratio;
        self
    }

    /// Toggle `soft_attenuate`.
    pub fn with_soft_attenuate(mut self, soft_attenuate: bool) -> Self {
        self.soft_attenuate = soft_attenuate;
        self
    }

    /// Set `max_prior_age` (maximum frames before a cached reflex prior auto-abstains).
    pub fn with_max_prior_age(mut self, max_prior_age: u64) -> Self {
        self.max_prior_age = max_prior_age;
        self
    }

    /// Validate all threshold invariants.
    pub fn validate(&self) -> Result<()> {
        ensure_omni!(
            self.max_surprise_rel.is_finite() && self.max_surprise_rel > 0.0,
            "FusionReliabilityPolicy: max_surprise_rel must be finite and > 0.0, got {}",
            self.max_surprise_rel
        );
        ensure_omni!(
            self.min_obs_energy_ratio.is_finite() && self.min_obs_energy_ratio >= 0.0,
            "FusionReliabilityPolicy: min_obs_energy_ratio must be finite and >= 0.0, got {}",
            self.min_obs_energy_ratio
        );
        Ok(())
    }
}

const fn default_one() -> f32 {
    1.0
}

/// Post-hoc confidence, terminal-probability, horizon-decay, conformal, and OOD calibration
/// parameters optionally embedded in [`crate::OmniWeightsMeta`].
///
/// Defaults to exact identity (`cls_temperature = 1.0`, `done_temperature = 1.0`,
/// `horizon_decay_lambda = 0.0`, `conformal_score_quantile = None`, `ood_surprise_threshold = None`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct OmniCalibration {
    /// Detection classification logit temperature `T_cls > 0` (`1.0` = identity).
    #[serde(default = "default_one")]
    pub cls_temperature: f32,
    /// Terminal (`done`) logit temperature `T_done > 0` (`1.0` = identity).
    #[serde(default = "default_one")]
    pub done_temperature: f32,
    /// Exponential horizon reliability decay rate `lambda >= 0` (`r(h) = exp(-lambda * (h - 1))`).
    #[serde(default)]
    pub horizon_decay_lambda: f32,
    /// Optional split-conformal nonconformity score quantile `q_hat in [0, 1]`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub conformal_score_quantile: Option<f32>,
    /// Optional calibrated OOD relative-surprise threshold (`> 0.0`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ood_surprise_threshold: Option<f32>,
}

impl Default for OmniCalibration {
    fn default() -> Self {
        Self {
            cls_temperature: 1.0,
            done_temperature: 1.0,
            horizon_decay_lambda: 0.0,
            conformal_score_quantile: None,
            ood_surprise_threshold: None,
        }
    }
}

impl OmniCalibration {
    /// Validate all calibration parameters.
    pub fn validate(&self) -> Result<()> {
        ensure_omni!(
            self.cls_temperature.is_finite() && self.cls_temperature > 0.0,
            "OmniCalibration: cls_temperature must be finite and > 0.0, got {}",
            self.cls_temperature
        );
        ensure_omni!(
            self.done_temperature.is_finite() && self.done_temperature > 0.0,
            "OmniCalibration: done_temperature must be finite and > 0.0, got {}",
            self.done_temperature
        );
        ensure_omni!(
            self.horizon_decay_lambda.is_finite() && self.horizon_decay_lambda >= 0.0,
            "OmniCalibration: horizon_decay_lambda must be finite and >= 0.0, got {}",
            self.horizon_decay_lambda
        );
        if let Some(q) = self.conformal_score_quantile {
            ensure_omni!(
                q.is_finite() && (0.0..=1.0).contains(&q),
                "OmniCalibration: conformal_score_quantile must be finite in [0.0, 1.0], got {q}"
            );
        }
        if let Some(t) = self.ood_surprise_threshold {
            ensure_omni!(
                t.is_finite() && t > 0.0,
                "OmniCalibration: ood_surprise_threshold must be finite and > 0.0, got {t}"
            );
        }
        Ok(())
    }

    /// Return `true` when every field equals its exact identity default.
    pub fn is_identity(&self) -> bool {
        self.cls_temperature == 1.0
            && self.done_temperature == 1.0
            && self.horizon_decay_lambda == 0.0
            && self.conformal_score_quantile.is_none()
            && self.ood_surprise_threshold.is_none()
    }

    /// Horizon reliability factor `exp(-horizon_decay_lambda * (horizon - 1))` in `[0.0, 1.0]`.
    pub fn horizon_reliability(&self, horizon: usize) -> f32 {
        let dt = horizon.saturating_sub(1) as f32;
        if self.horizon_decay_lambda == 0.0 {
            1.0
        } else {
            (-self.horizon_decay_lambda * dt).exp().clamp(0.0, 1.0)
        }
    }

    /// Apply `cls_temperature` scaling to a raw classification probability in `[0.0, 1.0]`.
    pub fn calibrate_cls_prob(&self, raw_prob: f32) -> f32 {
        if self.cls_temperature == 1.0 {
            return raw_prob.clamp(0.0, 1.0);
        }
        calibration::scale_prob_temperature(raw_prob, self.cls_temperature)
    }

    /// Apply `done_temperature` scaling directly to raw `[running, done]` logits in `f64`
    /// (`sigmoid((done - running) / T)`), avoiding `f32` overflow on extreme equal finite logits.
    pub fn calibrate_done_logits(&self, running: f32, done: f32) -> Result<f32> {
        ensure_omni!(
            self.done_temperature.is_finite() && self.done_temperature > 0.0,
            "OmniCalibration: done_temperature must be finite and > 0.0, got {}",
            self.done_temperature
        );
        ensure_omni!(
            running.is_finite() && done.is_finite(),
            "OmniCalibration: done logits must be finite, got ({running}, {done})"
        );
        let diff = (f64::from(done) - f64::from(running)) / f64::from(self.done_temperature);
        let p = if diff >= 0.0 {
            1.0 / (1.0 + (-diff).exp())
        } else {
            let e = diff.exp();
            e / (1.0 + e)
        };
        Ok(p.clamp(0.0, 1.0) as f32)
    }

    /// Apply `done_temperature` scaling to a raw termination probability in `[0.0, 1.0]`.
    pub fn calibrate_done_prob(&self, raw_prob: f32) -> f32 {
        if self.done_temperature == 1.0 {
            return raw_prob.clamp(0.0, 1.0);
        }
        calibration::scale_prob_temperature(raw_prob, self.done_temperature)
    }
}
