//! Precision-weighted Gaussian Information-Filter (Kalman / Wasserstein) temporal box fusion
//! (`wasm32`-clean).
//!
//! Combines current-frame observed detections `(b_obs, Sigma_obs)` (with per-side variances
//! derived from 4-side DFL localization spread [`super::CalibratedDetection::box_std_px`] or
//! detection confidence) with world-imagined [`crate::FuturePyramid`] anticipated detections
//! `(b_pred, Sigma_pred)` (inflated by optional dynamics dispersion) via exact Gaussian
//! information fusion:
//!
//! ```text
//! Lambda_obs  = Sigma_obs^{-1},   Lambda_pred = Sigma_pred^{-1}
//! Lambda_post = Lambda_obs + Lambda_pred
//! b_post      = Lambda_post^{-1} (Lambda_obs * b_obs + Lambda_pred * b_pred)
//! ```
//!
//! Protected by 4-DOF Mahalanobis chi-squared innovation gating
//! (`d_M^2 = (b_obs - b_pred)^T (Sigma_obs + Sigma_pred)^{-1} (b_obs - b_pred) <= tau_gate`) so
//! sudden genuine object motion or teleportation is never smeared, while occluded or noisy
//! detections smoothly lock onto physical trajectories.

use folo_vision::boxes::Xyxy;
use folo_vision::nms::Detection;
use serde::{Deserialize, Serialize};

use crate::error::{Result, builder_setters, ensure_omni};

use super::CalibratedDetection;

/// 95% quantile of the 4-DOF chi-squared distribution (`chi^2_{4, 0.95}`).
pub const CHI2_4DOF_95: f32 = 9.487_729;

/// 99% quantile of the 4-DOF chi-squared distribution (`chi^2_{4, 0.99}`), used as the default
/// Mahalanobis innovation gate `tau_gate`.
pub const CHI2_4DOF_99: f32 = 13.276_704;

/// 99.9% quantile of the 4-DOF chi-squared distribution (`chi^2_{4, 0.999}`).
pub const CHI2_4DOF_999: f32 = 18.466_827;

const CONF_EPS: f64 = 1e-4;

fn valid_box(b: Xyxy) -> bool {
    b.x1 < b.x2 && b.y1 < b.y2 && b.to_array().into_iter().all(f32::is_finite)
}

fn validate_detection(det: &Detection, caller: &str) -> Result<()> {
    ensure_omni!(
        valid_box(det.bbox),
        "{caller}: detection box {:?} must have finite coordinates with x1 < x2 and y1 < y2",
        det.bbox
    );
    ensure_omni!(
        det.score.is_finite() && (0.0..=1.0).contains(&det.score),
        "{caller}: detection score must be finite in [0.0, 1.0], got {}",
        det.score
    );
    Ok(())
}

fn box_iou_f64(a: Xyxy, b: Xyxy) -> f64 {
    let ix1 = f64::from(a.x1).max(f64::from(b.x1));
    let iy1 = f64::from(a.y1).max(f64::from(b.y1));
    let ix2 = f64::from(a.x2).min(f64::from(b.x2));
    let iy2 = f64::from(a.y2).min(f64::from(b.y2));
    let iw = (ix2 - ix1).max(0.0);
    let ih = (iy2 - iy1).max(0.0);
    let inter = iw * ih;
    if inter <= 0.0 {
        return 0.0;
    }
    let area_a = (f64::from(a.x2) - f64::from(a.x1)) * (f64::from(a.y2) - f64::from(a.y1));
    let area_b = (f64::from(b.x2) - f64::from(b.x1)) * (f64::from(b.y2) - f64::from(b.y1));
    let union = area_a + area_b - inter;
    if union > 0.0 { (inter / union).clamp(0.0, 1.0) } else { 0.0 }
}

/// Detection bounding box paired with diagonal per-side Gaussian coordinate variance
/// `var_px2 = [sigma_x1^2, sigma_y1^2, sigma_x2^2, sigma_y2^2]` in pixel^2 (`> 0`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GaussianBox {
    /// Underlying detection (`bbox`, `score`, `class`).
    pub det: Detection,
    /// Diagonal per-side `[x1, y1, x2, y2]` coordinate variance `sigma^2` in pixel^2 (`> 0`).
    pub var_px2: [f32; 4],
}

impl GaussianBox {
    /// Construct and validate a [`GaussianBox`] from a [`Detection`] and positive per-side variances.
    pub fn new(det: Detection, var_px2: [f32; 4]) -> Result<Self> {
        validate_detection(&det, "GaussianBox::new")?;
        for (i, &v) in var_px2.iter().enumerate() {
            ensure_omni!(
                v.is_finite() && v > 0.0,
                "GaussianBox::new: var_px2[{i}] must be finite and > 0.0, got {v}"
            );
        }
        Ok(Self { det, var_px2 })
    }

    /// Construct a [`GaussianBox`] from per-side standard deviations `std_px` (floored by `min_std_px`).
    pub fn from_std(det: Detection, std_px: [f32; 4], min_std_px: f32) -> Result<Self> {
        validate_detection(&det, "GaussianBox::from_std")?;
        ensure_omni!(
            min_std_px.is_finite() && min_std_px > 0.0,
            "GaussianBox::from_std: min_std_px must be finite and > 0.0, got {min_std_px}"
        );
        let mut var_px2 = [0.0f32; 4];
        for (i, &s) in std_px.iter().enumerate() {
            ensure_omni!(
                s.is_finite() && s >= 0.0,
                "GaussianBox::from_std: std_px[{i}] must be finite and >= 0.0, got {s}"
            );
            let eff = f64::from(s).max(f64::from(min_std_px));
            let v = eff * eff;
            ensure_omni!(
                v.is_finite() && v <= f64::from(f32::MAX),
                "GaussianBox::from_std: variance overflow"
            );
            var_px2[i] = v as f32;
        }
        Ok(Self { det, var_px2 })
    }

    /// Construct an observed [`GaussianBox`] directly from a [`CalibratedDetection`], combining its
    /// 4-side DFL spread (`box_std_px`) with inverse-confidence inflation so uncertain / occluded
    /// detections naturally carry lower precision.
    pub fn from_calibrated(cal: &CalibratedDetection, min_std_px: f32) -> Result<Self> {
        ensure_omni!(
            cal.calibrated_score.is_finite() && (0.0..=1.0).contains(&cal.calibrated_score),
            "GaussianBox::from_calibrated: calibrated_score must be finite in [0.0, 1.0], got {}",
            cal.calibrated_score
        );
        ensure_omni!(
            min_std_px.is_finite() && min_std_px > 0.0,
            "GaussianBox::from_calibrated: min_std_px must be finite and > 0.0, got {min_std_px}"
        );
        let conf_scale = 1.0 / f64::from(cal.calibrated_score).clamp(CONF_EPS, 1.0).sqrt();
        let mut std_px = [0.0f32; 4];
        for (i, &s) in cal.box_std_px.iter().enumerate() {
            ensure_omni!(
                s.is_finite() && s >= 0.0,
                "GaussianBox::from_calibrated: box_std_px[{i}] must be finite and >= 0.0, got {s}"
            );
            std_px[i] = (f64::from(s).max(f64::from(min_std_px)) * conf_scale) as f32;
        }
        Self::from_std(cal.det, std_px, min_std_px)
    }

    /// Derive a scale- and confidence-aware [`GaussianBox`] from a plain [`Detection`]:
    /// `sigma_x = max(min_std_px, base_rel_std * width / sqrt(score))`,
    /// `sigma_y = max(min_std_px, base_rel_std * height / sqrt(score))`.
    pub fn from_detection_confidence(det: Detection, base_rel_std: f32, min_std_px: f32) -> Result<Self> {
        validate_detection(&det, "GaussianBox::from_detection_confidence")?;
        ensure_omni!(
            base_rel_std.is_finite() && base_rel_std > 0.0,
            "GaussianBox::from_detection_confidence: base_rel_std must be finite and > 0.0, got {base_rel_std}"
        );
        ensure_omni!(
            min_std_px.is_finite() && min_std_px > 0.0,
            "GaussianBox::from_detection_confidence: min_std_px must be finite and > 0.0, got {min_std_px}"
        );
        let w = (f64::from(det.bbox.x2) - f64::from(det.bbox.x1)).max(1e-6);
        let h = (f64::from(det.bbox.y2) - f64::from(det.bbox.y1)).max(1e-6);
        let inv_sqrt_s = 1.0 / f64::from(det.score).clamp(CONF_EPS, 1.0).sqrt();
        let sx = (f64::from(base_rel_std) * w * inv_sqrt_s).max(f64::from(min_std_px)) as f32;
        let sy = (f64::from(base_rel_std) * h * inv_sqrt_s).max(f64::from(min_std_px)) as f32;
        Self::from_std(det, [sx, sy, sx, sy], min_std_px)
    }

    /// Construct a predicted prior [`GaussianBox`] from an imagined [`crate::FuturePyramid`]
    /// detection, adding optional dynamics uncertainty (`dynamics_dispersion`, e.g. from
    /// [`super::PredictiveUncertainty::flow_dispersion`] or `future_feat_dispersion`) in quadrature.
    pub fn from_predicted_detection(
        det: Detection,
        dynamics_dispersion: Option<f32>,
        base_rel_std: f32,
        min_std_px: f32,
    ) -> Result<Self> {
        let mut g = Self::from_detection_confidence(det, base_rel_std, min_std_px)?;
        if let Some(disp) = dynamics_dispersion {
            ensure_omni!(
                disp.is_finite() && disp >= 0.0,
                "GaussianBox::from_predicted_detection: dynamics_dispersion must be finite and >= 0.0, got {disp}"
            );
            if disp > 0.0 {
                let w = (f64::from(det.bbox.x2) - f64::from(det.bbox.x1)).max(1e-6);
                let h = (f64::from(det.bbox.y2) - f64::from(det.bbox.y1)).max(1e-6);
                let dx_var = (f64::from(disp) * w).powi(2);
                let dy_var = (f64::from(disp) * h).powi(2);
                let add_var = |v: f32, extra: f64| -> Result<f32> {
                    let sum = f64::from(v) + extra;
                    ensure_omni!(
                        sum.is_finite() && sum <= f64::from(f32::MAX),
                        "GaussianBox::from_predicted_detection: variance overflow"
                    );
                    Ok(sum as f32)
                };
                g.var_px2[0] = add_var(g.var_px2[0], dx_var)?;
                g.var_px2[1] = add_var(g.var_px2[1], dy_var)?;
                g.var_px2[2] = add_var(g.var_px2[2], dx_var)?;
                g.var_px2[3] = add_var(g.var_px2[3], dy_var)?;
            }
        }
        Ok(g)
    }

    /// Per-side standard deviations `[sigma_x1, sigma_y1, sigma_x2, sigma_y2]` in pixels.
    #[inline]
    pub fn std_px(&self) -> [f32; 4] {
        [self.var_px2[0].sqrt(), self.var_px2[1].sqrt(), self.var_px2[2].sqrt(), self.var_px2[3].sqrt()]
    }
}

/// Configuration for precision-weighted Kalman / information-filter temporal box fusion.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct KalmanBoxFusionConfig {
    /// Mahalanobis chi-squared gating threshold `tau_gate > 0` (`d_M^2 <= tau_gate`).
    /// Defaults to [`CHI2_4DOF_99`] (`13.2767`, 99% confidence for 4-DOF box coordinates).
    pub tau_gate: f32,
    /// Optional minimum geometric IoU in `[0.0, 1.0]` required in addition to Mahalanobis gating
    /// (default `0.0`, relying purely on uncertainty-calibrated `d_M^2 <= tau_gate`).
    pub min_iou: f32,
    /// Minimum coordinate standard deviation floor in pixels (`> 0.0`, default `1.0`).
    pub min_std_px: f32,
    /// Relative coordinate std at `score = 1.0` when inferring `sigma_obs` from plain [`Detection`]s.
    pub obs_base_rel_std: f32,
    /// Relative coordinate std at `score = 1.0` when inferring `sigma_pred` from plain anticipated [`Detection`]s.
    pub pred_base_rel_std: f32,
    /// When `true`, emit unmatched confident anticipated priors during full occlusion (default `true`).
    pub emit_unmatched_priors: bool,
    /// Score multiplier in `(0.0, 1.0]` applied to unmatched anticipated priors coasted across occlusion.
    pub occlusion_coast_score_decay: f32,
    /// Minimum decayed score in `[0.0, 1.0]` required to emit a coasted prior box during occlusion.
    pub min_coast_score: f32,
}

impl Default for KalmanBoxFusionConfig {
    fn default() -> Self {
        Self {
            tau_gate: CHI2_4DOF_99,
            min_iou: 0.0,
            min_std_px: 1.0,
            obs_base_rel_std: 0.08,
            pred_base_rel_std: 0.10,
            emit_unmatched_priors: true,
            occlusion_coast_score_decay: 0.85,
            min_coast_score: 0.25,
        }
    }
}

impl KalmanBoxFusionConfig {
    builder_setters! {
        /// Set the 4-DOF Mahalanobis chi-squared innovation gate `tau_gate > 0.0`.
        with_tau_gate(tau_gate: f32);
        /// Set an optional extra geometric IoU floor in `[0.0, 1.0]`.
        with_min_iou(min_iou: f32);
        /// Set the minimum per-side standard deviation floor in pixels (`> 0.0`).
        with_min_std_px(min_std_px: f32);
        /// Set the base relative std for confidence-derived observed box uncertainty (`> 0.0`).
        with_obs_base_rel_std(obs_base_rel_std: f32);
        /// Set the base relative std for confidence-derived predicted box uncertainty (`> 0.0`).
        with_pred_base_rel_std(pred_base_rel_std: f32);
        /// Enable or disable coasting unmatched confident priors across full occlusions.
        with_emit_unmatched_priors(emit_unmatched_priors: bool);
        /// Set the score decay multiplier `(0.0, 1.0]` for coasted priors.
        with_occlusion_coast_score_decay(occlusion_coast_score_decay: f32);
        /// Set the minimum decayed score `[0.0, 1.0]` to emit a coasted prior.
        with_min_coast_score(min_coast_score: f32);
    }

    /// Validate all fusion thresholds and scale parameters.
    pub fn validate(&self) -> Result<()> {
        const C: &str = "KalmanBoxFusionConfig";
        ensure_omni!(
            self.tau_gate.is_finite() && self.tau_gate > 0.0,
            "{C}: tau_gate must be finite and > 0.0, got {}",
            self.tau_gate
        );
        ensure_omni!(
            self.min_iou.is_finite() && (0.0..=1.0).contains(&self.min_iou),
            "{C}: min_iou must be finite in [0.0, 1.0], got {}",
            self.min_iou
        );
        ensure_omni!(
            self.min_std_px.is_finite() && self.min_std_px > 0.0,
            "{C}: min_std_px must be finite and > 0.0, got {}",
            self.min_std_px
        );
        ensure_omni!(
            self.obs_base_rel_std.is_finite() && self.obs_base_rel_std > 0.0,
            "{C}: obs_base_rel_std must be finite and > 0.0, got {}",
            self.obs_base_rel_std
        );
        ensure_omni!(
            self.pred_base_rel_std.is_finite() && self.pred_base_rel_std > 0.0,
            "{C}: pred_base_rel_std must be finite and > 0.0, got {}",
            self.pred_base_rel_std
        );
        ensure_omni!(
            self.occlusion_coast_score_decay.is_finite()
                && self.occlusion_coast_score_decay > 0.0
                && self.occlusion_coast_score_decay <= 1.0,
            "{C}: occlusion_coast_score_decay must be finite in (0.0, 1.0], got {}",
            self.occlusion_coast_score_decay
        );
        ensure_omni!(
            self.min_coast_score.is_finite() && (0.0..=1.0).contains(&self.min_coast_score),
            "{C}: min_coast_score must be finite in [0.0, 1.0], got {}",
            self.min_coast_score
        );
        Ok(())
    }
}

/// Exact 4-DOF squared Mahalanobis innovation distance between two diagonal Gaussian boxes:
/// `d_M^2 = sum_{i=0..4} (b_a[i] - b_b[i])^2 / (var_a[i] + var_b[i])`.
pub fn gaussian_box_mahalanobis_sq(a: &GaussianBox, b: &GaussianBox) -> f64 {
    let ba = a.det.bbox.to_array();
    let bb = b.det.bbox.to_array();
    let mut sum = 0.0f64;
    for i in 0..4 {
        let diff = f64::from(ba[i]) - f64::from(bb[i]);
        let innov_var = f64::from(a.var_px2[i]) + f64::from(b.var_px2[i]);
        sum += (diff * diff) / innov_var;
    }
    sum
}

/// Exact squared 2-Wasserstein distance between two axis-aligned Gaussian boxes
/// `N(b_a, diag(var_a))` and `N(b_b, diag(var_b))`:
/// `W_2^2 = ||b_a - b_b||_2^2 + sum_{i=0..4} (sqrt(var_a[i]) - sqrt(var_b[i]))^2`.
pub fn gaussian_box_w2_sq(a: &GaussianBox, b: &GaussianBox) -> f64 {
    let ba = a.det.bbox.to_array();
    let bb = b.det.bbox.to_array();
    let mut sum = 0.0f64;
    for i in 0..4 {
        let dm = f64::from(ba[i]) - f64::from(bb[i]);
        let ds = f64::from(a.var_px2[i]).sqrt() - f64::from(b.var_px2[i]).sqrt();
        sum += dm * dm + ds * ds;
    }
    sum
}

/// Result of pairwise precision-weighted Gaussian information fusion ([`fuse_gaussian_box_pair`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FusedBoxPair {
    /// Posterior [`GaussianBox`] (equals `obs` unchanged when `gated_in == false`).
    pub fused: GaussianBox,
    /// Squared 4-DOF Mahalanobis innovation distance `d_M^2`.
    pub mahalanobis_sq: f32,
    /// Squared 2-Wasserstein distance `W_2^2` between `obs` and `pred`.
    pub w2_sq: f32,
    /// `true` iff `obs.class == pred.class` and `d_M^2 <= tau_gate` (so fusion was applied).
    pub gated_in: bool,
}

/// Fuse one observed [`GaussianBox`] `(b_obs, Sigma_obs)` with one predicted prior [`GaussianBox`]
/// `(b_pred, Sigma_pred)` via exact Gaussian information filtering with Mahalanobis gating
/// (`d_M^2 <= tau_gate`).
///
/// - When classes differ or `d_M^2 > tau_gate`, returns `obs` completely unmodified (`gated_in = false`)
///   so sudden motion or teleportation is never smeared.
/// - When `d_M^2 <= tau_gate`, computes `Lambda_post = Lambda_obs + Lambda_pred` and
///   `b_post = Lambda_post^{-1} (Lambda_obs b_obs + Lambda_pred b_pred)` in `f64`, falling back to
///   isotropic per-axis precision only if extreme asymmetric variances would invert `x1 >= x2` or
///   `y1 >= y2`.
pub fn fuse_gaussian_box_pair(obs: &GaussianBox, pred: &GaussianBox, tau_gate: f32) -> Result<FusedBoxPair> {
    validate_detection(&obs.det, "fuse_gaussian_box_pair(obs)")?;
    validate_detection(&pred.det, "fuse_gaussian_box_pair(pred)")?;
    ensure_omni!(
        tau_gate.is_finite() && tau_gate > 0.0,
        "fuse_gaussian_box_pair: tau_gate must be finite and > 0.0, got {tau_gate}"
    );
    for (i, (&vo, &vp)) in obs.var_px2.iter().zip(&pred.var_px2).enumerate() {
        ensure_omni!(
            vo.is_finite() && vo > 0.0 && vp.is_finite() && vp > 0.0,
            "fuse_gaussian_box_pair: variances at side {i} must be finite and > 0.0 (obs={vo}, pred={vp})"
        );
    }

    let dm2 = gaussian_box_mahalanobis_sq(obs, pred);
    let w2 = gaussian_box_w2_sq(obs, pred);
    if obs.det.class != pred.det.class || dm2 > f64::from(tau_gate) {
        return Ok(FusedBoxPair {
            fused: *obs,
            mahalanobis_sq: dm2 as f32,
            w2_sq: w2 as f32,
            gated_in: false,
        });
    }

    let bo = obs.det.bbox.to_array();
    let bp = pred.det.bbox.to_array();
    let mut lam_obs = [0.0f64; 4];
    let mut lam_pred = [0.0f64; 4];
    let mut b_post = [0.0f64; 4];
    let mut var_post = [0.0f64; 4];

    for i in 0..4 {
        let lo = 1.0 / f64::from(obs.var_px2[i]);
        let lp = 1.0 / f64::from(pred.var_px2[i]);
        let lpost = lo + lp;
        lam_obs[i] = lo;
        lam_pred[i] = lp;
        var_post[i] = 1.0 / lpost;
        b_post[i] = (lo * f64::from(bo[i]) + lp * f64::from(bp[i])) / lpost;
    }

    // Preserve strict positive area even under extreme asymmetric per-side variances by falling
    // back on any inverted axis to equalized (convex) axis precision.
    for (lo_idx, hi_idx) in [(0usize, 2usize), (1usize, 3usize)] {
        if !b_post[lo_idx].is_finite() || !b_post[hi_idx].is_finite() || b_post[lo_idx] >= b_post[hi_idx] {
            let lo_axis = 0.5 * (lam_obs[lo_idx] + lam_obs[hi_idx]);
            let lp_axis = 0.5 * (lam_pred[lo_idx] + lam_pred[hi_idx]);
            let lpost_axis = lo_axis + lp_axis;
            let v_axis = 1.0 / lpost_axis;
            b_post[lo_idx] = (lo_axis * f64::from(bo[lo_idx]) + lp_axis * f64::from(bp[lo_idx])) / lpost_axis;
            b_post[hi_idx] = (lo_axis * f64::from(bo[hi_idx]) + lp_axis * f64::from(bp[hi_idx])) / lpost_axis;
            var_post[lo_idx] = v_axis;
            var_post[hi_idx] = v_axis;
        }
    }

    let total_lo: f64 = lam_obs.iter().sum();
    let total_lp: f64 = lam_pred.iter().sum();
    let obs_weight = total_lo / (total_lo + total_lp);
    let score = (obs_weight * f64::from(obs.det.score) + (1.0 - obs_weight) * f64::from(pred.det.score))
        .clamp(0.0, 1.0) as f32;

    let bbox = Xyxy::new(b_post[0] as f32, b_post[1] as f32, b_post[2] as f32, b_post[3] as f32);
    let var_f32 = [
        (var_post[0] as f32).max(f32::MIN_POSITIVE),
        (var_post[1] as f32).max(f32::MIN_POSITIVE),
        (var_post[2] as f32).max(f32::MIN_POSITIVE),
        (var_post[3] as f32).max(f32::MIN_POSITIVE),
    ];
    let final_box = if valid_box(bbox) { bbox } else { obs.det.bbox };
    Ok(FusedBoxPair {
        fused: GaussianBox {
            det: Detection { bbox: final_box, score, class: obs.det.class },
            var_px2: var_f32,
        },
        mahalanobis_sq: dm2 as f32,
        w2_sq: w2 as f32,
        gated_in: true,
    })
}

/// Provenance of one box returned by frame-level temporal information fusion.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum TemporalFusionSource {
    /// Observed and anticipated boxes matched within `d_M^2 <= tau_gate` and fused.
    Fused {
        /// Index into the input `observed` slice.
        obs_index: usize,
        /// Index into the input `anticipated` slice.
        pred_index: usize,
        /// Squared 4-DOF Mahalanobis distance `d_M^2`.
        mahalanobis_sq: f32,
        /// Squared 2-Wasserstein distance `W_2^2`.
        w2_sq: f32,
    },
    /// Observed detection kept untouched (either no same-class prior or gated out by `d_M^2 > tau_gate`).
    ObservedOnly {
        /// Index into the input `observed` slice.
        obs_index: usize,
        /// `true` if a same-class anticipated box existed but failed the Mahalanobis/IoU gate.
        gated_out: bool,
    },
    /// Unmatched anticipated prior coasted forward across an occlusion drop.
    PriorCoasted {
        /// Index into the input `anticipated` slice.
        pred_index: usize,
    },
}

/// One fused or carried detection box returned by [`fuse_temporal_gaussian_boxes`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FusedTemporalBox {
    /// Posterior [`GaussianBox`] (detection + posterior per-side variances).
    pub gaussian: GaussianBox,
    /// Origin and gating diagnostics of this output box.
    pub source: TemporalFusionSource,
}

/// Complete frame-level output of [`fuse_temporal_gaussian_boxes`] and [`fuse_temporal_detections`].
#[derive(Debug, Clone, PartialEq)]
pub struct KalmanBoxFusionOutput {
    /// Output boxes sorted deterministically by descending score.
    pub boxes: Vec<FusedTemporalBox>,
    /// Number of matched `(observed, anticipated)` pairs fused inside `d_M^2 <= tau_gate`.
    pub matched_count: usize,
    /// Number of observed detections that had a same-class prior rejected by the gate (`d_M^2 > tau_gate`).
    pub gated_out_count: usize,
    /// Number of unmatched anticipated priors coasted across occlusion.
    pub coasted_count: usize,
}

impl KalmanBoxFusionOutput {
    /// Extract the fused/coasted [`Detection`]s in descending score order.
    pub fn detections(&self) -> Vec<Detection> {
        self.boxes.iter().map(|b| b.gaussian.det).collect()
    }
}

/// Fuse a frame of observed [`GaussianBox`]es with anticipated [`crate::FuturePyramid`]
/// [`GaussianBox`]es using exact one-to-one Mahalanobis-gated Gaussian information fusion.
///
/// Same-class pairs satisfying `d_M^2 <= cfg.tau_gate` (and `iou >= cfg.min_iou`) are matched
/// greedily in ascending `d_M^2` order with deterministic tie-breaking. Unmatched observed boxes
/// are kept verbatim (protecting sudden motion / teleportation and newly entering objects). When
/// `cfg.emit_unmatched_priors` is enabled, confident unmatched anticipated boxes are coasted with
/// decayed scores and inflated variances to bridge full occlusions.
pub fn fuse_temporal_gaussian_boxes(
    observed: &[GaussianBox],
    anticipated: &[GaussianBox],
    cfg: &KalmanBoxFusionConfig,
) -> Result<KalmanBoxFusionOutput> {
    cfg.validate()?;
    for (i, g) in observed.iter().enumerate() {
        validate_detection(&g.det, &format!("fuse_temporal_gaussian_boxes(observed[{i}])"))?;
        for &v in &g.var_px2 {
            ensure_omni!(
                v.is_finite() && v > 0.0,
                "fuse_temporal_gaussian_boxes: observed[{i}] has invalid variance {v}"
            );
        }
    }
    for (i, g) in anticipated.iter().enumerate() {
        validate_detection(&g.det, &format!("fuse_temporal_gaussian_boxes(anticipated[{i}])"))?;
        for &v in &g.var_px2 {
            ensure_omni!(
                v.is_finite() && v > 0.0,
                "fuse_temporal_gaussian_boxes: anticipated[{i}] has invalid variance {v}"
            );
        }
    }

    let tau_f64 = f64::from(cfg.tau_gate);
    let min_iou_f64 = f64::from(cfg.min_iou);

    let mut candidates: Vec<(f64, usize, usize)> = Vec::new();
    for (oi, obs) in observed.iter().enumerate() {
        for (pi, pred) in anticipated.iter().enumerate() {
            if obs.det.class != pred.det.class {
                continue;
            }
            let dm2 = gaussian_box_mahalanobis_sq(obs, pred);
            if dm2 <= tau_f64
                && (min_iou_f64 == 0.0 || box_iou_f64(obs.det.bbox, pred.det.bbox) >= min_iou_f64)
            {
                candidates.push((dm2, oi, pi));
            }
        }
    }
    candidates.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)).then_with(|| a.2.cmp(&b.2)));

    let mut obs_used = vec![false; observed.len()];
    let mut pred_used = vec![false; anticipated.len()];
    let mut boxes = Vec::with_capacity(observed.len() + anticipated.len());
    let mut matched_count = 0usize;

    for (_, oi, pi) in candidates {
        if obs_used[oi] || pred_used[pi] {
            continue;
        }
        obs_used[oi] = true;
        pred_used[pi] = true;
        let pair = fuse_gaussian_box_pair(&observed[oi], &anticipated[pi], cfg.tau_gate)?;
        debug_assert!(pair.gated_in);
        matched_count += 1;
        boxes.push(FusedTemporalBox {
            gaussian: pair.fused,
            source: TemporalFusionSource::Fused {
                obs_index: oi,
                pred_index: pi,
                mahalanobis_sq: pair.mahalanobis_sq,
                w2_sq: pair.w2_sq,
            },
        });
    }

    let mut gated_out_count = 0usize;
    for (oi, obs) in observed.iter().enumerate() {
        if !obs_used[oi] {
            // Only mark as gated out if an unmatched same-class prior remained (which necessarily
            // failed the Mahalanobis/IoU gate; otherwise it would have matched in `candidates`).
            let gated_out =
                anticipated.iter().enumerate().any(|(pi, p)| !pred_used[pi] && p.det.class == obs.det.class);
            if gated_out {
                gated_out_count += 1;
            }
            boxes.push(FusedTemporalBox {
                gaussian: *obs,
                source: TemporalFusionSource::ObservedOnly { obs_index: oi, gated_out },
            });
        }
    }

    let mut coasted_count = 0usize;
    if cfg.emit_unmatched_priors {
        let decay = f64::from(cfg.occlusion_coast_score_decay);
        let var_inflate = 1.0 / decay;
        for (pi, pred) in anticipated.iter().enumerate() {
            if pred_used[pi] {
                continue;
            }
            let coast_score = (f64::from(pred.det.score) * decay).clamp(0.0, 1.0) as f32;
            if coast_score >= cfg.min_coast_score {
                let mut coast_var = pred.var_px2;
                for v in &mut coast_var {
                    *v = (f64::from(*v) * var_inflate).min(f64::from(f32::MAX)) as f32;
                }
                coasted_count += 1;
                boxes.push(FusedTemporalBox {
                    gaussian: GaussianBox {
                        det: Detection { score: coast_score, ..pred.det },
                        var_px2: coast_var,
                    },
                    source: TemporalFusionSource::PriorCoasted { pred_index: pi },
                });
            }
        }
    }

    boxes.sort_by(|a, b| {
        b.gaussian
            .det
            .score
            .total_cmp(&a.gaussian.det.score)
            .then_with(|| a.gaussian.det.class.cmp(&b.gaussian.det.class))
            .then_with(|| a.gaussian.det.bbox.x1.total_cmp(&b.gaussian.det.bbox.x1))
            .then_with(|| a.gaussian.det.bbox.y1.total_cmp(&b.gaussian.det.bbox.y1))
    });

    Ok(KalmanBoxFusionOutput { boxes, matched_count, gated_out_count, coasted_count })
}

/// Convenience wrapper fusing plain current-frame [`Detection`]s with anticipated
/// [`crate::FuturePyramid`] [`Detection`]s by inferring per-side Gaussian variances from box scale,
/// detection confidence, and optional `dynamics_dispersion`.
pub fn fuse_temporal_detections(
    observed: &[Detection],
    anticipated: &[Detection],
    dynamics_dispersion: Option<f32>,
    cfg: &KalmanBoxFusionConfig,
) -> Result<KalmanBoxFusionOutput> {
    cfg.validate()?;
    let obs_g: Vec<GaussianBox> = observed
        .iter()
        .map(|&d| GaussianBox::from_detection_confidence(d, cfg.obs_base_rel_std, cfg.min_std_px))
        .collect::<Result<_>>()?;
    let pred_g: Vec<GaussianBox> = anticipated
        .iter()
        .map(|&d| {
            GaussianBox::from_predicted_detection(
                d,
                dynamics_dispersion,
                cfg.pred_base_rel_std,
                cfg.min_std_px,
            )
        })
        .collect::<Result<_>>()?;
    fuse_temporal_gaussian_boxes(&obs_g, &pred_g, cfg)
}

#[cfg(test)]
mod tests {
    use folo_core::rng::Rng;

    use super::*;

    fn make_det(x1: f32, y1: f32, x2: f32, y2: f32, score: f32, class: u32) -> Detection {
        Detection { bbox: Xyxy::new(x1, y1, x2, y2), score, class }
    }

    #[test]
    fn exact_precision_weighted_information_fusion_and_variance_reduction() -> Result<()> {
        let obs = GaussianBox::new(make_det(10.0, 20.0, 30.0, 40.0, 0.4, 1), [16.0, 9.0, 16.0, 9.0])?;
        let pred = GaussianBox::new(make_det(14.0, 22.0, 34.0, 42.0, 0.9, 1), [4.0, 9.0, 4.0, 9.0])?;
        let res = fuse_gaussian_box_pair(&obs, &pred, CHI2_4DOF_99)?;
        assert!(res.gated_in);
        // x-sides: lam_obs = 1/16, lam_pred = 1/4 => weights (0.2, 0.8), var_post = 16/5 = 3.2
        // y-sides: lam_obs = 1/9, lam_pred = 1/9 => weights (0.5, 0.5), var_post = 4.5
        let b = res.fused.det.bbox;
        assert!((b.x1 - 13.2).abs() < 1e-5, "x1={}", b.x1);
        assert!((b.y1 - 21.0).abs() < 1e-5, "y1={}", b.y1);
        assert!((b.x2 - 33.2).abs() < 1e-5, "x2={}", b.x2);
        assert!((b.y2 - 41.0).abs() < 1e-5, "y2={}", b.y2);
        assert!((res.fused.var_px2[0] - 3.2).abs() < 1e-5);
        assert!((res.fused.var_px2[1] - 4.5).abs() < 1e-5);
        // Posterior variance strictly smaller than both inputs on every side.
        for i in 0..4 {
            assert!(res.fused.var_px2[i] < obs.var_px2[i].min(pred.var_px2[i]));
        }
        // d_M^2 = 4^2/20 + 2^2/18 + 4^2/20 + 2^2/18 = 0.8 + 2/9 + 0.8 + 2/9 = 2.04444...
        let expected_dm2 = 16.0 / 20.0 + 4.0 / 18.0 + 16.0 / 20.0 + 4.0 / 18.0;
        assert!((res.mahalanobis_sq - expected_dm2).abs() < 1e-5);
        // W_2^2 = (16+4+16+4) + ((4-2)^2 + 0 + (4-2)^2 + 0) = 40 + 8 = 48.0
        assert!((res.w2_sq - 48.0).abs() < 1e-5);
        Ok(())
    }

    #[test]
    fn mahalanobis_gating_prevents_smearing_on_teleportation_or_class_mismatch() -> Result<()> {
        let obs_teleported =
            GaussianBox::new(make_det(200.0, 200.0, 220.0, 220.0, 0.95, 0), [4.0, 4.0, 4.0, 4.0])?;
        let pred_old = GaussianBox::new(make_det(20.0, 20.0, 40.0, 40.0, 0.90, 0), [4.0, 4.0, 4.0, 4.0])?;
        let res = fuse_gaussian_box_pair(&obs_teleported, &pred_old, CHI2_4DOF_99)?;
        assert!(!res.gated_in);
        assert!(res.mahalanobis_sq > CHI2_4DOF_99);
        assert_eq!(res.fused, obs_teleported, "gated-out box must remain bit-exact untouched");

        let wrong_class = GaussianBox::new(make_det(20.0, 20.0, 40.0, 40.0, 0.90, 2), [4.0, 4.0, 4.0, 4.0])?;
        let res_cls = fuse_gaussian_box_pair(&obs_teleported, &wrong_class, 1e9)?;
        assert!(!res_cls.gated_in);
        assert_eq!(res_cls.fused, obs_teleported);
        Ok(())
    }

    #[test]
    fn asymmetric_variances_on_thin_box_never_invert_geometry() -> Result<()> {
        let obs = GaussianBox::new(make_det(10.0, 0.0, 11.0, 10.0, 0.5, 0), [100.0, 4.0, 0.01, 4.0])?;
        let pred = GaussianBox::new(make_det(12.0, 0.0, 14.0, 10.0, 0.8, 0), [1.0, 4.0, 100.0, 4.0])?;
        let res = fuse_gaussian_box_pair(&obs, &pred, CHI2_4DOF_99)?;
        assert!(res.gated_in);
        assert!(valid_box(res.fused.det.bbox), "fused box inverted: {:?}", res.fused.det.bbox);
        Ok(())
    }

    #[test]
    fn calibrated_detection_dfl_spread_and_dynamics_dispersion_wire_cleanly() -> Result<()> {
        let cal = CalibratedDetection {
            det: make_det(10.0, 10.0, 30.0, 30.0, 0.25, 0),
            raw_score: 0.30,
            calibrated_score: 0.25,
            dfl_entropy: 1.2,
            box_std_px: [2.0, 3.0, 2.0, 3.0],
            ensemble_agreement: Some(0.5),
            reliable: true,
        };
        let obs = GaussianBox::from_calibrated(&cal, 1.0)?;
        // conf_scale = 1 / sqrt(0.25) = 2.0 -> std = [4, 6, 4, 6] -> var = [16, 36, 16, 36].
        assert!((obs.var_px2[0] - 16.0).abs() < 1e-4);
        assert!((obs.var_px2[1] - 36.0).abs() < 1e-4);

        let pred_sharp = GaussianBox::from_predicted_detection(
            make_det(12.0, 12.0, 32.0, 32.0, 0.9, 0),
            Some(0.0),
            0.1,
            1.0,
        )?;
        let pred_blur = GaussianBox::from_predicted_detection(
            make_det(12.0, 12.0, 32.0, 32.0, 0.9, 0),
            Some(0.5),
            0.1,
            1.0,
        )?;
        for i in 0..4 {
            assert!(pred_blur.var_px2[i] > pred_sharp.var_px2[i]);
        }
        Ok(())
    }

    #[test]
    fn occlusion_stress_trajectory_beats_noisy_obs_and_recovers_full_dropout() -> Result<()> {
        // Simulate a 40-frame constant-velocity trajectory with:
        // - frames 10..20: severe partial occlusion (high obs noise std=8px, low obs conf=0.15)
        // - frames 20..25: full occlusion (obs dropped completely; anticipated prior carries track)
        // - frame 30: genuine sudden teleport (+120px jump); gate must reject stale prior without smearing!
        let mut rng = Rng::seed(2316);
        let cfg = KalmanBoxFusionConfig::default();
        let (mut obs_err_partial, mut fused_err_partial) = (0.0f64, 0.0f64);
        let mut partial_frames = 0usize;
        let mut full_occ_recovered = 0usize;

        let mut true_x = 40.0f32;
        let mut true_y = 50.0f32;
        let (vx, vy) = (2.5f32, 0.5f32);
        let (w, h) = (24.0f32, 24.0f32);

        for frame in 0..40usize {
            if frame == 30 {
                true_x += 120.0; // Sudden genuine teleport!
            } else if frame > 0 {
                true_x += vx;
                true_y += vy;
            }
            let gt = Xyxy::new(true_x, true_y, true_x + w, true_y + h);
            let pred_x = if frame == 30 { true_x - 120.0 + vx } else { true_x };
            let pred_box = Xyxy::new(
                pred_x + rng.normal() * 1.2,
                true_y + rng.normal() * 1.2,
                pred_x + w + rng.normal() * 1.2,
                true_y + h + rng.normal() * 1.2,
            );
            let pred =
                GaussianBox::from_std(Detection { bbox: pred_box, score: 0.88, class: 0 }, [1.5; 4], 1.0)?;

            if (20..25).contains(&frame) {
                // Total occlusion: detector drops object completely!
                let out = fuse_temporal_gaussian_boxes(&[], &[pred], &cfg)?;
                assert_eq!(out.coasted_count, 1);
                assert_eq!(out.boxes.len(), 1);
                assert!(matches!(out.boxes[0].source, TemporalFusionSource::PriorCoasted { pred_index: 0 }));
                assert!(box_iou_f64(out.boxes[0].gaussian.det.bbox, gt) > 0.75);
                full_occ_recovered += 1;
            } else if frame == 30 {
                // Sudden teleport: crisp observed detection must NOT be smeared toward stale prior.
                let obs =
                    GaussianBox::from_std(Detection { bbox: gt, score: 0.95, class: 0 }, [1.2; 4], 1.0)?;
                let out = fuse_temporal_gaussian_boxes(&[obs], &[pred], &cfg)?;
                assert_eq!(out.matched_count, 0);
                assert_eq!(out.gated_out_count, 1);
                let obs_out = out
                    .boxes
                    .iter()
                    .find(|b| matches!(b.source, TemporalFusionSource::ObservedOnly { gated_out: true, .. }))
                    .expect("teleported obs preserved");
                assert_eq!(obs_out.gaussian.det.bbox, gt, "teleported box must not be smeared");
            } else if (10..20).contains(&frame) {
                // Partial occlusion: noisy observed box (std=7px) fused with crisp physics prior (std=1.5px).
                let obs_box = Xyxy::new(
                    true_x + rng.normal() * 7.0,
                    true_y + rng.normal() * 7.0,
                    true_x + w + rng.normal() * 7.0,
                    true_y + h + rng.normal() * 7.0,
                );
                let obs_box = if valid_box(obs_box) { obs_box } else { gt };
                let obs =
                    GaussianBox::from_std(Detection { bbox: obs_box, score: 0.22, class: 0 }, [7.0; 4], 1.0)?;
                let out = fuse_temporal_gaussian_boxes(&[obs], &[pred], &cfg)?;
                assert_eq!(out.matched_count, 1);
                let fused_b = out.boxes[0].gaussian.det.bbox;
                let l1 = |a: Xyxy, b: Xyxy| -> f64 {
                    a.to_array()
                        .into_iter()
                        .zip(b.to_array())
                        .map(|(u, v)| (f64::from(u) - f64::from(v)).abs())
                        .sum::<f64>()
                        * 0.25
                };
                obs_err_partial += l1(obs_box, gt);
                fused_err_partial += l1(fused_b, gt);
                partial_frames += 1;
            }
        }
        assert_eq!(full_occ_recovered, 5);
        assert_eq!(partial_frames, 10);
        let mean_obs = obs_err_partial / partial_frames as f64;
        let mean_fused = fused_err_partial / partial_frames as f64;
        assert!(
            mean_fused < mean_obs * 0.4,
            "expected Kalman fusion to cut partial-occlusion box error >2.5x: obs={mean_obs:.3}px vs fused={mean_fused:.3}px"
        );
        Ok(())
    }

    #[test]
    fn convenience_fuse_temporal_detections_and_validation() -> Result<()> {
        let cfg = KalmanBoxFusionConfig::default().with_min_iou(0.1);
        let obs = [make_det(10.0, 10.0, 34.0, 34.0, 0.30, 0)];
        let pred = [make_det(12.0, 11.0, 36.0, 35.0, 0.90, 0)];
        let out = fuse_temporal_detections(&obs, &pred, Some(0.05), &cfg)?;
        assert_eq!(out.matched_count, 1);
        assert_eq!(out.detections().len(), 1);
        assert!(out.detections()[0].score > obs[0].score);

        assert!(KalmanBoxFusionConfig::default().with_tau_gate(0.0).validate().is_err());
        assert!(KalmanBoxFusionConfig::default().with_min_iou(1.5).validate().is_err());
        assert!(GaussianBox::new(obs[0], [0.0, 1.0, 1.0, 1.0]).is_err());
        assert!(GaussianBox::from_predicted_detection(pred[0], Some(1e30), 0.1, 1.0).is_err());
        let tiny = GaussianBox::new(obs[0], [f32::MIN_POSITIVE; 4])?;
        let tiny_fused = fuse_gaussian_box_pair(&tiny, &tiny, CHI2_4DOF_99)?;
        assert!(tiny_fused.fused.var_px2.iter().all(|&v| v.is_finite() && v >= f32::MIN_POSITIVE));
        Ok(())
    }
}
