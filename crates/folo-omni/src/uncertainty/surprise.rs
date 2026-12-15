//! Per-level surprise telemetry, blackout vs. prior-mismatch separation, and on-device
//! reliability gating helpers for [`crate::PredictiveFusionGate`].

use folo_core::{DType, Device, Tensor};
use folo_data::Image;

use crate::error::{Result, ensure_omni};
use crate::model::{FuturePyramid, OmniNeckFeatures, PredictiveFusionGate};

use super::{FusionReliabilityPolicy, PredictiveUncertainty};

/// Numerical stabilizer added to observation-norm denominators when computing relative surprise
/// and observation energy ratios.
pub const SURPRISE_EPS: f32 = 1e-6;

/// Default exponential moving average smoothing factor for healthy observation baselines.
pub const DEFAULT_EMA_ALPHA: f32 = 0.1;

/// Canonical length of the device-resident [`crate::PredictiveFusionGate`] telemetry vector:
/// `[diff_l1_p3, diff_l1_p4, diff_l1_p5, obs_l1_p3, obs_l1_p4, obs_l1_p5, gate_p3, gate_p4, gate_p5]`.
pub const TELEMETRY_LEN: usize = 9;

/// Length of the packed device-resident reliability parameter vector passed into GPU `ForwardPlans`:
/// `[ema_p3, ema_p4, ema_p5, has_ema, frame_energy_ratio, max_surprise_rel, min_obs_energy_ratio, soft_attenuate]`.
pub(crate) const RELIABILITY_PARAM_LEN: usize = 8;

/// Fast single-pass mean pixel luminance energy in `[0.0, 1.0]` for an RGB `Image`.
///
/// Drops sharply toward `0.0` under camera blackouts and severe low-light degradation while
/// remaining healthy on clean frames (including scene cuts).
pub fn image_frame_energy(frame: &Image) -> f32 {
    if frame.data.is_empty() {
        return 0.0;
    }
    let sum: u64 = frame.data.iter().map(|&b| u64::from(b)).sum();
    (sum as f64 / (frame.data.len() as f64 * 255.0)) as f32
}

/// Construct a [`PredictiveUncertainty`] snapshot for a frame where no prior was active
/// (for example frame 0 after `reset()` or reflex steps before the first `set_world_prior`).
pub fn no_prior_uncertainty(obs_energy_ratio: f32) -> PredictiveUncertainty {
    let ratio = if obs_energy_ratio.is_finite() { obs_energy_ratio.max(0.0) } else { 0.0 };
    PredictiveUncertainty {
        surprise_l1: 0.0,
        surprise_rel: 0.0,
        level_surprise: [0.0; 3],
        obs_energy_ratio: ratio,
        gate_mean: [0.0; 3],
        flow_dispersion: None,
        future_feat_dispersion: None,
        reward_std: None,
        done_entropy: None,
        done_bald_mi: None,
        reliability: ratio.clamp(0.0, 1.0),
        abstained_prior: false,
        ood_flagged: false,
    }
}

/// Construct a [`PredictiveUncertainty`] snapshot for a reflex step whose cached prior was
/// auto-abstained because `prior_age_frames > policy.max_prior_age`.
pub fn stale_prior_uncertainty(obs_energy_ratio: f32) -> PredictiveUncertainty {
    let ratio = if obs_energy_ratio.is_finite() { obs_energy_ratio.max(0.0) } else { 0.0 };
    PredictiveUncertainty {
        surprise_l1: 0.0,
        surprise_rel: 0.0,
        level_surprise: [0.0; 3],
        obs_energy_ratio: ratio,
        gate_mean: [0.0; 3],
        flow_dispersion: None,
        future_feat_dispersion: None,
        reward_std: None,
        done_entropy: None,
        done_bald_mi: None,
        reliability: 0.0,
        abstained_prior: true,
        ood_flagged: false,
    }
}

/// Pure evaluation of surprise, observation energy ratio, OOD/blackout classification, and
/// `gamma` reliability scale from per-level norms `[p3, p4, p5]` and running EMA baselines.
///
/// Blackout / low-light separation:
/// - When `obs_energy_ratio < policy.min_obs_energy_ratio`, the sensor observation is degraded
///   (blackout/low-light), so fusion stays OPEN (`scale = 1.0`, `!abstained_prior`, `!ood_flagged`).
/// - When `obs_energy_ratio >= policy.min_obs_energy_ratio` and `surprise_rel > policy.max_surprise_rel`,
///   the observation is healthy but disagrees with the prior (scene cut / OOD / wrong prior), so
///   the gate abstains (`scale = 0.0`, `abstained_prior = true`, `ood_flagged = true`).
pub fn compute_surprise_and_gating(
    diff_l1: [f32; 3],
    obs_l1: [f32; 3],
    gate_mean: [f32; 3],
    ema_obs_norm: Option<[f32; 3]>,
    frame_energy_ratio: Option<f32>,
    policy: &FusionReliabilityPolicy,
) -> (PredictiveUncertainty, f32) {
    let obs_all_finite = obs_l1.iter().all(|v| v.is_finite() && *v >= 0.0);
    let diff_all_finite = diff_l1.iter().all(|v| v.is_finite() && *v >= 0.0);
    let gate_clean = [
        if gate_mean[0].is_finite() { gate_mean[0].clamp(0.0, 1.0) } else { 0.0 },
        if gate_mean[1].is_finite() { gate_mean[1].clamp(0.0, 1.0) } else { 0.0 },
        if gate_mean[2].is_finite() { gate_mean[2].clamp(0.0, 1.0) } else { 0.0 },
    ];

    let neck_energy_ratio = if !obs_all_finite {
        0.0
    } else {
        match ema_obs_norm {
            Some(ema) => {
                ((obs_l1[0] / (ema[0] + SURPRISE_EPS))
                    + (obs_l1[1] / (ema[1] + SURPRISE_EPS))
                    + (obs_l1[2] / (ema[2] + SURPRISE_EPS)))
                    / 3.0
            }
            None => {
                ((obs_l1[0] / (obs_l1[0] + SURPRISE_EPS))
                    + (obs_l1[1] / (obs_l1[1] + SURPRISE_EPS))
                    + (obs_l1[2] / (obs_l1[2] + SURPRISE_EPS)))
                    / 3.0
            }
        }
    };
    let obs_energy_ratio = if !neck_energy_ratio.is_finite() {
        0.0
    } else {
        match frame_energy_ratio {
            Some(fr) if fr.is_finite() => neck_energy_ratio.min(fr.max(0.0)),
            _ => neck_energy_ratio,
        }
    };

    let is_healthy = obs_all_finite && obs_energy_ratio >= policy.min_obs_energy_ratio;
    let max_s = policy.max_surprise_rel.max(SURPRISE_EPS);

    if !obs_all_finite || !diff_all_finite {
        // Fail closed on any non-finite telemetry: abstain from prior fusion and emit finite metrics.
        let uncertainty = PredictiveUncertainty {
            surprise_l1: 0.0,
            surprise_rel: 0.0,
            level_surprise: [0.0; 3],
            obs_energy_ratio,
            gate_mean: gate_clean,
            flow_dispersion: None,
            future_feat_dispersion: None,
            reward_std: None,
            done_entropy: None,
            done_bald_mi: None,
            reliability: 0.0,
            abstained_prior: true,
            ood_flagged: true,
        };
        return (uncertainty, 0.0);
    }

    let level_surprise = [
        diff_l1[0] / (obs_l1[0] + SURPRISE_EPS),
        diff_l1[1] / (obs_l1[1] + SURPRISE_EPS),
        diff_l1[2] / (obs_l1[2] + SURPRISE_EPS),
    ];
    let surprise_rel = (level_surprise[0] + level_surprise[1] + level_surprise[2]) / 3.0;
    let surprise_l1 = (diff_l1[0] + diff_l1[1] + diff_l1[2]) / 3.0;
    let ood_flagged = is_healthy && (!surprise_rel.is_finite() || surprise_rel > policy.max_surprise_rel);

    let scale = if !is_healthy {
        1.0
    } else if ood_flagged {
        0.0
    } else if policy.soft_attenuate {
        let half = (0.5 * max_s).max(SURPRISE_EPS);
        ((policy.max_surprise_rel - surprise_rel) / half).clamp(0.0, 1.0)
    } else {
        1.0
    };

    let reliability = if ood_flagged {
        if surprise_rel.is_finite() { (max_s / (surprise_rel + max_s)).clamp(0.0, 0.49) } else { 0.0 }
    } else if !is_healthy {
        let min_r = policy.min_obs_energy_ratio.max(SURPRISE_EPS);
        (0.25 + 0.5 * (obs_energy_ratio / min_r)).clamp(0.0, 0.75)
    } else {
        (1.0 - 0.5 * (surprise_rel / max_s)).clamp(0.5, 1.0)
    };

    let uncertainty = PredictiveUncertainty {
        surprise_l1: if surprise_l1.is_finite() { surprise_l1 } else { 0.0 },
        surprise_rel: if surprise_rel.is_finite() { surprise_rel } else { 0.0 },
        level_surprise: [
            if level_surprise[0].is_finite() { level_surprise[0] } else { 0.0 },
            if level_surprise[1].is_finite() { level_surprise[1] } else { 0.0 },
            if level_surprise[2].is_finite() { level_surprise[2] } else { 0.0 },
        ],
        obs_energy_ratio,
        gate_mean: gate_clean,
        flow_dispersion: None,
        future_feat_dispersion: None,
        reward_std: None,
        done_entropy: None,
        done_bald_mi: None,
        reliability,
        abstained_prior: ood_flagged || scale <= 0.0,
        ood_flagged,
    };
    (uncertainty, scale)
}

/// Running EMA baseline tracker separating sensor blackouts from prior mismatches across
/// streaming frames in [`crate::TemporalDetectEngine`] and [`crate::OmniReflexRunner`].
#[derive(Debug, Clone)]
pub struct SurpriseTracker {
    ema_obs_norm: Option<[f32; 3]>,
    ema_frame_energy: Option<f32>,
    ema_alpha: f32,
}

impl Default for SurpriseTracker {
    fn default() -> Self {
        Self::new()
    }
}

impl SurpriseTracker {
    /// Create a fresh tracker with [`DEFAULT_EMA_ALPHA`].
    pub fn new() -> Self {
        Self { ema_obs_norm: None, ema_frame_energy: None, ema_alpha: DEFAULT_EMA_ALPHA }
    }

    /// Override the EMA smoothing factor `alpha` (clamped into `(0.0, 1.0]`).
    pub fn with_ema_alpha(mut self, alpha: f32) -> Self {
        self.ema_alpha = if alpha.is_finite() { alpha.clamp(1e-4, 1.0) } else { DEFAULT_EMA_ALPHA };
        self
    }

    /// Clear all running EMA baselines.
    pub fn reset(&mut self) {
        self.ema_obs_norm = None;
        self.ema_frame_energy = None;
    }

    /// Current per-level EMA observation neck norms `[ema_p3, ema_p4, ema_p5]`, if seeded.
    pub fn ema_obs_norm(&self) -> Option<[f32; 3]> {
        self.ema_obs_norm
    }

    /// Current EMA RGB frame luminance energy, if seeded.
    pub fn ema_frame_energy(&self) -> Option<f32> {
        self.ema_frame_energy
    }

    /// Directly seed EMA baselines from known clean observation norms and optional frame energy.
    pub fn seed_from_obs_and_frame(&mut self, obs_l1: [f32; 3], frame_energy: Option<f32>) {
        if obs_l1.iter().all(|v| v.is_finite() && *v > SURPRISE_EPS) {
            self.ema_obs_norm = Some(obs_l1);
        }
        if let Some(fe) = frame_energy
            && fe.is_finite()
            && fe > SURPRISE_EPS
        {
            self.ema_frame_energy = Some(fe);
        }
    }

    /// Seed EMA baselines from frame 0's raw [`OmniNeckFeatures`] and RGB [`Image`].
    pub fn seed_from_neck_and_image(&mut self, neck: &OmniNeckFeatures, frame: &Image) -> Result<()> {
        crate::engine::helpers::check_wasm_gpu_readback(
            neck.n3.device(),
            "SurpriseTracker::seed_from_neck_and_image",
        )?;
        let obs_l1 = neck_obs_l1_host(neck)?;
        let fe = image_frame_energy(frame);
        self.seed_from_obs_and_frame(obs_l1, Some(fe));
        Ok(())
    }

    /// Compute the current frame luminance energy ratio relative to `ema_frame_energy`.
    pub fn frame_energy_ratio(&self, frame_energy: f32) -> f32 {
        let fe = if frame_energy.is_finite() { frame_energy.max(0.0) } else { 0.0 };
        match self.ema_frame_energy {
            Some(ema) if ema > SURPRISE_EPS => fe / (ema + SURPRISE_EPS),
            _ => {
                // Cold start (before any healthy frame has seeded EMA): detect near-black frames
                // immediately while treating typical textured frames as healthy (~1.0).
                if fe <= 0.02 { fe / 0.25 } else { 1.0 }
            }
        }
    }

    /// Pack EMA baselines, frame energy ratio, and policy thresholds into an `[8]` `F32` device
    /// tensor for zero-sync GPU `ForwardPlans` gating.
    pub(crate) fn pack_device_params(
        &self,
        policy: &FusionReliabilityPolicy,
        frame_energy_ratio: Option<f32>,
        device: Device,
    ) -> Result<Tensor> {
        let (ema, has_ema) = match self.ema_obs_norm {
            Some(e) => (e, 1.0f32),
            None => ([1.0, 1.0, 1.0], 0.0f32),
        };
        let fr = match frame_energy_ratio {
            Some(v) if v.is_finite() => v.max(0.0),
            _ => 1e9f32,
        };
        let data = [
            ema[0],
            ema[1],
            ema[2],
            has_ema,
            fr,
            policy.max_surprise_rel,
            policy.min_obs_energy_ratio,
            if policy.soft_attenuate { 1.0 } else { 0.0 },
        ];
        let t = Tensor::from_slice(&data, [RELIABILITY_PARAM_LEN])?;
        Ok(if device.is_cpu() { t } else { t.to_device(device)? })
    }

    /// Update EMA baselines from a healthy no-prior frame (for example when a prior is absent or stale)
    /// using the active policy's `min_obs_energy_ratio` threshold.
    pub fn observe_no_prior_frame_with_min_ratio(
        &mut self,
        obs_l1: Option<[f32; 3]>,
        frame_energy: Option<f32>,
        min_obs_energy_ratio: f32,
    ) -> f32 {
        let min_r = if min_obs_energy_ratio.is_finite() { min_obs_energy_ratio.max(0.0) } else { 0.25 };
        let neck_ratio = match (obs_l1, self.ema_obs_norm) {
            (Some(o), Some(ema)) if o.iter().all(|v| v.is_finite() && *v >= 0.0) => {
                ((o[0] / (ema[0] + SURPRISE_EPS))
                    + (o[1] / (ema[1] + SURPRISE_EPS))
                    + (o[2] / (ema[2] + SURPRISE_EPS)))
                    / 3.0
            }
            (Some(o), None) if o.iter().all(|v| v.is_finite() && *v >= 0.0) => {
                ((o[0] / (o[0] + SURPRISE_EPS))
                    + (o[1] / (o[1] + SURPRISE_EPS))
                    + (o[2] / (o[2] + SURPRISE_EPS)))
                    / 3.0
            }
            (Some(_), _) => 0.0,
            (None, _) => 1.0,
        };
        let ratio = match frame_energy {
            Some(fe) => neck_ratio.min(self.frame_energy_ratio(fe)),
            None => neck_ratio,
        };
        let ratio = if ratio.is_finite() { ratio.max(0.0) } else { 0.0 };
        if let Some(o) = obs_l1
            && o.iter().all(|v| v.is_finite() && *v > SURPRISE_EPS)
            && ratio >= min_r
        {
            self.update_obs_ema(o);
        }
        if let Some(fe) = frame_energy
            && fe.is_finite()
            && fe > 0.02
            && ratio >= min_r
        {
            self.update_frame_ema(fe);
        }
        ratio
    }

    /// Update EMA baselines from a healthy no-prior frame using the default `0.25` energy threshold.
    pub fn observe_no_prior_frame(&mut self, obs_l1: Option<[f32; 3]>, frame_energy: Option<f32>) -> f32 {
        self.observe_no_prior_frame_with_min_ratio(obs_l1, frame_energy, 0.25)
    }

    /// Decode a 9-float (or 10-float with device-applied scale) telemetry array
    /// `[diff_l1_p3..5, obs_l1_p3..5, gate_p3..5, (optional applied_scale)]`, compute
    /// [`PredictiveUncertainty`] and `gamma` scale, and update EMA baselines iff the frame is
    /// healthy and not OOD-flagged.
    pub fn evaluate_and_update(
        &mut self,
        telemetry: &[f32],
        policy: &FusionReliabilityPolicy,
        frame_energy: Option<f32>,
    ) -> Result<(PredictiveUncertainty, f32)> {
        ensure_omni!(
            telemetry.len() == TELEMETRY_LEN || telemetry.len() == TELEMETRY_LEN + 1,
            "SurpriseTracker::evaluate_and_update: expected {} or {} telemetry floats, got {}",
            TELEMETRY_LEN,
            TELEMETRY_LEN + 1,
            telemetry.len()
        );
        let diff_l1 = [telemetry[0], telemetry[1], telemetry[2]];
        let obs_l1 = [telemetry[3], telemetry[4], telemetry[5]];
        let gate_mean = [telemetry[6], telemetry[7], telemetry[8]];
        let fr = frame_energy.map(|fe| self.frame_energy_ratio(fe));

        let (mut unc, mut scale) =
            compute_surprise_and_gating(diff_l1, obs_l1, gate_mean, self.ema_obs_norm, fr, policy);
        if let Some(&dev_scale) = telemetry.get(TELEMETRY_LEN) {
            if !dev_scale.is_finite() || dev_scale <= 0.0 {
                scale = 0.0;
                unc.abstained_prior = true;
            } else {
                scale = dev_scale.clamp(0.0, 1.0);
                unc.abstained_prior = false;
            }
        }

        let is_healthy = unc.obs_energy_ratio >= policy.min_obs_energy_ratio;
        if is_healthy && !unc.ood_flagged {
            if obs_l1.iter().all(|v| v.is_finite() && *v > SURPRISE_EPS) {
                self.update_obs_ema(obs_l1);
            }
            if let Some(fe) = frame_energy
                && fe.is_finite()
                && fe > SURPRISE_EPS
            {
                self.update_frame_ema(fe);
            }
        }
        Ok((unc, scale))
    }

    fn update_obs_ema(&mut self, obs_l1: [f32; 3]) {
        let a = self.ema_alpha;
        self.ema_obs_norm = Some(match self.ema_obs_norm {
            Some(prev) => [
                (1.0 - a) * prev[0] + a * obs_l1[0],
                (1.0 - a) * prev[1] + a * obs_l1[1],
                (1.0 - a) * prev[2] + a * obs_l1[2],
            ],
            None => obs_l1,
        });
    }

    fn update_frame_ema(&mut self, frame_energy: f32) {
        let a = self.ema_alpha;
        self.ema_frame_energy = Some(match self.ema_frame_energy {
            Some(prev) => (1.0 - a) * prev + a * frame_energy,
            None => frame_energy,
        });
    }
}

/// Compute device-resident `[1, 3]` `F32` neck observation norms `[mean(|n3|), mean(|n4|), mean(|n5|)]`.
pub(crate) fn neck_obs_l1_device(neck: &OmniNeckFeatures) -> Result<Tensor> {
    let m3 = neck.n3.to_dtype(DType::F32)?.abs()?.mean_all()?.reshape([1, 1])?;
    let m4 = neck.n4.to_dtype(DType::F32)?.abs()?.mean_all()?.reshape([1, 1])?;
    let m5 = neck.n5.to_dtype(DType::F32)?.abs()?.mean_all()?.reshape([1, 1])?;
    Ok(Tensor::cat(&[m3, m4, m5], 1)?)
}

/// Compute per-level `mean(|n_l|)` on host (`F32`) in ONE transfer for seeding or no-prior baseline updates.
pub(crate) fn neck_obs_l1_host(neck: &OmniNeckFeatures) -> Result<[f32; 3]> {
    let packed = neck_obs_l1_device(neck)?.to_device(Device::Cpu)?.to_vec::<f32>()?;
    Ok([packed[0], packed[1], packed[2]])
}

/// Compute the device-resident `[1, 1, 1, 1]` `F32` reliability scale tensor inside a single
/// forward pass / GPU `ForwardPlans` command list (zero host syncs), failing closed (`0.0`) on
/// any `NaN`/`Inf` telemetry without ever forming `0.0 * NaN`.
pub(crate) fn compute_device_reliability_scale(
    diff_l1: [&Tensor; 3],
    obs_l1: [&Tensor; 3],
    params: &Tensor,
) -> Result<Tensor> {
    ensure_omni!(
        params.dims() == [RELIABILITY_PARAM_LEN] && params.dtype() == DType::F32,
        "compute_device_reliability_scale: expected [{RELIABILITY_PARAM_LEN}] F32 params, got {:?} {}",
        params.dims(),
        params.dtype()
    );
    let ema0 = params.narrow(0, 0, 1)?;
    let ema1 = params.narrow(0, 1, 1)?;
    let ema2 = params.narrow(0, 2, 1)?;
    let has_ema = params.narrow(0, 3, 1)?;
    let no_ema = has_ema.rsub_scalar(1.0)?;
    let frame_ratio = params.narrow(0, 4, 1)?;
    let max_surp = params.narrow(0, 5, 1)?;
    let min_obs = params.narrow(0, 6, 1)?;
    let soft_flag = params.narrow(0, 7, 1)?;

    let s0 = diff_l1[0].reshape([1])?.div(&obs_l1[0].reshape([1])?.add_scalar(SURPRISE_EPS)?)?;
    let s1 = diff_l1[1].reshape([1])?.div(&obs_l1[1].reshape([1])?.add_scalar(SURPRISE_EPS)?)?;
    let s2 = diff_l1[2].reshape([1])?.div(&obs_l1[2].reshape([1])?.add_scalar(SURPRISE_EPS)?)?;
    let surprise_rel = s0.add(&s1)?.add(&s2)?.mul_scalar(1.0 / 3.0)?;

    let o0 = obs_l1[0].reshape([1])?;
    let o1 = obs_l1[1].reshape([1])?;
    let o2 = obs_l1[2].reshape([1])?;
    let r0 = o0.div(&ema0.mul(&has_ema)?.add(&o0.mul(&no_ema)?)?.add_scalar(SURPRISE_EPS)?)?;
    let r1 = o1.div(&ema1.mul(&has_ema)?.add(&o1.mul(&no_ema)?)?.add_scalar(SURPRISE_EPS)?)?;
    let r2 = o2.div(&ema2.mul(&has_ema)?.add(&o2.mul(&no_ema)?)?.add_scalar(SURPRISE_EPS)?)?;
    let neck_ratio = r0.add(&r1)?.add(&r2)?.mul_scalar(1.0 / 3.0)?;
    let obs_ratio = neck_ratio.minimum(&frame_ratio)?;

    let zero = surprise_rel.zeros_like()?;
    let one = zero.add_scalar(1.0)?;

    // `ge`/`le` evaluate to 0.0 on NaN, so `obs_valid` and `surprise_ok` fail closed cleanly.
    let obs_valid = neck_ratio.ge(&zero)?;
    let diff_sum = diff_l1[0].reshape([1])?.add(&diff_l1[1].reshape([1])?)?.add(&diff_l1[2].reshape([1])?)?;
    let diff_finite = diff_sum.ge(&zero)?.mul(&diff_sum.lt_scalar(f32::INFINITY)?)?;
    let is_healthy = obs_ratio.ge(&min_obs)?;
    let surprise_ok = surprise_rel.le(&max_surp)?.mul(&diff_finite)?;
    let hard_scale = is_healthy.where_cond(&surprise_ok, &one)?;

    let half_max = max_surp.mul_scalar(0.5)?.maximum_scalar(SURPRISE_EPS)?;
    let soft_raw = max_surp.sub(&surprise_rel)?.div(&half_max)?.clamp(0.0, 1.0)?;
    let soft_gated = surprise_ok.where_cond(&soft_raw, &zero)?;
    let soft_scale = is_healthy.where_cond(&soft_gated, &one)?;

    let chosen = soft_flag.where_cond(&soft_scale, &hard_scale)?;
    let safe_scale = obs_valid.mul(&diff_finite)?.where_cond(&chosen, &zero)?;
    Ok(safe_scale.reshape([1, 1, 1, 1])?)
}

/// Eager/CPU fusion helper: handles both reliability-gated and default fusion paths, including
/// stale-prior abstention and exact zero-copy return of `neck_raw` when abstained.
#[allow(clippy::too_many_arguments)]
pub(crate) fn fuse_neck_with_reliability_eager(
    gate: Option<&PredictiveFusionGate>,
    neck_raw: &OmniNeckFeatures,
    prior: Option<&FuturePyramid>,
    policy: &FusionReliabilityPolicy,
    tracker: &mut SurpriseTracker,
    frame_energy: Option<f32>,
    stale_prior: bool,
) -> Result<(OmniNeckFeatures, bool, Option<PredictiveUncertainty>)> {
    if !policy.enabled {
        return Ok(match (gate, prior) {
            (Some(g), Some(p)) if !stale_prior => (g.forward(neck_raw, p)?, true, None),
            _ => (neck_raw.clone(), false, None),
        });
    }
    policy.validate()?;
    if stale_prior {
        let obs_l1 = neck_obs_l1_host(neck_raw)?;
        let ratio = tracker.observe_no_prior_frame_with_min_ratio(
            Some(obs_l1),
            frame_energy,
            policy.min_obs_energy_ratio,
        );
        return Ok((neck_raw.clone(), false, Some(stale_prior_uncertainty(ratio))));
    }
    match (gate, prior) {
        (Some(g), Some(p)) => {
            let device = neck_raw.n3.device();
            let frame_ratio = frame_energy.map(|fe| tracker.frame_energy_ratio(fe));
            let params = tracker.pack_device_params(policy, frame_ratio, device)?;
            let (fused, telemetry_t) = g.forward_gated_with_telemetry(neck_raw, p, &params)?;
            let tele_vec = telemetry_t.to_dtype(DType::F32)?.to_device(Device::Cpu)?.to_vec::<f32>()?;
            let (unc, _scale) = tracker.evaluate_and_update(&tele_vec, policy, frame_energy)?;
            let used = !unc.abstained_prior;
            let neck_out = if unc.abstained_prior { neck_raw.clone() } else { fused };
            Ok((neck_out, used, Some(unc)))
        }
        _ => {
            let obs_l1 = neck_obs_l1_host(neck_raw)?;
            let ratio = tracker.observe_no_prior_frame_with_min_ratio(
                Some(obs_l1),
                frame_energy,
                policy.min_obs_energy_ratio,
            );
            Ok((neck_raw.clone(), false, Some(no_prior_uncertainty(ratio))))
        }
    }
}

/// Seed `tracker` on frame 0 (`reset`) when `policy.enabled`, returning the initial uncertainty snapshot.
pub(crate) fn seed_reset_uncertainty(
    policy: &FusionReliabilityPolicy,
    tracker: &mut SurpriseTracker,
    neck: &OmniNeckFeatures,
    frame: &Image,
) -> Result<Option<PredictiveUncertainty>> {
    tracker.reset();
    if !policy.enabled {
        return Ok(None);
    }
    policy.validate()?;
    let fe = image_frame_energy(frame);
    let init_ratio = tracker.frame_energy_ratio(fe);
    tracker.seed_from_neck_and_image(neck, frame)?;
    Ok(Some(no_prior_uncertainty(init_ratio)))
}

/// Prepare optional `(frame_energy, device_reliability_params)` for GPU `ForwardPlans` execution.
pub(crate) fn prepare_planned_reliability(
    policy: &FusionReliabilityPolicy,
    tracker: &SurpriseTracker,
    frame: &Image,
    has_prior: bool,
    device: Device,
) -> Result<(Option<f32>, Option<Tensor>)> {
    if !policy.enabled {
        return Ok((None, None));
    }
    policy.validate()?;
    let fe = image_frame_energy(frame);
    let params = has_prior
        .then(|| {
            let fr = tracker.frame_energy_ratio(fe);
            tracker.pack_device_params(policy, Some(fr), device)
        })
        .transpose()?;
    Ok((Some(fe), params))
}

/// Resolve downloaded GPU telemetry (if present) into `(Option<PredictiveUncertainty>, used_prior)`.
pub(crate) fn resolve_planned_telemetry(
    tele_h: Option<Vec<f32>>,
    has_prior_candidate: bool,
    stale_prior: bool,
    policy: &FusionReliabilityPolicy,
    tracker: &mut SurpriseTracker,
    frame_energy: Option<f32>,
) -> Result<(Option<PredictiveUncertainty>, bool)> {
    match tele_h {
        Some(tv) if tv.len() == 3 && policy.enabled => {
            let ratio = tracker.observe_no_prior_frame_with_min_ratio(
                Some([tv[0], tv[1], tv[2]]),
                frame_energy,
                policy.min_obs_energy_ratio,
            );
            if stale_prior {
                Ok((Some(stale_prior_uncertainty(ratio)), false))
            } else {
                Ok((Some(no_prior_uncertainty(ratio)), has_prior_candidate))
            }
        }
        Some(tv) => {
            let (unc, _scale) = tracker.evaluate_and_update(&tv, policy, frame_energy)?;
            let used = has_prior_candidate && !unc.abstained_prior;
            Ok((Some(unc), used))
        }
        None if stale_prior && policy.enabled => {
            let ratio = tracker.observe_no_prior_frame_with_min_ratio(
                None,
                frame_energy,
                policy.min_obs_energy_ratio,
            );
            Ok((Some(stale_prior_uncertainty(ratio)), false))
        }
        None if policy.enabled => {
            let ratio = tracker.observe_no_prior_frame_with_min_ratio(
                None,
                frame_energy,
                policy.min_obs_energy_ratio,
            );
            Ok((Some(no_prior_uncertainty(ratio)), has_prior_candidate))
        }
        None => Ok((None, has_prior_candidate)),
    }
}
