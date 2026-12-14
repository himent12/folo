//! Unified 8-capability Real-World Readiness Benchmark Suite for `folo-bench::omni`.
//!
//! Pure in-memory, zero-`libm`, 128-bit fingerprinted evaluator that grades any [`super::OmniEntry`]
//! across real-world deployment questions without touching `OMNI_BENCH_ENGINE_VERSION = 1`:
//!
//! 1. **Clean Detection** — unseen clean-frame `mAP@0.50`.
//! 2. **Unseen Lighting & Palette Generalization** — deterministic warm/cool/contrast/gamma shift retention.
//! 3. **Sustained Occlusion Persistence** — multi-frame full-frame blackout spans (`[1, 4, 8, 16]`) with zero
//!    ground-truth box leakage.
//! 4. **Action-Free Passive Observation** — streaming `step_observe(&frame, None)` without privileged actions.
//! 5. **Action-Free Passive Forecast** — neutral-action `step_rollout` future anticipation.
//! 6. **Scene-Cut / Prior-Mismatch Robustness** — single-frame post-cut recovery vs ghost hallucination.
//! 7. **Resolution Scaling** — multi-resolution detection accuracy (`[64, 64]`, `[128, 128]`).
//! 8. **Practical Value vs Detector+Tracker** — head-to-head sustained-occlusion delta against
//!    [`DetectorKalmanTrackerEntry`] (seeded with simulator truth on visible frames).
//!
//! Note: uncertainty calibration, multi-future diversity, and sample efficiency are not measured by
//! this synthetic probe suite (treat them as `NotEvaluated` here; use dedicated calibration,
//! multimodal, and learning-curve evaluators for those dimensions). Grades reflect the configured
//! synthetic probe thresholds rather than a blanket real-world deployment verdict.

pub mod eval;
pub mod tracker;

use std::collections::HashSet;

use folo_data::world::{ALL_ENV_NAMES, EnvConfig, PolicyKind, create_env};
use serde::{Deserialize, Serialize};

pub use folo_api::OMNI_READINESS_ENGINE_VERSION;

use super::{OmniBenchError, Result};
use crate::world::config::{validate_policy, validate_resolution};
use crate::world::{MAX_BENCH_FRAME_BYTES, MIN_WORLD_RESOLUTION};

pub use eval::{apply_lighting_shift, evaluate_omni_readiness};
pub use tracker::{DetectorKalmanTrackerEntry, KalmanTrackerConfig};

/// Default consecutive full-frame blackout occlusion gap lengths evaluated in Probe 2.
pub const DEFAULT_OCCLUSION_GAPS: [u32; 4] = [1, 4, 8, 16];

/// Default input resolutions evaluated in Probe 5 (Resolution Scaling).
pub const DEFAULT_READINESS_RESOLUTIONS: [[u32; 2]; 2] = [[64, 64], [128, 128]];

/// Maximum allowed single blackout gap length to bound memory and runtime safely.
pub const MAX_OCCLUSION_GAP: u32 = 256;

const fn is_false(b: &bool) -> bool {
    !*b
}

/// Configuration for running [`evaluate_omni_readiness`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct OmniReadinessConfig {
    /// Target environment name (any entry in [`folo_data::world::ALL_ENV_NAMES`]).
    pub env_name: String,
    /// Primary frame `[width, height]` in pixels (`32..=1024` per side; default `[64, 64]`).
    pub resolution: [u32; 2],
    /// Resolutions evaluated in Probe 5 (default `[[64, 64], [128, 128]]`).
    pub resolutions: Vec<[u32; 2]>,
    /// Number of unseen evaluation episodes per probe (`>= 1`; default `2`).
    pub episodes: usize,
    /// Number of clean warm-up context frames before streaming/blackout begins (`>= 1`; default `4`).
    pub context_len: usize,
    /// Number of scored frames per episode for lighting, passive, scene-cut, and resolution probes (`>= 1`; default `6`).
    pub eval_steps: usize,
    /// Consecutive full-frame blackout lengths scored in Probe 2 (default `[1, 4, 8, 16]`).
    pub occlusion_gaps: Vec<u32>,
    /// Deterministic scripted policy driving ground-truth trajectories (default [`PolicyKind::Mixed`]).
    pub policy: PolicyKind,
    /// Master deterministic RNG seed (default `0`).
    pub seed: u64,
    /// Force continuous action space for environments that support continuous controls (default `false`).
    #[serde(default, skip_serializing_if = "is_false")]
    pub continuous: bool,
}

impl Default for OmniReadinessConfig {
    fn default() -> Self {
        Self {
            env_name: "arena".into(),
            resolution: [64, 64],
            resolutions: DEFAULT_READINESS_RESOLUTIONS.to_vec(),
            episodes: 2,
            context_len: 4,
            eval_steps: 6,
            occlusion_gaps: DEFAULT_OCCLUSION_GAPS.to_vec(),
            policy: PolicyKind::default(),
            seed: 0,
            continuous: false,
        }
    }
}

impl OmniReadinessConfig {
    /// Validates every field of this readiness configuration and enforces bounded RGB memory usage.
    pub fn validate(&self) -> Result<()> {
        let canonical = self.canonical_env_name()?;
        if self.continuous {
            let probe = create_env(
                &canonical,
                EnvConfig {
                    resolution: [MIN_WORLD_RESOLUTION, MIN_WORLD_RESOLUTION],
                    max_steps: 1,
                    continuous: Some(true),
                    ..EnvConfig::default()
                },
            )
            .map_err(|e| OmniBenchError::Config(e.to_string()))?;
            if !probe.action_space().is_continuous() {
                return Err(OmniBenchError::Config(format!(
                    "environment `{canonical}` only supports discrete actions and does not support continuous mode"
                )));
            }
        }
        validate_resolution(self.resolution).map_err(OmniBenchError::Config)?;
        if self.resolutions.is_empty() {
            return Err(OmniBenchError::Config(
                "resolutions must contain at least one [width, height] pair".into(),
            ));
        }
        let mut seen_res = HashSet::with_capacity(self.resolutions.len());
        for &res in &self.resolutions {
            validate_resolution(res).map_err(OmniBenchError::Config)?;
            if !seen_res.insert(res) {
                return Err(OmniBenchError::Config(format!(
                    "duplicate resolution {res:?} in readiness config"
                )));
            }
        }
        if self.episodes == 0 || self.context_len == 0 || self.eval_steps == 0 {
            return Err(OmniBenchError::Config(
                "episodes, context_len, and eval_steps must each be at least 1".into(),
            ));
        }
        if self.occlusion_gaps.is_empty() {
            return Err(OmniBenchError::Config(
                "occlusion_gaps must contain at least one positive gap length".into(),
            ));
        }
        let mut seen_gaps = HashSet::with_capacity(self.occlusion_gaps.len());
        for &gap in &self.occlusion_gaps {
            if gap == 0 || gap > MAX_OCCLUSION_GAP {
                return Err(OmniBenchError::Config(format!(
                    "occlusion gap {gap} must be in 1..={MAX_OCCLUSION_GAP}"
                )));
            }
            if !seen_gaps.insert(gap) {
                return Err(OmniBenchError::Config(format!(
                    "duplicate occlusion gap {gap} in readiness config"
                )));
            }
        }
        validate_policy(&self.policy).map_err(OmniBenchError::Config)?;

        let max_gap = self.occlusion_gaps.iter().copied().max().unwrap_or(1) as usize;
        let max_horizon = self.eval_steps.max(max_gap + 2);
        let ctx_u32 = u32::try_from(self.context_len)
            .map_err(|_| OmniBenchError::Config("context_len exceeds u32::MAX".into()))?;
        let hor_u32 = u32::try_from(max_horizon)
            .map_err(|_| OmniBenchError::Config("eval_steps / occlusion gap exceeds u32::MAX".into()))?;
        if (ctx_u32 - 1).checked_add(hor_u32).and_then(|s| s.checked_add(64)).is_none() {
            return Err(OmniBenchError::Config("context_len + horizon overflows u32".into()));
        }

        // Enforce bounded RGB working-set memory across the largest probe.
        let max_res_bytes = std::iter::once(self.resolution)
            .chain(self.resolutions.iter().copied())
            .map(|r| (r[0] as u64) * (r[1] as u64) * 3)
            .max()
            .unwrap_or(0);
        let primary_bytes = (self.resolution[0] as u64) * (self.resolution[1] as u64) * 3;
        let per_ep_occ = (self.context_len as u64).checked_add(max_horizon as u64);
        let occ_bytes = per_ep_occ
            .and_then(|f| f.checked_mul(self.episodes as u64))
            .and_then(|f| f.checked_mul(primary_bytes));
        let cut_bytes = (self.context_len as u64)
            .checked_add(self.eval_steps as u64)
            .and_then(|f| f.checked_mul(self.episodes as u64))
            .and_then(|f| f.checked_mul(2))
            .and_then(|f| f.checked_mul(primary_bytes));
        let scale_bytes = (self.context_len as u64)
            .checked_add(self.eval_steps as u64)
            .and_then(|f| f.checked_mul(self.episodes as u64))
            .and_then(|f| f.checked_mul(max_res_bytes));

        let peak = occ_bytes.zip(cut_bytes).zip(scale_bytes).map(|((a, b), c)| a.max(b).max(c));
        match peak {
            Some(bytes) if bytes <= MAX_BENCH_FRAME_BYTES => Ok(()),
            _ => Err(OmniBenchError::Config(format!(
                "configured readiness RGB working set exceeds {MAX_BENCH_FRAME_BYTES} byte cap"
            ))),
        }
    }

    /// Returns the trimmed lower-case canonical environment name if supported by [`ALL_ENV_NAMES`].
    pub(crate) fn canonical_env_name(&self) -> Result<String> {
        let canonical = self.env_name.trim().to_ascii_lowercase();
        if !ALL_ENV_NAMES.contains(&canonical.as_str()) {
            return Err(OmniBenchError::Config(format!(
                "unknown omni readiness environment {:?}; available: {}",
                self.env_name,
                ALL_ENV_NAMES.join(", ")
            )));
        }
        Ok(canonical)
    }

    /// Returns sorted occlusion gaps (`>= 1`).
    pub(crate) fn sorted_occlusion_gaps(&self) -> Vec<u32> {
        let mut gaps = self.occlusion_gaps.clone();
        gaps.sort_unstable();
        gaps
    }
}
