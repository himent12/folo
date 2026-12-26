//! Configuration, defaults, and validation for the 6-axis unified Vision-World benchmark suite.

use folo_data::world::{ALL_ENV_NAMES, EnvConfig, PolicyKind, create_env};
use serde::{Deserialize, Serialize};

use super::stress::validate_stress_condition;
use super::{OmniBenchError, Result};
use crate::world::MIN_WORLD_RESOLUTION;
use crate::world::config::{validate_frame_budget_counts, validate_policy, validate_resolution};

/// Engine version of the 6-axis unified Vision-World benchmark suite.
///
/// Included in [`folo_api::OmniEvalReport::engine_version`] and [`folo_api::OmniEvalReport::fingerprint`].
/// Bump whenever episode generation, stress corruptions, or metric definitions change intentionally.
pub const OMNI_BENCH_ENGINE_VERSION: u32 = 1;

const fn is_false(b: &bool) -> bool {
    !*b
}

/// Configuration for running [`crate::omni::evaluate_omni_entry`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct OmniBenchConfig {
    /// Target environment name (any entry in [`folo_data::world::ALL_ENV_NAMES`]).
    pub env_name: String,
    /// Frame `[width, height]` in pixels (`32..=1024` per side; default `[64, 64]`).
    pub resolution: [u32; 2],
    /// Number of ground-truth evaluation episodes (`>= 1`; default `4`).
    pub episodes: usize,
    /// Number of clean warm-up context frames before rollout / live stress begins (`>= 1`; default `4`).
    pub context_len: usize,
    /// Autoregressive rollout and live stress horizon in steps (`>= 1`; default `8`).
    pub horizon: usize,
    /// 1-based future horizons scored on Axis 3 (filtered to `<= horizon`; default `[1, 2, 4, 8]`).
    pub forecast_horizons: Vec<u32>,
    /// `(condition_name, severity)` pairs evaluated on Axis 2 (default occlusion/noise/low_light at severity 3).
    pub stress_conditions: Vec<(String, u8)>,
    /// Number of counterfactual action-sensitivity branch pairs (`0` skips ACS; default `4`).
    pub counterfactual_pairs: usize,
    /// Deterministic scripted policy driving ground-truth trajectories (default [`PolicyKind::Mixed`]).
    pub policy: PolicyKind,
    /// Master deterministic RNG seed (default `0`).
    pub seed: u64,
    /// Optional closed-loop MPC evaluation episode count (`0` skips Axis 6; default `0`).
    pub eval_mpc_episodes: usize,
    /// Force continuous action space for environments that support continuous controls (default
    /// `false`, preserving each environment's default action space).
    #[serde(default, skip_serializing_if = "is_false")]
    pub continuous: bool,
    /// Evaluate unprivileged action-free autonomous rollouts (`Axis 3b`) using
    /// [`crate::omni::OmniEntry::reset_passive`] and [`crate::omni::OmniEntry::step_rollout_autonomous`]
    /// (default `false`).
    #[serde(default, skip_serializing_if = "is_false")]
    pub eval_autonomous_forecast: bool,
    /// Evaluate passive (action-free) stress detection (`Axis 2b`), passing `prev_action = None`
    /// into [`crate::omni::OmniEntry::step_observe`] (default `false`).
    #[serde(default, skip_serializing_if = "is_false")]
    pub eval_passive_stress: bool,
}

impl Default for OmniBenchConfig {
    fn default() -> Self {
        Self {
            env_name: "arena".into(),
            resolution: [64, 64],
            episodes: 4,
            context_len: 4,
            horizon: 8,
            forecast_horizons: vec![1, 2, 4, 8],
            stress_conditions: vec![("occlusion".into(), 3), ("noise".into(), 3), ("low_light".into(), 3)],
            counterfactual_pairs: 4,
            policy: PolicyKind::default(),
            seed: 0,
            eval_mpc_episodes: 0,
            continuous: false,
            eval_autonomous_forecast: false,
            eval_passive_stress: false,
        }
    }
}

pub(super) fn validate_action_mode(canonical: &str, continuous: bool) -> Result<()> {
    if continuous {
        let probe = create_env(
            canonical,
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
    Ok(())
}

impl OmniBenchConfig {
    /// Validates every field of this configuration and returns [`OmniBenchError::Config`] on failure.
    pub fn validate(&self) -> Result<()> {
        let canonical = self.canonical_env_name()?;
        validate_action_mode(&canonical, self.continuous)?;
        validate_resolution(self.resolution).map_err(OmniBenchError::Config)?;
        if self.episodes == 0 || self.context_len == 0 || self.horizon == 0 {
            return Err(OmniBenchError::Config(
                "episodes, context_len, and horizon must each be at least 1".into(),
            ));
        }
        let ctx_u32 = u32::try_from(self.context_len)
            .map_err(|_| OmniBenchError::Config("context_len exceeds u32::MAX".into()))?;
        let hor_u32 = u32::try_from(self.horizon)
            .map_err(|_| OmniBenchError::Config("horizon exceeds u32::MAX".into()))?;
        if (ctx_u32 - 1).checked_add(hor_u32).and_then(|s| s.checked_add(64)).is_none() {
            return Err(OmniBenchError::Config("context_len + horizon overflows u32".into()));
        }
        if self.forecast_horizons.contains(&0) {
            return Err(OmniBenchError::Config(
                "forecast_horizons must contain only 1-based horizons (>= 1)".into(),
            ));
        }
        for (name, severity) in &self.stress_conditions {
            let _ = validate_stress_condition(name, *severity)?;
        }
        validate_policy(&self.policy).map_err(OmniBenchError::Config)?;
        validate_frame_budget_counts(
            self.resolution,
            self.context_len as u64,
            self.horizon as u64,
            self.episodes as u64,
            self.counterfactual_pairs as u64,
            self.horizon.clamp(1, 8) as u64,
        )
        .map_err(OmniBenchError::Config)
    }

    /// Returns the trimmed lower-case canonical environment name if supported by [`ALL_ENV_NAMES`].
    pub(crate) fn canonical_env_name(&self) -> Result<String> {
        let canonical = self.env_name.trim().to_ascii_lowercase();
        if !ALL_ENV_NAMES.contains(&canonical.as_str()) {
            return Err(OmniBenchError::Config(format!(
                "unknown omni benchmark environment {:?}; available: {}",
                self.env_name,
                ALL_ENV_NAMES.join(", ")
            )));
        }
        Ok(canonical)
    }

    /// Returns sorted unique forecast horizons filtered to `1..=horizon`.
    pub(crate) fn active_forecast_horizons(&self) -> Vec<u32> {
        let max_h = u32::try_from(self.horizon).unwrap_or(u32::MAX);
        let mut hs: Vec<u32> =
            self.forecast_horizons.iter().copied().filter(|&h| h >= 1 && h <= max_h).collect();
        hs.sort_unstable();
        hs.dedup();
        hs
    }
}
