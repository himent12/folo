//! Configuration, defaults, and validation for the 6-axis unified Vision-World benchmark suite.

use folo_data::world::{ALL_ENV_NAMES, EnvConfig, PolicyKind, create_env};
use serde::{Deserialize, Serialize};

use super::stress::validate_stress_condition;
use super::{OmniBenchError, Result};
use crate::world::{MAX_BENCH_FRAME_BYTES, MAX_WORLD_RESOLUTION, MIN_WORLD_RESOLUTION};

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
        }
    }
}

impl OmniBenchConfig {
    /// Validates every field of this configuration and returns [`OmniBenchError::Config`] on failure.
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
        validate_resolution(self.resolution)?;
        if self.episodes == 0 {
            return Err(OmniBenchError::Config("episodes must be at least 1".into()));
        }
        if self.context_len == 0 {
            return Err(OmniBenchError::Config("context_len must be at least 1".into()));
        }
        if self.horizon == 0 {
            return Err(OmniBenchError::Config("horizon must be at least 1".into()));
        }
        let ctx_u32 = u32::try_from(self.context_len)
            .map_err(|_| OmniBenchError::Config("context_len exceeds u32::MAX".into()))?;
        let hor_u32 = u32::try_from(self.horizon)
            .map_err(|_| OmniBenchError::Config("horizon exceeds u32::MAX".into()))?;
        if (ctx_u32 - 1).checked_add(hor_u32).and_then(|s| s.checked_add(64)).is_none() {
            return Err(OmniBenchError::Config("context_len + horizon overflows u32".into()));
        }
        for &h in &self.forecast_horizons {
            if h == 0 {
                return Err(OmniBenchError::Config(
                    "forecast_horizons must contain only 1-based horizons (>= 1)".into(),
                ));
            }
        }
        for (name, severity) in &self.stress_conditions {
            let _ = validate_stress_condition(name, *severity)?;
        }
        validate_policy(&self.policy)?;
        validate_frame_budget(self)?;
        Ok(())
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

fn validate_resolution(res: [u32; 2]) -> Result<()> {
    let [w, h] = res;
    if !(MIN_WORLD_RESOLUTION..=MAX_WORLD_RESOLUTION).contains(&w)
        || !(MIN_WORLD_RESOLUTION..=MAX_WORLD_RESOLUTION).contains(&h)
    {
        return Err(OmniBenchError::Config(format!(
            "resolution must be in {MIN_WORLD_RESOLUTION}..={MAX_WORLD_RESOLUTION} per side, got {res:?}"
        )));
    }
    if (w as usize).checked_mul(h as usize).and_then(|n| n.checked_mul(3)).is_none() {
        return Err(OmniBenchError::Config(format!("resolution {res:?} overflows RGB buffer length")));
    }
    Ok(())
}

fn validate_frame_budget(cfg: &OmniBenchConfig) -> Result<()> {
    let frame_bytes = (cfg.resolution[0] as u64) * (cfg.resolution[1] as u64) * 3;
    let ep_frames = (cfg.context_len as u64)
        .checked_add(cfg.horizon as u64)
        .and_then(|per_ep| (cfg.episodes as u64).checked_mul(per_ep))
        .and_then(|gt| gt.checked_add(cfg.horizon as u64));
    let cf_horizon = cfg.horizon.clamp(1, 8) as u64;
    let cf_frames = if cfg.counterfactual_pairs == 0 {
        Some(0u64)
    } else {
        let two_cf_h = cf_horizon.checked_mul(2);
        let per_pair =
            two_cf_h.and_then(|tw| (cfg.context_len as u64).checked_add(6).and_then(|c| c.checked_add(tw)));
        per_pair
            .and_then(|pp| (cfg.counterfactual_pairs as u64).checked_mul(pp))
            .and_then(|gt| two_cf_h.and_then(|tw| gt.checked_add(tw)))
    };
    let peak_bytes =
        ep_frames.zip(cf_frames).map(|(e, c)| e.max(c)).and_then(|frames| frames.checked_mul(frame_bytes));
    match peak_bytes {
        Some(bytes) if bytes <= MAX_BENCH_FRAME_BYTES => Ok(()),
        _ => Err(OmniBenchError::Config(format!(
            "configured peak frame working set exceeds {MAX_BENCH_FRAME_BYTES} byte cap"
        ))),
    }
}

fn validate_prob(name: &str, p: f32) -> Result<()> {
    if !p.is_finite() || !(0.0..=1.0).contains(&p) {
        return Err(OmniBenchError::Config(format!(
            "policy probability {name} must be finite and in [0.0, 1.0], got {p}"
        )));
    }
    Ok(())
}

fn validate_policy(policy: &PolicyKind) -> Result<()> {
    match policy {
        PolicyKind::Random { sticky_prob } => validate_prob("sticky_prob", *sticky_prob),
        PolicyKind::Expert => Ok(()),
        PolicyKind::Mixed { expert_prob, sticky_prob, edge_probe_prob } => {
            validate_prob("expert_prob", *expert_prob)?;
            validate_prob("sticky_prob", *sticky_prob)?;
            validate_prob("edge_probe_prob", *edge_probe_prob)
        }
    }
}
