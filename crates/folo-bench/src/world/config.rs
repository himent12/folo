//! Configuration and validation for the 4-axis world-model benchmark suite.

use std::collections::HashSet;

use folo_data::world::{ENV_NAMES, PolicyKind};
use serde::{Deserialize, Serialize};

use super::{Result, WorldBenchError};

/// Minimum allowed frame side in pixels (matches `folo_data::world::EnvConfig`).
pub const MIN_WORLD_RESOLUTION: u32 = 32;
/// Maximum allowed frame side in pixels to prevent accidental buffer overflow / OOM.
pub const MAX_WORLD_RESOLUTION: u32 = 1024;
/// Maximum pre-generated ground-truth RGB frame memory budget per environment (512 MiB).
pub const MAX_BENCH_FRAME_BYTES: u64 = 512 * 1024 * 1024;
/// Default per-channel RGB tolerance for colour-signature entity tracking (Axis 3).
pub const DEFAULT_ENTITY_COLOR_TOL: u8 = 36;

/// Configuration for running [`crate::world::evaluate_world_suite`] or [`crate::world::evaluate_world_entry`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct WorldBenchConfig {
    /// Environments to evaluate (subset of `["arena", "breakout", "drive"]`, no duplicates).
    pub envs: Vec<String>,
    /// Frame `[width, height]` in pixels (`32..=1024` per side).
    pub resolution: [u32; 2],
    /// Number of ground-truth context frames provided before autoregressive rollout starts (`>= 1`).
    pub context_len: u32,
    /// Autoregressive rollout horizon `H` in steps (`>= 1`).
    pub horizon: u32,
    /// Number of episodes evaluated per environment (`>= 1`).
    pub episodes_per_env: u32,
    /// Number of counterfactual action-sensitivity branch pairs per environment (`0` skips Axis 2).
    pub counterfactual_pairs: u32,
    /// Rollout length in steps for each counterfactual branch (`>= 1` when `counterfactual_pairs > 0`).
    pub counterfactual_horizon: u32,
    /// Deterministic master seed.
    pub seed: u64,
    /// Scripted policy driving ground-truth episodes and rollout actions.
    pub policy: PolicyKind,
    /// Per-channel RGB tolerance used by [`folo_data::world::track_entities_by_color`] (Axis 3).
    pub entity_color_tol: u8,
    /// Optional action-space override (`Some(true)` continuous, `Some(false)` discrete, `None` env default).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub continuous: Option<bool>,
}

impl Default for WorldBenchConfig {
    fn default() -> Self {
        Self {
            envs: ENV_NAMES.iter().map(|s| (*s).to_string()).collect(),
            resolution: [64, 64],
            context_len: 4,
            horizon: 16,
            episodes_per_env: 4,
            counterfactual_pairs: 4,
            counterfactual_horizon: 8,
            seed: 42,
            policy: PolicyKind::default(),
            entity_color_tol: DEFAULT_ENTITY_COLOR_TOL,
            continuous: None,
        }
    }
}

impl WorldBenchConfig {
    /// Validates every field of the configuration and returns a descriptive [`WorldBenchError::Config`] on failure.
    pub fn validate(&self) -> Result<()> {
        if self.envs.is_empty() {
            return Err(WorldBenchError::Config("envs must contain at least one environment".into()));
        }
        let mut seen = HashSet::with_capacity(self.envs.len());
        for name in &self.envs {
            let canonical = Self::validate_env_name(name)?;
            if !seen.insert(canonical.clone()) {
                return Err(WorldBenchError::Config(format!("duplicate world environment {canonical:?}")));
            }
        }
        self.validate_common()
    }

    /// Returns canonical (trimmed, lower-case) environment names in configured order.
    pub(crate) fn canonical_envs(&self) -> Vec<String> {
        self.envs.iter().map(|s| s.trim().to_ascii_lowercase()).collect()
    }

    /// Validates that a single environment name is supported and returns its canonical lower-case form.
    pub(crate) fn validate_env_name(env_name: &str) -> Result<String> {
        let canonical = env_name.trim().to_ascii_lowercase();
        if !ENV_NAMES.contains(&canonical.as_str()) {
            return Err(WorldBenchError::Config(format!(
                "unknown world environment {env_name:?}; available: {}",
                ENV_NAMES.join(", ")
            )));
        }
        Ok(canonical)
    }

    /// Validates all non-`envs` fields (used by [`crate::world::evaluate_world_entry`] when evaluating one env).
    pub(crate) fn validate_for_single_env(&self, env_name: &str) -> Result<String> {
        let canonical = Self::validate_env_name(env_name)?;
        self.validate_common()?;
        Ok(canonical)
    }

    fn validate_common(&self) -> Result<()> {
        validate_resolution(self.resolution)?;
        if self.context_len == 0 {
            return Err(WorldBenchError::Config("context_len must be at least 1".into()));
        }
        if self.horizon == 0 {
            return Err(WorldBenchError::Config("horizon must be at least 1".into()));
        }
        if self.episodes_per_env == 0 {
            return Err(WorldBenchError::Config("episodes_per_env must be at least 1".into()));
        }
        if self.counterfactual_pairs > 0 && self.counterfactual_horizon == 0 {
            return Err(WorldBenchError::Config(
                "counterfactual_horizon must be at least 1 when counterfactual_pairs > 0".into(),
            ));
        }
        if (self.context_len - 1).checked_add(self.horizon).and_then(|s| s.checked_add(64)).is_none() {
            return Err(WorldBenchError::Config("context_len + horizon overflows u32".into()));
        }
        if self.counterfactual_pairs > 0
            && (self.context_len - 1)
                .checked_add(self.counterfactual_horizon)
                .and_then(|s| s.checked_add(64))
                .is_none()
        {
            return Err(WorldBenchError::Config("context_len + counterfactual_horizon overflows u32".into()));
        }
        validate_frame_budget(self)?;
        validate_policy(&self.policy)?;
        Ok(())
    }
}

fn validate_resolution(res: [u32; 2]) -> Result<()> {
    let [w, h] = res;
    if !(MIN_WORLD_RESOLUTION..=MAX_WORLD_RESOLUTION).contains(&w)
        || !(MIN_WORLD_RESOLUTION..=MAX_WORLD_RESOLUTION).contains(&h)
    {
        return Err(WorldBenchError::Config(format!(
            "resolution must be in {MIN_WORLD_RESOLUTION}..={MAX_WORLD_RESOLUTION} per side, got {res:?}"
        )));
    }
    if (w as usize).checked_mul(h as usize).and_then(|n| n.checked_mul(3)).is_none() {
        return Err(WorldBenchError::Config(format!("resolution {res:?} overflows RGB buffer length")));
    }
    Ok(())
}

fn validate_frame_budget(cfg: &WorldBenchConfig) -> Result<()> {
    let frame_bytes = (cfg.resolution[0] as u64) * (cfg.resolution[1] as u64) * 3;
    // Phase 1 (episode rollouts): all GT episodes (`episodes_per_env * (context_len + horizon)`)
    // plus one active episode's retained predictions (`horizon`).
    let ep_frames = (cfg.context_len as u64)
        .checked_add(cfg.horizon as u64)
        .and_then(|per_ep| (cfg.episodes_per_env as u64).checked_mul(per_ep))
        .and_then(|gt| gt.checked_add(cfg.horizon as u64));
    // Phase 2 (counterfactuals, after GT episodes are dropped): all GT counterfactual cases
    // (`pairs * (context_len + 6 + 2 * cf_horizon)`) plus the active pair's predictions (`2 * cf_horizon`).
    let cf_frames = if cfg.counterfactual_pairs == 0 {
        Some(0u64)
    } else {
        let two_cf_h = (cfg.counterfactual_horizon as u64).checked_mul(2);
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
        _ => Err(WorldBenchError::Config(format!(
            "configured per-environment peak frame working set exceeds {MAX_BENCH_FRAME_BYTES} byte cap"
        ))),
    }
}

/// Returns `true` if every floating-point probability in `policy` is finite.
pub(crate) fn policy_is_finite(policy: &PolicyKind) -> bool {
    match policy {
        PolicyKind::Random { sticky_prob } => sticky_prob.is_finite(),
        PolicyKind::Expert => true,
        PolicyKind::Mixed { expert_prob, sticky_prob, edge_probe_prob } => {
            expert_prob.is_finite() && sticky_prob.is_finite() && edge_probe_prob.is_finite()
        }
    }
}

fn validate_prob(name: &str, p: f32) -> Result<()> {
    if !p.is_finite() || !(0.0..=1.0).contains(&p) {
        return Err(WorldBenchError::Config(format!(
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
