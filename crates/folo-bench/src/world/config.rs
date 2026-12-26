//! Configuration and validation for the 4-axis world-model benchmark suite.

use std::collections::HashSet;
use std::fmt::Debug;
use std::hash::Hash;

use folo_data::Image;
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
        validate_env_in(env_name, &ENV_NAMES, "world environment").map_err(WorldBenchError::Config)
    }

    /// Validates all non-`envs` fields (used by [`crate::world::evaluate_world_entry`] when evaluating one env).
    pub(crate) fn validate_for_single_env(&self, env_name: &str) -> Result<String> {
        let canonical = Self::validate_env_name(env_name)?;
        self.validate_common()?;
        Ok(canonical)
    }

    fn validate_common(&self) -> Result<()> {
        validate_resolution(self.resolution).map_err(WorldBenchError::Config)?;
        if self.context_len == 0 || self.horizon == 0 || self.episodes_per_env == 0 {
            return Err(WorldBenchError::Config(
                "context_len, horizon, and episodes_per_env must each be at least 1".into(),
            ));
        }
        if self.counterfactual_pairs > 0 && self.counterfactual_horizon == 0 {
            return Err(WorldBenchError::Config(
                "counterfactual_horizon must be at least 1 when counterfactual_pairs > 0".into(),
            ));
        }
        check_context_horizon_u32(self.context_len as usize, self.horizon as usize, "horizon")
            .map_err(WorldBenchError::Config)?;
        if self.counterfactual_pairs > 0 {
            check_context_horizon_u32(
                self.context_len as usize,
                self.counterfactual_horizon as usize,
                "counterfactual_horizon",
            )
            .map_err(WorldBenchError::Config)?;
        }
        validate_frame_budget_counts(
            self.resolution,
            self.context_len as u64,
            self.horizon as u64,
            self.episodes_per_env as u64,
            self.counterfactual_pairs as u64,
            self.counterfactual_horizon as u64,
        )
        .map_err(WorldBenchError::Config)?;
        validate_policy(&self.policy).map_err(WorldBenchError::Config)
    }
}

pub(crate) const fn is_false(b: &bool) -> bool {
    !*b
}

pub(crate) fn rgb_frame_bytes(res: [u32; 2]) -> Option<u64> {
    (res[0] as u64).checked_mul(res[1] as u64).and_then(|n| n.checked_mul(3))
}

pub(crate) fn check_frame_buf(frame: &Image) -> std::result::Result<(usize, usize, usize), String> {
    let (w, h) = (frame.width as usize, frame.height as usize);
    let expected = w
        .checked_mul(h)
        .and_then(|n| n.checked_mul(3))
        .ok_or_else(|| format!("frame size {}x{} overflows RGB buffer", frame.width, frame.height))?;
    if frame.data.len() != expected {
        return Err(format!(
            "frame buffer length {} does not match {}x{}x3 ({expected})",
            frame.data.len(),
            w,
            h
        ));
    }
    Ok((w, h, expected))
}

pub(crate) fn validate_env_in(
    env_name: &str,
    allowed: &[&str],
    label: &str,
) -> std::result::Result<String, String> {
    let canonical = env_name.trim().to_ascii_lowercase();
    if !allowed.contains(&canonical.as_str()) {
        return Err(format!("unknown {label} {env_name:?}; available: {}", allowed.join(", ")));
    }
    Ok(canonical)
}

pub(crate) fn check_context_horizon_u32(
    context_len: usize,
    horizon: usize,
    horizon_label: &str,
) -> std::result::Result<(), String> {
    let ctx_u32 = u32::try_from(context_len).map_err(|_| "context_len exceeds u32::MAX".to_string())?;
    let hor_u32 = u32::try_from(horizon).map_err(|_| format!("{horizon_label} exceeds u32::MAX"))?;
    if ctx_u32.checked_sub(1).and_then(|c| c.checked_add(hor_u32)).and_then(|s| s.checked_add(64)).is_none() {
        return Err(format!("context_len + {horizon_label} overflows u32"));
    }
    Ok(())
}

pub(crate) fn check_unique<T: Eq + Hash + Debug>(
    items: &[T],
    label: &str,
    mut validate_item: impl FnMut(&T) -> std::result::Result<(), String>,
) -> std::result::Result<(), String> {
    let mut seen = HashSet::with_capacity(items.len());
    for item in items {
        validate_item(item)?;
        if !seen.insert(item) {
            return Err(format!("duplicate {label} {item:?}"));
        }
    }
    Ok(())
}

#[inline]
pub(crate) fn validate_unit_prob(name: &str, p: f64) -> std::result::Result<(), String> {
    if !p.is_finite() || !(0.0..=1.0).contains(&p) {
        return Err(format!("{name} must be finite and in [0.0, 1.0], got {p}"));
    }
    Ok(())
}

pub(crate) fn validate_resolution(res: [u32; 2]) -> std::result::Result<(), String> {
    let [w, h] = res;
    if !(MIN_WORLD_RESOLUTION..=MAX_WORLD_RESOLUTION).contains(&w)
        || !(MIN_WORLD_RESOLUTION..=MAX_WORLD_RESOLUTION).contains(&h)
    {
        return Err(format!(
            "resolution must be in {MIN_WORLD_RESOLUTION}..={MAX_WORLD_RESOLUTION} per side, got {res:?}"
        ));
    }
    if (w as usize).checked_mul(h as usize).and_then(|n| n.checked_mul(3)).is_none() {
        return Err(format!("resolution {res:?} overflows RGB buffer length"));
    }
    Ok(())
}

pub(crate) fn validate_frame_budget_counts(
    resolution: [u32; 2],
    context_len: u64,
    horizon: u64,
    episodes: u64,
    cf_pairs: u64,
    cf_horizon: u64,
) -> std::result::Result<(), String> {
    let frame_bytes = (resolution[0] as u64) * (resolution[1] as u64) * 3;
    let ep_frames = context_len
        .checked_add(horizon)
        .and_then(|per_ep| episodes.checked_mul(per_ep))
        .and_then(|gt| gt.checked_add(horizon));
    let cf_frames = if cf_pairs == 0 {
        Some(0u64)
    } else {
        let two_cf_h = cf_horizon.checked_mul(2);
        let per_pair = two_cf_h.and_then(|tw| context_len.checked_add(6).and_then(|c| c.checked_add(tw)));
        per_pair
            .and_then(|pp| cf_pairs.checked_mul(pp))
            .and_then(|gt| two_cf_h.and_then(|tw| gt.checked_add(tw)))
    };
    let peak_bytes =
        ep_frames.zip(cf_frames).map(|(e, c)| e.max(c)).and_then(|frames| frames.checked_mul(frame_bytes));
    match peak_bytes {
        Some(bytes) if bytes <= MAX_BENCH_FRAME_BYTES => Ok(()),
        _ => Err(format!("configured peak frame working set exceeds {MAX_BENCH_FRAME_BYTES} byte cap")),
    }
}

/// Returns `true` if every floating-point probability in `policy` is finite.
pub(crate) fn policy_is_finite(policy: &PolicyKind) -> bool {
    match policy {
        PolicyKind::Random { sticky_prob } => sticky_prob.is_finite(),
        PolicyKind::Expert | PolicyKind::Paired => true,
        PolicyKind::Mixed { expert_prob, sticky_prob, edge_probe_prob } => {
            expert_prob.is_finite() && sticky_prob.is_finite() && edge_probe_prob.is_finite()
        }
    }
}

pub(crate) fn validate_policy(policy: &PolicyKind) -> std::result::Result<(), String> {
    let check = |name: &str, p: f32| {
        if !p.is_finite() || !(0.0..=1.0).contains(&p) {
            Err(format!("policy probability {name} must be finite and in [0.0, 1.0], got {p}"))
        } else {
            Ok(())
        }
    };
    match policy {
        PolicyKind::Random { sticky_prob } => check("sticky_prob", *sticky_prob),
        PolicyKind::Expert | PolicyKind::Paired => Ok(()),
        PolicyKind::Mixed { expert_prob, sticky_prob, edge_probe_prob } => {
            check("expert_prob", *expert_prob)?;
            check("sticky_prob", *sticky_prob)?;
            check("edge_probe_prob", *edge_probe_prob)
        }
    }
}
