//! Built-in simulation environment catalog for `/api/world/envs` (`arena`, `breakout`, `drive`).

use folo_api::WorldEnvInfo;
use folo_data::world::{ENV_NAMES, EnvConfig, create_env};

use crate::error::Result;

use super::{action_space_to_api, err_env_not_found};

/// Default square frame resolution reported for built-in environments.
pub const DEFAULT_ENV_RESOLUTION: u32 = 64;
/// Default episode step length reported for built-in environments.
pub const DEFAULT_ENV_STEPS: u32 = 64;

/// Returns metadata for all built-in simulation environments in canonical display order.
pub fn catalog() -> Vec<WorldEnvInfo> {
    let entries: &[(&str, &str, &str)] = &[
        (
            "arena",
            "Arena",
            "2D physics arena with a controllable player disc, elastic bouncing shapes, static obstacles, and collectible stars.",
        ),
        (
            "breakout",
            "Breakout",
            "Arcade brick-breaker with a controllable paddle, swept ball-brick collisions, and a persistent 4x6 brick grid.",
        ),
        (
            "drive",
            "Drive",
            "Top-down driving on a winding closed track with continuous steering and throttle, checkpoint gates, and a patrolling hazard.",
        ),
    ];
    entries
        .iter()
        .map(|&(id, name, description)| {
            let cfg = EnvConfig {
                resolution: [DEFAULT_ENV_RESOLUTION, DEFAULT_ENV_RESOLUTION],
                max_steps: DEFAULT_ENV_STEPS,
                ..EnvConfig::default()
            };
            let env = create_env(id, cfg).expect("built-in world environment");
            WorldEnvInfo {
                id: id.to_string(),
                name: name.to_string(),
                description: description.to_string(),
                default_resolution: DEFAULT_ENV_RESOLUTION,
                fps: env.fps(),
                action_space: action_space_to_api(&env.action_space()),
                default_steps: DEFAULT_ENV_STEPS,
            }
        })
        .collect()
}

/// Validates that `env_id` names a built-in environment (`404 world_env_not_found` otherwise) and returns its
/// canonical lowercase id.
pub fn canonical_env(env_id: &str) -> Result<&'static str> {
    let lower = env_id.trim().to_ascii_lowercase();
    ENV_NAMES.iter().copied().find(|&n| n == lower).ok_or_else(|| err_env_not_found(env_id))
}
