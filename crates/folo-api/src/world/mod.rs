//! World models (docs/API.md, *World models*): interactive action-conditioned video world models, their
//! environments, episode datasets, training runs, SSE events, trained models, evaluation reports and
//! interactive stepping/rollout sessions. Everything under `/api/world`.
//!
//! Files: `datasets` (episode datasets, registration, synthetic generation and episode browsing),
//! `runs` (training config, ODE solvers, runs and best-epoch summaries), `events` (losses, steps,
//! epochs, horizon metrics, rollout filmstrip samples and `WorldEvent` SSE), `models` (trained world
//! models, evaluation reports and exports), `sessions` (interactive stepping, reset and counterfactual
//! branching rollouts) and `tests`.

use serde::{Deserialize, Serialize};

mod datasets;
mod events;
mod models;
mod runs;
mod sessions;

pub use datasets::*;
pub use events::*;
pub use models::*;
pub use runs::*;
pub use sessions::*;

/// [`SystemResponse::features`](crate::SystemResponse::features): the `/api/world` endpoints exist.
pub const FEATURE_WORLD_MODELS: &str = "world_models";
/// [`SystemResponse::features`](crate::SystemResponse::features): Studio includes the in-browser world model
/// runtime (`folo-wasm`).
pub const FEATURE_WORLD_WASM: &str = "world_wasm";

api_enums! {
    /// World model architecture scale.
    [Default, Hash]
    WorldArch {
        #[default] #[serde(rename = "folo-world-n")] FoloWorldN => "Nano world model.",
        #[serde(rename = "folo-world-s")] FoloWorldS => "Small world model.",
        #[serde(rename = "folo-world-m")] FoloWorldM => "Medium world model.",
        #[serde(other)] #[cfg_attr(feature = "schema", schemars(skip))] Unknown =>
            "An architecture this build does not know (from a newer server or client): decodes instead of failing the whole record, and is refused where a run would train with it (`invalid_config`). Never sent; not in the schema.",
    }
}

enum_str!(WorldArch [ALL, parse] {
    FoloWorldN => "folo-world-n",
    FoloWorldS => "folo-world-s",
    FoloWorldM => "folo-world-m",
} extra {
    Unknown => "unknown",
});

/// Action space of a world environment, dataset or model.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum WorldActionSpace {
    /// Finite set of discrete actions, indexed `0..names.len()`.
    Discrete {
        /// Human-readable action names, in index order.
        names: Vec<String>,
    },
    /// Continuous vector action space of length `dim`.
    Continuous {
        /// Action vector dimension.
        dim: u32,
        /// Optional per-axis names (empty or length `dim`).
        #[serde(default)]
        names: Vec<String>,
        /// Lower bound per axis (length `dim`).
        low: Vec<f32>,
        /// Upper bound per axis (length `dim`).
        high: Vec<f32>,
    },
}

/// One action applied to a world environment or model.
///
/// Serialized untagged on the wire: a non-negative integer (`2`) for discrete actions, or a JSON array of
/// floats (`[0.5, -0.25]`) for continuous actions.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(untagged)]
pub enum WorldAction {
    /// 0-based discrete action index.
    Discrete(u32),
    /// Continuous action vector.
    Continuous(Vec<f32>),
}

api_structs! {
    /// `GET /api/world/envs`: built-in simulation environments.
    WorldEnvList {
        pub envs: Vec<WorldEnvInfo> => "Built-in world environments, in display order.",
    }
    /// One built-in simulation environment for synthetic dataset generation and interactive seeding.
    WorldEnvInfo {
        pub id: String => "Environment id, e.g. `pong`, `gridworld` or `orbit`.",
        pub name: String => "Display name.",
        pub description: String => "Short description of the environment and its dynamics.",
        pub default_resolution: u32 => "Default square frame size in pixels (e.g. `64`).",
        pub fps: f32 => "Nominal simulation frame rate in frames per second.",
        pub action_space: WorldActionSpace => "Action space accepted by this environment.",
        pub default_steps: u32 => "Default episode length in steps.",
    }
}

#[cfg(test)]
mod tests;
