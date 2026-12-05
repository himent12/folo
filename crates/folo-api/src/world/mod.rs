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
    #[serde(rename_all = "lowercase")]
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

pub(crate) fn is_false(v: &bool) -> bool {
    !*v
}

pub(crate) fn is_zero_u32(v: &u32) -> bool {
    *v == 0
}

pub(crate) fn is_one_u32(v: &u32) -> bool {
    *v == 1
}

/// Serialize an optional metric float, collapsing any non-finite value (`±inf`, `NaN`) to `null`.
pub(crate) fn serialize_finite_opt_f32<S: serde::Serializer>(
    value: &Option<f32>,
    s: S,
) -> Result<S::Ok, S::Error> {
    match value.filter(|v| v.is_finite()) {
        Some(v) => s.serialize_f32(v),
        None => s.serialize_none(),
    }
}

/// Deserialize an optional metric float, turning `null` or out-of-range non-finite numbers into `None`.
pub(crate) fn deserialize_finite_opt_f32<'de, D: serde::Deserializer<'de>>(
    d: D,
) -> Result<Option<f32>, D::Error> {
    let v = Option::<f64>::deserialize(d)?;
    Ok(v.and_then(|x| {
        let f = x as f32;
        f.is_finite().then_some(f)
    }))
}

/// Serialize a vector of optional metric floats, collapsing non-finite entries to `null`.
pub(crate) fn serialize_finite_opt_f32_vec<S: serde::Serializer>(
    values: &[Option<f32>],
    s: S,
) -> Result<S::Ok, S::Error> {
    use serde::ser::SerializeSeq;
    let mut seq = s.serialize_seq(Some(values.len()))?;
    for v in values {
        seq.serialize_element(&v.filter(|x| x.is_finite()))?;
    }
    seq.end()
}

/// Deserialize a vector of optional metric floats, turning `null` or non-finite entries into `None`.
pub(crate) fn deserialize_finite_opt_f32_vec<'de, D: serde::Deserializer<'de>>(
    d: D,
) -> Result<Vec<Option<f32>>, D::Error> {
    let vs = Vec::<Option<f64>>::deserialize(d)?;
    Ok(vs
        .into_iter()
        .map(|v| {
            v.and_then(|x| {
                let f = x as f32;
                f.is_finite().then_some(f)
            })
        })
        .collect())
}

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
    /// An action-space kind this build does not know (from a newer server): decodes instead of failing the
    /// whole response list. Never sent; not in the schema.
    #[serde(other)]
    #[cfg_attr(feature = "schema", schemars(skip))]
    Unknown,
}

/// One action applied to a world environment or model.
///
/// Serialized untagged on the wire: a non-negative `u32` integer (`2`) for discrete actions, or a JSON array of
/// finite `f32` floats (`[0.5, -0.25]`) for continuous actions.
#[derive(Clone, Debug, PartialEq)]
pub enum WorldAction {
    /// 0-based discrete action index.
    Discrete(u32),
    /// Continuous action vector (finite `f32` values).
    Continuous(Vec<f32>),
}

impl Serialize for WorldAction {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self {
            Self::Discrete(i) => serializer.serialize_u32(*i),
            Self::Continuous(vs) => vs.serialize(serializer),
        }
    }
}

impl<'de> Deserialize<'de> for WorldAction {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct WorldActionVisitor;

        impl<'de> serde::de::Visitor<'de> for WorldActionVisitor {
            type Value = WorldAction;

            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("a non-negative u32 discrete action index or an array of finite f32 values")
            }

            fn visit_u64<E: serde::de::Error>(self, v: u64) -> Result<Self::Value, E> {
                u32::try_from(v)
                    .map(WorldAction::Discrete)
                    .map_err(|_| E::custom(format!("discrete action {v} exceeds u32::MAX")))
            }

            fn visit_i64<E: serde::de::Error>(self, v: i64) -> Result<Self::Value, E> {
                u32::try_from(v)
                    .map(WorldAction::Discrete)
                    .map_err(|_| E::custom(format!("discrete action {v} must be in 0..={}", u32::MAX)))
            }

            fn visit_f64<E: serde::de::Error>(self, v: f64) -> Result<Self::Value, E> {
                if v.is_finite() && v.fract() == 0.0 && (0.0..=(u32::MAX as f64)).contains(&v) {
                    Ok(WorldAction::Discrete(v as u32))
                } else {
                    Err(E::custom(format!("discrete action {v} must be an integer in 0..={}", u32::MAX)))
                }
            }

            fn visit_seq<A: serde::de::SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                let mut out = Vec::with_capacity(seq.size_hint().unwrap_or(0));
                while let Some(v) = seq.next_element::<f64>()? {
                    let f = v as f32;
                    if !v.is_finite() || !f.is_finite() {
                        return Err(serde::de::Error::custom(format!(
                            "continuous action element {v} is not a finite f32"
                        )));
                    }
                    out.push(f);
                }
                Ok(WorldAction::Continuous(out))
            }
        }

        deserializer.deserialize_any(WorldActionVisitor)
    }
}

#[cfg(feature = "schema")]
impl schemars::JsonSchema for WorldAction {
    fn schema_name() -> std::borrow::Cow<'static, str> {
        std::borrow::Cow::Borrowed("WorldAction")
    }

    fn json_schema(_gen: &mut schemars::SchemaGenerator) -> schemars::Schema {
        schemars::json_schema!({
            "description": "One action applied to a world environment or model: a 0-based u32 discrete action index or an array of finite f32 continuous values.",
            "anyOf": [
                {
                    "type": "integer",
                    "format": "uint32",
                    "minimum": 0,
                    "maximum": 4294967295u64,
                    "description": "0-based discrete action index."
                },
                {
                    "type": "array",
                    "items": {
                        "type": "number",
                        "format": "float"
                    },
                    "description": "Continuous action vector (finite f32 values)."
                }
            ]
        })
    }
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
