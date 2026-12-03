//! Core types for world-model episode datasets, synthetic environments, and sequence batches.

use crate::error::{DataError, Result};
use crate::image::Image;
use serde::{Deserialize, Deserializer, Serialize, Serializer};

/// Specification of the action space for a world environment or dataset.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ActionSpace {
    /// Discrete action indices `0..names.len()`.
    Discrete {
        /// Human-readable name for each discrete action.
        names: Vec<String>,
    },
    /// Bounded continuous action vector of length `dim`.
    Continuous {
        /// Number of continuous action dimensions.
        dim: usize,
        /// Name per action dimension.
        names: Vec<String>,
        /// Inclusive lower bound per dimension.
        low: Vec<f32>,
        /// Inclusive upper bound per dimension.
        high: Vec<f32>,
    },
}

impl ActionSpace {
    /// Validates the action space definition.
    pub fn validate(&self) -> Result<()> {
        match self {
            ActionSpace::Discrete { names } => {
                if names.is_empty() {
                    return Err(DataError::Config("discrete action space needs at least one action".into()));
                }
                for (i, n) in names.iter().enumerate() {
                    if n.trim().is_empty() {
                        return Err(DataError::Config(format!("discrete action {i} has an empty name")));
                    }
                }
                Ok(())
            }
            ActionSpace::Continuous { dim, names, low, high } => {
                if *dim == 0 {
                    return Err(DataError::Config("continuous action space needs dim >= 1".into()));
                }
                if names.len() != *dim || low.len() != *dim || high.len() != *dim {
                    return Err(DataError::Config(format!(
                        "continuous action space mismatch: dim={dim}, names={}, low={}, high={}",
                        names.len(),
                        low.len(),
                        high.len()
                    )));
                }
                for i in 0..*dim {
                    if names[i].trim().is_empty() {
                        return Err(DataError::Config(format!(
                            "continuous action dim {i} has an empty name"
                        )));
                    }
                    if !low[i].is_finite() || !high[i].is_finite() || low[i] > high[i] {
                        return Err(DataError::Config(format!(
                            "continuous action dim {i} has invalid bounds [{}, {}]",
                            low[i], high[i]
                        )));
                    }
                }
                Ok(())
            }
        }
    }

    /// True if this action space is discrete.
    pub fn is_discrete(&self) -> bool {
        matches!(self, ActionSpace::Discrete { .. })
    }

    /// True if this action space is continuous.
    pub fn is_continuous(&self) -> bool {
        matches!(self, ActionSpace::Continuous { .. })
    }

    /// Number of discrete actions, or `dim` for a continuous space.
    pub fn size(&self) -> usize {
        match self {
            ActionSpace::Discrete { names } => names.len(),
            ActionSpace::Continuous { dim, .. } => *dim,
        }
    }

    /// Action or dimension names.
    pub fn names(&self) -> &[String] {
        match self {
            ActionSpace::Discrete { names } | ActionSpace::Continuous { names, .. } => names,
        }
    }

    /// Returns true if `action` has the matching kind and lies within bounds (all finite).
    pub fn contains(&self, action: &Action) -> bool {
        match (self, action) {
            (ActionSpace::Discrete { names }, Action::Discrete(a)) => (*a as usize) < names.len(),
            (ActionSpace::Continuous { dim, low, high, .. }, Action::Continuous(vals)) => {
                vals.len() == *dim
                    && vals.iter().enumerate().all(|(i, &v)| v.is_finite() && v >= low[i] && v <= high[i])
            }
            _ => false,
        }
    }

    /// Neutral / no-op default action for this space (`0` for discrete, `0.0` clamped to `[low, high]` for continuous).
    pub fn default_action(&self) -> Action {
        match self {
            ActionSpace::Discrete { .. } => Action::Discrete(0),
            ActionSpace::Continuous { dim, low, high, .. } => {
                Action::Continuous((0..*dim).map(|i| 0.0f32.clamp(low[i], high[i])).collect())
            }
        }
    }
}

/// A single environment action (either a discrete index or a continuous vector).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Action {
    /// Discrete action index.
    Discrete(u32),
    /// Continuous action vector.
    Continuous(Vec<f32>),
}

impl Action {
    /// Returns the discrete action index if this is [`Action::Discrete`].
    pub fn as_discrete(&self) -> Option<u32> {
        match self {
            Action::Discrete(a) => Some(*a),
            Action::Continuous(_) => None,
        }
    }

    /// Returns the continuous vector if this is [`Action::Continuous`].
    pub fn as_continuous(&self) -> Option<&[f32]> {
        match self {
            Action::Continuous(v) => Some(v),
            Action::Discrete(_) => None,
        }
    }
}

/// Episode step termination state (`0 = running`, `1 = terminated`, `2 = truncated`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum DoneFlag {
    /// Episode continues after this transition.
    #[default]
    Running = 0,
    /// Episode ended naturally (goal reached, miss, failure).
    Terminated = 1,
    /// Episode ended because it reached a step or time limit.
    Truncated = 2,
}

impl DoneFlag {
    /// Converts a wire byte (`0`, `1`, `2`) into a [`DoneFlag`].
    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(DoneFlag::Running),
            1 => Some(DoneFlag::Terminated),
            2 => Some(DoneFlag::Truncated),
            _ => None,
        }
    }

    /// Wire byte representation (`0`, `1`, or `2`).
    pub fn as_u8(self) -> u8 {
        self as u8
    }

    /// True if the episode ended (terminated or truncated).
    pub fn is_done(self) -> bool {
        !matches!(self, DoneFlag::Running)
    }
}

impl Serialize for DoneFlag {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        serializer.serialize_u8(self.as_u8())
    }
}

impl<'de> Deserialize<'de> for DoneFlag {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        struct DoneVisitor;
        impl serde::de::Visitor<'_> for DoneVisitor {
            type Value = DoneFlag;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("0, 1, 2, or \"running\"/\"terminated\"/\"truncated\"")
            }
            fn visit_u64<E: serde::de::Error>(self, v: u64) -> std::result::Result<Self::Value, E> {
                u8::try_from(v)
                    .ok()
                    .and_then(DoneFlag::from_u8)
                    .ok_or_else(|| E::custom(format!("invalid done flag {v} (expected 0, 1, or 2)")))
            }
            fn visit_i64<E: serde::de::Error>(self, v: i64) -> std::result::Result<Self::Value, E> {
                u8::try_from(v)
                    .ok()
                    .and_then(DoneFlag::from_u8)
                    .ok_or_else(|| E::custom(format!("invalid done flag {v} (expected 0, 1, or 2)")))
            }
            fn visit_bool<E: serde::de::Error>(self, v: bool) -> std::result::Result<Self::Value, E> {
                Ok(if v { DoneFlag::Terminated } else { DoneFlag::Running })
            }
            fn visit_str<E: serde::de::Error>(self, v: &str) -> std::result::Result<Self::Value, E> {
                match v {
                    "running" | "0" => Ok(DoneFlag::Running),
                    "terminated" | "1" => Ok(DoneFlag::Terminated),
                    "truncated" | "2" => Ok(DoneFlag::Truncated),
                    _ => Err(E::custom(format!("unknown done flag {v:?}"))),
                }
            }
        }
        deserializer.deserialize_any(DoneVisitor)
    }
}

/// Bitflag constants for [`StepInfo::events`].
pub mod event {
    /// No notable event on this step.
    pub const NONE: u32 = 0;
    /// An entity bounced off a wall or went off-track.
    pub const WALL_BOUNCE: u32 = 1 << 0;
    /// Two dynamic entities collided (or ball hit paddle / car hit hazard).
    pub const COLLISION: u32 = 1 << 1;
    /// A collectible star or checkpoint gate was collected.
    pub const COLLECT: u32 = 1 << 2;
    /// A brick was broken in breakout.
    pub const BRICK_BREAK: u32 = 1 << 3;
    /// The ball was missed in breakout.
    pub const MISS: u32 = 1 << 4;
    /// A terminal goal was achieved (all bricks cleared or lap completed).
    pub const GOAL: u32 = 1 << 5;
}

/// Ground-truth physical state of one visible entity in a synthetic world step.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EntityState {
    /// Stable entity identifier within the episode.
    pub id: u32,
    /// Semantic entity kind (e.g. `"player"`, `"bouncer"`, `"star"`, `"paddle"`, `"ball"`, `"brick"`, `"car"`, `"checkpoint"`, `"hazard"`).
    pub kind: String,
    /// Centre x position in pixel coordinates `[0, width]`.
    pub x: f32,
    /// Centre y position in pixel coordinates `[0, height]`.
    pub y: f32,
    /// Horizontal velocity in pixels per step.
    pub vx: f32,
    /// Vertical velocity in pixels per step.
    pub vy: f32,
    /// Approximate visual radius in pixels.
    pub radius: f32,
    /// Signature RGB colour used by [`crate::world::metrics::track_entities_by_color`].
    pub color_rgb: [u8; 3],
    /// Whether this entity is currently active and rendered in the scene.
    pub active: bool,
}

/// Structured diagnostic state returned with every environment reset and step.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct StepInfo {
    /// 0-based step index (0 immediately after `reset`).
    pub step: u32,
    /// Cumulative score in the episode.
    pub score: f32,
    /// Bitmask of [`event`] flags triggered during this step.
    pub events: u32,
    /// Ground-truth state of tracked entities.
    pub entities: Vec<EntityState>,
}

/// Output of [`crate::world::env::Environment::reset`] and [`crate::world::env::Environment::step`].
#[derive(Clone, Debug, PartialEq)]
pub struct StepOut {
    /// Rendered RGB frame.
    pub frame: Image,
    /// Scalar reward emitted on this step (`0.0` on reset).
    pub reward: f32,
    /// Episode termination flag.
    pub done: DoneFlag,
    /// Structured ground-truth state and event flags.
    pub info: StepInfo,
}

/// Metadata identifying one sequence window inside a [`crate::world::loader::SequenceBatch`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WindowMeta {
    /// Index of the source episode in the dataset split.
    pub episode_index: usize,
    /// Episode identifier string.
    pub episode_id: String,
    /// First real frame index referenced by this window (0 when start-padded).
    pub start_frame: usize,
    /// Temporal stride between consecutive window slots.
    pub frame_stride: usize,
    /// Number of start-padded context frames (`0` when unpadded).
    pub padded_prefix: usize,
    /// Number of valid (non-padded) frames in this window.
    pub valid_frames: usize,
    /// Original `[width, height]` of the source episode frames.
    pub orig_size: [u32; 2],
}
