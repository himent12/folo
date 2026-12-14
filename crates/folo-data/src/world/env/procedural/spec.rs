//! JSON-serializable specification types for [`super::ProceduralEnv`].

use super::domain_rand::ProceduralDomainRandConfig;
use crate::world::types::ActionSpace;
use serde::{Deserialize, Serialize};

/// Minimum allowed procedural frame dimension in pixels.
pub const MIN_PROCEDURAL_DIM: u32 = 32;
/// Maximum allowed procedural frame dimension in pixels.
pub const MAX_PROCEDURAL_DIM: u32 = 512;
/// Minimum allowed episode step limit.
pub const MIN_PROCEDURAL_STEPS: u32 = 8;
/// Maximum allowed episode step limit.
pub const MAX_PROCEDURAL_STEPS: u32 = 2048;
/// Maximum number of walls allowed in one procedural specification.
pub const MAX_PROCEDURAL_WALLS: usize = 24;
/// Maximum number of entity archetypes allowed in one procedural specification.
pub const MAX_PROCEDURAL_ENTITIES: usize = 12;

/// Action binding for one discrete action slot in a procedural environment.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ProceduralActionBinding {
    /// No movement or action; damps player velocity.
    Noop,
    /// Direct movement along `(dx, dy)` scaled by [`ProceduralPlayerSpec::speed`].
    Move {
        /// Horizontal direction component.
        dx: f32,
        /// Vertical direction component.
        dy: f32,
    },
    /// Acceleration along the player's current facing direction.
    Thrust {
        /// Signed acceleration multiplier (negative = reverse/brake).
        accel: f32,
    },
    /// Rotate the player's facing direction by `radians` (positive = clockwise in screen space).
    Turn {
        /// Rotation angle in radians.
        radians: f32,
    },
    /// Burst movement along the player's current facing direction.
    Dash {
        /// Multiplier applied to [`ProceduralPlayerSpec::speed`].
        speed_mult: f32,
    },
    /// Fire a projectile along the player's current facing direction.
    Fire {
        /// Normalized projectile travel speed per step.
        speed: f32,
    },
}

/// Interpretation of continuous action vectors when `action_space` is [`ActionSpace::Continuous`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ContinuousControlMode {
    /// Two-axis velocity control `(vx, vy)` scaled by player speed.
    #[default]
    VelocityXy,
    /// Steering + throttle control `(steer, throttle)` rotating and thrusting along facing.
    SteerThrottle,
}

/// Visual backdrop pattern for a procedural environment.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProceduralBackdrop {
    /// Subtle Cartesian coordinate grid.
    #[default]
    Grid,
    /// Checkerboard arena with boundary rail and centre ring.
    Arena,
    /// Top-down road with shoulders and dashed lane markings.
    Road,
    /// Framed corridor with tiled floor panels.
    Corridor,
    /// Deep space gradient with deterministic starfield.
    Space,
    /// Minimal solid/vignette backdrop.
    Plain,
}

/// Visual colour palette and backdrop style for a procedural environment.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct ProceduralTheme {
    /// Primary background RGB colour.
    pub background: [u8; 3],
    /// Secondary accent RGB colour for gridlines, markings, and highlights.
    pub accent: [u8; 3],
    /// Solid wall fill RGB colour.
    pub wall_color: [u8; 3],
    /// Backdrop rendering style.
    pub style: ProceduralBackdrop,
}

impl Default for ProceduralTheme {
    fn default() -> Self {
        Self {
            background: [22, 26, 36],
            accent: [56, 74, 102],
            wall_color: [92, 104, 126],
            style: ProceduralBackdrop::Grid,
        }
    }
}

/// Visual silhouette primitive used to render the player or an entity archetype.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProceduralShape {
    /// Solid anti-aliased disc.
    #[default]
    Circle,
    /// Axis-aligned square/rectangle.
    Rect,
    /// Heading-aligned triangle.
    Triangle,
    /// Four-point diamond.
    Diamond,
    /// Hollow ring / annulus.
    Ring,
    /// Heading-aligned starship delta silhouette.
    Ship,
    /// Heading-aligned top-down vehicle with windshield and headlights.
    Car,
}

/// Player configuration in normalized `[0, 1]` world coordinates.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ProceduralPlayerSpec {
    /// Semantic entity class name emitted in [`crate::world::types::StepInfo`] and bounding boxes.
    pub class_name: String,
    /// Player visual silhouette.
    pub shape: ProceduralShape,
    /// Player RGB colour.
    pub color: [u8; 3],
    /// Collision and visual radius in normalized units (`0.02..=0.20`).
    pub radius: f32,
    /// Base movement speed in normalized units per step (`0.005..=0.25`).
    pub speed: f32,
    /// Normalized starting position `[x, y]` (`0.05..=0.95`).
    pub start_pos: [f32; 2],
    /// Initial hit points (`1..=20`).
    pub hp: u32,
}

impl Default for ProceduralPlayerSpec {
    fn default() -> Self {
        Self {
            class_name: "player".into(),
            shape: ProceduralShape::Circle,
            color: [35, 220, 245],
            radius: 0.055,
            speed: 0.045,
            start_pos: [0.5, 0.5],
            hp: 1,
        }
    }
}

/// Static axis-aligned wall rectangle in normalized `[0, 1]` coordinates.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ProceduralWall {
    /// Left edge in `[0, 1]`.
    pub x: f32,
    /// Top edge in `[0, 1]`.
    pub y: f32,
    /// Width in `(0, 1]`.
    pub w: f32,
    /// Height in `(0, 1]`.
    pub h: f32,
    /// If true, blocks movement and projectiles.
    pub solid: bool,
    /// If true, touching this wall deals damage to the player.
    pub deadly: bool,
}

impl Default for ProceduralWall {
    fn default() -> Self {
        Self { x: 0.0, y: 0.0, w: 0.1, h: 0.1, solid: true, deadly: false }
    }
}

/// High-level semantic role of an entity archetype.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProceduralRole {
    /// Collectible objective or score target.
    #[default]
    Target,
    /// Harmful entity or enemy.
    Hazard,
    /// Physical blocker.
    Obstacle,
    /// Waypoint or gate.
    Checkpoint,
    /// Friendly non-hostile entity.
    Ally,
    /// Non-blocking spatial region marker.
    Zone,
}

/// Autonomous motion policy for an entity archetype.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProceduralMotion {
    /// Remains stationary.
    #[default]
    Static,
    /// Moves linearly along an axis/heading and bounces off walls.
    Patrol,
    /// Smoothly perturbs heading each step and bounces off walls.
    Wander,
    /// Moves directly toward the player.
    ChasePlayer,
    /// Moves directly away from the player.
    FleePlayer,
    /// Orbits around its spawn anchor point.
    Orbit,
    /// Scrolls downward from top to bottom (wrapping when `respawn` is true).
    ScrollDown,
    /// Scrolls leftward from right to left (wrapping when `respawn` is true).
    ScrollLeft,
    /// Bounces diagonally off playfield boundaries and solid walls.
    Bounce,
    /// Moves horizontally while oscillating vertically along a sine wave.
    SineWave,
}

/// Spatial region used when placing or respawning entities.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProceduralSpawnRegion {
    /// Uniformly across the interior playfield.
    #[default]
    Anywhere,
    /// Along any of the four outer edges.
    Edges,
    /// Top band of the playfield.
    Top,
    /// Bottom band of the playfield.
    Bottom,
    /// Left band of the playfield.
    Left,
    /// Right band of the playfield.
    Right,
    /// Central playfield box.
    Center,
    /// Annular ring around the centre of the playfield.
    Ring,
}

/// Specification of one spawnable entity archetype.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ProceduralEntitySpec {
    /// Semantic class name emitted in [`crate::world::types::StepInfo`] and bounding boxes.
    pub class_name: String,
    /// High-level semantic role.
    pub role: ProceduralRole,
    /// Visual silhouette shape.
    pub shape: ProceduralShape,
    /// Entity RGB colour.
    pub color: [u8; 3],
    /// Normalized radius (`0.015..=0.20`).
    pub radius: f32,
    /// Number of instances to spawn (`1..=16`).
    pub count: u32,
    /// Whether destroyed/scrolled-off entities respawn.
    pub respawn: bool,
    /// Autonomous motion behaviour.
    pub motion: ProceduralMotion,
    /// Normalized movement speed per step (`0.0..=0.20`).
    pub speed: f32,
    /// Spatial spawn region.
    pub spawn_region: ProceduralSpawnRegion,
}

impl Default for ProceduralEntitySpec {
    fn default() -> Self {
        Self {
            class_name: "target".into(),
            role: ProceduralRole::Target,
            shape: ProceduralShape::Diamond,
            color: [250, 210, 40],
            radius: 0.05,
            count: 2,
            respawn: true,
            motion: ProceduralMotion::Static,
            speed: 0.0,
            spawn_region: ProceduralSpawnRegion::Anywhere,
        }
    }
}

/// Side effect executed when the player contacts an entity matching a [`ProceduralContactRule`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProceduralContactEffect {
    /// Collect the entity and respawn it in its spawn region.
    #[default]
    CollectRespawn,
    /// Collect the entity and remove it permanently for the episode.
    CollectRemove,
    /// Elastically separate the player and entity.
    Bounce,
    /// Subtract 1 HP from the player (terminating if HP reaches 0).
    Damage,
    /// Terminate the episode immediately as a win (`event::GOAL`).
    TerminateWin,
    /// Terminate the episode immediately as a loss (`event::MISS`).
    TerminateLoss,
}

/// Reward and gameplay effect triggered on player-entity overlap.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ProceduralContactRule {
    /// Entity `class_name` that triggers this rule.
    pub with_class: String,
    /// Reward added to step reward and cumulative score on contact.
    pub reward: f32,
    /// Gameplay side effect applied on contact.
    pub effect: ProceduralContactEffect,
}

impl Default for ProceduralContactRule {
    fn default() -> Self {
        Self { with_class: "target".into(), reward: 1.0, effect: ProceduralContactEffect::CollectRespawn }
    }
}

/// Reward shaping, contact rules, and win threshold for a procedural environment.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ProceduralRules {
    /// Constant per-step living reward/cost (`-10.0..=10.0`).
    pub step_reward: f32,
    /// Optional class name for potential-based approach reward shaping.
    pub approach_class: Option<String>,
    /// Multiplier applied to `(prev_dist - new_dist)` toward the nearest `approach_class` entity.
    pub approach_weight: f32,
    /// Optional class name for proximity avoidance penalty.
    pub avoid_class: Option<String>,
    /// Normalized distance threshold below which avoidance penalty applies.
    pub avoid_min_dist: f32,
    /// Penalty magnitude subtracted when closer than `avoid_min_dist`.
    pub avoid_penalty: f32,
    /// Optional class name for axis-alignment shaping reward.
    pub align_class: Option<String>,
    /// Axis to align on: `Some("x")`, `Some("y")`, or `None` (best of x/y).
    pub align_axis: Option<String>,
    /// Multiplier applied to `(1.0 - axis_error)` toward the nearest `align_class` entity.
    pub align_weight: f32,
    /// Contact rules evaluated when the player overlaps active entities.
    pub contacts: Vec<ProceduralContactRule>,
    /// Optional cumulative score threshold that ends the episode with `DoneFlag::Terminated` and `event::GOAL`.
    pub goal_score: Option<f32>,
}

impl Default for ProceduralRules {
    fn default() -> Self {
        Self {
            step_reward: 0.0,
            approach_class: Some("target".into()),
            approach_weight: 0.5,
            avoid_class: None,
            avoid_min_dist: 0.18,
            avoid_penalty: 0.0,
            align_class: None,
            align_axis: None,
            align_weight: 0.0,
            contacts: vec![ProceduralContactRule::default()],
            goal_score: None,
        }
    }
}

/// Complete, data-driven specification for a deterministic procedural RL environment.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ProceduralEnvSpec {
    /// Short environment identifier (non-empty, max 80 chars).
    pub name: String,
    /// Optional human-readable description (max 500 chars).
    pub description: String,
    /// Output frame `[width, height]` in pixels (`32..=512`).
    pub resolution: [u32; 2],
    /// Nominal simulation framerate (`> 0.0`, `<= 120.0`).
    pub fps: f32,
    /// Maximum steps per episode (`8..=2048`).
    pub max_steps: u32,
    /// Discrete or continuous action space.
    pub action_space: ActionSpace,
    /// Explicit discrete action bindings; when empty for discrete spaces, derived from action names.
    pub action_bindings: Vec<ProceduralActionBinding>,
    /// Control mapping when `action_space` is [`ActionSpace::Continuous`].
    pub continuous_mode: ContinuousControlMode,
    /// Visual palette and backdrop pattern.
    pub theme: ProceduralTheme,
    /// Player entity configuration.
    pub player: ProceduralPlayerSpec,
    /// Static walls (at most 24).
    pub walls: Vec<ProceduralWall>,
    /// Entity archetypes (`1..=12`).
    pub entities: Vec<ProceduralEntitySpec>,
    /// Reward shaping and contact rules.
    pub rules: ProceduralRules,
    /// Optional per-reset visual and geometric domain randomization configuration.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub domain_rand: Option<ProceduralDomainRandConfig>,
}

impl Default for ProceduralEnvSpec {
    fn default() -> Self {
        Self {
            name: "procedural_demo".into(),
            description: "Default procedural collect environment".into(),
            resolution: [64, 64],
            fps: 15.0,
            max_steps: 128,
            action_space: ActionSpace::Discrete {
                names: vec!["stay".into(), "up".into(), "down".into(), "left".into(), "right".into()],
            },
            action_bindings: Vec::new(),
            continuous_mode: ContinuousControlMode::VelocityXy,
            theme: ProceduralTheme::default(),
            player: ProceduralPlayerSpec::default(),
            walls: Vec::new(),
            entities: vec![ProceduralEntitySpec::default()],
            rules: ProceduralRules::default(),
            domain_rand: None,
        }
    }
}
