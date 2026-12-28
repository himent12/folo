//! JSON-serializable specification types for [`super::ProceduralEnv`].

use super::domain_rand::ProceduralDomainRandConfig;
use crate::world::types::ActionSpace;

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

crate::data_enums! {
    /// Action binding for one discrete action slot in a procedural environment.
    #[serde(tag = "kind", rename_all = "snake_case")]
    @data ProceduralActionBinding {
        Noop => "No movement or action; damps player velocity.",
        Move { dx: f32 => "Horizontal direction component.", dy: f32 => "Vertical direction component." } => "Direct movement along `(dx, dy)` scaled by [`ProceduralPlayerSpec::speed`].",
        Thrust { accel: f32 => "Signed acceleration multiplier (negative = reverse/brake)." } => "Acceleration along the player's current facing direction.",
        Turn { radians: f32 => "Rotation angle in radians." } => "Rotate the player's facing direction by `radians` (positive = clockwise in screen space).",
        Dash { speed_mult: f32 => "Multiplier applied to [`ProceduralPlayerSpec::speed`]." } => "Burst movement along the player's current facing direction.",
        Fire { speed: f32 => "Normalized projectile travel speed per step." } => "Fire a projectile along the player's current facing direction.",
    }
    /// Interpretation of continuous action vectors when `action_space` is [`ActionSpace::Continuous`].
    #[serde(rename_all = "snake_case")]
    [Default] ContinuousControlMode {
        #[default] VelocityXy => "Two-axis velocity control `(vx, vy)` scaled by player speed.",
        SteerThrottle => "Steering + throttle control `(steer, throttle)` rotating and thrusting along facing.",
    }
    /// Visual backdrop pattern for a procedural environment.
    #[serde(rename_all = "snake_case")]
    [Default] ProceduralBackdrop {
        #[default] Grid => "Subtle Cartesian coordinate grid.",
        Arena => "Checkerboard arena with boundary rail and centre ring.",
        Road => "Top-down road with shoulders and dashed lane markings.",
        Corridor => "Framed corridor with tiled floor panels.",
        Space => "Deep space gradient with deterministic starfield.",
        Plain => "Minimal solid/vignette backdrop.",
    }
    /// Visual silhouette primitive used to render the player or an entity archetype.
    #[serde(rename_all = "snake_case")]
    [Default] ProceduralShape {
        #[default] Circle => "Solid anti-aliased disc.",
        Rect => "Axis-aligned square/rectangle.",
        Triangle => "Heading-aligned triangle.",
        Diamond => "Four-point diamond.",
        Ring => "Hollow ring / annulus.",
        Ship => "Heading-aligned starship delta silhouette.",
        Car => "Heading-aligned top-down vehicle with windshield and headlights.",
    }
    /// High-level semantic role of an entity archetype.
    #[serde(rename_all = "snake_case")]
    [Default] ProceduralRole {
        #[default] Target => "Collectible objective or score target.",
        Hazard => "Harmful entity or enemy.",
        Obstacle => "Physical blocker.",
        Checkpoint => "Waypoint or gate.",
        Ally => "Friendly non-hostile entity.",
        Zone => "Non-blocking spatial region marker.",
    }
    /// Autonomous motion policy for an entity archetype.
    #[serde(rename_all = "snake_case")]
    [Default] ProceduralMotion {
        #[default] Static => "Remains stationary.",
        Patrol => "Moves linearly along an axis/heading and bounces off walls.",
        Wander => "Smoothly perturbs heading each step and bounces off walls.",
        ChasePlayer => "Moves directly toward the player.",
        FleePlayer => "Moves directly away from the player.",
        Orbit => "Orbits around its spawn anchor point.",
        ScrollDown => "Scrolls downward from top to bottom (wrapping when `respawn` is true).",
        ScrollLeft => "Scrolls leftward from right to left (wrapping when `respawn` is true).",
        Bounce => "Bounces diagonally off playfield boundaries and solid walls.",
        SineWave => "Moves horizontally while oscillating vertically along a sine wave.",
    }
    /// Spatial region used when placing or respawning entities.
    #[serde(rename_all = "snake_case")]
    [Default] ProceduralSpawnRegion {
        #[default] Anywhere => "Uniformly across the interior playfield.",
        Edges => "Along any of the four outer edges.",
        Top => "Top band of the playfield.",
        Bottom => "Bottom band of the playfield.",
        Left => "Left band of the playfield.",
        Right => "Right band of the playfield.",
        Center => "Central playfield box.",
        Ring => "Annular ring around the centre of the playfield.",
    }
    /// Side effect executed when the player contacts an entity matching a [`ProceduralContactRule`].
    #[serde(rename_all = "snake_case")]
    [Default] ProceduralContactEffect {
        #[default] CollectRespawn => "Collect the entity and respawn it in its spawn region.",
        CollectRemove => "Collect the entity and remove it permanently for the episode.",
        Bounce => "Elastically separate the player and entity.",
        Damage => "Subtract 1 HP from the player (terminating if HP reaches 0).",
        TerminateWin => "Terminate the episode immediately as a win (`event::GOAL`).",
        TerminateLoss => "Terminate the episode immediately as a loss (`event::MISS`).",
    }
}

crate::data_structs! {
    /// Visual colour palette and backdrop style for a procedural environment.
    #[serde(default)]
    @default [Eq] ProceduralTheme {
        pub background: [u8; 3] = [22, 26, 36] => "Primary background RGB colour.",
        pub accent: [u8; 3] = [56, 74, 102] => "Secondary accent RGB colour for gridlines, markings, and highlights.",
        pub wall_color: [u8; 3] = [92, 104, 126] => "Solid wall fill RGB colour.",
        pub style: ProceduralBackdrop => "Backdrop rendering style.",
    }
    /// Player configuration in normalized `[0, 1]` world coordinates.
    #[serde(default)]
    @default ProceduralPlayerSpec {
        pub class_name: String = "player".into() => "Semantic entity class name emitted in [`crate::world::types::StepInfo`] and bounding boxes.",
        pub shape: ProceduralShape => "Player visual silhouette.",
        pub color: [u8; 3] = [35, 220, 245] => "Player RGB colour.",
        pub radius: f32 = 0.055 => "Collision and visual radius in normalized units (`0.02..=0.20`).",
        pub speed: f32 = 0.045 => "Base movement speed in normalized units per step (`0.005..=0.25`).",
        pub start_pos: [f32; 2] = [0.5, 0.5] => "Normalized starting position `[x, y]` (`0.05..=0.95`).",
        pub hp: u32 = 1 => "Initial hit points (`1..=20`).",
    }
    /// Static axis-aligned wall rectangle in normalized `[0, 1]` coordinates.
    #[serde(default)]
    @default ProceduralWall {
        pub x: f32 => "Left edge in `[0, 1]`.",
        pub y: f32 => "Top edge in `[0, 1]`.",
        pub w: f32 = 0.1 => "Width in `(0, 1]`.",
        pub h: f32 = 0.1 => "Height in `(0, 1]`.",
        pub solid: bool = true => "If true, blocks movement and projectiles.",
        pub deadly: bool => "If true, touching this wall deals damage to the player.",
    }
    /// Specification of one spawnable entity archetype.
    #[serde(default)]
    @default ProceduralEntitySpec {
        pub class_name: String = "target".into() => "Semantic entity class name emitted in [`crate::world::types::StepInfo`] and bounding boxes.",
        pub role: ProceduralRole => "High-level semantic role.",
        pub shape: ProceduralShape = ProceduralShape::Diamond => "Visual silhouette shape.",
        pub color: [u8; 3] = [250, 210, 40] => "Entity RGB colour.",
        pub radius: f32 = 0.05 => "Normalized radius (`0.015..=0.20`).",
        pub count: u32 = 2 => "Number of instances to spawn (`1..=16`).",
        pub respawn: bool = true => "Whether destroyed/scrolled-off entities respawn.",
        pub motion: ProceduralMotion => "Autonomous motion behaviour.",
        pub speed: f32 => "Normalized movement speed per step (`0.0..=0.20`).",
        pub spawn_region: ProceduralSpawnRegion => "Spatial spawn region.",
    }
    /// Reward and gameplay effect triggered on player-entity overlap.
    #[serde(default)]
    @default ProceduralContactRule {
        pub with_class: String = "target".into() => "Entity `class_name` that triggers this rule.",
        pub reward: f32 = 1.0 => "Reward added to step reward and cumulative score on contact.",
        pub effect: ProceduralContactEffect => "Gameplay side effect applied on contact.",
    }
    /// Reward shaping, contact rules, and win threshold for a procedural environment.
    #[serde(default)]
    @default ProceduralRules {
        pub step_reward: f32 => "Constant per-step living reward/cost (`-10.0..=10.0`).",
        pub approach_class: Option<String> = Some("target".into()) => "Optional class name for potential-based approach reward shaping.",
        pub approach_weight: f32 = 0.5 => "Multiplier applied to `(prev_dist - new_dist)` toward the nearest `approach_class` entity.",
        pub avoid_class: Option<String> => "Optional class name for proximity avoidance penalty.",
        pub avoid_min_dist: f32 = 0.18 => "Normalized distance threshold below which avoidance penalty applies.",
        pub avoid_penalty: f32 => "Penalty magnitude subtracted when closer than `avoid_min_dist`.",
        pub align_class: Option<String> => "Optional class name for axis-alignment shaping reward.",
        pub align_axis: Option<String> => "Axis to align on: `Some(\"x\")`, `Some(\"y\")`, or `None` (best of x/y).",
        pub align_weight: f32 => "Multiplier applied to `(1.0 - axis_error)` toward the nearest `align_class` entity.",
        pub contacts: Vec<ProceduralContactRule> = vec![ProceduralContactRule::default()] => "Contact rules evaluated when the player overlaps active entities.",
        pub goal_score: Option<f32> => "Optional cumulative score threshold that ends the episode with `DoneFlag::Terminated` and `event::GOAL`.",
    }
    /// Complete, data-driven specification for a deterministic procedural RL environment.
    #[serde(default)]
    @default ProceduralEnvSpec {
        pub name: String = "procedural_demo".into() => "Short environment identifier (non-empty, max 80 chars).",
        pub description: String = "Default procedural collect environment".into() => "Optional human-readable description (max 500 chars).",
        pub resolution: [u32; 2] = [64, 64] => "Output frame `[width, height]` in pixels (`32..=512`).",
        pub fps: f32 = 15.0 => "Nominal simulation framerate (`> 0.0`, `<= 120.0`).",
        pub max_steps: u32 = 128 => "Maximum steps per episode (`8..=2048`).",
        pub action_space: ActionSpace = ActionSpace::Discrete { names: Vec::from(["stay", "up", "down", "left", "right"].map(String::from)) } => "Discrete or continuous action space.",
        pub action_bindings: Vec<ProceduralActionBinding> => "Explicit discrete action bindings; when empty for discrete spaces, derived from action names.",
        pub continuous_mode: ContinuousControlMode => "Control mapping when `action_space` is [`ActionSpace::Continuous`].",
        pub theme: ProceduralTheme => "Visual palette and backdrop pattern.",
        pub player: ProceduralPlayerSpec => "Player entity configuration.",
        pub walls: Vec<ProceduralWall> => "Static walls (at most 24).",
        pub entities: Vec<ProceduralEntitySpec> = vec![ProceduralEntitySpec::default()] => "Entity archetypes (`1..=12`).",
        pub rules: ProceduralRules => "Reward shaping and contact rules.",
        @opt pub domain_rand: Option<ProceduralDomainRandConfig> => "Optional per-reset visual and geometric domain randomization configuration.",
    }
}
