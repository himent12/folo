//! Strict validation, class-list derivation, action-binding inference, and demo constructors for [`ProceduralEnvSpec`].

use super::spec::{
    ContinuousControlMode, MAX_PROCEDURAL_DIM, MAX_PROCEDURAL_ENTITIES, MAX_PROCEDURAL_STEPS,
    MAX_PROCEDURAL_WALLS, MIN_PROCEDURAL_DIM, MIN_PROCEDURAL_STEPS, ProceduralActionBinding,
    ProceduralContactEffect, ProceduralContactRule, ProceduralEntitySpec, ProceduralEnvSpec,
    ProceduralMotion, ProceduralPlayerSpec, ProceduralRole, ProceduralRules, ProceduralShape,
    ProceduralSpawnRegion, ProceduralTheme, ProceduralWall,
};
use crate::error::{DataError, Result};
use crate::world::types::ActionSpace;
use std::f32::consts::{FRAC_1_SQRT_2, TAU};

impl ProceduralEnvSpec {
    /// Strictly validates every field, numeric range, action space, wall, entity, and rule in this spec.
    pub fn validate(&self) -> Result<()> {
        if self.name.trim().is_empty() || self.name.chars().count() > 80 {
            return Err(DataError::Config(format!(
                "procedural env name must be non-empty and at most 80 chars, got {:?}",
                self.name
            )));
        }
        if self.description.chars().count() > 500 {
            return Err(DataError::Config(format!(
                "procedural env description exceeds 500 chars ({})",
                self.description.chars().count()
            )));
        }
        for (axis, &dim) in self.resolution.iter().enumerate() {
            if !(MIN_PROCEDURAL_DIM..=MAX_PROCEDURAL_DIM).contains(&dim) {
                return Err(DataError::Config(format!(
                    "procedural env resolution[{axis}] must be in {MIN_PROCEDURAL_DIM}..={MAX_PROCEDURAL_DIM}, got {dim}"
                )));
            }
        }
        if !self.fps.is_finite() || self.fps <= 0.0 || self.fps > 120.0 {
            return Err(DataError::Config(format!(
                "procedural env fps must be finite in (0, 120], got {}",
                self.fps
            )));
        }
        if !(MIN_PROCEDURAL_STEPS..=MAX_PROCEDURAL_STEPS).contains(&self.max_steps) {
            return Err(DataError::Config(format!(
                "procedural env max_steps must be in {MIN_PROCEDURAL_STEPS}..={MAX_PROCEDURAL_STEPS}, got {}",
                self.max_steps
            )));
        }
        self.action_space.validate()?;
        if let ActionSpace::Discrete { names } = &self.action_space
            && !self.action_bindings.is_empty()
            && self.action_bindings.len() != names.len()
        {
            return Err(DataError::Config(format!(
                "procedural env action_bindings length ({}) must match discrete action count ({})",
                self.action_bindings.len(),
                names.len()
            )));
        }
        for (i, b) in self.action_bindings.iter().enumerate() {
            validate_binding(i, b)?;
        }
        validate_player(&self.player)?;
        if self.walls.len() > MAX_PROCEDURAL_WALLS {
            return Err(DataError::Config(format!(
                "procedural env supports at most {MAX_PROCEDURAL_WALLS} walls, got {}",
                self.walls.len()
            )));
        }
        for (i, w) in self.walls.iter().enumerate() {
            validate_wall(i, w)?;
        }
        if self.entities.is_empty() || self.entities.len() > MAX_PROCEDURAL_ENTITIES {
            return Err(DataError::Config(format!(
                "procedural env requires 1..={MAX_PROCEDURAL_ENTITIES} entity archetypes, got {}",
                self.entities.len()
            )));
        }
        for (i, e) in self.entities.iter().enumerate() {
            validate_entity(i, e)?;
        }
        validate_rules(&self.rules)?;
        if let Some(ref dr) = self.domain_rand {
            dr.validate()?;
        }
        Ok(())
    }

    /// Returns the deterministic deduplicated ordered semantic class list:
    /// player class first, then entity classes in spec order, plus `"projectile"` if any `Fire` binding exists.
    pub fn class_names(&self) -> Vec<String> {
        let mut out = Vec::with_capacity(1 + self.entities.len() + 1);
        out.push(self.player.class_name.clone());
        for ent in &self.entities {
            if !out.contains(&ent.class_name) {
                out.push(ent.class_name.clone());
            }
        }
        if self.has_fire_action() && !out.iter().any(|c| c == "projectile") {
            out.push("projectile".into());
        }
        out
    }

    /// Returns true if this environment can spawn player projectiles via a [`ProceduralActionBinding::Fire`]
    /// action (explicit or auto-derived) or a 3rd continuous fire axis.
    pub(crate) fn has_fire_action(&self) -> bool {
        if self.effective_bindings().iter().any(|b| matches!(b, ProceduralActionBinding::Fire { .. })) {
            return true;
        }
        if let ActionSpace::Continuous { dim, names, .. } = &self.action_space
            && *dim >= 3
        {
            let lower = names[2].trim().to_ascii_lowercase();
            return lower.contains("fire") || lower.contains("shoot") || lower == "action";
        }
        false
    }

    /// Returns effective discrete action bindings: explicit [`Self::action_bindings`] when provided,
    /// otherwise auto-derived from [`ActionSpace::Discrete`] action names.
    pub fn effective_bindings(&self) -> Vec<ProceduralActionBinding> {
        if !self.action_bindings.is_empty() {
            return self.action_bindings.clone();
        }
        let ActionSpace::Discrete { names } = &self.action_space else {
            return Vec::new();
        };
        let has_turn = names.iter().any(|n| {
            let k = normalize_action_name(n);
            matches!(
                k.as_str(),
                "steer_left" | "steer_right" | "turn_left" | "turn_right" | "rotate_left" | "rotate_right"
            ) || k.contains("steer_")
                || k.contains("turn_")
        });
        names.iter().map(|n| derive_binding(n, has_turn)).collect()
    }

    /// Constructs a ready-to-run, valid demo specification from a name, class list, action space, and resolution.
    pub fn default_demo(
        name: &str,
        classes: &[String],
        action_space: ActionSpace,
        resolution: [u32; 2],
    ) -> Self {
        let clean_name = if name.trim().is_empty() {
            "procedural_demo".to_string()
        } else {
            name.trim().chars().take(80).collect()
        };
        let continuous_mode = match &action_space {
            ActionSpace::Continuous { names, .. }
                if names.iter().any(|n| {
                    let l = n.to_ascii_lowercase();
                    l.contains("steer") || l.contains("throttle")
                }) =>
            {
                ContinuousControlMode::SteerThrottle
            }
            _ => ContinuousControlMode::VelocityXy,
        };
        let player_class =
            classes.first().map(|s| s.trim()).filter(|s| !s.is_empty()).unwrap_or("player").to_string();

        let mut entity_classes: Vec<String> = Vec::new();
        for c in classes.iter().skip(1) {
            let trimmed = c.trim();
            if !trimmed.is_empty()
                && trimmed != player_class
                && trimmed != "projectile"
                && !entity_classes.iter().any(|e| e == trimmed)
                && entity_classes.len() < MAX_PROCEDURAL_ENTITIES
            {
                entity_classes.push(trimmed.to_string());
            }
        }
        if entity_classes.is_empty() {
            entity_classes.push("target".into());
            entity_classes.push("hazard".into());
        }

        const PALETTE: [[u8; 3]; 6] =
            [[250, 210, 40], [235, 65, 85], [135, 150, 170], [65, 225, 130], [180, 105, 250], [250, 145, 50]];
        const SHAPES: [ProceduralShape; 6] = [
            ProceduralShape::Diamond,
            ProceduralShape::Triangle,
            ProceduralShape::Rect,
            ProceduralShape::Ring,
            ProceduralShape::Circle,
            ProceduralShape::Ship,
        ];

        let mut entities = Vec::with_capacity(entity_classes.len());
        let mut contacts = Vec::new();
        let mut approach_class = None;
        let mut avoid_class = None;

        for (i, cls) in entity_classes.iter().enumerate() {
            let lower = cls.to_ascii_lowercase();
            let role = if lower.contains("hazard") || lower.contains("enemy") || lower.contains("spike") {
                ProceduralRole::Hazard
            } else if lower.contains("wall") || lower.contains("obstacle") || lower.contains("rock") {
                ProceduralRole::Obstacle
            } else if lower.contains("check") || lower.contains("gate") || lower.contains("ring") {
                ProceduralRole::Checkpoint
            } else if i == 0 {
                ProceduralRole::Target
            } else if i == 1 {
                ProceduralRole::Hazard
            } else {
                ProceduralRole::Obstacle
            };

            let (motion, speed, count, respawn) = match role {
                ProceduralRole::Target | ProceduralRole::Checkpoint => {
                    if approach_class.is_none() {
                        approach_class = Some(cls.clone());
                    }
                    contacts.push(ProceduralContactRule {
                        with_class: cls.clone(),
                        reward: 1.0,
                        effect: ProceduralContactEffect::CollectRespawn,
                    });
                    (ProceduralMotion::Static, 0.0, 2, true)
                }
                ProceduralRole::Hazard => {
                    if avoid_class.is_none() {
                        avoid_class = Some(cls.clone());
                    }
                    contacts.push(ProceduralContactRule {
                        with_class: cls.clone(),
                        reward: -1.0,
                        effect: ProceduralContactEffect::Damage,
                    });
                    (ProceduralMotion::Patrol, 0.025, 2, true)
                }
                ProceduralRole::Obstacle => {
                    contacts.push(ProceduralContactRule {
                        with_class: cls.clone(),
                        reward: -0.1,
                        effect: ProceduralContactEffect::Bounce,
                    });
                    (ProceduralMotion::Static, 0.0, 2, false)
                }
                ProceduralRole::Ally | ProceduralRole::Zone => (ProceduralMotion::Wander, 0.015, 1, false),
            };

            entities.push(ProceduralEntitySpec {
                class_name: cls.clone(),
                role,
                shape: SHAPES[i % SHAPES.len()],
                color: PALETTE[i % PALETTE.len()],
                radius: 0.05,
                count,
                respawn,
                motion,
                speed,
                spawn_region: ProceduralSpawnRegion::Anywhere,
            });
        }

        let rules = ProceduralRules {
            step_reward: 0.0,
            approach_class,
            approach_weight: 0.5,
            avoid_class: avoid_class.clone(),
            avoid_min_dist: 0.18,
            avoid_penalty: if avoid_class.is_some() { 0.25 } else { 0.0 },
            align_class: None,
            align_axis: None,
            align_weight: 0.0,
            contacts,
            goal_score: None,
        };

        Self {
            name: clean_name.clone(),
            description: format!("Procedural RL environment: {clean_name}"),
            resolution,
            fps: 15.0,
            max_steps: 128,
            action_space,
            action_bindings: Vec::new(),
            continuous_mode,
            theme: ProceduralTheme::default(),
            player: ProceduralPlayerSpec {
                class_name: player_class,
                hp: 3,
                ..ProceduralPlayerSpec::default()
            },
            walls: Vec::new(),
            entities,
            rules,
            domain_rand: None,
        }
    }
}

fn normalize_action_name(name: &str) -> String {
    name.trim().to_ascii_lowercase().replace(['-', ' '], "_")
}

fn derive_binding(name: &str, has_turn: bool) -> ProceduralActionBinding {
    let k = normalize_action_name(name);
    match k.as_str() {
        "stay" | "noop" | "none" | "idle" | "wait" | "stop" => ProceduralActionBinding::Noop,
        "up" | "north" | "move_up" => ProceduralActionBinding::Move { dx: 0.0, dy: -1.0 },
        "down" | "south" | "move_down" => ProceduralActionBinding::Move { dx: 0.0, dy: 1.0 },
        "left" | "west" | "move_left" => ProceduralActionBinding::Move { dx: -1.0, dy: 0.0 },
        "right" | "east" | "move_right" => ProceduralActionBinding::Move { dx: 1.0, dy: 0.0 },
        "up_left" | "north_west" | "nw" => {
            ProceduralActionBinding::Move { dx: -FRAC_1_SQRT_2, dy: -FRAC_1_SQRT_2 }
        }
        "up_right" | "north_east" | "ne" => {
            ProceduralActionBinding::Move { dx: FRAC_1_SQRT_2, dy: -FRAC_1_SQRT_2 }
        }
        "down_left" | "south_west" | "sw" => {
            ProceduralActionBinding::Move { dx: -FRAC_1_SQRT_2, dy: FRAC_1_SQRT_2 }
        }
        "down_right" | "south_east" | "se" => {
            ProceduralActionBinding::Move { dx: FRAC_1_SQRT_2, dy: FRAC_1_SQRT_2 }
        }
        "forward" if has_turn => ProceduralActionBinding::Thrust { accel: 1.0 },
        "forward" => ProceduralActionBinding::Move { dx: 0.0, dy: -1.0 },
        "back" | "backward" if has_turn => ProceduralActionBinding::Thrust { accel: -0.75 },
        "back" | "backward" => ProceduralActionBinding::Move { dx: 0.0, dy: 1.0 },
        "thrust" | "accelerate" | "gas" => ProceduralActionBinding::Thrust { accel: 1.0 },
        "brake" | "reverse" => ProceduralActionBinding::Thrust { accel: -0.75 },
        "steer_left" | "turn_left" | "rotate_left" | "ccw" => {
            ProceduralActionBinding::Turn { radians: -0.35 }
        }
        "steer_right" | "turn_right" | "rotate_right" | "cw" => {
            ProceduralActionBinding::Turn { radians: 0.35 }
        }
        "dash" | "boost" | "sprint" | "jump" => ProceduralActionBinding::Dash { speed_mult: 2.2 },
        "fire" | "shoot" | "action" | "attack" | "laser" | "zap" => {
            ProceduralActionBinding::Fire { speed: 0.085 }
        }
        _ if k.contains("fire") || k.contains("shoot") => ProceduralActionBinding::Fire { speed: 0.085 },
        _ if k.contains("dash") || k.contains("boost") => ProceduralActionBinding::Dash { speed_mult: 2.2 },
        _ if k.contains("turn_left") || k.contains("steer_left") => {
            ProceduralActionBinding::Turn { radians: -0.35 }
        }
        _ if k.contains("turn_right") || k.contains("steer_right") => {
            ProceduralActionBinding::Turn { radians: 0.35 }
        }
        _ if k.contains("up") || k.contains("north") => ProceduralActionBinding::Move { dx: 0.0, dy: -1.0 },
        _ if k.contains("down") || k.contains("south") => ProceduralActionBinding::Move { dx: 0.0, dy: 1.0 },
        _ if k.contains("left") || k.contains("west") => ProceduralActionBinding::Move { dx: -1.0, dy: 0.0 },
        _ if k.contains("right") || k.contains("east") => ProceduralActionBinding::Move { dx: 1.0, dy: 0.0 },
        _ if k.contains("forward") || k.contains("thrust") => ProceduralActionBinding::Thrust { accel: 1.0 },
        _ if k.contains("back") || k.contains("reverse") => ProceduralActionBinding::Thrust { accel: -0.75 },
        _ => ProceduralActionBinding::Noop,
    }
}

fn check_range(name: &str, v: f32, lo: f32, hi: f32) -> Result<()> {
    if !v.is_finite() || v < lo || v > hi {
        return Err(DataError::Config(format!("{name} must be finite in {lo}..={hi}, got {v}")));
    }
    Ok(())
}

fn validate_binding(idx: usize, b: &ProceduralActionBinding) -> Result<()> {
    match *b {
        ProceduralActionBinding::Noop => Ok(()),
        ProceduralActionBinding::Move { dx, dy } => {
            check_range(&format!("action_bindings[{idx}].dx"), dx, -10.0, 10.0)?;
            check_range(&format!("action_bindings[{idx}].dy"), dy, -10.0, 10.0)
        }
        ProceduralActionBinding::Thrust { accel } => {
            check_range(&format!("action_bindings[{idx}].accel"), accel, -10.0, 10.0)
        }
        ProceduralActionBinding::Turn { radians } => {
            check_range(&format!("action_bindings[{idx}].radians"), radians, -TAU, TAU)
        }
        ProceduralActionBinding::Dash { speed_mult } => {
            if !speed_mult.is_finite() || speed_mult <= 0.0 || speed_mult > 10.0 {
                return Err(DataError::Config(format!(
                    "action_bindings[{idx}].speed_mult must be finite in (0, 10], got {speed_mult}"
                )));
            }
            Ok(())
        }
        ProceduralActionBinding::Fire { speed } => {
            if !speed.is_finite() || speed <= 0.0 || speed > 0.5 {
                return Err(DataError::Config(format!(
                    "action_bindings[{idx}].speed must be finite in (0, 0.5], got {speed}"
                )));
            }
            Ok(())
        }
    }
}

fn validate_player(p: &ProceduralPlayerSpec) -> Result<()> {
    if p.class_name.trim().is_empty() {
        return Err(DataError::Config("player.class_name must be non-empty".into()));
    }
    check_range("player.radius", p.radius, 0.02, 0.20)?;
    check_range("player.speed", p.speed, 0.005, 0.25)?;
    check_range("player.start_pos[0]", p.start_pos[0], 0.05, 0.95)?;
    check_range("player.start_pos[1]", p.start_pos[1], 0.05, 0.95)?;
    if !(1..=20).contains(&p.hp) {
        return Err(DataError::Config(format!("player.hp must be in 1..=20, got {}", p.hp)));
    }
    Ok(())
}

fn validate_wall(idx: usize, w: &ProceduralWall) -> Result<()> {
    const SLACK: f32 = 1e-4;
    if !(w.x.is_finite() && w.y.is_finite() && w.w.is_finite() && w.h.is_finite()) {
        return Err(DataError::Config(format!("walls[{idx}] has non-finite coordinates")));
    }
    if !(0.0..=1.0).contains(&w.x)
        || !(0.0..=1.0).contains(&w.y)
        || w.w <= 0.0
        || w.h <= 0.0
        || w.x + w.w > 1.0 + SLACK
        || w.y + w.h > 1.0 + SLACK
    {
        return Err(DataError::Config(format!(
            "walls[{idx}] rect ({}, {}, {}, {}) must lie inside [0, 1] with positive size",
            w.x, w.y, w.w, w.h
        )));
    }
    Ok(())
}

fn validate_entity(idx: usize, e: &ProceduralEntitySpec) -> Result<()> {
    if e.class_name.trim().is_empty() {
        return Err(DataError::Config(format!("entities[{idx}].class_name must be non-empty")));
    }
    check_range(&format!("entities[{idx}].radius"), e.radius, 0.015, 0.20)?;
    if !(1..=16).contains(&e.count) {
        return Err(DataError::Config(format!("entities[{idx}].count must be in 1..=16, got {}", e.count)));
    }
    check_range(&format!("entities[{idx}].speed"), e.speed, 0.0, 0.20)
}

fn validate_rules(r: &ProceduralRules) -> Result<()> {
    check_range("rules.step_reward", r.step_reward, -10.0, 10.0)?;
    for (label, opt) in [
        ("rules.approach_class", &r.approach_class),
        ("rules.avoid_class", &r.avoid_class),
        ("rules.align_class", &r.align_class),
    ] {
        if let Some(cls) = opt
            && cls.trim().is_empty()
        {
            return Err(DataError::Config(format!("{label} must be non-empty when set")));
        }
    }
    check_range("rules.approach_weight", r.approach_weight, -100.0, 100.0)?;
    check_range("rules.avoid_min_dist", r.avoid_min_dist, 0.0, 1.0)?;
    check_range("rules.avoid_penalty", r.avoid_penalty, -100.0, 100.0)?;
    if let Some(axis) = &r.align_axis
        && axis != "x"
        && axis != "y"
    {
        return Err(DataError::Config(format!("rules.align_axis must be \"x\" or \"y\", got {axis:?}")));
    }
    check_range("rules.align_weight", r.align_weight, -100.0, 100.0)?;
    for (i, c) in r.contacts.iter().enumerate() {
        if c.with_class.trim().is_empty() {
            return Err(DataError::Config(format!("rules.contacts[{i}].with_class must be non-empty")));
        }
        check_range(&format!("rules.contacts[{i}].reward"), c.reward, -1000.0, 1000.0)?;
    }
    if let Some(goal) = r.goal_score
        && (!goal.is_finite() || goal <= 0.0)
    {
        return Err(DataError::Config(format!("rules.goal_score must be finite and > 0.0, got {goal}")));
    }
    Ok(())
}
