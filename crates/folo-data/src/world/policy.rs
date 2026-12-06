//! Deterministic scripted policies (`Random`, `Expert`, `Mixed`) for synthetic world environments.
//!
//! Zero `libm` calls: uses only IEEE basic ops (`+ - * / sqrt`) and [`Rng`].

use crate::rng::Rng;
use crate::world::types::{Action, ActionSpace, StepInfo, event};
use serde::{Deserialize, Serialize};

/// Behaviour profile for [`ScriptedPolicy`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum PolicyKind {
    /// Sticky random exploration: repeats the previous action with probability `sticky_prob`.
    Random {
        /// Probability in `[0, 1]` of repeating the previous action.
        sticky_prob: f32,
    },
    /// Deterministic closed-loop expert tailored to each built-in environment (`arena`, `breakout`, `drive`,
    /// `pong`, `snake`, `shooter`, `pacman`).
    Expert,
    /// Blend of expert control, sticky random exploration, and adversarial boundary/extreme-action probes.
    Mixed {
        /// Probability of choosing the expert action on non-sticky, non-probe steps.
        expert_prob: f32,
        /// Probability of sticking with the previous action.
        sticky_prob: f32,
        /// Probability of launching a short extreme-action edge-probe burst.
        edge_probe_prob: f32,
    },
}

impl Default for PolicyKind {
    fn default() -> Self {
        PolicyKind::Mixed { expert_prob: 0.55, sticky_prob: 0.65, edge_probe_prob: 0.12 }
    }
}

/// Trait implemented by policies that pick an [`Action`] given the current [`StepInfo`] and [`Rng`].
pub trait Policy: Send {
    /// Resets any internal sticky/burst state at the start of an episode.
    fn reset(&mut self) {}

    /// Picks the next action for `env_name` within `space`.
    fn act(&mut self, env_name: &str, space: &ActionSpace, info: &StepInfo, rng: &mut Rng) -> Action;
}

/// Stateful deterministic scripted policy driven by [`PolicyKind`].
#[derive(Clone, Debug)]
pub struct ScriptedPolicy {
    kind: PolicyKind,
    last_action: Option<Action>,
    probe_remaining: u8,
    probe_action: Option<Action>,
}

impl ScriptedPolicy {
    /// Creates a new scripted policy of `kind`.
    pub fn new(kind: PolicyKind) -> Self {
        ScriptedPolicy { kind, last_action: None, probe_remaining: 0, probe_action: None }
    }

    /// The policy's configuration.
    pub fn kind(&self) -> &PolicyKind {
        &self.kind
    }
}

impl Policy for ScriptedPolicy {
    fn reset(&mut self) {
        self.last_action = None;
        self.probe_remaining = 0;
        self.probe_action = None;
    }

    fn act(&mut self, env_name: &str, space: &ActionSpace, info: &StepInfo, rng: &mut Rng) -> Action {
        let action = match &self.kind {
            PolicyKind::Random { sticky_prob } => {
                if let Some(prev) = &self.last_action
                    && rng.chance(*sticky_prob)
                {
                    prev.clone()
                } else {
                    sample_random_action(space, rng)
                }
            }
            PolicyKind::Expert => expert_action(env_name, space, info),
            PolicyKind::Mixed { expert_prob, sticky_prob, edge_probe_prob } => {
                if self.probe_remaining > 0 {
                    self.probe_remaining -= 1;
                    self.probe_action.clone().unwrap_or_else(|| sample_edge_action(space, rng))
                } else if rng.chance(*edge_probe_prob) {
                    let act = sample_edge_action(space, rng);
                    self.probe_remaining = (2 + rng.below(4)) as u8;
                    self.probe_action = Some(act.clone());
                    act
                } else if let Some(prev) = &self.last_action
                    && rng.chance(*sticky_prob)
                {
                    prev.clone()
                } else if rng.chance(*expert_prob) {
                    expert_action(env_name, space, info)
                } else {
                    sample_random_action(space, rng)
                }
            }
        };
        self.last_action = Some(action.clone());
        action
    }
}

fn sample_random_action(space: &ActionSpace, rng: &mut Rng) -> Action {
    match space {
        ActionSpace::Discrete { names } => Action::Discrete(rng.below(names.len()) as u32),
        ActionSpace::Continuous { dim, low, high, .. } => {
            Action::Continuous((0..*dim).map(|i| rng.uniform(low[i], high[i])).collect())
        }
    }
}

fn sample_edge_action(space: &ActionSpace, rng: &mut Rng) -> Action {
    match space {
        ActionSpace::Discrete { names } => {
            // Bias toward non-noop directional actions when available.
            if names.len() > 1 {
                Action::Discrete((1 + rng.below(names.len() - 1)) as u32)
            } else {
                Action::Discrete(0)
            }
        }
        ActionSpace::Continuous { dim, low, high, .. } => {
            Action::Continuous((0..*dim).map(|i| if rng.chance(0.5) { high[i] } else { low[i] }).collect())
        }
    }
}

/// Stateless closed-loop expert policy for built-in environments.
pub fn expert_action(env_name: &str, space: &ActionSpace, info: &StepInfo) -> Action {
    match env_name {
        "arena" => arena_expert(space, info),
        "breakout" => breakout_expert(space, info),
        "drive" => drive_expert(space, info),
        "pong" => pong_expert(space, info),
        "snake" => snake_expert(space, info),
        "shooter" => shooter_expert(space, info),
        "pacman" => pacman_expert(space, info),
        _ => space.default_action(),
    }
}

fn arena_expert(space: &ActionSpace, info: &StepInfo) -> Action {
    let Some(player) = info.entities.iter().find(|e| e.kind == "player" && e.active) else {
        return space.default_action();
    };
    // Seek nearest active star.
    let target = info.entities.iter().filter(|e| e.kind == "star" && e.active).min_by(|a, b| {
        let (adx, ady) = (a.x - player.x, a.y - player.y);
        let (bdx, bdy) = (b.x - player.x, b.y - player.y);
        let da = adx * adx + ady * ady;
        let db = bdx * bdx + bdy * bdy;
        da.total_cmp(&db)
    });
    let (mut dx, mut dy) = match target {
        Some(t) => (t.x - player.x, t.y - player.y),
        None => (0.0, 0.0),
    };
    let len = (dx * dx + dy * dy).sqrt();
    if len > 1e-4 {
        dx /= len;
        dy /= len;
    }
    // Repel gently from close obstacles and bouncers.
    for e in info.entities.iter().filter(|e| (e.kind == "bouncer" || e.kind == "obstacle") && e.active) {
        let rx = player.x - e.x;
        let ry = player.y - e.y;
        let d2 = rx * rx + ry * ry;
        let avoid = (player.radius + e.radius) * 2.2;
        if d2 > 1e-4 && d2 < avoid * avoid {
            let d = d2.sqrt();
            let w = (avoid - d) / avoid;
            dx += (rx / d) * w * 0.9;
            dy += (ry / d) * w * 0.9;
        }
    }
    let norm = (dx * dx + dy * dy).sqrt();
    if norm > 1e-4 {
        dx /= norm;
        dy /= norm;
    }

    match space {
        ActionSpace::Continuous { .. } => Action::Continuous(vec![dx.clamp(-1.0, 1.0), dy.clamp(-1.0, 1.0)]),
        ActionSpace::Discrete { .. } => {
            let thresh = 0.35;
            let ix = if dx < -thresh {
                -1
            } else if dx > thresh {
                1
            } else {
                0
            };
            let iy = if dy < -thresh {
                -1
            } else if dy > thresh {
                1
            } else {
                0
            };
            let code = match (ix, iy) {
                (0, -1) => 1,  // up
                (0, 1) => 2,   // down
                (-1, 0) => 3,  // left
                (1, 0) => 4,   // right
                (-1, -1) => 5, // up_left
                (1, -1) => 6,  // up_right
                (-1, 1) => 7,  // down_left
                (1, 1) => 8,   // down_right
                _ => 0,
            };
            Action::Discrete(code)
        }
    }
}

fn breakout_expert(space: &ActionSpace, info: &StepInfo) -> Action {
    let Some(paddle) = info.entities.iter().find(|e| e.kind == "paddle" && e.active) else {
        return space.default_action();
    };
    let Some(ball) = info.entities.iter().find(|e| e.kind == "ball" && e.active) else {
        return space.default_action();
    };
    let lead_x = ball.x + ball.vx * 1.5;
    let diff = lead_x - paddle.x;
    match space {
        ActionSpace::Continuous { .. } => {
            let cmd = (diff / paddle.radius.max(4.0)).clamp(-1.0, 1.0);
            Action::Continuous(vec![cmd])
        }
        ActionSpace::Discrete { .. } => {
            let deadband = paddle.radius * 0.25;
            if diff < -deadband {
                Action::Discrete(1) // left
            } else if diff > deadband {
                Action::Discrete(2) // right
            } else {
                Action::Discrete(0) // stay
            }
        }
    }
}

fn drive_expert(space: &ActionSpace, info: &StepInfo) -> Action {
    let Some(car) = info.entities.iter().find(|e| e.kind == "car" && e.active) else {
        return space.default_action();
    };
    let Some(gate) = info.entities.iter().find(|e| e.kind == "checkpoint" && e.active) else {
        return space.default_action();
    };
    let spd = (car.vx * car.vx + car.vy * car.vy).sqrt();
    if spd < 1e-3 {
        return match space {
            ActionSpace::Continuous { .. } => Action::Continuous(vec![0.0, 0.8]),
            ActionSpace::Discrete { .. } => Action::Discrete(1),
        };
    }
    let (hx, hy) = (car.vx / spd, car.vy / spd);
    let mut tx = gate.x - car.x;
    let mut ty = gate.y - car.y;
    let tlen = (tx * tx + ty * ty).sqrt().max(1e-4);
    tx /= tlen;
    ty /= tlen;

    // Gently evade patrolling hazard if close ahead.
    if let Some(haz) = info.entities.iter().find(|e| e.kind == "hazard" && e.active) {
        let rx = car.x - haz.x;
        let ry = car.y - haz.y;
        let d2 = rx * rx + ry * ry;
        let avoid = (car.radius + haz.radius) * 3.0;
        if d2 > 1e-4 && d2 < avoid * avoid {
            let d = d2.sqrt();
            let w = (avoid - d) / avoid;
            tx += (rx / d) * w * 1.1;
            ty += (ry / d) * w * 1.1;
            let n = (tx * tx + ty * ty).sqrt().max(1e-4);
            tx /= n;
            ty /= n;
        }
    }

    let cross = hx * ty - hy * tx;
    let dot = hx * tx + hy * ty;
    let steer = (cross * 2.2).clamp(-1.0, 1.0);
    let throttle = if dot < 0.0 { 0.25 } else { (0.45 + 0.55 * dot).clamp(0.2, 1.0) };

    match space {
        ActionSpace::Continuous { .. } => Action::Continuous(vec![steer, throttle]),
        ActionSpace::Discrete { .. } => {
            if steer < -0.25 {
                Action::Discrete(3) // left
            } else if steer > 0.25 {
                Action::Discrete(4) // right
            } else if throttle > 0.1 {
                Action::Discrete(1) // accel
            } else {
                Action::Discrete(0) // coast
            }
        }
    }
}

fn pong_expert(space: &ActionSpace, info: &StepInfo) -> Action {
    let Some(paddle) = info.entities.iter().find(|e| e.kind == "paddle" && e.active) else {
        return space.default_action();
    };
    let Some(ball) = info.entities.iter().find(|e| e.kind == "ball" && e.active) else {
        return space.default_action();
    };
    let target_y = if ball.vx < 0.0 {
        let steps = ((ball.x - paddle.x).max(0.0) / (-ball.vx).max(0.5)).clamp(0.0, 5.0);
        ball.y + ball.vy * (steps * 0.55)
    } else {
        ball.y
    };
    let diff = target_y - paddle.y;
    match space {
        ActionSpace::Continuous { .. } => {
            let cmd = (diff / paddle.radius.max(3.0)).clamp(-1.0, 1.0);
            Action::Continuous(vec![cmd])
        }
        ActionSpace::Discrete { .. } => {
            let deadband = paddle.radius * 0.22;
            if diff < -deadband {
                Action::Discrete(1) // up
            } else if diff > deadband {
                Action::Discrete(2) // down
            } else {
                Action::Discrete(0) // noop
            }
        }
    }
}

fn snake_expert(space: &ActionSpace, info: &StepInfo) -> Action {
    let Some(head) = info.entities.iter().find(|e| e.kind == "head" && e.active) else {
        return space.default_action();
    };
    let Some(apple) = info.entities.iter().find(|e| e.kind == "apple" && e.active) else {
        return space.default_action();
    };
    let bodies: Vec<_> = info.entities.iter().filter(|e| e.kind == "body" && e.active).collect();

    // Infer grid cell step in pixels from heading velocity or adjacent body segments.
    let mut step_x = head.vx.abs();
    let mut step_y = head.vy.abs();
    if step_x < 1e-3 || step_y < 1e-3 {
        let mut prev_x = head.x;
        let mut prev_y = head.y;
        for b in &bodies {
            let dx = (b.x - prev_x).abs();
            let dy = (b.y - prev_y).abs();
            if step_x < 1e-3 && dx > 0.5 {
                step_x = dx;
            }
            if step_y < 1e-3 && dy > 0.5 {
                step_y = dy;
            }
            prev_x = b.x;
            prev_y = b.y;
        }
    }
    let fallback = (head.radius * 2.27).max(2.0);
    if step_x < 1e-3 {
        step_x = fallback;
    }
    if step_y < 1e-3 {
        step_y = fallback;
    }

    let cur_dx = if head.vx > 0.25 {
        1
    } else if head.vx < -0.25 {
        -1
    } else {
        0
    };
    let cur_dy = if head.vy > 0.25 {
        1
    } else if head.vy < -0.25 {
        -1
    } else {
        0
    };

    let d_now = (head.x - apple.x).abs() / step_x + (head.y - apple.y).abs() / step_y;
    const CANDS: [(u32, i32, i32); 4] = [(1, 0, -1), (2, 0, 1), (3, -1, 0), (4, 1, 0)];

    let mut best_code = 0u32;
    let mut best_score = f32::NEG_INFINITY;
    for (code, dx, dy) in CANDS {
        // Ignore 180-degree reversal.
        if (cur_dx != 0 || cur_dy != 0) && dx == -cur_dx && dy == -cur_dy {
            continue;
        }
        let nx = head.x + dx as f32 * step_x;
        let ny = head.y + dy as f32 * step_y;

        let hits_body = bodies
            .iter()
            .take(bodies.len().saturating_sub(1))
            .any(|b| (nx - b.x).abs() < step_x * 0.55 && (ny - b.y).abs() < step_y * 0.55);
        let hits_top_left = nx < step_x * 0.45 || ny < step_y * 0.45;

        let d_next = (nx - apple.x).abs() / step_x + (ny - apple.y).abs() / step_y;
        let mut sc = d_now - d_next;
        if dx == cur_dx && dy == cur_dy {
            sc += 0.05;
        }
        if hits_body {
            sc -= 1000.0;
        }
        if hits_top_left {
            sc -= 500.0;
        }
        if sc > best_score {
            best_score = sc;
            best_code = code;
        }
    }

    match space {
        ActionSpace::Discrete { .. } => Action::Discrete(best_code),
        ActionSpace::Continuous { .. } => space.default_action(),
    }
}

fn shooter_expert(space: &ActionSpace, info: &StepInfo) -> Action {
    let Some(player) = info.entities.iter().find(|e| e.kind == "player" && e.active) else {
        return space.default_action();
    };

    // Dodge incoming enemy projectiles directly above the ship.
    let threat = info
        .entities
        .iter()
        .filter(|e| {
            e.kind == "enemy_bullet"
                && e.active
                && e.y < player.y + player.radius
                && (player.y - e.y) < player.radius * 9.5
                && (e.x - player.x).abs() < player.radius * 2.5
        })
        .max_by(|a, b| a.y.total_cmp(&b.y));

    if let Some(eb) = threat {
        let code = if eb.x >= player.x { if player.x < player.radius * 3.0 { 5 } else { 4 } } else { 5 };
        return match space {
            ActionSpace::Discrete { .. } => Action::Discrete(code),
            ActionSpace::Continuous { .. } => space.default_action(),
        };
    }

    // Target the lowest (most urgent) active alien, breaking ties by horizontal proximity.
    let target = info.entities.iter().filter(|e| e.kind == "enemy" && e.active).max_by(|a, b| {
        let sa = a.y * 1.4 - (a.x - player.x).abs() * 0.4;
        let sb = b.y * 1.4 - (b.x - player.x).abs() * 0.4;
        sa.total_cmp(&sb)
    });

    let code = match target {
        Some(enemy) => {
            let lead_x = enemy.x + enemy.vx * 2.2;
            let diff = lead_x - player.x;
            let deadband = player.radius * 0.45;
            if diff < -deadband {
                4 // left_fire
            } else if diff > deadband {
                5 // right_fire
            } else {
                3 // fire
            }
        }
        None => 0,
    };

    match space {
        ActionSpace::Discrete { .. } => Action::Discrete(code),
        ActionSpace::Continuous { .. } => space.default_action(),
    }
}

fn pacman_expert(space: &ActionSpace, info: &StepInfo) -> Action {
    let Some(player) = info.entities.iter().find(|e| e.kind == "player" && e.active) else {
        return space.default_action();
    };
    let cell = (player.radius * 2.32).max(2.0);
    let ghosts: Vec<_> = info.entities.iter().filter(|e| e.kind == "ghost" && e.active).collect();
    let frightened: Vec<_> =
        info.entities.iter().filter(|e| e.kind == "frightened_ghost" && e.active).collect();
    let power_pellets: Vec<_> =
        info.entities.iter().filter(|e| e.kind == "power_pellet" && e.active).collect();
    let pellets: Vec<_> = info.entities.iter().filter(|e| e.kind == "pellet" && e.active).collect();

    let dist_to = |x: f32, y: f32| {
        let (dx, dy) = (x - player.x, y - player.y);
        (dx * dx + dy * dy).sqrt()
    };

    let ghost_near = ghosts.iter().any(|g| dist_to(g.x, g.y) < cell * 4.2);

    // Priority: nearby frightened ghost -> nearby power pellet when ghost is close -> nearest pellet/power pellet.
    let target: Option<(f32, f32)> = frightened
        .iter()
        .min_by(|a, b| dist_to(a.x, a.y).total_cmp(&dist_to(b.x, b.y)))
        .filter(|g| dist_to(g.x, g.y) < cell * 6.5)
        .map(|g| (g.x, g.y))
        .or_else(|| {
            if ghost_near {
                power_pellets
                    .iter()
                    .min_by(|a, b| dist_to(a.x, a.y).total_cmp(&dist_to(b.x, b.y)))
                    .filter(|p| dist_to(p.x, p.y) < cell * 5.0)
                    .map(|p| (p.x, p.y))
            } else {
                None
            }
        })
        .or_else(|| {
            pellets
                .iter()
                .chain(power_pellets.iter())
                .min_by(|a, b| dist_to(a.x, a.y).total_cmp(&dist_to(b.x, b.y)))
                .map(|p| (p.x, p.y))
        });

    let cur_dx = if player.vx > 0.25 {
        1
    } else if player.vx < -0.25 {
        -1
    } else {
        0
    };
    let cur_dy = if player.vy > 0.25 {
        1
    } else if player.vy < -0.25 {
        -1
    } else {
        0
    };
    let wall_hit = (info.events & event::WALL_BOUNCE) != 0;

    // Check if a dangerous ghost is directly ahead along current heading.
    let ghost_ahead = (cur_dx != 0 || cur_dy != 0)
        && ghosts.iter().any(|g| {
            let (gx, gy) = (g.x - player.x, g.y - player.y);
            let d = (gx * gx + gy * gy).sqrt();
            d < cell * 3.2 && (gx * cur_dx as f32 + gy * cur_dy as f32) > 0.0
        });

    const CANDS: [(u32, i32, i32); 4] = [(1, 0, -1), (2, 0, 1), (3, -1, 0), (4, 1, 0)];
    let mut best_code = 0u32;
    let mut best_score = f32::NEG_INFINITY;

    for (code, dx, dy) in CANDS {
        let nx = player.x + dx as f32 * cell;
        let ny = player.y + dy as f32 * cell;
        let mut sc = 0.0f32;

        if let Some((tx, ty)) = target {
            let d0 = (player.x - tx).abs() + (player.y - ty).abs();
            let d1 = (nx - tx).abs() + (ny - ty).abs();
            sc += (d0 - d1) / cell * 2.2;
        }

        // Strongly evade close dangerous ghosts.
        for g in &ghosts {
            let gd0 = ((player.x - g.x) * (player.x - g.x) + (player.y - g.y) * (player.y - g.y)).sqrt();
            let gd1 = ((nx - g.x) * (nx - g.x) + (ny - g.y) * (ny - g.y)).sqrt();
            if gd0 < cell * 4.5 {
                let urgency = 7.5 / (gd0 / cell).max(0.6);
                sc += (gd1 - gd0) / cell * urgency;
                if gd1 < cell * 1.4 {
                    sc -= 25.0;
                }
            }
        }

        // Corridor flow: penalize reversing unless a ghost is directly ahead.
        if (cur_dx != 0 || cur_dy != 0) && dx == -cur_dx && dy == -cur_dy && !ghost_ahead {
            sc -= 1.4;
        }
        // If previous step bumped a wall, encourage turning perpendicular cleanly.
        if wall_hit {
            if cur_dx == 0 && cur_dy == 0 {
                // Stalled: rotate tie-break deterministically by step count.
                let prefer = (info.step % 4) + 1;
                if code == prefer {
                    sc += 1.6;
                }
            } else if dx * cur_dx + dy * cur_dy == 0 {
                sc += 0.9;
            }
        }

        if sc > best_score {
            best_score = sc;
            best_code = code;
        }
    }

    match space {
        ActionSpace::Discrete { .. } => Action::Discrete(best_code),
        ActionSpace::Continuous { .. } => space.default_action(),
    }
}
