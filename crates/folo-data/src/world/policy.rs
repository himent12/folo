//! Deterministic scripted policies (`Random`, `Expert`, `Mixed`) for synthetic world environments.
//!
//! Zero `libm` calls: uses only IEEE basic ops (`+ - * / sqrt`) and [`Rng`].

use crate::rng::Rng;
use crate::world::types::{Action, ActionSpace, StepInfo};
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
    /// Deterministic closed-loop expert tailored to each built-in environment (`arena`, `breakout`, `drive`).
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
